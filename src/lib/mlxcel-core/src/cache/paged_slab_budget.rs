// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Physical storage for paged KV grows in whole, per-layer K+V slabs.
//! A logical block budget alone cannot bound that storage (#4314).
use super::super::{CachePool, SequenceId};
use super::{PagedBlockPool, PagedLayerState, REWIND_RESERVE_BLOCKS};

/// The worker's pool-only byte limit and its prediction for each layer's K+V
/// block. Zero denotes a layer kept outside this pool. The first slab of each
/// pooled layer is charged even before its first write.
#[derive(Clone, Debug)]
pub struct PagedSlabBudget {
    limit_bytes: u64,
    layer_block_bytes: Vec<u64>,
}

impl PagedSlabBudget {
    #[must_use]
    pub fn new(limit_bytes: u64, layer_block_bytes: Vec<u64>) -> Self {
        Self {
            limit_bytes,
            layer_block_bytes,
        }
    }
}

impl PagedBlockPool {
    /// Install the byte plan separately from the allocator's logical ID cap.
    pub fn set_slab_budget(&mut self, budget: Option<PagedSlabBudget>) -> Result<(), String> {
        if let Some(plan) = &budget
            && plan.layer_block_bytes.len() != self.layout.num_layers
        {
            return Err("paged KV slab budget does not match the pool's layer count".into());
        }
        self.slab_budget = budget;
        Ok(())
    }

    /// Charge each layer's high-water mark, rounded up to whole slabs.
    /// Released rows can be reused but their backing tensors are still live.
    /// Use observed geometry once available, including on the first allocation.
    fn check_slab_bytes(
        &self,
        plan: &PagedSlabBudget,
        mut required_rows: impl FnMut(usize) -> usize,
        creating: Option<(usize, u64)>,
    ) -> Result<(), String> {
        let mut total = 0_u64;
        for (i, &predicted) in plan.layer_block_bytes.iter().enumerate() {
            let bytes = match creating {
                Some((layer, bytes)) if layer == i => bytes,
                _ => self.real_block_bytes(i).map_or(predicted, |b| b as u64),
            };
            if bytes == 0 {
                continue;
            }
            let rows = self.layer_slab_blocks(i);
            let count = required_rows(i)
                .div_ceil(rows)
                .max(self.pool_k[i].len())
                .max(1);
            total = bytes
                .checked_mul(rows as u64)
                .and_then(|n| n.checked_mul(count as u64))
                .and_then(|n| n.checked_add(total))
                .ok_or_else(|| "paged KV slab budget calculation overflow".to_string())?;
        }
        if total > plan.limit_bytes {
            return Err(format!(
                "paged KV slab budget exhausted: need {total} bytes including planned slabs, budget {} bytes",
                plan.limit_bytes
            ));
        }
        Ok(())
    }

    pub(super) fn check_slab_allocation(
        &self,
        layer: usize,
        required: usize,
        geometry: Option<(i32, i32, i32)>,
    ) -> Result<(), String> {
        let Some(plan) = &self.slab_budget else {
            return Ok(());
        };
        let creating = if let Some((heads, dim, dtype)) = geometry {
            let bytes = crate::dtype::size_bytes(dtype)
                .and_then(|s| (s as u64).checked_mul(2))
                .and_then(|n| n.checked_mul(self.layout.block_size as u64))
                .and_then(|n| n.checked_mul(heads as u64))
                .and_then(|n| n.checked_mul(dim as u64))
                .ok_or_else(|| "invalid paged KV slab geometry".to_string())?;
            Some((layer, bytes))
        } else {
            None
        };
        self.check_slab_bytes(plan, |i| if i == layer { required } else { 0 }, creating)
    }

    /// Lower bound on reusable rows from this append's window slide. Pinned
    /// prefix blocks may still have another owner. Never credit one sequence's
    /// pending releases to another row in the same batch.
    fn reusable_on_slide(&self, i: usize, layer: &PagedLayerState) -> usize {
        let Some(window) = layer.window else { return 0 };
        if self.swa_full {
            return 0;
        }
        let start = layer
            .logical_start
            .max(layer.len.saturating_sub(window.saturating_sub(1)));
        let retire = (start / self.layout.block_size)
            .saturating_sub(layer.block_base)
            .min(layer.block_ids.len());
        if retire == 0 {
            return 0;
        }
        let keep = if self.retain_retired {
            self.retired_cap_blocks.max(REWIND_RESERVE_BLOCKS)
        } else {
            REWIND_RESERVE_BLOCKS
        };
        // The retention policy may choose a different victim order for
        // anchored blocks. At most 'keep' exclusively owned rows can survive.
        layer
            .retired
            .iter()
            .map(|&(_, id)| id)
            .chain(layer.block_ids[..retire].iter().copied())
            .filter(|&id| self.refcount(id) == 1 && self.block_rows[i].contains_key(&id))
            .count()
            .saturating_sub(keep)
    }
}

impl CachePool {
    /// Like the per-layer slab sizes, the byte plan must survive lazy creation.
    pub fn set_paged_slab_budget(&mut self, budget: Option<PagedSlabBudget>) -> Result<(), String> {
        if let Some(pool) = &self.paged_pool {
            pool.borrow_mut().set_slab_budget(budget.clone())?;
        }
        self.paged_slab_budget = budget;
        Ok(())
    }

    #[must_use]
    pub fn has_paged_slab_budget(&self) -> bool {
        self.paged_slab_budget.is_some() && self.paged_pool.is_some()
    }

    /// Final guard for forwards that bypass normal admission (warmup, handoff,
    /// speculation) and for the actual padded size chosen by the executor.
    pub(crate) fn check_paged_forward(
        &self,
        ids: &[SequenceId],
        input: &crate::ffi::MlxArray,
    ) -> Result<(), String> {
        if !self.has_paged_slab_budget() || ids.is_empty() {
            return Ok(());
        }
        let width = crate::ffi::array_size(input).div_ceil(ids.len());
        self.check_paged_slab_room(ids, width)
    }

    /// Validate a concrete forward, including tile padding and shared tails.
    /// A long sliding-window prompt is checked piece by piece, never charged
    /// as if its entire history had to reside in every sliding layer.
    pub fn check_paged_slab_room(&self, ids: &[SequenceId], tokens: usize) -> Result<(), String> {
        let Some(plan) = &self.paged_slab_budget else {
            return Ok(());
        };
        let Some(pool) = self.paged_pool_ref() else {
            return Ok(());
        };
        if ids.is_empty() || tokens == 0 {
            return Ok(());
        }
        let mut extra: smallvec::SmallVec<[usize; 64]> =
            smallvec::smallvec![0usize; plan.layer_block_bytes.len()];
        let mut growing = false;
        for &id in ids {
            let Some(state) = self.get_paged_state(id) else {
                continue;
            };
            for (i, layer) in state.layers.iter().enumerate() {
                if plan.layer_block_bytes[i] == 0 {
                    continue;
                }
                let need = pool.layer_blocks_to_append(layer, tokens);
                if need != 0 {
                    extra[i] = extra[i]
                        .saturating_add(need.saturating_sub(pool.reusable_on_slide(i, layer)));
                    growing |= extra[i]
                        > pool.pool_meta[i].map_or(0, |meta| {
                            meta.capacity_blocks
                                .saturating_sub(pool.block_rows[i].len())
                        });
                }
            }
        }
        // Most decode steps only fill an existing partial block. Skip the
        // slab-size and dtype walk unless a layer would allocate storage.
        if !growing {
            return Ok(());
        }
        pool.check_slab_bytes(
            plan,
            |i| pool.block_rows[i].len().saturating_add(extra[i]),
            None,
        )
    }

    /// Conservative charge while peeking at the queue. Only cold rows are
    /// batched and each receives the width of the longest padded prompt.
    pub fn paged_cold_batch_fits(&self, rows: usize, width: usize) -> bool {
        let Some(plan) = &self.paged_slab_budget else {
            return true;
        };
        let Some(pool) = self.paged_pool_ref() else {
            return true;
        };
        let extra = width.div_ceil(pool.layout.block_size).saturating_mul(rows);
        pool.check_slab_bytes(
            plan,
            |i| pool.block_rows[i].len().saturating_add(extra),
            None,
        )
        .is_ok()
    }
}
