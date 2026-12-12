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

//! MTP target hooks for Mellum (issue #3263).
//!
//! What the `mellum_mtp_target` adapter needs from the model that the classic
//! forward does not provide: a prefill that also hands out the post-final-norm
//! hidden of every prompt position, a verify forward over the
//! `[bonus] ++ draft` block, a rollback of the rejected tail, and the cache
//! offset the round loop rebinds the drafter to. Every hook runs on the
//! sequence's scheduler-owned layer state when the caller passes it (the
//! server borrows it from the pool) and on the wrapper's fallback slot
//! otherwise (the offline CLI).
//!
//! Verify projections, full attention and MLPs as a block. Sliding attention
//! must see the same physical slot order as decode, even across a wrap:
//! split the projected Q/K/V into single-row ring writes and SDPA calls.
//! A failed exactness probe leaves the serial verify chain active.
//!
//! The rollback uses the rotating cache's decode-write undo log (issue
//! #2159): each sliding layer logs at least `block_size` writes, and the
//! verify runs inside a [`DecodeLookaheadAppendScope`] so a write that
//! overwrites a still-visible slot keeps a copy of the row it destroyed.
//! [`LayerState::rewind_decode_appends`] then restores those rows and the
//! cursors exactly, after the ring has wrapped as well as before; a full
//! layer's `KVCache` is a cursor trim.

use std::ops::Range;

use mlxcel_core::cache::{
    DecodeLookaheadAppendScope, KVCacheMode, LayerState, flush_decode_undo_rows,
};
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Attention, MellumWrapper, RotatingKVCache, layer_state_as_interface};
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain,
};
use crate::models::speculative_exactness_draws as draws;

impl Attention {
    /// Keep the ring in decode layout. A multi-token update_concat would
    /// reorder it and bypass the overwrite log needed for rejected drafts.
    fn verify_sliding(
        &self,
        x: &MlxArray,
        cache: &mut RotatingKVCache,
        width: i32,
    ) -> UniquePtr<MlxArray> {
        let (q, k, v) = self.project_qkv(x, 1, width, cache.offset);
        let mut rows = Vec::with_capacity(width as usize);
        for i in 0..width {
            let row = |a: &MlxArray, heads| {
                mlxcel_core::slice(a, &[0, 0, i, 0], &[1, heads, i + 1, self.head_dim])
            };
            let (keys, values) =
                cache.update_and_fetch(row(&k, self.num_kv_heads), row(&v, self.num_kv_heads));
            rows.push(mlxcel_core::causal_attention(
                &row(&q, self.num_heads),
                &keys,
                &values,
                self.scale,
                0.0,
                self.window_size,
            ));
            flush_decode_undo_rows(std::iter::once(&mut *cache));
        }
        let refs: Vec<&MlxArray> = rows
            .iter()
            .map(|r| r.as_ref().expect("attention row"))
            .collect();
        self.project_attention(&mlxcel_core::concatenate_many(&refs, 2), 1, width)
    }
}

impl MellumWrapper {
    /// Run `f` over the sequence's layer state, or over the fallback slot when
    /// the caller has none (the offline CLI).
    fn with_mtp_state<R>(
        &self,
        state: Option<&mut [LayerState]>,
        f: impl FnOnce(&mut [LayerState]) -> R,
    ) -> R {
        match state {
            Some(state) => f(state),
            None => f(&mut self.fallback.borrow_mut()),
        }
    }

    /// Prefill `tokens[range]` for each of `ranges` in order, the partition
    /// classic serving prefills the same prompt in, on the sequence's state.
    ///
    /// Returns the last range's last-position logits (`[1, 1, vocab]`, the
    /// row classic prefill samples the first token from) and the
    /// post-final-norm hidden of every forwarded position, `[1, L, hidden]`,
    /// the drafter's prompt input.
    ///
    /// Used by: `MellumMtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn mtp_prefill_for_sequence(
        &self,
        tokens: &[i32],
        ranges: &[Range<usize>],
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.with_mtp_state(state, |caches| {
            let mut logits = None;
            let mut hidden: Option<UniquePtr<MlxArray>> = None;
            for range in ranges {
                let chunk = &tokens[range.clone()];
                let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
                let h = self.model.forward_hidden_with_caches(&ids, caches);
                let normed = self.model.norm.forward(&h);
                // The classic prefill's sampled row: select, norm, head.
                let last = self.model.project_rows(h, Some(chunk.len() - 1));
                mlxcel_core::eval(&last);
                mlxcel_core::eval(&normed);
                logits = Some(last);
                hidden = Some(match hidden {
                    None => normed,
                    Some(previous) => mlxcel_core::concatenate(&previous, &normed, 1),
                });
            }
            (
                logits.expect("an MTP prefill forwards at least one token"),
                hidden.expect("an MTP prefill forwards at least one token"),
            )
        })
    }

    /// Return the logits and post-norm hidden for each position. A shortened
    /// final block uses the serial path unless separately approved.
    /// Used by: `MellumMtpTargetAdapter::verify_forward`.
    pub(crate) fn mtp_verify_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let batched = self.verify_gate.approved(self.verify_key(tokens.len()));
        self.with_mtp_state(state, |caches| self.verify(tokens, caches, batched))
    }

    fn verify(
        &self,
        tokens: &[i32],
        caches: &mut [LayerState],
        batched: bool,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let block = tokens.len().max(1);
        for layer in caches.iter_mut() {
            if let LayerState::Rotating(cache) = layer
                && cache.decode_undo_depth() < block
            {
                cache.set_decode_undo_depth(block);
            }
        }
        let _scope = DecodeLookaheadAppendScope::enter();
        if batched {
            let mut h = self.model.embed_tokens.forward(&draws::as_input(tokens));
            for (layer, state) in self.model.layers.iter().zip(caches.iter_mut()) {
                h = match state {
                    LayerState::Rotating(ring) => layer.forward_with_attention(&h, |x| {
                        layer.self_attn.verify_sliding(x, ring, block as i32)
                    }),
                    full => layer.forward(&h, layer_state_as_interface(full), None),
                };
            }
            let normed = self.model.norm.forward(&h);
            let logits = self.model.project_normed(&normed);
            #[cfg(test)]
            let logits = self.verify_gate.test_head(logits);
            return (logits, normed);
        }
        let mut logits = Vec::with_capacity(tokens.len());
        let mut hidden = Vec::with_capacity(tokens.len());

        for &token in tokens {
            let ids = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
            let h = self.model.forward_hidden_with_caches(&ids, caches);
            // Each step's undo-row copies are scheduled right after
            // its forward is built, before the next step's writes
            // (the `flush_decode_undo_rows` contract).
            flush_decode_undo_rows(caches.iter_mut().filter_map(|layer| match layer {
                LayerState::Rotating(cache) => Some(cache),
                _ => None,
            }));
            let normed = self.model.norm.forward(&h);
            logits.push(self.model.project_normed(&normed));
            hidden.push(normed);
        }
        (concat_positions(&logits), concat_positions(&hidden))
    }

    /// Unwind the last `rejected` verify positions from every layer of the
    /// sequence's state.
    ///
    /// # Errors
    ///
    /// A layer whose undo log cannot cover `rejected` writes (non-FP16
    /// sliding storage; [`Self::mtp_exactness_allows`] declines those).
    ///
    /// The layers are rewound in order and not checked up front: the rotating
    /// cache's validation is interleaved with its apply step in core, so an
    /// all-or-nothing pre-check would need a core refactor. The up-front
    /// decline keeps the failure unreachable for a supported configuration.
    ///
    /// Used by: `MellumMtpTargetAdapter::verify_finalize`.
    pub(crate) fn mtp_rollback_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
        rejected: i32,
    ) -> Result<(), String> {
        if rejected <= 0 {
            return Ok(());
        }
        self.with_mtp_state(state, |caches| {
            caches
                .iter_mut()
                .enumerate()
                .try_for_each(|(index, layer)| {
                    layer
                        .rewind_decode_appends(rejected)
                        .map_err(|err| format!("Mellum MTP rollback, layer {index}: {err}"))
                })
        })
    }

    /// Absolute offset of the sequence's state: the first full-attention
    /// layer's, or the largest layer offset when there is none.
    ///
    /// Used by: `MellumMtpTargetAdapter`.
    pub(crate) fn mtp_cache_offset_for_sequence(&self, state: Option<&mut [LayerState]>) -> i32 {
        self.with_mtp_state(state, |caches| {
            caches
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .or_else(|| caches.iter().map(LayerState::offset).max())
                .unwrap_or(0)
        })
    }

    fn verify_key(&self, block_size: usize) -> ProbeKey {
        ProbeKey {
            block_size: block_size as u32,
            hidden_size: mlxcel_core::array_shape(&self.model.norm.weight)[0] as u32,
            num_hidden_layers: self.model.layers.len() as u32,
        }
    }

    pub(in crate::models) fn use_batched_verify(&self, block_size: usize) -> bool {
        block_size > 1
            && self
                .verify_gate
                .mtp_exactness_gate(self.verify_key(block_size), || {
                    self.probe_block_chain_exactness(block_size)
                })
    }

    /// Compare two consecutive blocks including a rejected tail and the
    /// next decode after rollback, always on private state.
    fn probe_block_chain_exactness(&self, width: usize) -> BlockChainExactness {
        let vocab = self.model.vocab_size;
        if width < 2 || vocab < 2 {
            return BlockChainExactness::NotRun("degenerate block width or vocabulary");
        }
        let window = self.model.sliding_window;
        let long = (window > 0).then(|| draws::past_window(window as usize));
        let lengths = draws::prompt_lengths(16, 2, long);
        draws::run_draws(&lengths, |draw, length| {
            let prompt = draws::prompt_tokens(draw, length, vocab);
            let walk = draws::block_tokens(draw, 2 * width + 1, vocab);
            let mut chain = self.fresh_state();
            let mut batch = self.fresh_state();
            for state in [&mut chain, &mut batch] {
                self.mtp_prefill_for_sequence(
                    &prompt,
                    std::slice::from_ref(&(0..length)),
                    Some(state),
                );
            }
            let reference: Vec<_> = walk
                .iter()
                .map(|&token| {
                    let logits = self
                        .model
                        .forward_with_caches(&draws::as_input(&[token]), &mut chain);
                    draws::position_bytes(&logits, 0)
                })
                .collect();

            let mut actual = Vec::with_capacity(walk.len());
            for block in walk[..2 * width].chunks(width) {
                let (logits, _) = self.verify(block, &mut batch, true);
                for i in 0..width {
                    actual.push(draws::position_bytes(&logits, i as i32));
                }
            }
            if self
                .mtp_rollback_for_sequence(Some(&mut batch), (width - 1) as i32)
                .is_err()
            {
                return BlockChainExactness::NotRun("sliding rollback failed");
            }
            for &token in &walk[width + 1..] {
                let logits = self
                    .model
                    .forward_with_caches(&draws::as_input(&[token]), &mut batch);
                actual.push(draws::position_bytes(&logits, 0));
            }
            let mut expected = reference[..2 * width].to_vec();
            expected.extend_from_slice(&reference[width + 1..]);
            compare_block_against_chain(&actual, &expected)
        })
    }

    /// A rotating cache still needs FP16 decode undo even for serial MTP.
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        if block_size < 2 {
            return false;
        }
        if let Err(reason) =
            crate::models::mellum_mtp_config::check_block_size(block_size, "block size")
        {
            tracing::warn!("Mellum MTP declined: {reason}");
            return false;
        }
        match self.mtp_decline_reason() {
            Some(reason) => {
                tracing::warn!("Mellum MTP declined: {reason}");
                false
            }
            None => {
                self.use_batched_verify(block_size);
                true
            }
        }
    }

    /// Why MTP cannot engage on this model's configured caches, if it cannot.
    pub(crate) fn mtp_decline_reason(&self) -> Option<String> {
        let window = self.model.sliding_window;
        self.model
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.self_attn.is_sliding)
            .map(|(index, _)| {
                (
                    index,
                    self.kv_cache_layer_modes
                        .rotating_mode_for_layer(index, window),
                )
            })
            .find(|(_, mode)| *mode != KVCacheMode::Fp16)
            .map(|(index, mode)| {
                format!(
                    "sliding layer {index} stores its window as {mode:?}; the verify rollback \
                     restores FP16 rotating caches only (use the default --kv-cache-mode)"
                )
            })
    }
}

/// Concatenate per-position `[1, 1, D]` blocks along the sequence axis.
fn concat_positions(rows: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = rows
        .iter()
        .map(|row| row.as_ref().expect("verify row"))
        .collect();
    match refs.as_slice() {
        [one] => mlxcel_core::copy(one),
        _ => mlxcel_core::concatenate_many(&refs, 1),
    }
}
