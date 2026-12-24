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

//! Exercise paged KV slab admission through the local CPU scheduler (#4314).

use super::*;
use mlxcel_core::cache::PagedSlabBudget;
use mlxcel_core::streams::DefaultDeviceGuard;

// K and V, two KV heads of width 8, two bytes per float16 element.
const ROW_BYTES: u64 = DEFAULT_PAGED_BLOCK_SIZE as u64 * 2 * 2 * 8 * 2;
const LIMIT: u64 = 3 * ROW_BYTES;

fn limited_scheduler() -> BatchScheduler {
    // The first slabs fit exactly. Layer 1 has a spare row, but layer 0
    // would need another slab. Leave ample logical blocks in the pool.
    let mut sched = local_scheduler()
        .with_prompt_cache(None)
        .with_paged_block_budget(Some(64))
        .with_paged_slab_blocks(Some(vec![1, 2]));
    sched
        .set_paged_slab_budget(Some(PagedSlabBudget::new(LIMIT, vec![ROW_BYTES; LAYERS])))
        .unwrap();
    sched
}

/// No asynchronous work is involved. Bound the number of ticks so a request
/// that is requeued forever fails the test immediately.
fn drain(sched: &mut BatchScheduler) {
    drain_with_limit(sched, LIMIT);
}

fn drain_with_limit(sched: &mut BatchScheduler, limit: u64) {
    for _ in 0..16 {
        if idle(sched) {
            break;
        }
        tick(sched);
        if let Some(pool) = sched.engine.pool().paged_pool_ref() {
            assert!(pool.stats().bytes_reserved as u64 <= limit);
        }
    }
    assert!(idle(sched), "scheduler failed to drain under slab pressure");
    assert_eq!(sched.engine.pool().active_count(), 0);
    if let Some(pool) = sched.engine.pool().paged_pool_ref() {
        assert_eq!(pool.live_block_count(), 0, "a request leaked KV blocks");
    }
}

fn outcome(rx: &mpsc::Receiver<GenerateEvent>) -> Result<usize, String> {
    rx.try_iter()
        .find_map(|event| match event {
            GenerateEvent::Error(reason) => Some(Err(reason)),
            GenerateEvent::Done(result) => Some(Ok(result.completion_tokens)),
            _ => None,
        })
        .expect("request ended without a terminal event")
}

fn assert_first_slabs(sched: &BatchScheduler) {
    let pool = sched.engine.pool().paged_pool_ref().expect("paged KV pool");
    for layer in 0..LAYERS {
        assert_eq!(pool.real_block_bytes(layer), Some(ROW_BYTES as usize));
        assert_eq!(pool.slab_count(layer), 1);
    }
    assert_eq!(pool.stats().bytes_reserved as u64, LIMIT);
}

fn assert_recovery(sched: &mut BatchScheduler) {
    let (rx, _) = submit(sched, &tokens(8, 2), 3);
    drain(sched);
    assert_eq!(outcome(&rx), Ok(3));
    assert_first_slabs(sched);
}

#[test]
fn impossible_prompt_is_rejected_before_forward_and_the_next_request_runs() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _cpu = DefaultDeviceGuard::cpu();
    let mut sched = limited_scheduler();
    let (rx, _) = submit(&mut sched, &tokens(DEFAULT_PAGED_BLOCK_SIZE + 1, 1), 3);
    drain(&mut sched);
    let err = outcome(&rx).expect_err("prompt needs a second slab on layer 0");
    assert!(err.contains("budget"), "{err}");
    assert!(sched.prefill_forward_lengths.is_empty());
    assert_recovery(&mut sched);
}

#[test]
fn decode_at_the_block_boundary_fails_cleanly_and_releases_the_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _cpu = DefaultDeviceGuard::cpu();
    let mut sched = limited_scheduler();
    let (rx, _) = submit(&mut sched, &tokens(DEFAULT_PAGED_BLOCK_SIZE, 1), 4);
    tick(&mut sched);
    assert_eq!(sched.active_batch.len(), 1, "the prefill itself fits");
    assert_first_slabs(&sched);
    drain(&mut sched);
    let err = outcome(&rx).expect_err("decode needs a second slab on layer 0");
    assert!(err.contains("budget"), "{err}");
    assert_recovery(&mut sched);
}

#[test]
fn simultaneous_short_prompts_share_the_first_slabs_in_turn() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _cpu = DefaultDeviceGuard::cpu();
    let mut sched = limited_scheduler();
    sched.max_batch_prefill = 2;
    let (first, _) = submit(&mut sched, &tokens(8, 1), 4);
    let (second, _) = submit(&mut sched, &tokens(8, 2), 3);
    tick(&mut sched);
    assert_eq!(sched.active_batch.len(), 1);
    assert_eq!(sched.prefill_queue.len(), 1);
    drain(&mut sched);
    assert_eq!(outcome(&first), Ok(4));
    assert_eq!(outcome(&second), Ok(3));
    assert_first_slabs(&sched);
}

#[test]
fn simultaneous_decode_growth_preempts_one_then_both_finish() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _cpu = DefaultDeviceGuard::cpu();
    let limit = 4 * ROW_BYTES;
    let mut sched = local_scheduler()
        .with_prompt_cache(None)
        .with_paged_block_budget(Some(64))
        .with_paged_slab_blocks(Some(vec![2, 2]));
    sched
        .set_paged_slab_budget(Some(PagedSlabBudget::new(limit, vec![ROW_BYTES; LAYERS])))
        .unwrap();
    sched.max_batch_prefill = 2;
    let (first, _) = submit(&mut sched, &tokens(DEFAULT_PAGED_BLOCK_SIZE, 1), 3);
    let (second, _) = submit(&mut sched, &tokens(DEFAULT_PAGED_BLOCK_SIZE, 2), 3);
    tick(&mut sched);
    assert_eq!(sched.active_batch.len(), 2);
    drain_with_limit(&mut sched, limit);
    assert_eq!(outcome(&first), Ok(3));
    assert_eq!(outcome(&second), Ok(3));
}

#[test]
fn gemma4_staggers_four_requests_when_the_sliding_layer_fills() {
    use crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper_with_window;
    use crate::server::model_provider::model_worker::worker_slab_budget;
    use mlxcel_core::generate::LanguageModel;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _cpu = DefaultDeviceGuard::cpu();
    let model = LoadedModel::Gemma4(build_synthetic_kv_shared_wrapper_with_window(32));
    let geometry = model.paged_layer_geometry().unwrap();
    // One sliding and one full layer, two shared layers without storage.
    // A physical row has K and V, one head of width two and f32 elements.
    let row = DEFAULT_PAGED_BLOCK_SIZE as u64 * 2 * 2 * 4;
    let limit = 5 * row;
    let plan = worker_slab_budget(&model, &geometry, DEFAULT_PAGED_BLOCK_SIZE, false, limit);
    let mut sched = local_scheduler_for(model)
        .with_prompt_cache(None)
        .with_paged_block_budget(Some(64))
        .with_paged_slab_blocks(Some(vec![2, 3, 1, 1]));
    sched.set_paged_slab_budget(Some(plan)).unwrap();
    sched.max_batch_prefill = 4;
    let requests: Vec<_> = (1..=4)
        .map(|token| submit(&mut sched, &[token; 16], 3).0)
        .collect();
    tick(&mut sched);
    assert_eq!(sched.active_batch.len(), 2);
    assert_eq!(sched.prefill_queue.len(), 2);
    drain_with_limit(&mut sched, limit);
    for rx in requests {
        assert_eq!(outcome(&rx), Ok(3));
    }
    let pool = sched.engine.pool().paged_pool_ref().unwrap();
    assert_eq!(pool.stats().bytes_reserved as u64, limit);
    assert_eq!(pool.pool_grow_events(), 0);
}
