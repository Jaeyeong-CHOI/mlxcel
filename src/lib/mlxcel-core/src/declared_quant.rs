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
//! The per-module quantization of `config.json`, for the layer loaders.
//!
//! mlx-lm records an override for every module whose bit width differs from the
//! top-level one. Most model families hand only the top-level pair to every
//! layer; the layer then reads the real layout off the tensor shapes and warns
//! that the metadata was wrong. For a module with a declared override the
//! metadata was right, and the warning is a false alarm that a mixed-precision
//! checkpoint prints once per module.
//!
//! The loading entry points stage the [`QuantPlan`] around the construction of
//! a model, and the check that emits the warning asks [`declares`] first. The
//! plan never changes how a tensor is loaded.

use std::cell::RefCell;
use std::marker::PhantomData;

use mlxcel_model_spec::quant::{ModuleQuant, QuantPlan};

thread_local! {
    /// Innermost scope last. A model loaded while another one is loading, such
    /// as a drafter, must not see the outer model's plan, so a checkpoint
    /// without one stages `None`.
    static STAGED: RefCell<Vec<Option<QuantPlan>>> = const { RefCell::new(Vec::new()) };
}

/// Keeps a staged plan visible until it is dropped. Not `Send`: the plan is
/// staged for one thread.
#[must_use = "the plan is unstaged when the scope is dropped"]
pub struct DeclaredQuantScope(PhantomData<*const ()>);

impl Drop for DeclaredQuantScope {
    fn drop(&mut self) {
        STAGED.with(|staged| staged.borrow_mut().pop());
    }
}

/// Stage `plan` for the models built on this thread while the scope is alive.
///
/// Used by: the entry points in `src/loading/mod.rs`
pub fn stage(plan: Option<QuantPlan>) -> DeclaredQuantScope {
    STAGED.with(|staged| staged.borrow_mut().push(plan));
    DeclaredQuantScope(PhantomData)
}

/// Whether the staged plan has an override for the module `prefix` with exactly
/// this layout.
pub(crate) fn declares(prefix: &str, mode: &str, bits: i32, group_size: i32) -> bool {
    STAGED.with(|staged| {
        let staged = staged.borrow();
        let Some(Some(plan)) = staged.last() else {
            return false;
        };
        matches!(
            plan.module(prefix),
            Some(ModuleQuant::Quantized(spec))
                if spec.mode.as_str() == mode
                    && i32::try_from(spec.bits) == Ok(bits)
                    && i32::try_from(spec.group_size) == Ok(group_size)
        )
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn plan() -> Option<QuantPlan> {
        QuantPlan::from_config(&json!({
            "quantization": {
                "group_size": 32,
                "bits": 4,
                "model.embed_tokens": {"group_size": 32, "bits": 8},
                "model.layers.0.mlp.gate_proj": false,
            }
        }))
        .unwrap()
    }

    #[test]
    fn only_an_exact_override_counts_as_declared() {
        let _scope = stage(plan());
        assert!(declares("model.embed_tokens", "affine", 8, 32));
        assert!(!declares("model.embed_tokens", "affine", 6, 32));
        assert!(!declares("model.embed_tokens", "affine", 8, 64));
        assert!(!declares("model.embed_tokens", "mxfp8", 8, 32));
        // The top-level pair is not an override: a module that differs from it
        // without saying so is what the warning is for.
        assert!(!declares("model.layers.0.mlp.down_proj", "affine", 4, 32));
        assert!(!declares("model.layers.0.mlp.gate_proj", "affine", 4, 32));
    }

    #[test]
    fn a_plan_is_visible_only_inside_its_own_scope() {
        let declared = || declares("model.embed_tokens", "affine", 8, 32);
        assert!(!declared());
        let outer = stage(plan());
        assert!(declared());
        {
            let _inner = stage(None);
            assert!(!declared(), "an inner model has its own plan");
        }
        assert!(declared());
        drop(outer);
        assert!(!declared());
    }
}
