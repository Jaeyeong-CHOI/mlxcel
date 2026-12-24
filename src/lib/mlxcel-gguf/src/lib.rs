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

//! GGUF to MLX checkpoint conversion, behind `mlxcel convert`.
//!
//! [`convert`] turns one GGUF file into a directory that every mlxcel command
//! loads: `model.safetensors`, `config.json`, the tokenizer files and
//! `generation_config.json`. Nothing but the GGUF is needed, because it holds
//! the hyperparameters and the vocabulary as well as the weights.
//!
//! - `reader`: the container. Validates untrusted headers.
//! - `blocks`: ggml's quantized blocks, moved into MLX's affine format.
//! - `model`: hyperparameters, tensor names and `config.json`.
//! - `tokenizer`: `tokenizer.json` and the chat template.
//! - `writer`: the SafeTensors file and the staged output directory.
//!
//! MLX has a GGUF loader of its own, `mx.load`. It is not used here: it decodes
//! half of every Q4_K block with the wrong scale (antirez/gguf-tools#34), it
//! expands the K-quants to float16, and MLX treats GGUF support as deprecated
//! (ml-explore/mlx#5131).

#![forbid(unsafe_code)]

mod blocks;
mod convert;
mod error;
mod model;
mod reader;
#[cfg(test)]
mod test_support;
mod tokenizer;
mod writer;

pub use blocks::GgmlType;
pub use convert::{ConvertOptions, ConvertReport, convert};
pub use error::GgufError;
