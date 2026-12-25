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

//! The model a GGUF file describes: hyperparameters, the tensors it must hold,
//! and the Hugging Face names, shapes and `config.json` they map to.
//!
//! Everything here refuses rather than guesses. A hyperparameter that is
//! misread, or a tensor that is dropped, gives a checkpoint that loads and
//! generates nonsense, which is far harder to notice than an error.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::blocks::GgmlType;
use crate::error::{Result, malformed, unsupported};
use crate::reader::GgufFile;

/// The decoder families the converter handles. All three are dense, pre-norm
/// decoders with the same tensor names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Llama and everything exported as `LlamaForCausalLM` or
    /// `MistralForCausalLM`.
    Llama,
    /// Qwen2 and Qwen2.5: biases on Q, K and V.
    Qwen2,
    /// Qwen3: RMS norms on Q and K.
    Qwen3,
}

impl Arch {
    const ALL: [Self; 3] = [Self::Llama, Self::Qwen2, Self::Qwen3];

    /// `general.architecture`, which is also the Hugging Face `model_type`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
        }
    }

    fn class(self) -> &'static str {
        match self {
            Self::Llama => "LlamaForCausalLM",
            Self::Qwen2 => "Qwen2ForCausalLM",
            Self::Qwen3 => "Qwen3ForCausalLM",
        }
    }
}

/// Metadata namespaces that do not touch the computation: descriptions, the
/// vocabulary, which [`crate::tokenizer`] reads, and the notes of the tools and
/// of one prolific uploader.
const NEUTRAL_NAMESPACES: [&str; 5] = [
    "general.",
    "tokenizer.",
    "split.",
    "quantize.",
    "mradermacher.",
];

/// Metadata under `{arch}.` that is read, or that has no effect on the
/// computation. Anything else is reported to the user.
const KNOWN_KEYS: [&str; 24] = [
    "attention.causal",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.value_length",
    "block_count",
    "context_length",
    "embedding_length",
    "expert_count",
    "expert_used_count",
    "feed_forward_length",
    "pooling_type",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scale_linear",
    "rope.scaling.factor",
    "rope.scaling.finetuned",
    "rope.scaling.original_context_length",
    "rope.scaling.type",
    "tensor_data_layout",
    // A GPT-NeoX setting that the first Qwen exporter wrote as well.
    "use_parallel_residual",
    "vocab_size",
];

/// Hyperparameters read from a GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub arch: Arch,
    pub layers: u64,
    pub vocab: u64,
    hidden: u64,
    feed_forward: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    context: Option<u64>,
    rope_theta: f64,
    rope_scaling: Option<Value>,
    norm_eps: f64,
    tied: bool,
    /// Llama only: biases on all attention projections, or on none.
    attention_bias: bool,
    /// Llama only: biases on all MLP projections, or on none.
    mlp_bias: bool,
}

/// Where a GGUF tensor goes in the MLX checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// Hugging Face module path, without the `.weight` or `.bias` suffix.
    pub module: String,
    pub plane: &'static str,
    /// Hugging Face order: `[out, in]` for a matrix.
    pub shape: Vec<u64>,
    /// Set when the exporter interleaved the rows of each attention head; see
    /// [`deinterleave_rows`].
    pub interleaved_heads: Option<u64>,
}

impl Model {
    /// Read the hyperparameters and check them against the tensor table.
    pub fn read(gguf: &GgufFile) -> Result<Self> {
        if let Some(kind) = gguf.str("general.type")?
            && kind != "model"
        {
            return unsupported(format!("this GGUF holds a '{kind}', not a language model"));
        }
        if gguf.uint("split.count")?.is_some_and(|n| n > 1) {
            return unsupported(
                "this GGUF is one part of a split file; join the parts first with \
                 `llama-gguf-split --merge <first part> <output>`",
            );
        }
        let Some(name) = gguf.str("general.architecture")? else {
            return malformed("general.architecture is missing");
        };
        let Some(arch) = Arch::ALL.into_iter().find(|a| a.name() == name) else {
            let known = Arch::ALL.map(Arch::name).join(", ");
            return unsupported(format!(
                "architecture '{name}' is not supported; the converter handles {known}"
            ));
        };
        if gguf.keys().any(|key| key.starts_with("prism.hadamard.")) {
            return unsupported("models with Hadamard-rotated weights are not supported");
        }
        let key = |suffix: &str| format!("{name}.{suffix}");
        let required = |suffix: &str| match gguf.uint(&key(suffix))? {
            Some(0) => malformed(format!("{} is 0", key(suffix))),
            Some(v) => Ok(v),
            None => malformed(format!("{} is missing", key(suffix))),
        };

        if gguf.uint(&key("expert_count"))?.is_some_and(|n| n > 0) {
            return unsupported("mixture-of-experts models are not supported");
        }
        if gguf.bool(&key("attention.causal"))? == Some(false)
            || gguf.uint(&key("pooling_type"))?.is_some_and(|n| n > 0)
        {
            return unsupported("embedding and reranking models are not supported");
        }

        let layers = required("block_count")?;
        // Every layer has at least nine tensors: this bounds the work that a
        // hostile layer count can cause.
        if layers > gguf.tensors().len() as u64 / 9 {
            return malformed(format!(
                "{} is {layers}, but the file has only {} tensors",
                key("block_count"),
                gguf.tensors().len()
            ));
        }
        let hidden = required("embedding_length")?;
        let heads = required("attention.head_count")?;
        let kv_heads = match gguf.uint(&key("attention.head_count_kv"))? {
            None => heads,
            // No number of heads is a multiple of zero.
            Some(n) if heads.is_multiple_of(n) => n,
            Some(n) => return malformed(format!("{heads} heads cannot share {n} KV heads")),
        };
        let head_dim = match gguf.uint(&key("attention.key_length"))? {
            Some(n) => n,
            None if hidden.is_multiple_of(heads) => hidden / heads,
            None => return malformed(format!("width {hidden} does not divide into {heads} heads")),
        };
        // Rotary embeddings turn pairs of dimensions, so the width is even.
        if head_dim == 0 || !head_dim.is_multiple_of(2) || heads.checked_mul(head_dim).is_none() {
            return malformed(format!(
                "{heads} attention heads of width {head_dim} are impossible"
            ));
        }
        if let Some(n) = gguf.uint(&key("attention.value_length"))?
            && n != head_dim
        {
            return unsupported("key and value heads of different widths are not supported");
        }
        if let Some(n) = gguf.uint(&key("rope.dimension_count"))?
            && n != head_dim
        {
            return unsupported(format!(
                "rotary embeddings over {n} of {head_dim} head dimensions are not supported"
            ));
        }
        // The runtime computes with these two in float32, where a value that is
        // not positive turns the hidden states into NaN without any error.
        let positive = |suffix: &str| match gguf.float(&key(suffix))? {
            Some(v) if v <= 0.0 || !(v as f32).is_normal() => malformed(format!(
                "{} is {v}, which is not a positive float32",
                key(suffix)
            )),
            v => Ok(v),
        };
        let Some(norm_eps) = positive("attention.layer_norm_rms_epsilon")? else {
            return malformed(format!(
                "{} is missing",
                key("attention.layer_norm_rms_epsilon")
            ));
        };
        let Some(vocab) = gguf
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
        else {
            return malformed("the token embedding is missing");
        };

        let rope_theta = positive("rope.freq_base")?.unwrap_or(10000.0);
        let rope_scaling = read_rope_scaling(gguf, name, head_dim, rope_theta)?;
        let context = gguf.uint(&key("context_length"))?;
        // The runtime attends to the whole context in all three architectures.
        if let Some(window) = gguf.uint(&key("attention.sliding_window"))?
            && window > 0
            && context.is_none_or(|context| window < context)
        {
            return unsupported(format!(
                "attention over a sliding window of {window} tokens is not supported"
            ));
        }
        let has = |tensor: &str| gguf.tensor(tensor).is_some();
        Ok(Self {
            arch,
            layers,
            vocab,
            hidden,
            feed_forward: required("feed_forward_length")?,
            heads,
            kv_heads,
            head_dim,
            context,
            rope_theta,
            rope_scaling,
            norm_eps,
            tied: !has("output.weight"),
            attention_bias: has("blk.0.attn_q.bias"),
            mlp_bias: has("blk.0.ffn_down.bias"),
        })
    }

    /// Metadata keys this crate has never heard of. One of them could change the
    /// computation, so the caller has to show them.
    pub fn unknown_keys(&self, gguf: &GgufFile) -> Vec<String> {
        let prefix = format!("{}.", self.arch.name());
        let is_known = |key: &str| match key.strip_prefix(&prefix) {
            Some(suffix) => KNOWN_KEYS.contains(&suffix),
            None => NEUTRAL_NAMESPACES.iter().any(|&n| key.starts_with(n)),
        };
        let mut unknown: Vec<String> = gguf
            .keys()
            .filter(|key| !is_known(key))
            .map(str::to_owned)
            .collect();
        unknown.sort();
        unknown
    }

    /// The tensors this model consists of, by GGUF name.
    fn targets(&self) -> BTreeMap<String, Target> {
        let mut out = BTreeMap::new();
        let mut add = |gguf_name: String,
                       module: String,
                       plane: &'static str,
                       shape: &[u64],
                       interleaved_heads: Option<u64>| {
            out.insert(
                format!("{gguf_name}.{plane}"),
                Target {
                    module,
                    plane,
                    shape: shape.to_vec(),
                    interleaved_heads,
                },
            );
        };
        let hidden = self.hidden;
        let mut top = |gguf_name: &str, module: &str, shape: &[u64]| {
            add(gguf_name.into(), module.into(), "weight", shape, None);
        };
        top("token_embd", "model.embed_tokens", &[self.vocab, hidden]);
        top("output_norm", "model.norm", &[hidden]);
        if !self.tied {
            top("output", "lm_head", &[self.vocab, hidden]);
        }

        // Only the Llama exporter interleaves Q and K rows.
        let interleaved = |heads| (self.arch == Arch::Llama).then_some(heads);
        let (q_rows, kv_rows) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        for layer in 0..self.layers {
            let gguf_name = |suffix: &str| format!("blk.{layer}.{suffix}");
            let module = |suffix: &str| format!("model.layers.{layer}.{suffix}");
            for (from, to, shape, heads) in [
                (
                    "attn_q",
                    "self_attn.q_proj",
                    [q_rows, hidden],
                    interleaved(self.heads),
                ),
                (
                    "attn_k",
                    "self_attn.k_proj",
                    [kv_rows, hidden],
                    interleaved(self.kv_heads),
                ),
                ("attn_v", "self_attn.v_proj", [kv_rows, hidden], None),
                ("attn_output", "self_attn.o_proj", [hidden, q_rows], None),
                (
                    "ffn_gate",
                    "mlp.gate_proj",
                    [self.feed_forward, hidden],
                    None,
                ),
                (
                    "ffn_down",
                    "mlp.down_proj",
                    [hidden, self.feed_forward],
                    None,
                ),
                ("ffn_up", "mlp.up_proj", [self.feed_forward, hidden], None),
            ] {
                add(gguf_name(from), module(to), "weight", &shape, heads);
                let has_bias = match self.arch {
                    Arch::Llama if from.starts_with("attn") => self.attention_bias,
                    Arch::Llama => self.mlp_bias,
                    Arch::Qwen2 => matches!(from, "attn_q" | "attn_k" | "attn_v"),
                    Arch::Qwen3 => false,
                };
                if has_bias {
                    add(gguf_name(from), module(to), "bias", &shape[..1], heads);
                }
            }
            for (from, to) in [
                ("attn_norm", "input_layernorm"),
                ("ffn_norm", "post_attention_layernorm"),
            ] {
                add(gguf_name(from), module(to), "weight", &[hidden], None);
            }
            if self.arch == Arch::Qwen3 {
                for (from, to) in [
                    ("attn_q_norm", "self_attn.q_norm"),
                    ("attn_k_norm", "self_attn.k_norm"),
                ] {
                    let shape = [self.head_dim];
                    add(gguf_name(from), module(to), "weight", &shape, None);
                }
            }
        }
        out
    }

    /// Match the file's tensor table with the model, one [`Target`] per tensor
    /// in table order. `rope_freqs.weight` maps to `None`: [`Self::read`] has
    /// turned it into `rope_scaling`.
    ///
    /// # Errors
    ///
    /// When a tensor is unknown, missing, or not of the shape the
    /// hyperparameters call for.
    pub fn map_tensors(&self, gguf: &GgufFile) -> Result<Vec<Option<Target>>> {
        let mut targets = self.targets();
        let mut out = Vec::with_capacity(gguf.tensors().len());
        let mut unknown = Vec::new();
        for t in gguf.tensors() {
            if t.name == ROPE_FREQS {
                out.push(None);
                continue;
            }
            let Some(target) = targets.remove(&t.name) else {
                unknown.push(t.name.as_str());
                continue;
            };
            if !t.dims.iter().rev().eq(target.shape.iter()) {
                return malformed(format!(
                    "tensor '{}' has shape {:?}, but the metadata calls for {:?}",
                    t.name,
                    t.dims,
                    target.shape.iter().rev().collect::<Vec<_>>()
                ));
            }
            out.push(Some(target));
        }
        if !unknown.is_empty() {
            return unsupported(format!(
                "this {} file has {} tensor(s) the converter does not know, such as '{}'",
                self.arch.name(),
                unknown.len(),
                unknown[0]
            ));
        }
        if let Some(name) = targets.keys().next() {
            return malformed(format!("tensor '{name}' is missing"));
        }
        Ok(out)
    }

    /// `config.json`, without the token ids and the quantization block.
    pub fn config(&self) -> Value {
        let mut config = json!({
            "architectures": [self.arch.class()],
            "model_type": self.arch.name(),
            "hidden_size": self.hidden,
            "intermediate_size": self.feed_forward,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "hidden_act": "silu",
            "rms_norm_eps": self.norm_eps,
            "rope_theta": self.rope_theta,
            "tie_word_embeddings": self.tied,
            "vocab_size": self.vocab,
            "torch_dtype": "float16",
        });
        if let Some(context) = self.context {
            config["max_position_embeddings"] = context.into();
        }
        if let Some(scaling) = &self.rope_scaling {
            config["rope_scaling"] = scaling.clone();
        }
        if self.arch == Arch::Llama {
            config["attention_bias"] = self.attention_bias.into();
            config["mlp_bias"] = self.mlp_bias.into();
        }
        config
    }
}

const ROPE_FREQS: &str = "rope_freqs.weight";

/// The `rope_scaling` block of `config.json`, or `None` for plain RoPE.
fn read_rope_scaling(
    gguf: &GgufFile,
    arch: &str,
    head_dim: u64,
    theta: f64,
) -> Result<Option<Value>> {
    let key = |suffix: &str| format!("{arch}.rope.{suffix}");
    // As in llama.cpp, scaling is linear unless the file says otherwise, and no
    // factor or a factor of zero means no scaling.
    let factor = match gguf.str(&key("scaling.type"))?.unwrap_or("linear") {
        "none" => None,
        "linear" => match gguf.float(&key("scaling.factor"))? {
            // The name of the key before `rope.scaling.type` existed.
            None => gguf.float(&key("scale_linear"))?,
            factor => factor,
        },
        other => return unsupported(format!("RoPE scaling '{other}' is not supported")),
    };
    let linear = match factor {
        None | Some(0.0 | 1.0) => None,
        Some(factor) if factor > 0.0 => Some(json!({"rope_type": "linear", "factor": factor})),
        Some(factor) => return malformed(format!("the RoPE scaling factor is {factor}")),
    };
    let Some(freqs) = gguf.tensor(ROPE_FREQS) else {
        return Ok(linear);
    };
    if linear.is_some() {
        return unsupported("linear RoPE scaling on top of a frequency table is not supported");
    }
    if freqs.kind != GgmlType::F32 || freqs.dims != [head_dim / 2] {
        return malformed(format!(
            "'{ROPE_FREQS}' is {} of shape {:?}",
            freqs.kind, freqs.dims
        ));
    }
    let factors: Vec<f32> = gguf
        .read(freqs)?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    llama3_scaling(&factors, head_dim, theta).map(Some)
}

/// Recover Llama 3's `rope_scaling` from the per-frequency factors that GGUF
/// stores in its place.
///
/// The largest factor is the `factor` parameter. The other parameters have the
/// same values in every Llama 3 release; recomputing the table with them tells
/// whether that also holds for this file.
fn llama3_scaling(factors: &[f32], head_dim: u64, theta: f64) -> Result<Value> {
    const LOW: f64 = 1.0;
    const HIGH: f64 = 4.0;
    const ORIGINAL_CONTEXT: f64 = 8192.0;
    let factor = factors.iter().copied().fold(1.0f32, f32::max);
    let scale = f64::from(factor);
    let matches = factors.iter().enumerate().all(|(i, &stored)| {
        let exponent = 2.0 * i as f64 / head_dim as f64;
        // How often this frequency turns over the original context.
        let turns = ORIGINAL_CONTEXT / (2.0 * std::f64::consts::PI * theta.powf(exponent));
        let expected = if turns > HIGH {
            1.0
        } else if turns < LOW {
            scale
        } else {
            let smooth = (turns - LOW) / (HIGH - LOW);
            1.0 / ((1.0 - smooth) / scale + smooth)
        };
        (f64::from(stored) / expected - 1.0).abs() <= 1e-3
    });
    if !matches {
        return unsupported("the file's RoPE frequency table is not one that Llama 3 uses");
    }
    Ok(json!({
        "rope_type": "llama3",
        "factor": scale,
        "low_freq_factor": LOW,
        "high_freq_factor": HIGH,
        "original_max_position_embeddings": ORIGINAL_CONTEXT as u64,
    }))
}

/// Undo the row order that `convert_hf_to_gguf.py` gives the Q and K weights
/// of Llama models.
///
/// ggml rotates neighbouring pairs of head dimensions, Hugging Face pairs each
/// dimension with the one half a head away. The exporter bridges the two by
/// interleaving the halves of every head, so row `2 i + side` of a head goes
/// back to `side * half + i`. A quantized row is a whole number of blocks and
/// moves as it is.
///
/// `rows` and `heads` come from a [`Target`] whose shape has been checked, so
/// `rows` is a multiple of `2 * heads`.
pub fn deinterleave_rows(data: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let row_bytes = data.len() / rows;
    let head_dim = rows / heads;
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(data.len());
    for head in 0..heads {
        for side in 0..2 {
            for i in 0..half {
                let row = head * head_dim + 2 * i + side;
                out.extend_from_slice(&data[row * row_bytes..][..row_bytes]);
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
