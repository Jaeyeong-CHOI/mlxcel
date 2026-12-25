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
//! `mlxcel convert` against the loaders its output is meant for.
//!
//! The unit tests of `mlxcel-gguf` pin the files the converter writes. The
//! tests here pin what the runtime makes of them: a small random model is
//! written twice, as a Hugging Face checkpoint and as the GGUF file that
//! llama.cpp's exporter would make of it, and the converted GGUF has to give
//! the logits of the checkpoint. A renamed tensor, a wrong row order or a
//! misread hyperparameter would load just as well and only show here.
//!
//! Everything is generated, so no checkpoint and no network are needed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use mlxcel_core::generate::LanguageModel;
use mlxcel_gguf::{ConvertOptions, convert};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::{Value, json};

mod common;
use common::resolve_repo_binary;

const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const VOCAB: usize = 32;
const PROMPT: [i32; 6] = [3, 17, 8, 29, 1, 11];

/// Hugging Face name to shape and row-major values.
type Weights = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Width of the model, of its MLP and of an attention head.
fn sizes(weights: &Weights) -> (usize, usize, usize) {
    let rows = |name: &str| weights[name].0[0];
    (
        rows("model.norm.weight"),
        rows("model.layers.0.mlp.up_proj.weight"),
        rows("model.layers.0.self_attn.q_proj.weight") / HEADS,
    )
}

/// Random weights for a model of this architecture and width, in multiples of
/// 1/1024 so that float16 holds them exactly.
fn random_weights(arch: &str, width: usize) -> Weights {
    // Llama (as in Mistral Nemo) and Qwen3 may set the width of a head apart
    // from the width of the model.
    let head_dim = match arch {
        "qwen2" => width / HEADS,
        _ => width / HEADS * 2,
    };
    let ffn = 2 * width;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut out = Weights::new();
    let mut add = |name: String, shape: &[usize], scale: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) % 512) as f32 / 1024.0 * scale - 0.25 * scale
            })
            .collect();
        out.insert(name, (shape.to_vec(), values));
    };
    let (q, kv) = (HEADS * head_dim, KV_HEADS * head_dim);
    add("model.embed_tokens.weight".into(), &[VOCAB, width], 2.0);
    add("lm_head.weight".into(), &[VOCAB, width], 2.0);
    add("model.norm.weight".into(), &[width], 4.0);
    for layer in 0..LAYERS {
        let name = |suffix: &str| format!("model.layers.{layer}.{suffix}");
        add(name("self_attn.q_proj.weight"), &[q, width], 1.0);
        add(name("self_attn.k_proj.weight"), &[kv, width], 1.0);
        add(name("self_attn.v_proj.weight"), &[kv, width], 1.0);
        add(name("self_attn.o_proj.weight"), &[width, q], 1.0);
        add(name("mlp.gate_proj.weight"), &[ffn, width], 1.0);
        add(name("mlp.up_proj.weight"), &[ffn, width], 1.0);
        add(name("mlp.down_proj.weight"), &[width, ffn], 1.0);
        add(name("input_layernorm.weight"), &[width], 4.0);
        add(name("post_attention_layernorm.weight"), &[width], 4.0);
        if arch == "qwen2" {
            add(name("self_attn.q_proj.bias"), &[q], 1.0);
            add(name("self_attn.k_proj.bias"), &[kv], 1.0);
            add(name("self_attn.v_proj.bias"), &[kv], 1.0);
        }
        if arch == "qwen3" {
            add(name("self_attn.q_norm.weight"), &[head_dim], 4.0);
            add(name("self_attn.k_norm.weight"), &[head_dim], 4.0);
        }
    }
    out
}

fn gguf_name(name: &str) -> String {
    let mut name = name.replace("model.layers.", "blk.");
    for (from, to) in [
        ("model.embed_tokens", "token_embd"),
        ("model.norm", "output_norm"),
        ("lm_head", "output"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.o_proj", "attn_output"),
        ("self_attn.q_norm", "attn_q_norm"),
        ("self_attn.k_norm", "attn_k_norm"),
        ("mlp.gate_proj", "ffn_gate"),
        ("mlp.up_proj", "ffn_up"),
        ("mlp.down_proj", "ffn_down"),
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "ffn_norm"),
    ] {
        name = name.replace(from, to);
    }
    name
}

/// `LlamaModel.permute` of llama.cpp's `conversion/llama.py`.
fn exporter_permute(values: &[f32], rows: usize, heads: usize) -> Vec<f32> {
    let (width, half) = (values.len() / rows, rows / heads / 2);
    let mut out = Vec::with_capacity(values.len());
    for head in 0..heads {
        for i in 0..half {
            for side in 0..2 {
                let row = (head * 2 + side) * half + i;
                out.extend_from_slice(&values[row * width..][..width]);
            }
        }
    }
    out
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let array = mlxcel_core::from_slice_f32(values, &[values.len() as i32]);
    let array = mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
}

/// ggml's Q8_0: a float16 scale and 32 signed bytes per block.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in values.chunks_exact(32) {
        let peak = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = peak / 127.0;
        out.extend(f16_bytes(&[scale]));
        out.extend(block.iter().map(|v| (v / scale).round() as i8 as u8));
    }
    out
}

/// ggml's Q4_0: a float16 scale and 32 codes, the first 16 in the low nibbles.
fn q4_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in values.chunks_exact(32) {
        let peak = block
            .iter()
            .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        let scale = peak / -8.0;
        out.extend(f16_bytes(&[scale]));
        let code = |v: f32| (v / scale + 8.5).clamp(0.0, 15.0) as u8;
        out.extend((0..16).map(|i| code(block[i]) | code(block[i + 16]) << 4));
    }
    out
}

/// Blocks of 256 weights with random codes, scales and mins, which the digits of
/// `values` provide. They stand for other weights than `values`: a real encoder
/// would be long, and would leave most codes and scales out.
///
/// `factors` gives the place and the exponent of the float16 numbers that the
/// scales of a block share. The exponents keep the weights at about a tenth. The
/// mantissas are random, so the products with the scales do not fit float16.
fn random_blocks(values: &[f32], bytes: usize, factors: &[(usize, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in values.chunks_exact(256) {
        let digits = chunk[..bytes].iter().map(|v| (v * 512.0) as i32 as u8);
        let mut block: Vec<u8> = digits.collect();
        for &(at, exponent) in factors {
            block[at + 1] = exponent << 2 | block[at + 1] & 3;
        }
        out.extend(block);
    }
    out
}

/// A GGUF tensor type id and its encoder.
type Encoding = (u32, fn(&[f32]) -> Vec<u8>);
const F32: Encoding = (0, |v| v.iter().flat_map(|x| x.to_le_bytes()).collect());
const Q4_0: Encoding = (2, q4_0);
const Q8_0: Encoding = (8, q8_0);
const Q4_K: Encoding = (12, |v| random_blocks(v, 144, &[(0, 3), (2, 6)]));
const Q5_K: Encoding = (13, |v| random_blocks(v, 176, &[(0, 2), (2, 6)]));
const Q6_K: Encoding = (14, |v| random_blocks(v, 210, &[(208, 1)]));
const IQ4_XS: Encoding = (23, |v| random_blocks(v, 136, &[(0, 1)]));

/// Decode a tensor the way `dequantize_row_*` in ggml's `ggml-quants.c` does.
/// This is the reference for the converter, so it shares no code with it.
fn decode(kind: u32, data: &[u8]) -> Vec<f32> {
    let (bytes, block): (usize, fn(&[u8]) -> Vec<f32>) = match kind {
        0 => return floats(data),
        12 => (144, decode_q4_k_or_q5_k),
        13 => (176, decode_q4_k_or_q5_k),
        14 => (210, decode_q6_k),
        23 => (136, decode_iq4_xs),
        _ => panic!("no decoder for ggml type {kind}"),
    };
    data.chunks_exact(bytes).flat_map(block).collect()
}

/// The float16 at byte `at`, which has to be a normal number.
fn f16_at(block: &[u8], at: usize) -> f32 {
    let bits = u32::from(u16::from_le_bytes([block[at], block[at + 1]]));
    assert!((1..31).contains(&(bits >> 10 & 31)), "{bits:#x}");
    // The exponent has a bias of 15 there and one of 127 in float32.
    f32::from_bits((bits & 0x8000) << 16 | ((bits & 0x7fff) << 13) + ((127 - 15) << 23))
}

/// Two float16 factors, eight 6-bit scales and mins in 12 bytes, then for Q5_K
/// 32 bytes with the fifth bits, then 128 bytes with the other four.
fn decode_q4_k_or_q5_k(block: &[u8]) -> Vec<f32> {
    let (d, dmin) = (f16_at(block, 0), f16_at(block, 2));
    let packed = &block[4..16];
    let (fifth, nibbles) = block[16..].split_at(block.len() - 16 - 128);
    let mut out = Vec::new();
    for group in 0..8 {
        // `get_scale_min_k4`.
        let (scale, min) = if group < 4 {
            (packed[group] & 63, packed[group + 4] & 63)
        } else {
            (
                packed[group + 4] & 15 | packed[group - 4] >> 6 << 4,
                packed[group + 4] >> 4 | packed[group] >> 6 << 4,
            )
        };
        let (scale, min) = (d * f32::from(scale), dmin * f32::from(min));
        for i in 0..32 {
            let mut code = nibbles[group / 2 * 32 + i] >> (group % 2 * 4) & 15;
            if !fifth.is_empty() {
                code += (fifth[i] >> group & 1) * 16;
            }
            out.push(scale * f32::from(code) - min);
        }
    }
    out
}

/// 128 bytes with the low four bits, 64 with the high two, sixteen signed scales
/// and their float16 factor. Either half of the block has four runs of 32 codes.
fn decode_q6_k(block: &[u8]) -> Vec<f32> {
    let d = f16_at(block, 208);
    let weight = |i: usize| {
        let (half, run, at) = (i / 128, i / 32 % 4, i % 32);
        let low = block[half * 64 + run % 2 * 32 + at] >> (run / 2 * 4) & 15;
        let high = block[128 + half * 32 + at] >> (run * 2) & 3;
        let scale = d * f32::from(block[192 + i / 16] as i8);
        scale * (f32::from(high * 16 + low) - 32.0)
    };
    (0..256).map(weight).collect()
}

/// A float16 factor, the high two bits of eight scales in 2 bytes and their low
/// four bits in 4, then 128 bytes of codes.
fn decode_iq4_xs(block: &[u8]) -> Vec<f32> {
    // `kvalues_iq4nl`.
    const VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let d = f16_at(block, 0);
    let high_bits = u16::from_le_bytes([block[2], block[3]]);
    let weight = |i: usize| {
        let (group, at) = (i / 32, i % 32);
        let low = block[4 + group / 2] >> (group % 2 * 4) & 15;
        let high = (high_bits >> (group * 2) & 3) as u8;
        let scale = d * (f32::from(high * 16 + low) - 32.0);
        let code = block[8 + group * 16 + at % 16] >> (at / 16 * 4) & 15;
        scale * f32::from(VALUES[usize::from(code)])
    };
    (0..256).map(weight).collect()
}

/// The converter's unit tests use the same file: random blocks, and what the
/// official `gguf` package decodes from them.
#[test]
fn the_reference_decoder_agrees_with_ggml() {
    let fixture = include_str!("../src/lib/mlxcel-gguf/testdata/ggml_blocks.json");
    let fixture: Value = serde_json::from_str(fixture).unwrap();
    for (name, (kind, _)) in [
        ("Q4_K", Q4_K),
        ("Q5_K", Q5_K),
        ("Q6_K", Q6_K),
        ("IQ4_XS", IQ4_XS),
    ] {
        let entry = &fixture["types"][name];
        let hex = entry["blocks"].as_str().unwrap();
        let data: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let expected = entry["sixteenths"].as_array().unwrap().iter();
        let expected: Vec<f32> = expected
            .map(|v| v.as_i64().unwrap() as f32 / 16.0)
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(decode(kind, &data), expected, "{name}");
    }
}

/// Write `weights` as llama.cpp's exporter does. `encoding` picks the type of
/// each matrix; vectors stay float32.
fn write_gguf(path: &Path, arch: &str, weights: &Weights, encoding: impl Fn(&str) -> Encoding) {
    let string = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let mut metadata: Vec<Vec<u8>> = Vec::new();
    let mut entry = |key: &str, kind: u32, value: Vec<u8>| {
        let mut out = Vec::new();
        string(&mut out, key);
        out.extend(kind.to_le_bytes());
        out.extend(value);
        metadata.push(out);
    };
    let text = |s: &str| {
        let mut out = Vec::new();
        string(&mut out, s);
        out
    };
    let array = |kind: u32, len: usize, items: Vec<u8>| {
        [&kind.to_le_bytes()[..], &(len as u64).to_le_bytes(), &items].concat()
    };
    entry("general.architecture", 8, text(arch));
    let (width, ffn, head_dim) = sizes(weights);
    for (key, value) in [
        ("block_count", LAYERS),
        ("context_length", 512),
        ("embedding_length", width),
        ("feed_forward_length", ffn),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", head_dim),
        ("attention.value_length", head_dim),
    ] {
        let value = (value as u32).to_le_bytes().to_vec();
        entry(&format!("{arch}.{key}"), 4, value);
    }
    let epsilon = format!("{arch}.attention.layer_norm_rms_epsilon");
    entry(&epsilon, 6, 1e-6f32.to_le_bytes().to_vec());
    let theta = format!("{arch}.rope.freq_base");
    entry(&theta, 6, 50_000f32.to_le_bytes().to_vec());

    // Letters, four digits, one merged pair and one end token.
    let tokens: Vec<String> = ('a'..='z')
        .chain('0'..='3')
        .map(String::from)
        .chain(["ab".to_owned(), "<|im_end|>".to_owned()])
        .collect();
    assert_eq!(tokens.len(), VOCAB);
    let types = (0..VOCAB).flat_map(|i| if i == VOCAB - 1 { 3i32 } else { 1 }.to_le_bytes());
    entry("tokenizer.ggml.model", 8, text("gpt2"));
    entry("tokenizer.ggml.pre", 8, text("smollm"));
    let items = tokens.iter().flat_map(|t| text(t)).collect();
    entry("tokenizer.ggml.tokens", 9, array(8, VOCAB, items));
    entry(
        "tokenizer.ggml.token_type",
        9,
        array(5, VOCAB, types.collect()),
    );
    entry("tokenizer.ggml.merges", 9, array(8, 1, text("a b")));
    let eos = (VOCAB as u32 - 1).to_le_bytes().to_vec();
    entry("tokenizer.ggml.eos_token_id", 4, eos);

    let mut table = Vec::new();
    let mut data = Vec::new();
    for (name, (shape, values)) in weights {
        let heads = match name.rsplit('.').nth(1) {
            Some("q_proj") if arch == "llama" => Some(HEADS),
            Some("k_proj") if arch == "llama" => Some(KV_HEADS),
            _ => None,
        };
        let values = match heads {
            Some(heads) => exporter_permute(values, shape[0], heads),
            None => values.clone(),
        };
        let (kind, encode) = if shape.len() == 2 {
            encoding(name)
        } else {
            F32
        };
        string(&mut table, &gguf_name(name));
        table.extend((shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            table.extend((dim as u64).to_le_bytes());
        }
        table.extend(kind.to_le_bytes());
        table.extend((data.len() as u64).to_le_bytes());
        data.extend(encode(&values));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((weights.len() as u64).to_le_bytes());
    out.extend((metadata.len() as u64).to_le_bytes());
    out.extend(metadata.concat());
    out.extend(table);
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

/// Write `weights` as a Hugging Face checkpoint, with a hand-written config.
fn write_checkpoint(dir: &Path, arch: &str, weights: &Weights, tokenizer: &Path) {
    std::fs::create_dir(dir).unwrap();
    let tensors: Vec<(&String, &Vec<usize>, Vec<u8>)> = weights
        .iter()
        .map(|(name, (shape, values))| (name, shape, f16_bytes(values)))
        .collect();
    let views = tensors.iter().map(|(name, shape, bytes)| {
        let view = TensorView::new(Dtype::F16, shape.to_vec(), bytes).unwrap();
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    let (width, ffn, head_dim) = sizes(weights);
    let config = json!({
        "model_type": arch,
        "hidden_size": width,
        "intermediate_size": ffn,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "vocab_size": VOCAB,
        "max_position_embeddings": 512,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(tokenizer.join(name), dir.join(name)).unwrap();
    }
}

/// The logits of every position of `runs`, which go through one KV cache one
/// after the other.
fn logits_of_runs(dir: &Path, runs: &[&[i32]]) -> Vec<Vec<f32>> {
    let (model, _) = mlxcel::load_model(dir).unwrap();
    let mut caches = LanguageModel::make_caches(&model);
    let forward = |tokens: &[i32]| {
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let out = LanguageModel::forward(&model, &input, &mut caches, None);
        let out = mlxcel_core::astype(&out, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&out);
        let out = floats(&mlxcel_core::array_to_raw_bytes(&out));
        assert_eq!(out.len(), tokens.len() * VOCAB);
        assert!(out.iter().all(|v| v.is_finite()));
        out
    };
    runs.iter().copied().map(forward).collect()
}

/// The logits of every prompt position.
fn logits(dir: &Path) -> Vec<f32> {
    logits_of_runs(dir, &[&PROMPT]).remove(0)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Mean absolute difference, relative to the spread of the reference.
fn distance(reference: &[f32], other: &[f32]) -> f32 {
    let n = reference.len() as f32;
    let mean = reference.iter().sum::<f32>() / n;
    let spread = reference.iter().map(|v| (v - mean).abs()).sum::<f32>() / n;
    let off = reference.iter().zip(other).map(|(a, b)| (a - b).abs());
    off.sum::<f32>() / n / spread
}

struct Case {
    root: tempfile::TempDir,
    weights: Weights,
}

impl Case {
    fn new(arch: &str) -> Self {
        Self::of_width(arch, 64)
    }

    fn of_width(arch: &str, width: usize) -> Self {
        Self {
            root: tempfile::tempdir().unwrap(),
            weights: random_weights(arch, width),
        }
    }

    /// Write a GGUF with this encoding and convert it.
    fn converted(&self, name: &str, arch: &str, encoding: impl Fn(&str) -> Encoding) -> PathBuf {
        let input = self.root.path().join(format!("{name}.gguf"));
        write_gguf(&input, arch, &self.weights, encoding);
        let output = self.root.path().join(name);
        let options = ConvertOptions {
            input,
            output: output.clone(),
            tokenizer: None,
        };
        convert(&options, |_, _| {}).unwrap();
        output
    }

    /// The weights that the GGUF of [`Self::converted`] stands for.
    ///
    /// `write_gguf` puts the rows of a head in another order before it encodes
    /// them. As every row is encoded on its own, that gives the blocks that are
    /// decoded here, in the other order.
    fn decoded(&self, encoding: impl Fn(&str) -> Encoding) -> Weights {
        let decoded = self.weights.iter().map(|(name, (shape, values))| {
            let (kind, encode) = if shape.len() == 2 {
                encoding(name)
            } else {
                F32
            };
            let values = decode(kind, &encode(values));
            (name.clone(), (shape.clone(), values))
        });
        decoded.collect()
    }
}

#[test]
fn a_converted_model_computes_what_the_original_computes() {
    for arch in ["llama", "qwen2", "qwen3"] {
        let case = Case::new(arch);
        let float = case.converted("float", arch, |_| F32);
        let original = case.root.path().join("original");
        write_checkpoint(&original, arch, &case.weights, &float);
        let reference = logits(&original);
        assert_eq!(
            logits(&float),
            reference,
            "{arch}: the same float16 weights"
        );

        // Only the rounding of the weights may show in the quantized models.
        // Some files leave part of the modules unquantized. Both halves of one
        // division together show every module both ways.
        let half = ["embed_tokens", "q_proj", "k_proj", "up_proj"];
        for quantized in [true, false] {
            let name = format!("partly-{quantized}");
            let partly = case.converted(&name, arch, |name| {
                let in_half = half.iter().any(|module| name.contains(module));
                if in_half == quantized { Q8_0 } else { F32 }
            });
            let partly = distance(&reference, &logits(&partly));
            assert!(
                0.0 < partly && partly < 0.05,
                "{arch} {name}: off by {partly}"
            );
        }
        let eight = distance(&reference, &logits(&case.converted("q8", arch, |_| Q8_0)));
        assert!(eight < 0.05, "{arch}: Q8_0 is off by {eight}");
        let four = distance(&reference, &logits(&case.converted("q4", arch, |_| Q4_0)));
        assert!(eight < four && four < 0.5, "{arch}: Q4_0 is off by {four}");
    }
}

// Set the process-wide opt-in only in a child, not under parallel tests.
#[test]
fn mixed_k_quants_with_fused_prefill_enabled() {
    let result = Command::new(std::env::current_exe().unwrap())
        .env("MLXCEL_ENABLE_FUSED_CAUSAL_PREFILL_ATTENTION", "1")
        .args([
            "--exact",
            "mixed_k_quants_compute_what_their_blocks_stand_for",
            "--nocapture",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
        "{result:?}"
    );
}

/// K-quant and IQ4 tensors mixed as in the files of llama.cpp, against a float16
/// checkpoint of the weights that the same blocks stand for.
///
/// Ten tokens at once go through the kernels for many rows, and the one after
/// them through those for a single row. The latter also depends on the keys and
/// values that the former left in the cache.
#[test]
fn mixed_k_quants_compute_what_their_blocks_stand_for() {
    let runs: [&[i32]; 2] = [&[3, 17, 8, 29, 1, 11, 24, 6, 30, 14], &[21]];
    // Where every code is carried over, only the scales, the biases and the
    // activations are rounded, to the 11 bits of float16. Traced through the two
    // layers, that comes to an estimated 0.4%. Q6_K is also rounded to 8 bits, by
    // up to 1/510 of the range of a group. That is as much as in a Q8_0 tensor,
    // and gets the bound that the test above has for those; the estimate is 1%.
    for (arch, most, some, bound) in [
        ("llama", Q4_K, Q6_K, 0.05),
        ("qwen2", Q5_K, Q6_K, 0.05),
        ("qwen3", IQ4_XS, Q5_K, 0.02),
    ] {
        // Q, K and V are of one type in the first layer and of two in the second,
        // which are loaded in different ways.
        let encoding = |name: &str| match name.strip_prefix("model.layers.1.") {
            Some("self_attn.v_proj.weight" | "mlp.down_proj.weight") => some,
            // The prefill launcher shares one layout across QKV and O.
            // Exercise the fallback with a uniform QKV but a wider O.
            None if arch == "llama" && name == "model.layers.0.self_attn.o_proj.weight" => some,
            None if name == "lm_head.weight" => some,
            _ => most,
        };
        let case = Case::of_width(arch, 256);
        let converted = case.converted("converted", arch, encoding);
        let checkpoint = |name: &str, weights: &Weights| {
            let dir = case.root.path().join(name);
            write_checkpoint(&dir, arch, weights, &converted);
            logits_of_runs(&dir, &runs)
        };
        let mut weights = case.decoded(encoding);
        let reference = checkpoint("reference", &weights);
        // The kind of mistake that the bound is there for: in a single matrix,
        // neighbouring groups have each other's weights.
        let (_, values) = weights
            .get_mut("model.layers.0.mlp.down_proj.weight")
            .unwrap();
        for groups in values.chunks_exact_mut(64) {
            groups.rotate_left(32);
        }
        let mistaken = checkpoint("mistaken", &weights);
        let converted = logits_of_runs(&converted, &runs);
        for (i, run) in ["the prompt", "the next token"].into_iter().enumerate() {
            let off = distance(&reference[i], &converted[i]);
            assert!(off < bound, "{arch}, {run}: off by {off}");
            let off = distance(&reference[i], &mistaken[i]);
            assert!(off > 0.2, "{arch}, {run}: a mistake only shows as {off}");
        }
    }
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Load a checkpoint and return what the loader logs at `warn`.
fn load_warnings(dir: &Path) -> String {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        mlxcel::load_model(dir).unwrap();
    });
    String::from_utf8(log.0.lock().unwrap().clone()).unwrap()
}

/// A mixed-precision checkpoint names the modules that differ in `config.json`.
/// Loading it must not raise the alarm that is meant for metadata that is
/// wrong, and wrong metadata must still raise it.
#[test]
fn declared_mixed_precision_loads_without_a_false_alarm() {
    const ALARM: &str = "quantized layout does not match declared metadata";
    let case = Case::new("llama");
    let mixed = |name: &str| {
        if name.contains("embed_tokens") || name.contains("down_proj") {
            Q8_0
        } else {
            Q4_0
        }
    };
    let dir = case.converted("mixed", "llama", mixed);
    let path = dir.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(config["quantization"]["bits"], 4);
    assert_eq!(config["quantization"]["model.embed_tokens"]["bits"], 8);
    let log = load_warnings(&dir);
    assert!(!log.contains(ALARM), "{log}");

    let undeclared = json!({"group_size": 32, "bits": 4});
    config["quantization"] = undeclared.clone();
    config["quantization_config"] = undeclared;
    std::fs::write(&path, config.to_string()).unwrap();
    let log = load_warnings(&dir);
    assert!(
        log.contains(ALARM) && log.contains("model.embed_tokens"),
        "{log}"
    );
}

fn run_convert(args: &[&std::ffi::OsStr]) -> (bool, String) {
    let (path, resolution) = resolve_repo_binary("mlxcel");
    let out = Command::new(&path)
        .arg("convert")
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {path:?}: {e}\n{resolution}"));
    let text = [out.stdout, out.stderr].concat();
    (out.status.success(), String::from_utf8(text).unwrap())
}

#[test]
fn the_command_converts_once_and_explains_refusals() {
    let case = Case::new("qwen3");
    let input = case.root.path().join("model.gguf");
    let output = case.root.path().join("model");
    write_gguf(&input, "qwen3", &case.weights, |_| Q8_0);
    let args = [
        "-m".as_ref(),
        input.as_os_str(),
        "-o".as_ref(),
        output.as_os_str(),
    ];

    let (ok, text) = run_convert(&args);
    assert!(ok, "{text}");
    assert!(text.contains("qwen3 model, 2 layers"), "{text}");
    assert!(
        text.contains(&format!("mlxcel run {}", output.display())),
        "{text}"
    );
    assert!(output.join("tokenizer.json").is_file());

    let (ok, text) = run_convert(&args);
    assert!(!ok && text.contains("already exists"), "{text}");

    let other = case.root.path().join("other.gguf");
    write_gguf(&other, "gemma3", &case.weights, |_| Q8_0);
    let target = case.root.path().join("other");
    let args = [
        "-m".as_ref(),
        other.as_os_str(),
        "-o".as_ref(),
        target.as_os_str(),
    ];
    let (ok, text) = run_convert(&args);
    assert!(
        !ok && text.contains("architecture 'gemma3' is not supported"),
        "{text}"
    );
    assert!(!target.exists());
}
