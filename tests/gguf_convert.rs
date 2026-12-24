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
const WIDTH: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const FFN: usize = 128;
const VOCAB: usize = 32;
const PROMPT: [i32; 6] = [3, 17, 8, 29, 1, 11];

/// Width of an attention head. Llama (as in Mistral Nemo) and Qwen3 may set it
/// apart from the width of the model.
fn head_dim(arch: &str) -> usize {
    match arch {
        "qwen2" => WIDTH / HEADS,
        _ => WIDTH / HEADS * 2,
    }
}

/// Hugging Face name to shape and row-major values.
type Weights = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Random weights for one architecture, in multiples of 1/1024 so that float16
/// holds them exactly.
fn random_weights(arch: &str) -> Weights {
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
    let (q, kv) = (HEADS * head_dim(arch), KV_HEADS * head_dim(arch));
    add("model.embed_tokens.weight".into(), &[VOCAB, WIDTH], 2.0);
    add("lm_head.weight".into(), &[VOCAB, WIDTH], 2.0);
    add("model.norm.weight".into(), &[WIDTH], 4.0);
    for layer in 0..LAYERS {
        let name = |suffix: &str| format!("model.layers.{layer}.{suffix}");
        add(name("self_attn.q_proj.weight"), &[q, WIDTH], 1.0);
        add(name("self_attn.k_proj.weight"), &[kv, WIDTH], 1.0);
        add(name("self_attn.v_proj.weight"), &[kv, WIDTH], 1.0);
        add(name("self_attn.o_proj.weight"), &[WIDTH, q], 1.0);
        add(name("mlp.gate_proj.weight"), &[FFN, WIDTH], 1.0);
        add(name("mlp.up_proj.weight"), &[FFN, WIDTH], 1.0);
        add(name("mlp.down_proj.weight"), &[WIDTH, FFN], 1.0);
        add(name("input_layernorm.weight"), &[WIDTH], 4.0);
        add(name("post_attention_layernorm.weight"), &[WIDTH], 4.0);
        if arch == "qwen2" {
            add(name("self_attn.q_proj.bias"), &[q], 1.0);
            add(name("self_attn.k_proj.bias"), &[kv], 1.0);
            add(name("self_attn.v_proj.bias"), &[kv], 1.0);
        }
        if arch == "qwen3" {
            add(name("self_attn.q_norm.weight"), &[head_dim(arch)], 4.0);
            add(name("self_attn.k_norm.weight"), &[head_dim(arch)], 4.0);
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

/// A GGUF tensor type id and its encoder.
type Encoding = (u32, fn(&[f32]) -> Vec<u8>);
const F32: Encoding = (0, |v| v.iter().flat_map(|x| x.to_le_bytes()).collect());
const Q4_0: Encoding = (2, q4_0);
const Q8_0: Encoding = (8, q8_0);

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
    for (key, value) in [
        ("block_count", LAYERS),
        ("context_length", 512),
        ("embedding_length", WIDTH),
        ("feed_forward_length", FFN),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", head_dim(arch)),
        ("attention.value_length", head_dim(arch)),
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
    let config = json!({
        "model_type": arch,
        "hidden_size": WIDTH,
        "intermediate_size": FFN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": head_dim(arch),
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

/// The logits of every prompt position.
fn logits(dir: &Path) -> Vec<f32> {
    let (model, _) = mlxcel::load_model(dir).unwrap();
    let mut caches = LanguageModel::make_caches(&model);
    let prompt = mlxcel_core::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
    let out = LanguageModel::forward(&model, &prompt, &mut caches, None);
    let out = mlxcel_core::astype(&out, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&out);
    let out: Vec<f32> = mlxcel_core::array_to_raw_bytes(&out)
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(out.len(), PROMPT.len() * VOCAB);
    assert!(out.iter().all(|v| v.is_finite()));
    out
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
        Self {
            root: tempfile::tempdir().unwrap(),
            weights: random_weights(arch),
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
