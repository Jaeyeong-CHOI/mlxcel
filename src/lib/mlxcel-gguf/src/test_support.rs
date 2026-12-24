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

//! Builds GGUF files for the tests.

use std::path::PathBuf;

use tempfile::TempDir;

use crate::blocks::GgmlType;

/// A metadata value and its GGUF type.
#[derive(Clone)]
pub enum Meta {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
    /// Any type id followed by these bytes.
    Raw(u32, Vec<u8>),
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn array(out: &mut Vec<u8>, element: u32, len: usize, bytes: impl IntoIterator<Item = u8>) {
    out.extend(9u32.to_le_bytes());
    out.extend(element.to_le_bytes());
    out.extend((len as u64).to_le_bytes());
    out.extend(bytes);
}

impl Meta {
    pub fn strs(items: &[&str]) -> Self {
        Self::Strs(items.iter().map(|&s| s.to_owned()).collect())
    }

    fn write(&self, out: &mut Vec<u8>) {
        let mut scalar = |id: u32, bytes: &[u8]| {
            out.extend(id.to_le_bytes());
            out.extend(bytes);
        };
        match self {
            Self::U32(v) => scalar(4, &v.to_le_bytes()),
            Self::I32(v) => scalar(5, &v.to_le_bytes()),
            Self::F32(v) => scalar(6, &v.to_le_bytes()),
            Self::Bool(v) => scalar(7, &[u8::from(*v)]),
            Self::Raw(id, bytes) => scalar(*id, bytes),
            Self::Str(v) => {
                out.extend(8u32.to_le_bytes());
                string(out, v);
            }
            Self::Strs(v) => {
                let mut bytes = Vec::new();
                v.iter().for_each(|s| string(&mut bytes, s));
                array(out, 8, v.len(), bytes);
            }
            Self::I32s(v) => array(out, 5, v.len(), v.iter().flat_map(|x| x.to_le_bytes())),
            Self::F32s(v) => array(out, 6, v.len(), v.iter().flat_map(|x| x.to_le_bytes())),
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    /// ggml order, input width first.
    pub dims: Vec<u64>,
    pub kind: GgmlType,
    pub data: Vec<u8>,
}

/// A GGUF file under construction. Fields are public so that a test can break
/// any of them.
#[derive(Clone)]
pub struct Builder {
    pub version: u32,
    pub alignment: u64,
    pub meta: Vec<(String, Meta)>,
    pub tensors: Vec<Tensor>,
}

impl Builder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            meta: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Set a metadata key, replacing an earlier value.
    pub fn set(mut self, key: &str, value: Meta) -> Self {
        self = self.unset(key);
        self.meta.push((key.to_owned(), value));
        self
    }

    pub fn unset(mut self, key: &str) -> Self {
        self.meta.retain(|(k, _)| k != key);
        self
    }

    /// Add a tensor, replacing an earlier one of the same name.
    pub fn tensor(mut self, name: &str, dims: &[u64], kind: GgmlType, data: Vec<u8>) -> Self {
        self = self.without(name);
        self.tensors.push(Tensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            kind,
            data,
        });
        self
    }

    pub fn without(mut self, name: &str) -> Self {
        self.tensors.retain(|t| t.name != name);
        self
    }

    /// The header up to the tensor data, without the final padding.
    pub fn header(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            string(&mut out, key);
            value.write(&mut out);
        }
        let mut offset = 0u64;
        for t in &self.tensors {
            string(&mut out, &t.name);
            out.extend((t.dims.len() as u32).to_le_bytes());
            t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
            out.extend(t.kind.0.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += (t.data.len() as u64).next_multiple_of(self.alignment);
        }
        out
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = self.header();
        for t in &self.tensors {
            out.resize(out.len().next_multiple_of(self.alignment as usize), 0);
            out.extend(&t.data);
        }
        out
    }

    /// Write the file into a new temporary directory.
    pub fn write(&self) -> (TempDir, PathBuf) {
        write_file(&self.bytes())
    }
}

pub fn write_file(bytes: &[u8]) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("model.gguf");
    std::fs::write(&path, bytes).expect("the test file is written");
    (dir, path)
}

/// A deterministic source of test data.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }

    /// Values in [-1, 1) that float16 holds exactly.
    pub fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() % 2048) as f32 / 1024.0 - 1.0)
            .collect()
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Width, heads, KV heads and FFN width of [`tiny_model`].
pub const WIDTH: u64 = 256;
pub const HEADS: u64 = 4;
pub const KV_HEADS: u64 = 2;
pub const FFN: u64 = 512;
pub const HEAD_DIM: u64 = WIDTH / HEADS;

/// Tokens of [`tiny_model`]: byte-level pieces, one merge result, an unused
/// padding row and the special tokens.
pub const TOKENS: [&str; 8] = [
    "a",
    "b",
    "Ġ",
    "ab",
    "[PAD4]",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
];

/// A complete one-layer model of architecture `arch` with float32 weights.
pub fn tiny_model(arch: &str) -> Builder {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut b = Builder::new()
        .set("general.architecture", Meta::Str(arch.to_owned()))
        .set("general.type", Meta::Str("model".to_owned()))
        .set(&key("block_count"), Meta::U32(1))
        .set(&key("context_length"), Meta::U32(4096))
        .set(&key("embedding_length"), Meta::U32(WIDTH as u32))
        .set(&key("feed_forward_length"), Meta::U32(FFN as u32))
        .set(&key("attention.head_count"), Meta::U32(HEADS as u32))
        .set(&key("attention.head_count_kv"), Meta::U32(KV_HEADS as u32))
        .set(&key("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5))
        .set(&key("rope.freq_base"), Meta::F32(10000.0))
        .set("tokenizer.ggml.model", Meta::Str("gpt2".to_owned()))
        .set("tokenizer.ggml.pre", Meta::Str("smollm".to_owned()))
        .set("tokenizer.ggml.tokens", Meta::strs(&TOKENS))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 5, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b"]))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(5))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(6));
    let mut rng = Rng(1);
    let mut add = |name: &str, dims: &[u64]| {
        let n = dims.iter().product::<u64>() as usize;
        let data = f32_bytes(&rng.floats(n));
        b = b.clone().tensor(name, dims, GgmlType::F32, data);
    };
    let kv = KV_HEADS * HEAD_DIM;
    add("token_embd.weight", &[WIDTH, TOKENS.len() as u64]);
    add("output_norm.weight", &[WIDTH]);
    for (name, dims) in [
        ("attn_q", [WIDTH, WIDTH]),
        ("attn_k", [WIDTH, kv]),
        ("attn_v", [WIDTH, kv]),
        ("attn_output", [WIDTH, WIDTH]),
        ("ffn_gate", [WIDTH, FFN]),
        ("ffn_down", [FFN, WIDTH]),
        ("ffn_up", [WIDTH, FFN]),
    ] {
        add(&format!("blk.0.{name}.weight"), &dims);
    }
    add("blk.0.attn_norm.weight", &[WIDTH]);
    add("blk.0.ffn_norm.weight", &[WIDTH]);
    match arch {
        "qwen2" => {
            add("blk.0.attn_q.bias", &[WIDTH]);
            add("blk.0.attn_k.bias", &[kv]);
            add("blk.0.attn_v.bias", &[kv]);
        }
        "qwen3" => {
            add("blk.0.attn_q_norm.weight", &[HEAD_DIM]);
            add("blk.0.attn_k_norm.weight", &[HEAD_DIM]);
        }
        _ => {}
    }
    b
}
