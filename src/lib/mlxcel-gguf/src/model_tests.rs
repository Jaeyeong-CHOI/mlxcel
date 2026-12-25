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

use super::*;
use crate::test_support::{Builder, HEADS, KV_HEADS, Meta, f32_bytes, tiny_model};

fn open(b: &Builder) -> GgufFile {
    let (_dir, path) = b.write();
    GgufFile::open(&path).unwrap()
}

fn read(b: &Builder) -> Result<Model> {
    let gguf = open(b);
    let model = Model::read(&gguf)?;
    model.map_tensors(&gguf).map(|_| model)
}

fn refusal(b: &Builder) -> String {
    read(b).expect_err("the model must be refused").to_string()
}

#[test]
fn describes_each_architecture_in_hugging_face_terms() {
    for (arch, class) in [
        ("llama", "LlamaForCausalLM"),
        ("qwen2", "Qwen2ForCausalLM"),
        ("qwen3", "Qwen3ForCausalLM"),
    ] {
        let config = read(&tiny_model(arch)).unwrap().config();
        assert_eq!(config["model_type"], arch);
        assert_eq!(config["architectures"], json!([class]));
        for (key, value) in [
            ("hidden_size", 256),
            ("intermediate_size", 512),
            ("num_hidden_layers", 1),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 2),
            ("head_dim", 64),
            ("vocab_size", 8),
            ("max_position_embeddings", 4096),
        ] {
            assert_eq!(config[key], value, "{arch} {key}");
        }
        assert_eq!(config["rms_norm_eps"], 1e-5);
        assert_eq!(config["rope_theta"], 10000.0);
        assert_eq!(config["tie_word_embeddings"], true);
        assert!(config.get("rope_scaling").is_none());
    }
}

#[test]
fn a_separate_output_matrix_unties_the_embeddings() {
    let b = tiny_model("llama");
    let output = b.tensors.iter().find(|t| t.name == "token_embd.weight");
    let output = output.unwrap().clone();
    let b = b.tensor("output.weight", &output.dims, output.kind, output.data);
    assert_eq!(
        read(&b).unwrap().config()["tie_word_embeddings"],
        false,
        "an output matrix is present"
    );
}

#[test]
fn an_explicit_head_width_wins_over_the_quotient() {
    // Qwen3-0.6B has 16 heads of 128 in a model 1024 wide, and in small test
    // models a single head is wider than the model.
    for width in [128, 512] {
        let b = tiny_model("qwen3").set("qwen3.attention.key_length", Meta::U32(width));
        let gguf = open(&b);
        let model = Model::read(&gguf).unwrap();
        assert_eq!(model.config()["head_dim"], width);
        let wrong_shape = model.map_tensors(&gguf).unwrap_err().to_string();
        assert!(wrong_shape.contains("has shape"), "{wrong_shape}");
    }
}

#[test]
fn only_llama_heads_are_interleaved() {
    for (arch, q, k) in [
        ("llama", Some(HEADS), Some(KV_HEADS)),
        ("qwen2", None, None),
        ("qwen3", None, None),
    ] {
        let gguf = open(&tiny_model(arch));
        let targets = Model::read(&gguf).unwrap().map_tensors(&gguf).unwrap();
        for target in targets.into_iter().flatten() {
            let expected = match target.module.rsplit('.').next().unwrap() {
                "q_proj" => q,
                "k_proj" => k,
                _ => None,
            };
            assert_eq!(target.interleaved_heads, expected, "{arch} {target:?}");
        }
    }
}

/// `config.json` can only say that all attention or all MLP projections have a
/// bias. mlxcel ignores the biases of Q, K and V when one of them has none, so
/// a file that mixes them must not pass.
#[test]
fn llama_biases_come_in_groups() {
    let with_biases = |names: &[&str]| {
        names.iter().fold(tiny_model("llama"), |b, name| {
            let weight = format!("blk.0.{name}.weight");
            let rows = b.tensors.iter().find(|t| t.name == weight).unwrap().dims[1];
            let zeros = vec![0; rows as usize * 4];
            b.tensor(&format!("blk.0.{name}.bias"), &[rows], GgmlType::F32, zeros)
        })
    };
    let attention = ["attn_q", "attn_k", "attn_v", "attn_output"];
    let mlp = ["ffn_gate", "ffn_down", "ffn_up"];
    for (names, on_attention, on_mlp) in [
        (&[][..], false, false),
        (&attention, true, false),
        (&mlp, false, true),
    ] {
        let config = read(&with_biases(names)).unwrap().config();
        assert_eq!(config["attention_bias"], on_attention, "{names:?}");
        assert_eq!(config["mlp_bias"], on_mlp, "{names:?}");
    }
    for group in [&attention[..], &mlp] {
        for i in 0..group.len() {
            let some = [&group[..i], &group[i + 1..]].concat();
            let message = refusal(&with_biases(&some));
            assert!(message.contains(".bias'"), "{some:?}: {message}");
        }
    }
}

#[test]
fn refuses_what_the_hugging_face_layout_cannot_express() {
    let llama = || tiny_model("llama");
    let set = |key: &str, value: Meta| llama().set(key, value);
    for (b, reason) in [
        (
            set("general.architecture", Meta::Str("gemma3".into())),
            "gemma3",
        ),
        (set("general.type", Meta::Str("mmproj".into())), "mmproj"),
        (set("split.count", Meta::Raw(2, vec![3, 0])), "split"),
        (set("prism.hadamard.version", Meta::U32(1)), "Hadamard"),
        (
            set("llama.expert_count", Meta::U32(8)),
            "mixture-of-experts",
        ),
        (
            set("llama.attention.causal", Meta::Bool(false)),
            "embedding",
        ),
        (set("llama.pooling_type", Meta::U32(3)), "embedding"),
        (set("llama.rope.dimension_count", Meta::U32(32)), "rotary"),
        (set("llama.attention.value_length", Meta::U32(32)), "widths"),
        (
            set("llama.rope.scaling.type", Meta::Str("yarn".into())),
            "yarn",
        ),
        (
            set("llama.attention.sliding_window", Meta::U32(4095)),
            "sliding window of 4095",
        ),
        // Nothing says that the context ends before the window does.
        (
            set("llama.attention.sliding_window", Meta::U32(4096)).unset("llama.context_length"),
            "sliding window of 4096",
        ),
        (
            llama().tensor(
                "blk.0.ffn_gate_exps.weight",
                &[4],
                GgmlType::F32,
                vec![0; 16],
            ),
            "ffn_gate_exps",
        ),
    ] {
        let message = refusal(&b);
        assert!(!message.starts_with("malformed"), "{message}");
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn refuses_inconsistent_hyperparameters() {
    let llama = || tiny_model("llama");
    let set = |key: &str, value: u32| llama().set(&format!("llama.{key}"), Meta::U32(value));
    let huge = || Meta::Raw(10, vec![0xff; 8]);
    let float = |key: &str, value: f32| llama().set(&format!("llama.{key}"), Meta::F32(value));
    let double = |key: &str, value: f64| {
        let value = Meta::Raw(12, value.to_le_bytes().to_vec());
        llama().set(&format!("llama.{key}"), value)
    };
    for (b, reason) in [
        (llama().unset("general.architecture"), "is missing"),
        (llama().unset("llama.block_count"), "is missing"),
        (llama().unset("llama.feed_forward_length"), "is missing"),
        (
            llama().unset("llama.attention.layer_norm_rms_epsilon"),
            "is missing",
        ),
        (llama().without("token_embd.weight"), "embedding is missing"),
        (
            llama().without("blk.0.ffn_up.weight"),
            "'blk.0.ffn_up.weight' is missing",
        ),
        (
            tiny_model("qwen2").without("blk.0.attn_k.bias"),
            "'blk.0.attn_k.bias' is missing",
        ),
        (
            tiny_model("qwen3").without("blk.0.attn_q_norm.weight"),
            "'blk.0.attn_q_norm.weight' is missing",
        ),
        (set("block_count", 0), "is 0"),
        (set("block_count", 2), "has only 11 tensors"),
        (set("block_count", u32::MAX), "has only 11 tensors"),
        (set("attention.head_count", 0), "is 0"),
        (
            set("attention.head_count", 3).unset("llama.attention.head_count_kv"),
            "does not divide into 3 heads",
        ),
        (set("attention.head_count_kv", 0), "cannot share 0"),
        (set("attention.head_count_kv", 3), "cannot share 3"),
        (set("attention.key_length", 0), "of width 0 are impossible"),
        (set("attention.key_length", 7), "of width 7 are impossible"),
        // Heads times width overflows.
        (
            set("attention.key_length", 64)
                .set("llama.attention.head_count", huge())
                .set("llama.attention.head_count_kv", huge()),
            "of width 64 are impossible",
        ),
        (set("attention.key_length", 32), "the metadata calls for"),
        (set("embedding_length", 128), "the metadata calls for"),
        (set("feed_forward_length", 256), "the metadata calls for"),
        (
            float("attention.layer_norm_rms_epsilon", 0.0),
            "rms_epsilon is 0, which is not a positive",
        ),
        (
            float("attention.layer_norm_rms_epsilon", -1.0),
            "rms_epsilon is -1, which is not a positive",
        ),
        (
            float("rope.freq_base", 0.0),
            "freq_base is 0, which is not a positive",
        ),
        (
            float("rope.freq_base", -10000.0),
            "freq_base is -10000, which is not a positive",
        ),
        // Positive, but zero or infinite as a float32.
        (
            double("attention.layer_norm_rms_epsilon", 1e-60),
            "which is not a positive float32",
        ),
        (
            double("rope.freq_base", 1e60),
            "which is not a positive float32",
        ),
    ] {
        let message = refusal(&b);
        assert!(message.starts_with("malformed"), "{message}");
        assert!(message.contains(reason), "{message}, not {reason}");
    }
}

/// Values that say "none" in the keys whose other values are refused.
#[test]
fn accepts_neutral_values() {
    for (key, value) in [
        ("split.count", Meta::Raw(2, vec![1, 0])),
        ("llama.expert_count", Meta::U32(0)),
        ("llama.pooling_type", Meta::U32(0)),
        ("llama.attention.causal", Meta::Bool(true)),
        ("llama.attention.value_length", Meta::U32(64)),
        ("llama.rope.dimension_count", Meta::U32(64)),
        ("llama.attention.sliding_window", Meta::U32(0)),
        // A window as long as the context, or longer, hides nothing.
        ("llama.attention.sliding_window", Meta::U32(4096)),
        ("llama.attention.sliding_window", Meta::U32(131_072)),
        // As small as Helium's, which has to stay accepted.
        ("llama.attention.layer_norm_rms_epsilon", Meta::F32(1e-8)),
        ("llama.rope.freq_base", Meta::F32(1.0)),
    ] {
        let gguf = open(&tiny_model("llama").set(key, value));
        let model = Model::read(&gguf).unwrap();
        assert!(model.unknown_keys(&gguf).is_empty(), "{key}");
        model.map_tensors(&gguf).unwrap();
    }
}

#[test]
fn reports_metadata_it_does_not_know() {
    let gguf = open(
        &tiny_model("llama")
            .set("llama.residual_scale", Meta::F32(0.5))
            .set("other.thing", Meta::U32(1))
            .set("general.author", Meta::Str("someone".into()))
            .set("quantize.imatrix.entries_count", Meta::U32(1))
            .set("mradermacher.quantized_by", Meta::Str("someone".into())),
    );
    assert_eq!(
        Model::read(&gguf).unwrap().unknown_keys(&gguf),
        ["llama.residual_scale", "other.thing"]
    );
    // The official Qwen1.5 files have this one.
    let known = tiny_model("qwen2").set("qwen2.use_parallel_residual", Meta::Bool(true));
    let known = open(&known);
    assert!(Model::read(&known).unwrap().unknown_keys(&known).is_empty());
}

/// The defaults and the precedence of the keys are those of `load_hparams` in
/// llama.cpp's `llama-model.cpp`.
#[test]
fn reads_linear_rope_scaling_as_llama_cpp_does() {
    let model = |kind: Option<&str>, factor: Option<f32>, old: Option<f32>| {
        let mut b = tiny_model("llama");
        if let Some(kind) = kind {
            b = b.set("llama.rope.scaling.type", Meta::Str(kind.into()));
        }
        for (key, value) in [("scaling.factor", factor), ("scale_linear", old)] {
            if let Some(value) = value {
                b = b.set(&format!("llama.rope.{key}"), Meta::F32(value));
            }
        }
        b
    };
    let (linear, none) = (Some("linear"), Some("none"));
    for (kind, factor, old, expected) in [
        (linear, Some(4.0), None, Some(4.0)),
        (None, Some(4.0), None, Some(4.0)),
        (None, None, Some(4.0), Some(4.0)),
        (linear, None, Some(2.5), Some(2.5)),
        (linear, Some(2.0), Some(4.0), Some(2.0)),
        (linear, None, None, None),
        (linear, Some(1.0), Some(4.0), None),
        (linear, Some(0.0), None, None),
        (None, None, Some(1.0), None),
        (none, Some(4.0), Some(4.0), None),
    ] {
        let config = read(&model(kind, factor, old)).unwrap().config();
        let expected = expected.map(|factor| json!({"rope_type": "linear", "factor": factor}));
        assert_eq!(
            config.get("rope_scaling"),
            expected.as_ref(),
            "{kind:?} {factor:?} {old:?}"
        );
    }
    assert!(refusal(&model(None, Some(-2.0), None)).starts_with("malformed"));
}

/// The table as `LlamaModel.generate_extra_tensors` of llama.cpp's converter
/// computes it, in float32 like the original.
fn exported_rope_factors(factor: f32, low: f32, high: f32, theta: f32, dim: usize) -> Vec<f32> {
    let context = 8192.0f32;
    (0..dim)
        .step_by(2)
        .map(|i| {
            let frequency = 1.0 / theta.powf(i as f32 / dim as f32);
            let wavelength = 2.0 * std::f32::consts::PI / frequency;
            if wavelength < context / high {
                1.0
            } else if wavelength > context / low {
                factor
            } else {
                let smooth = (context / wavelength - low) / (high - low);
                1.0 / ((1.0 - smooth) / factor + smooth)
            }
        })
        .collect()
}

#[test]
fn recovers_llama_3_rope_scaling_from_the_factor_table() {
    let with_table = |table: &[f32]| {
        tiny_model("llama")
            .set("llama.rope.freq_base", Meta::F32(500_000.0))
            .tensor(
                "rope_freqs.weight",
                &[table.len() as u64],
                GgmlType::F32,
                f32_bytes(table),
            )
    };
    // Llama 3.1 and 3.3, and Llama 3.2.
    for factor in [8.0, 32.0] {
        let b = with_table(&exported_rope_factors(factor, 1.0, 4.0, 500_000.0, 64));
        assert_eq!(
            read(&b).unwrap().config()["rope_scaling"],
            json!({
                "rope_type": "llama3",
                "factor": f64::from(factor),
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            })
        );
    }
    // Other parameters give another table, which must not pass for Llama 3's.
    let other = with_table(&exported_rope_factors(8.0, 1.0, 2.0, 500_000.0, 64));
    assert!(refusal(&other).contains("frequency table"));
    let mut broken = exported_rope_factors(8.0, 1.0, 4.0, 500_000.0, 64);
    broken[20] = f32::NAN;
    assert!(refusal(&with_table(&broken)).contains("frequency table"));
    assert!(refusal(&with_table(&[1.0; 16])).starts_with("malformed"));
    let both = with_table(&exported_rope_factors(8.0, 1.0, 4.0, 500_000.0, 64))
        .set("llama.rope.scaling.factor", Meta::F32(2.0));
    assert!(refusal(&both).contains("on top of"));
}

/// `LlamaModel.permute` of llama.cpp's converter:
/// `w.reshape(heads, 2, rows / heads / 2, ...).swapaxes(1, 2).reshape(w.shape)`.
fn exporter_permute(data: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let row_bytes = data.len() / rows;
    let half = rows / heads / 2;
    let mut out = Vec::new();
    for head in 0..heads {
        for i in 0..half {
            for side in 0..2 {
                let row = (head * 2 + side) * half + i;
                out.extend_from_slice(&data[row * row_bytes..][..row_bytes]);
            }
        }
    }
    out
}

#[test]
fn deinterleaving_undoes_the_exporter() {
    for (rows, heads, row_bytes) in [(8, 1, 1), (24, 3, 5), (256, 4, 18), (96, 8, 4)] {
        let original: Vec<u8> = (0..rows * row_bytes).map(|i| (i % 251) as u8).collect();
        let exported = exporter_permute(&original, rows, heads);
        assert_ne!(exported, original, "{rows} rows, {heads} heads");
        assert_eq!(deinterleave_rows(&exported, rows, heads), original);
    }
}
