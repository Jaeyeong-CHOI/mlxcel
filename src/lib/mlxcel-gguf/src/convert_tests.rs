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

use half::f16;
use safetensors::SafeTensors;

use super::*;
use crate::test_support::{
    Builder, FFN, HEAD_DIM, HEADS, KV_HEADS, Meta, Rng, TOKENS, WIDTH, tiny_model,
};

struct Run {
    root: tempfile::TempDir,
    result: Result<ConvertReport>,
}

impl Run {
    fn new(b: &Builder) -> Self {
        Self::with_tokenizer(b, None)
    }

    fn with_tokenizer(b: &Builder, tokenizer: Option<PathBuf>) -> Self {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("in.gguf");
        fs::write(&input, b.bytes()).unwrap();
        let options = ConvertOptions {
            input,
            output: root.path().join("out"),
            tokenizer,
        };
        let result = convert(&options, |_, _| {});
        Self { root, result }
    }

    fn file(&self, name: &str) -> Vec<u8> {
        fs::read(self.root.path().join("out").join(name)).unwrap()
    }

    fn json(&self, name: &str) -> Value {
        serde_json::from_slice(&self.file(name)).unwrap()
    }

    fn refusal(self) -> String {
        let left: Vec<_> = fs::read_dir(self.root.path()).unwrap().collect();
        assert_eq!(left.len(), 1, "a failed conversion leaves nothing behind");
        self.result.expect_err("must be refused").to_string()
    }
}

/// `tiny_model("llama")` with Q, K and V as random blocks of `kind`.
fn quantized(kind: GgmlType) -> Builder {
    let (items, bytes) = kind.block().unwrap();
    let mut rng = Rng(5);
    let mut b = tiny_model("llama");
    for (name, rows) in [
        ("attn_q", WIDTH),
        ("attn_k", KV_HEADS * HEAD_DIM),
        ("attn_v", KV_HEADS * HEAD_DIM),
    ] {
        let mut data = rng.bytes((WIDTH / items * bytes * rows) as usize);
        for block in data.chunks_exact_mut(bytes as usize) {
            let at: &[usize] = if kind == GgmlType::Q6_K {
                &[208]
            } else {
                &[0, 2]
            };
            for &at in at {
                block[at + 1] &= 0x3f;
            }
        }
        b = b.tensor(&format!("blk.0.{name}.weight"), &[WIDTH, rows], kind, data);
    }
    b
}

#[test]
fn a_float_model_keeps_its_values() {
    for arch in ["llama", "qwen2", "qwen3"] {
        let b = tiny_model(arch);
        let run = Run::new(&b);
        let report = run.result.as_ref().unwrap();
        assert_eq!((report.architecture, report.layers), (arch, 1));
        assert!(report.warnings.is_empty());

        let bytes = run.file("model.safetensors");
        let out = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(out.len(), b.tensors.len(), "{arch}");
        assert_eq!(
            report.output_bytes,
            out.iter().map(|(_, t)| t.data().len() as u64).sum::<u64>()
        );
        let source = b.tensors.iter().find(|t| t.name == "blk.0.ffn_down.weight");
        let expected = to_f16(GgmlType::F32, &source.unwrap().data).unwrap();
        let down = out.tensor("model.layers.0.mlp.down_proj.weight").unwrap();
        assert_eq!(down.shape(), [WIDTH as usize, FFN as usize]);
        assert_eq!(down.data(), expected);

        let config = run.json("config.json");
        assert!(config.get("quantization").is_none());
        assert_eq!(config["eos_token_id"], 6);
        assert_eq!(config["model_type"], arch);
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ] {
            assert!(run.json(name).is_object(), "{name}");
        }
    }
}

/// Row `r` of the Hugging Face Q matrix is row `2 (r % half) + side` of its
/// head in the GGUF, in every plane.
#[test]
fn quantized_heads_are_put_back_in_hugging_face_order() {
    for kind in [
        GgmlType::Q4_0,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
    ] {
        let b = quantized(kind);
        let run = Run::new(&b);
        run.result.as_ref().unwrap();
        let bytes = run.file("model.safetensors");
        let out = SafeTensors::deserialize(&bytes).unwrap();
        for (name, module, heads) in [
            ("attn_q", "q_proj", Some(HEADS)),
            ("attn_k", "k_proj", Some(KV_HEADS)),
            ("attn_v", "v_proj", None),
        ] {
            let source = format!("blk.0.{name}.weight");
            let source = b.tensors.iter().find(|t| t.name == source).unwrap();
            let rows = source.dims[1] as usize;
            let row_bytes = source.data.len() / rows;
            let plane = |plane: &str| {
                let name = format!("model.layers.0.self_attn.{module}.{plane}");
                out.tensor(&name).unwrap()
            };
            for row in 0..rows {
                let from = match heads {
                    None => row,
                    Some(heads) => {
                        let dim = rows / heads as usize;
                        let (head, side) = (row / dim, row % dim / (dim / 2));
                        head * dim + 2 * (row % (dim / 2)) + side
                    }
                };
                let raw = &source.data[from * row_bytes..][..row_bytes];
                let expected = to_affine(kind, raw).unwrap();
                for (name, expected) in [
                    ("weight", &expected.weight),
                    ("scales", &expected.scales),
                    ("biases", &expected.biases),
                ] {
                    let data = plane(name).data();
                    let width = data.len() / rows;
                    assert_eq!(
                        &data[row * width..][..width],
                        expected,
                        "{kind} {module} {name}"
                    );
                }
            }
        }
    }
}

#[test]
fn records_the_bit_width_of_every_module_that_differs() {
    let q4 = quantized(GgmlType::Q4_K);
    let eight = quantized(GgmlType::Q8_0);
    let v = eight
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_v.weight");
    let v = v.unwrap().clone();
    let run = Run::new(&q4.tensor(&v.name, &v.dims, v.kind, v.data));
    let config = run.json("config.json");
    let expected = json!({
        "group_size": 32,
        "bits": 4,
        "model.layers.0.self_attn.v_proj": {"group_size": 32, "bits": 8},
    });
    assert_eq!(config["quantization"], expected);
    assert_eq!(config["quantization_config"], expected);

    let bytes = run.file("model.safetensors");
    let out = SafeTensors::deserialize(&bytes).unwrap();
    let kv = (KV_HEADS * HEAD_DIM) as usize;
    for (name, dtype, shape) in [
        (
            "q_proj.weight",
            Dtype::U32,
            [WIDTH as usize, WIDTH as usize / 8],
        ),
        (
            "q_proj.scales",
            Dtype::F16,
            [WIDTH as usize, WIDTH as usize / 32],
        ),
        ("v_proj.weight", Dtype::U32, [kv, WIDTH as usize / 4]),
        ("v_proj.biases", Dtype::F16, [kv, WIDTH as usize / 32]),
    ] {
        let t = out
            .tensor(&format!("model.layers.0.self_attn.{name}"))
            .unwrap();
        assert_eq!((t.dtype(), t.shape()), (dtype, &shape[..]), "{name}");
    }
}

#[test]
fn says_what_it_changed_or_could_not_judge() {
    let b = quantized(GgmlType::Q6_K)
        .set("llama.embedding_scale", Meta::F32(12.0))
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.chat_templates", Meta::strs(&["tool_use"]))
        .set("tokenizer.ggml.normalizer.lowercase", Meta::Bool(true));
    let warnings = Run::new(&b).result.unwrap().warnings.join("\n");
    for expected in [
        "llama.embedding_scale",
        "3 Q6_K tensor(s)",
        "tool_use",
        "settings: tokenizer.ggml.normalizer.lowercase. ",
        "after every special token",
    ] {
        assert!(warnings.contains(expected), "{warnings}");
    }
}

/// Everything the file can be refused for is checked before the output exists.
#[test]
fn a_problem_with_the_report_is_not_found_too_late() {
    let b = tiny_model("llama").set("tokenizer.chat_templates", Meta::Str("tool_use".into()));
    assert!(Run::new(&b).refusal().contains("tokenizer.chat_templates"));
}

#[test]
fn warnings_cannot_drive_the_terminal() {
    let b = tiny_model("llama").set("\u{1b}[2J", Meta::U32(1));
    let warnings = Run::new(&b).result.unwrap().warnings.join("\n");
    assert!(warnings.contains(r"\u{1b}[2J"), "{warnings}");
}

#[test]
fn reports_progress_in_bytes() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("in.gguf");
    fs::write(&input, tiny_model("qwen3").bytes()).unwrap();
    let options = ConvertOptions {
        input,
        output: root.path().join("out"),
        tokenizer: None,
    };
    let mut seen = Vec::new();
    convert(&options, |done, total| seen.push((done, total))).unwrap();
    let model = tiny_model("qwen3");
    let sizes = model.tensors.iter().map(|t| t.data.len() as u64);
    let total = sizes.clone().sum();
    let expected = sizes.scan(0, |done, size| {
        *done += size;
        Some((*done, total))
    });
    assert_eq!(seen, expected.collect::<Vec<_>>());
}

#[test]
fn refuses_types_mlx_cannot_store_before_writing_anything() {
    let b = tiny_model("llama")
        .tensor(
            "blk.0.attn_q.weight",
            &[WIDTH, WIDTH],
            GgmlType(11),
            vec![0; 64],
        )
        .tensor(
            "blk.0.ffn_up.weight",
            &[WIDTH, FFN],
            GgmlType(22),
            vec![0; 64],
        );
    let message = Run::new(&b).refusal();
    assert!(message.contains("Q3_K and IQ2_S"), "{message}");

    let norm = tiny_model("llama").tensor(
        "output_norm.weight",
        &[WIDTH],
        GgmlType::Q8_0,
        vec![0; WIDTH as usize / 32 * 34],
    );
    assert!(Run::new(&norm).refusal().contains("vector"));
}

/// The failure comes after part of the weights is on disk.
#[test]
fn a_bad_value_names_the_tensor_and_leaves_nothing_behind() {
    let mut b = tiny_model("llama");
    let last = b.tensors.last_mut().unwrap();
    last.data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let name = last.name.clone();
    let message = Run::new(&b).refusal();
    assert!(
        message.contains(&name) && message.contains("NaN"),
        "{message}"
    );

    let mut b = quantized(GgmlType::Q4_0);
    let q = b
        .tensors
        .iter_mut()
        .find(|t| t.kind == GgmlType::Q4_0)
        .unwrap();
    q.data[..2].copy_from_slice(&f16::INFINITY.to_le_bytes());
    assert!(Run::new(&b).refusal().contains("inf"));
}

#[test]
fn an_existing_checkpoint_is_not_overwritten() {
    let b = tiny_model("llama");
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("in.gguf");
    fs::write(&input, b.bytes()).unwrap();
    let output = root.path().join("out");
    fs::create_dir(&output).unwrap();
    fs::write(output.join("config.json"), b"mine").unwrap();
    let options = ConvertOptions {
        input,
        output: output.clone(),
        tokenizer: None,
    };
    let error = convert(&options, |_, _| {}).unwrap_err();
    assert!(matches!(error, GgufError::Output(_)), "{error}");
    assert_eq!(fs::read(output.join("config.json")).unwrap(), b"mine");
}

/// An empty directory is refused when it is there from the start, and one that
/// appears during the conversion is no different.
#[test]
fn an_empty_directory_that_appears_meanwhile_is_not_replaced() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("in.gguf");
    fs::write(&input, tiny_model("llama").bytes()).unwrap();
    let output = root.path().join("out");
    let options = ConvertOptions {
        input,
        output: output.clone(),
        tokenizer: None,
    };
    let error = convert(&options, |done, total| {
        if done == total {
            fs::create_dir(&output).unwrap();
        }
    })
    .unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error}");
    assert_eq!(fs::read_dir(&output).unwrap().count(), 0);
    let left = fs::read_dir(root.path()).unwrap().count();
    assert_eq!(left, 2, "only the input and the empty directory");
}

/// The commands read the other sampling fields of `generation_config.json`.
#[test]
fn names_the_flags_for_sampling_defaults_that_are_not_read() {
    let with = |min_p: f32, penalty: f32| {
        tiny_model("llama")
            .set("general.sampling.min_p", Meta::F32(min_p))
            .set("general.sampling.penalty_repeat", Meta::F32(penalty))
    };
    let warnings = |b: &Builder| Run::new(b).result.unwrap().warnings;
    let implicit = warnings(&with(0.05, 1.0));
    assert_eq!(implicit.len(), 1);
    assert!(
        implicit[0].contains("`mlxcel run` and interactive `mlxcel generate`, pass --min-p 0.05")
    );
    let both = warnings(&with(0.05, 1.1).set("general.sampling.temp", Meta::F32(0.7)));
    assert_eq!(both.len(), 2, "{both:?}");
    assert!(both[0].contains("`mlxcel generate`, pass --min-p 0.05"));
    assert!(both[1].contains("--repetition-penalty 1.1 to `mlxcel run`"));
    assert!(both[1].contains("--repeat-penalty 1.1 to `mlxcel serve`"));
    // Values that change nothing.
    assert_eq!(warnings(&with(0.0, 1.0)), [""; 0]);
    assert!(warnings(&with(1.0, 1.0).set("general.sampling.temp", Meta::F32(0.7))).is_empty());
    let greedy = with(0.05, 1.0).set("general.sampling.temp", Meta::F32(0.0));
    assert_eq!(warnings(&greedy), [""; 0]);

    let greedy = with(0.05, 1.0)
        .set("general.sampling.temp", Meta::F32(0.7))
        .set("general.sampling.top_k", Meta::U32(1));
    assert_eq!(warnings(&greedy), [""; 0]);

    // The model's own file counts when there is one.
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
    write("tokenizer.json", &own_tokenizer().to_string());
    write("generation_config.json", r#"{"repetition_penalty": 1.05}"#);
    let run = Run::with_tokenizer(&with(0.05, 1.1), Some(dir.path().to_path_buf()));
    let warnings = run.result.unwrap().warnings;
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("--repetition-penalty 1.05 "));
}

#[test]
fn takes_the_tokenizer_from_a_directory_on_request() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama").set("tokenizer.ggml.pre", Meta::Str("unheard-of".into()));
    assert!(Run::new(&b).refusal().contains("--tokenizer"));
    let with_dir = || Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(with_dir().refusal().contains("holds no tokenizer.json"));
    // These alone could not be compared with the GGUF.
    fs::write(dir.path().join("generation_config.json"), b"{\"top_k\": 3}").unwrap();
    fs::write(dir.path().join("tokenizer.model"), b"pieces").unwrap();
    fs::write(dir.path().join("vocab.json"), b"{}").unwrap();
    assert!(with_dir().refusal().contains("holds no tokenizer.json"));
    // A file that is there but cannot be read is not the same as no file.
    fs::create_dir(dir.path().join("tokenizer.json")).unwrap();
    assert!(with_dir().refusal().contains("reading"));
    fs::remove_dir(dir.path().join("tokenizer.json")).unwrap();

    let original = own_tokenizer().to_string();
    fs::write(dir.path().join("tokenizer.json"), &original).unwrap();
    fs::write(dir.path().join("config.json"), b"not a tokenizer file").unwrap();
    let run = with_dir();
    run.result.as_ref().unwrap();
    assert_eq!(run.file("tokenizer.json"), original.as_bytes());
    assert_eq!(run.file("tokenizer.model"), b"pieces");
    assert_eq!(run.json("generation_config.json"), json!({"top_k": 3}));
    assert_eq!(run.json("config.json")["model_type"], "llama");
    assert_eq!(run.json("config.json")["eos_token_id"], 6);

    // Chat templates need the text of the special tokens. The GGUF has it when
    // the directory does not.
    let config = run.json("tokenizer_config.json");
    assert_eq!(config["bos_token"], "<|im_start|>");
    assert_eq!(config["eos_token"], "<|im_end|>");
    assert!(config.get("chat_template").is_none());
    fs::write(dir.path().join("tokenizer_config.json"), b"{\"its\": 1}").unwrap();
    assert_eq!(
        with_dir().json("tokenizer_config.json"),
        json!({"its": 1, "bos_token": "<|im_start|>", "eos_token": "<|im_end|>"})
    );

    // Without token types the vocabulary cannot be rebuilt, but the tokens that
    // stop generation are still known.
    let untyped = b.clone().unset("tokenizer.ggml.token_type");
    assert!(Run::new(&untyped).refusal().contains("--tokenizer"));
    let run = Run::with_tokenizer(&untyped, Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    assert_eq!(run.json("config.json")["eos_token_id"], 6);
}

#[test]
fn says_when_nothing_names_a_stop_token() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
    write("tokenizer.json", &own_tokenizer().to_string());
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.tokens")
        .unset("tokenizer.ggml.eos_token_id");
    let warned = || {
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        run.result
            .unwrap()
            .warnings
            .concat()
            .contains("length limit")
    };
    assert!(warned());
    write("tokenizer_config.json", r#"{"eos_token": null}"#);
    assert!(warned());
    write("tokenizer_config.json", r#"{"eos_token": "<|im_end|>"}"#);
    assert!(!warned());
    write("tokenizer_config.json", "{}");
    write("generation_config.json", r#"{"eos_token_id": [6]}"#);
    assert!(!warned());
}

/// The ids are numbers of their own in the metadata. It does not take the
/// vocabulary to know them, but it does to assume Llama's defaults.
#[test]
fn declared_token_ids_survive_a_missing_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = own_tokenizer();
    fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let id = |name: &str| format!("tokenizer.ggml.{name}_token_id");
    let declared = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .unset("tokenizer.ggml.tokens")
        .set(&id("eot"), Meta::U32(7))
        .set(&id("eom"), Meta::U32(6))
        .set(&id("padding"), Meta::U32(4));
    let absent = declared
        .clone()
        // There are eight rows.
        .set(&id("eos"), Meta::U32(8))
        .set(&id("eot"), Meta::U32(u32::MAX))
        .unset(&id("eom"))
        .unset(&id("bos"))
        .unset(&id("padding"));
    for (b, bos, eos, pad) in [
        (declared.clone(), json!(5), json!([6, 7]), json!(4)),
        (
            declared.set(&id("eom"), Meta::U32(3)),
            json!(5),
            json!([6, 7, 3]),
            json!(4),
        ),
        (absent, Value::Null, Value::Null, Value::Null),
    ] {
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
        assert_eq!(
            fast.encode("<|im_start|><|im_end|><think>", false)
                .unwrap()
                .get_ids(),
            [5, 6, 7]
        );
        for name in ["config.json", "generation_config.json"] {
            let config = run.json(name);
            assert_eq!(config["bos_token_id"], bos, "{name}");
            assert_eq!(config["eos_token_id"], eos, "{name}");
            assert_eq!(config["pad_token_id"], pad, "{name}");
        }
    }
}

#[test]
fn a_special_token_cannot_hide_in_padding() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("[PAD4]");
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    for role in ["padding", "bos"] {
        let b = tiny_model("llama").set(&format!("tokenizer.ggml.{role}_token_id"), Meta::U32(4));
        for input in [b.clone(), b.unset("tokenizer.ggml.tokens")] {
            let message = Run::with_tokenizer(&input, Some(dir.path().to_path_buf())).refusal();
            assert!(message.contains("token 4 is missing"), "{message}");
        }
    }
}

#[test]
fn control_tokens_in_the_base_vocabulary_name_the_chat_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    // A word-level tokenizer can emit either marker without added tokens.
    own["added_tokens"] = json!([own["added_tokens"][2]]);
    own["model"] = json!({"type":"WordLevel", "vocab":own["model"]["vocab"], "unk_token":"[PAD4]"});
    own["pre_tokenizer"] = json!({"type":"WhitespaceSplit"});
    own["model"]["vocab"]["<|im_start|>"] = 5.into();
    own["model"]["vocab"]["<|im_end|>"] = 6.into();
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let b = tiny_model("llama").unset("tokenizer.ggml.merges");
    for config in [
        None,
        Some("{}"),
        Some(r#"{"added_tokens_decoder":{"5":{"content":"<|im_start|>"}}}"#),
    ] {
        if let Some(text) = config {
            fs::write(dir.path().join("tokenizer_config.json"), text).unwrap();
        }
        let input = if config.is_some_and(|text| text.contains("decoder")) {
            b.clone().unset("tokenizer.ggml.token_type")
        } else {
            b.clone()
        };
        let run = Run::with_tokenizer(&input, Some(dir.path().to_path_buf()));
        let got = run.json("tokenizer_config.json");
        assert_eq!(got["bos_token"], "<|im_start|>");
        assert_eq!(got["eos_token"], "<|im_end|>");
        let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
        assert_eq!(
            fast.encode("<|im_start|> a <|im_end|>", false)
                .unwrap()
                .get_ids(),
            [5, 0, 6]
        );
    }
}

/// With no vocabulary in the GGUF, only a tokenizer that is too large or does
/// not have the end token gives itself away.
#[test]
fn says_when_the_given_tokenizer_cannot_be_compared() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama").unset("tokenizer.ggml.tokens");
    assert!(Run::new(&b).refusal().contains("no vocabulary"));
    let run = |tokenizer: &Value| {
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
    };
    let mut tokenizer = own_tokenizer();
    let warnings = run(&tokenizer).result.unwrap().warnings;
    assert!(warnings.concat().contains("the file has no vocabulary"));
    tokenizer["model"]["vocab"]["c"] = 8.into();
    let message = run(&tokenizer).refusal();
    assert!(
        message.contains("token 8 is 'c' in it, but the embedding matrix has 8 rows"),
        "{message}"
    );
    let mut tokenizer = own_tokenizer();
    tokenizer["added_tokens"].as_array_mut().unwrap().remove(1);
    let message = run(&tokenizer).refusal();
    assert!(message.contains("token 6 is missing in it"), "{message}");
}

#[test]
fn a_chat_template_missing_from_the_directory_comes_from_the_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
    let b = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.chat_template", Meta::Str("from the GGUF".into()))
        .set("tokenizer.chat_templates", Meta::strs(&["tool_use"]))
        .set("tokenizer.ggml.normalizer.lowercase", Meta::Bool(true));
    let run = || {
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        // What the GGUF has besides its default template no longer matters, nor
        // do its tokenizer settings, known or not.
        assert!(run.result.as_ref().unwrap().warnings.is_empty());
        run
    };
    write("tokenizer.json", &own_tokenizer().to_string());
    assert_eq!(run().file("chat_template.jinja"), b"from the GGUF");
    write("tokenizer_config.json", "{}");
    assert_eq!(run().file("chat_template.jinja"), b"from the GGUF");
    write("tokenizer_config.json", r#"{"chat_template": "its own"}"#);
    let has_file = |run: Run| run.root.path().join("out/chat_template.jinja").exists();
    assert!(!has_file(run()));
    // The runtime uses neither a blank template nor a list of named ones.
    for unusable in [json!(""), json!([{"name": "default", "template": "x"}])] {
        let config = json!({"chat_template": unusable}).to_string();
        write("tokenizer_config.json", &config);
        write("chat_template.json", &config);
        assert_eq!(run().file("chat_template.jinja"), b"from the GGUF");
    }
    write("chat_template.json", r#"{"chat_template": "its own"}"#);
    assert_eq!(run().json("chat_template.json")["chat_template"], "its own");
    assert!(!has_file(run()));
    fs::remove_file(dir.path().join("chat_template.json")).unwrap();
    write("chat_template.jinja", " \n");
    assert_eq!(run().file("chat_template.jinja"), b"from the GGUF");
    write("chat_template.jinja", "its own");
    assert_eq!(run().file("chat_template.jinja"), b"its own");
}

/// A chat template gets an empty text for BOS or EOS when
/// `tokenizer_config.json` does not have the key.
#[test]
fn special_tokens_missing_from_the_directory_come_from_the_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
    // The tokenizer decides how a token is spelled, see `check_same`.
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[6] = "<|im end|>".into();
    let b = tiny_model("llama").set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    let mut tokenizer = own_tokenizer();
    tokenizer["added_tokens"][1]["content"] = "<|im▁end|>".into();
    write("tokenizer.json", &tokenizer.to_string());
    let run = || Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    let config = |text: &str| {
        write("tokenizer_config.json", text);
        run().json("tokenizer_config.json")
    };

    let built = run().json("tokenizer_config.json");
    assert_eq!(built["bos_token"], "<|im_start|>");
    assert_eq!(built["eos_token"], "<|im▁end|>");
    assert_eq!(
        config(r#"{"its": 1}"#),
        json!({"its": 1, "bos_token": "<|im_start|>", "eos_token": "<|im▁end|>"})
    );
    // Qwen has no BOS token and says so with a null.
    assert_eq!(
        config(r#"{"bos_token": null}"#),
        json!({"bos_token": null, "eos_token": "<|im▁end|>"})
    );
    // The rest of the file stays as it is, and so does a file that has both.
    let rest = "\n  \"model_max_length\": 1000000000000000019884624838656\n}\n";
    write("tokenizer_config.json", &format!("{{{rest}"));
    let filled = run().file("tokenizer_config.json");
    assert!(filled.ends_with(rest.as_bytes()));
    let filled: Value = serde_json::from_slice(&filled).unwrap();
    assert_eq!(filled["eos_token"], "<|im▁end|>");
    for complete in [
        r#"{"eos_token":  "a", "bos_token": null}"#,
        r#"{"eos_token": {"content": "a"}, "bos_token": "b", "a": 1e2}"#,
    ] {
        write("tokenizer_config.json", complete);
        assert_eq!(run().file("tokenizer_config.json"), complete.as_bytes());
    }

    // The role is explicit even when its spelling is an ordinary word.
    let ordinary = b.clone().set("tokenizer.ggml.bos_token_id", Meta::U32(3));
    write("tokenizer_config.json", "{}");
    let named = Run::with_tokenizer(&ordinary, Some(dir.path().to_path_buf()));
    let fast = tokenizers::Tokenizer::from_bytes(named.file("tokenizer.json")).unwrap();
    assert_eq!(
        fast.encode("ab<|im▁end|>", false).unwrap().get_ids(),
        [3, 6]
    );
    assert_eq!(
        named.json("tokenizer_config.json"),
        json!({"bos_token": "ab", "eos_token": "<|im▁end|>"})
    );

    // What the model says in another file wins over the GGUF.
    let map = r#"{"bos_token": {"content": "<think>", "lstrip": false}, "eos_token": null}"#;
    write("special_tokens_map.json", map);
    assert_eq!(config("{}"), json!({"bos_token": "<think>"}));
    assert_eq!(
        config(r#"{"bos_token": "a"}"#),
        json!({"bos_token": "a"}),
        "its own word comes first"
    );
    fs::remove_file(dir.path().join("tokenizer_config.json")).unwrap();
    let built = run().json("tokenizer_config.json");
    assert_eq!(built["bos_token"], "<think>");
    assert_eq!(built["eos_token"], Value::Null);
    assert_eq!(run().file("special_tokens_map.json"), map.as_bytes());
}

/// The vocabulary of [`tiny_model`] as a `tokenizer.json`.
fn own_tokenizer() -> Value {
    let mut own = json!({
        "model": {"vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "[PAD4]": 4}, "merges": ["a b"]},
        "added_tokens": [
            {"id": 5, "content": "<|im_start|>"},
            {"id": 6, "content": "<|im_end|>"},
            {"id": 7, "content": "<think>"},
        ],
    });
    own["model"]["type"] = "BPE".into();
    for token in own["added_tokens"].as_array_mut().unwrap() {
        token["special"] = true.into();
        for field in ["normalized", "single_word", "lstrip", "rstrip"] {
            token[field] = false.into();
        }
    }
    own
}

#[test]
fn takes_a_tokenizer_that_says_the_same_in_other_words() {
    let dir = tempfile::tempdir().unwrap();
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[7] = "<think deep>".into();
    let b = tiny_model("llama").set("tokenizer.ggml.tokens", Meta::Strs(tokens.clone()));
    let run = |b: &Builder, tokenizer: &Value| {
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(b, Some(dir.path().to_path_buf()))
    };
    // Exporters write the spaces in some of the added tokens in another way,
    // and some vocabularies list the added tokens as well.
    let mut own = own_tokenizer();
    own["added_tokens"][2]["content"] = "<think▁deep>".into();
    run(&b, &own).result.unwrap();
    // The runtime skips an occupied decoder slot, even with another spelling.
    let path = dir.path().join("tokenizer_config.json");
    fs::write(
        &path,
        r#"{"added_tokens_decoder":{"7":{"content":"<think deep>"}}}"#,
    )
    .unwrap();
    let fast = tokenizers::Tokenizer::from_bytes(run(&b, &own).file("tokenizer.json")).unwrap();
    assert_eq!(fast.encode("<think▁deep>", false).unwrap().get_ids(), [7]);
    fs::remove_file(path).unwrap();
    own["model"]["vocab"]["<|im_start|>"] = 5.into();
    own["model"]["vocab"]["<|im_end|>"] = 6.into();
    own["model"]["vocab"]["<think▁deep>"] = 7.into();
    run(&b, &own).result.unwrap();
    // A unigram vocabulary has no BPE merges on either side.
    let b = b.unset("tokenizer.ggml.merges");
    own["model"].as_object_mut().unwrap().remove("merges");
    own["model"]["type"] = "Unigram".into();
    own["model"]["vocab"] = json!([
        ["a", 0.0],
        ["b", -1.0],
        ["Ġ", -2.0],
        ["ab", -3.0],
        ["[PAD4]", -4.0]
    ]);
    let converted = run(&b, &own);
    tokenizers::Tokenizer::from_bytes(converted.file("tokenizer.json")).unwrap();
    // The rows that early exporters padded the vocabulary with.
    own["added_tokens"].as_array_mut().unwrap().pop();
    for made_up in ["<dummy00001>", "[PAD7]"] {
        tokens[7] = made_up.into();
        let padded = Meta::Strs(tokens.clone());
        let padded = b.clone().set("tokenizer.ggml.tokens", padded);
        run(&padded, &own).result.unwrap();
    }
    // A token that only `tokenizer_config.json` declares.
    assert!(run(&b, &own).refusal().contains("token 7 is missing"));
    let declare = |id: &str| {
        let config = json!({"added_tokens_decoder": {id: {"content": "<think▁deep>"}}});
        fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    };
    declare("7");
    run(&b, &own).result.unwrap();
    // Leave the slot vacant so the decoder supplies the conflicting token.
    own["model"]["vocab"].as_array_mut().unwrap().pop();
    declare("4");
    assert!(
        run(&b, &own)
            .refusal()
            .contains("token 4 is '<think▁deep>'")
    );
}

#[test]
fn added_tokens_must_land_at_the_declared_ids() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("[PAD4]");
    let run = |tokenizer: &Value| {
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()))
    };
    assert!(run(&own).refusal().contains("cannot register token 5"));
    // Exercise the actual fast tokenizer rather than just its JSON.
    let encode = |json: &Value| {
        let fast = tokenizers::Tokenizer::from_bytes(to_text(json)).unwrap();
        fast.encode("<|im_end|>", false).unwrap().get_ids().to_vec()
    };
    assert_eq!(encode(&own), [5]);
    // Re-adding an existing BOS above a hole does not advance the batch counter.
    let mut sparse = own.clone();
    sparse["model"]["vocab"]["<|im_start|>"] = 5.into();
    assert_eq!(encode(&sparse), [5]);
    assert!(run(&sparse).refusal().contains("cannot register token 6"));
    own["model"]["vocab"]["[PAD4]"] = 4.into();
    let converted = run(&own).json("tokenizer.json");
    assert_eq!(encode(&converted), [6]);
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("[PAD4]");
    let decoder = json!({"added_tokens_decoder": {
        "5": {"content": "<|im_start|>"}, "6": {"content": "<|im_end|>"}, "7": {"content": "<think>"}
    }});
    fs::write(
        dir.path().join("tokenizer_config.json"),
        decoder.to_string(),
    )
    .unwrap();
    own["added_tokens"] = json!([]);
    assert!(run(&own).refusal().contains("cannot register token 5"));
    own["model"]["vocab"]["[PAD4]"] = 4.into();
    run(&own).result.unwrap();
}

#[test]
fn untyped_base_tokens_keep_their_declared_names() {
    let dir = tempfile::tempdir().unwrap();
    let tokens = ["<", "/", "s", ">", "s>", "<s>", "</s>", "/s>"];
    let merges = ["s >", "< s>", "/ s>", "< /s>"];
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.token_type")
        .set("tokenizer.ggml.tokens", Meta::strs(&tokens))
        .set("tokenizer.ggml.merges", Meta::strs(&merges));
    let mut own = own_tokenizer();
    own["model"]["vocab"] = json!({});
    own["model"]["merges"] = json!(merges);
    own["added_tokens"] = json!([]);
    for (id, token) in tokens.iter().enumerate() {
        own["model"]["vocab"][token] = id.into();
    }
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    assert_eq!(fast.encode("<s></s>", false).unwrap().get_ids(), [5, 6]);
    let config = run.json("tokenizer_config.json");
    assert_eq!(config["bos_token"], "<s>");
    assert_eq!(config["eos_token"], "</s>");
    own["model"]["merges"] = json!(["s >", "< s>"]);
    let broken = b
        .clone()
        .set("tokenizer.ggml.merges", Meta::strs(&["s >", "< s>"]));
    let fast = tokenizers::Tokenizer::from_bytes(own.to_string()).unwrap();
    assert_eq!(fast.encode("</s>", false).unwrap().get_ids(), [0, 1, 4]);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    assert!(
        Run::with_tokenizer(&broken, Some(dir.path().to_path_buf()))
            .refusal()
            .contains("cannot encode eos_token")
    );
    let alternate = broken
        .set("tokenizer.ggml.eos_token_id", Meta::U32(5))
        .set("tokenizer.ggml.eot_token_id", Meta::U32(6));
    fs::write(
        dir.path().join("special_tokens_map.json"),
        r#"{"eos_token":"</s>"}"#,
    )
    .unwrap();
    assert!(
        Run::with_tokenizer(&alternate, Some(dir.path().to_path_buf()))
            .refusal()
            .contains("cannot encode eos_token as token 6")
    );
    fs::remove_file(dir.path().join("special_tokens_map.json")).unwrap();
    own["model"]["merges"] = json!(merges);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let typed = b.set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 1, 1, 1, 1, 4, 4, 1]),
    );
    let config =
        Run::with_tokenizer(&typed, Some(dir.path().to_path_buf())).json("tokenizer_config.json");
    assert_eq!(config["bos_token"], "<s>");
    assert_eq!(config["eos_token"], "</s>");
}

#[test]
fn a_decoder_alias_cannot_turn_a_word_into_a_stop_token() {
    let dir = tempfile::tempdir().unwrap();
    let own = own_tokenizer();
    let fast = tokenizers::Tokenizer::from_bytes(own.to_string()).unwrap();
    assert_eq!(fast.encode("a", false).unwrap().get_ids(), [0]);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"0":{"content":"<|im_end|>"}}}"#,
    )
    .unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("eos_token at id 0"));
}

#[test]
fn a_family_stop_token_cannot_alias_an_ordinary_word() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("tokenizer.json"),
        own_tokenizer().to_string(),
    )
    .unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"0":{"content":"<|endoftext|>"}}}"#,
    )
    .unwrap();
    let run = Run::with_tokenizer(&tiny_model("qwen3"), Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("at id 0"));
}

#[test]
fn chat_markers_are_checked_without_serialized_padding() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["padding"] = json!({"strategy":{"Fixed":16},"direction":"Right",
        "pad_to_multiple_of":null,"pad_id":4,"pad_type_id":0,"pad_token":"[PAD4]"});
    own["truncation"] =
        json!({"direction":"Right","max_length":2,"strategy":"LongestFirst","stride":0});
    let bytes = to_text(&own);
    fs::write(dir.path().join("tokenizer.json"), &bytes).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    assert_eq!(run.file("tokenizer.json"), bytes);
}

#[test]
fn an_occupied_decoder_slot_does_not_relax_the_base_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"].as_object_mut().unwrap().remove("Ġ");
    own["model"]["vocab"]["Ġ "] = 2.into();
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"2":{"content":"Ġ "}}}"#,
    )
    .unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("token 2 is"));
    let mut duplicate = own["added_tokens"][0].clone();
    duplicate["content"] = "Ġ ".into();
    duplicate["id"] = 2.into();
    own["added_tokens"].as_array_mut().unwrap().push(duplicate);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("token 2 is"));
}

#[test]
fn spaces_cannot_move_across_a_merge_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"] = json!({"a":0,"b":1,"a ":2," b":3,"a b":4});
    own["model"]["merges"] = json!([["a ", "b"]]);
    tokenizers::Tokenizer::from_bytes(own.to_string()).unwrap();
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "a",
                "b",
                "a ",
                " b",
                "a b",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
            ]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a  b"]));
    let message = Run::with_tokenizer(&b, Some(dir.path().to_path_buf())).refusal();
    assert!(
        message.contains("does not match the GGUF: merge 0"),
        "{message}"
    );
}

#[test]
fn string_merges_follow_the_fast_tokenizer_parser() {
    let dir = tempfile::tempdir().unwrap();
    for (line, left, right, reason) in [
        ("#version s", "#version", "s", "merge 0 is missing"),
        ("a  b", "a", " b", "merge is not a pair"),
    ] {
        let mut own = own_tokenizer();
        let result = format!("{left}{right}");
        own["model"]["vocab"] = json!({(left):0,(right):1,(result.clone()):2,"x":3,"y":4});
        own["model"]["merges"] = json!([line]);
        let loaded = tokenizers::Tokenizer::from_bytes(own.to_string());
        assert_eq!(loaded.is_ok(), line.starts_with("#version"));
        fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
        let b = tiny_model("llama")
            .set(
                "tokenizer.ggml.tokens",
                Meta::strs(&[
                    left,
                    right,
                    &result,
                    "x",
                    "y",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                ]),
            )
            .set("tokenizer.ggml.merges", Meta::strs(&[line]));
        let message = Run::with_tokenizer(&b, Some(dir.path().to_path_buf())).refusal();
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn byte_level_space_is_not_a_literal_space() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "a",
                " ",
                "Ġ",
                " a",
                "Ġa",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
            ]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Ġ a"]));
    let mut own = own_tokenizer();
    own["pre_tokenizer"] =
        json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true});
    own["model"]["vocab"] = json!({"a":0," ":1,"Ġ":2," a":3,"Ġa":4});
    for (space, ids) in [("Ġ", vec![4]), (" ", vec![2, 0])] {
        own["model"]["merges"] = json!([[space, "a"]]);
        let fast = tokenizers::Tokenizer::from_bytes(own.to_string()).unwrap();
        assert_eq!(fast.encode(" a", false).unwrap().get_ids(), ids);
        fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        if space == "Ġ" {
            run.result.unwrap();
        } else {
            assert!(run.refusal().contains("does not match the GGUF: merge 0"));
        }
    }
    // Moving the result to added_tokens still leaves the GGUF rule intact.
    own["model"]["vocab"].as_object_mut().unwrap().remove("Ġa");
    let mut added = own["added_tokens"][0].clone();
    added["id"] = 4.into();
    added["content"] = "Ġa".into();
    own["added_tokens"].as_array_mut().unwrap().insert(0, added);
    let fast = tokenizers::Tokenizer::from_bytes(own.to_string()).unwrap();
    assert_eq!(fast.encode(" a", false).unwrap().get_ids(), [2, 0]);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    for input in [b.clone(), b.unset("tokenizer.ggml.tokens")] {
        assert!(
            Run::with_tokenizer(&input, Some(dir.path().to_path_buf()))
                .refusal()
                .contains("does not match the GGUF: merge 0")
        );
    }
}

#[test]
fn an_external_bpe_needs_a_merge_array_even_without_stored_merges() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama").unset("tokenizer.ggml.merges");
    let mut own = own_tokenizer();
    own["model"]["merges"] = Value::Null;
    for _ in 0..2 {
        assert!(tokenizers::Tokenizer::from_bytes(own.to_string()).is_err());
        fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
        assert!(
            Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
                .refusal()
                .contains("BPE merges")
        );
        own["model"].as_object_mut().unwrap().remove("merges");
    }
}

#[test]
fn a_declared_fim_token_cannot_be_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["added_tokens"].as_array_mut().unwrap().pop();
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.token_type")
        .set("tokenizer.ggml.fim_pre_token_id", Meta::U32(7));
    for model in [b.clone(), b.unset("tokenizer.ggml.tokens")] {
        let message = Run::with_tokenizer(&model, Some(dir.path().to_path_buf())).refusal();
        assert!(message.contains("fim_pre_token_id"), "{message}");
    }
}

/// Equal vocabularies do not make equal tokenizers: the merges and their order
/// decide which of the tokens a text becomes.
#[test]
fn refuses_a_tokenizer_with_other_merges() {
    let dir = tempfile::tempdir().unwrap();
    let run = |b: &Builder, merges: Value| {
        let mut tokenizer = own_tokenizer();
        tokenizer["model"]["merges"] = merges;
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(b, Some(dir.path().to_path_buf()))
    };
    let with =
        |merges: &[&str]| tiny_model("llama").set("tokenizer.ggml.merges", Meta::strs(merges));
    let b = with(&["a b", "Ġ a", "aĠĠ b"]);
    for (merges, reason) in [
        (json!([]), "merge 0 is missing in it and 'a b' in the GGUF"),
        (Value::Null, "BPE merges"),
        (
            json!(["Ġ a", "a b", "aĠĠ b"]),
            "merge 0 is 'Ġ a' in it and 'a b' in the GGUF",
        ),
        (
            json!([["a", "b"], ["Ġ", "b"], ["a  ", "b"]]),
            "merge 1 is 'Ġ b' in it and 'Ġ a' in the GGUF",
        ),
        (
            json!(["a b", "Ġ a"]),
            "merge 2 is missing in it and 'aĠĠ b' in the GGUF",
        ),
        (
            json!(["a b", "Ġ a", "aĠĠ b", "b b"]),
            "merge 3 is 'b b' in it and missing in the GGUF",
        ),
    ] {
        let message = run(&b, merges).refusal();
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn space_merges_load_and_encode() {
    let dir = tempfile::tempdir().unwrap();
    for (space, stored, merges) in [
        ("Ġ", "Ġ a", json!(["#version: 0.2", "a b", "Ġ a"])),
        (" ", "Ġ a", json!([["a", "b"], [" ", "a"]])),
        (" ", "  a", json!([["a", "b"], [" ", "a"]])),
    ] {
        let mut own = own_tokenizer();
        let piece = format!("{space}a");
        own["model"]["vocab"] = json!({"a":0, "b":1, (space):2, "ab":3, (piece.clone()):4});
        own["model"]["merges"] = merges;
        fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
        let mut tokens = TOKENS.map(str::to_owned).to_vec();
        tokens[2] = space.into();
        tokens[4] = piece.clone();
        let b = tiny_model("llama")
            .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
            .set(
                "tokenizer.ggml.token_type",
                Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
            );
        for input in [
            b.clone()
                .set("tokenizer.ggml.merges", Meta::strs(&["a b", stored])),
            b.clone().set("tokenizer.ggml.merges", Meta::strs(&[])),
            b.unset("tokenizer.ggml.merges"),
        ] {
            let run = Run::with_tokenizer(&input, Some(dir.path().to_path_buf()));
            let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
            assert_eq!(fast.encode(piece.as_str(), false).unwrap().get_ids(), [4]);
        }
    }
}

#[test]
fn rejects_unloadable_merges_even_when_the_lists_agree() {
    let dir = tempfile::tempdir().unwrap();
    for rule in ["Ġ a", "aa b", "b aa"] {
        let mut own = own_tokenizer();
        own["model"]["merges"] = json!(["a b", rule]);
        assert!(tokenizers::Tokenizer::from_bytes(own.to_string()).is_err());
        fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
        let b = tiny_model("llama").set("tokenizer.ggml.merges", Meta::strs(&["a b", rule]));
        for input in [b.clone(), b.unset("tokenizer.ggml.merges")] {
            let message = Run::with_tokenizer(&input, Some(dir.path().to_path_buf())).refusal();
            assert!(message.contains("merge 1"), "{message}");
        }
    }
}

#[test]
fn competing_merges_keep_their_order_even_without_distinct_scores() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("[PAD4]");
    own["model"]["vocab"]["ba"] = 4.into();
    own["model"]["merges"] = json!(["b a", "a b"]);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[4] = "ba".into();
    let b = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "b a"]));
    for input in [
        b.clone(),
        b.set("tokenizer.ggml.scores", Meta::F32s(vec![0.0; 8])),
    ] {
        let message = Run::with_tokenizer(&input, Some(dir.path().to_path_buf())).refusal();
        assert!(message.contains("merge 0"), "{message}");
    }
}

#[test]
fn a_version_piece_in_a_pair_is_not_a_comment() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["merges"] = json!([["a", "b"], ["#version", "s"]]);
    fs::write(dir.path().join("tokenizer.json"), own.to_string()).unwrap();
    let message =
        Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf())).refusal();
    assert!(message.contains("merge 1"), "{message}");
}

/// `mistralai/Mistral-7B-Instruct-v0.3` and its copy by unsloth have the same
/// merges, but the order of those that make the same piece depends on the release
/// of transformers that wrote the file.
#[test]
fn sentencepiece_merges_of_equal_score_come_in_any_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[2] = "aab".into();
    tokens[4] = "aa".into();
    let b = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![-3.0, -4.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .set(
            "tokenizer.ggml.merges",
            Meta::strs(&["a b", "a ab", "aa b"]),
        );
    let run = |merges: Value| {
        let mut tokenizer = own_tokenizer();
        tokenizer["model"] = json!({
            "type":"BPE", "vocab": {"a": 0, "b": 1, "aab": 2, "ab": 3, "aa": 4},
            "merges": merges,
        });
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
    };
    for merges in [
        json!(["a b", "a ab", "aa b"]),
        json!([["a", "b"], ["aa", "b"], ["a", "ab"]]),
    ] {
        let fast = tokenizers::Tokenizer::from_bytes(run(merges).file("tokenizer.json")).unwrap();
        assert_eq!(fast.encode("aab", false).unwrap().get_ids(), [2]);
    }
    // `ab` has a better score than `aab`.
    let message = run(json!(["a ab", "a b", "aa b"])).refusal();
    assert!(message.contains("merge 0 is 'a ab' in it"), "{message}");
}

/// Without token types, a token that the given tokenizer lacks may be padding,
/// but not when it is one of the special tokens.
#[test]
fn an_untyped_vocabulary_still_needs_its_special_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama").unset("tokenizer.ggml.token_type");
    let without = |index: usize| {
        let mut tokenizer = own_tokenizer();
        tokenizer["added_tokens"]
            .as_array_mut()
            .unwrap()
            .remove(index);
        fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
    };
    without(2).result.unwrap();
    for (index, reason) in [
        (0, "token 5 is missing in it and '<|im_start|>' in the GGUF"),
        (1, "token 6 is missing in it and '<|im_end|>' in the GGUF"),
    ] {
        let message = without(index).refusal();
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn refuses_the_tokenizer_of_another_model() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama");
    let refusal = |tokenizer: &str| {
        fs::write(dir.path().join("tokenizer.json"), tokenizer).unwrap();
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf())).refusal()
    };
    let change = |pointer: &str, value: Value| {
        let mut tokenizer = own_tokenizer();
        *tokenizer.pointer_mut(pointer).unwrap() = value;
        refusal(&tokenizer.to_string())
    };
    let vocab = |vocab: Value| change("/model/vocab", vocab);
    let added = |added: Value| change("/added_tokens", added);
    for (message, reason) in [
        (
            vocab(json!({"a": 0, "b": 2})),
            "does not match the GGUF: token 2 is 'b' in it and 'Ġ' in the GGUF",
        ),
        (
            vocab(json!({"a": 0, "b": 1, "Ġ": 2, "c": 8})),
            "token 8 is 'c' in it and missing in the GGUF",
        ),
        (vocab(json!([["b", 0.0]])), "token 0 is 'b' in it and 'a'"),
        // Only an added token may differ in its spaces.
        (vocab(json!({"a ": 0})), "token 0 is 'a ' in it"),
        (
            vocab(json!({"a": 0, "b": 1, "Ġ": 2})),
            "token 3 is missing in it and 'ab' in the GGUF",
        ),
        (vocab(Value::Null), "has no vocabulary"),
        // The same base vocabulary with other control tokens, like
        // DeepSeek-R1-Distill-Qwen and Qwen2.5.
        (
            change("/added_tokens/0/content", "<|User|>".into()),
            "token 5 is '<|User|>' in it",
        ),
        (
            added(json!([{"id": 8, "content": "<pad>"}])),
            "token 8 is '<pad>' in it and missing",
        ),
        // The base model of a fine-tune that added its own, or Qwen2.5 for
        // Qwen3, which has all tokens but the last few.
        (
            added(json!([{"id": 5, "content": "<|im_start|>"}])),
            "token 6 is missing in it and '<|im_end|>' in the GGUF",
        ),
        (refusal("{"), "the given tokenizer.json is not valid"),
        (refusal("[]"), "the given tokenizer.json is not valid"),
    ] {
        assert!(message.contains(reason), "{message}");
    }
    // The runtime would ignore a damaged file and go on without its contents.
    for name in ["tokenizer_config.json", "generation_config.json"] {
        fs::write(dir.path().join(name), "<html>").unwrap();
        let message = refusal(&own_tokenizer().to_string());
        assert!(
            message.contains(&format!("the given {name} is not valid")),
            "{message}"
        );
        fs::write(dir.path().join(name), "{}").unwrap();
    }
}

#[test]
fn normalized_added_tokens_keep_their_original_spelling() {
    let dir = tempfile::tempdir().unwrap();
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[7] = "<think deep>".into();
    let b = tiny_model("llama").set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    let mut own = own_tokenizer();
    own["normalizer"] = json!({"type":"Replace","pattern":{"String":" "},"content":"▁"});
    own["added_tokens"][2]["content"] = "<think deep>".into();
    own["added_tokens"][2]["normalized"] = true.into();
    own["added_tokens"][2]["special"] = false.into();
    let fast = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(fast.encode("<think deep>", false).unwrap().get_ids(), [7]);
    assert_eq!(fast.id_to_token(7).unwrap(), "<think▁deep>");
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
        .result
        .unwrap();
}

#[test]
fn a_base_vocabulary_stop_token_needs_a_numeric_id() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.eos_token_id")
        .unset("tokenizer.ggml.token_type")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "a",
                "b",
                "Ġ",
                "ab",
                "[PAD4]",
                "<|im_start|>",
                "</s>",
                "<think>",
            ]),
        );
    let mut own = own_tokenizer();
    own["model"]["vocab"]["<|im_start|>"] = 5.into();
    own["model"]["vocab"]["</s>"] = 6.into();
    own["model"]["vocab"]["<think>"] = 7.into();
    own["model"]["merges"] = json!(["a b"]);
    own["added_tokens"] = json!([]);
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    fs::write(
        dir.path().join("special_tokens_map.json"),
        r#"{"bos_token":null,"eos_token":"ab"}"#,
    )
    .unwrap();
    for input in [b.clone(), b.unset("tokenizer.ggml.tokens")] {
        let run = Run::with_tokenizer(&input, Some(dir.path().to_path_buf()));
        let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
        assert_eq!(fast.encode("ab", false).unwrap().get_ids(), [3]);
        for name in ["config.json", "generation_config.json"] {
            assert_eq!(run.json(name)["eos_token_id"], 3);
        }
    }
}

#[test]
fn added_tokens_cannot_split_an_ordinary_merge() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama");
    let mut own = own_tokenizer();
    let fast = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(fast.encode("ab", false).unwrap().get_ids(), [3]);
    for (piece, id) in [("a", 0), ("b", 1)] {
        let mut extra = own["added_tokens"][0].clone();
        extra["id"] = id.into();
        extra["content"] = piece.into();
        own["added_tokens"].as_array_mut().unwrap().push(extra);
        let fast = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
        assert_eq!(fast.encode("ab", false).unwrap().get_ids(), [0, 1]);
        fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        assert!(run.refusal().contains("intercepts"));
        own["added_tokens"].as_array_mut().unwrap().pop();
    }
}

#[test]
fn a_sparse_base_token_cannot_share_the_eos_id() {
    let dir = tempfile::tempdir().unwrap();
    let mut own = own_tokenizer();
    own["model"]["vocab"] = json!({"a":0, "b":1, "Ġ":2, "ab":3, "<|im_start|>":5, "x":6});
    let fast = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    for text in ["x", "<|im_end|>"] {
        assert_eq!(fast.encode(text, false).unwrap().get_ids(), [6]);
    }
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("token 6"));
}

fn with_ordinary_added_token(id: u32, text: &str, single_word: bool) -> Value {
    let mut own = own_tokenizer();
    let mut extra = own["added_tokens"][0].clone();
    extra["id"] = id.into();
    extra["content"] = text.into();
    extra["single_word"] = single_word.into();
    extra["special"] = false.into();
    own["added_tokens"].as_array_mut().unwrap().push(extra);
    own
}

#[test]
fn a_word_boundary_can_protect_a_merge() {
    let dir = tempfile::tempdir().unwrap();
    let own = with_ordinary_added_token(0, "a", true);
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    assert_eq!(fast.encode("ab", false).unwrap().get_ids(), [3]);
}

#[test]
fn added_merge_results_cannot_preempt_a_higher_ranked_pair() {
    let dir = tempfile::tempdir().unwrap();
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[4] = "ba".into();
    let b = tiny_model("llama")
        .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "b a"]));
    for (id, text, expected) in [(3, "ab", [3, 0]), (4, "ba", [0, 4])] {
        let mut own = with_ordinary_added_token(id, text, false);
        own["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove("[PAD4]");
        own["model"]["vocab"]["ba"] = 4.into();
        own["model"]["merges"] = json!(["a b", "b a"]);
        let fast = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
        assert_eq!(fast.encode("aba", false).unwrap().get_ids(), expected);
        fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        if id == 4 {
            assert!(run.refusal().contains("intercepts"));
        } else {
            run.result.unwrap();
        }
    }
}

fn check_extraction(b: &Builder, own: Value, input: &str, expected: &[u32], actual: &[u32]) {
    let dir = tempfile::tempdir().unwrap();
    let data = to_text(&own);
    let native = tokenizers::Tokenizer::from_bytes(Run::new(b).file("tokenizer.json")).unwrap();
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(native.encode(input, false).unwrap().get_ids(), expected);
    assert_eq!(external.encode(input, false).unwrap().get_ids(), actual);
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(b, Some(dir.path().to_path_buf()));
    if expected == actual {
        run.result.unwrap();
    } else {
        let why = run.refusal();
        assert!(
            why.contains("intercepts") || why.contains("disagree with GGUF scores"),
            "{why}"
        );
    }
}

fn space_merge_model() -> Builder {
    tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ġ", "ab", "Ġa", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "Ġ a"]))
}

#[test]
fn extraction_sees_a_space_before_byte_level_escaping() {
    let b = space_merge_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(0, "a", true)["added_tokens"][3].clone());
    check_extraction(&b, own, " a", &[4], &[2, 0]);
}

#[test]
fn extraction_outside_the_base_can_steal_a_neighbour() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "c", "ab", "bc", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        );
    let mut own = with_ordinary_added_token(4, "bc", false);
    own["model"]["vocab"] = json!({"a":0,"b":1,"c":2,"ab":3});
    own["model"]["ignore_merges"] = true.into();
    own["added_tokens"].as_array_mut().unwrap().rotate_right(1);
    own["pre_tokenizer"] = Run::new(&b).json("tokenizer.json")["pre_tokenizer"].clone();
    check_extraction(&b, own, "abc", &[3, 2], &[0, 4]);
}

#[test]
fn extraction_preserves_the_gguf_user_defined_tokens() {
    let b = tiny_model("llama").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 4, 1, 1, 5, 3, 3, 4]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(0, "a", true)["added_tokens"][3].clone());
    check_extraction(&b, own, "ab", &[0, 1], &[0, 1]);
}

#[test]
fn extraction_keeps_declared_roles_without_types() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.token_type")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<", "s", ">", ">>", "x", "<s>", "</s>", "/"]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["> >"]));
    let mut own = own_tokenizer();
    own["model"]["vocab"] = json!({"<":0,"s":1,">":2,">>":3,"x":4,"<s>":5,"</s>":6,"/":7});
    own["model"]["merges"] = json!(["> >"]);
    own["added_tokens"].as_array_mut().unwrap().pop();
    own["added_tokens"][0]["content"] = "<s>".into();
    own["added_tokens"][1]["content"] = "</s>".into();
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    assert_eq!(fast.encode("<s>>", false).unwrap().get_ids(), [5, 2]);
}

#[test]
fn extraction_does_not_renumber_an_earlier_added_token() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "c", "ab", "abc", "bc", TOKENS[5], TOKENS[6]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 4, 1, 3, 3]),
        )
        .set("tokenizer.ggml.bos_token_id", Meta::U32(6))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(7));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["vocab"] = json!({"a":0,"b":1,"c":2,"ab":3});
    own["added_tokens"].as_array_mut().unwrap().insert(
        1,
        with_ordinary_added_token(5, "bc", true)["added_tokens"][3].clone(),
    );
    check_extraction(&b, own, "abc", &[4], &[4]);
}

#[test]
fn extraction_uses_types_even_without_token_names() {
    let b = tiny_model("llama").unset("tokenizer.ggml.tokens").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
    );
    let mut own = with_ordinary_added_token(4, "bc", false);
    own["model"]["vocab"] = json!({"a":0,"b":1,"c":2,"ab":3});
    own["added_tokens"].as_array_mut().unwrap().rotate_right(1);
    let dir = tempfile::tempdir().unwrap();
    let data = to_text(&own);
    let fast = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(fast.encode("abc", false).unwrap().get_ids(), [0, 4]);
    own["added_tokens"].as_array_mut().unwrap().remove(0);
    own["model"]["vocab"]["bc"] = 4.into();
    let plain = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(plain.encode("abc", false).unwrap().get_ids(), [3, 2]);
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("intercepts"));
}

#[test]
fn extraction_cannot_drop_a_user_defined_token() {
    let b = tiny_model("llama").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 4, 1, 1, 5, 3, 3, 4]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"].as_array_mut().unwrap().remove(0);
    check_extraction(&b, own, "ab", &[0, 1], &[3]);
}

#[test]
fn extraction_can_intercept_part_of_a_multibyte_character() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "Ã", "©", "aÃ", "é", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a Ã"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(4, "é", false)["added_tokens"][3].clone());
    check_extraction(&b, own, "aé", &[3, 2], &[0, 4]);
}

#[test]
fn extraction_respects_user_defined_boundaries() {
    let b = tiny_model("llama").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 4, 1, 1, 5, 3, 3, 4]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"][0]["single_word"] = true.into();
    check_extraction(&b, own, "ab", &[0, 1], &[3]);
}

#[test]
fn extraction_before_a_partial_byte_sequence() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "Ã", "©", "aÃ", "é", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a Ã"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(0, "a", false)["added_tokens"][3].clone());
    check_extraction(&b, own, "aé", &[3, 2], &[0, 1, 2]);
}

fn ranked_merge_model() -> Builder {
    tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "ba", "ab", "aba", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "b a", "a ba"]))
}

#[test]
fn extraction_cannot_bypass_ranked_merges() {
    let b = ranked_merge_model();
    check_bpe_option(&b, "ignore_merges", true.into(), "aba", &[3, 0], &[4]);
}

#[test]
fn extraction_keeps_chat_markers_next_to_words() {
    let b = tiny_model("llama");
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"][1]["single_word"] = true.into();
    check_extraction(&b, own, "ab<|im_end|>", &[3, 6], &[3]);
}

#[test]
fn extraction_keeps_merges_inside_a_user_defined_token() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "c", "ab", "abc", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 4, 3, 3, 4]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"].as_array_mut().unwrap().remove(0);
    own["model"]["vocab"]["abc"] = 4.into();
    check_extraction(&b, own, "abc", &[4], &[3, 2]);
}

#[test]
fn extraction_keeps_the_space_after_a_marker() {
    let b = space_merge_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"][2]["rstrip"] = true.into();
    check_extraction(&b, own, "<think> a", &[7, 4], &[7, 0]);
}

#[test]
fn extraction_sentencepiece_uses_its_ranks() {
    let b = ranked_merge_model()
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    check_bpe_option(&b, "ignore_merges", true.into(), "aba", &[3, 0], &[4]);
}

#[test]
fn extraction_cannot_drop_stored_merges() {
    check_bpe_option(
        &tiny_model("llama"),
        "dropout",
        1.0.into(),
        "ab",
        &[3],
        &[0, 1],
    );
}

fn check_bpe_option(
    b: &Builder,
    key: &str,
    value: Value,
    input: &str,
    expected: &[u32],
    actual: &[u32],
) {
    let run = Run::new(b);
    let mut own = run.json("tokenizer.json");
    own["model"][key] = value;
    let native = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    let external = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(native.encode(input, false).unwrap().get_ids(), expected);
    assert_eq!(external.encode(input, false).unwrap().get_ids(), actual);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains(key));
}

#[test]
fn extraction_accepts_a_string_alias_for_an_existing_stop() {
    let dir = tempfile::tempdir().unwrap();
    let b = tiny_model("llama");
    fs::write(dir.path().join("tokenizer.json"), to_text(&own_tokenizer())).unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>","added_tokens_decoder":{"6":"<|im_end|>"}}"#,
    )
    .unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    assert_eq!(
        fast.encode("ab<|im_end|>", false).unwrap().get_ids(),
        [3, 6]
    );
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>","added_tokens_decoder":{"0":"<|im_end|>"}}"#,
    )
    .unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("conflicting eos_token"));
}

#[test]
fn extraction_keeps_the_space_after_an_ordinary_token() {
    let b = space_merge_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    let mut token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
    token["rstrip"] = true.into();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "ab a", &[3, 4], &[3, 0]);
}

#[test]
fn extraction_keeps_a_stop_next_to_text_without_stored_merges() {
    let b = tiny_model("llama");
    let run = Run::new(&b);
    let mut own = run.json("tokenizer.json");
    own["added_tokens"][1]["single_word"] = true.into();
    let data = to_text(&own);
    let native = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    let prompt = "ab<|im_end|>";
    assert_eq!(native.encode(prompt, false).unwrap().get_ids(), &[3, 6]);
    assert_eq!(external.encode(prompt, false).unwrap().get_ids(), &[3]);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let input = b.unset("tokenizer.ggml.merges");
    let run = Run::with_tokenizer(&input, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("intercepts"));
}

#[test]
fn word_suffixes_cannot_replace_the_last_merge_operand() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "a", "b", "Ġ", "ab", "b</w>", TOKENS[5], TOKENS[6], TOKENS[7],
            ]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        );
    check_bpe_option(&b, "end_of_word_suffix", "</w>".into(), "ab", &[3], &[0, 4]);
}

#[test]
fn extraction_cannot_emit_a_piece_that_no_merge_makes() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "c", "ab", "abc", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        );
    // Llama 3 takes a whole word from the vocabulary, but not a part of one.
    for (pre, input, expected, actual) in [
        ("smollm", "abc", &[3, 2][..], &[4][..]),
        ("llama3", "abca", &[3, 2, 0][..], &[4, 0][..]),
    ] {
        let b = b.clone().set("tokenizer.ggml.pre", Meta::Str(pre.into()));
        // A token of the normal type is not matched as a whole, whatever its
        // role is and whatever the given tokenizer calls it.
        let mut inputs = vec![b.clone()];
        for role in ["padding", "bos", "eos"] {
            let key = format!("tokenizer.ggml.{role}_token_id");
            inputs.push(b.clone().set(&key, Meta::U32(4)));
        }
        for b in inputs {
            for special in [false, true] {
                let mut own = Run::new(&b).json("tokenizer.json");
                let mut token =
                    with_ordinary_added_token(4, "abc", false)["added_tokens"][3].clone();
                token["special"] = special.into();
                own["added_tokens"].as_array_mut().unwrap().push(token);
                check_extraction(&b, own, input, expected, actual);
            }
        }
    }
}

/// The types can be wrong about BOS and EOS, which look like markers and which
/// no merge makes. Merges that reach into them do not take them apart.
#[test]
fn extraction_keeps_mistyped_ends_next_to_merges() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["(", "<", "Ġ", "(<", "<<", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 1, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["( <", "< <"]));
    let mut own = with_ordinary_added_token(4, "<<", false);
    own["model"]["vocab"] = json!({"(":0,"<":1,"Ġ":2,"(<":3,"<<":4});
    own["model"]["merges"] = json!(["( <", "< <"]);
    let dir = tempfile::tempdir().unwrap();
    let run = |own: &Value| {
        fs::write(dir.path().join("tokenizer.json"), to_text(own)).unwrap();
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
    };
    // The ordinary token takes the first sign of the stop token.
    let external = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    let encoded = external.encode("<<|im_end|>", false).unwrap();
    assert_eq!(encoded.get_ids(), [4]);
    assert!(run(&own).refusal().contains("intercepts '<<"));

    own["added_tokens"].as_array_mut().unwrap().pop();
    crate::tokenizer::INDEX_BUILDS.with(|n| n.set(0));
    let fast = tokenizers::Tokenizer::from_bytes(run(&own).file("tokenizer.json")).unwrap();
    crate::tokenizer::INDEX_BUILDS.with(|n| assert_eq!(n.get(), 1));
    let encoded = fast.encode("(<|im_start|>(<|im_end|>", false).unwrap();
    assert_eq!(encoded.get_ids(), [0, 5, 0, 6]);
}

/// Of two tokens that overlap in the text, only the one that starts first is
/// taken, although each of them alone comes out right.
#[test]
fn extraction_cannot_take_the_start_of_a_marker() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<", ">", "Ġ", "<<", ">>", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["< <", "> >"]));
    for (id, piece, input, expected, actual) in [
        (3, "<<", "<<|im_end|>", &[0, 6][..], &[3, 1][..]),
        // Behind the marker the piece is the one that starts second.
        (4, ">>", "<|im_end|>>", &[6, 1][..], &[6, 1][..]),
    ] {
        let mut own = Run::new(&b).json("tokenizer.json");
        let token = with_ordinary_added_token(id, piece, false)["added_tokens"][3].clone();
        own["added_tokens"].as_array_mut().unwrap().push(token);
        check_extraction(&b, own, input, expected, actual);
    }

    // Here only the GGUF takes the piece as a whole.
    let b = b.set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 1, 1, 4, 1, 3, 3, 4]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"].as_array_mut().unwrap().remove(0);
    check_extraction(&b, own, "<<|im_end|>", &[3, 1], &[0, 6]);
}

/// Tokens that are matched after normalizing only get what the others left.
#[test]
fn extraction_cannot_take_the_end_of_a_normalized_marker() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[">", "-", "Ġ", ">-", ">--", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["> -", ">- -"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"][1]["normalized"] = true.into();
    check_extraction(&b, own.clone(), "<|im_end|>--", &[6, 1, 1], &[6, 1, 1]);
    let token = with_ordinary_added_token(4, ">--", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "<|im_end|>--", &[6, 1, 1], &[4]);
}

#[test]
fn extraction_of_a_single_word_starts_behind_the_space() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ġ", "ab", "ba", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "ba", true)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, " ba", &[2, 1, 0], &[2, 4]);
}

#[test]
fn extraction_of_an_ordinary_token_can_agree_with_the_merges() {
    let b = tiny_model("llama");
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, " ab", &[2, 3], &[2, 3]);
}

/// The tokenizers crate still loads a BPE model that does not say it is one.
#[test]
fn extraction_is_checked_without_a_model_type() {
    for (mut own, actual) in [
        (own_tokenizer(), &[3][..]),
        (with_ordinary_added_token(0, "a", false), &[0, 1][..]),
    ] {
        own["model"].as_object_mut().unwrap().remove("type");
        check_extraction(&tiny_model("llama"), own, "ab", &[3], actual);
    }
}

/// A piece of digits is a word of its own next to a letter or a space.
#[test]
fn extraction_cannot_split_a_number() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["0", "1", "2", "00", "12", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["0 0"]));
    for (id, piece, input, expected, actual) in [
        (4, "12", "012", &[0, 1, 2][..], &[0, 4][..]),
        (3, "00", "0000", &[3, 0, 0][..], &[3, 3][..]),
    ] {
        let mut own = Run::new(&b).json("tokenizer.json");
        let token = with_ordinary_added_token(id, piece, false)["added_tokens"][3].clone();
        own["added_tokens"].as_array_mut().unwrap().push(token);
        check_extraction(&b, own, input, expected, actual);
    }
}

#[test]
fn extraction_cannot_join_the_spaces_before_a_word() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ġ", "ab", "ĠĠ", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "Ġ Ġ"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "  ab", &[2, 2, 3], &[4, 3]);
}

#[test]
fn extraction_cannot_split_a_word_that_no_merge_makes() {
    // The second vocabulary has a space only as a part of a word.
    for (word, actual) in [("abcc", &[3, 2, 2][..]), ("Ġab", &[3][..])] {
        let b = tiny_model("llama")
            .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
            .set(
                "tokenizer.ggml.tokens",
                Meta::strs(&["a", "b", "c", "ab", word, TOKENS[5], TOKENS[6], TOKENS[7]]),
            )
            .set(
                "tokenizer.ggml.token_type",
                Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
            );
        for lstrip in [false, true] {
            let mut own = Run::new(&b).json("tokenizer.json");
            let mut token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
            token["lstrip"] = lstrip.into();
            own["added_tokens"].as_array_mut().unwrap().push(token);
            check_extraction(&b, own, &word.replace('Ġ', " "), &[4], actual);
        }
    }
}

/// What is left of a word can be in the vocabulary when the word is not.
#[test]
fn extraction_cannot_leave_a_word_that_no_merge_makes() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "c", "ab", "abc", TOKENS[5], TOKENS[6], "x"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        );
    for (input, expected, actual) in [
        ("xabc", &[7, 3, 2][..], &[7, 4][..]),
        ("abcx", &[3, 2, 7][..], &[4, 7][..]),
    ] {
        let mut own = Run::new(&b).json("tokenizer.json");
        let token = with_ordinary_added_token(7, "x", false)["added_tokens"][3].clone();
        own["added_tokens"].as_array_mut().unwrap().push(token);
        check_extraction(&b, own, input, expected, actual);
    }
}

/// A SentencePiece file that has its merges in the scores alone.
fn scored_model(last: &str) -> Builder {
    tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "<s>", "</s>", "▁", "a", "b", "ab", last]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0.0, 0.0, 0.0, -3.0, -4.0, -5.0, -2.0, -1.0]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 3, 1, 1, 1, 1, 1]),
        )
        .unset("tokenizer.ggml.merges")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
}

#[test]
fn extraction_is_checked_with_merges_from_scores() {
    let b = scored_model("▁a");
    let mut own = Run::new(&b).json("tokenizer.json");
    check_extraction(&b, own.clone(), "ab", &[7, 5], &[7, 5]);
    let token = with_ordinary_added_token(6, "ab", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "ab", &[7, 5], &[6]);
}

/// A piece that takes no part in merges is still text, and SentencePiece puts a
/// space in front of it.
#[test]
fn extraction_cannot_drop_the_space_before_an_unmerged_piece() {
    let with_token = |b: &Builder, piece: &str, special: bool| {
        let mut own = Run::new(b).json("tokenizer.json");
        let mut token = with_ordinary_added_token(7, piece, false)["added_tokens"][3].clone();
        token["special"] = special.into();
        own["added_tokens"].as_array_mut().unwrap().push(token);
        own
    };
    for (piece, expected) in [("c", &[3, 7][..]), ("bbb", &[3, 5, 5, 5][..])] {
        let b = scored_model(piece);
        for special in [false, true] {
            let own = with_token(&b, piece, special);
            check_extraction(&b, own, piece, expected, &[7]);
        }
    }

    // The scores say the same when the types are missing.
    let b = scored_model("c");
    let own = with_token(&b, "c", false);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let untyped = b.clone().unset("tokenizer.ggml.token_type");
    let run = Run::with_tokenizer(&untyped, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("intercepts 'c'"));

    // Without that space the token changes nothing.
    let b = b.set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let own = with_token(&b, "c", false);
    check_extraction(&b, own, "acb", &[4, 7, 5], &[4, 7, 5]);

    // A marker can have the wrong type here too.
    let b = scored_model("<|user|>");
    let own = with_token(&b, "<|user|>", true);
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    let encoded = fast.encode("<|user|>ab", false).unwrap();
    assert_eq!(encoded.get_ids(), [7, 3, 6]);
}

/// Without merges or scores only the original tokenizer is left to use, and a
/// marker in it can have the wrong type in the GGUF.
#[test]
fn extraction_keeps_a_mistyped_marker_without_stored_merges() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 5, 3, 3, 1]),
        )
        .unset("tokenizer.ggml.merges");
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own_tokenizer())).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    let fast = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    assert_eq!(fast.encode("ab<think>", false).unwrap().get_ids(), [3, 7]);
}

/// SentencePiece files may leave out the id of the unknown token. That it is 0
/// by default does not make a special token of the piece there.
#[test]
fn extraction_does_not_trust_a_default_id() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .unset("tokenizer.ggml.token_type");
    let dir = tempfile::tempdir().unwrap();
    for (own, ids) in [
        (own_tokenizer(), &[3][..]),
        (with_ordinary_added_token(0, "a", false), &[0, 1][..]),
    ] {
        let data = to_text(&own);
        let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
        assert_eq!(external.encode("ab", false).unwrap().get_ids(), ids);
        fs::write(dir.path().join("tokenizer.json"), data).unwrap();
        let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
        if ids == [3] {
            run.result.unwrap();
        } else {
            assert!(run.refusal().contains("intercepts 'a'"));
        }
    }
}

/// `ids` is what `own` makes of a stop token behind a word.
fn check_stop(b: &Builder, own: &Value, ids: &[u32]) {
    let dir = tempfile::tempdir().unwrap();
    let data = to_text(own);
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    let encoded = external.encode("ab<|im_end|>", false).unwrap();
    assert_eq!(encoded.get_ids(), ids);
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(b, Some(dir.path().to_path_buf()));
    if ids == [3, 6] {
        run.result.as_ref().unwrap();
        let eos = run.json("config.json")["eos_token_id"].to_string();
        assert!(eos.contains('6'), "{eos}");
    } else {
        assert!(run.refusal().contains("intercepts '<|im_end|>'"));
    }
}

/// The name makes `<|im_end|>` a stop token when nothing else does, and the
/// declared id does when the type says otherwise.
#[test]
fn extraction_keeps_a_stop_that_is_not_typed_as_one() {
    let typed = tiny_model("llama");
    let run = Run::new(&typed);
    let native = tokenizers::Tokenizer::from_bytes(run.file("tokenizer.json")).unwrap();
    let encoded = native.encode("ab<|im_end|>", false).unwrap();
    assert_eq!(encoded.get_ids(), [3, 6]);
    let by_name = typed
        .clone()
        .unset("tokenizer.ggml.token_type")
        .unset("tokenizer.ggml.eos_token_id");
    let by_id = typed.set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 1, 1, 1, 5, 3, 1, 4]),
    );
    for b in [by_name, by_id] {
        for b in [b.clone(), b.unset("tokenizer.ggml.merges")] {
            let mut own = own_tokenizer();
            check_stop(&b, &own, &[3, 6]);
            own["added_tokens"][1]["single_word"] = true.into();
            check_stop(&b, &own, &[3]);
        }
    }
}

/// Only the first stop token is tried on its own.
#[test]
fn extraction_needs_every_stop_that_is_known_by_name() {
    let names = ["<|endoftext|>", "<|im_end|>", "<think>"];
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.token_type")
        .unset("tokenizer.ggml.bos_token_id")
        .set("tokenizer.ggml.eos_token_id", Meta::U32(5))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ġ", "ab", "[PAD4]", names[0], names[1], names[2]]),
        );
    let mut own = own_tokenizer();
    for (i, name) in names.into_iter().enumerate() {
        own["model"]["vocab"][name] = (5 + i).into();
        own["added_tokens"][i]["content"] = name.into();
    }
    check_stop(&b, &own, &[3, 6]);
    own["added_tokens"].as_array_mut().unwrap().remove(1);
    check_stop(&b, &own, &[3]);
}

#[test]
fn an_ordinary_tag_is_not_a_declared_marker() {
    let b = scored_model("<a>");
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(7, "<a>", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "<a>", &[3, 0, 4, 0], &[7]);
}

#[test]
fn extraction_consults_scores_when_the_external_merge_is_missing() {
    let b = scored_model("c").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "a", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own.clone(), "ab", &[6], &[4, 5]);
    own["model"]["merges"] = json!([]);
    check_extraction(&b, own, "ab", &[6], &[4, 5]);
}

#[test]
fn extraction_cannot_join_newlines_before_a_word() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ċ", "ab", "ĊĊ", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "Ċ Ċ"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "\n\nab", &[2, 2, 3], &[4, 3]);
}

#[test]
fn extraction_checks_even_a_special_html_tag() {
    let b = scored_model("<a>");
    let mut own = Run::new(&b).json("tokenizer.json");
    let mut token = with_ordinary_added_token(7, "<a>", false)["added_tokens"][3].clone();
    token["special"] = true.into();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "<a>", &[3, 0, 4, 0], &[7]);
}

#[test]
fn extraction_checks_even_a_bos_html_tag() {
    let b = scored_model("<a>").set("tokenizer.ggml.bos_token_id", Meta::U32(7));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(7, "<a>", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "<a>", &[3, 0, 4, 0], &[7]);
}

#[test]
fn extraction_checks_restored_score_operands() {
    let b = scored_model("한")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "<s>", "</s>", "▁", "a", "글", "한글", "한"]),
        )
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!([]);
    own["model"]["vocab"].as_object_mut().unwrap().remove("한");
    let token = with_ordinary_added_token(7, "한", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "한글", &[6], &[7, 5]);
}

#[test]
fn extraction_checks_dropout_with_scores() {
    let b = scored_model("c").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "a", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    own["model"]["dropout"] = json!(1.0);
    let native = tokenizers::Tokenizer::from_bytes(Run::new(&b).file("tokenizer.json")).unwrap();
    let data = to_text(&own);
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(native.encode("ab", false).unwrap().get_ids(), [6]);
    assert_eq!(external.encode("ab", false).unwrap().get_ids(), [4, 5]);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("dropout"));
}

#[test]
fn boundary_missing_merge_without_extraction() {
    let b = scored_model("c").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!([]);
    check_extraction(&b, own, "abc", &[6, 7], &[4, 5, 7]);
}

#[test]
fn boundary_missing_merge_outside_extraction() {
    let b = scored_model("c").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!([]);
    let token = with_ordinary_added_token(7, "c", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "abc", &[6, 7], &[4, 5, 7]);
}

#[test]
fn boundary_crlf_before_extraction() {
    let b = tiny_model("llama")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["a", "b", "Ċ", "ab", "čĊ", TOKENS[5], TOKENS[6], "č"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a b", "č Ċ"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(3, "ab", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "\r\nab", &[7, 2, 3], &[4, 3]);
}

#[test]
fn boundary_extraction_shifts_digit_groups() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["0", "1", "2", "00", "22", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["0 0", "2 2"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(1, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "1100", &[1, 1, 0, 0], &[1, 1, 3]);
}

#[test]
fn rank_check_competing_tied_scores() {
    let b = scored_model("ba")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0.0, 0.0, 0.0, -3.0, -4.0, -5.0, -2.0, -2.0]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!(["b a", "a b"]);
    let token = with_ordinary_added_token(7, "ba", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "aba", &[6, 4], &[4, 7]);
}

#[test]
fn rank_check_ignore_merges() {
    let b = scored_model("bbb").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["ignore_merges"] = json!(true);
    let native = tokenizers::Tokenizer::from_bytes(Run::new(&b).file("tokenizer.json")).unwrap();
    let data = to_text(&own);
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(native.encode("bbb", false).unwrap().get_ids(), [5, 5, 5]);
    assert_eq!(external.encode("bbb", false).unwrap().get_ids(), [7]);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("ignore_merges"));
}

#[test]
fn rank_check_version_header() {
    let b = scored_model("c").set("tokenizer.ggml.add_space_prefix", Meta::Bool(false));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!(["#version: 0.2", "a b"]);
    check_extraction(&b, own, "abc", &[6, 7], &[6, 7]);
}

#[test]
fn rank_check_contraction() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "a", "ea", TOKENS[5], TOKENS[6], "d"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["e a"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'read", &[0, 1, 2, 3, 7], &[0, 1, 4, 7]);
}

#[test]
fn rank_check_unicode_numbers() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Ù", "¡", "Ù¡", "Ù¡Ù¡", "1", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Ù ¡", "Ù¡ Ù¡"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "11١١", &[4, 4, 2, 2], &[4, 4, 3]);
}

#[test]
fn tie_probe_full_contraction() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "a", "re", TOKENS[5], TOKENS[6], "rea"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["r e", "re a"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'rea", &[0, 4, 3], &[0, 7]);
}

#[test]
fn tie_probe_partial_digit() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Ù", "¡", "Ù¡", "¡Ù", "1", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["¡ Ù", "Ù ¡"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "11١١", &[4, 4, 2, 2], &[4, 4, 0, 3, 1]);
}

#[test]
fn tie_probe_same_result_crossing() {
    let b = scored_model("baa")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "</s>", "a", "b", "ab", "ba", "aba", "baa"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., -5., -4., -2., -1., -3., -3.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!(["b a", "a b", "a ba", "ba a", "ab a"]);
    check_extraction(&b, own, "abaa", &[2, 7], &[6, 2]);
}

#[test]
fn tie_probe_spaces() {
    let b = scored_model("c")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "<s>", "</s>", "▁", "▁▁", "▁▁▁", "▁▁▁▁", "c"]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., 0., -4., -1., -2., -2., -5.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    let merges = own["model"]["merges"].as_array_mut().unwrap();
    merges.swap(2, 3);
    check_extraction(&b, own, "     ", &[6, 3], &[4, 5]);
}

#[test]
fn tie_probe_non_competing() {
    let b = scored_model("▁b").set(
        "tokenizer.ggml.scores",
        Meta::F32s(vec![0., 0., 0., -3., -4., -5., -2., -2.]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"] = json!(["▁ b", "a b"]);
    check_extraction(&b, own, "ab", &[3, 6], &[3, 6]);
}

#[test]
fn edge_check_spaces_ok() {
    let b = scored_model("c")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "<s>", "</s>", "▁", "▁▁", "▁▁▁", "▁▁▁▁", "c"]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., 0., -4., -1., -2., -2., -5.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    let merges = own["model"]["merges"].as_array_mut().unwrap();
    merges.swap(3, 4);
    check_extraction(&b, own, "     ", &[6, 3], &[6, 3]);
}

#[test]
fn edge_check_letter() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "Â", "re", "µ", TOKENS[6], "reÂ"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["r e", "re Â"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'reµ", &[0, 4, 3, 5], &[0, 7, 5]);
}

#[test]
fn edge_check_digit() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Ù", "¡", "a", "¡Ù", "1", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["¡ Ù"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "11١١", &[4, 4, 0, 1, 0, 1], &[4, 4, 0, 3, 1]);
}

#[test]
fn edge_check_converging_tie() {
    let b = scored_model("abb")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "<s>", "</s>", "a", "b", "ab", "bb", "abb"]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., 0., -5., -4., -1., -1., -2.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(0, 1);
    check_extraction(&b, own.clone(), "abbb", &[5, 6], &[7, 4]);
    own["model"].as_object_mut().unwrap().remove("type");
    check_extraction(&b, own, "abbb", &[5, 6], &[7, 4]);
}

#[test]
fn context_check_neighbor() {
    let b = scored_model("ba")
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["<unk>", "</s>", "a", "b", "aa", "ab", "aab", "ba"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., -5., -4., -1., -1., -3., -2.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(0, 1);
    check_extraction(&b, own, "aaba", &[4, 7], &[6, 2]);
}

#[test]
fn context_check_mixed_digit() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Ù", "¡", "2", "¡2", "1", TOKENS[5], TOKENS[6], TOKENS[7]]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["¡ 2"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "11١2", &[4, 4, 0, 1, 2], &[4, 4, 0, 3]);
}

#[test]
fn context_check_letter() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "Í", "re", "°", "ħ", "reÍ"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["r e", "re Í"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'re\u{370}", &[0, 4, 3, 5], &[0, 7, 5]);
}

#[test]
fn chain_check_competing_descendant() {
    let b = scored_model("ba")
        .tensor(
            "token_embd.weight",
            &[WIDTH, 10],
            GgmlType::F32,
            vec![0; WIDTH as usize * 10 * 4],
        )
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "<unk>", "</s>", "a", "b", "aa", "ab", "bb", "aab", "bba", "aabb",
            ]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![0., 0., -5., -4., -1., -1., -2., -3., -4., -5.]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(0, 1);
    check_extraction(&b, own, "aabba", &[4, 8], &[9, 2]);
}

#[test]
fn chain_check_digit_prefix() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .set("tokenizer.ggml.add_bos_token", Meta::Bool(false))
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Û", "°", "2", "2Û", "1", "±", TOKENS[6], "Û°"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Û °", "2 Û"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "112۱", &[4, 4, 2, 0, 5], &[4, 4, 3, 5]);
}

#[test]
fn chain_check_letter_prefix() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "s", "Í", "°", "±", "Í°", "sÍ", "x"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Í °", "s Í"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'s\u{371}", &[0, 1, 2, 4], &[0, 6, 4]);
}

#[test]
fn joint_check_competing_descendant() {
    let b = scored_model("ba")
        .tensor(
            "token_embd.weight",
            &[WIDTH, 14],
            GgmlType::F32,
            vec![0; WIDTH as usize * 14 * 4],
        )
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "<unk>", "</s>", "a", "b", "c", "x", "y", "ab", "bc", "xa", "cy", "abc", "xabc",
                "abcy",
            ]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![
                0., 0., -8., -8., -8., -8., -8., -1., -1., -2., -3., -4., -5., -6.,
            ]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(0, 1);
    check_extraction(&b, own, "xabcy", &[5, 13], &[12, 6]);
}

#[test]
fn joint_check_digit_prefix() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .set("tokenizer.ggml.add_bos_token", Meta::Bool(false))
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Û", "°", "2", "2Û", "1", "y", TOKENS[6], "Û°"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Û °", "2 Û"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(4, "1", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "112۱", &[4, 4, 2, 0], &[4, 4, 3]);
}

#[test]
fn joint_check_letter_prefix() {
    let b = tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "s", "Í", "°", "y", "Í°", "sÍ", "x"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Í °", "s Í"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'s\u{371}", &[0, 1, 2], &[0, 6]);
}

#[test]
fn closure_check_competing_descendant() {
    let b = scored_model("ba")
        .tensor(
            "token_embd.weight",
            &[WIDTH, 14],
            GgmlType::F32,
            vec![0; WIDTH as usize * 14 * 4],
        )
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&[
                "<unk>", "</s>", "a", "b", "c", "x", "y", "ab", "bc", "cx", "xy", "abc", "abcx",
                "z",
            ]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.scores",
            Meta::F32s(vec![
                0., 0., -8., -8., -8., -8., -8., -1., -1., -2., -3., -4., -5., -6.,
            ]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(0, 1);
    check_extraction(&b, own, "abcxy", &[12, 6], &[11, 10]);
}

fn partial_digit_model() -> Builder {
    tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .set("tokenizer.ggml.add_bos_token", Meta::Bool(false))
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Û", "°", "2", "2Û", "1", "y", TOKENS[6], "Û°"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 4, 1, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Û °", "2 Û"]))
}

#[test]
fn closure_check_digit_prefix() {
    let b = partial_digit_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["id"] != 4);
    check_extraction(&b, own, "112۱", &[4, 4, 3], &[4, 4, 2, 0]);
}

fn partial_letter_model() -> Builder {
    tiny_model("llama")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "s", "ä", "¸", "ä¸", "sä¸", "©", "ä¸©"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .set(
            "tokenizer.ggml.merges",
            Meta::strs(&["ä ¸", "ä¸ ©", "s ä¸"]),
        )
}

#[test]
fn closure_check_letter_prefix() {
    let b = partial_letter_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(0, "'", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'s一", &[0, 1, 4], &[0, 5]);
}

#[test]
fn closure_check_contraction() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("qwen2".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "a", "ea", TOKENS[5], TOKENS[6], "d"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["e a"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(1, "r", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "'read", &[0, 1, 2, 3, 7], &[0, 1, 4, 7]);
}

#[test]
fn reachability_partial_letter_after_an_added_word() {
    let b = partial_letter_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    let token = with_ordinary_added_token(1, "s", false)["added_tokens"][3].clone();
    own["added_tokens"].as_array_mut().unwrap().push(token);
    check_extraction(&b, own, "s一", &[5], &[1, 4]);
}

#[test]
fn reachability_single_word_marker_changes_digit_groups() {
    let b = partial_digit_model();
    let mut own = Run::new(&b).json("tokenizer.json");
    let one = own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|t| t["id"] == 4)
        .unwrap();
    one["single_word"] = json!(true);
    check_extraction(&b, own, "112۱", &[4, 4, 3], &[4, 4, 2, 0]);
}

#[test]
fn reachability_removed_marker_exposes_unmerged_word() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("llama3".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["'", "r", "e", "a", "ea", TOKENS[5], TOKENS[6], "aa"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 4, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["a a"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["id"] != 1);
    check_extraction(&b, own, "'rea", &[0, 1, 4], &[0, 1, 2, 3]);
}

fn scored_pieces(pieces: &[&str], scores: &[f32]) -> Builder {
    let mut tokens = vec!["<unk>", "</s>"];
    tokens.extend_from_slice(pieces);
    let n = tokens.len();
    let mut kinds = vec![1; n];
    kinds[..2].copy_from_slice(&[2, 3]);
    let mut values = vec![0., 0.];
    values.extend_from_slice(scores);
    scored_model("c")
        .tensor(
            "token_embd.weight",
            &[WIDTH, n as u64],
            GgmlType::F32,
            vec![0; WIDTH as usize * n * 4],
        )
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(1))
        .set("tokenizer.ggml.tokens", Meta::strs(&tokens))
        .set("tokenizer.ggml.token_type", Meta::I32s(kinds))
        .set("tokenizer.ggml.scores", Meta::F32s(values))
}

#[test]
fn reachability_even_an_unmoved_rule_can_activate_a_competitor() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "e", "f", "ab", "cd", "ef", "bcd"],
        &[-8., -8., -8., -8., -8., -8., -2., -2., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(1, 3);
    check_extraction(&b, own, "abcd", &[8, 9], &[2, 11]);
}

#[test]
fn reachability_disjoint_swap_may_activate_an_unrelated_rule() {
    let b = scored_pieces(
        &["a", "b", "c", "x", "y", "ab", "xy", "abc"],
        &[-8., -8., -8., -8., -8., -2., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(1, 2);
    check_extraction(&b, own, "abcxy", &[9, 8], &[9, 8]);
}

#[test]
fn reachability_unrelated_rule_after_a_run() {
    let b = scored_pieces(
        &["▁", "▁▁", "▁▁▁", "a", "b", "ab"],
        &[-8., -1., -2., -8., -8., -3.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(1, 2);
    check_extraction(&b, own, "   ab", &[4, 7], &[4, 7]);
}

#[test]
fn reachability_independent_swaps_and_a_run_convert_together() {
    let b = scored_pieces(
        &["▁", "▁▁", "▁▁▁", "a", "b", "▁a", "▁b"],
        &[-8., -2., -3., -8., -8., -1., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    let merges = own["model"]["merges"].as_array_mut().unwrap();
    merges.swap(0, 1);
    merges.swap(3, 4);
    check_extraction(&b, own, "    a", &[4, 7], &[4, 7]);
}

#[test]
fn active_swaps_with_a_common_parent_can_compete() {
    let b = scored_pieces(
        &["z", "a", "b", "c", "d", "ab", "cd", "zab", "abcd"],
        &[-8., -8., -8., -8., -8., -3., -3., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(2, 3);
    check_extraction(&b, own, "zabcd", &[9, 8], &[2, 10]);
}

#[test]
fn active_partial_letter_before_an_added_word() {
    let b = partial_letter_model()
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["Ã", "Ģ", "ÃĢ", "s", "Ģs", "ä", "¸", "x"]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["Ã Ģ", "Ģ s"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(3, "s", false)["added_tokens"][3].clone());
    check_extraction(&b, own.clone(), "一s", &[5, 6, 4], &[5, 6, 1, 3]);
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()["single_word"] = true.into();
    check_extraction(&b, own, "☀s", &[4], &[1, 3]);
}

#[test]
fn active_byte_pieces_require_fallback() {
    for b in [
        scored_model("<0x0A>"),
        scored_model("<0x0A>").set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 3, 1, 1, 1, 1, 6]),
        ),
    ] {
        let mut own = Run::new(&b).json("tokenizer.json");
        check_extraction(&b, own.clone(), "a\n", &[3, 4, 7], &[3, 4, 7]);
        own["model"]["byte_fallback"] = false.into();
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
        assert!(
            Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
                .refusal()
                .contains("byte_fallback")
        );
    }
}

#[test]
fn active_score_limit_does_not_disable_validation() {
    let mut own = Run::new(&scored_model("c")).json("tokenizer.json");
    let long = "c".repeat(257);
    let b = scored_model(&long);
    own["model"]["vocab"].as_object_mut().unwrap().remove("c");
    own["model"]["vocab"][&long] = 7.into();
    own["model"]["merges"] = json!([]);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    assert!(
        Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
            .refusal()
            .contains("unreasonable length")
    );
}

#[test]
fn active_fixed_rank_does_not_imply_a_reachable_split() {
    let b = scored_pieces(
        &["a", "b", "c", "x", "ab", "bc", "abc", "xa"],
        &[-8., -8., -8., -8., -1., -2., -3., -3.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(2, 4);
    check_extraction(&b, own, "xabc", &[5, 8], &[5, 8]);
}

#[test]
fn active_run_between_independent_swaps_and_an_unrelated_rule() {
    let b = scored_pieces(
        &[
            "▁",
            "▁▁",
            "▁▁▁",
            "▁▁▁▁",
            "▁▁▁▁▁",
            "a",
            "b",
            "▁a",
            "▁b",
            "ab",
        ],
        &[-8., -2., -3., -3., -4., -8., -8., -1., -1., -5.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    let rules = own["model"]["merges"].as_array_mut().unwrap();
    rules.swap(0, 1);
    let find = |a: &str, b: &str| rules.iter().position(|r| *r == json!([a, b])).unwrap();
    let four = find("▁▁", "▁▁");
    let three = find("▁▁", "▁");
    rules.swap(three, four);
    check_extraction(&b, own, "     ", &[6], &[6]);
}

#[test]
fn active_run_replays_each_result_once() {
    let mut pieces = Vec::new();
    let mut scores = Vec::new();
    for symbol in ["-", "▁"] {
        for n in 1..=64 {
            pieces.push(symbol.repeat(n));
            scores.push(-(n as f32));
        }
    }
    let refs: Vec<_> = pieces.iter().map(String::as_str).collect();
    let b = scored_pieces(&refs, &scores);
    let mut own = Run::new(&b).json("tokenizer.json");
    // Reverse only splits of one result, preserving the score order.
    let rules = own["model"]["merges"].as_array_mut().unwrap();
    let key = |r: &Value| format!("{}{}", r[0].as_str().unwrap(), r[1].as_str().unwrap());
    for same_score in rules.chunk_by_mut(|x, y| key(x).chars().count() == key(y).chars().count()) {
        same_score.sort_by_cached_key(key);
        for group in same_score.chunk_by_mut(|x, y| key(x) == key(y)) {
            group.reverse();
        }
    }
    check_extraction(&b, own, "----", &[5], &[5]);
}

fn added_word_in_byte_vocab(pre: &str, merges: &[&str]) -> (Builder, Value) {
    let mut tokens: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .map(|ch| ch.to_string())
        .collect();
    tokens.sort();
    let a = tokens.iter().position(|s| s == "a").unwrap() as u32;
    tokens.extend(merges.iter().map(|pair| pair.replace(' ', "")));
    let refs: Vec<_> = tokens.iter().map(String::as_str).collect();
    let n = refs.len();
    let b = tiny_model("llama")
        .set("tokenizer.ggml.add_bos_token", Meta::Bool(false))
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
        .tensor(
            "token_embd.weight",
            &[WIDTH, n as u64],
            GgmlType::F32,
            vec![0; WIDTH as usize * n * 4],
        )
        .set("tokenizer.ggml.pre", Meta::Str(pre.into()))
        .set("tokenizer.ggml.tokens", Meta::strs(&refs))
        .set("tokenizer.ggml.token_type", Meta::I32s(vec![1; n]))
        .set("tokenizer.ggml.merges", Meta::strs(merges));
    let mut own = Run::new(&b).json("tokenizer.json");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(a, "a", true)["added_tokens"][3].clone());
    (b, own)
}

#[test]
fn active_single_word_does_not_split_letter_runs() {
    let (b, mut own) = added_word_in_byte_vocab("qwen2", &["a å", "a æ", "a ç"]);
    let native = tokenizers::Tokenizer::from_bytes(Run::new(&b).file("tokenizer.json")).unwrap();
    let encoded = native.encode("a好", false).unwrap();
    assert_eq!(encoded.get_ids()[0], 256);
    for normalized in [false, true] {
        own["added_tokens"]
            .as_array_mut()
            .unwrap()
            .last_mut()
            .unwrap()["normalized"] = normalized.into();
        check_extraction(&b, own.clone(), "a好", encoded.get_ids(), encoded.get_ids());
    }
}

#[test]
fn sole_parent_waits_for_both_swapped_pairs() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "ab", "cd", "abcd"],
        &[-8., -8., -8., -8., -2., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(1, 2);
    check_extraction(&b, own, "abcd", &[8], &[8]);
}

fn check_late_run_swap_skips_unaffected_consumers(rank: f32, disjoint: bool) {
    check_run_swap(rank, disjoint, false);
}

fn check_run_swap(rank: f32, disjoint: bool, unreachable: bool) {
    run_permutation(rank, disjoint, unreachable, false, false);
}

fn run_permutation(rank: f32, disjoint: bool, unreachable: bool, siblings: bool, grouped: bool) {
    let mut pieces = Vec::new();
    let mut scores = Vec::new();
    for symbol in ["a", "b"] {
        for n in 1..=256 {
            pieces.push(symbol.repeat(n));
            scores.push(-(n as f32));
        }
    }
    scores[2] = rank;
    if disjoint {
        scores[258] = rank;
    }
    if siblings {
        pieces.extend(["x", "y", "z", "xy", "xz"].map(String::from));
        scores.extend([-8., -8., -8., -1., -1.]);
    }
    let refs: Vec<_> = pieces.iter().map(String::as_str).collect();
    let b = scored_pieces(&refs, &scores);
    let mut own = Run::new(&b).json("tokenizer.json");
    let rules = own["model"]["merges"].as_array_mut().unwrap();
    let first = rules.iter().position(|r| *r == json!(["aa", "a"])).unwrap();
    let other = if unreachable {
        json!(["b", "bb"])
    } else if disjoint {
        json!(["bb", "b"])
    } else {
        json!(["a", "aa"])
    };
    let second = rules.iter().position(|r| *r == other).unwrap();
    if grouped {
        let group = [
            json!(["a", "aa"]),
            json!(["aa", "a"]),
            json!(["bb", "b"]),
            json!(["b", "bb"]),
        ];
        let mut positions: Vec<_> = group
            .iter()
            .map(|pair| rules.iter().position(|r| r == pair).unwrap())
            .collect();
        positions.sort_unstable();
        for (i, pair) in positions.into_iter().zip(group) {
            rules[i] = pair;
        }
    } else {
        rules.swap(first, second);
    }
    if siblings {
        let xy = rules.iter().position(|r| *r == json!(["x", "y"])).unwrap();
        let xz = rules.iter().position(|r| *r == json!(["x", "z"])).unwrap();
        rules.swap(xy, xz);
    }
    check_extraction(&b, own, "aaa", &[4], &[4]);
}

#[test]
fn unrelated_long_runs_do_not_exhaust_the_replay_budget() {
    check_late_run_swap_skips_unaffected_consumers(-3., false);
}

#[test]
fn edge_case_late_run_swap_skips_unaffected_consumers() {
    check_late_run_swap_skips_unaffected_consumers(-257., false);
}

#[test]
fn boundary_independent_long_runs_can_change_relative_order() {
    check_late_run_swap_skips_unaffected_consumers(-257., true);
}

fn check_private_use_before_a_single_word(merges: &[&str], first: &str, input: &str) {
    let (b, mut own) = added_word_in_byte_vocab("qwen2", merges);
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()["normalized"] = true.into();
    let id = |text: &str| own["model"]["vocab"][text].as_u64().unwrap() as u32;
    let (lead, a) = (id(first), id("a"));
    check_extraction(&b, own, input, &[lead, 257], &[lead, 256, a]);
}

#[test]
fn format_character_before_a_single_word() {
    check_private_use_before_a_single_word(&["» ¿", "»¿ a"], "ï", "\u{feff}a");
}

#[test]
fn edge_case_private_use_before_a_single_word() {
    check_private_use_before_a_single_word(&["ĥ ¶", "ĥ¶ a"], "î", "\u{e0f6}a");
}

fn check_isolated_digits_skip_symbol_completions(end: char, word: &str) {
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
    // Vary the continuation byte while holding the lead byte fixed.
    let chars: String = ('\u{80}'..=end).collect();
    let mut input = PreTokenizedString::from(chars.as_str());
    ByteLevel::new(false, false, false)
        .pre_tokenize(&mut input)
        .unwrap();
    let merges: Vec<_> = input
        .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
        .iter()
        .flat_map(|(s, _, _)| s.chars())
        .skip(1)
        .step_by(2)
        .map(|c| format!("{c} {word}"))
        .collect();
    assert_eq!(merges.len(), end as usize - 0x80 + 1);
    let refs: Vec<_> = merges.iter().map(String::as_str).collect();
    let (b, mut own) = added_word_in_byte_vocab("smollm", &refs);
    let id = own["model"]["vocab"][word].as_u64().unwrap() as u32;
    own["added_tokens"].as_array_mut().unwrap()[0] =
        with_ordinary_added_token(id, word, true)["added_tokens"][3].clone();
    let native = tokenizers::Tokenizer::from_bytes(Run::new(&b).file("tokenizer.json")).unwrap();
    let text = format!("☀{word}");
    let tokens = native.encode(text.as_str(), false).unwrap();
    assert_eq!(tokens.len(), 4);
    check_extraction(&b, own, &text, tokens.get_ids(), tokens.get_ids());
}

#[test]
fn separated_symbol_prefixes_do_not_spend_the_letter_budget() {
    check_isolated_digits_skip_symbol_completions('\u{bf}', "a");
}

#[test]
fn edge_case_isolated_digits_skip_symbol_completions() {
    check_isolated_digits_skip_symbol_completions('\u{af}', "1");
}

#[test]
fn fallback_bytes_must_be_in_the_base_vocabulary() {
    let b = scored_model("<0x0A>").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![2, 3, 3, 1, 1, 1, 1, 6]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<0x0A>");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(7, "<0x0A>", false)["added_tokens"][3].clone());
    let dir = tempfile::tempdir().unwrap();
    for enabled in [false, true] {
        own["model"]["byte_fallback"] = enabled.into();
        fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
        assert!(
            Run::with_tokenizer(&b, Some(dir.path().to_path_buf()))
                .refusal()
                .contains("byte_fallback")
        );
    }
}

#[test]
fn a_known_scalar_never_uses_its_fallback_byte() {
    let b = scored_model("<0x61>");
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["byte_fallback"] = false.into();
    check_extraction(&b, own, "a", &[3, 4], &[3, 4]);
}

#[test]
fn unreachable_earlier_rules_cannot_compete() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "bc", "abc", "ab", "cd"],
        &[-8., -8., -8., -8., -1., -2., -3., -3.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(3, 4);
    check_extraction(&b, own, "abcd", &[7, 5], &[7, 5]);
}

#[test]
fn descendants_of_a_sole_common_parent_do_not_compete() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "e", "ab", "cd", "abcd", "abcde"],
        &[-8., -8., -8., -8., -8., -3., -3., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(2, 3);
    check_extraction(&b, own, "abcde", &[10], &[10]);
}

#[test]
fn edge_case_unequal_paths_to_a_common_parent() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "e", "ab", "cd", "abe", "abecd"],
        &[-8., -8., -8., -8., -8., -3., -3., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(2, 3);
    check_extraction(&b, own, "abecd", &[10], &[10]);
}

#[test]
fn edge_case_fallback_is_not_a_literal() {
    let b = scored_model("<0x61>").set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![2, 3, 3, 1, 1, 1, 1, 6]),
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["byte_fallback"] = false.into();
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(7, "<0x61>", false)["added_tokens"][3].clone());
    check_extraction(&b, own, "<0x61>", &[3, 0], &[7]);
}

#[test]
fn edge_case_space_is_replaced_before_fallback() {
    let b = scored_model("<0x20>");
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["byte_fallback"] = false.into();
    check_extraction(&b, own, " ", &[3, 3], &[3, 3]);
}

#[test]
fn boundary_unknown_runs_need_the_same_fusion() {
    let b = scored_model("<0x20>");
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["byte_fallback"] = false.into();
    own["model"]["fuse_unk"] = false.into();
    check_extraction(&b, own, "xx", &[3, 0], &[3, 0, 0]);
}

#[test]
fn boundary_fixed_letter_protects_the_added_word() {
    let (b, own) = added_word_in_byte_vocab("smollm", &["Ģ b", "Ģb a"]);
    let id = |text: &str| own["model"]["vocab"][text].as_u64().unwrap() as u32;
    let ids = [id("ä"), id("¸"), 257];
    check_extraction(&b, own, "一ba", &ids, &ids);
}

#[test]
fn boundary_symbol_completes_a_trailing_partial_byte() {
    let (b, mut own) = added_word_in_byte_vocab("qwen2", &["! Ã"]);
    let token = own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    token["id"] = 0.into();
    token["content"] = "!".into();
    check_extraction(&b, own, "!×", &[256, 245], &[0, 127, 245]);
}

#[test]
fn boundary_extraction_precedes_nfc() {
    let (b, mut own) = added_word_in_byte_vocab("qwen2", &["x y"]);
    let token = own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    token["single_word"] = false.into();
    token["normalized"] = false.into();
    check_extraction(&b, own, "a\u{301}", &[127, 94], &[64, 136, 223]);
}

#[test]
fn boundary_sibling_on_the_same_side_cannot_steal_a_join() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "e", "ab", "cd", "abe", "abcd"],
        &[-8., -8., -8., -8., -8., -3., -3., -2., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(2, 3);
    check_extraction(&b, own, "abcd", &[10], &[10]);
}

#[test]
fn probe_added_only_unknown_is_not_a_bpe_fallback() {
    let b = scored_model("c")
        .set("tokenizer.ggml.unknown_token_id", Meta::U32(7))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["c", "<s>", "</s>", "▁", "a", "b", "ab", "<unk>"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 3, 3, 1, 1, 1, 1, 2]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    let native = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(native.encode("xx", false).unwrap().get_ids(), [3, 7]);
    own["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<unk>");
    let data = to_text(&own);
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(external.token_to_id("<unk>"), Some(7));
    assert!(external.encode("xx", false).is_err());
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("unknown"));
}

#[test]
fn probe_tekken_mark_can_continue_a_letter_run() {
    let (b, mut own) = added_word_in_byte_vocab("tekken", &["Ì ©", "a Ì"]);
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()["single_word"] = false.into();
    check_extraction(&b, own, "a\u{301}", &[257, 223], &[64, 136, 223]);
}

#[test]
fn probe_non_ascii_whitespace_can_merge_with_space() {
    let (b, own) = added_word_in_byte_vocab("smollm", &["ł Ġ"]);
    check_extraction(&b, own, "\u{a0} a", &[126, 254, 220, 64], &[126, 256, 64]);
}

#[test]
fn sparse_spaces_merge_across_missing_bytes() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.pre", Meta::Str("smollm".into()))
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["â", "ł", "âł", "a", "x", "<s>", "</s>", "z"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 1, 1, 1, 1, 3, 3, 1]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["â ł"]));
    let mut own = Run::new(&b).json("tokenizer.json");
    // Only E2 and A0 survive from E2 80 80 and C2 A0.
    let input = "\u{2000}\u{a0}a";
    check_extraction(&b, own.clone(), input, &[0, 1, 3], &[0, 1, 3]);
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(with_ordinary_added_token(3, "a", false)["added_tokens"][3].clone());
    check_extraction(&b, own, input, &[0, 1, 3], &[2, 3]);
}

#[test]
fn probe_neighbours_protect_both_underscores() {
    let (b, mut own) = added_word_in_byte_vocab("smollm", &["_ _", "__ â", "__ ã", "__ ï"]);
    let id = own["model"]["vocab"]["_"].clone();
    let token = own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    token["id"] = id;
    token["content"] = "_".into();
    check_extraction(&b, own, "__", &[256], &[256]);
}

#[test]
fn probe_independent_runs_after_removing_dead_splits() {
    check_run_swap(-257., true, true);
}

#[test]
fn probe_sibling_operands_diverge_after_the_first_scalar() {
    let b = scored_pieces(
        &["a", "b", "c", "d", "e", "ab", "cd", "ce", "abce", "abcd"],
        &[-8., -8., -8., -8., -8., -3., -3., -2., -1., -1.],
    );
    let mut own = Run::new(&b).json("tokenizer.json");
    own["model"]["merges"].as_array_mut().unwrap().swap(3, 4);
    check_extraction(&b, own, "abcd", &[11], &[11]);
}

#[test]
fn probe_ordinary_zero_is_not_named_as_unknown() {
    let b = tiny_model("llama")
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .unset("tokenizer.ggml.token_type");
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own_tokenizer())).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    assert!(run.json("tokenizer_config.json").get("unk_token").is_none());
}

#[test]
fn regression_mixed_independent_and_sibling_swaps() {
    run_permutation(-257., true, true, true, false);
}

#[test]
fn replay_grouped_runs_with_sibling_swap() {
    run_permutation(-257., true, true, true, true);
}

#[test]
fn regression_missing_untyped_zero() {
    let b = scored_model("c")
        .set(
            "tokenizer.ggml.tokens",
            Meta::strs(&["x", "<s>", "</s>", "▁", "a", "b", "ab", "c"]),
        )
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![1, 3, 3, 1, 1, 1, 1, 1]),
        );
    let mut own = Run::new(&b).json("tokenizer.json");
    let native = tokenizers::Tokenizer::from_bytes(to_text(&own)).unwrap();
    assert_eq!(native.encode("x", false).unwrap().get_ids(), [3, 0]);
    own["model"]["unk_token"] = Value::Null;
    own["model"]["vocab"].as_object_mut().unwrap().remove("x");
    own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["id"] != 0);
    let data = to_text(&own);
    let external = tokenizers::Tokenizer::from_bytes(&data).unwrap();
    assert_eq!(external.encode("x", false).unwrap().get_ids(), [3]);
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), data).unwrap();
    let b = b.unset("tokenizer.ggml.token_type");
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    assert!(run.refusal().contains("token 0 is missing"));
}

#[test]
fn regression_unigram_unknown_role() {
    let tokens = ["[UNK]", "<s>", "</s>", "▁", "a", "b", "ab", "c"];
    let b = scored_model("c")
        .set("tokenizer.ggml.tokens", Meta::strs(&tokens))
        .unset("tokenizer.ggml.token_type");
    let vocab: Vec<_> = tokens.iter().map(|t| json!([t, -1.0])).collect();
    let own = json!({"model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}});
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), to_text(&own)).unwrap();
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    run.result.as_ref().unwrap();
    assert_eq!(run.json("tokenizer_config.json")["unk_token"], "[UNK]");
}

#[test]
fn regression_tekken_digit_before_partial_letters() {
    let (b, mut own) = added_word_in_byte_vocab("tekken", &["1 å", "1 æ", "1 Ì"]);
    let id = own["model"]["vocab"]["1"].clone();
    let token = own["added_tokens"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    token["id"] = id;
    token["content"] = "1".into();
    token["single_word"] = false.into();
    check_extraction(&b, own, "1好", &[16, 161, 98, 121], &[16, 161, 98, 121]);
}
