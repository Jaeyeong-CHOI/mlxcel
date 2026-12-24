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
    assert_eq!(with_dir().json("tokenizer_config.json"), json!({"its": 1}));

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
    let b = tiny_model("llama").unset("tokenizer.ggml.tokens");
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

/// With no vocabulary in the GGUF, only a tokenizer that is too large gives
/// itself away.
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

/// The vocabulary of [`tiny_model`] as a `tokenizer.json`.
fn own_tokenizer() -> Value {
    json!({
        "model": {"vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3}},
        "added_tokens": [
            {"id": 5, "content": "<|im_start|>"},
            {"id": 6, "content": "<|im_end|>"},
            {"id": 7, "content": "<think>"},
        ],
    })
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
    own["model"]["vocab"]["<think▁deep>"] = 7.into();
    run(&b, &own).result.unwrap();
    // A unigram vocabulary.
    own["model"]["vocab"] = json!([["a", 0.0], ["b", -1.0], ["Ġ", -2.0], ["ab", -3.0]]);
    run(&b, &own).result.unwrap();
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
    declare("4");
    assert!(
        run(&b, &own)
            .refusal()
            .contains("token 4 is '<think▁deep>'")
    );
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
