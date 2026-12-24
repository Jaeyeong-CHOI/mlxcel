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

use tokenizers::Tokenizer;

use super::*;
use crate::test_support::{Builder, Meta, TOKENS, tiny_model};

fn open(b: &Builder) -> GgufFile {
    let (_dir, path) = b.write();
    GgufFile::open(&path).unwrap()
}

/// Read the vocabulary, with an embedding matrix that fits it.
fn read(gguf: &GgufFile) -> Result<Vocab<'_>> {
    let tokens = gguf.strings("tokenizer.ggml.tokens").unwrap();
    let rows = tokens.map_or(0, |t| t.len() as u64);
    Ok(Vocab::read(gguf, rows)?.expect("the file has a vocabulary"))
}

fn build(b: &Builder) -> Result<(TokenIds, TokenizerFiles)> {
    let gguf = open(b);
    let vocab = read(&gguf)?;
    let ids = vocab.ids()?;
    let files = vocab.files(&ids)?;
    Ok((ids, files))
}

/// Load the generated `tokenizer.json` the way the runtime does.
fn load(b: &Builder) -> Tokenizer {
    let (_, files) = build(b).unwrap();
    Tokenizer::from_bytes(serde_json::to_vec(&files.tokenizer).unwrap()).unwrap()
}

fn refusal(b: &Builder) -> String {
    build(b)
        .expect_err("the vocabulary must be refused")
        .to_string()
}

fn ids(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text, true).unwrap().get_ids().to_vec()
}

fn llama() -> Builder {
    tiny_model("llama")
}

#[test]
fn byte_level_vocabularies_encode_with_their_own_ids() {
    let tokenizer = load(&llama());
    assert_eq!(ids(&tokenizer, "ab a"), [3, 2, 0]);
    assert_eq!(ids(&tokenizer, "<|im_start|>ab<|im_end|>"), [5, 3, 6]);
    // The padding row is not a token.
    for (id, token) in TOKENS.iter().enumerate() {
        let expected = (*token != "[PAD4]").then(|| (*token).to_owned());
        assert_eq!(tokenizer.id_to_token(id as u32), expected);
    }
}

/// Reasoning markers are matched as a whole, but are part of the text; control
/// tokens are not.
#[test]
fn only_control_tokens_disappear_from_decoded_text() {
    let tokenizer = load(&llama());
    let encoded = ids(&tokenizer, "<|im_start|><think>ab<|im_end|>");
    assert_eq!(encoded, [5, 7, 3, 6]);
    assert_eq!(tokenizer.decode(&encoded, true).unwrap(), "<think>ab");
    assert_eq!(
        tokenizer.decode(&encoded, false).unwrap(),
        "<|im_start|><think>ab<|im_end|>"
    );
}

#[test]
fn bos_follows_the_metadata_and_then_the_pre_tokenizer() {
    let pre = |name: &str| llama().set("tokenizer.ggml.pre", Meta::Str(name.into()));
    let add = |b: Builder, v| b.set("tokenizer.ggml.add_bos_token", Meta::Bool(v));
    assert_eq!(ids(&load(&pre("smollm")), "a"), [0]);
    assert_eq!(ids(&load(&pre("llama-bpe")), "a"), [5, 0]);
    assert_eq!(ids(&load(&add(pre("smollm"), true)), "a"), [5, 0]);
    assert_eq!(ids(&load(&add(pre("llama-bpe"), false)), "a"), [0]);

    let both = add(pre("smollm"), true).set("tokenizer.ggml.add_eos_token", Meta::Bool(true));
    assert_eq!(ids(&load(&both), "a"), [5, 0, 6]);
    let (_, files) = build(&both).unwrap();
    assert_eq!(files.config["add_bos_token"], true);
    assert_eq!(files.config["add_eos_token"], true);

    // Llama 3's rule needs a BOS token even when the file does not say so.
    for b in [add(pre("smollm"), true), pre("llama-bpe")] {
        let message = refusal(&b.unset("tokenizer.ggml.bos_token_id"));
        assert!(message.contains("does not define; pass"), "{message}");
    }
}

/// Every rule in the table has to be one the tokenizers crate accepts.
#[test]
fn every_known_pre_tokenizer_loads() {
    for name in PRE_TOKENIZERS.iter().flat_map(|p| p.names) {
        let b = llama()
            .set("tokenizer.ggml.pre", Meta::Str((*name).into()))
            .set("tokenizer.ggml.add_bos_token", Meta::Bool(false));
        assert_eq!(ids(&load(&b), "ab a"), [3, 2, 0], "{name}");
    }
}

#[test]
fn qwen_text_is_normalized_unless_the_file_says_no() {
    let qwen = llama().set("tokenizer.ggml.pre", Meta::Str("qwen2".into()));
    let normalizer = |b: &Builder| build(b).unwrap().1.tokenizer["normalizer"].clone();
    assert_eq!(normalizer(&qwen), json!({"type": "NFC"}));
    let off = qwen.set("tokenizer.ggml.normalizer.nfc", Meta::Bool(false));
    assert_eq!(normalizer(&off), Value::Null);
}

#[test]
fn unknown_rules_are_refused_and_point_to_the_way_out() {
    let set = |key: &str, value: Meta| llama().set(key, value);
    for (b, reason) in [
        (
            set("tokenizer.ggml.pre", Meta::Str("gpt-9".into())),
            "'gpt-9'",
        ),
        (llama().unset("tokenizer.ggml.pre"), "'default'"),
        (
            set("tokenizer.ggml.model", Meta::Str("bert".into())),
            "'bert'",
        ),
        (llama().unset("tokenizer.ggml.token_type"), "token types"),
    ] {
        let message = refusal(&b);
        assert!(message.contains(reason), "{message}");
        assert!(message.contains("--tokenizer"), "{message}");
    }
}

#[test]
fn refuses_vocabularies_that_contradict_themselves() {
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[1] = "a".into();
    let merges = |m: &[&str]| llama().set("tokenizer.ggml.merges", Meta::strs(m));
    for b in [
        llama().set("tokenizer.ggml.tokens", Meta::Strs(tokens)),
        llama().set("tokenizer.ggml.token_type", Meta::I32s(vec![1; 7])),
        llama().set("tokenizer.ggml.token_type", Meta::I32s(vec![9; 8])),
        merges(&["a c"]),
        merges(&["b a"]),
        merges(&["ab"]),
        merges(&[""]),
    ] {
        let message = refusal(&b);
        assert!(message.starts_with("malformed"), "{message}");
    }
    // Without merges, text would silently fall apart into single characters.
    for b in [merges(&[]), llama().unset("tokenizer.ggml.merges")] {
        assert!(refusal(&b).contains("has no merges"));
    }
    let gguf = open(&llama());
    let error = Vocab::read(&gguf, 9).err().unwrap().to_string();
    assert!(
        error.contains("8 tokens") && error.contains("9 rows"),
        "{error}"
    );
}

#[test]
fn a_file_without_a_vocabulary_is_not_an_error_here() {
    let gguf = open(&llama().unset("tokenizer.ggml.tokens"));
    assert!(Vocab::read(&gguf, 8).unwrap().is_none());
}

#[test]
fn every_end_of_turn_token_stops_generation() {
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[0] = "<|endoftext|>".into();
    let b = llama()
        .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![3, 1, 1, 1, 5, 3, 3, 4]),
        )
        .set("tokenizer.ggml.padding_token_id", Meta::U32(0));
    let gguf = open(&b);
    let found = Vocab::read(&gguf, 8).unwrap().unwrap().ids().unwrap();
    assert_eq!(found.eos, [6, 0], "the declared token comes first");
    assert_eq!((found.bos, found.pad), (Some(5), Some(0)));

    let mut config = Map::new();
    found.write_to(&mut config);
    assert_eq!(
        Value::Object(config),
        json!({"bos_token_id": 5, "pad_token_id": 0, "eos_token_id": [6, 0]})
    );

    // As plain text the same strings are not stop tokens.
    let plain = b.set(
        "tokenizer.ggml.token_type",
        Meta::I32s(vec![1, 1, 1, 1, 5, 3, 3, 4]),
    );
    let gguf = open(&plain);
    let found = Vocab::read(&gguf, 8).unwrap().unwrap().ids().unwrap();
    assert_eq!(found.eos, [6]);
}

/// Older exporters give every token of `added_tokens.json` the same type.
#[test]
fn an_end_of_turn_token_may_be_called_user_defined() {
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[0] = "</s>".into();
    tokens[3] = "bb".into();
    let b = llama()
        .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![4, 1, 1, 1, 5, 3, 4, 4]),
        )
        .set("tokenizer.ggml.merges", Meta::strs(&["b b"]))
        .set("tokenizer.ggml.eos_token_id", Meta::U32(5));
    let (found, files) = build(&b).unwrap();
    // `</s>` can be the HTML tag, which is not the end of anything.
    assert_eq!(found.eos, [5, 6]);
    let special = |i: usize| files.tokenizer["added_tokens"][i]["special"].clone();
    assert_eq!([0, 1, 2, 3].map(special), [false, true, true, false]);
}

#[test]
fn ids_outside_the_vocabulary_count_as_absent() {
    let b = llama()
        .set("tokenizer.ggml.padding_token_id", Meta::U32(u32::MAX))
        .set("tokenizer.ggml.bos_token_id", Meta::U32(8));
    let (found, files) = build(&b).unwrap();
    assert_eq!((found.bos, found.pad), (None, None));
    assert!(files.config.get("pad_token").is_none());
}

#[test]
fn keeps_the_chat_template_and_the_sampling_defaults() {
    let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let b = llama()
        .set("tokenizer.chat_template", Meta::Str(template.into()))
        .set("general.sampling.temp", Meta::F32(0.6))
        .set("general.sampling.top_k", Meta::I32(20))
        .set("general.sampling.top_p", Meta::F32(0.95));
    let (found, files) = build(&b).unwrap();
    assert_eq!(files.config["chat_template"], template);
    assert_eq!(files.config["bos_token"], "<|im_start|>");
    assert_eq!(files.config["eos_token"], "<|im_end|>");
    assert_eq!(
        generation_config(&open(&b), &found).unwrap(),
        json!({
            "bos_token_id": 5,
            "eos_token_id": 6,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "do_sample": true,
        })
    );
    let off = llama()
        .set("general.sampling.temp", Meta::F32(0.0))
        .set("general.sampling.top_k", Meta::I32(-1));
    let config = generation_config(&open(&off), &TokenIds::default()).unwrap();
    assert_eq!(
        config,
        json!({"temperature": 0.0, "top_k": 0, "do_sample": false})
    );
}

/// Rows that an exporter made up are no tokens, whatever type it gave them.
#[test]
fn made_up_rows_do_not_become_tokens() {
    let has = |text: &str| {
        let mut tokens = TOKENS;
        tokens[7] = text;
        let b = llama().set("tokenizer.ggml.tokens", Meta::strs(&tokens));
        load(&b).token_to_id(text) == Some(7)
    };
    assert!(!has("[PAD7]"));
    assert!(!has("<dummy00001>"));
    for real in ["[PAD]", "[PAD8]", "[PAD7", "<dummy>", "<dummyx>"] {
        assert!(has(real), "{real}");
    }
}

/// Collecting the ids of repeated tokens one by one would take hours for a file
/// that is nothing but `</s>`.
#[test]
fn a_repeated_end_token_is_refused_in_time() {
    let n = 500_000;
    let b = llama()
        .set("tokenizer.ggml.tokens", Meta::strs(&vec!["</s>"; n]))
        .set("tokenizer.ggml.token_type", Meta::I32s(vec![3; n]));
    assert!(refusal(&b).contains("appears twice"));
}

#[test]
fn reports_the_settings_it_does_not_reproduce() {
    let unknown = |b: &Builder| -> Vec<String> {
        let gguf = open(b);
        let vocab = read(&gguf).unwrap();
        let unknown = vocab.unknown_settings();
        unknown.into_iter().map(str::to_owned).collect()
    };
    assert_eq!(unknown(&llama()), [""; 0]);
    assert_eq!(unknown(&sentencepiece()), [""; 0]);
    // Newer exporters write these for the supported models.
    let b = llama()
        .set("tokenizer.ggml.add_sep_token", Meta::Bool(false))
        .set("tokenizer.ggml.add_space_prefix", Meta::Bool(false))
        .set("tokenizer.ggml.clean_spaces", Meta::Bool(true))
        .set("tokenizer.ggml.fim_pre_token_id", Meta::U32(4))
        .set("tokenizer.ggml.normalizer.nfc", Meta::Bool(true))
        .set("tokenizer.chat_template.tool_use", Meta::Str("x".into()));
    assert_eq!(unknown(&b), [""; 0]);
    let config = build(&b).unwrap().1.config;
    assert_eq!(config["clean_up_tokenization_spaces"], true);

    let charsmap = "tokenizer.ggml.precompiled_charsmap";
    let lowercase = "tokenizer.ggml.normalizer.lowercase";
    let nfc = "tokenizer.ggml.normalizer.nfc";
    let prefix = "tokenizer.ggml.add_space_prefix";
    let scheme = "tokenizer.ggml.metaspace.prepend_scheme";
    let set = |b: Builder| {
        b.set(charsmap, Meta::I32s(vec![1]))
            .set(lowercase, Meta::Bool(true))
            .set(nfc, Meta::Bool(true))
            .set(prefix, Meta::Bool(true))
            .set(scheme, Meta::Str("first".into()))
    };
    // Each kind of vocabulary reads what only the other one ignores.
    let byte_level = [prefix, scheme, lowercase, charsmap];
    assert_eq!(unknown(&set(llama())), byte_level);
    assert_eq!(unknown(&set(sentencepiece())), [lowercase, nfc, charsmap]);
}

/// A SentencePiece vocabulary: `<unk> <s> </s>`, three byte tokens, then the
/// pieces. `aa` can be built from `a a`, `aaa` from `a aa` and `aa a`.
fn sentencepiece() -> Builder {
    let tokens = [
        "<unk>", "<s>", "</s>", "<0x0A>", "<0xC3>", "<0xA9>", "aa", "▁a", "aaa", "ab", "▁", "a",
        "b", "▁▁",
    ];
    let scores = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0,
    ];
    llama()
        .set("tokenizer.ggml.model", Meta::Str("llama".into()))
        .set("tokenizer.ggml.tokens", Meta::strs(&tokens))
        .set("tokenizer.ggml.scores", Meta::F32s(scores.to_vec()))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 3, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1]),
        )
        .unset("tokenizer.ggml.merges")
        .unset("tokenizer.ggml.pre")
        .unset("tokenizer.ggml.bos_token_id")
        .unset("tokenizer.ggml.eos_token_id")
}

fn merges(b: &Builder) -> Value {
    build(b).unwrap().1.tokenizer["model"]["merges"].clone()
}

#[test]
fn sentencepiece_merges_come_from_the_scores() {
    assert_eq!(
        merges(&sentencepiece()),
        json!([
            ["a", "a"],
            ["▁", "a"],
            // Two ways to build one piece: the longer left part first.
            ["aa", "a"],
            ["a", "aa"],
            ["a", "b"],
            ["▁", "▁"],
        ])
    );
    let stored = Meta::strs(&["a b", "▁ a", "aa a"]);
    assert_eq!(
        merges(&sentencepiece().set("tokenizer.ggml.merges", stored)),
        json!([["a", "b"], ["▁", "a"], ["aa", "a"]]),
        "a stored list is taken as it is"
    );
    let empty = sentencepiece().set("tokenizer.ggml.merges", Meta::strs(&[]));
    assert_eq!(merges(&empty), merges(&sentencepiece()));
}

/// The merges of equally good pieces are in the order that `generate_merges`
/// gives them: longer left part first, then longer right part.
#[test]
fn equal_scores_are_ordered_by_length() {
    let tokens = [
        "<unk>", "<s>", "</s>", "a", "b", "aa", "bb", "bbb", "aabb", "aabbb",
    ];
    let scores = [0.0, 0.0, 0.0, -9.0, -9.0, -1.0, -2.0, -3.0, -5.0, -5.0];
    let b = sentencepiece()
        .set("tokenizer.ggml.tokens", Meta::strs(&tokens))
        .set("tokenizer.ggml.scores", Meta::F32s(scores.to_vec()))
        .set(
            "tokenizer.ggml.token_type",
            Meta::I32s(vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 1]),
        );
    assert_eq!(
        merges(&b),
        json!([
            ["a", "a"],
            ["b", "b"],
            ["bb", "b"],
            ["b", "bb"],
            ["aabb", "b"],
            ["aa", "bbb"],
            ["aa", "bb"],
        ])
    );
}

/// Some exporters had no scores and wrote the same number for every piece. The
/// merge order cannot be recovered from that.
#[test]
fn placeholder_scores_are_refused() {
    for score in [0.0, -1000.0, f32::NAN] {
        let b = sentencepiece().set("tokenizer.ggml.scores", Meta::F32s(vec![score; 14]));
        let message = refusal(&b);
        assert!(message.contains("--tokenizer"), "{message}");
    }
    let none = sentencepiece().unset("tokenizer.ggml.scores");
    let too_few = sentencepiece().set("tokenizer.ggml.scores", Meta::F32s(vec![-1.0, -2.0]));
    for b in [none, too_few] {
        assert!(refusal(&b).contains("scores does not describe the vocabulary"));
    }
}

/// Deriving the merges of a token takes time that grows with the square of its
/// length; this one would take minutes.
#[test]
fn absurdly_long_pieces_are_refused() {
    let with_piece = |length: usize| {
        let mut b = sentencepiece();
        let tokens = b
            .meta
            .iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.tokens");
        let Some((_, Meta::Strs(tokens))) = tokens else {
            panic!("the vocabulary has tokens");
        };
        tokens[13] = "a".repeat(length);
        b
    };
    build(&with_piece(256)).unwrap();
    for length in [257, 1 << 20] {
        assert!(refusal(&with_piece(length)).contains("unreasonable length"));
    }
}

/// Every split of `aaaa...` is a merge when all shorter pieces exist, so the
/// merges of a small file could fill the memory.
#[test]
fn nested_pieces_are_refused() {
    let with_letters = |letters: std::ops::RangeInclusive<char>| {
        let pieces = letters.flat_map(|c| (1..=256).map(move |n| c.to_string().repeat(n)));
        let tokens: Vec<String> = ["<unk>", "<s>", "</s>"]
            .map(str::to_owned)
            .into_iter()
            .chain(pieces)
            .collect();
        let n = tokens.len();
        let types = [2, 3, 3].into_iter().chain(vec![1; n - 3]).collect();
        sentencepiece()
            .set("tokenizer.ggml.tokens", Meta::Strs(tokens))
            .set("tokenizer.ggml.token_type", Meta::I32s(types))
            .set(
                "tokenizer.ggml.scores",
                Meta::F32s((0..n).map(|i| -(i as f32)).collect()),
            )
    };
    build(&with_letters('a'..='b')).unwrap();
    let message = refusal(&with_letters('a'..='g'));
    assert!(message.contains("unreasonable number"), "{message}");
}

#[test]
fn sentencepiece_text_round_trips() {
    let tokenizer = load(&sentencepiece());
    assert_eq!(ids(&tokenizer, "ab"), [1, 7, 12], "BOS and a space prefix");
    assert_eq!(
        ids(&tokenizer, "a\né"),
        [1, 7, 3, 4, 5],
        "bytes as fallback"
    );
    for text in ["ab", " ab", "a  b", "a\né", "aaa ab"] {
        let encoded = ids(&tokenizer, text);
        assert_eq!(tokenizer.decode(&encoded, true).unwrap(), text);
    }
}

#[test]
fn sentencepiece_ids_default_to_llama_values() {
    let (found, files) = build(&sentencepiece()).unwrap();
    assert_eq!((found.bos, found.eos.as_slice()), (Some(1), &[2][..]));
    assert_eq!(files.config["unk_token"], "<unk>");
    assert_eq!(files.tokenizer["model"]["unk_token"], "<unk>");
}

#[test]
fn the_space_prefix_follows_the_metadata() {
    let scheme = |name: &str| {
        sentencepiece().set(
            "tokenizer.ggml.metaspace.prepend_scheme",
            Meta::Str(name.into()),
        )
    };
    let text = "a</s>a";
    assert_eq!(ids(&load(&sentencepiece()), text), [1, 7, 2, 7]);
    assert_eq!(ids(&load(&scheme("always")), text), [1, 7, 2, 7]);
    assert_eq!(ids(&load(&scheme("first")), text), [1, 7, 2, 11]);
    for b in [
        scheme("never"),
        sentencepiece().set("tokenizer.ggml.add_space_prefix", Meta::Bool(false)),
    ] {
        let tokenizer = load(&b);
        assert_eq!(ids(&tokenizer, text), [1, 11, 2, 11]);
        let encoded = ids(&tokenizer, " a");
        assert_eq!(tokenizer.decode(&encoded, true).unwrap(), " a");
    }
    assert!(refusal(&scheme("sometimes")).contains("'sometimes'"));
}

/// The rule only shows after a special token, and those at the ends of a text
/// are not followed by any.
#[test]
fn an_assumed_space_rule_matters_with_tokens_inside_the_prompt() {
    let assumes = |b: &Builder| {
        let gguf = open(b);
        let vocab = Vocab::read(&gguf, 14).unwrap().unwrap();
        vocab.assumes_space_rule().unwrap()
    };
    let with_type = |id: usize, kind: i32| {
        let mut types = vec![2, 3, 3, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1];
        types[id] = kind;
        sentencepiece().set("tokenizer.ggml.token_type", Meta::I32s(types))
    };
    assert!(!assumes(&sentencepiece()), "only <unk>, <s> and </s>");
    assert!(assumes(&with_type(13, 3)));
    assert!(assumes(&with_type(13, 4)));
    let pad = "tokenizer.ggml.padding_token_id";
    assert!(!assumes(&with_type(13, 3).set(pad, Meta::U32(13))));

    let prefix = "tokenizer.ggml.add_space_prefix";
    let scheme = "tokenizer.ggml.metaspace.prepend_scheme";
    assert!(assumes(&with_type(13, 3).set(prefix, Meta::Bool(true))));
    for stated in [
        with_type(13, 3).set(prefix, Meta::Bool(false)),
        with_type(13, 3).set(scheme, Meta::Str("always".into())),
        with_type(13, 3).set("tokenizer.ggml.model", Meta::Str("gpt2".into())),
    ] {
        assert!(!assumes(&stated));
    }
}
