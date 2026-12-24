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

//! Rebuilds the Hugging Face tokenizer files from GGUF metadata.
//!
//! A GGUF holds the vocabulary, the token types and the special token ids, but
//! only names the rule that splits text ahead of the merges
//! (`tokenizer.ggml.pre`). [`PRE_TOKENIZERS`] supplies the rule for the names
//! whose original `tokenizer.json` it has been compared with. An unknown name
//! is an error: a wrong split yields valid token ids that the model was never
//! trained on, and its answers get worse without any other sign.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{Map, Value, json};

use crate::error::{Result, malformed, unsupported};
use crate::reader::GgufFile;

/// The way out when a tokenizer cannot be rebuilt.
pub const HINT: &str = "pass the original model's tokenizer files with --tokenizer";

/// Longest SentencePiece token, in bytes, whose merges are derived. Real pieces
/// stay under 100 bytes; the work grows with the square of the length.
const MAX_PIECE_BYTES: usize = 256;
/// Upper bound on the text of all derived merges. The 256k tokens of Gemma give
/// 4.6 MB, but nested pieces could need far more memory than the file has bytes.
const MAX_MERGE_BYTES: usize = 32 << 20;

/// `tokenizer.ggml.token_type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_id(id: u64) -> Option<Self> {
        Some(match id {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => return None,
        })
    }
}

/// How a byte-level BPE vocabulary splits text before merging.
struct PreTokenizer {
    /// `tokenizer.ggml.pre` spellings.
    names: &'static [&'static str],
    split: Split,
    /// Normalize to NFC first.
    nfc: bool,
    /// Take a word that is a token as it is, without applying merges.
    ignore_merges: bool,
    /// Whether BOS is prepended when `add_bos_token` is not in the metadata.
    add_bos: bool,
}

enum Split {
    Regex(&'static str),
    /// Every digit on its own, then GPT-2's rule.
    DigitsThenGpt2,
}

/// The rules checked against the `tokenizer.json` of a model that uses them:
/// Llama 3.2, Mistral Nemo, Qwen2.5 and Qwen3, DeepSeek-R1-Distill-Qwen, and
/// SmolLM2, in this order.
const PRE_TOKENIZERS: [PreTokenizer; 5] = [
    PreTokenizer {
        names: &["llama-bpe", "llama3", "llama-v3"],
        split: Split::Regex(concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )),
        nfc: false,
        ignore_merges: true,
        add_bos: true,
    },
    PreTokenizer {
        names: &["tekken"],
        split: Split::Regex(concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
            r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )),
        nfc: false,
        ignore_merges: true,
        add_bos: true,
    },
    PreTokenizer {
        names: &["qwen2"],
        split: Split::Regex(QWEN2_SPLIT),
        nfc: true,
        ignore_merges: false,
        add_bos: false,
    },
    PreTokenizer {
        names: &["deepseek-r1-qwen"],
        split: Split::Regex(QWEN2_SPLIT),
        nfc: true,
        ignore_merges: false,
        add_bos: false,
    },
    PreTokenizer {
        names: &["smollm"],
        split: Split::DigitsThenGpt2,
        nfc: false,
        ignore_merges: false,
        add_bos: false,
    },
];

const QWEN2_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// Metadata under `tokenizer.ggml.` that both kinds of vocabulary reflect in the
/// rebuilt files, or that has no place in them.
const KNOWN_SETTINGS: [&str; 10] = [
    "add_bos_token",
    "add_eos_token",
    // Goes between the two texts of a pair, which a language model never gets.
    "add_sep_token",
    "clean_spaces",
    "merges",
    "model",
    "pre",
    "scores",
    "token_type",
    "tokens",
];

/// Control tokens that end a turn or a document in the supported families.
/// Files often name only one of them as EOS, and a chat model that is not
/// stopped at the others runs on.
const END_OF_GENERATION: [&str; 6] = [
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|im_end|>",
    "<|endoftext|>",
    END_OF_TEXT_TAG,
];
/// Also an HTML tag, which many vocabularies have as an ordinary token.
const END_OF_TEXT_TAG: &str = "</s>";

/// The special token ids of a model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenIds {
    pub bos: Option<u64>,
    /// The declared EOS token first.
    pub eos: Vec<u64>,
    pub pad: Option<u64>,
    unknown: Option<u64>,
}

/// The files that make up a Hugging Face tokenizer.
#[derive(Debug)]
pub struct TokenizerFiles {
    pub tokenizer: Value,
    pub config: Value,
}

/// The tokens of a Hugging Face tokenizer by id: the text, and whether it is an
/// added token.
pub type GivenTokens = BTreeMap<u64, (String, bool)>;

/// The vocabulary of a GGUF file.
pub struct Vocab<'a> {
    gguf: &'a GgufFile,
    model: &'a str,
    tokens: &'a [String],
    types: Vec<TokenType>,
    /// Whether the file says what the types are.
    typed: bool,
}

impl<'a> Vocab<'a> {
    /// Read the vocabulary, or `None` when the file carries none.
    ///
    /// `rows` is the height of the embedding matrix, which has to match.
    pub fn read(gguf: &'a GgufFile, rows: u64) -> Result<Option<Self>> {
        let Some(tokens) = gguf.strings("tokenizer.ggml.tokens")? else {
            return Ok(None);
        };
        if tokens.len() as u64 != rows {
            return malformed(format!(
                "the vocabulary has {} tokens, but the embedding matrix has {rows} rows",
                tokens.len()
            ));
        }
        let types = gguf.uints("tokenizer.ggml.token_type")?;
        let typed = types.is_some();
        let types = types.map_or_else(
            || Some(vec![TokenType::Normal; tokens.len()]),
            |types| types.into_iter().map(TokenType::from_id).collect(),
        );
        let Some(mut types) = types.filter(|types| types.len() == tokens.len()) else {
            return malformed("tokenizer.ggml.token_type does not describe the vocabulary");
        };
        for (id, (token, kind)) in tokens.iter().zip(&mut types).enumerate() {
            if is_filler(id, token) {
                *kind = TokenType::Unused;
            }
            // Some exporters call every added token user-defined. As in
            // llama.cpp, one that ends a turn is a control token all the same.
            let ends_a_turn = END_OF_GENERATION.contains(&token.as_str());
            if ends_a_turn
                && token != END_OF_TEXT_TAG
                && (*kind == TokenType::UserDefined || !typed)
            {
                *kind = TokenType::Control;
            }
        }
        Ok(Some(Self {
            gguf,
            model: gguf.str("tokenizer.ggml.model")?.unwrap_or_default(),
            tokens,
            types,
            typed,
        }))
    }

    fn is_sentencepiece(&self) -> bool {
        self.model == "llama"
    }

    fn token(&self, id: u64) -> &str {
        &self.tokens[id as usize]
    }

    /// Ids of the special tokens. An id outside the vocabulary counts as
    /// absent, as it does in llama.cpp.
    pub fn ids(&self) -> Result<TokenIds> {
        let id = |name: &str, default: Option<u64>| -> Result<Option<u64>> {
            let declared = self.gguf.uint(&format!("tokenizer.ggml.{name}_token_id"))?;
            let in_range = |id: &u64| *id < self.tokens.len() as u64;
            Ok(declared.filter(in_range).or(default.filter(in_range)))
        };
        // SentencePiece files may leave out ids that are at Llama's defaults.
        let default = |id| self.is_sentencepiece().then_some(id);

        let declared = [id("eos", default(2))?, id("eot", None)?, id("eom", None)?];
        let by_text = (0u64..)
            .zip(self.tokens.iter().zip(&self.types))
            .filter_map(|(id, (token, kind))| {
                (*kind == TokenType::Control && END_OF_GENERATION.contains(&token.as_str()))
                    .then_some(id)
            });
        let mut seen = BTreeSet::new();
        let eos = declared.into_iter().flatten().chain(by_text);
        Ok(TokenIds {
            bos: id("bos", default(1))?,
            eos: eos.filter(|&id| seen.insert(id)).collect(),
            pad: id("padding", None)?,
            unknown: id("unknown", default(0))?,
        })
    }

    /// Build `tokenizer.json` and `tokenizer_config.json`.
    pub fn files(&self, ids: &TokenIds) -> Result<TokenizerFiles> {
        if !self.typed {
            return unsupported(format!("the vocabulary has no token types; {HINT}"));
        }
        // Llama's exporter calls padding rows of the embedding matrix unused.
        let mut vocab = Map::new();
        for (id, (token, kind)) in self.tokens.iter().zip(&self.types).enumerate() {
            if *kind == TokenType::Unused || token.is_empty() {
                continue;
            }
            if vocab.insert(token.clone(), id.into()).is_some() {
                return malformed(format!("token '{token}' appears twice in the vocabulary"));
            }
        }
        let rules = match self.model {
            "gpt2" => self.byte_level_rules()?,
            "llama" => self.sentencepiece_rules(ids)?,
            other => {
                return unsupported(format!("tokenizer type '{other}' is not supported; {HINT}"));
            }
        };
        for (left, right) in &rules.merges {
            if let Some(missing) = [left, right, &format!("{left}{right}")]
                .into_iter()
                .find(|&part| !vocab.contains_key(part))
            {
                return malformed(format!(
                    "a merge uses '{missing}', which is not in the vocabulary"
                ));
            }
        }

        let adds_bos = self.flag("add_bos_token")?.unwrap_or(rules.add_bos);
        let adds_eos = self.flag("add_eos_token")?.unwrap_or(false);
        let prefix = ids.bos.filter(|_| adds_bos);
        let suffix = ids.eos.first().copied().filter(|_| adds_eos);
        if prefix.is_some() != adds_bos || suffix.is_some() != adds_eos {
            return unsupported(format!(
                "the tokenizer adds a BOS or EOS token that the file does not define; {HINT}"
            ));
        }

        let mut model = json!({
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
        });
        for (key, value) in rules.model {
            model[key] = value;
        }
        model["vocab"] = Value::Object(vocab);
        model["merges"] = rules
            .merges
            .iter()
            .map(|(left, right)| json!([left, right]))
            .collect();

        let tokenizer = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": self.added_tokens(),
            "normalizer": rules.normalizer,
            "pre_tokenizer": rules.pre_tokenizer,
            "post_processor": self.post_processor(prefix, suffix),
            "decoder": rules.decoder,
            "model": model,
        });

        let mut config = self.config(ids)?;
        config["add_bos_token"] = adds_bos.into();
        config["add_eos_token"] = adds_eos.into();
        if let Some(template) = self.gguf.str("tokenizer.chat_template")? {
            config["chat_template"] = template.into();
        }
        Ok(TokenizerFiles { tokenizer, config })
    }

    /// A `tokenizer_config.json` that names the special tokens. Chat templates
    /// refer to them.
    pub fn config(&self, ids: &TokenIds) -> Result<Value> {
        let mut config = json!({
            "tokenizer_class": "PreTrainedTokenizerFast",
            "clean_up_tokenization_spaces": self.flag("clean_spaces")?.unwrap_or(false),
        });
        for (key, id) in [
            ("bos_token", ids.bos),
            ("eos_token", ids.eos.first().copied()),
            ("pad_token", ids.pad),
            ("unk_token", ids.unknown),
        ] {
            if let Some(id) = id {
                config[key] = self.token(id).into();
            }
        }
        Ok(config)
    }

    /// Tokenizer settings that the file switches on and the rebuilt files do
    /// not have.
    pub fn unknown_settings(&self) -> Vec<&str> {
        let own: &[&str] = if self.is_sentencepiece() {
            &["add_space_prefix", "metaspace.prepend_scheme"]
        } else {
            &["normalizer.nfc"]
        };
        let is_known = |key: &str| match key.strip_prefix("tokenizer.ggml.") {
            Some(name) => {
                KNOWN_SETTINGS.contains(&name)
                    || own.contains(&name)
                    // Only says which token has a role.
                    || name.ends_with("_token_id")
            }
            None => key.starts_with("tokenizer.chat_template"),
        };
        let is_off = |key: &str| matches!(self.gguf.bool(key), Ok(Some(false)));
        let mut unknown: Vec<&str> = self
            .gguf
            .keys()
            .filter(|key| key.starts_with("tokenizer.") && !is_known(key) && !is_off(key))
            .collect();
        unknown.sort_unstable();
        unknown
    }

    /// Where the file puts a space in front of the text: `never`, only at its
    /// start (`first`), or also after every special token (`always`). `None`
    /// when it does not say.
    fn space_rule(&self) -> Result<Option<&str>> {
        match self.flag("add_space_prefix")? {
            Some(false) => Ok(Some("never")),
            _ => self.gguf.str("tokenizer.ggml.metaspace.prepend_scheme"),
        }
    }

    /// Whether the rebuilt tokenizer assumes a space rule that ordinary prompts
    /// depend on, because there are special tokens besides those at the ends of
    /// a text.
    pub fn assumes_space_rule(&self) -> Result<bool> {
        let ids = self.ids()?;
        let is_inner = |id: u64| {
            !ids.eos.contains(&id) && ![ids.bos, ids.pad, ids.unknown].contains(&Some(id))
        };
        let mut special = (0..)
            .zip(&self.types)
            .filter(|(_, kind)| matches!(kind, TokenType::Control | TokenType::UserDefined));
        Ok(self.is_sentencepiece()
            && self.space_rule()?.is_none()
            && special.any(|(id, _)| is_inner(id)))
    }

    /// Refuse the tokenizer of another model: its ids would stand for other
    /// tokens than the weights know, and nothing after this would notice.
    pub fn check_same(&self, given: &GivenTokens) -> Result<()> {
        let differ = |id: u64, given: Option<&str>, here: Option<&str>| {
            let quote = |token: Option<&str>| token.map_or("missing".into(), |t| format!("'{t}'"));
            unsupported(format!(
                "the given tokenizer does not match the GGUF: token {id} is {} in it and {} in \
                 the GGUF",
                quote(given),
                quote(here)
            ))
        };
        // Exporters write the spaces in some of the added tokens in another way.
        let bare = |token: &str| token.replace([' ', '▁'], "");
        for (&id, (token, added)) in given {
            let here = usize::try_from(id).ok().and_then(|id| self.tokens.get(id));
            match here {
                Some(here) if here == token || (*added && bare(here) == bare(token)) => {}
                here => return differ(id, Some(token), here.map(String::as_str)),
            }
        }
        // Without types there is no telling every kind of padding from tokens.
        if self.typed {
            for (id, (token, kind)) in (0..).zip(self.tokens.iter().zip(&self.types)) {
                let is_used = *kind != TokenType::Unused && !token.is_empty();
                if is_used && !given.contains_key(&id) {
                    return differ(id, None, Some(token));
                }
            }
        }
        Ok(())
    }

    fn flag(&self, name: &str) -> Result<Option<bool>> {
        self.gguf.bool(&format!("tokenizer.ggml.{name}"))
    }

    /// Tokens that are matched as a whole before anything else is split.
    fn added_tokens(&self) -> Value {
        self.tokens
            .iter()
            .zip(&self.types)
            .enumerate()
            .filter(|(_, (token, kind))| {
                !token.is_empty()
                    && matches!(
                        kind,
                        TokenType::Control | TokenType::Unknown | TokenType::UserDefined
                    )
            })
            .map(|(id, (token, kind))| {
                json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    // Exporters store the text that is matched before normalizing.
                    "normalized": false,
                    // Only special tokens are dropped from decoded text.
                    "special": *kind != TokenType::UserDefined,
                })
            })
            .collect()
    }

    fn post_processor(&self, prefix: Option<u64>, suffix: Option<u64>) -> Value {
        if prefix.is_none() && suffix.is_none() {
            return Value::Null;
        }
        let sequence = |name: &str, type_id: u32| -> Vec<Value> {
            let special =
                |id: u64| json!({"SpecialToken": {"id": self.token(id), "type_id": type_id}});
            prefix
                .map(special)
                .into_iter()
                .chain([json!({"Sequence": {"id": name, "type_id": type_id}})])
                .chain(suffix.map(special))
                .collect()
        };
        let special_tokens: Map<String, Value> = [prefix, suffix]
            .into_iter()
            .flatten()
            .map(|id| {
                let token = self.token(id);
                (
                    token.to_owned(),
                    json!({"id": token, "ids": [id], "tokens": [token]}),
                )
            })
            .collect();
        let pair = [sequence("A", 0), sequence("B", 1)].concat();
        json!({
            "type": "TemplateProcessing",
            "single": sequence("A", 0),
            "pair": pair,
            "special_tokens": special_tokens,
        })
    }

    /// `tokenizer.ggml.merges`, one `left right` string per merge, or `None`
    /// when the file has none. The first character is always part of `left`, so
    /// a merge of the space character splits in the right place.
    fn stored_merges(&self) -> Result<Option<Vec<(String, String)>>> {
        let merges = self.gguf.strings("tokenizer.ggml.merges")?;
        let Some(merges) = merges.filter(|merges| !merges.is_empty()) else {
            return Ok(None);
        };
        let split = |merge: &String| {
            let start = merge.chars().next()?.len_utf8();
            let at = start + merge[start..].find(' ')?;
            Some((merge[..at].to_owned(), merge[at + 1..].to_owned()))
        };
        match merges.iter().map(split).collect() {
            Some(merges) => Ok(Some(merges)),
            None => malformed("tokenizer.ggml.merges holds an entry that is not a pair"),
        }
    }

    fn byte_level_rules(&self) -> Result<Rules> {
        let name = self.gguf.str("tokenizer.ggml.pre")?.unwrap_or("default");
        let Some(pre) = PRE_TOKENIZERS.iter().find(|p| p.names.contains(&name)) else {
            return unsupported(format!(
                "the pre-tokenizer '{name}' is not supported; {HINT}"
            ));
        };
        let Some(merges) = self.stored_merges()? else {
            return malformed("the vocabulary has no merges");
        };
        let byte_level = |use_regex: bool| {
            json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": use_regex,
            })
        };
        let pre_tokenizers = match pre.split {
            Split::Regex(regex) => json!([
                {
                    "type": "Split",
                    "pattern": {"Regex": regex},
                    "behavior": "Isolated",
                    "invert": false,
                },
                byte_level(false),
            ]),
            Split::DigitsThenGpt2 => json!([
                {"type": "Digits", "individual_digits": true},
                byte_level(true),
            ]),
        };
        let nfc = self.flag("normalizer.nfc")?.unwrap_or(pre.nfc);
        Ok(Rules {
            normalizer: if nfc {
                json!({"type": "NFC"})
            } else {
                Value::Null
            },
            pre_tokenizer: json!({"type": "Sequence", "pretokenizers": pre_tokenizers}),
            decoder: byte_level(true),
            model: vec![("ignore_merges", pre.ignore_merges.into())],
            merges,
            add_bos: pre.add_bos,
        })
    }

    fn sentencepiece_rules(&self, ids: &TokenIds) -> Result<Rules> {
        let merges = match self.stored_merges()? {
            Some(merges) => merges,
            None => self.merges_from_scores()?,
        };
        let replace = json!({"type": "Replace", "pattern": {"String": " "}, "content": "▁"});
        let prepend = json!({"type": "Prepend", "prepend": "▁"});
        // The default is llama.cpp's.
        let scheme = self.space_rule()?.unwrap_or("always");
        let (normalizer, pre_tokenizer) = match scheme {
            "never" => (replace, Value::Null),
            "always" => (
                json!({"type": "Sequence", "normalizers": [prepend, replace]}),
                Value::Null,
            ),
            "first" => (
                Value::Null,
                json!({
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "first",
                    "split": false,
                }),
            ),
            other => {
                return unsupported(format!(
                    "the space prefix rule '{other}' is not supported; {HINT}"
                ));
            }
        };
        let mut decoders = vec![
            json!({"type": "Replace", "pattern": {"String": "▁"}, "content": " "}),
            json!({"type": "ByteFallback"}),
            json!({"type": "Fuse"}),
        ];
        if scheme != "never" {
            decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
        }
        Ok(Rules {
            normalizer,
            pre_tokenizer,
            decoder: json!({"type": "Sequence", "decoders": decoders}),
            model: vec![
                ("unk_token", ids.unknown.map(|id| self.token(id)).into()),
                ("fuse_unk", true.into()),
                ("byte_fallback", true.into()),
            ],
            merges,
            add_bos: true,
        })
    }

    /// Derive the merge list of a SentencePiece BPE vocabulary from its scores.
    ///
    /// SentencePiece joins the neighbours whose joined piece scores highest. As
    /// an ordered merge list, that is every way to split a piece into two other
    /// pieces, by descending score. The order among the splits of one piece is
    /// the one `generate_merges` in Hugging Face transformers gives them.
    fn merges_from_scores(&self) -> Result<Vec<(String, String)>> {
        let scores = match self.gguf.f32s("tokenizer.ggml.scores")? {
            Some(scores) if scores.len() == self.tokens.len() => scores,
            _ => return malformed("tokenizer.ggml.scores does not describe the vocabulary"),
        };
        let pieces: HashMap<&str, usize> = self
            .tokens
            .iter()
            .enumerate()
            .filter(|&(id, _)| self.types[id] == TokenType::Normal)
            .map(|(id, token)| (token.as_str(), id))
            .collect();
        if pieces.keys().any(|piece| piece.len() > MAX_PIECE_BYTES) {
            return malformed("the vocabulary has a token of unreasonable length");
        }
        // Exporters that had no scores at hand wrote one placeholder for all.
        let mut used = pieces.values().map(|&id| scores[id]);
        let first = used.next();
        if !used.any(|score| Some(score) != first) || scores.iter().any(|score| score.is_nan()) {
            return unsupported(format!(
                "the vocabulary has neither merges nor usable scores; {HINT}"
            ));
        }

        struct Merge<'a> {
            score: f32,
            /// Characters in the left part and in the whole piece.
            chars: (usize, usize),
            /// Ids of the joined piece and its two parts.
            ids: (usize, usize, usize),
            parts: (&'a str, &'a str),
        }
        let mut merges = Vec::new();
        let mut bytes = 0;
        for (&piece, &id) in &pieces {
            let length = piece.chars().count();
            for (left_chars, (at, _)) in piece.char_indices().enumerate().skip(1) {
                let (left, right) = piece.split_at(at);
                if let (Some(&l), Some(&r)) = (pieces.get(left), pieces.get(right)) {
                    bytes += piece.len();
                    if bytes > MAX_MERGE_BYTES {
                        return malformed("the vocabulary has an unreasonable number of merges");
                    }
                    merges.push(Merge {
                        score: scores[id],
                        chars: (left_chars, length),
                        ids: (id, l, r),
                        parts: (left, right),
                    });
                }
            }
        }
        merges.sort_by(|a, b| {
            let by_score = b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal);
            by_score
                .then_with(|| b.chars.cmp(&a.chars))
                .then_with(|| a.ids.cmp(&b.ids))
        });
        Ok(merges
            .into_iter()
            .map(|m| (m.parts.0.to_owned(), m.parts.1.to_owned()))
            .collect())
    }
}

/// Whether an exporter made `token` up for a row `id` of the embedding matrix
/// that has no token: `[PAD151646]`, or the older `<dummy00001>`. Until the
/// middle of 2024 they were typed like real added tokens.
fn is_filler(id: usize, token: &str) -> bool {
    let number = |prefix, suffix| -> Option<usize> {
        let rest = token.strip_prefix(prefix)?;
        rest.strip_suffix(suffix)?.parse().ok()
    };
    number("[PAD", ']') == Some(id) || number("<dummy", '>').is_some()
}

/// The parts of `tokenizer.json` that depend on the kind of vocabulary.
struct Rules {
    normalizer: Value,
    pre_tokenizer: Value,
    decoder: Value,
    /// Fields of the BPE model that differ from the defaults.
    model: Vec<(&'static str, Value)>,
    merges: Vec<(String, String)>,
    /// Whether BOS is prepended when the metadata does not say.
    add_bos: bool,
}

/// `generation_config.json`: the token ids, and the sampling settings a model
/// author stored in the file.
pub fn generation_config(gguf: &GgufFile, ids: &TokenIds) -> Result<Value> {
    let mut config = Map::new();
    ids.write_to(&mut config);
    for (key, field) in [
        ("temp", "temperature"),
        ("top_p", "top_p"),
        ("min_p", "min_p"),
        ("penalty_repeat", "repetition_penalty"),
    ] {
        if let Some(value) = gguf.float(&format!("general.sampling.{key}"))? {
            config.insert(field.into(), value.into());
        }
    }
    // Zero and negative values both turn it off.
    if let Some(top_k) = gguf.float("general.sampling.top_k")? {
        config.insert("top_k".into(), (top_k.max(0.0) as u64).into());
    }
    if let Some(temperature) = config.get("temperature").and_then(Value::as_f64) {
        config.insert("do_sample".into(), (temperature > 0.0).into());
    }
    Ok(Value::Object(config))
}

impl TokenIds {
    /// Add the ids under their Hugging Face names.
    pub fn write_to(&self, config: &mut Map<String, Value>) {
        for (key, id) in [("bos_token_id", self.bos), ("pad_token_id", self.pad)] {
            if let Some(id) = id {
                config.insert(key.into(), id.into());
            }
        }
        match self.eos.as_slice() {
            [] => {}
            [id] => {
                config.insert("eos_token_id".into(), (*id).into());
            }
            ids => {
                config.insert("eos_token_id".into(), ids.into());
            }
        }
    }
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
