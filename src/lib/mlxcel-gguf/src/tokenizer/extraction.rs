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

//! Check external BPE token extraction without changing the supplied tokenizer.
//! Scores constrain merge order even when extraction itself is unchanged.

use super::{TokenIds, TokenType, Vocab, check_bpe_options, external_rules, merge_pieces};
use crate::error::{Result, unsupported};
use crate::reader::GgufFile;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use tokenizers::{AddedToken, Tokenizer};

mod boundaries;
mod ranks;
use boundaries::{merge_spelling, uses_byte_level};

// Separate budgets per search: comparing rule indices is cheaper than encoding
// a candidate. Never silently accept a partially checked search.
const MAX_PROBES: usize = 8_192;
const MAX_COMPARISONS: usize = 8_000_000;

struct Extraction {
    // Tokens the GGUF tokenizer would extract before applying BPE.
    retained: BTreeMap<u32, AddedToken>,
    // Input text and its spelling in the merge alphabet.
    changed: Vec<(String, String)>,
    literals: Vec<String>,
    // Only ordinary external additions can be protected in this way.
    single_words: HashSet<String>,
    byte_level: bool,
    digits_then_gpt2: bool,
    tekken: bool,
}

/// Compare the external tokenizer with the same BPE using GGUF extraction
/// rules. Check score order independently of boundary probes.
///
/// `ids` are the special tokens of the GGUF, from [`Vocab::ids`] if it has a
/// vocabulary.
pub fn check_added_merges(
    gguf: &GgufFile,
    model: &Value,
    fast: &tokenizers::Tokenizer,
    vocab: Option<&Vocab<'_>>,
    ids: &TokenIds,
) -> Result<()> {
    // Older files do not say which type the model is, so ask the loaded one.
    // Missing ranks do not remove the extraction rules for control tokens.
    let tokenizers::models::ModelWrapper::BPE(bpe) = fast.get_model() else {
        return Ok(());
    };
    let stored = gguf
        .strings("tokenizer.ggml.merges")?
        .is_some_and(|rules| !rules.is_empty());
    // The scores of a SentencePiece file stand for its merges.
    let mut inferred = None;
    if let Some(v) = vocab.filter(|v| v.is_sentencepiece()) {
        // BPE resolves its fallback in the model vocabulary, not in
        // the added-token table used by Tokenizer::token_to_id.
        let unknown = ids.unknown.map(|id| v.token(id));
        let same_unknown = bpe.unk_token.as_deref() == unknown
            && unknown
                .is_none_or(|name| bpe.fuse_unk && model["vocab"][name].as_u64() == ids.unknown);
        check_fallback(v, model, bpe.byte_fallback, same_unknown)?;
        // Absent or constant scores supply no ranks. A malformed table or
        // an exhausted reconstruction budget is not evidence of equivalence.
        if !stored && gguf.keys().any(|key| key == "tokenizer.ggml.scores") {
            match v.merges_from_scores() {
                Ok(pairs) => inferred = Some(pairs),
                Err(crate::error::GgufError::Unsupported(_)) => {}
                Err(err) => return Err(err),
            }
        }
    }
    let scored = inferred.is_some();
    if scored {
        check_bpe_options(gguf, model)?;
    }

    let plan = classify(gguf, model, fast, vocab, ids, stored, scored)?;
    if let (Some(pairs), Some(v)) = (&inferred, vocab) {
        let scores = gguf.f32s("tokenizer.ggml.scores")?.unwrap_or_default();
        let by_piece: HashMap<_, _> = v.tokens.iter().map(String::as_str).zip(scores).collect();
        ranks::check_score_order(model, bpe, pairs, &by_piece)?;
    }
    if plan.changed.is_empty() {
        return Ok(());
    }

    let plain = restore_tokenizer(fast, model, &plan.retained)?;
    let encode = |t: &tokenizers::Tokenizer, input: &str| {
        t.encode(input, false).map_err(|e| {
            crate::error::GgufError::Unsupported(format!("cannot encode a tokenizer merge: {e}"))
        })
    };
    let compare = |text: &str, input: &str| {
        if encode(fast, input)?.get_ids() != encode(&plain, input)?.get_ids() {
            return unsupported(format!(
                "an added token intercepts '{text}' or changes its boundaries"
            ));
        }
        Ok(())
    };

    if plan.byte_level && fast.get_normalizer().is_some() {
        boundaries::check_compositions(&plan, fast, compare)?;
    }
    boundaries::check(&plan, model, bpe, compare)
}

// BPE falls back only after the scalar lookup fails, and only if every
// byte is in the base vocabulary. Added-only entries cannot supply bytes.
fn check_fallback(v: &Vocab<'_>, model: &Value, enabled: bool, same_unknown: bool) -> Result<()> {
    let native: HashSet<_> = v
        .tokens
        .iter()
        .zip(&v.types)
        .filter(|(_, kind)| **kind != TokenType::Unused)
        .map(|(s, _)| s.as_str())
        .collect();
    let bytes: [(bool, bool); 256] = std::array::from_fn(|i| {
        let token = format!("<0x{i:02X}>");
        (
            native.contains(token.as_str()),
            enabled && model["vocab"].get(&token).is_some(),
        )
    });
    if same_unknown && bytes.iter().all(|(a, b)| a == b) {
        return Ok(());
    }
    for c in char::MIN..=char::MAX {
        // All SentencePiece prefix schemes replace spaces with ▁ before BPE.
        if c == ' ' {
            continue;
        }
        let mut buf = [0; 4];
        let input: &str = c.encode_utf8(&mut buf);
        let seq = input.as_bytes();
        if native.contains(input) {
            continue;
        }
        let fallback = seq.iter().all(|&i| bytes[i as usize].0);
        if fallback != seq.iter().all(|&i| bytes[i as usize].1) {
            return unsupported("the external BPE disagrees with GGUF byte_fallback");
        }
        // An unk setting is immaterial if every missing scalar falls back.
        if !fallback && !same_unknown {
            return unsupported("the external BPE intercepts unknown runs differently from GGUF");
        }
    }
    Ok(())
}

fn restore_tokenizer(
    fast: &Tokenizer,
    model: &Value,
    retained: &BTreeMap<u32, AddedToken>,
) -> Result<Tokenizer> {
    let added = fast.get_added_vocabulary().get_added_tokens_decoder();
    // Pin every added-only id, not just the ordinary pieces. Otherwise the
    // library allocates retained ids from the new size of the base vocabulary.
    let mut restored = None;
    for (&id, token) in added {
        let text = token.content.as_str();
        if model["vocab"].get(text).is_none() {
            restored.get_or_insert_with(|| model.clone())["vocab"][text] = id.into();
        }
    }
    let mut plain = fast.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    if let Some(model) = restored {
        plain.with_model(
            serde_json::from_value::<tokenizers::models::ModelWrapper>(model).map_err(|e| {
                crate::error::GgufError::Unsupported(format!(
                    "cannot restore the base vocabulary: {e}"
                ))
            })?,
        );
    }
    plain.add_tokens(retained.values().cloned()).map_err(|e| {
        crate::error::GgufError::Unsupported(format!("cannot restore added tokens: {e}"))
    })?;

    Ok(plain)
}

// A role or the external special flag does not turn arbitrary markup into
// a GGUF marker. Keep the exception narrow for mislabelled chat markers.
fn looks_like_marker(token: &str) -> bool {
    let token = token.trim_start_matches(['▁', ' ']);
    matches!(token, "<s>" | "</s>" | "<unk>" | "[INST]" | "[/INST]")
        || (token.starts_with("<|")
            && token.ends_with("|>")
            && token.contains(char::is_alphanumeric))
}

fn declared_roles(gguf: &GgufFile, ids: &TokenIds) -> Result<BTreeSet<u64>> {
    // Some stop tokens are known by name only. The other roles have to be
    // declared: at the default ids of BOS and the unknown token there may well
    // be ordinary pieces.
    let mut roles: BTreeSet<u64> = ids.eos.iter().copied().collect();
    for key in gguf.keys() {
        if key.starts_with("tokenizer.ggml.")
            && key.ends_with("_token_id")
            && let Some(id) = gguf.uint(key)?
        {
            roles.insert(id);
        }
    }

    Ok(roles)
}

fn classify(
    gguf: &GgufFile,
    model: &Value,
    fast: &Tokenizer,
    vocab: Option<&Vocab<'_>>,
    ids: &TokenIds,
    stored: bool,
    scored: bool,
) -> Result<Extraction> {
    let added = fast.get_added_vocabulary().get_added_tokens_decoder();
    let mut retained = BTreeMap::new();
    let mut changed = Vec::new();
    let mut literals = Vec::new();
    let mut single_words = HashSet::new();

    let byte_level = fast.get_pre_tokenizer().is_some_and(uses_byte_level);
    // A word boundary can change in either direction: the external
    // tokenizer may add a token, remove it, or restrict its extraction.
    let mut probe = |text: &str| -> Result<()> {
        changed.push((text.to_owned(), merge_spelling(text, byte_level)?));
        Ok(())
    };
    // Types can survive even when the exporter omitted the token strings.
    let standalone;
    let types = if let Some(v) = vocab {
        v.typed.then_some(v.types.as_slice())
    } else {
        standalone = gguf
            .uints("tokenizer.ggml.token_type")?
            .map(|values| {
                values
                    .into_iter()
                    .map(TokenType::from_id)
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        crate::error::GgufError::Unsupported("invalid tokenizer token type".into())
                    })
            })
            .transpose()?;
        standalone.as_deref()
    };

    let roles = declared_roles(gguf, ids)?;
    // check_merges has already rejected malformed rules. Index operands
    // and results only if there is a possible mislabelled marker.
    let rules = external_rules(&model["merges"]).flatten();
    let merged = std::cell::LazyCell::new(|| merge_pieces(rules.clone()));
    // Exporters have given the normal type to markers too. But a marker takes no
    // part in merges, and in a file that has merges or scores to judge by, it also
    // has to look like one. Next to stored merges only BOS and EOS count, which a
    // conversion needs to be one piece each. Their role alone extracts nothing.
    let mistyped = |id: u64, text: &str, special: bool| -> Result<bool> {
        let ends_text = ids.bos == Some(id) || ids.eos.contains(&id);
        let possible = if stored || scored {
            looks_like_marker(text) && (ends_text || (scored && special))
        } else {
            true
        };
        Ok(possible && !merged.contains(&merge_spelling(text, byte_level)?))
    };
    for (&id, token) in added {
        let kind = types.and_then(|kinds| kinds.get(id as usize));
        let role = roles.contains(&u64::from(id));
        let ordinary = match types {
            Some(_) => {
                kind == Some(&TokenType::Normal)
                    && !mistyped(u64::from(id), &token.content, token.special)?
            }
            None => {
                (stored || scored)
                    && !role
                    && !token.special
                    && model["vocab"].get(&token.content).is_some()
            }
        };
        let marker = match kind {
            None | Some(TokenType::Normal) => role,
            Some(TokenType::Unused | TokenType::Byte) => false,
            Some(_) => true,
        };
        let loose = token.single_word || token.lstrip || token.rstrip;
        if kind == Some(&TokenType::Byte) {
            // Fallback pieces are emitted by BPE, never extracted literally.
            literals.push(token.content.clone());
            probe(&token.content)?;
        } else if ordinary {
            if token.single_word {
                single_words.insert(token.content.clone());
            }
            if token.lstrip || token.rstrip {
                literals.push(token.content.clone());
            }

            probe(&token.content)?;
        } else if marker && (loose || token.normalized) {
            // GGUF extracts these pieces literally, even inside a word.
            literals.push(token.content.clone());
            probe(&token.content)?;
            retained.insert(
                id,
                tokenizers::AddedToken::from(token.content.clone(), token.special)
                    .normalized(false),
            );
        } else {
            retained.insert(id, token.clone());
        }
    }
    // A user-defined piece present only in the base vocabulary is the
    // opposite mismatch: GGUF would extract it, but the external BPE won't.
    // Without types, that much is only certain of the stop tokens.
    let extracted: Vec<(u32, bool)> = match types {
        Some(kinds) => (0..)
            .zip(kinds)
            .filter(|(_, kind)| {
                matches!(
                    kind,
                    TokenType::Control | TokenType::Unknown | TokenType::UserDefined
                )
            })
            .map(|(id, kind)| (id, *kind != TokenType::UserDefined))
            .collect(),
        None => ids.eos.iter().map(|&id| (id as u32, true)).collect(),
    };
    for (id, special) in extracted {
        if !added.contains_key(&id)
            && let Some(text) = fast.id_to_token(id)
            && !text.is_empty()
        {
            probe(&text)?;

            literals.push(text.clone());
            retained.insert(
                id,
                tokenizers::AddedToken::from(text, special).normalized(false),
            );
        }
    }

    Ok(Extraction {
        retained,
        changed,
        literals,
        single_words,
        byte_level,
        tekken: gguf.str("tokenizer.ggml.pre")? == Some("tekken"),
        digits_then_gpt2: gguf.str("tokenizer.ggml.pre")?.is_some_and(|name| {
            super::PRE_TOKENIZERS.iter().any(|pre| {
                pre.names.contains(&name) && matches!(pre.split, super::Split::DigitsThenGpt2)
            })
        }),
    })
}
