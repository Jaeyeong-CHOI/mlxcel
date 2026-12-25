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

//! Generate bounded inputs that expose differences in token extraction.
//! Match byte fragments in the merge alphabet, but compare IDs on input text.

use super::{Extraction, MAX_COMPARISONS, MAX_PROBES, external_rules};
use crate::error::{Result, unsupported};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use tokenizers::models::bpe::BPE;

// Extraction before NFC can split a composition even if no merge touches
// the added token. Derive both sides of each pair (including Hangul) from
// the normalizer's own tables, once, not once per vocabulary entry.
pub(super) fn check_compositions(
    plan: &Extraction,
    fast: &tokenizers::Tokenizer,
    compare: impl Fn(&str, &str) -> Result<()>,
) -> Result<()> {
    use unicode_normalization_alignments::char::{compose, decompose_canonical};
    #[derive(Default)]
    struct Neighbours {
        before: BTreeSet<char>,
        after: BTreeSet<char>,
    }
    static PAIRS: std::sync::LazyLock<HashMap<char, Neighbours>> = std::sync::LazyLock::new(|| {
        let mut pairs = HashMap::<char, Neighbours>::new();
        for scalar in char::MIN..=char::MAX {
            let mut base = None;
            decompose_canonical(scalar, |c| {
                if let Some(a) = base
                    && let Some(combined) = compose(a, c)
                {
                    pairs.entry(a).or_default().after.insert(c);
                    pairs.entry(c).or_default().before.insert(a);
                    base = Some(combined);
                } else {
                    base = Some(c);
                }
            });
        }
        pairs
    });
    let raw: BTreeSet<_> = fast
        .get_added_vocabulary()
        .get_added_tokens_decoder()
        .values()
        .chain(plan.retained.values())
        .filter(|t| !t.normalized)
        .map(|t| t.content.as_str())
        .collect();
    let mut remaining = MAX_PROBES;
    for (word, _) in &plan.changed {
        if !raw.contains(word.as_str()) {
            continue;
        }
        let mut probe = |input: String| {
            if remaining == 0 {
                return unsupported("too many normalization boundaries to verify");
            }
            remaining -= 1;
            compare(word, &input)
        };
        if let Some(edges) = word.chars().last().and_then(|c| PAIRS.get(&c)) {
            for right in &edges.after {
                probe(format!("{word}{right}"))?;
            }
        }
        if let Some(edges) = word.chars().next().and_then(|c| PAIRS.get(&c)) {
            for left in &edges.before {
                probe(format!("{left}{word}"))?;
            }
        }
    }
    Ok(())
}

pub(super) fn check(
    plan: &Extraction,
    model: &Value,
    bpe: &BPE,
    compare: impl Fn(&str, &str) -> Result<()>,
) -> Result<()> {
    check_markers(plan, &compare)?;
    let pieces = || {
        let vocab = model["vocab"].as_object();
        vocab.into_iter().flat_map(|vocab| vocab.keys())
    };
    let alphabet: BTreeSet<char> = pieces().flat_map(|piece| piece.chars()).collect();

    let byte_level = plan.byte_level;
    let words: Vec<_> = plan.changed.iter().map(|(text, _)| text.as_str()).collect();
    let complete_bytes = byte_level
        && tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .iter()
            .all(|c| model["vocab"].get(c.to_string()).is_some());
    let edges = word_edges(
        &alphabet,
        byte_level,
        complete_bytes,
        pieces().map(String::as_str),
    )?;
    // With ignore_merges a word can be one piece although the merges take it
    // apart. The token can split such a word, or leave one behind.
    let mut unmerged = Vec::new();
    if bpe.ignore_merges && !words.is_empty() {
        let mut merging = bpe.clone();
        merging.ignore_merges = false;
        for piece in pieces() {
            let parts = tokenizers::Model::tokenize(&merging, piece).map_err(|e| {
                crate::error::GgufError::Unsupported(format!("cannot merge a token: {e}"))
            })?;
            if !matches!(parts.as_slice(), [part] if part.value == *piece) {
                unmerged.push(merge_input(piece, byte_level)?.into_owned());
            }
        }
    }
    check_word_pairs(&words, &unmerged, &compare)?;

    let rules = external_rules(&model["merges"]).flatten();
    let numbers = if bpe.ignore_merges && words.iter().any(|w| w.ends_with(char::is_numeric)) {
        numeric_edges(&alphabet, byte_level, pieces(), rules.clone())?
    } else {
        BTreeSet::new()
    };
    check_words(&words, &edges, &numbers, &compare)?;
    let mut continuations = BTreeSet::new();
    if complete_bytes {
        // U+0080..U+00BF each encode as C2 followed by one of 80..BF.
        let sample: String = ('\u{80}'..='\u{bf}').collect();
        continuations.extend(merge_spelling(&sample, true)?.chars().skip(1).step_by(2));
    }
    // Gather only the byte edges the probes can request. Indexing all
    // possible UTF-8 fragments is expensive even for a single merge.
    let mut wanted = ByteEdges::default();
    if byte_level {
        check_rule_boundaries(rules.clone(), &plan.changed, |_, candidate| {
            if !candidate.is_ascii() {
                for (i, _) in candidate.char_indices().rev().take(3) {
                    wanted.starts.entry(candidate[i..].to_owned()).or_default();
                }
                for (i, _) in candidate.char_indices().skip(1).take(3) {
                    wanted.ends.entry(candidate[..i].to_owned()).or_default();
                }
            }
            Ok(())
        })?;
    }
    let mut letters = None;
    let mut symbols = None;
    let mut letter_budget = MAX_PROBES;
    check_rule_boundaries(rules, &plan.changed, |text, candidate| {
        compare(text, &merge_input(candidate, byte_level)?)?;
        // The default completion may have been consumed by a higher
        // priority rule. Check partial letters at both ends of a merge.
        if byte_level && !candidate.is_ascii() {
            if letters.is_none() {
                letters = Some(ByteEdges::new(
                    &alphabet,
                    EdgeClass::Letter(plan.tekken),
                    Some(&wanted),
                )?);
            }
            let letters = letters.as_ref().unwrap();
            let protected = plan.single_words.contains(text);
            let mut probe = |input: String| {
                if letter_budget == 0 {
                    return unsupported("too many letter completions to verify");
                }
                letter_budget -= 1;
                compare(text, &input)
            };
            // In a sparse alphabet, one surviving continuation byte can
            // stand for thousands of symbols. Try the letter completions
            // at every split before spending the shared budget on symbols.
            let mut symbol_edges = Vec::new();
            for (i, first) in candidate.char_indices().rev().take(3) {
                // A partial scalar must start at a lead byte, not a
                // continuation byte or an already complete ASCII scalar.
                if !continuations.is_empty() && (first.is_ascii() || continuations.contains(&first))
                {
                    continue;
                }
                let prefix = merge_input(&candidate[..i], true)?;
                if protected && fixed_neighbour(&prefix, text) {
                    continue;
                }
                // Tekken isolates each digit before merging. Completing
                // the next scalar cannot change this one-digit token.
                if plan.tekken && prefix == text && is_ascii_digit(text) {
                    continue;
                }
                let fragment = &candidate[i..];
                if !(protected && prefix == text)
                    && let Some(chars) = letters.starts.get(fragment)
                {
                    for c in chars {
                        probe(format!("{prefix}{c}"))?;
                    }
                }
                // Punctuation can continue into another symbol. A letter
                // instead ends its run here; following marks are word
                // characters and protect a whole-word addition.
                if prefix.ends_with(|c: char| c.is_ascii_alphanumeric()) {
                    continue;
                }
                symbol_edges.push((prefix, fragment));
            }
            for (prefix, fragment) in symbol_edges {
                if symbols.is_none() {
                    symbols = Some(ByteEdges::new(&alphabet, EdgeClass::Symbol, Some(&wanted))?);
                }
                if let Some(chars) = symbols.as_ref().unwrap().starts.get(fragment) {
                    for c in chars {
                        probe(format!("{prefix}{c}"))?;
                    }
                }
            }
            // A non-word prefix can be grouped with the next letter by
            // the pre-tokenizer without protecting a single-word addition.
            for (i, next) in candidate.char_indices().skip(1).take(3) {
                // A complete scalar cannot be followed by a continuation
                // byte unless BPE can skip an absent byte in between.
                if continuations.contains(&next) {
                    continue;
                }
                let suffix = merge_input(&candidate[i..], true)?;
                // A fixed ASCII word character protects the only occurrence
                // regardless of which scalar completes the partial prefix.
                if protected && fixed_neighbour(&suffix, text) {
                    continue;
                }
                let adjacent = suffix == text;
                if adjacent && plan.tekken && is_ascii_digit(text) {
                    continue;
                }
                // Digits are isolated before GPT-2 runs. A preceding
                // partial scalar can never merge into an ASCII digit.
                if adjacent
                    && plan.digits_then_gpt2
                    && text.starts_with(|c: char| c.is_ascii_digit())
                {
                    continue;
                }
                if !(adjacent && protected)
                    && let Some(chars) = letters.ends.get(&candidate[..i])
                {
                    for c in chars {
                        probe(format!("{c}{suffix}"))?;
                    }
                }
                // GPT-2 separates non-letter prefixes from ASCII letters
                // (except ASCII space, never a partial byte).
                if adjacent
                    && plan.digits_then_gpt2
                    && text.starts_with(|c: char| c.is_ascii_alphabetic())
                {
                    continue;
                }
                if symbols.is_none() {
                    symbols = Some(ByteEdges::new(&alphabet, EdgeClass::Symbol, Some(&wanted))?);
                }
                if let Some(chars) = symbols.as_ref().unwrap().ends.get(&candidate[..i]) {
                    for c in chars {
                        probe(format!("{c}{suffix}"))?;
                    }
                }
            }
        }
        Ok(())
    })
}

// In fixed ASCII text a neighbouring word character prevents a
// single_word match, regardless of what completes the partial scalar.
// Include overlapping occurrences, e.g. both underscores in "__".
fn fixed_neighbour(input: &str, word: &str) -> bool {
    if !input.is_ascii() || !word.is_ascii() || word.is_empty() || !input.contains(word) {
        return false;
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    input.char_indices().all(|(i, _)| {
        !input[i..].starts_with(word)
            || input[..i].ends_with(is_word)
            || input[i + word.len()..].starts_with(is_word)
    })
}

fn check_markers(plan: &Extraction, compare: impl Fn(&str, &str) -> Result<()>) -> Result<()> {
    // The marker itself can contain a merge. Also exercise word boundaries
    // and spaces outside the marker, before any byte-level escaping.
    for text in &plan.literals {
        compare(text, text)?;
        for edge in ["a", " "] {
            compare(text, &format!("{edge}{text}"))?;
            compare(text, &format!("{text}{edge}"))?;
        }
    }
    // Of two tokens that overlap in the text, the one that starts first is taken
    // and the other is lost. So a difference in extraction can cost a marker that
    // both sides keep on its own. Join only those that do overlap.
    let altered: BTreeSet<&str> = plan.changed.iter().map(|(text, _)| text.as_str()).collect();
    let markers: BTreeSet<&str> = plan.retained.values().map(|t| t.content.as_str()).collect();
    for text in &markers {
        compare(text, text)?;
    }
    check_overlaps(&altered, &markers, |joined| compare(joined, joined))
}

fn is_ascii_digit(text: &str) -> bool {
    matches!(text.as_bytes(), [digit] if digit.is_ascii_digit())
}

#[cfg(test)]
#[test]
fn regression_whitespace_pairs_without_merges() {
    let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    let edges = word_edges(&alphabet, true, true, std::iter::empty()).unwrap();
    assert!(edges.contains(&"  ".to_owned()));
    assert_eq!(edges.iter().filter(|s| s.chars().count() == 2).count(), 36);
}

#[cfg(test)]
#[test]
fn replay_unrelated_lead_bytes_do_not_expand_whitespace_pairs() {
    let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    let pieces = ["Â©", "áĦ", "âĤ", "ãģ"];
    let edges = word_edges(&alphabet, true, true, pieces.into_iter()).unwrap();
    assert_eq!(edges.iter().filter(|s| s.chars().count() == 2).count(), 36);
}

#[cfg(test)]
#[test]
fn replay_whitespace_can_overlap_a_piece_by_one_byte() {
    let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    let space = merge_spelling("\u{2000}", true).unwrap();
    let first = space.chars().next().unwrap();
    let last = space.chars().last().unwrap();
    for piece in [format!("Ġ{first}"), format!("{last}Ġ"), "âĢ".to_owned()] {
        let edges = word_edges(&alphabet, true, true, std::iter::once(piece.as_str())).unwrap();
        assert!(edges.iter().any(|s| s == " \u{2000}"));
        assert!(edges.iter().any(|s| s == "\u{2000} "));
    }
}

fn word_edges<'a>(
    alphabet: &BTreeSet<char>,
    byte_level: bool,
    complete_bytes: bool,
    pieces: impl Iterator<Item = &'a str>,
) -> Result<Vec<String>> {
    let mut edges: Vec<String> = (' '..='~')
        .filter(|c| match c {
            ' ' => [' ', 'Ġ', '▁'].iter().any(|c| alphabet.contains(c)),
            c => alphabet.contains(c),
        })
        .map(String::from)
        .collect();
    // Trailing whitespace and whitespace before a word can split differently.
    let mut whitespace = Vec::new();
    // With all bytes present, a piece touching a space contains two bytes
    // in sequence or crosses its left or right edge. A shared UTF-8 lead
    // byte alone (e.g. © and NBSP) is not enough.
    let mut joined = BTreeSet::new();
    let mut before = BTreeSet::new();
    let mut after = BTreeSet::new();
    if byte_level {
        for piece in pieces {
            for (a, b) in piece.chars().zip(piece.chars().skip(1)) {
                joined.insert((a, b));
                before.insert(b);
                after.insert(a);
            }
        }
    }
    // A trailing Unicode space can merge with an ASCII space left
    // behind by extraction, even when no merge contains the token.
    for c in ('\t'..='\r')
        .chain([' ', '\u{85}', '\u{a0}', '\u{1680}'])
        .chain('\u{2000}'..='\u{200a}')
        .chain(['\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}'])
    {
        let edge = c.to_string();
        let escaped = merge_spelling(&edge, byte_level)?;
        if (c == ' ' && alphabet.contains(&'▁'))
            || alphabet.contains(&c)
            || escaped.chars().any(|ch| alphabet.contains(&ch))
        {
            if c != ' ' {
                edges.push(edge.clone());
            }
            // Keep ASCII split contexts. Extra Unicode pairs matter
            // when either space can participate in a multi-byte piece.
            let relevant = !byte_level
                // Dropping unknown bytes can expose any byte at either edge.
                || (!complete_bytes
                    && escaped
                        .chars()
                        .any(|ch| before.contains(&ch) || after.contains(&ch)))
                || escaped.starts_with(|ch| before.contains(&ch))
                || escaped.ends_with(|ch| after.contains(&ch))
                || escaped
                    .chars()
                    .zip(escaped.chars().skip(1))
                    .any(|pair| joined.contains(&pair));
            whitespace.push((c, relevant));
        }
    }
    for &(first, left) in &whitespace {
        for &(second, right) in &whitespace {
            if left || right || (first.is_ascii() && second.is_ascii()) {
                edges.push(format!("{first}{second}"));
            }
        }
    }

    Ok(edges)
}

fn numeric_edges<'a>(
    alphabet: &BTreeSet<char>,
    byte_level: bool,
    pieces: impl Iterator<Item = &'a String>,
    rules: impl Iterator<Item = (&'a str, &'a str)>,
) -> Result<BTreeSet<Cow<'a, str>>> {
    // Llama 3 splits runs into groups of three. Extraction can shift the
    // next group even if the affected merge shares no digits with the token.
    let mut numbers = BTreeSet::new();
    if byte_level {
        let digits = ByteEdges::new(alphabet, EdgeClass::Number, None)?;
        let mut budget = MAX_PROBES;
        for (left, right) in rules {
            if let (Some(first), Some(second)) = (digits.ends.get(left), digits.starts.get(right)) {
                let count = first.len().saturating_mul(second.len());
                if count > budget {
                    return unsupported("too many numeric completions to verify");
                }
                budget -= count;
                for a in first {
                    for b in second {
                        numbers.insert(Cow::Owned(format!("{a}{b}")));
                    }
                }
            }
        }
    }
    for piece in pieces {
        let input = merge_input(piece, byte_level)?;
        if matches!(input.chars().count(), 2 | 3) && input.chars().all(char::is_numeric) {
            numbers.insert(input);
        } else if input.chars().count() == 1 && input.chars().all(char::is_numeric) {
            // A merge may straddle two digits without encoding either in full.
            numbers.insert(Cow::Owned(input.repeat(2)));
        }
    }

    Ok(numbers)
}

// No merge overlaps an ordinary piece that none of them makes. It can even
// agree on its own and differ inside a word, a number or a run of signs,
// so try every ASCII neighbour that the vocabulary can spell, and itself.

fn check_words(
    words: &[&str],
    edges: &[String],
    numbers: &BTreeSet<Cow<'_, str>>,
    compare: impl Fn(&str, &str) -> Result<()>,
) -> Result<()> {
    let mut digit_budget = MAX_PROBES;
    for text in words {
        compare(text, text)?;
        compare(text, &text.repeat(2))?;
        for edge in edges {
            compare(text, &format!("{edge}{text}"))?;
            compare(text, &format!("{text}{edge}"))?;
        }
        if !numbers.is_empty() && text.ends_with(char::is_numeric) {
            for number in numbers {
                if digit_budget == 0 {
                    return unsupported("too many numeric token boundaries to verify");
                }
                digit_budget -= 1;
                compare(text, &format!("{text}{number}"))?;
                compare(text, &format!("{text}{text}{number}"))?;
            }
        }
    }

    Ok(())
}

pub(super) fn uses_byte_level(pre: &tokenizers::pre_tokenizers::PreTokenizerWrapper) -> bool {
    use tokenizers::pre_tokenizers::PreTokenizerWrapper as Pre;
    match pre {
        Pre::ByteLevel(_) => true,
        Pre::Sequence(seq) => seq.as_ref().iter().any(uses_byte_level),
        _ => false,
    }
}

// Added tokens match input text, not the byte alphabet of the merge table.
fn merge_input(piece: &str, byte_level: bool) -> Result<Cow<'_, str>> {
    use tokenizers::Decoder;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    if !byte_level || piece.is_ascii() {
        return Ok(Cow::Borrowed(piece));
    }
    let decoded = ByteLevel::default()
        .decode(vec![piece.to_owned()])
        .map_err(|e| {
            crate::error::GgufError::Unsupported(format!("cannot decode a tokenizer merge: {e}"))
        })?;
    // A BPE piece can start or end inside a character. Lossy decoding
    // erases the very bytes we want to exercise. Complete just the edges
    // and keep the probe only if it round-trips through the byte alphabet.
    if decoded.contains(char::REPLACEMENT_CHARACTER) {
        // In the byte alphabet C3, E1 and F1 accept any 1, 2 or 3 trailing
        // bytes. A9 and 80 cover both sides of the UTF-8 range restrictions
        // after E0/ED and F0/F4. A complete interior never needs padding.
        for prefix in ["", "Ã", "á", "ñ"] {
            for suffix in ["", "©", "©©", "©©©", "Ģ", "ĢĢ", "ĢĢĢ"] {
                let input = ByteLevel::default()
                    .decode(vec![format!("{prefix}{piece}{suffix}")])
                    .map_err(|e| crate::error::GgufError::Unsupported(e.to_string()))?;
                if merge_spelling(&input, true)?.contains(piece) {
                    return Ok(Cow::Owned(input));
                }
            }
        }
    }
    Ok(Cow::Owned(decoded))
}

// Match overlaps in the merge alphabet. Decoding the two sides separately
// would replace a partial UTF-8 sequence with the replacement character.
pub(super) fn merge_spelling(text: &str, byte_level: bool) -> Result<String> {
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
    if !byte_level {
        return Ok(text.to_owned());
    }
    let mut input = PreTokenizedString::from(text);
    ByteLevel::new(false, false, false)
        .pre_tokenize(&mut input)
        .map_err(|e| crate::error::GgufError::Unsupported(format!("cannot escape a token: {e}")))?;
    Ok(input
        .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
        .into_iter()
        .map(|(part, _, _)| part)
        .collect())
}

// The number of pieces and added tokens are both input-controlled. Bound
// actual combinations, not just the number of distinct inputs on each side.
fn check_word_pairs(
    words: &[&str],
    unmerged: &[String],
    mut check: impl FnMut(&str, &str) -> Result<()>,
) -> Result<()> {
    if words.len().saturating_mul(unmerged.len()) > MAX_PROBES {
        return unsupported("too many unmerged word boundaries to verify");
    }
    for word in unmerged {
        check(word, word)?;
        for text in words {
            check(text, &format!("{word}{text}"))?;
            check(text, &format!("{text}{word}"))?;
            // A direct vocabulary hit can join the tail of a contraction
            // even when no merge produces the word.
            if let Some(tail) = contraction_tail(text)
                && word.get(..1).is_some_and(|c| c.eq_ignore_ascii_case(tail))
            {
                let quote = if text.len() == 1 { "'" } else { "" };
                check(text, &format!("{quote}{text}{word}"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn unmerged_word_probes_are_bounded() {
    let words: Vec<_> = (0..1000).map(|i| format!("{i:03}")).collect();
    let mut calls = 0;
    let mut check = |_: &str, _: &str| {
        calls += 1;
        assert!(calls <= 128 + 2 * 8192);
        Ok(())
    };
    let inputs: Vec<_> = words.iter().map(String::as_str).collect();
    check_word_pairs(&inputs[..64], &words[..128], &mut check).unwrap();
    assert!(check_word_pairs(&inputs, &words, &mut check).is_err());
    assert_eq!(calls, 128 + 2 * 8192);
}

// A byte-level merge can straddle two characters without the vocabulary
// containing either complete character. Keep all relevant completions:
// a higher-ranked merge may consume just one of two similar characters.
// Only expand the requested edges, against the caller's probe budget.
#[derive(Clone, Default)]
struct ByteEdges {
    starts: HashMap<String, Vec<char>>,
    ends: HashMap<String, Vec<char>>,
}

#[derive(Clone, Copy)]
enum EdgeClass {
    Letter(bool),
    Symbol,
    Number,
}

impl ByteEdges {
    fn new(alphabet: &BTreeSet<char>, class: EdgeClass, wanted: Option<&Self>) -> Result<Self> {
        // Use the pre-tokenizer's regex engine. Alphabetic also includes
        // combining marks that are not letters in the split expression.
        let regex = tokenizers::utils::SysRegex::new(match class {
            EdgeClass::Symbol => r"[^\p{L}\p{N}]+",
            EdgeClass::Letter(true) => r"[\p{L}\p{M}]+",
            EdgeClass::Letter(false) => r"\p{L}+",
            EdgeClass::Number => r"\p{N}+",
        })
        .map_err(|e| crate::error::GgufError::Unsupported(e.to_string()))?;
        static SCALARS: std::sync::LazyLock<String> =
            std::sync::LazyLock::new(|| (char::MIN..=char::MAX).collect());
        // Sample every byte that can occur in UTF-8 once or more. Let
        // ByteLevel supply its own mapping without constructing alignment
        // data for a multi-megabyte string.
        let sample: String = (0..=0xbf)
            .chain((0x80..0x800).step_by(64))
            .chain([0x800])
            .chain((0x1000..0x10000).step_by(4096))
            .chain([0x10000, 0x40000, 0x80000, 0xc0000, 0x100000])
            .filter_map(char::from_u32)
            .collect();
        let mut mapping = [None; 256];
        for (byte, ch) in sample.bytes().zip(merge_spelling(&sample, true)?.chars()) {
            mapping[byte as usize] = alphabet.contains(&ch).then_some(ch);
        }
        let mut edges = wanted.cloned().unwrap_or_default();
        let record = |table: &mut HashMap<String, Vec<char>>, key: &str, c| {
            let list = if wanted.is_some() {
                let Some(list) = table.get_mut(key) else {
                    return;
                };
                list
            } else {
                table.entry(key.to_owned()).or_default()
            };
            // Keep one excess entry so probes fail closed on exhaustion.
            if list.len() <= MAX_PROBES {
                list.push(c);
            }
        };
        // For a complete byte alphabet discard impossible leading and
        // trailing bytes before building the spelling.
        let mut leading = [false; 256];
        let mut trailing = [false; 256];
        let complete = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .iter()
            .all(|ch| alphabet.contains(ch));
        if let Some(keys) = wanted.filter(|_| complete) {
            for (byte, ch) in mapping.iter().enumerate() {
                if let Some(ch) = ch {
                    leading[byte] = keys.starts.keys().any(|k| k.starts_with(*ch));
                    trailing[byte] = keys.ends.keys().any(|k| k.ends_with(*ch));
                }
            }
        }
        let mut spelling = String::with_capacity(8);
        for (start, end) in regex.find_iter(&SCALARS) {
            for c in SCALARS[start..end].chars() {
                // Without an unknown token BPE skips absent bytes.
                spelling.clear();
                let mut raw = [0; 4];
                let bytes = c.encode_utf8(&mut raw).as_bytes();
                if complete
                    && wanted.is_some()
                    && !leading[bytes[0] as usize]
                    && !trailing[bytes[bytes.len() - 1] as usize]
                {
                    continue;
                }
                spelling.extend(bytes.iter().filter_map(|&b| mapping[b as usize]));
                if spelling.is_empty() {
                    continue;
                }
                if matches!(class, EdgeClass::Number) || spelling.chars().count() < c.len_utf8() {
                    record(&mut edges.starts, &spelling, c);
                    record(&mut edges.ends, &spelling, c);
                }
                for (i, _) in spelling.char_indices().skip(1) {
                    record(&mut edges.starts, &spelling[..i], c);
                    record(&mut edges.ends, &spelling[i..], c);
                }
            }
        }
        Ok(edges)
    }
}

#[cfg(test)]
#[test]
fn probe_symbol_index_only_retains_requested_fragments() {
    let alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    let mut wanted = ByteEdges::default();
    for text in ["×", "\u{d7ff}", "\u{100000}"] {
        let encoded = merge_spelling(text, true).unwrap();
        let first = encoded.chars().next().unwrap().to_string();
        wanted.starts.insert(first, Vec::new());
    }
    let edges = ByteEdges::new(&alphabet, EdgeClass::Symbol, Some(&wanted)).unwrap();
    assert!(edges.ends.is_empty());
    assert_eq!(edges.starts.len(), 3);
    for c in ['×', '\u{d7ff}', '\u{100000}'] {
        assert!(edges.starts.values().any(|v| v.contains(&c)));
    }
}

const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

// A token can end just after the apostrophe or inside a two-letter suffix.
fn contraction_tail(text: &str) -> Option<&'static str> {
    let (prefix, first) = text.split_at_checked(text.len().checked_sub(1)?)?;
    if !prefix.is_empty() && !prefix.ends_with('\'') {
        return None;
    }
    CONTRACTIONS
        .iter()
        .find(|c| c.len() == 2 && first.eq_ignore_ascii_case(&c[..1]))
        .map(|c| &c[1..])
}

fn check_rule_boundaries<'a>(
    rules: impl Iterator<Item = (&'a str, &'a str)>,
    changed: &[(String, String)],
    mut check: impl FnMut(&str, &str) -> Result<()>,
) -> Result<()> {
    let mut probes = MAX_PROBES;
    let mut comparisons = MAX_COMPARISONS;
    let mut piece = String::new();
    for (left, right) in rules {
        if changed.len() > comparisons {
            return unsupported("too many added tokens and merges to compare");
        }
        comparisons -= changed.len();
        piece.clear();
        piece.push_str(left);
        piece.push_str(right);
        for (text, spelling) in changed {
            let mut probe = |candidate: &str| {
                if probes == 0 {
                    return unsupported("too many added token merge boundaries to verify");
                }
                probes -= 1;
                check(text, candidate)
            };
            // Extracting the apostrophe can join the final letter of
            // a contraction to a following word (e.g. 're + ad).
            if spelling.ends_with('\'') {
                for contraction in CONTRACTIONS {
                    if contraction.len() > 1
                        && piece.len() > contraction.len()
                        && piece
                            .get(..contraction.len())
                            .is_some_and(|start| start.eq_ignore_ascii_case(contraction))
                    {
                        probe(&format!("{spelling}{piece}"))?;
                    }
                    let (prefix, last) = contraction.split_at(contraction.len() - 1);
                    if piece.get(..1).is_some_and(|c| c.eq_ignore_ascii_case(last)) {
                        probe(&format!("{spelling}{prefix}{piece}"))?;
                        if !prefix.is_empty() {
                            probe(&format!("{spelling}{}{piece}", prefix.to_uppercase()))?;
                        }
                    }
                }
            }
            // Extracting the first letter of 're, 've or 'll also
            // detaches the last letter from the apostrophe.
            if let Some(last) = contraction_tail(spelling)
                && piece.get(..1).is_some_and(|s| s.eq_ignore_ascii_case(last))
            {
                let quote = if spelling.len() == 1 { "'" } else { "" };
                probe(&format!("{quote}{spelling}{piece}"))?;
            }
            if piece.contains(spelling) {
                probe(&piece)?;
            }
            if spelling.len() > right.len() && spelling.starts_with(right) {
                probe(&format!("{left}{spelling}"))?;
            }
            if spelling.len() > left.len() && spelling.ends_with(left) {
                probe(&format!("{spelling}{right}"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn shared_merge_operands_cannot_trigger_quadratic_encoding() {
    let changed: Vec<_> = (0..1000)
        .map(|i| (format!("a{i}"), format!("a{i}")))
        .collect();
    let rules = changed.iter().map(|(_, s)| (s.as_str(), "a"));
    let mut calls = 0;
    let result = check_rule_boundaries(rules, &changed, |_, _| {
        calls += 1;
        assert!(calls <= 8192);
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(calls, 8192);
}

// A shared delimiter can make every suffix match every prefix. Refuse an
// inconclusive check rather than accepting an untested pair or probing them all.
fn check_overlaps(
    altered: &BTreeSet<&str>,
    markers: &BTreeSet<&str>,
    mut check: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    let mut remaining = MAX_PROBES;
    for (first, second) in [(altered, markers), (markers, altered)] {
        for text in first {
            for (at, _) in text.char_indices().skip(1) {
                let (start, shared) = text.split_at(at);
                let others = second.range::<&str, _>(shared..);
                for other in others.take_while(|other| other.starts_with(shared)) {
                    if remaining == 0 {
                        return unsupported("too many overlapping added tokens to verify");
                    }
                    remaining -= 1;
                    check(&format!("{start}{other}"))?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn a_shared_delimiter_cannot_trigger_quadratic_encoding() {
    let names: Vec<_> = (0..1000).map(|i| format!("|{i}|")).collect();
    let tokens = names.iter().map(String::as_str).collect();
    let mut calls = 0;
    let result = check_overlaps(&tokens, &tokens, |_| {
        calls += 1;
        assert!(calls <= 8192);
        Ok(())
    });
    assert!(matches!(
        result,
        Err(crate::error::GgufError::Unsupported(_))
    ));
}
