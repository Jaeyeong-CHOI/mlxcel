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

//! Score-derived BPE ranks. A permutation of equal scores is harmless only
//! if its active rules commute, or form an equivalent isolated run.

use super::{MAX_COMPARISONS, MAX_PROBES, external_rules};
use crate::error::{Result, unsupported};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

type Rule = (String, String);

pub(super) fn check_score_order(
    model: &Value,
    external: &tokenizers::models::bpe::BPE,
    pairs: &[(String, String)],
    scores: &HashMap<&str, f32>,
) -> Result<()> {
    let mismatch = || {
        crate::error::GgufError::Unsupported(
            "the external BPE merges disagree with GGUF scores or rank".into(),
        )
    };
    let mut remaining: HashMap<_, _> = pairs
        .iter()
        .enumerate()
        .map(|(i, (a, b))| ((a.as_str(), b.as_str()), i))
        .collect();
    let mut ranks = vec![0; pairs.len()];

    for (i, rule) in external_rules(&model["merges"]).enumerate() {
        let (left, right) = rule?;
        let j = remaining.remove(&(left, right)).ok_or_else(mismatch)?;
        ranks[j] = i;
        if i != j {
            let (a, b) = &pairs[i];
            if scores.get(format!("{left}{right}").as_str())
                != scores.get(format!("{a}{b}").as_str())
            {
                return Err(mismatch());
            }
        }
    }
    if !remaining.is_empty() {
        return Err(mismatch());
    }
    if ranks.iter().copied().eq(0..pairs.len()) {
        return Ok(());
    }
    let mut budget = MAX_COMPARISONS;
    if independent_components(pairs, &mut ranks, &mut budget)? {
        return Ok(());
    }
    let (active, mut order) = active_order(model, pairs, &ranks, &mut budget)?;
    // Removing unreachable splits can separate the remaining inversions
    // into independent components, even within a single rank block.
    if order.iter().copied().eq(0..order.len())
        || (active.len() < pairs.len() && independent_components(&active, &mut order, &mut budget)?)
    {
        return Ok(());
    }
    let run = context_rules(&active, &order);
    if !run.is_empty() {
        check_isolated_run(model, external, pairs, &active[run.clone()])?;
    }
    check_independence(&active, &order, run, &mut budget)
}

fn charge(budget: &mut usize, count: usize) -> Result<()> {
    *budget = budget.checked_sub(count).ok_or_else(|| {
        crate::error::GgufError::Unsupported("too many score comparisons to verify".into())
    })?;
    Ok(())
}

// Rules in separate components cannot steal an operand or enable each
// other. If each component keeps its relative order, no replay is needed.
// Remove each adjacency list on first use, even for very common pieces.
fn independent_components(pairs: &[Rule], ranks: &mut [usize], budget: &mut usize) -> Result<bool> {
    let mut adjacent = HashMap::<String, Vec<usize>>::new();
    for (i, (a, b)) in pairs.iter().enumerate() {
        charge(budget, 3)?;
        for piece in [a.clone(), b.clone(), format!("{a}{b}")] {
            adjacent.entry(piece).or_default().push(i);
        }
    }
    let mut component = vec![None; pairs.len()];
    let mut external = vec![0; pairs.len()];
    for i in 0..pairs.len() {
        if component[i].is_none() {
            let mut stack = vec![i];
            while let Some(j) = stack.pop() {
                if component[j].is_some() {
                    continue;
                }
                component[j] = Some(i);
                let (a, b) = &pairs[j];
                for piece in [a, b, &format!("{a}{b}")] {
                    if let Some(next) = adjacent.remove(piece) {
                        stack.extend(next);
                    }
                }
            }
        }
        external[ranks[i]] = i;
    }
    // Give each component its original slots, in external priority order.
    // Cross-component moves cannot affect a merge. Removing them here
    // keeps unrelated runs out of replay even if another component changed.
    let mut slots = vec![Vec::new(); pairs.len()];
    for i in (0..pairs.len()).rev() {
        slots[component[i].unwrap()].push(i);
    }
    for i in external {
        ranks[i] = slots[component[i].unwrap()].pop().unwrap();
    }
    Ok(ranks.iter().copied().eq(0..pairs.len()))
}

// If a rule ever creates this piece, no earlier merge crossed its edges.
// Replaying the piece alone must therefore end with that same split.
// Use the original UTF-8 slices and the leftmost minimum rank, not lossy
// decoding or a re-tokenization with a possibly different pre-tokenizer.
fn last_merge(
    piece: &str,
    index: &HashMap<(&str, &str), usize>,
    ranks: Option<&[usize]>,
    budget: &mut usize,
) -> Result<Option<usize>> {
    let mut cuts: Vec<_> = piece
        .char_indices()
        .map(|(i, _)| i)
        .chain([piece.len()])
        .collect();
    while cuts.len() >= 3 {
        charge(budget, cuts.len() - 2)?;
        let best = cuts
            .windows(3)
            .enumerate()
            .filter_map(|(i, w)| {
                let id = *index.get(&(&piece[w[0]..w[1]], &piece[w[1]..w[2]]))?;
                Some((ranks.map_or(id, |r| r[id]), i, id))
            })
            .min();
        let Some((_, at, id)) = best else {
            return Ok(None);
        };
        if cuts.len() == 3 {
            return Ok(Some(id));
        }
        cuts.remove(at + 1);
    }
    Ok(None)
}

// A common prefix of the two orderings cannot contain one side of an
// inversion without the other. This includes unmoved intervening ranks.
fn rank_blocks(ranks: &[usize]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == ranks.len() {
            return None;
        }
        let mut end = start + 1;
        let mut pos = start;
        while pos < end {
            end = end.max(ranks[pos] + 1);
            pos += 1;
        }
        let block = start..end;
        start = end;
        Some(block)
    })
}

fn consumers(pairs: &[Rule]) -> HashMap<&str, Vec<usize>> {
    let mut uses: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, (a, b)) in pairs.iter().enumerate() {
        uses.entry(a).or_default().push(i);
        if a != b {
            uses.entry(b).or_default().push(i);
        }
    }
    uses
}

// A displaced block can enable earlier rules, including inactive alternate
// splits. Visit blocks in reverse so the first visit has the widest cutoff.
fn affected_rules(
    pairs: &[Rule],
    blocks: Vec<std::ops::Range<usize>>,
    budget: &mut usize,
) -> Result<HashSet<usize>> {
    let uses = consumers(pairs);
    let mut seen = HashSet::new();
    for block in blocks.into_iter().rev() {
        let end = block.end;
        let mut stack: Vec<_> = block.collect();
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let result = format!("{}{}", pairs[i].0, pairs[i].1);
            if let Some(next) = uses.get(result.as_str()) {
                for &j in next.iter().take_while(|&&j| j < end) {
                    charge(budget, 1)?;
                    stack.push(j);
                }
            }
        }
    }
    Ok(seen)
}

fn active_order(
    model: &Value,
    pairs: &[Rule],
    ranks: &[usize],
    budget: &mut usize,
) -> Result<(Vec<Rule>, Vec<usize>)> {
    let index: HashMap<_, _> = pairs
        .iter()
        .enumerate()
        .map(|(i, (a, b))| ((a.as_str(), b.as_str()), i))
        .collect();
    // A split can stay at the same numerical rank but move relative to
    // other splits. Replay each result once per ordering, not just the
    // displaced splits. Unknown and byte-fallback tokens can be emitted
    // directly; don't assume that those were assembled from characters.
    let mut replayed = HashSet::new();
    let mut active = HashSet::new();
    // First discard unreachable splits within the reordered blocks.
    // If this removes every inversion, no consumer can observe a change.
    // Only expand higher-priority consumers for surviving inversions.
    let blocks: Vec<_> = rank_blocks(ranks).filter(|b| b.len() > 1).collect();
    let mut to_check: HashSet<_> = blocks.iter().cloned().flatten().collect();
    for expanded in [false, true] {
        for i in to_check {
            let (a, b) = &pairs[i];
            let piece = format!("{a}{b}");
            if replayed.contains(&piece)
                || (model["byte_fallback"] == true && piece.contains("<0x"))
                || model["unk_token"]
                    .as_str()
                    .is_some_and(|unk| piece.contains(unk))
                || !piece
                    .chars()
                    .all(|c| model["vocab"].get(c.to_string()).is_some())
            {
                continue;
            }
            for order in [None, Some(ranks)] {
                if let Some(id) = last_merge(&piece, &index, order, budget)? {
                    active.insert(id);
                }
            }
            replayed.insert(piece);
        }
        if expanded {
            break;
        }
        // A dead split can be the only inversion in a component. Use
        // the surviving order for consumer expansion too, even when
        // another component still needs replay.
        let (live, mut order) = filtered_order(pairs, ranks, &active, &replayed);
        if order.iter().copied().eq(0..order.len())
            || (live.len() < pairs.len() && independent_components(&live, &mut order, budget)?)
        {
            return Ok((Vec::new(), Vec::new()));
        }
        let displaced = rank_blocks(&order).filter(|b| b.len() > 1).collect();
        // last_merge replays the original rules, not compressed indices.
        to_check = affected_rules(&live, displaced, budget)?
            .into_iter()
            .map(|i| index[&(live[i].0.as_str(), live[i].1.as_str())])
            .collect();
    }
    Ok(filtered_order(pairs, ranks, &active, &replayed))
}

fn filtered_order(
    pairs: &[Rule],
    ranks: &[usize],
    active: &HashSet<usize>,
    replayed: &HashSet<String>,
) -> (Vec<Rule>, Vec<usize>) {
    let mut live = Vec::new();
    let mut order = Vec::new();
    for (i, (a, b)) in pairs.iter().enumerate() {
        if !active.contains(&i) && replayed.contains(&format!("{a}{b}")) {
            continue;
        }
        order.push((ranks[i], live.len()));
        live.push(pairs[i].clone());
    }
    order.sort_unstable();
    let mut compressed = vec![0; live.len()];
    for (rank, (_, i)) in order.into_iter().enumerate() {
        compressed[i] = rank;
    }
    (live, compressed)
}

// A merge can enable a higher-priority merge before the competing rule
// runs. Track both exposed ends through all such continuations, including
// rules whose absolute rank didn't change.
#[derive(Default)]
struct Ends<'a> {
    // Both expansions can reach the same parent without directly sharing an end.
    reachable: HashSet<usize>,
    // Consumers reached before either path has a choice of continuations.
    forced: HashSet<usize>,
    left: HashSet<&'a str>,
    right: HashSet<&'a str>,
}

// On the same side, neighbours can compete only if one starts
// with the other (read outwards from the join). Sorting brings any
// such pair together. Opposite sides can be ready simultaneously.
fn exclusive(pairs: &[Rule], piece: &str, next: &[usize]) -> bool {
    if next.len() <= 1 {
        return true;
    }
    let on_right = pairs[next[0]].0 == piece;
    let mut neighbours = Vec::with_capacity(next.len());
    for &k in next {
        let (a, b) = &pairs[k];
        if on_right && a == piece && b != piece {
            neighbours.push(b.clone());
        } else if !on_right && b == piece && a != piece {
            neighbours.push(a.chars().rev().collect());
        } else {
            return false;
        }
    }
    neighbours.sort_unstable();
    neighbours.windows(2).all(|w| !w[1].starts_with(&w[0]))
}

fn check_independence(
    pairs: &[Rule],
    ranks: &[usize],
    run: std::ops::Range<usize>,
    budget: &mut usize,
) -> Result<()> {
    let uses = consumers(pairs);
    for block in rank_blocks(ranks) {
        let end = block.end;
        if block.len() == 1 || run.contains(&block.start) {
            continue;
        }
        let mut prior = Vec::<(usize, Ends)>::new();
        for i in block {
            let (a, b) = &pairs[i];
            let mut edges = Ends::default();
            edges.left.insert(a);
            edges.right.insert(b);
            let mut stack = vec![i];

            while let Some(j) = stack.pop() {
                if !edges.reachable.insert(j) {
                    continue;
                }
                let piece = format!("{}{}", pairs[j].0, pairs[j].1);
                if let Some(next) = uses.get(piece.as_str()) {
                    let next = &next[..next.partition_point(|&k| k < end)];
                    charge(budget, next.len())?;
                    if (j == i || edges.forced.contains(&j)) && exclusive(pairs, &piece, next) {
                        edges.forced.extend(next);
                    }
                    for &k in next {
                        let (l, r) = &pairs[k];
                        if l == &piece {
                            edges.right.insert(r);
                        }
                        if r == &piece {
                            edges.left.insert(l);
                        }
                        stack.push(k);
                    }
                }
            }
            for (j, other) in &prior {
                charge(
                    budget,
                    1 + edges.left.len() + edges.right.len() + edges.reachable.len(),
                )?;
                if ranks[*j] > ranks[i]
                    && ((!edges.reachable.is_disjoint(&other.reachable)
                        // A join of two unbranched paths must wait for both.
                        && edges.forced.is_disjoint(&other.forced))
                        || !edges.left.is_disjoint(&other.right)
                        || !edges.right.is_disjoint(&other.left))
                {
                    return unsupported(
                        "the external BPE merges disagree with GGUF scores or rank",
                    );
                }
            }
            prior.push((i, edges));
        }
    }
    Ok(())
}

fn check_isolated_run(
    model: &Value,
    external: &tokenizers::models::bpe::BPE,
    pairs: &[(String, String)],
    suffix: &[(String, String)],
) -> Result<()> {
    use tokenizers::Model;
    if external.ignore_merges {
        return unsupported("cannot compare scored runs with ignore_merges");
    }
    let mut own = model.clone();
    own["merges"] = json!(pairs);
    // BPEVisitor borrows the model tag; from_value owns its strings.
    if let Some(fields) = own.as_object_mut() {
        fields.remove("type");
    }
    let native = serde_json::from_value::<tokenizers::models::bpe::BPE>(own).map_err(|e| {
        crate::error::GgufError::Unsupported(format!("cannot rebuild scored BPE: {e}"))
    })?;
    let symbol = suffix[0].0.chars().next().unwrap();
    let width = suffix
        .iter()
        .map(|(a, b)| (a.len() + b.len()) / symbol.len_utf8())
        .max()
        .unwrap();
    let mut input = String::new();
    let mut previous = None;
    let mut stable = 0;
    // Removing a complete output token at either end preserves the rest:
    // no merge crossed that boundary. Once 'width' consecutive runs start
    // alike, every longer run must too (remove its last token, at most
    // 'width' symbols). Removing the first then reduces to a shorter run.
    for _ in 0..MAX_PROBES {
        input.push(symbol);
        let error = || crate::error::GgufError::Unsupported("cannot encode a scored run".into());
        let tokens = native.tokenize(&input).map_err(|_| error())?;
        if external.tokenize(&input).map_err(|_| error())? != tokens {
            return unsupported("the external BPE merges disagree with GGUF scores or rank");
        }
        let first = tokens.first().ok_or_else(error)?.id;
        if previous != Some(first) {
            previous = Some(first);
            stable = 0;
        }
        stable += 1;
        if stable == width {
            return Ok(());
        }
    }
    unsupported("cannot establish equivalence of repeated-symbol merges")
}

// A block that only merges repetitions of one symbol operates on
// independent runs. Earlier merges have finished before that block starts;
// they cannot restart unless they consume a piece made by the block. This
// keeps e.g. every space-prefixed word out of a pure space-run comparison.
fn context_rules(pairs: &[Rule], ranks: &[usize]) -> std::ops::Range<usize> {
    let Some(last) = ranks
        .iter()
        .enumerate()
        .rfind(|(i, r)| *i != **r)
        .map(|(i, _)| i)
    else {
        return 0..0;
    };
    let Some(symbol) = pairs[last].0.chars().next() else {
        return 0..0;
    };
    let run = |s: &str| s.chars().all(|c| c == symbol);
    // Later unrelated rules cannot consume a run or affect its ranks.
    let end = pairs
        .iter()
        .rposition(|(a, b)| run(a) || run(b))
        .map_or(0, |i| i + 1);
    let pairs = &pairs[..end];
    let start = pairs
        .iter()
        .rposition(|(a, b)| !run(a) || !run(b))
        .map_or(0, |i| i + 1);
    let consumes_run = |s: &str| s.len() > symbol.len_utf8() && run(s);
    if start <= last
        && ranks[..start].iter().all(|&rank| rank < start)
        && !pairs[..start]
            .iter()
            .any(|(a, b)| consumes_run(a) || consumes_run(b) || (run(a) && run(b)))
    {
        start..end
    } else {
        0..0
    }
}

#[test]
fn run_context_requires_an_isolated_suffix() {
    let mut pairs = vec![
        (" ".into(), "word".into()),
        (" ".into(), " ".into()),
        ("  ".into(), " ".into()),
    ];
    assert_eq!(context_rules(&pairs, &[0, 2, 1]), 1..3);
    assert!(context_rules(&pairs, &[1, 0, 2]).is_empty());
    pairs[0].0 = "  ".into();
    assert!(context_rules(&pairs, &[0, 2, 1]).is_empty());
}

#[test]
fn independent_swaps_do_not_expand_the_run_search() {
    let pairs = vec![
        (" ".into(), "a".into()),
        (" ".into(), "b".into()),
        (" ".into(), " ".into()),
        ("  ".into(), " ".into()),
        (" ".into(), "  ".into()),
    ];
    assert_eq!(context_rules(&pairs, &[1, 0, 2, 4, 3]), 2..5);
}
