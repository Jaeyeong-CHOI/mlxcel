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
use crate::test_support::{Builder, Meta, Rng, Tensor, f32_bytes, tiny_model, write_file};

fn open(bytes: &[u8]) -> Result<GgufFile> {
    let (_dir, path) = write_file(bytes);
    GgufFile::open(&path)
}

fn refusal(b: &Builder) -> String {
    open(&b.bytes())
        .expect_err("the file must be refused")
        .to_string()
}

fn one_tensor() -> Builder {
    Builder::new().tensor("t", &[4], GgmlType::F32, f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
}

#[test]
fn reads_every_metadata_type() {
    let gguf = open(
        &Builder::new()
            .set("u8", Meta::Raw(0, vec![200]))
            .set("i8", Meta::Raw(1, vec![0xff]))
            .set("u16", Meta::Raw(2, 60000u16.to_le_bytes().to_vec()))
            .set("i16", Meta::Raw(3, (-2i16).to_le_bytes().to_vec()))
            .set("u32", Meta::U32(u32::MAX))
            .set("i32", Meta::I32(-3))
            .set("f32", Meta::F32(1e-5))
            .set("bool", Meta::Bool(true))
            .set("str", Meta::Str("héllo".into()))
            .set("u64", Meta::Raw(10, u64::MAX.to_le_bytes().to_vec()))
            .set("i64", Meta::Raw(11, (-4i64).to_le_bytes().to_vec()))
            .set("f64", Meta::Raw(12, 0.1f64.to_le_bytes().to_vec()))
            .set("strs", Meta::strs(&["a", "", "b"]))
            .set("i32s", Meta::I32s(vec![1, 2]))
            .set("f32s", Meta::F32s(vec![-0.5]))
            .bytes(),
    )
    .unwrap();
    assert_eq!(gguf.uint("u8").unwrap(), Some(200));
    assert_eq!(gguf.metadata["i8"], Value::Int(-1));
    assert_eq!(gguf.uint("u16").unwrap(), Some(60000));
    assert_eq!(gguf.metadata["i16"], Value::Int(-2));
    assert_eq!(gguf.uint("u32").unwrap(), Some(u64::from(u32::MAX)));
    assert_eq!(gguf.metadata["i32"], Value::Int(-3));
    assert_eq!(gguf.bool("bool").unwrap(), Some(true));
    assert_eq!(gguf.str("str").unwrap(), Some("héllo"));
    assert_eq!(gguf.uint("u64").unwrap(), Some(u64::MAX));
    assert_eq!(gguf.metadata["i64"], Value::Int(-4));
    assert_eq!(gguf.float("f64").unwrap(), Some(0.1));
    assert_eq!(gguf.strings("strs").unwrap().unwrap(), ["a", "", "b"]);
    assert_eq!(gguf.uints("i32s").unwrap(), Some(vec![1, 2]));
    assert_eq!(gguf.f32s("f32s").unwrap(), Some(vec![-0.5]));
    assert_eq!(gguf.uint("absent").unwrap(), None);
}

/// `1e-5f32` is `9.99999974...e-6`. Hugging Face configs spell it `1e-05`.
#[test]
fn widens_f32_through_its_decimal_form() {
    let b = Builder::new()
        .set("eps", Meta::F32(1e-5))
        // Some writers store a round number as an integer.
        .set("theta", Meta::U32(10000))
        .set("top_k", Meta::I32(-1));
    let gguf = open(&b.bytes()).unwrap();
    assert_eq!(gguf.float("eps").unwrap(), Some(1e-5));
    assert_eq!(gguf.float("theta").unwrap(), Some(10000.0));
    assert_eq!(gguf.float("top_k").unwrap(), Some(-1.0));
}

#[test]
fn a_value_of_the_wrong_type_is_an_error() {
    let gguf = open(
        &Builder::new()
            .set("s", Meta::Str("x".into()))
            .set("n", Meta::I32(-1))
            .set("nan", Meta::F32(f32::NAN))
            .set("a", Meta::I32s(vec![-1]))
            .set("strs", Meta::strs(&["x"]))
            .bytes(),
    )
    .unwrap();
    let refusals = [
        gguf.uint("s").unwrap_err(),
        gguf.uint("n").unwrap_err(),
        gguf.float("nan").unwrap_err(),
        gguf.uints("a").unwrap_err(),
        gguf.f32s("a").unwrap_err(),
        gguf.str("n").unwrap_err(),
        gguf.strings("a").unwrap_err(),
        gguf.bool("strs").unwrap_err(),
    ];
    let expected = [
        "'s' holds a string where a non-negative integer is expected",
        "'n' holds -1 where a non-negative integer is expected",
        "'nan' holds NaN where a finite number is expected",
        "'a' holds an array of numbers where an array of non-negative integers is expected",
        "'a' holds an array of numbers where an array of f32 is expected",
        "'n' holds -1 where a string is expected",
        "'a' holds an array of numbers where an array of strings is expected",
        "'strs' holds an array of strings where a bool is expected",
    ];
    for (refusal, expected) in refusals.iter().zip(expected) {
        assert_eq!(
            refusal.to_string(),
            format!("malformed GGUF: metadata key {expected}")
        );
    }
}

#[test]
fn reads_tensor_data_at_any_alignment() {
    for (version, alignment) in [(2, 32), (3, 32), (3, 64), (3, 8)] {
        let b = one_tensor()
            .tensor("u", &[2, 2], GgmlType::F16, vec![1, 2, 3, 4, 5, 6, 7, 8])
            .set("general.alignment", Meta::U32(alignment));
        let b = Builder {
            version,
            alignment: u64::from(alignment),
            ..b
        };
        let gguf = open(&b.bytes()).unwrap();
        let read = |name| gguf.read(gguf.tensor(name).unwrap()).unwrap();
        assert_eq!(read("t"), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        assert_eq!(read("u"), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(gguf.tensor("u").unwrap().dims, [2, 2]);
    }
}

#[test]
fn refuses_other_files_and_versions() {
    assert!(open(b"").is_err());
    let zip = open(b"PK\x03\x04 and more bytes than the header needs");
    assert!(zip.unwrap_err().to_string().contains("magic number"));
    for (version, reason) in [
        (1, "version 1"),
        (4, "version 4"),
        (3u32.swap_bytes(), "big-endian"),
    ] {
        let message = refusal(&Builder {
            version,
            ..one_tensor()
        });
        assert!(message.contains(reason), "{message}");
    }
    let dir = tempfile::tempdir().unwrap();
    assert!(GgufFile::open(dir.path()).is_err(), "a directory");
    assert!(GgufFile::open(&dir.path().join("absent")).is_err());
}

#[test]
fn refuses_inconsistent_headers() {
    let duplicate_key = Builder {
        meta: vec![("k".into(), Meta::U32(1)), ("k".into(), Meta::U32(1))],
        ..Builder::new()
    };
    assert!(refusal(&duplicate_key).contains("appears twice"));

    let mut duplicate_tensor = one_tensor();
    duplicate_tensor
        .tensors
        .push(duplicate_tensor.tensors[0].clone());
    assert!(refusal(&duplicate_tensor).contains("appears twice"));

    let kind = GgmlType::F32;
    for dims in [vec![], vec![1; 5], vec![0], vec![4, 0], vec![1 << 40; 4]] {
        let b = Builder::new().tensor("t", &dims, kind, vec![0; 16]);
        assert!(refusal(&b).starts_with("malformed"), "{dims:?}");
    }
    let b = Builder::new().tensor("t", &[1, 2, 1, 2], kind, vec![0; 16]);
    assert_eq!(open(&b.bytes()).unwrap().tensors()[0].bytes(), 16);
    // Q4_0 stores rows of whole 32-weight blocks.
    let b = Builder::new().tensor("t", &[33], GgmlType::Q4_0, vec![0; 36]);
    assert!(refusal(&b).contains("impossible shape"));

    for alignment in [0, 3] {
        let b = one_tensor().set("general.alignment", Meta::U32(alignment));
        assert!(refusal(&b).contains("general.alignment"));
    }
    for (id, bytes) in [
        (99, vec![0; 8]),
        // Arrays of an unknown type and of arrays.
        (9, [&99u32.to_le_bytes()[..], &[0; 8]].concat()),
        (9, [&9u32.to_le_bytes()[..], &[0; 8]].concat()),
        // A string that is not UTF-8.
        (8, [&1u64.to_le_bytes()[..], &[0xff]].concat()),
    ] {
        let message = refusal(&Builder::new().set("k", Meta::Raw(id, bytes)));
        assert!(message.starts_with("malformed"), "{message}");
    }
}

/// Counts and lengths far beyond the file must fail before anything is
/// allocated for them; a test host would not survive the allocation.
#[test]
fn refuses_counts_the_file_cannot_hold() {
    let huge = u64::MAX / 2;
    let bytes = one_tensor().bytes();
    for at in [8, 16] {
        let mut bytes = bytes.clone();
        bytes[at..at + 8].copy_from_slice(&huge.to_le_bytes());
        assert!(open(&bytes).unwrap_err().to_string().contains("count"));
    }
    for (id, value) in [
        (8, huge.to_le_bytes().to_vec()),
        (9, [&4u32.to_le_bytes()[..], &huge.to_le_bytes()].concat()),
        (9, [&8u32.to_le_bytes()[..], &huge.to_le_bytes()].concat()),
        // 2^61 eight-byte elements: the byte count wraps to zero.
        (
            9,
            [&12u32.to_le_bytes()[..], &(1u64 << 61).to_le_bytes()].concat(),
        ),
        // Two eight-byte elements, but the bytes of one.
        (
            9,
            [&12u32.to_le_bytes()[..], &2u64.to_le_bytes(), &[0; 8]].concat(),
        ),
    ] {
        let message = refusal(&Builder::new().set("k", Meta::Raw(id, value)));
        assert!(message.contains("more than the rest"), "{message}");
    }
}

/// The bounds on the two counts follow from the shortest possible entries. They
/// must not refuse a file made of little else, and stop one entry above it.
#[test]
fn count_bounds_are_tight() {
    let names = || (0..=255u8).map(|i| format!("{i:02x}"));
    let mut tensors = Builder::new().set("general.alignment", Meta::U32(4));
    tensors.alignment = 4;
    tensors.tensors = names()
        .map(|name| Tensor {
            name,
            dims: vec![1],
            kind: GgmlType::F32,
            data: vec![0; 4],
        })
        .collect();
    assert_eq!(open(&tensors.bytes()).unwrap().tensors().len(), 256);
    let metadata = names().fold(Builder::new(), |b, key| b.set(&key, Meta::Bool(true)));
    assert_eq!(open(&metadata.bytes()).unwrap().keys().count(), 256);

    for (at, shortest) in [(8, 32), (16, 13)] {
        let mut bytes = tiny_model("llama").bytes();
        let n = (bytes.len() - at - 8) / shortest + 1;
        bytes[at..at + 8].copy_from_slice(&(n as u64).to_le_bytes());
        let message = open(&bytes).unwrap_err().to_string();
        assert!(
            message.contains(&format!("count is {n}, more")),
            "{message}"
        );
    }
}

#[test]
fn refuses_tensor_data_outside_the_file() {
    let whole = one_tensor().bytes();
    let short = open(&whole[..whole.len() - 1]).unwrap_err().to_string();
    assert!(short.contains("incomplete"), "{short}");

    // After a type of unknown size any offset is possible.
    let unknown = Builder::new()
        .tensor("x", &[7], GgmlType(22), vec![])
        .tensor("t", &[4], GgmlType::F32, vec![0; 16]);
    let offset_at = unknown.header().len() - 8;
    for offset in [32u64, 1 << 40, u64::MAX - 31, u64::MAX] {
        let mut bytes = unknown.bytes();
        bytes[offset_at..offset_at + 8].copy_from_slice(&offset.to_le_bytes());
        let message = open(&bytes).unwrap_err().to_string();
        assert!(message.contains("outside the file"), "{offset}: {message}");
    }
}

/// Tensors that share their data would let a small file expand without limit.
#[test]
fn refuses_tensors_that_do_not_follow_each_other() {
    let b = one_tensor().tensor("next", &[4], GgmlType::F32, vec![0; 16]);
    assert_eq!(open(&b.bytes()).unwrap().tensors().len(), 2);
    let offset_at = b.header().len() - 8;
    let expected = u64::from_le_bytes(b.header()[offset_at..].try_into().unwrap());
    for offset in [0, 1, expected - 32, expected + 1, expected + 32, u64::MAX] {
        let mut bytes = b.bytes();
        bytes[offset_at..offset_at + 8].copy_from_slice(&offset.to_le_bytes());
        let message = open(&bytes).unwrap_err().to_string();
        assert!(
            message.contains(&format!(
                "'next' is at offset {offset} instead of {expected}"
            )),
            "{message}"
        );
    }
}

/// An unknown tensor type does not hide the rest of the file, but its data
/// cannot be read.
#[test]
fn keeps_tensors_of_unknown_types_in_the_table() {
    let gguf = open(&one_tensor().tensor("x", &[7], GgmlType(22), vec![]).bytes()).unwrap();
    let x = gguf.tensor("x").unwrap();
    assert_eq!(x.kind.to_string(), "IQ2_S");
    assert!(gguf.read(x).unwrap_err().to_string().contains("IQ2_S"));
}

/// Every prefix of a real file is seen to be malformed from the file's length
/// alone, never by running into its end.
#[test]
fn every_truncation_is_an_error() {
    let model = tiny_model("llama");
    let (_dir, path) = write_file(&model.bytes());
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    for len in (0..=model.header().len()).rev() {
        file.set_len(len as u64).unwrap();
        let error = GgufFile::open(&path).unwrap_err();
        assert!(
            matches!(error, GgufError::Malformed(_)),
            "{len} bytes: {error}"
        );
    }
}

/// Corrupt bytes may give an error or another valid file, but never a panic, a
/// hang or a read outside the file.
#[test]
fn corrupt_headers_never_panic() {
    let model = tiny_model("qwen3");
    let (bytes, header) = (model.bytes(), model.header().len());
    let mut rng = Rng(7);
    let mut opened = 0;
    for round in 0..4000 {
        let mut bytes = bytes.clone();
        for _ in 0..=round % 4 {
            let at = rng.next() as usize % header;
            bytes[at] = match rng.next() % 3 {
                0 => 0xff,
                1 => 0,
                _ => rng.next() as u8,
            };
        }
        if let Ok(gguf) = open(&bytes) {
            opened += 1;
            for t in gguf.tensors() {
                let _ = gguf.read(t);
            }
        }
    }
    assert!(opened > 0, "the test reaches past the parser");
}
