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

//! The GGUF container: header, metadata and tensor table.
//!
//! GGUF files come from the internet, so every count, length and offset in the
//! header is checked against the bytes that are really there before anything is
//! allocated or read from it. Tensor data is read on demand, one tensor at a
//! time.
//!
//! Layout (little-endian, versions 2 and 3):
//!
//! ```text
//! "GGUF" | u32 version | u64 tensor count | u64 metadata count
//! metadata:  string key | u32 type | value
//! tensors:   string name | u32 n_dims | u64 dims[n_dims] | u32 type | u64 offset
//! padding to `general.alignment` (default 32), then the tensor data
//! ```

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::blocks::GgmlType;
use crate::error::{GgufError, Result, malformed, unsupported};

/// Upper bound on the header, metadata and tensor table together. The largest
/// vocabularies in use (256k tokens with 500k merges) stay under 20 MiB; the
/// bound keeps a hostile file from turning its whole length into allocations.
const MAX_HEADER_BYTES: u64 = 128 << 20;
/// ggml tensors have at most four dimensions.
const MAX_DIMS: u32 = 4;
const DEFAULT_ALIGNMENT: u64 = 32;

/// Element type of a numeric metadata array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scalar {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    U64,
    I64,
    F64,
}

const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

impl Scalar {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Decode one little-endian element. `bytes` holds exactly [`Self::size`].
    fn decode(self, bytes: &[u8]) -> Value {
        let mut wide = [0u8; 8];
        wide[..bytes.len()].copy_from_slice(bytes);
        let bits = u64::from_le_bytes(wide);
        match self {
            Self::U8 | Self::U16 | Self::U32 | Self::U64 => Value::Uint(bits),
            Self::I8 => Value::Int(i64::from(bits as u8 as i8)),
            Self::I16 => Value::Int(i64::from(bits as u16 as i16)),
            Self::I32 => Value::Int(i64::from(bits as u32 as i32)),
            Self::I64 => Value::Int(bits as i64),
            Self::F32 => Value::F32(f32::from_bits(bits as u32)),
            Self::F64 => Value::F64(f64::from_bits(bits)),
            Self::Bool => Value::Bool(bits != 0),
        }
    }
}

/// One metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Strings(Vec<String>),
    /// A numeric array, kept as the file's bytes so that a large one costs no
    /// more memory than it takes on disk.
    Packed {
        kind: Scalar,
        bytes: Vec<u8>,
    },
}

impl Value {
    fn describe(&self) -> String {
        match self {
            Self::Uint(v) => v.to_string(),
            Self::Int(v) => v.to_string(),
            Self::F32(v) => v.to_string(),
            Self::F64(v) => v.to_string(),
            Self::Bool(v) => v.to_string(),
            Self::Str(_) => "a string".into(),
            Self::Strings(_) => "an array of strings".into(),
            Self::Packed { .. } => "an array of numbers".into(),
        }
    }

    fn as_uint(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
}

/// One entry of the tensor table.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: the input width comes first, so a linear layer's weight is
    /// `[in, out]`.
    pub dims: Vec<u64>,
    pub kind: GgmlType,
    /// Absolute offset in the file.
    offset: u64,
    /// `None` when the crate does not know the type's block size.
    nbytes: Option<u64>,
}

impl TensorInfo {
    /// Size of the tensor's data, or 0 when its type is unknown.
    pub fn bytes(&self) -> u64 {
        self.nbytes.unwrap_or(0)
    }
}

/// An open GGUF file.
#[derive(Debug)]
pub struct GgufFile {
    file: File,
    metadata: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
}

/// Reads the header while counting every byte against `limit`.
struct HeaderReader<R> {
    inner: R,
    pos: u64,
    limit: u64,
}

impl<R: Read> HeaderReader<R> {
    fn remaining(&self) -> u64 {
        self.limit - self.pos
    }

    fn fill(&mut self, buf: &mut [u8], what: &str) -> Result<()> {
        let n = buf.len() as u64;
        if n > self.remaining() {
            return malformed(format!(
                "{what} needs {n} bytes at offset {}, past the end of the header",
                self.pos
            ));
        }
        self.inner
            .read_exact(buf)
            .map_err(|e| GgufError::io(format!("reading {what}"), e))?;
        self.pos += n;
        Ok(())
    }

    fn array<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.fill(&mut buf, what)?;
        Ok(buf)
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        self.array(what).map(u32::from_le_bytes)
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        self.array(what).map(u64::from_le_bytes)
    }

    /// A count of items that take at least `min_size` bytes each. Refused when
    /// the rest of the header could not hold that many, so callers may allocate
    /// for the count they get back.
    fn count(&mut self, min_size: u64, what: &str) -> Result<usize> {
        let n = self.u64(what)?;
        match usize::try_from(n) {
            Ok(count) if n <= self.remaining() / min_size => Ok(count),
            _ => malformed(format!(
                "{what} is {n}, more than the rest of the header can hold"
            )),
        }
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let n = self.count(1, what)?;
        let mut buf = vec![0u8; n];
        self.fill(&mut buf, what)?;
        String::from_utf8(buf).or_else(|_| malformed(format!("{what} is not valid UTF-8")))
    }

    fn value(&mut self, key: &str) -> Result<Value> {
        let what = format!("the value of '{key}'");
        match self.u32(&what)? {
            TYPE_STRING => self.string(&what).map(Value::Str),
            TYPE_ARRAY => {
                let element = self.u32(&what)?;
                if element == TYPE_STRING {
                    // Every string carries an eight-byte length.
                    let n = self.count(8, &what)?;
                    let mut out = Vec::with_capacity(n);
                    for _ in 0..n {
                        out.push(self.string(&what)?);
                    }
                    return Ok(Value::Strings(out));
                }
                let Some(kind) = Scalar::from_id(element) else {
                    return malformed(format!("{what} is an array of unknown type {element}"));
                };
                let n = self.count(kind.size() as u64, &what)?;
                let mut bytes = vec![0u8; n * kind.size()];
                self.fill(&mut bytes, &what)?;
                Ok(Value::Packed { kind, bytes })
            }
            id => {
                let Some(kind) = Scalar::from_id(id) else {
                    return malformed(format!("{what} has unknown type {id}"));
                };
                let mut buf = [0u8; 8];
                let bytes = &mut buf[..kind.size()];
                self.fill(bytes, &what)?;
                Ok(kind.decode(bytes))
            }
        }
    }

    /// One tensor-table entry, with the offset still relative to the data
    /// section.
    fn tensor(&mut self) -> Result<TensorInfo> {
        let name = self.string("a tensor name")?;
        let n_dims = self.u32("a tensor's dimension count")?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return malformed(format!("tensor '{name}' has {n_dims} dimensions"));
        }
        let dims = (0..n_dims)
            .map(|_| self.u64("a tensor dimension"))
            .collect::<Result<Vec<_>>>()?;
        let kind = GgmlType(self.u32("a tensor type")?);
        let offset = self.u64("a tensor offset")?;
        let nbytes = match kind.block() {
            None => None,
            Some((items, bytes)) => match tensor_bytes(&dims, items, bytes) {
                Some(n) => Some(n),
                None => {
                    return malformed(format!(
                        "tensor '{name}' has an impossible shape {dims:?} for type {kind}"
                    ));
                }
            },
        };
        Ok(TensorInfo {
            name,
            dims,
            kind,
            offset,
            nbytes,
        })
    }
}

/// Size of a tensor in bytes, or `None` when a dimension is zero, a row is not
/// a whole number of blocks, or the size does not fit.
fn tensor_bytes(dims: &[u64], items: u64, bytes: u64) -> Option<u64> {
    let (&width, rest) = dims.split_first()?;
    if width % items != 0 {
        return None;
    }
    let row = (width / items).checked_mul(bytes)?;
    let total = rest.iter().try_fold(row, |acc, &d| acc.checked_mul(d))?;
    (total > 0).then_some(total)
}

impl GgufFile {
    /// Open `path` and read its header, metadata and tensor table.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, is not a GGUF of version 2 or 3, or its
    /// header is inconsistent with its length.
    pub fn open(path: &Path) -> Result<Self> {
        let context = || format!("cannot read {}", path.display());
        // Asked before opening, because opening a named pipe waits for a writer.
        let info = std::fs::metadata(path).map_err(|e| GgufError::io(context(), e))?;
        if !info.is_file() {
            return unsupported(format!(
                "{} is not a file; pass the GGUF file itself",
                path.display()
            ));
        }
        let file = File::open(path).map_err(|e| GgufError::io(context(), e))?;
        let file_len = info.len();
        let mut r = HeaderReader {
            inner: BufReader::new(&file),
            pos: 0,
            limit: file_len.min(MAX_HEADER_BYTES),
        };

        if r.array("the magic number")? != *b"GGUF" {
            return malformed("the file does not start with the GGUF magic number");
        }
        let version = r.u32("the version")?;
        if version & 0xffff == 0 {
            return unsupported("big-endian GGUF files are not supported");
        }
        if !matches!(version, 2 | 3) {
            return unsupported(format!(
                "GGUF version {version} is not supported (versions 2 and 3 are)"
            ));
        }
        // The shortest entries: an empty name, one dimension, a type and an
        // offset for a tensor; an empty key, a type and one byte for metadata.
        let n_tensors = r.count(8 + 4 + 8 + 4 + 8, "the tensor count")?;
        let n_metadata = r.count(8 + 4 + 1, "the metadata count")?;

        let mut metadata = HashMap::with_capacity(n_metadata);
        for _ in 0..n_metadata {
            let key = r.string("a metadata key")?;
            let value = r.value(&key)?;
            if metadata.insert(key.clone(), value).is_some() {
                return malformed(format!("metadata key '{key}' appears twice"));
            }
        }

        let mut names = HashSet::with_capacity(n_tensors);
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let tensor = r.tensor()?;
            if !names.insert(tensor.name.clone()) {
                return malformed(format!("tensor '{}' appears twice", tensor.name));
            }
            tensors.push(tensor);
        }
        let table_end = r.pos;

        let mut gguf = Self {
            file,
            metadata,
            tensors,
        };
        let alignment = gguf.uint("general.alignment")?.unwrap_or(DEFAULT_ALIGNMENT);
        if !alignment.is_power_of_two() {
            return malformed(format!("general.alignment is {alignment}"));
        }
        let data_start = table_end.checked_next_multiple_of(alignment);
        // The tensors follow each other in the order of the table, and
        // llama.cpp insists on it too. Without this check a small file could
        // list the same bytes as thousands of tensors and fill the disk.
        let mut expected = Some(0);
        for t in &mut gguf.tensors {
            if let Some(expected) = expected
                && t.offset != expected
            {
                return malformed(format!(
                    "the data of tensor '{}' is at offset {} instead of {expected}",
                    t.name, t.offset
                ));
            }
            // Where the next one starts is unknown after a type of unknown size.
            expected = t
                .nbytes
                .and_then(|n| t.offset.checked_add(n)?.checked_next_multiple_of(alignment));
            let start = data_start.and_then(|start| start.checked_add(t.offset));
            let end = start.and_then(|start| start.checked_add(t.nbytes.unwrap_or(0)));
            match (start, end) {
                (Some(start), Some(end)) if end <= file_len => t.offset = start,
                _ => {
                    return malformed(format!(
                        "the data of tensor '{}' lies outside the file; the download may be \
                         incomplete",
                        t.name
                    ));
                }
            }
        }
        Ok(gguf)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Read a tensor's raw blocks.
    ///
    /// # Errors
    ///
    /// When the type is unknown to this crate or the read fails.
    pub fn read(&self, tensor: &TensorInfo) -> Result<Vec<u8>> {
        // `open` checked the size against the file, so it is safe to allocate.
        let Some(Ok(n)) = tensor.nbytes.map(usize::try_from) else {
            return unsupported(format!(
                "tensor '{}' has unsupported type {}",
                tensor.name, tensor.kind
            ));
        };
        let mut data = vec![0u8; n];
        let mut file = &self.file;
        file.seek(SeekFrom::Start(tensor.offset))
            .and_then(|_| file.read_exact(&mut data))
            .map_err(|e| GgufError::io(format!("reading tensor '{}'", tensor.name), e))?;
        Ok(data)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.metadata.keys().map(String::as_str)
    }

    /// Look `key` up and convert it, treating a value of the wrong type as a
    /// malformed file rather than as an absent key.
    fn typed<'a, T>(
        &'a self,
        key: &str,
        expected: &str,
        convert: impl FnOnce(&'a Value) -> Option<T>,
    ) -> Result<Option<T>> {
        let Some(value) = self.metadata.get(key) else {
            return Ok(None);
        };
        match convert(value) {
            Some(v) => Ok(Some(v)),
            None => malformed(format!(
                "metadata key '{key}' holds {} where {expected} is expected",
                value.describe()
            )),
        }
    }

    pub fn uint(&self, key: &str) -> Result<Option<u64>> {
        self.typed(key, "a non-negative integer", Value::as_uint)
    }

    /// A finite float. An `f32` is widened through its shortest decimal form,
    /// so a stored `1e-5f32` reads as `1e-5` and not `9.999999747378752e-6`.
    pub fn float(&self, key: &str) -> Result<Option<f64>> {
        self.typed(key, "a finite number", |v| {
            match v {
                Value::F32(v) => v.to_string().parse().ok(),
                Value::F64(v) => Some(*v),
                Value::Uint(v) => Some(*v as f64),
                Value::Int(v) => Some(*v as f64),
                _ => None,
            }
            .filter(|v: &f64| v.is_finite())
        })
    }

    pub fn bool(&self, key: &str) -> Result<Option<bool>> {
        self.typed(key, "a bool", |v| match v {
            Value::Bool(v) => Some(*v),
            _ => None,
        })
    }

    pub fn str(&self, key: &str) -> Result<Option<&str>> {
        self.typed(key, "a string", |v| match v {
            Value::Str(v) => Some(v.as_str()),
            _ => None,
        })
    }

    pub fn strings(&self, key: &str) -> Result<Option<&[String]>> {
        self.typed(key, "an array of strings", |v| match v {
            Value::Strings(v) => Some(v.as_slice()),
            _ => None,
        })
    }

    pub fn uints(&self, key: &str) -> Result<Option<Vec<u64>>> {
        self.typed(key, "an array of non-negative integers", |v| {
            let Value::Packed { kind, bytes } = v else {
                return None;
            };
            bytes
                .chunks_exact(kind.size())
                .map(|b| kind.decode(b).as_uint())
                .collect()
        })
    }

    pub fn f32s(&self, key: &str) -> Result<Option<Vec<f32>>> {
        self.typed(key, "an array of f32", |v| match v {
            Value::Packed {
                kind: Scalar::F32,
                bytes,
            } => Some(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ),
            _ => None,
        })
    }
}

#[cfg(test)]
#[path = "reader_tests.rs"]
mod tests;
