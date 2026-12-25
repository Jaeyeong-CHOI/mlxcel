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

//! ggml tensor types and their translation to MLX affine quantization.
//!
//! MLX affine quantization stores one scale and one bias per group of weights,
//! `value = scale * code + bias`. The ggml types with 32 weights per scale are
//! already of that form, so [`to_affine`] moves their integer codes over
//! unchanged and nothing is quantized a second time:
//!
//! | ggml type | group | code | scale | bias |
//! |---|---|---|---|---|
//! | Q4_0 | 32 | 4 bits | `d` | `-8 d` |
//! | Q4_1 | 32 | 4 bits | `d` | `m` |
//! | Q5_0 | 32 | 5 bits | `d` | `-16 d` |
//! | Q5_1 | 32 | 5 bits | `d` | `m` |
//! | Q8_0 | 32 | 8 bits | `d` | `-128 d` |
//! | Q4_K, Q5_K | 32 | 4, 5 bits | `d * scale[i]` | `-dmin * min[i]` |
//! | IQ4_NL | 32 | 4 bits, looked up | `d` | `-128 d` |
//! | IQ4_XS | 32 | 4 bits, looked up | `d * scale[i]` | `-128 d * scale[i]` |
//!
//! Q4_K, Q5_K and IQ4_XS keep eight 6-bit scales (and mins) under shared
//! float16 factors; their products are rounded to float16, which is the only
//! loss.
//!
//! The codes of the IQ4 types stand for sixteen unevenly spaced integers
//! ([`IQ4_VALUES`]). Those need 8-bit codes here, which doubles the size of the
//! tensor but keeps every one of them.
//!
//! Q6_K has a scale per 16 weights, and MLX has no affine kernel for groups
//! that small, so it is decoded and quantized again at 8 bits per weight. The
//! new step is about a quarter of the 6-bit one, so the error it adds is small
//! next to the one already in the file. The remaining types (Q2_K, Q3_K, IQ1 to
//! IQ3, ...) also use smaller groups or codebooks and are not converted.

use half::{bf16, f16};

/// Weights per scale in the MLX checkpoint.
pub const GROUP_SIZE: u64 = 32;
const GROUP: usize = GROUP_SIZE as usize;

/// A ggml tensor type, by the id GGUF files use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GgmlType(pub u32);

/// How a tensor is stored in the MLX checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// Plain float16.
    Dense,
    /// Affine quantization with [`GROUP_SIZE`] weights per scale.
    Affine { bits: u32 },
}

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q4_1: Self = Self(3);
    pub const Q5_0: Self = Self(6);
    pub const Q5_1: Self = Self(7);
    pub const Q8_0: Self = Self(8);
    pub const Q4_K: Self = Self(12);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const IQ4_NL: Self = Self(20);
    pub const IQ4_XS: Self = Self(23);
    pub const BF16: Self = Self(30);

    /// Weights and bytes per block, for the types this crate converts.
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ4_NL => (32, 18),
            Self::IQ4_XS => (256, 136),
            _ => return None,
        })
    }

    /// The form this type takes in the MLX checkpoint, or `None` when it is not
    /// converted.
    pub fn storage(self) -> Option<Storage> {
        Some(match self {
            Self::F32 | Self::F16 | Self::BF16 => Storage::Dense,
            Self::Q4_0 | Self::Q4_1 | Self::Q4_K => Storage::Affine { bits: 4 },
            Self::Q5_0 | Self::Q5_1 | Self::Q5_K => Storage::Affine { bits: 5 },
            Self::Q8_0 | Self::Q6_K | Self::IQ4_NL | Self::IQ4_XS => Storage::Affine { bits: 8 },
            _ => return None,
        })
    }

    /// Whether the conversion quantizes the values a second time.
    pub fn is_requantized(self) -> bool {
        self == Self::Q6_K
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            16 => "IQ2_XXS",
            17 => "IQ2_XS",
            18 => "IQ3_XXS",
            19 => "IQ1_S",
            20 => "IQ4_NL",
            21 => "IQ3_S",
            22 => "IQ2_S",
            23 => "IQ4_XS",
            29 => "IQ1_M",
            30 => "BF16",
            34 => "TQ1_0",
            35 => "TQ2_0",
            39 => "MXFP4",
            40 => "NVFP4",
            43 => "F8_E4M3",
            id => return write!(f, "ggml type {id}"),
        };
        f.write_str(name)
    }
}

/// A tensor in MLX affine form: little-endian planes, ready to be written.
#[derive(Debug, Default, PartialEq)]
pub struct Affine {
    pub weight: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
}

/// A value that is not finite, or that float16 cannot hold.
#[derive(Debug, PartialEq)]
pub struct BadValue(pub f32);

impl Affine {
    fn with_capacity(groups: usize, bits: usize) -> Self {
        Self {
            weight: Vec::with_capacity(groups * GROUP * bits / 8),
            scales: Vec::with_capacity(groups * 2),
            biases: Vec::with_capacity(groups * 2),
        }
    }

    /// Append one group. MLX packs codes as one little-endian bit stream per
    /// row; eight codes fill `bits` whole bytes, so groups never share a byte.
    fn push(
        &mut self,
        bits: usize,
        codes: &[u8; GROUP],
        scale: f32,
        bias: f32,
    ) -> Result<(), BadValue> {
        for eight in codes.chunks_exact(8) {
            let stream = eight
                .iter()
                .enumerate()
                .fold(0u64, |acc, (i, &c)| acc | u64::from(c) << (i * bits));
            self.weight.extend_from_slice(&stream.to_le_bytes()[..bits]);
        }
        self.scales.extend_from_slice(&half(scale)?.to_le_bytes());
        self.biases.extend_from_slice(&half(bias)?.to_le_bytes());
        Ok(())
    }
}

fn half(v: f32) -> Result<f16, BadValue> {
    let h = f16::from_f32(v);
    if h.is_finite() {
        Ok(h)
    } else {
        Err(BadValue(v))
    }
}

/// The float16 at byte `at` of a block.
fn f16_at(block: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
}

/// Sixteen bytes of 4-bit codes. ggml puts codes 0..16 in the low nibbles and
/// 16..32 in the high ones.
fn nibbles(bytes: &[u8]) -> [u8; GROUP] {
    std::array::from_fn(|i| {
        let byte = bytes[i % 16];
        if i < 16 { byte & 15 } else { byte >> 4 }
    })
}

/// [`nibbles`] with a fifth bit per code from a little-endian `u32`.
fn nibbles_and_fifth_bit(high: &[u8], bytes: &[u8]) -> [u8; GROUP] {
    let mut codes = nibbles(bytes);
    for (i, code) in codes.iter_mut().enumerate() {
        *code |= (high[i / 8] >> (i % 8) & 1) << 4;
    }
    codes
}

/// The eight 6-bit scales and mins that Q4_K and Q5_K pack into twelve bytes.
fn k_quant_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let scales = std::array::from_fn(|i| match i {
        0..4 => s[i] & 63,
        _ => s[i + 4] & 15 | s[i - 4] >> 6 << 4,
    });
    let mins = std::array::from_fn(|i| match i {
        0..4 => s[i + 4] & 63,
        _ => s[i + 4] >> 4 | s[i] >> 6 << 4,
    });
    (scales, mins)
}

/// The integers that the codes of IQ4_NL and IQ4_XS stand for.
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Sixteen bytes of IQ4 codes as unsigned 8-bit codes with an offset of 128.
fn iq4_codes(bytes: &[u8]) -> [u8; GROUP] {
    nibbles(bytes).map(|code| unsigned(IQ4_VALUES[usize::from(code)] as u8))
}

/// A signed 8-bit code plus 128, which flips its top bit.
fn unsigned(code: u8) -> u8 {
    code ^ 128
}

/// Translate the raw blocks of an affine-storable tensor.
///
/// # Panics
///
/// When `kind` is not stored as [`Storage::Affine`].
pub fn to_affine(kind: GgmlType, raw: &[u8]) -> Result<Affine, BadValue> {
    let (Some(Storage::Affine { bits }), Some((items, bytes))) = (kind.storage(), kind.block())
    else {
        panic!("{kind} is not stored as affine quantization");
    };
    let bits = bits as usize;
    let blocks = raw.chunks_exact(bytes as usize);
    let mut out = Affine::with_capacity(blocks.len() * items as usize / GROUP, bits);
    for b in blocks {
        match kind {
            GgmlType::Q4_0 => {
                let d = f16_at(b, 0);
                out.push(bits, &nibbles(&b[2..]), d, -8.0 * d)?;
            }
            GgmlType::Q4_1 => {
                out.push(bits, &nibbles(&b[4..]), f16_at(b, 0), f16_at(b, 2))?;
            }
            GgmlType::Q5_0 => {
                let d = f16_at(b, 0);
                let codes = nibbles_and_fifth_bit(&b[2..6], &b[6..]);
                out.push(bits, &codes, d, -16.0 * d)?;
            }
            GgmlType::Q5_1 => {
                let codes = nibbles_and_fifth_bit(&b[4..8], &b[8..]);
                out.push(bits, &codes, f16_at(b, 0), f16_at(b, 2))?;
            }
            GgmlType::Q8_0 => {
                let d = f16_at(b, 0);
                let codes = std::array::from_fn(|i| unsigned(b[2 + i]));
                out.push(bits, &codes, d, -128.0 * d)?;
            }
            GgmlType::IQ4_NL => {
                let d = f16_at(b, 0);
                out.push(bits, &iq4_codes(&b[2..]), d, -128.0 * d)?;
            }
            GgmlType::IQ4_XS => {
                let d = f16_at(b, 0);
                // Each group has a 6-bit scale with an offset of 32: two high
                // bits from bytes 2..4 and four low bits from bytes 4..8.
                let high = u16::from_le_bytes([b[2], b[3]]);
                for g in 0..8 {
                    let low = b[4 + g / 2] >> (g % 2 * 4) & 15;
                    let scale = u16::from(low) | (high >> (g * 2) & 3) << 4;
                    let scale = d * (f32::from(scale) - 32.0);
                    let codes = iq4_codes(&b[8 + g * 16..]);
                    out.push(bits, &codes, scale, -128.0 * scale)?;
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                let (scales, mins) = k_quant_scales(&b[4..16]);
                // Q5_K keeps bit 4 of its codes in 32 bytes ahead of the
                // nibbles: byte `i` holds it for code `i` of all eight groups.
                let (high, low) = b[16..].split_at(b.len() - 16 - 128);
                for g in 0..8 {
                    // Two groups share 32 bytes, one nibble each.
                    let pair = &low[g / 2 * GROUP..][..GROUP];
                    let codes = std::array::from_fn(|i| {
                        let nibble = pair[i] >> (g % 2 * 4) & 15;
                        nibble | high.get(i).map_or(0, |h| (h >> g & 1) << 4)
                    });
                    let scale = d * f32::from(scales[g]);
                    let bias = -(dmin * f32::from(mins[g]));
                    out.push(bits, &codes, scale, bias)?;
                }
            }
            GgmlType::Q6_K => {
                for values in decode_q6_k(b) {
                    let (codes, scale, bias) = quantize_8_bit(&values)?;
                    out.push(bits, &codes, scale, bias)?;
                }
            }
            _ => unreachable!("{kind} has affine storage but no decoder"),
        }
    }
    Ok(out)
}

/// One Q6_K block: 128 bytes of low nibbles, 64 bytes of high bit pairs,
/// sixteen signed 8-bit scales and the float16 factor they share.
fn decode_q6_k(b: &[u8]) -> [[f32; GROUP]; 8] {
    let d = f16_at(b, 208);
    std::array::from_fn(|g| {
        // Each half of the block interleaves four groups over 64 + 32 bytes.
        let (half, quarter) = (g / 4, g % 4);
        let low = &b[half * 64 + quarter % 2 * GROUP..][..GROUP];
        let high = &b[128 + half * GROUP..][..GROUP];
        std::array::from_fn(|i| {
            let code = low[i] >> (quarter / 2 * 4) & 15 | (high[i] >> (quarter * 2) & 3) << 4;
            let scale = f32::from(b[192 + g * 2 + i / 16] as i8);
            d * scale * (f32::from(code) - 32.0)
        })
    })
}

/// Quantize one group to 8 bits.
///
/// Scale and bias are rounded to float16 before the codes are computed, so the
/// codes absorb the rounding, and the scale is rounded up when that is needed
/// to keep the largest value within reach of code 255.
fn quantize_8_bit(values: &[f32; GROUP]) -> Result<([u8; GROUP], f32, f32), BadValue> {
    let (min, max) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    if let Some(&bad) = values.iter().find(|v| !v.is_finite()) {
        return Err(BadValue(bad));
    }
    let bias = half(min)?.to_f32();
    let mut scale = half((max - bias).max(0.0) / 255.0)?;
    if scale.to_f32() * 255.0 + bias < max {
        scale = f16::from_bits(scale.to_bits() + 1);
    }
    let scale = half(scale.to_f32())?.to_f32();
    if scale == 0.0 {
        return Ok(([0; GROUP], 0.0, bias));
    }
    let codes = values.map(|v| ((v - bias) / scale).round().clamp(0.0, 255.0) as u8);
    Ok((codes, scale, bias))
}

/// Translate a float tensor to little-endian float16.
///
/// # Panics
///
/// When `kind` is not stored as [`Storage::Dense`].
pub fn to_f16(kind: GgmlType, raw: &[u8]) -> Result<Vec<u8>, BadValue> {
    let mut out = Vec::with_capacity(raw.len());
    let mut push = |v: f16, original: f32| {
        if !v.is_finite() {
            return Err(BadValue(original));
        }
        out.extend_from_slice(&v.to_le_bytes());
        Ok(())
    };
    match kind {
        GgmlType::F32 => {
            for b in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                push(f16::from_f32(v), v)?;
            }
        }
        GgmlType::F16 => {
            for b in raw.chunks_exact(2) {
                let v = f16::from_le_bytes([b[0], b[1]]);
                push(v, v.to_f32())?;
            }
        }
        GgmlType::BF16 => {
            for b in raw.chunks_exact(2) {
                let v = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                push(f16::from_f32(v), v)?;
            }
        }
        _ => panic!("{kind} is not a float type"),
    }
    Ok(out)
}

#[cfg(test)]
#[path = "blocks_tests.rs"]
mod tests;
