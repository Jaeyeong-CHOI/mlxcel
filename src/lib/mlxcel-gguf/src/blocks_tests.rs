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

use serde_json::Value;

use super::*;
use crate::test_support::{Rng, f32_bytes};

/// Read the planes back the way MLX does: codes from a little-endian bit
/// stream, `value = scale * code + bias`.
fn dequantize(a: &Affine, bits: usize) -> Vec<f32> {
    let bit = |i: usize| u32::from(a.weight[i / 8] >> (i % 8) & 1);
    (0..a.scales.len() / 2 * GROUP)
        .map(|i| {
            let code: u32 = (0..bits).map(|b| bit(i * bits + b) << b).sum();
            let group = i / GROUP * 2;
            f16_at(&a.scales, group) * code as f32 + f16_at(&a.biases, group)
        })
        .collect()
}

fn bits(kind: GgmlType) -> usize {
    match kind.storage() {
        Some(Storage::Affine { bits }) => bits as usize,
        other => panic!("{kind} is stored as {other:?}"),
    }
}

/// `testdata/ggml_blocks.json` holds random blocks and the values the official
/// `gguf` Python package decodes from them, in sixteenths.
#[test]
fn decodes_what_the_official_package_decodes() {
    let fixture: Value =
        serde_json::from_str(include_str!("../testdata/ggml_blocks.json")).unwrap();
    let types = fixture["types"].as_object().unwrap();
    let affine: Vec<GgmlType> = (0..64)
        .map(GgmlType)
        .filter(|kind| matches!(kind.storage(), Some(Storage::Affine { .. })))
        .collect();
    assert_eq!(affine.len(), types.len(), "every affine type has a fixture");

    for kind in affine {
        let entry = &types[&kind.to_string()];
        let hex = entry["blocks"].as_str().unwrap();
        let raw: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let expected: Vec<f32> = entry["sixteenths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as f32 / 16.0)
            .collect();

        let converted = to_affine(kind, &raw).unwrap();
        let got = dequantize(&converted, bits(kind));
        if kind.is_requantized() {
            for (group, (got, expected)) in
                got.chunks(GROUP).zip(expected.chunks(GROUP)).enumerate()
            {
                let step = f16_at(&converted.scales, group * 2);
                for (g, e) in got.iter().zip(expected) {
                    assert!((g - e).abs() <= step * 0.51, "{kind}: {g} for {e}");
                }
            }
        } else {
            assert_eq!(got, expected, "{kind}");
        }
    }
}

/// The scale of an IQ4_XS group is a 6-bit number times a shared float16. The
/// product can take more than the 11 bits of a float16, and rounding it moves
/// every value of the group by the same factor, at most 1 in 2048.
#[test]
fn iq4_xs_values_are_off_by_the_rounding_of_their_scale() {
    for shared in [0x1400u16, 0x1401, 0x1555, 0x17ff, 0x2c03, 0x95a7] {
        let shared = f16::from_bits(shared);
        for first in (0..64u8).step_by(8) {
            let mut block = [0u8; 136];
            block[..2].copy_from_slice(&shared.to_le_bytes());
            for g in 0..8 {
                let scale = first + g as u8;
                block[2 + g / 4] |= scale >> 4 << (g % 4 * 2);
                block[4 + g / 2] |= (scale & 15) << (g % 2 * 4);
            }
            for (i, byte) in block[8..].iter_mut().enumerate() {
                *byte = (i % 16) as u8 * 0x11;
            }
            let converted = to_affine(GgmlType::IQ4_XS, &block).unwrap();
            for (i, got) in dequantize(&converted, 8).into_iter().enumerate() {
                let scale = f32::from(first) + (i / GROUP) as f32 - 32.0;
                let exact = shared.to_f32() * scale * f32::from(IQ4_VALUES[i % 16]);
                assert!(
                    (got - exact).abs() <= exact.abs() / 2048.0,
                    "{shared:?} times {scale}: {got} for {exact}"
                );
                if shared.to_bits() == 0x1401 && scale == 3.0 {
                    assert_ne!(got, exact, "3 times 1025 takes 12 bits");
                }
            }
        }
    }
}

#[test]
fn plane_sizes_match_the_block_table() {
    let mut rng = Rng(3);
    for id in 0..64 {
        let kind = GgmlType(id);
        let Some(Storage::Affine { bits }) = kind.storage() else {
            continue;
        };
        let (items, bytes) = kind.block().unwrap();
        let mut raw = rng.bytes(bytes as usize * 3);
        // Random float16 fields can be infinite; these are where they sit.
        for block in raw.chunks_exact_mut(bytes as usize) {
            let at: &[usize] = if kind == GgmlType::Q6_K {
                &[208]
            } else {
                &[0, 2]
            };
            for &at in at {
                block[at + 1] &= 0x3f;
            }
        }
        let a = to_affine(kind, &raw).unwrap();
        let groups = items as usize * 3 / GROUP;
        assert_eq!(a.weight.len(), groups * GROUP * bits as usize / 8, "{kind}");
        assert_eq!(a.scales.len(), groups * 2, "{kind}");
        assert_eq!(a.biases.len(), groups * 2, "{kind}");
    }
}

/// The byte layout MLX documents for its packed codes.
#[test]
fn packs_codes_as_a_little_endian_bit_stream() {
    let codes: [u8; GROUP] = std::array::from_fn(|i| (i % 8) as u8);
    let packed = |bits| {
        let mut a = Affine::default();
        a.push(bits, &codes, 1.0, 0.0).unwrap();
        assert_eq!(a.weight.len(), GROUP * bits / 8);
        a.weight
    };
    assert_eq!(packed(8)[..8], [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(packed(4)[..4], [0x10, 0x32, 0x54, 0x76]);
    // 7, 6, 5, 4, 3, 2, 1, 0 as 5-bit fields, most significant first.
    let stream = 0b00111_00110_00101_00100_00011_00010_00001_00000u64;
    assert_eq!(packed(5)[..5], stream.to_le_bytes()[..5]);
}

fn check_8_bit(values: [f32; GROUP]) {
    let (codes, scale, bias) = quantize_8_bit(&values).unwrap();
    assert!(scale >= 0.0);
    assert_eq!(
        f16::from_f32(scale).to_f32(),
        scale,
        "the scale is a float16"
    );
    assert_eq!(f16::from_f32(bias).to_f32(), bias, "the bias is a float16");
    // Rounding the bias can move the smallest value out of reach by half a
    // float16 step.
    let slack = f16::EPSILON.to_f32() * bias.abs() + f16::from_bits(1).to_f32();
    for (&v, &c) in values.iter().zip(&codes) {
        let error = (scale * f32::from(c) + bias - v).abs();
        assert!(
            error <= scale * 0.5 + slack,
            "{v} is off by {error}, step {scale}"
        );
    }
}

#[test]
fn eight_bit_groups_stay_within_half_a_step() {
    let mut rng = Rng(11);
    for exponent in -24..12 {
        let size = f32::from(2u8).powi(exponent);
        for _ in 0..50 {
            let values = rng.floats(GROUP);
            check_8_bit(std::array::from_fn(|i| values[i] * size));
            // One-sided groups: all positive, all negative, far from zero.
            check_8_bit(std::array::from_fn(|i| values[i].abs() * size));
            check_8_bit(std::array::from_fn(|i| -values[i].abs() * size));
            check_8_bit(std::array::from_fn(|i| 1.0 + values[i] * size * 1e-3));
        }
    }
    check_8_bit([0.0; GROUP]);
    check_8_bit([-0.375; GROUP]);
    check_8_bit([65504.0; GROUP]);
    check_8_bit(std::array::from_fn(|i| if i == 3 { 1e-7 } else { 0.0 }));
}

/// The step is only widened when the largest value needs it, so a group that
/// fits the 256 codes comes back unchanged.
#[test]
fn eight_bit_groups_on_the_grid_are_exact() {
    for (step, offset) in [(1.0, 0.0), (0.125, -16.0), (2.0, -255.0)] {
        let mut values: [f32; GROUP] = std::array::from_fn(|i| i as f32 * 7.0 * step + offset);
        values[GROUP - 1] = 255.0 * step + offset;
        let (codes, scale, bias) = quantize_8_bit(&values).unwrap();
        assert_eq!((scale, bias), (step, offset));
        assert_eq!(codes.map(|c| f32::from(c) * scale + bias), values);
    }
}

#[test]
fn refuses_values_float16_cannot_hold() {
    for bad in [f32::NAN, f32::INFINITY, 1e6] {
        let raw = f32_bytes(&[1.0, bad]);
        let error = to_f16(GgmlType::F32, &raw).unwrap_err();
        assert_eq!(error.0.to_bits(), bad.to_bits());
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values = [0.5; GROUP];
        values[9] = bad;
        assert!(quantize_8_bit(&values).is_err(), "{bad}");
    }
    let infinity = f16::INFINITY.to_le_bytes();
    assert!(to_f16(GgmlType::F16, &infinity).is_err());
    let huge = bf16::from_f32(1e30).to_le_bytes();
    assert!(to_f16(GgmlType::BF16, &huge).is_err());

    let mut block = vec![0u8; 18];
    block[..2].copy_from_slice(&infinity);
    assert!(to_affine(GgmlType::Q4_0, &block).is_err());
    // A finite scale whose product with a 6-bit factor is not.
    let mut block = vec![0xffu8; 144];
    block[..2].copy_from_slice(&f16::MAX.to_le_bytes());
    block[2..4].copy_from_slice(&f16::ZERO.to_le_bytes());
    assert!(to_affine(GgmlType::Q4_K, &block).is_err());
}

#[test]
fn stores_every_float_type_as_float16() {
    let values = [0.0, -0.0, 1.0, -2.5, 65504.0, 6e-8];
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    assert_eq!(
        to_f16(GgmlType::F32, &f32_bytes(&values)).unwrap(),
        expected
    );
    assert_eq!(to_f16(GgmlType::F16, &expected).unwrap(), expected);
    let bf: Vec<u8> = [1.0f32, -2.5]
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    assert_eq!(to_f16(GgmlType::BF16, &bf).unwrap(), expected[4..8]);
}
