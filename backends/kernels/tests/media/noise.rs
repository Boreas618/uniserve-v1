//! The noise kernel on the device: a draw keyed by one seed over a flattened buffer, and one keyed
//! by each row, against the CPU's computation of the same Philox stream.
//!
//! Philox is integer arithmetic; the normal's logarithm, square root and angle are the device
//! library's, so a value is held to the reference within four FP32 roundings of itself.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::noise::{NoiseArgs, NoiseKind, PhiloxNoise};

const MULTIPLIERS: [u32; 2] = [0xD251_1F53, 0xCD9E_8D57];
const KEY_INCREMENTS: [u32; 2] = [0x9E37_79B9, 0xBB67_AE85];
const UNIFORM_SCALE: f32 = 1.0 / 16_777_216.0;

fn philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        if round > 0 {
            key = [
                key[0].wrapping_add(KEY_INCREMENTS[0]),
                key[1].wrapping_add(KEY_INCREMENTS[1]),
            ];
        }
        let first = u64::from(MULTIPLIERS[0]) * u64::from(counter[0]);
        let second = u64::from(MULTIPLIERS[1]) * u64::from(counter[2]);
        counter = [
            (second >> 32) as u32 ^ counter[1] ^ key[0],
            second as u32,
            (first >> 32) as u32 ^ counter[3] ^ key[1],
            first as u32,
        ];
    }
    counter
}

fn normal_stream(key: u64, stage: u32, draw: u32, offset: u64, count: usize) -> Vec<f32> {
    (0..count as u64)
        .map(|index| {
            let (pair, half) = ops::noise::word_and_half(offset, index);
            let words = philox4x32_10(
                [pair as u32, (pair >> 32) as u32, stage, draw],
                [key as u32, (key >> 32) as u32],
            );
            let first = (words[0] >> 8) as f32 * UNIFORM_SCALE;
            let second = (words[1] >> 8) as f32 * UNIFORM_SCALE;
            let radius = (-2.0 * (1.0 - first).ln()).sqrt();
            let angle = std::f32::consts::TAU * second;
            if half == 0 {
                radius * angle.cos()
            } else {
                radius * angle.sin()
            }
        })
        .collect()
}

/// Whether every normal value of `got` is within four units of FP32 roundoff of the largest
/// magnitude of `expected`: the device's angle and its cosine or sine are each within an ulp of
/// one, which the radius scales, so near a zero of the cosine an error is relative to the radius,
/// not to the value.
fn within(got: &Tensor, expected: &Tensor) -> bool {
    let read = |tensor: &Tensor| tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let expected = read(expected);
    let largest = expected
        .iter()
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    let bound = 4.0 * f32::EPSILON / 2.0 * largest;
    let worst = read(got)
        .iter()
        .zip(&expected)
        .fold(0.0_f32, |worst, (got, expected)| {
            worst.max((got - expected).abs())
        });
    worst <= bound
}

#[test]
fn a_draw_of_one_seed_and_a_draw_of_each_rows_key_match_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    // A buffer folded into rows of its last axis, at an odd offset into the stream so its first
    // element is the high half of a Philox word.
    let expected = Tensor::from_vec(
        normal_stream(0x0123_4567_89ab_cdef, 1, 2, 7, 3 * 5 * 7),
        (3, 5, 7),
        &Device::Cpu,
    )
    .unwrap();
    let out = bench.upload(&Tensor::zeros((3, 5, 7), DType::F32, &Device::Cpu).unwrap());
    bench.run(|| {
        let rows = out.reshape((15, 7))?;
        ops::call::<PhiloxNoise>(NoiseArgs {
            out: ops::operand(&rows)?,
            keys: None,
            key: 0x0123_4567_89ab_cdef,
            stage: 1,
            draw: 2,
            offset: 7,
            kind: NoiseKind::Normal,
        })?;
        Ok(())
    });
    assert!(
        within(&bench.download(&out), &expected),
        "one seed over the flattened buffer"
    );

    // Two rows of 1500 elements, each drawing its own stream: two blocks of a row.
    let raw_keys = [7_i64, -3];
    let keys = Tensor::from_slice(&raw_keys, 2, &Device::Cpu).unwrap();
    let samples: Vec<f32> = raw_keys
        .iter()
        .flat_map(|&key| normal_stream(key as u64, 3, 0, 0, 1500))
        .collect();
    let expected_rows = Tensor::from_vec(samples, (2, 1500), &Device::Cpu).unwrap();
    let (out, keys) = (
        bench.upload(&Tensor::zeros((2, 1500), DType::F32, &Device::Cpu).unwrap()),
        bench.upload(&keys),
    );
    bench.run(|| {
        ops::call::<PhiloxNoise>(NoiseArgs {
            out: ops::operand(&out)?,
            keys: Some(ops::operand(&keys)?),
            key: 0,
            stage: 3,
            draw: 0,
            offset: 0,
            kind: NoiseKind::Normal,
        })?;
        Ok(())
    });
    assert!(within(&bench.download(&out), &expected_rows), "a key per row");
}
