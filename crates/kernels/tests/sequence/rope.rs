//! The rotary kernels on the device, against the CPU's computation of the same functions: the
//! factor tables of one position axis and of several, the per-head normalization fused with the
//! rotation in each of its forms, and the rotation alone.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};

/// `dims` values of a fixed pattern of amplitude two, as `dtype` on the CPU.
fn values(dims: &[usize], phase: f32, dtype: DType) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index as f32 * 0.37 + phase).sin()) * 2.0)
        .collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// `units` units in the last place of `dtype` at the magnitude of `expected`.
fn bound(expected: &Tensor, dtype: DType, units: f32) -> f32 {
    let unit = match dtype {
        DType::BF16 => 2.0_f32.powi(-8),
        DType::F16 => 2.0_f32.powi(-11),
        _ => 2.0_f32.powi(-22),
    };
    let largest = expected
        .to_dtype(DType::F32)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    units * unit * largest.max(1.0)
}

/// The inverse frequencies of a rotary head of `2 · columns` channels, base 10000.
fn inverse_frequencies(columns: usize) -> Tensor {
    let data: Vec<f32> = (0..columns)
        .map(|pair| 10_000_f32.powf(-((2 * pair) as f32) / (2 * columns) as f32))
        .collect();
    Tensor::from_vec(data, columns, &nn::Device::Cpu).unwrap()
}

/// Positions `0..count`, shifted per axis, as I32 `dims`.
fn positions(dims: &[usize]) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<i32> = (0..count as i32).map(|index| index * 7 % 4096).collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu).unwrap()
}

/// One axis, a contiguous cut over three axes, and the interleaved cycle of three axes. A
/// factor's angle is computed in FP32 with full-range trigonometry on both sides, so the tables
/// agree to the rounding of an angle of up to a few thousand radians.
#[test]
fn rotary_factors_match_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let cases: [(&[usize], usize, &[u32], bool); 3] = [
        (&[37], 64, &[], false),
        (&[3, 20], 64, &[32, 48, 48], false),
        (&[3, 9], 48, &[32, 32, 32], true),
    ];
    for (shape, columns, sections, interleaved) in cases {
        let positions = positions(shape);
        let inv_freq = inverse_frequencies(columns);
        let (cos, sin) =
            nn::functional::rotary_factors(&positions, &inv_freq, sections, interleaved).unwrap();

        let (positions, inv_freq) = (bench.upload(&positions), bench.upload(&inv_freq));
        let (device_cos, device_sin) = bench
            .run(|| nn::functional::rotary_factors(&positions, &inv_freq, sections, interleaved));
        let (device_cos, device_sin) = (bench.download(&device_cos), bench.download(&device_sin));

        // An angle near 4096 radians is known to its FP32 rounding, half a unit of 2^-12.
        let tolerance = 2.0_f32.powi(-11);
        let case = format!("{shape:?}, sections {sections:?}, interleaved {interleaved}");
        assert!(
            support::max_difference(&device_cos, &cos) <= tolerance,
            "{case}"
        );
        assert!(
            support::max_difference(&device_sin, &sin) <= tolerance,
            "{case}"
        );
    }
}

/// The weighted normalization with a plain and a zero-centred gain, the unweighted one, and a
/// rotation narrower than the head, which passes the remaining channels through.
#[test]
fn qk_norm_rope_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (tokens, heads, kv_heads, dim) = (5, 8, 2, 128);
    for (pairs, weighted, centred) in [
        (64, true, false),
        (64, true, true),
        (64, false, false),
        (48, false, false),
        (48, true, false),
    ] {
        let query = values(&[tokens, heads, dim], 0.0, DType::BF16);
        let key = values(&[tokens, kv_heads, dim], 1.0, DType::BF16);
        let q_gain = values(&[dim], 2.0, DType::BF16);
        let k_gain = values(&[dim], 3.0, DType::BF16);
        let angles = values(&[tokens, pairs], 4.0, DType::F32);
        let (cos, sin) = (angles.cos().unwrap(), angles.sin().unwrap());
        let weights = weighted.then_some((&q_gain, &k_gain));
        let (expected_query, expected_key) =
            nn::functional::qk_norm_rope(&query, &key, weights, &cos, &sin, 1e-6, centred).unwrap();

        let (query, key, cos, sin) = (
            bench.upload(&query),
            bench.upload(&key),
            bench.upload(&cos),
            bench.upload(&sin),
        );
        let (q_gain, k_gain) = (bench.upload(&q_gain), bench.upload(&k_gain));
        let weights = weighted.then_some((&q_gain, &k_gain));
        let (turned_query, turned_key) = bench
            .run(|| nn::functional::qk_norm_rope(&query, &key, weights, &cos, &sin, 1e-6, centred));
        let (turned_query, turned_key) =
            (bench.download(&turned_query), bench.download(&turned_key));

        let case = format!("{pairs} pairs, weighted {weighted}, centred {centred}");
        let query_bound = bound(&expected_query, DType::BF16, 4.0);
        let key_bound = bound(&expected_key, DType::BF16, 4.0);
        assert!(
            support::max_difference(&turned_query, &expected_query) <= query_bound,
            "{case}"
        );
        assert!(
            support::max_difference(&turned_key, &expected_key) <= key_bound,
            "{case}"
        );
    }
}

/// The in-place form over two ranges of heads of one merged projection, a table of BF16 factors
/// the tokens repeat, leaving the other heads as they were.
#[test]
fn qk_norm_rope_in_place_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (tokens, dim, table) = (16, 128, 4);
    let projected = values(&[tokens, 24 * dim], 0.0, DType::BF16);
    let angles = values(&[table, dim / 2], 4.0, DType::F32);
    let (cos, sin) = (
        angles.cos().unwrap().to_dtype(DType::BF16).unwrap(),
        angles.sin().unwrap().to_dtype(DType::BF16).unwrap(),
    );
    let expected = nn::functional::qk_norm_rope_(
        projected.copy().unwrap(),
        0..8,
        8..16,
        dim as u32,
        &cos,
        &sin,
        1e-6,
    )
    .unwrap();

    let device = bench.upload(&projected);
    let (cos, sin) = (bench.upload(&cos), bench.upload(&sin));
    let turned = bench.run(|| {
        nn::functional::qk_norm_rope_(device.clone(), 0..8, 8..16, dim as u32, &cos, &sin, 1e-6)
    });
    let turned = bench.download(&turned);

    let difference = support::max_difference(&turned, &expected);
    assert!(
        difference <= bound(&expected, DType::BF16, 4.0),
        "{difference}"
    );
}

/// The rotation alone, as wide as the head and narrower.
#[test]
fn rotary_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (heads, dim, pairs) in [(16, 80, 40), (12, 64, 16)] {
        let tokens = 9;
        let x = values(&[tokens, heads, dim], 0.0, DType::BF16);
        let angles = values(&[tokens, pairs], 4.0, DType::F32);
        let (cos, sin) = (angles.cos().unwrap(), angles.sin().unwrap());
        let expected = nn::functional::rotary(&x, &cos, &sin).unwrap();

        let (x, cos, sin) = (bench.upload(&x), bench.upload(&cos), bench.upload(&sin));
        let turned = bench.run(|| nn::functional::rotary(&x, &cos, &sin));
        let turned = bench.download(&turned);

        let difference = support::max_difference(&turned, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16, 2.0),
            "{heads} heads of {dim}, {pairs} pairs: {difference}"
        );
    }
}
