//! The row normalizations' kernels on the device, against the CPU's computation of the same
//! functions.
//!
//! Both sides compute in FP32 and round once into the output type, so a result agrees with the
//! CPU's to one unit in the last place of that type, relative to the row's magnitude.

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

/// The bound of one rounding into `dtype` at the magnitude of `expected`, with the reduction's
/// own FP32 error beneath it: two units in the last place.
fn bound(expected: &Tensor, dtype: DType) -> f32 {
    let unit = match dtype {
        DType::BF16 => 2.0_f32.powi(-8),
        DType::F16 => 2.0_f32.powi(-11),
        _ => 2.0_f32.powi(-20),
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
    4.0 * unit * largest.max(1.0)
}

#[test]
fn add_rms_norm_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, centred) in [(3, 2048, false), (5, 1000, true), (1, 64, false)] {
        let x = values(&[rows, columns], 0.0, DType::BF16);
        let residual = values(&[rows, columns], 1.0, DType::BF16);
        let weight = values(&[columns], 2.0, DType::BF16);

        let (expected, expected_sum) =
            nn::functional::add_rms_norm(&x, &residual, &weight, 1e-6, centred).unwrap();

        let (x, residual, weight) = (
            bench.upload(&x),
            bench.upload(&residual),
            bench.upload(&weight),
        );
        let (out, sum) =
            bench.run(|| nn::functional::add_rms_norm(&x, &residual, &weight, 1e-6, centred));
        let (out, sum) = (bench.download(&out), bench.download(&sum));

        // One BF16 rounding of each output: the CPU rounds the same FP32 sum once.
        let tolerance = 2.0_f32.powi(-7) * 8.0;
        assert!(
            support::max_difference(&out, &expected) <= tolerance,
            "{rows}x{columns}"
        );
        assert!(
            support::max_difference(&sum, &expected_sum) <= tolerance,
            "{rows}x{columns}"
        );
    }
}

/// A plain gain, a zero-centred one, a gain of several rows the rows cycle through, and an
/// output narrower than the rows (`weighted_rms_norm`), over widths below, at and past a tile.
#[test]
fn rms_norm_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let cases = [
        (4, 2048, 1, false, DType::BF16, DType::BF16),
        (6, 1000, 1, true, DType::BF16, DType::BF16),
        (8, 64, 4, true, DType::BF16, DType::BF16),
        (3, 4096, 1, false, DType::F32, DType::F32),
        (5, 3072, 1, false, DType::F32, DType::BF16),
        (2, 96, 1, false, DType::F32, DType::F16),
    ];
    for (rows, columns, groups, centred, dtype, output) in cases {
        let x = values(&[rows, columns], 0.5, dtype);
        let weight = values(&[groups * columns], 1.5, dtype);
        let expected = nn::functional::rms_norm(&x, &weight, 1e-6, centred, output).unwrap();

        let (x, weight) = (bench.upload(&x), bench.upload(&weight));
        let out = bench.run(|| nn::functional::rms_norm(&x, &weight, 1e-6, centred, output));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, output),
            "{rows}x{columns}, {groups} gain rows, centred {centred}, {dtype:?} into {output:?}: \
             {difference}"
        );
    }
}

#[test]
fn gated_rms_norm_matches_the_cpu_for_both_gates() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, sigmoid) in [(5, 128, false), (3, 256, true), (2, 1000, false)] {
        let x = values(&[rows, columns], 0.0, DType::BF16);
        let gate = values(&[rows, columns], 2.0, DType::BF16);
        let weight = values(&[columns], 1.0, DType::BF16);
        let expected = nn::functional::gated_rms_norm(&x, &gate, &weight, 1e-6, sigmoid).unwrap();

        let (x, gate, weight) = (bench.upload(&x), bench.upload(&gate), bench.upload(&weight));
        let out = bench.run(|| nn::functional::gated_rms_norm(&x, &gate, &weight, 1e-6, sigmoid));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, DType::BF16),
            "{rows}x{columns}, sigmoid {sigmoid}: {difference}"
        );
    }
}

#[test]
fn layer_norm_matches_the_cpu_with_and_without_a_bias() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, biased, dtype) in [
        (4, 1152, true, DType::BF16),
        (3, 64, false, DType::BF16),
        (2, 3000, true, DType::F32),
    ] {
        let x = values(&[rows, columns], 0.25, dtype);
        let weight = values(&[columns], 1.0, dtype);
        let bias = values(&[columns], 3.0, dtype);
        let bias = biased.then_some(&bias);
        let expected = nn::functional::layer_norm(&x, &weight, bias, 1e-5).unwrap();

        let (x, weight) = (bench.upload(&x), bench.upload(&weight));
        let bias = bias.map(|bias| bench.upload(bias));
        let out = bench.run(|| nn::functional::layer_norm(&x, &weight, bias.as_ref(), 1e-5));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, dtype),
            "{rows}x{columns}, bias {biased}, {dtype:?}: {difference}"
        );
    }
}

/// Rows narrower than one chunk and a vocabulary-wide row the program reads in chunks.
#[test]
fn softmax_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, dtype) in [
        (3, 100, DType::BF16),
        (2, 151_936, DType::F32),
        (4, 8192, DType::F16),
    ] {
        let x = values(&[rows, columns], 0.0, dtype);
        let expected = nn::functional::softmax(&x).unwrap();

        let x = bench.upload(&x);
        let out = bench.run(|| nn::functional::softmax(&x));
        let out = bench.download(&out);

        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= bound(&expected, dtype),
            "{rows}x{columns}, {dtype:?}: {difference}"
        );
    }
}
