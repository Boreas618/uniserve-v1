//! The noise kernel on the device: a draw keyed by one seed over a flattened buffer, and one keyed
//! by each row, against the CPU's computation of the same Philox stream.
//!
//! Philox is integer arithmetic; the normal's logarithm, square root and angle are the device
//! library's, so a value is held to the reference within four FP32 roundings of itself.

// The checks unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};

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
    let zeros = Tensor::zeros((3, 5, 7), DType::F32, &Device::Cpu).unwrap();
    nn::functional::philox_normal(&zeros, 0x0123_4567_89ab_cdef, 1, 2, 7).unwrap();
    let out = bench.upload(&Tensor::zeros((3, 5, 7), DType::F32, &Device::Cpu).unwrap());
    bench.run(|| nn::functional::philox_normal(&out, 0x0123_4567_89ab_cdef, 1, 2, 7));
    assert!(
        within(&bench.download(&out), &zeros),
        "one seed over the flattened buffer"
    );

    // Two rows of 1500 elements, each drawing its own stream: two blocks of a row.
    let keys = Tensor::from_slice(&[7_i64, -3], 2, &Device::Cpu).unwrap();
    let rows = Tensor::zeros((2, 1500), DType::F32, &Device::Cpu).unwrap();
    nn::functional::philox_normal_rows(&rows, &keys, 3, 0, 0).unwrap();
    let (out, keys) = (
        bench.upload(&Tensor::zeros((2, 1500), DType::F32, &Device::Cpu).unwrap()),
        bench.upload(&keys),
    );
    bench.run(|| nn::functional::philox_normal_rows(&out, &keys, 3, 0, 0));
    assert!(within(&bench.download(&out), &rows), "a key per row");
}
