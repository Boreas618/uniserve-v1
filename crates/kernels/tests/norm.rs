//! The row normalizations' kernels on the device, against the CPU's computation of the same
//! functions.

mod support;

use nn::{DType, Tensor};

/// `rows × columns` values of a fixed pattern, as BF16 on the CPU.
fn values(rows: usize, columns: usize, phase: f32) -> Tensor {
    let data: Vec<f32> = (0..rows * columns)
        .map(|index| ((index as f32 * 0.37 + phase).sin()) * 2.0)
        .collect();
    Tensor::from_vec(data, (rows, columns), &nn::Device::Cpu)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
}

#[test]
fn add_rms_norm_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, centred) in [(3, 2048, false), (5, 1000, true), (1, 64, false)] {
        let x = values(rows, columns, 0.0);
        let residual = values(rows, columns, 1.0);
        let weight = values(1, columns, 2.0).flatten_all().unwrap();

        let (expected, expected_sum) =
            nn::functional::add_rms_norm(&x, &residual, &weight, 1e-6, centred).unwrap();

        let (x, residual, weight) = (bench.upload(&x), bench.upload(&residual), bench.upload(&weight));
        let (out, sum) = bench.run(|| nn::functional::add_rms_norm(&x, &residual, &weight, 1e-6, centred));
        let (out, sum) = (bench.download(&out), bench.download(&sum));

        // One BF16 rounding of each output: the CPU rounds the same FP32 sum once.
        let tolerance = 2.0_f32.powi(-7) * 8.0;
        assert!(support::max_difference(&out, &expected) <= tolerance, "{rows}x{columns}");
        assert!(support::max_difference(&sum, &expected_sum) <= tolerance, "{rows}x{columns}");
    }
}
