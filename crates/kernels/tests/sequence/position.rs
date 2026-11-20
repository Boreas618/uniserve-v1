//! `position_interpolate`'s kernel on the device: each output point the four-tap weighted sum of
//! the table rows its indices name, in FP32 and rounded once into the table's type.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::position::{self, PositionInterpolate};

#[test]
fn position_interpolate_weights_four_taps_per_point() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (side, channels, points, dtype) in [(16, 80, 37, DType::BF16), (8, 1280, 12, DType::F32)] {
        let rows = side * side;
        let data: Vec<f32> = (0..rows * channels)
            .map(|index| ((index as f32 * 0.37).sin()) * 2.0)
            .collect();
        let table = Tensor::from_vec(data, (rows, channels), &nn::Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        // Taps inside the table and weights that sum to one, as a bilinear resample states them.
        let indices: Vec<i32> = (0..points * 4)
            .map(|tap| ((tap * 31 + 7) % rows) as i32)
            .collect();
        let weights: Vec<f32> = (0..points * 4)
            .map(|tap| [0.1, 0.2, 0.3, 0.4][tap % 4] * if tap % 8 < 4 { 1.0 } else { 0.5 })
            .collect();

        let gathered = table
            .to_dtype(DType::F32)
            .unwrap()
            .index_select(
                &Tensor::from_vec(
                    indices.iter().map(|&row| row as u32).collect::<Vec<_>>(),
                    points * 4,
                    &nn::Device::Cpu,
                )
                .unwrap(),
                0,
            )
            .unwrap()
            .reshape((points, 4, channels))
            .unwrap();
        let weight = Tensor::from_vec(weights.clone(), (points, 4, 1), &nn::Device::Cpu).unwrap();
        let expected = gathered
            .broadcast_mul(&weight)
            .unwrap()
            .sum(1)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

        let table = bench.upload(&table);
        let indices =
            bench.upload(&Tensor::from_vec(indices, (points, 4), &nn::Device::Cpu).unwrap());
        let weights =
            bench.upload(&Tensor::from_vec(weights, (points, 4), &nn::Device::Cpu).unwrap());
        let out = bench.run(|| {
            let out = ops::empty((points, channels), dtype)?;
            ops::call::<PositionInterpolate>(position::Args {
                table: ops::operand(&table)?,
                indices: ops::operand(&indices)?,
                weights: ops::operand(&weights)?,
                out: ops::operand(&out)?,
            })?;
            Ok(out)
        });
        let out = bench.download(&out);

        // Four FP32 products and their sum, then one rounding into the table's type.
        let unit = if dtype == DType::BF16 {
            2.0_f32.powi(-8)
        } else {
            2.0_f32.powi(-20)
        };
        let difference = support::max_difference(&out, &expected);
        assert!(
            difference <= 4.0 * unit,
            "{side}² rows of {channels}, {dtype:?}: {difference}"
        );
    }
}
