//! `rows`' kernel on the device in each of its modes: a placement against the CPU's computation
//! of the same function, a replacement against the rows it names, and an accumulation against
//! their sums in the destination's type.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::rows::{self, Mode, Rows};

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

/// A placement writes each source row where its index names it and nothing for a negative
/// index.
#[test]
fn place_rows_matches_the_cpu() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (rows, columns, dtype) in [(12, 2048, DType::BF16), (9, 100, DType::I32)] {
        let destination = values(&[rows, columns], 0.0, dtype);
        let source = values(&[4, columns], 1.0, dtype);
        let indices =
            Tensor::from_vec(vec![3_i32, -1, 0, rows as i32 - 1], 4, &nn::Device::Cpu).unwrap();
        let expected = destination.copy().unwrap();
        nn::functional::place_rows_(&expected, &indices, &source).unwrap();

        let placed = bench.upload(&destination);
        let (indices, source) = (bench.upload(&indices), bench.upload(&source));
        bench.run(|| nn::functional::place_rows_(&placed, &indices, &source));
        let placed = bench.download(&placed);

        assert_eq!(
            support::max_difference(&placed, &expected),
            0.0,
            "{rows}x{columns} {dtype:?}"
        );
    }
}

/// A replacement and an accumulation of rows picked out of order. Each index is named once: two
/// programs that land on one row are ordered by nothing on the device.
#[test]
fn rows_replace_and_add_as_their_modes_state() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    let (count, rows, columns) = (5, 7, 1500);
    let destination = values(&[rows, columns], 0.0, DType::F32);
    let source = values(&[count, columns], 1.0, DType::F32);
    let picked = [6_usize, 0, 2, 5, 3];
    for mode in [Mode::Replace, Mode::Add] {
        let mut expected: Vec<Vec<f32>> = destination.to_vec2().unwrap();
        let sources: Vec<Vec<f32>> = source.to_vec2().unwrap();
        for (row, &index) in picked.iter().enumerate() {
            for column in 0..columns {
                expected[index][column] = match mode {
                    Mode::Add => expected[index][column] + sources[row][column],
                    _ => sources[row][column],
                };
            }
        }
        let expected =
            Tensor::from_vec(expected.concat(), (rows, columns), &nn::Device::Cpu).unwrap();

        let target = bench.upload(&destination);
        let source = bench.upload(&source);
        let indices = bench.upload(
            &Tensor::from_vec(
                picked.map(|row| row as i32).to_vec(),
                count,
                &nn::Device::Cpu,
            )
            .unwrap(),
        );
        bench.run(|| {
            Ok(ops::call::<Rows>(rows::Args {
                source: ops::operand(&source)?,
                destination: ops::operand(&target)?,
                indices: ops::operand(&indices)?,
                mode,
            })?)
        });
        let written = bench.download(&target);

        assert_eq!(
            support::max_difference(&written, &expected),
            0.0,
            "{mode:?}"
        );
    }
}
