//! `transpose`'s kernel on the device: every element moved to its transposed place, compared bit
//! for bit with the CPU's transpose, over matrices that leave clipped tiles at both edges.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::DType;
use ops::transpose::{Args, Transpose};
use support::Bench;
use support::operands::{assert_same, values};

#[test]
fn a_matrix_is_moved_into_its_transpose_bit_for_bit() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in [DType::F32, DType::BF16, DType::F16] {
        for (rows, columns) in [(1, 1), (32, 32), (33, 65), (300, 7), (1, 513)] {
            let label = format!("transpose {dtype:?} {rows}x{columns}");
            let input = values(dtype, &[rows, columns], (rows * columns) as u64);
            let expected = input.t().unwrap().contiguous().unwrap();

            let device = bench.upload(&input);
            let out = bench.run(|| {
                let out = ops::empty((columns, rows), dtype)?;
                ops::call::<Transpose>(Args {
                    input: ops::operand(&device)?,
                    out: ops::operand(&out)?,
                })?;
                Ok(out)
            });
            assert_same(&label, &bench.download(&out), &expected);
        }
    }
}
