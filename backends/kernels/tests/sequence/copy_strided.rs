//! `copy_strided`'s kernel on the device: every copy a tensor library makes, compared bit for bit
//! because a copy converts nothing.
//!
//! The destination is a block of a larger buffer that starts as a sentinel, and the whole buffer
//! is compared, so an element written outside the block fails the case as surely as one not
//! written inside it. Covered, by the backend primitive each serves:
//!
//! - **`contiguous` and `copy_strided_src`**: every layout of `LAYOUTS` into a contiguous run that
//!   begins at an element offset inside a longer buffer;
//! - **`copy2d`**: rows whose stride differs on the two sides, read from an offset and written at
//!   an offset, which is how a concatenation along the last axis places each operand;
//! - **`cat`, `pad` and `slice_set`**: a source of rank 2 to 5 written into an interior block of a
//!   larger tensor, whose strides the destination keeps;
//! - **every element type**, an FP8 (`f8e4m3`) tensor as the bytes its elements are, and among
//!   the floats a NaN, an infinity and a negative zero.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::copy_strided::{Args, CopyStrided};
use support::Bench;
use support::operands::{
    FLOATS, INTEGERS, LAYOUTS, Layout, Range, View, assert_same, bits, placed, positions, reals,
    values, window,
};

/// Every element type a copy moves.
fn moved() -> impl Iterator<Item = DType> {
    FLOATS.into_iter().chain(INTEGERS).chain([DType::F8E4M3])
}

/// A buffer of values no case writes: what a destination holds before a copy.
fn sentinel(dtype: DType, shape: &[usize], seed: u64) -> Tensor {
    values(dtype, shape, seed + 9000)
}

/// Copies the view `view` of the contiguous `source` into the block `ranges` of `buffer` on the
/// device, and holds the whole buffer to the CPU's placement of the source's elements.
fn check(
    bench: &mut Bench,
    name: &str,
    (source, view): (&Tensor, View<'_>),
    buffer: &Tensor,
    ranges: &[Range],
) {
    let label = format!("{:?} {name}", source.dtype());
    let (device_source, device_buffer) = (bench.upload(source), bench.upload(buffer));
    bench.run(|| {
        let source = ops::operand(&view(&device_source)?)?;
        let whole = ops::operand(&device_buffer)?;
        let destination = window(&whole, ranges).reshape(
            &source
                .dims()
                .iter()
                .map(|&dim| dim as u64)
                .collect::<Vec<_>>(),
        );
        ops::call::<CopyStrided>(Args {
            source,
            destination,
        })?;
        Ok(())
    });
    let got = bench.download(&device_buffer);

    let elements = bits(&view(source).unwrap());
    let expected = placed(buffer, &positions(buffer.dims(), ranges), &elements);
    assert_same(&label, &got, &expected);
}

/// The contiguous tensor itself.
fn itself(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.clone())
}

#[test]
fn a_strided_source_of_every_layout_is_made_contiguous_at_an_offset() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let mut index = 0;
    for dtype in [
        DType::BF16,
        DType::F32,
        DType::I64,
        DType::U8,
        DType::F8E4M3,
    ] {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            index += 1;
            let source = values(dtype, shape, 11 + seed);
            let count = view(&source).unwrap().elem_count();
            // The destination is a run at an offset of a longer buffer, read in the source's shape:
            // contiguous, so the call is the one `copy_strided_src` makes.
            let buffer = sentinel(dtype, &[count + 11], index);
            let label = format!("contiguous at an offset, {name}");
            check(
                &mut bench,
                &label,
                (&source, &view),
                &buffer,
                &[(5, count, 1)],
            );
        }
    }
}

#[test]
fn a_permuted_a_broadcast_and_a_row_strided_source_are_copied() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (seed, dtype) in moved().enumerate() {
        let seed = seed as u64;

        let spread = values(dtype, &[3, 4, 5], seed);
        let buffer = sentinel(dtype, &[5, 3, 4], seed);
        let whole = [(0, 5, 1), (0, 3, 1), (0, 4, 1)];
        check(
            &mut bench,
            "permuted",
            (&spread, &|t| Ok(t.permute((2, 0, 1))?)),
            &buffer,
            &whole,
        );

        let row = values(dtype, &[1, 6], seed + 20);
        let buffer = sentinel(dtype, &[4, 6], seed + 20);
        check(
            &mut bench,
            "broadcast",
            (&row, &|t| Ok(t.broadcast_as((4, 6))?)),
            &buffer,
            &[(0, 4, 1), (0, 6, 1)],
        );

        // Rows read from an offset of a wider source and written at an offset of a wider
        // destination, the two row strides differing.
        let wide = values(dtype, &[6, 9], seed + 40);
        let buffer = sentinel(dtype, &[5, 12], seed + 40);
        let rows = |t: &Tensor| -> nn::Result<Tensor> { Ok(t.narrow(0, 1, 3)?.narrow(1, 2, 5)?) };
        check(
            &mut bench,
            "rows of differing strides",
            (&wide, &rows),
            &buffer,
            &[(2, 3, 1), (4, 5, 1)],
        );
    }
}

#[test]
fn a_concatenation_places_each_operand() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Along the last axis, each operand lands in its columns of the result.
    for dtype in [DType::BF16, DType::I32, DType::F8E4M3] {
        let left = values(dtype, &[3, 5], 61);
        let right = values(dtype, &[3, 7], 62);
        let result = sentinel(dtype, &[3, 12], 63);

        let (device_left, device_right) = (bench.upload(&left), bench.upload(&right));
        let device_result = bench.upload(&result);
        bench.run(|| {
            let whole = ops::operand(&device_result)?;
            for (part, ranges) in [
                (&device_left, [(0, 3, 1), (0, 5, 1)]),
                (&device_right, [(0, 3, 1), (5, 7, 1)]),
            ] {
                ops::call::<CopyStrided>(Args {
                    source: ops::operand(part)?,
                    destination: window(&whole, &ranges),
                })?;
            }
            Ok(())
        });
        let got = bench.download(&device_result);
        let expected = Tensor::cat(&[&left, &right], 1).unwrap();
        assert_same(&format!("{dtype:?} concatenation"), &got, &expected);
    }
}

#[test]
fn a_source_is_written_into_an_interior_block() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A padding or a slice assignment, of a source whose first and last axes are swapped in
    // memory.
    // Each case: the element type, the source's shape, the larger tensor's and the block.
    type Case = (DType, &'static [usize], &'static [usize], &'static [Range]);
    let cases: [Case; 4] = [
        (DType::F32, &[3, 4], &[5, 9], &[(1, 3, 1), (2, 4, 1)]),
        (
            DType::BF16,
            &[2, 3, 4],
            &[4, 6, 8],
            &[(1, 2, 1), (2, 3, 1), (3, 4, 1)],
        ),
        (
            DType::U32,
            &[2, 3, 2, 3],
            &[3, 5, 4, 6],
            &[(1, 2, 1), (0, 3, 1), (2, 2, 1), (3, 3, 1)],
        ),
        (
            DType::F64,
            &[2, 2, 3, 2, 2],
            &[3, 4, 5, 3, 4],
            &[(0, 2, 1), (1, 2, 1), (2, 3, 1), (1, 2, 1), (2, 2, 1)],
        ),
    ];
    for (dtype, shape, outer, ranges) in cases {
        let last = shape.len() - 1;
        let mut swapped = shape.to_vec();
        swapped.swap(0, last);
        let source = values(dtype, &swapped, 71);
        let buffer = sentinel(dtype, outer, 72);
        let view = move |t: &Tensor| -> nn::Result<Tensor> { Ok(t.transpose(0, last)?) };
        check(
            &mut bench,
            "an interior block",
            (&source, &view),
            &buffer,
            ranges,
        );
    }
}

#[test]
fn values_a_bitwise_comparison_tells_apart_are_copied() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in FLOATS {
        let special = reals(
            &[f64::NAN, -0.0, 0.0, f64::INFINITY, -f64::INFINITY, 1.0],
            &[6],
            dtype,
        );
        let buffer = sentinel(dtype, &[2, 6], 81);
        check(
            &mut bench,
            "special values",
            (&special, &itself),
            &buffer,
            &[(1, 1, 1), (0, 6, 1)],
        );
    }
}
