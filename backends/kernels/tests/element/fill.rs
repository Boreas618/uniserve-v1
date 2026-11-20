//! `fill`'s kernel on the device: an element's bits stored over a whole tensor or a block of a
//! larger one, every other element left as it was.
//!
//! The value travels as its bits and is stored without conversion, so every case is compared bit
//! for bit: zero, the sign bit alone (a negative zero, or the smallest signed integer), all bits
//! set (a NaN with a payload, or minus one), a pattern with no symmetry, the largest signed
//! integer and the infinities, on every element type a primitive moves.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::fill::{Args, Fill};
use support::Bench;
use support::operands::{
    self, FLOATS, INTEGERS, Range, assert_same, placed, positions, values, window,
};

/// Bit patterns to store, by the element's width in bits.
fn patterns(width: usize) -> &'static [u64] {
    match width {
        8 => &[0x00, 0x80, 0xff, 0x5a, 0x7f],
        16 => &[0x0000, 0x8000, 0xffff, 0x3c5a, 0x7fff, 0x7f80, 0x7c00],
        32 => &[
            0x0000_0000,
            0x8000_0000,
            0xffff_ffff,
            0x3fc0_0000,
            0x7fff_ffff,
            0x7f80_0000,
        ],
        _ => &[
            0x0,
            0x8000_0000_0000_0000,
            0xffff_ffff_ffff_ffff,
            0x3ff8_0000_0000_0000,
            0x7fff_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
        ],
    }
}

/// Fills the block `ranges` of `buffer` with `pattern` on the device and holds the whole buffer
/// to the CPU's placement of the pattern.
fn check(bench: &mut Bench, name: &str, buffer: &Tensor, ranges: &[Range], pattern: u64) {
    let dtype = buffer.dtype();
    let label = format!("{dtype:?} {pattern:#x} {name}");
    let device = bench.upload(buffer);
    bench.run(|| {
        ops::call::<Fill>(Args {
            destination: window(&ops::operand(&device)?, ranges),
            bits: pattern,
        })?;
        Ok(())
    });
    let got = bench.download(&device);

    let size = operands::size(dtype);
    let filled = positions(buffer.dims(), ranges);
    let element = &pattern.to_le_bytes()[..size];
    let elements: Vec<u8> = filled
        .iter()
        .flat_map(|_| element.iter().copied())
        .collect();
    assert_same(&label, &got, &placed(buffer, &filled, &elements));
}

#[test]
fn every_pattern_fills_a_whole_tensor_of_every_element_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let moved = FLOATS.into_iter().chain(INTEGERS).chain([DType::F8E4M3]);
    for (seed, dtype) in moved.enumerate() {
        let length = 2 * 1024 + 9;
        let buffer = values(dtype, &[length], seed as u64);
        for &pattern in patterns(operands::size(dtype) * 8) {
            check(
                &mut bench,
                "a whole tensor",
                &buffer,
                &[(0, length, 1)],
                pattern,
            );
        }
    }
}

#[test]
fn a_block_is_filled_and_the_rest_left() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Blocks of a larger tensor, of rank 1 to 5, and a stepped run.
    let blocks: [(&str, &[usize], &[Range]); 8] = [
        ("a run inside a longer one", &[40], &[(7, 22, 1)]),
        ("every other element", &[40], &[(3, 19, 2)]),
        ("a block of rank 2", &[5, 9], &[(1, 3, 1), (2, 4, 1)]),
        ("whole rows of rank 2", &[5, 9], &[(1, 3, 1), (0, 9, 1)]),
        (
            "a block of rank 3",
            &[4, 6, 8],
            &[(1, 2, 1), (2, 3, 1), (3, 4, 1)],
        ),
        (
            "a block of rank 4",
            &[3, 5, 4, 6],
            &[(1, 2, 1), (0, 3, 1), (2, 2, 1), (3, 3, 1)],
        ),
        (
            "a block of rank 5",
            &[3, 4, 5, 3, 4],
            &[(0, 2, 1), (1, 2, 1), (2, 3, 1), (1, 2, 1), (2, 2, 1)],
        ),
        ("one element", &[3, 4], &[(1, 1, 1), (2, 1, 1)]),
    ];
    let types = [
        DType::BF16,
        DType::F32,
        DType::I64,
        DType::U8,
        DType::F64,
        DType::F8E4M3,
    ];
    for (seed, dtype) in types.into_iter().enumerate() {
        let pattern = patterns(operands::size(dtype) * 8)[3];
        for (name, shape, ranges) in blocks {
            let buffer = values(dtype, shape, seed as u64 + 50);
            check(&mut bench, name, &buffer, ranges, pattern);
        }
    }
}
