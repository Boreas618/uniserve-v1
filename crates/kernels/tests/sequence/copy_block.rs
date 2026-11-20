//! `copy_block`'s kernel on the device: a rank-four block between views of different strides,
//! placed inside a wider destination and permuted, element by element and a vector at a time,
//! against the elements it names, bit for bit.

#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::copy_block::{self, CopyBlock};

/// `dims` values that name their own position, as `dtype` on the CPU.
fn values(dims: &[usize], dtype: DType) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count).map(|index| (index % 1021) as f32).collect();
    Tensor::from_vec(data, dims, &nn::Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// A block placed at an offset of a wider destination, the source read transposed, element by
/// element and, where its rows are whole aligned vectors, a vector at a time.
#[test]
fn copy_block_places_and_permutes_a_block() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };

    for (block, wide, transposed) in [
        ([2, 3, 5, 7], false, true),
        ([2, 3, 4, 64], true, false),
        ([1, 2, 3, 2048], false, false),
    ] {
        let [b0, b1, b2, b3] = block;
        // The source as stored: transposed in its last two axes when asked, read back in the
        // block's order through its strides.
        let source = if transposed {
            values(&[b0, b1, b3, b2], DType::BF16)
                .transpose(2, 3)
                .unwrap()
        } else {
            values(&block, DType::BF16)
        };
        // The destination is a window of a wider buffer, the block at offset (0, 1, 2, 16) of it.
        let outer = [b0, b1 + 2, b2 + 4, b3 + 32];
        let destination = Tensor::zeros(outer.as_slice(), DType::BF16, &nn::Device::Cpu).unwrap();
        let expected = destination
            .slice_assign(
                &[0..b0, 1..1 + b1, 2..2 + b2, 16..16 + b3],
                &source.contiguous().unwrap(),
            )
            .unwrap();

        let strides = [
            (outer[1] * outer[2] * outer[3]) as i64,
            (outer[2] * outer[3]) as i64,
            outer[3] as i64,
            1,
        ];
        let offset = (outer[2] * outer[3] + 2 * outer[3] + 16) as u64;
        let stored = bench.upload(&destination);
        // The device source is stored as the CPU's is, transposed views read through their strides.
        let source = if transposed {
            bench
                .upload(&values(&[b0, b1, b3, b2], DType::BF16))
                .transpose(2, 3)
                .unwrap()
        } else {
            bench.upload(&source)
        };
        bench.run(|| {
            let base = ops::operand(&stored)?;
            let out = ops::Operand::new(
                base.offset_elements(offset),
                DType::BF16,
                &block.map(|extent| extent as u64),
            );
            Ok(ops::call::<CopyBlock>(copy_block::Args {
                source: ops::operand(&source)?,
                out,
                out_strides: &strides,
                wide,
            })?)
        });
        let copied = bench.download(&stored);

        assert_eq!(
            support::max_difference(&copied, &expected),
            0.0,
            "{block:?}, wide {wide}, transposed {transposed}"
        );
    }
}
