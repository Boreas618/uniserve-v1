//! `index`'s kernels on the device: the five backend primitives a gather and a scatter serve,
//! compared bit for bit with the operator's statement evaluated on the host.
//!
//! - **`gather`** (an index per destination element) and **`index_select`** (an index vector,
//!   repeated off the axis by a zero stride);
//! - **`scatter_set`**, **`scatter_add_set`** and **`index_add`**, traversed along the axis in
//!   order, so **a repeated index** leaves the last source for a set and adds every source for an
//!   add, in axis order, each addition rounded once into the element type;
//! - **an index of its type's largest value**, which names no element: a gather stores zero for
//!   it and a scatter skips it;
//! - **every element type and every index type**, along the first, a middle and the last axis of
//!   operands of rank 1 to 5, with a permuted or stepped source, permuted indices, columns that
//!   span several programs, and a destination that stays as it was wherever no index names it;
//! - **an FP8 (`f8e4m3`) tensor** gathered and set as the bytes its elements are.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Device, Tensor};
use ops::index::{Args, Function, Index};
use support::Bench;
use support::operands::{
    self, Draw, FLOATS, INTEGERS, View, assert_same, bits, integers, real, reals, values, whole,
};

/// The shapes a case indexes: the source's shape, the axis, and the other side's extent along it.
const SHAPES: [(&[usize], usize, usize); 7] = [
    (&[23], 0, 9),
    (&[6, 7], 0, 11),
    (&[6, 7], 1, 4),
    (&[3, 5, 4], 1, 6),
    (&[2, 3, 4, 5], 2, 7),
    (&[2, 3, 2, 3, 4], 4, 5),
    (&[3, 2 * 1024 + 9], 0, 4),
];

/// The index types.
const INDICES: [DType; 3] = [DType::U8, DType::U32, DType::I64];

/// The index that names no element, by the indices' type: its largest value.
fn absent(dtype: DType) -> i64 {
    match dtype {
        DType::U8 => i64::from(u8::MAX),
        DType::U32 => i64::from(u32::MAX),
        _ => i64::MAX,
    }
}

/// Indices below `extent`, repeated where the shape allows, with one in eight absent.
fn positions(dtype: DType, shape: &[usize], seed: u64, extent: usize) -> Tensor {
    let mut draw = Draw::new(seed);
    let count: usize = shape.iter().product();
    let drawn: Vec<i64> = (0..count)
        .map(|_| {
            if draw.next().is_multiple_of(8) {
                absent(dtype)
            } else {
                (draw.next() % extent as u64) as i64
            }
        })
        .collect();
    integers(&drawn, shape, dtype)
}

/// `shape` with `other` elements along `axis`.
fn traversed(shape: &[usize], axis: usize, other: usize) -> Vec<usize> {
    let mut traversed = shape.to_vec();
    traversed[axis] = other;
    traversed
}

/// The row-major multi-index of element `at` of a tensor of `dims`.
fn unravel(mut at: usize, dims: &[usize]) -> Vec<usize> {
    let mut index = vec![0; dims.len()];
    for axis in (0..dims.len()).rev() {
        index[axis] = at % dims[axis];
        at /= dims[axis];
    }
    index
}

/// The row-major position of the multi-index `index` in a tensor of `dims`.
fn ravel(index: &[usize], dims: &[usize]) -> usize {
    index
        .iter()
        .zip(dims)
        .fold(0, |position, (&at, &extent)| position * extent + at)
}

/// The contiguous tensor itself.
fn itself(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.clone())
}

/// Runs `function` on the device over the views of `source` and `indices` into a copy of
/// `destination` (the contiguous output of a gather), and returns what the destination holds.
fn launched(
    bench: &mut Bench,
    function: Function,
    (source, source_view): (&Tensor, View<'_>),
    (indices, indices_view): (&Tensor, View<'_>),
    destination: &Tensor,
    axis: usize,
) -> Tensor {
    let source = bench.upload(source);
    let indices = bench.upload(indices);
    let destination = bench.upload(destination);
    bench.run(|| {
        ops::call::<Index>(Args {
            source: ops::operand(&source_view(&source)?)?,
            indices: ops::operand(&indices_view(&indices)?)?,
            destination: ops::operand(&destination)?,
            axis,
            function,
        })?;
        Ok(())
    });
    bench.download(&destination)
}

/// A gather held to the host's, with zero wherever the index names no element.
fn check_gather(
    bench: &mut Bench,
    name: &str,
    source: (&Tensor, View<'_>),
    indices: (&Tensor, View<'_>),
    axis: usize,
) {
    let (x, chosen) = (
        (source.1)(source.0).unwrap(),
        (indices.1)(indices.0).unwrap(),
    );
    let dtype = x.dtype();
    let label = format!(
        "gather {dtype:?} by {:?} {name} axis {axis} {:?}",
        chosen.dtype(),
        chosen.dims()
    );
    let destination = values(dtype, chosen.dims(), 999);
    let got = launched(bench, Function::Gather, source, indices, &destination, axis);

    let size = operands::size(dtype);
    let (from, picks) = (bits(&x), whole(&chosen));
    let missing = absent(chosen.dtype());
    let mut expected = vec![0_u8; picks.len() * size];
    for (at, &pick) in picks.iter().enumerate() {
        if pick == missing {
            continue;
        }
        let mut index = unravel(at, chosen.dims());
        index[axis] = pick as usize;
        let position = ravel(&index, x.dims());
        expected[at * size..(at + 1) * size]
            .copy_from_slice(&from[position * size..(position + 1) * size]);
    }
    let expected = Tensor::from_raw_buffer(&expected, dtype, chosen.dims(), &Device::Cpu).unwrap();
    assert_same(&label, &got, &expected);
}

/// `held + value` in the operator's arithmetic: one addition in the computing type, rounded once
/// into the element type, an integer wrapping at its width.
fn added(dtype: DType, held: &[u8], value: &[u8]) -> Vec<u8> {
    let element = |bytes: &[u8]| Tensor::from_raw_buffer(bytes, dtype, &[1], &Device::Cpu).unwrap();
    let (held, value) = (element(held), element(value));
    let total = match dtype {
        DType::F16 | DType::BF16 | DType::F32 => {
            let sum = real(&held)[0] as f32 + real(&value)[0] as f32;
            reals(&[f64::from(sum)], &[1], dtype)
        }
        DType::F64 => reals(&[real(&held)[0] + real(&value)[0]], &[1], dtype),
        _ => integers(
            &[whole(&held)[0].wrapping_add(whole(&value)[0])],
            &[1],
            dtype,
        ),
    };
    bits(&total)
}

/// A scatter held to the operator's statement, traversed along the axis in order.
fn check_scatter(
    bench: &mut Bench,
    function: Function,
    name: &str,
    source: (&Tensor, View<'_>),
    indices: (&Tensor, View<'_>),
    destination: &Tensor,
    axis: usize,
) {
    let (x, chosen) = (
        (source.1)(source.0).unwrap(),
        (indices.1)(indices.0).unwrap(),
    );
    let dtype = x.dtype();
    let label = format!(
        "{function} {dtype:?} by {:?} {name} axis {axis} {:?} into {:?}",
        chosen.dtype(),
        x.dims(),
        destination.dims()
    );
    let got = launched(bench, function, source, indices, destination, axis);

    let size = operands::size(dtype);
    let (from, picks) = (bits(&x), whole(&chosen));
    let missing = absent(chosen.dtype());
    let mut expected = bits(destination);
    // Row-major order visits the axis in order within each column, which is the order the
    // operator states; the columns never share a destination element.
    for (at, &pick) in picks.iter().enumerate() {
        if pick == missing {
            continue;
        }
        let mut index = unravel(at, x.dims());
        index[axis] = pick as usize;
        let position = ravel(&index, destination.dims());
        let target = position * size..(position + 1) * size;
        let value = &from[at * size..(at + 1) * size];
        let stored = if function == Function::ScatterAdd {
            added(dtype, &expected[target.clone()], value)
        } else {
            value.to_vec()
        };
        expected[target].copy_from_slice(&stored);
    }
    let expected =
        Tensor::from_raw_buffer(&expected, dtype, destination.dims(), &Device::Cpu).unwrap();
    assert_same(&label, &got, &expected);
}

/// An index vector along `axis` repeated off it to `shape`: a zero stride off the axis.
fn repeated(shape: Vec<usize>, axis: usize) -> impl Fn(&Tensor) -> nn::Result<Tensor> {
    move |vector| {
        let mut lifted = vec![1; shape.len()];
        lifted[axis] = shape[axis];
        Ok(vector.reshape(lifted)?.broadcast_as(shape.as_slice())?)
    }
}

/// A view of a tensor drawn with its axes reversed in memory: the reversal of the reversed shape.
fn reversed(tensor: &Tensor) -> nn::Result<Tensor> {
    let order: Vec<usize> = (0..tensor.rank()).rev().collect();
    Ok(tensor.permute(order)?)
}

/// `shape` with its axes reversed: the shape a reversed view of it is drawn in.
fn reversal(shape: &[usize]) -> Vec<usize> {
    shape.iter().rev().copied().collect()
}

#[test]
fn every_primitive_on_every_element_and_index_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (seed, &(shape, axis, other)) in SHAPES.iter().enumerate() {
        let wide = traversed(shape, axis, other);
        for (offset, dtype) in FLOATS.into_iter().chain(INTEGERS).enumerate() {
            let index_type = INDICES[(seed + offset) % INDICES.len()];
            let base = (100 * seed + offset) as u64;
            let source = values(dtype, shape, base);

            // `gather`: an index per destination element.
            let chosen = positions(index_type, &wide, base, shape[axis]);
            check_gather(
                &mut bench,
                "contiguous",
                (&source, &itself),
                (&chosen, &itself),
                axis,
            );
            // `index_select`: an index vector, repeated off the axis.
            let vector = positions(index_type, &[other], base + 1, shape[axis]);
            let spread = repeated(wide.clone(), axis);
            check_gather(
                &mut bench,
                "an index vector",
                (&source, &itself),
                (&vector, &spread),
                axis,
            );

            // `scatter_set` and `scatter_add_set`: an index per source element, into a longer
            // axis.
            for function in [Function::ScatterSet, Function::ScatterAdd] {
                let destination = values(dtype, &wide, base + 2);
                let chosen = positions(index_type, shape, base + 3, other);
                check_scatter(
                    &mut bench,
                    function,
                    "contiguous",
                    (&source, &itself),
                    (&chosen, &itself),
                    &destination,
                    axis,
                );
            }
            // `index_add`: an index vector along the source's axis, repeated off it.
            let destination = values(dtype, &wide, base + 4);
            let vector = positions(index_type, &[shape[axis]], base + 5, other);
            let spread = repeated(shape.to_vec(), axis);
            check_scatter(
                &mut bench,
                Function::ScatterAdd,
                "an index vector",
                (&source, &itself),
                (&vector, &spread),
                &destination,
                axis,
            );
        }
    }
}

#[test]
fn an_element_that_only_moves_is_gathered_and_set_as_its_bytes() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let dtype = DType::F8E4M3;
    for (seed, &(shape, axis, other)) in SHAPES.iter().enumerate() {
        let wide = traversed(shape, axis, other);
        let index_type = INDICES[seed % INDICES.len()];
        let base = 500 + 10 * seed as u64;
        let source = values(dtype, shape, base);

        let chosen = positions(index_type, &wide, base + 1, shape[axis]);
        check_gather(
            &mut bench,
            "contiguous",
            (&source, &itself),
            (&chosen, &itself),
            axis,
        );
        let vector = positions(index_type, &[other], base + 2, shape[axis]);
        let spread = repeated(wide.clone(), axis);
        check_gather(
            &mut bench,
            "an index vector",
            (&source, &itself),
            (&vector, &spread),
            axis,
        );
        let drawn = values(dtype, &reversal(shape), base + 3);
        check_gather(
            &mut bench,
            "reversed in memory",
            (&drawn, &reversed),
            (&chosen, &itself),
            axis,
        );

        let destination = values(dtype, &wide, base + 4);
        let chosen = positions(index_type, shape, base + 5, other);
        check_scatter(
            &mut bench,
            Function::ScatterSet,
            "contiguous",
            (&source, &itself),
            (&chosen, &itself),
            &destination,
            axis,
        );
    }
}

#[test]
fn strided_operands_are_traversed() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A source and indices whose axes lie reversed in memory, and a stepped source.
    for (dtype, index_type) in [
        (DType::BF16, DType::U32),
        (DType::F32, DType::I64),
        (DType::I32, DType::U8),
    ] {
        for seed in 0..5_u64 {
            let (shape, axis, other) = SHAPES[seed as usize + 1];
            let wide = traversed(shape, axis, other);
            let source = values(dtype, &reversal(shape), 700 + seed);
            let chosen = positions(index_type, &reversal(&wide), 710 + seed, shape[axis]);
            check_gather(
                &mut bench,
                "reversed in memory",
                (&source, &reversed),
                (&chosen, &reversed),
                axis,
            );

            // Every other element along every axis, from the second.
            let doubled: Vec<usize> = shape.iter().map(|extent| 2 * extent).collect();
            let stepped_source = values(dtype, &doubled, 720 + seed);
            let stepped = |tensor: &Tensor| -> nn::Result<Tensor> {
                // Each axis of `2·e` elements split into `[e, 2]`, then the second of each pair.
                let split: Vec<usize> = tensor
                    .dims()
                    .iter()
                    .flat_map(|&extent| [extent / 2, 2])
                    .collect();
                let mut view = tensor.reshape(split)?;
                for axis in (0..tensor.rank()).rev() {
                    view = view.narrow(2 * axis + 1, 1, 1)?.squeeze(2 * axis + 1)?;
                }
                Ok(view)
            };
            check_gather(
                &mut bench,
                "stepped",
                (&stepped_source, &stepped),
                (&chosen, &reversed),
                axis,
            );

            for function in [Function::ScatterSet, Function::ScatterAdd] {
                let destination = values(dtype, &wide, 730 + seed);
                let chosen = positions(index_type, &reversal(shape), 740 + seed, other);
                check_scatter(
                    &mut bench,
                    function,
                    "reversed in memory",
                    (&source, &reversed),
                    (&chosen, &reversed),
                    &destination,
                    axis,
                );
            }
        }
    }
}

#[test]
fn one_index_repeated_along_the_whole_axis() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A set leaves the last source, an add sums them all.
    for dtype in [
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::I16,
        DType::U8,
    ] {
        let source = values(dtype, &[40, 3], 800);
        let destination = values(dtype, &[5, 3], 801);
        let chosen = integers(&[2; 120], &[40, 3], DType::U32);
        for function in [Function::ScatterSet, Function::ScatterAdd] {
            check_scatter(
                &mut bench,
                function,
                "one index repeated",
                (&source, &itself),
                (&chosen, &itself),
                &destination,
                0,
            );
        }
    }
}
