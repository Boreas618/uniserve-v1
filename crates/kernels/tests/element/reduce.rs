//! `reduce`'s kernel on the device: every function along every choice of axes, over short
//! reductions, reductions of several tiles and blocks of several hundred outputs, held to the
//! reduction evaluated on the host.
//!
//! A floating sum is held to the exact sum inside the bound of a sum of terms of either sign over
//! the reduction's class; an integer sum wraps at the element's own width and is compared
//! exactly, and so is every extremum, largest magnitude and index (the first of equal values
//! winning).

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::Tolerance;
use ops::reduce::{Args, Function, Reduce};
use support::Bench;
use support::operands::{
    self, FLOATS, INTEGERS, LAYOUTS, Layout, View, assert_close, assert_integers, assert_within,
    integers, real, reals, values, whole,
};

/// The functions every element type folds with.
const FUNCTIONS: [Function; 5] = [
    Function::Sum,
    Function::Min,
    Function::Max,
    Function::ArgMin,
    Function::ArgMax,
];

/// Runs `function` along `axes` of `view` of the contiguous `base` on the device and holds it to
/// the host's reduction.
fn check(
    bench: &mut Bench,
    function: Function,
    name: &str,
    base: &Tensor,
    view: View<'_>,
    axes: &[usize],
) {
    let dtype = base.dtype();
    let x = view(base).unwrap();
    let dims = x.dims().to_vec();
    let label = format!("{function} {dtype:?} {name} {dims:?} along {axes:?}");
    let folded: Vec<usize> = dims
        .iter()
        .enumerate()
        .map(|(axis, &extent)| if axes.contains(&axis) { 1 } else { extent })
        .collect();

    let device = bench.upload(base);
    let out = bench.run(|| {
        let out = ops::empty(folded.as_slice(), function.output(dtype))?;
        ops::call::<Reduce>(Args {
            x: ops::operand(&view(&device)?)?,
            out: ops::operand(&out)?,
            axes,
            function,
        })?;
        Ok(out)
    });
    let out = bench.download(&out);

    // Each output position's elements, in row-major order along the reduced axes.
    let outputs: usize = folded.iter().product();
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); outputs];
    let total: usize = dims.iter().product();
    for at in 0..total {
        let mut rest = at;
        let mut position = 0;
        let mut scale = 1;
        for axis in (0..dims.len()).rev() {
            let index = rest % dims[axis];
            rest /= dims[axis];
            if !axes.contains(&axis) {
                position += index * scale;
            }
            scale *= folded[axis];
        }
        groups[position].push(at);
    }
    let length = groups.first().map_or(0, Vec::len);

    if function.indexes() || !dtype.is_float() {
        let elements = if dtype.is_float() {
            Vec::new()
        } else {
            whole(&x)
        };
        let reals = if dtype.is_float() {
            real(&x)
        } else {
            Vec::new()
        };
        let value = |at: usize| -> f64 {
            if dtype.is_float() {
                reals[at]
            } else {
                elements[at] as f64
            }
        };
        let expected: Vec<i64> = groups
            .iter()
            .map(|group| match function {
                Function::Sum => {
                    let sum: i128 = group.iter().map(|&at| i128::from(elements[at])).sum();
                    wrapped(sum, dtype)
                }
                Function::Min => group.iter().map(|&at| elements[at]).min().unwrap(),
                Function::Max => group.iter().map(|&at| elements[at]).max().unwrap(),
                Function::ArgMin | Function::ArgMax => {
                    let mut best = 0;
                    for (index, &at) in group.iter().enumerate() {
                        let better = if function == Function::ArgMin {
                            value(at) < value(group[best])
                        } else {
                            value(at) > value(group[best])
                        };
                        if better {
                            best = index;
                        }
                    }
                    best as i64
                }
                Function::AbsMax => unreachable!("a largest magnitude is of a floating type"),
            })
            .collect();
        assert_integers(&label, &out, &expected);
        return;
    }

    let elements = real(&x);
    let expected: Vec<f64> = groups
        .iter()
        .map(|group| {
            let values = group.iter().map(|&at| elements[at]);
            match function {
                Function::Sum => values.sum(),
                Function::Min => values.fold(f64::INFINITY, f64::min),
                Function::Max => values.fold(f64::NEG_INFINITY, f64::max),
                _ => values.fold(0.0_f64, |best, value| best.max(value.abs())),
            }
        })
        .collect();
    if function == Function::Sum {
        // A sum's error is bounded relative to the sum of its terms' magnitudes (Higham, Accuracy
        // and Stability of Numerical Algorithms, §4.2), by `γ` of the reduction's class for each
        // of the two orders, and one rounding into the element type.
        let magnitudes: Vec<f64> = groups
            .iter()
            .map(|group| group.iter().map(|&at| elements[at].abs()).sum())
            .collect();
        let bound = operands::rounding(length.max(1).next_power_of_two() as u64, dtype);
        assert_within(&label, &out, &expected, Some(&magnitudes), bound);
    } else {
        assert_close(&label, &out, &expected, Tolerance::exact());
    }
}

/// `value` wrapped into the integer type `dtype`.
fn wrapped(value: i128, dtype: DType) -> i64 {
    let width = operands::width(dtype);
    let low = (value as u128) & ((1_u128 << width) - 1);
    if operands::signed(dtype) && low >> (width - 1) == 1 {
        (low as i128 - (1_i128 << width)) as i64
    } else {
        low as i64
    }
}

/// The contiguous tensor itself.
fn itself(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.clone())
}

#[test]
fn every_function_folds_a_short_reduction_and_several_tiles() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in FLOATS.into_iter().chain(INTEGERS) {
        for (seed, function) in FUNCTIONS.into_iter().enumerate() {
            let seed = seed as u64;
            let short = values(dtype, &[37, 5], seed);
            let long = values(dtype, &[3, 2 * 1024 + 22], seed + 10);
            check(
                &mut bench,
                function,
                "shorter than a tile",
                &short,
                &itself,
                &[1],
            );
            check(&mut bench, function, "several tiles", &long, &itself, &[1]);
        }
    }
}

#[test]
fn the_largest_magnitude_of_a_floating_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for (seed, dtype) in FLOATS.into_iter().enumerate() {
        let seed = seed as u64;
        let short = values(dtype, &[37, 5], seed + 60);
        let long = values(dtype, &[3, 2 * 1024 + 22], seed + 70);
        let wide = values(dtype, &[300, 3], seed + 80);
        let edges = reals(
            &[f64::NEG_INFINITY, 1.0, 0.0, 2.0, -3.0, 2.0, 1.0, -0.5],
            &[2, 4],
            dtype,
        );
        check(
            &mut bench,
            Function::AbsMax,
            "shorter than a tile",
            &short,
            &itself,
            &[1],
        );
        check(
            &mut bench,
            Function::AbsMax,
            "several tiles",
            &long,
            &itself,
            &[1],
        );
        check(
            &mut bench,
            Function::AbsMax,
            "a wide block",
            &wide,
            &itself,
            &[1],
        );
        check(
            &mut bench,
            Function::AbsMax,
            "infinities",
            &edges,
            &itself,
            &[1],
        );
    }
}

#[test]
fn a_program_folds_several_hundred_outputs() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // The outputs adjacent in memory and the reduced elements a row apart, then the reduced
    // elements adjacent.
    for dtype in [DType::F32, DType::F64, DType::BF16, DType::I32] {
        for (seed, function) in FUNCTIONS.into_iter().enumerate() {
            let seed = seed as u64;
            let apart = values(dtype, &[2, 300], seed + 40);
            let adjacent = values(dtype, &[300, 3], seed + 50);
            check(
                &mut bench,
                function,
                "outputs adjacent",
                &apart,
                &itself,
                &[0],
            );
            check(
                &mut bench,
                function,
                "reductions adjacent",
                &adjacent,
                &itself,
                &[1],
            );
        }
    }
}

#[test]
fn every_choice_of_axes_of_a_rank_4_input() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let choices: [&[usize]; 9] = [
        &[3],
        &[0],
        &[1],
        &[2, 3],
        &[0, 1],
        &[0, 3],
        &[1, 2],
        &[3, 0],
        &[0, 1, 2, 3],
    ];
    for dtype in [DType::F32, DType::BF16, DType::I32] {
        let x = values(dtype, &[2, 3, 4, 5], 20);
        for axes in choices {
            for function in [Function::Sum, Function::Min, Function::Max] {
                check(&mut bench, function, "rank 4", &x, &itself, axes);
            }
        }
        for axis in 0..4 {
            for function in [Function::ArgMin, Function::ArgMax] {
                check(&mut bench, function, "rank 4", &x, &itself, &[axis]);
            }
        }
    }
}

#[test]
fn every_layout_is_reduced() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in [DType::F32, DType::I64, DType::BF16] {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            let base = values(dtype, shape, 30 + seed);
            let rank = view(&base).unwrap().rank();
            let every: Vec<usize> = (0..rank).collect();
            let reductions: [(Function, &[usize]); 6] = [
                (Function::Sum, &[rank - 1]),
                (Function::Max, &[0]),
                (Function::Min, &every),
                (Function::Sum, &every),
                (Function::ArgMax, &[rank - 1]),
                (Function::ArgMin, &[0]),
            ];
            for (function, axes) in reductions {
                check(&mut bench, function, name, &base, &view, axes);
            }
            if dtype == DType::BF16 {
                check(
                    &mut bench,
                    Function::AbsMax,
                    name,
                    &base,
                    &view,
                    &[rank - 1],
                );
                check(&mut bench, Function::AbsMax, name, &base, &view, &every);
            }
        }
    }
}

#[test]
fn the_first_of_equal_values_wins() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Within one tile, down a column, and across two tiles.
    let mut across = vec![0_i64; 1024 + 40];
    across[10] = 7;
    across[1024 + 5] = 7;
    for dtype in [DType::F32, DType::I32, DType::U8] {
        let within = integers(&[1, 3, 3, 1, 2, 2, 2, 2, 0, 5, 0, 5], &[3, 4], dtype);
        let other: Vec<i64> = if dtype == DType::U8 {
            across.clone()
        } else {
            across.iter().map(|value| -value).collect()
        };
        let both: Vec<i64> = across.iter().chain(&other).copied().collect();
        let spread = integers(&both, &[2, across.len()], dtype);
        for function in [
            Function::ArgMin,
            Function::ArgMax,
            Function::Min,
            Function::Max,
        ] {
            check(
                &mut bench,
                function,
                "ties within a tile",
                &within,
                &itself,
                &[1],
            );
            check(
                &mut bench,
                function,
                "ties across tiles",
                &spread,
                &itself,
                &[1],
            );
            check(
                &mut bench,
                function,
                "ties down a column",
                &within,
                &itself,
                &[0],
            );
        }
    }
}

#[test]
fn an_infinity_is_an_element_like_any_other() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // And a row of one value returns its first index.
    let (inf, ninf) = (f64::INFINITY, f64::NEG_INFINITY);
    let edges = [
        ninf, ninf, ninf, ninf, 1.0, inf, inf, 0.0, -2.0, ninf, 3.0, 3.0,
    ];
    for dtype in FLOATS {
        let x = reals(&edges, &[3, 4], dtype);
        for function in [
            Function::Min,
            Function::Max,
            Function::ArgMin,
            Function::ArgMax,
        ] {
            check(&mut bench, function, "infinities", &x, &itself, &[1]);
        }
    }
}

#[test]
fn an_integer_sum_wraps_and_a_sum_over_no_element_is_zero() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // The value summed nine times passes the element's range.
    let wrapping = [
        (DType::U8, 200),
        (DType::I16, 30000),
        (DType::I32, 1 << 30),
        (DType::U32, 1 << 31),
        (DType::I64, 1 << 62),
    ];
    for (dtype, fill) in wrapping {
        let x = integers(&[fill; 27], &[3, 9], dtype);
        check(
            &mut bench,
            Function::Sum,
            "a sum that wraps",
            &x,
            &itself,
            &[1],
        );
    }

    for dtype in [DType::F32, DType::BF16, DType::I64] {
        check(
            &mut bench,
            Function::Sum,
            "no element",
            &values(dtype, &[4, 0], 1),
            &itself,
            &[1],
        );
        check(
            &mut bench,
            Function::Sum,
            "no element",
            &values(dtype, &[3, 0, 5], 2),
            &itself,
            &[1],
        );
    }
}
