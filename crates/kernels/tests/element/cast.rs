//! `cast`'s kernel on the device, for every ordered pair of element types: the conversion the
//! operator states, held to the exact value.
//!
//! - **into an integer from an integer** the low bits are kept; the inputs reach past the
//!   target's range on both sides, so a conversion that saturated would differ;
//! - **into an integer from a float** the value truncates toward zero; the inputs carry fractions
//!   of both signs (non-negative for an unsigned target, whose range a negative value leaves);
//! - **into a float** the value rounds to nearest even: the output is held to the exact value
//!   inside one rounding into the target, which is equality wherever the target holds every value
//!   of the source.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::Tolerance;
use support::Bench;
use support::operands::{
    self, Draw, FLOATS, INTEGERS, LAYOUTS, Layout, View, assert_close, assert_integers, integers,
    real, reals, whole,
};

/// The bits a value of each type is exact to: an integer's value bits, a float's significand.
fn precision(dtype: DType) -> u32 {
    match dtype {
        DType::U8 | DType::BF16 => 8,
        DType::F16 => 11,
        DType::I16 => 15,
        DType::F32 => 24,
        DType::I32 => 31,
        DType::U32 => 32,
        DType::F64 => 53,
        _ => 63,
    }
}

/// Whether `target` holds every value of `source`, so that the conversion rounds nothing.
///
/// An integer target keeps the low bits or truncates. A float target is exact for an integer that
/// fits its significand, and for a narrower float when the target is FP32 or FP64: a
/// half-precision target has a narrower exponent range than BF16 and a narrower significand than
/// F16, so neither holds the other.
fn holds(source: DType, target: DType) -> bool {
    if !target.is_float() {
        return true;
    }
    let wide = matches!(target, DType::F32 | DType::F64);
    precision(source) <= precision(target) && (wide || !source.is_float())
}

/// The range integer inputs are drawn from: past every narrower type's range, and exact in `f64`.
fn range(dtype: DType) -> (i64, i64) {
    match dtype {
        DType::U8 => (0, 255),
        DType::U32 => (0, (1 << 32) - 1),
        DType::I16 => (-(1 << 15), (1 << 15) - 1),
        DType::I32 => (-(1 << 31), (1 << 31) - 1),
        _ => (-(1 << 40), (1 << 40) - 1),
    }
}

/// A contiguous input of `source` elements whose conversion to `target` is defined.
fn inputs(source: DType, shape: &[usize], seed: u64, target: DType) -> Tensor {
    let count: usize = shape.iter().product();
    let mut draw = Draw::new(seed);
    if !source.is_float() {
        let (low, high) = range(source);
        let drawn: Vec<i64> = (0..count).map(|_| draw.between(low, high)).collect();
        return integers(&drawn, shape, source);
    }

    // A negative value has no unsigned counterpart: the conversion leaves it unspecified.
    let unsigned = matches!(target, DType::U8 | DType::U32);
    let drawn: Vec<f64> = (0..count)
        .map(|_| {
            let value = draw.normal() * 30.0;
            if unsigned { value.abs() } else { value }
        })
        .collect();
    reals(&drawn, shape, source)
}

/// One conversion of the view `view` of the contiguous `base` into `target`, held to the stated
/// conversion.
fn check(bench: &mut Bench, target: DType, name: &str, base: &Tensor, view: View<'_>) {
    let source = base.dtype();
    let label = format!("{source:?} to {target:?} {name}");
    let device = bench.upload(base);
    let out = bench.run(|| Ok(view(&device)?.to_dtype(target)?));
    let out = bench.download(&out);
    assert_eq!(out.dtype(), target, "{label}");

    let x = view(base).unwrap();
    if target.is_float() {
        let bound = if holds(source, target) {
            Tolerance::exact()
        } else {
            operands::rounding(1, target)
        };
        assert_close(&label, &out, &real(&x), bound);
    } else if source.is_float() {
        let expected: Vec<i64> = real(&x)
            .into_iter()
            .map(|value| value.trunc() as i64)
            .collect();
        assert_integers(&label, &out, &expected);
    } else {
        // The low bits, as the CPU's own conversion keeps them.
        let expected = whole(&x.to_dtype(target).unwrap());
        assert_integers(&label, &out, &expected);
    }
}

/// The contiguous tensor itself.
fn itself(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.clone())
}

#[test]
fn every_pair_of_element_types_is_converted_as_the_operator_states() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let types: Vec<DType> = FLOATS.into_iter().chain(INTEGERS).collect();
    let mut seed = 0;
    for &source in &types {
        for &target in &types {
            if source == target {
                continue;
            }
            seed += 1;
            let contiguous = inputs(source, &[5, 7], seed, target);
            check(&mut bench, target, "contiguous", &contiguous, &itself);
            let spread = inputs(source, &[3, 4, 5], seed + 500, target);
            check(&mut bench, target, "permuted", &spread, &|t| {
                Ok(t.permute((2, 0, 1))?)
            });
        }
    }
}

#[test]
fn a_fraction_truncates_toward_zero() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A fraction of either sign truncates toward zero, and a half does not round up.
    let fractions = [
        0.0, 0.5, -0.5, 0.99, -0.99, 1.5, -1.5, 2.5, -2.5, 127.75, -127.75,
    ];
    for source in FLOATS {
        let x = reals(&fractions, &[fractions.len()], source);
        for target in [DType::I16, DType::I32, DType::I64] {
            check(&mut bench, target, "fractions", &x, &itself);
        }
    }
}

#[test]
fn every_layout_is_converted() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A narrowing, a rounding of an integer, a truncation and a widening.
    let pairs = [
        (DType::F32, DType::BF16),
        (DType::I64, DType::F32),
        (DType::BF16, DType::I32),
        (DType::U8, DType::F64),
    ];
    for (source, target) in pairs {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            let base = inputs(source, shape, 41 + seed, target);
            check(&mut bench, target, name, &base, &view);
        }
    }
}
