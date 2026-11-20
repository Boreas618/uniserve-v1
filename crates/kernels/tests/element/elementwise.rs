//! The elementwise primitives' kernels on the device: every function of `elementwise_unary` and
//! `elementwise_binary` against its formula, and `elementwise_where` against the CPU's selection
//! bit for bit, over contiguous, permuted, stepped and broadcast operands.
//!
//! A floating result is held to the exact value in `f64` inside the bound of the roundings its
//! formula performs (`support::operands`); an integer result wraps as its element type does and
//! is compared exactly, and a selection, which moves one of its values, is compared bit for bit.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]

use crate::support;

use nn::{DType, Tensor};
use ops::Tolerance;
use ops::tolerance::{VALUE_ENVELOPE, accumulate, underflow, unit_roundoff};
use support::Bench;
use support::operands::{
    self, FLOATS, INTEGERS, LAYOUTS, Layout, View, assert_close, assert_integers, assert_same,
    integers, real, reals, values, whole,
};

/// Runs `compute` on device copies of `inputs` and returns its result on the CPU.
fn launched(
    bench: &mut Bench,
    inputs: &[&Tensor],
    compute: impl Fn(&[Tensor]) -> nn::Result<Tensor>,
) -> Tensor {
    let device: Vec<Tensor> = inputs.iter().map(|input| bench.upload(input)).collect();
    let out = bench.run(|| compute(&device));
    bench.download(&out)
}

// ----- elementwise_unary -----

/// Every unary function with the rounded operations its formula performs before the result is
/// stored: none for a function whose result is one of the element type's own values.
const UNARY: [(&str, u64); 23] = [
    ("exp", 1),
    ("log", 1),
    ("sin", 1),
    ("cos", 1),
    ("tanh", 1),
    ("neg", 0),
    ("recip", 1),
    ("sqr", 1),
    ("sqrt", 1),
    ("abs", 0),
    // The square, its two products and the sum that form the argument, then the scale, the
    // exponential, the sum with one and the quotient.
    ("gelu", 8),
    // The rounded constant `√½` and the scaled argument, the complementary error function and
    // the product.
    ("gelu_erf", 4),
    ("erf", 1),
    ("relu", 0),
    // The exponential, the sum with one and the quotient.
    ("silu", 3),
    ("sigmoid", 3),
    ("ceil", 0),
    ("floor", 0),
    ("round", 0),
    ("sign", 0),
    // The product and the sum.
    ("affine", 2),
    ("powf", 1),
    // The exponential, the difference from one and the product with the scalar.
    ("elu", 3),
];

/// The functions closed over the integers.
const INTEGRAL: [&str; 9] = [
    "neg", "sqr", "abs", "relu", "ceil", "floor", "round", "sign", "affine",
];

/// The scalars of the three functions that take them.
fn scalars(function: &str) -> (f64, f64) {
    match function {
        "affine" => (1.5, -0.25),
        "powf" => (2.5, 0.0),
        "elu" => (0.75, 0.0),
        _ => (0.0, 0.0),
    }
}

/// The integer scalars of `affine`: a factor and an addend every integer type holds.
const INTEGER_SCALARS: (f64, f64) = (3.0, 5.0);

/// Values where a formula is decided, all exact in every floating element type: a half
/// (`round`), a signed zero and both signs (`sign`, `relu`, `abs`), the two ends of a saturating
/// activation, and the neighbourhood of zero where `elu`'s difference cancels.
const EDGES: [f64; 22] = [
    0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.25, -0.25, 0.75, -0.75, 1.0, -1.0, 3.0, -3.0,
    6.0, -6.0, 0.0078125, -0.0078125, 40.0, -40.0,
];

/// `erfc`'s condition number `2z² + 1` where the exact GELU, about `exp(−z²)/√(2π)`, reaches the
/// type's smallest normal value, rounded up.
fn erfc_condition(dtype: DType) -> u64 {
    let normal = underflow(dtype) / (2.0 * unit_roundoff(dtype));
    let squared = -((2.0 * std::f64::consts::PI).sqrt() * normal).ln();
    (2.0 * squared + 1.0).ceil() as u64
}

/// The bound of a unary function on a floating element type.
fn unary_bound(function: &str, roundings: u64, dtype: DType) -> Tolerance {
    if roundings == 0 {
        return Tolerance::exact();
    }
    match function {
        // A product and a sum of either sign: the sum may cancel below its two terms.
        "affine" => operands::dot(roundings, dtype),
        // The argument's two roundings reach the result scaled by `erfc`'s condition number,
        // and the function's own last place and the product add one each.
        "gelu_erf" => operands::rounding(2 * erfc_condition(dtype) + 2, dtype),
        // A difference that meets a one of the other sign keeps the transcendental's last place
        // as an absolute error, scaled by at most the value envelope.
        "gelu" | "elu" => operands::rounding(roundings, dtype)
            .with_atol(2.0 * VALUE_ENVELOPE * unit_roundoff(accumulate(dtype)) as f32),
        _ => operands::rounding(roundings, dtype),
    }
}

/// The scaled complementary error function `erfcx(z) = exp(z²)·erfc(z)` for `z ≥ 3.5`, by its
/// continued fraction `1 / (√π·(z + (1/2)/(z + 1/(z + (3/2)/(z + …)))))`, which two hundred terms
/// bring to `f64`'s last place there.
fn erfcx(z: f64) -> f64 {
    let mut tail = z;
    for term in (1..=200).rev() {
        tail = z + f64::from(term) / 2.0 / tail;
    }
    1.0 / (std::f64::consts::PI.sqrt() * tail)
}

/// `x·Φ(x) = 0.5·x·erfc(−x/√2)`, relative to its own result down to `f64`'s subnormals.
///
/// Below `−5` the tail `−exp(ln(−0.5·x·erfcx(z)) − z²)`, `z = −x/√2`, rounds a subnormal result
/// once, where `erfc` itself loses the digits of a result below `f64`'s smallest normal value.
fn exact_gelu(x: f64) -> f64 {
    let z = -x / std::f64::consts::SQRT_2;
    if x < -5.0 {
        -((-0.5 * x * erfcx(z)).ln() - 0.5 * x * x).exp()
    } else {
        0.5 * x * libm::erfc(z)
    }
}

/// `f(x)` in `f64`: the formulas of `crates/ops/src/elementwise.rs`.
fn formula(function: &str, x: f64, (a, b): (f64, f64)) -> f64 {
    let logistic = |value: f64| 1.0 / (1.0 + (-value).exp());
    match function {
        "exp" => x.exp(),
        "log" => x.ln(),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tanh" => x.tanh(),
        "neg" => -x,
        "recip" => 1.0 / x,
        "sqr" => x * x,
        "sqrt" => x.sqrt(),
        "abs" => x.abs(),
        // `0.5·(1 + tanh(u))` is the logistic of `2u`: the sum is taken whole.
        "gelu" => x * logistic((8.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x)),
        "gelu_erf" => exact_gelu(x),
        "erf" => libm::erf(x),
        "relu" => x.max(0.0),
        "silu" => x * logistic(x),
        "sigmoid" => logistic(x),
        "ceil" => x.ceil(),
        "floor" => x.floor(),
        // The nearest integer, a half away from zero.
        "round" => x.round(),
        "sign" => f64::from(u8::from(x > 0.0)) - f64::from(u8::from(x < 0.0)),
        "affine" => x * a + b,
        "powf" => x.powf(a),
        "elu" => {
            if x > 0.0 {
                x
            } else {
                x.exp_m1() * a
            }
        }
        other => panic!("no unary function {other}"),
    }
}

/// `value` wrapped into the integer type `dtype`: its low bits, sign-extended where the type
/// holds a sign.
fn wrapped(value: i128, dtype: DType) -> i64 {
    let width = operands::width(dtype);
    let low = (value as u128) & ((1_u128 << width) - 1);
    if operands::signed(dtype) && low >> (width - 1) == 1 {
        (low as i128 - (1_i128 << width)) as i64
    } else {
        low as i64
    }
}

/// `f(x)` on an integer element of `dtype`, wrapping as the type does.
fn integer_formula(function: &str, x: i64, dtype: DType) -> i64 {
    let x = i128::from(x);
    let (a, b) = (INTEGER_SCALARS.0 as i128, INTEGER_SCALARS.1 as i128);
    let value = match function {
        "neg" => -x,
        "sqr" => x * x,
        "abs" => x.abs(),
        "relu" => x.max(0),
        "ceil" | "floor" | "round" => x,
        "sign" => x.signum(),
        "affine" => x * a + b,
        other => panic!("no integer function {other}"),
    };
    wrapped(value, dtype)
}

/// The tensor library's operation that launches `function` of `elementwise_unary`.
fn unary(function: &str, x: &Tensor, (a, b): (f64, f64)) -> nn::Result<Tensor> {
    Ok(match function {
        "exp" => x.exp()?,
        "log" => x.log()?,
        "sin" => x.sin()?,
        "cos" => x.cos()?,
        "tanh" => x.tanh()?,
        "neg" => x.neg()?,
        "recip" => x.recip()?,
        "sqr" => x.sqr()?,
        "sqrt" => x.sqrt()?,
        "abs" => x.abs()?,
        "gelu" => x.gelu()?,
        "gelu_erf" => x.gelu_erf()?,
        "erf" => x.erf()?,
        "relu" => x.relu()?,
        "silu" => x.silu()?,
        "sigmoid" => x.sigmoid()?,
        "ceil" => x.ceil()?,
        "floor" => x.floor()?,
        "round" => x.round()?,
        "sign" => x.sign()?,
        "affine" => x.affine(a, b)?,
        "powf" => x.powf(a)?,
        "elu" => x.elu(a)?,
        other => panic!("no unary function {other}"),
    })
}

/// A contiguous tensor's values moved into `function`'s domain, in its own element type: a
/// positive argument kept away from zero for the logarithm, the root and the power, and a
/// reciprocal's argument kept away from zero.
fn in_domain(function: &str, base: &Tensor) -> Tensor {
    let moved: Vec<f64> = real(base)
        .into_iter()
        .map(|x| match function {
            "log" | "sqrt" | "powf" => x.abs() + 0.125,
            "recip" if x.abs() < 0.125 => 0.5,
            _ => x,
        })
        .collect();
    reals(&moved, base.dims(), base.dtype())
}

/// One unary launch over `view` of the contiguous `base`, held to the formula and the bound.
fn check_unary(bench: &mut Bench, function: &str, name: &str, base: &Tensor, view: View<'_>) {
    let dtype = base.dtype();
    let label = format!("{function} {dtype:?} {name}");
    if dtype.is_float() {
        let base = in_domain(function, base);
        let scalars = scalars(function);
        let out = launched(bench, &[&base], |inputs| {
            unary(function, &view(&inputs[0])?, scalars)
        });
        let expected: Vec<f64> = real(&view(&base).unwrap())
            .into_iter()
            .map(|x| formula(function, x, scalars))
            .collect();
        let roundings = UNARY.iter().find(|(name, _)| *name == function).unwrap().1;
        assert_close(
            &label,
            &out,
            &expected,
            unary_bound(function, roundings, dtype),
        );
        return;
    }

    let out = launched(bench, &[base], |inputs| {
        unary(function, &view(&inputs[0])?, INTEGER_SCALARS)
    });
    let expected: Vec<i64> = whole(&view(base).unwrap())
        .into_iter()
        .map(|x| integer_formula(function, x, dtype))
        .collect();
    assert_integers(&label, &out, &expected);
}

/// The contiguous tensor itself.
fn itself(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.clone())
}

/// `[3, 4, 5]` read as `[5, 3, 4]`: a permutation that leaves two axes to traverse.
fn permuted(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.permute((2, 0, 1))?)
}

#[test]
fn every_unary_function_matches_its_formula_on_every_floating_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in FLOATS {
        for (seed, (function, _)) in UNARY.iter().enumerate() {
            let seed = seed as u64;
            let contiguous = values(dtype, &[5, 7], seed);
            let spread = values(dtype, &[3, 4, 5], seed + 100);
            let edges = reals(&EDGES, &[EDGES.len()], dtype);
            check_unary(&mut bench, function, "contiguous", &contiguous, &itself);
            check_unary(&mut bench, function, "permuted", &spread, &permuted);
            check_unary(&mut bench, function, "edges", &edges, &itself);
        }
    }
}

#[test]
fn a_base_of_either_sign_takes_a_whole_power() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // The positive domain of the other cases leaves this one out.
    for dtype in [DType::F32, DType::F64] {
        let signed = values(dtype, &[6, 5], 7);
        let out = launched(&mut bench, &[&signed], |inputs| {
            Ok(inputs[0].t()?.powf(3.0)?)
        });
        let expected: Vec<f64> = real(&signed.t().unwrap())
            .into_iter()
            .map(|x| x.powf(3.0))
            .collect();
        let bound = unary_bound("powf", 1, dtype);
        assert_close(
            &format!("powf {dtype:?} whole exponent"),
            &out,
            &expected,
            bound,
        );
    }
}

#[test]
fn every_integer_function_wraps_on_every_integer_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in INTEGERS {
        for (seed, function) in INTEGRAL.iter().enumerate() {
            let seed = seed as u64;
            let contiguous = values(dtype, &[5, 7], seed);
            let spread = values(dtype, &[3, 4, 5], seed + 100);
            check_unary(&mut bench, function, "contiguous", &contiguous, &itself);
            check_unary(&mut bench, function, "permuted", &spread, &permuted);
        }
    }
}

#[test]
fn every_layout_is_traversed_by_a_unary_function() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let cases = [
        (DType::F32, "affine"),
        (DType::BF16, "silu"),
        (DType::F64, "neg"),
        (DType::I32, "affine"),
        (DType::U8, "sqr"),
    ];
    for (dtype, function) in cases {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            let base = values(dtype, shape, 31 + seed);
            check_unary(&mut bench, function, name, &base, &view);
        }
    }
}

#[test]
fn the_exact_gelu_keeps_its_negative_tail() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Down to −40, past every type's subnormals, through the program's change of form at −12:
    // `x·Φ(x)` of a strongly negative input is tiny, never zero while the output type holds
    // it, and relative to its own magnitude.
    let count = 4097;
    let inputs: Vec<f64> = (0..count)
        .map(|at| -40.0 + 36.0 * at as f64 / (count - 1) as f64)
        .collect();
    for dtype in FLOATS {
        let x = reals(&inputs, &[count], dtype);
        check_unary(&mut bench, "gelu_erf", "negative tail", &x, &itself);
    }
}

// ----- elementwise_binary -----

/// The arithmetic, the extrema and the comparisons, which exist on every element type.
const BINARY: [&str; 12] = [
    "add", "sub", "mul", "div", "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge",
];

/// The functions of the integer element types alone.
const INTEGER_BINARY: [&str; 6] = [
    "remainder",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_left_shift",
    "bitwise_right_shift",
];

/// The tensor library's operation that launches `function` of `elementwise_binary`.
fn binary(function: &str, left: &Tensor, right: &Tensor) -> nn::Result<Tensor> {
    Ok(match function {
        "add" => left.add(right)?,
        "sub" => left.sub(right)?,
        "mul" => left.mul(right)?,
        "div" => left.div(right)?,
        "maximum" => left.maximum(right)?,
        "minimum" => left.minimum(right)?,
        "eq" => left.eq(right)?,
        "ne" => left.ne(right)?,
        "lt" => left.lt(right)?,
        "le" => left.le(right)?,
        "gt" => left.gt(right)?,
        "ge" => left.ge(right)?,
        "remainder" => left.remainder(right)?,
        "bitwise_and" => left.bitwise_and(right)?,
        "bitwise_or" => left.bitwise_or(right)?,
        "bitwise_xor" => left.bitwise_xor(right)?,
        "bitwise_left_shift" => left.bitwise_left_shift(right)?,
        "bitwise_right_shift" => left.bitwise_right_shift(right)?,
        other => panic!("no binary function {other}"),
    })
}

/// `left ∘ right` in `f64`; a comparison is one or zero. `maximum` and `minimum` return the left
/// operand unless the right one is strictly beyond it.
fn binary_formula(function: &str, left: f64, right: f64) -> f64 {
    let truth = |holds: bool| f64::from(u8::from(holds));
    match function {
        "add" => left + right,
        "sub" => left - right,
        "mul" => left * right,
        "div" => left / right,
        "maximum" => {
            if left < right {
                right
            } else {
                left
            }
        }
        "minimum" => {
            if left > right {
                right
            } else {
                left
            }
        }
        "eq" => truth(left == right),
        "ne" => truth(left != right),
        "lt" => truth(left < right),
        "le" => truth(left <= right),
        "gt" => truth(left > right),
        "ge" => truth(left >= right),
        other => panic!("no floating function {other}"),
    }
}

/// `left ∘ right` on integers of `dtype`, in the element type's own arithmetic: wrapping sums and
/// products, a quotient truncated toward zero, the floored quotient's remainder, and shifts that
/// repeat a signed element's sign bit.
fn integer_binary(function: &str, left: i64, right: i64, dtype: DType) -> i64 {
    let (l, r) = (i128::from(left), i128::from(right));
    let truth = |holds: bool| i64::from(holds);
    match function {
        "add" => wrapped(l + r, dtype),
        "sub" => wrapped(l - r, dtype),
        "mul" => wrapped(l * r, dtype),
        "div" => wrapped(l / r, dtype),
        "maximum" => left.max(right),
        "minimum" => left.min(right),
        "eq" => truth(left == right),
        "ne" => truth(left != right),
        "lt" => truth(left < right),
        "le" => truth(left <= right),
        "gt" => truth(left > right),
        "ge" => truth(left >= right),
        // The floored quotient's remainder: zero, or of the divisor's sign.
        "remainder" => {
            let truncated = l % r;
            let floored = if truncated != 0 && (truncated < 0) != (r < 0) {
                truncated + r
            } else {
                truncated
            };
            wrapped(floored, dtype)
        }
        "bitwise_and" => wrapped(l & r, dtype),
        "bitwise_or" => wrapped(l | r, dtype),
        "bitwise_xor" => wrapped(l ^ r, dtype),
        "bitwise_left_shift" => wrapped(l << r, dtype),
        "bitwise_right_shift" => wrapped(l >> r, dtype),
        other => panic!("no integer function {other}"),
    }
}

/// One binary launch over `left` and `right`, both views of contiguous tensors, held to the
/// formula: arithmetic on a floating type inside one rounding, everything else exactly.
fn check_binary(
    bench: &mut Bench,
    function: &str,
    name: &str,
    (left, left_view): (&Tensor, View<'_>),
    (right, right_view): (&Tensor, View<'_>),
) {
    let dtype = left.dtype();
    let label = format!("{function} {dtype:?} {name}");
    let out = launched(bench, &[left, right], |inputs| {
        binary(function, &left_view(&inputs[0])?, &right_view(&inputs[1])?)
    });
    let (left, right) = (left_view(left).unwrap(), right_view(right).unwrap());

    let compares = matches!(function, "eq" | "ne" | "lt" | "le" | "gt" | "ge");
    assert_eq!(
        out.dtype(),
        if compares { DType::U8 } else { dtype },
        "{label}"
    );
    if dtype.is_float() {
        let expected: Vec<f64> = real(&left)
            .into_iter()
            .zip(real(&right))
            .map(|(l, r)| binary_formula(function, l, r))
            .collect();
        let bound = if matches!(function, "add" | "sub" | "mul" | "div") {
            operands::rounding(1, dtype)
        } else {
            Tolerance::exact()
        };
        assert_close(&label, &out, &expected, bound);
    } else {
        let expected: Vec<i64> = whole(&left)
            .into_iter()
            .zip(whole(&right))
            .map(|(l, r)| integer_binary(function, l, r, dtype))
            .collect();
        assert_integers(&label, &out, &expected);
    }
}

/// The right operand of a case, held to what the function defines: an integer quotient and a
/// remainder never divide by zero, and a shift count is below the element's width.
fn defined(function: &str, right: &Tensor) -> Tensor {
    let dtype = right.dtype();
    if dtype.is_float() {
        return right.clone();
    }
    let counts: Vec<i64> = whole(right)
        .into_iter()
        .map(|value| match function {
            "div" | "remainder" if value == 0 => 3,
            "bitwise_left_shift" | "bitwise_right_shift" => {
                value.rem_euclid(i64::from(operands::width(dtype)))
            }
            _ => value,
        })
        .collect();
    integers(&counts, right.dims(), dtype)
}

/// `[1, 1, 4]` repeated over `[5, 3]`: one row repeated over the leading axes.
fn row(tensor: &Tensor) -> nn::Result<Tensor> {
    Ok(tensor.broadcast_as((5, 3, 4))?)
}

#[test]
fn every_binary_function_matches_its_formula_on_every_element_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in FLOATS.into_iter().chain(INTEGERS) {
        for (seed, function) in BINARY.iter().enumerate() {
            let seed = seed as u64;
            let left = values(dtype, &[5, 7], seed);
            let right = defined(function, &values(dtype, &[5, 7], seed + 50));
            check_binary(
                &mut bench,
                function,
                "contiguous",
                (&left, &itself),
                (&right, &itself),
            );

            // A permuted left operand against one row repeated over its leading axes.
            let left = values(dtype, &[3, 4, 5], seed + 100);
            let right = defined(function, &values(dtype, &[1, 1, 4], seed + 150));
            check_binary(
                &mut bench,
                function,
                "permuted against a row",
                (&left, &permuted),
                (&right, &row),
            );
        }
    }
}

#[test]
fn a_comparison_and_an_extremum_decide_nans_equal_values_and_signed_zeros() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let nan = f64::NAN;
    let special = [
        nan,
        1.0,
        1.0,
        0.0,
        -0.0,
        f64::INFINITY,
        -2.0,
        3.0,
        nan,
        -1.0,
    ];
    let against = [
        1.0,
        nan,
        1.0,
        -0.0,
        0.0,
        f64::INFINITY,
        3.0,
        -2.0,
        nan,
        -1.0,
    ];
    for dtype in FLOATS {
        let left = reals(&special, &[special.len()], dtype);
        let right = reals(&against, &[against.len()], dtype);
        for function in &BINARY[4..] {
            check_binary(
                &mut bench,
                function,
                "decided values",
                (&left, &itself),
                (&right, &itself),
            );
        }
    }
}

#[test]
fn integer_arithmetic_wraps_at_the_types_edges() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // A sum and a product that wrap, and a quotient whose operands differ in sign.
    let edges: [(DType, [i64; 5], [i64; 5]); 5] = [
        (DType::U8, [250, 255, 16, 7, 0], [10, 255, 16, 2, 9]),
        (
            DType::U32,
            [4_294_967_295, 65536, 7, 0, 123_456_789],
            [2, 65536, 2, 5, 1000],
        ),
        (DType::I16, [32767, -32768, -7, 7, -7], [1, 2, -2, -2, 2]),
        (
            DType::I32,
            [2_147_483_647, -2_147_483_647, -7, 7, -7],
            [2, 3, -2, -2, 2],
        ),
        (
            DType::I64,
            [i64::MAX, -i64::MAX, -7, 7, -7],
            [2, 3, -2, -2, 2],
        ),
    ];
    for (dtype, numbers, others) in edges {
        let left = integers(&numbers, &[5], dtype);
        let right = integers(&others, &[5], dtype);
        for function in ["add", "sub", "mul", "div"] {
            check_binary(
                &mut bench,
                function,
                "the type's edges",
                (&left, &itself),
                (&right, &itself),
            );
        }
    }
}

#[test]
fn every_integer_function_matches_its_formula() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in INTEGERS {
        for (seed, function) in INTEGER_BINARY.iter().enumerate() {
            let seed = seed as u64;
            let left = values(dtype, &[5, 7], seed + 200);
            let right = defined(function, &values(dtype, &[5, 7], seed + 250));
            check_binary(
                &mut bench,
                function,
                "contiguous",
                (&left, &itself),
                (&right, &itself),
            );

            let left = values(dtype, &[3, 4, 5], seed + 300);
            let right = defined(function, &values(dtype, &[1, 1, 4], seed + 350));
            check_binary(
                &mut bench,
                function,
                "permuted against a row",
                (&left, &permuted),
                (&right, &row),
            );
        }
    }
}

/// The type's extreme bit patterns, and its smallest and largest value.
fn extremes(dtype: DType) -> (Vec<i64>, i64, i64) {
    let width = operands::width(dtype);
    let (low, high) = if operands::signed(dtype) {
        (-(1_i128 << (width - 1)), (1_i128 << (width - 1)) - 1)
    } else {
        (0, (1_i128 << width) - 1)
    };
    let patterns = [
        0,
        1,
        -1,
        low,
        high,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA_u64 as i128,
    ];
    let patterns = patterns
        .iter()
        .map(|&pattern| wrapped(pattern, dtype))
        .collect();
    (patterns, wrapped(low, dtype), wrapped(high, dtype))
}

#[test]
fn a_remainder_takes_the_divisors_sign() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    // Both signs on both sides, an exact multiple, a zero dividend, and the type's two ends; the
    // smallest value by minus one is zero.
    for dtype in INTEGERS {
        let (_, low, high) = extremes(dtype);
        let (dividends, divisors): (Vec<i64>, Vec<i64>) = if operands::signed(dtype) {
            (
                vec![7, -7, 7, -7, 6, -6, 0, low, low, high, high, low + 1],
                vec![3, 3, -3, -3, 3, -3, 5, -1, 7, -1, low, high],
            )
        } else {
            (
                vec![7, 6, 0, high, high, 10, high - 1],
                vec![3, 3, 5, 7, high, high, high],
            )
        };
        let left = integers(&dividends, &[dividends.len()], dtype);
        let right = integers(&divisors, &[divisors.len()], dtype);
        check_binary(
            &mut bench,
            "remainder",
            "both signs and the type's ends",
            (&left, &itself),
            (&right, &itself),
        );
    }
}

#[test]
fn a_bitwise_combination_of_every_pair_of_extreme_patterns_and_every_shift() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in INTEGERS {
        let (patterns, _, _) = extremes(dtype);
        let count = patterns.len();

        // Each pattern down a column against each one along a row.
        let column = integers(&patterns, &[count, 1], dtype);
        let across = integers(&patterns, &[1, count], dtype);
        let square =
            move |t: &Tensor| -> nn::Result<Tensor> { Ok(t.broadcast_as((count, count))?) };
        for function in ["bitwise_and", "bitwise_or", "bitwise_xor"] {
            check_binary(
                &mut bench,
                function,
                "extreme bit patterns",
                (&column, &square),
                (&across, &square),
            );
        }

        // Each pattern shifted by every count below the width.
        let width = operands::width(dtype) as usize;
        let shifts: Vec<i64> = (0..width as i64).collect();
        let counts = integers(&shifts, &[1, width], dtype);
        let wide = move |t: &Tensor| -> nn::Result<Tensor> { Ok(t.broadcast_as((count, width))?) };
        for function in ["bitwise_left_shift", "bitwise_right_shift"] {
            check_binary(
                &mut bench,
                function,
                "every count below the width",
                (&column, &wide),
                (&counts, &wide),
            );
        }
    }
}

#[test]
fn every_layout_is_combined_with_every_broadcast() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let cases = [
        (DType::F32, "add"),
        (DType::BF16, "mul"),
        (DType::I32, "sub"),
        (DType::F64, "lt"),
    ];
    for (dtype, function) in cases {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            let left = values(dtype, shape, 61 + seed);
            let viewed = view(&left).unwrap().dims().to_vec();
            let ones = vec![1; viewed.len()];
            let mut last = ones.clone();
            *last.last_mut().unwrap() = *viewed.last().unwrap();

            let target = viewed.clone();
            let spread =
                move |t: &Tensor| -> nn::Result<Tensor> { Ok(t.broadcast_as(target.as_slice())?) };
            let contiguous = values(dtype, &viewed, 71);
            check_binary(
                &mut bench,
                function,
                &format!("{name} against contiguous"),
                (&left, &view),
                (&contiguous, &itself),
            );
            let one = values(dtype, &ones, 72);
            check_binary(
                &mut bench,
                function,
                &format!("{name} against one value"),
                (&left, &view),
                (&one, &spread),
            );
            let one_row = values(dtype, &last, 73);
            check_binary(
                &mut bench,
                function,
                &format!("{name} against one row"),
                (&left, &view),
                (&one_row, &spread),
            );
        }
    }
}

// ----- elementwise_where -----

/// A condition of zeros and of nonzero values that are not all one.
fn conditions(dtype: DType, shape: &[usize], seed: u64) -> Tensor {
    let truths: [i64; 5] = if dtype == DType::I64 {
        [0, 0, 1, -1, 1 << 40]
    } else {
        [0, 0, 1, 2, 200]
    };
    let mut draw = operands::Draw::new(seed);
    let count: usize = shape.iter().product();
    let drawn: Vec<i64> = (0..count)
        .map(|_| truths[(draw.next() % 5) as usize])
        .collect();
    integers(&drawn, shape, dtype)
}

/// One selection over device copies of the three contiguous tensors through their views, held to
/// the CPU's selection bit for bit.
fn check_where(
    bench: &mut Bench,
    name: &str,
    condition: (&Tensor, View<'_>),
    on_true: (&Tensor, View<'_>),
    on_false: (&Tensor, View<'_>),
) {
    let label = format!(
        "{:?} under {:?} {name}",
        on_true.0.dtype(),
        condition.0.dtype()
    );
    let out = launched(bench, &[condition.0, on_true.0, on_false.0], |inputs| {
        Ok((condition.1)(&inputs[0])?
            .where_cond(&(on_true.1)(&inputs[1])?, &(on_false.1)(&inputs[2])?)?)
    });
    let expected = (condition.1)(condition.0)
        .unwrap()
        .where_cond(
            &(on_true.1)(on_true.0).unwrap(),
            &(on_false.1)(on_false.0).unwrap(),
        )
        .unwrap();
    assert_same(&label, &out, &expected);
}

#[test]
fn every_value_type_is_selected_under_every_condition_type() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let moved = FLOATS.into_iter().chain(INTEGERS).chain([DType::F8E4M3]);
    for dtype in moved {
        for (seed, condition) in [DType::U8, DType::U32, DType::I64].into_iter().enumerate() {
            let seed = seed as u64;
            let condition = conditions(condition, &[5, 7], seed);
            let on_true = values(dtype, &[5, 7], seed + 10);
            let on_false = values(dtype, &[5, 7], seed + 20);
            check_where(
                &mut bench,
                "contiguous",
                (&condition, &itself),
                (&on_true, &itself),
                (&on_false, &itself),
            );
        }
    }
}

#[test]
fn a_nan_and_a_negative_zero_are_selected_as_they_are() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    for dtype in FLOATS {
        let on_true = reals(&[f64::NAN, -0.0, 1.0, f64::INFINITY], &[4], dtype);
        let on_false = reals(&[0.0, 0.0, f64::NAN, -0.0], &[4], dtype);
        for pattern in [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]] {
            let condition = integers(&pattern, &[4], DType::U8);
            check_where(
                &mut bench,
                "a NaN and a negative zero",
                (&condition, &itself),
                (&on_true, &itself),
                (&on_false, &itself),
            );
        }
    }
}

#[test]
fn every_layout_is_a_condition() {
    let Some(mut bench) = Bench::open() else {
        return;
    };

    let cases = [
        (DType::BF16, DType::U8),
        (DType::F32, DType::U32),
        (DType::I64, DType::I64),
        (DType::U8, DType::U8),
        (DType::F8E4M3, DType::U32),
    ];
    for (dtype, condition) in cases {
        for Layout {
            name,
            shape,
            seed,
            view,
        } in LAYOUTS
        {
            // The values take another drawing of the same layout, and the false values are one
            // value repeated everywhere.
            let condition = conditions(condition, shape, 5 + seed);
            let on_true = values(dtype, shape, 105 + seed);
            let viewed = view(&condition).unwrap().dims().to_vec();
            let target = viewed.clone();
            let spread =
                move |t: &Tensor| -> nn::Result<Tensor> { Ok(t.broadcast_as(target.as_slice())?) };
            let on_false = values(dtype, &vec![1; viewed.len()], 205);
            check_where(
                &mut bench,
                name,
                (&condition, &view),
                (&on_true, &view),
                (&on_false, &spread),
            );

            // The same condition repeated along its last axis, over contiguous values.
            let last = viewed.len() - 1;
            let repeat_target = viewed.clone();
            let repeated = move |t: &Tensor| -> nn::Result<Tensor> {
                Ok(view(t)?
                    .narrow(last, 0, 1)?
                    .broadcast_as(repeat_target.as_slice())?)
            };
            let contiguous = values(dtype, &viewed, 305);
            check_where(
                &mut bench,
                &format!("{name}, repeated"),
                (&condition, &repeated),
                (&contiguous, &itself),
                (&on_false, &spread),
            );
        }
    }
}
