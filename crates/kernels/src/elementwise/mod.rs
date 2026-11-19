//! The elementwise primitives' kernels: one Triton program per block of the output's row-major
//! elements, its inputs read through their strides ([`crate::strided`]).

use ops::compute::{self, Arg, File, Source, Value};
use ops::elementwise::{
    BinaryArgs, ElementwiseBinary, ElementwiseUnary, ElementwiseWhere, UnaryArgs, WhereArgs,
};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use crate::strided::{self, BLOCK, ELEMENTS, INDICES, MOVED};

/// `elementwise_unary`'s Triton program.
const UNARY: Source = Source::Triton {
    files: &[File {
        path: "elementwise_unary.py",
        text: include_str!("elementwise_unary.py"),
    }],
    module: "elementwise_unary",
    kernel: "_elementwise_unary_kernel",
};

/// `elementwise_binary`'s Triton program.
const BINARY: Source = Source::Triton {
    files: &[File {
        path: "elementwise_binary.py",
        text: include_str!("elementwise_binary.py"),
    }],
    module: "elementwise_binary",
    kernel: "_elementwise_binary_kernel",
};

/// `elementwise_where`'s Triton program.
const WHERE: Source = Source::Triton {
    files: &[File {
        path: "elementwise_where.py",
        text: include_str!("elementwise_where.py"),
    }],
    module: "elementwise_where",
    kernel: "_elementwise_where_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<ElementwiseUnary, _>(crate::PACKAGE, "", UnaryTriton);
    registry.kernel::<ElementwiseBinary, _>(crate::PACKAGE, "", BinaryTriton);
    registry.kernel::<ElementwiseWhere, _>(crate::PACKAGE, "", WhereTriton);
}

/// The launch type of a unary function's scalars, the type it computes in.
fn scalar_type(compute: &str) -> Value {
    match compute {
        "fp64" => Value::of("fp64"),
        "fp32" => Value::of("fp32"),
        _ => Value::of("i64"),
    }
}

/// One of a unary function's scalars as the type its function evaluates in.
///
/// An integer element takes the scalar converted as a host cast converts it, saturating at the
/// element type's bounds, which is the value the tensor library's host arithmetic uses.
fn scalar<'a>(dtype: DType, value: f64) -> Arg<'a> {
    match dtype {
        DType::F64 => Arg::F64(value),
        DType::U8 => Arg::I64(i64::from(value as u8)),
        DType::U32 => Arg::I64(i64::from(value as u32)),
        DType::I16 => Arg::I64(i64::from(value as i16)),
        DType::I32 => Arg::I64(i64::from(value as i32)),
        DType::I64 => Arg::I64(value as i64),
        _ => Arg::F32(value as f32),
    }
}

/// `elementwise_unary` on its Triton program.
struct UnaryTriton;

impl Kernel<ElementwiseUnary> for UnaryTriton {
    fn launch(&self, args: UnaryArgs) -> Result<()> {
        const NAME: &str = "elementwise_unary";

        let dtype = args.x.dtype;
        strided::require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        if !dtype.is_float() && !args.function.integral() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} is not closed over the integers and the dtype is {}",
                    args.function,
                    abi::name(dtype)
                ),
            ));
        }
        strided::require_dtype(NAME, "out", &args.out, dtype)?;
        strided::require_shape(NAME, "out", &args.out, args.x.dims())?;
        strided::require_elements(NAME, "x", &args.x)?;
        strided::require_contiguous(NAME, "out", &args.out)?;

        let [x, out] = strided::merge_axes([&args.x, &args.out]);
        let elements = out.numel();
        let compute = strided::compute(dtype);
        let mut constants = vec![
            ("x", strided::pointer(dtype)),
            ("out", strided::pointer(dtype)),
            ("a", scalar_type(compute)),
            ("b", scalar_type(compute)),
            ("FUNCTION", args.function.to_string().into()),
            ("COMPUTE", compute.into()),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &out)?));
        let module = compute::module(&UNARY, &constants)?;

        let mut arguments = vec![Arg::Read(&x), Arg::Write(&out), Arg::I64(elements as i64)];
        arguments.extend(strided::extents(&out));
        arguments.extend(strided::strides(&x));
        arguments.extend(args.scalars.map(|value| scalar(dtype, value)));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}

/// `elementwise_binary` on its Triton program.
struct BinaryTriton;

impl Kernel<ElementwiseBinary> for BinaryTriton {
    fn launch(&self, args: BinaryArgs) -> Result<()> {
        const NAME: &str = "elementwise_binary";

        let dtype = args.lhs.dtype;
        let function = args.function;
        strided::require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        if dtype.is_float() && function.integral() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{function} exists on the integer element types alone and the dtype is {}",
                    abi::name(dtype)
                ),
            ));
        }
        let output = function.output(dtype);
        strided::require_dtype(NAME, "rhs", &args.rhs, dtype)?;
        strided::require_dtype(NAME, "out", &args.out, output)?;
        strided::require_shape(NAME, "rhs", &args.rhs, args.lhs.dims())?;
        strided::require_shape(NAME, "out", &args.out, args.lhs.dims())?;
        strided::require_elements(NAME, "lhs", &args.lhs)?;
        strided::require_elements(NAME, "rhs", &args.rhs)?;
        strided::require_contiguous(NAME, "out", &args.out)?;

        let [lhs, rhs, out] = strided::merge_axes([&args.lhs, &args.rhs, &args.out]);
        let elements = out.numel();
        let mut constants = vec![
            ("lhs", strided::pointer(dtype)),
            ("rhs", strided::pointer(dtype)),
            ("out", strided::pointer(output)),
            ("FUNCTION", function.to_string().into()),
            ("COMPARES", function.compares().into()),
            ("COMPUTE", strided::compute(dtype).into()),
            (
                "SIGNED",
                matches!(dtype, DType::I16 | DType::I32 | DType::I64).into(),
            ),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "l0", "l1", "l2", "l3", "l4", "l5", "r0",
            "r1", "r2", "r3", "r4", "r5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &out)?));
        let module = compute::module(&BINARY, &constants)?;

        let mut arguments = vec![
            Arg::Read(&lhs),
            Arg::Read(&rhs),
            Arg::Write(&out),
            Arg::I64(elements as i64),
        ];
        arguments.extend(strided::extents(&out));
        arguments.extend(strided::strides(&lhs));
        arguments.extend(strided::strides(&rhs));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}

/// `elementwise_where` on its Triton program.
struct WhereTriton;

impl Kernel<ElementwiseWhere> for WhereTriton {
    fn launch(&self, args: WhereArgs) -> Result<()> {
        const NAME: &str = "elementwise_where";

        let dtype = args.on_true.dtype;
        let condition = args.condition.dtype;
        strided::require_element(NAME, "dtype", dtype, &MOVED)?;
        strided::require_element(NAME, "condition", condition, &INDICES)?;
        let shape = args.condition.dims();
        for (name, operand) in [("on_false", &args.on_false), ("out", &args.out)] {
            strided::require_dtype(NAME, name, operand, dtype)?;
        }
        for (name, operand) in [
            ("on_true", &args.on_true),
            ("on_false", &args.on_false),
            ("out", &args.out),
        ] {
            strided::require_shape(NAME, name, operand, shape)?;
        }
        strided::require_elements(NAME, "condition", &args.condition)?;
        strided::require_elements(NAME, "on_true", &args.on_true)?;
        strided::require_elements(NAME, "on_false", &args.on_false)?;
        strided::require_contiguous(NAME, "out", &args.out)?;

        let [condition_view, on_true, on_false, out] =
            strided::merge_axes([&args.condition, &args.on_true, &args.on_false, &args.out]);
        let elements = out.numel();
        let mut constants = vec![
            ("condition", strided::pointer(condition)),
            ("on_true", strided::pointer(dtype)),
            ("on_false", strided::pointer(dtype)),
            ("out", strided::pointer(dtype)),
        ];
        constants.extend(strided::words(&[
            "elements", "d1", "d2", "d3", "d4", "d5", "c0", "c1", "c2", "c3", "c4", "c5", "t0",
            "t1", "t2", "t3", "t4", "t5", "f0", "f1", "f2", "f3", "f4", "f5",
        ]));
        constants.extend(strided::traversal(strided::rank(NAME, &out)?));
        let module = compute::module(&WHERE, &constants)?;

        let mut arguments = vec![
            Arg::Read(&condition_view),
            Arg::Read(&on_true),
            Arg::Read(&on_false),
            Arg::Write(&out),
            Arg::I64(elements as i64),
        ];
        arguments.extend(strided::extents(&out));
        arguments.extend(strided::strides(&condition_view));
        arguments.extend(strided::strides(&on_true));
        arguments.extend(strided::strides(&on_false));
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut arguments,
        )
    }
}
