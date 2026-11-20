//! Elementwise, reduction, indexing, matmul, concatenation, and transfer built-in kernels.

use layers::ops::{
    Binary, BinaryArgs, BroadcastAdd, BroadcastAddArgs, BroadcastDiv, BroadcastDivArgs,
    BroadcastMul, BroadcastMulArgs, BroadcastSub, BroadcastSubArgs, Cast, CastArgs, Concat,
    ConcatArgs, IndexAdd, IndexAddArgs, Matmul, MatmulArgs, Mean, MeanArgs, Scalar, ScalarArgs,
    Scatter, ScatterArgs, SliceSet, SliceSetArgs, Sum, SumArgs, Take, TakeArgs, ToDevice,
    ToDeviceArgs, Unary, UnaryArgs, WhereCond, WhereCondArgs, Zeros, ZerosArgs, binary, unary,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{
    F32_ARG, I64_ARG, STRIDED_BLOCK, broadcast_shape, broadcast_strides, contiguous_strides,
    dtype_of, launch_copy_strided, launch_fill, launch_gemm, numel, parse_extents,
    strided_accumulate, strided_compute, strided_extents, strided_pointer, strided_strides,
    strided_traversal, strided_words,
};

const CAST_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "cast.py",
        text: include_str!("../../../../backends/kernels/src/element/cast/cast.py"),
    }],
    module: "cast",
    kernel: "_cast_kernel",
};

const UNARY_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "elementwise_unary.py",
        text: include_str!("../../../../backends/kernels/src/element/elementwise/elementwise_unary.py"),
    }],
    module: "elementwise_unary",
    kernel: "_elementwise_unary_kernel",
};

const BINARY_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "elementwise_binary.py",
        text: include_str!("../../../../backends/kernels/src/element/elementwise/elementwise_binary.py"),
    }],
    module: "elementwise_binary",
    kernel: "_elementwise_binary_kernel",
};

const WHERE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "elementwise_where.py",
        text: include_str!("../../../../backends/kernels/src/element/elementwise/elementwise_where.py"),
    }],
    module: "elementwise_where",
    kernel: "_elementwise_where_kernel",
};

const REDUCE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "reduce.py",
        text: include_str!("../../../../backends/kernels/src/element/reduce/reduce.py"),
    }],
    module: "reduce",
    kernel: "_reduce_kernel",
};

const INDEX_FILES: &[File] = &[File {
    path: "index.py",
    text: include_str!("../../../../backends/kernels/src/sequence/index/index.py"),
}];

pub(crate) const GATHER_SOURCE: Source = Source::Triton {
    files: INDEX_FILES,
    module: "index",
    kernel: "_gather_kernel",
};

pub(crate) const SCATTER_SOURCE: Source = Source::Triton {
    files: INDEX_FILES,
    module: "index",
    kernel: "_scatter_kernel",
};

fn is_compare(function: usize) -> bool {
    matches!(function, binary::GE | binary::LT | binary::EQ)
}

fn binary_name(function: usize) -> Result<&'static str> {
    match function {
        binary::ADD => Ok("add"),
        binary::SUB => Ok("sub"),
        binary::MUL => Ok("mul"),
        binary::DIV => Ok("div"),
        binary::MAXIMUM => Ok("maximum"),
        binary::MINIMUM => Ok("minimum"),
        binary::REMAINDER => Ok("remainder"),
        binary::XOR => Ok("bitwise_xor"),
        binary::GE => Ok("ge"),
        binary::LT => Ok("lt"),
        binary::EQ => Ok("eq"),
        other => Err(Error::new(format!("unknown binary function code {other}"))),
    }
}

fn unary_name(function: usize) -> Result<&'static str> {
    match function {
        unary::SIGMOID => Ok("sigmoid"),
        unary::SILU => Ok("silu"),
        unary::ABS => Ok("abs"),
        unary::SQRT => Ok("sqrt"),
        unary::SIGN => Ok("sign"),
        other => Err(Error::new(format!("unknown unary function code {other}"))),
    }
}

fn absent_sentinel(indices: DType) -> i64 {
    match indices {
        DType::U8 => i64::from(u8::MAX),
        DType::U32 => i64::from(u32::MAX),
        _ => i64::MAX,
    }
}

fn float_bits(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F16 | DType::Bf16 => Some(16),
        DType::F32 => Some(32),
        _ => None,
    }
}

fn cast_steps(input: DType, output: DType) -> (bool, bool) {
    let half = |dtype| matches!(dtype, DType::F16 | DType::Bf16);
    let through = (half(input) && output != DType::F32) || (half(output) && input != DType::F32);
    let last = if through { DType::F32 } else { input };
    let narrows = matches!(
        (float_bits(last), float_bits(output)),
        (Some(from), Some(to)) if to < from
    );
    (through, narrows)
}

pub(crate) fn launch_unary_fn(x: &Tensor, function: &'static str, a: f32, b: f32) -> Result<Tensor> {
    let shape = x.shape();
    let dtype = x.dtype();
    let mut out = Tensor::temporary(&shape, dtype);
    let count = numel(&shape);
    if count == 0 {
        return Ok(out);
    }
    let compute = strided_compute(dtype);
    let scalar_ty = if compute == "fp32" { F32_ARG } else { I64_ARG };
    let x_strides = x.strides();
    let rank = shape.len().max(1);
    let extents = strided_extents(&shape)?;
    let strides = strided_strides(&x_strides)?;

    let mut constants: Vec<Constant> = vec![
        ("x", strided_pointer(dtype)),
        ("out", strided_pointer(dtype)),
        ("a", scalar_ty.clone()),
        ("b", scalar_ty),
        ("FUNCTION", Value::Text(function)),
        ("COMPUTE", Value::Text(compute)),
    ];
    constants.extend(strided_words(&[
        "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
    ]));
    constants.extend(strided_traversal(rank));
    let program = compute::module(UNARY_SOURCE, &constants)?;

    let mut args = Vec::with_capacity(16);
    args.push(Arg::Read(x));
    args.push(Arg::Write(&mut out));
    args.push(Arg::Integer(count));
    for d in extents {
        args.push(Arg::Integer(d));
    }
    for s in strides {
        args.push(Arg::Integer(s));
    }
    if compute == "fp32" {
        args.push(Arg::Float(a));
        args.push(Arg::Float(b));
    } else {
        args.push(Arg::Integer(a as usize));
        args.push(Arg::Integer(b as usize));
    }
    compute::launch(
        &program,
        Grid::linear(count.div_ceil(STRIDED_BLOCK)),
        &mut args,
    )?;
    Ok(out)
}

pub(crate) fn launch_binary(lhs: &Tensor, rhs: &Tensor, function: usize) -> Result<Tensor> {
    let name = binary_name(function)?;
    let compares = is_compare(function);
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();
    let out_shape = broadcast_shape(&lhs_shape, &rhs_shape)?;
    let dtype = lhs.dtype();
    let out_dtype = if compares { DType::U8 } else { dtype };
    let mut out = Tensor::temporary(&out_shape, out_dtype);
    let count = numel(&out_shape);
    if count == 0 {
        return Ok(out);
    }

    let lhs_strides_vec = broadcast_strides(&lhs_shape, &lhs.strides(), &out_shape);
    let rhs_strides_vec = broadcast_strides(&rhs_shape, &rhs.strides(), &out_shape);
    let rank = out_shape.len().max(1);
    let extents = strided_extents(&out_shape)?;
    let l_strides = strided_strides(&lhs_strides_vec)?;
    let r_strides = strided_strides(&rhs_strides_vec)?;
    let signed = matches!(dtype, DType::I32 | DType::I64);

    let mut constants: Vec<Constant> = vec![
        ("lhs", strided_pointer(dtype)),
        ("rhs", strided_pointer(dtype)),
        ("out", strided_pointer(out_dtype)),
        ("FUNCTION", Value::Text(name)),
        ("COMPARES", Value::Bool(compares)),
        ("COMPUTE", Value::Text(strided_compute(dtype))),
        ("SIGNED", Value::Bool(signed)),
    ];
    constants.extend(strided_words(&[
        "elements", "d1", "d2", "d3", "d4", "d5", "l0", "l1", "l2", "l3", "l4", "l5", "r0", "r1",
        "r2", "r3", "r4", "r5",
    ]));
    constants.extend(strided_traversal(rank));
    let program = compute::module(BINARY_SOURCE, &constants)?;

    let mut args = Vec::with_capacity(21);
    args.push(Arg::Read(lhs));
    args.push(Arg::Read(rhs));
    args.push(Arg::Write(&mut out));
    args.push(Arg::Integer(count));
    for d in extents {
        args.push(Arg::Integer(d));
    }
    for s in l_strides {
        args.push(Arg::Integer(s));
    }
    for s in r_strides {
        args.push(Arg::Integer(s));
    }
    compute::launch(
        &program,
        Grid::linear(count.div_ceil(STRIDED_BLOCK)),
        &mut args,
    )?;
    Ok(out)
}

struct BuiltinCast;
impl Kernel<Cast> for BuiltinCast {
    fn launch(&self, a: CastArgs<'_>) -> Result<()> {
        let target = dtype_of(a.dtype)?;
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, target);
        let handled = base::device_step_tensors(
            "cast",
            &[a.x.handle() as u64, a.dtype as u64, out.handle() as u64],
        )?;
        if !handled.is_empty() {
            *a.out = out;
            return Ok(());
        }
        let count = numel(&shape);
        if count > 0 {
            let input = a.x.dtype();
            if input == target {
                launch_copy_strided(a.x, &mut out)?;
            } else {
                let (through, narrows) = cast_steps(input, target);
                let rank = shape.len().max(1);
                let extents = strided_extents(&shape)?;
                let strides = strided_strides(&a.x.strides())?;
                let mut constants: Vec<Constant> = vec![
                    ("x", strided_pointer(input)),
                    ("out", strided_pointer(target)),
                    ("THROUGH", Value::Bool(through)),
                    ("NARROWS", Value::Bool(narrows)),
                ];
                constants.extend(strided_words(&[
                    "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5",
                ]));
                constants.extend(strided_traversal(rank));
                let program = compute::module(CAST_SOURCE, &constants)?;

                let mut args = Vec::with_capacity(14);
                args.push(Arg::Read(a.x));
                args.push(Arg::Write(&mut out));
                args.push(Arg::Integer(count));
                for d in extents {
                    args.push(Arg::Integer(d));
                }
                for s in strides {
                    args.push(Arg::Integer(s));
                }
                compute::launch(
                    &program,
                    Grid::linear(count.div_ceil(STRIDED_BLOCK)),
                    &mut args,
                )?;
            }
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinTake;
impl Kernel<Take> for BuiltinTake {
    fn launch(&self, a: TakeArgs<'_>) -> Result<()> {
        let src_shape = a.x.shape();
        let idx_count = numel(&a.indices.shape());
        if a.axis >= src_shape.len() {
            return Err(Error::new(format!(
                "take axis {} out of range for shape {src_shape:?}",
                a.axis
            )));
        }
        let mut out_shape = src_shape.clone();
        out_shape[a.axis] = idx_count;
        let dtype = a.x.dtype();
        let mut out = Tensor::temporary(&out_shape, dtype);
        let count = numel(&out_shape);
        if count > 0 {
            let src_strides_raw = a.x.strides();
            let axis_step = src_strides_raw[a.axis];
            let mut repeated_strides = src_strides_raw;
            repeated_strides[a.axis] = 0;

            let mut idx_strides_vec = vec![0usize; out_shape.len()];
            idx_strides_vec[a.axis] = 1;

            let rank = out_shape.len().max(1);
            let extents = strided_extents(&out_shape)?;
            let s_strides = strided_strides(&repeated_strides)?;
            let i_strides = strided_strides(&idx_strides_vec)?;
            let idx_dtype = a.indices.dtype();

            let mut constants: Vec<Constant> = vec![
                ("source", strided_pointer(dtype)),
                ("indices", strided_pointer(idx_dtype)),
                ("destination", strided_pointer(dtype)),
                ("ABSENT", Value::Integer(absent_sentinel(idx_dtype))),
            ];
            constants.extend(strided_words(&[
                "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5", "i0",
                "i1", "i2", "i3", "i4", "i5", "step",
            ]));
            constants.extend(strided_traversal(rank));
            let program = compute::module(GATHER_SOURCE, &constants)?;

            let mut args = Vec::with_capacity(22);
            args.push(Arg::Read(a.x));
            args.push(Arg::Read(a.indices));
            args.push(Arg::Write(&mut out));
            args.push(Arg::Integer(count));
            for d in extents {
                args.push(Arg::Integer(d));
            }
            for s in s_strides {
                args.push(Arg::Integer(s));
            }
            for s in i_strides {
                args.push(Arg::Integer(s));
            }
            args.push(Arg::Integer(axis_step));
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(STRIDED_BLOCK)),
                &mut args,
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinSliceSet;
impl Kernel<SliceSet> for BuiltinSliceSet {
    fn launch(&self, a: SliceSetArgs<'_>) -> Result<()> {
        let src_shape = a.src.shape();
        let len = src_shape
            .get(a.axis)
            .copied()
            .ok_or_else(|| Error::new(format!("slice_set axis {} out of bounds", a.axis)))?;
        let target = a.into.narrow(a.axis, a.offset, len)?;
        base::copy(target.handle(), a.src.handle())
    }
}

struct BuiltinBroadcastAdd;
impl Kernel<BroadcastAdd> for BuiltinBroadcastAdd {
    fn launch(&self, a: BroadcastAddArgs<'_>) -> Result<()> {
        *a.out = launch_binary(a.lhs, a.rhs, binary::ADD)?;
        Ok(())
    }
}

struct BuiltinBroadcastSub;
impl Kernel<BroadcastSub> for BuiltinBroadcastSub {
    fn launch(&self, a: BroadcastSubArgs<'_>) -> Result<()> {
        *a.out = launch_binary(a.lhs, a.rhs, binary::SUB)?;
        Ok(())
    }
}

struct BuiltinBroadcastMul;
impl Kernel<BroadcastMul> for BuiltinBroadcastMul {
    fn launch(&self, a: BroadcastMulArgs<'_>) -> Result<()> {
        *a.out = launch_binary(a.lhs, a.rhs, binary::MUL)?;
        Ok(())
    }
}

struct BuiltinBroadcastDiv;
impl Kernel<BroadcastDiv> for BuiltinBroadcastDiv {
    fn launch(&self, a: BroadcastDivArgs<'_>) -> Result<()> {
        *a.out = launch_binary(a.lhs, a.rhs, binary::DIV)?;
        Ok(())
    }
}

struct BuiltinWhereCond;
impl Kernel<WhereCond> for BuiltinWhereCond {
    fn launch(&self, a: WhereCondArgs<'_>) -> Result<()> {
        let m_shape = a.mask.shape();
        let t_shape = a.on_true.shape();
        let f_shape = a.on_false.shape();
        let shape = broadcast_shape(&broadcast_shape(&m_shape, &t_shape)?, &f_shape)?;
        let dtype = a.on_false.dtype();
        let mut out = Tensor::temporary(&shape, dtype);
        let count = numel(&shape);
        if count > 0 {
            let c_strides_vec = broadcast_strides(&m_shape, &a.mask.strides(), &shape);
            let t_strides_vec = broadcast_strides(&t_shape, &a.on_true.strides(), &shape);
            let f_strides_vec = broadcast_strides(&f_shape, &a.on_false.strides(), &shape);
            let rank = shape.len().max(1);
            let extents = strided_extents(&shape)?;
            let c_strides = strided_strides(&c_strides_vec)?;
            let t_strides = strided_strides(&t_strides_vec)?;
            let f_strides = strided_strides(&f_strides_vec)?;

            let mut constants: Vec<Constant> = vec![
                ("condition", strided_pointer(a.mask.dtype())),
                ("on_true", strided_pointer(dtype)),
                ("on_false", strided_pointer(dtype)),
                ("out", strided_pointer(dtype)),
            ];
            constants.extend(strided_words(&[
                "elements", "d1", "d2", "d3", "d4", "d5", "c0", "c1", "c2", "c3", "c4", "c5", "t0",
                "t1", "t2", "t3", "t4", "t5", "f0", "f1", "f2", "f3", "f4", "f5",
            ]));
            constants.extend(strided_traversal(rank));
            let program = compute::module(WHERE_SOURCE, &constants)?;

            let mut args = Vec::with_capacity(28);
            args.push(Arg::Read(a.mask));
            args.push(Arg::Read(a.on_true));
            args.push(Arg::Read(a.on_false));
            args.push(Arg::Write(&mut out));
            args.push(Arg::Integer(count));
            for d in extents {
                args.push(Arg::Integer(d));
            }
            for s in c_strides {
                args.push(Arg::Integer(s));
            }
            for s in t_strides {
                args.push(Arg::Integer(s));
            }
            for s in f_strides {
                args.push(Arg::Integer(s));
            }
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(STRIDED_BLOCK)),
                &mut args,
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

fn launch_reduce(x: &Tensor, axis: usize, mean: bool) -> Result<Tensor> {
    let x_shape = x.shape();
    if axis >= x_shape.len() {
        return Err(Error::new(format!(
            "reduce axis {axis} out of range for shape {x_shape:?}"
        )));
    }
    let x_strides = x.strides();
    let reduce_len = x_shape[axis];
    let reduce_stride = x_strides[axis];

    let mut kept_shape = Vec::with_capacity(x_shape.len().saturating_sub(1));
    let mut kept_strides = Vec::with_capacity(x_shape.len().saturating_sub(1));
    for (idx, (&dim, &stride)) in x_shape.iter().zip(&x_strides).enumerate() {
        if idx != axis {
            kept_shape.push(dim);
            kept_strides.push(stride);
        }
    }

    let dtype = x.dtype();
    let mut out = Tensor::temporary(&kept_shape, dtype);
    let outputs = numel(&kept_shape).max(1);
    if reduce_len == 0 || outputs == 0 {
        return Ok(out);
    }

    let kept_rank = kept_shape.len().max(1);
    let k_extents = strided_extents(&kept_shape)?;
    let k_strides = strided_strides(&kept_strides)?;
    let r_extents = strided_extents(&[reduce_len])?;
    let r_strides = strided_strides(&[reduce_stride])?;

    let tile = reduce_len.max(1).next_power_of_two().min(STRIDED_BLOCK);
    let rows = STRIDED_BLOCK / tile;

    let mut constants: Vec<Constant> = vec![
        ("x", strided_pointer(dtype)),
        ("out", strided_pointer(dtype)),
        ("FUNCTION", Value::Text("sum")),
        ("ACCUMULATE", Value::Text(strided_accumulate(dtype))),
        ("KEPT", Value::from(kept_rank)),
        ("REDUCED", Value::Integer(1)),
        ("ROWS", Value::from(rows)),
        ("TILE", Value::from(tile)),
        ("PDL", Value::Bool(false)),
        ("num_warps", Value::Integer(4)),
    ];
    constants.extend(strided_words(&[
        "outputs", "length", "k1", "k2", "k3", "k4", "k5", "ks0", "ks1", "ks2", "ks3", "ks4",
        "ks5", "r1", "r2", "r3", "r4", "r5", "rs0", "rs1", "rs2", "rs3", "rs4", "rs5",
    ]));
    let program = compute::module(REDUCE_SOURCE, &constants)?;

    let mut args = Vec::with_capacity(26);
    args.push(Arg::Read(x));
    args.push(Arg::Write(&mut out));
    args.push(Arg::Integer(outputs));
    args.push(Arg::Integer(reduce_len));
    for d in k_extents {
        args.push(Arg::Integer(d));
    }
    for s in k_strides {
        args.push(Arg::Integer(s));
    }
    for d in r_extents {
        args.push(Arg::Integer(d));
    }
    for s in r_strides {
        args.push(Arg::Integer(s));
    }
    compute::launch(&program, Grid::linear(outputs.div_ceil(rows)), &mut args)?;

    if mean && reduce_len > 1 {
        return launch_unary_fn(&out, "affine", 1.0 / (reduce_len as f32), 0.0);
    }
    Ok(out)
}

struct BuiltinSum;
impl Kernel<Sum> for BuiltinSum {
    fn launch(&self, a: SumArgs<'_>) -> Result<()> {
        *a.out = launch_reduce(a.x, a.axis, false)?;
        Ok(())
    }
}

struct BuiltinMean;
impl Kernel<Mean> for BuiltinMean {
    fn launch(&self, a: MeanArgs<'_>) -> Result<()> {
        *a.out = launch_reduce(a.x, a.axis, true)?;
        Ok(())
    }
}

/// Launches `index.py._scatter_kernel` along `axis` (overwrite when `!adds`, accumulate when `adds`).
pub(crate) fn launch_scatter(
    src: &Tensor,
    indices: &Tensor,
    dst: &mut Tensor,
    axis: usize,
    adds: bool,
) -> Result<()> {
    let src_shape = src.shape();
    if axis >= src_shape.len() {
        return Err(Error::new(format!(
            "scatter axis {axis} out of range for shape {src_shape:?}"
        )));
    }
    let length = src_shape[axis];
    if numel(&src_shape) == 0 {
        return Ok(());
    }

    let dtype = src.dtype();
    let idx_dtype = indices.dtype();
    let src_strides = src.strides();
    let dst_strides = dst.strides();
    let idx_shape = indices.shape();
    let idx_strides_raw = indices.strides();

    // Broadcast 1-D indices along `axis` when indices are rank 1.
    let idx_full_strides: Vec<usize> = if idx_shape.len() == 1 && src_shape.len() > 1 {
        let mut s = vec![0usize; src_shape.len()];
        s[axis] = idx_strides_raw.first().copied().unwrap_or(1);
        s
    } else {
        idx_strides_raw
    };

    let mut col_shape = Vec::with_capacity(src_shape.len().saturating_sub(1));
    let mut s_col_strides = Vec::with_capacity(src_shape.len().saturating_sub(1));
    let mut i_col_strides = Vec::with_capacity(src_shape.len().saturating_sub(1));
    let mut t_col_strides = Vec::with_capacity(src_shape.len().saturating_sub(1));
    for idx in 0..src_shape.len() {
        if idx != axis {
            col_shape.push(src_shape[idx]);
            s_col_strides.push(src_strides[idx]);
            i_col_strides.push(idx_full_strides[idx]);
            t_col_strides.push(dst_strides[idx]);
        }
    }

    let columns = numel(&col_shape).max(1);
    let rank = col_shape.len().max(1);
    let c_extents = strided_extents(&col_shape)?;
    let s_strides = strided_strides(&s_col_strides)?;
    let i_strides = strided_strides(&i_col_strides)?;
    let t_strides = strided_strides(&t_col_strides)?;

    let mut constants: Vec<Constant> = vec![
        ("source", strided_pointer(dtype)),
        ("indices", strided_pointer(idx_dtype)),
        ("destination", strided_pointer(dtype)),
        ("ABSENT", Value::Integer(absent_sentinel(idx_dtype))),
        ("ADDS", Value::Bool(adds)),
        (
            "COMPUTE",
            Value::Text(if adds { strided_compute(dtype) } else { "int" }),
        ),
    ];
    constants.extend(strided_words(&[
        "columns",
        "length",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "i0",
        "i1",
        "i2",
        "i3",
        "i4",
        "i5",
        "t0",
        "t1",
        "t2",
        "t3",
        "t4",
        "t5",
        "source_step",
        "indices_step",
        "destination_step",
    ]));
    constants.extend(strided_traversal(rank));
    let program = compute::module(SCATTER_SOURCE, &constants)?;

    let mut args = Vec::with_capacity(31);
    args.push(Arg::Read(src));
    args.push(Arg::Read(indices));
    args.push(Arg::Write(dst));
    args.push(Arg::Integer(columns));
    args.push(Arg::Integer(length));
    for d in c_extents {
        args.push(Arg::Integer(d));
    }
    for s in s_strides {
        args.push(Arg::Integer(s));
    }
    for s in i_strides {
        args.push(Arg::Integer(s));
    }
    for s in t_strides {
        args.push(Arg::Integer(s));
    }
    args.push(Arg::Integer(src_strides[axis]));
    args.push(Arg::Integer(idx_full_strides[axis]));
    args.push(Arg::Integer(dst_strides[axis]));
    compute::launch(
        &program,
        Grid::linear(columns.div_ceil(STRIDED_BLOCK)),
        &mut args,
    )
}

struct BuiltinScatter;
impl Kernel<Scatter> for BuiltinScatter {
    fn launch(&self, a: ScatterArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        base::copy(out.handle(), a.x.handle())?;
        launch_scatter(a.src, a.indices, &mut out, a.axis, false)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinIndexAdd;
impl Kernel<IndexAdd> for BuiltinIndexAdd {
    fn launch(&self, a: IndexAddArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        base::copy(out.handle(), a.x.handle())?;
        launch_scatter(a.src, a.indices, &mut out, a.axis, true)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinMatmul;
impl Kernel<Matmul> for BuiltinMatmul {
    fn launch(&self, a: MatmulArgs<'_>) -> Result<()> {
        let lhs_shape = a.lhs.shape();
        let rhs_shape = a.rhs.shape();
        if lhs_shape.len() < 2 || rhs_shape.len() < 2 {
            return Err(Error::new(format!(
                "matmul expects rank >= 2 operands, got {lhs_shape:?} and {rhs_shape:?}"
            )));
        }
        let m = lhs_shape[lhs_shape.len() - 2];
        let k = lhs_shape[lhs_shape.len() - 1];
        let n = rhs_shape[rhs_shape.len() - 1];
        let mut out_shape = lhs_shape[..lhs_shape.len() - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let mut out = Tensor::temporary(&out_shape, a.lhs.dtype());
        if lhs_shape.len() == 2 && rhs_shape.len() == 2 && k == rhs_shape[0] {
            launch_gemm(a.lhs, a.rhs, None, &mut out, true, 1.0)?;
        } else {
            let batch: usize = lhs_shape[..lhs_shape.len() - 2].iter().product();
            let lhs_flat = a.lhs.reshape(&[batch, m, k])?;
            let rhs_flat = a.rhs.reshape(&[batch.min(rhs_shape[0]), k, n])?;
            let out_flat = out.reshape(&[batch, m, n])?;
            for b in 0..batch {
                let l = lhs_flat.narrow(0, b, 1)?.reshape(&[m, k])?;
                let r_idx = if rhs_flat.len() == 1 { 0 } else { b };
                let r = rhs_flat.narrow(0, r_idx, 1)?.reshape(&[k, n])?;
                let mut o = out_flat.narrow(0, b, 1)?.reshape(&[m, n])?;
                launch_gemm(&l, &r, None, &mut o, true, 1.0)?;
            }
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinToDevice;
impl Kernel<ToDevice> for BuiltinToDevice {
    fn launch(&self, a: ToDeviceArgs<'_>) -> Result<()> {
        let out = Tensor::temporary(&a.x.shape(), a.x.dtype());
        base::copy(out.handle(), a.x.handle())?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinUnary;
impl Kernel<Unary> for BuiltinUnary {
    fn launch(&self, a: UnaryArgs<'_>) -> Result<()> {
        let name = unary_name(a.function)?;
        *a.out = launch_unary_fn(a.x, name, 0.0, 0.0)?;
        Ok(())
    }
}

struct BuiltinBinary;
impl Kernel<Binary> for BuiltinBinary {
    fn launch(&self, a: BinaryArgs<'_>) -> Result<()> {
        *a.out = launch_binary(a.lhs, a.rhs, a.function)?;
        Ok(())
    }
}

struct BuiltinScalar;
impl Kernel<Scalar> for BuiltinScalar {
    fn launch(&self, a: ScalarArgs<'_>) -> Result<()> {
        let out = match a.function {
            binary::ADD => launch_unary_fn(a.x, "affine", 1.0, a.value)?,
            binary::SUB => launch_unary_fn(a.x, "affine", 1.0, -a.value)?,
            binary::MUL => launch_unary_fn(a.x, "affine", a.value, 0.0)?,
            binary::DIV => launch_unary_fn(a.x, "affine", 1.0 / a.value, 0.0)?,
            other => {
                let mut rhs = Tensor::temporary(&[1], a.x.dtype());
                launch_fill(&mut rhs, a.value)?;
                launch_binary(a.x, &rhs, other)?
            }
        };
        *a.out = out;
        Ok(())
    }
}

struct BuiltinZeros;
impl Kernel<Zeros> for BuiltinZeros {
    fn launch(&self, a: ZerosArgs<'_>) -> Result<()> {
        let shape = parse_extents(a.shape)?;
        let dtype = dtype_of(a.dtype)?;
        let mut out = Tensor::temporary(&shape, dtype);
        launch_fill(&mut out, 0.0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinConcat;
impl Kernel<Concat> for BuiltinConcat {
    fn launch(&self, a: ConcatArgs<'_>) -> Result<()> {
        let Some(first) = a.inputs.first() else {
            return Err(Error::new("concat requires at least one input tensor"));
        };
        let mut out_shape = first.shape();
        if a.axis >= out_shape.len() {
            return Err(Error::new(format!(
                "concat axis {} out of range for shape {out_shape:?}",
                a.axis
            )));
        }
        let dtype = first.dtype();
        for input in &a.inputs[1..] {
            let shape = input.shape();
            if shape.len() != out_shape.len() {
                return Err(Error::new(format!(
                    "concat rank mismatch: {out_shape:?} vs {shape:?}"
                )));
            }
            out_shape[a.axis] += shape[a.axis];
        }
        let out = Tensor::temporary(&out_shape, dtype);
        let mut offset = 0usize;
        for input in a.inputs {
            let extent = input.shape()[a.axis];
            if extent > 0 {
                let slice = out.narrow(a.axis, offset, extent)?;
                base::copy(slice.handle(), input.handle())?;
                offset += extent;
            }
        }
        let _ = contiguous_strides(&out_shape);
        *a.out = out;
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<Cast>("", BuiltinCast);
    register::kernel::<Take>("", BuiltinTake);
    register::kernel::<SliceSet>("", BuiltinSliceSet);
    register::kernel::<BroadcastAdd>("", BuiltinBroadcastAdd);
    register::kernel::<BroadcastSub>("", BuiltinBroadcastSub);
    register::kernel::<BroadcastMul>("", BuiltinBroadcastMul);
    register::kernel::<BroadcastDiv>("", BuiltinBroadcastDiv);
    register::kernel::<WhereCond>("", BuiltinWhereCond);
    register::kernel::<Sum>("", BuiltinSum);
    register::kernel::<Scatter>("", BuiltinScatter);
    register::kernel::<IndexAdd>("", BuiltinIndexAdd);
    register::kernel::<Matmul>("", BuiltinMatmul);
    register::kernel::<ToDevice>("", BuiltinToDevice);
    register::kernel::<Unary>("", BuiltinUnary);
    register::kernel::<Binary>("", BuiltinBinary);
    register::kernel::<Scalar>("", BuiltinScalar);
    register::kernel::<Mean>("", BuiltinMean);
    register::kernel::<Zeros>("", BuiltinZeros);
    register::kernel::<Concat>("", BuiltinConcat);
}
