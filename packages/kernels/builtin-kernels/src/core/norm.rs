//! Local normalization and fused residual-normalization kernels (`rms_norm`, `add_rms_norm`,
//! `gated_residual_norm`, `gated_rms_norm`).

use hlse::compute::{Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, compute, register};
use layers::ops::{
    AddRmsNorm, AddRmsNormArgs, GatedResidualNorm, GatedResidualNormArgs, GatedRmsNorm,
    GatedRmsNormArgs, RmsNorm, RmsNormArgs,
};

use crate::triton::{
    F32_ARG, I64_ARG, U32_ARG, capability_at_least, cols, extent, multiprocessors, numel, ptr,
    ptr_unaligned, row_major, row_stride, row_tile, row_warps, rows,
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "rms_norm.py",
        "element/norm/rms_norm.py"
    )],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const ADD_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "add_rms_norm_inplace.py",
        "norm/add_rms_norm_inplace.py"
    )],
    module: "add_rms_norm_inplace",
    kernel: "_add_rms_norm_inplace_kernel",
};

const GATED_RESIDUAL_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "gated_residual_norm.py",
        "element/residual/gated_residual_norm.py"
    )],
    module: "gated_residual_norm",
    kernel: "_gated_residual_norm_kernel",
};

const GATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "gated_rms_norm.py",
        "element/norm/gated_rms_norm.py"
    )],
    module: "gated_rms_norm",
    kernel: "_gated_rms_norm_kernel",
};

const RMS_NORM_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("rms_norm_cuda.cu", "norm/rms_norm_cuda.cu"),
        hlse::kernel_file!("rms_norm_build.py", "norm/rms_norm_build.py"),
    ],
    module: "rms_norm_build",
};

pub(super) struct BuiltinRmsNorm;
impl Kernel<RmsNorm> for BuiltinRmsNorm {
    fn launch(&self, a: RmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let gain = numel(&a.weight.shape());
        let groups = gain.checked_div(columns).unwrap_or(1).max(1);
        if groups == 1
            && columns <= 8192
            && columns.is_multiple_of(8)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
            && row_major(&shape, &a.x.strides())
            && row_major(&a.weight.shape(), &a.weight.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let program = compute::module(
                RMS_NORM_CUDA_SOURCE,
                &[("KERNEL", Value::Text("hlse_rms_norm_bf16"))],
            )?;
            return compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Write(a.out),
                    Arg::from(num_rows),
                    Arg::from(columns as i32),
                    Arg::from(a.eps),
                    Arg::from(i32::from(a.centred)),
                ],
            );
        }
        let tile = row_tile(columns);
        let constants: [Constant; 10] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("CENTRED", Value::Bool(a.centred)),
            ("GROUPS", Value::from(groups)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

pub(super) struct BuiltinAddRmsNorm;
impl Kernel<AddRmsNorm> for BuiltinAddRmsNorm {
    fn launch(&self, a: AddRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let tile = row_tile(columns);
        // Pass `a.residual` once as `Arg::Write` (exclusive read-write access) so the Triton
        // kernel updates the residual stream in place without violating `Handles` non-aliasing
        // or allocating a temporary buffer and copying it back.
        let constants: [Constant; 10] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("r_ptr", ptr(a.residual.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("CENTRED", Value::Bool(a.centred)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(ADD_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Write(a.residual),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

/// `gated_residual_norm` (`element/residual/gated_residual_norm.py`): one program a row, the
/// row one tile.
pub(super) struct BuiltinGatedResidualNorm;
impl Kernel<GatedResidualNorm> for BuiltinGatedResidualNorm {
    fn launch(&self, a: GatedResidualNormArgs<'_>) -> Result<()> {
        let shape = a.residual.shape();
        let (num_rows, columns) = (rows(&shape), cols(&shape));
        let branch = a.branch.is_bound();
        let shared = branch && a.shared.is_bound();
        if a.residual.dtype() != DType::F32 || a.next.shape() != shape {
            return Err(Error::new(format!(
                "gated_residual_norm keeps an F32 residual {shape:?} and writes the next input of \
                 its extents, not {} and {:?}",
                a.residual.dtype().name(),
                a.next.shape()
            )));
        }
        for (name, tensor, read) in [("branch", a.branch, branch), ("shared", a.shared, shared)] {
            if read && (tensor.shape() != shape || tensor.dtype() != DType::Bf16) {
                return Err(Error::new(format!(
                    "gated_residual_norm reads a BF16 {name} {shape:?}, not {} {:?}",
                    tensor.dtype().name(),
                    tensor.shape()
                )));
            }
        }
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }

        // Vectorized 1-CTA-per-row Blackwell PDL CUDA path (`norm/rms_norm_cuda.cu`): preloads
        // FP32 weights via `__ldg` and precomputes `sigmoid(gate)`/`r(gate)` before the PDL wait.
        let contig_row = |t: &Tensor| t.strides() == [columns, 1];
        let fast_cuda = columns <= 8192
            && columns.is_multiple_of(8)
            && a.next.dtype() == DType::Bf16
            && a.next_weight.dtype() == DType::F32
            && a.next_weight.strides() == [1]
            && contig_row(a.residual)
            && contig_row(a.next)
            && (!branch
                || (contig_row(a.branch)
                    && a.post_weight.dtype() == DType::F32
                    && a.post_weight.strides() == [1]
                    && a.gate.dtype() == DType::F32
                    && a.gate.strides() == [1]))
            && (!shared
                || (contig_row(a.shared)
                    && a.shared_weight.dtype() == DType::F32
                    && a.shared_weight.strides() == [1]));
        if fast_cuda && capability_at_least(9, 0) {
            // For `4097..=8192`, `w32` (1024 threads, 1 CTA/SM) stays 100% register-resident in
            // one wave up to one CTA per SM; above that `w16c2` (512 threads, <=64 regs,
            // 2 CTAs/SM) halves wave count and beats both `w32` and Triton.
            let wide_chunked = num_rows > multiprocessors()?;
            let kernel = match (branch, shared, columns, wide_chunked) {
                (false, _, ..=2048, _) => "hlse_gated_residual_norm_plain_w8_bf16",
                (false, _, ..=4096, _) => "hlse_gated_residual_norm_plain_w16_bf16",
                (false, _, _, false) => "hlse_gated_residual_norm_plain_w32_bf16",
                (false, _, _, true) => "hlse_gated_residual_norm_plain_w16c2_bf16",
                (true, false, ..=2048, _) => "hlse_gated_residual_norm_branch_w8_bf16",
                (true, false, ..=4096, _) => "hlse_gated_residual_norm_branch_w16_bf16",
                (true, false, _, false) => "hlse_gated_residual_norm_branch_w32_bf16",
                (true, false, _, true) => "hlse_gated_residual_norm_branch_w16c2_bf16",
                (true, true, ..=2048, _) => "hlse_gated_residual_norm_shared_w8_bf16",
                (true, true, ..=4096, _) => "hlse_gated_residual_norm_shared_w16_bf16",
                (true, true, _, false) => "hlse_gated_residual_norm_shared_w32_bf16",
                (true, true, _, true) => "hlse_gated_residual_norm_shared_w16c2_bf16",
            };
            let program =
                compute::module(RMS_NORM_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            let opt_read = |tensor, present: bool| match present {
                true => Arg::Read(tensor),
                false => Arg::from(0),
            };
            return compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    opt_read(a.branch, branch),
                    opt_read(a.shared, shared),
                    opt_read(a.shared_weight, shared),
                    opt_read(a.post_weight, branch),
                    opt_read(a.gate, branch),
                    Arg::Write(a.residual),
                    Arg::Read(a.next_weight),
                    Arg::Write(a.next),
                    Arg::from(num_rows),
                    Arg::from(columns),
                    Arg::from(a.eps),
                ],
            );
        }

        // An operand the program does not read is passed as one it does: the residual, whose
        // pointer type the program's constants state, is never dereferenced through it.
        let unread = |tensor: &'_ Tensor, read: bool| -> Value {
            match read {
                true => ptr(tensor.dtype()),
                false => ptr(DType::F32),
            }
        };
        let tile = columns.next_power_of_two();
        let constants: [Constant; 16] = [
            ("branch_ptr", unread(a.branch, branch)),
            ("shared_ptr", unread(a.shared, shared)),
            ("shared_weight_ptr", ptr(DType::F32)),
            ("post_weight_ptr", ptr(DType::F32)),
            ("gate_ptr", ptr(DType::F32)),
            ("residual_ptr", ptr(DType::F32)),
            ("next_weight_ptr", ptr(a.next_weight.dtype())),
            ("next_ptr", ptr(a.next.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BRANCH", Value::Bool(branch)),
            ("SHARED", Value::Bool(shared)),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            (
                "num_warps",
                Value::Integer(if tile >= 4096 { 16 } else { row_warps(tile) }),
            ),
            ("num_stages", Value::Integer(1)),
        ];
        let program = compute::module(GATED_RESIDUAL_NORM_SOURCE, &constants)?;
        let next_weight = a.next_weight;
        let pick = |tensor, read: bool| match read {
            true => Arg::Read(tensor),
            false => Arg::Read(next_weight),
        };
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                pick(a.branch, branch),
                pick(a.shared, shared),
                pick(a.shared_weight, shared),
                pick(a.post_weight, branch),
                pick(a.gate, branch),
                Arg::Write(a.residual),
                Arg::Read(a.next_weight),
                Arg::Write(a.next),
                Arg::from(columns),
                Arg::from(a.eps),
            ],
        )
    }
}

struct BuiltinGatedRmsNorm;
impl Kernel<GatedRmsNorm> for BuiltinGatedRmsNorm {
    fn launch(&self, a: GatedRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let gate_shape = a.gate.shape();
        let (heads, gate_token_stride, gate_ptr) = if shape.len() == 3
            && gate_shape.len() == 2
            && gate_shape[0] == shape[0]
            && gate_shape[1] == shape[1] * columns
        {
            (shape[1], row_stride(a.gate), ptr_unaligned(a.gate.dtype()))
        } else {
            (1, columns, ptr(a.gate.dtype()))
        };
        let tile = row_tile(columns);
        let constants: [Constant; 12] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("gate_ptr", gate_ptr),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("heads", U32_ARG),
            ("gate_token_stride", I64_ARG),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("SIGMOID", Value::Bool(a.sigmoid)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(GATED_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.gate),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::from(columns),
                Arg::from(heads),
                Arg::from(gate_token_stride),
                Arg::from(a.eps),
            ],
        )
    }
}

pub(super) fn register() {
    register::kernel::<RmsNorm>("", BuiltinRmsNorm);
    register::kernel::<AddRmsNorm>("", BuiltinAddRmsNorm);
    register::kernel::<GatedResidualNorm>("", BuiltinGatedResidualNorm);
    register::kernel::<GatedRmsNorm>("", BuiltinGatedRmsNorm);
}
