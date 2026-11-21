//! The weight-only product's kernel: `dequant_gemm`, a program of one Triton source
//! (`dequant_gemm.py`) that decodes its weight's tiles in registers and multiplies them with the
//! 16-bit activation.
//!
//! The tile is chosen from the extents a bucket fixes, never from data: a product of at most
//! sixteen activation rows (a decode step's) takes sixteen-row tiles, a wider one 32-row tiles,
//! each 64 output columns stepping 64 elements of the contraction, so every replay of a captured
//! bucket launches the programs its capture compiled. The tiles are the fastest of a sweep over
//! Qwen3.6-35B-A3B's projections and experts on a GB200
//! (`artifacts/stages/2/case-packages/dequant-kernels/`).

use ops::compute::{self, Arg, File, Source, Value};
use ops::dequant::{DequantGemm, DequantGemmArgs, Packing};
use ops::fp4::{BLOCK_ELEMENTS, require_byte_scale};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// The source of every weight-only product.
const FILES: &[File] = &[File {
    path: "dequant_gemm.py",
    text: include_str!("dequant_gemm.py"),
}];

/// `dequant_gemm`'s program.
const DENSE: Source = Source::Triton {
    files: FILES,
    module: "dequant_gemm",
    kernel: "_dequant_gemm_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<DequantGemm, _>(crate::PACKAGE, "", DenseTriton);
}

/// The output columns a program covers.
const BLOCK_N: u64 = 64;

/// A program's tile for a product of `rows` activation rows: `(rows, contraction elements an
/// NVFP4 program decodes a step, warps, pipeline stages)`.
const fn tile(rows: u64) -> (u64, u64, i64, i64) {
    if rows <= 16 {
        (16, 64, 4, 3)
    } else {
        (32, 64, 4, 3)
    }
}

/// The `(BLOCK_K, BLOCK_ROWS)` constants of `packing` over a contraction of `k`: an NVFP4
/// program decodes eight block scales a step, an FP8 program one block's columns, and reads
/// each output column's scale of its block of rows.
///
/// # Errors
///
/// A contraction that is not whole sixteen-element blocks (NVFP4), or a block that is not a
/// power of two of at least sixteen columns (FP8), which no tensor-core step covers.
fn steps(operator: &'static str, packing: Packing, k: u64, nvfp4_step: u64) -> Result<(u64, u64)> {
    match packing {
        Packing::Nvfp4 => {
            if !k.is_multiple_of(u64::from(BLOCK_ELEMENTS)) {
                return Err(Error::argument(
                    operator,
                    format!("a contraction of {k} elements is not whole sixteen-element blocks"),
                ));
            }
            Ok((nvfp4_step, 1))
        }
        Packing::Fp8Blocks { rows, columns } => {
            if !columns.is_power_of_two() || columns < 16 || rows == 0 {
                return Err(Error::argument(
                    operator,
                    format!(
                        "blocks of {rows} by {columns}: a block's columns are a power of two of \
                         at least sixteen, which one tensor-core step covers"
                    ),
                ));
            }
            Ok((u64::from(columns), u64::from(rows)))
        }
    }
}

/// Refuses an activation type a weight-only product does not read.
fn require_half(operator: &'static str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::BF16 | DType::F16) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!(
            "{} activations; a weight-only product reads BF16 or FP16",
            abi::name(dtype)
        ),
    ))
}

/// Checks one encoded matrix, or a stack of `experts` of them, of `n` rows over `k` elements:
/// `values` and `scales` contiguous in `packing`'s extents and types. Returns the values'
/// Triton pointer type.
fn require_encoded(
    operator: &'static str,
    (values, scales): (&Operand, &Operand),
    experts: Option<u64>,
    (n, k): (u64, u64),
    packing: Packing,
) -> Result<&'static str> {
    let lead: Vec<u64> = experts.into_iter().collect();
    let with = |rest: &[u64]| -> Vec<u64> { lead.iter().chain(rest).copied().collect() };

    let pointer = match packing {
        Packing::Nvfp4 => {
            values.require_shape(operator, &with(&[n, k / 2]))?;
            values.require_row(operator, DType::U8, k / 2)?;
            scales.require_shape(operator, &with(&[n, k / 16]))?;
            require_byte_scale(operator, scales, k / 16)?;
            "*u8"
        }
        Packing::Fp8Blocks { rows, columns } => {
            values.require_shape(operator, &with(&[n, k]))?;
            values.require_row(operator, DType::F8E4M3, k)?;
            let blocks = [n.div_ceil(u64::from(rows)), k.div_ceil(u64::from(columns))];
            scales.require_shape(operator, &with(&blocks))?;
            scales.require_row(operator, DType::F32, blocks[1])?;
            "*fp8e4nv"
        }
    };
    for (what, operand) in [("values", values), ("scales", scales)] {
        if !operand.is_row_major() {
            return Err(Error::argument(
                operator,
                format!("the encoded weight's {what} are not contiguous"),
            ));
        }
    }
    Ok(pointer)
}

/// Checks the tensor scales `packing` reads: `[1]` or `[projections, experts]` F32 for NVFP4,
/// none for FP8 blocks.
fn require_tensor_scales(
    operator: &'static str,
    scales: Option<&Operand>,
    dims: &[u64],
    packing: Packing,
) -> Result<()> {
    match (packing, scales) {
        (Packing::Nvfp4, Some(scales)) => {
            scales.require_shape(operator, dims)?;
            scales.require_row(operator, DType::F32, dims[dims.len() - 1])
        }
        (Packing::Nvfp4, None) => Err(Error::argument(
            operator,
            "an NVFP4 weight is multiplied by its tensor scale, and none is given".to_owned(),
        )),
        (Packing::Fp8Blocks { .. }, None) => Ok(()),
        (Packing::Fp8Blocks { .. }, Some(_)) => Err(Error::argument(
            operator,
            "FP8 blocks carry every scale in their table: no tensor scale is read".to_owned(),
        )),
    }
}

/// Refuses operands whose element offsets do not fit the kernels' 32-bit row arithmetic.
fn require_offsets(operator: &'static str, widest: u64) -> Result<()> {
    if widest > i32::MAX as u64 {
        return Err(Error::argument(
            operator,
            format!("the operands span {widest} elements, past the kernel's 32-bit offsets"),
        ));
    }
    Ok(())
}

/// `dequant_gemm` on its Triton program.
struct DenseTriton;

impl Kernel<DequantGemm> for DenseTriton {
    fn launch(&self, args: DequantGemmArgs) -> Result<()> {
        const NAME: &str = "dequant_gemm";

        let dtype = args.input.dtype;
        require_half(NAME, dtype)?;
        args.input.require_rank(NAME, 2)?;
        let (m, k) = (args.input.dim(0), args.input.dim(1));
        args.input.require_row(NAME, dtype, k)?;
        let stride = args.input.stride(0);

        args.values.require_rank(NAME, 2)?;
        let n = args.values.dim(0);
        let (block_m, nvfp4_step, warps, stages) = tile(m);
        let (block_k, block_rows) = steps(NAME, args.packing, k, nvfp4_step)?;
        let values = require_encoded(
            NAME,
            (&args.values, &args.scales),
            None,
            (n, k),
            args.packing,
        )?;
        require_tensor_scales(NAME, args.tensor_scale.as_ref(), &[1], args.packing)?;

        args.out.require_shape(NAME, &[m, n])?;
        args.out.require_row(NAME, dtype, n)?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the output is not contiguous".to_owned(),
            ));
        }
        if let Some(bias) = &args.bias {
            bias.require_shape(NAME, &[n])?;
            bias.require_row(NAME, dtype, n)?;
        }
        require_offsets(NAME, (m * stride).max(m * n).max(n * k))?;

        let module = compute::module(
            &DENSE,
            &[
                ("x_ptr", pointer(dtype, stride.is_multiple_of(8))),
                ("values_ptr", Value::aligned(values)),
                ("scales_ptr", scale_pointer(args.packing)),
                ("tensor_scale_ptr", Value::of("*fp32")),
                ("bias_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, true)),
                ("m", Value::of("i32")),
                ("n", crate::triton::extent(n)),
                ("k", Value::aligned("i32")),
                ("x_row_stride", crate::triton::extent(stride)),
                ("PACKING", args.packing.as_str().into()),
                ("BIAS", args.bias.is_some().into()),
                ("BLOCK_M", block_m.into()),
                ("BLOCK_N", BLOCK_N.into()),
                ("BLOCK_K", block_k.into()),
                ("BLOCK_ROWS", block_rows.into()),
                ("num_warps", warps.into()),
                ("num_stages", stages.into()),
            ],
        )?;

        // An unread port takes the output's address: a program compiled without a bias or a
        // tensor scale never loads it.
        let bias = args.bias.as_ref().unwrap_or(&args.out);
        let tensor_scale = args.tensor_scale.as_ref().unwrap_or(&args.out);
        compute::launch(
            &module,
            LaunchGrid::new([m.div_ceil(block_m), n.div_ceil(BLOCK_N), 1])?,
            &mut [
                Arg::Read(&args.input),
                Arg::Read(&args.values),
                Arg::Read(&args.scales),
                Arg::Read(tensor_scale),
                Arg::Read(bias),
                Arg::Write(&args.out),
                Arg::I32(m as i32),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                Arg::I32(stride as i32),
            ],
        )
    }
}

/// The Triton pointer type of `packing`'s scales: one-byte E4M3 block scales (read as E4M3
/// whether the export labels them so or as raw bytes), or FP32 block scales.
fn scale_pointer(packing: Packing) -> Value {
    match packing {
        Packing::Nvfp4 => Value::of("*fp8e4nv"),
        Packing::Fp8Blocks { .. } => Value::aligned("*fp32"),
    }
}
