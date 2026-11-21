//! Another representation of the weights: every BF16 tensor of the checkpoint is held on the
//! device as FP16, and the matrix products over FP16 weights are this package's.
//!
//! The package registers two kernels and touches no model. Loading a weight is the operator
//! `load`, whose key is the stored element type, so the kernel at `load/bf16` decides what a BF16
//! weight is loaded as: here FP16, the stored tensor read converted (the base reads a weight of
//! the checkpoint in the type the first operator over it asks, so only the FP16 copy reaches the
//! device). A matrix product resolves its kernel by its weight's element type, so the kernel at
//! `gemm/f16` computes with what `load` made: a Triton product (`gemm_f16.py`). A routed layer's
//! expert stacks are read through `load` too, and the base's grouped products compute over FP16
//! stacks as over BF16 ones. The model's activations follow the weights it reads, its embedding
//! table among them, so the model computes in FP16 throughout, as a checkpoint served in FP16
//! is.

use layers::ops::{Gemm, GemmArgs, TensorExt, WeightOrder};
use uniserve::checkpoint::{Load, LoadArgs};
use uniserve::compute::{self, Arg, Constant, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::DType;
use uniserve::{Error, Result, register};

/// The product's source: the Triton function `_gemm_f16_kernel` of the module `gemm_f16`.
const SOURCE: Source = Source::Triton {
    files: &[uniserve::kernel_file!("gemm_f16.py", "gemm_f16.py")],
    module: "gemm_f16",
    kernel: "_gemm_f16_kernel",
};

/// Loads a BF16 tensor of the checkpoint as FP16: the base reads it converted.
pub struct HalfOnLoad;

impl Kernel<Load> for HalfOnLoad {
    fn launch(&self, arguments: LoadArgs<'_>) -> Result<()> {
        let stored = arguments
            .weights
            .stored(arguments.parallel, arguments.shape, DType::F16)?;
        let expected = arguments.weights.extents(arguments.shape);
        if stored.shape() != expected || stored.dtype() != DType::F16 {
            return Err(Error::new(format!(
                "weight `{}` reads as {:?} {:?}, expected {:?} F16",
                arguments.weights.path(),
                stored.shape(),
                stored.dtype(),
                expected
            )));
        }
        *arguments.loaded = Some(stored);
        Ok(())
    }
}

/// `out = x · weightᵀ` over an FP16 weight, `[n, k]` as a checkpoint stores a projection.
pub struct HalfGemm;

/// A program's tile for a product of `rows` rows: `(rows, output columns, contraction
/// elements, warps, pipeline stages)`. A decode step's few rows take a narrow tile that spreads
/// the weight's columns over many programs; a prompt's take a square one.
const fn tile(rows: usize) -> (usize, usize, usize, i64, i64) {
    if rows <= 16 {
        (16, 64, 128, 4, 4)
    } else if rows <= 128 {
        (64, 128, 64, 4, 3)
    } else {
        (128, 128, 64, 8, 3)
    }
}

/// Triton's name of a pointer to elements of `dtype`, aligned.
fn pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        other => {
            return Err(Error::new(format!(
                "gemm/f16 multiplies BF16 or FP16 rows, not {}",
                other.name()
            )));
        }
    };
    Ok(Value::Type {
        name,
        aligned: true,
    })
}

impl Kernel<Gemm> for HalfGemm {
    fn launch(&self, arguments: GemmArgs<'_>) -> Result<()> {
        let GemmArgs {
            input: x,
            weight,
            bias,
            out,
            alpha,
            order,
        } = arguments;
        if bias.is_some() || (alpha - 1.0).abs() > 0.0 || order != WeightOrder::NxK {
            return Err(Error::new(
                "gemm/f16 supports only NxK products without bias and with alpha = 1.0",
            ));
        }

        let (&[n, k], Some(&width)) = (weight.shape().as_slice(), x.shape().last()) else {
            return Err(Error::new(format!(
                "gemm/f16 of rows of {:?} by a weight of {:?}: a weight is a matrix",
                x.shape(),
                weight.shape()
            )));
        };
        if width != k || k == 0 {
            return Err(Error::new(format!(
                "gemm/f16 of rows of {:?} by a weight of [{n}, {k}]",
                x.shape()
            )));
        }
        let m = x.shape().iter().product::<usize>() / k;
        if m == 0 || n == 0 {
            return Ok(());
        }

        // The program reads the rows one after another, `k` elements apart.
        let rows = x.contiguous()?;
        let (block_m, block_n, block_k, warps, stages) = tile(m);
        let aligned = |extent: usize| Value::Type {
            name: "i32",
            aligned: extent.is_multiple_of(16),
        };
        let constants: [Constant; 12] = [
            ("x_ptr", pointer(rows.dtype())?),
            ("w_ptr", pointer(DType::F16)?),
            ("out_ptr", pointer(rows.dtype())?),
            (
                "m",
                Value::Type {
                    name: "i32",
                    aligned: false,
                },
            ),
            ("n", aligned(n)),
            ("k", aligned(k)),
            ("BLOCK_M", Value::from(block_m)),
            ("BLOCK_N", Value::from(block_n)),
            ("BLOCK_K", Value::from(block_k)),
            ("num_warps", Value::Integer(warps)),
            ("num_stages", Value::Integer(stages)),
            ("GROUP", Value::from(8_usize)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        compute::launch(
            &module,
            Grid::linear(m.div_ceil(block_m) * n.div_ceil(block_n)),
            &mut [
                Arg::Read(&rows),
                Arg::Read(weight),
                Arg::Write(out),
                Arg::from(m),
                Arg::from(n),
                Arg::from(k),
            ],
        )
    }
}

/// Registers the representation: how BF16 safetensors weights load as FP16, and how they multiply.
pub fn register() {
    register::kernel::<Load>("safetensors/bf16", HalfOnLoad);
    register::kernel::<Gemm>("f16", HalfGemm);
}
