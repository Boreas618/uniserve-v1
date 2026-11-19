//! The per-tensor FP8 product's kernels: the encode of a 16-bit activation into E4M3 codes and the
//! product over two encodings, each a Triton program.

use ops::compute::{self, Arg, File, Source, Value};
use ops::fp8::{Fp8Gemm, Fp8GemmArgs, Fp8Quantize, Fp8QuantizeArgs, VECTOR};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// `fp8_quantize`'s Triton program.
const QUANTIZE: Source = Source::Triton {
    files: &[File {
        path: "fp8_quantize.py",
        text: include_str!("fp8_quantize.py"),
    }],
    module: "fp8_quantize",
    kernel: "_fp8_quantize_kernel",
};

/// `fp8_gemm`'s Triton program.
const GEMM: Source = Source::Triton {
    files: &[File {
        path: "fp8_gemm.py",
        text: include_str!("fp8_gemm.py"),
    }],
    module: "fp8_gemm",
    kernel: "_fp8_gemm_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Fp8Quantize, _>(crate::PACKAGE, "", QuantizeTriton);
    registry.kernel::<Fp8Gemm, _>(crate::PACKAGE, "", GemmTriton);
}

/// The elements of a row one encode program covers.
const QUANTIZE_BLOCK: u64 = 1024;

/// The tile a product's program covers, `(rows, output columns, contraction elements)`: one
/// program set serves every projection.
const GEMM_TILE: (u64, u64, u64) = (128, 128, 128);

/// Refuses a contraction of `k` elements or an activation's row stride that is not whole
/// vectors.
fn require_vectors(operator: &'static str, k: u64, stride: u64) -> Result<()> {
    if !k.is_multiple_of(VECTOR) || !stride.is_multiple_of(VECTOR) {
        return Err(Error::argument(
            operator,
            format!(
                "a contraction of {k} elements with rows {stride} apart is not whole vectors of \
                 {VECTOR}"
            ),
        ));
    }
    Ok(())
}

/// Refuses an output or a code element type a product does not write.
fn require_half(operator: &'static str, what: &str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::BF16 | DType::F16) {
        return Ok(());
    }
    Err(Error::argument(
        operator,
        format!("{} {what}; E4M3 pairs with BF16 or FP16", abi::name(dtype)),
    ))
}

/// `fp8_quantize` on its Triton program.
struct QuantizeTriton;

impl Kernel<Fp8Quantize> for QuantizeTriton {
    fn launch(&self, args: Fp8QuantizeArgs) -> Result<()> {
        const NAME: &str = "fp8_quantize";

        let dtype = args.input.dtype;
        require_half(NAME, "activations", dtype)?;
        args.input.require_rank(NAME, 2)?;
        let (m, k) = (args.input.dim(0), args.input.dim(1));
        args.input.require_row(NAME, dtype, k)?;
        let stride = args.input.stride(0);
        require_vectors(NAME, k, stride)?;
        args.out.require_shape(NAME, &[m, k])?;
        args.out.require_row(NAME, DType::F8E4M3, k)?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the codes are not contiguous".to_owned(),
            ));
        }
        args.encode.require_shape(NAME, &[1])?;
        args.encode.require_row(NAME, DType::F32, 1)?;

        // The rows start on whole vectors, which every pointer and word is stated to be.
        let module = compute::module(
            &QUANTIZE,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("out_ptr", Value::aligned("*fp8e4nv")),
                ("k", Value::aligned("i64")),
                ("x_row_stride", Value::aligned("i64")),
                ("encode_ptr", Value::of("*fp32")),
                ("BLOCK", QUANTIZE_BLOCK.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // One row a grid row, its blocks across the grid's columns.
        compute::launch(
            &module,
            LaunchGrid::new([m, k.div_ceil(QUANTIZE_BLOCK), 1])?,
            &mut [
                Arg::Read(&args.input),
                Arg::Write(&args.out),
                Arg::I64(k as i64),
                Arg::I64(stride as i64),
                Arg::Read(&args.encode),
            ],
        )
    }
}

/// `fp8_gemm` on its Triton program.
struct GemmTriton;

impl Kernel<Fp8Gemm> for GemmTriton {
    fn launch(&self, args: Fp8GemmArgs) -> Result<()> {
        const NAME: &str = "fp8_gemm";

        let dtype = args.out.dtype;
        require_half(NAME, "outputs", dtype)?;
        args.weight.require_rank(NAME, 2)?;
        let (n, k) = (args.weight.dim(0), args.weight.dim(1));
        args.weight.require_row(NAME, DType::F8E4M3, k)?;
        if !args.weight.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the weight is not contiguous".to_owned(),
            ));
        }
        args.input.require_rank(NAME, 2)?;
        args.input.require_row(NAME, DType::F8E4M3, k)?;
        let stride = args.input.stride(0);
        require_vectors(NAME, k, stride)?;
        let m = args.input.dim(0);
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
        args.alpha.require_shape(NAME, &[1])?;
        args.alpha.require_row(NAME, DType::F32, 1)?;
        let widest = (m * stride).max(m * n).max(n * k);
        if widest > i32::MAX as u64 {
            return Err(Error::argument(
                NAME,
                format!("the operands span {widest} elements, past the kernel's 32-bit offsets"),
            ));
        }

        let (block_m, block_n, block_k) = GEMM_TILE;
        // Eight warps once an output tile reaches 8192 elements.
        let warps: i64 = if block_m * block_n >= 8192 { 8 } else { 4 };
        let module = compute::module(
            &GEMM,
            &[
                ("x_ptr", Value::aligned("*fp8e4nv")),
                ("w_ptr", Value::aligned("*fp8e4nv")),
                ("bias_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, true)),
                ("m", Value::of("i32")),
                ("n", Value::of("i32")),
                ("k", Value::aligned("i32")),
                ("x_row_stride", Value::aligned("i32")),
                ("alpha_ptr", Value::of("*fp32")),
                ("BLOCK_M", block_m.into()),
                ("BLOCK_N", block_n.into()),
                ("BLOCK_K", block_k.into()),
                ("BIAS", args.bias.is_some().into()),
                ("num_warps", warps.into()),
            ],
        )?;

        // A program compiled without a bias never reads its bias port; the output stands in.
        let bias = args.bias.as_ref().unwrap_or(&args.out);
        compute::launch(
            &module,
            LaunchGrid::new([m.div_ceil(block_m), n.div_ceil(block_n), 1])?,
            &mut [
                Arg::Read(&args.input),
                Arg::Read(&args.weight),
                Arg::Read(bias),
                Arg::Write(&args.out),
                Arg::I32(m as i32),
                Arg::I32(n as i32),
                Arg::I32(k as i32),
                Arg::I32(stride as i32),
                Arg::Read(&args.alpha),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use ops::Operand;
    use platform::DevicePtr;

    use super::*;

    fn operand(dtype: DType, dims: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), dtype, dims, strides)
    }

    #[test]
    fn a_product_and_an_encode_take_whole_vectors_of_their_rows() {
        let product = |k: u64, stride: u64| {
            crate::testing::meta(|| {
                ops::call::<Fp8Gemm>(Fp8GemmArgs {
                    input: operand(DType::F8E4M3, &[4, k], &[stride, 1]),
                    weight: operand(DType::F8E4M3, &[8, k], &[k, 1]),
                    bias: None,
                    out: operand(DType::BF16, &[4, 8], &[8, 1]),
                    alpha: operand(DType::F32, &[1], &[1]),
                })
            })
        };
        product(64, 64).unwrap();
        product(64, 96).unwrap();
        for (k, stride) in [(40, 40), (64, 72)] {
            let refusal = product(k, stride).unwrap_err().to_string();
            assert!(refusal.contains("not whole vectors of 16"), "{refusal}");
        }

        let encode = |k: u64| {
            crate::testing::meta(|| {
                ops::call::<Fp8Quantize>(Fp8QuantizeArgs {
                    input: operand(DType::BF16, &[4, k], &[k, 1]),
                    out: operand(DType::F8E4M3, &[4, k], &[k, 1]),
                    encode: operand(DType::F32, &[1], &[1]),
                })
            })
        };
        encode(48).unwrap();
        assert!(encode(40).is_err());
    }
}
