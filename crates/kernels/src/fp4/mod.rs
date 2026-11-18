//! The kernels of `ops::fp4`: the NVFP4 encode on Triton and the packed product on CuTe DSL.
//!
//! `nvfp4_quantize` is one Triton program per row: the row's factor, its packed E2M1 codes and its
//! E4M3 block scales, the bytes FlashInfer's encoder writes. `nvfp4_gemm` is CUTLASS's
//! block-scaled dense FP4 product, a native module compiled for one problem of whole tiles: a CTA
//! computes a 128x256 tile of `[m, n]`, reducing over whole 256-element steps, and the epilogue
//! applies the call's alpha in FP32 before the one rounding that writes the tile.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source, Value};
use ops::fp4::{
    BLOCK_ELEMENTS, GemmArgs, Nvfp4Gemm, Nvfp4Quantize, QuantizeArgs, ScaleLayout,
    require_byte_scale,
};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Operator, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// `nvfp4_quantize`'s Triton program.
const QUANTIZE: Source = Source::Triton {
    files: &[File {
        path: "nvfp4_quantize.py",
        text: include_str!("nvfp4_quantize.py"),
    }],
    module: "nvfp4_quantize",
    kernel: "_nvfp4_quantize_kernel",
};

/// `nvfp4_gemm`'s CuTe DSL program: the build module that stages CUTLASS's pinned tutorial
/// kernel with its patch applied, and the module's C entry.
const GEMM: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("nvfp4_gemm/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("nvfp4_gemm/entry.cpp"),
        },
        File {
            path: "nvfp4_gemm.patch",
            text: include_str!("nvfp4_gemm/nvfp4_gemm.patch"),
        },
    ],
    module: "build",
};

/// The elements one encode program walks a row in at most: the operators' block, whole
/// sixteen-element scale blocks.
const CHUNK: u32 = 1024;

const _: () = assert!(CHUNK.is_multiple_of(BLOCK_ELEMENTS));

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Nvfp4Quantize, _>(crate::PACKAGE, "", QuantizeTriton);
    registry.kernel::<Nvfp4Gemm, _>(crate::PACKAGE, "", GemmCuteDsl);
}

/// `nvfp4_quantize` on its Triton program.
struct QuantizeTriton;

/// The elements one program encodes at a time: the largest halving of [`CHUNK`] that divides the
/// row, so a row narrower than it, such as a mixture of experts' 768-element second encode, takes
/// the largest chunk that fits.
fn chunk(columns: u32) -> u32 {
    let mut chunk = CHUNK;
    while chunk > BLOCK_ELEMENTS && !columns.is_multiple_of(chunk) {
        chunk /= 2;
    }
    chunk
}

impl Kernel<Nvfp4Quantize> for QuantizeTriton {
    fn launch(&self, args: QuantizeArgs) -> Result<()> {
        const NAME: &str = Nvfp4Quantize::NAME;

        let dtype = args.input.dtype;
        if dtype != DType::BF16 && dtype != DType::F16 {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} activations; NVFP4 encodes BF16 or FP16",
                    abi::name(dtype)
                ),
            ));
        }
        let columns = args.input.last();
        let narrow = u32::try_from(columns)
            .map_err(|_| Error::argument(NAME, format!("{columns} columns exceed a row")))?;
        if !narrow.is_multiple_of(BLOCK_ELEMENTS) {
            return Err(Error::argument(
                NAME,
                format!("{columns} columns are not whole {BLOCK_ELEMENTS} element blocks"),
            ));
        }
        args.input.require_row(NAME, dtype, columns)?;
        let rows = args.input.rows();
        args.values.require_shape(NAME, &[rows, columns / 2])?;
        args.values.require_row(NAME, DType::U8, columns / 2)?;
        args.scales
            .require_row(NAME, DType::U8, args.scales.last())?;
        args.scales
            .require_shape(NAME, &args.layout.shape(rows, columns))?;
        args.global_scale.require_row(NAME, DType::F32, 1)?;
        args.token_scale.require_shape(NAME, &[rows])?;
        args.token_scale.require_row(NAME, DType::F32, rows)?;

        // The scale matrix's widths: a sixteenth of the row, padded to whole groups of four scale
        // columns under the swizzle, and the power-of-two tile one padded row is zeroed in.
        let block = chunk(narrow);
        let scale_columns = columns / u64::from(BLOCK_ELEMENTS);
        let padded_columns = args.layout.shape(rows, columns)[1];
        let module = compute::module(
            &QUANTIZE,
            &[
                ("input_ptr", pointer(dtype, false)),
                ("values_ptr", Value::of("*u8")),
                ("scales_ptr", Value::of("*u8")),
                ("rows", Value::of("i64")),
                ("global_scale", Value::of("*fp32")),
                ("token_scale_ptr", Value::of("*fp32")),
                ("COLUMNS", columns.into()),
                ("BLOCK", block.into()),
                ("SCALE_COLUMNS", scale_columns.into()),
                (
                    "SWIZZLED",
                    (args.layout == ScaleLayout::Swizzled128X4).into(),
                ),
                ("PADDED_COLUMNS", padded_columns.into()),
                (
                    "PADDED_TILE",
                    padded_columns.max(1).next_power_of_two().into(),
                ),
                ("PDL", false.into()),
                (
                    "num_warps",
                    Value::Integer(if block >= 2048 { 8 } else { 4 }),
                ),
            ],
        )?;

        // One program per row: the row's factor is stated once for every block of the row.
        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.input),
                Arg::Write(&args.values),
                Arg::Write(&args.scales),
                Arg::I64(
                    i64::try_from(rows)
                        .map_err(|_| Error::argument(NAME, "rows above i64::MAX"))?,
                ),
                Arg::Read(&args.global_scale),
                Arg::Write(&args.token_scale),
            ],
        )
    }
}

/// The call structure `nvfp4_gemm`'s entry takes, declared to it as `uniserve_nvfp4_gemm_call`
/// (`uniserve_nvfp4_gemm.h`, generated with its layout asserted: `headers`).
///
/// The entry reads seven device addresses, then `m`, `n` and `k`, and writes its message into the
/// tail. `bias` is never null: a product that adds none passes `alpha`, which the entry does not
/// read in that case.
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    /// `[m, k / 2]` packed E2M1 bytes, unit stride on the contraction.
    pub(crate) input: *const c_void,
    /// `[n, k / 2]` packed E2M1 bytes, unit stride on the contraction.
    pub(crate) weight: *const c_void,
    /// The input's E4M3 block scales, `[m, k / 16]` in the 128x4 interleaved atom: rows padded to
    /// 128 and scale columns to 4.
    pub(crate) input_scales: *const c_void,
    /// The weight's E4M3 block scales, `[n, k / 16]` in the same atom.
    pub(crate) weight_scales: *const c_void,
    /// `[1]` FP32: the product of the two tensor scales, which the epilogue reads on the device.
    pub(crate) alpha: *const c_void,
    /// `[n]`: the addend a biasing epilogue takes.
    pub(crate) bias: *const c_void,
    /// `[m, n]`: the product.
    pub(crate) out: *mut c_void,
    pub(crate) m: i64,
    pub(crate) n: i64,
    pub(crate) k: i64,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// `nvfp4_gemm` on CUTLASS's block-scaled product.
struct GemmCuteDsl;

impl Kernel<Nvfp4Gemm> for GemmCuteDsl {
    fn launch(&self, args: GemmArgs) -> Result<()> {
        const NAME: &str = Nvfp4Gemm::NAME;

        // The packed operands are E2M1 pairs carried as bytes, and the weight's block scales are
        // the checkpoint's E4M3 table.
        let m = args.input.rows();
        let n = args.weight.rows();
        let packed = args.input.last();
        let k = packed * 2;
        args.input.require_row(NAME, DType::U8, packed)?;
        args.weight.require_shape(NAME, &[n, packed])?;
        args.weight.require_row(NAME, DType::U8, packed)?;

        // The activation's block scales are the encoder's output, whose element type is the
        // encoder's declaration; the weight's are the checkpoint's own E4M3.
        let layout = Nvfp4Gemm::SCALE_LAYOUT;
        require_byte_scale(NAME, &args.input_scales, args.input_scales.last())?;
        args.input_scales.require_shape(NAME, &layout.shape(m, k))?;
        args.weight_scales
            .require_row(NAME, DType::F8E4M3, args.weight_scales.last())?;
        args.weight_scales
            .require_shape(NAME, &layout.shape(n, k))?;
        args.alpha.require_shape(NAME, &[1])?;
        args.alpha.require_row(NAME, DType::F32, 1)?;
        if args.bias.is_some() {
            return Err(Error::argument(
                NAME,
                "the packed product adds no bias; its caller adds it to the rounded product",
            ));
        }
        let output = match args.out.dtype {
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            other => {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "{} output; the product writes bf16 or f16",
                        abi::name(other)
                    ),
                ));
            }
        };
        args.out.require_row(NAME, args.out.dtype, n)?;
        args.out.require_shape(NAME, &[m, n])?;

        // The module is compiled for the problem's three extents, which its build holds to whole
        // tiles: 128 rows, and 256 output channels and contraction elements.
        let extent = |value: u64| {
            i64::try_from(value).map_err(|_| Error::argument(NAME, "an extent above i64::MAX"))
        };
        let (m, n, k) = (extent(m)?, extent(n)?, extent(k)?);

        let module = compute::module(
            &GEMM,
            &[
                ("output", output.into()),
                ("m", m.into()),
                ("n", n.into()),
                ("k", k.into()),
            ],
        )?;

        let address = |operand: &ops::Operand| operand.ptr.address() as usize as *const c_void;
        let mut call = Call {
            input: address(&args.input),
            weight: address(&args.weight),
            input_scales: address(&args.input_scales),
            weight_scales: address(&args.weight_scales),
            alpha: address(&args.alpha),
            bias: address(&args.alpha),
            out: address(&args.out).cast_mut(),
            m,
            n,
            k,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}
