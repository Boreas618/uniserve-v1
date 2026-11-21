//! Products over quantized weights (`layers::ops::quantized`): the measured tensor scale
//! (`dynamic_scale`), the two encoders (`fp8_quantize`, `nvfp4_quantize`) and the three dense
//! products (`nvfp4_gemm`, `fp8_gemm`, `dequant_gemm`).
//!
//! Every scale the operators read is the `[1]` F32 multiplier that decodes an encoding (ModelOpt's
//! `value = code · block scale · scale`), a device value each program reads where it uses it: an
//! encoder divides by it, a product multiplies its FP32 accumulator by `x_scale · scale`. No
//! scale is read on the host, so a scale `dynamic_scale` measured in the same step needs no
//! synchronization and every launch is the same in a captured graph.
//!
//! - `dynamic_scale` folds the tensor's magnitudes in two Triton launches, strided partials and
//!   one fold that writes the scale (`linear/dynamic_scale`).
//! - `fp8_quantize` and `nvfp4_quantize` are Triton programs over a row's blocks
//!   (`linear/fp8/fp8_quantize.py`, `linear/nvfp4/nvfp4_quantize.py`); the NVFP4 encoder writes
//!   its block scales in the 128x4 swizzle the block-scaled tensor cores read, padding included,
//!   or row-major for a product that gathers its rows ([`encode_nvfp4`]).
//! - `nvfp4_gemm` encodes its activation with the NVFP4 encoder into two temporaries and runs
//!   CUTLASS's block-scaled FP4 product (`linear/nvfp4`, a CuTe DSL module compiled per output
//!   columns, contraction, output type and bias), whose epilogue reads both tensor scales, adds
//!   the bias and stores the call's rows: any row count, with no padded copy of the activation or
//!   the output.
//! - `fp8_gemm` encodes its activation with the FP8 encoder and runs cuBLASLt's FP8 product
//!   through the dense product's module (`linear/gemm`), which passes both tensor scales to
//!   cuBLASLt as the operands' device scales.
//! - `dequant_gemm` decodes the weight tile by tile inside a Triton product
//!   (`linear/dequant`), its tile helpers shared by every weight-only product.

use layers::ops::{
    DequantGemm, DequantGemmArgs, DynamicScale, DynamicScaleArgs, Fp8Gemm, Fp8GemmArgs,
    Fp8Quantize, Fp8QuantizeArgs, NVFP4_BLOCK, Nvfp4Gemm, Nvfp4GemmArgs, Nvfp4Quantize,
    Nvfp4QuantizeArgs,
};
use uniserve::checkpoint::Layout;
use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, register};

use crate::triton::{
    F32_ARG, F32_PTR_UNALIGNED, I32_ARG, I64_ARG, abi_dtype_name, bound, contiguous_strides,
    extent, launch_gemm, numel, ptr_name, row_stride,
};

const ABSMAX: Source = Source::Triton {
    files: DYNAMIC_SCALE_FILES,
    module: "dynamic_scale",
    kernel: "_absmax_kernel",
};

const FOLD: Source = Source::Triton {
    files: DYNAMIC_SCALE_FILES,
    module: "dynamic_scale",
    kernel: "_dynamic_scale_kernel",
};

const DYNAMIC_SCALE_FILES: &[File] = &[uniserve::kernel_file!(
    "dynamic_scale.py",
    "linear/dynamic_scale/dynamic_scale.py"
)];

const FP8_QUANTIZE: Source = Source::Triton {
    files: &[uniserve::kernel_file!(
        "fp8_quantize.py",
        "linear/fp8/fp8_quantize.py"
    )],
    module: "fp8_quantize",
    kernel: "_fp8_quantize_kernel",
};

const NVFP4_QUANTIZE: Source = Source::Triton {
    files: &[uniserve::kernel_file!(
        "nvfp4_quantize.py",
        "linear/nvfp4/nvfp4_quantize.py"
    )],
    module: "nvfp4_quantize",
    kernel: "_nvfp4_quantize_kernel",
};

/// The CuTe DSL product: its build module, the patch it applies to CUTLASS's pinned tutorial
/// kernel, its C entry and the entry's call structure.
const NVFP4_GEMM: Source = Source::CuteDsl {
    files: &[
        uniserve::kernel_file!("build.py", "linear/nvfp4/build.py"),
        uniserve::kernel_file!("nvfp4_gemm.patch", "linear/nvfp4/nvfp4_gemm.patch"),
        uniserve::kernel_file!("entry.cpp", "linear/nvfp4/entry.cpp"),
        uniserve::kernel_file!("nvfp4_gemm.h", "linear/nvfp4/nvfp4_gemm.h"),
    ],
    module: "build",
};

const DEQUANT_GEMM: Source = Source::Triton {
    files: &[
        uniserve::kernel_file!("dequant_gemm.py", "linear/dequant/dequant_gemm.py"),
        uniserve::kernel_file!("dequant_tile.py", "linear/dequant/dequant_tile.py"),
    ],
    module: "dequant_gemm",
    kernel: "_dequant_gemm_kernel",
};

/// The elements one `dynamic_scale` partial program folds a step.
const ABSMAX_BLOCK: usize = 4096;

/// The most partials a measurement folds: the partial programs' grid, and the one tile the fold
/// reads them in.
const PARTIALS: usize = 1024;

/// The elements of a row one FP8 encode program covers.
const FP8_BLOCK: usize = 1024;

/// The most elements of a row one NVFP4 encode program covers: whole sixteen-element blocks.
const NVFP4_CHUNK: usize = 1024;

const _: () = assert!(NVFP4_CHUNK.is_multiple_of(NVFP4_BLOCK));

/// The output columns a weight-only product's program covers.
pub(crate) const DEQUANT_BLOCK_N: usize = 64;

pub(crate) fn register() {
    register::kernel::<DynamicScale>("", Measure);
    register::kernel::<Fp8Quantize>("", Fp8Encode);
    register::kernel::<Nvfp4Quantize>("", Nvfp4Encode);
    register::kernel::<Nvfp4Gemm>("", Nvfp4Product);
    register::kernel::<Fp8Gemm>("", Fp8Product);
    register::kernel::<DequantGemm>("", DequantProduct);
}

/// The Triton launch type of a pointer to `tensor`'s first element: aligned when the view starts
/// on a sixteen-byte boundary of its storage, which the base's allocations start on.
pub(crate) fn pointer(tensor: &Tensor) -> Value {
    let dtype = tensor.dtype();
    Value::Type {
        name: ptr_name(dtype),
        aligned: (tensor.offset() * dtype.size()).is_multiple_of(16),
    }
}

/// Refuses an element type other than the 16-bit activations every encoder and product reads.
pub(crate) fn require_half(operator: &str, what: &str, tensor: &Tensor) -> Result<()> {
    match tensor.dtype() {
        DType::Bf16 | DType::F16 => Ok(()),
        other => Err(Error::new(format!(
            "{operator}: {what} is {}; it reads bf16 or f16",
            other.name()
        ))),
    }
}

/// The `[rows, columns]` extents of `tensor`, a matrix whose columns are contiguous.
pub(crate) fn matrix(operator: &str, what: &str, tensor: &Tensor) -> Result<(usize, usize)> {
    let shape = tensor.shape();
    let [rows, columns] = shape[..] else {
        return Err(Error::new(format!(
            "{operator}: {what} is {shape:?}, not a [rows, columns] matrix"
        )));
    };
    if columns > 1 && tensor.strides()[1] != 1 {
        return Err(Error::new(format!(
            "{operator}: {what}'s columns are not contiguous"
        )));
    }
    Ok((rows, columns))
}

/// Refuses `tensor` unless it holds exactly `shape` contiguous elements of one of `dtypes`.
pub(crate) fn require_dense(
    operator: &str,
    what: &str,
    tensor: &Tensor,
    shape: &[usize],
    dtypes: &[DType],
) -> Result<()> {
    let held = tensor.shape();
    if held != shape || tensor.strides() != contiguous_strides(shape) {
        return Err(Error::new(format!(
            "{operator}: {what} is {held:?} with strides {:?}, not {shape:?} contiguous",
            tensor.strides()
        )));
    }
    if !dtypes.contains(&tensor.dtype()) {
        return Err(Error::new(format!(
            "{operator}: {what} is {}, not one of {:?}",
            tensor.dtype().name(),
            dtypes.iter().map(|dtype| dtype.name()).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

/// Refuses a tensor scale other than one F32 word.
pub(crate) fn require_scale(operator: &str, what: &str, scale: &Tensor) -> Result<()> {
    require_dense(operator, what, scale, &[1], &[DType::F32])
}

/// Refuses a bound tensor where an encoding reads none: FP8 blocks carry every factor in their
/// table, so their tensor scale is unbound.
pub(crate) fn require_unbound(operator: &str, what: &str, tensor: &Tensor) -> Result<()> {
    match tensor.is_bound() {
        true => Err(Error::new(format!(
            "{operator}: FP8 blocks carry every factor in their table; {what} is unbound"
        ))),
        false => Ok(()),
    }
}

/// Refuses a bias other than `[n]` of the output's type; an unbound one is none.
fn require_bias(operator: &str, bias: &Tensor, n: usize, dtype: DType) -> Result<()> {
    match bias.is_bound() {
        true => require_dense(operator, "bias", bias, &[n], &[dtype]),
        false => Ok(()),
    }
}

/// `dynamic_scale`: strided partial magnitudes, then the one program that folds them.
struct Measure;

impl Kernel<DynamicScale> for Measure {
    fn launch(&self, a: DynamicScaleArgs<'_>) -> Result<()> {
        const NAME: &str = "dynamic_scale";

        let shape = a.x.shape();
        if !matches!(a.x.dtype(), DType::Bf16 | DType::F16 | DType::F32) {
            return Err(Error::new(format!(
                "{NAME}: x is {}; it measures bf16, f16 or f32",
                a.x.dtype().name()
            )));
        }
        if a.x.strides() != contiguous_strides(&shape) {
            return Err(Error::new(format!("{NAME}: x is not contiguous")));
        }
        if !a.range.is_finite() || a.range <= 0.0 {
            return Err(Error::new(format!(
                "{NAME}: the range {} is not positive",
                a.range
            )));
        }
        require_scale(NAME, "scale", a.scale)?;

        // Every program folds a strided share of the blocks, so the partials are at most
        // `PARTIALS` whatever the tensor; an empty tensor's one partial is zero and its scale the
        // floor's.
        let elements = numel(&shape);
        let programs = elements.div_ceil(ABSMAX_BLOCK).clamp(1, PARTIALS);
        let mut partials = Tensor::temporary(&[programs], DType::F32);

        let absmax = compute::module(
            ABSMAX,
            &[
                ("x_ptr", pointer(a.x)),
                ("partials_ptr", pointer(&partials)),
                ("elements", I64_ARG),
                ("BLOCK", Value::from(ABSMAX_BLOCK)),
                ("num_warps", Value::Integer(8)),
            ],
        )?;
        compute::launch(
            &absmax,
            Grid::linear(programs),
            &mut [
                Arg::Read(a.x),
                Arg::Write(&mut partials),
                Arg::from(elements),
            ],
        )?;

        let fold = compute::module(
            FOLD,
            &[
                ("partials_ptr", pointer(&partials)),
                ("scale_ptr", pointer(a.scale)),
                ("count", I32_ARG),
                ("range_", F32_ARG),
                ("TILE", Value::from(PARTIALS)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &fold,
            Grid::linear(1),
            &mut [
                Arg::Read(&partials),
                Arg::Write(a.scale),
                Arg::from(programs),
                Arg::from(a.range),
            ],
        )
    }
}

/// `fp8_quantize`: one program a row's block of [`FP8_BLOCK`] elements.
struct Fp8Encode;

impl Kernel<Fp8Quantize> for Fp8Encode {
    fn launch(&self, a: Fp8QuantizeArgs<'_>) -> Result<()> {
        encode_fp8(a.x, a.scale, a.out)
    }
}

/// Encodes `x` `[rows, columns]` under `scale` into the FP8 codes `out` (`fp8_quantize`): the
/// encoder `fp8_quantize` launches and the one `fp8_gemm` encodes its activation with.
fn encode_fp8(x: &Tensor, scale: &Tensor, out: &mut Tensor) -> Result<()> {
    const NAME: &str = "fp8_quantize";

    require_half(NAME, "x", x)?;
    let (rows, columns) = matrix(NAME, "x", x)?;
    require_scale(NAME, "scale", scale)?;
    if out.dtype() != DType::Fp8 || matrix(NAME, "out", out)? != (rows, columns) {
        return Err(Error::new(format!(
            "{NAME}: out is {:?} {}, not [{rows}, {columns}] fp8",
            out.shape(),
            out.dtype().name()
        )));
    }
    if rows == 0 || columns == 0 {
        return Ok(());
    }

    let program = compute::module(
        FP8_QUANTIZE,
        &[
            ("x_ptr", pointer(x)),
            ("scale_ptr", pointer(scale)),
            ("out_ptr", pointer(out)),
            ("columns", extent(columns)),
            ("x_row_stride", I64_ARG),
            ("out_row_stride", I64_ARG),
            ("BLOCK", Value::from(FP8_BLOCK)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let (x_stride, out_stride) = (row_stride(x), row_stride(out));
    compute::launch(
        &program,
        Grid::new([rows, columns.div_ceil(FP8_BLOCK), 1]),
        &mut [
            Arg::Read(x),
            Arg::Read(scale),
            Arg::Write(out),
            Arg::from(columns),
            Arg::from(x_stride),
            Arg::from(out_stride),
        ],
    )
}

/// `nvfp4_quantize`: one program a row's chunk of at most [`NVFP4_CHUNK`] elements.
struct Nvfp4Encode;

impl Kernel<Nvfp4Quantize> for Nvfp4Encode {
    fn launch(&self, a: Nvfp4QuantizeArgs<'_>) -> Result<()> {
        encode_nvfp4(a.x, a.scale, a.values, a.scales, Nvfp4Quantize::SCALES)
    }
}

/// Encodes `x` `[rows, columns]` under `scale` into the packed E2M1 `values` and the E4M3 block
/// `scales` in `layout` (`nvfp4_quantize`'s formula): the encoder `nvfp4_quantize` launches, the
/// one `nvfp4_gemm` encodes its activation with, both in [`Nvfp4Quantize::SCALES`], and the one
/// a routed product that gathers its rows encodes them with, in [`Layout::ROW_MAJOR`].
pub(crate) fn encode_nvfp4(
    x: &Tensor,
    scale: &Tensor,
    values: &mut Tensor,
    scales: &mut Tensor,
    layout: Layout,
) -> Result<()> {
    const NAME: &str = "nvfp4_quantize";

    require_half(NAME, "x", x)?;
    let (rows, columns) = matrix(NAME, "x", x)?;
    if !columns.is_multiple_of(NVFP4_BLOCK) {
        return Err(Error::new(format!(
            "{NAME}: {columns} columns are not whole {NVFP4_BLOCK}-element blocks"
        )));
    }
    let swizzled = match layout {
        Nvfp4Quantize::SCALES => true,
        Layout::ROW_MAJOR => false,
        other => {
            return Err(Error::new(format!(
                "{NAME}: block scales are written swizzled or row-major, not {other}"
            )));
        }
    };
    require_scale(NAME, "scale", scale)?;
    require_dense(NAME, "values", values, &[rows, columns / 2], &[DType::U8])?;
    let held = layout.extents(&[rows, columns / NVFP4_BLOCK]);
    require_dense(NAME, "scales", scales, &held, &[DType::U8, DType::Fp8])?;
    if rows == 0 || columns == 0 {
        return Ok(());
    }

    // A chunk is a power of two of whole blocks; the row's last chunk masks the blocks past its
    // columns. The padded scale columns of the swizzle are zeroed in one tile of their power of
    // two; a row-major table has no padding.
    let chunk = columns.next_power_of_two().min(NVFP4_CHUNK);
    let padded_columns = held[1];
    let program = compute::module(
        NVFP4_QUANTIZE,
        &[
            ("x_ptr", pointer(x)),
            ("scale_ptr", pointer(scale)),
            (
                "values_ptr",
                Value::Type {
                    name: "*u8",
                    aligned: true,
                },
            ),
            (
                "scales_ptr",
                Value::Type {
                    name: "*u8",
                    aligned: true,
                },
            ),
            ("rows", I64_ARG),
            ("x_row_stride", I64_ARG),
            ("COLUMNS", Value::from(columns)),
            ("BLOCK", Value::from(chunk)),
            ("SWIZZLED", Value::Bool(swizzled)),
            ("PADDED_COLUMNS", Value::from(padded_columns)),
            (
                "PADDED_TILE",
                Value::from(padded_columns.next_power_of_two()),
            ),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let x_stride = row_stride(x);
    compute::launch(
        &program,
        Grid::new([rows, columns.div_ceil(chunk), 1]),
        &mut [
            Arg::Read(x),
            Arg::Read(scale),
            Arg::Write(values),
            Arg::Write(scales),
            Arg::from(rows),
            Arg::from(x_stride),
        ],
    )
}

/// `nvfp4_gemm`: the activation's NVFP4 encoding, then CUTLASS's block-scaled FP4 product.
struct Nvfp4Product;

impl Kernel<Nvfp4Gemm> for Nvfp4Product {
    fn launch(&self, a: Nvfp4GemmArgs<'_>) -> Result<()> {
        const NAME: &str = "nvfp4_gemm";
        const TILE: usize = Nvfp4Gemm::TILE;

        require_half(NAME, "x", a.x)?;
        let (rows, k) = matrix(NAME, "x", a.x)?;
        let n = a.values.len();
        if !n.is_multiple_of(TILE) || !k.is_multiple_of(TILE) {
            return Err(Error::new(format!(
                "{NAME}: {n} output columns over {k} elements are not whole {TILE}-element tiles"
            )));
        }
        require_dense(NAME, "values", a.values, &[n, k / 2], &[DType::U8])?;
        let held = Nvfp4Gemm::SCALES.extents(&[n, k / NVFP4_BLOCK]);
        require_dense(NAME, "scales", a.scales, &held, &[DType::U8, DType::Fp8])?;
        require_scale(NAME, "scale", a.scale)?;
        require_scale(NAME, "x_scale", a.x_scale)?;
        let dtype = a.x.dtype();
        require_bias(NAME, a.bias, n, dtype)?;
        // The epilogue stores rows `n` elements apart.
        require_dense(NAME, "out", a.out, &[rows, n], &[dtype])?;
        if rows == 0 {
            return Ok(());
        }

        // The activation's encoding, of exactly its rows: the product's copies of it fill a
        // tile's rows past them with zeros.
        let mut x_values = Tensor::temporary(&[rows, k / 2], DType::U8);
        let mut x_scales = Tensor::temporary(
            &Nvfp4Quantize::SCALES.extents(&[rows, k / NVFP4_BLOCK]),
            DType::U8,
        );
        encode_nvfp4(
            a.x,
            a.x_scale,
            &mut x_values,
            &mut x_scales,
            Nvfp4Quantize::SCALES,
        )?;

        let program = compute::module(
            NVFP4_GEMM,
            &[
                ("output", Value::Text(abi_dtype_name(dtype))),
                ("n", Value::from(n)),
                ("k", Value::from(k)),
                ("bias", Value::Bool(a.bias.is_bound())),
            ],
        )?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Read(&x_values),
                Arg::Read(&x_scales),
                Arg::Read(a.x_scale),
                Arg::Read(a.values),
                Arg::Read(a.scales),
                Arg::Read(a.scale),
                bound(a.bias),
                Arg::Write(a.out),
                Arg::from(rows),
                Arg::from(n),
                Arg::from(k),
            ],
        )
    }
}

/// `fp8_gemm`: the activation's FP8 encoding, then cuBLASLt's FP8 product scaled by both tensor
/// scales on the device.
struct Fp8Product;

impl Kernel<Fp8Gemm> for Fp8Product {
    fn launch(&self, a: Fp8GemmArgs<'_>) -> Result<()> {
        const NAME: &str = "fp8_gemm";

        require_half(NAME, "x", a.x)?;
        let (rows, k) = matrix(NAME, "x", a.x)?;
        let n = a.weight.len();
        require_dense(NAME, "weight", a.weight, &[n, k], &[DType::Fp8])?;
        // cuBLASLt's FP8 products read rows of whole sixteen-byte vectors.
        if !k.is_multiple_of(16) {
            return Err(Error::new(format!(
                "{NAME}: a contraction of {k} elements is not whole 16-element vectors"
            )));
        }
        require_scale(NAME, "scale", a.scale)?;
        require_scale(NAME, "x_scale", a.x_scale)?;
        let dtype = a.x.dtype();
        require_bias(NAME, a.bias, n, dtype)?;
        if a.out.dtype() != dtype || matrix(NAME, "out", a.out)? != (rows, n) {
            return Err(Error::new(format!(
                "{NAME}: out is {:?} {}, not [{rows}, {n}] {}",
                a.out.shape(),
                a.out.dtype().name(),
                dtype.name()
            )));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }

        let mut codes = Tensor::temporary(&[rows, k], DType::Fp8);
        encode_fp8(a.x, a.x_scale, &mut codes)?;
        let bias = a.bias.is_bound().then_some(a.bias);
        launch_gemm(
            &codes,
            a.weight,
            bias,
            Some((a.scale, a.x_scale)),
            a.out,
            false,
            1.0,
        )
    }
}

/// The weight-only encodings the weight-only products (`dequant_gemm`, `dequant_fused_moe`)
/// read, by the element type of their values (`DequantGemm`'s contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Packing {
    /// Packed E2M1 bytes with linear E4M3 block scales of sixteen elements and a tensor scale.
    Nvfp4,
    /// E4M3 codes with an F32 factor per block of `rows × columns` elements.
    Fp8Blocks { rows: usize, columns: usize },
}

impl Packing {
    /// The encoding of weight-only `values` of element type `values` with blocks of
    /// `block_rows × block_columns` elements, or a refusal naming what does not hold.
    pub(crate) fn of(
        operator: &str,
        values: DType,
        (block_rows, block_columns): (usize, usize),
    ) -> Result<Self> {
        match values {
            DType::U8 if (block_rows, block_columns) == (1, NVFP4_BLOCK) => Ok(Self::Nvfp4),
            DType::U8 => Err(Error::new(format!(
                "{operator}: an NVFP4 weight's blocks are 1 x {NVFP4_BLOCK}, not {block_rows} x \
                 {block_columns}"
            ))),
            // One tensor-core step covers a block's columns, so they are a power of two of at
            // least sixteen.
            DType::Fp8
                if block_rows > 0 && block_columns >= 16 && block_columns.is_power_of_two() =>
            {
                Ok(Self::Fp8Blocks {
                    rows: block_rows,
                    columns: block_columns,
                })
            }
            DType::Fp8 => Err(Error::new(format!(
                "{operator}: blocks of {block_rows} x {block_columns}; a block's columns are a \
                 power of two of at least 16"
            ))),
            other => Err(Error::new(format!(
                "{operator}: values of {}; the encodings are u8 (NVFP4) and fp8 (FP8 blocks)",
                other.name()
            ))),
        }
    }

    /// Refuses `values` and `scales` unless they encode `leading` matrices (none for one matrix,
    /// `[held]` for a stack of experts) of `n × k` elements: NVFP4 values `[n, k / 2]` U8 with
    /// block scales `[n, k / 16]` E4M3 (U8 or FP8 bytes) over whole blocks, or FP8 values `[n, k]`
    /// with a factor table `[⌈n / rows⌉, ⌈k / columns⌉]` F32.
    pub(crate) fn require(
        self,
        operator: &str,
        (what, values, scales): (&str, &Tensor, &Tensor),
        leading: &[usize],
        (n, k): (usize, usize),
    ) -> Result<()> {
        let (value_extents, scale_extents, scale_types) = match self {
            Self::Nvfp4 => {
                if !k.is_multiple_of(NVFP4_BLOCK) {
                    return Err(Error::new(format!(
                        "{operator}: {what} contracts {k} elements, not whole {NVFP4_BLOCK}-element \
                         blocks"
                    )));
                }
                (
                    [n, k / 2],
                    [n, k / NVFP4_BLOCK],
                    &[DType::U8, DType::Fp8][..],
                )
            }
            Self::Fp8Blocks { rows, columns } => (
                [n, k],
                [n.div_ceil(rows), k.div_ceil(columns)],
                &[DType::F32][..],
            ),
        };
        let stacked = |extents: [usize; 2]| [leading, &extents[..]].concat();
        require_dense(
            operator,
            what,
            values,
            &stacked(value_extents),
            &[values.dtype()],
        )?;
        require_dense(
            operator,
            &format!("{what}'s block scales"),
            scales,
            &stacked(scale_extents),
            scale_types,
        )
    }

    /// The program's name of the packing (`dequant_tile.py`).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Fp8Blocks { .. } => "fp8_blocks",
        }
    }

    /// The Triton type a program reads the block scales as: E4M3 whether a checkpoint labels
    /// them so or as bytes, or the F32 factors of FP8 blocks.
    pub(crate) fn scales_pointer(self) -> Value {
        Value::Type {
            name: match self {
                Self::Nvfp4 => "*fp8e4nv",
                Self::Fp8Blocks { .. } => "*fp32",
            },
            aligned: true,
        }
    }

    /// The contraction elements a program decodes a step and the rows one factor covers
    /// (`BLOCK_K`, `BLOCK_ROWS`): four NVFP4 block scales, or one FP8 block.
    pub(crate) fn step(self) -> (usize, usize) {
        match self {
            Self::Nvfp4 => (DEQUANT_NVFP4_STEP, 1),
            Self::Fp8Blocks { rows, columns } => (columns, rows),
        }
    }
}

/// A weight-only program's tile for a product of `rows` activation rows: `(rows, warps, pipeline
/// stages)`, chosen from the extents a bucket fixes, never from data, so every replay of a
/// captured bucket launches the programs its capture compiled. A product of at most sixteen rows
/// (a decode step's) takes sixteen-row tiles, a wider one 32-row tiles, each [`DEQUANT_BLOCK_N`]
/// output columns: the fastest of a sweep over Qwen3.6-35B-A3B's projections on a GB200.
pub(crate) const fn dequant_tile(rows: usize) -> (usize, i64, i64) {
    if rows <= 16 { (16, 4, 3) } else { (32, 4, 3) }
}

/// The contraction elements an NVFP4 weight-only program decodes a step: four block scales.
const DEQUANT_NVFP4_STEP: usize = 64;

/// `dequant_gemm`: one Triton program an output tile, the weight decoded in registers.
struct DequantProduct;

impl Kernel<DequantGemm> for DequantProduct {
    fn launch(&self, a: DequantGemmArgs<'_>) -> Result<()> {
        const NAME: &str = "dequant_gemm";

        require_half(NAME, "x", a.x)?;
        let (m, k) = matrix(NAME, "x", a.x)?;
        let n = a.values.len();
        let dtype = a.x.dtype();

        // The encoding is the element type of the values; each states its blocks and scales.
        let packing = Packing::of(NAME, a.values.dtype(), (a.block_rows, a.block_columns))?;
        packing.require(NAME, ("weight", a.values, a.scales), &[], (n, k))?;
        match packing {
            Packing::Nvfp4 => require_scale(NAME, "scale", a.scale)?,
            Packing::Fp8Blocks { .. } => require_unbound(NAME, "scale", a.scale)?,
        }
        require_bias(NAME, a.bias, n, dtype)?;
        if a.out.dtype() != dtype || matrix(NAME, "out", a.out)? != (m, n) {
            return Err(Error::new(format!(
                "{NAME}: out is {:?} {}, not [{m}, {n}] {}",
                a.out.shape(),
                a.out.dtype().name(),
                dtype.name()
            )));
        }
        // The program's offsets within a matrix are 32-bit.
        let widest = (m * row_stride(a.x)).max(m * row_stride(a.out)).max(n * k);
        if widest > i32::MAX as usize {
            return Err(Error::new(format!(
                "{NAME}: the operands span {widest} elements, past the program's 32-bit offsets"
            )));
        }
        if m == 0 || n == 0 {
            return Ok(());
        }

        let (block_m, warps, stages) = dequant_tile(m);
        let (block_k, block_rows) = packing.step();
        let constants: [Constant; 19] = [
            ("x_ptr", pointer(a.x)),
            ("values_ptr", pointer(a.values)),
            ("scales_ptr", packing.scales_pointer()),
            ("scale_ptr", F32_PTR_UNALIGNED),
            (
                "bias_ptr",
                Value::Type {
                    name: ptr_name(dtype),
                    aligned: false,
                },
            ),
            ("out_ptr", pointer(a.out)),
            ("m", I32_ARG),
            ("n", extent(n)),
            ("k", extent(k)),
            ("x_row_stride", extent(row_stride(a.x))),
            ("out_row_stride", extent(row_stride(a.out))),
            ("PACKING", Value::Text(packing.name())),
            ("BIAS", Value::Bool(a.bias.is_bound())),
            ("BLOCK_M", Value::from(block_m)),
            ("BLOCK_N", Value::from(DEQUANT_BLOCK_N)),
            ("BLOCK_K", Value::from(block_k)),
            ("BLOCK_ROWS", Value::from(block_rows)),
            ("num_warps", Value::Integer(warps)),
            ("num_stages", Value::Integer(stages)),
        ];
        let program = compute::module(DEQUANT_GEMM, &constants)?;
        let (x_stride, out_stride) = (row_stride(a.x), row_stride(a.out));
        compute::launch(
            &program,
            Grid::new([m.div_ceil(block_m), n.div_ceil(DEQUANT_BLOCK_N), 1]),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.values),
                Arg::Read(a.scales),
                bound(a.scale),
                bound(a.bias),
                Arg::Write(a.out),
                Arg::from(m),
                Arg::from(n),
                Arg::from(k),
                Arg::from(x_stride),
                Arg::from(out_stride),
            ],
        )
    }
}
