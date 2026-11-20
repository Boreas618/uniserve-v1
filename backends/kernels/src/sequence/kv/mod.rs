//! The paged KV cache's writes: the scatter of a step's keys and values into dense pages, and the
//! quantizing write that derives each FP8 page's scale. Each is a Triton program; the page size,
//! the heads and their width are launch words, the element types and the tile constants.

use ops::compute::{self, Arg, File, Source, Value};
use ops::kv::{self, KvWrite, KvWriteScaled, ScaledWriteArgs};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

const KV_WRITE: Source = Source::Triton {
    files: &[File {
        path: "kv_write.py",
        text: include_str!("kv_write.py"),
    }],
    module: "kv_write",
    kernel: "_kv_write_kernel",
};

const KV_WRITE_SCALED: Source = Source::Triton {
    files: &[File {
        path: "kv_write_scaled.py",
        text: include_str!("kv_write_scaled.py"),
    }],
    module: "kv_write_scaled",
    kernel: "_kv_write_scaled_kernel",
};

/// The elements of one cache row a cache-write program covers: the head width rounded up to a
/// power of two, at most this many.
const ROW_TILE: u64 = 128;

/// The slots one step of the scaled write's scan for a page's first token reads: the source's own
/// `SCAN`.
const SCAN: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<KvWrite, _>(crate::PACKAGE, "", KvWriteTriton);
    registry.kernel::<KvWriteScaled, _>(crate::PACKAGE, "", KvWriteScaledTriton);
}

/// The cache-write tile of heads `head_dim` elements wide.
fn row_tile(head_dim: u64) -> u64 {
    head_dim
        .clamp(1, ROW_TILE)
        .next_power_of_two()
        .min(ROW_TILE)
}

/// `value` as the `i32` launch word a program reads it as.
fn word(operator: &'static str, what: &str, value: u64) -> Result<u32> {
    u32::try_from(value)
        .ok()
        .filter(|word| i32::try_from(*word).is_ok())
        .ok_or_else(|| Error::argument(operator, format!("{what} of {value} exceeds an i32")))
}

/// Refuses slots that are not one u32 per token.
fn slots(operator: &'static str, slots: &Operand, tokens: u64) -> Result<()> {
    slots.require_shape(operator, &[tokens])?;
    if slots.dtype != DType::U32 {
        return Err(Error::argument(
            operator,
            format!("expected u32 slots, found {}", slots.dtype.as_str()),
        ));
    }
    Ok(())
}

/// Refuses initialization flags that are not one byte per page: the flag is a byte of the page's
/// plane, and a wider store into it would clobber the pages that follow.
fn flags(operator: &'static str, flags: &Operand) -> Result<()> {
    flags.require_rank(operator, 4)?;
    if flags.dtype != DType::U8 {
        return Err(Error::argument(
            operator,
            format!(
                "expected u8 initialization flags, one byte per page, found {}",
                flags.dtype.as_str()
            ),
        ));
    }
    Ok(())
}

/// `kv_write` on its Triton program.
struct KvWriteTriton;

impl Kernel<KvWrite> for KvWriteTriton {
    fn launch(&self, args: kv::Args) -> Result<()> {
        const NAME: &str = "kv_write";

        // The token count is the first extent of the `[tokens, heads, head_dim]` key view.
        args.key.require_rank(NAME, 3)?;
        let (tokens, heads, head_dim) = (args.key.dim(0), args.key.dim(1), args.key.dim(2));
        let dtype = args.key.dtype;
        let cache = args.key_cache.dtype;
        // A store into a dense cache is one rounding of each element. An FP8 cache needs the
        // page's scale applied first, which the scaled write does.
        let dense = |dtype| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        if !dense(dtype) || !dense(cache) {
            return Err(Error::argument(
                NAME,
                format!(
                    "this writes a bf16, f16 or f32 cache from bf16, f16 or f32 values, not a {} \
                     cache from {} values; an FP8 cache is filled by kv_write_scaled",
                    cache.as_str(),
                    dtype.as_str()
                ),
            ));
        }
        args.value.require_shape(NAME, &[tokens, heads, head_dim])?;
        if args.value.dtype != dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected {} values, found {}",
                    dtype.as_str(),
                    args.value.dtype.as_str()
                ),
            ));
        }
        slots(NAME, &args.slots, tokens)?;
        args.key_cache.require_rank(NAME, 4)?;
        let page = args.key_cache.dim(1);
        for plane in [&args.key_cache, &args.value_cache] {
            plane.require_rank(NAME, 4)?;
            if plane.dtype != cache {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected a {} cache, found {}",
                        cache.as_str(),
                        plane.dtype.as_str()
                    ),
                ));
            }
            if plane.dim(1) != page || plane.dim(2) != heads || plane.dim(3) != head_dim {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "a cache page is {:?}, the keys are {heads} heads × {head_dim}",
                        plane.dims()
                    ),
                ));
            }
        }
        flags(NAME, &args.key_initialized)?;
        flags(NAME, &args.value_initialized)?;
        let key_row_stride = args.key.stride(0);
        let value_row_stride = args.value.stride(0);
        for (which, view) in [("key", &args.key), ("value", &args.value)] {
            if view.stride(2) != 1 || (heads > 1 && view.stride(1) != head_dim) {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "{which} must be packed across heads and head_dim, found strides {:?}",
                        view.strides()
                    ),
                ));
            }
        }
        let page_word = word(NAME, "a page", page)?;
        let heads_word = word(NAME, "a head count", heads)?;
        let width_word = word(NAME, "a head", head_dim)?;

        let tile = row_tile(head_dim);
        let module = compute::module(
            &KV_WRITE,
            &[
                ("key_ptr", pointer(dtype, false)),
                ("value_ptr", pointer(dtype, false)),
                ("key_cache_ptr", pointer(cache, false)),
                ("value_cache_ptr", pointer(cache, false)),
                ("slots_ptr", Value::of("*i32")),
                ("key_initialized_ptr", Value::of("*u8")),
                ("value_initialized_ptr", Value::of("*u8")),
                ("tokens", Value::of("i64")),
                ("key_row_stride", Value::of("i64")),
                ("value_row_stride", Value::of("i64")),
                ("page", Value::of("i32")),
                ("heads", Value::of("i32")),
                ("head_dim", Value::of("i32")),
                ("TILE", tile.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::new([tokens, (heads * head_dim).div_ceil(tile), 1])?,
            &mut [
                Arg::Read(&args.key),
                Arg::Read(&args.value),
                Arg::Write(&args.key_cache),
                Arg::Write(&args.value_cache),
                Arg::Read(&args.slots),
                Arg::Write(&args.key_initialized),
                Arg::Write(&args.value_initialized),
                Arg::U64(tokens),
                Arg::U64(key_row_stride),
                Arg::U64(value_row_stride),
                Arg::U32(page_word),
                Arg::U32(heads_word),
                Arg::U32(width_word),
            ],
        )
    }
}

/// `kv_write_scaled` on its Triton program.
struct KvWriteScaledTriton;

impl Kernel<KvWriteScaled> for KvWriteScaledTriton {
    fn launch(&self, args: ScaledWriteArgs) -> Result<()> {
        const NAME: &str = "kv_write_scaled";

        let dtype = args.source.dtype;
        if !matches!(dtype, DType::BF16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!("expected a bf16 or f32 source, found {}", dtype.as_str()),
            ));
        }
        args.cache.require_rank(NAME, 4)?;
        if args.cache.dtype != DType::F8E4M3 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected an e4m3 cache, found {}",
                    args.cache.dtype.as_str()
                ),
            ));
        }
        let (pages, page, heads, head_dim) = (
            args.cache.dim(0),
            args.cache.dim(1),
            args.cache.dim(2),
            args.cache.dim(3),
        );
        // Accept either 2D `[tokens, heads * head_dim]` (stride `[row_stride, 1]`) or 3D
        // `[tokens, heads, head_dim]` (stride `[row_stride, head_dim, 1]`, e.g., a slice of a
        // fused QKV projection).
        let (tokens, source_row_stride) = match args.source.rank() {
            2 => {
                let tokens = args.source.dim(0);
                args.source
                    .require_shape(NAME, &[tokens, heads * head_dim])?;
                args.source.require_row(NAME, dtype, heads * head_dim)?;
                (tokens, args.source.stride(0))
            }
            3 => {
                let tokens = args.source.dim(0);
                args.source
                    .require_shape(NAME, &[tokens, heads, head_dim])?;
                if args.source.stride(2) != 1 || (heads > 1 && args.source.stride(1) != head_dim) {
                    return Err(Error::argument(
                        NAME,
                        format!(
                            "source must be packed across heads and head_dim, found strides {:?}",
                            args.source.strides()
                        ),
                    ));
                }
                (tokens, args.source.stride(0))
            }
            other => {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected 2D [tokens, heads * head_dim] or 3D [tokens, heads, head_dim] \
                         source, found rank {other}"
                    ),
                ));
            }
        };
        slots(NAME, &args.slots, tokens)?;
        // The scale and the flag are the page's, so both are exactly one entry per page: a shorter
        // tensor would derive a scale for a page it cannot then record.
        args.scales.require_shape(NAME, &[pages, 1, 1, 1])?;
        if args.scales.dtype != DType::F32 {
            return Err(Error::argument(
                NAME,
                "a page scale is accumulated and compared in f32; another type is a different rule",
            ));
        }
        args.initialized.require_shape(NAME, &[pages, 1, 1, 1])?;
        flags(NAME, &args.initialized)?;
        let page_word = word(NAME, "a page", page)?;
        let heads_word = word(NAME, "a head count", heads)?;
        let width_word = word(NAME, "a head", head_dim)?;

        let module = compute::module(
            &KV_WRITE_SCALED,
            &[
                ("source_ptr", pointer(dtype, false)),
                ("slots_ptr", Value::of("*i32")),
                ("scales_ptr", Value::of("*fp32")),
                ("cache_ptr", Value::of("*fp8e4nv")),
                ("initialized_ptr", Value::of("*u8")),
                ("tokens", Value::of("i64")),
                ("source_row_stride", Value::of("i64")),
                ("page", Value::of("i32")),
                ("heads", Value::of("i32")),
                ("head_dim", Value::of("i32")),
                ("BLOCK", row_tile(head_dim).into()),
                ("PDL", false.into()),
                ("SCAN", SCAN.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        // One program per token: a page's maximum is over every row the launch brings to it, so
        // one program writes each page, the program of the page's first token in the launch, and
        // every other token's returns at once. A launch of no token still runs one program, which
        // writes nothing.
        compute::launch(
            &module,
            LaunchGrid::new([tokens.max(1), 1, 1])?,
            &mut [
                Arg::Read(&args.source),
                Arg::Read(&args.slots),
                Arg::Write(&args.scales),
                Arg::Write(&args.cache),
                Arg::Write(&args.initialized),
                Arg::U64(tokens),
                Arg::U64(source_row_stride),
                Arg::U32(page_word),
                Arg::U32(heads_word),
                Arg::U32(width_word),
            ],
        )
    }
}
