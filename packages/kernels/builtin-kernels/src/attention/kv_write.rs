//! Paged KV cache writes and caller-supplied slot ownership validation: dense and unit-scale FP8
//! Triton writes (`kv_write.py`), slot-ownership verification (`_own_slots_kernel`), and fused
//! Blackwell PDL per-page-scaled E4M3 writes (`kv_write_scaled_cuda.cu`).

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::context::{self, Pages};
use hlse::kernel::{Kernel, answer_query};
use hlse::progress::{KeptEntries, KeptEntriesArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file};
use layers::ops::{KEYS, KvWrite, KvWriteArgs, VALUES};

use crate::triton::{F32_PTR_UNALIGNED, I32_ARG, I64_ARG, I64_PTR_UNALIGNED, ptr, ptr_unaligned};

use super::{
    AttentionTactic, block_stride, column, contiguous, flags, heads_of, plane_of, scale_of,
    slot_column, stated, trtllm_unit_fp8, word,
};

/// The scatter of a step's keys and values into dense pages of one type.
const KV_WRITE: Source = Source::Triton {
    files: &[kernel_file!("kv_write.py", "attention/kv_write.py")],
    module: "kv_write",
    kernel: "_kv_write_kernel",
};

/// The base's check of the slots a caller states itself ([`owned`]), a program of the write's
/// source.
const OWN_SLOTS: Source = Source::Triton {
    files: &[kernel_file!("kv_write.py", "attention/kv_write.py")],
    module: "kv_write",
    kernel: "_own_slots_kernel",
};

/// The tokens one program of [`OWN_SLOTS`] checks.
const OWN_SLOTS_BLOCK: usize = 256;

/// Fused Blackwell PDL CUDA quantizing write of both key and value E4M3 planes in one launch
/// (`kernels/attention/kv_write_scaled_cuda.cu`).
pub(crate) const KV_WRITE_SCALED_CUDA: Source = Source::Cuda {
    files: &[
        kernel_file!(
            "kv_write_scaled_build.py",
            "attention/kv_write_scaled_build.py"
        ),
        kernel_file!(
            "kv_write_scaled_cuda.cu",
            "attention/kv_write_scaled_cuda.cu"
        ),
    ],
    module: "kv_write_scaled_build",
};

/// The elements of one cache row a cache-write program covers: the head width rounded up to a
/// power of two, at most this many.
const WRITE_TILE: usize = 128;

/// The cache-write tile of heads `head_dim` elements wide.
fn write_tile(head_dim: usize) -> usize {
    head_dim
        .clamp(1, WRITE_TILE)
        .next_power_of_two()
        .min(WRITE_TILE)
}

/// Validates the caller-supplied `given` slots and the layer's page tables / coordinates required
/// to verify slot ownership, returning `(rows, table_width)`.
pub(super) fn validate_owned_tables(
    operator: &str,
    given: &Tensor,
    keys: &Pages,
    (lengths, offsets, queries): (&Tensor, &Tensor, &Tensor),
    tokens: usize,
) -> Result<(usize, usize)> {
    slot_column(operator, "slots", given, tokens)?;
    let [rows, width] = keys.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the block tables are {:?}, [rows, width] expected",
            keys.tables.shape()
        )));
    };
    contiguous(operator, "block tables", &keys.tables, DType::U32)?;
    contiguous(operator, "writable bits", &keys.writable, DType::U32)?;
    if keys.writable.shape() != keys.tables.shape() {
        return Err(Error::new(format!(
            "{operator}: writable bits {:?} for block tables {:?}: one bit an entry expected",
            keys.writable.shape(),
            keys.tables.shape()
        )));
    }
    column(operator, "lengths", lengths, rows)?;
    column(operator, "offsets", offsets, rows + 1)?;
    column(operator, "queries", queries, rows)?;
    Ok((rows, width))
}

/// The slots a write of the step's tokens takes: the lent ones, `keys.slots`, which the base
/// computed from the rows' tables and writable bits, when the caller states none; otherwise the
/// caller's `given` slots as the base checks them on the device ([`OWN_SLOTS`]), each token's
/// kept only where it is the slot the token's row's table gives its position, in a block the
/// step may write, and `u32::MAX` (no write) elsewhere.
///
/// A token's row and position are those its coordinates state: `lengths`, `offsets` and
/// `queries`, each the caller's where it states them (a drafter's chain step places one token a
/// row past the step's own) and the lent ones otherwise. Whatever slots and coordinates a model
/// computes, its tokens thus write only blocks the rows' tables lend the step writable: no block
/// of a request outside the step, no shared block, nothing past the arena.
pub(super) fn owned(
    operator: &str,
    given: &Tensor,
    keys: &Pages,
    (lengths, offsets, queries): (&Tensor, &Tensor, &Tensor),
    tokens: usize,
) -> Result<Tensor> {
    if !given.is_bound() {
        return keys.slots.narrow(0, 0, keys.slots.len());
    }
    let (rows, width) =
        validate_owned_tables(operator, given, keys, (lengths, offsets, queries), tokens)?;

    let mut slots = Tensor::temporary(&[tokens], DType::I64);
    if tokens == 0 || rows == 0 {
        return Ok(slots);
    }
    let module = compute::module(
        OWN_SLOTS,
        &[
            ("slots_ptr", ptr(DType::I64)),
            ("tables_ptr", ptr(DType::U32)),
            ("writable_ptr", ptr(DType::U32)),
            ("offsets_ptr", ptr(DType::U32)),
            ("lengths_ptr", ptr(DType::U32)),
            ("queries_ptr", ptr(DType::U32)),
            ("owned_ptr", ptr(DType::I64)),
            ("tokens", I64_ARG),
            ("rows", I64_ARG),
            ("width", I64_ARG),
            ("page", I64_ARG),
            ("steps", I32_ARG),
            ("BLOCK", Value::from(OWN_SLOTS_BLOCK)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    // The halvings that bisect `rows` spans down to one: its bit length.
    let steps = usize::BITS - rows.leading_zeros();
    compute::launch(
        &module,
        Grid::linear(tokens.div_ceil(OWN_SLOTS_BLOCK)),
        &mut [
            Arg::Read(given),
            Arg::Read(&keys.tables),
            Arg::Read(&keys.writable),
            Arg::Read(offsets),
            Arg::Read(lengths),
            Arg::Read(queries),
            Arg::Write(&mut slots),
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(width),
            Arg::from(keys.page),
            Arg::from(steps as usize),
        ],
    )?;
    Ok(slots)
}

/// Writes the step's `key` and `value`, `[tokens, kv_heads, head_dim]` each, into the layer's
/// `keys` and `values`, in place: token `t` into slot `slots[t]` of both planes, raising the
/// written flag of every block that receives a row. A negative slot writes nothing, and
/// neither does a slot past the planes' blocks: the programs bound every slot by the plane's
/// `blocks · block_size`, the pages of the device arena the plane is a view of. Both planes are
/// views of the arena at one page stride, a page holding the layer's keys and then its values.
///
/// The planes' element type decides the write. Dense planes, BF16, F16 or F32 in both, receive
/// the rows rounded once into their type, to nearest even, both planes in one launch. E4M3
/// planes receive the rows quantized, both planes in one launch, each page by its own scale:
///
/// ```text
/// proposed = max(|certain rows written to the page|) / 448
/// scale    = max(scale, proposed) for a page that holds entries, and proposed otherwise
/// page     = e4m3(page · old scale / scale)             when the page's scale grew
/// row      = e4m3(clamp(row / scale, ±448))             for every row, a draft's included
/// ```
///
/// so the rows a page already holds keep their decoded values. A page holds entries when the
/// first row written into it is past its first position. A draft neither grows the scale nor
/// re-encodes the page, so what a page commits depends on no draft a verification rejects; a page
/// that receives only drafts and holds nothing takes its scale from its first draft. The drafts
/// are the tokens past the first of each row's span in a step of a stride above one
/// ([`Pages::span`]), whose unquantized rows the write keeps in [`Pages::entries`] for the commit
/// to write the standing ones from (`hlse::progress::CommitEntries`), and every token of a
/// write `ahead` of the step's own: the tokens a caller places by coordinates it states itself,
/// a drafter's chained pass past the step's tokens ([`owned`]), which the next step writes again.
pub(super) fn write(
    operator: &str,
    tactic: AttentionTactic,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    ahead: bool,
) -> Result<()> {
    let (tokens, heads, head_dim) = heads_of(operator, "keys", key)?;
    if value.shape() != key.shape() || value.dtype() != key.dtype() {
        return Err(Error::new(format!(
            "{operator}: keys {:?} {:?} and values {:?} {:?}: one shape and element type \
             expected",
            key.shape(),
            key.dtype(),
            value.shape(),
            value.dtype()
        )));
    }
    heads_of(operator, "values", value)?;
    slot_column(operator, "slots", slots, tokens)?;
    let (page, kv_heads, kv_dim) = plane_of(operator, "keys", keys)?;
    if plane_of(operator, "values", values)? != (page, kv_heads, kv_dim)
        || (kv_heads, kv_dim) != (heads, head_dim)
    {
        return Err(Error::new(format!(
            "{operator}: a step's {heads} heads of {head_dim} into key planes {:?} and value \
             planes {:?}",
            keys.blocks.shape(),
            values.blocks.shape()
        )));
    }
    flags(operator, "keys", keys)?;
    flags(operator, "values", values)?;
    scale_of(operator, "keys", keys)?;
    scale_of(operator, "values", values)?;

    let dense = |dtype| matches!(dtype, DType::Bf16 | DType::F16 | DType::F32);
    let dtype = key.dtype();
    match (keys.blocks.dtype(), values.blocks.dtype()) {
        (DType::Fp8, DType::Fp8) => {
            let (capability, _) = compute::properties()?.capability;
            if trtllm_unit_fp8(tactic, capability, dtype, DType::Fp8, head_dim, page) {
                return write_direct(
                    operator,
                    (key, value),
                    keys,
                    values,
                    slots,
                    (tokens, heads, head_dim, page),
                    true,
                );
            }
            write_scaled_pair(operator, (key, value), keys, values, slots, ahead)
        }
        (cache, other) if cache == other && dense(cache) && dense(dtype) => write_direct(
            operator,
            (key, value),
            keys,
            values,
            slots,
            (tokens, heads, head_dim, page),
            false,
        ),
        (cache, other) => Err(Error::new(format!(
            "{operator}: {cache:?} keys and {other:?} values over {dtype:?} projections: a cache \
             is bf16, f16 or f32 in both planes, or E4M3 in both"
        ))),
    }
}

/// Scatters `key` and `value` into dense or unit-scale FP8 cache pages in a single PDL launch
/// (`kernels/attention/kv_write.py`). When `unit_fp8` is true, values are clamped to `[-448, 448]`
/// before E4M3 rounding and per-page scales are recorded as `1.0` so both trtllm-gen decode and
/// Triton prefill read identical unit-scale values.
fn write_direct(
    operator: &str,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    (tokens, heads, head_dim, page): (usize, usize, usize, usize),
    unit_fp8: bool,
) -> Result<()> {
    let dtype = key.dtype();
    let cache = keys.blocks.dtype();
    let tile = write_tile(head_dim);
    // The blocks both planes hold, which bound every slot the program writes.
    let pages = keys.blocks.shape()[0].min(values.blocks.shape()[0]);
    let stride = block_stride(operator, "keys", &keys.blocks)?;
    if block_stride(operator, "values", &values.blocks)? != stride {
        return Err(Error::new(format!(
            "{operator}: key planes at strides {:?} and value planes at {:?}: one page stride \
             expected",
            keys.blocks.strides(),
            values.blocks.strides()
        )));
    }
    let module = compute::module(
        KV_WRITE,
        &[
            ("key_ptr", ptr_unaligned(dtype)),
            ("value_ptr", ptr_unaligned(dtype)),
            ("key_cache_ptr", ptr_unaligned(cache)),
            ("value_cache_ptr", ptr_unaligned(cache)),
            ("slots_ptr", I64_PTR_UNALIGNED),
            ("key_initialized_ptr", ptr_unaligned(DType::U8)),
            ("value_initialized_ptr", ptr_unaligned(DType::U8)),
            ("key_scale_ptr", F32_PTR_UNALIGNED),
            ("value_scale_ptr", F32_PTR_UNALIGNED),
            ("tokens", I64_ARG),
            ("key_row_stride", I64_ARG),
            ("value_row_stride", I64_ARG),
            ("page", I32_ARG),
            ("pages", I64_ARG),
            ("page_stride", I64_ARG),
            ("heads", I32_ARG),
            ("head_dim", I32_ARG),
            ("TILE", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("UNIT_FP8", Value::Bool(unit_fp8)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let (key_scale_arg, value_scale_arg) = if unit_fp8 {
        (Arg::Write(&mut keys.scales), Arg::Write(&mut values.scales))
    } else {
        (Arg::from(0), Arg::from(0))
    };
    compute::launch(
        &module,
        Grid::new([tokens, (heads * head_dim).div_ceil(tile), 1]),
        &mut [
            Arg::Read(key),
            Arg::Read(value),
            Arg::Write(&mut keys.blocks),
            Arg::Write(&mut values.blocks),
            Arg::Read(slots),
            Arg::Write(&mut keys.written),
            Arg::Write(&mut values.written),
            key_scale_arg,
            value_scale_arg,
            Arg::from(tokens),
            Arg::from(key.strides()[0]),
            Arg::from(value.strides()[0]),
            Arg::from(word(operator, "a page", page)?),
            Arg::from(pages),
            Arg::from(stride),
            Arg::from(word(operator, "a head count", heads)?),
            Arg::from(word(operator, "a head", head_dim)?),
        ],
    )
}

/// Fused quantizing write of `(key, value)`, `[tokens, heads, head_dim]` of BF16 or F32, into
/// both E4M3 planes and their page scales in one Blackwell PDL CUDA launch ([`write`]), a
/// verification's drafts kept in the planes' step entries.
fn write_scaled_pair(
    operator: &str,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    ahead: bool,
) -> Result<()> {
    let dtype = key.dtype();
    let kernel = match dtype {
        DType::Bf16 => "hlse_kv_write_scaled_bf16",
        DType::F32 => "hlse_kv_write_scaled_f32",
        _ => {
            return Err(Error::new(format!(
                "{operator}: an E4M3 cache is written from bf16 or f32 rows, not {dtype:?}"
            )));
        }
    };
    let [tokens, heads, head_dim] = key.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the rows are {:?}, [tokens, heads, head_dim] expected",
            key.shape()
        )));
    };
    if tokens == 0 {
        return Ok(());
    }
    if !crate::triton::capability_at_least(9, 0) {
        return Err(Error::new(format!(
            "{operator}: scaled E4M3 KV cache writes require compute capability >= 9.0"
        )));
    }
    let page = keys.page;
    let key_stride = block_stride(operator, "keys", &keys.blocks)?;
    let value_stride = block_stride(operator, "values", &values.blocks)?;
    let key_pages = keys.blocks.shape()[0];
    let value_pages = values.blocks.shape()[0];
    let row_width = heads * head_dim;

    // A verification keeps its drafts' rows for the commit, `row_width` F32 a token of each
    // plane's step entries, which the base lends for a step of a stride above one.
    let span = keys.span;
    let kept = span > 1 && !ahead;
    if kept {
        for (name, entries) in [("keys", &keys.entries), ("values", &values.entries)] {
            let held = entries.shape().first().copied().unwrap_or(0);
            let width: usize = entries.shape().iter().skip(1).product();
            if !entries.is_bound() || held < tokens || width != row_width {
                return Err(Error::new(format!(
                    "{operator}: a verification of {tokens} tokens of {row_width} keeps its \
                     drafts' {name} in step entries {:?}",
                    entries.shape()
                )));
            }
            contiguous(operator, "step entries", entries, DType::F32)?;
        }
    }

    let module = compute::module(KV_WRITE_SCALED_CUDA, &[("KERNEL", Value::Text(kernel))])?;
    let mut arguments = vec![Arg::Read(key), Arg::Read(value)];
    match kept {
        true => {
            arguments.push(Arg::Write(&mut keys.entries));
            arguments.push(Arg::Write(&mut values.entries));
        }
        // A null pointer: the kernel keeps no draft.
        false => arguments.extend([Arg::from(0_u64), Arg::from(0_u64)]),
    }
    arguments.extend([
        Arg::Read(slots),
        Arg::Write(&mut keys.scales),
        Arg::Write(&mut values.scales),
        Arg::Write(&mut keys.blocks),
        Arg::Write(&mut values.blocks),
        Arg::Write(&mut keys.written),
        Arg::Write(&mut values.written),
        Arg::from(tokens),
        Arg::from(key.strides()[0]),
        Arg::from(value.strides()[0]),
        Arg::from(word(operator, "a page", page)?),
        Arg::from(key_pages),
        Arg::from(value_pages),
        Arg::from(key_stride),
        Arg::from(value_stride),
        Arg::from(word(operator, "a row width", row_width)?),
        Arg::from(word(operator, "a span", span)?),
        Arg::from(usize::from(ahead)),
    ]);
    compute::launch(&module, Grid::new([tokens, 2, 1]), &mut arguments)
}

/// Writes the step's keys and values into the layer's [`KEYS`] and [`VALUES`] ([`write`]).
pub(super) struct BuiltinKvWrite {
    pub(super) tactic: AttentionTactic,
}

impl Kernel<KvWrite> for BuiltinKvWrite {
    fn launch(&self, a: KvWriteArgs<'_>) -> Result<()> {
        const NAME: &str = "kv_write";

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let mut values = context::pages(a.present, a.layer, VALUES)?;
        let tokens = a.key.shape().first().copied().unwrap_or(0);
        let placed = (
            stated(a.lengths, &values.lengths),
            stated(a.offsets, &values.offsets),
            stated(a.queries, &values.queries),
        );
        let slots = owned(NAME, a.slots, &keys, placed, tokens)?;
        let ahead = a.offsets.is_bound();
        write(
            NAME,
            self.tactic,
            (a.key, a.value),
            &mut keys,
            &mut values,
            &slots,
            ahead,
        )
    }

    /// Whether [`write`] under `self.tactic` keeps a verification's drafts in the step's entries
    /// ([`KeptEntries`]): true for every E4M3 cache written with per-page scales, false for
    /// unit-scale E4M3 (trtllm-gen) or 16/32-bit caches.
    fn query(&self, kind: &str, input: &[u8]) -> Result<Option<Vec<u8>>> {
        answer_query::<KeptEntries>(kind, input, |a: KeptEntriesArgs| {
            let Some(&head_dim) = a.extents.last() else {
                return Err(Error::new(
                    "kept_entries: a field of no extents, [..heads, head_dim] expected",
                ));
            };
            if a.cache != DType::Fp8 {
                return Ok(false);
            }

            let (capability, _) = compute::properties()?.capability;
            let unit = trtllm_unit_fp8(self.tactic, capability, a.rows, a.cache, head_dim, a.page);
            Ok(!unit)
        })
    }
}
