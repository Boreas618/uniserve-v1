//! Paged attention over a prefix cache.
//!
//! One operator for every attention a model computes over paged keys and values — a prefill of
//! packed query rows and a decode of one query per row — with the phase in its arguments, because
//! the two phases select different programs inside a kernel, and its key
//! ([`PagedAttention::key`]) is the phase, the query and cache types and the head and page widths
//! a kernel specializes on.
//!
//! ```text
//! query      [tokens, q_heads, head_dim]      one dtype, row-major
//! key        [pages, page_size, kv_heads, head_dim]   pages of one cache
//! value      [pages, page_size, kv_heads, head_dim]
//! page_table [batch, max_pages] u32           each row's pages, from column 0
//! seq_lens   [batch] u32                      keys visible to the row's last query
//! cum_seq_lens_q [batch + 1] u32              prefill only: query offsets of the packed rows
//! out        [tokens, q_heads, head_dim]
//! ```
//!
//! The cache is the layout `kv_write` produces (see [`crate::kv`]): `[pages, page_size, kv_heads,
//! head_dim]`, read here through strides, so a cache that stores keys and values in one allocation at
//! two offsets, or interleaves pages, needs no copy. Keys and values may address the same pages as
//! one view of twice the extent.
//!
//! `page_table`'s entries are indices below `pages`, and nothing here checks that: the kernel
//! dereferences every entry it reads into the cache with no bound, so the invariant belongs to the
//! table's producer — the allocator that attaches a page — and a check on this side would have to
//! read device memory to say anything. `max_pages` bounds the *columns* a row may use, not the
//! values in them.
//!
//! `seq_lens` is the second half of the same statement, and it is the one a length carries: a row's
//! `seq_lens` entry is at most `max_pages · page_size`. A kernel derives the pages it walks from
//! that entry (`ceil(len / page_size)`), so a longer length reads table columns past the row's
//! width — another row's entries, or past the table — and then dereferences whatever they hold as
//! page ids.
//!
//! # The mathematics
//!
//! For query row `t` with head `h`, with `s_j = scale · q_t,h · k_{j,h}` over the visible keys `j`:
//!
//! ```text
//! p_j   = exp(s_j − max_j s_j)
//! out_t,h = Σ_j p_j v_{j,h} / Σ_j p_j
//! ```
//!
//! accumulated in FP32 and rounded once to the output dtype. The visibility is the causal mask (a
//! key `j` is visible to a query at position `i` when `j ≤ i`) plus, when a history window is
//! launched, `j ≥ i − window_left`, and the dense mask when the call is not causal.
//!
pub mod dense;
pub mod indexed;
pub mod sparse;

pub use dense::{DenseArgs, DenseAttention};
pub use indexed::{IndexScores, IndexScoresArgs, IndexedAttention, IndexedAttentionArgs};
pub use sparse::{SparseArgs, SparseAttention};

use std::fmt;

use platform::DeviceId;
use tensor::Device;

use crate::operand::Operand;
use crate::{Error, Operator, Result, abi};

/// The bytes of one arrival counter of a decode's multi-block reduction.
const COUNTER_BYTES: u64 = 4;

/// The counters a decode's workspace holds come in whole groups of this many, as the kernel's
/// semaphores expect.
const COUNTER_GROUP: u64 = 8;

/// The bytes at the head of a paged attention's workspace that hold a decode's arrival counters
/// on `device`, for `rows` rows of `q_heads` query heads: one counter per (row, query head) pair
/// and at least one per multiprocessor of the device (`platform::DeviceId::multiprocessors`, the
/// count the expert exchange states of a rank's device), in whole groups of [`COUNTER_GROUP`], as
/// the trtllm-gen kernel carves its workspace. The meta device launches no decode, so its
/// counters are the (row, head) pairs alone.
///
/// A prefill's split-key scratch starts at the head of the same workspace, so a forward clears
/// these bytes once before its first decode attention.
///
/// # Errors
///
/// [`Error::ForeignTensor`] for a device of another backend, and the driver's failure to state
/// the multiprocessor count.
pub fn arrival_counter_bytes(device: &Device, rows: u64, q_heads: u64) -> Result<u64> {
    let multiprocessors = match crate::device::gpu(device, "an attention workspace")? {
        Some(ordinal) => {
            let id = DeviceId(i32::try_from(ordinal).map_err(|_| {
                Error::Shape(format!("GPU {ordinal} is outside the driver's ordinals"))
            })?);
            u64::from(id.multiprocessors()?)
        }
        None => 0,
    };

    Ok(counter_bytes(
        rows.saturating_mul(q_heads).max(multiprocessors),
    ))
}

/// The bytes `slots` arrival counters take at the head of a decode's workspace: whole groups of
/// [`COUNTER_GROUP`] counters of [`COUNTER_BYTES`] each.
pub const fn counter_bytes(slots: u64) -> u64 {
    slots.next_multiple_of(COUNTER_GROUP) * COUNTER_BYTES
}

/// Which half of a batch's attention work a call computes.
///
/// Prefill packs several query rows per sequence; decode has one query per row. A kernel
/// computes the two with different programs and grids, so the phase is the first segment of the
/// call's key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Phase {
    /// Packed query rows with `cum_seq_lens_q` offsets.
    Prefill,
    /// One query row per sequence, aligned to the end of its keys.
    Decode,
}

impl fmt::Display for Phase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        })
    }
}

/// The arguments of one attention call.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[tokens, q_heads, head_dim]` queries, row-major on the last axis.
    pub query: Operand,
    /// `[pages, page_size, kv_heads, head_dim]` cached keys.
    pub key: Operand,
    /// `[pages, page_size, kv_heads, head_dim]` cached values.
    pub value: Operand,
    /// `[pages, 1, 1, 1]` f32: each page's key scale, required for a quantized cache and absent
    /// otherwise. The page holds `key / scale`, and the kernel multiplies it back in FP32.
    pub key_scale: Option<Operand>,
    /// `[pages, 1, 1, 1]` f32: each page's value scale, as `key_scale`.
    pub value_scale: Option<Operand>,
    /// `[batch, max_pages]` u32: each row's pages.
    pub page_table: Operand,
    /// `[batch]` u32: keys visible to the row's last query.
    pub seq_lens: Operand,
    /// `[batch + 1]` u32: packed query offsets; empty at decode.
    pub cum_seq_lens_q: Operand,
    /// `[tokens, q_heads, head_dim]` output.
    #[written]
    pub out: Operand,
    /// `[bytes]` u8 transient workspace of the kernel, zeroed before its first use.
    pub workspace: Operand,
    /// Which half of the batch's attention work the call computes.
    pub phase: Phase,
    /// Softmax scale applied to `q · k` before the exponential.
    pub scale: f32,
    /// Inclusive history window in keys; `-1` for none.
    pub window_left: i32,
    /// Whether a prefill applies the causal mask; decode is causal by construction.
    pub causal: bool,
}

/// Paged attention.
pub struct PagedAttention;

impl Operator for PagedAttention {
    const NAME: &'static str = proto::module::operator::PAGED_ATTENTION;

    type Args<'a> = Args;

    /// `<phase>/<query>/<cache>/<head_dim>/<page>`: the phase, the element types of the queries
    /// and of the cached keys and values, the head width and the page's tokens, such as
    /// `decode/bf16/bf16/128/64`. A kernel's programs are compiled for these, so a kernel that
    /// serves only some of them registers at their paths.
    fn key(arguments: &Args) -> String {
        format!(
            "{}/{}/{}/{}/{}",
            arguments.phase,
            abi::name(arguments.query.dtype),
            abi::name(arguments.key.dtype),
            arguments.query.last(),
            arguments.key.dims().get(1).copied().unwrap_or(0)
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::*;

    /// A call's key names its phase, its two element types, its head width and its page: the
    /// values a kernel's programs are compiled for.
    #[test]
    fn a_calls_key_names_the_phase_the_types_the_head_and_the_page() {
        let view =
            |dtype, dims: &[u64]| Operand::new(DevicePtr::from_address(0x1_0000), dtype, dims);
        let arguments = Args {
            query: view(DType::BF16, &[8, 32, 128]),
            key: view(DType::F8E4M3, &[16, 64, 4, 128]),
            value: view(DType::F8E4M3, &[16, 64, 4, 128]),
            key_scale: Some(view(DType::F32, &[16, 1, 1, 1])),
            value_scale: Some(view(DType::F32, &[16, 1, 1, 1])),
            page_table: view(DType::U32, &[8, 2]),
            seq_lens: view(DType::U32, &[8]),
            cum_seq_lens_q: view(DType::U32, &[0]),
            out: view(DType::BF16, &[8, 32, 128]),
            workspace: view(DType::U8, &[64]),
            phase: Phase::Decode,
            scale: 0.088,
            window_left: -1,
            causal: true,
        };
        assert_eq!(PagedAttention::key(&arguments), "decode/bf16/f8e4m3/128/64");
    }
}
