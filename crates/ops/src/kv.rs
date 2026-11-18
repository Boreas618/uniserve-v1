//! Writing the keys and values of the current tokens into the paged KV cache.
//!
//! The cache of one attention type is laid out as
//!
//! ```text
//! key   [pages, page_size, kv_heads, head_dim]   elements of the cache's dtype
//! value [pages, page_size, kv_heads, head_dim]
//! key.initialized, value.initialized  [pages, 1, 1, 1]   u8, one flag per page
//! ```
//!
//! which is the layout `paged_attention` reads (the store's
//! `[blocks, block_size, local_kv_heads, head_dim]` with a per-block `initialized` marker). A write
//! scatters one row per token into the slot the scheduler assigned it; a slot of `u32::MAX` writes
//! nothing and initializes nothing, so a token that is not persisted leaves the page as it was. A
//! flag is raised when a page receives its first element: the owner of a page zeroes only storage
//! it created, and a reader must not read a page before it is initialized.
//!
//! A **dense cache** (BF16, F16 or F32) may hold another element type than the keys and values: a
//! BF16 model may keep an F16 cache, and an F32 model a BF16 one. `kv_write` rounds each element once
//! into the cache's type, to nearest even, as it stores it; a cache of the keys' own type receives
//! them unchanged. The rounding is the store's own, so a narrower cache costs no pass of its own and
//! a source of the cache's type is a plain copy.
//!
//! An **FP8 cache** is filled by a scaled write instead: the same scatter, with each element divided by
//! the page's own scale and rounded to E4M3 on the way in. That scale is one `[pages, 1, 1, 1]` f32
//! per plane, the same buffer the read side multiplies back, and the write derives it from the values
//! it is about to store rather than receiving it.
//! Splitting the two writes is what keeps the scale out of the scatter that does not need one:
//! `kv_write` has no scale operand, and two implementations of it agree bit for bit.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `kv_write`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[tokens, heads, head_dim]` keys, BF16, F16 or F32.
    pub key: Operand,
    /// `[tokens, heads, head_dim]` values, of the keys' element type.
    pub value: Operand,
    /// `[pages, page, heads, head_dim]`, BF16, F16 or F32: each element is rounded once into it,
    /// to nearest even, as it is stored. An FP8 cache is filled by [`KvWriteScaled`], which
    /// divides by the page's scale on the way in: a reader of an FP8 plane multiplies by a scale
    /// this operator would not have applied, so it refuses one.
    #[written]
    pub key_cache: Operand,
    /// `[pages, page, heads, head_dim]`, of the key cache's element type.
    #[written]
    pub value_cache: Operand,
    /// `[tokens]` u32: the flat slot `page · page_size + offset` of each token, or `u32::MAX`.
    pub slots: Operand,
    /// `[pages, 1, 1, 1]` u8 initialization flags of the key cache.
    #[written]
    pub key_initialized: Operand,
    /// `[pages, 1, 1, 1]` u8 initialization flags of the value cache.
    #[written]
    pub value_initialized: Operand,
}

/// Scatter of the current tokens into the paged cache.
pub struct KvWrite;

impl Operator for KvWrite {
    const NAME: &'static str = proto::module::operator::KV_WRITE;

    type Args<'a> = Args;
}

/// The arguments of `kv_write_scaled`.
#[derive(Clone, crate::Args)]
pub struct ScaledWriteArgs {
    /// `[tokens, heads · head_dim]` the layer's rotated keys or values, in full precision (BF16 or
    /// F32).
    pub source: Operand,
    /// `[tokens]` u32: the flat slot `page · page_size + offset` of each token, or `u32::MAX`.
    pub slots: Operand,
    /// `[pages, 1, 1, 1]` f32: each page's scale, read for the growth rule and written back.
    #[written]
    pub scales: Operand,
    /// `[pages, page, heads, head_dim]` E4M3: the cache, read and rewritten for a page whose scale
    /// grew and written at the new rows for every other.
    #[written]
    pub cache: Operand,
    /// `[pages, 1, 1, 1]` u8 initialization flags, written with the scale in the same launch.
    #[written]
    pub initialized: Operand,
}

/// The scale-deriving write into an FP8 cache.
///
/// A write that is handed a scale can agree with another to the encoding's own bound; this one
/// *decides* the scale from the values it is about to store, grows the page's scale when it must,
/// and rewrites the page so that rows written earlier keep their decoded values. Its rule is the
/// prefix cache's quantizing write: `proposed = max|v| / 448`, `updated = max(scale, proposed)`
/// for an initialized page and `proposed` otherwise, the page re-encoded from the old scale to the
/// new when it grew, then the new rows stored at `updated`.
///
/// **The scale is derived, never supplied.** It follows from the values about to be stored, and an
/// FP8 cache takes its scales per block: a checkpoint's per-tensor `k_scale`/`v_scale` floats have
/// no reader here, and a block whose initialized flag is clear discards whatever its scale buffer
/// held. A per-tensor scale would be a different layout with a different reader, not a mode of
/// this operator.
///
/// **A block is a page.** The scale this operator maintains is one number per page, indexed by the
/// page of each token's slot - the unit this write fills and `paged_attention` reads. That is the
/// layout the reference states (`shape = (num_blocks, block_size, heads, head_dim)`,
/// `scale = (num_blocks, 1, 1, 1)`), where a block *is* a page.
///
/// The cache's element type is E4M3 by the layout every reader agrees on.
pub struct KvWriteScaled;

impl Operator for KvWriteScaled {
    const NAME: &'static str = proto::module::operator::KV_WRITE_SCALED;

    type Args<'a> = ScaledWriteArgs;
}
