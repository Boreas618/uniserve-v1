//! The cache groups a worker reports.

use serde::{Deserialize, Serialize};

/// History retention policy of a cache group.
///
/// A model whose layers read different histories (for example full and
/// sliding-window attention) reports one group per policy and page shape.
/// Every group draws its pages from the same unit pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CacheGroupKind {
    /// Full attention: every page is retained for the request's lifetime.
    #[default]
    Full,
    /// Sliding-window attention. A reader starting at absolute position `q`
    /// needs the history `[q - window, q)`, so pages that lie entirely before
    /// the oldest position any remaining reader needs are released while the
    /// request continues. `window` is the longest history any reader of the
    /// group needs, not the checkpoint's nominal window.
    SlidingWindow {
        /// History tokens any reader of the group needs. A table keeps one
        /// contiguous run of pages, so no prefix is retained outside the
        /// window.
        window: u32,
    },
    /// The overwritten state of a request, such as a recurrent layer's: the
    /// block at position `k` holds every such layer's state after token
    /// `(k + 1) * block_size - 1`, a checkpoint, and the block at [`LIVE`]
    /// the request's state after its last computed token, which every step
    /// advances in place. A reader continuing from token `t` needs only the
    /// checkpoint that ends at `t`, the page a one-token window holds; a
    /// table names units only for the blocks it holds.
    State,
    /// The draft cache: the K/V of a drafter's layers, which read the whole
    /// history. It is optional derived state: a request decodes correctly
    /// without it, verifying no drafts, so its pages never bound a reuse
    /// of the other groups, and a table may name the padding sentinel for
    /// pages it holds no units for. The entry at position `i` depends on the
    /// tokens before `i + 2`, so a page's contents depend on the token after
    /// the page as well, which its key covers.
    Draft,
}

impl CacheGroupKind {
    /// Returns the history bound in tokens, or `None` for full attention
    /// and for state checkpoints.
    pub const fn window(self) -> Option<u32> {
        match self {
            Self::Full | Self::State | Self::Draft => None,
            Self::SlidingWindow { window } => Some(window),
        }
    }

    /// Whether the group holds state checkpoints rather than K/V rows.
    pub const fn is_state(self) -> bool {
        matches!(self, Self::State)
    }

    /// Whether the group holds the draft cache, which a request may lack.
    pub const fn is_draft(self) -> bool {
        matches!(self, Self::Draft)
    }

    /// The history any reader of the group needs, in tokens, or `None` for
    /// every earlier token: a sliding window's, and one token for a state
    /// group, whose reader continuing from token `t` reads only the
    /// checkpoint ending at `t`, the page a one-token window holds.
    pub const fn reader_window(self) -> Option<u32> {
        match self {
            Self::Full | Self::Draft => None,
            Self::SlidingWindow { window } => Some(window),
            Self::State => Some(1),
        }
    }

    /// The tokens a page's key covers for pages of `block_size` tokens: its
    /// own, and for the draft cache the token after it, which the page's
    /// last entry reads.
    pub const fn key_tokens(self, block_size: u32) -> u32 {
        match self {
            Self::Draft => block_size + 1,
            Self::Full | Self::SlidingWindow { .. } | Self::State => block_size,
        }
    }

    /// Whether the group holds K/V rows every request needs: neither state
    /// checkpoints nor the optional draft cache.
    pub const fn required_rows(self) -> bool {
        matches!(self, Self::Full | Self::SlidingWindow { .. })
    }
}

/// The position of a request's live block in its table of the state group: the block that holds
/// its state after its last computed token, which every step reads and writes in place. A
/// verification's blocks follow it ([`state_blocks`]). It lies past every position a checkpoint
/// of a request of any length takes, `b / block - 1` for a block boundary `b`, so the live block
/// and the verification's never meet a checkpoint.
pub const LIVE: u32 = 1 << 30;

/// The blocks of the state group a running request holds from [`LIVE`] on, beside its
/// checkpoints, in a deployment that drafts `drafts` tokens a step: its live block, and when it
/// speculates one block per token of a verification, `drafts + 1`, which the verification writes
/// the state after each of its tokens into and the accepted one of which becomes the live
/// block's.
pub const fn state_blocks(drafts: u32) -> u32 {
    if drafts > 0 { 1 + drafts + 1 } else { 1 }
}

/// One cache group of a worker's unit pool, reported at handshake.
///
/// A logical page of the group holds `block_size` tokens of every layer in
/// the group and occupies `units_per_page` physical units. Unit and column
/// shapes belong to the worker; the scheduler only needs the page shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheGroup {
    /// History retention policy of the group.
    pub kind: CacheGroupKind,
    /// Tokens stored per logical page; a power of two.
    pub block_size: u32,
    /// Physical units one logical page occupies.
    pub units_per_page: u32,
    /// Global cache-layer ids of this rank's layers in the group, in the
    /// column order the worker stores them.
    pub layer_ids: Vec<u32>,
    /// KV heads this rank stores per layer; for a state group, the heads of
    /// the layers' state partition this rank keeps.
    pub num_kv_heads: u32,
    /// Logical KV heads of each layer across all tensor-parallel members.
    pub total_kv_heads: u32,
    /// First logical KV head stored by this rank.
    pub kv_head_offset: u32,
    /// Elements stored per KV head; one for a state group, whose pages hold
    /// bytes rather than K/V rows.
    pub head_dim: u32,
}

impl CacheGroup {
    /// Whether two groups share retention policy, page shape and logical head
    /// shape, whatever layers and heads each rank stores.
    pub fn same_page_shape(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.block_size == other.block_size
            && self.units_per_page == other.units_per_page
            && self.total_kv_heads == other.total_kv_heads
            && self.head_dim == other.head_dim
    }
}
