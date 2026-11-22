//! Declaration-driven context retention policies reported by workers.
//!
//! Replaces the fixed `CacheGroupKind` enum with [`ContextPolicy`], parameterized solely by the
//! properties a model's `Model::state` declares (`Kind::{Append, Overwrite}`, `window`,
//! `by_content`, `after`). Every context group draws its pages from the same unified unit pool.

use serde::{Deserialize, Serialize};
use evoserve_core::contexts::Kind;

#[derive(Serialize, Deserialize)]
#[serde(remote = "Kind", rename_all = "snake_case")]
enum KindSerde {
    Append,
    Overwrite,
}

/// Declaration-driven retention and keying policy of one context group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextPolicy {
    /// How positions evolve: appended once or overwritten in place with block-boundary snapshots.
    #[serde(with = "KindSerde")]
    pub kind: Kind,
    /// Sliding-window retention in positions (`0` = unbounded full history).
    pub window: u32,
    /// Whether positions are keyed by content alone rather than prefix.
    pub by_content: bool,
    /// The input positions after a position its entry depends on beside every input up to it,
    /// as a drafter's entry embeds the token after its position
    /// (`evoserve::context::Context::after`): the key of a block `k` of `B` positions covers the
    /// prefix through `k · B + after`. Zero for an entry of the inputs up to its position.
    #[serde(default)]
    pub after: u32,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self::append()
    }
}

impl ContextPolicy {
    /// Unbounded appended context (full history retention).
    pub const fn append() -> Self {
        Self {
            kind: Kind::Append,
            window: 0,
            by_content: false,
            after: 0,
        }
    }

    /// Appended context retaining the trailing `window` positions.
    pub const fn windowed(window: u32) -> Self {
        Self {
            kind: Kind::Append,
            window,
            by_content: false,
            after: 0,
        }
    }

    /// Overwritten context kept live in place at [`LIVE`] with checkpoints at block boundaries.
    pub const fn overwrite() -> Self {
        Self {
            kind: Kind::Overwrite,
            window: 0,
            by_content: false,
            after: 0,
        }
    }

    /// This policy for entries that also depend on the `positions` input positions after their
    /// own.
    #[must_use]
    pub const fn after(mut self, positions: u32) -> Self {
        self.after = positions;
        self
    }

    /// Returns the sliding-window bound in positions, or `None` when unbounded or overwritten.
    pub const fn window(self) -> Option<u32> {
        if matches!(self.kind, Kind::Append) && self.window > 0 {
            Some(self.window)
        } else {
            None
        }
    }

    /// Whether the group holds overwritten state and its checkpoints rather than appended rows.
    pub const fn is_overwrite(self) -> bool {
        matches!(self.kind, Kind::Overwrite)
    }

    /// Whether the group retains full unbounded history on a required appended context.
    pub const fn is_full_history(self) -> bool {
        matches!(self.kind, Kind::Append) && self.window == 0 && !self.by_content
    }

    /// History any reader continuing from position `t` needs, in positions, or `None` for every
    /// earlier position: the declared `window`, or `Some(1)` for an overwritten context whose
    /// reader restores only the checkpoint ending at `t`.
    pub const fn reader_window(self) -> Option<u32> {
        match self.kind {
            Kind::Overwrite => Some(1),
            Kind::Append if self.window > 0 => Some(self.window),
            Kind::Append => None,
        }
    }

    /// Whether the group holds required appended rows every request needs.
    pub const fn required_rows(self) -> bool {
        matches!(self.kind, Kind::Append) && !self.by_content
    }
}

/// The position of a request's live block in its table of an overwritten context: the block that
/// holds its state after its last computed position, which every step reads and writes in place.
pub const LIVE: u32 = 1 << 30;

/// The blocks of an overwritten context a running request holds from [`LIVE`] on, beside its
/// checkpoints, in a deployment whose function proposes `proposed` tokens after a row's next
/// one, so that a row continued from the device takes a stride of `proposed + 1` tokens: its
/// live block, and for a stride above one a block per token beside it, which keeps the state
/// after that token (`runner::step::columns`, state blocks).
pub const fn state_blocks(proposed: u32) -> u32 {
    if proposed > 0 { 1 + proposed + 1 } else { 1 }
}

/// One context group of a worker's unit pool, reported at handshake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheGroup {
    /// Declaration-driven retention and keying policy of the group.
    pub policy: ContextPolicy,
    /// Tokens stored per logical page; a power of two.
    pub block_size: u32,
    /// Physical units one logical page occupies.
    pub units_per_page: u32,
    /// Global layer ids of this rank's layers in the group, in the column order the worker stores.
    pub layer_ids: Vec<u32>,
    /// KV heads this rank stores per layer (or state partition count for overwritten contexts).
    pub num_kv_heads: u32,
    /// Logical KV heads of each layer across all tensor-parallel members.
    pub total_kv_heads: u32,
    /// First logical KV head stored by this rank.
    pub kv_head_offset: u32,
    /// Elements stored per KV head (`1` for overwritten byte blocks).
    pub head_dim: u32,
}

impl CacheGroup {
    /// Whether two groups share policy, page shape, and logical head shape.
    pub fn same_page_shape(&self, other: &Self) -> bool {
        self.policy == other.policy
            && self.block_size == other.block_size
            && self.units_per_page == other.units_per_page
            && self.total_kv_heads == other.total_kv_heads
            && self.head_dim == other.head_dim
    }
}
