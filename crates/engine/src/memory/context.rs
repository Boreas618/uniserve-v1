//! The layout of the contexts a model declares (`specs/design.md` §6.2), as the base derives it.
//!
//! A model declares each context of a request by two facts (whether a written position changes,
//! and what a position depends on) and its bytes a position; it states nothing of how they lie.
//! The base derives what backs each one from a profile run of the model's functions
//! (`crate::package::layout`): which kernels wrote it, at which layers, with which fields. This
//! module holds that derivation's result, which every memory owner of the rank sizes and lends
//! from:
//!
//! | Context | [`Backing`] | Memory | Lent to a forward |
//! | --- | --- | --- | --- |
//! | Appended, written by the forward's attention | [`Backing::Pages`] | Blocks of the cache's pool ([`crate::memory::cache`]) | [`Blocks`](crate::memory::cache::Blocks): every layer's planes over the blocks, the rows' block tables |
//! | Appended, written by the draft's attention | [`Backing::DraftPages`] | The draft group's columns of the same blocks | The same, over the draft's columns |
//! | Appended, the forward's hidden rows | [`Backing::Rows`] | The runner's rows of a step | The rows a draft continues from |
//! | Overwritten | [`Backing::State`] | Each request's live state and its checkpoints ([`crate::memory::state`]) | Each layer's fields, with the batch's state columns (`nn::TokenBatch::state_slots`) |
//! | Appended, keyed by content | [`Backing::Content`] | The rank's encoder outputs | A prefill's image rows |
//!
//! Nothing here is the model's: a model library states no cache shape and no state field, and a
//! package replaced with an unchanged declaration finds its contexts as they are.

use tensor::DType;

use crate::worker::{Error, Result};

/// What backs one context a model declares: the memory the base lays out for it and what it
/// lends a forward of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backing {
    /// The keys and values of every attention layer of the model's forward: `layers` layers of
    /// `kv_heads` heads of `head_dim` on this rank, with the index keys `index_keys` states
    /// beside them for a model whose attention reads the tokens an indexer selects.
    Pages {
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        index_keys: Option<IndexKeys>,
    },
    /// The keys and values of the attention layers of the model's draft function, which its
    /// forward does not write, in the same terms.
    DraftPages {
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        index_keys: Option<IndexKeys>,
    },
    /// A step's last hidden rows, which the model's forward keeps and the next draft reads.
    Rows,
    /// An overwritten context: each of its layers' fields, in layer order, written in place by
    /// every step, whose snapshots the base keeps at block boundaries as checkpoints.
    State(Vec<Vec<StateField>>),
    /// The encoder outputs of a request's images, rows of the model's width keyed by the image.
    Content,
}

/// The index keys an attention layer keeps beside its keys and values: one key of `width`
/// elements per `ratio` consecutive positions of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexKeys {
    /// Elements of one index key.
    pub width: u32,
    /// Positions one key stands for; it divides the block size.
    pub ratio: u32,
}

/// One field of one layer of an overwritten context, as the kernel that writes it states it in
/// the profile run: its element type and its extents after the slot axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateField {
    /// What the field holds, for diagnostics and the cache's field names.
    pub name: &'static str,
    /// The element type of its buffer.
    pub dtype: DType,
    /// Its extents after the slot axis.
    pub dims: Vec<usize>,
    /// Whether the field keeps the state after each token of a decode-phase row in a slot of
    /// its own, so a verification's acceptance chooses the slot that stands rather than copying
    /// state (`nn::TokenBatch::state_indices`): a request of a speculating deployment then owns
    /// `draft_tokens + 1` slots of the field. A field that keeps one slot per request, such as a
    /// convolution window that holds its draft rows inside its own slot, is not stepwise.
    pub stepwise: bool,
    /// How its first extent holds the slot's state ([`Extent`]).
    pub extent: Extent,
}

/// How the first extent of a state field holds a slot's state, which a deployment of other
/// drafts lays out otherwise: what a checkpoint keeps of the field, what a forward that starts
/// at a block boundary reads, which no count of drafts changes, and where a slot's state lies
/// in it.
///
/// A block is a whole number of groups of every [`Extent::Ring`], so the state a forward from a
/// block boundary reads is what the field holds at zero drafts, its first
/// [`StateField::kept_rows`] entries: a checkpoint keeps those, whatever the deployment drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// Extents no count of drafts changes: the whole field is the slot's state.
    Whole,
    /// A causal convolution's window: `history` inputs, then an entry per token a step may
    /// draft. A decode-phase row of a deployment that states request slots reads the history
    /// from entry `num_accepted − 1` (`nn::TokenBatch::num_accepted`), and every other row from
    /// entry zero.
    Window {
        /// The inputs before a token the convolution reads.
        history: usize,
    },
    /// A ring of a request's most recent positions, position `p` at entry `p mod entries`, its
    /// entries a whole number of groups of `group` positions. A forward reads only the entries
    /// of the group open at its first position, and entries past the last committed position are
    /// overwritten when their positions are computed again.
    Ring {
        /// The positions of one group, which divides the ring and every block.
        group: usize,
    },
}

impl StateField {
    /// The entries of the field's first extent a checkpoint keeps: every entry of an
    /// [`Extent::Whole`] field, a window's history, and a ring's first group, the entries each
    /// holds at zero drafts (one for a field of no extent).
    pub fn kept_rows(&self) -> usize {
        match self.extent {
            Extent::Whole => self.dims.first().copied().unwrap_or(1),
            Extent::Window { history } => history,
            Extent::Ring { group } => group,
        }
    }

    /// The bytes one entry of the field's first extent occupies: the bytes of a slot for a
    /// field of no extent.
    ///
    /// # Errors
    ///
    /// As [`Self::bytes`].
    pub fn row_bytes(&self) -> Result<u64> {
        let rows = self.dims.first().copied().unwrap_or(1).max(1);

        Ok(self.bytes()? / rows as u64)
    }

    /// The bytes a checkpoint keeps of one slot of the field, its first [`Self::kept_rows`]
    /// entries: the same for every count of drafts.
    ///
    /// # Errors
    ///
    /// As [`Self::bytes`].
    pub fn kept_bytes(&self) -> Result<u64> {
        Ok(self.kept_rows() as u64 * self.row_bytes()?)
    }

    /// The bytes one slot of the field occupies.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an element type the operator ABI gives no whole-byte width, whose
    /// slot has no byte count to state.
    pub fn bytes(&self) -> Result<u64> {
        let elements: usize = self.dims.iter().product();
        let element = ops::abi::bytes(self.dtype).ok_or_else(|| {
            Error::Invalid(format!(
                "the state field {} holds {} elements, which have no whole-byte width",
                self.name,
                ops::abi::name(self.dtype)
            ))
        })?;

        Ok(elements as u64 * element)
    }
}

/// The bytes one slot of one layer's `fields` occupies.
///
/// # Errors
///
/// As [`StateField::bytes`], for the first field without a whole-byte element width.
pub fn layer_bytes(fields: &[StateField]) -> Result<u64> {
    fields.iter().map(StateField::bytes).sum()
}

/// An appended context of keys and values as [`Backing::Pages`] and [`Backing::DraftPages`] state
/// it: `(layers, kv_heads, head_dim, index_keys)`.
pub type KeyValues = (u32, u32, u32, Option<IndexKeys>);

/// The context of `contexts` the model's forward writes its keys and values into; `None` for a
/// model that declares none.
pub fn pages(contexts: &[(String, Backing)]) -> Option<KeyValues> {
    contexts.iter().find_map(|(_, backing)| match *backing {
        Backing::Pages {
            layers,
            kv_heads,
            head_dim,
            index_keys,
        } => Some((layers, kv_heads, head_dim, index_keys)),
        _ => None,
    })
}

/// The context of `contexts` the draft function writes its keys and values into, in the terms
/// of [`pages`]; `None` for a model that computes no draft function.
pub fn draft_pages(contexts: &[(String, Backing)]) -> Option<KeyValues> {
    contexts.iter().find_map(|(_, backing)| match *backing {
        Backing::DraftPages {
            layers,
            kv_heads,
            head_dim,
            index_keys,
        } => Some((layers, kv_heads, head_dim, index_keys)),
        _ => None,
    })
}

/// Every layer of the overwritten contexts of `contexts`, the first context's first: the fields
/// each keeps. Empty for a model that declares none.
pub fn state_layers(contexts: &[(String, Backing)]) -> Vec<Vec<StateField>> {
    contexts
        .iter()
        .filter_map(|(_, backing)| match backing {
            Backing::State(layers) => Some(layers.iter().cloned()),
            _ => None,
        })
        .flatten()
        .collect()
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::{Extent, StateField};

    /// A field's slot is its elements' bytes; an element narrower than a byte has no slot bytes.
    #[test]
    fn a_state_field_states_its_slot_bytes_or_refuses_a_sub_byte_element() {
        let field = |dtype| StateField {
            name: "conv",
            dtype,
            dims: vec![3, 32],
            stepwise: false,
            extent: Extent::Window { history: 3 },
        };

        assert_eq!(field(DType::BF16).bytes().unwrap(), 3 * 32 * 2);
        assert!(field(DType::F4).bytes().is_err());
    }

    /// A checkpoint keeps what a field holds at zero drafts: all of a field no draft count
    /// changes, a window's history before its draft entries, and a ring's first group.
    #[test]
    fn a_checkpoint_keeps_what_a_field_holds_at_zero_drafts() {
        let field = |dims: Vec<usize>, extent| StateField {
            name: "field",
            dtype: DType::BF16,
            dims,
            stepwise: false,
            extent,
        };

        let whole = field(vec![4, 4, 4], Extent::Whole);
        assert_eq!(whole.kept_rows(), 4);
        assert_eq!(whole.kept_bytes().unwrap(), whole.bytes().unwrap());

        // A window of three inputs with two draft entries keeps its three inputs.
        let window = field(vec![5, 32], Extent::Window { history: 3 });
        assert_eq!(window.row_bytes().unwrap(), 32 * 2);
        assert_eq!(window.kept_bytes().unwrap(), 3 * 32 * 2);

        // A ring of two groups of four keeps one group.
        let ring = field(vec![8, 16], Extent::Ring { group: 4 });
        assert_eq!(ring.kept_bytes().unwrap(), 4 * 16 * 2);
    }
}
