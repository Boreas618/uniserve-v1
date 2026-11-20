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
//! | Overwritten | [`Backing::State`] | Blocks of the state group in the cache's pool: each request's live block and its checkpoints ([`crate::memory::cache`]) | Each layer's fields as views of the pool, with the batch's state columns (`nn::TokenBatch::state_blocks`) |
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
/// the profile run: its element type and the extents of one request's state of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateField {
    /// What the field holds, for diagnostics and the cache's field names.
    pub name: &'static str,
    /// The element type of its state.
    pub dtype: DType,
    /// The extents of one request's state of the field.
    pub dims: Vec<usize>,
}

impl StateField {
    /// The bytes one request's state of the field occupies.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an element type the operator ABI gives no whole-byte width, whose
    /// state has no byte count to state.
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

/// The bytes one request's state of one layer's `fields` occupies.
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

    use super::StateField;

    /// A field's state is its elements' bytes; an element narrower than a byte has no byte count.
    #[test]
    fn a_state_field_states_its_bytes_or_refuses_a_sub_byte_element() {
        let field = |dtype| StateField {
            name: "conv",
            dtype,
            dims: vec![3, 32],
        };

        assert_eq!(field(DType::BF16).bytes().unwrap(), 3 * 32 * 2);
        assert!(field(DType::F4).bytes().is_err());
    }
}
