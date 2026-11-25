//! Declaration-driven context layouts derived from `Model::state` (the architecture documentation C3,
//! the architecture documentation).
//!
//! A model declares each context solely by its [`ContextDecl`] (`kind`, `window`, `by_content`,
//! `bytes_per_position`). The base profiles the model's functions to derive the backing planes or
//! overwritten field tensors for each declared context without any fixed backing enum:
//! sliding-window contexts, multiple appended contexts, multiple overwritten contexts (including
//! video diffusion trajectories), and content-keyed contexts all use the same [`ContextLayout`]
//! representation.

use tensor::DType;
use evoserve_core::contexts::{ContextDecl, Kind};

use crate::error::{Error, Result};

/// Derived attention-plane geometry for an appended context written by attention layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPlanes {
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub index_keys: Option<IndexKeys>,
}

/// Where a field an appended context declares lies in the pool. The pool keeps a context's first
/// two fields as its two planes, which hold an entry of `[kv_heads, head_dim]` at every position
/// of every layer, in the element type the deployment stores the cache in (a quantized plane
/// with one scale a block); and a third as its index keys, one entry of `[width]` every `ratio`
/// positions in the type the layers compute in ([`IndexKeys`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageField {
    /// Plane `0` or `1`.
    Plane(usize),
    /// The index keys.
    Index,
}

impl PageField {
    /// The place of the field declared at `index` among an appended context's fields; `None` for
    /// a field past the three the pool keeps.
    pub fn of(index: usize) -> Option<Self> {
        match index {
            0 | 1 => Some(Self::Plane(index)),
            2 => Some(Self::Index),
            _ => None,
        }
    }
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
    /// The field's name as the model declared it: what a kernel asks the base for it by
    /// (`context::field`), and the pool's name for it.
    pub name: String,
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

/// Unified declaration-driven layout of one context declared by a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextLayout {
    /// Declared context name.
    pub name: String,
    /// Pure core context declaration (`Kind`, `window`, `by_content`, `bytes_per_position`).
    pub decl: ContextDecl,
    /// Attention planes derived when attention kernels write this appended context.
    pub planes: Option<AttentionPlanes>,
    /// The fields each layer keeps, as the model declared them: a position's entries of an
    /// appended context's planes, or a request's state of an overwritten context.
    pub fields: Vec<Vec<StateField>>,
    /// True when this appended context carries ephemeral step rows rather than pool blocks.
    pub ephemeral: bool,
    /// The positions past a step's last one a step writes of this appended context of
    /// attention planes (`evoserve::context::Context::ahead`); zero otherwise.
    pub ahead: u32,
    /// The input positions after a position its entry depends on, for an appended context of
    /// attention planes whose model declares it (`evoserve::context::Context::after`); zero
    /// otherwise.
    pub after: u32,
}

impl ContextLayout {
    /// Appended attention-plane context of `fields` at each position of each of its layers.
    pub fn appended_planes(
        name: impl Into<String>,
        (window, bytes_per_position): (usize, u64),
        planes: AttentionPlanes,
        fields: Vec<StateField>,
    ) -> Self {
        let name = name.into();
        let mut decl = ContextDecl::new(name.clone(), Kind::Append, window, false);
        decl.bytes_per_position = bytes_per_position;
        Self {
            name,
            decl,
            fields: vec![fields; planes.layers as usize],
            planes: Some(planes),
            ephemeral: false,
            ahead: 0,
            after: 0,
        }
    }

    /// Overwritten context backed by live pool blocks and block-boundary COW snapshots.
    pub fn overwritten(
        name: impl Into<String>,
        bytes_per_position: u64,
        fields: Vec<Vec<StateField>>,
    ) -> Self {
        let name = name.into();
        let mut decl = ContextDecl::new(name.clone(), Kind::Overwrite, 0, false);
        decl.bytes_per_position = bytes_per_position;
        Self {
            name,
            decl,
            planes: None,
            fields,
            ephemeral: false,
            ahead: 0,
            after: 0,
        }
    }

    /// Content-keyed appended context (encoder outputs keyed by content digest).
    pub fn content(
        name: impl Into<String>,
        bytes_per_position: u64,
        fields: Vec<StateField>,
    ) -> Self {
        let name = name.into();
        let mut decl = ContextDecl::new(name.clone(), Kind::Append, 0, true);
        decl.bytes_per_position = bytes_per_position;
        Self {
            name,
            decl,
            planes: None,
            fields: vec![fields],
            ephemeral: false,
            ahead: 0,
            after: 0,
        }
    }

    /// Ephemeral appended context carrying per-step rows rather than pool pages.
    pub fn ephemeral_rows(name: impl Into<String>, bytes_per_position: u64) -> Self {
        let name = name.into();
        let mut decl = ContextDecl::new(name.clone(), Kind::Append, 0, false);
        decl.bytes_per_position = bytes_per_position;
        Self {
            name,
            decl,
            planes: None,
            fields: Vec::new(),
            ephemeral: true,
            ahead: 0,
            after: 0,
        }
    }

    /// This appended context of attention planes, a step writing it at up to `positions`
    /// positions past its last.
    #[must_use]
    pub fn ahead(mut self, positions: u32) -> Self {
        self.ahead = positions;
        self
    }

    /// This appended context of attention planes, its entries also depending on the
    /// `positions` input positions after their own.
    #[must_use]
    pub fn after(mut self, positions: u32) -> Self {
        self.after = positions;
        self
    }

    /// Whether this context is keyed by content.
    pub fn is_content(&self) -> bool {
        self.decl.by_content
    }

    /// Whether this context is overwritten in place with COW snapshots.
    pub fn is_overwrite(&self) -> bool {
        self.decl.kind == Kind::Overwrite
    }
}

/// An appended context of keys and values: `(layers, kv_heads, head_dim, index_keys)`.
pub type KeyValues = (u32, u32, u32, Option<IndexKeys>);

/// The primary appended attention-plane context of `contexts`; `None` for a model that declares none.
pub fn pages(contexts: &[ContextLayout]) -> Option<KeyValues> {
    contexts.iter().find_map(|ctx| {
        ctx.planes
            .map(|p| (p.layers, p.kv_heads, p.head_dim, p.index_keys))
    })
}

/// Every appended attention-plane context of `contexts`, in declaration order.
pub fn all_pages(contexts: &[ContextLayout]) -> Vec<(&str, KeyValues)> {
    contexts
        .iter()
        .filter_map(|ctx| {
            ctx.planes.map(|p| {
                (
                    ctx.name.as_str(),
                    (p.layers, p.kv_heads, p.head_dim, p.index_keys),
                )
            })
        })
        .collect()
}

/// Every layer of the overwritten contexts of `contexts`, in declaration order.
pub fn state_layers(contexts: &[ContextLayout]) -> Vec<Vec<StateField>> {
    contexts
        .iter()
        .filter(|ctx| ctx.is_overwrite())
        .flat_map(|ctx| ctx.fields.iter().cloned())
        .collect()
}

/// The row of a page column (`nn::TokenBatch::state_pages`) that addresses field `field` of state
/// layer `layer`, where `fields` yields the count of fields of each state layer in
/// [`state_layers`]' order: a page column holds one row a layer field, every field of every
/// state layer in turn. `None` for a layer or field the layers do not hold.
pub fn page_row(
    fields: impl IntoIterator<Item = usize>,
    layer: usize,
    field: usize,
) -> Option<usize> {
    let mut before = 0;
    for (at, count) in fields.into_iter().enumerate() {
        if at == layer {
            return (field < count).then_some(before + field);
        }
        before += count;
    }
    None
}

/// Whether `contexts` declares any content-keyed context.
pub fn has_content(contexts: &[ContextLayout]) -> bool {
    contexts.iter().any(ContextLayout::is_content)
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::*;

    /// A field's state is its elements' bytes; an element narrower than a byte has no byte count.
    #[test]
    fn a_state_field_states_its_bytes_or_refuses_a_sub_byte_element() {
        let field = |dtype| StateField {
            name: "conv".to_owned(),
            dtype,
            dims: vec![3, 32],
        };

        assert_eq!(field(DType::BF16).bytes().unwrap(), 3 * 32 * 2);
        assert!(field(DType::F4).bytes().is_err());
    }

    #[test]
    fn context_layout_supports_windows_and_multiple_contexts() {
        let layouts = vec![
            ContextLayout::appended_planes(
                "kv_full",
                (0, 512),
                AttentionPlanes {
                    layers: 2,
                    kv_heads: 4,
                    head_dim: 64,
                    index_keys: None,
                },
                Vec::new(),
            ),
            ContextLayout::appended_planes(
                "kv_window",
                (128, 512),
                AttentionPlanes {
                    layers: 2,
                    kv_heads: 4,
                    head_dim: 64,
                    index_keys: None,
                },
                Vec::new(),
            ),
            ContextLayout::overwritten(
                "video_state",
                1024,
                vec![vec![StateField {
                    name: "latent".to_owned(),
                    dtype: DType::F32,
                    dims: vec![16, 16],
                }]],
            ),
            ContextLayout::content(
                "vision",
                256,
                vec![StateField {
                    name: "features".to_owned(),
                    dtype: DType::BF16,
                    dims: vec![128],
                }],
            ),
        ];
        assert_eq!(pages(&layouts), Some((2, 4, 64, None)));
        assert_eq!(layouts[1].decl.window, 128);
        assert_eq!(state_layers(&layouts).len(), 1);
        assert!(has_content(&layouts));
    }
}
