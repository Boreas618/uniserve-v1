//! Declaration-driven context layouts derived from `Model::state` (the architecture documentation C3,
//! the architecture documentation).
//!
//! A model declares each context solely by its [`ContextDecl`] (`kind`, `window`, `by_content`,
//! `bytes_per_position`). The base profiles the model's functions to derive the backing planes or
//! overwritten field tensors for each declared context without any fixed backing enum:
//! sliding-window contexts, multiple appended contexts, multiple overwritten contexts (including
//! video diffusion trajectories), and content-keyed contexts all use the same [`ContextLayout`]
//! representation.

use evoserve::context::Shard;
use evoserve_core::contexts::{ContextDecl, Kind};
use proto::config::ContextKind;
use tensor::DType;

use crate::error::{Error, Result};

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
    /// The fields each layer keeps, as the model declared them: a position's entries of an
    /// appended context's pages, or a request's state of an overwritten context. An entry a
    /// layer, whatever the number and the shapes of its fields: the arena lays every field out
    /// by its declaration alone (`crate::memory::pool::layout`).
    pub fields: Vec<Vec<StateField>>,
    /// The positions one entry of each field stands for, in the fields' order
    /// (`evoserve::context::Context::every`): one for a field kept at every position, and for
    /// every field of an overwritten context.
    pub strides: Vec<u32>,
    /// How each field is split over the tensor-parallel group, in the fields' order
    /// (`evoserve::context::Context::shard`); `None` for a field the model states no split of,
    /// which moves only between replicas of one layout.
    pub shards: Vec<Option<Shard>>,
    /// True when this appended context carries ephemeral step rows rather than pool blocks.
    pub ephemeral: bool,
    /// The positions past a step's last one a step writes of this appended context of
    /// attention planes (`evoserve::context::Context::ahead`); zero otherwise.
    pub ahead: u32,
    /// The input positions after a position its entry depends on, for an appended context of
    /// attention planes whose model declares it (`evoserve::context::Context::after`); zero
    /// otherwise.
    pub after: u32,
    /// Whether the fields hold the model's own encoding in their declared element types
    /// (`evoserve::context::Context::encoded`): the arena stores them in those types, not in the
    /// deployment's cache element type (`crate::memory::pool::layout`).
    pub encoded: bool,
    /// Whether this appended context is the model's draft cache
    /// (`evoserve::context::Context::draft`), which only its drafter writes.
    pub draft: bool,
}

impl ContextLayout {
    /// Appended context of `layers` layers kept in the arena's pages, each layer keeping
    /// `fields` at each position.
    pub fn appended_planes(
        name: impl Into<String>,
        (window, bytes_per_position): (usize, u64),
        layers: u32,
        fields: Vec<StateField>,
    ) -> Self {
        let name = name.into();
        let mut decl = ContextDecl::new(name.clone(), Kind::Append, window, false);
        decl.bytes_per_position = bytes_per_position;
        Self {
            name,
            decl,
            strides: vec![1; fields.len()],
            shards: vec![None; fields.len()],
            fields: vec![fields; layers as usize],
            ephemeral: false,
            ahead: 0,
            after: 0,
            encoded: false,
            draft: false,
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
            strides: vec![1; fields.first().map_or(0, Vec::len)],
            shards: vec![None; fields.first().map_or(0, Vec::len)],
            fields,
            ephemeral: false,
            ahead: 0,
            after: 0,
            encoded: false,
            draft: false,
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
            strides: vec![1; fields.len()],
            shards: vec![None; fields.len()],
            fields: vec![fields],
            ephemeral: false,
            ahead: 0,
            after: 0,
            encoded: false,
            draft: false,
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
            fields: Vec::new(),
            strides: Vec::new(),
            shards: Vec::new(),
            ephemeral: true,
            ahead: 0,
            after: 0,
            encoded: false,
            draft: false,
        }
    }

    /// This context, its fields kept once every `strides` positions, in their order.
    #[must_use]
    pub fn strides(mut self, strides: Vec<u32>) -> Self {
        self.strides = strides;
        self
    }

    /// This context, its fields split over the tensor-parallel group as `shards` states, in
    /// their order.
    #[must_use]
    pub fn shards(mut self, shards: Vec<Option<Shard>>) -> Self {
        self.shards = shards;
        self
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

    /// This appended context, its fields holding the model's own encoding in their declared
    /// element types when `encoded` (`evoserve::context::Context::encoded`).
    #[must_use]
    pub fn encoded(mut self, encoded: bool) -> Self {
        self.encoded = encoded;
        self
    }

    /// This appended context, the model's draft cache when `draft`
    /// (`evoserve::context::Context::draft`).
    #[must_use]
    pub fn draft(mut self, draft: bool) -> Self {
        self.draft = draft;
        self
    }

    /// What this context keeps, by which a deployment states its cache element type
    /// (`kv_cache_config.dtypes`): the draft cache whatever its window, a windowed context the
    /// last positions of its window, and any other the request's every position.
    pub fn kind(&self) -> ContextKind {
        if self.draft {
            ContextKind::Draft
        } else if self.decl.window > 0 {
            ContextKind::SlidingWindow
        } else {
            ContextKind::FullAttention
        }
    }

    /// Whether this context is keyed by content.
    pub fn is_content(&self) -> bool {
        self.decl.by_content
    }

    /// Whether this context is overwritten in place with COW snapshots.
    pub fn is_overwrite(&self) -> bool {
        self.decl.kind == Kind::Overwrite
    }

    /// Whether this is an appended context the arena keeps in pages: neither keyed by content
    /// nor the step rows the runner keeps.
    pub fn is_paged(&self) -> bool {
        self.decl.kind == Kind::Append && !self.decl.by_content && !self.ephemeral
    }

    /// The layers whose fields this context keeps.
    pub fn layers(&self) -> u32 {
        u32::try_from(self.fields.len()).unwrap_or(u32::MAX)
    }
}

/// The layers of the first appended context of `contexts` the arena keeps in pages; `None` for
/// a model that declares none.
pub fn pages(contexts: &[ContextLayout]) -> Option<u32> {
    contexts
        .iter()
        .find(|ctx| ctx.is_paged())
        .map(ContextLayout::layers)
}

/// Every appended context of `contexts` the arena keeps in pages, by name with its layers, in
/// declaration order.
pub fn all_pages(contexts: &[ContextLayout]) -> Vec<(&str, u32)> {
    contexts
        .iter()
        .filter(|ctx| ctx.is_paged())
        .map(|ctx| (ctx.name.as_str(), ctx.layers()))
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
            ContextLayout::appended_planes("kv_full", (0, 512), 2, Vec::new()),
            ContextLayout::appended_planes("kv_window", (128, 512), 2, Vec::new()),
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
        assert_eq!(pages(&layouts), Some(2));
        assert_eq!(all_pages(&layouts), [("kv_full", 2), ("kv_window", 2)]);
        assert_eq!(layouts[1].decl.window, 128);
        assert_eq!(state_layers(&layouts).len(), 1);
        assert!(has_content(&layouts));
    }
}
