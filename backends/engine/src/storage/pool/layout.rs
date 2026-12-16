//! The pages of the contexts a model declares, as the rank lays them out in its device arena.
//!
//! The buffer pool places every block of a request's contexts in the arena of its group: a byte
//! range at a multiple of the block's alignment, which its allocator chose (`hlse::allocator`).
//! A block is one range: the pages a kernel reads lie back to back inside it, each at an offset
//! the layout fixes, so the pool, its allocator and its tables place, move and copy a block of a
//! context as one page whatever the model's layer count, and a step's growth asks the allocator
//! one demand per block. Which pages a block of a context holds, how many bytes each takes, where
//! it lies in the block and at which alignment a kernel reads it are facts of the model's
//! declarations alone, derived here once; the block's bytes and alignment are stated to the
//! buffer pool with the session's classes (`storage::runtime::Class::pages`, one page each):
//!
//! | Context | Block | Page |
//! | --- | --- | --- |
//! | Appended ([`Appended`]) | `positions` positions of the request: its layers' pages in layer order ([`Appended::layer_offset`]) | One per layer: the layer's entries of every field of the block, each field's part from a multiple of [`PART_ALIGN`] bytes ([`Part`]) |
//! | Overwritten ([`Overwritten`]) | The request's state: its pages in decreasing alignment, each alignment's in layer and field order ([`Overwritten::page_offset`]) | One per layer and field: one request's state of the field ([`StatePage`]) |
//!
//! Every page lies at a multiple of its own alignment in the arena: the block lies at a multiple
//! of the largest of its pages' alignments, an appended block's pages are of one size, and an
//! overwritten block's pages lie in decreasing alignment, every alignment a power of two that
//! divides the bytes of every page before it, so no page needs padding before it.
//!
//! A page's alignment is the largest power of two dividing its bytes, at most [`MAX_ALIGN`]
//! ([`align_of`]): a table entry is a page's offset divided by it, so the attention kernels read
//! an appended context's field of every page through one view of the arena whose blocks lie at
//! that stride (`hlse::context::Pages::blocks`), and a recurrent kernel reads a state at its
//! byte offset (`hlse::context::Field::pages`).
//!
//! The classes are the contexts the arena holds, in declaration order: every appended context
//! the model's attention pages and every overwritten context. A context keyed by content and a
//! context of step rows hold no page of the arena.
//!
//! A field an appended context keeps at every position is stored in the deployment's cache
//! element type for the context's kind ([`Stored`]: `kv_cache_config.dtypes`, else
//! `kv_cache_config.dtype`), and in E4M3 with one F32 scale per page of the field
//! ([`Part::scaled`]); a field kept once every several positions (an indexer's keys), and
//! every field of a context that holds the model's own encoding
//! (`hlse::context::Context::encoded`, whose kernels address it by its declared widths),
//! keep the type the model declared. Every field of an overwritten context keeps its declared
//! type.
//!
//! Every field is described in the copy manifest's vocabulary ([`CacheLayout::paged`],
//! `storage::manifest::pages`): a part of a block holds entries of the field. For a field the
//! model states the tensor-parallel split of (`hlse::context::Context::shard`, a slice of the
//! whole axis for a field every rank holds whole), each slice of the split dimension is the rank's
//! part of a logical tensor of its own, `{context}/{layer}/{field}/{slice}` of the field's extents
//! with the split dimension of the slice's, laid beside the other slices in an entry. A field the
//! model states no split of is the rank's own (`pages::Part::local`): its whole entry, which a
//! handoff names by the rank, so it moves only between groups of one tensor-parallel degree. An E4M3 part's
//! canonical form is the field in the type the model declared, and its scales lie in the arena's
//! scale plane of the part (`storage::protocol::ScalePlane`). A running request's pages and states
//! move between replicas of any two layouts (another tensor-parallel degree, block size or cache
//! element type) through a copy manifest built from it.
//!
//! A host copy of a block (a unit of its class's host region, [`Class::host_bytes`]) holds the
//! block whole: the block's bytes as the arena holds them, then the F32 scale of every part stored
//! in E4M3 (one per layer's page and field), in the order the copy manifest describes the parts
//! (layer by layer, each layer's fields in order, [`Appended::host_scale`]), up to the next
//! multiple of [`PART_ALIGN`]. A block loaded back from its host copy holds the pages and scales
//! it was stored with, bit for bit, and a handoff reads a host copy's scales where this layout
//! places them.

use std::collections::BTreeMap;

use hlse::context::{AxisRange, ShardConfig};
use hlse_core::contexts::ContextDecl;
use proto::config::ContextKind;
use storage::manifest::Segment;
use storage::manifest::pages::{self, EntryField};
use storage::manifest::region::IndexRange;
use storage::protocol::{ArenaClass, ArenaPage};
use tensor::DType;

use crate::error::{Error, Result};
use crate::storage::context::{ContextLayout, StateField};

/// The byte alignment of every field's part in a page, and of every page: a multiple of every
/// element size and of the widest vector access a kernel makes (`hlse::context::PAGE_ALIGN`).
pub const PART_ALIGN: u64 = 256;

/// The largest alignment a page is read at: the device's allocation granularity, beyond which a
/// larger power of two buys a kernel nothing.
pub const MAX_ALIGN: u64 = 2 << 20;

/// The alignment of a page of `bytes`: the largest power of two dividing them, at most
/// [`MAX_ALIGN`]. Zero for a page of no bytes.
pub fn align_of(bytes: u64) -> u64 {
    bytes.isolate_lowest_one().min(MAX_ALIGN)
}

/// The element types the arena stores the fields an appended context keeps at every position in:
/// one for each context kind the deployment states one for (`kv_cache_config.dtypes`), and one
/// for every other context (`kv_cache_config.dtype`, else the model's compute type).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stored {
    /// The type of a context whose kind `kinds` does not name.
    pub default: DType,
    /// The type of each context of a kind the deployment states one for.
    pub kinds: BTreeMap<ContextKind, DType>,
}

impl Stored {
    /// The type the arena stores `context`'s fields kept at every position in, by its kind.
    pub fn of(&self, context: &ContextLayout) -> DType {
        self.kinds
            .get(&context.kind())
            .copied()
            .unwrap_or(self.default)
    }
}

impl From<DType> for Stored {
    /// Every context in `dtype`.
    fn from(dtype: DType) -> Self {
        Self {
            default: dtype,
            kinds: BTreeMap::new(),
        }
    }
}

/// An unstated cache dtype is the model's own activation dtype, which is what its layers compute
/// in until the deployment asks for a narrower cache. A model whose activations have no cache
/// element type cannot have its pool laid out, and says so rather than taking the nearest.
pub(crate) fn cache_dtype(
    activations: DType,
    stated: Option<proto::request::PrefixCacheDtype>,
) -> anyhow::Result<proto::request::PrefixCacheDtype> {
    if let Some(dtype) = stated {
        return Ok(dtype);
    }
    match activations {
        DType::BF16 => Ok(proto::request::PrefixCacheDtype::BFloat16),
        DType::F16 => Ok(proto::request::PrefixCacheDtype::Float16),
        DType::F32 => Ok(proto::request::PrefixCacheDtype::Float32),
        DType::F8E4M3 => Ok(proto::request::PrefixCacheDtype::Float8E4m3Fn),
        other => {
            anyhow::bail!(
                "this build lays out no KV cache in a model whose activations are {other:?}"
            )
        }
    }
}

/// The element types the arena stores the fields of `contexts` kept at every position in, per
/// context kind ([`Stored`]): the type the deployment states for the kind
/// (`kv_cache_config.dtypes`), else its cache element type (`kv_cache_config.dtype`), else the
/// model's `activations`' ([`cache_dtype`]).
///
/// A context that holds the model's own encoding (`hlse::context::Context::encoded`, such as
/// DeepSeek-V4.1's compact MXFP8/NVFP4 planes in BF16 containers) keeps its declared types,
/// which its kernels address its pages by, whatever the deployment states. A deployment that
/// states another type for its kind states a representation those fields cannot take, so it is
/// refused here, before the arena is laid out, naming the option, rather than served in a cache
/// that ignores it.
///
/// # Errors
///
/// As [`cache_dtype`]; and a type stated for an encoded context's kind other than the declared
/// type of a field it keeps at every position.
pub(crate) fn stored_types(
    contexts: &[ContextLayout],
    activations: DType,
    kv: &proto::config::KvCacheConfig,
) -> anyhow::Result<Stored> {
    let wire = |dtype: proto::request::PrefixCacheDtype| ops::abi::from_wire(dtype.dtype());
    let stored = Stored {
        default: wire(cache_dtype(activations, kv.dtype)?),
        kinds: kv
            .dtypes
            .iter()
            .map(|(kind, dtype)| (*kind, wire(*dtype)))
            .collect(),
    };

    for context in contexts.iter().filter(|context| context.encoded) {
        let kind = context.kind();
        let Some(stated) = kv.dtype_of(kind) else {
            continue;
        };
        let option = match kv.dtypes.contains_key(&kind) {
            true => format!("kv_cache_config.dtypes.{}", kind.name()),
            false => "kv_cache_config.dtype".to_owned(),
        };
        let required = wire(stated);

        // The fields of the context's first layer: every layer keeps the same ones.
        let fields = context.fields.first().into_iter().flatten();
        let mut every_position = fields
            .zip(&context.strides)
            .filter(|&(_, &every)| every <= 1)
            .map(|(field, _)| field);
        if let Some(field) = every_position.find(|field| field.dtype != required) {
            anyhow::bail!(
                "{option} `{stated}` cannot store the model's context `{}`: its field `{}` holds \
                 the model's own encoding in {} elements, which its kernels address it by; state \
                 no {option} for this model, or that type",
                context.name,
                field.name,
                ops::abi::name(field.dtype)
            );
        }
    }

    Ok(stored)
}

/// One field's part of a page of an appended context: one layer's entries of the field for the
/// block's positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// The field's name as the model declared it, by which a kernel asks for it
    /// (`hlse::context::pages`).
    pub name: String,
    /// The element type the arena stores the field in.
    pub dtype: DType,
    /// The element type the model declared the field in: what it computes the values in, the
    /// canonical form of a field stored in E4M3.
    pub declared: DType,
    /// The extents of one entry of the field.
    pub dims: Vec<usize>,
    /// The positions one entry stands for (`hlse::context::Context::every`).
    pub every: u32,
    /// Where the part begins in the page, a multiple of [`PART_ALIGN`].
    pub offset: u64,
    /// The bytes of the block's entries of the field.
    pub bytes: u64,
    /// How the field is split over the tensor-parallel group, as the model declared it.
    pub shard: Option<ShardConfig>,
}

impl Part {
    /// The entries of the field one page holds.
    pub fn entries(&self, positions: u32) -> usize {
        (positions / self.every.max(1)) as usize
    }

    /// Whether the field is stored in E4M3, divided by one F32 scale per page.
    pub fn scaled(&self) -> bool {
        self.dtype == DType::F8E4M3
    }

    /// The part of one layer's page of `positions` positions in the copy manifest's vocabulary,
    /// from its offset in the page, its logical tensors named under `tensor` ([`describe`]);
    /// `None` for a field whose element type has no whole-byte width, or one stored in E4M3 split
    /// into several slices.
    pub fn described(&self, positions: u32, tensor: &str) -> Option<pages::Part> {
        let entries = self.entries(positions) as u64;
        let stored = (self.dtype, self.declared, self.scaled());
        describe(&self.dims, stored, entries, self.shard.as_ref(), tensor).map(|part| pages::Part {
            offset: self.offset,
            ..part
        })
    }
}

/// An appended context's pages: one page per layer and block of `positions` positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Appended {
    /// The context's name.
    pub name: String,
    /// The layers the rank keeps of the context.
    pub layers: u32,
    /// The bytes of one page, every part's included.
    pub bytes: u64,
    /// The alignment every page lies at ([`align_of`]).
    pub align: u64,
    /// The fields' parts of a page, in declaration order.
    pub parts: Vec<Part>,
}

impl Appended {
    /// The part of field `name`.
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|part| part.name == name)
    }

    /// The bytes of one block: every layer's page, back to back.
    pub fn block_bytes(&self) -> u64 {
        self.bytes * u64::from(self.layers)
    }

    /// Where layer `layer`'s page lies in a block, in bytes from the block's first: the pages lie
    /// back to back in layer order.
    pub fn layer_offset(&self, layer: u32) -> u64 {
        self.bytes * u64::from(layer)
    }

    /// The fields a page keeps in E4M3, each by its index among [`Self::parts`]: every layer's
    /// page of the block has one F32 scale of each, in the arena's scale plane of the field.
    pub fn scaled(&self) -> impl Iterator<Item = usize> + '_ {
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.scaled())
            .map(|(index, _)| index)
    }

    /// Where the scale of layer `layer`'s page of the `field`-th field stored in E4M3 (its rank
    /// among [`Self::scaled`]) lies in a host copy of a block, in bytes from the copy's first: the
    /// scales follow the block's bytes, one F32 each, layer by layer and each layer's scaled
    /// fields in order, the order [`CacheLayout::paged`] describes the parts in. A field's scales
    /// of consecutive layers lie `4 · fields` bytes apart, `fields` being how many fields are
    /// stored in E4M3.
    pub fn host_scale(&self, layer: u32, field: usize) -> u64 {
        let fields = self.scaled().count() as u64;
        self.block_bytes() + 4 * (u64::from(layer) * fields + field as u64)
    }

    /// The scales of the block at byte `block` of the arena (a multiple of [`Self::align`]) that
    /// its host copy holds: per field stored in E4M3, one F32 row per layer, read from or written
    /// to the field's scale plane at the index of each layer's page and the block's host copy at
    /// [`Self::host_scale`]. A copy of these rows and of the block's bytes moves the block whole
    /// between the arena and its host copy.
    pub fn scale_rows(&self, block: u64) -> impl Iterator<Item = ScaleRows> + '_ {
        let align = self.align.max(1);
        let fields = self.scaled().count() as u64;
        self.scaled()
            .enumerate()
            .map(move |(rank, part)| ScaleRows {
                part,
                // Layer `l`'s page lies at `block + l · bytes`, page index `(block + l · bytes) /
                // align`: the bytes of a page are a multiple of its alignment.
                plane: (block / align, self.bytes / align),
                host: (self.host_scale(0, rank), 4 * fields),
                rows: u64::from(self.layers),
            })
    }
}

/// The scales of one field stored in E4M3 of one block, as its host copy holds them
/// ([`Appended::scale_rows`]): `rows` F32s, one per layer's page, in the field's scale plane from
/// page index `plane.0` every `plane.1` indices, and in the host copy from byte `host.0` every
/// `host.1` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleRows {
    /// The field, by its index among the page's parts.
    pub part: usize,
    /// The page index of the first layer's page in the plane, and the indices between layers'.
    pub plane: (u64, u64),
    /// The byte of the first layer's scale in the host copy, and the bytes between layers'.
    pub host: (u64, u64),
    /// The layers.
    pub rows: u64,
}

/// One page of an overwritten context: one request's state of one field of one layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatePage {
    /// The field's declaration: its name, element type and the extents of one state.
    pub field: StateField,
    /// The bytes the page takes: the state's, rounded up to [`PART_ALIGN`].
    pub bytes: u64,
    /// The alignment it lies at ([`align_of`]).
    pub align: u64,
    /// How the field is split over the tensor-parallel group, as the model declared it.
    pub shard: Option<ShardConfig>,
}

impl StatePage {
    /// The page in the copy manifest's vocabulary, one state from its first byte, its logical
    /// tensors named under `tensor` ([`describe`]); `None` for a field whose element type has no
    /// whole-byte width.
    pub fn described(&self, tensor: &str) -> Option<pages::Part> {
        let dtype = self.field.dtype;
        describe(
            &self.field.dims,
            (dtype, dtype, false),
            1,
            self.shard.as_ref(),
            tensor,
        )
    }
}

/// An overwritten context's pages: one page per layer and field, which one block of the context
/// (the request's state) holds every one of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overwritten {
    /// The context's name.
    pub name: String,
    /// Each layer's pages, in the layers' and the fields' declaration order.
    pub layers: Vec<Vec<StatePage>>,
    /// The index of the context's first page among the layer fields of every overwritten context
    /// ([`CacheLayout::fields`]): the row of the state tables and of the step's page columns its first
    /// layer's first field takes.
    pub first: usize,
    /// Where each page lies in a block, in bytes from the block's first, in the order of
    /// [`Self::pages`] ([`state_offsets`]).
    pub offsets: Vec<u64>,
    /// The bytes of one block: every page's.
    pub bytes: u64,
    /// The alignment a block lies at: the largest of its pages'.
    pub align: u64,
}

impl Overwritten {
    /// The context `name`'s pages `layers`, its first page `first` among the layer fields of every
    /// overwritten context, laid out in one block ([`state_offsets`]).
    pub fn new(name: String, layers: Vec<Vec<StatePage>>, first: usize) -> Self {
        let pages: Vec<&StatePage> = layers.iter().flatten().collect();
        let (offsets, bytes, align) = state_offsets(&pages);
        Self {
            name,
            layers,
            first,
            offsets,
            bytes,
            align,
        }
    }

    /// The pages of one block, layer by layer.
    pub fn pages(&self) -> impl Iterator<Item = &StatePage> {
        self.layers.iter().flatten()
    }

    /// Each distinct field of the context with the element type and extents of one request's
    /// state of it and the layers that keep it, in declaration order: `"conv bf16 [3, 2048] x 30,
    /// recurrent f32 [8, 128, 128] x 30"`. The precision a deployment keeps its recurrent states
    /// in, as the rank states it at its start.
    pub fn fields(&self) -> String {
        let mut fields: Vec<(&StateField, usize)> = Vec::new();
        for page in self.pages() {
            match fields.iter_mut().find(|(field, _)| **field == page.field) {
                Some((_, layers)) => *layers += 1,
                None => fields.push((&page.field, 1)),
            }
        }

        fields
            .iter()
            .map(|(field, layers)| {
                format!(
                    "{} {} {:?} x {layers}",
                    field.name,
                    field.dtype.as_str(),
                    field.dims
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Where field `field` of layer `layer` lies in a block, in bytes from the block's first;
    /// `None` for a page the context does not hold.
    pub fn page_offset(&self, layer: usize, field: usize) -> Option<u64> {
        let fields = self.layers.get(layer)?;
        if field >= fields.len() {
            return None;
        }
        let before: usize = self.layers[..layer].iter().map(Vec::len).sum();
        self.offsets.get(before + field).copied()
    }
}

/// Where each of `pages` (one block's, layer by layer) lies in the block, the block's bytes and
/// its alignment: the pages in decreasing alignment, those of one alignment in their order, back
/// to back. Every alignment is a power of two dividing its page's bytes, so the bytes before a
/// page are a multiple of every alignment at or below its own and no page is padded; the block's
/// alignment is the largest page's, so every page lies at a multiple of its own in the arena.
fn state_offsets(pages: &[&StatePage]) -> (Vec<u64>, u64, u64) {
    let mut order: Vec<usize> = (0..pages.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(pages[index].align));

    let mut offsets = vec![0; pages.len()];
    let mut bytes = 0;
    for index in order {
        offsets[index] = bytes;
        bytes += pages[index].bytes;
    }
    let align = pages.iter().map(|page| page.align).max().unwrap_or(0);
    (offsets, bytes, align)
}

/// One class of the arena: what one context's block holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Class {
    Appended(Appended),
    Overwritten(Overwritten),
}

impl Class {
    /// The context's name.
    pub fn name(&self) -> &str {
        match self {
            Self::Appended(appended) => &appended.name,
            Self::Overwritten(overwritten) => &overwritten.name,
        }
    }

    /// The pages of one block as the buffer pool places them, `(bytes, alignment)` each
    /// (`storage::runtime::Class::pages`): the block, one range that holds every page a kernel
    /// reads ([`Self::offsets`]).
    pub fn pages(&self) -> Vec<(u64, u64)> {
        match self {
            Self::Appended(appended) => vec![(appended.block_bytes(), appended.align)],
            Self::Overwritten(overwritten) => vec![(overwritten.bytes, overwritten.align)],
        }
    }

    /// The bytes a host copy of one block takes on one rank, one unit of the class's host region:
    /// the block's bytes, then the F32 scale of each layer's page of each field an appended class
    /// stores in E4M3 ([`Appended::host_scale`]), which the arena keeps in its scale planes beside
    /// the pages, up to the next multiple of [`PART_ALIGN`] so every unit of the region begins
    /// where a page of the arena may. A class that stores no field in E4M3 takes its block's
    /// bytes exactly.
    pub fn host_bytes(&self) -> u64 {
        match self {
            Self::Appended(appended) => {
                let scales = 4 * u64::from(appended.layers) * appended.scaled().count() as u64;
                appended.block_bytes() + scales.next_multiple_of(PART_ALIGN)
            }
            Self::Overwritten(overwritten) => overwritten.bytes,
        }
    }

    /// Where each page a kernel reads lies in a block, in bytes from the block's first: an
    /// appended context's layer by layer, an overwritten context's layer by layer and each layer's
    /// fields in order, the order of the device tables' entries.
    pub fn offsets(&self) -> Vec<u64> {
        match self {
            Self::Appended(appended) => (0..appended.layers)
                .map(|layer| appended.layer_offset(layer))
                .collect(),
            Self::Overwritten(overwritten) => overwritten.offsets.clone(),
        }
    }
}

/// How a rank lays the contexts of its model out in its device arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    /// The positions one block of an appended context holds, and between two checkpoints of an
    /// overwritten one: the deployment's block size.
    pub positions: u32,
    /// The classes, in the order of the contexts that declare them: class `c` of the session is
    /// `classes[c]`.
    pub classes: Vec<Class>,
    /// The context each class lays out, by its index among the model's contexts.
    pub contexts: Vec<usize>,
    /// Each class's context declaration, as its model declares it.
    pub decls: Vec<ContextDecl>,
    /// Each layer field of the overwritten contexts, in their order: the state table's fields
    /// axis.
    pub fields: Vec<StatePage>,
}

impl CacheLayout {
    /// The layout of `contexts`, a model's declarations, in blocks of `positions` positions, an
    /// appended context's fields kept at every position stored in the type `stored` states for
    /// its kind ([`Stored::of`]).
    ///
    /// # Errors
    ///
    /// A block of no positions; an appended context of no layer, of no field, of a field kept
    /// every number of positions that does not divide a block, or of a field whose element type
    /// has no whole-byte width; an overwritten context of a field of no bytes; or no class.
    pub fn new(
        contexts: &[ContextLayout],
        positions: u32,
        stored: impl Into<Stored>,
    ) -> Result<Self> {
        let stored = stored.into();
        if positions == 0 {
            return Err(Error::Invalid("a block of no positions".into()));
        }

        let mut classes = Vec::new();
        let mut indices = Vec::new();
        let mut decls = Vec::new();
        let mut fields = Vec::new();
        for (index, context) in contexts.iter().enumerate() {
            if context.is_content() || context.ephemeral {
                continue;
            }
            let class = if context.is_overwrite() {
                let layers = context
                    .fields
                    .iter()
                    .map(|layer| {
                        layer
                            .iter()
                            .enumerate()
                            .map(|(index, field)| {
                                state_page(
                                    field,
                                    context.shards.get(index).and_then(Option::as_ref),
                                )
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                let overwritten = Overwritten::new(context.name.clone(), layers, fields.len());
                fields.extend(overwritten.pages().cloned());
                Class::Overwritten(overwritten)
            } else if context.is_paged() {
                Class::Appended(appended(context, positions, stored.of(context))?)
            } else {
                continue;
            };
            classes.push(class);
            indices.push(index);
            decls.push(context.decl.clone());
        }
        if classes.is_empty() {
            return Err(Error::Invalid(
                "the model declares no context the arena holds".into(),
            ));
        }

        Ok(Self {
            positions,
            classes,
            contexts: indices,
            decls,
            fields,
        })
    }

    /// Each class's context declaration and the positions of one of its blocks, in class order
    /// (`crate::batch::Capacity::cache_groups`).
    pub fn cache_groups(&self) -> Vec<(ContextDecl, u32)> {
        self.decls
            .iter()
            .map(|decl| (decl.clone(), self.positions))
            .collect()
    }

    /// The class of the context `index` names among the model's, if the arena holds it.
    pub fn class_of(&self, index: usize) -> Option<u8> {
        self.contexts
            .iter()
            .position(|&context| context == index)
            .and_then(|class| u8::try_from(class).ok())
    }

    /// The appended classes, each with its class number.
    pub fn appended(&self) -> impl Iterator<Item = (u8, &Appended)> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(class, layout)| match layout {
                Class::Appended(appended) => Some((class as u8, appended)),
                Class::Overwritten(_) => None,
            })
    }

    /// Whether a page an appended class is placed on must be cleared before a batch reads it.
    ///
    /// The attention kernels read a block's page whole, past a row's last written position, and
    /// mask those positions with zero weights; a non-finite value there still poisons the sum
    /// (`0 · NaN`). A page that held the class's own entries before holds finite values of its
    /// element type, but one whose bytes last held a recurrent state (an F32 matrix read as BF16
    /// halves) or a field of another element type can hold NaN or infinity. So a placed page is
    /// cleared when the arena also keeps an overwritten context or appended fields of more than
    /// one element type, the condition under which vLLM zeroes its newly allocated attention
    /// blocks (`KVCacheConfig::needs_kv_cache_zeroing`: Mamba layers or mixed-precision KV).
    pub fn clears_placed_pages(&self) -> bool {
        let mut dtypes = self
            .appended()
            .flat_map(|(_, appended)| appended.parts.iter().map(|part| part.dtype));
        let first = dtypes.next();

        self.overwritten().next().is_some() || dtypes.any(|dtype| Some(dtype) != first)
    }

    /// The overwritten classes, each with its class number.
    pub fn overwritten(&self) -> impl Iterator<Item = (u8, &Overwritten)> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(class, layout)| match layout {
                Class::Overwritten(overwritten) => Some((class as u8, overwritten)),
                Class::Appended(_) => None,
            })
    }

    /// Per class, its block in the copy manifest's vocabulary (`storage::protocol::UnitLayout::paged`): one page, the block, whose
    /// parts are each layer's fields at their place in it (an appended class's layer by layer,
    /// each layer's fields in order; an overwritten class's pages in the order [`Class::offsets`]
    /// states them), with no scale plane stated yet (the arena states where its scales lie). A
    /// part's logical tensors are named by the context, the layer, the field and the slice, alike
    /// under every layout of the model, a field the model states no split of being the rank's own
    /// ([`describe`]). A class of a field no part describes (an element type of no whole-byte
    /// width, an E4M3 field of several slices) is left out: no handoff moves its blocks.
    pub fn paged(&self) -> Vec<ArenaClass> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(class, layout)| {
                let (positions, page) = match layout {
                    Class::Appended(appended) => {
                        let mut parts = Vec::new();
                        for layer in 0..appended.layers {
                            for part in &appended.parts {
                                let tensor = format!("{}/{layer}/{}", appended.name, part.name);
                                let Some(mut described) = part.described(self.positions, &tensor)
                                else {
                                    tracing::warn!(
                                        class,
                                        context = %appended.name,
                                        field = %part.name,
                                        dtype = ?part.dtype,
                                        "skipping appended class from handoff UnitLayout: field \
                                         cannot be described in copy manifest"
                                    );
                                    return None;
                                };
                                described.offset += appended.layer_offset(layer);
                                parts.push(described);
                            }
                        }
                        let page = ArenaPage {
                            bytes: appended.block_bytes(),
                            parts,
                        };
                        (u64::from(self.positions), page)
                    }
                    Class::Overwritten(overwritten) => {
                        // `offsets` follows `pages()`: layer by layer, each layer's fields in order.
                        let mut offsets = overwritten.offsets.iter();
                        let mut parts = Vec::new();
                        for (layer, fields) in overwritten.layers.iter().enumerate() {
                            for page in fields {
                                let tensor =
                                    format!("{}/{layer}/{}", overwritten.name, page.field.name);
                                let Some(mut described) = page.described(&tensor) else {
                                    tracing::warn!(
                                        class,
                                        context = %overwritten.name,
                                        field = %page.field.name,
                                        dtype = ?page.field.dtype,
                                        "skipping overwritten class from handoff UnitLayout: \
                                         field cannot be described in copy manifest"
                                    );
                                    return None;
                                };
                                described.offset += offsets.next()?;
                                parts.push(described);
                            }
                        }
                        let page = ArenaPage {
                            bytes: overwritten.bytes,
                            parts,
                        };
                        (0, page)
                    }
                };
                Some(ArenaClass {
                    class: u8::try_from(class).ok()?,
                    positions,
                    pages: vec![page],
                    scales: Vec::new(),
                })
            })
            .collect()
    }

    /// The bytes one request's state takes over every overwritten context: one block of each.
    pub fn state_bytes(&self) -> u64 {
        self.overwritten()
            .map(|(_, overwritten)| overwritten.bytes)
            .sum()
    }

    /// The bytes one block of every appended context takes: what `positions` positions of a
    /// request cost the arena.
    pub fn block_bytes(&self) -> u64 {
        self.appended()
            .map(|(_, appended)| appended.bytes * u64::from(appended.layers))
            .sum()
    }

    /// The bytes the fewest requests an arena serves with take: one block of every appended
    /// context and one request's state.
    pub fn fewest_bytes(&self) -> u64 {
        self.block_bytes() + self.state_bytes()
    }

    /// The device bytes the per-page state takes for `bytes` of arena: per appended context, a
    /// written flag per page index at its alignment and an F32 scale per page index of each field
    /// stored in E4M3 (`crate::storage::pool`), rounded up.
    pub fn per_page_bytes(&self, bytes: u64) -> u64 {
        self.appended()
            .map(|(_, appended)| {
                let scaled = appended.parts.iter().filter(|part| part.scaled()).count() as u64;
                bytes.div_ceil(appended.align.max(1)) * (1 + 4 * scaled)
            })
            .sum()
    }

    /// The largest page alignment among appended classes that store at least one E4M3 scaled
    /// field, or `0` when no appended class uses E4M3 scales.
    ///
    /// In `WriteProtection::Always` dual-arena mode, `Arena` aligns `mut_va_start` to
    /// `(granularity / 4) * max_scaled_align` so every E4M3 scale plane (4 bytes/page) places its
    /// shared `ImmutableArena` / epoch-private `MutableArena` split on an exact CUDA VMM
    /// `granularity` boundary with zero physical bytes in the virtual guard hole.
    pub(crate) fn max_scaled_align(&self) -> u64 {
        self.appended()
            .filter(|(_, appended)| appended.scaled().next().is_some())
            .map(|(_, appended)| appended.align)
            .max()
            .unwrap_or(0)
    }

    /// Upper-bound fixed per-page VMM rounding bytes in `WriteProtection::Always` dual-arena mode
    /// beyond the linear `2 * per_page_bytes(region)` counted per arena unit:
    /// - Unscaled layouts keep a single contiguous `written` buffer spanning `[Immutable | Guard |
    ///   Mutable]`, adding `per_page_bytes(granularity)` for the 1-granularity guard page.
    /// - Scaled E4M3 layouts split each scale plane (and any wide `written` plane) into separate
    ///   VMM-aligned `Immutable` and `Mutable` segments around a zero-physical-byte `Guard` hole,
    ///   adding at most `2 * granularity` rounding per per-page plane (`written` + each scaled
    ///   field).
    pub(crate) fn dual_per_page_fixed_bytes(&self, granularity: u64) -> u64 {
        if self.max_scaled_align() == 0 {
            return self.per_page_bytes(granularity);
        }
        self.appended()
            .map(|(_, appended)| {
                let planes = 1 + appended.parts.iter().filter(|part| part.scaled()).count() as u64;
                planes.saturating_mul(2).saturating_mul(granularity)
            })
            .sum()
    }

    /// A digest of the layout: what lays every page of every class out, by which two epochs that
    /// lay their pages out alike name one arena.
    pub fn digest(&self, digest: &mut ::storage::key::Digest) {
        digest.number(u64::from(self.positions));
        for class in &self.classes {
            // The block the pool places and where each page lies in it.
            for (bytes, align) in class.pages() {
                digest.numbers(&[bytes, align]);
            }
            digest.numbers(&class.offsets());
            match class {
                Class::Appended(appended) => {
                    digest.text(&appended.name);
                    digest.numbers(&[u64::from(appended.layers), appended.bytes, appended.align]);
                    for part in &appended.parts {
                        digest.text(&part.name);
                        digest.text(ops::abi::name(part.dtype));
                        digest.numbers(&[
                            u64::from(part.every),
                            part.offset,
                            part.bytes,
                            part.dims.len() as u64,
                        ]);
                        digest.numbers(&part.dims.iter().map(|&d| d as u64).collect::<Vec<_>>());
                    }
                }
                Class::Overwritten(overwritten) => {
                    digest.text(&overwritten.name);
                    for page in overwritten.pages() {
                        digest.text(&page.field.name);
                        digest.text(ops::abi::name(page.field.dtype));
                        digest.numbers(&[page.bytes, page.align]);
                        digest.numbers(
                            &page
                                .field
                                .dims
                                .iter()
                                .map(|&d| d as u64)
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }
        }
    }
}

impl CacheLayout {
    /// Adds the logical content of class `class`'s blocks to `digest`: the positions of a block,
    /// the context's retention, and each page's fields with their entries' extents, without the
    /// element types they are stored in. Two representations of one prompt's pages computed by
    /// one model hold the same content.
    fn content(&self, digest: &mut ::storage::key::Digest, class: usize) {
        digest.number(u64::from(self.positions));
        let decl = &self.decls[class];
        digest.number(u64::try_from(decl.window_positions().unwrap_or(0)).unwrap_or(u64::MAX));
        digest.number(u64::try_from(decl.after).unwrap_or(u64::MAX));
        match &self.classes[class] {
            Class::Appended(appended) => {
                digest.text("appended");
                digest.number(u64::from(appended.layers));
                for part in &appended.parts {
                    digest.text(&part.name);
                    digest.number(u64::from(part.every));
                    digest.numbers(&part.dims.iter().map(|&d| d as u64).collect::<Vec<_>>());
                }
            }
            Class::Overwritten(overwritten) => {
                digest.text("overwritten");
                for page in overwritten.pages() {
                    digest.text(&page.field.name);
                    digest.text(ops::abi::name(page.field.dtype));
                    digest.numbers(
                        &page
                            .field
                            .dims
                            .iter()
                            .map(|&d| d as u64)
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    }

    /// The digests the buffer pool's class `class` states for blocks split over `ranks` tensor
    /// ranks (`storage::runtime::Class::{tensors, encoding}`): the logical content of its pages,
    /// and their byte layout on every rank with the number of ranks.
    pub fn class_digests(&self, class: usize, ranks: u32) -> ([u8; 32], [u8; 32]) {
        let mut content = ::storage::key::Digest::new(b"hlse-page-content-layout");
        self.content(&mut content, class);

        let mut encoding = ::storage::key::Digest::new(b"hlse-page-class-encoding");
        self.content(&mut encoding, class);
        if let Class::Appended(appended) = &self.classes[class] {
            for part in &appended.parts {
                digest_part(&mut encoding, part);
            }
            encoding.numbers(&[appended.bytes, appended.align]);
        }
        // Where each page lies in a block: a block's bytes are its pages' at those places.
        encoding.numbers(&self.classes[class].offsets());
        encoding.number(u64::from(ranks));
        (content.finish(), encoding.finish())
    }

    /// The page identity of each class for a model whose weights are `fingerprint`: the digest
    /// of the weights' identity and the class's logical content. The scheduler seeds the class's
    /// block keys from it (`storage::key::page_seed`), so a page computed by other weights or of
    /// another shape is another page.
    pub fn identities(&self, fingerprint: &str) -> Vec<::storage::Key> {
        (0..self.classes.len())
            .map(|class| {
                let mut identity = ::storage::key::Digest::new(b"hlse-page-identity");
                identity.text(fingerprint);
                let (content, _) = self.class_digests(class, 1);
                identity.bytes(&content);
                identity.key()
            })
            .collect()
    }
}

/// Adds how `part` is stored to `digest`: its element type, its place and its bytes.
fn digest_part(digest: &mut ::storage::key::Digest, part: &Part) {
    digest.text(ops::abi::name(part.dtype));
    digest.numbers(&[part.offset, part.bytes]);
}

/// The DLPack name of `dtype`, as the copy manifest names element types.
fn dlpack(dtype: DType) -> &'static str {
    match dtype {
        DType::BF16 => "bfloat16",
        DType::F16 => "float16",
        DType::F32 => "float32",
        DType::F64 => "float64",
        DType::F8E4M3 => pages::E4M3,
        DType::U8 => "uint8",
        DType::I8 => "int8",
        DType::U32 => "uint32",
        DType::I16 => "int16",
        DType::I32 => "int32",
        DType::I64 => "int64",
        other => other.as_str(),
    }
}

/// A part of `entries` entries of a field of `dims` from byte 0 of its page, split as `shard`
/// states ([`described`]). A field the model states no split of is its rank's own
/// (`pages::Part::local`): the rank holds the whole of an entry as it lays it out, which another
/// rank of another group may not, so its logical tensors are named by the rank where a handoff
/// states them, and it moves between layouts of other page sizes or element types of one group.
/// A field of no dimension is one of a single element.
fn describe(
    dims: &[usize],
    stored: (DType, DType, bool),
    entries: u64,
    shard: Option<&ShardConfig>,
    tensor: &str,
) -> Option<pages::Part> {
    if let Some(shard) = shard {
        return described(dims, stored, entries, shard, tensor);
    }
    let dims = if dims.is_empty() { &[1][..] } else { dims };
    let whole = ShardConfig {
        dim: 0,
        slices: vec![AxisRange::whole(dims[0])],
    };
    described(dims, stored, entries, &whole, tensor).map(|part| pages::Part {
        local: true,
        ..part
    })
}

/// A part of `entries` entries of a field of `dims`, split as `shard` states, from byte 0 of its
/// page: `(stored, declared, scaled)` are the element type the arena stores it in, the one the
/// model declared, and whether it is stored in E4M3 with a scale per page. Each slice of the split
/// dimension is a logical tensor `{tensor}/{slice}` of the field's extents with the split
/// dimension of the slice's, an entry holding the slices side by side along it; every other
/// dimension is the whole of its axis on every rank (`hlse::context::Context::shard`). `None` for
/// an element type of no whole-byte width, a shard of a dimension the field lacks, or an E4M3
/// field of several slices, whose page scale would span tensors of their own.
fn described(
    dims: &[usize],
    (stored, declared, scaled): (DType, DType, bool),
    entries: u64,
    shard: &ShardConfig,
    tensor: &str,
) -> Option<pages::Part> {
    let element = ops::abi::bytes(stored)?;
    let dims: Vec<u64> = dims.iter().map(|&extent| extent as u64).collect();
    let (before, after) = (dims.get(..shard.dim)?, dims.get(shard.dim + 1..)?);
    if scaled && shard.slices.len() != 1 {
        return None;
    }

    // Elements of one row along the split dimension (every slice's), and of one index of it.
    let inner: u64 = after.iter().product();
    let row: u64 = shard
        .slices
        .iter()
        .map(|slice| slice.count as u64)
        .sum::<u64>()
        * inner;
    let entry_bytes = before.iter().product::<u64>() * row * element;
    let whole = |extent: u64| {
        vec![Segment {
            span: IndexRange::range(0, extent),
            local: 0,
        }]
    };

    let mut fields = Vec::with_capacity(shard.slices.len());
    let mut within = 0;
    for (index, slice) in shard.slices.iter().enumerate() {
        let (extent, start, count) = (slice.extent as u64, slice.start as u64, slice.count as u64);
        let mut entry = before.to_vec();
        entry.push(extent);
        entry.extend(after);

        let mut held: Vec<Vec<Segment>> = before.iter().map(|&extent| whole(extent)).collect();
        held.push(vec![Segment {
            span: IndexRange::range(start, count),
            local: 0,
        }]);
        held.extend(after.iter().map(|&extent| whole(extent)));

        // The local strides, in elements: the dimensions after the split one row-major, the split
        // one by them, each dimension before it by the rows of every slice inside it.
        let mut strides = vec![0; entry.len()];
        let mut stride = 1;
        for dim in (shard.dim + 1..entry.len()).rev() {
            strides[dim] = stride;
            stride *= entry[dim];
        }
        strides[shard.dim] = inner;
        let mut stride = row;
        for dim in (0..shard.dim).rev() {
            strides[dim] = stride;
            stride *= entry[dim];
        }

        // Only the split dimension is divided between ranks, one index at a time.
        let units = (0..entry.len())
            .map(|dim| u64::from(dim == shard.dim))
            .collect();
        // An E4M3 part's field states its canonical form: the values in the declared type.
        let (dtype, field_element) = match scaled {
            true => (declared, ops::abi::bytes(declared)?),
            false => (stored, element),
        };
        fields.push(EntryField {
            tensor: format!("{tensor}/{index}"),
            dtype: dlpack(dtype).to_owned(),
            element: field_element,
            offset: within * element,
            dims: (0..entry.len()).map(|dim| format!("dim{dim}")).collect(),
            entry,
            units,
            held,
            strides,
        });
        within += count * inner;
    }

    Some(pages::Part {
        offset: 0,
        per_page: entries,
        entry_bytes,
        fields,
        scaled,
        local: false,
    })
}

/// The page of one state of `field`, split over the tensor-parallel group as `shard` states.
fn state_page(field: &StateField, shard: Option<&ShardConfig>) -> Result<StatePage> {
    let state = field.bytes()?;
    if state == 0 {
        return Err(Error::Invalid(format!(
            "the state field {} holds no bytes",
            field.name
        )));
    }
    let bytes = state.next_multiple_of(PART_ALIGN);

    Ok(StatePage {
        field: field.clone(),
        bytes,
        align: align_of(bytes),
        shard: shard.cloned(),
    })
}

/// The pages of the appended context `context`: its first layer's fields, each from a multiple
/// of [`PART_ALIGN`], a field kept at every position in `stored` unless the context holds the
/// model's own encoding.
fn appended(context: &ContextLayout, positions: u32, stored: DType) -> Result<Appended> {
    let layers = u32::try_from(context.fields.len()).unwrap_or(u32::MAX);
    let fields = context.fields.first().filter(|fields| !fields.is_empty());
    let Some(fields) = fields.filter(|_| layers > 0) else {
        return Err(Error::Invalid(format!(
            "the appended context {} keeps no layer of fields",
            context.name
        )));
    };

    let mut parts = Vec::with_capacity(fields.len());
    let mut offset = 0;
    for (index, field) in fields.iter().enumerate() {
        let every = context.strides.get(index).copied().unwrap_or(1).max(1);
        if !positions.is_multiple_of(every) {
            return Err(Error::Invalid(format!(
                "the field {} of {} keeps an entry every {every} positions, which a block of \
                 {positions} does not divide",
                field.name, context.name
            )));
        }
        let dtype = if every == 1 && !context.encoded {
            stored
        } else {
            field.dtype
        };
        let element = ops::abi::bytes(dtype).ok_or_else(|| {
            Error::Invalid(format!(
                "the field {} of {} holds {} elements, which have no whole-byte width",
                field.name,
                context.name,
                ops::abi::name(dtype)
            ))
        })?;
        let entry = field.dims.iter().product::<usize>() as u64 * element;
        let bytes = u64::from(positions / every) * entry;

        parts.push(Part {
            name: field.name.clone(),
            dtype,
            declared: field.dtype,
            dims: field.dims.clone(),
            every,
            offset,
            bytes,
            shard: context.shards.get(index).cloned().flatten(),
        });
        offset = (offset + bytes).next_multiple_of(PART_ALIGN);
    }

    Ok(Appended {
        name: context.name.clone(),
        layers,
        bytes: offset,
        align: align_of(offset),
        parts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, dtype: DType, dims: &[usize]) -> StateField {
        StateField {
            name: name.to_owned(),
            dtype,
            dims: dims.to_vec(),
        }
    }

    fn keys_values(layers: u32, heads: usize, dim: usize) -> ContextLayout {
        let fields = vec![
            field("keys", DType::BF16, &[heads, dim]),
            field("values", DType::BF16, &[heads, dim]),
        ];
        ContextLayout::appended_planes("kv", (0, 0), layers, fields)
    }

    /// An attention context at one rank: 64 positions of two heads of 256 keep 64 KiB of
    /// keys and 64 KiB of values a layer, one 128 KiB page aligned at its size; a block holds the
    /// ten layers' pages back to back, placed as one range at the pages' alignment.
    #[test]
    fn an_attention_page_holds_its_layer_s_keys_then_values_aligned_at_its_size() {
        let layout = CacheLayout::new(&[keys_values(10, 2, 256)], 64, DType::BF16).unwrap();
        let Class::Appended(appended) = &layout.classes[0] else {
            panic!("an appended class");
        };

        assert_eq!((appended.bytes, appended.align), (128 << 10, 128 << 10));
        assert_eq!(appended.parts[1].offset, 64 << 10);
        assert_eq!(
            layout.classes[0].pages(),
            vec![(10 * (128 << 10), 128 << 10)]
        );
        let offsets: Vec<u64> = (0..10).map(|layer| layer * (128 << 10)).collect();
        assert_eq!(layout.classes[0].offsets(), offsets);
    }

    /// An FP8 cache stores the fields kept at every position in E4M3, and an indexer's keys,
    /// kept once every four positions, in the type the model declared, after the values from a
    /// multiple of 256 bytes; the page's alignment is the largest power of two dividing it.
    #[test]
    fn an_e4m3_page_keeps_its_index_keys_declared_after_its_values() {
        let mut context = keys_values(2, 3, 64);
        context.fields = vec![
            vec![
                field("keys", DType::BF16, &[3, 64]),
                field("values", DType::BF16, &[3, 64]),
                field("index", DType::BF16, &[100]),
            ];
            2
        ];
        context.strides = vec![1, 1, 4];
        let layout = CacheLayout::new(&[context], 16, DType::F8E4M3).unwrap();
        let Class::Appended(appended) = &layout.classes[0] else {
            panic!("an appended class");
        };

        let [keys, values, index] = &appended.parts[..] else {
            panic!("three parts");
        };
        assert!(keys.scaled() && values.scaled() && !index.scaled());
        assert_eq!(
            (keys.bytes, values.offset, values.bytes),
            (3072, 3072, 3072)
        );
        // Four entries of 100 BF16 elements, from the first multiple of 256 after the values.
        assert_eq!((index.offset, index.bytes), (6144, 800));
        assert_eq!(appended.bytes, 7168);
        assert_eq!(appended.align, 1024);
    }

    /// A block's host copy holds it whole. Two layers of E4M3 keys and values beside BF16 index
    /// keys take pages of 7168 bytes aligned at 1024, so a layer's page is seven page indices past
    /// the one before in each scale plane; the copy holds the block's 14336 bytes, then the four
    /// scales padded to 256 bytes. Stored from the arena's second block and loaded into its fourth,
    /// as a copy of the block's bytes and of the rows [`Appended::scale_rows`] states, the fourth
    /// block holds the second's bytes and each of its layer pages the second's scale of the same
    /// layer and field, bit for bit, and no other index of a plane changes.
    #[test]
    fn a_block_loaded_from_its_host_copy_holds_its_pages_and_scales_bit_for_bit() {
        let mut context = keys_values(2, 3, 64);
        context.fields = vec![
            vec![
                field("keys", DType::BF16, &[3, 64]),
                field("values", DType::BF16, &[3, 64]),
                field("index", DType::BF16, &[100]),
            ];
            2
        ];
        context.strides = vec![1, 1, 4];
        let layout = CacheLayout::new(&[context], 16, DType::F8E4M3).unwrap();
        let Class::Appended(appended) = &layout.classes[0] else {
            panic!("an appended class");
        };
        let (align, block) = (appended.align, appended.block_bytes());
        assert_eq!((appended.bytes, align, block), (7168, 1024, 14336));
        assert_eq!(layout.classes[0].host_bytes(), block + 256);

        // An arena of four blocks; each scaled field's plane holds a distinct F32 at every index.
        let arena_bytes = 4 * block;
        let indices = (arena_bytes / align) as usize;
        let mut arena: Vec<u8> = (0..arena_bytes)
            .map(|byte| (byte * 31 % 251) as u8)
            .collect();
        let mut planes: Vec<Vec<u8>> = appended
            .parts
            .iter()
            .enumerate()
            .map(|(part, _)| {
                (0..indices)
                    .flat_map(|index| (1.5 + (part * indices + index) as f32).to_le_bytes())
                    .collect()
            })
            .collect();
        let before = planes.clone();

        // A pitched copy of `rows` F32 rows from `source` (first byte, pitch) into `destination`.
        let rows_copy = |source: (&[u8], u64, u64), destination: (&mut [u8], u64, u64), rows| {
            for row in 0..rows {
                let from = (source.1 + row * source.2) as usize;
                let to = (destination.1 + row * destination.2) as usize;
                destination.0[to..to + 4].copy_from_slice(&source.0[from..from + 4]);
            }
        };
        let (stored, loaded) = (block, 3 * block);

        let mut host = vec![0u8; layout.classes[0].host_bytes() as usize];
        host[..block as usize].copy_from_slice(&arena[stored as usize..(stored + block) as usize]);
        for rows in appended.scale_rows(stored) {
            let source = (&planes[rows.part][..], 4 * rows.plane.0, 4 * rows.plane.1);
            rows_copy(source, (&mut host[..], rows.host.0, rows.host.1), rows.rows);
        }

        let loaded_range = loaded as usize..(loaded + block) as usize;
        arena[loaded_range.clone()].copy_from_slice(&host[..block as usize]);
        for rows in appended.scale_rows(loaded) {
            let plane = &mut planes[rows.part];
            rows_copy(
                (&host[..], rows.host.0, rows.host.1),
                (&mut plane[..], 4 * rows.plane.0, 4 * rows.plane.1),
                rows.rows,
            );
        }

        assert_eq!(
            arena[loaded_range],
            arena[stored as usize..(stored + block) as usize]
        );
        let scaled: Vec<usize> = appended.scaled().collect();
        assert_eq!(scaled, [0, 1]);
        for (part, plane) in planes.iter().enumerate() {
            let mut expected = before[part].clone();
            if scaled.contains(&part) {
                for layer in 0..appended.layers {
                    let index = |block: u64| 4 * ((block + appended.layer_offset(layer)) / align);
                    let (from, to) = (index(stored) as usize, index(loaded) as usize);
                    expected.copy_within(from..from + 4, to);
                }
            }
            assert_eq!(*plane, expected, "the plane of field {part}");
        }
    }

    /// A cache stored in E4M3 and one stored in BF16 hold the same content: their page identities,
    /// which seed the block keys, are equal, while their encodings differ, so a block one wrote is
    /// found under the same key by the other and only its representation tells them apart.
    #[test]
    fn caches_of_two_element_types_share_page_identities_and_differ_in_encoding() {
        let e4m3 = CacheLayout::new(&[keys_values(2, 4, 64)], 16, DType::F8E4M3).unwrap();
        let bf16 = CacheLayout::new(&[keys_values(2, 4, 64)], 16, DType::BF16).unwrap();

        assert_eq!(e4m3.identities("weights"), bf16.identities("weights"));
        let (e4m3_tensors, e4m3_encoding) = e4m3.class_digests(0, 4);
        let (bf16_tensors, bf16_encoding) = bf16.class_digests(0, 4);
        assert_eq!(e4m3_tensors, bf16_tensors);
        assert_ne!(e4m3_encoding, bf16_encoding);
    }

    /// A field the model splits over the tensor-parallel group is described in the copy
    /// manifest's vocabulary, one page a block: an attention plane's part holds a block's
    /// positions of one layer, each entry the rank's heads of a logical tensor of every head,
    /// stored in E4M3 whose canonical form is the declared type; a convolution window's entry
    /// holds three slices side by side, each the rank's channels of a logical tensor of its own; a
    /// delta rule's matrices the rank's heads. A field the model does not split is its rank's own,
    /// the whole of each entry as the rank holds it.
    #[test]
    fn a_split_field_is_described_by_its_logical_tensors_and_their_slices() {
        use hlse::context::AxisRange;

        let slice = |extent, start, count| AxisRange {
            extent,
            start,
            count,
        };
        let shard = |dim, slices: &[AxisRange]| {
            Some(ShardConfig {
                dim,
                slices: slices.to_vec(),
            })
        };
        let attention = keys_values(2, 2, 64).shards(vec![shard(0, &[slice(8, 2, 2)]); 2]);
        let recurrent = ContextLayout::overwritten(
            "gdn",
            0,
            vec![
                vec![
                    field("conv", DType::BF16, &[3, 100]),
                    field("matrix", DType::F32, &[2, 128, 128]),
                ];
                2
            ],
        )
        .shards(vec![
            shard(
                1,
                &[slice(40, 20, 20), slice(40, 20, 20), slice(120, 60, 60)],
            ),
            shard(0, &[slice(4, 2, 2)]),
        ]);
        let unsplit =
            ContextLayout::overwritten("ple", 0, vec![vec![field("conv", DType::BF16, &[3, 100])]]);

        let layout = CacheLayout::new(&[attention, recurrent, unsplit], 16, DType::F8E4M3).unwrap();
        let paged = layout.paged();
        assert_eq!(
            paged
                .iter()
                .map(|class| (class.class, class.positions))
                .collect::<Vec<_>>(),
            [(0, 16), (1, 0), (2, 0)]
        );
        assert!(
            paged[..2]
                .iter()
                .all(|class| class.pages[0].parts.iter().all(|part| !part.local))
        );

        // One block of two layers' pages of 4096 bytes, each sixteen positions of two E4M3 heads
        // of 64 elements a plane: layer 1's keys from byte 4096 of the block.
        let [block] = paged[0].pages.as_slice() else {
            panic!("a block is one page");
        };
        assert_eq!((block.bytes, block.parts.len()), (8192, 4));
        let keys = &block.parts[2];
        assert!(keys.scaled);
        assert_eq!(
            (keys.offset, keys.per_page, keys.entry_bytes),
            (4096, 16, 128)
        );
        let [plane] = keys.fields.as_slice() else {
            panic!("an E4M3 plane is one field");
        };
        assert_eq!(plane.tensor, "kv/1/keys/0");
        assert_eq!((plane.dtype.as_str(), plane.element), ("bfloat16", 2));
        assert_eq!(plane.entry, [8, 64]);
        assert_eq!(plane.held[0][0].span, IndexRange::range(2, 2));
        assert_eq!(block.parts[3].offset, 6144);

        // A layer's window then its matrices, layer after layer, at the places the block lays
        // them: the matrices of 128 KiB first, then the windows of 768 bytes. A window's three
        // slices lie side by side in each of its three rows of 100 channels.
        let [block] = paged[1].pages.as_slice() else {
            panic!("a block is one page");
        };
        let offsets: Vec<u64> = block.parts.iter().map(|part| part.offset).collect();
        assert_eq!(offsets, [262_144, 0, 262_144 + 768, 131_072]);
        let window = &block.parts[2];
        assert_eq!((window.per_page, window.entry_bytes), (1, 600));
        let slices: Vec<(&str, Vec<u64>, u64, Vec<u64>)> = window
            .fields
            .iter()
            .map(|field| {
                (
                    field.tensor.as_str(),
                    field.entry.clone(),
                    field.offset,
                    field.strides.clone(),
                )
            })
            .collect();
        assert_eq!(
            slices,
            [
                ("gdn/1/conv/0", vec![3, 40], 0, vec![100, 1]),
                ("gdn/1/conv/1", vec![3, 40], 40, vec![100, 1]),
                ("gdn/1/conv/2", vec![3, 120], 80, vec![100, 1]),
            ]
        );
        let matrices = &block.parts[3];
        assert_eq!(matrices.entry_bytes, 2 * 128 * 128 * 4);
        assert_eq!(matrices.fields[0].entry, [4, 128, 128]);

        // The unsplit window: the rank's own, every channel of its three rows.
        let [block] = paged[2].pages.as_slice() else {
            panic!("a block is one page");
        };
        let [window] = block.parts.as_slice() else {
            panic!("one layer's one field");
        };
        assert!(window.local);
        assert_eq!((window.per_page, window.entry_bytes), (1, 600));
        assert_eq!(window.fields[0].tensor, "ple/0/conv/0");
        assert_eq!(window.fields[0].entry, [3, 100]);
        assert_eq!(window.fields[0].held[0][0].span, IndexRange::range(0, 3));
    }

    /// An overwritten context keeps one page per layer and field, each rounded to 256 bytes, in one
    /// block whose pages lie in decreasing alignment, each at a multiple of its own, and its
    /// fields follow the earlier overwritten contexts' on the state tables' axis.
    #[test]
    fn an_overwritten_context_keeps_a_page_per_layer_field() {
        let conv = field("conv", DType::BF16, &[3, 100]);
        let matrix = field("matrix", DType::F32, &[2, 128, 128]);
        let contexts = [
            ContextLayout::overwritten("gdn", 0, vec![vec![conv.clone(), matrix.clone()]; 3]),
            keys_values(1, 1, 64),
            ContextLayout::overwritten("ple", 0, vec![vec![conv.clone()]]),
        ];
        let layout = CacheLayout::new(&contexts, 64, DType::BF16).unwrap();

        assert_eq!(layout.contexts, vec![0, 1, 2]);
        assert_eq!(layout.fields.len(), 7);
        assert_eq!(
            layout.classes[0].pages(),
            [(3 * 768 + 3 * 131_072, 131_072)]
        );
        // The three matrices first, then the three windows, each layer's in order.
        let Class::Overwritten(gdn) = &layout.classes[0] else {
            panic!("an overwritten class");
        };
        let matrices = 3 * 131_072;
        assert_eq!(
            gdn.offsets,
            [
                matrices,
                0,
                matrices + 768,
                131_072,
                matrices + 2 * 768,
                2 * 131_072
            ]
        );
        assert_eq!(gdn.page_offset(1, 1), Some(131_072));
        assert_eq!(gdn.page_offset(3, 0), None);
        let Class::Overwritten(ple) = &layout.classes[2] else {
            panic!("an overwritten class");
        };
        assert_eq!(ple.first, 6);
        assert_eq!(layout.state_bytes(), 4 * 768 + 3 * 131_072);
    }

    #[test]
    fn an_overwritten_context_states_each_field_s_element_type_once() {
        let fields = vec![
            vec![
                field("conv", DType::BF16, &[3, 100]),
                field("recurrent", DType::F32, &[2, 128, 128]),
            ];
            3
        ];
        let contexts = [ContextLayout::overwritten("gdn", 0, fields)];
        let layout = CacheLayout::new(&contexts, 64, DType::BF16).unwrap();

        let (_, gdn) = layout.overwritten().next().unwrap();
        assert_eq!(
            gdn.fields(),
            "conv bf16 [3, 100] x 3, recurrent f32 [2, 128, 128] x 3"
        );
    }

    /// Regression for `#2273` item 2 (`qwen3.8-flash-next-nvfp4-8-4` cross-TP `index_keys`
    /// refusal): an E4M3 attention cache with replicated BF16 `index_keys` (`every(4)`,
    /// `AxisRange::whole`), replicated PLE `window`, and replicated indexer `ring` must produce
    /// non-local `ArenaClass` parts across TP8 and TP4 so `storage::manifest::Manifest::compute`
    /// plans TP8 -> TP4 and TP4 -> TP8 handoffs cleanly with zero `missing` (`Absent`) entries.
    #[test]
    fn cross_tp_indexed_attention_and_replicated_states_plan_without_absent_errors() {
        use hlse::context::AxisRange;
        use storage::Location;
        use storage::manifest::pages::{PartEntries, Piece};
        use storage::manifest::{Binding, Epoch, Gpu, Manifest, Rank, Request};
        use storage::protocol::{Bandwidths, Key, Link, LinkBandwidth, LinkEnd};

        let gpu_of = |rank: usize| -> Gpu { [rank as u8; 16] };

        let build_epoch = |tp: usize, class_idx: usize, side_tag: u8| -> Epoch {
            let total_kv_heads = 4usize;
            let ranks = (0..tp)
                .map(|rank| {
                    let gpu = gpu_of(rank);
                    let binding = Binding::Local {
                        at: Location::Device { gpu },
                    };
                    let (start, count) = if tp <= total_kv_heads {
                        let per = total_kv_heads / tp;
                        (rank * per, per)
                    } else {
                        let rep = tp / total_kv_heads;
                        (rank / rep, 1)
                    };
                    let kv_slice = AxisRange {
                        extent: total_kv_heads,
                        start,
                        count,
                    };
                    let mut kv = ContextLayout::appended_planes(
                        "kv",
                        (0, 0),
                        2,
                        vec![
                            field("key", DType::BF16, &[count, 256]),
                            field("value", DType::BF16, &[count, 256]),
                            field("index_keys", DType::BF16, &[128]),
                        ],
                    );
                    kv.strides = vec![1, 1, 4];
                    kv = kv.shards(vec![
                        Some(ShardConfig {
                            dim: 0,
                            slices: vec![kv_slice],
                        }),
                        Some(ShardConfig {
                            dim: 0,
                            slices: vec![kv_slice],
                        }),
                        Some(ShardConfig {
                            dim: 0,
                            slices: vec![AxisRange::whole(128)],
                        }),
                    ]);
                    let ple = ContextLayout::overwritten(
                        "ple",
                        0,
                        vec![vec![field("window", DType::BF16, &[6, 256])]],
                    )
                    .shards(vec![Some(ShardConfig {
                        dim: 1,
                        slices: vec![AxisRange::whole(256)],
                    })]);
                    let ring = ContextLayout::overwritten(
                        "ring",
                        0,
                        vec![vec![
                            field("ring_keys", DType::BF16, &[4, 128]),
                            field("ring_positions", DType::I32, &[4, 4]),
                        ]],
                    )
                    .shards(vec![
                        Some(ShardConfig {
                            dim: 1,
                            slices: vec![AxisRange::whole(128)],
                        }),
                        Some(ShardConfig {
                            dim: 1,
                            slices: vec![AxisRange::whole(4)],
                        }),
                    ]);

                    let layout = CacheLayout::new(&[kv, ple, ring], 64, DType::F8E4M3).unwrap();
                    let classes = layout.paged();
                    assert_eq!(classes.len(), 3);
                    let class = &classes[class_idx];
                    let mut storages = Vec::new();
                    for page in &class.pages {
                        for part in &page.parts {
                            assert!(
                                !part.local,
                                "all sharded/replicated qwen4-exp fields must be non-local"
                            );
                            let page_bytes = part.per_page * part.entry_bytes;
                            let mut key_bytes = [0u8; 32];
                            key_bytes[0] = side_tag;
                            key_bytes[1] = rank as u8;
                            let mut scale_key_bytes = [0u8; 32];
                            scale_key_bytes[0] = side_tag.wrapping_add(10);
                            scale_key_bytes[1] = rank as u8;
                            let pieces = vec![vec![Piece {
                                key: Key(key_bytes),
                                offset: part.offset,
                                bytes: page_bytes,
                                binding: binding.clone(),
                            }]];
                            let scales: Vec<Piece> = if part.scaled {
                                vec![Piece {
                                    key: Key(scale_key_bytes),
                                    offset: 0,
                                    bytes: 4,
                                    binding: binding.clone(),
                                }]
                            } else {
                                Vec::new()
                            };
                            let owner = if part.local {
                                format!("#{rank}/{tp}")
                            } else {
                                String::new()
                            };
                            let held = PartEntries {
                                first: 0,
                                entries: part.per_page,
                                extent: part.per_page,
                                pages: &pieces,
                                scales: &scales,
                            };
                            storages.push(part.storage(held, &owner).expect("valid page storage"));
                        }
                    }
                    Rank {
                        gpu: Some(gpu),
                        storages,
                    }
                })
                .collect();
            Epoch { ranks }
        };

        for (src_tp, dst_tp) in [(8usize, 4usize), (4usize, 8usize)] {
            let mut links = Vec::new();
            for s in 0..src_tp {
                for d in 0..dst_tp {
                    links.push(LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Device { gpu: gpu_of(s) },
                            destination: LinkEnd::Device { gpu: gpu_of(d) },
                        },
                        bytes_per_second: 100_000_000_000,
                    });
                }
            }
            let gpus: Vec<Gpu> = (0..dst_tp).map(gpu_of).collect();
            for class_idx in 0..3 {
                let request = Request {
                    source: build_epoch(src_tp, class_idx, 1),
                    target: build_epoch(dst_tp, class_idx, 2),
                    gpus: gpus.clone(),
                    bandwidths: Bandwidths {
                        links: links.clone(),
                        ends: Vec::new(),
                        reads: Vec::new(),
                        pools: Vec::new(),
                        rows: Vec::new(),
                    },
                    task_ns: 0,
                };
                let manifest =
                    Manifest::compute(&request).expect("cross-TP manifest computation succeeds");
                assert!(
                    manifest.missing.is_empty(),
                    "TP{src_tp}->TP{dst_tp} class {class_idx} must have zero missing regions: {:?}",
                    manifest.missing
                );
                assert!(
                    manifest.encodes.is_empty() && manifest.decodes.is_empty(),
                    "TP{src_tp}->TP{dst_tp} class {class_idx} must not require conversion"
                );
                assert!(
                    !manifest.copies.is_empty(),
                    "TP{src_tp}->TP{dst_tp} class {class_idx} must produce copy operations"
                );
            }
        }
    }
}
