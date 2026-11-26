//! The layout of a rank's KV cache, as the model's cache layers describe it.
//!
//! The cache is one pool of units. A *unit* is the pool's allocation quantum (unit 0 is the
//! padding unit no page holds); a *column* is a layer's position inside a unit; a *plane* is the
//! bytes of one field (keys or values) of one column of one unit; a group's page of
//! `block_size` tokens occupies the group's `units_per_page` units. A cache whose model's
//! attention reads the tokens an indexer selects keeps a third field beside them, the *index
//! keys*: one plane per column of every unit, one key per `ratio` tokens of the column's page.
//!
//! A model that keeps a recurrent state per request keeps it in the same pool: the state group's
//! block is [`CacheLayout::state_units`] consecutive units, and each field of each recurrent
//! layer lies over consecutive cells of one column of one field's planes ([`StateCells`]), so a
//! request's live state and every checkpoint of it are blocks of one numbering with the pages. A
//! field's state in block `b` starts at the plane of the field's column at unit `b + unit`, so a
//! kernel addresses it by the block's first unit and a block stride of one plane.
//!
//! The model owns the shape of its cache layers, so the layout is derived from it
//! ([`CacheLayout::dense`], [`CacheLayout::hybrid`], [`CacheLayout::with_index_keys`],
//! [`CacheLayout::with_draft`]) and checked once ([`CacheLayout::validated`]). How many units
//! and request slots a rank's cache holds is not part of it: those are the capacity a rank
//! resolves ([`KvCacheConfig`](super::KvCacheConfig)).

use proto::request::PrefixCacheDtype;

use super::info::PrefixCacheInfo;
use crate::batch::cache::{CacheGroup, ContextPolicy};
use crate::memory::context::{IndexKeys, StateField};
use tensor::DType;

use crate::error::{Error, Result};

/// Where one field of one recurrent layer lies in a block of the state group: over the cells of
/// one column of one field's planes (keys or values), from one unit of the block on, the bytes of
/// one state of the field filling as many consecutive cells as they need. The cells of one column
/// of consecutive units are consecutive bytes of the planes, so a block's state of the field is
/// one contiguous range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCells {
    /// The planes the field lies in: 0 for the key planes, 1 for the value planes.
    pub field: u8,
    /// The column of the planes.
    pub column: u32,
    /// The unit of the block the field starts at.
    pub unit: u32,
    /// The bytes of one state of the field.
    pub bytes: u64,
}

/// One cache group: layers that share a history window and a page shape, the state group, whose
/// blocks hold the recurrent layers' states, or the draft cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupLayout {
    /// The group's declaration-driven retention policy.
    pub policy: ContextPolicy,
    /// Tokens of one page.
    pub block_size: u32,
    /// Units one page occupies: one for an attention or a draft group, the units of one block
    /// for the state group ([`StateCells`]).
    pub units_per_page: u32,
    /// This rank's layers in column order: layer `k` lies in column `k % columns` of a page's
    /// unit `k / columns`.
    pub layers: Vec<String>,
    /// The global cache-layer ids of those layers.
    pub layer_ids: Vec<u32>,
    /// Where this rank's layers start in the group's layer axis of a transfer between ranks.
    pub axis_offset: u32,
    /// The layers of that axis, in global cache-layer order.
    pub axis_layers: u32,
    /// Key/value heads this rank stores per layer.
    pub num_kv_heads: u32,
    /// Key/value heads of each layer across the tensor-parallel group.
    pub total_kv_heads: u32,
    /// The first of them this rank stores.
    pub kv_head_offset: u32,
    /// Elements of one head.
    pub head_dim: u32,
    /// The element type the group's planes store.
    pub dtype: DType,
    /// The element type the group's layers compute in, through which a converted value rounds.
    pub compute_dtype: DType,
    /// The index keys each layer keeps beside its keys and values, in `compute_dtype`, as the
    /// model states them ([`crate::memory::context::Backing::Pages`]); `None` for layers that
    /// attend every key.
    pub index_keys: Option<IndexKeys>,
}

impl GroupLayout {
    /// Bytes one token of one layer's keys (or values) occupies.
    pub(crate) fn row_bytes(&self) -> u64 {
        u64::from(self.num_kv_heads) * u64::from(self.head_dim) * element_bytes(self.dtype)
    }

    /// Bytes the index keys of one layer's `tokens` tokens occupy: one key of the layers'
    /// compute type per `ratio` tokens. Zero for a group that keeps none.
    pub(crate) fn index_bytes(&self, tokens: u32) -> u64 {
        self.index_keys.map_or(0, |keys| {
            let groups = tokens.checked_div(keys.ratio).unwrap_or(0);

            u64::from(groups) * u64::from(keys.width) * element_bytes(self.compute_dtype)
        })
    }

    /// Whether the group's blocks hold recurrent states.
    pub fn state(&self) -> bool {
        self.policy.is_overwrite()
    }

    /// Whether the group holds appended keys and values that the model's attention layers index.
    pub fn attention(&self) -> bool {
        self.policy.required_rows()
    }
}

/// The bytes of one element of `dtype`; zero for an element narrower than a byte, which no
/// cache plane stores and [`CacheLayout::validated`] refuses.
fn element_bytes(dtype: DType) -> u64 {
    ops::abi::bytes(dtype).unwrap_or(0)
}

/// Device bytes one cell, a column of one unit, takes of the fields a forward reads: a key
/// plane, a value plane and the flag of each, one F32 scale per plane when `quantized`, and
/// `index_bytes` of index keys.
fn cell_bytes(plane_bytes: u64, quantized: bool, index_bytes: u64) -> u64 {
    let scale_bytes = if quantized { 2 * 4 } else { 0 };

    2 * plane_bytes + 2 + scale_bytes + index_bytes
}

/// The element type the cache stores for the engine's `dtype`.
fn stored(dtype: PrefixCacheDtype) -> DType {
    ops::abi::from_wire(dtype.dtype())
}

/// The layout of the unit pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    /// Columns of one unit: the greatest common divisor of the groups' layer counts.
    pub columns: u32,
    /// Bytes of one plane: one layer's keys (or values) of one page of the first group.
    pub plane_bytes: u64,
    /// Whether the planes store FP8 with one scale per plane.
    pub quantized: bool,
    /// Device bytes one unit of the pool takes over every column: its planes, flags, scales and
    /// index keys.
    pub unit_bytes: u64,
    /// The stored element type as the engine names it (`PrefixCacheInfo::dtype`).
    pub dtype: PrefixCacheDtype,
    /// The groups, attention groups first, then the draft group, the state group last.
    groups: Vec<GroupLayout>,
    /// The cells of each field of each recurrent layer in a block of the state group, in the
    /// model's order of the layers and of each layer's fields; empty without a state group.
    state: Vec<Vec<StateCells>>,
    /// The field names corresponding to `state`, hashed into the state group's cache digests so
    /// incompatible in-place state encodings (such as `KeyValue` vs `ValueKey` layouts of equal
    /// byte size) never alias retained prefix cache blocks.
    state_names: Vec<Vec<String>>,
    /// Distinct element types stored inside the state group's fields; empty without a state group.
    state_dtypes: Vec<DType>,
}

impl CacheLayout {
    /// How this rank lays its part of a unit out, as it states it to the Storage Server with its
    /// runs (`storage::protocol::UnitLayout`): the attention groups, each the class of its index
    /// in the session's layout, which a handoff between replicas reshards by their heads. The
    /// draft and the state groups are not resharded: a decode replica refills the one, and a
    /// block of the other copies unit by unit between replicas of one layout.
    pub(crate) fn unit_layout(&self) -> ::storage::protocol::UnitLayout {
        let classes = self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, group)| group.attention())
            .map(|(class, group)| ::storage::protocol::PageLayout {
                class: class as u8,
                block_size: group.block_size,
                layers: group.layer_ids.clone(),
                kv_heads: group.num_kv_heads,
                kv_head_offset: group.kv_head_offset,
                total_kv_heads: group.total_kv_heads,
                head_bytes: (u64::from(group.head_dim) * element_bytes(group.dtype)) as u32,
                quantized: self.quantized,
                index_bytes: group.index_bytes(group.block_size / self.group_span(group)),
            })
            .collect();
        ::storage::protocol::UnitLayout {
            columns: self.columns,
            classes,
        }
    }

    /// The cache of one group of `layers` attention layers: one column per layer, each holding
    /// `block_size` rows of `kv_heads × head_dim` of `dtype`, with a scale per plane when
    /// `dtype` is FP8.
    pub fn dense(
        block_size: u32,
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        dtype: PrefixCacheDtype,
    ) -> Self {
        let element = stored(dtype);
        let row_bytes = u64::from(kv_heads) * u64::from(head_dim) * element_bytes(element);
        let plane_bytes = row_bytes * u64::from(block_size);

        // Every layer writes its own column, so a unit spans every column: a key plane, a value
        // plane and the two flags of each, and for FP8 one F32 scale per plane.
        let columns = layers.max(1);
        let quantized = matches!(dtype, PrefixCacheDtype::Float8E4m3Fn);

        Self {
            columns,
            plane_bytes,
            quantized,
            unit_bytes: u64::from(columns) * cell_bytes(plane_bytes, quantized, 0),
            dtype,
            groups: vec![GroupLayout {
                policy: ContextPolicy::append(),
                block_size,
                units_per_page: 1,
                layers: (0..layers).map(|layer| format!("layers.{layer}")).collect(),
                layer_ids: (0..layers).collect(),
                axis_offset: 0,
                axis_layers: layers,
                num_kv_heads: kv_heads,
                total_kv_heads: kv_heads,
                kv_head_offset: 0,
                head_dim,
                dtype: element,
                compute_dtype: DType::BF16,
                index_keys: None,
            }],
            state: Vec::new(),
            state_names: Vec::new(),
            state_dtypes: Vec::new(),
        }
    }

    /// The layout whose attention layers keep the index keys `keys` the model states
    /// ([`crate::memory::context::Backing::Pages`]): every cell gains one index-key plane beside
    /// its key and value planes, `block_size / ratio` keys of `width` elements of the layers'
    /// compute type, whatever the cache stores its keys and values in. The plane has no flag
    /// and no scale: a reader reads the keys of completed groups alone, which their writer
    /// stored.
    ///
    /// The draft group stores what the first group's planes hold, so a drafter's layers keep
    /// the same index keys, whether the draft cache is added before or after.
    ///
    /// # Errors
    ///
    /// A layout that keeps index keys already, or index keys the pages do not hold in whole
    /// ([`Self::validated`]).
    pub fn with_index_keys(mut self, keys: IndexKeys) -> Result<Self> {
        if self.groups.iter().any(|group| group.index_keys.is_some()) {
            return Err(Error::Invalid(
                "a cache layout states its index keys once".into(),
            ));
        }

        for group in &mut self.groups {
            if !group.state() {
                group.index_keys = Some(keys);
            }
        }
        self.unit_bytes += u64::from(self.columns) * self.index_bytes();

        self.validated()
    }

    /// Bytes of one index-key plane: one layer's index keys of one page of the first group.
    /// Zero for a cache whose layers keep none.
    pub fn index_bytes(&self) -> u64 {
        self.groups
            .first()
            .map_or(0, |group| group.index_bytes(group.block_size))
    }

    /// The shape of the index keys that `pages` pages of `tokens` tokens of one of `group`'s
    /// layers lend, `[pages, tokens / ratio, width]` in the group's compute type
    /// ([`crate::memory::pool::Blocks::index_keys`]); `None` for a group that keeps none.
    ///
    /// # Errors
    ///
    /// When a page's keys do not fill an index-key plane, so the pages would not be the
    /// planes of consecutive cells.
    pub(crate) fn index_shape(
        &self,
        group: &GroupLayout,
        pages: usize,
        tokens: u32,
    ) -> Result<Option<[usize; 3]>> {
        let Some(keys) = group.index_keys else {
            return Ok(None);
        };

        let bytes = group.index_bytes(tokens);
        if bytes == 0 || bytes != self.index_bytes() {
            return Err(Error::Invariant(format!(
                "the index keys of a page of {tokens} tokens take {bytes} bytes and an \
                 index-key plane {}",
                self.index_bytes()
            )));
        }
        Ok(Some([
            pages,
            (tokens / keys.ratio) as usize,
            keys.width as usize,
        ]))
    }

    /// The layout, once its fields are checked against each other.
    ///
    /// # Errors
    ///
    /// When a group has no layers, a page of a group takes no unit or holds no token, a group
    /// stores an element narrower than a byte, the attention groups' layer counts do not make
    /// the stated columns, the state group is not the last group or a field of its block lies
    /// outside the block's cells, the draft group does not lie over one unit, a group's index keys are
    /// not whole groups of a cell's tokens that fill the cache's index-key plane, or a unit is
    /// smaller than its planes.
    pub fn validated(self) -> Result<Self> {
        if self.groups.is_empty() {
            return Err(Error::Invalid(
                "a cache layout needs at least one group".into(),
            ));
        }

        for group in &self.groups {
            if group.layers.is_empty() || group.layers.len() != group.layer_ids.len() {
                return Err(Error::Invalid(format!(
                    "cache group {:?} needs one global id per layer",
                    group.layers
                )));
            }
            if group.units_per_page == 0 || group.block_size == 0 {
                return Err(Error::Invalid(format!(
                    "cache group {:?} needs a page of at least one token and one unit",
                    group.layers
                )));
            }
            if element_bytes(group.dtype) == 0 {
                return Err(Error::Invalid(format!(
                    "cache group {:?} stores {}, which has no whole-byte element",
                    group.layers,
                    ops::abi::name(group.dtype)
                )));
            }
            if group.kv_head_offset + group.num_kv_heads > group.total_kv_heads {
                return Err(Error::Invalid(format!(
                    "cache group {:?} stores heads it does not have",
                    group.layers
                )));
            }
            if group.axis_offset + group.layers.len() as u32 > group.axis_layers {
                return Err(Error::Invalid(format!(
                    "cache group {:?} lies outside its transfer layer axis",
                    group.layers
                )));
            }
            self.check_index_keys(group)?;
        }

        if let Some((last, rest)) = self.groups.split_last()
            && rest.iter().any(GroupLayout::state)
        {
            return Err(Error::Invalid(format!(
                "the state group must be the last cache group, which is {:?}",
                last.layers
            )));
        }
        if let Some(state) = self.groups.iter().find(|group| group.state()) {
            let units = u64::from(state.units_per_page);
            let outside = self.state.iter().flatten().find(|cells| {
                cells.field > 1
                    || cells.column >= self.columns
                    || u64::from(cells.unit) + cells.bytes.div_ceil(self.plane_bytes.max(1)) > units
            });
            if let Some(cells) = outside {
                return Err(Error::Invalid(format!(
                    "a field of the state group's block lies at {cells:?}, outside a block of \
                     {units} units of {} columns",
                    self.columns
                )));
            }
        } else if !self.state.is_empty() {
            return Err(Error::Invalid(
                "a cache layout lays state fields out without a state group".into(),
            ));
        }

        // Secondary appended groups with fewer layers than `columns` span `span > 1` columns per
        // layer inside one unit (`with_appended`), and the state group's fields pack into the
        // cells the planes hold anyway, so neither bounds the pool's column count.
        let base_block = self.groups[0].block_size;
        let columns = self
            .groups
            .iter()
            .filter(|group| group.attention() && group.block_size <= base_block)
            .fold(0, |columns, group| gcd(columns, group.layers.len() as u32));
        for group in self
            .groups
            .iter()
            .filter(|group| group.attention() && group.block_size > base_block)
        {
            let layers = group.layers.len() as u32;
            let span = span_of(self.columns, layers);
            if layers > self.columns
                || group.units_per_page != 1
                || group.block_size != base_block * span
            {
                return Err(Error::Invalid(format!(
                    "spanned appended group {:?} of {layers} layers (block {}, {} units/page) \
                     disagrees with {} columns and base block {base_block}",
                    group.layers, group.block_size, group.units_per_page, self.columns
                )));
            }
        }
        if self.columns != columns {
            return Err(Error::Invalid(format!(
                "the cache layout's {} columns disagree with its groups' {columns}",
                self.columns
            )));
        }

        let column_bytes = self.plane_bytes + self.index_bytes();
        if self.plane_bytes == 0 || self.unit_bytes < u64::from(self.columns) * column_bytes {
            return Err(Error::Invalid(
                "a cache unit holds at least one plane and the index keys of every column".into(),
            ));
        }
        Ok(self)
    }

    /// Checks the index keys `group` keeps, when it keeps any: one key per `ratio` tokens of
    /// the tokens a cell holds of one of its layers, in bytes the index-key plane of every cell
    /// of the cache.
    fn check_index_keys(&self, group: &GroupLayout) -> Result<()> {
        let Some(keys) = group.index_keys else {
            return Ok(());
        };
        if group.state() {
            return Err(Error::Invalid(
                "the state group's blocks hold states and no index keys".into(),
            ));
        }

        // A spanned appended layer's page lies over its span of columns, an unspanned layer's over one.
        let tokens = group.block_size / self.group_span(group);
        if keys.width == 0 || keys.ratio == 0 || !tokens.is_multiple_of(keys.ratio) {
            return Err(Error::Invalid(format!(
                "cache group {:?} keeps index keys of {} elements per {} tokens, and a cell \
                 holds {tokens} tokens",
                group.layers, keys.width, keys.ratio
            )));
        }

        let bytes = group.index_bytes(tokens);
        if bytes == 0 || bytes != self.index_bytes() {
            return Err(Error::Invalid(format!(
                "cache group {:?} keeps {bytes} bytes of index keys a cell, and the cache's \
                 index-key plane is {} bytes",
                group.layers,
                self.index_bytes()
            )));
        }
        Ok(())
    }

    /// The device bytes one unit of the pool holds over every column in the planes a device
    /// cache splits into segments: both value planes and, when the layout keeps them, the
    /// index-key plane, which a segment's release gives back and its creation takes
    /// (`crate::memory::pool::segments`). The flags and scales of a unit are no part of it.
    pub fn split_bytes(&self) -> u64 {
        u64::from(self.columns) * (2 * self.plane_bytes + self.index_bytes())
    }

    /// The units of one block of the state group: the fewest over whose cells every field of
    /// every recurrent layer lies ([`Self::hybrid`]). Zero for a cache that keeps no state group.
    pub fn state_units(&self) -> u32 {
        self.state_group()
            .map_or(0, |group| self.groups[group].units_per_page)
    }

    /// The cache as the rank reports it to the engine, for a pool of `num_units` units. The
    /// rank fills in what it learns later: its segments, identities and endpoint.
    pub fn info(&self, num_units: u32) -> PrefixCacheInfo {
        PrefixCacheInfo {
            num_units,
            dtype: self.dtype,
            groups: self
                .groups
                .iter()
                .map(|group| CacheGroup {
                    policy: group.policy,
                    block_size: group.block_size,
                    units_per_page: group.units_per_page,
                    layer_ids: group.layer_ids.clone(),
                    num_kv_heads: group.num_kv_heads,
                    total_kv_heads: group.total_kv_heads,
                    kv_head_offset: group.kv_head_offset,
                    head_dim: group.head_dim,
                })
                .collect(),
            plane_runs: Vec::new(),
            scratch_units: 0,
            segments: Vec::new(),
            held_segments: 0,
            inherited_start: 0,
            inherited_units: 0,
        }
    }

    /// The units of the pool a capacity of `tokens` tokens takes: the whole pages of those
    /// tokens in every attention group. The draft group's pages take units the capacity holds as
    /// far as they are free, and a request's state blocks are counted per request.
    pub fn token_units(&self, tokens: u64) -> u64 {
        self.groups
            .iter()
            .filter(|group| group.attention())
            .map(|group| tokens / u64::from(group.block_size) * u64::from(group.units_per_page))
            .sum()
    }

    /// Planes of one field one page of `group` spans in the pool: every column of every unit of
    /// the page.
    pub(crate) fn page_planes(&self, group: &GroupLayout) -> u64 {
        u64::from(group.units_per_page) * u64::from(self.columns)
    }

    /// The cache of a model of `layers` attention layers and the overwritten contexts' layers
    /// `state`, each layer's fields in the model's order of them
    /// ([`crate::memory::context::state_layers`]): one attention group as [`Self::dense`] lays
    /// it out, and the state group after it, whose block of [`Self::state_units`] units of the
    /// same pool holds one state of every recurrent layer.
    ///
    /// The block's cells are `2 · columns` runs of `units` cells, one per field of the planes and
    /// column, in that order; the fields of every layer, in order, fill them one after another,
    /// each from a cell boundary over the cells its bytes need, a field that would cross the end
    /// of a run starting the next. The block is the fewest units for which every field fits.
    ///
    /// # Errors
    ///
    /// No attention layer, no recurrent layer, a layer that keeps no field, or a field of no
    /// bytes.
    pub fn hybrid(
        block_size: u32,
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        dtype: PrefixCacheDtype,
        state: &[Vec<StateField>],
    ) -> Result<Self> {
        let recurrent = state.len() as u32;
        let fieldless = state.iter().any(Vec::is_empty);
        if layers == 0 || recurrent == 0 || fieldless {
            return Err(Error::Invalid(format!(
                "a hybrid cache of {layers} attention layers and {recurrent} recurrent layers, \
                 each of which keeps a field"
            )));
        }

        let mut layout = Self::dense(block_size, layers, kv_heads, head_dim, dtype);

        // The cells each field fills, in the model's order of the layers and their fields.
        let mut cells: Vec<Vec<u64>> = Vec::with_capacity(state.len());
        let mut names: Vec<Vec<String>> = Vec::with_capacity(state.len());
        let mut dtypes: Vec<DType> = Vec::new();
        for fields in state {
            let mut held = Vec::with_capacity(fields.len());
            let mut layer_names = Vec::with_capacity(fields.len());
            for field in fields {
                let bytes = field.bytes()?;
                if bytes == 0 {
                    return Err(Error::Invalid(format!(
                        "the recurrent state's field {} holds no byte",
                        field.name
                    )));
                }
                held.push(bytes);
                layer_names.push(field.name.clone());
                if !dtypes.contains(&field.dtype) {
                    dtypes.push(field.dtype);
                }
            }
            cells.push(held);
            names.push(layer_names);
        }

        // The fewest units a block of which holds every field: at least the widest field's
        // cells, and at least the cells of all over the runs of a unit's cells.
        let plane = layout.plane_bytes.max(1);
        let runs = 2 * u64::from(layout.columns);
        let widest = cells
            .iter()
            .flatten()
            .map(|bytes| bytes.div_ceil(plane))
            .max();
        let total: u64 = cells
            .iter()
            .flatten()
            .map(|bytes| bytes.div_ceil(plane))
            .sum();
        let mut units = widest.unwrap_or(1).max(total.div_ceil(runs));
        let placed = loop {
            if let Some(placed) = fill(&cells, (plane, runs, layout.columns), units) {
                break placed;
            }
            units += 1;
        };
        let units = u32::try_from(units).map_err(|_| {
            Error::Invalid("a state block of more units than a pool numbers".into())
        })?;
        layout.state = placed;
        layout.state_names = names;
        layout.state_dtypes = dtypes;

        layout.groups.push(GroupLayout {
            policy: ContextPolicy::overwrite(),
            block_size,
            units_per_page: units,
            layers: (0..recurrent)
                .map(|layer| format!("recurrent.{layer}"))
                .collect(),
            layer_ids: (layers..layers + recurrent).collect(),
            axis_offset: 0,
            axis_layers: recurrent,
            // A state block holds bytes: one head of one element per layer.
            num_kv_heads: 1,
            total_kv_heads: 1,
            kv_head_offset: 0,
            head_dim: 1,
            dtype: DType::BF16,
            compute_dtype: DType::BF16,
            index_keys: None,
        });

        layout.validated()
    }

    /// Adds a secondary appended attention-plane context (such as an embedded MTP or DSpark KV
    /// context) to the pool before the state group, whose entries also depend on the `after`
    /// input positions after their own (`ContextPolicy::after`).
    ///
    /// When `layers < self.columns`, each layer spans `span = span_of(self.columns, layers)`
    /// columns of a unit so a single unit stores `first.block_size * span` logical positions
    /// without wasting columns; its pooled page table expands each logical page into `span`
    /// consecutive sub-page entries of `first.block_size` tokens.
    pub fn with_appended(
        mut self,
        name: &str,
        layers: u32,
        kv_heads: u32,
        head_dim: u32,
        after: u32,
    ) -> Result<Self> {
        let first = self
            .groups
            .first()
            .cloned()
            .ok_or_else(|| Error::Invalid("an appended group beside no primary group".into()))?;
        if layers == 0 || layers > self.columns {
            return Err(Error::Invalid(format!(
                "appended context `{name}` has {layers} layers over a cache of {} columns",
                self.columns
            )));
        }
        if kv_heads != first.num_kv_heads || head_dim != first.head_dim {
            return Err(Error::Invalid(format!(
                "appended context `{name}` has {kv_heads} heads of {head_dim} over planes of {} \
                 heads of {}",
                first.num_kv_heads, first.head_dim
            )));
        }

        let span = span_of(self.columns, layers);
        let ids = self
            .groups
            .iter()
            .flat_map(|group| group.layer_ids.iter().copied())
            .max()
            .map_or(0, |id| id + 1);
        let added = GroupLayout {
            policy: ContextPolicy::append().after(after),
            block_size: first.block_size * span,
            units_per_page: 1,
            layers: (0..layers).map(|layer| format!("{name}.{layer}")).collect(),
            layer_ids: (ids..ids + layers).collect(),
            axis_offset: 0,
            axis_layers: layers,
            ..first
        };

        let at = self
            .groups
            .iter()
            .position(GroupLayout::state)
            .unwrap_or(self.groups.len());
        self.groups.insert(at, added);
        self.validated()
    }

    /// Columns of one unit that each layer of `group` spans (`1` for primary/unspanned groups,
    /// `group.block_size / first.block_size` for spanned secondary appended groups).
    pub fn group_span(&self, group: &GroupLayout) -> u32 {
        let Some(first) = self.groups.first() else {
            return 1;
        };
        if !group.attention() || group.block_size <= first.block_size {
            1
        } else {
            group.block_size / first.block_size
        }
    }

    /// The state group's index, when the layout holds one.
    pub fn state_group(&self) -> Option<usize> {
        self.groups.iter().position(GroupLayout::state)
    }

    /// Whether raw bytes written by any recurrent state field could decode as non-finite values
    /// (such as NaN) when a recycled pool unit is reused as an attention KV page.
    ///
    /// When every recurrent state field shares the same floating-point element type as every
    /// attention group (for example, BF16 GDN/conv state with a BF16 KV cache), finite state
    /// tensors already consist solely of finite values in the attention cache's element type, so
    /// recycling a unit does not require zeroing its value planes.
    pub(crate) fn state_may_poison_attention(&self) -> bool {
        if self.state_group().is_none() {
            return false;
        }
        !self
            .groups
            .iter()
            .filter(|group| group.attention())
            .all(|group| {
                self.state_dtypes
                    .iter()
                    .all(|&state_dtype| state_dtype == group.dtype)
            })
    }

    /// How many attention groups the layout holds, which the model's attention layers index:
    /// they come first, before the optional state group.
    pub fn attention_groups(&self) -> usize {
        self.groups.iter().filter(|group| group.attention()).count()
    }

    /// How many cache groups the layout holds in total.
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// The cache group at `index`, when present.
    pub fn group(&self, index: usize) -> Option<&GroupLayout> {
        self.groups.get(index)
    }

    /// Each cache group's policy and block size, in class order (`Capacity::cache_groups`).
    pub fn cache_groups(&self) -> Vec<(ContextPolicy, u32)> {
        self.groups
            .iter()
            .map(|group| (group.policy, group.block_size))
            .collect()
    }

    /// How many groups may be stored in the host tier.
    pub(crate) fn stored_groups(&self) -> usize {
        self.groups.len()
    }

    /// The fewest units a cache of this layout serves with: the padding unit and one page of every
    /// cache group, the state group's page being one state block.
    pub(crate) fn fewest_units(&self) -> u32 {
        1 + self
            .groups
            .iter()
            .map(|group| group.units_per_page)
            .sum::<u32>()
    }

    /// The widest recurrent state field's span in planes (frames) inside a state block.
    pub(crate) fn state_frames(&self) -> u32 {
        self.state
            .iter()
            .flatten()
            .map(|cells| cells.bytes.div_ceil(self.plane_bytes.max(1)) as u32)
            .max()
            .unwrap_or(0)
    }

    /// Checks that every attention group lays one page over one unit whose per-column sub-page
    /// fills one plane.
    pub(crate) fn check_attention_pages(&self) -> Result<()> {
        for (index, group) in self.groups.iter().enumerate() {
            if !group.attention() {
                continue;
            }
            if group.units_per_page != 1 {
                return Err(Error::Unsupported(format!(
                    "attention group {index} lays a page over {} units, and a token's cache \
                     slot and a page-table entry name one",
                    group.units_per_page
                )));
            }
            let sub_page = group.block_size / self.group_span(group);
            if u64::from(sub_page) * group.row_bytes() != self.plane_bytes {
                return Err(Error::Invalid(format!(
                    "attention group {index}'s sub-page of {sub_page} tokens of {} bytes does \
                     not fill a plane of {} bytes",
                    group.row_bytes(),
                    self.plane_bytes
                )));
            }
        }
        Ok(())
    }

    /// The attention group `group`'s layout.
    pub(crate) fn attention_group(&self, group: usize) -> Result<&GroupLayout> {
        self.groups
            .get(group)
            .filter(|layout| layout.attention())
            .ok_or_else(|| Error::Invalid(format!("the cache has no attention group {group}")))
    }

    /// Appends the state group's block shape, field cell locations, and field names to `digest`.
    pub(crate) fn hash_state(&self, digest: &mut ::storage::key::Digest, group: &GroupLayout) {
        if group.state() {
            digest.text("state-cells");
            digest.number(u64::from(group.units_per_page));
            for cells in self.state.iter().flatten() {
                digest.numbers(&[
                    u64::from(cells.field),
                    u64::from(cells.column),
                    u64::from(cells.unit),
                    cells.bytes,
                ]);
            }
            if !self.state_names.is_empty() {
                digest.text("state-names");
                for name in self.state_names.iter().flatten() {
                    digest.text(name);
                }
            }
        }
    }

    /// Builds each recurrent layer's field views over `units` units of the pool via `lend`.
    pub(crate) fn state_views(
        &self,
        fields: &[Vec<StateField>],
        units: u32,
        mut lend: impl FnMut(usize, u64, [usize; 2], DType) -> Result<tensor::Tensor>,
    ) -> Result<Vec<Vec<tensor::Tensor>>> {
        let state = &self.state;
        if fields.len() != state.len()
            || fields
                .iter()
                .zip(state)
                .any(|(fields, cells)| fields.len() != cells.len())
        {
            return Err(Error::Invariant(format!(
                "the state fields of {} layers lie over the cells of {} layers",
                fields.len(),
                state.len()
            )));
        }

        let plane = self.plane_bytes;
        let mut views = Vec::with_capacity(state.len());
        for (fields, cells) in fields.iter().zip(state) {
            let mut layer = Vec::with_capacity(fields.len());
            for (field, cells) in fields.iter().zip(cells) {
                let element = ops::abi::bytes(field.dtype).unwrap_or(0);
                if element == 0 || !plane.is_multiple_of(element) || field.bytes()? != cells.bytes {
                    return Err(Error::Invariant(format!(
                        "the state field {} of {} {:?} lies over {cells:?} of planes of {plane} \
                         bytes",
                        field.name,
                        ops::abi::name(field.dtype),
                        field.dims
                    )));
                }
                let frames = units.saturating_sub(cells.unit) as usize;
                let shape = [frames, (plane / element) as usize];
                let cell = u64::from(cells.column) * u64::from(units) + u64::from(cells.unit);
                layer.push(lend(
                    usize::from(cells.field),
                    cell * plane,
                    shape,
                    field.dtype,
                )?);
            }
            views.push(layer);
        }
        Ok(views)
    }

    /// Appends a group in unit tests.
    #[cfg(test)]
    pub(crate) fn push_group_for_test(&mut self, group: GroupLayout) {
        self.groups.push(group);
    }

    /// Sets `units_per_page` of `group` in unit tests.
    #[cfg(test)]
    pub(crate) fn set_units_per_page_for_test(&mut self, group: usize, units: u32) {
        self.groups[group].units_per_page = units;
    }
}

/// The cells of each field of `cells` (each layer's fields' bytes) in a state block of `units`
/// units ([`CacheLayout::hybrid`]): `runs` runs of `units` cells of `plane` bytes, the key
/// planes' columns then the value planes'. The fields are taken widest first, each into the first
/// run with room for it, so the narrow ones fill what the wide ones leave. `None` when the fields
/// do not fit.
fn fill(
    cells: &[Vec<u64>],
    (plane, runs, columns): (u64, u64, u32),
    units: u64,
) -> Option<Vec<Vec<StateCells>>> {
    let mut order: Vec<(usize, usize, u64)> = cells
        .iter()
        .enumerate()
        .flat_map(|(layer, fields)| {
            fields
                .iter()
                .enumerate()
                .map(move |(field, bytes)| (layer, field, bytes.div_ceil(plane)))
        })
        .collect();
    // Widest first; among equals, in the model's order, so the layout is the same every time.
    order.sort_by_key(|&(layer, field, needed)| (std::cmp::Reverse(needed), layer, field));

    let mut used = vec![0_u64; runs as usize];
    let mut placed: Vec<Vec<Option<StateCells>>> = cells
        .iter()
        .map(|fields| vec![None; fields.len()])
        .collect();
    for (layer, field, needed) in order {
        let run = used.iter().position(|taken| taken + needed <= units)?;
        placed[layer][field] = Some(StateCells {
            field: u8::from(run as u64 >= u64::from(columns)),
            column: (run as u64 % u64::from(columns)) as u32,
            unit: used[run] as u32,
            bytes: cells[layer][field],
        });
        used[run] += needed;
    }
    placed
        .into_iter()
        .map(|layer| layer.into_iter().collect())
        .collect()
}

/// The columns of a unit each of `layers` draft layers lies over: the largest power of two the
/// columns hold `layers` runs of, so a draft page's tokens are a power of two.
fn span_of(columns: u32, layers: u32) -> u32 {
    let share = (columns / layers.max(1)).max(1);
    1 << (u32::BITS - 1 - share.leading_zeros())
}

/// The greatest common divisor of two counts; `gcd(0, n) == n`.
fn gcd(left: u32, right: u32) -> u32 {
    if right == 0 {
        left
    } else {
        gcd(right, left % right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recurrent state of thirty layers: a 48 KiB convolution window and 2 MiB of state.
    fn state() -> Vec<Vec<StateField>> {
        vec![
            vec![
                StateField {
                    name: "conv".to_owned(),
                    dtype: DType::BF16,
                    dims: vec![3, 8192],
                },
                StateField {
                    name: "recurrent".to_owned(),
                    dtype: DType::F32,
                    dims: vec![32, 128, 128],
                },
            ];
            30
        ]
    }

    /// A hybrid cache whose recurrent fields share the attention cache's BF16 element type
    /// cannot leave non-finite bit patterns when units are recycled, while F32 state beside a
    /// BF16 attention cache can.
    #[test]
    fn state_may_poison_attention_tracks_element_type_mismatch() {
        let dense = CacheLayout::dense(128, 12, 2, 256, PrefixCacheDtype::BFloat16)
            .validated()
            .expect("dense layout");
        assert!(!dense.state_may_poison_attention());

        let f32_hybrid = CacheLayout::hybrid(128, 12, 2, 256, PrefixCacheDtype::BFloat16, &state())
            .expect("f32 hybrid layout");
        assert!(f32_hybrid.state_may_poison_attention());

        let bf16_state = vec![
            vec![
                StateField {
                    name: "conv".to_owned(),
                    dtype: DType::BF16,
                    dims: vec![3, 2048],
                },
                StateField {
                    name: "recurrent".to_owned(),
                    dtype: DType::BF16,
                    dims: vec![8, 128, 128],
                },
            ];
            30
        ];
        let bf16_hybrid =
            CacheLayout::hybrid(128, 12, 2, 256, PrefixCacheDtype::BFloat16, &bf16_state)
                .expect("bf16 hybrid layout");
        assert!(!bf16_hybrid.state_may_poison_attention());
    }

    /// A hybrid cache of ten attention layers and thirty recurrent ones lays one state of every
    /// recurrent layer over the cells of one block of the pool: the fewest units whose twenty
    /// runs of cells (two planes of ten columns) hold every field whole, no two fields sharing a
    /// cell, and a unit of the pool stays a dense cache's.
    #[test]
    fn a_hybrid_cache_lays_each_state_field_over_cells_of_one_block() -> Result<()> {
        let state = state();
        let layout = CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state)?;

        // A key plane is 64 tokens of two 256-wide BF16 heads: 64 KiB.
        assert_eq!(layout.plane_bytes, 64 << 10);
        assert_eq!(layout.columns, 10);
        assert_eq!(layout.groups.len(), 2);
        assert_eq!(layout.state_group(), Some(1));
        assert_eq!(layout.attention_groups(), 1);

        // A matrix takes thirty-two cells, so a run holds two of them at 64 units and one at
        // fewer: thirty matrices over twenty runs need 64 units, which leave room for every
        // window.
        assert_eq!(layout.state_units(), 64);
        assert_eq!(layout.groups[1].units_per_page, 64);
        let mut taken = std::collections::BTreeSet::new();
        for (layer, fields) in layout.state.iter().enumerate() {
            for (cells, field) in fields.iter().zip(&state[layer]) {
                assert_eq!(cells.bytes, field.bytes()?);
                let needed = cells.bytes.div_ceil(layout.plane_bytes) as u32;
                assert!(cells.unit + needed <= 64, "{cells:?}");
                for unit in cells.unit..cells.unit + needed {
                    assert!(taken.insert((cells.field, cells.column, unit)), "{cells:?}");
                }
            }
        }

        // A unit of the pool is a dense cache's: its keys and values.
        let dense = CacheLayout::dense(64, 10, 2, 256, PrefixCacheDtype::BFloat16);
        assert_eq!(layout.unit_bytes, dense.unit_bytes);
        assert_eq!(layout.split_bytes(), 2 * 10 * layout.plane_bytes);
        assert_eq!(dense.state_units(), 0);
        Ok(())
    }

    /// A secondary appended context of one layer lies over eight of a unit's ten columns: its
    /// pages hold 512 tokens in one unit, before the state group, and leave the cache's columns
    /// and units as they were.
    #[test]
    fn a_spanned_appended_group_lies_over_the_columns_of_one_unit() -> Result<()> {
        let hybrid = || CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state());
        let unit_bytes = hybrid()?.unit_bytes;

        let added = hybrid()?.with_appended("mtp", 1, 2, 256, 0)?;
        assert_eq!(added.columns, 10);
        assert_eq!(added.unit_bytes, unit_bytes);
        assert_eq!(added.attention_groups(), 2);
        assert_eq!(added.state_group(), Some(2));
        assert_eq!(added.group_span(&added.groups[1]), 8);

        let mtp = &added.groups[1];
        assert_eq!((mtp.block_size, mtp.units_per_page), (512, 1));
        assert_eq!(mtp.layer_ids, vec![40]);

        // Two layers lie over four columns each; more layers than columns lie over none.
        let two = hybrid()?.with_appended("mtp", 2, 2, 256, 0)?;
        assert_eq!(two.group_span(&two.groups[1]), 4);
        assert!(hybrid()?.with_appended("mtp", 11, 2, 256, 0).is_err());
        // Secondary appended contexts store the heads the cache's planes hold.
        assert!(hybrid()?.with_appended("mtp", 1, 4, 256, 0).is_err());
        Ok(())
    }

    /// A dense cache has one column per layer, and a unit spans every column: each column's key
    /// and value plane and its two flags.
    #[test]
    fn a_dense_cache_spans_every_column_in_its_unit() -> Result<()> {
        let (layers, block_size, kv_heads, head_dim) = (48, 16, 4, 128);
        let layout = CacheLayout::dense(
            block_size,
            layers,
            kv_heads,
            head_dim,
            PrefixCacheDtype::BFloat16,
        )
        .validated()?;

        let plane = u64::from(kv_heads) * u64::from(head_dim) * 2 * u64::from(block_size);
        assert_eq!(layout.columns, layers);
        assert_eq!(layout.plane_bytes, plane);
        assert_eq!(layout.unit_bytes, u64::from(layers) * (2 * plane + 2));

        // An FP8 cache stores one byte per element and one F32 scale per plane.
        let fp8 = CacheLayout::dense(
            block_size,
            layers,
            kv_heads,
            head_dim,
            PrefixCacheDtype::Float8E4m3Fn,
        )
        .validated()?;
        assert_eq!(fp8.plane_bytes, plane / 2);
        assert_eq!(fp8.unit_bytes, u64::from(layers) * (plane + 2 + 8));
        Ok(())
    }

    /// Index keys of 128 elements per four tokens, as a model's cache shape states them.
    const KEYS: IndexKeys = IndexKeys {
        width: 128,
        ratio: 4,
    };

    /// A cache whose layers keep index keys holds one more plane per cell: sixteen keys of 128
    /// BF16 elements for a page of 64 tokens, whatever the cache stores its keys and values in,
    /// and nothing else of the layout moves.
    #[test]
    fn index_keys_add_one_plane_to_every_cell() -> Result<()> {
        let dense = |dtype| CacheLayout::dense(64, 10, 2, 256, dtype);
        let index_plane = 16 * 128 * 2;

        for dtype in [PrefixCacheDtype::BFloat16, PrefixCacheDtype::Float8E4m3Fn] {
            let without = dense(dtype).validated()?;
            assert_eq!(without.index_bytes(), 0);
            assert_eq!(without.groups[0].index_keys, None);

            let keyed = dense(dtype).with_index_keys(KEYS)?;
            assert_eq!(keyed.index_bytes(), index_plane);
            assert_eq!(keyed.groups[0].index_keys, Some(KEYS));
            assert_eq!(keyed.unit_bytes, without.unit_bytes + 10 * index_plane);
            assert_eq!(
                keyed.split_bytes(),
                10 * (2 * keyed.plane_bytes + index_plane)
            );
            assert_eq!(
                keyed.unit_bytes - keyed.split_bytes(),
                without.unit_bytes - without.split_bytes()
            );
            assert_eq!(
                (keyed.columns, keyed.plane_bytes, keyed.quantized),
                (without.columns, without.plane_bytes, without.quantized)
            );
        }

        // The state group's blocks hold states alone, over the cells they had.
        let state = state();
        let hybrid = CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state)?;
        let keyed = hybrid.clone().with_index_keys(KEYS)?;
        assert_eq!(keyed.unit_bytes, hybrid.unit_bytes + 10 * index_plane);
        assert_eq!(keyed.groups[1].index_keys, None);
        assert_eq!(keyed.state, hybrid.state);
        assert_eq!(keyed.token_units(640), hybrid.token_units(640));
        assert_eq!(keyed.state_units(), hybrid.state_units());
        Ok(())
    }

    /// A spanned appended group keeps the index keys of the cache's cells, whichever of the
    /// appended group and the index keys the layout gains first.
    #[test]
    fn a_spanned_appended_group_keeps_the_index_keys_of_its_cells() -> Result<()> {
        let hybrid = || CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state());

        let keyed_first = hybrid()?
            .with_index_keys(KEYS)?
            .with_appended("mtp", 1, 2, 256, 0)?;
        let appended_first = hybrid()?
            .with_appended("mtp", 1, 2, 256, 0)?
            .with_index_keys(KEYS)?;
        assert_eq!(keyed_first, appended_first);

        let mtp = &keyed_first.groups[1];
        assert!(mtp.attention());
        assert_eq!(mtp.index_keys, Some(KEYS));
        assert_eq!(
            keyed_first.unit_bytes,
            hybrid()?.with_index_keys(KEYS)?.unit_bytes
        );
        Ok(())
    }

    /// Index keys are whole groups of a page's tokens, stated once.
    #[test]
    fn index_keys_a_page_does_not_hold_are_refused() -> Result<()> {
        let dense = |dtype| CacheLayout::dense(64, 4, 2, 128, dtype);
        let bf16 = || dense(PrefixCacheDtype::BFloat16);
        let keys = |width, ratio| IndexKeys { width, ratio };

        // Five tokens a key do not divide a page of 64, and a key has elements.
        assert!(bf16().with_index_keys(keys(128, 5)).is_err());
        assert!(bf16().with_index_keys(keys(128, 0)).is_err());
        assert!(bf16().with_index_keys(keys(0, 4)).is_err());
        assert!(bf16().with_index_keys(KEYS)?.with_index_keys(KEYS).is_err());
        Ok(())
    }

    /// The layout's own fields are checked against its groups.
    #[test]
    fn a_layout_whose_fields_disagree_is_refused() {
        let dense = || CacheLayout::dense(16, 4, 2, 8, PrefixCacheDtype::BFloat16);
        assert!(dense().validated().is_ok());

        let mut columns = dense();
        columns.columns = 3;
        assert!(columns.validated().is_err());

        let mut heads = dense();
        heads.groups[0].kv_head_offset = 1;
        assert!(heads.validated().is_err());

        let mut units = dense();
        units.groups[0].units_per_page = 0;
        assert!(units.validated().is_err());

        let mut ids = dense();
        ids.groups[0].layer_ids.pop();
        assert!(ids.validated().is_err());

        let mut small = dense();
        small.unit_bytes = small.plane_bytes;
        assert!(small.validated().is_err());

        let mut none = dense();
        none.groups.clear();
        assert!(none.validated().is_err());
    }

    /// A token capacity takes whole pages of every attention group (including spanned appended
    /// contexts), and nothing of the state region.
    #[test]
    fn a_token_capacity_counts_the_attention_pages_alone() -> Result<()> {
        let layout = CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state())?
            .with_appended("mtp", 1, 2, 256, 0)?;

        // 640 tokens are 10 primary pages (64 tokens each) plus 1 spanned mtp page (512 tokens).
        assert_eq!(layout.token_units(640), 11);
        assert_eq!(layout.token_units(700), 11);
        Ok(())
    }

    /// A state block too short for the cells its fields lie over is refused.
    #[test]
    fn a_state_block_holds_the_cells_of_every_field() -> Result<()> {
        let mut layout = CacheLayout::hybrid(64, 10, 2, 256, PrefixCacheDtype::BFloat16, &state())?;
        layout.groups[1].units_per_page = 32;
        assert!(layout.validated().is_err());
        Ok(())
    }
}
