//! The cache's planes: the device storage of the unit pool and its unit-level resets and copies.
//!
//! Each field (keys, values) owns separate storages, cell-major, a cell being one column of one
//! unit at `column · units + unit`:
//!
//! | Storage | Element | Shape |
//! | --- | --- | --- |
//! | `prefix_cache.{key,value}.values` | bytes | `[columns, units, plane_bytes]` |
//! | `prefix_cache.{key,value}.scale` (FP8 only) | F32 | `[columns, units]` |
//! | `prefix_cache.{key,value}.initialized` | U8 | `[columns, units]` |
//! | `prefix_cache.index_key.values` (index keys only) | bytes | `[columns, units, index_bytes]` |
//!
//! The names key the storages at the Storage Server, where every epoch that names the cache's
//! region and a restarted engine find them, so they stay as they are whatever this module is
//! called. Every storage of the planes is the memory of the region: the segments of the value
//! planes are keyed by the segments the region's segment table names, and the other
//! storages by the epoch of its first segment, the epoch whose ranks created the region's memory.
//! Two epochs of one layout therefore address the same cells, and the worker that is given a unit
//! resets its flags and scales before a batch writes it ([`Planes::reset_units`]).
//!
//! An attention group's page is one unit and each of its layers one column, so a layer's keys
//! are the contiguous `[units, block_size, kv_heads, head_dim]` of its column and a page id is
//! a unit id. A draft layer lies over `span` columns, so its pages are the `span · units`
//! planes of those columns. A layer's index keys are its column's cells of the index-key
//! storage in the same way, `[units, block_size / ratio, width]`, so a page's keys, values and
//! index keys are addressed by one page id.
//!
//! On a device whose cache splits ([`super::segments`]), each value storage — and the index-key
//! storage when the layout carries index keys — is segmented alike: the last segments are given
//! back ([`Planes::detach_release`]) and created again at their addresses
//! ([`Planes::prepare_restore`]). Only the flags and FP8 scales stay unsplit: one small storage
//! each that stays mapped.
//!
//! A block of the state group is units of this pool too: each field of each recurrent layer lies
//! over consecutive cells of one column of one value storage (`CacheLayout::state`), and is lent
//! as that column's cells from the field's first unit on ([`Planes::state_views`]).

use std::sync::Arc;

use platform::{CopyBatch, DeviceId, Protection, SourceOrder, Stream, memset_2d_d8, memset_2d_d32};
use tensor::{DType, Tensor};

use super::Blocks;
use super::layout::{CacheLayout, GroupLayout};
use super::segments::{self, PlaneSegment};
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::exclusive::{ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig};
use crate::memory::lend;

/// The storages' names, which a handoff between replicas reads a rank's fields by
/// (`storage::protocol::planes`): the value storages, keys then values; their initialization
/// flags; their FP8 scales; and the index keys.
use ::storage::protocol::planes::{FLAGS, INDEX_KEYS, SCALES, VALUES};

/// The neutral FP8 scale, `1.0f32`, as the bits a 32-bit fill writes: what every scale of a new
/// unit of the planes holds.
pub(super) const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// The consecutive runs of `units`, as `(first, count)` in ascending order, each unit once.
pub(crate) fn unit_runs(units: &[u32]) -> Vec<(u32, u32)> {
    let mut units = units.to_vec();
    units.sort_unstable();
    units.dedup();

    let mut runs: Vec<(u32, u32)> = Vec::new();
    for unit in units {
        match runs.last_mut() {
            Some((first, count)) if *first + *count == unit => *count += 1,
            _ => runs.push((unit, 1)),
        }
    }
    runs
}

/// One plane of a split storage set: its Storage Server name and column-major segment parts.
#[derive(Clone)]
pub(super) struct SplitPlane {
    /// The storage name (keys, values, or index keys).
    name: String,
    /// Column-major parts: the part of segment `k` that column `c` holds is
    /// `c · segments.len() + k`, with `length == segment.units * unit_bytes`.
    parts: Vec<SegmentPart>,
}

/// The segments of a split storage set (a device cache's value planes and, when present, its
/// index-key plane) and which of them are mapped.
pub(super) struct Segments {
    /// The segments in unit order.
    segments: Vec<crate::memory::pool::info::CacheSegment>,
    /// The first segment given back; the segment count while none is.
    released_from: u32,
    /// The columns each plane's `parts` is laid out by: the cache's columns.
    columns: u32,
    /// The split planes in the order their storages are kept: keys, values, and optionally index
    /// keys.
    planes: Vec<SplitPlane>,
}

impl Segments {
    fn count(&self) -> u32 {
        self.segments.len() as u32
    }

    /// The first unit of segment `index`.
    fn first_unit(&self, index: u32) -> u32 {
        self.segments
            .iter()
            .take(index as usize)
            .map(|segment| segment.units)
            .sum()
    }

    /// The units of `segments`, ascending segment indices, as runs `(first unit, units)`: the
    /// segments that lie back to back join one run, so a cache of many segments resets what it
    /// created with a fill per run rather than per segment.
    fn unit_runs(&self, segments: &[u32]) -> Vec<(u32, u32)> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let (mut next, mut first) = (0, 0);

        for &index in segments {
            // The first unit of segment `index`, summed on from the last segment visited.
            for segment in &self.segments[next as usize..index as usize] {
                first += segment.units;
            }
            let units = self.segments[index as usize].units;
            next = index + 1;

            match runs.last_mut() {
                Some((start, count)) if *start + *count == first => *count += units,
                _ => runs.push((first, units)),
            }
            first += units;
        }
        runs
    }

    /// The total bytes the parts of the segments given back take across every split plane.
    pub(super) fn released_bytes(&self) -> u64 {
        let indices = self.parts_of(self.released_from..self.count());
        self.planes
            .iter()
            .map(|plane| {
                indices
                    .iter()
                    .map(|&part| plane.parts[part].length as u64)
                    .sum::<u64>()
            })
            .sum()
    }

    /// The parts of segments `range`, every column's.
    fn parts_of(&self, range: std::ops::Range<u32>) -> Vec<usize> {
        let count = self.count();

        (0..self.columns)
            .flat_map(|column| {
                range
                    .clone()
                    .map(move |segment| (column * count + segment) as usize)
            })
            .collect()
    }
}

/// The storages of a cache on a device.
struct DevicePlanes {
    device: DeviceId,
    /// Other local devices that address the planes: readers there copy pages directly.
    peers: Vec<DeviceId>,
    values: [Arc<Storage>; 2],
    initialized: [Arc<Storage>; 2],
    /// The per-plane scales of an FP8 cache.
    scales: Option<[Arc<Storage>; 2]>,
    /// The index-key planes of a cache whose layers keep index keys.
    index_keys: Option<Arc<Storage>>,
    /// The segments of the value planes, when the cache splits into them.
    segments: Option<Segments>,
    /// Per-unit V1 writability flag (`true` = private/writable, `false` = shared/read-only).
    /// A segmented plane flips a VMM segment to `Protection::ReadOnly` whenever every unit in
    /// that segment is shared, and restores `Protection::ReadWrite` before any unit in the
    /// segment is allocated or reset as private.
    unit_private: Vec<bool>,
    /// Starting unit index of each segment (`len == segment_count`), for `O(log S)` unit lookup.
    segment_starts: Vec<u32>,
    /// Number of private (`unit_private == true`) units currently in each segment.
    segment_private_count: Vec<u32>,
    /// Current hardware protection applied to each mapped segment (`true` = ReadOnly).
    segment_readonly: Vec<bool>,
    /// Mapped segments whose `segment_private_count` reached zero during active work and await a
    /// settled idle/control boundary to apply `Protection::ReadOnly` without draining `queue_depth`.
    pending_readonly: Vec<bool>,
    /// Fast-path flag indicating whether any entry in `pending_readonly` is set.
    has_pending_readonly: bool,
    /// Where the Storage Server retains every unit's bytes, run by run.
    runs: Vec<crate::memory::pool::info::CachePlaneRun>,
}

impl DevicePlanes {
    /// Iterates every segmented storage in `Segments::planes` order: keys, values, and (when
    /// present on a split cache) index keys.
    fn split_storages(&self) -> impl Iterator<Item = &Arc<Storage>> {
        self.values.iter().chain(self.index_keys.as_ref())
    }
}

/// The unit pool's storage: on one device, or none for a cache that holds no device, whose
/// tensors are meta tensors.
pub(crate) struct Planes {
    layout: Arc<CacheLayout>,
    units: u32,
    device: Option<DevicePlanes>,
}

impl Planes {
    /// Planes of `units` units that hold no storage: every tensor is a meta tensor.
    pub(crate) fn meta(layout: Arc<CacheLayout>, units: u32) -> Result<Self> {
        check(&layout, units)?;

        Ok(Self {
            layout,
            units,
            device: None,
        })
    }

    /// Takes the planes of `units` units (the padding unit included) on `device` from `owner`,
    /// addressed by `device` and each of `peers`, the value planes in `parts` segments when the
    /// cache splits, and resets what was created
    /// for this rank on `stream`, which is synchronized before returning: values, flags and index
    /// keys zero, scales one.
    ///
    /// Planes that exist keep their contents, which are finite whatever they hold: another
    /// epoch that names the region serves from them, a restarted engine reads the pages its
    /// predecessor published, and every unit is reset for its next owner. Every storage is
    /// keyed by the region's memory (module documentation): the storages that are not split by
    /// the epoch of the first of `parts`, and by the rank's own epoch when the planes do not
    /// split.
    ///
    /// # Errors
    ///
    /// When the segments do not hold `units` units, the segments of one plane are not given
    /// back from one segment on in every column, `owner` refuses a storage, or a reset fails.
    pub(crate) fn open(
        layout: Arc<CacheLayout>,
        units: u32,
        parts: Option<&[PlaneSegment]>,
        (device, peers): (DeviceId, &[DeviceId]),
        owner: &dyn ExclusiveStorage,
        stream: &Stream,
    ) -> Result<Self> {
        check(&layout, units)?;
        if parts.is_some_and(|parts| segments::units(parts) != units) {
            return Err(Error::Invalid(
                "a cache's segments do not hold its units".into(),
            ));
        }

        let peers = peers.to_vec();
        let cells = layout.columns as usize * units as usize;
        let plane_bytes = cells * layout.plane_bytes as usize;
        let index_bytes = cells * layout.index_bytes() as usize;

        // The epoch whose ranks created the region's memory: that of its first segment, which
        // holds unit 0. A segment given back and created again keeps its identity, so the epoch
        // stays the same for the region's life.
        let epoch = parts
            .and_then(|parts| parts.first())
            .map(|part| part.segment.epoch);
        let config = |name, bytes| ExclusiveConfig {
            name,
            device,
            bytes,
            access: &peers,
            epoch,
        };

        // The exclusive storages, in the order they are taken apart below: the value planes of
        // a cache that does not split, the flags, the scales, and (for an unsplit cache) the index
        // keys. A split cache takes both its value planes and its index keys in segments.
        let mut configs = Vec::new();
        if parts.is_none() {
            configs.extend(VALUES.map(|name| config(name, plane_bytes)));
        }
        configs.extend(FLAGS.map(|name| config(name, cells)));
        if layout.quantized {
            configs.extend(SCALES.map(|name| config(name, cells * 4)));
        }
        if parts.is_none() && index_bytes > 0 {
            configs.push(config(INDEX_KEYS, index_bytes));
        }

        let mut runs = Vec::new();
        for config in &configs {
            let cell_bytes = (config.bytes / cells) as u64;
            runs.extend(cell_runs(owner, config, layout.columns, units, cell_bytes)?);
        }

        let mut taken = owner.exclusive(&configs)?.into_iter();
        let mut pair = || -> Result<([Arc<Storage>; 2], bool)> {
            match (taken.next(), taken.next()) {
                (Some((key, key_created)), Some((value, value_created))) => {
                    Ok(([key, value], key_created || value_created))
                }
                _ => Err(Error::Invariant("an exclusive storage is missing".into())),
            }
        };

        // Whether the split planes are new as a whole, and the segments created beside ones that
        // exist, whose units are reset alone.
        let values_created;
        let mut created_segments: Vec<u32> = Vec::new();
        let mut segmented = None;
        let mut split_index_keys: Option<(Arc<Storage>, bool)> = None;

        let values = match parts {
            None => {
                let (values, created) = pair()?;
                values_created = created;
                values
            }
            Some(parts) => {
                let mut specs: Vec<(&str, u64)> = VALUES
                    .into_iter()
                    .map(|name| (name, layout.plane_bytes))
                    .collect();
                if index_bytes > 0 {
                    specs.push((INDEX_KEYS, layout.index_bytes()));
                }

                let (storages, segments, created) = take_split(
                    &specs,
                    (parts, layout.columns),
                    (device, &peers),
                    owner,
                    &mut runs,
                )?;
                let mut storages = storages.into_iter();
                let (Some(key), Some(value)) = (storages.next(), storages.next()) else {
                    return Err(Error::Invariant(
                        "a cache holds a key plane and a value plane".into(),
                    ));
                };
                let all_created =
                    created.len() == parts.len() && segments.released_from == parts.len() as u32;
                if index_bytes > 0 {
                    let index = storages.next().ok_or_else(|| {
                        Error::Invariant("the segmented index-key storage is missing".into())
                    })?;
                    split_index_keys = Some((index, all_created));
                }
                values_created = all_created;
                if !all_created {
                    created_segments = created;
                }
                segmented = Some(segments);
                [key, value]
            }
        };
        let (initialized, flags_created) = pair()?;
        let (scales, scales_created) = if layout.quantized {
            let (scales, created) = pair()?;
            (Some(scales), created)
        } else {
            (None, false)
        };
        let (index_keys, index_keys_created) = match split_index_keys {
            Some((storage, created)) => (Some(storage), created),
            None if index_bytes > 0 => {
                let (storage, created) = taken
                    .next()
                    .ok_or_else(|| Error::Invariant("the index-key storage is missing".into()))?;
                (Some(storage), created)
            }
            None => (None, false),
        };

        let segment_count = segmented.as_ref().map_or(0, |s| s.count() as usize);
        let mut segment_starts = Vec::with_capacity(segment_count);
        let mut segment_private_count = Vec::with_capacity(segment_count);
        if let Some(segments) = segmented.as_ref() {
            let mut cursor = 0u32;
            for info in &segments.segments {
                let end = cursor.saturating_add(info.units).min(units);
                segment_starts.push(cursor);
                segment_private_count.push(end.saturating_sub(cursor));
                cursor = end;
            }
        }
        let planes = Self {
            layout,
            units,
            device: Some(DevicePlanes {
                device,
                peers,
                values,
                initialized,
                scales,
                index_keys,
                segments: segmented,
                unit_private: vec![true; units as usize],
                segment_starts,
                segment_private_count,
                segment_readonly: vec![false; segment_count],
                pending_readonly: vec![false; segment_count],
                has_pending_readonly: false,
                runs,
            }),
        };
        let held = planes.device()?;

        for field in 0..2 {
            // SAFETY: each fill spans exactly one storage this value owns, whose segments are
            // all mapped when its values were created as a whole; the stream is drained below.
            unsafe {
                if values_created {
                    fill(stream, held.values[field].address(), 0, 1, plane_bytes)?;
                }
                if flags_created {
                    fill(stream, held.initialized[field].address(), 0, 1, cells)?;
                }
                if let Some(scales) = &held.scales
                    && scales_created
                {
                    fill(stream, scales[field].address(), UNIT_SCALE, 4, cells)?;
                }
            }
        }
        if let Some(storage) = &held.index_keys
            && index_keys_created
        {
            // SAFETY: the fill spans exactly the storage, which this value owns.
            unsafe { fill(stream, storage.address(), 0, 1, index_bytes) }?;
        }
        if let Some(segments) = &held.segments {
            for (first, count) in segments.unit_runs(&created_segments) {
                planes.reset_units(first, count, true, stream)?;
            }
        }
        stream.synchronize()?;

        Ok(planes)
    }

    /// The device side, or the refusal of planes that hold no device.
    fn device(&self) -> Result<&DevicePlanes> {
        self.device.as_ref().ok_or(Error::State(
            "the cache holds no device: its planes have no storage",
        ))
    }

    /// The device the planes are on; `None` for planes that hold none.
    pub(crate) fn device_id(&self) -> Option<DeviceId> {
        self.device.as_ref().map(|device| device.device)
    }

    /// Where the Storage Server retains every unit's bytes, run by run; empty for planes local
    /// to the process and for planes that hold no device.
    pub(crate) fn runs(&self) -> &[crate::memory::pool::info::CachePlaneRun] {
        self.device
            .as_ref()
            .map_or(&[], |device| device.runs.as_slice())
    }

    /// The segments the value planes are made of, in unit order; `None` for planes that are
    /// not split.
    pub(crate) fn segments(&self) -> Option<&[crate::memory::pool::info::CacheSegment]> {
        let segments = self.device.as_ref()?.segments.as_ref()?;
        Some(&segments.segments)
    }

    /// The segments the planes hold, `[0, held)`; zero for planes that are not split.
    pub(crate) fn held_segments(&self) -> u32 {
        self.device
            .as_ref()
            .and_then(|device| device.segments.as_ref())
            .map_or(0, |segments| segments.released_from)
    }

    /// The device bytes one unit of the split planes holds over every column
    /// ([`CacheLayout::split_bytes`]): what a segment gives back per unit across the value planes
    /// and (when present) the index-key plane, which the flags and scales are no part of.
    pub(crate) fn unit_bytes(&self) -> u64 {
        self.layout.split_bytes()
    }

    /// The bytes the planes map on the device: the split planes' mapped segments (values and, when
    /// present, index keys), the flags, and the scales. A sleeping rank's segments are not in it.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        let Some(device) = &self.device else {
            return 0;
        };
        let bytes = |storages: &[Arc<Storage>]| -> u64 {
            storages.iter().map(|storage| storage.bytes() as u64).sum()
        };

        // A segment is given back from every split storage (the value planes and, when present,
        // the index-key plane), while each storage keeps its reserved virtual length.
        let released = device.segments.as_ref().map_or(0, Segments::released_bytes);
        let split_bytes = bytes(&device.values) + bytes(device.index_keys.as_slice());

        split_bytes.saturating_sub(released)
            + bytes(&device.initialized)
            + device.scales.as_ref().map_or(0, |scales| bytes(scales))
    }

    fn cell(&self, column: u32, unit: u32) -> u64 {
        u64::from(column) * u64::from(self.units) + u64::from(unit)
    }

    /// Refuses a unit outside the pool.
    pub(crate) fn require_unit(&self, unit: u32) -> Result<()> {
        if unit >= self.units {
            return Err(Error::Invalid(format!(
                "cache unit {unit} is outside the pool of {} units",
                self.units
            )));
        }
        Ok(())
    }

    /// The tensor of `shape` elements of `dtype` whose first element lies `offset` bytes into
    /// `storage` of the device side, or the meta tensor of that shape.
    fn tensor(
        &self,
        storage: impl FnOnce(&DevicePlanes) -> &Arc<Storage>,
        offset: u64,
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        match &self.device {
            // SAFETY: the planes own the storage for as long as they live, and the holder of a
            // cache keeps it for as long as tensors over it and work issued on them exist; a
            // window over segments given back is addressed by no unit the engine allocates.
            Some(device) => unsafe { storage(device).external(offset as usize, shape, dtype) },
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape, dtype, None) },
        }
    }

    /// The scales of `field` from cell `cell` on, as `shape` F32 elements; `None` for a dense
    /// cache, which stores none.
    fn scales(&self, field: usize, cell: u64, shape: &[usize]) -> Result<Option<Tensor>> {
        if !self.layout.quantized {
            return Ok(None);
        }

        let scales = match &self.device {
            Some(device) => {
                let scales = device.scales.as_ref().ok_or_else(|| {
                    Error::Invariant("an FP8 cache holds no scale storage".into())
                })?;

                // SAFETY: as in `Self::tensor`: the planes own the storage.
                unsafe { scales[field].external((cell * 4) as usize, shape, DType::F32) }?
            }
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, shape, DType::F32, None) }?,
        };
        Ok(Some(scales))
    }

    /// The attention group `group` as a forward is lent it ([`Blocks`]): each layer over `span`
    /// columns of every unit, `[layers, span · units, block_size / span, kv_heads, head_dim]`
    /// keys and values, the flags and scales of the same cells as `[layers, span · units, 1, 1,
    /// 1]`, and the index keys of a group that keeps them as `[layers, span · units, (block_size /
    /// span) / ratio, width]`, with `tables`, their `writable` bits and `workspace` as the
    /// caller lends them.
    pub(crate) fn blocks(
        &self,
        group: &GroupLayout,
        (tables, writable): (Tensor, Tensor),
        workspace: Tensor,
    ) -> Result<Blocks> {
        let span = self.layout.group_span(group);
        let tokens = group.block_size / span;
        if group.layers.len() as u32 * span > self.layout.columns {
            return Err(Error::Invalid(format!(
                "a cache group of {} layers over {span} columns each in units of {} columns",
                group.layers.len(),
                self.layout.columns
            )));
        }

        self.column_blocks(group, span, tokens, (tables, writable, workspace))
    }

    /// The state group's fields as a forward is lent them: per recurrent layer, per field of
    /// `fields` (the layout's [`CacheLayout::state`] order), the cells of the field's column of
    /// its value storage from the field's unit on, as `[frames, frame_elements]` of the field's
    /// element type, `frame_elements` being a plane's elements. A block whose first unit is `b`
    /// holds its state of the field from element `b · frame_elements` on, so a kernel addresses
    /// it by the block's id and a block stride of one plane, and the view ends with the column.
    ///
    /// # Errors
    ///
    /// Fields that are not the layout's, an element type that does not divide a plane, or a
    /// view the device's storage refuses.
    pub(crate) fn state_views(
        &self,
        fields: &[Vec<crate::memory::context::StateField>],
    ) -> Result<Vec<Vec<Tensor>>> {
        state_views(
            &self.layout,
            fields,
            self.units,
            |field, offset, shape, dtype| {
                self.tensor(|device| &device.values[field], offset, &shape, dtype)
            },
        )
    }

    /// `group`'s layers, each over `span` consecutive columns from the first, as blocks of
    /// `tokens` positions: the columns' cells lie contiguously in each storage, layer after
    /// layer.
    fn column_blocks(
        &self,
        group: &GroupLayout,
        span: u32,
        tokens: u32,
        (tables, writable, workspace): (Tensor, Tensor, Tensor),
    ) -> Result<Blocks> {
        if u64::from(tokens) * group.row_bytes() != self.layout.plane_bytes {
            return Err(Error::Invariant(format!(
                "a page of {tokens} tokens of {} bytes does not fill a plane of {} bytes",
                group.row_bytes(),
                self.layout.plane_bytes
            )));
        }

        let layers = group.layers.len();
        let blocks = span as usize * self.units as usize;
        let values = [
            layers,
            blocks,
            tokens as usize,
            group.num_kv_heads as usize,
            group.head_dim as usize,
        ];
        let cells = [layers, blocks, 1, 1, 1];

        let value =
            |field: usize| self.tensor(|device| &device.values[field], 0, &values, group.dtype);
        let flags =
            |field: usize| self.tensor(|device| &device.initialized[field], 0, &cells, DType::U8);
        let scales = match (self.scales(0, 0, &cells)?, self.scales(1, 0, &cells)?) {
            (Some(key), Some(value)) => Some([key, value]),
            _ => None,
        };
        let index_keys = self
            .layout
            .index_shape(group, blocks, tokens)?
            .map(|[blocks, groups, width]| {
                self.index_keys_of(group, &[layers, blocks, groups, width])
            })
            .transpose()?;

        Ok(Blocks {
            tables,
            writable,
            block_size: tokens,
            planes: [value(0)?, value(1)?],
            flags: [flags(0)?, flags(1)?],
            scales,
            index_keys,
            workspace,
        })
    }

    /// The index-key storage from its first cell on, as `dims` in `group`'s compute type.
    fn index_keys_of(&self, group: &GroupLayout, dims: &[usize]) -> Result<Tensor> {
        let dtype = group.compute_dtype;
        match &self.device {
            Some(device) => {
                let storage = device.index_keys.as_ref().ok_or_else(|| {
                    Error::Invariant(
                        "a cache that keeps index keys holds no storage of them".into(),
                    )
                })?;

                // SAFETY: as in `Self::tensor`: the planes own the storage, and the layers' keys
                // are its cells from the first.
                unsafe { storage.external(0, dims, dtype) }
            }
            // SAFETY: a meta tensor has no data and its address is never read.
            None => unsafe { lend(0, dims, dtype, None) },
        }
    }

    /// The address of the plane of `field` in `column` of `unit`.
    pub(crate) fn plane_address(&self, field: usize, column: u32, unit: u32) -> Result<u64> {
        self.require_unit(unit)?;
        let device = self.device()?;
        Ok(device.values[field].address() + self.cell(column, unit) * self.layout.plane_bytes)
    }

    /// The address of the FP8 scale of `field` in `column` of `unit`.
    pub(crate) fn scale_address(&self, field: usize, column: u32, unit: u32) -> Result<u64> {
        self.require_unit(unit)?;
        let scales = self
            .device()?
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("a dense cache's planes carry no scales".into()))?;
        Ok(scales[field].address() + self.cell(column, unit) * 4)
    }

    /// The address of the index-key plane in `column` of `unit`.
    pub(crate) fn index_address(&self, column: u32, unit: u32) -> Result<u64> {
        self.require_unit(unit)?;
        let storage = self
            .device()?
            .index_keys
            .as_ref()
            .ok_or_else(|| Error::Invalid("the cache's planes carry no index keys".into()))?;
        Ok(storage.address() + self.cell(column, unit) * self.layout.index_bytes())
    }

    /// The address of the initialization flag of `field` in `column` of `unit`.
    pub(crate) fn flag_address(&self, field: usize, column: u32, unit: u32) -> Result<u64> {
        self.require_unit(unit)?;
        Ok(self.device()?.initialized[field].address() + self.cell(column, unit))
    }

    /// Updates V1 device memory protection for each unit run `(first, count)`:
    /// - `private == true` marks those units writable and ensures any VMM segment covering them
    ///   is mapped `Protection::ReadWrite` before a batch resets or writes them.
    /// - `private == false` marks those units shared; whenever every unit in a mapped VMM segment
    ///   is shared, that segment is flipped in place to `Protection::ReadOnly` via `cuMemSetAccess`
    ///   so any rogue device write faults without modifying shared bytes.
    pub(crate) fn set_units_private(&mut self, runs: &[(u32, u32)], private: bool) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        let ordered: Vec<(u32, u32, bool)> = runs
            .iter()
            .map(|&(first, count)| (first, count, private))
            .collect();
        self.apply_unit_protections(&ordered, !private)
    }

    /// Reports whether applying ordered `(first, count, private)` transitions requires upgrading
    /// at least one currently `ReadOnly` mapped segment back to `ReadWrite` via `cuMemSetAccess`,
    /// so the caller must drain in-flight device work before mutating GPU page-table entries.
    ///
    /// Runs in `O(transitions)` with zero allocation on the common path where no touched segment
    /// is currently `ReadOnly`.
    pub(crate) fn needs_writable_protections(&self, transitions: &[(u32, u32, bool)]) -> bool {
        let Some(device) = self.device.as_ref() else {
            return false;
        };
        let Some(segments) = device.segments.as_ref() else {
            return false;
        };
        segment_needs_writable(
            &device.unit_private,
            &device.segment_starts,
            &device.segment_readonly,
            segments.released_from as usize,
            transitions,
        )
    }

    /// Applies ordered `(first, count, private)` writability transitions to `unit_private` in
    /// `O(units_in_transitions)`.
    ///
    /// Any currently `ReadOnly` mapped segment that gains a private unit is immediately upgraded
    /// to `Protection::ReadWrite` (caller must have settled in-flight work if
    /// [`Self::needs_writable_protections`] returned `true`). Mapped segments whose private count
    /// drops to zero are marked in `pending_readonly` and downgraded to `Protection::ReadOnly`
    /// immediately when `apply_readonly` is `true`, or deferred until
    /// [`Self::flush_readonly_protections`] at a settled boundary so active pipelined decode does
    /// not drain `queue_depth = 2`.
    pub(crate) fn apply_unit_protections(
        &mut self,
        transitions: &[(u32, u32, bool)],
        apply_readonly: bool,
    ) -> Result<()> {
        if transitions.is_empty() {
            if apply_readonly {
                self.flush_readonly_protections()?;
            }
            return Ok(());
        }
        let Some(device) = self.device.as_mut() else {
            return Ok(());
        };
        let total = device.unit_private.len();
        let Some(segments) = device.segments.as_ref() else {
            for &(first, count, private) in transitions {
                let start = first as usize;
                let end = start.saturating_add(count as usize).min(total);
                device.unit_private[start..end].fill(private);
            }
            return Ok(());
        };
        let seg_count = segments.count() as usize;
        let held = segments.released_from as usize;
        let mut touched: Vec<usize> = Vec::new();
        for &(first, count, private) in transitions {
            let start = first as usize;
            let end = start.saturating_add(count as usize).min(total);
            if start >= end {
                continue;
            }
            let mut unit = start;
            let mut seg = segment_of(&device.segment_starts, unit);
            while unit < end && seg < seg_count {
                let seg_end = device
                    .segment_starts
                    .get(seg + 1)
                    .map_or(total, |&s| s as usize)
                    .min(total);
                let run_end = end.min(seg_end);
                let mut delta: i64 = 0;
                for slot in &mut device.unit_private[unit..run_end] {
                    if *slot != private {
                        *slot = private;
                        delta += if private { 1 } else { -1 };
                    }
                }
                if delta != 0 {
                    let count_ref = &mut device.segment_private_count[seg];
                    if delta > 0 {
                        *count_ref = count_ref.saturating_add(delta as u32);
                    } else {
                        *count_ref = count_ref.saturating_sub((-delta) as u32);
                    }
                    if seg < held && !touched.contains(&seg) {
                        touched.push(seg);
                    }
                }
                unit = run_end;
                seg += 1;
            }
        }
        for seg in touched {
            if device.segment_private_count[seg] > 0 {
                device.pending_readonly[seg] = false;
                if device.segment_readonly[seg] {
                    tracing::debug!(
                        seg,
                        want_readonly = false,
                        "V1 segment protection transition"
                    );
                    for col in 0..segments.columns as usize {
                        let part_index = col * seg_count + seg;
                        for storage in device.split_storages() {
                            storage.protect_segment(part_index, Protection::ReadWrite)?;
                        }
                    }
                    device.segment_readonly[seg] = false;
                }
            } else if !device.segment_readonly[seg] {
                device.pending_readonly[seg] = true;
                device.has_pending_readonly = true;
            }
        }
        if apply_readonly {
            self.flush_readonly_protections()?;
        }
        Ok(())
    }

    /// Downgrades every mapped segment marked in `pending_readonly` whose `segment_private_count`
    /// is still zero to `Protection::ReadOnly` via `cuMemSetAccess`. Caller must ensure no device
    /// kernel is accessing these segments (e.g. worker is settled/idle).
    pub(crate) fn flush_readonly_protections(&mut self) -> Result<()> {
        let Some(device) = self.device.as_mut() else {
            return Ok(());
        };
        if !device.has_pending_readonly {
            return Ok(());
        }
        let Some(segments) = device.segments.as_ref() else {
            device.has_pending_readonly = false;
            return Ok(());
        };
        let seg_count = segments.count() as usize;
        let held = segments.released_from as usize;
        for seg in 0..held.min(seg_count) {
            if !device.pending_readonly[seg] {
                continue;
            }
            device.pending_readonly[seg] = false;
            if !device.segment_readonly[seg] && device.segment_private_count[seg] == 0 {
                tracing::debug!(seg, want_readonly = true, "V1 segment protection transition");
                for col in 0..segments.columns as usize {
                    let part_index = col * seg_count + seg;
                    for storage in device.split_storages() {
                        storage.protect_segment(part_index, Protection::ReadOnly)?;
                    }
                }
                device.segment_readonly[seg] = true;
            }
        }
        device.has_pending_readonly = false;
        Ok(())
    }

    /// Resets units `[first, first + count)` of every column with fills issued on `stream`:
    /// flags zero, scales one, and the value and index-key planes zero when `values`. When
    /// `values` is false (ordinary unit allocation), the values and index keys stay as they are:
    /// a unit's next owner writes them before readers consult them.
    ///
    /// The split planes are filled with one fill per mapped extent: a column's units are
    /// consecutive and mapped, while the columns of a split cache lie apart by the segments given
    /// back from each column's tail, which a fill's range may not span although no row touches
    /// them. The split planes are reset only where units are created or restored, so their fills
    /// are rare; the flags and scales, reset with every allocation, are storages that never split
    /// and take one strided fill each.
    pub(crate) fn reset_units(
        &self,
        first: u32,
        count: u32,
        values: bool,
        stream: &Stream,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.require_unit(first + count - 1)?;
        let device = self.device()?;
        reset_device_units(
            &device.values,
            &device.initialized,
            device.scales.as_ref(),
            device
                .index_keys
                .as_ref()
                .map(|storage| (storage, self.layout.index_bytes())),
            (self.layout.columns, self.units, self.layout.plane_bytes),
            (first, count),
            values,
            stream,
        )
    }

    /// Raises both fields' initialization flags of `units` in every column on `stream`: the
    /// units' values and scales are in place and a reader may use them.
    pub(crate) fn mark_initialized(&self, units: &[u32], stream: &Stream) -> Result<()> {
        let device = self.device()?;
        let columns = self.layout.columns as usize;

        for (first, count) in unit_runs(units) {
            self.require_unit(first + count - 1)?;

            for initialized in &device.initialized {
                // SAFETY: the rows lie inside the flag storage this value owns, and the caller
                // orders the fill behind the copies that filled the units.
                unsafe {
                    fill_rows(
                        stream,
                        initialized.address() + u64::from(first),
                        self.units as usize,
                        1,
                        1,
                        count as usize,
                        columns,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Checks the `(source, destination)` unit copies of a block's copy: both units inside the
    /// pool, neither the padding unit, and not the same unit. A refusal names the pair and the
    /// reason.
    pub(crate) fn check_copies(&self, copies: &[(u32, u32)]) -> Result<()> {
        for &(from, to) in copies {
            self.require_unit(from)?;
            self.require_unit(to)?;

            let reason = if from == 0 {
                Some("the source is unit 0, the padding unit")
            } else if to == 0 {
                Some("the destination is unit 0, the padding unit")
            } else if from == to {
                Some("the destination is the source")
            } else {
                None
            };
            if let Some(reason) = reason {
                return Err(Error::Invalid(format!(
                    "cache unit copy {from} -> {to} is refused: {reason}"
                )));
            }
        }
        Ok(())
    }

    /// Copies whole units on `stream`, in stream order: every field a unit holds, whatever
    /// block it is part of, so a copy of an attention or a draft block is the same copy. That is
    /// the values of every column with their flags, an FP8 cache's scales and the index keys of
    /// a cache that keeps them. The copies were checked ([`Self::check_copies`]).
    pub(crate) fn copy_units(&self, copies: &[(u32, u32)], stream: &Stream) -> Result<()> {
        let device = self.device()?;
        let mut batch = CopyBatch::new(SourceOrder::Stream);

        for &(from, to) in copies {
            for column in 0..self.layout.columns {
                for field in 0..2 {
                    batch.push(
                        self.plane_address(field, column, to)?,
                        self.plane_address(field, column, from)?,
                        self.layout.plane_bytes as usize,
                    );
                    batch.push(
                        self.flag_address(field, column, to)?,
                        self.flag_address(field, column, from)?,
                        1,
                    );
                    if device.scales.is_some() {
                        batch.push(
                            self.scale_address(field, column, to)?,
                            self.scale_address(field, column, from)?,
                            4,
                        );
                    }
                }

                if device.index_keys.is_some() {
                    batch.push(
                        self.index_address(column, to)?,
                        self.index_address(column, from)?,
                        self.layout.index_bytes() as usize,
                    );
                }
            }
        }

        // SAFETY: every range is a cell of a storage this value owns. The buffer pool holds
        // the sources, which nothing writes while they are shared, and gives the destinations
        // to this copy alone until it is reported done, after the batch that runs it ended.
        unsafe { batch.submit(stream) }?;
        Ok(())
    }

    /// Copies runs of `units` units, each pair of `copies` a source's first unit and its
    /// destination's, on `stream`, in stream order: per column and plane one copy of the run's
    /// cells, which lie back to back in a column. What a state block holds is its cells' values
    /// alone (`crate::memory::pool::StateCells`), so no flag, scale or index key is copied.
    ///
    /// # Errors
    ///
    /// For a cache that holds no device, or a unit outside the pool.
    pub(crate) fn copy_runs(
        &self,
        copies: &[(u32, u32)],
        units: u32,
        stream: &Stream,
    ) -> Result<()> {
        let mut batch = CopyBatch::new(SourceOrder::Stream);
        let bytes = u64::from(units) * self.layout.plane_bytes;

        for &(from, to) in copies {
            self.require_unit(from + units - 1)?;
            self.require_unit(to + units - 1)?;
            for column in 0..self.layout.columns {
                for field in 0..2 {
                    batch.push(
                        self.plane_address(field, column, to)?,
                        self.plane_address(field, column, from)?,
                        bytes as usize,
                    );
                }
            }
        }

        // SAFETY: every range is a run of cells of a storage this value owns: a column's units
        // lie back to back. The sources are checkpoint blocks the buffer pool holds shared,
        // which nothing writes, and the destinations live blocks of the batch's own requests,
        // which the forward that follows on `stream` reads after the copy.
        unsafe { batch.submit(stream) }?;
        Ok(())
    }

    /// Marks the segments from `first` on as withdrawn and returns the unmap + Storage-Server
    /// release work so the caller can execute it off the worker thread and outside the cache lock.
    pub(crate) fn detach_release(&mut self, first: u32) -> Result<Option<SplitRelease>> {
        let Some(device) = &mut self.device else {
            return Err(Error::State(
                "the cache holds no device: it has no segment to give back",
            ));
        };
        let Some(segments) = &mut device.segments else {
            return Err(Error::Invalid(format!(
                "the cache planes of {} units are not split into segments, which is what \
                 gives storage back",
                self.units
            )));
        };

        let from = segments.released_from;
        if first >= from {
            tracing::info!(
                first,
                released_from = from,
                "no segment is left to give back: these were given back already"
            );
            return Ok(None);
        }

        let indices = segments.parts_of(first..from);
        let units = segments.first_unit(from) - segments.first_unit(first);
        segments.released_from = first;
        let planes = segments.planes.clone();
        let storages: Vec<Arc<Storage>> = device.split_storages().cloned().collect();

        Ok(Some(SplitRelease {
            device: device.device,
            peers: device.peers.clone(),
            planes,
            storages,
            indices,
            first,
            from,
            units,
        }))
    }

    /// Reconciles `segments.released_from` against the storages' actual mapped segments after a
    /// failed [`SplitRelease::run`].
    pub(crate) fn reconcile_released(&mut self) -> Result<()> {
        let Some(device) = &mut self.device else {
            return Ok(());
        };
        let Some(segments) = &mut device.segments else {
            return Ok(());
        };
        let count = segments.count();
        let mut held = 0;
        'segments: for segment in 0..count {
            for column in 0..segments.columns {
                let index = (column * count + segment) as usize;
                for storage in device.values.iter().chain(device.index_keys.as_ref()) {
                    if !storage.segment_mapped(index)? {
                        break 'segments;
                    }
                }
            }
            held = segment + 1;
        }
        segments.released_from = held;
        Ok(())
    }

    /// Snapshots the given-back segments to restore (up to `limit`, or all) so the caller can
    /// allocate, publish, and reset them outside the cache lock and worker thread, then call
    /// [`Self::commit_restore`].
    pub(crate) fn prepare_restore(&self, limit: Option<u32>) -> Result<Option<SplitRestore>> {
        let Some(device) = self.device.as_ref() else {
            return Err(Error::State("the cache holds no device: it has no segment"));
        };
        let Some(segments) = device.segments.as_ref() else {
            return Err(Error::Invalid(format!(
                "the cache planes of {} units are not split into segments, which is what \
                 gives storage back",
                self.units
            )));
        };

        let from = segments.released_from;
        let count = limit.map_or(segments.count(), |limit| {
            from.saturating_add(limit).min(segments.count())
        });
        if from == count {
            return Ok(None);
        }
        let first_unit = segments.first_unit(from);
        let units = segments.first_unit(count) - first_unit;
        let indices = segments.parts_of(from..count);

        Ok(Some(SplitRestore {
            device: device.device,
            peers: device.peers.clone(),
            planes: segments.planes.clone(),
            values: device.values.clone(),
            initialized: device.initialized.clone(),
            scales: device.scales.clone(),
            index_keys: device.index_keys.clone(),
            columns: self.layout.columns,
            pool_units: self.units,
            plane_bytes: self.layout.plane_bytes,
            index_bytes: self.layout.index_bytes(),
            indices,
            from,
            count,
            first_unit,
            units,
        }))
    }

    /// Updates `released_from` once a [`SplitRestore`] completed successfully, resetting host
    /// protection tracking for the newly restored `ReadWrite` segments.
    pub(crate) fn commit_restore(&mut self, held: u32) {
        if let Some(device) = self.device.as_mut()
            && let Some(segments) = device.segments.as_mut()
        {
            let old_held = segments.released_from as usize;
            let new_held = held as usize;
            if new_held > old_held {
                let mut cursor = 0usize;
                for (seg, info) in segments.segments.iter().enumerate() {
                    let seg_end = cursor
                        .saturating_add(info.units as usize)
                        .min(device.unit_private.len());
                    if seg >= old_held && seg < new_held {
                        device.segment_readonly[seg] = false;
                        device.pending_readonly[seg] = false;
                        device.unit_private[cursor..seg_end].fill(true);
                        device.segment_private_count[seg] = (seg_end - cursor) as u32;
                    }
                    cursor = seg_end;
                }
            }
            segments.released_from = held;
        }
    }
}

/// Returns the segment index containing `unit` given ascending segment start offsets.
fn segment_of(segment_starts: &[u32], unit: usize) -> usize {
    segment_starts
        .partition_point(|&start| (start as usize) <= unit)
        .saturating_sub(1)
}

/// Evaluates whether applying `transitions` in chronological order leaves at least one unit in
/// `[seg_start, seg_end)` private (`true`), without heap-allocating a segment copy.
fn segment_becomes_private(
    unit_private: &[bool],
    seg_start: usize,
    seg_end: usize,
    transitions: &[(u32, u32, bool)],
) -> bool {
    for unit in seg_start..seg_end {
        let mut private = unit_private[unit];
        for &(first, count, next) in transitions {
            let start = first as usize;
            let end = start.saturating_add(count as usize);
            if unit >= start && unit < end {
                private = next;
            }
        }
        if private {
            return true;
        }
    }
    false
}

/// Reports whether applying `transitions` in chronological order requires upgrading any mapped
/// (`seg < held`) `ReadOnly` segment back to `ReadWrite` via `cuMemSetAccess`.
///
/// Evaluates only segments that are both currently `ReadOnly` and touched by at least one
/// `private == true` transition, with zero heap allocation.
fn segment_needs_writable(
    unit_private: &[bool],
    segment_starts: &[u32],
    segment_readonly: &[bool],
    held: usize,
    transitions: &[(u32, u32, bool)],
) -> bool {
    if transitions.is_empty() || held == 0 || segment_starts.is_empty() {
        return false;
    }
    let total = unit_private.len();
    let seg_count = segment_starts.len();

    for &(first, count, private) in transitions {
        if !private || count == 0 {
            continue;
        }
        let start = first as usize;
        let end = start.saturating_add(count as usize).min(total);
        if start >= end {
            continue;
        }
        let mut seg = segment_of(segment_starts, start);
        while seg < held && seg < seg_count && (segment_starts[seg] as usize) < end {
            if segment_readonly[seg] {
                let seg_start = segment_starts[seg] as usize;
                let seg_end = segment_starts
                    .get(seg + 1)
                    .map_or(total, |&s| s as usize)
                    .min(total);
                if segment_becomes_private(unit_private, seg_start, seg_end, transitions) {
                    return true;
                }
            }
            seg += 1;
        }
    }
    false
}

/// Detached segment-release work returned by [`Planes::detach_release`] to run outside the cache
/// mutex and worker thread.
pub(crate) struct SplitRelease {
    device: DeviceId,
    peers: Vec<DeviceId>,
    planes: Vec<SplitPlane>,
    storages: Vec<Arc<Storage>>,
    indices: Vec<usize>,
    first: u32,
    from: u32,
    units: u32,
}

impl SplitRelease {
    /// Unmaps the detached segments across all split planes and drops their keys at `owner` in
    /// one batched retention update.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage) -> Result<()> {
        let began = std::time::Instant::now();
        let configs: Vec<SegmentedConfig<'_>> = self
            .planes
            .iter()
            .map(|plane| SegmentedConfig {
                name: &plane.name,
                device: self.device,
                parts: &plane.parts,
                access: &self.peers,
            })
            .collect();
        let pairs: Vec<(&SegmentedConfig<'_>, &Storage)> = configs
            .iter()
            .zip(&self.storages)
            .map(|(config, storage)| (config, storage.as_ref()))
            .collect();
        owner.release_many(&pairs, &self.indices)?;

        let names: Vec<&str> = self
            .planes
            .iter()
            .map(|plane| plane.name.as_str())
            .collect();
        tracing::info!(
            names = ?names,
            first = self.first,
            segments = self.from - self.first,
            units = self.units,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "gave back segments"
        );
        Ok(())
    }
}

/// Detached segment-restore work returned by [`Planes::prepare_restore`] to run outside the cache
/// mutex and worker thread.
pub(crate) struct SplitRestore {
    device: DeviceId,
    peers: Vec<DeviceId>,
    planes: Vec<SplitPlane>,
    values: [Arc<Storage>; 2],
    initialized: [Arc<Storage>; 2],
    scales: Option<[Arc<Storage>; 2]>,
    index_keys: Option<Arc<Storage>>,
    columns: u32,
    pool_units: u32,
    plane_bytes: u64,
    index_bytes: u64,
    indices: Vec<usize>,
    from: u32,
    count: u32,
    first_unit: u32,
    units: u32,
}

impl SplitRestore {
    /// The held-segment count to commit once [`Self::run`] succeeds.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Creates and publishes the segments across every split plane in one atomic batch, then
    /// resets their units on `stream` and synchronizes `stream`. Any post-publish reset failure
    /// gives the segments back across all planes.
    pub(crate) fn run(&self, owner: &dyn ExclusiveStorage, stream: &Stream) -> Result<()> {
        let began = std::time::Instant::now();
        let configs: Vec<SegmentedConfig<'_>> = self
            .planes
            .iter()
            .map(|plane| SegmentedConfig {
                name: &plane.name,
                device: self.device,
                parts: &plane.parts,
                access: &self.peers,
            })
            .collect();
        let storages: Vec<&Storage> = self
            .values
            .iter()
            .chain(self.index_keys.as_ref())
            .map(Arc::as_ref)
            .collect();
        let pairs: Vec<(&SegmentedConfig<'_>, &Storage)> = configs.iter().zip(storages).collect();

        owner.restore_many(&pairs, &self.indices)?;

        let reset = reset_device_units(
            &self.values,
            &self.initialized,
            self.scales.as_ref(),
            self.index_keys
                .as_ref()
                .map(|storage| (storage, self.index_bytes)),
            (self.columns, self.pool_units, self.plane_bytes),
            (self.first_unit, self.units),
            true,
            stream,
        )
        .and_then(|()| stream.synchronize().map_err(Error::from));
        if let Err(error) = reset {
            owner.release_many(&pairs, &self.indices).map_err(|undo| {
                Error::Invariant(format!(
                    "a wake failed ({error}), and giving the {} storage(s) it restored back \
                     failed too ({undo}): the set is half woken and its next wake would ask for \
                     segments that exist",
                    pairs.len()
                ))
            })?;
            return Err(error);
        }

        let names: Vec<&str> = self
            .planes
            .iter()
            .map(|plane| plane.name.as_str())
            .collect();
        tracing::info!(
            names = ?names,
            first = self.from,
            segments = self.count - self.from,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "created the segments again"
        );
        Ok(())
    }
}

/// Resets units `[first, first + count)` across all `columns` of the given device plane storages.
#[allow(clippy::too_many_arguments)]
fn reset_device_units(
    values: &[Arc<Storage>; 2],
    initialized: &[Arc<Storage>; 2],
    scales: Option<&[Arc<Storage>; 2]>,
    index_keys: Option<(&Arc<Storage>, u64)>,
    (columns, pool_units, plane_bytes): (u32, u32, u64),
    (first, count): (u32, u32),
    clear_values: bool,
    stream: &Stream,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let units = pool_units as usize;
    let columns = columns as usize;
    let plane = plane_bytes as usize;
    let (first, count) = (first as usize, count as usize);

    if clear_values {
        for storage in values {
            let base = storage.address() + (first * plane) as u64;
            let (rows, pitch) = (count * plane, units * plane);

            for column in 0..columns {
                // SAFETY: the range lies inside a storage owned by the planes: units
                // `[first, first + count)` of one column, mapped and ordered before readers.
                unsafe { fill(stream, base + (column * pitch) as u64, 0, 1, rows) }?;
            }
        }
        if let Some((storage, index_bytes)) = index_keys
            && index_bytes > 0
        {
            let index = index_bytes as usize;
            let base = storage.address() + (first * index) as u64;
            let (rows, pitch) = (count * index, units * index);

            for column in 0..columns {
                // SAFETY: the range lies inside the index-key storage owned by the planes: units
                // `[first, first + count)` of one column, mapped and ordered before readers.
                unsafe { fill(stream, base + (column * pitch) as u64, 0, 1, rows) }?;
            }
        }
    }

    for field in 0..2 {
        // SAFETY: every row lies inside a storage owned by the planes: units
        // `[first, first + count)` of each column, a column's units apart.
        unsafe {
            let flags = initialized[field].address() + first as u64;
            fill_rows(stream, flags, units, 0, 1, count, columns)?;

            if let Some(scales) = scales {
                let scales = scales[field].address() + (first * 4) as u64;
                fill_rows(stream, scales, units * 4, UNIT_SCALE, 4, count, columns)?;
            }
        }
    }
    Ok(())
}

/// The state group's fields over planes of `layout`'s columns that hold `units` units each, as a
/// forward is lent them (`Planes::state_views`): per recurrent layer, per field of `fields` (the
/// layout's [`CacheLayout::state`] order), the view `[frames, frame_elements]` of the field's
/// column of its value plane from the field's unit on, which `lend` makes from the plane (0 for
/// the key planes, 1 for the value planes), the byte offset of the view's first cell, its shape
/// and its element type. A column's cells lie one after another, column after column, so the
/// cell of unit `u` of column `c` is `c · units + u`: the cache's planes over its pool.
///
/// # Errors
///
/// Fields that are not the layout's, an element type that does not divide a plane, or a view
/// `lend` refuses.
pub(super) fn state_views(
    layout: &CacheLayout,
    fields: &[Vec<crate::memory::context::StateField>],
    units: u32,
    lend: impl FnMut(usize, u64, [usize; 2], DType) -> Result<Tensor>,
) -> Result<Vec<Vec<Tensor>>> {
    layout.state_views(fields, units, lend)
}

/// Checks a pool of `units` units of `layout`: the padding unit and one usable unit at least.
fn check(layout: &CacheLayout, units: u32) -> Result<()> {
    if units < 2 {
        return Err(Error::Invalid(
            "a cache unit pool needs the padding unit and one usable unit".into(),
        ));
    }
    if layout.columns == 0 || layout.plane_bytes == 0 {
        return Err(Error::Invalid(
            "a cache unit pool needs columns and planes of bytes".into(),
        ));
    }
    Ok(())
}

/// The runs of the exclusive storage of `config`, cells `[columns, units]` of `cell_bytes`
/// bytes each: one run of every unit per column, named `{name}/{column}`. Empty for storage
/// local to the process.
fn cell_runs(
    owner: &dyn ExclusiveStorage,
    config: &ExclusiveConfig<'_>,
    columns: u32,
    units: u32,
    cell_bytes: u64,
) -> Result<Vec<crate::memory::pool::info::CachePlaneRun>> {
    let Some((key, gpu)) = owner.key(config)? else {
        return Ok(Vec::new());
    };

    Ok((0..columns)
        .map(|column| crate::memory::pool::info::CachePlaneRun {
            field: format!("{}/{column}", config.name),
            key,
            gpu,
            first: 0,
            count: units,
            offset: u64::from(column) * u64::from(units) * cell_bytes,
            bytes: cell_bytes,
        })
        .collect())
}

/// What [`take_split`] takes: the split storages in the order of their names, the segments'
/// state, and the segments created for this rank.
type Split = (Vec<Arc<Storage>>, Segments, Vec<u32>);

/// Takes the storages `specs` (`(name, unit_bytes)`) of a split set in `parts` segments on
/// `device`, which `peers` address, from `owner`, adding their runs to `runs`: each storage holds
/// `columns` columns, the part of a column of a segment its units at that plane's `unit_bytes`
/// each (a value plane holds `plane_bytes` per unit; an index-key plane holds `index_bytes` per
/// unit). Returns the storages, the segments' state and the segments created for this rank.
///
/// # Errors
///
/// When `owner` refuses a storage, or the segments given back are not the same ones of every
/// column of every storage, from one segment on.
pub(super) fn take_split(
    specs: &[(&str, u64)],
    (parts, columns): (&[PlaneSegment], u32),
    (device, peers): (DeviceId, &[DeviceId]),
    owner: &dyn ExclusiveStorage,
    runs: &mut Vec<crate::memory::pool::info::CachePlaneRun>,
) -> Result<Split> {
    let count = parts.len() as u32;

    // Each plane builds its own column-major part list because `INDEX_KEYS` can have a different
    // per-unit byte width than `VALUES` while sharing the exact same segment boundaries.
    let planes: Vec<SplitPlane> = specs
        .iter()
        .map(|&(name, unit_bytes)| SplitPlane {
            name: name.to_owned(),
            parts: (0..columns)
                .flat_map(|column| {
                    parts.iter().map(move |part| SegmentPart {
                        length: part.segment.units as usize * unit_bytes as usize,
                        column,
                        segment: part.segment,
                        create: part.create,
                    })
                })
                .collect(),
        })
        .collect();

    let configs: Vec<SegmentedConfig<'_>> = planes
        .iter()
        .map(|plane| SegmentedConfig {
            name: &plane.name,
            device,
            parts: &plane.parts,
            access: peers,
        })
        .collect();
    let taken = owner.segmented_many(&configs)?;

    let mut storages = Vec::with_capacity(planes.len());
    let mut created = vec![false; parts.len()];
    for (((plane, &(_, unit_bytes)), config), (storage, made)) in
        planes.iter().zip(specs).zip(&configs).zip(taken)
    {
        let mut first = 0;
        for (index, part) in plane.parts.iter().enumerate() {
            if (index as u32).is_multiple_of(count) {
                first = 0;
            }
            if let Some((key, gpu)) = owner.segment_key(config, index)?
                && storage.segment_mapped(index)?
            {
                runs.push(crate::memory::pool::info::CachePlaneRun {
                    field: format!("{}/{}", plane.name, part.column),
                    key,
                    gpu,
                    first,
                    count: part.segment.units,
                    offset: 0,
                    bytes: unit_bytes,
                });
            }
            first += part.segment.units;

            created[index % parts.len()] |= made.get(index).copied().unwrap_or(false);
        }
        storages.push(storage);
    }

    // Segments given back, which no rank of the region holds, are the same ones of every
    // column of every split storage, from one segment on.
    let mapped = |segment: u32, column: u32| -> Result<Vec<bool>> {
        let index = (column * count + segment) as usize;
        storages
            .iter()
            .map(|storage| storage.segment_mapped(index))
            .collect()
    };
    let mut released_from = count;
    for segment in 0..count {
        let mut all_gone = true;
        for column in 0..columns {
            all_gone &= mapped(segment, column)?.iter().all(|mapped| !mapped);
        }
        if all_gone {
            released_from = segment;
            break;
        }
    }
    let names: Vec<&str> = planes.iter().map(|plane| plane.name.as_str()).collect();
    for column in 0..columns {
        for segment in 0..count {
            let gone = mapped(segment, column)?.iter().any(|mapped| !mapped);
            if gone != (segment >= released_from) {
                return Err(Error::Invalid(format!(
                    "segment {segment} of column {column} of {names:?} is {} while the set is \
                     given back from segment {released_from}",
                    if gone { "unmapped" } else { "mapped" }
                )));
            }
        }
    }

    let segments = Segments {
        segments: parts.iter().map(|part| part.segment).collect(),
        released_from,
        columns,
        planes,
    };
    let created = (0..count)
        .filter(|segment| created[*segment as usize])
        .collect();

    Ok((storages, segments, created))
}

/// Fills `rows` rows of `count` elements of `width` bytes with `value`, `pitch` bytes apart,
/// from `address`, on `stream`. An element is one byte or four.
///
/// # Safety
///
/// Every row lies in mapped device storage that stays valid until the fill completes.
unsafe fn fill_rows(
    stream: &Stream,
    address: u64,
    pitch: usize,
    value: u32,
    width: usize,
    count: usize,
    rows: usize,
) -> Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe {
        match width {
            1 => memset_2d_d8(address, pitch, value as u8, count, rows, stream)?,
            _ => memset_2d_d32(address, pitch, value, count, rows, stream)?,
        }
    }
    Ok(())
}

/// Fills `count` elements of `width` bytes with `value` from `address` on `stream`.
///
/// # Safety
///
/// As [`fill_rows`].
unsafe fn fill(
    stream: &Stream,
    address: u64,
    value: u32,
    width: usize,
    count: usize,
) -> Result<()> {
    // SAFETY: forwarded from the caller.
    unsafe { fill_rows(stream, address, count * width, value, width, count, 1) }
}

#[cfg(test)]
mod tests {
    use crate::memory::context::IndexKeys;
    use proto::request::PrefixCacheDtype;

    use super::*;

    /// Planes of two layers of 16-token pages of one 8-wide head, over eight units, with no
    /// device.
    fn planes(dtype: PrefixCacheDtype) -> Planes {
        let layout = CacheLayout::dense(16, 2, 1, 8, dtype)
            .validated()
            .expect("a dense layout");
        Planes::meta(Arc::new(layout), 8).expect("planes of eight units")
    }

    #[test]
    fn runs_of_units_are_consecutive_and_each_unit_counts_once() {
        assert_eq!(unit_runs(&[5, 3, 4, 9, 4]), vec![(3, 3), (9, 1)]);
        assert!(unit_runs(&[]).is_empty());
    }

    /// A context's planes are every layer's column of every unit, a layer's planes its column,
    /// and a dense cache states no scale.
    #[test]
    fn an_attention_group_lends_every_layers_column_of_every_unit() -> Result<()> {
        let dense = planes(PrefixCacheDtype::BFloat16);
        let group = dense.layout.group(0).unwrap().clone();
        let none = |dims: &[usize], dtype| ops::meta_tensor(dims, dtype).unwrap();
        let lent = |planes: &Planes, group: &GroupLayout| {
            planes.blocks(
                group,
                (none(&[1, 1], DType::U32), none(&[1, 1], DType::U32)),
                none(&[64], DType::U8),
            )
        };

        let blocks = lent(&dense, &group)?;
        assert_eq!(blocks.planes[0].dims(), [2, 8, 16, 1, 8]);
        assert_eq!(blocks.planes[1].dtype(), DType::BF16);
        assert_eq!(blocks.flags[0].dims(), [2, 8, 1, 1, 1]);
        assert_eq!(blocks.flags[1].dtype(), DType::U8);
        assert!(blocks.scales.is_none() && blocks.index_keys.is_none());
        let (key, _) = blocks.planes(1)?;
        assert_eq!(key.dims(), [8, 16, 1, 8]);
        assert!(blocks.planes(2).is_err());

        let fp8 = planes(PrefixCacheDtype::Float8E4m3Fn);
        let blocks = lent(&fp8, &fp8.layout.group(0).unwrap().clone())?;
        assert_eq!(blocks.planes[0].dtype(), DType::F8E4M3);
        let (scale, _) = blocks.scales(0)?;
        let scale = scale.expect("an FP8 cache states its scales");
        assert_eq!(
            (scale.dims(), scale.dtype()),
            (&[8, 1, 1, 1][..], DType::F32)
        );
        Ok(())
    }

    /// A context that keeps index keys lends them on its blocks: one key of the stated width per
    /// `ratio` positions of each unit of a layer's column, in the layers' compute type whatever
    /// the keys and values are stored in; a draft layer's lie over the columns its blocks do.
    #[test]
    fn a_context_lends_the_index_keys_of_its_blocks() -> Result<()> {
        let keys = IndexKeys { width: 6, ratio: 4 };
        let none = |dims: &[usize], dtype| ops::meta_tensor(dims, dtype).unwrap();

        for dtype in [PrefixCacheDtype::BFloat16, PrefixCacheDtype::Float8E4m3Fn] {
            let layout = CacheLayout::dense(16, 2, 1, 8, dtype).with_index_keys(keys)?;
            let group = layout.group(0).unwrap().clone();
            let planes = Planes::meta(Arc::new(layout), 8)?;

            let blocks = planes.blocks(
                &group,
                (none(&[1, 1], DType::U32), none(&[1, 1], DType::U32)),
                none(&[64], DType::U8),
            )?;
            let index_keys = blocks.index_keys(1)?.expect("the layer keeps index keys");
            assert_eq!(
                (index_keys.dims(), index_keys.dtype()),
                (&[8, 4, 6][..], DType::BF16)
            );
            assert_eq!(blocks.planes(1)?.0.dims(), [8, 16, 1, 8]);
        }

        let layout = CacheLayout::dense(16, 4, 1, 8, PrefixCacheDtype::BFloat16)
            .with_index_keys(keys)?
            .with_appended("mtp", 1, 1, 8, 0)?;
        let spanned = layout.group(1).unwrap().clone();
        assert_eq!(layout.group_span(&spanned), 4);
        let planes = Planes::meta(Arc::new(layout), 8)?;

        let blocks = planes.blocks(
            &spanned,
            (none(&[1, 1], DType::U32), none(&[1, 1], DType::U32)),
            none(&[64], DType::U8),
        )?;
        assert_eq!(blocks.planes(0)?.0.dims(), [32, 16, 1, 8]);
        assert_eq!(
            blocks
                .index_keys(0)?
                .expect("the spanned group keeps index keys")
                .dims(),
            [32, 4, 6]
        );
        Ok(())
    }

    /// A refused copy names the pair and the reason.
    #[test]
    fn a_refused_unit_copy_names_the_pair_and_the_reason() {
        let planes = planes(PrefixCacheDtype::BFloat16);
        let refused = |from: u32, to: u32| {
            planes
                .check_copies(&[(from, to)])
                .expect_err("this copy is refused")
                .to_string()
        };

        let padding = refused(1, 0);
        assert!(padding.contains("1 -> 0"), "{padding}");
        assert!(padding.contains("padding unit"), "{padding}");
        assert!(refused(2, 2).contains("the destination is the source"));
        assert!(refused(1, 8).contains("outside the pool"));
        assert!(planes.check_copies(&[(1, 2)]).is_ok());
    }

    /// Planes that hold no device map nothing, hold no segment and refuse device work.
    #[test]
    fn planes_with_no_device_have_no_storage() {
        let mut planes = planes(PrefixCacheDtype::BFloat16);

        assert_eq!(planes.mapped_bytes(), 0);
        assert!(planes.segments().is_none());
        assert_eq!(planes.held_segments(), 0);
        assert!(planes.runs().is_empty());
        assert!(planes.plane_address(0, 0, 1).is_err());
        assert!(planes.index_address(0, 1).is_err());
        assert!(planes.detach_release(0).is_err());
    }

    /// A pool needs the padding unit and one unit a page can take.
    #[test]
    fn a_pool_of_one_unit_is_refused() {
        let layout = CacheLayout::dense(16, 2, 1, 8, PrefixCacheDtype::BFloat16);
        assert!(Planes::meta(Arc::new(layout), 1).is_err());
    }

    /// Chronological transitions (`commit` followed by private reallocation of the same unit, or
    /// allocation followed by commit in a `ReadOnly` segment) must report writable upgrades only
    /// when a currently-`ReadOnly` mapped segment actually finishes with a private unit.
    #[test]
    fn segment_needs_writable_respects_chronological_order() {
        // Two segments of 4 units each: segment 0 holds units 0..4, segment 1 holds units 4..8.
        let mut unit_private = vec![true; 8];
        let seg_starts = [0u32, 4u32];

        // Committing units in a ReadWrite segment never requires a writable upgrade.
        assert!(!segment_needs_writable(
            &unit_private,
            &seg_starts,
            &[false, false],
            2,
            &[(4, 4, false)],
        ));

        // Reallocating any unit in a mapped ReadOnly segment requires upgrading it to ReadWrite.
        unit_private[4..8].fill(false);
        assert!(segment_needs_writable(
            &unit_private,
            &seg_starts,
            &[false, true],
            2,
            &[(5, 1, true)],
        ));

        // Reallocating then committing the same unit within one transition batch leaves the
        // ReadOnly segment shared: no writable upgrade required.
        assert!(!segment_needs_writable(
            &unit_private,
            &seg_starts,
            &[false, true],
            2,
            &[(5, 1, true), (5, 1, false)],
        ));

        // Reallocating a unit in a withdrawn segment (`held == 1`) requires no hardware upgrade.
        assert!(!segment_needs_writable(
            &unit_private,
            &seg_starts,
            &[false, true],
            1,
            &[(5, 1, true)],
        ));
    }

    /// Releasing tail segments of a split indexed cache accounts for both value planes and the
    /// index-key plane in `Segments::released_bytes`, matching `CacheLayout::split_bytes()` per
    /// unit while keeping segment 0 mapped.
    #[test]
    fn split_indexed_segments_account_for_values_and_index_keys_on_release() -> Result<()> {
        let keys = IndexKeys {
            width: 19 * 64,
            ratio: 1,
        };
        let layout = CacheLayout::dense(64, 4, 1, 16, PrefixCacheDtype::BFloat16)
            .with_index_keys(keys)?
            .validated()?;
        assert_eq!(layout.plane_bytes, 2048);
        assert_eq!(layout.index_bytes(), 19 * 8192);
        assert_eq!(
            layout.split_bytes(),
            4 * (2 * layout.plane_bytes + layout.index_bytes())
        );

        let granularity = 4 * 1024 * 1024;
        let parts = segments::own(
            1,
            8192,
            layout.plane_bytes,
            layout.index_bytes(),
            granularity,
        )
        .expect("four 2048-unit segments");
        assert_eq!(parts.len(), 4);

        let make_plane = |name: &str, unit_bytes: u64| SplitPlane {
            name: name.to_owned(),
            parts: (0..layout.columns)
                .flat_map(|column| {
                    parts.iter().map(move |part| SegmentPart {
                        length: part.segment.units as usize * unit_bytes as usize,
                        column,
                        segment: part.segment,
                        create: part.create,
                    })
                })
                .collect(),
        };
        let mut segments = Segments {
            segments: parts.iter().map(|part| part.segment).collect(),
            released_from: 4,
            columns: layout.columns,
            planes: vec![
                make_plane(VALUES[0], layout.plane_bytes),
                make_plane(VALUES[1], layout.plane_bytes),
                make_plane(INDEX_KEYS, layout.index_bytes()),
            ],
        };

        assert_eq!(segments.released_bytes(), 0);
        // Releasing segments 1..4 preserves segment 0 (2048 units) and frees 6144 units across
        // keys, values, and index keys.
        segments.released_from = 1;
        assert_eq!(segments.released_bytes(), 6144 * layout.split_bytes());
        assert_eq!(segments.first_unit(1), 2048);
        Ok(())
    }

    /// Releasing and restoring tail segments of a segmented indexed cache preserves unit 0's
    /// mapped index-key and value bytes while freeing and restoring tail segments cleanly.
    #[test]
    #[ignore = "requires a GPU"]
    fn segmented_index_keys_release_and_restore_preserve_unit_zero() -> Result<()> {
        let device = DeviceId(0);
        let stream = Stream::new(device)?;
        let local = crate::memory::exclusive::LocalStorage;

        let keys = IndexKeys {
            width: 64,
            ratio: 1,
        };
        let layout = Arc::new(
            CacheLayout::dense(64, 2, 1, 16, PrefixCacheDtype::BFloat16)
                .with_index_keys(keys)?
                .validated()?,
        );
        let granularity = platform::DeviceAllocation::granularity(device)? as u64;
        let units = segments::segmented_units_above(
            2,
            layout.plane_bytes,
            layout.index_bytes(),
            granularity,
        ) * 2;
        let parts = segments::own(
            1,
            units,
            layout.plane_bytes,
            layout.index_bytes(),
            granularity,
        )
        .expect("two segments");
        assert_eq!(parts.len(), 2);

        let mut planes = Planes::open(
            Arc::clone(&layout),
            units,
            Some(&parts),
            (device, &[]),
            &local,
            &stream,
        )?;
        let full_mapped = planes.mapped_bytes();
        let unit0_index_addr = planes.index_address(0, 0)?;

        let release = planes
            .detach_release(1)?
            .expect("segment 1 detaches for release");
        release.run(&local)?;
        assert_eq!(planes.held_segments(), 1);
        assert_eq!(
            full_mapped - planes.mapped_bytes(),
            u64::from(parts[1].segment.units) * layout.split_bytes()
        );
        assert_eq!(planes.index_address(0, 0)?, unit0_index_addr);

        let restore = planes
            .prepare_restore(None)?
            .expect("segment 1 prepares for restore");
        restore.run(&local, &stream)?;
        planes.commit_restore(restore.count());
        assert_eq!(planes.held_segments(), 2);
        assert_eq!(planes.mapped_bytes(), full_mapped);
        assert_eq!(planes.index_address(0, 0)?, unit0_index_addr);
        Ok(())
    }
}
