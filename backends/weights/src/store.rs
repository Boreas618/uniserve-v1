//! Weights: the layout the reading operator declares, the key retained storage files them under,
//! and the loader that converts a checkpoint's tensors once.
//!
//! A loaded weight is a [`Tensor`]: over retained storage on the device a model serves from, over
//! host memory when a model is loaded on the CPU device, and a meta tensor when it is loaded for
//! a profile run. Modules reach the loader through a [`crate::VarBuilder`], which
//! names their tensors by their path in the model.
//!
//! ## The layout
//!
//! [`Layout`] is the reading operator's arrangement of the bytes, named by the operator and filed
//! with the weight. The loader applies the requested row ordering ([`Rows`]), zero padding
//! ([`Padding`]) and tile arrangement ([`Tiles`]) once, before the bytes are published.
//!
//! ## The key
//!
//! Retained weights are keyed by their logical identity and their region: the identity of every
//! checkpoint file whose bytes produced the weight, the checkpoint tensors it holds, the element
//! type the weight has after conversion and the layout name (the identity), and the indices of
//! each logical tensor it holds ([`Region`]). No kernel name or revision enters the key: a kernel
//! update keeps every retained weight. A change of element type, quantization, layout or
//! checkpoint therefore changes the key, and a change of an operator's kernel does not. The region
//! is the logical one, whatever read produced it, so two reads of the same indices of the same
//! tensors in the same representation are one weight.
//!
//! ## The declared layout
//!
//! A weight's bytes are the row-major concatenation of its regions' local tensors, each the
//! Cartesian product of its runs, arranged in the weight's [`Layout`] over the extents the weight
//! is read in ([`WeightKey::shape`]). That is the weight's whole layout, so the key alone states
//! where every logical element lies in the bytes: what each parallel configuration holds of a
//! tensor is its regions, and a row-major [`Layout`] is the canonical form every other layout
//! converts from ([`arrange`](crate::arrange)) and back ([`canonical`](crate::canonical)).
//!
//! ## Publishing
//!
//! Conversion happens here and nowhere else, and its output goes straight to retained storage
//! through [`RetainedWeights`], which execution implements over the Storage Server and its
//! device mappings. `weights` owns no device memory: a weight is the tensor the store returned for its
//! key.
//!
//! ## Meta loading
//!
//! A load over [`MetaWeights`] runs the same loading code over the same shard headers and reads
//! no weight's payload: the store holds every key already, so every weight is a meta tensor of
//! the element type and extents a device load gives, and a profile run of a model's load needs
//! no device. The loader has no meta mode of its own; what a load is follows from its store.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;

pub use hlse::checkpoint::{Layout, Padding, Rows, Tiles};
use sha2::{Digest, Sha256};
use tensor::{DType, Shape, Tensor};

use crate::error::{Error, Result};
use crate::shards::{FileIdentity, TensorLocation};

/// Where a weight's bytes come from: one region of one checkpoint tensor, or whole tensors fused
/// in order along their first axis.
///
/// Starts, strides and block extents count elements of the checkpoint tensor in its row-major
/// order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WeightSource {
    /// `shape` elements starting at element `start` of `tensor`, row-major.
    Region {
        /// The checkpoint tensor's name.
        tensor: String,
        /// The first element of the region.
        start: u64,
        /// The region's extents.
        shape: Shape,
    },
    /// `shape` elements of `tensor` whose last axis begins at element `start` and repeats every
    /// `row_stride` elements.
    ///
    /// A tensor-parallel rank reads one column block of a row-parallel projection: every row of
    /// the checkpoint's tensor contributes the last extent of `shape`, and consecutive rows
    /// start `row_stride` elements apart. The loader gathers those rows and converts them like
    /// any other weight, so the retained storage of a shard is contiguous like the rest.
    Strided {
        /// The checkpoint tensor's name.
        tensor: String,
        /// The first element of the first row.
        start: u64,
        /// The gathered region's extents.
        shape: Shape,
        /// Elements between the first elements of consecutive rows.
        row_stride: u64,
    },
    /// The row-major concatenation of `parts` along their first axis, viewed as `shape`.
    ///
    /// Every part must have the same extents after its first axis. This is how a routed expert's
    /// gate and up projections become one fused weight, and how per-expert matrices become one
    /// stacked weight: the parts are named in the order the reading operator expects.
    Parts {
        /// The checkpoint tensors, in fused order.
        parts: Vec<String>,
        /// The fused tensor's extents.
        shape: Shape,
        /// The block each part contributes, or the whole part when absent.
        ///
        /// A tensor-parallel rank holds its block of every routed expert: the same rows of each
        /// gate and up projection, and the same columns of each down projection. Every part
        /// gives the same block, so the fused weight is the rank's shard of every part in order.
        block: Option<PartBlock>,
    },
    /// The row-major concatenation of one block of each part, every part naming its own block,
    /// viewed as `shape`.
    ///
    /// This is how a stacked checkpoint tensor (every expert's projections in one
    /// `[experts, rows, columns]` tensor) becomes the stack its reading operator expects in
    /// another order: each block is one expert's half, in the order the operator reads them.
    Blocks {
        /// The checkpoint tensors and the block each contributes, in fused order.
        parts: Vec<(String, PartBlock)>,
        /// The fused tensor's extents.
        shape: Shape,
    },
}

/// One block of a part: `rows` rows of `columns` elements, the first at element `start` of the
/// part in its row-major order and each next one `row_stride` elements after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PartBlock {
    /// The block's first element in the part.
    pub start: u64,
    /// Rows in the block.
    pub rows: u64,
    /// Elements in one row of the block.
    pub columns: u64,
    /// Elements between the first elements of consecutive rows in the part.
    pub row_stride: u64,
}

/// What produced a weight that no checkpoint file names.
///
/// A checkpoint weight is named by the files it was read from and its region in them. A computed
/// one (a rotary frequency table, fused output heads, a modulation table) has no file, so the
/// only thing that can name it is the computation: the class that ran it, and the numbers it
/// produced. A label is not an identity: two models that name their own fused heads
/// `denoiser.video.student_heads.weight` are two producers, and a key holding only the name lets
/// the second one map the first one's bytes, silently, under an identical extent.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Provenance {
    /// The class that computed the weight, as the crate that placed it names itself.
    pub producer: &'static str,
    /// A digest of the bytes it produced: the same numbers are one weight under any name, and
    /// different numbers are two.
    pub content: [u8; 32],
}

impl Provenance {
    /// The provenance of a weight a class computed from `bytes`, the numbers it produced.
    pub fn computed(producer: &'static str, bytes: &[u8]) -> Self {
        let mut digest = Sha256::new();
        digest.update(bytes);

        Self {
            producer,
            content: digest.finalize().into(),
        }
    }
}

impl fmt::Display for Provenance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "computed:{}:", self.producer)?;
        for byte in self.content {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// The indices of one logical tensor a weight holds: per axis of the tensor, the runs of indices
/// in the order the weight holds them. The weight holds their Cartesian product, row-major, so
/// a run's local positions follow the runs before it on its axis.
///
/// A tensor-parallel shard holds one run of its split axis and every index of the others; a
/// selection of experts in another order holds one run per expert of the expert axis.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Region {
    /// The logical tensor's name: the checkpoint tensor, or the table a model computes.
    pub tensor: String,
    /// The logical tensor's extents.
    pub extents: Vec<u64>,
    /// Per axis, the runs `(start, count)` of indices held, in local order.
    pub runs: Vec<Vec<(u64, u64)>>,
}

impl Region {
    /// Every index of the tensor `tensor` of `extents`.
    pub fn whole(tensor: impl Into<String>, extents: &[u64]) -> Self {
        Self {
            tensor: tensor.into(),
            extents: extents.to_vec(),
            runs: extents.iter().map(|extent| vec![(0, *extent)]).collect(),
        }
    }

    /// The local tensor's extents: per axis, the indices its runs hold.
    pub fn local(&self) -> Vec<u64> {
        self.runs
            .iter()
            .map(|runs| runs.iter().map(|(_, count)| count).sum())
            .collect()
    }

    /// The elements the region holds.
    pub fn numel(&self) -> u64 {
        self.local().iter().product()
    }

    /// The region one box of the tensor `tensor` of `extents` is: `counts` indices from `start`
    /// along each axis.
    fn of_box(tensor: &str, extents: &[u64], start: &[u64], counts: &[u64]) -> Self {
        Self {
            tensor: tensor.to_owned(),
            extents: extents.to_vec(),
            runs: start
                .iter()
                .zip(counts)
                .map(|(start, count)| vec![(*start, *count)])
                .collect(),
        }
    }

    /// Appends `next`, a box of the same tensor the weight holds right after this region,
    /// when the two are one Cartesian product in row-major order: they differ along one axis
    /// only, every axis before it holds one index in both, and `next`'s run continues this
    /// region's runs along it. Returns the axis `next` was appended along, `None` when it was
    /// not.
    pub(super) fn extend(&mut self, next: &Self) -> Option<usize> {
        if next.tensor != self.tensor || next.extents != self.extents {
            return None;
        }
        let axis = (0..self.runs.len()).find(|&axis| self.runs[axis] != next.runs[axis])?;
        let local = self.local();
        let joins = (0..self.runs.len()).all(|other| {
            if other == axis {
                return next.runs[axis].len() == 1;
            }
            let one = self.runs[other].len() == 1 && self.runs[other] == next.runs[other];
            one && (other > axis || local[other] == 1)
        });
        if !joins {
            return None;
        }

        // A run that continues the last one merges with it.
        let (start, count) = next.runs[axis][0];
        let runs = &mut self.runs[axis];
        match runs.last_mut() {
            Some((last, held)) if *last + *held == start => *held += count,
            _ => runs.push((start, count)),
        }
        Some(axis)
    }
}

impl fmt::Display for Region {
    /// `tensor[extents]{runs of axis 0;runs of axis 1;…}`, each run `start+count`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}{:?}{{", self.tensor, self.extents)?;
        for (axis, runs) in self.runs.iter().enumerate() {
            if axis > 0 {
                formatter.write_str(";")?;
            }
            for (index, (start, count)) in runs.iter().enumerate() {
                if index > 0 {
                    formatter.write_str(",")?;
                }
                write!(formatter, "{start}+{count}")?;
            }
        }
        formatter.write_str("}")
    }
}

/// A strided run of a tensor's row-major elements that a weight is read as: `rows` ranges of
/// `len` elements of the tensor `tensor` of `extents`, the first from element `first` and each
/// `stride` elements after the one before (`stride >= len` when `rows > 1`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ElementRun<'t> {
    pub(crate) tensor: &'t str,
    pub(crate) extents: &'t [u64],
    pub(crate) first: u64,
    pub(crate) len: u64,
    pub(crate) rows: u64,
    pub(crate) stride: u64,
}

/// The regions a weight holds, in order, of the element runs `runs` it is read as: the row-major
/// boxes of every row of every run, in order, consecutive boxes that are one Cartesian product
/// being one region ([`Region::extend`]), so a column block read row by row is one region, as the
/// rows of a whole tensor are.
///
/// The work is in the regions and runs the result holds, not in the rows read: once a row's one
/// box joined the region before along the axis the run's stride steps (the stride is one index
/// of that axis), every following row until that axis's last index is the same box one index
/// further along it, which joins the same way, so those rows only lengthen the region's last run
/// along that axis. A tensor-parallel rank's column block of a matrix of any height is computed
/// in a few steps; a block whose rows wrap past the stepped axis's extent takes a step a wrap.
pub(crate) fn regions<'t>(runs: impl IntoIterator<Item = ElementRun<'t>>) -> Vec<Region> {
    let mut regions: Vec<Region> = Vec::new();
    for run in runs {
        let mut row = 0;
        while row < run.rows {
            let first = run.first + row * run.stride;
            let boxes = row_major_boxes(run.extents, first, first + run.len);
            let mut joined = None;
            for (start, counts) in &boxes {
                let next = Region::of_box(run.tensor, run.extents, start, counts);
                joined = regions.last_mut().and_then(|last| last.extend(&next));
                if joined.is_none() {
                    regions.push(next);
                }
            }
            row += 1;

            let [(start, counts)] = boxes.as_slice() else {
                continue;
            };
            let Some(axis) = joined else {
                continue;
            };
            if counts[axis] != 1 || run.extents[axis + 1..].iter().product::<u64>() != run.stride {
                continue;
            }
            // The rows that stay below the axis's extent each add one index to the last run along
            // it, which the join just ended at this row's index.
            let following = (run.extents[axis] - 1 - start[axis]).min(run.rows - row);
            if let Some((_, held)) = regions
                .last_mut()
                .and_then(|last| last.runs[axis].last_mut())
            {
                *held += following;
                row += following;
            }
        }
    }
    regions
}

/// The boxes of a row-major tensor of `extents` whose elements, in row-major order, are
/// `first..last`, in that order: each its first index and its extents per axis, at most two a
/// level of the tensor's axes.
fn row_major_boxes(extents: &[u64], first: u64, last: u64) -> Vec<(Vec<u64>, Vec<u64>)> {
    fn split(
        extents: &[u64],
        first: u64,
        last: u64,
        prefix: &mut Vec<u64>,
        boxes: &mut Vec<(Vec<u64>, Vec<u64>)>,
    ) {
        if first >= last {
            return;
        }
        let Some((&outer, inner)) = extents.split_first() else {
            // A scalar's one element.
            boxes.push((prefix.clone(), Vec::new()));
            return;
        };
        let size: u64 = inner.iter().product();
        if size == 0 || outer == 0 {
            return;
        }

        // Whole rows of the outer axis between a partial first row and a partial last one.
        let whole = |row: u64, count: u64, prefix: &[u64], boxes: &mut Vec<_>| {
            let mut start = prefix.to_vec();
            start.push(row);
            start.extend(std::iter::repeat_n(0, inner.len()));
            let mut counts = vec![1; prefix.len()];
            counts.push(count);
            counts.extend_from_slice(inner);
            boxes.push((start, counts));
        };
        let (mut row, offset) = (first / size, first % size);
        let (end_row, end_offset) = (last / size, last % size);
        if row == end_row {
            prefix.push(row);
            split(inner, offset, end_offset, prefix, boxes);
            prefix.pop();
            return;
        }
        if offset > 0 {
            prefix.push(row);
            split(inner, offset, size, prefix, boxes);
            prefix.pop();
            row += 1;
        }
        if end_row > row {
            whole(row, end_row - row, prefix, boxes);
        }
        if end_offset > 0 {
            prefix.push(end_row);
            split(inner, 0, end_offset, prefix, boxes);
            prefix.pop();
        }
    }

    let mut boxes = Vec::new();
    split(extents, first, last, &mut Vec::new(), &mut boxes);
    boxes
}

/// Where a retained read-only weight resides while served.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
pub enum Residency {
    /// Device HBM (default).
    #[default]
    Device,
    /// NUMA-affine page-locked host memory mapped read-only into the GPU address space
    /// (`CU_MEMHOSTREGISTER_DEVICEMAP`), read directly by GPU kernels over coherent interconnect.
    HostMapped,
}

/// What retained storage files a weight under: its logical identity (files, tensors, element
/// type, layout, provenance, residency) and its regions.
///
/// Its text ([`fmt::Display`]) is the name the store keeps the bytes by, so a field's spelling
/// there is fixed for as long as stored weights are to be found again.
#[derive(Clone, Debug)]
pub struct WeightKey {
    /// The identity of every checkpoint file the weight was read from, one per tensor of
    /// [`Self::tensors`] that a file holds, in their order.
    pub files: Vec<FileIdentity>,
    /// The element type of the retained bytes.
    pub dtype: DType,
    /// The element type the checkpoint stores the weight's tensors in, which the load converts
    /// to [`Self::dtype`]; the key's own element type for a weight no checkpoint tensor gives as
    /// stored (one computed from several tensors or by a module). The files and tensors determine
    /// it, so it is no part of the key's identity: equality, hashing, and [`fmt::Display`] all
    /// leave it out.
    pub stored: DType,
    /// The layout of the retained bytes.
    pub layout: Layout,
    /// The checkpoint tensors' names, each once, in the order the weight first holds them.
    pub tensors: Vec<String>,
    /// The extents the weight is read in, before its layout pads them ([`Layout::extents`]):
    /// the matrices a layout other than the row-major one arranges are its last two axes.
    pub shape: Shape,
    /// The indices of each logical tensor the weight holds, in the order its bytes hold them.
    pub regions: Vec<Region>,
    /// What produced the bytes, for a weight no checkpoint file names.
    ///
    /// `None` for a weight read from a checkpoint, whose files and region are its provenance,
    /// and for a table of zeros the model writes after the load, which no store retains under
    /// its key ([`crate::WeightLoader::writable_zeros`]); a computed weight states the class that
    /// computed it and a digest of the numbers it produced, so two producers that compute
    /// different tables under one name cannot share retained bytes.
    pub provenance: Option<Provenance>,
    /// Where the retained read-only bytes reside (`Device` HBM by default, or `HostMapped`
    /// NUMA-affine page-locked host memory mapped read-only into the GPU address space).
    pub residency: Residency,
}

impl PartialEq for WeightKey {
    /// Compares every identity field hashed by [`std::hash::Hash`] and formatted by
    /// [`fmt::Display`], deliberately excluding [`Self::stored`].
    fn eq(&self, other: &Self) -> bool {
        self.files == other.files
            && self.dtype == other.dtype
            && self.layout == other.layout
            && self.tensors == other.tensors
            && self.shape == other.shape
            && self.regions == other.regions
            && self.provenance == other.provenance
            && self.residency == other.residency
    }
}

impl Eq for WeightKey {}

impl std::hash::Hash for WeightKey {
    /// Hashes every field equality compares; the tensor library's `Shape` is hashed by its
    /// extents, having no hash of its own.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.files.hash(state);
        self.dtype.hash(state);
        self.layout.hash(state);
        self.tensors.hash(state);
        self.shape.dims().hash(state);
        self.regions.hash(state);
        self.provenance.hash(state);
        self.residency.hash(state);
    }
}

impl WeightKey {
    /// The region's text: every region the weight holds and the extents it is read in, as
    /// diagnostics name a weight.
    pub(crate) fn region(&self) -> String {
        let regions = self
            .regions
            .iter()
            .map(Region::to_string)
            .collect::<Vec<_>>()
            .join("+");
        format!("{regions}{:?}", self.shape.dims())
    }

    /// Whether this key describes tensors read directly from checkpoint files (no computed
    /// provenance, one file identity per checkpoint tensor).
    fn is_checkpoint_read(&self) -> bool {
        self.provenance.is_none() && self.files.len() == self.tensors.len()
    }

    /// Whether the weight holds a checkpoint's BF16 values widened to F32, each tensor read as
    /// stored: every BF16 value is an F32 value, so it holds the numbers a BF16 copy of the same
    /// tensors holds, each in the upper half of its element.
    pub fn widened(&self) -> bool {
        self.is_checkpoint_read() && (self.stored, self.dtype) == (DType::BF16, DType::F32)
    }

    /// The element type whose values the weight holds: BF16 for a weight that widens a
    /// checkpoint's BF16 ([`Self::widened`]), the weight's own element type otherwise. A weight
    /// that narrows a checkpoint's wider element type holds that type's rounding, values no copy
    /// of the wider type holds.
    pub fn precision(&self) -> DType {
        if self.widened() {
            DType::BF16
        } else {
            self.dtype
        }
    }

    /// The digest of what determines the values of the logical tensor `tensor` the weight holds,
    /// in the element type of its values ([`Self::precision`]): for a tensor read from a
    /// checkpoint, the identity of the file that holds it, its name and that element type; for a
    /// weight computed from several tensors or by a module, the whole identity of the key but
    /// its layout and regions.
    ///
    /// Two weights whose regions of a tensor have one fingerprint hold the same values at the
    /// same logical indices, whatever layout and parallel configuration each holds them in.
    pub fn fingerprint(&self, tensor: &str) -> [u8; 32] {
        self.digest(tensor, self.tensors.iter().position(|name| name == tensor))
    }

    /// The fingerprint ([`Self::fingerprint`]) of every logical tensor the weight's regions
    /// hold, each computed once. A stack of experts holds a region of each of a thousand
    /// tensors, so each tensor's place among [`Self::tensors`] is found in one map of them
    /// rather than by a search of them per region.
    pub fn fingerprints(&self) -> HashMap<&str, [u8; 32]> {
        let mut positions = HashMap::with_capacity(self.tensors.len());
        for (index, name) in self.tensors.iter().enumerate() {
            positions.entry(name.as_str()).or_insert(index);
        }

        let mut fingerprints = HashMap::with_capacity(self.regions.len());
        for region in &self.regions {
            let tensor = region.tensor.as_str();
            fingerprints
                .entry(tensor)
                .or_insert_with(|| self.digest(tensor, positions.get(tensor).copied()));
        }
        fingerprints
    }

    /// [`Self::fingerprint`] of `tensor`, whose place among [`Self::tensors`] is `position`
    /// (`None` for a tensor the key does not name).
    fn digest(&self, tensor: &str, position: Option<usize>) -> [u8; 32] {
        let mut digest = Sha256::new();
        let mut text = |text: &str| {
            digest.update((text.len() as u64).to_le_bytes());
            digest.update(text.as_bytes());
        };
        text("hlse-weight-tensor");
        text(tensor);
        text(ops::abi::name(self.precision()));

        let read = self.is_checkpoint_read();
        match position {
            Some(index) if read => text(self.files[index].as_str()),
            _ => {
                for file in &self.files {
                    text(file.as_str());
                }
                for name in &self.tensors {
                    text(name);
                }
                if let Some(provenance) = &self.provenance {
                    text(&provenance.to_string());
                }
            }
        }
        digest.finalize().into()
    }
}

impl fmt::Display for WeightKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let files = self
            .files
            .iter()
            .map(FileIdentity::as_str)
            .collect::<Vec<_>>()
            .join("+");
        write!(
            formatter,
            "{files}|{}|{}|{}|{}",
            ops::abi::name(self.dtype),
            self.layout,
            self.tensors.join("+"),
            self.region()
        )?;

        if let Some(provenance) = &self.provenance {
            write!(formatter, "|{provenance}")?;
        }
        if self.residency == Residency::HostMapped {
            formatter.write_str("|host_mapped")?;
        }
        Ok(())
    }
}

/// Retained storage, as the loader publishes converted weights to it.
///
/// Execution implements this over the Storage Server and its read-only device mappings, giving
/// each weight as a tensor over retained storage on the device it serves from
/// (`ops::retained`): a weight already retained under the key is returned without reading
/// the checkpoint again, and a converted weight is published once. Host-only or profile loads
/// supply their own implementations (such as [`MetaWeights`]).
///
/// A loader and the builders made from it share one store, so the methods take `&self`; a store
/// that changes state keeps it behind its own lock or cell.
pub trait RetainedWeights {
    /// The weight retained under `key` as a tensor of `shape` elements of `key.dtype`, when the
    /// store already holds it.
    ///
    /// # Errors
    ///
    /// When the store cannot be queried, or holds another byte count under the key than `shape`
    /// elements take.
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>>;

    /// Publishes `bytes` as the storage of `key`, `shape` elements of `key.dtype`, and returns
    /// the read-only tensor over them.
    ///
    /// Publishing the same key twice is the caller's error; the store may reject it or return
    /// the tensor it already holds.
    ///
    /// # Errors
    ///
    /// When the store cannot keep the bytes.
    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> Result<Tensor>;

    /// A tensor of `shape` elements of `key.dtype` that the model writes after the load, all
    /// zero until it does, and never returned for a later key.
    ///
    /// Published storage is read-only on the device, so a table a model derives from its weights
    /// cannot live in it: the first launch that writes it faults. The store zeroes the storage
    /// itself, so no load produces or reads host bytes for the table, which may span gigabytes
    /// (a diffusion stack's modulation at every level of its schedule).
    ///
    /// # Errors
    ///
    /// When the store cannot hold the table.
    fn writable(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor>;

    /// Retains a group of weights computed on the device during loading (`outputs`), returning
    /// their tensors in order.
    ///
    /// When the store already retains every weight in `outputs`, `write` is not called and the
    /// retained tensors are returned directly. Device-backed stores override this method to
    /// synchronize device work and publish the outputs read-only so later ranks, sandboxes, and
    /// epochs map them without recomputing; the default implementation allocates writable storage
    /// via [`Self::writable`], invokes `write`, and returns the writable tensors without
    /// publishing (suitable only for host/meta/test stores).
    ///
    /// # Errors
    ///
    /// When the store cannot query, allocate, or publish any output, or `write` fails.
    fn derive(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        write: &mut dyn FnMut(&[Tensor]) -> Result<()>,
    ) -> Result<Vec<Tensor>> {
        let mut retained = Vec::with_capacity(outputs.len());
        let mut all_hit = true;
        for (key, shape) in outputs {
            if let Some(tensor) = self.retained(key, shape)? {
                retained.push(tensor);
            } else {
                all_hit = false;
                break;
            }
        }
        if all_hit {
            return Ok(retained);
        }

        let mut writable = Vec::with_capacity(outputs.len());
        for (key, shape) in outputs {
            writable.push(self.writable(key, shape)?);
        }
        write(&writable)?;
        Ok(writable)
    }
}

/// Retained storage of a profile run: every weight is a meta tensor, and nothing is read or
/// published.
///
/// A load over this store runs the same decisions over the shard headers as a load over a
/// device's store and reads no weight's payload, because every key is held already
/// ([`RetainedWeights::retained`] returns a meta tensor of the extents asked for), so the loader
/// never produces a weight's bytes. A key asked twice gives the same tensor, as a device store
/// returns a key it holds, so two modules that share a weight on the device share it here too;
/// a table the model writes after the load is a tensor of its own each time. Each tensor lies
/// at an address no other meta tensor takes ([`ops::meta_tensor`]).
///
/// What a load over it cannot give is a computed weight's **value**: a table a module derives
/// from its weights is a meta tensor like the rest. The shapes and element types decide the
/// kernels a model launches, and the values never enter a kernel key.
#[derive(Default)]
pub struct MetaWeights {
    /// The weights asked for so far, by key.
    held: RefCell<HashMap<WeightKey, Tensor>>,
    /// The weights the load reached, in its order, each with whether the model writes it after
    /// the load and its storage length in bytes.
    order: RefCell<Vec<(WeightKey, bool, u64)>>,
}

impl MetaWeights {
    /// A store no load has asked yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The checkpoint tensors the weights asked for so far are read from, as their keys name
    /// them: for a profile run's check that a load reaches every tensor a checkpoint holds. A
    /// table a module computes names itself and no checkpoint tensor, and a scalar a module
    /// reads beside a weight (a tensor scale) is no weight and is not named.
    pub fn tensors(&self) -> std::collections::BTreeSet<String> {
        self.held
            .borrow()
            .keys()
            .flat_map(|key| key.tensors.iter().cloned())
            .collect()
    }

    /// The weights the load reached, in its order, each with whether the model writes it after
    /// the load.
    pub fn into_order(self) -> Vec<(WeightKey, bool)> {
        self.order
            .into_inner()
            .into_iter()
            .map(|(key, writable, _)| (key, writable))
            .collect()
    }

    /// The weights the load reached, in its order, each with whether the model writes it after
    /// the load and its bytes: what a load of them on a device would take.
    pub fn into_loads(self) -> Vec<(WeightKey, bool, u64)> {
        self.order.into_inner()
    }

    fn record(&self, key: &WeightKey, shape: &Shape, writable: bool) {
        let length = key
            .dtype
            .storage_bytes(shape.elem_count())
            .map_or(u64::MAX, |bytes| bytes as u64);
        self.order
            .borrow_mut()
            .push((key.clone(), writable, length));
    }
}

impl RetainedWeights for MetaWeights {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        self.record(key, shape, false);
        if let Some(tensor) = self.held.borrow().get(key) {
            return Ok(Some(tensor.reshape(shape.clone())?));
        }

        let tensor = ops::meta_tensor(shape.clone(), key.dtype)?;
        self.held.borrow_mut().insert(key.clone(), tensor.clone());
        Ok(Some(tensor))
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, _bytes: &[u8]) -> Result<Tensor> {
        // Every key is held already, so a loader publishes nothing to this store; a caller that
        // publishes anyway gets the held tensor of the key.
        self.retained(key, shape)?
            .ok_or_else(|| Error::weight(&key.region(), "a meta store holds every key"))
    }

    fn writable(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        // A writable table is one load's own: it is never returned for a later key.
        self.record(key, shape, true);
        Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
    }
}

/// How many bytes the shard's header states `location` holds.
///
/// `Checkpoint::open` has checked the range against the tensor's extents and element width and
/// against the shard's length, so this is the length of the slice [`Checkpoint::bytes`] returns.
pub(crate) fn stored_bytes(location: &TensorLocation) -> u64 {
    location.bytes.1 - location.bytes.0
}
