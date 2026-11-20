//! Weights: the layout the reading operator declares, the key retained storage files them under,
//! and the loader that converts a checkpoint's tensors once.
//!
//! A loaded weight is a [`Tensor`]: over retained storage on the device a model serves from, over
//! host memory when a model is loaded on the CPU device, and a meta tensor when it is loaded for
//! a profile run. Modules reach the loader through a [`VarBuilder`], which
//! names their tensors by their path in the model.
//!
//! ## The layout
//!
//! [`WeightLayout`] is the reading operator's arrangement of the bytes, named by the operator and
//! filed with the weight. The checkpoint's own tensors are laid out per model framework (an
//! expert's gate and up projections are separate matrices, gate first); an operator that reads
//! one fused `[experts, 2·intermediate, hidden]` weight with the up projection first declares
//! [`WeightLayout::UP_GATE`] and the loader produces that arrangement from the checkpoint's
//! parts, once, before the bytes are published.
//!
//! ## The key
//!
//! Retained weights are keyed by exactly four inputs: the identity of every checkpoint file whose
//! bytes produced the weight, the element type the weight has after conversion, the layout name,
//! and the weight's region in its logical tensor. No kernel name or revision enters the key: a
//! kernel update keeps every retained weight. A change of element type, quantization, layout or
//! checkpoint therefore changes the key, and a change of an operator's kernel does not.
//!
//! ## Publishing
//!
//! Conversion happens here and nowhere else, and its output goes straight to retained storage
//! through [`RetainedWeights`], which execution implements over the Storage Server and its
//! device mappings and [`CpuWeights`] implements over host memory. `nn` owns no device memory: a
//! weight is the tensor the store returned for its key.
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

use sha2::{Digest, Sha256};
use tensor::{DType, Device, Shape, Tensor};

use super::super::shards::{FileIdentity, TensorLocation, numel};
use crate::error::{Error, Result};

/// The arrangement of a weight's bytes that its reading operator declares.
///
/// The names enter the retained key, so each one is a stable statement about layout, not about
/// the operator's kernel or tuning.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WeightLayout(&'static str);

impl WeightLayout {
    /// The checkpoint's own contiguous row-major arrangement, unchanged.
    pub const ROW_MAJOR: Self = Self("row_major");

    /// A routed expert's first projection: `[experts, 2·intermediate, hidden]`, up before gate.
    pub const UP_GATE: Self = Self("up_gate");

    /// A routed expert's second projection: `[experts, hidden, intermediate]`.
    pub const DOWN: Self = Self("down");

    /// A calibrated NVFP4 matrix's packed E2M1 values: `[rows, columns / 2]` U8, one byte per
    /// pair.
    pub const NVFP4_VALUES: Self = Self("nvfp4_values");

    /// The same values with their rows in [`ValueLayout::Shuffled`], an arrangement a product's
    /// kernel declares.
    ///
    /// [`ValueLayout::Shuffled`]: ops::fp4::ValueLayout::Shuffled
    pub const NVFP4_VALUES_SHUFFLED: Self = Self("nvfp4_values_shuffled");

    /// The same values with their rows in [`ValueLayout::GateFirst`].
    ///
    /// [`ValueLayout::GateFirst`]: ops::fp4::ValueLayout::GateFirst
    pub const NVFP4_VALUES_GATE_FIRST: Self = Self("nvfp4_values_gate_first");

    /// The same values with their rows in [`ValueLayout::InterleavedShuffled`].
    ///
    /// [`ValueLayout::InterleavedShuffled`]: ops::fp4::ValueLayout::InterleavedShuffled
    pub const NVFP4_VALUES_INTERLEAVED_SHUFFLED: Self = Self("nvfp4_values_interleaved_shuffled");

    /// A calibrated NVFP4 matrix's E4M3 block scales in the linear layout:
    /// `[rows, columns / 16]`.
    pub const NVFP4_SCALES_LINEAR: Self = Self("nvfp4_scales_linear");

    /// The same scales in [`ScaleLayout::Swizzled128X4`], a layout a product's kernel
    /// declares.
    ///
    /// [`ScaleLayout::Swizzled128X4`]: ops::fp4::ScaleLayout::Swizzled128X4
    pub const NVFP4_SCALES_SWIZZLED: Self = Self("nvfp4_scales_swizzled_128x4");

    /// The layout named `name`.
    pub const fn named(name: &'static str) -> Self {
        Self(name)
    }
}

impl fmt::Display for WeightLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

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

/// What retained storage files a weight under.
///
/// Its text ([`fmt::Display`]) is the name the store keeps the bytes by, so a field's spelling
/// there is fixed for as long as stored weights are to be found again.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightKey {
    /// The identity of every checkpoint file the weight was read from, in part order.
    pub files: Vec<FileIdentity>,
    /// The element type of the retained bytes.
    pub dtype: DType,
    /// The layout of the retained bytes.
    pub layout: WeightLayout,
    /// The checkpoint tensors' names, in fused order (one name for a plain region).
    pub tensors: Vec<String>,
    /// The first element of the weight's region in the logical tensor.
    pub start: u64,
    /// The extents of the region in the logical tensor.
    pub shape: Shape,
    /// The source rows' stride in elements, when the region is a strided sub-matrix. Two
    /// gatherings of one tensor differ in it, so they cannot collide in retained storage.
    pub stride: Option<u64>,
    /// What produced the bytes, for a weight no checkpoint file names.
    ///
    /// `None` for a weight read from a checkpoint, whose files and region are its provenance,
    /// and for a table of zeros the model writes after the load, which no store retains under
    /// its key ([`WeightLoader::writable_zeros`]); a computed weight states the class that
    /// computed it and a digest of the numbers it produced, so two producers that compute
    /// different tables under one name cannot share retained bytes.
    pub provenance: Option<Provenance>,
}

impl std::hash::Hash for WeightKey {
    /// Hashes every field equality compares; the tensor library's `Shape` is hashed by its
    /// extents, having no hash of its own.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.files.hash(state);
        self.dtype.hash(state);
        self.layout.hash(state);
        self.tensors.hash(state);
        self.start.hash(state);
        self.shape.dims().hash(state);
        self.stride.hash(state);
        self.provenance.hash(state);
    }
}

impl WeightKey {
    /// The region's text: the tensors, the element range and the extents, as diagnostics name a
    /// weight.
    pub(super) fn region(&self) -> String {
        let mut region = format!(
            "{}[{}..{}]{:?}",
            self.tensors.join("+"),
            self.start,
            self.start + numel(&self.shape),
            self.shape.dims()
        );
        if let Some(stride) = self.stride {
            region.push_str(&format!("|stride_{stride}"));
        }
        region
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
            "{files}|{}|{}|{}",
            ops::abi::name(self.dtype),
            self.layout,
            self.region()
        )?;

        if let Some(provenance) = &self.provenance {
            write!(formatter, "|{provenance}")?;
        }
        Ok(())
    }
}

/// Retained storage, as the loader publishes converted weights to it.
///
/// Execution implements this over the Storage Server and its read-only device mappings, giving
/// each weight as a tensor over retained storage on the device it serves from
/// (`ops::retained`): a weight already retained under the key is returned without reading
/// the checkpoint again, and a converted weight is published once. [`CpuWeights`] is the store of
/// a model loaded on the CPU device.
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
}

/// Retained storage on the CPU device: every published weight is a CPU tensor holding its bytes.
///
/// A model loaded through this store computes on the CPU device, where each fused operator runs
/// its formula in tensor operations: the load of a host check, and of the reference a device
/// check compares with.
#[derive(Default)]
pub struct CpuWeights {
    /// The weights published so far, by key.
    held: RefCell<HashMap<WeightKey, Tensor>>,
}

impl CpuWeights {
    /// A store that holds nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The keys of the weights published so far, in no particular order.
    pub fn keys(&self) -> Vec<WeightKey> {
        self.held.borrow().keys().cloned().collect()
    }
}

impl RetainedWeights for CpuWeights {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        match self.held.borrow().get(key) {
            Some(tensor) => Ok(Some(tensor.reshape(shape.clone())?)),
            None => Ok(None),
        }
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> Result<Tensor> {
        let tensor = Tensor::from_raw_buffer(bytes, key.dtype, shape.dims(), &Device::Cpu)?;

        self.held.borrow_mut().insert(key.clone(), tensor.clone());
        Ok(tensor)
    }

    fn writable(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        // A writable table is one load's own: it is never returned for a later key.
        Ok(Tensor::zeros(shape.dims(), key.dtype, &Device::Cpu)?)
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
}

impl RetainedWeights for MetaWeights {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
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
        Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
    }
}

/// One contiguous byte range of a checkpoint tensor that a weight's bytes are gathered from: the
/// tensor, and the range within the tensor's own bytes.
///
/// A load computes its spans from the shard headers alone, so every bound a device load checks
/// is checked by a meta load too, without a payload byte read; a device load then copies the
/// spans in order.
pub(crate) type Span<'c> = (&'c TensorLocation, std::ops::Range<usize>);

/// How many bytes the shard's header states `location` holds.
///
/// `Checkpoint::open` has checked the range against the tensor's extents and element width and
/// against the shard's length, so this is the length of the slice [`Checkpoint::bytes`] returns.
pub(crate) fn stored_bytes(location: &TensorLocation) -> u64 {
    location.bytes.1 - location.bytes.0
}
