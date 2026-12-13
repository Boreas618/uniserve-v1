//! Content-addressed retention of GPU-derived weights computed during `Model::open`.
//!
//! `hlse::Tensor::new` declares a model-lifetime weight computed on the device during
//! `Model::open` (for example fused-layer packed matrices, padded projections, or scale vectors).
//! Rather than allocating unretained process-private memory for each tensor as it is declared,
//! [`DerivedGraph`] records writes to open-time tensors lazily along with the cryptographic
//! provenance of every input weight, host buffer, kernel source, compile constant, and view.
//!
//! When `Model::open` succeeds ([`DerivedGraph::finalize_all`]), each live output (and its
//! connected write-group) is looked up in or published to the rank's [`weights::RetainedWeights`] store
//! through [`WeightLoader::derive`]:
//! - On a Storage Server hit (shadow sandbox, subsequent epochs, model-reloading generation
//!   updates that keep the same packing kernels), the tensors are mapped read-only in zero bytes
//!   and zero kernel launches, and intermediate dropped temporaries are never computed.
//! - On a miss (first cold start or after editing a packing kernel), the store allocates zeroed
//!   writable storage directly from the Storage Server, replays the recorded steps on the active
//!   execution stream, synchronizes, and publishes the outputs read-only.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use hlse::compute::Value;
use ops::LaunchGrid;
use ops::compute::{Arg, Module};
use sha2::{Digest, Sha256};
use tensor::{DType, Device, Layout, Shape, Tensor};
use weights::Provenance;
use weights::{CheckpointLoader, WeightKey, WeightLoader as _};

use crate::storage::allocation::Storage;
use platform::Background;

/// A pure view transformation applied to a pending open-time tensor.
#[derive(Clone, Debug)]
pub(super) enum ViewOp {
    Reshape(Vec<usize>),
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
    Transpose(usize, usize),
    Permute(Vec<usize>),
    BroadcastAs(Vec<usize>),
    ViewAs(DType),
}

impl ViewOp {
    /// Applies this view transformation to `tensor`.
    fn apply(&self, tensor: &Tensor) -> Result<Tensor, String> {
        match self {
            Self::Reshape(shape) => tensor
                .reshape(Shape::from(shape.clone()))
                .map_err(|error| format!("replaying reshape({shape:?}): {error}")),
            Self::Narrow { axis, start, len } => tensor
                .narrow(*axis, *start, *len)
                .map_err(|error| format!("replaying narrow({axis}, {start}, {len}): {error}")),
            Self::Transpose(first, second) => tensor
                .transpose(*first, *second)
                .map_err(|error| format!("replaying transpose({first}, {second}): {error}")),
            Self::Permute(dims) => tensor
                .permute(dims.clone())
                .map_err(|error| format!("replaying permute({dims:?}): {error}")),
            Self::BroadcastAs(shape) => tensor
                .broadcast_as(Shape::from(shape.clone()))
                .map_err(|error| format!("replaying broadcast_as({shape:?}): {error}")),
            Self::ViewAs(dtype) => tensor
                .view(*dtype)
                .map_err(|error| format!("replaying view_as({dtype:?}): {error}")),
        }
    }
}

/// Replays a sequence of view operations onto `base`.
fn apply_views(base: &Tensor, ops: &[ViewOp]) -> Result<Tensor, String> {
    let mut current = base.clone();
    for op in ops {
        current = op.apply(&current)?;
    }
    Ok(current)
}

/// A handle payload for a tensor allocated during `Model::open` whose storage is finalized once
/// `Model::open` completes.
///
/// The shared `cell` (`Arc<OnceLock<Tensor>>`) serves two purposes without walking handle tables:
/// 1. Cross-instance handle transfers (`Objects::transfer`) and derived views (`handles.derive`)
///    all share the same `Arc`, so `Arc::strong_count(&cell) > 1` at `finalize_all` identifies
///    with exact precision every buffer still held by any Wasm instance of the opened model.
/// 2. Once `finalize_all` sets `cell`, every surviving handle resolves directly to its read-only
///    retained tensor in O(1) via [`Self::as_bound`].
#[derive(Clone, Debug)]
pub(in crate::package) struct PendingView {
    pub(super) buffer: usize,
    pub(super) cell: Arc<OnceLock<Tensor>>,
    /// Cached view over `cell` when `views` is non-empty.
    resolved: OnceLock<Tensor>,
    /// Meta tensor mirroring the exact shape, strides, start offset, and dtype of this view.
    pub(super) meta: Tensor,
    /// Sequence of view ops from the base buffer to this view.
    pub(super) views: Vec<ViewOp>,
}

impl PendingView {
    /// Creates a derived view over the same pending buffer.
    pub(super) fn derive(&self, op: ViewOp, meta: Tensor) -> Self {
        let mut views = self.views.clone();
        views.push(op);
        Self {
            buffer: self.buffer,
            cell: Arc::clone(&self.cell),
            resolved: OnceLock::new(),
            meta,
            views,
        }
    }

    /// Returns the finalized tensor when the backing buffer has been populated.
    pub(super) fn as_bound(&self) -> Option<&Tensor> {
        let base = self.cell.get()?;
        if self.views.is_empty() {
            return Some(base);
        }
        if let Some(cached) = self.resolved.get() {
            return Some(cached);
        }
        let viewed = apply_views(base, &self.views).ok()?;
        let _ = self.resolved.set(viewed);
        self.resolved.get()
    }
}

/// An input tensor to a recorded open-time operation.
#[derive(Clone)]
pub(super) enum RecordedSource {
    /// A bound tensor with a known cryptographic origin digest (checkpoint weight, host buffer,
    /// or retained constant). Cloning `Tensor` keeps the underlying view alive even if the guest
    /// drops its handle before `finalize_all` runs.
    Bound { tensor: Tensor, origin: [u8; 32] },
    /// A pending buffer (and optional view) created earlier during this `Model::open`.
    Pending {
        buffer: usize,
        meta: Tensor,
        views: Vec<ViewOp>,
    },
}

/// One argument to a recorded `Module::launch` step.
#[derive(Clone)]
pub(super) enum RecordedArg {
    Read(RecordedSource),
    Write {
        buffer: usize,
        meta: Tensor,
        views: Vec<ViewOp>,
    },
    Clobber {
        buffer: usize,
        meta: Tensor,
        views: Vec<ViewOp>,
    },
    Integer(i128),
    Float(f64),
}

/// A recorded open-time device write operation.
enum Step {
    Launch {
        module: Module,
        grid: [u64; 3],
        args: Vec<RecordedArg>,
    },
    Copy {
        from: RecordedSource,
        to_buffer: usize,
        to_meta: Tensor,
        to_views: Vec<ViewOp>,
        to_dtype: DType,
    },
}

/// One open-time buffer tracked by [`DerivedGraph`].
struct PendingBuffer {
    shape: Vec<usize>,
    dtype: DType,
    cell: Arc<OnceLock<Tensor>>,
    /// Cache key for `Runtime::weights.tensors` (`open_tensor_{seq}`) so `PackageModel::reload` and
    /// `clone_instance` reuse the finalized tensor without re-running `open` kernels.
    open_key: Option<String>,
    /// True once materialized directly as a host->device constant or eager fallback.
    bypassed: bool,
    /// Origin digest assigned once materialized (for downstream derivations if finalized early).
    origin: Option<[u8; 32]>,
}

/// A connected component of pending buffers written by shared launches.
///
/// Multi-output kernels (such as `PackExperts`, where `PackSecond` uses `first_stream` as scratch
/// before `PackFirst` populates both `first_tiles` and `first_stream`) share one write-group so
/// all outputs of the group are looked up and published together with zero double allocation.
struct WriteGroup {
    /// Member buffer indices, kept sorted ascending.
    members: Vec<usize>,
    /// Recorded steps touching any member of this group, sorted by monotonic `step_seq`.
    steps: Vec<(u64, Step)>,
    /// Cached canonical SHA-256 digest of the group's complete computation DAG.
    digest: Option<[u8; 32]>,
    finalized: bool,
}

/// What one cache-miss replay of a write group computes over beside the weights it writes
/// (`DerivedGraph::run_group_on_miss`): the tensors of its buffers by index (its dead
/// temporaries, those of the dead groups it reads, and its writable live members), the zero fills
/// of the temporaries' device storage, and that storage, which is freed only after the replay's
/// stream ran and the fills completed.
///
/// Its fields drop in this order, tensors before the storage they view.
#[derive(Default)]
struct Scratch {
    tensors: HashMap<usize, Tensor>,
    fills: Vec<platform::Event<platform::Recording>>,
    storage: Vec<Arc<Storage>>,
}

/// Records and finalizes GPU-derived open-time weights for one `Model::open` call.
#[derive(Default)]
pub(super) struct DerivedGraph {
    buffers: Vec<PendingBuffer>,
    /// Union-find parent table over buffer indices.
    parent: Vec<usize>,
    groups: Vec<Option<WriteGroup>>,
    next_step: u64,
}

impl DerivedGraph {
    /// Allocates a new pending open-time buffer and returns its base [`PendingView`].
    pub(super) fn new_buffer(
        &mut self,
        shape: &[usize],
        dtype: DType,
        open_key: Option<String>,
    ) -> Result<PendingView, String> {
        let meta = ops::meta_tensor(Shape::from(shape.to_vec()), dtype)
            .map_err(|error| format!("declaring open-time tensor {shape:?} {dtype:?}: {error}"))?;
        let id = self.buffers.len();
        let cell = Arc::new(OnceLock::new());
        self.buffers.push(PendingBuffer {
            shape: shape.to_vec(),
            dtype,
            cell: Arc::clone(&cell),
            open_key,
            bypassed: false,
            origin: None,
        });
        self.parent.push(id);
        self.groups.push(Some(WriteGroup {
            members: vec![id],
            steps: Vec::new(),
            digest: None,
            finalized: false,
        }));
        Ok(PendingView {
            buffer: id,
            cell,
            resolved: OnceLock::new(),
            meta,
            views: Vec::new(),
        })
    }

    /// Returns whether `buffer` has no recorded steps yet and has not been finalized.
    pub(super) fn is_pristine(&mut self, buffer: usize) -> bool {
        let root = self.find(buffer);
        self.buffers
            .get(buffer)
            .is_some_and(|buf| !buf.bypassed && buf.cell.get().is_none())
            && self.groups[root]
                .as_ref()
                .is_some_and(|group| group.steps.is_empty() && !group.finalized)
    }

    /// Marks `buffer` as directly bound (e.g. a host->device constant published via
    /// `WeightLoader::constant`) and populates its shared cell and `opened` cache entry.
    pub(super) fn bind_direct(
        &mut self,
        buffer: usize,
        tensor: Tensor,
        origin: [u8; 32],
        opened: &mut HashMap<String, Tensor>,
    ) {
        let root = self.find(buffer);
        if let Some(buf) = self.buffers.get_mut(buffer) {
            buf.bypassed = true;
            buf.origin = Some(origin);
            let _ = buf.cell.set(tensor.clone());
            if let Some(key) = &buf.open_key {
                opened.insert(key.clone(), tensor);
            }
        }
        if let Some(group) = self.groups[root].as_mut() {
            group.finalized = true;
        }
    }

    /// Records a `Module::launch` writing one or more pending buffers.
    pub(super) fn record_launch(
        &mut self,
        module: Module,
        grid: [u64; 3],
        args: Vec<RecordedArg>,
    ) -> Result<(), String> {
        let written: Vec<usize> = args
            .iter()
            .filter_map(|arg| match arg {
                RecordedArg::Write { buffer, .. } | RecordedArg::Clobber { buffer, .. } => {
                    Some(*buffer)
                }
                _ => None,
            })
            .collect();
        let root = self.merge_all(&written)?;
        let seq = self.next_step;
        self.next_step += 1;
        let group = self.groups[root]
            .as_mut()
            .ok_or_else(|| "missing write group for pending buffer".to_owned())?;
        group.digest = None;
        group.steps.push((seq, Step::Launch { module, grid, args }));
        Ok(())
    }

    /// Records a device-to-device copy into a pending buffer.
    pub(super) fn record_copy(
        &mut self,
        from: RecordedSource,
        to_buffer: usize,
        to_meta: Tensor,
        to_views: Vec<ViewOp>,
        to_dtype: DType,
    ) -> Result<(), String> {
        let root = self.find(to_buffer);
        let seq = self.next_step;
        self.next_step += 1;
        let group = self.groups[root]
            .as_mut()
            .ok_or_else(|| "missing write group for pending buffer".to_owned())?;
        group.digest = None;
        group.steps.push((
            seq,
            Step::Copy {
                from,
                to_buffer,
                to_meta,
                to_views,
                to_dtype,
            },
        ));
        Ok(())
    }

    /// Finalizes every pending buffer still held by any Wasm instance at the end of `Model::open`,
    /// retaining them through `loader.derive` in deterministic creation order.
    pub(super) fn finalize_all(
        &mut self,
        background: &Background,
        loader: &CheckpointLoader<'_>,
        opened: &mut HashMap<String, Tensor>,
    ) -> Result<(), String> {
        let live: Vec<bool> = self
            .buffers
            .iter()
            .map(|buf| {
                !buf.bypassed && buf.cell.get().is_none() && Arc::strong_count(&buf.cell) > 1
            })
            .collect();

        for buffer in 0..self.buffers.len() {
            if !live[buffer] {
                continue;
            }
            let root = self.find(buffer);
            if self.groups[root]
                .as_ref()
                .is_none_or(|group| group.finalized)
            {
                continue;
            }
            let mut visiting = BTreeSet::new();
            self.finalize_group(background, root, &live, &mut visiting, loader, opened)?;
        }
        Ok(())
    }

    /// Eagerly materializes `buffer` (and its write-group) into writable device tables mid-`open`
    /// when a caller executes an untracked or host-visible operation (such as `read_bytes`, a
    /// collective, or a launch with an untracked input) before `Model::open` completes.
    pub(super) fn materialize_writable(
        &mut self,
        buffer: usize,
        loader: &CheckpointLoader<'_>,
        opened: &mut HashMap<String, Tensor>,
    ) -> Result<Tensor, String> {
        let mut visiting = BTreeSet::new();
        self.materialize_writable_inner(buffer, &mut visiting, loader, opened)
    }

    fn materialize_writable_inner(
        &mut self,
        buffer: usize,
        visiting: &mut BTreeSet<usize>,
        loader: &CheckpointLoader<'_>,
        opened: &mut HashMap<String, Tensor>,
    ) -> Result<Tensor, String> {
        if let Some(existing) = self.buffers[buffer].cell.get() {
            return Ok(existing.clone());
        }
        let root = self.find(buffer);
        if !visiting.insert(root) {
            return Err(format!(
                "cyclic derived weight dependency involving write group {root}"
            ));
        }
        // First materialize any external pending dependencies so inputs are ready.
        let deps = self.external_pending_deps(root);
        for dep in deps {
            if self.buffers[dep].cell.get().is_none() {
                self.materialize_writable_inner(dep, visiting, loader, opened)?;
            }
        }
        visiting.remove(&root);

        let members = self.groups[root]
            .as_ref()
            .ok_or_else(|| "missing write group for pending buffer".to_owned())?
            .members
            .clone();

        let mut bound_members: HashMap<usize, Tensor> = HashMap::with_capacity(members.len());
        for &m in &members {
            let buf = &self.buffers[m];
            let tensor = loader
                .writable_zeros(
                    &format!("open.eager.{m}"),
                    buf.dtype,
                    &Shape::from(buf.shape.clone()),
                )
                .map_err(|error| error.to_string())?;
            bound_members.insert(m, tensor);
        }

        // Execute the group's recorded steps into the writable tensors.
        let group = self.groups[root]
            .as_ref()
            .ok_or_else(|| "missing write group".to_owned())?;
        for (_, step) in &group.steps {
            self.execute_step(step, &bound_members)?;
        }

        for m in members {
            let tensor = bound_members
                .remove(&m)
                .ok_or_else(|| "missing materialized member".to_owned())?;
            let buf = &mut self.buffers[m];
            buf.bypassed = true;
            let _ = buf.cell.set(tensor.clone());
            if let Some(key) = &buf.open_key {
                opened.insert(key.clone(), tensor);
            }
        }
        if let Some(group) = self.groups[root].as_mut() {
            group.finalized = true;
        }
        self.buffers[buffer]
            .cell
            .get()
            .cloned()
            .ok_or_else(|| "buffer was not materialized".to_owned())
    }

    /// Finalizes `root` (and any unfinalized external live dependency groups first) through
    /// `loader.derive`, leaving dead intermediate temporaries unallocated on a Storage Server hit.
    fn finalize_group(
        &mut self,
        background: &Background,
        root: usize,
        live: &[bool],
        visiting: &mut BTreeSet<usize>,
        loader: &CheckpointLoader<'_>,
        opened: &mut HashMap<String, Tensor>,
    ) -> Result<(), String> {
        let root = self.find(root);
        if self.groups[root]
            .as_ref()
            .is_none_or(|group| group.finalized)
        {
            return Ok(());
        }
        if !visiting.insert(root) {
            return Err(format!(
                "cyclic derived weight dependency involving write group {root}"
            ));
        }

        // Finalize any external live dependency groups before calling `loader.derive` so their
        // `cell`s are already populated if this group misses cache.
        let deps = self.external_pending_deps(root);
        for dep in deps {
            let dep_root = self.find(dep);
            if dep_root == root {
                continue;
            }
            let dep_has_live = self.groups[dep_root]
                .as_ref()
                .is_some_and(|group| group.members.iter().any(|&m| live[m]));
            if dep_has_live {
                self.finalize_group(background, dep_root, live, visiting, loader, opened)?;
            }
        }
        visiting.remove(&root);

        let members = self.groups[root]
            .as_ref()
            .ok_or_else(|| "missing write group".to_owned())?
            .members
            .clone();
        let live_members: Vec<usize> = members.iter().copied().filter(|&m| live[m]).collect();
        let dead_members: Vec<usize> = members.iter().copied().filter(|&m| !live[m]).collect();

        // Compute deterministic per-output keys before entering `loader.derive`.
        let mut specs: Vec<(String, DType, Shape, Provenance)> =
            Vec::with_capacity(live_members.len());
        for (output_index, &buf_id) in live_members.iter().enumerate() {
            let digest = self.buffer_digest(buf_id)?;
            let buf = &self.buffers[buf_id];
            specs.push((
                format!("open.derived.{output_index}"),
                buf.dtype,
                Shape::from(buf.shape.clone()),
                Provenance::computed("package::derive", &digest),
            ));
        }
        let output_refs: Vec<(&str, DType, &Shape, Provenance)> = specs
            .iter()
            .map(|(name, dtype, shape, prov)| (name.as_str(), *dtype, shape, *prov))
            .collect();

        // Capture immutable read-only view of the graph for the miss closure; on a cache hit
        // this closure is never invoked.
        let mut write_error: Option<String> = None;
        let retained = loader
            .derive(&output_refs, &mut |writable_live| {
                let outcome = self.run_group_on_miss(
                    background,
                    root,
                    &live_members,
                    &dead_members,
                    writable_live,
                );
                match outcome {
                    Ok(()) => Ok(()),
                    Err(reason) => {
                        write_error = Some(reason.clone());
                        Err(weights::Error::Weight {
                            tensor: specs
                                .first()
                                .map_or_else(|| "open.derived".to_owned(), |(n, ..)| n.clone()),
                            problem: reason,
                        })
                    }
                }
            })
            .map_err(|error| write_error.unwrap_or_else(|| error.to_string()))?;

        for (buf_id, (tensor, key)) in live_members.into_iter().zip(retained) {
            let buf = &mut self.buffers[buf_id];
            buf.origin = Some(weight_origin(&key));
            let _ = buf.cell.set(tensor.clone());
            if let Some(open_key) = &buf.open_key {
                opened.insert(open_key.clone(), tensor);
            }
        }
        if let Some(group) = self.groups[root].as_mut() {
            group.finalized = true;
        }
        Ok(())
    }

    /// Executes `root`'s recorded steps on a Storage Server cache miss, allocating ephemeral
    /// scratch storage only for dead intermediate temporaries and freeing it after synchronizing
    /// the active stream.
    fn run_group_on_miss(
        &self,
        background: &Background,
        root: usize,
        live_members: &[usize],
        dead_members: &[usize],
        writable_live: &[Tensor],
    ) -> Result<(), String> {
        let mut scratch = Scratch::default();
        let mut visited_dead: BTreeSet<usize> = BTreeSet::new();
        let mut visiting_dead: BTreeSet<usize> = BTreeSet::new();

        // Populate dead external dependency groups recursively in topological order.
        self.materialize_dead_deps(
            background,
            root,
            &mut visited_dead,
            &mut visiting_dead,
            &mut scratch,
        )?;

        // Allocate transient scratch for any dead members inside `root` itself.
        for &dead in dead_members {
            self.alloc_ephemeral(background, dead, &mut scratch)?;
        }

        // Bind live members to the writable tensors supplied by `WeightStore::derive`.
        for (&buf_id, tensor) in live_members.iter().zip(writable_live.iter()) {
            scratch.tensors.insert(buf_id, tensor.clone());
        }

        let group = self.groups[root]
            .as_ref()
            .ok_or_else(|| "missing write group".to_owned())?;
        for (_, step) in &group.steps {
            self.execute_step(step, &scratch.tensors)?;
        }

        // Synchronize only the active CUDA stream (not the entire device) before dropping any
        // ephemeral device storage so no kernel still reads freed scratch buffers.
        let Scratch {
            tensors,
            fills,
            storage,
        } = scratch;
        if !storage.is_empty() {
            if let Some(stream) = ops::context::current_stream() {
                stream
                    .synchronize()
                    .map_err(|error| format!("synchronizing derived weight scratch: {error}"))?;
            } else if let Ok(Some(device)) = ops::compute::device() {
                ops::cuda(device.0 as usize)
                    .synchronize()
                    .map_err(|error| format!("synchronizing derived weight scratch: {error}"))?;
            }
            for fill in fills {
                fill.wait()
                    .map_err(|error| format!("completing derived temporary zero: {error}"))?;
            }
        }
        drop(tensors);
        drop(storage);
        Ok(())
    }

    /// Recursively computes any unmaterialized dead external dependency groups into
    /// `scratch`'s tensors.
    fn materialize_dead_deps(
        &self,
        background: &Background,
        group_root: usize,
        visited: &mut BTreeSet<usize>,
        visiting: &mut BTreeSet<usize>,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let deps = self.external_pending_deps_const(group_root);
        for dep in deps {
            if self.buffers[dep].cell.get().is_some() || scratch.tensors.contains_key(&dep) {
                continue;
            }
            let dep_root = self.find_const(dep);
            if dep_root == group_root {
                continue;
            }
            if visiting.contains(&dep_root) {
                return Err(format!(
                    "cyclic derived weight dependency involving dead group {dep_root}"
                ));
            }
            if !visited.insert(dep_root) {
                continue;
            }
            visiting.insert(dep_root);
            self.materialize_dead_deps(background, dep_root, visited, visiting, scratch)?;
            visiting.remove(&dep_root);

            let dep_group = self.groups[dep_root]
                .as_ref()
                .ok_or_else(|| "missing dead dependency group".to_owned())?;
            for &member in &dep_group.members {
                self.alloc_ephemeral(background, member, scratch)?;
            }
            for (_, step) in &dep_group.steps {
                self.execute_step(step, &scratch.tensors)?;
            }
        }
        Ok(())
    }

    /// Allocates zero-initialized transient device storage for a dead intermediate buffer during
    /// a cache-miss replay (`load_model_weights` enters a 0-byte `ops::Context` region, so
    /// temporary scratch allocates directly via `Storage::linear` rather than `ops::empty`).
    ///
    /// The tensor is bound in `scratch` under `buf_id`, and the storage and zero fill it takes
    /// are kept there until the replay ends.
    fn alloc_ephemeral(
        &self,
        background: &Background,
        buf_id: usize,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let buf = &self.buffers[buf_id];
        let shape = Shape::from(buf.shape.clone());
        let tensor = match ops::compute::device() {
            Ok(Some(device)) => {
                let elem = ops::abi::bytes(buf.dtype).ok_or_else(|| {
                    format!(
                        "derived temporary of {} has no whole-byte width",
                        ops::abi::name(buf.dtype)
                    )
                })? as usize;
                let bytes = shape
                    .elem_count()
                    .checked_mul(elem)
                    .ok_or_else(|| format!("derived temporary {:?} overflows", buf.shape))?;
                let storage = Storage::linear(background, device, bytes.max(1))
                    .map_err(|error| format!("allocating derived temporary: {error}"))?;
                if bytes > 0 {
                    // Reuse the active execution stream so zeroing is ordered ahead of the
                    // replay kernels without creating a fresh stream or stalling per buffer.
                    let stream = ops::context::current_stream().ok_or_else(|| {
                        "allocating derived temporary requires an active CUDA stream".to_owned()
                    })?;
                    let zeroed = storage
                        .lease()
                        .slice(0, bytes as u64)
                        .map_err(|error| format!("slicing derived temporary lease: {error}"))?;
                    let event = platform::fill_u8(&zeroed, 0, &stream)
                        .map_err(|error| format!("zeroing derived temporary: {error}"))?;
                    scratch.fills.push(event);
                }
                let tensor = ops::retained(
                    &storage.lease(),
                    shape,
                    buf.dtype,
                    &ops::cuda(device.0 as usize),
                )
                .map_err(|error| error.to_string())?;
                scratch.storage.push(storage);
                tensor
            }
            Ok(None) => ops::meta_tensor(shape, buf.dtype).map_err(|error| error.to_string())?,
            Err(_) => {
                Tensor::zeros(shape, buf.dtype, &Device::Cpu).map_err(|error| error.to_string())?
            }
        };
        scratch.tensors.insert(buf_id, tensor);
        Ok(())
    }

    /// Executes one recorded `Step` against `local` (the writable/ephemeral buffers of this
    /// replay) and already-populated `self.buffers[i].cell`s.
    fn execute_step(&self, step: &Step, local: &HashMap<usize, Tensor>) -> Result<(), String> {
        let active_device = super::cuda::active_device();
        let resolve_pending = |buf_id: usize, views: &[ViewOp]| -> Result<Tensor, String> {
            let base = local
                .get(&buf_id)
                .or_else(|| self.buffers[buf_id].cell.get())
                .ok_or_else(|| format!("derived dependency buffer {buf_id} is not materialized"))?;
            apply_views(base, views)
        };
        let resolve_source = |source: &RecordedSource| -> Result<Tensor, String> {
            match source {
                RecordedSource::Bound { tensor, .. } => {
                    if matches!(tensor.device(), Device::Cpu)
                        && let Some(device) = &active_device
                    {
                        return tensor.to_device(device).map_err(|error| {
                            format!("moving recorded host operand to device: {error}")
                        });
                    }
                    Ok(tensor.clone())
                }
                RecordedSource::Pending { buffer, views, .. } => resolve_pending(*buffer, views),
            }
        };

        match step {
            Step::Launch { module, grid, args } => {
                let mut operands = Vec::with_capacity(args.len());
                for arg in args {
                    operands.push(match arg {
                        RecordedArg::Read(source) => {
                            let tensor = resolve_source(source)?;
                            Some(ops::operand(&tensor).map_err(|error| error.to_string())?)
                        }
                        RecordedArg::Write { buffer, views, .. }
                        | RecordedArg::Clobber { buffer, views, .. } => {
                            let tensor = resolve_pending(*buffer, views)?;
                            Some(ops::operand(&tensor).map_err(|error| error.to_string())?)
                        }
                        RecordedArg::Integer(_) | RecordedArg::Float(_) => None,
                    });
                }

                let mut launched = Vec::with_capacity(args.len());
                for (arg, operand) in args.iter().zip(&operands) {
                    launched.push(match (arg, operand) {
                        (RecordedArg::Read(_), Some(operand)) => Arg::Read(operand),
                        (
                            RecordedArg::Write { .. } | RecordedArg::Clobber { .. },
                            Some(operand),
                        ) => Arg::Write(operand),
                        (RecordedArg::Float(value), _) => Arg::F64(*value),
                        (RecordedArg::Integer(value), _) => {
                            match (i64::try_from(*value), u64::try_from(*value)) {
                                (Ok(v), _) => Arg::I64(v),
                                (_, Ok(v)) => Arg::U64(v),
                                _ => {
                                    return Err(format!(
                                        "recorded integer {value} fits no launch parameter"
                                    ));
                                }
                            }
                        }
                        _ => return Err("mismatched recorded launch argument".to_owned()),
                    });
                }

                let grid = LaunchGrid::new(*grid).map_err(|error| error.to_string())?;
                ops::compute::launch(module, grid, &mut launched).map_err(|error| error.to_string())
            }
            Step::Copy {
                from,
                to_buffer,
                to_views,
                to_dtype,
                ..
            } => {
                let dst = resolve_pending(*to_buffer, to_views)?;
                let src = resolve_source(from)?;
                let src = match src.device() {
                    Device::Cpu => src
                        .to_device(dst.device())
                        .map_err(|error| format!("copy to device: {error}"))?,
                    _ => src,
                };
                let src = src
                    .to_dtype(*to_dtype)
                    .map_err(|error| format!("copy to dtype: {error}"))?;
                super::cuda::run_copy_strided(&src, &dst)
            }
        }
    }

    /// Computes the deterministic SHA-256 digest identifying `buf_id`'s exact output bytes.
    fn buffer_digest(&mut self, buf_id: usize) -> Result<[u8; 32], String> {
        let mut visiting = BTreeSet::new();
        self.buffer_digest_inner(buf_id, &mut visiting)
    }

    fn buffer_digest_inner(
        &mut self,
        buf_id: usize,
        visiting: &mut BTreeSet<usize>,
    ) -> Result<[u8; 32], String> {
        if let Some(origin) = self.buffers[buf_id].origin {
            return Ok(origin);
        }
        let root = self.find(buf_id);
        let group_digest = self.group_digest_inner(root, visiting)?;
        let member_index = self.groups[root]
            .as_ref()
            .and_then(|group| group.members.iter().position(|&m| m == buf_id))
            .ok_or_else(|| format!("buffer {buf_id} missing from its write group"))?;

        let mut hasher = Sha256::new();
        hasher.update(b"hlse::derived_out::v1\0");
        hasher.update(group_digest);
        hasher.update((member_index as u64).to_le_bytes());
        Ok(hasher.finalize().into())
    }

    /// Computes and caches the canonical SHA-256 digest of write-group `root`'s complete recipe.
    fn group_digest_inner(
        &mut self,
        root: usize,
        visiting: &mut BTreeSet<usize>,
    ) -> Result<[u8; 32], String> {
        let root = self.find(root);
        if let Some(digest) = self.groups[root].as_ref().and_then(|group| group.digest) {
            return Ok(digest);
        }
        if !visiting.insert(root) {
            return Err(format!(
                "cyclic derived weight dependency involving write group {root}"
            ));
        }

        // Precompute digests for all external pending inputs first so we can hash `root` without
        // overlapping borrows.
        let deps = self.external_pending_deps(root);
        let mut dep_digests: HashMap<usize, [u8; 32]> = HashMap::with_capacity(deps.len());
        for dep in deps {
            dep_digests.insert(dep, self.buffer_digest_inner(dep, visiting)?);
        }
        visiting.remove(&root);

        let group = self.groups[root]
            .as_ref()
            .ok_or_else(|| "missing write group".to_owned())?;
        let member_pos = |buf_id: usize| -> Result<u64, String> {
            group
                .members
                .iter()
                .position(|&m| m == buf_id)
                .map(|pos| pos as u64)
                .ok_or_else(|| format!("buffer {buf_id} not in group {root}"))
        };

        let mut hasher = Sha256::new();
        hasher.update(b"hlse::derived::v1\0");
        hasher.update((group.members.len() as u64).to_le_bytes());
        for &m in &group.members {
            let buf = &self.buffers[m];
            hash_str(&mut hasher, ops::abi::name(buf.dtype));
            hash_usize_slice(&mut hasher, &buf.shape);
        }

        hasher.update((group.steps.len() as u64).to_le_bytes());
        for (_, step) in &group.steps {
            match step {
                Step::Launch { module, grid, args } => {
                    hasher.update(b"launch\0");
                    hash_module(&mut hasher, module);
                    for dim in grid {
                        hasher.update(dim.to_le_bytes());
                    }
                    hasher.update((args.len() as u64).to_le_bytes());
                    for arg in args {
                        match arg {
                            RecordedArg::Read(source) => {
                                hasher.update(b"r\0");
                                self.hash_source(
                                    &mut hasher,
                                    root,
                                    source,
                                    &member_pos,
                                    &dep_digests,
                                )?;
                            }
                            RecordedArg::Write { buffer, meta, .. } => {
                                hasher.update(b"w\0");
                                hasher.update(member_pos(*buffer)?.to_le_bytes());
                                hash_view(&mut hasher, meta.layout(), meta.dtype());
                            }
                            RecordedArg::Clobber { buffer, meta, .. } => {
                                hasher.update(b"c\0");
                                hasher.update(member_pos(*buffer)?.to_le_bytes());
                                hash_view(&mut hasher, meta.layout(), meta.dtype());
                            }
                            RecordedArg::Integer(v) => {
                                hasher.update(b"i\0");
                                hasher.update(v.to_le_bytes());
                            }
                            RecordedArg::Float(v) => {
                                hasher.update(b"f\0");
                                hasher.update(v.to_bits().to_le_bytes());
                            }
                        }
                    }
                }
                Step::Copy {
                    from,
                    to_buffer,
                    to_meta,
                    to_dtype,
                    ..
                } => {
                    hasher.update(b"copy\0");
                    self.hash_source(&mut hasher, root, from, &member_pos, &dep_digests)?;
                    hasher.update(member_pos(*to_buffer)?.to_le_bytes());
                    hash_view(&mut hasher, to_meta.layout(), to_meta.dtype());
                    hash_str(&mut hasher, ops::abi::name(*to_dtype));
                }
            }
        }

        let digest: [u8; 32] = hasher.finalize().into();
        if let Some(group) = self.groups[root].as_mut() {
            group.digest = Some(digest);
        }
        Ok(digest)
    }

    fn hash_source(
        &self,
        hasher: &mut Sha256,
        root: usize,
        source: &RecordedSource,
        member_pos: &impl Fn(usize) -> Result<u64, String>,
        dep_digests: &HashMap<usize, [u8; 32]>,
    ) -> Result<(), String> {
        match source {
            RecordedSource::Bound { tensor, origin } => {
                hasher.update(b"b\0");
                hasher.update(origin);
                hash_view(hasher, tensor.layout(), tensor.dtype());
            }
            RecordedSource::Pending { buffer, meta, .. } => {
                if self.find_const(*buffer) == root {
                    hasher.update(b"s\0");
                    hasher.update(member_pos(*buffer)?.to_le_bytes());
                } else {
                    hasher.update(b"p\0");
                    let digest = dep_digests
                        .get(buffer)
                        .ok_or_else(|| format!("missing digest for dependency {buffer}"))?;
                    hasher.update(digest);
                }
                hash_view(hasher, meta.layout(), meta.dtype());
            }
        }
        Ok(())
    }

    /// External pending buffers read by steps of `root` (excluding intra-group reads).
    fn external_pending_deps(&mut self, root: usize) -> Vec<usize> {
        let root = self.find(root);
        self.external_pending_deps_const(root)
    }

    fn external_pending_deps_const(&self, root: usize) -> Vec<usize> {
        let Some(group) = self.groups[root].as_ref() else {
            return Vec::new();
        };
        let mut seen = BTreeSet::new();
        let mut deps = Vec::new();
        let mut note = |source: &RecordedSource| {
            if let RecordedSource::Pending { buffer, .. } = source
                && self.find_const(*buffer) != root
                && seen.insert(*buffer)
            {
                deps.push(*buffer);
            }
        };
        for (_, step) in &group.steps {
            match step {
                Step::Launch { args, .. } => {
                    for arg in args {
                        if let RecordedArg::Read(source) = arg {
                            note(source);
                        }
                    }
                }
                Step::Copy { from, .. } => note(from),
            }
        }
        deps
    }

    fn find(&mut self, mut id: usize) -> usize {
        while self.parent[id] != id {
            let grand = self.parent[self.parent[id]];
            self.parent[id] = grand;
            id = grand;
        }
        id
    }

    fn find_const(&self, mut id: usize) -> usize {
        while self.parent[id] != id {
            id = self.parent[id];
        }
        id
    }

    /// Merges the write-groups of `buffers`, keeping `members` sorted ascending and `steps`
    /// sorted by `step_seq`.
    fn merge_all(&mut self, buffers: &[usize]) -> Result<usize, String> {
        let Some(&first) = buffers.first() else {
            return Err("recorded launch writes no pending buffer".to_owned());
        };
        let mut root = self.find(first);
        for &other in &buffers[1..] {
            let other_root = self.find(other);
            if other_root == root {
                continue;
            }
            let (keep, merge) = if root < other_root {
                (root, other_root)
            } else {
                (other_root, root)
            };
            self.parent[merge] = keep;
            let merged = self.groups[merge]
                .take()
                .ok_or_else(|| "write group already merged".to_owned())?;
            let target = self.groups[keep]
                .as_mut()
                .ok_or_else(|| "target write group missing".to_owned())?;
            target.members.extend(merged.members);
            target.members.sort_unstable();
            target.steps.extend(merged.steps);
            target.steps.sort_by_key(|(seq, _)| *seq);
            target.digest = None;
            root = keep;
        }
        Ok(root)
    }
}

/// Cryptographic origin digest of a checkpoint weight loaded under `key`.
pub(super) fn weight_origin(key: &WeightKey) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"hlse::origin::weight\0");
    hasher.update(key.to_string().as_bytes());
    hasher.finalize().into()
}

/// Cryptographic origin digest of host-computed bytes (`Tensor::host`, `Tensor::normal`, or a
/// published constant).
pub(super) fn bytes_origin(tag: &[u8], dtype: DType, shape: &[usize], bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"hlse::origin::bytes\0");
    hasher.update(tag);
    hasher.update(b"\0");
    hash_str(&mut hasher, ops::abi::name(dtype));
    hash_usize_slice(&mut hasher, shape);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Hashes a kernel module's canonical source files and compile constants (excluding toolchain
/// path identity so moving a sysroot without editing packing kernel sources still hits retained
/// Storage Server entries).
fn hash_module(hasher: &mut Sha256, module: &Module) {
    if let Some(request) = ops::compute::request(module.key()) {
        hasher.update(b"src\0");
        hash_str(hasher, builder::Kind::of(&request.source).name());
        hash_str(hasher, request.source.module());
        if let Some(kernel) = request.source.kernel() {
            hasher.update([1]);
            hash_str(hasher, kernel);
        } else {
            hasher.update([0]);
        }
        let files = request.source.files();
        hasher.update((files.len() as u64).to_le_bytes());
        for file in files {
            hash_str(hasher, &file.path);
            hash_str(hasher, &file.text);
        }
        hasher.update((request.constants.len() as u64).to_le_bytes());
        for (name, value) in &request.constants {
            hash_str(hasher, name);
            hash_value(hasher, value);
        }
    } else {
        hasher.update(b"key\0");
        hash_str(hasher, module.key().as_str());
    }
}

fn hash_value(hasher: &mut Sha256, value: &Value<String>) {
    match value {
        Value::Integer(v) => {
            hasher.update([1]);
            hasher.update(v.to_le_bytes());
        }
        Value::Float(v) => {
            hasher.update([2]);
            hasher.update(v.to_bits().to_le_bytes());
        }
        Value::Bool(v) => {
            hasher.update([3, u8::from(*v)]);
        }
        Value::Text(s) => {
            hasher.update([4]);
            hash_str(hasher, s);
        }
        Value::List(list) => {
            hasher.update([5]);
            hasher.update((list.len() as u64).to_le_bytes());
            for item in list {
                hasher.update(item.to_le_bytes());
            }
        }
        Value::Type { name, aligned } => {
            hasher.update([6, u8::from(*aligned)]);
            hash_str(hasher, name);
        }
    }
}

fn hash_view(hasher: &mut Sha256, layout: &Layout, dtype: DType) {
    hash_str(hasher, ops::abi::name(dtype));
    hasher.update((layout.start_offset() as u64).to_le_bytes());
    hash_usize_slice(hasher, layout.dims());
    hash_usize_slice(hasher, layout.stride());
}

fn hash_str(hasher: &mut Sha256, text: &str) {
    hasher.update((text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
}

fn hash_usize_slice(hasher: &mut Sha256, values: &[usize]) {
    hasher.update((values.len() as u64).to_le_bytes());
    for &value in values {
        hasher.update((value as u64).to_le_bytes());
    }
}
