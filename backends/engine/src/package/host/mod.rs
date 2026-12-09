//! The device backends for model and kernel packages:
//!
//! - [`TensorHost`] (`device = "cuda"`): composes independent lifecycle/lock domains —
//!   [`open::WeightState`] (checkpoint files, persistent weight cache, and open-only
//!   [`open::OpenSession`]), [`step::StepScope`] (single-step borrowed runtime buffers),
//!   [`backends::RequestStore`] (`Scheduler`), [`CompareState`] (`sanitizer::CompareHook`), and
//!   optional [`backends::ProbeStack`] (NVTX/probe bracketing).
//! - [`ShapeHost`] (`device = "meta"`): leaf CPU [`shape::MetaTensor`] views for shape discovery
//!   and `Model::next`, executing through the exact same unified WASM wire-protocol decoders and
//!   borrow-checked [`backends`] dispatch layer as [`TensorHost`].

mod backends;
mod derived;
mod files;
mod launch;
mod open;
mod shape;
mod step;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use hlse::abi;
use hlse::mesh::{Axis, DeviceMesh};
use hlse::progress::Acceptance;
use ops::family::ExpertOrder;
use ops::{ExpertExchange, ForwardBatch};
use registry::{Access, Argument, Extent, Handle, Handles, Koid, ObjectEntry, Objects, Term, koid};
use service::lock;
use tensor::{DType, Shape, Tensor};
use weights::{CheckpointLoader, WeightLoader as _};

use crate::runner::model::Sampling;
use crate::storage::context::StateField;
use crate::storage::pool::View;

pub(crate) use backends::{RequestStore, tensor_objects};
pub(crate) use files::Files;
pub(crate) use launch::compare::{CompareState, DeferredCompare, parts as compare_parts};
pub(crate) use shape::ShapeHost;
pub(crate) use step::{LentPages, Overwritten, StepBorrow};

use backends::ProbeStack;
use open::{LoaderPtr, Read, StoredRead, WeightState};
use step::StepScope;

/// Looks up a [`Slot`] payload stored in `handles` under `"Tensor"`.
pub(super) fn slot_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<&Slot> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<Slot>)
}

/// The bytes of its storage a tensor of `dtype` laid out from element `start` with `dims` and
/// `strides` reaches: from its first element to past its last, none for a tensor of no element.
/// A view of a tensor reaches no byte its source does not.
pub(super) fn extent(start: usize, dims: &[usize], strides: &[usize], dtype: DType) -> Extent {
    let last = dims
        .iter()
        .zip(strides)
        .map(|(&extent, &stride)| extent.saturating_sub(1).saturating_mul(stride))
        .fold(start, usize::saturating_add);
    // A byte holds two `F4` elements: the first element's byte is the one it starts in.
    let first = match dtype.size_in_bytes() {
        Some(size) => start.saturating_mul(size),
        None => start / 2,
    };
    let end = if dims.contains(&0) {
        first
    } else {
        dtype
            .storage_bytes(last.saturating_add(1))
            .unwrap_or(usize::MAX)
    };
    Extent {
        offset: first as u64,
        length: end.saturating_sub(first) as u64,
    }
}

/// The bytes of its storage a slot's tensor reaches ([`extent`]); a declared tensor reaches the
/// bytes of its shape, which its storage will hold.
pub(super) fn slot_extent(slot: &Slot) -> Extent {
    match slot {
        Slot::Declared { shape, dtype } => extent(0, shape, &contiguous_strides(shape), *dtype),
        Slot::Bound(tensor) | Slot::Opened(tensor, _) => extent(
            tensor.layout().start_offset(),
            tensor.dims(),
            tensor.stride(),
            tensor.dtype(),
        ),
        Slot::Pending(pending) => extent(
            pending.meta.layout().start_offset(),
            pending.meta.dims(),
            pending.meta.stride(),
            pending.meta.dtype(),
        ),
    }
}

/// Lends the instance whose table `handles` is a [`Slot`] payload under `"Tensor"`, its bytes
/// ([`slot_extent`]) with `access`, until `term` ends. A full table lends nothing: the handle `0`,
/// which names nothing, and every use of which is refused.
fn lend_tensor(
    handles: &mut Handles<ObjectEntry>,
    slot: Slot,
    access: Access,
    term: Term,
) -> Handle {
    let extent = slot_extent(&slot);
    handles
        .lend(
            Objects::TENSOR_INTERFACE,
            ObjectEntry::payload(slot),
            extent,
            access,
            term,
        )
        .unwrap_or(0)
}

/// Lends the instance a [`Slot`] payload under `"Tensor"` with `access` until it ends: a tensor
/// it made, or one the base keeps for it.
pub(super) fn adopt_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Term::Mount)
}

/// Lends the instance a [`Slot`] payload under `"Tensor"` with `access` for the call in progress.
pub(super) fn lend_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Term::Call)
}

/// Names a view of `source`'s tensor for the instance: of its storage, within the bytes `source`
/// names, with its access and term (`Handles::derive`). A tensor of storage of its own (a reshape
/// of a strided source, which copies) is no view: it is lent as a tensor of its own, with the
/// source's access and term.
pub(super) fn derive_slot(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    slot: Slot,
) -> Result<Handle, String> {
    let info = handles.info(source).map_err(|fault| fault.to_string())?;
    let shared = match (slot_ref(handles, source), &slot) {
        (Some(Slot::Pending(of)), Slot::Pending(view)) => of.buffer == view.buffer,
        (Some(of), view) => match (of.as_bound(), view.as_bound()) {
            (Some(of), Some(view)) => of.same_storage(view),
            _ => false,
        },
        _ => false,
    };
    let extent = slot_extent(&slot);
    let payload = ObjectEntry::payload(slot);
    let named = if shared {
        handles.derive(source, payload, extent, info.access)
    } else {
        handles.lend(info.interface, payload, extent, info.access, info.term)
    };
    named.map_err(|fault| fault.to_string())
}

/// Replaces the [`Slot`] payload at a writable handle `handle`.
pub(super) fn rebind_slot(
    handles: &mut Handles<ObjectEntry>,
    handle: Handle,
    slot: Slot,
) -> Result<(), String> {
    handles
        .rebind(
            handle,
            Objects::TENSOR_INTERFACE,
            ObjectEntry::payload(slot),
        )
        .map(drop)
        .map_err(|fault| fault.to_string())
}

/// Whether `one` and `other` are the same view: of the same storage, with the same layout and
/// element type.
fn same_view(one: &Tensor, other: &Tensor) -> bool {
    one.same_storage(other) && one.layout() == other.layout() && one.dtype() == other.dtype()
}

/// Takes a [`Slot`] payload out of `handles`.
pub(super) fn take_slot(
    handles: &mut Handles<ObjectEntry>,
    handle: Handle,
) -> Result<Slot, String> {
    handles
        .take(handle, Objects::TENSOR_INTERFACE)
        .map_err(|fault| fault.to_string())?
        .into_payload::<Slot>()
        .ok_or_else(|| format!("no tensor is named {handle}"))
}

/// Materializes a zero-element `Slot::Declared` tensor (`shape.contains(&0)`) on the active
/// device (or meta when no execution context is installed) with zero device allocation and zero
/// DMA.
pub(super) fn empty_declared(shape: &[usize], dtype: DType) -> Result<Tensor, String> {
    let device = launch::active_device().unwrap_or_else(ops::meta);
    ops::unread(dtype, &device)
        .and_then(|empty| {
            empty
                .reshape(Shape::from(shape.to_vec()))
                .map_err(Into::into)
        })
        .map_err(|error| error.to_string())
}

/// A serving model instance that an update's prepared model runs its compared reference kernels
/// in.
pub(crate) trait Replaced: Send + Sync {
    /// Whether the replaced model's registry (its deployment module or `hlse-builtins`)
    /// registers a kernel covering `key`.
    fn has_reference(&self, key: &str) -> bool;

    /// Runs the kernel `key` resolved by the replaced model's registry over `arguments`, lending
    /// tensor slots from `tensors` and advancing `launched`; returns `Ok(Some("module"))` when
    /// served by the replaced deployment module, `Ok(Some("base"))` when served by
    /// `hlse-builtins`, or `Ok(None)` when no covering kernel is registered.
    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
        step: &StepBorrow,
    ) -> Result<Option<&'static str>, String>;
}

/// The tensor library's element type of a package's element type.
pub(crate) fn element(dtype: hlse::tensor::DType) -> DType {
    match dtype {
        hlse::tensor::DType::Bf16 => DType::BF16,
        hlse::tensor::DType::F16 => DType::F16,
        hlse::tensor::DType::F32 => DType::F32,
        hlse::tensor::DType::Fp8 => DType::F8E4M3,
        hlse::tensor::DType::I32 => DType::I32,
        hlse::tensor::DType::I64 => DType::I64,
        hlse::tensor::DType::U32 => DType::U32,
        hlse::tensor::DType::U8 => DType::U8,
        hlse::tensor::DType::I16 => DType::I16,
        hlse::tensor::DType::F64 => DType::F64,
        hlse::tensor::DType::I8 => DType::I8,
        hlse::tensor::DType::E8m0 => DType::F8E8M0,
    }
}

/// The element type of a boundary code.
pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    abi::dtype_of(code)
        .map(element)
        .ok_or_else(|| format!("no element type has the code {code}"))
}

/// The fields each layer of `context` keeps, as the model declared them.
pub(crate) fn declared_fields(context: &hlse::context::Context) -> Vec<StateField> {
    context
        .fields()
        .iter()
        .map(|(name, dtype, dims)| StateField {
            name: name.clone(),
            dtype: element(*dtype),
            dims: dims.clone(),
        })
        .collect()
}

/// A package's element type of the tensor library's element type, the inverse of [`element`].
pub(crate) fn package_element(dtype: DType) -> Result<hlse::tensor::DType, String> {
    match dtype {
        DType::BF16 => Ok(hlse::tensor::DType::Bf16),
        DType::F16 => Ok(hlse::tensor::DType::F16),
        DType::F32 => Ok(hlse::tensor::DType::F32),
        DType::F8E4M3 => Ok(hlse::tensor::DType::Fp8),
        DType::I32 => Ok(hlse::tensor::DType::I32),
        DType::I64 => Ok(hlse::tensor::DType::I64),
        DType::U32 => Ok(hlse::tensor::DType::U32),
        DType::U8 => Ok(hlse::tensor::DType::U8),
        DType::I16 => Ok(hlse::tensor::DType::I16),
        DType::F64 => Ok(hlse::tensor::DType::F64),
        DType::I8 => Ok(hlse::tensor::DType::I8),
        DType::F8E8M0 => Ok(hlse::tensor::DType::E8m0),
        other => Err(format!(
            "{other:?} has no element type at the module boundary"
        )),
    }
}

/// The boundary code of an element type.
pub(crate) fn code(dtype: DType) -> Result<u32, String> {
    package_element(dtype).map(abi::dtype_code)
}

/// Row-major contiguous element strides for `shape`.
pub(super) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// What a handle of a [`TensorHost`] names: a bound tensor, a declared temporary whose storage
/// is allocated on first write, a bound open-time tensor with cryptographic provenance, or a
/// pending open-time derived tensor whose storage is finalized when `Model::open` completes.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared { shape: Vec<usize>, dtype: DType },
    Bound(Tensor),
    Opened(Tensor, [u8; 32]),
    Pending(Box<derived::PendingView>),
}

impl Slot {
    /// Borrows the underlying bound `Tensor` when materialized.
    pub(super) fn as_bound(&self) -> Option<&Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound(),
            Self::Declared { .. } => None,
        }
    }

    /// Consumes this slot into its bound `Tensor` when materialized.
    pub(super) fn into_bound(self) -> Option<Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound().cloned(),
            Self::Declared { .. } => None,
        }
    }
}

/// A bridged argument list and its `(caller_handle, callee_handle, written)` lending records.
pub(super) type BridgedArguments = (Vec<Argument>, Vec<(u32, u32, bool)>);

/// The method of the `Kernel` interface that launches a kernel of a module on an argument list.
pub(crate) const LAUNCH_ARGUMENTS: u32 = 1;

/// A context lending's tensors in the order `hlse::context` reads them, each read-only or
/// writable: what both hosts lend a kernel, the rank its bound tensors and the meta host tensors
/// of their shapes, so the two cannot disagree on what a kernel may write.
pub(crate) struct Lending<const N: usize> {
    access: [Access; N],
}

impl<const N: usize> Lending<N> {
    /// Lends `tensors` in the lending's order through `lend`, each with its access; a tensor
    /// the step does not bind (`None`) is handle zero, the unbound tensor.
    pub(crate) fn lend<T>(
        &self,
        tensors: [Option<T>; N],
        mut lend: impl FnMut(T, Access) -> u32,
    ) -> Vec<u32> {
        tensors
            .into_iter()
            .zip(self.access)
            .map(|(tensor, access)| tensor.map_or(0, |tensor| lend(tensor, access)))
            .collect()
    }
}

/// `hlse::context::Pages`: the field's entries, its block scales and written flags
/// (writable), the rows' tables, lengths, span offsets and query counts and the tokens' slots
/// (read-only), the kernel workspace (writable), the writable bits of the rows' tables
/// (read-only), and the step's entries of a verification's drafts (writable).
pub(crate) const PAGES: Lending<11> = Lending {
    access: [
        Access::Write,
        Access::Write,
        Access::Write,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Write,
        Access::Read,
        Access::Write,
    ],
};

/// `hlse::context::Field`: the requests' span offsets, lengths, pages, checkpoints and
/// checkpoint pages (read-only), the field's view of the device arena (writable), the page after
/// each token and the requests' query counts (read-only).
pub(crate) const FIELD: Lending<8> = Lending {
    access: [
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Write,
        Access::Read,
        Access::Read,
    ],
};

/// Each appended context whose fields a kernel borrowed in the profile run, by name.
pub(crate) type Paged = BTreeSet<String>;

/// Request record fields read by model packages.
#[derive(Clone, Debug, Default)]
pub(super) struct Record {
    pub(crate) extra: HashMap<String, String>,
    /// The record of a media request (`Request::media`); `None` for a token request.
    pub(crate) media: Option<Arc<hlse::request::Media>>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
    pub(crate) prompt: u64,
    /// The positions whose results reached the host (`Request::computed`).
    pub(crate) computed: u64,
    /// The positions the request's steps still on the device may commit at most
    /// (`Request::in_flight`).
    pub(crate) in_flight: u64,
}

pub(super) fn record_field(record: Option<&Record>, field: u32) -> u64 {
    use hlse::base::RequestField;
    match RequestField::from_wire(field) {
        Some(RequestField::Generated) => record.map_or(0, |record| record.generated),
        Some(RequestField::Pending) => record.map_or(0, |record| record.pending),
        Some(RequestField::Prompt) => record.map_or(0, |record| record.prompt),
        Some(RequestField::Computed) => record.map_or(0, |record| record.computed),
        Some(RequestField::InFlight) => record.map_or(0, |record| record.in_flight),
        _ => 0,
    }
}

/// Whether `device` is the ops meta device (`kind == "meta"`).
pub(super) fn is_meta_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "meta", .. }
    )
}

/// Whether `device` is a real CUDA device (`kind == "cuda"`).
pub(super) fn is_cuda_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "cuda", .. }
    )
}

/// The CUDA device host of a model's instance on a rank (`device = "cuda"`).
///
/// Composes distinct lifecycle and lock domains directly without raw pointer fields or
/// `unsafe impl Send`:
/// - `weights`: checkpoint metadata, persistent [`Read`] weight cache, and ephemeral `Model::open`
///   [`open::OpenSession`] (dropped once `open` finishes).
/// - `step`: single-step borrowed runtime buffers and context tables ([`StepScope`]).
/// - `requests`: independent [`RequestStore`] lock domain registered as `Scheduler`.
/// - `compare`: independent [`CompareState`] lock domain registered as `CompareHook`.
/// - `probe`: optional independent [`ProbeStack`] lock domain registered as `Objects::set_probe`.
pub(crate) struct TensorHost {
    weights: WeightState,
    step: StepScope,
    requests: RequestStore,
    compare: Arc<CompareState>,
    probe: Option<Arc<Mutex<ProbeStack>>>,
    /// The handles of each compiled module, by key: one in the table of each module instance
    /// that compiled it.
    module_handles: HashMap<String, Vec<Handle>>,
    mesh: DeviceMesh,
    order: ExpertOrder,
    axes: Option<Vec<Axis>>,
}

impl TensorHost {
    /// Creates a CUDA device host serving checkpoint `files`.
    pub(crate) fn new(files: Files) -> Self {
        Self {
            weights: WeightState::new(files),
            step: StepScope::default(),
            requests: RequestStore::new(),
            compare: Arc::new(CompareState::new()),
            probe: None,
            module_handles: HashMap::new(),
            mesh: DeviceMesh::WHOLE,
            order: ExpertOrder::new(),
            axes: None,
        }
    }

    pub(crate) fn placed(mut self, mesh: DeviceMesh, order: ExpertOrder) -> Self {
        self.mesh = mesh;
        self.order = order;
        self
    }

    pub(crate) fn bracketing(mut self, functions: Vec<String>) -> Self {
        self.probe =
            (!functions.is_empty()).then(|| Arc::new(Mutex::new(ProbeStack::new(functions))));
        self
    }

    /// Binds the rank's place in each block of the model that holds it.
    pub(crate) fn placed_in(mut self, blocks: BTreeMap<String, DeviceMesh>) -> Self {
        self.weights.set_blocks(Some(blocks));
        self
    }

    /// Binds the speculative draft count exposed through `Checkpoint::drafts`.
    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.weights.set_drafts(drafts);
        self
    }

    /// Binds how the deployment's verifications accept drafts, exposed through
    /// `Checkpoint::acceptance`.
    pub(crate) fn with_acceptance(mut self, acceptance: Acceptance) -> Self {
        self.weights.set_acceptance(acceptance);
        self
    }

    pub(super) fn requests_store(&self) -> RequestStore {
        self.requests.clone()
    }

    pub(crate) fn compare_state(&self) -> Arc<CompareState> {
        Arc::clone(&self.compare)
    }

    pub(super) fn probe_stack(&self) -> Option<Arc<Mutex<ProbeStack>>> {
        self.probe.as_ref().map(Arc::clone)
    }

    fn reopened(files: Files, read: Read) -> Self {
        Self {
            weights: WeightState::reopened(files, read),
            ..Self::new(Files::default())
        }
    }

    /// Runs `collective` along `axis` of the forward in progress.
    pub(super) fn along(
        &self,
        axis: Axis,
        collective: impl FnOnce() -> ops::Result<()>,
    ) -> Result<(), String> {
        match self.position(axis)? {
            None => collective().map_err(|error| error.to_string()),
            Some(position) => ops::collective::along(position, collective)
                .and_then(|inner| inner)
                .map_err(|error| error.to_string()),
        }
    }

    /// Partitions the forwards that follow along `axes` ([`Self::position`]).
    pub(crate) fn partition(&mut self, axes: Option<Vec<Axis>>) {
        self.axes = axes;
    }

    /// The place of `axis` among the axes the forward in progress is partitioned along, `None`
    /// for a forward of one axis, whose collectives go along it.
    pub(super) fn position(&self, axis: Axis) -> Result<Option<usize>, String> {
        let Some(axes) = &self.axes else {
            return Ok(None);
        };
        axes.iter()
            .position(|stated| *stated == axis)
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "a collective along the {axis:?} axis of a forward partitioned along {axes:?}"
                )
            })
    }

    /// Runs `body` while borrowing the step's runtime buffers (`batch`, `pages`, `exchange`,
    /// `state`, `overwritten`, `sampling`), unconditionally clearing [`StepScope`] on normal
    /// return, early `?` error, or unwind so no borrowed pointer can ever outlive this frame.
    pub(crate) fn with_step<R>(
        host: &Arc<Mutex<Self>>,
        batch: &ForwardBatch,
        pages: Vec<LentPages<'_>>,
        exchange: Option<&ExpertExchange>,
        (state, overwritten): (Option<&View>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
        body: impl FnOnce() -> R,
    ) -> R {
        struct Cleanup<'a>(&'a Arc<Mutex<TensorHost>>);
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                lock(self.0).clear_step();
            }
        }
        // SAFETY: `Cleanup` lives on this stack frame and clears `self.step` before this
        // function returns or unwinds, so every borrowed reference outlives `StepBorrow`.
        let borrow =
            unsafe { StepBorrow::new(batch, (pages, exchange), (state, overwritten), sampling) };
        lock(host).step.begin_step(borrow);
        let _cleanup = Cleanup(host);
        body()
    }

    /// What this host was lent for the step in progress, which a compared call's reference
    /// kernel reads ([`Replaced::launch_reference`]).
    pub(crate) fn lent_step(&self) -> StepBorrow {
        self.step.clone_borrow()
    }

    /// Runs `body` with RAII cleanup guaranteeing [`Self::end_lending`] executes on normal return,
    /// early `?` error, or unwind.
    pub(crate) fn with_lending<R>(
        host: &Arc<Mutex<Self>>,
        registry: &mut registry::Registry,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        struct Cleanup<'a> {
            host: &'a Arc<Mutex<TensorHost>>,
            registry: &'a mut registry::Registry,
        }
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                lock(self.host).end_lending(self.registry.objects_mut().handles_mut());
            }
        }
        let cleanup = Cleanup { host, registry };
        body(cleanup.registry)
    }

    /// Runs `body` while lending `loader` for `Model::open`, dropping the ephemeral
    /// [`open::OpenSession`] and clearing all lent handles via [`Self::end_lending`] before
    /// returning or unwinding.
    pub(crate) fn with_loader<R>(
        host: &Arc<Mutex<Self>>,
        registry: &mut registry::Registry,
        loader: &CheckpointLoader<'_>,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        // SAFETY: `loader` outlives `Self::with_lending`, whose stack `Drop` guard clears
        // `weights.session` (holding `LoaderPtr`) in `end_lending` before returning or unwinding.
        let ptr = unsafe { LoaderPtr::new(loader) };
        lock(host).weights.begin_open(ptr);
        Self::with_lending(host, registry, body)
    }

    /// Runs `body` while borrowing `step` (renamed through `renamed`) for a reference-kernel
    /// comparison call, dropping `Option<StepBorrow>` atomically before returning or unwinding.
    pub(crate) fn with_reference<R>(
        host: &Arc<Mutex<Self>>,
        step: &StepBorrow,
        renamed: &[(Koid, Koid)],
        body: impl FnOnce() -> R,
    ) -> R {
        struct Cleanup<'a>(&'a Arc<Mutex<TensorHost>>);
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                lock(self.0).step.end_reference();
            }
        }
        lock(host).step.begin_reference(step, renamed);
        let _cleanup = Cleanup(host);
        body()
    }

    /// Finalizes all live open-time derived weights through the lent loader.
    pub(crate) fn finalize_open(&mut self) -> Result<(), String> {
        self.weights.finalize_open()
    }

    /// Clears transient per-step runtime references and auxiliary domains without ending call
    /// handles (used by [`Self::with_step`] before `with_lending` finalizes handles).
    fn clear_step(&mut self) {
        self.step.clear();
        self.requests.clear();
        self.compare.clear();
        if let Some(probe) = &self.probe {
            lock(probe).clear();
        }
    }

    /// Ends all lent runtime references, open session state, probe/compare/request state, and
    /// call-scoped handles for the completed call.
    pub(crate) fn end_lending(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.weights.finish_open(handles);
        self.clear_step();
        handles.end_call();
    }

    pub(crate) fn lend_content(&mut self, present: Koid, fields: Vec<(String, Tensor, Access)>) {
        self.step.lend_content(present, fields);
    }

    pub(crate) fn lend_rows(&mut self, present: Option<Koid>) {
        self.step.lend_rows(present);
    }

    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.step.kept_rows()
    }

    pub(super) fn outputs(&self, handles: &Handles<ObjectEntry>, written: &[u32]) -> Vec<u32> {
        self.step.outputs(handles, written)
    }

    pub(super) fn index_plane(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Option<&(Tensor, usize)> {
        self.step.index_plane(handles, handle)
    }

    pub(crate) fn record_launch(&mut self) {
        self.step.record_launch();
    }

    pub(crate) fn launched_count(&self) -> u64 {
        self.step.launched_count()
    }

    pub(crate) fn tensor<'a>(
        &self,
        handles: &'a Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<&'a Tensor, String> {
        match slot_ref(handles, handle) {
            Some(slot) => slot
                .as_bound()
                .ok_or_else(|| format!("tensor {handle} is read before any kernel wrote it")),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// Returns the bound `Tensor` for `handle`, eagerly materializing an unfinalized pending
    /// open-time buffer or zero-element declared temporary if needed.
    pub(super) fn resolve_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = slot_ref(handles, handle)
            && shape.contains(&0)
        {
            return empty_declared(shape, *dtype);
        }
        self.weights.materialize_if_pending(handles, handle)?;
        self.tensor(handles, handle).cloned()
    }

    pub(super) fn storage(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = slot_ref(handles, handle) {
            let (shape, dtype) = (shape.clone(), *dtype);
            let made = if let Ok(loader) = self.weights.loader() {
                loader
                    .writable_zeros(&format!("open.tensor.{handle}"), dtype, &Shape::from(shape))
                    .map_err(|error| error.to_string())?
            } else if shape.contains(&0) {
                empty_declared(&shape, dtype)?
            } else {
                ops::empty(Shape::from(shape), dtype).map_err(|error| error.to_string())?
            };
            self.bind(handles, handle, made)?;
        } else {
            self.weights.materialize_if_pending(handles, handle)?;
        }
        self.tensor(handles, handle).cloned()
    }

    pub(super) fn bind(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        tensor: Tensor,
    ) -> Result<(), String> {
        self.weights.on_bind(handle, &tensor);
        rebind_slot(handles, handle, Slot::Bound(tensor))
    }

    /// The present half of a context of the step, on `device`: a tensor of no elements at no
    /// address, which reads and writes nothing.
    pub(crate) fn present(device: &tensor::Device) -> Result<Tensor, String> {
        ops::unread(DType::U8, device).map_err(|error| error.to_string())
    }

    pub(crate) fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: Tensor,
        access: Access,
    ) -> u32 {
        lend_slot(handles, Slot::Bound(tensor), access)
    }

    /// Consumes an output tensor handle returned by a model call.
    ///
    /// Zero-element declared temporaries (`shape.contains(&0)`, e.g. `MtpChain::propose_steps`
    /// with 0 draft steps) have no elements for any kernel to write and materialize directly to
    /// an empty zero-allocation tensor, while non-empty unwritten temporaries still fail loudly.
    pub(crate) fn take(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        self.weights.materialize_if_pending(handles, handle)?;
        match take_slot(handles, handle)? {
            Slot::Declared { shape, dtype } if shape.contains(&0) => empty_declared(&shape, dtype),
            slot => slot
                .into_bound()
                .ok_or_else(|| format!("output {handle} was never written")),
        }
    }

    pub(crate) fn replace(&mut self, serving: Option<&Arc<dyn Replaced>>) {
        self.compare.replace(serving);
    }

    pub(crate) fn reopened_from(
        &mut self,
        files: Files,
        bracketed: Vec<String>,
        mesh: DeviceMesh,
        order: ExpertOrder,
    ) -> Self {
        let replaced = self.compare.replaced_weak();
        let blocks = self.weights.blocks().cloned();
        let opened = self.weights.take_read();
        let mut host = Self::reopened(files, opened)
            .bracketing(bracketed)
            .placed(mesh, order);
        host.compare = Arc::new(CompareState::with_replaced(replaced));
        host.weights.set_blocks(blocks);
        host
    }

    /// Creates an independent host view sharing this host's cached device tensors without
    /// consuming them, for concurrent graph capture instances on the same device.
    pub(crate) fn cloned_from(
        &self,
        files: Files,
        bracketed: Vec<String>,
        mesh: DeviceMesh,
        order: ExpertOrder,
    ) -> Self {
        let replaced = self.compare.replaced_weak();
        let blocks = self.weights.blocks().cloned();
        let opened = self.weights.clone_read();
        let mut host = Self::reopened(files, opened)
            .bracketing(bracketed)
            .placed(mesh, order);
        host.compare = Arc::new(CompareState::with_replaced(replaced));
        host.weights.set_blocks(blocks);
        host
    }

    pub(crate) fn prepare_logits(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        hidden: &Tensor,
    ) -> u32 {
        self.step.reset_launched();
        self.lend(handles, hidden.clone(), Access::Read)
    }

    /// Begins a call with per-row request records served through the independent [`RequestStore`].
    pub(crate) fn begin_requests(&mut self, records: Vec<Record>) -> Vec<hlse::request::Request> {
        self.requests.begin(records)
    }

    /// Begins a call of one media request served through the independent [`RequestStore`].
    pub(crate) fn begin_media_call(&mut self, record: Record) -> [hlse::request::Request; 1] {
        self.step.reset_launched();
        self.requests.begin_one(record)
    }

    /// Ends a call [`Self::begin_media_call`] began: no request is lent past it.
    pub(crate) fn end_media_call(&mut self) {
        self.requests.clear();
    }

    pub(crate) fn prepare_encode_content(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        backings: &[crate::storage::context::ContextLayout],
        payload: &Tensor,
        fields: &[(String, Tensor)],
    ) -> (Vec<(String, u32, u32)>, [hlse::request::Request; 1]) {
        self.step.reset_launched();
        let contexts = backings
            .iter()
            .map(|ctx| {
                if ctx.is_content() {
                    let past = self.lend(handles, payload.clone(), Access::Read);
                    let present = fields
                        .first()
                        .map(|(_, t)| self.lend(handles, t.clone(), Access::Write))
                        .unwrap_or(0);
                    if let Some(identity) = koid(handles, present) {
                        self.lend_content(
                            identity,
                            fields
                                .iter()
                                .map(|(name, t)| (name.clone(), t.clone(), Access::Write))
                                .collect(),
                        );
                    }
                    (ctx.name.clone(), past, present)
                } else {
                    (ctx.name.clone(), 0, 0)
                }
            })
            .collect();
        let request = self.requests.begin_one(Record::default());
        (contexts, request)
    }

    pub(super) fn bridge_arguments(
        &mut self,
        arguments: &[Argument],
        caller: &Handles<ObjectEntry>,
        callee: &mut Handles<ObjectEntry>,
    ) -> Result<BridgedArguments, String> {
        let mut lent = Vec::new();
        let mut listed = Vec::with_capacity(arguments.len());
        for argument in arguments {
            listed.push(match argument {
                Argument::Read(handle) | Argument::Write(handle) | Argument::Clobber(handle) => {
                    let slot = slot_ref(caller, *handle)
                        .cloned()
                        .ok_or_else(|| format!("no tensor is named {handle}"))?;
                    let written = !matches!(argument, Argument::Read(_));
                    let access = if written { Access::Write } else { Access::Read };
                    let there = lend_slot(callee, slot, access);
                    lent.push((*handle, there, written));
                    match argument {
                        Argument::Write(_) => Argument::Write(there),
                        Argument::Clobber(_) => Argument::Clobber(there),
                        _ => Argument::Read(there),
                    }
                }
                other => other.clone(),
            });
        }
        Ok((listed, lent))
    }

    pub(super) fn return_bridged(
        &mut self,
        lent: Vec<(u32, u32, bool)>,
        made: Result<Vec<u32>, String>,
        key: &str,
        caller: &mut Handles<ObjectEntry>,
        callee: &mut Handles<ObjectEntry>,
    ) -> Result<(), String> {
        for (handle, there, written) in lent {
            let slot = take_slot(callee, there).ok();
            let rebound = match (
                slot.as_ref().and_then(Slot::as_bound),
                slot_ref(caller, handle).and_then(Slot::as_bound),
            ) {
                (Some(returned), Some(held)) => !same_view(returned, held),
                (Some(_), _) => true,
                (None, _) => slot.is_some(),
            };
            if written
                && rebound
                && let Some(slot) = slot
            {
                rebind_slot(caller, handle, slot)?;
            }
        }
        let made =
            made.map_err(|error| format!("{key}, as the replaced module computes it: {error}"))?;
        if !made.is_empty() {
            for handle in made {
                let _ = take_slot(callee, handle);
            }
            return Err(format!(
                "{key}, as the replaced module computes it, made tensors, which a comparison of \
                 its two sides cannot lend"
            ));
        }
        Ok(())
    }
}

/// The rank's place in the model's block `block`, which `blocks` binds for a model placed by its
/// blocks (`Checkpoint::mesh`).
pub(super) fn block_mesh(
    blocks: Option<&BTreeMap<String, DeviceMesh>>,
    block: &str,
) -> Result<DeviceMesh, String> {
    let blocks = blocks.ok_or_else(|| {
        format!("the model is one whole block, and no block `{block}` places this rank")
    })?;
    blocks
        .get(block)
        .copied()
        .ok_or_else(|| format!("the deployment places this rank in no block `{block}`"))
}

#[cfg(test)]
mod tests;
