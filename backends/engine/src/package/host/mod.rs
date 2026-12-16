//! Flat device runtimes for model and kernel packages:
//!
//! - [`Runtime`] (`device = "cuda"`): directly owns checkpoint files, cached weights, active
//!   `Model::open` loader/derived-graph state, active step borrows, independent [`RequestStore`]
//!   (`Scheduler`), independent [`Compare`] (`sanitizer::CompareHook`), and optional [`ProbeStack`]
//!   (NVTX/probe bracketing).
//! - [`Meta`] (`device = "meta"`): leaf CPU [`meta::MetaTensor`] views for shape discovery and
//!   `Model::next`, sharing the single [`wire`] WASM wire-protocol decoder and borrow checker.

mod compare;
mod cuda;
mod derived;
mod files;
mod meta;
mod wire;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use hlse::abi;
use hlse::mesh::{Axis, DeviceMesh};
use hlse::progress::Acceptance;
use ops::family::ExpertOrder;
use ops::{ExpertExchange, ForwardBatch};
use registry::{
    Access, Argument, Extent, Handle, Handles, Koid, Lifetime, ObjectEntry, Objects, koid,
};
use service::lock;
use tensor::{DType, Shape, Tensor};
use weights::{CheckpointLoader, WeightLoader as _};

use crate::runner::model::Sampling;
use crate::storage::context::StateField;
use crate::storage::pool::{Blocks, View};

pub(crate) use compare::{Compare, PostCompare, parts as compare_parts};
pub(crate) use files::Files;
pub(crate) use meta::Meta;
pub(crate) use wire::{RequestStore, runtime_objects};

use derived::DerivedGraph;
use platform::Background;
use wire::ProbeStack;

/// Stack-scoped RAII teardown guard for [`Runtime`] step/reference frames.
struct RuntimeGuard<'a>(&'a Arc<Mutex<Runtime>>, fn(&mut Runtime));

impl Drop for RuntimeGuard<'_> {
    fn drop(&mut self) {
        (self.1)(&mut lock(self.0));
    }
}

/// A content-keyed context's lent fields: each `(field_name, tensor, access)` entry
/// `Tensor::context_content` returns.
pub(super) type ContentFields = Vec<(String, Tensor, Access)>;

thread_local! {
    /// Nesting depth of active cached-reopen `Model::open` calls on the current thread
    /// (`PackageModel::open_cached_instance`). Enables both the model's `Runtime` and any
    /// base-dispatched `Kernels` `Runtime` invoked during cached reopen to short-circuit
    /// open-time `compute::module` / `launch` / `plan` calls without touching gen-0
    /// `SourceScope::sources()`.
    static CACHED_REOPEN_DEPTH: Cell<usize> = const { Cell::new(0) };

    /// Typed side-channel capturing the first transient GPU/storage memory-pressure `ops::Error`
    /// observed across the Wasm host-import boundary (`Result<_, String>`) inside an active
    /// [`HostOpsFaultScope`] (`PackageModel::attempt`), covering both the model's [`Runtime`] and
    /// any nested kernel-package [`Runtime`] invoked during that call.
    static HOST_OPS_FAULT: RefCell<Option<Option<::ops::Error>>> = const { RefCell::new(None) };
}

/// RAII frame preserving typed transient memory-pressure [`ops::Error`] values across the
/// string-typed Wasm ABI boundary. Restores any outer frame unconditionally on normal return or
/// unwind.
pub(crate) struct HostOpsFaultScope {
    previous: Option<Option<::ops::Error>>,
}

impl HostOpsFaultScope {
    /// Extracts the typed transient memory-pressure [`ops::Error`] captured inside this scope, if
    /// any host import failed with CUDA OOM or storage quota pressure.
    pub(crate) fn take(&mut self) -> Option<::ops::Error> {
        HOST_OPS_FAULT.with(|slot| slot.borrow_mut().as_mut().and_then(Option::take))
    }
}

impl Drop for HostOpsFaultScope {
    fn drop(&mut self) {
        HOST_OPS_FAULT.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Enters a [`HostOpsFaultScope`] on the current thread so Wasm host-import errors preserve typed
/// transient memory pressure without substring matching.
pub(crate) fn capture_ops_fault() -> HostOpsFaultScope {
    let previous = HOST_OPS_FAULT.with(|slot| (*slot.borrow_mut()).replace(None));
    HostOpsFaultScope { previous }
}

fn stash_transient_ops_error(error: ::ops::Error) {
    if crate::error::ops_error_is_transient_memory_pressure(&error) {
        HOST_OPS_FAULT.with(|slot| {
            if let Some(captured) = slot.borrow_mut().as_mut()
                && captured.is_none()
            {
                *captured = Some(error);
            }
        });
    }
}

/// Records `error` into the active [`HostOpsFaultScope`] when it carries typed transient memory
/// pressure, returning its display string for the Wasm host-import ABI.
pub(crate) fn record_ops_error(error: ::ops::Error) -> String {
    let message = error.to_string();
    stash_transient_ops_error(error);
    message
}

/// Prefixed variant of [`record_ops_error`] preserving the host-import error message context.
pub(crate) fn record_ops_error_ctx(prefix: &str, error: ::ops::Error) -> String {
    let message = format!("{prefix}: {error}");
    stash_transient_ops_error(error);
    message
}

/// Recovers any typed [`ops::Error`] inside `tensor::Error` and records transient memory pressure.
pub(crate) fn record_tensor_error_ctx(prefix: &str, error: tensor::Error) -> String {
    let message = format!("{prefix}: {error}");
    stash_transient_ops_error(::ops::Error::from(error));
    message
}

/// Records any typed transient memory-pressure error inside `weights::Error`.
pub(crate) fn record_weights_error(error: weights::Error) -> String {
    let message = error.to_string();
    match error {
        weights::Error::Ops(ops_error) => stash_transient_ops_error(ops_error),
        weights::Error::Tensor(tensor_error) => {
            stash_transient_ops_error(::ops::Error::from(tensor_error));
        }
        _ => {}
    }
    message
}

/// RAII guard marking the current thread inside a cached `PackageModel::open_cached_instance`
/// reopen (`clone_instance` / `reload`). Restores depth unconditionally on normal return or unwind.
pub(crate) struct CachedReopenGuard;

impl Drop for CachedReopenGuard {
    fn drop(&mut self) {
        CACHED_REOPEN_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// Enters cached-reopen mode for the current thread until the returned guard drops.
pub(crate) fn enter_cached_reopen() -> CachedReopenGuard {
    CACHED_REOPEN_DEPTH.with(|depth| depth.set(depth.get() + 1));
    CachedReopenGuard
}

pub(super) fn in_cached_reopen() -> bool {
    CACHED_REOPEN_DEPTH.with(|depth| depth.get() > 0)
}

/// An appended context lent to a step: the identity of its present half, its cache blocks and
/// the field names the model declared, in declaration order.
pub(crate) type LentPages<'a> = (Koid, &'a Blocks, Vec<String>);

/// Where one overwritten context lies in the page columns lent to a forward
/// (`ops::ForwardBatch::state_pages`).
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    /// The identity of the context's present half, which every instance's handle of it shares.
    pub(crate) present: Koid,
    /// The page row of its first layer's first field: layer `l`'s field `f` is row
    /// `row + l * fields + f`.
    pub(crate) row: usize,
    /// Each layer's fields' names, elements of one state and element types, in order.
    pub(crate) fields: Vec<String>,
    pub(crate) elements: Vec<usize>,
    pub(crate) dtypes: Vec<DType>,
}

/// Borrowed step buffers valid strictly for one synchronous forward or reference comparison call.
///
/// Every pointer stays valid for the enclosing [`Runtime::with_step`] frame, inside which every
/// reference comparison call also runs. Dropping `Option<Step>` clears every borrowed reference
/// atomically.
#[derive(Clone, Default)]
pub(crate) struct Step {
    batch: Option<*const ForwardBatch>,
    pages: Vec<(Koid, *const Blocks, Vec<String>)>,
    exchange: Option<*const ExpertExchange>,
    state: Option<*const View>,
    overwritten: Vec<Overwritten>,
    sampling: Option<*const Sampling>,
}

// SAFETY: `Step` is installed only for the duration of one synchronous call on the owning thread
// (`with_step` / `with_reference`) and dropped before that call returns or unwinds.
unsafe impl Send for Step {}

impl Step {
    /// Captures step runtime references for one `Model::forward` call.
    ///
    /// # Safety
    ///
    /// Every borrowed reference must outlive this [`Step`] and any clone passed to a nested
    /// reference comparison call.
    unsafe fn new(
        batch: &ForwardBatch,
        (pages, exchange): (Vec<LentPages<'_>>, Option<&ExpertExchange>),
        (state, overwritten): (Option<&View>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
    ) -> Self {
        Self {
            batch: Some(std::ptr::from_ref(batch)),
            pages: pages
                .into_iter()
                .map(|(present, blocks, fields)| (present, std::ptr::from_ref(blocks), fields))
                .collect(),
            exchange: exchange.map(std::ptr::from_ref),
            state: state.map(std::ptr::from_ref),
            overwritten,
            sampling: sampling.map(std::ptr::from_ref),
        }
    }

    #[cfg(test)]
    pub(super) fn dangling_for_test() -> Self {
        Self {
            batch: Some(std::ptr::dangling()),
            pages: Vec::new(),
            exchange: Some(std::ptr::dangling()),
            state: Some(std::ptr::dangling()),
            overwritten: Vec::new(),
            sampling: Some(std::ptr::dangling()),
        }
    }

    fn renamed(&self, renamed: &[(Koid, Koid)]) -> Self {
        let rename = |present: Koid| {
            renamed
                .iter()
                .find(|(caller, _)| *caller == present)
                .map_or(present, |(_, callee)| *callee)
        };
        Self {
            batch: self.batch,
            pages: self
                .pages
                .iter()
                .map(|(present, pages, fields)| (rename(*present), *pages, fields.clone()))
                .collect(),
            exchange: self.exchange,
            state: self.state,
            overwritten: self
                .overwritten
                .iter()
                .cloned()
                .map(|mut context| {
                    context.present = rename(context.present);
                    context
                })
                .collect(),
            sampling: self.sampling,
        }
    }

    pub(super) fn batch(&self) -> Result<&ForwardBatch, String> {
        match self.batch {
            // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
            Some(batch) => Ok(unsafe { &*batch }),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn live_tokens(&self, mesh: &DeviceMesh) -> Option<Tensor> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let batch = self.batch.map(|batch| unsafe { &*batch })?;
        match mesh.sequence.parts {
            1 => batch.live_tokens.clone(),
            _ => None,
        }
    }

    pub(super) fn pages(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Result<(&ForwardBatch, &Blocks, &[String]), String> {
        let batch = self.batch()?;
        let identity = koid(handles, present);
        match self.pages.iter().find(|(lent, ..)| Some(*lent) == identity) {
            // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
            Some((_, pages, fields)) => Ok((batch, unsafe { &**pages }, fields.as_slice())),
            None if self.pages.is_empty() => {
                Err("a forward lent no appended context of keys and values".to_owned())
            }
            None => Err(format!(
                "tensor {present} is the present half of no appended context the forward is lent"
            )),
        }
    }

    pub(super) fn exchange(&self) -> Result<&ExpertExchange, String> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        self.exchange
            .map(|exchange| unsafe { &*exchange })
            .ok_or_else(|| {
                "a forward that exchanges its routes is lent no expert exchange".to_owned()
            })
    }

    pub(super) fn recurrent(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&ForwardBatch, usize, DType), String> {
        let batch = self.batch()?;
        if self.state.is_none() {
            return Err("a forward lent no overwritten context".to_owned());
        }
        let identity = koid(handles, present);
        let context = self
            .overwritten
            .iter()
            .find(|context| Some(context.present) == identity)
            .ok_or_else(|| format!("tensor {present} is the half of no overwritten context"))?;
        let index = context
            .fields
            .iter()
            .position(|name| *name == field)
            .ok_or_else(|| format!("the overwritten context keeps no field `{field}`"))?;
        let row = context.row + layer as usize * context.fields.len() + index;
        Ok((batch, row, context.dtypes[index]))
    }

    pub(super) fn arena(&self, dtype: DType) -> Result<Tensor, String> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let view = self
            .state
            .map(|view| unsafe { &*view })
            .ok_or_else(|| "a forward lent no arena".to_owned())?;
        view.typed(dtype).map_err(|error| error.to_string())
    }

    pub(super) fn sampling(&self, handles: &mut Handles<ObjectEntry>) -> Option<Vec<u32>> {
        // SAFETY: guaranteed valid for the enclosing `with_step` / `with_reference` scope.
        let record = unsafe { &*self.sampling? };
        let mut lend = |tensor: Option<&Tensor>, access: Access| {
            tensor.map_or(0, |tensor| {
                lend_slot(handles, Slot::Bound(tensor.clone()), access)
            })
        };
        Some(vec![
            lend(Some(&record.parameters), Access::Read),
            lend(Some(&record.slots), Access::Read),
            lend(Some(&record.counts), Access::Read),
            lend(Some(&record.bias), Access::Read),
            lend(Some(&record.adjustments), Access::Read),
            lend(Some(&record.bans), Access::Read),
            lend(record.draws.as_ref(), Access::Read),
            lend(record.extras.as_ref(), Access::Read),
            lend(record.valid.as_ref(), Access::Write),
            lend(
                record.scores.as_ref().map(|scores| &scores.logprobs),
                Access::Write,
            ),
            lend(
                record.scores.as_ref().map(|scores| &scores.ranks),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.0)),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.1)),
                Access::Write,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[0]),
                Access::Read,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[1]),
                Access::Write,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[2]),
                Access::Write,
            ),
            lend(record.inputs.as_ref(), Access::Read),
            lend(record.parents.as_ref(), Access::Read),
        ])
    }

    pub(super) fn is_context_present(&self, identity: Option<Koid>) -> bool {
        self.overwritten
            .iter()
            .any(|context| Some(context.present) == identity)
            || self
                .pages
                .iter()
                .any(|(present, ..)| Some(*present) == identity)
    }
}

/// Persistent weight cache preserved across trap recovery and graph-capture instance cloning.
#[derive(Clone, Default)]
pub(super) struct Weights {
    pub(super) tensors: HashMap<String, Tensor>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
    pub(super) drafts: u32,
    pub(super) acceptance: Acceptance,
}

/// Transient state alive only during `Model::open`, dropped unconditionally at `end_lending`.
#[derive(Default)]
pub(super) struct Opening {
    /// Lifetime-erased pointer to the [`CheckpointLoader`] lent strictly for `Runtime::with_loader`.
    loader: Option<*const CheckpointLoader<'static>>,
    pub(super) next_tensor: u32,
    pub(super) next_constant: u32,
    pub(super) tensor_handles: HashMap<u32, String>,
    pub(super) origins: HashMap<String, [u8; 32]>,
    derived: DerivedGraph,
}

// SAFETY: `Opening::loader` is installed only inside `Runtime::with_loader`, whose stack `Drop`
// guard clears `Runtime::opening` before returning or unwinding.
unsafe impl Send for Opening {}

impl Opening {
    pub(super) fn loader(&self) -> Option<&CheckpointLoader<'static>> {
        // SAFETY: `Opening` lives only inside `with_loader` until `end_lending`.
        self.loader.map(|ptr| unsafe { &*ptr })
    }
}

/// Looks up a [`Slot`] payload stored in `handles` under `"Tensor"`.
pub(super) fn slot_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<&Slot> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<Slot>)
}

/// The bytes of its storage a tensor of `dtype` laid out from element `start` with `dims` and
/// `strides` reaches: from its first element to past its last, none for a tensor of no element.
pub(super) fn extent(start: usize, dims: &[usize], strides: &[usize], dtype: DType) -> Extent {
    let last = dims
        .iter()
        .zip(strides)
        .map(|(&extent, &stride)| extent.saturating_sub(1).saturating_mul(stride))
        .fold(start, usize::saturating_add);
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

fn lend_tensor(
    handles: &mut Handles<ObjectEntry>,
    slot: Slot,
    access: Access,
    term: Lifetime,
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

pub(super) fn adopt_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Lifetime::Mount)
}

pub(super) fn lend_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Lifetime::Call)
}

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

fn same_view(one: &Tensor, other: &Tensor) -> bool {
    one.same_storage(other) && one.layout() == other.layout() && one.dtype() == other.dtype()
}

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

pub(super) fn empty_declared(shape: &[usize], dtype: DType) -> Result<Tensor, String> {
    let device = cuda::active_device().unwrap_or_else(ops::meta);
    ops::unread(dtype, &device)
        .and_then(|empty| {
            empty
                .reshape(Shape::from(shape.to_vec()))
                .map_err(Into::into)
        })
        .map_err(record_ops_error)
}

/// The element type a checkpoint read of a tensor stored as `stored` delivers when `requested`
/// is asked: the requested type when both are floating (the read converts), the stored one
/// otherwise.
pub(super) fn read_type(stored: DType, requested: DType) -> DType {
    let floating = |dtype: DType| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
    match floating(stored) && floating(requested) {
        true => requested,
        false => stored,
    }
}

/// A serving model instance that an update's prepared model runs its compared reference kernels
/// in.
pub(crate) trait Replaced: Send + Sync {
    fn has_reference(&self, key: &str) -> bool;

    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
        step: &Step,
    ) -> Result<Option<&'static str>, String>;
}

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

pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    abi::dtype_of(code)
        .map(element)
        .ok_or_else(|| format!("no element type has the code {code}"))
}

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

pub(crate) fn code(dtype: DType) -> Result<u32, String> {
    package_element(dtype).map(abi::dtype_code)
}

pub(super) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// What a tensor handle in [`Runtime`] names.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared { shape: Vec<usize>, dtype: DType },
    Bound(Tensor),
    Opened(Tensor, [u8; 32]),
    Pending(Box<derived::PendingView>),
}

impl Slot {
    pub(super) fn as_bound(&self) -> Option<&Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound(),
            Self::Declared { .. } => None,
        }
    }

    pub(super) fn into_bound(self) -> Option<Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound().cloned(),
            Self::Declared { .. } => None,
        }
    }
}

pub(super) type BridgedArguments = (Vec<Argument>, Vec<(u32, u32, bool)>);

/// Context lending table shared by [`Runtime`] and [`Meta`] so both enforce identical access rights.
pub(crate) struct Lending<const N: usize> {
    access: [Access; N],
}

impl<const N: usize> Lending<N> {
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

pub(crate) const PAGES: Lending<10> = Lending {
    access: [
        Access::Write,
        Access::Write,
        Access::Write,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Write,
    ],
};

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

pub(crate) type Paged = BTreeSet<String>;

/// Request record fields read by model packages.
#[derive(Clone, Debug, Default)]
pub(super) struct Record {
    pub(crate) extra: HashMap<String, String>,
    pub(crate) media: Option<Arc<hlse::request::Media>>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
    pub(crate) prompt: u64,
    pub(crate) computed: u64,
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

pub(super) fn is_meta_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "meta", .. }
    )
}

pub(super) fn is_cuda_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "cuda", .. }
    )
}

/// Flat CUDA execution runtime for a model instance on a rank (`device = "cuda"`).
pub(crate) struct Runtime {
    pub(super) files: Files,
    pub(super) weights: Weights,
    pub(super) blocks: Option<BTreeMap<String, DeviceMesh>>,
    pub(super) opening: Option<Opening>,
    pub(super) step: Option<Step>,
    pub(super) content: Vec<(Koid, ContentFields)>,
    pub(super) index_planes: HashMap<Koid, (Tensor, usize)>,
    pub(super) rows: Option<(Koid, Option<u32>)>,
    pub(super) launched: u64,
    pub(super) requests: RequestStore,
    pub(super) compare: Arc<Compare>,
    pub(super) probe: Option<Arc<Mutex<ProbeStack>>>,
    pub(super) module_handles: HashMap<String, Vec<Handle>>,
    pub(super) mesh: DeviceMesh,
    pub(super) order: ExpertOrder,
    pub(super) redundant_experts: u32,
    pub(super) axes: Option<Vec<Axis>>,
}

impl Runtime {
    pub(crate) fn new(files: Files) -> Self {
        Self {
            files,
            weights: Weights::default(),
            blocks: None,
            opening: None,
            step: None,
            content: Vec::new(),
            index_planes: HashMap::new(),
            rows: None,
            launched: 0,
            requests: RequestStore::new(),
            compare: Arc::new(Compare::new()),
            probe: None,
            module_handles: HashMap::new(),
            mesh: DeviceMesh::WHOLE,
            order: ExpertOrder::new(),
            redundant_experts: 0,
            axes: None,
        }
    }

    pub(crate) fn placed(mut self, mesh: DeviceMesh, order: ExpertOrder) -> Self {
        self.mesh = mesh;
        self.order = order;
        self
    }

    pub(crate) fn with_redundant_experts(mut self, redundant_experts: u32) -> Self {
        self.redundant_experts = redundant_experts;
        self
    }

    pub(crate) fn bracketing(mut self, functions: Vec<String>) -> Self {
        self.probe =
            (!functions.is_empty()).then(|| Arc::new(Mutex::new(ProbeStack::new(functions))));
        self
    }

    pub(crate) fn placed_in(mut self, blocks: BTreeMap<String, DeviceMesh>) -> Self {
        self.blocks = Some(blocks);
        self
    }

    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.weights.drafts = drafts;
        self
    }

    pub(crate) fn with_acceptance(mut self, acceptance: Acceptance) -> Self {
        self.weights.acceptance = acceptance;
        self
    }

    pub(super) fn requests_store(&self) -> RequestStore {
        self.requests.clone()
    }

    pub(crate) fn compare(&self) -> Arc<Compare> {
        Arc::clone(&self.compare)
    }

    pub(super) fn probe_stack(&self) -> Option<Arc<Mutex<ProbeStack>>> {
        self.probe.as_ref().map(Arc::clone)
    }

    fn reopened(files: Files, weights: Weights) -> Self {
        Self {
            weights,
            opening: Some(Opening::default()),
            ..Self::new(files)
        }
    }

    /// Whether this runtime (or an enclosing `PackageModel::open_cached_instance` on this thread)
    /// is re-running `Model::open` purely over cached device weights with no checkpoint loader.
    pub(super) fn is_cached_reopen(&self) -> bool {
        self.opening
            .as_ref()
            .is_some_and(|opening| opening.loader.is_none())
            || in_cached_reopen()
    }

    pub(super) fn loader(&self) -> Result<&CheckpointLoader<'static>, String> {
        self.opening
            .as_ref()
            .and_then(Opening::loader)
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    pub(super) fn along(
        &self,
        axis: Axis,
        collective: impl FnOnce() -> ::ops::Result<()>,
    ) -> Result<(), String> {
        match self.position(axis)? {
            None => collective().map_err(record_ops_error),
            Some(position) => ::ops::collective::along(position, collective)
                .and_then(|inner| inner)
                .map_err(record_ops_error),
        }
    }

    pub(crate) fn partition(&mut self, axes: Option<Vec<Axis>>) {
        self.axes = axes;
    }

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

    /// Runs `body` while borrowing the step's runtime buffers, clearing all step borrows on
    /// normal return, early `?` error, or unwind.
    pub(crate) fn with_step<R>(
        runtime: &Arc<Mutex<Self>>,
        batch: &ForwardBatch,
        pages: Vec<LentPages<'_>>,
        exchange: Option<&ExpertExchange>,
        (state, overwritten): (Option<&View>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
        body: impl FnOnce() -> R,
    ) -> R {
        // SAFETY: `RuntimeGuard` lives on this stack frame and clears `self.step` before this
        // function returns or unwinds, so every borrowed reference outlives `Step`.
        let step = unsafe { Step::new(batch, (pages, exchange), (state, overwritten), sampling) };
        {
            let mut guard = lock(runtime);
            guard.launched = 0;
            guard.step = Some(step);
        }
        let _cleanup = RuntimeGuard(runtime, Runtime::clear_step);
        body()
    }

    pub(crate) fn lent_step(&self) -> Step {
        self.step.clone().unwrap_or_default()
    }

    pub(crate) fn with_lending<R>(
        runtime: &Arc<Mutex<Self>>,
        registry: &mut registry::Registry,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        struct LendingGuard<'a> {
            runtime: &'a Arc<Mutex<Runtime>>,
            registry: &'a mut registry::Registry,
        }
        impl Drop for LendingGuard<'_> {
            fn drop(&mut self) {
                lock(self.runtime).end_lending(self.registry.objects_mut().handles_mut());
            }
        }
        let cleanup = LendingGuard { runtime, registry };
        body(cleanup.registry)
    }

    pub(crate) fn with_loader<R>(
        runtime: &Arc<Mutex<Self>>,
        registry: &mut registry::Registry,
        loader: &CheckpointLoader<'_>,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        // SAFETY: `loader` outlives `Self::with_lending`, whose stack `Drop` guard clears
        // `self.opening` in `end_lending` before returning or unwinding.
        let ptr = std::ptr::from_ref(loader).cast::<CheckpointLoader<'static>>();
        lock(runtime).opening = Some(Opening {
            loader: Some(ptr),
            ..Opening::default()
        });
        Self::with_lending(runtime, registry, body)
    }

    pub(crate) fn with_reference<R>(
        runtime: &Arc<Mutex<Self>>,
        step: &Step,
        renamed: &[(Koid, Koid)],
        body: impl FnOnce() -> R,
    ) -> R {
        lock(runtime).step = Some(step.renamed(renamed));
        let _cleanup = RuntimeGuard(runtime, Runtime::clear_reference);
        body()
    }

    fn clear_reference(&mut self) {
        self.step = None;
        self.content.clear();
    }

    pub(crate) fn finalize_open(&mut self, background: &Background) -> Result<(), String> {
        let Some(opening) = self.opening.as_mut() else {
            return Ok(());
        };
        let Some(loader) = opening.loader else {
            return Ok(());
        };
        // SAFETY: `Opening` lives only inside `with_loader` until `end_lending`.
        let loader = unsafe { &*loader };
        opening
            .derived
            .finalize_all(background, loader, &mut self.weights.tensors)
    }

    fn clear_step(&mut self) {
        self.step = None;
        self.content.clear();
        self.index_planes.clear();
        self.rows = None;
        self.requests.clear();
        self.compare.clear();
        if let Some(probe) = &self.probe {
            lock(probe).clear();
        }
    }

    pub(crate) fn end_lending(&mut self, handles: &mut Handles<ObjectEntry>) {
        if let Some(opening) = self.opening.take() {
            let initial_open = opening.loader.is_some();
            for (handle, key) in opening.tensor_handles {
                if let Some(tensor) = slot_ref(handles, handle).and_then(Slot::as_bound)
                    && (initial_open || !is_meta_device(tensor.device()))
                {
                    self.weights
                        .tensors
                        .entry(key)
                        .or_insert_with(|| tensor.clone());
                }
            }
        }
        self.clear_step();
        handles.end_call();
    }

    pub(crate) fn lend_content(&mut self, present: Koid, fields: Vec<(String, Tensor, Access)>) {
        self.content.push((present, fields));
    }

    pub(crate) fn lend_rows(&mut self, present: Option<Koid>) {
        self.rows = present.map(|present| (present, None));
    }

    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    pub(super) fn outputs(&self, handles: &Handles<ObjectEntry>, written: &[u32]) -> Vec<u32> {
        let Some(step) = &self.step else {
            return written.to_vec();
        };
        written
            .iter()
            .copied()
            .filter(|handle| !step.is_context_present(koid(handles, *handle)))
            .collect()
    }

    pub(super) fn index_plane(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Option<&(Tensor, usize)> {
        koid(handles, handle).and_then(|of| self.index_planes.get(&of))
    }

    pub(crate) fn record_launch(&mut self) {
        self.launched += 1;
    }

    pub(crate) fn launched_count(&self) -> u64 {
        self.launched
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

    pub(super) fn materialize_if_pending(
        &mut self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<(), String> {
        let Some(Slot::Pending(pending)) = slot_ref(handles, handle) else {
            return Ok(());
        };
        if pending.as_bound().is_some() {
            return Ok(());
        }
        let buffer = pending.buffer;
        let opening = self
            .opening
            .as_mut()
            .ok_or_else(|| format!("tensor {handle} is pending outside a model open"))?;
        let loader_ptr = opening
            .loader
            .ok_or_else(|| format!("tensor {handle} is pending outside a model open"))?;
        // SAFETY: `Opening` lives only inside `with_loader` until `end_lending`.
        let loader = unsafe { &*loader_ptr };
        opening
            .derived
            .materialize_writable(buffer, loader, &mut self.weights.tensors)?;
        Ok(())
    }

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
        self.materialize_if_pending(handles, handle)?;
        self.tensor(handles, handle).cloned()
    }

    pub(super) fn storage(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = slot_ref(handles, handle) {
            let (shape, dtype) = (shape.clone(), *dtype);
            let made = if let Ok(loader) = self.loader() {
                loader
                    .writable_zeros(&format!("open.tensor.{handle}"), dtype, &Shape::from(shape))
                    .map_err(record_weights_error)?
            } else if shape.contains(&0) {
                empty_declared(&shape, dtype)?
            } else {
                ::ops::empty(Shape::from(shape), dtype).map_err(record_ops_error)?
            };
            self.bind(handles, handle, made)?;
        } else {
            self.materialize_if_pending(handles, handle)?;
        }
        self.tensor(handles, handle).cloned()
    }

    pub(super) fn bind(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        tensor: Tensor,
    ) -> Result<(), String> {
        if let Some(opening) = self.opening.as_mut()
            && (opening.loader.is_some() || !is_meta_device(tensor.device()))
            && let Some(key) = opening.tensor_handles.remove(&handle)
        {
            self.weights.tensors.insert(key, tensor.clone());
        }
        rebind_slot(handles, handle, Slot::Bound(tensor))
    }

    pub(crate) fn present(device: &tensor::Device) -> Result<Tensor, String> {
        ::ops::unread(DType::U8, device).map_err(record_ops_error)
    }

    pub(crate) fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: Tensor,
        access: Access,
    ) -> u32 {
        lend_slot(handles, Slot::Bound(tensor), access)
    }

    pub(crate) fn take(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        self.materialize_if_pending(handles, handle)?;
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
        let blocks = self.blocks.clone();
        let weights = std::mem::take(&mut self.weights);
        let mut runtime = Self::reopened(files, weights)
            .bracketing(bracketed)
            .placed(mesh, order)
            .with_redundant_experts(self.redundant_experts);
        runtime.compare = Arc::new(Compare::with_replaced(replaced));
        runtime.blocks = blocks;
        runtime
    }

    pub(crate) fn cloned_from(
        &self,
        files: Files,
        bracketed: Vec<String>,
        mesh: DeviceMesh,
        order: ExpertOrder,
    ) -> Self {
        let replaced = self.compare.replaced_weak();
        let blocks = self.blocks.clone();
        let mut runtime = Self::reopened(files, self.weights.clone())
            .bracketing(bracketed)
            .placed(mesh, order)
            .with_redundant_experts(self.redundant_experts);
        runtime.compare = Arc::new(Compare::with_replaced(replaced));
        runtime.blocks = blocks;
        runtime
    }

    pub(crate) fn prepare_logits(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        hidden: &Tensor,
    ) -> u32 {
        self.launched = 0;
        self.lend(handles, hidden.clone(), Access::Read)
    }

    pub(crate) fn begin_requests(&mut self, records: Vec<Record>) -> Vec<hlse::request::Request> {
        self.requests.begin(records)
    }

    pub(crate) fn begin_media_call(&mut self, record: Record) -> [hlse::request::Request; 1] {
        self.launched = 0;
        self.requests.begin_one(record)
    }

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
        self.launched = 0;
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
