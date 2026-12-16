//! Native expert-exchange transport lifecycle and FFI ownership boundary.
//!
//! Encapsulates every raw FFI symbol invocation (`create`, `step`, `info`, `release`, `footprint`),
//! CUDA context binding, non-null handle validation, ledger-backed private storage lifetime, and
//! [`platform::Lender`] view-lease enforcement for a worker-owned [`Transport`].

use std::any::Any;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use platform::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use platform::{DeviceId, Lender, Stream};
use tensor::DType;

use super::{
    ExchangeTransport, HostGroup, Info, Kind, Lifecycle, Mode, NAME, TransportShape,
    TransportViews, resolve_source,
};
use crate::Generation;
use crate::Operand;
use crate::abi::{self, MESSAGE};
use crate::kernel::Image;
use crate::{Error, Result};

type LifecycleEntry = unsafe extern "C" fn(*mut Lifecycle, *mut c_void) -> i32;
type InfoEntry = unsafe extern "C" fn(*mut Info, *mut c_void) -> i32;
type FootprintEntry = unsafe extern "C" fn(*mut Lifecycle, *mut i64) -> i32;

/// Owned C-ABI [`HostGroup`] paired with the backing owner whose stable address `abi.handle`
/// points to, keeping both pinned at fixed heap addresses for the full lifetime of a
/// [`Transport`].
pub struct OwnedHostGroup {
    /// Heap-pinned C struct whose address is passed in [`Lifecycle::group`].
    abi: Box<HostGroup>,
    /// Keeps whatever `abi.handle` borrows alive until after `abi` is no longer referenced.
    _backing: Box<dyn Any + Send + Sync>,
}

// SAFETY: `abi` is heap-pinned and immutable after construction, and `_backing` is `Send + Sync`.
unsafe impl Send for OwnedHostGroup {}
// SAFETY: as above; `OwnedHostGroup` exposes no interior mutability on `&self`.
unsafe impl Sync for OwnedHostGroup {}

impl OwnedHostGroup {
    /// Bundles a C-ABI [`HostGroup`] with the `backing` owner that keeps `abi.handle` valid.
    ///
    /// A non-thread-safe backing cannot be retained because leases derived from the transport may
    /// outlive the originating thread:
    ///
    /// ```compile_fail,E0277
    /// use std::rc::Rc;
    /// use ops::moe::exchange::{HostGroup, OwnedHostGroup};
    ///
    /// unsafe extern "C" fn gather(
    ///     _: *mut std::ffi::c_void,
    ///     _: *const std::ffi::c_void,
    ///     _: *mut std::ffi::c_void,
    ///     _: i64,
    /// ) -> i32 { 0 }
    /// unsafe extern "C" fn bar(_: *mut std::ffi::c_void) -> i32 { 0 }
    ///
    /// let abi = HostGroup {
    ///     handle: std::ptr::null_mut(),
    ///     communicator: std::ptr::null_mut(),
    ///     ranks: 1, rank: 0, device: 0,
    ///     all_gather: gather, barrier: bar,
    ///     error: [0; ops::abi::MESSAGE],
    /// };
    /// let _group = unsafe { OwnedHostGroup::new(abi, Rc::new(0u8)) };
    /// ```
    ///
    /// # Safety
    ///
    /// `abi.handle` (if non-null) must remain valid for as long as `backing` is alive, and
    /// `abi.all_gather` / `abi.barrier` must uphold the [`HostGroup`] contract.
    pub unsafe fn new<B: Any + Send + Sync + 'static>(abi: HostGroup, backing: B) -> Self {
        Self {
            abi: Box::new(abi),
            _backing: Box::new(backing),
        }
    }

    pub(super) fn as_ptr(&self) -> *const HostGroup {
        std::ptr::from_ref(self.abi.as_ref())
    }
}

/// A transport the worker owns: what the module's `create` returned, and the entries that drive
/// it through its life.
///
/// The worker ends a transport with [`Transport::release`], which frees what the module
/// created: its device memory and, for a module that drives NCCL itself, its communicator,
/// whose proxies' host shared memory outlives the process otherwise. A transport that is dropped
/// unreleased keeps its memory, still counted, until the process exits: its release frees
/// device memory, which only background work does.
/// A transport is driven exclusively by its device thread and is not `Sync`:
///
/// ```compile_fail,E0277
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<ops::moe::exchange::Transport>();
/// ```
pub struct Transport {
    /// Keeps the module loaded while the handle lives.
    _kernel: Arc<Image>,
    /// Keeps the heap-pinned [`HostGroup`] and its backing state alive while the transport or any
    /// lease over its views exists.
    _group: Arc<OwnedHostGroup>,
    /// Validated non-null transport handle returned by `hlse_expert_exchange_create`.
    transport: NonNull<c_void>,
    call: Lifecycle,
    step: LifecycleEntry,
    info: InfoEntry,
    release: LifecycleEntry,
    shape: TransportShape,
    /// The stream the transport was created on, whose device's context the module's entries
    /// run in.
    stream: Stream,
    /// What the views of the transport's memory are leased from ([`Transport::views`]): its
    /// release waits for and refuses while a lease is held, as a graph captured over the views
    /// holds one. Retains both the loaded native module and the owned host group until the last
    /// lease drops.
    lender: Lender,
    /// Ledger-backed private VMM allocation backing DeepEP's transport buffers (kept alive
    /// alongside `lender` until after `hlse_expert_exchange_release`).
    _private: Option<Arc<PrivateAllocation>>,
    /// Ledger reservation covering `alltoall`'s locally created VMM window; dropped in
    /// [`Self::release`] after `hlse_expert_exchange_release` returns.
    _reservation: Option<PrivateReservation>,
    /// Whether `hlse_expert_exchange_release` has already run.
    released: bool,
}

// SAFETY: a transport is created and driven on its device's thread, and moves there with its runner.
unsafe impl Send for Transport {}

impl Drop for Transport {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        // The release is collective and frees device memory, which only background work may do
        // ([`platform::Background`]), and a drop is handed none: the memory and its ledger
        // reservation stay until the process exits, still counted.
        tracing::error!(
            rank = self.shape.rank,
            device = self.shape.device,
            "expert transport dropped without Transport::release; its memory stays until exit"
        );
        self.released = true;
        self.leak_reservation();
        if let Some(private) = self._private.take() {
            let _ = std::mem::ManuallyDrop::new(private);
        }
    }
}

impl Transport {
    /// Calls the module's `create` entry, collectively over the group.
    ///
    /// Ownership of `group` transfers into the returned [`Transport`], keeping the C-ABI
    /// [`HostGroup`] and its backing alive across `create`, `release`, and any leases derived from
    /// [`Self::views`]. Every rank of the group calls this at the same point of its startup, each
    /// on its own thread, because `create` blocks until the ranks have met.
    pub fn create(
        background: &platform::Background,
        kernel: Arc<Image>,
        group: OwnedHostGroup,
        shape: TransportShape,
        stream: &Stream,
    ) -> Result<Self> {
        // SAFETY: each symbol is the module's lifecycle or info entry, which takes the structure
        // its type names and the stream, as every native entry does (`kernel`).
        let (create, step, info, release) = unsafe {
            (
                kernel.native_symbol::<LifecycleEntry>("hlse_expert_exchange_create")?,
                kernel.native_symbol::<LifecycleEntry>("hlse_expert_exchange_step")?,
                kernel.native_symbol::<InfoEntry>("hlse_expert_exchange_info")?,
                kernel.native_symbol::<LifecycleEntry>("hlse_expert_exchange_release")?,
            )
        };
        let device = DeviceId(shape.device);
        let footprint = Self::footprint(&kernel, &shape)?;
        let retained_group = Arc::new(group);
        let mut call = shape.lifecycle(Some(&retained_group))?;

        let (private_alloc, reservation) = match shape.kind() {
            Kind::DeepEp => {
                let bytes = usize::try_from(footprint)
                    .map_err(|_| Error::Shape("exchange private storage overflows usize".into()))?;
                let alloc = Arc::new(
                    private::allocate(background, device, bytes).map_err(Error::Platform)?,
                );
                call.private_storage = alloc.address() as *mut c_void;
                call.private_bytes = i64::try_from(footprint)
                    .map_err(|_| Error::Shape("exchange private storage overflows i64".into()))?;
                (Some(alloc), None)
            }
            Kind::Alltoall => {
                let res = private::reserve(device, footprint, NvmlPresence::Counted)
                    .map_err(Error::Platform)?;
                (None, Some(res))
            }
        };

        // SAFETY: `call` has the layout the header declares, and `retained_group` keeps the
        // heap-pinned `HostGroup` and its backing alive across the call.
        unsafe { invoke_lifecycle(create, "create", &mut call, stream) }?;
        let transport = NonNull::new(call.transport).ok_or_else(|| Error::Native {
            entry: "hlse_expert_exchange_create".to_owned(),
            status: 0,
            message: Some("create returned status 0 with a null transport handle".to_owned()),
        })?;
        if let Some(ref res) = reservation {
            res.mark_nvml_live();
        }
        let lender = Lender::keeping((
            Arc::clone(&kernel),
            Arc::clone(&retained_group),
            private_alloc.clone(),
        ));
        Ok(Self {
            _kernel: kernel,
            _group: retained_group,
            transport,
            call,
            step,
            info,
            release,
            shape,
            stream: stream.clone(),
            lender,
            _private: private_alloc,
            _reservation: reservation,
            released: false,
        })
    }

    /// The stable C-ABI [`HostGroup`] pointer owned by this transport, valid while `&self` is
    /// borrowed.
    pub fn host_group(&self) -> *const HostGroup {
        self.call.group
    }

    /// Calls the module's `release` entry, collectively over the group, which frees everything
    /// the module's `create` made. Every rank of the group calls this at the same point of its
    /// retirement, each on its own thread: the entry waits for every rank before any frees memory
    /// a peer reads.
    ///
    /// Nothing may launch over the transport after it: every lease of its views must have
    /// returned, which a graph captured over them does after its last replay (`platform::Lender`).
    /// The release waits for the leases dropped so far and refuses while one is still held.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] with `platform::Error::Leased` while a lease of the views is held:
    /// the memory is then left to the process's exit, and the other ranks' releases wait for
    /// this one; [`Error::Platform`] when the stream's context cannot be made current, or the
    /// module's refusal.
    pub fn release(mut self, background: &platform::Background) -> Result<()> {
        self.release_inner(background)
    }

    /// Teardown core of [`Self::release`]: verifies all view leases are idle,
    /// invokes `hlse_expert_exchange_release` on the transport's CUDA context, and releases the
    /// ledger reservation/private allocation only on success (retaining the NVML reservation on
    /// failure so live device memory is never under-counted).
    fn release_inner(&mut self, background: &platform::Background) -> Result<()> {
        if self.released {
            return Ok(());
        }
        if let Err(error) = self.lender.require_idle(background, "an expert transport") {
            self.released = true;
            self.leak_reservation();
            return Err(error.into());
        }
        self.released = true;
        let (release, call, stream) = (self.release, &mut self.call, &self.stream);
        // SAFETY: `lender` is idle so no launch can still reference this transport, and `_group`
        // stays alive for the duration of `release`.
        let outcome = unsafe { invoke_lifecycle(release, "release", call, stream) };
        if outcome.is_ok() {
            drop(self._reservation.take());
            drop(self._private.take());
        } else {
            self.leak_reservation();
        }
        outcome
    }

    /// Retains any active NVML ledger reservation without running its drop accounting when native
    /// device memory could not be freed.
    fn leak_reservation(&mut self) {
        if let Some(res) = self._reservation.take() {
            let _ = std::mem::ManuallyDrop::new(res);
        }
    }

    /// The device bytes a transport of `shape` takes once `kernel` creates it, as the
    /// module states them: what a rank divides its device's memory with before the transport
    /// exists. `kernel` is the module that creates the transport ([`Transport::module`]).
    ///
    /// The entry issues no device work and reaches no peer, so it runs on any thread.
    ///
    /// # Errors
    ///
    /// A module that exports no footprint entry, the module's refusal of the shape, or a
    /// negative statement.
    pub fn footprint(kernel: &Image, shape: &TransportShape) -> Result<u64> {
        // SAFETY: the symbol is the module's entry of the signature the header declares for it.
        let footprint =
            unsafe { kernel.native_symbol::<FootprintEntry>("hlse_expert_exchange_footprint")? };
        let mut call = shape.lifecycle(None)?;
        let mut bytes = 0_i64;
        // SAFETY: `call` has the layout the header declares, and the entry writes one `i64`.
        let status = unsafe { footprint(&mut call, &mut bytes) };
        check(status, "footprint", &call.error)?;
        u64::try_from(bytes).map_err(|_| Error::Native {
            entry: "hlse_expert_exchange_footprint".to_owned(),
            status,
            message: Some(format!("the module stated {bytes} bytes")),
        })
    }

    /// The non-null handle a launch borrows.
    pub fn handle(&self) -> ExchangeTransport {
        // SAFETY: `self.transport` is the validated non-null handle `create` returned, alive until
        // `release`.
        unsafe { ExchangeTransport::from_non_null(self.transport) }
    }

    /// The transport's views, as the module laid them out, each leased from the transport: its
    /// release refuses while a view, a tensor over one or a graph captured over one is held.
    pub fn views(&self) -> Result<TransportViews> {
        let mut info = Info::empty(self.transport.as_ptr());
        // SAFETY: `info` has the layout the header declares; this entry issues no device work.
        let status = unsafe { (self.info)(&mut info, std::ptr::null_mut()) };
        check(status, "info", &info.error)?;
        let [states, ids, weights, combined, live] = self.shape.regions();
        let view = |name: &str,
                    pointer: *mut c_void,
                    (dtype, dims): (DType, Vec<u64>)|
         -> Result<Operand> {
            let elements = dims
                .iter()
                .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| Error::Shape(format!("transport region `{name}` overflows u64")))?;
            if elements > 0 && pointer.is_null() {
                return Err(Error::Native {
                    entry: "hlse_expert_exchange_info".to_owned(),
                    status: 0,
                    message: Some(format!("null device pointer for transport region `{name}`")),
                });
            }
            let bytes = match abi::bytes(dtype) {
                Some(size) => elements.checked_mul(size).ok_or_else(|| {
                    Error::Shape(format!(
                        "transport region `{name}` byte length overflows u64"
                    ))
                })?,
                None => elements.div_ceil(2),
            };
            let bytes = usize::try_from(bytes)
                .map_err(|_| Error::Shape("a transport region past the address space".into()))?;
            // SAFETY: the region is memory the module's `create` made for this transport, which
            // `release` frees only once the lender states no lease of it is held.
            let lease = unsafe { self.lender.lease_foreign(pointer, bytes) };
            Operand::leased(&lease, dtype, &dims)
        };
        let scales = if info.scales.is_null() {
            None
        } else {
            let rows = u64::from(self.shape.ranks) * u64::from(self.shape.max_tokens);
            let scale_cols = u64::from(self.shape.hidden / 32);
            Some(view(
                "scales",
                info.scales,
                (DType::F8E8M0, vec![rows, scale_cols]),
            )?)
        };
        Ok(TransportViews {
            transport: self.handle(),
            states: view("states", info.states, states)?,
            scales,
            ids: view("ids", info.ids, ids)?,
            weights: view("weights", info.weights, weights)?,
            combined: view("combined", info.combined, combined)?,
            live: view("live", info.live, live)?,
        })
    }

    /// Writes the step's agreed capacity on `stream`, ahead of the step's first launch.
    pub fn step(&mut self, capacity: u32, stream: &Stream) -> Result<()> {
        self.call.capacity = i64::from(capacity);
        // SAFETY: the transport is live and `self.call` has the header's layout.
        unsafe { invoke_lifecycle(self.step, "step", &mut self.call, stream) }
    }

    /// The module key that `generation` builds for a transport of `shape`.
    ///
    /// # Errors
    ///
    /// A generation that states no build to key the module with or holds no exchange kernel
    /// sources.
    pub fn module_key(generation: &Generation, shape: &TransportShape) -> Result<builder::Key> {
        let (source, constants) =
            resolve_source(generation.sources(), &shape.args(Mode::Dispatch))?;
        generation.named_key(&source, &constants)
    }

    /// The exchange module `generation` loaded for `shape`, or `None` when the generation never
    /// compiled/loaded an exchange module for `shape` (for example, a model whose expert
    /// communication uses its own symmetric collectives instead of `collective::dispatch`/
    /// `combine`).
    ///
    /// # Errors
    ///
    /// A generation that states no build to key the module with or holds no exchange kernel
    /// sources.
    pub fn loaded_module(
        generation: &Generation,
        shape: &TransportShape,
    ) -> Result<Option<Arc<Image>>> {
        let key = Self::module_key(generation, shape)?;
        Ok(generation.module(&key))
    }

    /// The module that creates, steps, describes and releases a transport of `shape`, and that
    /// its dispatches and combines launch: the one `generation` loaded for the forwards that
    /// exchange, which reached it in their profile run.
    ///
    /// # Errors
    ///
    /// A generation that states no build to key the module with, holds no exchange kernel sources,
    /// or did not load the module.
    pub fn module(generation: &Generation, shape: &TransportShape) -> Result<Arc<Image>> {
        let key = Self::module_key(generation, shape)?;
        generation.module(&key).ok_or_else(|| Error::MissingModule {
            name: NAME.to_owned(),
            key: key.to_string(),
        })
    }
}

/// Converts a CUDA [`Stream`] raw handle to the opaque C pointer native entries expect.
fn stream_ptr(stream: &Stream) -> *mut c_void {
    stream.raw() as *mut c_void
}

/// Runs a native lifecycle entry with `stream`'s CUDA context current and checks its return status.
///
/// # Safety
///
/// `entry` must be a valid symbol matching `LifecycleEntry`, and `call` must satisfy the entry's
/// contract (including liveness of `call.group` and `call.transport`) for the duration of the call.
unsafe fn invoke_lifecycle(
    entry: LifecycleEntry,
    name: &str,
    call: &mut Lifecycle,
    stream: &Stream,
) -> Result<()> {
    let handle = stream_ptr(stream);
    let status = stream
        .with_context(|| {
            // SAFETY: forwarded from caller contract.
            unsafe { entry(call, handle) }
        })
        .map_err(Error::Platform)?;
    check(status, name, &call.error)
}

/// A lifecycle entry's status, with the message it left.
fn check(status: i32, entry: &str, error: &[c_char; MESSAGE]) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Native {
        entry: format!("hlse_expert_exchange_{entry}"),
        status,
        message: abi::message(error).map(str::to_owned),
    })
}
