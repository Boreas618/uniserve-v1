//! Expert-parallel exchange: moving routes to the ranks that hold their experts.
//!
//! A rank routes every token to `top` logical experts, of which only its
//! `[local_offset, local_offset + local_experts)` window is resident. The exchange carries each
//! route's payload — the hidden state, the expert id and the route weight — to the rank that holds
//! the expert (dispatch), and returns each token's partial expert sums to the rank that owns the
//! token (combine). These are the base's collectives along the expert axis
//! (`collective::dispatch`, `collective::combine`): the routed computation between them is a
//! kernel package's, over the rows the dispatch lends it.
//!
//! The base runs one of two transports, decided once from the group's shape ([`Kind`]):
//!
//! - `alltoall`, for a group whose every rank holds experts: every rank maps every rank's
//!   workspace through the CUDA virtual-memory API and moves rows with plain stores and loads
//!   over NVLink (FlashInfer's `MoeAlltoAll` data flow). Every extent is a launch value, so one
//!   module serves every such group.
//! - DeepEP's elastic dispatch and combine, for a group whose leading ranks hold no experts,
//!   built against the pinned NCCL's device communicator. The extents are template arguments, so
//!   a module is compiled for one group and shape.
//!
//! Each is a native module, because the transport's workspace and its handshake are its host
//! code: the module holds the transport's lifecycle (`create`, `step`, `info`, `release`,
//! `footprint`) beside its launch entry, all over the structures declared here
//! (`hlse_expert_exchange.h`).
//!
//! # Who owns the transport
//!
//! The transport is a device-resident workspace shared between the ranks of one expert group. It is
//! an execution resource, so the worker creates it through the lifecycle entries of the module the
//! exchange launches for the group's shape ([`Transport::module`], [`Transport`]), keeps
//! it across a standby's suspend and restore, and sets its borrowed handle ([`ExchangeTransport`])
//! on the execution context of the forwards that exchange; the context states it in each launch,
//! so a model never holds it. Before the transport exists, the module states what it will take of
//! the device ([`Transport::footprint`]), which the worker divides the device's memory with. `ops`
//! launches over a handle and never sizes one.
//!
//! # The step's capacity
//!
//! The ranks agree before each step on how many rows a rank sends at most. The value reaches the
//! module through [`Transport::step`], which writes it to device memory ahead of the replay, so the
//! kernels read it at run time: one captured graph serves every capacity, and the views keep the
//! static extents of the transport's largest step.
//!
//! # The bound
//!
//! Dispatch only moves rows: it is exact. Combine sums at most one partial per rank in FP32 and
//! rounds once, so two implementations differ by the `ranks`-term reduction and the output's
//! rounding.

use std::any::Any;
use std::ffi::{c_char, c_void};
use std::fmt;
use std::sync::Arc;

use platform::private::{self, NvmlPresence, PrivateAllocation, PrivateReservation};
use platform::{DeviceId, Lender, Stream};
use tensor::DType;

use crate::Generation;
use crate::Operand;
use crate::abi::{self, MESSAGE};
use crate::compute::{self, Arg};
use crate::kernel::{Image, NativeCall};
use crate::{Error, LaunchGrid, Result};

/// Which direction of the exchange one launch performs.
///
/// The call carries its number (`hlse_exchange` in `hlse_expert_exchange.h`).
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mode {
    /// Send every route to the rank holding its expert.
    Dispatch = 0,
    /// Return every token's partial expert sums to the rank holding the token.
    Combine = 1,
}

impl fmt::Display for Mode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Dispatch => "dispatch",
            Self::Combine => "combine",
        })
    }
}

pub use crate::base::ExchangeTransport;

/// The arguments of one exchange launch.
///
/// At [`Mode::Dispatch`] the rank sends its rows in `state`, `ids` and `weights`; what it received
/// stands in the transport's views afterwards. At [`Mode::Combine`] the rows its experts computed
/// stand in the transport's combined view, and the module writes the rank's own rows into `out`.
/// Views a mode does not read are empty views ([`Operand::unread`]).
#[derive(Clone)]
pub struct ExchangeArgs {
    /// The group's transport, created and owned by the worker and stated by the execution
    /// context at the launch. `None` in a call that computes nothing (a profile run); a launch
    /// refuses it.
    pub transport: Option<ExchangeTransport>,
    /// The direction this launch performs.
    pub mode: Mode,
    /// Rows of this launch's extent: the captured bucket's, of which `live` are the batch's.
    pub tokens: u32,
    /// `[tokens, hidden]` states to send.
    pub state: Operand,
    /// `[tokens, top]` u32 expert ids.
    pub ids: Operand,
    /// `[tokens, top]` FP32 route weights.
    pub weights: Operand,
    /// `[1]` u32 on the device: the rows of `tokens` the batch holds, or `None` for all of them.
    pub live: Option<Operand>,
    /// `[tokens, hidden]` combined rows, written.
    pub out: Operand,
    /// Hidden elements of one row.
    pub hidden: u32,
    /// Routes per token.
    pub top: u32,
    /// Experts in the router's vocabulary.
    pub experts: u32,
    /// Rows one rank may hold, the transport's capacity.
    pub max_tokens: u32,
    /// Ranks of the expert group.
    pub ranks: u32,
    /// Leading ranks of the group that hold no experts.
    pub attention: u32,
    /// Multiprocessors of the device the exchange runs on (`platform::DeviceId::multiprocessors`),
    /// which DeepEP's epilogues spread over.
    pub multiprocessors: u32,
    /// Element type of the states.
    pub dtype: DType,
}

/// One launch of the exchange, declared to the modules as `hlse_exchange_call`.
///
/// The structures of `expert_exchange` are generated into `hlse_expert_exchange.h` with their
/// layouts asserted ([`abi`]); every kernel includes that one header, so the worker drives any
/// kernel's transport through the same entries. Dispatch sends this rank's rows and leaves what the rank
/// received in the transport's views. Combine returns the rows the rank's experts computed, which
/// it wrote into the transport's `combined` view, and sums each token's partial results into `out`.
#[repr(C)]
#[derive(abi::Layout)]
pub struct Call {
    pub transport: *mut c_void,
    /// Dispatch: `[tokens, hidden]` rows to send.
    pub states: *const c_void,
    /// Dispatch: `[tokens, top]` expert ids.
    pub ids: *const i32,
    /// Dispatch: `[tokens, top]` route weights.
    pub weights: *const f32,
    /// `[1]` device count of live rows, or null for all `tokens`.
    pub live: *const i32,
    /// Combine: `[tokens, hidden]` summed rows, written.
    pub out: *mut c_void,
    /// The [`Mode`], by its number.
    pub mode: i64,
    /// Rows of this launch's extent, the captured bucket's.
    pub tokens: i64,
    pub top: i64,
    pub hidden: i64,
    pub experts: i64,
    pub max_tokens: i64,
    pub ranks: i64,
    pub dtype: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// The worker's host channel to the group, as a module sees it, declared to the modules as
/// `HlseGroup`.
///
/// One instance per rank and group, built by the worker and alive for the transport's whole life.
/// A module may cache neither the pointer nor a copy of what it points at, and must never free
/// it. Every function is collective over the group and is called from a lifecycle entry only,
/// never from a launch. The ranks of a host are threads of one process, so a function blocks its
/// caller's thread and no other's.
#[repr(C)]
#[derive(abi::Layout)]
pub struct HostGroup {
    /// What the functions below take as their first argument.
    pub handle: *mut c_void,
    /// The group's `ncclComm_t`, for a module that drives NCCL itself, or null.
    pub communicator: *mut c_void,
    /// Ranks of the group.
    pub ranks: i64,
    /// This rank's index in it.
    pub rank: i64,
    /// The CUDA device this rank's transport lives on.
    pub device: i64,
    /// Gathers each rank's `bytes` bytes of `mine` into `peers`, `[ranks][bytes]` in rank order:
    /// peer handles and addresses travel through this.
    pub all_gather: unsafe extern "C" fn(
        handle: *mut c_void,
        mine: *const c_void,
        peers: *mut c_void,
        bytes: i64,
    ) -> i32,
    /// Returns once every rank of the group has called it.
    pub barrier: unsafe extern "C" fn(handle: *mut c_void) -> i32,
    /// Why the last call failed; empty after a successful one.
    pub error: [c_char; MESSAGE],
}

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

    fn as_ptr(&self) -> *const HostGroup {
        std::ptr::from_ref(self.abi.as_ref())
    }
}

/// What the worker states about a transport it creates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TransportShape {
    /// Ranks of the group.
    pub ranks: u32,
    /// This rank's index in it.
    pub rank: u32,
    /// Experts in the router's vocabulary.
    pub experts: u32,
    /// Hidden elements of one row.
    pub hidden: u32,
    /// Rows one rank sends in one step, at most.
    pub max_tokens: u32,
    /// Routes per token.
    pub top: u32,
    /// Element type of the states.
    pub dtype: DType,
    /// The CUDA device of this rank.
    pub device: i32,
    /// Multiprocessors of that device ([`ExchangeArgs::multiprocessors`]).
    pub multiprocessors: u32,
    /// Leading ranks that hold no experts; zero when every rank holds its share.
    pub attention_ranks: u32,
}

impl TransportShape {
    /// The arguments of a launch in `mode` over a transport of this shape that sends no row.
    #[must_use]
    pub fn args(&self, mode: Mode) -> ExchangeArgs {
        // Views of no row, of the extents and element types a launch's views have.
        let empty = |dtype, width: u32| Operand::meta(0, dtype, &[0, u64::from(width)]);
        let (hidden, top) = (self.hidden, self.top);
        ExchangeArgs {
            transport: None,
            mode,
            tokens: 0,
            state: empty(self.dtype, hidden),
            ids: empty(DType::U32, top),
            weights: empty(DType::F32, top),
            live: None,
            out: empty(self.dtype, hidden),
            hidden: self.hidden,
            top: self.top,
            experts: self.experts,
            max_tokens: self.max_tokens,
            ranks: self.ranks,
            attention: self.attention_ranks,
            multiprocessors: self.multiprocessors,
            dtype: self.dtype,
        }
    }

    /// The transport the base runs for a group of this shape.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        Kind::of(self.attention_ranks)
    }

    /// The lifecycle call of a transport of this shape, before it exists, over `group`.
    fn lifecycle(&self, group: *const HostGroup) -> Result<Lifecycle> {
        Ok(Lifecycle {
            transport: std::ptr::null_mut(),
            group,
            ranks: i64::from(self.ranks),
            rank: i64::from(self.rank),
            experts: i64::from(self.experts),
            hidden: i64::from(self.hidden),
            max_tokens: i64::from(self.max_tokens),
            top: i64::from(self.top),
            dtype: abi::code(self.dtype)?,
            device: i64::from(self.device),
            capacity: 0,
            attention_ranks: i64::from(self.attention_ranks),
            private_storage: std::ptr::null_mut(),
            private_bytes: 0,
            error: [0; MESSAGE],
        })
    }
}

/// The transport's lifecycle call, as the executor drives it, declared to the modules as
/// `hlse_exchange_lifecycle`.
#[repr(C)]
#[derive(abi::Layout)]
pub struct Lifecycle {
    pub transport: *mut c_void,
    /// The executor's channel to the group, alive for the whole transport's life.
    pub group: *const HostGroup,
    pub ranks: i64,
    pub rank: i64,
    /// Experts in the router's vocabulary.
    pub experts: i64,
    pub hidden: i64,
    /// Rows one rank sends in one step, at most.
    pub max_tokens: i64,
    pub top: i64,
    pub dtype: i64,
    pub device: i64,
    /// Step entry: the rows per rank the group agreed for this step.
    pub capacity: i64,
    /// Leading ranks that hold no experts; zero when every rank holds some.
    pub attention_ranks: i64,
    /// Ledger-backed private device storage carved from `platform::private` for transport buffers
    /// (used by DeepEP so it issues zero off-ledger `cudaMalloc` calls; null when unused).
    pub private_storage: *mut c_void,
    /// Byte length of `private_storage` (zero when unused).
    pub private_bytes: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; MESSAGE],
}

/// The views a transport holds, asked for once per transport and again after a restore, whose
/// addresses it must agree with; declared to the modules as `hlse_exchange_info`.
#[repr(C)]
#[derive(abi::Layout)]
pub struct Info {
    pub transport: *mut c_void,
    /// `[ranks * capacity, hidden]` rows received, in the activation's type.
    pub states: *mut c_void,
    /// `[ranks * capacity, top]` i32.
    pub ids: *mut c_void,
    /// `[ranks * capacity, top]` f32.
    pub weights: *mut c_void,
    /// `[ranks * capacity, hidden]` rows the experts computed.
    pub combined: *mut c_void,
    /// `[1]` i32: how many leading rows of those views this step holds.
    pub live: *mut c_void,
    pub ranks: i64,
    pub rank: i64,
    pub capacity: i64,
    pub hidden: i64,
    pub top: i64,
    pub dtype: i64,
    pub device: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; MESSAGE],
}

type LifecycleEntry = unsafe extern "C" fn(*mut Lifecycle, *mut c_void) -> i32;
type InfoEntry = unsafe extern "C" fn(*mut Info, *mut c_void) -> i32;
type FootprintEntry = unsafe extern "C" fn(*mut Lifecycle, *mut i64) -> i32;

impl TransportShape {
    /// The element type and extents of each region a transport of this shape lays out, in the
    /// order [`TransportViews`] names them: `states`, `ids`, `weights`, `combined` and `live`.
    pub fn regions(&self) -> [(DType, Vec<u64>); 5] {
        let rows = u64::from(self.ranks) * u64::from(self.max_tokens);
        let hidden = u64::from(self.hidden);
        let top = u64::from(self.top);
        [
            (self.dtype, vec![rows, hidden]),
            (DType::U32, vec![rows, top]),
            (DType::F32, vec![rows, top]),
            (self.dtype, vec![rows, hidden]),
            (DType::U32, vec![1]),
        ]
    }
}

/// The views of a transport, as the layer reads them.
#[derive(Clone, Debug)]
pub struct TransportViews {
    /// The transport's handle.
    pub transport: ExchangeTransport,
    /// `[ranks * capacity, hidden]`: the rows this rank received.
    pub states: Operand,
    /// `[ranks * capacity, top]` u32: their expert ids.
    pub ids: Operand,
    /// `[ranks * capacity, top]` f32: their route weights.
    pub weights: Operand,
    /// `[ranks * capacity, hidden]`: where the rank's experts leave their sums.
    pub combined: Operand,
    /// `[1]` u32: the leading rows of those views this step holds.
    pub live: Operand,
}

/// A transport the worker owns: what the module's `create` returned, and the entries that drive
/// it through its life.
///
/// The worker ends a transport with [`Transport::release`], which frees what the module
/// created: its device memory and, for a module that drives NCCL itself, its communicator,
/// whose proxies' host shared memory outlives the process otherwise. A transport that is dropped
/// unreleased leaves those to the process's exit.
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
    /// Ledger-backed private VMM allocation backing DeepEP's 11 transport buffers (kept alive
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
        self.released = true;
        tracing::warn!(
            rank = self.shape.rank,
            device = self.shape.device,
            "expert transport dropped without calling Transport::release; running fallback cleanup"
        );
        if let Err(error) = self.lender.require_idle("an expert transport") {
            tracing::error!(
                %error,
                "cannot release dropped expert transport while view leases remain held; \
                 retaining NVML ledger reservation"
            );
            if let Some(res) = self._reservation.take() {
                let _ = std::mem::ManuallyDrop::new(res);
            }
            return;
        }
        let handle = self.stream.raw() as *mut std::ffi::c_void;
        let (release, call) = (self.release, &mut self.call);
        match self.stream.with_context(|| {
            // SAFETY: lender is idle so no launch can still reference this transport.
            unsafe { release(call, handle) }
        }) {
            Ok(0) => {
                drop(self._reservation.take());
                drop(self._private.take());
            }
            Ok(status) => {
                tracing::error!(
                    status,
                    message = abi::message(&call.error).unwrap_or(""),
                    "fallback expert transport release failed"
                );
                if let Some(res) = self._reservation.take() {
                    let _ = std::mem::ManuallyDrop::new(res);
                }
            }
            Err(error) => {
                tracing::error!(%error, "fallback expert transport context switch failed");
                if let Some(res) = self._reservation.take() {
                    let _ = std::mem::ManuallyDrop::new(res);
                }
            }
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
        let group_ptr = group.as_ptr();
        let retained_group = Arc::new(group);
        let mut call = shape.lifecycle(group_ptr)?;

        let (private_alloc, reservation) = match shape.kind() {
            Kind::DeepEp => {
                let bytes = usize::try_from(footprint)
                    .map_err(|_| Error::Shape("exchange private storage overflows usize".into()))?;
                let alloc = Arc::new(private::allocate(device, bytes).map_err(Error::Platform)?);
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

        let handle = stream.raw() as *mut std::ffi::c_void;
        // The entry allocates the transport's device memory and exchanges its handles on the
        // device the calling thread holds current, as the CUDA runtime it calls reads it
        // (`cudaGetDevice`), so the stream's context is current for the call: the thread that
        // creates a rank's transport may hold no context, or another device's.
        let status = stream
            .with_context(|| {
                // SAFETY: `call` has the layout the header declares, and `retained_group` keeps
                // the heap-pinned `HostGroup` and its backing alive across the call.
                unsafe { create(&mut call, handle) }
            })
            .map_err(Error::Platform)?;
        check(status, "create", &call.error)?;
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
    /// a peer reads. The group `create` was given must stay alive until this returns.
    ///
    /// Nothing may launch over the transport after it: every lease of its views must have
    /// returned, which a graph captured over them does after its last replay (`platform::Lender`).
    /// The release waits for the leases dropped so far and refuses while one is still held.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] with `platform::Error::Leased` while a lease of the views is held:
    /// the memory is then left to the process's exit, and the other ranks' releases wait for
    /// this one; [`Error::Platform`] when
    /// the stream's context cannot be made current, or the module's refusal; the module's memory
    /// is then left to the process's exit.
    pub fn release(mut self) -> Result<()> {
        self.lender.require_idle("an expert transport")?;
        self.released = true;
        let handle = self.stream.raw() as *mut std::ffi::c_void;
        // The entry frees on the device the calling thread holds current, as `create` allocates.
        let (release, call) = (self.release, &mut self.call);
        let status = self
            .stream
            .with_context(|| {
                // SAFETY: the transport is live, nothing launches over it any longer, and the
                // call has the header's layout; its group is the caller's to keep until now.
                unsafe { release(call, handle) }
            })
            .map_err(Error::Platform)?;
        let checked = check(status, "release", &call.error);
        // Drop `_reservation` and `_private` only after the native `release` entry finishes
        // unmapping/releasing physical memory.
        if checked.is_ok() {
            drop(self._reservation.take());
            drop(self._private.take());
        } else if let Some(res) = self._reservation.take() {
            let _ = std::mem::ManuallyDrop::new(res);
        }
        checked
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
        let mut call = shape.lifecycle(std::ptr::null())?;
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

    /// The handle a launch borrows.
    pub fn handle(&self) -> ExchangeTransport {
        // SAFETY: the value `create` returned, alive until `release`.
        unsafe { ExchangeTransport::from_handle(self.call.transport) }
    }

    /// The transport's views, as the module laid them out, each leased from the transport: its
    /// release refuses while a view, a tensor over one or a graph captured over one is held.
    pub fn views(&self) -> Result<TransportViews> {
        let mut info = Info {
            transport: self.call.transport,
            states: std::ptr::null_mut(),
            ids: std::ptr::null_mut(),
            weights: std::ptr::null_mut(),
            combined: std::ptr::null_mut(),
            live: std::ptr::null_mut(),
            ranks: 0,
            rank: 0,
            capacity: 0,
            hidden: 0,
            top: 0,
            dtype: 0,
            device: 0,
            error: [0; MESSAGE],
        };
        // SAFETY: `info` has the layout the header declares; this entry issues no device work.
        let status = unsafe { (self.info)(&mut info, std::ptr::null_mut()) };
        check(status, "info", &info.error)?;
        let [states, ids, weights, combined, live] = self.shape.regions();
        let view = |name: &str,
                    pointer: *mut c_void,
                    (dtype, dims): (DType, Vec<u64>)|
         -> Result<Operand> {
            let elements: u64 = dims.iter().product();
            if elements > 0 && pointer.is_null() {
                return Err(Error::Native {
                    entry: "hlse_expert_exchange_info".to_owned(),
                    status: 0,
                    message: Some(format!("null device pointer for transport region `{name}`")),
                });
            }
            let bytes = abi::bytes(dtype)
                .map(|size| elements * size)
                .unwrap_or_else(|| elements.div_ceil(2));
            let bytes = usize::try_from(bytes)
                .map_err(|_| Error::Shape("a transport region past the address space".into()))?;
            // SAFETY: the region is memory the module's `create` made for this transport, which
            // `release` frees only once the lender states no lease of it is held.
            let lease = unsafe { self.lender.lease_foreign(pointer, bytes) };
            Operand::leased(&lease, dtype, &dims)
        };
        Ok(TransportViews {
            transport: self.handle(),
            states: view("states", info.states, states)?,
            ids: view("ids", info.ids, ids)?,
            weights: view("weights", info.weights, weights)?,
            combined: view("combined", info.combined, combined)?,
            live: view("live", info.live, live)?,
        })
    }

    /// Writes the step's agreed capacity on `stream`, ahead of the step's first launch.
    pub fn step(&mut self, capacity: u32, stream: &Stream) -> Result<()> {
        self.call.capacity = i64::from(capacity);
        let handle = stream.raw() as *mut std::ffi::c_void;
        // The entry issues its write on the device the calling thread holds current, as `create`
        // does, so the stream's context is current for the call.
        let (step, call) = (self.step, &mut self.call);
        let status = stream
            .with_context(|| {
                // SAFETY: the transport is live and the call has the header's layout.
                unsafe { step(call, handle) }
            })
            .map_err(Error::Platform)?;
        check(status, "step", &self.call.error)
    }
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

/// The transport the base runs for an expert group, decided once from the group's shape: the
/// one choice the base makes of how routes travel (module documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// FlashInfer's NVLink all-to-all, for a group whose every rank holds experts.
    Alltoall,
    /// DeepEP's elastic dispatch and combine, for a group whose leading ranks hold no experts.
    DeepEp,
}

impl Kind {
    /// The transport of a group whose `attention` leading ranks hold no experts.
    #[must_use]
    pub const fn of(attention: u32) -> Self {
        match attention {
            0 => Self::Alltoall,
            _ => Self::DeepEp,
        }
    }
}

/// Finds the unique kernel package in `sources` that provides every file in `files`.
///
/// Discovering the package from the generation's `Sources` avoids hardcoding a specific package
/// name such as `"builtin-kernels"` inside `ops`.
fn exchange_package(sources: &compute::Sources, files: [&str; 2]) -> Result<String> {
    let mut seen: std::collections::BTreeMap<&str, u8> = std::collections::BTreeMap::new();
    for (package, file, _) in sources.files() {
        let entry = seen.entry(package).or_insert(0);
        if file == files[0] {
            *entry |= 1;
        } else if file == files[1] {
            *entry |= 2;
        }
    }
    let matched: Vec<&str> = seen
        .iter()
        .filter_map(|(&package, &mask)| (mask == 3).then_some(package))
        .collect();
    match matched.as_slice() {
        [package] => Ok((*package).to_owned()),
        [] => {
            let held: Vec<&str> = seen.keys().copied().collect();
            Err(Error::Compile(format!(
                "{NAME}: no kernel package in sources provides {:?} (available packages: {held:?})",
                files
            )))
        }
        many => Err(Error::Compile(format!(
            "{NAME}: multiple kernel packages provide {:?}: {many:?}",
            files
        ))),
    }
}

/// Resolves the `alltoall` or DeepEP kernel source files from `sources` and builds the
/// compilation constants for `args`.
fn resolve_source(
    sources: &compute::Sources,
    args: &ExchangeArgs,
) -> Result<(crate::dispatch::Named, Vec<(String, compute::Value)>)> {
    let (files, constants) = match Kind::of(args.attention) {
        Kind::Alltoall => (
            [
                "exchange/alltoall/build.py",
                "exchange/alltoall/exchange.cu",
            ],
            Vec::new(),
        ),
        Kind::DeepEp => (
            ["exchange/deepep/build.py", "exchange/deepep/exchange.cu"],
            vec![
                ("hidden".to_owned(), args.hidden.into()),
                ("top".to_owned(), args.top.into()),
                ("experts".to_owned(), args.experts.into()),
                ("max_tokens".to_owned(), args.max_tokens.into()),
                ("ranks".to_owned(), args.ranks.into()),
                ("attention".to_owned(), args.attention.into()),
                ("multiprocessors".to_owned(), args.multiprocessors.into()),
                (
                    "exchange_multiprocessors".to_owned(),
                    DEEPEP_MULTIPROCESSORS.into(),
                ),
                ("queue_pairs".to_owned(), QUEUE_PAIRS.into()),
            ],
        ),
    };
    let package = exchange_package(sources, files)?;
    Ok((
        crate::dispatch::Named {
            kind: builder::Kind::Nvcc,
            module: "build".to_owned(),
            kernel: None,
            files: vec![
                crate::dispatch::NamedFile {
                    path: "build.py".to_owned(),
                    package: package.clone(),
                    file: files[0].to_owned(),
                },
                crate::dispatch::NamedFile {
                    path: "exchange.cu".to_owned(),
                    package,
                    file: files[1].to_owned(),
                },
            ],
        },
        constants,
    ))
}

/// The multiprocessors DeepEP's dispatch and combine run on (its `num_sms`), of the device's: the
/// rest are left to the work beside the exchange. Their copy and reduce epilogues run on every
/// multiprocessor of the device.
const DEEPEP_MULTIPROCESSORS: u32 = 24;

/// The RDMA queue pairs DeepEP's kernels address (its `num_qps`), the allocation DeepEP makes for
/// a buffer that may span RDMA ranks without fast RDMA atomics. A group of this transport is one
/// NVLink domain, whose kernels move every row through peer-mapped windows and use no queue pair.
const QUEUE_PAIRS: u32 = 129;

/// The most routes per token the exchanges carry.
const MAX_TOP: u32 = 32;

/// The name the exchange's refusals carry.
const NAME: &str = "expert_exchange";

/// Refuses arguments no exchange launches: the rules every transport's launch meets.
fn refused(args: &ExchangeArgs) -> Result<()> {
    let hidden = u64::from(args.hidden);
    let top = u64::from(args.top);
    let tokens = u64::from(args.tokens);

    if args.tokens > args.max_tokens {
        return Err(Error::argument(
            NAME,
            format!("{tokens} rows exceed the transport's {}", args.max_tokens),
        ));
    }
    if args.top == 0 || args.top > MAX_TOP || args.ranks == 0 || args.attention >= args.ranks {
        return Err(Error::argument(
            NAME,
            format!(
                "{} routes per token over {} ranks of which {} hold no experts",
                args.top, args.ranks, args.attention
            ),
        ));
    }
    if let Some(live) = &args.live {
        live.require_shape(NAME, &[1])?;
        if live.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!("expected a u32 live count, found {}", abi::name(live.dtype)),
            ));
        }
    }
    match args.mode {
        Mode::Dispatch => {
            args.state.require_shape(NAME, &[tokens, hidden])?;
            if tokens != 0 {
                args.state.require_row(NAME, args.dtype, hidden)?;
            }
            args.ids.require_shape(NAME, &[tokens, top])?;
            args.weights.require_shape(NAME, &[tokens, top])?;
            if args.ids.dtype != DType::U32 || args.weights.dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    "a dispatch sends u32 expert ids and FP32 route weights",
                ));
            }
        }
        Mode::Combine => {
            args.out.require_shape(NAME, &[tokens, hidden])?;
            if tokens != 0 {
                args.out.require_row(NAME, args.dtype, hidden)?;
            }
        }
    }
    Ok(())
}

/// A device address as a call structure's pointer.
fn address<T>(operand: &Operand) -> *const T {
    operand.address() as usize as *const T
}

/// Launches the group's transport in the direction `args` states, over the transport it names.
/// Under a meta context the module is recorded and nothing is launched; a launching context's
/// call runs over the group's transport.
///
/// # Errors
///
/// What [`refused`] refuses; a launching context's call without a transport; the module's refusal.
pub(crate) fn launch(args: &ExchangeArgs) -> Result<()> {
    refused(args)?;

    // Enforce lease retention on every device operand passed into the native exchange struct so
    // captured graphs can never bake an unleased address.
    match args.mode {
        Mode::Dispatch => {
            crate::kernel::hold_operand(&args.state)?;
            crate::kernel::hold_operand(&args.ids)?;
            crate::kernel::hold_operand(&args.weights)?;
        }
        Mode::Combine => {
            crate::kernel::hold_operand(&args.out)?;
        }
    }
    if let Some(live) = &args.live {
        crate::kernel::hold_operand(live)?;
    }

    // The transport is the group's launch resource, like the stream: a profile run computes the
    // call before any transport exists.
    let transport = match args
        .transport
        .filter(|transport| !transport.handle().is_null())
    {
        Some(transport) => transport.handle(),
        None if compute::device()?.is_none() => std::ptr::null_mut(),
        None => {
            return Err(Error::argument(
                NAME,
                "the call passed no transport; the exchange runs over the group's workspace",
            ));
        }
    };

    let tokens = i64::from(args.tokens);
    let mut call = Call {
        transport,
        states: address(&args.state),
        ids: address(&args.ids),
        weights: address(&args.weights),
        live: args.live.as_ref().map_or(std::ptr::null(), address),
        out: address::<c_void>(&args.out).cast_mut(),
        mode: args.mode as i64,
        tokens,
        top: i64::from(args.top),
        hidden: i64::from(args.hidden),
        experts: i64::from(args.experts),
        max_tokens: i64::from(args.max_tokens),
        ranks: i64::from(args.ranks),
        dtype: abi::code(args.dtype)?,
        error: [0; MESSAGE],
    };
    let generation = crate::context::current(NAME)?
        .state()
        .kernels
        .clone()
        .ok_or_else(|| {
            Error::Compile(format!(
                "{NAME}: the context carries no kernel generation to resolve sources"
            ))
        })?;
    let (source, constants) = resolve_source(generation.sources(), args)?;
    compute::launch(
        &compute::module_named(&source, &constants)?,
        LaunchGrid::linear(1)?,
        &mut [Arg::Native(&mut call)],
    )
}

impl Transport {
    /// The module that creates, steps, describes and releases a transport of `shape`, and that
    /// its dispatches and combines launch: the one `generation` loaded for the forwards that
    /// exchange, which reached it in their profile run.
    ///
    /// # Errors
    ///
    /// A generation that states no build to key the module with, holds no exchange kernel sources,
    /// or did not load the module.
    pub fn module(generation: &Generation, shape: &TransportShape) -> Result<Arc<Image>> {
        let (source, constants) =
            resolve_source(generation.sources(), &shape.args(Mode::Dispatch))?;
        let key = generation.named_key(&source, &constants)?;
        generation.module(&key).ok_or_else(|| Error::MissingModule {
            name: NAME.to_owned(),
            key: key.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(attention_ranks: u32) -> TransportShape {
        TransportShape {
            ranks: 4,
            rank: 0,
            experts: 128,
            hidden: 2048,
            max_tokens: 16,
            top: 8,
            dtype: DType::BF16,
            device: 0,
            multiprocessors: 148,
            attention_ranks,
        }
    }

    /// A group whose every rank holds experts runs the all-to-all, one with ranks that hold none
    /// DeepEP's dispatch and combine.
    #[test]
    fn the_transport_is_the_groups_shape() {
        assert_eq!(shape(0).kind(), Kind::Alltoall);
        assert_eq!(shape(2).kind(), Kind::DeepEp);
    }

    /// A dispatch whose views meet its shape passes before any transport exists, as a profile run
    /// calls it; more rows than the transport holds are refused.
    #[test]
    fn a_dispatch_is_checked_against_the_transport() {
        let view = |dtype, dims: &[u64]| Operand::meta(0x1000, dtype, dims);
        let dispatch = |tokens: u64| ExchangeArgs {
            tokens: tokens as u32,
            state: view(DType::BF16, &[tokens, 2048]),
            ids: view(DType::U32, &[tokens, 8]),
            weights: view(DType::F32, &[tokens, 8]),
            ..shape(0).args(Mode::Dispatch)
        };
        refused(&dispatch(4)).unwrap();

        let refusal = refused(&dispatch(32)).unwrap_err().to_string();
        assert!(refusal.contains("exceed the transport's 16"), "{refusal}");
    }

    #[test]
    fn owned_host_group_pins_abi_and_retains_backing_until_drop() {
        unsafe extern "C" fn noop_gather(
            _: *mut c_void,
            _: *const c_void,
            _: *mut c_void,
            _: i64,
        ) -> i32 {
            0
        }
        unsafe extern "C" fn noop_barrier(_: *mut c_void) -> i32 {
            0
        }

        let backing = Arc::new(42_u64);
        let abi = HostGroup {
            handle: Arc::as_ptr(&backing).cast_mut().cast(),
            communicator: std::ptr::null_mut(),
            ranks: 1,
            rank: 0,
            device: 0,
            all_gather: noop_gather,
            barrier: noop_barrier,
            error: [0; MESSAGE],
        };
        // SAFETY: `backing` is retained inside `OwnedHostGroup` and callbacks are no-ops.
        let owned = unsafe { OwnedHostGroup::new(abi, Arc::clone(&backing)) };
        let pinned_addr = owned.as_ptr() as usize;
        assert_eq!(Arc::strong_count(&backing), 2);

        let wrapped = Arc::new(owned);
        let moved_addr = wrapped.as_ptr() as usize;
        assert_eq!(pinned_addr, moved_addr);

        drop(wrapped);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    fn resolve_source_discovers_package_from_sources_and_rejects_missing_or_ambiguous() {
        let custom = compute::Sources::of([
            ("custom-exchange", "exchange/alltoall/build.py", "pass"),
            ("custom-exchange", "exchange/alltoall/exchange.cu", ""),
            ("custom-exchange", "exchange/deepep/build.py", "pass"),
            ("custom-exchange", "exchange/deepep/exchange.cu", ""),
        ]);

        let (alltoall, constants) =
            resolve_source(&custom, &shape(0).args(Mode::Dispatch)).unwrap();
        assert!(constants.is_empty());
        assert_eq!(alltoall.files.len(), 2);
        assert!(
            alltoall
                .files
                .iter()
                .all(|f| f.package == "custom-exchange")
        );

        let (deepep, constants) = resolve_source(&custom, &shape(1).args(Mode::Dispatch)).unwrap();
        assert!(!constants.is_empty());
        assert!(deepep.files.iter().all(|f| f.package == "custom-exchange"));

        let missing = resolve_source(&compute::Sources::default(), &shape(0).args(Mode::Dispatch))
            .unwrap_err();
        assert!(matches!(missing, Error::Compile(_)), "{missing:?}");

        let ambiguous = compute::Sources::of([
            ("pkg-a", "exchange/alltoall/build.py", "pass"),
            ("pkg-a", "exchange/alltoall/exchange.cu", ""),
            ("pkg-b", "exchange/alltoall/build.py", "pass"),
            ("pkg-b", "exchange/alltoall/exchange.cu", ""),
        ]);
        let err = resolve_source(&ambiguous, &shape(0).args(Mode::Dispatch)).unwrap_err();
        assert!(matches!(err, Error::Compile(_)), "{err:?}");
    }
}
