//! Expert-parallel exchange: moving routes to the ranks that hold their experts.
//!
//! A rank routes every token to `top` logical experts, of which only its
//! `[local_offset, local_offset + local_experts)` window is resident. The exchange carries each
//! route's payload — the hidden state, the expert id and the route weight — to the rank that holds
//! the expert (dispatch), and returns each token's partial expert sums to the rank that owns the
//! token (combine). Each kernel (`alltoall`, `deepep`, `megamoe`) is a native module, because
//! the transport's workspace and its handshake are its host code; a call resolves the kernel at
//! its key ([`ExpertExchange::key`]). A kernel whose one launch runs the whole expert layer states
//! so in [`Info::fused`] and takes [`Mode::Fused`] instead of the two directions.
//!
//! # Who owns the transport
//!
//! The transport is a device-resident workspace shared between the ranks of one expert group. It is
//! an execution resource, so the worker creates it through the lifecycle entries of the module the
//! exchange's kernel launches for the group's shape ([`Transport::module`], [`Transport`]), keeps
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

use std::ffi::{c_char, c_void};
use std::fmt;
use std::sync::Arc;

use platform::DevicePtr;
use platform::Stream;
use tensor::DType;

use crate::abi::{self, MESSAGE};
use crate::context::Context;
use crate::fp4::{ScaleLayout, ValueLayout};
use crate::generation::Generation;
use crate::kernel::{Image, NativeCall};
use crate::operand::Operand;
use crate::{Error, Operator, Result};

/// Which direction of the exchange one launch performs.
///
/// The call carries its number (`uniserve_exchange` in `uniserve_expert_exchange.h`).
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mode {
    /// Send every route to the rank holding its expert.
    Dispatch = 0,
    /// Return every token's partial expert sums to the rank holding the token.
    Combine = 1,
    /// Dispatch, run this layer's experts and combine, in one launch.
    Fused = 2,
}

impl fmt::Display for Mode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Dispatch => "dispatch",
            Self::Combine => "combine",
            Self::Fused => "fused",
        })
    }
}

/// The transport an exchange runs over: a borrowed, non-owning handle.
///
/// The module's lifecycle entries create it on the device and keep it for the life of the expert
/// group; the worker owns that lifetime and passes the handle here. A handle is only valid on the
/// device and with the group it was created for, and only between its creation and its release.
#[derive(Clone, Copy)]
pub struct ExchangeTransport {
    handle: *mut c_void,
}

// SAFETY: the handle is an opaque address the module reads on the thread that launches, and nothing
// here dereferences it; a forward that carries it may be built on one thread and used on another.
unsafe impl Send for ExchangeTransport {}
// SAFETY: as above: sharing the address reads nothing through it.
unsafe impl Sync for ExchangeTransport {}

impl ExchangeTransport {
    /// Borrow the module's transport from its opaque handle.
    ///
    /// # Safety
    ///
    /// `handle` must be the value the module's creation entry returned for this device and group,
    /// and must stay valid for every launch this transport is passed to.
    pub const unsafe fn from_handle(handle: *mut c_void) -> Self {
        Self { handle }
    }

    /// The opaque handle the module reads.
    pub fn handle(self) -> *mut c_void {
        self.handle
    }
}

impl fmt::Debug for ExchangeTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ExchangeTransport")
            .field(&format_args!("0x{:x}", self.handle as usize))
            .finish()
    }
}

/// The arguments of one exchange launch.
///
/// At [`Mode::Dispatch`] the rank sends its rows in `state`, `ids` and `weights`; what it received
/// stands in the transport's views afterwards. At [`Mode::Combine`] the rows its experts computed
/// stand in the transport's combined view, and the module writes the rank's own rows into `out`.
/// At [`Mode::Fused`] one launch reads `ids` and `weights` and writes `out`, with the layer's
/// expert operands in `fused`. Views a mode does not read are empty views
/// ([`Operand::unread`]).
#[derive(Clone, crate::Args)]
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
    #[written]
    pub out: Operand,
    /// The layer's expert operands, for a fused launch.
    pub fused: Option<FusedLayer>,
    /// Hidden elements of one row.
    pub hidden: u32,
    /// An expert's gated width, which a kernel that runs the experts compiles for.
    pub intermediate: u32,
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
    /// Multiprocessors of the device the exchange runs on (`platform::DeviceId::multiprocessors`).
    /// A kernel whose grid spreads over the whole device compiles it for them: a persistent grid
    /// that synchronizes grid-wide needs every block resident, so it is sized to the device's
    /// count.
    pub multiprocessors: u32,
    /// Element type of the states.
    pub dtype: DType,
}

/// What a fused launch reads of one layer: its experts, as the loader laid them out, declared to
/// the modules as `uniserve_fused_layer`.
///
/// Each weight is `[local experts, rows, columns / 2]` packed values, read K-major, with its block
/// scales in a table of `scale_bytes` per expert. Every address is a device address the layer's
/// weights hold for the life of the model.
#[repr(C)]
#[derive(Clone, Copy, Debug, abi::Layout)]
pub struct FusedLayer {
    /// `[local, 2 * intermediate, hidden / 2]` packed values.
    pub up_gate: *const c_void,
    /// The first projection's block scales.
    pub up_gate_scales: *const c_void,
    /// `[local, hidden, intermediate / 2]` packed values.
    pub down: *const c_void,
    /// The second projection's block scales.
    pub down_scales: *const c_void,
    /// `[local]` f32 that dequantizes the first product.
    pub up_gate_alpha: *const f32,
    /// `[local]` f32 that dequantizes the second product.
    pub down_alpha: *const f32,
    /// `[local]` f32 that encodes the gated rows.
    pub gated_scale: *const f32,
    /// Bytes of one expert's block scales, first projection.
    pub up_gate_scale_bytes: i64,
    /// Bytes of one expert's block scales, second projection.
    pub down_scale_bytes: i64,
}

/// One launch of the exchange, declared to the modules as `uniserve_exchange_call`.
///
/// The structures of `expert_exchange` are generated into `uniserve_expert_exchange.h` with their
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
    /// Fused: this layer's expert operands.
    pub layer: *const FusedLayer,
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
/// `UniserveGroup`.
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
    /// An expert's gated width, for a backend that runs the experts.
    pub intermediate: u32,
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
    /// The arguments of a launch in `mode` over a transport of this shape that sends no row: what
    /// resolves the kernel whose module creates the transport and launches over it
    /// ([`Transport::module`]). A fused launch states a layer whose addresses are null, which
    /// no kernel reads for no row.
    #[must_use]
    pub fn args(&self, mode: Mode) -> ExchangeArgs {
        let layer = FusedLayer {
            up_gate: std::ptr::null(),
            up_gate_scales: std::ptr::null(),
            down: std::ptr::null(),
            down_scales: std::ptr::null(),
            up_gate_alpha: std::ptr::null(),
            down_alpha: std::ptr::null(),
            gated_scale: std::ptr::null(),
            up_gate_scale_bytes: 0,
            down_scale_bytes: 0,
        };
        // Views of no row, of the extents and element types a launch's views have.
        let empty = |dtype, width: u32| {
            Operand::new(DevicePtr::from_address(0), dtype, &[0, u64::from(width)])
        };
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
            fused: (mode == Mode::Fused).then_some(layer),
            hidden: self.hidden,
            intermediate: self.intermediate,
            top: self.top,
            experts: self.experts,
            max_tokens: self.max_tokens,
            ranks: self.ranks,
            attention: self.attention_ranks,
            multiprocessors: self.multiprocessors,
            dtype: self.dtype,
        }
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
            intermediate: i64::from(self.intermediate),
            capacity: 0,
            attention_ranks: i64::from(self.attention_ranks),
            error: [0; MESSAGE],
        })
    }
}

/// The transport's lifecycle call, as the executor drives it, declared to the modules as
/// `uniserve_exchange_lifecycle`.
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
    /// An expert's gated width, for a backend that runs the experts.
    pub intermediate: i64,
    /// Step entry: the rows per rank the group agreed for this step.
    pub capacity: i64,
    /// Leading ranks that hold no experts; zero when every rank holds some.
    pub attention_ranks: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; MESSAGE],
}

/// The views a transport holds, asked for once per transport and again after a restore, whose
/// addresses it must agree with; declared to the modules as `uniserve_exchange_info`.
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
    /// Fused: `[capacity, hidden / 2]` the encoded rows a rank sends.
    pub packed: *mut c_void,
    /// Fused: `[capacity, scale columns]` their block scales.
    pub packed_scales: *mut c_void,
    pub ranks: i64,
    pub rank: i64,
    pub capacity: i64,
    pub hidden: i64,
    pub top: i64,
    pub dtype: i64,
    pub device: i64,
    /// Nonzero when one launch runs the whole expert layer.
    pub fused: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; MESSAGE],
}

type LifecycleEntry = unsafe extern "C" fn(*mut Lifecycle, *mut c_void) -> i32;
type InfoEntry = unsafe extern "C" fn(*mut Info, *mut c_void) -> i32;
type FootprintEntry = unsafe extern "C" fn(*mut Lifecycle, *mut i64) -> i32;

impl TransportShape {
    /// The element type and extents of each region a transport of this shape lays out, in the
    /// order [`TransportViews`] names them: `states`, `ids`, `weights`, `combined`, `live`, `packed`
    /// and `packed_scales`.
    pub fn regions(&self) -> [(DType, Vec<u64>); 7] {
        let max_tokens = u64::from(self.max_tokens);
        let rows = u64::from(self.ranks) * max_tokens;
        let hidden = u64::from(self.hidden);
        let top = u64::from(self.top);
        [
            (self.dtype, vec![rows, hidden]),
            (DType::U32, vec![rows, top]),
            (DType::F32, vec![rows, top]),
            (self.dtype, vec![rows, hidden]),
            (DType::U32, vec![1]),
            (DType::U8, vec![max_tokens, hidden / 2]),
            (DType::F8E4M3, vec![max_tokens, hidden / 16]),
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
    /// `[capacity, hidden / 2]` u8: where a fused launch reads this rank's encoded rows.
    pub packed: Operand,
    /// `[capacity, hidden / 16]` block scales of those rows.
    pub packed_scales: Operand,
    /// Whether one launch runs the whole expert layer.
    pub fused: bool,
}

/// A transport the worker owns: what the module's `create` returned, and the entries that drive
/// it through its life.
///
/// The worker ends a transport with [`Transport::release`], which frees what the module
/// created: its device memory and, for a module that drives NCCL itself, its communicator,
/// whose proxies' host shared memory outlives the process otherwise. A transport that is dropped
/// unreleased leaves those to the process's exit.
pub struct Transport {
    /// Keeps the module loaded while the handle lives.
    _kernel: Arc<Image>,
    call: Lifecycle,
    step: LifecycleEntry,
    info: InfoEntry,
    release: LifecycleEntry,
    shape: TransportShape,
    /// The stream the transport was created on, whose device's context the module's entries
    /// run in.
    stream: Stream,
}

// SAFETY: a transport is created and driven on its device's thread, and moves there with its runner.
unsafe impl Send for Transport {}

impl Transport {
    /// Calls the module's `create` entry, collectively over the group.
    ///
    /// `group` must stay alive until [`Self::release`] returns, because the lifecycle entries reach
    /// the group through it. Every rank of the group calls this at the same point of its startup,
    /// each on its own thread, because `create` blocks until the ranks have met.
    pub fn create(
        kernel: Arc<Image>,
        group: *const HostGroup,
        shape: TransportShape,
        stream: &Stream,
    ) -> Result<Self> {
        // SAFETY: each symbol is the module's lifecycle or info entry, which takes the structure
        // its type names and the stream, as every native entry does (`kernel`).
        let (create, step, info, release) = unsafe {
            (
                kernel.native_symbol::<LifecycleEntry>("uniserve_expert_exchange_create")?,
                kernel.native_symbol::<LifecycleEntry>("uniserve_expert_exchange_step")?,
                kernel.native_symbol::<InfoEntry>("uniserve_expert_exchange_info")?,
                kernel.native_symbol::<LifecycleEntry>("uniserve_expert_exchange_release")?,
            )
        };
        let mut call = shape.lifecycle(group)?;
        let handle = stream.raw() as *mut std::ffi::c_void;
        // The entry allocates the transport's device memory and exchanges its handles on the
        // device the calling thread holds current, as the CUDA runtime it calls reads it
        // (`cudaGetDevice`), so the stream's context is current for the call: the thread that
        // creates a rank's transport may hold no context, or another device's.
        let status = stream
            .with_context(|| {
                // SAFETY: `call` has the layout the header declares, and `group` is the caller's
                // to keep.
                unsafe { create(&mut call, handle) }
            })
            .map_err(Error::Platform)?;
        check(status, "create", &call.error)?;
        Ok(Self {
            _kernel: kernel,
            call,
            step,
            info,
            release,
            shape,
            stream: stream.clone(),
        })
    }

    /// Calls the module's `release` entry, collectively over the group, which frees everything
    /// the module's `create` made. Every rank of the group calls this at the same point of its
    /// retirement, each on its own thread: the entry waits for every rank before any frees memory
    /// a peer reads. The group `create` was given must stay alive until this returns.
    ///
    /// Nothing may launch over the transport after it: the caller releases it once the graphs
    /// that captured launches over it are gone and the forwards that borrowed its handle ended.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the stream's context cannot be made current, or the module's
    /// refusal; the module's memory is then left to the process's exit.
    pub fn release(mut self) -> Result<()> {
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
        check(status, "release", &call.error)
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
        let footprint = unsafe {
            kernel.native_symbol::<FootprintEntry>("uniserve_expert_exchange_footprint")?
        };
        let mut call = shape.lifecycle(std::ptr::null())?;
        let mut bytes = 0_i64;
        // SAFETY: `call` has the layout the header declares, and the entry writes one `i64`.
        let status = unsafe { footprint(&mut call, &mut bytes) };
        check(status, "footprint", &call.error)?;
        u64::try_from(bytes).map_err(|_| Error::Native {
            entry: "uniserve_expert_exchange_footprint".to_owned(),
            status,
            message: Some(format!("the module stated {bytes} bytes")),
        })
    }

    /// The handle a launch borrows.
    pub fn handle(&self) -> ExchangeTransport {
        // SAFETY: the value `create` returned, alive until `release`.
        unsafe { ExchangeTransport::from_handle(self.call.transport) }
    }

    /// The transport's views, as the module laid them out.
    pub fn views(&self) -> Result<TransportViews> {
        let mut info = Info {
            transport: self.call.transport,
            states: std::ptr::null_mut(),
            ids: std::ptr::null_mut(),
            weights: std::ptr::null_mut(),
            combined: std::ptr::null_mut(),
            live: std::ptr::null_mut(),
            packed: std::ptr::null_mut(),
            packed_scales: std::ptr::null_mut(),
            ranks: 0,
            rank: 0,
            capacity: 0,
            hidden: 0,
            top: 0,
            dtype: 0,
            device: 0,
            fused: 0,
            error: [0; MESSAGE],
        };
        // SAFETY: `info` has the layout the header declares; this entry issues no device work.
        let status = unsafe { (self.info)(&mut info, std::ptr::null_mut()) };
        check(status, "info", &info.error)?;
        let [states, ids, weights, combined, live, packed, packed_scales] = self.shape.regions();
        let view = |pointer: *mut c_void, (dtype, dims): (DType, Vec<u64>)| {
            Operand::new(DevicePtr::from_address(pointer as u64), dtype, &dims)
        };
        Ok(TransportViews {
            transport: self.handle(),
            states: view(info.states, states),
            ids: view(info.ids, ids),
            weights: view(info.weights, weights),
            combined: view(info.combined, combined),
            live: view(info.live, live),
            packed: view(info.packed, packed),
            packed_scales: view(info.packed_scales, packed_scales),
            fused: info.fused != 0,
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
        entry: format!("uniserve_expert_exchange_{entry}"),
        status,
        message: abi::message(error).map(str::to_owned),
    })
}

/// The expert-parallel exchange.
pub struct ExpertExchange;

impl ExpertExchange {
    /// The arrangement of the `[up; gate]` stack's packed rows a fused launch reads
    /// ([`FusedLayer::up_gate`]): each thirty-two-row block leads with the gate rows.
    pub const FUSED_UP_GATE_VALUES: ValueLayout = ValueLayout::GateFirst;

    /// The arrangement of the `down` stack's packed rows a fused launch reads
    /// ([`FusedLayer::down`]): the checkpoint's own.
    pub const FUSED_DOWN_VALUES: ValueLayout = ValueLayout::Plain;

    /// The arrangement of both stacks' block scales a fused launch reads.
    pub const FUSED_SCALES: ScaleLayout = ScaleLayout::Swizzled128X4;

    /// The arrangement of the exchanged tokens' block scales a fused launch reads.
    pub const FUSED_TOKEN_SCALES: ScaleLayout = ScaleLayout::Linear;
}

impl Operator for ExpertExchange {
    const NAME: &'static str = proto::module::operator::EXPERT_EXCHANGE;

    type Args<'a> = ExchangeArgs;

    /// What the transport is: `fused` when one launch runs the whole expert layer,
    /// `disaggregated` when the group's leading ranks hold no experts, and nothing for a group
    /// whose every rank holds its share. A dispatch and its combine resolve one kernel, whose
    /// module made the transport both run over.
    fn key(args: &ExchangeArgs) -> String {
        match (args.mode, args.attention) {
            (Mode::Fused, _) => "fused".to_owned(),
            (_, 0) => String::new(),
            _ => "disaggregated".to_owned(),
        }
    }
}

impl Transport {
    /// The module the exchange's kernel in `generation` launches over a transport of `shape` in
    /// `mode`: the module whose lifecycle entries create, step, describe and release it.
    ///
    /// The call is resolved and its module's key computed as a profile run computes them, on the
    /// meta backend, so the module is the one `generation` loaded for the forwards that exchange.
    ///
    /// # Errors
    ///
    /// No kernel covering the shape's key, a kernel that refuses the shape, a kernel that names
    /// no module, or a module `generation` did not load.
    pub fn module(
        generation: &Generation,
        shape: &TransportShape,
        mode: Mode,
    ) -> Result<Arc<Image>> {
        let mut resolving = Generation::new(generation.number(), [])
            .with_registry(Arc::clone(generation.registry()));
        if let Some(build) = generation.build() {
            resolving = resolving.with_build(Arc::clone(build));
        }
        let context = Context::meta(None);
        context.set_kernels(Arc::new(resolving));
        context.record_launches();
        {
            let _guard = context.enter();
            crate::call::<ExpertExchange>(shape.args(mode))?;
        }

        // The call's entry is the path its kernel resolved to, the kernel's identity and the
        // key of every module its launch reached (`ops::call`).
        let launches = context.take_launches();
        let entry = launches
            .first()
            .map(|(_, entry, ..)| entry.as_str())
            .unwrap_or_default();
        let key = entry.split(' ').nth(2).ok_or_else(|| {
            Error::Metadata(format!("the exchange's kernel names no module: `{entry}`"))
        })?;
        let key = compile::Key::parse(key).map_err(|error| Error::Metadata(error.to_string()))?;
        generation.module(&key).ok_or_else(|| Error::MissingModule {
            name: ExpertExchange::NAME.to_owned(),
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
            intermediate: 768,
            max_tokens: 512,
            top: 8,
            dtype: DType::BF16,
            device: 0,
            multiprocessors: 148,
            attention_ranks,
        }
    }

    /// A dispatch and its combine resolve one kernel, a fused launch another, and a group whose
    /// leading ranks hold no experts a third.
    #[test]
    fn the_key_is_what_the_transport_is() {
        let key = |shape: TransportShape, mode| ExpertExchange::key(&shape.args(mode));
        assert_eq!(key(shape(0), Mode::Dispatch), "");
        assert_eq!(key(shape(0), Mode::Combine), "");
        assert_eq!(key(shape(0), Mode::Fused), "fused");
        assert_eq!(key(shape(2), Mode::Dispatch), "disaggregated");
        assert_eq!(key(shape(2), Mode::Combine), "disaggregated");
    }
}
