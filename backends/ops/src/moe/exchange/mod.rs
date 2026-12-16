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

mod transport;

use std::ffi::{c_char, c_void};
use std::fmt;

use tensor::DType;

pub use transport::{OwnedHostGroup, Transport};

use crate::Operand;
use crate::abi::{self, MESSAGE};
use crate::compute::{self, Arg};
use crate::kernel::NativeCall;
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
    /// `[tokens, hidden]` states to send (activation dtype, or `F8E4M3` when `scales` is `Some`).
    pub state: Operand,
    /// Optional `[tokens, hidden / 32]` `F8E8M0` MXFP8 block scales for quantized FP8 dispatch;
    /// `None` for standard activation-dtype dispatch or combine.
    pub scales: Option<Operand>,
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
    /// Dispatch: `[tokens, hidden]` rows to send (`dtype` or `HLSE_DTYPE_F8E4M3` when `scales` is non-null).
    pub states: *const c_void,
    /// Dispatch: `[tokens, hidden / 32]` `HLSE_DTYPE_F8E8M0` block scales for MXFP8 dispatch, or null.
    pub scales: *const c_void,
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
            scales: None,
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
    pub(super) fn lifecycle(&self, group: Option<&OwnedHostGroup>) -> Result<Lifecycle> {
        Ok(Lifecycle {
            transport: std::ptr::null_mut(),
            group: group.map_or(std::ptr::null(), OwnedHostGroup::as_ptr),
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
    /// `[ranks * capacity, hidden]` rows received, in the activation's type (or leading
    /// `[ranks * capacity, hidden]` `F8E4M3` codes on quantized MXFP8 dispatch).
    pub states: *mut c_void,
    /// `[ranks * capacity, hidden / 32]` `F8E8M0` scales received on quantized MXFP8 dispatch,
    /// or null when unsupported by the transport/shape.
    pub scales: *mut c_void,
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

impl Info {
    /// Zeroed query structure targeting `transport` for `hlse_expert_exchange_info`.
    pub(super) fn empty(transport: *mut c_void) -> Self {
        Self {
            transport,
            states: std::ptr::null_mut(),
            scales: std::ptr::null_mut(),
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
        }
    }
}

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
    /// `[ranks * capacity, hidden / 32]` `F8E8M0`: the block scales this rank received on
    /// quantized MXFP8 dispatch; `None` when the transport/shape does not expose a scales region.
    pub scales: Option<Operand>,
    /// `[ranks * capacity, top]` u32: their expert ids.
    pub ids: Operand,
    /// `[ranks * capacity, top]` f32: their route weights.
    pub weights: Operand,
    /// `[ranks * capacity, hidden]`: where the rank's experts leave their sums.
    pub combined: Operand,
    /// `[1]` u32: the leading rows of those views this step holds.
    pub live: Operand,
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
pub(super) fn resolve_source(
    sources: &compute::Sources,
    args: &ExchangeArgs,
) -> Result<crate::sources::NamedCall> {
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
                    exchange_multiprocessors_for_topology(args.ranks, args.multiprocessors).into(),
                ),
                ("queue_pairs".to_owned(), args.ranks.max(1).into()),
            ],
        ),
    };
    let package = exchange_package(sources, files)?;
    Ok((
        hlse::compute::Source::Cuda {
            module: "build".to_owned(),
            files: vec![
                hlse::compute::File {
                    path: "build.py".to_owned(),
                    package: package.clone(),
                    file: files[0].to_owned(),
                },
                hlse::compute::File {
                    path: "exchange.cu".to_owned(),
                    package,
                    file: files[1].to_owned(),
                },
            ],
        },
        constants,
    ))
}

/// Derives DeepEP's dispatch/combine multiprocessor count directly from expert-group topology:
/// allocates one send + one receive multiprocessor per rank in the group (`2 * ranks`), capped by
/// the device's available `multiprocessors` and kept even on multi-SM devices so 2-CTA send/recv
/// pairs schedule symmetrically.
const fn exchange_multiprocessors_for_topology(ranks: u32, device_sms: u32) -> u32 {
    if device_sms <= 1 {
        return 1;
    }
    let effective_ranks = if ranks == 0 { 1 } else { ranks };
    let desired = effective_ranks.saturating_mul(2);
    let capped = if desired > device_sms {
        device_sms
    } else {
        desired
    };
    let even = capped & !1;
    if even < 2 { 2 } else { even }
}

/// The name the exchange's refusals carry.
pub(super) const NAME: &str = "expert_exchange";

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
    if args.top == 0 || args.ranks == 0 || args.attention >= args.ranks {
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
            if let Some(scales) = &args.scales {
                if !args.hidden.is_multiple_of(32) || args.hidden == 0 {
                    return Err(Error::argument(
                        NAME,
                        format!(
                            "quantized MXFP8 dispatch requires hidden divisible by 32, found {}",
                            args.hidden
                        ),
                    ));
                }
                let scale_cols = hidden / 32;
                scales.require_shape(NAME, &[tokens, scale_cols])?;
                if tokens != 0 {
                    args.state.require_row(NAME, DType::F8E4M3, hidden)?;
                    scales.require_row(NAME, DType::F8E8M0, scale_cols)?;
                }
            } else if tokens != 0 {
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
            if args.scales.is_some() {
                return Err(Error::argument(
                    NAME,
                    "combine does not accept quantized dispatch scales",
                ));
            }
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
            if let Some(scales) = &args.scales {
                crate::kernel::hold_operand(scales)?;
            }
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
    let transport = match args.transport {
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
        scales: args.scales.as_ref().map_or(std::ptr::null(), address),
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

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

        // Native MXFP8 dispatch validates F8E4M3 codes + F8E8M0 [tokens, hidden/32] scales.
        let quantized = ExchangeArgs {
            tokens: 4,
            state: view(DType::F8E4M3, &[4, 2048]),
            scales: Some(view(DType::F8E8M0, &[4, 64])),
            ids: view(DType::U32, &[4, 8]),
            weights: view(DType::F32, &[4, 8]),
            ..shape(0).args(Mode::Dispatch)
        };
        refused(&quantized).unwrap();

        // Wrong scale dtype or state dtype is rejected before touching any device kernel.
        let bad_scale = ExchangeArgs {
            scales: Some(view(DType::U8, &[4, 64])),
            ..quantized.clone()
        };
        assert!(refused(&bad_scale).is_err());

        let bad_state = ExchangeArgs {
            state: view(DType::BF16, &[4, 2048]),
            ..quantized
        };
        assert!(refused(&bad_state).is_err());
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
        assert_eq!(alltoall.files().len(), 2);
        assert!(
            alltoall
                .files()
                .iter()
                .all(|f| f.package == "custom-exchange")
        );

        let (deepep, constants) = resolve_source(&custom, &shape(1).args(Mode::Dispatch)).unwrap();
        assert!(!constants.is_empty());
        assert!(
            deepep
                .files()
                .iter()
                .all(|f| f.package == "custom-exchange")
        );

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

    #[test]
    fn exchange_multiprocessors_derives_from_group_topology_and_device_cap() {
        // 1 send + 1 recv SM per rank in the expert group, capped by the device's SM count.
        assert_eq!(exchange_multiprocessors_for_topology(4, 128), 8);
        assert_eq!(exchange_multiprocessors_for_topology(8, 128), 16);
        assert_eq!(exchange_multiprocessors_for_topology(32, 48), 48);
        assert_eq!(exchange_multiprocessors_for_topology(32, 15), 14);
        assert_eq!(exchange_multiprocessors_for_topology(1, 2), 2);
        assert_eq!(exchange_multiprocessors_for_topology(4, 1), 1);
    }

    #[test]
    fn loaded_module_returns_none_when_exchange_module_is_unloaded() {
        let sources = compute::Sources::of([
            ("custom-exchange", "exchange/alltoall/build.py", "pass"),
            ("custom-exchange", "exchange/alltoall/exchange.cu", ""),
        ]);
        let generation = crate::Generation::new(1)
            .with_sources(Arc::new(sources))
            .with_build(Arc::new(builder::Build::new(
                "test",
                "sm_100a",
                "NVIDIA GB200",
            )));
        let shape = shape(0);

        assert!(
            Transport::loaded_module(&generation, &shape)
                .expect("loaded_module must resolve key cleanly")
                .is_none(),
            "loaded_module must return Ok(None) when generation never loaded expert_exchange"
        );
        assert!(
            matches!(
                Transport::module(&generation, &shape),
                Err(crate::Error::MissingModule { .. })
            ),
            "Transport::module must still report MissingModule when a caller requires the module"
        );
    }
}
