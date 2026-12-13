//! Planning: the host work a native module does for a call before any capture of the call.
//!
//! A native module may keep state it builds on a launch: a cuBLASLt plan chosen for a shape, a
//! kernel library it loads, a function attribute it raises, a device property it caches. That
//! work takes process-wide locks of the driver and the libraries (cuBLASLt's, the loader's,
//! the one an attribute change takes), and a stream capture open in the process meanwhile can
//! deadlock against it. Every such piece of work therefore happens in a **planning walk**
//! before the first capture of the call: the engine runs a bucket's forward under a planning
//! context ([`crate::Context::planning`]), which launches nothing, issues no copy and meets no
//! other rank, as a meta context does, and hands each native call it meets to the module's
//! [`PLAN_ENTRY`] instead of its launch entry.
//!
//! **The module's side.** A native module that does host work on a launch beyond enqueuing its
//! kernels exports
//!
//! ```c
//! int32_t hlse_plan(const <call>* call, hlse_plan* plan, void* stream);
//! ```
//!
//! with its launch entry's call structure. The plan entry does, for the call's shape, every piece
//! of host work the launch entry would do on its first launch of that shape on the current
//! device, so that a launch of the shape after it does none of it. It enqueues nothing of the
//! call's own: the call's tensors are a planning walk's addresses, whose memory holds no defined
//! values and which a replay reads. Some work is done only by running a kernel: cuBLASLt loads
//! an algorithm's kernels at its first `cublasLtMatmul`, a vendor runner loads a cubin inside
//! its `run`, and the measurement of equivalent candidates times them. Such a **run** happens
//! once for each thing it loads or measures on the device, on `stream`, with every operand it
//! writes or reads other than the call's weights placed in the plan's scratch memory (`scratch`,
//! `scratch_bytes`), which the entry zeroes where the run reads values; the call's weights are
//! read where they lie, and no other address of the call is touched. The entry adds the runs it
//! enqueued to `runs`. A module that does no host work on a launch exports no plan entry, and a
//! planning walk passes its calls.
//!
//! **The walk's side.** A planning walk's tensors take addresses from an allocator that no memory
//! backs ([`crate::Context::planning`]): what the forward reached of it is what a launch of the
//! bucket allocates, a workspace a plan entry states included, and so what the runner's region is
//! sized by. The scratch memory is the walk's [`Scratch`]: when an entry's run needs more scratch
//! than `scratch_bytes` holds, it writes the exact byte count it needs into `scratch_bytes` and
//! returns [`NEED_SCRATCH`] without enqueuing device work, so a growing planning region reallocates
//! to that exact size and retries the entry.
//!
//! The entry returns 0, [`NEED_SCRATCH`] to ask for more scratch, or another nonzero status with
//! the call structure's message set, as a launch entry does. Its runs are ordered on `stream` and
//! nothing else: the walk waits for the stream after an entry that ran something, so no kernel
//! library loads behind a kernel still in flight.
//!
//! **The workspace.** A call whose launch takes device workspace the caller allocates (a cuDNN
//! execution plan's) states its size in `workspace_bytes`: the entry writes it for the shape,
//! and a package asks for it before the launch with [`crate::compute::workspace`], which calls
//! the entry with no scratch memory, so it runs nothing. Outside a capture the entry does its
//! host work there; under a capture it reads what an earlier plan of the shape recorded and
//! refuses a shape it never planned, as its launch entry would. Outside a capture the query
//! answers even while the shape's run is still pending, since the launch that follows loads what
//! the run would; under a capture such a load would happen inside it, so the entry refuses the
//! query there: the shape is planned by a planning walk first.
//!
//! **The state.** A call whose kernels keep device state from one launch to the next states its
//! size in `state_bytes`: trtllm-gen's multi-CTA attention counts the CTAs of a split that
//! arrived in counters that must read zero when a launch starts, and that its last CTA returns
//! to zero. Such memory cannot be a forward's temporary, whose bytes another call of the step
//! reuses, so the runner computing the call holds it ([`crate::compute::state`]): one block for
//! as long as the runner lives, zeroed once when it is made, as large as the most any planning
//! walk of its buckets stated ([`Planned::state`]). The launches of a runner's forwards are
//! ordered on its stream, so its calls take the block in turn and each finds it zero. The entry
//! writes the bytes for the shape whenever it writes `workspace_bytes`; the launch entry refuses
//! a state operand that holds fewer.
//!
//! **A collective.** A module issued as a collective (`crate::collective::issue`) meets the other
//! ranks on the device, which a planning walk never does: its plan entry runs nothing, and its
//! work is host work (attributes, device properties).

use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use platform::{Lease, Stream};

use crate::abi;
use crate::kernel::Image;
use crate::{Error, Result};

/// The C entry a native module that does host work on a launch exports:
/// `int32_t hlse_plan(const <call>* call, hlse_plan* plan, void* stream)`.
pub const PLAN_ENTRY: &str = "hlse_plan";

/// Status returned by a module's [`PLAN_ENTRY`] when a run needs more scratch memory than
/// [`Plan::scratch_bytes`] offered: the entry writes the exact needed bytes into
/// [`Plan::scratch_bytes`] without enqueuing device work, so a growing planning region can
/// reallocate once to that exact size and retry the entry.
pub const NEED_SCRATCH: i32 = 2;

/// The signature of a module's [`PLAN_ENTRY`].
pub type Entry =
    unsafe extern "C" fn(call: *const c_void, plan: *mut Plan, stream: *mut c_void) -> i32;

/// What a planning walk hands a module's [`PLAN_ENTRY`], declared to the modules as
/// `hlse_plan` (`hlse_plan.h`, generated with its layout asserted: [`crate::abi`]).
#[repr(C)]
#[derive(abi::Layout)]
pub struct Plan {
    /// The device address of the scratch memory a run writes its operands in, aligned to 256
    /// bytes. It holds no defined values: a run zeroes what it reads.
    pub scratch: u64,
    /// The bytes of scratch memory at `scratch`.
    pub scratch_bytes: i64,
    /// The runs the entry enqueued on the stream, which it adds to.
    pub runs: i32,
    /// The bytes of device workspace a launch of the call takes, which the entry writes: the
    /// caller allocates them and passes them in the call's workspace operand. Zero for a call
    /// that takes none.
    pub workspace_bytes: i64,
    /// The bytes of device state a launch of the call keeps from one launch to the next, which
    /// the entry writes: the runner computing the call holds them zeroed for as long as it lives
    /// and passes them in the call's state operand ([`crate::compute::state`]), and every launch
    /// leaves the bytes it used zero again. Zero for a call that keeps none.
    pub state_bytes: i64,
}

/// What one planning walk did: the plan entries it called and the runs they enqueued, with the
/// host time from each such entry's call to the end of its runs on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Planned {
    /// The plan entries called.
    pub calls: u64,
    /// The runs those entries enqueued.
    pub runs: u64,
    /// The time of the calls that enqueued a run, their runs included.
    pub run_time: Duration,
    /// The most bytes of device state any call the walks met stated ([`Plan::state_bytes`]):
    /// what the runner of the walked buckets holds for their calls ([`crate::compute::state`]).
    pub state: u64,
}

/// What a plan entry stated of one call before its launch ([`workspace`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stated {
    /// The bytes of device workspace the launch takes ([`Plan::workspace_bytes`]).
    pub(crate) workspace: u64,
    /// The bytes of device state the launch keeps ([`Plan::state_bytes`]).
    pub(crate) state: u64,
}

/// The scratch memory of a planning walk's runs, which the walk's owner holds.
pub trait Scratch: Send + Sync {
    /// The scratch memory of at least `needed` bytes for a plan entry's run (pass `0` to borrow
    /// the current region without growing). While growing, the owner reallocates to `needed`
    /// bytes; once settled, requests past its held size are refused with [`Error::OutOfMemory`].
    /// It is the entry's until it returns, and its runs' until the walk waited for them.
    ///
    /// # Errors
    ///
    /// Device memory the owner cannot allocate, or [`Error::OutOfMemory`] on a settled region.
    fn lease(&self, needed: u64) -> Result<Lease>;
}

/// The device side of a planning or workspace-sizing context: the stream a plan entry's queries
/// and runs are ordered on, the optional scratch memory that full planning runs write, and what
/// the walk did so far.
pub struct Planner {
    stream: Stream,
    scratch: Option<Arc<dyn Scratch>>,
    planned: Mutex<Planned>,
}

impl Planner {
    /// A planner whose runs are ordered on `stream` and write in `scratch`.
    pub(crate) fn new(stream: Stream, scratch: Arc<dyn Scratch>) -> Arc<Self> {
        Arc::new(Self {
            stream,
            scratch: Some(scratch),
            planned: Mutex::new(Planned::default()),
        })
    }

    /// A workspace-sizing planner on `stream` with no scratch memory: answers
    /// [`crate::compute::workspace`] queries without enqueuing any planning runs or allocating GPU
    /// scratch.
    pub(crate) fn sizing(stream: Stream) -> Arc<Self> {
        Arc::new(Self {
            stream,
            scratch: None,
            planned: Mutex::new(Planned::default()),
        })
    }

    /// Whether this planner holds scratch memory for full planning runs (false for workspace-only
    /// sizing walks created by [`Self::sizing`]).
    pub(crate) fn has_scratch(&self) -> bool {
        self.scratch.is_some()
    }

    /// The stream the planner's runs are ordered on.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// What the walks under this planner did so far.
    pub fn planned(&self) -> Planned {
        *self.planned.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that a call the walk met keeps `bytes` of device state ([`Plan::state_bytes`]):
    /// the walk's [`Planned::state`] is the most any of its calls stated.
    pub(crate) fn note_state(&self, bytes: u64) {
        let mut planned = self.planned.lock().unwrap_or_else(PoisonError::into_inner);
        planned.state = planned.state.max(bytes);
    }

    /// Hands the native call at `call` of `image` to the module's plan entry, when it exports
    /// one; `message` reads the error text the entry wrote into the call structure.
    ///
    /// If the entry returns [`NEED_SCRATCH`] with a larger [`Plan::scratch_bytes`] and zero
    /// runs, the planner asks its [`Scratch`] for that exact byte count and retries the entry
    /// once the region grew.
    ///
    /// # Safety
    ///
    /// `call` points to the structure the module's entries declare, laid out as its header
    /// states, and stays valid for the call.
    pub(crate) unsafe fn plan(
        &self,
        image: &Image,
        call: *mut c_void,
        message: &dyn Fn() -> Option<String>,
    ) -> Result<()> {
        let Some(scratch) = &self.scratch else {
            return Ok(());
        };
        let Some(entry) = image.plan_entry() else {
            return Ok(());
        };
        let (plan, elapsed) = run_with_bounded_scratch(
            image.name(),
            |needed| scratch.lease(needed),
            Lease::bytes,
            |scratch| {
                // SAFETY: forwarded from the caller; `entry` comes from `image`.
                unsafe { enter_entry(entry, call, &self.stream, Some(scratch)) }
            },
            message,
        )?;
        let runs = u64::try_from(plan.runs).unwrap_or(0);
        let mut planned = self.planned.lock().unwrap_or_else(PoisonError::into_inner);
        planned.state = planned
            .state
            .max(u64::try_from(plan.state_bytes).unwrap_or(0));
        planned.calls += 1;
        if runs > 0 {
            planned.runs += runs;
            planned.run_time += elapsed;
        }
        Ok(())
    }
}

/// Runs a native plan entry, permitting a single exact scratch reallocation when the entry
/// returns [`NEED_SCRATCH`] with zero enqueued runs and a strictly larger byte requirement, and
/// accumulating elapsed wall-clock time reported by the backend runner.
fn run_with_bounded_scratch<L>(
    name: &str,
    mut lease: impl FnMut(u64) -> Result<L>,
    offered_bytes: impl Fn(&L) -> u64,
    mut invoke: impl FnMut(&L) -> Result<(i32, Plan, Duration)>,
    message: &dyn Fn() -> Option<String>,
) -> Result<(Plan, Duration)> {
    let mut scratch = lease(0)?;
    let offered = offered_bytes(&scratch);
    let (status, plan, mut total_elapsed) = invoke(&scratch)?;
    if status == 0 {
        return Ok((plan, total_elapsed));
    }
    if status == NEED_SCRATCH && plan.runs == 0 {
        let wanted = u64::try_from(plan.scratch_bytes).unwrap_or(0);
        if wanted > offered {
            match lease(wanted) {
                Ok(grown) if offered_bytes(&grown) >= wanted => {
                    scratch = grown;
                    let (retry_status, retry_plan, retry_elapsed) = invoke(&scratch)?;
                    total_elapsed += retry_elapsed;
                    if retry_status == 0 {
                        return Ok((retry_plan, total_elapsed));
                    }
                    let detail = message().or_else(|| {
                        (retry_status == NEED_SCRATCH).then(|| {
                            format!(
                                "plan entry still requested more scratch ({} bytes) after \
                                 exact reallocation to {} bytes",
                                retry_plan.scratch_bytes,
                                offered_bytes(&scratch)
                            )
                        })
                    });
                    return Err(Error::Native {
                        entry: format!("{name} ({PLAN_ENTRY})"),
                        status: retry_status,
                        message: detail,
                    });
                }
                Ok(_) | Err(Error::OutOfMemory { .. }) => {}
                Err(other) => return Err(other),
            }
        }
    }
    Err(Error::Native {
        entry: format!("{name} ({PLAN_ENTRY})"),
        status,
        message: message(),
    })
}

/// The bytes of device workspace a launch of the native call at `call` of `image` takes and the
/// bytes of device state it keeps, which its module's plan entry states; zero for a module that
/// exports none, whose launches take neither.
///
/// The entry is given no scratch memory, so it runs nothing: it does its host work for the
/// shape on `stream`'s device, or, under a capture, reads what an earlier plan of the shape
/// recorded. An entry that enqueued a run regardless broke its contract and is refused.
///
/// # Safety
///
/// As [`Planner::plan`].
pub(crate) unsafe fn workspace(
    image: &Image,
    call: *mut c_void,
    message: &dyn Fn() -> Option<String>,
    stream: &Stream,
) -> Result<Stated> {
    let Some(entry) = image.plan_entry() else {
        return Ok(Stated::default());
    };
    // SAFETY: forwarded from the caller; `entry` comes from `image`.
    let (status, plan, _) = unsafe { enter_entry(entry, call, stream, None) }?;
    if status != 0 {
        return Err(Error::Native {
            entry: format!("{} ({PLAN_ENTRY})", image.name()),
            status,
            message: message(),
        });
    }
    if plan.runs != 0 || plan.workspace_bytes < 0 || plan.state_bytes < 0 {
        return Err(Error::Native {
            entry: format!("{} ({PLAN_ENTRY})", image.name()),
            status: -1,
            message: Some(format!(
                "a plan entry given no scratch memory stated {} runs, {} workspace bytes and {} \
                 state bytes",
                plan.runs, plan.workspace_bytes, plan.state_bytes
            )),
        });
    }
    Ok(Stated {
        workspace: plan.workspace_bytes.unsigned_abs(),
        state: plan.state_bytes.unsigned_abs(),
    })
}

/// Calls a module's plan `entry` for `call` on `stream` via [`Stream::run_plan`], which holds the
/// stream's CUDA context, enforces driver-gate capture/plan ordering, and synchronizes `stream`
/// when `scratch.is_some()` and the entry succeeded with `plan.runs > 0` (so no later kernel
/// library loads behind an in-flight calibration run and `scratch` stays live until completion).
///
/// # Safety
///
/// As [`Planner::plan`].
unsafe fn enter_entry(
    entry: Entry,
    call: *mut c_void,
    stream: &Stream,
    scratch: Option<&Lease>,
) -> Result<(i32, Plan, Duration)> {
    let mut plan = Plan {
        scratch: scratch.map_or(0, Lease::address),
        // No device region reaches past `i64::MAX` bytes.
        scratch_bytes: scratch.map_or(0, |scratch| {
            i64::try_from(scratch.bytes()).unwrap_or(i64::MAX)
        }),
        runs: 0,
        workspace_bytes: 0,
        state_bytes: 0,
    };
    let has_scratch = scratch.is_some();
    let ((status, plan), elapsed) = stream
        .run_plan(
            has_scratch,
            || {
                // SAFETY: forwarded from the caller; `plan` outlives the call.
                let status =
                    unsafe { entry(call.cast_const(), &mut plan, stream.raw() as *mut c_void) };
                (status, plan)
            },
            |&(status, ref plan)| has_scratch && status == 0 && plan.runs > 0,
        )
        .map_err(Error::Platform)?;
    Ok((status, plan, elapsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_plan(scratch_bytes: i64, runs: i32) -> Plan {
        Plan {
            scratch: 0,
            scratch_bytes,
            runs,
            workspace_bytes: 0,
            state_bytes: 0,
        }
    }

    #[test]
    fn scratch_retry_succeeds_after_exact_growth_and_rejects_second_request() {
        // A single exact reallocation satisfies the contract and succeeds on the retry.
        let mut calls = 0usize;
        let (plan, elapsed) = run_with_bounded_scratch(
            "test_mod",
            |needed| Ok(needed.max(64)),
            |&bytes| bytes,
            |&bytes| {
                calls += 1;
                if bytes < 1024 {
                    Ok((NEED_SCRATCH, empty_plan(1024, 0), Duration::from_millis(1)))
                } else {
                    Ok((0, empty_plan(bytes as i64, 1), Duration::from_millis(5)))
                }
            },
            &|| None,
        )
        .expect("single exact growth must succeed");
        assert_eq!(calls, 2);
        assert_eq!(plan.runs, 1);
        assert_eq!(elapsed, Duration::from_millis(6));

        // A native module that demands even more scratch after receiving its stated exact size
        // violates the single-reallocation contract and fails immediately.
        let mut runaway_calls = 0usize;
        let err = run_with_bounded_scratch(
            "runaway_mod",
            |needed| Ok(needed.max(64)),
            |&bytes| bytes,
            |&bytes| {
                runaway_calls += 1;
                Ok((
                    NEED_SCRATCH,
                    empty_plan((bytes * 2) as i64, 0),
                    Duration::from_millis(1),
                ))
            },
            &|| None,
        )
        .err()
        .expect("second NEED_SCRATCH after exact reallocation must fail");
        assert_eq!(runaway_calls, 2);
        match err {
            Error::Native {
                status,
                message: Some(msg),
                ..
            } => {
                assert_eq!(status, NEED_SCRATCH);
                assert!(
                    msg.contains("exact reallocation"),
                    "unexpected message: {msg}"
                );
            }
            other => panic!("expected Error::Native with reallocation detail, got {other:?}"),
        }
    }
}
