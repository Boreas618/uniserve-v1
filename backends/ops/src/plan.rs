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
//! **A collective.** A module issued as a collective (`crate::collective::issue`) meets the other
//! ranks on the device, which a planning walk never does: its plan entry runs nothing, and its
//! work is host work (attributes, device properties).

use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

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
/// reallocate to that exact size and retry the entry.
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

/// The device side of a planning context: the stream a plan entry's runs are ordered on, the
/// scratch memory they write, and what the walk did so far.
pub struct Planner {
    stream: Stream,
    scratch: Arc<dyn Scratch>,
    planned: Mutex<Planned>,
}

impl Planner {
    /// A planner whose runs are ordered on `stream` and write in `scratch`.
    pub(crate) fn new(stream: Stream, scratch: Arc<dyn Scratch>) -> Arc<Self> {
        Arc::new(Self {
            stream,
            scratch,
            planned: Mutex::new(Planned::default()),
        })
    }

    /// The stream the planner's runs are ordered on.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// What the walks under this planner did so far.
    pub fn planned(&self) -> Planned {
        *self.planned.lock().unwrap_or_else(PoisonError::into_inner)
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
        if image.plan_entry().is_none() {
            return Ok(());
        }
        let began = Instant::now();
        let mut scratch = self.scratch.lease(0)?;
        let plan = loop {
            let offered = scratch.bytes();
            // SAFETY: forwarded from the caller.
            let Some((status, plan)) =
                (unsafe { enter(image, call, &self.stream, Some(&scratch)) })?
            else {
                return Ok(());
            };
            if status == 0 {
                break plan;
            }
            if status == NEED_SCRATCH && plan.runs == 0 {
                let wanted = u64::try_from(plan.scratch_bytes).unwrap_or(0);
                if wanted > offered {
                    match self.scratch.lease(wanted) {
                        Ok(grown) if grown.bytes() >= wanted => {
                            scratch = grown;
                            continue;
                        }
                        Ok(_) | Err(Error::OutOfMemory { .. }) => {}
                        Err(other) => return Err(other),
                    }
                }
            }
            return Err(Error::Native {
                entry: format!("{} ({PLAN_ENTRY})", image.name()),
                status,
                message: message(),
            });
        };

        // A run may load a kernel library, which no later run loads behind: the walk waits for
        // the stream here, and the wait is the run's time on the device.
        let runs = u64::try_from(plan.runs).unwrap_or(0);
        if runs > 0 {
            self.stream.synchronize()?;
        }
        let mut planned = self.planned.lock().unwrap_or_else(PoisonError::into_inner);
        planned.calls += 1;
        if runs > 0 {
            planned.runs += runs;
            planned.run_time += began.elapsed();
        }
        Ok(())
    }
}

/// The bytes of device workspace a launch of the native call at `call` of `image` takes, which
/// its module's plan entry states; zero for a module that exports none, whose launches take no
/// workspace the caller allocates.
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
) -> Result<u64> {
    // SAFETY: forwarded from the caller.
    let Some((status, plan)) = (unsafe { enter(image, call, stream, None) })? else {
        return Ok(0);
    };
    if status != 0 {
        return Err(Error::Native {
            entry: format!("{} ({PLAN_ENTRY})", image.name()),
            status,
            message: message(),
        });
    }
    if plan.runs != 0 || plan.workspace_bytes < 0 {
        return Err(Error::Native {
            entry: format!("{} ({PLAN_ENTRY})", image.name()),
            status: -1,
            message: Some(format!(
                "a plan entry given no scratch memory stated {} runs and {} workspace bytes",
                plan.runs, plan.workspace_bytes
            )),
        });
    }
    Ok(plan.workspace_bytes.unsigned_abs())
}

/// Calls the plan entry of `image` for the call at `call` on `stream`, with `scratch` as the
/// memory its runs write (none: it may run nothing), and returns its raw status and what the
/// entry wrote; `None` for a module that exports no plan entry.
///
/// # Safety
///
/// As [`Planner::plan`].
unsafe fn enter(
    image: &Image,
    call: *mut c_void,
    stream: &Stream,
    scratch: Option<&Lease>,
) -> Result<Option<(i32, Plan)>> {
    let Some(entry) = image.plan_entry() else {
        return Ok(None);
    };
    let mut plan = Plan {
        scratch: scratch.map_or(0, Lease::address),
        // No device region reaches past `i64::MAX` bytes.
        scratch_bytes: scratch.map_or(0, |scratch| {
            i64::try_from(scratch.bytes()).unwrap_or(i64::MAX)
        }),
        runs: 0,
        workspace_bytes: 0,
    };
    // The stream's context is current for the call, as it is for a launch: the libraries an
    // entry calls read the device from the calling thread. Gate native plan calls (which may load
    // vendor cubins or raise function attributes under NVIDIA's process-wide driver lock) against
    // both concurrent stream captures (when not already inside a read-only workspace query under
    // capture) and collective graph submissions.
    let _plan_gate = (scratch.is_some() || !platform::driver_gate::in_capture())
        .then(|| platform::driver_gate::enter_plan("ops_plan"));
    let _gate = platform::driver_gate::enter_driver_op("ops_plan");
    let status = stream
        .with_context(|| {
            // SAFETY: forwarded from the caller; `plan` outlives the call.
            unsafe { entry(call.cast_const(), &mut plan, stream.raw() as *mut c_void) }
        })
        .map_err(Error::Platform)?;
    Ok(Some((status, plan)))
}
