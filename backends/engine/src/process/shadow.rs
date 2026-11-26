//! The engine's resident shadow sandbox: a process of its own in which a generation update is
//! verified before anything of it reaches the serving engine.
//!
//! An engine whose ranks all lie on its host starts the sandbox once it serves
//! ([`ShadowSandbox::spawn`]): the same executable, as `evoserve engine --shadow-worker`, which
//! loads every rank of the engine through the engine's own start ([`super::ranks::load_ranks`]
//! onto `Backing::Shadow`, then [`super::ranks::open_shadow_ranks`]), so its communicators, its
//! multicast memory, its expert union and its content context are the engine's, whatever the
//! deployment's parallel shape. What it holds of its own is small: the serving epoch's weights
//! mapped read-only from the Storage Server, a cache of the few pages its probe steps take, one
//! region per rank, and no CUDA graph.
//!
//! The sandbox computes a fixed probe suite ([`ProbePlan`]) of the serving generation once, at
//! its start, and keeps its outputs as the baseline. To verify a candidate generation
//! ([`ShadowSandbox::verify`]) it compiles and loads the modules the candidate's probe steps
//! launch (through the compile cache, which the engine's preparation then finds them in), runs
//! the suite with them on every rank at once, and returns the largest relative difference of the
//! candidate's logits from the baseline's over every step and every rank that computes logits.
//! The engine's `trial` controller judges that difference; when it refuses the candidate, the
//! sandbox names the operator that diverged ([`ShadowSandbox::diagnose`]): it runs the worst step
//! again with every call of a function the candidate changes computed by both sides
//! (`ops::comparison`).
//!
//! The engine watches the sandbox in two phases: compiling and loading the candidate within
//! [`COMPILE_TIMEOUT`], then its probe forwards within the update's `compare_timeout`. A
//! sandbox that misses either, crashes, or reports a fault of its device is killed with its
//! process group and replaced in the background; the update fails, and the serving engine is
//! untouched either way. A commit makes the candidate the sandbox's baseline, and a discard
//! drops it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use evoserve::sampling::parameters::PARAMETER_COLUMNS;
use half::{bf16, f16};
use platform::{Allocator, Budget, Device, DeviceId, DevicePtr, DeviceRange, PoolKind, Stream};
use proto::config::{EngineArgs, GraphOptions};
use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};
use tensor::{DType, Tensor};

use crate::batch::philox::DrawAddress;
use crate::batch::{Columns, Row, Rows, StepMode};
use crate::memory::allocation::Storage;
use crate::memory::client::StorageLaunch;
use crate::memory::pool::KvCacheMemory;
use crate::memory::tables::BlockTables;
use crate::memory::weights::WeightStore;
use crate::package::PackageModel;
use crate::process::binding::Target;
use crate::process::generation::same_modules;
use crate::process::ranks::{
    Backing, Keys, Loaded, Meeting, ModelRunner, Resolve, load_model_weights, load_ranks,
    open_shadow_ranks,
};
use crate::runner::Forward;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step::StepRunner;

/// The launch generation the sandbox's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sandbox's connections never stand
/// for a rank of the serving epoch.
pub(crate) const SHADOW_ENGINE_ID: u64 = u64::MAX - 1;

/// The tokens of the probe suite's first prompt chunk: two pages of 64 tokens, at which the
/// products of a prompt take their tiled kernels.
const PREFILL_FIRST: u32 = 128;

/// The tokens of the prompt chunk that continues the first, and of the second slot's prompt: one
/// page, past the first chunk's cached context.
const PREFILL_NEXT: u32 = 64;

/// The decode steps of one row that follow the prompt: they cross a page boundary and route
/// sixteen hidden states.
const DECODE_STEPS: u32 = 16;

/// The decode steps of two rows of different lengths, when the deployment decodes rows together.
const BATCHED_DECODE_STEPS: u32 = 4;

/// The most likely tokens of each probe row a `Model::forward` probe compares.
const AGREEMENT_TOP: usize = 5;

/// How long the sandbox may take to start, and to compile and load a candidate's modules.
const COMPILE_TIMEOUT: Duration = Duration::from_secs(300);

/// The least time a candidate's probe forwards are given, whatever `compare_timeout` states.
const MIN_FORWARD_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a commit, a discard or a diagnosis may take.
const REPLY_TIMEOUT: Duration = Duration::from_secs(60);

/// The bytes of the sandbox's standard error the engine keeps, which a failure quotes.
const STDERR_TAIL: usize = 64 * 1024;

/// The largest frame of the sandbox's protocol.
const MAX_FRAME: usize = 16 * 1024 * 1024;

/// What a rank's region holds beside a candidate's peak, so a candidate whose forwards allocate a
/// little more computes in a region of the same size.
const REGION_HEADROOM: usize = 32 * 1024 * 1024;

/// What the engine hands the sandbox at its start, in a sealed file: the engine's launch, the
/// Storage Server it maps the serving weights from, and the graph options the serving
/// generation was made with.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ShadowSpec {
    launch: EngineArgs,
    storage: StorageLaunch,
    serving: GraphOptions,
}

/// A request of the engine to its sandbox.
#[derive(Debug, Serialize, Deserialize)]
enum ShadowRequest {
    /// Verify the candidate generation `generation` of graph options `stated` against the
    /// serving generation of `serving`. The options are boxed so every request stays small;
    /// a box encodes as what it holds.
    Verify {
        generation: u64,
        stated: Box<GraphOptions>,
        serving: Box<GraphOptions>,
    },
    /// Name the operator of the verified candidate `generation` that diverged.
    Diagnose { generation: u64 },
    /// The candidate `generation` committed with graph options `options`: it is the baseline.
    Commit {
        generation: u64,
        options: Box<GraphOptions>,
    },
    /// Drop the candidate `generation`.
    Discard { generation: u64 },
    /// End the sandbox.
    Shutdown,
}

/// A frame the sandbox sends the engine.
#[derive(Debug, Serialize, Deserialize)]
enum ShadowFrame {
    /// The sandbox started and holds its baseline.
    Ready { init_ms: u64, ranks: usize },
    /// The candidate's modules are loaded and its probe forwards begin: the engine's watch moves
    /// from the compile bound to the forward bound.
    Executing,
    /// The candidate's outcome.
    Verified(VerifyOutcome),
    /// What a diagnosis found, if anything.
    Diagnosed(Option<String>),
    /// A commit or a discard ended.
    Ack,
    /// A request failed: `poisoned` when the sandbox's device context may be faulted, after
    /// which the sandbox ends and the engine starts another.
    Failed { reason: String, poisoned: bool },
}

/// What verifying a candidate found ([`ShadowSandbox::verify`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifyOutcome {
    /// The largest relative difference of the candidate's logits from the baseline's over every
    /// probe step and every rank that computes logits: `NaN` when any candidate logit or
    /// difference was not finite.
    pub(crate) max_relative_diff: f64,
    /// The candidate's chosen token at each probe row, on the first rank that computes logits.
    pub(crate) chosen: Vec<u32>,
    /// The candidate's most likely tokens at each probe row.
    pub(crate) candidates: Vec<Vec<u32>>,
    /// The baseline's chosen token at each probe row.
    pub(crate) baseline_chosen: Vec<u32>,
    /// The baseline's most likely tokens at each probe row.
    pub(crate) baseline_candidates: Vec<Vec<u32>>,
    /// The wall time of the candidate's probe forwards, in milliseconds.
    pub(crate) forward_ms: u64,
}

/// The sandbox's process as the engine holds it.
struct ChildState {
    child: Child,
    pid: i32,
    ipc: UnixStream,
    /// The write end of the sandbox's lifeline: the sandbox ends once the engine does, which
    /// closes it whatever way the engine ends.
    _lifeline: OwnedFd,
    stderr: Arc<Mutex<VecDeque<u8>>>,
    /// The NCCL shared memory files (`/dev/shm/nccl-*`) the sandbox maps or holds open: NCCL
    /// unlinks them only at a communicator's destroy, which a killed sandbox never reaches, so
    /// the engine unlinks them once it reaped the sandbox.
    nccl_files: BTreeSet<PathBuf>,
}

impl ChildState {
    /// Records the NCCL shared memory files the sandbox maps or holds open now.
    fn note_nccl_files(&mut self) {
        if self.pid > 0 {
            let root = PathBuf::from(format!("/proc/{}", self.pid));
            self.nccl_files.extend(nccl_files_of(&root));
        }
    }

    /// Kills the sandbox's process group, reaps the sandbox and unlinks its NCCL files.
    fn kill_and_reap(&mut self) {
        self.note_nccl_files();
        if self.pid > 0 {
            // SAFETY: the sandbox made itself a process group's leader before it ran anything
            // (`spawn_child`), so the group is the sandbox and the compilers it started.
            unsafe { libc::kill(-self.pid, libc::SIGKILL) };
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        unlink_all(&mut self.nccl_files);
    }

    /// The end of the sandbox's standard error, for a failure's report; empty when it wrote none.
    fn stderr_tail(&self) -> String {
        let held = service::lock(&self.stderr);
        let bytes: Vec<u8> = held.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let text = text.trim();
        if text.is_empty() {
            return String::new();
        }
        let tail: String = text
            .chars()
            .rev()
            .take(1500)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("\n--- shadow sandbox stderr ---\n{tail}")
    }
}

/// Where the engine's sandbox stands.
enum Slot {
    /// No sandbox runs: none was started, or the last one failed.
    Empty,
    /// A sandbox is starting, as process `pid` once it was spawned (zero before).
    Spawning { pid: i32 },
    /// A sandbox serves.
    Ready(ChildState),
    /// The engine ends: no sandbox starts again.
    Closed,
}

/// The engine's handle on its sandbox (module documentation).
pub(crate) struct ShadowSandbox {
    spec: Mutex<ShadowSpec>,
    slot: Mutex<Slot>,
    changed: Condvar,
}

impl ShadowSandbox {
    /// Whether an engine of `launch` runs a sandbox: one that computes on devices from a
    /// checkpoint's weights, every rank of whose worker groups lies on this host. An engine of
    /// ranks on several hosts verifies no generation in a sandbox.
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        if launch.devices.is_empty() || launch.engine_config.load.format == "dummy" {
            return false;
        }
        let groups = &launch.engine_config.parallel.worker_groups;
        !groups.is_empty()
            && groups
                .iter()
                .all(|group| group.ranks.iter().all(|rank| rank.host == launch.host))
    }

    /// Starts the sandbox of an engine of `launch` on a thread of its own, over the Storage
    /// Server `storage`, computing the serving generation of graph options `serving`: the
    /// engine serves meanwhile.
    pub(crate) fn spawn(
        launch: EngineArgs,
        storage: StorageLaunch,
        serving: GraphOptions,
    ) -> Arc<Self> {
        let sandbox = Arc::new(Self {
            spec: Mutex::new(ShadowSpec {
                launch,
                storage,
                serving,
            }),
            slot: Mutex::new(Slot::Empty),
            changed: Condvar::new(),
        });
        Self::start(Arc::clone(&sandbox));
        sandbox
    }

    /// Starts a sandbox on a thread of its own, when none runs or starts: at the engine's start,
    /// and after a sandbox failed.
    fn start(sandbox: Arc<Self>) {
        let started = std::thread::Builder::new()
            .name("shadow-start".to_owned())
            .spawn(move || {
                {
                    let mut slot = service::lock(&sandbox.slot);
                    if !matches!(*slot, Slot::Empty) {
                        return;
                    }
                    *slot = Slot::Spawning { pid: 0 };
                }

                let spec = service::lock(&sandbox.spec).clone();
                let mut child = match spawn_child(&spec) {
                    Ok(child) => child,
                    Err(error) => {
                        tracing::warn!(error = %format!("{error:#}"), "the shadow sandbox did not start");
                        sandbox.settle(|slot| matches!(slot, Slot::Spawning { .. }), Slot::Empty);
                        return;
                    }
                };
                {
                    let mut slot = service::lock(&sandbox.slot);
                    if matches!(*slot, Slot::Closed) {
                        drop(slot);
                        child.kill_and_reap();
                        sandbox.changed.notify_all();
                        return;
                    }
                    *slot = Slot::Spawning { pid: child.pid };
                }

                let ready = wait_ready(&mut child);
                let mut slot = service::lock(&sandbox.slot);
                if matches!(*slot, Slot::Closed) {
                    drop(slot);
                    child.kill_and_reap();
                    sandbox.changed.notify_all();
                    return;
                }
                match ready {
                    Ok((init_ms, ranks)) => {
                        tracing::info!(pid = child.pid, init_ms, ranks, "the shadow sandbox is ready");
                        *slot = Slot::Ready(child);
                    }
                    Err(error) => {
                        tracing::warn!(
                            pid = child.pid,
                            error = %format!("{error:#}"),
                            "the shadow sandbox did not become ready"
                        );
                        child.kill_and_reap();
                        *slot = Slot::Empty;
                    }
                }
                sandbox.changed.notify_all();
            });
        if let Err(error) = started {
            tracing::warn!(%error, "the shadow sandbox's start thread did not start");
        }
    }

    /// Sets the slot to `to` when `when` holds of it, and wakes whoever waits on it.
    fn settle(&self, when: impl FnOnce(&Slot) -> bool, to: Slot) {
        let mut slot = service::lock(&self.slot);
        if when(&slot) {
            *slot = to;
        }
        self.changed.notify_all();
    }

    /// Verifies candidate generation `generation` of graph options `stated` against the serving
    /// generation of `serving` (module documentation): waits for a sandbox that is starting, or
    /// starts one when none runs, then compiles and loads the candidate's modules within
    /// [`COMPILE_TIMEOUT`] and runs its probe suite within `forward_timeout` (at least
    /// [`MIN_FORWARD_TIMEOUT`]).
    ///
    /// # Errors
    ///
    /// A sandbox that does not start; a candidate it refuses (a module that does not compile, a
    /// model that does not load), which leaves it serving; or a sandbox that misses a bound,
    /// crashes or faults on its device, which is killed and replaced in the background.
    pub(crate) fn verify(
        self: &Arc<Self>,
        generation: u64,
        (stated, serving): (GraphOptions, GraphOptions),
        forward_timeout: Duration,
    ) -> Result<VerifyOutcome> {
        let forward_timeout = forward_timeout.max(MIN_FORWARD_TIMEOUT);
        let mut slot = self.ready()?;

        let verified = (|| -> Result<VerifyOutcome> {
            let Slot::Ready(child) = &mut *slot else {
                bail!("the shadow sandbox is not running");
            };
            let request = ShadowRequest::Verify {
                generation,
                stated: Box::new(stated),
                serving: Box::new(serving),
            };
            write_frame(&mut child.ipc, &request).with_context(|| {
                format!(
                    "asking the shadow sandbox to verify generation {generation}{}",
                    child.stderr_tail()
                )
            })?;

            // The compile bound holds until the candidate's forwards begin, the forward bound
            // after.
            let first = read_frame_within(&mut child.ipc, COMPILE_TIMEOUT).map_err(|error| {
                anyhow!(
                    "the shadow sandbox did not compile and load generation {generation} within \
                     {}s: {error:#}{}",
                    COMPILE_TIMEOUT.as_secs(),
                    child.stderr_tail()
                )
            })?;
            let last = match first {
                ShadowFrame::Executing => read_frame_within(&mut child.ipc, forward_timeout)
                    .map_err(|error| {
                        anyhow!(
                            "the shadow sandbox's probe forwards of generation {generation} did \
                             not end within {}s: {error:#}{}",
                            forward_timeout.as_secs(),
                            child.stderr_tail()
                        )
                    })?,
                other => other,
            };
            match last {
                ShadowFrame::Verified(outcome) => Ok(outcome),
                ShadowFrame::Failed {
                    reason,
                    poisoned: true,
                } => Err(anyhow!(
                    "the shadow sandbox faulted on generation {generation}: {reason}{}",
                    child.stderr_tail()
                )),
                ShadowFrame::Failed {
                    reason,
                    poisoned: false,
                } => Err(Refused(reason).into()),
                other => bail!("the shadow sandbox answered a verification with {other:?}"),
            }
        })();

        // A candidate the sandbox refused leaves it serving; any other failure leaves it in an
        // unknown state, and another replaces it.
        if let Err(error) = &verified
            && error.downcast_ref::<Refused>().is_none()
        {
            self.replace(slot, generation, error);
        }
        verified
    }

    /// Names the operator of the verified candidate `generation` that diverged most: what the
    /// engine adds to a refusal of the candidate. `None` when the sandbox names none, or does not
    /// answer within [`REPLY_TIMEOUT`].
    pub(crate) fn diagnose(self: &Arc<Self>, generation: u64) -> Option<String> {
        let mut slot = service::lock(&self.slot);
        let Slot::Ready(child) = &mut *slot else {
            return None;
        };
        let answered = write_frame(&mut child.ipc, &ShadowRequest::Diagnose { generation })
            .and_then(|()| read_frame_within(&mut child.ipc, REPLY_TIMEOUT));
        match answered {
            Ok(ShadowFrame::Diagnosed(found)) => found,
            Ok(ShadowFrame::Failed {
                reason,
                poisoned: false,
            }) => Some(format!("the diagnosis failed: {reason}")),
            Ok(other) => {
                let error = anyhow!("the shadow sandbox answered a diagnosis with {other:?}");
                self.replace(slot, generation, &error);
                None
            }
            Err(error) => {
                self.replace(slot, generation, &error);
                None
            }
        }
    }

    /// Makes the candidate `generation` of graph options `options`, which committed, the
    /// sandbox's baseline, and the options the next sandbox starts from.
    pub(crate) fn commit(self: &Arc<Self>, generation: u64, options: GraphOptions) {
        service::lock(&self.spec).serving = options.clone();
        let request = ShadowRequest::Commit {
            generation,
            options: Box::new(options),
        };
        self.acknowledged(&request, generation);
    }

    /// Drops the candidate `generation`: its preparation failed, or it was rolled back.
    pub(crate) fn discard(self: &Arc<Self>, generation: u64) {
        self.acknowledged(&ShadowRequest::Discard { generation }, generation);
    }

    /// Sends `request` and waits for its acknowledgement; a sandbox that does not acknowledge
    /// is replaced, since it no longer holds the baseline the engine serves.
    fn acknowledged(self: &Arc<Self>, request: &ShadowRequest, generation: u64) {
        let mut slot = service::lock(&self.slot);
        let Slot::Ready(child) = &mut *slot else {
            return;
        };
        let answered = write_frame(&mut child.ipc, request)
            .and_then(|()| read_frame_within(&mut child.ipc, REPLY_TIMEOUT));
        match answered {
            Ok(ShadowFrame::Ack) => {}
            Ok(other) => {
                let error = anyhow!("the shadow sandbox answered {request:?} with {other:?}");
                self.replace(slot, generation, &error);
            }
            Err(error) => self.replace(slot, generation, &error),
        }
    }

    /// The slot once a sandbox serves: a starting one is waited for, and one is started when
    /// none runs.
    ///
    /// # Errors
    ///
    /// A closed sandbox, or one that does not start.
    fn ready(&self) -> Result<std::sync::MutexGuard<'_, Slot>> {
        let mut slot = service::lock(&self.slot);
        while matches!(*slot, Slot::Spawning { .. }) {
            slot = self
                .changed
                .wait(slot)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        match &*slot {
            Slot::Closed => bail!("the shadow sandbox is closed"),
            Slot::Ready(_) => Ok(slot),
            Slot::Empty | Slot::Spawning { .. } => {
                let spec = service::lock(&self.spec).clone();
                let mut child = spawn_child(&spec).context("starting the shadow sandbox")?;
                match wait_ready(&mut child) {
                    Ok((init_ms, ranks)) => {
                        tracing::info!(
                            pid = child.pid,
                            init_ms,
                            ranks,
                            "the shadow sandbox is ready"
                        );
                        *slot = Slot::Ready(child);
                        Ok(slot)
                    }
                    Err(error) => {
                        child.kill_and_reap();
                        Err(error)
                    }
                }
            }
        }
    }

    /// Kills the sandbox `slot` holds after `error` and starts another in the background.
    fn replace(
        self: &Arc<Self>,
        mut slot: std::sync::MutexGuard<'_, Slot>,
        generation: u64,
        error: &anyhow::Error,
    ) {
        if let Slot::Ready(mut dead) = std::mem::replace(&mut *slot, Slot::Empty) {
            dead.kill_and_reap();
        }
        drop(slot);
        tracing::warn!(
            generation,
            error = %format!("{error:#}"),
            "the shadow sandbox is replaced"
        );
        Self::start(Arc::clone(self));
    }
}

impl Drop for ShadowSandbox {
    fn drop(&mut self) {
        let held = std::mem::replace(&mut *service::lock(&self.slot), Slot::Closed);
        self.changed.notify_all();
        match held {
            Slot::Ready(mut child) => {
                let _ = write_frame(&mut child.ipc, &ShadowRequest::Shutdown);
                let _ = child.ipc.shutdown(std::net::Shutdown::Both);
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if matches!(child.child.try_wait(), Ok(Some(_))) {
                        unlink_all(&mut child.nccl_files);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                child.kill_and_reap();
            }
            // The start's thread sees the slot closed and reaps what it spawned.
            Slot::Spawning { pid } if pid > 0 => {
                // SAFETY: `pid` leads the sandbox's process group (`spawn_child`).
                unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            Slot::Empty | Slot::Spawning { .. } | Slot::Closed => {}
        }
    }
}

/// A candidate the sandbox refused before computing it: it still serves.
#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the shadow sandbox refused the candidate: {}",
            self.0
        )
    }
}

impl std::error::Error for Refused {}

/// Waits for a started sandbox's `Ready`, within [`COMPILE_TIMEOUT`]: the sandbox's ranks
/// loaded and its baseline computed. Returns its start time and its ranks.
fn wait_ready(child: &mut ChildState) -> Result<(u64, usize)> {
    match read_frame_within(&mut child.ipc, COMPILE_TIMEOUT) {
        Ok(ShadowFrame::Ready { init_ms, ranks }) => {
            child.note_nccl_files();
            Ok((init_ms, ranks))
        }
        Ok(ShadowFrame::Failed { reason, .. }) => bail!(
            "the shadow sandbox did not start: {reason}{}",
            child.stderr_tail()
        ),
        Ok(other) => bail!("the shadow sandbox started with {other:?}"),
        Err(error) => bail!(
            "the shadow sandbox did not become ready: {error:#}{}",
            child.stderr_tail()
        ),
    }
}

/// Starts the sandbox of `spec` as `evoserve engine --shadow-worker SPEC --shadow-ipc IPC
/// --lifeline LIFELINE`, from this process's own image, as the leader of a process group of its
/// own, so killing the group ends the compilers it started too. Its lifeline is a pipe whose
/// write end this process keeps: the sandbox ends once this process does, however it ends.
fn spawn_child(spec: &ShadowSpec) -> Result<ChildState> {
    // `/proc/self/exe` is this process's image even when its file was replaced on disk.
    let exe = PathBuf::from("/proc/self/exe");
    let encoded = service::msgpack::encode(spec).context("encoding the sandbox's specification")?;
    let spec_file = sealed_file(&encoded).context("writing the sandbox's specification")?;
    let (ipc, theirs) = UnixStream::pair().context("making the sandbox's socket pair")?;

    let mut ends = [-1_i32; 2];
    // SAFETY: `ends` holds the two descriptors `pipe2` writes.
    if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error()).context("making the sandbox's lifeline");
    }
    // SAFETY: both descriptors were just made by `pipe2` and nothing else owns them.
    let (lifeline_read, lifeline_write) =
        unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };

    let inherited = [
        spec_file.as_raw_fd(),
        theirs.as_raw_fd(),
        lifeline_read.as_raw_fd(),
    ];
    let mut command = Command::new(exe);
    command
        .arg("engine")
        .arg("--shadow-worker")
        .arg(inherited[0].to_string())
        .arg("--shadow-ipc")
        .arg(inherited[1].to_string())
        .arg("--lifeline")
        .arg(inherited[2].to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // SAFETY: the closure calls only async-signal-safe functions (`setpgid`, `fcntl`).
    unsafe {
        command.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            for descriptor in inherited {
                let flags = libc::fcntl(descriptor, libc::F_GETFD);
                if flags < 0
                    || libc::fcntl(descriptor, libc::F_SETFD, flags & !libc::FD_CLOEXEC) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = command.spawn().context("spawning the shadow sandbox")?;
    let pid = i32::try_from(child.id()).unwrap_or(0);
    drop((spec_file, theirs, lifeline_read));

    // The sandbox's standard error is kept, its tail quoted by a failure.
    let stderr = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL)));
    if let Some(mut pipe) = child.stderr.take() {
        let kept = Arc::clone(&stderr);
        let reader = std::thread::Builder::new()
            .name("shadow-stderr".to_owned())
            .spawn(move || {
                let mut buffer = [0_u8; 4096];
                while let Ok(read) = pipe.read(&mut buffer) {
                    if read == 0 {
                        break;
                    }
                    // Forward what the sandbox logs to this process's own standard error too.
                    let _ = std::io::stderr().write_all(&buffer[..read]);
                    let mut held = service::lock(&kept);
                    for &byte in &buffer[..read] {
                        if held.len() >= STDERR_TAIL {
                            held.pop_front();
                        }
                        held.push_back(byte);
                    }
                }
            });
        if let Err(error) = reader {
            tracing::warn!(%error, "the shadow sandbox's stderr reader did not start");
        }
    }

    tracing::info!(pid, "started the shadow sandbox");
    Ok(ChildState {
        child,
        pid,
        ipc,
        _lifeline: lifeline_write,
        stderr,
        nccl_files: BTreeSet::new(),
    })
}

/// Whether `path` is an NCCL shared memory file.
fn is_nccl_file(path: &Path) -> bool {
    path.parent() == Some(Path::new("/dev/shm"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("nccl-"))
}

/// The NCCL shared memory files the process of `/proc` entry `root` maps or holds open, those
/// already unlinked left out.
fn nccl_files_of(root: &Path) -> BTreeSet<PathBuf> {
    let mut files = BTreeSet::new();
    if let Ok(maps) = std::fs::read_to_string(root.join("maps")) {
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let Some(path) = fields.nth(5) else {
                continue;
            };
            if fields.next() == Some("(deleted)") {
                continue;
            }
            let path = Path::new(path);
            if is_nccl_file(path) {
                files.insert(path.to_path_buf());
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(root.join("fd")) {
        for entry in entries.flatten() {
            if let Ok(target) = std::fs::read_link(entry.path())
                && is_nccl_file(&target)
            {
                files.insert(target);
            }
        }
    }
    files
}

/// Unlinks `files`, and forgets them.
fn unlink_all(files: &mut BTreeSet<PathBuf>) {
    for file in std::mem::take(files) {
        let _ = std::fs::remove_file(file);
    }
}

/// Unlinks the NCCL shared memory files this process maps or holds open, before it ends without
/// destroying its communicators: the mappings stay valid until the process is gone, and the
/// files' memory is freed then.
pub(crate) fn unlink_own_nccl_files() {
    let mut files = nccl_files_of(Path::new("/proc/self"));
    unlink_all(&mut files);
}

/// An anonymous file holding `bytes`, read from its start.
fn sealed_file(bytes: &[u8]) -> Result<OwnedFd> {
    let name = std::ffi::CString::new("evoserve-shadow-spec")?;
    // SAFETY: `name` is a valid C string; the call returns a new descriptor or -1.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error()).context("memfd_create");
    }
    // SAFETY: `raw` is the descriptor just made, which nothing else owns.
    let mut file = unsafe { std::fs::File::from_raw_fd(raw) };
    file.write_all(bytes)?;
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(0))?;
    Ok(OwnedFd::from(file))
}

/// Writes `value` as one frame: its length, four bytes little-endian, then its MessagePack.
fn write_frame<T: Serialize>(stream: &mut UnixStream, value: &T) -> Result<()> {
    let payload = service::msgpack::encode(value).context("encoding a sandbox frame")?;
    let length = u32::try_from(payload.len()).context("a sandbox frame past 4 GiB")?;
    stream.write_all(&length.to_le_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

/// Reads one frame ([`write_frame`]).
fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut UnixStream) -> Result<T> {
    let mut header = [0_u8; 4];
    stream.read_exact(&mut header)?;
    let length = u32::from_le_bytes(header) as usize;
    if length == 0 || length > MAX_FRAME {
        bail!("a sandbox frame of {length} bytes");
    }
    let mut payload = vec![0_u8; length];
    stream.read_exact(&mut payload)?;
    service::msgpack::decode(&payload).context("decoding a sandbox frame")
}

/// Reads one frame within `timeout`.
fn read_frame_within<T: for<'de> Deserialize<'de>>(
    stream: &mut UnixStream,
    timeout: Duration,
) -> Result<T> {
    stream.set_read_timeout(Some(timeout))?;
    let read = read_frame(stream);
    let _ = stream.set_read_timeout(None);
    read
}

// ---- The sandbox's process ----

/// A budget that reserves whatever is asked: the sandbox's own allocations of a diagnosis lie
/// outside every quota, in what the serving engine leaves of the device.
struct Unbounded;

impl Budget for Unbounded {
    fn reserve(&self, _: DeviceId, _: PoolKind, _: u64) -> platform::Result<()> {
        Ok(())
    }
}

/// One probe step's outputs on the host: each logits row's chosen token, and the logits rows,
/// `[rows, vocabulary]` row-major.
#[derive(Clone)]
struct StepOutputs {
    rows: usize,
    chosen: Vec<u32>,
    logits: Vec<f32>,
}

/// A rank's outputs of every step of the probe suite.
#[derive(Clone)]
struct SuiteOutputs {
    steps: Vec<StepOutputs>,
}

/// One step of the probe suite: what it is called in a report, its bucket by index among the
/// plan's, and its columns.
struct ProbeStep {
    label: String,
    bucket: usize,
    columns: Columns,
}

/// The probe suite every rank runs (module documentation): its slots, the pages each takes, its
/// buckets and its steps, fixed at the sandbox's start.
struct ProbePlan {
    slots: u32,
    pages: u32,
    buckets: Vec<Bucket>,
    steps: Vec<ProbeStep>,
}

/// One rank of the sandbox.
struct ShadowRank {
    model_runner: ModelRunner,
    device: DeviceId,
    stream: Stream,
    store: Arc<WeightStore>,
    cache: Arc<Mutex<KvCacheMemory>>,
    tables: BlockTables,
    /// The memory the runner's region lies in, kept as long as the runner addresses it.
    region: Arc<Storage>,
    region_bytes: usize,
    model: Arc<PackageModel>,
    runner: StepRunner,
    kernels: Arc<ops::Generation>,
    keys: Keys,
    /// Whether the difference kernels of the layouts the probe steps write are loaded.
    differences: bool,
    /// The baseline's outputs; `None` for a rank that computes no logits (a pipeline stage
    /// before the last, a dedicated expert rank).
    baseline: Option<SuiteOutputs>,
}

/// What a candidate makes of one rank: its generation, the kernels its probe steps launch, the
/// functions it changes, and for a candidate of another model the model, its runner and the
/// region that runner computes in when it outgrew the rank's.
struct Candidate {
    kernels: Arc<ops::Generation>,
    keys: Keys,
    changed: Vec<String>,
    replacement: Option<Replacement>,
}

/// A candidate's own model on a rank, its runner, and the region that runner computes in when
/// it outgrew the rank's (the region's storage and its size in bytes).
type Replacement = (Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>);

/// A verified candidate, kept until it commits or is discarded: its kernel sources, each rank's
/// candidate and outputs, and the step whose logits diverged most with its difference.
struct Staged {
    generation: u64,
    sources: Arc<ops::compute::Sources>,
    candidates: Vec<Candidate>,
    outputs: Vec<Option<SuiteOutputs>>,
    worst: Option<(usize, f64)>,
}

/// Why a request of the engine failed in the sandbox: `poisoned` when the sandbox's device
/// context may be faulted, and the sandbox ends.
struct Failure {
    reason: String,
    poisoned: bool,
}

impl Failure {
    fn clean(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
        }
    }

    fn poisoned(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: true,
        }
    }
}

/// The sandbox's process (`evoserve engine --shadow-worker SPEC --shadow-ipc IPC`): reads its
/// specification, starts ([`Session::start`]) and serves the engine's requests until the engine
/// shuts it down or is gone.
///
/// # Errors
///
/// A specification that cannot be read, a start that fails (reported to the engine first), or a
/// frame that cannot be written.
pub(crate) fn run_shadow_worker(spec: RawFd, ipc: RawFd) -> Result<()> {
    // SAFETY: the engine passed both descriptors for this process alone (`spawn_child`).
    let (mut spec_file, mut ipc) = unsafe {
        (
            std::fs::File::from_raw_fd(spec),
            UnixStream::from_raw_fd(ipc),
        )
    };
    let mut encoded = Vec::new();
    spec_file
        .read_to_end(&mut encoded)
        .context("reading the sandbox's specification")?;
    drop(spec_file);
    let spec: ShadowSpec =
        service::msgpack::decode(&encoded).context("decoding the sandbox's specification")?;

    let began = Instant::now();
    let mut session = match Session::start(&spec) {
        Ok(session) => session,
        Err(error) => {
            unlink_own_nccl_files();
            let _ = write_frame(
                &mut ipc,
                &ShadowFrame::Failed {
                    reason: format!("{error:#}"),
                    poisoned: true,
                },
            );
            return Err(error);
        }
    };
    write_frame(
        &mut ipc,
        &ShadowFrame::Ready {
            init_ms: began.elapsed().as_millis() as u64,
            ranks: session.ranks.len(),
        },
    )?;

    loop {
        let Ok(request) = read_frame::<ShadowRequest>(&mut ipc) else {
            // The engine closed its end: it ends, and the sandbox with it.
            unlink_own_nccl_files();
            return Ok(());
        };
        let failed = match request {
            ShadowRequest::Verify {
                generation,
                stated,
                serving,
            } => match session.verify(generation, (&*stated, &*serving), &mut ipc) {
                Ok(outcome) => {
                    write_frame(&mut ipc, &ShadowFrame::Verified(outcome))?;
                    None
                }
                Err(failure) => Some(failure),
            },
            ShadowRequest::Diagnose { generation } => match session.diagnose(generation) {
                Ok(found) => {
                    write_frame(&mut ipc, &ShadowFrame::Diagnosed(found))?;
                    None
                }
                Err(failure) => Some(failure),
            },
            ShadowRequest::Commit { generation, .. } => {
                session.commit(generation);
                write_frame(&mut ipc, &ShadowFrame::Ack)?;
                None
            }
            ShadowRequest::Discard { generation } => {
                session.discard(generation);
                write_frame(&mut ipc, &ShadowFrame::Ack)?;
                None
            }
            ShadowRequest::Shutdown => {
                unlink_own_nccl_files();
                let _ = std::io::stderr().flush();
                // SAFETY: ends the process at once: its device contexts and the read-only
                // mappings go with it, with no destructor waiting on a device.
                unsafe { libc::_exit(0) };
            }
        };
        if let Some(Failure { reason, poisoned }) = failed {
            let _ = write_frame(&mut ipc, &ShadowFrame::Failed { reason, poisoned });
            if poisoned {
                unlink_own_nccl_files();
                let _ = std::io::stderr().flush();
                // SAFETY: as above: a context that faulted serves nothing more.
                unsafe { libc::_exit(1) };
            }
        }
    }
}

/// The sandbox's state between the engine's requests.
struct Session {
    compiler: Arc<crate::modules::kernels::Compiler>,
    ranks: Vec<ShadowRank>,
    plan: ProbePlan,
    staged: Option<Staged>,
}

impl Session {
    /// Starts the sandbox of `spec`: loads and opens every rank of the engine's launch at the
    /// serving generation's graph options, over the probe suite's buckets and slots, and computes
    /// the baseline.
    ///
    /// # Errors
    ///
    /// What loading or opening a rank, or the baseline's probe suite, fails with.
    fn start(spec: &ShadowSpec) -> Result<Self> {
        let mut launch = spec.launch.clone();
        let config = &mut launch.engine_config;
        config.cuda_graph.clone_from(&spec.serving.cuda_graph);
        config.max_logprobs = spec.serving.max_logprobs;
        config.speculative.num_draft_tokens = spec.serving.num_draft_tokens;
        config.speculative.rejection_sample_method = spec.serving.rejection_sample_method;
        config.speculative.synthetic_acceptance_length = spec.serving.synthetic_acceptance_length;
        config.package.clone_from(&spec.serving.package);
        config.builtins.clone_from(&spec.serving.builtins);
        let launch = &launch;

        crate::modules::kernels::serve(launch)?;
        let compiler = crate::modules::kernels::start(launch, false)?
            .context("the shadow sandbox computes on devices, and compiles their modules")?;

        // The probe suite's buckets are the deployment's prefill and decode functions at the
        // suite's shapes, beside an expert union's join bucket.
        let model_runner = ModelRunner::of(launch, None)?;
        let function = |decode: bool| -> Cow<'static, str> {
            model_runner
                .buckets()
                .iter()
                .find(|bucket| bucket.is_decode() == decode && !bucket.is_expert_join())
                .map_or(
                    Cow::Borrowed(if decode { "decode" } else { "prefill" }),
                    |bucket| bucket.function.clone(),
                )
        };
        let (prefill, decode) = (function(false), function(true));
        let batched = model_runner
            .buckets()
            .iter()
            .any(|bucket| bucket.is_decode() && bucket.rows >= 2);
        let max_model_len = launch.engine_config.model.max_model_len;
        let (slots, mut buckets) =
            ProbePlan::buckets(max_model_len, (prefill.clone(), decode.clone()), batched);
        let probe_buckets = buckets.len();
        buckets.extend(
            model_runner
                .buckets()
                .iter()
                .filter(|bucket| bucket.is_expert_join())
                .cloned(),
        );
        let served = Buckets::new(buckets.clone());

        // A slot beside the suite's is the padding row the runner holds.
        let model_runners: Vec<ModelRunner> = model_runner
            .ranks()?
            .into_iter()
            .map(|rank| rank.with_slots(slots + 1).with_buckets(served.clone()))
            .collect();
        if model_runners.is_empty() {
            bail!("the shadow sandbox's launch places no rank on this host");
        }

        let resolve: &Resolve<'_> = &|device, keys| {
            let modules = crate::modules::kernels::module_keys(keys)?;
            let prepared = compiler.prepare_load(device, &modules)?;
            compiler.finish_load(prepared)
        };
        let mut loaded = load_ranks(
            model_runners,
            Backing::Shadow {
                storage: &spec.storage,
                kernels: resolve,
            },
            launch,
            Meeting::Local,
        )?;
        let memories = open_shadow_ranks(&mut loaded)?;

        let page = loaded[0].model_runner.page_tokens();
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let drafts = launch.engine_config.speculative.num_draft_tokens;
        let state_blocks = crate::batch::cache::state_blocks(drafts);
        let mut plan = ProbePlan::build(
            max_model_len,
            (page, vocabulary),
            (prefill, decode),
            batched,
        );
        plan.buckets.truncate(probe_buckets);

        let mut ranks = Vec::with_capacity(loaded.len());
        for (rank, memory) in loaded.into_iter().zip(memories) {
            let device = rank
                .model_runner
                .device()
                .context("a shadow rank serves no device")?;
            let store = rank.store.context("a shadow rank holds no weight store")?;
            let Loaded::Text(text) = rank.loaded;
            let runner = text.runner.context("a shadow rank was not opened")?;
            let layout = Arc::clone(service::lock(&text.cache).layout());
            let tables = probe_tables(&layout, (plan.slots, plan.pages), state_blocks)?;
            service::lock(&text.cache).apply(&tables.changes(), Some(&memory.stream))?;
            memory.stream.synchronize()?;

            ranks.push(ShadowRank {
                model_runner: rank.model_runner,
                device,
                stream: memory.stream,
                store,
                cache: text.cache,
                tables,
                region: memory.scratch,
                region_bytes: memory.scratch_bytes,
                model: text.model,
                runner,
                kernels: rank.kernels,
                keys: rank.keys,
                differences: false,
                baseline: None,
            });
        }

        let baselines = run_suites(&mut ranks, None, &plan)?;
        for (rank, baseline) in ranks.iter_mut().zip(baselines) {
            rank.baseline = baseline;
        }
        Ok(Self {
            compiler,
            ranks,
            plan,
            staged: None,
        })
    }

    /// Verifies the candidate `generation` of graph options `stated` against the serving
    /// `serving`: a candidate of the serving modules with other kernel sources replaces the
    /// modules compiled from a changed source; any other is profiled, loaded and opened over the
    /// serving weights. Every rank then runs the probe suite with it, and the outcome compares its
    /// logits with the baseline's. The candidate is staged until it commits or is discarded.
    /// `ipc` is told when the candidate's forwards begin.
    fn verify(
        &mut self,
        generation: u64,
        (stated, serving): (&GraphOptions, &GraphOptions),
        ipc: &mut UnixStream,
    ) -> std::result::Result<VerifyOutcome, Failure> {
        self.discard_staged();
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_ref(), None)
                .map_err(|error| Failure::clean(format!("reading the kernel sources: {error}")))?,
        );
        let sources_only = same_modules(stated, serving)
            .map_err(|error| Failure::clean(format!("comparing the modules: {error:#}")))?;

        let candidates = match sources_only {
            true => self.replaced(generation, &sources)?,
            false => self.remodeled(generation, (&sources, stated))?,
        };

        write_frame(ipc, &ShadowFrame::Executing)
            .map_err(|error| Failure::poisoned(format!("telling the engine: {error:#}")))?;
        let began = Instant::now();
        let mut candidates = candidates;
        let outputs = run_suites(&mut self.ranks, Some(&mut candidates), &self.plan)
            .map_err(|error| Failure::poisoned(format!("{error:#}")))?;
        let forward_ms = began.elapsed().as_millis() as u64;

        // The largest difference over every step and every rank that computes logits; a step
        // whose difference is not finite is the worst.
        let mut max_relative_diff = 0.0_f64;
        let mut worst: Option<(usize, f64)> = None;
        for (rank, outputs) in self.ranks.iter().zip(&outputs) {
            let (Some(baseline), Some(outputs)) = (&rank.baseline, outputs) else {
                continue;
            };
            if baseline.steps.len() != outputs.steps.len() {
                max_relative_diff = f64::NAN;
                worst = Some((0, f64::NAN));
                continue;
            }
            for (step, (kept, next)) in baseline.steps.iter().zip(&outputs.steps).enumerate() {
                let difference = relative_diff(&kept.logits, &next.logits);
                max_relative_diff = combine(max_relative_diff, difference);
                let replaces = match worst {
                    None => true,
                    Some((_, held)) if held.is_nan() => false,
                    Some((_, held)) => difference.is_nan() || difference > held,
                };
                if replaces {
                    worst = Some((step, difference));
                }
            }
        }

        let (chosen, candidates_top) = agreement(outputs.iter().flatten());
        let (baseline_chosen, baseline_candidates) =
            agreement(self.ranks.iter().filter_map(|rank| rank.baseline.as_ref()));
        self.staged = Some(Staged {
            generation,
            sources,
            candidates,
            outputs,
            worst,
        });
        Ok(VerifyOutcome {
            max_relative_diff,
            chosen,
            candidates: candidates_top,
            baseline_chosen,
            baseline_candidates,
            forward_ms,
        })
    }

    /// The candidate of the serving modules with the kernel sources `sources`, on every rank:
    /// the serving generation with the modules compiled from a changed source replaced by those
    /// the candidate compiles them under, each loaded on the rank's device.
    fn replaced(
        &self,
        generation: u64,
        sources: &Arc<ops::compute::Sources>,
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let mut candidates = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let serving = crate::modules::kernels::module_keys(&rank.keys)
                .map_err(|error| Failure::clean(format!("reading the serving keys: {error:#}")))?;
            let next = rank
                .kernels
                .next(generation)
                .with_sources(Arc::clone(sources));
            let replaced = next.replaced(&serving).map_err(|error| {
                Failure::clean(format!("keying the candidate's modules: {error}"))
            })?;
            let missing: BTreeSet<compile::Key> = replaced
                .values()
                .filter(|key| rank.kernels.module(key).is_none())
                .cloned()
                .collect();
            let loaded = self.compile_and_load(rank.device, &missing)?;
            candidates.push(Candidate {
                kernels: Arc::new(next.with_modules(loaded)),
                keys: rank.keys.clone(),
                changed: replaced_paths(&rank.keys, &replaced),
                replacement: None,
            });
        }
        Ok(candidates)
    }

    /// The candidate of other modules `stated` with the kernel sources `sources`, on every rank:
    /// its model profiled over the probe steps, its modules loaded, its model opened over the
    /// serving weights the rank maps, and its runner over the rank's slot state, cache and
    /// communicators.
    fn remodeled(
        &self,
        generation: u64,
        (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let given_back = |ranks: &[ShadowRank]| {
            for rank in ranks {
                rank.store.abandon();
                rank.store.release_tables();
            }
        };
        let mut candidates = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            let prepared = self.remodel_rank(rank, generation, (sources, stated));
            match prepared {
                Ok(candidate) => candidates.push(candidate),
                Err(failure) => {
                    given_back(&self.ranks);
                    return Err(failure);
                }
            }
        }
        Ok(candidates)
    }

    /// [`Session::remodeled`] on one rank.
    fn remodel_rank(
        &self,
        rank: &ShadowRank,
        generation: u64,
        (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    ) -> std::result::Result<Candidate, Failure> {
        let target = target(&rank.model_runner, stated);
        let aimed = rank
            .model_runner
            .aimed(&target)
            .map_err(|error| Failure::clean(format!("aiming the rank: {error:#}")))?;
        let experts = aimed.experts();
        let unserved = Arc::new(
            crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)),
        );

        // The kernels the model's opening launches are keyed by the candidate's sources.
        let opening = ops::Context::meta(None);
        opening.set_kernels(Arc::clone(&unserved));
        opening.record_launches();
        let meta = {
            let _guard = opening.enter();
            aimed.load_text(&nn::MetaWeights::new(), &experts)
        }
        .map_err(|error| Failure::clean(format!("loading the candidate's model: {error:#}")))?;
        let open_keys: Keys = opening
            .take_launches()
            .into_iter()
            .map(|(operator, key, ..)| (operator, key))
            .collect();

        let profile = rank
            .runner
            .profile_shadow_model(&meta, &unserved, &self.plan.buckets)
            .map_err(|error| Failure::clean(format!("profiling the candidate: {error}")))?;
        let mut keys = profile.keys.clone();
        keys.extend(open_keys);
        let wanted = crate::modules::kernels::module_keys(&keys)
            .map_err(|error| Failure::clean(format!("reading the candidate's keys: {error:#}")))?;
        let missing: BTreeSet<compile::Key> = wanted
            .into_iter()
            .filter(|key| rank.kernels.module(key).is_none())
            .collect();
        let loaded = self.compile_and_load(rank.device, &missing)?;
        let kernels = Arc::new(
            rank.kernels
                .next(generation)
                .with_sources(Arc::clone(sources))
                .with_modules(loaded),
        );

        let model = load_model_weights(
            &aimed,
            meta.as_ref(),
            rank.store.as_ref(),
            &experts,
            (rank.device, &kernels),
        )
        .map_err(|error| Failure::poisoned(format!("opening the candidate's model: {error:#}")))?;
        rank.store.finish().map_err(|error| {
            Failure::poisoned(format!("recording the candidate's own weights: {error}"))
        })?;

        let peak = (profile.peak as usize).max(1);
        let (range, region) = match peak <= rank.region_bytes {
            true => (None, None),
            false => {
                let bytes = (peak + REGION_HEADROOM).next_multiple_of(2 * 1024 * 1024);
                let region = Storage::linear(rank.device, bytes).map_err(|error| {
                    Failure::poisoned(format!("allocating the candidate's region: {error}"))
                })?;
                let range =
                    DeviceRange::new(DevicePtr::from_address(region.address()), region.bytes());
                (Some(range), Some((region, bytes)))
            }
        };
        let runner = rank
            .runner
            .remodel_shadow(
                &model,
                Arc::clone(&kernels),
                (range, profile.inputs.max(1024 * 1024)),
                &profile.profiles,
            )
            .map_err(|error| {
                Failure::poisoned(format!("opening the candidate's runner: {error}"))
            })?;

        let changed = changed_paths(&rank.keys, &keys);
        Ok(Candidate {
            kernels,
            keys,
            changed,
            replacement: Some((model, *runner, region)),
        })
    }

    /// Compiles `missing` through the compile cache and loads them on `device`.
    fn compile_and_load(
        &self,
        device: DeviceId,
        missing: &BTreeSet<compile::Key>,
    ) -> std::result::Result<Vec<(compile::Key, Arc<ops::Image>)>, Failure> {
        compile_and_load(&self.compiler, device, missing)
    }

    /// Names the operator of the staged candidate `generation` that diverged most on the step
    /// whose logits diverged most: every rank runs the suite's steps before it with the serving
    /// generation, then that step with every call of a function the candidate changes computed by
    /// both sides (`Graphs::run_shadow_diagnostic`): the candidate's kernel, with its own model
    /// when it loaded another, and as the reference the serving model's kernel at the call, else
    /// the base's (`PackageModel::replaces`).
    fn diagnose(&mut self, generation: u64) -> std::result::Result<Option<String>, Failure> {
        let Some(mut staged) = self
            .staged
            .take_if(|staged| staged.generation == generation)
        else {
            return Ok(None);
        };
        let found = self.diagnose_staged(&mut staged);
        self.staged = Some(staged);
        found
    }

    /// [`Session::diagnose`] of `staged`.
    fn diagnose_staged(
        &mut self,
        staged: &mut Staged,
    ) -> std::result::Result<Option<String>, Failure> {
        let Some((step, difference)) = staged.worst else {
            return Ok(None);
        };
        let label = self
            .plan
            .steps
            .get(step)
            .map_or("unknown", |step| step.label.as_str());
        let summary = format!(
            "probe step {label} (#{step} of {}) differed by {difference}",
            self.plan.steps.len()
        );
        if staged
            .candidates
            .iter()
            .all(|candidate| candidate.changed.is_empty())
        {
            return Ok(Some(summary));
        }

        // The difference kernels of the layouts the probe steps write are loaded once.
        let compiler = Arc::clone(&self.compiler);
        for rank in &mut self.ranks {
            if rank.differences {
                continue;
            }
            let layouts = Forward::graphs(&rank.runner).written_layouts();
            let keys: Keys = ops::comparison::profile_difference(
                Arc::clone(&rank.kernels),
                rank.model.packages(),
                &layouts,
            )
            .into_iter()
            .collect();
            let wanted = crate::modules::kernels::module_keys(&keys)
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
            let missing: BTreeSet<compile::Key> = wanted
                .into_iter()
                .filter(|key| rank.kernels.module(key).is_none())
                .collect();
            if !missing.is_empty() {
                let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                rank.kernels = Arc::new(
                    rank.kernels
                        .next(rank.kernels.number())
                        .with_modules(loaded),
                );
            }
            rank.differences = true;
        }

        let plan = &self.plan;
        let slots: Vec<u32> = (1..=plan.slots).collect();
        let results: Vec<Result<(usize, f32)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(staged.candidates.iter_mut())
                .map(|(rank, candidate)| {
                    let slots = &slots;
                    scope.spawn(move || diagnose_rank(rank, candidate, plan, (step, slots)))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("a rank's diagnosis panicked")))
                })
                .collect()
        });

        let changed: BTreeSet<&str> = staged
            .candidates
            .iter()
            .flat_map(|candidate| candidate.changed.iter().map(String::as_str))
            .collect();
        let (mut calls, mut largest) = (0, 0.0_f32);
        for result in results {
            match result {
                Ok((compared, difference)) => {
                    calls += compared;
                    largest = if difference.is_nan() || largest.is_nan() {
                        f32::NAN
                    } else {
                        largest.max(difference)
                    };
                }
                Err(error) => {
                    return Ok(Some(format!(
                        "{summary}; the per-operator comparison of {changed:?} was refused: \
                         {error:#}"
                    )));
                }
            }
        }
        Ok(Some(format!(
            "{summary}; the per-operator comparison of {changed:?} ({calls} calls) differed by \
             at most {largest}"
        )))
    }

    /// Makes the staged candidate `generation` the baseline.
    fn commit(&mut self, generation: u64) {
        let Some(staged) = self.staged.take() else {
            return;
        };
        if staged.generation != generation {
            self.staged = Some(staged);
            return;
        }
        ops::set_sources(staged.sources);
        for ((rank, candidate), outputs) in self
            .ranks
            .iter_mut()
            .zip(staged.candidates)
            .zip(staged.outputs)
        {
            rank.kernels = candidate.kernels;
            rank.keys = candidate.keys;
            rank.baseline = outputs;
            rank.differences = false;
            if let Some((model, runner, region)) = candidate.replacement {
                rank.model = model;
                rank.runner = runner;
                if let Some((region, bytes)) = region {
                    rank.region = region;
                    rank.region_bytes = bytes;
                }
                rank.store.commit_tables();
            }
        }
    }

    /// Drops the staged candidate `generation`.
    fn discard(&mut self, generation: u64) {
        if self
            .staged
            .as_ref()
            .is_some_and(|staged| staged.generation == generation)
        {
            self.discard_staged();
        }
    }

    /// Drops whatever candidate is staged, and the tables its model wrote.
    fn discard_staged(&mut self) {
        if self.staged.take().is_some() {
            for rank in &self.ranks {
                rank.store.release_tables();
            }
        }
    }
}

/// Compiles `missing` through the compile cache with `compiler` and loads them on `device`: a
/// compile error leaves the sandbox serving, a load error may have faulted its context.
fn compile_and_load(
    compiler: &crate::modules::kernels::Compiler,
    device: DeviceId,
    missing: &BTreeSet<compile::Key>,
) -> std::result::Result<Vec<(compile::Key, Arc<ops::Image>)>, Failure> {
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    let prepared = compiler
        .prepare_load(device, missing)
        .map_err(|error| Failure::clean(format!("compiling the candidate's kernels: {error:#}")))?;
    compiler
        .finish_load(prepared)
        .map_err(|error| Failure::poisoned(format!("loading the candidate's kernels: {error:#}")))
}

/// One rank of [`Session::diagnose`]: the suite's steps before `step` under the serving
/// generation, then `step` compared call by call under `candidate`'s generation, with its model
/// when it loaded another, whose compared calls take their references from the serving model.
fn diagnose_rank(
    rank: &mut ShadowRank,
    candidate: &mut Candidate,
    plan: &ProbePlan,
    (step, slots): (usize, &[u32]),
) -> Result<(usize, f32)> {
    let bytes = (Forward::graphs(&rank.runner).shadow_peak() as usize).max(16 * 1024 * 1024);
    let device = Device::new(rank.device)?;
    let mut allocator = Allocator::new(&device, &[], Arc::new(Unbounded))?;
    allocator.reserve(PoolKind::Scratch, bytes)?;
    let region = allocator.allocate(PoolKind::Scratch, bytes)?;
    let comparison = Arc::new(Mutex::new(ops::Comparison::new(region)));

    service::lock(&rank.cache).reset_all_units(&rank.stream)?;
    rank.runner
        .start_probe_slots(&plan.steps[0].columns, slots)?;
    for earlier in &plan.steps[..step] {
        let bucket = &plan.buckets[earlier.bucket];
        let graphs = Forward::graphs(&rank.runner);
        graphs.run_shadow_eager(
            &rank.runner,
            bucket,
            Arc::clone(&rank.kernels),
            |block| {
                rank.runner
                    .probe_inputs(bucket, &earlier.columns, &rank.tables, block)
            },
            |_| rank.runner.shadow_forward(bucket).map(drop),
        )?;
    }

    // A candidate of another model computes the step with its own runner, over the slot state
    // and cache the serving runner's steps left.
    let runner = match candidate.replacement.as_mut() {
        Some((model, runner, _)) => {
            model.replaces(&rank.model);
            runner
        }
        None => &mut rank.runner,
    };
    let target = &plan.steps[step];
    let bucket = &plan.buckets[target.bucket];
    let graphs = Forward::graphs(runner);
    Ok(graphs.run_shadow_diagnostic(
        runner,
        bucket,
        (Arc::clone(&rank.kernels), Arc::clone(&candidate.kernels)),
        rank.model.packages(),
        &candidate.changed,
        &comparison,
        |block| runner.probe_inputs(bucket, &target.columns, &rank.tables, block),
    )?)
}

/// Runs the probe suite on every rank at once, each on a thread of its own: with the baseline's
/// generation and runner when `candidates` is `None`, else with each rank's candidate.
fn run_suites(
    ranks: &mut [ShadowRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ProbePlan,
) -> Result<Vec<Option<SuiteOutputs>>> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = match candidates {
            Some(candidates) => ranks
                .iter_mut()
                .zip(candidates.iter_mut())
                .map(|(rank, candidate)| {
                    let kernels = Arc::clone(&candidate.kernels);
                    scope.spawn(move || {
                        let runner = match candidate.replacement.as_mut() {
                            Some((_, runner, _)) => runner,
                            None => &mut rank.runner,
                        };
                        run_suite(
                            runner,
                            (&rank.cache, &rank.tables, &rank.stream),
                            kernels,
                            plan,
                            rank.baseline.as_ref(),
                        )
                    })
                })
                .collect(),
            None => ranks
                .iter_mut()
                .map(|rank| {
                    let kernels = Arc::clone(&rank.kernels);
                    scope.spawn(move || {
                        run_suite(
                            &mut rank.runner,
                            (&rank.cache, &rank.tables, &rank.stream),
                            kernels,
                            plan,
                            None,
                        )
                    })
                })
                .collect(),
        };
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow!("a rank's probe suite panicked"))?
            })
            .collect()
    })
}

/// Runs every step of `plan` on one rank under `kernels`, from a reset cache and freshly started
/// slots, and reads each step's chosen tokens and logits; `None` for a rank that computes no
/// logits. With `baseline`, a step whose chosen token differs from the baseline's at a near tie
/// has the baseline's token written as the slot's next input ([`StepRunner::set_probe_future`]),
/// so the steps after it read what the baseline's did and compare their logits alone.
fn run_suite(
    runner: &mut StepRunner,
    (cache, tables, stream): (&Mutex<KvCacheMemory>, &BlockTables, &Stream),
    kernels: Arc<ops::Generation>,
    plan: &ProbePlan,
    baseline: Option<&SuiteOutputs>,
) -> Result<Option<SuiteOutputs>> {
    service::lock(cache).reset_all_units(stream)?;
    let slots: Vec<u32> = (1..=plan.slots).collect();
    runner.start_probe_slots(&plan.steps[0].columns, &slots)?;

    let mut steps = Vec::with_capacity(plan.steps.len());
    let mut logits = true;
    for (index, step) in plan.steps.iter().enumerate() {
        let bucket = &plan.buckets[step.bucket];
        let rows = bucket.logits() as usize;
        let read = {
            let graphs = Forward::graphs(runner);
            graphs.run_shadow_eager(
                runner,
                bucket,
                Arc::clone(&kernels),
                |block| runner.probe_inputs(bucket, &step.columns, tables, block),
                |stream| match runner.shadow_forward(bucket)? {
                    Some((chosen, logits)) => Ok(Some((chosen, logits, stream.clone()))),
                    None => Ok(None),
                },
            )?
        };
        let Some((chosen, step_logits, stream)) = read else {
            logits = false;
            continue;
        };
        let outputs = read_outputs(&stream, rows, &chosen, &step_logits)?;

        // The candidate goes on from the baseline's tokens.
        if let Some(kept) = baseline.and_then(|baseline| baseline.steps.get(index)) {
            for ((&slot, chose), kept) in step
                .columns
                .slots
                .iter()
                .zip(&outputs.chosen)
                .zip(&kept.chosen)
            {
                if chose != kept
                    && let Ok(slot) = u32::try_from(slot)
                {
                    runner.set_probe_future(slot, *kept)?;
                }
            }
        }
        steps.push(outputs);
    }
    Ok((logits && !steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Copies a step's `chosen` tokens (`[rows]` U32) and `logits` (`[rows, vocabulary]`) to the
/// host on `stream`, behind the step.
fn read_outputs(
    stream: &Stream,
    rows: usize,
    chosen: &Tensor,
    logits: &Tensor,
) -> crate::error::Result<StepOutputs> {
    let read = |tensor: &Tensor| -> crate::error::Result<Vec<u8>> {
        if !tensor.is_contiguous() {
            return Err(crate::error::Error::Invariant(
                "a probe step's outputs are not contiguous".into(),
            ));
        }
        let bytes = tensor
            .dtype()
            .storage_bytes(tensor.elem_count())
            .ok_or_else(|| {
                crate::error::Error::Invariant("a probe output's size overflows".into())
            })?;
        let operand = ops::operand(tensor)?;
        let mut host = vec![0_u8; bytes];
        // SAFETY: `host` outlives the synchronization below, and the operand addresses `bytes`
        // contiguous bytes of the output on the stream's device.
        unsafe {
            platform::memcpy_async(
                host.as_mut_ptr() as u64,
                operand.ptr.address(),
                bytes,
                stream,
            )?;
        }
        Ok(host)
    };
    let chosen_bytes = read(chosen)?;
    let logits_bytes = read(logits)?;
    stream.synchronize()?;

    let chosen: Vec<u32> = chosen_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect();
    let logits = match logits.dtype() {
        DType::F32 => logits_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_ne_bytes(*word))
            .collect(),
        DType::BF16 => logits_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| bf16::from_bits(u16::from_ne_bytes(*half)).to_f32())
            .collect(),
        DType::F16 => logits_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f16::from_bits(u16::from_ne_bytes(*half)).to_f32())
            .collect(),
        other => {
            return Err(crate::error::Error::Invariant(format!(
                "a probe step's logits are {other:?}"
            )));
        }
    };
    Ok(StepOutputs {
        rows,
        chosen,
        logits,
    })
}

impl ProbePlan {
    /// The suite's request slots and buckets for a deployment of `max_model_len` whose prefill
    /// and decode functions are `functions`, decoding rows together when `batched`: a long
    /// enough deployment prefills 128 tokens, continues with 64, and decodes one row, and two
    /// together when it batches decodes; a shorter one prefills half its length, at most 64,
    /// and decodes what is left, at most 16 steps.
    fn buckets(
        max_model_len: u32,
        (prefill, decode): (Cow<'static, str>, Cow<'static, str>),
        batched: bool,
    ) -> (u32, Vec<Bucket>) {
        if max_model_len >= 256 {
            let mut buckets = vec![
                Bucket::step(prefill.clone(), StepMode::PREFILL_GREEDY, 1, PREFILL_FIRST),
                Bucket::step(prefill, StepMode::PREFILL_GREEDY, 1, PREFILL_NEXT),
                Bucket::step(decode.clone(), StepMode::DECODE_GREEDY, 1, 1),
            ];
            if batched {
                buckets.push(Bucket::step(decode, StepMode::DECODE_GREEDY, 2, 2));
                return (2, buckets);
            }
            return (1, buckets);
        }
        let first = (max_model_len / 2).clamp(1, 64);
        let mut buckets = vec![Bucket::step(prefill, StepMode::PREFILL_GREEDY, 1, first)];
        if max_model_len > first {
            buckets.push(Bucket::step(decode, StepMode::DECODE_GREEDY, 1, 1));
        }
        (1, buckets)
    }

    /// The suite (module documentation): slot 1 prefills its first chunk, continues with the
    /// next and decodes [`DECODE_STEPS`] tokens, crossing a page; when decodes batch, slot 2
    /// prefills a prompt of its own and both slots decode [`BATCHED_DECODE_STEPS`] tokens
    /// together at different lengths. Pages hold `page` tokens; prompts are drawn from a
    /// vocabulary of `vocabulary` tokens.
    fn build(
        max_model_len: u32,
        (page, vocabulary): (u32, u32),
        (prefill, decode): (Cow<'static, str>, Cow<'static, str>),
        batched: bool,
    ) -> Self {
        let (slots, buckets) =
            Self::buckets(max_model_len, (prefill.clone(), decode.clone()), batched);
        let (first, next, decodes, batched_decodes) = match max_model_len >= 256 {
            true => (
                PREFILL_FIRST,
                PREFILL_NEXT,
                DECODE_STEPS,
                if batched { BATCHED_DECODE_STEPS } else { 0 },
            ),
            false => {
                let first = (max_model_len / 2).clamp(1, 64);
                (
                    first,
                    0,
                    max_model_len.saturating_sub(first).min(DECODE_STEPS),
                    0,
                )
            }
        };
        let pages = (first + next + decodes + batched_decodes)
            .div_ceil(page.max(1))
            .max(2);
        let prompt = |slot, (start, count), seed| {
            prefill_columns(
                slot,
                (start, count),
                (seed, vocabulary),
                (page, max_model_len),
                prefill.clone(),
            )
        };

        let mut steps = vec![ProbeStep {
            label: format!("prefill({first})"),
            bucket: 0,
            columns: prompt(1, (0, first), 17),
        }];
        let mut length = first;
        if next > 0 {
            steps.push(ProbeStep {
                label: format!("prefill({first}..{})", first + next),
                bucket: 1,
                columns: prompt(1, (first, next), 17),
            });
            length += next;
        }
        let decode_bucket = if next > 0 { 2 } else { 1 };
        for step in 0..decodes {
            let position = length + step;
            steps.push(ProbeStep {
                label: format!("decode#{step}(position {position})"),
                bucket: decode_bucket,
                columns: decode_columns(&[(1, position)], (page, max_model_len), decode.clone()),
            });
        }
        length += decodes;

        if batched_decodes > 0 {
            steps.push(ProbeStep {
                label: format!("prefill of slot 2({next})"),
                bucket: 1,
                columns: prompt(2, (0, next), 1009),
            });
            for step in 0..batched_decodes {
                let (one, two) = (length + step, next + step);
                steps.push(ProbeStep {
                    label: format!("decode of two#{step}(positions {one} and {two})"),
                    bucket: 3,
                    columns: decode_columns(
                        &[(1, one), (2, two)],
                        (page, max_model_len),
                        decode.clone(),
                    ),
                });
            }
        }

        Self {
            slots,
            pages,
            buckets,
            steps,
        }
    }
}

/// The columns of one prompt chunk of `count` tokens of slot `slot` from position `start`, its
/// tokens drawn from `seed` within a vocabulary of `vocabulary`, sampling its last token.
fn prefill_columns(
    slot: u32,
    (start, count): (u32, u32),
    (seed, vocabulary): (u32, u32),
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let modulus = vocabulary.saturating_sub(1).max(1);
    let end = start + count;
    let input_ids: Vec<i32> = (start..end)
        .map(|position| (1 + position.wrapping_mul(131).wrapping_add(seed) % modulus) as i32)
        .collect();
    let positions: Vec<i32> = (start..end).map(|position| position as i32).collect();
    Columns {
        rows: Rows {
            calls: vec![Row {
                slot,
                function,
                cache_group: 0,
                rows: 0..1,
            }],
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: vec![end as i32],
            query_offsets: vec![0, count as i32],
            logits_rows: vec![0],
        },
        input_ids,
        slots: vec![slot as i32],
        parameters: vec![0.0; PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default()],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// The columns of a decode of one token per row, each row a `(slot, position)`: the token each
/// row decodes is its slot's next input on the device, which the step before it chose.
fn decode_columns(
    rows: &[(u32, u32)],
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let count = rows.len();
    let calls = rows
        .iter()
        .enumerate()
        .map(|(row, &(slot, _))| Row {
            slot,
            function: function.clone(),
            cache_group: 0,
            rows: row as u32..row as u32 + 1,
        })
        .collect();
    let positions: Vec<i32> = rows.iter().map(|&(_, position)| position as i32).collect();
    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: rows
                .iter()
                .map(|&(_, position)| position as i32 + 1)
                .collect(),
            query_offsets: (0..=count as i32).collect(),
            logits_rows: (0..count as i32).collect(),
        },
        input_ids: vec![-1; count],
        slots: rows.iter().map(|&(slot, _)| slot as i32).collect(),
        parameters: vec![0.0; PARAMETER_COLUMNS as usize * count],
        draws: vec![DrawAddress::default(); count],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// The sandbox's block tables: slots `1..=slots` attached, each holding `pages` pages of every
/// attention group, the slots' pages interleaved so a step that read pages as if they were
/// consecutive would read another slot's, and for a model that keeps a recurrent state each
/// slot's `state_blocks` state blocks after them.
fn probe_tables(
    layout: &crate::memory::pool::CacheLayout,
    (slots, pages): (u32, u32),
    state_blocks: u32,
) -> Result<BlockTables> {
    let mut tables = BlockTables::new(GroupId(0), &[0], &[(0, layout.unit_bytes)]);
    let mut request = 1_u64;
    let mut next_request = || {
        let id = RequestId(request);
        request += 1;
        id
    };
    for slot in 1..=slots {
        tables.map(
            slot,
            next_request(),
            &Request::Attach {
                owner: OwnerId(u64::from(slot)),
                group: GroupId(0),
            },
            &Completion::Attached { slot },
        )?;
    }

    // Unit 0 is the padding unit.
    let mut next_unit = 1_u32;
    for group in 0..layout.attention_groups() {
        for slot in 1..=slots {
            let runs = (0..pages)
                .map(|page| (0_u8, next_unit + page * slots + (slot - 1), 1_u32))
                .collect();
            tables.map(
                slot,
                next_request(),
                &Request::Allocate {
                    owner: OwnerId(u64::from(slot)),
                    class: group as u8,
                    at: 0,
                    count: pages,
                    units: 0,
                },
                &Completion::Allocated {
                    runs,
                    evicted: Vec::new(),
                },
            )?;
        }
        next_unit += pages * slots;
    }

    if let Some(group) = layout.state_group() {
        let units = layout.state_units();
        for slot in 1..=slots {
            let runs = (0..state_blocks)
                .map(|block| (0_u8, next_unit + block * units, units))
                .collect();
            next_unit += state_blocks * units;
            tables.map(
                slot,
                next_request(),
                &Request::Allocate {
                    owner: OwnerId(u64::from(slot)),
                    class: group as u8,
                    at: crate::batch::cache::LIVE,
                    count: state_blocks,
                    units: 0,
                },
                &Completion::Allocated {
                    runs,
                    evicted: Vec::new(),
                },
            )?;
        }
    }
    Ok(tables)
}

/// The largest absolute difference of `candidate` from `reference` relative to the largest
/// magnitude of `reference`, as `ops::comparison` measures a pair: `NaN` when either holds a
/// value that is not finite, or their lengths differ.
fn relative_diff(reference: &[f32], candidate: &[f32]) -> f64 {
    if reference.len() != candidate.len() {
        return f64::NAN;
    }
    let (mut most, mut scale) = (0.0_f64, 0.0_f64);
    for (&kept, &next) in reference.iter().zip(candidate) {
        if !kept.is_finite() || !next.is_finite() {
            return f64::NAN;
        }
        most = most.max((f64::from(next) - f64::from(kept)).abs());
        scale = scale.max(f64::from(kept).abs());
    }
    if scale > 0.0 { most / scale } else { most }
}

/// The larger of two differences, `NaN` when either is.
fn combine(one: f64, other: f64) -> f64 {
    if one.is_nan() || other.is_nan() {
        f64::NAN
    } else {
        one.max(other)
    }
}

/// The `k` tokens of the largest finite logits of `logits`, the largest first.
fn top_tokens(logits: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (token, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            continue;
        }
        if best.len() < k || best.last().is_some_and(|(least, _)| logit > *least) {
            best.push((logit, token as u32));
            best.sort_by(|one, other| other.0.total_cmp(&one.0));
            best.truncate(k);
        }
    }
    best.into_iter().map(|(_, token)| token).collect()
}

/// The chosen tokens and the most likely tokens of every probe row of the first suite among
/// `suites`: what a `Model::forward` probe compares between the two sides.
fn agreement<'a>(mut suites: impl Iterator<Item = &'a SuiteOutputs>) -> (Vec<u32>, Vec<Vec<u32>>) {
    let Some(suite) = suites.next() else {
        return (Vec::new(), Vec::new());
    };
    let mut chosen = Vec::new();
    let mut candidates = Vec::new();
    for step in &suite.steps {
        chosen.extend_from_slice(&step.chosen);
        let width = step.logits.len() / step.rows.max(1);
        if width > 0 {
            candidates.extend(
                step.logits
                    .chunks_exact(width)
                    .map(|row| top_tokens(row, AGREEMENT_TOP)),
            );
        }
    }
    (chosen, candidates)
}

/// The paths of the calls among `keys` whose modules `replaced` maps: the functions a candidate
/// of other kernel sources changes.
fn replaced_paths(keys: &Keys, replaced: &BTreeMap<compile::Key, compile::Key>) -> Vec<String> {
    keys.iter()
        .filter(|(_, entry)| {
            entry
                .split(' ')
                .skip(2)
                .any(|word| compile::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key)))
        })
        .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The paths of the calls among `candidate`, the kernels a candidate of another model launches,
/// whose entry (the path, the kernel's identity and its modules' keys) no launch of `serving`
/// states: the functions the candidate changes. A call the candidate launches as the serving
/// model does computes alike on both sides, so a per-operator comparison leaves it out.
fn changed_paths(serving: &Keys, candidate: &Keys) -> Vec<String> {
    let served: BTreeSet<&str> = serving.iter().map(|(_, entry)| entry.as_str()).collect();
    candidate
        .iter()
        .filter(|(_, entry)| !served.contains(entry.as_str()))
        .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// What a rank of `model_runner` loads for a candidate of graph options `options`.
fn target(model_runner: &ModelRunner, options: &GraphOptions) -> Target {
    let mut target = Target::of(model_runner.engine_config(), model_runner.experts());
    target.drafts = options.num_draft_tokens;
    target.rejection_sampling = (
        options.rejection_sample_method,
        options.synthetic_acceptance_length,
    );
    target.package.clone_from(&options.package);
    target.builtins.clone_from(&options.builtins);
    target
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::pool::CacheLayout;
    use proto::request::PrefixCacheDtype;

    /// The functions of a deployment's prompts and decodes.
    fn functions() -> (Cow<'static, str>, Cow<'static, str>) {
        (Cow::Borrowed("prefill"), Cow::Borrowed("decode"))
    }

    #[test]
    fn a_long_context_suite_continues_a_prompt_and_decodes_two_rows_of_different_lengths() {
        let plan = ProbePlan::build(1_048_576, (64, 129_280), functions(), true);

        assert_eq!(plan.slots, 2);
        assert_eq!(plan.buckets.len(), 4);
        // 128 + 64 prompt tokens, 16 decodes of slot 1 and 4 decodes past them take four pages
        // of 64 tokens.
        assert_eq!(plan.pages, 4);
        // Two prompt chunks, 16 decodes, the second slot's prompt and 4 decodes of two rows.
        assert_eq!(plan.steps.len(), 23);

        // The second chunk continues the first past its 128 cached tokens.
        let next = &plan.steps[1].columns.rows;
        assert_eq!(next.positions.first(), Some(&128));
        assert_eq!(next.positions.last(), Some(&191));
        assert_eq!(next.seq_lens, vec![192]);

        // The first decode of two rows continues slot 1 after its 16 decodes and slot 2 after
        // its prompt of 64 tokens.
        let together = &plan.steps[19];
        assert_eq!(plan.buckets[together.bucket].rows, 2);
        assert_eq!(together.columns.slots, vec![1, 2]);
        assert_eq!(together.columns.rows.positions, vec![208, 64]);
        assert_eq!(together.columns.rows.seq_lens, vec![209, 65]);
        assert_eq!(together.columns.rows.logits_rows, vec![0, 1]);
    }

    #[test]
    fn a_suite_that_does_not_batch_decodes_runs_one_slot() {
        let plan = ProbePlan::build(4096, (64, 1024), functions(), false);

        assert_eq!(plan.slots, 1);
        assert_eq!(plan.buckets.len(), 3);
        assert_eq!(plan.steps.len(), 2 + DECODE_STEPS as usize);
        assert!(plan.steps.iter().all(|step| step.columns.slots == vec![1]));
    }

    #[test]
    fn a_short_context_suite_stays_within_the_model_length() {
        let plan = ProbePlan::build(16, (16, 1024), functions(), true);

        assert_eq!(plan.slots, 1);
        assert_eq!(plan.buckets.len(), 2);
        // A prompt of 8 tokens and 8 decodes.
        assert_eq!(plan.steps.len(), 9);
        let last = &plan.steps.last().unwrap().columns.rows;
        assert_eq!(last.seq_lens, vec![16]);
    }

    #[test]
    fn a_prompt_draws_its_tokens_within_the_vocabulary_and_samples_its_last() {
        let columns = prefill_columns(1, (0, 128), (17, 32), (64, 4096), Cow::Borrowed("prefill"));

        assert_eq!(columns.input_ids.len(), 128);
        assert!(
            columns
                .input_ids
                .iter()
                .all(|&token| (1..32).contains(&token))
        );
        assert_eq!(columns.rows.query_offsets, vec![0, 128]);
        assert_eq!(columns.rows.logits_rows, vec![0]);
    }

    #[test]
    fn the_probe_slots_pages_interleave_so_no_slot_reads_another_s_page() {
        let layout = CacheLayout::dense(64, 4, 2, 128, PrefixCacheDtype::BFloat16);
        let tables = probe_tables(&layout, (2, 4), 0).unwrap();

        let units = |slot| -> Vec<u32> {
            tables
                .dense_runs(slot, 0)
                .iter()
                .map(|&(unit, _)| unit)
                .collect()
        };
        assert_eq!(units(1), vec![1, 3, 5, 7]);
        assert_eq!(units(2), vec![2, 4, 6, 8]);
    }

    #[test]
    fn a_relative_difference_is_scaled_by_the_reference_and_refuses_what_is_not_finite() {
        assert_eq!(relative_diff(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(relative_diff(&[1.0, -4.0], &[1.5, -4.0]), 0.125);
        assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::NAN]).is_nan());
        assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::INFINITY]).is_nan());
        assert!(relative_diff(&[f32::INFINITY], &[f32::INFINITY]).is_nan());
        assert!(relative_diff(&[1.0], &[1.0, 2.0]).is_nan());

        // One difference that is not finite is the whole suite's.
        assert!(combine(0.1, f64::NAN).is_nan());
        assert_eq!(combine(0.1, 0.3), 0.3);
    }

    #[test]
    fn the_most_likely_tokens_skip_logits_that_are_not_finite() {
        let logits = [0.5, f32::NAN, 3.0, f32::INFINITY, 2.0, -1.0];

        assert_eq!(top_tokens(&logits, 2), vec![2, 4]);
        assert_eq!(top_tokens(&logits, 8), vec![2, 4, 0, 5]);
    }

    #[test]
    fn a_candidate_of_another_model_changes_only_the_calls_it_launches_otherwise() {
        let entry =
            |operator: &'static str, entry: &str| (Cow::Borrowed(operator), entry.to_owned());
        let serving: Keys = [
            entry("gemm", "gemm builtin:gemm cuda:aaaa"),
            entry(
                "add_rms_norm",
                "add_rms_norm builtin:add_rms_norm cuda:bbbb",
            ),
        ]
        .into();
        let candidate: Keys = [
            entry("gemm", "gemm builtin:gemm cuda:aaaa"),
            entry(
                "add_rms_norm",
                "add_rms_norm chunked:add_rms_norm triton:cccc",
            ),
            entry(
                "all_reduce_add_rms_norm",
                "all_reduce_add_rms_norm chunked:reduced triton:dddd",
            ),
        ]
        .into();

        assert_eq!(
            changed_paths(&serving, &candidate),
            vec![
                "add_rms_norm".to_owned(),
                "all_reduce_add_rms_norm".to_owned()
            ]
        );
    }

    #[test]
    fn the_nccl_files_of_a_process_are_its_live_shared_memory_files() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("maps"),
            "\
7f0000000000-7f0002100000 rw-s 00000000 00:1a 101 /dev/shm/nccl-KWIvas
7f0002100000-7f0004200000 rw-s 00000000 00:1a 102 /dev/shm/nccl-WlJCFJ (deleted)
7f0004200000-7f0004201000 rw-s 00000000 00:1a 103 /dev/shm/sem.unrelated
7f0004201000-7f0004202000 rw-p 00000000 00:00 0
7f0004202000-7f0006302000 rw-s 00000000 00:1a 104 /dev/shm/nccl-OGxOIN
7f0006302000-7f0006402000 r--p 00000000 08:01 105 /tmp/nccl-not-shm
",
        )
        .unwrap();
        let descriptors = root.path().join("fd");
        std::fs::create_dir(&descriptors).unwrap();
        std::os::unix::fs::symlink("/dev/shm/nccl-HeldOpen", descriptors.join("7")).unwrap();
        std::os::unix::fs::symlink("/dev/null", descriptors.join("8")).unwrap();

        assert_eq!(
            nccl_files_of(root.path()),
            BTreeSet::from([
                PathBuf::from("/dev/shm/nccl-HeldOpen"),
                PathBuf::from("/dev/shm/nccl-KWIvas"),
                PathBuf::from("/dev/shm/nccl-OGxOIN"),
            ])
        );
    }
}
