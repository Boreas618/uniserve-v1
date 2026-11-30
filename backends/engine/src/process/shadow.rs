//! The engine's resident shadow sandbox: a process of its own in which a generation update is
//! verified before anything of it reaches the serving engine.
//!
//! An engine whose ranks all lie on its host starts the sandbox once it serves
//! ([`ShadowSandbox::spawn`]): the same executable, as `evoserve engine --shadow-worker`, which
//! loads every rank of the engine through the engine's own start ([`super::ranks::load_ranks`]
//! onto `Backing::Shadow`, then [`super::ranks::open_shadow_ranks`]), so its communicators, their
//! symmetric buffers, its expert union and its content context are the engine's, whatever the
//! deployment's parallel shape. What it holds of its own is small: the serving epoch's weights
//! mapped read-only from the Storage Server, an arena in its own memory that holds the blocks of
//! its probe slots, which it places itself as the buffer pool would ([`probe_placement`]), one
//! region per rank, and no CUDA graph.
//!
//! The sandbox computes a fixed probe suite ([`ProbePlan`]) of the serving generation once, at
//! its start, and keeps its outputs as the baseline: prompts with partial tiles, decodes of one
//! and several rows, a long prompt past a sparse attention's top-k, and a speculating
//! deployment's verifications. Its prompts read coherent passages of technical reasoning and
//! code as the checkpoint's tokenizer encodes them ([`tokenize_probe_passages`]), so the model
//! computes on text of the kind it serves.
//!
//! The baseline's suite computes only while the engine grants it the GPUs. Without MPS the
//! engine's and the sandbox's contexts time-slice every device they share, so a suite computed
//! beside served requests slows their steps. The sandbox's setup (its process, contexts,
//! communicators, modules and the read-only weights) runs as soon as the engine serves and ends
//! with [`ShadowFrame::Loaded`]; its baseline then passes each probe step only under the engine's
//! grant ([`Grant`]): `ShadowRequest::Grant` while every scheduler of the engine holds no request
//! (`scheduler::Output::Idle`), or once an update needs the baseline ([`ShadowSandbox::verify`]),
//! which then pays the suite as it pays its candidate's; `ShadowRequest::Hold` once a request
//! arrives, which stops the suite before its next step. A step a request interrupts runs to its
//! end under load, so an unforced grant starts a step only once the engine has stayed idle for a
//! quiet period long compared with the suite's measured probe steps ([`QUIET_STEPS`],
//! [`QUIET_FLOOR`]). The sandbox is ready
//! ([`ShadowFrame::Ready`]) only once its baseline exists. What the suite computes does not
//! depend on when its steps run: a held suite resumes where it stopped.
//!
//! To verify a candidate generation ([`ShadowSandbox::verify`]) the sandbox compiles and loads
//! the modules the candidate's probe steps launch (through the compile cache, which the engine's
//! preparation then finds them in), runs the suite with them on every rank at once, and judges
//! the candidate under the engine's bounds (`worker_config.shadow`, [`judge`]): the largest
//! relative difference of its logits from the baseline's, the distributions they give
//! ([`ProbeMetrics`]: Jensen–Shannon divergence, L1 distance, the change of the most likely
//! token's log-probability, near ties), and, past the strict bound, a comparison of every call
//! of a function the candidate changes, computed by both sides on the step that differed most
//! (`ops::comparison`, [`Session::compare_operators`]), which also names the operator a refused
//! candidate diverged at. A run whose candidate chose another token than the baseline, or whose
//! proposer wrote other drafts, is teacher-forced back onto the baseline's next inputs (the
//! token and, in a deployment that speculates, the drafts a verification reads after it), and a
//! commit of such a candidate computes its baseline again, free-running.
//!
//! The engine watches the sandbox in two phases: compiling and loading the candidate within
//! [`COMPILE_TIMEOUT`], then its probe forwards within the update's `compare_timeout`. A
//! sandbox that misses either, crashes, or reports a fault of its device is killed with its
//! process group and replaced in the background; the update fails, and the serving engine is
//! untouched either way. A commit makes the candidate the sandbox's baseline, and a discard
//! drops it.
//!
//! The sandbox's communicators keep NCCL files linked in `/dev/shm` as the engine's do, and the
//! sandbox never destroys them: it ends at once however it ends. It states them as they form in
//! the section of the engine's shared memory file the engine lends it
//! (`service::shared_memory::ChildSection`), and the engine removes them each time it reaped a
//! sandbox; the engine's orderly close ends its sandbox, starting or serving, before it reports
//! `Stopped` ([`ShadowSandbox::close`]), and should the engine end first, its daemon's release of
//! the engine's file removes them with the engine's own.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::mem::ManuallyDrop;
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
use platform::{Allocator, Budget, Device, DeviceId, DeviceRange, Lender, PoolKind, Stream};
use proto::config::{EngineArgs, GraphOptions, ShadowBounds};
use serde::{Deserialize, Serialize};
use service::shared_memory::ChildSection;
use storage::runtime::{Completion, GroupId, OwnerId, Page, Request, RequestId};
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
    Backing, Keys, LeadGuard, Loaded, Meeting, ModelRunner, ProfileRole, ProfileShare, Resolve,
    is_symmetric_tp, load_model_weights, load_ranks, open_shadow_ranks,
};
use crate::runner::Forward;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step::{ShadowProfile, StepRunner};

/// The launch generation the sandbox's ranks connect to the Storage Server under: one no engine
/// launch takes (the daemon numbers those from one), so the sandbox's connections never stand
/// for a rank of the serving epoch.
pub(crate) const SHADOW_ENGINE_ID: u64 = u64::MAX - 1;

/// The tokens of the probe suite's first prompt chunk: two pages of 64 tokens, at which the
/// products of a prompt take their tiled kernels.
const PREFILL_FIRST: u32 = 128;

/// The tokens of the prompt chunk that continues the first: a multiple of neither 16 nor 64, so
/// the tiled kernels of a prompt compute a partial tail, past the first chunk's cached context.
const PREFILL_NEXT: u32 = 61;

/// The tokens of a short prompt (the second slot's, and the verification slots'): shorter than
/// a page and a multiple of no tile.
const SHORT_PROMPT: u32 = 55;

/// The decode steps of one row that follow the prompt: from position 189 they cross the page
/// boundary at 192 and route sixteen hidden states.
const DECODE_STEPS: u32 = 16;

/// The decode steps of two rows of different lengths, when the deployment decodes rows together.
const BATCHED_DECODE_STEPS: u32 = 4;

/// The model length from which the suite also prefills a long prompt: a deployment of a long
/// context, whose sparse attention (an indexer's top-k, compressed keys) and multi-block
/// attention only run past the first few hundred keys.
const LONG_CONTEXT: u32 = 2048;

/// The long prompt's two chunks: 767 tokens in all, past an index top-k of 512 keys and a
/// window of 640, its second chunk a partial tail.
const LONG_PROMPT: [u32; 2] = [512, 255];

/// The decode steps that follow the long prompt.
const LONG_DECODES: u32 = 2;

/// The rows of the wide verification, when the deployment speculates and decodes four rows or
/// more together.
const VERIFY_ROWS: u32 = 4;

/// The coherent passages the probe suite's prompts read, tokenized with the checkpoint's own
/// tokenizer ([`tokenize_probe_passages`]): technical reasoning and code, text a model's router
/// and attention see in service, where random token ids put a mixture of experts' router in a
/// flat, high-entropy regime that amplifies a legal change of accumulation order.
const PASSAGES: [&str; 2] = [
    include_str!("probe_text/reasoning.txt"),
    include_str!("probe_text/code.txt"),
];

/// The smallest vocabulary the passages are tokenized for: a model of fewer tokens (a test
/// fixture of a mock vocabulary) reads the deterministic formula's tokens instead.
const PASSAGE_VOCABULARY: u32 = 1024;

/// The most likely tokens of each probe row a `Model::forward` probe compares.
const AGREEMENT_TOP: usize = 5;

/// How long the sandbox may take to start, and to compile and load a candidate's modules.
const COMPILE_TIMEOUT: Duration = Duration::from_secs(300);

/// The least time a candidate's probe forwards are given, whatever `compare_timeout` states.
const MIN_FORWARD_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a commit, a discard or a diagnosis may take.
const REPLY_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a close ([`ShadowSandbox::close`]) waits for the start's thread to reap a starting
/// sandbox it killed: its socket ends with the process, so the thread sees it at once.
const CLOSE_BOUND: Duration = Duration::from_secs(30);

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
    /// The GPUs are the sandbox's: no request runs or waits on the engine, or, `forced`, an update
    /// needs the baseline. A baseline suite computes its next probe step and those after it: at
    /// once when forced, else once the engine has stayed idle for the quiet period ([`Grant`]).
    Grant { forced: bool },
    /// Requests run or wait on the engine again: a baseline suite stops before its next probe
    /// step until the next `Grant`.
    Hold,
    /// Verify the candidate generation `generation` of graph options `stated` against the
    /// serving generation of `serving`.
    Verify {
        generation: u64,
        stated: Box<GraphOptions>,
        serving: Box<GraphOptions>,
        bounds: ShadowBounds,
    },
    /// The candidate `generation` committed with graph options `options`: it is the baseline.
    Commit {
        generation: u64,
        options: GraphOptions,
    },
    /// Drop the candidate `generation`.
    Discard { generation: u64 },
    /// End the sandbox.
    Shutdown,
}

/// A frame the sandbox sends the engine.
#[derive(Debug, Serialize, Deserialize)]
enum ShadowFrame {
    /// The sandbox's setup ended in `init_ms` (its process, contexts, communicators, modules and
    /// read-only weights), over `ranks` ranks: its baseline waits for the engine's `Grant`.
    Loaded { init_ms: u64, ranks: usize },
    /// The sandbox holds its baseline and verifies candidates: its suite computed for `suite_ms`
    /// and stood held at its probe steps for `held_ms`.
    Ready { suite_ms: u64, held_ms: u64 },
    /// The candidate's modules are loaded and its probe forwards begin: the engine's watch moves
    /// from the compile bound to the forward bound.
    Executing,
    /// The candidate's outcome.
    Verified(Box<VerifyOutcome>),
    /// A commit or a discard ended.
    Ack,
    /// A request failed: `poisoned` when the sandbox's device context may be faulted, after
    /// which the sandbox ends and the engine starts another.
    Failed { reason: String, poisoned: bool },
}

/// What verifying a candidate found ([`ShadowSandbox::verify`]): how its probe logits compare
/// with the baseline's, the per-operator comparison of its changed functions when one ran, and
/// the sandbox's verdict under the bounds the engine gave.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifyOutcome {
    pub(crate) metrics: ProbeMetrics,
    pub(crate) operator: Option<OperatorCheck>,
    pub(crate) verdict: Verdict,
    /// Whether the verdict is a clean re-run's, after a first run refused the candidate only
    /// marginally ([`Judgement::marginal`]).
    pub(crate) rechecked: bool,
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
    /// The section of the engine's shared memory file the sandbox states its NCCL files in
    /// (`service::shared_memory::ChildSection`); `None` in an engine its daemon passed no file.
    section: Option<Arc<ChildSection>>,
}

impl ChildState {
    /// Kills the sandbox's process group, reaps the sandbox and releases its NCCL files.
    fn kill_and_reap(&mut self) {
        kill_group(self.pid, self.section.as_deref());
        let _ = self.child.kill();
        self.reaped();
    }

    /// Reaps the sandbox, which has ended or was killed, and removes the NCCL files it stated as
    /// its communicators formed: NCCL unlinks them only at a communicator's destroy, which a
    /// sandbox never reaches, as it ends at once whether it was shut down, failed or killed.
    fn reaped(&mut self) {
        let _ = self.child.wait();
        if let Some(section) = &self.section {
            let removed = section.release();
            if !removed.is_empty() {
                tracing::info!(
                    pid = self.pid,
                    files = removed.len(),
                    "removed the NCCL shared memory the shadow sandbox left"
                );
            }
        }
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
    /// A sandbox is starting, as process `pid` once it was spawned (zero before): its setup
    /// runs.
    Spawning { pid: i32 },
    /// Sandbox `pid` is set up and computes its baseline whenever the engine grants it the GPUs
    /// ([`Granting`]); the start's thread holds it until it is ready.
    Baseline { pid: i32 },
    /// A sandbox serves.
    Ready(ChildState),
    /// The engine ends while a sandbox starts: the start's thread kills and reaps it, releases
    /// its NCCL files and closes the slot.
    Closing,
    /// The engine ends: no sandbox starts again, and none is left.
    Closed,
}

/// The engine's handle on its sandbox (module documentation).
pub(crate) struct ShadowSandbox {
    spec: Mutex<ShadowSpec>,
    /// The program each sandbox runs: this process's own image.
    program: PathBuf,
    /// The section of the engine's shared memory file each sandbox states its NCCL files in.
    section: Option<Arc<ChildSection>>,
    slot: Mutex<Slot>,
    changed: Condvar,
    /// The generation whose commit the engine took and whose outcome the sandbox has not been
    /// told yet ([`Self::committing`]): the engine serves it from the commit on, so a
    /// verification waits until the sandbox holds it as its baseline, or knows it rolled back.
    resolving: Mutex<Option<u64>>,
    /// Signalled when `resolving` clears.
    resolved: Condvar,
    /// The engine's grant of the GPUs to a sandbox that computes its baseline.
    granting: Mutex<Granting>,
}

/// The engine's side of the grant ([`ShadowRequest::Grant`], [`ShadowRequest::Hold`]): the
/// GPUs are the baseline's while every scheduler of the engine is idle, or while an update waits
/// for the baseline. Only a sandbox whose baseline is pending is told, on the socket its start's
/// thread lent ([`ShadowSandbox::attach`]); no other frame is written to that socket until the
/// sandbox is ready, so a grant is never interleaved with a request.
#[derive(Default)]
struct Granting {
    /// Whether every scheduler of the engine holds no request (`scheduler::Output::Idle`).
    idle: bool,
    /// Whether an update waits for the baseline ([`ShadowSandbox::ready`]).
    forced: bool,
    /// The socket of the sandbox whose baseline is pending; `None` while none is.
    writer: Option<UnixStream>,
    /// What that sandbox was last told: whether it holds the grant, and whether forced. A
    /// sandbox starts held.
    told: (bool, bool),
}

impl Granting {
    /// Tells the sandbox whose baseline is pending of a change of the grant.
    fn send(&mut self) {
        let grant = self.idle || self.forced;
        let Some(writer) = self.writer.as_mut() else {
            return;
        };
        let told = (grant, grant && self.forced);
        if told == self.told {
            return;
        }
        let frame = match grant {
            true => ShadowRequest::Grant {
                forced: self.forced,
            },
            false => ShadowRequest::Hold,
        };
        match write_frame(writer, &frame) {
            // Only a sandbox whose baseline is pending is told, so a change is logged at most a
            // few times per sandbox.
            Ok(()) => {
                self.told = told;
                tracing::info!(
                    granted = grant,
                    idle = self.idle,
                    forced = self.forced,
                    "the shadow sandbox's baseline grant changed"
                );
            }
            // A sandbox that ended closed its socket, which the start's thread reads too.
            Err(error) => {
                tracing::debug!(error = %format!("{error:#}"), "the shadow sandbox was not told its grant");
                self.writer = None;
            }
        }
    }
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
    /// engine serves meanwhile. `idle` states whether every scheduler of the engine holds no
    /// request now; each change reaches [`Self::serving_idle`].
    pub(crate) fn spawn(
        launch: EngineArgs,
        storage: StorageLaunch,
        serving: GraphOptions,
        idle: bool,
    ) -> Arc<Self> {
        let sandbox = Arc::new(Self {
            spec: Mutex::new(ShadowSpec {
                launch,
                storage,
                serving,
            }),
            // `/proc/self/exe` is this process's image even when its file was replaced on disk.
            program: PathBuf::from("/proc/self/exe"),
            section: ChildSection::of_this_process().map(Arc::new),
            slot: Mutex::new(Slot::Empty),
            changed: Condvar::new(),
            resolving: Mutex::new(None),
            resolved: Condvar::new(),
            granting: Mutex::new(Granting {
                idle,
                ..Granting::default()
            }),
        });
        Self::start(Arc::clone(&sandbox));
        sandbox
    }

    /// Every scheduler of the engine holds no request (`idle`), or one holds a request again: a
    /// sandbox whose baseline is pending is granted the GPUs, or held at its next probe step.
    pub(crate) fn serving_idle(&self, idle: bool) {
        let mut granting = service::lock(&self.granting);
        granting.idle = idle;
        granting.send();
    }

    /// An update waits for the baseline (`forced`), or no longer does: a baseline pending is
    /// granted the GPUs whatever the load while one waits.
    fn force(&self, forced: bool) {
        let mut granting = service::lock(&self.granting);
        granting.forced = forced;
        granting.send();
    }

    /// Lends the grant `writer`, the socket of a sandbox whose baseline is pending, and tells it
    /// the grant as it stands: the sandbox starts held.
    fn attach(&self, writer: UnixStream) {
        let mut granting = service::lock(&self.granting);
        granting.writer = Some(writer);
        granting.told = (false, false);
        granting.send();
    }

    /// Ends the grant's hold on the socket it was lent: the sandbox is ready, or ended.
    fn detach(&self) {
        let mut granting = service::lock(&self.granting);
        granting.writer = None;
        granting.told = (false, false);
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
                let child = match sandbox.spawn_child(&spec) {
                    Ok(child) => child,
                    Err(error) => {
                        tracing::warn!(error = %format!("{error:#}"), "the shadow sandbox did not start");
                        let mut slot = service::lock(&sandbox.slot);
                        *slot = match *slot {
                            Slot::Closing | Slot::Closed => Slot::Closed,
                            _ => Slot::Empty,
                        };
                        sandbox.changed.notify_all();
                        return;
                    }
                };
                {
                    let mut slot = service::lock(&sandbox.slot);
                    if matches!(*slot, Slot::Closing | Slot::Closed) {
                        drop(slot);
                        sandbox.close_started(child);
                        return;
                    }
                    *slot = Slot::Spawning { pid: child.pid };
                }
                sandbox.attend(child);
            });
        if let Err(error) = started {
            tracing::warn!(%error, "the shadow sandbox's start thread did not start");
        }
    }

    /// Follows `child`, a sandbox the start's thread spawned, until it is ready or fails: its
    /// setup within [`COMPILE_TIMEOUT`], then its baseline, which the grant paces
    /// ([`Self::attach`]) and which has no bound of its own while it waits for idle GPUs. An
    /// update that waits for it bounds it ([`Self::ready`]); a sandbox that ends meanwhile closes
    /// its socket, which ends the wait.
    fn attend(&self, mut child: ChildState) {
        let pid = child.pid;
        let loaded = wait_loaded(&mut child).and_then(|loaded| {
            let writer = child
                .ipc
                .try_clone()
                .context("lending the shadow sandbox's socket to its grant")?;
            Ok((loaded, writer))
        });
        let (init_ms, ranks) = {
            let mut slot = service::lock(&self.slot);
            if matches!(*slot, Slot::Closing | Slot::Closed) {
                drop(slot);
                self.close_started(child);
                return;
            }
            match loaded {
                Ok(((init_ms, ranks), writer)) => {
                    tracing::info!(
                        pid,
                        init_ms,
                        ranks,
                        "the shadow sandbox is set up: its baseline computes while no request \
                         runs or waits, or once an update needs it"
                    );
                    *slot = Slot::Baseline { pid };
                    self.changed.notify_all();
                    drop(slot);
                    self.attach(writer);
                    (init_ms, ranks)
                }
                Err(error) => {
                    tracing::warn!(
                        pid,
                        error = %format!("{error:#}"),
                        "the shadow sandbox did not become ready"
                    );
                    child.kill_and_reap();
                    *slot = Slot::Empty;
                    self.changed.notify_all();
                    return;
                }
            }
        };

        let ready = wait_baseline(&mut child, None);
        self.detach();
        let mut slot = service::lock(&self.slot);
        if matches!(*slot, Slot::Closing | Slot::Closed) {
            drop(slot);
            self.close_started(child);
            return;
        }
        match ready {
            Ok((suite_ms, held_ms)) => {
                tracing::info!(
                    pid,
                    init_ms,
                    ranks,
                    suite_ms,
                    held_ms,
                    "the shadow sandbox is ready"
                );
                *slot = Slot::Ready(child);
            }
            Err(error) => {
                tracing::warn!(
                    pid,
                    error = %format!("{error:#}"),
                    "the shadow sandbox did not become ready"
                );
                child.kill_and_reap();
                *slot = Slot::Empty;
            }
        }
        self.changed.notify_all();
    }

    /// Starts a sandbox of `spec` ([`spawn_child`]).
    fn spawn_child(&self, spec: &ShadowSpec) -> Result<ChildState> {
        spawn_child(spec, &self.program, self.section.as_ref())
    }

    /// Ends the sandbox and closes the handle, whatever state the sandbox is in and whoever
    /// else holds the handle: a serving sandbox is shut down, and killed when it does not end at
    /// once; a starting one is killed, and the start's thread, which holds the handle until it
    /// ends, reaps it, waited for within [`CLOSE_BOUND`]. Either way the NCCL files the sandbox
    /// stated are removed once it was reaped ([`ChildState::reaped`]), and no sandbox starts
    /// again.
    ///
    /// The engine's orderly close calls it before it reports `Stopped`: a sandbox left to run
    /// past it is ended by its daemon's stop of the engine's session, by a signal no sandbox
    /// outlives to remove anything, so only the daemon's release of the engine's file would
    /// remove its files then. Dropping the handle closes it too.
    pub(crate) fn close(&self) {
        let mut slot = service::lock(&self.slot);
        match std::mem::replace(&mut *slot, Slot::Closed) {
            Slot::Ready(mut child) => {
                drop(slot);
                self.changed.notify_all();
                let _ = write_frame(&mut child.ipc, &ShadowRequest::Shutdown);
                let _ = child.ipc.shutdown(std::net::Shutdown::Both);
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if matches!(child.child.try_wait(), Ok(Some(_))) {
                        child.reaped();
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                child.kill_and_reap();
            }
            Slot::Spawning { pid } | Slot::Baseline { pid } => {
                *slot = Slot::Closing;
                // The start's thread has not reaped `pid`: it reaps it only once it saw the slot
                // closing.
                kill_group(pid, self.section.as_deref());
                self.changed.notify_all();
                let (slot, _) = self
                    .changed
                    .wait_timeout_while(slot, CLOSE_BOUND, |slot| matches!(slot, Slot::Closing))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if matches!(*slot, Slot::Closing) {
                    tracing::warn!(
                        pid,
                        "the starting shadow sandbox was not reaped in time: its NCCL files are \
                         left to the daemon's release"
                    );
                }
            }
            // A close that timed out leaves the start's thread to finish it.
            Slot::Closing => *slot = Slot::Closing,
            Slot::Empty | Slot::Closed => {}
        }
    }

    /// Ends `child`, a sandbox the start's thread spawned once the handle was closing, and
    /// closes the slot for the close that waits for it ([`Self::close`]).
    fn close_started(&self, mut child: ChildState) {
        child.kill_and_reap();
        *service::lock(&self.slot) = Slot::Closed;
        self.changed.notify_all();
    }

    /// Verifies candidate generation `generation` of graph options `stated` against the serving
    /// generation of `serving` under `bounds` (module documentation): waits for a sandbox that is
    /// starting, or starts one when none runs, then compiles and loads the candidate's modules
    /// within [`COMPILE_TIMEOUT`] and runs its probe suite and comparisons within
    /// `forward_timeout` (at least [`MIN_FORWARD_TIMEOUT`]). The outcome holds the sandbox's
    /// verdict, a refusal among them.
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
        (bounds, forward_timeout): (ShadowBounds, Duration),
    ) -> Result<VerifyOutcome> {
        let forward_timeout = forward_timeout.max(MIN_FORWARD_TIMEOUT);
        // A commit the engine took reaches the sandbox from the operations thread once its job
        // ends, which a preparation that began after it may outrun: the candidate is judged
        // against the generation the engine serves, so the sandbox hears of the commit first.
        self.await_resolution();
        let mut slot = self.ready()?;

        let verified = (|| -> Result<VerifyOutcome> {
            let Slot::Ready(child) = &mut *slot else {
                bail!("the shadow sandbox is not running");
            };
            let request = ShadowRequest::Verify {
                generation,
                stated: Box::new(stated),
                serving: Box::new(serving),
                bounds,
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
                ShadowFrame::Verified(outcome) => Ok(*outcome),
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

    /// Makes the candidate `generation` of graph options `options`, which committed, the
    /// sandbox's baseline, and the options the next sandbox starts from; ends the wait
    /// [`Self::committing`] began for it.
    pub(crate) fn commit(self: &Arc<Self>, generation: u64, options: GraphOptions) {
        service::lock(&self.spec).serving = options.clone();
        let request = ShadowRequest::Commit {
            generation,
            options,
        };
        self.acknowledged(&request, generation);
        self.settled(generation);
    }

    /// Drops the candidate `generation`: its preparation failed, or it was rolled back. Ends the
    /// wait [`Self::committing`] began for it.
    pub(crate) fn discard(self: &Arc<Self>, generation: u64) {
        self.acknowledged(&ShadowRequest::Discard { generation }, generation);
        self.settled(generation);
    }

    /// The engine took the commit of `generation`, whose job ends on the operations thread:
    /// until the sandbox is told its outcome ([`Self::commit`], [`Self::discard`] or
    /// [`Self::settled`]), every verification waits, so none runs against the baseline the
    /// commit replaces.
    pub(crate) fn committing(&self, generation: u64) {
        *service::lock(&self.resolving) = Some(generation);
    }

    /// Ends the wait [`Self::committing`] began for `generation`, whatever its outcome: a
    /// commit or a rollback that failed faults the engine, and nothing waits on it any more.
    pub(crate) fn settled(&self, generation: u64) {
        let mut resolving = service::lock(&self.resolving);
        if *resolving == Some(generation) {
            *resolving = None;
            self.resolved.notify_all();
        }
    }

    /// Waits until no commit the engine took is unknown to the sandbox.
    fn await_resolution(&self) {
        let mut resolving = service::lock(&self.resolving);
        while resolving.is_some() {
            resolving = self
                .resolved
                .wait(resolving)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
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

    /// The slot once a sandbox serves and holds its baseline. The update that asks needs the
    /// baseline now: a sandbox whose baseline waits for idle GPUs is granted them whatever the
    /// load ([`Self::force`]), a starting one is waited for, and one is started when none runs.
    ///
    /// # Errors
    ///
    /// A closed sandbox, one that does not start, or one whose baseline the grant does not bring
    /// within [`COMPILE_TIMEOUT`], which is killed (its start's thread reaps it).
    fn ready(&self) -> Result<std::sync::MutexGuard<'_, Slot>> {
        self.force(true);
        let ready = self.baseline();
        self.force(false);
        ready
    }

    /// The slot once a sandbox holds its baseline ([`Self::ready`]), the grant forced.
    fn baseline(&self) -> Result<std::sync::MutexGuard<'_, Slot>> {
        let mut slot = service::lock(&self.slot);
        let mut granted_at: Option<Instant> = None;
        loop {
            // The sandbox whose baseline is pending; `None` while a sandbox's setup runs.
            let pending = match *slot {
                Slot::Spawning { .. } => None,
                Slot::Baseline { pid } => Some(pid),
                _ => break,
            };
            slot = match pending {
                // The start's thread bounds the setup.
                None => self
                    .changed
                    .wait(slot)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                // The baseline computes under the forced grant from the first time this
                // verification finds it pending.
                Some(pid) => {
                    let since = *granted_at.get_or_insert_with(Instant::now);
                    let left = COMPILE_TIMEOUT.saturating_sub(since.elapsed());
                    if left.is_zero() {
                        // Its socket ends with it, and the start's thread reaps it.
                        kill_group(pid, self.section.as_deref());
                        bail!(
                            "the shadow sandbox did not compute its baseline within {}s of an \
                             update's grant",
                            COMPILE_TIMEOUT.as_secs()
                        );
                    }
                    self.changed
                        .wait_timeout(slot, left)
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .0
                }
            };
        }
        match &*slot {
            Slot::Closing | Slot::Closed => bail!("the shadow sandbox is closed"),
            Slot::Ready(_) => Ok(slot),
            Slot::Empty | Slot::Spawning { .. } | Slot::Baseline { .. } => {
                let spec = service::lock(&self.spec).clone();
                let mut child = self
                    .spawn_child(&spec)
                    .context("starting the shadow sandbox")?;
                // An update waits: the baseline computes at once, under the same bound.
                let ready = wait_loaded(&mut child).and_then(|(init_ms, ranks)| {
                    write_frame(&mut child.ipc, &ShadowRequest::Grant { forced: true })
                        .context("granting the shadow sandbox's baseline")?;
                    let (suite_ms, held_ms) = wait_baseline(&mut child, Some(COMPILE_TIMEOUT))?;
                    Ok((init_ms, ranks, suite_ms, held_ms))
                });
                match ready {
                    Ok((init_ms, ranks, suite_ms, held_ms)) => {
                        tracing::info!(
                            pid = child.pid,
                            init_ms,
                            ranks,
                            suite_ms,
                            held_ms,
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
        self.close();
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

/// Kills the process group the sandbox `pid` leads (`spawn_child`), the sandbox and the compilers
/// it started, unless `pid` names none (zero). The group is stopped first, and `section` states
/// the NCCL files the sandbox holds then: a sandbox killed while NCCL forms one of its
/// communicators holds files it never stated, which the reaper's release then removes too.
fn kill_group(pid: i32, section: Option<&ChildSection>) {
    if pid <= 0 {
        return;
    }
    // SAFETY: `pid` leads the sandbox's process group, which its reaper has not reaped yet.
    unsafe { libc::kill(-pid, libc::SIGSTOP) };
    if let Some(section) = section
        && let Err(error) = section.state_held_by(pid)
    {
        tracing::warn!(pid, %error, "the NCCL files the shadow sandbox holds were not stated");
    }
    // SAFETY: as above; a stopped process is killed all the same.
    unsafe { libc::kill(-pid, libc::SIGKILL) };
}

/// Waits for a started sandbox's `Loaded`, within [`COMPILE_TIMEOUT`]: the sandbox's ranks
/// loaded and opened. Returns its setup's time and its ranks.
fn wait_loaded(child: &mut ChildState) -> Result<(u64, usize)> {
    match read_frame_within(&mut child.ipc, COMPILE_TIMEOUT) {
        Ok(ShadowFrame::Loaded { init_ms, ranks }) => Ok((init_ms, ranks)),
        Ok(ShadowFrame::Failed { reason, .. }) => bail!(
            "the shadow sandbox did not start: {reason}{}",
            child.stderr_tail()
        ),
        Ok(other) => bail!("the shadow sandbox started with {other:?}"),
        Err(error) => bail!(
            "the shadow sandbox was not set up within {}s: {error:#}{}",
            COMPILE_TIMEOUT.as_secs(),
            child.stderr_tail()
        ),
    }
}

/// Waits for a set-up sandbox's `Ready`, its baseline computed, within `timeout`, or for as long
/// as it runs without one. Returns the time its suite computed and the time it stood held.
fn wait_baseline(child: &mut ChildState, timeout: Option<Duration>) -> Result<(u64, u64)> {
    let read = match timeout {
        Some(timeout) => read_frame_within(&mut child.ipc, timeout),
        None => read_frame(&mut child.ipc),
    };
    match read {
        Ok(ShadowFrame::Ready { suite_ms, held_ms }) => Ok((suite_ms, held_ms)),
        Ok(ShadowFrame::Failed { reason, .. }) => bail!(
            "the shadow sandbox's baseline failed: {reason}{}",
            child.stderr_tail()
        ),
        Ok(other) => bail!("the shadow sandbox answered its baseline with {other:?}"),
        Err(error) => bail!(
            "the shadow sandbox did not compute its baseline: {error:#}{}",
            child.stderr_tail()
        ),
    }
}

/// Starts the sandbox of `spec` as `PROGRAM engine --shadow-worker SPEC --shadow-ipc IPC
/// --lifeline LIFELINE`, `program` being the engine's own image, as the leader of a process group
/// of its own, so killing the group ends the compilers it started too. Its lifeline is a pipe
/// whose write end this process keeps: the sandbox ends once this process does, however it ends.
/// It states its NCCL files in `section` ([`ChildSection`]), which it inherits.
fn spawn_child(
    spec: &ShadowSpec,
    program: &Path,
    section: Option<&Arc<ChildSection>>,
) -> Result<ChildState> {
    let encoded = service::msgpack::encode(spec).context("encoding the sandbox's specification")?;
    let spec_file = sealed_file(&encoded).context("writing the sandbox's specification")?;
    let (ipc, theirs) = UnixStream::pair().context("making the sandbox's socket pair")?;

    let service::Lifeline {
        read: lifeline_read,
        write: lifeline_write,
    } = service::Lifeline::new().context("making the sandbox's lifeline")?;

    let inherited = [
        spec_file.as_raw_fd(),
        theirs.as_raw_fd(),
        lifeline_read.as_raw_fd(),
    ];
    let mut command = Command::new(program);
    if let Some(section) = section {
        section.inherit(&mut command);
    }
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
        section: section.cloned(),
    })
}

/// A sealed anonymous memory file holding `bytes`, positioned at its start.
fn sealed_file(bytes: &[u8]) -> Result<OwnedFd> {
    service::sealed_memfd(c"evoserve-shadow-spec", bytes).context("creating sealed shadow spec")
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
/// `[rows, vocabulary]` row-major; and, in a suite that verifies drafts
/// ([`ProbePlan::speculates`]), each slot's next inputs after the step, in the order of the
/// step's slots: the token the slot reads next and the drafts the proposer wrote after it
/// ([`StepRunner::probe_futures`]). Those are what the slot's next step reads, a verification
/// its drafts included, so a candidate's run is forced onto the baseline's ([`run_steps`]).
#[derive(Clone, Default)]
struct StepOutputs {
    rows: usize,
    chosen: Vec<u32>,
    logits: Vec<f32>,
    futures: Vec<Vec<u32>>,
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

/// The tokens the probe suite's prompts read: the passages as the checkpoint's tokenizer encodes
/// them, or a deterministic formula over the vocabulary when the checkpoint holds no tokenizer
/// its vocabulary covers ([`tokenize_probe_passages`]).
#[derive(Clone, Debug)]
enum ProbeText {
    /// One token stream per passage.
    Passages(Vec<Vec<u32>>),
    /// `1 + (position · 131 + seed) mod (vocabulary − 1)`, a seed per slot.
    Formula { vocabulary: u32 },
}

impl ProbeText {
    /// The token slot `slot` reads at `position` of its prompt: slot `s` reads passage
    /// `(s − 1) mod n` and then the others in turn, cycling, so the slots' prompts differ and any
    /// prompt length is covered.
    fn token(&self, slot: u32, position: u32) -> i32 {
        match self {
            Self::Passages(passages) => {
                let count = passages.len();
                let first = (slot as usize).saturating_sub(1) % count;
                let total: usize = passages.iter().map(Vec::len).sum();
                let mut at = position as usize % total.max(1);
                for passage in passages.iter().cycle().skip(first).take(count) {
                    if at < passage.len() {
                        return passage[at] as i32;
                    }
                    at -= passage.len();
                }
                0
            }
            Self::Formula { vocabulary } => {
                let modulus = vocabulary.saturating_sub(1).max(1);
                let seed = 17 + slot.saturating_sub(1) * 992;
                (1 + position.wrapping_mul(131).wrapping_add(seed) % modulus) as i32
            }
        }
    }
}

/// The probe suite's prompt tokens for a model of `vocabulary` tokens: the passages encoded with
/// `checkpoint`'s `tokenizer.json`, or the formula when the checkpoint holds none, it does not
/// load or encode, a token it encodes lies past the vocabulary, or the vocabulary is a mock's
/// (below [`PASSAGE_VOCABULARY`]).
fn tokenize_probe_passages(checkpoint: &Path, vocabulary: u32) -> ProbeText {
    let formula = ProbeText::Formula { vocabulary };
    if vocabulary < PASSAGE_VOCABULARY {
        return formula;
    }
    let path = checkpoint.join("tokenizer.json");
    if !path.is_file() {
        tracing::info!(
            checkpoint = %checkpoint.display(),
            "the shadow sandbox's probe prompts are the formula's tokens: the checkpoint holds no \
             tokenizer.json"
        );
        return formula;
    }
    let encoded = tokenizers::Tokenizer::from_file(&path)
        .map_err(|error| format!("loading {}: {error}", path.display()))
        .and_then(|tokenizer| {
            PASSAGES
                .iter()
                .map(|passage| {
                    tokenizer
                        .encode(*passage, false)
                        .map(|encoding| encoding.get_ids().to_vec())
                        .map_err(|error| format!("encoding a passage: {error}"))
                })
                .collect::<std::result::Result<Vec<Vec<u32>>, String>>()
        })
        .and_then(
            |passages| match passages.iter().flatten().find(|&&id| id >= vocabulary) {
                Some(id) => Err(format!(
                    "token {id} lies past the vocabulary of {vocabulary}"
                )),
                None if passages.iter().any(Vec::is_empty) => {
                    Err("a passage encodes to no token".into())
                }
                None => Ok(passages),
            },
        );
    match encoded {
        Ok(passages) => {
            let all: Vec<u32> = passages.iter().flatten().copied().collect();
            let digest = all.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &id| {
                (hash ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3)
            });
            tracing::info!(
                tokens = all.len(),
                passages = ?passages.iter().map(Vec::len).collect::<Vec<_>>(),
                head = ?&all[..all.len().min(8)],
                tail = ?&all[all.len().saturating_sub(8)..],
                digest = format!("{digest:016x}"),
                "the shadow sandbox's probe prompts read the passages as the checkpoint's \
                 tokenizer encodes them"
            );
            ProbeText::Passages(passages)
        }
        Err(reason) => {
            tracing::warn!(
                checkpoint = %checkpoint.display(),
                %reason,
                "the shadow sandbox's probe prompts are the formula's tokens"
            );
            formula
        }
    }
}

/// The probe suite every rank runs (module documentation): its slots, the pages each takes, its
/// buckets and its steps, fixed at the sandbox's start.
struct ProbePlan {
    slots: u32,
    pages: u32,
    buckets: Vec<Bucket>,
    steps: Vec<ProbeStep>,
}

impl ProbePlan {
    /// Whether the suite verifies drafts: a verification reads the drafts the proposer wrote
    /// after its slot's step before, so every step's next inputs are kept and compared
    /// ([`StepOutputs::futures`]).
    fn speculates(&self) -> bool {
        self.buckets.iter().any(|bucket| bucket.stride() > 1)
    }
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
    /// Whether this rank's worker-group communicator holds symmetric buffer support, checked before
    /// adopting another symmetric TP rank's profile pass.
    symmetric: bool,
    /// The baseline's outputs; `None` for a rank that computes no logits (a pipeline stage
    /// before the last, a dedicated expert rank).
    baseline: Option<SuiteOutputs>,
}

/// How a candidate's probe steps compare with the baseline's, over every logits row of every
/// step and every rank that computes logits ([`ProbeMetrics::of`]). The distributions are the
/// softmax of each row's logits; a row's choice is its most likely token.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProbeMetrics {
    /// The largest difference of any logit from the baseline's, over the baseline step's largest
    /// magnitude: `NaN` when a logit is not finite or the suites differ in their steps.
    pub(crate) l_inf: f64,
    /// The mean and largest Jensen–Shannon divergence of a row's distributions, in nats.
    pub(crate) js_mean: f64,
    pub(crate) js_max: f64,
    /// The mean L1 distance of a row's distributions.
    pub(crate) l1_mean: f64,
    /// The median, 95th percentile and largest change of the log-probability of the baseline's
    /// choice.
    pub(crate) top1_dlogp_p50: f64,
    pub(crate) top1_dlogp_p95: f64,
    pub(crate) top1_dlogp_max: f64,
    /// The share of rows whose choice is the baseline's or a near tie with it.
    pub(crate) near_tie_pass: f64,
    /// The rows compared, and those whose choice differs from the baseline's.
    pub(crate) rows: usize,
    pub(crate) flips: usize,
    /// The draft tokens the proposer wrote otherwise than the baseline's after a step, on steps
    /// that chose every token alike. The next verification of the slot reads the baseline's
    /// drafts all the same ([`run_steps`]), so a proposer's difference is counted here and never
    /// reaches the logits compared.
    pub(crate) draft_mismatches: usize,
    /// The step whose logits differed most, `(index, label, difference)`.
    pub(crate) worst_step: Option<(usize, String, f64)>,
}

/// One logits row's comparison ([`row_metrics`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct RowMetrics {
    js: f64,
    l1: f64,
    top1_dlogp: f64,
    flipped: bool,
    near_tie: bool,
}

/// The comparison of `next`, a candidate's logits row, with `kept`, the baseline's, of the same
/// length: their softmax distributions' Jensen–Shannon divergence and L1 distance, the change of
/// the log-probability of the baseline's choice, and whether the candidate chose otherwise and,
/// if so, whether at a near tie: each side's choice among the other's [`AGREEMENT_TOP`] most
/// likely tokens, and its log-probability within `near_tie` nats of the other's on both sides.
/// `None` when either row holds a value that is not finite.
fn row_metrics(kept: &[f32], next: &[f32], near_tie: f64) -> Option<RowMetrics> {
    let log_softmax = |row: &[f32]| -> Option<Vec<f64>> {
        let largest = row
            .iter()
            .map(|&value| f64::from(value))
            .try_fold(f64::NEG_INFINITY, |held, value| {
                value.is_finite().then(|| held.max(value))
            })?;
        let sum: f64 = row
            .iter()
            .map(|&value| (f64::from(value) - largest).exp())
            .sum();
        let offset = largest + sum.ln();
        Some(row.iter().map(|&value| f64::from(value) - offset).collect())
    };
    let (lp, lq) = (log_softmax(kept)?, log_softmax(next)?);

    let (mut js, mut l1) = (0.0_f64, 0.0_f64);
    for (&a, &b) in lp.iter().zip(&lq) {
        let (p, q) = (a.exp(), b.exp());
        let m = 0.5 * (p + q);
        if m > 0.0 {
            let lm = m.ln();
            if p > 0.0 {
                js += 0.5 * p * (a - lm);
            }
            if q > 0.0 {
                js += 0.5 * q * (b - lm);
            }
        }
        l1 += (p - q).abs();
    }

    let argmax = |row: &[f64]| {
        row.iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |held, (index, &value)| {
                if value > held.1 { (index, value) } else { held }
            })
            .0
    };
    let (chose, chooses) = (argmax(&lp), argmax(&lq));
    let flipped = chose != chooses;
    let near_tie = !flipped || {
        let among =
            |row: &[f32], token: usize| top_tokens(row, AGREEMENT_TOP).contains(&(token as u32));
        among(next, chose)
            && among(kept, chooses)
            && lp[chose] - lp[chooses] <= near_tie
            && lq[chooses] - lq[chose] <= near_tie
    };
    Some(RowMetrics {
        js: js.max(0.0),
        l1,
        top1_dlogp: (lq[chose] - lp[chose]).abs(),
        flipped,
        near_tie,
    })
}

impl ProbeMetrics {
    /// The metrics of `outputs`, a candidate's suites on every rank, against `baselines`, of
    /// `plan`'s steps, with `near_tie` the near-tie bound in nats.
    fn of(
        plan: &ProbePlan,
        baselines: &[Option<&SuiteOutputs>],
        outputs: &[Option<SuiteOutputs>],
        near_tie: f64,
    ) -> Self {
        let mut metrics = Self::default();
        let (mut js, mut l1, mut dlogp) = (Vec::new(), Vec::new(), Vec::new());
        let mut near = 0_usize;

        for (baseline, outputs) in baselines.iter().zip(outputs) {
            let (Some(baseline), Some(outputs)) = (baseline, outputs) else {
                continue;
            };
            if baseline.steps.len() != outputs.steps.len() {
                metrics.l_inf = f64::NAN;
                metrics.worst_step = Some((0, "the suite".into(), f64::NAN));
                continue;
            }
            for (index, (kept, next)) in baseline.steps.iter().zip(&outputs.steps).enumerate() {
                let difference = relative_diff(&kept.logits, &next.logits);
                metrics.l_inf = combine(metrics.l_inf, difference);
                let worse = match &metrics.worst_step {
                    None => true,
                    Some((_, _, held)) if held.is_nan() => false,
                    Some((_, _, held)) => difference.is_nan() || difference > *held,
                };
                if worse {
                    let label = plan.steps.get(index).map_or("", |step| step.label.as_str());
                    metrics.worst_step = Some((index, label.to_owned(), difference));
                }

                let width = kept.logits.len() / kept.rows.max(1);
                if width == 0 || next.logits.len() != kept.logits.len() {
                    continue;
                }
                for (kept_row, next_row) in kept
                    .logits
                    .chunks_exact(width)
                    .zip(next.logits.chunks_exact(width))
                {
                    let Some(row) = row_metrics(kept_row, next_row, near_tie) else {
                        metrics.l_inf = f64::NAN;
                        continue;
                    };
                    js.push(row.js);
                    l1.push(row.l1);
                    dlogp.push(row.top1_dlogp);
                    metrics.flips += usize::from(row.flipped);
                    near += usize::from(row.near_tie);
                }

                // A slot's next inputs past the first are the drafts its proposer wrote.
                if kept.chosen == next.chosen {
                    metrics.draft_mismatches += kept
                        .futures
                        .iter()
                        .zip(&next.futures)
                        .map(|(kept, next)| {
                            kept.iter()
                                .zip(next)
                                .skip(1)
                                .filter(|(kept, next)| kept != next)
                                .count()
                        })
                        .sum::<usize>();
                }
            }
        }

        metrics.rows = js.len();
        if metrics.rows > 0 {
            let count = metrics.rows as f64;
            metrics.js_mean = js.iter().sum::<f64>() / count;
            metrics.js_max = js.iter().copied().fold(0.0, f64::max);
            metrics.l1_mean = l1.iter().sum::<f64>() / count;
            dlogp.sort_by(f64::total_cmp);
            let at = |share: f64| dlogp[((dlogp.len() - 1) as f64 * share).ceil() as usize];
            metrics.top1_dlogp_p50 = at(0.5);
            metrics.top1_dlogp_p95 = at(0.95);
            metrics.top1_dlogp_max = dlogp[dlogp.len() - 1];
            metrics.near_tie_pass = near as f64 / count;
        } else {
            metrics.near_tie_pass = 1.0;
        }
        metrics
    }
}

/// What a per-operator comparison of a candidate's changed functions found, on the probe step
/// whose logits differed most ([`Session::compare_operators`]): its calls, the largest
/// difference among them and the function that differed most; or why it could not run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct OperatorCheck {
    pub(crate) step: String,
    pub(crate) changed: Vec<String>,
    pub(crate) calls: usize,
    pub(crate) largest: f64,
    pub(crate) worst: Option<String>,
    pub(crate) refused: Option<String>,
}

/// The sandbox's verdict on a candidate ([`judge`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Verdict {
    /// Its logits lie within the strict bound.
    Strict,
    /// Its logits lie past the strict bound and within the ceiling, its distributions and its
    /// operators within theirs.
    Distribution,
    /// Refused, with the bounds it failed.
    Refused(String),
}

/// A verdict, and whether a refusal is marginal: only past the logit ceiling or the operator
/// bound, by at most a quarter, with every distribution bound met, which a clean re-run of the
/// suite may settle the other way when the device's accumulation order is not deterministic.
#[derive(Clone, Debug, PartialEq)]
struct Judgement {
    verdict: Verdict,
    marginal: bool,
}

/// The factor past the logit ceiling or the operator bound within which a refusal with sound
/// distributions is marginal ([`Judgement::marginal`]).
const MARGINAL: f64 = 1.25;

/// Judges `metrics` and `operator` under `bounds` (`worker_config.shadow`): a logit that is not
/// finite refuses at once; a largest relative logit difference within the strict bound passes;
/// one within the ceiling passes only when every distribution bound holds, every differing
/// choice is a near tie and the per-operator comparison passes. The per-operator comparison is
/// required of a candidate of the serving modules with other kernel sources (`kernels_only`),
/// where every changed call has a reference; for a candidate of other modules it gates only when
/// it ran.
fn judge(
    metrics: &ProbeMetrics,
    operator: Option<&OperatorCheck>,
    bounds: &ShadowBounds,
    kernels_only: bool,
) -> Judgement {
    if !metrics.l_inf.is_finite() {
        return Judgement {
            verdict: Verdict::Refused(
                "a probe logit is not finite, or the suites differ in their steps".into(),
            ),
            marginal: false,
        };
    }
    if metrics.l_inf <= bounds.strict_tolerance {
        return Judgement {
            verdict: Verdict::Strict,
            marginal: false,
        };
    }

    let mut failed = Vec::new();
    let mut marginal = true;
    if metrics.l_inf > bounds.logit_ceiling {
        failed.push(format!(
            "relative logit difference {:.4} past the ceiling {}",
            metrics.l_inf, bounds.logit_ceiling
        ));
        marginal &= metrics.l_inf <= bounds.logit_ceiling * MARGINAL;
    }
    let distribution = [
        ("js_max", metrics.js_max, bounds.js_max),
        ("l1_mean", metrics.l1_mean, bounds.l1_mean),
        (
            "top1_dlogp_p95",
            metrics.top1_dlogp_p95,
            bounds.top1_dlogp_p95,
        ),
    ];
    for (name, value, bound) in distribution {
        // A value that is not a number is past every bound.
        if value.is_nan() || value > bound {
            failed.push(format!("{name} {value:.5} past {bound}"));
            marginal = false;
        }
    }
    if metrics.near_tie_pass < 1.0 {
        let departed = ((1.0 - metrics.near_tie_pass) * metrics.rows as f64).round() as usize;
        failed.push(format!(
            "{departed} of {} rows chose otherwise beyond a near tie of {} nats",
            metrics.rows, bounds.near_tie
        ));
        marginal = false;
    }
    match operator {
        Some(OperatorCheck {
            refused: Some(reason),
            ..
        }) if kernels_only => {
            failed.push(format!("the per-operator comparison was refused: {reason}"));
            marginal = false;
        }
        Some(check)
            if check.refused.is_none()
                && (check.largest.is_nan() || check.largest > bounds.operator_tolerance) =>
        {
            failed.push(format!(
                "operator {} differs by {:.4} past {}",
                check.worst.as_deref().unwrap_or("unknown"),
                check.largest,
                bounds.operator_tolerance
            ));
            marginal &= check.largest <= bounds.operator_tolerance * MARGINAL;
        }
        None if kernels_only => {
            failed.push("no per-operator comparison of the changed functions ran".into());
            marginal = false;
        }
        _ => {}
    }

    match failed.is_empty() {
        true => Judgement {
            verdict: Verdict::Distribution,
            marginal: false,
        },
        false => Judgement {
            verdict: Verdict::Refused(failed.join("; ")),
            marginal,
        },
    }
}

/// Profile output published by rank 0 of a symmetric local TP group during [`Session::remodeled`]
/// so peer ranks skip redundant meta-model loading and probe profiling.
#[derive(Clone)]
struct SharedShadowProfile {
    symmetric: bool,
    profile: ShadowProfile,
    keys: Keys,
}

/// Combines per-rank preparation results in rank order, escalating to `poisoned: true` if any rank
/// failed with a poisoned context even when an earlier rank failed cleanly.
fn collect_rank_results<T>(
    results: Vec<std::result::Result<T, Failure>>,
) -> std::result::Result<Vec<T>, Failure> {
    let mut values = Vec::with_capacity(results.len());
    let mut first_failure: Option<Failure> = None;
    for outcome in results {
        match outcome {
            Ok(value) => values.push(value),
            Err(failure) => match &mut first_failure {
                None => first_failure = Some(failure),
                Some(existing) if !existing.poisoned && failure.poisoned => {
                    *existing = failure;
                }
                Some(_) => {}
            },
        }
    }
    match first_failure {
        Some(failure) => Err(failure),
        None => Ok(values),
    }
}

/// [`Session::remodeled`] on one rank.
fn remodel_rank(
    compiler: &crate::modules::kernels::Compiler,
    buckets: &[Bucket],
    rank: &ShadowRank,
    generation: u64,
    (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    profile_role: ProfileRole<SharedShadowProfile>,
) -> std::result::Result<Candidate, Failure> {
    let target = target(&rank.model_runner, stated);
    let aimed = rank
        .model_runner
        .aimed(&target)
        .map_err(|error| Failure::clean(format!("aiming the rank: {error:#}")))?;
    let experts = aimed.experts();
    let unserved =
        Arc::new(crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)));

    let adopted = match &profile_role {
        ProfileRole::Follower(share) => {
            let shared = share
                .wait()
                .map_err(|reason| Failure::clean(format!("rank 0 profile failed: {reason}")))?;
            (shared.symmetric == rank.symmetric).then_some(shared)
        }
        ProfileRole::Lead(_) | ProfileRole::Solo => None,
    };
    let lead_guard = match profile_role {
        ProfileRole::Lead(share) => Some(LeadGuard::new(share)),
        ProfileRole::Follower(_) | ProfileRole::Solo => None,
    };

    let (profile, keys) = if let Some(shared) = adopted {
        (shared.profile, shared.keys)
    } else {
        // The kernels the model's opening launches are keyed by the candidate's sources.
        let profiled = (|| -> std::result::Result<(ShadowProfile, Keys), Failure> {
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

            let width = stated.num_draft_tokens.saturating_add(1);
            let profile = rank
                .runner
                .profile_shadow_model(&meta, &unserved, buckets, width)
                .map_err(|error| Failure::clean(format!("profiling the candidate: {error}")))?;
            let mut keys = profile.keys.clone();
            keys.extend(open_keys);
            Ok((profile, keys))
        })();
        match profiled {
            Ok((profile, keys)) => {
                if let Some(guard) = lead_guard {
                    guard.complete(SharedShadowProfile {
                        symmetric: rank.symmetric,
                        profile: profile.clone(),
                        keys: keys.clone(),
                    });
                }
                (profile, keys)
            }
            Err(failure) => {
                if let Some(guard) = lead_guard {
                    guard.fail(failure.reason.clone());
                }
                return Err(failure);
            }
        }
    };

    let wanted = crate::modules::kernels::module_keys(&keys)
        .map_err(|error| Failure::clean(format!("reading the candidate's keys: {error:#}")))?;
    let missing: BTreeSet<compile::Key> = wanted
        .iter()
        .filter(|key| rank.kernels.module(key).is_none())
        .cloned()
        .collect();
    let loaded = compile_and_load(compiler, rank.device, &missing)?;
    // The candidate's model launches exactly what its opening and its profile reached: it holds
    // no other module of the serving generation, so a commit leaves those to the release of
    // unused modules.
    let unreached: Vec<compile::Key> = rank
        .kernels
        .module_keys()
        .filter(|key| !wanted.contains(*key))
        .cloned()
        .collect();
    let kernels = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources))
            .without_modules(&unreached)
            .with_modules(loaded),
    );

    let model = load_model_weights(
        &aimed,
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
            (Some(region.lease()), Some((region, bytes)))
        }
    };
    let width = stated.num_draft_tokens.saturating_add(1);
    let runner = rank
        .runner
        .remodel_shadow(
            &model,
            Arc::clone(&kernels),
            (range, profile.inputs.max(1024 * 1024)),
            &profile.profiles,
            width,
        )
        .map_err(|error| Failure::poisoned(format!("opening the candidate's runner: {error}")))?;

    let changed = changed_paths(&rank.keys, &keys);
    Ok(Candidate {
        kernels,
        keys,
        changed,
        replacement: Some((model, *runner, region)),
    })
}

/// A candidate of another model on a rank: its model, the runner over it, and the region the
/// runner computes in when the rank's own is too small for it.
type Replacement = (Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>);

/// What a candidate makes of one rank: its generation, the kernels its probe steps launch, the
/// functions it changes, and for a candidate of another model the model, its runner and the
/// region that runner computes in when it outgrew the rank's.
struct Candidate {
    kernels: Arc<ops::Generation>,
    keys: Keys,
    changed: Vec<String>,
    replacement: Option<Replacement>,
}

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
#[derive(Debug)]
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
/// specification, sets up ([`Session::load`], then `Loaded`), computes its baseline under the
/// engine's grant ([`Session::compute_baseline`], then `Ready`) and serves the engine's requests
/// until the engine shuts it down or is gone.
///
/// # Errors
///
/// A specification that cannot be read, a setup or a baseline that fails (reported to the engine
/// first), or a frame that cannot be written.
pub(crate) fn run_shadow_worker(spec: RawFd, ipc: RawFd) -> Result<()> {
    // The socket is the engine's way to see this process end: no process this one starts (a
    // compile job) inherits it, so it closes with this process.
    // SAFETY: fcntl takes integers only; the descriptor is this process's.
    unsafe { libc::fcntl(ipc, libc::F_SETFD, libc::FD_CLOEXEC) };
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
    let grant = Arc::new(Grant::new(QUIET_FLOOR));
    let requests = listen(&ipc, &grant)?;
    let mut session = match Session::load(&spec) {
        Ok(session) => session,
        Err(error) => {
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
    // The ranks stated their files as their groups formed; a communicator the start formed since
    // (a package's, for an expert union's transport) is stated with them now. The sandbox never
    // destroys a communicator: it ends at once, and its engine, or the engine's daemon, removes
    // what it stated once it was reaped (`ChildState::reaped`).
    crate::process::state_shared_memory();
    write_frame(
        &mut ipc,
        &ShadowFrame::Loaded {
            init_ms: began.elapsed().as_millis() as u64,
            ranks: session.ranks.len(),
        },
    )?;

    // The baseline computes its probe steps under the engine's grant.
    match session.compute_baseline(&grant) {
        Ok((suite, held)) => write_frame(
            &mut ipc,
            &ShadowFrame::Ready {
                suite_ms: suite.as_millis() as u64,
                held_ms: held.as_millis() as u64,
            },
        )?,
        Err(error) => {
            let _ = write_frame(
                &mut ipc,
                &ShadowFrame::Failed {
                    reason: format!("{error:#}"),
                    poisoned: true,
                },
            );
            return Err(error);
        }
    }

    loop {
        let Ok(request) = requests.recv() else {
            // The engine closed its end: it ends, and the sandbox with it.
            return Ok(());
        };
        let failed = match request {
            // The reader applies the grant itself (`listen`); a ready sandbox needs none.
            ShadowRequest::Grant { .. } | ShadowRequest::Hold => None,
            ShadowRequest::Verify {
                generation,
                stated,
                serving,
                bounds,
            } => match session.verify(generation, (&stated, &serving), &bounds, &mut ipc) {
                Ok(outcome) => {
                    write_frame(&mut ipc, &ShadowFrame::Verified(Box::new(outcome)))?;
                    None
                }
                Err(failure) => Some(failure),
            },
            ShadowRequest::Commit { generation, .. } => match session.commit(generation) {
                Ok(()) => {
                    write_frame(&mut ipc, &ShadowFrame::Ack)?;
                    None
                }
                Err(failure) => Some(failure),
            },
            ShadowRequest::Discard { generation } => {
                session.discard(generation);
                write_frame(&mut ipc, &ShadowFrame::Ack)?;
                None
            }
            ShadowRequest::Shutdown => {
                let _ = std::io::stderr().flush();
                // SAFETY: ends the process at once: its device contexts and the read-only
                // mappings go with it, with no destructor waiting on a device.
                unsafe { libc::_exit(0) };
            }
        };
        if let Some(Failure { reason, poisoned }) = failed {
            let _ = write_frame(&mut ipc, &ShadowFrame::Failed { reason, poisoned });
            if poisoned {
                let _ = std::io::stderr().flush();
                // SAFETY: as above: a context that faulted serves nothing more.
                unsafe { libc::_exit(1) };
            }
        }
    }
}

/// Reads the engine's requests from `ipc` on a thread of its own, so a grant reaches a baseline
/// suite while it computes: `Grant` and `Hold` set `grant`, and every other request is passed on
/// in order. The engine's end of the socket closing ends `grant`, which ends a suite held at a
/// probe step, and the channel.
///
/// # Errors
///
/// A socket that cannot be shared with the thread, or a thread that does not start.
fn listen(
    ipc: &UnixStream,
    grant: &Arc<Grant>,
) -> Result<std::sync::mpsc::Receiver<ShadowRequest>> {
    let mut reader = ipc
        .try_clone()
        .context("sharing the sandbox's socket with its reader")?;
    let grant = Arc::clone(grant);
    let (sender, requests) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("shadow-requests".to_owned())
        .spawn(move || {
            loop {
                match read_frame::<ShadowRequest>(&mut reader) {
                    Ok(ShadowRequest::Grant { forced }) => grant.set(true, forced),
                    Ok(ShadowRequest::Hold) => grant.set(false, false),
                    Ok(request) => {
                        if sender.send(request).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            grant.end();
        })
        .context("starting the sandbox's reader")?;
    Ok(requests)
}

/// The shortest time the engine must have stayed idle before a baseline suite passes a point
/// unforced ([`Grant`]), whatever its measured probe steps: the bound before the suite has
/// measured any step (its start and first step), and the least wait between one client's
/// consecutive requests, whose scheduler goes idle for a round trip between them.
const QUIET_FLOOR: Duration = Duration::from_millis(250);

/// How many of the suite's longest measured probe steps the engine must have stayed idle before
/// a baseline suite passes a point unforced ([`Grant`]): a step a request interrupts runs to its
/// end time-sliced against the serving engine without MPS, about ten times as long as idle (about
/// one second against 45-150 ms for a TP4 suite).
const QUIET_STEPS: u32 = 10;

/// The engine's grant of the GPUs to the sandbox's baseline suite, as the sandbox holds it: set
/// by the engine's `Grant` and `Hold` ([`listen`]), and passed by every rank before each point of
/// a baseline suite ([`Granted`]): its start, then each probe step.
///
/// A hold stops the suite before its next point, but a step it interrupts runs to its end under
/// load, time-sliced against the serving engine. So an unforced grant passes a point only once
/// the engine has stayed idle for the quiet period ([`GrantState::quiet`]): [`QUIET_STEPS`] times
/// the longest probe step the suite measured, at least [`QUIET_FLOOR`]; an idle spell that has
/// lasted that long is long compared with the step a request arriving now would overlap. A grant
/// an update forces passes at once.
///
/// Every rank computes the same steps, whose collectives meet across the ranks, so whether a
/// point is passed is decided once for all of them: the first rank to reach a point passes it
/// only under the grant, and every rank that reaches it later passes it whatever the grant is
/// by then. A hold therefore stops every rank before the same step, never one rank inside a
/// collective the others do not join.
struct Grant {
    state: Mutex<GrantState>,
    changed: Condvar,
}

/// What [`Grant`] guards.
struct GrantState {
    /// Since when the engine has granted the GPUs, idle; `None` while it holds them.
    granted_since: Option<Instant>,
    /// Whether an update forced the grant.
    forced: bool,
    /// Whether the engine closed its socket: it ended, and no grant comes any more.
    ended: bool,
    /// The last point of the running suite the ranks were let compute: 0 its start, `i + 1` its
    /// step `i`.
    opened: Option<usize>,
    /// When the running suite stopped at a point, held.
    stopped: Option<Instant>,
    /// How long the running suite stood held.
    held: Duration,
    /// The longest probe step a rank of the suite measured.
    longest: Duration,
    /// The least quiet period ([`QUIET_FLOOR`]).
    floor: Duration,
}

impl GrantState {
    /// How long the engine must have stayed idle before an unforced grant passes a point.
    fn quiet(&self) -> Duration {
        self.floor.max(self.longest * QUIET_STEPS)
    }
}

impl Grant {
    /// A held grant whose quiet period is at least `floor`.
    fn new(floor: Duration) -> Self {
        Self {
            state: Mutex::new(GrantState {
                granted_since: None,
                forced: false,
                ended: false,
                opened: None,
                stopped: None,
                held: Duration::ZERO,
                longest: Duration::ZERO,
                floor,
            }),
            changed: Condvar::new(),
        }
    }

    /// The engine grants the GPUs (`granted`, an update's grant when `forced`) or holds them. A
    /// grant that continues keeps the time it began.
    fn set(&self, granted: bool, forced: bool) {
        let mut state = service::lock(&self.state);
        state.granted_since = match granted {
            true => Some(state.granted_since.unwrap_or_else(Instant::now)),
            false => None,
        };
        state.forced = granted && forced;
        drop(state);
        self.changed.notify_all();
    }

    /// The engine ended.
    fn end(&self) {
        service::lock(&self.state).ended = true;
        self.changed.notify_all();
    }

    /// Begins a suite: none of its points is passed, and it stood held for no time.
    fn begin(&self) {
        let mut state = service::lock(&self.state);
        state.opened = None;
        state.stopped = None;
        state.held = Duration::ZERO;
    }

    /// How long the running suite, or the last one, stood held.
    fn held(&self) -> Duration {
        service::lock(&self.state).held
    }

    /// A rank computed a probe step in `elapsed`.
    fn measured(&self, elapsed: Duration) {
        let mut state = service::lock(&self.state);
        state.longest = state.longest.max(elapsed);
    }

    /// Passes `point` of the running suite: at once when another rank passed it or an update
    /// forced the grant, else once the engine has granted the GPUs for the quiet period.
    ///
    /// # Errors
    ///
    /// The engine ended while the suite was held.
    fn pass(&self, point: usize) -> Result<()> {
        let mut state = service::lock(&self.state);
        loop {
            if state.opened.is_some_and(|opened| opened >= point) {
                return Ok(());
            }
            let left = match state.granted_since {
                Some(_) if state.forced => Duration::ZERO,
                Some(since) => state.quiet().saturating_sub(since.elapsed()),
                None => Duration::MAX,
            };
            if left.is_zero() {
                if let Some(stopped) = state.stopped.take() {
                    state.held += stopped.elapsed();
                }
                state.opened = Some(point);
                return Ok(());
            }
            if state.ended {
                bail!("the engine ended while the shadow sandbox's baseline waited for the GPUs");
            }
            state.stopped.get_or_insert_with(Instant::now);
            state = match state.granted_since {
                None => self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                Some(_) => {
                    self.changed
                        .wait_timeout(state, left)
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .0
                }
            };
        }
    }
}

/// A rank's side of a baseline suite that starts and computes each probe step only as `grant`
/// passes it ([`Grant::pass`]), and tells it how long each step took.
struct Granted<'g, S> {
    side: S,
    grant: &'g Grant,
}

impl<S: ProbeSide> ProbeSide for Granted<'_, S> {
    fn start(&mut self, plan: &ProbePlan) -> Result<()> {
        self.grant.pass(0)?;
        self.side.start(plan)
    }

    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
        self.grant.pass(index + 1)?;
        let began = Instant::now();
        let outputs = self.side.step(plan, index)?;
        self.grant.measured(began.elapsed());
        Ok(outputs)
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        self.side.force(slot, futures)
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
    /// Sets up the sandbox of `spec`: loads and opens every rank of the engine's launch at the
    /// serving generation's graph options, over the probe suite's buckets and slots. Its
    /// baseline is computed apart ([`Self::compute_baseline`]).
    ///
    /// # Errors
    ///
    /// What loading or opening a rank fails with.
    fn load(spec: &ShadowSpec) -> Result<Self> {
        let mut launch = spec.launch.clone();
        let config = &mut launch.engine_config;
        config.cuda_graph.clone_from(&spec.serving.cuda_graph);
        config.max_logprobs = spec.serving.max_logprobs;
        config.speculative.num_draft_tokens = spec.serving.num_draft_tokens;
        config.speculative.rejection_sample_method = spec.serving.rejection_sample_method;
        config.speculative.draft_sample_method = spec.serving.draft_sample_method;
        config.speculative.synthetic_acceptance_length = spec.serving.synthetic_acceptance_length;
        config.speculative.model = None;
        config.speculative.model_dir = spec.serving.drafter.as_ref().map(PathBuf::from);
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
        let shape = ProbeShape {
            max_model_len: launch.engine_config.model.max_model_len,
            prefill: function(false),
            decode: function(true),
            decode_rows: model_runner
                .buckets()
                .iter()
                .filter(|bucket| bucket.is_decode() && !bucket.is_expert_join())
                .map(|bucket| bucket.rows)
                .max()
                .unwrap_or(1),
            drafts: launch.engine_config.speculative.num_draft_tokens,
        };

        // The suite's slots and buckets do not depend on its prompts' tokens, which the
        // checkpoint's tokenizer gives once the ranks are loaded.
        let page = model_runner.page_tokens();
        let outline = ProbePlan::build(&shape, (page, &ProbeText::Formula { vocabulary: 2 }));
        let slots = outline.slots;
        let mut buckets = outline.buckets;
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

        // The probe suite decides the arena each rank opens: the blocks its slots hold.
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let text = tokenize_probe_passages(loaded[0].model_runner.checkpoint(), vocabulary);
        let plan = ProbePlan::build(&shape, (page, &text));
        let memories = open_shadow_ranks(&mut loaded, (plan.slots, plan.pages))?;
        debug_assert_eq!(plan.buckets.len(), probe_buckets);
        tracing::info!(
            steps = plan.steps.len(),
            slots = plan.slots,
            pages = plan.pages,
            buckets = ?plan.buckets.iter().map(|bucket| (bucket.label().into_owned(), bucket.rows, bucket.tokens)).collect::<Vec<_>>(),
            "the shadow sandbox's probe suite"
        );

        let mut ranks = Vec::with_capacity(loaded.len());
        for (rank, memory) in loaded.into_iter().zip(memories) {
            let device = rank
                .model_runner
                .device()
                .context("a shadow rank serves no device")?;
            let store = rank.store.context("a shadow rank holds no weight store")?;
            let Loaded::Text(text) = rank.loaded;
            let symmetric = text
                .group
                .as_ref()
                .is_some_and(|group| group.communicator().symmetric().is_some());
            let runner = text.runner.context("a shadow rank was not opened")?;
            let layout = Arc::clone(service::lock(&text.cache).layout());
            let tables = probe_tables(&layout, (plan.slots, plan.pages))?;
            service::lock(&text.cache).apply(&tables.changes(), Some(&memory.stream))?;
            memory.stream.synchronize()?;

            ranks.push(ShadowRank {
                model_runner: rank.model_runner,
                device,
                stream: memory.stream,
                store,
                cache: text.cache,
                tables,
                region: memory.region,
                region_bytes: memory.region_bytes,
                model: text.model,
                runner,
                kernels: rank.kernels,
                keys: rank.keys,
                differences: false,
                symmetric,
                baseline: None,
            });
        }

        Ok(Self {
            compiler,
            ranks,
            plan,
            staged: None,
        })
    }

    /// Computes the serving generation's baseline, each probe step as `grant` passes it.
    /// Returns the time the suite computed and the time it stood held.
    ///
    /// # Errors
    ///
    /// What the suite fails with, or the engine ending while it was held.
    fn compute_baseline(&mut self, grant: &Grant) -> Result<(Duration, Duration)> {
        let began = Instant::now();
        let baselines = run_suites(&mut self.ranks, None, &self.plan, Some(grant))?;
        for (rank, baseline) in self.ranks.iter_mut().zip(baselines) {
            rank.baseline = baseline;
        }
        let held = grant.held();
        Ok((began.elapsed().saturating_sub(held), held))
    }

    /// Verifies the candidate `generation` of graph options `stated` against the serving
    /// `serving` under `bounds`: a candidate of the serving modules with other kernel sources
    /// replaces the modules compiled from a changed source; any other is profiled, loaded and
    /// opened over the serving weights. Every rank then runs the probe suite with it, its logits
    /// are compared with the baseline's ([`ProbeMetrics`]), and, unless they lie within the
    /// strict bound, its changed functions are compared call by call on the step that differed
    /// most ([`Session::compare_operators`]). A refusal that is only marginal is judged once
    /// more on a clean re-run ([`Judgement::marginal`]). The candidate is staged until it
    /// commits or is discarded. `ipc` is told when the candidate's forwards begin.
    fn verify(
        &mut self,
        generation: u64,
        (stated, serving): (&GraphOptions, &GraphOptions),
        bounds: &ShadowBounds,
        ipc: &mut UnixStream,
    ) -> std::result::Result<VerifyOutcome, Failure> {
        self.discard_staged();
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_ref(), None)
                .map_err(|error| Failure::clean(format!("reading the kernel sources: {error}")))?,
        );
        let kernels_only = same_model_options(stated, serving)
            && same_modules(stated, serving)
                .map_err(|error| Failure::clean(format!("comparing the modules: {error:#}")))?;

        let candidates = match kernels_only {
            true => self.replaced(generation, &sources)?,
            false => self.remodeled(generation, (&sources, stated))?,
        };
        let require_operator = kernels_only
            && candidates
                .iter()
                .any(|candidate| !candidate.changed.is_empty());

        write_frame(ipc, &ShadowFrame::Executing)
            .map_err(|error| Failure::poisoned(format!("telling the engine: {error:#}")))?;
        let began = Instant::now();
        self.staged = Some(Staged {
            generation,
            sources,
            candidates,
            outputs: Vec::new(),
            worst: None,
        });

        let (mut metrics, mut operator) = self.compare_staged(bounds)?;
        let mut judgement = judge(&metrics, operator.as_ref(), bounds, require_operator);
        let rechecked = judgement.marginal;
        if rechecked {
            tracing::info!(
                generation,
                verdict = ?judgement.verdict,
                "the candidate was refused marginally: its probe suite runs once more"
            );
            (metrics, operator) = self.compare_staged(bounds)?;
            judgement = judge(&metrics, operator.as_ref(), bounds, require_operator);
        }
        let forward_ms = began.elapsed().as_millis() as u64;

        let staged = self
            .staged
            .as_ref()
            .map_or(&[][..], |staged| &staged.outputs[..]);
        let (chosen, candidates_top) = agreement(staged.iter().flatten());
        let (baseline_chosen, baseline_candidates) =
            agreement(self.ranks.iter().filter_map(|rank| rank.baseline.as_ref()));
        Ok(VerifyOutcome {
            metrics,
            operator,
            verdict: judgement.verdict,
            rechecked,
            chosen,
            candidates: candidates_top,
            baseline_chosen,
            baseline_candidates,
            forward_ms,
        })
    }

    /// Runs the probe suite with the staged candidate on every rank, keeps its outputs, and
    /// compares them with the baseline's; past the strict bound, also compares the candidate's
    /// changed functions call by call on the step that differed most.
    fn compare_staged(
        &mut self,
        bounds: &ShadowBounds,
    ) -> std::result::Result<(ProbeMetrics, Option<OperatorCheck>), Failure> {
        let Some(mut staged) = self.staged.take() else {
            return Err(Failure::clean("no candidate is staged"));
        };
        let outputs = run_suites(
            &mut self.ranks,
            Some(&mut staged.candidates),
            &self.plan,
            None,
        )
        .map_err(|error| Failure::poisoned(format!("{error:#}")));
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(failure) => {
                self.staged = Some(staged);
                return Err(failure);
            }
        };
        let baselines: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| rank.baseline.as_ref())
            .collect();
        let metrics = ProbeMetrics::of(&self.plan, &baselines, &outputs, bounds.near_tie);
        staged.outputs = outputs;
        staged.worst = metrics
            .worst_step
            .as_ref()
            .map(|(index, _, difference)| (*index, *difference));

        let operator = match metrics.l_inf.is_finite() && metrics.l_inf <= bounds.strict_tolerance {
            true => None,
            false => self.compare_operators(&mut staged),
        };
        self.staged = Some(staged);
        Ok((metrics, operator))
    }

    /// The candidate of the serving modules with the kernel sources `sources`, on every rank in
    /// parallel: the serving generation with the modules compiled from a changed source replaced
    /// by those the candidate compiles them under, each loaded on the rank's device.
    fn replaced(
        &mut self,
        generation: u64,
        sources: &Arc<ops::compute::Sources>,
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let compiler = Arc::clone(&self.compiler);
        let outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .map(|rank| {
                    let compiler = Arc::clone(&compiler);
                    let sources = Arc::clone(sources);
                    scope.spawn(move || -> std::result::Result<Candidate, Failure> {
                        let serving =
                            crate::modules::kernels::module_keys(&rank.keys).map_err(|error| {
                                Failure::clean(format!("reading the serving keys: {error:#}"))
                            })?;
                        let next = rank.kernels.next(generation).with_sources(sources);
                        let replaced = next.replaced(&serving).map_err(|error| {
                            Failure::clean(format!("keying the candidate's modules: {error}"))
                        })?;
                        let missing: BTreeSet<compile::Key> = replaced
                            .values()
                            .filter(|key| rank.kernels.module(key).is_none())
                            .cloned()
                            .collect();
                        let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                        // The serving modules a replaced key names are no launch's of the
                        // candidate's: it holds them no more, so a commit leaves them to the
                        // release of unused modules.
                        let launched = super::generation::sourced_modules(&serving, &replaced);
                        let superseded: Vec<&compile::Key> =
                            serving.difference(&launched).collect();
                        Ok(Candidate {
                            kernels: Arc::new(
                                next.without_modules(superseded.iter().copied())
                                    .with_modules(loaded),
                            ),
                            keys: relabeled(&rank.keys, &replaced),
                            changed: replaced_paths(&rank.keys, &replaced),
                            replacement: None,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, handle)| {
                    handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "replacing kernels on shadow rank {index} panicked"
                        )))
                    })
                })
                .collect()
        });
        collect_rank_results(outcomes)
    }

    /// The candidate of other modules `stated` with the kernel sources `sources`, on every rank
    /// in parallel: for symmetric local TP groups, rank 0 profiles once and shares the probe
    /// profile with peer ranks, while compilation (single-flight deduplicated), CUDA loading,
    /// weight mapping, and runner construction run concurrently across all devices.
    fn remodeled(
        &mut self,
        generation: u64,
        (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let given_back = |ranks: &[ShadowRank]| {
            for rank in ranks {
                rank.store.abandon();
                rank.store.release_tables();
            }
        };
        let symmetric_tp = is_symmetric_tp(self.ranks.iter().map(|rank| &rank.model_runner));
        let shared_profile = symmetric_tp.then(|| Arc::new(ProfileShare::new()));
        let compiler = Arc::clone(&self.compiler);
        let buckets = &self.plan.buckets;

        let outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    let role = match &shared_profile {
                        Some(share) if index == 0 => ProfileRole::Lead(Arc::clone(share)),
                        Some(share) => ProfileRole::Follower(Arc::clone(share)),
                        None => ProfileRole::Solo,
                    };
                    scope.spawn(move || {
                        remodel_rank(
                            &compiler,
                            buckets,
                            rank,
                            generation,
                            (sources, stated),
                            role,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, handle)| {
                    handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "remodeling shadow rank {index} panicked"
                        )))
                    })
                })
                .collect()
        });
        match collect_rank_results(outcomes) {
            Ok(candidates) => Ok(candidates),
            Err(failure) => {
                given_back(&self.ranks);
                Err(failure)
            }
        }
    }

    /// Compares every call of a function `staged` changes, computed by both sides on the same
    /// inputs, on the probe step whose logits differed most: every rank runs the suite's steps
    /// before it with the serving generation, then that step with each changed call computed by
    /// the candidate's kernel, with its own model when it loaded another, and as the reference by
    /// the serving model's kernel at the call, else the base's (`Graphs::run_shadow_diagnostic`,
    /// `PackageModel::replaces`). `None` when no step was found or the candidate changes no
    /// function; a comparison that cannot run states why.
    fn compare_operators(&mut self, staged: &mut Staged) -> Option<OperatorCheck> {
        let (step, _) = staged.worst?;
        let changed: BTreeSet<String> = staged
            .candidates
            .iter()
            .flat_map(|candidate| candidate.changed.iter().cloned())
            .collect();
        if changed.is_empty() {
            return None;
        }
        let mut check = OperatorCheck {
            step: self
                .plan
                .steps
                .get(step)
                .map_or_else(String::new, |step| step.label.clone()),
            changed: changed.into_iter().collect(),
            ..OperatorCheck::default()
        };

        // The difference kernels of the layouts the probe steps write are loaded once across all
        // ranks in parallel.
        let compiler = Arc::clone(&self.compiler);
        let load_outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .map(|rank| {
                    let compiler = Arc::clone(&compiler);
                    scope.spawn(move || -> std::result::Result<(), Failure> {
                        if rank.differences {
                            return Ok(());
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
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, handle)| {
                    handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "loading difference kernels on shadow rank {index} panicked"
                        )))
                    })
                })
                .collect()
        });
        if let Err(failure) = collect_rank_results(load_outcomes) {
            check.refused = Some(failure.reason);
            return Some(check);
        }

        let plan = &self.plan;
        let slots: Vec<u32> = (1..=plan.slots).collect();
        let results: Vec<Result<ops::Compared>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(staged.candidates.iter_mut())
                .map(|(rank, candidate)| {
                    let slots = &slots;
                    scope.spawn(move || compare_rank(rank, candidate, plan, (step, slots)))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("a rank's comparison panicked")))
                })
                .collect()
        });

        for result in results {
            match result {
                Ok(compared) => {
                    check.calls += compared.calls;
                    let largest = f64::from(compared.largest);
                    let worse =
                        largest.is_nan() || largest > check.largest || check.worst.is_none();
                    if !check.largest.is_nan() && worse && compared.worst.is_some() {
                        check.largest = largest;
                        check.worst = compared.worst;
                    }
                }
                Err(error) => {
                    check.refused = Some(format!("{error:#}"));
                    break;
                }
            }
        }
        Some(check)
    }

    /// Makes the staged candidate `generation` the baseline. The candidate's comparison run
    /// becomes the baseline as it stands when it chose every token the baseline did; otherwise
    /// it was teacher-forced after a flip ([`run_steps`]), and the suite runs once more under
    /// the committed generation, free-running, to compute the baseline the next candidate is
    /// compared with.
    ///
    /// # Errors
    ///
    /// The free-running suite failing, after which the sandbox holds no baseline it can trust:
    /// the failure is poisoned, and the engine starts another sandbox from the committed options.
    fn commit(&mut self, generation: u64) -> std::result::Result<(), Failure> {
        let Some(staged) = self.staged.take() else {
            return Ok(());
        };
        if staged.generation != generation {
            self.staged = Some(staged);
            return Ok(());
        }
        let baselines: Vec<Option<SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| rank.baseline.clone())
            .collect();
        let refresh = refreshes_baseline(&baselines, &staged.outputs);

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
            Forward::graphs(&rank.runner).serve_eagerly(Arc::clone(&rank.kernels));
        }
        self.release_unused();

        if refresh {
            let began = Instant::now();
            // Part of the update that committed, as its candidate's suite was: no grant paces it.
            let baselines =
                run_suites(&mut self.ranks, None, &self.plan, None).map_err(|error| {
                    Failure::poisoned(format!("recomputing the committed baseline: {error:#}"))
                })?;
            for (rank, baseline) in self.ranks.iter_mut().zip(baselines) {
                rank.baseline = baseline;
            }
            tracing::info!(
                generation,
                ms = began.elapsed().as_millis() as u64,
                "the committed generation chose another token than the baseline at a probe \
                 step: its baseline was computed again, free-running"
            );
        }
        Ok(())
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

    /// Drops whatever candidate is staged, the tables its model wrote and the modules only it
    /// loaded.
    fn discard_staged(&mut self) {
        if self.staged.take().is_some() {
            for rank in &self.ranks {
                rank.store.release_tables();
            }
            self.release_unused();
        }
    }

    /// Unloads every module no generation the sandbox holds references any more (a dropped
    /// candidate's, or the generation a commit replaced), its GPU module images and its package
    /// modules alike, and waits for the release of what the dropped generations held: the
    /// sandbox keeps only what its next verification needs.
    fn release_unused(&self) {
        let unloaded = self.compiler.release_unused_images();
        let released_modules = crate::modules::release_unused_modules();
        if let Err(error) = platform::reclaim::flush() {
            tracing::warn!(%error, "the shadow sandbox's released modules were not reclaimed");
        }
        tracing::info!(
            unloaded,
            released_modules,
            "the shadow sandbox released the modules it no longer uses"
        );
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

/// One rank of [`Session::compare_operators`]: the suite's steps before `step` under the serving
/// generation, then `step` compared call by call under `candidate`'s generation, with its model
/// when it loaded another, whose compared calls take their references from the serving model.
fn compare_rank(
    rank: &mut ShadowRank,
    candidate: &mut Candidate,
    plan: &ProbePlan,
    (step, slots): (usize, &[u32]),
) -> Result<ops::Compared> {
    let bytes = (Forward::graphs(&rank.runner).shadow_peak() as usize).max(16 * 1024 * 1024);
    let device = Device::new(rank.device)?;
    let mut allocator = Allocator::new(&device, &[], Arc::new(Unbounded))?;
    allocator.reserve(PoolKind::Scratch, bytes)?;
    let region = allocator.allocate(PoolKind::Scratch, bytes)?;
    let scratch = Scratch {
        allocator: ManuallyDrop::new(allocator),
        lender: Lender::new(),
    };
    // SAFETY: the scratch keeps its allocator, and so the region, mapped until no lease of it is
    // held (`Scratch`'s drop).
    let region = unsafe { scratch.lender.lease(DeviceRange::from(&region)) };
    let comparison = Arc::new(Mutex::new(ops::Comparison::new(region)));

    service::lock(&rank.cache).reset_arena(&rank.stream)?;
    reset_region(&rank.region, &rank.stream)?;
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
        Some((model, runner, region)) => {
            if let Some((region, _)) = region {
                reset_region(region, &rank.stream)?;
            }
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

/// The scratch memory one rank's comparison carves its shadow outputs from: its pool is unmapped
/// when the comparison ends, unless a lease of the region is still held then (a tensor lent over
/// a shadow output outlived the forward), when it is left to the process's exit.
struct Scratch {
    allocator: ManuallyDrop<Allocator>,
    lender: Lender,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.lender.idle().unwrap_or(false) {
            tracing::error!(
                leases = self.lender.leases(),
                "a comparison's scratch memory is still leased; it stays mapped"
            );
            return;
        }
        // SAFETY: dropped once, here, and never used again.
        unsafe { ManuallyDrop::drop(&mut self.allocator) };
    }
}

/// Runs the probe suite on every rank at once, each on a thread of its own: with the baseline's
/// generation and runner when `candidates` is `None`, else with each rank's candidate. With
/// `grant`, the baseline's suite starts and computes each step only as the grant passes it.
///
/// A rank whose suite fails reports its error at once, on its own thread: the other ranks may be
/// waiting inside a collective for it, so the join that returns every rank's result may never
/// complete, and the engine's timeout would otherwise end the sandbox with no word of the cause.
fn run_suites(
    ranks: &mut [ShadowRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ProbePlan,
    grant: Option<&Grant>,
) -> Result<Vec<Option<SuiteOutputs>>> {
    if let Some(grant) = grant {
        grant.begin();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = match candidates {
            Some(candidates) => ranks
                .iter_mut()
                .zip(candidates.iter_mut())
                .enumerate()
                .map(|(index, (rank, candidate))| {
                    let kernels = Arc::clone(&candidate.kernels);
                    scope.spawn(move || {
                        let (runner, region) = match candidate.replacement.as_mut() {
                            Some((_, runner, region)) => (
                                runner,
                                region.as_ref().map_or(&rank.region, |(region, _)| region),
                            ),
                            None => (&mut rank.runner, &rank.region),
                        };
                        reported(
                            index,
                            run_suite(
                                runner,
                                (&rank.cache, region, &rank.tables, &rank.stream),
                                kernels,
                                plan,
                                (rank.baseline.as_ref(), None),
                            ),
                        )
                    })
                })
                .collect(),
            None => ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let kernels = Arc::clone(&rank.kernels);
                    scope.spawn(move || {
                        reported(
                            index,
                            run_suite(
                                &mut rank.runner,
                                (&rank.cache, &rank.region, &rank.tables, &rank.stream),
                                kernels,
                                plan,
                                (None, grant),
                            ),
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

/// `result`, the probe suite of rank `rank`, its error logged as it happens.
fn reported<T>(rank: usize, result: Result<T>) -> Result<T> {
    if let Err(error) = &result {
        tracing::error!(rank, error = %format!("{error:#}"), "a rank's probe suite failed");
    }
    result
}

/// Zeroes the activation region `region` on `stream` so each probe suite and operator diagnostic
/// starts from identical activation memory, matching [`KvCacheMemory::reset_arena`] and
/// [`StepRunner::start_probe_slots`]. Without this, a prior verification's suite or diagnostic
/// leaves bytes in the reused region that an out-of-bounds or uninitialized-read defect reads
/// differently on a repeated attempt.
fn reset_region(region: &Arc<Storage>, stream: &Stream) -> Result<()> {
    platform::fill_u8(&region.lease(), 0, stream)
        .context("clearing the shadow rank's activation region")?
        .wait()
        .context("waiting for the shadow rank's activation region clear")?;
    Ok(())
}

/// Runs every step of `plan` on one rank under `kernels`, from a reset cache, activation region
/// and freshly started slots, and reads each step's chosen tokens and logits; `None` for a rank
/// that computes no logits ([`run_steps`]). With `grant`, the rank starts and computes each step
/// only as the grant passes it ([`Granted`]).
fn run_suite(
    runner: &mut StepRunner,
    (cache, region, tables, stream): (&Mutex<KvCacheMemory>, &Arc<Storage>, &BlockTables, &Stream),
    kernels: Arc<ops::Generation>,
    plan: &ProbePlan,
    (baseline, grant): (Option<&SuiteOutputs>, Option<&Grant>),
) -> Result<Option<SuiteOutputs>> {
    let mut side = RankSide {
        runner,
        cache,
        region,
        tables,
        stream,
        kernels,
    };
    match grant {
        Some(grant) => run_steps(&mut Granted { side, grant }, plan, baseline),
        None => run_steps(&mut side, plan, baseline),
    }
}

/// What computes the probe suite's steps on one rank: the device behind [`run_steps`].
trait ProbeSide {
    /// Starts every slot of `plan` with no history, over an empty cache.
    fn start(&mut self, plan: &ProbePlan) -> Result<()>;

    /// Computes step `index` of `plan` and reads its outputs; `None` for a rank whose steps
    /// compute no logits of their own.
    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>>;

    /// Writes `futures` as the first next inputs of `slot`: the token the slot's next step
    /// reads and, after it, the drafts a verification of the slot reads.
    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()>;
}

/// A rank's runner computing the suite under `kernels` over the sandbox's cache and tables.
struct RankSide<'a> {
    runner: &'a mut StepRunner,
    cache: &'a Mutex<KvCacheMemory>,
    region: &'a Arc<Storage>,
    tables: &'a BlockTables,
    stream: &'a Stream,
    kernels: Arc<ops::Generation>,
}

impl ProbeSide for RankSide<'_> {
    fn start(&mut self, plan: &ProbePlan) -> Result<()> {
        service::lock(self.cache).reset_arena(self.stream)?;
        reset_region(self.region, self.stream)?;
        let slots: Vec<u32> = (1..=plan.slots).collect();
        self.runner
            .start_probe_slots(&plan.steps[0].columns, &slots)?;
        Ok(())
    }

    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let bucket = &plan.buckets[step.bucket];
        let rows = bucket.logits() as usize;
        let runner = &*self.runner;
        let tables = self.tables;
        let read = Forward::graphs(runner).run_shadow_eager(
            runner,
            bucket,
            Arc::clone(&self.kernels),
            |block| runner.probe_inputs(bucket, &step.columns, tables, block),
            |stream| match runner.shadow_forward(bucket)? {
                Some((chosen, logits)) => Ok(Some((chosen, logits, stream.clone()))),
                None => Ok(None),
            },
        )?;
        let Some((chosen, logits, stream)) = read else {
            return Ok(None);
        };
        let mut outputs = read_outputs(&stream, rows, &chosen, &logits)?;

        // Where the suite verifies drafts, each step's proposer wrote its slots' drafts after
        // the token they read next: what the slot's next step reads, a verification included.
        if plan.speculates() {
            for &slot in &step.columns.slots {
                let slot = u32::try_from(slot).context("a probe slot past u32")?;
                outputs.futures.push(self.runner.probe_futures(slot)?);
            }
        }
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        Ok(self.runner.set_probe_futures(slot, futures)?)
    }
}

/// Runs every step of `plan` on `side`, from freshly started slots, and returns each step's
/// outputs; `None` for a side that computes no logits.
///
/// With `baseline`, a step after which a slot's next inputs differ from the baseline's has the
/// baseline's written as the slot's, so the steps after it read what the baseline's did and
/// compare their logits alone. The next inputs are the token the slot's last logits row chose (a
/// flip at a near tie, or a defect the judgement refuses) and, in a suite that verifies drafts,
/// the drafts the step's proposer wrote after it, which a verification reads as its rows'
/// tokens: a draft its proposer chose otherwise (at a near tie of the proposer's own) would have
/// the verification's draft rows compute over other tokens than the baseline's, as far apart as
/// two distributions can be, so the drafts are forced too and counted apart
/// ([`ProbeMetrics::draft_mismatches`]). Such a run is a comparison, never a baseline of its own:
/// its later steps' logits follow the baseline's inputs, not the ones it chose
/// ([`refreshes_baseline`]).
fn run_steps(
    side: &mut impl ProbeSide,
    plan: &ProbePlan,
    baseline: Option<&SuiteOutputs>,
) -> Result<Option<SuiteOutputs>> {
    side.start(plan)?;

    let mut steps = Vec::with_capacity(plan.steps.len());
    for index in 0..plan.steps.len() {
        let Some(outputs) = side
            .step(plan, index)
            .with_context(|| format!("probe step {index} ({})", plan.steps[index].label))?
        else {
            return Ok(None);
        };

        // The candidate goes on from the baseline's next inputs: the token, a row's chosen
        // token at the slot's last logits row, and, where the suite verifies drafts, the drafts
        // after it.
        if let Some(kept) = baseline.and_then(|baseline| baseline.steps.get(index)) {
            let step = &plan.steps[index];
            let bucket = &plan.buckets[step.bucket];
            if plan.speculates() {
                let futures = step.columns.slots.iter().zip(&outputs.futures);
                for ((&slot, next), kept) in futures.zip(&kept.futures) {
                    // Both rows hold the token and every draft a verification of the serving
                    // generation reads; a candidate's wider row keeps its own past them.
                    let width = next.len().min(kept.len());
                    if next[..width] != kept[..width] {
                        let slot = u32::try_from(slot).context("a probe slot past u32")?;
                        side.force(slot, &kept[..width])?;
                    }
                }
            } else {
                for (slot, chose, kept) in last_choices((step, bucket), &outputs, kept) {
                    if chose != kept {
                        side.force(slot, &[kept])?;
                    }
                }
            }
        }
        steps.push(outputs);
    }
    Ok((!steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Each slot of `step` with the token `outputs` and `kept` chose at its last logits row: the
/// token the slot's next step reads. A packed bucket computes one logits row per row, its last
/// token's; a progress bucket one per token, row `r`'s tokens being
/// `query_offsets[r]..query_offsets[r + 1]`.
fn last_choices(
    (step, bucket): (&ProbeStep, &Bucket),
    outputs: &StepOutputs,
    kept: &StepOutputs,
) -> Vec<(u32, u32, u32)> {
    let rows = &step.columns.rows;
    rows.calls
        .iter()
        .filter_map(|call| {
            let last_row = call.rows.end.checked_sub(1)? as usize;
            let logits_row = match bucket.is_decode() {
                true => usize::try_from(*rows.query_offsets.get(last_row + 1)? - 1).ok()?,
                false => last_row,
            };
            Some((
                call.slot,
                *outputs.chosen.get(logits_row)?,
                *kept.chosen.get(logits_row)?,
            ))
        })
        .collect()
}

/// Whether committing a candidate whose comparison run chose `staged` must compute the baseline
/// again: the run was teacher-forced wherever a chosen token or a draft differed from
/// `baseline`'s, so its logits after such a step follow inputs it did not choose
/// ([`run_steps`]), and a baseline made of them would differ from any free-running suite of the
/// same generation.
fn refreshes_baseline(baseline: &[Option<SuiteOutputs>], staged: &[Option<SuiteOutputs>]) -> bool {
    baseline
        .iter()
        .zip(staged)
        .any(|(kept, next)| match (kept, next) {
            (Some(kept), Some(next)) => {
                kept.steps.len() != next.steps.len()
                    || kept.steps.iter().zip(&next.steps).any(|(kept, next)| {
                        kept.chosen != next.chosen || kept.futures != next.futures
                    })
            }
            (None, None) => false,
            _ => true,
        })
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
        let mut host = vec![0_u8; bytes];
        // The output's `bytes` contiguous bytes, read once the stream passed what wrote them.
        let from = crate::runner::span(tensor, bytes as u64)?;
        platform::copy_to_host(&mut host, &from, stream)?;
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
        futures: Vec::new(),
    })
}

/// What a deployment's probe suite covers: the functions its runner computes prompts and
/// decodes with, how many rows it decodes together, and how many draft tokens a verification
/// carries.
#[derive(Clone, Debug)]
struct ProbeShape {
    max_model_len: u32,
    prefill: Cow<'static, str>,
    decode: Cow<'static, str>,
    /// The most rows a decode bucket of the deployment holds.
    decode_rows: u32,
    /// The draft tokens a verification of the deployment carries per row; zero for a deployment
    /// that does not speculate.
    drafts: u32,
}

/// The suite under construction ([`ProbePlan::build`]): its buckets, its steps, and how far each
/// slot has come.
struct PlanBuilder<'a> {
    shape: &'a ProbeShape,
    page: u32,
    text: &'a ProbeText,
    buckets: Vec<Bucket>,
    steps: Vec<ProbeStep>,
    lengths: BTreeMap<u32, u32>,
}

impl PlanBuilder<'_> {
    /// The index of `bucket` among the suite's, added when it is not yet one of them.
    fn bucket(&mut self, bucket: Bucket) -> usize {
        match self.buckets.iter().position(|held| *held == bucket) {
            Some(index) => index,
            None => {
                self.buckets.push(bucket);
                self.buckets.len() - 1
            }
        }
    }

    /// A prompt chunk of `count` tokens of `slot`, continuing what the slot holds.
    fn prompt(&mut self, slot: u32, count: u32) {
        let start = self.lengths.get(&slot).copied().unwrap_or(0);
        let bucket = self.bucket(Bucket::step(
            self.shape.prefill.clone(),
            StepMode::PREFILL_GREEDY,
            1,
            count,
        ));
        let columns = prefill_columns(
            slot,
            (start, count),
            self.text,
            (self.page, self.shape.max_model_len),
            self.shape.prefill.clone(),
        );
        let label = match start {
            0 => format!("prefill of slot {slot} ({count})"),
            _ => format!("prefill of slot {slot} ({start}..{})", start + count),
        };
        self.steps.push(ProbeStep {
            label,
            bucket,
            columns,
        });
        self.lengths.insert(slot, start + count);
    }

    /// A decode of `slots` together, each row `stride` tokens from where its slot has come: one
    /// token, or a verification's token and drafts. Every token of a row is a logits row.
    fn decode(&mut self, slots: &[u32], stride: u32) {
        let rows: Vec<(u32, u32)> = slots
            .iter()
            .map(|&slot| (slot, self.lengths.get(&slot).copied().unwrap_or(0)))
            .collect();
        let count = slots.len() as u32;
        let bucket = self.bucket(Bucket::step(
            self.shape.decode.clone(),
            StepMode::DECODE_GREEDY,
            count,
            count * stride,
        ));
        let columns = decode_columns(
            &rows,
            stride,
            (self.page, self.shape.max_model_len),
            self.shape.decode.clone(),
        );
        let positions = rows
            .iter()
            .map(|(slot, position)| format!("{slot}@{position}"))
            .collect::<Vec<_>>()
            .join(", ");
        let kind = if stride > 1 { "verification" } else { "decode" };
        self.steps.push(ProbeStep {
            label: format!("{kind} of {count} ({positions})"),
            bucket,
            columns,
        });
        for (slot, position) in rows {
            self.lengths.insert(slot, position + stride);
        }
    }
}

impl ProbePlan {
    /// The suite (module documentation) of a deployment of `shape` whose pages hold `page`
    /// tokens, its prompts reading `text`:
    ///
    /// - slot 1 prefills [`PREFILL_FIRST`] tokens, continues with [`PREFILL_NEXT`] and decodes
    ///   [`DECODE_STEPS`] tokens across a page boundary;
    /// - when the deployment decodes rows together, slot 2 prefills [`SHORT_PROMPT`] tokens and
    ///   both slots decode [`BATCHED_DECODE_STEPS`] tokens together at different lengths;
    /// - from [`LONG_CONTEXT`] tokens of model length, slot 3 prefills the [`LONG_PROMPT`] chunks
    ///   and decodes [`LONG_DECODES`] tokens, past a sparse attention's top-k and window;
    /// - when the deployment speculates, slot 1 ends with a verification of one row, and, when
    ///   it decodes [`VERIFY_ROWS`] rows together, slots 2 to 5 end with one of four rows, each
    ///   row the token and its drafts. A verification accepts as many drafts as the model
    ///   agrees with, so it is the last step of every slot it computes.
    ///
    /// A deployment shorter than 256 tokens prefills half its length, at most 64 tokens, and
    /// decodes what is left, at most [`DECODE_STEPS`] tokens, on slot 1 alone.
    fn build(shape: &ProbeShape, (page, text): (u32, &ProbeText)) -> Self {
        let mut builder = PlanBuilder {
            shape,
            page,
            text,
            buckets: Vec::new(),
            steps: Vec::new(),
            lengths: BTreeMap::new(),
        };

        if shape.max_model_len < 256 {
            let first = (shape.max_model_len / 2).clamp(1, 64);
            builder.prompt(1, first);
            for _ in 0..shape.max_model_len.saturating_sub(first).min(DECODE_STEPS) {
                builder.decode(&[1], 1);
            }
        } else {
            builder.prompt(1, PREFILL_FIRST);
            builder.prompt(1, PREFILL_NEXT);
            for _ in 0..DECODE_STEPS {
                builder.decode(&[1], 1);
            }
            if shape.decode_rows >= 2 {
                builder.prompt(2, SHORT_PROMPT);
                for _ in 0..BATCHED_DECODE_STEPS {
                    builder.decode(&[1, 2], 1);
                }
            }
            if shape.max_model_len >= LONG_CONTEXT {
                for chunk in LONG_PROMPT {
                    builder.prompt(3, chunk);
                }
                for _ in 0..LONG_DECODES {
                    builder.decode(&[3], 1);
                }
            }
            if shape.drafts > 0 {
                let stride = 1 + shape.drafts;
                builder.decode(&[1], stride);
                if shape.decode_rows >= VERIFY_ROWS {
                    let slots = [2, 3, 4, 5];
                    for slot in slots {
                        if !builder.lengths.contains_key(&slot) {
                            builder.prompt(slot, SHORT_PROMPT);
                        }
                    }
                    builder.decode(&slots, stride);
                }
            }
        }

        let slots = builder.lengths.keys().copied().max().unwrap_or(1);
        let longest = builder.lengths.values().copied().max().unwrap_or(0);
        Self {
            slots,
            pages: longest.div_ceil(page.max(1)).max(2),
            buckets: builder.buckets,
            steps: builder.steps,
        }
    }
}

/// The columns of one prompt chunk of `count` tokens of slot `slot` from position `start`, its
/// tokens the slot's prompt reads there in `text`, sampling its last token.
fn prefill_columns(
    slot: u32,
    (start, count): (u32, u32),
    text: &ProbeText,
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let end = start + count;
    let input_ids: Vec<i32> = (start..end)
        .map(|position| text.token(slot, position))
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

/// The columns of a decode of `stride` tokens per row, each row a `(slot, position)` from which
/// its tokens follow: the tokens a row decodes are its slot's next inputs on the device, the one
/// the step before it chose and, for a verification, the drafts proposed after it.
fn decode_columns(
    rows: &[(u32, u32)],
    stride: u32,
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
    let positions: Vec<i32> = rows
        .iter()
        .flat_map(|&(_, position)| (position..position + stride).map(|at| at as i32))
        .collect();
    let tokens = positions.len();
    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: rows
                .iter()
                .map(|&(_, position)| (position + stride) as i32)
                .collect(),
            query_offsets: (0..=count as i32).map(|row| row * stride as i32).collect(),
            logits_rows: (0..count as i32).collect(),
        },
        input_ids: vec![-1; tokens],
        slots: rows.iter().map(|&(slot, _)| slot as i32).collect(),
        parameters: vec![0.0; PARAMETER_COLUMNS as usize * count],
        draws: vec![DrawAddress::default(); count],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// One block of the sandbox's probe slots: its slot, its class, its position in the slot's table
/// of the class, and its pages in the sandbox's arena, in the order a placement states them.
pub(crate) type ProbeBlock = (u32, u8, u32, Vec<Page>);

/// The blocks the probe slots `1..=slots` hold in a sandbox's arena of `layout`, and the bytes
/// of the region they take: each slot `pages` blocks of every appended context, positions
/// `0..pages`, and the live block (position 0) of every overwritten context. Every page lies at
/// a multiple of its alignment, the slots' blocks interleaved so a step that read a slot's pages
/// as if they were consecutive would read another slot's.
///
/// A recurrent state's checkpoints are positions no probe block names: a step that would write
/// one finds no page there and writes none.
pub(crate) fn probe_placement(
    layout: &crate::memory::pool::CacheLayout,
    (slots, pages): (u32, u32),
) -> (Vec<ProbeBlock>, u64) {
    let mut end = 0_u64;
    let mut place = |(bytes, align): (u64, u64)| {
        let offset = end.next_multiple_of(align.max(1));
        end = offset + bytes;
        Page {
            arena: 0,
            offset,
            bytes,
        }
    };

    let mut blocks = Vec::new();
    for (class, _) in layout.appended() {
        let shape = layout.classes[usize::from(class)].pages();
        for position in 0..pages {
            for slot in 1..=slots {
                let placed = shape.iter().map(|&page| place(page)).collect();
                blocks.push((slot, class, position, placed));
            }
        }
    }
    for (class, _) in layout.overwritten() {
        let shape = layout.classes[usize::from(class)].pages();
        for slot in 1..=slots {
            let placed = shape.iter().map(|&page| place(page)).collect();
            blocks.push((slot, class, 0, placed));
        }
    }
    (blocks, end)
}

/// The sandbox's block tables over `layout`'s arena: slots `1..=slots` attached, each holding the
/// blocks [`probe_placement`] places for `pages` blocks of every appended context, as the buffer
/// pool's `Place` of a step that reaches that far would enter them, every block writable.
///
/// # Errors
///
/// A placement the tables refuse.
fn probe_tables(
    layout: &crate::memory::pool::CacheLayout,
    (slots, pages): (u32, u32),
) -> Result<BlockTables> {
    let shapes: Vec<usize> = layout
        .classes
        .iter()
        .map(|class| class.pages().len())
        .collect();
    let mut tables = BlockTables::new(GroupId(0), &[(0, 1)], &shapes);
    let mut request = 1_u64;
    let mut next_request = || {
        let id = RequestId(request);
        request += 1;
        id
    };
    for slot in 1..=slots {
        let attach = Request::Attach {
            owner: OwnerId(u64::from(slot)),
            group: GroupId(0),
        };
        tables.map(
            slot,
            next_request(),
            Some(&attach),
            &Completion::Attached { slot },
        )?;
    }

    // Each slot's blocks enter with one `Grow` that reaches every appended context's last probe
    // position and every overwritten context's live block.
    let (placed, _) = probe_placement(layout, (slots, pages));
    let through = pages.saturating_mul(layout.positions);
    for slot in 1..=slots {
        let reaches = layout
            .appended()
            .map(|(class, _)| (class, through))
            .chain(layout.overwritten().map(|(class, _)| (class, 0)))
            .collect();
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: u64::from(slot),
            items: vec![(OwnerId(u64::from(slot)), reaches)],
        };
        let blocks = placed
            .iter()
            .filter(|(held, ..)| *held == slot)
            .map(|(_, class, position, pages)| (*class, *position, pages.clone()))
            .collect();
        let place = Completion::Place {
            owner: OwnerId(u64::from(slot)),
            through,
            blocks,
        };
        tables.map(slot, next_request(), Some(&grow), &place)?;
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

/// The launch entries of `keys` as a generation of other kernel sources launches them: every
/// module key of an entry that `replaced` maps named by the key it maps to. What a committed
/// candidate of other sources serves, so a later candidate keys its replacements, a revert
/// among them, against the modules the committed one holds.
fn relabeled(keys: &Keys, replaced: &BTreeMap<compile::Key, compile::Key>) -> Keys {
    keys.iter()
        .map(|(operator, entry)| {
            let entry = entry
                .split(' ')
                .map(|word| {
                    compile::Key::parse(word)
                        .ok()
                        .and_then(|key| replaced.get(&key))
                        .map_or_else(|| word.to_owned(), |key| key.as_str().to_owned())
                })
                .collect::<Vec<_>>()
                .join(" ");
            (operator.clone(), entry)
        })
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

/// Whether `stated` opens the same model target options as `serving` (draft count, acceptance
/// rule, draft sample method, and external drafter checkpoint, which `Model::open` reads
/// alongside the modules). A change in any of these must remodel the sandbox rather than take
/// the kernel-source-only path.
fn same_model_options(stated: &GraphOptions, serving: &GraphOptions) -> bool {
    stated.num_draft_tokens == serving.num_draft_tokens
        && stated.rejection_sample_method == serving.rejection_sample_method
        && stated.draft_sample_method == serving.draft_sample_method
        && stated.synthetic_acceptance_length == serving.synthetic_acceptance_length
        && stated.drafter == serving.drafter
}

/// What a rank of `model_runner` loads for a candidate of graph options `options`.
fn target(model_runner: &ModelRunner, options: &GraphOptions) -> Target {
    let mut target = Target::of(model_runner.engine_config(), model_runner.experts());
    target.drafts = options.num_draft_tokens;
    target.rejection_sampling = (
        options.rejection_sample_method,
        options.draft_sample_method,
        options.synthetic_acceptance_length,
    );
    target.drafter = options.drafter.as_ref().map(PathBuf::from);
    target.package.clone_from(&options.package);
    target.builtins.clone_from(&options.builtins);
    target
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formula's prompt tokens over a vocabulary of `vocabulary` tokens.
    fn formula(vocabulary: u32) -> ProbeText {
        ProbeText::Formula { vocabulary }
    }

    /// A deployment of `max_model_len` tokens that decodes up to `decode_rows` rows together,
    /// each verification row carrying `drafts` drafts.
    fn shape(max_model_len: u32, decode_rows: u32, drafts: u32) -> ProbeShape {
        ProbeShape {
            max_model_len,
            prefill: Cow::Borrowed("prefill"),
            decode: Cow::Borrowed("decode"),
            decode_rows,
            drafts,
        }
    }

    /// A model of a few tokens that computes the probe suite on the host: every row's logits
    /// favour the token after the sum of its slot's history, except at the decode of history
    /// length [`ToySide::TIE_AT`], where two tokens tie but for `tilt`, the one place a
    /// candidate's arithmetic differs from the baseline's.
    ///
    /// Where the suite verifies drafts, a proposer writes each slot's drafts after every step by
    /// the same rule, each draft continuing the tokens before it, except at the history length
    /// [`ToySide::DRAFT_TIE_AT`], where its two tokens tie but for `draft_tilt`. A verification
    /// computes one logits row per token, each over the slot's history through that token, as a
    /// verification reads its slot's next token and drafts.
    struct ToySide {
        tilt: f32,
        draft_tilt: f32,
        histories: BTreeMap<u32, Vec<u32>>,
        /// Each slot's next inputs: the token it reads next and the drafts after it.
        next: BTreeMap<u32, Vec<u32>>,
    }

    impl ToySide {
        const VOCABULARY: usize = 8;
        const TIE_AT: usize = 36;
        const DRAFT_TIE_AT: usize = 207;

        fn new(tilt: f32) -> Self {
            Self::drafting(tilt, 0.0)
        }

        fn drafting(tilt: f32, draft_tilt: f32) -> Self {
            Self {
                tilt,
                draft_tilt,
                histories: BTreeMap::new(),
                next: BTreeMap::new(),
            }
        }

        fn logits(&self, history: &[u32]) -> Vec<f32> {
            let favoured = (history.iter().sum::<u32>() as usize + 1) % Self::VOCABULARY;
            let mut logits = vec![0.0_f32; Self::VOCABULARY];
            logits[favoured] = 1.0;
            if history.len() == Self::TIE_AT {
                let other = (favoured + 3) % Self::VOCABULARY;
                logits[other] = 1.0 - 1e-4 + self.tilt;
            }
            logits
        }

        /// The proposer's draft after `history`.
        fn draft(&self, history: &[u32]) -> u32 {
            let favoured = (history.iter().sum::<u32>() as usize + 1) % Self::VOCABULARY;
            let other = (favoured + 3) % Self::VOCABULARY;
            match history.len() == Self::DRAFT_TIE_AT && self.draft_tilt > 1e-4 {
                true => other as u32,
                false => favoured as u32,
            }
        }
    }

    impl ProbeSide for ToySide {
        fn start(&mut self, _plan: &ProbePlan) -> Result<()> {
            self.histories.clear();
            self.next.clear();
            Ok(())
        }

        fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
            let step = &plan.steps[index];
            let columns = &step.columns;
            let decode = plan.buckets[step.bucket].is_decode();
            let drafts = plan
                .buckets
                .iter()
                .map(|bucket| bucket.stride().saturating_sub(1) as usize)
                .max()
                .unwrap_or(0);

            let (mut chosen, mut logits) = (Vec::new(), Vec::new());
            for call in &columns.rows.calls {
                let row = call.rows.start as usize;
                let (first, end) = (
                    columns.rows.query_offsets[row] as usize,
                    columns.rows.query_offsets[row + 1] as usize,
                );
                // A decode's tokens are the slot's next inputs, a prompt's its columns' ids.
                let futures = self.next.get(&call.slot).cloned().unwrap_or_default();
                let mut top = 0;
                for (offset, token) in (first..end).enumerate() {
                    let input = match columns.input_ids[token] {
                        -1 => futures[offset],
                        id => id as u32,
                    };
                    self.histories.entry(call.slot).or_default().push(input);
                    if decode || token + 1 == end {
                        let row_logits = self.logits(&self.histories[&call.slot]);
                        top = top_tokens(&row_logits, 1)[0];
                        chosen.push(top);
                        logits.extend(row_logits);
                    }
                }

                // The proposer drafts after the chosen token, each draft after the one before.
                let mut proposed = self.histories[&call.slot].clone();
                proposed.push(top);
                let mut row = vec![top];
                for _ in 0..drafts {
                    let draft = self.draft(&proposed);
                    proposed.push(draft);
                    row.push(draft);
                }
                self.next.insert(call.slot, row);
            }

            let futures = match plan.speculates() {
                true => columns
                    .slots
                    .iter()
                    .map(|&slot| self.next[&(slot as u32)].clone())
                    .collect(),
                false => Vec::new(),
            };
            Ok(Some(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits,
                futures,
            }))
        }

        fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
            let row = self.next.entry(slot).or_default();
            if row.len() < futures.len() {
                row.resize(futures.len(), 0);
            }
            row[..futures.len()].copy_from_slice(futures);
            Ok(())
        }
    }

    /// The largest relative difference of `outputs`' logits from `baseline`'s over every step.
    fn difference(baseline: &SuiteOutputs, outputs: &SuiteOutputs) -> f64 {
        baseline
            .steps
            .iter()
            .zip(&outputs.steps)
            .map(|(kept, next)| relative_diff(&kept.logits, &next.logits))
            .fold(0.0, combine)
    }

    #[test]
    fn a_committed_flip_refreshes_the_baseline_so_the_same_generation_compares_exactly() {
        let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
        let baseline = run_steps(&mut ToySide::new(0.0), &plan, None)
            .unwrap()
            .unwrap();

        // Generation g flips the tie: its comparison run is teacher-forced back onto the
        // baseline's tokens after the flip, so it is no baseline of its own.
        let flipped = run_steps(&mut ToySide::new(2e-4), &plan, Some(&baseline))
            .unwrap()
            .unwrap();
        let kept = [Some(baseline.clone())];
        assert!(refreshes_baseline(&kept, &[Some(flipped.clone())]));

        // The commit computes g's baseline free-running, and g + 1, computing as g does,
        // compares with it exactly.
        let committed = run_steps(&mut ToySide::new(2e-4), &plan, None)
            .unwrap()
            .unwrap();
        let identity = run_steps(&mut ToySide::new(2e-4), &plan, Some(&committed))
            .unwrap()
            .unwrap();
        assert_eq!(difference(&committed, &identity), 0.0);
        assert!(!refreshes_baseline(&[Some(committed)], &[Some(identity)]));

        // The teacher-forced run as a baseline would refuse the same generation.
        let poisoned = run_steps(&mut ToySide::new(2e-4), &plan, Some(&flipped))
            .unwrap()
            .unwrap();
        assert!(difference(&flipped, &poisoned) > 0.5);
    }

    #[test]
    fn a_candidate_that_chooses_every_token_alike_keeps_its_run_as_the_baseline() {
        let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
        let baseline = run_steps(&mut ToySide::new(0.0), &plan, None)
            .unwrap()
            .unwrap();
        let candidate = run_steps(&mut ToySide::new(5e-5), &plan, Some(&baseline))
            .unwrap()
            .unwrap();

        assert!(!refreshes_baseline(&[Some(baseline)], &[Some(candidate)]));
    }

    #[test]
    fn a_verification_reads_the_baselines_drafts_when_the_proposer_drafts_otherwise() {
        // A deployment that verifies three drafts per row: slot 1's suite ends with a
        // verification of its token and the three drafts the proposer wrote after its last
        // decode, the second of them at the proposer's near tie.
        let plan = ProbePlan::build(
            &shape(512, 1, 3),
            (16, &formula(ToySide::VOCABULARY as u32)),
        );
        let verification = plan.steps.len() - 1;
        assert_eq!(plan.buckets[plan.steps[verification].bucket].stride(), 4);

        let baseline = run_steps(&mut ToySide::drafting(0.0, 0.0), &plan, None)
            .unwrap()
            .unwrap();
        let candidate = run_steps(&mut ToySide::drafting(0.0, 2e-4), &plan, Some(&baseline))
            .unwrap()
            .unwrap();

        // The candidate's model computes as the baseline's: its verification, over the
        // baseline's drafts, computes the baseline's logits, and only the drafts its proposer
        // chose otherwise are counted.
        assert_eq!(difference(&baseline, &candidate), 0.0);
        let metrics = ProbeMetrics::of(&plan, &[Some(&baseline)], &[Some(candidate.clone())], 0.5);
        assert_eq!(metrics.flips, 0);
        assert_eq!(metrics.js_max, 0.0);
        assert!(metrics.draft_mismatches > 0);

        // The run read drafts it did not propose, so a commit computes its baseline again.
        assert!(refreshes_baseline(&[Some(baseline)], &[Some(candidate)]));
    }

    /// A checkpoint directory holding a word-level `tokenizer.json` that encodes `the` as
    /// `the`'s id and every other word as the unknown token, 0.
    fn checkpoint_with_tokenizer(the: u32) -> tempfile::TempDir {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;

        let directory = tempfile::tempdir().unwrap();
        let vocabulary = [("[UNK]".to_owned(), 0), ("the".to_owned(), the)].into();
        let model = WordLevel::builder()
            .vocab(vocabulary)
            .unk_token("[UNK]".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer
            .save(directory.path().join("tokenizer.json"), false)
            .unwrap();
        directory
    }

    #[test]
    fn the_probe_prompts_read_the_passages_as_the_checkpoint_tokenizes_them() {
        let checkpoint = checkpoint_with_tokenizer(7);
        let ProbeText::Passages(passages) = tokenize_probe_passages(checkpoint.path(), 4096) else {
            panic!("a checkpoint with a tokenizer reads the passages");
        };

        assert_eq!(passages.len(), PASSAGES.len());
        assert!(passages.iter().all(|passage| passage.len() > 300));
        assert!(passages.iter().flatten().any(|&id| id == 7));

        // Slots start from different passages, and a prompt past them all cycles.
        let text = ProbeText::Passages(passages.clone());
        assert_eq!(text.token(1, 0), passages[0][0] as i32);
        assert_eq!(text.token(2, 0), passages[1][0] as i32);
        let total = (passages[0].len() + passages[1].len()) as u32;
        assert_eq!(text.token(1, total), text.token(1, 0));
    }

    #[test]
    fn the_probe_prompts_fall_back_to_the_formula_without_a_usable_tokenizer() {
        let formula = |text: ProbeText| matches!(text, ProbeText::Formula { .. });

        // No tokenizer.json.
        let empty = tempfile::tempdir().unwrap();
        assert!(formula(tokenize_probe_passages(empty.path(), 4096)));

        // A mock's vocabulary.
        let checkpoint = checkpoint_with_tokenizer(7);
        assert!(formula(tokenize_probe_passages(checkpoint.path(), 512)));

        // A token past the model's vocabulary.
        let wide = checkpoint_with_tokenizer(5000);
        assert!(formula(tokenize_probe_passages(wide.path(), 4096)));

        // A tokenizer.json that does not load.
        let broken = tempfile::tempdir().unwrap();
        std::fs::write(broken.path().join("tokenizer.json"), "{").unwrap();
        assert!(formula(tokenize_probe_passages(broken.path(), 4096)));
    }

    #[test]
    fn a_long_context_suite_covers_partial_tails_two_rows_and_a_long_prompt() {
        let plan = ProbePlan::build(&shape(1_048_576, 2, 0), (64, &formula(129_280)));

        assert_eq!(plan.slots, 3);
        // Prompts of 128, 61, 55, 512 and 255 tokens, decodes of one and two rows.
        assert_eq!(plan.buckets.len(), 7);
        // Two chunks, 16 decodes, slot 2's prompt and 4 decodes of two rows, the long prompt's
        // two chunks and its 2 decodes.
        assert_eq!(plan.steps.len(), 27);
        // The long prompt and its decodes take 769 tokens: 13 pages of 64.
        assert_eq!(plan.pages, 13);

        // The second chunk continues the first past its 128 cached tokens, ending on a partial
        // tile, and the decodes after it cross the page boundary at 192.
        let next = &plan.steps[1].columns.rows;
        assert_eq!(next.positions.first(), Some(&128));
        assert_eq!(next.positions.last(), Some(&188));
        assert_eq!(next.seq_lens, vec![189]);
        assert_eq!(plan.steps[2].columns.rows.positions, vec![189]);
        assert_eq!(plan.steps[17].columns.rows.positions, vec![204]);
        assert!(
            plan.buckets
                .iter()
                .filter(|bucket| bucket.is_prefill())
                .any(|bucket| bucket.tokens % 16 != 0 && bucket.tokens < 64)
        );

        // The first decode of two rows continues slot 1 after its 16 decodes and slot 2 after
        // its prompt of 55 tokens.
        let together = &plan.steps[19];
        assert_eq!(plan.buckets[together.bucket].rows, 2);
        assert_eq!(together.columns.slots, vec![1, 2]);
        assert_eq!(together.columns.rows.positions, vec![205, 55]);
        assert_eq!(together.columns.rows.seq_lens, vec![206, 56]);

        // The long prompt crosses 512 and 640 keys, and its decodes read all 767.
        let long = &plan.steps[24].columns;
        assert_eq!(long.slots, vec![3]);
        assert_eq!(long.rows.positions.first(), Some(&512));
        assert_eq!(long.rows.seq_lens, vec![767]);
        let decoded = &plan.steps[25].columns.rows;
        assert_eq!(decoded.positions, vec![767]);
        assert_eq!(decoded.seq_lens, vec![768]);
    }

    #[test]
    fn a_speculating_suite_ends_its_slots_with_verifications_of_one_and_four_rows() {
        let plan = ProbePlan::build(&shape(4096, 8, 3), (64, &formula(129_280)));

        assert_eq!(plan.slots, 5);
        let verifications: Vec<&ProbeStep> = plan
            .steps
            .iter()
            .filter(|step| plan.buckets[step.bucket].stride() > 1)
            .collect();
        assert_eq!(verifications.len(), 2);

        // Slot 1's verification of its token and three drafts, after its 16 decodes and 4
        // decodes beside slot 2.
        let one = &verifications[0].columns;
        assert_eq!(plan.buckets[verifications[0].bucket].tokens, 4);
        assert_eq!(one.slots, vec![1]);
        assert_eq!(one.rows.positions, vec![209, 210, 211, 212]);
        assert_eq!(one.rows.seq_lens, vec![213]);
        assert_eq!(one.rows.query_offsets, vec![0, 4]);

        // The wide verification is the suite's last step, over slots 2 to 5, each of a
        // history of its own: slot 3's long prompt among them.
        let last = plan.steps.last().unwrap();
        assert_eq!(plan.buckets[last.bucket].rows, 4);
        assert_eq!(plan.buckets[last.bucket].tokens, 16);
        assert_eq!(last.columns.slots, vec![2, 3, 4, 5]);
        assert_eq!(last.columns.rows.seq_lens, vec![63, 773, 59, 59]);
        assert_eq!(last.columns.rows.query_offsets, vec![0, 4, 8, 12, 16]);

        // No step of a slot follows its verification.
        let index = |step: &ProbeStep| {
            plan.steps
                .iter()
                .position(|held| std::ptr::eq(held, step))
                .unwrap()
        };
        let first = index(verifications[0]);
        assert!(
            plan.steps[first + 1..]
                .iter()
                .all(|step| !step.columns.slots.contains(&1))
        );
    }

    #[test]
    fn a_suite_that_does_not_batch_decodes_runs_its_slots_alone() {
        let plan = ProbePlan::build(&shape(4096, 1, 0), (64, &formula(1024)));

        assert_eq!(plan.buckets.len(), 5);
        assert_eq!(
            plan.steps.len(),
            2 + DECODE_STEPS as usize + 2 + LONG_DECODES as usize
        );
        assert!(plan.steps.iter().all(|step| step.columns.slots.len() == 1));
    }

    #[test]
    fn a_short_context_suite_stays_within_the_model_length() {
        let plan = ProbePlan::build(&shape(16, 2, 0), (16, &formula(1024)));

        assert_eq!(plan.slots, 1);
        assert_eq!(plan.buckets.len(), 2);
        // A prompt of 8 tokens and 8 decodes.
        assert_eq!(plan.steps.len(), 9);
        let last = &plan.steps.last().unwrap().columns.rows;
        assert_eq!(last.seq_lens, vec![16]);
    }

    #[test]
    fn a_prompt_draws_its_tokens_within_the_vocabulary_and_samples_its_last() {
        let columns = prefill_columns(
            1,
            (0, 128),
            &formula(32),
            (64, 4096),
            Cow::Borrowed("prefill"),
        );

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

    /// An arena of an attention context of two layers and a recurrent context of two fields.
    fn probe_layout() -> crate::memory::pool::CacheLayout {
        use crate::memory::context::{ContextLayout, StateField};
        let field = |name: &str, dims: &[usize]| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: dims.to_vec(),
        };
        let contexts = [
            ContextLayout::appended_planes(
                "kv",
                (0, 0),
                2,
                vec![field("keys", &[1, 64]), field("values", &[1, 64])],
            ),
            ContextLayout::overwritten(
                "conv",
                0,
                vec![vec![field("window", &[2, 128]), field("matrix", &[4, 128])]],
            ),
        ];
        crate::memory::pool::CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
    }

    /// Every probe slot holds its own writable blocks: `pages` blocks of the attention context
    /// and the live block of the recurrent one, each page at its alignment, no two pages
    /// overlapping and every page within the bytes the placement states, and no block past
    /// them; the slots' blocks of one position lie apart, so a step that read a slot's pages as
    /// if consecutive would read another slot's.
    #[test]
    fn each_probe_slot_holds_writable_blocks_of_its_own_within_the_placement() {
        let layout = probe_layout();
        let (placed, bytes) = probe_placement(&layout, (2, 3));
        let tables = probe_tables(&layout, (2, 3)).unwrap();

        let mut pages: Vec<Page> = Vec::new();
        for slot in 1..=2 {
            for position in 0..3 {
                assert!(tables.writable(slot, 0, position));
                // A block is one page, its layers' pages inside it.
                assert_eq!(tables.pages(slot, 0, position).len(), 1);
                pages.extend_from_slice(tables.pages(slot, 0, position));
            }
            assert!(tables.pages(slot, 0, 3).is_empty());
            assert!(tables.writable(slot, 1, 0));
            assert_eq!(tables.pages(slot, 1, 0).len(), 1);
            pages.extend_from_slice(tables.pages(slot, 1, 0));
        }
        assert_eq!(
            pages.len(),
            placed.iter().map(|(.., pages)| pages.len()).sum::<usize>()
        );

        let shapes: Vec<(u64, u64)> = layout
            .classes
            .iter()
            .flat_map(|class| class.pages())
            .collect();
        pages.sort_by_key(|page| page.offset);
        for pair in pages.windows(2) {
            assert!(pair[0].offset + pair[0].bytes <= pair[1].offset, "{pair:?}");
        }
        for page in &pages {
            assert!(page.offset + page.bytes <= bytes);
            let (_, align) = shapes.iter().find(|(size, _)| *size == page.bytes).unwrap();
            assert_eq!(page.offset % align, 0);
        }

        // Slot 1's next block of the attention context is not where its previous one ends.
        let first = tables.pages(1, 0, 0);
        let next = tables.pages(1, 0, 1);
        assert_ne!(first[0].offset + first[0].bytes, next[0].offset);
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

    /// Metrics in the band between the strict bound and the ceiling whose distributions agree.
    fn sound_band() -> ProbeMetrics {
        ProbeMetrics {
            l_inf: 0.1,
            js_mean: 1e-4,
            js_max: 1e-3,
            l1_mean: 0.01,
            top1_dlogp_p50: 0.01,
            top1_dlogp_p95: 0.05,
            top1_dlogp_max: 0.1,
            near_tie_pass: 1.0,
            rows: 40,
            ..ProbeMetrics::default()
        }
    }

    /// A per-operator comparison whose worst call differs by `largest`.
    fn operators(largest: f64) -> OperatorCheck {
        OperatorCheck {
            step: "decode of 1 (1@200)".into(),
            changed: vec!["add_rms_norm".into()],
            calls: 128,
            largest,
            worst: Some("add_rms_norm".into()),
            refused: None,
        }
    }

    #[test]
    fn a_row_s_distributions_compare_by_divergence_distance_and_the_top_token() {
        let kept = [2.0, 1.0, 0.5, -1.0, -3.0, -4.0];
        let same = row_metrics(&kept, &kept, 0.5).unwrap();
        assert_eq!((same.js, same.l1, same.top1_dlogp), (0.0, 0.0, 0.0));
        assert!(!same.flipped && same.near_tie);

        // A shifted row computes the same distribution.
        let shifted: Vec<f32> = kept.iter().map(|logit| logit + 7.0).collect();
        let moved = row_metrics(&kept, &shifted, 0.5).unwrap();
        assert!(moved.js < 1e-12 && moved.l1 < 1e-9);

        // Two leading tokens swap at a near tie, or far apart.
        let tied = row_metrics(&[2.0, 1.99, 0.0], &[1.99, 2.0, 0.0], 0.5).unwrap();
        assert!(tied.flipped && tied.near_tie);
        assert!(tied.js > 0.0 && tied.l1 > 0.0);
        let departed = row_metrics(&[3.0, 0.0, 0.0], &[0.0, 3.0, 0.0], 0.5).unwrap();
        assert!(departed.flipped && !departed.near_tie);
        assert!((departed.top1_dlogp - 3.0).abs() < 1e-9);

        // A value that is not finite has no distribution.
        assert!(row_metrics(&[1.0, f32::NAN], &[1.0, 0.0], 0.5).is_none());
        assert!(row_metrics(&[1.0, 0.0], &[f32::INFINITY, 0.0], 0.5).is_none());
    }

    #[test]
    fn the_metrics_cover_every_row_and_count_flips_and_drafts() {
        let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(8)));
        let step = |chosen: u32, logits: Vec<f32>, futures: Vec<u32>| StepOutputs {
            rows: 1,
            chosen: vec![chosen],
            logits,
            futures: vec![futures],
        };
        let kept = SuiteOutputs {
            steps: vec![
                step(0, vec![2.0, 1.99, 0.0], vec![0, 4, 5]),
                step(0, vec![3.0, 0.0, 0.0], vec![0, 6, 7]),
            ],
        };
        let next = SuiteOutputs {
            steps: vec![
                step(1, vec![1.99, 2.0, 0.0], vec![1, 4, 5]),
                step(0, vec![3.0, 0.0, 0.0], vec![0, 6, 9]),
            ],
        };
        let metrics = ProbeMetrics::of(&plan, &[Some(&kept)], &[Some(next)], 0.5);

        assert_eq!(metrics.rows, 2);
        assert_eq!(metrics.flips, 1);
        assert_eq!(metrics.near_tie_pass, 1.0);
        // The first step's flip compares drafts no more; the second's one draft differs.
        assert_eq!(metrics.draft_mismatches, 1);
        assert!(metrics.js_max > 0.0 && metrics.l1_mean > 0.0);
        let (index, _, difference) = metrics.worst_step.clone().unwrap();
        assert_eq!(index, 0);
        assert!((difference - 0.005).abs() < 1e-6);

        // A logit that is not finite, or a suite of other steps, is a difference that is not.
        let broken = SuiteOutputs {
            steps: vec![
                step(0, vec![f32::NAN, 0.0, 0.0], vec![]),
                kept.steps[1].clone(),
            ],
        };
        let metrics = ProbeMetrics::of(&plan, &[Some(&kept)], &[Some(broken)], 0.5);
        assert!(metrics.l_inf.is_nan());
        let short = SuiteOutputs {
            steps: vec![kept.steps[0].clone()],
        };
        let metrics = ProbeMetrics::of(&plan, &[Some(&kept)], &[Some(short)], 0.5);
        assert!(metrics.l_inf.is_nan());
    }

    #[test]
    fn a_candidate_within_the_strict_bound_passes_and_one_not_finite_is_refused() {
        let bounds = ShadowBounds::default();
        let strict = ProbeMetrics {
            l_inf: 0.01,
            ..sound_band()
        };
        assert_eq!(judge(&strict, None, &bounds, true).verdict, Verdict::Strict);

        let broken = ProbeMetrics {
            l_inf: f64::NAN,
            ..sound_band()
        };
        let judged = judge(&broken, Some(&operators(0.001)), &bounds, true);
        assert!(matches!(judged.verdict, Verdict::Refused(_)));
        assert!(!judged.marginal);
    }

    #[test]
    fn a_candidate_in_the_band_passes_only_with_sound_distributions_and_operators() {
        let bounds = ShadowBounds::default();
        let sound = sound_band();
        assert_eq!(
            judge(&sound, Some(&operators(0.01)), &bounds, true).verdict,
            Verdict::Distribution
        );

        // Each distribution bound refuses on its own, and not marginally.
        for metrics in [
            ProbeMetrics {
                js_max: 0.02,
                ..sound_band()
            },
            ProbeMetrics {
                l1_mean: 0.2,
                ..sound_band()
            },
            ProbeMetrics {
                top1_dlogp_p95: 0.5,
                ..sound_band()
            },
            ProbeMetrics {
                near_tie_pass: 39.0 / 40.0,
                ..sound_band()
            },
        ] {
            let judged = judge(&metrics, Some(&operators(0.01)), &bounds, true);
            assert!(matches!(judged.verdict, Verdict::Refused(_)), "{metrics:?}");
            assert!(!judged.marginal, "{metrics:?}");
        }

        // A kernel candidate's operators gate it; another module's gate it when compared.
        let judged = judge(&sound, Some(&operators(0.5)), &bounds, true);
        let Verdict::Refused(reason) = &judged.verdict else {
            panic!("an operator past its bound refuses");
        };
        assert!(reason.contains("add_rms_norm"), "{reason}");
        assert!(matches!(
            judge(&sound, None, &bounds, true).verdict,
            Verdict::Refused(_)
        ));
        assert_eq!(
            judge(&sound, None, &bounds, false).verdict,
            Verdict::Distribution
        );
        let unsupported = OperatorCheck {
            refused: Some("unsupported".into()),
            ..operators(0.0)
        };
        assert_eq!(
            judge(&sound, Some(&unsupported), &bounds, false).verdict,
            Verdict::Distribution
        );
        assert!(matches!(
            judge(&sound, Some(&unsupported), &bounds, true).verdict,
            Verdict::Refused(_)
        ));
    }

    #[test]
    fn a_refusal_just_past_the_ceiling_with_sound_distributions_is_marginal() {
        let bounds = ShadowBounds::default();
        let near = ProbeMetrics {
            l_inf: bounds.logit_ceiling * 1.1,
            ..sound_band()
        };
        let judged = judge(&near, Some(&operators(0.01)), &bounds, true);
        assert!(matches!(judged.verdict, Verdict::Refused(_)));
        assert!(judged.marginal);

        let operator = judge(&sound_band(), Some(&operators(0.022)), &bounds, true);
        assert!(operator.marginal);

        // Far past the ceiling, or with a distribution past its bound, is no marginal refusal.
        let far = ProbeMetrics {
            l_inf: bounds.logit_ceiling * 2.0,
            ..sound_band()
        };
        assert!(!judge(&far, Some(&operators(0.01)), &bounds, true).marginal);
        let unsound = ProbeMetrics {
            js_max: 0.1,
            ..near
        };
        assert!(!judge(&unsound, Some(&operators(0.01)), &bounds, true).marginal);
    }

    #[test]
    fn changing_speculative_options_remodels_the_shadow_candidate() {
        let base = testkit::serving::launch().engine_config.graph_options();
        assert!(same_model_options(&base, &base));

        let mut buckets_only = base.clone();
        buckets_only.max_logprobs = base.max_logprobs.saturating_add(1);
        assert!(same_model_options(&buckets_only, &base));

        let mut with_drafts = base.clone();
        with_drafts.num_draft_tokens = 3;
        assert!(!same_model_options(&with_drafts, &base));

        let mut synthetic = with_drafts.clone();
        synthetic.rejection_sample_method = proto::config::RejectionSampleMethod::Synthetic;
        synthetic.synthetic_acceptance_length = Some(3.25);
        assert!(!same_model_options(&synthetic, &with_drafts));

        let mut other_tau = synthetic.clone();
        other_tau.synthetic_acceptance_length = Some(3.0);
        assert!(!same_model_options(&other_tau, &synthetic));

        let mut probabilistic = with_drafts.clone();
        probabilistic.draft_sample_method = proto::config::DraftSampleMethod::Probabilistic;
        assert!(!same_model_options(&probabilistic, &with_drafts));

        let mut external_drafter = with_drafts.clone();
        external_drafter.drafter = Some("/tmp/drafter".to_owned());
        assert!(!same_model_options(&external_drafter, &with_drafts));
    }

    /// An engine's sandbox handle in `slot`, whose sandboxes run `program` and state their NCCL
    /// files in `section`.
    fn sandbox(slot: Slot, program: PathBuf, section: Option<ChildSection>) -> Arc<ShadowSandbox> {
        let launch = testkit::serving::launch();
        let serving = launch.engine_config.graph_options();
        let storage = StorageLaunch {
            socket: String::new(),
            deployment: launch.deployment.clone(),
            claim: Default::default(),
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: Default::default(),
        };
        Arc::new(ShadowSandbox {
            spec: Mutex::new(ShadowSpec {
                launch,
                storage,
                serving,
            }),
            program,
            section: section.map(Arc::new),
            slot: Mutex::new(slot),
            changed: Condvar::new(),
            resolving: Mutex::new(None),
            resolved: Condvar::new(),
            granting: Mutex::default(),
        })
    }

    /// A sandbox the test serves itself on `ipc`'s other end, beside a finished child process
    /// that stands for its process.
    fn served_child(ipc: UnixStream) -> ChildState {
        let (lifeline, _) = UnixStream::pair().unwrap();
        ChildState {
            child: Command::new("true").spawn().unwrap(),
            // No process group of its own to kill (`ChildState::kill_and_reap`).
            pid: 0,
            ipc,
            _lifeline: OwnedFd::from(lifeline),
            stderr: Arc::default(),
            section: None,
        }
    }

    /// An engine's sandbox handle whose sandbox is `ipc`'s other end, ready ([`served_child`]).
    fn served_sandbox(ipc: UnixStream) -> Arc<ShadowSandbox> {
        sandbox(Slot::Ready(served_child(ipc)), PathBuf::from("true"), None)
    }

    /// An engine's sandbox handle whose sandbox is `ipc`'s other end and has just started: the
    /// start's thread follows it ([`ShadowSandbox::attend`]) while the engine's schedulers are
    /// `idle` or not.
    fn starting_sandbox(ipc: UnixStream, idle: bool) -> Arc<ShadowSandbox> {
        let sandbox = sandbox(Slot::Spawning { pid: 0 }, PathBuf::from("true"), None);
        sandbox.serving_idle(idle);
        let attending = Arc::clone(&sandbox);
        std::thread::spawn(move || attending.attend(served_child(ipc)));
        sandbox
    }

    /// The next frame the engine sent its sandbox within `within`; `None` when it sent none.
    fn next_request(ipc: &mut UnixStream, within: Duration) -> Option<ShadowRequest> {
        read_frame_within(ipc, within).ok()
    }

    /// Waits up to five seconds for the sandbox handle's slot to satisfy `holds`.
    fn await_slot(sandbox: &ShadowSandbox, holds: impl Fn(&Slot) -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if holds(&service::lock(&sandbox.slot)) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }

    /// How long a test waits to see that the engine sends nothing: far longer than a frame takes
    /// to cross a socket pair.
    const QUIET: Duration = Duration::from_millis(300);

    /// A set-up sandbox's baseline is granted the GPUs only while no request runs or waits on
    /// the engine, and held again once one does: while the engine serves, the sandbox is told
    /// nothing, so its suite starts no step beside served requests.
    #[test]
    fn a_baseline_is_granted_the_gpus_only_while_the_engine_holds_no_request() {
        let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
        let sandbox = starting_sandbox(engine_end, false);
        write_frame(
            &mut sandbox_end,
            &ShadowFrame::Loaded {
                init_ms: 1,
                ranks: 4,
            },
        )
        .unwrap();
        assert!(await_slot(&sandbox, |slot| matches!(
            slot,
            Slot::Baseline { .. }
        )));
        assert!(
            next_request(&mut sandbox_end, QUIET).is_none(),
            "a sandbox was granted the GPUs while requests ran"
        );

        sandbox.serving_idle(true);
        assert!(matches!(
            next_request(&mut sandbox_end, QUIET),
            Some(ShadowRequest::Grant { forced: false })
        ));
        sandbox.serving_idle(true);
        sandbox.serving_idle(false);
        assert!(matches!(
            next_request(&mut sandbox_end, QUIET),
            Some(ShadowRequest::Hold)
        ));
        assert!(
            next_request(&mut sandbox_end, QUIET).is_none(),
            "the engine told the sandbox of a grant that did not change"
        );
        // The sandbox ends: its socket closes, and the start's thread reaps it.
        drop(sandbox_end);
        sandbox.close();
    }

    /// The sandbox is ready only once its baseline exists: a sandbox that is set up but whose
    /// baseline is pending verifies nothing, and becomes ready at its `Ready`.
    #[test]
    fn a_sandbox_is_ready_only_once_its_baseline_exists() {
        let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
        let sandbox = starting_sandbox(engine_end, true);
        write_frame(
            &mut sandbox_end,
            &ShadowFrame::Loaded {
                init_ms: 1,
                ranks: 4,
            },
        )
        .unwrap();
        assert!(matches!(
            next_request(&mut sandbox_end, QUIET),
            Some(ShadowRequest::Grant { forced: false })
        ));
        assert!(matches!(
            *service::lock(&sandbox.slot),
            Slot::Baseline { .. }
        ));

        write_frame(
            &mut sandbox_end,
            &ShadowFrame::Ready {
                suite_ms: 5000,
                held_ms: 0,
            },
        )
        .unwrap();
        assert!(await_slot(&sandbox, |slot| matches!(slot, Slot::Ready(_))));

        // A ready sandbox is told no grant any more: the socket carries the engine's requests.
        sandbox.serving_idle(false);
        assert!(next_request(&mut sandbox_end, QUIET).is_none());
        sandbox.close();
    }

    /// An update that needs the baseline while requests run grants it the GPUs at once and
    /// pays its suite: its verification reaches the sandbox only once the baseline exists, and
    /// a later baseline is again granted only while the engine is idle.
    #[test]
    fn an_update_grants_a_pending_baseline_the_gpus_under_load() {
        let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
        let sandbox = starting_sandbox(engine_end, false);
        let options = service::lock(&sandbox.spec).serving.clone();
        write_frame(
            &mut sandbox_end,
            &ShadowFrame::Loaded {
                init_ms: 1,
                ranks: 4,
            },
        )
        .unwrap();
        assert!(await_slot(&sandbox, |slot| matches!(
            slot,
            Slot::Baseline { .. }
        )));
        assert!(next_request(&mut sandbox_end, QUIET).is_none());

        let verifying = {
            let sandbox = Arc::clone(&sandbox);
            std::thread::spawn(move || {
                sandbox.verify(
                    2,
                    (options.clone(), options),
                    (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
                )
            })
        };
        assert!(matches!(
            next_request(&mut sandbox_end, QUIET),
            Some(ShadowRequest::Grant { forced: true })
        ));
        assert!(
            next_request(&mut sandbox_end, QUIET).is_none(),
            "the verification reached the sandbox before its baseline"
        );

        write_frame(
            &mut sandbox_end,
            &ShadowFrame::Ready {
                suite_ms: 5000,
                held_ms: 0,
            },
        )
        .unwrap();
        assert!(matches!(
            next_request(&mut sandbox_end, Duration::from_secs(5)),
            Some(ShadowRequest::Verify { generation: 2, .. })
        ));
        let outcome = VerifyOutcome {
            metrics: ProbeMetrics::default(),
            operator: None,
            verdict: Verdict::Strict,
            rechecked: false,
            chosen: Vec::new(),
            candidates: Vec::new(),
            baseline_chosen: Vec::new(),
            baseline_candidates: Vec::new(),
            forward_ms: 0,
        };
        write_frame(&mut sandbox_end, &ShadowFrame::Executing).unwrap();
        write_frame(&mut sandbox_end, &ShadowFrame::Verified(Box::new(outcome))).unwrap();
        verifying.join().unwrap().unwrap();

        // The update no longer waits: the grant is the engine's load's again.
        assert!(!service::lock(&sandbox.granting).forced);
        sandbox.close();
    }

    /// A rank's side that computes [`ToySide`]'s steps, meets the other ranks inside every step
    /// as a collective does, and counts its starts and steps; at step `hold_at` the engine's
    /// `Hold` reaches `grant` while the step computes.
    struct RankToy {
        toy: ToySide,
        meeting: Arc<std::sync::Barrier>,
        computed: Arc<std::sync::atomic::AtomicUsize>,
        hold: Option<(usize, Arc<Grant>)>,
    }

    impl ProbeSide for RankToy {
        fn start(&mut self, plan: &ProbePlan) -> Result<()> {
            self.computed
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.toy.start(plan)
        }

        fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
            if let Some((at, grant)) = &self.hold
                && *at == index
            {
                grant.set(false, false);
            }
            self.meeting.wait();
            self.computed
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.toy.step(plan, index)
        }

        fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
            self.toy.force(slot, futures)
        }
    }

    /// A baseline's suite starts nothing while the engine holds the GPUs, and a hold that
    /// arrives while a step computes stops every rank before the same next step, none inside a
    /// step the others do not join; granted again, the suite resumes where it stopped and
    /// computes what an unheld suite computes.
    #[test]
    fn a_held_baseline_starts_no_step_and_every_rank_resumes_where_it_stopped() {
        const RANKS: usize = 2;
        const HOLD_AT: usize = 3;
        let plan = Arc::new(ProbePlan::build(
            &shape(64, 1, 0),
            (16, &formula(ToySide::VOCABULARY as u32)),
        ));
        let unheld = run_steps(&mut ToySide::new(0.0), &plan, None)
            .unwrap()
            .unwrap();

        let grant = Arc::new(Grant::new(Duration::ZERO));
        grant.begin();
        let meeting = Arc::new(std::sync::Barrier::new(RANKS));
        let counts: Vec<Arc<std::sync::atomic::AtomicUsize>> =
            (0..RANKS).map(|_| Arc::default()).collect();
        let ranks: Vec<_> = counts
            .iter()
            .enumerate()
            .map(|(rank, computed)| {
                let side = RankToy {
                    toy: ToySide::new(0.0),
                    meeting: Arc::clone(&meeting),
                    computed: Arc::clone(computed),
                    hold: (rank == 0).then(|| (HOLD_AT, Arc::clone(&grant))),
                };
                let (grant, plan) = (Arc::clone(&grant), Arc::clone(&plan));
                std::thread::spawn(move || {
                    run_steps(
                        &mut Granted {
                            side,
                            grant: &grant,
                        },
                        &plan,
                        None,
                    )
                })
            })
            .collect();
        let computed = || -> Vec<usize> {
            counts
                .iter()
                .map(|count| count.load(std::sync::atomic::Ordering::SeqCst))
                .collect()
        };

        std::thread::sleep(QUIET);
        assert_eq!(computed(), [0; RANKS], "a held suite started");

        // Granted, every rank starts and computes up to the step the hold reached, inclusive.
        grant.set(true, false);
        let held_at = vec![1 + HOLD_AT + 1; RANKS];
        let deadline = Instant::now() + Duration::from_secs(5);
        while computed() != held_at && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(QUIET);
        assert_eq!(
            computed(),
            held_at,
            "the ranks did not stop before the same step"
        );

        grant.set(true, false);
        for rank in ranks {
            let outputs = rank.join().unwrap().unwrap().unwrap();
            assert_eq!(difference(&unheld, &outputs), 0.0);
            assert_eq!(outputs.steps.len(), unheld.steps.len());
        }
        assert!(grant.held() >= QUIET);
    }

    /// An unforced grant starts a baseline suite only once the engine has stayed idle for the
    /// quiet period, and a grant an update forces starts it at once: a request arriving within a
    /// short idle spell finds no probe step under way.
    #[test]
    fn a_baseline_starts_only_after_the_quiet_period_unless_an_update_forces_it() {
        const QUIET: Duration = Duration::from_millis(600);
        let plan = Arc::new(ProbePlan::build(
            &shape(64, 1, 0),
            (16, &formula(ToySide::VOCABULARY as u32)),
        ));
        let suite = |grant: &Arc<Grant>| {
            let (grant, plan) = (Arc::clone(grant), Arc::clone(&plan));
            std::thread::spawn(move || {
                grant.begin();
                let began = Instant::now();
                let mut side = Granted {
                    side: ToySide::new(0.0),
                    grant: &grant,
                };
                let outputs = run_steps(&mut side, &plan, None).unwrap().unwrap();
                (began.elapsed(), outputs)
            })
        };

        // An idle spell shorter than the quiet period starts nothing; one that lasts it does.
        let grant = Arc::new(Grant::new(QUIET));
        let unforced = suite(&grant);
        grant.set(true, false);
        std::thread::sleep(QUIET / 3);
        grant.set(false, false);
        std::thread::sleep(QUIET);
        assert!(
            !unforced.is_finished(),
            "a suite started within a short idle spell"
        );
        let granted = Instant::now();
        grant.set(true, false);
        let (_, outputs) = unforced.join().unwrap();
        assert!(granted.elapsed() >= QUIET);
        assert!(!outputs.steps.is_empty());

        // An update's grant does not wait.
        let grant = Arc::new(Grant::new(QUIET));
        grant.set(true, true);
        let (elapsed, _) = suite(&grant).join().unwrap();
        assert!(elapsed < QUIET / 2, "a forced grant waited {elapsed:?}");
    }

    /// The engine ending while a baseline is held ends the suite: no rank waits for a grant
    /// that cannot come.
    #[test]
    fn a_held_baseline_ends_with_the_engine() {
        let plan = ProbePlan::build(&shape(64, 1, 0), (16, &formula(ToySide::VOCABULARY as u32)));
        let grant = Grant::new(Duration::ZERO);
        grant.begin();
        grant.end();
        let ended = run_steps(
            &mut Granted {
                side: ToySide::new(0.0),
                grant: &grant,
            },
            &plan,
            None,
        );
        assert!(ended.is_err());
    }

    /// The engine's close ends a sandbox that is still starting, while the start's thread holds
    /// the handle as it waits for the sandbox's `Ready`, and leaves none of the NCCL files the
    /// sandbox stated as its communicators formed, nor those of a communicator it was forming: a
    /// sandbox the close left running would be ended by its daemon's signal to the engine's
    /// session, which no sandbox outlives to remove anything. The stand-in states one file it
    /// created in the section the engine lent it, as a sandbox's ranks state their proxies'
    /// pools, holds another open that it never states, as NCCL holds a file it is creating
    /// within a communicator's init, and never becomes ready.
    #[test]
    fn a_close_ends_a_starting_sandbox_and_removes_the_nccl_files_it_stated() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("stated");
        let segment = PathBuf::from(format!(
            "/dev/shm/nccl-evoserve-shadow-{}",
            std::process::id()
        ));
        let forming = PathBuf::from(format!(
            "/dev/shm/nccl-evoserve-forming-{}",
            std::process::id()
        ));
        let program = directory.path().join("sandbox");
        std::fs::write(
            &program,
            format!(
                "#!/bin/sh\n\
                 printf x > {segment}\n\
                 printf '%s\\n' {segment} | dd of=/proc/self/fd/${variable} bs={section} \
                 seek=1 conv=notrunc status=none\n\
                 exec 9<> {forming}\n\
                 echo $$ > {marker}.part && mv {marker}.part {marker}\n\
                 exec sleep 600\n",
                segment = segment.display(),
                forming = forming.display(),
                variable = service::shared_memory::VARIABLE,
                section = service::shared_memory::SECTION,
                marker = marker.display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(
            &program,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();
        let section = ChildSection::new(service::shared_memory::create().unwrap());
        let sandbox = sandbox(Slot::Empty, program, Some(section));

        ShadowSandbox::start(Arc::clone(&sandbox));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !marker.exists() {
            assert!(
                Instant::now() < deadline,
                "the stand-in did not state its file"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let pid: i32 = std::fs::read_to_string(&marker)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(segment.exists());
        assert!(matches!(
            *service::lock(&sandbox.slot),
            Slot::Spawning { .. }
        ));

        sandbox.close();
        let left: Vec<&PathBuf> = [&segment, &forming]
            .into_iter()
            .filter(|path| path.exists())
            .collect();
        let _ = std::fs::remove_file(&segment);
        let _ = std::fs::remove_file(&forming);
        assert!(left.is_empty(), "the close left the sandbox's {left:?}");
        // The sandbox was reaped: its id names no process, not even one that exited.
        // SAFETY: signal 0 checks for the process the test started and sends nothing.
        let probed = unsafe { libc::kill(pid, 0) };
        assert_eq!(probed, -1, "the sandbox is not reaped");
        assert!(matches!(*service::lock(&sandbox.slot), Slot::Closed));
    }

    /// The engine took generation 2's commit, and the preparation of generation 3 asked for its
    /// verification before the commit's job ended: the sandbox hears of the commit first, and
    /// judges generation 3 against generation 2 as its baseline, not against generation 1.
    #[test]
    fn a_verification_after_a_commit_is_judged_against_the_committed_generation() {
        let (engine_end, mut sandbox_end) = UnixStream::pair().unwrap();
        let sandbox = served_sandbox(engine_end);
        let options = service::lock(&sandbox.spec).serving.clone();

        // The sandbox's side: its baseline is the generation it last heard committed, and it
        // records which baseline each verification was judged against.
        let sandbox_side = std::thread::spawn(move || {
            let mut baseline = 1;
            let mut judged = Vec::new();
            loop {
                match read_frame::<ShadowRequest>(&mut sandbox_end) {
                    Ok(ShadowRequest::Commit { generation, .. }) => {
                        baseline = generation;
                        write_frame(&mut sandbox_end, &ShadowFrame::Ack).unwrap();
                    }
                    Ok(ShadowRequest::Discard { .. }) => {
                        write_frame(&mut sandbox_end, &ShadowFrame::Ack).unwrap();
                    }
                    Ok(ShadowRequest::Grant { .. } | ShadowRequest::Hold) => {}
                    Ok(ShadowRequest::Verify { generation, .. }) => {
                        judged.push((generation, baseline));
                        let outcome = VerifyOutcome {
                            metrics: ProbeMetrics::default(),
                            operator: None,
                            verdict: Verdict::Strict,
                            rechecked: false,
                            chosen: Vec::new(),
                            candidates: Vec::new(),
                            baseline_chosen: Vec::new(),
                            baseline_candidates: Vec::new(),
                            forward_ms: 0,
                        };
                        write_frame(&mut sandbox_end, &ShadowFrame::Executing).unwrap();
                        write_frame(&mut sandbox_end, &ShadowFrame::Verified(Box::new(outcome)))
                            .unwrap();
                    }
                    Ok(ShadowRequest::Shutdown) | Err(_) => return judged,
                }
            }
        });

        // The commit is taken; generation 3's verification starts before its job ends.
        sandbox.committing(2);
        let verifying = {
            let sandbox = Arc::clone(&sandbox);
            let options = options.clone();
            std::thread::spawn(move || {
                sandbox.verify(
                    3,
                    (options.clone(), options),
                    (ShadowBounds::default(), MIN_FORWARD_TIMEOUT),
                )
            })
        };
        // Long enough for a verification that does not wait to reach the sandbox first.
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            !verifying.is_finished(),
            "the verification ran before the commit"
        );

        // The commit's job ends.
        sandbox.commit(2, options);
        verifying.join().unwrap().unwrap();
        drop(sandbox);

        assert_eq!(sandbox_side.join().unwrap(), vec![(3, 2)]);
    }

    #[test]
    fn profile_share_broadcasts_to_followers_and_wakes_on_early_lead_drop() {
        let share = Arc::new(ProfileShare::<String>::new());
        let followers: Vec<_> = (0..3)
            .map(|_| {
                let share = Arc::clone(&share);
                std::thread::spawn(move || share.wait())
            })
            .collect();
        let guard = LeadGuard::new(Arc::clone(&share));
        guard.complete("shared-profile".to_owned());
        for handle in followers {
            assert_eq!(handle.join().unwrap().as_deref(), Ok("shared-profile"));
        }

        // Dropping LeadGuard without calling complete must wake waiting followers with an error.
        let aborted = Arc::new(ProfileShare::<String>::new());
        let waiting = {
            let aborted = Arc::clone(&aborted);
            std::thread::spawn(move || aborted.wait())
        };
        let guard = LeadGuard::new(Arc::clone(&aborted));
        drop(guard);
        assert!(waiting.join().unwrap().is_err());
    }

    #[test]
    fn collect_rank_results_preserves_order_and_escalates_poisoned_failures() {
        let ok = collect_rank_results(vec![Ok(10_u32), Ok(20), Ok(30)]).unwrap();
        assert_eq!(ok, vec![10, 20, 30]);

        let clean = collect_rank_results::<u32>(vec![
            Ok(1),
            Err(Failure::clean("rank 1 clean")),
            Err(Failure::clean("rank 2 clean")),
        ])
        .unwrap_err();
        assert!(!clean.poisoned);
        assert_eq!(clean.reason, "rank 1 clean");

        // A poisoned failure on a later rank must override an earlier clean failure so the sandbox
        // exits rather than continuing with a faulted device context.
        let poisoned = collect_rank_results::<u32>(vec![
            Err(Failure::clean("rank 0 clean")),
            Err(Failure::poisoned("rank 1 poisoned")),
            Ok(2),
        ])
        .unwrap_err();
        assert!(poisoned.poisoned);
        assert_eq!(poisoned.reason, "rank 1 poisoned");
    }
}
