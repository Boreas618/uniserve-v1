//! The engine's resident shadow sandbox: a process of its own in which a generation update is
//! verified before anything of it reaches the serving engine.
//!
//! An engine whose ranks all lie on its host starts the sandbox once its own start ended, and
//! ends that start only once the sandbox holds its baseline ([`ShadowSandbox::spawn`],
//! [`ShadowSandbox::baseline_ready`]), so a deployment that converged to the engine serves with
//! no sandbox setup or baseline suite left to compute beside its requests: the same executable, as `hlse engine --shadow-worker`, which
//! loads every rank of the engine through the engine's own start ([`super::ranks::load_ranks`]
//! onto `Backing::Shadow`, then [`super::ranks::open_shadow_ranks`]), so its communicators, their
//! symmetric buffers, its expert union and its content context are the engine's, whatever the
//! deployment's parallel shape. What it holds of its own is small: the serving epoch's weights
//! mapped read-only from the Storage Server, an arena in its own memory that holds the blocks of
//! its probe slots, which it places itself as the buffer pool would ([`super::ranks::probe_placement`]), one
//! region per rank, one comparison region per rank that a per-operator comparison carves its
//! shadow outputs from ([`super::ranks::shadow_comparison`]), and no CUDA graph.
//!
//! The sandbox computes a fixed probe suite ([`probes::ProbePlan`]) of the serving generation once, at
//! its start, and keeps its outputs as the baseline: prompts with partial tiles, decodes of one
//! and several rows, a long prompt past a sparse attention's top-k, and a speculating
//! deployment's verifications. Its prompts read coherent passages of technical reasoning and
//! code as the checkpoint's tokenizer encodes them ([`probes::tokenize_probe_passages`]), so the model
//! computes on text of the kind it serves.
//!
//! The baseline's suite computes only while the engine grants it the GPUs. Without MPS the
//! engine's and the sandbox's contexts time-slice every device they share, so a suite computed
//! beside served requests slows their steps. At the engine's start the grant is forced: the
//! engine serves nothing yet, and its start ends once the baseline exists. A sandbox started
//! while the engine serves (after one failed, or by a standby that gave its device memory back
//! while it parked) is paced instead. The sandbox's setup (its process, contexts,
//! communicators, modules and the read-only weights) ends with [`ShadowFrame::Loaded`]; its
//! baseline then passes each probe step only under the engine's grant ([`worker::Grant`]): `ShadowRequest::Grant` while every scheduler of the engine holds no request
//! (`scheduler::Output::Idle`), or once an update needs the baseline ([`ShadowSandbox::verify`]),
//! which then pays the suite as it pays its candidate's; `ShadowRequest::Hold` once a request
//! arrives, which stops the suite before its next step. A step a request interrupts runs to its
//! end under load, so an unforced grant starts a step only once the engine has stayed idle for a
//! quiet period long compared with the suite's measured probe steps ([`worker::QUIET_STEPS`],
//! [`worker::QUIET_FLOOR`]). The sandbox is ready
//! ([`ShadowFrame::Ready`]) only once its baseline exists. What the suite computes does not
//! depend on when its steps run: a held suite resumes where it stopped.
//!
//! To verify a candidate generation ([`ShadowSandbox::verify`]) the sandbox compiles and loads
//! the modules the candidate's probe steps launch (through the compile cache, which the engine's
//! preparation then finds them in), runs the suite with them on every rank at once, and judges
//! the candidate under the engine's bounds (`worker_config.shadow`, [`judge::judge`]): the largest
//! relative difference of its logits from the baseline's, the distributions they give
//! ([`judge::ProbeMetrics`]: Jensen–Shannon divergence, L1 distance, the change of the most likely
//! token's log-probability, near ties), and, past the strict bound, a comparison of every call
//! of a function the candidate changes, computed by both sides on the step that differed most
//! (`ops::comparison`, [`worker::Session::compare_operators`]), which also names the operator a refused
//! candidate diverged at. A run whose candidate chose another token than the baseline, or whose
//! proposer wrote other drafts, is teacher-forced back onto the baseline's next inputs (the
//! token and, in a deployment that speculates, the drafts a verification reads after it), and a
//! commit of such a candidate computes its baseline again, free-running.
//!
//! The engine watches the sandbox in two phases: compiling and loading the candidate within
//! [`COMPILE_TIMEOUT`], then its probe forwards within the update's `compare_timeout`. A
//! sandbox that misses either, crashes, or reports a fault of its device is killed with its
//! process group and replaced in the background. One that sent no frame within its bound is
//! first diagnosed: the failure states each of its threads' `/proc` states and where each rank
//! stands ([`progress`]: its phase, probe step, module and last call launched). The update
//! fails, and the serving engine is untouched either way. A commit makes the candidate the
//! sandbox's baseline, and a discard drops it.
//!
//! The sandbox's communicators keep NCCL files linked in `/dev/shm` as the engine's do, and the
//! sandbox never destroys them: it ends at once however it ends. It states them as they form in
//! the section of the engine's shared memory file the engine lends it
//! (`service::shared_memory::ChildSection`), and the engine removes them each time it reaped a
//! sandbox; the engine's orderly close ends its sandbox, starting or serving, before it reports
//! `Stopped` ([`ShadowSandbox::close`]), and should the engine end first, its daemon's release of
//! the engine's file removes them with the engine's own.

mod group;
mod judge;
mod member;
mod probes;
mod progress;
mod published;
#[cfg(test)]
mod tests;
mod worker;

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use proto::config::{EngineArgs, GraphOptions, ShadowBounds};
use serde::{Deserialize, Serialize};
use service::shared_memory::ChildSection;

use crate::memory::client::StorageLaunch;

pub(crate) use self::judge::Verdict;
use self::judge::{OperatorCheck, ProbeMetrics};
pub(crate) use self::member::ShadowMember;
pub(crate) use self::worker::run_shadow_worker;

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

/// What the engine hands a process of the sandbox at its start, in a sealed file: the launch of
/// the engine of its host, the Storage Server it maps the serving weights from, the graph options
/// the serving generation was made with, and its role among the sandbox's processes.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ShadowSpec {
    launch: EngineArgs,
    storage: StorageLaunch,
    serving: GraphOptions,
    role: Role,
}

/// A process's role in its sandbox ([`group`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
enum Role {
    /// Every rank of the engine lies on its host: the sandbox is this one process.
    Alone,
    /// The leader of sandbox `instance`, whose ranks span hosts: it holds the scheduler node's
    /// ranks and speaks with the engine. It accepts its `members` on the listener at descriptor
    /// `link`, and its ranks' rendezvous, reached at `rendezvous`, on the listener at descriptor
    /// `ranks`; the engine bound both before any process of the sandbox started.
    Leader {
        instance: u64,
        members: usize,
        link: i32,
        ranks: i32,
        rendezvous: String,
    },
    /// The member of sandbox `instance` that holds a peer's ranks, from `first_rank` on: it
    /// reaches its leader at `link` and its ranks' rendezvous at `rendezvous`.
    Member {
        instance: u64,
        first_rank: u32,
        link: String,
        rendezvous: String,
    },
}

/// What a peer's engine starts the member of a sandbox across hosts with
/// ([`ShadowMember::start`]): the sandbox's instance, where its leader accepts members and where
/// its ranks meet, and the graph options of the generation the sandbox computes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemberStart {
    pub instance: u64,
    pub link: String,
    pub rendezvous: String,
    pub serving: Box<GraphOptions>,
}

/// What starts and ends the members of the scheduler node's sandbox on its peers' hosts: the
/// engine relays each to every peer, whose engine starts or ends its member
/// ([`ShadowMember`]).
pub(crate) trait MemberHosts: Send + Sync {
    /// Starts the member of sandbox `start.instance` on every peer's host.
    ///
    /// # Errors
    ///
    /// A peer that cannot be asked, or whose member does not start.
    fn start_members(&self, start: &MemberStart) -> Result<()>;

    /// Ends the member of sandbox `instance` on every peer's host, once its leader ended.
    fn end_members(&self, instance: u64);
}

/// A request of the engine to its sandbox.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum ShadowRequest {
    /// The GPUs are the sandbox's: no request runs or waits on the engine, or, `forced`, an update
    /// needs the baseline. A baseline suite computes its next probe step and those after it: at
    /// once when forced, else once the engine has stayed idle for the quiet period ([`worker::Grant`]).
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
    /// Compare the baseline with the one the engine of the epoch `predecessor` published, which
    /// this engine succeeds, under `bounds` ([`ShadowFrame::Succeeded`]).
    Succeed {
        predecessor: u64,
        bounds: ShadowBounds,
    },
    /// Answer where every rank stands now ([`ShadowFrame::Diagnosis`]): the sandbox's reader
    /// thread answers it whatever the ranks compute, so the engine asks before it kills a
    /// sandbox that sent no frame within a bound.
    Diagnose,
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
    /// The comparison with the predecessor epoch's baseline ended.
    Succeeded(Box<Succession>),
    /// A commit or a discard ended.
    Ack,
    /// A request failed: `poisoned` when the sandbox's device context may be faulted, after
    /// which the sandbox ends and the engine starts another.
    Failed { reason: String, poisoned: bool },
    /// Where every rank stands, in rank order, and the hosts of the sandbox's processes that did
    /// not answer: the answer to `ShadowRequest::Diagnose`.
    Diagnosis {
        standings: Vec<progress::Standing>,
        silent: Vec<String>,
    },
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
    /// marginally ([`judge::Judgement::marginal`]).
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
    /// How many times the sandbox opened a model for the candidate, over every rank, meta opens
    /// included: none for a candidate of the serving modules with other kernel sources, which
    /// replaces modules in the serving model.
    pub(crate) opens: u64,
}

/// How an epoch update's target compares with the epoch it succeeds ([`ShadowSandbox::succeed`]):
/// the target's probe suite, forced onto the predecessor's choices, judged against the baseline
/// the predecessor's sandbox published, or why the two suites are not compared.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum Succession {
    /// The suites compared: the metrics over every rank that computes logits, the verdict
    /// under the engine's bounds, and when the two epochs' parallel layouts differ, that their
    /// reductions run in another order (`published::Identity::reordered`).
    Judged {
        metrics: ProbeMetrics,
        verdict: Verdict,
        reordered: Option<String>,
    },
    /// Why the suites were not compared: another checkpoint, tokenizer or probe suite, or no
    /// baseline of the predecessor on a host of the target's.
    Uncompared(String),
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
    /// For the leader of a sandbox across hosts, what ends its members and its instance: they
    /// end once it was reaped.
    members: Option<(Arc<dyn MemberHosts>, u64)>,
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
    /// A leader's members end with it: each peer's engine kills and reaps its member and removes
    /// its NCCL files likewise ([`ShadowMember::end`]).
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
        if let Some((hosts, instance)) = self.members.take() {
            hosts.end_members(instance);
        }
    }

    /// Where the sandbox stalled, for the report of `error`, a read of its socket that failed:
    /// empty unless the read found no frame within its bound ([`Silent`]). Then, before the
    /// sandbox is killed, the state of each of its threads (`/proc`), which names a host thread
    /// that waits and what it waits in, and the sandbox's own answer of where every rank stands
    /// (`ShadowRequest::Diagnose`), which its reader thread gives whatever the ranks compute.
    fn diagnosis(&mut self, error: &anyhow::Error) -> String {
        if error.downcast_ref::<Silent>().is_none() {
            return String::new();
        }
        let threads = thread_states(self.pid);
        let ranks = match self.standings() {
            Ok((standings, silent)) => standings
                .iter()
                .map(|standing| format!("\n  {standing}"))
                .chain(
                    silent
                        .iter()
                        .map(|host| format!("\n  the process on {host}: no answer")),
                )
                .collect::<String>(),
            Err(error) => format!("\n  no answer: {error:#}"),
        };
        format!("\n--- shadow sandbox ranks ---{ranks}{threads}")
    }

    /// Asks the sandbox where every rank stands ([`ShadowRequest::Diagnose`]). A frame the
    /// sandbox sent late, before the answer, is passed over: the request it answers has
    /// failed already.
    ///
    /// # Errors
    ///
    /// A request that cannot be written, or no answer within [`REPLY_TIMEOUT`].
    fn standings(&mut self) -> Result<(Vec<progress::Standing>, Vec<String>)> {
        write_frame(&mut self.ipc, &ShadowRequest::Diagnose)?;
        let deadline = Instant::now() + REPLY_TIMEOUT;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match read_frame_within(&mut self.ipc, left.max(Duration::from_millis(1)))? {
                ShadowFrame::Diagnosis { standings, silent } => return Ok((standings, silent)),
                late => tracing::info!(frame = ?late, "a late frame of the shadow sandbox"),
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
    /// For an engine whose ranks span hosts, what starts and ends the members of each sandbox on
    /// the peers' hosts ([`group`]); `None` when every rank lies on this host.
    members: Option<Arc<dyn MemberHosts>>,
    /// The instance number of the last sandbox started across hosts.
    instances: std::sync::atomic::AtomicU64,
    /// Why the last start of a sandbox failed, which an update that waited for it reports.
    failed: Mutex<Option<String>>,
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
    /// checkpoint's weights. An engine whose ranks span hosts runs one across the same hosts
    /// ([`group`]).
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        !launch.devices.is_empty()
            && launch.engine_config.load.format != "dummy"
            && !launch.engine_config.parallel.worker_groups.is_empty()
    }

    /// Starts the sandbox of an engine of `launch` on a thread of its own, over the Storage
    /// Server `storage`, computing the serving generation of graph options `serving`: the
    /// engine goes on meanwhile, and waits for the baseline where it must
    /// ([`Self::baseline_ready`]). `idle` states whether every scheduler of the engine holds no
    /// request now; each change reaches [`Self::serving_idle`]. An engine whose ranks span hosts
    /// passes `members`, which starts each sandbox's members on the peers' hosts.
    pub(crate) fn spawn(
        launch: EngineArgs,
        storage: StorageLaunch,
        serving: GraphOptions,
        idle: bool,
        members: Option<Arc<dyn MemberHosts>>,
    ) -> Arc<Self> {
        let sandbox = Arc::new(Self {
            spec: Mutex::new(ShadowSpec {
                launch,
                storage,
                serving,
                role: Role::Alone,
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
            members,
            instances: std::sync::atomic::AtomicU64::new(0),
            failed: Mutex::new(None),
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
    /// and after a sandbox failed. The slot is spawning from the call on, so a wait for the
    /// baseline that follows at once ([`Self::baseline_ready`]) waits for this start rather than
    /// spawning another.
    fn start(sandbox: Arc<Self>) {
        {
            let mut slot = service::lock(&sandbox.slot);
            if !matches!(*slot, Slot::Empty) {
                return;
            }
            *slot = Slot::Spawning { pid: 0 };
        }
        let starting = Arc::clone(&sandbox);
        let started = std::thread::Builder::new()
            .name("shadow-start".to_owned())
            .spawn(move || {
                let sandbox = starting;
                let spec = service::lock(&sandbox.spec).clone();
                let child = match sandbox.spawn_child(&spec) {
                    Ok(child) => child,
                    Err(error) => {
                        tracing::warn!(error = %format!("{error:#}"), "the shadow sandbox did not start");
                        sandbox.record_failure(&error);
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
            let mut slot = service::lock(&sandbox.slot);
            if matches!(*slot, Slot::Spawning { pid: 0 }) {
                *slot = Slot::Empty;
            }
            sandbox.changed.notify_all();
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
                    self.record_failure(&error);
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
                self.record_failure(&error);
                child.kill_and_reap();
                *slot = Slot::Empty;
            }
        }
        self.changed.notify_all();
    }

    /// Keeps `error`, why a sandbox's start failed, for an update that waits for it.
    fn record_failure(&self, error: &anyhow::Error) {
        *service::lock(&self.failed) = Some(format!("{error:#}"));
    }

    /// Starts a sandbox of `spec` ([`spawn_child`]). Across hosts, the sandbox's leader is
    /// started here with the two listeners its members and its ranks' rendezvous are reached at,
    /// bound first at the scheduler node's address as the epoch's own rendezvous is, and every
    /// peer is then asked to start its member, which reaches them ([`MemberHosts`]).
    ///
    /// # Errors
    ///
    /// A listener that cannot be bound, a leader that does not spawn, or a member that does not
    /// start, after which the leader is killed.
    fn spawn_child(&self, spec: &ShadowSpec) -> Result<ChildState> {
        let Some(hosts) = &self.members else {
            let spec = ShadowSpec {
                role: Role::Alone,
                ..spec.clone()
            };
            return spawn_child(&spec, &self.program, self.section.as_ref(), &[]);
        };
        let world = spec
            .launch
            .world
            .as_ref()
            .context("a shadow sandbox across hosts serves an engine of no world")?;
        // The scheduler node's address as its peers reach it: the host of the epoch's own
        // rendezvous.
        let (host, _) = world
            .store
            .rsplit_once(':')
            .with_context(|| format!("the epoch's rendezvous {} names no host", world.store))?;
        let bind = || {
            std::net::TcpListener::bind((host.trim_start_matches('[').trim_end_matches(']'), 0))
                .with_context(|| format!("binding a listener of the shadow sandbox at {host}"))
        };
        let endpoint = |listener: &std::net::TcpListener| -> Result<String> {
            Ok(format!("{host}:{}", listener.local_addr()?.port()))
        };
        let (link, ranks) = (bind()?, bind()?);
        let instance = self
            .instances
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        let start = MemberStart {
            instance,
            link: endpoint(&link)?,
            rendezvous: endpoint(&ranks)?,
            serving: Box::new(spec.serving.clone()),
        };
        let leader = ShadowSpec {
            role: Role::Leader {
                instance,
                members: world.peers as usize,
                link: link.as_raw_fd(),
                ranks: ranks.as_raw_fd(),
                rendezvous: start.rendezvous.clone(),
            },
            ..spec.clone()
        };
        let mut child = spawn_child(
            &leader,
            &self.program,
            self.section.as_ref(),
            &[link.as_raw_fd(), ranks.as_raw_fd()],
        )?;
        // The leader holds the listeners from here on.
        drop((link, ranks));
        child.members = Some((Arc::clone(hosts), instance));
        if let Err(error) = hosts.start_members(&start) {
            child.kill_and_reap();
            return Err(error.context("starting the shadow sandbox's members on the peers' hosts"));
        }
        tracing::info!(
            instance,
            members = world.peers,
            link = start.link,
            rendezvous = start.rendezvous,
            "the shadow sandbox spans hosts: its members start on the peers' hosts"
        );
        Ok(child)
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
                    "the shadow sandbox did not compile and load generation {generation}: \
                     {error:#}{}{}",
                    child.diagnosis(&error),
                    child.stderr_tail()
                )
            })?;
            let last = match first {
                ShadowFrame::Executing => read_frame_within(&mut child.ipc, forward_timeout)
                    .map_err(|error| {
                        anyhow!(
                            "the shadow sandbox's probe forwards of generation {generation} did \
                             not end: {error:#}{}{}",
                            child.diagnosis(&error),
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

    /// Compares the sandbox's baseline with the one the engine of epoch `predecessor` published,
    /// which this engine succeeds, under `bounds`: the sandbox reads the predecessor's baseline
    /// on its hosts, runs its suite once more forced onto the predecessor's choices, and judges
    /// it as it judges a candidate generation (`published`). The suite's forwards end within
    /// `forward_timeout`.
    ///
    /// # Errors
    ///
    /// A sandbox that holds no baseline, fails or misses its bound, which is killed and replaced
    /// in the background.
    pub(crate) fn succeed(
        self: &Arc<Self>,
        predecessor: u64,
        (bounds, forward_timeout): (ShadowBounds, Duration),
    ) -> Result<Succession> {
        // Reading the predecessor's baseline from the Storage Server comes before the forwards.
        let bound = forward_timeout.max(MIN_FORWARD_TIMEOUT) + REPLY_TIMEOUT;
        let mut slot = self.ready()?;
        let succeeded = (|| -> Result<Succession> {
            let Slot::Ready(child) = &mut *slot else {
                bail!("the shadow sandbox is not running");
            };
            let request = ShadowRequest::Succeed {
                predecessor,
                bounds,
            };
            write_frame(&mut child.ipc, &request).with_context(|| {
                format!(
                    "asking the shadow sandbox to compare with epoch {predecessor}{}",
                    child.stderr_tail()
                )
            })?;
            let answer = read_frame_within(&mut child.ipc, bound).map_err(|error| {
                anyhow!(
                    "the shadow sandbox's comparison with epoch {predecessor} did not end:                      {error:#}{}{}",
                    child.diagnosis(&error),
                    child.stderr_tail()
                )
            })?;
            match answer {
                ShadowFrame::Succeeded(succession) => Ok(*succession),
                ShadowFrame::Failed { reason, .. } => Err(anyhow!(
                    "the shadow sandbox failed to compare with epoch {predecessor}: {reason}{}",
                    child.stderr_tail()
                )),
                other => bail!("the shadow sandbox answered a comparison with {other:?}"),
            }
        })();
        if let Err(error) = &succeeded {
            self.replace(slot, 0, error);
        }
        succeeded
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

    /// Waits until the sandbox holds its baseline, its suite granted the GPUs whatever the load
    /// ([`Self::ready`]): what an engine does before its start ends, so the sandbox's setup and
    /// its baseline suite run before the engine serves, and none of it computes beside the
    /// requests the engine serves once the deployment converged to it.
    ///
    /// # Errors
    ///
    /// As [`Self::ready`]: a closed sandbox, one that does not start, or one whose baseline does
    /// not compute within [`COMPILE_TIMEOUT`]. The engine serves without it then, and the next
    /// update starts another.
    pub(crate) fn baseline_ready(self: &Arc<Self>) -> Result<()> {
        self.ready().map(drop)
    }

    /// The slot once a sandbox serves and holds its baseline. The update that asks needs the
    /// baseline now: a sandbox whose baseline waits for idle GPUs is granted them whatever the
    /// load ([`Self::force`]), a starting one is waited for, and one is started when none runs.
    ///
    /// # Errors
    ///
    /// A closed sandbox, one that does not start, or one whose baseline the grant does not bring
    /// within [`COMPILE_TIMEOUT`], which is killed (its start's thread reaps it).
    fn ready(self: &Arc<Self>) -> Result<std::sync::MutexGuard<'_, Slot>> {
        self.force(true);
        let ready = self.baseline();
        self.force(false);
        ready
    }

    /// The slot once a sandbox holds its baseline ([`Self::ready`]), the grant forced: a sandbox
    /// is started as at the engine's start when none runs ([`Self::start`]), and waited for.
    fn baseline(self: &Arc<Self>) -> Result<std::sync::MutexGuard<'_, Slot>> {
        let mut slot = service::lock(&self.slot);
        let mut granted_at: Option<Instant> = None;
        let mut started = false;
        loop {
            // The sandbox whose baseline is pending; `None` while a sandbox's setup runs.
            let pending = match *slot {
                Slot::Empty if !started => {
                    started = true;
                    *service::lock(&self.failed) = None;
                    drop(slot);
                    Self::start(Arc::clone(self));
                    slot = service::lock(&self.slot);
                    continue;
                }
                Slot::Empty => {
                    let failed = service::lock(&self.failed).clone();
                    bail!(
                        "the shadow sandbox did not start: {}",
                        failed
                            .as_deref()
                            .unwrap_or("its start ended with no sandbox")
                    );
                }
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
                        // The start's thread reads the sandbox's socket: the threads' states are
                        // what this one can read of where it stalled. Its socket ends with it,
                        // and the start's thread reaps it.
                        let threads = thread_states(pid);
                        kill_group(pid, self.section.as_deref());
                        bail!(
                            "the shadow sandbox did not compute its baseline within {}s of an \
                             update's grant{threads}",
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
            Slot::Ready(_) => Ok(slot),
            _ => bail!("the shadow sandbox is closed"),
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
            "the shadow sandbox was not set up: {error:#}{}{}",
            child.diagnosis(&error),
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
            "the shadow sandbox did not compute its baseline: {error:#}{}{}",
            child.diagnosis(&error),
            child.stderr_tail()
        ),
    }
}

/// Starts the sandbox of `spec` as `PROGRAM engine --shadow-worker SPEC --shadow-ipc IPC
/// --lifeline LIFELINE` ([`spawn_process`]), with its end of a socket pair with this process as
/// IPC, and the descriptors `listeners` (a leader's, [`Role::Leader`]) inherited at the same
/// numbers.
fn spawn_child(
    spec: &ShadowSpec,
    program: &Path,
    section: Option<&Arc<ChildSection>>,
    listeners: &[i32],
) -> Result<ChildState> {
    let (ipc, theirs) = UnixStream::pair().context("making the sandbox's socket pair")?;
    let process = spawn_process(spec, program, section, Some(theirs.as_raw_fd()), listeners)?;
    drop(theirs);
    Ok(ChildState {
        child: process.child,
        pid: process.pid,
        ipc,
        _lifeline: process.lifeline,
        stderr: process.stderr,
        section: section.cloned(),
        members: None,
    })
}

/// A process of the sandbox as [`spawn_process`] started it.
struct Spawned {
    child: Child,
    pid: i32,
    /// The write end of the process's lifeline: it ends once this process does, which closes it
    /// whatever way this process ends.
    lifeline: OwnedFd,
    /// The end of its standard error, which a failure quotes.
    stderr: Arc<Mutex<VecDeque<u8>>>,
}

/// Starts a process of the sandbox of `spec` as `PROGRAM engine --shadow-worker SPEC
/// [--shadow-ipc IPC] --lifeline LIFELINE`, `program` being the engine's own image, as the leader
/// of a process group of its own, so killing the group ends the compilers it started too. `ipc`
/// is its end of its socket to the engine, which a member has none of, and `inherited` are
/// further descriptors it inherits at the same numbers. Its lifeline is a pipe whose write end
/// this process keeps: the sandbox ends once this process does, however it ends. It states its
/// NCCL files in `section` ([`ChildSection`]), which it inherits.
fn spawn_process(
    spec: &ShadowSpec,
    program: &Path,
    section: Option<&Arc<ChildSection>>,
    ipc: Option<i32>,
    inherited: &[i32],
) -> Result<Spawned> {
    let encoded = service::msgpack::encode(spec).context("encoding the sandbox's specification")?;
    let spec_file = sealed_file(&encoded).context("writing the sandbox's specification")?;

    let service::Lifeline {
        read: lifeline_read,
        write: lifeline_write,
    } = service::Lifeline::new().context("making the sandbox's lifeline")?;

    let mut kept = vec![spec_file.as_raw_fd(), lifeline_read.as_raw_fd()];
    kept.extend(ipc);
    kept.extend_from_slice(inherited);
    let mut command = Command::new(program);
    if let Some(section) = section {
        section.inherit(&mut command);
    }
    command
        .arg("engine")
        .arg("--shadow-worker")
        .arg(spec_file.as_raw_fd().to_string());
    if let Some(ipc) = ipc {
        command.arg("--shadow-ipc").arg(ipc.to_string());
    }
    command
        .arg("--lifeline")
        .arg(lifeline_read.as_raw_fd().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // SAFETY: the closure calls only async-signal-safe functions (`setpgid`, `fcntl`).
    unsafe {
        command.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            for &descriptor in &kept {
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
    drop((spec_file, lifeline_read));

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
    Ok(Spawned {
        child,
        pid,
        lifeline: lifeline_write,
        stderr,
    })
}

/// A sealed anonymous memory file holding `bytes`, positioned at its start.
fn sealed_file(bytes: &[u8]) -> Result<OwnedFd> {
    service::sealed_memfd(c"hlse-shadow-spec", bytes).context("creating sealed shadow spec")
}

/// Writes `value` as one frame: its length, four bytes little-endian, then its MessagePack. The
/// engine's socket to its sandbox and the links between a sandbox's processes
/// ([`group`]) carry the same frames.
fn write_frame<T: Serialize>(stream: &mut impl Write, value: &T) -> Result<()> {
    let payload = service::msgpack::encode(value).context("encoding a sandbox frame")?;
    let length = u32::try_from(payload.len()).context("a sandbox frame past 4 GiB")?;
    stream.write_all(&length.to_le_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

/// Reads one frame ([`write_frame`]).
fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut impl Read) -> Result<T> {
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
///
/// # Errors
///
/// [`Silent`] when no frame arrived within `timeout`, else what reading the frame fails with.
fn read_frame_within<T: for<'de> Deserialize<'de>>(
    stream: &mut UnixStream,
    timeout: Duration,
) -> Result<T> {
    stream.set_read_timeout(Some(timeout))?;
    let read = read_frame(stream);
    let _ = stream.set_read_timeout(None);
    // A read that times out fails with `EAGAIN` (`SO_RCVTIMEO`), which says nothing of a bound.
    read.map_err(|error| {
        let kind = error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind);
        match kind {
            Some(std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                Silent(timeout).into()
            }
            _ => error,
        }
    })
}

/// The sandbox sent no frame within the bound it holds.
#[derive(Debug)]
struct Silent(Duration);

impl std::fmt::Display for Silent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no frame within {}s", self.0.as_secs())
    }
}

impl std::error::Error for Silent {}

/// The state of every thread of the sandbox `pid` as `/proc/PID/task/TID` states it: its name
/// (`comm`; a rank's thread is `shadow-rank-N`), its scheduler state (`stat`), the kernel
/// function it sleeps in (`wchan`) and the system call it is blocked in with its arguments
/// (`syscall`). Threads alike in all of them are one line with their count. Empty when the
/// process's threads cannot be read.
fn thread_states(pid: i32) -> String {
    let task = PathBuf::from(format!("/proc/{pid}/task"));
    let Ok(entries) = std::fs::read_dir(&task) else {
        return String::new();
    };
    let read = |tid: &std::ffi::OsStr, file: &str| {
        std::fs::read_to_string(task.join(tid).join(file))
            .map(|text| text.trim().to_owned())
            .unwrap_or_default()
    };
    let mut alike: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for entry in entries.flatten() {
        let tid = entry.file_name();
        // The state follows the name in `stat`, which is parenthesized and may hold spaces.
        let stat = read(&tid, "stat");
        let state = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .unwrap_or("?")
            .to_owned();
        let line = format!(
            "{} {state} wchan={} syscall={}",
            read(&tid, "comm"),
            read(&tid, "wchan"),
            read(&tid, "syscall"),
        );
        *alike.entry(line).or_default() += 1;
    }
    let lines: String = alike
        .into_iter()
        .map(|(line, count)| format!("\n  {count} x {line}"))
        .collect();
    format!("\n--- shadow sandbox threads ---{lines}")
}
