//! In-process full-SM least-priority sanitizer worker.
//!
//! Runs directly inside `hlse engine` on isolated thread-scoped [`ops::SourceScope`],
//! [`platform::StreamScope`], [`platform::private::PrivateScope`], and [`CancelSignal`] contexts:
//! - Full physical SMs on the shared `PrimaryContext` with hardware least-priority CUDA streams
//!   (`Stream::with_sanitizer_priority`) and least-priority NCCL collectives (`Group::with_least_priority`).
//! - CUDA-graphed replay (`Graphs::run_shadow_graphed` under `GroupMode::GraphSubmit`) on decode
//!   and repeated buckets with shared-`GroupHold` eager fallback.
//! - Zero-copy read-only shared `WeightStore` and warm shared `Compiler` (`CUlibrary` / `StageCache`).
//! - Authoritative Storage Server `Item::Sanitizer` accounting: every byte reserved at its exact
//!   size and admitted against the GPU's room, a refusal stating what the GPU lacked.
//! - Real `ReplayBuffer` batches only, pinned Gen 0 `GoldenRef`, `0x7FC0_0000` `PoisonPool`,
//!   isomorphic cryptographic skip-reverification, and scoped orderly teardown (never calling
//!   `reclaim::begin_discard()` or `PrimaryContext::reset_all()`).

mod candidate;
mod memory;
mod modules;
mod rank;
mod replay;
mod session;
mod succession;
#[cfg(test)]
mod tests;

use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender};
use platform::{Admission, Background};

use crate::parallel::Rendezvous;
use crate::process::control::host::{CancelSignal, EpochContext};
use crate::process::topology::ranks::Meeting;

use super::group::{Leader, Lost, Member, Peers};
use super::progress::{Progress, Standing};
use super::{MemberHosts, Role, SanitizerRequest, SanitizerRunConfig, Succession, VerifyOutcome};

pub(in crate::process::sanitizer) use self::candidate::judged;
#[cfg(test)]
pub(crate) use self::replay::{ReplaySide, merge_calibration_baselines, run_replay_steps};
#[cfg(test)]
pub(in crate::process::sanitizer) use self::replay::{
    calibrate, calibrate_forced_pinned, evaluate_candidate_tally, needs_forced_rerun,
    project_forced_for_half, project_published_row_prefix, resolve_publish_baseline,
    tally_against_predecessor,
};
#[cfg(test)]
pub(in crate::process::sanitizer) use self::succession::published_calibration_is_sufficient;

use self::rank::{TeardownMode, teardown_mode_for_exit};
use self::session::Session;

/// Lowest POSIX scheduling priority (`nice` range `[-20, 19]`) applied ONLY to the calling
/// sanitizer worker thread (`SYS_gettid`, never process-wide `who = 0`) so live serving engine
/// threads keep full OS CPU priority.
const LOWEST_POSIX_NICE: libc::c_int = 19;

type Stated = (String, bool);

/// Per-host candidate build report agreed across peers via [`Peers::agree`].
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Built {
    pub(super) failure: Option<Stated>,
    pub(super) changed: bool,
    pub(super) opens: u64,
}

/// Why the hosts of a session could not build a candidate, as they agree on it.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Unbuilt {
    pub(super) reason: String,
    pub(super) poisoned: bool,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Decided {
    pub(super) changed: bool,
    pub(super) opens: u64,
}

impl Built {
    pub(super) fn decide(parts: Vec<Self>) -> std::result::Result<Decided, Unbuilt> {
        let mut first: Option<Stated> = None;
        for part in &parts {
            if let Some((reason, poisoned)) = &part.failure {
                match &mut first {
                    None => first = Some((reason.clone(), *poisoned)),
                    Some(existing) if !existing.1 && *poisoned => {
                        *existing = (reason.clone(), true);
                    }
                    Some(_) => {}
                }
            }
        }
        if let Some((reason, poisoned)) = first {
            return Err(Unbuilt { reason, poisoned });
        }
        Ok(Decided {
            changed: parts.iter().any(|part| part.changed),
            opens: parts.iter().map(|part| part.opens).sum(),
        })
    }
}

/// Failure produced inside a sanitizer worker operation.
#[derive(Debug)]
pub(in crate::process::sanitizer) struct Failure {
    pub(in crate::process::sanitizer) reason: String,
    pub(in crate::process::sanitizer) poisoned: bool,
    pub(in crate::process::sanitizer) agreed: bool,
    pub(in crate::process::sanitizer) cancelled: bool,
}

impl Failure {
    pub(in crate::process::sanitizer) fn clean(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
            agreed: false,
            cancelled: false,
        }
    }

    pub(in crate::process::sanitizer) fn poisoned(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: true,
            agreed: false,
            cancelled: false,
        }
    }

    pub(in crate::process::sanitizer) fn cancelled(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
            agreed: false,
            cancelled: true,
        }
    }
}

/// Events emitted from an in-process sanitizer leader worker thread back to [`super::Sanitizer`].
#[derive(Debug)]
pub(super) enum WorkerEvent {
    Loaded {
        init_ms: u64,
        ranks: usize,
    },
    Ready {
        suite_ms: u64,
    },
    Executing,
    Verified(Box<VerifyOutcome>),
    Succeeded(Box<Succession>),
    Ack,
    Failed {
        reason: String,
        poisoned: bool,
        cancelled: bool,
    },
}

/// Timeout error returned by [`WorkerHandle::recv`] when no event arrives within the configured
/// sanitizer timeout.
#[derive(Debug)]
pub(super) struct Silent(pub(super) Duration);

impl std::fmt::Display for Silent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no sanitizer event within {}s", self.0.as_secs())
    }
}

impl std::error::Error for Silent {}

/// In-process handle to a running leader/standalone sanitizer worker thread.
pub(super) struct WorkerHandle {
    tx: Option<Sender<SanitizerRequest>>,
    rx: Receiver<WorkerEvent>,
    cancel: Arc<CancelSignal>,
    cancel_rx: Receiver<()>,
    progress: Arc<Progress>,
    leader_diag: Arc<Mutex<Option<Arc<Leader>>>>,
    members: Option<(Arc<dyn MemberHosts>, u64)>,
    thread: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub(super) fn set_members(&mut self, hosts: Arc<dyn MemberHosts>, instance: u64) {
        self.members = Some((hosts, instance));
    }

    pub(super) fn send(&self, request: SanitizerRequest) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .context("sanitizer worker command channel already closed")?;
        tx.send(request)
            .map_err(|_| anyhow!("sanitizer worker thread exited before receiving request"))
    }

    pub(super) fn recv(&self, timeout: Duration) -> Result<WorkerEvent> {
        if self.cancel.is_cancelled() {
            bail!("sanitizer operation cancelled");
        }
        let timer = crossbeam_channel::after(timeout);
        crossbeam_channel::select! {
            recv(self.rx) -> msg => {
                msg.map_err(|_| anyhow!("sanitizer worker thread exited without sending a response"))
            }
            recv(self.cancel_rx) -> _ => {
                bail!("sanitizer operation cancelled")
            }
            recv(timer) -> _ => {
                Err(Silent(timeout).into())
            }
        }
    }

    pub(super) fn diagnosis(&self, error: &anyhow::Error) -> String {
        if error.downcast_ref::<Silent>().is_none() {
            return String::new();
        }
        let mut standings: Vec<Standing> = self.progress.report();
        let mut silent = Vec::new();
        if let Some(leader) = service::lock(&self.leader_diag).clone() {
            let (remote, unresponsive) = leader.diagnose(Duration::from_secs(5));
            standings.extend(remote);
            silent = unresponsive;
        }
        if standings.is_empty() && silent.is_empty() {
            return String::new();
        }
        let mut out = String::from("\n--- sanitizer ranks ---");
        for standing in &standings {
            out.push_str(&format!("\n  {standing}"));
        }
        for host in &silent {
            out.push_str(&format!("\n  {host}: did not answer diagnosis"));
        }
        out
    }

    /// Requests orderly in-process teardown (or triggers immediate cancellation on `cancel_now`)
    /// and joins the worker thread and any cross-host peer members.
    pub(super) fn shutdown(&mut self, cancel_now: bool) {
        if cancel_now {
            self.cancel.trigger();
        } else if let Some(tx) = self.tx.as_ref() {
            let _ = tx.send(SanitizerRequest::Shutdown);
        }
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some((hosts, instance)) = self.members.take() {
            hosts.end_members(instance);
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.shutdown(true);
    }
}

/// In-process handle to a running multi-host peer sanitizer member thread.
pub(super) struct MemberHandle {
    instance: u64,
    cancel: Arc<CancelSignal>,
    thread: Option<JoinHandle<()>>,
}

impl MemberHandle {
    pub(super) fn instance(&self) -> u64 {
        self.instance
    }

    /// Signals cancellation without waiting for the member thread.
    pub(super) fn cancel(&self) {
        self.cancel.trigger();
    }

    /// Signals cancellation and joins the member thread cleanly.
    pub(super) fn shutdown(&mut self) {
        self.cancel.trigger();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for MemberHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Resolves the rank [`Meeting`] from `spec.role`, taking ownership of `Role::Leader`'s bound
/// rendezvous [`TcpListener`] when present.
pub(super) fn meeting(spec: &mut SanitizerRunConfig) -> Result<Meeting> {
    let timeout = spec.launch.engine_config.worker.join_timeout;
    let scheduler_epoch = || {
        spec.launch
            .world
            .as_ref()
            .map(|world| world.scheduler)
            .context("a multi-host sanitizer serves an engine of no world")
    };
    match &mut spec.role {
        Role::Alone => Ok(Meeting::Local),
        Role::Leader {
            instance,
            ranks,
            rendezvous,
            ..
        } => {
            let listener = ranks
                .take()
                .context("leader sanitizer rendezvous listener already consumed")?;
            let epoch = scheduler_epoch()?;
            Ok(Meeting::World(Rendezvous {
                listener: Some(listener),
                endpoint: rendezvous.clone(),
                epoch,
                formation: *instance,
                timeout,
            }))
        }
        Role::Member {
            instance,
            rendezvous,
            ..
        } => {
            let epoch = scheduler_epoch()?;
            Ok(Meeting::World(Rendezvous {
                listener: None,
                endpoint: rendezvous.clone(),
                epoch,
                formation: *instance,
                timeout,
            }))
        }
    }
}

/// Lowers ONLY the calling Linux thread's scheduling priority (never process-wide `who = 0`) so
/// sanitizer CPU work yields to live serving threads.
fn lower_current_thread_priority() {
    // SAFETY: `SYS_gettid` takes no arguments and returns this thread's kernel tid. Passing that
    // non-main `tid` to `setpriority(PRIO_PROCESS, tid, 19)` on Linux adjusts only this thread.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    let pid = libc::c_long::from(std::process::id());
    if tid > 0 && tid != pid {
        // SAFETY: `tid` is this worker thread's own kernel tid, distinct from the process leader.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, LOWEST_POSIX_NICE);
        }
    }
}

/// Builds an isolated [`EpochContext`] inheriting the host process's runtime/checkpoints/buffers
/// while isolating `SourceScope`, `StreamScope`, `PrivateScope`, `CancelSignal`, and the
/// accounting retirement scope so sanitizer ranks never share or leak into the serving epoch's
/// accounting scope.
fn isolated_sanitizer_context(base: EpochContext, cancel: Arc<CancelSignal>) -> EpochContext {
    let mut ctx = base.with_accounting_scope();
    ctx.source_scope = Some(ops::SourceScope::new());
    ctx.stream_scope = Some(platform::StreamScope::new());
    ctx.private_scope = Some(platform::private::PrivateScope::new());
    ctx.cancel = Some(cancel);
    ctx
}

/// Spawns an in-process leader/standalone sanitizer worker thread with isolated scopes and
/// full-chain [`CancelSignal`] wiring.
pub(super) fn spawn_in_process_leader(
    spec: SanitizerRunConfig,
    cancel: Arc<CancelSignal>,
) -> Result<WorkerHandle> {
    let (req_tx, req_rx) = crossbeam_channel::unbounded::<SanitizerRequest>();
    let (evt_tx, evt_rx) = crossbeam_channel::unbounded::<WorkerEvent>();
    let cancel_rx = cancel.channel();
    let progress = Arc::new(Progress::default());
    let leader_diag: Arc<Mutex<Option<Arc<Leader>>>> = Arc::default();
    let base_ctx = EpochContext::current();

    let worker_cancel = Arc::clone(&cancel);
    let worker_progress = Arc::clone(&progress);
    let worker_leader_diag = Arc::clone(&leader_diag);
    // Yield sanitizer background driver ops (graph instantiation, VMM map/unmap, module loads, and
    // meta-model profiling) into online step slack with the configured GPU duty-cycle budget, and
    // wake immediately on cancellation so teardown never blocks behind online steps.
    let slack = platform::step_slack::StepSlack::with_duty_fraction(
        spec.launch.engine_config.sanitizer.gpu_budget_fraction,
    );
    let cancel_slack = slack.clone();
    cancel.on_cancel(move || cancel_slack.stop());
    let thread = platform::background::spawn(
        std::thread::Builder::new().name("sanitizer-worker".to_owned()),
        Admission::Slack(slack),
        move |background| {
            lower_current_thread_priority();
            let ctx = isolated_sanitizer_context(base_ctx, Arc::clone(&worker_cancel));
            let _ctx_guard = ctx.enter();
            let _retire_accounting = ctx.retire_accounting_on_drop(background);
            run_leader_loop(
                background,
                spec,
                req_rx,
                evt_tx,
                worker_progress,
                worker_leader_diag,
                worker_cancel,
            );
        },
    )
    .context("spawning in-process sanitizer worker thread")?;

    Ok(WorkerHandle {
        tx: Some(req_tx),
        rx: evt_rx,
        cancel,
        cancel_rx,
        progress,
        leader_diag,
        members: None,
        thread: Some(thread),
    })
}

/// Spawns an in-process multi-host peer sanitizer member thread with isolated scopes and
/// full-chain [`CancelSignal`] wiring.
pub(super) fn spawn_in_process_member(
    spec: SanitizerRunConfig,
    instance: u64,
    cancel: Arc<CancelSignal>,
) -> Result<MemberHandle> {
    let base_ctx = EpochContext::current();
    let worker_cancel = Arc::clone(&cancel);
    // Yield peer sanitizer driver ops into online step slack just as the leader does, waking on
    // cancellation.
    let slack = platform::step_slack::StepSlack::with_duty_fraction(
        spec.launch.engine_config.sanitizer.gpu_budget_fraction,
    );
    let cancel_slack = slack.clone();
    cancel.on_cancel(move || cancel_slack.stop());
    let thread = platform::background::spawn(
        std::thread::Builder::new().name(format!("sanitizer-member-{instance}")),
        Admission::Slack(slack),
        move |background| {
            lower_current_thread_priority();
            let ctx = isolated_sanitizer_context(base_ctx, Arc::clone(&worker_cancel));
            let _ctx_guard = ctx.enter();
            let _retire_accounting = ctx.retire_accounting_on_drop(background);
            run_member_loop(background, spec, worker_cancel);
        },
    )
    .context("spawning in-process sanitizer member thread")?;

    Ok(MemberHandle {
        instance,
        cancel,
        thread: Some(thread),
    })
}

/// Next control input observed by [`run_leader_loop`].
#[derive(Debug)]
enum LeaderLoopEvent {
    Request(SanitizerRequest),
    Closed,
    Cancelled,
    PeerLost(String),
}

fn next_leader_event(
    req_rx: &Receiver<SanitizerRequest>,
    cancel_rx: &Receiver<()>,
    lost_rx: &Receiver<String>,
) -> LeaderLoopEvent {
    crossbeam_channel::select! {
        recv(req_rx) -> msg => match msg {
            Ok(request) => LeaderLoopEvent::Request(request),
            Err(_) => LeaderLoopEvent::Closed,
        },
        recv(cancel_rx) -> _ => LeaderLoopEvent::Cancelled,
        recv(lost_rx) -> msg => {
            LeaderLoopEvent::PeerLost(msg.unwrap_or_else(|_| "peer disconnected".to_owned()))
        }
    }
}

fn connect_leader_peers(
    spec: &mut SanitizerRunConfig,
    peer_lost: &Arc<Mutex<Option<String>>>,
    leader_diag: &Arc<Mutex<Option<Arc<Leader>>>>,
    cancel: &Arc<CancelSignal>,
) -> Result<(Peers, Receiver<String>)> {
    let timeout = spec.launch.engine_config.worker.join_timeout;
    match &mut spec.role {
        // Single-host (`Role::Alone`) has no cross-host peer link; use `never()` rather than a
        // dropped sender whose closed channel would immediately trip `recv(lost_rx)` in
        // `run_leader_loop` and trigger poisoned teardown after `GoldenRef` warmup.
        Role::Alone => Ok((Peers::alone(Arc::clone(cancel)), crossbeam_channel::never())),
        Role::Leader {
            instance,
            members,
            link,
            ..
        } => {
            let (lost_tx, lost_rx) = crossbeam_channel::bounded::<String>(1);
            let listener: TcpListener = link
                .take()
                .context("leader sanitizer link listener already consumed")?;
            let instance = *instance;
            let members = *members;
            let peer_lost_cb = Arc::clone(peer_lost);
            let lost: Lost = Arc::new(move |reason| {
                *service::lock(&peer_lost_cb) = Some(reason.clone());
                let _ = lost_tx.try_send(reason);
            });
            let leader = Arc::new(
                Leader::accept(
                    &listener,
                    (members, instance),
                    Instant::now() + timeout,
                    &lost,
                    cancel,
                )
                .context("accepting multi-host sanitizer members")?,
            );
            *service::lock(leader_diag) = Some(Arc::clone(&leader));
            Ok((Peers::leader(leader, Arc::clone(cancel)), lost_rx))
        }
        Role::Member { .. } => bail!("leader worker received Role::Member"),
    }
}

fn run_leader_loop(
    background: &Background,
    mut spec: SanitizerRunConfig,
    req_rx: Receiver<SanitizerRequest>,
    evt_tx: Sender<WorkerEvent>,
    progress: Arc<Progress>,
    leader_diag: Arc<Mutex<Option<Arc<Leader>>>>,
    cancel: Arc<CancelSignal>,
) {
    let began = Instant::now();
    let peer_lost: Arc<Mutex<Option<String>>> = Arc::default();
    let (peers, lost_rx) = match connect_leader_peers(&mut spec, &peer_lost, &leader_diag, &cancel)
    {
        Ok(connected) => connected,
        Err(error) => {
            let _ = evt_tx.send(WorkerEvent::Failed {
                reason: format!("{error:#}"),
                poisoned: false,
                cancelled: cancel.is_cancelled(),
            });
            return;
        }
    };

    let mut session = match Session::load(background, &mut spec, &progress, &peers) {
        Ok(session) => session,
        Err(error) => {
            // Retire any sanitizer rank accounting guards kept during partial/cancelled startup
            // strictly before reporting failure so Storage Server reservations clear first.
            EpochContext::current().retire_accounting(background);
            let _ = evt_tx.send(WorkerEvent::Failed {
                reason: format!("{error:#}"),
                poisoned: false,
                cancelled: cancel.is_cancelled(),
            });
            return;
        }
    };
    let spans_hosts = peers.spans_hosts();
    if let Some(reason) = service::lock(&peer_lost).take() {
        session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
        let _ = evt_tx.send(WorkerEvent::Failed {
            reason: format!("sanitizer lost a cross-host peer during startup: {reason}"),
            poisoned: true,
            cancelled: false,
        });
        return;
    }

    let ranks = match peers.agree(session.ranks.len(), |parts| {
        parts.into_iter().sum::<usize>()
    }) {
        Ok(ranks) => ranks,
        Err(failure) => {
            session.teardown(teardown_mode_for_exit(spans_hosts, false, failure.poisoned));
            let _ = evt_tx.send(WorkerEvent::Failed {
                reason: failure.reason,
                poisoned: failure.poisoned,
                cancelled: failure.cancelled,
            });
            return;
        }
    };
    if evt_tx
        .send(WorkerEvent::Loaded {
            init_ms: began.elapsed().as_millis() as u64,
            ranks,
        })
        .is_err()
    {
        session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
        return;
    }

    if let Err(failure) = peers.agree((), drop) {
        session.teardown(teardown_mode_for_exit(spans_hosts, false, failure.poisoned));
        let _ = evt_tx.send(WorkerEvent::Failed {
            reason: failure.reason,
            poisoned: failure.poisoned,
            cancelled: failure.cancelled,
        });
        return;
    }
    if evt_tx
        .send(WorkerEvent::Ready {
            suite_ms: session.golden_full_elapsed.as_millis() as u64,
        })
        .is_err()
    {
        if let Some(leader) = peers.as_leader() {
            let _ = leader.relay(SanitizerRequest::Shutdown);
        }
        session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
        return;
    }

    let cancel_rx = cancel.channel();
    loop {
        let request = match next_leader_event(&req_rx, &cancel_rx, &lost_rx) {
            LeaderLoopEvent::Request(request) => request,
            LeaderLoopEvent::Closed | LeaderLoopEvent::Cancelled => {
                if let Some(leader) = peers.as_leader() {
                    let _ = leader.relay(SanitizerRequest::Shutdown);
                }
                session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
                return;
            }
            LeaderLoopEvent::PeerLost(reason) => {
                tracing::error!(
                    reason,
                    "sanitizer lost a cross-host peer; running non-collective in-process teardown"
                );
                session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
                let _ = evt_tx.send(WorkerEvent::Failed {
                    reason: format!("sanitizer lost a cross-host peer: {reason}"),
                    poisoned: true,
                    cancelled: false,
                });
                return;
            }
        };

        if let Some(leader) = peers.as_leader()
            && matches!(
                request,
                SanitizerRequest::Verify { .. }
                    | SanitizerRequest::Succeed { .. }
                    | SanitizerRequest::PublishReference
                    | SanitizerRequest::Shutdown
            )
            && let Err(error) = leader.relay(request.clone())
        {
            if matches!(request, SanitizerRequest::Shutdown) {
                session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
                return;
            }
            let _ = evt_tx.send(WorkerEvent::Failed {
                reason: format!("relaying a request to the sanitizer's members: {error:#}"),
                poisoned: true,
                cancelled: cancel.is_cancelled(),
            });
            session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
            return;
        }

        let outcome = match request {
            SanitizerRequest::Verify {
                generation,
                stated,
                golden,
                tolerance,
            } => session
                .verify(generation, (&stated, &golden), tolerance, &peers, || {
                    evt_tx
                        .send(WorkerEvent::Executing)
                        .map_err(|_| anyhow!("engine dropped sanitizer event receiver"))
                })
                .map(|outcome| WorkerEvent::Verified(Box::new(outcome))),
            SanitizerRequest::Succeed {
                predecessor,
                tolerance,
            } => session
                .succeed(predecessor, tolerance, &peers)
                .map(|succession| WorkerEvent::Succeeded(Box::new(succession))),
            SanitizerRequest::PublishReference => session
                .publish_for_hold(&peers)
                .and_then(|()| peers.agree((), drop))
                .map(|()| WorkerEvent::Ack),
            SanitizerRequest::Shutdown => {
                session.teardown(TeardownMode::Orderly);
                let _ = evt_tx.send(WorkerEvent::Ack);
                return;
            }
        };

        match outcome {
            Ok(event) => {
                if evt_tx.send(event).is_err() {
                    if let Some(leader) = peers.as_leader() {
                        let _ = leader.relay(SanitizerRequest::Shutdown);
                    }
                    session.teardown(teardown_mode_for_exit(spans_hosts, false, false));
                    return;
                }
            }
            Err(failure) => {
                let poisoned =
                    failure.poisoned || (spans_hosts && !failure.agreed && !failure.cancelled);
                let _ = evt_tx.send(WorkerEvent::Failed {
                    reason: failure.reason,
                    poisoned,
                    cancelled: failure.cancelled,
                });
                if poisoned || failure.cancelled {
                    session.teardown(teardown_mode_for_exit(spans_hosts, false, failure.poisoned));
                    return;
                }
            }
        }
    }
}

fn run_member_loop(
    background: &Background,
    mut spec: SanitizerRunConfig,
    cancel: Arc<CancelSignal>,
) {
    let progress = Arc::new(Progress::default());
    let timeout = spec.launch.engine_config.worker.join_timeout;
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|_| "unknown".to_owned());
    let cancel_on_lost = Arc::clone(&cancel);
    let lost: Lost = Arc::new(move |reason| {
        tracing::info!(reason, "sanitizer member link to leader closed");
        cancel_on_lost.trigger();
    });
    let (member, req_rx) = match &spec.role {
        Role::Member {
            instance,
            first_rank,
            link,
            ..
        } => match Member::connect(
            link,
            (*instance, *first_rank, &host),
            Instant::now() + timeout,
            &progress,
            &lost,
            &cancel,
        ) {
            Ok(connected) => connected,
            Err(error) => {
                tracing::warn!(
                    instance = *instance,
                    error = %format!("{error:#}"),
                    "in-process sanitizer member failed to connect to leader"
                );
                return;
            }
        },
        _ => {
            tracing::error!("sanitizer member worker received non-Member role");
            return;
        }
    };
    let peers = Peers::member(member, Arc::clone(&cancel));

    let mut session = match Session::load(background, &mut spec, &progress, &peers) {
        Ok(session) => session,
        Err(error) => {
            // Retire any sanitizer rank accounting guards kept during partial/cancelled startup
            // strictly before notifying the leader so Storage Server reservations clear first.
            EpochContext::current().retire_accounting(background);
            if let Some(member) = peers.as_member() {
                member.failed(&format!("{error:#}"));
            }
            return;
        }
    };
    if let Err(failure) = peers.agree(session.ranks.len(), |parts| {
        parts.into_iter().sum::<usize>()
    }) {
        session.teardown(teardown_mode_for_exit(true, false, failure.poisoned));
        return;
    }
    if let Err(failure) = peers.agree((), drop) {
        session.teardown(teardown_mode_for_exit(true, false, failure.poisoned));
        return;
    }

    let cancel_rx = cancel.channel();
    loop {
        let request = crossbeam_channel::select! {
            recv(req_rx) -> msg => match msg {
                Ok(request) => request,
                Err(_) => {
                    session.teardown(teardown_mode_for_exit(true, false, false));
                    return;
                }
            },
            recv(cancel_rx) -> _ => {
                session.teardown(teardown_mode_for_exit(true, false, false));
                return;
            }
        };

        let outcome = match request {
            SanitizerRequest::Verify {
                generation,
                stated,
                golden,
                tolerance,
            } => session
                .verify(generation, (&stated, &golden), tolerance, &peers, || Ok(()))
                .map(|_| ()),
            SanitizerRequest::Succeed {
                predecessor,
                tolerance,
            } => session.succeed(predecessor, tolerance, &peers).map(|_| ()),
            SanitizerRequest::PublishReference => session
                .publish_for_hold(&peers)
                .and_then(|()| peers.agree((), drop)),
            SanitizerRequest::Shutdown => {
                session.teardown(TeardownMode::Orderly);
                return;
            }
        };

        if let Err(failure) = outcome {
            if !failure.agreed
                && !failure.cancelled
                && let Some(member) = peers.as_member()
            {
                member.failed(&failure.reason);
            }
            if failure.poisoned || failure.cancelled || !failure.agreed {
                session.teardown(teardown_mode_for_exit(true, false, failure.poisoned));
                return;
            }
        }
    }
}
