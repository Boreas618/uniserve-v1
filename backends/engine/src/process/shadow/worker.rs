//! The sandbox's own process ([`run_shadow_worker`]): its ranks loaded through the engine's
//! start, the baseline it computes under the engine's grant ([`Grant`]), and the session that
//! compiles, runs and stages each candidate generation ([`Session`]).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use half::{bf16, f16};
use platform::{DeviceId, PinnedBuffer, Stream};
use proto::config::{GraphOptions, ShadowBounds};
use tensor::{DType, Tensor};

use crate::memory::allocation::Storage;
use crate::memory::pool::KvCacheMemory;
use crate::memory::tables::BlockTables;
use crate::memory::weights::WeightStore;
use crate::package::PackageModel;
use crate::parallel::Rendezvous;
use crate::process::binding::Target;
use crate::process::generation::same_modules;
use crate::process::ranks::{
    Backing, Keys, Loaded, Meeting, ModelRunner, load_model_weights, load_ranks, open_shadow_ranks,
};
use crate::runner::Forward;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step::StepRunner;

use super::group::{Leader, Lost, Member, Peers};
use super::judge::{OperatorCheck, ProbeMetrics, Tally, agreement, judge};
use super::probes::{
    ProbePlan, ProbeShape, ProbeStep, ProbeText, StepOutputs, SuiteOutputs,
    finalize_probe_passages, preload_probe_passages, probe_tables, tokenize_probe_passages,
};
use super::progress::{Progress, Watch};
use super::published::{Identity, Publisher};
use super::{
    Role, ShadowFrame, ShadowRequest, ShadowSpec, Succession, VerifyOutcome, read_frame,
    write_frame,
};

/// Reusable page-locked host readback buffer for one shadow rank so every probe step issues a
/// single async DMA batch (`chosen`, `logits`, `future`, `lengths`) behind its forward without
/// pageable-memory staging stalls or per-step heap page faults.
struct PinnedReadback {
    device: DeviceId,
    buffer: Option<Arc<PinnedBuffer>>,
}

impl PinnedReadback {
    fn new(device: DeviceId) -> Self {
        Self {
            device,
            buffer: None,
        }
    }

    /// Returns a page-locked buffer holding at least `bytes`, growing geometrically on demand.
    fn ensure(&mut self, bytes: usize) -> crate::error::Result<Arc<PinnedBuffer>> {
        let needed = bytes.max(4096);
        if let Some(buffer) = &self.buffer
            && buffer.len() >= needed
        {
            return Ok(Arc::clone(buffer));
        }
        let alloc = needed.next_power_of_two();
        let buffer = Arc::new(PinnedBuffer::new(self.device, alloc)?);
        self.buffer = Some(Arc::clone(&buffer));
        Ok(buffer)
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
    /// The memory a per-operator comparison carves its shadow outputs from, allocated with the
    /// rank (`crate::process::ranks::shadow_comparison`) and kept as long as the rank serves.
    comparison: Arc<Storage>,
    model: Arc<PackageModel>,
    runner: StepRunner,
    kernels: Arc<ops::Generation>,
    keys: Keys,
    /// The weights the serving model's load reached, in its order, each with whether the model
    /// writes it after the load: what a candidate of another model adds to the store beside
    /// them, and what a commit of one no longer serves ([`weights_beside`]).
    serving: Vec<(nn::WeightKey, bool)>,
    /// Whether the difference kernels of the layouts the probe steps write are loaded.
    differences: bool,
    /// Where the rank stands, for the engine's diagnosis of a stalled sandbox.
    watch: Arc<Watch>,
    /// Reusable page-locked host staging for batched async probe step readback.
    readback: PinnedReadback,
    /// The baseline's outputs; `None` for a rank that computes no logits (a pipeline stage
    /// before the last, a dedicated expert rank).
    baseline: Option<SuiteOutputs>,
    /// RAII guard keeping this shadow device's `StorageTag::Sanitizer` accounting backend and
    /// exclusive measurement window registered while the rank lives.
    _private: Option<Arc<platform::private::AccountingGuard>>,
}

/// Combines per-rank preparation results in rank order, escalating to `poisoned: true` if any rank
/// failed with a poisoned context even when an earlier rank failed cleanly.
pub(super) fn collect_rank_results<T>(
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

/// [`Session::remodeled`] on rank `index`: opens the candidate's model once on the rank's
/// device over the serving weights ([`open_candidate`]), profiles every probe bucket with it,
/// compiles and loads the modules the candidate launches that the rank lacks, and makes the
/// runner over the model.
///
/// Every rank profiles every bucket itself: a rank's launches are keyed by modules built for
/// that rank (a kernel that publishes into its peers' symmetric buffers is one), so the keys and
/// launch tables of one rank's profile are not another's.
fn remodel_rank(
    compiler: &crate::modules::kernels::Compiler,
    buckets: &[Bucket],
    (rank, index): (&ShadowRank, usize),
    generation: u64,
    (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
) -> std::result::Result<Candidate, Failure> {
    let began = Instant::now();
    let target = target(&rank.model_runner, stated);
    let aimed = rank
        .model_runner
        .aimed(&target)
        .map_err(|error| Failure::clean(format!("aiming the rank: {error:#}")))?;
    let experts = aimed.experts();

    rank.watch.phase("opening the candidate's model");
    let opened = open_candidate(compiler, rank, (&aimed, &experts), generation, sources)?;
    let order = rank.store.finish().map_err(|error| {
        Failure::poisoned(format!("recording the candidate's own weights: {error}"))
    })?;
    let opened_at = began.elapsed();

    // The probe steps are profiled on the meta device: the candidate's launches are keyed by its
    // sources, and no module of it needs to be loaded for its profile.
    let unserved =
        Arc::new(crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)));
    let width = stated.num_draft_tokens.saturating_add(1);
    rank.watch.phase("profiling the candidate");
    let profile = rank
        .runner
        .profile_shadow_model(&opened.model, &unserved, buckets, width)
        .map_err(|error| Failure::clean(format!("profiling the candidate: {error}")))?;
    let mut keys = profile.keys.clone();
    keys.extend(opened.keys);
    let profiled_at = began.elapsed();

    let wanted = crate::modules::kernels::module_keys(&keys)
        .map_err(|error| Failure::clean(format!("reading the candidate's keys: {error:#}")))?;
    let missing: BTreeSet<compile::Key> = wanted
        .iter()
        .filter(|key| rank.kernels.module(key).is_none())
        .filter(|key| !opened.modules.iter().any(|(loaded, _)| loaded == *key))
        .cloned()
        .collect();
    rank.watch
        .phase("compiling and loading the candidate's modules");
    let mut loaded = compile_and_load(compiler, rank.device, &missing)?;
    loaded.extend(opened.modules);
    let compiled_at = began.elapsed();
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

    let peak = (profile.peak as usize).max(1);
    let (range, region) = match peak <= rank.region_bytes {
        true => (None, None),
        false => {
            let bytes = peak;
            let region = Storage::linear(rank.device, bytes).map_err(|error| {
                Failure::poisoned(format!("allocating the candidate's region: {error}"))
            })?;
            (Some(region.lease()), Some((region, bytes)))
        }
    };
    rank.watch.phase("opening the candidate's runner");
    let runner = rank
        .runner
        .remodel_shadow(
            &opened.model,
            Arc::clone(&kernels),
            (range, profile.inputs.max(1024 * 1024)),
            &profile.profiles,
            width,
        )
        .map_err(|error| Failure::poisoned(format!("opening the candidate's runner: {error}")))?;
    tracing::info!(
        generation,
        rank = index,
        opens = opened.opens,
        profiled_buckets = buckets.len(),
        open_ms = opened_at.as_millis() as u64,
        profile_ms = (profiled_at - opened_at).as_millis() as u64,
        compile_ms = (compiled_at - profiled_at).as_millis() as u64,
        runner_ms = (began.elapsed() - compiled_at).as_millis() as u64,
        "a shadow rank opened, profiled and compiled the candidate"
    );

    // A compared call of the replacing runner carves its shadow outputs from the rank's
    // comparison region, or from one of the candidate's own when its probe steps carve more.
    let graphs = Forward::graphs(&*runner);
    let comparison = if graphs.shadow_peak(buckets) > rank.comparison.bytes() as u64 {
        let (comparison, bytes) =
            crate::process::ranks::shadow_comparison(rank.device, graphs, buckets)
                .map_err(|error| Failure::poisoned(format!("{error:#}")))?;
        tracing::info!(
            generation,
            rank = index,
            comparison_bytes = bytes,
            "the candidate's runner holds a comparison region of its own"
        );
        Some(comparison)
    } else {
        None
    };

    let changed = changed_paths(&rank.keys, &keys);
    Ok(Candidate {
        kernels,
        keys,
        changed,
        replacement: Some((opened.model, *runner, region, order)),
        comparison,
        opens: opened.opens,
    })
}

/// The candidate's model as [`open_candidate`] opened it on a rank's device.
struct Opened {
    model: Arc<PackageModel>,
    /// What the opening launched, as `(operator, entry)`.
    keys: Keys,
    /// The modules the opening launches that the serving generation lacked, compiled and loaded
    /// on the rank's device for it.
    modules: Vec<(compile::Key, Arc<ops::Image>)>,
    /// How many times the rank opened a model for it, meta opens included.
    opens: u64,
}

/// Opens the candidate's model once on `rank`'s device over the serving weights, under the
/// serving modules keyed by the candidate's kernel sources `sources`: an opening launches only
/// the kernels that write the tables it allocates, which a candidate rarely changes. One that
/// launches a kernel no serving module computes is refused before the launch
/// (`ops::Error::MissingModule`); its kernels are then read from an opening over meta weights,
/// compiled and loaded, and the model is opened on the device again with them.
///
/// # Errors
///
/// An opening that fails otherwise, or a module of the opening's that does not compile or
/// load.
fn open_candidate(
    compiler: &crate::modules::kernels::Compiler,
    rank: &ShadowRank,
    (aimed, experts): (&ModelRunner, &nn::family::ExpertOrder),
    generation: u64,
    sources: &Arc<ops::compute::Sources>,
) -> std::result::Result<Opened, Failure> {
    let keyed = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources)),
    );
    let opened = load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed));
    let error = match opened {
        Ok((model, keys)) => {
            return Ok(Opened {
                model,
                keys,
                modules: Vec::new(),
                opens: 1,
            });
        }
        Err(error) if crate::modules::kernels::missing_module(&error) => error,
        Err(error) => {
            return Err(Failure::poisoned(format!(
                "opening the candidate's model: {error:#}"
            )));
        }
    };
    tracing::info!(
        generation,
        %error,
        "the candidate's opening launches a kernel no serving module computes: its kernels are \
         read from an opening over meta weights"
    );
    // The refused opening's own weights are given back before the model opens again.
    rank.store.abandon();

    let opening = ops::Context::meta(None);
    opening.set_kernels(Arc::new(
        crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)),
    ));
    opening.record_launches();
    {
        let _guard = opening.enter();
        aimed.load_text(&nn::MetaWeights::new(), experts)
    }
    .map_err(|error| Failure::clean(format!("loading the candidate's model: {error:#}")))?;
    let open_keys: Keys = opening
        .take_launches()
        .into_iter()
        .map(|(operator, key, ..)| (operator, key))
        .collect();
    let missing: BTreeSet<compile::Key> = crate::modules::kernels::module_keys(&open_keys)
        .map_err(|error| Failure::clean(format!("reading the candidate's keys: {error:#}")))?
        .into_iter()
        .filter(|key| keyed.module(key).is_none())
        .collect();
    let modules = compile_and_load(compiler, rank.device, &missing)?;
    let keyed = Arc::new(keyed.next(generation).with_modules(modules.clone()));
    let (model, keys) =
        load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed)).map_err(
            |error| Failure::poisoned(format!("opening the candidate's model: {error:#}")),
        )?;
    Ok(Opened {
        model,
        keys: keys.into_iter().chain(open_keys).collect(),
        modules,
        opens: 3,
    })
}

/// A candidate of another model on a rank: its model, the runner over it, the region the
/// runner computes in when the rank's own is too small for it, and the weights its load reached
/// in its order ([`WeightStore::finish`]).
type Replacement = (
    Arc<PackageModel>,
    StepRunner,
    Option<(Arc<Storage>, usize)>,
    Vec<(nn::WeightKey, bool)>,
);

/// What a candidate makes of one rank: its generation, the kernels its probe steps launch, the
/// functions it changes, and for a candidate of another model the model, its runner and the
/// region that runner computes in when it outgrew the rank's.
struct Candidate {
    kernels: Arc<ops::Generation>,
    keys: Keys,
    changed: Vec<String>,
    replacement: Option<Replacement>,
    /// The comparison region of a replacing runner whose probe steps carve more per compared
    /// call than the rank's region holds, allocated with the candidate's runner; `None` when the
    /// rank's region holds them.
    comparison: Option<Arc<Storage>>,
    /// How many times the rank opened a model to make the candidate, meta opens included.
    opens: u64,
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

/// A candidate this process built ([`Session::build`]): its kernel sources, whether it keeps
/// the serving model and modules, and each rank's candidate.
struct Build {
    sources: Arc<ops::compute::Sources>,
    kernels_only: bool,
    candidates: Vec<Candidate>,
}

/// One rank's per-operator comparison as an agreement states it: its calls, the largest
/// difference among them and the function that differed most; or why it could not run.
type RankCompared = std::result::Result<(usize, f64, Option<String>), String>;

/// A process's part of the agreement on a candidate's build ([`Session::verify`]).
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct Built {
    /// Why the build failed on this process.
    failure: Option<Stated>,
    /// Whether the candidate keeps the serving model and modules, as this process read them.
    kernels_only: bool,
    /// Whether the candidate changes a function on any of the process's ranks.
    changed: bool,
    /// How many times the process's ranks opened a model for it.
    opens: u64,
}

/// The decision on a candidate's build that every process built: whether it changes a function
/// on any rank, and how many times every rank opened a model for it.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Decided {
    changed: bool,
    opens: u64,
}

impl Built {
    /// Decides from every process's part, in rank order: the failure that stands for theirs
    /// ([`first_failure`]), a refusal when the processes read the candidate's modules otherwise,
    /// else the build over every rank.
    fn decide(parts: Vec<Self>) -> std::result::Result<Decided, Stated> {
        if let Some(failure) = first_failure(parts.iter().map(|part| part.failure.clone())) {
            return Err(failure);
        }
        if parts
            .windows(2)
            .any(|pair| pair[0].kernels_only != pair[1].kernels_only)
        {
            return Err((
                "the sandbox's hosts read the candidate's modules otherwise".into(),
                false,
            ));
        }
        Ok(Decided {
            changed: parts.iter().any(|part| part.changed),
            opens: parts.iter().map(|part| part.opens).sum(),
        })
    }
}

/// Why a request of the engine failed in the sandbox: `poisoned` when the sandbox's device
/// context may be faulted, and the sandbox ends; `agreed` when every process of a sandbox that
/// spans hosts took the failure as the decision of an agreement ([`Peers::agree`]), so the
/// leader reports it and the processes still act as one. Any other failure of a sandbox that
/// spans hosts leaves its processes apart, and ends it.
#[derive(Debug)]
pub(super) struct Failure {
    pub(super) reason: String,
    pub(super) poisoned: bool,
    pub(super) agreed: bool,
}

impl Failure {
    pub(super) fn clean(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
            agreed: false,
        }
    }

    pub(super) fn poisoned(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: true,
            agreed: false,
        }
    }
}

/// A failure as an agreement states it: its reason and whether it is poisoned.
type Stated = (String, bool);

/// The failure that stands for `parts`, each process's in rank order, as
/// [`collect_rank_results`] chooses among ranks: the first, unless a later one is poisoned and
/// it is not.
fn first_failure(parts: impl IntoIterator<Item = Option<Stated>>) -> Option<Stated> {
    parts
        .into_iter()
        .flatten()
        .reduce(|first, next| match (first.1, next.1) {
            (false, true) => next,
            _ => first,
        })
}

/// The sandbox's process (`hlse engine --shadow-worker SPEC [--shadow-ipc IPC]`): reads its
/// specification, meets the sandbox's other processes when its ranks span hosts
/// ([`super::group`]), sets up ([`Session::load`], then `Loaded`), computes its baseline under the
/// engine's grant ([`Session::compute_baseline`], then `Ready`) and serves the engine's requests
/// until the engine shuts it down or is gone. A member, which has no socket to the engine (`ipc`
/// is `None`), serves the requests its leader relays, and ends with its leader.
///
/// # Errors
///
/// A specification that cannot be read, a setup or a baseline that fails (reported to the engine
/// first), or a frame that cannot be written.
pub(crate) fn run_shadow_worker(spec: RawFd, ipc: Option<RawFd>) -> Result<()> {
    // SAFETY: the engine passed the descriptor for this process alone (`spawn_child`).
    let mut spec_file = unsafe { std::fs::File::from_raw_fd(spec) };
    let mut encoded = Vec::new();
    spec_file
        .read_to_end(&mut encoded)
        .context("reading the sandbox's specification")?;
    drop(spec_file);
    let spec: ShadowSpec =
        service::msgpack::decode(&encoded).context("decoding the sandbox's specification")?;

    let began = Instant::now();
    let progress = Arc::new(Progress::default());
    let join = spec.launch.engine_config.worker.join_timeout;
    let (engine, peers) = match (&spec.role, ipc) {
        (
            Role::Member {
                instance,
                link,
                first_rank,
                ..
            },
            None,
        ) => {
            let grant = Arc::new(Grant::led());
            let lost: Lost = Arc::new(|reason: String| {
                tracing::info!(
                    reason,
                    "the shadow sandbox's leader is gone: this member ends"
                );
                let _ = std::io::stderr().flush();
                // SAFETY: ends the process at once, as a sandbox always ends (`Shutdown`).
                unsafe { libc::_exit(0) };
            });
            let (member, requests) = Member::connect(
                link,
                (*instance, *first_rank, &spec.launch.host),
                Instant::now() + join,
                (&grant, &progress),
                &lost,
            )?;
            let engine = Engine {
                frames: None,
                grant,
                requests,
            };
            (engine, Peers::Member(member))
        }
        (Role::Member { .. }, Some(_)) => bail!("a sandbox member speaks with its leader alone"),
        (_, None) => bail!("the sandbox's leader is started with its socket to the engine"),
        (role, Some(ipc)) => {
            // The socket is the engine's way to see this process end: no process this one starts
            // (a compile job) inherits it, so it closes with this process.
            // SAFETY: fcntl takes integers only; the descriptor is this process's.
            unsafe { libc::fcntl(ipc, libc::F_SETFD, libc::FD_CLOEXEC) };
            // SAFETY: the engine passed the descriptor for this process alone (`spawn_child`).
            let frames = Frames::new(unsafe { UnixStream::from_raw_fd(ipc) });
            let grant = Arc::new(Grant::new(QUIET_FLOOR));
            let leader: Arc<OnceLock<Arc<Leader>>> = Arc::default();
            let requests = listen(&frames, &grant, &progress, &leader)?;
            let peers = match role {
                Role::Leader {
                    instance,
                    members,
                    link,
                    ..
                } => {
                    let lost: Lost = {
                        let frames = frames.clone();
                        Arc::new(move |reason: String| {
                            let _ = frames.send(&ShadowFrame::Failed {
                                reason,
                                poisoned: true,
                            });
                            let _ = std::io::stderr().flush();
                            // SAFETY: as a poisoned failure ends the sandbox at once.
                            unsafe { libc::_exit(1) };
                        })
                    };
                    // SAFETY: the engine bound the listener for this process and passed it at
                    // this descriptor (`spawn_child`); nothing else in the process owns it.
                    let listener = unsafe { TcpListener::from_raw_fd(*link) };
                    let accepted = Leader::accept(
                        &listener,
                        (*members, *instance),
                        Instant::now() + join,
                        &lost,
                    );
                    let accepted = match accepted {
                        Ok(accepted) => Arc::new(accepted),
                        Err(error) => {
                            let _ = frames.send(&ShadowFrame::Failed {
                                reason: format!("{error:#}"),
                                poisoned: true,
                            });
                            return Err(error);
                        }
                    };
                    let announced = Arc::clone(&accepted);
                    grant.announce_to(Arc::new(move |suite, point| announced.pass(suite, point)));
                    let _ = leader.set(Arc::clone(&accepted));
                    Peers::Leader(accepted)
                }
                _ => Peers::Alone,
            };
            let engine = Engine {
                frames: Some(frames),
                grant,
                requests,
            };
            (engine, peers)
        }
    };

    let mut session = match Session::load(&spec, &progress) {
        Ok(session) => session,
        Err(error) => {
            engine.fail(&peers, &format!("{error:#}"));
            return Err(error);
        }
    };
    // The ranks stated their files as their groups formed; a communicator the start formed since
    // (a package's, for an expert union's transport) is stated with them now. The sandbox never
    // destroys a communicator: it ends at once, and its engine, or the engine's daemon, removes
    // what it stated once it was reaped (`ChildState::reaped`).
    crate::process::state_shared_memory();
    let ranks = peers
        .agree(session.ranks.len(), |parts| {
            parts.into_iter().sum::<usize>()
        })
        .map_err(|failure| anyhow!(failure.reason))?;
    engine.send(&ShadowFrame::Loaded {
        init_ms: began.elapsed().as_millis() as u64,
        ranks,
    })?;

    // The baseline computes its probe steps under the engine's grant. A process whose suite
    // fails leaves the others inside a collective, so its failure ends the sandbox.
    match session.compute_baseline(&engine.grant) {
        Ok((suite, held)) => {
            peers
                .agree((), drop)
                .map_err(|failure| anyhow!(failure.reason))?;
            engine.send(&ShadowFrame::Ready {
                suite_ms: suite.as_millis() as u64,
                held_ms: held.as_millis() as u64,
            })?;
            session.publish();
        }
        Err(error) => {
            engine.fail(&peers, &format!("{error:#}"));
            return Err(error);
        }
    }

    loop {
        let Ok(request) = engine.requests.recv() else {
            // The engine closed its end: it ends, and the sandbox with it.
            return Ok(());
        };
        // Every process serves the engine's requests in the same order.
        if let Peers::Leader(leader) = &peers
            && matches!(
                request,
                ShadowRequest::Verify { .. }
                    | ShadowRequest::Commit { .. }
                    | ShadowRequest::Discard { .. }
                    | ShadowRequest::Succeed { .. }
            )
            && let Err(error) = leader.relay(request.clone())
        {
            engine.fail(
                &peers,
                &format!("relaying a request to the sandbox's members: {error:#}"),
            );
            return Err(error);
        }
        // The committed generation is the baseline the epoch that succeeds the engine's compares
        // with: it is published once the engine has its acknowledgement.
        let commits = matches!(request, ShadowRequest::Commit { .. });
        let outcome = match request {
            // The reader applies the grant and answers a diagnosis itself (`listen`); a ready
            // sandbox needs no grant.
            ShadowRequest::Grant { .. } | ShadowRequest::Hold | ShadowRequest::Diagnose => continue,
            ShadowRequest::Verify {
                generation,
                stated,
                serving,
                bounds,
            } => session
                .verify(generation, (&stated, &serving), &bounds, (&peers, &engine))
                .map(|outcome| ShadowFrame::Verified(Box::new(outcome))),
            ShadowRequest::Commit { generation, .. } => session
                .commit(generation, &peers)
                .map(|()| ShadowFrame::Ack),
            ShadowRequest::Succeed {
                predecessor,
                bounds,
            } => session
                .succeed(predecessor, &bounds, &peers)
                .map(|succession| ShadowFrame::Succeeded(Box::new(succession))),
            ShadowRequest::Discard { generation } => session
                .discard(generation, &peers)
                .map(|()| ShadowFrame::Ack),
            ShadowRequest::Shutdown => {
                let _ = std::io::stderr().flush();
                // SAFETY: ends the process at once: its device contexts and the read-only
                // mappings go with it, with no destructor waiting on a device. A member's
                // link closes with it, which ends the member.
                unsafe { libc::_exit(0) };
            }
        };
        match outcome {
            Ok(frame) => {
                engine.send(&frame)?;
                if commits {
                    session.publish();
                }
            }
            // A failure every process agreed is the leader's to report: the processes still
            // act as one, and a poisoned one ends the leader, whose link ends every member.
            Err(failure) if failure.agreed && !peers.speaks() => {}
            Err(failure) => {
                let poisoned = failure.poisoned || (peers.spans_hosts() && !failure.agreed);
                match peers.speaks() {
                    true => {
                        let _ = engine.send(&ShadowFrame::Failed {
                            reason: failure.reason,
                            poisoned,
                        });
                    }
                    false => engine.fail(&peers, &failure.reason),
                }
                if poisoned {
                    let _ = std::io::stderr().flush();
                    // SAFETY: as above: a context that faulted serves nothing more, and
                    // processes that no longer act as one compute no collective together.
                    unsafe { libc::_exit(1) };
                }
            }
        }
    }
}

/// How a process of the sandbox reaches the engine: the leader, or a sandbox of one process,
/// speaks with it over its socket; a member reaches it through its leader alone.
struct Engine {
    /// The socket to the engine; `None` on a member.
    frames: Option<Frames>,
    /// The engine's grant to the baseline suite: the engine's own, or on a member the leader's.
    grant: Arc<Grant>,
    /// The engine's requests, in order: from the socket, or on a member relayed by the leader.
    requests: std::sync::mpsc::Receiver<ShadowRequest>,
}

impl Engine {
    /// Writes `frame` to the engine; a member writes nothing.
    ///
    /// # Errors
    ///
    /// A frame that cannot be encoded or written.
    fn send(&self, frame: &ShadowFrame) -> Result<()> {
        match &self.frames {
            Some(frames) => frames.send(frame),
            None => Ok(()),
        }
    }

    /// Reports a failure that ends this process: to the engine as a poisoned one, or by a member
    /// to its leader, which reports it.
    fn fail(&self, peers: &Peers, reason: &str) {
        match peers {
            Peers::Member(member) => member.failed(reason),
            Peers::Alone | Peers::Leader(_) => {
                let _ = self.send(&ShadowFrame::Failed {
                    reason: reason.to_owned(),
                    poisoned: true,
                });
            }
        }
    }
}

/// Reads the engine's requests from the socket `frames` writes to on a thread of its own, so a
/// grant reaches a baseline suite while it computes and a diagnosis is answered while the ranks
/// compute: `Grant` and `Hold` set `grant`, `Diagnose` is answered with where every rank stands
/// (`progress`, and each member's once the sandbox's `leader` holds its members), and every other
/// request is passed on in order. The engine's end of the socket closing ends `grant`, which ends
/// a suite held at a probe step, and the channel.
///
/// # Errors
///
/// A socket that cannot be shared with the thread, or a thread that does not start.
fn listen(
    frames: &Frames,
    grant: &Arc<Grant>,
    progress: &Arc<Progress>,
    leader: &Arc<OnceLock<Arc<Leader>>>,
) -> Result<std::sync::mpsc::Receiver<ShadowRequest>> {
    let mut reader = frames.reader()?;
    let (frames, grant, progress, leader) = (
        frames.clone(),
        Arc::clone(grant),
        Arc::clone(progress),
        Arc::clone(leader),
    );
    let (sender, requests) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("shadow-requests".to_owned())
        .spawn(move || {
            loop {
                match read_frame::<ShadowRequest>(&mut reader) {
                    Ok(ShadowRequest::Grant { forced }) => grant.set(true, forced),
                    Ok(ShadowRequest::Hold) => grant.set(false, false),
                    Ok(ShadowRequest::Diagnose) => {
                        let mut standings = progress.report();
                        let silent = match leader.get() {
                            Some(leader) => {
                                let (members, silent) = leader.diagnose();
                                standings.extend(members);
                                silent
                            }
                            None => Vec::new(),
                        };
                        let report = ShadowFrame::Diagnosis { standings, silent };
                        if frames.send(&report).is_err() {
                            break;
                        }
                    }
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

/// The sandbox's end of its socket to the engine, which the main thread's frames and the reader
/// thread's answers to a diagnosis ([`listen`]) share: one frame is written whole under the lock,
/// so two threads' frames never interleave.
#[derive(Clone)]
struct Frames(Arc<Mutex<UnixStream>>);

impl Frames {
    fn new(ipc: UnixStream) -> Self {
        Self(Arc::new(Mutex::new(ipc)))
    }

    /// Writes `frame` to the engine.
    ///
    /// # Errors
    ///
    /// A frame that cannot be encoded or written.
    fn send(&self, frame: &ShadowFrame) -> Result<()> {
        write_frame(&mut *service::lock(&self.0), frame)
    }

    /// The socket's read side, for the reader thread alone.
    ///
    /// # Errors
    ///
    /// A socket that cannot be shared.
    fn reader(&self) -> Result<UnixStream> {
        service::lock(&self.0)
            .try_clone()
            .context("sharing the sandbox's socket with its reader")
    }
}

/// Runs `work`, rank `index`'s part of a request, in `scope` on a thread named for the rank
/// (`shadow-rank-N`), which names the rank in the engine's diagnosis of a stalled sandbox (its
/// threads' `/proc` states). As [`Scope::spawn`], panics when the system cannot start a thread.
fn spawn_rank<'scope, T: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    index: usize,
    work: impl FnOnce() -> T + Send + 'scope,
) -> ScopedJoinHandle<'scope, T> {
    std::thread::Builder::new()
        .name(format!("shadow-rank-{index}"))
        .spawn_scoped(scope, work)
        .unwrap_or_else(|error| panic!("starting shadow rank {index}'s thread: {error}"))
}

/// The shortest time the engine must have stayed idle before a baseline suite passes a point
/// unforced ([`Grant`]), whatever its measured probe steps: the bound before the suite has
/// measured any step (its start and first step), and the least wait between one client's
/// consecutive requests, whose scheduler goes idle for a round trip between them.
pub(super) const QUIET_FLOOR: Duration = Duration::from_millis(250);

/// How many of the suite's longest measured probe steps the engine must have stayed idle before
/// a baseline suite passes a point unforced ([`Grant`]): a step a request interrupts runs to its
/// end time-sliced against the serving engine without MPS, about ten times as long as idle (about
/// one second against 45-150 ms for a TP4 suite).
pub(super) const QUIET_STEPS: u32 = 10;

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
///
/// In a sandbox whose ranks span several hosts ([`super::group`]) only the leader holds the
/// engine's grant. When its first rank passes a point, the leader tells every member before the
/// rank goes on ([`Grant::announce_to`]), and a member's grant ([`Grant::led`]) passes a point
/// only once the leader's has passed it, so every process's ranks stop before the same step.
pub(super) struct Grant {
    state: Mutex<GrantState>,
    changed: Condvar,
    /// Whether the points are the leader's to pass: a member's grant.
    led: bool,
    /// What tells the members of a point the leader's ranks passed, of the suite then running.
    announce: Mutex<Option<Announce>>,
}

/// What a leader's grant tells the members with ([`Grant::announce_to`]): the suite and the point
/// its ranks passed.
pub(super) type Announce = Arc<dyn Fn(u64, usize) + Send + Sync>;

/// What [`Grant`] guards.
struct GrantState {
    /// Since when the engine has granted the GPUs, idle; `None` while it holds them.
    granted_since: Option<Instant>,
    /// Whether an update forced the grant.
    forced: bool,
    /// Whether the engine closed its socket: it ended, and no grant comes any more.
    ended: bool,
    /// The number of the running suite: each [`Grant::begin`] counts one more.
    suite: u64,
    /// The last point of the running suite the ranks were let compute: 0 its start, `i + 1` its
    /// step `i`.
    opened: Option<usize>,
    /// On a member, the furthest point the leader passed, with its suite ([`Grant::lead`]).
    passed: Option<(u64, usize)>,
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
    pub(super) fn new(floor: Duration) -> Self {
        Self::of(floor, false)
    }

    /// A member's grant, which passes a point only once the leader's ranks passed it.
    pub(super) fn led() -> Self {
        Self::of(QUIET_FLOOR, true)
    }

    fn of(floor: Duration, led: bool) -> Self {
        Self {
            state: Mutex::new(GrantState {
                granted_since: None,
                forced: false,
                ended: false,
                suite: 0,
                opened: None,
                passed: None,
                stopped: None,
                held: Duration::ZERO,
                longest: Duration::ZERO,
                floor,
            }),
            changed: Condvar::new(),
            led,
            announce: Mutex::new(None),
        }
    }

    /// Tells `announce` each point the ranks pass from now on, with the suite it belongs to,
    /// before the rank that passed it goes on: a leader's grant tells its members.
    pub(super) fn announce_to(&self, announce: Announce) {
        *service::lock(&self.announce) = Some(announce);
    }

    /// The leader's ranks passed `point` of suite `suite`: a member's ranks may pass it. A pass
    /// of a suite this process has not begun yet is kept for it.
    pub(super) fn lead(&self, suite: u64, point: usize) {
        let mut state = service::lock(&self.state);
        if state.passed.is_none_or(|passed| passed < (suite, point)) {
            state.passed = Some((suite, point));
        }
        drop(state);
        self.changed.notify_all();
    }

    /// The engine grants the GPUs (`granted`, an update's grant when `forced`) or holds them. A
    /// grant that continues keeps the time it began.
    pub(super) fn set(&self, granted: bool, forced: bool) {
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
    pub(super) fn end(&self) {
        service::lock(&self.state).ended = true;
        self.changed.notify_all();
    }

    /// Begins a suite: none of its points is passed, and it stood held for no time.
    pub(super) fn begin(&self) {
        let mut state = service::lock(&self.state);
        state.suite += 1;
        state.opened = None;
        state.stopped = None;
        state.held = Duration::ZERO;
    }

    /// How long the running suite, or the last one, stood held.
    pub(super) fn held(&self) -> Duration {
        service::lock(&self.state).held
    }

    /// A rank computed a probe step in `elapsed`.
    fn measured(&self, elapsed: Duration) {
        let mut state = service::lock(&self.state);
        state.longest = state.longest.max(elapsed);
    }

    /// Passes `point` of the running suite: at once when another rank passed it; on a member
    /// once the leader passed it; else at once when an update forced the grant, or once the
    /// engine has granted the GPUs for the quiet period.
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
            let left = match (self.led, state.granted_since) {
                (true, _) => match state.passed {
                    Some(passed) if passed >= (state.suite, point) => Duration::ZERO,
                    _ => Duration::MAX,
                },
                (false, Some(_)) if state.forced => Duration::ZERO,
                (false, Some(since)) => state.quiet().saturating_sub(since.elapsed()),
                (false, None) => Duration::MAX,
            };
            if left.is_zero() {
                if let Some(stopped) = state.stopped.take() {
                    state.held += stopped.elapsed();
                }
                state.opened = Some(point);
                let suite = state.suite;
                drop(state);
                let announce = service::lock(&self.announce).clone();
                if let Some(announce) = announce {
                    announce(suite, point);
                }
                return Ok(());
            }
            if state.ended {
                bail!("the engine ended while the shadow sandbox's baseline waited for the GPUs");
            }
            state.stopped.get_or_insert_with(Instant::now);
            state = match left {
                Duration::MAX => self
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                left => {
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
pub(super) struct Granted<'g, S> {
    pub(super) side: S,
    pub(super) grant: &'g Grant,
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

/// Where the sandbox's ranks form their host group: within this process when the sandbox is one
/// process, else at the rendezvous of the sandbox's own whose listener the engine bound for the
/// leader (`Role::Leader`), as a group of the sandbox's instance, so a process of another
/// sandbox of the same epoch is refused there ([`crate::parallel::Rendezvous::formation`]).
///
/// # Errors
///
/// A sandbox across hosts whose engine's launch states no world.
fn meeting(spec: &ShadowSpec) -> Result<Meeting> {
    let world = || {
        spec.launch
            .world
            .as_ref()
            .context("a shadow sandbox across hosts serves an engine of no world")
    };
    let rendezvous = |listener, endpoint: &str, instance| -> Result<Meeting> {
        Ok(Meeting::World(Rendezvous {
            listener,
            endpoint: endpoint.to_owned(),
            epoch: world()?.scheduler,
            formation: instance,
            timeout: spec.launch.engine_config.worker.join_timeout,
        }))
    };
    match &spec.role {
        Role::Alone => Ok(Meeting::Local),
        Role::Leader {
            instance,
            ranks,
            rendezvous: endpoint,
            ..
        } => {
            // SAFETY: the engine bound the listener for this process and passed it at this
            // descriptor (`spawn_child`); nothing else in the process owns it.
            let listener = unsafe { TcpListener::from_raw_fd(*ranks) };
            rendezvous(Some(listener), endpoint, *instance)
        }
        Role::Member {
            instance,
            rendezvous: endpoint,
            ..
        } => rendezvous(None, endpoint, *instance),
    }
}

/// The sandbox's state between the engine's requests.
pub(super) struct Session {
    compiler: Arc<crate::modules::kernels::Compiler>,
    ranks: Vec<ShadowRank>,
    plan: ProbePlan,
    staged: Option<Staged>,
    /// What the suite's logits rows are of, which a successor epoch's sandbox compares its own
    /// with before it compares the suites (`super::published`).
    identity: Identity,
    /// This process's baseline on its host's Storage Server, for the epoch that succeeds its
    /// engine's, and the predecessor's this engine succeeds.
    publisher: Publisher,
}

impl Session {
    /// Sets up the sandbox of `spec`: loads and opens every rank of the engine's launch at the
    /// serving generation's graph options, over the probe suite's buckets and slots, each rank
    /// watched in `progress`. Its
    /// baseline is computed apart ([`Self::compute_baseline`]).
    ///
    /// # Errors
    ///
    /// What loading or opening a rank fails with.
    fn load(spec: &ShadowSpec, progress: &Progress) -> Result<Self> {
        let serving = judged(&spec.serving);
        let mut launch = spec.launch.clone();
        let config = &mut launch.engine_config;
        config.cuda_graph.clone_from(&serving.cuda_graph);
        config.max_logprobs = serving.max_logprobs;
        config.speculative.num_draft_tokens = serving.num_draft_tokens;
        config.speculative.rejection_sample_method = serving.rejection_sample_method;
        config.speculative.draft_sample_method = serving.draft_sample_method;
        config.speculative.synthetic_acceptance_length = serving.synthetic_acceptance_length;
        config.speculative.model = None;
        config.speculative.model_dir = serving.drafter.as_ref().map(PathBuf::from);
        config.package.clone_from(&serving.package);
        config.builtins.clone_from(&serving.builtins);
        let launch = &launch;

        crate::modules::kernels::serve(launch)?;

        // Overlap CUDA primary context retention (~780ms), compile environment/toolchain sync,
        // checkpoint tokenizer loading/encoding (~900ms), and Wasm runner module loading.
        let ctx_preload: Vec<_> = launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok())
            .map(|ordinal| {
                std::thread::Builder::new()
                    .name(format!("shadow-ctx-preload-{ordinal}"))
                    .spawn(move || platform::PrimaryContext::retain(DeviceId(ordinal)))
            })
            .collect::<std::io::Result<Vec<_>>>()
            .context("spawning shadow CUDA primary context preload threads")?;
        let environment = crate::modules::kernels::Syncing::spawn()
            .context("spawning the shadow compile environment's sync")?;
        let preloaded_checkpoint = PathBuf::from(&launch.engine_config.model.model);
        let tokenizer_thread = {
            let checkpoint = preloaded_checkpoint.clone();
            std::thread::Builder::new()
                .name("shadow-tokenizer".to_owned())
                .spawn(move || preload_probe_passages(&checkpoint))
                .context("spawning shadow probe tokenizer thread")?
        };

        // The probe suite's buckets are the deployment's prefill and decode functions at the
        // suite's shapes, beside an expert union's join bucket.
        let model_runner = ModelRunner::of(launch, None)?;

        let mut _preloaded_contexts = Vec::with_capacity(ctx_preload.len());
        for handle in ctx_preload {
            match handle
                .join()
                .map_err(|_| anyhow!("shadow CUDA primary context preload panicked"))?
            {
                Ok(ctx) => _preloaded_contexts.push(ctx),
                Err(err) if err.is_out_of_memory() => {
                    tracing::info!(
                        %err,
                        "shadow CUDA primary context preload hit OOM before registration; \
                         deferring to rank load"
                    );
                }
                Err(err) => return Err(err).context("preloading shadow CUDA primary context"),
            }
        }
        let compiler = crate::modules::kernels::start(launch, false, || environment.wait())?
            .context("the shadow sandbox computes on devices, and compiles their modules")?;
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

        let mut loaded = load_ranks(
            model_runners,
            Backing::Shadow {
                storage: &spec.storage,
                compiler: Some(&compiler),
            },
            launch,
            meeting(spec)?,
        )?;

        // The probe suite decides the arena each rank opens: the blocks its slots hold.
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let actual_checkpoint = loaded[0].model_runner.checkpoint();
        let text = match tokenizer_thread.join() {
            Ok(preloaded) if actual_checkpoint == preloaded_checkpoint => {
                finalize_probe_passages(actual_checkpoint, vocabulary, preloaded)
            }
            _ => tokenize_probe_passages(actual_checkpoint, vocabulary),
        };
        let plan = ProbePlan::build(&shape, (page, &text));
        let memories = open_shadow_ranks(&mut loaded, &plan.pages, &plan.buckets)?;
        debug_assert_eq!(plan.buckets.len(), probe_buckets);
        tracing::info!(
            steps = plan.steps.len(),
            slots = plan.slots,
            pages = ?plan.pages,
            buckets = ?plan.buckets.iter().map(|bucket| (bucket.label().into_owned(), bucket.rows, bucket.tokens)).collect::<Vec<_>>(),
            "the shadow sandbox's probe suite"
        );

        let identity = Identity {
            checkpoint: loaded[0].model_runner.checkpoint().display().to_string(),
            tokens: text.digest(),
            suite: plan.digest(),
            layout: super::published::layout(&launch.engine_config.parallel),
        };
        let first_rank = loaded
            .iter()
            .map(|rank| rank.model_runner.rank())
            .min()
            .unwrap_or_default();
        let publisher = Publisher::new(spec.storage.clone(), first_rank);

        let watches: Vec<Arc<Watch>> = loaded
            .iter()
            .map(|rank| progress.watch(rank.model_runner.rank() as usize))
            .collect();
        let pages = &plan.pages;
        let ranks: Vec<ShadowRank> = std::thread::scope(|scope| -> Result<Vec<ShadowRank>> {
            let handles: Vec<_> = loaded
                .into_iter()
                .zip(memories)
                .zip(watches)
                .enumerate()
                .map(|(index, ((rank, memory), watch))| {
                    spawn_rank(scope, index, move || -> Result<ShadowRank> {
                        let device = rank
                            .model_runner
                            .device()
                            .context("a shadow rank serves no device")?;
                        let store = rank.store.context("a shadow rank holds no weight store")?;
                        let serving = rank.weights;
                        let Loaded::Text(text) = rank.loaded;
                        let runner = text.runner.context("a shadow rank was not opened")?;
                        let layout = Arc::clone(service::lock(&text.cache).layout());
                        let tables = probe_tables(&layout, pages)?;
                        service::lock(&text.cache)
                            .apply(&tables.changes(), Some(&memory.stream))?;
                        memory.stream.synchronize()?;

                        Ok(ShadowRank {
                            model_runner: rank.model_runner,
                            device,
                            stream: memory.stream,
                            store,
                            cache: text.cache,
                            tables,
                            region: memory.region,
                            region_bytes: memory.region_bytes,
                            comparison: memory.comparison,
                            model: text.model,
                            runner,
                            kernels: rank.kernels,
                            keys: rank.keys,
                            serving,
                            differences: false,
                            watch,
                            readback: PinnedReadback::new(device),
                            baseline: None,
                            _private: rank.private,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().map_err(|_| {
                        anyhow!("initializing a shadow rank's probe tables panicked")
                    })?
                })
                .collect()
        })?;

        Ok(Self {
            compiler,
            ranks,
            plan,
            staged: None,
            identity,
            publisher,
        })
    }

    /// Publishes the baseline of this process's first rank that computes logits on its host's
    /// Storage Server, for the epoch that succeeds the engine's (`super::published`); a process
    /// of no such rank publishes nothing. A baseline that does not publish leaves the successor
    /// with nothing to compare with, which its update states as uncompared: the sandbox serves
    /// on.
    fn publish(&mut self) {
        let Some(outputs) = self.ranks.iter().find_map(|rank| rank.baseline.as_ref()) else {
            return;
        };
        if let Err(error) = self.publisher.publish(&self.identity, outputs) {
            tracing::warn!(
                error = %format!("{error:#}"),
                "the shadow sandbox did not publish its baseline for the epoch that succeeds its                  engine's"
            );
        }
    }

    /// Computes the serving generation's baseline, each probe step as `grant` passes it.
    /// Returns the time the suite computed and the time it stood held.
    ///
    /// # Errors
    ///
    /// What the suite fails with, or the engine ending while it was held.
    fn compute_baseline(&mut self, grant: &Grant) -> Result<(Duration, Duration)> {
        let began = Instant::now();
        let baselines = run_suites(&mut self.ranks, None, &self.plan, (None, Some(grant)))?;
        let suite_done = began.elapsed();
        for (rank, baseline) in self.ranks.iter_mut().zip(baselines) {
            rank.baseline = baseline;
        }
        let settle_began = Instant::now();
        self.settle_shadow_memory();
        let settle_ms = settle_began.elapsed().as_millis() as u64;
        let held = grant.held();
        tracing::info!(
            suite_ms = suite_done.saturating_sub(held).as_millis() as u64,
            settle_ms,
            held_ms = held.as_millis() as u64,
            "the shadow sandbox computed its baseline suite"
        );
        Ok((began.elapsed().saturating_sub(held), held))
    }

    /// Re-measures and settles each shadow rank's exact driver-owned NVML bytes (e.g. cuBLASLt
    /// handles/workspaces lazily created on the first forward) into `Item::Shadow` in parallel
    /// across devices.
    fn settle_shadow_memory(&self) {
        if self.ranks.len() <= 1 {
            for rank in &self.ranks {
                if let Err(error) = platform::private::settle_initial_driver_bytes(
                    rank.device,
                    platform::private::StorageTag::Sanitizer,
                ) {
                    tracing::debug!(
                        device = %rank.device,
                        %error,
                        "settling shadow process NVML bytes after probe forward failed"
                    );
                }
            }
            return;
        }
        std::thread::scope(|scope| {
            for rank in &self.ranks {
                let device = rank.device;
                let _ = std::thread::Builder::new()
                    .name(format!("shadow-settle-{}", device.0))
                    .spawn_scoped(scope, move || {
                        if let Err(error) = platform::private::settle_initial_driver_bytes(
                            device,
                            platform::private::StorageTag::Sanitizer,
                        ) {
                            tracing::debug!(
                                device = %device,
                                %error,
                                "settling shadow process NVML bytes after probe forward failed"
                            );
                        }
                    });
            }
        });
    }

    /// Verifies the candidate `generation` of graph options `stated` against the serving
    /// `serving` under `bounds`: a candidate of the serving modules with other kernel sources
    /// replaces the modules compiled from a changed source; any other is profiled, loaded and
    /// opened over the serving weights. Every rank then runs the probe suite with it, its logits
    /// are compared with the baseline's ([`ProbeMetrics`]), and, unless they lie within the
    /// strict bound, its changed functions are compared call by call on the step that differed
    /// most ([`Session::compare_operators`]). A refusal that is only marginal is judged once
    /// more on a clean re-run ([`super::judge::Judgement::marginal`]). The candidate is staged until it
    /// commits or is discarded. `engine` is told when the candidate's forwards begin.
    ///
    /// In a sandbox across hosts every process builds the candidate on its own ranks and the
    /// build, the metrics, the per-operator comparison and the probe rows' choices are agreed
    /// over every process's ranks ([`Peers::agree`]), so each process judges alike.
    fn verify(
        &mut self,
        generation: u64,
        (stated, serving): (&GraphOptions, &GraphOptions),
        bounds: &ShadowBounds,
        (peers, engine): (&Peers, &Engine),
    ) -> std::result::Result<VerifyOutcome, Failure> {
        let verify_began = Instant::now();
        let (stated, serving) = (&judged(stated), &judged(serving));
        let built = self.build(generation, (stated, serving));
        let build_ms = verify_began.elapsed().as_millis() as u64;

        // The build is agreed before any collective: a process whose build failed leads every
        // process to give its candidate back.
        let local = match &built {
            Ok(build) => Built {
                failure: None,
                kernels_only: build.kernels_only,
                changed: build
                    .candidates
                    .iter()
                    .any(|candidate| !candidate.changed.is_empty()),
                opens: build
                    .candidates
                    .iter()
                    .map(|candidate| candidate.opens)
                    .sum(),
            },
            Err(failure) => Built {
                failure: Some((failure.reason.clone(), failure.poisoned)),
                ..Built::default()
            },
        };
        let decided = peers.agree(local, Built::decide)?;
        let (build, decided) = match (built, decided) {
            (Ok(build), Ok(decided)) => (build, decided),
            (built, Err((reason, poisoned))) => {
                if let Ok(build) = built {
                    self.give_back(build.candidates)?;
                }
                return Err(Failure {
                    reason,
                    poisoned,
                    agreed: true,
                });
            }
            (Err(failure), Ok(_)) => return Err(failure),
        };
        let require_operator = build.kernels_only && decided.changed;

        engine
            .send(&ShadowFrame::Executing)
            .map_err(|error| Failure::poisoned(format!("telling the engine: {error:#}")))?;
        let began = Instant::now();
        self.staged = Some(Staged {
            generation,
            sources: build.sources,
            candidates: build.candidates,
            outputs: Vec::new(),
            worst: None,
        });

        let (mut metrics, mut operator) = self.compare_staged(bounds, peers)?;
        let mut judgement = judge(&metrics, operator.as_ref(), bounds, require_operator);
        let rechecked = judgement.marginal;
        if rechecked {
            tracing::info!(
                generation,
                verdict = ?judgement.verdict,
                "the candidate was refused marginally: its probe suite runs once more"
            );
            (metrics, operator) = self.compare_staged(bounds, peers)?;
            judgement = judge(&metrics, operator.as_ref(), bounds, require_operator);
        }
        let forward_ms = began.elapsed().as_millis() as u64;
        self.settle_shadow_memory();

        // The probe rows' choices are the first suite's of the first rank that computes logits,
        // on whichever host it lies.
        let agreement_began = Instant::now();
        let staged = self
            .staged
            .as_ref()
            .map_or(&[][..], |staged| &staged.outputs[..]);
        let local = (
            staged
                .iter()
                .flatten()
                .next()
                .map(|suite| agreement(std::iter::once(suite))),
            self.ranks
                .iter()
                .find_map(|rank| rank.baseline.as_ref())
                .map(|suite| agreement(std::iter::once(suite))),
        );
        let ((chosen, candidates_top), (baseline_chosen, baseline_candidates)) =
            peers.agree(local, |parts| {
                let (candidate, baseline): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
                (
                    candidate.into_iter().flatten().next().unwrap_or_default(),
                    baseline.into_iter().flatten().next().unwrap_or_default(),
                )
            })?;
        tracing::info!(
            generation,
            build_ms,
            forward_ms,
            agreement_ms = agreement_began.elapsed().as_millis() as u64,
            rechecked,
            "the shadow sandbox finished verifying a candidate generation"
        );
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
            opens: decided.opens,
        })
    }

    /// The candidate `generation` of graph options `stated` on this process's ranks: whatever
    /// was staged is dropped first, then the candidate replaces the serving modules compiled from
    /// a changed source when it keeps the serving model and modules ([`Self::replaced`]), and is
    /// opened over the serving weights otherwise ([`Self::remodeled`]).
    fn build(
        &mut self,
        generation: u64,
        (stated, serving): (&GraphOptions, &GraphOptions),
    ) -> std::result::Result<Build, Failure> {
        self.discard_staged()?;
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
        Ok(Build {
            sources,
            kernels_only,
            candidates,
        })
    }

    /// Gives back `candidates`, a candidate this process built that is not staged: the weights a
    /// candidate of another model added, the tables its load wrote and the modules only it
    /// loaded.
    ///
    /// # Errors
    ///
    /// A weight its load added that the store did not give back ([`forget_weights`]).
    fn give_back(&self, candidates: Vec<Candidate>) -> std::result::Result<(), Failure> {
        for (rank, candidate) in self.ranks.iter().zip(candidates) {
            if let Some((.., order)) = candidate.replacement {
                forget_weights(rank, weights_beside(&order, &rank.serving))?;
            }
            rank.store.abandon();
            rank.store.release_tables();
        }
        self.release_unused();
        Ok(())
    }

    /// Runs the probe suite with the staged candidate on every rank, keeps its outputs, and
    /// compares them with the baseline's over every rank of the sandbox; past the strict bound,
    /// also compares the candidate's changed functions call by call on the step that differed
    /// most.
    fn compare_staged(
        &mut self,
        bounds: &ShadowBounds,
        peers: &Peers,
    ) -> std::result::Result<(ProbeMetrics, Option<OperatorCheck>), Failure> {
        let Some(mut staged) = self.staged.take() else {
            return Err(Failure::clean("no candidate is staged"));
        };
        let suite_began = Instant::now();
        let outputs = run_suites(
            &mut self.ranks,
            Some(&mut staged.candidates),
            &self.plan,
            (None, None),
        )
        .map_err(|error| Failure::poisoned(format!("{error:#}")));
        let suite_ms = suite_began.elapsed().as_millis() as u64;
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(failure) => {
                self.staged = Some(staged);
                return Err(failure);
            }
        };
        let tally_began = Instant::now();
        let baselines: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| rank.baseline.as_ref())
            .collect();
        let tally = Tally::of(&self.plan, &baselines, &outputs, bounds.near_tie);
        let agreed = peers.agree(tally, |parts| {
            let mut parts = parts.into_iter();
            let mut tally = parts.next().unwrap_or_default();
            for later in parts {
                tally.merge(later);
            }
            tally.metrics()
        });
        let tally_ms = tally_began.elapsed().as_millis() as u64;
        let metrics = match agreed {
            Ok(metrics) => metrics,
            Err(failure) => {
                self.staged = Some(staged);
                return Err(failure);
            }
        };
        staged.outputs = outputs;
        staged.worst = metrics
            .worst_step
            .as_ref()
            .map(|(index, _, difference)| (*index, *difference));

        let operator_began = Instant::now();
        let operator = match metrics.l_inf.is_finite() && metrics.l_inf <= bounds.strict_tolerance {
            true => Ok(None),
            false => self.compare_operators(&mut staged, peers),
        };
        let operator_ms = operator_began.elapsed().as_millis() as u64;
        tracing::info!(
            generation = staged.generation,
            suite_ms,
            tally_ms,
            operator_ms,
            rows = metrics.rows,
            "the shadow sandbox compared a candidate suite"
        );
        self.staged = Some(staged);
        Ok((metrics, operator?))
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
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    let sources = Arc::clone(sources);
                    spawn_rank(
                        scope,
                        index,
                        move || -> std::result::Result<Candidate, Failure> {
                            rank.watch
                                .phase("compiling and loading the replaced modules");
                            let serving = crate::modules::kernels::module_keys(&rank.keys)
                                .map_err(|error| {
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
                            let launched =
                                crate::process::generation::sourced_modules(&serving, &replaced);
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
                                comparison: None,
                                opens: 0,
                            })
                        },
                    )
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
    /// at once ([`remodel_rank`]): each rank opens the candidate's model once on its device
    /// ([`open_candidate`]), profiles every probe bucket, compiles (single-flight deduplicated
    /// across the ranks) and loads what it lacks, and makes its runner.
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
        let compiler = Arc::clone(&self.compiler);
        let buckets = &self.plan.buckets;

        let outcomes: Vec<std::result::Result<Candidate, Failure>> = std::thread::scope(|scope| {
            // Each rank's thread takes the rank alone: its runner's graphs are the thread's.
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    spawn_rank(scope, index, move || {
                        remodel_rank(
                            &compiler,
                            buckets,
                            (&*rank, index),
                            generation,
                            (sources, stated),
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
        if outcomes.iter().any(Result::is_err) {
            // A rank whose candidate loaded while another failed gives back the weights its
            // load added: no candidate of this generation is staged to serve from them.
            for (rank, outcome) in self.ranks.iter().zip(&outcomes) {
                if let Ok(Candidate {
                    replacement: Some((.., order)),
                    ..
                }) = outcome
                {
                    forget_weights(rank, weights_beside(order, &rank.serving))?;
                }
            }
        }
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
    /// function on any rank; a comparison that cannot run states why. The changed functions,
    /// whether every rank loaded its difference kernels and the comparison's outcome are agreed
    /// over every process's ranks, so every rank of a sandbox across hosts runs the comparison's
    /// collectives or none does.
    ///
    /// # Errors
    ///
    /// An agreement that fails ([`Peers::agree`]).
    fn compare_operators(
        &mut self,
        staged: &mut Staged,
        peers: &Peers,
    ) -> std::result::Result<Option<OperatorCheck>, Failure> {
        let Some((step, _)) = staged.worst else {
            return Ok(None);
        };
        let changed: BTreeSet<String> = staged
            .candidates
            .iter()
            .flat_map(|candidate| candidate.changed.iter().cloned())
            .collect();
        let changed = peers.agree(changed, |parts| {
            parts.into_iter().flatten().collect::<BTreeSet<String>>()
        })?;
        if changed.is_empty() {
            return Ok(None);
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
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    spawn_rank(scope, index, move || -> std::result::Result<(), Failure> {
                        if rank.differences {
                            return Ok(());
                        }
                        rank.watch.phase("loading the difference kernels");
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
        let loaded = collect_rank_results(load_outcomes)
            .err()
            .map(|failure| failure.reason);
        let refused = peers.agree(loaded, |parts| parts.into_iter().flatten().next())?;
        if let Some(reason) = refused {
            check.refused = Some(reason);
            return Ok(Some(check));
        }

        let plan = &self.plan;
        let slots: Vec<u32> = (1..=plan.slots).collect();
        let results: Vec<Result<ops::Compared>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(staged.candidates.iter_mut())
                .enumerate()
                .map(|(index, (rank, candidate))| {
                    let slots = &slots;
                    spawn_rank(scope, index, move || {
                        compare_rank(rank, candidate, plan, (step, slots))
                    })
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
        let local: Vec<RankCompared> = results
            .into_iter()
            .map(|result| {
                result
                    .map(|compared| (compared.calls, f64::from(compared.largest), compared.worst))
                    .map_err(|error| format!("{error:#}"))
            })
            .collect();
        let (calls, largest, worst, refused) = peers.agree(local, |parts| {
            let mut merged = OperatorCheck::default();
            for result in parts.into_iter().flatten() {
                match result {
                    Ok((calls, largest, worst)) => {
                        merged.calls += calls;
                        let worse =
                            largest.is_nan() || largest > merged.largest || merged.worst.is_none();
                        if !merged.largest.is_nan() && worse && worst.is_some() {
                            merged.largest = largest;
                            merged.worst = worst;
                        }
                    }
                    Err(reason) => {
                        merged.refused = Some(reason);
                        break;
                    }
                }
            }
            (merged.calls, merged.largest, merged.worst, merged.refused)
        })?;
        check.calls = calls;
        check.largest = largest;
        check.worst = worst;
        check.refused = refused;
        Ok(Some(check))
    }

    /// Makes the staged candidate `generation` the baseline. The candidate's comparison run
    /// becomes the baseline as it stands when it chose every token the baseline did; otherwise
    /// it was teacher-forced after a flip ([`run_steps`]), and the suite runs once more under
    /// the committed generation, free-running, to compute the baseline the next candidate is
    /// compared with.
    ///
    /// Whether the suite runs once more is agreed over every process of a sandbox across hosts,
    /// whose ranks run it together, and the commit ends once every process holds the committed
    /// baseline.
    ///
    /// # Errors
    ///
    /// The free-running suite failing, after which the sandbox holds no baseline it can trust:
    /// the failure is poisoned, and the engine starts another sandbox from the committed options.
    fn commit(&mut self, generation: u64, peers: &Peers) -> std::result::Result<(), Failure> {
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
        let refresh = peers.agree(refresh, |parts| parts.into_iter().any(|refresh| refresh))?;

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
            if let Some((model, runner, region, order)) = candidate.replacement {
                rank.model = model;
                rank.runner = runner;
                if let Some((region, bytes)) = region {
                    rank.region = region;
                    rank.region_bytes = bytes;
                }
                if let Some(comparison) = candidate.comparison {
                    rank.comparison = comparison;
                }
                rank.store.commit_tables();
                // The weights only the replaced model read are given back with it.
                let released = weights_beside(&rank.serving, &order);
                rank.serving = order;
                forget_weights(rank, released)?;
            }
            Forward::graphs(&rank.runner).serve_eagerly(Arc::clone(&rank.kernels));
        }
        self.release_unused();

        if refresh {
            let began = Instant::now();
            // Part of the update that committed, as its candidate's suite was: no grant paces it.
            let baselines =
                run_suites(&mut self.ranks, None, &self.plan, (None, None)).map_err(|error| {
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
        peers.agree((), drop)
    }

    /// Compares the baseline with the one the engine of epoch `predecessor` published, which
    /// this engine succeeds (`super::published`), judged under `bounds` as a candidate generation
    /// is. Each process that holds a rank computing logits reads the predecessor's baseline on
    /// its host; when every such process found one of the same checkpoint, prompt tokens and
    /// steps, every rank runs the suite once more with the serving generation, each rank that
    /// computes logits going on from the predecessor's choices, so its rows read the inputs the
    /// predecessor's did. The rows are tallied against the predecessor's on every such rank and
    /// the tallies merged over the processes, as a candidate's are. The ranks keep their own
    /// baseline, which the engine's next generation update is verified against.
    ///
    /// # Errors
    ///
    /// A suite that fails, or an agreement across the hosts that breaks.
    fn succeed(
        &mut self,
        predecessor: u64,
        bounds: &ShadowBounds,
        peers: &Peers,
    ) -> std::result::Result<Succession, Failure> {
        let began = Instant::now();
        let computes_logits = self.ranks.iter().any(|rank| rank.baseline.is_some());
        let read = match computes_logits {
            false => None,
            true => Some(match self.publisher.read(predecessor) {
                Ok(Some(published)) => {
                    match self.identity.uncompared(&published.identity, predecessor) {
                        Some(reason) => Err(reason),
                        None => Ok(published),
                    }
                }
                Ok(None) => Err(format!(
                    "epoch {predecessor} published no shadow baseline on the host of rank {}",
                    self.ranks[0].model_runner.rank()
                )),
                Err(error) => Err(format!(
                    "epoch {predecessor}'s shadow baseline on the host of rank {} could not be \
                     read: {error:#}",
                    self.ranks[0].model_runner.rank()
                )),
            }),
        };
        let read_ms = began.elapsed().as_millis() as u64;

        // The suites are compared only when every process that computes logits holds the
        // predecessor's: the first reason of a process in rank order otherwise.
        let stated: Option<std::result::Result<(), String>> = read
            .as_ref()
            .map(|read| read.as_ref().map(drop).map_err(Clone::clone));
        let compared = peers.agree(stated, |parts| {
            let mut parts = parts.into_iter().flatten().peekable();
            match parts.peek() {
                None => Err("no rank of the sandbox computes logits".to_owned()),
                Some(_) => parts
                    .collect::<std::result::Result<Vec<()>, String>>()
                    .map(drop),
            }
        })?;
        if let Err(reason) = compared {
            return Ok(Succession::Uncompared(reason));
        }

        let published = read.and_then(std::result::Result::ok);
        let forced = published.as_ref().map(|published| &published.outputs);
        // If every rank's already-computed free-running baseline chose the exact same next inputs
        // as the predecessor on every step before the final one, a forced re-run would feed the
        // identical inputs at every step and can be skipped without altering any comparison.
        let local_needs_rerun = match forced {
            Some(predecessor_outputs) => self.ranks.iter().any(|rank| {
                rank.baseline
                    .as_ref()
                    .is_some_and(|own| needs_forced_rerun(&self.plan, predecessor_outputs, own))
            }),
            None => false,
        };
        let rerun = peers.agree(local_needs_rerun, |parts| {
            parts.into_iter().any(|needed| needed)
        })?;

        let suite_began = Instant::now();
        let forced_outputs = if rerun {
            Some(
                run_suites(&mut self.ranks, None, &self.plan, (forced, None)).map_err(|error| {
                    Failure::poisoned(format!(
                        "running the suite against epoch {predecessor}'s: {error:#}"
                    ))
                })?,
            )
        } else {
            None
        };
        let suite_ms = suite_began.elapsed().as_millis() as u64;

        let tally_began = Instant::now();
        let baselines: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| forced.filter(|_| rank.baseline.is_some()))
            .collect();
        let tally = match &forced_outputs {
            Some(outputs) => Tally::of(&self.plan, &baselines, outputs, bounds.near_tie),
            None => {
                let own: Vec<Option<&SuiteOutputs>> = self
                    .ranks
                    .iter()
                    .map(|rank| rank.baseline.as_ref())
                    .collect();
                Tally::of_refs(&self.plan, &baselines, &own, bounds.near_tie)
            }
        };
        // A process that read the predecessor's baseline states whether the two epochs' layouts
        // reduce in another order; every such process reads the same layouts.
        let reordered = published
            .as_ref()
            .and_then(|published| self.identity.reordered(&published.identity, predecessor));
        let (metrics, reordered) = peers.agree((tally, reordered), |parts| {
            let (tallies, reordered): (Vec<Tally>, Vec<Option<String>>) = parts.into_iter().unzip();
            let mut tallies = tallies.into_iter();
            let mut tally = tallies.next().unwrap_or_default();
            for later in tallies {
                tally.merge(later);
            }
            (tally.metrics(), reordered.into_iter().flatten().next())
        })?;
        let tally_ms = tally_began.elapsed().as_millis() as u64;
        tracing::info!(
            predecessor,
            read_ms,
            suite_ms,
            tally_ms,
            reused_baseline = !rerun,
            rows = metrics.rows,
            "the shadow sandbox compared its suite against its predecessor"
        );
        // No per-operator comparison: the two epochs' functions run in two processes, one of
        // which has ended.
        let verdict = judge(&metrics, None, bounds, false).verdict;
        Ok(Succession::Judged {
            metrics,
            verdict,
            reordered,
        })
    }

    /// Drops the staged candidate `generation`; the discard ends once every process of a
    /// sandbox across hosts dropped it.
    ///
    /// # Errors
    ///
    /// A weight its load added that the store did not give back ([`forget_weights`]).
    fn discard(&mut self, generation: u64, peers: &Peers) -> std::result::Result<(), Failure> {
        if self
            .staged
            .as_ref()
            .is_some_and(|staged| staged.generation == generation)
        {
            self.discard_staged()?;
        }
        peers.agree((), drop)
    }

    /// Drops whatever candidate is staged, the weights its load added, the tables its model
    /// wrote and the modules only it loaded.
    ///
    /// # Errors
    ///
    /// A weight its load added that the store did not give back ([`forget_weights`]).
    fn discard_staged(&mut self) -> std::result::Result<(), Failure> {
        if let Some(staged) = self.staged.take() {
            for (rank, candidate) in self.ranks.iter().zip(staged.candidates) {
                if let Some((.., order)) = candidate.replacement {
                    forget_weights(rank, weights_beside(&order, &rank.serving))?;
                }
                rank.store.release_tables();
            }
            self.release_unused();
        }
        Ok(())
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

/// The weights of `order` the model of `kept` does not read, the tables a model writes aside
/// (their storage is the store's tables'): what a load of `order` added beside a model that
/// serves from `kept`, or what a model of `kept` that replaced one of `order` no longer serves.
fn weights_beside(
    order: &[(nn::WeightKey, bool)],
    kept: &[(nn::WeightKey, bool)],
) -> Vec<nn::WeightKey> {
    let mut seen: HashSet<&nn::WeightKey> = kept
        .iter()
        .filter(|(_, writable)| !*writable)
        .map(|(key, _)| key)
        .collect();
    // A load may reach a weight more than once; each is given back once.
    order
        .iter()
        .filter(|(key, writable)| !*writable && seen.insert(key))
        .map(|(key, _)| key.clone())
        .collect()
}

/// Gives back `weights` of `rank`'s store: a read-only store holds the weights the serving
/// epoch did not retain (a candidate's derived and converted weights) in device storage of this
/// process alone, so a weight no model of the sandbox reads is released here or never. The
/// storage is freed once the last tensor over it (a dropped candidate's model) is gone.
///
/// # Errors
///
/// A poisoned failure when the store does not give them back: the sandbox would hold device
/// storage it no longer accounts for, so it ends, and the engine starts another.
fn forget_weights(
    rank: &ShadowRank,
    weights: Vec<nn::WeightKey>,
) -> std::result::Result<(), Failure> {
    if weights.is_empty() {
        return Ok(());
    }
    let count = weights.len();
    rank.store.forget(&weights).map_err(|error| {
        Failure::poisoned(format!(
            "giving back {count} weights no model of the sandbox reads on {}: {error}",
            rank.device
        ))
    })?;
    tracing::info!(
        device = rank.device.0,
        weights = count,
        "the shadow sandbox gave back the weights no model of it reads"
    );
    Ok(())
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
    // The candidate's comparison region, or else the rank's, which it holds from its opening:
    // the comparison allocates nothing of its own.
    let region = candidate
        .comparison
        .as_ref()
        .unwrap_or(&rank.comparison)
        .lease();
    let comparison = Arc::new(Mutex::new(ops::Comparison::new(region)));

    rank.watch.phase("comparing the changed operators");
    service::lock(&rank.cache).reset_arena(&rank.stream)?;
    reset_region(&rank.region, &rank.stream)?;
    rank.runner
        .start_probe_slots(&plan.steps[0].columns, slots)?;
    for (index, earlier) in plan.steps[..step].iter().enumerate() {
        rank.watch
            .step(format!("probe step {index} ({})", earlier.label));
        let bucket = &plan.buckets[earlier.bucket];
        let graphs = Forward::graphs(&rank.runner);
        graphs.run_shadow_eager(
            &rank.runner,
            bucket,
            (Arc::clone(&rank.kernels), Arc::clone(&rank.watch) as _),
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
        Some((model, runner, region, _)) => {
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
    rank.watch
        .step(format!("probe step {step} ({}), compared", target.label));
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
/// generation and runner when `candidates` is `None`, else with each rank's candidate (which
/// goes on from the rank's baseline's choices). The baseline's generation goes on from
/// `forced`'s choices on each rank that computes logits when it is given (a predecessor epoch's
/// suite, [`Session::succeed`]), and from its own otherwise. With `grant`, the baseline's suite
/// starts and computes each step only as the grant passes it.
///
/// A rank whose suite fails reports its error at once, on its own thread: the other ranks may be
/// waiting inside a collective for it, so the join that returns every rank's result may never
/// complete, and the engine's timeout would otherwise end the sandbox with no word of the cause.
fn run_suites(
    ranks: &mut [ShadowRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ProbePlan,
    (forced, grant): (Option<&SuiteOutputs>, Option<&Grant>),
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
                    spawn_rank(scope, index, move || {
                        let (runner, region) = match candidate.replacement.as_mut() {
                            Some((_, runner, region, _)) => (
                                runner,
                                region.as_ref().map_or(&rank.region, |(region, _)| region),
                            ),
                            None => (&mut rank.runner, &rank.region),
                        };
                        reported(
                            index,
                            run_suite(
                                runner,
                                (
                                    &rank.cache,
                                    region,
                                    &rank.tables,
                                    &rank.stream,
                                    &mut rank.readback,
                                ),
                                (kernels, &rank.watch),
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
                    // A rank computing logits goes on from `forced`'s choices, as a candidate's
                    // goes on from the baseline's.
                    let forced = forced.filter(|_| rank.baseline.is_some());
                    spawn_rank(scope, index, move || {
                        reported(
                            index,
                            run_suite(
                                &mut rank.runner,
                                (
                                    &rank.cache,
                                    &rank.region,
                                    &rank.tables,
                                    &rank.stream,
                                    &mut rank.readback,
                                ),
                                (kernels, &rank.watch),
                                plan,
                                (forced, grant),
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
    (cache, region, tables, stream, readback): (
        &Mutex<KvCacheMemory>,
        &Arc<Storage>,
        &BlockTables,
        &Stream,
        &mut PinnedReadback,
    ),
    (kernels, watch): (Arc<ops::Generation>, &Arc<Watch>),
    plan: &ProbePlan,
    (baseline, grant): (Option<&SuiteOutputs>, Option<&Grant>),
) -> Result<Option<SuiteOutputs>> {
    let mut side = RankSide {
        runner,
        cache,
        region,
        tables,
        stream,
        readback,
        kernels,
        watch,
    };
    match grant {
        Some(grant) => run_steps(&mut Granted { side, grant }, plan, baseline),
        None => run_steps(&mut side, plan, baseline),
    }
}

/// What computes the probe suite's steps on one rank: the device behind [`run_steps`].
pub(super) trait ProbeSide {
    /// Starts every slot of `plan` with no history, over an empty cache.
    fn start(&mut self, plan: &ProbePlan) -> Result<()>;

    /// Computes step `index` of `plan` and reads its outputs; `None` for a rank whose steps
    /// compute no logits of their own.
    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>>;

    /// Writes `futures` as the first next inputs of `slot`: the token the slot's next step
    /// reads and, after it, the drafts a verification of the slot reads.
    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()>;

    /// Batched counterpart of [`Self::force`]: defaults to sequential `force` calls and is
    /// overridden by GPU ranks to sync once across all forced slots of a step.
    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        for &(slot, futures) in updates {
            self.force(slot, futures)?;
        }
        Ok(())
    }
}

/// A rank's runner computing the suite under `kernels` over the sandbox's cache and tables.
struct RankSide<'a> {
    runner: &'a mut StepRunner,
    cache: &'a Mutex<KvCacheMemory>,
    region: &'a Arc<Storage>,
    tables: &'a BlockTables,
    stream: &'a Stream,
    readback: &'a mut PinnedReadback,
    kernels: Arc<ops::Generation>,
    watch: &'a Arc<Watch>,
}

/// Metadata for a single step's async DMA copies queued into a rank's reusable [`PinnedBuffer`]
/// before [`crate::runner::graphs::Graphs::run_shadow_eager`]'s single stream synchronization.
struct StagedReadback {
    pinned: Arc<PinnedBuffer>,
    issued: platform::Issued,
    chosen_len: usize,
    logits_offset: usize,
    logits_len: usize,
    logits_dtype: DType,
    state: Option<(usize, usize, usize, usize, usize)>,
}

impl ProbeSide for RankSide<'_> {
    fn start(&mut self, plan: &ProbePlan) -> Result<()> {
        self.watch.phase("computing the probe suite");
        service::lock(self.cache).reset_arena(self.stream)?;
        reset_region(self.region, self.stream)?;
        let slots: Vec<u32> = (1..=plan.slots).collect();
        self.runner
            .start_probe_slots(&plan.steps[0].columns, &slots)?;
        Ok(())
    }

    fn step(&mut self, plan: &ProbePlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        self.watch
            .step(format!("probe step {index} ({})", step.label));
        let bucket = &plan.buckets[step.bucket];
        let rows = bucket.logits() as usize;
        let speculates = plan.speculates();
        let runner = &*self.runner;
        let tables = self.tables;
        let readback = &mut *self.readback;
        let staged = Forward::graphs(runner).run_shadow_eager(
            runner,
            bucket,
            (Arc::clone(&self.kernels), Arc::clone(self.watch) as _),
            |block| runner.probe_inputs(bucket, &step.columns, tables, block),
            |stream| {
                let Some((chosen, logits)) = runner.shadow_forward(bucket)? else {
                    return Ok(None);
                };
                let staged =
                    queue_probe_readback(runner, stream, readback, (&chosen, &logits), speculates)?;
                Ok(Some(staged))
            },
        )?;
        let Some(staged) = staged else {
            return Ok(None);
        };
        let outputs = decode_probe_readback(runner, staged, rows, &step.columns.slots)?;
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        Ok(self.runner.set_probe_futures(slot, futures)?)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        Ok(self.runner.set_probe_futures_batch(updates)?)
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
pub(super) fn run_steps(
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
                let mut updates = Vec::new();
                let futures = step.columns.slots.iter().zip(&outputs.futures);
                for ((&slot, next), kept) in futures.zip(&kept.futures) {
                    // Both rows hold the token and every draft a verification of the serving
                    // generation reads; a candidate's wider row keeps its own past them.
                    let width = next.len().min(kept.len());
                    if next[..width] != kept[..width] {
                        let slot = u32::try_from(slot).context("a probe slot past u32")?;
                        updates.push((slot, &kept[..width]));
                    }
                }
                if !updates.is_empty() {
                    side.force_batch(&updates)?;
                }
            } else {
                let forced_tokens: Vec<(u32, [u32; 1])> =
                    last_choices((step, bucket), &outputs, kept)
                        .into_iter()
                        .filter(|&(_, chose, kept)| chose != kept)
                        .map(|(slot, _, kept)| (slot, [kept]))
                        .collect();
                if !forced_tokens.is_empty() {
                    let updates: Vec<(u32, &[u32])> = forced_tokens
                        .iter()
                        .map(|(slot, tok)| (*slot, tok.as_slice()))
                        .collect();
                    side.force_batch(&updates)?;
                }
            }
        }
        steps.push(outputs);
    }
    Ok((!steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Whether `own`, a rank's already-computed free-running suite, differed from `predecessor` at
/// any step `0..plan.steps.len() - 1` in a way that [`run_steps`] would teacher-force into a
/// subsequent step. Returns `false` when every next input read by steps `1..` already matches
/// `predecessor`, so [`Session::succeed`] can compare `own` directly without a second GPU pass.
pub(super) fn needs_forced_rerun(
    plan: &ProbePlan,
    predecessor: &SuiteOutputs,
    own: &SuiteOutputs,
) -> bool {
    if predecessor.steps.len() != own.steps.len() || predecessor.steps.len() != plan.steps.len() {
        return true;
    }
    let last_feeding = plan.steps.len().saturating_sub(1);
    for index in 0..last_feeding {
        let kept = &predecessor.steps[index];
        let next = &own.steps[index];
        let step = &plan.steps[index];
        let bucket = &plan.buckets[step.bucket];
        if plan.speculates() {
            if next.futures.len() != kept.futures.len() || next.lengths != kept.lengths {
                return true;
            }
            for (next_row, kept_row) in next.futures.iter().zip(&kept.futures) {
                let width = next_row.len().min(kept_row.len());
                if next_row[..width] != kept_row[..width] {
                    return true;
                }
            }
        } else {
            for (_, chose, kept_tok) in last_choices((step, bucket), next, kept) {
                if chose != kept_tok {
                    return true;
                }
            }
        }
    }
    false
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
pub(super) fn refreshes_baseline(
    baseline: &[Option<SuiteOutputs>],
    staged: &[Option<SuiteOutputs>],
) -> bool {
    baseline
        .iter()
        .zip(staged)
        .any(|(kept, next)| match (kept, next) {
            (Some(kept), Some(next)) => {
                kept.steps.len() != next.steps.len()
                    || kept.steps.iter().zip(&next.steps).any(|(kept, next)| {
                        kept.chosen != next.chosen
                            || kept.futures != next.futures
                            || kept.lengths != next.lengths
                    })
            }
            (None, None) => false,
            _ => true,
        })
}

/// Queues async DtoH copies of `chosen`, `logits`, and (when `speculates`) the whole `future`
/// and `lengths` tables into `readback`'s reusable page-locked host buffer on `stream`, behind
/// the step's forward and ahead of [`crate::runner::graphs::Graphs::run_shadow_eager`]'s single
/// synchronization.
fn queue_probe_readback(
    runner: &StepRunner,
    stream: &Stream,
    readback: &mut PinnedReadback,
    (chosen, logits): (&Tensor, &Tensor),
    speculates: bool,
) -> crate::error::Result<StagedReadback> {
    let tensor_lease = |tensor: &Tensor| -> crate::error::Result<(platform::Lease, usize)> {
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
        let lease = crate::runner::span(tensor, bytes as u64)?;
        Ok((lease, bytes))
    };

    let (chosen_src, chosen_len) = tensor_lease(chosen)?;
    let (logits_src, logits_len) = tensor_lease(logits)?;
    let logits_offset = chosen_len.next_multiple_of(16);
    let mut total = logits_offset + logits_len;

    let state_leases = if speculates {
        let (future_src, future_stride, future_width, lengths_src) = runner.probe_state_leases()?;
        let future_offset = total.next_multiple_of(16);
        let future_len = future_src.bytes() as usize;
        let lengths_offset = (future_offset + future_len).next_multiple_of(16);
        let lengths_len = lengths_src.bytes() as usize;
        total = lengths_offset + lengths_len;
        Some((
            future_src,
            lengths_src,
            (
                future_offset,
                future_stride,
                future_width,
                lengths_offset,
                lengths_len,
            ),
        ))
    } else {
        None
    };

    let pinned = readback.ensure(total)?;
    let dst = pinned.lease();
    let mut batch = platform::CopyBatch::new();
    batch.push(dst.slice(0, chosen_len as u64)?, chosen_src)?;
    batch.push(
        dst.slice(logits_offset as u64, logits_len as u64)?,
        logits_src,
    )?;
    let state = if let Some((future_src, lengths_src, meta)) = state_leases {
        let (future_offset, _, _, lengths_offset, lengths_len) = meta;
        batch.push(
            dst.slice(future_offset as u64, future_src.bytes())?,
            future_src,
        )?;
        batch.push(
            dst.slice(lengths_offset as u64, lengths_len as u64)?,
            lengths_src,
        )?;
        Some(meta)
    } else {
        None
    };
    let issued = batch.submit(stream)?;
    Ok(StagedReadback {
        pinned,
        issued,
        chosen_len,
        logits_offset,
        logits_len,
        logits_dtype: logits.dtype(),
        state,
    })
}

/// Decodes a synchronized [`StagedReadback`] from its page-locked host buffer into
/// [`StepOutputs`], converting large BF16/F16 logits buffers in parallel across bounded threads.
fn decode_probe_readback(
    runner: &StepRunner,
    staged: StagedReadback,
    rows: usize,
    step_slots: &[i32],
) -> Result<StepOutputs> {
    // `run_shadow_eager` already synchronized the stream, so releasing `issued` completes at
    // once and returns every copy lease before reading the pinned buffer.
    staged.issued.wait()?;
    // SAFETY: the stream synchronized before `staged.issued.wait()` returned, so no device DMA
    // writes `staged.pinned` while we read it.
    let raw = unsafe { staged.pinned.as_slice() };
    let chosen_bytes = &raw[..staged.chosen_len];
    let logits_bytes = &raw[staged.logits_offset..staged.logits_offset + staged.logits_len];

    let chosen: Vec<u32> = chosen_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect();

    let logits = match staged.logits_dtype {
        DType::F32 => {
            let count = logits_bytes.len() / 4;
            let mut out = vec![0.0_f32; count];
            #[cfg(target_endian = "little")]
            bytemuck::cast_slice_mut::<f32, u8>(&mut out)
                .copy_from_slice(&logits_bytes[..count * 4]);
            #[cfg(not(target_endian = "little"))]
            for (dst, word) in out.iter_mut().zip(logits_bytes.as_chunks::<4>().0) {
                *dst = f32::from_ne_bytes(*word);
            }
            out
        }
        DType::BF16 => decode_half_logits(logits_bytes, |bits| bf16::from_bits(bits).to_f32()),
        DType::F16 => decode_half_logits(logits_bytes, |bits| f16::from_bits(bits).to_f32()),
        other => {
            return Err(crate::error::Error::Invariant(format!(
                "a probe step's logits are {other:?}"
            ))
            .into());
        }
    };

    let mut futures = Vec::new();
    let mut lengths = Vec::new();
    if let Some((future_offset, future_stride, future_width, lengths_offset, lengths_len)) =
        staged.state
    {
        let future_bytes = &raw[future_offset..lengths_offset];
        let lengths_bytes = &raw[lengths_offset..lengths_offset + lengths_len];
        let future_words: &[u32] = bytemuck::cast_slice(future_bytes);
        let length_words: &[i32] = bytemuck::cast_slice(lengths_bytes);
        futures.reserve(step_slots.len());
        lengths.reserve(step_slots.len());
        for &slot in step_slots {
            let slot = u32::try_from(slot).context("a probe slot past u32")?;
            let row = runner.probe_slot_row(slot)?;
            let start = row * future_stride;
            let row_slice = future_words
                .get(start..start + future_width)
                .with_context(|| format!("probe future row {row} out of bounds"))?;
            futures.push(row_slice.to_vec());
            let len_i32 = *length_words
                .get(row)
                .with_context(|| format!("probe length row {row} out of bounds"))?;
            let len = u32::try_from(len_i32).map_err(|_| {
                crate::error::Error::Invariant(format!("slot {slot} holds a length of {len_i32}"))
            })?;
            lengths.push(len);
        }
    }

    Ok(StepOutputs {
        rows,
        chosen,
        logits,
        futures,
        lengths,
    })
}

/// Converts a contiguous slice of 16-bit floating-point logits into `Vec<f32>`, fanning out
/// across bounded host threads for multi-row verification steps (e.g. 32 × 248K elements).
fn decode_half_logits(bytes: &[u8], convert: impl Fn(u16) -> f32 + Sync) -> Vec<f32> {
    let pairs = bytes.as_chunks::<2>().0;
    let count = pairs.len();
    let mut out = vec![0.0_f32; count];
    if count < 524_288 {
        for (dst, half) in out.iter_mut().zip(pairs) {
            *dst = convert(u16::from_ne_bytes(*half));
        }
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8);
    let chunk = count.div_ceil(threads);
    std::thread::scope(|scope| {
        for (dst_chunk, src_chunk) in out.chunks_mut(chunk).zip(pairs.chunks(chunk)) {
            let convert = &convert;
            scope.spawn(move || {
                for (dst, half) in dst_chunk.iter_mut().zip(src_chunk) {
                    *dst = convert(u16::from_ne_bytes(*half));
                }
            });
        }
    });
    out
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
pub(super) fn changed_paths(serving: &Keys, candidate: &Keys) -> Vec<String> {
    let served: BTreeSet<&str> = serving.iter().map(|(_, entry)| entry.as_str()).collect();
    candidate
        .iter()
        .filter(|(_, entry)| !served.contains(entry.as_str()))
        .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The graph options the sandbox computes for `options`, a generation's: a synthetic rule's
/// verifications are judged under the standard rule. The synthetic rule accepts a draft by the
/// request's draw against a rate, whatever the tokens, so its probe steps would commit drafts the
/// model did not choose and never reach a partial acceptance the model's choices make; under the
/// standard rule a greedy verification accepts exactly the drafts the target chooses, which is
/// the path every standard deployment serves and the one the near-tie judgement reads. The
/// verification's forward is the same under both rules: only the acceptance kernel's rule
/// differs. The block rule reads distributions, which shape its verifications, and is kept.
pub(super) fn judged(options: &GraphOptions) -> GraphOptions {
    let mut judged = options.clone();
    if judged.rejection_sample_method == proto::config::RejectionSampleMethod::Synthetic {
        judged.rejection_sample_method = proto::config::RejectionSampleMethod::Standard;
        judged.synthetic_acceptance_length = None;
    }
    judged
}

/// Whether `stated` opens the same model target options as `serving` (draft count, acceptance
/// rule, draft sample method, and external drafter checkpoint, which `Model::open` reads
/// alongside the modules). A change in any of these must remodel the sandbox rather than take
/// the kernel-source-only path.
pub(super) fn same_model_options(stated: &GraphOptions, serving: &GraphOptions) -> bool {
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
