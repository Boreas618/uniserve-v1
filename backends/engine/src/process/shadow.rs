//! Warm resident shadow sandbox for isolated pre-load candidate verification.
//!
//! Spawns one lightweight child process asynchronously once the serving engine enters
//! [`Lifecycle::Serving`]. The resident shadow process maps the deployment's committed weights
//! zero-copy read-only from the host's Storage Server (`WeightStore::new_readonly`, `0 B` extra
//! weight HBM), holds a tiny local KV cache (`slots = 2`) and a single local eager scratch buffer
//! sized for two deterministic probe buckets (`prefill(min(64, max_model_len))` and `decode(1)`),
//! and captures **no CUDA graphs**.
//!
//! On every kernel/model hot-update `Prepare`, before the live serving engine touches any
//! candidate `.cubin`, KV cache segment, or CUDA graph:
//!
//! 1. The shadow compiles/loads only the changed/missing modules (populating the shared disk
//!    compile cache so the live engine subsequently hits cache with zero double compilation) and
//!    runs `prefill -> decode` back-to-back in continuous eager mode (zero intermediate host syncs
//!    so hardware PDL overlap fires identically to production).
//! 2. A two-phase watchdog enforces Phase 1 (compile/load) and Phase 2 (strict GPU forward bound)
//!    on the parent side; on hang, illegal instruction (`715`), illegal memory access (`700`), or
//!    process crash, the parent `SIGKILL`s only the shadow's process group, spawns a clean
//!    replacement shadow asynchronously in the background, and fails `Prepare` with zero impact on
//!    the live serving engine.
//! 3. Numerical accuracy is judged end-to-end against cached per-rank baseline logits (~50-150 ms
//!    per update). Only when divergence exceeds `compare_tolerance` or produces non-finite values
//!    does the healthy shadow lazily run an on-demand per-operator [`ops::Comparison`] diagnostic
//!    to pinpoint the diverging operator.
//! 4. On `Commit`, the shadow promotes the staged candidate and its probe outputs to the new
//!    baseline in `0 ms`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use half::{bf16, f16};
use nn::family::ExpertOrder;
use platform::{Allocator, Budget, Device, DeviceId, DevicePtr, DeviceRange, PoolKind, Stream};
use proto::config::{EngineArgs, GraphOptions, WorkerGroupRole};
use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};
use tensor::{DType, Tensor};
use uniserve::sampling::commit::{self, COMMIT_FIELDS};
use uniserve::sampling::parameters::PARAMETER_COLUMNS;

use crate::batch::philox::DrawAddress;
use crate::batch::{Columns, Row, Rows, StepMode};
use crate::memory::allocation::Storage;
use crate::memory::client::{StorageClient, StorageLaunch};
use crate::memory::exclusive::LocalStorage;
use crate::memory::pool::{CacheRegions, KvCacheMemory};
use crate::memory::tables::BlockTables;
use crate::memory::weights::WeightStore;
use crate::package::PackageModel;
use crate::parallel::HostGroup;
use crate::process::binding::Target;
use crate::process::ranks::{
    FIRST_GENERATION, Keys, ModelRunner, encoder_class, fewest_units, group_over, keys, meetings,
    meta_owners, step_barriers,
};
use crate::runner::Forward;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::step::StepRunner;

/// Distinct engine launch ID used by the resident shadow's read-only Storage Server connections so
/// it never collides with live engine launch IDs (`1, 2, ...`).
const SHADOW_ENGINE_ID: u64 = u64::MAX - 1;

/// Maximum tokens used for the shadow's deterministic prefill probe bucket.
const PROBE_PREFILL_TOKENS: u32 = 64;

/// Top-k candidates extracted per probe step for the `agreement` probe (`Model::forward`).
const AGREEMENT_TOP_K: usize = 5;

/// Phase 1 timeout covering initial shadow warm-up and candidate compilation/module loading.
const COMPILE_TIMEOUT: Duration = Duration::from_secs(300);

/// Minimum Phase 2 timeout for the 2-step GPU forward execution watchdog.
const MIN_GPU_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum trailing stderr bytes retained from the shadow child for failure diagnostics.
const STDERR_TAIL_LIMIT: usize = 64 * 1024;

/// Maximum single IPC frame size (`16 MiB`).
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Extra headroom added to the shadow's local eager scratch buffer so small model/kernel edits do
/// not immediately force reallocation.
const SCRATCH_HEADROOM_BYTES: usize = 64 * 1024 * 1024;

/// Bootstrap specification serialized into a sealed memfd and passed to `--shadow-worker <FD>`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ShadowSpec {
    launch: EngineArgs,
    storage: StorageLaunch,
    serving_options: GraphOptions,
}

/// Request sent from the live engine's [`ShadowSandbox`] to the resident shadow child.
#[derive(Debug, Serialize, Deserialize)]
enum ShadowRequest {
    Verify {
        generation: u64,
        stated: GraphOptions,
        serving: GraphOptions,
        compare_tolerance: f64,
    },
    Commit {
        generation: u64,
        options: GraphOptions,
    },
    Discard {
        generation: u64,
    },
    Shutdown,
}

/// Frame sent from the resident shadow child back to [`ShadowSandbox`].
#[derive(Debug, Serialize, Deserialize)]
enum ShadowFrame {
    /// Resident shadow finished initializing weights, communicators, and baseline probe outputs.
    Ready {
        init_ms: u64,
        ranks: usize,
        prefill_tokens: u32,
    },
    /// Candidate modules are compiled and loaded; the 2-step continuous GPU forward is starting.
    /// Transitions the parent watchdog from Phase 1 (`COMPILE_TIMEOUT`) to Phase 2 (`gpu_timeout`).
    Executing,
    /// Candidate forward completed cleanly on every rank with no sticky CUDA errors.
    Verified(VerifyOutcome),
    /// Candidate failed compilation, loading, CUDA execution, or an unrecoverable error.
    Failed { reason: String, poisoned: bool },
    /// Acknowledgement for `Commit` or `Discard`.
    Ack,
}

/// Verification summary returned by the resident shadow sandbox to `MainProcess::prepare`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifyOutcome {
    /// Largest relative logits difference across all ranks and both probe steps (`NaN` or `inf`
    /// when any non-finite value appeared).
    pub(crate) max_relative_diff: f64,
    /// Candidate greedy chosen token per probe step on rank 0 (`[prefill, decode]`).
    pub(crate) chosen: Vec<u32>,
    /// Candidate top-5 token IDs per probe step on rank 0 (for `agreement` probe).
    pub(crate) candidates: Vec<Vec<u32>>,
    /// Baseline greedy chosen token per probe step on rank 0.
    pub(crate) baseline_chosen: Vec<u32>,
    /// Baseline top-5 token IDs per probe step on rank 0.
    pub(crate) baseline_candidates: Vec<Vec<u32>>,
    /// Elapsed wall time of the 2-step GPU forward inside the shadow, in milliseconds.
    pub(crate) forward_ms: u64,
    /// Optional per-operator diagnostic populated ONLY when `max_relative_diff` exceeded
    /// `compare_tolerance` or was non-finite.
    pub(crate) diagnostic: Option<String>,
}

/// Live child process state protected by [`ShadowSandbox`]'s mutex.
struct ChildState {
    child: Child,
    pid: i32,
    ipc: UnixStream,
    /// Write end of the lifeline pipe passed to `--lifeline <FD>` in the shadow child. Kept open
    /// for the lifetime of the child (and closed automatically by the OS if the parent process
    /// dies via `SIGKILL`), avoiding `PR_SET_PDEATHSIG` thread-exit hazards when spawned from a
    /// worker thread.
    _lifeline: OwnedFd,
    ready: bool,
    stderr_tail: Arc<Mutex<VecDeque<u8>>>,
}

impl ChildState {
    fn kill_and_reap(&mut self) {
        if self.pid > 0 {
            // SAFETY: child called `setpgid(0, 0)` in `pre_exec`, so `-self.pid` targets only the
            // shadow process group (and any compiler/Triton children it spawned).
            unsafe {
                libc::kill(-self.pid, libc::SIGKILL);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn stderr_summary(&self) -> String {
        let guard = service::lock(&self.stderr_tail);
        let bytes: Vec<u8> = guard.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            String::new()
        } else {
            // Keep the last ~1500 chars so PrepareFailed messages remain readable.
            let tail: String = trimmed
                .chars()
                .rev()
                .take(1500)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            format!("\n--- shadow stderr tail ---\n{tail}")
        }
    }
}

/// Parent-side handle to the warm resident shadow sandbox process.
pub(crate) struct ShadowSandbox {
    spec: Mutex<ShadowSpec>,
    state: Mutex<Option<ChildState>>,
}

impl ShadowSandbox {
    /// Returns whether this engine launch should run a local resident shadow sandbox: CUDA devices
    /// present, real checkpoint weights (not `dummy`), and the first serving worker group resides
    /// completely on this host.
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        if launch.devices.is_empty() || launch.engine_config.load.format == "dummy" {
            return false;
        }
        let groups = &launch.engine_config.parallel.worker_groups;
        let Some(group) = groups
            .iter()
            .find(|group| group.role == WorkerGroupRole::Model && !group.ranks.is_empty())
        else {
            return false;
        };
        if !group.ranks.iter().all(|rank| rank.host == launch.host) {
            return false;
        }
        // Expert unions span all local devices; verify all groups are local when union is enabled.
        if launch.engine_config.expert_union()
            && !groups
                .iter()
                .all(|g| g.ranks.iter().all(|r| r.host == launch.host))
        {
            return false;
        }
        true
    }

    /// Spawns the resident shadow process asynchronously in the background (`0 ms` startup delay on
    /// the live engine's serving readiness path).
    pub(crate) fn spawn_async(
        launch: EngineArgs,
        storage: StorageLaunch,
        serving_options: GraphOptions,
    ) -> Arc<Self> {
        let sandbox = Arc::new(Self {
            spec: Mutex::new(ShadowSpec {
                launch,
                storage,
                serving_options,
            }),
            state: Mutex::new(None),
        });
        Self::schedule_spawn(Arc::clone(&sandbox));
        sandbox
    }

    /// Launches a replacement shadow child on a detached background thread so neither startup nor
    /// recovery after a faulted candidate stalls the live engine.
    fn schedule_spawn(sandbox: Arc<Self>) {
        let _ = std::thread::Builder::new()
            .name("shadow-spawn".to_owned())
            .spawn(move || {
                let spec = service::lock(&sandbox.spec).clone();
                match spawn_child(&spec) {
                    Ok(child) => {
                        let mut guard = service::lock(&sandbox.state);
                        if let Some(mut old) = guard.replace(child) {
                            old.kill_and_reap();
                        }
                    }
                    Err(error) => {
                        tracing::warn!(%error, "failed to spawn resident shadow sandbox");
                    }
                }
            });
    }

    /// Verifies a candidate generation inside the warm resident shadow sandbox BEFORE the live
    /// engine compiles/loads any candidate `.cubin` or touches its graphs or KV cache.
    ///
    /// Enforces a two-phase watchdog:
    /// - Phase 1 (`COMPILE_TIMEOUT`): initial shadow readiness + candidate compile/load until the
    ///   child sends [`ShadowFrame::Executing`].
    /// - Phase 2 (`gpu_timeout.max(MIN_GPU_TIMEOUT)`): 2-step continuous GPU forward execution.
    ///
    /// On timeout, crash, or poisoned CUDA context, kills only the shadow process group, respawns
    /// a fresh shadow asynchronously in the background, and returns `Err` so `Prepare` fails
    /// cleanly without affecting the live serving engine.
    pub(crate) fn verify(
        self: &Arc<Self>,
        generation: u64,
        stated: GraphOptions,
        serving: GraphOptions,
        compare_tolerance: f64,
        gpu_timeout: Duration,
    ) -> Result<VerifyOutcome> {
        let gpu_timeout = gpu_timeout.max(MIN_GPU_TIMEOUT);
        let mut guard = service::lock(&self.state);

        // Ensure a live child exists (it may have died or not finished spawning yet).
        if guard.is_none() {
            let spec = service::lock(&self.spec).clone();
            *guard = Some(spawn_child(&spec).context("spawning resident shadow sandbox")?);
        }

        let result = (|| -> Result<(VerifyOutcome, bool)> {
            let child = guard
                .as_mut()
                .ok_or_else(|| anyhow!("resident shadow sandbox unavailable"))?;

            // Wait for initial warm-up `Ready` if this `Prepare` arrived immediately after boot.
            if !child.ready {
                match read_frame_timeout(&mut child.ipc, COMPILE_TIMEOUT) {
                    Ok(ShadowFrame::Ready {
                        init_ms,
                        ranks,
                        prefill_tokens,
                    }) => {
                        child.ready = true;
                        tracing::info!(
                            init_ms,
                            ranks,
                            prefill_tokens,
                            "resident shadow sandbox is ready"
                        );
                    }
                    Ok(ShadowFrame::Failed { reason, .. }) => {
                        bail!("resident shadow initialization failed: {reason}");
                    }
                    Ok(other) => {
                        bail!("unexpected frame while waiting for shadow readiness: {other:?}");
                    }
                    Err(error) => {
                        let tail = child.stderr_summary();
                        bail!("resident shadow did not become ready: {error:#}{tail}");
                    }
                }
            }

            let request = ShadowRequest::Verify {
                generation,
                stated,
                serving,
                compare_tolerance,
            };
            write_frame(&mut child.ipc, &request).with_context(|| {
                format!(
                    "sending Verify(generation={generation}) to resident shadow{}",
                    child.stderr_summary()
                )
            })?;

            // Phase 1: wait for compile/load to complete and GPU execution to begin.
            let phase1_frame =
                read_frame_timeout(&mut child.ipc, COMPILE_TIMEOUT).map_err(|error| {
                    anyhow!(
                        "resident shadow failed or timed out during compile/load (limit {}s): \
                         {error:#}{}",
                        COMPILE_TIMEOUT.as_secs(),
                        child.stderr_summary()
                    )
                })?;

            let final_frame = match phase1_frame {
                ShadowFrame::Executing => {
                    // Phase 2: strict GPU forward watchdog.
                    read_frame_timeout(&mut child.ipc, gpu_timeout).map_err(|error| {
                        anyhow!(
                            "resident shadow GPU forward hung or crashed (limit {}s): {error:#}{}",
                            gpu_timeout.as_secs(),
                            child.stderr_summary()
                        )
                    })?
                }
                other => other,
            };

            match final_frame {
                ShadowFrame::Verified(outcome) => Ok((outcome, false)),
                ShadowFrame::Failed { reason, poisoned } => {
                    if poisoned {
                        bail!(
                            "resident shadow caught fatal fault: {reason}{}",
                            child.stderr_summary()
                        );
                    }
                    Err(anyhow!("resident shadow rejected candidate: {reason}"))
                }
                other => bail!("unexpected frame from resident shadow: {other:?}"),
            }
        })();

        match result {
            Ok((outcome, _)) => Ok(outcome),
            Err(error) => {
                // Determine whether the shadow child is still healthy (e.g. clean compile error) or
                // must be killed and respawned (CUDA sticky error, hang, EOF, unexpected state).
                let needs_respawn = !error
                    .to_string()
                    .starts_with("resident shadow rejected candidate:");
                if needs_respawn {
                    if let Some(mut dead) = guard.take() {
                        dead.kill_and_reap();
                    }
                    drop(guard);
                    tracing::warn!(
                        generation,
                        %error,
                        "restarting resident shadow sandbox in background after candidate fault"
                    );
                    Self::schedule_spawn(Arc::clone(self));
                }
                Err(error)
            }
        }
    }

    /// Promotes the staged candidate and its probe outputs to the shadow's new baseline (`0 ms`).
    pub(crate) fn commit(self: &Arc<Self>, generation: u64, options: GraphOptions) {
        service::lock(&self.spec).serving_options = options.clone();
        let mut guard = service::lock(&self.state);
        let Some(child) = guard.as_mut() else {
            return;
        };
        if !child.ready {
            return;
        }
        let req = ShadowRequest::Commit {
            generation,
            options,
        };
        let ok = write_frame(&mut child.ipc, &req).is_ok()
            && matches!(
                read_frame_timeout(&mut child.ipc, Duration::from_secs(10)),
                Ok(ShadowFrame::Ack)
            );
        if !ok {
            tracing::warn!(
                generation,
                "resident shadow failed to commit baseline; respawning in background"
            );
            if let Some(mut dead) = guard.take() {
                dead.kill_and_reap();
            }
            drop(guard);
            Self::schedule_spawn(Arc::clone(self));
        }
    }

    /// Drops any staged candidate inside the resident shadow after a failed prepare or rollback.
    pub(crate) fn discard(&self, generation: u64) {
        let mut guard = service::lock(&self.state);
        let Some(child) = guard.as_mut() else {
            return;
        };
        if !child.ready {
            return;
        }
        let req = ShadowRequest::Discard { generation };
        let failed = write_frame(&mut child.ipc, &req).is_err()
            || !matches!(
                read_frame_timeout(&mut child.ipc, Duration::from_secs(5)),
                Ok(ShadowFrame::Ack)
            );
        if failed && let Some(mut dead) = guard.take() {
            dead.kill_and_reap();
        }
    }
}

impl Drop for ShadowSandbox {
    fn drop(&mut self) {
        if let Some(mut child) = service::lock(&self.state).take() {
            let _ = write_frame(&mut child.ipc, &ShadowRequest::Shutdown);
            let _ = child.ipc.shutdown(std::net::Shutdown::Both);
            // Give the child a brief moment to exit cleanly before SIGKILL.
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                if matches!(child.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            child.kill_and_reap();
        }
    }
}

/// Spawns `uniserve engine --shadow-worker <spec_fd> --shadow-ipc <ipc_fd> --lifeline <pipe_fd>`
/// in its own process group. Lifetime is bound to the parent process via the lifeline pipe (never
/// `PR_SET_PDEATHSIG`, which fires on spawning-thread exit on Linux).
fn spawn_child(spec: &ShadowSpec) -> Result<ChildState> {
    let exe = std::env::current_exe().context("resolving current executable for shadow worker")?;

    // Serialize ShadowSpec into an anonymous memfd.
    let spec_bytes = rmp_serde::to_vec_named(spec).context("serializing ShadowSpec")?;
    let spec_fd = create_memfd(&spec_bytes).context("creating ShadowSpec memfd")?;

    // Create bidirectional Unix socketpair for length-prefixed frames.
    let (parent_ipc, child_ipc) = UnixStream::pair().context("creating shadow IPC socketpair")?;

    // Create lifeline pipe: child watches read end (`--lifeline`), parent holds write end so the
    // child exits immediately if the live engine crashes or is SIGKILLed.
    let mut lifeline_fds = [-1_i32; 2];
    // SAFETY: `lifeline_fds` is a valid 2-element array for `pipe2`.
    if unsafe { libc::pipe2(lifeline_fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error()).context("creating shadow lifeline pipe");
    }
    // SAFETY: both descriptors were just returned by `pipe2`.
    let (lifeline_read, lifeline_write) = unsafe {
        (
            OwnedFd::from_raw_fd(lifeline_fds[0]),
            OwnedFd::from_raw_fd(lifeline_fds[1]),
        )
    };

    let spec_raw = spec_fd.as_raw_fd();
    let child_ipc_raw = child_ipc.as_raw_fd();
    let lifeline_raw = lifeline_read.as_raw_fd();

    let mut command = Command::new(exe);
    command
        .arg("engine")
        .arg("--shadow-worker")
        .arg(spec_raw.to_string())
        .arg("--shadow-ipc")
        .arg(child_ipc_raw.to_string())
        .arg("--lifeline")
        .arg(lifeline_raw.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    // SAFETY: `pre_exec` invokes only async-signal-safe syscalls (`setpgid`, `fcntl`).
    unsafe {
        command.pre_exec(move || {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // Clear FD_CLOEXEC ONLY on the three inherited descriptors.
            for fd in [spec_raw, child_ipc_raw, lifeline_raw] {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

    let mut child = command
        .spawn()
        .context("spawning resident shadow process")?;
    let pid = i32::try_from(child.id()).unwrap_or(0);
    // Parent closes child-side FDs immediately so EOF propagates cleanly on child exit.
    drop(spec_fd);
    drop(child_ipc);
    drop(lifeline_read);

    let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LIMIT)));
    if let Some(mut stderr) = child.stderr.take() {
        let tail = Arc::clone(&stderr_tail);
        let _ = std::thread::Builder::new()
            .name("shadow-stderr".to_owned())
            .spawn(move || {
                let mut buf = [0_u8; 4096];
                while let Ok(n) = stderr.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut guard = service::lock(&tail);
                    for &byte in &buf[..n] {
                        if guard.len() >= STDERR_TAIL_LIMIT {
                            guard.pop_front();
                        }
                        guard.push_back(byte);
                    }
                }
            });
    }

    tracing::info!(pid, "spawned warm resident shadow sandbox process");
    Ok(ChildState {
        child,
        pid,
        ipc: parent_ipc,
        _lifeline: lifeline_write,
        ready: false,
        stderr_tail,
    })
}

/// Creates a memfd containing `bytes`, rewound to offset 0.
fn create_memfd(bytes: &[u8]) -> Result<OwnedFd> {
    let name = std::ffi::CString::new("uniserve-shadow-spec")?;
    // SAFETY: `memfd_create` returns a new file descriptor or `-1` on error.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error()).context("memfd_create");
    }
    // SAFETY: `raw` is a valid freshly-created file descriptor owned exclusively here.
    let mut file = unsafe { std::fs::File::from_raw_fd(raw) };
    file.write_all(bytes).context("writing ShadowSpec memfd")?;
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(0))
        .context("rewinding ShadowSpec memfd")?;
    Ok(OwnedFd::from(file))
}

fn write_frame<T: Serialize>(stream: &mut UnixStream, value: &T) -> Result<()> {
    let payload = rmp_serde::to_vec_named(value).context("encoding shadow IPC frame")?;
    let len = u32::try_from(payload.len()).context("shadow IPC frame exceeds u32")?;
    stream.write_all(&len.to_le_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

fn read_frame<T: for<'de> Deserialize<'de>>(stream: &mut UnixStream) -> Result<T> {
    let mut header = [0_u8; 4];
    stream.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        bail!("invalid shadow IPC frame length {len}");
    }
    let mut payload = vec![0_u8; len];
    stream.read_exact(&mut payload)?;
    rmp_serde::from_slice(&payload).context("decoding shadow IPC frame")
}

fn read_frame_timeout<T: for<'de> Deserialize<'de>>(
    stream: &mut UnixStream,
    timeout: Duration,
) -> Result<T> {
    stream.set_read_timeout(Some(timeout))?;
    let res = read_frame(stream);
    let _ = stream.set_read_timeout(None);
    res
}

// ============================================================================
// Child Process Entrypoint: Warm Resident Shadow Worker
// ============================================================================

/// Unlimited local budget used ONLY when lazily allocating a temporary `ops::Comparison` buffer
/// during on-demand per-operator numerical failure diagnostics inside the shadow process.
struct ShadowBudget;

impl Budget for ShadowBudget {
    fn reserve(&self, _device: DeviceId, _pool: PoolKind, _bytes: u64) -> platform::Result<()> {
        Ok(())
    }
}

/// Per-rank host probe outputs cached from a 2-step (`prefill(64)` + `decode(1)`) eager forward.
#[derive(Clone)]
struct RankProbeOutputs {
    prefill_chosen: u32,
    prefill_logits: Vec<f32>,
    decode_chosen: u32,
    decode_logits: Vec<f32>,
}

/// One rank's persistent resident shadow state.
struct ShadowRank {
    model_runner: ModelRunner,
    device: DeviceId,
    stream: Stream,
    store: Arc<WeightStore>,
    cache: Arc<Mutex<KvCacheMemory>>,
    tables: BlockTables,
    group: Option<Arc<ops::Group>>,
    /// Backing storage for `runner`'s eager scratch `DeviceRange` (kept alive as long as `runner`
    /// addresses it).
    scratch: Arc<Storage>,
    scratch_bytes: usize,
    model: Arc<PackageModel>,
    runner: StepRunner,
    kernels: Arc<ops::Generation>,
    /// Launch table entries `(operator, entry)` of the 2 probe buckets for fast `Plan::Sources`
    /// diffing.
    entries: Keys,
    /// Distinct `(dtype, rank)` layouts written by this rank's 2 probe buckets (for lazy
    /// `difference` kernel compilation on numerical failure).
    written_layouts: std::collections::HashSet<(DType, usize)>,
    /// Whether `difference` kernels for `written_layouts` have been compiled and added to
    /// `kernels`.
    difference_loaded: bool,
    baseline: RankProbeOutputs,
}

/// Candidate state staged inside a rank between `Verify` and `Commit`/`Discard`.
struct StagedRank {
    kernels: Arc<ops::Generation>,
    entries: Keys,
    /// Optional replacement model/runner/scratch when WASM module bytes changed (`Plan::Model`).
    replacement: Option<(Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>)>,
    outputs: RankProbeOutputs,
}

/// Entrypoint of `uniserve engine --shadow-worker <spec_fd> --shadow-ipc <ipc_fd>`.
pub(crate) fn run_shadow_worker(spec_fd: RawFd, ipc_fd: RawFd) -> Result<()> {
    // SAFETY: `spec_fd` and `ipc_fd` were explicitly inherited from `spawn_child`.
    let mut spec_file = unsafe { std::fs::File::from_raw_fd(spec_fd) };
    let mut ipc = unsafe { UnixStream::from_raw_fd(ipc_fd) };

    let mut raw = Vec::new();
    spec_file
        .read_to_end(&mut raw)
        .context("reading ShadowSpec from memfd")?;
    drop(spec_file);
    let spec: ShadowSpec = rmp_serde::from_slice(&raw).context("decoding ShadowSpec")?;

    let started = Instant::now();
    let init = ShadowSession::initialize(&spec);
    let mut session = match init {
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

    write_frame(
        &mut ipc,
        &ShadowFrame::Ready {
            init_ms: started.elapsed().as_millis() as u64,
            ranks: session.ranks.len(),
            prefill_tokens: session.prefill_bucket.tokens,
        },
    )?;

    loop {
        let request: ShadowRequest = match read_frame(&mut ipc) {
            Ok(req) => req,
            Err(_) => {
                // Parent closed IPC or exited.
                return Ok(());
            }
        };
        match request {
            ShadowRequest::Verify {
                generation,
                stated,
                serving,
                compare_tolerance,
            } => match session.verify(generation, &stated, &serving, compare_tolerance, &mut ipc) {
                Ok(outcome) => {
                    write_frame(&mut ipc, &ShadowFrame::Verified(outcome))?;
                }
                Err(FailedVerify { reason, poisoned }) => {
                    let _ = write_frame(&mut ipc, &ShadowFrame::Failed { reason, poisoned });
                    if poisoned {
                        // Terminate immediately so the OS reclaims the poisoned CUDA context
                        // without blocking on CUDA/NCCL atexit handlers.
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        // SAFETY: terminating a poisoned worker process immediately.
                        unsafe { libc::_exit(1) };
                    }
                }
            },
            ShadowRequest::Commit {
                generation,
                options,
            } => {
                session.commit(generation, options);
                write_frame(&mut ipc, &ShadowFrame::Ack)?;
            }
            ShadowRequest::Discard { generation } => {
                session.discard(generation);
                write_frame(&mut ipc, &ShadowFrame::Ack)?;
            }
            ShadowRequest::Shutdown => {
                let _ = std::io::Write::flush(&mut std::io::stderr());
                // SAFETY: clean immediate exit; OS reclaims read-only mappings & CUDA context.
                unsafe { libc::_exit(0) };
            }
        }
    }
}

struct FailedVerify {
    reason: String,
    poisoned: bool,
}

impl FailedVerify {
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

struct ShadowSession {
    compiler: Arc<crate::modules::kernels::Compiler>,
    ranks: Vec<ShadowRank>,
    prefill_bucket: Bucket,
    decode_bucket: Bucket,
    prefill_cols: Columns,
    decode_cols: Columns,
    staged: Option<(u64, Arc<ops::compute::Sources>, Vec<StagedRank>)>,
}

impl ShadowSession {
    fn initialize(spec: &ShadowSpec) -> Result<Self> {
        // Apply `spec.serving_options` on top of the original `EngineArgs` so a respawned shadow
        // after one or more committed hot updates initializes directly onto the currently serving
        // generation rather than epoch 1's initial launch options.
        let mut effective = spec.launch.clone();
        effective.engine_config.builtins = spec.serving_options.builtins.clone();
        effective.engine_config.package = spec.serving_options.package.clone();
        effective.engine_config.cuda_graph = spec.serving_options.cuda_graph.clone();
        effective.engine_config.max_logprobs = spec.serving_options.max_logprobs;
        effective.engine_config.speculative.num_draft_tokens =
            spec.serving_options.num_draft_tokens;
        let launch = &effective;

        let compiler = crate::modules::kernels::start(launch, false)?
            .context("resident shadow requires a CUDA compiler")?;

        // Build per-rank model runners for the first serving worker group (or the full local
        // expert union when expert union is active).
        let base_runner = ModelRunner::of(launch, None)?;
        let all_ranks = base_runner.ranks()?;
        let target_group = launch
            .engine_config
            .parallel
            .worker_groups
            .iter()
            .find(|g| g.role == WorkerGroupRole::Model && !g.ranks.is_empty())
            .map(|g| g.id.0.clone())
            .context("deployment has no serving Model worker group")?;
        let selected_ranks: Vec<ModelRunner> = if launch.engine_config.expert_union() {
            all_ranks
        } else {
            all_ranks
                .into_iter()
                .filter(|mr| mr.group() == target_group)
                .collect()
        };
        if selected_ranks.is_empty() {
            bail!("no local ranks selected for resident shadow sandbox");
        }

        // Derive the exact prefill and decode function names from the deployment's planned buckets.
        let prefill_fn = base_runner
            .buckets()
            .iter()
            .find(|b| b.is_prefill())
            .map_or(Cow::Borrowed("prefill"), |b| b.function.clone());
        let decode_fn = base_runner
            .buckets()
            .iter()
            .find(|b| b.is_decode())
            .map_or(Cow::Borrowed("decode"), |b| b.function.clone());
        let prefill_tokens = launch
            .engine_config
            .model
            .max_model_len
            .min(PROBE_PREFILL_TOKENS)
            .max(1);
        let prefill_bucket = Bucket::step(prefill_fn, StepMode::PREFILL_GREEDY, 1, prefill_tokens);
        let decode_bucket = Bucket::step(decode_fn, StepMode::DECODE_GREEDY, 1, 1);
        let shadow_buckets = Buckets::new([prefill_bucket.clone(), decode_bucket.clone()]);

        let model_runners: Vec<ModelRunner> = selected_ranks
            .into_iter()
            .map(|mr| mr.with_slots(2).with_buckets(shadow_buckets.clone()))
            .collect();

        // Form local HostGroup and per-rank collective meetings / step barriers.
        let host_members = HostGroup::local(model_runners.len())
            .context("creating local HostGroup for shadow ranks")?;
        let rank_meetings = meetings(&model_runners)?;
        let barriers = step_barriers(&model_runners)?;

        // Fast rank-0 meta profile over just the 2 tiny probe buckets (shared across symmetric TP
        // ranks, taking ~50-150 ms).
        let rank0 = &model_runners[0];
        let experts0 = rank0.experts();
        let meta0 = rank0
            .load_text(&nn::MetaWeights::new(), &experts0)
            .context("meta-loading model in resident shadow")?;
        let vocabulary = meta0.vocabulary();
        let page_size = rank0.page_tokens();
        let max_kv_len = launch.engine_config.model.max_model_len;
        let drafts = launch.engine_config.speculative.num_draft_tokens;
        let layout = Arc::new(rank0.cache_layout(meta0.as_ref())?);

        let (prefill_cols, decode_cols) = build_probe_columns(
            prefill_tokens,
            vocabulary,
            page_size,
            max_kv_len,
            prefill_bucket.function.clone(),
            decode_bucket.function.clone(),
        );

        let (
            shared_profiles,
            shared_keys,
            shared_peak_graph,
            shared_peak_inputs,
            shared_written_layouts,
        ) = {
            let (meta_cfg, meta_cache) = meta_owners(rank0, meta0.as_ref(), &layout)?;
            let inputs_bytes = StepRunner::input_bytes(&meta_cfg, meta0.as_ref())?;
            let unserved = Arc::new(crate::modules::kernels::generation(0));
            let profiled = rank0.runner(
                Arc::clone(&meta0),
                meta_cfg,
                Graphs::meta(Arc::clone(&unserved), inputs_bytes),
                None,
                &meta_cache,
                None,
                None,
                &unserved,
            )?;
            let g = Forward::graphs(&profiled);
            g.profile_shadow(&prefill_bucket, || {
                profiled.shadow_forward(&prefill_bucket).map(|_| ())
            })?;
            g.profile_shadow(&decode_bucket, || {
                profiled.shadow_forward(&decode_bucket).map(|_| ())
            })?;
            let mut k = keys(&profiled)?;
            k.extend(meta0.open_keys().iter().cloned());
            (
                g.profiles(),
                k,
                g.peak(),
                g.input_peak(),
                g.written_layouts(),
            )
        };

        // Initialize every shadow rank concurrently so NCCL communicator bootstrap completes across
        // all local TP ranks simultaneously.
        let pages_needed = (prefill_tokens + 1).div_ceil(page_size).max(2);
        let attn_units = (layout.attention_groups() as u32) * pages_needed;
        let state_blocks_count = crate::batch::cache::state_blocks(drafts);
        let state_units_total = layout.state_units() * state_blocks_count;
        let units = (1 + attn_units + state_units_total).max(fewest_units(&layout));

        let ranks: Vec<ShadowRank> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(model_runners.len());
            for (((mr, host), mut meet_list), barrier) in model_runners
                .into_iter()
                .zip(host_members)
                .zip(rank_meetings)
                .zip(barriers)
            {
                let compiler = Arc::clone(&compiler);
                let storage_launch = &spec.storage;
                let layout = Arc::clone(&layout);
                let shared_profiles = &shared_profiles;
                let shared_keys = &shared_keys;
                let shared_written_layouts = &shared_written_layouts;
                let prefill_bucket = &prefill_bucket;
                let decode_bucket = &decode_bucket;
                let prefill_cols = &prefill_cols;
                let decode_cols = &decode_cols;

                let handle = scope.spawn(move || -> Result<ShadowRank> {
                    let device = mr.device().context("shadow rank has no CUDA device")?;
                    let stream = Stream::new(device)?;
                    let collective = mr.parallel_groups()?;
                    let group = match collective {
                        Some(collective) => {
                            let meet = meet_list.drain(..).next().flatten();
                            group_over(&host, device, &collective, true, meet, barrier)?
                        }
                        None => None,
                    };

                    // Resolve & load only the 2 probe buckets' kernels (disk cache hit!).
                    let module_keys = crate::modules::kernels::module_keys(shared_keys)?;
                    let staged = compiler.prepare_load(device, &module_keys)?;
                    let resolved = compiler.finish_load(staged)?;
                    let kernels = Arc::new(
                        crate::modules::kernels::generation(FIRST_GENERATION)
                            .with_modules(resolved),
                    );

                    // Zero-copy read-only weight mapping from Storage Server (0 B extra weight HBM).
                    let client = StorageClient::connect_rank(
                        storage_launch,
                        mr.group(),
                        mr.rank(),
                        SHADOW_ENGINE_ID,
                    )?;
                    let store = Arc::new(WeightStore::new_readonly(client, device)?);
                    let experts = mr.experts();
                    let meta = mr.load_text(&nn::MetaWeights::new(), &experts)?;
                    let model =
                        load_model_with_context(&mr, &meta, &store, &experts, device, &kernels)?;

                    // Tiny private local KV cache (`LocalStorage`, `slots = 2`, ~few pages).
                    let cache_config = mr.cache_config(Arc::clone(&layout), units, None);
                    let mut cache =
                        KvCacheMemory::open(cache_config, (device, &[]), &LocalStorage, &stream)?;
                    cache.set_regions(CacheRegions {
                        units: 0,
                        host: vec![None; layout.group_count()],
                    })?;
                    let mut tables =
                        setup_probe_block_tables(&layout, pages_needed, state_blocks_count)?;
                    cache.apply(&tables.take_changes(), Some(&stream))?;
                    stream.synchronize()?;
                    let cache = Arc::new(Mutex::new(cache));

                    // Single local eager scratch `Storage::linear` (NO GraphPool, NO CUDA graphs!).
                    let config = mr.causal_config(model.as_ref(), &layout, units)?;
                    let inputs_bytes = StepRunner::input_bytes(&config, model.as_ref())?;
                    let scratch_bytes = ((shared_peak_graph as usize) + SCRATCH_HEADROOM_BYTES)
                        .next_multiple_of(2 * 1024 * 1024);
                    let scratch = Storage::linear(device, scratch_bytes)?;
                    let range = DeviceRange::new(
                        DevicePtr::from_address(scratch.address()),
                        scratch.bytes(),
                    );
                    let graphs = Graphs::new(
                        stream.clone(),
                        Arc::clone(&kernels),
                        range,
                        inputs_bytes,
                        shared_peak_inputs.max(1024 * 1024),
                        2,
                    )?;
                    graphs.adopt_profiles(shared_profiles);
                    let mut runner = mr.runner(
                        Arc::clone(&model),
                        config,
                        graphs,
                        Some(stream.clone()),
                        &cache,
                        group.clone(),
                        None,
                        &kernels,
                    )?;
                    let _ = encoder_class(&layout)?;

                    // Compute and cache the serving baseline outputs (prefill + decode).
                    let baseline = run_two_step_probe(
                        &mut runner,
                        &cache,
                        &tables,
                        &stream,
                        Arc::clone(&kernels),
                        prefill_bucket,
                        decode_bucket,
                        prefill_cols,
                        decode_cols,
                    )?;

                    Ok(ShadowRank {
                        model_runner: mr,
                        device,
                        stream,
                        store,
                        cache,
                        tables,
                        group,
                        scratch,
                        scratch_bytes,
                        model,
                        runner,
                        kernels,
                        entries: shared_keys.clone(),
                        written_layouts: shared_written_layouts.clone(),
                        difference_loaded: false,
                        baseline,
                    })
                });
                handles.push(handle);
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow!("shadow rank initialization thread panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;

        Ok(Self {
            compiler,
            ranks,
            prefill_bucket,
            decode_bucket,
            prefill_cols,
            decode_cols,
            staged: None,
        })
    }

    fn verify(
        &mut self,
        generation: u64,
        stated: &GraphOptions,
        serving: &GraphOptions,
        compare_tolerance: f64,
        ipc: &mut UnixStream,
    ) -> std::result::Result<VerifyOutcome, FailedVerify> {
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_ref(), None).map_err(
                |e| FailedVerify::clean(format!("reading candidate kernel sources: {e:#}")),
            )?,
        );
        let same_modules = modules_byte_equal(stated, serving)
            .map_err(|e| FailedVerify::clean(format!("comparing candidate wasm modules: {e:#}")))?;

        // Prepare candidate generation (and optional replacement model/runner) on every rank.
        let mut prepared: Vec<PreparedCandidate> = Vec::with_capacity(self.ranks.len());

        if same_modules {
            // Fast path (`Plan::Sources`): diff only the 2 probe buckets' module keys.
            let serving_keys = crate::modules::kernels::module_keys(&self.ranks[0].entries)
                .map_err(|e| FailedVerify::clean(format!("parsing serving module keys: {e:#}")))?;
            let probe_gen = self.ranks[0]
                .kernels
                .next(generation)
                .with_sources(Arc::clone(&sources));
            let replaced = probe_gen.replaced(&serving_keys).map_err(|e| {
                FailedVerify::clean(format!("resolving replaced kernel keys: {e:#}"))
            })?;

            if replaced.is_empty() {
                // Candidate sources did not alter any kernel invoked by prefill(64) or decode(1).
                let baseline = &self.ranks[0].baseline;
                let (b_chosen, b_cands) = extract_agreement(baseline);
                let staged: Vec<StagedRank> = self
                    .ranks
                    .iter()
                    .map(|r| StagedRank {
                        kernels: Arc::new(
                            r.kernels
                                .next(generation)
                                .with_sources(Arc::clone(&sources)),
                        ),
                        entries: r.entries.clone(),
                        replacement: None,
                        outputs: r.baseline.clone(),
                    })
                    .collect();
                self.staged = Some((generation, sources, staged));
                return Ok(VerifyOutcome {
                    max_relative_diff: 0.0,
                    chosen: b_chosen.clone(),
                    candidates: b_cands.clone(),
                    baseline_chosen: b_chosen,
                    baseline_candidates: b_cands,
                    forward_ms: 0,
                    diagnostic: None,
                });
            }

            let new_keys: BTreeSet<compile::Key> = replaced.values().cloned().collect();
            let changed_paths = replaced_operator_paths(&self.ranks[0].entries, &replaced);

            for rank in &self.ranks {
                let staged_mods =
                    self.compiler
                        .prepare_load(rank.device, &new_keys)
                        .map_err(|e| {
                            FailedVerify::clean(format!("compiling candidate kernels: {e:#}"))
                        })?;
                let loaded = self.compiler.finish_load(staged_mods).map_err(|e| {
                    FailedVerify::poisoned(format!("loading candidate cubin: {e:#}"))
                })?;
                let candidate_kernels = Arc::new(
                    rank.kernels
                        .next(generation)
                        .with_sources(Arc::clone(&sources))
                        .with_modules(loaded),
                );
                prepared.push(PreparedCandidate {
                    kernels: candidate_kernels,
                    entries: rank.entries.clone(),
                    changed_paths: changed_paths.clone(),
                    replacement: None,
                });
            }
        } else {
            // Model/WASM change path (`Plan::Model`): meta-profile the 2 probe buckets, compile
            // ONLY missing keys, and open candidate `PackageModel` over already-mapped read-only
            // weights (`WeightStore::new_readonly`).
            let rank0_target = target_for_options(&self.ranks[0].model_runner, stated);
            let aimed0 = self.ranks[0]
                .model_runner
                .aimed(&rank0_target)
                .map_err(|e| FailedVerify::clean(format!("aiming shadow rank 0: {e:#}")))?;
            let meta0 = aimed0
                .load_text(&nn::MetaWeights::new(), &aimed0.experts())
                .map_err(|e| FailedVerify::clean(format!("meta-loading candidate model: {e:#}")))?;
            let layout = Arc::clone(service::lock(&self.ranks[0].cache).layout());
            let (meta_cfg, meta_cache) =
                meta_owners(&aimed0, meta0.as_ref(), &layout).map_err(|e| {
                    FailedVerify::clean(format!("building candidate meta owners: {e:#}"))
                })?;
            let inputs_bytes = StepRunner::input_bytes(&meta_cfg, meta0.as_ref())
                .map_err(|e| FailedVerify::clean(format!("measuring candidate inputs: {e:#}")))?;
            let unserved = Arc::new(
                crate::modules::kernels::generation(generation).with_sources(Arc::clone(&sources)),
            );
            let profiled = aimed0
                .runner(
                    Arc::clone(&meta0),
                    meta_cfg,
                    Graphs::meta(Arc::clone(&unserved), inputs_bytes),
                    None,
                    &meta_cache,
                    None,
                    None,
                    &unserved,
                )
                .map_err(|e| {
                    FailedVerify::clean(format!("building candidate meta runner: {e:#}"))
                })?;
            let g = Forward::graphs(&profiled);
            g.profile_shadow(&self.prefill_bucket, || {
                profiled.shadow_forward(&self.prefill_bucket).map(|_| ())
            })
            .map_err(|e| FailedVerify::clean(format!("profiling candidate prefill: {e:#}")))?;
            g.profile_shadow(&self.decode_bucket, || {
                profiled.shadow_forward(&self.decode_bucket).map(|_| ())
            })
            .map_err(|e| FailedVerify::clean(format!("profiling candidate decode: {e:#}")))?;
            let mut candidate_entries = keys(&profiled).map_err(|e| {
                FailedVerify::clean(format!("collecting candidate kernel keys: {e:#}"))
            })?;
            candidate_entries.extend(meta0.open_keys().iter().cloned());
            let peak_graph = g.peak();
            let peak_inputs = g.input_peak();
            let all_keys =
                crate::modules::kernels::module_keys(&candidate_entries).map_err(|e| {
                    FailedVerify::clean(format!("parsing candidate module keys: {e:#}"))
                })?;
            let changed_paths: Vec<String> = candidate_entries
                .iter()
                .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();

            for rank in &self.ranks {
                let missing: BTreeSet<compile::Key> = all_keys
                    .iter()
                    .filter(|k| rank.kernels.module(k).is_none())
                    .cloned()
                    .collect();
                let loaded = if missing.is_empty() {
                    Vec::new()
                } else {
                    let staged_mods =
                        self.compiler
                            .prepare_load(rank.device, &missing)
                            .map_err(|e| {
                                FailedVerify::clean(format!("compiling candidate kernels: {e:#}"))
                            })?;
                    self.compiler.finish_load(staged_mods).map_err(|e| {
                        FailedVerify::poisoned(format!("loading candidate cubin: {e:#}"))
                    })?
                };
                let candidate_kernels = Arc::new(
                    rank.kernels
                        .next(generation)
                        .with_sources(Arc::clone(&sources))
                        .with_modules(loaded),
                );

                let target = target_for_options(&rank.model_runner, stated);
                let aimed = rank
                    .model_runner
                    .aimed(&target)
                    .map_err(|e| FailedVerify::clean(format!("aiming shadow rank: {e:#}")))?;
                let experts = aimed.experts();
                let meta = aimed
                    .load_text(&nn::MetaWeights::new(), &experts)
                    .map_err(|e| {
                        FailedVerify::clean(format!("meta-loading candidate rank: {e:#}"))
                    })?;
                let model = load_model_with_context(
                    &aimed,
                    &meta,
                    &rank.store,
                    &experts,
                    rank.device,
                    &candidate_kernels,
                )
                .map_err(|e| FailedVerify::poisoned(format!("opening candidate model: {e:#}")))?;

                let units = service::lock(&rank.cache).units();
                let cfg = aimed
                    .causal_config(model.as_ref(), &layout, units)
                    .map_err(|e| FailedVerify::clean(format!("candidate StepConfig: {e:#}")))?;
                let in_bytes = StepRunner::input_bytes(&cfg, model.as_ref())
                    .map_err(|e| FailedVerify::clean(format!("candidate input bytes: {e:#}")))?;
                let needed_scratch = (peak_graph as usize).max(1);
                let (scratch_ref, new_scratch) = if needed_scratch <= rank.scratch_bytes {
                    (Arc::clone(&rank.scratch), None)
                } else {
                    let bytes =
                        (needed_scratch + SCRATCH_HEADROOM_BYTES).next_multiple_of(2 * 1024 * 1024);
                    let alloc = Storage::linear(rank.device, bytes).map_err(|e| {
                        FailedVerify::poisoned(format!("growing shadow scratch buffer: {e:#}"))
                    })?;
                    (Arc::clone(&alloc), Some((alloc, bytes)))
                };
                let range = DeviceRange::new(
                    DevicePtr::from_address(scratch_ref.address()),
                    scratch_ref.bytes(),
                );
                let graphs = Graphs::new(
                    rank.stream.clone(),
                    Arc::clone(&candidate_kernels),
                    range,
                    in_bytes,
                    peak_inputs.max(1024 * 1024),
                    2,
                )
                .map_err(|e| FailedVerify::poisoned(format!("building candidate graphs: {e:#}")))?;
                let runner = aimed
                    .runner(
                        Arc::clone(&model),
                        cfg,
                        graphs,
                        Some(rank.stream.clone()),
                        &rank.cache,
                        rank.group.clone(),
                        None,
                        &candidate_kernels,
                    )
                    .map_err(|e| {
                        FailedVerify::poisoned(format!("building candidate runner: {e:#}"))
                    })?;

                prepared.push(PreparedCandidate {
                    kernels: candidate_kernels,
                    entries: candidate_entries.clone(),
                    changed_paths: changed_paths.clone(),
                    replacement: Some((model, runner, new_scratch)),
                });
            }
        }

        // Notify parent that compile/load finished and continuous GPU forward is starting
        // (transitions watchdog from Phase 1 to Phase 2).
        write_frame(ipc, &ShadowFrame::Executing)
            .map_err(|e| FailedVerify::poisoned(format!("sending Executing frame: {e:#}")))?;

        let forward_started = Instant::now();
        let prefill_bucket = &self.prefill_bucket;
        let decode_bucket = &self.decode_bucket;
        let prefill_cols = &self.prefill_cols;
        let decode_cols = &self.decode_cols;

        // Run the 2-step continuous eager forward concurrently across all shadow ranks.
        let outputs_per_rank: Vec<RankProbeOutputs> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.ranks.len());
            for (rank, cand) in self.ranks.iter_mut().zip(prepared.iter_mut()) {
                let kernels = Arc::clone(&cand.kernels);
                let handle = scope.spawn(move || -> Result<RankProbeOutputs> {
                    let runner = match cand.replacement.as_mut() {
                        Some((_, replacement_runner, _)) => replacement_runner,
                        None => &mut rank.runner,
                    };
                    run_two_step_probe(
                        runner,
                        &rank.cache,
                        &rank.tables,
                        &rank.stream,
                        kernels,
                        prefill_bucket,
                        decode_bucket,
                        prefill_cols,
                        decode_cols,
                    )
                });
                handles.push(handle);
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow!("shadow forward thread panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })
        .map_err(|e| FailedVerify::poisoned(format!("{e:#}")))?;
        let forward_ms = forward_started.elapsed().as_millis() as u64;

        // Compute end-to-end max relative logits difference across ALL ranks and BOTH steps.
        let mut max_relative_diff = 0.0_f64;
        for (rank, outputs) in self.ranks.iter().zip(&outputs_per_rank) {
            let d_prefill = relative_diff(&rank.baseline.prefill_logits, &outputs.prefill_logits);
            let d_decode = relative_diff(&rank.baseline.decode_logits, &outputs.decode_logits);
            max_relative_diff = combine_diff(max_relative_diff, d_prefill);
            max_relative_diff = combine_diff(max_relative_diff, d_decode);
        }

        // On-demand per-operator diagnostic pinpoint ONLY when end-to-end diff fails tolerance or
        // produces non-finite values.
        let diagnostic = if !max_relative_diff.is_finite() || max_relative_diff > compare_tolerance
        {
            match self.run_diagnostic(&prepared) {
                Ok(detail) => detail,
                Err(err) => Some(format!("diagnostic pinpoint failed: {err:#}")),
            }
        } else {
            None
        };

        let (chosen, candidates) = extract_agreement(&outputs_per_rank[0]);
        let (baseline_chosen, baseline_candidates) = extract_agreement(&self.ranks[0].baseline);

        let staged: Vec<StagedRank> = prepared
            .into_iter()
            .zip(outputs_per_rank)
            .map(|(cand, outputs)| StagedRank {
                kernels: cand.kernels,
                entries: cand.entries,
                replacement: cand.replacement,
                outputs,
            })
            .collect();
        self.staged = Some((generation, sources, staged));

        Ok(VerifyOutcome {
            max_relative_diff,
            chosen,
            candidates,
            baseline_chosen,
            baseline_candidates,
            forward_ms,
            diagnostic,
        })
    }

    /// Lazily allocates a temporary `ops::Comparison` buffer on each rank to pinpoint which
    /// changed operator diverged when end-to-end logits exceeded tolerance.
    fn run_diagnostic(&mut self, prepared: &[PreparedCandidate]) -> Result<Option<String>> {
        if prepared
            .first()
            .is_none_or(|p| p.changed_paths.is_empty() || p.replacement.is_some())
        {
            return Ok(None);
        }

        // Lazily compile and attach `difference` kernels to each rank's serving generation once.
        for rank in &mut self.ranks {
            if !rank.difference_loaded && !rank.written_layouts.is_empty() {
                let diff_entries: Keys = ops::comparison::profile_difference(
                    Arc::clone(&rank.kernels),
                    rank.model.packages(),
                    &rank.written_layouts,
                )
                .into_iter()
                .collect();
                let diff_keys = crate::modules::kernels::module_keys(&diff_entries)?;
                let missing: BTreeSet<compile::Key> = diff_keys
                    .into_iter()
                    .filter(|k| rank.kernels.module(k).is_none())
                    .collect();
                if !missing.is_empty() {
                    let staged = self.compiler.prepare_load(rank.device, &missing)?;
                    let loaded = self.compiler.finish_load(staged)?;
                    rank.kernels = Arc::new(
                        rank.kernels
                            .next(rank.kernels.number())
                            .with_modules(loaded),
                    );
                }
                rank.difference_loaded = true;
            }
        }

        let prefill_bucket = &self.prefill_bucket;
        let decode_bucket = &self.decode_bucket;
        let prefill_cols = &self.prefill_cols;
        let decode_cols = &self.decode_cols;

        let results: Vec<Result<(usize, f32)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.ranks.len());
            for (rank, cand) in self.ranks.iter_mut().zip(prepared.iter()) {
                let kernels = Arc::clone(&cand.kernels);
                let changed = cand.changed_paths.clone();
                let handle = scope.spawn(move || -> Result<(usize, f32)> {
                    let shadow_bytes = (Forward::graphs(&rank.runner).shadow_peak(0) as usize)
                        .max(16 * 1024 * 1024);
                    let dev = Device::new(rank.device)?;
                    let mut alloc = Allocator::new(&dev, &[], Arc::new(ShadowBudget))?;
                    alloc.reserve(PoolKind::Scratch, shadow_bytes)?;
                    let buf = alloc.allocate(PoolKind::Scratch, shadow_bytes)?;
                    let comparison = Arc::new(Mutex::new(ops::Comparison::new(buf)));

                    service::lock(&rank.cache).reset_all_units(&rank.stream)?;
                    rank.runner.start_probe_slot(prefill_cols, false)?;

                    let graphs = Forward::graphs(&rank.runner);
                    let (c0, d0) = graphs.run_shadow_diagnostic(
                        &rank.runner,
                        prefill_bucket,
                        Arc::clone(&rank.kernels),
                        Arc::clone(&kernels),
                        rank.model.packages(),
                        &changed,
                        Arc::clone(&comparison),
                        |block| {
                            rank.runner.probe_inputs(
                                prefill_bucket,
                                prefill_cols,
                                &rank.tables,
                                block,
                            )
                        },
                    )?;
                    let (c1, d1) = graphs.run_shadow_diagnostic(
                        &rank.runner,
                        decode_bucket,
                        Arc::clone(&rank.kernels),
                        kernels,
                        rank.model.packages(),
                        &changed,
                        comparison,
                        |block| {
                            rank.runner.probe_inputs(
                                decode_bucket,
                                decode_cols,
                                &rank.tables,
                                block,
                            )
                        },
                    )?;
                    let max_d = if d0.is_nan() || d1.is_nan() {
                        f32::NAN
                    } else {
                        d0.max(d1)
                    };
                    Ok((c0 + c1, max_d))
                });
                handles.push(handle);
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow!("shadow diagnostic thread panicked")))
                })
                .collect()
        });

        let mut worst_calls = 0usize;
        let mut worst_diff = 0.0_f32;
        for res in results {
            match res {
                Ok((calls, diff)) => {
                    worst_calls += calls;
                    worst_diff = if diff.is_nan() || worst_diff.is_nan() {
                        f32::NAN
                    } else {
                        worst_diff.max(diff)
                    };
                }
                Err(error) => {
                    return Ok(Some(format!(
                        "per-operator diagnostic on {:?} refused: {error:#}",
                        prepared[0].changed_paths
                    )));
                }
            }
        }
        Ok(Some(format!(
            "per-operator diagnostic over {:?} ({worst_calls} calls): max_op_diff={worst_diff}",
            prepared[0].changed_paths
        )))
    }

    fn commit(&mut self, generation: u64, _options: GraphOptions) {
        let Some((staged_gen, sources, staged_ranks)) = self.staged.take() else {
            return;
        };
        if staged_gen != generation {
            return;
        }
        ops::set_sources(sources);
        for (rank, staged) in self.ranks.iter_mut().zip(staged_ranks) {
            rank.kernels = staged.kernels;
            rank.entries = staged.entries;
            rank.baseline = staged.outputs;
            rank.difference_loaded = false;
            if let Some((model, runner, new_scratch)) = staged.replacement {
                rank.model = model;
                rank.runner = runner;
                if let Some((scratch, bytes)) = new_scratch {
                    rank.scratch = scratch;
                    rank.scratch_bytes = bytes;
                }
            }
        }
    }

    fn discard(&mut self, generation: u64) {
        if self.staged.as_ref().is_some_and(|(g, ..)| *g == generation) {
            self.staged = None;
        }
    }
}

struct PreparedCandidate {
    kernels: Arc<ops::Generation>,
    entries: Keys,
    changed_paths: Vec<String>,
    replacement: Option<(Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>)>,
}

/// Loads `PackageModel` over `store`, entering a CUDA `ops::Context` and synchronizing when the
/// model runs weight-opening kernels (`open_keys`, e.g. `PackScales`).
fn load_model_with_context(
    mr: &ModelRunner,
    meta: &PackageModel,
    store: &Arc<WeightStore>,
    experts: &ExpertOrder,
    device: DeviceId,
    kernels: &Arc<ops::Generation>,
) -> Result<Arc<PackageModel>> {
    if !meta.open_keys().is_empty() {
        let load_stream = Stream::new(device).context("creating shadow weight-load stream")?;
        let load_ctx = ops::Context::new(
            device.0 as usize,
            load_stream.clone(),
            Arc::clone(kernels),
            DeviceRange::new(DevicePtr::from_address(0), 0),
        );
        let _guard = load_ctx.enter();
        let model = mr
            .load_text(store.as_ref(), experts)
            .context("loading shadow model with device open kernels")?;
        load_stream
            .synchronize()
            .context("synchronizing shadow weight-load stream")?;
        Ok(model)
    } else {
        mr.load_text(store.as_ref(), experts)
            .context("loading shadow model")
    }
}

/// Populates a standalone local [`BlockTables`] for probe slot `1` over unit pool region `0`.
fn setup_probe_block_tables(
    layout: &crate::memory::pool::CacheLayout,
    pages_needed: u32,
    state_blocks_count: u32,
) -> Result<BlockTables> {
    let mut tables = BlockTables::new(GroupId(0), &[0], &[(0, layout.unit_bytes)]);
    let owner = OwnerId(1);
    tables.map(
        1,
        RequestId(1),
        &Request::Attach {
            owner,
            group: GroupId(0),
        },
        &Completion::Attached { slot: 1 },
    )?;

    let mut next_unit = 1_u32;
    let mut req_id = 2_u64;
    for group in 0..layout.attention_groups() {
        let runs: Vec<(u8, u32, u32)> = (0..pages_needed)
            .map(|i| (0_u8, next_unit + i, 1_u32))
            .collect();
        next_unit += pages_needed;
        tables.map(
            1,
            RequestId(req_id),
            &Request::Allocate {
                owner,
                class: group as u8,
                at: 0,
                count: pages_needed,
                units: 0,
            },
            &Completion::Allocated {
                runs,
                evicted: Vec::new(),
            },
        )?;
        req_id += 1;
    }

    if let Some(state_group) = layout.state_group() {
        let su = layout.state_units();
        let runs: Vec<(u8, u32, u32)> = (0..state_blocks_count)
            .map(|i| (0_u8, next_unit + i * su, su))
            .collect();
        tables.map(
            1,
            RequestId(req_id),
            &Request::Allocate {
                owner,
                class: state_group as u8,
                at: crate::batch::cache::LIVE,
                count: state_blocks_count,
                units: 0,
            },
            &Completion::Allocated {
                runs,
                evicted: Vec::new(),
            },
        )?;
    }
    Ok(tables)
}

/// Builds deterministic host [`Columns`] for Step 0 (`PREFILL_GREEDY`, committing slot 1) and
/// Step 1 (`DECODE_GREEDY`, continuing slot 1 from Step 0's committed token and KV pages).
fn build_probe_columns(
    prefill_tokens: u32,
    vocabulary: u32,
    page_size: u32,
    max_kv_len: u32,
    prefill_fn: Cow<'static, str>,
    decode_fn: Cow<'static, str>,
) -> (Columns, Columns) {
    let vocab_mod = vocabulary.saturating_sub(1).max(1);
    let input_ids: Vec<i32> = (0..prefill_tokens)
        .map(|i| (1 + (i.wrapping_mul(131).wrapping_add(17)) % vocab_mod) as i32)
        .collect();
    let positions: Vec<i32> = (0..prefill_tokens).map(|i| i as i32).collect();

    let mut prefill_commit = vec![0_i64; COMMIT_FIELDS];
    prefill_commit[commit::column::SLOT] = 1;
    prefill_commit[commit::column::MODE] = commit::mode::EXPLICIT;
    prefill_commit[commit::column::TASK] = 0;
    prefill_commit[commit::column::CACHE_LENGTH] = i64::from(prefill_tokens);
    prefill_commit[commit::column::LOGICAL] = i64::from(prefill_tokens);
    prefill_commit[commit::column::SAMPLING] = 1;
    prefill_commit[commit::column::VISIBLE] = 0;
    prefill_commit[commit::column::PENALTIES] = 0;

    let prefill_cols = Columns {
        rows: Rows {
            calls: vec![Row {
                slot: 1,
                function: prefill_fn,
                cache_group: 0,
                rows: 0..1,
            }],
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: vec![prefill_tokens as i32],
            query_offsets: vec![0, prefill_tokens as i32],
            logits_rows: vec![0],
        },
        input_ids,
        slots: vec![1],
        parameters: vec![0.0_f32; PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default()],
        commit: prefill_commit,
        page_size,
        max_kv_len,
        ..Columns::default()
    };

    let mut decode_commit = vec![0_i64; COMMIT_FIELDS];
    decode_commit[commit::column::SLOT] = 1;
    decode_commit[commit::column::MODE] = commit::mode::DECODE;
    decode_commit[commit::column::TASK] = 0;
    decode_commit[commit::column::CACHE_LENGTH] = 0;
    decode_commit[commit::column::LOGICAL] = 0;
    decode_commit[commit::column::SAMPLING] = 0;
    decode_commit[commit::column::VISIBLE] = 0;
    decode_commit[commit::column::PENALTIES] = 0;

    let decode_cols = Columns {
        rows: Rows {
            calls: vec![Row {
                slot: 1,
                function: decode_fn,
                cache_group: 0,
                rows: 0..1,
            }],
            positions: vec![prefill_tokens as i32],
            cache_positions: vec![prefill_tokens as i32],
            seq_lens: vec![(prefill_tokens + 1) as i32],
            query_offsets: vec![0, 1],
            logits_rows: vec![0],
        },
        input_ids: vec![1],
        slots: vec![1],
        parameters: vec![0.0_f32; PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default()],
        commit: decode_commit,
        page_size,
        max_kv_len,
        ..Columns::default()
    };

    (prefill_cols, decode_cols)
}

/// Runs the deterministic 2-step continuous eager probe (`prefill -> decode`) on one rank and
/// extracts `(chosen, logits)` to host memory.
#[expect(
    clippy::too_many_arguments,
    reason = "self-contained per-rank two-step shadow probe"
)]
fn run_two_step_probe(
    runner: &mut StepRunner,
    cache: &Arc<Mutex<KvCacheMemory>>,
    tables: &BlockTables,
    stream: &Stream,
    kernels: Arc<ops::Generation>,
    prefill_bucket: &Bucket,
    decode_bucket: &Bucket,
    prefill_cols: &Columns,
    decode_cols: &Columns,
) -> Result<RankProbeOutputs> {
    service::lock(cache).reset_all_units(stream)?;
    runner.start_probe_slot(prefill_cols, false)?;

    let (prefill_chosen, prefill_logits) = {
        let graphs = Forward::graphs(runner);
        graphs.run_shadow_eager(
            runner,
            prefill_bucket,
            Arc::clone(&kernels),
            |block| runner.probe_inputs(prefill_bucket, prefill_cols, tables, block),
            |stream| {
                let (chosen, logits) = runner.shadow_forward(prefill_bucket)?;
                read_step_outputs(stream, &chosen, &logits)
            },
        )?
    };

    let (decode_chosen, decode_logits) = {
        let graphs = Forward::graphs(runner);
        graphs.run_shadow_eager(
            runner,
            decode_bucket,
            kernels,
            |block| runner.probe_inputs(decode_bucket, decode_cols, tables, block),
            |stream| {
                let (chosen, logits) = runner.shadow_forward(decode_bucket)?;
                read_step_outputs(stream, &chosen, &logits)
            },
        )?
    };

    Ok(RankProbeOutputs {
        prefill_chosen,
        prefill_logits,
        decode_chosen,
        decode_logits,
    })
}

/// Copies `chosen` (`[1]` U32/I32) and `logits` (`[1, V]` F32/BF16/F16) from GPU to host memory
/// after synchronizing `stream` and checking for sticky CUDA errors.
fn read_step_outputs(
    stream: &Stream,
    chosen: &Tensor,
    logits: &Tensor,
) -> crate::error::Result<(u32, Vec<f32>)> {
    let chosen_c = chosen.contiguous()?;
    let logits_c = logits.contiguous()?;
    let chosen_op = ops::operand(&chosen_c)?;
    let logits_op = ops::operand(&logits_c)?;
    let chosen_bytes = chosen_c
        .dtype()
        .storage_bytes(chosen_c.elem_count())
        .ok_or_else(|| crate::error::Error::Invariant("chosen tensor size overflow".into()))?;
    let logits_bytes = logits_c
        .dtype()
        .storage_bytes(logits_c.elem_count())
        .ok_or_else(|| crate::error::Error::Invariant("logits tensor size overflow".into()))?;

    let mut chosen_host = vec![0_u8; chosen_bytes.max(4)];
    let mut logits_host = vec![0_u8; logits_bytes];

    // Copy asynchronously on `stream` right behind the forward, then synchronize once.
    // SAFETY: `chosen_host` and `logits_host` stay alive until `stream.synchronize()` completes;
    // `chosen_op` and `logits_op` point into valid contiguous device buffers on `stream`'s device.
    unsafe {
        if chosen_bytes > 0 {
            platform::memcpy_async(
                chosen_host.as_mut_ptr() as u64,
                chosen_op.ptr.address(),
                chosen_bytes,
                stream,
            )?;
        }
        if logits_bytes > 0 {
            platform::memcpy_async(
                logits_host.as_mut_ptr() as u64,
                logits_op.ptr.address(),
                logits_bytes,
                stream,
            )?;
        }
    }
    stream.synchronize()?;
    if let Some(sticky) = platform::PrimaryContext::retain(stream.device())?.sticky_error()? {
        return Err(sticky.into());
    }

    let token = u32::from_ne_bytes([
        chosen_host[0],
        chosen_host[1],
        chosen_host[2],
        chosen_host[3],
    ]);
    let floats = decode_logits_f32(logits_c.dtype(), &logits_host)?;
    Ok((token, floats))
}

fn decode_logits_f32(dtype: DType, bytes: &[u8]) -> crate::error::Result<Vec<f32>> {
    match dtype {
        DType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        DType::BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32())
            .collect()),
        DType::F16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => Err(crate::error::Error::Invariant(format!(
            "unsupported logits dtype {other:?} in resident shadow"
        ))),
    }
}

/// Computes `max |cand - ref| / max |ref|` matching `ops::comparison::Comparison::relative`.
fn relative_diff(reference: &[f32], candidate: &[f32]) -> f64 {
    if reference.len() != candidate.len() {
        return f64::NAN;
    }
    if reference.is_empty() {
        return 0.0;
    }
    let mut max_diff = 0.0_f64;
    let mut max_ref = 0.0_f64;
    for (&r, &c) in reference.iter().zip(candidate) {
        if r.is_nan() || c.is_nan() || (!c.is_finite() && r.is_finite()) {
            return f64::NAN;
        }
        if r == c {
            max_ref = max_ref.max(f64::from(r.abs()));
            continue;
        }
        let d = (f64::from(c) - f64::from(r)).abs();
        if !d.is_finite() {
            return f64::NAN;
        }
        max_diff = max_diff.max(d);
        max_ref = max_ref.max(f64::from(r.abs()));
    }
    if max_ref > 0.0 {
        max_diff / max_ref
    } else {
        max_diff
    }
}

fn combine_diff(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn top_k_tokens(logits: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let token = idx as u32;
        if best.len() < k || val > best.last().map_or(f32::NEG_INFINITY, |x| x.0) {
            best.push((val, token));
            best.sort_by(|a, b| b.0.total_cmp(&a.0));
            best.truncate(k);
        }
    }
    best.into_iter().map(|(_, tok)| tok).collect()
}

fn extract_agreement(outputs: &RankProbeOutputs) -> (Vec<u32>, Vec<Vec<u32>>) {
    (
        vec![outputs.prefill_chosen, outputs.decode_chosen],
        vec![
            top_k_tokens(&outputs.prefill_logits, AGREEMENT_TOP_K),
            top_k_tokens(&outputs.decode_logits, AGREEMENT_TOP_K),
        ],
    )
}

fn modules_byte_equal(stated: &GraphOptions, serving: &GraphOptions) -> Result<bool> {
    let same = |next: &proto::config::Package, kept: &proto::config::Package| -> Result<bool> {
        if next.module() == kept.module() {
            return Ok(true);
        }
        let next = crate::modules::module(next)?;
        let kept = crate::modules::module(kept)?;
        Ok(next.bytes() == kept.bytes())
    };
    let package = match (&stated.package, &serving.package) {
        (None, None) => true,
        (Some(next), Some(kept)) => same(next, kept)?,
        _ => false,
    };
    Ok(package && same(&stated.builtins, &serving.builtins)?)
}

fn replaced_operator_paths(
    entries: &Keys,
    replaced: &BTreeMap<compile::Key, compile::Key>,
) -> Vec<String> {
    let mut paths = BTreeSet::new();
    for (_, entry) in entries {
        let matches = entry
            .split(' ')
            .skip(2)
            .any(|word| compile::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key)));
        if matches && let Some(path) = entry.split(' ').next() {
            paths.insert(path.to_owned());
        }
    }
    paths.into_iter().collect()
}

fn target_for_options(mr: &ModelRunner, options: &GraphOptions) -> Target {
    Target {
        checkpoint: std::path::PathBuf::from(&mr.engine_config().model.model),
        drafts: options.num_draft_tokens,
        package: options.package.clone(),
        builtins: options.builtins.clone(),
        experts: mr.experts(),
    }
}
