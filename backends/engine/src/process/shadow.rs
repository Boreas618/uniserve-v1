//! Warm resident shadow sandbox for isolated pre-load candidate verification.
//!
//! Spawns one lightweight child process asynchronously once the serving engine enters
//! [`Lifecycle::Serving`]. The child reuses the engine's exact rank bootstrap pipeline
//! (`ranks::load_ranks(..., Backing::Shadow)` + `ranks::open_shadow_ranks` +
//! `StepRunner::profile_shadow_model`/`remodel_shadow`), substituting only orthogonal resource
//! policies: zero-copy read-only weights (`WeightStore::new_readonly`, `0 B` extra weight HBM),
//! tiny private local KV (`LocalStorage`, up to 2 active probe slots with interleaved
//! non-contiguous physical pages), a single local eager scratch buffer (`Storage::linear`),
//! deterministic multi-shape probe buckets (`prefill(128)`, `prefill(64)`, `decode(1)`, and
//! `decode(2)` when batched decode is configured), and **no CUDA graphs**. Every parallel topology
//! the engine supports (TP, PP, EP/expert union, DP, SP, NVLS multicast, multimodal) works
//! identically with zero duplicated bootstrap logic.
//!
//! On every kernel/model hot-update `Prepare`, before the live serving engine touches any
//! candidate `.cubin`, KV cache segment, or CUDA graph:
//!
//! 1. The shadow compiles/loads only the changed/missing modules (populating the shared disk
//!    compile cache so the live engine subsequently hits cache with zero double compilation) and
//!    runs a continuous multi-step eager probe suite covering multi-page prefill, chunked prefill
//!    continuation past sliding-window boundaries, multi-step autoregressive `BS=1` decode across
//!    page boundaries, and heterogeneous-length `BS=2` batched decode.
//! 2. A two-phase watchdog enforces Phase 1 (compile/load) and Phase 2 (strict GPU forward bound)
//!    on the parent side; on hang, illegal instruction (`715`), illegal memory access (`700`), or
//!    process crash, the parent `SIGKILL`s only the shadow's process group, spawns a clean
//!    replacement shadow asynchronously in the background, and fails `Prepare` with zero impact on
//!    the live serving engine.
//! 3. Numerical accuracy and finiteness are judged end-to-end across every probe step and batch
//!    row against cached per-rank baseline logits (~150-250 ms per update). Only when divergence
//!    exceeds `compare_tolerance` or produces non-finite values does the healthy shadow lazily run
//!    an on-demand per-operator [`ops::Comparison`] diagnostic on the failing step.
//! 4. On `Commit`, the shadow promotes the staged candidate and its probe outputs to the new
//!    baseline in `0 ms`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use half::{bf16, f16};
use platform::{Allocator, Budget, Device, DeviceId, DevicePtr, DeviceRange, PoolKind, Stream};
use proto::config::{EngineArgs, GraphOptions};
use serde::{Deserialize, Serialize};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId};
use tensor::{DType, Tensor};
use uniserve::sampling::commit::{self, COMMIT_FIELDS};
use uniserve::sampling::parameters::PARAMETER_COLUMNS;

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

/// Distinct engine launch ID used by the resident shadow's read-only Storage Server connections so
/// it never collides with live engine launch IDs (`1, 2, ...`).
pub(crate) const SHADOW_ENGINE_ID: u64 = u64::MAX - 1;

/// First-chunk prefill length for the multi-shape shadow probe (2 full 64-token KV pages,
/// exercising multi-tile `tokens >= 128` GEMM kernels).
const PROBE_PREFILL_CHUNK1: u32 = 128;

/// Continuation and second-slot prefill length (1 full 64-token KV page, exercising `< 128`
/// prefill paths and chunked continuation with `cache_len > 0` past `sliding_window = 128`).
const PROBE_PREFILL_CHUNK2: u32 = 64;

/// Consecutive autoregressive `BS=1` decode steps executed on slot 1 (crosses KV page boundaries
/// and exercises 16 distinct hidden states / MoE routings to catch intra-CTA races and drift).
const PROBE_DECODE_BS1_STEPS: u32 = 16;

/// Consecutive heterogeneous-length `BS=2` batched decode steps executed across slots 1 & 2 when
/// the deployment configures batched decode (`rows >= 2`).
const PROBE_DECODE_BS2_STEPS: u32 = 4;

/// Top-k candidates extracted per probe row for the `agreement` probe (`Model::forward`).
const AGREEMENT_TOP_K: usize = 5;

/// Phase 1 timeout covering initial shadow warm-up and candidate compilation/module loading.
const COMPILE_TIMEOUT: Duration = Duration::from_secs(300);

/// Minimum Phase 2 timeout for the GPU forward execution watchdog so configured `compare_timeout`
/// values down to `10s` take effect without clamping.
const MIN_GPU_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum trailing stderr bytes retained from the shadow child for failure diagnostics.
const STDERR_TAIL_LIMIT: usize = 64 * 1024;

/// Maximum single IPC frame size (`16 MiB`).
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Extra headroom when growing the shadow's local eager scratch buffer for a `Plan::Model` update.
const SCRATCH_HEADROOM_BYTES: usize = 32 * 1024 * 1024;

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
    Ready {
        init_ms: u64,
        ranks: usize,
        prefill_tokens: u32,
    },
    /// Sent right after candidate compilation/load completes and immediately before GPU forward
    /// execution begins, transitioning the parent watchdog from Phase 1 to Phase 2.
    Executing,
    Verified(VerifyOutcome),
    Ack,
    Failed {
        reason: String,
        /// `true` if the CUDA context may be poisoned or child state is corrupt (child exits
        /// immediately and parent respawns a fresh shadow). `false` for clean pre-GPU failures
        /// such as kernel compilation errors where the resident shadow remains healthy.
        poisoned: bool,
    },
}

/// Outcome returned by [`ShadowSandbox::verify`] for a verified candidate generation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct VerifyOutcome {
    /// Maximum relative logits difference across both continuous probe steps (`prefill` +
    /// `decode`) and all logits-producing ranks. `NaN` / `Inf` if any candidate output was
    /// non-finite.
    pub(crate) max_relative_diff: f64,
    /// Candidate top-1 token ID per probe step on the first logits-producing rank.
    pub(crate) chosen: Vec<u32>,
    /// Candidate top-5 token IDs per probe step on the first logits-producing rank.
    pub(crate) candidates: Vec<Vec<u32>>,
    /// Baseline top-1 token ID per probe step on the first logits-producing rank.
    pub(crate) baseline_chosen: Vec<u32>,
    /// Baseline top-5 token IDs per probe step on the first logits-producing rank.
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
    stderr_tail: Arc<Mutex<VecDeque<u8>>>,
    /// `/dev/shm/nccl-*` segments mapped or opened exclusively by this shadow process.
    ///
    /// NCCL only unlinks its POSIX shared-memory fallback files on clean `ncclCommDestroy`, which
    /// never runs when a shadow child exits via `_exit` (poisoned CUDA context / fast shutdown) or
    /// is terminated by the parent's `SIGKILL` watchdog. Recording them at readiness and again
    /// immediately before `SIGKILL` guarantees they are unlinked after reaping so repeated faulted
    /// candidates cannot exhaust `/dev/shm`.
    nccl_shm_files: BTreeSet<PathBuf>,
}

impl ChildState {
    fn snapshot_nccl_shm_files(&mut self) {
        if self.pid > 0 {
            let proc_root = PathBuf::from(format!("/proc/{}", self.pid));
            self.nccl_shm_files
                .extend(collect_nccl_shm_files_from_proc(&proc_root));
        }
    }

    fn kill_and_reap(&mut self) {
        self.snapshot_nccl_shm_files();
        if self.pid > 0 {
            // SAFETY: child called `setpgid(0, 0)` in `pre_exec`, so `-self.pid` targets only the
            // shadow process group (and any compiler/Triton children it spawned).
            unsafe {
                libc::kill(-self.pid, libc::SIGKILL);
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        unlink_nccl_shm_files(&mut self.nccl_shm_files);
    }

    fn stderr_summary(&self) -> String {
        let guard = service::lock(&self.stderr_tail);
        let bytes: Vec<u8> = guard.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            String::new()
        } else {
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

enum SandboxSlot {
    Empty,
    Spawning { pid: i32 },
    Ready(ChildState),
    Closed,
}

/// Parent-side handle to the warm resident shadow sandbox process.
pub(crate) struct ShadowSandbox {
    spec: Mutex<ShadowSpec>,
    state: Mutex<SandboxSlot>,
    cond: Condvar,
}

impl ShadowSandbox {
    /// Returns whether this engine launch should run a local resident shadow sandbox: CUDA devices
    /// present, real checkpoint weights (not `dummy`), and all worker groups of this launch reside
    /// on this host (`Meeting::Local`).
    pub(crate) fn supported(launch: &EngineArgs) -> bool {
        if launch.devices.is_empty() || launch.engine_config.load.format == "dummy" {
            return false;
        }
        let groups = &launch.engine_config.parallel.worker_groups;
        !groups.is_empty()
            && groups
                .iter()
                .all(|g| g.ranks.iter().all(|r| r.host == launch.host))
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
            state: Mutex::new(SandboxSlot::Empty),
            cond: Condvar::new(),
        });
        Self::schedule_spawn(Arc::clone(&sandbox));
        sandbox
    }

    /// Launches and warms a replacement shadow child on a detached background thread so neither
    /// startup nor recovery after a faulted candidate stalls the live engine, and reaps any failed
    /// child immediately instead of leaving a zombie until the next `Prepare`.
    fn schedule_spawn(sandbox: Arc<Self>) {
        let _ = std::thread::Builder::new()
            .name("shadow-spawn".to_owned())
            .spawn(move || {
                {
                    let mut guard = service::lock(&sandbox.state);
                    if !matches!(*guard, SandboxSlot::Empty) {
                        return;
                    }
                    *guard = SandboxSlot::Spawning { pid: 0 };
                }

                let spec = service::lock(&sandbox.spec).clone();
                let mut child = match spawn_child(&spec) {
                    Ok(child) => child,
                    Err(error) => {
                        tracing::warn!(%error, "failed to spawn resident shadow sandbox");
                        let mut guard = service::lock(&sandbox.state);
                        if matches!(*guard, SandboxSlot::Spawning { .. }) {
                            *guard = SandboxSlot::Empty;
                        }
                        sandbox.cond.notify_all();
                        return;
                    }
                };

                {
                    let mut guard = service::lock(&sandbox.state);
                    if matches!(*guard, SandboxSlot::Closed) {
                        drop(guard);
                        child.kill_and_reap();
                        sandbox.cond.notify_all();
                        return;
                    }
                    *guard = SandboxSlot::Spawning { pid: child.pid };
                }

                let ready = wait_child_ready(&mut child);
                let mut guard = service::lock(&sandbox.state);
                if matches!(*guard, SandboxSlot::Closed) {
                    drop(guard);
                    child.kill_and_reap();
                    sandbox.cond.notify_all();
                    return;
                }
                match ready {
                    Ok((init_ms, ranks, prefill_tokens)) => {
                        tracing::info!(
                            pid = child.pid,
                            init_ms,
                            ranks,
                            prefill_tokens,
                            "resident shadow sandbox is ready"
                        );
                        *guard = SandboxSlot::Ready(child);
                    }
                    Err(error) => {
                        tracing::warn!(
                            pid = child.pid,
                            %error,
                            "resident shadow sandbox failed to initialize"
                        );
                        child.kill_and_reap();
                        *guard = SandboxSlot::Empty;
                    }
                }
                sandbox.cond.notify_all();
            });
    }

    /// Verifies a candidate generation inside the warm resident shadow sandbox BEFORE the live
    /// engine compiles/loads any candidate `.cubin` or touches its graphs or KV cache.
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
        while matches!(*guard, SandboxSlot::Spawning { .. }) {
            guard = self.cond.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if matches!(*guard, SandboxSlot::Closed) {
            bail!("resident shadow sandbox is closed");
        }

        if matches!(*guard, SandboxSlot::Empty) {
            let spec = service::lock(&self.spec).clone();
            let mut child = spawn_child(&spec).context("spawning resident shadow sandbox")?;
            match wait_child_ready(&mut child) {
                Ok((init_ms, ranks, prefill_tokens)) => {
                    tracing::info!(
                        pid = child.pid,
                        init_ms,
                        ranks,
                        prefill_tokens,
                        "resident shadow sandbox is ready"
                    );
                    *guard = SandboxSlot::Ready(child);
                }
                Err(error) => {
                    child.kill_and_reap();
                    return Err(error);
                }
            }
        }

        let result = (|| -> Result<VerifyOutcome> {
            let SandboxSlot::Ready(child) = &mut *guard else {
                bail!("resident shadow sandbox unavailable");
            };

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
                ShadowFrame::Verified(outcome) => Ok(outcome),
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
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                let needs_respawn = !error
                    .to_string()
                    .starts_with("resident shadow rejected candidate:");
                if needs_respawn {
                    if let SandboxSlot::Ready(mut dead) =
                        std::mem::replace(&mut *guard, SandboxSlot::Empty)
                    {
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
        let SandboxSlot::Ready(child) = &mut *guard else {
            return;
        };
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
            if let SandboxSlot::Ready(mut dead) =
                std::mem::replace(&mut *guard, SandboxSlot::Empty)
            {
                dead.kill_and_reap();
            }
            drop(guard);
            Self::schedule_spawn(Arc::clone(self));
        }
    }

    /// Drops any staged candidate inside the resident shadow after a failed prepare or rollback.
    pub(crate) fn discard(&self, generation: u64) {
        let mut guard = service::lock(&self.state);
        let SandboxSlot::Ready(child) = &mut *guard else {
            return;
        };
        let req = ShadowRequest::Discard { generation };
        let failed = write_frame(&mut child.ipc, &req).is_err()
            || !matches!(
                read_frame_timeout(&mut child.ipc, Duration::from_secs(5)),
                Ok(ShadowFrame::Ack)
            );
        if failed
            && let SandboxSlot::Ready(mut dead) =
                std::mem::replace(&mut *guard, SandboxSlot::Empty)
        {
            dead.kill_and_reap();
        }
    }
}

impl Drop for ShadowSandbox {
    fn drop(&mut self) {
        let prev = std::mem::replace(&mut *service::lock(&self.state), SandboxSlot::Closed);
        self.cond.notify_all();
        match prev {
            SandboxSlot::Ready(mut child) => {
                let _ = write_frame(&mut child.ipc, &ShadowRequest::Shutdown);
                let _ = child.ipc.shutdown(std::net::Shutdown::Both);
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if matches!(child.child.try_wait(), Ok(Some(_))) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                child.kill_and_reap();
            }
            SandboxSlot::Spawning { pid } if pid > 0 => {
                // Interrupt an in-flight background spawn so `wait_child_ready` gets EOF and reaps.
                // SAFETY: child called `setpgid(0, 0)` in `pre_exec`.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
            }
            SandboxSlot::Empty | SandboxSlot::Spawning { .. } | SandboxSlot::Closed => {}
        }
    }
}

fn wait_child_ready(child: &mut ChildState) -> Result<(u64, usize, u32)> {
    match read_frame_timeout(&mut child.ipc, COMPILE_TIMEOUT) {
        Ok(ShadowFrame::Ready {
            init_ms,
            ranks,
            prefill_tokens,
        }) => {
            child.snapshot_nccl_shm_files();
            Ok((init_ms, ranks, prefill_tokens))
        }
        Ok(ShadowFrame::Failed { reason, .. }) => {
            bail!("resident shadow initialization failed: {reason}")
        }
        Ok(other) => bail!("unexpected frame while waiting for shadow readiness: {other:?}"),
        Err(error) => {
            let tail = child.stderr_summary();
            bail!("resident shadow did not become ready: {error:#}{tail}")
        }
    }
}

/// Spawns `uniserve engine --shadow-worker <spec_fd> --shadow-ipc <ipc_fd> --lifeline <pipe_fd>`
/// in its own process group. Lifetime is bound to the parent process via the lifeline pipe (never
/// `PR_SET_PDEATHSIG`, which fires on spawning-thread exit on Linux).
fn spawn_child(spec: &ShadowSpec) -> Result<ChildState> {
    // On Linux, executing `/proc/self/exe` directly re-executes this process's own image even if
    // the binary path on disk was atomically replaced (`std::env::current_exe` follows the link
    // and returns a `... (deleted)` path that `execve` rejects with `ENOENT`).
    #[cfg(target_os = "linux")]
    let exe = std::path::PathBuf::from("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let exe = std::env::current_exe().context("resolving current executable for shadow worker")?;

    let spec_bytes = rmp_serde::to_vec_named(spec).context("serializing ShadowSpec")?;
    let spec_fd = create_memfd(&spec_bytes).context("creating ShadowSpec memfd")?;
    let (parent_ipc, child_ipc) = UnixStream::pair().context("creating shadow IPC socketpair")?;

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
        stderr_tail,
        nccl_shm_files: BTreeSet::new(),
    })
}

fn is_nccl_shm_path(path: &Path) -> bool {
    path.parent() == Some(Path::new("/dev/shm"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("nccl-"))
}

fn parse_proc_maps_nccl_shm(maps: &str) -> BTreeSet<PathBuf> {
    let mut paths = BTreeSet::new();
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let Some(path_field) = fields.nth(5) else {
            continue;
        };
        // Skip entries already unlinked by the kernel or NCCL (`... (deleted)`).
        if fields.next().is_some_and(|tag| tag == "(deleted)") {
            continue;
        }
        let path = Path::new(path_field);
        if is_nccl_shm_path(path) {
            paths.insert(path.to_path_buf());
        }
    }
    paths
}

fn collect_nccl_shm_files_from_proc(proc_root: &Path) -> BTreeSet<PathBuf> {
    let mut paths = std::fs::read_to_string(proc_root.join("maps"))
        .map(|maps| parse_proc_maps_nccl_shm(&maps))
        .unwrap_or_default();

    if let Ok(entries) = std::fs::read_dir(proc_root.join("fd")) {
        for entry in entries.flatten() {
            if let Ok(target) = std::fs::read_link(entry.path())
                && is_nccl_shm_path(&target)
            {
                paths.insert(target);
            }
        }
    }

    paths
}

fn unlink_nccl_shm_files(paths: &mut BTreeSet<PathBuf>) {
    for path in std::mem::take(paths) {
        let _ = std::fs::remove_file(path);
    }
}

/// Unlinks any `/dev/shm/nccl-*` segments mapped or held open by the calling process before an
/// immediate `libc::_exit` that bypasses `ncclCommDestroy`. Existing mappings stay valid until the
/// kernel tears down the process address space, at which point tmpfs reclaims the pages.
pub(crate) fn unlink_self_nccl_shm_files() {
    let mut paths = collect_nccl_shm_files_from_proc(Path::new("/proc/self"));
    unlink_nccl_shm_files(&mut paths);
}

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

/// One step's host probe outputs: greedy token IDs (`[rows]`) and flattened logits (`[rows * V]`).
#[derive(Clone)]
struct StepProbeOutput {
    rows: usize,
    chosen: Vec<u32>,
    logits: Vec<f32>,
}

/// Per-rank host probe outputs cached across every step in [`ProbePlan`].
#[derive(Clone)]
struct RankProbeOutputs {
    steps: Vec<StepProbeOutput>,
}

/// One deterministic step in the shadow's continuous eager probe suite.
struct ProbeStep {
    label: String,
    bucket_idx: usize,
    cols: Columns,
}

/// Complete deterministic multi-shape, multi-step probe suite built once at shadow startup.
struct ProbePlan {
    active_slots: u32,
    pages_per_slot: u32,
    prefill_tokens: u32,
    buckets: Vec<Bucket>,
    steps: Vec<ProbeStep>,
}

/// One rank's persistent resident shadow state, built directly by `ranks::load_ranks` +
/// `ranks::open_shadow_ranks`.
struct ShadowRank {
    model_runner: ModelRunner,
    device: DeviceId,
    stream: Stream,
    store: Arc<WeightStore>,
    cache: Arc<Mutex<KvCacheMemory>>,
    tables: BlockTables,
    /// Backing storage for `runner`'s eager scratch `DeviceRange` (kept alive as long as `runner`
    /// addresses it).
    scratch: Arc<Storage>,
    scratch_bytes: usize,
    model: Arc<PackageModel>,
    runner: StepRunner,
    kernels: Arc<ops::Generation>,
    entries: Keys,
    written_layouts: HashSet<(DType, usize)>,
    difference_loaded: bool,
    /// `None` for ranks that participate only in collectives (dedicated expert ranks or non-logits
    /// pipeline stages).
    baseline: Option<RankProbeOutputs>,
}

/// Candidate state staged inside a rank between `Verify` and `Commit`/`Discard`.
struct StagedRank {
    kernels: Arc<ops::Generation>,
    entries: Keys,
    written_layouts: HashSet<(DType, usize)>,
    replacement: Option<(Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>)>,
    outputs: Option<RankProbeOutputs>,
}

struct PreparedCandidate {
    kernels: Arc<ops::Generation>,
    entries: Keys,
    written_layouts: HashSet<(DType, usize)>,
    changed_paths: Vec<String>,
    replacement: Option<(Arc<PackageModel>, StepRunner, Option<(Arc<Storage>, usize)>)>,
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
    let mut session = match ShadowSession::initialize(&spec) {
        Ok(session) => session,
        Err(error) => {
            unlink_self_nccl_shm_files();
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
            prefill_tokens: session.plan.prefill_tokens,
        },
    )?;

    loop {
        let request: ShadowRequest = match read_frame(&mut ipc) {
            Ok(req) => req,
            Err(_) => {
                unlink_self_nccl_shm_files();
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
                Ok(outcome) => write_frame(&mut ipc, &ShadowFrame::Verified(outcome))?,
                Err(FailedVerify { reason, poisoned }) => {
                    let _ = write_frame(&mut ipc, &ShadowFrame::Failed { reason, poisoned });
                    if poisoned {
                        unlink_self_nccl_shm_files();
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                        // SAFETY: terminating a poisoned worker process immediately so the OS
                        // reclaims the CUDA context without blocking on CUDA/NCCL atexit handlers.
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
                unlink_self_nccl_shm_files();
                let _ = std::io::Write::flush(&mut std::io::stderr());
                // SAFETY: clean immediate exit; OS reclaims read-only mappings & CUDA context.
                unsafe { libc::_exit(0) };
            }
        }
    }
}

struct ShadowSession {
    compiler: Arc<crate::modules::kernels::Compiler>,
    ranks: Vec<ShadowRank>,
    plan: ProbePlan,
    staged: Option<(u64, Arc<ops::compute::Sources>, Vec<StagedRank>)>,
}

impl ShadowSession {
    fn initialize(spec: &ShadowSpec) -> Result<Self> {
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

        let base_runner = ModelRunner::of(launch, None)?;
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
        let max_kv_len = launch.engine_config.model.max_model_len;
        let has_batch_decode = base_runner
            .buckets()
            .iter()
            .any(|b| b.is_decode() && b.rows >= 2);
        let (active_slots, probe_buckets) = ProbePlan::layout_buckets(
            max_kv_len,
            prefill_fn.clone(),
            decode_fn.clone(),
            has_batch_decode,
        );

        // Preserve any expert-union join bucket alongside the deterministic probe buckets.
        let mut bucket_list = probe_buckets;
        for b in base_runner.buckets().iter() {
            if b.is_expert_join() {
                bucket_list.push(b.clone());
            }
        }
        let shadow_buckets = Buckets::new(bucket_list);

        let model_runners: Vec<ModelRunner> = base_runner
            .ranks()?
            .into_iter()
            .map(|mr| {
                mr.with_slots(active_slots + 1)
                    .with_buckets(shadow_buckets.clone())
            })
            .collect();
        if model_runners.is_empty() {
            bail!("no local ranks selected for resident shadow sandbox");
        }

        // Reuse the engine's exact rank bootstrap (communicators, multicast, expert union,
        // symmetric TP / asymmetric PP profiling, open_keys, and model opening) with only
        // Backing::Shadow's orthogonal resource policy (read-only weights + minimal local KV).
        let resolve: &Resolve<'_> = &|device, entries| {
            let module_keys = crate::modules::kernels::module_keys(entries)?;
            let staged = compiler.prepare_load(device, &module_keys)?;
            compiler.finish_load(staged)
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

        let drafts = launch.engine_config.speculative.num_draft_tokens;
        let state_blocks_count = crate::batch::cache::state_blocks(drafts);
        let page_size = loaded[0].model_runner.page_tokens();
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let plan = ProbePlan::build(
            max_kv_len,
            page_size,
            vocabulary,
            prefill_fn,
            decode_fn,
            has_batch_decode,
        );

        let mut ranks = Vec::with_capacity(loaded.len());
        for (rank, mem) in loaded.into_iter().zip(memories) {
            let device = rank
                .model_runner
                .device()
                .context("shadow rank has no CUDA device")?;
            let store = rank.store.context("shadow rank missing read-only store")?;
            let Loaded::Text(text) = rank.loaded;
            let runner = text.runner.context("shadow rank missing opened runner")?;
            let layout = Arc::clone(service::lock(&text.cache).layout());
            let mut tables = setup_probe_block_tables(
                &layout,
                plan.active_slots,
                plan.pages_per_slot,
                state_blocks_count,
            )?;
            service::lock(&text.cache).apply(&tables.take_changes(), Some(&mem.stream))?;
            mem.stream.synchronize()?;

            ranks.push(ShadowRank {
                model_runner: rank.model_runner,
                device,
                stream: mem.stream,
                store,
                cache: text.cache,
                tables,
                scratch: mem.scratch,
                scratch_bytes: mem.scratch_bytes,
                model: text.model,
                runner,
                kernels: rank.kernels,
                entries: rank.keys,
                written_layouts: text.written_layouts,
                difference_loaded: false,
                baseline: None,
            });
        }

        // Compute and cache the serving baseline outputs across all ranks concurrently.
        let baselines = run_probe_all(&mut ranks, None, &plan)?;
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
        let is_sources_only = same_modules(stated, serving)
            .map_err(|e| FailedVerify::clean(format!("comparing candidate wasm modules: {e:#}")))?;

        let mut prepared: Vec<PreparedCandidate> = Vec::with_capacity(self.ranks.len());

        if is_sources_only {
            // Fast path (`Plan::Sources`): diff each rank's own probe entries so asymmetric
            // topologies (PP stages, EP attention vs expert ranks) compile only what they invoke.
            let mut any_replaced = false;
            let mut per_rank_replaced = Vec::with_capacity(self.ranks.len());
            for rank in &self.ranks {
                let serving_keys = crate::modules::kernels::module_keys(&rank.entries)
                    .map_err(|e| FailedVerify::clean(format!("parsing serving module keys: {e:#}")))?;
                let probe_gen = rank
                    .kernels
                    .next(generation)
                    .with_sources(Arc::clone(&sources));
                let replaced = probe_gen.replaced(&serving_keys).map_err(|e| {
                    FailedVerify::clean(format!("resolving replaced kernel keys: {e:#}"))
                })?;
                any_replaced |= !replaced.is_empty();
                per_rank_replaced.push(replaced);
            }

            if !any_replaced {
                let (b_chosen, b_cands) =
                    first_agreement(self.ranks.iter().filter_map(|r| r.baseline.as_ref()));
                let staged: Vec<StagedRank> = self
                    .ranks
                    .iter()
                    .map(|rank| StagedRank {
                        kernels: Arc::new(
                            rank.kernels
                                .next(generation)
                                .with_sources(Arc::clone(&sources)),
                        ),
                        entries: rank.entries.clone(),
                        written_layouts: rank.written_layouts.clone(),
                        replacement: None,
                        outputs: rank.baseline.clone(),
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

            for (rank, replaced) in self.ranks.iter().zip(per_rank_replaced) {
                let changed_paths = replaced_operator_paths(&rank.entries, &replaced);
                let missing: BTreeSet<compile::Key> = replaced
                    .values()
                    .filter(|k| rank.kernels.module(k).is_none())
                    .cloned()
                    .collect();
                let loaded = self.compile_and_load(rank.device, &missing)?;
                let candidate_kernels = Arc::new(
                    rank.kernels
                        .next(generation)
                        .with_sources(Arc::clone(&sources))
                        .with_modules(loaded),
                );
                prepared.push(PreparedCandidate {
                    kernels: candidate_kernels,
                    entries: rank.entries.clone(),
                    written_layouts: rank.written_layouts.clone(),
                    changed_paths,
                    replacement: None,
                });
            }
        } else {
            // Model/WASM change path (`Plan::Model`): reuse `StepRunner::profile_shadow_model` +
            // `ranks::load_model_weights` + `StepRunner::remodel_shadow` per rank so every rank's
            // communicator/multicast/expert-union/content state is preserved automatically.
            for rank in &self.ranks {
                rank.store.release_tables();
            }
            let cleanup_tables = |ranks: &[ShadowRank]| {
                for r in ranks {
                    r.store.abandon();
                    r.store.release_tables();
                }
            };
            for rank in &self.ranks {
                let target = target_for_options(&rank.model_runner, stated);
                let aimed = rank.model_runner.aimed(&target).map_err(|e| {
                    cleanup_tables(&self.ranks);
                    FailedVerify::clean(format!("aiming shadow rank: {e:#}"))
                })?;
                let experts = aimed.experts();
                let unserved = Arc::new(
                    crate::modules::kernels::generation(generation)
                        .with_sources(Arc::clone(&sources)),
                );
                // Key any open-time kernels in `Model::open` against the candidate generation's
                // sources rather than falling back to the base startup sources.
                let open_ctx = ops::Context::meta(None);
                open_ctx.set_kernels(Arc::clone(&unserved));
                open_ctx.record_launches();
                let meta = {
                    let _guard = open_ctx.enter();
                    aimed.load_text(&nn::MetaWeights::new(), &experts)
                }
                .map_err(|e| {
                    cleanup_tables(&self.ranks);
                    FailedVerify::clean(format!("meta-loading candidate model: {e:#}"))
                })?;
                let open_keys: crate::modules::kernels::Keys = open_ctx
                    .take_launches()
                    .into_iter()
                    .map(|(operator, key, ..)| (operator, key))
                    .collect();
                let (
                    candidate_profiles,
                    mut candidate_entries,
                    peak_graph,
                    peak_inputs,
                    candidate_written_layouts,
                ) = rank
                    .runner
                    .profile_shadow_model(&meta, &unserved, &self.plan.buckets)
                    .map_err(|e| {
                        cleanup_tables(&self.ranks);
                        FailedVerify::clean(format!("profiling candidate model: {e:#}"))
                    })?;
                candidate_entries.extend(open_keys);

                let all_keys = crate::modules::kernels::module_keys(&candidate_entries).map_err(
                    |e| {
                        cleanup_tables(&self.ranks);
                        FailedVerify::clean(format!("parsing candidate module keys: {e:#}"))
                    },
                )?;
                let missing: BTreeSet<compile::Key> = all_keys
                    .into_iter()
                    .filter(|k| rank.kernels.module(k).is_none())
                    .collect();
                let loaded = self.compile_and_load(rank.device, &missing).inspect_err(|_| {
                    cleanup_tables(&self.ranks);
                })?;
                let candidate_kernels = Arc::new(
                    rank.kernels
                        .next(generation)
                        .with_sources(Arc::clone(&sources))
                        .with_modules(loaded),
                );
                let model = load_model_weights(
                    &aimed,
                    meta.as_ref(),
                    rank.store.as_ref(),
                    &experts,
                    rank.device,
                    &candidate_kernels,
                )
                .map_err(|e| {
                    cleanup_tables(&self.ranks);
                    FailedVerify::poisoned(format!("opening candidate model: {e:#}"))
                })?;
                // Stage any newly created open-time writable tables (e.g. `PackScales`) so
                // `commit` drops old serving tables and `discard`/failure releases staged ones.
                rank.store.finish().map_err(|e| {
                    cleanup_tables(&self.ranks);
                    FailedVerify::poisoned(format!("staging candidate writable tables: {e:#}"))
                })?;

                let needed_scratch = (peak_graph as usize).max(1);
                let (new_range, new_scratch) = if needed_scratch <= rank.scratch_bytes {
                    (None, None)
                } else {
                    let bytes = (needed_scratch + SCRATCH_HEADROOM_BYTES)
                        .next_multiple_of(2 * 1024 * 1024);
                    let alloc = Storage::linear(rank.device, bytes).map_err(|e| {
                        FailedVerify::poisoned(format!("growing shadow scratch buffer: {e:#}"))
                    })?;
                    let range = DeviceRange::new(
                        DevicePtr::from_address(alloc.address()),
                        alloc.bytes(),
                    );
                    (Some(range), Some((alloc, bytes)))
                };
                let runner = *rank
                    .runner
                    .remodel_shadow(
                        &model,
                        Arc::clone(&candidate_kernels),
                        new_range,
                        peak_inputs.max(1024 * 1024),
                        &candidate_profiles,
                    )
                    .map_err(|e| {
                        FailedVerify::poisoned(format!("remodeling shadow candidate runner: {e:#}"))
                    })?;

                let changed_paths: Vec<String> = candidate_entries
                    .iter()
                    .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                prepared.push(PreparedCandidate {
                    kernels: candidate_kernels,
                    entries: candidate_entries,
                    written_layouts: candidate_written_layouts,
                    changed_paths,
                    replacement: Some((model, runner, new_scratch)),
                });
            }
        }

        // Notify parent that compile/load finished and continuous GPU forward is starting
        // (transitions watchdog from Phase 1 to Phase 2).
        write_frame(ipc, &ShadowFrame::Executing)
            .map_err(|e| FailedVerify::poisoned(format!("sending Executing frame: {e:#}")))?;

        let forward_started = Instant::now();
        let outputs_per_rank = run_probe_all(&mut self.ranks, Some(&mut prepared), &self.plan)
            .map_err(|e| FailedVerify::poisoned(format!("{e:#}")))?;
        let forward_ms = forward_started.elapsed().as_millis() as u64;

        // Compute end-to-end max relative logits difference across ALL steps and ALL
        // logits-producing ranks, locking onto the first non-finite step or worst finite step.
        let mut max_relative_diff = 0.0_f64;
        let mut worst_step: Option<(usize, f64)> = None;
        for (rank, outputs) in self.ranks.iter().zip(&outputs_per_rank) {
            if let (Some(base), Some(cand)) = (&rank.baseline, outputs) {
                if base.steps.len() != cand.steps.len() {
                    max_relative_diff = f64::NAN;
                    worst_step = Some((0, f64::NAN));
                    continue;
                }
                for (step_idx, (b_step, c_step)) in base.steps.iter().zip(&cand.steps).enumerate() {
                    let d = relative_diff(&b_step.logits, &c_step.logits);
                    max_relative_diff = combine_diff(max_relative_diff, d);
                    let replace = match worst_step {
                        None => true,
                        Some((_, prev)) if prev.is_nan() => false,
                        Some((_, prev)) => d.is_nan() || d > prev,
                    };
                    if replace {
                        worst_step = Some((step_idx, d));
                    }
                }
            }
        }

        // On-demand diagnostic ONLY when end-to-end diff fails tolerance or produces non-finite
        // values. Always names the failing probe step even on `Plan::Model` updates where
        // per-operator diffing is unavailable.
        let diagnostic = if !max_relative_diff.is_finite() || max_relative_diff > compare_tolerance
        {
            let (target_step, step_diff) = worst_step.unwrap_or((0, max_relative_diff));
            let step_label = self
                .plan
                .steps
                .get(target_step)
                .map_or("unknown", |s| s.label.as_str());
            let summary = format!(
                "step={step_label} (#{target_step}/{}) diff={step_diff}",
                self.plan.steps.len()
            );
            match self.run_diagnostic(&prepared, target_step) {
                Ok(Some(detail)) => Some(format!("{summary}; {detail}")),
                Ok(None) => Some(summary),
                Err(err) => Some(format!("{summary}; diagnostic pinpoint failed: {err:#}")),
            }
        } else {
            None
        };

        let (chosen, candidates) = first_agreement(outputs_per_rank.iter().flatten());
        let (baseline_chosen, baseline_candidates) =
            first_agreement(self.ranks.iter().filter_map(|r| r.baseline.as_ref()));

        let staged: Vec<StagedRank> = prepared
            .into_iter()
            .zip(outputs_per_rank)
            .map(|(cand, outputs)| StagedRank {
                kernels: cand.kernels,
                entries: cand.entries,
                written_layouts: cand.written_layouts,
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

    fn compile_and_load(
        &self,
        device: DeviceId,
        missing: &BTreeSet<compile::Key>,
    ) -> std::result::Result<Vec<(compile::Key, Arc<ops::Image>)>, FailedVerify> {
        if missing.is_empty() {
            return Ok(Vec::new());
        }
        let staged_mods = self
            .compiler
            .prepare_load(device, missing)
            .map_err(|e| FailedVerify::clean(format!("compiling candidate kernels: {e:#}")))?;
        self.compiler
            .finish_load(staged_mods)
            .map_err(|e| FailedVerify::poisoned(format!("loading candidate cubin: {e:#}")))
    }

    /// Lazily allocates a temporary `ops::Comparison` buffer on each rank to pinpoint which
    /// changed operator diverged on `target_step` when end-to-end logits exceeded tolerance.
    fn run_diagnostic(
        &mut self,
        prepared: &[PreparedCandidate],
        target_step: usize,
    ) -> Result<Option<String>> {
        if prepared.iter().all(|p| p.changed_paths.is_empty())
            || prepared.iter().any(|p| p.replacement.is_some())
            || target_step >= self.plan.steps.len()
        {
            return Ok(None);
        }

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

        let plan = &self.plan;
        let slot_ids: Vec<u32> = (1..=plan.active_slots).collect();

        let results: Vec<Result<(usize, f32)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.ranks.len());
            for (rank, cand) in self.ranks.iter_mut().zip(prepared.iter()) {
                let kernels = Arc::clone(&cand.kernels);
                let changed = cand.changed_paths.clone();
                let slots = &slot_ids;
                let handle = scope.spawn(move || -> Result<(usize, f32)> {
                    let shadow_bytes = (Forward::graphs(&rank.runner).shadow_peak(0) as usize)
                        .max(16 * 1024 * 1024);
                    let dev = Device::new(rank.device)?;
                    let mut alloc = Allocator::new(&dev, &[], Arc::new(ShadowBudget))?;
                    alloc.reserve(PoolKind::Scratch, shadow_bytes)?;
                    let buf = alloc.allocate(PoolKind::Scratch, shadow_bytes)?;
                    let comparison = Arc::new(Mutex::new(ops::Comparison::new(buf)));

                    service::lock(&rank.cache).reset_all_units(&rank.stream)?;
                    rank.runner
                        .start_probe_slots(&plan.steps[0].cols, slots, false)?;

                    // Replay prefix steps `0..target_step` with baseline kernels so KV cache and
                    // slot state entering `target_step` match the baseline trajectory exactly.
                    for prefix in &plan.steps[..target_step] {
                        let bucket = &plan.buckets[prefix.bucket_idx];
                        let graphs = Forward::graphs(&rank.runner);
                        graphs.run_shadow_eager(
                            &rank.runner,
                            bucket,
                            Arc::clone(&rank.kernels),
                            |block| {
                                rank.runner
                                    .probe_inputs(bucket, &prefix.cols, &rank.tables, block)
                            },
                            |stream| {
                                let _ = rank.runner.shadow_forward(bucket)?;
                                sync_and_check_sticky(stream)
                            },
                        )?;
                    }

                    let target = &plan.steps[target_step];
                    let bucket = &plan.buckets[target.bucket_idx];
                    let graphs = Forward::graphs(&rank.runner);
                    let (calls, diff) = graphs.run_shadow_diagnostic(
                        &rank.runner,
                        bucket,
                        Arc::clone(&rank.kernels),
                        kernels,
                        rank.model.packages(),
                        &changed,
                        comparison,
                        |block| {
                            rank.runner
                                .probe_inputs(bucket, &target.cols, &rank.tables, block)
                        },
                    )?;
                    Ok((calls, diff))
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

        let all_changed: Vec<&str> = prepared
            .iter()
            .flat_map(|p| p.changed_paths.iter().map(String::as_str))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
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
                        "per-operator diagnostic on {all_changed:?} refused: {error:#}"
                    )));
                }
            }
        }
        Ok(Some(format!(
            "per-operator diagnostic over {all_changed:?} ({worst_calls} calls): max_op_diff={worst_diff}"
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
            rank.written_layouts = staged.written_layouts;
            rank.baseline = staged.outputs;
            rank.difference_loaded = false;
            if let Some((model, runner, new_scratch)) = staged.replacement {
                rank.model = model;
                rank.runner = runner;
                if let Some((scratch, bytes)) = new_scratch {
                    rank.scratch = scratch;
                    rank.scratch_bytes = bytes;
                }
                rank.store.commit_tables();
            }
        }
    }

    fn discard(&mut self, generation: u64) {
        if self.staged.as_ref().is_some_and(|(g, ..)| *g == generation) {
            self.staged = None;
            for rank in &self.ranks {
                rank.store.release_tables();
            }
        }
    }
}

/// Runs the multi-step continuous eager probe suite concurrently across every rank in `ranks`
/// (using `prepared`'s candidate kernels/runners and baseline teacher-forcing when `Some`, or
/// each rank's free-running baseline when `None`).
fn run_probe_all(
    ranks: &mut [ShadowRank],
    mut prepared: Option<&mut [PreparedCandidate]>,
    plan: &ProbePlan,
) -> Result<Vec<Option<RankProbeOutputs>>> {
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranks.len());
        match prepared.as_mut() {
            Some(cands) => {
                for (rank, cand) in ranks.iter_mut().zip(cands.iter_mut()) {
                    let kernels = Arc::clone(&cand.kernels);
                    let handle = scope.spawn(move || -> Result<Option<RankProbeOutputs>> {
                        let runner = match cand.replacement.as_mut() {
                            Some((_, replacement_runner, _)) => replacement_runner,
                            None => &mut rank.runner,
                        };
                        run_probe_suite(
                            runner,
                            &rank.cache,
                            &rank.tables,
                            &rank.stream,
                            kernels,
                            plan,
                            rank.baseline.as_ref(),
                        )
                    });
                    handles.push(handle);
                }
            }
            None => {
                for rank in ranks.iter_mut() {
                    let kernels = Arc::clone(&rank.kernels);
                    let handle = scope.spawn(move || -> Result<Option<RankProbeOutputs>> {
                        run_probe_suite(
                            &mut rank.runner,
                            &rank.cache,
                            &rank.tables,
                            &rank.stream,
                            kernels,
                            plan,
                            None,
                        )
                    });
                    handles.push(handle);
                }
            }
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow!("shadow probe thread panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })
}

/// Populates a standalone local [`BlockTables`] for probe slots `1..=active_slots` over unit pool
/// region `0`, interleaving physical page units across slots when `active_slots > 1` so every
/// multi-page KV lookup must honor the block table rather than assuming contiguous physical pages.
fn setup_probe_block_tables(
    layout: &crate::memory::pool::CacheLayout,
    active_slots: u32,
    pages_per_slot: u32,
    state_blocks_count: u32,
) -> Result<BlockTables> {
    let mut tables = BlockTables::new(GroupId(0), &[0], &[(0, layout.unit_bytes)]);
    let mut req_id = 1_u64;
    for slot in 1..=active_slots {
        tables.map(
            slot,
            RequestId(req_id),
            &Request::Attach {
                owner: OwnerId(u64::from(slot)),
                group: GroupId(0),
            },
            &Completion::Attached { slot },
        )?;
        req_id += 1;
    }

    let mut next_unit = 1_u32;
    for group in 0..layout.attention_groups() {
        let base = next_unit;
        for slot in 1..=active_slots {
            // Interleave physical unit IDs across slots (`base + p * active_slots + (slot - 1)`),
            // giving slot 1 units `[1, 3, 5, 7, ...]` and slot 2 units `[2, 4, 6, 8, ...]` when
            // `active_slots == 2`.
            let runs: Vec<(u8, u32, u32)> = (0..pages_per_slot)
                .map(|p| (0_u8, base + p * active_slots + (slot - 1), 1_u32))
                .collect();
            tables.map(
                slot,
                RequestId(req_id),
                &Request::Allocate {
                    owner: OwnerId(u64::from(slot)),
                    class: group as u8,
                    at: 0,
                    count: pages_per_slot,
                    units: 0,
                },
                &Completion::Allocated {
                    runs,
                    evicted: Vec::new(),
                },
            )?;
            req_id += 1;
        }
        next_unit += pages_per_slot * active_slots;
    }

    if let Some(state_group) = layout.state_group() {
        let su = layout.state_units();
        for slot in 1..=active_slots {
            let runs: Vec<(u8, u32, u32)> = (0..state_blocks_count)
                .map(|i| (0_u8, next_unit + i * su, su))
                .collect();
            next_unit += state_blocks_count * su;
            tables.map(
                slot,
                RequestId(req_id),
                &Request::Allocate {
                    owner: OwnerId(u64::from(slot)),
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
            req_id += 1;
        }
    }
    Ok(tables)
}

impl ProbePlan {
    /// Selects `(active_slots, buckets)` for the shadow runner based on model length and decode
    /// batching support, without requiring loaded model vocabulary.
    fn layout_buckets(
        max_model_len: u32,
        prefill_fn: Cow<'static, str>,
        decode_fn: Cow<'static, str>,
        has_batch_decode: bool,
    ) -> (u32, Vec<Bucket>) {
        if max_model_len >= 256 {
            let mut buckets = vec![
                Bucket::step(
                    prefill_fn.clone(),
                    StepMode::PREFILL_GREEDY,
                    1,
                    PROBE_PREFILL_CHUNK1,
                ),
                Bucket::step(prefill_fn, StepMode::PREFILL_GREEDY, 1, PROBE_PREFILL_CHUNK2),
                Bucket::step(decode_fn.clone(), StepMode::DECODE_GREEDY, 1, 1),
            ];
            let active_slots = if has_batch_decode {
                buckets.push(Bucket::step(decode_fn, StepMode::DECODE_GREEDY, 2, 2));
                2
            } else {
                1
            };
            (active_slots, buckets)
        } else {
            let chunk1 = (max_model_len / 2).clamp(1, 64);
            let bs1_steps = max_model_len
                .saturating_sub(chunk1)
                .min(PROBE_DECODE_BS1_STEPS);
            let mut buckets = vec![Bucket::step(
                prefill_fn,
                StepMode::PREFILL_GREEDY,
                1,
                chunk1,
            )];
            if bs1_steps > 0 {
                buckets.push(Bucket::step(decode_fn, StepMode::DECODE_GREEDY, 1, 1));
            }
            (1, buckets)
        }
    }

    /// Builds the complete deterministic multi-shape, multi-step probe suite:
    ///
    /// - For standard models (`max_model_len >= 256`):
    ///   - `prefill_chunk1`: slot 1, 128 tokens (`pos 0..128`, multi-page + `tokens >= 128` GEMM)
    ///   - `prefill_chunk2`: slot 1, 64 tokens (`pos 128..192`, `cache_len = 128 > 0`, crosses
    ///     `sliding_window = 128` and reads interleaved non-contiguous pages)
    ///   - `decode_bs1#0..15`: slot 1, 16 consecutive autoregressive decode steps (`pos 192..208`,
    ///     crossing page boundary `191 -> 192` and exercising 16 MoE routings / hidden states)
    ///   - When `has_batch_decode`: `prefill_slot2` (slot 2, 64 tokens, distinct seed) followed by
    ///     `decode_bs2#0..3` (slots 1 & 2 simultaneously with heterogeneous `seq_lens` `[209, 65]`
    ///     through `[212, 68]`).
    /// - For small test models (`max_model_len < 256`): single-slot prefill + up to 16 `BS=1`
    ///   decode steps fitting within `max_model_len`.
    fn build(
        max_model_len: u32,
        page_size: u32,
        vocabulary: u32,
        prefill_fn: Cow<'static, str>,
        decode_fn: Cow<'static, str>,
        has_batch_decode: bool,
    ) -> Self {
        let (active_slots, buckets) = Self::layout_buckets(
            max_model_len,
            prefill_fn.clone(),
            decode_fn.clone(),
            has_batch_decode,
        );
        let (chunk1, chunk2, bs1_steps, bs2_steps) = if max_model_len >= 256 {
            (
                PROBE_PREFILL_CHUNK1,
                PROBE_PREFILL_CHUNK2,
                PROBE_DECODE_BS1_STEPS,
                if has_batch_decode {
                    PROBE_DECODE_BS2_STEPS
                } else {
                    0
                },
            )
        } else {
            let c1 = (max_model_len / 2).clamp(1, 64);
            let d1 = max_model_len
                .saturating_sub(c1)
                .min(PROBE_DECODE_BS1_STEPS);
            (c1, 0, d1, 0)
        };

        let pages_per_slot = (chunk1 + chunk2 + bs1_steps + bs2_steps)
            .div_ceil(page_size.max(1))
            .max(2);
        let mut steps = Vec::new();

        // Step 0: initial multi-page prefill on slot 1 (`pos 0..chunk1`).
        steps.push(ProbeStep {
            label: format!("prefill_chunk1({chunk1})"),
            bucket_idx: 0,
            cols: build_prefill_columns(
                1,
                0,
                chunk1,
                17,
                vocabulary,
                page_size,
                max_model_len,
                prefill_fn.clone(),
            ),
        });

        let mut slot1_len = chunk1;
        if chunk2 > 0 {
            // Step 1: chunked prefill continuation on slot 1 (`pos chunk1..chunk1+chunk2`,
            // `cache_len = chunk1 > 0`).
            steps.push(ProbeStep {
                label: format!("prefill_chunk2({chunk1}..{})", chunk1 + chunk2),
                bucket_idx: 1,
                cols: build_prefill_columns(
                    1,
                    chunk1,
                    chunk2,
                    17,
                    vocabulary,
                    page_size,
                    max_model_len,
                    prefill_fn.clone(),
                ),
            });
            slot1_len += chunk2;
        }

        let decode_bs1_bucket = if chunk2 > 0 { 2 } else { 1 };
        for i in 0..bs1_steps {
            let pos = slot1_len + i;
            steps.push(ProbeStep {
                label: format!("decode_bs1#{i}(pos={pos})"),
                bucket_idx: decode_bs1_bucket,
                cols: build_decode_columns(
                    &[(1, pos)],
                    page_size,
                    max_model_len,
                    decode_fn.clone(),
                ),
            });
        }
        slot1_len += bs1_steps;

        if bs2_steps > 0 {
            // Prefill slot 2 with a distinct token stream into interleaved physical KV pages.
            steps.push(ProbeStep {
                label: format!("prefill_slot2({chunk2})"),
                bucket_idx: 1,
                cols: build_prefill_columns(
                    2,
                    0,
                    chunk2,
                    1009,
                    vocabulary,
                    page_size,
                    max_model_len,
                    prefill_fn,
                ),
            });

            let slot2_len = chunk2;
            let decode_bs2_bucket = 3;
            for i in 0..bs2_steps {
                let p1 = slot1_len + i;
                let p2 = slot2_len + i;
                steps.push(ProbeStep {
                    label: format!("decode_bs2#{i}(pos=[{p1},{p2}])"),
                    bucket_idx: decode_bs2_bucket,
                    cols: build_decode_columns(
                        &[(1, p1), (2, p2)],
                        page_size,
                        max_model_len,
                        decode_fn.clone(),
                    ),
                });
            }
        }

        Self {
            active_slots,
            pages_per_slot,
            prefill_tokens: chunk1,
            buckets,
            steps,
        }
    }
}

/// Builds deterministic host [`Columns`] for a single-row prefill chunk on `slot` covering
/// positions `start..start+count`.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit deterministic prefill column builder"
)]
fn build_prefill_columns(
    slot: u32,
    start: u32,
    count: u32,
    seed: u32,
    vocabulary: u32,
    page_size: u32,
    max_kv_len: u32,
    prefill_fn: Cow<'static, str>,
) -> Columns {
    let vocab_mod = vocabulary.saturating_sub(1).max(1);
    let end = start + count;
    let input_ids: Vec<i32> = (start..end)
        .map(|i| (1 + (i.wrapping_mul(131).wrapping_add(seed)) % vocab_mod) as i32)
        .collect();
    let positions: Vec<i32> = (start..end).map(|i| i as i32).collect();

    let mut prefill_commit = vec![0_i64; COMMIT_FIELDS];
    prefill_commit[commit::column::SLOT] = i64::from(slot);
    prefill_commit[commit::column::MODE] = commit::mode::EXPLICIT;
    prefill_commit[commit::column::TASK] = 0;
    prefill_commit[commit::column::CACHE_LENGTH] = i64::from(end);
    prefill_commit[commit::column::LOGICAL] = i64::from(end);
    prefill_commit[commit::column::SAMPLING] = 1;
    prefill_commit[commit::column::VISIBLE] = 0;
    prefill_commit[commit::column::PENALTIES] = 0;

    Columns {
        rows: Rows {
            calls: vec![Row {
                slot,
                function: prefill_fn,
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
        parameters: vec![0.0_f32; PARAMETER_COLUMNS as usize],
        draws: vec![DrawAddress::default()],
        commit: prefill_commit,
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// Builds deterministic host [`Columns`] for a `DECODE_GREEDY` batch of `(slot, position)` rows
/// using the column-major `[COMMIT_FIELDS, rows]` commit layout expected by `columns::fill`.
fn build_decode_columns(
    entries: &[(u32, u32)],
    page_size: u32,
    max_kv_len: u32,
    decode_fn: Cow<'static, str>,
) -> Columns {
    let n = entries.len();
    let mut calls = Vec::with_capacity(n);
    let mut positions = Vec::with_capacity(n);
    let mut seq_lens = Vec::with_capacity(n);
    let mut query_offsets = Vec::with_capacity(n + 1);
    let mut logits_rows = Vec::with_capacity(n);
    let mut slots = Vec::with_capacity(n);
    // Column-major `[COMMIT_FIELDS, n]`: cell `(field, row)` lives at `field * n + row`.
    let mut decode_commit = vec![0_i64; COMMIT_FIELDS * n];

    query_offsets.push(0);
    for (row, &(slot, pos)) in entries.iter().enumerate() {
        calls.push(Row {
            slot,
            function: decode_fn.clone(),
            cache_group: 0,
            rows: (row as u32)..(row as u32 + 1),
        });
        positions.push(pos as i32);
        seq_lens.push((pos + 1) as i32);
        query_offsets.push((row + 1) as i32);
        logits_rows.push(row as i32);
        slots.push(slot as i32);

        decode_commit[commit::column::SLOT * n + row] = i64::from(slot);
        decode_commit[commit::column::MODE * n + row] = commit::mode::DECODE;
        decode_commit[commit::column::TASK * n + row] = row as i64;
        decode_commit[commit::column::CACHE_LENGTH * n + row] = 0;
        decode_commit[commit::column::LOGICAL * n + row] = 0;
        decode_commit[commit::column::SAMPLING * n + row] = 0;
        decode_commit[commit::column::VISIBLE * n + row] = 0;
        decode_commit[commit::column::PENALTIES * n + row] = 0;
    }

    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens,
            query_offsets,
            logits_rows,
        },
        input_ids: vec![1; n],
        slots,
        parameters: vec![0.0_f32; PARAMETER_COLUMNS as usize * n],
        draws: vec![DrawAddress::default(); n],
        commit: decode_commit,
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// Runs every step of [`ProbePlan`] continuously on one rank and extracts per-step `(chosen,
/// logits)` to host memory when the rank produces logits (`None` for ranks that participate only
/// in collectives, still synchronizing and checking sticky CUDA errors).
///
/// When `baseline` is `Some`, if a step's greedy token differs from `baseline` (e.g., due to a
/// harmless bf16 near-tie), this function overwrites `Slots::future()[slot - 1, 0]` with the
/// baseline token before the next step so subsequent steps evaluate the exact same input token
/// stream while preserving the candidate's own accumulated KV cache.
fn run_probe_suite(
    runner: &mut StepRunner,
    cache: &Arc<Mutex<KvCacheMemory>>,
    tables: &BlockTables,
    stream: &Stream,
    kernels: Arc<ops::Generation>,
    plan: &ProbePlan,
    baseline: Option<&RankProbeOutputs>,
) -> Result<Option<RankProbeOutputs>> {
    service::lock(cache).reset_all_units(stream)?;
    let slot_ids: Vec<u32> = (1..=plan.active_slots).collect();
    runner.start_probe_slots(&plan.steps[0].cols, &slot_ids, false)?;

    let mut step_outputs = Vec::with_capacity(plan.steps.len());
    let mut produces_logits = true;

    for (step_idx, step) in plan.steps.iter().enumerate() {
        let bucket = &plan.buckets[step.bucket_idx];
        let rows = bucket.rows as usize;
        let out = {
            let graphs = Forward::graphs(runner);
            graphs.run_shadow_eager(
                runner,
                bucket,
                Arc::clone(&kernels),
                |block| runner.probe_inputs(bucket, &step.cols, tables, block),
                |stream| match runner.shadow_forward(bucket)? {
                    Some((chosen, logits)) => {
                        Ok(Some(read_step_outputs(stream, rows, &chosen, &logits)?))
                    }
                    None => {
                        sync_and_check_sticky(stream)?;
                        Ok(None)
                    }
                },
            )?
        };

        match out {
            Some(step_out) => {
                // Keep candidate input tokens aligned with the baseline trajectory on any
                // greedy near-tie flip so subsequent steps compare apples-to-apples logits
                // without masking KV-cache or numerical defects.
                if let Some(base_step) = baseline.and_then(|b| b.steps.get(step_idx)) {
                    for (row, (&slot_i32, &base_tok)) in step
                        .cols
                        .slots
                        .iter()
                        .zip(&base_step.chosen)
                        .enumerate()
                    {
                        if step_out.chosen.get(row).copied() != Some(base_tok)
                            && let Ok(slot) = u32::try_from(slot_i32)
                        {
                            runner.set_probe_future(slot, base_tok)?;
                        }
                    }
                }
                step_outputs.push(step_out);
            }
            None => {
                produces_logits = false;
            }
        }
    }

    Ok(if produces_logits && !step_outputs.is_empty() {
        Some(RankProbeOutputs {
            steps: step_outputs,
        })
    } else {
        None
    })
}

fn sync_and_check_sticky(stream: &Stream) -> crate::error::Result<()> {
    stream.synchronize()?;
    if let Some(sticky) = platform::PrimaryContext::retain(stream.device())?.sticky_error()? {
        return Err(sticky.into());
    }
    Ok(())
}

/// Copies `chosen` (`[rows]` U32/I32) and `logits` (`[rows, V]` F32/BF16/F16) from GPU to host
/// memory after synchronizing `stream` and checking for sticky CUDA errors.
fn read_step_outputs(
    stream: &Stream,
    rows: usize,
    chosen: &Tensor,
    logits: &Tensor,
) -> crate::error::Result<StepProbeOutput> {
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

    let mut chosen_host = vec![0_u8; chosen_bytes.max(rows * 4)];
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
    sync_and_check_sticky(stream)?;

    let tokens: Vec<u32> = chosen_host
        .chunks_exact(4)
        .take(rows)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let floats = decode_logits_f32(logits_c.dtype(), &logits_host)?;
    Ok(StepProbeOutput {
        rows,
        chosen: tokens,
        logits: floats,
    })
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

/// Computes `max |cand - ref| / max |ref|` matching `ops::comparison::Comparison::relative`,
/// strictly rejecting any non-finite (`NaN` / `±Inf`) reference or candidate element.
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
        if !r.is_finite() || !c.is_finite() {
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

fn first_agreement<'a>(
    mut iter: impl Iterator<Item = &'a RankProbeOutputs>,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let Some(outputs) = iter.next() else {
        return (Vec::new(), Vec::new());
    };
    let mut chosen = Vec::new();
    let mut candidates = Vec::new();
    for step in &outputs.steps {
        chosen.extend_from_slice(&step.chosen);
        let rows = step.rows.max(1);
        let vocab = step.logits.len() / rows;
        if vocab > 0 {
            for row in 0..rows {
                let slice = &step.logits[row * vocab..(row + 1) * vocab];
                candidates.push(top_k_tokens(slice, AGREEMENT_TOP_K));
            }
        }
    }
    (chosen, candidates)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::pool::CacheLayout;
    use proto::request::PrefixCacheDtype;

    #[test]
    fn probe_plan_builds_full_multi_shape_suite_with_batch_decode() {
        let plan = ProbePlan::build(
            1_048_576,
            64,
            129_280,
            Cow::Borrowed("prefill"),
            Cow::Borrowed("decode"),
            true,
        );
        assert_eq!(plan.active_slots, 2);
        assert_eq!(plan.prefill_tokens, 128);
        assert_eq!(plan.pages_per_slot, 4);
        assert_eq!(plan.buckets.len(), 4);
        // 1 (chunk1) + 1 (chunk2) + 16 (decode bs1) + 1 (prefill slot2) + 4 (decode bs2) = 23.
        assert_eq!(plan.steps.len(), 23);

        // Chunked prefill continuation crosses sliding_window=128 with cache_len=128.
        let chunk2 = &plan.steps[1];
        assert_eq!(chunk2.cols.rows.positions[0], 128);
        assert_eq!(*chunk2.cols.rows.positions.last().unwrap(), 191);
        assert_eq!(chunk2.cols.rows.seq_lens, vec![192]);

        // Decode BS=2 uses column-major [COMMIT_FIELDS, 2] and heterogeneous seq_lens.
        let bs2_first = &plan.steps[19];
        assert_eq!(bs2_first.cols.slots, vec![1, 2]);
        assert_eq!(bs2_first.cols.rows.positions, vec![208, 64]);
        assert_eq!(bs2_first.cols.rows.seq_lens, vec![209, 65]);
        assert_eq!(bs2_first.cols.commit.len(), COMMIT_FIELDS * 2);
        assert_eq!(bs2_first.cols.commit[commit::column::SLOT * 2], 1);
        assert_eq!(bs2_first.cols.commit[commit::column::SLOT * 2 + 1], 2);
        assert_eq!(bs2_first.cols.commit[commit::column::TASK * 2], 0);
        assert_eq!(bs2_first.cols.commit[commit::column::TASK * 2 + 1], 1);
    }

    #[test]
    fn probe_plan_scales_down_for_small_context_models() {
        let plan = ProbePlan::build(
            16,
            16,
            1024,
            Cow::Borrowed("prefill"),
            Cow::Borrowed("decode"),
            true,
        );
        assert_eq!(plan.active_slots, 1);
        assert_eq!(plan.prefill_tokens, 8);
        assert_eq!(plan.buckets.len(), 2);
        assert_eq!(plan.steps.len(), 9);
        assert_eq!(plan.steps.last().unwrap().cols.rows.seq_lens, vec![16]);
    }

    #[test]
    fn probe_block_tables_interleave_non_contiguous_pages_across_slots() {
        let layout = CacheLayout::dense(64, 4, 2, 128, PrefixCacheDtype::BFloat16);
        let tables = setup_probe_block_tables(&layout, 2, 4, 0).unwrap();
        let slot1: Vec<u32> = (0..4).map(|p| tables.run(1, 0, p).unwrap().1).collect();
        let slot2: Vec<u32> = (0..4).map(|p| tables.run(2, 0, p).unwrap().1).collect();
        assert_eq!(slot1, vec![1, 3, 5, 7]);
        assert_eq!(slot2, vec![2, 4, 6, 8]);
    }

    #[test]
    fn relative_diff_rejects_any_non_finite_logits() {
        assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::NAN]).is_nan());
        assert!(relative_diff(&[1.0, 2.0], &[1.0, f32::INFINITY]).is_nan());
        assert!(relative_diff(&[f32::INFINITY], &[f32::INFINITY]).is_nan());
        assert!(relative_diff(&[1.0, 2.0], &[1.0, 2.0]) == 0.0);
    }

    #[test]
    fn parse_proc_maps_nccl_shm_collects_only_live_nccl_shm_entries() {
        let sample = "\
7f0000000000-7f0002100000 rw-s 00000000 00:1a 101 /dev/shm/nccl-KWIvas\n\
7f0002100000-7f0004200000 rw-s 00000000 00:1a 102 /dev/shm/nccl-WlJCFJ (deleted)\n\
7f0004200000-7f0004201000 rw-s 00000000 00:1a 103 /dev/shm/sem.unrelated\n\
7f0004201000-7f0004202000 rw-p 00000000 00:00 0\n\
7f0004202000-7f0006302000 rw-s 00000000 00:1a 104 /dev/shm/nccl-OGxOIN\n\
7f0006302000-7f0006402000 r--p 00000000 08:01 105 /tmp/nccl-not-shm\n";
        let got = parse_proc_maps_nccl_shm(sample);
        assert_eq!(
            got,
            BTreeSet::from([
                PathBuf::from("/dev/shm/nccl-KWIvas"),
                PathBuf::from("/dev/shm/nccl-OGxOIN"),
            ])
        );
    }
}
