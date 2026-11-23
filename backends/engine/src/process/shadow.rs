//! Warm resident shadow sandbox for isolated pre-load candidate verification.
//!
//! Spawns one lightweight child process asynchronously once the serving engine enters
//! [`Lifecycle::Serving`]. The child reuses the engine's exact rank bootstrap pipeline
//! (`ranks::load_ranks(..., Backing::Shadow)` + `ranks::open_shadow_ranks` +
//! `StepRunner::profile_shadow_model`/`remodel_shadow`), substituting only orthogonal resource
//! policies: zero-copy read-only weights (`WeightStore::new_readonly`, `0 B` extra weight HBM),
//! tiny private local KV (`LocalStorage`, `slots = 2`), a single local eager scratch buffer
//! (`Storage::linear`), two deterministic probe buckets (`prefill(min(64, max_model_len))` and
//! `decode(1)`), and **no CUDA graphs**. Every parallel topology the engine supports (TP, PP,
//! EP/expert union, DP, SP, NVLS multicast, multimodal) works identically with zero duplicated
//! bootstrap logic.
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
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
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
        }) => Ok((init_ms, ranks, prefill_tokens)),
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
    })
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

/// Per-rank host probe outputs cached from a 2-step (`prefill` + `decode`) eager forward.
#[derive(Clone)]
struct RankProbeOutputs {
    prefill_chosen: u32,
    prefill_logits: Vec<f32>,
    decode_chosen: u32,
    decode_logits: Vec<f32>,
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
            Err(_) => return Ok(()),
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
    prefill_bucket: Bucket,
    decode_bucket: Bucket,
    prefill_cols: Columns,
    decode_cols: Columns,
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
        let prefill_tokens = launch
            .engine_config
            .model
            .max_model_len
            .min(PROBE_PREFILL_TOKENS)
            .max(1);
        let prefill_bucket = Bucket::step(prefill_fn, StepMode::PREFILL_GREEDY, 1, prefill_tokens);
        let decode_bucket = Bucket::step(decode_fn, StepMode::DECODE_GREEDY, 1, 1);

        // Preserve any expert-union join bucket alongside the 2 deterministic probe buckets.
        let mut bucket_list = vec![prefill_bucket.clone(), decode_bucket.clone()];
        for b in base_runner.buckets().iter() {
            if b.is_expert_join() {
                bucket_list.push(b.clone());
            }
        }
        let shadow_buckets = Buckets::new(bucket_list);

        let model_runners: Vec<ModelRunner> = base_runner
            .ranks()?
            .into_iter()
            .map(|mr| mr.with_slots(2).with_buckets(shadow_buckets.clone()))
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
        let max_kv_len = launch.engine_config.model.max_model_len;
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let (prefill_cols, decode_cols) = build_probe_columns(
            prefill_tokens,
            vocabulary,
            page_size,
            max_kv_len,
            prefill_bucket.function.clone(),
            decode_bucket.function.clone(),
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
            let pages_needed = (prefill_tokens + 1)
                .div_ceil(rank.model_runner.page_tokens())
                .max(2);
            let mut tables = setup_probe_block_tables(&layout, pages_needed, state_blocks_count)?;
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
        let baselines = run_probe_all(
            &mut ranks,
            None,
            &prefill_bucket,
            &decode_bucket,
            &prefill_cols,
            &decode_cols,
        )?;
        for (rank, baseline) in ranks.iter_mut().zip(baselines) {
            rank.baseline = baseline;
        }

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
                let (b_chosen, b_cands) = first_agreement(self.ranks.iter().filter_map(|r| r.baseline.as_ref()));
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
            let probe_buckets = [self.prefill_bucket.clone(), self.decode_bucket.clone()];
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
                    .profile_shadow_model(&meta, &unserved, &probe_buckets)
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
        let outputs_per_rank = run_probe_all(
            &mut self.ranks,
            Some(&mut prepared),
            &self.prefill_bucket,
            &self.decode_bucket,
            &self.prefill_cols,
            &self.decode_cols,
        )
        .map_err(|e| FailedVerify::poisoned(format!("{e:#}")))?;
        let forward_ms = forward_started.elapsed().as_millis() as u64;

        // Compute end-to-end max relative logits difference across ALL logits-producing ranks.
        let mut max_relative_diff = 0.0_f64;
        for (rank, outputs) in self.ranks.iter().zip(&outputs_per_rank) {
            if let (Some(base), Some(cand)) = (&rank.baseline, outputs) {
                let d_prefill = relative_diff(&base.prefill_logits, &cand.prefill_logits);
                let d_decode = relative_diff(&base.decode_logits, &cand.decode_logits);
                max_relative_diff = combine_diff(max_relative_diff, d_prefill);
                max_relative_diff = combine_diff(max_relative_diff, d_decode);
            }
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
    /// changed operator diverged when end-to-end logits exceeded tolerance.
    fn run_diagnostic(&mut self, prepared: &[PreparedCandidate]) -> Result<Option<String>> {
        if prepared.iter().all(|p| p.changed_paths.is_empty())
            || prepared.iter().any(|p| p.replacement.is_some())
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

/// Runs the 2-step continuous eager probe concurrently across every rank in `ranks` (using
/// `prepared`'s candidate kernels/runners when `Some`, or each rank's baseline when `None`).
fn run_probe_all(
    ranks: &mut [ShadowRank],
    mut prepared: Option<&mut [PreparedCandidate]>,
    prefill_bucket: &Bucket,
    decode_bucket: &Bucket,
    prefill_cols: &Columns,
    decode_cols: &Columns,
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
            }
            None => {
                for rank in ranks.iter_mut() {
                    let kernels = Arc::clone(&rank.kernels);
                    let handle = scope.spawn(move || -> Result<Option<RankProbeOutputs>> {
                        run_two_step_probe(
                            &mut rank.runner,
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
/// extracts `(chosen, logits)` to host memory when the rank produces logits (`None` for ranks that
/// participate only in collectives, still synchronizing and checking sticky CUDA errors).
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
) -> Result<Option<RankProbeOutputs>> {
    service::lock(cache).reset_all_units(stream)?;
    runner.start_probe_slot(prefill_cols, false)?;

    let prefill = {
        let graphs = Forward::graphs(runner);
        graphs.run_shadow_eager(
            runner,
            prefill_bucket,
            Arc::clone(&kernels),
            |block| runner.probe_inputs(prefill_bucket, prefill_cols, tables, block),
            |stream| match runner.shadow_forward(prefill_bucket)? {
                Some((chosen, logits)) => Ok(Some(read_step_outputs(stream, &chosen, &logits)?)),
                None => {
                    sync_and_check_sticky(stream)?;
                    Ok(None)
                }
            },
        )?
    };

    let decode = {
        let graphs = Forward::graphs(runner);
        graphs.run_shadow_eager(
            runner,
            decode_bucket,
            kernels,
            |block| runner.probe_inputs(decode_bucket, decode_cols, tables, block),
            |stream| match runner.shadow_forward(decode_bucket)? {
                Some((chosen, logits)) => Ok(Some(read_step_outputs(stream, &chosen, &logits)?)),
                None => {
                    sync_and_check_sticky(stream)?;
                    Ok(None)
                }
            },
        )?
    };

    Ok(match (prefill, decode) {
        (Some((prefill_chosen, prefill_logits)), Some((decode_chosen, decode_logits))) => {
            Some(RankProbeOutputs {
                prefill_chosen,
                prefill_logits,
                decode_chosen,
                decode_logits,
            })
        }
        _ => None,
    })
}

fn sync_and_check_sticky(stream: &Stream) -> crate::error::Result<()> {
    stream.synchronize()?;
    if let Some(sticky) = platform::PrimaryContext::retain(stream.device())?.sticky_error()? {
        return Err(sticky.into());
    }
    Ok(())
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
    sync_and_check_sticky(stream)?;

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

fn first_agreement<'a>(
    mut iter: impl Iterator<Item = &'a RankProbeOutputs>,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    match iter.next() {
        Some(outputs) => (
            vec![outputs.prefill_chosen, outputs.decode_chosen],
            vec![
                top_k_tokens(&outputs.prefill_logits, AGREEMENT_TOP_K),
                top_k_tokens(&outputs.decode_logits, AGREEMENT_TOP_K),
            ],
        ),
        None => (Vec::new(), Vec::new()),
    }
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
