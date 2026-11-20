//! Compile jobs: what compiles a module the cache's roots lack, outside the process that asks.
//!
//! Each compilation is a process of its own, the compile environment's interpreter running the
//! compile driver ([`crate::Environment::compile`]) in a workspace that holds the source's files,
//! so a compiler's crash, its memory and its time are never the serving engine's. The jobs of a
//! host are bounded twice:
//!
//! - **in parallelism**: a job runs only while it holds one of the host's `max_jobs` slots, a
//!   lock file of the host's job directory (`flock`), so every process of the host that compiles
//!   (the engines of every deployment, a prebuild) shares one bound;
//! - **in memory**: a job starts only when the host's available memory, less the reserve the
//!   host keeps for serving (`host_reserve`), holds the peak one job of its toolchain reserves
//!   (`peak_memory`), so compilation never exhausts the host.
//!
//! The bounds are the deployment's options of the cache (`compile_config`,
//! [`proto::config::CompileConfig`]).
//!
//! A key is compiled once whichever process asks first ([`crate::Cache::hold`]), and the module
//! is published atomically into the writable root ([`crate::Cache::publish`]).

use std::borrow::Cow;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use proto::config::{CompileConfig, PeakMemory};
use serde::Serialize;

use crate::cache::{Cache, Record};
use crate::environment::{Environment, Toolchain};
use crate::key::{Build, Key};
use crate::source::{File as SourceFile, Kind, OwnedConstant, OwnedSource, Source, Value};
use crate::target::Target;
use crate::{Error, Result};

/// How long a job waits on the slot gate before re-probing cross-process locks or host memory.
const WAIT: Duration = Duration::from_millis(200);

/// Intra-process wakeup gate for compile job slots: releasing a slot increments `generation` and
/// wakes every waiting worker thread immediately, while bounded timeouts still re-probe cross-
/// process `flock` files and OS `MemAvailable` changes.
struct SlotGate {
    generation: Mutex<u64>,
    ready: Condvar,
}

impl SlotGate {
    fn new() -> Self {
        Self {
            generation: Mutex::new(0),
            ready: Condvar::new(),
        }
    }

    fn generation(&self) -> u64 {
        *self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn notify(&self) {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        self.ready.notify_all();
    }

    fn wait_since(&self, seen: u64, timeout: Duration) {
        let guard = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = self
            .ready
            .wait_timeout_while(guard, timeout, |current| *current == seen);
    }
}

/// Held host job slot: unlocks its `flock` file on drop and notifies intra-process waiters.
struct SlotGuard<'a> {
    file: Option<File>,
    gate: &'a SlotGate,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        // Release the OS file lock before notifying waiters so the next thread acquires it
        // immediately without an extra round-trip.
        drop(self.file.take());
        self.gate.notify();
    }
}

/// The reservation of one compile job of toolchain `kind` under `peak_memory`.
const fn peak(peak_memory: &PeakMemory, kind: Kind) -> u64 {
    match kind {
        Kind::Triton => peak_memory.triton,
        Kind::CuteDsl => peak_memory.cute_dsl,
        Kind::Nvcc => peak_memory.cuda,
    }
}

/// One module to compile: its key and what it is compiled from.
#[derive(Clone, Debug)]
pub struct Request {
    pub key: Key,
    pub source: OwnedSource,
    pub constants: Vec<OwnedConstant>,
}

impl Request {
    /// Builds a compile request from any borrowed or owned source and constant list without
    /// leaking `'static` memory.
    pub fn new<S, F>(key: Key, source: &Source<S, F>, constants: &[(S, Value)]) -> Self
    where
        S: Clone + Into<Cow<'static, str>>,
        F: AsRef<[SourceFile<S>]>,
    {
        Self {
            key,
            source: source.to_owned_source(),
            constants: constants
                .iter()
                .map(|(name, value)| (name.clone().into(), value.clone()))
                .collect(),
        }
    }
}

/// The compile request a job reads on its standard input
/// (`uniserve_compile.request.Request`).
#[derive(Serialize)]
struct Job<'a> {
    kind: &'static str,
    key: &'a str,
    module: &'a str,
    kernel: Option<&'a str>,
    fields: serde_json::Map<String, serde_json::Value>,
    package: &'a Path,
    output: &'a Path,
    target: serde_json::Value,
    jobs: usize,
    cache: &'a Path,
    toolchain: &'a Toolchain,
}

/// A host's compile jobs for one GPU: the cache they publish into, the environment they compile
/// with, and the bounds they run under.
pub struct Jobs {
    cache: Cache,
    /// The environment and its description, or why the host has none.
    environment: Result<(Environment, Toolchain)>,
    /// The jobs the host runs at once, and the compiler processes each job may run.
    max_jobs: usize,
    /// The host memory in bytes the jobs leave free.
    host_reserve: u64,
    /// The memory one job of each toolchain reserves.
    peak_memory: PeakMemory,
    /// The host's directory of job slots, on a file system of this host alone: every process of
    /// the host that compiles shares the slots it holds.
    slots: PathBuf,
    /// Wakeup gate signaled whenever a compile job in this process releases a host slot.
    gate: SlotGate,
    /// The cache of pinned third-party sources a build module fetches into.
    pins: PathBuf,
    target: Target,
    build: Build,
}

impl Jobs {
    /// The jobs that compile for `target` on a device of model `device`, with the compile
    /// environment of the source tree `source` (none without one), publishing into `cache`,
    /// bounded by `config`'s `max_jobs`, `host_reserve` and `peak_memory` over the host's job
    /// slots in `slots`, and fetching pinned sources into `pins`.
    ///
    /// Keys are computed against the environment's toolchain identity, or, on a host without an
    /// environment, against the identity a read-only root of `cache` records, so a host without
    /// a toolchain finds what a release shipped.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] when the host has neither an environment nor a read-only root that
    /// records a toolchain: no key could ever be found.
    pub fn new(
        cache: Cache,
        source: Option<&Path>,
        config: &CompileConfig,
        slots: PathBuf,
        pins: PathBuf,
        target: Target,
        device: String,
    ) -> Result<Self> {
        let environment = match source {
            Some(source) => Environment::sync(source).and_then(|environment| {
                environment
                    .describe()
                    .map(|toolchain| (environment, toolchain))
            }),
            None => Err(Error::Toolchain {
                kind: None,
                message: "no source tree names a compile environment".to_owned(),
            }),
        };

        let toolchain = match (&environment, cache.toolchain()) {
            (Ok((_, toolchain)), _) => toolchain.identity().to_owned(),
            (Err(_), Some(recorded)) => recorded,
            (Err(error), None) => {
                return Err(Error::Toolchain {
                    kind: None,
                    message: format!(
                        "{error}, and no read-only root of the cache records the toolchain its \
                         modules were compiled with"
                    ),
                });
            }
        };
        if let Ok((_, described)) = &environment {
            cache.record_toolchain(described.identity())?;
        }

        let build = Build {
            toolchain,
            target: target.as_str().to_owned(),
            device,
        };
        std::fs::create_dir_all(&slots).map_err(|error| Error::io(&slots, error))?;
        Ok(Self {
            cache,
            environment,
            max_jobs: config.max_jobs.get(),
            host_reserve: config.host_reserve,
            peak_memory: config.peak_memory,
            slots,
            gate: SlotGate::new(),
            pins,
            target,
            build,
        })
    }

    /// What every key of these jobs is computed against.
    pub fn build(&self) -> &Build {
        &self.build
    }

    /// The cache the jobs publish into.
    pub fn cache(&self) -> &Cache {
        &self.cache
    }

    /// The key of `source` compiled with `constants` here.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name.
    pub fn key<S: AsRef<str>, F: AsRef<[SourceFile<S>]>>(
        &self,
        source: &Source<S, F>,
        constants: &[(S, Value)],
    ) -> Result<Key> {
        Key::new(source, constants, &self.build)
    }

    /// The directory of each requested module, in the order of `requests`: the one a root holds,
    /// or the one a compile job publishes. The jobs run at most `max_jobs` at once in this
    /// process, and each holds one of the host's slots while it runs.
    ///
    /// # Errors
    ///
    /// The first failed request's error: a source the host has no toolchain for, a job that
    /// fails (with its log), or a file that cannot be written.
    pub fn ensure(&self, requests: &[Request]) -> Result<Vec<PathBuf>> {
        let next = Mutex::new(0_usize);
        let found: Mutex<Vec<Option<Result<PathBuf>>>> =
            Mutex::new((0..requests.len()).map(|_| None).collect());

        std::thread::scope(|scope| {
            for _ in 0..self.max_jobs.clamp(1, requests.len().max(1)) {
                scope.spawn(|| {
                    loop {
                        let index = {
                            let mut next = next
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let index = *next;
                            *next += 1;
                            index
                        };
                        let Some(request) = requests.get(index) else {
                            break;
                        };
                        let result = self.one(request);
                        found
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)[index] =
                            Some(result);
                    }
                });
            }
        });

        found
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|| Err(Error::Constants("a request was not run".to_owned())))
            })
            .collect()
    }

    /// The module of one request: found, or compiled by a job once this process holds its key.
    fn one(&self, request: &Request) -> Result<PathBuf> {
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        let (environment, toolchain) = self.environment.as_ref().map_err(|error| {
            Error::Toolchain {
                kind: Some(request.source.kind()),
                message: format!(
                    "{} ({}) is in no root of the cache, and this host compiles nothing: {error}",
                    request.source.name(),
                    request.key
                ),
            }
        })?;
        toolchain.require(request.source.kind())?;

        let _held = self.cache.hold(&request.key)?;
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        let _slot = self.slot(request.source.kind())?;
        let staged = self.cache.stage(&request.key)?;
        let workspace = staged.with_extension("work");
        let compiled = self.run(environment, toolchain, request, &workspace, &staged);
        let _ = std::fs::remove_dir_all(&workspace);
        if let Err(error) = compiled {
            let _ = std::fs::remove_dir_all(&staged);
            return Err(error);
        }

        let record = Record {
            source: format!("{} {}", request.source.kind(), request.source.name()),
            constants: constants(&request.constants),
            target: self.build.target.clone(),
            device: self.build.device.clone(),
            toolchain: self.build.toolchain.clone(),
        };
        self.cache.publish(&request.key, &staged, &record)
    }

    /// Runs one compile job: the source's files written into `workspace`, the driver run there
    /// with the request on its standard input and its output in the log.
    fn run(
        &self,
        environment: &Environment,
        toolchain: &Toolchain,
        request: &Request,
        workspace: &Path,
        output: &Path,
    ) -> Result<()> {
        if workspace.exists() {
            std::fs::remove_dir_all(workspace).map_err(|error| Error::io(workspace, error))?;
        }
        for file in request.source.files() {
            let path = workspace.join(file.path.as_ref());
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|error| Error::io(parent, error))?;
            }
            std::fs::write(&path, file.text.as_ref()).map_err(|error| Error::io(&path, error))?;
        }
        std::fs::create_dir_all(workspace).map_err(|error| Error::io(workspace, error))?;

        #[expect(
            clippy::expect_used,
            reason = "a target's facts are plain fields that always serialize"
        )]
        let facts = serde_json::to_value(self.target.facts()).expect("a target's facts serialize");
        let mut target = serde_json::Map::new();
        target.insert("name".to_owned(), self.target.as_str().into());
        if let serde_json::Value::Object(facts) = facts {
            target.extend(facts);
        }
        let job = Job {
            kind: request.source.kind().name(),
            key: request.key.as_str(),
            module: request.source.module(),
            kernel: request.source.kernel(),
            fields: match constants(&request.constants) {
                serde_json::Value::Object(fields) => fields,
                _ => serde_json::Map::new(),
            },
            package: workspace,
            output,
            target: serde_json::Value::Object(target),
            jobs: self.max_jobs,
            cache: &self.pins,
            toolchain,
        };
        #[expect(
            clippy::expect_used,
            reason = "a request of strings, paths and JSON values always serializes"
        )]
        let input = serde_json::to_vec(&job).expect("a compile request serializes");

        let log_path = self.cache.log(&request.key);
        let log = File::create(&log_path).map_err(|error| Error::io(&log_path, error))?;
        let errors = log
            .try_clone()
            .map_err(|error| Error::io(&log_path, error))?;
        let mut command = environment.compile();
        command
            .current_dir(workspace)
            .stdin(Stdio::piped())
            .stdout(log)
            .stderr(errors);
        let mut child = command.spawn().map_err(|error| Error::Job {
            key: request.key.to_string(),
            name: request.source.name(),
            log: format!("the compile environment's interpreter cannot be run: {error}"),
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(&input)
                .map_err(|error| Error::io(&log_path, error))?;
        }
        let status = child.wait().map_err(|error| Error::io(&log_path, error))?;
        if status.success() {
            return Ok(());
        }

        let text = std::fs::read_to_string(&log_path).unwrap_or_default();
        let tail: String = text
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        Err(Error::Job {
            key: request.key.to_string(),
            name: request.source.name(),
            log: format!("{status}; {}:\n{tail}", log_path.display()),
        })
    }

    /// One of the host's job slots, held until the returned guard drops, taken once the host's
    /// memory holds one job of `kind` beside its reserve. When `/proc/meminfo` cannot be read,
    /// fails closed by serializing compilations to slot 0 (single-job mode) rather than assuming
    /// unbounded memory.
    fn slot(&self, kind: Kind) -> Result<SlotGuard<'_>> {
        let needed = self
            .host_reserve
            .saturating_add(peak(&self.peak_memory, kind));
        acquire_slot(
            &self.slots,
            self.max_jobs,
            needed,
            &self.gate,
            WAIT,
            available_memory,
        )
    }
}

/// Acquires a bounded host compile slot from `slots`, gating concurrency on `read_memory` and
/// waking via `gate` whenever an in-process job releases its slot.
fn acquire_slot<'a>(
    slots: &Path,
    max_jobs: usize,
    needed: u64,
    gate: &'a SlotGate,
    wait: Duration,
    mut read_memory: impl FnMut() -> Option<u64>,
) -> Result<SlotGuard<'a>> {
    loop {
        let seen = gate.generation();
        let available = read_memory();
        // Fail closed when host memory cannot be measured: serialize all compilations through
        // slot 0 rather than admitting parallel jobs with an unknown memory floor.
        let limit = match available {
            Some(_) => max_jobs.max(1),
            None => 1,
        };

        for index in 0..limit {
            let path = slots.join(format!("{index}.lock"));
            let file = File::create(&path).map_err(|error| Error::io(&path, error))?;
            if file.try_lock().is_err() {
                continue;
            }
            let permitted = match available {
                Some(bytes) => bytes >= needed,
                None => index == 0,
            };
            if permitted {
                return Ok(SlotGuard {
                    file: Some(file),
                    gate,
                });
            }
            drop(file);
            break;
        }
        gate.wait_since(seen, wait);
    }
}

/// The constants as the compile request states them: an object by name.
fn constants(constants: &[OwnedConstant]) -> serde_json::Value {
    let mut fields = serde_json::Map::new();
    for (name, value) in constants {
        fields.insert(
            name.as_ref().to_owned(),
            serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
        );
    }
    serde_json::Value::Object(fields)
}

/// The host memory available to new work without swapping, in bytes: the kernel's
/// `MemAvailable` estimate.
fn available_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kilobytes: u64 = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kilobytes * 1024)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::{SlotGate, acquire_slot};

    #[test]
    fn unreadable_meminfo_serializes_to_single_job() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let path = dir.path().to_path_buf();
                let gate = Arc::clone(&gate);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                scope.spawn(move || {
                    let _guard =
                        acquire_slot(&path, 4, 1 << 30, &gate, Duration::from_secs(5), || None)
                            .unwrap();
                    let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(15));
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });

        assert_eq!(peak.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn slot_release_wakes_waiter_via_condvar() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let held = acquire_slot(dir.path(), 1, 1024, &gate, Duration::from_secs(5), || {
            Some(1024 * 1024)
        })
        .unwrap();

        let started = Arc::new(AtomicU64::new(0));
        let path = dir.path().to_path_buf();
        let waiter_gate = Arc::clone(&gate);
        let waiter_started = Arc::clone(&started);
        let handle = std::thread::spawn(move || {
            waiter_started.store(1, Ordering::Release);
            let began = Instant::now();
            let _guard = acquire_slot(&path, 1, 1024, &waiter_gate, Duration::from_secs(5), || {
                Some(1024 * 1024)
            })
            .unwrap();
            began.elapsed()
        });

        while started.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        let dropped_at = Instant::now();
        drop(held);

        let total = handle.join().unwrap();
        let wake_delay = dropped_at.elapsed();
        assert!(
            total < Duration::from_secs(1) && wake_delay < Duration::from_secs(1),
            "expected immediate condvar wake, waited {total:?} (wake delay {wake_delay:?})"
        );
    }

    #[test]
    fn low_memory_waits_until_memory_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let available = Arc::new(AtomicU64::new(512));

        let path = dir.path().to_path_buf();
        let waiter_gate = Arc::clone(&gate);
        let waiter_mem = Arc::clone(&available);
        let handle = std::thread::spawn(move || {
            let _guard = acquire_slot(&path, 2, 1024, &waiter_gate, Duration::from_secs(5), || {
                Some(waiter_mem.load(Ordering::Acquire))
            })
            .unwrap();
            waiter_mem.load(Ordering::Acquire)
        });

        std::thread::sleep(Duration::from_millis(20));
        available.store(2048, Ordering::Release);
        gate.notify();

        let observed = handle.join().unwrap();
        assert_eq!(observed, 2048);
    }
}
