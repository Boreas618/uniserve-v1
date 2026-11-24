//! Engine launch configuration and checkpoint resolution.
//!
//! A configuration's checkpoints are resolved once per revision ([`resolve_checkpoints`]): the
//! model, its adapter and the base release a pipeline export continues, each to its local
//! directory and the lock of the source it was read from ([`proto::checkpoint::Locks`]), and the
//! model's format by the root file it is classified by ([`proto::checkpoint::RootFile`], the rule
//! its engines open it by). The revision records the locks, and a revision started again
//! resolves them rather than the references its package states, so it serves the weights it
//! was resolved to. The configuration-to-launch helpers ([`prepare_engine`]) consume a
//! resolution and read nothing remote, shared by the leader's start and update paths,
//! independent of live replicas. The daemon itself links no Hugging Face Hub
//! client, HTTP client, tokenizer, or model processor: checkpoint resolution
//! and downloads run in the `evoserve-download` subprocess over a typed [`service::Connection`]
//! socketpair, and model request/output processing runs in engine-hosted packages
//! (`packages/processors`).
//!
//! A resolution may download for a long time. The child reports every second that it is still
//! resolving, so the daemon bounds its wait by the child's silence ([`DOWNLOAD_SILENCE`]) rather
//! than by the transfer, and a wait that is cancelled or outlasts that silence ends the child
//! (killed and reaped) before it reports the resolution failed. [`resolve_checkpoints`] runs the
//! downloads on the blocking pool for an async caller and cancels them when its future is
//! dropped.

use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail, ensure};
use proto::checkpoint::{Locks, RootFile};
use service::{Cancellation, Connection, Message};

use crate::config::{Config, ModelKind, Stated};
use crate::engine::client::{Stats, StatsSink};
use crate::observation::record::{self, Recorder};
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

/// Command-line option naming `evoserve-download`'s inherited Unix socketpair descriptor.
const DOWNLOAD_CHANNEL_OPTION: &str = "--channel";

/// Upper bound on one download control frame (paths and file lists only).
const DOWNLOAD_MESSAGE_BYTES: usize = 16 << 20;

/// The longest the daemon waits without any frame from `evoserve-download`, which reports every
/// second while it resolves (`download::protocol::HEARTBEAT`): a child this silent is wedged.
const DOWNLOAD_SILENCE: Duration = Duration::from_secs(60);

/// Typed request sent to `evoserve-download` over [`service::Connection`] (`service::msgpack`),
/// matching `download::protocol::Request` without linking `download` (`hf-hub`) into `daemon`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum DownloadRequest {
    ResolveCheckpoint {
        locator: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        files: Option<Vec<String>>,
        #[serde(default)]
        cache_only: bool,
        #[serde(default)]
        pinned: bool,
    },
}

/// Typed response received from `evoserve-download`, matching `download::protocol::Response`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum DownloadResponse {
    Pong,
    /// The child is still resolving the request.
    Resolving,
    Checkpoint {
        directory: PathBuf,
        #[serde(default)]
        files: Vec<String>,
        /// The locator locked at the commit the resolution read; `None` for a local directory.
        #[serde(default)]
        locked: Option<String>,
    },
    NotFound,
    Error {
        message: String,
    },
}

impl Message for DownloadRequest {
    const MAX_BYTES: usize = DOWNLOAD_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

impl Message for DownloadResponse {
    const MAX_BYTES: usize = DOWNLOAD_MESSAGE_BYTES;

    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode(payload)
    }
}

/// How a locator is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lookup {
    /// Through the child's sources, fetching what the cache lacks.
    Fetched,
    /// As a pinned Hub release (`hf://<owner>/<name>@<revision>[/<folder>]`), fetching what the
    /// cache lacks: the child refuses anything else, a local path included.
    Pinned,
}

/// A checkpoint as its resolution found it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    /// The local directory the engines open.
    pub(crate) directory: PathBuf,
    /// The locator locked at the commit the resolution read (`hf://<owner>/<name>@<commit>
    /// [/<folder>]`); `None` for a directory read in place.
    pub(crate) locked: Option<String>,
}

impl Resolved {
    /// A directory read in place, which no lock names.
    fn local(directory: &Path) -> Self {
        Self {
            directory: directory.to_path_buf(),
            locked: None,
        }
    }
}

/// Supervised handle to a `evoserve-download` child process over a Unix socketpair, lifeline pipe,
/// and `service::exit_reason` memory file.
struct DownloadClient {
    child: Child,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
    /// The longest a call waits without a frame from the child.
    silence: Duration,
}

impl DownloadClient {
    fn spawn() -> anyhow::Result<Self> {
        Self::spawn_at(&download_executable(), DOWNLOAD_SILENCE)
    }

    fn spawn_at(executable: &Path, silence: Duration) -> anyhow::Result<Self> {
        let (ours, theirs) = UnixStream::pair().context("creating evoserve-download socketpair")?;
        let (lifeline_read, lifeline_write) =
            create_lifeline().context("creating evoserve-download lifeline pipe")?;
        let reason = service::exit_reason::create()
            .context("creating evoserve-download exit reason file")?;

        let channel_fd = theirs.as_raw_fd();
        let lifeline_fd = lifeline_read.as_raw_fd();

        let mut command = Command::new(executable);
        command
            .arg(DOWNLOAD_CHANNEL_OPTION)
            .arg(channel_fd.to_string())
            .arg(proto::LIFELINE_OPTION)
            .arg(lifeline_fd.to_string())
            .args(service::logging::arguments())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        service::exit_reason::inherit(&mut command, &reason);

        // SAFETY: runs between fork and exec and only calls async-signal-safe `fcntl` on
        // descriptors held open in this parent across `spawn()`.
        unsafe {
            command.pre_exec(move || {
                for fd in [channel_fd, lifeline_fd] {
                    if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }

        let mut child = command.spawn().with_context(|| {
            format!(
                "spawning {} for checkpoint resolution",
                executable.display()
            )
        })?;
        drop(theirs);
        drop(lifeline_read);

        let connection = match Connection::new(ours) {
            Ok(connection) => connection,
            Err(error) => {
                // The child never gets a channel: end it and reap it rather than leave a zombie.
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("initializing evoserve-download connection");
            }
        };
        Ok(Self {
            child,
            connection,
            lifeline: Some(lifeline_write),
            reason,
            silence,
        })
    }

    /// Resolves `locator` as `lookup` states, waiting while the child reports it is resolving
    /// and at most [`Self::silence`] without a frame; `cancel` ends the wait early.
    ///
    /// A wait that is cancelled or outlasts the silence ends the child (killed and reaped)
    /// before it fails, so the resolution has ended when it reports so.
    fn resolve_checkpoint(
        &mut self,
        locator: &str,
        lookup: Lookup,
        cancel: Option<&Cancellation>,
    ) -> anyhow::Result<Option<Resolved>> {
        let request = DownloadRequest::ResolveCheckpoint {
            locator: locator.to_owned(),
            files: None,
            cache_only: false,
            pinned: lookup == Lookup::Pinned,
        };
        if let Err(error) = self.connection.deliver(&request) {
            return Err(self.transport_error(locator, "sending request", error));
        }
        let mut deadline = Instant::now() + self.silence;
        let response = loop {
            match self.connection.try_recv::<DownloadResponse>() {
                Ok(Some(DownloadResponse::Resolving)) => deadline = Instant::now() + self.silence,
                Ok(Some(response)) => break response,
                Ok(None) => {}
                Err(error) => return Err(self.transport_error(locator, "reading response", error)),
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.end();
                bail!(
                    "evoserve-download sent nothing about `{locator}` for {:?}; it was ended",
                    self.silence
                );
            }
            let cancelled = match cancel {
                Some(cancel) => self.connection.wait_or(cancel.as_fd(), remaining),
                None => self.connection.wait(remaining).map(|()| false),
            }
            .map_err(|error| self.transport_error(locator, "reading response", error))?;
            if cancelled {
                self.end();
                bail!("resolving checkpoint `{locator}` was cancelled");
            }
        };
        match response {
            DownloadResponse::Checkpoint {
                directory, locked, ..
            } => Ok(Some(Resolved { directory, locked })),
            DownloadResponse::NotFound => Ok(None),
            DownloadResponse::Error { message } => {
                bail!("resolving checkpoint `{locator}` failed: {message}");
            }
            other => bail!("unexpected evoserve-download reply `{other:?}` for `{locator}`"),
        }
    }

    /// Kills the child and reaps it: its exit is what proves its resolution ended.
    fn end(&mut self) {
        self.connection.shutdown();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn transport_error(&mut self, locator: &str, action: &str, error: io::Error) -> anyhow::Error {
        let status = self.child.try_wait().ok().flatten();
        let reason = service::exit_reason::read(&self.reason);
        let mut detail = format!("{action} to evoserve-download for `{locator}`: {error}");
        if let Some(status) = status {
            detail.push_str(&format!(" (child exited with {status})"));
        }
        if !reason.is_empty() {
            detail.push_str(&format!(": {reason}"));
        }
        anyhow::anyhow!(detail)
    }
}

impl Drop for DownloadClient {
    fn drop(&mut self) {
        self.connection.shutdown();
        self.lifeline.take();
        if matches!(self.child.try_wait(), Ok(None) | Err(_)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn create_lifeline() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut ends = [0; 2];
    // SAFETY: `pipe2` initializes both pipe descriptors on success.
    if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `pipe2` returned two newly owned descriptors.
    Ok(unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) })
}

fn download_executable() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("evoserve-download")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("evoserve-download"))
}

/// Returns whether `locator` names a checkpoint source handled by `evoserve-download` (an explicit
/// URI such as `hf://...`, `s3://...`, `oss://...`, `file://...`, or a repository identifier
/// containing `/` that is not a bare local filesystem path).
fn is_checkpoint_locator(locator: &str) -> bool {
    if locator.contains("://") {
        return true;
    }
    locator.contains('/')
        && !locator.starts_with('/')
        && !locator.starts_with("./")
        && !locator.starts_with("../")
}

/// The id of scheduler `scheduler` of engine `ordinal` among the deployment's replicas.
pub(crate) fn replica_id(ordinal: usize, scheduler: u32) -> u32 {
    u32::try_from(ordinal)
        .unwrap_or(u32::MAX)
        .saturating_add(scheduler)
}

/// Records what replica `replica`'s engine reports into the deployment's observation store.
pub(crate) fn stats_sink(observer: Arc<Observer>, recorder: Recorder, replica: usize) -> StatsSink {
    let replica = replica as u32;
    Box::new(move |report| match report {
        Stats::Scheduler {
            epoch,
            scheduler,
            stats,
        } => {
            observer.record(epoch, scheduler, &stats);
            let at = record::Scheduler {
                replica: replica_id(replica as usize, scheduler),
                scheduler,
            };
            recorder.scheduler(at, &stats);
        }
        Stats::Memory(devices) => recorder.memory(replica, &devices),
        Stats::RoutingRefusals(refusals) => recorder.routing_refusals(replica, refusals),
    })
}

/// How many requests ended since the daemon started, and how many failed.
pub(crate) fn request_counts() -> (u64, u64) {
    let counts = &record::REQUESTS;
    (
        counts.ended.load(Ordering::Relaxed),
        counts.failed.load(Ordering::Relaxed),
    )
}

/// Every checkpoint a configuration names, resolved once: what a revision serves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Checkpoints {
    /// The model's checkpoint; `None` only for a resolution that read no configuration (a test's).
    pub(crate) model: Option<Resolved>,
    /// The root file the model's checkpoint is classified by, which states its format.
    pub(crate) root: Option<RootFile>,
    /// The weight adapter's checkpoint (`lora`, `lora_dir`).
    pub(crate) adapter: Option<Resolved>,
    /// The base release a pipeline export continues, which its contract pins.
    pub(crate) base: Option<Resolved>,
}

impl Checkpoints {
    /// The lock of each checkpoint that has one: what the revision records.
    pub(crate) fn locks(&self) -> Locks {
        let locked = |resolved: &Option<Resolved>| {
            resolved
                .as_ref()
                .and_then(|resolved| resolved.locked.clone())
        };
        Locks {
            model: locked(&self.model),
            adapter: locked(&self.adapter),
            base: locked(&self.base),
        }
    }

    /// The kind of model the checkpoint's format serves.
    pub(crate) fn kind(&self) -> ModelKind {
        ModelKind::of(self.root)
    }
}

/// Resolves the checkpoint a configuration states as the locator `stated` or the directory
/// `directory`, or, when `lock` names the source an earlier resolution locked it at, that lock:
/// `None` when the configuration states neither.
///
/// # Errors
///
/// A directory that does not exist, a locator that names no directory and no checkpoint source,
/// a lock the cache and the Hub do not hold, and a failed resolution.
fn resolve_one(
    (stated, directory): (Option<&str>, Option<&Path>),
    lock: Option<&str>,
    download: &mut Option<DownloadClient>,
    cancel: Option<&Cancellation>,
) -> anyhow::Result<Option<Resolved>> {
    if let Some(directory) = directory {
        ensure!(
            directory.is_dir(),
            "checkpoint directory {} does not exist",
            directory.display()
        );
        return Ok(Some(Resolved::local(directory)));
    }
    let Some(stated) = stated else {
        return Ok(None);
    };
    let (locator, lookup) = match lock {
        Some(lock) => (lock, Lookup::Pinned),
        None => {
            if Path::new(stated).is_dir() {
                return Ok(Some(Resolved::local(Path::new(stated))));
            }
            ensure!(
                is_checkpoint_locator(stated),
                "`{stated}` names neither a checkpoint directory nor a checkpoint source \
                 (`<owner>/<name>[@<revision>][/<folder>]`, or a URI such as `hf://`)"
            );
            (stated, Lookup::Fetched)
        }
    };
    let client = match download {
        Some(client) => client,
        None => download.insert(DownloadClient::spawn()?),
    };
    let resolved = client
        .resolve_checkpoint(locator, lookup, cancel)?
        .with_context(|| format!("the checkpoint `{locator}` resolved to nothing"))?;
    Ok(Some(resolved))
}

/// The pinned base release (`hf://<owner>/<name>@<revision>`) a layered video pipeline export
/// such as FastH3 OmniRef continues, as its contract (`fastvideo_inference.json`'s
/// `base_model_revision`) states it: `None` for a checkpoint without a contract, or whose
/// contract pins no base.
///
/// The pin is resolved as a Hub release alone: a checkpoint's own metadata never names a local
/// directory the deployment then reads.
///
/// # Errors
///
/// A contract that cannot be read, is not JSON, or states its pin as anything but a string.
fn pipeline_base(directory: &Path) -> anyhow::Result<Option<String>> {
    let path = directory.join("fastvideo_inference.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    };
    let contract: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
    match contract.get("base_model_revision") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(pin)) => Ok(Some(pin.clone())),
        Some(other) => bail!(
            "{} states `base_model_revision` as {other}: state the pinned base release \
             `hf://<owner>/<name>@<revision>`",
            path.display()
        ),
    }
}

/// Resolves every checkpoint `config` names through one `evoserve-download` child (`download`,
/// or one this starts once a checkpoint needs it), fetching what the cache lacks: each through
/// its lock in `locks` when the revision being started recorded one, and otherwise through the
/// reference the configuration states. `cancel` ends the resolution early.
///
/// # Errors
///
/// A configuration that names no model, a checkpoint that does not resolve, a model checkpoint
/// whose root states no format, and a contract that does not read.
fn resolve_through(
    config: &Config,
    locks: &Locks,
    cancel: Option<&Cancellation>,
    mut download: Option<DownloadClient>,
) -> anyhow::Result<Checkpoints> {
    let model = resolve_one(
        (config.model.as_deref(), config.model_dir.as_deref()),
        locks.model.as_deref(),
        &mut download,
        cancel,
    )?
    .context("the configuration names no model: state `model` or `model_dir`")?;
    let root = RootFile::of(&model.directory)
        .with_context(|| format!("reading the format of `{}`", crate::config::model(config)))?;
    let adapter = resolve_one(
        (config.lora.as_deref(), config.lora_dir.as_deref()),
        locks.adapter.as_deref(),
        &mut download,
        cancel,
    )?;

    // A pipeline export may continue a base release its contract pins; the revision's lock of
    // it, when it recorded one, names the commit the pin resolved to.
    let pin = match (root, locks.base.as_deref()) {
        (RootFile::ModularIndex, Some(lock)) => Some(lock.to_owned()),
        (RootFile::ModularIndex, None) => pipeline_base(&model.directory)?,
        (RootFile::Config, _) => None,
    };
    let base = match pin {
        Some(pin) => {
            let client = match &mut download {
                Some(client) => client,
                None => download.insert(DownloadClient::spawn()?),
            };
            let resolved = client
                .resolve_checkpoint(&pin, Lookup::Pinned, cancel)
                .with_context(|| {
                    format!(
                        "resolving pinned base release `{pin}` of {}",
                        model.directory.display()
                    )
                })?
                .with_context(|| format!("the pinned base release `{pin}` resolved to nothing"))?;
            Some(resolved)
        }
        None => None,
    };

    Ok(Checkpoints {
        model: Some(model),
        root: Some(root),
        adapter,
        base,
    })
}

/// How long a change's checkpoints may take to download before the change is refused. The
/// download child reports that it is resolving every second while its transfer stalls, so the
/// silence bound ([`DOWNLOAD_SILENCE`]) does not end a stalled transfer: this bound does, whatever
/// the download's own timeouts miss. It holds no lock meanwhile ([`resolve_checkpoints`]), so it
/// delays only the change that waits on it.
pub(crate) const FETCH_DEADLINE: Duration = Duration::from_secs(4 * 3600);

/// Resolves every checkpoint `config` names, fetching what the local cache lacks, on the blocking
/// pool: each through its lock in `locks` (a revision's record, for a revision started again; empty
/// for a new revision) and otherwise through the reference `config` states. A resolution that has
/// not ended by `deadline` is cancelled and fails.
///
/// Dropping the returned future cancels the resolution: the download child is ended and reaped.
///
/// # Errors
///
/// As [`resolve_through`], and a resolution past `deadline`.
pub(crate) async fn resolve_checkpoints(
    config: &Config,
    locks: &Locks,
    deadline: Duration,
) -> anyhow::Result<Checkpoints> {
    resolve_within(config, locks, deadline, None).await
}

/// [`resolve_checkpoints`] through `download`, the `evoserve-download` child when one runs already.
async fn resolve_within(
    config: &Config,
    locks: &Locks,
    deadline: Duration,
    download: Option<DownloadClient>,
) -> anyhow::Result<Checkpoints> {
    let (cancel, cancellation) =
        service::Cancel::new().context("creating the checkpoint resolution's cancellation")?;
    let (config, locks) = (config.clone(), locks.clone());
    let resolving = tokio::task::spawn_blocking(move || {
        resolve_through(&config, &locks, Some(&cancellation), download)
    });
    let resolved = match tokio::time::timeout(deadline, resolving).await {
        Ok(resolved) => resolved,
        Err(_) => {
            // Cancelling ends the download child, whose resolution then ends with the
            // cancellation; the thread is left to end by itself.
            drop(cancel);
            bail!(
                "the checkpoints did not download within {}s",
                deadline.as_secs()
            );
        }
    };
    // `cancel` lives in this future: dropping the future before the resolution ends cancels it.
    drop(cancel);
    resolved.context("the checkpoint resolution's thread failed")?
}

/// Resolves the deployment's `EngineConfig` from `config` and `stated` over its resolved
/// `checkpoints`, refusing options belonging to the wrong model kind and populating local
/// `config.json` defaults. It reads the resolved directories alone: nothing is resolved or
/// fetched again.
pub(crate) fn prepare_engine(
    config: &Config,
    stated: &Stated,
    checkpoints: &Checkpoints,
) -> anyhow::Result<proto::config::EngineConfig> {
    let kind = checkpoints.kind();
    let label = match kind {
        ModelKind::Chat => "chat",
        ModelKind::Video => "video",
    };
    crate::config::refuse_foreign_options(stated, kind, label)?;

    // A video deployment's requests are probed, encoded and muxed by the media component, which
    // is installed apart from EvoServe (`service::program::MEDIA`): a deployment this host could
    // not serve is refused at its start or update, naming how to install the component, rather
    // than started to fail every request.
    if kind == ModelKind::Video {
        service::program::MEDIA
            .locate()
            .context("this host cannot serve a video deployment")?;
    }

    let mut engine = crate::config::engine_config(config)?;
    if kind == ModelKind::Chat {
        engine.model.generation_limits.max_logprobs = u32::MAX;
    }
    engine.model.root = checkpoints.root;
    engine.model.locks = checkpoints.locks();
    if let Some(model) = &checkpoints.model {
        let dir = model.directory.as_path();
        engine.model.model = dir.to_string_lossy().into_owned();
        if let Some(meta) = read_local_model_meta(dir) {
            if engine.model.max_model_len == 0 && meta.max_position_embeddings > 0 {
                engine.model.max_model_len = meta.max_position_embeddings;
            }
            if engine.model.eos.is_empty() && !meta.eos.is_empty() {
                engine.model.eos = meta.eos;
            }
            if kind == ModelKind::Chat && meta.has_vision {
                // Vision checkpoints declare no family-level cap; the engine lowers these
                // maxima to what its ranks' prefill buckets and encoder cache actually hold.
                engine.model.generation_limits.max_vision_feature_bytes = u64::MAX;
                engine.model.generation_limits.max_vit_grid_tokens = u32::MAX;
                engine.model.generation_limits.encoder_cache_entries = u32::MAX;
            }
        }
    }
    if let Some(base) = &checkpoints.base {
        engine.model.base = Some(base.directory.to_string_lossy().into_owned());
    }
    if let Some(adapter) = &checkpoints.adapter {
        engine.model.lora_path = Some(adapter.directory.to_string_lossy().into_owned());
    }
    if kind == ModelKind::Video {
        engine
            .video
            .sizes
            .get_or_insert_with(|| vec!["1344x768".to_owned(), "768x1344".to_owned()]);
        engine.video.max_seconds.get_or_insert(15.0);
    }
    if engine.model.max_model_len == 0 {
        engine.model.max_model_len = 8192;
    }
    Ok(engine)
}

struct LocalModelMeta {
    max_position_embeddings: u32,
    eos: Vec<u32>,
    has_vision: bool,
}

fn read_local_model_meta(dir: &Path) -> Option<LocalModelMeta> {
    let mut max_position_embeddings = 0_u32;
    let mut eos = Vec::new();
    let mut has_vision = dir.join("preprocessor_config.json").is_file();
    if let Ok(text) = std::fs::read_to_string(dir.join("config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        if let Some(n) = val
            .get("max_position_embeddings")
            .or_else(|| {
                val.get("text_config")
                    .and_then(|t| t.get("max_position_embeddings"))
            })
            .and_then(serde_json::Value::as_u64)
        {
            max_position_embeddings = u32::try_from(n).unwrap_or(u32::MAX);
        }
        if val
            .get("vision_config")
            .is_some_and(|vision| !vision.is_null())
        {
            has_vision = true;
        }
        collect_eos_ids(val.get("eos_token_id"), &mut eos);
    }
    if let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        collect_eos_ids(val.get("eos_token_id"), &mut eos);
    }
    Some(LocalModelMeta {
        max_position_embeddings,
        eos,
        has_vision,
    })
}

fn collect_eos_ids(value: Option<&serde_json::Value>, out: &mut Vec<u32>) {
    match value {
        Some(serde_json::Value::Number(n)) => {
            if let Some(id) = n.as_u64().and_then(|v| u32::try_from(v).ok())
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
        Some(serde_json::Value::Array(items)) => {
            for item in items {
                collect_eos_ids(Some(item), out);
            }
        }
        _ => {}
    }
}

/// The hosts the processes of an epoch of `config` run on, each once.
pub(crate) fn epoch_hosts(config: &proto::config::EngineConfig) -> anyhow::Result<Vec<String>> {
    let mut hosts: Vec<String> = Vec::new();
    for replica in replica_configs(config)? {
        for placed in crate::engine::control::world_hosts(&replica)? {
            if !hosts.contains(&placed.host) {
                hosts.push(placed.host);
            }
        }
    }
    Ok(hosts)
}

/// The engine configuration of each data-parallel replica of `config`.
pub(crate) fn replica_configs(
    config: &proto::config::EngineConfig,
) -> anyhow::Result<Vec<proto::config::EngineConfig>> {
    let union = config.expert_union();
    let count = config.parallel.data_parallel_size.get();
    if count == 1 || union {
        return Ok(vec![config.clone()]);
    }
    let groups = &config.parallel.worker_groups;
    anyhow::ensure!(
        !groups.is_empty() && groups.len().is_multiple_of(count),
        "the worker groups must form {count} equal independent replicas"
    );
    Ok(groups
        .chunks(groups.len() / count)
        .map(|groups| {
            let mut replica = config.clone();
            replica.parallel.data_parallel_size = std::num::NonZeroUsize::MIN;
            replica.parallel.worker_groups = groups.to_vec();
            if let Some(first) = groups.iter().flat_map(|group| group.ranks.iter()).next() {
                replica.parallel.engine_host = first.host.clone();
            }
            replica
        })
        .collect())
}

/// The launch arguments of every replica of an epoch numbered `epoch`.
pub(crate) fn epoch_launches(
    config: &proto::config::EngineConfig,
    epoch: u64,
    revision: u64,
) -> anyhow::Result<Vec<proto::config::EngineArgs>> {
    Ok(replica_configs(config)?
        .into_iter()
        .zip(0u32..)
        .map(|(replica, ordinal)| {
            let mut args = proto::config::EngineArgs::new(replica);
            args.epoch = epoch;
            args.revision = revision;
            args.replica = ordinal;
            args
        })
        .collect())
}

/// The deployment `config` describes, refused as a request when it does not resolve.
pub(crate) fn deployment(config: &Config) -> Result<crate::epoch::Epoch, UpdateError> {
    crate::epoch::Epoch::of(config.clone()).map_err(|error| {
        UpdateError::Refused(format!("the configuration does not resolve: {error:#}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_locator_classification_skips_bare_names_and_absolute_paths() {
        for remote in [
            "Qwen/Qwen3-30B-A3B",
            "FastVideo/FastH3@bcf40ca6f457ed66f8badf13514943e390205fca/vsa-datafree",
            "hf://Qwen/Qwen3-8B@main",
            "s3://bucket/prefix",
            "oss://bucket/prefix",
            "file:///srv/model",
        ] {
            assert!(is_checkpoint_locator(remote), "{remote}");
        }
        for local_or_bare in ["sim-model", "/abs/path", "./rel/path", "../parent/path"] {
            assert!(!is_checkpoint_locator(local_or_bare), "{local_or_bare}");
        }
    }

    #[test]
    fn download_messages_round_trip_over_service_connection() {
        let (left, right) = UnixStream::pair().unwrap();
        let mut client = Connection::new(left).unwrap();
        let mut server = Connection::new(right).unwrap();

        let request = DownloadRequest::ResolveCheckpoint {
            locator: "Qwen/Qwen3-8B".to_owned(),
            files: None,
            cache_only: true,
            pinned: false,
        };
        client.deliver(&request).unwrap();
        assert_eq!(server.recv_next::<DownloadRequest>().unwrap(), request);

        let reply = DownloadResponse::Checkpoint {
            directory: PathBuf::from("/tmp/snapshot"),
            files: vec!["config.json".to_owned()],
            locked: Some("hf://Qwen/Qwen3-8B@0123456789012345678901234567890123456789".to_owned()),
        };
        server.deliver(&reply).unwrap();
        assert_eq!(client.recv_next::<DownloadResponse>().unwrap(), reply);
    }

    /// A download client over the resolution service `evoserve-download` runs
    /// (`download::Service`), served on a thread of this test over a socketpair and reading the
    /// Hugging Face cache `hub` alone, offline; a `sleep` stands for the child process the client
    /// supervises.
    fn resolving_in(hub: &Path) -> DownloadClient {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let theirs = Connection::new(theirs).unwrap();
        let settings = download::HubSettings {
            cache: hub.to_path_buf(),
            fallback_caches: Vec::new(),
            endpoint: None,
            token: None,
            offline: true,
            timeout: Duration::from_secs(10),
            listing_timeout: Duration::from_secs(10),
        };
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            // The service ends once the client closes its end.
            download::Service::with_hub(settings)
                .serve(theirs, None, &runtime)
                .unwrap();
        });

        DownloadClient {
            child: Command::new("sleep").arg("600").spawn().unwrap(),
            connection: Connection::new(ours).unwrap(),
            lifeline: None,
            reason: service::exit_reason::create().unwrap(),
            silence: DOWNLOAD_SILENCE,
        }
    }

    /// Publishes `files` as the snapshot of the repository `repository` (`<owner>/<name>`) at
    /// `commit` in the Hugging Face cache `hub`, under `folder` when one is given, and points the
    /// repository's `main` at it, as a Hub client's download leaves them; returns the directory
    /// that holds the files.
    fn publish(
        hub: &Path,
        repository: &str,
        (commit, folder): (&str, Option<&str>),
        files: &[(&str, &str)],
    ) -> PathBuf {
        let cached = hub.join(format!("models--{}", repository.replace('/', "--")));
        let snapshot = cached.join("snapshots").join(commit);
        let directory = folder.map_or_else(|| snapshot.clone(), |folder| snapshot.join(folder));
        std::fs::create_dir_all(&directory).unwrap();
        for (name, text) in files {
            std::fs::write(directory.join(name), text).unwrap();
        }
        std::fs::create_dir_all(cached.join("refs")).unwrap();
        std::fs::write(cached.join("refs/main"), commit).unwrap();
        directory
    }

    /// A local checkpoint directory holding `files`.
    fn holding(files: &[(&str, &str)]) -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        for (name, text) in files {
            std::fs::write(directory.path().join(name), text).unwrap();
        }
        directory
    }

    /// A configuration serving the checkpoint directory `directory`.
    fn serving_directory(directory: &Path) -> Config {
        Config {
            model_dir: Some(directory.to_path_buf()),
            ..Config::default()
        }
    }

    const PIPELINE_INDEX: &str = r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#;

    /// A directory whose only index is one no engine opens a checkpoint by is refused when the
    /// deployment's checkpoints resolve, naming the files a checkpoint states its format by,
    /// rather than launched as a video pipeline its engines then refuse.
    #[test]
    fn a_directory_without_a_root_file_is_refused_when_it_resolves() {
        for index in ["pipeline_index.json", "model_index.json"] {
            let directory = holding(&[(index, PIPELINE_INDEX)]);
            let config = serving_directory(directory.path());
            let error = resolve_through(&config, &Locks::default(), None, None).unwrap_err();
            let error = format!("{error:#}");
            assert!(
                error.contains("modular_model_index.json"),
                "{index}: {error}"
            );
        }
    }

    /// The model's kind follows the format its root file states, whatever options the deployment
    /// states: a modular pipeline launches as a video model with its defaults, and a transformers
    /// checkpoint as a chat model even beside video options it does not state.
    #[test]
    fn a_launch_serves_the_kind_its_checkpoint_format_states() {
        let stated = Stated::from_paths(Vec::new());

        let pipeline = holding(&[("modular_model_index.json", PIPELINE_INDEX)]);
        let config = serving_directory(pipeline.path());
        let checkpoints = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert_eq!(checkpoints.kind(), ModelKind::Video);
        let engine = prepare_engine(&config, &stated, &checkpoints).unwrap();
        assert_eq!(engine.model.root, Some(RootFile::ModularIndex));
        assert_eq!(engine.model.model, pipeline.path().to_string_lossy());
        assert!(engine.video.sizes.is_some());
        assert!(
            engine.model.locks.is_empty(),
            "a directory read in place has no lock"
        );

        let chat = holding(&[("config.json", r#"{"architectures": ["Qwen3ForCausalLM"]}"#)]);
        let mut config = serving_directory(chat.path());
        config.video_config.max_seconds = Some(5.0);
        let checkpoints = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert_eq!(checkpoints.kind(), ModelKind::Chat);
        let engine = prepare_engine(&config, &stated, &checkpoints).unwrap();
        assert_eq!(engine.model.root, Some(RootFile::Config));
        assert_eq!(engine.model.generation_limits.max_logprobs, u32::MAX);
    }

    /// A pipeline export's contract is read for the base release it pins only when it reads:
    /// one that is not JSON, or states its pin as anything but a locator, fails the resolution
    /// rather than serving the export without its base; one that pins none serves no base.
    #[test]
    fn a_contract_that_does_not_read_fails_the_resolution() {
        for (contract, refusal) in [
            ("{ not json", "fastvideo_inference.json"),
            (r#"{"base_model_revision": 7}"#, "base_model_revision"),
        ] {
            let export = holding(&[
                ("modular_model_index.json", PIPELINE_INDEX),
                ("fastvideo_inference.json", contract),
            ]);
            let config = serving_directory(export.path());
            let error = resolve_through(&config, &Locks::default(), None, None).unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains(refusal), "{contract}: {error}");
        }

        let export = holding(&[
            ("modular_model_index.json", PIPELINE_INDEX),
            ("fastvideo_inference.json", r#"{"task": "t2av"}"#),
        ]);
        let config = serving_directory(export.path());
        let checkpoints = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert_eq!(checkpoints.base, None);
    }

    /// A revision records the commit and folder each of its checkpoints resolved to (the model,
    /// its adapter, and the base release the model's contract pins by a branch), and its launch
    /// carries them. Started again once every branch moved on, the revision resolves its locks
    /// and is served from the snapshots it was resolved to, while a new resolution of the same
    /// package follows the branches.
    #[test]
    fn a_restarted_revision_serves_the_checkpoints_it_resolved_to() {
        let hub = tempfile::tempdir().unwrap();
        let state = tempfile::tempdir().unwrap();
        let (first, second) = (
            "1111111111111111111111111111111111111111",
            "2222222222222222222222222222222222222222",
        );
        let export = [
            ("modular_model_index.json", PIPELINE_INDEX),
            (
                "fastvideo_inference.json",
                r#"{"base_model_revision": "hf://Org/Base@main"}"#,
            ),
        ];
        let base = [("modular_model_index.json", PIPELINE_INDEX)];
        let adapter = [("adapter_model.safetensors", "")];
        let publish_all = |commit: &str| {
            (
                publish(hub.path(), "Org/Export", (commit, None), &export),
                publish(hub.path(), "Org/Adapter", (commit, Some("vsa")), &adapter),
                publish(hub.path(), "Org/Base", (commit, None), &base),
            )
        };
        let (model, lora, base) = publish_all(first);
        let config = Config {
            model: Some("Org/Export".to_owned()),
            lora: Some("Org/Adapter/vsa".to_owned()),
            ..Config::default()
        };

        let resolved = resolve_through(
            &config,
            &Locks::default(),
            None,
            Some(resolving_in(hub.path())),
        )
        .unwrap();
        let locks = Locks {
            model: Some(format!("hf://Org/Export@{first}")),
            adapter: Some(format!("hf://Org/Adapter@{first}/vsa")),
            base: Some(format!("hf://Org/Base@{first}")),
        };
        assert_eq!(resolved.locks(), locks);
        let launch = prepare_engine(&config, &Stated::from_paths(Vec::new()), &resolved).unwrap();
        assert_eq!(launch.model.locks, locks);
        assert_eq!(launch.model.model, model.to_string_lossy());
        assert_eq!(
            launch.model.lora_path,
            Some(lora.to_string_lossy().into_owned())
        );
        assert_eq!(launch.model.base, Some(base.to_string_lossy().into_owned()));

        let package = crate::package::Package::of("export", config.clone()).unwrap();
        let revision = crate::package::revision::Revisions::open(state.path().join("export"))
            .unwrap()
            .begin(&package, "start", None, &[], false, &resolved.locks())
            .unwrap();

        // Every branch moves on; the node starts again and reads the revision's record.
        let (moved, _, _) = publish_all(second);
        let record = crate::package::revision::Revisions::open(state.path().join("export"))
            .unwrap()
            .record(revision)
            .unwrap();
        assert_eq!(record.checkpoints, locks);
        let restored = resolve_through(
            &config,
            &record.checkpoints,
            None,
            Some(resolving_in(hub.path())),
        )
        .unwrap();
        assert_eq!(restored, resolved);

        let followed = resolve_through(
            &config,
            &Locks::default(),
            None,
            Some(resolving_in(hub.path())),
        )
        .unwrap();
        assert_eq!(
            followed.model.as_ref().map(|model| &model.directory),
            Some(&moved)
        );
        assert_eq!(
            followed.locks().base,
            Some(format!("hf://Org/Base@{second}"))
        );
    }

    /// A stand-in for `evoserve-download` that takes its channel and never answers, recording
    /// its pid.
    fn silent_child(directory: &Path) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;

        let script = directory.join("evoserve-download");
        let pid = directory.join("pid");
        std::fs::write(
            &script,
            format!("#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n", pid.display()),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        (script, pid)
    }

    /// Spawns the stand-in `script` as the download child.
    ///
    /// A process another test forks while `script` is still open for writing holds it open until
    /// it execs, and an exec of `script` meanwhile fails with `ETXTBSY`; the spawn is tried
    /// again then.
    fn spawn_stand_in(script: &Path, silence: Duration) -> DownloadClient {
        for _ in 0..100 {
            match DownloadClient::spawn_at(script, silence) {
                Ok(client) => return client,
                Err(error)
                    if error
                        .root_cause()
                        .downcast_ref::<io::Error>()
                        .is_some_and(|error| error.kind() == io::ErrorKind::ExecutableFileBusy) =>
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("spawning the stand-in download child: {error:#}"),
            }
        }
        panic!("the stand-in download child stayed busy");
    }

    /// Whether the process `pid` names is gone, reaped included: a zombie still has its entry.
    fn reaped(pid_file: &Path) -> bool {
        let pid = std::fs::read_to_string(pid_file).unwrap();
        !Path::new("/proc").join(pid.trim()).exists()
    }

    /// A child that sends nothing ends the wait once its silence outlasts the bound, and the
    /// child is ended and reaped before the resolution reports its failure.
    #[test]
    fn a_silent_download_child_is_ended_once_its_silence_outlasts_the_bound() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_child(directory.path());
        let mut client = spawn_stand_in(&script, Duration::from_millis(300));
        let started = Instant::now();
        let resolved = client.resolve_checkpoint("Org/Model", Lookup::Fetched, None);
        let elapsed = started.elapsed();
        assert!(resolved.is_err());
        assert!(elapsed >= Duration::from_millis(300), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        assert!(reaped(&pid), "the silent child is reaped");
    }

    /// A fetch whose download child goes on resolving past the fetch's deadline (here: a child
    /// that reports nothing, whose silence bound is a minute away) fails at the deadline, and its
    /// child is ended and reaped.
    #[tokio::test]
    async fn a_fetch_past_its_deadline_fails_and_ends_its_download_child() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_child(directory.path());
        let client = spawn_stand_in(&script, DOWNLOAD_SILENCE);
        let config = Config {
            model: Some("Org/Model".to_owned()),
            ..Config::default()
        };
        let started = Instant::now();
        let fetched = resolve_within(
            &config,
            &Locks::default(),
            Duration::from_millis(300),
            Some(client),
        )
        .await;
        let elapsed = started.elapsed();
        assert!(
            matches!(&fetched, Err(error) if format!("{error:#}").contains("did not download")),
            "{fetched:?}"
        );
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !reaped(&pid) {
            assert!(Instant::now() < deadline, "the child outlived its fetch");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Cancelling a resolution ends its wait at once, and the child is ended and reaped first.
    #[test]
    fn a_cancelled_resolution_ends_its_download_child() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_child(directory.path());
        let mut client = spawn_stand_in(&script, DOWNLOAD_SILENCE);
        let (cancel, cancellation) = service::Cancel::new().unwrap();
        let cancelling = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(cancel);
        });
        let started = Instant::now();
        let resolved = client.resolve_checkpoint("Org/Model", Lookup::Fetched, Some(&cancellation));
        let elapsed = started.elapsed();
        cancelling.join().unwrap();
        assert!(resolved.is_err());
        assert!(elapsed < Duration::from_secs(10), "{elapsed:?}");
        assert!(reaped(&pid), "the cancelled child is reaped");
    }
}
