//! Engine launch configuration and checkpoint metadata resolution.
//!
//! Pure configuration-to-launch helpers shared by the leader's start, handoff adoption, and
//! update paths, independent of live replicas. The daemon itself links no Hugging Face Hub
//! client, HTTP client, tokenizer, or model processor: checkpoint resolution
//! and downloads run in the `evoserve-download` subprocess over a typed [`service::Connection`]
//! socketpair, and model request/output processing runs in engine-hosted packages
//! (`packages/processors`).
//!
//! A resolution may download for a long time. The child reports every second that it is still
//! resolving, so the daemon bounds its wait by the child's silence ([`DOWNLOAD_SILENCE`]) rather
//! than by the transfer, and a wait that is cancelled or outlasts that silence ends the child
//! (killed and reaped) before it reports the resolution failed. [`fetch_checkpoints`] runs the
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
    /// From the local cache alone, without network I/O.
    Cached,
    /// Through the child's sources, fetching what the cache lacks.
    Fetched,
    /// As a pinned Hub release (`hf://<owner>/<name>@<revision>`), fetching what the cache lacks:
    /// the child refuses anything else, a local path included.
    Pinned,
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
    ) -> anyhow::Result<Option<PathBuf>> {
        let request = DownloadRequest::ResolveCheckpoint {
            locator: locator.to_owned(),
            files: None,
            cache_only: lookup == Lookup::Cached,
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
            DownloadResponse::Checkpoint { directory, .. } => Ok(Some(directory)),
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

/// Detects whether a checkpoint directory looks like a diffusers/video pipeline or a chat model.
pub(crate) fn detect_model_kind(config: &Config) -> ModelKind {
    let dir = resolve_cached_checkpoint_dir(config.model.as_deref(), config.model_dir.as_deref());
    detect_model_kind_from_dir(config, dir.as_deref())
}

fn detect_model_kind_from_dir(config: &Config, dir: Option<&Path>) -> ModelKind {
    if let Some(dir) = dir {
        if is_pipeline_dir(dir) {
            return ModelKind::Video;
        }
        if dir.join("config.json").is_file() {
            return ModelKind::Chat;
        }
    }
    if config.lora.is_some()
        || config.lora_dir.is_some()
        || config.video_config != proto::config::VideoConfig::default()
    {
        return ModelKind::Video;
    }
    ModelKind::Chat
}

fn is_pipeline_dir(dir: &Path) -> bool {
    dir.join("modular_model_index.json").is_file()
        || dir.join("model_index.json").is_file()
        || dir.join("pipeline_index.json").is_file()
}

/// Resolves a checkpoint from local disk or, for remote locators, via a cache-only lookup against
/// `evoserve-download`'s checkpoint sources (never performing network I/O).
fn resolve_cached_checkpoint_dir(repo: Option<&str>, dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = dir {
        return Some(dir.to_path_buf());
    }
    let repo = repo?;
    let path = Path::new(repo);
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    if !is_checkpoint_locator(repo) {
        return None;
    }
    DownloadClient::spawn()
        .and_then(|mut client| client.resolve_checkpoint(repo, Lookup::Cached, None))
        .ok()
        .flatten()
}

/// Resolves a model or adapter checkpoint locator (`<owner>/<name>[@<rev>][/<folder>]`,
/// `hf://...`, `s3://...`, `oss://...`, or local directory) to its local directory.
fn resolve_checkpoint_dir(
    repo: Option<&str>,
    dir: Option<&Path>,
    download: &mut Option<DownloadClient>,
    cancel: Option<&Cancellation>,
) -> anyhow::Result<Option<PathBuf>> {
    if let Some(dir) = dir {
        ensure!(
            dir.is_dir(),
            "checkpoint directory {} does not exist",
            dir.display()
        );
        return Ok(Some(dir.to_path_buf()));
    }
    let Some(repo) = repo else {
        return Ok(None);
    };
    let path = Path::new(repo);
    if path.is_dir() {
        return Ok(Some(path.to_path_buf()));
    }
    if !is_checkpoint_locator(repo) {
        return Ok(None);
    }
    let client = match download {
        Some(client) => client,
        None => download.insert(DownloadClient::spawn()?),
    };
    client.resolve_checkpoint(repo, Lookup::Fetched, cancel)
}

/// Resolves the pinned base release (`hf://<owner>/<name>@<revision>`) of a layered video
/// pipeline export such as FastH3 OmniRef (`fastvideo_inference.json`'s `base_model_revision`).
///
/// The pin is resolved as a Hub release alone: a checkpoint's own metadata never names a local
/// directory the deployment then reads.
fn resolve_pipeline_base(
    dir: &Path,
    download: &mut Option<DownloadClient>,
    cancel: Option<&Cancellation>,
) -> anyhow::Result<Option<PathBuf>> {
    let path = dir.join("fastvideo_inference.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(None);
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&text) else {
        return Ok(None);
    };
    let Some(pin) = doc
        .get("base_model_revision")
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(None);
    };
    let client = match download {
        Some(client) => client,
        None => download.insert(DownloadClient::spawn()?),
    };
    client
        .resolve_checkpoint(pin, Lookup::Pinned, cancel)
        .with_context(|| format!("resolving pinned base release `{pin}` of {}", dir.display()))
}

/// The local directories of a configuration's checkpoints.
struct Checkpoints {
    /// The model's checkpoint.
    model: Option<PathBuf>,
    /// The adapter's checkpoint.
    lora: Option<PathBuf>,
    /// The pinned base release a video pipeline export layers on.
    base: Option<PathBuf>,
}

/// Resolves every checkpoint `config` names through one `evoserve-download` child, fetching what
/// the cache lacks; `cancel` ends the resolution early.
fn resolve_checkpoints(
    config: &Config,
    cancel: Option<&Cancellation>,
) -> anyhow::Result<Checkpoints> {
    resolve_through(config, cancel, None)
}

/// Resolves every checkpoint `config` names through `download`, the `evoserve-download` child
/// when one runs already, or one this starts once a checkpoint needs it.
fn resolve_through(
    config: &Config,
    cancel: Option<&Cancellation>,
    mut download: Option<DownloadClient>,
) -> anyhow::Result<Checkpoints> {
    let model = resolve_checkpoint_dir(
        config.model.as_deref(),
        config.model_dir.as_deref(),
        &mut download,
        cancel,
    )?;
    let lora = resolve_checkpoint_dir(
        config.lora.as_deref(),
        config.lora_dir.as_deref(),
        &mut download,
        cancel,
    )?;
    let base = match model.as_deref() {
        Some(dir) if detect_model_kind_from_dir(config, Some(dir)) == ModelKind::Video => {
            resolve_pipeline_base(dir, &mut download, cancel)?
        }
        _ => None,
    };
    Ok(Checkpoints { model, lora, base })
}

/// How long a change's checkpoints may take to download before the change is refused. The
/// download child reports that it is resolving every second while its transfer stalls, so the
/// silence bound ([`DOWNLOAD_SILENCE`]) does not end a stalled transfer: this bound does, whatever
/// the download's own timeouts miss. It holds no lock meanwhile ([`fetch_checkpoints`]), so it
/// delays only the change that waits on it.
pub(crate) const FETCH_DEADLINE: Duration = Duration::from_secs(4 * 3600);

/// Fetches every checkpoint `config` names into the local cache, on the blocking pool, so a
/// later [`prepare_engine`] of `config` reads them without downloading; a fetch that has not
/// ended by `deadline` is cancelled and fails.
///
/// Dropping the returned future cancels the fetch: the download child is ended and reaped.
pub(crate) async fn fetch_checkpoints(config: &Config, deadline: Duration) -> anyhow::Result<()> {
    fetch_through(config, deadline, None).await
}

/// [`fetch_checkpoints`] through `download`, the `evoserve-download` child when one runs already.
async fn fetch_through(
    config: &Config,
    deadline: Duration,
    download: Option<DownloadClient>,
) -> anyhow::Result<()> {
    let (cancel, cancellation) =
        service::Cancel::new().context("creating the checkpoint fetch's cancellation")?;
    let config = config.clone();
    let fetching = tokio::task::spawn_blocking(move || {
        resolve_through(&config, Some(&cancellation), download)
    });
    let fetched = match tokio::time::timeout(deadline, fetching).await {
        Ok(fetched) => fetched,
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
    // `cancel` lives in this future: dropping the future before the fetch ends cancels it.
    drop(cancel);
    fetched.context("the checkpoint fetch's thread failed")??;
    Ok(())
}

/// Resolves the deployment's `EngineConfig` from `config` and `stated`, refusing options
/// belonging to the wrong model kind, delegating remote/cached checkpoint resolution to
/// `evoserve-download`, and populating local `config.json` defaults.
pub(crate) fn prepare_engine(
    config: &Config,
    stated: &Stated,
) -> anyhow::Result<proto::config::EngineConfig> {
    let Checkpoints {
        model: resolved_dir,
        lora: resolved_lora,
        base,
    } = resolve_checkpoints(config, None)?;
    let kind = detect_model_kind_from_dir(config, resolved_dir.as_deref());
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
    if let Some(dir) = resolved_dir.as_deref() {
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
        if kind == ModelKind::Video
            && let Some(base) = base.as_deref()
        {
            engine.model.base = Some(base.to_string_lossy().into_owned());
        }
    }
    if let Some(lora_dir) = resolved_lora.as_deref() {
        engine.model.lora_path = Some(lora_dir.to_string_lossy().into_owned());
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
        };
        server.deliver(&reply).unwrap();
        assert_eq!(client.recv_next::<DownloadResponse>().unwrap(), reply);
    }

    #[test]
    fn detect_model_kind_recognizes_modular_pipeline_and_chat_configs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("modular_model_index.json"), "{}").unwrap();
        let config = Config {
            model_dir: Some(dir.path().to_path_buf()),
            ..Config::default()
        };
        assert_eq!(detect_model_kind(&config), ModelKind::Video);

        let chat = tempfile::tempdir().unwrap();
        std::fs::write(chat.path().join("config.json"), "{}").unwrap();
        let mut chat_cfg = Config {
            model_dir: Some(chat.path().to_path_buf()),
            ..Config::default()
        };
        chat_cfg.video_config.max_seconds = Some(5.0);
        assert_eq!(detect_model_kind(&chat_cfg), ModelKind::Chat);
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
        let fetched = fetch_through(&config, Duration::from_millis(300), Some(client)).await;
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
