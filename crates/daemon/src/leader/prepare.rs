//! Engine launch configuration and checkpoint metadata resolution.
//!
//! Pure configuration-to-launch helpers shared by the leader's start, handoff adoption, and
//! update paths, independent of live replicas. The daemon itself links no Hugging Face Hub
//! client, HTTP client, tokenizer, or model processor (`specs/core.md` C6): checkpoint resolution
//! and downloads run in the `uniserve-download` subprocess over a typed [`service::Connection`]
//! socketpair, and model request/output processing runs in engine-hosted packages
//! (`packages/processors`).

use std::io;
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context as _, bail, ensure};
use service::{Connection, Message};

use crate::config::{Config, ModelKind, Stated};
use crate::engine::client::{Stats, StatsSink};
use crate::observation::record::{self, Recorder};
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

/// Command-line option naming `uniserve-download`'s inherited Unix socketpair descriptor.
const DOWNLOAD_CHANNEL_OPTION: &str = "--channel";

/// Upper bound on one download control frame (paths and file lists only).
const DOWNLOAD_MESSAGE_BYTES: usize = 16 << 20;

/// Typed request sent to `uniserve-download` over [`service::Connection`] (`service::msgpack`),
/// matching `download::protocol::Request` without linking `download` (`hf-hub`) into `daemon`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum DownloadRequest {
    ResolveCheckpoint {
        locator: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        files: Option<Vec<String>>,
        #[serde(default)]
        cache_only: bool,
    },
}

/// Typed response received from `uniserve-download`, matching `download::protocol::Response`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum DownloadResponse {
    Pong,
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

/// Supervised handle to a `uniserve-download` child process over a Unix socketpair, lifeline pipe,
/// and `service::exit_reason` memory file.
struct DownloadClient {
    child: Child,
    connection: Connection,
    lifeline: Option<OwnedFd>,
    reason: OwnedFd,
}

impl DownloadClient {
    fn spawn() -> anyhow::Result<Self> {
        let executable = download_executable();
        let (ours, theirs) = UnixStream::pair().context("creating uniserve-download socketpair")?;
        let (lifeline_read, lifeline_write) =
            create_lifeline().context("creating uniserve-download lifeline pipe")?;
        let reason = service::exit_reason::create()
            .context("creating uniserve-download exit reason file")?;

        let channel_fd = theirs.as_raw_fd();
        let lifeline_fd = lifeline_read.as_raw_fd();

        let mut command = Command::new(&executable);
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

        let child = command.spawn().with_context(|| {
            format!(
                "spawning {} for checkpoint resolution",
                executable.display()
            )
        })?;
        drop(theirs);
        drop(lifeline_read);

        let connection =
            Connection::new(ours).context("initializing uniserve-download connection")?;
        Ok(Self {
            child,
            connection,
            lifeline: Some(lifeline_write),
            reason,
        })
    }

    fn resolve_checkpoint(
        &mut self,
        locator: &str,
        cache_only: bool,
    ) -> anyhow::Result<Option<PathBuf>> {
        let request = DownloadRequest::ResolveCheckpoint {
            locator: locator.to_owned(),
            files: None,
            cache_only,
        };
        if let Err(error) = self.connection.deliver(&request) {
            return Err(self.transport_error(locator, "sending request", error));
        }
        let response = self
            .connection
            .recv_next::<DownloadResponse>()
            .map_err(|error| self.transport_error(locator, "reading response", error))?;
        match response {
            DownloadResponse::Checkpoint { directory, .. } => Ok(Some(directory)),
            DownloadResponse::NotFound => Ok(None),
            DownloadResponse::Error { message } => {
                bail!("resolving checkpoint `{locator}` failed: {message}");
            }
            other => bail!("unexpected uniserve-download reply `{other:?}` for `{locator}`"),
        }
    }

    fn transport_error(&mut self, locator: &str, action: &str, error: io::Error) -> anyhow::Error {
        let status = self.child.try_wait().ok().flatten();
        let reason = service::exit_reason::read(&self.reason);
        let mut detail = format!("{action} to uniserve-download for `{locator}`: {error}");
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
    if let Some(path) = std::env::var_os("UNISERVE_DOWNLOAD_BIN").filter(|value| !value.is_empty())
    {
        return PathBuf::from(path);
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("uniserve-download")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("uniserve-download"))
}

/// Returns whether `locator` names a checkpoint source handled by `uniserve-download` (an explicit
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
/// `uniserve-download`'s checkpoint sources (never performing network I/O).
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
        .and_then(|mut client| client.resolve_checkpoint(repo, true))
        .ok()
        .flatten()
}

/// Resolves a model or adapter checkpoint locator (`<owner>/<name>[@<rev>][/<folder>]`,
/// `hf://...`, `s3://...`, `oss://...`, or local directory) to its local directory.
fn resolve_checkpoint_dir(
    repo: Option<&str>,
    dir: Option<&Path>,
    download: &mut Option<DownloadClient>,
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
    client.resolve_checkpoint(repo, false)
}

/// Resolves the pinned base release (`hf://<owner>/<name>@<revision>`) of a layered video
/// pipeline export such as FastH3 OmniRef (`fastvideo_inference.json`'s `base_model_revision`).
fn resolve_pipeline_base(
    dir: &Path,
    download: &mut Option<DownloadClient>,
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
    resolve_checkpoint_dir(Some(pin), None, download)
        .with_context(|| format!("resolving pinned base release `{pin}` of {}", dir.display()))
}

/// Resolves the deployment's `EngineConfig` from `config` and `stated`, refusing options
/// belonging to the wrong model kind, delegating remote/cached checkpoint resolution to
/// `uniserve-download`, and populating local `config.json` defaults.
pub(crate) fn prepare_engine(
    config: &Config,
    stated: &Stated,
) -> anyhow::Result<proto::config::EngineConfig> {
    let mut download = None;
    let resolved_dir = resolve_checkpoint_dir(
        config.model.as_deref(),
        config.model_dir.as_deref(),
        &mut download,
    )?;
    let resolved_lora = resolve_checkpoint_dir(
        config.lora.as_deref(),
        config.lora_dir.as_deref(),
        &mut download,
    )?;
    let kind = detect_model_kind_from_dir(config, resolved_dir.as_deref());
    let label = match kind {
        ModelKind::Chat => "chat",
        ModelKind::Video => "video",
    };
    crate::config::refuse_foreign_options(stated, kind, label)?;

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
            && let Some(base) = resolve_pipeline_base(dir, &mut download)?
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
}
