//! Engine launch configuration and checkpoint metadata resolution.
//!
//! Pure configuration-to-launch helpers shared by the leader's start, handoff adoption, and
//! update paths, independent of live replicas. The daemon itself links no Hugging Face Hub
//! client, HTTP client, tokenizer, or model processor (`specs/core.md` C6): checkpoint downloads
//! run in the `uniserve-download` subprocess and model request/output processing runs in
//! engine-hosted packages (`packages/processors`).

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context as _, bail, ensure};

use crate::config::{Config, ModelKind, Stated};
use crate::engine::client::{Stats, StatsSink};
use crate::observation::record::{self, Recorder};
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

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
    let dir = resolve_local_checkpoint_dir(config.model.as_deref(), config.model_dir.as_deref());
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct HubAssetSpec {
    owner: String,
    name: String,
    revision: String,
    subfolder: Option<String>,
}

impl HubAssetSpec {
    fn parse(text: &str) -> Option<Self> {
        let named = |part: &str| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
        };
        let (owner, rest) = text.split_once('/')?;
        let (name_rev, subfolder) = match rest.split_once('/') {
            Some((name_rev, subfolder)) => (name_rev, Some(subfolder)),
            None => (rest, None),
        };
        let (name, revision) = match name_rev.split_once('@') {
            Some((name, revision)) => (name, Some(revision)),
            None => (name_rev, None),
        };
        let valid_folder = |folder: &str| {
            folder
                .split('/')
                .all(|part| !part.is_empty() && part != "." && part != "..")
        };
        if !named(owner)
            || !named(name)
            || revision.is_some_and(str::is_empty)
            || subfolder.is_some_and(|folder| !valid_folder(folder))
        {
            return None;
        }
        Some(Self {
            owner: owner.to_owned(),
            name: name.to_owned(),
            revision: revision.unwrap_or("main").to_owned(),
            subfolder: subfolder.map(str::to_owned),
        })
    }

    fn folder_name(&self) -> String {
        format!("models--{}--{}", self.owner, self.name)
    }

    fn within(&self, snapshot: PathBuf) -> PathBuf {
        match &self.subfolder {
            Some(subfolder) => snapshot.join(subfolder),
            None => snapshot,
        }
    }
}

fn is_commit_sha(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn hf_hub_cache() -> Option<PathBuf> {
    let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
    if let Some(cache) = var("HF_HUB_CACHE") {
        return Some(PathBuf::from(cache));
    }
    let home = var("HF_HOME").map(PathBuf::from).or_else(|| {
        var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| var("HOME").map(|home| Path::new(&home).join(".cache")))
            .map(|cache| cache.join("huggingface"))
    })?;
    Some(home.join("hub"))
}

fn hf_hub_offline() -> bool {
    std::env::var("HF_HUB_OFFLINE")
        .ok()
        .map(|value| value.to_ascii_uppercase())
        .is_some_and(|value| matches!(value.as_str(), "1" | "ON" | "YES" | "TRUE"))
}

/// Candidate Hugging Face Hub cache directories in lookup order: explicit `HF_HUB_CACHE` /
/// `HF_HOME` / `XDG_CACHE_HOME` first, then `$HOME/.cache/huggingface/hub` as fallback when
/// `XDG_CACHE_HOME` is redirected per-worker.
fn hf_hub_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(primary) = hf_hub_cache() {
        dirs.push(primary);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        let fallback = Path::new(&home).join(".cache").join("huggingface").join("hub");
        if !dirs.contains(&fallback) {
            dirs.push(fallback);
        }
    }
    dirs
}

/// Resolves a Hugging Face repository spec against the local Hub cache without invoking network
/// code.
fn resolve_cached_hub(spec: &HubAssetSpec) -> Option<PathBuf> {
    for cache in hf_hub_cache_dirs() {
        let repo_dir = cache.join(spec.folder_name());
        let commit = if is_commit_sha(&spec.revision) {
            spec.revision.clone()
        } else {
            let Ok(text) = std::fs::read_to_string(repo_dir.join("refs").join(&spec.revision))
            else {
                continue;
            };
            text.trim().to_owned()
        };
        let snapshot = spec.within(repo_dir.join("snapshots").join(commit));
        if snapshot.is_dir() {
            return Some(snapshot);
        }
    }
    None
}

/// Resolves a checkpoint from local disk or the local Hugging Face cache only (no subprocess).
fn resolve_local_checkpoint_dir(repo: Option<&str>, dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = dir {
        return Some(dir.to_path_buf());
    }
    let repo = repo?;
    let path = Path::new(repo);
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    let spec = HubAssetSpec::parse(repo)?;
    resolve_cached_hub(&spec)
}

/// Invokes the `uniserve-download` subprocess to resolve and fetch an uncached Hugging Face Hub
/// snapshot so the daemon itself stays free of `hf-hub` and `reqwest` (`specs/core.md` C6).
fn resolve_via_download_subprocess(asset: &str) -> anyhow::Result<PathBuf> {
    let executable = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("uniserve-download")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("uniserve-download"));
    let mut child = Command::new(&executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| {
            format!(
                "spawning {} to download checkpoint `{asset}`",
                executable.display()
            )
        })?;
    let mut stdin = child
        .stdin
        .take()
        .context("uniserve-download child stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .context("uniserve-download child stdout unavailable")?;
    let request = serde_json::json!({
        "op": "resolve_hub",
        "asset": asset,
    });
    let mut line = serde_json::to_string(&request)?;
    line.push('\n');
    stdin
        .write_all(line.as_bytes())
        .and_then(|()| stdin.flush())
        .context("writing request to uniserve-download")?;
    drop(stdin);

    let mut reply = String::new();
    let mut reader = BufReader::new(stdout);
    let read = reader
        .read_line(&mut reply)
        .context("reading response from uniserve-download")?;
    let _ = child.wait();
    ensure!(
        read > 0,
        "uniserve-download closed stdout before resolving `{asset}`"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&reply).context("decoding response from uniserve-download")?;
    match parsed.get("status").and_then(serde_json::Value::as_str) {
        Some("snapshot") => {
            let dir = parsed
                .get("directory")
                .and_then(serde_json::Value::as_str)
                .context("uniserve-download snapshot response missing directory")?;
            Ok(PathBuf::from(dir))
        }
        Some("error") => {
            let message = parsed
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown download error");
            bail!("downloading `{asset}` failed: {message}");
        }
        other => bail!("unexpected uniserve-download status `{other:?}` for `{asset}`"),
    }
}

/// Resolves a model or adapter checkpoint source (`<owner>/<name>[@<rev>][/<folder>]` or local
/// directory) to its local directory.
fn resolve_checkpoint_dir(repo: Option<&str>, dir: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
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
    let Some(spec) = HubAssetSpec::parse(repo) else {
        return Ok(None);
    };
    if let Some(cached) = resolve_cached_hub(&spec) {
        return Ok(Some(cached));
    }
    if hf_hub_offline() {
        bail!(
            "checkpoint `{repo}` is not cached under {:?} while HF_HUB_OFFLINE is set",
            hf_hub_cache()
        );
    }
    resolve_via_download_subprocess(repo).map(Some)
}

/// Resolves the pinned base release (`hf://<owner>/<name>@<revision>`) of a layered video
/// pipeline export such as FastH3 OmniRef (`fastvideo_inference.json`'s `base_model_revision`).
fn resolve_pipeline_base(dir: &Path) -> anyhow::Result<Option<PathBuf>> {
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
    let asset = pin.strip_prefix("hf://").unwrap_or(pin);
    resolve_checkpoint_dir(Some(asset), None)
        .with_context(|| format!("resolving pinned base release `{pin}` of {}", dir.display()))
}

/// Resolves the deployment's `EngineConfig` from `config` and `stated`, refusing options
/// belonging to the wrong model kind, resolving Hugging Face cache snapshots (falling back to the
/// `uniserve-download` subprocess when uncached), and populating local `config.json` defaults.
pub(crate) fn prepare_engine(
    config: &Config,
    stated: &Stated,
) -> anyhow::Result<proto::config::EngineConfig> {
    let resolved_dir = resolve_checkpoint_dir(config.model.as_deref(), config.model_dir.as_deref())?;
    let resolved_lora = resolve_checkpoint_dir(config.lora.as_deref(), config.lora_dir.as_deref())?;
    let kind = detect_model_kind_from_dir(config, resolved_dir.as_deref());
    let label = match kind {
        ModelKind::Chat => "chat",
        ModelKind::Video => "video",
    };
    crate::config::refuse_foreign_options(stated, kind, label)?;

    let mut engine = crate::config::engine_config(config)?;
    if let Some(dir) = resolved_dir.as_deref() {
        engine.model.model = dir.to_string_lossy().into_owned();
        if let Some(meta) = read_local_model_meta(dir) {
            if engine.model.max_model_len == 0 && meta.max_position_embeddings > 0 {
                engine.model.max_model_len = meta.max_position_embeddings;
            }
            if engine.model.eos.is_empty() && !meta.eos.is_empty() {
                engine.model.eos = meta.eos;
            }
        }
        if kind == ModelKind::Video
            && let Some(base) = resolve_pipeline_base(dir)?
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
}

fn read_local_model_meta(dir: &Path) -> Option<LocalModelMeta> {
    let mut max_position_embeddings = 0_u32;
    let mut eos = Vec::new();
    if let Ok(text) = std::fs::read_to_string(dir.join("config.json"))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
    {
        if let Some(n) = val
            .get("max_position_embeddings")
            .or_else(|| val.get("text_config").and_then(|t| t.get("max_position_embeddings")))
            .and_then(serde_json::Value::as_u64)
        {
            max_position_embeddings = u32::try_from(n).unwrap_or(u32::MAX);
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
    fn hub_asset_spec_parses_revisions_and_subfolders() {
        let bare = HubAssetSpec::parse("Qwen/Qwen3-30B-A3B").unwrap();
        assert_eq!(bare.owner, "Qwen");
        assert_eq!(bare.name, "Qwen3-30B-A3B");
        assert_eq!(bare.revision, "main");
        assert_eq!(bare.subfolder, None);

        let pinned = HubAssetSpec::parse(
            "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA@bcf40ca6f457ed66f8badf13514943e390205fca/vsa-datafree",
        )
        .unwrap();
        assert_eq!(
            pinned.folder_name(),
            "models--FastVideo--FastVideo-FastH3-4-step-Preview-v1-LoRA"
        );
        assert_eq!(
            pinned.revision,
            "bcf40ca6f457ed66f8badf13514943e390205fca"
        );
        assert_eq!(pinned.subfolder.as_deref(), Some("vsa-datafree"));

        for invalid in ["m", "/abs/path", "org/repo@", "org/repo/../escape"] {
            assert!(HubAssetSpec::parse(invalid).is_none(), "{invalid}");
        }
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
