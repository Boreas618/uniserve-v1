//! Engine launch configuration and checkpoint resolution.
//!
//! A configuration's checkpoints are resolved once per revision ([`resolve_checkpoints`]): the
//! model, its adapter, the base release a pipeline export continues and the drafter released as
//! a checkpoint of its own (`speculative_config.model`, `model_dir`), each to its local
//! directory and the lock of the source it was read from ([`proto::checkpoint::Locks`]), and the
//! model's format by the root file it is classified by ([`proto::checkpoint::RootFile`], the rule
//! its engines open it by). The revision records the locks, and a revision started again
//! resolves them rather than the references its package states, so it serves the weights it
//! was resolved to. The configuration-to-launch helpers ([`prepare_engine`]) consume a
//! resolution and read nothing remote, shared by the leader's start and update paths,
//! independent of live replicas. The daemon itself links no Hugging Face Hub
//! client, HTTP client, tokenizer, or model processor: checkpoint resolution
//! and downloads run in the `hlse-download` helper process, spoken to through
//! [`service::download`], and model request/output processing runs in engine-hosted packages
//! (`packages/processors`).
//!
//! A resolution may download for a long time. The helper reports every second that it is still
//! resolving, so the client bounds its wait by the helper's silence ([`download::SILENCE`])
//! rather than by the transfer, and a wait that is cancelled or outlasts that silence ends the
//! helper (killed and reaped) before it reports the resolution failed. [`resolve_checkpoints`] runs the
//! downloads on the blocking pool for an async caller and cancels them when its future is
//! dropped.

use std::os::fd::AsFd as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as _, bail, ensure};
use proto::checkpoint::{Locks, RootFile};
use service::Cancellation;
use service::download::{self, Lookup};

use crate::config::{Config, ExplicitKeys, ModelKind};
use crate::engine::client::{Stats, StatsSink};
use crate::observation::record::{self, Recorder};
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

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

/// Starts the `hlse-download` helper beside the daemon's executable (or on `PATH`), which
/// inherits the daemon's environment and so its Hub settings.
fn spawn_download() -> anyhow::Result<download::Client> {
    let executable = download_executable();
    download::Client::spawn(Command::new(&executable)).with_context(|| {
        format!(
            "starting {} for checkpoint resolution",
            executable.display()
        )
    })
}

/// Resolves `locator` through `client` as `lookup` states; `cancel` ends the resolution early,
/// ending the helper.
fn resolve_through_helper(
    client: &mut download::Client,
    locator: &str,
    lookup: Lookup,
    cancel: Option<&Cancellation>,
) -> anyhow::Result<Option<Resolved>> {
    let resolved = client
        .resolve(locator, lookup, cancel.map(|cancel| cancel.as_fd()))
        .with_context(|| format!("resolving checkpoint `{locator}`"))?;
    Ok(resolved.map(|checkpoint| Resolved {
        directory: checkpoint.directory,
        locked: checkpoint.locked,
    }))
}

fn download_executable() -> PathBuf {
    service::image::installed_path()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("hlse-download")))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("hlse-download"))
}

/// Returns whether `locator` names a checkpoint source handled by `hlse-download` (an explicit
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

/// Records what replica `replica`'s engine reports into the deployment's observation store, as
/// one isolated epoch-scoped target partition: once the engine ends, its live partition leaves
/// `/metrics` in O(1) while preserving historical SQL buckets.
pub(crate) fn stats_sink(observer: Arc<Observer>, recorder: Recorder, replica: usize) -> StatsSink {
    let replica = u32::try_from(replica).unwrap_or(u32::MAX);
    let recorder = recorder.target();
    Box::new(move |report| match report {
        Stats::Scheduler {
            epoch,
            scheduler,
            stats,
        } => {
            observer.record(epoch, scheduler, &stats);
            let at = record::Scheduler {
                replica,
                scheduler,
                epoch,
            };
            recorder.scheduler(at, &stats);
        }
        Stats::Memory {
            epoch,
            host,
            devices,
        } => recorder.memory(replica, epoch, &host, &devices),
        Stats::Weights { epoch, host, ranks } => recorder.weights(replica, epoch, &host, &ranks),
        Stats::RoutingRefusals { epoch, refusals } => {
            recorder.routing_refusals(replica, epoch, refusals)
        }
        Stats::Conformance {
            epoch,
            host,
            checked,
        } => recorder.conformance(replica, epoch, &host, &checked),
        Stats::LivePages { epoch, pages } => {
            for (index, page) in pages.into_iter().enumerate() {
                let scheduler = u32::try_from(index).unwrap_or(u32::MAX);
                let at = record::Scheduler {
                    replica,
                    scheduler,
                    epoch,
                };
                recorder.attach_live_page(at, page);
            }
        }
        Stats::Ended { .. } => recorder.retire(),
    })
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
    /// The drafter released as a checkpoint of its own (`speculative_config.model`,
    /// `speculative_config.model_dir`).
    pub(crate) drafter: Option<Resolved>,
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
            drafter: locked(&self.drafter),
        }
    }

    /// Resolves `engine`'s speculative decoding configuration against these checkpoints:
    ///
    /// - replaces any stated drafter locator with the resolved local directory
    ///   (`SpeculativeConfig::resolve_drafter`);
    /// - when `[speculative_config]` was explicitly stated (`speculative_stated`) with
    ///   `num_speculative_tokens` omitted (`None`), resolves `num_speculative_tokens` from the
    ///   checkpoint's native draft block size (`drafter/config.json` `block_size` or
    ///   `model/config.json` `dspark_block_size`), refusing when none is declared;
    /// - applies the same resolution to any per-replica `replicas[*].speculative_config` override;
    /// - re-runs `SpeculativeConfig::check()` against the resolved token count.
    ///
    /// Every engine configuration the leader launches, records as an epoch's or moves a generation
    /// to resolves through this single path so launch, epoch status, and generation diffs agree.
    pub(crate) fn resolve_speculative(
        &self,
        engine: &mut proto::config::EngineConfig,
        speculative_stated: bool,
    ) -> anyhow::Result<()> {
        let model_dir = self.model.as_ref().map(|m| m.directory.as_path());
        if let Some(drafter) = &self.drafter {
            engine
                .speculative
                .resolve_drafter(drafter.directory.clone());
        }
        if speculative_stated && engine.speculative.num_speculative_tokens.is_none() {
            let drafter_dir = engine.speculative.drafter();
            let native = proto::checkpoint::speculative_block_size(model_dir, drafter_dir)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "`speculative_config` omits `num_speculative_tokens`, and the checkpoint \
                         declares no native speculative draft block size (`dspark_block_size` / \
                         drafter `block_size`): set `speculative_config.num_speculative_tokens` \
                         explicitly"
                    )
                })?;
            engine.speculative.num_speculative_tokens = Some(native);
        }
        engine.speculative.check().map_err(anyhow::Error::msg)?;

        let top_drafter = engine.speculative.drafter().map(Path::to_path_buf);
        for (index, replica) in engine.parallel.replicas.iter_mut().enumerate() {
            if let Some(spec) = &mut replica.speculative {
                if spec.num_speculative_tokens.is_none() {
                    let drafter_dir = spec.drafter().or(top_drafter.as_deref());
                    let native = proto::checkpoint::speculative_block_size(model_dir, drafter_dir)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "`replicas[{index}].speculative_config` omits \
                                 `num_speculative_tokens`, and the checkpoint declares no native \
                                 speculative draft block size: set `num_speculative_tokens` \
                                 explicitly"
                            )
                        })?;
                    spec.num_speculative_tokens = Some(native);
                }
                spec.check().map_err(anyhow::Error::msg)?;
            }
        }
        Ok(())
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
    download: &mut Option<download::Client>,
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
        None => download.insert(spawn_download()?),
    };
    let resolved = resolve_through_helper(client, locator, lookup, cancel)?
        .with_context(|| format!("the checkpoint `{locator}` resolved to nothing"))?;
    Ok(Some(resolved))
}

/// The pinned base release (`hf://<owner>/<name>@<revision>`) a layered modular pipeline
/// checkpoint continues, read from top-level JSON metadata files (`base_model_revision`): `None`
/// for a checkpoint whose metadata pins no base.
///
/// The pin is resolved as a Hub release alone: a checkpoint's own metadata never names a local
/// directory the deployment then reads.
///
/// # Errors
///
/// A top-level JSON metadata file that cannot be read, is not JSON, states `base_model_revision`
/// as anything other than a string, or disagrees with another top-level metadata file.
fn pipeline_base(directory: &Path) -> anyhow::Result<Option<String>> {
    let mut json_files = std::collections::BTreeSet::new();
    let entries = std::fs::read_dir(directory)
        .with_context(|| format!("reading checkpoint directory {}", directory.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("reading entry in {}", directory.display()))?;
        let path = entry.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) == Some("json")
            && entry
                .file_type()
                .map(|kind| kind.is_file() || kind.is_symlink())
                .unwrap_or(false)
        {
            json_files.insert(path);
        }
    }
    let mut found: Option<(PathBuf, String)> = None;
    for path in json_files {
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let manifest: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
        match manifest.get("base_model_revision") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::String(pin)) => {
                if let Some((prev_path, prev_pin)) = &found {
                    ensure!(
                        prev_pin == pin,
                        "{} and {} state conflicting `base_model_revision` values (`{prev_pin}` vs `{pin}`)",
                        prev_path.display(),
                        path.display()
                    );
                } else {
                    found = Some((path, pin.clone()));
                }
            }
            Some(other) => bail!(
                "{} states `base_model_revision` as {other}: state the pinned base release \
                 `hf://<owner>/<name>@<revision>`",
                path.display()
            ),
        }
    }
    Ok(found.map(|(_, pin)| pin))
}

/// Resolves every checkpoint `config` names through one `hlse-download` child (`download`,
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
    mut download: Option<download::Client>,
) -> anyhow::Result<Checkpoints> {
    let model = resolve_one(
        (
            config.checkpoint.model.as_deref(),
            config.checkpoint.model_dir.as_deref(),
        ),
        locks.model.as_deref(),
        &mut download,
        cancel,
    )?
    .context("the configuration names no model: state `model` or `model_dir`")?;
    let root = RootFile::of(&model.directory)
        .with_context(|| format!("reading the format of `{}`", crate::config::model(config)))?;
    let adapter = resolve_one(
        (
            config.checkpoint.lora.as_deref(),
            config.checkpoint.lora_dir.as_deref(),
        ),
        locks.adapter.as_deref(),
        &mut download,
        cancel,
    )?;

    // A drafter released as a checkpoint of its own is a transformers checkpoint: the engines
    // open its shard set and `config.json` as the model's `drafter` component.
    let (drafter_model, drafter_dir) = config
        .engine
        .speculative
        .as_ref()
        .map_or((None, None), |spec| {
            (spec.model.as_deref(), spec.model_dir.as_deref())
        });
    let drafter = resolve_one(
        (drafter_model, drafter_dir),
        locks.drafter.as_deref(),
        &mut download,
        cancel,
    )?;
    if let Some(drafter) = &drafter {
        let root = RootFile::of(&drafter.directory).with_context(|| {
            format!(
                "reading the format of the drafter checkpoint {}",
                drafter.directory.display()
            )
        })?;
        ensure!(
            root == RootFile::Config,
            "the drafter checkpoint {} is no transformers checkpoint: it holds no config.json",
            drafter.directory.display()
        );
    }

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
                None => download.insert(spawn_download()?),
            };
            let resolved = resolve_through_helper(client, &pin, Lookup::Pinned, cancel)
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
        drafter,
    })
}

/// Resolves every checkpoint `config` names, fetching what the local cache lacks, on the blocking
/// pool: each through its lock in `locks` (a revision's record, for a revision started again; empty
/// for a new revision) and otherwise through the reference `config` states.
///
/// Progress liveness is enforced by the `hlse-download` helper's progress-gated heartbeats
/// (`download::SILENCE`) rather than an artificial wall-clock transfer cap. Dropping the returned
/// future cancels the resolution: the download child is ended and reaped.
///
/// # Errors
///
/// As [`resolve_through`], including helper silence or cancellation.
pub(crate) async fn resolve_checkpoints(
    config: &Config,
    locks: &Locks,
) -> anyhow::Result<Checkpoints> {
    resolve_within(config, locks, None, None).await
}

/// [`resolve_checkpoints`] through `download`, the `hlse-download` child when one runs already,
/// with an optional outer wall-clock `deadline` (used by cancellation tests).
async fn resolve_within(
    config: &Config,
    locks: &Locks,
    deadline: Option<Duration>,
    download: Option<download::Client>,
) -> anyhow::Result<Checkpoints> {
    let (cancel, cancellation) =
        service::Cancel::new().context("creating the checkpoint resolution's cancellation")?;
    let (config, locks) = (config.clone(), locks.clone());
    let resolving = tokio::task::spawn_blocking(move || {
        resolve_through(&config, &locks, Some(&cancellation), download)
    });
    let resolved = match deadline {
        Some(deadline) => match tokio::time::timeout(deadline, resolving).await {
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
        },
        None => resolving.await,
    };
    // `cancel` lives in this future: dropping the future before the resolution ends cancels it.
    drop(cancel);
    resolved.context("the checkpoint resolution's thread failed")?
}

/// The media component this host installed (`service::program::MEDIA`), found from this
/// process's environment and executable: the lookup production passes to [`prepare_engine`].
pub(crate) fn installed_media() -> Result<PathBuf, service::program::Missing> {
    service::program::MEDIA.locate()
}

/// Resolves the deployment's `EngineConfig` from `config` and `stated` over its resolved
/// `checkpoints`, refusing options belonging to the wrong model kind and populating local
/// `config.json` defaults. It reads the resolved directories alone: nothing is resolved or
/// fetched again.
///
/// `media` finds the host's media component ([`installed_media`] on a serving host). Which
/// components a host installed is the host's environment, not the deployment's, so the caller
/// supplies the lookup; it is asked only for a video deployment, which is refused when it fails.
pub(crate) fn prepare_engine(
    config: &Config,
    stated: &ExplicitKeys,
    checkpoints: &Checkpoints,
    media: impl FnOnce() -> Result<PathBuf, service::program::Missing>,
) -> anyhow::Result<proto::config::EngineConfig> {
    let kind = checkpoints.kind();
    let label = match kind {
        ModelKind::Chat => "chat",
        ModelKind::Video => "video",
    };
    crate::config::refuse_foreign_options(stated, kind, label)?;

    // A video deployment's outputs are encoded and muxed, and its audio and video inputs probed
    // and decoded, by the media component, which is installed apart from HLSE
    // (`service::program::MEDIA`): a deployment this host could not serve is refused at its start
    // or update, naming how to install the component, rather than started to fail every request.
    // A chat deployment needs no media component: it carries no audio or video, and its image
    // inputs are read in the engine's process (`media::read::read_image`).
    if kind == ModelKind::Video {
        media().context("this host cannot serve a video deployment")?;
    }

    let mut engine = crate::config::engine_config(config)?;
    if kind == ModelKind::Chat {
        engine.model.generation_limits.max_logprobs = u32::MAX;
    }
    engine.model.root = checkpoints.root;
    // The drafter's lock is the revision's alone (`ModelConfig::locks`): a generation changes it.
    engine.model.locks = proto::checkpoint::Locks {
        drafter: None,
        ..checkpoints.locks()
    };
    checkpoints.resolve_speculative(&mut engine, config.engine.speculative.is_some())?;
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
    if engine.model.max_model_len == 0 {
        if kind == ModelKind::Chat
            && let Some(model) = &checkpoints.model
        {
            anyhow::bail!(
                "chat checkpoint {} declares no context length in `config.json` \
                 (`max_position_embeddings`, `text_config.max_position_embeddings`, etc.): \
                 set `max_model_len` explicitly",
                model.directory.display()
            );
        }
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
        if let Some(n) = proto::checkpoint::context_length(&val) {
            max_position_embeddings = n;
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

/// The engine configuration of each independent replica (or intra-host expert union) of `config`.
pub(crate) fn replica_configs(
    config: &proto::config::EngineConfig,
) -> anyhow::Result<Vec<proto::config::EngineConfig>> {
    config.expand_replicas()
}

/// The launch arguments of every replica of an epoch numbered `epoch`.
pub(crate) fn epoch_launches(
    config: &proto::config::EngineConfig,
    epoch: u64,
    revision: u64,
) -> anyhow::Result<Vec<proto::config::EngineArgs>> {
    let replicas = replica_configs(config)?;
    let mut scheduler_base = 0u32;
    let mut launches = Vec::with_capacity(replicas.len());
    for (ordinal, replica) in replicas.into_iter().enumerate() {
        let count = u32::try_from(replica.parallel.data_parallel_size.get())
            .context("replica scheduler count exceeds u32::MAX")?;
        let mut args = proto::config::EngineArgs::new(replica);
        args.epoch = epoch;
        args.revision = revision;
        args.replica = u32::try_from(ordinal).context("replica ordinal exceeds u32::MAX")?;
        args.scheduler_base = scheduler_base;
        scheduler_base = scheduler_base
            .checked_add(count)
            .context("global scheduler ordinal overflow")?;
        launches.push(args);
    }
    Ok(launches)
}

/// The deployment `config` describes, refused as a request when it does not resolve.
pub(crate) fn deployment(config: &Config) -> Result<crate::epoch::Epoch, UpdateError> {
    crate::epoch::Epoch::of(config.clone()).map_err(|error| {
        UpdateError::Refused(format!("the configuration does not resolve: {error:#}"))
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::time::Instant;

    use service::Connection;

    use super::*;

    /// A clock a test sets.
    struct Manual(std::sync::Mutex<std::time::SystemTime>);

    impl crate::observation::Clock for Manual {
        fn now(&self) -> std::time::SystemTime {
            *service::lock(&self.0)
        }
    }

    /// The `(replica, value)` of every series of `name` the Prometheus exposition of `recorder`'s
    /// store states, in order.
    fn exposed(recorder: &Recorder, name: &str) -> Vec<(String, f64)> {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
        let mut exposed: Vec<(String, f64)> = rows
            .iter()
            .filter(|row| row["name"] == name)
            .map(|row| {
                let replica = row["labels"]["replica"].as_str().unwrap_or_default();
                (replica.to_owned(), row["value"].as_f64().unwrap())
            })
            .collect();
        exposed.sort_by(|a, b| a.partial_cmp(b).unwrap());
        exposed
    }

    /// Once an engine ends, its epoch-scoped live target partition leaves `/metrics` in O(1)
    /// without disturbing surviving replicas or successor epochs, while SQL history retains every
    /// epoch's buckets.
    #[test]
    fn an_ended_engines_series_leave_the_exposition() {
        let origin = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(86_400);
        let clock = Arc::new(Manual(std::sync::Mutex::new(origin)));
        let tick = |seconds: u64| {
            *service::lock(&clock.0) = origin + std::time::Duration::from_secs(seconds);
        };
        let store = crate::observation::Store::new(
            Arc::clone(&clock) as Arc<dyn crate::observation::Clock>,
            crate::observation::Retention::default(),
        )
        .unwrap();
        let recorder = Recorder::new(store, 1);
        let observer = Arc::new(Observer::new(crate::updates::observe::span(
            &Config::default(),
        )));
        let report = |epoch: u64, running: u64, kv_pages: u64| Stats::Scheduler {
            epoch,
            scheduler: 0,
            stats: Box::new(proto::report::SchedulerStats {
                revision: 1,
                num_running_reqs: running,
                num_admitted_reqs: 2,
                device_pages: proto::report::Pages {
                    used: kv_pages,
                    capacity: 100,
                    reclaimable: 0,
                    positions: 0,
                },
                ..proto::report::SchedulerStats::default()
            }),
        };

        let first = stats_sink(Arc::clone(&observer), recorder.clone(), 0);
        let lost = stats_sink(Arc::clone(&observer), recorder.clone(), 1);
        tick(1);
        first(report(1, 3, 30));
        lost(report(1, 5, 50));
        tick(2);
        lost(Stats::Ended { epoch: 1 });
        let running = "hlse_scheduler_running_requests";
        let admitted = "hlse_scheduler_admitted_requests_total";
        assert_eq!(exposed(&recorder, running), [("0".to_owned(), 3.0)]);
        assert_eq!(
            exposed(&recorder, admitted),
            [("0".to_owned(), 2.0), ("1".to_owned(), 2.0)]
        );
        // Replica 0's device tier and its empty host tier.
        assert_eq!(
            exposed(&recorder, "hlse_kv_cache_used_pages"),
            [("0".to_owned(), 0.0), ("0".to_owned(), 30.0)]
        );

        // Overlapping relaunch on replica 1 (epoch 2 replaced by epoch 3): retiring epoch 2
        // drops its gauges immediately while folding retired counters so `/metrics` totals stay
        // strictly monotonic (epoch 1 + epoch 2 = 4.0 retired, epoch 3 = 2.0 live -> sum 6.0).
        let replaced = stats_sink(Arc::clone(&observer), recorder.clone(), 1);
        let relaunched = stats_sink(Arc::clone(&observer), recorder.clone(), 1);
        tick(3);
        replaced(report(2, 7, 70));
        tick(4);
        relaunched(report(3, 1, 10));
        tick(5);
        replaced(Stats::Ended { epoch: 2 });
        assert_eq!(
            exposed(&recorder, running),
            [("0".to_owned(), 3.0), ("1".to_owned(), 1.0)]
        );
        assert_eq!(
            exposed(&recorder, admitted),
            [
                ("0".to_owned(), 2.0),
                ("1".to_owned(), 2.0),
                ("1".to_owned(), 4.0),
            ]
        );
        assert_eq!(
            recorder
                .store()
                .stats()
                .series(admitted)
                .label("replica", "1")
                .window(Duration::from_secs(60))
                .sum(),
            Some(6.0)
        );

        tick(6);
        first(Stats::Ended { epoch: 1 });
        relaunched(Stats::Ended { epoch: 3 });
        assert!(exposed(&recorder, running).is_empty());
        assert_eq!(
            exposed(&recorder, admitted),
            [("0".to_owned(), 2.0), ("1".to_owned(), 6.0)]
        );
        assert!(exposed(&recorder, "hlse_kv_cache_used_pages").is_empty());
    }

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

    /// A download client over the resolution service `hlse-download` runs
    /// (`::download::Service`), served on a thread of this test over a socketpair and reading the
    /// Hugging Face cache `hub` alone, offline; a `sleep` stands for the child process the client
    /// supervises.
    fn resolving_in(hub: &Path) -> download::Client {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let theirs = Connection::new(theirs).unwrap();
        let settings = ::download::HubSettings {
            cache: hub.to_path_buf(),
            fallback_caches: Vec::new(),
            endpoint: None,
            token: None,
            offline: true,
            timeout: Duration::from_secs(10),
            listing_timeout: Duration::from_secs(10),
            retry: ::download::RetryConfig::default(),
        };
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            // The service ends once the client closes its end.
            ::download::Service::with_hub(settings)
                .serve(theirs, None, &runtime)
                .unwrap();
        });

        let child = Command::new("sleep").arg("600").spawn().unwrap();
        download::Client::attach(child, Connection::new(ours).unwrap()).unwrap()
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
        let mut config = crate::test_support::default_config();
        config.checkpoint.model_dir = Some(directory.to_path_buf());
        config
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

    /// The lookup of a host that installed the media component, for the launches these tests
    /// prepare: the path is never started here. A host without the component refuses a video
    /// deployment's start, which `cli/tests/it/media.rs` exercises through the executable.
    fn media_installed() -> Result<PathBuf, service::program::Missing> {
        Ok(PathBuf::from(service::program::MEDIA.name))
    }

    /// The model's kind follows the format its root file states, whatever options the deployment
    /// states: a modular pipeline launches as a video model, and a transformers checkpoint as a
    /// chat model even beside video options it does not state.
    #[test]
    fn a_launch_serves_the_kind_its_checkpoint_format_states() {
        let stated = ExplicitKeys::from_paths(Vec::new());

        let pipeline = holding(&[("modular_model_index.json", PIPELINE_INDEX)]);
        let config = serving_directory(pipeline.path());
        let checkpoints = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert_eq!(checkpoints.kind(), ModelKind::Video);
        let engine = prepare_engine(&config, &stated, &checkpoints, media_installed).unwrap();
        assert_eq!(engine.model.root, Some(RootFile::ModularIndex));
        assert_eq!(engine.model.model, pipeline.path().to_string_lossy());
        assert!(
            engine.model.locks.is_empty(),
            "a directory read in place has no lock"
        );

        let chat = holding(&[(
            "config.json",
            r#"{"architectures": ["Qwen3ForCausalLM"], "max_position_embeddings": 32768}"#,
        )]);
        let mut config = serving_directory(chat.path());
        config.checkpoint.video.max_seconds = Some(5.0);
        let checkpoints = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert_eq!(checkpoints.kind(), ModelKind::Chat);
        let engine = prepare_engine(&config, &stated, &checkpoints, media_installed).unwrap();
        assert_eq!(engine.model.root, Some(RootFile::Config));
        assert_eq!(engine.model.generation_limits.max_logprobs, u32::MAX);
    }

    /// A pipeline export's contract is read for the base release it pins only when it reads:
    /// one that is not JSON, or states its pin as anything but a locator, fails the resolution
    /// rather than serving the export without its base; one that pins none serves no base.
    #[test]
    fn a_contract_that_does_not_read_fails_the_resolution() {
        for (contract, refusal) in [
            ("{ not json", "pipeline_inference.json"),
            (r#"{"base_model_revision": 7}"#, "base_model_revision"),
        ] {
            let export = holding(&[
                ("modular_model_index.json", PIPELINE_INDEX),
                ("pipeline_inference.json", contract),
            ]);
            let config = serving_directory(export.path());
            let error = resolve_through(&config, &Locks::default(), None, None).unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains(refusal), "{contract}: {error}");
        }

        let export = holding(&[
            ("modular_model_index.json", PIPELINE_INDEX),
            ("pipeline_inference.json", r#"{"task": "t2av"}"#),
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
                "pipeline_inference.json",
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
        let mut config = crate::test_support::default_config();
        config.checkpoint.model = Some("Org/Export".to_owned());
        config.checkpoint.lora = Some("Org/Adapter/vsa".to_owned());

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
            drafter: None,
        };
        assert_eq!(resolved.locks(), locks);
        let launch = prepare_engine(
            &config,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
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

    /// A drafter released as a checkpoint of its own resolves as the model does: a repository
    /// to the snapshot of the commit its revision names, locked for the revision, which a restart
    /// serves again once the branch moved on, and a directory in place, without a lock. The
    /// launch names the directory its engines open the drafter from, and the drafter's lock is
    /// the revision's alone. A drafter directory that holds no `config.json` is refused.
    #[test]
    fn a_separate_drafter_resolves_as_the_model_does() {
        let hub = tempfile::tempdir().unwrap();
        let (first, second) = (
            "1111111111111111111111111111111111111111",
            "2222222222222222222222222222222222222222",
        );
        let drafter_files = [("config.json", r#"{"architectures": ["DSparkDraftModel"]}"#)];
        let target = holding(&[(
            "config.json",
            r#"{"architectures": ["Qwen3ForCausalLM"], "max_position_embeddings": 32768}"#,
        )]);
        let pinned = publish(hub.path(), "Org/Drafter", (first, None), &drafter_files);
        let mut config = serving_directory(target.path());
        config.engine.speculative = Some(proto::config::SpeculativeConfig {
            num_speculative_tokens: Some(7),
            model: Some("Org/Drafter".to_owned()),
            ..proto::config::SpeculativeConfig::default()
        });

        let resolved = resolve_through(
            &config,
            &Locks::default(),
            None,
            Some(resolving_in(hub.path())),
        )
        .unwrap();
        let locks = Locks {
            drafter: Some(format!("hf://Org/Drafter@{first}")),
            ..Locks::default()
        };
        assert_eq!(resolved.locks(), locks);
        let launch = prepare_engine(
            &config,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.num_speculative_tokens, Some(7));
        assert_eq!(launch.speculative.drafter(), Some(pinned.as_path()));
        assert_eq!(launch.speculative.model, None);
        assert_eq!(
            launch.graph_options().drafter,
            Some(pinned.to_string_lossy().into_owned())
        );
        assert!(launch.model.locks.is_empty(), "{:?}", launch.model.locks);

        // The branch moves on: the revision's lock serves the snapshot it resolved to.
        publish(hub.path(), "Org/Drafter", (second, None), &drafter_files);
        let restored =
            resolve_through(&config, &locks, None, Some(resolving_in(hub.path()))).unwrap();
        assert_eq!(restored, resolved);

        let local = holding(&drafter_files);
        let spec = config.engine.speculative.as_mut().unwrap();
        spec.model = None;
        spec.model_dir = Some(local.path().to_path_buf());
        let resolved = resolve_through(&config, &Locks::default(), None, None).unwrap();
        assert!(
            resolved.locks().is_empty(),
            "a directory read in place has no lock"
        );
        let launch = prepare_engine(
            &config,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.drafter(), Some(local.path()));

        let weights_alone = holding(&[("model.safetensors", "")]);
        config.engine.speculative.as_mut().unwrap().model_dir =
            Some(weights_alone.path().to_path_buf());
        let error = resolve_through(&config, &Locks::default(), None, None).unwrap_err();
        assert!(format!("{error:#}").contains("drafter"), "{error:#}");
    }

    #[test]
    fn speculative_tokens_opt_in_resolves_native_checkpoint_block_size() {
        let embedded = holding(&[(
            "config.json",
            r#"{"architectures": ["DeepseekV41ForCausalLM"], "max_position_embeddings": 1048576, "text_config": {"dspark_block_size": 5}}"#,
        )]);
        let drafter = holding(&[(
            "config.json",
            r#"{"architectures": ["DSparkDraftModel"], "block_size": 8}"#,
        )]);
        let plain = holding(&[(
            "config.json",
            r#"{"architectures": ["Qwen3ForCausalLM"], "max_position_embeddings": 32768}"#,
        )]);

        // 1. Omitted `[speculative_config]` stays disabled (`0`) even when the model declares
        //    `dspark_block_size`.
        let omitted = serving_directory(embedded.path());
        let resolved = resolve_through(&omitted, &Locks::default(), None, None).unwrap();
        let launch = prepare_engine(
            &omitted,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.num_speculative_tokens, None);
        assert_eq!(launch.graph_options().num_speculative_tokens, 0);

        // 2. Opt-in `[speculative_config]` with omitted `num_speculative_tokens` resolves from
        //    `text_config.dspark_block_size`.
        let mut opt_in = serving_directory(embedded.path());
        opt_in.engine.speculative = Some(proto::config::SpeculativeConfig::default());
        let launch = prepare_engine(
            &opt_in,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.num_speculative_tokens, Some(5));
        assert_eq!(launch.graph_options().num_speculative_tokens, 5);

        // 3. Explicit `num_speculative_tokens = 0` disables speculation without overwriting from
        //    checkpoint metadata.
        let mut disabled = serving_directory(embedded.path());
        disabled.engine.speculative = Some(proto::config::SpeculativeConfig {
            num_speculative_tokens: Some(0),
            ..proto::config::SpeculativeConfig::default()
        });
        let launch = prepare_engine(
            &disabled,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.num_speculative_tokens, Some(0));
        assert_eq!(launch.graph_options().num_speculative_tokens, 0);

        // 4. Standalone drafter checkpoint resolves from `drafter/config.json:block_size`.
        let mut with_drafter = serving_directory(embedded.path());
        with_drafter.engine.speculative = Some(proto::config::SpeculativeConfig {
            model_dir: Some(drafter.path().to_path_buf()),
            ..proto::config::SpeculativeConfig::default()
        });
        let drafter_resolved =
            resolve_through(&with_drafter, &Locks::default(), None, None).unwrap();
        let launch = prepare_engine(
            &with_drafter,
            &ExplicitKeys::from_paths(Vec::new()),
            &drafter_resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.speculative.num_speculative_tokens, Some(8));
        assert_eq!(launch.graph_options().num_speculative_tokens, 8);

        // 5. Synthetic acceptance length is re-validated against the resolved native block size.
        let mut bad_synth = serving_directory(embedded.path());
        bad_synth.engine.speculative = Some(proto::config::SpeculativeConfig {
            rejection_sample_method: hlse::progress::Rule::Synthetic,
            synthetic_acceptance_length: Some(7.0),
            ..proto::config::SpeculativeConfig::default()
        });
        let err = prepare_engine(
            &bad_synth,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("[1, 6]"), "{err:#}");

        // 6. Opt-in `[speculative_config]` without `num_speculative_tokens` on a checkpoint that
        //    declares no native block size is refused cleanly.
        let mut missing_native = serving_directory(plain.path());
        missing_native.engine.speculative = Some(proto::config::SpeculativeConfig::default());
        let plain_resolved =
            resolve_through(&missing_native, &Locks::default(), None, None).unwrap();
        let err = prepare_engine(
            &missing_native,
            &ExplicitKeys::from_paths(Vec::new()),
            &plain_resolved,
            media_installed,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("num_speculative_tokens"),
            "{err:#}"
        );
    }

    #[test]
    fn chat_checkpoint_without_context_length_fails_closed_unless_max_model_len_is_set() {
        let missing_ctx = holding(&[("config.json", r#"{"architectures": ["Qwen3ForCausalLM"]}"#)]);
        let config = serving_directory(missing_ctx.path());
        let resolved = resolve_through(&config, &Locks::default(), None, None).unwrap();

        // 1. Omitted `max_model_len` on a chat checkpoint declaring no context length fails
        //    closed rather than silently falling back to 8192.
        let err = prepare_engine(
            &config,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("max_model_len"), "{message}");
        assert!(
            message.contains(&missing_ctx.path().display().to_string()),
            "{message}"
        );

        // 2. Setting `max_model_len` explicitly overrides the missing checkpoint field.
        let mut explicit = serving_directory(missing_ctx.path());
        explicit.checkpoint.max_model_len = std::num::NonZeroU32::new(4096);
        let launch = prepare_engine(
            &explicit,
            &ExplicitKeys::from_paths(Vec::new()),
            &resolved,
            media_installed,
        )
        .unwrap();
        assert_eq!(launch.model.max_model_len, 4096);

        // 3. Nested multimodal/LLM context length keys still resolve automatically.
        let nested_ctx = holding(&[(
            "config.json",
            r#"{"architectures": ["BagelForCausalLM"], "llm_config": {"max_position_embeddings": 32768}}"#,
        )]);
        let nested_cfg = serving_directory(nested_ctx.path());
        let nested_res = resolve_through(&nested_cfg, &Locks::default(), None, None).unwrap();
        let nested_launch = prepare_engine(
            &nested_cfg,
            &ExplicitKeys::from_paths(Vec::new()),
            &nested_res,
            media_installed,
        )
        .unwrap();
        assert_eq!(nested_launch.model.max_model_len, 32768);
    }

    /// A stand-in for `hlse-download` that takes its channel and never answers, recording
    /// its pid.
    fn silent_child(directory: &Path) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;

        let script = directory.join("hlse-download");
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
    fn spawn_stand_in(script: &Path) -> download::Client {
        for _ in 0..100 {
            match download::Client::spawn(Command::new(script)) {
                Ok(client) => return client,
                Err(error) if error.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("spawning the stand-in download helper: {error}"),
            }
        }
        panic!("the stand-in download helper stayed busy");
    }

    /// Whether the process `pid` names is gone, reaped included: a zombie still has its entry.
    fn reaped(pid_file: &Path) -> bool {
        let pid = std::fs::read_to_string(pid_file).unwrap();
        !Path::new("/proc").join(pid.trim()).exists()
    }

    /// A fetch whose download child goes on resolving past the fetch's deadline (here: a child
    /// that reports nothing, whose silence bound is a minute away) fails at the deadline, and its
    /// child is ended and reaped.
    #[tokio::test]
    async fn a_fetch_past_its_deadline_fails_and_ends_its_download_child() {
        let directory = tempfile::tempdir().unwrap();
        let (script, pid) = silent_child(directory.path());
        let client = spawn_stand_in(&script);
        let mut config = Config::default();
        config.checkpoint.model = Some("Org/Model".to_owned());
        let started = Instant::now();
        let fetched = resolve_within(
            &config,
            &Locks::default(),
            Some(Duration::from_millis(300)),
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
}
