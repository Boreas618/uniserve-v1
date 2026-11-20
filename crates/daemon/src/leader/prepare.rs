//! Model preparation, processor binding, and replica launch configuration.
//!
//! Pure configuration-to-launch and checkpoint-comparison helpers shared by the leader's
//! start, handoff adoption, and update paths, independent of live replicas.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::Context as _;
use tracing::info;

use crate::api::input::video::VideoService;
use crate::api::input::{FamilyBinding, ModelFiles, Processor};
use crate::api::model::ModelConfig;
use crate::api::processing::Processors;
use crate::config::{Config, Stated};
use crate::engine::client::{EngineCapabilities, Stats, StatsSink};
use crate::observation::record::{self, Recorder};
use crate::updates::UpdateError;
use crate::updates::observe::Observer;

/// The id of scheduler `scheduler` of engine `ordinal` among the deployment's replicas, which
/// the `replica` label names it by: the deployment's index of the scheduler. An engine of several
/// schedulers is the deployment's one engine (an expert union), whose schedulers are numbered as
/// the deployment's; every other engine runs one scheduler, numbered as the engine.
pub(crate) fn replica_id(ordinal: usize, scheduler: u32) -> u32 {
    u32::try_from(ordinal)
        .unwrap_or(u32::MAX)
        .saturating_add(scheduler)
}

/// Records what replica `replica`'s engine reports into the deployment's observation store
/// through `recorder`: each scheduler's statistics, also read by `observer` for each epoch's
/// rates, and its main process's allocators. A scheduler's rows are labelled with its replica's
/// id ([`replica_id`]), which the `replica` label names it by.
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

/// The processors `config`'s requests are processed with: the built-in processor over the
/// families this executable serves (`processing::FAMILIES`), and the processors the deployment's
/// module registers, which is built and loaded off the runtime's threads.
///
/// # Errors
///
/// Fails when the deployment's module does not build or load.
pub(crate) async fn processors(config: &Config) -> anyhow::Result<Arc<Processors>> {
    let package = config.package.clone();
    let processors = tokio::task::spawn_blocking(move || {
        Processors::load(&processing::FAMILIES, package.as_ref())
    })
    .await
    .context("loading the deployment's processors did not complete")??;
    info!(
        processors = processors.identity(),
        families = processors.family_count(),
        "the deployment's request side is loaded"
    );
    Ok(processors)
}

/// What a leader prepares before it has an engine: the model's files as
/// request processing loads them, and the deployment's engine
/// configuration with the facts those files determine.
///
/// # Errors
///
/// Fails when the model assets cannot be resolved, when an option of
/// another model family was stated, or when the options do not resolve into
/// an engine configuration.
pub(crate) async fn prepare(
    processors: &Arc<Processors>,
    config: &Config,
    stated: &Stated,
) -> anyhow::Result<(ModelFiles, proto::config::EngineConfig)> {
    // The process's one view of the Hugging Face Hub, from the standard environment, through
    // which every repository the deployment states is resolved.
    let hub = crate::api::model::assets::Hub::from_env()?;
    let loaded = ModelFiles::load(
        &hub,
        &crate::api::model::assets::model_source(config)?,
        crate::api::model::assets::adapter_source(config)?.as_ref(),
        config.max_model_len,
        &config.chat_config,
        &config.mm_processor_kwargs,
        processors,
    )
    .await
    .with_context(|| {
        format!(
            "failed to resolve model assets for `{}`",
            crate::config::model(config)
        )
    })?;
    // Options of another model family than the served one are refused
    // rather than ignored.
    crate::config::refuse_foreign_options(stated, &loaded.config.family)?;
    let model_config = &loaded.config;
    let checkpoint = &loaded.checkpoint;
    let max_model_len = model_config.max_model_len;

    // The options state the scheduler and the rank layout; the loaded model
    // completes what it determines, a media pipeline's prompt length
    // included, which its deployment must state (`ModelConfig::from_pipeline`).
    let mut engine = crate::config::engine_config(config)?;
    let control_tokens = special_token_ids(model_config);
    let model = &mut engine.model;
    // The engines open the checkpoint where it was resolved: its directory, the release a
    // layered checkpoint continues, and the adapter's directory.
    model.model = utf8(checkpoint.directory.clone())?;
    model.base = checkpoint.base.clone().map(utf8).transpose()?;
    model.lora_path = checkpoint.adapter.clone().map(utf8).transpose()?;
    model.max_model_len = max_model_len;
    model.generation_limits = model_config.generation_limits();
    model.bos = control_tokens.bos;
    model.eos = control_tokens.eos;
    // Video workers prepare exactly the configured sizes, refusing one
    // their model does not generate, and report them back as the only
    // sizes requests may target; the family states the sizes and the
    // longest output a configuration leaves unset. Another family's
    // configuration states no `video_config` (`refuse_foreign_options`).
    if let Some(pipeline) = model_config.video() {
        let video = &mut engine.video;
        video
            .sizes
            .get_or_insert_with(|| pipeline.default_sizes.clone());
        video
            .max_seconds
            .get_or_insert(pipeline.default_max_seconds);
    }

    Ok((loaded, engine))
}

/// The request processor of `model`'s files under `config`, bound to what the
/// engine capabilities `capabilities` describe started with the arguments `served`:
/// the tokenizer, the chat renderer and the images it lowers, or the video service
/// its denoiser declares, and the limits its workers report.
///
/// # Errors
///
/// Fails when the model cannot be bound to the capabilities the engine's workers report.
pub(crate) fn processor_of(
    config: &Config,
    model: ModelFiles,
    capabilities: &EngineCapabilities,
    served: &proto::config::EngineArgs,
) -> anyhow::Result<Processor> {
    let ModelFiles {
        config: model_config,
        tokenizer,
        binding,
        checkpoint: _,
    } = model;

    // A video checkpoint serves what its placed denoiser declares in the worker handshake:
    // its family binds to the description, and its requests are processed through the
    // binding's video service.
    let (binding, video) = match binding {
        FamilyBinding::Chat(binding) => (binding, None),
        FamilyBinding::Video { processors, bind } => {
            anyhow::ensure!(
                !capabilities.video_denoiser.is_empty(),
                "the video worker reported no video denoiser"
            );
            let video = scheduling::processing::video::Binding {
                description: capabilities.video_denoiser.clone(),
                max_seconds: served
                    .engine_config
                    .video
                    .max_seconds
                    .context("the leader states a video deployment's longest output")?,
            };
            let bind = scheduling::processing::Bind {
                video: Some(video),
                ..*bind
            };
            let binding = processors
                .bind(bind, Arc::clone(&tokenizer), None)
                .context("binding the video processor")?;
            let service = VideoService::new(Arc::clone(&binding), &config.media_config)
                .context("failed to bind the video service")?;
            (binding, Some(service))
        }
    };

    Processor::new(
        model_config,
        tokenizer,
        binding,
        video,
        capabilities.limits.clone(),
    )
    .context("failed to bind the configured model description")
}

/// The hosts the processes of an epoch of `config` run on, each once, in the order its replicas
/// and their worlds name them: every replica's scheduler node and its peers'
/// ([`crate::engine::control::world_hosts`]).
///
/// # Errors
///
/// Fails when the worker groups do not form equal replicas or a replica's ranks cannot be placed.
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

/// The engine configuration of each data-parallel replica of `config`: independent replicas each
/// run their own engine process on their own worker groups, while schedulers that share their
/// experts in an expert union stay in one ([`proto::config::EngineConfig::expert_union`]).
/// Replicas whose experts are sharded over each one's own tensor-parallel ranks are independent
/// and keep the flag.
///
/// Each independent replica's engine host is the host of its first rank: its scheduler node
/// holds its rank 0 and its schedulers ([`crate::engine::control::world_hosts`]), so a replica
/// the deployment places on another host (`device_config.worker_hosts`) runs its engine there.
///
/// # Errors
///
/// Fails when the worker groups do not form equal replicas.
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

/// The launch arguments of every replica of an epoch numbered `epoch`: each replica's engine
/// configuration ([`replica_configs`]), every one stating the epoch's one number.
///
/// # Errors
///
/// Fails as [`replica_configs`] fails.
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

/// The deployment `config` describes, refused as a request when it does not resolve: its
/// deployment file does not read or does not place.
pub(crate) fn deployment(config: &Config) -> Result<crate::epoch::Epoch, UpdateError> {
    crate::epoch::Epoch::of(config.clone()).map_err(|error| {
        UpdateError::Refused(format!("the configuration does not resolve: {error:#}"))
    })
}

/// Whether the daemon processes requests for the checkpoint in the directory `path` as it does
/// for the served checkpoint in the directory `served`, whose family among `processors` both
/// must declare: the files its family reads to process a request, each the same in both, byte
/// for byte, and published by both or by neither.
///
/// # Errors
///
/// The reason the checkpoints differ, or the reason a checkpoint's files cannot be resolved or
/// read.
pub(crate) async fn same_processing(
    processors: &Processors,
    served: &str,
    path: &str,
) -> Result<(), String> {
    let declared = |directory: &str| {
        crate::api::model::assets::declared_family(std::path::Path::new(directory), processors)
            .map_err(|error| format!("resolving the family of {directory}: {error}"))
    };
    let family = declared(served)?;
    let other = declared(path)?;
    if other.id != family.id {
        return Err(format!(
            "the checkpoint at {path} is a {} model, not a {} model as the served one: deploy it \
             instead",
            other.id, family.id
        ));
    }
    match &family.serving {
        scheduling::processing::Serving::Video(video) => same_pipeline(
            family.root,
            &video.processing_parts,
            std::path::Path::new(served),
            std::path::Path::new(path),
        ),
        scheduling::processing::Serving::Chat { files } => same_model_files(files, served, path),
    }
}

/// [`same_processing`] for a chat checkpoint: the files of it request processing reads, as its
/// family declares them (`declared`), and its tokenizer.
fn same_model_files(
    declared: &[scheduling::processing::CheckpointFile],
    served: &str,
    path: &str,
) -> Result<(), String> {
    use crate::api::model::assets::ChatFiles;

    let locate = |directory: &str| {
        ChatFiles::locate(std::path::Path::new(directory), declared)
            .map_err(|error| format!("resolving the files of {directory}: {error}"))
    };
    let (old, new) = (locate(served)?, locate(path)?);
    let listed = |files: &ChatFiles| -> BTreeMap<String, std::path::PathBuf> {
        files.processing_files().into_iter().collect()
    };
    let (old, new) = (listed(&old), listed(&new));
    let names: BTreeSet<&String> = old.keys().chain(new.keys()).collect();
    for name in names {
        if read_published(old.get(name).map(std::path::PathBuf::as_path))?
            != read_published(new.get(name).map(std::path::PathBuf::as_path))?
        {
            return Err(format!(
                "the checkpoint at {path} has another {name} than the served model, which \
                 changes how requests are processed: deploy it instead"
            ));
        }
    }
    Ok(())
}

/// The contents of `file`, `None` when the checkpoint publishes none.
fn read_published(file: Option<&std::path::Path>) -> Result<Option<Vec<u8>>, String> {
    file.map(|file| std::fs::read(file).map_err(|error| format!("{}: {error}", file.display())))
        .transpose()
}

/// The files of the directory `directory` by name, `None` when the checkpoint has no such
/// directory.
fn part_files(
    directory: &std::path::Path,
) -> Result<Option<BTreeMap<std::ffi::OsString, std::path::PathBuf>>, String> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("{}: {error}", directory.display())),
    };
    let mut files = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("{}: {error}", directory.display()))?;
        files.insert(entry.file_name(), entry.path());
    }
    Ok(Some(files))
}

/// [`same_processing`] for a diffusers checkpoint: the same pipeline index, and in every part of
/// `parts` the same files, compared both ways.
fn same_pipeline(
    index: scheduling::processing::RootFile,
    parts: &[String],
    served: &std::path::Path,
    path: &std::path::Path,
) -> Result<(), String> {
    // A part is compared by the files its directory holds, which a checkpoint states only where
    // it lies: one named by its repository is resolved file by file, never listed.
    for root in [served, path] {
        if !root.is_dir() {
            return Err(format!(
                "{} is no checkpoint directory: a pipeline's parts are compared where they lie",
                root.display()
            ));
        }
    }
    let published = |root: &std::path::Path| {
        let file = root.join(index.name());
        read_published(file.is_file().then_some(file.as_path()))
    };
    if published(served)? != published(path)? {
        return Err(format!(
            "the checkpoint at {} states other parts than the served model: deploy it instead",
            path.display()
        ));
    }
    for part in parts {
        let (old, new) = (
            part_files(&served.join(part))?,
            part_files(&path.join(part))?,
        );
        let differs = match (old, new) {
            (None, None) => None,
            (Some(old), Some(new)) => {
                let names: BTreeSet<_> = old.keys().chain(new.keys()).collect();
                let mut differs = None;
                for name in names {
                    let old = read_published(old.get(name).map(std::path::PathBuf::as_path))?;
                    let new = read_published(new.get(name).map(std::path::PathBuf::as_path))?;
                    if old != new {
                        differs = Some(format!("{part}/{}", name.to_string_lossy()));
                        break;
                    }
                }
                differs
            }
            _ => Some((*part).to_owned()),
        };
        if let Some(file) = differs {
            return Err(format!(
                "the checkpoint at {} has another {file} than the served model, which changes \
                 how requests are processed: deploy it instead",
                path.display()
            ));
        }
    }
    Ok(())
}

/// The control tokens a model's engine schedules with.
struct SpecialTokenIds {
    bos: u32,
    eos: Vec<u32>,
}

/// A resolved checkpoint directory as the engine configuration states it.
///
/// # Errors
///
/// Fails for a directory whose path is not UTF-8.
fn utf8(directory: std::path::PathBuf) -> anyhow::Result<String> {
    directory.into_os_string().into_string().map_err(|path| {
        anyhow::anyhow!(
            "the checkpoint directory {} is not UTF-8, which the engines' configuration states \
             paths in",
            std::path::Path::new(&path).display()
        )
    })
}

/// Resolves the control tokens the engine uses for the loaded model.
///
/// `bos` is `0`: no profile the daemon serves states one, and the engine
/// reads `0` as "no such token". The EOS list
/// is the model's complete EOS set with the primary EOS placed first (and
/// added when the set lacks it). The order matters to the engine scheduler,
/// which substitutes `eos[0]` for the token of a completion that commits
/// none. The primary EOS is `ModelConfig::primary_eos_token_id`; without it
/// the list keeps the set's ascending order.
fn special_token_ids(model: &ModelConfig) -> SpecialTokenIds {
    let primary_eos = model.primary_eos_token_id;
    let mut eos = model.eos_token_ids.iter().copied().collect::<Vec<_>>();
    if let Some(primary_eos) = primary_eos {
        eos.retain(|value| *value != primary_eos);
        eos.insert(0, primary_eos);
    }
    SpecialTokenIds { bos: 0, eos }
}
