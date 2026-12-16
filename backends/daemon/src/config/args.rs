//! A package's options (`[package.metadata.hlse]`) as a [`Config`]: parsing them, the option
//! paths they state, and printing a configuration back as that table.
//!
//! The table is deserialized once, so every option is checked by its own type and an error names
//! the option's path. An option the table does not state takes its default.

use std::collections::BTreeSet;

use anyhow::{Context as _, anyhow};
use toml::{Table, Value};

use super::Config;

/// The configuration paths a package's options state: every table and option it names,
/// rather than leaves at its default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExplicitKeys(BTreeSet<String>);

impl ExplicitKeys {
    /// Collects the paths of every key of `tree`, tables and options alike.
    fn of(tree: &Table) -> Self {
        fn collect(table: &Table, prefix: &str, paths: &mut BTreeSet<String>) {
            for (key, value) in table {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                if let Value::Table(table) = value {
                    collect(table, &path, paths);
                }
                paths.insert(path);
            }
        }

        let mut paths = BTreeSet::new();
        collect(tree, "", &mut paths);
        Self(paths)
    }

    /// The stated paths, as an exec hands them to the next image.
    pub fn paths(&self) -> Vec<String> {
        self.0.iter().cloned().collect()
    }

    /// The statement of `paths`, as [`ExplicitKeys::paths`] gave them.
    pub fn from_paths(paths: Vec<String>) -> Self {
        Self(paths.into_iter().collect())
    }

    /// Whether the option or table at `path` was stated.
    pub fn contains(&self, path: &str) -> bool {
        self.0.contains(path)
    }
}

/// A TOML tree of options as `T`; a key no option takes is refused by the option types, by its
/// path.
fn deserialize_options<T: serde::de::DeserializeOwned>(tree: Table) -> anyhow::Result<T> {
    serde_path_to_error::deserialize(Value::Table(tree))
        .map_err(|error| invalid_option(&error.path().to_string(), error.into_inner()))
}

/// The error of an option at `path` (`.` for the whole configuration) that does not read.
fn invalid_option(path: &str, cause: toml::de::Error) -> anyhow::Error {
    if path == "." {
        anyhow!("invalid configuration: {cause}")
    } else {
        anyhow!("invalid option `{path}`: {cause}")
    }
}

/// The configuration `text`, a table of options in TOML, states, with the paths it states.
///
/// # Errors
///
/// Fails when `text` is not TOML, or names an unknown option or a value its option does not
/// take; the message names the option's path.
pub fn parse(text: &str) -> anyhow::Result<(Config, ExplicitKeys)> {
    let tree = text.parse::<Table>().context("parsing the options")?;
    parse_table(tree)
}

/// Options a package may no longer state, each with what takes its place: a package that states
/// one is refused with that statement rather than read as an unknown option.
const REMOVED_OPTIONS: [(&str, &str); 1] = [(
    "sanitizer_config.memory_limit",
    "the sanitizer reserves exactly the device memory each verification needs, and the Storage \
     Server admits it against the GPU's room",
)];

/// The configuration the table of options `tree` states, with the paths it states.
///
/// # Errors
///
/// Fails when `tree` names an unknown or a removed option ([`REMOVED_OPTIONS`]) or a value its
/// option does not take; the message names the option's path.
pub fn parse_table(tree: Table) -> anyhow::Result<(Config, ExplicitKeys)> {
    let stated = ExplicitKeys::of(&tree);
    if let Some((path, instead)) = REMOVED_OPTIONS
        .iter()
        .find(|(path, _)| stated.contains(path))
    {
        return Err(anyhow!(
            "the option `{path}` was removed: {instead}; remove it from the package"
        ));
    }
    let config: Config = deserialize_options(tree)?;
    Ok((config, stated))
}

/// The configuration `text` states, as an image of the daemon printed it ([`printed`]) for the
/// next image of a hot restart or the leader a handover makes: an option this image no longer
/// has is skipped instead of refused ([`service::lenient`]), since the image that printed it
/// accepted it. A package's options are read strictly instead ([`parse`]).
///
/// # Errors
///
/// Fails when `text` is not TOML, or states a value its option does not take; the message names
/// the option's path.
pub fn parse_printed(text: &str) -> anyhow::Result<Config> {
    let tree = text.parse::<Table>().context("parsing the options")?;
    let mut track = serde_path_to_error::Track::new();
    let deserializer = serde_path_to_error::Deserializer::new(Value::Table(tree), &mut track);
    service::lenient::deserialize(deserializer)
        .map_err(|cause| invalid_option(&track.path().to_string(), cause))
}

/// The configuration as a package's table of options: its non-default options, which read back
/// as the same configuration. Defaults stay unstated, so the options of another model family and
/// of another rank layout are not read as stated ([`ExplicitKeys`]).
///
/// # Errors
///
/// Fails when a value has no TOML form.
pub fn printed(config: &Config) -> anyhow::Result<String> {
    fn omit_defaults(table: &mut Table, defaults: &Table) {
        table.retain(|key, value| {
            let Some(default) = defaults.get(key) else {
                return true;
            };
            if value == default {
                return false;
            }
            if let (Value::Table(values), Value::Table(defaults)) = (value, default) {
                omit_defaults(values, defaults);
                return !values.is_empty();
            }
            true
        });
    }

    let mut table = Table::try_from(config).context("encoding the configuration")?;
    let defaults = Table::try_from(Config::default()).context("encoding the defaults")?;
    omit_defaults(&mut table, &defaults);
    toml::to_string_pretty(&table).context("printing the configuration")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::config::{
        engine_config, model, refuse_foreign_options, served_model_name, validate,
    };

    /// `config.toml` text: a model, an explicit `mem_fraction_static` unless `body` states one,
    /// then `body`.
    fn package(body: &str) -> String {
        if body.contains("mem_fraction_static") {
            format!("model = \"m\"\n{body}")
        } else {
            format!("model = \"m\"\nmem_fraction_static = 0.7\n{body}")
        }
    }

    /// Parses and checks `text`, and resolves the engine configuration it states.
    fn lowered(text: &str) -> anyhow::Result<(Config, proto::config::EngineConfig)> {
        let (config, stated) = parse(text)?;
        validate(&config, &stated)?;
        let engine = engine_config(&config)?;
        Ok((config, engine))
    }

    /// Every option is read by its own type: lists are arrays, tables nest, and durations and
    /// sizes are text with units; everything unstated keeps its default.
    #[test]
    fn options_read_by_their_types() {
        let (config, _) = parse(&package(
            "[video_config]\ntext_capacities = [1024, 10240]\nsizes = [\"1344x768\"]\n\
             [moe_config]\nexpert_parallel = true\n\
             [server_config]\nrequest_timeout = \"2m\"\n\
             [admin_config]\nhost = \"0.0.0.0\"\n",
        ))
        .unwrap();
        assert_eq!(
            config
                .checkpoint
                .video
                .text_capacities
                .map(|sizes| sizes.iter().map(|size| size.get()).collect::<Vec<_>>()),
            Some(vec![1024, 10240])
        );
        assert_eq!(
            config.checkpoint.video.sizes,
            Some(vec!["1344x768".to_owned()])
        );
        assert!(config.engine.moe.expert_parallel);
        assert_eq!(
            config.service.server.request_timeout,
            Some(Duration::from_secs(120))
        );
        assert_eq!(config.service.admin.host, "0.0.0.0");
        assert_eq!(config.service.admin.port, 0);
        assert_eq!(config.engine.max_running_requests.get(), 128);
    }

    /// The builder's options reach every engine as the package states them, each unstated
    /// one at its default, and a change of any of them starts the engines again.
    #[test]
    fn builder_options_reach_the_engines_and_take_an_epoch() {
        let (config, engine) = lowered(&package(
            "[builder_config]\nread_only_roots = [\"/opt/release/modules\", \"/srv/shared\"]\n\
             max_jobs = 2\nhost_reserve = \"16GiB\"\npeak_memory = { cute_dsl = \"12GiB\" }\n\
             timeout = \"10m\"\n",
        ))
        .unwrap();
        let builder = &engine.builder;
        assert_eq!(
            builder.read_only_roots,
            [
                std::path::PathBuf::from("/opt/release/modules"),
                "/srv/shared".into()
            ]
        );
        assert_eq!(builder.writable_root, None);
        assert_eq!(builder.max_jobs.get(), 2);
        assert_eq!(builder.host_reserve, Some(16 << 30));
        assert_eq!(builder.timeout, std::time::Duration::from_secs(600));
        assert_eq!(
            builder.peak_memory,
            proto::config::PeakMemory {
                cute_dsl: Some(12 << 30),
                ..proto::config::PeakMemory::default()
            }
        );

        let mut next = config.clone();
        next.engine.builder.writable_root = Some("/srv/hlse/modules".into());
        let changes = proto::reload::changes(Some(&config), &next);
        assert_eq!(
            changes,
            [proto::reload::Change::new(
                "builder_config".to_owned(),
                proto::reload::UpdateKind::Epoch
            )]
        );

        let error = lowered(&package("[builder_config]\ntimeout = \"0s\"\n"))
            .expect_err("zero builder_config.timeout must be rejected");
        assert!(
            error.to_string().contains("builder_config.timeout"),
            "unexpected error: {error:#}"
        );
    }

    /// The device-interface check is off unless the package switches it on; the switch reaches
    /// every engine, and a change of it starts the engines again, since a process checks its
    /// device operations from its first one on.
    #[test]
    fn the_device_check_reaches_the_engines_and_takes_an_epoch() {
        let (off, engine) = lowered(&package("")).unwrap();
        assert!(!off.engine.worker.device_check);
        assert!(!engine.worker.device_check);

        let (on, engine) = lowered(&package("[worker_config]\ndevice_check = true\n")).unwrap();
        assert!(on.engine.worker.device_check);
        assert!(engine.worker.device_check);
        let changes = proto::reload::changes(Some(&off), &on);
        assert_eq!(
            changes,
            [proto::reload::Change::new(
                "worker_config.device_check".to_owned(),
                proto::reload::UpdateKind::Epoch
            )]
        );
    }

    /// The CUPTI counters are on unless the package switches them off; the switch reaches every
    /// engine, a change of it starts the engines again, and kernel records, which only CUPTI
    /// writes, are refused while the counters are off.
    #[test]
    fn profiling_counters_reach_the_engines_and_take_an_epoch() {
        let (on, engine) = lowered(&package("")).unwrap();
        assert!(on.diagnostics.profiling.counters);
        assert!(engine.profiling.counters);

        let (off, engine) = lowered(&package("[profiling_config]\ncounters = false\n")).unwrap();
        assert!(!off.diagnostics.profiling.counters);
        assert!(!engine.profiling.counters);
        let changes = proto::reload::changes(Some(&on), &off);
        assert_eq!(
            changes,
            [proto::reload::Change::new(
                "profiling_config.counters".to_owned(),
                proto::reload::UpdateKind::Epoch
            )]
        );

        let error = lowered(&package(
            "[profiling_config]\ncounters = false\nkernel_records = \"/var/tmp/records\"\n",
        ))
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("profiling_config.kernel_records"),
            "{error:#}"
        );
    }

    /// An unknown option and a value its option does not take are refused, naming the path.
    #[test]
    fn malformed_options_are_refused_by_path() {
        for (text, named) in [
            (
                "[cuda_graph_config]\ndecode_batch_szes = [1]\n",
                "decode_batch_szes",
            ),
            ("max_running_requests = 0\n", "max_running_requests"),
            ("max_batch = 4\n", "max_batch"),
            ("host_identity = \"host-0\"\n", "host_identity"),
            ("model = \n", "parsing the options"),
        ] {
            let error = parse(text).unwrap_err();
            assert!(format!("{error:#}").contains(named), "{text}: {error:#}");
        }
    }

    /// A trial's thresholds are the `trial` controller's parameters, which a deployment states by
    /// registering it in its `main`: a package that states them as options is refused, naming
    /// the option, rather than served without them.
    #[test]
    fn trial_thresholds_stated_as_options_are_refused() {
        let text = "[update_config.rollback]\nfailure_rate = 0.1\n";
        let error = parse(&package(text)).unwrap_err();
        assert!(
            format!("{error:#}").contains("rollback"),
            "{text}: {error:#}"
        );
    }

    /// The sanitizer configuration validates positive timeout and replay_tokens and finite
    /// positive tolerance, rejecting invalid bounds, unknown fields and the removed
    /// `memory_limit`.
    #[test]
    fn sanitizer_config_validates_bounds_and_takes_a_step() {
        for (text, named) in [
            ("[sanitizer_config]\ntolerance = -0.1\n", "tolerance"),
            ("[sanitizer_config]\ntolerance = 0.0\n", "tolerance"),
            ("[sanitizer_config]\ntolerance = nan\n", "tolerance"),
            ("[sanitizer_config]\ntimeout = \"0s\"\n", "timeout"),
            (
                "[sanitizer_config]\nmemory_limit = \"3GiB\"\n",
                "`sanitizer_config.memory_limit` was removed",
            ),
            ("[sanitizer_config]\nreplay_tokens = 0\n", "replay_tokens"),
            (
                "[sanitizer_config]\nunknown_field = true\n",
                "unknown_field",
            ),
        ] {
            let error = lowered(&package(text)).unwrap_err();
            assert!(format!("{error:#}").contains(named), "{text}: {error:#}");
        }
        let (config, engine) = lowered(&package(
            "[sanitizer_config]\nenabled = false\ntimeout = \"2m\"\nreplay_tokens = 4096\n\
             tolerance = 2.5\n",
        ))
        .unwrap();
        assert!(!engine.sanitizer.enabled);
        assert_eq!(
            engine.sanitizer.timeout,
            std::time::Duration::from_secs(120)
        );
        assert_eq!(engine.sanitizer.replay_tokens.get(), 4096);
        assert_eq!(engine.sanitizer.tolerance, 2.5);

        let mut next = config.clone();
        next.diagnostics.sanitizer.tolerance = 3.0;
        let changes = proto::reload::changes(Some(&config), &next);
        assert_eq!(
            changes,
            [proto::reload::Change::new(
                "sanitizer_config.tolerance".to_owned(),
                proto::reload::UpdateKind::Step
            )]
        );
    }

    /// The stated paths are what the file named, tables and options alike, and nothing it left
    /// at its default.
    #[test]
    fn stated_paths_are_what_the_file_names() {
        let (_, stated) = parse(&package(
            "[admin_config]\nport = 9000\n[video_config]\nmax_seconds = 5\n",
        ))
        .unwrap();
        for path in [
            "model",
            "admin_config",
            "admin_config.port",
            "video_config.max_seconds",
        ] {
            assert!(stated.contains(path), "{path} was stated");
        }
        assert!(!stated.contains("admin_config.host"));
    }

    /// A printed configuration reads back as the same configuration, and stays valid for the
    /// model family it configures.
    #[test]
    fn printing_round_trips() {
        use crate::config::ModelKind;

        let (config, _) = parse(&package(
            "served_model_name = \"served\"\nhosts = [\"host-0\", \"host-1\"]\n\
             tensor_parallel_size = 2\ndata_parallel_size = 2\nmax_model_len = 4096\n\
             mem_fraction_static = 0.5\n",
        ))
        .unwrap();
        let text = printed(&config).unwrap();
        let (reread, _) = parse(&text).unwrap();
        assert_eq!(reread, config, "{text}");

        for (kind, label, body) in [
            (
                ModelKind::Chat,
                "chat",
                "[chat_config]\nreasoning_parser = \"none\"\n",
            ),
            (
                ModelKind::Video,
                "video",
                "[video_config]\nmax_seconds = 5\n",
            ),
        ] {
            let (config, stated) = parse(&package(body)).unwrap();
            validate(&config, &stated).unwrap();
            refuse_foreign_options(&stated, kind, label).unwrap();
            let (reread, stated) = parse(&printed(&config).unwrap()).unwrap();
            assert_eq!(reread, config);
            validate(&reread, &stated).unwrap();
            refuse_foreign_options(&stated, kind, label).unwrap();
        }
    }

    /// A token bound stated above the deployment's own graph buckets is refused by the option's
    /// name, before any weight loads: the engine admits no batch larger than its largest
    /// captured bucket. A bound at the ceiling is admitted, and a stated value is never clamped
    /// to fit.
    #[test]
    fn cuda_graph_tiers_validate_ordering_without_binding_fixed_runner_ladders() {
        let graph_buckets = "[cuda_graph_config]\nprefill_token_sizes = [512]\n";
        let (config, stated) = parse(&package(&format!(
            "max_num_batched_tokens = 1024\n{graph_buckets}"
        )))
        .unwrap();
        validate(&config, &stated)
            .expect("runner packages may serve shapes beyond static cuda_graph_config hints");
        assert_eq!(config.engine.cuda_graph.tiers().tokens, Some(512));

        let decodes = "[cuda_graph_config]\ndecode_batch_sizes = [1, 2, 4, 8]\n";
        let (config, stated) = parse(&package(&format!(
            "{decodes}[scheduler_config]\nmax_batch = 16\n"
        )))
        .unwrap();
        validate(&config, &stated)
            .expect("runner packages determine served decode row counts at warm_up");
        assert_eq!(config.engine.cuda_graph.tiers().rows, Some(8));

        let non_increasing = "[cuda_graph_config]\ndecode_batch_sizes = [4, 2]\n";
        let (config, stated) = parse(&package(non_increasing)).unwrap();
        assert!(validate(&config, &stated).is_err());
    }

    /// A package names its model and static GPU memory share; omitting either is refused.
    #[test]
    fn a_package_names_its_model() {
        let (config, stated) = parse("").unwrap();
        let error = validate(&config, &stated).unwrap_err();
        assert!(error.to_string().contains("names no model"), "{error}");

        let (missing_share, stated) = parse("model = \"org/model\"\n").unwrap();
        let error = validate(&missing_share, &stated).unwrap_err();
        assert!(error.to_string().contains("mem_fraction_static"), "{error}");

        let (config, engine) =
            lowered("model = \"org/model\"\nmem_fraction_static = 0.8\n").unwrap();
        assert_eq!(model(&config), "org/model");
        assert_eq!(served_model_name(&config), "org/model");
        assert_eq!(engine.model.model, "org/model");
        assert_eq!(engine.mem_fraction_static, 0.8);
    }

    /// Without `worker_groups` each scheduler's group runs one block tensor-parallel over its
    /// workers; the rank layout shorthand is refused beside a deployment layout.
    #[test]
    fn the_shorthand_places_engine_cores_and_is_refused_beside_a_layout() {
        let (_, engine) = lowered(&package(
            "tensor_parallel_size = 2\ndata_parallel_size = 2\n[device_config]\ndevice = \"cpu\"\n",
        ))
        .unwrap();
        assert_eq!(engine.parallel.worker_groups.len(), 2);
        assert!(
            engine
                .parallel
                .worker_groups
                .iter()
                .all(|worker| worker.ranks.len() == 2)
        );

        let layout = "[[worker_groups]]\nid = \"model\"\nranks = [\"cpu*2\"]\nqueue_depth = 2\n\
                      [worker_groups.blocks.model]\ntensor_parallel_size = 2\n";
        let (config, engine) = lowered(&package(layout)).unwrap();
        assert_eq!(engine.parallel.worker_groups.len(), 1);
        let (reread, stated) = parse(&printed(&config).unwrap()).unwrap();
        assert_eq!(reread, config);
        validate(&reread, &stated).unwrap();
        for shorthand in [
            "tensor_parallel_size = 2\n",
            "[device_config]\ndevice = \"cpu\"\n",
            "[device_config]\nqueue_depth = 3\n",
        ] {
            let error = lowered(&package(&format!("{shorthand}{layout}"))).unwrap_err();
            assert!(
                error.to_string().contains("deployment layout"),
                "{shorthand}: {error}"
            );
        }
    }

    /// A deployment rank entry without a host runs on the leader's host, the first of `hosts`.
    #[test]
    fn a_deployment_places_unnamed_ranks_on_the_leaders_host() {
        let (_, engine) = lowered(&package(
            "hosts = [\"host-0\", \"host-1\"]\n\
             [[worker_groups]]\nid = \"model\"\nranks = [\"cpu\", \"host-1/cpu\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.model]\ntensor_parallel_size = 2\n",
        ))
        .unwrap();
        let hosts = engine.parallel.worker_groups[0]
            .ranks
            .iter()
            .map(|rank| rank.host.as_str())
            .collect::<Vec<_>>();
        assert_eq!(hosts, ["host-0", "host-1"]);
        let (config, _) = parse(&package("worker_groups = []\n")).unwrap();
        assert!(
            engine_config(&config).is_err(),
            "a layout names at least one group"
        );
    }

    /// Capture lists and capacities are checked before any rank starts.
    #[test]
    fn capture_lists_are_strictly_increasing() {
        let (_, engine) =
            lowered(&package("[video_config]\ntext_capacities = [1024, 4096]\n")).unwrap();
        let capacities = engine.video.text_capacities.unwrap();
        assert_eq!(
            capacities
                .iter()
                .map(|value| value.get())
                .collect::<Vec<_>>(),
            vec![1024, 4096]
        );
        for refused in [
            "[video_config]\ntext_capacities = [4096, 1024]\n",
            "[cuda_graph_config]\ndecode_batch_sizes = [1, 0]\n",
            "[video_config]\ntext_capacities = \"1024,4096\"\n",
            "[video_config]\ntext_capacities = 1024\n",
        ] {
            assert!(lowered(&package(refused)).is_err(), "{refused} is refused");
        }
    }

    /// A change of the deployment groups' queue depths alone takes effect at the next step, and
    /// reaches the engines' step values by group; any other change of the groups is an epoch's.
    #[test]
    fn a_groups_queue_depth_takes_effect_at_the_next_step() {
        let groups = |depth: usize, ranks: &str| {
            package(&format!(
                "[[worker_groups]]\nid = \"model\"\nranks = [\"{ranks}\"]\nqueue_depth = {depth}\n\
                 [worker_groups.blocks.model]\ntensor_parallel_size = 2\n"
            ))
        };
        let (served, _) = lowered(&groups(2, "cuda:0-1")).unwrap();
        let (deeper, engine) = lowered(&groups(4, "cuda:0-1")).unwrap();
        let (moved, _) = lowered(&groups(2, "cuda:2-3")).unwrap();
        let effect = |target: &Config| {
            proto::reload::UpdateKinds::of(&proto::reload::changes(Some(&served), target))
                .heaviest()
        };
        assert_eq!(effect(&deeper), Some(proto::reload::UpdateKind::Step));
        assert_eq!(effect(&moved), Some(proto::reload::UpdateKind::Epoch));
        let tuning = proto::config::Tuning::of(&engine, 3);
        assert_eq!(tuning.queue_depths["model"].get(), 4);
    }

    /// Moving a speculating deployment between the standard and the synthetic rejection sampling
    /// methods is a kernel generation: the model reads its acceptance rates when it opens, so
    /// the generation's graph options carry the method and the synthetic length to the model
    /// the engines open for it; a length the synthetic method does not state is refused.
    #[test]
    fn the_rejection_sampling_method_takes_effect_by_a_generation() {
        let speculating = |options: &str| {
            package(&format!(
                "[speculative_config]\nnum_speculative_tokens = 3\n{options}"
            ))
        };
        let (standard, engine) = lowered(&speculating("")).unwrap();
        let (synthetic, switched) = lowered(&speculating(
            "rejection_sample_method = \"synthetic\"\nsynthetic_acceptance_length = 3.25\n",
        ))
        .unwrap();

        for (from, to) in [(&standard, &synthetic), (&synthetic, &standard)] {
            let changes = proto::reload::changes(Some(from), to);
            assert_eq!(
                proto::reload::UpdateKinds::of(&changes).heaviest(),
                Some(proto::reload::UpdateKind::Generation)
            );
        }
        let (served, target) = (engine.graph_options(), switched.graph_options());
        assert!(target.reshapes(&served));
        assert_eq!(
            served.rejection_sample_method,
            hlse::progress::Rule::Standard
        );
        assert_eq!(
            (
                target.rejection_sample_method,
                target.synthetic_acceptance_length
            ),
            (hlse::progress::Rule::Synthetic, Some(3.25))
        );

        let unstated = lowered(&speculating("rejection_sample_method = \"synthetic\"\n"));
        assert!(unstated.is_err());
    }

    /// A drafter released as a checkpoint of its own is stated under `speculative_config` as the
    /// top-level model is, a repository or a directory, never both. Another drafter is a kernel
    /// generation, whose graph options name the drafter for the model the engines open again.
    #[test]
    fn a_separate_drafter_takes_effect_by_a_generation() {
        let drafting = |options: &str| {
            package(&format!(
                "[speculative_config]\nnum_speculative_tokens = 7\n{options}"
            ))
        };
        let (own, engine) = lowered(&drafting("")).unwrap();
        let (separate, drafted) =
            lowered(&drafting("model_dir = \"/models/Ergo-dspark\"\n")).unwrap();
        let (released, _) =
            lowered(&drafting("model = \"Amazon-FMR/Ergo-dspark@dd6ea892\"\n")).unwrap();

        for (from, to) in [(&own, &separate), (&separate, &released), (&released, &own)] {
            let changes = proto::reload::changes(Some(from), to);
            assert_eq!(
                proto::reload::UpdateKinds::of(&changes).heaviest(),
                Some(proto::reload::UpdateKind::Generation)
            );
        }
        let (served, target) = (engine.graph_options(), drafted.graph_options());
        assert!(target.reshapes(&served));
        assert_eq!(served.drafter, None);
        assert_eq!(target.drafter.as_deref(), Some("/models/Ergo-dspark"));

        let both = lowered(&drafting(
            "model = \"Amazon-FMR/Ergo-dspark\"\nmodel_dir = \"/models/Ergo-dspark\"\n",
        ));
        assert!(
            both.as_ref()
                .is_err_and(|error| error.to_string().contains("state one of them")),
            "{both:?}"
        );

        // Opt-in empty `[speculative_config]` parses as `Some(default)` (distinct from omitted
        // `None`), round-trips through `printed()`, and triggers a generation update; legacy
        // `num_draft_tokens` is refused cleanly.
        let (omitted, _) = parse(&package("")).unwrap();
        assert_eq!(omitted.engine.speculative, None);
        let (opted_in, _) = parse(&package("[speculative_config]\n")).unwrap();
        assert_eq!(
            opted_in.engine.speculative,
            Some(proto::config::SpeculativeConfig::default())
        );
        let changes = proto::reload::changes(Some(&omitted), &opted_in);
        assert_eq!(
            proto::reload::UpdateKinds::of(&changes).heaviest(),
            Some(proto::reload::UpdateKind::Generation)
        );
        let (reprinted, _) = parse(&printed(&opted_in).unwrap()).unwrap();
        assert_eq!(reprinted.engine.speculative, opted_in.engine.speculative);
        assert!(parse(&package("[speculative_config]\nnum_draft_tokens = 3\n")).is_err());
    }

    /// Expert parallelism, prefix caching and the scheduler budgets reach the engine
    /// configuration as stated, and unstated budgets stay unstated for the engine to default.
    #[test]
    fn grouped_options_reach_the_engine() {
        let (_, engine) = lowered(&package(
            "[moe_config]\nexpert_parallel = true\n\
             [kv_cache_config]\nprefix_caching = false\n\
             [scheduler_config]\nchunked_prefill_size = 512\n",
        ))
        .unwrap();
        assert!(engine.moe.expert_parallel);
        assert!(!engine.kv_cache.prefix_caching);
        assert_eq!(
            engine.scheduler.chunked_prefill_size,
            std::num::NonZeroUsize::new(512)
        );
        assert_eq!(engine.max_num_batched_tokens, None);
    }

    /// A scheduler-based expert union partitions into contiguous, equal-sized intra-host unions
    /// (`>= 2` ranks per host): single-host unions and balanced multi-host unions (such as `2+2`
    /// or `4+4` `DEP4 + DEP4`) resolve alongside cross-host dedicated expert workers, whereas
    /// interleaved hosts, unequal host counts, or `< 2` ranks on a host are refused.
    #[test]
    fn multi_host_expert_unions_partition_into_equal_contiguous_intra_host_unions() {
        let union = |placements: &[&str]| {
            let groups: String = placements
                .iter()
                .enumerate()
                .map(|(index, ranks)| {
                    format!(
                        "[[worker_groups]]\nid = \"model-{index}\"\nranks = [\"{ranks}\"]\n\
                         queue_depth = 2\n[worker_groups.blocks.model]\n"
                    )
                })
                .collect();
            package(&format!(
                "hosts = [\"host-0\", \"host-1\"]\ndata_parallel_size = {}\n\
                 [admin_config]\njoin = 29731\n\
                 [moe_config]\nexpert_parallel = true\n{groups}",
                placements.len()
            ))
        };

        // Balanced contiguous multi-host unions (2+2 and 4+4 DEP4+DEP4) resolve cleanly.
        let (_, two_by_two) = lowered(&union(&[
            "host-0/cuda:0",
            "host-0/cuda:1",
            "host-1/cuda:0",
            "host-1/cuda:1",
        ]))
        .unwrap();
        assert!(two_by_two.expert_union());
        let partitions = two_by_two.expert_union_host_partitions().unwrap().unwrap();
        assert_eq!(partitions.len(), 2);
        assert_eq!(partitions[0].0, "host-0");
        assert_eq!(partitions[0].1.len(), 2);
        assert_eq!(partitions[1].0, "host-1");
        assert_eq!(partitions[1].1.len(), 2);

        let (_, dep4_by_2) = lowered(&union(&[
            "host-0/cuda:0",
            "host-0/cuda:1",
            "host-0/cuda:2",
            "host-0/cuda:3",
            "host-1/cuda:0",
            "host-1/cuda:1",
            "host-1/cuda:2",
            "host-1/cuda:3",
        ]))
        .unwrap();
        assert!(dep4_by_2.expert_union());
        let partitions = dep4_by_2.expert_union_host_partitions().unwrap().unwrap();
        assert_eq!(partitions.len(), 2);
        assert_eq!(partitions[0].1.len(), 4);
        assert_eq!(partitions[1].1.len(), 4);

        // Fewer than 2 ranks per host (1+1) is refused.
        let single_per_host = lowered(&union(&["host-0/cuda:0", "host-1/cuda:0"]))
            .expect_err("a 1+1 multi-host union resolved");
        let reason = format!("{single_per_host:#}");
        assert!(
            reason.contains("host-0 (1)") && reason.contains("host-1 (1)"),
            "{reason}"
        );

        // Unequal per-host counts (3+2) is refused.
        let unequal = lowered(&union(&[
            "host-0/cuda:0",
            "host-0/cuda:1",
            "host-0/cuda:2",
            "host-1/cuda:0",
            "host-1/cuda:1",
        ]))
        .expect_err("an unequal 3+2 multi-host union resolved");
        let reason = format!("{unequal:#}");
        assert!(
            reason.contains("host-0 (3)") && reason.contains("host-1 (2)"),
            "{reason}"
        );

        // Interleaved hosts across non-contiguous worker groups is refused.
        let interleaved = lowered(&union(&[
            "host-0/cuda:0",
            "host-1/cuda:0",
            "host-0/cuda:1",
            "host-1/cuda:1",
        ]))
        .expect_err("an interleaved multi-host union resolved");
        let reason = format!("{interleaved:#}");
        assert!(
            reason.contains("interleave") && reason.contains("host-0"),
            "{reason}"
        );

        // Single-host expert union still resolves as one partition.
        let (_, engine) = lowered(&union(&[
            "host-1/cuda:0",
            "host-1/cuda:1",
            "host-1/cuda:2",
            "host-1/cuda:3",
        ]))
        .unwrap();
        assert!(engine.expert_union());
        assert_eq!(
            engine
                .expert_union_host_partitions()
                .unwrap()
                .unwrap()
                .len(),
            1
        );

        // Dedicated cross-host expert group resolves without scheduler host-partitioning.
        let (_, dedicated) = lowered(&package(
            "hosts = [\"host-0\", \"host-1\"]\n\
             [admin_config]\njoin = 29731\n\
             [moe_config]\nexpert_parallel = true\n\
             [[worker_groups]]\nid = \"attention\"\nranks = [\"host-0/cuda:0-1\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.model]\ntensor_parallel_size = 2\n\
             [[worker_groups]]\nid = \"experts\"\nrole = \"experts\"\nranks = [\"host-1/cuda:0-1\"]\n\
             queue_depth = 2\n",
        ))
        .unwrap();
        assert!(dedicated.expert_union());
        assert!(dedicated.expert_union_host_partitions().unwrap().is_none());
    }

    /// Heterogeneous `[[replicas]]` pools parse from TOML, inherit unset deployment defaults,
    /// apply independent per-pool overrides (`role`, `engine_host`, parallelism, `moe_config`,
    /// `cuda_graph_config`, `speculative_config`), and reject invalid pool memory fractions.
    #[test]
    fn heterogeneous_replica_pools_parse_and_validate() {
        let (_, engine) = lowered(&package(
            "hosts = [\"host-0\", \"host-1\"]\n\
             [admin_config]\njoin = 29731\n\
             [moe_config]\nexpert_parallel = false\n\
             [[replicas]]\n\
             role = \"prefill\"\n\
             engine_host = \"host-0\"\n\
             tensor_parallel_size = 4\n\
             max_num_batched_tokens = 16384\n\
             [replicas.cuda_graph_config]\n\
             decode_batch_sizes = [1, 2, 4]\n\
             prefill_token_sizes = [512, 1024, 2048]\n\
             [[replicas]]\n\
             role = \"decode\"\n\
             engine_host = \"host-1\"\n\
             tensor_parallel_size = 1\n\
             data_parallel_size = 4\n\
             [replicas.moe_config]\n\
             expert_parallel = true\n\
             [replicas.cuda_graph_config]\n\
             decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]\n\
             prefill_token_sizes = [128]\n",
        ))
        .unwrap();

        let expanded = engine.expand_replicas().unwrap();
        assert_eq!(expanded.len(), 2);

        // Pool 0: Prefill TP4 on host-0, non-EP, prefill-heavy graph ladder.
        assert_eq!(
            expanded[0].parallel.role,
            proto::config::ReplicaRole::Prefill
        );
        assert_eq!(expanded[0].parallel.engine_host, "host-0");
        assert_eq!(expanded[0].parallel.tensor_parallel_size.get(), 4);
        assert_eq!(expanded[0].parallel.data_parallel_size.get(), 1);
        assert!(!expanded[0].moe.expert_parallel);
        assert!(!expanded[0].expert_union());
        assert_eq!(
            expanded[0].max_num_batched_tokens,
            std::num::NonZeroUsize::new(16_384)
        );
        let ladder = |values: &[u32]| {
            Some(
                values
                    .iter()
                    .map(|&v| std::num::NonZeroU32::new(v).unwrap())
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            expanded[0].cuda_graph.prefill_token_sizes,
            ladder(&[512, 1024, 2048])
        );
        assert!(expanded[0].parallel.replicas.is_empty());

        // Pool 1: Decode DEP4 on host-1, EP=true expert union, decode-heavy graph ladder.
        assert_eq!(
            expanded[1].parallel.role,
            proto::config::ReplicaRole::Decode
        );
        assert_eq!(expanded[1].parallel.engine_host, "host-1");
        assert_eq!(expanded[1].parallel.tensor_parallel_size.get(), 1);
        assert_eq!(expanded[1].parallel.data_parallel_size.get(), 4);
        assert!(expanded[1].moe.expert_parallel);
        assert!(expanded[1].expert_union());
        assert_eq!(
            expanded[1].cuda_graph.decode_batch_sizes,
            ladder(&[1, 2, 4, 8, 16, 32, 64])
        );
        assert!(expanded[1].parallel.replicas.is_empty());

        // Invalid per-pool memory fraction is rejected.
        let bad = lowered(&package("[[replicas]]\nmem_fraction_static = 1.5\n"))
            .expect_err("out-of-range replica mem_fraction_static resolved");
        assert!(
            format!("{bad:#}").contains("mem_fraction_static"),
            "{bad:#}"
        );
    }

    /// Every egress entry is one dialable address: `<host>:<port>` with a port from 1 to 65535,
    /// or `unix:` and an absolute path; the allowlist is empty unless stated.
    #[test]
    fn egress_entries_are_dialable_addresses() {
        let (config, _) = lowered(&package(
            "[server_config]\negress = [\"127.0.0.1:5557\", \"collector:4318\", \"unix:/run/otel.sock\"]\n",
        ))
        .unwrap();
        assert_eq!(
            config.service.server.egress,
            ["127.0.0.1:5557", "collector:4318", "unix:/run/otel.sock"]
        );
        assert!(
            lowered(&package(""))
                .unwrap()
                .0
                .service
                .server
                .egress
                .is_empty()
        );
        for refused in [
            "127.0.0.1",
            ":80",
            "host:0",
            "host:65536",
            "tcp://host:80",
            "unix:run.sock",
        ] {
            assert!(
                lowered(&package(&format!(
                    "[server_config]\negress = [{refused:?}]\n"
                )))
                .is_err(),
                "{refused} is refused"
            );
        }
    }

    /// The server listens on a non-blank host or Unix socket path, port 0 asks for an
    /// ephemeral port, a deployment of several nodes names its join port, and a video capacity
    /// is a positive duration.
    #[test]
    fn listeners_and_video_capacities_are_checked() {
        assert!(lowered(&package("[admin_config]\nport = 0\n")).is_ok());
        assert!(lowered(&package("[admin_config]\nhost = \" \"\n")).is_err());
        assert!(lowered(&package("[admin_config]\nuds = \"\"\n")).is_err());
        assert!(lowered(&package("[server_config]\napi_key = \"\"\n")).is_err());
        assert!(lowered(&package("[server_config]\napi_key = \"secret\"\n")).is_ok());
        assert!(
            lowered(&package(
                "hosts = [\"a\", \"b\"]\n[admin_config]\njoin = 0\n"
            ))
            .is_err()
        );
        assert!(lowered(&package("hosts = [\"a\", \"a\"]\n")).is_err());
        for (seconds, valid) in [("4", true), ("15.5", true), ("0", false), ("-1", false)] {
            let body = format!("[video_config]\nmax_seconds = {seconds}\n");
            assert_eq!(lowered(&package(&body)).is_ok(), valid, "{seconds} s");
        }
    }

    /// An option of another kind of model than the served one is refused rather than ignored;
    /// unstated defaults never are.
    #[test]
    fn options_of_another_family_are_refused() {
        use crate::config::ModelKind;

        let (_, defaults) = parse(&package("")).unwrap();
        for kind in [ModelKind::Chat, ModelKind::Video] {
            assert!(refuse_foreign_options(&defaults, kind, "model").is_ok());
        }
        let refused = |body: &str, kind| {
            let (_, stated) = parse(&package(body)).unwrap();
            refuse_foreign_options(&stated, kind, "model").is_err()
        };
        let video = "[video_config]\nmax_seconds = 5\n";
        let chat = "[chat_config]\nreasoning_parser = \"none\"\n";
        assert!(refused(video, ModelKind::Chat));
        assert!(!refused(video, ModelKind::Video));
        assert!(refused(chat, ModelKind::Video));
        assert!(!refused(chat, ModelKind::Chat));
        // A video pipeline schedules no token batches and renders no chat.
        for token_option in [
            "max_num_batched_tokens = 2048\n",
            "[scheduler_config]\nchunked_prefill_size = 512\n",
            chat,
        ] {
            assert!(refused(token_option, ModelKind::Video), "{token_option}");
            assert!(!refused(token_option, ModelKind::Chat), "{token_option}");
        }
    }

    /// A deployment states the settings of its Storage Servers: its `storage_config`, with the
    /// Mooncake connector `kv_cache_config.mooncake` states, a TCP endpoint on every interface
    /// when it spans several nodes and states none, and the other hosts it spans.
    #[test]
    fn a_deployment_states_its_storage_servers_settings() {
        let (plain, _) = parse(&package("")).unwrap();
        assert_eq!(
            crate::supervision::storage_settings(&plain),
            storage::Settings::default()
        );

        let (config, _) = parse(&package(
            "hosts = [\"host-0\", \"host-1\"]\n\
             [kv_cache_config.mooncake]\nmaster = \"10.0.0.1:50051\"\nsegment_gib = 4\n\
             [storage_config]\nhost_reserve_gib = 4\npeer_staging_bytes = 134217728\n",
        ))
        .unwrap();
        let settings = crate::supervision::storage_settings(&config);
        let connector = settings.connector.unwrap();
        assert_eq!(connector.master.to_string(), "10.0.0.1:50051");
        assert_eq!(connector.segment_bytes(), 4 << 30);
        assert_eq!(settings.server.host_reserve_gib, Some(4));
        assert_eq!(settings.server.peer_staging_bytes, Some(128 << 20));
        assert_eq!(
            settings.server.tcp.map(|tcp| tcp.to_string()).as_deref(),
            Some("0.0.0.0:0")
        );
        assert_eq!(settings.server.peer_hosts, 1);

        // A library location is no setting: Mooncake is opened from the loader's search path.
        assert!(
            parse(&package(
                "[kv_cache_config.mooncake]\nmaster = \"10.0.0.1:50051\"\nlibrary = \"/x.so\"\n"
            ))
            .is_err()
        );
    }

    /// A change that makes the one node of a deployment the leader of several takes the daemon's
    /// exec, whose next image serves with the new `hosts` and so accepts the other nodes, and the
    /// rest of the change is the epoch that follows; a change of the nodes of a deployment of
    /// several, or of a deployment that stays one node, is an epoch; an update keeps the leader
    /// of several nodes, the first of its hosts.
    #[test]
    fn a_deployment_that_becomes_several_nodes_takes_the_daemons_exec() {
        use proto::reload::{Reload as _, UpdateKind, UpdateKinds, changes};

        let hosts = |hosts: &[&str]| -> Vec<String> {
            hosts.iter().map(|host| (*host).to_owned()).collect()
        };
        let deployment = |listed: &[&str]| {
            let mut config = Config::default();
            config.checkpoint.model = Some("m".to_owned());
            config.placement.hosts = hosts(listed);
            config
        };
        let effect = |from: &[&str], to: &[&str]| {
            UpdateKinds::of(&changes(Some(&deployment(from)), &deployment(to))).heaviest()
        };

        assert_eq!(effect(&[], &["a", "b"]), Some(UpdateKind::Daemon));
        assert_eq!(effect(&["a"], &["a", "b"]), Some(UpdateKind::Daemon));
        assert_eq!(
            effect(&["a", "b"], &["a", "b", "c"]),
            Some(UpdateKind::Epoch)
        );
        assert_eq!(effect(&["a", "b"], &["a"]), Some(UpdateKind::Epoch));
        assert_eq!(effect(&["a", "b"], &["b"]), Some(UpdateKind::Daemon));
        assert_eq!(effect(&["a", "b"], &["b", "a"]), Some(UpdateKind::Daemon));
        assert_eq!(effect(&[], &["a"]), Some(UpdateKind::Epoch));
        assert_eq!(effect(&["a", "b"], &["a", "b"]), None);

        // The daemon's next image serves with the new hosts, and the engines' change, a layout
        // that places ranks on the new node, is left to the epoch it converges.
        let mut grown = deployment(&["a", "b"]);
        grown.placement.engine_host = Some("b".to_owned());
        let mut next = deployment(&[]);
        next.take(&grown, UpdateKind::Daemon);
        assert_eq!(next.placement.hosts, hosts(&["a", "b"]));
        assert_eq!(next.placement.engine_host, None);
        assert_eq!(
            UpdateKinds::of(&changes(Some(&next), &grown)).heaviest(),
            Some(UpdateKind::Epoch)
        );

        let check = |from: &[&str], to: &[&str]| {
            crate::config::check_hosts_change(&hosts(from), &hosts(to))
        };
        assert!(check(&[], &["a", "b"]).is_ok());
        assert!(check(&["a", "b"], &["a", "c", "b"]).is_ok());
        assert!(check(&["a", "b"], &["b", "a"]).is_ok());
        assert!(check(&["a", "b"], &["b"]).is_ok());
        let error = check(&["a", "b"], &["c", "a"]).unwrap_err();
        assert!(error.to_string().contains("leader is a"), "{error}");
        let error = check(&["a"], &["b"]).unwrap_err();
        assert!(error.to_string().contains("leader is a"), "{error}");
    }

    /// A node's place is its entry's position in `hosts`; the first entry leads and accepts the
    /// others at its join port, and a node the list does not name serves none of it.
    #[test]
    fn a_node_finds_its_place_in_the_hosts() {
        use super::super::Identity;

        let hosts = ["host-0".to_owned(), "host-1".to_owned()];
        let leader = Identity::of(&hosts, "host-0", 7000).unwrap();
        assert!(leader.leads());
        assert_eq!((leader.rank, leader.nodes), (0, 2));
        assert_eq!(
            leader.join.map(|join| join.to_string()).as_deref(),
            Some("host-0:7000")
        );
        let member = Identity::of(&hosts, "host-1", 7000).unwrap();
        assert!(!member.leads());
        assert_eq!((member.rank, member.host.as_str()), (1, "host-1"));
        let error = Identity::of(&hosts, "host-9", 7000).unwrap_err();
        assert!(error.to_string().contains("host-9"), "{error}");

        let alone = Identity::of(&[], "anywhere", 7000).unwrap();
        assert!(alone.leads());
        assert_eq!((alone.nodes, alone.join), (1, None));
    }

    /// Printed configurations from another daemon build may carry removed top-level or nested
    /// fields: `parse_printed` skips them leniently while `parse` refuses them strictly.
    #[test]
    fn parse_printed_skips_removed_top_level_and_nested_options() {
        let with_removed = "\
            model = \"org/model\"\n\
            removed_top_level = 42\n\
            [admin_config]\n\
            port = 8123\n\
            removed_nested = true\n";
        assert!(parse(with_removed).is_err());

        let parsed = parse_printed(with_removed).unwrap();
        assert_eq!(parsed.checkpoint.model.as_deref(), Some("org/model"));
        assert_eq!(parsed.service.admin.port, 8123);
    }
}
