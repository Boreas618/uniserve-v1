//! Epochs: what a deployment executes.
//!
//! An epoch is one engine build with its build configuration, executed: its
//! engines on every node, their graphs and the storage they create. The
//! leader's daemon keeps one [`EpochStatus`] per epoch: the
//! [`proto::config::EngineConfig`] it executes and its [`CoreEpochStatus`].
//!
//! A configuration change is routed by comparing what it moves: with the build
//! configuration unchanged and only the root package's module or the graphs'
//! options different, the serving engines take them as a generation; with a
//! different build configuration or engines of another build, a new epoch is started
//! beside the serving one; a change of the daemon's own options is an exec
//! of the daemon. Nothing about a change is declared by the change itself. This
//! module holds the epoch records the updater writes.

use std::collections::BTreeMap;
use std::sync::Mutex;

use hlse_core::updater::EpochRecordState as CoreEpochStatus;
use proto::admin::{EpochStatus, ManagedProcess};

use crate::config::Config;

/// The identity of an epoch the daemon keeps a record of. Records are never removed, so an
/// operation on an `EpochId`'s record always finds it: only [`Epochs`] makes one, when it records
/// the epoch or reads its record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct EpochId(u64);

impl EpochId {
    /// The epoch's number.
    pub(crate) fn number(self) -> u64 {
        self.0
    }
}

/// The recorded epochs alongside the monotonic high-water mark of every epoch number ever issued
/// or observed for this deployment.
#[derive(Debug, Default)]
struct EpochTable {
    records: BTreeMap<u64, EpochStatus>,
    highest: u64,
}

/// Atomic routing decision announced by the updater: which epoch currently serves new requests
/// and the thousandths share (`0..=hlse_core::updater::WHOLE`) routed to that epoch when split
/// beside its predecessor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Route {
    /// The epoch requests were last moved to.
    pub(crate) epoch: u64,
    /// Thousandths of new requests routed to `epoch` (`hlse_core::updater::WHOLE` = 100%).
    pub(crate) share: u32,
}

impl Default for Route {
    fn default() -> Self {
        Self {
            epoch: 0,
            share: hlse_core::updater::WHOLE,
        }
    }
}

/// The epochs a deployment's daemon keeps and the processes it manages on
/// its node: the state its sampled gauges (`hlse_epoch_state`) and `process` events
/// report and a change is routed by.
#[derive(Debug)]
pub(crate) struct Epochs {
    records: Mutex<EpochTable>,
    /// The node's process table, which the daemon that supervises the node's processes keeps
    /// current as they start and end; these records add what each launch is.
    processes: ProcessTable,
    /// Single atomic `(epoch, share)` watch so readers never observe a torn epoch/share pair
    /// across rollback or share-steering transitions.
    route: tokio::sync::watch::Sender<Route>,
}

impl Default for Epochs {
    fn default() -> Self {
        Self {
            records: Mutex::default(),
            processes: ProcessTable::default(),
            route: tokio::sync::watch::Sender::new(Route::default()),
        }
    }
}

/// A node's process table: the daemon's supervision writes it, and the epoch records report it.
pub(crate) type ProcessTable = std::sync::Arc<Mutex<Vec<ManagedProcess>>>;

impl Epochs {
    /// No epoch built yet, over the node's process table `processes`.
    pub(crate) fn new(processes: ProcessTable) -> Self {
        Self {
            processes,
            ..Self::default()
        }
    }

    /// Atomically announces that `epoch` takes `share` thousandths of the new requests of the
    /// replicas an update moves from now on, the rest staying on the epoch each serves.
    ///
    /// Driven by `supervision::processes::Processes::route` on `core::Updater` route effects.
    pub(crate) fn announce_route(&self, epoch: u64, share: u32) {
        self.route.send_replace(Route { epoch, share });
    }

    /// The current atomic `(epoch, share)` routing state.
    #[cfg(test)]
    pub(crate) fn routed(&self) -> Route {
        *self.route.borrow()
    }

    /// The thousandths of the new requests the served epoch takes now.
    pub(crate) fn routed_share(&self) -> u32 {
        self.route.borrow().share
    }

    /// Watches the deployment's atomic `(epoch, share)` routing state as it changes.
    pub(crate) fn route(&self) -> tokio::sync::watch::Receiver<Route> {
        self.route.subscribe()
    }

    /// Records `record` as epoch `epoch`'s, replacing what was recorded of
    /// that epoch before, and advances the monotonic epoch high-water mark.
    ///
    /// Restricted at compile time to [`crate::updates`] via [`crate::updates::CoreWriteWitness`]
    /// so every production epoch-record mutation flows through the formally verified
    /// `hlse_core::updater::Updater` state machine.
    pub(crate) fn record(
        &self,
        epoch: u64,
        mut record: EpochStatus,
        _witness: crate::updates::CoreWriteWitness,
    ) -> EpochId {
        record.epoch = epoch;
        let mut table = service::lock(&self.records);
        table.highest = table.highest.max(epoch);
        table.records.insert(epoch, record);
        EpochId(epoch)
    }

    /// Test-only helper for unit tests that observe [`Epochs`] directly without driving an
    /// [`crate::updates::Updater`].
    #[cfg(test)]
    pub(crate) fn record_for_test(&self, epoch: u64, mut record: EpochStatus) -> EpochId {
        record.epoch = epoch;
        let mut table = service::lock(&self.records);
        table.highest = table.highest.max(epoch);
        table.records.insert(epoch, record);
        EpochId(epoch)
    }

    /// Advances the monotonic epoch high-water mark to at least `epoch`, without recording a
    /// live epoch entry. Used across daemon `exec`, planned leader handover, and pre-fix Storage
    /// Server adoption so previously issued or discarded epoch numbers are never reused.
    pub(crate) fn observe_epoch(&self, epoch: u64) {
        let mut table = service::lock(&self.records);
        table.highest = table.highest.max(epoch);
    }

    /// The highest epoch number recorded, observed, or allocated for this deployment.
    pub(crate) fn highest_epoch(&self) -> u64 {
        let table = service::lock(&self.records);
        table
            .highest
            .max(table.records.keys().copied().max().unwrap_or(0))
    }

    /// Allocates the next strictly greater epoch number above `floor` and every epoch previously
    /// recorded, observed, or allocated, advancing the high-water mark atomically.
    pub(crate) fn allocate_epoch(&self, floor: u64) -> u64 {
        let mut table = service::lock(&self.records);
        let max_known = table
            .highest
            .max(floor)
            .max(table.records.keys().copied().max().unwrap_or(0));
        let next = max_known + 1;
        table.highest = next;
        next
    }

    /// Epoch `epoch` as recorded, if the daemon keeps its record.
    pub(crate) fn recorded(&self, epoch: u64) -> Option<EpochId> {
        service::lock(&self.records)
            .records
            .contains_key(&epoch)
            .then_some(EpochId(epoch))
    }

    /// Epoch `epoch`'s record, if the daemon keeps one.
    pub(crate) fn get(&self, epoch: u64) -> Option<EpochStatus> {
        service::lock(&self.records).records.get(&epoch).cloned()
    }

    /// Every epoch the daemon keeps, by number.
    pub(crate) fn records(&self) -> BTreeMap<u64, EpochStatus> {
        service::lock(&self.records).records.clone()
    }

    /// The epoch that serves requests: the highest numbered one that is
    /// serving or on trial.
    pub(crate) fn serving(&self) -> Option<(EpochId, EpochStatus)> {
        service::lock(&self.records)
            .records
            .iter()
            .rev()
            .find(|(_, record)| {
                matches!(
                    record.status,
                    CoreEpochStatus::Serving | CoreEpochStatus::Trial
                )
            })
            .map(|(epoch, record)| (EpochId(*epoch), record.clone()))
    }

    /// Records `adopted`, a process the daemon's next image took over, atomically under the
    /// process-table mutex: the row its daemon's service already lists for the same launch
    /// (group, rank and launch generation) takes the epoch, build and state it serves under and
    /// keeps the pid the service read; a row is added when none lists it.
    pub(crate) fn adopt_process(&self, adopted: ManagedProcess) {
        self.update_processes(|processes| {
            let listed = processes.iter_mut().find(|row| {
                row.group == adopted.group
                    && row.rank == adopted.rank
                    && row.generation == adopted.generation
            });
            match listed {
                Some(row) => {
                    row.epoch = adopted.epoch;
                    row.build = adopted.build;
                    row.state = adopted.state;
                    row.interface = adopted.interface;
                }
                None => processes.push(adopted),
            }
        });
    }

    /// Atomically mutates the node's process table in place under its mutex, preventing
    /// read-modify-write lost updates between supervision and epoch adoption.
    pub(crate) fn update_processes<R>(
        &self,
        update: impl FnOnce(&mut Vec<ManagedProcess>) -> R,
    ) -> R {
        let mut processes = service::lock(&self.processes);
        update(&mut processes)
    }

    /// The node's process table.
    #[cfg(test)]
    pub(crate) fn processes(&self) -> Vec<ManagedProcess> {
        service::lock(&self.processes).clone()
    }

    /// Every epoch's record, ascending by number, whose state `hlse_epoch_state` samples.
    pub(crate) fn statuses(&self) -> Vec<EpochStatus> {
        service::lock(&self.records)
            .records
            .values()
            .cloned()
            .collect()
    }
}

/// A deployment as the daemon routes a change between: its configuration and the build config
/// it builds an engine from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Epoch {
    /// The configuration.
    pub(crate) config: Config,
    /// What it builds the epoch's engines from, resolved once from `config`.
    pub(crate) engine: proto::config::EngineConfig,
}

impl Epoch {
    /// The deployment `config` describes.
    ///
    /// # Errors
    ///
    /// Fails when the configuration does not resolve into an engine configuration
    /// ([`crate::config::engine_config`]): its deployment file does not read or place.
    pub(crate) fn of(config: Config) -> anyhow::Result<Self> {
        Ok(Self {
            engine: crate::config::engine_config(&config)?,
            config,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroUsize};

    use super::*;

    /// A serving epoch's record at the default configuration.
    fn record() -> EpochStatus {
        let mut config = Config::default();
        config.engine.mem_fraction_static = Some(0.7);
        EpochStatus {
            epoch: 0,
            engine_config: crate::config::engine_config(&config)
                .expect("the configuration resolves"),
            previous: None,
            status: CoreEpochStatus::Serving,
            generation: None,
        }
    }

    /// Another checkpoint's weights are other keys, so only a new epoch reads them, and an epoch
    /// built in this daemon records this daemon's sysroot build identity so an earlier build's
    /// serving record differs from it.
    #[test]
    fn model_file_change_and_different_build_require_an_epoch_update() {
        let mut serving = Config::default();
        serving.engine.mem_fraction_static = Some(0.7);
        let mut other = serving.clone();
        other.checkpoint.model = Some("org/other-model".to_owned());
        let effects =
            proto::reload::UpdateKinds::of(&proto::reload::changes(Some(&serving), &other));
        assert!(effects.has(proto::reload::UpdateKind::Epoch));

        let next = Epoch::of(serving).expect("the configuration resolves");
        let sysroot = builder::sysroot::locate().expect("a development build locates its sysroot");
        assert_eq!(
            next.engine.executable,
            builder::sysroot::build_in(sysroot.path())
        );
        assert_ne!("1.0.0+0123456789abcdef", next.engine.executable);
        assert_ne!(
            format!("{} {}", proto::ENGINE_BUILD, "0".repeat(64)),
            next.engine.executable
        );
    }

    /// The records report the node's process table as the daemon's supervision keeps it: every
    /// process it supervises, with the fields it wrote, and no row of a process that ended.
    #[test]
    fn the_process_table_reports_the_processes_the_daemon_supervises() {
        let table = ProcessTable::default();
        let epochs = Epochs::new(std::sync::Arc::clone(&table));
        assert!(epochs.processes().is_empty());
        *service::lock(&table) = vec![ManagedProcess {
            group: "engine".to_owned(),
            rank: 0,
            pid: Some(42),
            epoch: Some(0),
            build: "hlse".to_owned(),
            generation: 4,
            state: proto::admin::ProcessState::Serving,
            interface: None,
        }];
        assert_eq!(epochs.processes(), *service::lock(&table));
        service::lock(&table).clear();
        assert!(epochs.processes().is_empty());
    }

    /// A process the daemon's next image adopted is one row: the row its
    /// service lists for it takes the epoch it serves, with the pid the
    /// service read.
    #[test]
    fn an_adopted_process_is_one_row_of_the_table() {
        let table = std::sync::Arc::new(Mutex::new(vec![ManagedProcess {
            group: "engine".to_owned(),
            rank: 0,
            pid: Some(42),
            epoch: None,
            build: "hlse".to_owned(),
            generation: 1,
            state: proto::admin::ProcessState::Serving,
            interface: None,
        }]));
        let epochs = Epochs::new(std::sync::Arc::clone(&table));

        epochs.adopt_process(ManagedProcess {
            group: "engine".to_owned(),
            rank: 0,
            pid: None,
            epoch: Some(3),
            build: "engine".to_owned(),
            generation: 1,
            state: proto::admin::ProcessState::Serving,
            interface: None,
        });
        let processes = epochs.processes();
        assert_eq!(processes.len(), 1, "{processes:?}");
        assert_eq!((processes[0].pid, processes[0].epoch), (Some(42), Some(3)));
    }

    /// The step's budget, its prefill chunk and the waiting queue's bound are step values: the
    /// launch's step values state them as the deployment does.
    #[test]
    fn the_steps_budget_is_a_step_value() {
        let mut config = crate::test_support::default_config();
        config.engine.max_num_batched_tokens = NonZeroUsize::new(4096);
        config.engine.scheduler.chunked_prefill_size = NonZeroUsize::new(1024);
        config.engine.scheduler.max_batch = NonZeroUsize::new(16).unwrap();
        config.engine.scheduler.max_queued_requests = NonZeroUsize::new(8);
        let tuning = proto::config::Tuning::of(
            &crate::config::engine_config(&config).expect("the configuration resolves"),
            5,
        );
        assert_eq!(tuning.revision, 5);
        assert_eq!(tuning.max_num_batched_tokens, NonZeroUsize::new(4096));
        assert_eq!(tuning.chunked_prefill_size, NonZeroUsize::new(1024));
        assert_eq!(tuning.max_batch.get(), 16);
        assert_eq!(tuning.max_queued_requests, NonZeroUsize::new(8));
    }

    /// Which [`Change`] a change takes is decided by what it moves, never by
    /// the change itself: `Host` for the options the
    /// daemon or the frontend read alone, `Epoch` for the values
    /// that build an engine, `Generation` for the root package's module and the
    /// graphs' options, `None` for no change.
    ///
    /// This test is also the rule's enforcement: a value that leaks from a
    /// generation update's lists into [`proto::config::EngineConfig::of`], or out of it, fails
    /// here by name.
    #[test]
    fn a_change_is_routed_by_what_it_moves() {
        /// A named change of the default configuration.
        type Case = (&'static str, fn(&mut Config));

        /// How a case changes the default configuration.
        fn set(change: fn(&mut Config)) -> Config {
            let mut config = crate::test_support::default_config();
            change(&mut config);
            config
        }

        // The daemon's own options: a `Host` change.
        let host_daemon: Vec<Case> =
            vec![("logging_config.log_requests", |config: &mut Config| {
                config.service.logging.log_requests = true
            })];
        // The values that build an engine: an `Epoch` change.
        let epoch: Vec<Case> = vec![
            ("max_running_requests", |config: &mut Config| {
                config.engine.max_running_requests = NonZeroUsize::new(4).unwrap()
            }),
            ("max_model_len", |config: &mut Config| {
                config.checkpoint.max_model_len = Some(NonZeroU32::new(2048).unwrap())
            }),
            // Every processor reads the chat options as it opens.
            ("chat_config", |config: &mut Config| {
                config.checkpoint.chat.template = Some(proto::config::ChatTemplateSource::Inline(
                    "{{messages}}".to_owned(),
                ))
            }),
            // A larger share is divided by a new epoch's ranks.
            ("mem_fraction_static", |config: &mut Config| {
                config.engine.mem_fraction_static = Some(0.9)
            }),
            ("lora", |config: &mut Config| {
                config.checkpoint.lora = Some("org/adapter".to_owned())
            }),
            // The device arena is mapped when an epoch opens.
            ("kv_cache_config.arena_bytes", |config: &mut Config| {
                config.engine.kv_cache.arena_bytes = std::num::NonZeroU64::new(8 << 30)
            }),
            ("kv_cache_config.write_protection", |config: &mut Config| {
                config.engine.kv_cache.write_protection = proto::config::WriteProtection::Off
            }),
            // A process subscribes to CUPTI for its counters only as it starts.
            ("profiling_config.counters", |config: &mut Config| {
                config.diagnostics.profiling.counters = false
            }),
            // A process checks its device interface from its first device operation on.
            ("worker_config.device_check", |config: &mut Config| {
                config.engine.worker.device_check = true
            }),
            // The processor's options size the requests an engine profiles at its start.
            ("mm_processor_kwargs", |config: &mut Config| {
                config.checkpoint.mm_processor_kwargs.insert(
                    "enlarge_references".to_owned(),
                    serde_json::Value::from(true),
                );
            }),
        ];
        // The package backends and the package parameters: a `Generation` change.
        let package: Vec<Case> = vec![
            // The options the graphs are captured with.
            ("max_logprobs", |config: &mut Config| {
                config.engine.max_logprobs = 5
            }),
            ("speculative_config", |config: &mut Config| {
                config.engine.speculative = Some(proto::config::SpeculativeConfig {
                    num_speculative_tokens: Some(4),
                    ..proto::config::SpeculativeConfig::default()
                })
            }),
            ("cuda_graph_config", |config: &mut Config| {
                config.engine.cuda_graph.decode_batch_sizes = Some(vec![
                    NonZeroU32::new(1).unwrap(),
                    NonZeroU32::new(4).unwrap(),
                ])
            }),
        ];

        // The step values: in place, at the schedulers' next step or daemon's next request.
        let step: Vec<Case> = vec![
            (
                "scheduler_config.chunked_prefill_size",
                |config: &mut Config| {
                    config.engine.scheduler.chunked_prefill_size = NonZeroUsize::new(2048)
                },
            ),
            ("scheduler_config.max_batch", |config: &mut Config| {
                config.engine.scheduler.max_batch = NonZeroUsize::new(8).unwrap()
            }),
            (
                "scheduler_config.max_queued_requests",
                |config: &mut Config| {
                    config.engine.scheduler.max_queued_requests = NonZeroUsize::new(8)
                },
            ),
            ("scheduler_config.schedule_fuel", |config: &mut Config| {
                config.engine.scheduler.schedule_fuel =
                    std::num::NonZeroU64::new(50_000_000).unwrap()
            }),
            (
                "scheduler_config.starvation_timeout",
                |config: &mut Config| {
                    config.engine.scheduler.starvation_timeout =
                        Some(std::time::Duration::from_secs(15))
                },
            ),
            (
                "scheduler_config.prefetch_min_tokens",
                |config: &mut Config| config.engine.scheduler.prefetch_min_tokens = Some(512),
            ),
            (
                "scheduler_config.balance_abs_threshold",
                |config: &mut Config| config.engine.scheduler.balance_abs_threshold = 64,
            ),
            (
                "scheduler_config.balance_rel_threshold",
                |config: &mut Config| config.engine.scheduler.balance_rel_threshold = 1.5,
            ),
            ("max_num_batched_tokens", |config: &mut Config| {
                config.engine.max_num_batched_tokens = NonZeroUsize::new(4096)
            }),
            // What every main process reads beside its batches, and what the next start of a
            // process reads: no option of these sizes a storage or shapes a graph.
            ("worker_config.watchdog_timeout", |config: &mut Config| {
                config.engine.worker.watchdog_timeout = Some(std::time::Duration::from_secs(60))
            }),
            ("worker_config.join_timeout", |config: &mut Config| {
                config.engine.worker.join_timeout = std::time::Duration::from_secs(60)
            }),
            ("sanitizer_config.enabled", |config: &mut Config| {
                config.diagnostics.sanitizer.enabled = false
            }),
            ("sanitizer_config.timeout", |config: &mut Config| {
                config.diagnostics.sanitizer.timeout = std::time::Duration::from_secs(60)
            }),
            ("sanitizer_config.replay_tokens", |config: &mut Config| {
                config.diagnostics.sanitizer.replay_tokens = proto::config::positive(4096)
            }),
            ("sanitizer_config.tolerance", |config: &mut Config| {
                config.diagnostics.sanitizer.tolerance = 3.0
            }),
            ("worker_config.report_period", |config: &mut Config| {
                config.engine.worker.report_period = Some(std::time::Duration::from_millis(250))
            }),
            ("worker_config.copy_budget", |config: &mut Config| {
                config.engine.worker.copy_budget = Some(64 << 20)
            }),
            ("device_config.queue_depth", |config: &mut Config| {
                config.placement.device.queue_depth = NonZeroUsize::new(4).unwrap()
            }),
            ("profiling_config.nvtx_ranges", |config: &mut Config| {
                config.diagnostics.profiling.nvtx_ranges = true
            }),
            ("profiling_config.kernel_records", |config: &mut Config| {
                config.diagnostics.profiling.kernel_records =
                    Some(std::path::PathBuf::from("/var/tmp/kernel-records"))
            }),
            // KV cache scheduling policies read per step.
            (
                "kv_cache_config.boundary_interval",
                |config: &mut Config| {
                    config.engine.kv_cache.boundary_interval = NonZeroU32::new(32).unwrap()
                },
            ),
            (
                "kv_cache_config.checkpoint_interval",
                |config: &mut Config| {
                    config.engine.kv_cache.checkpoint_interval = NonZeroU32::new(128).unwrap()
                },
            ),
            (
                "kv_cache_config.prefetch_timeout_base",
                |config: &mut Config| {
                    config.engine.kv_cache.prefetch_timeout_base =
                        Some(std::time::Duration::from_millis(500))
                },
            ),
            (
                "kv_cache_config.prefetch_timeout_per_ki_token",
                |config: &mut Config| {
                    config.engine.kv_cache.prefetch_timeout_per_ki_token =
                        Some(std::time::Duration::from_millis(100))
                },
            ),
            ("kv_cache_config.lease", |config: &mut Config| {
                config.engine.kv_cache.lease = Some(std::time::Duration::from_secs(10))
            }),
            // Switched off, a capability the epoch laid out storage for goes unused.
            ("kv_cache_config.prefix_caching", |config: &mut Config| {
                config.engine.kv_cache.prefix_caching = false
            }),
            ("kv_cache_config.host_tier", |config: &mut Config| {
                config.engine.kv_cache.host_tier = false
            }),
            // A smaller share of the GPUs is given back by the serving engines' caches.
            ("mem_fraction_static", |config: &mut Config| {
                config.engine.mem_fraction_static = Some(0.5)
            }),
            // Daemon-local policies read live on the next request or update.
            ("server_config.request_id_headers", |config: &mut Config| {
                config.service.server.request_id_headers = true
            }),
            ("update_config", |config: &mut Config| {
                config.service.update.transfer_slowdown = Some(0.25)
            }),
            ("migration_config.max_migrations", |config: &mut Config| {
                config.service.migration.max_migrations = 8
            }),
        ];

        let mut base_config = Config::default();
        base_config.engine.mem_fraction_static = Some(0.7);
        let base = Epoch::of(base_config).expect("the configuration resolves");
        let effects_of = |a: &Epoch, b: &Epoch| {
            proto::reload::UpdateKinds::of(&proto::reload::changes(Some(&a.config), &b.config))
        };
        assert_eq!(effects_of(&base, &base).heaviest(), None, "no change");
        for (what, edit) in &step {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert!(
                !base.engine.requires_epoch(&next.engine),
                "{what} must not require an epoch on EngineConfig"
            );
            let effects = effects_of(&base, &next);
            assert!(!effects.daemon, "{what} is not a daemon option");
            assert_eq!(
                effects.heaviest(),
                Some(proto::reload::UpdateKind::Step),
                "{what} takes effect at the next step"
            );
        }

        for (what, edit) in &host_daemon {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert!(
                effects_of(&base, &next).daemon,
                "{what} is the daemon's own option"
            );
            // The daemon's next image serves the daemon's options the change states, so the
            // change it applies again executes nothing.
            let mut successor = base.config.clone();
            proto::reload::Reload::take(
                &mut successor,
                &next.config,
                proto::reload::UpdateKind::Daemon,
            );
            assert_eq!(
                successor, next.config,
                "the successor of a change of {what} serves it"
            );
        }
        for (what, edit) in &epoch {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            let effects = effects_of(&base, &next);
            assert!(!effects.daemon, "{what} is not a daemon option");
            assert!(
                effects.has(proto::reload::UpdateKind::Epoch),
                "{what} builds a new epoch"
            );
            assert!(
                base.engine.requires_epoch(&next.engine),
                "{what} must require an epoch on EngineConfig"
            );
        }
        // The drafts are the verification buckets' shape and the drafter the generation loads or
        // releases beside the serving weights: a kernel generation captures them from none, to
        // none and between two counts.
        let drafting = |drafts: u32| {
            let mut config = crate::test_support::default_config();
            config.engine.speculative = Some(proto::config::SpeculativeConfig {
                num_speculative_tokens: Some(drafts),
                ..proto::config::SpeculativeConfig::default()
            });
            Epoch::of(config).expect("the configuration resolves")
        };
        let is_generation_only = |a: &Epoch, b: &Epoch| {
            let effects = effects_of(a, b);
            !effects.daemon
                && !effects.has(proto::reload::UpdateKind::Epoch)
                && effects.has(proto::reload::UpdateKind::Generation)
        };
        assert!(is_generation_only(&drafting(2), &drafting(4)));
        assert!(is_generation_only(&drafting(2), &base));
        // A drafter released as a checkpoint of its own is loaded beside the serving weights as
        // the drafts' drafter is: another one is a generation as well.
        let separate = |directory: &str| {
            let mut config = drafting(2).config;
            config.engine.speculative.as_mut().unwrap().model_dir = Some(directory.into());
            Epoch::of(config).expect("the configuration resolves")
        };
        assert!(is_generation_only(&drafting(2), &separate("/a")));
        assert!(is_generation_only(&separate("/a"), &separate("/b")));
        assert!(!drafting(2).engine.requires_epoch(&separate("/a").engine));
        // Switched on, the capability needs the storage a new epoch lays out.
        let mut uncached = crate::test_support::default_config();
        uncached.engine.kv_cache.prefix_caching = false;
        uncached.engine.kv_cache.host_tier = false;
        let uncached = Epoch::of(uncached).expect("the configuration resolves");
        assert!(
            effects_of(&uncached, &base).has(proto::reload::UpdateKind::Epoch),
            "switching on"
        );
        for (what, edit) in &package {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert!(is_generation_only(&base, &next), "{what} is a generation");
        }

        // Only an epoch update's values build the engine: the daemon's own
        // options and a generation update's leave the build config equal.
        for (what, change) in host_daemon.iter().chain(package.iter()) {
            assert_eq!(
                crate::config::engine_config(&set(*change))
                    .expect("the configuration resolves")
                    .build_identity(),
                base.engine.build_identity(),
                "{what} is not a build-config value"
            );
        }
        for (what, change) in &epoch {
            assert_ne!(
                crate::config::engine_config(&set(*change))
                    .expect("the configuration resolves")
                    .build_identity(),
                base.engine.build_identity(),
                "{what} builds the engine"
            );
        }
    }

    /// Each epoch is reported with its status; the epoch that serves is the one of the highest
    /// number that is serving or on trial.
    #[test]
    fn epochs_are_reported_by_status() {
        let epochs = Epochs::default();
        let mut first = record();
        first.status = CoreEpochStatus::Trial;
        epochs.record_for_test(1, first);
        let mut second = record();
        second.status = CoreEpochStatus::Preparing;
        epochs.record_for_test(2, second);
        assert_eq!(
            epochs
                .serving()
                .map(|(epoch, record)| (epoch.number(), record.status)),
            Some((1, CoreEpochStatus::Trial))
        );

        // The epochs are reported ascending, each naming its number.
        let statuses = epochs.statuses();
        assert_eq!(
            statuses
                .iter()
                .map(|status| (status.epoch, status.status))
                .collect::<Vec<_>>(),
            vec![(1, CoreEpochStatus::Trial), (2, CoreEpochStatus::Preparing)]
        );
    }

    /// The epoch's engine configuration is written by the daemon into each
    /// launch file and read by the engine through this same type, so
    /// what the writer serializes must read
    /// back: an unset list is written as `null` and must be read as `None`,
    /// not refused.
    #[test]
    fn an_engine_config_reads_back_what_it_wrote() {
        let config = crate::test_support::default_config();
        let build = crate::config::engine_config(&config).expect("the configuration resolves");
        assert!(build.cuda_graph.decode_batch_sizes.is_none());
        let text = serde_json::to_string(&build).expect("an engine config is JSON");
        let read: proto::config::EngineConfig =
            serde_json::from_str(&text).expect("the engine config reads back through its writer");
        assert_eq!(read, build);
    }

    /// Epoch numbers strictly increase across allocations, records, and adopted high-water marks
    /// so a rolled-back or abandoned trial epoch is never reissued after a daemon `exec` or
    /// leader handover.
    #[test]
    fn epoch_allocation_is_strictly_monotonic_across_observations_and_records() {
        let epochs = Epochs::default();
        epochs.record_for_test(2, record());
        assert_eq!(epochs.highest_epoch(), 2);

        // Failed trials that never commit still advance the monotonic watermark.
        assert_eq!(epochs.allocate_epoch(2), 3);
        assert_eq!(epochs.allocate_epoch(2), 4);
        assert_eq!(epochs.highest_epoch(), 4);

        // After an exec/handover that adopts only serving epoch 2 beside the carried watermark 4,
        // the next allocation jumps directly to 5.
        let resumed = Epochs::default();
        resumed.observe_epoch(epochs.highest_epoch());
        resumed.record_for_test(2, record());
        assert_eq!(resumed.highest_epoch(), 4);
        assert_eq!(resumed.allocate_epoch(2), 5);
        assert_eq!(resumed.highest_epoch(), 5);
    }

    /// Announcing a route transition publishes `(epoch, share)` in one atomic watch update so a
    /// rollback from a split-share trial `(2, WHOLE / 2)` back to `(1, WHOLE)` never exposes a
    /// torn `(2, WHOLE)` state to subscribers.
    #[test]
    fn announce_route_publishes_epoch_and_share_atomically() {
        let epochs = std::sync::Arc::new(Epochs::default());
        let whole = hlse_core::updater::WHOLE;
        epochs.announce_route(2, whole / 2);

        let mut rx = epochs.route();
        assert_eq!(
            *rx.borrow_and_update(),
            Route {
                epoch: 2,
                share: whole / 2
            }
        );

        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_epochs = std::sync::Arc::clone(&epochs);
        let reader_stop = std::sync::Arc::clone(&stop);
        let reader = std::thread::spawn(move || {
            let rx = reader_epochs.route();
            while !reader_stop.load(std::sync::atomic::Ordering::Acquire) {
                let seen = *rx.borrow();
                assert!(
                    seen == Route {
                        epoch: 2,
                        share: whole / 2
                    } || seen
                        == Route {
                            epoch: 1,
                            share: whole
                        },
                    "observed torn route state: {seen:?}"
                );
            }
        });

        for _ in 0..2_000 {
            epochs.announce_route(1, whole);
            epochs.announce_route(2, whole / 2);
        }
        epochs.announce_route(1, whole);
        stop.store(true, std::sync::atomic::Ordering::Release);
        reader.join().expect("reader thread completes");

        assert!(rx.has_changed().expect("sender alive"));
        assert_eq!(
            *rx.borrow_and_update(),
            Route {
                epoch: 1,
                share: whole
            }
        );
        assert_eq!(
            epochs.routed(),
            Route {
                epoch: 1,
                share: whole
            }
        );
        assert_eq!(epochs.routed_share(), whole);
    }

    /// Concurrent `adopt_process` and `update_processes` mutations serialize under the process
    /// table lock without losing updates from either writer.
    #[test]
    fn adopt_process_and_update_processes_never_drop_concurrent_writes() {
        let epochs = std::sync::Arc::new(Epochs::default());
        let writers = 4u64;
        let per_writer = 50u64;
        std::thread::scope(|scope| {
            for worker in 0..writers {
                let epochs = std::sync::Arc::clone(&epochs);
                scope.spawn(move || {
                    for index in 0..per_writer {
                        let generation = worker * 1_000 + index + 1;
                        if worker % 2 == 0 {
                            epochs.adopt_process(ManagedProcess {
                                group: "engine".to_owned(),
                                rank: 0,
                                pid: Some(generation as u32),
                                epoch: Some(1),
                                build: "build".to_owned(),
                                generation,
                                state: proto::admin::ProcessState::Serving,
                                interface: None,
                            });
                        } else {
                            epochs.update_processes(|rows| {
                                rows.push(ManagedProcess {
                                    group: "engine".to_owned(),
                                    rank: 0,
                                    pid: Some(generation as u32),
                                    epoch: Some(1),
                                    build: "build".to_owned(),
                                    generation,
                                    state: proto::admin::ProcessState::Serving,
                                    interface: None,
                                });
                            });
                        }
                    }
                });
            }
        });
        assert_eq!(epochs.processes().len(), (writers * per_writer) as usize);
    }
}
