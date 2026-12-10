//! Epochs: what a deployment executes.
//!
//! An epoch is one engine build with its build configuration, executed: its
//! engines on every node, their graphs and the storage they create. The
//! leader's daemon keeps one [`EpochRecord`] per epoch: the
//! [`proto::config::EngineConfig`] it executes and its [`EpochState`].
//!
//! A configuration change is routed by comparing what it moves ([`change`]):
//! with the build configuration unchanged and only the root package's module or
//! the graphs' options different, the serving engines take them as a generation;
//! with a
//! different build configuration or engines of another build, a new epoch is started
//! beside the serving one; a change of the daemon's own options is an exec
//! of the daemon. Nothing about a change is declared by the change itself. The
//! update that moves the deployment is `crate::updates::update::Update`; this
//! module holds the records it writes.

use std::collections::BTreeMap;
use std::sync::Mutex;

use proto::admin::{EpochState, EpochStatus, ManagedProcess};

use crate::config::Config;

/// What the leader's daemon records of one epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochRecord {
    /// What built the epoch, with the build its engines run (`executable`): the generation it
    /// executes now.
    pub config: proto::config::EngineConfig,
    /// The build configuration a generation's trial keeps as the previous generation's: a
    /// rollback returns to it, and a commit drops it.
    pub previous: Option<proto::config::EngineConfig>,
    /// Where the epoch is in its life.
    pub status: EpochState,
    /// The generation: the number the epoch's own engines gave the package
    /// module they execute, read from their `Parked` or `Serving` report and never
    /// invented here. It is not a process's identity: that is
    /// [`ManagedProcess::generation`], the launch generation, allocated by
    /// the deployment's engine control (`EngineControl::launch_number`).
    pub generation: Option<u64>,
}

/// The identity of an epoch the daemon keeps a record of. Records are never removed, so an
/// operation on an `EpochId`'s record always finds it: only [`Epochs`] makes one, when it records
/// the epoch or reads its record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct EpochId(u64);

impl EpochId {
    /// The epoch's number.
    pub fn number(self) -> u64 {
        self.0
    }
}

/// The recorded epochs alongside the monotonic high-water mark of every epoch number ever issued
/// or observed for this deployment.
#[derive(Debug, Default)]
struct EpochTable {
    records: BTreeMap<u64, EpochRecord>,
    highest: u64,
}

/// The epochs a deployment's daemon keeps and the processes it manages on
/// its node: the state its sampled gauges (`hlse_epoch_state`) and `process` events
/// report and a change is routed by.
#[derive(Debug)]
pub struct Epochs {
    records: Mutex<EpochTable>,
    /// The node's process table, which the daemon that supervises the node's processes keeps
    /// current as they start and end; these records add what each launch is.
    processes: ProcessTable,
    /// The epoch requests were last moved to: the request path of this daemon follows it by
    /// moving its hold onto that epoch's engine.
    served: tokio::sync::watch::Sender<u64>,
    /// The thousandths of the new requests of the replicas an update moves that the served
    /// epoch takes, the rest staying on the epoch each replica serves
    /// (`hlse_core::updater::WHOLE`: every one).
    share: tokio::sync::watch::Sender<u32>,
}

impl Default for Epochs {
    fn default() -> Self {
        Self {
            records: Mutex::default(),
            processes: ProcessTable::default(),
            served: tokio::sync::watch::Sender::new(0),
            share: tokio::sync::watch::Sender::new(hlse_core::updater::WHOLE),
        }
    }
}

/// A node's process table: the daemon's supervision writes it, and the epoch records report it.
pub type ProcessTable = std::sync::Arc<Mutex<Vec<ManagedProcess>>>;

impl Epochs {
    /// No epoch built yet, over the node's process table `processes`.
    pub fn new(processes: ProcessTable) -> Self {
        Self {
            processes,
            ..Self::default()
        }
    }

    /// States that `epoch` takes `share` thousandths of the new requests of the replicas an
    /// update moves from now on, the rest staying on the epoch each serves.
    pub fn announce_route(&self, epoch: u64, share: u32) {
        self.share.send_replace(share);
        self.served.send_replace(epoch);
    }

    /// The thousandths of the new requests the served epoch takes now.
    pub fn routed_share(&self) -> u32 {
        *self.share.borrow()
    }

    /// The thousandths of the new requests the served epoch takes, as they change.
    pub fn share(&self) -> tokio::sync::watch::Receiver<u32> {
        self.share.subscribe()
    }

    /// The epoch that was last stated to serve, as it changes.
    pub fn served(&self) -> tokio::sync::watch::Receiver<u64> {
        self.served.subscribe()
    }

    /// Records `record` as epoch `epoch`'s, replacing what was recorded of
    /// that epoch before, and advances the monotonic epoch high-water mark.
    pub fn record(&self, epoch: u64, record: EpochRecord) -> EpochId {
        let mut table = service::lock(&self.records);
        table.highest = table.highest.max(epoch);
        table.records.insert(epoch, record);
        EpochId(epoch)
    }

    /// Advances the monotonic epoch high-water mark to at least `epoch`, without recording a
    /// live epoch entry. Used across daemon `exec`, planned leader handover, and pre-fix Storage
    /// Server adoption so previously issued or discarded epoch numbers are never reused.
    pub fn observe_epoch(&self, epoch: u64) {
        let mut table = service::lock(&self.records);
        table.highest = table.highest.max(epoch);
    }

    /// The highest epoch number recorded, observed, or allocated for this deployment.
    pub fn highest_epoch(&self) -> u64 {
        let table = service::lock(&self.records);
        table
            .highest
            .max(table.records.keys().copied().max().unwrap_or(0))
    }

    /// Allocates the next strictly greater epoch number above `floor` and every epoch previously
    /// recorded, observed, or allocated, advancing the high-water mark atomically.
    pub fn allocate_epoch(&self, floor: u64) -> u64 {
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
    pub fn recorded(&self, epoch: u64) -> Option<EpochId> {
        service::lock(&self.records)
            .records
            .contains_key(&epoch)
            .then_some(EpochId(epoch))
    }

    /// Runs `change` on the record of `epoch`, which is kept since it is recorded.
    #[expect(
        clippy::expect_used,
        reason = "an `EpochId`'s record exists: only `Epochs` makes one, and no record is \
                  ever removed"
    )]
    fn change_record(&self, epoch: EpochId, change: impl FnOnce(&mut EpochRecord)) {
        let mut table = service::lock(&self.records);
        let record = table
            .records
            .get_mut(&epoch.0)
            .expect("a recorded epoch's record is never removed");
        change(record);
    }

    /// Records that epoch `epoch` switched to its next generation, built from `config`, on trial,
    /// keeping the configuration it executed before as the previous generation's.
    pub fn switched(&self, epoch: EpochId, config: proto::config::EngineConfig) {
        self.change_record(epoch, |record| {
            record.previous = Some(std::mem::replace(&mut record.config, config));
            if record.status == EpochState::Serving {
                record.status = EpochState::Trial;
            }
        });
    }

    /// Records that epoch `epoch`'s new generation is what serves and the
    /// previous generation is no longer kept.
    pub fn committed(&self, epoch: EpochId) {
        self.change_record(epoch, |record| {
            record.previous = None;
            record.status = EpochState::Serving;
        });
    }

    /// Ends a generation's trial by putting the previous generation back:
    /// what the epoch executed before the update is what it executes again.
    /// An epoch that kept none executes what it executed.
    pub fn rolled_back(&self, epoch: EpochId) {
        self.change_record(epoch, |record| {
            if let Some(previous) = record.previous.take() {
                record.config = previous;
            }
            record.status = EpochState::Serving;
        });
    }

    /// Epoch `epoch`'s record, if the daemon keeps one.
    pub fn get(&self, epoch: u64) -> Option<EpochRecord> {
        service::lock(&self.records).records.get(&epoch).cloned()
    }

    /// Every epoch the daemon keeps, by number.
    pub fn records(&self) -> BTreeMap<u64, EpochRecord> {
        service::lock(&self.records).records.clone()
    }

    /// The epoch that serves requests: the highest numbered one that is
    /// serving or on trial.
    pub fn serving(&self) -> Option<(EpochId, EpochRecord)> {
        service::lock(&self.records)
            .records
            .iter()
            .rev()
            .find(|(_, record)| matches!(record.status, EpochState::Serving | EpochState::Trial))
            .map(|(epoch, record)| (EpochId(*epoch), record.clone()))
    }

    /// Records `adopted`, a process the daemon's next image took over: the
    /// row its daemon's service already lists for the same launch (group, rank
    /// and launch generation) takes the epoch, build and state it serves under
    /// and keeps the pid the service read; a row is added when none lists it.
    pub fn adopt_process(&self, adopted: ManagedProcess) {
        let mut processes = self.processes();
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
        self.set_processes(processes);
    }

    /// Replaces the node's process table with `processes`.
    pub fn set_processes(&self, processes: Vec<ManagedProcess>) {
        *service::lock(&self.processes) = processes;
    }

    /// The node's process table.
    pub fn processes(&self) -> Vec<ManagedProcess> {
        service::lock(&self.processes).clone()
    }

    /// Every epoch's record, ascending by number, whose state `hlse_epoch_state` samples.
    pub fn statuses(&self) -> Vec<EpochStatus> {
        service::lock(&self.records)
            .records
            .iter()
            .map(|(epoch, record)| EpochStatus {
                epoch: *epoch,
                engine_config: record.config.clone(),
                generation: record.generation,
                status: record.status,
            })
            .collect()
    }
}

/// What a configuration change moves, and so the least it needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Nothing an engine executes changed.
    None,
    /// Only the root package's module or the graphs' options changed: the serving engines take
    /// them as a generation.
    Generation,
    /// The build configuration or the engines' build changed: a new epoch
    /// starts beside the serving one.
    Epoch,
    /// The daemon's own options changed: the daemon is passed on to a
    /// successor, whose own routing applies what else the change states.
    Host,
}

/// A deployment as the daemon routes a change between: its configuration and the build config
/// it builds an engine from.
#[derive(Debug, Clone, PartialEq)]
pub struct Epoch {
    /// The configuration.
    pub config: Config,
    /// What it builds the epoch's engines from, resolved once from `config`.
    pub engine: proto::config::EngineConfig,
}

impl Epoch {
    /// The deployment `config` describes.
    ///
    /// # Errors
    ///
    /// Fails when the configuration does not resolve into an engine configuration
    /// ([`crate::config::engine_config`]): its deployment file does not read or place.
    pub fn of(config: Config) -> anyhow::Result<Self> {
        Ok(Self {
            engine: crate::config::engine_config(&config)?,
            config,
        })
    }
}

/// What `next` changes of `previous`, by the effects its options declare
/// ([`proto::reload`]): the daemon's own options first, then an epoch (an option that builds the
/// engine, a replaced Storage Server or another build of the engines), then the options a
/// generation takes, the root package's module among them. A change of options that take effect at the
/// next step alone is `None`: no update moves it.
pub fn change(previous: &Epoch, next: &Epoch) -> Change {
    let effects = proto::reload::Effects::of(&proto::reload::changes(
        Some(&previous.config),
        &next.config,
    ));
    if effects.daemon {
        Change::Host
    } else if effects.has(proto::reload::Effect::Epoch)
        || previous.engine.executable != next.engine.executable
    {
        // Engines of another build run another image: they are started beside the serving
        // ones.
        Change::Epoch
    } else if effects.has(proto::reload::Effect::Generation) {
        // Another root package's module, whose model, schedule and probes the engines serve, or
        // other graph options: the graphs are captured again.
        Change::Generation
    } else {
        Change::None
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroUsize};

    use super::*;

    /// A serving epoch's record at the default configuration.
    fn record() -> EpochRecord {
        let config = Config::default();
        EpochRecord {
            config: crate::config::engine_config(&config).expect("the configuration resolves"),
            previous: None,
            status: EpochState::Serving,
            generation: None,
        }
    }

    /// Another checkpoint's weights are other keys, so only a new epoch reads them: a change of
    /// the model's files that fell to a generation update would report an update that moved
    /// nothing.
    #[test]
    fn a_change_of_the_models_files_is_an_epoch_change() {
        let serving = Epoch::of(Config::default()).expect("the configuration resolves");
        let mut other = Config::default();
        other.checkpoint.model = Some("org/other-model".to_owned());
        assert_eq!(
            change(
                &serving,
                &Epoch::of(other).expect("the configuration resolves")
            ),
            Change::Epoch
        );
    }

    /// The engines of a deployment run the build of the daemon image that started them with the
    /// compile environment its sysroot locks: once the daemon runs an image of another build, or
    /// serves with a sysroot that locks another compile environment, its next update of the same
    /// configuration is an epoch, which starts engines of its own image beside the serving ones.
    /// The same build in a sysroot at another path is no change of the engines.
    #[test]
    fn engines_of_another_build_than_the_daemons_are_an_epoch_change() {
        let next = Epoch::of(Config::default()).expect("the configuration resolves");
        let sysroot = builder::sysroot::locate().expect("a development build locates its sysroot");
        assert_eq!(
            next.engine.executable,
            builder::sysroot::build_in(sysroot.path())
        );
        assert_eq!(change(&next, &next), Change::None);

        let mut serving = next.clone();
        serving.engine.executable = "1.0.0+0123456789abcdef".to_owned();
        assert_eq!(change(&serving, &next), Change::Epoch);

        // The same executable serving with a sysroot that locks another compile environment.
        let mut relocked = next.clone();
        relocked.engine.executable = format!("{} {}", proto::ENGINE_BUILD, "0".repeat(64));
        assert_eq!(change(&relocked, &next), Change::Epoch);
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
        let mut config = Config::default();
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
            let mut config = Config::default();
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
                config.engine.mem_fraction_static = 0.9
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
            (
                "speculative_config.num_draft_tokens",
                |config: &mut Config| config.engine.speculative.num_draft_tokens = 4,
            ),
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
            ("sanitizer_config.memory_limit", |config: &mut Config| {
                config.diagnostics.sanitizer.memory_limit = 1 << 30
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
                config.engine.mem_fraction_static = 0.5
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

        let base = Epoch::of(Config::default()).expect("the configuration resolves");
        assert_eq!(change(&base, &base), Change::None, "no change");
        for (what, edit) in &step {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert_eq!(change(&base, &next), Change::None, "{what} moves no update");
            assert!(
                !base.engine.requires_epoch(&next.engine),
                "{what} must not require an epoch on EngineConfig"
            );
            let changes = proto::reload::changes(Some(&base.config), &next.config);
            assert_eq!(
                proto::reload::Effects::of(&changes).heaviest(),
                Some(proto::reload::Effect::Step),
                "{what} takes effect at the next step"
            );
        }

        for (what, edit) in &host_daemon {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert_eq!(
                change(&base, &next),
                Change::Host,
                "{what} is the daemon's own option"
            );
            // The daemon's next image serves the daemon's options the change states, so the
            // change it applies again executes nothing.
            let mut successor = base.config.clone();
            proto::reload::Reload::take(
                &mut successor,
                &next.config,
                proto::reload::Effect::Daemon,
            );
            assert_eq!(
                successor, next.config,
                "the successor of a change of {what} serves it"
            );
        }
        for (what, edit) in &epoch {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert_eq!(
                change(&base, &next),
                Change::Epoch,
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
            let mut config = Config::default();
            config.engine.speculative.num_draft_tokens = drafts;
            Epoch::of(config).expect("the configuration resolves")
        };
        assert_eq!(change(&drafting(2), &drafting(4)), Change::Generation);
        assert_eq!(change(&drafting(2), &base), Change::Generation);
        // A drafter released as a checkpoint of its own is loaded beside the serving weights as
        // the drafts' drafter is: another one is a generation as well.
        let separate = |directory: &str| {
            let mut config = drafting(2).config;
            config.engine.speculative.model_dir = Some(directory.into());
            Epoch::of(config).expect("the configuration resolves")
        };
        assert_eq!(change(&drafting(2), &separate("/a")), Change::Generation);
        assert_eq!(change(&separate("/a"), &separate("/b")), Change::Generation);
        assert!(!drafting(2).engine.requires_epoch(&separate("/a").engine));
        // Switched on, the capability needs the storage a new epoch lays out.
        let mut uncached = Config::default();
        uncached.engine.kv_cache.prefix_caching = false;
        uncached.engine.kv_cache.host_tier = false;
        let uncached = Epoch::of(uncached).expect("the configuration resolves");
        assert_eq!(change(&uncached, &base), Change::Epoch, "switching on");
        for (what, edit) in &package {
            let next = Epoch::of(set(*edit)).expect("the configuration resolves");
            assert_eq!(
                change(&base, &next),
                Change::Generation,
                "{what} is a generation"
            );
        }

        // Only an epoch update's values build the engine: the daemon's own
        // options and a generation update's leave the build config equal.
        for (what, change) in host_daemon.iter().chain(package.iter()) {
            assert_eq!(
                crate::config::engine_config(&set(*change))
                    .expect("the configuration resolves")
                    .build_part()
                    .identity(),
                base.engine.build_part().identity(),
                "{what} is not a build-config value"
            );
        }
        for (what, change) in &epoch {
            assert_ne!(
                crate::config::engine_config(&set(*change))
                    .expect("the configuration resolves")
                    .build_part()
                    .identity(),
                base.engine.build_part().identity(),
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
        first.status = EpochState::Trial;
        epochs.record(1, first);
        let mut second = record();
        second.status = EpochState::Preparing;
        epochs.record(2, second);
        assert_eq!(
            epochs
                .serving()
                .map(|(epoch, record)| (epoch.number(), record.status)),
            Some((1, EpochState::Trial))
        );

        // The epochs are reported ascending, each naming its number.
        let statuses = epochs.statuses();
        assert_eq!(
            statuses
                .iter()
                .map(|status| (status.epoch, status.status))
                .collect::<Vec<_>>(),
            vec![(1, EpochState::Trial), (2, EpochState::Preparing)]
        );
    }

    /// The epoch's engine configuration is written by the daemon into each
    /// launch file and read by the engine through this same type, so
    /// what the writer serializes must read
    /// back: an unset list is written as `null` and must be read as `None`,
    /// not refused.
    #[test]
    fn an_engine_config_reads_back_what_it_wrote() {
        let config = Config::default();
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
        epochs.record(2, record());
        assert_eq!(epochs.highest_epoch(), 2);

        // Failed trials that never commit still advance the monotonic watermark.
        assert_eq!(epochs.allocate_epoch(2), 3);
        assert_eq!(epochs.allocate_epoch(2), 4);
        assert_eq!(epochs.highest_epoch(), 4);

        // After an exec/handover that adopts only serving epoch 2 beside the carried watermark 4,
        // the next allocation jumps directly to 5.
        let resumed = Epochs::default();
        resumed.observe_epoch(epochs.highest_epoch());
        resumed.record(2, record());
        assert_eq!(resumed.highest_epoch(), 4);
        assert_eq!(resumed.allocate_epoch(2), 5);
        assert_eq!(resumed.highest_epoch(), 5);
    }
}
