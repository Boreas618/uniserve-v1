//! What the engine's own tests serve from: a Storage Server on a thread of the test's process, the
//! launch of one main process serving the Qwen3-MoE fixture of the `models` crate, the kernel a
//! generation holds that no test launches, and the bound of a test's waits.
//!
//! The engine's unit tests and its integration tests share these, so they live in this
//! development crate rather than in the engine's test tree. None of them names an engine type:
//! the engine's unit tests link this crate beside their own build of the engine.

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use proto::config::{EngineArgs, WorkerGroupConfig};

/// The bound of a test's wait that only a defect reaches: a passing test's waits end on the event
/// they wait for, long before it.
pub const LONG: Duration = Duration::from_secs(60);

/// The bound of a test's wait for an engine's start, which builds the module of its packages:
/// the registry's limit of one build (`registry::BUILD_TIMEOUT`), past which the build and the
/// start fail, and [`LONG`] for every other step of the start. A build waits behind every other
/// build of the same package on the host (its build lock), whose own sources may have changed
/// since the last, so the time a start takes on a host of other engines and other source trees
/// is no defect's, while a start that fails ends the wait at once: the engine states `Failed`
/// or closes its interfaces.
pub const START_TIMEOUT: Duration = registry::BUILD_TIMEOUT.saturating_add(LONG);

/// A kernel a test's generation holds and never launches: the C library's `getpid`, which takes
/// no argument and touches no state, stands in for a package's launch entry, so a runner's
/// generation, its graphs' bindings and their comparisons hold entries without a device.
///
/// # Panics
///
/// When the process's C library cannot be opened by its soname.
#[expect(clippy::unwrap_used, reason = "test support fails the test that asks")]
pub fn unlaunched_kernel() -> Arc<ops::Image> {
    let library = platform::NativeLibrary::open("libc.so.6").unwrap();
    Arc::new(ops::Image::load_native(library, "getpid").unwrap())
}

/// The deployment [`launch`] serves, and the one a test's sessions are of.
pub const DEPLOYMENT: &str = "model";

/// The request slots [`launch`]'s one rank holds.
pub const SLOTS: u32 = 4;

/// A storage server on a thread of the test's process, serving on a socket of its own directory
/// and publishing its readiness record beside it as a daemon's does; stopped when dropped.
pub struct StorageServer {
    /// The socket the server serves on.
    pub socket: PathBuf,
    /// What stops the server's loop.
    control: Arc<storage_server::Control>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The claim of [`DEPLOYMENT`] the test holds as a daemon does, connected at its first
    /// [`StorageServer::claim`]: an engine's head opens its session only under it.
    daemon: std::sync::Mutex<Option<storage::ClaimClient>>,
    _directory: tempfile::TempDir,
}

impl StorageServer {
    /// Starts the server, which leaves none of the host's available storage to other processes
    /// and runs neither the Mooncake connector nor the Transfer Server. Its socket is bound and
    /// its record published before this returns, so a client connects at once.
    ///
    /// # Panics
    ///
    /// When the directory, the socket, the record or the wake pipe cannot be made.
    #[expect(
        clippy::unwrap_used,
        reason = "test support fails the test that starts it"
    )]
    pub fn start() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("storage.sock");
        let (listener, starting) = service::host::bind::<storage::Settings>(&socket)
            .unwrap()
            .owned(&socket)
            .unwrap();
        let lock = starting
            .finish(&service::Readiness::of_process(
                service::State::Serving,
                None,
                service::Endpoints::default(),
                storage::Settings::default(),
            ))
            .unwrap();
        let control = Arc::new(storage_server::Control::new().unwrap());
        let serving = Arc::clone(&control);
        let thread = std::thread::spawn(move || {
            // The socket's lock is held for as long as the server serves.
            let _lock = lock;
            // A server of no children that leaves the host's storage to no other process.
            let settings = ::storage::Settings {
                server: ::storage::ServerSettings {
                    host_reserve_gib: 0,
                    ..::storage::ServerSettings::default()
                },
                connector: None,
            };
            let mut server = storage_server::Server::new(listener, settings, None).unwrap();
            server.run(&serving).unwrap();
        });

        Self {
            socket,
            control,
            thread: Some(thread),
            daemon: std::sync::Mutex::new(None),
            _directory: directory,
        }
    }

    /// Claims `epoch` of [`DEPLOYMENT`] at the server as its daemon does, naming no scope, and
    /// returns the claim's token: what an engine's head of the epoch states to open its session
    /// (`storage::Role::Head`). Every epoch claimed so far stays claimed, under one token.
    ///
    /// # Panics
    ///
    /// When the server cannot be reached or refuses the claim.
    #[expect(
        clippy::unwrap_used,
        reason = "test support fails the test that claims"
    )]
    pub fn claim(&self, epoch: u64) -> [u8; 16] {
        let mut daemon = service::lock(&self.daemon);
        let client = match &mut *daemon {
            Some(client) => client,
            slot @ None => {
                slot.insert(storage::ClaimClient::connect(&self.socket, DEPLOYMENT).unwrap())
            }
        };
        client
            .claim(storage::Claimant::Head, epoch, Vec::new(), Vec::new())
            .unwrap()
            .0
    }
}

impl Drop for StorageServer {
    #[expect(
        clippy::unwrap_used,
        reason = "test support fails the test that stops it"
    )]
    fn drop(&mut self) {
        self.control.stop();

        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

/// The launch of epoch 1's one main process, engine 1, serving the Qwen3-MoE fixture in BF16
/// (`crate::fixtures::qwen3_moe_bf16`) on one rank of one group of [`SLOTS`] request slots, on
/// the device the configuration defaults to: decode buckets of one and two rows, prefill buckets
/// of up to 32 tokens.
///
/// # Panics
///
/// Never: the slots and the bucket sizes are positive constants.
#[expect(clippy::unwrap_used, reason = "constant slots and bucket sizes")]
pub fn launch() -> EngineArgs {
    let checkpoint = crate::fixtures::qwen3_moe_bf16()
        .to_string_lossy()
        .into_owned();
    let group = WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        1,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
    );
    let sizes = |sizes: &[u32]| {
        Some(
            sizes
                .iter()
                .map(|size| NonZeroU32::new(*size).unwrap())
                .collect(),
        )
    };

    let config = proto::config::EngineConfig {
        executable: proto::BUILD.to_owned(),
        model: proto::config::ModelConfig {
            model: checkpoint,
            base: None,
            lora_path: None,
            max_model_len: 64,
            dtype: proto::request::ModelDtype::BFloat16,
            quantization: Default::default(),
            generation_limits: Default::default(),
            bos: 1,
            eos: vec![2],
        },
        parallel: proto::config::ParallelConfig {
            tensor_parallel_size: NonZeroUsize::MIN,
            data_parallel_size: NonZeroUsize::MIN,
            engine_host: "localhost".to_owned(),
            worker_groups: vec![group.clone()],
        },
        max_running_requests: NonZeroUsize::new(SLOTS as usize).unwrap(),
        max_num_batched_tokens: None,
        max_logprobs: 2,
        device: Default::default(),
        // A prefill of up to 32 tokens and a batch of up to two rows: what the buckets capture.
        scheduler: proto::config::SchedulerConfig {
            chunked_prefill_size: NonZeroUsize::new(32),
            max_batch: NonZeroUsize::new(2).unwrap(),
            max_num_batched_tokens: 32,
            ..Default::default()
        },
        media: Default::default(),
        mem_fraction_static: 0.9,
        load: Default::default(),
        kv_cache: Default::default(),
        moe: Default::default(),
        cuda_graph: proto::config::CudaGraphConfig {
            decode_batch_sizes: sizes(&[1, 2]),
            prefill_token_sizes: sizes(&[16, 32]),
        },
        compile: Default::default(),
        worker: Default::default(),
        speculative: Default::default(),
        video: Default::default(),
        profiling: Default::default(),
        kv_events: Default::default(),
        package: None,
        builtins: crate::builtins::package(),
    };

    let mut launch = EngineArgs::new(config);
    launch.deployment = DEPLOYMENT.to_owned();
    launch.epoch = 1;
    launch.engine = 1;
    launch.host = "localhost".to_owned();
    launch.devices = vec![0];
    launch.group = group.id.0.clone();
    launch.world_size = 1;
    launch
}
