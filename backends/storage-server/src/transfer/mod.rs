//! The Transfer Server: the Storage Server's child process that copies
//! bytes between the storage the server holds.
//!
//! The server runs it as its child (`crate::child`) and starts it again
//! when it ends, so a fault in a copy or a CUDA context ends this process
//! and never the server, which creates no CUDA context of its own. It knows
//! the allocations the server gives it (retained storages: CUDA VMM
//! allocations through their POSIX handles and host memfds; and page
//! pools) and copies between them: it knows nothing of models,
//! configurations, requests or byte encodings.
//!
//! It is also the server's allocator of device storage, so a server that
//! serves GPUs always runs one.
//!
//! It copies by its host's calibration ([`calibration`]), which the
//! calibration step measured when the server started and the server gives it:
//! the GPUs it copies on, the bandwidth and per-copy cost of every link (each
//! GPU's own storage, each pair of GPUs, each GPU to and from host storage,
//! and host storage to itself), the device storage its context takes on each
//! GPU, and the rate of copies from other hosts. When it starts it finds its
//! GPUs among those the driver shows (`devices`), connects as
//! [`Role::Transfer`] and reports the links, the ends, the READ rates and the
//! contexts ([`Request::Measured`]); it creates no context to start. It holds a GPU's context only while
//! it has work on the GPU, reserved in the GPU's quotas at the context's bytes
//! meanwhile (`contexts`). It runs the server's tasks ([`Event::Task`]): every move
//! goes to the copy thread of its link and of what runs its copies ([`copy
//! threads`]), by path:
//!
//! | Source → destination | Runs on |
//! | --- | --- |
//! | one GPU's storage → the same GPU | that GPU's hardware copy engines (`platform::copy` / `PitchedBatch`) so transfers never contend for SMs with live serving |
//! | GPU → another GPU of the host | the destination's copy engines, reading over the GPUs' link |
//! | host → GPU, GPU → host | the GPU's copy engines, with the host storage registered |
//! | another host's GPU of the NVLink fabric ↔ this host | the local GPU's copy engines (for host storage, those of the GPU nearest the storage's NUMA node with the fastest calibrated link to it), with the fabric handle imported |
//! | host → host | the CPU |
//! | another host's GPU or host storage → this host | READs this host's NIXL agent or Transfer Engine posts, through the network adapters, by the transport the span names (`network`) |
//!
//! Intra-GPU, cross-GPU NVLink P2P, and host-device transfers stay on hardware copy engines or
//! network adapters so background copies never queue behind live serving CUDA graphs on SMs. A
//! same-GPU read-only mapping instead of a copy is the worker's own (it
//! maps the storage from the server). A link from another host has a copy thread
//! of its own at the calibrated rate of copies from another host into its
//! destination, reported when it first copies ([`Request::Measured`]), with
//! the chunks, priorities and budget of every copy thread.
//!
//! The same agent, or engine, serves other hosts' READs and WRITEs of this host's storage: the
//! server has it place the byte ranges a peer asks to expose ([`Event::Register`]) in the
//! staging it keeps for the peer's connection (`staging`), a read range copied into its place
//! first, and it reports the places and its metadata ([`Request::Registered`]); the places, the
//! allocations their ranges lie in and the GPU contexts they need stay until the server ends the
//! exposure ([`Event::Deregister`]), a written one landed first, and the Transfer Server then
//! reports its end ([`Request::Deregistered`]). Each staging chunk is released immediately once
//! all of its places have returned, so idle chunks and GPU holds never accumulate across
//! exposures. A task READing from or WRITing into another
//! host ends its exposures there once it ended, except a task that ended lost, whose exposures
//! stay while this process runs (`network::Leases`).
//! What waits on another host, on a GPU's context or on a registration runs
//! on a helper or copy thread, so the main thread keeps taking the server's
//! events and the copy threads' reports meanwhile, and places the reservations the
//! other threads wait for.
//!
//! It also creates device storage the server holds from then on: an epoch's
//! weights returning from host storage need storage on their GPUs, and the
//! server creates no CUDA context ([`Event::Allocate`]). It creates the
//! allocation on a helper, unmapped and retainable through a POSIX
//! descriptor, and sends the descriptor ([`Request::Allocated`]): the
//! descriptor keeps the storage, and the server gives it back for a copy.
//! Where the GPU makes fabric-exportable storage (multi-node NVLink with
//! IMEX), the allocation exports a fabric handle too, which only its creator
//! exports and which imports on another host of the fabric only while the
//! creator holds the creating handle: it reports the handle with the
//! descriptor and keeps the creating handle until the server frees the
//! storage ([`Event::StoragesReleased`]), so another host's Transfer Server
//! copies the storage over the fabric rather than READ it. The creating handle holds no GPU
//! context: the driver keeps the allocation and its fabric export while this process holds no
//! context on the GPU, and NVML lists it on no GPU meanwhile. Its fabric handles end with the
//! process, and the server records none of them after it ended.
//!
//! A storage the server frees has left its GPU, as far as this process goes, when the server
//! responds to the request that freed it: the server names every freed storage this process
//! holds ([`Event::StoragesReleased`]), and this process reports it released
//! ([`Request::Released`]), which that response waits for, only once it holds nothing of it.
//! Each of these holds the storage's device memory: the allocation the server gave, which a task
//! that copies it holds until its copies end; the import mappings its GPU sessions made of it,
//! whose unmap and import-handle release run on the reclaimer after the allocation's last drop;
//! and the creating handle. The release waits for the last drop, then for the reclaimer to have
//! run those teardowns, and releases the creating handle, before it reports
//! (`TransferServer::release`).
//!
//! It reports each task's progress and end ([`Request::Copied`]) only
//! after the host saw the copies complete (an event its copy thread waited for, or a
//! READ it polled), so no CUDA event crosses a process. It ends when the
//! server closes its connection.

pub mod calibration;
mod contexts;
mod devices;
mod fabric_cache;
pub(crate) mod mooncake;
mod network;
pub(crate) mod nixl;
mod ports;
pub(crate) mod staging;
mod storage;
pub(crate) mod tcp;
mod threads;
mod transport;

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak, mpsc};
use std::time::Duration;

use ::storage::client::Client;
use ::storage::protocol::{
    Allocation, Event, FabricHandle, Link, LinkEnd, LinkShare, PeerReader, Priority, Registration,
    Request, Response, Role, Rounds, Span, StorageTag, TaskFailure, TaskStatus,
};
use ::storage::settings::Transports;
use platform::{Admission, Background, DeviceId, PhysicalAllocation};
use rustix::event::{PollFd, PollFlags, poll};

pub use calibration::Calibration;
use contexts::{Contexts, GpuContext, Hold, Reservation, Reservations};
use devices::Gpus;
use fabric_cache::{FabricCache, Tracked};
use network::{Exposure, Inbound, Leases, Network};
use staging::Staging;
use storage::{Fabric, Held, Mapping};
use threads::{CopyThreads, End, Policy, Runner, Sources, ThreadKey};
pub use transport::RemoteHardware;

/// Lazily initialized cell that caches only a successful [`Ok`] value and allows subsequent
/// callers to retry after a transient [`Err`] (such as temporary CUDA OOM or RDMA registration
/// pressure).
///
/// Reads after initialization are lock-free ([`OnceLock::get`]). Concurrent uninitialized callers
/// serialize on `init` so at most one initializer runs at a time without ever caching a failure.
pub(super) struct TryOnce<T> {
    value: OnceLock<T>,
    init: Mutex<()>,
}

impl<T> Default for TryOnce<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TryOnce<T> {
    pub(super) const fn new() -> Self {
        Self {
            value: OnceLock::new(),
            init: Mutex::new(()),
        }
    }

    pub(super) fn get(&self) -> Option<&T> {
        self.value.get()
    }

    pub(super) fn get_or_try_init<E>(&self, init: impl FnOnce() -> Result<T, E>) -> Result<&T, E> {
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let _guard = ::service::lock(&self.init);
        if let Some(value) = self.value.get() {
            return Ok(value);
        }
        let value = init()?;
        Ok(self.value.get_or_init(|| value))
    }

    /// Non-blocking sibling of [`Self::get_or_try_init`]: returns `Ok(Some(value))` when already
    /// initialized or when this thread acquires `self.init` uncontended and runs `init`, and
    /// returns `Ok(None)` immediately when another thread is currently running `init`.
    ///
    /// Used by multi-link copy threads to work-steal distinct unimported allocations in parallel
    /// instead of colliding in lockstep on the same [`TryOnce`] mutex while slow CUDA VMM imports
    /// are in flight.
    pub(super) fn try_get_or_try_init<E>(
        &self,
        init: impl FnOnce() -> Result<T, E>,
    ) -> Result<Option<&T>, E> {
        if let Some(value) = self.value.get() {
            return Ok(Some(value));
        }
        let _guard = match self.init.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(None),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        };
        if let Some(value) = self.value.get() {
            return Ok(Some(value));
        }
        let value = init()?;
        Ok(Some(self.value.get_or_init(|| value)))
    }
}

/// How the Transfer Server copies: what its server tells it when it starts it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Options {
    /// How long one chunk of a copy lasts at its link's bandwidth: far
    /// below one scheduler step of the epoch that executes beside the
    /// copies, so a copy engine turns to that epoch's copies, and to
    /// higher-priority tasks, between chunks.
    pub chunk: Duration,
    /// How often a running task reports its progress at most.
    pub progress: Duration,
    /// Whether the server serves other hosts (it accepts them on a TCP endpoint), whose READs
    /// of this host need the NIXL agent from the start.
    pub serves_peers: bool,
    /// The transports the NIXL agent takes between hosts.
    pub transports: Transports,
    /// Whether handoffs may cross hosts over Mooncake Transfer Engine (the server's
    /// `handoff_transports`): a server that serves other hosts then starts its engine with the
    /// process, as it starts its NIXL agent.
    pub mooncake: bool,
    /// The node the server serves, by its name in the deployment (an entry of its `hosts`, which
    /// every node resolves): the other nodes' Transfer Engines reach this one there.
    pub node: String,
    /// Per-peer transfer staging cap on each exposed end, in bytes; unbounded by an explicit cap
    /// when `None`.
    #[serde(default)]
    pub peer_staging_bytes: Option<u64>,
    /// Monotonic reader identity (`(server_id, generation)`) stamped by the parent Storage Server
    /// on every Transfer Server launch so peers can settle revoked fabric exposures across
    /// reconnects and Transfer Server restarts.
    #[serde(default)]
    pub reader: Option<PeerReader>,
    /// The host's calibration, measured when the server started: the GPUs to copy on (the
    /// CUDA driver loads only when it states one), the device storage the context takes on
    /// each, and the cost of every path it copies over; a copy over a path it does not state
    /// fails, naming the path.
    pub calibration: Calibration,
}

impl Options {
    /// The options of a server serving with `settings` and the host's `calibration`.
    pub fn of(settings: &::storage::ServerSettings, node: &str, calibration: Calibration) -> Self {
        Self {
            chunk: settings.transfer_chunk(),
            progress: settings.transfer_progress(),
            serves_peers: settings.tcp.is_some(),
            transports: settings.nixl_transports,
            mooncake: settings
                .handoff_transports
                .contains(&hlse::kv::Transport::Mooncake),
            node: node.to_owned(),
            peer_staging_bytes: settings.peer_staging_bytes,
            reader: None,
            calibration,
        }
    }
}

use crate::Error;

/// Find the GPUs to serve (the calibrated ones), say hello on `channel`, the connection its
/// Storage Server made for it, and run the server's tasks until it closes the connection.
///
/// `background` is the capability of the process's main thread: the Transfer Server launches no
/// online steps, so its threads' driver calls enter the gate at once ([`Admission::Immediate`]).
///
/// # Errors
///
/// Fails when the driver does not show a calibrated GPU or the server cannot be reached.
pub fn run(
    background: &Background,
    channel: service::Connection,
    options: &Options,
) -> Result<(), Error> {
    let calibration = Arc::new(options.calibration.clone());
    let uuids: Vec<[u8; 16]> = calibration.gpus.iter().map(|context| context.gpu).collect();
    let gpus = Gpus::of(&uuids)?;
    let reserved = reserved(&gpus, &calibration)?;

    let mut client = Client::on_connection(channel, Role::Transfer)?;
    let (wake_reader, wake_writer) = rustix::pipe::pipe_with(
        rustix::pipe::PipeFlags::CLOEXEC | rustix::pipe::PipeFlags::NONBLOCK,
    )
    .map_err(io::Error::from)?;
    let wake = Arc::new(wake_writer.try_clone()?);
    let (reservation_sender, reservations) = mpsc::channel();
    let fabric_cache = Arc::new(FabricCache::new());
    let release_fabric_cache = Arc::clone(&fabric_cache);
    let contexts = Arc::new(Contexts::with_release_hook(
        reserved,
        Reservations {
            sender: reservation_sender,
            wake: Arc::clone(&wake),
        },
        Some(Arc::new(move |device| {
            release_fabric_cache.evict_device(device);
        })),
    )?);
    let network = Arc::new(Network::with_fabric_cache(
        options.transports,
        options.node.clone(),
        options.peer_staging_bytes,
        options.reader,
        Arc::clone(&fabric_cache),
    ));
    let mut warmup_handles = Vec::new();
    // A server that serves other hosts starts its agent now, beside the first tasks, so the first
    // READ from or of this host does not wait for UCX to come up (several seconds) inside a
    // request's bounded wait. Otherwise the agent starts at the first task that needs it, and a
    // host without NIXL never starts one.
    if options.serves_peers {
        let starting = Arc::clone(&network);
        warmup_handles.push(
            std::thread::Builder::new()
                .name("nixl-agent".into())
                .spawn(move || {
                    if let Err(error) = starting.agent() {
                        tracing::warn!(%error, "the NIXL agent did not start");
                    }
                })?,
        );
    }
    // The Transfer Engine discovers the host's adapters and starts its handshake listener when
    // it starts: a server that serves other hosts' handoffs over it starts it now as well.
    if options.serves_peers && options.mooncake {
        let starting = Arc::clone(&network);
        warmup_handles.push(
            std::thread::Builder::new()
                .name("mooncake-engine".into())
                .spawn(move || {
                    if let Err(error) = starting.engine() {
                        tracing::warn!(%error, "the Transfer Engine did not start");
                    }
                })?,
        );
    }
    let (sender, finished) = mpsc::channel();
    let policy = Policy {
        chunk: options.chunk,
        progress: options.progress,
    };
    let devices = gpus.iter().map(|gpu| (gpu.device, gpu.uuid)).collect();
    let release_gate = Arc::new(ReleaseGate::default());
    let mut server = TransferServer {
        gpus,
        calibration: Arc::clone(&calibration),
        fabric_cache,
        staging_streams: Arc::new(staging::StagingStreams::default()),
        contexts: Arc::clone(&contexts),
        allocations: HashMap::new(),
        created: HashMap::new(),
        held: Held::new(Arc::clone(&wake)),
        releasing: Vec::new(),
        release_gate: Arc::clone(&release_gate),
        helpers: Helpers::new(sender.clone(), Arc::clone(&wake), warmup_handles),
        allocators: Allocators {
            sender,
            wake,
            stopping: Arc::new(AtomicBool::new(false)),
            release_gate,
            workers: HashMap::new(),
        },
        threads: CopyThreads::new(
            wake_writer,
            &policy,
            (Arc::clone(&calibration), devices),
            Arc::clone(&network),
            contexts,
        ),
        network,
        finished,
        reservations: Some(reservations),
        responses: HashMap::new(),
        staging_quotas: StagingQuotas::default(),
        exposing: HashMap::new(),
        exposures: HashMap::new(),
        stagings: HashMap::new(),
        sessions: HashMap::new(),
        leases: Leases::default(),
        replies: Vec::new(),
    };
    let mut granularities: Vec<([u8; 16], u64)> = Vec::new();
    for gpu in server.gpus.iter() {
        let gran =
            platform::PhysicalAllocation::granularity(background, gpu.device).map_err(|error| {
                io::Error::other(format!(
                    "querying CUDA VMM allocation granularity for {} ({}): {error}",
                    gpu.device,
                    platform::DeviceUuid(gpu.uuid)
                ))
            })?;
        if gran == 0 {
            return Err(io::Error::other(format!(
                "CUDA reported zero VMM allocation granularity for {} ({})",
                gpu.device,
                platform::DeviceUuid(gpu.uuid)
            ))
            .into());
        }
        granularities.push((gpu.uuid, gran as u64));
    }
    let measured = Request::Measured {
        bandwidths: ::storage::protocol::Bandwidths {
            links: calibration.bandwidths(),
            ends: calibration.ends.clone(),
            reads: calibration.reads(),
            pools: calibration.pools.clone(),
            rows: calibration.rows.clone(),
        },
        contexts: calibration.gpus.clone(),
        platform: calibration.platform.clone(),
        granularities,
    };
    server.send(&mut client, &measured)?;
    tracing::info!("the Transfer Server serves");

    loop {
        {
            let connection = client.as_fd();
            let mut fds = [
                PollFd::new(&connection, PollFlags::IN),
                PollFd::new(&wake_reader, PollFlags::IN),
            ];
            match poll(&mut fds, None) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(io::Error::from(error).into()),
            }
        }
        drain(&wake_reader);
        match client.pump() {
            Ok(()) => {}
            // The server closes the connection when it stops, which ends
            // the Transfer Server.
            Err(::storage::Error::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                tracing::info!("the storage server closed the connection");
                return Ok(());
            }
            Err(error) => return Err(error.into()),
        }
        while let Some((event, descriptors)) = client.next_event() {
            server.handle(event, descriptors);
        }
        while let Ok(done) = server.finished.try_recv() {
            if let Some((report, descriptors)) = server.finish(done) {
                server.send_with(&mut client, &report, &descriptors)?;
            }
        }
        while let Some(reservation) = server
            .reservations
            .as_ref()
            .and_then(|rx| rx.try_recv().ok())
        {
            server.reserve(&mut client, reservation)?;
        }
        // A copy thread reports a link from another host when it starts, before
        // any chunk of it completes, so the links taken after the reports include
        // every link a reported task copied over, and reach the server first: once
        // a task's submitter learns it ended, the listing has its links.
        let reports = server.threads.reports();
        let links = server.threads.remote_links();
        if !links.is_empty() {
            let measured = Request::Measured {
                bandwidths: ::storage::protocol::Bandwidths {
                    links,
                    ..::storage::protocol::Bandwidths::default()
                },
                contexts: Vec::new(),
                platform: None,
                granularities: Vec::new(),
            };
            server.send(&mut client, &measured)?;
        }
        for (task, bytes, status) in reports {
            if let Some(status) = status.as_ref() {
                server.ended(task, status);
            }
            let copied = Request::Copied {
                task,
                bytes,
                status,
            };
            server.send(&mut client, &copied)?;
        }
        server.collect(&mut client)?;
        server.settle_releases();
        server.helpers.reap_finished();
    }
}

/// Re-exported NVML GPU recovery action and host device inventory types for the daemon's
/// hardware-health and placement queries.
pub use platform::{GpuRecoveryAction, HostDevice};

/// Returns whether the process environment explicitly hides all CUDA devices (for example in
/// CPU-only test runs with `CUDA_VISIBLE_DEVICES=`), so NVML must not be opened.
fn gpus_disabled_by_env() -> bool {
    std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .is_some_and(|value| matches!(value.trim(), "" | "NoDevFiles"))
}

/// Physical NVIDIA GPUs listed by `/proc/driver/nvidia/gpus`, sorted by device minor ordinal.
///
/// Opens no `/dev/nvidia*` device file. Returns an empty vector when `CUDA_VISIBLE_DEVICES`
/// disables all devices or the host has no NVIDIA procfs directory.
pub fn host_gpus() -> Vec<HostDevice> {
    if gpus_disabled_by_env() {
        return Vec::new();
    }
    match platform::host_devices() {
        Ok(devices) => devices,
        Err(error) => {
            tracing::warn!(%error, "could not read NVIDIA procfs GPU inventory");
            Vec::new()
        }
    }
}

/// Live NVML recovery action for one physical GPU ordinal (`Device Minor`).
///
/// Returns [`GpuRecoveryAction::None`] when GPUs are disabled by `CUDA_VISIBLE_DEVICES`, when the
/// host has no NVIDIA driver/NVML library, or when the device is not listed in procfs.
pub fn gpu_recovery_action(ordinal: u32) -> Result<GpuRecoveryAction, String> {
    if gpus_disabled_by_env() {
        return Ok(GpuRecoveryAction::None);
    }
    let devices = host_gpus();
    let Some(device) = devices.into_iter().find(|device| device.ordinal == ordinal) else {
        return Ok(GpuRecoveryAction::None);
    };
    let nvml = match platform::Nvml::init() {
        Ok(nvml) => nvml,
        Err(platform::Error::Load { .. }) => return Ok(GpuRecoveryAction::None),
        Err(error) => {
            return Err(format!(
                "NVML could not initialize while checking GPU {ordinal}: {error}"
            ));
        }
    };
    nvml.recovery_action_by_pci(&device.pci_bus_id)
        .map_err(|error| format!("NVML could not read recovery action for GPU {ordinal}: {error}"))
}

/// Live NVML recovery actions for a batch of physical GPU ordinals using a single NVML session.
///
/// Each entry returns `(physical_ordinal, uuid_if_known, recovery_action_result)` in the same
/// order as `ordinals`, attaching only the requested physical GPUs directly by PCI bus ID so a
/// fallen GPU whose procfs UUID became `GPU-????????-...` still resolves through NVML.
pub fn host_gpu_recovery_actions(
    ordinals: &[u32],
) -> Vec<(u32, Option<String>, Result<GpuRecoveryAction, String>)> {
    if ordinals.is_empty() {
        return Vec::new();
    }
    if gpus_disabled_by_env() {
        return ordinals
            .iter()
            .map(|&ordinal| (ordinal, None, Ok(GpuRecoveryAction::None)))
            .collect();
    }
    let devices: std::collections::BTreeMap<u32, HostDevice> = host_gpus()
        .into_iter()
        .map(|device| (device.ordinal, device))
        .collect();
    let nvml = match platform::Nvml::init() {
        Ok(nvml) => Some(nvml),
        Err(platform::Error::Load { .. }) => None,
        Err(error) => {
            let reason = format!("NVML could not initialize: {error}");
            return ordinals
                .iter()
                .map(|&ordinal| {
                    let uuid = devices
                        .get(&ordinal)
                        .and_then(|device| device.uuid.map(|u| u.to_string()));
                    (ordinal, uuid, Err(reason.clone()))
                })
                .collect();
        }
    };
    ordinals
        .iter()
        .map(|&ordinal| {
            let Some(device) = devices.get(&ordinal) else {
                return (ordinal, None, Ok(GpuRecoveryAction::None));
            };
            let action = match &nvml {
                Some(nvml) => nvml
                    .recovery_action_by_pci(&device.pci_bus_id)
                    .map_err(|error| {
                        format!("NVML could not read recovery action for GPU {ordinal}: {error}")
                    }),
                None => Ok(GpuRecoveryAction::None),
            };
            (ordinal, device.uuid.map(|u| u.to_string()), action)
        })
        .collect()
}

/// Total and free physical device memory reported by NVML for each requested GPU UUID.
///
/// GPUs NVML cannot query are omitted; returns an empty vector when NVML is unavailable
/// (for example on a host without a GPU driver).
pub fn gpu_memory(gpus: &[[u8; 16]]) -> Vec<([u8; 16], u64, u64)> {
    let nvml = match platform::Nvml::init() {
        Ok(nvml) => nvml,
        Err(error) => {
            tracing::warn!(%error, "NVML cannot read the GPUs' memory: no memory is stated");
            return Vec::new();
        }
    };
    gpus.iter()
        .copied()
        .filter_map(|gpu| match nvml.storage_of(platform::DeviceUuid(gpu)) {
            Ok(memory) => Some((gpu, memory.total, memory.free)),
            Err(error) => {
                tracing::warn!(
                    gpu = %platform::DeviceUuid(gpu),
                    %error,
                    "NVML cannot read the GPU's memory"
                );
                None
            }
        })
        .collect()
}

/// Each GPU as its context is reserved: the context's bytes as `calibration`
/// states them, and the GPU's total storage as NVML reports it.
fn reserved(gpus: &Gpus, calibration: &Calibration) -> Result<Vec<GpuContext>, Error> {
    if gpus.is_empty() {
        return Ok(Vec::new());
    }
    let nvml = platform::Nvml::init()?;
    calibration
        .gpus
        .iter()
        .map(|context| {
            let gpu = gpus.by_uuid(context.gpu).ok_or_else(|| {
                Error::Calibration(format!(
                    "names GPU {}, which the Transfer Server does not copy on",
                    platform::DeviceUuid(context.gpu)
                ))
            })?;
            Ok(GpuContext {
                device: gpu.device,
                uuid: gpu.uuid,
                total: nvml.memory_info(gpu.device)?.total,
                context_bytes: context.bytes,
                read_only_registration: gpu.read_only_registration,
            })
        })
        .collect()
}

/// One allocated storage entry in an atomic batch: `(storage, descriptor, observed_bytes, creating_handle)`.
type BatchStorage = (u64, OwnedFd, u64, Option<PhysicalAllocation>);

/// What a helper thread finished, for the main thread.
enum Done {
    /// The pieces of task `task`, its moves from other hosts among them
    /// once those hosts exposed their sources, with the exposures it ends
    /// when it ends; or why it cannot run.
    Sources {
        task: u64,
        priority: Priority,
        pre_copy: Vec<LinkShare>,
        pieces: Result<Sources, (TaskFailure, String)>,
    },
    /// The registrations of the server's exposure `request`: the agent's metadata, each range's
    /// registration and what holds them until the server ends the exposure; or why they failed,
    /// nothing of them registered any more.
    Registered {
        request: u64,
        registered: Result<(Vec<u8>, Vec<Registration>, Exposure), String>,
    },
    /// The places of the server's exposure `request` are let go, and what it held let go.
    Deregistered {
        request: u64,
        failure: Option<String>,
    },
    /// The device storage of the server's allocation `request`: its POSIX
    /// descriptor, its size, rounded up to the GPU's granularity, and its
    /// creating handle when it exported a fabric handle; or why it could not
    /// be created.
    Allocated {
        request: u64,
        allocated: Result<(OwnedFd, u64, Option<PhysicalAllocation>), String>,
    },
    /// The device storages of the server's atomic batch allocation `request`: each entry is
    /// `(storage, descriptor, observed_bytes, creating_handle)`, or why the batch could not be
    /// created (with every earlier entry rolled back).
    AllocatedBatch {
        request: u64,
        allocated: Result<Vec<BatchStorage>, String>,
    },
    /// Nothing of the storages the server freed is held by this process any more: no task holds
    /// their allocations, their mappings are torn down and their creating handles released
    /// ([`TransferServer::release`]).
    Released { storages: Vec<u64> },
}

/// A release of storages the server freed, waiting for the tasks that still copy them
/// ([`TransferServer::release`]).
struct Releasing {
    /// The freed storages, by the ledger's storage number.
    storages: Vec<u64>,
    /// The creating handles of those this process created with a fabric handle.
    created: Vec<(u64, PhysicalAllocation)>,
    /// Devices whose mapped allocations were dropped by this release and therefore await
    /// [`platform::reclaim::flush`] before subsequent `cuMemCreate` on those devices.
    mapped_devices: BTreeSet<DeviceId>,
    /// Whether any storage in this release was mapped in `self.allocations` and therefore queued
    /// teardown work on [`platform::reclaim`].
    had_mapped: bool,
}

/// Per-device barrier ensuring in-flight [`Event::StoragesReleased`] physical releases
/// (`cuMemRelease` and `platform::reclaim::flush`) complete on a GPU before any subsequent
/// [`AllocJob`] (`cuMemCreate`) runs on that same GPU.
#[derive(Default)]
struct ReleaseGate {
    state: Mutex<ReleaseGateState>,
    clear: Condvar,
}

#[derive(Default)]
struct ReleaseGateState {
    pending: HashMap<DeviceId, usize>,
    cancelled: bool,
}

/// RAII token holding one in-flight release slot on `device` inside [`ReleaseGate`].
struct ReleaseGateGuard {
    gate: Arc<ReleaseGate>,
    device: DeviceId,
}

impl Drop for ReleaseGateGuard {
    fn drop(&mut self) {
        let mut state = ::service::lock(&self.gate.state);
        if let Some(count) = state.pending.get_mut(&self.device) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.pending.remove(&self.device);
                self.gate.clear.notify_all();
            }
        }
    }
}

impl ReleaseGate {
    fn enter(self: &Arc<Self>, device: DeviceId) -> ReleaseGateGuard {
        let mut state = ::service::lock(&self.state);
        *state.pending.entry(device).or_insert(0) += 1;
        ReleaseGateGuard {
            gate: Arc::clone(self),
            device,
        }
    }

    fn wait_clear(&self, device: DeviceId) {
        let mut state = ::service::lock(&self.state);
        while !state.cancelled && state.pending.get(&device).copied().unwrap_or(0) > 0 {
            state = match self.clear.wait(state) {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
    }

    fn cancel_all(&self) {
        let mut state = ::service::lock(&self.state);
        state.cancelled = true;
        self.clear.notify_all();
    }
}

type HelperJob = Box<dyn FnOnce(&Background) -> Option<Done> + Send + 'static>;

/// Worker pool size per helper lane derived from host CPU parallelism (`sqrt(cpus)`), keeping
/// persistent background threads proportional to the machine without magic constants.
fn helper_lane_capacity() -> usize {
    std::thread::available_parallelism().map_or(1, |cpus| cpus.get().isqrt().max(1))
}

#[derive(Default)]
struct HelperLaneQueue {
    jobs: VecDeque<HelperJob>,
    idle_workers: usize,
    spawned_workers: usize,
    stopping: bool,
}

/// One persistent bounded worker lane backed by `platform::background::spawn` threads.
/// Workers are created lazily on demand up to `max_workers` and parked on `available` across idle
/// gaps so hot-path handoff tasks never pay per-task OS thread creation overhead.
struct HelperLane {
    name: &'static str,
    max_workers: usize,
    state: Arc<(Mutex<HelperLaneQueue>, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl HelperLane {
    fn new(name: &'static str, max_workers: usize) -> Self {
        Self {
            name,
            max_workers: max_workers.max(1),
            state: Arc::new((Mutex::new(HelperLaneQueue::default()), Condvar::new())),
            handles: Vec::new(),
        }
    }

    fn submit(
        &mut self,
        work: impl FnOnce(&Background) -> Option<Done> + Send + 'static,
        sender: &mpsc::Sender<Done>,
        wake: &Arc<OwnedFd>,
    ) {
        let need_spawn = {
            let (lock, available) = &*self.state;
            let mut queue = ::service::lock(lock);
            queue.jobs.push_back(Box::new(work));
            let spawn = queue.idle_workers == 0 && queue.spawned_workers < self.max_workers;
            if spawn {
                queue.spawned_workers += 1;
            }
            available.notify_one();
            spawn
        };
        if !need_spawn {
            return;
        }
        let state = Arc::clone(&self.state);
        let sender = sender.clone();
        let wake = Arc::clone(wake);
        let spawned = platform::background::spawn(
            std::thread::Builder::new().name(self.name.into()),
            Admission::Immediate,
            move |background| {
                let (lock, available) = &*state;
                loop {
                    let job = {
                        let mut queue = ::service::lock(lock);
                        loop {
                            if let Some(job) = queue.jobs.pop_front() {
                                break Some(job);
                            }
                            if queue.stopping {
                                break None;
                            }
                            queue.idle_workers += 1;
                            queue = ::service::wait(available, queue);
                            queue.idle_workers = queue.idle_workers.saturating_sub(1);
                        }
                    };
                    let Some(job) = job else {
                        return;
                    };
                    if let Some(done) = job(background) {
                        // The main thread ends only with the process, so its receiver outlives
                        // every helper.
                        let _ = sender.send(done);
                        let _ = rustix::io::write(&*wake, b"x");
                    }
                }
            },
        );
        match spawned {
            Ok(handle) => self.handles.push(handle),
            Err(error) => {
                let (lock, _) = &*self.state;
                let mut queue = ::service::lock(lock);
                queue.spawned_workers = queue.spawned_workers.saturating_sub(1);
                drop(queue);
                threads::fatal("starting a helper thread", &error);
            }
        }
    }

    fn signal_stop(&self) {
        let (lock, available) = &*self.state;
        ::service::lock(lock).stopping = true;
        available.notify_all();
    }

    fn join_all(&mut self) {
        self.signal_stop();
        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current && handle.join().is_err() {
                tracing::warn!("a Transfer Server helper thread panicked");
            }
        }
    }
}

/// Runs work that waits on another host, on a GPU's context or on
/// registering storage, off the main thread, and wakes the main thread with
/// its result. Uses two independent persistent worker lanes (`work_pool` for
/// `transfer`/`register` and `teardown_pool` for `ended`/`deregister`/`settle_releases`)
/// so teardown work freeing peer staging and GPU memory can never deadlock behind
/// incoming expose/register tasks waiting for staging capacity.
struct Helpers {
    sender: mpsc::Sender<Done>,
    /// The write end of the main thread's wake pipe.
    wake: Arc<OwnedFd>,
    /// Persistent workers for incoming cross-host exposure and staging registration.
    work_pool: HelperLane,
    /// Dedicated persistent workers for unexpose, deregister, and storage release settlement.
    teardown_pool: HelperLane,
    /// Managed handles of one-shot startup warmup threads.
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Helpers {
    fn new(
        sender: mpsc::Sender<Done>,
        wake: Arc<OwnedFd>,
        warmup_handles: Vec<std::thread::JoinHandle<()>>,
    ) -> Self {
        let capacity = helper_lane_capacity();
        Self::with_capacity(sender, wake, warmup_handles, capacity)
    }

    fn with_capacity(
        sender: mpsc::Sender<Done>,
        wake: Arc<OwnedFd>,
        warmup_handles: Vec<std::thread::JoinHandle<()>>,
        capacity: usize,
    ) -> Self {
        Self {
            sender,
            wake,
            work_pool: HelperLane::new("hlse-transfer-work", capacity),
            teardown_pool: HelperLane::new("hlse-transfer-teardown", capacity),
            handles: warmup_handles,
        }
    }

    /// Runs incoming cross-host work (`transfer` expose/pieces or `register` staging copy) on the
    /// persistent work helper lane.
    fn spawn_work(&mut self, work: impl FnOnce(&Background) -> Option<Done> + Send + 'static) {
        self.reap_finished();
        self.work_pool.submit(work, &self.sender, &self.wake);
    }

    /// Runs teardown work (`ended` unexpose, `deregister` exposure drop, or `settle_releases`) on
    /// the dedicated persistent teardown lane so freeing remote staging and GPU memory can never
    /// queue behind blocked incoming work.
    fn spawn_teardown(&mut self, work: impl FnOnce(&Background) -> Option<Done> + Send + 'static) {
        self.reap_finished();
        self.teardown_pool.submit(work, &self.sender, &self.wake);
    }

    fn reap_finished(&mut self) {
        let mut index = 0;
        while index < self.handles.len() {
            if self.handles[index].is_finished() {
                let handle = self.handles.swap_remove(index);
                if handle.join().is_err() {
                    tracing::warn!("a Transfer Server helper thread panicked");
                }
            } else {
                index += 1;
            }
        }
    }

    fn join_all(&mut self) {
        // Signal both lanes before joining so parked workers wake and drain in parallel.
        self.work_pool.signal_stop();
        self.teardown_pool.signal_stop();
        self.work_pool.join_all();
        self.teardown_pool.join_all();
        let current = std::thread::current().id();
        for handle in self.handles.drain(..) {
            if handle.thread().id() != current && handle.join().is_err() {
                tracing::warn!("a Transfer Server helper thread panicked");
            }
        }
    }
}

impl Drop for Helpers {
    fn drop(&mut self) {
        self.join_all();
    }
}

/// One device allocation job queued onto a GPU's persistent allocator worker.
enum AllocJob {
    Single {
        request: u64,
        gpu: [u8; 16],
        bytes: u64,
        hold: Hold,
    },
    Batch {
        request: u64,
        gpu: [u8; 16],
        storages: Vec<(u64, u64)>,
        hold: Hold,
    },
}

/// One persistent allocator thread per GPU: avoids spawning hundreds or thousands of OS threads
/// (and contending on the same GPU's CUDA driver lock) during bulk weight derivations while still
/// allocating across distinct GPUs concurrently.
struct Allocators {
    sender: mpsc::Sender<Done>,
    wake: Arc<OwnedFd>,
    stopping: Arc<AtomicBool>,
    release_gate: Arc<ReleaseGate>,
    workers: HashMap<DeviceId, (mpsc::Sender<AllocJob>, std::thread::JoinHandle<()>)>,
}

impl Allocators {
    fn submit(&mut self, device: DeviceId, job: AllocJob) {
        let worker = self.workers.entry(device).or_insert_with(|| {
            let (tx, rx) = mpsc::channel::<AllocJob>();
            let done_tx = self.sender.clone();
            let wake = Arc::clone(&self.wake);
            let stopping = Arc::clone(&self.stopping);
            let release_gate = Arc::clone(&self.release_gate);
            let handle = platform::background::spawn(
                std::thread::Builder::new().name(format!("hlse-alloc-{}", device.0)),
                Admission::Immediate,
                move |background| {
                    while let Ok(job) = rx.recv() {
                        if stopping.load(Ordering::Acquire) {
                            break;
                        }
                        // Wait for any in-flight `Event::StoragesReleased` on this GPU to finish
                        // `cuMemRelease` / `platform::reclaim::flush` before invoking `cuMemCreate`.
                        release_gate.wait_clear(device);
                        if stopping.load(Ordering::Acquire) {
                            break;
                        }
                        // Each allocation runs in the GPU's session; once retained, the session
                        // stays resident across subsequent Fabric and non-Fabric allocations until
                        // the Storage Server requests release (`Event::Reclaim`) or shutdown.
                        let done = match job {
                            AllocJob::Single {
                                request,
                                gpu,
                                bytes,
                                hold,
                            } => {
                                let allocated = hold
                                    .session(background)
                                    .and_then(|_session| device_storage(background, device, bytes))
                                    .map_err(|error| {
                                        format!("on GPU {}: {error}", platform::DeviceUuid(gpu))
                                    });
                                Done::Allocated { request, allocated }
                            }
                            AllocJob::Batch {
                                request,
                                gpu,
                                storages,
                                hold,
                            } => {
                                let allocated = hold
                                    .session(background)
                                    .and_then(|_session| {
                                        let mut out = Vec::with_capacity(storages.len());
                                        for (storage, bytes) in storages {
                                            match device_storage(background, device, bytes) {
                                                Ok((fd, size, created)) => {
                                                    out.push((storage, fd, size, created));
                                                }
                                                Err(err) => {
                                                    for (_, _, _, created) in out {
                                                        if let Some(alloc) = created {
                                                            let _ = alloc.release(background);
                                                        }
                                                    }
                                                    return Err(err);
                                                }
                                            }
                                        }
                                        Ok(out)
                                    })
                                    .map_err(|error| {
                                        format!("on GPU {}: {error}", platform::DeviceUuid(gpu))
                                    });
                                Done::AllocatedBatch { request, allocated }
                            }
                        };
                        let _ = done_tx.send(done);
                        let _ = rustix::io::write(&*wake, b"x");
                    }
                },
            )
            .unwrap_or_else(|error| threads::fatal("starting a GPU allocator thread", &error));
            (tx, handle)
        });
        if worker.0.send(job).is_err() {
            threads::fatal("submitting to a GPU allocator thread", &"worker exited");
        }
    }

    fn shutdown(&mut self) {
        self.stopping.store(true, Ordering::Release);
        self.release_gate.cancel_all();
        let mut handles = Vec::with_capacity(self.workers.len());
        // Drop every channel sender first so all GPU allocator threads wake and exit concurrently.
        for (_, (tx, handle)) in self.workers.drain() {
            drop(tx);
            handles.push(handle);
        }
        let current = std::thread::current().id();
        for handle in handles {
            if handle.thread().id() != current && handle.join().is_err() {
                tracing::warn!("a Transfer Server allocator thread panicked");
            }
        }
    }
}

impl Drop for Allocators {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The holds one task takes, one per GPU, which its pieces share.
type TaskHolds = HashMap<DeviceId, Hold>;

/// Reply channel paired with an in-flight Storage Server reservation or reclaim RPC.
enum ResponseSink {
    Unit(mpsc::SyncSender<Result<(), String>>),
    Freed(mpsc::SyncSender<Result<u64, String>>),
    /// Tracked `Request::Quota(StorageTag::Staging)` owned by [`StagingQuotas`].
    StagingReserve,
}

/// Pending `StorageTag::Staging` reservation queued behind an active raise on the same GPU.
struct PendingStagingReserve {
    total: u64,
    bytes: u64,
    response: mpsc::SyncSender<Result<(), String>>,
}

/// Active `Request::Quota(StorageTag::Staging)` raise in flight for one GPU.
struct InFlightStagingReserve {
    request_id: u64,
    total: u64,
    /// Additional staging bytes requested by the waiting helper.
    bytes: u64,
    /// Exact `committed` total at the instant this RPC was submitted.
    committed_at_send: u64,
    /// Absolute `StorageTag::Staging` byte level submitted in this RPC
    /// (`committed_at_send + bytes`).
    submitted_total: u64,
    response: mpsc::SyncSender<Result<(), String>>,
}

#[derive(Default)]
struct GpuStagingQuota {
    /// Exact sum of all live `StagingReservation`s on this GPU.
    committed: u64,
    /// Most recent total GPU capacity reported for `Request::Quota`.
    gpu_total: u64,
    /// Single in-flight `Request::Quota(Staging)` raise on this GPU.
    in_flight: Option<InFlightStagingReserve>,
    /// Additional helper `ReserveStaging` requests waiting FIFO behind `in_flight`.
    queued: VecDeque<PendingStagingReserve>,
}

/// Main-thread-only state machine tracking `StorageTag::Staging` reservations per GPU.
///
/// Owning staging accounting exclusively on the Transfer Server's main thread eliminates the
/// cross-thread lock between helper `Hold::reserve_staging` RPCs and `StagingReservation::drop`:
/// - Helper threads send `ReserveStaging` / fire-and-forget `ReleaseStaging` without any lock;
/// - At most one raising `Request::Quota(Staging)` RPC is in flight per GPU at a time;
/// - Releases arriving while a raise is in flight decrement `committed` immediately and reconcile
///   strictly downward when the in-flight RPC settles (retrying on refusal with the reduced
///   target), preserving exact ledger parity without ever racing an out-of-order lowering against
///   an already-granted raise.
#[derive(Default)]
struct StagingQuotas {
    gpus: HashMap<[u8; 16], GpuStagingQuota>,
    in_flight_by_req: HashMap<u64, [u8; 16]>,
}

impl StagingQuotas {
    fn reserve<E>(
        &mut self,
        gpu: [u8; 16],
        total: u64,
        bytes: u64,
        response: mpsc::SyncSender<Result<(), String>>,
        submit: &mut impl FnMut([u8; 16], u64, u64, bool) -> Result<u64, E>,
    ) -> Result<(), E> {
        let entry = self.gpus.entry(gpu).or_default();
        if total > 0 {
            entry.gpu_total = total;
        }
        if entry.in_flight.is_some() {
            entry.queued.push_back(PendingStagingReserve {
                total,
                bytes,
                response,
            });
            return Ok(());
        }
        let target_total = entry.gpu_total.max(total);
        let target = entry.committed.saturating_add(bytes);
        let request_id = submit(gpu, target_total, target, true)?;
        entry.in_flight = Some(InFlightStagingReserve {
            request_id,
            total: target_total,
            bytes,
            committed_at_send: entry.committed,
            submitted_total: target,
            response,
        });
        self.in_flight_by_req.insert(request_id, gpu);
        Ok(())
    }

    fn release<E>(
        &mut self,
        gpu: [u8; 16],
        total: u64,
        bytes: u64,
        submit: &mut impl FnMut([u8; 16], u64, u64, bool) -> Result<u64, E>,
    ) -> Result<(), E> {
        let entry = self.gpus.entry(gpu).or_default();
        if total > 0 {
            entry.gpu_total = total;
        }
        debug_assert!(
            entry.committed >= bytes,
            "staging release ({bytes}) exceeded committed bytes ({})",
            entry.committed
        );
        entry.committed = entry.committed.saturating_sub(bytes);
        if entry.in_flight.is_none() {
            let target_total = entry.gpu_total.max(total);
            let _ = submit(gpu, target_total, entry.committed, false)?;
        }
        Ok(())
    }

    fn on_reply<E>(
        &mut self,
        request_id: u64,
        result: Result<(), String>,
        submit: &mut impl FnMut([u8; 16], u64, u64, bool) -> Result<u64, E>,
    ) -> Result<(), E> {
        let Some(gpu) = self.in_flight_by_req.remove(&request_id) else {
            return Ok(());
        };
        let Some(entry) = self.gpus.get_mut(&gpu) else {
            return Ok(());
        };
        let Some(active) = entry.in_flight.take() else {
            return Ok(());
        };
        debug_assert_eq!(active.request_id, request_id);
        let target_total = entry.gpu_total.max(active.total);
        match result {
            Ok(()) => {
                // Storage Server now holds `active.submitted_total`; commit `active.bytes` and
                // reconcile strictly downward if any release landed while `active` was in flight.
                entry.committed = entry.committed.saturating_add(active.bytes);
                if entry.committed < active.submitted_total {
                    let _ = submit(gpu, target_total, entry.committed, false)?;
                }
                let _ = active.response.send(Ok(()));
            }
            Err(message) => {
                // Storage Server still holds `active.committed_at_send`. If a peer released staging
                // bytes while this raise was in flight, lower the server ledger immediately and
                // retry once per strictly smaller target before refusing the caller.
                if entry.committed < active.committed_at_send {
                    let _ = submit(gpu, target_total, entry.committed, false)?;
                    let retry_target = entry.committed.saturating_add(active.bytes);
                    let retry_req = submit(gpu, target_total, retry_target, true)?;
                    entry.in_flight = Some(InFlightStagingReserve {
                        request_id: retry_req,
                        total: target_total,
                        bytes: active.bytes,
                        committed_at_send: entry.committed,
                        submitted_total: retry_target,
                        response: active.response,
                    });
                    self.in_flight_by_req.insert(retry_req, gpu);
                    return Ok(());
                }
                let _ = active.response.send(Err(message));
            }
        }
        if let Some(next) = entry.queued.pop_front() {
            let next_total = entry.gpu_total.max(next.total);
            let target = entry.committed.saturating_add(next.bytes);
            let next_req = submit(gpu, next_total, target, true)?;
            entry.in_flight = Some(InFlightStagingReserve {
                request_id: next_req,
                total: next_total,
                bytes: next.bytes,
                committed_at_send: entry.committed,
                submitted_total: target,
                response: next.response,
            });
            self.in_flight_by_req.insert(next_req, gpu);
        }
        Ok(())
    }

    /// Drops all pending and queued response senders so helpers unblock immediately on shutdown.
    fn clear(&mut self) {
        self.gpus.clear();
        self.in_flight_by_req.clear();
    }
}

/// Submits one `Request::Quota(StorageTag::Staging)` update on behalf of [`StagingQuotas`].
fn submit_staging_quota(
    client: &mut Client,
    responses: &mut HashMap<u64, ResponseSink>,
    replies: &mut Vec<u64>,
    gpu: [u8; 16],
    total: u64,
    bytes: u64,
    expect_reply: bool,
) -> Result<u64, Error> {
    let request = Request::Quota {
        gpu,
        total,
        limit: None,
        outside_limit: None,
        reservations: vec![(StorageTag::Staging, bytes)],
    };
    let id = client.submit(&request, &[])?;
    if expect_reply {
        responses.insert(id, ResponseSink::StagingReserve);
    } else {
        replies.push(id);
    }
    Ok(id)
}

/// The Transfer Server's state on its main thread.
struct TransferServer {
    /// Dropped first (and explicitly closed at the start of `TransferServer::drop`) so any
    /// background thread waiting on a reservation or measurement window RPC unblocks immediately
    /// with `SendError`/`RecvError` before `threads`, `helpers`, and `contexts` join.
    reservations: Option<mpsc::Receiver<Reservation>>,
    /// Reservations placed whose respond to a thread waits for, by request.
    responses: HashMap<u64, ResponseSink>,
    /// Authoritative per-GPU `StorageTag::Staging` accounting owned exclusively on the main
    /// thread.
    staging_quotas: StagingQuotas,
    gpus: Gpus,
    /// The host's calibration, which ranks the GPUs that may run a copy.
    calibration: Arc<Calibration>,
    /// The allocations the server gave, until it takes them back.
    allocations: HashMap<Allocation, Arc<Mapping>>,
    /// The creating handles of the device storage this process created with
    /// a fabric handle, by the ledger's storage number, until the server
    /// frees the storage: each keeps its fabric handle importable.
    created: HashMap<u64, PhysicalAllocation>,
    /// The storages this process holds an allocation of, whether the server still gives it or
    /// a task that copies it holds it after the server took it back.
    held: Arc<Held>,
    /// The releases of freed storages waiting for a task to let their allocations go
    /// ([`Self::release`]).
    releasing: Vec<Releasing>,
    /// Per-device release barrier shared with [`Self::allocators`].
    release_gate: Arc<ReleaseGate>,
    threads: CopyThreads,
    /// The NIXL agent of the path between hosts, which the copy threads and the
    /// helpers share.
    network: Arc<Network>,
    /// Lifecycle-bound NVLink fabric import cache shared with `network` and GPU context release.
    fabric_cache: Arc<FabricCache>,
    /// Reusable per-GPU transient stream pool for staging copies, cleared on `Event::Reclaim` and
    /// shutdown so `PrimaryContext` still returns to 0 MiB.
    staging_streams: Arc<staging::StagingStreams>,
    helpers: Helpers,
    allocators: Allocators,
    /// What the helpers finished.
    finished: mpsc::Receiver<Done>,
    /// The tasks whose sources other hosts are exposing, with an atomic flag flipped on
    /// cancellation so helpers queued behind `Host` bail immediately without issuing remote RPCs.
    exposing: HashMap<u64, Arc<AtomicBool>>,
    /// Exposures to other hosts, by the server's register request: each one's places, the
    /// allocations its ranges lie in and the holds on the GPUs of the device ones.
    exposures: HashMap<u64, Exposure>,
    /// Weak handles to live peer stagings by `(peer, end, transport)` so concurrent exposures from
    /// the same peer share a staging while active without retaining idle chunks or GPU holds once
    /// the last exposure ends.
    stagings: HashMap<(u64, LinkEnd, hlse::kv::Transport), Weak<Staging>>,
    /// Explicit operation scopes keep contexts between successive tasks.
    sessions: HashMap<u64, Vec<Hold>>,
    /// The exposures of other hosts each running task READs from and WRITEs into, which end
    /// with it, and those of tasks that ended lost, which stay.
    leases: Leases,
    /// Requests sent and not responded yet.
    replies: Vec<u64>,
    /// The GPUs' contexts, held while work needs them; dropped last after every `Hold` and copy
    /// thread has exited and `reservations`/`responses` have closed.
    contexts: Arc<Contexts>,
}

impl Drop for TransferServer {
    fn drop(&mut self) {
        // Mark contexts stopping FIRST so the idle reaper and any `Hold` dropped during teardown
        // skip `WindowBegin`/`WindowEnd` RPCs immediately.
        self.contexts.begin_shutdown();
        // Close the reservation receiver and pending response senders BEFORE joining threads so
        // any copy, helper, or context-starter thread blocked in `Slot::retain` / `Slot::release`
        // / `Hold::reserve_staging` unblocks immediately instead of deadlocking.
        self.reservations.take();
        self.responses.clear();
        self.staging_quotas.clear();
        // Cancel any in-progress remote exposures and wake waiting helpers immediately.
        for cancelled in self.exposing.values() {
            cancelled.store(true, Ordering::Release);
        }
        self.network.notify_cancel();
        self.threads.shutdown();
        self.allocators.shutdown();
        self.helpers.join_all();
        // Drop cached fabric imports and release GPU holds before `self.contexts` drops.
        self.fabric_cache.clear_all();
        self.staging_streams.clear();
        self.exposures.clear();
        self.stagings.clear();
        self.sessions.clear();
        self.allocations.clear();
        self.created.clear();
        self.releasing.clear();
    }
}

impl TransferServer {
    fn send(&mut self, client: &mut Client, request: &Request) -> Result<(), Error> {
        self.send_with(client, request, &[])
    }

    /// Send `request` with `descriptors` travelling beside it.
    fn send_with(
        &mut self,
        client: &mut Client,
        request: &Request,
        descriptors: &[OwnedFd],
    ) -> Result<(), Error> {
        let descriptors: Vec<_> = descriptors.iter().map(AsFd::as_fd).collect();
        self.replies.push(client.submit(request, &descriptors)?);
        Ok(())
    }

    /// Submits a quota, device-window, or OOM-reclaim request to the Storage Server.
    fn reserve(&mut self, client: &mut Client, reservation: Reservation) -> Result<(), Error> {
        let mut submit_staging = |gpu: [u8; 16], total: u64, bytes: u64, expect_reply: bool| {
            submit_staging_quota(
                client,
                &mut self.responses,
                &mut self.replies,
                gpu,
                total,
                bytes,
                expect_reply,
            )
        };
        let (request, response) = match reservation {
            Reservation::ReserveStaging {
                gpu,
                total,
                bytes,
                response,
            } => {
                return self.staging_quotas.reserve(
                    gpu,
                    total,
                    bytes,
                    response,
                    &mut submit_staging,
                );
            }
            Reservation::ReleaseStaging { gpu, total, bytes } => {
                return self
                    .staging_quotas
                    .release(gpu, total, bytes, &mut submit_staging);
            }
            Reservation::Quota {
                gpu,
                total,
                item,
                bytes,
                response,
            } => (
                Request::Quota {
                    gpu,
                    total,
                    limit: None,
                    outside_limit: None,
                    reservations: vec![(item, bytes)],
                },
                response.map(ResponseSink::Unit),
            ),
            Reservation::WindowBegin { gpu, response } => (
                Request::WindowBegin { gpu },
                Some(ResponseSink::Unit(response)),
            ),
            Reservation::WindowEnd {
                gpu,
                total,
                tag,
                bytes,
                response,
            } => (
                Request::WindowEnd {
                    gpu,
                    total,
                    tag,
                    bytes,
                },
                response.map(ResponseSink::Unit),
            ),
            Reservation::RequestReclaim {
                gpu,
                bytes,
                response,
            } => (
                Request::RequestReclaim { gpu, bytes },
                Some(ResponseSink::Freed(response)),
            ),
        };
        let id = client.submit(&request, &[])?;
        match response {
            Some(sender) => {
                self.responses.insert(id, sender);
            }
            None => self.replies.push(id),
        }
        Ok(())
    }

    /// Take the server's responses: a reservation's response goes to the thread that
    /// waits for it; an error to a report names a task the server no longer
    /// holds, which changes nothing here.
    fn collect(&mut self, client: &mut Client) -> Result<(), Error> {
        let mut staging_replies: Vec<(u64, Result<(), String>)> = Vec::new();
        self.responses.retain(|id, sink| match client.take(*id) {
            Some((response, _)) => {
                match sink {
                    ResponseSink::Unit(sender) => {
                        let result = match response {
                            Response::Error { message, .. } => Err(message),
                            _ => Ok(()),
                        };
                        let _ = sender.send(result);
                    }
                    ResponseSink::Freed(sender) => {
                        let result = match response {
                            Response::ReclaimSettled { freed } => Ok(freed),
                            Response::Error { message, .. } => Err(message),
                            _ => Ok(0),
                        };
                        let _ = sender.send(result);
                    }
                    ResponseSink::StagingReserve => {
                        let result = match response {
                            Response::Error { message, .. } => Err(message),
                            _ => Ok(()),
                        };
                        staging_replies.push((*id, result));
                    }
                }
                false
            }
            None => true,
        });
        for (request_id, result) in staging_replies {
            let mut submit_staging = |gpu: [u8; 16], total: u64, bytes: u64, expect_reply: bool| {
                submit_staging_quota(
                    client,
                    &mut self.responses,
                    &mut self.replies,
                    gpu,
                    total,
                    bytes,
                    expect_reply,
                )
            };
            self.staging_quotas
                .on_reply(request_id, result, &mut submit_staging)?;
        }
        self.replies.retain(|id| match client.take(*id) {
            Some((response, _)) => {
                if let Response::Error { message, .. } = response {
                    tracing::warn!(message, "the storage server refused a report");
                }
                false
            }
            None => true,
        });
        Ok(())
    }

    /// Take one of the server's events.
    fn handle(&mut self, event: Event, descriptors: Vec<OwnedFd>) {
        match event {
            Event::Allocation {
                allocation,
                end,
                bytes,
                writable,
            } => {
                let Some(descriptor) = descriptors.into_iter().next() else {
                    tracing::warn!(?allocation, "an allocation came without its descriptor");
                    return;
                };
                let hold = match allocation {
                    Allocation::Storage { storage } => Some(self.held.hold(storage)),
                    Allocation::Fabric { .. } | Allocation::Remote { .. } => None,
                };
                let mapped = Mapping::new(
                    end,
                    bytes,
                    writable,
                    descriptor,
                    &self.gpus,
                    self.contexts.forget_hook(),
                    hold,
                );
                self.allocations.insert(allocation, Arc::new(mapped));
            }
            Event::AllocationReleased { allocation } => {
                // A task that copies it holds it until its copies complete;
                // then its mappings and registrations go, so another host's
                // READ of it fails from then on.
                self.allocations.remove(&allocation);
            }
            Event::StorageReleased { storage } => {
                // Its fabric handle imports no more once the creating handle is released; an
                // import another host made holds its own reference, which the server's
                // exposure of the storage answers for.
                self.created.remove(&storage);
            }
            Event::StoragesReleased { storages } => self.release(storages),
            Event::Task {
                task,
                priority,
                moves,
                rounds,
                pre_copy,
            } => self.transfer(task, priority, &moves, &rounds, pre_copy),
            Event::Session { session, gpus } => {
                if gpus.is_empty() {
                    if let Some(holds) = self.sessions.remove(&session) {
                        self.contexts.release(holds);
                    }
                } else {
                    #[expect(
                        clippy::expect_used,
                        reason = "the server admits sessions from this process's measured GPU inventory"
                    )]
                    let holds = gpus
                        .iter()
                        .map(|uuid| {
                            let gpu = self
                                .gpus
                                .by_uuid(*uuid)
                                .expect("the server admits only measured local GPUs");
                            self.contexts
                                .hold_started(gpu.device)
                                .expect("every discovered GPU has a context slot")
                        })
                        .collect();
                    self.sessions.insert(session, holds);
                }
            }
            Event::Cancel { task } => match self.exposing.get(&task) {
                // Its pieces are not queued yet: flip the cancel flag and wake any helper waiting
                // on a peer's `HostSlot` so it exits immediately without issuing remote RPCs.
                Some(cancelled) => {
                    cancelled.store(true, Ordering::Release);
                    self.network.notify_cancel();
                }
                None => self.threads.cancel(task),
            },
            Event::Throttle {
                links,
                throttle,
                tasks,
            } => {
                tracing::info!(
                    links = links.len(),
                    tasks = tasks.len(),
                    ?throttle,
                    "changing link budgets"
                );
                self.threads.throttle(&links, &tasks, throttle);
            }
            Event::Pace {
                chunk_us,
                progress_ms,
            } => {
                tracing::info!(
                    chunk_us,
                    progress_ms,
                    "changing the chunk time and progress period"
                );
                self.threads.pace(&Policy {
                    chunk: Duration::from_micros(chunk_us),
                    progress: Duration::from_millis(progress_ms),
                });
            }
            Event::Register {
                request,
                peer,
                ranges,
                transport,
            } => self.register(request, peer, &ranges, transport),
            Event::Allocate {
                request,
                gpu,
                bytes,
            } => self.allocate(request, gpu, bytes),
            Event::AllocateBatch {
                request,
                gpu,
                storages,
            } => self.allocate_batch(request, gpu, storages),
            Event::Deregister { request } => self.deregister(request),
            Event::PeerEnded { peer } => {
                // Drop weak entries for the ended peer (and any other already-dead stagings) on
                // the main thread; every strong `Arc<Staging>` is owned strictly by active
                // exposures and tears down on a helper thread when deregistered.
                self.stagings
                    .retain(|(of, ..), weak| *of != peer && weak.strong_count() > 0);
            }
            Event::Peers { deployment, secret } => self.network.admit(deployment, secret),
            Event::Reclaim { gpu, bytes } => {
                if bytes > 0
                    && let Some(found) = self.gpus.by_uuid(gpu)
                {
                    tracing::info!(
                        gpu = %platform::DeviceUuid(gpu),
                        bytes,
                        "received explicit memory-pressure reclaim; releasing GPU context when idle"
                    );
                    self.fabric_cache.evict_device(found.device);
                    self.staging_streams.release_device(found.device);
                    self.threads.release_device(found.device);
                    self.contexts.request_release(found.device);
                }
            }
            Event::TaskProgress { .. }
            | Event::TaskEnded { .. }
            | Event::Pool { .. }
            | Event::PoolReleased { .. }
            | Event::Upload { .. }
            | Event::Download { .. }
            | Event::PagesMoved { .. }
            | Event::LiftReclaim { .. }
            | Event::DescribeRelease { .. }
            | Event::Release { .. }
            | Event::Hand { .. }
            | Event::LocalCopy { .. }
            | Event::FollowBatch { .. }
            | Event::FollowEnded { .. }
            | Event::EvictFabric { .. } => {}
        }
    }

    /// Queue task `task`'s moves on their copy threads, in `rounds` ([`threads::Threads::submit`]),
    /// or fail it whole when one cannot run here. A task with moves from other hosts queues once
    /// a helper had those hosts expose their sources.
    fn transfer(
        &mut self,
        task: u64,
        priority: Priority,
        moves: &[Span<Allocation>],
        rounds: &Rounds,
        pre_copy: Vec<LinkShare>,
    ) {
        let rounds = match rounds.of(moves.len()) {
            Ok(rounds) => rounds,
            Err(message) => {
                let failure = TaskFailure::Copy;
                self.threads
                    .end(task, TaskStatus::Failed { failure, message });
                return;
            }
        };
        // How long this host's pieces take to prepare: mapping the given allocations and holding
        // the GPUs that copy them, whose first hold of a GPU retains its context.
        let preparing = std::time::Instant::now();
        let mut pieces = Vec::with_capacity(moves.len());
        let mut inbound = Vec::new();
        // Another host's allocation of the fabric is imported once per task
        // and GPU, whatever number of its moves read or write it; a GPU is
        // held once per task, whatever number of its pieces need it.
        let mut imports = HashMap::new();
        let mut holds = TaskHolds::new();
        for (copy, round) in moves.iter().zip(rounds) {
            let taken = match &copy.source {
                Allocation::Remote {
                    endpoint,
                    deployment,
                    region,
                    transport,
                } => self.given(&copy.destination).and_then(|destination| {
                    let hold = if destination.is_device() {
                        Some(self.hold(&mut holds, destination.device()?)?)
                    } else {
                        None
                    };
                    inbound.push(Inbound {
                        endpoint: endpoint.clone(),
                        deployment: deployment.clone(),
                        transport: *transport,
                        region: (**region).clone(),
                        remote_offset: copy.source_offset,
                        local: destination,
                        hold,
                        local_offset: copy.destination_offset,
                        bytes: copy.bytes,
                        rows: copy.rows,
                        remote_pitch: copy.source_pitch,
                        local_pitch: copy.destination_pitch,
                        round,
                    });
                    Ok(())
                }),
                _ => self
                    .piece(copy, &mut imports, &mut holds)
                    .map(|(thread, span)| pieces.push((thread, round, span))),
            };
            if let Err(message) = taken {
                let failure = TaskFailure::Copy;
                self.threads
                    .end(task, TaskStatus::Failed { failure, message });
                return;
            }
        }
        tracing::info!(
            task,
            pieces = pieces.len(),
            inbound = inbound.len(),
            prepare_ms = preparing.elapsed().as_millis() as u64,
            "a transfer task's pieces of this host are prepared"
        );
        if inbound.is_empty() {
            self.threads.submit(task, priority, pieces, pre_copy);
            return;
        }

        let cancelled = Arc::new(AtomicBool::new(false));
        self.exposing.insert(task, Arc::clone(&cancelled));
        let network = Arc::clone(&self.network);
        let calibration = Arc::clone(&self.calibration);
        let hardware = self.gpus.remote_hardware();
        self.helpers.spawn_work(move |background| {
            let pieces = threads::pieces(
                background,
                &network,
                &calibration,
                hardware,
                task,
                inbound,
                &cancelled,
            )
            .map(|mut sources| {
                pieces.append(&mut sources.pieces);
                Sources {
                    pieces,
                    leases: sources.leases,
                }
            });
            Some(Done::Sources {
                task,
                priority,
                pre_copy,
                pieces,
            })
        });
    }

    /// Task `task` ended with `status`: normal ends explicitly `Unexpose` their leases on the
    /// teardown lane, while `TaskStatus::Lost` rotates the tainted peer TCP connection generation
    /// and unreserves local staging bytes so future tasks never deadlock ([`Leases::ended`]).
    fn ended(&mut self, task: u64, status: &TaskStatus) {
        let Some(ended) = self.leases.ended(task, status) else {
            return;
        };
        let network = Arc::clone(&self.network);
        self.helpers.spawn_teardown(move |_| {
            match ended {
                network::EndedLeases::Unexpose(leases) => network.unexpose(leases),
                network::EndedLeases::AbandonLost(leases) => network.abandon_lost(leases),
            }
            None
        });
    }

    /// Place `ranges` for the exposure `request` in the staging of the peer connection `peer`
    /// on each range's end, registered with the agent of `transport`, for another host's READs,
    /// on a helper: ranges are copied into their places, and a staging's first chunk on an end
    /// retains its GPU's context, creates its storage and registers it, which take a while.
    fn register(
        &mut self,
        request: u64,
        peer: u64,
        ranges: &[::storage::protocol::Exposed],
        transport: hlse::kv::Transport,
    ) {
        let mut holds = TaskHolds::new();
        let exposed = ranges
            .iter()
            .map(|range| {
                let mapped = self.given(&range.allocation)?;
                let hold = if mapped.is_device() {
                    Some(self.hold(&mut holds, mapped.device()?)?)
                } else {
                    None
                };
                let staging = self.staging(peer, &mapped, transport)?;
                Ok(network::Exposing {
                    mapped,
                    hold,
                    offset: range.offset,
                    bytes: range.bytes,
                    staging,
                })
            })
            .collect::<Result<Vec<_>, String>>();
        // Each range holds its GPU; the task-wide holds taken to find them go with the helper.
        let network = Arc::clone(&self.network);
        let contexts = Arc::clone(&self.contexts);
        let staging_streams = Arc::clone(&self.staging_streams);
        self.helpers.spawn_work(move |background| {
            let registered = exposed.and_then(|exposed| {
                network::register(
                    background,
                    &contexts,
                    &staging_streams,
                    &network,
                    exposed,
                    transport,
                )
            });
            drop(holds);
            Some(Done::Registered {
                request,
                registered,
            })
        });
    }

    /// The staging of the peer connection `peer` at the end of `mapped`, for `transport`: reuses
    /// the live staging while another exposure of the same peer holds it, or creates a fresh one
    /// without pinning any storage or GPU [`Hold`] beyond its live chunks. Under the built-in TCP
    /// data plane (hosts without usable RDMA ports), device exposures stage into host memory via
    /// D2H hardware copies so TCP sockets stream directly from host DRAM.
    fn staging(
        &mut self,
        peer: u64,
        mapped: &Mapping,
        transport: hlse::kv::Transport,
    ) -> Result<Arc<Staging>, String> {
        let tcp_host_stage = self.network.uses_tcp_data_plane();
        let end = if tcp_host_stage {
            LinkEnd::Host
        } else {
            mapped.link_end()
        };
        let key = (peer, end.clone(), transport);
        if let Some(staging) = self.stagings.get(&key).and_then(Weak::upgrade) {
            return Ok(staging);
        }
        self.stagings.retain(|_, weak| weak.strong_count() > 0);
        let device = if mapped.is_device() && !tcp_host_stage {
            Some((mapped.device()?, mapped.readers().to_vec()))
        } else {
            None
        };
        let origin = staging::Origin {
            end,
            device,
            on_drop: self.contexts.forget_hook(),
        };
        let staging = Arc::new(Staging::new(transport, origin));
        self.stagings.insert(key, Arc::downgrade(&staging));
        Ok(staging)
    }

    /// End the exposure `request`, on a helper: its places return to their staging and its
    /// allocations and holds go, and the server is told. An exposure this process does not hold
    /// (its placement failed) is reported at once.
    fn deregister(&mut self, request: u64) {
        let exposure = self.exposures.remove(&request);
        self.helpers.spawn_teardown(move |_| {
            drop(exposure);
            Some(Done::Deregistered {
                request,
                failure: None,
            })
        });
    }

    /// Create `bytes` of device storage on GPU `gpu` for the server's
    /// allocation `request`, on the GPU's persistent allocator thread: creating
    /// tens of gigabytes takes a while, and the copy threads' reports go on meanwhile.
    fn allocate(&mut self, request: u64, gpu: [u8; 16], bytes: u64) {
        let held = self
            .gpus
            .by_uuid(gpu)
            .map(|found| found.device)
            .ok_or_else(|| {
                format!(
                    "GPU {} is not visible to the Transfer Server",
                    platform::DeviceUuid(gpu)
                )
            })
            .and_then(|device| Ok((self.contexts.hold(device)?, device)));
        match held {
            Ok((hold, device)) => {
                self.allocators.submit(
                    device,
                    AllocJob::Single {
                        request,
                        gpu,
                        bytes,
                        hold,
                    },
                );
            }
            Err(message) => {
                let _ = self.helpers.sender.send(Done::Allocated {
                    request,
                    allocated: Err(message),
                });
                let _ = rustix::io::write(&*self.helpers.wake, b"x");
            }
        }
    }

    /// Create an atomic batch of device storages on GPU `gpu` for the server's batch allocation
    /// `request`, on the GPU's persistent allocator thread.
    fn allocate_batch(&mut self, request: u64, gpu: [u8; 16], storages: Vec<(u64, u64)>) {
        let held = self
            .gpus
            .by_uuid(gpu)
            .map(|found| found.device)
            .ok_or_else(|| {
                format!(
                    "GPU {} is not visible to the Transfer Server",
                    platform::DeviceUuid(gpu)
                )
            })
            .and_then(|device| Ok((self.contexts.hold(device)?, device)));
        match held {
            Ok((hold, device)) => {
                self.allocators.submit(
                    device,
                    AllocJob::Batch {
                        request,
                        gpu,
                        storages,
                        hold,
                    },
                );
            }
            Err(message) => {
                let _ = self.helpers.sender.send(Done::AllocatedBatch {
                    request,
                    allocated: Err(message),
                });
                let _ = rustix::io::write(&*self.helpers.wake, b"x");
            }
        }
    }

    /// Takes back every storage of `storages`, device storage the server freed, and reports
    /// them released ([`Request::Released`]) only once this process holds nothing of them: the
    /// request that freed them is responded only then, so a released storage has left its GPU
    /// as far as this process is concerned.
    ///
    /// What this process holds of a storage: the allocation the server gave for its copies
    /// (taken back here if the server did not take it back before), which a task that still
    /// copies it holds until its copies end; the mappings and registrations the GPU sessions
    /// made of that allocation, whose teardown its drop queues for the reclaimer; and the
    /// creating handle of storage it created with a fabric handle. The release waits on the main
    /// thread for the last allocation of its storages to drop ([`Held`],
    /// [`Self::settle_releases`]); then a helper releases the creating handles and waits for the
    /// reclaimer to have run the teardowns, off the main thread, which a release of tens of
    /// thousands would hold for seconds.
    fn release(&mut self, storages: Vec<u64>) {
        let created: Vec<(u64, PhysicalAllocation)> = storages
            .iter()
            .filter_map(|storage| Some((*storage, self.created.remove(storage)?)))
            .collect();

        // Dropping the server's reference here ends its hold when no task copies the storage;
        // a task's reference ends with its copies, and its hold wakes the main thread.
        let mut had_mapped = false;
        let mut mapped_devices = BTreeSet::new();
        for storage in &storages {
            if let Some(mapping) = self
                .allocations
                .remove(&Allocation::Storage { storage: *storage })
            {
                had_mapped = true;
                if let Ok(device) = mapping.device() {
                    mapped_devices.insert(device);
                }
            }
        }

        self.releasing.push(Releasing {
            storages,
            created,
            mapped_devices,
            had_mapped,
        });
        self.settle_releases();
    }

    /// Hands every release of which this process holds no allocation any more to a helper,
    /// which releases the creating handles, waits for the reclaimer to have run every teardown
    /// queued before (those the allocations' drops queued among them), and reports the storages
    /// released. Runs on the main thread after each round of events and reports.
    fn settle_releases(&mut self) {
        let (ready, waiting): (Vec<Releasing>, Vec<Releasing>) =
            std::mem::take(&mut self.releasing)
                .into_iter()
                .partition(|release| {
                    release
                        .storages
                        .iter()
                        .all(|storage| !self.held.holds(*storage))
                });
        self.releasing = waiting;

        for Releasing {
            storages,
            created,
            mut mapped_devices,
            had_mapped,
        } in ready
        {
            // Enter the per-device release gate synchronously on the main thread before spawning
            // the helper so any subsequent `Event::Allocate` / `Event::AllocateBatch` for these
            // GPUs in the same event stream waits until `cuMemRelease` and `reclaim::flush` end.
            for (_, allocation) in &created {
                mapped_devices.insert(allocation.device());
            }
            let guards: Vec<ReleaseGateGuard> = mapped_devices
                .into_iter()
                .map(|device| self.release_gate.enter(device))
                .collect();
            self.helpers.spawn_teardown(move |background| {
                let _guards = guards;
                // Release fabric-creating handles in parallel per GPU when multiple devices are
                // present so large multi-GPU frees do not serialize across devices on one thread.
                let mut by_device: std::collections::BTreeMap<
                    DeviceId,
                    Vec<(u64, PhysicalAllocation)>,
                > = std::collections::BTreeMap::new();
                for (storage, allocation) in created {
                    by_device
                        .entry(allocation.device())
                        .or_default()
                        .push((storage, allocation));
                }
                if by_device.len() <= 1 {
                    for (_, batch) in by_device {
                        for (storage, allocation) in batch {
                            if let Err(error) = allocation.release(background) {
                                tracing::warn!(
                                    storage,
                                    %error,
                                    "releasing a freed storage's creating handle failed"
                                );
                            }
                        }
                    }
                } else {
                    std::thread::scope(|scope| {
                        for (_, batch) in by_device {
                            let spawned = background.spawn_scoped(
                                std::thread::Builder::new(),
                                scope,
                                move |background| {
                                    for (storage, allocation) in batch {
                                        if let Err(error) = allocation.release(background) {
                                            tracing::warn!(
                                                storage,
                                                %error,
                                                "releasing a freed storage's creating handle failed"
                                            );
                                        }
                                    }
                                },
                            );
                            // A thread the system refuses drops its batch: the allocations'
                            // releases go to the release thread, which the flush below waits for.
                            if let Err(error) = spawned {
                                tracing::warn!(%error, "a per-device release thread did not start");
                            }
                        }
                    });
                }

                // Only flush the reclaimer when this batch dropped mapped allocations whose
                // teardowns went through `platform::reclaim`; fabric-only releases ran
                // synchronously via `allocation.release()` above.
                if had_mapped && let Err(error) = platform::reclaim::flush(background) {
                    tracing::warn!(%error, "tearing down a freed storage's mappings failed");
                }
                Some(Done::Released { storages })
            });
        }
    }

    /// Take what a helper finished; returns the report it makes to the
    /// server, with the descriptors that travel beside it.
    fn finish(&mut self, done: Done) -> Option<(Request, Vec<OwnedFd>)> {
        match done {
            Done::Sources {
                task,
                priority,
                pre_copy,
                pieces,
            } => {
                let cancelled = self
                    .exposing
                    .remove(&task)
                    .is_some_and(|flag| flag.load(Ordering::Acquire));
                match pieces {
                    Ok(sources) if cancelled => {
                        // Nothing of it was posted: its exposures end with its end's report.
                        self.leases.insert(task, sources.leases);
                        self.threads.end(task, TaskStatus::Cancelled);
                    }
                    Ok(sources) => {
                        self.leases.insert(task, sources.leases);
                        self.threads
                            .submit(task, priority, sources.pieces, pre_copy);
                    }
                    Err(_) if cancelled => self.threads.end(task, TaskStatus::Cancelled),
                    Err((failure, message)) => {
                        tracing::warn!(task, message, "a task's sources on other hosts failed");
                        self.threads
                            .end(task, TaskStatus::Failed { failure, message });
                    }
                }
                None
            }
            Done::Allocated { request, allocated } => Some(match allocated {
                Ok((descriptor, bytes, created)) => {
                    let fabric = created
                        .as_ref()
                        .and_then(PhysicalAllocation::fabric_handle)
                        .map(FabricHandle);
                    if let Some(created) = created {
                        self.created.insert(request, created);
                    }
                    (
                        Request::Allocated {
                            request,
                            bytes,
                            fabric,
                            failure: None,
                        },
                        vec![descriptor],
                    )
                }
                Err(message) => {
                    tracing::warn!(message, "creating device storage for the server failed");
                    (
                        Request::Allocated {
                            request,
                            bytes: 0,
                            fabric: None,
                            failure: Some(message),
                        },
                        Vec::new(),
                    )
                }
            }),
            Done::AllocatedBatch { request, allocated } => Some(match allocated {
                Ok(items) => {
                    let mut storages = Vec::with_capacity(items.len());
                    let mut descriptors = Vec::with_capacity(items.len());
                    for (storage, descriptor, bytes, created) in items {
                        let fabric = created
                            .as_ref()
                            .and_then(PhysicalAllocation::fabric_handle)
                            .map(FabricHandle);
                        if let Some(created) = created {
                            self.created.insert(storage, created);
                        }
                        storages.push((storage, bytes, fabric));
                        descriptors.push(descriptor);
                    }
                    (
                        Request::AllocatedBatch {
                            request,
                            storages,
                            failure: None,
                        },
                        descriptors,
                    )
                }
                Err(message) => {
                    tracing::warn!(
                        message,
                        "creating device storage batch for the server failed"
                    );
                    (
                        Request::AllocatedBatch {
                            request,
                            storages: Vec::new(),
                            failure: Some(message),
                        },
                        Vec::new(),
                    )
                }
            }),
            Done::Released { storages } => Some((Request::Released { storages }, Vec::new())),
            Done::Deregistered { request, failure } => {
                Some((Request::Deregistered { request, failure }, Vec::new()))
            }
            Done::Registered {
                request,
                registered,
            } => Some((
                match registered {
                    Ok((metadata, ranges, exposure)) => {
                        self.exposures.insert(request, exposure);
                        Request::Registered {
                            request,
                            metadata,
                            ranges,
                            failure: None,
                        }
                    }
                    Err(message) => {
                        tracing::warn!(message, "registering storage for another host failed");
                        Request::Registered {
                            request,
                            metadata: Vec::new(),
                            ranges: Vec::new(),
                            failure: Some(message),
                        }
                    }
                },
                Vec::new(),
            )),
        }
    }

    /// The task's hold on `device`, taken at its first use.
    fn hold(&self, holds: &mut TaskHolds, device: DeviceId) -> Result<Hold, String> {
        if let Some(hold) = holds.get(&device) {
            return Ok(hold.clone());
        }
        let hold = self.contexts.hold(device)?;
        holds.insert(device, hold.clone());
        Ok(hold)
    }

    /// The copy thread and the span of one move between allocations of this host
    /// and of the fabric; `imports` holds the task's imports of other
    /// hosts' allocations, and `holds` its holds on the GPUs.
    fn piece(
        &self,
        copy: &Span<Allocation>,
        imports: &mut Imports,
        holds: &mut TaskHolds,
    ) -> Result<(ThreadKey, Span<End>), String> {
        let source = self.side(&copy.source)?;
        let destination = self.side(&copy.destination)?;
        let link = Link {
            source: source.end(),
            destination: destination.end(),
        };
        let runner = self.runner(&source, &destination)?;
        // Another host's GPU of the fabric is copied over the fabric.
        let path = [&source, &destination]
            .into_iter()
            .any(|side| matches!(side, Side::Fabric { .. }))
            .then_some(calibration::RemotePath::Fabric);
        let span = copy.with_ends(
            self.end(&source, runner, imports, holds)?,
            self.end(&destination, runner, imports, holds)?,
        );
        Ok((ThreadKey { link, runner, path }, span))
    }

    /// A piece's end on `runner`, holding the GPU whose context reaches it:
    /// a device allocation's own GPU, the runner's for host storage a GPU
    /// copies and for another host's allocation of the fabric, which is
    /// imported there once per task (`imports`).
    fn end(
        &self,
        side: &Side,
        runner: Runner,
        imports: &mut Imports,
        holds: &mut TaskHolds,
    ) -> Result<End, String> {
        match (side, runner) {
            (Side::Given(mapped), _) => {
                let gpu = match (mapped.link_end(), runner) {
                    (LinkEnd::Device { .. }, _) => Some(mapped.device()?),
                    (LinkEnd::Host, Runner::Device(device)) => Some(device),
                    _ => None,
                };
                let hold = gpu.map(|device| self.hold(holds, device)).transpose()?;
                Ok(End::Given {
                    mapped: Arc::clone(mapped),
                    hold,
                })
            }
            (Side::Fabric { handle, bytes, .. }, Runner::Device(device)) => {
                let import = imports
                    .entry((*handle, device))
                    .or_insert_with(|| self.fabric_cache.fabric(*handle, *bytes, device));
                Ok(End::Fabric {
                    import: Arc::clone(import),
                    _hold: self.hold(holds, device)?,
                })
            }
            (Side::Fabric { .. }, Runner::Host | Runner::Network) => {
                Err("another host's GPU storage is copied by a GPU of this host".into())
            }
        }
    }

    /// An allocation the server gave.
    fn given(&self, allocation: &Allocation) -> Result<Arc<Mapping>, String> {
        match self.side(allocation)? {
            Side::Given(mapped) => Ok(mapped),
            Side::Fabric { .. } => {
                Err("another host's storage of the fabric is neither READ into nor exposed".into())
            }
        }
    }

    fn side(&self, allocation: &Allocation) -> Result<Side, String> {
        match allocation {
            Allocation::Storage { .. } => self
                .allocations
                .get(allocation)
                .map(|mapped| Side::Given(Arc::clone(mapped)))
                .ok_or_else(|| format!("{allocation:?} was not given to the Transfer Server")),
            Allocation::Fabric { handle, gpu, bytes } => Ok(Side::Fabric {
                handle: handle.0,
                gpu: *gpu,
                bytes: *bytes,
            }),
            Allocation::Remote { endpoint, .. } => Err(format!(
                "storage of {endpoint} is read by a READ into this host, never copied otherwise"
            )),
        }
    }

    /// What runs a copy from `source` to `destination`: the copy engines of
    /// the destination's GPU, else of the source's, else (between host
    /// storage and another host's GPU) of this host's GPU nearest the host
    /// storage ([`TransferServer::nearest`]); the CPU between host buffers.
    /// The runner's copy engines must address both.
    fn runner(&self, source: &Side, destination: &Side) -> Result<Runner, String> {
        let local = |side: &Side| match side {
            Side::Given(mapped) if mapped.is_device() => mapped.device().map(Some),
            _ => Ok(None),
        };
        let runner = match (local(destination)?, local(source)?) {
            (Some(device), _) | (None, Some(device)) => Runner::Device(device),
            (None, None) if source.is_host() && destination.is_host() => Runner::Host,
            (None, None) => Runner::Device(self.nearest(source, destination)?),
        };
        if let Runner::Device(device) = runner {
            for side in [source, destination] {
                if let Side::Given(mapped) = side
                    && mapped.is_device()
                    && !mapped.readable_by(device)
                {
                    let reader = self.gpus.by_device(device).map_or_else(
                        || device.to_string(),
                        |gpu| storage_name(&LinkEnd::Device { gpu: gpu.uuid }),
                    );
                    return Err(format!(
                        "{reader} cannot address the storage of {}",
                        storage_name(&mapped.link_end())
                    ));
                }
            }
        }
        Ok(runner)
    }
}

impl TransferServer {
    /// The GPU that copies between host storage and another host's GPU of the
    /// fabric (one of `source` and `destination` each): of the GPUs on the host
    /// storage's NUMA node, or of every GPU when none is, the one whose
    /// calibrated link with host storage, in the copy's direction, is fastest.
    fn nearest(&self, source: &Side, destination: &Side) -> Result<DeviceId, String> {
        // Whether the bytes flow from host storage into the GPU, or from the GPU into it.
        let (host, from_host) = match (source, destination) {
            (Side::Given(mapped), Side::Fabric { .. }) => (mapped, true),
            (Side::Fabric { .. }, Side::Given(mapped)) => (mapped, false),
            _ => {
                return Err("a copy between host storage and another host's GPU names both".into());
            }
        };
        let node = host.numa_node()?;
        let rank = |gpu: &devices::Gpu| {
            let device = LinkEnd::Device { gpu: gpu.uuid };
            let link = if from_host {
                Link {
                    source: LinkEnd::Host,
                    destination: device,
                }
            } else {
                Link {
                    source: device,
                    destination: LinkEnd::Host,
                }
            };
            let cost = self.calibration.link(&link).ok_or_else(|| {
                format!(
                    "the host's calibration states no link from {} to {}",
                    storage_name(&link.source),
                    storage_name(&link.destination)
                )
            })?;
            Ok((
                (gpu.numa_node == Some(node), cost.bytes_per_second),
                gpu.device,
            ))
        };
        let ranked = self
            .gpus
            .iter()
            .map(rank)
            .collect::<Result<Vec<_>, String>>()?;
        ranked
            .into_iter()
            .max_by_key(|(rank, _)| *rank)
            .map(|(_, device)| device)
            .ok_or_else(|| "this host has no GPU to import another host's storage on".into())
    }
}

/// One task's imports of other hosts' allocations, by fabric handle and
/// importing GPU.
type Imports = HashMap<([u8; 64], DeviceId), Arc<Tracked<Fabric>>>;

/// One side of a move, before the copy thread that copies it is known.
enum Side {
    Given(Arc<Mapping>),
    Fabric {
        handle: [u8; 64],
        gpu: [u8; 16],
        bytes: u64,
    },
}

impl Side {
    fn end(&self) -> LinkEnd {
        match self {
            Side::Given(mapped) => mapped.link_end(),
            Side::Fabric { gpu, .. } => LinkEnd::Device { gpu: *gpu },
        }
    }

    fn is_host(&self) -> bool {
        self.end() == LinkEnd::Host
    }
}

/// A link end's name, for the log and the listing: `host`, a GPU's UUID,
/// or another host's Storage Server endpoint with its GPU or `host`.
pub(crate) fn storage_name(end: &LinkEnd) -> String {
    match end {
        LinkEnd::Host => "host".into(),
        LinkEnd::Device { gpu } => platform::DeviceUuid(*gpu).to_string(),
        LinkEnd::Remote { endpoint, gpu } => match gpu {
            Some(gpu) => format!("{endpoint} {}", platform::DeviceUuid(*gpu)),
            None => format!("{endpoint} host"),
        },
    }
}

/// `bytes` of device storage on `device`, unmapped, retainable through a
/// POSIX descriptor: the descriptor, the size, rounded up to the device's
/// granularity, and the creating handle when the storage exported a fabric
/// handle, which keeps that handle importable. Every process that maps the
/// storage grants its own GPUs access to its mapping. Of storage without a
/// fabric handle no handle is kept: the descriptor alone keeps it.
fn device_storage(
    background: &Background,
    device: platform::DeviceId,
    bytes: u64,
) -> Result<(OwnedFd, u64, Option<PhysicalAllocation>), String> {
    let granularity = PhysicalAllocation::granularity(background, device)
        .map_err(|error| format!("the device storage granularity: {error}"))?;
    let length = usize::try_from(bytes)
        .ok()
        .and_then(|bytes| bytes.checked_next_multiple_of(granularity))
        .ok_or_else(|| format!("{bytes} bytes overflow"))?;
    let (created, descriptor) = PhysicalAllocation::create(background, device, length)
        .map_err(|error| format!("creating {bytes} bytes of device storage: {error}"))?;
    let size = created.len() as u64;
    let created = created.fabric_handle().is_some().then_some(created);
    Ok((descriptor, size, created))
}

/// Empty the wake pipe.
fn drain(reader: &OwnedFd) {
    let mut buffer = [0_u8; 64];
    while matches!(rustix::io::read(reader, &mut buffer), Ok(read) if read > 0) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_gate_blocks_only_matching_device_until_guard_drops_or_cancelled() {
        let gate = Arc::new(ReleaseGate::default());
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);

        let guard0 = gate.enter(dev0);
        // Unrelated devices never wait on `dev0`'s in-flight release.
        gate.wait_clear(dev1);

        // A worker waiting on `dev0` blocks until `guard0` drops, then proceeds immediately.
        let gate_waiter = Arc::clone(&gate);
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            gate_waiter.wait_clear(dev0);
            done_tx.send(()).unwrap();
        });
        started_rx.recv().unwrap();
        assert_eq!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty));
        drop(guard0);
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("wait_clear must wake once the last guard on dev0 drops");
        handle.join().unwrap();

        // Shutdown cancellation unblocks any waiter even if a guard is still held.
        let _stuck = gate.enter(dev0);
        let gate_cancel = Arc::clone(&gate);
        let (c_started_tx, c_started_rx) = mpsc::sync_channel(1);
        let (c_done_tx, c_done_rx) = mpsc::sync_channel(1);
        let cancel_handle = std::thread::spawn(move || {
            c_started_tx.send(()).unwrap();
            gate_cancel.wait_clear(dev0);
            c_done_tx.send(()).unwrap();
        });
        c_started_rx.recv().unwrap();
        gate.cancel_all();
        c_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("cancel_all must wake blocked release-gate waiters on shutdown");
        cancel_handle.join().unwrap();
    }

    #[test]
    fn staging_quotas_serializes_concurrent_reserves_and_reconciles_mid_flight_releases() {
        use std::cell::RefCell;

        type RecordedQuota = (u64, [u8; 16], u64, u64, bool);

        let gpu0 = [1u8; 16];
        let gpu1 = [2u8; 16];
        let mut quotas = StagingQuotas::default();
        let next_req = RefCell::new(1u64);
        let sent: RefCell<Vec<RecordedQuota>> = RefCell::new(Vec::new());
        let mut submit = |gpu: [u8; 16], total: u64, bytes: u64, expect_reply: bool| {
            let mut next = next_req.borrow_mut();
            let id = *next;
            *next += 1;
            sent.borrow_mut()
                .push((id, gpu, total, bytes, expect_reply));
            Ok::<u64, ()>(id)
        };
        let take_sent = || std::mem::take(&mut *sent.borrow_mut());

        // Peer A reserves 100 on gpu0; Peer C reserves 50 on gpu1 concurrently (independent GPUs).
        let (tx_a, rx_a) = mpsc::sync_channel(1);
        let (tx_c, rx_c) = mpsc::sync_channel(1);
        quotas.reserve(gpu0, 1000, 100, tx_a, &mut submit).unwrap();
        quotas.reserve(gpu1, 1000, 50, tx_c, &mut submit).unwrap();
        assert_eq!(
            take_sent(),
            vec![(1, gpu0, 1000, 100, true), (2, gpu1, 1000, 50, true)]
        );
        quotas.on_reply(1, Ok(()), &mut submit).unwrap();
        quotas.on_reply(2, Ok(()), &mut submit).unwrap();
        assert_eq!(rx_a.recv().unwrap(), Ok(()));
        assert_eq!(rx_c.recv().unwrap(), Ok(()));

        // Peer B (+200) starts in flight (`submitted = 300`); Peer D (+40) queues behind it.
        let (tx_b, rx_b) = mpsc::sync_channel(1);
        let (tx_d, rx_d) = mpsc::sync_channel(1);
        quotas.reserve(gpu0, 1000, 200, tx_b, &mut submit).unwrap();
        quotas.reserve(gpu0, 1000, 40, tx_d, &mut submit).unwrap();
        assert_eq!(take_sent(), vec![(3, gpu0, 1000, 300, true)]);

        // Peer A releases its 100 bytes while Peer B is still in flight: no out-of-order RPC is
        // emitted yet, preventing any race against an already-granted req 3.
        quotas.release(gpu0, 1000, 100, &mut submit).unwrap();
        assert!(take_sent().is_empty());

        // Req 3 is refused by Storage Server (e.g. 300 > 250 limit): StagingQuotas immediately
        // emits strictly lowering `Staging = 0` and retries Peer B with reduced target `200`.
        quotas
            .on_reply(3, Err("quota exceeded".to_owned()), &mut submit)
            .unwrap();
        assert_eq!(
            take_sent(),
            vec![(4, gpu0, 1000, 0, false), (5, gpu0, 1000, 200, true)]
        );
        assert_eq!(rx_b.try_recv(), Err(mpsc::TryRecvError::Empty));

        // Retry req 5 succeeds -> commits 200 and starts queued Peer D (+40 -> target 240).
        quotas.on_reply(5, Ok(()), &mut submit).unwrap();
        assert_eq!(rx_b.recv().unwrap(), Ok(()));
        assert_eq!(take_sent(), vec![(6, gpu0, 1000, 240, true)]);

        // While Peer D (req 6, target 240) is in flight, Peer B drops its 200 bytes.
        quotas.release(gpu0, 1000, 200, &mut submit).unwrap();
        assert!(take_sent().is_empty());

        // Req 6 succeeds -> commits 40, immediately reconciles strictly downward `240 -> 40`!
        quotas.on_reply(6, Ok(()), &mut submit).unwrap();
        assert_eq!(rx_d.recv().unwrap(), Ok(()));
        assert_eq!(take_sent(), vec![(7, gpu0, 1000, 40, false)]);

        // Idle release of Peer D's 40 bytes immediately emits `Staging = 0`.
        quotas.release(gpu0, 1000, 40, &mut submit).unwrap();
        assert_eq!(take_sent(), vec![(8, gpu0, 1000, 0, false)]);

        // Shutdown `clear()` immediately unblocks any in-flight and queued callers.
        let (tx_e, rx_e) = mpsc::sync_channel(1);
        let (tx_f, rx_f) = mpsc::sync_channel(1);
        quotas.reserve(gpu0, 1000, 80, tx_e, &mut submit).unwrap();
        quotas.reserve(gpu0, 1000, 80, tx_f, &mut submit).unwrap();
        quotas.clear();
        assert!(rx_e.recv().is_err());
        assert!(rx_f.recv().is_err());
    }

    #[test]
    fn try_once_retries_after_transient_error_and_caches_first_success() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cell: TryOnce<u64> = TryOnce::new();
        let attempts = AtomicUsize::new(0);

        // Two transient failures (e.g. OOM) must NOT poison the cell.
        let first = cell.get_or_try_init(|| -> Result<u64, String> {
            attempts.fetch_add(1, Ordering::Relaxed);
            Err("transient CUDA_ERROR_OUT_OF_MEMORY".into())
        });
        assert!(first.is_err());
        assert_eq!(cell.get(), None);

        let second = cell.get_or_try_init(|| -> Result<u64, String> {
            attempts.fetch_add(1, Ordering::Relaxed);
            Err("transient driver busy".into())
        });
        assert!(second.is_err());
        assert_eq!(cell.get(), None);

        // Once an attempt succeeds, its value is cached and later callers skip the initializer.
        let ok = cell.get_or_try_init(|| -> Result<u64, String> {
            attempts.fetch_add(1, Ordering::Relaxed);
            Ok(42)
        });
        assert_eq!(ok, Ok(&42));
        assert_eq!(cell.get(), Some(&42));
        assert_eq!(attempts.load(Ordering::Relaxed), 3);

        let cached = cell.get_or_try_init(|| -> Result<u64, String> {
            attempts.fetch_add(1, Ordering::Relaxed);
            Err("must not run after success".into())
        });
        assert_eq!(cached, Ok(&42));
        assert_eq!(attempts.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn try_once_serializes_concurrent_initializers_and_recovers_after_first_error() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cell = Arc::new(TryOnce::<usize>::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(4));

        // Four threads race: the very first call fails transiently, the second succeeds, and the
        // remaining callers observe the cached success without re-running the initializer.
        let mut handles = Vec::new();
        for _ in 0..4 {
            let cell = Arc::clone(&cell);
            let calls = Arc::clone(&calls);
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                cell.get_or_try_init(|| -> Result<usize, &'static str> {
                    let n = calls.fetch_add(1, Ordering::SeqCst);
                    if n == 0 { Err("transient") } else { Ok(99) }
                })
                .copied()
            }));
        }

        let results: Vec<Result<usize, &'static str>> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
        assert_eq!(results.iter().filter(|r| **r == Ok(99)).count(), 3);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(cell.get(), Some(&99));
    }

    #[test]
    fn try_once_non_blocking_skips_contended_entry_so_siblings_init_in_parallel() {
        use std::sync::Barrier;

        let cell_a = Arc::new(TryOnce::<u64>::new());
        let cell_b = Arc::new(TryOnce::<u64>::new());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let holder_a = Arc::clone(&cell_a);
        let holder_entered = Arc::clone(&entered);
        let holder_release = Arc::clone(&release);
        let holder = std::thread::spawn(move || {
            holder_a
                .get_or_try_init(|| -> Result<u64, &'static str> {
                    holder_entered.wait();
                    holder_release.wait();
                    Ok(11)
                })
                .copied()
        });

        // Wait until `holder` holds `cell_a.init` across its slow initialization.
        entered.wait();
        // Non-blocking probe of `cell_a` returns `Ok(None)` without waiting, allowing this
        // thread to initialize `cell_b` concurrently before joining on `cell_a`.
        let skipped = cell_a.try_get_or_try_init(|| -> Result<u64, &'static str> {
            panic!("contended try_get_or_try_init must not run initializer");
        });
        assert_eq!(skipped, Ok(None));

        let initialized_b = cell_b.try_get_or_try_init(|| -> Result<u64, &'static str> { Ok(22) });
        assert_eq!(initialized_b, Ok(Some(&22)));

        release.wait();
        assert_eq!(holder.join().unwrap(), Ok(11));
        assert_eq!(
            cell_a.try_get_or_try_init(|| -> Result<u64, &'static str> {
                panic!("cached try_get_or_try_init must not re-run initializer");
            }),
            Ok(Some(&11))
        );
    }

    /// `Helpers` reuses persistent worker threads across sequential jobs on each lane and runs
    /// `spawn_teardown` without blocking even when every worker on `work_pool` is occupied.
    #[test]
    fn helpers_reuses_persistent_workers_and_never_blocks_teardown_behind_work() {
        use std::collections::HashSet;
        use std::sync::Barrier;

        let (done_tx, done_rx) = mpsc::channel::<Done>();
        let (_wake_read, wake_write) = rustix::pipe::pipe().unwrap();
        let mut helpers = Helpers::with_capacity(done_tx, Arc::new(wake_write), Vec::new(), 1);

        // Sequential jobs on `work_pool` (capacity 1) must execute on the exact same OS thread.
        let seen_threads = Arc::new(Mutex::new(HashSet::new()));
        for seq in 0..8u64 {
            let seen = Arc::clone(&seen_threads);
            helpers.spawn_work(move |_| {
                seen.lock().unwrap().insert(std::thread::current().id());
                Some(Done::Deregistered {
                    request: seq,
                    failure: None,
                })
            });
            match done_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
                Done::Deregistered { request, .. } => assert_eq!(request, seq),
                _ => panic!("unexpected Done variant"),
            }
        }
        assert_eq!(
            seen_threads.lock().unwrap().len(),
            1,
            "sequential work jobs must reuse the single persistent worker thread"
        );

        // Saturate `work_pool` (capacity 1) with a blocked job, then submit a teardown job:
        // `teardown_pool` must complete immediately without waiting for `work_pool`.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        helpers.spawn_work(move |_| {
            entered_w.wait();
            release_w.wait();
            None
        });
        entered.wait();

        helpers.spawn_teardown(move |_| {
            Some(Done::Deregistered {
                request: 999,
                failure: None,
            })
        });
        match done_rx.recv_timeout(Duration::from_secs(5)).unwrap() {
            Done::Deregistered { request, .. } => assert_eq!(request, 999),
            _ => panic!("unexpected Done variant"),
        }

        release.wait();
        helpers.join_all();
    }
}
