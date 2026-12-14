//! Hardware-dependent and external-checkpoint CLI engine integration tests.
//!
//! Separated from the pure-CPU meta-device contract tests in [`super`] so routine CPU suites
//! remain uncluttered while GPU, RDMA, and released-checkpoint suites run explicitly via
//! `cargo test -p hlse-cli --test it -- engine::hardware --ignored`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use proto::config::{EngineArgs, WorkerGroupConfig, World};
use proto::request::wire::{self, from_engine};
use service::Connection;
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, StorageServer};

use super::{
    Daemon, Reserved, both_serve, both_shut_down, holds_session, launch, started, started_under,
    until,
};

/// The bound of each step of an engine on a device: its start reads and maps the release's
/// weights and captures its graphs, its sleep copies the graph
/// pools to host storage, and its close waits for the devices' work.
const DEVICE_BOUND: Duration = Duration::from_secs(1800);

/// An engine serving the released Qwen3-30B-A3B at tensor degree 2 on GPUs 0 and 1 that sleeps
/// and is then shut down ends in order: the sleep gives back its KV cache and suspends its graph
/// pools, and the shutdown closes every owner of its devices' state, streams included, before
/// the devices' contexts are reset, so the process exits with status 0 and its session closed
/// (`docs/admin.md`, Sleep, and wake; `Engine::close`), and its workers destroy the tensor
/// group's communicators, so none of the NCCL shared memory the serving process mapped is left
/// in `/dev/shm` (`docs/architecture.md`, the orderly close). The driver reads a stream of a reset
/// context through freed state once another device's context was reset too, so the case takes
/// two devices; the FP32 fixture has no kernels on a device.
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_on_a_device_shut_down_while_asleep_exits_in_order() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let mut launch = launch(directory.path());
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    launch.devices = vec![0, 1];
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    parallel.worker_groups = vec![WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 2),
    )];
    // The process interface and the claim stay open until the engine exits, as its daemon's do.
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token,
    } = started(directory.path(), &launch, &storage, &[]);

    // A start on a device captures its graphs and creates its KV cache before it serves.
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    // The tensor group's two ranks are threads of the one process, whose communicators' proxies
    // map NCCL's shared memory while they serve, linked in `/dev/shm` or already unlinked.
    let shared = nccl_shared_memory(engine.child.id());
    assert!(
        !shared.is_empty(),
        "the serving engine maps no NCCL shared memory"
    );

    let sleep = wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
        id: 31,
        change: wire::CacheChange::Sleep as i32,
        ..Default::default()
    });
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(sleep),
            })),
        })
        .unwrap();
    let slept = until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::Operated(operated) if operated.id == 31 => Some(operated.error),
        _ => None,
    });
    assert_eq!(slept, "");

    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert!(status.success(), "the engine exited with {status}");
    assert!(!holds_session(&storage, launch.epoch, launch.engine, token));

    let left: Vec<&PathBuf> = shared.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the engine's close left NCCL's shared memory {left:?}"
    );
}

/// An engine of the dedicated expert group of [`dedicated_experts`] that is killed while it
/// serves leaves none of NCCL's shared memory once its daemon reaped it: the union's exchange
/// communicator keeps its files linked in `/dev/shm` while it lives, the kill ends the process
/// before any communicator is destroyed, and the daemon removes the files the process stated it
/// maps, which no process maps once it is gone (`service::shm`, `docs/architecture.md`,
/// the orderly close).
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_killed_while_it_serves_leaves_no_nccl_shared_memory_once_reaped() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let launch = dedicated_experts(directory.path());
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    let linked: Vec<PathBuf> = nccl_shared_memory(engine.child.id())
        .into_iter()
        .filter(|path| path.exists())
        .collect();
    assert!(
        !linked.is_empty(),
        "the serving engine keeps no NCCL shared memory linked"
    );

    engine.child.kill().unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(rustix::process::Signal::KILL.as_raw()),
        "the engine exited with {status}"
    );
    // Nothing removes the files of communicators a killed process never destroyed but its daemon.
    let killed: Vec<&PathBuf> = linked.iter().filter(|path| path.exists()).collect();
    assert_eq!(
        killed.len(),
        linked.len(),
        "the kill left {killed:?} of {linked:?}"
    );

    service::shm::release(&engine.shared);
    let left: Vec<&PathBuf> = linked.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the killed engine's daemon left NCCL's shared memory {left:?}"
    );
}

/// An engine of the released Qwen3-30B-A3B at tensor degree 2 on GPUs 0 and 1 whose start fails
/// once its tensor group's communicators formed leaves none of NCCL's shared memory once its
/// daemon reaped it. Its last shard (`model-00016-of-00016.safetensors`) is replaced by a valid
/// empty safetensors file so `HostServices::load` (`ChatEngine::of` -> `ranks::read_checkpoint`)
/// opens every shard header cleanly before `load_rank` starts; then each rank forms the tensor
/// group, states the linked `/dev/shm/nccl-*` files as soon as the communicators form
/// (`service::shm`), and fails when `ModelRunner::load_text` looks up the tensors missing from
/// shard 16 with the group formed. A clean non-sticky startup unwind aborts its unshared
/// communicators before exit (`RankGroupsGuard`), and the daemon's `service::shm::release`
/// reclaims any stated file that remained linked and unmapped (`docs/architecture.md`, the
/// orderly close).
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_whose_start_fails_after_its_group_formed_leaves_no_nccl_shared_memory_once_reaped() {
    /// Valid empty safetensors file (`safetensors::serialize({})`: 8-byte LE header length 8
    /// followed by 8-byte space-padded `{}`).
    const EMPTY_SAFETENSORS: [u8; 16] = [
        8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}', b' ', b' ', b' ', b' ', b' ', b' ',
    ];

    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());

    // Symlink every release file except the last shard, which becomes a valid empty safetensors
    // file so checkpoint open succeeds before `load_rank` and tensor lookup fails after NCCL
    // communicators form and state `/dev/shm/nccl-*`.
    let release = testkit::assets::QWEN3_30B_A3B.snapshot();
    let checkpoint = directory.path().join("checkpoint");
    std::fs::create_dir(&checkpoint).unwrap();
    let mut replaced_last_shard = false;
    for entry in std::fs::read_dir(&release).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_owned();
        if name == "model-00016-of-00016.safetensors" {
            std::fs::write(checkpoint.join(&name), EMPTY_SAFETENSORS).unwrap();
            replaced_last_shard = true;
        } else {
            std::os::unix::fs::symlink(&path, checkpoint.join(&name)).unwrap();
        }
    }
    assert!(
        replaced_last_shard,
        "expected model-00016-of-00016.safetensors in {}",
        release.display()
    );

    let mut launch = launch(directory.path());
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = checkpoint.to_string_lossy().into_owned();
    launch.devices = vec![0, 1];
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    parallel.worker_groups = vec![WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 2),
    )];

    // NCCL's files of other processes of the host, which this case neither owns nor judges.
    let before = nccl_files();
    let Daemon {
        mut engine,
        requests: _requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    let status = engine.exited(DEVICE_BOUND);
    assert_eq!(status.code(), Some(1), "the engine exited with {status}");

    // Confirm the tensor group genuinely formed and stated linked `/dev/shm/nccl-*` files before
    // the missing-shard failure unwound, so this test cannot pass vacuously on an earlier failure.
    let stated = stated_nccl_files(&engine.shared);
    assert!(
        !stated.is_empty(),
        "the failed start neither formed nor stated its tensor group's NCCL shared memory"
    );

    // Reap as the daemon does: whether `RankGroupsGuard` already unlinked the communicators on
    // non-sticky unwind or any stated file survived exit, zero stated or new unmapped `/dev/shm`
    // files may remain afterwards.
    service::shm::release(&engine.shared);
    let left_stated: Vec<&PathBuf> = stated.iter().filter(|path| path.exists()).collect();
    assert!(
        left_stated.is_empty(),
        "the failed engine's daemon left stated NCCL shared memory {left_stated:?}"
    );
    let mapped = nccl_files_mapped();
    let left_unmapped: Vec<PathBuf> = nccl_files()
        .difference(&before)
        .filter(|path| !mapped.contains(*path))
        .cloned()
        .collect();
    assert!(
        left_unmapped.is_empty(),
        "the failed engine left unmapped NCCL shared memory {left_unmapped:?}"
    );
}

/// Reads the `/dev/shm/nccl-*` paths an engine process stated in its inherited `service::shm`
/// anonymous file before exiting.
fn stated_nccl_files(shared: &std::os::fd::OwnedFd) -> Vec<PathBuf> {
    use std::os::unix::fs::FileExt as _;

    let file = std::fs::File::from(shared.try_clone().unwrap());
    let mut bytes = vec![0_u8; service::shm::LIMIT];
    let mut read = 0;
    while read < bytes.len() {
        let n = file.read_at(&mut bytes[read..], read as u64).unwrap();
        if n == 0 {
            break;
        }
        read += n;
    }
    String::from_utf8_lossy(&bytes[..read])
        .lines()
        .map(|line| line.trim_matches('\0').trim())
        .filter(|line| line.starts_with("/dev/shm/nccl-"))
        .map(PathBuf::from)
        .collect()
}

/// The launch of an engine serving the released Qwen3-30B-A3B with its attention group on GPU 0
/// and its routed experts on a dedicated expert group on GPU 1, the two ranks members of one
/// expert union; its daemon's sockets are in `directory`.
fn dedicated_experts(directory: &Path) -> EngineArgs {
    let mut launch = launch(directory);
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();

    // The attention group serves the requests; the expert group, which no scheduler serves,
    // computes the routed experts of the attention rank's tokens.
    let rank = |device: &str| proto::config::WorkerRank {
        host: "localhost".to_owned(),
        device: device.parse().unwrap(),
    };
    let attention = WorkerGroupConfig {
        id: proto::config::WorkerGroupId("attention".to_owned()),
        role: proto::config::WorkerGroupRole::default(),
        copies: 1,
        ranks: vec![rank("cuda:0")],
        blocks: WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    let experts = WorkerGroupConfig {
        id: proto::config::WorkerGroupId("experts".to_owned()),
        role: proto::config::WorkerGroupRole::Experts,
        copies: 1,
        ranks: vec![rank("cuda:1")],
        blocks: std::collections::BTreeMap::new(),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    launch.engine_config.parallel.worker_groups = vec![attention, experts];
    launch.engine_config.moe.expert_parallel = true;
    launch.group = "attention".to_owned();
    launch.devices = vec![0, 1];
    launch.world_size = 2;
    launch
}

/// This build's `hlse` as the program a Storage Server runs its Transfer Server from, the
/// allocator of the device storage an engine on a GPU loads into, as a daemon's server runs it.
fn transfer_program() -> storage_server::Program {
    crate::shell();
    storage_server::Program::open(
        Path::new(env!("CARGO_BIN_EXE_hlse")),
        vec!["--log-level".into(), "warn".into(), "storage-server".into()],
    )
    .unwrap()
}

/// An engine serving the released Qwen3-30B-A3B with its attention on GPU 0 and its routed
/// experts on a dedicated expert group on GPU 1, the two ranks members of one expert union, ends
/// in order when it is shut down: the workers release the union's exchange transport, whose
/// package opens an NCCL communicator over the members (`deepep`, the selection of the
/// `expert_exchange` keys), so none of the NCCL shared memory the serving process mapped is left
/// in `/dev/shm` (`docs/architecture.md`, the orderly close).
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_of_a_dedicated_expert_group_releases_its_exchange_when_it_shuts_down() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let launch = dedicated_experts(directory.path());

    // The process interface and the claim stay open until the engine exits, as its daemon's do.
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    // The union's two members are threads of the one process, whose exchange communicator's
    // proxies map NCCL's shared memory while they serve, linked in `/dev/shm` or already unlinked.
    let shared = nccl_shared_memory(engine.child.id());
    assert!(
        !shared.is_empty(),
        "the serving engine maps no NCCL shared memory"
    );

    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert!(status.success(), "the engine exited with {status}");

    let left: Vec<&PathBuf> = shared.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the engine's close left NCCL's shared memory {left:?}"
    );
}

/// The files of NCCL's host shared memory (`/dev/shm/nccl-*`) that exist now, linked.
fn nccl_files() -> std::collections::BTreeSet<PathBuf> {
    std::fs::read_dir("/dev/shm")
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.to_string_lossy().starts_with("/dev/shm/nccl-"))
        .collect()
}

/// The files of NCCL's host shared memory that any process of the host maps now, of every
/// process this user may read the mappings of ([`nccl_shared_memory`]).
fn nccl_files_mapped() -> std::collections::BTreeSet<PathBuf> {
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<u32>().ok())
        .flat_map(|pid| {
            std::fs::read_to_string(format!("/proc/{pid}/maps"))
                .map(|maps| {
                    maps.lines()
                        .filter_map(|line| line.split_whitespace().nth(5))
                        .filter(|path| path.starts_with("/dev/shm/nccl-"))
                        .map(PathBuf::from)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// The files of NCCL's host shared memory (`/dev/shm/nccl-*`) that process `pid` maps: what its
/// communicators' proxies exchange through. NCCL may unlink a segment's file as soon as every
/// local peer mapped it (NCCL 2.30 does so for ranks that are threads of one process), so a
/// mapping counts whether its file is still linked or not; the files still linked are released
/// when NCCL destroys the communicators.
fn nccl_shared_memory(pid: u32) -> std::collections::BTreeSet<PathBuf> {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();

    // A mapping's path is its line's sixth field; an unlinked file's is followed by "(deleted)".
    maps.lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| path.starts_with("/dev/shm/nccl-"))
        .map(PathBuf::from)
        .collect()
}

/// The released FastH3 checkpoint a media launch serves, loaded from its shard headers alone.
fn fast_h3() -> PathBuf {
    testkit::assets::FAST_H3_8_STEP.snapshot()
}

/// The base MiniMax-H3 release, loaded from its shard headers alone: its dense denoiser takes an
/// eight-way Ulysses split of the shortest timeline, which the sparse attention of the FastH3
/// exports refuses in the profile run, as it composes rows in blocks the split does not leave
/// whole.
fn minimax_h3() -> PathBuf {
    testkit::assets::MINIMAX_H3.snapshot()
}

/// A media deployment of two hosts: a two-host layout of `testkit::layouts`, whose leader is the
/// host it is given, and the checkpoint it places.
type Deployment = (fn(&str) -> Vec<WorkerGroupConfig>, PathBuf);

/// The launch of the main process of host `host` in an epoch that serves `checkpoint` as
/// `layout`, a two-host layout of `testkit::layouts`, places it on hosts `host-0` and `host-1`,
/// four devices each. The meta device, one scheduler, square videos of the shortest timeline and
/// prompts of up to 256 tokens; engine 1 (the scheduler node, `host-0`) or 2 (its peer,
/// `host-1`), each serving from the first rank its host holds. Both hosts are this one, each
/// process with sockets of its own in `directory` and a Storage Server of its own.
fn media_two_host_launch(
    directory: &Path,
    (layout, checkpoint): Deployment,
    host: &str,
    world: World,
) -> EngineArgs {
    let mut launch = launch(directory);
    let groups = layout("host-0");
    let hosts: Vec<&str> = groups
        .iter()
        .flat_map(|group| &group.ranks)
        .map(|rank| rank.host.as_str())
        .collect();
    launch.world_size = u32::try_from(hosts.len()).unwrap();
    launch.rank = u32::try_from(hosts.iter().position(|held| *held == host).unwrap()).unwrap();

    let config = &mut launch.engine_config;
    config.model.model = checkpoint.to_string_lossy().into_owned();
    config.model.max_model_len = 256;
    config.package = Some(std::sync::Arc::new(testkit::layouts::package()));
    config.parallel.engine_host = "host-0".to_owned();
    config.parallel.worker_groups = groups;
    config.video = proto::config::VideoConfig {
        max_seconds: Some(4.0),
        sizes: Some(vec!["768x768".to_owned()]),
        ..proto::config::VideoConfig::default()
    };

    let scheduler_node = host == "host-0";
    launch.engine = if scheduler_node { 1 } else { 2 };
    launch.scheduler_node = scheduler_node;
    launch.host = host.to_owned();
    launch.devices = vec![0, 1, 2, 3];
    launch.world = Some(world);
    launch
}

/// Starts an epoch of two processes of this host standing for hosts `host-0` and `host-1` that
/// serves `deployment`, a two-host layout of `testkit::layouts` and the checkpoint it places,
/// the scheduler node serving from rank 0 and its peer from `peer_rank`, the first rank of
/// `host-1`; reads both to `Serving`, each holding its session on its own host's Storage Server,
/// and shuts the epoch down in order.
fn media_epoch_serves_and_shuts_down(deployment: Deployment, peer_rank: u32) {
    let directory = tempfile::tempdir().unwrap();
    let (here, there) = (directory.path().join("a"), directory.path().join("b"));
    std::fs::create_dir_all(&here).unwrap();
    std::fs::create_dir_all(&there).unwrap();
    let (storage_a, storage_b) = (StorageServer::start(), StorageServer::start());

    let reserved = Reserved::new();
    let inherited = reserved.inherited();
    let world = reserved.world(Some(inherited));
    let head = media_two_host_launch(&here, deployment.clone(), "host-0", world);
    let world = reserved.world(None);
    let peer = media_two_host_launch(&there, deployment, "host-1", world);
    assert_eq!((head.rank, peer.rank), (0, peer_rank));

    let mut a = started(&here, &head, &storage_a, &reserved.descriptors());
    let mut b = started(&there, &peer, &storage_b, &[]);
    both_serve(&mut a, &mut b);
    assert!(holds_session(&storage_a, head.epoch, head.engine, a.token));
    assert!(holds_session(&storage_b, peer.epoch, peer.engine, b.token));

    let storage = [(&storage_a, head.engine), (&storage_b, peer.engine)];
    both_shut_down(&mut a, &mut b, storage, head.epoch);
}

/// A media epoch whose two replicas each lie on one of two hosts, as
/// `testkit::layouts::fasth3_ulysses4x2_two_host` places them, forms no block's group across its
/// two processes: the scheduler node and its peer each start their own host's ranks, and both
/// serve.
#[test]
#[ignore = "[hw:checkpoint] reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_media_epoch_whose_replicas_lie_on_two_hosts_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down((testkit::layouts::fasth3_ulysses4x2_two_host, fast_h3()), 4);
}

/// A media epoch whose one Ulysses8 replica spans two hosts, as
/// `testkit::layouts::ulysses8_two_host` places it, forms its denoiser's and its text encoder's
/// groups across its processes: the scheduler node, which holds ranks 0 to 3 of the `model`
/// group, and its peer, which holds ranks 4 to 7, both start and serve.
#[test]
#[ignore = "[hw:checkpoint] reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn a_media_epoch_whose_replica_spans_two_hosts_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down((testkit::layouts::ulysses8_two_host, minimax_h3()), 4);
}

/// The two-host reference deployment, `testkit::layouts::ulysses8_reference_two_host`,
/// whose text encoder lies on `host-0`'s four devices: both processes start and serve.
#[test]
#[ignore = "[hw:checkpoint] reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn the_two_host_reference_epoch_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down(
        (testkit::layouts::ulysses8_reference_two_host, minimax_h3()),
        4,
    );
}

/// The launch of the main process of epoch `epoch`, engine `epoch`, serving the released
/// Qwen3-30B-A3B at tensor degree `devices.len()`, rank `i` on GPU `devices[i]`; its daemon's
/// sockets are in `directory`.
fn released_on_gpus(directory: &Path, epoch: u64, devices: &[u32]) -> EngineArgs {
    let mut launch = testkit::serving::launch();
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    launch.epoch = epoch;
    launch.engine = epoch;
    launch.scheduler_node = true;
    launch.requests = format!("unix:{}", directory.join("requests.sock").display());
    launch.processes = format!("unix:{}", directory.join("processes.sock").display());
    launch.devices = devices.to_vec();
    // These tests verify zero-checkpoint weight derivation across three GPUs without serving
    // requests; the default 2x host KV tier across three large-memory GPUs reserves >800 GiB of
    // host RAM unnecessarily.
    launch.engine_config.kv_cache.host_tier = false;
    let ranks = devices.len();
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(ranks).unwrap();
    let mut group = WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        ranks,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, ranks),
    );
    for (rank, device) in group.ranks.iter_mut().zip(devices) {
        rank.device = proto::config::RankDevice::cuda(*device);
    }
    parallel.worker_groups = vec![group];
    launch
}

/// Waits until the engine on `requests` reports `EngineState::Serving`.
fn wait_serving(requests: &mut Connection) {
    until(requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
}

/// Asserts that `ranks` ranks of the engine on `requests` report zero checkpoint bytes read, zero
/// publications from reads, and nonzero derived bytes.
fn assert_zero_checkpoint_derivation(requests: &mut Connection, ranks: usize) {
    let loads = until(requests, LONG, |kind| match kind {
        from_engine::Kind::Metrics(metrics) if metrics.weights.len() == ranks => {
            Some(metrics.weights)
        }
        _ => None,
    });
    for load in &loads {
        assert_eq!(
            (load.checkpoint_bytes, load.published),
            (0, 0),
            "rank {} on GPU {} read from the checkpoint",
            load.rank,
            load.device
        );
        assert!(
            load.derived_bytes > 0,
            "rank {} on GPU {} derived nothing",
            load.rank,
            load.device
        );
    }
}

/// An engine of a later epoch at another tensor degree takes every weight from the copies the
/// serving epoch retains on the host's GPUs: epoch 1 serves the released Qwen3-30B-A3B at tensor
/// degree 1 on GPU 0 and is committed; epoch 2 starts beside it at tensor degree 2 on GPUs 1 and
/// 2, its Storage Server copying between the GPUs by the host's measured calibration, and the
/// metrics of its main process state, for each rank, that its load read nothing from the
/// checkpoint and published nothing from reads, every byte derived on its GPU from epoch 1's
/// (`docs/architecture.md`, Copy manifests).
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0, 1 and 2 and the released Qwen3-30B-A3B"]
fn an_epoch_of_another_tensor_degree_reads_no_weight_from_the_checkpoint() {
    // The host's calibration, measured as an operator measures it for
    // `storage_config.transfer_calibration`.
    let calibrated = tempfile::tempdir().unwrap();
    let calibration = calibrated.path().join("transfer.json");
    let measured = Command::new(env!("CARGO_BIN_EXE_hlse"))
        .args(["storage-server", "calibrate", "--output"])
        .arg(&calibration)
        .status()
        .unwrap();
    assert!(measured.success(), "the calibration ended with {measured}");
    let storage = StorageServer::with_calibrated_transfer_server(transfer_program(), &calibration);

    let first_directory = tempfile::tempdir().unwrap();
    let first_launch = released_on_gpus(first_directory.path(), 1, &[0]);
    let Daemon {
        engine: _first,
        requests: mut first_requests,
        processes: _first_processes,
        _claim: mut claim_client,
        token: _,
    } = started(first_directory.path(), &first_launch, &storage, &[]);
    wait_serving(&mut first_requests);
    // Committed, its weights are every later epoch's to read, as the daemon publishes the epoch
    // an update commits.
    claim_client.publish(vec![1]).unwrap();

    let second_directory = tempfile::tempdir().unwrap();
    let second_launch = released_on_gpus(second_directory.path(), 2, &[1, 2]);
    let Daemon {
        engine: _second,
        requests: mut second_requests,
        processes: _second_processes,
        _claim: _held,
        token: _,
    } = started_under(
        second_directory.path(),
        &second_launch,
        &storage,
        &[],
        claim_client,
    );
    wait_serving(&mut second_requests);
    assert_zero_checkpoint_derivation(&mut second_requests, 2);
}

/// An engine starting on a host whose own Storage Server holds no weights derives every weight
/// (including layout-converted expert stacks) from a peer host's Storage Server listed in
/// `weight_peers`, reading zero checkpoint bytes. Two Storage Servers on one machine stand for
/// two hosts: epoch 1 serves Qwen3-30B-A3B at TP1 on GPU 0 on the source server, and epoch 2
/// starts at TP2 on GPUs 1 and 2 on the target server with the source server's TCP endpoint in
/// `weight_peers`.
#[test]
#[ignore = "[hw:gpu4] needs GPUs 0, 1 and 2, fabric/RDMA and the released Qwen3-30B-A3B"]
fn an_epoch_on_another_host_reads_no_weight_from_the_checkpoint() {
    let calibrated = tempfile::tempdir().unwrap();
    let calibration = calibrated.path().join("transfer.json");
    let measured = Command::new(env!("CARGO_BIN_EXE_hlse"))
        .args([
            "storage-server",
            "calibrate",
            "--fabric",
            "--reads",
            "--output",
        ])
        .arg(&calibration)
        .status()
        .unwrap();
    assert!(measured.success(), "the calibration ended with {measured}");

    let source_storage =
        StorageServer::with_peer_calibrated_transfer_server(transfer_program(), &calibration);
    let target_storage =
        StorageServer::with_peer_calibrated_transfer_server(transfer_program(), &calibration);
    let source_endpoint = source_storage.peer_endpoint().unwrap().to_owned();
    let secret = storage::protocol::PeerSecret([0x5a; 32]);

    // Source host: claim, admit peers, start epoch 1 (TP1 on GPU 0), publish.
    let first_directory = tempfile::tempdir().unwrap();
    let first_launch = released_on_gpus(first_directory.path(), 1, &[0]);
    let mut source_claim =
        storage::ClaimClient::connect(&source_storage.socket, DEPLOYMENT).unwrap();
    source_claim
        .claim(storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    source_claim.admit_peers(secret).unwrap();
    let Daemon {
        engine: _first,
        requests: mut first_requests,
        processes: _first_processes,
        _claim: mut source_claim,
        token: _,
    } = started_under(
        first_directory.path(),
        &first_launch,
        &source_storage,
        &[],
        source_claim,
    );
    wait_serving(&mut first_requests);
    source_claim.publish(vec![1]).unwrap();

    // Target host: empty Storage Server, admit the same peer secret, start epoch 2 (TP2 on
    // GPUs 1 and 2) with `source_endpoint` in `weight_peers`.
    let second_directory = tempfile::tempdir().unwrap();
    let mut second_launch = released_on_gpus(second_directory.path(), 2, &[1, 2]);
    second_launch.weight_peers = vec![source_endpoint];
    let mut target_claim =
        storage::ClaimClient::connect(&target_storage.socket, DEPLOYMENT).unwrap();
    target_claim
        .claim(storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    target_claim.admit_peers(secret).unwrap();
    let Daemon {
        engine: _second,
        requests: mut second_requests,
        processes: _second_processes,
        _claim: _target_claim,
        token: _,
    } = started_under(
        second_directory.path(),
        &second_launch,
        &target_storage,
        &[],
        target_claim,
    );
    wait_serving(&mut second_requests);
    assert_zero_checkpoint_derivation(&mut second_requests, 2);
}
