//! Transfers from another host: the destination host's Transfer Server has
//! the source host's Storage Server expose the source regions, and READs
//! them through NIXL.
//!
//! Two Storage Servers of this host stand for two hosts: each runs on a
//! thread of the test process with a socket and a TCP endpoint of its own,
//! and its own Transfer Server (the real one, run from the tests' helper
//! executable), with its own NIXL agent. The servers reach each other only by
//! their endpoints, as hosts do.
//!
//! The failure test needs no GPU and no NIXL: every failure happens before
//! a READ. The READ tests need a CUDA device, a usable RDMA port and the NIXL
//! package (`docs/configuration.md`, `storage_config`): their Transfer
//! Servers copy on this process's GPUs, calibrated with READs from another
//! host, and their agents take RDMA
//! alone (`nixl_transports = "rdma"`: `rc` between processes, `cuda_copy`
//! within one), so the bytes cross the network adapter as they do between
//! hosts, not CUDA IPC or shared memory. Run them with
//! `cargo test -p storage-server --test it remote -- --ignored`.

use std::os::fd::AsFd;
use std::path::Path;

use ::storage::protocol::{ErrorKind, Priority, TaskFailure, TaskStatus};
use ::storage::settings::Transports;
use ::storage::{Claimant, Client, Role, Sharing};
use storage_server::Children;

use crate::server::PutWhole as _;
use crate::server::{Running, helper, host, key, memfd, peer_head, scope, tensor, worker};
use crate::transfer::{
    Gpus, Paths, calibration, end_of, pattern, read, remote_region, remote_region_over, serving,
    span, tensor_region, transfer_pid,
};

/// A server whose Transfer Server copies on this process's GPUs, calibrated with NIXL READs from
/// another host (`--reads`, no NVLink fabric bypass), and READs from another server through the
/// RDMA network adapters only (`Transports::Rdma`).
fn rdma_host() -> Running {
    host_with_transports(
        Paths {
            gpus: true,
            reads: true,
            fabric: false,
            mooncake: false,
        },
        Transports::Rdma,
    )
}

/// A server whose Transfer Server copies on this process's GPUs under the default
/// `Transports::Selected` policy, calibrated with both NIXL READs and NVLink fabric copies
/// (`--reads --fabric`), as a production multi-host server on fabric-capable GPUs starts.
fn fabric_host() -> Running {
    host_with_transports(
        Paths {
            gpus: true,
            reads: true,
            fabric: true,
            mooncake: false,
        },
        Transports::Selected,
    )
}

fn host_with_transports(paths: Paths, nixl_transports: Transports) -> Running {
    let settings = ::storage::ServerSettings {
        nixl_transports,
        ..::storage::ServerSettings::default()
    };
    let options =
        storage_server::transfer::Options::of(&settings, crate::server::NODE, calibration(paths));
    let server = Running::with_children(Some(Children {
        program: helper(),
        node: crate::server::NODE.to_owned(),
        connector: None,
        transfer: options,
    }));
    transfer_pid(&server.socket, None);
    server
}

/// The endpoint other hosts reach the server on `socket` at.
fn endpoint(socket: &Path) -> String {
    let mut operator = Client::connect(socket, Role::Operator).unwrap();
    match operator.status().unwrap().endpoints.peer {
        Some(peer) => peer.to_string(),
        None => panic!("the server names no endpoint"),
    }
}

/// The first byte at which `actual` differs from `expected`.
fn first_difference(actual: &[u8], expected: &[u8]) -> Option<usize> {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected)
}

#[test]
fn a_read_from_another_host_fails_when_that_host_cannot_expose_its_source() {
    let destination_host = serving(Gpus::Hidden);
    let mut head = peer_head(&destination_host.socket);
    let claim = head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = worker(&destination_host.socket, scope("text", 0), 1, claim);
    let destination = memfd(&[0; 64]);
    let destination = worker
        .put_whole(
            vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
            &[(host(64), destination.as_fd())],
        )
        .unwrap()
        .remove(0);

    // A host nothing listens on: the test holds the endpoint's socket bound, not listening, so
    // no other process takes the port and every connection to it is refused.
    let unbound = rustix::net::socket(
        rustix::net::AddressFamily::INET,
        rustix::net::SocketType::STREAM,
        None,
    )
    .unwrap();
    let loopback = std::net::SocketAddr::from(([127, 0, 0, 1], 0));
    rustix::net::bind(&unbound, &loopback).unwrap();
    let bound: rustix::net::SocketAddrAny = rustix::net::getsockname(&unbound).unwrap();
    let unreachable = std::net::SocketAddr::try_from(bound).unwrap().to_string();
    // A host that holds the source, whose server runs no Transfer Server.
    let bare = Running::with_children(None);
    let mut bare_head = crate::server::peer_head(&bare.socket);
    let bare_claim = bare_head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut bare_worker = crate::server::worker(&bare.socket, scope("text", 0), 1, bare_claim);
    let source = memfd(&pattern(64, 1));
    bare_worker
        .put_whole(
            vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
            &[(host(64), source.as_fd())],
        )
        .unwrap();
    // A host whose Transfer Server runs, holding no such tensor.
    let empty = serving(Gpus::Hidden);
    peer_head(&empty.socket)
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();

    let cases = [
        (unreachable, TaskFailure::Unreachable),
        (
            endpoint(&bare.socket),
            TaskFailure::Refused {
                kind: ErrorKind::Unavailable,
            },
        ),
        (
            endpoint(&empty.socket),
            TaskFailure::Refused {
                kind: ErrorKind::Invalid,
            },
        ),
    ];
    for (source_host, reason) in cases {
        let task = worker
            .copy(
                vec![span(
                    remote_region(&source_host, tensor_region(1)),
                    0,
                    tensor_region(2),
                    0,
                    16,
                )],
                Priority::Background,
                1,
            )
            .unwrap();
        match end_of(&mut worker, task) {
            (0, TaskStatus::Failed { failure, message }) => {
                assert_eq!(failure, reason, "{message}");
                assert!(message.contains(&source_host), "{message}");
            }
            other => panic!("a read from {source_host} ended {other:?}"),
        }
    }
    assert_eq!(read(&destination, 0, 64), [0; 64]);
}

/// Cross-host transfers are read-only pulls into this host's storage: submitting a span whose
/// destination names another host's region is refused immediately with `ErrorKind::Invalid` for
/// every transport, leaves the remote tensor untouched, and creates no transfer task.
#[test]
fn a_span_writing_into_another_host_is_refused() {
    let source_host = serving(Gpus::Hidden);
    let destination_host = serving(Gpus::Hidden);

    let mut source_head = peer_head(&source_host.socket);
    let source_claim = source_head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, source_claim);
    let source_bytes = pattern(64, 23);
    let source_fd = memfd(&source_bytes);
    let _source = source_worker
        .put_whole(
            vec![tensor(key(1), "lent", 0, 0, Sharing::Private)],
            &[(host(64), source_fd.as_fd())],
        )
        .unwrap();

    let mut destination_head = peer_head(&destination_host.socket);
    let destination_claim = destination_head
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut destination_worker = worker(
        &destination_host.socket,
        scope("text", 0),
        1,
        destination_claim,
    );
    let before = pattern(64, 21);
    let destination_fd = memfd(&before);
    let _destination = destination_worker
        .put_whole(
            vec![tensor(key(3), "imported", 0, 0, Sharing::Private)],
            &[(host(64), destination_fd.as_fd())],
        )
        .unwrap();

    let remote_destination = endpoint(&destination_host.socket);
    for transport in [hlse::kv::Transport::Nixl, hlse::kv::Transport::Mooncake] {
        let error = source_worker
            .copy(
                vec![span(
                    tensor_region(1),
                    0,
                    remote_region_over(&remote_destination, tensor_region(3), transport),
                    0,
                    32,
                )],
                Priority::Promotion,
                1,
            )
            .expect_err("writing into another host's region must be refused");
        assert!(
            matches!(
                &error,
                ::storage::Error::Server {
                    kind: ErrorKind::Invalid,
                    message,
                } if message.contains("destination lies in this host's storage")
            ),
            "unexpected error for {transport:?}: {error:?}"
        );
    }

    assert_eq!(read(&destination_fd, 0, 64), before);
    assert!(
        source_head
            .list()
            .unwrap()
            .transfer
            .unwrap()
            .tasks
            .is_empty()
    );
}

/// A worker reads the shared tensors and weights manifests another host retains for its
/// deployment through its own Storage Server, which relays the request as a proven peer;
/// private tensors and other deployments' tensors and manifests are excluded. An operator of
/// that host reads them alike.
#[test]
fn a_worker_reads_another_hosts_retained_weights_and_manifests_through_its_server() {
    use ::storage::{Scope, WeightsManifest};

    let source_host = Running::with_children(None);
    let destination_host = Running::with_children(None);

    // Source host: deployment `test` retains one shared weight, one weights manifest, and one
    // private tensor; deployment `other` retains its own shared weight and manifest.
    let mut source_head = peer_head(&source_host.socket);
    let source_claim = source_head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut source_worker =
        crate::server::epoch_worker(&source_host.socket, scope("text", 0), 1, source_claim);

    let weight_bytes = pattern(64, 7);
    let manifest_text = r#"{"version":8,"fingerprints":{"w":"aa"},"storages":[]}"#;
    let cache_bytes = pattern(64, 9);
    let _weight = source_worker
        .put_whole(
            vec![tensor(key(1), "weight-0", 0, 0, Sharing::Shared)],
            &[(
                host(weight_bytes.len() as u64),
                memfd(&weight_bytes).as_fd(),
            )],
        )
        .unwrap();
    let _manifest = source_worker
        .put_whole(
            vec![tensor(
                key(2),
                ::storage::manifest::weights::NAME,
                0,
                0,
                Sharing::Shared,
            )],
            &[(
                host(manifest_text.len() as u64),
                memfd(manifest_text.as_bytes()).as_fd(),
            )],
        )
        .unwrap();
    let _private = source_worker
        .put_whole(
            vec![tensor(key(3), "kv-cache", 0, 0, Sharing::Private)],
            &[(host(cache_bytes.len() as u64), memfd(&cache_bytes).as_fd())],
        )
        .unwrap();

    // Another deployment on the same source host.
    let other_scope = Scope {
        deployment: "other".to_owned(),
        group: "text".to_owned(),
        rank: 0,
    };
    let mut other_head = Client::connect(
        &source_host.socket,
        Role::Head {
            deployment: "other".to_owned(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let other_claim = other_head
        .claim(Claimant::Head, 1, vec![other_scope.clone()], Vec::new())
        .unwrap();
    other_head
        .admit_peers(::storage::protocol::PeerSecret([0x77; 32]))
        .unwrap();
    let mut other_worker = Client::connect(
        &source_host.socket,
        Role::Worker {
            scope: other_scope,
            generation: 1,
            claim: other_claim,
            epoch: 1,
        },
    )
    .unwrap();
    let other_manifest = r#"{"version":8,"fingerprints":{"o":"bb"},"storages":[]}"#;
    let _other_weight = other_worker
        .put_whole(
            vec![tensor(key(4), "other-weight", 0, 0, Sharing::Shared)],
            &[(host(32), memfd(&[1; 32]).as_fd())],
        )
        .unwrap();
    let _other_manifest = other_worker
        .put_whole(
            vec![tensor(
                key(5),
                ::storage::manifest::weights::NAME,
                0,
                0,
                Sharing::Shared,
            )],
            &[(
                host(other_manifest.len() as u64),
                memfd(other_manifest.as_bytes()).as_fd(),
            )],
        )
        .unwrap();

    // Destination host: deployment `test` asks its own Storage Server for `source_host`'s weights.
    let mut dest_head = peer_head(&destination_host.socket);
    let dest_claim = dest_head
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut dest_worker =
        crate::server::epoch_worker(&destination_host.socket, scope("text", 0), 2, dest_claim);

    let weights = dest_worker
        .peer_weights(endpoint(&source_host.socket))
        .unwrap();
    let keys: Vec<_> = weights.tensors.iter().map(|t| t.key).collect();
    assert_eq!(
        keys.len(),
        2,
        "expected only shared tensors of model: {keys:?}"
    );
    assert!(keys.contains(&key(1)), "missing weight: {keys:?}");
    assert!(keys.contains(&key(2)), "missing manifest: {keys:?}");
    assert_eq!(
        weights.manifests,
        vec![WeightsManifest {
            key: key(2),
            text: manifest_text.to_owned(),
        }]
    );

    // An operator's client of the source host, holding no claim, reads the same.
    let mut operator = Client::connect(&source_host.socket, Role::Operator).unwrap();
    let local = operator.weights(scope("text", 0).deployment).unwrap();
    assert_eq!(local, weights);
}

/// Reading another host's retained weights is refused without a peer secret, with a mismatched
/// peer secret, for an unreachable endpoint, or when a peer asks for another deployment.
#[test]
fn reading_another_hosts_weights_is_refused_without_admission_or_for_another_deployment() {
    let source_host = Running::with_children(None);
    let mut source_head = peer_head(&source_host.socket);
    source_head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();

    // Local server with no peer secret stated for `test`.
    let unadmitted_host = Running::with_children(None);
    let mut unadmitted_head = crate::server::head(&unadmitted_host.socket);
    let claim = unadmitted_head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut unadmitted_worker =
        crate::server::epoch_worker(&unadmitted_host.socket, scope("text", 0), 1, claim);
    let error = unadmitted_worker
        .peer_weights(endpoint(&source_host.socket))
        .unwrap_err();
    assert!(
        matches!(
            error,
            ::storage::Error::Server {
                kind: ErrorKind::Invalid,
                ..
            }
        ),
        "expected Invalid without peer secret, got {error:?}"
    );

    // Local server with a mismatched peer secret.
    unadmitted_head
        .admit_peers(::storage::protocol::PeerSecret([0x11; 32]))
        .unwrap();
    let error = unadmitted_worker
        .peer_weights(endpoint(&source_host.socket))
        .unwrap_err();
    assert!(
        matches!(
            error,
            ::storage::Error::Server {
                kind: ErrorKind::Invalid,
                ..
            }
        ),
        "expected Invalid with wrong peer secret, got {error:?}"
    );

    // Unreachable endpoint (bound socket not listening).
    let unbound = rustix::net::socket(
        rustix::net::AddressFamily::INET,
        rustix::net::SocketType::STREAM,
        None,
    )
    .unwrap();
    let loopback = std::net::SocketAddr::from(([127, 0, 0, 1], 0));
    rustix::net::bind(&unbound, &loopback).unwrap();
    let bound: rustix::net::SocketAddrAny = rustix::net::getsockname(&unbound).unwrap();
    let unreachable = std::net::SocketAddr::try_from(bound).unwrap().to_string();
    let error = unadmitted_worker.peer_weights(unreachable).unwrap_err();
    assert!(
        matches!(
            error,
            ::storage::Error::Server {
                kind: ErrorKind::Unavailable,
                ..
            }
        ),
        "expected Unavailable for unreachable peer, got {error:?}"
    );

    // Direct peer connection for `model` asking `source_host` for `other`.
    let mut peer = Client::connect_peer(
        &endpoint(&source_host.socket),
        "model",
        &crate::server::PEER_SECRET,
    )
    .unwrap();
    let error = peer.weights("other".to_owned()).unwrap_err();
    assert!(
        matches!(
            error,
            ::storage::Error::Server {
                kind: ErrorKind::Invalid,
                ..
            }
        ),
        "expected Invalid for foreign deployment, got {error:?}"
    );
}

/// READs between two hosts' GPUs and from host storage: the GPU tests.
mod device {
    use std::time::Instant;

    use ::storage::protocol::{
        Extent, FabricExport, Link, LinkEnd, Priority, Region, Span, TaskFailure, TaskStatus,
    };
    use ::storage::{Claimant, Client, Location, Sharing};
    use platform::{
        Background, DeviceAllocation, DeviceId, HandleType, PeerMapping, ShareableHandle,
    };

    use super::{endpoint, fabric_host, first_difference, rdma_host};
    use crate::server::{
        PEER_SECRET, Running, epoch_worker, helper, host, key, peer_head, scope, tensor, worker,
    };
    use crate::transfer::device::{device_bytes, gpus, mapped, publish_device_whole, record};
    use crate::transfer::{end_of, pattern, remote_region, span, tensor_region, transfer_pid};

    /// The bytes each span of the READ test moves: many chunks of a READ.
    const BYTES: usize = 256 << 20;

    /// The fabric export the server at `endpoint` names for its exposure of the first `bytes`
    /// of `region` to another host of the deployment, which the exposure ends after.
    fn exposed_fabric(endpoint: &str, region: Region, bytes: u64) -> Option<FabricExport> {
        let mut peer = Client::connect_peer(endpoint, "model", &PEER_SECRET).unwrap();
        let (exposure, _, registered) = peer
            .expose(
                "model".into(),
                vec![Extent {
                    region,
                    offset: 0,
                    bytes,
                }],
                hlse::kv::Transport::Nixl,
            )
            .unwrap();
        peer.unexpose(exposure).unwrap();
        registered[0].fabric
    }

    /// The links from another host the server of `head` lists, which only a READ reports: a copy
    /// over the fabric reports the source's GPU as a GPU of the fabric.
    fn remote_links(head: &mut Client) -> usize {
        head.list()
            .unwrap()
            .transfer
            .unwrap()
            .bandwidths
            .links
            .iter()
            .filter(|measured| matches!(measured.link.source, LinkEnd::Remote { .. }))
            .count()
    }

    /// The bytes of the device storage `handle` names, `bytes` long, imported on `device` by
    /// this process as a process of another host of the fabric imports it; or why the import
    /// failed.
    fn fabric_bytes(
        background: &Background,
        device: DeviceId,
        handle: [u8; 64],
        bytes: usize,
    ) -> Result<Vec<u8>, String> {
        PeerMapping::import(background, device, &ShareableHandle::Fabric(handle), bytes)
            .map(|mapping| device_bytes(background, &mapping))
            .map_err(|error| error.to_string())
    }

    /// A peer's staging on a GPU counts in every quota of the GPU while the peer stays
    /// connected, at the bytes of the staging's chunks, beside the Transfer Server's context,
    /// which the staging's hold keeps: an exposure's end leaves both, and the end of the peer's
    /// connection ends both.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device, a usable RDMA port and NIXL"]
    fn a_peer_s_staging_counts_in_the_gpu_s_quotas_while_the_peer_is_connected() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let host = rdma_host();
            let [gpu] = gpus::<1>();
            let uuid = gpu.uuid().unwrap().0;
            let granularity = DeviceAllocation::granularity(background, gpu).unwrap();

            let mut head = peer_head(&host.socket);
            let claim = head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&host.socket, scope("text", 0), 1, claim);
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weights", 0, 0, Sharing::Private)],
                &[(record(gpu, granularity), &pattern(granularity, 7))],
            );
            // The Transfer Server's reservation of `tag` in the deployment's quota of the GPU.
            let reserved = |head: &mut Client, tag: ::storage::StorageTag| -> u64 {
                head.usage(vec![uuid])
                    .unwrap()
                    .quotas
                    .iter()
                    .flat_map(|quota| &quota.reservations)
                    .filter(|entry| entry.tag == tag && entry.scope.is_none())
                    .map(|entry| entry.bytes)
                    .sum()
            };
            assert_eq!(reserved(&mut head, ::storage::StorageTag::Staging), 0);

            let endpoint = endpoint(&host.socket);
            let mut peer = Client::connect_peer(&endpoint, "model", &PEER_SECRET).unwrap();
            let (exposure, _, _) = peer
                .expose(
                    "model".into(),
                    vec![Extent {
                        region: tensor_region(1),
                        offset: 0,
                        bytes: granularity as u64,
                    }],
                    hlse::kv::Transport::Nixl,
                )
                .unwrap();
            // The staging's chunk is reserved in the GPU's quota while the exposure is live, and
            // released immediately back to 0 once the exposure ends even while the peer connection
            // stays open.
            let staged = reserved(&mut head, ::storage::StorageTag::Staging);
            assert!(
                staged >= granularity as u64,
                "the quota reserves {staged} bytes of the peer's staging"
            );
            assert!(reserved(&mut head, ::storage::StorageTag::TransferContext) > 0);
            peer.unexpose(exposure).unwrap();

            let deadline = Instant::now() + std::time::Duration::from_secs(30);
            while reserved(&mut head, ::storage::StorageTag::Staging) > 0 {
                assert!(
                    Instant::now() < deadline,
                    "the quota still reserves the peer's staging after unexpose"
                );
                std::thread::sleep(std::time::Duration::from_millis(50));
            }

            // A second live exposure whose peer disconnects without unexposing also releases its
            // staging back to 0, and once the source worker and its live device storage retire,
            // the GPU context is released as well.
            let (_, _, _) = peer
                .expose(
                    "model".into(),
                    vec![Extent {
                        region: tensor_region(1),
                        offset: 0,
                        bytes: granularity as u64,
                    }],
                    hlse::kv::Transport::Nixl,
                )
                .unwrap();
            assert!(reserved(&mut head, ::storage::StorageTag::Staging) >= granularity as u64);
            drop(peer);
            let mut source = Some((_source, source_worker));
            let deadline = Instant::now() + std::time::Duration::from_secs(30);
            while reserved(&mut head, ::storage::StorageTag::Staging) > 0
                || reserved(&mut head, ::storage::StorageTag::TransferContext) > 0
            {
                if reserved(&mut head, ::storage::StorageTag::Staging) == 0
                    && let Some((storage, worker)) = source.take()
                {
                    drop(storage);
                    drop(worker);
                    head.unclaim(0, vec![scope("text", 0)]).unwrap();
                    continue;
                }
                assert!(
                    Instant::now() < deadline,
                    "the quota still reserves the peer's staging or the context after retirement"
                );
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });
    }

    /// A server whose settings name no transfer calibration and that keeps no record of the
    /// host measures the host when it starts, with bounded copies whatever holds its GPUs: its
    /// Transfer Server, the allocator of its device storage, lists the context and the links it
    /// measured on the GPU, and a worker's device allocation holds what the worker writes. Its
    /// deployment spans one host, so its calibration times no READ from another host: such a
    /// READ is refused, naming the path, and writes nothing. A server of a deployment over two
    /// hosts times the READs into the GPU and host storage at its start, and lists their rates.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device, a usable RDMA port and NIXL"]
    fn a_server_naming_no_calibration_measures_the_paths_its_deployment_copies_over() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = rdma_host();
            // The server's children as `serve` makes them from settings that name no calibration.
            let settings = ::storage::Settings::default();
            assert_eq!(settings.server.transfer_calibration, None);
            let destination_host = Running::with_children(Some(
                storage_server::Children::of(helper(), crate::server::NODE, &settings, None, None)
                    .unwrap(),
            ));
            let [gpu] = gpus::<1>();
            let uuid = gpu.uuid().unwrap().0;
            let within = ::storage::protocol::LinkEnd::Device { gpu: uuid };
            let listed = |socket: &std::path::Path| {
                let mut head = peer_head(socket);
                let deadline = Instant::now() + std::time::Duration::from_secs(60);
                loop {
                    if let Some(transfer) = head.list().unwrap().transfer
                        && transfer.contexts.iter().any(|context| context.gpu == uuid)
                    {
                        return transfer;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "no Transfer Server listed a context on {gpu}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            };

            // Its Transfer Server lists the context it measured on the GPU, the GPU's measured
            // links to itself and to and from host storage, and no READ.
            let transfer = listed(&destination_host.socket);
            assert!(
                transfer.contexts.iter().all(|context| context.bytes > 0),
                "{:?}",
                transfer.contexts
            );
            for (source, destination) in [
                (within.clone(), within.clone()),
                (::storage::protocol::LinkEnd::Host, within.clone()),
                (within.clone(), ::storage::protocol::LinkEnd::Host),
            ] {
                assert!(
                    transfer
                        .bandwidths
                        .links
                        .iter()
                        .any(|listed| listed.link.source == source
                            && listed.link.destination == destination
                            && listed.bytes_per_second > 0),
                    "{:?}",
                    transfer.bandwidths.links
                );
            }
            assert!(
                transfer.bandwidths.reads.is_empty(),
                "{:?}",
                transfer.bandwidths.reads
            );

            // A server of a deployment over two hosts times the READs into the GPU and host
            // storage.
            let mut spanning = ::storage::Settings::default();
            spanning.server.peer_hosts = 1;
            let reading = Running::with_children(Some(
                storage_server::Children::of(helper(), crate::server::NODE, &spanning, None, None)
                    .unwrap(),
            ));
            let reads = listed(&reading.socket).bandwidths.reads;
            for end in [within.clone(), ::storage::protocol::LinkEnd::Host] {
                assert!(
                    reads
                        .iter()
                        .any(|read| read.destination == end && read.bytes_per_second > 0),
                    "{reads:?}"
                );
            }
            drop(reading);
            let mut destination_head = peer_head(&destination_host.socket);
            let granularity = DeviceAllocation::granularity(background, gpu).unwrap();
            const COPIED: usize = 1 << 20;

            // The source host: an exclusive tensor in device storage.
            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weights", 0, 0, Sharing::Private)],
                &[(record(gpu, granularity), &pattern(granularity, 5))],
            );

            // The host creates its worker's device storage, which holds what the worker wrote into
            // it.
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let written = pattern(granularity, 9);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(3), "cache", 0, 0, Sharing::Private)],
                &[(record(gpu, granularity), &written)],
            );
            let destination = created[0].device();
            assert_eq!(
                first_difference(&device_bytes(background, destination), &written),
                None
            );

            // A READ from the source host fails, naming the path into the GPU, and copies nothing.
            let source = endpoint(&source_host.socket);
            let task = destination_worker
                .copy(
                    vec![span(
                        remote_region(&source, tensor_region(1)),
                        0,
                        tensor_region(3),
                        0,
                        COPIED as u64,
                    )],
                    Priority::Promotion,
                    1,
                )
                .unwrap();
            match end_of(&mut destination_worker, task) {
                (
                    0,
                    TaskStatus::Failed {
                        failure: TaskFailure::Copy,
                        message,
                    },
                ) => assert!(
                    message.contains("calibration states no rate of copies from another host")
                        && message.contains(&platform::DeviceUuid(uuid).to_string()),
                    "the READ failed for another reason: {message}"
                ),
                other => panic!("a READ over no calibrated path ended {other:?}"),
            }
            assert_eq!(
                first_difference(&device_bytes(background, destination), &written),
                None
            );
        });
    }

    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device, a usable RDMA port and NIXL"]
    fn a_read_from_another_host_moves_device_and_host_storage_into_device_storage() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = rdma_host();
            let destination_host = rdma_host();
            // One GPU holds both hosts' storage: the source's on `first`, the destination's on
            // `last`.
            let [first] = gpus::<1>();
            let last = first;
            let granularity = DeviceAllocation::granularity(background, first).unwrap();

            // The source host: read-only weights on the first GPU, 4 KiB into
            // their storage, and an exclusive tensor in host storage.
            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let device_len = BYTES + granularity;
            let device_source = pattern(device_len, 5);
            let host_len = BYTES + 4096;
            let host_source = pattern(host_len, 9);
            let _sources = publish_device_whole(
                background,
                &mut source_worker,
                vec![
                    tensor(key(1), "weights", 0, 4096, Sharing::Shared),
                    tensor(key(2), "offloaded", 1, 0, Sharing::Private),
                ],
                &[
                    (record(first, device_len), &device_source),
                    (host(host_len as u64), &host_source),
                ],
            );

            // The destination host: one exclusive tensor on the last GPU.
            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let destination_len = 2 * BYTES + granularity;
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(3), "cache", 0, 0, Sharing::Private)],
                &[(record(last, destination_len), &vec![0; destination_len])],
            );
            let destination = created[0].device();

            // Offsets are unaligned, and count from each tensor's first byte.
            let source = endpoint(&source_host.socket);
            let device_bytes_read = &device_source[4096 + 13..4096 + 13 + BYTES];
            let host_bytes_read = &host_source[7..7 + BYTES];
            // Reads the device source to `device_at` and the host source to
            // `host_at` of the destination, and checks the whole destination.
            let read = |worker: &mut ::storage::Client, device_at: usize, host_at: usize| {
                let started = Instant::now();
                let task = worker
                    .copy(
                        vec![
                            span(
                                remote_region(&source, tensor_region(1)),
                                13,
                                tensor_region(3),
                                device_at as u64,
                                BYTES as u64,
                            ),
                            span(
                                remote_region(&source, tensor_region(2)),
                                7,
                                tensor_region(3),
                                host_at as u64,
                                BYTES as u64,
                            ),
                        ],
                        Priority::Promotion,
                        1,
                    )
                    .unwrap();
                assert_eq!(
                    end_of(worker, task),
                    (2 * BYTES as u64, TaskStatus::Complete)
                );
                let elapsed = started.elapsed();

                let mut expected = vec![0; destination_len];
                expected[device_at..device_at + BYTES].copy_from_slice(device_bytes_read);
                expected[host_at..host_at + BYTES].copy_from_slice(host_bytes_read);
                assert_eq!(
                    first_difference(&device_bytes(background, destination), &expected),
                    None,
                    "the destination differs from the expected bytes"
                );
                elapsed
            };

            // The first task starts both agents, has the source host register
            // its regions and reports both links; the second finds them
            // registered and swaps the two destinations, so that every byte it
            // writes differs from the first task's.
            let ranges = [64, BYTES + 8192];
            let first_task = read(&mut destination_worker, ranges[0], ranges[1]);
            let second_task = read(&mut destination_worker, ranges[1], ranges[0]);
            for (task, elapsed) in [("first", first_task), ("second", second_task)] {
                eprintln!(
                    "the {task} task read {} MiB from another host in {elapsed:?}: {:.1} GB/s",
                    (2 * BYTES) >> 20,
                    (2 * BYTES) as f64 / elapsed.as_secs_f64() / 1e9
                );
            }

            // The destination host lists both links from the source host, which
            // the READs reported at their calibrated rate.
            let transfer = destination_head.list().unwrap().transfer.unwrap();
            let gpu = |device: DeviceId| device.uuid().unwrap().0;
            for source_storage in [Some(gpu(first)), None] {
                let link = Link {
                    source: LinkEnd::Remote {
                        endpoint: source.clone(),
                        gpu: source_storage,
                    },
                    destination: LinkEnd::Device { gpu: gpu(last) },
                };
                let measured = transfer
                    .bandwidths
                    .links
                    .iter()
                    .find(|measured| measured.link == link)
                    .unwrap_or_else(|| panic!("{link:?} is not listed"));
                assert!(measured.bytes_per_second > 0);
                eprintln!(
                    "{:?} -> {:?}: {:.1} GB/s",
                    link.source,
                    link.destination,
                    measured.bytes_per_second as f64 / 1e9
                );
            }

            // Once the tasks, destination storage, and epoch claim retire, no non-TransferContext
            // usage remains on the destination host's GPUs, so its Transfer Server releases its GPU
            // contexts promptly: NVML lists it on no GPU it used.
            drop(created);
            drop(destination_worker);
            destination_head.unclaim(0, vec![scope("text", 0)]).unwrap();
            let nvml = platform::Nvml::init().unwrap();
            let ended = Instant::now();
            let deadline = ended + std::time::Duration::from_secs(30);
            let pid = transfer_pid(&destination_host.socket, None) as u32;
            for device in [first, last] {
                let uuid = device.uuid().unwrap();
                while nvml.lists_process(uuid, pid).unwrap() {
                    assert!(
                        Instant::now() < deadline,
                        "Transfer Server {pid} still holds a context on {device} {:?} after the \
                         destination storage retired",
                        ended.elapsed()
                    );
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            eprintln!(
                "Transfer Server {pid} left the GPU {:?} after the destination storage retired",
                ended.elapsed()
            );
        });
    }

    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device, a usable RDMA port and NIXL"]
    fn a_source_host_whose_transfer_server_restarted_is_read_again() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = rdma_host();
            let destination_host = rdma_host();
            // One GPU holds both hosts' storage: the source's on `first`, the destination's on
            // `last`.
            let [first] = gpus::<1>();
            let last = first;
            let granularity = DeviceAllocation::granularity(background, first).unwrap();

            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let source_bytes = pattern(granularity, 3);
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
                &[(record(first, granularity), &source_bytes)],
            );

            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
                &[(record(last, 2 * granularity), &[])],
            );
            let destination = created[0].device();

            let source = endpoint(&source_host.socket);
            let read_into = |worker: &mut ::storage::Client, offset: usize| {
                let task = worker
                    .copy(
                        vec![span(
                            remote_region(&source, tensor_region(1)),
                            0,
                            tensor_region(2),
                            offset as u64,
                            granularity as u64,
                        )],
                        Priority::Background,
                        1,
                    )
                    .unwrap();
                end_of(worker, task)
            };
            let complete = (granularity as u64, TaskStatus::Complete);
            assert_eq!(read_into(&mut destination_worker, 0), complete);

            // The source host's Transfer Server ends; its server starts another,
            // whose agent registers the region again when asked.
            {
                let ended = transfer_pid(&source_host.socket, None);
                // SAFETY: SIGKILL to the Transfer Server this test's server
                // started.
                assert_eq!(unsafe { libc::kill(ended, libc::SIGKILL) }, 0);
                transfer_pid(&source_host.socket, Some(ended));
            }
            assert_eq!(read_into(&mut destination_worker, granularity), complete);

            let copied = device_bytes(background, destination);
            assert_eq!(
                first_difference(&copied[..granularity], &source_bytes),
                None
            );
            assert_eq!(
                first_difference(&copied[granularity..], &source_bytes),
                None
            );
        });
    }

    /// The source host's exposure of device storage its server created names the fabric handle
    /// its Transfer Server exported, with the storage's length and the exposed range's offset in
    /// it, and that handle imports on a GPU of the fabric and maps the source's bytes. The
    /// destination copies the source over the NVLink fabric, so no link from the source host is
    /// reported, and it arrives whole. Under memory pressure (`request_reclaim`), the source's
    /// Transfer Server releases its GPU context while keeping the storage's creating handle: NVML
    /// lists it on no GPU, and the handle imports still.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device whose allocations export fabric handles (IMEX), a usable RDMA port and NIXL"]
    fn a_source_is_copied_over_the_fabric_by_the_handle_its_transfer_server_exported() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = fabric_host();
            let destination_host = fabric_host();
            // One GPU holds both hosts' storage: the source's on `first`, the destination's on
            // `last`.
            let [first] = gpus::<1>();
            let last = first;
            assert_eq!(
                HandleType::probe(background, first).unwrap(),
                HandleType::Fabric
            );
            let granularity = DeviceAllocation::granularity(background, first).unwrap();
            // As long as the two 64 MiB chunks a network copy thread times before it reports a link
            // from another host, so a READ of the source would be listed.
            let bytes = (128 << 20) / granularity * granularity;
            // The source's tensor starts this far into its storage, so its copy reads from the
            // exposed range's offset.
            let at = granularity;
            let read_bytes = bytes - at;

            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let source_bytes = pattern(bytes, 11);
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weights", 0, at as u64, Sharing::Shared)],
                &[(record(first, bytes), &source_bytes)],
            );

            let endpoint = endpoint(&source_host.socket);
            let Some(exported) = exposed_fabric(&endpoint, tensor_region(1), read_bytes as u64)
            else {
                panic!("the exposure names no fabric handle");
            };
            assert_eq!((exported.bytes, exported.offset), (bytes as u64, at as u64));
            let handle = exported.handle.0;
            let imported = fabric_bytes(background, last, handle, bytes).unwrap();
            assert_eq!(first_difference(&imported, &source_bytes), None);

            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
                &[(record(last, read_bytes), &[])],
            );
            let destination = created[0].device();

            let task = destination_worker
                .copy(
                    vec![span(
                        remote_region(&endpoint, tensor_region(1)),
                        0,
                        tensor_region(2),
                        0,
                        read_bytes as u64,
                    )],
                    Priority::Background,
                    1,
                )
                .unwrap();
            assert_eq!(
                end_of(&mut destination_worker, task),
                (read_bytes as u64, TaskStatus::Complete)
            );
            assert_eq!(remote_links(&mut destination_head), 0);
            let copied = device_bytes(background, destination);
            assert_eq!(
                first_difference(&copied[..read_bytes], &source_bytes[at..]),
                None
            );

            // The source's Transfer Server keeps the destination's staging, and the GPU it lies on,
            // while the destination's connection to it stays open: the destination host ends. While
            // `_source` remains live on the GPU without pressure, the Transfer Server keeps its
            // context warm; once the destination's peer session closes, explicit memory pressure
            // (`request_reclaim`) releases the GPU context while keeping the storage's creating
            // fabric handle alive.
            drop(created);
            drop(destination_worker);
            drop(destination_head);
            drop(destination_host);
            let nvml = platform::Nvml::init().unwrap();
            let ended = Instant::now();
            let deadline = ended + std::time::Duration::from_secs(30);
            let pid = transfer_pid(&source_host.socket, None) as u32;
            let uuid = first.uuid().unwrap();
            while nvml.lists_process(uuid, pid).unwrap() {
                let _ = source_worker.request_reclaim(uuid.0, 1).unwrap();
                if !nvml.lists_process(uuid, pid).unwrap() {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "Transfer Server {pid} still holds a context on {first} {:?} after pressure \
                     reclaim",
                    ended.elapsed()
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let imported = fabric_bytes(background, last, handle, bytes).unwrap();
            assert_eq!(first_difference(&imported, &source_bytes), None);
            eprintln!(
                "Transfer Server {pid} left the GPU {:?} after pressure reclaim; its fabric handle \
                 imports still",
                ended.elapsed()
            );
        });
    }

    /// A worker of an epoch on one host derives a read-only weight from another host's
    /// read-only copy, which that host's epoch retains: the derivation names no source of its own
    /// host, its span READs the other host's tensor (over the NVLink fabric, by the handle the
    /// exposure names), and the weight is published, read-only and whole, once the copy landed.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device whose allocations export fabric handles (IMEX), a usable RDMA port and NIXL"]
    fn a_weight_is_derived_from_another_hosts_copy() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = fabric_host();
            let destination_host = fabric_host();
            let [first] = gpus::<1>();
            let last = DeviceId(DeviceId::count().unwrap() - 1);
            let granularity = DeviceAllocation::granularity(background, first).unwrap();
            let bytes = 4 * granularity;
            let contents = pattern(bytes, 17);

            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = epoch_worker(&source_host.socket, scope("text", 0), 1, claim);
            let at = Location::Device {
                gpu: first.uuid().unwrap().0,
            };
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weight", 0, 0, Sharing::Shared)],
                &[(record(first, bytes), &contents)],
            );

            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                epoch_worker(&destination_host.socket, scope("text", 0), 2, claim);
            let target = Location::Device {
                gpu: last.uuid().unwrap().0,
            };
            let mut derived = tensor(key(9), "weight", 0, 0, Sharing::Shared);
            derived.bytes = bytes as u64;
            let read = span(
                remote_region(
                    &endpoint(&source_host.socket),
                    Region::Tensor {
                        key: key(1),
                        at: Some(at),
                    },
                ),
                0,
                Region::Tensor {
                    key: key(9),
                    at: Some(target),
                },
                0,
                bytes as u64,
            );
            let observed = destination_worker
                .derive(
                    vec![(target, derived)],
                    vec![read],
                    ::storage::protocol::Rounds::default(),
                )
                .unwrap();
            assert!(observed >= bytes as u64, "{observed}");
            let (held, access) = mapped(background, &mut destination_worker, key(9), target);
            assert_eq!(access, Sharing::Shared);
            assert_eq!(first_difference(&held, &contents), None);
        });
    }

    /// The fabric handles a Transfer Server exported end with its process: once the source
    /// host's Transfer Server was killed and another started, the handle its exposure named
    /// imports no more although its server retains the storage, the server's exposure names no
    /// handle, and the destination READs the source through NIXL, which reports the link from
    /// the source host.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device whose allocations export fabric handles (IMEX), a usable RDMA port and NIXL"]
    fn a_source_whose_transfer_server_restarted_is_read_as_its_fabric_handle_ended() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = fabric_host();
            let destination_host = fabric_host();
            // One GPU holds both hosts' storage: the source's on `first`, the destination's on
            // `last`.
            let [first] = gpus::<1>();
            let last = first;
            assert_eq!(
                HandleType::probe(background, first).unwrap(),
                HandleType::Fabric
            );
            let granularity = DeviceAllocation::granularity(background, first).unwrap();
            // As long as the two 64 MiB chunks a network copy thread times before it reports a link
            // from another host, so the READ is listed.
            let bytes = (128 << 20) / granularity * granularity;

            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let source_bytes = pattern(bytes, 13);
            let _source = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "weights", 0, 0, Sharing::Shared)],
                &[(record(first, bytes), &source_bytes)],
            );
            let endpoint = endpoint(&source_host.socket);
            let Some(exported) = exposed_fabric(&endpoint, tensor_region(1), bytes as u64) else {
                panic!("the exposure names no fabric handle");
            };

            // The source host's Transfer Server ends; its server starts another.
            {
                let ended = transfer_pid(&source_host.socket, None);
                // SAFETY: SIGKILL to the Transfer Server this test's server started.
                assert_eq!(unsafe { libc::kill(ended, libc::SIGKILL) }, 0);
                transfer_pid(&source_host.socket, Some(ended));
            }
            assert!(
                fabric_bytes(background, last, exported.handle.0, bytes).is_err(),
                "the handle of a Transfer Server that ended imports still"
            );
            assert_eq!(
                exposed_fabric(&endpoint, tensor_region(1), bytes as u64),
                None
            );

            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
                &[(record(last, bytes), &[])],
            );
            let destination = created[0].device();
            let task = destination_worker
                .copy(
                    vec![span(
                        remote_region(&endpoint, tensor_region(1)),
                        0,
                        tensor_region(2),
                        0,
                        bytes as u64,
                    )],
                    Priority::Background,
                    1,
                )
                .unwrap();
            assert_eq!(
                end_of(&mut destination_worker, task),
                (bytes as u64, TaskStatus::Complete)
            );
            assert!(remote_links(&mut destination_head) > 0);
            assert_eq!(
                first_difference(
                    &device_bytes(background, destination)[..bytes],
                    &source_bytes
                ),
                None
            );
        });
    }

    /// A span of rows at a pitch from another host copies each row from
    /// its source pitch to its destination pitch, and nothing between: from
    /// host storage and from device storage READ through NIXL.
    #[test]
    #[ignore = "[hw:gpu1-rdma] requires a CUDA device, a usable RDMA port and NIXL"]
    fn a_strided_span_from_another_host_copies_each_row_to_its_pitch() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let source_host = rdma_host();
            let destination_host = rdma_host();
            // One GPU holds both hosts' storage: the source's on `first`, the destination's on
            // `last`.
            let [first] = gpus::<1>();
            let last = first;
            let granularity = DeviceAllocation::granularity(background, first).unwrap();

            // Rows of an odd length at pitches of their own on each side, from
            // an unaligned offset.
            const ROWS: usize = 64;
            const ROW: usize = 3000;
            const SOURCE_PITCH: usize = 5000;
            const DESTINATION_PITCH: usize = 3500;
            const SOURCE_AT: usize = 100;

            // The sources: host storage, and device storage, which is READ.
            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let host_source = pattern(granularity, 17);
            let nixl_source = pattern(granularity, 23);
            let _sources = publish_device_whole(
                background,
                &mut source_worker,
                vec![
                    tensor(key(1), "offloaded", 0, 0, Sharing::Shared),
                    tensor(key(4), "weights", 1, 0, Sharing::Shared),
                ],
                &[
                    (host(granularity as u64), &host_source),
                    (record(first, granularity), &nixl_source),
                ],
            );

            // The destination: one tensor on the last GPU, a third of it for
            // each source.
            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(2), "cache", 0, 0, Sharing::Private)],
                &[(record(last, granularity), &vec![0; granularity])],
            );
            let destination = created[0].device();

            let endpoint = endpoint(&source_host.socket);
            let third = granularity / 3;
            let cases = [(1, &host_source), (4, &nixl_source)];
            let spans = cases
                .iter()
                .enumerate()
                .map(|(index, &(source, _))| Span {
                    rows: ROWS as u64,
                    source_pitch: SOURCE_PITCH as u64,
                    destination_pitch: DESTINATION_PITCH as u64,
                    ..span(
                        remote_region(&endpoint, tensor_region(source)),
                        SOURCE_AT as u64,
                        tensor_region(2),
                        (index * third) as u64,
                        ROW as u64,
                    )
                })
                .collect();
            let task = destination_worker
                .copy(spans, Priority::Background, 1)
                .unwrap();
            assert_eq!(
                end_of(&mut destination_worker, task),
                ((cases.len() * ROWS * ROW) as u64, TaskStatus::Complete)
            );

            let mut expected = vec![0; granularity];
            for (index, (_, source)) in cases.iter().enumerate() {
                for row in 0..ROWS {
                    let from = SOURCE_AT + row * SOURCE_PITCH;
                    let to = index * third + row * DESTINATION_PITCH;
                    expected[to..to + ROW].copy_from_slice(&source[from..from + ROW]);
                }
            }
            assert_eq!(
                first_difference(&device_bytes(background, destination), &expected),
                None
            );
        });
    }

    /// A server whose Transfer Server copies on this process's GPUs and crosses to other
    /// servers' storage over the Transfer Engine, at the rate the calibration step timed for its
    /// READs.
    fn engine_host() -> crate::server::Running {
        let paths = crate::transfer::Paths {
            gpus: true,
            reads: false,
            fabric: false,
            mooncake: true,
        };
        let calibration = crate::transfer::calibration(paths);
        let settings = ::storage::ServerSettings::default();
        let options =
            storage_server::transfer::Options::of(&settings, crate::server::NODE, calibration);
        let server = crate::server::Running::with_children(Some(storage_server::Children {
            program: crate::server::helper(),
            node: crate::server::NODE.to_owned(),
            connector: None,
            transfer: options,
        }));
        crate::transfer::transfer_pid(&server.socket, None);
        server
    }

    /// A span between two hosts that names Mooncake Transfer Engine crosses through the two
    /// Transfer Servers' engines: a contiguous READ and a pitched READ of the source host's device
    /// storage into the destination host's. Every byte arrives, the destination host lists the
    /// link from the source host at its calibrated rate, and a cross-host WRITE push is refused as
    /// invalid (leaving the source unchanged).
    #[test]
    #[ignore = "[hw:gpu4] requires two CUDA devices, a usable RDMA port and Mooncake Transfer Engine"]
    fn spans_over_the_transfer_engine_read_another_host_s_device_storage() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use crate::transfer::remote_region_over;
            use hlse::kv::Transport;

            const BYTES: usize = 64 << 20;
            const ROWS: usize = 64;
            const ROW: usize = 4096;
            const PITCH: usize = 3 * ROW;

            let source_host = engine_host();
            let destination_host = engine_host();
            let [first, last] = gpus::<2>();
            let granularity = DeviceAllocation::granularity(background, first).unwrap();
            let len = BYTES.next_multiple_of(granularity);

            let mut source_head = peer_head(&source_host.socket);
            let claim = source_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut source_worker = worker(&source_host.socket, scope("text", 0), 1, claim);
            let source_bytes = pattern(len, 3);
            let sources = publish_device_whole(
                background,
                &mut source_worker,
                vec![tensor(key(1), "lent", 0, 0, Sharing::Private)],
                &[(record(first, len), &source_bytes)],
            );
            let source = sources[0].device();

            let mut destination_head = peer_head(&destination_host.socket);
            let claim = destination_head
                .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
                .unwrap();
            let mut destination_worker =
                worker(&destination_host.socket, scope("text", 0), 1, claim);
            let created = publish_device_whole(
                background,
                &mut destination_worker,
                vec![tensor(key(3), "imported", 0, 0, Sharing::Private)],
                &[(record(last, len), &vec![0; len])],
            );
            let destination = created[0].device();
            let source_endpoint = endpoint(&source_host.socket);

            // A READ of the source's first half, and of rows at a pitch into the destination's tail.
            let started = Instant::now();
            let remote =
                || remote_region_over(&source_endpoint, tensor_region(1), Transport::Mooncake);
            let pitched = ::storage::protocol::Span {
                source: remote(),
                source_offset: 17,
                destination: tensor_region(3),
                destination_offset: (BYTES / 2) as u64,
                bytes: ROW as u64,
                rows: ROWS as u64,
                source_pitch: PITCH as u64,
                destination_pitch: ROW as u64,
            };
            let task = destination_worker
                .copy(
                    vec![
                        span(remote(), 0, tensor_region(3), 0, (BYTES / 2) as u64),
                        pitched,
                    ],
                    Priority::Request,
                    1,
                )
                .unwrap();
            let moved = (BYTES / 2 + ROWS * ROW) as u64;
            assert_eq!(
                end_of(&mut destination_worker, task),
                (moved, TaskStatus::Complete)
            );
            let elapsed = started.elapsed();
            eprintln!(
                "the Transfer Engine READ {} MiB in {elapsed:?}: {:.1} GB/s",
                moved >> 20,
                moved as f64 / elapsed.as_secs_f64() / 1e9
            );
            let mut expected = vec![0; len];
            expected[..BYTES / 2].copy_from_slice(&source_bytes[..BYTES / 2]);
            for row in 0..ROWS {
                let from = 17 + row * PITCH;
                let to = BYTES / 2 + row * ROW;
                expected[to..to + ROW].copy_from_slice(&source_bytes[from..from + ROW]);
            }
            let read = device_bytes(background, destination);
            assert_eq!(first_difference(&read, &expected), None);

            // Cross-host transfers are read-only pulls: pushing back into the source host is refused
            // and leaves the source storage unchanged.
            let push_error = destination_worker
                .copy(
                    vec![span(
                        tensor_region(3),
                        0,
                        remote(),
                        (BYTES / 2) as u64,
                        (BYTES / 2) as u64,
                    )],
                    Priority::Request,
                    1,
                )
                .expect_err("a Mooncake cross-host WRITE push must be refused");
            assert!(
                matches!(
                    &push_error,
                    ::storage::Error::Server {
                        kind: ::storage::protocol::ErrorKind::Invalid,
                        message,
                    } if message.contains("destination lies in this host's storage")
                ),
                "unexpected push refusal: {push_error:?}"
            );
            assert_eq!(
                first_difference(&device_bytes(background, source), &source_bytes),
                None
            );

            let transfer = destination_head.list().unwrap().transfer.unwrap();
            let link = Link {
                source: LinkEnd::Remote {
                    endpoint: source_endpoint.clone(),
                    gpu: Some(first.uuid().unwrap().0),
                },
                destination: LinkEnd::Device {
                    gpu: last.uuid().unwrap().0,
                },
            };
            assert!(
                transfer
                    .bandwidths
                    .links
                    .iter()
                    .any(|measured| measured.link == link),
                "{:?}",
                transfer.bandwidths.links
            );
        });
    }
}
