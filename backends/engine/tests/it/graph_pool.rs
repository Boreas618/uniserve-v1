//! The graph pool of a device through its public surface: the runners' regions mapped at fixed
//! addresses, their reservation in the GPU's quota at a Storage Server in the test's process,
//! and suspension and restoration at the same addresses.
//!
//! Every case maps device memory, so every case needs a GPU. Mapping, reserving and releasing
//! device memory is background work, so every case runs on a thread `platform::background::run`
//! started and passes that thread's capability to the pool.

// The helpers below unwrap, as tests do (`clippy.toml`).

use std::sync::Arc;

use engine::runner::RunnerId;
use engine::storage::client::{StorageClient, quota_limit};
use engine::storage::graph_pool::GraphPool;
use platform::{DeviceId, DeviceRange, Stream};
use storage::{Claimant, Client, Role, Scope, StorageTag};
use testkit::StorageServer;

const DEPLOYMENT: &str = "model";
const GROUP: &str = "text";
const EPOCH: u64 = 1;

const MIB: u64 = 1 << 20;

/// Claims the deployment at `server` as its head and connects rank 0 of its worker group. The
/// head's connection is returned with the rank's client, because the claim lasts while the
/// head is connected.
fn rank(server: &StorageServer) -> (Client, Arc<StorageClient>) {
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: GROUP.into(),
        rank: 0,
    };
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: EPOCH,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, EPOCH, vec![scope], Vec::new())
        .unwrap();

    let launch = engine::storage::client::StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: EPOCH,
        standby: false,
        standby_storage: proto::request::StandbyStorage::default(),
    };
    let client = StorageClient::connect_rank(
        &launch,
        GROUP,
        0,
        1,
        engine::storage::client::StorageContext::default(),
    )
    .unwrap();
    (head, client)
}

/// The bytes the rank's pools reserve in the quota of `device`.
fn reserved(client: &StorageClient, device: DeviceId) -> u64 {
    let (quota, _) = client.usage(device).unwrap();
    quota.bytes(|reservation| reservation.tag == StorageTag::GraphPool)
}

/// The bytes the report of `pool` states for the pool named `name`.
fn reported(pool: &GraphPool, name: &str) -> u64 {
    pool.usage()
        .pools
        .iter()
        .find(|entry| entry.pool == name)
        .map(|entry| entry.mapped)
        .unwrap()
}

/// Each runner's region is mapped when the pool opens, holds at least the runner's bytes,
/// overlaps no other region, and is reserved in the GPU's quota with the resident buffers the
/// pool maps afterwards.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn the_runners_regions_are_mapped_apart_and_reserved_in_the_quota() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);

        let sizes = [(RunnerId(0), 5 * MIB), (RunnerId(1), 3 * MIB)];
        let mut pool = GraphPool::open(
            background,
            Arc::clone(&client),
            (device, &[]),
            0.5,
            &sizes,
            4 * MIB,
        )
        .unwrap();

        let first = pool.region(RunnerId(0)).unwrap();
        let second = pool.region(RunnerId(1)).unwrap();
        assert!(first.bytes() >= 5 * MIB && second.bytes() >= 3 * MIB);

        let (start, end) = (first.ptr().address(), first.ptr().address() + first.bytes());
        let other = second.ptr().address();
        assert!(other >= end || other + second.bytes() <= start);

        // A region's address does not change while the pool lives.
        assert_eq!(pool.region(RunnerId(0)).unwrap().range(), first.range());
        assert!(pool.region(RunnerId(2)).is_err());

        let graph = first.bytes() + second.bytes();
        assert_eq!(pool.mapped(), graph);
        assert_eq!(reserved(&client, device), graph);

        assert_eq!(reported(&pool, "graph"), graph);

        // A resident owner's buffers come from the resident pool through the pool's allocator
        // and join the reservation too.
        let live = pool.allocate_resident(background, MIB as usize).unwrap();
        let resident = DeviceRange::from(&live).bytes() as u64;
        assert!(resident >= MIB);
        assert_eq!(reported(&pool, "resident"), resident);
        assert_eq!(reserved(&client, device), graph + resident);

        let total = device.memory_info().unwrap().total;
        assert_eq!(pool.usage().budget, quota_limit(total, 0.5));
        assert_eq!(pool.usage().device, 0);

        // Drop every lease and the pool and flush the process reclaimer while `server` is still
        // alive so deferred reservation releases cannot fail against a closed socket and poison
        // the next test's `platform::reclaim::flush`.
        drop(live);
        drop(first);
        drop(second);
        drop(pool);
        platform::reclaim::flush(background).unwrap();
    });
}

/// A pool whose regions the quota cannot hold is refused when it opens, and reserves nothing.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn regions_past_the_quota_are_refused_and_reserve_nothing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);

        // A hundredth of the device is the limit; the second region alone is a fiftieth.
        let total = device.memory_info().unwrap().total;
        let sizes = [(RunnerId(0), 2 * MIB), (RunnerId(1), total / 50)];
        let refused = GraphPool::open(
            background,
            Arc::clone(&client),
            (device, &[]),
            0.01,
            &sizes,
            0,
        );
        assert!(refused.is_err());

        // The first region was mapped and reserved before the second was refused; its storage
        // goes back through the process's reclaimer, which unmaps it and then reserves the
        // pool's reservation down to nothing. A flush waits for that release.
        platform::reclaim::flush(background).unwrap();
        assert_eq!(reserved(&client, device), 0);
    });
}

/// A suspended pool maps nothing and reserves nothing; restored, its regions are at the
/// addresses they had and hold the bytes they held.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_suspended_pool_is_restored_at_the_same_addresses_with_its_bytes() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);

        let sizes = [(RunnerId(0), 4 * MIB)];
        let mut pool = GraphPool::open(
            background,
            Arc::clone(&client),
            (device, &[]),
            0.5,
            &sizes,
            0,
        )
        .unwrap();
        let region = pool.region(RunnerId(0)).unwrap();
        let mapped = pool.mapped();

        // The region's first bytes, written from page-locked host memory and read back after
        // the restore.
        let stream = Stream::with_least_priority(device).unwrap();
        let written: Vec<u8> = (0..=255).collect();
        let head = region.slice(0, written.len() as u64).unwrap();
        platform::copy_from_host(background, &head, &written, &stream)
            .unwrap()
            .wait()
            .unwrap();

        pool.suspend(background, &platform::quiesce(background, device).unwrap())
            .unwrap();
        assert_eq!(pool.mapped(), 0);
        assert_eq!(reserved(&client, device), 0);

        pool.restore(background, &platform::quiesce(background, device).unwrap())
            .unwrap();
        assert_eq!(pool.region(RunnerId(0)).unwrap().range(), region.range());
        assert_eq!(pool.mapped(), mapped);
        assert_eq!(reserved(&client, device), mapped);

        let mut read = vec![0_u8; written.len()];
        platform::copy_to_host(background, &mut read, &head, &stream).unwrap();
        assert_eq!(read, written);

        // Flush deferred pool reclaims before `server` shuts down so the global reclaimer stays
        // clean for sibling tests in the same process.
        drop(head);
        drop(region);
        drop(pool);
        platform::reclaim::flush(background).unwrap();
    });
}
