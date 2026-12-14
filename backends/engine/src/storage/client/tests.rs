use service::Connection;
use storage::Segment;
use storage::protocol::TensorListing;

use super::accounting::DeltaLedger;
use super::accounting::{DeviceAccounting, PredecessorTracking, ServingAccounting};
use super::exclusive::untaken_device_bytes;
use super::transport::FullDuplex;
use super::*;
use crate::storage::exclusive::SegmentedConfig;

/// A lost rank's relaunch takes the parts of every segmented storage its predecessor left:
/// the first of them that creates a part releases only what its own predecessor left under
/// other keys, never the parts of the storages the rank takes after it, which those then map
/// rather than create anew.
#[test]
fn a_relaunched_storage_that_creates_parts_leaves_the_next_storage_s_parts() {
    use crate::storage::exclusive::CacheSegment;
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    const EPOCH: u64 = 2;
    const KEYS: &str = "prefix_cache.key.values";
    const VALUES: &str = "prefix_cache.value.values";

    let server = StorageServer::start();
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model-0".into(),
        rank: 0,
    };
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: EPOCH,
            generation: 6,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
        .unwrap();

    // The lost rank (launch generation 6) left its parts of segment 2/0 of the key and the
    // value planes, and a part of the key plane of another length that its relaunch does
    // not ask for. The server never interprets a storage, so host storage stands in for them.
    let (found, next, stale, created) = (Key([1; 32]), Key([2; 32]), Key([3; 32]), Key([4; 32]));
    let parts = [
        (found, format!("{KEYS}#0/0"), 4096),
        (next, format!("{VALUES}#0/0"), 4096),
        (stale, format!("{KEYS}#0/0"), 8192),
    ];
    let mut lost = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope.clone(),
            generation: 6,
            claim,
            epoch: EPOCH,
        },
    )
    .unwrap();
    let mut tensors = Vec::new();
    let mut storages = Vec::new();
    for (index, (key, name, bytes)) in parts.iter().enumerate() {
        let segment = Segment {
            epoch: EPOCH,
            ordinal: 0,
        };
        let (storage, _, _) = lost
            .allocate(Location::Host { numa_node: None }, *bytes, Some(segment))
            .unwrap();
        let mut tensor = byte_tensor(*key, name.clone(), 0, *bytes, Sharing::Private);
        tensor.storage = index as u32;
        tensors.push(tensor);
        storages.push(storage);
    }
    lost.put(storages, tensors).unwrap();
    drop(lost);

    // The relaunch (generation 7) takes its key plane of segments 2/0, which its predecessor
    // left, and 2/1, which it creates.
    let launch = StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: EPOCH,
        standby: false,
        standby_storage: StandbyStorage::default(),
    };
    let relaunch =
        StorageClient::connect_rank(&launch, "model-0", 0, 7, StorageContext::default()).unwrap();
    let part = |ordinal| SegmentPart {
        length: 4096,
        column: 0,
        segment: CacheSegment {
            epoch: EPOCH,
            ordinal,
            units: 1,
        },
        create: true,
        kind: platform::SegmentKind::ReadWrite,
        local: false,
    };
    let key_parts = [part(0), part(1)];
    let config = SegmentedConfig {
        name: KEYS,
        device: DeviceId(0),
        parts: &key_parts,
        access: &[],
        spares: &[],
    };
    let (got, _descriptors) = relaunch
        .take_parts(&config, &[Some(found), Some(created)])
        .unwrap();
    assert_eq!(got.missing, [created]);
    let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
    assert_eq!(taken, [found]);

    // Before creating 2/1 it released the stale part of its own plane; the value plane's part
    // stays for the value plane, which the rank takes next.
    let listing = relaunch.list("listing in test").unwrap();
    let retained: BTreeSet<Key> = listing
        .tensors
        .iter()
        .filter(|tensor| relaunch.retains(tensor))
        .map(|tensor| tensor.key)
        .collect();
    assert_eq!(retained, BTreeSet::from([found, next]));
}

/// A relaunch after a predecessor was killed mid-grow (having published ungranted segments of
/// one plane before `grant`) takes only the buffer pool's granted segments (`create == true`)
/// and releases the orphaned ungranted segments of that plane without touching the next plane.
#[test]
fn a_relaunch_releases_ungranted_orphan_segments_from_an_interrupted_grow() {
    use crate::storage::exclusive::CacheSegment;
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    const EPOCH: u64 = 2;
    const KEYS: &str = "prefix_cache.key.values";
    const VALUES: &str = "prefix_cache.value.values";

    let server = StorageServer::start();
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model-0".into(),
        rank: 0,
    };
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: EPOCH,
            generation: 6,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
        .unwrap();

    // Predecessor had segment 0 granted on both planes, then published segment 1 of the key
    // plane before being killed mid-grow (before publishing value segment 1 or calling grant).
    let (key0, key1_orphan, val0) = (Key([11; 32]), Key([12; 32]), Key([13; 32]));
    let parts = [
        (key0, format!("{KEYS}#0/0"), 0_u32),
        (key1_orphan, format!("{KEYS}#0/1"), 1_u32),
        (val0, format!("{VALUES}#0/0"), 0_u32),
    ];
    let mut lost = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope.clone(),
            generation: 6,
            claim,
            epoch: EPOCH,
        },
    )
    .unwrap();
    let mut tensors = Vec::new();
    let mut storages = Vec::new();
    for (index, (key, name, ordinal)) in parts.iter().enumerate() {
        let segment = Segment {
            epoch: EPOCH,
            ordinal: *ordinal,
        };
        let (storage, _, _) = lost
            .allocate(Location::Host { numa_node: None }, 4096, Some(segment))
            .unwrap();
        let mut tensor = byte_tensor(*key, name.clone(), 0, 4096, Sharing::Private);
        tensor.storage = index as u32;
        tensors.push(tensor);
        storages.push(storage);
    }
    lost.put(storages, tensors).unwrap();
    drop(lost);

    // Relaunch opens against the buffer pool's granted table: segment 0 granted (`create = true`),
    // segment 1 ungranted (`create = false`).
    let launch = StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: EPOCH,
        standby: false,
        standby_storage: StandbyStorage::default(),
    };
    let relaunch =
        StorageClient::connect_rank(&launch, "model-0", 0, 7, StorageContext::default()).unwrap();
    let part = |ordinal, create| SegmentPart {
        length: 4096,
        column: 0,
        segment: CacheSegment {
            epoch: EPOCH,
            ordinal,
            units: 1,
        },
        create,
        kind: platform::SegmentKind::ReadWrite,
        local: false,
    };
    let key_parts = [part(0, true), part(1, false)];
    let config = SegmentedConfig {
        name: KEYS,
        device: DeviceId(0),
        parts: &key_parts,
        access: &[],
        spares: &[],
    };
    let (got, _descriptors) = relaunch
        .take_parts(&config, &[Some(key0), Some(key1_orphan)])
        .unwrap();
    assert!(got.missing.is_empty());
    let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
    assert_eq!(taken, [key0]);

    // The orphaned key segment 1 was dropped so subsequent grows can republish it cleanly,
    // while segment 0 of both planes stays retained.
    let listing = relaunch.list("listing in test").unwrap();
    let retained: BTreeSet<Key> = listing
        .tensors
        .iter()
        .filter(|tensor| relaunch.retains(tensor))
        .map(|tensor| tensor.key)
        .collect();
    assert_eq!(retained, BTreeSet::from([key0, val0]));
}

/// Packed KV segments publish multiple exclusive `uint8` tensors backed by one shared
/// `StorageRecord`; `untaken_device_bytes` must count each tensor's own span rather than
/// overcounting the shared storage's full byte length once per tensor.
#[test]
fn untaken_device_bytes_does_not_overcount_packed_shared_storage() {
    let gpu = [7_u8; 16];
    let scope = Scope {
        deployment: "dep".into(),
        group: "model-0".into(),
        rank: 0,
    };
    let retainer = storage::protocol::Retainer {
        scope: scope.clone(),
        epoch: 3,
    };
    let mut tensors = Vec::new();
    for i in 0_u8..4 {
        tensors.push(TensorListing {
            key: Key([i + 1; 32]),
            name: format!("prefix_cache.key.values#{i}/0"),
            scopes: vec![scope.clone()],
            retainers: vec![retainer.clone()],
            location: Location::Device { gpu },
            storage_bytes: 4 * 4096,
            dtype: "uint8".into(),
            shape: vec![4096],
            access: Sharing::Private,
            writer: None,
            publisher: 3,
            private: false,
        });
    }
    let listing = storage::Listing {
        tensors,
        device_bytes: Vec::new(),
        host_bytes: Vec::new(),
        deployments: Vec::new(),
        connector: false,
        children: Vec::new(),
        transfer: None,
        quotas: Vec::new(),
        buffer_pools: Vec::new(),
    };

    let all_untaken = untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::new());
    assert_eq!(all_untaken, 4 * 4096);

    let one_taken = untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::from([Key([1; 32])]));
    assert_eq!(one_taken, 3 * 4096);
}

/// `DeviceAccounting` must route `end_window` to the exact `ServingAccounting` slot that called
/// `begin_window`, even when a newer co-resident epoch slot registers while the window is still
/// open; otherwise the Storage Server rejects `WindowEnd` or leaks the prior owner's exclusive
/// device window, blocking subsequent windows.
#[test]
fn device_accounting_pairs_window_owner_across_slot_registration() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let gpu = [0x98_u8; 16];
    let total = 32_u64 << 30;
    let limit = 24_u64 << 30;
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model".into(),
        rank: 0,
    };
    let device = DeviceId(916);

    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: 1,
            generation: 1,
            claim: None,
        },
    )
    .unwrap();
    let claim1 = head
        .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
        .unwrap();
    let claim2 = head
        .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
        .unwrap();

    let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
        let role = Role::Worker {
            scope: scope.clone(),
            generation: epoch,
            claim,
            epoch,
        };
        let mut main = Client::connect(&server.socket, role.clone()).unwrap();
        main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
        let dedicated =
            FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false).unwrap();
        let storage_client = Arc::new(
            StorageClient::over(
                main,
                DEPLOYMENT.into(),
                Some(scope.clone()),
                epoch,
                None,
                false,
                StorageContext::default(),
            )
            .unwrap(),
        );
        lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
        Arc::new(ServingAccounting {
            this: storage_client,
            tag: StorageTag::Private,
            gpu,
            total,
            client: dedicated,
            ledger: Mutex::new(DeltaLedger::default()),
            raising: Mutex::new(()),
            scope: None,
        })
    };

    let slot1 = connect_slot(1, claim1);
    let slot2 = connect_slot(2, claim2);
    let hub = DeviceAccounting {
        device,
        slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1))]),
        window_holder: Mutex::new(None),
        platform_guard: Mutex::new(None),
        ledger: Mutex::new(DeltaLedger::default()),
        raising: Mutex::new(()),
        predecessor: Mutex::new(PredecessorTracking::default()),
    };

    // Epoch 1 opens the exclusive GPU window on the real Storage Server.
    hub.begin_window(device).unwrap();
    // A newer co-resident slot registers and supersedes epoch 1 before `end_window` runs.
    hub.slots.lock().unwrap().push((2, 2, Arc::clone(&slot2)));
    // `end_window` must close epoch 1's window (not epoch 2's) and zero superseded epoch 1.
    hub.end_window(device, StorageTag::Process, 4 << 30)
        .unwrap();

    // Subsequent window must acquire cleanly on epoch 2 (proving epoch 1's window closed).
    hub.begin_window(device).unwrap();
    hub.end_window(device, StorageTag::Process, 2 << 30)
        .unwrap();

    let quota = slot2
        .this
        .usage_raw(vec![gpu])
        .unwrap()
        .quotas
        .into_iter()
        .next()
        .unwrap();
    let ep1_bytes: u64 = quota
        .reservations
        .iter()
        .filter(|item| item.epochs.contains(&1))
        .map(|item| item.bytes)
        .sum();
    let ep2_process: u64 = quota
        .reservations
        .iter()
        .filter(|item| item.epochs.contains(&2) && item.tag == StorageTag::Process)
        .map(|item| item.bytes)
        .sum();
    assert_eq!(
        ep1_bytes, 0,
        "superseded slot 1 must be cleared on end_window"
    );
    assert_eq!(
        ep2_process,
        2 << 30,
        "epoch 2 must hold the settled window bytes"
    );

    // Verify `ServingAccounting::charge` surfaces typed `platform::Error::Quota` directly on
    // Storage Server `ErrorKind::Quota` refusal, and that a subsequent rollback lowering charge
    // still succeeds cleanly.
    slot2.reserve_epoch_total(device, 1 << 30).unwrap();
    let refusal = slot2
        .reserve_epoch_total(device, limit + (1 << 30))
        .unwrap_err();
    assert!(
        matches!(refusal, platform::Error::Quota(_)) && refusal.is_quota(),
        "expected typed platform::Error::Quota, got {refusal:?}"
    );
    slot2.reserve_epoch_total(device, 1 << 30).unwrap();
}

/// Retiring an earlier co-resident epoch must zero `StorageTag::Process` on its
/// dedicated window connection (not just its main rank connection) so `DisconnectProc` leaves
/// `0` `lost` bytes, and syncing the surviving slot must keep `StorageTag::Process` exclusively
/// on the surviving window connection so subsequent `WindowEnd` reductions actually lower the
/// GPU ledger instead of being masked by a stale peak on the surviving main rank connection.
#[test]
fn slot_retirement_clears_window_connection_and_keeps_process_off_survivor_main() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let gpu = [0x99_u8; 16];
        let total = 32_u64 << 30;
        let limit = 24_u64 << 30;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // Use a high fake device ordinal isolated from any real CUDA device.
        let device = DeviceId(917);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated =
                FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                    .unwrap();
            let storage_client = Arc::new(
                StorageClient::over(
                    main,
                    DEPLOYMENT.into(),
                    Some(scope.clone()),
                    epoch,
                    None,
                    false,
                    StorageContext::default(),
                )
                .unwrap(),
            );
            lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: dedicated,
                ledger: Mutex::new(DeltaLedger::default()),
                raising: Mutex::new(()),
                scope: None,
            })
        };

        let slot1 = connect_slot(1, claim1);
        let slot2 = connect_slot(2, claim2);

        // Register a DeviceAccounting with both co-resident slots (epoch 1 retiring, epoch 2
        // surviving) on `device`.
        let hub = Arc::new(DeviceAccounting {
            device,
            slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1)), (2, 2, Arc::clone(&slot2))]),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
            ledger: Mutex::new(DeltaLedger::default()),
            raising: Mutex::new(()),
            predecessor: Mutex::new(PredecessorTracking::default()),
        });
        let pguard =
            platform::private::register(device, Arc::clone(&hub) as Arc<dyn StorageAccounting>)
                .unwrap();
        *lock(&hub.platform_guard) = Some(pguard);

        // Epoch 1 books 2 GiB default-scope Private and 6 GiB Process on `slot1.client`.
        slot1.reserve_process_total(device, 2 << 30).unwrap();
        slot1.begin_window(device).unwrap();
        slot1
            .end_window(device, StorageTag::Process, 6 << 30)
            .unwrap();

        // Epoch 2 books 4 GiB default-scope Private and 6 GiB Process on `slot2.client`.
        slot2.reserve_process_total(device, 4 << 30).unwrap();
        let w = platform::private::MeasuredWindow::enter(
            background,
            device,
            StorageTag::Process,
            6 << 30,
        )
        .unwrap();
        w.settle_total(6 << 30).unwrap();

        // Drop epoch 1's AccountingGuard while epoch 2 survives.
        AccountingGuard::serving(Arc::clone(&hub), 1, None).retire(background);
        drop(slot1);

        // Verify epoch 1 left ZERO bytes (no leaked Process/Private in `lost`), even before
        // `claim(retire=[1])`.
        let quota_after_retire = slot2
            .this
            .usage_raw(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep1_bytes: u64 = quota_after_retire
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&1))
            .map(|item| item.bytes)
            .sum();
        assert_eq!(ep1_bytes, 0, "retiring slot must leave 0 bytes in ledger");

        // Now settle epoch 2's Process DOWN from 6 GiB to 3 GiB via its MeasurementWindow:
        // because `sync_survivor` never wrote Process onto `slot2.this`, the Storage Server
        // ledger must reflect the exact reduced 3 GiB (no 6 GiB stale peak).
        let w2 = platform::private::MeasuredWindow::enter(
            background,
            device,
            StorageTag::Process,
            6 << 30,
        )
        .unwrap();
        w2.settle_total(3 << 30).unwrap();

        let quota_after_settle = slot2
            .this
            .usage_raw(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep2_process: u64 = quota_after_settle
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&2) && item.tag == StorageTag::Process)
            .map(|item| item.bytes)
            .sum();
        assert_eq!(
            ep2_process,
            3 << 30,
            "surviving epoch Process must lower cleanly with no stale peak on main connection"
        );

        // Clean up the final slot on `device`.
        AccountingGuard::serving(hub, 2, None).retire(background);
        drop(slot2);
    });
}

/// Co-resident epoch slots sharing one `hlse engine` host OS PID on the same GPU must transfer
/// `StorageTag::Process` and `StorageTag::Private` ownership cleanly on registration and
/// retirement without ever double- or triple-counting the same process's HBM in Storage Server.
#[test]
fn coresident_slot_handoff_never_double_or_triple_counts_process_or_private() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let gpu = [0x9A_u8; 16];
        let total = 32_u64 << 30;
        let limit = 24_u64 << 30;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // High synthetic device ordinal isolated from other tests and any real CUDA device.
        let device = DeviceId(918);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim3 = head
            .claim(Claimant::Head, 3, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated =
                FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                    .unwrap();
            let storage_client = Arc::new(
                StorageClient::over(
                    main,
                    DEPLOYMENT.into(),
                    Some(scope.clone()),
                    epoch,
                    None,
                    false,
                    StorageContext::default(),
                )
                .unwrap(),
            );
            lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: dedicated,
                ledger: Mutex::new(DeltaLedger::default()),
                raising: Mutex::new(()),
                scope: None,
            })
        };

        let totals_by_tag = |client: &StorageClient| -> (u64, u64) {
            let quota = client
                .usage_raw(vec![gpu])
                .unwrap()
                .quotas
                .into_iter()
                .next()
                .unwrap();
            let process: u64 = quota
                .reservations
                .iter()
                .filter(|item| item.tag == StorageTag::Process)
                .map(|item| item.bytes)
                .sum();
            let private: u64 = quota
                .reservations
                .iter()
                .filter(|item| item.tag == StorageTag::Private)
                .map(|item| item.bytes)
                .sum();
            (process, private)
        };

        let hub = Arc::new(DeviceAccounting {
            device,
            slots: Mutex::new(Vec::new()),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
            ledger: Mutex::new(DeltaLedger::default()),
            raising: Mutex::new(()),
            predecessor: Mutex::new(PredecessorTracking::default()),
        });

        // Epoch 1 registers first, records the shared primary-context baseline (512 MiB), reserves
        // 2 GiB Private via `platform::private::reserve`, and settles 5 GiB Process via
        // `MeasuredWindow`.
        let slot1 = connect_slot(1, claim1);
        let guard1 = hub
            .register_slot(background, 1, Arc::clone(&slot1))
            .unwrap()
            .unwrap();
        let baseline_ctx = 512 << 20;
        hub.record_baseline_process(baseline_ctx);
        assert_eq!(
            hub.co_resident_predecessor(1),
            CoResidentPredecessor::default(),
            "solo epoch 1 has no co-resident predecessor"
        );
        let priv1 =
            platform::private::reserve(device, 2 << 30, platform::private::NvmlPresence::Counted)
                .unwrap();
        let w1 = platform::private::MeasuredWindow::enter(
            background,
            device,
            StorageTag::Process,
            5 << 30,
        )
        .unwrap();
        w1.settle_total(5 << 30).unwrap();
        assert_eq!(totals_by_tag(&slot1.this), (5 << 30, 2 << 30));

        // Co-resident Epoch 2 registers on the same GPU: Epoch 1 must immediately be zeroed before
        // Epoch 2 assumes ownership, keeping total Process == 5 GiB and total default-scope Private ==
        // 2 GiB (never 10 GiB / 4 GiB), while snapshotting Epoch 1's retiring driver footprint
        // (5 GiB - 512 MiB process above shared primary context) strictly for Epoch 2.
        let slot2 = connect_slot(2, claim2);
        let guard2 = hub
            .register_slot(background, 2, Arc::clone(&slot2))
            .unwrap()
            .unwrap();
        assert_eq!(totals_by_tag(&slot2.this), (5 << 30, 2 << 30));
        // Re-recording baseline on Epoch 2 must not overwrite Epoch 1's primary-context baseline.
        hub.record_baseline_process(5 << 30);
        assert_eq!(
            hub.co_resident_predecessor(1),
            CoResidentPredecessor::default(),
            "older epoch 1 must never observe a predecessor snapshot"
        );
        assert_eq!(
            hub.co_resident_predecessor(2),
            CoResidentPredecessor {
                process: (5 << 30) - baseline_ctx,
            },
            "co-resident epoch 2 must observe exact retiring epoch 1 footprint above baseline"
        );

        // Epoch 2 grows Private by +1 GiB and Process to 6.5 GiB (e.g. NCCL comm + buffers).
        let priv2 =
            platform::private::reserve(device, 1 << 30, platform::private::NvmlPresence::Counted)
                .unwrap();
        let w2 = platform::private::MeasuredWindow::enter(
            background,
            device,
            StorageTag::Process,
            6500 << 20,
        )
        .unwrap();
        w2.settle_total(6500 << 20).unwrap();
        assert_eq!(totals_by_tag(&slot2.this), (6500 << 20, 3 << 30));

        // Co-resident Epoch 3 registers while both Epoch 1 and Epoch 2 still exist: neither Epoch 1
        // nor Epoch 2 may retain duplicate reservations (zero triple-counting), and Epoch 3 captures
        // the combined retiring footprint while preserving Epoch 2's snapshot.
        let slot3 = connect_slot(3, claim3);
        let guard3 = hub
            .register_slot(background, 3, Arc::clone(&slot3))
            .unwrap()
            .unwrap();
        assert_eq!(totals_by_tag(&slot3.this), (6500 << 20, 3 << 30));
        assert_eq!(
            hub.co_resident_predecessor(3),
            CoResidentPredecessor {
                process: (6500 << 20) - baseline_ctx,
            }
        );

        // Epoch 3 fails and drops its guard: ownership returns cleanly to Epoch 2 with no duplicate
        // reservations, Epoch 3's snapshot is cleared, and Epoch 2's snapshot stays intact because
        // Epoch 1 is still co-resident.
        guard3.retire(background);
        drop(slot3);
        assert_eq!(totals_by_tag(&slot2.this), (6500 << 20, 3 << 30));
        assert_eq!(
            hub.co_resident_predecessor(3),
            CoResidentPredecessor::default()
        );
        assert_eq!(
            hub.co_resident_predecessor(2),
            CoResidentPredecessor {
                process: (5 << 30) - baseline_ctx,
            }
        );

        // Epoch 2 aborts its communicator (settling Process back to 5 GiB) and drops its 1 GiB
        // Private reservation before retiring: Epoch 1 regains ownership with exact (5 GiB, 2 GiB),
        // and Epoch 2's predecessor snapshot is cleared.
        let w3 = platform::private::MeasuredWindow::enter(
            background,
            device,
            StorageTag::Process,
            5 << 30,
        )
        .unwrap();
        w3.settle_total(5 << 30).unwrap();
        drop(priv2);
        guard2.retire(background);
        drop(slot2);
        assert_eq!(totals_by_tag(&slot1.this), (5 << 30, 2 << 30));
        assert_eq!(
            hub.co_resident_predecessor(2),
            CoResidentPredecessor::default()
        );

        // Also verify the normal handoff path where Epoch 1 retires while Epoch 2 survives: once
        // Epoch 1 drops, Epoch 2 is now solo and its co-resident predecessor snapshot must clear to
        // zero immediately.
        let slot2b = connect_slot(2, claim2);
        let guard2b = hub
            .register_slot(background, 2, Arc::clone(&slot2b))
            .unwrap()
            .unwrap();
        assert_eq!(
            hub.co_resident_predecessor(2),
            CoResidentPredecessor {
                process: (5 << 30) - baseline_ctx,
            }
        );
        drop(priv1);
        guard1.retire(background);
        drop(slot1);
        assert_eq!(
            hub.co_resident_predecessor(2),
            CoResidentPredecessor::default(),
            "surviving epoch 2 must clear predecessor snapshot once epoch 1 retires"
        );

        // Final slot unwinds cleanly.
        guard2b.retire(background);
        drop(slot2b);
    });
}

/// With three co-resident epochs `[E1, E2, E3]` sharing one OS process, retiring either `E1` first
/// (leaving `[E2, E3]`) or `E2` first (leaving `[E1, E3]`) must subtract only the retired epoch's
/// marginal driver footprint from `E3`'s predecessor snapshot so `alone` sizing
/// neither retains retired bytes nor under-counts the still-resident older epoch.
#[test]
fn three_epoch_predecessor_tracking_subtracts_marginal_footprint_on_out_of_order_retirement() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    platform::background::run(platform::Admission::Immediate, |background| {
        let baseline = 512 * MIB;
        let e1_proc = 2 * GIB;
        let e1_priv = GIB;
        let e2_proc = GIB;
        let e2_priv = 512 * MIB;

        let run_scenario = |device: DeviceId, gpu_byte: u8, retire_e1_first: bool| {
            let server = StorageServer::start();
            let gpu = [gpu_byte; 16];
            let total = 32 * GIB;
            let limit = 24 * GIB;
            let scope = Scope {
                deployment: DEPLOYMENT.into(),
                group: "model".into(),
                rank: 0,
            };

            let mut head = Client::connect(
                &server.socket,
                Role::Head {
                    deployment: DEPLOYMENT.into(),
                    epoch: 1,
                    generation: 1,
                    claim: None,
                },
            )
            .unwrap();
            let claim1 = head
                .claim(Claimant::Head, 0, vec![scope.clone()], Vec::new())
                .unwrap();
            let claim2 = head
                .claim(Claimant::Head, 0, vec![scope.clone()], Vec::new())
                .unwrap();
            let claim3 = head
                .claim(Claimant::Head, 0, vec![scope.clone()], Vec::new())
                .unwrap();

            let connect_slot = |epoch: u64, claim: ::storage::Claim| -> Arc<ServingAccounting> {
                let role = Role::Worker {
                    scope: scope.clone(),
                    generation: epoch,
                    claim,
                    epoch,
                };
                let main = Client::connect(&server.socket, role.clone()).unwrap();
                let this = Arc::new(
                    StorageClient::over(
                        main,
                        DEPLOYMENT.into(),
                        Some(scope.clone()),
                        epoch,
                        None,
                        false,
                        StorageContext::default(),
                    )
                    .unwrap(),
                );
                let _ = this
                    .inner
                    .transport
                    .reserve(gpu, total, Some(limit), None, Vec::new());
                let dedicated =
                    FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                        .unwrap();
                Arc::new(ServingAccounting {
                    this,
                    tag: StorageTag::Private,
                    gpu,
                    total,
                    client: dedicated,
                    ledger: Mutex::new(DeltaLedger::default()),
                    raising: Mutex::new(()),
                    scope: None,
                })
            };

            let hub = Arc::new(DeviceAccounting {
                device,
                slots: Mutex::new(Vec::new()),
                window_holder: Mutex::new(None),
                platform_guard: Mutex::new(None),
                ledger: Mutex::new(DeltaLedger::default()),
                raising: Mutex::new(()),
                predecessor: Mutex::new(PredecessorTracking::default()),
            });

            // E1 starts: baseline + e1_proc, e1_priv.
            let slot1 = connect_slot(1, claim1);
            let guard1 = hub
                .register_slot(background, 1, Arc::clone(&slot1))
                .unwrap()
                .unwrap();
            hub.record_baseline_process(baseline);
            let priv1 = platform::private::reserve(
                device,
                e1_priv,
                platform::private::NvmlPresence::Counted,
            )
            .unwrap();
            let w1 = platform::private::MeasuredWindow::enter(
                background,
                device,
                StorageTag::Process,
                baseline + e1_proc,
            )
            .unwrap();
            w1.settle_total(baseline + e1_proc).unwrap();

            // E2 starts over E1, then adds e2_proc and e2_priv.
            let slot2 = connect_slot(2, claim2);
            let guard2 = hub
                .register_slot(background, 2, Arc::clone(&slot2))
                .unwrap()
                .unwrap();
            assert_eq!(
                hub.co_resident_predecessor(2),
                CoResidentPredecessor { process: e1_proc }
            );
            let priv2 = platform::private::reserve(
                device,
                e2_priv,
                platform::private::NvmlPresence::Counted,
            )
            .unwrap();
            let w2 = platform::private::MeasuredWindow::enter(
                background,
                device,
                StorageTag::Process,
                baseline + e1_proc + e2_proc,
            )
            .unwrap();
            w2.settle_total(baseline + e1_proc + e2_proc).unwrap();

            // E3 starts over [E1, E2].
            let slot3 = connect_slot(3, claim3);
            let guard3 = hub
                .register_slot(background, 3, Arc::clone(&slot3))
                .unwrap()
                .unwrap();
            assert_eq!(
                hub.co_resident_predecessor(3),
                CoResidentPredecessor {
                    process: e1_proc + e2_proc,
                }
            );

            if retire_e1_first {
                // Retire E1 first -> [E2, E3]: E2 becomes solo-oldest (0 pred), E3 sees only E2.
                drop(priv1);
                guard1.retire(background);
                drop(slot1);
                assert_eq!(
                    hub.co_resident_predecessor(2),
                    CoResidentPredecessor::default()
                );
                assert_eq!(
                    hub.co_resident_predecessor(3),
                    CoResidentPredecessor { process: e2_proc }
                );
                // Retire E2 next -> [E3] solo: E3 clears to 0.
                drop(priv2);
                guard2.retire(background);
                drop(slot2);
                assert_eq!(
                    hub.co_resident_predecessor(3),
                    CoResidentPredecessor::default()
                );
            } else {
                // Retire E2 first -> [E1, E3]: E2 cleared, E3 sees only E1.
                drop(priv2);
                guard2.retire(background);
                drop(slot2);
                assert_eq!(
                    hub.co_resident_predecessor(2),
                    CoResidentPredecessor::default()
                );
                assert_eq!(
                    hub.co_resident_predecessor(3),
                    CoResidentPredecessor { process: e1_proc }
                );
                // Retire E1 next -> [E3] solo: E3 clears to 0.
                drop(priv1);
                guard1.retire(background);
                drop(slot1);
                assert_eq!(
                    hub.co_resident_predecessor(3),
                    CoResidentPredecessor::default()
                );
            }

            guard3.retire(background);
            drop(slot3);
        };

        run_scenario(DeviceId(921), 0xA1, true);
        run_scenario(DeviceId(922), 0xA2, false);
    });
}

/// When the last serving slot on a device exits while cross-epoch resident private allocations
/// (such as `SlabPool` backing slabs) remain alive in `platform::private`, `DeviceAccounting`
/// must reset its `DeltaLedger` upon last-slot exit so a subsequent epoch re-registration on the
/// same `DeviceAccounting` hub books the resident bytes exactly once (never double-counting) and
/// releasing the resident allocation afterwards returns both `hub.ledger` and Storage Server to `0`.
#[test]
fn last_slot_exit_and_reregistration_never_double_counts_resident_private_allocations() {
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let gpu = [0x9B_u8; 16];
        let total = 32_u64 << 30;
        let limit = 24_u64 << 30;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // High synthetic device ordinal isolated from other tests and any real CUDA device.
        let device = DeviceId(919);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated =
                FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                    .unwrap();
            let storage_client = Arc::new(
                StorageClient::over(
                    main,
                    DEPLOYMENT.into(),
                    Some(scope.clone()),
                    epoch,
                    None,
                    false,
                    StorageContext::default(),
                )
                .unwrap(),
            );
            lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: dedicated,
                ledger: Mutex::new(DeltaLedger::default()),
                raising: Mutex::new(()),
                scope: None,
            })
        };

        let private_total = |client: &StorageClient| -> u64 {
            let quota = client
                .usage_raw(vec![gpu])
                .unwrap()
                .quotas
                .into_iter()
                .next()
                .unwrap();
            quota
                .reservations
                .iter()
                .filter(|item| item.tag == StorageTag::Private)
                .map(|item| item.bytes)
                .sum()
        };

        let hub = DeviceAccounting::for_device(device);

        // Epoch 1 registers, allocates a 2 GiB resident cross-epoch `PrivateReservation` plus a
        // transient 1 GiB reservation that drops before Epoch 1 exits.
        let slot1 = connect_slot(1, claim1);
        let guard1 = hub
            .register_slot(background, 1, Arc::clone(&slot1))
            .unwrap()
            .unwrap();
        let resident =
            platform::private::reserve(device, 2 << 30, platform::private::NvmlPresence::Counted)
                .unwrap();
        let transient =
            platform::private::reserve(device, 1 << 30, platform::private::NvmlPresence::Counted)
                .unwrap();
        assert_eq!(private_total(&slot1.this), 3 << 30);

        drop(transient);
        platform::private::flush_releases(background);
        assert_eq!(private_total(&slot1.this), 2 << 30);

        // Last slot (Epoch 1) exits while `resident` remains alive across the epoch boundary.
        guard1.retire(background);
        drop(slot1);
        assert_eq!(
            platform::private::reserved_bytes(device),
            2 << 30,
            "resident allocation must remain tracked by platform::private across epoch restart"
        );

        // Epoch 2 re-registers on the SAME `DeviceAccounting` hub: `install_backend` replays the
        // 2 GiB resident delta onto the freshly reset `hub.ledger`, so Storage Server must show
        // exactly 2 GiB (never 4 GiB double-counting).
        let slot2 = connect_slot(2, claim2);
        let guard2 = hub
            .register_slot(background, 2, Arc::clone(&slot2))
            .unwrap()
            .unwrap();
        assert_eq!(
            private_total(&slot2.this),
            2 << 30,
            "re-registration after last-slot exit must not double-count resident private bytes"
        );

        // Releasing the resident allocation under Epoch 2 must return Storage Server cleanly to 0.
        drop(resident);
        platform::private::flush_releases(background);
        assert_eq!(private_total(&slot2.this), 0);

        guard2.retire(background);
        drop(slot2);
    });
}

/// Two epochs that share one OS process each book the private storage their threads create in
/// their serving private scopes under their own epoch, whichever epoch registered last, and a
/// release from another thread lowers the epoch that booked it. The older epoch's raise that does
/// not fit is answered as its own at once: no epoch older than it can give the bytes, so the
/// Storage Server refuses it instead of reclaiming from the older epoch on the newer epoch's
/// behalf, which is what a promotion of the older epoch in a rollback asks.
#[test]
fn coresident_epochs_book_their_own_private_storage_and_an_older_raise_is_answered() {
    use std::sync::mpsc;
    use std::time::Duration;

    use platform::private::{NvmlPresence, PrivateScope};
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    const GIB: u64 = 1 << 30;

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let gpu = [0x9C_u8; 16];
        let total = 32 * GIB;
        let limit = 24 * GIB;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // High synthetic device ordinal isolated from other tests and any real CUDA device.
        let device = DeviceId(923);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot =
            |epoch: u64, claim: Claim, private: &PrivateScope| -> Arc<ServingAccounting> {
                let role = Role::Worker {
                    scope: scope.clone(),
                    generation: epoch,
                    claim,
                    epoch,
                };
                let mut main = Client::connect(&server.socket, role.clone()).unwrap();
                main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
                let dedicated =
                    FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                        .unwrap();
                let storage_client = Arc::new(
                    StorageClient::over(
                        main,
                        DEPLOYMENT.into(),
                        Some(scope.clone()),
                        epoch,
                        None,
                        false,
                        StorageContext::default(),
                    )
                    .unwrap(),
                );
                lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
                Arc::new(ServingAccounting {
                    this: storage_client,
                    tag: StorageTag::Private,
                    gpu,
                    total,
                    client: dedicated,
                    ledger: Mutex::new(DeltaLedger::default()),
                    raising: Mutex::new(()),
                    scope: Some(private.clone()),
                })
            };

        // The Private bytes the Storage Server books under `epoch` on the GPU.
        let private_of = |client: &StorageClient, epoch: u64| -> u64 {
            let quota = client
                .usage_raw(vec![gpu])
                .unwrap()
                .quotas
                .into_iter()
                .next()
                .unwrap();
            quota
                .reservations
                .iter()
                .filter(|item| item.tag == StorageTag::Private && item.epochs == [epoch])
                .map(|item| item.bytes)
                .sum()
        };

        let hub = Arc::new(DeviceAccounting {
            device,
            slots: Mutex::new(Vec::new()),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
            ledger: Mutex::new(DeltaLedger::default()),
            raising: Mutex::new(()),
            predecessor: Mutex::new(PredecessorTracking::default()),
        });
        let scope1 = PrivateScope::serving();
        let scope2 = PrivateScope::serving();

        // Epoch 1 registers and creates 2 GiB of private storage in its own scope.
        let slot1 = connect_slot(1, claim1, &scope1);
        let (guard1, priv1) = {
            let _entered = scope1.enter();
            let guard = hub
                .register_slot(background, 1, Arc::clone(&slot1))
                .unwrap()
                .unwrap();
            let reservation =
                platform::private::reserve(device, 2 * GIB, NvmlPresence::Counted).unwrap();
            (guard, reservation)
        };

        // Epoch 2 registers over it in the same process and creates 3 GiB in its own scope.
        let slot2 = connect_slot(2, claim2, &scope2);
        let (guard2, priv2) = {
            let _entered = scope2.enter();
            let guard = hub
                .register_slot(background, 2, Arc::clone(&slot2))
                .unwrap()
                .unwrap();
            let reservation =
                platform::private::reserve(device, 3 * GIB, NvmlPresence::Counted).unwrap();
            (guard, reservation)
        };
        assert_eq!(private_of(&slot2.this, 1), 2 * GIB);
        assert_eq!(private_of(&slot2.this, 2), 3 * GIB);

        // Epoch 1 asks for more than the quota holds. The bound on the wait only turns a hang of the
        // test into a failure; the Storage Server answers at once.
        let (answered_tx, answered_rx) = mpsc::channel();
        let raising_scope = scope1.clone();
        std::thread::spawn(move || {
            let _entered = raising_scope.enter();
            let answer = platform::private::reserve(device, limit, NvmlPresence::Counted).map(drop);
            let _ = answered_tx.send(answer);
        });
        let answer = answered_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the older epoch's raise is answered");
        assert!(
            matches!(&answer, Err(error) if error.is_quota()),
            "the older epoch's raise must be refused for its quota, got {answer:?}"
        );
        assert_eq!(private_of(&slot2.this, 1), 2 * GIB);

        // A release on another thread lowers the epoch that booked the storage.
        std::thread::spawn(move || drop(priv1)).join().unwrap();
        platform::private::flush_releases(background);
        assert_eq!(private_of(&slot2.this, 1), 0);
        assert_eq!(private_of(&slot2.this, 2), 3 * GIB);

        drop(priv2);
        platform::private::flush_releases(background);
        assert_eq!(private_of(&slot2.this, 2), 0);

        // Private storage created by a thread in no scope is booked under the newest epoch, with the
        // epoch's own private storage.
        let process_private =
            platform::private::reserve(device, GIB, NvmlPresence::Counted).unwrap();
        assert_eq!(private_of(&slot2.this, 2), GIB);
        drop(process_private);
        platform::private::flush_releases(background);
        assert_eq!(private_of(&slot2.this, 2), 0);
        guard1.retire(background);
        drop(slot1);
        guard2.retire(background);
        drop(slot2);
    });
}

/// When the newest of two epochs that share one OS process retires and the older one survives, as
/// a rollback ends its target, the process's driver memory (`StorageTag::Process`) stays booked at
/// the Storage Server, now under the surviving epoch. The retiring epoch's own thread retires it
/// inside the epoch's serving private scope, whose accounting ends with the epoch, so the
/// survivor's booking must not depend on the scope the retiring thread runs in.
#[test]
fn the_process_driver_memory_stays_booked_when_the_newest_coresident_epoch_retires() {
    use platform::private::{MeasuredWindow, PrivateScope};
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    const GIB: u64 = 1 << 30;
    // The process's driver memory the newest epoch settles before it retires.
    const PROCESS: u64 = 3 * GIB;

    let server = StorageServer::start();
    let gpu = [0x9D_u8; 16];
    let total = 32 * GIB;
    let limit = 24 * GIB;
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model".into(),
        rank: 0,
    };
    // High synthetic device ordinal isolated from other tests and any real CUDA device.
    let device = DeviceId(924);

    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: 1,
            generation: 1,
            claim: None,
        },
    )
    .unwrap();
    let claim1 = head
        .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
        .unwrap();
    let claim2 = head
        .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
        .unwrap();

    let connect_slot =
        |epoch: u64, claim: Claim, private: &PrivateScope| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated =
                FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                    .unwrap();
            let storage_client = Arc::new(
                StorageClient::over(
                    main,
                    DEPLOYMENT.into(),
                    Some(scope.clone()),
                    epoch,
                    None,
                    false,
                    StorageContext::default(),
                )
                .unwrap(),
            );
            lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: dedicated,
                ledger: Mutex::new(DeltaLedger::default()),
                raising: Mutex::new(()),
                scope: Some(private.clone()),
            })
        };

    // The Process bytes the Storage Server books under `epoch` on the GPU.
    let process_of = |client: &StorageClient, epoch: u64| -> u64 {
        let quota = client
            .usage_raw(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        quota
            .reservations
            .iter()
            .filter(|item| item.tag == StorageTag::Process && item.epochs == [epoch])
            .map(|item| item.bytes)
            .sum()
    };

    let hub = Arc::new(DeviceAccounting {
        device,
        slots: Mutex::new(Vec::new()),
        window_holder: Mutex::new(None),
        platform_guard: Mutex::new(None),
        ledger: Mutex::new(DeltaLedger::default()),
        raising: Mutex::new(()),
        predecessor: Mutex::new(PredecessorTracking::default()),
    });
    let scope1 = PrivateScope::serving();
    let scope2 = PrivateScope::serving();

    platform::background::run(platform::Admission::Immediate, |background| {
        let slot1 = connect_slot(1, claim1, &scope1);
        let guard1 = {
            let _entered = scope1.enter();
            hub.register_slot(background, 1, Arc::clone(&slot1))
                .unwrap()
                .unwrap()
        };
        let slot2 = connect_slot(2, claim2, &scope2);
        let guard2 = {
            let _entered = scope2.enter();
            let guard = hub
                .register_slot(background, 2, Arc::clone(&slot2))
                .unwrap()
                .unwrap();
            // The newest epoch's thread settles the process's driver memory, which the newest epoch
            // books for the whole process.
            MeasuredWindow::enter(
                background,
                device,
                platform::private::StorageTag::Process,
                PROCESS,
            )
            .unwrap()
            .settle_total(PROCESS)
            .unwrap();
            guard
        };
        assert_eq!(process_of(&slot1.this, 2), PROCESS);
        assert_eq!(process_of(&slot1.this, 1), 0);

        // The newest epoch retires on its own thread, inside its serving private scope.
        {
            let _entered = scope2.enter();
            guard2.retire(background);
        }
        assert_eq!(process_of(&slot1.this, 2), 0);
        assert_eq!(process_of(&slot1.this, 1), PROCESS);

        drop(slot2);
        guard1.retire(background);
        drop(slot1);
    });
}

/// Verifies that a single [`StorageClient`] connection runs concurrent RPCs and unsolicited
/// server events (`Event::Reclaim`, `Event::LocalCopy`) in full duplex without lock
/// inversion or head-of-line blocking: while RPC #1 (`Request::List`) is held unanswered on
/// the server, unsolicited events still wake `recv_event()` and RPC #2 (`LocalCopyDone`) on a
/// cloned handle completes immediately before RPC #1 is answered.
#[test]
fn full_duplex_concurrent_rpcs_and_unsolicited_events_do_not_block_each_other() {
    use std::os::unix::net::UnixListener;
    use storage::protocol::{
        ClientMessage, Event, Listing, Request, Response, ServerMessage, Welcome,
    };

    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("mock-storage.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let gpu = [0xAB_u8; 16];
    let server_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut conn = Connection::new(stream).unwrap();

        let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Hello");
        };
        conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
            &hello,
            storage::protocol::VERSIONS.newest(),
        )))
        .unwrap();

        // Receive RPC #1 (`List`) and hold it unanswered until RPC #2 completes.
        let (
            ClientMessage::Request {
                id: list_id,
                request: Request::List,
            },
            _,
        ) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Request::List");
        };

        // Push unsolicited `Event::Reclaim` and `Event::LocalCopy` while RPC #1 is in flight.
        conn.deliver(&ServerMessage::Event(Event::Reclaim {
            gpu,
            bytes: 64 << 20,
        }))
        .unwrap();
        conn.deliver(&ServerMessage::Event(Event::LocalCopy {
            number: 42,
            spans: Vec::new(),
            background: false,
        }))
        .unwrap();

        // Receive RPC #2 (`LocalCopyDone`) from a second caller on the same `StorageClient`
        // and reply out-of-order BEFORE answering RPC #1.
        let (
            ClientMessage::Request {
                id: done_id,
                request:
                    Request::LocalCopyDone {
                        number: 42,
                        ok: true,
                        fallback: false,
                    },
            },
            _,
        ) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Request::LocalCopyDone");
        };
        conn.deliver(&ServerMessage::Response {
            id: done_id,
            response: Response::LocalCopyNoted,
        })
        .unwrap();

        // Now answer RPC #1.
        conn.deliver(&ServerMessage::Response {
            id: list_id,
            response: Response::Listing(Box::new(Listing {
                tensors: Vec::new(),
                device_bytes: Vec::new(),
                host_bytes: Vec::new(),
                deployments: Vec::new(),
                connector: false,
                children: Vec::new(),
                transfer: None,
                quotas: Vec::new(),
                buffer_pools: Vec::new(),
            })),
        })
        .unwrap();
    });

    let head =
        StorageClient::connect_head(&sock, "dep", 1, 1, [1_u8; 16], StorageContext::default())
            .unwrap();

    // Thread 1 blocks on RPC #1 (`List`) while thread 2 consumes events and completes RPC #2.
    let head_rpc1 = head.clone();
    let rpc1_thread = std::thread::spawn(move || head_rpc1.list("in-flight list"));

    match head.recv_event() {
        Some(Event::Reclaim {
            gpu: got_gpu,
            bytes: got_bytes,
        }) => {
            assert_eq!(got_gpu, gpu);
            assert_eq!(got_bytes, 64 << 20);
        }
        other => panic!("expected Event::Reclaim while RPC #1 is in flight, got {other:?}"),
    }
    match head.recv_event() {
        Some(Event::LocalCopy { number: 42, .. }) => {}
        other => panic!("expected Event::LocalCopy while RPC #1 is in flight, got {other:?}"),
    }

    // Complete RPC #2 on the same `StorageClient` while RPC #1 is still unanswered.
    head.submit_local_copy_done(42, true, false)
        .unwrap()
        .wait()
        .unwrap();

    // Now RPC #1 completes cleanly.
    let listing = rpc1_thread.join().unwrap().unwrap();
    assert!(listing.tensors.is_empty());
    server_thread.join().unwrap();
}

/// Verifies that server disconnect immediately fails all in-flight RPCs and wakes any thread
/// blocked in `recv_event()` without hanging.
#[test]
fn full_duplex_disconnect_fails_inflight_rpcs_and_wakes_event_waiters() {
    use std::os::unix::net::UnixListener;
    use storage::protocol::{ClientMessage, Request, ServerMessage, Welcome};

    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("mock-disconnect.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let server_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut conn = Connection::new(stream).unwrap();
        let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Hello");
        };
        conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
            &hello,
            storage::protocol::VERSIONS.newest(),
        )))
        .unwrap();
        let (
            ClientMessage::Request {
                request: Request::List,
                ..
            },
            _,
        ) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Request::List");
        };
        // Drop socket without replying.
        drop(conn);
    });

    let head =
        StorageClient::connect_head(&sock, "dep", 1, 1, [2_u8; 16], StorageContext::default())
            .unwrap();
    let head_events = head.clone();
    let event_thread = std::thread::spawn(move || head_events.recv_event());

    let result = head.list("disconnecting list");
    assert!(result.is_err(), "disconnect must fail in-flight RPC");
    assert!(
        event_thread.join().unwrap().is_none(),
        "disconnect must wake recv_event() with None"
    );
    server_thread.join().unwrap();
}

/// Verifies P0-1: cloning `Arc<AccountingGuard>` from a temporary loader struct into a retained
/// session owner (`LoadedRank.private -> GoldenRank.private`) keeps the isolated `PrivateScope`'s
/// `SanitizerAccounting` hook registered and booking every allocation after the loader drops, and
/// cleanly unregisters + zeroes reservations only when the retained session guard drops last.
#[test]
fn sanitizer_accounting_guard_survives_loader_drop_when_cloned_into_session_owner() {
    use platform::private::{NvmlPresence, PrivateScope};
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::accounting::{AccountingGuard, SanitizerAccounting};

    const MIB: u64 = 1024 * 1024;
    const GPU_TOTAL: u64 = 100 * MIB;
    platform::background::run(platform::Admission::Immediate, |background| {
        let gpu = [0xB6_u8; 16];
        let dev = DeviceId(9_102);

        let server = StorageServer::start();
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let scope_id = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model-0".into(),
            rank: 0,
        };
        let claim = head
            .claim(Claimant::Head, 1, vec![scope_id.clone()], Vec::new())
            .unwrap();
        let sanitizer_client = Client::connect(
            &server.socket,
            Role::Worker {
                scope: scope_id,
                generation: 2,
                claim,
                epoch: 1,
            },
        )
        .unwrap();
        let full_duplex = FullDuplex::from_client(sanitizer_client, false).unwrap();
        let backend = Arc::new(SanitizerAccounting::new(gpu, GPU_TOTAL, full_duplex, None));

        let private_scope = PrivateScope::new();
        let _entered = private_scope.enter();

        let platform_guard = platform::private::register(
            dev,
            Arc::clone(&backend) as Arc<dyn platform::private::StorageAccounting>,
        )
        .unwrap();
        let loader_private = Some(Arc::new(AccountingGuard::sanitizer(
            platform_guard,
            Arc::clone(&backend),
        )));

        // Simulate `init_golden_ranks` cloning `rank.private` into `GoldenRank.private`, then
        // `Session::load` returning and dropping local `loaded`.
        let session_private = loader_private.clone();
        drop(loader_private);

        // Isolated `PrivateScope` MUST remain registered and book every allocation at its size.
        assert!(platform::private::is_registered(dev));
        let booked = platform::private::reserve(dev, 16 * MIB, NvmlPresence::Counted)
            .expect("the reservation is booked through the retained hook");
        assert_eq!(
            service::lock(&backend.ledger).delta.committed_bytes(),
            16 * MIB
        );
        drop(booked);

        // Retiring the session's retained `AccountingGuard` unregisters the scope hook and
        // zeroes `StorageTag::Sanitizer`.
        if let Some(guard) = &session_private {
            guard.retire(background);
        }
        drop(session_private);
        assert!(!platform::private::is_registered(dev));
        assert_eq!(service::lock(&backend.ledger).delta.committed_bytes(), 0);
        assert_eq!(service::lock(&backend.ledger).driver_bytes, 0);
        assert_eq!(service::lock(&backend.ledger).explicit_bytes, 0);
    });
}

/// Verifies against a real `StorageServer`:
/// - `StorageClient::reserve_sanitizer` routes through the registered single-owner
///   `SanitizerAccounting` connection (one `ClientId` / `WindowOwner` for private deltas,
///   measurement windows, and explicit reservations).
/// - `end_window` books the measured driver bytes at their exact size beside the private bytes
///   and exits the Storage Server's exclusive GPU measurement window.
/// - A sibling connection's `window_begin` / `window_end` and a zeroing `reserve_sanitizer`
///   then succeed without deadlocking behind a leaked window.
#[test]
fn sanitizer_single_connection_books_measured_bytes_and_releases_the_window() {
    use platform::private::StorageAccounting as _;
    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use super::accounting::SanitizerAccounting;

    const MIB: u64 = 1024 * 1024;
    const GPU_TOTAL: u64 = 100 * MIB;
    let gpu = [0xC7_u8; 16];
    let dev = DeviceId(9_103);

    let server = StorageServer::start();
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: 1,
            generation: 1,
            claim: None,
        },
    )
    .unwrap();
    let scope_id = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model-0".into(),
        rank: 0,
    };
    let claim = head
        .claim(Claimant::Head, 1, vec![scope_id.clone()], Vec::new())
        .unwrap();

    // Open the sanitizer rank's `StorageClient` plus its single-owner `SanitizerAccounting`
    // connection, and a separate sibling connection simulating live serving on the same GPU.
    let launch = StorageLaunch {
        socket: server.socket.display().to_string(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: 1,
        standby: false,
        standby_storage: proto::request::StandbyStorage::default(),
    };
    let rank_client =
        StorageClient::connect_rank(&launch, "model-0", 0, 2, StorageContext::default()).unwrap();
    let dedicated_raw = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope_id.clone(),
            generation: 2,
            claim,
            epoch: 1,
        },
    )
    .unwrap();
    let dedicated = FullDuplex::from_client(dedicated_raw, false).unwrap();
    let accounting = Arc::new(SanitizerAccounting::new(gpu, GPU_TOTAL, dedicated, None));
    rank_client.bind_sanitizer_accounting_for_test(dev, &accounting);

    let sibling_raw = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope_id,
            generation: 1,
            claim,
            epoch: 1,
        },
    )
    .unwrap();
    let sibling = FullDuplex::from_client(sibling_raw, false).unwrap();

    // 1. Pre-book 10 MiB private + 16 MiB explicit via the unified `StorageClient::reserve_sanitizer`.
    accounting.apply_delta(dev, 1, (10 * MIB) as i64).unwrap();
    rank_client
        .reserve_sanitizer(dev, 16 * MIB)
        .expect("explicit reservation routes through single-owner SanitizerAccounting");
    assert_eq!(service::lock(&accounting.ledger).explicit_bytes, 16 * MIB);

    // 2. Open a measurement window and settle 30 MiB driver bytes: the sanitizer holds
    //    `10 + 30 = 40 MiB`, booked at that exact size.
    accounting.begin_window(dev).unwrap();
    accounting
        .end_window(dev, StorageTag::Sanitizer, 30 * MIB)
        .expect("measured driver bytes are booked");
    assert_eq!(service::lock(&accounting.ledger).driver_bytes, 30 * MIB);

    // 3. A sibling connection on the same GPU immediately enters and exits its own measurement
    //    window: the sanitizer's `end_window` released `window_holder`.
    sibling
        .window_begin(gpu)
        .expect("sibling window_begin must not deadlock");
    sibling
        .window_end(gpu, GPU_TOTAL, StorageTag::Process, 4 * MIB)
        .expect("sibling window_end succeeds cleanly");

    // 4. Zeroing the explicit reservation returns the sanitizer to what its allocations and
    //    measured growth hold, with zero self-deadlock.
    rank_client
        .reserve_sanitizer(dev, 0)
        .expect("zeroing explicit sanitizer reservation succeeds immediately");
    assert_eq!(service::lock(&accounting.ledger).explicit_bytes, 0);

    accounting.clear_reservations();
    let _ = sibling.reserve(gpu, GPU_TOTAL, None, None, vec![(StorageTag::Process, 0)]);
}

/// A serving epoch's KV cache fills its GPU, so the Storage Server refuses a raise of the
/// sanitizer's storage for want of the GPU's room. The sanitizer that verifies the epoch's
/// generation then asks the epoch's own reclaim pass for exactly the bytes the raise adds, and
/// the raise is made once more once the room is made; when the epoch cannot give the room back
/// (its running requests hold the tail), the refusal states both and nothing is committed.
#[test]
fn a_sanitizer_raise_refused_for_room_takes_it_from_the_serving_epoch() {
    use std::collections::BTreeMap;
    use std::os::unix::net::UnixListener;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use platform::private::StorageAccounting as _;
    use storage::protocol::{ClientMessage, ErrorKind, Request, Response, ServerMessage, Welcome};

    use super::accounting::SanitizerAccounting;

    const MIB: u64 = 1024 * 1024;
    const GPU_TOTAL_BYTES: u64 = 1024 * MIB;
    let gpu = [0xE9_u8; 16];
    let dev = DeviceId(9_105);

    // The Storage Server's side: the GPU's free room for the sanitizer, which the serving epoch's
    // own reclaim pass widens by the bytes it gives back. It admits a statement of the
    // sanitizer's storage within that room and refuses one past it, as `DeviceBound` does.
    let room = Arc::new(AtomicU64::new(64 * MIB));
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("sanitizer-room.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    // Each accounting connection is served on its own thread, as the Storage Server serves its
    // clients at once.
    let served = Arc::clone(&room);
    let serve = |stream: std::os::unix::net::UnixStream, served: Arc<AtomicU64>| {
        let mut conn = Connection::new(stream).unwrap();
        let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Hello");
        };
        conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
            &hello,
            storage::protocol::VERSIONS.newest(),
        )))
        .unwrap();
        while let Ok((ClientMessage::Request { id, request }, _)) =
            conn.recv_next_with::<ClientMessage>()
        {
            let Request::Quota { reservations, .. } = request else {
                panic!("unexpected request: {request:?}");
            };
            let bytes = reservations
                .iter()
                .find(|(tag, _)| *tag == StorageTag::Sanitizer)
                .map_or(0, |&(_, bytes)| bytes);
            let response = if bytes <= served.load(Ordering::SeqCst) {
                Response::Usage(storage::protocol::Usage::default())
            } else {
                Response::Error {
                    kind: ErrorKind::Quota,
                    message: "the storage would take the GPU's usage past its calibrated room"
                        .into(),
                }
            };
            conn.deliver(&ServerMessage::Response { id, response })
                .unwrap();
        }
    };
    let server = std::thread::spawn(move || {
        let connections: Vec<_> = (0..2)
            .map(|_| {
                let (stream, _) = listener.accept().unwrap();
                let served = Arc::clone(&served);
                std::thread::spawn(move || serve(stream, served))
            })
            .collect();
        for connection in connections {
            connection.join().unwrap();
        }
    });
    let connect = || {
        let client = Client::connect(
            &socket,
            Role::Worker {
                scope: Scope {
                    deployment: "room".into(),
                    group: "model-0".into(),
                    rank: 0,
                },
                generation: 2,
                claim: storage::Claim([0; 16]),
                epoch: 1,
            },
        )
        .unwrap();
        FullDuplex::from_client(client, false).unwrap()
    };

    // The serving epoch gives back its tail: it records what it was asked for (bytes by GPU
    // UUID, one map per request) and widens the GPU's room by it.
    type Asked = Vec<BTreeMap<[u8; 16], u64>>;
    let asked: Arc<Mutex<Asked>> = Arc::default();
    let (asked_by, widened) = (Arc::clone(&asked), Arc::clone(&room));
    let accounting = SanitizerAccounting::new(
        gpu,
        GPU_TOTAL_BYTES,
        connect(),
        Some(Arc::new(move |devices: BTreeMap<[u8; 16], u64>| {
            widened.fetch_add(devices.values().sum::<u64>(), Ordering::SeqCst);
            service::lock(&asked_by).push(devices);
            Ok(())
        })),
    );

    // 48 MiB fit the free room; raising to 80 MiB does not, so the epoch is asked for exactly the
    // 32 MiB the raise adds, and the raise is made.
    accounting.apply_delta(dev, 1, (48 * MIB) as i64).unwrap();
    assert!(service::lock(&asked).is_empty());
    accounting.apply_delta(dev, 2, (32 * MIB) as i64).unwrap();
    assert_eq!(
        *service::lock(&asked),
        vec![BTreeMap::from([(gpu, 32 * MIB)])]
    );
    assert_eq!(
        service::lock(&accounting.ledger).delta.committed_bytes(),
        80 * MIB
    );

    // An epoch whose running requests hold its tail cannot make the room: the raise is refused
    // with both statements, and the sanitizer keeps what it held.
    let pinned = SanitizerAccounting::new(
        gpu,
        GPU_TOTAL_BYTES,
        connect(),
        Some(Arc::new(|_: BTreeMap<[u8; 16], u64>| {
            Err("running requests hold 7340032 bytes of its tail".to_owned())
        })),
    );
    pinned.apply_delta(dev, 1, (96 * MIB) as i64).unwrap();
    let refused = pinned
        .apply_delta(dev, 2, (16 * MIB) as i64)
        .expect_err("a raise the epoch cannot make room for is refused");
    assert!(refused.is_quota(), "{refused}");
    let statement = refused.to_string();
    assert!(
        statement.contains("past its calibrated room"),
        "{statement}"
    );
    assert!(
        statement.contains("running requests hold 7340032 bytes"),
        "{statement}"
    );
    assert_eq!(
        service::lock(&pinned.ledger).delta.committed_bytes(),
        96 * MIB
    );

    drop((accounting, pinned));
    server.join().unwrap();
}

/// Verifies RAII `SegmentAllocationTxn` releases every allocated storage ID on uncommitted drop
/// and on failed `commit()`, while never issuing a rollback `Put` after a committed `put()`.
#[test]
fn segment_allocation_txn_rolls_back_allocated_ids_on_drop_and_put_error_only() {
    use std::os::unix::net::UnixListener;
    use storage::protocol::{ClientMessage, ErrorKind, Request, Response, ServerMessage, Welcome};

    platform::background::run(platform::Admission::Immediate, |background| {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("mock-seg-txn.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = Connection::new(stream).unwrap();
            let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Hello");
            };
            conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                storage::protocol::VERSIONS.newest(),
            )))
            .unwrap();

            let mut seen_puts: Vec<(Vec<u64>, usize)> = Vec::new();
            while let Ok((ClientMessage::Request { id, request }, _)) =
                conn.recv_next_with::<ClientMessage>()
            {
                match request {
                    Request::Put { storages, tensors } => {
                        let tensor_count = tensors.len();
                        seen_puts.push((storages.clone(), tensor_count));
                        // Fail the second Put (simulating a Storage Server error during commit) so
                        // `SegmentAllocationTxn::commit` must issue a rollback Put with empty tensors.
                        if seen_puts.len() == 2 {
                            conn.deliver(&ServerMessage::Response {
                                id,
                                response: Response::Error {
                                    kind: ErrorKind::Quota,
                                    message: "simulated put failure".into(),
                                },
                            })
                            .unwrap();
                        } else {
                            conn.deliver(&ServerMessage::Response {
                                id,
                                response: Response::Put,
                            })
                            .unwrap();
                        }
                    }
                    Request::List => {
                        conn.deliver(&ServerMessage::Response {
                            id,
                            response: Response::Listing(Box::new(storage::Listing {
                                tensors: Vec::new(),
                                device_bytes: Vec::new(),
                                host_bytes: Vec::new(),
                                deployments: Vec::new(),
                                connector: false,
                                children: Vec::new(),
                                transfer: None,
                                quotas: Vec::new(),
                                buffer_pools: Vec::new(),
                            })),
                        })
                        .unwrap();
                        break;
                    }
                    other => panic!("unexpected request: {other:?}"),
                }
            }
            seen_puts
        });

        let client =
            StorageClient::connect_head(&sock, "dep", 1, 1, [3_u8; 16], StorageContext::default())
                .unwrap();

        // Case 1: uncommitted Drop releases allocated storage IDs `[101, 102]`.
        {
            let mut txn = super::rpc::SegmentAllocationTxn::new(&client, background, &[], 2);
            txn.push_allocated_ids(&[101, 102]);
        }

        // Case 2: failed commit sends publish Put (`[201]`, 1 tensor) -> Quota error -> automatic
        // rollback Put (`[201]`, 0 tensors), and Drop does not double-free.
        {
            let mut txn = super::rpc::SegmentAllocationTxn::new(&client, background, &[], 1);
            txn.push_allocated_id(201);
            txn.push_tensor(super::byte_tensor(
                storage::Key([7_u8; 32]),
                "seg-201".into(),
                0,
                4096,
                storage::protocol::Sharing::Private,
            ));
            let err = txn.commit().expect_err("simulated quota error must fail");
            let chain = error_chain(&err);
            assert!(
                chain.contains("simulated put failure"),
                "unexpected error chain: {chain}"
            );
        }

        // Case 3: successful commit sends only the publish Put (`[301]`, 1 tensor) and Drop sends no
        // rollback Put.
        {
            let mut txn = super::rpc::SegmentAllocationTxn::new(&client, background, &[], 1);
            txn.push_allocated_id(301);
            txn.push_tensor(super::byte_tensor(
                storage::Key([8_u8; 32]),
                "seg-301".into(),
                0,
                4096,
                storage::protocol::Sharing::Private,
            ));
            txn.commit().expect("publish put succeeds");
        }

        // Sentinel RPC so the server exits cleanly after all Put RPCs are ordered.
        client.list("sentinel").unwrap();
        let seen_puts = server_thread.join().unwrap();
        assert_eq!(
            seen_puts,
            vec![
                (vec![101, 102], 0),
                (vec![201], 1),
                (vec![201], 0),
                (vec![301], 1),
            ]
        );
    });
}

/// Verifies `release_keys` keeps `local.retained` intact when Storage Server rejects `Unretain`,
/// and clears it only once `Unretain` succeeds.
#[test]
fn release_keys_error_preserves_local_ledger_until_unretain_succeeds() {
    use std::collections::BTreeSet;
    use std::os::unix::net::UnixListener;
    use storage::protocol::{ClientMessage, ErrorKind, Request, Response, ServerMessage, Welcome};

    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("mock-unretain.sock");
    let listener = UnixListener::bind(&sock).unwrap();

    let server_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut conn = Connection::new(stream).unwrap();
        let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
        else {
            panic!("expected Hello");
        };
        conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
            &hello,
            storage::protocol::VERSIONS.newest(),
        )))
        .unwrap();

        // First Unretain fails; second succeeds.
        for attempt in 0..2 {
            let (
                ClientMessage::Request {
                    id,
                    request: Request::Unretain { .. },
                },
                _,
            ) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Request::Unretain");
            };
            if attempt == 0 {
                conn.deliver(&ServerMessage::Response {
                    id,
                    response: Response::Error {
                        kind: ErrorKind::Resource,
                        message: "simulated unretain failure".into(),
                    },
                })
                .unwrap();
            } else {
                conn.deliver(&ServerMessage::Response {
                    id,
                    response: Response::Retained { released: 1 },
                })
                .unwrap();
            }
        }
    });

    let client =
        StorageClient::connect_head(&sock, "dep", 1, 1, [4_u8; 16], StorageContext::default())
            .unwrap();
    let key = storage::Key([9_u8; 32]);
    {
        let mut local = service::lock(&client.inner.local);
        local.retained.insert(key);
        local.taken.insert(key);
        local.retained_synced = true;
    }
    let keys = BTreeSet::from([key]);

    let err = client
        .release_keys(&keys, "first attempt")
        .expect_err("first unretain must fail");
    let chain = error_chain(&err);
    assert!(
        chain.contains("simulated unretain failure"),
        "unexpected error chain: {chain}"
    );
    {
        let local = service::lock(&client.inner.local);
        assert!(
            local.retained.contains(&key) && local.taken.contains(&key),
            "failed Unretain must not forget retained/taken keys in local ledger"
        );
    }

    client
        .release_keys(&keys, "second attempt")
        .expect("second unretain must succeed");
    {
        let local = service::lock(&client.inner.local);
        assert!(
            !local.retained.contains(&key),
            "successful Unretain clears retained key"
        );
    }
    server_thread.join().unwrap();
}

/// Verifies that [`StorageClient`] binds its runtime, device buffer registry, and cancellation
/// signal solely from the explicit [`StorageContext`] passed at construction, independent of
/// whatever [`EpochContext`] is active in thread-local storage on the creating or calling thread.
#[test]
fn storage_client_uses_explicit_storage_context_independent_of_thread_local_epoch_context() {
    use platform::runtime::{DeviceKind, DeviceRuntime, MockRuntime, RuntimeConfig};
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::process::control::host::{CancelSignal, EpochContext};

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();

        let make_runtime = |slab_bytes: usize| -> Arc<dyn DeviceRuntime> {
            Arc::new(
                MockRuntime::open_with_capacity(
                    background,
                    DeviceKind::Cpu,
                    &RuntimeConfig {
                        devices: vec![DeviceId(0)],
                        slab_bytes: Some(slab_bytes),
                        preallocate_bytes: Vec::new(),
                    },
                    1 << 30,
                    2 << 20,
                )
                .expect("open mock runtime"),
            )
        };

        let rt_explicit = make_runtime(16 << 20);
        let rt_tls = make_runtime(64 << 20);
        let buffers_explicit = Arc::new(DeviceBufferRegistry::new());
        let buffers_tls = Arc::new(DeviceBufferRegistry::new());
        let cancel_explicit = Arc::new(CancelSignal::default());
        let cancel_tls = Arc::new(CancelSignal::default());

        let mut tls_ctx = EpochContext::default();
        tls_ctx.runtime = Some(Arc::clone(&rt_tls));
        tls_ctx.device_buffers = Some(Arc::clone(&buffers_tls));
        tls_ctx.cancel = Some(Arc::clone(&cancel_tls));

        let (client_explicit, client_default) = {
            let _guard = tls_ctx.enter();
            let explicit = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                1,
                1,
                server.claim(1),
                StorageContext::new(
                    Some(Arc::clone(&rt_explicit)),
                    Some(Arc::clone(&buffers_explicit)),
                    Some(Arc::clone(&cancel_explicit)),
                ),
            )
            .expect("connect head with explicit context");
            let default = StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                2,
                2,
                server.claim(2),
                StorageContext::default(),
            )
            .expect("connect head with default context");

            // Even while `tls_ctx` is active on this thread, each client exposes only its own context.
            assert_eq!(
                explicit
                    .runtime()
                    .expect("explicit runtime")
                    .slab_pool()
                    .slab_bytes(background, DeviceId(0))
                    .unwrap(),
                16 << 20
            );
            assert!(Arc::ptr_eq(explicit.device_buffers(), &buffers_explicit));
            assert!(Arc::ptr_eq(
                explicit.cancel().expect("explicit cancel"),
                &cancel_explicit
            ));

            assert!(default.runtime().is_none());
            assert!(!Arc::ptr_eq(default.device_buffers(), &buffers_tls));
            assert!(default.cancel().is_none());

            (explicit, default)
        };

        // Querying from a fresh thread with no thread-local `EpochContext` preserves the exact
        // explicitly bound handles.
        let buffers_check = Arc::clone(&buffers_explicit);
        let cancel_check = Arc::clone(&cancel_explicit);
        // A fresh thread of its own capability, as every thread that queries a slab pool holds.
        platform::background::spawn(
            std::thread::Builder::new(),
            platform::Admission::Immediate,
            move |background| {
                assert_eq!(
                    client_explicit
                        .runtime()
                        .expect("explicit runtime on fresh thread")
                        .slab_pool()
                        .slab_bytes(background, DeviceId(0))
                        .unwrap(),
                    16 << 20
                );
                assert!(Arc::ptr_eq(
                    client_explicit.device_buffers(),
                    &buffers_check
                ));
                assert!(Arc::ptr_eq(
                    client_explicit
                        .cancel()
                        .expect("explicit cancel on fresh thread"),
                    &cancel_check
                ));
                assert!(client_default.runtime().is_none());
                assert!(client_default.cancel().is_none());
            },
        )
        .expect("the operating system starts a thread")
        .join()
        .expect("fresh thread check succeeds");
    });
}

/// Triggering the epoch `CancelSignal` bound to a rank `StorageClient` immediately aborts a
/// parked `AllocateBatch` RPC and shuts down the rank's socket so the Storage Server cancels the
/// pending allocation instead of stalling shutdown until external revocation.
#[test]
fn connect_rank_aborts_blocked_allocate_batch_when_cancel_triggers() {
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use crate::process::control::host::CancelSignal;
    use storage::protocol::{ClientMessage, Request, ServerMessage, VERSIONS, Welcome};

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let listener = UnixListener::bind(&socket).unwrap();

    let (got_alloc_tx, got_alloc_rx) = mpsc::channel::<()>();
    let (saw_eof_tx, saw_eof_rx) = mpsc::channel::<bool>();
    let server_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut conn = Connection::new(stream).unwrap();
        let hello: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
        assert!(matches!(hello, ClientMessage::Hello { .. }));
        conn.send(&ServerMessage::Welcome(Welcome::Agreed {
            version: VERSIONS.newest(),
        }))
        .unwrap();
        let req: ClientMessage = conn.recv(Duration::from_secs(5)).unwrap().unwrap();
        assert!(matches!(
            req,
            ClientMessage::Request {
                request: Request::AllocateBatch { .. },
                ..
            }
        ));
        let _ = got_alloc_tx.send(());
        // Deliberately do not reply (simulating Storage Server quota/reclaim park); wait for
        // the client's transport abort (`shutdown(SHUT_RDWR)`) to deliver EOF.
        let closed = conn.recv::<ClientMessage>(Duration::from_secs(5));
        let saw_eof = matches!(closed, Ok(None) | Err(_));
        let _ = saw_eof_tx.send(saw_eof);
    });

    let cancel = Arc::new(CancelSignal::new().unwrap());
    let launch = StorageLaunch {
        socket: socket.to_string_lossy().into_owned(),
        deployment: "dep".into(),
        claim: [1; 16],
        tcp: None,
        peers: Vec::new(),
        epoch: 22,
        standby: false,
        standby_storage: StandbyStorage::default(),
    };
    let client = StorageClient::connect_rank(
        &launch,
        "model-0",
        0,
        71,
        StorageContext::new(None, None, Some(Arc::clone(&cancel))),
    )
    .unwrap();

    let client_bg = Arc::clone(&client);
    let rpc_thread = std::thread::spawn(move || {
        client_bg.allocate_batch_segments(
            "creating a cache plane's segment batch",
            Location::Host { numa_node: None },
            vec![4096],
            vec![Some(Segment {
                epoch: 22,
                ordinal: 0,
            })],
        )
    });

    got_alloc_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("server received AllocateBatch");
    let began = Instant::now();
    cancel.trigger();

    let err = rpc_thread
        .join()
        .expect("rpc thread did not panic")
        .expect_err("parked AllocateBatch must abort when CancelSignal triggers");
    assert!(
        began.elapsed() < Duration::from_secs(2),
        "aborted AllocateBatch took too long: {:?}",
        began.elapsed()
    );
    assert!(
        error_chain(&err).contains("the epoch shut down"),
        "unexpected error chain: {}",
        error_chain(&err)
    );
    assert!(
        saw_eof_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("server observed disconnect"),
        "rank socket must disconnect on abort so Storage Server cancels parked allocations"
    );
    server_thread.join().unwrap();
}

/// Regression test for `#867`/`#868`:
/// 1. `StorageClient::restore_segments` rejects any retained part tagged with a foreign epoch
///    (`part.segment.epoch != client.epoch`) with `Error::Invariant` before touching CUDA or
///    issuing `Allocate`/`Put`.
/// 2. Against a live in-process `StorageServer`, while predecessor epoch 11 still retains an
///    exclusive tensor for ordinal 457 under epoch 11, attempting to publish a fresh tensor under
///    epoch 11 reproduces `ExclusivePutExists`, whereas publishing the re-tagged ordinal 457 under
///    successor epoch 13 succeeds cleanly beside it.
#[test]
fn restore_segments_rejects_foreign_epoch_and_own_epoch_coexists_with_predecessor_tensor() {
    use std::os::fd::OwnedFd;

    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::storage::allocation::Storage;
    use crate::storage::exclusive::{CacheSegment, ExclusiveStorage};

    const PRED_EPOCH: u64 = 11;
    const OWN_EPOCH: u64 = 13;
    const ORDINAL: u32 = 457;
    const PLANE: &str = "kv 0.ro";
    const SEG_NAME: &str = "kv 0.ro#0/457";
    const BYTES: u64 = 4096;
    const GPU: [u8; 16] = [0xA5; 16];

    let server = StorageServer::start();
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model-0".into(),
        rank: 0,
    };

    // Predecessor epoch 11 retains exclusive segment `(scope, "kv 0.ro#0/457", BYTES, GPU, 11)`.
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: PRED_EPOCH,
            generation: 1,
            claim: None,
        },
    )
    .unwrap();
    let pred_claim = head
        .claim(Claimant::Head, PRED_EPOCH, vec![scope.clone()], Vec::new())
        .unwrap();
    let mut pred_worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope.clone(),
            generation: 1,
            claim: pred_claim,
            epoch: PRED_EPOCH,
        },
    )
    .unwrap();
    let pred_key = storage::key::exclusive(&scope, SEG_NAME, BYTES, &GPU, PRED_EPOCH);
    let (pred_storage, _, _) = pred_worker
        .allocate(
            Location::Host { numa_node: None },
            BYTES,
            Some(Segment {
                epoch: PRED_EPOCH,
                ordinal: ORDINAL,
            }),
        )
        .unwrap();
    pred_worker
        .put(
            vec![pred_storage],
            vec![byte_tensor(
                pred_key,
                SEG_NAME.into(),
                0,
                BYTES,
                Sharing::Private,
            )],
        )
        .unwrap();

    // Successor epoch 13 connects to the same rank scope while epoch 11 still retains its tensor.
    let own_claim = head
        .claim(Claimant::Head, OWN_EPOCH, vec![scope.clone()], Vec::new())
        .unwrap();
    let launch = StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: own_claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: OWN_EPOCH,
        standby: false,
        standby_storage: StandbyStorage::default(),
    };
    let own_client =
        StorageClient::connect_rank(&launch, "model-0", 0, 2, StorageContext::default()).unwrap();

    // 1. Structural guard in `StorageClient::restore_segments`: a retained part carrying stale
    //    `epoch = 11` is refused immediately with `Error::Invariant` on pure CPU.
    let own_client_bg = Arc::clone(&own_client);
    platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let file = tempfile::tempfile().expect("backing tempfile");
            file.set_len(BYTES).expect("size backing tempfile");
            let fd: OwnedFd = file.into();
            let cpu_storage =
                Storage::map_host_units(background, fd, (1, 0, BYTES), BYTES, DeviceId(0), true)
                    .expect("pure-CPU host unit storage");

            let foreign_parts = [SegmentPart {
                length: BYTES as usize,
                column: 0,
                segment: CacheSegment {
                    epoch: PRED_EPOCH,
                    ordinal: ORDINAL,
                    units: 1,
                },
                create: true,
                kind: platform::SegmentKind::DualReadOnly,
                local: false,
            }];
            let foreign_config = SegmentedConfig {
                name: PLANE,
                device: DeviceId(0),
                parts: &foreign_parts,
                access: &[],
                spares: &[],
            };
            let err = own_client_bg
                .restore_segments(background, &foreign_config, &cpu_storage, &[0])
                .expect_err("restore_segments must reject foreign-epoch retained parts");
            assert!(
                matches!(&err, Error::Invariant(msg) if msg.contains("foreign epoch 11") && msg.contains("epoch 13")),
                "unexpected error: {err:?}"
            );
        },
    )
    .expect("spawn background thread")
    .join()
    .expect("foreign-epoch restore guard test thread");

    // 2. Directly at the Storage Server, epoch 13 publishing under stale epoch 11 reproduces
    //    `ExclusivePutExists`, whereas publishing under re-tagged `OWN_EPOCH = 13` succeeds.
    let mut own_worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope.clone(),
            generation: 2,
            claim: own_claim,
            epoch: OWN_EPOCH,
        },
    )
    .unwrap();
    let (collide_storage, _, _) = own_worker
        .allocate(
            Location::Host { numa_node: None },
            BYTES,
            Some(Segment {
                epoch: PRED_EPOCH,
                ordinal: ORDINAL,
            }),
        )
        .unwrap();
    let collide_err = own_worker
        .put(
            vec![collide_storage],
            vec![byte_tensor(
                pred_key,
                SEG_NAME.into(),
                0,
                BYTES,
                Sharing::Private,
            )],
        )
        .expect_err("duplicate exclusive put under predecessor epoch 11 must fail");
    assert!(
        error_chain(&collide_err).contains("exclusive tensor is already retained"),
        "expected ExclusivePutExists refusal, got: {}",
        error_chain(&collide_err)
    );

    let own_key = storage::key::exclusive(&scope, SEG_NAME, BYTES, &GPU, OWN_EPOCH);
    assert_ne!(own_key, pred_key);
    let (own_storage, _, _) = own_worker
        .allocate(
            Location::Host { numa_node: None },
            BYTES,
            Some(Segment {
                epoch: OWN_EPOCH,
                ordinal: ORDINAL,
            }),
        )
        .unwrap();
    own_worker
        .put(
            vec![own_storage],
            vec![byte_tensor(
                own_key,
                SEG_NAME.into(),
                0,
                BYTES,
                Sharing::Private,
            )],
        )
        .expect("re-tagged own-epoch segment must coexist with predecessor's retained tensor");

    drop(own_worker);
    drop(pred_worker);
}

/// Regression test for `#989`:
/// 1. `StorageClient::restore_segments` rejects duplicate `(column, ordinal)` retained parts
///    within one batch with `Error::Invariant` before touching CUDA or `StorageServer`.
/// 2. `StorageClient::restore_segments` rejects a retained part whose exclusive key is already in
///    `local.taken` with `Error::Invariant` before issuing `Allocate`/`Put` to `StorageServer`.
#[test]
fn restore_segments_rejects_duplicate_batch_ordinal_and_already_taken_key() {
    use std::os::fd::OwnedFd;

    use storage::Claimant;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::storage::allocation::Storage;
    use crate::storage::exclusive::{CacheSegment, ExclusiveStorage};

    const OWN_EPOCH: u64 = 34;
    const BYTES: u64 = 4096;
    const PLANE: &str = "arena";
    const GPU: [u8; 16] = [0x5A; 16];

    let server = StorageServer::start();
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: "model-0".into(),
        rank: 0,
    };
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: OWN_EPOCH,
            generation: 1,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, OWN_EPOCH, vec![scope.clone()], Vec::new())
        .unwrap();
    let launch = StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: OWN_EPOCH,
        standby: false,
        standby_storage: StandbyStorage::default(),
    };
    let client =
        StorageClient::connect_rank(&launch, "model-0", 0, 1, StorageContext::default()).unwrap();
    // Seed cached GPU UUID and an already-taken exclusive key `(epoch=34, column=0, ordinal=496)`
    // so the pure-CPU test exercises the exact `local.taken` guard without opening a CUDA device.
    let taken_key = storage::key::exclusive(&scope, "arena#0/496", BYTES, &GPU, OWN_EPOCH);
    {
        let mut local = lock(&client.inner.local);
        local.gpus.insert(0, GPU);
        local.taken.insert(taken_key);
        local.retained.insert(taken_key);
    }

    let client_bg = Arc::clone(&client);
    platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let file = tempfile::tempfile().expect("backing tempfile");
            file.set_len(BYTES).expect("size backing tempfile");
            let fd: OwnedFd = file.into();
            let cpu_storage =
                Storage::map_host_units(background, fd, (1, 0, BYTES), BYTES, DeviceId(0), true)
                    .expect("pure-CPU host unit storage");

            // 1. Intra-batch duplicate `(column=0, ordinal=492)` is refused with `Error::Invariant`.
            let dup_parts = [
                SegmentPart {
                    length: BYTES as usize,
                    column: 0,
                    segment: CacheSegment {
                        epoch: OWN_EPOCH,
                        ordinal: 492,
                        units: 1,
                    },
                    create: true,
                    kind: platform::SegmentKind::DualReadOnly,
                    local: false,
                },
                SegmentPart {
                    length: BYTES as usize,
                    column: 0,
                    segment: CacheSegment {
                        epoch: OWN_EPOCH,
                        ordinal: 492,
                        units: 1,
                    },
                    create: true,
                    kind: platform::SegmentKind::DualReadOnly,
                    local: false,
                },
            ];
            let dup_cfg = SegmentedConfig {
                name: PLANE,
                device: DeviceId(0),
                parts: &dup_parts,
                access: &[],
                spares: &[],
            };
            let dup_err = client_bg
                .restore_segments(background, &dup_cfg, &cpu_storage, &[0, 1])
                .expect_err("intra-batch duplicate ordinal must be rejected");
            assert!(
                matches!(&dup_err, Error::Invariant(msg) if msg.contains("duplicate segment") && msg.contains("ordinal 492")),
                "unexpected error: {dup_err:?}"
            );

            // 2. Already-taken key `(epoch=34, column=0, ordinal=496)` is refused before RPC.
            let taken_parts = [SegmentPart {
                length: BYTES as usize,
                column: 0,
                segment: CacheSegment {
                    epoch: OWN_EPOCH,
                    ordinal: 496,
                    units: 1,
                },
                create: true,
                kind: platform::SegmentKind::DualReadOnly,
                local: false,
            }];
            let taken_cfg = SegmentedConfig {
                name: PLANE,
                device: DeviceId(0),
                parts: &taken_parts,
                access: &[],
                spares: &[],
            };
            let taken_err = client_bg
                .restore_segments(background, &taken_cfg, &cpu_storage, &[0])
                .expect_err("already-taken key must be rejected before Allocate/Put");
            assert!(
                matches!(&taken_err, Error::Invariant(msg) if msg.contains("already-retained segment") && msg.contains("arena#0/496")),
                "unexpected error: {taken_err:?}"
            );
        },
    )
    .expect("spawn background thread")
    .join()
    .expect("duplicate/taken restore guard test thread");
}

/// Renders `error` followed by every `source()` cause, since [`Error::Transport`] displays only
/// what the worker was doing and keeps the Storage Server's message in its source.
fn error_chain(error: &(dyn std::error::Error + 'static)) -> String {
    let mut rendered = error.to_string();
    let mut cause = error.source();
    while let Some(source) = cause {
        rendered.push_str(": ");
        rendered.push_str(&source.to_string());
        cause = source.source();
    }
    rendered
}
