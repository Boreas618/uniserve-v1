//! The binary's start on the meta device against a Storage Server in the test's process: one
//! engine whose scheduler grew its KV region into the segments its rank created once admission
//! opened, and whose close ends the session; the regions a target of the same layout that states
//! smaller host pools shares with the serving engine, through its start, its promotion, a commit,
//! a rollback and an abandoned update; one engine of a media launch; and one engine of a model
//! with a vision tower, whose rank encodes images beside its prefills. Then the generation limits
//! an engine reports, against what its groups state.
//!
//! The text model is the Qwen3-MoE fixture of the `qwen3` crate, the media model a released
//! FastH3 checkpoint (`crate::process::ranks::tests::fast_h3`) served by the MiniMax-H3 package
//! (`testkit::layouts::package`) and the model with a vision tower
//! a released Qwen3.6 checkpoint ([`qwen_vision`]), neither of which the repository holds, each
//! loaded from its shard headers alone. The model package reads the device properties of a
//! visible GPU even when the ranks use the meta device.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

use crate::batch::{Capacity, Shape, StepMode};
use crate::executor::peers::Liveness;
use hlse_core::updater::FIRST_GENERATION;
use platform::Background;
use proto::config::EngineArgs;
use proto::request::GenerationLimits;
use storage::runtime::{GroupId, Open};

use super::{Engine, lowered, start};
use crate::process::topology::ranks::layout;
use crate::process::topology::ranks::tests::loaded;
use crate::process::updates::epoch::{drain, kv_regions, promote};
use crate::storage::client::{StorageClient, StorageLaunch};
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, StorageServer, launch};

/// The epoch and launch generation of the sessions that read what the buffer pool holds, beside
/// the engines of a case.
const READER: u64 = 9;

/// The device arena of the serving epoch and of a target of its layout that halves it
/// (`kv_cache_config.arena_bytes`): the size the two epochs' sessions state of the KV region they
/// share, which each resizes the region to once it is promoted
/// (`crate::process::epoch::grow_regions`).
const SERVING_ARENA_BYTES: u64 = 64 << 20;
const TARGET_ARENA_BYTES: u64 = 32 << 20;

/// The Storage Server launch of `launch`'s engine, whose Storage Server is `server`.
fn storage_launch(server: &StorageServer, launch: &EngineArgs) -> StorageLaunch {
    StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: launch.deployment.clone(),
        claim: server.claim(launch.epoch),
        tcp: None,
        peers: Vec::new(),
        epoch: launch.epoch,
        standby: false,
        standby_storage: Default::default(),
    }
}

/// A failed target and its predecessor share a PID. Waiting for the PID to
/// exit would prevent the next server from ever taking over the live session.
#[test]
fn a_quota_refusal_during_start_allows_handover_with_the_predecessor_still_serving() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::process::updates::operations::tests::layout as session_layout;
        use storage::protocol::{ErrorKind, StorageTag};
        use storage::{ClaimClient, Claimant, Client, Role, Scope};

        let mut server = StorageServer::start();
        let mut daemon = ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "text".into(),
            rank: 0,
        };
        let scopes = vec![scope.clone()];
        let claim = daemon
            .claim(Claimant::Head, 1, scopes.clone(), vec![])
            .unwrap();
        daemon.publish(vec![1]).unwrap();
        let serving = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            claim.0,
            Default::default(),
        )
        .unwrap();
        let _queues = serving.open(session_layout(1)).unwrap();

        let mut target = launch();
        target.epoch = 2;
        let claim = daemon
            .claim(Claimant::Head, 2, scopes.clone(), vec![])
            .unwrap();
        let storage = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: target.epoch,
            standby: false,
            standby_storage: Default::default(),
        };
        let mut worker = Client::connect(
            &server.socket,
            Role::Worker {
                scope,
                generation: target.engine,
                claim,
                epoch: target.epoch,
            },
        )
        .unwrap();
        let error = super::Startup::run(background, &storage, &[], |startup| {
            let head = startup.connect(&target)?;
            let _queues = head.open(session_layout(target.epoch))?;
            worker.reserve([1; 16], 1000, Some(700), vec![(StorageTag::Process, 701)])?;
            anyhow::bail!("the server accepted a reservation above the deployment limit")
        })
        .err()
        .unwrap();
        assert!(
            matches!(
                error.downcast_ref::<storage::Error>(),
                Some(storage::Error::Server {
                    kind: ErrorKind::Quota,
                    ..
                })
            ),
            "{error:#}"
        );
        worker.close().unwrap();
        daemon.claim(Claimant::Head, 1, scopes, vec![2]).unwrap();

        server.hand_over();
        serving.close().unwrap();
    });
}

/// Regression for `#587`/`#595`: when `StopEpoch` cancels a starting target epoch inside a
/// resident process while its predecessor continues serving, `connect_rank`'s `on_cancel` hook
/// aborts the target's rank transport before `VirtualPool::drop` runs `budget.reserve(..., 0)` on
/// `cuda-reclaim`. That cancelled rank budget release must NOT poison `platform::reclaim::flush`,
/// so `Startup::run` still sends `Request::Close` and Storage Server handover succeeds cleanly.
#[test]
fn cancelled_start_with_deferred_pool_release_closes_session_and_allows_handover() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::process::control::host::CancelSignal;
        use crate::process::updates::operations::tests::layout as session_layout;
        use crate::storage::client::StorageContext;
        use storage::{ClaimClient, Claimant, Scope};

        let mut server = StorageServer::start();
        let mut daemon = ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "text".into(),
            rank: 0,
        };
        let scopes = vec![scope];
        let claim = daemon
            .claim(Claimant::Head, 1, scopes.clone(), vec![])
            .unwrap();
        daemon.publish(vec![1]).unwrap();
        let serving = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            claim.0,
            Default::default(),
        )
        .unwrap();
        let _serving_queues = serving.open(session_layout(1)).unwrap();

        let mut target = launch();
        target.epoch = 2;
        target.engine = 2;
        let claim = daemon
            .claim(Claimant::Head, 2, scopes.clone(), vec![])
            .unwrap();
        let storage = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: target.epoch,
            standby: false,
            standby_storage: Default::default(),
        };

        let cancel = Arc::new(CancelSignal::new().unwrap());
        let rank_client = StorageClient::connect_rank(
            &storage,
            "text",
            0,
            target.engine,
            StorageContext::new(None, None, Some(Arc::clone(&cancel))),
        )
        .unwrap();
        let budget =
            crate::storage::graph_pool::test_reservation_budget(rank_client, 0, 8192, 4096, 4096);

        let error = super::Startup::run(background, &storage, &[], |startup| {
            let head = startup.connect(&target)?;
            let _queues = head.open(session_layout(target.epoch))?;
            // Simulate `StopEpoch` firing while `start()` is unwinding, followed by
            // `VirtualPool::drop` queueing `budget.reserve(device, Graphs, 0)` onto `cuda-reclaim`.
            cancel.trigger();
            platform::reclaim::defer(move |_reclaim| {
                budget.reserve(platform::DeviceId(0), platform::PoolKind::Graph, 0)
            });
            anyhow::bail!("sanitizer replay cancelled")
        })
        .err()
        .unwrap();
        assert!(
            error.downcast_ref::<super::StartupCleanupError>().is_none(),
            "cancelled rank budget release must not trigger StartupCleanupError: {error:#}"
        );
        daemon.claim(Claimant::Head, 1, scopes, vec![2]).unwrap();

        server.hand_over();
        serving.close().unwrap();
    });
}

/// A failed session close during failed-start teardown must surface as a typed
/// [`StartupCleanupError`] (so `EpochLoop::started` and `EpochLoop::end` escalate to a sticky host
/// fault), AND on the Storage Server side the live sibling epoch on the same OS PID must still
/// quarantine the abandoned session fail-closed without blocking `server.hand_over()`.
#[test]
fn startup_cleanup_failure_surfaces_typed_startup_cleanup_error() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::process::updates::operations::tests::layout as session_layout;
        use storage::{ClaimClient, Claimant, Scope};

        let mut server = StorageServer::start();
        let mut daemon = ClaimClient::connect(&server.socket, DEPLOYMENT).unwrap();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "text".into(),
            rank: 0,
        };
        let scopes = vec![scope];
        let claim = daemon
            .claim(Claimant::Head, 1, scopes.clone(), vec![])
            .unwrap();
        daemon.publish(vec![1]).unwrap();
        let serving = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            claim.0,
            Default::default(),
        )
        .unwrap();
        let _serving_queues = serving.open(session_layout(1)).unwrap();

        let claim = daemon
            .claim(Claimant::Head, 2, scopes.clone(), vec![])
            .unwrap();
        let mut target = launch();
        target.epoch = 2;
        target.engine = 2;
        let storage = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: target.epoch,
            standby: false,
            standby_storage: Default::default(),
        };

        let error = super::Startup::run(background, &storage, &[], |startup| {
            let head = startup.connect(&target)?;
            let _queues = head.open(session_layout(target.epoch))?;
            // Abort the head transport before `Startup::run` issues `head.close()` so the
            // session-close RPC fails deterministically without touching process-global reclaim
            // failure state.
            head.abort_transport();
            anyhow::bail!("simulated startup refusal")
        })
        .err()
        .unwrap();

        let cleanup = error
            .downcast_ref::<super::StartupCleanupError>()
            .expect("head.close() failure during failed start must surface StartupCleanupError");
        let text = format!("{cleanup:#}");
        assert!(
            text.contains("ending the storage session after startup failed")
                && text.contains("simulated startup refusal"),
            "unexpected StartupCleanupError text: {text}"
        );

        // Even though epoch 2's head disconnected without `Request::Close` while epoch 1 stayed
        // live in the same OS process, the server must quarantine epoch 2 without blocking live
        // handover.
        server.hand_over();
        serving.close().unwrap();
    });
}

/// The modules of the built-in schedule alone: the source tree's built-in packages' module and no
/// deployment's, with the device slice of the built-in packages a test states, which no meta
/// start's numerics depend on beyond keying its blocks.
fn built_in_schedule() -> super::Loading {
    let builtins = registry::tree_builtins()
        .expect("the built-in packages build")
        .clone();
    (
        std::thread::spawn(move || Ok((builtins, None))),
        std::thread::spawn(|| Ok(("built-in".to_owned(), None))),
    )
}

/// `launch`'s engine, started on the meta device at `server` with the built-in schedule.
fn start_on_meta(background: &Background, server: &StorageServer, launch: &EngineArgs) -> Engine {
    // An engine of one main process has no peer link to lose.
    let liveness = Liveness::new(Arc::new(|| {}));
    start(
        background,
        launch,
        &storage_launch(server, launch),
        built_in_schedule(),
        liveness,
        (
            Arc::new(crate::stats::Store::new()),
            Arc::new(registry::Unreachable),
        ),
        crate::process::control::StartProgress::detached(),
    )
    .unwrap()
}

/// Opens admission on `engine` as its process does when the engine is promoted: once its start
/// ends unparked, and at each `Promote` that finds it parked, a rollback's included
/// (`EpochLoop::open_admission`). Every start settled its memory before it parked.
fn open_admission(background: &Background, engine: &Engine) {
    promote(
        background,
        &engine.inboxes(),
        engine.execution.head.as_ref(),
        &engine.execution.binding,
        false,
    )
    .unwrap();
}

/// Drains `engine` beside an epoch of the same layout, which keeps the regions the two share
/// (`Drain` without `shrink`), and waits until every scheduler holds no request.
fn drain_beside(engine: &Engine) {
    for reply in drain(&engine.inboxes(), Some(Instant::now() + LONG), false, false).unwrap() {
        reply.recv_timeout(LONG).unwrap();
    }
}

/// Ends `engine`, as its process's exit does, its session included.
fn close(background: &Background, engine: Engine) {
    let mut outputs = Vec::new();
    engine
        .close(background, |scheduler, output| {
            outputs.push((scheduler, output))
        })
        .unwrap();
    assert!(
        outputs
            .iter()
            .all(|(_, output)| !matches!(output, crate::scheduler::Output::Failed(_))),
        "{outputs:?}"
    );
}

/// A separate session observes the actual capacities of the shared regions. Its own
/// writable arena starts empty. The serving session's read-only capacity is bounded
/// by both the granted immutable segments and its requested arena size.
fn held(server: &StorageServer, open: &Open, engine: &Engine) -> BTreeMap<String, u32> {
    let (active, session) = engine.execution.head.as_ref().unwrap().session().unwrap();
    let kv = kv_regions(&active);
    let (rw, ro) = (kv[0], kv[1]);
    let granted: u32 = session.segments[ro].iter().map(|(_, _, units)| units).sum();

    let reader = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        READER,
        READER,
        server.claim(READER),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _pairs = reader.open(open.clone()).unwrap();
    let (_, opened) = reader.session().unwrap();
    reader.close().unwrap();

    assert_ne!(open.regions[rw].name, active.regions[rw].name);
    assert_eq!(opened.regions[rw].1, 0);
    assert_eq!(open.regions[ro].name, active.regions[ro].name);
    assert_eq!(opened.regions[ro].1, granted.min(active.regions[ro].units));

    // Each shared host region must reflect the promoted engine's requested size.
    open.regions
        .iter()
        .zip(&opened.regions)
        .filter(|(region, _)| active.regions.iter().any(|r| r.name == region.name))
        .map(|(region, &(_, units))| {
            if region.tier == storage::runtime::Medium::Host {
                let expected = active
                    .regions
                    .iter()
                    .find(|r| r.name == region.name)
                    .unwrap();
                assert_eq!(units, expected.units, "{}", region.name);
            }
            (region.name.clone(), units)
        })
        .collect()
}

/// The parts of an update of the device arena's size (`kv_cache_config.arena_bytes`) over the
/// fixture's layout, at `server`: the serving engine of epoch 1, of [`SERVING_ARENA_BYTES`],
/// started with its admission open; the launch of the target of epoch 2, of the same layout,
/// which states [`TARGET_ARENA_BYTES`] and parks (it succeeds epoch 1); and the layout of the
/// reader's sessions, the serving epoch's.
fn update(background: &Background, server: &StorageServer) -> (Engine, EngineArgs, Open) {
    let mut serving = launch();
    serving.engine_config.device.device = proto::config::DeviceKind::Meta;
    serving.engine_config.kv_cache.arena_bytes = NonZeroU64::new(SERVING_ARENA_BYTES);

    let mut target = serving.clone();
    target.epoch = 2;
    target.engine = 2;
    target.predecessor = Some(proto::request::wire::Predecessor {
        epoch: serving.epoch,
        ..Default::default()
    });
    target.engine_config.kv_cache.arena_bytes = NonZeroU64::new(TARGET_ARENA_BYTES);

    let mut reader = serving.clone();
    reader.epoch = READER;
    reader.engine = READER;
    let reader = layout(&reader, &loaded(background, &reader), None).unwrap();

    let engine = start_on_meta(background, server, &serving);
    open_admission(background, &engine);
    (engine, target, reader)
}

/// Same-layout engines share the immutable cache and retain separate writable arenas.
/// The target requests half the physical capacity of the serving engine.
fn assert_layout(serving: &Engine, target: &Engine) {
    let (old, _) = serving.execution.head.as_ref().unwrap().session().unwrap();
    let (next, _) = target.execution.head.as_ref().unwrap().session().unwrap();
    let kv = kv_regions(&old);
    assert_eq!(kv.len(), 2);
    assert_eq!(kv_regions(&next), kv);
    let (rw, ro) = (kv[0], kv[1]);
    assert_ne!(old.regions[rw].name, next.regions[rw].name);
    assert_eq!(old.regions[ro].name, next.regions[ro].name);
    assert_eq!(next.regions[rw].units, old.regions[rw].units / 2);
}

/// A target with half the cache capacity still shares the immutable arena and host
/// regions with the serving epoch. The target starts parked and leaves
/// every region the two share at the serving epoch's size, so the serving epoch keeps its
/// capacity while the target prepares. Its promotion resizes them to its own sizes, and a commit,
/// which drains the serving engine beside it and ends it, keeps them.
#[test]
fn a_target_of_the_same_layout_resizes_the_shared_regions_once_it_is_promoted() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let (serving, target, reader) = update(background, &server);
        let before = held(&server, &reader, &serving);
        let target = start_on_meta(background, &server, &target);
        assert_layout(&serving, &target);
        assert_eq!(held(&server, &reader, &serving), before);

        // The switch: the target opens admission, sized as it states.
        open_admission(background, &target);
        let ours = held(&server, &reader, &target);

        // The commit: the serving engine drains beside the target and ends.
        drain_beside(&serving);
        close(background, serving);
        assert_eq!(held(&server, &reader, &target), ours);
        close(background, target);
    });
}

/// An update abandoned after its target started (refused, failed or cancelled before its switch)
/// changes nothing: the daemon stops the target, whose engine ends unpromoted, and every region
/// it shared with the serving engine holds what it held before the target started.
#[test]
fn a_target_abandoned_before_its_promotion_leaves_every_shared_region_at_the_serving_size() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let (serving, target, reader) = update(background, &server);
        let before = held(&server, &reader, &serving);

        let target = start_on_meta(background, &server, &target);
        assert_layout(&serving, &target);
        close(background, target);
        assert_eq!(held(&server, &reader, &serving), before);
        close(background, serving);
    });
}

/// A rollback runs the switch back: the serving engine keeps its sizes while the target starts,
/// the target's promotion resizes the regions the two share to its own, and the serving engine,
/// drained beside it, is promoted again and resizes them to the serving epoch's; the target then
/// drains and ends, and they stay so.
#[test]
fn a_rollback_restores_the_serving_size_of_every_shared_region() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let (serving, target, reader) = update(background, &server);
        let before = held(&server, &reader, &serving);
        let target = start_on_meta(background, &server, &target);
        assert_layout(&serving, &target);
        assert_eq!(held(&server, &reader, &serving), before);

        open_admission(background, &target);
        held(&server, &reader, &target);
        drain_beside(&serving);

        // The rollback: the drained serving engine is promoted again, and the target drains and
        // ends.
        open_admission(background, &serving);
        assert_eq!(held(&server, &reader, &serving), before);
        drain_beside(&target);
        close(background, target);
        assert_eq!(held(&server, &reader, &serving), before);
        close(background, serving);
    });
}

#[test]
fn a_meta_start_builds_one_engine_whose_close_ends_the_session() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let mut launch = launch();
        launch.engine_config.device.device = proto::config::DeviceKind::Meta;
        let storage = crate::storage::client::StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: launch.deployment.clone(),
            claim: server.claim(launch.epoch),
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: Default::default(),
        };
        // An engine of one main process has no peer link to lose.
        let liveness = Liveness::new(Arc::new(|| {}));

        // One scheduler over the one group of the one rank, assembling batches for the start's
        // generation.
        let engine = start(
            background,
            &launch,
            &storage,
            built_in_schedule(),
            liveness,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
            crate::process::control::StartProgress::detached(),
        )
        .unwrap();
        assert_eq!(engine.schedulers.served.kernels(), FIRST_GENERATION);
        assert_eq!(engine.schedulers.threads.len(), 1);
        assert_eq!(engine.execution.workers.len(), 1);
        assert_eq!(engine.schedulers.bounds.capacities.len(), 1);
        // The launch's model states no feature; the engine serves what its group's phases do.
        assert!(
            launch
                .engine_config
                .model
                .generation_limits
                .features
                .is_empty()
        );
        assert_eq!(
            engine.schedulers.bounds.limits.features,
            proto::request::GenerationFeatures::UNDERSTANDING
        );
        let (open, opened) = engine.execution.head.as_ref().unwrap().session().unwrap();
        let regions = kv_regions(&open);
        assert_eq!(regions.len(), 2);
        let kv = regions[0];
        let kv_ro = regions[1];

        // Check the serving engine's actual arena sizes before observing what a new
        // session inherits. Only immutable segments pass to the successor.
        open_admission(background, &engine);
        let mut reader = launch.clone();
        reader.epoch = READER;
        reader.engine = READER;
        held(
            &server,
            &layout(&reader, &loaded(background, &reader), None).unwrap(),
            &engine,
        );
        let mut successor = launch.clone();
        successor.epoch = 2;
        let next_ranks = loaded(background, &successor);
        let next_open = layout(&successor, &next_ranks, None).unwrap();
        let next = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            2,
            2,
            server.claim(2),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let _pairs = next.open(next_open).unwrap();
        let (_, next_opened) = next.session().unwrap();
        let limit = open.regions[kv].limit;
        assert_eq!(next_opened.regions[kv].1, 0);
        assert_ne!(next_opened.regions[kv].0, opened.regions[kv].0);
        assert_eq!(next_opened.regions[kv_ro].0, opened.regions[kv_ro].0);
        // Epoch-private `kv_rw` stays unsegmented; shared `kv_ro` holds the granted ImmutableArena
        // segments (`ro_units == limit - expected_rw`).
        assert!(next_opened.segments[kv].is_empty());
        let ro_units: u32 = next_opened.segments[kv_ro]
            .iter()
            .map(|(_, _, units)| units)
            .sum();
        let (cache_layout, unit_bytes, slots, queue_depth) = {
            let text = next_ranks[0].text().unwrap();
            (
                Arc::clone(service::lock(&text.cache).layout()),
                text.unit,
                next_ranks[0].model_runner.slots(),
                next_ranks[0].model_runner.queue_depth().unwrap_or(2),
            )
        };
        let least = u32::try_from(
            cache_layout
                .fewest_bytes()
                .div_ceil(unit_bytes.max(1))
                .max(1),
        )
        .unwrap_or(u32::MAX);
        let warm_rw = crate::storage::pool::dual_rw_working_segments(
            &cache_layout,
            slots,
            queue_depth,
            unit_bytes,
            limit,
        );
        let expected_rw = warm_rw
            .min(crate::storage::pool::max_dual_rw_segments(limit))
            .max(least.min(limit))
            .min(limit);
        let expected_ro = limit.saturating_sub(expected_rw);
        assert_eq!(ro_units, expected_ro);
        assert!(
            next_opened.segments[kv_ro]
                .iter()
                .all(|(segment, _, _)| segment.epoch == launch.epoch)
        );
        next.close().unwrap();

        // The close ends the epoch's session: a head of the epoch opens it again.
        let mut outputs = Vec::new();
        engine
            .close(background, |scheduler, output| {
                outputs.push((scheduler, output))
            })
            .unwrap();
        let again = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            launch.epoch,
            launch.engine,
            storage.claim,
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let _pairs = again.open(open).unwrap();
        again.close().unwrap();
        assert!(
            outputs.iter().all(|(scheduler, output)| *scheduler == 0
                && !matches!(output, crate::scheduler::Output::Failed(_))),
            "{outputs:?}"
        );
    });
}

/// The standby of the serving engine is another engine of the serving epoch (its own launch
/// generation, started parked beside it). It shares immutable cache segments while keeping
/// its mutable cache and slot rows private. Each engine's close ends its own session.
#[test]
fn a_standby_of_the_serving_epoch_opens_a_session_of_its_own_and_maps_its_region() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let mut launch = launch();
        launch.engine_config.device.device = proto::config::DeviceKind::Meta;
        let storage = crate::storage::client::StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: launch.deployment.clone(),
            claim: server.claim(launch.epoch),
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: Default::default(),
        };
        let session =
            |engine: &super::Engine| engine.execution.head.as_ref().unwrap().session().unwrap();

        let liveness = Liveness::new(Arc::new(|| {}));
        let serving = start(
            background,
            &launch,
            &storage,
            built_in_schedule(),
            liveness,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
            crate::process::control::StartProgress::detached(),
        )
        .unwrap();
        let (open, opened) = session(&serving);
        let kv = kv_regions(&open)[0];
        let kv_ro = kv_regions(&open)[1];

        let mut parked = launch.clone();
        parked.engine = launch.engine + 1;
        parked.predecessor = Some(proto::request::wire::Predecessor {
            epoch: launch.epoch,
            ..Default::default()
        });
        let liveness = Liveness::new(Arc::new(|| {}));
        let standby = start(
            background,
            &parked,
            &storage,
            built_in_schedule(),
            liveness,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
            crate::process::control::StartProgress::detached(),
        )
        .unwrap();
        let (standby_open, standby_opened) = session(&standby);
        assert_ne!(standby_open.regions[kv].name, open.regions[kv].name);
        assert_ne!(standby_opened.regions[kv].0, opened.regions[kv].0);
        assert_eq!(standby_open.regions[kv_ro].name, open.regions[kv_ro].name);
        assert_eq!(standby_opened.regions[kv_ro].0, opened.regions[kv_ro].0);
        assert!(opened.segments[kv].is_empty());
        assert!(standby_opened.segments[kv].is_empty());
        assert_eq!(standby_opened.segments[kv_ro], opened.segments[kv_ro]);
        let slots = |open: &storage::runtime::Open| {
            open.regions[usize::from(open.groups[0].slots)].name.clone()
        };
        assert_ne!(slots(&standby_open), slots(&open));

        let mut outputs = Vec::new();
        standby
            .close(background, |scheduler, output| {
                outputs.push((scheduler, output))
            })
            .unwrap();
        serving
            .close(background, |scheduler, output| {
                outputs.push((scheduler, output))
            })
            .unwrap();
        assert!(
            outputs
                .iter()
                .all(|(_, output)| !matches!(output, crate::scheduler::Output::Failed(_))),
            "{outputs:?}"
        );
    });
}

/// Regression test for Defect A: 2-hop same-layout `WriteProtection::Always` succession
/// (`epoch 1 -> epoch 2 -> epoch 3`) over a real `StorageServer` succeeds cleanly with zero
/// `kv_rw` segment-table collisions, preserves shared `kv_ro` segments across all 3 epochs, and
/// leaves `kv_rw` unsegmented throughout.
#[test]
fn dual_arena_two_hop_same_layout_succession_succeeds_without_rw_segment_collision() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let mut epoch1_args = launch();
        epoch1_args.engine_config.device.device = proto::config::DeviceKind::Meta;
        epoch1_args.engine_config.kv_cache.arena_bytes = NonZeroU64::new(SERVING_ARENA_BYTES);
        epoch1_args.engine_config.kv_cache.write_protection =
            proto::config::WriteProtection::Always;

        let engine1 = start_on_meta(background, &server, &epoch1_args);
        open_admission(background, &engine1);

        let (kv, kv_ro, ro_segs_1) = {
            let (open, opened) = engine1.execution.head.as_ref().unwrap().session().unwrap();
            let regs = kv_regions(&open);
            assert_eq!(regs.len(), 2);
            assert!(opened.segments[regs[0]].is_empty());
            assert!(!opened.segments[regs[1]].is_empty());
            (regs[0], regs[1], opened.segments[regs[1]].clone())
        };

        // Hop 1: Epoch 2 starts with the SAME layout beside Epoch 1, promotes, and Epoch 1 closes.
        let mut epoch2_args = epoch1_args.clone();
        epoch2_args.epoch = 2;
        epoch2_args.engine = 2;
        epoch2_args.predecessor = Some(proto::request::wire::Predecessor {
            epoch: 1,
            ..Default::default()
        });
        let engine2 = start_on_meta(background, &server, &epoch2_args);
        assert_eq!(engine2.transition.shares_regions, Some(true));
        open_admission(background, &engine2);
        drain_beside(&engine1);
        close(background, engine1);

        {
            let (_, opened) = engine2.execution.head.as_ref().unwrap().session().unwrap();
            assert!(opened.segments[kv].is_empty());
            assert_eq!(opened.segments[kv_ro], ro_segs_1);
        }

        // Hop 2: Epoch 3 starts with the SAME layout beside Epoch 2, promotes, and Epoch 2 closes.
        let mut epoch3_args = epoch1_args.clone();
        epoch3_args.epoch = 3;
        epoch3_args.engine = 3;
        epoch3_args.predecessor = Some(proto::request::wire::Predecessor {
            epoch: 2,
            ..Default::default()
        });
        let engine3 = start_on_meta(background, &server, &epoch3_args);
        assert_eq!(engine3.transition.shares_regions, Some(true));
        open_admission(background, &engine3);
        drain_beside(&engine2);
        close(background, engine2);

        {
            let (_, opened) = engine3.execution.head.as_ref().unwrap().session().unwrap();
            assert!(opened.segments[kv].is_empty());
            assert_eq!(opened.segments[kv_ro], ro_segs_1);
        }
        close(background, engine3);
    });
}

/// The released Qwen3.6 checkpoint (`Qwen3_5MoeForConditionalGeneration`) whose headers the
/// start of a model with a vision tower loads: a tower whole on every rank, which merges
/// `2 × 2` patches into a row of `2048` BF16 features over three rotary axes.
fn qwen_vision() -> std::path::PathBuf {
    testkit::assets::QWEN3_6_35B_A3B.snapshot()
}

#[test]
#[ignore = "[hw:checkpoint] reads the headers of a released Qwen3.6 checkpoint, which the repository does not hold"]
fn a_meta_start_of_a_model_with_a_vision_tower_encodes_images_beside_its_prefills() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        // The fixture's launch, one rank of one group with prefill buckets of up to 32 tokens, over
        // the checkpoint, with the limits of a family that takes images.
        let mut launch = launch();
        launch.engine_config.device.device = proto::config::DeviceKind::Meta;
        launch.engine_config.model.model = qwen_vision().to_string_lossy().into_owned();
        launch.engine_config.model.generation_limits = unbounded();
        let storage = crate::storage::client::StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: launch.deployment.clone(),
            claim: server.claim(launch.epoch),
            tcp: None,
            peers: Vec::new(),
            epoch: launch.epoch,
            standby: false,
            standby_storage: Default::default(),
        };
        let liveness = Liveness::new(Arc::new(|| {}));
        let engine = start(
            background,
            &launch,
            &storage,
            built_in_schedule(),
            liveness,
            (
                Arc::new(crate::stats::Store::new()),
                Arc::new(registry::Unreachable),
            ),
            crate::process::control::StartProgress::detached(),
        )
        .unwrap();

        // The rank's one worker serves the prefills and the image encodings, which a prefill
        // computes into its runner's content staging before its forward. A row of an encoder output
        // is a row of features and its coordinates.
        let feature_bytes: u32 = 2048 * 2 + 3 * 4;
        assert_eq!(engine.execution.workers.len(), 1);
        for function in ["prefill", "decode", "encode_image"] {
            assert!(engine.execution.workers[0].serves(function), "{function}");
        }
        let (_, capacity) = &engine.schedulers.bounds.capacities[0];
        assert!(capacity.serves("encode_image"));
        assert_eq!(capacity.feature_bytes, feature_bytes);
        assert_ne!(capacity.encoder_identity, "");

        // The limits the engine reports: an image's grid within the widest prefill bucket, which
        // writes it whole, and its features at that many rows.
        assert_eq!(engine.schedulers.bounds.limits.max_vit_grid_tokens, 32);
        assert_eq!(
            engine.schedulers.bounds.limits.max_vision_feature_bytes,
            32 * u64::from(feature_bytes)
        );
        assert_ne!(engine.schedulers.bounds.limits.encoder_cache_entries, 0);

        // The session holds no encoder output: after the cache groups, the class of stored
        // trajectories follows, and no region holds images' features.
        {
            let (open, _) = engine.execution.head.as_ref().unwrap().session().unwrap();
            assert_eq!(usize::from(open.trajectory), capacity.cache_groups.len());
            assert!(
                open.regions
                    .iter()
                    .all(|region| !region.name.contains("encoders")),
                "{:?}",
                open.regions
                    .iter()
                    .map(|region| &region.name)
                    .collect::<Vec<_>>()
            );
        }

        let mut outputs = Vec::new();
        engine
            .close(background, |scheduler, output| {
                outputs.push((scheduler, output))
            })
            .unwrap();
        assert!(
            outputs
                .iter()
                .all(|(_, output)| !matches!(output, crate::scheduler::Output::Failed(_))),
            "{outputs:?}"
        );
    });
}

/// The launch of FastH3 (`FastVideo-FastH3-8-Step-V2`, read from its shard headers alone) served
/// by the MiniMax-H3 package on one meta rank of one group that holds every block MiniMax-H3
/// declares, at the deployment's one size and prompt capacity.
fn fast_h3_launch() -> EngineArgs {
    let mut launch = launch();
    let config = &mut launch.engine_config;
    config.device.device = proto::config::DeviceKind::Meta;
    config.model.model = testkit::assets::FAST_H3_8_STEP
        .snapshot()
        .to_string_lossy()
        .into_owned();
    config.model.root = Some(proto::checkpoint::RootFile::ModularIndex);
    config.model.max_model_len = 1024;
    config.package = Some(std::sync::Arc::new(testkit::layouts::package()));
    config.video = proto::config::VideoConfig {
        max_seconds: Some(4.0),
        sizes: Some(vec!["1344x768".to_owned()]),
        text_capacities: Some(vec![std::num::NonZeroU32::new(1024).unwrap()]),
        ..Default::default()
    };
    let groups = proto::config::WorkerGroupConfig::parse_file(
        r#"
[[worker_groups]]
id = "model"
ranks = ["cuda:0"]
queue_depth = 2

[worker_groups.blocks.transformer]
[worker_groups.blocks.text_encoder]
[worker_groups.blocks.video_decoder]
[worker_groups.blocks.audio_decoder]
"#,
        "localhost",
    )
    .unwrap();
    launch.group = groups[0].id.0.clone();
    config.parallel.worker_groups = groups;
    launch
}

/// A model whose contexts are no attention layer's keys and values (MiniMax-H3: its prompt's
/// features and conditioning keyed by content, its video and audio latents overwritten) starts:
/// its rank's arena holds the classes of its overwritten contexts alone, one checkpoint a
/// position since no appended class sets a block size, and its group states no token phase. The
/// rank places that arena's units at its Storage Server as a token model's rank places its own:
/// a successor epoch of the layout finds the region holding every unit past those it reserves,
/// over the segments the start's rank created.
#[test]
#[ignore = "[hw:checkpoint] reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_meta_start_of_a_model_of_overwritten_contexts_lays_out_their_classes_alone() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let launch = fast_h3_launch();
        let engine = start_on_meta(background, &server, &launch);

        assert_eq!(engine.execution.workers.len(), 1);
        let (_, capacity) = &engine.schedulers.bounds.capacities[0];
        // The video and audio latents, each a class of one request's state.
        assert_eq!(capacity.cache_groups.len(), 2);
        assert!(capacity.ingest_function().is_none());
        assert!(capacity.progress_function().is_none());
        {
            let (open, _) = engine.execution.head.as_ref().unwrap().session().unwrap();
            let overwritten: Vec<_> = open
                .classes
                .iter()
                .filter(|class| class.context == Some(storage::runtime::Context::Overwritten))
                .collect();
            assert_eq!(overwritten.len(), 2);
            assert!(open.classes.iter().all(|class| !matches!(
                class.context,
                Some(storage::runtime::Context::Appended { .. })
            )));
        }

        let (open, opened) = engine.execution.head.as_ref().unwrap().session().unwrap();
        let regions = kv_regions(&open);
        assert_eq!(regions.len(), 1, "the overwritten classes' one arena");
        let arena = regions[0];

        open_admission(background, &engine);
        let mut successor = launch.clone();
        successor.epoch = 2;
        let next_open = layout(&successor, &loaded(background, &successor), None).unwrap();
        let next = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            2,
            2,
            server.claim(2),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let _pairs = next.open(next_open).unwrap();
        let (_, next_opened) = next.session().unwrap();
        let limit = open.regions[arena].limit;
        assert_eq!(
            next_opened.regions[arena],
            (
                opened.regions[arena].0,
                limit - open.regions[arena].reserved
            )
        );
        let units: u32 = next_opened.segments[arena]
            .iter()
            .map(|(_, _, units)| units)
            .sum();
        assert_eq!(units, limit);
        next.close().unwrap();
        close(background, engine);
    });
}

/// What a worker group serving `functions` states, with a prefill bucket of `tokens` tokens and
/// encoder outputs of `feature_bytes` a token.
fn capacity(functions: &[&str], tokens: u32, feature_bytes: u32) -> Capacity {
    let mut encoders = BTreeMap::new();
    let mut buckets = vec![
        Shape::prefill(4, tokens, StepMode::PREFILL_OUTPUT),
        Shape::decode(4, false),
    ];
    for &f in functions {
        if f == "encode_image" {
            encoders.insert(proto::request::ImageEncoder::Vision, f.to_owned());
        } else if f == "encode_latent" {
            encoders.insert(proto::request::ImageEncoder::Latent, f.to_owned());
            buckets.push(Shape::host_tokens(f.to_owned(), 4, 0));
        }
    }
    Capacity {
        functions: functions.iter().map(|f| ((*f).to_owned(), 4)).collect(),
        slots: 4,
        kv_cache: None,
        cache_groups: Vec::new(),
        seeds: Vec::new(),
        buckets: buckets.into(),
        max_model_len: 4096,
        bos_token_id: 1,
        eos_token_ids: vec![2],
        token_history: 0,
        feature_bytes,
        encoder_identity: String::new(),
        call_window: 2,
        encoders,
    }
}

/// The limits a family that takes images configures: no bound of its own on their encodings.
fn unbounded() -> GenerationLimits {
    GenerationLimits {
        max_vae_grid_tokens: u32::MAX,
        max_vit_grid_tokens: u32::MAX,
        max_latent_feature_bytes: u64::MAX,
        max_vision_feature_bytes: u64::MAX,
        encoder_cache_entries: u32::MAX,
        max_logprobs: 20,
        ..GenerationLimits::default()
    }
}

#[test]
fn the_limits_an_engine_reports_are_the_lower_of_the_launch_s_and_its_groups() {
    // Groups that encode no image hold no encoding: whatever the launch states, a request with
    // an image is refused for want of a bound.
    let text = vec![(GroupId(0), capacity(&["prefill", "decode"], 2048, 0))];
    let ceilings = crate::scheduler::ceilings(text.iter().map(|(_, capacity)| capacity));
    let limits = lowered(unbounded(), &text, &ceilings);
    assert_eq!(
        (limits.max_vit_grid_tokens, limits.max_vision_feature_bytes),
        (0, 0)
    );
    assert_eq!(
        (limits.max_vae_grid_tokens, limits.max_latent_feature_bytes),
        (0, 0)
    );
    assert_eq!(limits.encoder_cache_entries, 0);
    assert_eq!(limits.max_logprobs, 20);

    // A group that encodes images holds a grid one prefill writes whole, and its features at
    // the bytes of a row of its encoder output.
    let vision = vec![(
        GroupId(0),
        capacity(&["prefill", "decode", "encode_image"], 2048, 4096),
    )];
    let ceilings = crate::scheduler::ceilings(vision.iter().map(|(_, capacity)| capacity));
    let limits = lowered(unbounded(), &vision, &ceilings);
    assert_eq!(limits.max_vit_grid_tokens, 2048);
    assert_eq!(limits.max_vision_feature_bytes, 2048 * 4096);
    assert_eq!(limits.max_latent_feature_bytes, 0);
    assert_eq!(limits.encoder_cache_entries, u32::MAX);

    // A launch that states less than the groups hold keeps its own.
    let stated = GenerationLimits {
        max_vit_grid_tokens: 1024,
        max_vision_feature_bytes: 1 << 20,
        ..unbounded()
    };
    let limits = lowered(stated, &vision, &ceilings);
    assert_eq!(limits.max_vit_grid_tokens, 1024);
    assert_eq!(limits.max_vision_feature_bytes, 1 << 20);
}

#[test]
fn shares_regions_is_none_without_device_kv_regions_and_reports_peer_segments_otherwise() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use storage::Segment;
        use storage::runtime::Opened;

        let mut args = launch();
        args.engine_config.device.device = proto::config::DeviceKind::Meta;
        let text_open = layout(&args, &loaded(background, &args), None).unwrap();
        let kv = kv_regions(&text_open);
        assert!(!kv.is_empty());

        // A session with no context class and no fixed-unit device region (such as a video
        // deployment whose products and trajectories have `units == 0`) reports `None` so layout
        // equality decides sharing.
        let mut no_kv_open = text_open.clone();
        for class in &mut no_kv_open.classes {
            class.units = 0;
            class.context = None;
        }
        assert!(kv_regions(&no_kv_open).is_empty());

        let empty = Opened {
            regions: Vec::new(),
            segments: vec![Vec::new(); text_open.regions.len()],
            limits: Vec::new(),
            registers: Vec::new(),
            session: 1,
            version: None,
            transports: Vec::new(),
        };
        assert_eq!(super::shares_regions(&no_kv_open, &empty, 2), None);
        assert_eq!(super::shares_regions(&text_open, &empty, 2), Some(false));

        let mut own = empty.clone();
        own.segments[kv[0]].push((
            Segment {
                epoch: 2,
                ordinal: 0,
            },
            0,
            64,
        ));
        assert_eq!(super::shares_regions(&text_open, &own, 2), Some(false));

        let mut peer = empty;
        peer.segments[kv[0]].push((
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            0,
            64,
        ));
        assert_eq!(super::shares_regions(&text_open, &peer, 2), Some(true));
    });
}
