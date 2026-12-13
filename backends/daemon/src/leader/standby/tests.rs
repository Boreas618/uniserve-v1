//! The standby rules over fake standbys: what the daemon does to a
//! domain's engines for each lifecycle event.

use std::collections::BTreeMap;

use hlse_core::updater::EpochRecordState;
use proto::admin::{Failure, FailureKind};
use proto::process::FaultKind;
use proto::request::StandbyStorage;

use super::*;

/// The serving launch number the fake standbys's processes are at.
const SERVING: u64 = 7;

/// A process whose next engine's launch number the caller took one after
/// the serving one, as the counter gives it.
fn process(host: &str, epoch: Option<u64>) -> RunningProcess {
    RunningProcess {
        host: host.to_owned(),
        group: format!("main-{host}"),
        rank: 0,
        launch: SERVING,
        standby_launch: Some(SERVING + 1),
        epoch,
    }
}

/// Facts of nodes whose devices have the share a serving process leaves.
fn roomy(hosts: &[&str]) -> BTreeMap<String, StandbyRoom> {
    hosts
        .iter()
        .map(|host| {
            (
                (*host).to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            )
        })
        .collect()
}

fn options(storage: StandbyStorage) -> StandbyOptions {
    StandbyOptions {
        enabled: true,
        storage: storage_policy(storage),
    }
}

fn serve(
    standbys: &mut Standbys,
    status: EpochRecordState,
    options: StandbyOptions,
    facts: &BTreeMap<String, StandbyRoom>,
) -> Vec<Action> {
    drive(
        standbys,
        Input::Serve {
            status,
            options,
            facts: facts.iter().map(|(h, r)| (h.clone(), *r)).collect(),
        },
    )
}

fn parked_one(standbys: &mut Standbys, host: &str, launch: u64) -> Vec<Action> {
    drive(
        standbys,
        Input::Parked {
            host: host.to_owned(),
            launch,
        },
    )
}

fn allocated_one(standbys: &mut Standbys, host: &str, launch: u64) -> Vec<Action> {
    drive(
        standbys,
        Input::Allocated {
            host: host.to_owned(),
            launch,
        },
    )
}

fn failed(standbys: &mut Standbys, host: &str, failure: &Failure) -> Vec<Action> {
    drive(
        standbys,
        Input::Failed {
            host: host.to_owned(),
            replaces_domain: failure.kind.replaces_domain(),
        },
    )
}

fn promoted(standbys: &mut Standbys, host: &str, launch: u64) -> Vec<Action> {
    drive(
        standbys,
        Input::Promoted {
            host: host.to_owned(),
            launch,
        },
    )
}

fn promote_failed(standbys: &mut Standbys, host: &str) -> Vec<Action> {
    drive(
        standbys,
        Input::PromoteFailed {
            host: host.to_owned(),
        },
    )
}

fn relaunched(standbys: &mut Standbys, host: &str, launch: u64) -> Vec<Action> {
    drive(
        standbys,
        Input::Relaunched {
            host: host.to_owned(),
            launch,
        },
    )
}

fn standby_lost(standbys: &mut Standbys, host: &str) -> Vec<Action> {
    drive(
        standbys,
        Input::StandbyLost {
            host: host.to_owned(),
        },
    )
}

fn retired(standbys: &mut Standbys, host: &str) -> Vec<Action> {
    drive(
        standbys,
        Input::Retired {
            host: host.to_owned(),
        },
    )
}

fn unusable(standbys: &mut Standbys, host: &str) -> Vec<Action> {
    drive(
        standbys,
        Input::Unusable {
            host: host.to_owned(),
        },
    )
}

/// A failure of `kind` on device 0.
fn failure(kind: FailureKind) -> Failure {
    Failure {
        kind,
        reason: String::new(),
        device: Some(0),
    }
}

/// A device fault: a context that holds a sticky error.
const DEVICE: FailureKind = FailureKind::Fault(FaultKind::Device);

fn spawn(host: &str, launch: u64, storage: Storage) -> Action {
    Action::Spawn {
        host: host.to_owned(),
        group: format!("main-{host}"),
        rank: 0,
        launch,
        storage,
    }
}

fn allocate(host: &str) -> Action {
    Action::Allocate {
        host: host.to_owned(),
        group: format!("main-{host}"),
        rank: 0,
    }
}

fn promote(host: &str, launch: u64) -> Action {
    Action::Promote {
        host: host.to_owned(),
        launch,
    }
}

fn stop(host: &str, launch: u64) -> Action {
    Action::Stop {
        host: host.to_owned(),
        group: format!("main-{host}"),
        launch,
    }
}

fn relaunch(host: &str, launch: u64) -> Action {
    Action::Relaunch {
        host: host.to_owned(),
        group: format!("main-{host}"),
        rank: 0,
        launch,
    }
}

fn terminate(host: &str, launch: u64) -> Action {
    Action::Terminate {
        host: host.to_owned(),
        launch,
    }
}

fn migrate(host: &str) -> Action {
    Action::Migrate {
        host: host.to_owned(),
    }
}

/// Two domains: `a` alone, and `b` and `c` sharing cross-node epoch 3.
fn standbys() -> Standbys {
    Standbys::new(vec![
        process("a", None),
        process("b", Some(3)),
        process("c", Some(3)),
    ])
}

/// Starts the standby of every domain.
fn start(standbys: &mut Standbys) {
    let actions = serve(
        standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(
        actions,
        vec![
            spawn("a", SERVING + 1, Storage::Resident),
            spawn("b", SERVING + 1, Storage::Resident),
            spawn("c", SERVING + 1, Storage::Resident),
        ]
    );
}

/// Reports every standby as prepared and parked.
fn parked(standbys: &mut Standbys) {
    for host in ["a", "b", "c"] {
        parked_one(standbys, host, SERVING + 1);
    }
}

/// The launch numbers the caller takes for the next engine of `hosts`, as
/// its counter gives them.
fn allocated(standbys: &mut Standbys, hosts: &[&str], launch: u64) {
    for host in hosts {
        allocated_one(standbys, host, launch);
    }
}

/// The hosts of each domain, as the standbys derives them.
fn domains(standbys: &Standbys) -> Vec<Vec<String>> {
    standbys
        .domains()
        .into_iter()
        .map(|domain| {
            domain
                .into_iter()
                .map(|process| process.host.clone())
                .collect()
        })
        .collect()
}

#[test]
fn the_domains_follow_the_cross_node_epochs() {
    let standbys = Standbys::new(vec![
        process("a", None),
        process("b", Some(3)),
        process("c", Some(3)),
        process("d", None),
        process("e", Some(5)),
    ]);
    assert_eq!(
        domains(&standbys),
        vec![
            vec!["a".to_owned()],
            vec!["b".to_owned(), "c".to_owned()],
            vec!["d".to_owned()],
            vec!["e".to_owned()],
        ]
    );
}

#[test]
fn a_serving_epoch_starts_one_standby_a_launch_ahead_of_each_member() {
    let mut standbys = standbys();
    start(&mut standbys);
    // The standbys exist: serving again starts none beside them.
    let again = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert!(again.is_empty());
    let phases: Vec<&str> = standbys
        .state()
        .iter()
        .map(|domain| domain.phase.as_str())
        .collect();
    assert_eq!(phases, vec!["starting", "starting"]);
}

#[test]
fn the_standby_launch_is_the_epoch_layers_number_and_is_never_computed() {
    let mut standbys = Standbys::new(vec![
        RunningProcess {
            standby_launch: Some(1000),
            ..process("a", None)
        },
        RunningProcess {
            standby_launch: Some(2001),
            ..process("b", Some(3))
        },
        RunningProcess {
            standby_launch: Some(2002),
            ..process("c", Some(3))
        },
    ]);
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(
        actions,
        vec![
            spawn("a", 1000, Storage::Resident),
            spawn("b", 2001, Storage::Resident),
            spawn("c", 2002, Storage::Resident),
        ],
        "the rules carry the counter's numbers verbatim, even far above serving"
    );
}

#[test]
fn an_epoch_that_does_not_serve_keeps_no_standby() {
    let mut standbys = standbys();
    for status in [
        EpochRecordState::Preparing,
        EpochRecordState::Trial,
        EpochRecordState::Released,
    ] {
        let actions = serve(
            &mut standbys,
            status,
            options(StandbyStorage::Auto),
            &roomy(&["a", "b", "c"]),
        );
        assert!(actions.is_empty(), "{status:?} keeps a standby");
    }
    let disabled = serve(
        &mut standbys,
        EpochRecordState::Serving,
        StandbyOptions {
            enabled: false,
            storage: storage_policy(StandbyStorage::Auto),
        },
        &roomy(&["a", "b", "c"]),
    );
    assert!(disabled.is_empty(), "worker_config.standby is off");
}

#[test]
fn a_parked_domain_is_promoted_on_a_sticky_fault_and_a_new_standby_follows() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    let phases: Vec<&str> = standbys
        .state()
        .iter()
        .map(|domain| domain.phase.as_str())
        .collect();
    assert_eq!(phases, vec!["parked", "parked"]);

    // One promotion per parked engine of the failing domain, all in one step;
    // the node in no cross-node group keeps its own standby.
    let actions = failed(&mut standbys, "b", &failure(DEVICE));
    assert_eq!(
        actions,
        vec![promote("b", SERVING + 1), promote("c", SERVING + 1)]
    );

    // A further fault in the same round changes nothing: the first wins.
    assert!(failed(&mut standbys, "c", &failure(DEVICE)).is_empty());

    assert!(promoted(&mut standbys, "b", SERVING + 1).is_empty());
    // The last acknowledgement stops the old launch of the domain's members.
    assert_eq!(
        promoted(&mut standbys, "c", SERVING + 1),
        vec![stop("b", SERVING), stop("c", SERVING)]
    );

    // The promoted launch is `SERVING + 1`, the launch the epoch
    // record now names; the caller takes the next number from its
    // counter, so the domain's next standby is at `SERVING + 2`, never beside
    // the old launch.
    allocated(&mut standbys, &["b", "c"], SERVING + 2);
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(
        actions,
        vec![
            spawn("b", SERVING + 2, Storage::Resident),
            spawn("c", SERVING + 2, Storage::Resident),
        ]
    );
}

#[test]
fn a_request_level_failure_promotes_nothing() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    for kind in [
        FailureKind::NonFiniteLogits,
        FailureKind::ScheduleRolledBack,
        FailureKind::Fault(FaultKind::Work),
    ] {
        assert!(
            failed(&mut standbys, "b", &failure(kind)).is_empty(),
            "{kind} replaced the domain"
        );
    }
    let phases: Vec<&str> = standbys
        .state()
        .iter()
        .map(|domain| domain.phase.as_str())
        .collect();
    assert_eq!(phases, vec!["parked", "parked"]);
    // The domain still promotes on a process-fatal fault.
    assert_eq!(
        failed(&mut standbys, "b", &failure(DEVICE)),
        vec![promote("b", SERVING + 1), promote("c", SERVING + 1)]
    );
}

#[test]
fn a_domain_with_a_member_that_has_no_parked_standby_relaunches_wholly() {
    let mut standbys = standbys();
    start(&mut standbys);
    // `b` parked; `c` is still starting.
    parked_one(&mut standbys, "b", SERVING + 1);
    // The caller takes the next number for each member's replacement.
    allocated(&mut standbys, &["b", "c"], SERVING + 2);
    let actions = failed(&mut standbys, "b", &failure(DEVICE));
    assert_eq!(
        actions,
        vec![
            terminate("b", SERVING + 1),
            relaunch("b", SERVING + 2),
            terminate("c", SERVING + 1),
            stop("c", SERVING),
            relaunch("c", SERVING + 2),
        ],
        "a member without a parked standby relaunches its whole domain"
    );

    relaunched(&mut standbys, "b", SERVING + 2);
    relaunched(&mut standbys, "c", SERVING + 2);
    allocated(&mut standbys, &["b", "c"], SERVING + 3);
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(
        actions,
        vec![
            spawn("b", SERVING + 3, Storage::Resident),
            spawn("c", SERVING + 3, Storage::Resident),
        ]
    );
}

#[test]
fn a_replacement_waits_for_the_epoch_layers_launch_numbers() {
    let mut standbys = standbys();
    start(&mut standbys);
    // Both standbys are gone; their numbers were spent when they started.
    standby_lost(&mut standbys, "b");
    assert_eq!(standby_lost(&mut standbys, "c"), vec![]);
    // The fault cannot start the replacement: the rules do not mint a number.
    assert_eq!(
        failed(&mut standbys, "b", &failure(DEVICE)),
        vec![allocate("b"), allocate("c")]
    );
    assert_eq!(standbys.state()[1].phase.as_str(), "allocating");
    // The first number is not enough; the round starts with the last one.
    assert!(allocated_one(&mut standbys, "b", 41).is_empty());
    // The failed node's engine is gone, so it is not stopped; its sibling
    // still serves at the old launch and is stopped before its
    // replacement starts.
    assert_eq!(
        allocated_one(&mut standbys, "c", 42),
        vec![relaunch("b", 41), stop("c", SERVING), relaunch("c", 42)]
    );
    assert_eq!(standbys.state()[1].phase.as_str(), "relaunching");
}

#[test]
fn a_parked_standby_that_dies_leaves_the_domain_to_a_relaunch() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    // A standby dies (its device faulted): the domain's standby epoch is
    // one, so the other members' standbys are dropped with it.
    assert_eq!(
        standby_lost(&mut standbys, "c"),
        vec![terminate("b", SERVING + 1)]
    );
    allocated(&mut standbys, &["b", "c"], SERVING + 2);
    let actions = failed(&mut standbys, "c", &failure(FailureKind::ProcessExit));
    assert!(
        actions
            .iter()
            .all(|action| !matches!(action, Action::Promote { .. })),
        "nothing is promoted without a parked standby"
    );
    assert!(actions.contains(&relaunch("b", SERVING + 2)));
    assert!(actions.contains(&relaunch("c", SERVING + 2)));
}

#[test]
fn an_epoch_that_stops_serving_retires_its_standby_and_its_domain_goes_on_short() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    // The epoch stops serving on `c`: the standby rules own that standby and
    // stop it, so the caller never needs its launch number.
    assert_eq!(
        retired(&mut standbys, "c"),
        vec![terminate("c", SERVING + 1)]
    );
    // A fault of the retired node replaces nothing.
    assert!(failed(&mut standbys, "c", &failure(DEVICE)).is_empty());
    // The domain's remaining member is promoted alone.
    assert_eq!(
        failed(&mut standbys, "b", &failure(DEVICE)),
        vec![promote("b", SERVING + 1)]
    );
    assert_eq!(
        promoted(&mut standbys, "b", SERVING + 1),
        vec![stop("b", SERVING)]
    );
    // Serving again starts no standby on the retired node.
    allocated(&mut standbys, &["b"], SERVING + 2);
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(actions, vec![spawn("b", SERVING + 2, Storage::Resident)]);
}

#[test]
fn a_device_that_needs_a_reset_stops_its_domain_without_relaunching_and_migrates() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    // `c`'s GPU requires hardware recovery: its standby and every other member of its failure
    // domain are stopped without relaunching on the old layout, and `Migrate` hands placement off
    // to a failover configuration revision.
    let actions = unusable(&mut standbys, "c");
    assert_eq!(
        actions,
        vec![
            terminate("c", SERVING + 1),
            terminate("b", SERVING + 1),
            stop("b", SERVING),
            migrate("c"),
        ]
    );
    // The dead node's fault replaces nothing: it is already gone.
    assert!(failed(&mut standbys, "c", &failure(DEVICE)).is_empty());
}

#[test]
fn every_member_is_asked_to_promote_before_any_acknowledgement_is_awaited() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    // The whole round's promotions are returned in one call, so the caller
    // issues them all before it awaits any acknowledgement (a suspended epoch
    // restores its communication together).
    let actions = failed(
        &mut standbys,
        "c",
        &failure(FailureKind::Fault(FaultKind::ProcessExit)),
    );
    assert_eq!(
        actions,
        vec![promote("b", SERVING + 1), promote("c", SERVING + 1)]
    );
}

#[test]
fn a_promotion_that_fails_relaunches_the_domain() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked(&mut standbys);
    failed(&mut standbys, "b", &failure(DEVICE));
    promoted(&mut standbys, "b", SERVING + 1);
    allocated(&mut standbys, &["b", "c"], SERVING + 2);
    let actions = promote_failed(&mut standbys, "c");
    // The node whose promotion failed has no serving engine to stop; every
    // other member of the domain is stopped and started again.
    assert_eq!(
        actions,
        vec![
            terminate("b", SERVING + 1),
            stop("b", SERVING),
            relaunch("b", SERVING + 2),
            terminate("c", SERVING + 1),
            relaunch("c", SERVING + 2),
        ]
    );
    assert!(
        actions
            .iter()
            .all(|action| !matches!(action, Action::Spawn { .. })),
        "no standby starts while the domain relaunches"
    );
}

#[test]
fn one_crowded_device_suspends_the_whole_domain() {
    let mut standbys = standbys();
    let mut facts = roomy(&["a", "b", "c"]);
    facts.get_mut("b").expect("b's facts").crowded = true;
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &facts,
    );
    assert_eq!(
        actions,
        vec![
            spawn("a", SERVING + 1, Storage::Resident),
            spawn("b", SERVING + 1, Storage::Suspended),
            spawn("c", SERVING + 1, Storage::Suspended),
        ],
        "b's crowded device suspends b and c together, never a alone"
    );
}

/// A node's suspended graph pools fit in its host's room, which counts what the host regions no
/// running epoch names return as they retire for new host storage: graph pools the available
/// memory alone cannot hold fit once those bytes are counted, and not while they fall short.
#[test]
fn the_host_regions_no_epoch_names_count_toward_a_suspended_standby() {
    let node = |unnamed| proto::admin::NodeUsage {
        host: "a".to_owned(),
        quotas: vec![storage::protocol::Quota {
            gpu: [0; 16],
            deployment: Some("model".to_owned()),
            total: 1000,
            limit: Some(900),
            reservations: vec![storage::protocol::Reservation {
                tag: storage::StorageTag::GraphPool,
                scope: None,
                epochs: vec![1],
                segment: None,
                bytes: 100,
            }],
            host_link_bytes_per_second: None,
        }],
        // 150 bytes available less a reserve of 40 and 30 unallocated: a room of 80.
        host_storage: storage::protocol::HostStorage {
            available: 150,
            reserve: 40,
            unallocated: 30,
            unnamed,
        },
        tasks: Vec::new(),
        devices: Vec::new(),
    };
    let fits = |unnamed| rooms(&[node(unnamed)], "model")["a"].fits_suspended;

    assert!(!fits(0), "100 bytes of graph pools exceed a room of 80");
    assert!(!fits(19), "19 returned bytes leave the room a byte short");
    assert!(fits(20), "20 returned bytes make the room 100");
}

#[test]
fn a_standby_that_cannot_fit_even_suspended_is_not_kept() {
    let mut standbys = standbys();
    let mut facts = roomy(&["a", "b", "c"]);
    let c = facts.get_mut("c").expect("c's facts");
    c.crowded = true;
    c.fits_suspended = false;
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &facts,
    );
    assert_eq!(
        actions,
        vec![spawn("a", SERVING + 1, Storage::Resident)],
        "the b/c domain keeps no standby when c cannot hold one"
    );
    // Without a standby the domain is replaced by a relaunch, with the
    // numbers the caller already took (nothing consumed them).
    let actions = failed(&mut standbys, "b", &failure(DEVICE));
    assert!(actions.contains(&relaunch("b", SERVING + 1)));
    assert!(actions.contains(&relaunch("c", SERVING + 1)));
}

#[test]
fn a_standby_that_fails_to_start_is_left_out() {
    let mut standbys = standbys();
    start(&mut standbys);
    assert!(standby_lost(&mut standbys, "a").is_empty());
    assert_eq!(standbys.state()[0].phase.as_str(), "absent");
    allocated(&mut standbys, &["a"], SERVING + 2);
    let actions = failed(&mut standbys, "a", &failure(FailureKind::Stalled));
    assert_eq!(actions, vec![relaunch("a", SERVING + 2)]);
    relaunched(&mut standbys, "a", SERVING + 2);
    allocated(&mut standbys, &["a"], SERVING + 3);
    let actions = serve(
        &mut standbys,
        EpochRecordState::Serving,
        options(StandbyStorage::Auto),
        &roomy(&["a", "b", "c"]),
    );
    assert_eq!(actions, vec![spawn("a", SERVING + 3, Storage::Resident)]);
}

#[test]
fn a_standby_report_of_another_launch_does_not_park_it() {
    let mut standbys = standbys();
    start(&mut standbys);
    parked_one(&mut standbys, "a", SERVING);
    assert_eq!(standbys.state()[0].phase.as_str(), "starting");
    parked_one(&mut standbys, "a", SERVING + 1);
    assert_eq!(standbys.state()[0].phase.as_str(), "parked");
}
