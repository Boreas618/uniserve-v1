//! Restarts in place: a server whose successor does not take it over goes on, and one under
//! load hands everything it holds to its successor.
//!
//! The successor is a process of the tests' helper executable: one that ends before it
//! answers, as one of a build that cannot serve does, or one that serves the `storage-server`
//! command and takes the server over.

use std::os::fd::AsFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ::storage::protocol::{ErrorKind, Item, Priority, TaskStatus};
use ::storage::runtime::{Completion, OwnerId, Request};
use ::storage::{Access, Claimant, Client, Error, Role};
use storage_server::Children;

use crate::server::{
    GPU, Running, device, epoch_worker, head, helper, host, key, memfd, scope, tensor,
};
use crate::sessions::{DECODE, PREFILL, Scheduler, layout};
use crate::transfer::{Paths, calibration, end_of, span, tensor_region, transfer_pid};

/// A restart in place whose successor ends without taking the server over
/// is given up: the buffer pools take requests again and the server goes on
/// serving.
#[test]
fn a_server_whose_successor_ends_without_taking_it_over_goes_on() {
    let server = Running::with_children(None);
    let mut engine = crate::server::engine_head(&server.socket, 0);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut schedulers = Scheduler::all(&opened, descriptors);

    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    // A successor that refuses its command line ends before it answers.
    let program = helper();
    let refused = || vec!["--log-level".to_owned(), "unknown".to_owned()];
    let successor = operator.restart(program.image(), refused(), None).unwrap();
    assert!(successor > 0);

    // The pools serve again once the restart is given up.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: PREFILL,
    };
    assert_eq!(schedulers[0].ask(attach), Completion::Attached { slot: 1 });
    assert_eq!(operator.list().unwrap().buffer_pools.len(), 1);

    // The restart is no longer under way: another may begin, and is given
    // up alike.
    operator.restart(program.image(), refused(), None).unwrap();
    let attach = Request::Attach {
        owner: OwnerId(2),
        group: DECODE,
    };
    assert_eq!(schedulers[1].ask(attach), Completion::Attached { slot: 1 });
}

/// A restart in place under load: four workers of a claimed epoch hold read-only and exclusive
/// tensors in host storage and storage on a GPU under its quota, and each goes on mapping,
/// reserving and copying through the Transfer Server while an operator restarts the server in
/// place. The successor, a process of the tests' helper, takes the server over between two of
/// their requests with every connection, tensor, storage, reservation and the claim, starts a
/// Transfer Server of its own, and serves the same requests on; a copy submitted while it has
/// none is refused as unavailable and submitted again. The run's trace, the two processes' files,
/// is a behaviour of the device storage model (`tools/verification/device-storage`).
#[test]
fn a_restart_in_place_under_load_hands_everything_over() {
    // The calibration the successor reads from the settings it is handed, as the server does.
    let calibrated = tempfile::tempdir().unwrap();
    let path = calibrated.path().join("transfer.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&calibration(Paths::HOST)).unwrap(),
    )
    .unwrap();
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: 0,
            transfer_calibration: Some(path),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let children = Children::of(helper(), &settings).unwrap();
    let server = Running::with_settings_and_children(settings, Some(children));
    let first = transfer_pid(&server.socket, None);

    let mut daemon = head(&server.socket);
    let scopes: Vec<_> = (0..4).map(|rank| scope("text", rank)).collect();
    let claim = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let handed = Arc::new(AtomicBool::new(false));
    let after = Arc::new(AtomicU64::new(0));
    let workers: Vec<_> = (0..4_u8)
        .map(|rank| {
            let mut worker =
                epoch_worker(&server.socket, scopes[usize::from(rank)].clone(), 1, claim);
            let (weights, cache) = (10 + rank, 20 + rank);
            let source = memfd(&[rank; 64]);
            let destination = memfd(&[0; 64]);
            let segment = memfd(&[0; 4]);
            worker
                .put(
                    vec![
                        tensor(key(weights), "weights", 0, 0, Access::ReadOnly),
                        tensor(key(cache), "cache", 1, 0, Access::Exclusive),
                        tensor(key(30 + rank), "planes", 2, 0, Access::Exclusive),
                    ],
                    &[
                        (host(64), source.as_fd()),
                        (host(64), destination.as_fd()),
                        (device(100, None), segment.as_fd()),
                    ],
                )
                .unwrap();
            let (stop, handed, after) =
                (Arc::clone(&stop), Arc::clone(&handed), Arc::clone(&after));
            std::thread::spawn(move || {
                let mut round = 0_u64;
                while !stop.load(Ordering::Acquire) {
                    let (got, _) = worker
                        .get(vec![key(weights)], ::storage::Mode::Read, Vec::new())
                        .unwrap();
                    assert_eq!(got.tensors.len(), 1);
                    worker
                        .reserve(GPU, 1000, Some(900), vec![(Item::Process, 10 + round % 40)])
                        .unwrap();
                    let copy = span(tensor_region(weights), 0, tensor_region(cache), 0, 64);
                    let task = loop {
                        match worker.copy(vec![copy.clone()], Priority::Background, round) {
                            Ok(task) => break task,
                            // Between the handover and the successor's Transfer Server's hello.
                            Err(Error::Server {
                                kind: ErrorKind::Unavailable,
                                ..
                            }) => std::thread::sleep(Duration::from_millis(5)),
                            Err(error) => panic!("a copy was refused: {error}"),
                        }
                    };
                    assert_eq!(end_of(&mut worker, task), (64, TaskStatus::Complete));
                    if handed.load(Ordering::Acquire) {
                        after.fetch_add(1, Ordering::AcqRel);
                    }
                    round += 1;
                }
                (worker, destination)
            })
        })
        .collect();

    // The restart, while the workers' requests run.
    std::thread::sleep(Duration::from_millis(200));
    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    let arguments = helper().prefix().to_vec();
    let successor = operator.restart(helper().image(), arguments, None).unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while server.successor() != Some(successor) {
        assert!(
            Instant::now() < deadline,
            "the successor did not take the server over"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    handed.store(true, Ordering::Release);
    let second = transfer_pid(&server.socket, Some(first));
    assert_ne!(second, first);
    while after.load(Ordering::Acquire) < 40 {
        assert!(
            Instant::now() < deadline,
            "the workers stalled after the handover"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    stop.store(true, Ordering::Release);
    for worker in workers {
        let (_worker, destination) = worker.join().unwrap();
        assert_eq!(crate::transfer::read(&destination, 0, 64).len(), 64);
    }

    // The successor holds what the server held: the tensors, the claim and the quota.
    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    let listing = operator.list().unwrap();
    assert_eq!(listing.tensors.len(), 12);
    let held = daemon.claim(Claimant::Head, 1, scopes, Vec::new()).unwrap();
    assert_eq!(held, claim);
    let mut observer = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let quota = crate::server::quota_of(&mut observer);
    assert_eq!(quota.limit, Some(900));
    assert!(quota.usage() >= 400, "{quota:?}");
}
