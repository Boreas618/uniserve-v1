//! The storage server's handover to a successor under load: the successor goes on serving the
//! same connections, and supervising the same children, from the boundary on.
//!
//! The successor is a thread of the test process that takes the server over across a socket
//! pair ([`Running::hand_over`]), as the process that serves after the state-holding process
//! does.

use std::os::fd::AsFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use storage::protocol::{Priority, StorageTag, TaskStatus};
use storage::{Claimant, Client, Role, Sharing};
use storage_server::Children;

use crate::server::PutWhole as _;
use crate::server::{
    GPU, Running, device, epoch_worker, head, host, key, memfd, scope, stand_in_program, tensor,
};
use crate::transfer::{Paths, calibration, end_of, span, tensor_region, transfer_pid};

/// A server running the tests' stand-in Transfer Server, which creates the storage on the GPU as
/// host memory, with the calibration it reads from its settings.
fn with_transfer_server() -> (Running, tempfile::TempDir) {
    let calibrated = tempfile::tempdir().unwrap();
    let path = calibrated.path().join("transfer.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&calibration(Paths::HOST)).unwrap(),
    )
    .unwrap();
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: Some(0),
            transfer_calibration: Some(path),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let children = Children::of(
        stand_in_program(),
        crate::server::NODE,
        &settings,
        None,
        None,
    )
    .unwrap();
    let server = Running::with_settings_and_children(settings, Some(children));
    (server, calibrated)
}

/// A handover under load: four workers of a claimed epoch hold read-only and exclusive tensors in
/// host storage and storage on a GPU under its quota, and each goes on mapping, reserving and
/// copying through the Transfer Server while the server hands itself over. The successor serves
/// every connection, tensor, storage, reservation and the claim from the boundary on, with the
/// same Transfer Server process, and no request is refused across it.
#[test]
fn a_handover_under_load_hands_everything_over() {
    let (mut server, _calibrated) = with_transfer_server();
    let first = transfer_pid(&server.socket, None);
    let mut daemon = head(&server.socket);
    let scopes: Vec<_> = (0..4).map(|rank| scope("text", rank)).collect();
    let claim = daemon
        .claim(Claimant::Head, 1, scopes.clone(), Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let passed = Arc::new(AtomicBool::new(false));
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
                .put_whole(
                    vec![
                        tensor(key(weights), "weights", 0, 0, Sharing::Shared),
                        tensor(key(cache), "cache", 1, 0, Sharing::Private),
                        tensor(key(30 + rank), "planes", 2, 0, Sharing::Private),
                    ],
                    &[
                        (host(64), source.as_fd()),
                        (host(64), destination.as_fd()),
                        (device(100, None), segment.as_fd()),
                    ],
                )
                .unwrap();
            let (stop, passed, after) =
                (Arc::clone(&stop), Arc::clone(&passed), Arc::clone(&after));
            std::thread::spawn(move || {
                let mut round = 0_u64;
                while !stop.load(Ordering::Acquire) {
                    let (got, _) = worker
                        .get(vec![key(weights)], ::storage::Mode::Read, Vec::new())
                        .unwrap();
                    assert_eq!(got.tensors.len(), 1);
                    worker
                        .reserve(
                            GPU,
                            1000,
                            Some(900),
                            vec![(StorageTag::Process, 10 + round % 40)],
                        )
                        .unwrap();
                    let copy = span(tensor_region(weights), 0, tensor_region(cache), 0, 64);
                    let task = worker
                        .copy(vec![copy], Priority::Background, round)
                        .expect("a copy across the handover is served");
                    assert_eq!(end_of(&mut worker, task), (64, TaskStatus::Complete));
                    if passed.load(Ordering::Acquire) {
                        after.fetch_add(1, Ordering::AcqRel);
                    }
                    round += 1;
                }
                (worker, destination)
            })
        })
        .collect();

    // The handover, while the workers' requests run.
    std::thread::sleep(Duration::from_millis(200));
    server.hand_over(Some(stand_in_program()));
    let deadline = Instant::now() + Duration::from_secs(60);
    passed.store(true, Ordering::Release);
    assert_eq!(transfer_pid(&server.socket, None), first);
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

/// A Transfer Server that ends after the handover is the successor's to start again: the
/// successor sees the process it took over end, has it reaped and starts the next one from its
/// own program, through which its copies then end. The stand-in copies no bytes.
#[test]
fn a_successor_starts_the_transfer_server_again_once_it_ends() {
    let (mut server, _calibrated) = with_transfer_server();
    let first = transfer_pid(&server.socket, None);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let (source, destination) = (memfd(&[5; 64]), memfd(&[0; 64]));
    worker
        .put_whole(
            vec![
                tensor(key(1), "weights", 0, 0, Sharing::Shared),
                tensor(key(2), "cache", 1, 0, Sharing::Private),
            ],
            &[(host(64), source.as_fd()), (host(64), destination.as_fd())],
        )
        .unwrap();

    server.hand_over(Some(stand_in_program()));
    let process = rustix::process::Pid::from_raw(first).unwrap();
    rustix::process::kill_process(process, rustix::process::Signal::KILL).unwrap();
    let second = transfer_pid(&server.socket, Some(first));
    assert_ne!(second, first);

    let copy = span(tensor_region(1), 0, tensor_region(2), 0, 64);
    let task = worker.copy(vec![copy], Priority::Background, 0).unwrap();
    assert_eq!(end_of(&mut worker, task), (64, TaskStatus::Complete));
}
