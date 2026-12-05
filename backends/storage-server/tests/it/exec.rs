//! An exec of the state-holding process under load: the storage server passes everything it
//! holds to the process's next image, which goes on serving the same connections.
//!
//! The next image is a thread of the test process that goes on with the server's state
//! ([`Running::exec`]), as the daemon's next image does after its `exec`.

use std::os::fd::AsFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use storage::protocol::{ErrorKind, Item, Priority, TaskStatus};
use storage::{Claimant, Client, Role, Sharing};
use storage_server::Children;

use crate::server::PutWhole as _;
use crate::server::{
    GPU, Running, device, epoch_worker, head, host, key, memfd, scope, stand_in_program, tensor,
};
use crate::transfer::{Paths, calibration, end_of, span, tensor_region, transfer_pid};

/// An exec under load: four workers of a claimed epoch hold read-only and exclusive tensors in
/// host storage and storage on a GPU under its quota, and each goes on mapping, reserving and
/// copying through the Transfer Server while the process executes its next image. The server
/// passes itself on between two of their requests with every connection, tensor, storage,
/// reservation and the claim; the next image starts a Transfer Server of its own and serves the
/// same requests on without refusing copies submitted while the Transfer Server starts. The
/// Transfer Server is the stand-in of the tests' helper, which creates the storage on the GPU as
/// host memory.
#[test]
fn an_exec_under_load_hands_everything_over() {
    // The calibration the next image reads from the settings it is passed, as the server does.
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
    let children = Children::of(
        stand_in_program(),
        crate::server::NODE,
        &settings,
        None,
        None,
    )
    .unwrap();
    let mut server = Running::with_settings_and_children(settings, Some(children));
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
                        .reserve(GPU, 1000, Some(900), vec![(Item::Process, 10 + round % 40)])
                        .unwrap();
                    let copy = span(tensor_region(weights), 0, tensor_region(cache), 0, 64);
                    let task = worker
                        .copy(vec![copy], Priority::Background, round)
                        .expect("a copy across an exec waits for the Transfer Server");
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

    // The exec, while the workers' requests run.
    std::thread::sleep(Duration::from_millis(200));
    server.exec(Some(stand_in_program()));
    let deadline = Instant::now() + Duration::from_secs(60);
    passed.store(true, Ordering::Release);
    let second = transfer_pid(&server.socket, Some(first));
    assert_ne!(second, first);
    while after.load(Ordering::Acquire) < 40 {
        assert!(
            Instant::now() < deadline,
            "the workers stalled after the exec"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    stop.store(true, Ordering::Release);
    for worker in workers {
        let (_worker, destination) = worker.join().unwrap();
        assert_eq!(crate::transfer::read(&destination, 0, 64).len(), 64);
    }

    // The next image holds what the server held: the tensors, the claim and the quota.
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

/// A program that runs `command` via `/bin/sh -c`, forwarding the child entry arguments (`$@`),
/// opened as a [`storage_server::Program`] for the server's children. Using `/bin/sh` (an ELF
/// executable) avoids `fexecve` closing a `CLOEXEC` `#!` script descriptor before the interpreter
/// reads it.
fn shell_program(command: &str) -> storage_server::Program {
    crate::shell();
    storage_server::Program::open(
        std::path::Path::new("/bin/sh"),
        vec!["-c".into(), command.into(), "sh".into()],
    )
    .unwrap()
}

/// A device-storage allocation (as an engine wake creates its cache plane's segments) arriving
/// right after an exec while the next image's Transfer Server is still starting waits for it
/// to connect and succeeds rather than being refused as `Unavailable`.
#[test]
fn a_device_allocation_across_an_exec_waits_for_the_transfer_server() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("transfer.json");
    std::fs::write(
        &cal_path,
        serde_json::to_vec(&calibration(Paths::HOST)).unwrap(),
    )
    .unwrap();
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: 0,
            transfer_calibration: Some(cal_path),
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
    let mut server = Running::with_settings_and_children(settings, Some(children));
    let first = transfer_pid(&server.socket, None);

    let mut daemon = head(&server.socket);
    let scopes = vec![scope("text", 0)];
    let claim = daemon.claim(Claimant::Head, 1, scopes, Vec::new()).unwrap();
    daemon.publish(vec![1]).unwrap();

    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 1000, Some(900), vec![(Item::Process, 100)])
        .unwrap();

    // Stand-in Transfer Server that pauses 250 ms before exec'ing the helper, keeping the
    // post-exec startup window open deterministically.
    let helper = env!("CARGO_BIN_EXE_storage-server-helper");
    let delayed = shell_program(&format!(
        "sleep 0.25; exec '{helper}' --log-level warn stand-in-transfer \"$@\""
    ));
    server.exec(Some(delayed));

    // Immediately after thaw, while the new Transfer Server is still starting, allocate device
    // storage as an engine wake does.
    let started = Instant::now();
    let (storage, record, _fd) = worker
        .allocate(device(64, None).location, 64, None)
        .expect("a device allocation across an exec waits for the starting Transfer Server");
    assert!(
        started.elapsed() >= Duration::from_millis(200),
        "allocation returned before the delayed Transfer Server could have connected: {:?}",
        started.elapsed()
    );
    assert!(storage > 0);
    assert!(record.bytes >= 64, "allocated {} bytes", record.bytes);
    let second = transfer_pid(&server.socket, Some(first));
    assert_ne!(second, first);
}

/// If the Transfer Server fails to start after an exec, a device allocation waiting for it is
/// answered with `Unavailable` promptly once the child exits rather than hanging.
#[test]
fn a_device_allocation_returns_unavailable_when_the_transfer_server_fails_to_start() {
    let dir = tempfile::tempdir().unwrap();
    let cal_path = dir.path().join("transfer.json");
    std::fs::write(
        &cal_path,
        serde_json::to_vec(&calibration(Paths::HOST)).unwrap(),
    )
    .unwrap();
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: 0,
            transfer_calibration: Some(cal_path),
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
    let mut server = Running::with_settings_and_children(settings, Some(children));
    let _first = transfer_pid(&server.socket, None);

    let mut daemon = head(&server.socket);
    let scopes = vec![scope("text", 0)];
    let claim = daemon.claim(Claimant::Head, 1, scopes, Vec::new()).unwrap();
    daemon.publish(vec![1]).unwrap();

    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    worker
        .reserve(GPU, 1000, Some(900), vec![(Item::Process, 100)])
        .unwrap();

    let failing = shell_program("sleep 0.1; exit 1");
    server.exec(Some(failing));

    let started = Instant::now();
    let result = worker.allocate(device(64, None).location, 64, None);
    assert_eq!(crate::server::server_error(result), ErrorKind::Unavailable);
    assert!(
        started.elapsed() >= Duration::from_millis(80),
        "returned before the child exited: {:?}",
        started.elapsed()
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "waited too long after the Transfer Server failed to start: {:?}",
        started.elapsed()
    );
}
