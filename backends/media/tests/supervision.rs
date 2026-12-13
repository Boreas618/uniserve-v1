//! The supervised `hlse-media` client's bounds on a child that does not answer, in the build
//! every serving binary links (no `ffmpeg` feature): `/bin/sh` stand-ins play the child.

#![cfg(test)]

use std::num::NonZeroUsize;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use media::limits::{CALL_GRACE, ChildLimits};
use media::subprocess::SupervisedClient;

/// Writes an executable stand-in for `hlse-media` that takes its channel and never answers (a
/// decode that does not end), recording its pid at each spawn.
fn hung_child(directory: &Path) -> PathBuf {
    let script = directory.join("hlse-media");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho $$ >> '{pids}'\nexec sleep 60\n",
            pids = directory.join("pids").display(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

fn spawned(directory: &Path) -> Vec<u32> {
    std::fs::read_to_string(directory.join("pids"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect()
}

/// Whether process `pid` is gone, reaped included: a zombie still has its `/proc` entry.
fn reaped(pid: u32) -> bool {
    !Path::new("/proc").join(pid.to_string()).exists()
}

/// A call its child does not answer fails once its deadline and the grace have passed: the child
/// is killed and reaped before the call returns, and the request is not sent again. While it
/// waits, the call holds only its own child: a second call started after it runs on a child of
/// its own and ends at its own, shorter deadline, before the first call does.
#[test]
fn an_unanswered_call_ends_its_child_at_the_deadline_and_holds_only_that_child() {
    let directory = tempfile::tempdir().unwrap();
    let client = Arc::new(
        SupervisedClient::with_executable(hung_child(directory.path())).with_limits(ChildLimits {
            max_processes: NonZeroUsize::new(2).unwrap(),
            ..ChildLimits::for_host()
        }),
    );
    let long = Duration::from_secs(3);
    let short = Duration::from_millis(100);
    let slack = Duration::from_secs(2);

    let probe = |client: &Arc<SupervisedClient>, timeout: Duration| {
        let (done, result) = mpsc::channel();
        let probing = Arc::clone(client);
        let started = Instant::now();
        std::thread::spawn(move || {
            let outcome = probing.probe_container(b"not a container", &["mov"], timeout);
            let _ = done.send((outcome.is_err(), started.elapsed()));
        });
        result
    };
    let first = probe(&client, long);
    let started = Instant::now();
    while spawned(directory.path()).is_empty() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "no child started"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let second = probe(&client, short);

    let (failed, elapsed) = second
        .recv_timeout(short + CALL_GRACE + slack)
        .expect("the second call ended at its own deadline, not behind the first");
    assert!(failed);
    assert!(elapsed >= short + CALL_GRACE, "{elapsed:?}");
    assert!(
        first.try_recv().is_err(),
        "the first call is still waiting for its own child"
    );

    let (failed, elapsed) = first
        .recv_timeout(long + CALL_GRACE + slack)
        .expect("the first call ended");
    assert!(failed);
    assert!(elapsed >= long + CALL_GRACE, "{elapsed:?}");
    let children = spawned(directory.path());
    assert_eq!(
        children.len(),
        2,
        "one child per call: no request is sent again"
    );
    assert!(
        children.iter().all(|&pid| reaped(pid)),
        "every unanswering child is reaped"
    );
}

/// Configured `ChildLimits` (`max_processes`, `call_deadline`, `call_grace`) govern observable
/// supervision behavior: with `max_processes == 1`, a second concurrent call waits for the first
/// child's custom deadline + grace to expire and release its slot, and both failed children are
/// killed and reaped cleanly.
#[test]
fn custom_limits_bound_concurrency_and_timeout_and_release_slots_on_failure() {
    let directory = tempfile::tempdir().unwrap();
    let deadline = Duration::from_millis(150);
    let grace = Duration::from_millis(100);
    let per_call = deadline + grace;
    let client = Arc::new(
        SupervisedClient::with_executable(hung_child(directory.path())).with_limits(ChildLimits {
            max_processes: NonZeroUsize::MIN,
            call_deadline: deadline,
            call_grace: grace,
            ..ChildLimits::for_host()
        }),
    );

    let started = Instant::now();
    let call_a = {
        let client = Arc::clone(&client);
        std::thread::spawn(move || client.ping())
    };
    while spawned(directory.path()).is_empty() {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "no child started"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let call_b = {
        let client = Arc::clone(&client);
        std::thread::spawn(move || client.ping())
    };

    // Both calls fail at the configured short deadline rather than waiting for the 60s default,
    // and serialize across the single pool slot so total wall time is at least two call budgets.
    assert!(call_a.join().unwrap().is_err());
    assert!(call_b.join().unwrap().is_err());
    let total = started.elapsed();
    assert!(
        total >= per_call * 2 - Duration::from_millis(30),
        "calls must serialize under max_processes=1: total={total:?}"
    );
    assert!(
        total < Duration::from_secs(5),
        "custom deadline+grace must apply instead of 60s default: total={total:?}"
    );

    let children = spawned(directory.path());
    assert_eq!(children.len(), 2);
    assert!(
        children.iter().all(|&pid| reaped(pid)),
        "every timed-out child is killed and reaped"
    );
}
