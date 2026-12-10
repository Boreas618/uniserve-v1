//! The supervised `hlse-media` client's bounds on a child that does not answer, in the build
//! every serving binary links (no `ffmpeg` feature): `/bin/sh` stand-ins play the child.

#![cfg(test)]

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use media::limits::{CALL_GRACE, ChildLimits};
use media::subprocess::SupervisedClient;

/// Writes an executable stand-in for `hlse-media` that takes its channel and never answers (a
/// decode that does not end), recording its pid, command-line args, and resource limits at each
/// spawn.
fn hung_child(directory: &Path) -> PathBuf {
    let script = directory.join("hlse-media");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho $$ >> '{pids}'\nprintf '%s\\n' \"$@\" > '{args}'\ncat /proc/$$/limits > '{limits}'\nexec sleep 60\n",
            pids = directory.join("pids").display(),
            args = directory.join("args").display(),
            limits = directory.join("limits").display(),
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
    let client = Arc::new(SupervisedClient::with_executable(hung_child(
        directory.path(),
    )));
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

/// The child runs within its address-space limit and starts within its per-call CPU limit.
#[test]
fn the_child_runs_within_its_resource_limits() {
    let directory = tempfile::tempdir().unwrap();
    let client = SupervisedClient::with_executable(hung_child(directory.path()));
    assert!(
        client
            .probe_container(b"", &["mov"], Duration::from_millis(10))
            .is_err()
    );
    let limits = std::fs::read_to_string(directory.path().join("limits")).unwrap();
    // `/proc/<pid>/limits`: name, soft limit, hard limit, units.
    let limit = |name: &str| -> Vec<String> {
        let line = limits
            .lines()
            .find(|line| line.starts_with(name))
            .unwrap_or_else(|| panic!("{name} in {limits}"));
        line[name.len()..]
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    };
    let hard_limit = |resource: libc::__rlimit_resource_t| -> u64 {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `rlim` is a live, writable `rlimit` for the call.
        assert_eq!(unsafe { libc::getrlimit(resource, &mut rlim) }, 0);
        rlim.rlim_max
    };
    let defaults = ChildLimits::for_host();
    let expected_space = defaults.address_space.min(hard_limit(libc::RLIMIT_AS));
    let expected_cpu = defaults
        .cpu_limit()
        .as_secs()
        .min(hard_limit(libc::RLIMIT_CPU));

    let space = limit("Max address space");
    assert_eq!(space[0], expected_space.to_string());
    assert_eq!(space[1], expected_space.to_string());
    let cpu = limit("Max cpu time");
    assert_eq!(cpu[0], expected_cpu.to_string());

    // Custom `ChildLimits` configured via `SupervisedClient::with_limits` propagate end-to-end to
    // both `setrlimit` and every `hlse-media` child CLI option.
    let custom_dir = tempfile::tempdir().unwrap();
    let custom = ChildLimits {
        output_bytes: 512 << 20,
        address_space: 4 << 30,
        call_deadline: Duration::from_secs(12),
        decoder_threads: 2,
        ..ChildLimits::for_host()
    };
    let custom_client =
        SupervisedClient::with_executable(hung_child(custom_dir.path())).with_limits(custom);
    assert!(
        custom_client
            .probe_container(b"", &["mov"], Duration::from_millis(10))
            .is_err()
    );
    let custom_limits = std::fs::read_to_string(custom_dir.path().join("limits")).unwrap();
    let custom_limit = |name: &str| -> Vec<String> {
        let line = custom_limits
            .lines()
            .find(|line| line.starts_with(name))
            .unwrap_or_else(|| panic!("{name} in {custom_limits}"));
        line[name.len()..]
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    };
    let expected_custom_space = custom.address_space.min(hard_limit(libc::RLIMIT_AS));
    let expected_custom_cpu = custom
        .cpu_limit()
        .as_secs()
        .min(hard_limit(libc::RLIMIT_CPU));
    assert_eq!(
        custom_limit("Max address space")[0],
        expected_custom_space.to_string()
    );
    assert_eq!(
        custom_limit("Max cpu time")[0],
        expected_custom_cpu.to_string()
    );

    let child_args: Vec<String> = std::fs::read_to_string(custom_dir.path().join("args"))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let arg_value = |flag: &str| -> Option<String> {
        child_args
            .windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].clone())
    };
    assert_eq!(
        arg_value("--cpu-limit-secs").as_deref(),
        Some("24"),
        "args={child_args:?}"
    );
    assert_eq!(
        arg_value("--call-deadline-ms").as_deref(),
        Some("12000"),
        "args={child_args:?}"
    );
    assert_eq!(
        arg_value("--output-bytes").as_deref(),
        Some((512usize << 20).to_string().as_str()),
        "args={child_args:?}"
    );
    assert_eq!(
        arg_value("--decoder-threads").as_deref(),
        Some("2"),
        "args={child_args:?}"
    );
}
