//! The `evoserve-download` helper spoken to through [`service::download::Client`], the client its
//! supervisor (the daemon) uses: one helper serves every call of a client over its socketpair,
//! states why it ended in its exit reason, and ends when its lifeline closes.

#![cfg(test)]

use std::os::fd::{AsFd as _, AsRawFd as _, FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use service::download::{Client, LIFELINE_OPTION, Lookup, Request, Response};

fn download_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_evoserve-download"))
}

/// One helper resolves a local directory, a cached Hub snapshot, and a cache miss, refuses an
/// unpinned locator as a pinned release, and closes with status 0. Its Hub settings are its
/// environment, as the daemon's helper inherits the daemon's.
#[test]
fn one_helper_serves_every_lookup_of_its_client_and_closes_cleanly() {
    // A Hub cache holding one snapshot of `Org/Model`, with a `weights` folder.
    let cache = tempfile::tempdir().unwrap();
    let sha = "abcdef0123456789abcdef0123456789abcdef01";
    let repo_dir = cache.path().join("models--Org--Model");
    let snapshot_dir = repo_dir.join("snapshots").join(sha).join("weights");
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::create_dir_all(&snapshot_dir).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), format!("{sha}\n")).unwrap();

    let mut command = Command::new(download_bin());
    command
        .env("HF_HUB_CACHE", cache.path())
        .env("HF_HUB_OFFLINE", "1");
    let mut client = Client::spawn(command).expect("spawn evoserve-download");
    let pid = client.pid();
    client.ping().expect("ping");

    let local = tempfile::tempdir().unwrap();
    let resolved_local = client
        .resolve(
            &local.path().display().to_string(),
            None,
            Lookup::Fetched,
            None,
        )
        .expect("resolve local")
        .expect("local directory found");
    assert_eq!(resolved_local.directory, local.path());

    let cached = client
        .resolve("Org/Model/weights", None, Lookup::Cached, None)
        .expect("cache-only hub resolve")
        .expect("cached snapshot exists");
    assert_eq!(cached.directory, snapshot_dir);

    let missing = client
        .resolve("Org/Missing", None, Lookup::Cached, None)
        .expect("cache-only miss");
    assert!(missing.is_none());

    let unpinned = client.resolve("Org/Model", None, Lookup::Pinned, None);
    assert!(unpinned.is_err(), "{unpinned:?}");

    // The same helper served every call, and closes cleanly.
    assert_eq!(client.pid(), pid);
    assert_eq!(client.call(&Request::Ping, None).unwrap(), Response::Pong);
    let status = client.close().expect("graceful close");
    assert!(status.success(), "expected exit 0, got {status}");
}

#[test]
fn subprocess_records_exit_reason_on_bad_startup_arguments() {
    let reason = service::exit_reason::create().expect("exit reason memfd");
    let mut command = Command::new(download_bin());
    command
        .arg("--channel")
        .arg("999999")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    service::exit_reason::inherit(&mut command, &reason);

    let status = command.status().expect("run evoserve-download");
    assert!(!status.success());
    let recorded = service::exit_reason::read(&reason);
    assert!(
        recorded.contains("channel descriptor 999999"),
        "expected exit_reason to mention bad channel fd, got {recorded:?}"
    );
}

#[test]
fn subprocess_exits_when_lifeline_write_end_closes() {
    let (_ours, theirs) = UnixStream::pair().unwrap();
    let mut ends = [0; 2];
    // SAFETY: `pipe2` initializes both pipe descriptors.
    let rc = unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) };
    assert_eq!(rc, 0);
    // SAFETY: `pipe2` returned two newly owned descriptors.
    let (read_end, write_end) =
        unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };

    let mut command = Command::new(download_bin());
    command
        .arg(service::download::CHANNEL_OPTION)
        .arg(theirs.as_raw_fd().to_string())
        .arg(LIFELINE_OPTION)
        .arg(read_end.as_raw_fd().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    service::inherit(&mut command, [theirs.as_fd(), read_end.as_fd()]);

    let mut child = command.spawn().expect("spawn child");
    drop(theirs);
    drop(read_end);

    // Keep `_ours` open so only the lifeline pipe close triggers termination.
    drop(write_end);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            assert!(!status.success(), "lifeline exit should return non-zero");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "evoserve-download did not exit after lifeline closed"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
