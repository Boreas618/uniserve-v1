//! End-to-end subprocess integration tests for `evoserve-download` over `service::Connection`
//! (`socketpair` + MessagePack + lifeline + `service::exit_reason`).

#![cfg(test)]

use std::os::fd::AsRawFd as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use download::{Client, HubSettings, Request, Response};

fn download_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_evoserve-download"))
}

#[test]
fn subprocess_reuses_single_child_across_local_and_cached_hub_requests() {
    let mut client = Client::spawn(download_bin()).expect("spawn evoserve-download");
    let pid = client.pid();
    client.ping().expect("ping");

    let local = tempfile::tempdir().unwrap();
    let resolved_local = client
        .resolve_checkpoint(&local.path().display().to_string(), None, None, false)
        .expect("resolve local")
        .expect("local directory found");
    assert_eq!(resolved_local.directory, local.path());

    // Pre-populate a Hugging Face Hub cache directory and verify cache-only + offline resolution
    // roundtrips over the same long-lived socketpair child.
    let cache = tempfile::tempdir().unwrap();
    let sha = "abcdef0123456789abcdef0123456789abcdef01";
    let repo_dir = cache.path().join("models--Org--Model");
    let snapshot_dir = repo_dir.join("snapshots").join(sha).join("weights");
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::create_dir_all(&snapshot_dir).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), format!("{sha}\n")).unwrap();

    let settings = HubSettings {
        cache: cache.path().to_path_buf(),
        fallback_caches: Vec::new(),
        endpoint: None,
        token: None,
        offline: true,
        timeout: Duration::from_secs(10),
        listing_timeout: Duration::from_secs(10),
    };
    let cached = client
        .resolve_checkpoint("Org/Model/weights", None, Some(settings.clone()), true)
        .expect("cache-only hub resolve")
        .expect("cached snapshot exists");
    assert_eq!(cached.directory, snapshot_dir);

    let missing = client
        .resolve_checkpoint("Org/Missing", None, Some(settings), true)
        .expect("cache-only miss");
    assert!(missing.is_none());

    // Same child PID served every call, and closes cleanly with status 0.
    assert_eq!(client.pid(), pid);
    let resp = client.call(&Request::Ping).expect("second ping");
    assert_eq!(resp, Response::Pong);
    let status = client.close().expect("graceful close");
    assert!(status.success(), "expected exit 0, got {status}");
}

#[test]
fn subprocess_accepts_daemon_minimal_msgpack_request_shape() {
    // Mirrors `daemon::leader::prepare::DownloadRequest`, which omits `files` and `settings`.
    #[derive(serde::Serialize)]
    enum DaemonDownloadRequest {
        ResolveCheckpoint { locator: String, cache_only: bool },
    }

    impl service::Message for DaemonDownloadRequest {
        fn encode(&self) -> std::io::Result<Vec<u8>> {
            service::msgpack::encode(self)
        }

        fn decode(_payload: &[u8]) -> std::io::Result<Self> {
            unreachable!("send-only wire test")
        }
    }

    let (ours, theirs) = std::os::unix::net::UnixStream::pair().unwrap();
    let channel_fd = theirs.as_raw_fd();
    let mut command = Command::new(download_bin());
    command
        .arg("--channel")
        .arg(channel_fd.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: only async-signal-safe `fcntl` runs between fork and exec.
    unsafe {
        use std::os::unix::process::CommandExt as _;
        command.pre_exec(move || {
            if libc::fcntl(channel_fd, libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn evoserve-download");
    drop(theirs);

    let mut conn = service::Connection::new(ours).unwrap();
    let local = tempfile::tempdir().unwrap();
    conn.deliver(&DaemonDownloadRequest::ResolveCheckpoint {
        locator: local.path().display().to_string(),
        cache_only: true,
    })
    .unwrap();
    assert_eq!(
        conn.recv_next::<Response>().unwrap(),
        Response::Checkpoint {
            directory: local.path().to_path_buf(),
            files: Vec::new(),
            locked: None,
        }
    );
    conn.shutdown();
    let status = child.wait().expect("wait");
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
    use std::os::fd::{FromRawFd as _, OwnedFd};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt as _;

    let (_ours, theirs) = UnixStream::pair().unwrap();
    let mut ends = [0; 2];
    // SAFETY: `pipe2` initializes both pipe descriptors.
    let rc = unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) };
    assert_eq!(rc, 0);
    // SAFETY: `pipe2` returned two newly owned descriptors.
    let (read_end, write_end) =
        unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };

    let channel_fd = theirs.as_raw_fd();
    let lifeline_fd = read_end.as_raw_fd();
    let mut command = Command::new(download_bin());
    command
        .arg("--channel")
        .arg(channel_fd.to_string())
        .arg(download::protocol::LIFELINE_OPTION)
        .arg(lifeline_fd.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: only async-signal-safe `fcntl` runs in `pre_exec`.
    unsafe {
        command.pre_exec(move || {
            for fd in [channel_fd, lifeline_fd] {
                if libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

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
