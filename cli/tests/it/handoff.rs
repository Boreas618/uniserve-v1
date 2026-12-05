//! A daemon's succession (`hlse serve --succeed FD`): a successor process started under the
//! supervisor shell refuses a proposal it cannot read, reports its refusal over the channel, and
//! exits without taking anything over.

use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};

/// Raw MessagePack frame passed over the succession channel in tests without coupling to private
/// enum types inside `daemon`.
struct RawFrame(Vec<u8>);

impl service::Message for RawFrame {
    fn encode(&self) -> std::io::Result<Vec<u8>> {
        Ok(self.0.clone())
    }

    fn decode(payload: &[u8]) -> std::io::Result<Self> {
        Ok(Self(payload.to_vec()))
    }
}

/// A successor that receives a proposal it cannot decode answers with a refusal frame over its
/// succession channel and exits with a failure status.
#[test]
fn a_successor_refuses_an_unreadable_proposal_over_its_channel() {
    crate::shell();
    let shell = service::shell::get().unwrap();
    let runtime = tempfile::tempdir().unwrap();
    let image = OwnedFd::from(std::fs::File::open(env!("CARGO_BIN_EXE_hlse")).unwrap());
    let (ours, theirs) = UnixStream::pair().unwrap();

    let mut command = service::shell::Command::new(env!("CARGO_BIN_EXE_hlse"));
    command
        .args(["serve", "--succeed", &theirs.as_raw_fd().to_string()])
        .env("XDG_RUNTIME_DIR", runtime.path())
        .env("XDG_STATE_HOME", runtime.path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .session()
        .inherit_owned(OwnedFd::from(theirs));
    let (pid, pidfd) = shell.spawn_successor(image.as_fd(), command).unwrap();

    let mut channel = service::Connection::new(ours).unwrap();
    let invalid = serde_json::json!({
        "Propose": {
            "format": 0,
            "replicas": "not a valid proposal",
        }
    });
    channel
        .deliver(&RawFrame(service::msgpack::encode(&invalid).unwrap()))
        .unwrap();

    // The successor replies with a refusal naming why the proposal was not read, then exits.
    let reply = channel.recv_next::<RawFrame>().unwrap();
    let decoded: serde_json::Value = service::msgpack::decode(&reply.0).unwrap();
    let refused = decoded.get("Refused").and_then(|v| v.get("reason"));
    assert!(
        refused
            .and_then(|v| v.as_str())
            .is_some_and(|reason| reason.contains("reading the proposal")),
        "expected refusal for unreadable proposal, got: {decoded}"
    );

    let mut ready = [rustix::event::PollFd::new(
        &pidfd,
        rustix::event::PollFlags::IN,
    )];
    while let Err(rustix::io::Errno::INTR) = rustix::event::poll(&mut ready, None) {}
    let status = shell.reap(pid).unwrap().expect("successor exited");
    assert!(!status.success(), "expected non-zero exit, got {status}");
}

/// A successor started with `hlse serve --succeed FD` without a supervisor shell fails at once
/// rather than taking over anything.
#[test]
fn a_successor_without_a_supervisor_shell_is_refused() {
    let runtime = tempfile::tempdir().unwrap();
    let (_ours, theirs) = UnixStream::pair().unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_hlse"));
    command
        .args(["serve", "--succeed", &theirs.as_raw_fd().to_string()])
        .env_remove(service::shell::ENVIRONMENT)
        .env("XDG_RUNTIME_DIR", runtime.path())
        .env("XDG_STATE_HOME", runtime.path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    service::inherit(&mut command, [theirs.as_fd()]);
    let ended = command.output().unwrap();

    let stderr = String::from_utf8_lossy(&ended.stderr);
    assert!(!ended.status.success(), "{stderr}");
    assert!(
        stderr.contains("supervisor shell"),
        "expected missing supervisor shell error, got: {stderr}"
    );
}
