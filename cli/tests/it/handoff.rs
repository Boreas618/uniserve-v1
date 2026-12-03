//! A daemon's hot restart (`evoserve serve --exec FD`): the next image that cannot go on with the
//! handoff its previous image wrote hands it back to that image, refused, and the previous image
//! goes on with it.

use std::io::{Seek as _, Write as _};
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::process::{Command, Stdio};

/// A handoff the next image cannot read whole (its replicas are no list of replicas, and the
/// fields of the daemon's state are missing) is refused like one it reads and does not accept:
/// the next image executes the previous image again, named by its descriptor, with the handoff
/// that states the refusal, and that image reads the refusal and goes on as it was.
///
/// The previous image here is this executable, which cannot read the handoff either: it reads
/// that it was refused and ends there, where an image that wrote the handoff goes on serving.
#[test]
fn a_handoff_the_next_image_cannot_read_is_handed_back_to_the_previous_image() {
    let runtime = tempfile::tempdir().unwrap();
    let previous = OwnedFd::from(std::fs::File::open(env!("CARGO_BIN_EXE_evoserve")).unwrap());
    let written = serde_json::json!({
        "format": 1,
        "replicas": "no list of replicas",
        "previous": 0,
        "descriptors": [previous.as_raw_fd()],
    });
    let mut handoff = std::fs::File::from(service::memfd(c"handoff").unwrap());
    handoff
        .write_all(&service::msgpack::encode(&written).unwrap())
        .unwrap();
    handoff.rewind().unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_evoserve"));
    command
        .args(["serve", "--exec", &handoff.as_raw_fd().to_string()])
        .env("XDG_RUNTIME_DIR", runtime.path())
        .env("XDG_STATE_HOME", runtime.path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    service::inherit(&mut command, [previous.as_fd(), handoff.as_fd()]);
    let ended = command.output().unwrap();
    // The daemon logs to its standard output and states the error it ends with on its standard
    // error.
    let log = String::from_utf8_lossy(&ended.stdout);

    let refused = log
        .find("this image refuses the handoff: decoding the handoff")
        .unwrap_or_else(|| panic!("the next image refuses the handoff:\n{log}"));
    let handed_back = log
        .find("the next image refused the handoff; this image goes on as it was")
        .unwrap_or_else(|| panic!("the previous image reads the refusal:\n{log}"));
    assert!(refused < handed_back, "{log}");
    assert!(!ended.status.success());
}

/// An image asked to read a handoff (`serve --read-handoff`, which an image asks an image it
/// replaced before executing it again on a rollback) reads it from its standard input and states
/// whether it goes on with it by its exit status: a handoff it cannot read whole it refuses, saying
/// why, and it takes nothing over.
#[test]
fn an_image_asked_to_read_a_handoff_it_cannot_read_states_that_it_refuses_it() {
    let runtime = tempfile::tempdir().unwrap();
    let written = serde_json::json!({
        "format": 2,
        "replicas": "no list of replicas",
        "descriptors": [],
    });

    let mut child = Command::new(env!("CARGO_BIN_EXE_evoserve"))
        .args(["serve", "--read-handoff"])
        .env("XDG_RUNTIME_DIR", runtime.path())
        .env("XDG_STATE_HOME", runtime.path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&service::msgpack::encode(&written).unwrap())
        .unwrap();
    let ended = child.wait_with_output().unwrap();

    let said = String::from_utf8_lossy(&ended.stderr);
    assert!(!ended.status.success(), "{said}");
    assert!(said.contains("decoding the handoff"), "{said}");
}
