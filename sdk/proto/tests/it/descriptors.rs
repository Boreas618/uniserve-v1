//! A frame carries a descriptor to the other end of a Unix connection, which
//! maps the bytes it names.

use std::os::fd::{AsFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use proto::request::{ArtifactMedia as _, wire};
use proto::{MappedMedia, MediaReceiver};
use service::{Connection, Listener};

/// A descriptor of a sealed medium holding `bytes`, as a process that produced it passes it.
fn storage(bytes: &[u8]) -> OwnedFd {
    let medium = MappedMedia::copy(bytes).unwrap();
    medium.descriptor().unwrap().try_clone_to_owned().unwrap()
}

#[test]
fn a_frame_carries_its_descriptor_and_the_receiver_maps_the_bytes() {
    let (left, right) = UnixStream::pair().unwrap();
    let mut sender = Connection::new(left).unwrap();
    let mut receiver = Connection::new(right).unwrap();

    // Two frames, the first with a descriptor and the second without: each
    // descriptor comes with its own frame, in order.
    let bytes = b"generated video bytes";
    let shared = storage(bytes);
    let announce = |content_type: &str| wire::Artifact {
        media_kind: wire::MediaKind::Video as i32,
        content_type: content_type.to_owned(),
        bytes: bytes.len() as u64,
    };
    sender
        .send_with(&announce("video/mp4"), &[shared.as_fd()])
        .unwrap();
    drop(shared);
    sender.send(&announce("none")).unwrap();

    let (first, mut descriptors): (wire::Artifact, _) =
        receiver.recv_with(Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(first.content_type, "video/mp4");
    let descriptor = descriptors.pop().expect("the frame's descriptor");
    let mapped = MappedMedia::map(descriptor, first.bytes).unwrap();
    assert_eq!(mapped.bytes(), bytes);

    let (second, descriptors): (wire::Artifact, _) =
        receiver.recv_with(Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(second.content_type, "none");
    assert!(descriptors.is_empty());

    // A mapping is never longer than the object it maps.
    assert!(MappedMedia::map(storage(b"short"), 64).is_err());
}

#[test]
fn host_control_spawn_epoch_carries_sealed_launch_memfd_and_acks() {
    use std::io::Read as _;

    use proto::process::{self, from_host, to_host};

    let (daemon_end, host_end) = UnixStream::pair().unwrap();
    let mut daemon = Connection::new(daemon_end).unwrap();
    let mut host = Connection::new(host_end).unwrap();

    // Host announces itself with `HostHello`.
    host.deliver(&process::FromHost {
        kind: Some(from_host::Kind::Hello(process::HostHello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::ENGINE_BUILD.to_owned(),
            initial_engine: 1,
        })),
    })
    .unwrap();
    let hello: process::FromHost = daemon.recv(Duration::from_secs(5)).unwrap().unwrap();
    match hello.kind {
        Some(from_host::Kind::Hello(hello)) => {
            assert_eq!(hello.newest, proto::EPOCH_SLOTS);
            assert_eq!(hello.initial_engine, 1);
            assert_eq!(hello.build, proto::ENGINE_BUILD);
        }
        other => panic!("expected HostHello, got {other:?}"),
    }

    // Daemon sends `SpawnEpoch` with a sealed launch memfd over SCM_RIGHTS.
    let payload = br#"{"engine":2,"epoch":2}"#;
    let memfd = service::sealed_memfd(c"hlse-launch-test", payload).unwrap();
    daemon
        .send_with(
            &process::ToHost {
                kind: Some(to_host::Kind::SpawnEpoch(process::SpawnEpoch {
                    request_id: 7,
                    engine: 2,
                    inherited_count: 0,
                    has_req_fd: false,
                    has_proc_fd: false,
                    launch: Vec::new(),
                })),
            },
            &[memfd.as_fd()],
        )
        .unwrap();
    drop(memfd);

    let (cmd, mut fds): (process::ToHost, _) =
        host.recv_with(Duration::from_secs(5)).unwrap().unwrap();
    match cmd.kind {
        Some(to_host::Kind::SpawnEpoch(spawn)) => {
            assert_eq!(spawn.request_id, 7);
            assert_eq!(spawn.engine, 2);
            assert_eq!(spawn.inherited_count, 0);
            assert!(!spawn.has_req_fd);
            assert!(!spawn.has_proc_fd);
            assert!(spawn.launch.is_empty());
        }
        other => panic!("expected SpawnEpoch, got {other:?}"),
    }
    assert_eq!(fds.len(), 1);
    let mut read = Vec::new();
    std::fs::File::from(fds.remove(0))
        .read_to_end(&mut read)
        .unwrap();
    assert_eq!(read, payload);

    // Host replies with `EpochSpawned`, then daemon sends `StopEpoch` and host replies `EpochExited`.
    host.deliver(&process::FromHost {
        kind: Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
            request_id: 7,
            engine: 2,
            error: String::new(),
        })),
    })
    .unwrap();
    let ack: process::FromHost = daemon.recv(Duration::from_secs(5)).unwrap().unwrap();
    assert!(matches!(
        ack.kind,
        Some(from_host::Kind::EpochSpawned(process::EpochSpawned {
            request_id: 7,
            engine: 2,
            ref error,
        })) if error.is_empty()
    ));

    daemon
        .deliver(&process::ToHost {
            kind: Some(to_host::Kind::StopEpoch(process::StopEpoch {
                engine: 2,
                reason: String::new(),
            })),
        })
        .unwrap();
    let stop: process::ToHost = host.recv(Duration::from_secs(5)).unwrap().unwrap();
    assert!(matches!(
        stop.kind,
        Some(to_host::Kind::StopEpoch(process::StopEpoch {
            engine: 2,
            ..
        }))
    ));

    host.deliver(&process::FromHost {
        kind: Some(from_host::Kind::EpochExited(process::EpochExited {
            engine: 2,
            code: 0,
            reason: String::new(),
            sticky_fault: false,
        })),
    })
    .unwrap();
    let exited: process::FromHost = daemon.recv(Duration::from_secs(5)).unwrap().unwrap();
    assert!(matches!(
        exited.kind,
        Some(from_host::Kind::EpochExited(process::EpochExited {
            engine: 2,
            code: 0,
            sticky_fault: false,
            ..
        }))
    ));
}

#[test]
fn a_network_artifact_preserves_its_bytes_across_parts() {
    let listener = Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mut sender = Connection::connect(listener.endpoint()).unwrap();
    let mut receiver = listener.try_accept().unwrap().unwrap();
    let mut responses = receiver.writer().unwrap();
    let bytes: Vec<_> = (0..4096).map(|index| (index % 251) as u8).collect();
    for data in bytes.chunks(137) {
        sender
            .send(&wire::MediaPart {
                size: bytes.len() as u64,
                data: data.to_vec(),
            })
            .unwrap();
    }
    let mut transfer = MediaReceiver::new(bytes.len() as u64).unwrap();
    let mut received = 0;
    while received < bytes.len() {
        let part: wire::MediaPart = receiver.recv(Duration::from_secs(5)).unwrap().unwrap();
        transfer.append(part.size, &part.data).unwrap();
        received += part.data.len();
    }
    let mapped = transfer.finish(bytes.len() as u64).unwrap();
    assert_eq!(mapped.bytes(), bytes);
    responses
        .send(&wire::Artifact {
            content_type: "video/mp4".into(),
            bytes: received as u64,
            ..Default::default()
        })
        .unwrap();
    let response: wire::Artifact = sender.recv(Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(response.bytes, bytes.len() as u64);

    let mut truncated = MediaReceiver::new(bytes.len() as u64).unwrap();
    truncated.append(bytes.len() as u64, &bytes[..137]).unwrap();
    assert!(truncated.finish(bytes.len() as u64).is_err());
}
