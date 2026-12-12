//! A claim moving to a connection of a newer protocol keeps every event the server sent: the
//! server here is a scripted peer of the client, over Unix sockets, playing the server's side of
//! `Request::TakeClaim`.

use std::os::fd::OwnedFd;
use std::os::unix::net::{UnixListener, UnixStream};

use service::{Checkpointable, Connection, FdTable};
use storage::protocol::{
    ClientMessage, Event, Request, Response, ServerMessage, VERSIONS, Welcome,
};
use storage::{Claim, ClaimClient, ClaimSnapshot};

fn pace(n: u64) -> Event {
    Event::Pace {
        chunk_us: n,
        progress_ms: 0,
    }
}

fn send(connection: &mut Connection, message: &ServerMessage) -> std::io::Result<()> {
    connection.send(message)?;
    connection.flush()
}

/// The events the server sent the connection that held the claim, before and after the
/// takeover, come first and in order; then those it sent the new connection; each once.
#[test]
fn a_moved_claim_keeps_the_events_of_both_connections_in_order() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("storage.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let (held, server_end) = UnixStream::pair().unwrap();
    let token = Claim([7; 16]);

    // The claim's connection, as an image of the previous version left it.
    let mut fds = FdTable::new();
    let snap = ClaimSnapshot {
        deployment: "model".to_owned(),
        claim: Some(token),
        claimed: Vec::new(),
        next: 1,
        version: VERSIONS.newest() - 1,
        fd: fds.push(OwnedFd::from(held)),
    };
    let mut claim = <ClaimClient as Checkpointable>::restore(snap, &mut fds, &()).unwrap();

    let server = std::thread::spawn(move || {
        let mut old = Connection::new(server_end).unwrap();
        send(&mut old, &ServerMessage::Event(pace(1))).unwrap();
        send(&mut old, &ServerMessage::Event(pace(2))).unwrap();

        let (stream, _) = listener.accept().unwrap();
        let mut new = Connection::new(stream).unwrap();
        let Some(ClientMessage::Hello(_)) = new.recv(std::time::Duration::MAX).unwrap() else {
            panic!("no hello");
        };
        send(
            &mut new,
            &ServerMessage::Welcome(Welcome::Agreed {
                version: VERSIONS.newest(),
            }),
        )
        .unwrap();
        let Some(ClientMessage::Request {
            id,
            request: Request::TakeClaim { claim },
        }) = new.recv(std::time::Duration::MAX).unwrap()
        else {
            panic!("no takeover");
        };
        assert_eq!(claim, token);

        // The old connection is owed one more event, which the server writes before its end;
        // the new connection receives one before the response.
        send(&mut old, &ServerMessage::Event(pace(3))).unwrap();
        rustix::net::shutdown(&old, rustix::net::Shutdown::Write).unwrap();
        send(&mut new, &ServerMessage::Event(pace(4))).unwrap();
        send(
            &mut new,
            &ServerMessage::Response {
                id,
                response: Response::ClaimTaken,
            },
        )
        .unwrap();
        new
    });

    assert_eq!(claim.upgrade(&socket).unwrap(), Some(VERSIONS.newest()));
    let _new = server.join().unwrap();
    let mut events = Vec::new();
    while let Some((event, _)) = claim.next_event() {
        events.push(event);
    }
    assert_eq!(events, vec![pace(1), pace(2), pace(3), pace(4)]);
}
