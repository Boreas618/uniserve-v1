use std::sync::atomic::AtomicUsize;

use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::*;
use crate::config::AdminConfig;

/// A consumer that answers every complete request (`\r\n\r\n`) with `body` and closes.
fn answering(body: &'static str) -> ByteConsumer {
    Arc::new(move |_id, _generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        ByteDecision::Commit {
            consumed: end + 4,
            response: format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
            .into_bytes(),
            close_after: true,
        }
    })
}

/// Checkpoints `manager`'s connections as an exec does: the intake stopped, the handler calls
/// settled, every reader and writer stopped.
async fn checkpoint_manager(
    manager: &Arc<ConnectionManager>,
) -> (
    ConnectionsSnapshot,
    service::FdTable,
    FrozenConnections,
    AcceptStop,
) {
    let accepting = manager.stop_accepting().await;
    let mut fds = service::FdTable::new();
    let (snap, held) = manager.checkpoint(&accepting, &mut fds).await.unwrap();
    (snap, fds, held, accepting)
}

/// The previous process as succession leaves it: ended without running a destructor, so the
/// held connections are never given back to it.
fn replaced(held: FrozenConnections, accepting: AcceptStop) {
    let _replaced = std::mem::ManuallyDrop::new((held, accepting));
}

/// A socket pair whose kernel buffers hold far less than a large response, so its writer
/// waits for the client part way through.
fn narrow_pair() -> (UnixStream, UnixStream) {
    let (server, client) = UnixStream::pair().unwrap();
    rustix::net::sockopt::set_socket_send_buffer_size(&server, 16 * 1024).unwrap();
    rustix::net::sockopt::set_socket_recv_buffer_size(&client, 16 * 1024).unwrap();
    (server, client)
}

async fn read_all(client: &mut UnixStream) -> Vec<u8> {
    let mut bytes = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), client.read_to_end(&mut bytes))
        .await
        .expect("the response ends")
        .unwrap();
    bytes
}

/// Loopback end-to-end test: raw HTTP/1.1 bytes arrive on a real TCP socket, cross the
/// daemon's `ConnectionManager` and the `hlse_core::Connections` machine, and receive a
/// byte-stream response without Axum or in-daemon HTTP parsing.
#[tokio::test]
async fn tcp_loopback_roundtrips_through_the_connections_machine() {
    let listener = Listener::bind(&AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..AdminConfig::default()
    })
    .await
    .unwrap();
    let addr = listener.endpoint().unwrap().to_string();

    let manager = ConnectionManager::new(64 * 1024);
    manager.set_consumer(Consumer::Sync(answering("ok")));

    let shutdown = CancellationToken::new();
    let server =
        tokio::spawn(Arc::clone(&manager).serve_on(CLIENT_LISTENER, listener, shutdown.clone()));

    let mut client = TcpStream::connect(&addr).await.unwrap();
    // Send fragmented request across two writes to exercise `NeedMore` -> `Commit`.
    client.write_all(b"GET /health HTTP/1.1\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    client.write_all(b"host: localhost\r\n\r\n").await.unwrap();

    let mut resp = Vec::new();
    client.read_to_end(&mut resp).await.unwrap();
    assert_eq!(
        String::from_utf8(resp).unwrap(),
        "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
    );

    shutdown.cancel();
    server.await.unwrap().unwrap();
}

/// Bytes a client sends while an exec's handover holds its connection (the old image's
/// reader stopped, the next image not yet reading) reach the next image's handler exactly
/// once, after the bytes received before the handover, which travel in the handover.
#[tokio::test]
async fn bytes_arriving_during_a_handover_are_delivered_once_after_resume() {
    let (server_sock, mut client) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    // The first image's handler always needs more: the request is not complete before the
    // handover.
    manager.set_consumer(Consumer::Sync(Arc::new(|_id, _generation, _bytes| {
        ByteDecision::NeedMore
    })));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    client
        .write_all(b"POST /v1/chat HTTP/1.1\r\n")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    let (snap, mut fds, held, accepting) = checkpoint_manager(&manager).await;
    // The checkpoint holds the connection: these bytes wait in the socket.
    client.write_all(b"host: x\r\n\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;
    shutdown.cancel();
    replaced(held, accepting);

    let committed = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&committed);
    let next = CancellationToken::new();
    let resumed = ConnectionManager::restore(snap, &mut fds, next.clone()).unwrap();
    resumed.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        service::lock(&seen).push(bytes[..end + 4].to_vec());
        ByteDecision::Commit {
            consumed: end + 4,
            response: b"HTTP/1.1 204 No Content\r\nconnection: close\r\n\r\n".to_vec(),
            close_after: true,
        }
    })));

    let response = read_all(&mut client).await;
    assert!(response.starts_with(b"HTTP/1.1 204"));
    assert_eq!(
        *service::lock(&committed),
        vec![b"POST /v1/chat HTTP/1.1\r\nhost: x\r\n\r\n".to_vec()]
    );
    next.cancel();
}

/// A request a handed-over connection completes in the next image before that image installed
/// its deployment's consumer waits unread under the consumer that holds every request, and the
/// deployment's consumer, once set, answers it: the client receives the deployment's answer, not
/// the node's own refusal.
#[tokio::test]
async fn a_request_before_the_next_images_consumer_waits_for_it() {
    let (server_sock, mut client) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    manager.set_consumer(Consumer::Sync(answering("before")));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    let (snap, mut fds, held, accepting) = checkpoint_manager(&manager).await;
    shutdown.cancel();
    replaced(held, accepting);

    let next = CancellationToken::new();
    let resumed = ConnectionManager::restore(snap, &mut fds, next.clone()).unwrap();
    resumed.set_consumer(Consumer::Sync(Arc::new(|_id, _generation, _bytes| {
        ByteDecision::NeedMore
    })));
    client
        .write_all(b"GET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    resumed.set_consumer(Consumer::Sync(answering("served")));
    let response = tokio::time::timeout(Duration::from_secs(5), read_all(&mut client))
        .await
        .expect("the deployment's consumer answers");
    let response = String::from_utf8_lossy(&response);
    assert!(response.ends_with("served"), "{response}");
    next.cancel();
}

/// A response larger than the socket's buffer, to a client that reads only after the exec,
/// reaches it exactly once: the old image's writer stopped between two writes having
/// reported what it wrote, and the next image writes the rest from there.
#[tokio::test]
async fn a_response_written_across_a_handover_reaches_the_client_once() {
    let body: Vec<u8> = (0..(1 << 20)).map(|i| (i % 251) as u8).collect();
    let (server_sock, mut client) = narrow_pair();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let response = body.clone();
    manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        ByteDecision::Commit {
            consumed: end + 4,
            response: response.clone(),
            close_after: false,
        }
    })));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    client
        .write_all(b"GET /large HTTP/1.1\r\n\r\n")
        .await
        .unwrap();
    // The writer fills the socket's buffer and waits for the client, which does not read.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let (snap, mut fds, held, accepting) = checkpoint_manager(&manager).await;
    let carried = snap.connections[0].tx_write_pos;
    assert!(
        carried > 0 && carried < body.len(),
        "carried {carried} bytes"
    );
    shutdown.cancel();
    replaced(held, accepting);

    let next = CancellationToken::new();
    let resumed = ConnectionManager::restore(snap, &mut fds, next.clone()).unwrap();
    let mut received = vec![0_u8; body.len()];
    tokio::time::timeout(Duration::from_secs(10), client.read_exact(&mut received))
        .await
        .expect("the response ends")
        .unwrap();
    assert!(received == body, "the response arrived altered");
    resumed.close_connection(1);
    let mut rest = Vec::new();
    client.read_to_end(&mut rest).await.unwrap();
    assert!(rest.is_empty(), "{} bytes arrived twice", rest.len());
    next.cancel();
}

/// An exec that fails after the handover gives the connections back to this image: the bytes
/// that waited in the socket meanwhile are read and answered, a response written in part
/// before the handover is finished from where it stopped, and the listeners accept again.
#[tokio::test]
async fn a_failed_handover_resumes_serving() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("client.sock");
    let listener = Listener::bind_over(&sock_path, 0o600).unwrap();
    let manager = ConnectionManager::new(64 * 1024);
    manager.set_consumer(Consumer::Sync(answering("served")));
    let shutdown = CancellationToken::new();
    let server =
        tokio::spawn(Arc::clone(&manager).serve_on(CLIENT_LISTENER, listener, shutdown.clone()));

    let mut client = UnixStream::connect(&sock_path).await.unwrap();
    client.write_all(b"GET / HTTP/1.1\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    let (_snap, _fds, held, accepting) = checkpoint_manager(&manager).await;
    client.write_all(b"\r\n").await.unwrap();
    // The exec did not happen: what it held is given back, in the order it was taken.
    drop(held);
    drop(accepting);

    let response = read_all(&mut client).await;
    assert!(
        String::from_utf8_lossy(&response).ends_with("served"),
        "unexpected response: {}",
        String::from_utf8_lossy(&response)
    );

    let mut later = UnixStream::connect(&sock_path).await.unwrap();
    later.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
    let response = read_all(&mut later).await;
    assert!(String::from_utf8_lossy(&response).ends_with("served"));
    shutdown.cancel();
    server.await.unwrap().unwrap();
}

/// A response the writer had written in part when a failed exec's handover stopped it is
/// finished from where it stopped, once.
#[tokio::test]
async fn a_failed_handover_finishes_a_response_from_where_it_stopped() {
    let body: Vec<u8> = (0..(1 << 20)).map(|i| (i % 241) as u8).collect();
    let (server_sock, mut client) = narrow_pair();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let response = body.clone();
    manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        ByteDecision::Commit {
            consumed: end + 4,
            response: response.clone(),
            close_after: true,
        }
    })));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    client
        .write_all(b"GET /large HTTP/1.1\r\n\r\n")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let (_snap, _fds, held, accepting) = checkpoint_manager(&manager).await;
    drop(held);
    drop(accepting);

    let received = read_all(&mut client).await;
    assert_eq!(received.len(), body.len());
    assert!(received == body, "the response arrived altered");
    shutdown.cancel();
}

/// A client that connects while an exec's handover holds the accept loops waits in the
/// listener's backlog, neither refused nor reset, and is served once the listener accepts
/// again (here this image's, as when an exec does not happen; across an exec the next
/// image's, which inherits the listener).
#[tokio::test]
async fn a_client_connecting_while_accepting_is_stopped_waits_and_is_served() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("client.sock");
    let listener = Listener::bind_over(&sock_path, 0o600).unwrap();

    let manager = ConnectionManager::new(64 * 1024);
    manager.set_consumer(Consumer::Sync(answering("served")));
    let shutdown = CancellationToken::new();
    let server =
        tokio::spawn(Arc::clone(&manager).serve_on(CLIENT_LISTENER, listener, shutdown.clone()));

    let stopped = manager.stop_accepting().await;
    let mut client = UnixStream::connect(&sock_path).await.unwrap();
    client.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
    let mut first = [0_u8; 1];
    let early = tokio::time::timeout(Duration::from_millis(200), client.read(&mut first));
    assert!(
        early.await.is_err(),
        "a client was answered while accepting was stopped"
    );

    drop(stopped);
    let response = read_all(&mut client).await;
    assert!(
        String::from_utf8_lossy(&response).ends_with("served"),
        "unexpected response: {}",
        String::from_utf8_lossy(&response)
    );
    shutdown.cancel();
    server.await.unwrap().unwrap();
}

/// An exec's stop of the intake returns once every granted take settled, however the accept
/// loops' settlements interleave. The stop wakes every loop at once; each settles its take and
/// asks for another on its own worker thread, so the settlements race one another, and the stop
/// must still see the last of them. The rounds give the race many chances to interleave.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn stopping_the_intake_ends_once_concurrently_settled_takes_settle() {
    let loops = 8;
    let rounds = 500;
    let dir = tempfile::tempdir().unwrap();
    let manager = ConnectionManager::new(64 * 1024);
    let shutdown = CancellationToken::new();
    let servers: Vec<_> = (0..loops)
        .map(|index| {
            let listener =
                Listener::bind_over(&dir.path().join(format!("client-{index}.sock")), 0o600)
                    .unwrap();
            tokio::spawn(Arc::clone(&manager).serve_on(CLIENT_LISTENER, listener, shutdown.clone()))
        })
        .collect();

    for round in 0..rounds {
        let stopped = tokio::time::timeout(Duration::from_secs(10), manager.stop_accepting())
            .await
            .unwrap_or_else(|_| panic!("round {round}: the stop waits for takes that settled"));
        // Dropping the stop resumes the intake, and every loop takes again.
        drop(stopped);
    }

    shutdown.cancel();
    for server in servers {
        server.await.unwrap().unwrap();
    }
}

/// A streamed response starts only once the machine committed its request bytes, after its
/// head: its chunks follow the head.
#[tokio::test]
async fn admin_listener_and_streaming_response_deliver_chunks_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("admin.sock");
    let admin_listener = Listener::bind_over(&sock_path, 0o600).unwrap();

    let manager = ConnectionManager::new(64 * 1024);
    let mgr_weak = Arc::downgrade(&manager);
    manager.set_consumer(Consumer::Sync(Arc::new(move |id, generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        let Some(mgr) = mgr_weak.upgrade() else {
            return ByteDecision::NeedMore;
        };
        assert_eq!(mgr.listener_of(id), Some(ADMIN_LISTENER));
        ByteDecision::Stream {
            consumed: end + 4,
            initial: b"HTTP/1.1 200 OK\r\n\r\nhead\n".to_vec(),
            start: Box::new(move |delivered| {
                assert_eq!(delivered.connection(), id);
                tokio::spawn(async move {
                    mgr.respond(id, generation, b"chunk-1\n".to_vec()).unwrap();
                    mgr.respond(id, generation, b"chunk-2\n".to_vec()).unwrap();
                    mgr.close_connection(id);
                });
            }),
        }
    })));

    let shutdown = CancellationToken::new();
    let server = tokio::spawn(Arc::clone(&manager).serve_on(
        ADMIN_LISTENER,
        admin_listener,
        shutdown.clone(),
    ));

    let mut client = UnixStream::connect(&sock_path).await.unwrap();
    client
        .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
        .await
        .unwrap();
    let resp = read_all(&mut client).await;
    assert_eq!(
        String::from_utf8(resp).unwrap(),
        "HTTP/1.1 200 OK\r\n\r\nhead\nchunk-1\nchunk-2\n"
    );

    shutdown.cancel();
    server.await.unwrap().unwrap();
}

/// A commit the machine refuses (the engine generation changed while the handler ran) has no
/// effect: the stream it decided does not start, its head is not written, and the request
/// bytes stay unread for the call under the new generation, which streams the response once.
#[tokio::test]
async fn a_refused_commit_starts_no_stream() {
    let (server_sock, mut client) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(AtomicUsize::new(0));
    let generations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mgr_weak = Arc::downgrade(&manager);
    let (counted, starts, seen) = (
        Arc::clone(&calls),
        Arc::clone(&started),
        Arc::clone(&generations),
    );
    manager.set_consumer(Consumer::Sync(Arc::new(move |id, generation, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        let Some(mgr) = mgr_weak.upgrade() else {
            return ByteDecision::NeedMore;
        };
        seen.lock().unwrap().push(generation);
        if counted.fetch_add(1, Ordering::SeqCst) == 0 {
            // The engine that ran this call is replaced before it answers.
            mgr.restart_engine();
        }
        let starts = Arc::clone(&starts);
        ByteDecision::Stream {
            consumed: end + 4,
            initial: format!("HTTP/1.1 200 OK\r\n\r\ngeneration {generation}\n").into_bytes(),
            start: Box::new(move |_delivered| {
                starts.fetch_add(1, Ordering::SeqCst);
                mgr.close_connection(id);
            }),
        }
    })));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    client
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n")
        .await
        .unwrap();

    // The response is the call's under the generation that replaced the first call's.
    let resp = read_all(&mut client).await;
    let generations = generations.lock().unwrap().clone();
    assert_eq!(generations.len(), 2);
    assert_ne!(generations[0], generations[1]);
    assert_eq!(
        String::from_utf8(resp).unwrap(),
        format!("HTTP/1.1 200 OK\r\n\r\ngeneration {}\n", generations[1])
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(started.load(Ordering::SeqCst), 1);
    shutdown.cancel();
}

#[tokio::test]
async fn oversized_inbound_payload_receives_413_and_closes_connection() {
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(128);
    manager.set_consumer(Consumer::Sync(Arc::new(|_id, _gen, _bytes| {
        ByteDecision::NeedMore
    })));
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();

    let body = "x".repeat(256);
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client_sock.write_all(req.as_bytes()).await.unwrap();

    let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
    assert!(
        text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
        "expected 413 response, got:\n{text}"
    );
    assert!(text.contains("connection: close"), "{text}");
    assert!(text.contains("payload_too_large"), "{text}");
    assert_eq!(manager.open_count(), 0);
    shutdown.cancel();
}

/// A body that arrives in many reads is handed to the consumer once it is whole: a call that
/// states the bytes its frame awaits (`NeedBytes`, as the engine's HTTP framing states a
/// declared body's end) is not followed by another until they are buffered, so the bytes
/// the consumer is handed stay linear in the request's size, not quadratic.
#[tokio::test]
async fn a_fragmented_body_is_handed_over_once_it_is_whole() {
    let body = "x".repeat(64 * 1024);
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let whole = request.len();
    let handed = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let (counted, called) = (Arc::clone(&handed), Arc::clone(&calls));
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(1 << 20);
    manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        counted.fetch_add(bytes.len(), Ordering::SeqCst);
        called.fetch_add(1, Ordering::SeqCst);
        let Some(head) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        if bytes.len() < whole {
            return ByteDecision::NeedBytes { total: whole };
        }
        assert!(head < whole);
        ByteDecision::Commit {
            consumed: whole,
            response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                .to_vec(),
            close_after: true,
        }
    })));
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();

    // The head first, then the body a kibibyte at a time, each written before the next.
    let (head, rest) = request.split_at(whole - body.len());
    client_sock.write_all(head.as_bytes()).await.unwrap();
    for piece in rest.as_bytes().chunks(1024) {
        client_sock.write_all(piece).await.unwrap();
        client_sock.flush().await.unwrap();
        tokio::task::yield_now().await;
    }
    let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");

    // The head's call, at most one more for a read that split the head, and the whole
    // request's: never one a read.
    let calls = calls.load(Ordering::SeqCst);
    assert!(calls <= 3, "{calls} calls");
    let handed = handed.load(Ordering::SeqCst);
    assert!(
        handed <= 2 * whole,
        "{handed} bytes handed for a request of {whole}"
    );
    shutdown.cancel();
}

/// A request whose bytes arrive one a read, as a chunked body of tiny chunks does, reaches
/// its consumer as the connection's unread bytes on every call although the machine hands
/// each call only the segment its handler has not peeked, and no call is made without a
/// byte the consumer was not handed before.
#[tokio::test]
async fn a_request_read_a_byte_at_a_time_is_handed_whole_on_every_call() {
    let request =
        b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n\r\n";
    let frames = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
    let seen = Arc::clone(&frames);
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(1 << 20);
    manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        service::lock(&seen).push(bytes.to_vec());
        if !bytes.ends_with(b"0\r\n\r\n") {
            return ByteDecision::NeedMore;
        }
        ByteDecision::Commit {
            consumed: bytes.len(),
            response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                .to_vec(),
            close_after: true,
        }
    })));
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();

    for byte in request {
        client_sock.write_all(&[*byte]).await.unwrap();
        client_sock.flush().await.unwrap();
        tokio::task::yield_now().await;
    }
    let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");

    // Every frame is the request's prefix of its length, each longer than the one before.
    let frames = service::lock(&frames).clone();
    assert_eq!(frames.last().map(Vec::as_slice), Some(&request[..]));
    let mut handed = 0;
    for frame in &frames {
        assert_eq!(frame.as_slice(), &request[..frame.len()]);
        assert!(frame.len() > handed, "a call handed no new byte");
        handed = frame.len();
    }
    shutdown.cancel();
}

/// The unread buffer, sized by the route policy (`proto::config::request_buffer_bytes`),
/// holds a video submission's body past `max_request_body` for its handler, which reads it
/// whole; a request past the largest route's limit is refused with 413 before any handler.
#[tokio::test]
async fn the_buffer_holds_the_video_routes_media_allowance() {
    let server = proto::config::ServerConfig {
        max_request_head: 64,
        max_request_body: 128,
        ..proto::config::ServerConfig::default()
    };
    let media = proto::config::MediaConfig {
        max_request_bytes: Some(300),
        ..proto::config::MediaConfig::default()
    };
    let ceiling = proto::config::request_buffer_bytes(&server, &media);
    let body = "x".repeat(500);
    let request = format!(
        "POST /v1/videos/sync HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    assert!(request.len() > server.max_request_body + server.max_request_head);
    assert!(request.len() < ceiling);

    // The consumer answers once the whole declared body is unread, as the engine's framing
    // does; until then it needs more.
    let whole = request.len();
    let seen = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&seen);
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(ceiling);
    manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
        observed.fetch_max(bytes.len(), Ordering::SeqCst);
        if bytes.len() < whole {
            return ByteDecision::NeedMore;
        }
        ByteDecision::Commit {
            consumed: whole,
            response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                .to_vec(),
            close_after: true,
        }
    })));
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    // The body arrives in fragments, so the buffer grows past the general limit first.
    for piece in request.as_bytes().chunks(100) {
        client_sock.write_all(piece).await.unwrap();
        client_sock.flush().await.unwrap();
    }
    let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
    assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
    assert_eq!(seen.load(Ordering::SeqCst), whole);

    // Past the ceiling, the daemon refuses before a handler decides.
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    let past = "x".repeat(ceiling);
    client_sock
        .write_all(format!("POST /v1/videos/sync HTTP/1.1\r\n\r\n{past}").as_bytes())
        .await
        .unwrap();
    let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
    assert!(
        text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
        "{text}"
    );
    shutdown.cancel();
}

#[tokio::test]
async fn exec_handoff_with_only_closed_connections_does_not_reuse_closed_conn_ids() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    manager.set_consumer(Consumer::Sync(answering("ok")));

    // Open and close a connection before `exec`, leaving zero live connections at handoff.
    {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        manager
            .accept_stream_on(ADMIN_LISTENER, Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client_sock
            .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
            .await
            .unwrap();
        let resp = read_all(&mut client_sock).await;
        assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
    }
    assert_eq!(manager.open_count(), 0);

    let (snap, mut fds, held, accepting) = checkpoint_manager(&manager).await;
    shutdown.cancel();
    replaced(held, accepting);
    assert!(snap.connections.is_empty());
    assert!(snap.next_id > 1);

    let next_shutdown = CancellationToken::new();
    let resumed = ConnectionManager::restore(snap, &mut fds, next_shutdown.clone()).unwrap();
    resumed.set_consumer(Consumer::Sync(answering("ok")));
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    resumed
        .accept_stream_on(
            ADMIN_LISTENER,
            Either::Right(server_sock),
            next_shutdown.clone(),
        )
        .unwrap();
    client_sock
        .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
        .await
        .unwrap();
    let resp = read_all(&mut client_sock).await;
    assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
    next_shutdown.cancel();
}

#[tokio::test]
async fn handoff_omits_duplicate_rx_tx_bytes() {
    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    // No consumer is set, so the request stays unread until the next image's.
    let manager = ConnectionManager::new(64 * 1024);
    let conn_id = manager
        .accept_stream_on(
            CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();
    let payload = b"GET /health HTTP/1.1\r\nhost: local\r\n\r\n";
    client_sock.write_all(payload).await.unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    let (snap, mut fds, held, accepting) = checkpoint_manager(&manager).await;
    shutdown.cancel();
    replaced(held, accepting);
    let rec = snap.machine.connections.get(&conn_id).unwrap();
    assert!(
        rec.rx_buf.is_empty(),
        "checkpoint snapshot must not duplicate rx_memfd bytes"
    );
    assert!(
        rec.tx_buf.is_empty(),
        "checkpoint snapshot must not duplicate tx_memfd bytes"
    );
    assert_eq!(snap.connections[0].rx_write_pos, payload.len());

    // Resume with an async consumer and verify buffered rx bytes are rehydrated from memfd.
    let next_shutdown = CancellationToken::new();
    let resumed = ConnectionManager::restore(snap, &mut fds, next_shutdown.clone()).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen);
    resumed.set_consumer(Consumer::Async(Arc::new(move |_id, _gen, bytes| {
        let seen_clone = Arc::clone(&seen_clone);
        Box::pin(async move {
            *service::lock(&seen_clone) = bytes.clone();
            ByteDecision::Commit {
                consumed: bytes.len(),
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\nconnection: close\r\n\r\nasync"
                    .to_vec(),
                close_after: true,
            }
        })
    })));

    let resp = read_all(&mut client_sock).await;
    assert_eq!(*service::lock(&seen), payload);
    assert!(String::from_utf8_lossy(&resp).ends_with("async"));
    next_shutdown.cancel();
}

/// Verifies oversized-buffer refusals in `ConnectionManager` use the protocol-declared
/// `HostResponses` (including non-HTTP binary framing) with zero hardcoded HTTP/1.1 in daemon.
#[tokio::test]
async fn oversized_connection_refusal_follows_declared_host_responses() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64);
    let mut binary = hlse::handler::HostResponses::http_json_default();
    binary.error_format = hlse::handler::ErrorFormat::BinaryPrefixed {
        prefix: "BIN-ERR: ".to_owned(),
    };
    binary.payload_too_large_template = "limit {max_bytes}".to_owned();
    manager.set_host_responses(Arc::new(binary));
    manager.set_consumer(Consumer::Sync(Arc::new(|_, _, _| ByteDecision::NeedMore)));

    let (srv, mut cli) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();
    cli.write_all(&[0x42u8; 128]).await.unwrap();
    let wire = read_all(&mut cli).await;
    assert!(wire.len() > 4, "expected length-prefixed binary refusal");
    let len = u32::from_be_bytes([wire[0], wire[1], wire[2], wire[3]]) as usize;
    assert_eq!(len, wire.len() - 4);
    assert_eq!(&wire[4..], b"BIN-ERR: limit 64");

    shutdown.cancel();
}

/// Regression for P0 #4 (`req=1053` 600s `ReadTimeout` during S7 epoch switch):
/// when `restart_engine()` -> `drive_pending()` spawns an async `drive_accept` task while a
/// multi-chunk request is mid-read, the socket reader (`on_socket_read`) may buffer the remaining
/// bytes while that spawned call is awaiting the engine (`HandleBytes`). Once the spawned call
/// returns `ByteDecision::NeedBytes { total }`, `drive_accept` must re-enter its loop and commit
/// the complete buffered frame instead of returning and stranding the connection forever.
#[tokio::test]
async fn need_bytes_re_drives_bytes_buffered_during_in_flight_async_call() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(1024 * 1024);

    let payload = b"POST /v1/completions HTTP/1.1\r\ncontent-length: 10\r\n\r\n0123456789";
    let split = 20;
    let total = payload.len();

    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let started_cb = Arc::clone(&started);
    let release_cb = Arc::clone(&release);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);

    manager.set_consumer(Consumer::Async(Arc::new(move |_id, _gen, bytes| {
        let started_cb = Arc::clone(&started_cb);
        let release_cb = Arc::clone(&release_cb);
        let calls_cb = Arc::clone(&calls_cb);
        Box::pin(async move {
            let n = calls_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                // First call arrives from `on_socket_read` with the partial first chunk.
                return ByteDecision::NeedBytes { total };
            }
            if bytes.len() < total {
                // Second call arrives from `restart_engine() -> drive_pending()` while the rest of
                // the body is about to be read concurrently by `on_socket_read`.
                started_cb.notify_one();
                release_cb.notified().await;
                return ByteDecision::NeedBytes { total };
            }
            ByteDecision::Commit {
                consumed: total,
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                    .to_vec(),
                close_after: true,
            }
        })
    })));

    let (srv, mut cli) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();

    // Send first chunk; `on_socket_read` calls `drive_accept` -> `NeedBytes { total }`.
    cli.write_all(&payload[..split]).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while calls.load(std::sync::atomic::Ordering::SeqCst) < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first partial read must invoke consumer");

    // Epoch switch triggers `restart_engine()` -> `drive_pending()`, spawning a detached
    // `drive_accept` task that inspects the partial prefix and awaits the async consumer.
    manager.restart_engine();
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("restart_engine drive_pending must start in-flight call");

    // While `drive_pending`'s call is in flight, send the rest of the HTTP request.
    // `on_socket_read` buffers all remaining bytes into the machine, finds a call already in
    // flight, and goes back to waiting on the socket (client sends nothing further).
    cli.write_all(&payload[split..]).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let buffered = {
                let state = service::lock(&manager.state);
                state
                    .live
                    .keys()
                    .next()
                    .map(|&id| state.machine.unread(id).len())
                    .unwrap_or(0)
            };
            if buffered == total {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("reader must buffer remaining bytes while async call is in flight");

    // Unblock the in-flight `NeedBytes { total }` call; `drive_accept` must loop and commit the
    // full frame without waiting for any further socket read.
    release.notify_one();
    let resp = tokio::time::timeout(Duration::from_secs(2), read_all(&mut cli))
        .await
        .expect("complete request must not strand after concurrent NeedBytes");
    assert!(
        String::from_utf8_lossy(&resp).ends_with("ok"),
        "expected committed response, got: {}",
        String::from_utf8_lossy(&resp)
    );
    shutdown.cancel();
}

/// A stale-generation `NeedBytes { total }` decision finishing after `restart_engine()` must never
/// overwrite the new generation's `conn.awaited` threshold and stall smaller frames.
#[tokio::test]
async fn stale_generation_need_bytes_does_not_overwrite_new_generation_awaited() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(1024 * 1024);

    let first_started = Arc::new(tokio::sync::Notify::new());
    let first_release = Arc::new(tokio::sync::Notify::new());
    let first_started_cb = Arc::clone(&first_started);
    let first_release_cb = Arc::clone(&first_release);
    let seen_gen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_gen_cb = Arc::clone(&seen_gen);

    manager.set_consumer(Consumer::Async(Arc::new(move |_id, generation, bytes| {
        let first_started_cb = Arc::clone(&first_started_cb);
        let first_release_cb = Arc::clone(&first_release_cb);
        let seen_gen_cb = Arc::clone(&seen_gen_cb);
        Box::pin(async move {
            let idx = {
                let mut g = service::lock(&seen_gen_cb);
                g.push(generation);
                g.len() - 1
            };
            if idx == 0 {
                // Stale generation blocks until after `restart_engine()`, then returns a huge
                // `NeedBytes` threshold that must be ignored.
                first_started_cb.notify_one();
                first_release_cb.notified().await;
                return ByteDecision::NeedBytes { total: 999_999 };
            }
            if bytes.ends_with(b"\r\n\r\n") {
                ByteDecision::Commit {
                    consumed: bytes.len(),
                    response:
                        b"HTTP/1.1 200 OK\r\ncontent-length: 4\r\nconnection: close\r\n\r\ndone"
                            .to_vec(),
                    close_after: true,
                }
            } else {
                ByteDecision::NeedMore
            }
        })
    })));

    let (srv, mut cli) = UnixStream::pair().unwrap();
    manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();

    // Send a partial header to start the old-generation call.
    cli.write_all(b"GET /v1/models HTTP/1.1\r\n").await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), first_started.notified())
        .await
        .expect("old-generation call must start");

    // Advance engine generation while the old call is still parked.
    manager.restart_engine();
    tokio::time::timeout(Duration::from_secs(2), async {
        while service::lock(&seen_gen).len() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("new generation must inspect unread bytes");

    // Release the stale call so it returns `NeedBytes { total: 999_999 }`.
    first_release.notify_one();
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Now finish the small 35-byte request; if stale `awaited = 999_999` leaked onto the new
    // generation, this would stall forever.
    cli.write_all(b"host: x\r\n\r\n").await.unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(2), read_all(&mut cli))
        .await
        .expect("stale-generation NeedBytes must not stall new generation");
    assert!(String::from_utf8_lossy(&resp).ends_with("done"));
    shutdown.cancel();
}

/// Writes emitted by `ManagerState::step` while a connection's writer is halted for a handover
/// (before `DaemonExecStart`) must be replayed in exact FIFO order when `give_back(None, ...)`
/// rolls back the handover, rather than silently dropped into the closed writer channel.
#[tokio::test]
async fn writes_emitted_while_halted_before_rollback_replay_in_order() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let generation = manager.serving_generation().await;

    let (srv, mut cli) = UnixStream::pair().unwrap();
    let id = manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();

    // Halt the writer task just as `checkpoint()` does before `DaemonExecStart`.
    let io = {
        let mut state = service::lock(&manager.state);
        let conn = state.live.get_mut(&id).unwrap();
        conn.halt.cancel();
        conn.io.take().unwrap()
    };
    let unwritten = io.await.unwrap();

    // Emit two responses while the writer is halted and no handover has started.
    manager.respond(id, generation, b"first-".to_vec()).unwrap();
    manager.respond(id, generation, b"second".to_vec()).unwrap();

    // Roll back before `DaemonExecStart` (`handover = None`): restarted writer must deliver both
    // writes in exact order.
    let mut unwritten_map = BTreeMap::new();
    unwritten_map.insert(id, unwritten);
    manager.give_back(None, unwritten_map);
    manager.close_connection(id);

    let received = read_all(&mut cli).await;
    assert_eq!(received, b"first-second");
    shutdown.cancel();
}

/// `serving_generation()` is published strictly under `self.state` inside `ManagerState::step`,
/// so concurrent `restart_engine()` calls can never leave a stale generation published.
#[tokio::test]
async fn engine_generation_watch_stays_in_lockstep_with_machine() {
    let manager = ConnectionManager::new(64 * 1024);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let mgr = Arc::clone(&manager);
        handles.push(std::thread::spawn(move || {
            for _ in 0..25 {
                mgr.restart_engine();
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    let machine_gen = service::lock(&manager.state).machine.engine_gen();
    let watched_gen = manager.serving_generation().await;
    assert_eq!(watched_gen, machine_gen);
}

/// `checkpoint()` requires an active `&AcceptStop` belonging to the same `ConnectionManager`.
#[tokio::test]
async fn checkpoint_rejects_accept_stop_from_another_manager() {
    let manager_a = ConnectionManager::new(64 * 1024);
    let manager_b = ConnectionManager::new(64 * 1024);
    let stop_b = manager_b.stop_accepting().await;
    let mut fds = service::FdTable::new();
    let err = manager_a
        .checkpoint(&stop_b, &mut fds)
        .await
        .err()
        .expect("AcceptStop from another manager must be rejected");
    assert!(err.to_string().contains("AcceptStop"), "{err}");
}

/// Abandoning an in-flight async call when `AcceptStop` rolls back before `DaemonExecStart` must
/// clear the in-flight call via `AcceptAbandon` without advancing `peek_off`, and must preserve
/// any previously peeked prefix (`peek_off > 0`) so `AcceptStop::drop -> drive_pending()`
/// immediately re-drives the exact complete frame without client resend.
#[tokio::test]
async fn abandoned_call_preserves_previously_peeked_prefix_and_redrives_on_rollback() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);

    let call_count = Arc::new(AtomicUsize::new(0));
    let call_count_cb = Arc::clone(&call_count);
    let second_started = Arc::new(tokio::sync::Notify::new());
    let second_started_cb = Arc::clone(&second_started);
    let seen_frames = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
    let seen_frames_cb = Arc::clone(&seen_frames);

    manager.set_consumer(Consumer::Async(Arc::new(move |_id, _gen, bytes| {
        let call_count_cb = Arc::clone(&call_count_cb);
        let second_started_cb = Arc::clone(&second_started_cb);
        let seen_frames_cb = Arc::clone(&seen_frames_cb);
        Box::pin(async move {
            let n = call_count_cb.fetch_add(1, Ordering::SeqCst);
            service::lock(&seen_frames_cb).push(bytes.clone());
            match n {
                // First chunk is incomplete -> advances `peek_off` past the first chunk.
                0 => ByteDecision::NeedMore,
                // Second call hangs until `abandon` cancels it.
                1 => {
                    second_started_cb.notify_one();
                    std::future::pending::<ByteDecision>().await
                }
                // Re-driven after `AcceptStop::drop` with no new bytes sent by client: must see
                // the full concatenated frame (`chunk1 + chunk2`).
                _ => ByteDecision::Commit {
                    consumed: bytes.len(),
                    response:
                        b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                            .to_vec(),
                    close_after: true,
                },
            }
        })
    })));

    let (srv, mut cli) = UnixStream::pair().unwrap();
    let id = manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();

    // Chunk 1 -> triggers call #0 (`NeedMore`), setting `peek_off = chunk1.len()`.
    let chunk1 = b"GET /abandoned HTTP/1.1\r\n";
    let chunk2 = b"host: local\r\n\r\n";
    cli.write_all(chunk1).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while service::lock(&manager.state).machine.peek_off(id) < chunk1.len() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first partial chunk must advance peek_off");

    // Chunk 2 -> triggers call #1, which parks until `abandon` cancels it.
    cli.write_all(chunk2).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), second_started.notified())
        .await
        .expect("second call must start");

    // Simulate `stop_accepting()` hitting `ACCEPT_GRACE` and then rolling back without
    // `DaemonExecStart`: acquire the write gate after cancelling `abandon`, then drop `AcceptStop`.
    let stop = {
        let accept_write = Arc::clone(&manager.accept_gate).write_owned();
        service::lock(&manager.state).abandon.cancel();
        let guard = tokio::time::timeout(Duration::from_secs(2), accept_write)
            .await
            .expect("abandoned call must settle promptly");
        AcceptStop {
            manager: Arc::clone(&manager),
            accept_write: Some(guard),
            disarmed: false,
        }
    };
    // `peek_off` must remain at `chunk1.len()`, NOT advance to `chunk1.len() + chunk2.len()`.
    assert_eq!(
        service::lock(&manager.state).machine.peek_off(id),
        chunk1.len()
    );

    // Dropping `AcceptStop` without `DaemonExecStart` must immediately re-drive the exact full
    // frame (`chunk1 + chunk2`) with zero additional bytes from the client.
    drop(stop);
    let resp = tokio::time::timeout(Duration::from_secs(2), read_all(&mut cli))
        .await
        .expect("abandoned request must re-drive immediately on AcceptStop rollback");
    assert!(String::from_utf8_lossy(&resp).ends_with("ok"));

    let expected_full: Vec<u8> = [chunk1.as_slice(), chunk2.as_slice()].concat();
    let frames = service::lock(&seen_frames);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0], chunk1);
    assert_eq!(frames[1], expected_full);
    assert_eq!(frames[2], expected_full);
    shutdown.cancel();
}

/// Decoupling `serve_socket` from async `drive_accept` ensures a peer disconnect (FIN/RST) is
/// observed immediately while an async handler call is parked, closing the connection and
/// cancelling the parked handler future instead of masking the disconnect until RPC completion.
#[tokio::test]
async fn client_disconnect_cancels_in_flight_async_handler_immediately() {
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let entered = Arc::new(tokio::sync::Notify::new());
    let dropped = Arc::new(tokio::sync::Notify::new());
    let entered_cb = Arc::clone(&entered);
    let dropped_cb = Arc::clone(&dropped);

    struct DropNotify(Arc<tokio::sync::Notify>);
    impl Drop for DropNotify {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }

    manager.set_consumer(Consumer::Async(Arc::new(move |_id, _gen, _bytes| {
        let entered_cb = Arc::clone(&entered_cb);
        let dropped_cb = Arc::clone(&dropped_cb);
        Box::pin(async move {
            let _on_drop = DropNotify(dropped_cb);
            entered_cb.notify_one();
            std::future::pending::<ByteDecision>().await
        })
    })));

    let (srv, mut cli) = UnixStream::pair().unwrap();
    let id = manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();
    cli.write_all(b"GET /slow HTTP/1.1\r\n\r\n").await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("async handler call started");

    // Client disconnects while the async handler is parked forever.
    drop(cli);
    tokio::time::timeout(Duration::from_secs(2), dropped.notified())
        .await
        .expect("peer disconnect must cancel the parked async handler immediately");
    tokio::time::timeout(Duration::from_secs(2), manager.closed(id))
        .await
        .expect("connection writer closes immediately after peer disconnect");
    assert_eq!(manager.open_count(), 0);
    shutdown.cancel();
}

/// Disarming an [`AcceptStop`] leaves listener intake stopped and does not re-drive buffered
/// connections on drop.
#[tokio::test]
async fn accept_stop_disarm_keeps_intake_stopped_on_drop() {
    let manager = ConnectionManager::new(64 * 1024);
    let stop = manager.stop_accepting().await;
    assert!(manager.take(CLIENT_LISTENER).is_none());
    stop.disarm();
    assert!(
        manager.take(CLIENT_LISTENER).is_none(),
        "disarmed AcceptStop must leave intake stopped"
    );
}

/// Filling a stalled connection's bounded outbound queue applies async backpressure via
/// `wait_writable()` and closes the connection cleanly on synchronous overflow instead of
/// growing memory unboundedly.
#[tokio::test]
async fn outbound_queue_backpressure_and_overflow_closes_slow_connection() {
    let (srv, _cli) = narrow_pair();
    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(64 * 1024);
    let id = manager
        .accept_stream_on(CLIENT_LISTENER, Either::Right(srv), shutdown.clone())
        .unwrap();
    let generation = manager.serving_generation().await;

    // Push 32 KiB chunks without reading on `_cli` until the kernel buffer fills and the bounded
    // outbound queue overflows, triggering C2-safe close.
    let chunk = vec![b'x'; 32 * 1024];
    for _ in 0..(OUTBOUND_QUEUE_CAPACITY + 32) {
        if manager.respond(id, generation, chunk.clone()).is_err() || !manager.is_live(id) {
            break;
        }
    }
    assert!(
        !manager.is_live(id),
        "overflowing bounded outbound queue on a stalled peer must close the connection"
    );
    shutdown.cancel();
}
