use std::sync::Arc;
use std::task::{Context, Poll};

use axum::http::header::{HeaderName, HeaderValue};
use axum::routing::{get, post};
use tokio::sync::{Notify, mpsc};

use super::*;
use crate::api::openai::ApiError;
use crate::http::handoff::{Handoff, Registration};
use crate::http::stream::{self, ResponseStream, Session, Step};

/// Serves the accepted connection `io` with `server`, registered with its registry now.
fn serve(io: Io, server: Server) -> impl std::future::Future<Output = anyhow::Result<()>> {
    let state = server.handoff.connection();
    serve_connection(io, server, CancellationToken::new(), state)
}

/// The server of `app` the tests serve with: the schema's default limits,
/// admitting.
fn server(app: Router) -> Server {
    Server {
        app,
        limits: Limits::of(&crate::config::ServerConfig::default()),
        handoff: Handoff::new(),
    }
}

/// The server side of an in-memory socket pair, and the client side.
fn pair() -> (Io, UnixStream) {
    let (server, client) = UnixStream::pair().expect("a socket pair");
    (Either::Right(server), client)
}

/// A pair whose socket buffers are the smallest the kernel grants, so that
/// a write larger than [`buffered`] bytes cannot be accepted until the peer
/// reads.
fn small_buffered_pair() -> (Io, UnixStream) {
    let (server, client) = UnixStream::pair().expect("a socket pair");
    for stream in [&server, &client] {
        // The kernel raises a smaller request to its own minimum.
        rustix::net::sockopt::set_socket_send_buffer_size(stream, 1).expect("SO_SNDBUF");
        rustix::net::sockopt::set_socket_recv_buffer_size(stream, 1).expect("SO_RCVBUF");
    }
    (Either::Right(server), client)
}

/// How many bytes the two ends of `client`'s pair buffer between them: what
/// a writer can queue before the reader takes any.
fn buffered(client: &UnixStream) -> usize {
    let send = rustix::net::sockopt::socket_send_buffer_size(client).expect("SO_SNDBUF");
    let receive = rustix::net::sockopt::socket_recv_buffer_size(client).expect("SO_RCVBUF");
    send + receive
}

/// One response read off the wire: status, headers and body.
struct Wire {
    status: u16,
    headers: axum::http::HeaderMap,
    body: String,
}

impl Wire {
    /// The value of the header `name`, or `""`.
    fn header(&self, name: &str) -> &str {
        self.headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
    }
}

/// The client side of a connection under test, holding the bytes it read
/// and did not consume yet: two responses may arrive in one read. Heads are
/// parsed by `httparse` and chunked bodies by the connection's own
/// [`ChunkedDecoder`], so the client reads exactly what an HTTP/1.1 client
/// reads.
struct TestClient {
    stream: UnixStream,
    buffered: BytesMut,
}

impl TestClient {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            buffered: BytesMut::new(),
        }
    }

    /// Writes a request's bytes.
    async fn send(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).await.expect("a request");
    }

    /// Reads once from the connection into the buffer; `0` at end of
    /// stream.
    async fn fill(&mut self) -> usize {
        self.buffered.reserve(1);
        self.stream
            .read_buf(&mut self.buffered)
            .await
            .expect("reading a response")
    }

    /// Takes the next response's head off the wire.
    async fn read_head(&mut self) -> (u16, axum::http::HeaderMap) {
        loop {
            let mut slots = vec![httparse::EMPTY_HEADER; header_slots(&self.buffered)];
            let mut response = httparse::Response::new(&mut slots);
            if let httparse::Status::Complete(length) =
                response.parse(&self.buffered).expect("a response head")
            {
                let status = response.code.expect("a status code");
                let mut headers = axum::http::HeaderMap::new();
                for field in response.headers.iter() {
                    headers.append(
                        HeaderName::from_bytes(field.name.as_bytes()).expect("a header name"),
                        HeaderValue::from_bytes(field.value).expect("a header value"),
                    );
                }
                self.buffered.advance(length);
                return (status, headers);
            }
            assert!(self.fill().await > 0, "the connection closed inside a head");
        }
    }

    /// Takes the next response off the wire, body included.
    async fn read_response(&mut self) -> Wire {
        let (status, headers) = self.read_head().await;
        let mut body = BytesMut::new();
        let chunked = headers
            .get(header::TRANSFER_ENCODING)
            .is_some_and(|value| value == "chunked");
        if chunked {
            let mut decoder = ChunkedDecoder::new();
            while decoder
                .decode(&mut self.buffered, &mut body, usize::MAX, usize::MAX)
                .expect("a chunked body")
                != Decoded::Ended
            {
                assert!(self.fill().await > 0, "the connection closed inside a body");
            }
        } else {
            let length = headers
                .get(header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok()?.parse::<usize>().ok())
                .unwrap_or_default();
            while self.buffered.len() < length {
                assert!(self.fill().await > 0, "the connection closed inside a body");
            }
            body.extend_from_slice(&self.buffered.split_to(length));
        }
        Wire {
            status,
            headers,
            body: String::from_utf8_lossy(&body).into_owned(),
        }
    }

    /// Reads everything the connection still writes, and returns it.
    async fn read_to_end(&mut self) -> String {
        while self.fill().await > 0 {}
        String::from_utf8_lossy(&self.buffered).into_owned()
    }
}

/// A router over the handlers the connection tests use.
fn app() -> Router {
    Router::new()
        .route("/hello", get(|| async { "hello" }))
        .route("/echo", post(|body: axum::body::Bytes| async move { body }))
}

/// Serves `app` on a socket pair and returns the client side.
fn serve_on_pair(app: Router) -> TestClient {
    let (io, client) = pair();
    tokio::spawn(serve(io, server(app)));
    TestClient::new(client)
}

/// A request head for `request` with the given extra header lines.
fn head(request: &str, extra: &str) -> String {
    format!("{request}\r\nHost: test\r\n{extra}\r\n")
}

#[tokio::test]
async fn a_content_length_body_reaches_the_handler_and_the_connection_is_kept() {
    let mut client = serve_on_pair(app());
    client
        .send(head("POST /echo HTTP/1.1", "Content-Length: 5\r\n").as_bytes())
        .await;
    client.send(b"hello").await;

    let first = client.read_response().await;
    assert_eq!(first.status, 200);
    assert_eq!(first.body, "hello");
    assert_eq!(first.header("connection"), "keep-alive");

    // The same connection serves a second request.
    client
        .send(head("GET /hello HTTP/1.1", "").as_bytes())
        .await;
    let second = client.read_response().await;
    assert_eq!(second.body, "hello");
}

#[tokio::test]
async fn a_handler_that_reads_its_body_last_sees_every_byte_the_connection_read_ahead() {
    // The connection reads the request's body with its head, before the
    // handler has asked for a byte, and parks on the handler's response.
    // The handler polls its body only once the test lets it, so no further
    // notify is coming for the bytes the connection already holds: they
    // must still reach it.
    let entered = Arc::new(Notify::new());
    let gate = Arc::new(Notify::new());
    let (entering, gated) = (Arc::clone(&entered), Arc::clone(&gate));
    let app = Router::new()
        .route("/hello", get(|| async { "hello" }))
        .route(
            "/late-echo",
            post(move |request: Request<Body>| {
                let (entering, gated) = (Arc::clone(&entering), Arc::clone(&gated));
                async move {
                    entering.notify_one();
                    gated.notified().await;
                    axum::body::to_bytes(request.into_body(), usize::MAX)
                        .await
                        .expect("the request body")
                }
            }),
        );
    let mut client = serve_on_pair(app);

    // One write: the request's head and body, then the next request's
    // head, which the body's end leaves for the connection to serve.
    let mut requests = head("POST /late-echo HTTP/1.1", "Content-Length: 5\r\n");
    requests.push_str("hello");
    requests.push_str(&head("GET /hello HTTP/1.1", ""));
    client.send(requests.as_bytes()).await;
    // The handler runs once the connection parsed the head, which came
    // with the body in the one read of the one write.
    entered.notified().await;
    gate.notify_one();

    let first = client.read_response().await;
    assert_eq!(first.status, 200);
    assert_eq!(
        first.body, "hello",
        "the handler reads every byte the connection read ahead"
    );
    assert_eq!(first.header("connection"), "keep-alive");

    // The body the handler read was complete, so the connection serves the
    // request that came behind it.
    let second = client.read_response().await;
    assert_eq!((second.status, second.body.as_str()), (200, "hello"));
}

#[tokio::test]
async fn a_chunked_body_with_extensions_and_trailers_reaches_the_handler() {
    let mut client = serve_on_pair(app());
    client
        .send(head("POST /echo HTTP/1.1", "Transfer-Encoding: chunked\r\n").as_bytes())
        .await;
    // A chunk extension, and a trailer field, which RFC 9112 lets a client
    // send and the server discards.
    for chunk in [
        "3;name=value\r\nhel\r\n",
        "2\r\nlo\r\n",
        "0\r\nChecksum: 1\r\n\r\n",
    ] {
        client.send(chunk.as_bytes()).await;
    }

    let response = client.read_response().await;
    assert_eq!(response.body, "hello");
    assert_eq!(response.header("connection"), "keep-alive");

    // The trailer section ended the body: the next request is read as one.
    client
        .send(head("GET /hello HTTP/1.1", "").as_bytes())
        .await;
    assert_eq!(client.read_response().await.body, "hello");
}

#[tokio::test]
async fn pipelined_requests_are_responded_to_in_order() {
    let mut client = serve_on_pair(app());
    let mut requests = head("GET /hello HTTP/1.1", "");
    requests.push_str(&head("GET /hello HTTP/1.1", ""));
    client.send(requests.as_bytes()).await;

    let first = client.read_response().await;
    let second = client.read_response().await;
    assert_eq!((first.status, first.body.as_str()), (200, "hello"));
    assert_eq!((second.status, second.body.as_str()), (200, "hello"));
}

#[tokio::test]
async fn a_head_request_responds_without_a_body() {
    let mut client = serve_on_pair(app());
    client
        .send(head("HEAD /hello HTTP/1.1", "").as_bytes())
        .await;
    // The HEAD response carries the GET's headers and no body; the next
    // request on the connection proves the framing did not consume it.
    let (status, headers) = client.read_head().await;
    assert_eq!(status, 200);
    assert_eq!(headers[header::CONTENT_LENGTH], "5");

    client
        .send(head("GET /hello HTTP/1.1", "").as_bytes())
        .await;
    let second = client.read_response().await;
    assert_eq!(second.body, "hello");
}

/// A body of unknown length is chunked for an HTTP/1.1 client, which keeps
/// its connection; an HTTP/1.0 client, which cannot read chunks, reads it
/// to the connection's end.
#[tokio::test]
async fn a_body_of_unknown_length_is_chunked_or_ends_with_the_connection() {
    let streamed = || async {
        Body::from_stream(futures::stream::iter([
            Ok::<_, std::convert::Infallible>(Bytes::from_static(b"hel")),
            Ok(Bytes::from_static(b"lo")),
        ]))
    };
    let app = || Router::new().route("/streamed", get(streamed));

    let mut client = serve_on_pair(app());
    client
        .send(head("GET /streamed HTTP/1.1", "").as_bytes())
        .await;
    let chunked = client.read_response().await;
    assert_eq!(chunked.header("transfer-encoding"), "chunked");
    assert_eq!(chunked.header("connection"), "keep-alive");
    assert_eq!(chunked.body, "hello");

    let mut client = serve_on_pair(app());
    client
        .send(head("GET /streamed HTTP/1.0", "").as_bytes())
        .await;
    let raw = client.read_to_end().await;
    let (_, body) = raw.split_once("\r\n\r\n").expect("a head");
    assert!(
        !raw.to_ascii_lowercase().contains("transfer-encoding"),
        "{raw}"
    );
    assert!(raw.contains("Connection: close"), "{raw}");
    assert_eq!(body, "hello");
}

/// A body that produces more bytes than the length its handler declared is
/// not written past that length: the connection ends instead of writing a
/// message a client would misread.
#[tokio::test]
async fn a_body_longer_than_its_declared_length_ends_the_connection() {
    let app = Router::new().route(
        "/overlong",
        get(|| async {
            Response::builder()
                .header(header::CONTENT_LENGTH, "3")
                .body(Body::from_stream(futures::stream::iter([Ok::<
                    _,
                    std::convert::Infallible,
                >(
                    Bytes::from_static(b"hello"),
                )])))
                .expect("a response")
        }),
    );
    let mut client = serve_on_pair(app);
    client
        .send(head("GET /overlong HTTP/1.1", "").as_bytes())
        .await;
    let raw = client.read_to_end().await;
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head");
    assert!(head.contains("Content-Length: 3"), "{raw}");
    assert_eq!(body, "", "no byte past the declared length is written");
}

/// A session that produces the frames the test sends it, and freezes with
/// a chat stream's state.
struct TestSession {
    frames: mpsc::UnboundedReceiver<Bytes>,
    ended: bool,
    /// Whether this response can be passed on; `false` models a
    /// response whose state cannot be frozen.
    freezable: bool,
}

impl Session for TestSession {
    fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step> {
        if self.ended {
            return Poll::Ready(Step::Ended);
        }
        match self.frames.poll_recv(cx) {
            Poll::Ready(Some(frame)) => Poll::Ready(Step::Frames(vec![frame])),
            Poll::Ready(None) => {
                self.ended = true;
                Poll::Ready(Step::Ended)
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn migrate(&mut self) -> Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(std::future::ready(()))
    }

    fn freeze(&mut self) -> Option<stream::Application> {
        self.freezable
            .then(|| stream::Application::Handled(Default::default()))
    }

    fn abort(&mut self) {}

    fn detach(&mut self) {}
}

/// The response of a handoffable body produced by `session`.
fn handoff_response(session: Box<dyn Session>, registration: Arc<Registration>) -> Response<Body> {
    let stream = ResponseStream::start(session, None);
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::empty())
        .expect("a response");
    stream::attach(&mut response, stream, registration, None);
    response
}

/// A session of a response returned as one document: the one step it takes,
/// or a body that is over at once.
struct DocumentSession {
    step: Option<Step>,
}

impl Session for DocumentSession {
    fn poll_step(&mut self, _cx: &mut Context<'_>) -> Poll<Step> {
        match self.step.take() {
            Some(step) => Poll::Ready(step),
            None => Poll::Ready(Step::Ended),
        }
    }

    fn migrate(&mut self) -> Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(std::future::ready(()))
    }

    fn freeze(&mut self) -> Option<stream::Application> {
        Some(stream::Application::Handled(Default::default()))
    }

    fn abort(&mut self) {}

    fn detach(&mut self) {}
}

/// The response of a handoffable body that holds its head: one document,
/// whose status is its result.
fn held_response(session: Box<dyn Session>, registration: Arc<Registration>) -> Response<Body> {
    let stream = ResponseStream::start_held(session);
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::empty())
        .expect("a response");
    stream::attach(&mut response, stream, registration, None);
    response
}

/// Serves one held-head response on a socket pair and responds to the client
/// side of it.
fn serve_document(step: Option<Step>) -> TestClient {
    let step = Arc::new(std::sync::Mutex::new(step));
    let registry = Handoff::new();
    let registration = registry.register("r".to_owned());
    let app = Router::new().route(
        "/document",
        get(move || {
            let step = service::lock(&step).take();
            let registration = Arc::clone(&registration);
            async move { held_response(Box::new(DocumentSession { step }), registration) }
        }),
    );
    serve_on_pair(app)
}

/// Serves one handoffable response on a socket pair, whose body writes the
/// frames sent to `produced`: the client side and the connection's task.
/// `freezable` false serves a response that cannot be passed on.
fn serve_handoff(
    registration: Arc<Registration>,
    pair: fn() -> (Io, UnixStream),
    freezable: bool,
    produced: mpsc::UnboundedReceiver<Bytes>,
) -> (TestClient, tokio::task::JoinHandle<anyhow::Result<()>>) {
    let produced = Arc::new(std::sync::Mutex::new(Some(produced)));
    let app = Router::new().route(
        "/stream",
        get(move || {
            let frames = service::lock(&produced)
                .take()
                .expect("one streamed request per connection");
            let registration = Arc::clone(&registration);
            async move {
                handoff_response(
                    Box::new(TestSession {
                        frames,
                        ended: false,
                        freezable,
                    }),
                    registration,
                )
            }
        }),
    );
    let (io, client) = pair();
    let connection = tokio::spawn(serve(io, server(app)));
    (TestClient::new(client), connection)
}

/// A daemon that executes its next image takes no new request: a connection with a request
/// in its socket hands itself over at that boundary, without a response, with the request's bytes
/// for the next image, and an idle connection hands itself over once admissions close. The
/// next image responds to both on the same sockets.
#[tokio::test]
async fn a_connection_crosses_an_exec_between_requests_and_the_next_image_responses() {
    let app = Router::new().route("/health", get(|| async { "ok" }));
    let handoff = Handoff::new();
    let (io, client) = pair();
    let (idle_io, idle_client) = pair();
    let serving = tokio::spawn(serve(
        idle_io,
        Server {
            handoff: handoff.clone(),
            ..server(app.clone())
        },
    ));

    // The request is in the socket before the connection runs, so the case under test is the
    // same on every schedule: a request arrived, and the connection leaves it to the next
    // image, which reads it from the socket.
    let mut client = TestClient::new(client);
    client
        .send(b"GET /health HTTP/1.1\r\nhost: test\r\n\r\n")
        .await;
    let paused = handoff.pause().await;
    serving
        .await
        .expect("the idle connection's task")
        .expect("the idle connection crosses without an error");
    serve(
        io,
        Server {
            handoff: handoff.clone(),
            ..server(app.clone())
        },
    )
    .await
    .expect("the connection crosses without an error");
    let mut idle = paused.1;
    idle.extend(handoff.pause().await.1);
    assert_eq!(idle.len(), 2, "both connections cross the exec");

    // The next image serves both connections from what they carried.
    for idle in idle {
        let server = server(app.clone());
        tokio::spawn(async move { resume(idle.0, idle.1, server).await });
    }
    let (status, _) = client.read_head().await;
    assert_eq!(status, 200);
    let mut idle_client = TestClient::new(idle_client);
    idle_client
        .send(b"GET /health HTTP/1.1\r\nhost: test\r\n\r\n")
        .await;
    let (status, _) = idle_client.read_head().await;
    assert_eq!(status, 200);
}

/// A stream of an adopted body that the test sends frames to.
fn test_stream(freezable: bool) -> (mpsc::UnboundedSender<Bytes>, ResponseStream) {
    let (frames, produced) = mpsc::unbounded_channel();
    let body = ResponseStream::start(
        Box::new(TestSession {
            frames: produced,
            ended: false,
            freezable,
        }),
        None,
    );
    (frames, body)
}

/// The server side of a pair as the previous image's socket, and a duplicate
/// of it for the next image.
fn previous_socket() -> (UnixStream, OwnedFd, TestClient) {
    let (server, client) = pair();
    let Either::Right(previous) = server else {
        unreachable!("a socket pair is a Unix stream")
    };
    let descriptor = previous
        .as_fd()
        .try_clone_to_owned()
        .expect("a duplicate of the socket");
    (previous, descriptor, TestClient::new(client))
}

/// The handoff record of a chunked response whose head the previous image
/// wrote (`written` bytes so far) and whose request body ended.
fn chunked_http(keep_alive: bool, written: u64) -> handoff::Http {
    handoff::Http {
        keep_alive,
        head_held: false,
        unwritten: Vec::new(),
        read_ahead: Vec::new(),
        written,
        frames: 0,
        chunked: true,
        content_length: None,
        request_body_ended: true,
        body_bytes: 0,
    }
}

/// The next image serves the request the previous image read ahead before it
/// stopped: those bytes are the next image's, not the socket's.
#[tokio::test]
async fn an_adopted_connection_serves_the_request_read_ahead() {
    let (frames, body) = test_stream(true);
    let (mut previous, descriptor, mut client) = previous_socket();
    let head = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
    previous
        .write_all(head)
        .await
        .expect("the previous image's bytes");
    drop(frames);

    let http = handoff::Http {
        read_ahead: head_bytes_of("GET /hello HTTP/1.1"),
        ..chunked_http(true, head.len() as u64)
    };
    let ended = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&ended);
    let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let recorded = Arc::clone(&started);
    let adopted = tokio::spawn(adopt(
        descriptor,
        http,
        body,
        server(app()),
        move || {
            recorded.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        },
        move || {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        },
    ));

    let response = client.read_response().await;
    assert_eq!(response.status, 200);
    assert_eq!(response.body, "");
    // The client sends nothing: these bytes came from the previous image.
    let ahead = client.read_response().await;
    assert_eq!(ahead.body, "hello");
    assert_eq!(
        started.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "a response with no frame left is still recorded as adopted, once"
    );
    assert_eq!(
        ended.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the adopted response ended before its connection went on to the next one"
    );
    drop(client);
    adopted
        .await
        .expect("the adopting task")
        .expect("an adopted connection ends quietly");
}

/// An adopted response whose connection is not kept alive ends after its
/// terminator, and the next image writes nothing on the socket after that.
#[tokio::test]
async fn an_adopted_response_of_a_closed_connection_ends_after_its_terminator() {
    let (frames, body) = test_stream(true);
    let (mut previous, descriptor, mut client) = previous_socket();
    let head = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    previous
        .write_all(head)
        .await
        .expect("the previous image's bytes");
    drop(previous);
    frames.send(Bytes::from_static(b"data: a\n\n")).unwrap();
    drop(frames);

    let recorded = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let going_on = Arc::clone(&recorded);
    let ended = Arc::clone(&recorded);
    let adopted = tokio::spawn(adopt(
        descriptor,
        chunked_http(false, head.len() as u64),
        body,
        server(app()),
        move || going_on.store(true, std::sync::atomic::Ordering::SeqCst),
        move || {
            assert!(
                ended.load(std::sync::atomic::Ordering::SeqCst),
                "a response is recorded as adopted before it is recorded as ended"
            );
        },
    ));

    let response = client.read_response().await;
    assert_eq!(response.body, "data: a\n\n");
    adopted
        .await
        .expect("the adopting task")
        .expect("an adopted connection ends quietly");
    // Nothing follows the terminator: the connection is over.
    assert_eq!(client.read_to_end().await, "");
}

/// One request head, as a pipelined request puts it in the connection's
/// buffer.
fn head_bytes_of(request: &str) -> Vec<u8> {
    format!("{request}\r\nHost: test\r\n\r\n").into_bytes()
}

/// One streamed response paused at a boundary and resumed by the
/// previous: the client reads the frames from both sides of the pause,
/// in order, and the connection keeps serving.
#[tokio::test]
async fn a_paused_response_resumes_and_writes_its_carried_frames() {
    let registry = Handoff::new();
    let (frames, produced) = mpsc::unbounded_channel();
    let (mut client, _connection) = serve_handoff(
        registry.register("handoff-stream-1".to_owned()),
        pair,
        true,
        produced,
    );
    client
        .send(head("GET /stream HTTP/1.1", "").as_bytes())
        .await;
    frames.send(Bytes::from_static(b"data: a\n\n")).unwrap();

    let frozen = registry.pause().await.0;
    assert_eq!(frozen.len(), 1, "the response in flight froze");
    let frozen = frozen.into_iter().next().expect("one frozen response");
    assert_eq!(frozen.state.request_id, "handoff-stream-1");
    let http = frozen.state.http.as_ref().expect("the HTTP framing");
    assert!(http.keep_alive, "the connection was kept alive");
    assert!(http.chunked, "a body of unknown length is chunked");
    frozen.decide(Decision::Resume);

    frames.send(Bytes::from_static(b"data: b\n\n")).unwrap();
    drop(frames);
    let response = client.read_response().await;
    assert_eq!(response.status, 200);
    assert_eq!(response.body, "data: a\n\ndata: b\n\n");
}

/// One streamed response paused and adopted: this process writes nothing
/// after the boundary, terminates no body and hands its socket over.
#[tokio::test]
async fn an_adopted_response_stops_writing_and_hands_its_socket_over() {
    let registry = Handoff::new();
    let (frames, produced) = mpsc::unbounded_channel();
    let (mut client, _connection) = serve_handoff(
        registry.register("handoff-stream-2".to_owned()),
        pair,
        true,
        produced,
    );
    client
        .send(head("GET /stream HTTP/1.1", "").as_bytes())
        .await;
    frames.send(Bytes::from_static(b"data: a\n\n")).unwrap();

    let frozen = registry.pause().await.0;
    assert_eq!(frozen.len(), 1);
    let frozen = frozen.into_iter().next().expect("one frozen response");
    // The next image's copy of the socket is this record's descriptor, and
    // nothing here shuts it: the response ends for the client when that copy
    // is gone too, not when this process stops writing.
    let next = frozen
        .descriptor
        .try_clone()
        .expect("the next image's socket");
    frozen.decide(Decision::Adopt);
    drop(next);
    // The next image writes the carried bytes; this process stops here.
    frames.send(Bytes::from_static(b"data: b\n\n")).unwrap();

    let raw = client.read_to_end().await;
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    assert!(
        !raw.contains("data: b"),
        "nothing follows the boundary: {raw}"
    );
    assert!(
        !raw.ends_with("0\r\n\r\n"),
        "the body was not terminated here: {raw}"
    );
}

/// The socket an adopted response leaves is still writable by the process
/// that took it over. The previous image's copy of the connection shares that
/// socket, so a `shutdown` here would shut the write half for the
/// next too.
#[tokio::test]
async fn an_adopted_response_leaves_its_socket_writable_for_the_successor() {
    use std::io::Write as _;

    let registry = Handoff::new();
    let (frames, produced) = mpsc::unbounded_channel();
    let (mut client, connection) = serve_handoff(
        registry.register("handoff-stream-3".to_owned()),
        pair,
        true,
        produced,
    );
    client
        .send(head("GET /stream HTTP/1.1", "").as_bytes())
        .await;
    frames.send(Bytes::from_static(b"data: a\n\n")).unwrap();

    let frozen = registry.pause().await.0;
    let frozen = frozen.into_iter().next().expect("one frozen response");
    // The descriptor the next image writes on is the same socket the
    // previous's connection holds.
    let mut next = std::os::unix::net::UnixStream::from(
        frozen
            .descriptor
            .try_clone()
            .expect("the next image's socket"),
    );
    frozen.decide(Decision::Adopt);
    // The previous image's connection ends, so a `shutdown` there would be in
    // effect before the next image writes.
    connection
        .await
        .expect("the connection's task")
        .expect("an adopted connection ends quietly");

    next.write_all(b"data: b\n\n")
        .expect("the adopted socket is still writable");
    drop(next);

    let raw = client.read_to_end().await;
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    // The next image's bytes go on the wire unframed because a writer that is
    // not the connection does not chunk them, and that is the point: they
    // arrive.
    assert!(
        raw.contains("data: b"),
        "the next image's frame reached the client: {raw}"
    );
}

/// The next image writes the byte stream the previous image left: the bytes
/// it did not write first, then its own frames, then the terminator, and
/// it serves the next request on the connection.
#[tokio::test]
async fn an_adopted_response_continues_the_byte_stream() {
    let (frames, body) = test_stream(true);
    // The previous image wrote the head and one frame, and produced one more
    // frame that the socket did not take.
    let (mut previous, descriptor, mut client) = previous_socket();
    let written = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n9\r\ndata: a\n\n\r\n";
    previous
        .write_all(written)
        .await
        .expect("the previous image's bytes");

    let http = handoff::Http {
        unwritten: b"9\r\ndata: b\n\n\r\n".to_vec(),
        frames: 1,
        body_bytes: 18,
        ..chunked_http(true, written.len() as u64)
    };
    let adopted = tokio::spawn(adopt(descriptor, http, body, server(app()), || {}, || {}));
    frames.send(Bytes::from_static(b"data: c\n\n")).unwrap();
    drop(frames);

    let response = client.read_response().await;
    assert_eq!(response.status, 200);
    assert_eq!(response.body, "data: a\n\ndata: b\n\ndata: c\n\n");

    // The connection is kept alive and the next image serves on it.
    client
        .send(head("GET /hello HTTP/1.1", "").as_bytes())
        .await;
    let next = client.read_response().await;
    assert_eq!(next.body, "hello");
    drop(client);
    adopted
        .await
        .expect("the adopting task")
        .expect("an adopted connection ends quietly");
}

/// A response whose state cannot be frozen does not stay here: it is
/// passed on as nothing, and its connection ends at the boundary
/// rather than keeping the process that is leaving.
#[tokio::test]
async fn a_response_that_cannot_be_frozen_ends_its_connection() {
    let registry = Handoff::new();
    let (frames, produced) = mpsc::unbounded_channel();
    let (mut client, _connection) = serve_handoff(
        registry.register("handoff-stream-4".to_owned()),
        pair,
        false,
        produced,
    );
    client
        .send(head("GET /stream HTTP/1.1", "").as_bytes())
        .await;
    frames.send(Bytes::from_static(b"data: a\n\n")).unwrap();
    // Pause only once the frame reached the socket: what this process
    // wrote before the boundary stays written.
    while !client
        .buffered
        .windows(7)
        .any(|window| window == b"data: a")
    {
        client.fill().await;
    }

    let frozen = registry.pause().await.0;
    assert!(
        frozen.is_empty(),
        "a response that cannot be frozen is not passed on"
    );

    // What this process wrote stays written; nothing follows it, and the
    // connection is closed rather than kept for the next image.
    let raw = client.read_to_end().await;
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    assert!(raw.contains("data: a"), "{raw}");
    assert!(
        !raw.ends_with("0\r\n\r\n"),
        "the body was not terminated: {raw}"
    );
}

/// A pause reaches the connection while the kernel refuses the response:
/// the bytes it did not accept travel to the next image, and the process is
/// not held by a client that does not read.
#[tokio::test]
async fn a_pause_stops_a_write_the_socket_does_not_take() {
    let registry = Handoff::new();
    let (frames, produced) = mpsc::unbounded_channel();
    let (mut client, _connection) = serve_handoff(
        registry.register("handoff-stream-5".to_owned()),
        small_buffered_pair,
        true,
        produced,
    );
    client
        .send(head("GET /stream HTTP/1.1", "").as_bytes())
        .await;
    // Far more than the pair's buffers take, and the client reads only
    // its start.
    let big = Bytes::from(vec![b'x'; 4 * buffered(&client.stream)]);
    frames.send(big.clone()).unwrap();
    // A body byte on the client's side means the connection is writing
    // the frame, which the buffers cannot take whole: the writer is
    // blocked on the socket, or about to be.
    client.read_head().await;
    while client.buffered.is_empty() {
        assert!(client.fill().await > 0, "the body's first bytes");
    }

    let frozen = registry.pause().await.0;
    assert_eq!(frozen.len(), 1, "the response in flight froze");
    let frozen = frozen.into_iter().next().expect("one frozen response");
    let http = frozen.state.http.as_ref().expect("the HTTP framing");
    assert!(
        !http.unwritten.is_empty(),
        "the bytes the kernel did not take are carried: written {} of {}",
        http.written,
        big.len()
    );
    assert!(
        http.written < big.len() as u64,
        "only what the kernel took counts as written: {} of {}",
        http.written,
        big.len()
    );
    // The next image's copy of the socket is this record's descriptor, and
    // nothing here shuts it: the response ends for the client when that copy
    // is gone.
    let next = frozen
        .descriptor
        .try_clone()
        .expect("the next image's socket");
    frozen.decide(Decision::Adopt);
    drop(next);

    // The client reads what the socket holds, and the connection ends
    // without writing the rest.
    let raw = client.read_to_end().await;
    assert!(raw.len() < big.len(), "the rest went to the next image");
}

/// A one-document response whose generation fails before it writes anything
/// responds to the failure's own status and document: the head was held for
/// exactly this (§7.5.1 step 4).
#[tokio::test]
async fn a_one_body_response_states_its_failure_in_the_head_it_held() {
    let document =
        Bytes::from_static(br#"{"error":{"message":"the engine failed","type":"server_error"}}"#);
    let mut client = serve_document(Some(Step::Document(Document {
        body: vec![Bytes::clone(&document)],
        ..ApiError::server_error("the engine failed".to_owned()).to_document()
    })));
    client.send(&head_bytes_of("GET /document HTTP/1.1")).await;

    let response = client.read_response().await;
    assert_eq!(response.status, 500);
    assert_eq!(response.header("content-type"), "application/json");
    assert_eq!(
        response.header("content-length"),
        document.len().to_string()
    );
    assert_eq!(response.body, String::from_utf8_lossy(&document));
}

/// The document a one-document response produces goes out under the head
/// the connection held for it.
#[tokio::test]
async fn a_one_body_response_writes_its_document_under_the_head_it_held() {
    let document = Bytes::from_static(br#"{"id":"r","object":"chat.completion"}"#);
    let mut client = serve_document(Some(Step::Frames(vec![Bytes::clone(&document)])));
    client.send(&head_bytes_of("GET /document HTTP/1.1")).await;

    let response = client.read_response().await;
    assert_eq!(response.status, 200);
    assert_eq!(response.header("content-type"), "application/json");
    assert_eq!(response.body, String::from_utf8_lossy(&document));
}

/// A one-document response whose body ends before producing its document is
/// a failure, not an empty success; an empty frame is no document, so a
/// body whose only output is one ends the same way.
#[tokio::test]
async fn a_one_body_response_without_a_document_states_a_server_error() {
    for step in [None, Some(Step::Frames(vec![Bytes::new()]))] {
        let mut client = serve_document(step);
        client.send(&head_bytes_of("GET /document HTTP/1.1")).await;

        let response = client.read_response().await;
        assert_eq!(response.status, 500);
        assert_eq!(response.header("content-type"), "application/json");
        assert!(
            response
                .body
                .contains("the response ended before it wrote its document"),
            "{}",
            response.body
        );
    }
}

/// The next image that takes over a response whose head the previous image held
/// and never wrote states the result itself: the bytes it inherits are a
/// status the previous image had not committed to (§7.5.1 step 4).
#[tokio::test]
async fn an_adopted_one_body_response_states_its_own_failure() {
    let document =
        Bytes::from_static(br#"{"error":{"message":"the engine failed","type":"server_error"}}"#);
    let body = ResponseStream::start_held(Box::new(DocumentSession {
        step: Some(Step::Document(Document {
            body: vec![Bytes::clone(&document)],
            ..ApiError::server_error("the engine failed".to_owned()).to_document()
        })),
    }));
    let (_predecessor, descriptor, mut client) = previous_socket();
    // The head the previous image held, with nothing written: a provisional
    // success the next image must not commit to.
    let held = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                     Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
    let http = handoff::Http {
        head_held: true,
        unwritten: held.to_vec(),
        ..chunked_http(true, 0)
    };
    let adopted = tokio::spawn(adopt(descriptor, http, body, server(app()), || {}, || {}));

    let response = client.read_response().await;
    assert_eq!(response.status, 500);
    assert_eq!(response.body, String::from_utf8_lossy(&document));
    drop(client);
    let _ = adopted.await;
}

/// The same next writes the head it inherited when the body produces
/// its document: the inherited bytes are right for a result that is not a
/// failure.
#[tokio::test]
async fn an_adopted_one_body_response_writes_the_head_its_predecessor_held() {
    let document = Bytes::from_static(br#"{"id":"r","object":"chat.completion"}"#);
    let body = ResponseStream::start_held(Box::new(DocumentSession {
        step: Some(Step::Frames(vec![Bytes::clone(&document)])),
    }));
    let (_predecessor, descriptor, mut client) = previous_socket();
    let held = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                     Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
    let http = handoff::Http {
        head_held: true,
        unwritten: held.to_vec(),
        ..chunked_http(true, 0)
    };
    let adopted = tokio::spawn(adopt(descriptor, http, body, server(app()), || {}, || {}));

    let response = client.read_response().await;
    assert_eq!(response.status, 200);
    assert_eq!(response.body, String::from_utf8_lossy(&document));
    drop(client);
    let _ = adopted.await;
}

/// A chat completion's body over a stand-in engine whose events arrive on
/// `events`: server-sent events when `streamed`, one document otherwise.
fn chat_session(
    events: mpsc::UnboundedReceiver<proto::request::Event>,
    streamed: bool,
) -> Box<dyn Session> {
    use crate::api::test_support::{
        ChannelEvents, Unrecorded, chat_request, configured_tokenizer, processors,
    };
    use crate::http::handlers::Handled;

    let lowering = proto::handoff::Lowering {
        prompt_token_ids: vec![u32::from(b'p')],
        decode_options: Some(proto::handoff::TextDecode {
            skip_special_tokens: true,
            ..Default::default()
        }),
        request_id: "r".to_owned(),
        ..Default::default()
    };
    let output = crate::api::output::OutputProcessor::new(
        configured_tokenizer(),
        lowering,
        crate::api::test_support::session(),
        0,
        Box::new(Unrecorded(std::time::Instant::now())),
    )
    .expect("an output processor");

    let processors = processors();
    let request = chat_request(
        &processors,
        serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "p"}],
            "stream": streamed,
        }),
    );
    Box::new(Handled::new(
        processors,
        "/v1/chat/completions".to_owned(),
        request,
        Box::new(ChannelEvents::new(events)),
        output,
        streamed,
        None,
    ))
}

/// Routes that serve one request over an engine that never responds, whose
/// events would arrive on `events`, each waiting where a request waits
/// for its engine: `/stream` responds with server-sent events, its head written
/// at once; `/document` responds to one document, its head held for it;
/// `/handler` waits inside its handler with the request's events, as a
/// route that generates before it responds does. `submitted` is notified
/// once the request holds its events.
fn silent_engine(
    events: mpsc::UnboundedReceiver<proto::request::Event>,
    submitted: Arc<Notify>,
) -> Router {
    let events = Arc::new(std::sync::Mutex::new(Some(events)));
    let submit = move || {
        let events = service::lock(&events)
            .take()
            .expect("one request per engine");
        submitted.notify_one();
        events
    };
    let registration = Handoff::new().register("r".to_owned());
    let held = Arc::clone(&registration);
    let (stream, document, handler) = (submit.clone(), submit.clone(), submit);

    Router::new()
        .route(
            "/stream",
            post(move || {
                let session = chat_session(stream(), true);
                let registration = Arc::clone(&registration);
                async move { handoff_response(session, registration) }
            }),
        )
        .route(
            "/document",
            post(move || {
                let session = chat_session(document(), false);
                let registration = Arc::clone(&held);
                async move { held_response(session, registration) }
            }),
        )
        .route(
            "/handler",
            post(move || {
                let events = crate::api::test_support::ChannelEvents::new(handler());
                async move {
                    // The handler never returns; the events go with it.
                    std::future::pending::<()>().await;
                    drop(events);
                }
            }),
        )
}

/// A client that leaves while its request waits for an engine that never
/// responds cancels the request before any output exists: while its handler
/// runs, while a one-document response holds its head, and while a
/// streamed response waits for its first event. Nothing is written to the
/// client in any of them (no keep-alive comment either), so the cancel can
/// come only from the connection noticing that its client left.
#[tokio::test]
async fn a_client_that_leaves_cancels_its_request_before_any_output() {
    for route in ["/handler", "/document", "/stream"] {
        let (engine, events) = mpsc::unbounded_channel();
        let submitted = Arc::new(Notify::new());
        let mut client = serve_on_pair(silent_engine(events, Arc::clone(&submitted)));
        let request = head(&format!("POST {route} HTTP/1.1"), "Content-Length: 0\r\n");
        client.send(request.as_bytes()).await;
        submitted.notified().await;
        if route == "/stream" {
            // The head goes out at once; the body then waits for the
            // engine's first event.
            let (status, _) = client.read_head().await;
            assert_eq!(status, 200, "{route}");
        }
        assert!(
            !engine.is_closed(),
            "{route}: the request is in flight before its client leaves"
        );

        drop(client);
        engine.closed().await;
    }
}
