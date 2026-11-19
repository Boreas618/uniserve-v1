//! A response body produced from one request's engine events, freezable at an
//! event boundary for a daemon's next image.
//!
//! The frontend produces every response body as a [`Session`]: the body's
//! side of the daemon's own HTTP connection, which polls it one engine event
//! at a time, writes the frames it yields, and pauses it at a boundary when a
//! exec hands the deployment to the next image. The connection, its
//! driver and the handoff registry are the daemon's; what a body produces and
//! the state it freezes to (`handoff::stream::Application`) are the frontend's.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use bytes::Bytes;
use proto::handoff::stream::Application;

use crate::api::openai::ApiError;

/// A response's whole document, decided when its body ended: the status and headers its held
/// head states, and its body.
#[derive(Debug, Clone)]
pub struct Document {
    pub status: StatusCode,
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub body: Vec<Bytes>,
}

impl Document {
    /// The document `error` responds with: its status and the API's error document.
    pub fn error(error: &ApiError) -> Self {
        #[expect(
            clippy::expect_used,
            reason = "an error response is a structure of strings, which always serializes"
        )]
        let body = serde_json::to_vec(&error.to_error_response()).expect("an error document");

        Self {
            status: error.status_code(),
            headers: vec![(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            body: vec![Bytes::from(body)],
        }
    }
}

/// One step of a response's driver.
pub enum Step {
    /// The frames the last engine event produced.
    Frames(Vec<Bytes>),
    /// The request's engine stream reported a migration that the driver
    /// performs before the next step.
    Migrate,
    /// The response ended; no later frame follows.
    Ended,
    /// The response's whole document, for a response whose head is held: the connection
    /// writes its status and headers in place of the held head, then its body; this step is the
    /// body's last. A response whose head is written reports a failure as frames inside the
    /// stream, where the status is already stated.
    Document(Document),
}

/// A response body produced from one request's engine events, freezable at an
/// event boundary.
pub trait Session: Send + 'static {
    /// Advances to the next boundary.
    ///
    /// Returns the frames one engine event produced, that the request
    /// migrated, or that the response ended. Returns `Pending` while it waits
    /// for the engine, having registered `cx`'s waker.
    fn poll_step(&mut self, cx: &mut Context<'_>) -> Poll<Step>;

    /// Performs the migration `poll_step` reported.
    ///
    /// The driver never cancels this future: a paused handoff waits until the
    /// request's engine stream is whole again.
    fn migrate(&mut self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>>;

    /// Freezes at the boundary just reached and reports the state the next image
    /// continues from; `None` when this response cannot be passed on, for
    /// example because its request cannot migrate.
    fn freeze(&mut self) -> Option<Application>;

    /// Ends the response because the client is gone or it failed: cancel the
    /// request on the engine.
    fn abort(&mut self);

    /// Ends this process's part in the response because the next image took it
    /// over: stop reading the request's engine events and give the stream up,
    /// so the engine's next consumer takes it over where this one stopped.
    /// Never cancels the request.
    fn detach(&mut self);

    /// The trace id of the response's request, which the spans of its sending name; `None` for
    /// a response whose request is traced nowhere.
    fn trace(&self) -> Option<u64> {
        None
    }
}

/// How a response's head goes out relative to its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opening {
    /// The head waits for the body's first output: one document, whose
    /// status is its result.
    Held,
    /// The head goes out at once; `keep_alive` writes a server-sent-event
    /// comment while the body waits for its engine.
    Streamed {
        /// Whether to keep the connection alive with SSE comments.
        keep_alive: bool,
    },
}
