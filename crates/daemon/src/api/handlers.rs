//! The API paths the deployment's module registers a handler at (`uniserve::handler::Handler`,
//! `specs/design.md` §4.2, §4.3 steps 1 and 5).
//!
//! The base keeps the connection and HTTP: a request to a path no built-in endpoint serves is
//! handed, as its path and body, to the handler the module registers at the most specific path
//! covering it. `accept` returns the new request as a chat completion request; the base parses
//! it, processes and records it as it does a chat request, and computes it. While the request
//! generates, `respond` is called with the text generated so far and whether generation ended,
//! and returns the response body so far: the base streams what each call added to the previous
//! one. A path no handler covers is not found.

use std::sync::Arc;

use axum::Extension;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use uniserve::handler::Completion;

use crate::api::openai::{ApiError, RequestId, Trace};
use crate::api::output::RequestOutput;
use crate::api::processing::Processors;
use crate::api::protocol::ChatCompletionRequest;
use crate::http::state::AppState;

/// Serves a request to a path a handler of the deployment's module covers.
pub(crate) async fn serve(
    State(app): State<Arc<AppState>>,
    Extension(RequestId(base_id)): Extension<RequestId>,
    Extension(Trace(trace)): Extension<Trace>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> Response {
    // The request's receipt ends with its body read, as a built-in route's does.
    service::span::end(service::span::Stage::Receive, trace);

    let path = uri.path().to_owned();
    let processors = Arc::clone(app.leader.processor().processors());
    if method != Method::POST || !processors.handles(&path) {
        return ApiError::not_found(
            "route_not_found",
            format!("no route serves {method} {path}"),
        )
        .into_response();
    }

    // The handler's calls run in the module's instance, one at a time, off the runtime's
    // threads.
    let http = uniserve::handler::http::Request::new(path.clone(), body.to_vec());
    let accepting = Arc::clone(&processors);
    let handled = path.clone();
    let accepted = tokio::task::spawn_blocking(move || accepting.accept(&handled, &http)).await;
    let request = match accepted {
        Ok(Ok(request)) => request,
        Ok(Err(error)) => {
            return ApiError::InvalidRequest {
                message: error.to_string(),
                param: None,
            }
            .into_response();
        }
        Err(error) => {
            return ApiError::ServerError {
                message: format!("the handler of {path} did not return: {error}"),
            }
            .into_response();
        }
    };

    let Some(stated) = request.body() else {
        return ApiError::ServerError {
            message: format!(
                "the handler of {path} returned a request that states no chat request"
            ),
        }
        .into_response();
    };
    let chat: ChatCompletionRequest = match serde_json::from_slice(stated) {
        Ok(chat) => chat,
        Err(error) => {
            return ApiError::InvalidRequest {
                message: format!(
                    "the handler of {path} stated a chat request that does not parse: {error}"
                ),
                param: None,
            }
            .into_response();
        }
    };

    let request_id = format!("handled-{base_id}");
    let (events, output) = match app.leader.generate(request_id, chat, None, trace).await {
        Ok(generation) => generation,
        Err(error) => return error.into_response(),
    };

    let stream = responses(processors, path, request, events, output);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// What the handler at `path` responds for `request` while it generates: each change of the
/// text, and its end, is a call of `respond`, and each call yields the bytes it added to the
/// previous one's. A response that takes back bytes it wrote ends with an error.
fn responses(
    processors: Arc<Processors>,
    path: String,
    request: uniserve::request::Request,
    events: Box<dyn crate::api::events::Events>,
    output: crate::api::output::OutputProcessor,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> + Send {
    /// One handled response while it streams.
    struct Streaming {
        processors: Arc<Processors>,
        path: String,
        request: uniserve::request::Request,
        events: Box<dyn crate::api::events::Events>,
        output: crate::api::output::OutputProcessor,
        /// The text generated so far.
        text: String,
        /// The body written so far.
        written: Vec<u8>,
        /// Whether the response ended, by its request's end or a failure.
        ended: bool,
    }

    impl Streaming {
        /// The next bytes of the body; `None` once it ended.
        async fn next(&mut self) -> Option<Result<Bytes, String>> {
            while !self.ended {
                let event = self.events.recv().await?;
                let outputs = match self.output.push(event, &mut *self.events) {
                    Ok(outputs) => outputs,
                    Err(error) => return Some(Err(error.to_string())),
                };

                let mut changed = false;
                for output in outputs {
                    match output {
                        RequestOutput::TextDelta { text } => {
                            self.text.push_str(&text);
                            changed = true;
                        }
                        RequestOutput::Finished { .. } => {
                            self.ended = true;
                            changed = true;
                        }
                        _ => {}
                    }
                }
                if !changed {
                    continue;
                }

                let completion = Completion::new(self.text.clone(), self.ended);
                let body = match self
                    .processors
                    .respond(&self.path, &self.request, &completion)
                {
                    Ok(body) => body,
                    Err(error) => return Some(Err(error.to_string())),
                };
                if !body.starts_with(&self.written) {
                    return Some(Err(format!(
                        "the handler of {} took back bytes of its response",
                        self.path
                    )));
                }
                let added = Bytes::copy_from_slice(&body[self.written.len()..]);
                self.written = body;
                return Some(Ok(added));
            }
            None
        }
    }

    let streaming = Streaming {
        processors,
        path,
        request,
        events,
        output,
        text: String::new(),
        written: Vec::new(),
        ended: false,
    };

    futures::stream::unfold(streaming, |mut streaming| async move {
        match streaming.next().await? {
            Ok(bytes) => Some((Ok(bytes), streaming)),
            Err(message) => {
                // A failed response ends: the client sees the body cut with an error.
                streaming.ended = true;
                Some((Err(std::io::Error::other(message)), streaming))
            }
        }
    })
}
