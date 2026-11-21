//! OpenAI's error document, `{"error": {"message", "type", "param", "code"}}`.

use serde_json::json;
use evoserve::handler::{Failure, http};

/// The document a failure responds with, and its status.
pub fn failure(failure: &Failure) -> http::Response {
    http::Response::new(failure.status)
        .header("content-type", "application/json")
        .body(document(failure))
}

/// The error document of `failure`, as bytes. Its `type` is the category of its status, as
/// OpenAI's documents name them.
pub(crate) fn document(failure: &Failure) -> Vec<u8> {
    let kind = match failure.status {
        409 => "conflict_error",
        500 => "server_error",
        503 => "service_unavailable_error",
        504 => "timeout",
        _ => "invalid_request_error",
    };
    let document = json!({
        "error": {
            "message": failure.message,
            "type": kind,
            "param": failure.param,
            "code": failure.code,
        }
    });

    document.to_string().into_bytes()
}

/// The failure of status `status` and code `code` that states `message`.
pub(crate) fn refusal(status: u16, code: &str, message: impl Into<String>) -> Failure {
    Failure {
        status,
        code: code.to_owned(),
        message: message.into(),
        param: None,
    }
}
