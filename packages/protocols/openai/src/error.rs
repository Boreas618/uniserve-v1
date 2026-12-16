//! OpenAI's error document, `{"error": {"message", "type", "param", "code"}}`.

use hlse::handler::{Failure, http};
use serde_json::json;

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
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        405 => "method_not_allowed_error",
        409 => "conflict_error",
        413 => "request_too_large_error",
        429 => "rate_limit_error",
        503 => "service_unavailable_error",
        504 => "timeout",
        status if status >= 500 => "server_error",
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

/// The `405 method_not_allowed` refusal for a method `http`'s path does not serve.
pub(crate) fn method_not_allowed(http: &http::Request) -> http::Response {
    failure(&refusal(
        405,
        "method_not_allowed",
        format!("{} {} is not served", http.method(), http.path()),
    ))
}
