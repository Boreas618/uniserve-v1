//! OpenAI-compatible error categories, HTTP response conversion, and request identity/trace
//! extensions.
//!
//! [`ApiError`] is the error vocabulary of the OpenAI surface, as vLLM's
//! Rust frontend defines it. Each variant fixes an HTTP status
//! ([`ApiError::status_code`]) and an OpenAI error body with a stable `type`
//! and `code` ([`ApiError::to_error_response`]). The derived constructors
//! (`ApiError::invalid_request`, ...) and macros (`invalid_request!`,
//! `bail_server_error!`, ...) build each variant; serving failures convert
//! through `From<ServeError>` and engine admission rejections through
//! [`ApiError::rejected`].

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use scheduling::processing::video::InputError;
use thiserror_ext::{Construct, Macro};

use crate::api::body::Document;
use crate::api::input::{ServeError, TokenizeError};
use crate::api::output::OutputError;
use crate::api::output::video::VideoStreamError;
use crate::api::protocol::{ErrorDetail, ErrorResponse};

/// The request's base ID, which the HTTP layer resolves and inserts into the
/// request extensions before a route handler runs.
///
/// A handler states it in its responses (`chatcmpl-`, by the built-in chat endpoint), a video
/// route prefixes it (`vid-`), and the base names the request by it in logs. As in vLLM, the ID
/// need not be unique: the engine identifies each request by its own identifier.
#[derive(Clone, Debug)]
pub struct RequestId(pub String);

/// The request's trace id, which the HTTP layer gives every request it receives and inserts into
/// the request extensions beside its [`RequestId`]: the id every span of the request names,
/// in this daemon and in the engine and Storage Server that serve it (`docs/profiling.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trace(pub u64);

/// Rejects a request whose model name is not the served model name.
///
/// `model` is the resolved model name the caller extracted from its own
/// request shape. The comparison is exact, and a mismatch is reported as
/// [`ApiError::ModelNotFound`] (HTTP 404).
pub fn check_model_served(model: &str, served_model_name: &str) -> Result<()> {
    if model != served_model_name {
        return Err(ApiError::model_not_found(model));
    }
    Ok(())
}

/// Error categories of the OpenAI-compatible API.
#[derive(Debug, Clone, PartialEq, Eq, Construct, Macro)]
#[thiserror_ext(macro(vis = pub, path = "crate::api::openai"))]
pub enum ApiError {
    /// The request is valid JSON but asks for unsupported or invalid
    /// behavior.
    InvalidRequest {
        /// Human-readable validation failure.
        message: String,
        /// The request parameter at fault, when one is, as its path in the request
        /// (`input_references[2]`).
        param: Option<String>,
    },
    /// The request body could not be parsed as the endpoint's JSON schema.
    JsonParseError {
        /// Parser failure message.
        message: String,
    },
    /// The request carries no valid API key.
    Unauthorized,
    /// The requested model name does not match the served model.
    ModelNotFound {
        /// Requested model name.
        model: String,
    },
    /// The request names a resource that does not exist, such as an unknown
    /// or expired video job.
    NotFound {
        /// Stable machine-readable error code, such as `video_not_found`.
        code: &'static str,
        /// Human-readable description.
        message: String,
    },
    /// A valid call conflicts with the current runtime state, for example a
    /// request for the content of a video job that has none (queued,
    /// running, or failed).
    Conflict {
        /// Human-readable conflict description.
        message: String,
    },
    /// The request body has a content type the endpoint does not take.
    UnsupportedMediaType {
        /// The content types the endpoint takes.
        message: String,
    },
    /// The server could not produce a result, for example because an
    /// internal invariant, the engine, or output processing failed, or
    /// because generation ended without a usable output.
    ServerError {
        /// Human-readable internal failure.
        message: String,
    },
    /// The server cannot take the request now, but the same request may
    /// succeed later: the engine's waiting queue or the server's in-flight
    /// limit is full.
    ServiceUnavailable {
        /// Stable machine-readable error code, such as `server_overloaded`.
        code: &'static str,
        /// Human-readable admission failure.
        message: String,
    },
    /// The server did not respond within its request timeout.
    Timeout {
        /// Human-readable description of the expired timeout.
        message: String,
    },
}

/// Result type of the OpenAI-compatible API.
pub type Result<T> = std::result::Result<T, ApiError>;

impl ApiError {
    /// Maps an engine admission rejection to its caller-facing category.
    pub fn rejected(kind: proto::request::RejectionKind, message: impl Into<String>) -> Self {
        match kind {
            proto::request::RejectionKind::Invalid => Self::invalid_request(message, None),
            proto::request::RejectionKind::Overloaded => {
                Self::service_unavailable("server_overloaded", message)
            }
        }
    }

    /// Returns the HTTP status associated with this error category.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidRequest { .. } | Self::JsonParseError { .. } => StatusCode::BAD_REQUEST,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::ModelNotFound { .. } | Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::UnsupportedMediaType { .. } => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::ServerError { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::ServiceUnavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Timeout { .. } => StatusCode::GATEWAY_TIMEOUT,
        }
    }

    /// Returns the stable machine-readable `code` of this error, as the error
    /// body reports it.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidRequest { .. } => "invalid_request_error",
            Self::JsonParseError { .. } => "json_parse_error",
            Self::Unauthorized => "invalid_api_key",
            Self::ModelNotFound { .. } => "model_not_found",
            Self::NotFound { code, .. } | Self::ServiceUnavailable { code, .. } => code,
            Self::Conflict { .. } => "runtime_state_conflict",
            Self::UnsupportedMediaType { .. } => "unsupported_media_type",
            Self::ServerError { .. } => "server_error",
            Self::Timeout { .. } => "request_timeout",
        }
    }

    /// Converts this error into the standard OpenAI-compatible JSON error
    /// payload, whose `code` is [`ApiError::code`].
    pub fn to_error_response(&self) -> ErrorResponse {
        let (message, error_type, param) = match self {
            Self::InvalidRequest { message, param } => {
                (message.clone(), "invalid_request_error", param.clone())
            }
            Self::Unauthorized => (
                "Missing or invalid API key. Provide `Authorization: Bearer <key>`.".to_owned(),
                "invalid_request_error",
                None,
            ),
            Self::ModelNotFound { model } => (
                format!("The model `{model}` does not exist."),
                "invalid_request_error",
                Some("model".to_owned()),
            ),
            Self::JsonParseError { message }
            | Self::NotFound { message, .. }
            | Self::UnsupportedMediaType { message } => {
                (message.clone(), "invalid_request_error", None)
            }
            Self::Conflict { message } => (message.clone(), "conflict_error", None),
            Self::ServerError { message } => (message.clone(), "server_error", None),
            Self::ServiceUnavailable { message, .. } => {
                (message.clone(), "service_unavailable_error", None)
            }
            Self::Timeout { message } => (message.clone(), "timeout", None),
        };

        ErrorResponse {
            error: ErrorDetail {
                message,
                error_type: error_type.to_string(),
                param,
                code: Some(self.code().to_string()),
            },
        }
    }

    /// The whole response document this error produces: its status and the API's JSON error body.
    pub fn to_document(&self) -> Document {
        #[expect(
            clippy::expect_used,
            reason = "an error response is a structure of strings, which always serializes"
        )]
        let body = serde_json::to_vec(&self.to_error_response()).expect("an error document");

        Document {
            status: self.status_code(),
            headers: vec![(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            body: vec![Bytes::from(body)],
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = self.to_error_response();
        if status == StatusCode::INTERNAL_SERVER_ERROR {
            tracing::error!(message = %body.error.message, "a request failed with a server error");
        }
        (status, Json(body)).into_response()
    }
}

impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        Self::json_parse_error(rejection.body_text())
    }
}

impl From<ServeError> for ApiError {
    fn from(error: ServeError) -> Self {
        match error {
            error @ ServeError::UnsupportedFeature { .. } => {
                Self::invalid_request(error.to_string(), None)
            }
            ServeError::ImageInput { ref source, .. } => {
                Self::invalid_request(format!("{error}: {source}"), None)
            }
            ServeError::Tokenize {
                source: TokenizeError::InvalidParameter { param, message },
                ..
            } => Self::invalid_request(message, param.map(str::to_owned)),
            ServeError::Tokenize {
                source:
                    TokenizeError::Render(scheduling::processing::Refusal {
                        param: Some(param),
                        message,
                    }),
                ..
            } => Self::invalid_request(message, Some(param)),
            ServeError::Tokenize { ref source, .. } => {
                Self::invalid_request(format!("{error}: {source}"), None)
            }
            ServeError::Video(error) => match &error {
                InputError::Invalid { param, .. } => {
                    Self::invalid_request(error.to_string(), Some(param.clone()))
                }
                InputError::Capacity { param, .. } => Self::invalid_request(
                    format!("{error}; serve with a larger video_config.max_condition_rows"),
                    Some(param.clone()),
                ),
                InputError::Internal(message) => {
                    Self::server_error(format!("video request processing failed: {message}"))
                }
            },
            ServeError::Submit(source) => {
                Self::server_error(format!("engine runtime error: {source}"))
            }
            ServeError::Processing(source) => {
                Self::server_error(format!("request processing failed: {source}"))
            }
        }
    }
}

impl From<OutputError> for ApiError {
    fn from(error: OutputError) -> Self {
        Self::server_error(format!("output processing error: {}", error.source))
    }
}

impl From<VideoStreamError> for ApiError {
    fn from(error: VideoStreamError) -> Self {
        match error {
            VideoStreamError::Rejected { kind, message } => Self::rejected(kind, message),
            error => Self::server_error(error.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::request::RejectionKind;

    #[test]
    fn an_overloaded_engine_is_retryable_and_an_invalid_request_is_not() {
        let overloaded =
            ApiError::rejected(RejectionKind::Overloaded, "queue full").into_response();
        assert_eq!(overloaded.status(), StatusCode::SERVICE_UNAVAILABLE);

        let invalid = ApiError::rejected(RejectionKind::Invalid, "unsupported");
        assert_eq!(invalid.status_code(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn a_tokenize_rejection_reports_its_cause() {
        let cause = "video duration must be finite, positive, and at most 15 seconds";
        let error = ApiError::from(ServeError::Tokenize {
            request_id: String::from("vid-1"),
            source: crate::api::input::TokenizeError::Invalid(cause.to_string()),
        });

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        let message = error.to_error_response().error.message;
        assert!(message.contains("vid-1"), "{message}");
        assert!(message.contains(cause), "{message}");
    }

    #[test]
    fn video_rejections_map_to_openai_categories() {
        let rejected = ApiError::from(ServeError::from(InputError::invalid(
            "input_references[2]",
            "is not an image",
        )));
        assert_eq!(
            rejected,
            ApiError::invalid_request(
                "input_references[2]: is not an image",
                Some("input_references[2]".to_owned())
            )
        );

        let rejected = ApiError::from(ServeError::from(InputError::invalid(
            "size",
            "is not served",
        )));
        assert_eq!(
            rejected,
            ApiError::invalid_request("size: is not served", Some("size".to_owned()))
        );

        let failed = ApiError::from(ServeError::from(InputError::Internal(
            "the media probe failed".to_owned(),
        )));
        assert_eq!(failed.code(), "server_error");
    }

    #[test]
    fn an_image_input_rejection_reports_the_image_and_its_cause() {
        let error = ApiError::from(ServeError::ImageInput {
            request_id: String::from("chat-1"),
            index: 1,
            source: crate::api::input::media::MediaError::Status { status: 404 },
        });

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        let message = error.to_error_response().error.message;
        assert_eq!(
            message,
            "request `chat-1` has an invalid input image 2: the URL returned HTTP status 404"
        );
    }
}
