//! `GET /v1/models`: the names a request may name the served model by.

use hlse::handler::{Handler, Output, http, models};
use hlse::request::Request;
use hlse::time::Instant;
use serde_json::json;

use crate::error::method_not_allowed;
use crate::response::{accept_reply_bytes, reply_only};

/// The model listing: the served model, and every LoRA adapter its workers hold, as OpenAI's
/// `list models` states them. A deployment serves one model, which a request names by the
/// served model name for the base model alone and by an adapter's name for the model with
/// that adapter, as vLLM lists them.
pub struct Models;

impl Models {
    /// Builds the HTTP response for `GET /v1/models`.
    pub fn accept_http(&self, http: &http::Request) -> http::Response {
        if http.method() != "GET" {
            return method_not_allowed(http);
        }

        // OpenAI clients expect `created` to be a Unix timestamp: the listing's own time.
        let created = Instant::now().as_nanos() / 1_000_000_000;
        let data: Vec<_> = models()
            .into_iter()
            .map(|id| {
                json!({
                    "id": id,
                    "object": "model",
                    "created": created,
                    "owned_by": "hlse",
                })
            })
            .collect();
        let listing = json!({ "object": "list", "data": data });

        http::Response::new(200)
            .header("content-type", "application/json")
            .body(listing.to_string().into_bytes())
    }
}

impl Handler for Models {
    fn declare(&self) -> hlse::handler::Declaration {
        crate::api_declaration()
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        accept_reply_bytes(bytes, |http| self.accept_http(http))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> hlse::handler::Response {
        reply_only(request)
    }
}
