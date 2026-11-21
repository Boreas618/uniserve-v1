//! `GET /v1/models`: the names a request may name the served model by.

use serde_json::json;
use evoserve::handler::{Handler, Output, http, models};
use evoserve::request::Request;
use evoserve::time::Instant;

use crate::error::{failure, refusal};

/// The model listing: the served model, and every LoRA adapter its workers hold, as OpenAI's
/// `list models` states them. A deployment serves one model, which a request names by the
/// served model name for the base model alone and by an adapter's name for the model with
/// that adapter, as vLLM lists them.
pub struct Models;

impl Models {
    /// Builds the HTTP response for `GET /v1/models`.
    pub fn accept_http(&self, http: &http::Request) -> http::Response {
        if http.method() != "GET" {
            return failure(&refusal(
                405,
                "method_not_allowed",
                format!("{} {} is not served", http.method(), http.path()),
            ));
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
                    "owned_by": "evoserve",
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
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        Ok(Some((
            consumed,
            Request::reply(self.accept_http(&http).to_http1_bytes()),
        )))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> evoserve::handler::Response {
        match request.action() {
            Some(evoserve::request::Action::Reply(bytes)) => {
                evoserve::handler::Response::finished(bytes.clone())
            }
            _ => evoserve::handler::Response::finished(Vec::new()),
        }
    }
}
