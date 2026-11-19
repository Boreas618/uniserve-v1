//! `GET /v1/models`: the names a request may name the served model by.

use serde_json::json;
use uniserve::handler::{Handler, Output, http, models};
use uniserve::request::Request;
use uniserve::time::Instant;

use crate::error::{failure, refusal};

/// The model listing: the served model, and every LoRA adapter its workers hold, as OpenAI's
/// `list models` states them. A deployment serves one model, which a request names by the
/// served model name for the base model alone and by an adapter's name for the model with
/// that adapter, as vLLM lists them.
pub struct Models;

impl Handler for Models {
    fn accept(&self, http: &http::Request) -> Result<Request, http::Response> {
        if http.method() != "GET" {
            return Err(failure(&refusal(
                405,
                "method_not_allowed",
                format!("{} {} is not served", http.method(), http.path()),
            )));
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
                    "owned_by": "uniserve",
                })
            })
            .collect();
        let listing = json!({ "object": "list", "data": data });

        Err(http::Response::new(200)
            .header("content-type", "application/json")
            .body(listing.to_string().into_bytes()))
    }

    fn respond(&self, _request: &Request, _outputs: &[Output]) -> http::Response {
        // The listing computes nothing, so nothing is responded to later.
        http::Response::new(200)
    }
}
