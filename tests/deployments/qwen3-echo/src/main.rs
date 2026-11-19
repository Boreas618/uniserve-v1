//! A deployment of the dense Qwen3 model with two endpoints of its own:
//!
//! - `POST /v1/echo` takes a prompt as plain text and responds with the model's greedy
//!   completion of it as plain text, streamed as it generates and ended by a newline;
//! - `POST /v1/chat/completions` covers the built-in chat endpoint: it is the built-in one
//!   (`openai::ChatCompletions`), with every request decoded greedily whatever its sampling
//!   fields state.

use openai::ChatCompletions;
use uniserve::handler::{Failure, Handler, Output, http};
use uniserve::request::Request;

/// The model name the endpoint's requests state, the deployment's `served_model_name`.
const MODEL: &str = "qwen3-handler";

/// The tokens a completion generates at most.
const MAX_TOKENS: u32 = 32;

/// The endpoint: a plain-text prompt in, its greedy completion out.
struct Echo;

/// A plain-text refusal of status `status`.
fn refused(status: u16, message: &str) -> http::Response {
    http::Response::new(status)
        .header("content-type", "text/plain")
        .body(message.as_bytes().to_vec())
}

impl Handler for Echo {
    fn accept(&self, http: &http::Request) -> Result<Request, http::Response> {
        let prompt = std::str::from_utf8(http.body())
            .map_err(|error| refused(400, &format!("the prompt is not UTF-8: {error}")))?;
        if prompt.is_empty() {
            return Err(refused(400, "the request states no prompt"));
        }

        // One user message, answered greedily without the model's reasoning.
        let body = serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        Ok(Request::chat(body.to_string().into_bytes()).streamed())
    }

    fn respond(&self, _request: &Request, outputs: &[Output]) -> http::Response {
        // The head, before any output.
        if outputs.is_empty() {
            return http::Response::new(200).header("content-type", "text/plain");
        }

        // The text each step adds; the end of generation ends the line.
        let mut body = Vec::new();
        for output in outputs {
            match output {
                Output::Text(text) => body.extend_from_slice(text.as_bytes()),
                Output::Finished { .. } => body.push(b'\n'),
                Output::Failed(Failure { message, .. }) => {
                    body.extend_from_slice(format!("\nfailed: {message}\n").as_bytes());
                }
                _ => {}
            }
        }
        http::Response::new(200).body(body)
    }
}

/// The built-in chat endpoint, with every request decoded greedily.
struct Greedy;

impl Handler for Greedy {
    fn accept(&self, http: &http::Request) -> Result<Request, http::Response> {
        // A body that is not a JSON object goes to the built-in endpoint as it came, which
        // refuses it.
        let Ok(serde_json::Value::Object(mut body)) = serde_json::from_slice(http.body()) else {
            return ChatCompletions.accept(http);
        };
        body.insert("temperature".to_owned(), serde_json::json!(0));
        body.remove("top_p");
        body.remove("top_k");

        let greedy = http::Request::new(
            http.method(),
            http.path(),
            http.headers().to_vec(),
            serde_json::Value::Object(body).to_string().into_bytes(),
        );
        ChatCompletions.accept(&greedy)
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> http::Response {
        ChatCompletions.respond(request, outputs)
    }
}

fn main() {
    qwen3::register();
    uniserve::register::handler("/v1/echo", Echo);
    // At the built-in chat endpoint's own path: the deployment's registration covers it.
    uniserve::register::handler("/v1/chat/completions", Greedy);
}
