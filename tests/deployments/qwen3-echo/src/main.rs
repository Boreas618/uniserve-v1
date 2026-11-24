//! A deployment of the dense Qwen3 model with two endpoints of its own:
//!
//! - `POST /v1/echo` takes a prompt as plain text and responds with the model's greedy
//!   completion of it as plain text, streamed as it generates and ended by a newline;
//! - `POST /v1/chat/completions` covers the built-in chat endpoint: it is the built-in one
//!   (`openai::ChatCompletions`), with every request decoded greedily whatever its sampling
//!   fields state.

use evoserve::handler::{Failure, Handler, Output, http};
use evoserve::processor::Messages;
use evoserve::request::{Generate, Prompt, Request, SamplingParams, TokenBound};
use openai::ChatCompletions;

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
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let prompt = match std::str::from_utf8(http.body()) {
            Ok(prompt) => prompt,
            Err(error) => {
                return Ok(Some((
                    consumed,
                    Request::reply(
                        refused(400, &format!("the prompt is not UTF-8: {error}")).to_http1_bytes(),
                    ),
                )));
            }
        };
        if prompt.is_empty() {
            return Ok(Some((
                consumed,
                Request::reply(refused(400, "the request states no prompt").to_http1_bytes()),
            )));
        }

        // One user message, answered greedily without the model's reasoning: a generation in
        // the base's own terms, which the model's processor renders and the base computes.
        let conversation = serde_json::json!({
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let params = SamplingParams {
            max_tokens: TokenBound::Stated(MAX_TOKENS),
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let generate = Generate::new(
            vec![Prompt::Chat(Messages::new(
                conversation.to_string().into_bytes(),
            ))],
            params,
        );
        Ok(Some((consumed, Request::generate(generate).streamed())))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> evoserve::handler::Response {
        if let Some(evoserve::request::Action::Reply(bytes)) = request.action() {
            return evoserve::handler::Response::finished(bytes.clone());
        }
        // The head, before any output.
        if outputs.is_empty() {
            return evoserve::handler::Response::more(
                http::Response::new(200)
                    .header("content-type", "text/plain")
                    .to_http1_stream_head(),
            );
        }

        // The text each step adds; the end of generation ends the line, and the request's end
        // the response.
        let mut body = Vec::new();
        let mut done = false;
        for output in outputs {
            match output {
                Output::Text(text) => body.extend_from_slice(text.as_bytes()),
                Output::Finished { .. } => body.push(b'\n'),
                Output::Done(_) => done = true,
                Output::Failed(Failure { message, .. }) => {
                    body.extend_from_slice(format!("\nfailed: {message}\n").as_bytes());
                    done = true;
                }
                _ => {}
            }
        }
        let mut wire = http::encode_chunk(&body);
        if done {
            wire.extend_from_slice(http::FINAL_CHUNK);
        }
        if done {
            evoserve::handler::Response::finished(wire)
        } else {
            evoserve::handler::Response::more(wire)
        }
    }
}

/// The built-in chat endpoint, with every request decoded greedily.
struct Greedy;

impl Handler for Greedy {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, http)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        // A body that is not a JSON object goes to the built-in endpoint as it came, which
        // refuses it.
        let request = match serde_json::from_slice::<serde_json::Value>(http.body()) {
            Ok(serde_json::Value::Object(mut body)) => {
                body.insert("temperature".to_owned(), serde_json::json!(0));
                body.remove("top_p");
                body.remove("top_k");

                let greedy = http::Request::new(
                    http.method(),
                    http.path(),
                    http.headers().to_vec(),
                    serde_json::Value::Object(body).to_string().into_bytes(),
                );
                match ChatCompletions.accept_http(&greedy) {
                    Ok(req) => req,
                    Err(resp) => Request::reply(resp.to_http1_bytes()),
                }
            }
            _ => match ChatCompletions.accept_http(&http) {
                Ok(req) => req,
                Err(resp) => Request::reply(resp.to_http1_bytes()),
            },
        };
        Ok(Some((consumed, request)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> evoserve::handler::Response {
        ChatCompletions.respond(request, outputs)
    }
}

fn main() {
    qwen3::register();
    evoserve::register::handler("/v1/echo", Echo);
    // At the built-in chat endpoint's own path: the deployment's registration covers it.
    evoserve::register::handler("/v1/chat/completions", Greedy);
}
