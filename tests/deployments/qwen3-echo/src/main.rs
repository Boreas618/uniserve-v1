//! A deployment of the dense Qwen3 model with an endpoint of its own: `POST /v1/echo` takes a
//! prompt as plain text and responds with the model's greedy completion of it as plain text,
//! streamed as it generates and ended by a newline.

use uniserve::handler::{Completion, Handler, http};
use uniserve::request::Request;
use uniserve::{Error, Result};

/// The model name the endpoint's requests state, the deployment's `served_model_name`.
const MODEL: &str = "qwen3-handler";

/// The tokens a completion generates at most.
const MAX_TOKENS: u32 = 32;

/// The endpoint: a plain-text prompt in, its greedy completion out.
struct Echo;

/// `text` as the contents of a JSON string.
fn escaped(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            control if control < ' ' => escaped.push_str(&format!("\\u{:04x}", control as u32)),
            other => escaped.push(other),
        }
    }
    escaped
}

impl Handler for Echo {
    fn accept(&self, http: &http::Request) -> Result<Request> {
        let prompt = std::str::from_utf8(http.body())
            .map_err(|error| Error::new(format!("the prompt is not UTF-8: {error}")))?;
        if prompt.is_empty() {
            return Err(Error::new("the request states no prompt"));
        }

        // One user message, answered greedily without the model's reasoning.
        let body = format!(
            "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\
             \"max_tokens\":{MAX_TOKENS},\"temperature\":0,\
             \"chat_template_kwargs\":{{\"enable_thinking\":false}}}}",
            escaped(prompt)
        );
        Ok(Request::chat(body.into_bytes()))
    }

    fn respond(&self, _request: &Request, completion: &Completion) -> Vec<u8> {
        // The text so far; the end of generation ends the line.
        let mut body = completion.text().as_bytes().to_vec();
        if completion.finished() {
            body.push(b'\n');
        }
        body
    }
}

fn main() {
    qwen3::register();
    uniserve::register::handler("/v1/echo", Echo);
}
