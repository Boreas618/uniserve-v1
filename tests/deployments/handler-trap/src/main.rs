//! A deployment whose chat endpoint traps: `accept` panics on bytes that name `trap`, and asks
//! for more bytes of every other request, which the built-in endpoint accepts at once. A complete
//! request accepted is therefore one the deployment's endpoint did not serve, which tells its
//! fallback to the built-in one apart from its serving.

use evoserve::handler::{Handler, Output, Response};
use evoserve::register;
use evoserve::request::Request;

/// The bytes on which the endpoint traps.
const TRAP: &[u8] = b"trap";

/// The chat endpoint that traps.
struct Trapping;

impl Handler for Trapping {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        if bytes.windows(TRAP.len()).any(|window| window == TRAP) {
            panic!("the chat endpoint traps on a request that names `trap`");
        }
        Ok(None)
    }

    fn respond(&self, _request: &Request, _outputs: &[Output]) -> Response {
        Response::finished(Vec::new())
    }
}

fn main() {
    register::handler("/v1/chat/completions", Trapping);
}
