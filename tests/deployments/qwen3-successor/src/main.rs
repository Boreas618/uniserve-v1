//! The deployment an update replaces `deployment-qwen3` with: the dense Qwen3 model alone,
//! registered for checkpoints of `Qwen3ForCausalLM`. Its `main` differs from the first
//! deployment's, so it builds a module of its own, whose model an update opens beside the
//! serving one over the same weights and switches to at a step boundary.

use qwen3::Qwen3;
use hlse::prelude::*;

fn main() {
    register::model::register::<Qwen3>(qwen3::ARCHITECTURE);
}
