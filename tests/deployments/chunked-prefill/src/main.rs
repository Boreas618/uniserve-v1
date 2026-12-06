//! A deployment whose schedule is the package `chunked-prefill`: it computes prompts a chunk a step
//! after the decodes.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::chunked_prefill::register();
}
