//! A deployment whose schedule is the package `prefill-share`: it bounds prompts to a quarter of a
//! step's tokens.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    // Prompts take at most a quarter of a step's tokens.
    schedules::prefill_share::register(0.25);
}
