//! A deployment whose schedule is the package `speculation`: it verifies the drafts likely to
//! survive.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    // A draft is verified when it survives with probability one half or more.
    schedules::speculation::register(0.5);
}
