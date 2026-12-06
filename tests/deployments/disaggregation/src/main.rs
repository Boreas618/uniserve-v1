//! A deployment whose schedule is the package `disaggregation`: it computes prompts and decodes on
//! separate groups.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::disaggregation::register();
}
