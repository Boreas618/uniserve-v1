//! A deployment whose schedule is the package `priority`: it serves requests by priority, then
//! least service.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::priority::register();
}
