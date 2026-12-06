//! A deployment whose schedule is the package `reclaim`: it gives up shared blocks before requests
//! in a shortage.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::reclaim::register();
}
