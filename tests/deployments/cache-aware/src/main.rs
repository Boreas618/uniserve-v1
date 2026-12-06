//! A deployment whose schedule is the package `cache-aware`: it routes each request to the group
//! that holds most of its prompt.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::cache_aware::register();
}
