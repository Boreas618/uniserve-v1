//! A deployment whose schedule is the package `shortest-first`: it admits waiting requests shortest
//! pending first.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::shortest_first::register();
}
