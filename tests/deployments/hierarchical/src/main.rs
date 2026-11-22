//! A deployment whose schedule is the package `hierarchical` by role: one schedule decides the
//! prefill groups (`shortest-first`, at `schedule/prefill`) and another the decode groups
//! (`arrival`, at `schedule/decode`).
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    hierarchical::register(hierarchical::Division::role());
    hierarchical::register_child(hierarchical::PREFILL, shortest_first::ShortestFirst);
    hierarchical::register_child(hierarchical::DECODE, arrival::Arrival::default());
}
