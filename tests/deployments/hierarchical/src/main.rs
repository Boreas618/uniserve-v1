//! A deployment whose schedule is the package `hierarchical` by role: one schedule decides the
//! prefill groups (`shortest-first`, at `schedule/prefill`) and another the decode groups
//! (`arrival`, at `schedule/decode`).
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    schedules::hierarchical::register(schedules::hierarchical::Division::role(0.5));
    schedules::hierarchical::register_child(
        schedules::hierarchical::PREFILL,
        schedules::shortest_first::ShortestFirst,
    );
    schedules::hierarchical::register_child(
        schedules::hierarchical::DECODE,
        schedules::arrival::Arrival::default(),
    );
}
