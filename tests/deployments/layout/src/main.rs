//! A deployment whose `layout` controller measures and switches between `(TP=2, DP=1)` and
//! `(TP=1, DP=2)` across two running-request concurrency ranges (`< 4` and `>= 4`).
//!
//! Because `controllers::layout` reads and modifies `tensor_parallel_size` and
//! `data_parallel_size`, this deployment describes its parallel topology with those two options.
//! Soft state persists across epoch updates, engine faults, and daemon restarts through
//! `hlse::Checkpointable`, and every measured `(layout, range)` throughput is published as the
//! `hlse_layout_tokens_per_second` gauge metric.

use hlse::time::secs;

fn main() {
    controllers::layout::register(controllers::layout::Bounds {
        layouts: vec![(2, 1), (1, 2)],
        running: vec![4.0],
        window: secs(5),
        margin: 0.05,
        samples: 1,
        weight: 0.5,
    });
}
