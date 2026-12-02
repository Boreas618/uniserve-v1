//! CPU cost of one span record on this host: a clock read and the record's stores.
//!
//! Writes a million `begin` records from one thread seven times and prints the median, minimum
//! and maximum cost of one record, beside the cost of the clock read alone (`span::now`), in
//! nanoseconds. Run with `cargo bench -p service --bench span`.

// The benchmark times the records with the host's clock.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::time::Instant;

use service::span::{Stage, begin, now};

/// Records of one timed run.
const RECORDS: u64 = 1_000_000;

/// Timed runs, of which the median is reported.
const RUNS: usize = 7;

fn main() {
    // The thread's ring is claimed before the measurement.
    begin(Stage::Launch, 0);

    let mut costs = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let started = Instant::now();
        for id in 0..RECORDS {
            begin(Stage::Launch, id);
        }
        costs.push(started.elapsed().as_nanos() as f64 / RECORDS as f64);
    }
    costs.sort_by(f64::total_cmp);

    let clock = {
        let started = Instant::now();
        let mut sum = 0u64;
        for _ in 0..RECORDS {
            sum = sum.wrapping_add(now());
        }
        std::hint::black_box(sum);
        started.elapsed().as_nanos() as f64 / RECORDS as f64
    };

    println!(
        "one record: median {:.1} ns (min {:.1}, max {:.1}); the clock read alone {clock:.1} ns",
        costs[costs.len() / 2],
        costs[0],
        costs[costs.len() - 1]
    );
}
