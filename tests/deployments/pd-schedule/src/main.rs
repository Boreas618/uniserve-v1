//! A deployment whose schedule is the package `pd-schedule` and whose controller is `chunk`, each
//! reading the deployment's latencies: the schedule its p99 time to first token and time per
//! output token every five seconds, publishing how many groups prefill as a gauge, and the
//! controller the same p99s every ten seconds.
//!
//! The time-to-first-token targets are out of reach of any request and the time-per-output-token
//! targets of none, so that every reading of an observed time to first token acts: the schedule
//! moves a group to prefill (within one and the groups less one), and the controller doubles the
//! prefill chunk, up to 1024 tokens and the step's token budget.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

use hlse::time::{Duration, secs};

fn main() {
    schedules::pd_schedule::register(
        schedules::pd_schedule::Targets {
            ttft: Duration::from_millis(1),
            tpot: secs(3600),
            keep: 1.0,
            period: secs(5),
            window: secs(10),
            balance_requests: 32,
            balance_factor: 1.5,
            initial_prefill_share: 0.5,
        },
        None,
    );
    controllers::chunk::register(controllers::chunk::Bounds {
        tpot: secs(3600),
        ttft: Duration::from_millis(1),
        low: 256,
        high: 1024,
    });
}
