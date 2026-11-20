//! The deployment's packages: the schedule `pd-schedule` following the latencies, the controller `chunk`.

use std::time::Duration;

fn main() {
    pd_schedule::register(
        pd_schedule::Targets {
            ttft: Duration::from_secs(2),
            tpot: Duration::from_millis(50),
            keep: 0.6,
        },
        None,
    );
    chunk::register(chunk::Bounds {
        tpot: Duration::from_millis(50),
        ttft: Duration::from_secs(2),
        low: 1024,
        high: 8192,
    });
}
