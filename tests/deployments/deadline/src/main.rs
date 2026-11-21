//! A deployment whose schedule is the package `deadline`: a waiting request of priority 1 is
//! rejected once its wait and its estimated prefill pass half a second, one of priority 2 once
//! they pass ten minutes, and a request of any other priority waits as the built-in schedule
//! serves it.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

use evoserve::time::Duration;

fn main() {
    deadline::register([
        (1, Duration::from_millis(500)),
        (2, Duration::from_secs(600)),
    ]);
}
