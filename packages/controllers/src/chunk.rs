//! A controller of the prefill chunk: halve it when time per output token misses its target,
//! double it when time to first token misses its own.
//!
//! Chunked prefill computes a long prompt a chunk a step, in the steps of the other requests'
//! decodes: a larger chunk shortens the time to first token (TTFT) and lengthens the time per
//! output token (TPOT) of the requests that decode in the same steps. Every period the controller
//! reads the deployment's p99 TPOT and TTFT over the last `window`, which the base's request
//! probes write (`inter_token_latency_seconds`, `time_to_first_token_seconds`):
//!
//! - while TPOT is over its target, the chunk halves, down to `low`;
//! - while TPOT is not and TTFT is, the chunk doubles, up to `high` and never past the step's
//!   token budget (`max_num_batched_tokens`);
//! - otherwise, and while nothing finished in the window (the p99 of no observation is not a
//!   number, which is over no target), the options stay.
//!
//! The base applies what `tune` returns as an update whose revision names the controller; the
//! chunk is read at each scheduler's next step.

use hlse::controller::Controller;
use hlse::options::Options;
use hlse::register;
use hlse::stats::stats;
use hlse::time::Duration;

use crate::MIN_OBSERVATION_BUCKET;

/// The series of each write of a request's tokens after its first since the write before it,
/// in seconds.
pub const TPOT: &str = "inter_token_latency_seconds";

/// The series of each request's time to first token, in seconds.
pub const TTFT: &str = "time_to_first_token_seconds";

/// The targets and the range of the chunk: the controller's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// The p99 time per output token target.
    pub tpot: Duration,
    /// The p99 time to first token target.
    pub ttft: Duration,
    /// The smallest chunk, in tokens.
    pub low: u32,
    /// The largest chunk, in tokens.
    pub high: u32,
}

/// The controller; its bounds and observation period are all its state.
pub struct Chunk {
    bounds: Bounds,
    period: Duration,
}

impl Chunk {
    /// The controller of `bounds`, observing over a window derived from the TTFT target (at least
    /// one observation bucket).
    pub fn new(bounds: Bounds) -> Self {
        let period = bounds.ttft.max(MIN_OBSERVATION_BUCKET);
        Self::with_period(bounds, period)
    }

    /// The controller of `bounds`, observing and tuning every `period` (at least one observation
    /// bucket).
    ///
    /// # Panics
    ///
    /// Panics if `bounds.low == 0`, `bounds.low > bounds.high`, or either latency target is zero.
    pub fn with_period(bounds: Bounds, period: Duration) -> Self {
        assert!(
            bounds.low > 0 && bounds.low <= bounds.high,
            "Chunk bounds must satisfy 0 < low <= high, got low={}, high={}",
            bounds.low,
            bounds.high
        );
        assert!(
            !bounds.tpot.is_zero() && !bounds.ttft.is_zero(),
            "Chunk latency targets must be positive, got tpot={:?}, ttft={:?}",
            bounds.tpot,
            bounds.ttft
        );
        Self {
            bounds,
            period: period.max(MIN_OBSERVATION_BUCKET),
        }
    }
}

impl hlse::Checkpointable for Chunk {}

impl Controller for Chunk {
    fn period(&self) -> Duration {
        self.period
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        let Bounds {
            tpot,
            ttft,
            low,
            high,
        } = self.bounds;
        let tpots = stats(TPOT).window(self.period).p99();
        let ttfts = stats(TTFT).window(self.period).p99();

        // The step never computes more than its token budget, whatever the chunk.
        let ceiling = match options.max_num_batched_tokens {
            0 => high,
            budget => high.min(budget),
        };
        let chunk = options.chunked_prefill_size;

        // Neither step leaves `[low, ceiling]`, nor moves a chunk outside it further out.
        let next = if tpots > tpot.as_secs_f64() {
            (chunk / 2).max(low.min(chunk))
        } else if ttfts > ttft.as_secs_f64() {
            chunk.saturating_mul(2).min(ceiling.max(chunk))
        } else {
            return None;
        };
        if next == chunk {
            return None;
        }

        Some(Options {
            chunked_prefill_size: next,
            ..options.clone()
        })
    }
}

/// Registers the controller `chunk` with `bounds`.
pub fn register(bounds: Bounds) {
    register::policy::controller("chunk", Chunk::new(bounds));
}

#[cfg(test)]
mod tests {
    use hlse::time::{Duration, secs};
    use hlse_testing::Base;

    use super::*;

    const BOUNDS: Bounds = Bounds {
        tpot: Duration::from_millis(50),
        ttft: secs(1),
        low: 512,
        high: 8192,
    };

    /// The chunk `tune` proposes when the p99s read `tpot` and `ttft` seconds and `chunk`
    /// serves; `None` when it proposes nothing.
    fn proposed(chunk: u32, tpot: f64, ttft: f64) -> Option<u32> {
        let mut base = Base::default();
        base.options_mut().chunked_prefill_size = chunk;
        base.series(TPOT, tpot);
        base.series(TTFT, ttft);
        let options = base.options_mut().clone();

        base.run(|| Chunk::new(BOUNDS).tune(&options))
            .map(|next| next.chunked_prefill_size)
    }

    /// A missed TPOT halves the chunk down to `low`; a missed TTFT alone doubles it up to the
    /// step's budget; with both met, or a chunk already at its bound, nothing is proposed.
    #[test]
    fn the_chunk_follows_the_missed_target() {
        assert_eq!(proposed(4096, 0.08, 2.0), Some(2048));
        assert_eq!(proposed(600, 0.08, 0.1), Some(512));
        assert_eq!(proposed(512, 0.08, 0.1), None);
        assert_eq!(proposed(2048, 0.02, 2.0), Some(4096));
        assert_eq!(proposed(8192, 0.02, 2.0), None);
        assert_eq!(proposed(2048, 0.02, 0.1), None);
    }

    /// The doubled chunk never exceeds the step's token budget.
    #[test]
    fn the_chunk_stays_within_the_budget() {
        let mut base = Base::default();
        base.options_mut().max_num_batched_tokens = 3000;
        base.options_mut().chunked_prefill_size = 2048;
        base.series(TTFT, 2.0);
        let options = base.options_mut().clone();

        let next = base.run(|| Chunk::new(BOUNDS).tune(&options));
        assert_eq!(next.map(|next| next.chunked_prefill_size), Some(3000));
    }

    #[test]
    fn rejects_invalid_bounds_and_zero_targets() {
        for bad in [
            Bounds { low: 0, ..BOUNDS },
            Bounds {
                low: 4096,
                high: 2048,
                ..BOUNDS
            },
            Bounds {
                tpot: Duration::ZERO,
                ..BOUNDS
            },
            Bounds {
                ttft: Duration::ZERO,
                ..BOUNDS
            },
        ] {
            let result = std::panic::catch_unwind(|| Chunk::new(bad));
            assert!(result.is_err(), "bounds={bad:?} must be rejected");
        }
    }
}
