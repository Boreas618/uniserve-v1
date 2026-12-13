//! Deterministic shifting long/short workload generator for allocator stress replays: six phases
//! of 300 requests each, alternating a long-heavy mix (80% long, 20% short) and a short-heavy mix
//! (20% long, 80% short). A long request has a prompt of 8192 to 16384 tokens and an output of
//! 512 to 2048; a short one a prompt of 128 to 1024 and an output of 64 to 512, each uniform and
//! rounded down to whole 64-token pages, at least one page. Eight requests arrive per step so
//! phases overlap and requests end at scattered times.

use crate::replay::Arrival;

/// Deterministic seeds exercising distinct phase arrival sequences.
pub(crate) const SEEDS: [u32; 4] = [1, 2, 3, 4];

/// Small deterministic 64-bit LCG (matching `arena/models.rs`), avoiding a duplicate MT19937
/// implementation in testkit.
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u32) -> Self {
        Self {
            state: u64::from(seed).wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 32) as u32
    }

    /// Uniform float in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        f64::from(self.next_u32()) / f64::from(u32::MAX)
    }

    /// A length in `low..=high` rounded down to whole 64-token pages, at least one page.
    fn pages(&mut self, low: u32, high: u32) -> u32 {
        let span = high - low + 1;
        let value = low + (self.next_u32() % span);
        (value / 64 * 64).max(64)
    }
}

/// The shifting workload of `seed`.
pub(crate) fn shifting(seed: u32) -> Vec<Arrival> {
    let mut rng = Lcg::new(seed);
    let mut requests = Vec::with_capacity(1800);
    for phase in 0..6 {
        let long_share = if phase % 2 == 0 { 0.8 } else { 0.2 };
        for _ in 0..300 {
            let (prompt, output) = if rng.unit() < long_share {
                (rng.pages(8192, 16384), rng.pages(512, 2048))
            } else {
                (rng.pages(128, 1024), rng.pages(64, 512))
            };
            requests.push(Arrival {
                arrival: requests.len() as u32 / 8,
                prompt,
                output,
            });
        }
    }

    requests
}
