//! The shifting workload of the memory comparison, fixed before any run: six phases of 300
//! requests each, alternating a long-heavy mix (80% long, 20% short) and a short-heavy mix (20%
//! long, 80% short). A long request has a prompt of 8192 to 16384 tokens and an output of 512 to
//! 2048; a short one a prompt of 128 to 1024 and an output of 64 to 512, each uniform and rounded
//! down to whole 64-token pages, at least one page. Eight requests arrive per step, so phases
//! overlap and requests end at scattered times.
//!
//! The draws are those of CPython's `random.Random(seed)`, which wrote the published traces: the
//! Mersenne Twister MT19937 seeded by `init_by_array` with the seed's 32-bit words, `random()`
//! from two outputs, and `randint` by rejection over `getrandbits`.

use std::fmt::Write;

use crate::replay::Arrival;

/// The seed the comparison fixed before its first run, and the three it was repeated with.
pub(crate) const SEEDS: [u32; 4] = [20261129, 1, 2, 3];

/// CPython's Mersenne Twister.
struct Twister {
    state: [u32; 624],
    index: usize,
}

impl Twister {
    /// `random.Random(seed)` for a seed below 2^32: `init_by_array` over its one word.
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = 19650218;
        for index in 1..624 {
            let previous = state[index - 1];
            state[index] = 1812433253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }

        let key = [seed];
        let (mut i, mut j) = (1, 0);
        for _ in 0..624.max(key.len()) {
            let previous = state[i - 1];
            state[i] = (state[i] ^ (previous ^ (previous >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                state[0] = state[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            let previous = state[i - 1];
            state[i] = (state[i] ^ (previous ^ (previous >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 0x8000_0000;

        Self { state, index: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[k] = self.state[(k + 397) % 624] ^ (y >> 1) ^ odd;
            }
            self.index = 0;
        }

        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random()`: 53 bits of two outputs, in [0, 1).
    fn random(&mut self) -> f64 {
        let (high, low) = (self.next() >> 5, self.next() >> 6);
        (f64::from(high) * 67108864.0 + f64::from(low)) / 9007199254740992.0
    }

    /// `randint(low, high)`: `getrandbits` of the width's bit length until a draw falls below
    /// the width (a width below 2^32).
    fn randint(&mut self, low: u32, high: u32) -> u32 {
        let width = high - low + 1;
        let bits = 32 - width.leading_zeros();
        loop {
            let draw = self.next() >> (32 - bits);
            if draw < width {
                return low + draw;
            }
        }
    }

    /// A length of `low` to `high` tokens rounded down to whole 64-token pages, at least one.
    fn pages(&mut self, low: u32, high: u32) -> u32 {
        (self.randint(low, high) / 64 * 64).max(64)
    }
}

/// The workload of `seed`.
pub(crate) fn shifting(seed: u32) -> Vec<Arrival> {
    let mut twister = Twister::new(seed);
    let mut requests = Vec::with_capacity(1800);
    for phase in 0..6 {
        let long_share = if phase % 2 == 0 { 0.8 } else { 0.2 };
        for _ in 0..300 {
            let (prompt, output) = if twister.random() < long_share {
                let prompt = twister.pages(8192, 16384);
                (prompt, twister.pages(512, 2048))
            } else {
                let prompt = twister.pages(128, 1024);
                (prompt, twister.pages(64, 512))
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

/// The workload as JSON lines, as the published trace files hold it.
pub(crate) fn lines(trace: &[Arrival]) -> String {
    let mut text = String::new();
    for request in trace {
        writeln!(
            text,
            "{{\"arrival\": {}, \"prompt\": {}, \"output\": {}}}",
            request.arrival, request.prompt, request.output
        )
        .unwrap();
    }

    text
}
