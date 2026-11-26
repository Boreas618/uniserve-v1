//! Normal draws matching PyTorch's CPU MT19937 Box-Muller generator.
//!
//! The draws are a module's (a diffusion model's starting noise) and the base's alike: a module
//! asks the base for them (`Tensor::normal`), which draws them natively, the transform of each
//! group of sixteen on threads of its own, and the module may draw them itself
//! ([`Mt19937::normal`]); both produce the same values, the transform being the same code.

use crate::{Error, Result};

/// 32-bit Mersenne Twister (MT19937).
pub struct Mt19937 {
    state: [u32; 624],
    next: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for index in 1..state.len() {
            let previous = state[index - 1];
            state[index] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        Self { state, next: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX: u32 = 0x9908_b0df;

        if self.next == self.state.len() {
            let n = self.state.len();
            for index in 0..n {
                let mixed = (self.state[index] & UPPER) | (self.state[(index + 1) % n] & LOWER);
                let twisted = (mixed >> 1) ^ if mixed & 1 == 1 { MATRIX } else { 0 };
                self.state[index] = self.state[(index + 397) % n] ^ twisted;
            }
            self.next = 0;
        }

        let mut y = self.state[self.next];
        self.next += 1;

        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn uniform(&mut self) -> f32 {
        const MANTISSA: u32 = (1 << f32::MANTISSA_DIGITS) - 1;
        (self.next_u32() & MANTISSA) as f32 / (1u32 << f32::MANTISSA_DIGITS) as f32
    }

    pub fn normal(&mut self, count: usize) -> Result<Vec<f32>> {
        const GROUP: usize = 16;
        if count < GROUP {
            return Err(Error::new(format!(
                "normal draws of {count} elements: the grouped transform draws at least {GROUP}"
            )));
        }

        let mut values: Vec<f32> = (0..count).map(|_| self.uniform()).collect();
        let tail = self.tail(count);
        transform(&mut values, tail.as_ref(), |groups| {
            groups.iter_mut().for_each(box_muller)
        });
        Ok(values)
    }

    /// The uniforms the last group of `count` draws takes again when sixteen do not divide
    /// `count`: PyTorch draws them after the whole groups and transforms the last sixteen
    /// values whole.
    pub fn tail(&mut self, count: usize) -> Option<[f32; 16]> {
        (!count.is_multiple_of(16)).then(|| std::array::from_fn(|_| self.uniform()))
    }

    /// `count` uniforms of this generator, the stream [`Self::normal`] transforms.
    pub fn uniforms(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.uniform()).collect()
    }
}

/// Transforms `values`, uniforms of a generator, into its normal draws: each whole group of
/// sixteen through `groups` (which may transform them in any order and on any thread), then the
/// last sixteen values again from `tail`, the uniforms drawn after the whole groups, when
/// sixteen do not divide the count.
pub fn transform(
    values: &mut [f32],
    tail: Option<&[f32; 16]>,
    groups: impl FnOnce(&mut [[f32; 16]]),
) {
    groups(values.as_chunks_mut::<16>().0);
    // A count below sixteen has no last group to draw again; the generator draws none such.
    if let (Some(tail), Some((_, last))) = (tail, values.split_last_chunk_mut::<16>()) {
        *last = *tail;
        box_muller(last);
    }
}

/// The Box-Muller transform of one group of sixteen uniforms, in place.
pub fn box_muller(group: &mut [f32; 16]) {
    const HALF: usize = 8;
    for j in 0..HALF {
        let u1 = 1.0 - group[j];
        let u2 = group[j + HALF];
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = (2.0 * std::f64::consts::PI * f64::from(u2)) as f32;

        group[j] = radius * theta.cos();
        group[j + HALF] = radius * theta.sin();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_is_the_standard_mersenne_twister() {
        let mut generator = Mt19937::new(5489);
        assert_eq!(generator.next_u32(), 3_499_211_612);

        let mut generator = Mt19937::new(5489);
        let last = (0..10_000).map(|_| generator.next_u32()).last();
        assert_eq!(last, Some(4_123_659_995));
    }

    /// The draws of a count sixteen does or does not divide are the same whichever order and
    /// thread transform the groups in: a draw the base splits over threads is the module's.
    #[test]
    fn the_groups_transform_in_any_order_to_the_same_draws() {
        for count in [16, 37, 1_000] {
            let drawn = Mt19937::new(42).normal(count).unwrap();

            let mut generator = Mt19937::new(42);
            let mut values = generator.uniforms(count);
            let tail = generator.tail(count);
            transform(&mut values, tail.as_ref(), |groups| {
                groups.iter_mut().rev().for_each(box_muller)
            });
            assert_eq!(values, drawn, "{count} draws");
        }
    }
}
