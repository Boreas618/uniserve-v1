//! Normal draws matching PyTorch's CPU MT19937 Box-Muller generator.

use evoserve::{Error, Result};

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
        for group in values.as_chunks_mut::<GROUP>().0 {
            box_muller(group);
        }

        if !count.is_multiple_of(GROUP) {
            let tail = &mut values[count - GROUP..];
            for value in tail.iter_mut() {
                *value = self.uniform();
            }
            box_muller(tail);
        }
        Ok(values)
    }
}

fn box_muller(group: &mut [f32]) {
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
}
