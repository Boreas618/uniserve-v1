//! Normal draws as PyTorch's CPU generator makes them: the initial noise of a diffusion request
//! drawn as a reference pipeline draws it for the request's seed
//! (`torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)`).
//!
//! The generator is MT19937 seeded by its 32 low bits. A float's uniform draw is the low 24 bits
//! of one 32-bit output scaled by `2⁻²⁴`, in `[0, 1)`. `torch.randn` over a contiguous FP32
//! tensor of at least 16 elements first draws one uniform per element in order, then turns each
//! group of 16 into normals by the Box-Muller transform: element `j < 8` of the group and
//! element `j + 8` share the pair `(1 − u[j], u[j + 8])`, the first taking the cosine and the
//! second the sine. When the count is not a multiple of 16 the last 16 elements are drawn again
//! (16 more uniforms) and transformed as one group, overwriting the tail the groups before them
//! wrote (`normal_fill` in `aten/src/ATen/native/cpu/DistributionTemplates.h`).
//!
//! The transform evaluates `log`, `cos` and `sin` in FP32 and the angle `2π · u` in FP64 rounded
//! to FP32, as the reference does; a platform's elementary functions may round an element one
//! unit in the last place apart from the reference's C library.

use crate::{Error, Result};

/// The 32-bit Mersenne Twister, MT19937.
pub struct Mt19937 {
    state: [u32; 624],
    next: usize,
}

impl Mt19937 {
    /// The generator `torch.Generator().manual_seed(seed)` holds: MT19937 initialized from the
    /// seed's low 32 bits.
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for index in 1..state.len() {
            let previous = state[index - 1];
            state[index] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }

        // The first output regenerates the whole state.
        Self { state, next: 624 }
    }

    /// The next 32-bit output.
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

        // Tempering.
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// The next uniform FP32 draw in `[0, 1)`: the low 24 bits of one output over `2²⁴`.
    fn uniform(&mut self) -> f32 {
        const MANTISSA: u32 = (1 << f32::MANTISSA_DIGITS) - 1;

        (self.next_u32() & MANTISSA) as f32 / (1u32 << f32::MANTISSA_DIGITS) as f32
    }

    /// `count` standard normal FP32 draws in the order `torch.randn` writes a contiguous tensor
    /// of `count` elements with this generator, advancing it as that call does.
    ///
    /// # Errors
    ///
    /// Fewer than 16 elements, which the reference draws one at a time by another transform.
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

        // The tail of a count that is no multiple of the group is drawn again as one group.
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

/// Turns 16 uniforms into 16 standard normals in place, pairing element `j` with `j + 8`.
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

    /// The reference MT19937 seeded with 5489 outputs 3499211612 first and 4123659995 as its
    /// 10000th output (the C++ standard's check of `std::mt19937`).
    #[test]
    fn the_generator_is_the_standard_mersenne_twister() {
        let mut generator = Mt19937::new(5489);
        assert_eq!(generator.next_u32(), 3_499_211_612);

        let mut generator = Mt19937::new(5489);
        let last = (0..10_000).map(|_| generator.next_u32()).last();
        assert_eq!(last, Some(4_123_659_995));
    }

    /// `torch.randn(20, generator=torch.Generator().manual_seed(0))` as PyTorch 2.14 writes it:
    /// one group of 16 and the redrawn tail of the last 16.
    #[test]
    fn draws_are_the_references() {
        let expected: [f32; 20] = [
            -1.125_839_8,
            -1.152_360_2,
            -0.250_578_58,
            -0.433_878_84,
            0.598_839_46,
            -1.555_095_1,
            -0.341_360_3,
            1.853_006_1,
            0.468_096_4,
            -0.157_712_44,
            1.443_660_1,
            0.266_049_4,
            1.389_366_1,
            1.586_334_3,
            0.946_298_36,
            -0.843_676_8,
            0.931_826_65,
            1.259_009_2,
            2.004_980_6,
            0.053_736_9,
        ];
        let draws = Mt19937::new(0).normal(20).unwrap();
        for (draw, expected) in draws.iter().zip(expected) {
            assert!(
                (draw - expected).abs() <= f32::EPSILON * expected.abs(),
                "{draw} {expected}"
            );
        }
    }
}
