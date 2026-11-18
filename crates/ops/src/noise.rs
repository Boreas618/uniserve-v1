//! Initial noise, drawn on the device from a request's seed.
//!
//! A diffusion request starts from standard normal noise. Drawing it on the device means every
//! element has an address, so a restored request redraws exactly the same values from its seed, and
//! two requests in one batch draw independent streams.
//! The address is the one `crates/engine/src/batch/philox.rs` gives a random draw:
//!
//! ```text
//! counter = [pair_low, pair_high, stage, draw]      pair = element_index / 2
//! key     = [key_low, key_high]                     the row's key, an i64 of the key's bits
//! words   = philox4x32_10(counter, key)
//! u1      = 1 − (words[0] >> 8) / 2^24              in (0, 1]
//! u2      = (words[1] >> 8) / 2^24                  in [0, 1)
//! r       = sqrt(−2 · ln u1)
//! out[i]  = r · cos(2π · u2)                        for even i
//! out[i]  = r · sin(2π · u2)                        for odd i
//! ```
//!
//! Both elements of a pair share one counter, so the draw consumes the stream in element order and
//! never in batch order. The uniform is the exactly representable 24-bit value Philox's high word
//! yields; the normal's arithmetic is single precision, and the result rounds once into the output's
//! type.
//!
//! A draw may also start at an **element offset** into that stream: the reference draws every
//! condition, the video latent and the audio latent through one Philox stream, so a shard that owns
//! part of a request's elements addresses the stream at the global flat index it starts at. An
//! element index is `offset + i`, which means an odd offset is legal: it draws the high half of a
//! word first, and there is no alignment rule to violate. Two draws at adjacent offsets reproduce
//! one longer draw, which is what lets a rank draw its own slice and the batch still be the same
//! stream.
//!
//! The key is the request's, and it arrives in one of two forms. A **keys view** gives one i64 key
//! per row, so a batch draws one independent stream per request. Without one, a **single key** of
//! the whole draw addresses the buffer flattened: `pair = flat element index / 2`, so a value is a pure
//! function of `(key, element)` with no dependence on the program's id or its position in the grid.
//! The second form is what a diffusion denoiser needs, because its seed is one host value and every
//! element of the latent — of any shape the request happens to have — must redraw from it.
//!
//! A request may also need a **uniform** draw instead of a normal one — the diffusion schedule's
//! noise keeps the same stream so a redraw is reproducible — and that is the same addressing with
//! one word: `out[i] = (words[0] >> 8) / 2^24` in `[0, 1)` for every element, one sample per element
//! rather than one pair. The kind is part of the compilation, because the two draw different values
//! from the same counter.

use crate::Operator;
use crate::operand::Operand;

/// What a `philox_noise` draw yields.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NoiseKind {
    /// One standard normal sample per element, `r·cos` for an even and `r·sin` for an odd index.
    Normal,
    /// One sample per element in `[0, 1)`: the 24 bits Philox's first word yields.
    Uniform,
}

/// The arguments of `philox_noise`.
///
/// The key comes in one of the module's two forms: a `keys` view of one key per row, or, without
/// one, the one `key` of the whole draw.
#[derive(Clone, ops::Args)]
pub struct NoiseArgs {
    /// `[rows, elements]`, contiguous, FP16, BF16 or FP32: receives the draw.
    #[written]
    pub out: Operand,
    /// `[rows]` i64: each row's sampling key as its bit pattern, from `ipc`'s
    /// `request_sampling_key`; `None` draws the whole buffer flattened from `key`.
    pub keys: Option<Operand>,
    /// The whole draw's key as its bit pattern, read without a `keys` view only, and zero beside
    /// one.
    pub key: u64,
    /// The processor stage the draw belongs to.
    pub stage: u32,
    /// The draw index within the token and stage.
    pub draw: u32,
    /// The element of the stream the draw starts at: element `i` of this call is element
    /// `offset + i` of the request's stream.
    ///
    /// Without a `keys` view it is the flat index into the whole request's draw; with one it is
    /// the index within each row, so a row sharded across ranks starts each piece at its own
    /// offset. An odd offset is legal: the first element then takes the high half of a Philox
    /// word.
    pub offset: u64,
    /// Whether the draw is normal or uniform.
    pub kind: NoiseKind,
}

/// Standard normal or uniform noise addressed by (key, element).
pub struct PhiloxNoise;

impl Operator for PhiloxNoise {
    const NAME: &'static str = proto::module::operator::PHILOX_NOISE;

    type Args<'a> = NoiseArgs;
}

/// The Philox word an element of a draw falls in, and which half of it: element `index` of a draw
/// that starts at `offset` is element `offset + index` of the request's stream.
///
/// One program indexes one element by this, so an odd offset draws the high half of a word first and
/// two draws at adjacent offsets reproduce one longer draw. It is the host statement of the rule the
/// kernel package applies, and the tests below pin it to the chained-stream property.
pub const fn word_and_half(offset: u64, index: u64) -> (u64, u32) {
    let element = offset + index;
    (element / 2, (element % 2) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_element_offset_zeroes_the_addressing_it_already_had() {
        // A draw with no offset addresses the stream exactly as before: element i is the low half of
        // word i/2 for even i and the high half for odd i.
        for index in 0..8_u64 {
            assert_eq!(word_and_half(0, index), (index / 2, (index % 2) as u32));
        }
    }

    #[test]
    fn a_draw_at_an_offset_is_the_slice_of_one_longer_draw() {
        // The chained-stream property, for an even and an odd start: element i of a draw at offset k
        // addresses the same word and half as element k + i of a draw at zero.
        for offset in [6_u64, 7] {
            for index in 0..5_u64 {
                assert_eq!(
                    word_and_half(offset, index),
                    word_and_half(0, offset + index),
                    "offset {offset}, element {index}"
                );
            }
        }
        // And an odd offset really does start mid-word rather than rounding down.
        assert_eq!(word_and_half(7, 0), (3, 1));
        assert_eq!(word_and_half(6, 0), (3, 0));
    }

    #[test]
    fn two_draws_at_adjacent_offsets_are_one_draw() {
        // A rank draws its own slice of one stream: video at 0..n, then audio at n.., equals the
        // concatenated draw element for element.
        let video = 5_u64;
        let drawn: Vec<(u64, u32)> = (0..video)
            .map(|index| word_and_half(0, index))
            .chain((0..4).map(|index| word_and_half(video, index)))
            .collect();
        let one: Vec<(u64, u32)> = (0..video + 4)
            .map(|index| word_and_half(0, index))
            .collect();
        assert_eq!(drawn, one);
    }
}
