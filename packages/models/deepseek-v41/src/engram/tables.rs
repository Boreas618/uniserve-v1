//! The constants of the engram n-gram hash, derived when the model loads exactly as the
//! checkpoint's reference (`inference/engram.py`) derives them; the checkpoint stores none of
//! them.
//!
//! - The compressed token map (`build_compressed_token_map`): every token id decoded alone by the
//!   tokenizer and normalized (NFKC, NFD, accents stripped, lowercased, whitespace runs folded to
//!   one space and trimmed), tokens of equal normal forms sharing one compressed id, numbered in
//!   order of first appearance.
//! - The multipliers (`compute_hash_multipliers`): for each engram layer `l`, `max_ngram_size`
//!   draws of NumPy's `default_rng(10007 · l).integers(0, bound, dtype=int64)` mapped to
//!   `2 · draw + 1`, `bound` keeping `compressed id · multiplier` inside an I64.
//! - The bucket primes (`EngramLayout.from_args`): for each layer, n-gram size and head, the
//!   smallest prime above `engram_vocab_size - 1` that no earlier (layer, n-gram, head) took, and
//!   each head's first row of the layer's table, the sum of the primes before it.

use std::collections::HashMap;

use hlse::{Error, Result};
use serde::Deserialize;
use unicode_normalization_alignments::UnicodeNormalization;
use unicode_normalization_alignments::char::is_combining_mark;

use crate::config::Config;

/// The hashing constants of a checkpoint's engram layers, in the layouts the hash kernel reads.
#[derive(Debug)]
pub struct Tables {
    /// `[vocabulary]`: each token's compressed id.
    pub token_map: Vec<i32>,
    /// `[layers, ngram]`: each layer's odd multiplier of each n-gram position.
    pub multipliers: Vec<i64>,
    /// `[layers, ngram - 1, heads]`: each (n-gram size, head)'s bucket count.
    pub primes: Vec<i32>,
    /// `[layers, (ngram - 1) · heads]`: each (n-gram size, head)'s first row of its layer's table.
    pub starts: Vec<i32>,
}

impl Tables {
    /// The constants of `config`'s engram layers, the token map read from `tokenizer`, the bytes
    /// of the checkpoint's `tokenizer.json`.
    ///
    /// # Errors
    ///
    /// A tokenizer this derivation does not read (another model than BPE or another decoder than
    /// byte-level), a compressed vocabulary of another size than `engram_compressed_vocab_size`
    /// states, or buckets that do not fit an I32 or overrun a layer's table.
    pub fn derive(config: &Config, tokenizer: &[u8]) -> Result<Self> {
        let (map, compressed) = compressed_token_map(tokenizer, config.vocab_size)?;
        if compressed != config.engram_compressed_vocab_size {
            return Err(Error::new(format!(
                "tokenizer.json normalizes to {compressed} compressed tokens, config.json states \
                 {}",
                config.engram_compressed_vocab_size
            )));
        }

        let layers = config.engram_layer_ids.len();
        let ngram = config.engram_max_ngram_size;
        let heads = config.engram_n_heads;
        let primes = bucket_primes(layers, ngram, heads, config.engram_vocab_size);

        // Each layer's buckets are laid out back to back in its table, in (n-gram size, head)
        // order, and must end within the rows the checkpoint stores.
        let mut starts = Vec::with_capacity(primes.len());
        for (layer, primes) in primes.chunks(primes.len() / layers.max(1)).enumerate() {
            let mut start = 0u64;
            for &prime in primes {
                starts.push(start);
                start += prime;
            }
            let rows = config.engram_num_embeddings[layer] as u64;
            if start > rows {
                return Err(Error::new(format!(
                    "engram layer {layer}: buckets of {start} rows, its table holds {rows}"
                )));
            }
        }
        let i32_of = |value: u64| {
            i32::try_from(value)
                .map_err(|_| Error::new(format!("engram bucket bound {value} exceeds an I32")))
        };

        Ok(Self {
            token_map: map.into_iter().map(|id| id as i32).collect(),
            multipliers: hash_multipliers(&config.engram_layer_ids, ngram, compressed)
                .into_iter()
                .flatten()
                .collect(),
            primes: primes
                .iter()
                .map(|&prime| i32_of(prime))
                .collect::<Result<_>>()?,
            starts: starts.into_iter().map(i32_of).collect::<Result<_>>()?,
        })
    }
}

/// The fields of `tokenizer.json` a token's decoding reads.
#[derive(Deserialize)]
struct TokenizerFile {
    model: TokenizerModel,
    added_tokens: Vec<AddedToken>,
    decoder: Decoder,
}

#[derive(Deserialize)]
struct TokenizerModel {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct Decoder {
    #[serde(rename = "type")]
    kind: String,
}

/// The compressed id of each of the `vocabulary` token ids of `tokenizer` (the bytes of a
/// `tokenizer.json`), and the number of compressed ids: `build_compressed_token_map`.
///
/// A token decodes as the tokenizer decodes it alone with its special tokens kept: its added
/// token's text, or else its BPE piece, each mapped back to bytes through the byte-level
/// alphabet (a piece holding a character outside it as its own UTF-8) and read as UTF-8 with
/// invalid sequences replaced by U+FFFD. A decoding holding U+FFFD (a partial UTF-8 sequence) is
/// keyed by its raw piece; any other by its normal form, or by itself when that is empty. An id
/// no token holds decodes as the empty text.
///
/// # Errors
///
/// A file that is not a tokenizer of a BPE model with a byte-level decoder.
pub fn compressed_token_map(tokenizer: &[u8], vocabulary: usize) -> Result<(Vec<u32>, usize)> {
    let file: TokenizerFile = serde_json::from_slice(tokenizer)
        .map_err(|error| Error::new(format!("tokenizer.json: {error}")))?;
    if file.model.kind != "BPE" || file.decoder.kind != "ByteLevel" {
        return Err(Error::new(format!(
            "tokenizer.json: a {} model with a {} decoder, the engram hash reads a BPE model's \
             byte-level decoding",
            file.model.kind, file.decoder.kind
        )));
    }

    // An added token's text takes precedence over the model's piece of the same id.
    let mut pieces: Vec<Option<&str>> = vec![None; vocabulary];
    for (piece, &id) in &file.model.vocab {
        if let Some(slot) = pieces.get_mut(id as usize) {
            *slot = Some(piece);
        }
    }
    for added in &file.added_tokens {
        if let Some(slot) = pieces.get_mut(added.id as usize) {
            *slot = Some(&added.content);
        }
    }

    let bytes = byte_level_alphabet();
    let mut keys: HashMap<String, u32> = HashMap::new();
    let mut map = Vec::with_capacity(vocabulary);
    for piece in pieces {
        let piece = piece.unwrap_or("");
        let text = decode_byte_level(piece, &bytes);
        let key = if text.contains('\u{fffd}') {
            piece.to_owned()
        } else {
            match normalize(&text) {
                normal if normal.is_empty() => text,
                normal => normal,
            }
        };

        let next = keys.len() as u32;
        map.push(*keys.entry(key).or_insert(next));
    }

    Ok((map, keys.len()))
}

/// The byte each character of the byte-level alphabet stands for (GPT-2's `bytes_to_unicode`):
/// the printable bytes `!..=~`, `¡..=¬` and `®..=ÿ` as their own code points, every other byte
/// `b` as the code point `256 + n`, `n` its rank among those others.
fn byte_level_alphabet() -> HashMap<char, u8> {
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut others = 0u32;

    // Every code point here is below 512, a Unicode scalar value, so none is dropped.
    (0..=255u8)
        .filter_map(|byte| {
            let code = match printable(byte) {
                true => u32::from(byte),
                false => {
                    others += 1;
                    255 + others
                }
            };
            char::from_u32(code).map(|c| (c, byte))
        })
        .collect()
}

/// `piece` decoded by the byte-level decoder: its characters' bytes, or its own UTF-8 when a
/// character is outside the alphabet, read as UTF-8 with invalid sequences replaced.
fn decode_byte_level(piece: &str, alphabet: &HashMap<char, u8>) -> String {
    let bytes: Option<Vec<u8>> = piece.chars().map(|c| alphabet.get(&c).copied()).collect();
    let bytes = bytes.unwrap_or_else(|| piece.as_bytes().to_vec());

    String::from_utf8_lossy(&bytes).into_owned()
}

/// The normal form under which tokens share a compressed id: NFKC, then NFD with combining marks
/// removed, lowercased, every run of spaces, tabs, carriage returns and line feeds folded to one
/// space, and trimmed of whitespace, except that a text that is exactly one space stays one.
fn normalize(text: &str) -> String {
    let decomposed: String = text.nfkc().map(|(c, _)| c).nfd().map(|(c, _)| c).collect();
    let lowered: String = decomposed
        .chars()
        .filter(|&c| !is_combining_mark(c))
        .flat_map(char::to_lowercase)
        .collect();

    let mut folded = String::with_capacity(lowered.len());
    let mut in_run = false;
    for c in lowered.chars() {
        let blank = matches!(c, ' ' | '\t' | '\r' | '\n');
        if !blank {
            folded.push(c);
        } else if !in_run {
            folded.push(' ');
        }
        in_run = blank;
    }

    // The reference marks a lone space with a private-use character so the trim keeps it, and
    // turns every such character into a space after the trim.
    const SENTINEL: char = '\u{e000}';
    if folded == " " {
        folded = SENTINEL.to_string();
    }
    folded.trim().replace(SENTINEL, " ")
}

/// The `[layers][ngram]` multipliers of the engram layers `layer_ids` over `compressed` compressed
/// ids: `compute_hash_multipliers`, NumPy's `default_rng(10007 · layer)` drawing
/// `integers(0, bound, size=ngram, dtype=int64)`, each draw `d` giving `2d + 1`.
pub fn hash_multipliers(layer_ids: &[usize], ngram: usize, compressed: usize) -> Vec<Vec<i64>> {
    let bound = (i64::MAX as u64 / compressed as u64 / 2).max(1);
    layer_ids
        .iter()
        .map(|&layer| {
            let mut generator = Pcg64::seeded(10007 * layer as u64);
            let mut draws = BoundedDraws::new(bound - 1);
            (0..ngram)
                .map(|_| draws.next(&mut generator) as i64 * 2 + 1)
                .collect()
        })
        .collect()
}

/// The `layers · (ngram - 1) · heads` bucket primes, in (layer, n-gram size, head) order:
/// `EngramLayout.from_args`, each the smallest prime above `vocabulary - 1` not taken before.
pub fn bucket_primes(layers: usize, ngram: usize, heads: usize, vocabulary: usize) -> Vec<u64> {
    let mut taken: Vec<u64> = Vec::new();
    for _ in 0..layers * ngram.saturating_sub(1) {
        let mut current = vocabulary as u64 - 1;
        for _ in 0..heads {
            current += 1;
            while !is_prime(current) || taken.contains(&current) {
                current += 1;
            }
            taken.push(current);
        }
    }
    taken
}

/// Whether `n` is prime, by trial division (the bucket counts are of the order of millions).
fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut divisor = 2u64;
    while divisor * divisor <= n {
        if n.is_multiple_of(divisor) {
            return false;
        }
        divisor += 1;
    }
    true
}

/// NumPy's `PCG64` bit generator (PCG XSL-RR 128/64) seeded from an integer as
/// `np.random.default_rng(seed)` seeds it: through a `SeedSequence` of the seed.
struct Pcg64 {
    state: u128,
    increment: u128,
}

impl Pcg64 {
    const MULTIPLIER: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

    /// The generator `default_rng(seed)` makes: the seed sequence's first four 64-bit words are
    /// the initial state's high and low words, then the stream's.
    fn seeded(seed: u64) -> Self {
        let words = SeedSequence::new(seed).generate_u64(4);
        let initial = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let stream = (u128::from(words[2]) << 64) | u128::from(words[3]);

        let mut generator = Self {
            state: 0,
            increment: (stream << 1) | 1,
        };
        generator.step();
        generator.state = generator.state.wrapping_add(initial);
        generator.step();
        generator
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
    }

    /// The next 64 bits: the state advanced, then its halves XORed and rotated right by its top
    /// six bits.
    fn next_u64(&mut self) -> u64 {
        self.step();
        let folded = ((self.state >> 64) as u64) ^ (self.state as u64);
        folded.rotate_right((self.state >> 122) as u32)
    }
}

/// NumPy's draws of integers in `0..=range` for one `integers` call
/// (`random_bounded_uint64_fill`, unmasked): Lemire's multiply-and-reject on 64-bit outputs for
/// a range above 32 bits, and on 32-bit halves of outputs, low half first, for one within.
struct BoundedDraws {
    range: u64,
    /// The high half of the last 64-bit output, not yet drawn.
    buffered: Option<u32>,
}

impl BoundedDraws {
    fn new(range: u64) -> Self {
        Self {
            range,
            buffered: None,
        }
    }

    fn next(&mut self, generator: &mut Pcg64) -> u64 {
        match self.range {
            0 => 0,
            range if range == u64::from(u32::MAX) => u64::from(self.next_u32(generator)),
            range if range < u64::from(u32::MAX) => {
                let excluded = range + 1;
                let threshold = (u64::from(u32::MAX) - range) % excluded;
                loop {
                    let product = u64::from(self.next_u32(generator)) * excluded;
                    if (product & u64::from(u32::MAX)) >= threshold {
                        return product >> 32;
                    }
                }
            }
            range if range == u64::MAX => generator.next_u64(),
            range => {
                let excluded = u128::from(range + 1);
                let threshold = (u64::MAX - range) % (range + 1);
                loop {
                    let product = u128::from(generator.next_u64()) * excluded;
                    if (product as u64) >= threshold {
                        return (product >> 64) as u64;
                    }
                }
            }
        }
    }

    fn next_u32(&mut self, generator: &mut Pcg64) -> u32 {
        match self.buffered.take() {
            Some(high) => high,
            None => {
                let output = generator.next_u64();
                self.buffered = Some((output >> 32) as u32);
                output as u32
            }
        }
    }
}

/// NumPy's `SeedSequence` of one integer entropy with no spawn key: the entropy's 32-bit words
/// hashed into a pool of four words, from which state words are drawn.
struct SeedSequence {
    pool: [u32; 4],
}

impl SeedSequence {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;

    fn new(entropy: u64) -> Self {
        // The entropy's little-endian 32-bit words, at least one.
        let mut words = vec![entropy as u32];
        if entropy >> 32 != 0 {
            words.push((entropy >> 32) as u32);
        }

        let mut hash = Self::INIT_A;
        let mut hashmix = |value: u32| {
            let mut value = value ^ hash;
            hash = hash.wrapping_mul(Self::MULT_A);
            value = value.wrapping_mul(hash);
            value ^ (value >> Self::XSHIFT)
        };
        let mix = |x: u32, y: u32| {
            let result = Self::MIX_MULT_L
                .wrapping_mul(x)
                .wrapping_sub(Self::MIX_MULT_R.wrapping_mul(y));
            result ^ (result >> Self::XSHIFT)
        };

        let mut pool = [0u32; 4];
        for (index, slot) in pool.iter_mut().enumerate() {
            *slot = hashmix(words.get(index).copied().unwrap_or(0));
        }
        for source in 0..pool.len() {
            for target in 0..pool.len() {
                if source != target {
                    pool[target] = mix(pool[target], hashmix(pool[source]));
                }
            }
        }
        for &word in words.iter().skip(pool.len()) {
            for slot in &mut pool {
                *slot = mix(*slot, hashmix(word));
            }
        }

        Self { pool }
    }

    /// `generate_state(count, np.uint64)`: `2 · count` 32-bit words drawn cyclically from the
    /// pool, paired low word first.
    fn generate_u64(&self, count: usize) -> Vec<u64> {
        let mut hash = Self::INIT_B;
        let words: Vec<u32> = (0..2 * count)
            .map(|index| {
                let mut value = self.pool[index % self.pool.len()] ^ hash;
                hash = hash.wrapping_mul(Self::MULT_B);
                value = value.wrapping_mul(hash);
                value ^ (value >> Self::XSHIFT)
            })
            .collect();

        words
            .chunks(2)
            .map(|pair| u64::from(pair[0]) | (u64::from(pair[1]) << 32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte-level BPE tokenizer of pieces that exercise each rule: case (0-2), a precomposed
    /// accent as two bytes (3) against its base letter (4), a lone space (5), a space run (6), a
    /// tab (7), a partial UTF-8 byte (8), a ligature (10) and its letters (11), an added token
    /// over a piece of the same id (12) and an added token outside the byte alphabet (13). No
    /// token holds id 9.
    const TOKENIZER: &str = r#"{
        "added_tokens": [
            {"id": 13, "content": "<｜User｜>", "special": true},
            {"id": 12, "content": "<think>", "special": true}
        ],
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": {
                "The": 0, "Ġthe": 1, "THE": 2, "Ã©": 3, "e": 4, "Ġ": 5, "ĠĠ": 6, "ĉ": 7,
                "Ã": 8, "ﬁ": 10, "fi": 11, "x": 12
            }
        }
    }"#;

    /// The compressed ids the reference's `build_compressed_token_map` gives [`TOKENIZER`].
    #[test]
    fn compresses_tokens_of_one_normal_form_to_one_id() {
        let (map, compressed) = compressed_token_map(TOKENIZER.as_bytes(), 14).unwrap();

        assert_eq!(map, [0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 5, 5, 6, 7]);
        assert_eq!(compressed, 8);
    }

    #[test]
    fn refuses_a_tokenizer_without_byte_level_decoding() {
        let other = TOKENIZER.replace(r#""type": "ByteLevel""#, r#""type": "WordPiece""#);

        assert!(compressed_token_map(other.as_bytes(), 14).is_err());
    }

    /// The reference's `compute_hash_multipliers` for the published engram layers.
    #[test]
    fn draws_the_published_layers_multipliers_as_numpy_does() {
        assert_eq!(
            hash_multipliers(&[1, 14], 4, 99_092),
            [
                [
                    76_632_096_046_245,
                    4_839_876_093_313,
                    35_959_672_319_349,
                    73_987_337_458_391
                ],
                [
                    67_716_810_739_261,
                    51_510_806_800_915,
                    30_921_347_202_721,
                    82_619_226_485_591
                ],
            ]
        );
        assert_eq!(
            hash_multipliers(&[0, 3], 3, 7),
            [
                [
                    839_276_373_626_933_875,
                    355_477_604_520_660_829,
                    53_987_722_132_071_145
                ],
                [
                    389_671_872_947_051_431,
                    1_155_968_218_921_559_663,
                    153_987_993_947_308_603
                ],
            ]
        );
    }

    /// The reference's multipliers where the bound fits 32 bits, and where it is one.
    #[test]
    fn draws_narrow_bounds_as_numpy_does() {
        assert_eq!(
            hash_multipliers(&[5], 4, 2_000_000_000),
            [[3_942_719_221, 1_803_556_311, 1_533_493_285, 4_512_358_831]]
        );
        assert_eq!(
            hash_multipliers(&[2], 3, 3_000_000_000_000_000_000),
            [[1, 1, 1]]
        );
    }

    #[test]
    fn hands_out_each_prime_once_in_layer_ngram_head_order() {
        assert_eq!(bucket_primes(2, 3, 2, 10), [11, 13, 17, 19, 23, 29, 31, 37]);
    }

    /// The published layout's buckets fill each layer's table exactly
    /// (`engram_num_embeddings`).
    #[test]
    fn lays_out_the_published_buckets_over_the_tables_rows() {
        let primes = bucket_primes(2, 4, 8, 16_000_000);

        assert_eq!(
            primes[..8],
            [
                16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
                16_000_183
            ]
        );
        let rows: Vec<u64> = primes.chunks(24).map(|layer| layer.iter().sum()).collect();
        assert_eq!(rows, [384_006_168, 384_016_682]);
    }

    #[test]
    fn refuses_a_compressed_vocabulary_other_than_the_config_states() {
        let config = Config::parse(include_bytes!("../../tests/fixtures/config.json")).unwrap();
        let config = Config {
            vocab_size: 14,
            ..config
        };

        assert!(Tables::derive(&config, TOKENIZER.as_bytes()).is_err());
        let matching = Config {
            engram_compressed_vocab_size: 8,
            ..config
        };
        let tables = Tables::derive(&matching, TOKENIZER.as_bytes()).unwrap();
        assert_eq!(tables.token_map.len(), 14);
        assert_eq!(tables.primes.len(), 2 * 3 * 8);
        assert_eq!(tables.starts[..3], [0, 16_000_057, 16_000_057 + 16_000_079]);
    }
}
