//! Pure-Rust FIPS 180-4 SHA-256 without external dependencies or `unsafe` code.

use vstd::prelude::*;

verus! {

pub const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

pub const ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Big-endian 32-bit word decoded from four bytes.
pub open spec fn spec_be_u32(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    ((b0 as u32) << 24) | ((b1 as u32) << 16) | ((b2 as u32) << 8) | (b3 as u32)
}

/// Big-endian 4-byte sequence of a 32-bit word.
pub open spec fn spec_u32_to_be_bytes(w: u32) -> Seq<u8> {
    seq![
        ((w >> 24) & 0xff) as u8,
        ((w >> 16) & 0xff) as u8,
        ((w >> 8) & 0xff) as u8,
        (w & 0xff) as u8,
    ]
}

/// Big-endian 8-byte sequence of a 64-bit word.
pub open spec fn spec_u64_to_be_bytes(v: u64) -> Seq<u8> {
    seq![
        ((v >> 56) & 0xff) as u8,
        ((v >> 48) & 0xff) as u8,
        ((v >> 40) & 0xff) as u8,
        ((v >> 32) & 0xff) as u8,
        ((v >> 24) & 0xff) as u8,
        ((v >> 16) & 0xff) as u8,
        ((v >> 8) & 0xff) as u8,
        (v & 0xff) as u8,
    ]
}

/// Message schedule word `w[i]` for a 64-byte block.
pub open spec fn spec_schedule_word(block: Seq<u8>, i: nat) -> u32
    decreases i,
{
    if i < 16 {
        spec_be_u32(
            block[(4 * i) as int],
            block[(4 * i + 1) as int],
            block[(4 * i + 2) as int],
            block[(4 * i + 3) as int],
        )
    } else if i < 64 {
        let w15 = spec_schedule_word(block, (i - 15) as nat);
        let w2 = spec_schedule_word(block, (i - 2) as nat);
        let w16 = spec_schedule_word(block, (i - 16) as nat);
        let w7 = spec_schedule_word(block, (i - 7) as nat);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1)
    } else {
        0
    }
}

/// Working registers `(a, b, c, d, e, f, g, h)` after one compression round `i`.
pub open spec fn spec_round(
    regs: (u32, u32, u32, u32, u32, u32, u32, u32),
    i: nat,
    w_i: u32,
) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
    let (a, b, c, d, e, f, g, h) = regs;
    let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let ch = (e & f) ^ ((!e) & g);
    let temp1 = h
        .wrapping_add(s1)
        .wrapping_add(ch)
        .wrapping_add(ROUND_CONSTANTS@[i as int])
        .wrapping_add(w_i);
    let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let maj = (a & b) ^ (a & c) ^ (b & c);
    let temp2 = s0.wrapping_add(maj);
    (
        temp1.wrapping_add(temp2),
        a,
        b,
        c,
        d.wrapping_add(temp1),
        e,
        f,
        g,
    )
}

/// Working registers after `n` compression rounds over `block`.
pub open spec fn spec_rounds(state: Seq<u32>, block: Seq<u8>, n: nat) -> (u32, u32, u32, u32, u32, u32, u32, u32)
    decreases n,
{
    if n == 0 {
        (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        )
    } else {
        let prev = spec_rounds(state, block, (n - 1) as nat);
        spec_round(prev, (n - 1) as nat, spec_schedule_word(block, (n - 1) as nat))
    }
}

/// Pure FIPS 180-4 single-block SHA-256 compression function.
#[verifier::opaque]
pub open spec fn spec_compress(state: Seq<u32>, block: Seq<u8>) -> Seq<u32> {
    let (a, b, c, d, e, f, g, h) = spec_rounds(state, block, 64);
    seq![
        state[0].wrapping_add(a),
        state[1].wrapping_add(b),
        state[2].wrapping_add(c),
        state[3].wrapping_add(d),
        state[4].wrapping_add(e),
        state[5].wrapping_add(f),
        state[6].wrapping_add(g),
        state[7].wrapping_add(h),
    ]
}

/// Abstract SHA-256 streaming state: `(hash_words, partial_block, total_bytes)`.
pub type SpecState = (Seq<u32>, Seq<u8>, u64);

/// Initial SHA-256 streaming state.
pub open spec fn spec_initial_state() -> SpecState {
    (INITIAL_STATE@, Seq::empty(), 0u64)
}

/// Absorbs one byte into `st`, compressing whenever the partial block reaches 64 bytes.
pub open spec fn spec_step_byte(st: SpecState, byte: u8) -> SpecState {
    let (h, buf, total) = st;
    let buf1 = buf.push(byte);
    let total1 = total.wrapping_add(1u64);
    if buf1.len() == 64 {
        (spec_compress(h, buf1), Seq::empty(), total1)
    } else {
        (h, buf1, total1)
    }
}

/// Absorbs a byte sequence left-to-right into `st`.
pub open spec fn spec_absorb(st: SpecState, data: Seq<u8>) -> SpecState
    decreases data.len(),
{
    if data.len() == 0 {
        st
    } else {
        spec_step_byte(spec_absorb(st, data.drop_last()), data.last())
    }
}

/// Serializes the 8 hash words into the 32-byte big-endian digest.
pub open spec fn spec_state_bytes(h: Seq<u32>) -> Seq<u8> {
    spec_u32_to_be_bytes(h[0])
        + spec_u32_to_be_bytes(h[1])
        + spec_u32_to_be_bytes(h[2])
        + spec_u32_to_be_bytes(h[3])
        + spec_u32_to_be_bytes(h[4])
        + spec_u32_to_be_bytes(h[5])
        + spec_u32_to_be_bytes(h[6])
        + spec_u32_to_be_bytes(h[7])
}

/// Pads and finalizes `st` into its 32-byte SHA-256 digest.
pub open spec fn spec_finalize(st: SpecState) -> Seq<u8> {
    let (h, buf, total) = st;
    let total_bits = total.wrapping_mul(8u64);
    let with_marker = buf.push(0x80u8);
    let (h1, block_prefix) = if with_marker.len() > 56 {
        let pad1 = Seq::new((64 - with_marker.len()) as nat, |_i: int| 0u8);
        let h_mid = spec_compress(h, with_marker + pad1);
        (h_mid, Seq::new(56nat, |_i: int| 0u8))
    } else {
        let pad = Seq::new((56 - with_marker.len()) as nat, |_i: int| 0u8);
        (h, with_marker + pad)
    };
    let final_block = block_prefix + spec_u64_to_be_bytes(total_bits);
    let h_final = spec_compress(h1, final_block);
    spec_state_bytes(h_final)
}

/// Pure mathematical SHA-256 digest of `msg`.
pub open spec fn spec_sha256(msg: Seq<u8>) -> Seq<u8> {
    spec_finalize(spec_absorb(spec_initial_state(), msg))
}

/// Streaming homomorphism: absorbing `a` then `b` equals absorbing `a + b`.
pub proof fn lemma_absorb_concat(st: SpecState, a: Seq<u8>, b: Seq<u8>)
    ensures
        spec_absorb(spec_absorb(st, a), b) == spec_absorb(st, a + b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        lemma_absorb_concat(st, a, b.drop_last());
    }
}

/// Absorbing a chunk that keeps the partial block strictly below 64 bytes appends it without
/// compressing.
proof fn lemma_absorb_partial(h: Seq<u32>, buf: Seq<u8>, total: u64, chunk: Seq<u8>)
    requires
        buf.len() + chunk.len() < 64,
    ensures
        spec_absorb((h, buf, total), chunk) == (
            h,
            buf + chunk,
            total.wrapping_add(chunk.len() as u64),
        ),
    decreases chunk.len(),
{
    if chunk.len() == 0 {
        assert(buf + chunk =~= buf);
        assert(total.wrapping_add(0u64) == total) by (bit_vector);
    } else {
        let init = chunk.drop_last();
        lemma_absorb_partial(h, buf, total, init);
        assert((buf + init).push(chunk.last()) =~= buf + chunk);
        let init_len = init.len() as u64;
        let chunk_len = chunk.len() as u64;
        assert(chunk_len == init_len + 1);
        assert(total.wrapping_add(init_len).wrapping_add(1u64) == total.wrapping_add(chunk_len)) by (bit_vector)
            requires
                chunk_len == init_len + 1,
                init_len < 64,
        ;
    }
}

/// Absorbing a chunk that fills the partial block to exactly 64 bytes compresses it once and leaves
/// an empty buffer.
proof fn lemma_absorb_exact_block(h: Seq<u32>, buf: Seq<u8>, total: u64, chunk: Seq<u8>)
    requires
        chunk.len() > 0,
        buf.len() + chunk.len() == 64,
    ensures
        spec_absorb((h, buf, total), chunk) == (
            spec_compress(h, buf + chunk),
            Seq::empty(),
            total.wrapping_add(chunk.len() as u64),
        ),
{
    let init = chunk.drop_last();
    lemma_absorb_partial(h, buf, total, init);
    assert((buf + init).push(chunk.last()) =~= buf + chunk);
    let init_len = init.len() as u64;
    let chunk_len = chunk.len() as u64;
    assert(chunk_len == init_len + 1);
    assert(total.wrapping_add(init_len).wrapping_add(1u64) == total.wrapping_add(chunk_len)) by (bit_vector)
        requires
            chunk_len == init_len + 1,
            init_len < 64,
    ;
}

proof fn lemma_wrapping_add_assoc(a: u64, b: u64, c: u64)
    ensures
        a.wrapping_add(b).wrapping_add(c) == a.wrapping_add(b.wrapping_add(c)),
{
    assert(a.wrapping_add(b).wrapping_add(c) == a.wrapping_add(b.wrapping_add(c))) by (bit_vector);
}

/// Streaming SHA-256 hasher.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffered: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> (res: Self)
        ensures
            res.wf(),
            res.spec_state() == spec_initial_state(),
    {
        Self::new()
    }
}

impl Sha256 {
    /// Structural invariant: the partial-block cursor always lies strictly below 64.
    pub closed spec fn wf(&self) -> bool {
        self.buffered < 64
    }

    /// Abstract streaming state corresponding to this hasher.
    pub closed spec fn spec_state(&self) -> SpecState {
        (
            self.state@,
            self.buffer@.subrange(0, self.buffered as int),
            self.total_bytes,
        )
    }

    /// Creates a fresh SHA-256 hasher.
    pub const fn new() -> (res: Self)
        ensures
            res.wf(),
            res.spec_state() == spec_initial_state(),
    {
        let res = Self {
            state: INITIAL_STATE,
            buffer: [0; 64],
            buffered: 0,
            total_bytes: 0,
        };
        proof {
            assert(res.buffer@.subrange(0, 0) =~= Seq::<u8>::empty());
        }
        res
    }

    /// Absorbs `data` into the digest.
    pub fn update(&mut self, data: &[u8])
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_state() == spec_absorb(old(self).spec_state(), data@),
    {
        let ghost orig_state = old(self).spec_state();
        let data_len = data.len();
        let mut offset: usize = 0;

        if self.buffered > 0 {
            let space = 64 - self.buffered;
            let take = if space < data_len { space } else { data_len };
            let ghost prev_buf = self.buffer@.subrange(0, self.buffered as int);
            let ghost prev_h = self.state@;
            let ghost prev_total = self.total_bytes;

            let mut k: usize = 0;
            while k < take
                invariant
                    self.buffered < 64,
                    take <= 64 - self.buffered,
                    take <= data@.len(),
                    k <= take,
                    self.state@ == prev_h,
                    self.total_bytes == prev_total,
                    self.buffer@.subrange(0, self.buffered as int) =~= prev_buf,
                    self.buffer@.subrange(self.buffered as int, (self.buffered + k) as int)
                        =~= data@.subrange(0, k as int),
                decreases take - k,
            {
                self.buffer[self.buffered + k] = data[k];
                k += 1;
            }
            self.buffered = self.buffered + take;
            self.total_bytes = self.total_bytes.wrapping_add(take as u64);
            offset = take;

            proof {
                assert(self.buffer@.subrange(0, self.buffered as int)
                    =~= prev_buf + data@.subrange(0, take as int));
            }

            if self.buffered == 64 {
                let block = self.buffer;
                compress(&mut self.state, &block);
                self.buffered = 0;
                proof {
                    assert(block@ =~= prev_buf + data@.subrange(0, take as int));
                    lemma_absorb_exact_block(
                        prev_h,
                        prev_buf,
                        prev_total,
                        data@.subrange(0, take as int),
                    );
                    assert(self.buffer@.subrange(0, 0) =~= Seq::<u8>::empty());
                    assert(self.spec_state() == spec_absorb(orig_state, data@.subrange(0, offset as int)));
                }
            } else {
                proof {
                    lemma_absorb_partial(
                        prev_h,
                        prev_buf,
                        prev_total,
                        data@.subrange(0, take as int),
                    );
                    assert(take == data_len);
                    assert(data@.subrange(0, offset as int) =~= data@);
                    assert(self.spec_state() == spec_absorb(orig_state, data@));
                }
            }
        }

        proof {
            if offset == 0 {
                assert(data@.subrange(0, 0) =~= Seq::empty());
            }
        }

        while data_len - offset >= 64
            invariant
                offset <= data_len,
                data_len == data@.len(),
                self.wf(),
                offset < data_len ==> self.buffered == 0,
                self.spec_state() == spec_absorb(orig_state, data@.subrange(0, offset as int)),
            decreases data_len - offset,
        {
            let ghost prev_h = self.state@;
            let ghost prev_total = self.total_bytes;
            let mut block = [0u8; 64];
            let mut k: usize = 0;
            while k < 64
                invariant
                    k <= 64,
                    data_len == data@.len(),
                    offset + 64 <= data@.len(),
                    block@.subrange(0, k as int) =~= data@.subrange(offset as int, (offset + k) as int),
                decreases 64 - k,
            {
                block[k] = data[offset + k];
                k += 1;
            }
            compress(&mut self.state, &block);
            self.total_bytes = self.total_bytes.wrapping_add(64u64);
            let ghost old_offset = offset;
            offset = offset + 64;

            proof {
                assert(block@ =~= data@.subrange(old_offset as int, offset as int));
                assert(self.buffer@.subrange(0, 0) =~= Seq::<u8>::empty());
                lemma_absorb_exact_block(prev_h, Seq::empty(), prev_total, block@);
                assert(Seq::<u8>::empty() + block@ =~= block@);
                lemma_absorb_concat(
                    orig_state,
                    data@.subrange(0, old_offset as int),
                    block@,
                );
                assert(data@.subrange(0, old_offset as int) + block@
                    =~= data@.subrange(0, offset as int));
            }
        }

        let rem = data_len - offset;
        if rem > 0 {
            let ghost prev_h = self.state@;
            let ghost prev_total = self.total_bytes;
            proof {
                assert(self.buffer@.subrange(0, 0) =~= Seq::<u8>::empty());
                assert(self.spec_state() == (prev_h, Seq::<u8>::empty(), prev_total));
            }
            let mut k: usize = 0;
            while k < rem
                invariant
                    self.buffered == 0,
                    rem < 64,
                    offset + rem == data_len,
                    data_len == data@.len(),
                    k <= rem,
                    self.state@ == prev_h,
                    self.total_bytes == prev_total,
                    self.buffer@.subrange(0, k as int)
                        =~= data@.subrange(offset as int, (offset + k) as int),
                decreases rem - k,
            {
                self.buffer[k] = data[offset + k];
                k += 1;
            }
            self.buffered = rem;
            self.total_bytes = self.total_bytes.wrapping_add(rem as u64);

            proof {
                let tail = data@.subrange(offset as int, data_len as int);
                assert(self.buffer@.subrange(0, rem as int) =~= tail);
                assert(Seq::<u8>::empty() + tail =~= tail);
                assert(self.spec_state() == (prev_h, Seq::<u8>::empty() + tail, prev_total.wrapping_add(rem as u64)));
                lemma_absorb_partial(prev_h, Seq::empty(), prev_total, tail);
                lemma_absorb_concat(orig_state, data@.subrange(0, offset as int), tail);
                assert(data@.subrange(0, offset as int) + tail =~= data@);
            }
        } else {
            proof {
                assert(data@.subrange(0, offset as int) =~= data@);
            }
        }
    }

    /// Finalizes and returns the 32-byte SHA-256 digest.
    pub fn finalize(mut self) -> (out: [u8; 32])
        requires
            self.wf(),
        ensures
            out@ == spec_finalize(self.spec_state()),
    {
        let ghost orig_state = self.spec_state();
        let ghost orig_h = self.state@;
        let ghost orig_buf = self.buffer@.subrange(0, self.buffered as int);
        let total_bits = self.total_bytes.wrapping_mul(8);

        self.buffer[self.buffered] = 0x80;
        self.buffered = self.buffered + 1;

        let ghost with_marker = orig_buf.push(0x80u8);
        proof {
            assert(self.buffer@.subrange(0, self.buffered as int) =~= with_marker);
        }

        if self.buffered > 56 {
            let mut i = self.buffered;
            while i < 64
                invariant
                    56 < self.buffered <= 64,
                    self.buffered <= i <= 64,
                    self.state@ == orig_h,
                    self.buffer@.subrange(0, self.buffered as int) =~= with_marker,
                    forall|j: int| self.buffered as int <= j < i as int ==> self.buffer@[j] == 0u8,
                decreases 64 - i,
            {
                self.buffer[i] = 0;
                i += 1;
            }
            let block = self.buffer;
            compress(&mut self.state, &block);
            proof {
                let pad1 = Seq::new((64 - with_marker.len()) as nat, |_j: int| 0u8);
                assert(block@ =~= with_marker + pad1);
            }
            // The buffer is cleared byte by byte: what the proof below needs of it is stated by
            // the loop, whatever the solver derives of an array literal.
            let mut z: usize = 0;
            while z < 64
                invariant
                    z <= 64,
                    forall|j: int| 0 <= j < z ==> self.buffer@[j] == 0u8,
                decreases 64 - z,
            {
                self.buffer[z] = 0;
                z += 1;
            }
            self.buffered = 0;
            proof {
                assert(self.buffer@.subrange(0, 56) =~= Seq::new(56nat, |_i: int| 0u8));
            }
        } else {
            let mut i = self.buffered;
            while i < 56
                invariant
                    self.buffered <= 56,
                    self.buffered <= i <= 56,
                    self.state@ == orig_h,
                    self.buffer@.subrange(0, self.buffered as int) =~= with_marker,
                    forall|j: int| self.buffered as int <= j < i as int ==> self.buffer@[j] == 0u8,
                decreases 56 - i,
            {
                self.buffer[i] = 0;
                i += 1;
            }
            proof {
                let pad = Seq::new((56 - with_marker.len()) as nat, |_j: int| 0u8);
                assert(self.buffer@.subrange(0, 56) =~= with_marker + pad);
            }
        }

        let ghost block_prefix = self.buffer@.subrange(0, 56);
        let ghost h1 = self.state@;
        self.buffer[56] = ((total_bits >> 56) & 0xff) as u8;
        self.buffer[57] = ((total_bits >> 48) & 0xff) as u8;
        self.buffer[58] = ((total_bits >> 40) & 0xff) as u8;
        self.buffer[59] = ((total_bits >> 32) & 0xff) as u8;
        self.buffer[60] = ((total_bits >> 24) & 0xff) as u8;
        self.buffer[61] = ((total_bits >> 16) & 0xff) as u8;
        self.buffer[62] = ((total_bits >> 8) & 0xff) as u8;
        self.buffer[63] = (total_bits & 0xff) as u8;

        let block = self.buffer;
        compress(&mut self.state, &block);

        proof {
            let (spec_h1, spec_prefix) = if with_marker.len() > 56 {
                let pad1 = Seq::new((64 - with_marker.len()) as nat, |_i: int| 0u8);
                (spec_compress(orig_h, with_marker + pad1), Seq::new(56nat, |_i: int| 0u8))
            } else {
                let pad = Seq::new((56 - with_marker.len()) as nat, |_i: int| 0u8);
                (orig_h, with_marker + pad)
            };
            assert(h1 =~= spec_h1);
            assert(block_prefix =~= spec_prefix);
            assert(block@ =~= spec_prefix + spec_u64_to_be_bytes(total_bits));
            assert(self.state@ =~= spec_compress(spec_h1, spec_prefix + spec_u64_to_be_bytes(total_bits)));
            assert(spec_finalize(orig_state) == spec_state_bytes(self.state@));
        }

        state_to_be_bytes(&self.state)
    }
}

fn state_to_be_bytes(state: &[u32; 8]) -> (out: [u8; 32])
    ensures
        out@ =~= spec_state_bytes(state@),
{
    let mut out = [0u8; 32];
    let mut index: usize = 0;
    while index < 8
        invariant
            index <= 8,
            forall|j: int| 0 <= j < index as int ==> (
                out@[j * 4] == ((state@[j] >> 24) & 0xff) as u8
                && out@[j * 4 + 1] == ((state@[j] >> 16) & 0xff) as u8
                && out@[j * 4 + 2] == ((state@[j] >> 8) & 0xff) as u8
                && out@[j * 4 + 3] == (state@[j] & 0xff) as u8
            ),
        decreases 8 - index,
    {
        let word = state[index];
        let off = index * 4;
        out[off] = ((word >> 24) & 0xff) as u8;
        out[off + 1] = ((word >> 16) & 0xff) as u8;
        out[off + 2] = ((word >> 8) & 0xff) as u8;
        out[off + 3] = (word & 0xff) as u8;
        index += 1;
    }
    out
}

fn compress(state: &mut [u32; 8], block: &[u8; 64])
    ensures
        final(state)@ =~= spec_compress(old(state)@, block@),
{
    let mut w = [0u32; 64];
    let mut i: usize = 0;
    while i < 16
        invariant
            i <= 16,
            forall|j: int| 0 <= j < i as int ==> w@[j] == spec_schedule_word(block@, j as nat),
        decreases 16 - i,
    {
        let off = i * 4;
        w[i] = ((block[off] as u32) << 24)
            | ((block[off + 1] as u32) << 16)
            | ((block[off + 2] as u32) << 8)
            | (block[off + 3] as u32);
        i += 1;
    }

    while i < 64
        invariant
            16 <= i <= 64,
            forall|j: int| 0 <= j < i as int ==> w@[j] == spec_schedule_word(block@, j as nat),
        decreases 64 - i,
    {
        let w15 = w[i - 15];
        let w2 = w[i - 2];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    let mut r: usize = 0;
    while r < 64
        invariant
            r <= 64,
            forall|j: int| 0 <= j < 64 ==> w@[j] == spec_schedule_word(block@, j as nat),
            (a, b, c, d, e, f, g, h) == spec_rounds(state@, block@, r as nat),
        decreases 64 - r,
    {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ROUND_CONSTANTS[r])
            .wrapping_add(w[r]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
        r += 1;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
    proof {
        reveal(spec_compress);
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::Sha256;

    fn hex(bytes: [u8; 32]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn matches_nist_sha256_vectors() {
        assert_eq!(
            hex(Sha256::new().finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex(h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighij");
        h.update(b"hijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex(h.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
