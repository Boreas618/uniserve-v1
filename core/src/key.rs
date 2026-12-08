//! Content-addressed block and storage keys.
//!
//! Key computation is a pure function in `hlse-core` with zero external dependencies. Every
//! part is length-prefixed under a domain tag so keys of distinct kinds never collide, and keys
//! produced by different writing code (such as `load/dummy` vs `load/safetensors`, or a replaced
//! kernel whose outputs are keyed by its digest) include the writing code's digest.

use std::collections::BTreeSet;
use std::fmt;

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;

#[cfg(verus_keep_ghost)]
use crate::collections::spec_hash_bytes32;
use crate::collections::{TableKey, hash_bytes32};
use crate::sha256::Sha256;
#[cfg(verus_keep_ghost)]
use crate::sha256::{lemma_absorb_concat, spec_absorb, spec_initial_state, spec_sha256};

verus! {

/// Little-endian 4-byte encoding of a `u32`.
#[verifier::opaque]
pub open spec fn spec_u32_to_le_bytes(x: u32) -> Seq<u8> {
    seq![
        (x & 0xff) as u8,
        ((x >> 8) & 0xff) as u8,
        ((x >> 16) & 0xff) as u8,
        ((x >> 24) & 0xff) as u8,
    ]
}

/// Little-endian 8-byte encoding of a `u64`.
#[verifier::opaque]
pub open spec fn spec_u64_to_le_bytes(x: u64) -> Seq<u8> {
    seq![
        (x & 0xff) as u8,
        ((x >> 8) & 0xff) as u8,
        ((x >> 16) & 0xff) as u8,
        ((x >> 24) & 0xff) as u8,
        ((x >> 32) & 0xff) as u8,
        ((x >> 40) & 0xff) as u8,
        ((x >> 48) & 0xff) as u8,
        ((x >> 56) & 0xff) as u8,
    ]
}

/// Little-endian decoding of an 8-byte sequence to `u64`.
#[verifier::opaque]
pub open spec fn spec_u64_from_le_bytes(s: Seq<u8>) -> u64 {
    (s[0] as u64)
        | ((s[1] as u64) << 8)
        | ((s[2] as u64) << 16)
        | ((s[3] as u64) << 24)
        | ((s[4] as u64) << 32)
        | ((s[5] as u64) << 40)
        | ((s[6] as u64) << 48)
        | ((s[7] as u64) << 56)
}

proof fn lemma_u64_le_roundtrip(x: u64)
    ensures
        spec_u64_to_le_bytes(x).len() == 8,
        spec_u64_from_le_bytes(spec_u64_to_le_bytes(x)) == x,
{
    reveal(spec_u64_to_le_bytes);
    reveal(spec_u64_from_le_bytes);
    let b0 = (x & 0xff) as u8;
    let b1 = ((x >> 8) & 0xff) as u8;
    let b2 = ((x >> 16) & 0xff) as u8;
    let b3 = ((x >> 24) & 0xff) as u8;
    let b4 = ((x >> 32) & 0xff) as u8;
    let b5 = ((x >> 40) & 0xff) as u8;
    let b6 = ((x >> 48) & 0xff) as u8;
    let b7 = ((x >> 56) & 0xff) as u8;
    assert(
        ((b0 as u64)
            | ((b1 as u64) << 8)
            | ((b2 as u64) << 16)
            | ((b3 as u64) << 24)
            | ((b4 as u64) << 32)
            | ((b5 as u64) << 40)
            | ((b6 as u64) << 48)
            | ((b7 as u64) << 56)) == x
    ) by (bit_vector)
        requires
            b0 == (x & 0xff) as u8,
            b1 == ((x >> 8) & 0xff) as u8,
            b2 == ((x >> 16) & 0xff) as u8,
            b3 == ((x >> 24) & 0xff) as u8,
            b4 == ((x >> 32) & 0xff) as u8,
            b5 == ((x >> 40) & 0xff) as u8,
            b6 == ((x >> 48) & 0xff) as u8,
            b7 == ((x >> 56) & 0xff) as u8,
;
}

/// A content address: the 32-byte digest of everything that determines a block's bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Key(pub [u8; 32]);

impl TableKey for Key {
    open spec fn spec_hash(self) -> u64 {
        spec_hash_bytes32(self.0@)
    }

    fn key_hash(&self) -> (res: u64) {
        hash_bytes32(&self.0)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        let mut i: usize = 0;
        while i < 32
            invariant
                0 <= i <= 32,
                forall|j: int| 0 <= j < i as int ==> self.0@[j] == other.0@[j],
            decreases 32 - i,
        {
            if self.0[i] != other.0[i] {
                return false;
            }
            i = i + 1;
        }
        proof {
            assert(self.0@ =~= other.0@);
            assert(self.0 == other.0);
        }
        true
    }
}

/// Lowercase hexadecimal ASCII character for a 4-bit nibble.
pub open spec fn spec_hex_nibble(n: u8) -> char {
    if n < 10 {
        (b'0' + n) as char
    } else {
        (b'a' + (n - 10)) as char
    }
}

fn hex_nibble(n: u8) -> (res: char)
    requires
        n < 16,
    ensures
        res == spec_hex_nibble(n),
{
    if n < 10 {
        (b'0' + n) as char
    } else {
        (b'a' + (n - 10)) as char
    }
}

impl Key {
    /// The key's lowercase hexadecimal form.
    pub fn hex(&self) -> (res: String)
        ensures
            res@.len() == 64,
            forall|i: int| 0 <= i < 32 ==> (
                res@[2 * i] == spec_hex_nibble((self.0@[i] >> 4) & 0x0f)
                && res@[2 * i + 1] == spec_hex_nibble(self.0@[i] & 0x0f)
            ),
    {
        let mut out = String::new();
        let mut i: usize = 0;
        while i < 32
            invariant
                i <= 32,
                out@.len() == 2 * i,
                forall|j: int| 0 <= j < i as int ==> (
                    out@[2 * j] == spec_hex_nibble((self.0@[j] >> 4) & 0x0f)
                    && out@[2 * j + 1] == spec_hex_nibble(self.0@[j] & 0x0f)
                ),
            decreases 32 - i,
        {
            let byte = self.0[i];
            let hi = (byte >> 4) & 0x0f;
            let lo = byte & 0x0f;
            proof {
                assert(hi < 16 && lo < 16) by (bit_vector)
                    requires
                        hi == (byte >> 4) & 0x0f,
                        lo == byte & 0x0f,
;
            }
            out.push(hex_nibble(hi));
            out.push(hex_nibble(lo));
            i += 1;
        }
        out
    }
}

/// Length-prefixed byte framing used by [`Digest`].
pub open spec fn spec_len_prefixed(part: Seq<u8>) -> Seq<u8> {
    spec_u64_to_le_bytes(part.len() as u64) + part
}

/// Encoded sequence of little-endian 64-bit numbers with a 64-bit count prefix.
pub open spec fn spec_numbers_payload(values: Seq<u64>) -> Seq<u8>
    decreases values.len(),
{
    if values.len() == 0 {
        Seq::empty()
    } else {
        spec_numbers_payload(values.drop_last()) + spec_u64_to_le_bytes(values.last())
    }
}

/// Encoded sequence of little-endian 32-bit tokens without length prefix.
pub open spec fn spec_u32_seq_le(values: Seq<u32>) -> Seq<u8>
    decreases values.len(),
{
    if values.len() == 0 {
        Seq::empty()
    } else {
        spec_u32_seq_le(values.drop_last()) + spec_u32_to_le_bytes(values.last())
    }
}

/// Length-prefixed framing is prefix-free and injective on byte sequences whose length fits in
/// `u64`: two distinct messages can never produce the same framed byte stream.
pub proof fn lemma_len_prefixed_injective(
    a: Seq<u8>,
    r1: Seq<u8>,
    b: Seq<u8>,
    r2: Seq<u8>,
)
    requires
        a.len() <= u64::MAX,
        b.len() <= u64::MAX,
        spec_len_prefixed(a) + r1 =~= spec_len_prefixed(b) + r2,
    ensures
        a =~= b,
        r1 =~= r2,
{
    lemma_u64_le_roundtrip(a.len() as u64);
    lemma_u64_le_roundtrip(b.len() as u64);
    let la = spec_u64_to_le_bytes(a.len() as u64);
    let lb = spec_u64_to_le_bytes(b.len() as u64);
    let lhs = spec_len_prefixed(a) + r1;
    let rhs = spec_len_prefixed(b) + r2;
    assert(lhs.subrange(0, 8) =~= la);
    assert(rhs.subrange(0, 8) =~= lb);
    assert(la =~= lb);
    assert(spec_u64_from_le_bytes(la) == spec_u64_from_le_bytes(lb));
    assert(a.len() == b.len());
    assert(lhs.subrange(8, 8 + a.len() as int) =~= a);
    assert(rhs.subrange(8, 8 + b.len() as int) =~= b);
    assert(a =~= b);
    assert(lhs.subrange(8 + a.len() as int, lhs.len() as int) =~= r1);
    assert(rhs.subrange(8 + b.len() as int, rhs.len() as int) =~= r2);
    assert(r1 =~= r2);
}

fn u32_le_array(v: u32) -> (res: [u8; 4])
    ensures
        res@ =~= spec_u32_to_le_bytes(v),
{
    let b0 = (v & 0xff) as u8;
    let b1 = ((v >> 8) & 0xff) as u8;
    let b2 = ((v >> 16) & 0xff) as u8;
    let b3 = ((v >> 24) & 0xff) as u8;
    let res = [b0, b1, b2, b3];
    proof {
        reveal(spec_u32_to_le_bytes);
    }
    res
}

fn u64_le_array(v: u64) -> (res: [u8; 8])
    ensures
        res@ =~= spec_u64_to_le_bytes(v),
{
    let b0 = (v & 0xff) as u8;
    let b1 = ((v >> 8) & 0xff) as u8;
    let b2 = ((v >> 16) & 0xff) as u8;
    let b3 = ((v >> 24) & 0xff) as u8;
    let b4 = ((v >> 32) & 0xff) as u8;
    let b5 = ((v >> 40) & 0xff) as u8;
    let b6 = ((v >> 48) & 0xff) as u8;
    let b7 = ((v >> 56) & 0xff) as u8;
    let res = [b0, b1, b2, b3, b4, b5, b6, b7];
    proof {
        reveal(spec_u64_to_le_bytes);
    }
    res
}

/// A SHA-256 digest of length-prefixed parts under a domain tag.
pub struct Digest {
    hasher: Sha256,
    absorbed: Ghost<Seq<u8>>,
}

impl Digest {
    /// Structural invariant: the underlying SHA-256 hasher matches absorbing `absorbed@`.
    pub closed spec fn wf(&self) -> bool {
        self.hasher.wf()
            && self.hasher.spec_state() == spec_absorb(spec_initial_state(), self.absorbed@)
    }

    /// Exact byte sequence absorbed into the underlying SHA-256 hasher.
    pub closed spec fn spec_absorbed(&self) -> Seq<u8> {
        self.absorbed@
    }

    /// Starts a new domain-separated digest tagged with `tag`.
    pub fn new(tag: &[u8]) -> (res: Self)
        ensures
            res.wf(),
            res.spec_absorbed() =~= spec_len_prefixed(tag@),
    {
        let mut digest = Self {
            hasher: Sha256::new(),
            absorbed: Ghost(Seq::empty()),
        };
        digest.bytes(tag);
        proof {
            assert(Seq::<u8>::empty() + spec_len_prefixed(tag@) =~= spec_len_prefixed(tag@));
        }
        digest
    }

    /// Absorbs a length-prefixed byte slice.
    pub fn bytes(&mut self, part: &[u8])
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_absorbed() =~= old(self).spec_absorbed() + spec_len_prefixed(part@),
    {
        let ghost prev = old(self).absorbed@;
        let len_bytes = u64_le_array(part.len() as u64);
        self.hasher.update(&len_bytes);
        self.hasher.update(part);
        self.absorbed = Ghost(prev + spec_len_prefixed(part@));
        proof {
            lemma_absorb_concat(spec_initial_state(), prev, len_bytes@);
            lemma_absorb_concat(spec_initial_state(), prev + len_bytes@, part@);
            assert((prev + len_bytes@) + part@ =~= prev + spec_len_prefixed(part@));
        }
    }

    /// Absorbs a length-prefixed UTF-8 string.
    pub fn text(&mut self, part: &str)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_absorbed()
                =~= old(self).spec_absorbed() + spec_len_prefixed(part.spec_bytes()),
    {
        self.bytes(part.as_bytes());
    }

    /// Absorbs a little-endian 64-bit integer.
    pub fn number(&mut self, value: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_absorbed()
                =~= old(self).spec_absorbed() + spec_u64_to_le_bytes(value),
    {
        let ghost prev = old(self).absorbed@;
        let bytes = u64_le_array(value);
        self.hasher.update(&bytes);
        self.absorbed = Ghost(prev + spec_u64_to_le_bytes(value));
        proof {
            lemma_absorb_concat(spec_initial_state(), prev, bytes@);
        }
    }

    /// Absorbs a length-prefixed slice of little-endian 64-bit integers.
    pub fn numbers(&mut self, values: &[u64])
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_absorbed() =~= old(self).spec_absorbed()
                + spec_u64_to_le_bytes(values@.len() as u64)
                + spec_numbers_payload(values@),
    {
        let ghost base = old(self).absorbed@ + spec_u64_to_le_bytes(values@.len() as u64);
        self.number(values.len() as u64);
        let mut i: usize = 0;
        while i < values.len()
            invariant
                i <= values@.len(),
                self.wf(),
                self.spec_absorbed() =~= base + spec_numbers_payload(values@.subrange(0, i as int)),
            decreases values@.len() - i,
        {
            let ghost prev_sub = values@.subrange(0, i as int);
            let ghost next_sub = values@.subrange(0, (i + 1) as int);
            self.number(values[i]);
            proof {
                assert(next_sub.drop_last() =~= prev_sub);
                assert(next_sub.last() == values@[i as int]);
                assert(spec_numbers_payload(next_sub)
                    =~= spec_numbers_payload(prev_sub) + spec_u64_to_le_bytes(values@[i as int]));
                assert((base + spec_numbers_payload(prev_sub)) + spec_u64_to_le_bytes(values@[i as int])
                    =~= base + spec_numbers_payload(next_sub));
            }
            i += 1;
        }
        proof {
            assert(values@.subrange(0, values@.len() as int) =~= values@);
        }
    }

    /// Finishes the digest as raw bytes.
    pub fn finish(self) -> (out: [u8; 32])
        requires
            self.wf(),
        ensures
            out@ == spec_sha256(self.spec_absorbed()),
    {
        self.hasher.finalize()
    }

    /// Finishes the digest as a [`Key`].
    pub fn key(self) -> (out: Key)
        requires
            self.wf(),
        ensures
            out.0@ == spec_sha256(self.spec_absorbed()),
    {
        Key(self.finish())
    }
}

/// Exact preimage hashed by [`page_seed`].
pub open spec fn spec_page_seed_input(identity: Seq<u8>) -> Seq<u8> {
    spec_len_prefixed(b"hlse-page-seed"@) + spec_len_prefixed(identity)
}

/// Exact preimage hashed by [`page_seed_with_writer`].
pub open spec fn spec_page_seed_with_writer_input(identity: Seq<u8>, writer_digest: Seq<u8>) -> Seq<u8> {
    spec_len_prefixed(b"hlse-page-seed-writer"@)
        + spec_len_prefixed(identity)
        + spec_len_prefixed(writer_digest)
}

/// Exact preimage hashed by [`weight`].
pub open spec fn spec_weight_input(canonical: Seq<u8>) -> Seq<u8> {
    spec_len_prefixed(b"hlse-retained-weight"@) + spec_len_prefixed(canonical)
}

/// Exact preimage hashed by [`weight_with_writer`].
pub open spec fn spec_weight_with_writer_input(canonical: Seq<u8>, writer_digest: Seq<u8>) -> Seq<u8> {
    spec_len_prefixed(b"hlse-retained-weight-writer"@)
        + spec_len_prefixed(canonical)
        + spec_len_prefixed(writer_digest)
}

/// Exact preimage hashed by [`keyed_by_writer`].
pub open spec fn spec_keyed_by_writer_input(content: Seq<u8>, writer_digest: Seq<u8>) -> Seq<u8> {
    spec_len_prefixed(b"hlse-writer-key"@)
        + spec_len_prefixed(content)
        + spec_len_prefixed(writer_digest)
}

/// Exact preimage hashed by [`page_key`].
pub open spec fn spec_page_key_input(
    parent: Seq<u8>,
    group: u32,
    channel: u8,
    tokens: Seq<u32>,
) -> Seq<u8> {
    parent
        + spec_u32_to_le_bytes(group)
        + seq![channel]
        + spec_u64_to_le_bytes(tokens.len() as u64)
        + spec_u32_seq_le(tokens)
}

/// Distinct `(identity, writer_digest)` inputs always produce distinct SHA-256 preimages in
/// [`page_seed_with_writer`], proving the writer digest is strictly incorporated.
pub proof fn lemma_page_seed_with_writer_injective(
    id1: Seq<u8>,
    w1: Seq<u8>,
    id2: Seq<u8>,
    w2: Seq<u8>,
)
    requires
        id1.len() <= u64::MAX,
        w1.len() <= u64::MAX,
        id2.len() <= u64::MAX,
        w2.len() <= u64::MAX,
        spec_page_seed_with_writer_input(id1, w1) =~= spec_page_seed_with_writer_input(id2, w2),
    ensures
        id1 =~= id2,
        w1 =~= w2,
{
    let tag = b"hlse-page-seed-writer"@;
    let r1 = spec_len_prefixed(id1) + spec_len_prefixed(w1);
    let r2 = spec_len_prefixed(id2) + spec_len_prefixed(w2);
    assert(spec_len_prefixed(tag) + r1 =~= spec_page_seed_with_writer_input(id1, w1));
    assert(spec_len_prefixed(tag) + r2 =~= spec_page_seed_with_writer_input(id2, w2));
    lemma_len_prefixed_injective(tag, r1, tag, r2);
    lemma_len_prefixed_injective(id1, spec_len_prefixed(w1), id2, spec_len_prefixed(w2));
    lemma_len_prefixed_injective(w1, Seq::empty(), w2, Seq::empty());
}

/// [`page_seed`] and [`page_seed_with_writer`] occupy disjoint preimage domains.
pub proof fn lemma_page_seed_domains_disjoint(id1: Seq<u8>, id2: Seq<u8>, writer_digest: Seq<u8>)
    requires
        id1.len() <= u64::MAX,
        id2.len() <= u64::MAX,
        writer_digest.len() <= u64::MAX,
    ensures
        !(spec_page_seed_input(id1) =~= spec_page_seed_with_writer_input(id2, writer_digest)),
{
    if spec_page_seed_input(id1) =~= spec_page_seed_with_writer_input(id2, writer_digest) {
        let t1 = b"hlse-page-seed"@;
        let t2 = b"hlse-page-seed-writer"@;
        let r1 = spec_len_prefixed(id1);
        let r2 = spec_len_prefixed(id2) + spec_len_prefixed(writer_digest);
        assert(spec_len_prefixed(t1) + r1 =~= spec_page_seed_input(id1));
        assert(spec_len_prefixed(t2) + r2 =~= spec_page_seed_with_writer_input(id2, writer_digest));
        lemma_len_prefixed_injective(t1, r1, t2, r2);
        assert(t1.len() != t2.len());
    }
}

/// Distinct `(canonical, writer_digest)` inputs produce distinct SHA-256 preimages in
/// [`weight_with_writer`].
pub proof fn lemma_weight_with_writer_injective(
    c1: Seq<u8>,
    w1: Seq<u8>,
    c2: Seq<u8>,
    w2: Seq<u8>,
)
    requires
        c1.len() <= u64::MAX,
        w1.len() <= u64::MAX,
        c2.len() <= u64::MAX,
        w2.len() <= u64::MAX,
        spec_weight_with_writer_input(c1, w1) =~= spec_weight_with_writer_input(c2, w2),
    ensures
        c1 =~= c2,
        w1 =~= w2,
{
    let tag = b"hlse-retained-weight-writer"@;
    let r1 = spec_len_prefixed(c1) + spec_len_prefixed(w1);
    let r2 = spec_len_prefixed(c2) + spec_len_prefixed(w2);
    assert(spec_len_prefixed(tag) + r1 =~= spec_weight_with_writer_input(c1, w1));
    assert(spec_len_prefixed(tag) + r2 =~= spec_weight_with_writer_input(c2, w2));
    lemma_len_prefixed_injective(tag, r1, tag, r2);
    lemma_len_prefixed_injective(c1, spec_len_prefixed(w1), c2, spec_len_prefixed(w2));
    lemma_len_prefixed_injective(w1, Seq::empty(), w2, Seq::empty());
}

/// Computes the page seed of a cache group from its mathematical identity (`identity`).
pub fn page_seed(identity: &Key) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_page_seed_input(identity.0@)),
{
    let mut digest = Digest::new(b"hlse-page-seed");
    digest.bytes(&identity.0);
    digest.key()
}

/// Computes a page seed that also carries the digest of the code writing the block,
/// ensuring blocks written by distinct kernels (such as `mock`
/// dummy weights vs real weights) never share a key.
pub fn page_seed_with_writer(identity: &Key, writer_digest: &[u8]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_page_seed_with_writer_input(identity.0@, writer_digest@)),
{
    let mut digest = Digest::new(b"hlse-page-seed-writer");
    digest.bytes(&identity.0);
    digest.bytes(writer_digest);
    digest.key()
}

/// Computes the root of a request's page chain in a group of seed `seed`, optionally isolated
/// by `isolation`.
pub fn page_root(seed: &Key, isolation: Option<u64>) -> (res: Key)
    ensures
        res.0@ == spec_sha256(
            spec_len_prefixed(b"hlse-page-root"@)
                + spec_len_prefixed(seed.0@)
                + match isolation {
                    Some(k) => spec_u64_to_le_bytes(1u64) + spec_u64_to_le_bytes(k),
                    None => spec_u64_to_le_bytes(0u64),
                },
        ),
{
    let mut digest = Digest::new(b"hlse-page-root");
    digest.bytes(&seed.0);
    match isolation {
        Some(key) => {
            digest.number(1);
            digest.number(key);
        }
        None => digest.number(0),
    }
    proof {
        let base = spec_len_prefixed(b"hlse-page-root"@) + spec_len_prefixed(seed.0@);
        match isolation {
            Some(k) => {
                assert((base + spec_u64_to_le_bytes(1u64)) + spec_u64_to_le_bytes(k)
                    =~= base + (spec_u64_to_le_bytes(1u64) + spec_u64_to_le_bytes(k)));
            }
            None => {}
        }
    }
    digest.key()
}

fn leading_u64(digest: &[u8; 32]) -> (res: u64)
    ensures
        res == spec_u64_from_le_bytes(digest@.subrange(0, 8)),
{
    proof {
        reveal(spec_u64_from_le_bytes);
    }
    (digest[0] as u64)
        | ((digest[1] as u64) << 8)
        | ((digest[2] as u64) << 16)
        | ((digest[3] as u64) << 24)
        | ((digest[4] as u64) << 32)
        | ((digest[5] as u64) << 40)
        | ((digest[6] as u64) << 48)
        | ((digest[7] as u64) << 56)
}

/// Computes the tenant/adapter isolation key for a request's page chain.
///
/// Truncates SHA-256 to 64 bits (32-bit birthday collision bound: ~6.5e4 distinct active
/// `(salt, adapter)` identities have collision probability ~1e-10).
pub fn isolation(salt: Option<&str>, adapter: Option<&str>) -> (res: Option<u64>)
    ensures
        (salt.is_none() && adapter.is_none()) <==> res.is_none(),
{
    if salt.is_none() && adapter.is_none() {
        return None;
    }
    let mut digest = Digest::new(b"hlse-isolation");
    match salt {
        Some(text) => {
            digest.number(1);
            digest.text(text);
        }
        None => digest.number(0),
    }
    match adapter {
        Some(text) => {
            digest.number(1);
            digest.text(text);
        }
        None => digest.number(0),
    }
    let digest = digest.finish();
    Some(leading_u64(&digest))
}

/// Computes the key of a page of `tokens` chained after `parent` in `group` and `channel`.
pub fn page_key(parent: &Key, group: u32, channel: u8, tokens: &[u32]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_page_key_input(parent.0@, group, channel, tokens@)),
{
    let mut digest = Sha256::new();
    digest.update(&parent.0);
    let group_bytes = u32_le_array(group);
    digest.update(&group_bytes);
    let channel_bytes = [channel];
    digest.update(&channel_bytes);
    let len_bytes = u64_le_array(tokens.len() as u64);
    digest.update(&len_bytes);

    let ghost prefix = parent.0@ + group_bytes@ + channel_bytes@ + len_bytes@;
    proof {
        lemma_absorb_concat(spec_initial_state(), parent.0@, group_bytes@);
        lemma_absorb_concat(spec_initial_state(), parent.0@ + group_bytes@, channel_bytes@);
        lemma_absorb_concat(
            spec_initial_state(),
            parent.0@ + group_bytes@ + channel_bytes@,
            len_bytes@,
        );
        assert(digest.spec_state() == spec_absorb(spec_initial_state(), prefix));
    }

    let mut i: usize = 0;
    while i < tokens.len()
        invariant
            i <= tokens@.len(),
            digest.wf(),
            digest.spec_state() == spec_absorb(
                spec_initial_state(),
                prefix + spec_u32_seq_le(tokens@.subrange(0, i as int)),
            ),
        decreases tokens@.len() - i,
    {
        let ghost prev_sub = tokens@.subrange(0, i as int);
        let ghost next_sub = tokens@.subrange(0, (i + 1) as int);
        let tb = u32_le_array(tokens[i]);
        digest.update(&tb);
        proof {
            assert(next_sub.drop_last() =~= prev_sub);
            assert(next_sub.last() == tokens@[i as int]);
            assert(spec_u32_seq_le(next_sub) =~= spec_u32_seq_le(prev_sub) + tb@);
            lemma_absorb_concat(
                spec_initial_state(),
                prefix + spec_u32_seq_le(prev_sub),
                tb@,
            );
            assert((prefix + spec_u32_seq_le(prev_sub)) + tb@
                =~= prefix + spec_u32_seq_le(next_sub));
        }
        i += 1;
    }

    proof {
        assert(tokens@.subrange(0, tokens@.len() as int) =~= tokens@);
        assert(prefix + spec_u32_seq_le(tokens@)
            =~= spec_page_key_input(parent.0@, group, channel, tokens@));
    }
    Key(digest.finalize())
}

/// Binds any content key to the digest of the code that wrote it.
pub fn keyed_by_writer(content: &Key, writer_digest: &[u8]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_keyed_by_writer_input(content.0@, writer_digest@)),
{
    let mut digest = Digest::new(b"hlse-writer-key");
    digest.bytes(&content.0);
    digest.bytes(writer_digest);
    digest.key()
}

/// Computes the key a retained weight is held under from its canonical text.
pub fn weight(canonical: &str) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_weight_input(canonical.spec_bytes())),
{
    let mut digest = Digest::new(b"hlse-retained-weight");
    digest.text(canonical);
    digest.key()
}

/// Computes a retained weight key that incorporates the digest of the `load` kernel that wrote it,
/// separating dummy-filled weights from checkpoint-loaded weights.
pub fn weight_with_writer(canonical: &str, writer_digest: &[u8]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_weight_with_writer_input(canonical.spec_bytes(), writer_digest@)),
{
    let mut digest = Digest::new(b"hlse-retained-weight-writer");
    digest.text(canonical);
    digest.bytes(writer_digest);
    digest.key()
}

/// Computes the per-device key for a copy of `weight` on device `device_id`.
pub fn device_weight(weight: &Key, device_id: &[u8; 16]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(
            spec_len_prefixed(b"hlse-device-weight"@)
                + spec_len_prefixed(weight.0@)
                + spec_len_prefixed(device_id@),
        ),
{
    let mut digest = Digest::new(b"hlse-device-weight");
    digest.bytes(&weight.0);
    digest.bytes(device_id);
    digest.key()
}

/// Computes the key of a private storage created by `(deployment, group, rank)` in `epoch`.
pub fn exclusive(
    deployment: &str,
    group: &str,
    rank: u32,
    name: &str,
    bytes: u64,
    device_id: &[u8; 16],
    epoch: u64,
) -> (res: Key)
    ensures
        res.0@ == spec_sha256(
            spec_len_prefixed(b"hlse-exclusive-storage"@)
                + spec_len_prefixed(deployment.spec_bytes())
                + spec_len_prefixed(group.spec_bytes())
                + spec_len_prefixed(name.spec_bytes())
                + spec_u64_to_le_bytes(rank as u64)
                + spec_u64_to_le_bytes(epoch)
                + spec_u64_to_le_bytes(bytes)
                + spec_len_prefixed(device_id@),
        ),
{
    let mut digest = Digest::new(b"hlse-exclusive-storage");
    digest.text(deployment);
    digest.text(group);
    digest.text(name);
    digest.number(rank as u64);
    digest.number(epoch);
    digest.number(bytes);
    digest.bytes(device_id);
    digest.key()
}

/// Computes the content key of an encoder output.
pub fn encoder_output(name: &str, identity: &str, inputs: &[u8; 32]) -> (res: [u8; 32])
    ensures
        res@ == spec_sha256(
            spec_len_prefixed(b"encoder-output"@)
                + spec_len_prefixed(name.spec_bytes())
                + spec_len_prefixed(identity.spec_bytes())
                + spec_len_prefixed(inputs@),
        ),
{
    let mut digest = Digest::new(b"encoder-output");
    digest.text(name);
    digest.text(identity);
    digest.bytes(inputs);
    digest.finish()
}

/// Computes the key of one page of an encoder output.
pub fn encoder_page(content: &[u8; 32], page: u32) -> (res: Key)
    ensures
        res.0@ == spec_sha256(
            spec_len_prefixed(b"encoder-page"@)
                + spec_len_prefixed(content@)
                + spec_u64_to_le_bytes(page as u64),
        ),
{
    let mut digest = Digest::new(b"encoder-page");
    digest.bytes(content);
    digest.number(page as u64);
    digest.key()
}

/// Verified core of [`latent_seed`]: hashes already-sorted distinct identities.
///
/// Truncates SHA-256 to 64 bits (32-bit birthday collision bound across distinct identity sets).
fn latent_seed_sorted(distinct: &[&str]) -> (res: Option<u64>)
    ensures
        distinct@.len() == 0 <==> res.is_none(),
{
    if distinct.is_empty() {
        return None;
    }
    let mut digest = Digest::new(b"hlse-latent-seed");
    let mut i: usize = 0;
    while i < distinct.len()
        invariant
            i <= distinct@.len(),
            digest.wf(),
        decreases distinct@.len() - i,
    {
        digest.text(distinct[i]);
        i += 1;
    }
    let digest = digest.finish();
    Some(leading_u64(&digest))
}

/// Computes the digest of a trajectory's values after `steps` steps.
pub fn latent_content(seed: u64, trajectory: u64, steps: u32) -> (res: [u8; 32])
    ensures
        res@ == spec_sha256(
            spec_len_prefixed(b"hlse-latent-content"@)
                + spec_u64_to_le_bytes(seed)
                + spec_u64_to_le_bytes(trajectory)
                + spec_u64_to_le_bytes(steps as u64),
        ),
{
    let mut digest = Digest::new(b"hlse-latent-content");
    digest.number(seed);
    digest.number(trajectory);
    digest.number(steps as u64);
    digest.finish()
}

} // verus!

impl fmt::Debug for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Key({})", self.hex())
    }
}

/// Computes the seed for trajectory state from the distinct weight identities that compute it.
pub fn latent_seed<'a>(identities: impl IntoIterator<Item = &'a str>) -> Option<u64> {
    let distinct: BTreeSet<&str> = identities.into_iter().collect();
    let ordered: Vec<&str> = distinct.into_iter().collect();
    latent_seed_sorted(&ordered)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(seed: &Key, iso: Option<u64>, pages: &[&[u32]]) -> Vec<Key> {
        let mut parent = page_root(seed, iso);
        pages
            .iter()
            .map(|tokens| {
                parent = page_key(&parent, 0, 0, tokens);
                parent
            })
            .collect()
    }

    #[test]
    fn a_page_key_names_its_whole_prefix() {
        let seed = page_seed(&Key([1; 32]));
        let first = chain(&seed, None, &[&[1, 2], &[3, 4]]);
        assert_eq!(first, chain(&seed, None, &[&[1, 2], &[3, 4]]));
        let other = chain(&seed, None, &[&[9, 2], &[3, 4]]);
        assert_ne!(first[1], other[1]);
        let root = page_root(&seed, None);
        assert_ne!(
            page_key(&root, 0, 0, &[1, 2]),
            page_key(&root, 1, 0, &[1, 2])
        );
        assert_ne!(
            page_key(&root, 0, 0, &[1, 2]),
            page_key(&root, 0, 1, &[1, 2])
        );
    }

    #[test]
    fn writer_code_digest_partitions_weight_and_page_keys() {
        let base = Key([3; 32]);
        assert_ne!(
            page_seed_with_writer(&base, b"load/safetensors"),
            page_seed_with_writer(&base, b"load/dummy")
        );
        assert_ne!(
            weight_with_writer("layer.0.q_proj", b"load/safetensors"),
            weight_with_writer("layer.0.q_proj", b"load/dummy")
        );
        assert_ne!(
            keyed_by_writer(&base, b"kernel-a"),
            keyed_by_writer(&base, b"kernel-b")
        );
    }

    #[test]
    fn a_seed_and_an_isolation_key_part_the_pages() {
        let pages: &[&[u32]] = &[&[1, 2]];
        let seed = page_seed(&Key([1; 32]));
        let keys = chain(&seed, None, pages);
        assert_ne!(keys, chain(&page_seed(&Key([2; 32])), None, pages));
        assert_ne!(keys, chain(&seed, Some(7), pages));
        assert_ne!(chain(&seed, Some(7), pages), chain(&seed, Some(8), pages));
    }

    #[test]
    fn a_salt_and_an_adapter_isolate_apart() {
        assert_eq!(isolation(None, None), None);
        let salt = isolation(Some("tenant"), None);
        let adapter = isolation(None, Some("tenant"));
        let both = isolation(Some("tenant"), Some("tenant"));
        assert!(salt.is_some() && adapter.is_some() && both.is_some());
        assert_ne!(salt, adapter);
        assert_ne!(salt, both);
        assert_ne!(adapter, both);
        assert_eq!(salt, isolation(Some("tenant"), None));
    }

    #[test]
    fn state_of_different_kinds_never_shares_a_key() {
        let content = [7_u8; 32];
        assert_ne!(encoder_page(&content, 0), weight("blob:abc"));
        assert_ne!(
            encoder_output("vision", "id", &content),
            latent_content(1, 2, 3)
        );
        assert_ne!(device_weight(&weight("a"), &[0; 16]), weight("a"));
        assert_ne!(
            device_weight(&weight("a"), &[0; 16]),
            device_weight(&weight("a"), &[1; 16])
        );
    }

    #[test]
    fn a_latent_seed_names_the_distinct_identities() {
        assert_eq!(latent_seed([]), None);
        assert_eq!(latent_seed(["a", "b"]), latent_seed(["b", "a", "a"]));
        assert_ne!(latent_seed(["a"]), latent_seed(["b"]));
    }
}
