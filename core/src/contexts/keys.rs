//! The SHA-256 chain keys of the context layer's shared blocks.
//!
//! A request's record is chained block by block: `chain[0]` is the root of the request's
//! isolation key (its salt: an adapter's identity, a client's cache salt) and `chain[k]` is
//! the [`page_key`] of `chain[k - 1]` over the record's `k`-th block of tokens and the rows of
//! the prompt's inputs that lie in it ([`Placeholder`]), so the chain value of a prefix is
//! computed once per block and a key never holds its tokens. A block's tokens at an input's rows
//! are the placeholder its prompt's text stands at them; the input's digest and the rows of it
//! the block holds key it, as vLLM keys a block by the `mm_hash` of each input it overlaps
//! (`extra_keys`), so two prompts whose text is the same and whose inputs differ share no block. The key of a
//! block (or snapshot) is the digest of the declaration's version, the context, the key's form,
//! the chain value of the prefix it covers (a `content` block's own tokens and rows chained from
//! the same root), and the tokens past the block a context declared `after` depends on. Every
//! key thus covers the salt: requests of different salts never name the same block (C15
//! `SaltIsolated`).
//!
//! Named backend assumption H1: these digests do not collide. Every comparison of keys in the
//! layer compares digests; the layer's proofs keep each shared position a request maps in a
//! block whose digest equals the digest of the request's own key for it, and H1 makes that the
//! block of the request's own prefix.

use vstd::prelude::*;

use crate::collections::TableKey;
use crate::key::{Digest, Key, page_key};
#[cfg(verus_keep_ghost)]
use crate::key::{spec_len_prefixed, spec_page_key_input, spec_u64_to_le_bytes};
#[cfg(verus_keep_ghost)]
use crate::sha256::spec_sha256;

use super::types::*;

verus! {

/// The chain value of the empty prefix of a request of isolation key `salt`.
pub open spec fn spec_chain_root(salt: Seq<u8>) -> Seq<u8> {
    spec_sha256(spec_len_prefixed(b"evoserve-context-chain"@) + spec_len_prefixed(salt))
}

/// The two words of `x`: its low and high 32 bits.
pub open spec fn spec_words(x: int) -> Seq<u32> {
    seq![(x as u64) as u32, ((x as u64) >> 32u64) as u32]
}

/// The 32 words of a digest, one per byte.
pub open spec fn spec_digest_words(d: Key) -> Seq<u32> {
    Seq::new(32, |i: int| d.0@[i] as u32)
}

/// The words placeholder `p` adds to the key of the block of positions `[lo, hi)`: where its
/// rows start in the block, the first of its rows there, how many, and its input's digest; none
/// when no row of it lies in the block.
pub open spec fn spec_overlap(p: Placeholder, lo: int, hi: int) -> Seq<u32> {
    let from = if (p.offset as int) > lo { p.offset as int } else { lo };
    let end = p.offset as int + p.length as int;
    let to = if end < hi { end } else { hi };
    if from < to {
        spec_words(from - lo) + spec_words(from - p.offset as int) + spec_words(to - from)
            + spec_digest_words(p.digest)
    } else {
        Seq::empty()
    }
}

/// The words the placeholders `x` add to the key of the block of positions `[lo, hi)`, in the
/// order of `x`.
pub open spec fn spec_rows(x: Seq<Placeholder>, lo: int, hi: int) -> Seq<u32>
    decreases x.len(),
{
    if x.len() == 0 {
        Seq::empty()
    } else {
        spec_rows(x.drop_last(), lo, hi) + spec_overlap(x.last(), lo, hi)
    }
}

/// What block `k` (1-based, `b` positions) of the record `s` with placeholders `x` chains: its
/// tokens and the rows of `x` in it. A block with no row is its tokens alone.
pub open spec fn spec_block_words(s: Seq<Token>, x: Seq<Placeholder>, k: nat, b: nat) -> Seq<u32> {
    s.subrange(((k - 1) * b) as int, (k * b) as int)
        + spec_rows(x, ((k - 1) * b) as int, (k * b) as int)
}

/// The chain value under `salt` of the first `k` blocks of `s` (`b` tokens each), whose inputs
/// stand at the placeholders `x`.
pub open spec fn spec_chain(salt: Seq<u8>, s: Seq<Token>, x: Seq<Placeholder>, k: nat, b: nat) -> Seq<u8>
    decreases k,
{
    if k == 0 {
        spec_chain_root(salt)
    } else {
        spec_sha256(spec_page_key_input(spec_chain(salt, s, x, (k - 1) as nat, b), 0, 0, spec_block_words(s, x, k, b)))
    }
}

pub open spec fn spec_form_tag(form: KeyForm) -> u64 {
    match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
        KeyForm::Tail => 3,
    }
}

/// The digest of a key: its version, context and form, the chain value of the prefix it
/// covers, and the `tail` tokens past that prefix it covers too.
pub open spec fn spec_final(ver: nat, ctx: nat, form: KeyForm, chain: Seq<u8>, tail: Seq<Token>) -> Seq<u8> {
    let x = spec_sha256(spec_page_key_input(chain, 0, 1, tail));
    spec_sha256(
        spec_len_prefixed(b"evoserve-context-key"@)
            + spec_u64_to_le_bytes(ver as u64)
            + spec_u64_to_le_bytes(ctx as u64)
            + spec_u64_to_le_bytes(spec_form_tag(form))
            + spec_len_prefixed(x),
    )
}

/// The digest of block `k` (0-based) of an appended context over the record `s` with
/// placeholders `x` of a request of isolation key `salt`: with `content` its own tokens and
/// rows, else the chain of the prefix through it and the `after` tokens past it
/// (`spec::block_key_spec`), each chained from `salt`'s root.
pub open spec fn spec_block_digest(
    ver: nat,
    c: nat,
    by_content: bool,
    after: nat,
    salt: Seq<u8>,
    s: Seq<Token>,
    x: Seq<Placeholder>,
    k: int,
    b: nat,
) -> Seq<u8> {
    if by_content {
        spec_final(
            ver,
            c,
            KeyForm::Content,
            spec_sha256(spec_page_key_input(spec_chain_root(salt), 0, 0, spec_block_words(s, x, (k + 1) as nat, b))),
            Seq::empty(),
        )
    } else {
        spec_final(
            ver,
            c,
            KeyForm::Prefix,
            spec_chain(salt, s, x, (k + 1) as nat, b),
            s.subrange((k + 1) * b, (k + 1) * b + after),
        )
    }
}

/// The digest of the snapshot of an overwritten context at block-aligned depth `d` of a request
/// of isolation key `salt` (`spec::snap_key_spec`).
pub open spec fn spec_snap_digest(
    ver: nat,
    c: nat,
    salt: Seq<u8>,
    s: Seq<Token>,
    x: Seq<Placeholder>,
    d: int,
    b: nat,
) -> Seq<u8> {
    spec_final(ver, c, KeyForm::Snapshot, spec_chain(salt, s, x, (d / (b as int)) as nat, b), Seq::empty())
}

/// The digest of the tail of an appended context at depth `e` (inside a block) of a request of
/// isolation key `salt` (`spec::tail_key_spec`): the chain value of the full blocks below `e`,
/// which carries the salt's root as every block key does, and the tokens and rows of the
/// partial block `[(e / b) * b, e)`, under the tail's own form, so that it names no block key's
/// digest and no key is chained from it.
pub open spec fn spec_tail_digest(
    ver: nat,
    c: nat,
    salt: Seq<u8>,
    s: Seq<Token>,
    x: Seq<Placeholder>,
    e: int,
    b: nat,
) -> Seq<u8> {
    let lo = (e / (b as int)) * (b as int);
    spec_final(
        ver,
        c,
        KeyForm::Tail,
        spec_chain(salt, s, x, (e / (b as int)) as nat, b),
        s.subrange(lo, e) + spec_rows(x, lo, e),
    )
}

/// The chain value of a prefix depends on the salt and the prefix (and the placeholders) alone.
pub proof fn lemma_chain_prefix(salt: Seq<u8>, s1: Seq<Token>, s2: Seq<Token>, x: Seq<Placeholder>, k: nat, b: nat)
    requires
        (k * b) as int <= s1.len(),
        (k * b) as int <= s2.len(),
        s1.subrange(0, (k * b) as int) =~= s2.subrange(0, (k * b) as int),
    ensures
        spec_chain(salt, s1, x, k, b) == spec_chain(salt, s2, x, k, b),
    decreases k,
{
    if k > 0 {
        let p = (k - 1) as nat;
        assert((p * b) as int <= (k * b) as int) by (nonlinear_arith)
            requires p + 1 == k;
        assert forall|i: int| 0 <= i < (p * b) as int implies s1[i] == s2[i] by {
            assert(s1.subrange(0, (k * b) as int)[i] == s2.subrange(0, (k * b) as int)[i]);
        };
        assert(s1.subrange(0, (p * b) as int) =~= s2.subrange(0, (p * b) as int));
        lemma_chain_prefix(salt, s1, s2, x, p, b);
        assert forall|i: int| 0 <= i < (k * b) as int - (p * b) as int implies
            #[trigger] s1.subrange((p * b) as int, (k * b) as int)[i] == s2.subrange((p * b) as int, (k * b) as int)[i]
        by {
            assert(s1.subrange(0, (k * b) as int)[(p * b) as int + i] == s2.subrange(0, (k * b) as int)[(p * b) as int + i]);
        };
        assert(s1.subrange((p * b) as int, (k * b) as int) =~= s2.subrange((p * b) as int, (k * b) as int));
        assert(spec_block_words(s1, x, k, b) == spec_block_words(s2, x, k, b));
    }
}

/// The chain value of the empty prefix of a request of isolation key `salt`.
pub(crate) fn chain_root(salt: &[u8]) -> (res: Key)
    ensures
        res.0@ == spec_chain_root(salt@),
{
    let mut digest = Digest::new(b"evoserve-context-chain");
    digest.bytes(salt);
    digest.key()
}

/// Appends the two words of `x` (`spec_words`).
fn push_words(out: &mut Vec<u32>, x: usize)
    ensures
        final(out)@ == old(out)@ + spec_words(x as int),
{
    out.push(x as u32);
    out.push(((x as u64) >> 32u64) as u32);
    proof {
        assert(final(out)@ =~= old(out)@ + spec_words(x as int));
    }
}

/// The words placeholder `p` adds to the key of the block `[lo, hi)` (`spec_overlap`), appended
/// to `out`.
fn push_overlap(out: &mut Vec<u32>, p: &Placeholder, lo: usize, hi: usize)
    ensures
        final(out)@ == old(out)@ + spec_overlap(*p, lo as int, hi as int),
{
    let from = if p.offset > lo { p.offset } else { lo };
    // The end of the placeholder's rows, saturated: no block reaches past `usize::MAX`.
    let end = if p.length > usize::MAX - p.offset { usize::MAX } else { p.offset + p.length };
    let to = if end < hi { end } else { hi };
    if from < to {
        let ghost start = out@;
        push_words(out, from - lo);
        push_words(out, from - p.offset);
        push_words(out, to - from);
        let mut i: usize = 0;
        while i < 32
            invariant
                i <= 32,
                out@ == start + spec_words(from - lo) + spec_words(from - p.offset)
                    + spec_words(to - from) + spec_digest_words(p.digest).subrange(0, i as int),
            decreases 32 - i,
        {
            out.push(p.digest.0[i] as u32);
            i += 1;
            proof {
                let w = spec_digest_words(p.digest);
                assert(w.subrange(0, i as int) =~= w.subrange(0, (i - 1) as int).push(p.digest.0@[(i - 1) as int] as u32));
            }
        }
        proof {
            assert(spec_digest_words(p.digest).subrange(0, 32) =~= spec_digest_words(p.digest));
            assert(final(out)@ =~= old(out)@ + spec_overlap(*p, lo as int, hi as int));
        }
    } else {
        proof {
            assert(final(out)@ =~= old(out)@ + spec_overlap(*p, lo as int, hi as int));
        }
    }
}

/// The words the placeholders `x` add to the key of the block `[lo, hi)` (`spec_rows`).
pub(crate) fn rows_of(x: &[Placeholder], lo: usize, hi: usize) -> (res: Vec<u32>)
    ensures
        res@ == spec_rows(x@, lo as int, hi as int),
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x@.len(),
            out@ == spec_rows(x@.subrange(0, i as int), lo as int, hi as int),
        decreases x@.len() - i,
    {
        push_overlap(&mut out, &x[i], lo, hi);
        i += 1;
        proof {
            let y = x@.subrange(0, i as int);
            assert(y.drop_last() =~= x@.subrange(0, (i - 1) as int));
            assert(y.last() == x@[(i - 1) as int]);
        }
    }
    proof {
        assert(x@.subrange(0, x@.len() as int) =~= x@);
    }
    out
}

/// The words block `[lo, hi)` of `s` chains (`spec_block_words`): its tokens and the rows of
/// `x` in it.
fn block_words(s: &[Token], x: &[Placeholder], lo: usize, hi: usize) -> (res: Vec<u32>)
    requires
        lo <= hi <= s@.len(),
    ensures
        res@ == s@.subrange(lo as int, hi as int) + spec_rows(x@, lo as int, hi as int),
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = lo;
    while i < hi
        invariant
            lo <= i <= hi <= s@.len(),
            out@ == s@.subrange(lo as int, i as int),
        decreases hi - i,
    {
        out.push(s[i]);
        i += 1;
        proof {
            assert(out@ =~= s@.subrange(lo as int, i as int));
        }
    }
    let rows = rows_of(x, lo, hi);
    let mut j: usize = 0;
    let ghost tokens = out@;
    while j < rows.len()
        invariant
            j <= rows@.len(),
            out@ == tokens + rows@.subrange(0, j as int),
        decreases rows@.len() - j,
    {
        out.push(rows[j]);
        j += 1;
        proof {
            assert(out@ =~= tokens + rows@.subrange(0, j as int));
        }
    }
    proof {
        assert(rows@.subrange(0, rows@.len() as int) =~= rows@);
    }
    out
}

/// The chain value after `prev` and block `k` (1-based) of `s` with placeholders `x`.
fn chain_next(prev: &Key, s: &[Token], x: &[Placeholder], k: usize, b: usize) -> (res: Key)
    requires
        b >= 1,
        k >= 1,
        k * b <= s@.len(),
    ensures
        res.0@ == spec_sha256(spec_page_key_input(prev.0@, 0, 0, spec_block_words(s@, x@, k as nat, b as nat))),
{
    let len = s.len();
    proof {
        assert(s@.len() == len);
        assert((k - 1) * b <= k * b) by (nonlinear_arith)
            requires k >= 1, b >= 1;
    }
    let words = block_words(s, x, (k - 1) * b, k * b);
    proof {
        assert(((k - 1) * b) as int == (((k - 1) as nat) * (b as nat)) as int);
    }
    page_key(prev, 0, 0, words.as_slice())
}

/// The digest of a key (`spec_final`).
pub(crate) fn final_digest(ver: usize, ctx: usize, form: KeyForm, chain: &Key, tail: &[Token]) -> (res: Key)
    ensures
        res.0@ == spec_final(ver as nat, ctx as nat, form, chain.0@, tail@),
{
    let x = page_key(chain, 0, 1, tail);
    let tag: u64 = match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
        KeyForm::Tail => 3,
    };
    let mut digest = Digest::new(b"evoserve-context-key");
    digest.number(ver as u64);
    digest.number(ctx as u64);
    digest.number(tag);
    digest.bytes(&x.0);
    let res = digest.key();
    proof {
        assert(tag == spec_form_tag(form));
    }
    res
}

/// The chain values under `salt` of every block prefix of `s` with placeholders `x`: `res[k]`
/// is `spec_chain(salt, s, x, k)` for `k` in `0 ..= s.len() / b`.
pub(crate) fn chain_of(salt: &[u8], s: &[Token], x: &[Placeholder], b: usize) -> (res: Vec<Key>)
    requires
        b >= 1,
    ensures
        res@.len() == (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < res@.len() ==> (#[trigger] res@[k]).0@ == spec_chain(salt@, s@, x@, k as nat, b as nat),
{
    let mut res: Vec<Key> = Vec::new();
    res.push(chain_root(salt));
    extend_chain(&mut res, Ghost(salt@), s, x, b);
    res
}

/// Extends `chain` (the chain values under `salt` of a prefix of `s`'s blocks) through every
/// block of `s`.
pub(crate) fn extend_chain(chain: &mut Vec<Key>, Ghost(salt): Ghost<Seq<u8>>, s: &[Token], x: &[Placeholder], b: usize)
    requires
        b >= 1,
        1 <= old(chain)@.len() <= (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < old(chain)@.len() ==>
            (#[trigger] old(chain)@[k]).0@ == spec_chain(salt, s@, x@, k as nat, b as nat),
    ensures
        final(chain)@.len() == (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < old(chain)@.len() ==> final(chain)@[k] == old(chain)@[k],
        forall|k: int| 0 <= k < final(chain)@.len() ==>
            (#[trigger] final(chain)@[k]).0@ == spec_chain(salt, s@, x@, k as nat, b as nat),
{
    let full = s.len() / b;
    while chain.len() <= full
        invariant
            b >= 1,
            full as int == (s@.len() as int) / (b as int),
            1 <= chain@.len() <= full + 1,
            forall|k: int| 0 <= k < old(chain)@.len() ==> chain@[k] == old(chain)@[k],
            forall|k: int| 0 <= k < chain@.len() ==>
                (#[trigger] chain@[k]).0@ == spec_chain(salt, s@, x@, k as nat, b as nat),
            old(chain)@.len() <= chain@.len(),
        decreases full + 1 - chain@.len(),
    {
        let k = chain.len();
        proof {
            assert((k as int) * (b as int) <= s@.len()) by (nonlinear_arith)
                requires k <= full, full as int == (s@.len() as int) / (b as int), b >= 1;
        }
        let next = chain_next(&chain[k - 1], s, x, k, b);
        proof {
            assert(next.0@ == spec_chain(salt, s@, x@, k as nat, b as nat));
        }
        chain.push(next);
    }
}

/// The digest of block `k` of an appended context over the record `s` with placeholders `x`,
/// whose chain values under `salt` are `chain` (`spec_block_digest`). A `content` block is
/// chained from `chain[0]`, the salt's root.
pub(crate) fn block_digest(
    ver: usize,
    c: usize,
    by_content: bool,
    after: usize,
    Ghost(salt): Ghost<Seq<u8>>,
    s: &[Token],
    x: &[Placeholder],
    chain: &Vec<Key>,
    k: usize,
    b: usize,
) -> (res: Key)
    requires
        b >= 1,
        (k + 1) * b + after <= s@.len(),
        chain@.len() == (s@.len() as int) / (b as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, s@, x@, j as nat, b as nat),
    ensures
        res.0@ == spec_block_digest(ver as nat, c as nat, by_content, after as nat, salt, s@, x@, k as int, b as nat),
{
    let len = s.len();
    proof {
        assert(((k + 1) as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires (k + 1) * b + after <= s@.len(), b >= 1;
        assert((k as int) * (b as int) <= ((k + 1) as int) * (b as int)) by (nonlinear_arith)
            requires b >= 1, k >= 0;
        assert(((k + 1) as int) * (b as int) + (after as int) <= s@.len());
        assert(s@.len() == len);
    }
    if by_content {
        let one = chain_next(&chain[0], s, x, k + 1, b);
        proof {
            assert(chain@[0].0@ == spec_chain(salt, s@, x@, 0, b as nat));
        }
        let none: Vec<Token> = Vec::new();
        final_digest(ver, c, KeyForm::Content, &one, none.as_slice())
    } else {
        let tail = vstd::slice::slice_subrange(s, (k + 1) * b, (k + 1) * b + after);
        proof {
            assert(tail@ =~= s@.subrange(((k + 1) * b) as int, ((k + 1) * b + after) as int));
        }
        final_digest(ver, c, KeyForm::Prefix, &chain[k + 1], tail)
    }
}

/// The digest of the tail at depth `e` of an appended context over the record `s` with
/// placeholders `x`, whose chain values under `salt` are `chain` (`spec_tail_digest`).
pub(crate) fn tail_digest(
    ver: usize,
    c: usize,
    Ghost(salt): Ghost<Seq<u8>>,
    s: &[Token],
    x: &[Placeholder],
    chain: &Vec<Key>,
    e: usize,
    b: usize,
) -> (res: Key)
    requires
        b >= 1,
        e <= s@.len(),
        chain@.len() == (s@.len() as int) / (b as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, s@, x@, j as nat, b as nat),
    ensures
        res.0@ == spec_tail_digest(ver as nat, c as nat, salt, s@, x@, e as int, b as nat),
{
    let full = e / b;
    proof {
        assert((full as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires full as int == (e as int) / (b as int), e <= s@.len(), b >= 1;
        assert((full as int) * (b as int) <= e as int) by (nonlinear_arith)
            requires full as int == (e as int) / (b as int), b >= 1;
    }
    let lo = full * b;
    let words = block_words(s, x, lo, e);
    final_digest(ver, c, KeyForm::Tail, &chain[full], words.as_slice())
}

/// The digest of the snapshot at block-aligned depth `d` of an overwritten context over the
/// record with placeholders `x` whose chain values under `salt` are `chain`
/// (`spec_snap_digest`).
pub(crate) fn snap_digest(
    ver: usize,
    c: usize,
    Ghost(salt): Ghost<Seq<u8>>,
    s: &[Token],
    x: &[Placeholder],
    chain: &Vec<Key>,
    d: usize,
    b: usize,
) -> (res: Key)
    requires
        b >= 1,
        d <= s@.len(),
        chain@.len() == (s@.len() as int) / (b as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, s@, x@, j as nat, b as nat),
    ensures
        res.0@ == spec_snap_digest(ver as nat, c as nat, salt, s@, x@, d as int, b as nat),
{
    proof {
        assert((d as int) / (b as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires d <= s@.len(), b >= 1;
    }
    let none: Vec<Token> = Vec::new();
    final_digest(ver, c, KeyForm::Snapshot, &chain[d / b], none.as_slice())
}

/// A request's record with the chain values of every block prefix of it under its isolation key
/// (`spec_chain`), computed where the request waits for its admission, off the thread whose
/// machine admits it: an admission of a long prompt then hashes none of its blocks' chain
/// values. Only [`Chained::new`] makes one, so every value holds the chain of its own record
/// (its type invariant), which the layer checks against the record it registers.
#[derive(Debug, PartialEq, Eq)]
pub struct Chained {
    salt: Vec<u8>,
    prompt: Vec<Token>,
    inputs: Vec<Placeholder>,
    block_size: usize,
    chain: Vec<Key>,
}

impl Chained {
    /// The chain holds the value of every block prefix of the record (`chain_of`).
    #[verifier::type_invariant]
    closed spec fn wf(&self) -> bool {
        &&& self.block_size >= 1
        &&& self.chain@.len() == (self.prompt@.len() as int) / (self.block_size as int) + 1
        &&& forall|j: int| 0 <= j < self.chain@.len() ==> (#[trigger] self.chain@[j]).0@
            == spec_chain(self.salt@, self.prompt@, self.inputs@, j as nat, self.block_size as nat)
    }

    /// The chain values under `salt` of the record `prompt` with placeholders `inputs` in
    /// blocks of `block_size` positions; `None` for blocks of no position.
    pub fn new(salt: Vec<u8>, prompt: Vec<Token>, inputs: Vec<Placeholder>, block_size: usize) -> (res: Option<Self>) {
        if block_size == 0 {
            return None;
        }
        let chain = chain_of(salt.as_slice(), prompt.as_slice(), inputs.as_slice(), block_size);
        Some(Chained { salt, prompt, inputs, block_size, chain })
    }

    /// The chain values, when they are those of the record `prompt` with placeholders `inputs`
    /// under `salt` in blocks of `b` positions; `None` for another record (and the chain is
    /// dropped).
    pub(crate) fn chain_of(self, salt: &[u8], prompt: &[Token], inputs: &[Placeholder], b: usize) -> (res: Option<Vec<Key>>)
        ensures
            match res {
                Some(chain) => {
                    &&& b >= 1
                    &&& chain@.len() == (prompt@.len() as int) / (b as int) + 1
                    &&& forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                        == spec_chain(salt@, prompt@, inputs@, j as nat, b as nat)
                },
                None => true,
            },
    {
        proof {
            use_type_invariant(&self);
        }
        if self.block_size != b || !same_bytes(self.salt.as_slice(), salt) || !same_tokens(self.prompt.as_slice(), prompt)
            || !same_inputs(self.inputs.as_slice(), inputs)
        {
            return None;
        }
        Some(self.chain)
    }
}

impl Clone for Chained {
    fn clone(&self) -> (res: Self) {
        proof {
            use_type_invariant(self);
        }
        Chained {
            salt: copied(&self.salt),
            prompt: copied(&self.prompt),
            inputs: copied(&self.inputs),
            block_size: self.block_size,
            chain: copied(&self.chain),
        }
    }
}

/// A copy of `v`, element by element.
fn copied<T: Copy>(v: &Vec<T>) -> (res: Vec<T>)
    ensures
        res@ == v@,
{
    let mut res: Vec<T> = Vec::with_capacity(v.len());
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            res@ == v@.subrange(0, i as int),
        decreases v@.len() - i,
    {
        res.push(v[i]);
        i = i + 1;
    }
    proof {
        assert(res@ =~= v@);
    }
    res
}

/// Whether `a` and `b` hold the same bytes.
fn same_bytes(a: &[u8], b: &[u8]) -> (res: bool)
    ensures
        res ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether `a` and `b` hold the same tokens.
fn same_tokens(a: &[Token], b: &[Token]) -> (res: bool)
    ensures
        res ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// Whether `a` and `b` hold the same placeholders.
fn same_inputs(a: &[Placeholder], b: &[Placeholder]) -> (res: bool)
    ensures
        res ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        let x = &a[i];
        let y = &b[i];
        if x.function != y.function || x.offset != y.offset || x.length != y.length || !x.digest.key_eq(&y.digest) {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

} // verus!
