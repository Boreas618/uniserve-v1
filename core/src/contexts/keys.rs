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
//! block (or snapshot) is the digest of the declaration's computation digest, the context, the
//! key's form, the chain value of the prefix it covers (a `content` block's own tokens and rows
//! chained from the same root), and the tokens past the block a context declared `after` depends
//! on. Every key thus covers both the computation digest and the salt: requests of different
//! computations or salts never name the same block (C15 `SaltIsolated`), while returning to a
//! prior computation digest maps blocks previously published under it again.
//!
//! Named backend assumption H1: these digests do not collide. Every comparison of keys in the
//! layer compares digests; the layer's proofs keep each shared position a request maps in a
//! block whose digest equals the digest of the request's own key for it, and H1 makes that the
//! block of the request's own prefix.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_is_ordered;
use vstd::prelude::*;

use crate::collections::{TableKey, copy_vec};
use crate::key::{Digest, Key, page_key};
#[cfg(verus_keep_ghost)]
use crate::key::{spec_len_prefixed, spec_page_key_input, spec_u64_to_le_bytes};
#[cfg(verus_keep_ghost)]
use crate::sha256::spec_sha256;

#[cfg(verus_keep_ghost)]
use super::safety::{lemma_block_digest_extend, lemma_div_floor};
use super::types::*;

verus! {

/// The chain value of the empty prefix of a request of isolation key `salt`.
pub open spec fn spec_chain_root(salt: Seq<u8>) -> Seq<u8> {
    spec_sha256(spec_len_prefixed(b"hlse-context-chain"@) + spec_len_prefixed(salt))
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

/// The digest of a key: its computation digest, context and form, the chain value of the prefix it
/// covers, and the `tail` tokens past that prefix it covers too.
pub open spec fn spec_final(
    computation: Key,
    ctx: nat,
    form: KeyForm,
    chain: Seq<u8>,
    tail: Seq<Token>,
) -> Seq<u8> {
    let x = spec_sha256(spec_page_key_input(chain, 0, 1, tail));
    spec_sha256(
        spec_len_prefixed(b"hlse-context-key"@)
            + spec_len_prefixed(computation.0@)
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
    computation: Key,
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
            computation,
            c,
            KeyForm::Content,
            spec_sha256(spec_page_key_input(spec_chain_root(salt), 0, 0, spec_block_words(s, x, (k + 1) as nat, b))),
            Seq::empty(),
        )
    } else {
        spec_final(
            computation,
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
    computation: Key,
    c: nat,
    salt: Seq<u8>,
    s: Seq<Token>,
    x: Seq<Placeholder>,
    d: int,
    b: nat,
) -> Seq<u8> {
    spec_final(computation, c, KeyForm::Snapshot, spec_chain(salt, s, x, (d / (b as int)) as nat, b), Seq::empty())
}

/// The digest of the tail of an appended context at depth `e` (inside a block) of a request of
/// isolation key `salt` (`spec::tail_key_spec`): the chain value of the full blocks below `e`,
/// which carries the salt's root as every block key does, and the tokens and rows of the
/// partial block `[(e / b) * b, e)`, under the tail's own form, so that it names no block key's
/// digest and no key is chained from it.
pub open spec fn spec_tail_digest(
    computation: Key,
    c: nat,
    salt: Seq<u8>,
    s: Seq<Token>,
    x: Seq<Placeholder>,
    e: int,
    b: nat,
) -> Seq<u8> {
    let lo = (e / (b as int)) * (b as int);
    spec_final(
        computation,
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
    let mut digest = Digest::new(b"hlse-context-chain");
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
    let _len = s.len();
    proof {
        assert(s@.len() == _len);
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
pub(crate) fn final_digest(computation: Key, ctx: usize, form: KeyForm, chain: &Key, tail: &[Token]) -> (res: Key)
    ensures
        res.0@ == spec_final(computation, ctx as nat, form, chain.0@, tail@),
{
    let x = page_key(chain, 0, 1, tail);
    let tag: u64 = match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
        KeyForm::Tail => 3,
    };
    let mut digest = Digest::new(b"hlse-context-key");
    digest.bytes(&computation.0);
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

/// Computation digest, context index, and block size identifying a digest computation scope.
#[derive(Clone, Copy)]
pub(crate) struct DigestScope {
    pub(crate) computation: Key,
    pub(crate) ctx: usize,
    pub(crate) block_size: usize,
}

/// Borrowed record slices, precomputed prefix chain, and ghost isolation salt for digesting.
pub(crate) struct RecordChain<'a> {
    pub(crate) tokens: &'a [Token],
    pub(crate) inputs: &'a [Placeholder],
    pub(crate) chain: &'a Vec<Key>,
    pub(crate) _salt: Ghost<Seq<u8>>,
}

/// The digest of block `k` of an appended context over the record `rec.tokens` with placeholders
/// `rec.inputs`, whose chain values under `rec._salt` are `rec.chain` (`spec_block_digest`). A
/// `content` block is chained from `rec.chain[0]`, the salt's root.
pub(crate) fn block_digest(
    scope: DigestScope,
    by_content: bool,
    after: usize,
    rec: &RecordChain<'_>,
    k: usize,
) -> (res: Key)
    requires
        scope.block_size >= 1,
        (k + 1) * scope.block_size + after <= rec.tokens@.len(),
        rec.chain@.len() == (rec.tokens@.len() as int) / (scope.block_size as int) + 1,
        forall|j: int| 0 <= j < rec.chain@.len() ==> (#[trigger] rec.chain@[j]).0@ == spec_chain(rec._salt@, rec.tokens@, rec.inputs@, j as nat, scope.block_size as nat),
    ensures
        res.0@ == spec_block_digest(scope.computation, scope.ctx as nat, by_content, after as nat, rec._salt@, rec.tokens@, rec.inputs@, k as int, scope.block_size as nat),
{
    let computation = scope.computation;
    let c = scope.ctx;
    let b = scope.block_size;
    let s = rec.tokens;
    let x = rec.inputs;
    let chain = rec.chain;
    let ghost salt = rec._salt@;
    let _len = s.len();
    proof {
        assert(((k + 1) as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires (k + 1) * b + after <= s@.len(), b >= 1;
        assert((k as int) * (b as int) <= ((k + 1) as int) * (b as int)) by (nonlinear_arith)
            requires b >= 1, k >= 0;
        assert(((k + 1) as int) * (b as int) + (after as int) <= s@.len());
        assert(s@.len() == _len);
    }
    if by_content {
        let one = chain_next(&chain[0], s, x, k + 1, b);
        proof {
            assert(chain@[0].0@ == spec_chain(salt, s@, x@, 0, b as nat));
        }
        let none: Vec<Token> = Vec::new();
        final_digest(computation, c, KeyForm::Content, &one, none.as_slice())
    } else {
        let tail = vstd::slice::slice_subrange(s, (k + 1) * b, (k + 1) * b + after);
        proof {
            assert(tail@ =~= s@.subrange(((k + 1) * b) as int, ((k + 1) * b + after) as int));
        }
        final_digest(computation, c, KeyForm::Prefix, &chain[k + 1], tail)
    }
}

/// The digest of the tail at depth `e` of an appended context over `rec` (`spec_tail_digest`).
pub(crate) fn tail_digest(
    scope: DigestScope,
    rec: &RecordChain<'_>,
    e: usize,
) -> (res: Key)
    requires
        scope.block_size >= 1,
        e <= rec.tokens@.len(),
        rec.chain@.len() == (rec.tokens@.len() as int) / (scope.block_size as int) + 1,
        forall|j: int| 0 <= j < rec.chain@.len() ==> (#[trigger] rec.chain@[j]).0@ == spec_chain(rec._salt@, rec.tokens@, rec.inputs@, j as nat, scope.block_size as nat),
    ensures
        res.0@ == spec_tail_digest(scope.computation, scope.ctx as nat, rec._salt@, rec.tokens@, rec.inputs@, e as int, scope.block_size as nat),
{
    let computation = scope.computation;
    let c = scope.ctx;
    let b = scope.block_size;
    let s = rec.tokens;
    let x = rec.inputs;
    let chain = rec.chain;
    let full = e / b;
    proof {
        assert((full as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires full as int == (e as int) / (b as int), e <= s@.len(), b >= 1;
        assert((full as int) * (b as int) <= e as int) by (nonlinear_arith)
            requires full as int == (e as int) / (b as int), b >= 1;
    }
    let lo = full * b;
    let words = block_words(s, x, lo, e);
    final_digest(computation, c, KeyForm::Tail, &chain[full], words.as_slice())
}

/// The digest of the snapshot at block-aligned depth `d` of an overwritten context over the
/// record whose chain values under `salt` are `chain` (`spec_snap_digest`).
pub(crate) fn snap_digest(
    scope: DigestScope,
    chain: &Vec<Key>,
    d: usize,
    Ghost(rec): Ghost<(Seq<u8>, Seq<Token>, Seq<Placeholder>)>,
) -> (res: Key)
    requires
        scope.block_size >= 1,
        d <= rec.1.len(),
        chain@.len() == (rec.1.len() as int) / (scope.block_size as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(rec.0, rec.1, rec.2, j as nat, scope.block_size as nat),
    ensures
        res.0@ == spec_snap_digest(scope.computation, scope.ctx as nat, rec.0, rec.1, rec.2, d as int, scope.block_size as nat),
{
    let computation = scope.computation;
    let c = scope.ctx;
    let b = scope.block_size;
    let ghost salt = rec.0;
    let ghost s = rec.1;
    let ghost x = rec.2;
    proof {
        assert((d as int) / (b as int) <= (s.len() as int) / (b as int)) by (nonlinear_arith)
            requires d <= s.len(), b >= 1;
    }
    let none: Vec<Token> = Vec::new();
    final_digest(computation, c, KeyForm::Snapshot, &chain[d / b], none.as_slice())
}

/// A request's record with the chain values of every block prefix of it under its isolation key
/// (`spec_chain`) and the digests of every block of each context it was declared to append
/// ([`Digests`]), computed where the request waits for its admission, off the thread whose
/// machine admits it: an admission of a long prompt then hashes none of its blocks. Only
/// [`Chained::new`] makes one, so every value holds the chain of its own record (its type
/// invariant), which the layer checks against the record it registers.
#[derive(Debug, PartialEq, Eq)]
pub struct Chained {
    salt: Vec<u8>,
    prompt: Vec<Token>,
    inputs: Vec<Placeholder>,
    block_size: usize,
    chain: Vec<Key>,
    /// Boxed: the digests' vectors would make every input carrying a chain wide.
    digests: Box<Digests>,
}

impl Chained {
    /// The chain holds the value of every block prefix of the record (`chain_of`), and the
    /// precomputed block digests are of the same record, placeholders, salt, and block size.
    #[verifier::type_invariant]
    closed spec fn wf(&self) -> bool {
        &&& self.block_size >= 1
        &&& self.chain@.len() == (self.prompt@.len() as int) / (self.block_size as int) + 1
        &&& forall|j: int| 0 <= j < self.chain@.len() ==> (#[trigger] self.chain@[j]).0@
            == spec_chain(self.salt@, self.prompt@, self.inputs@, j as nat, self.block_size as nat)
        &&& self.digests.spec_for(self.salt@, self.prompt@, self.inputs@, self.block_size as nat)
    }

    /// The chain values under `salt` of the record `prompt` with placeholders `inputs` in
    /// blocks of `block_size` positions, and the digests of the blocks of each context of
    /// `decls` that appends, as the declaration of computation digest `computation` keys them;
    /// `None` for blocks of no position.
    pub fn new(
        salt: Vec<u8>,
        prompt: Vec<Token>,
        inputs: Vec<Placeholder>,
        block_size: usize,
        computation: Key,
        decls: &[ContextDecl],
    ) -> (res: Option<Self>) {
        if block_size == 0 {
            return None;
        }
        let chain = chain_of(salt.as_slice(), prompt.as_slice(), inputs.as_slice(), block_size);
        let digests = Box::new(Digests::new(Ghost(salt@), &prompt, &inputs, block_size, &chain, computation, decls));
        Some(Chained { salt, prompt, inputs, block_size, chain, digests })
    }

    /// Extends an input-free prefix chain to a longer `prompt` sharing `self.prompt` as an exact
    /// leading prefix under the same isolation salt and block size, reusing every prefix chain
    /// value and every matching prefix block digest so sibling trie leaves sharing a long trunk
    /// hash only their unique suffix blocks. Returns `None` if `self` carries multimodal inputs or
    /// `prompt` does not start with `self.prompt`.
    pub fn extend_prefix(
        &self,
        prompt: Vec<Token>,
        computation: Key,
        decls: &[ContextDecl],
    ) -> (res: Option<Self>) {
        proof {
            use_type_invariant(self);
        }
        if !self.inputs.is_empty() || prompt.len() < self.prompt.len() {
            return None;
        }
        let prefix_len = self.prompt.len();
        let head = vstd::slice::slice_subrange(prompt.as_slice(), 0, prefix_len);
        if !same_slice(self.prompt.as_slice(), head) {
            return None;
        }

        let salt = copy_vec(&self.salt);
        let inputs: Vec<Placeholder> = Vec::new();
        let b = self.block_size;
        let mut chain = copy_vec(&self.chain);
        proof {
            let bi = b as int;
            let lq = (self.prompt@.len() as int) / bi;
            assert(head@ =~= prompt@.subrange(0, prefix_len as int));
            assert(prompt@.subrange(0, self.prompt@.len() as int) =~= self.prompt@);
            lemma_div_is_ordered(self.prompt@.len() as int, prompt@.len() as int, bi);
            lemma_div_floor(self.prompt@.len() as int, bi);
            assert(inputs@ =~= self.inputs@);
            assert forall|k: int| 0 <= k < chain@.len() implies
                (#[trigger] chain@[k]).0@ == spec_chain(salt@, prompt@, inputs@, k as nat, b as nat)
            by {
                assert(k * bi <= self.prompt@.len()) by (nonlinear_arith)
                    requires 0 <= k, k <= lq, lq * bi <= self.prompt@.len(), bi >= 1;
                assert(((k as nat) * (b as nat)) as int == k * bi);
                assert(prompt@.subrange(0, k * bi) =~= self.prompt@.subrange(0, k * bi));
                lemma_chain_prefix(salt@, self.prompt@, prompt@, inputs@, k as nat, b as nat);
            };
        }
        extend_chain(&mut chain, Ghost(salt@), prompt.as_slice(), inputs.as_slice(), b);
        let digests = Box::new(self.digests.extend_prefix(
            Ghost(salt@),
            &prompt,
            &inputs,
            &chain,
            (b, computation),
            decls,
        ));
        Some(Chained { salt, prompt, inputs, block_size: b, chain, digests })
    }

    /// The prompt tokens hashed by this chain.
    pub fn prompt(&self) -> (res: &[Token]) {
        self.prompt.as_slice()
    }

    /// The chain values and the blocks' digests, when they are those of the record `prompt`
    /// with placeholders `inputs` under `salt` in blocks of `b` positions; `None` for another
    /// record (and both are dropped).
    pub(crate) fn take(self, salt: &[u8], prompt: &[Token], inputs: &[Placeholder], b: usize) -> (res: Option<(Vec<Key>, Digests)>)
        ensures
            match res {
                Some((chain, digests)) => {
                    &&& b >= 1
                    &&& chain@.len() == (prompt@.len() as int) / (b as int) + 1
                    &&& forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                        == spec_chain(salt@, prompt@, inputs@, j as nat, b as nat)
                    &&& digests.spec_for(salt@, prompt@, inputs@, b as nat)
                },
                None => true,
            },
    {
        proof {
            use_type_invariant(&self);
        }
        if self.block_size != b || !same_slice(self.salt.as_slice(), salt) || !same_slice(self.prompt.as_slice(), prompt)
            || !same_inputs(self.inputs.as_slice(), inputs)
        {
            return None;
        }
        Some((self.chain, *self.digests))
    }

    /// The per-context block digests (`[ctx][k]`) hashed for this chain.
    pub fn block_digests(&self) -> (res: &Vec<Vec<Key>>) {
        &self.digests.blocks
    }

    /// Number of block-aligned chain prefixes (`prompt.len() / block_size + 1`).
    pub fn chain_len(&self) -> (res: usize) {
        self.chain.len()
    }

    /// The snapshot digest at block-aligned depth `k` (`0 <= k < chain_len()`) of overwritten
    /// context `ctx` under computation digest `computation`.
    pub fn snapshot_digest(&self, computation: Key, ctx: usize, k: usize) -> (res: Option<Key>) {
        if k >= self.chain.len() {
            return None;
        }
        let none: Vec<Token> = Vec::new();
        Some(final_digest(computation, ctx, KeyForm::Snapshot, &self.chain[k], none.as_slice()))
    }
}

impl Clone for Chained {
    fn clone(&self) -> (res: Self) {
        proof {
            use_type_invariant(self);
        }
        Chained {
            salt: copy_vec(&self.salt),
            prompt: copy_vec(&self.prompt),
            inputs: copy_vec(&self.inputs),
            block_size: self.block_size,
            chain: copy_vec(&self.chain),
            digests: Box::new((*self.digests).duplicate()),
        }
    }
}

/// The digests of every block of each appended context over a request's record
/// (`spec_block_digest`), as the declaration of computation digest `computation` keys them, hashed
/// with its chain ([`Chained`]). The layer keeps them with the waiting request (`digests_inv` ties
/// them to that request's record, placeholders, isolation key, and block size, so no second copy of
/// the prompt or placeholders is retained), and admission moves them directly (`Digests::into_memos`)
/// while `tier_hits` borrows them in place (`Digests::blocks_ref`) once the declaration still
/// matches.
pub(crate) struct Digests {
    /// Ghost record metadata established once by [`Chained::take`] and preserved by `digests_inv`.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
    salt: Ghost<Seq<u8>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
    record: Ghost<Seq<Token>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
    inputs: Ghost<Seq<Placeholder>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
    block_size: Ghost<nat>,
    computation: Key,
    /// `[ctx]`: the `content` and `after` the digests of each context are hashed with.
    by_content: Vec<bool>,
    after: Vec<usize>,
    /// `[ctx][k]`: the digest of block `k`, from block 0 on; none for a context that does not
    /// append.
    blocks: Vec<Vec<Key>>,
}

impl Digests {
    /// Whether these precomputed digests belong to `(salt, record, inputs, b)`.
    pub(crate) closed spec fn spec_for(
        &self,
        salt: Seq<u8>,
        record: Seq<Token>,
        inputs: Seq<Placeholder>,
        b: nat,
    ) -> bool {
        &&& self.salt@ == salt
        &&& self.record@ == record
        &&& self.inputs@ == inputs
        &&& self.block_size@ == b
    }

    /// Every digest is that of its block of the record, and each non-empty context's blocks lie
    /// within `record` together with its `after` lookahead tokens.
    #[verifier::type_invariant]
    closed spec fn wf(&self) -> bool {
        &&& self.block_size@ >= 1
        &&& self.by_content@.len() == self.blocks@.len()
        &&& self.after@.len() == self.blocks@.len()
        &&& forall|c: int| 0 <= c < self.blocks@.len() ==> (
            (#[trigger] self.blocks@[c])@.len() == 0
            || self.blocks@[c]@.len() * (self.block_size@ as int) + (self.after@[c] as int) <= self.record@.len()
        )
        &&& forall|c: int, k: int| 0 <= c < self.blocks@.len() && 0 <= k < self.blocks@[c]@.len()
            ==> (#[trigger] self.blocks@[c]@[k]).0@ == spec_block_digest(self.computation, c as nat,
                self.by_content@[c], self.after@[c] as nat, self.salt@, self.record@, self.inputs@, k, self.block_size@)
    }

    /// The digests of every block of each context of `decls` that appends over the record
    /// `prompt` with placeholders `inputs` under `salt`, whose chain values are `chain`.
    fn new(
        Ghost(salt): Ghost<Seq<u8>>,
        prompt: &Vec<Token>,
        inputs: &Vec<Placeholder>,
        b: usize,
        chain: &Vec<Key>,
        computation: Key,
        decls: &[ContextDecl],
    ) -> (res: Self)
        requires
            b >= 1,
            chain@.len() == (prompt@.len() as int) / (b as int) + 1,
            forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                == spec_chain(salt, prompt@, inputs@, j as nat, b as nat),
        ensures
            res.spec_for(salt, prompt@, inputs@, b as nat),
    {
        let len = prompt.len();
        let mut by_content: Vec<bool> = Vec::with_capacity(decls.len());
        let mut after: Vec<usize> = Vec::with_capacity(decls.len());
        let mut blocks: Vec<Vec<Key>> = Vec::with_capacity(decls.len());
        let mut c: usize = 0;
        while c < decls.len()
            invariant
                b >= 1,
                len == prompt@.len(),
                chain@.len() == (prompt@.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                    == spec_chain(salt, prompt@, inputs@, j as nat, b as nat),
                c <= decls@.len(),
                blocks@.len() == c,
                by_content@.len() == c,
                after@.len() == c,
                forall|cc: int| 0 <= cc < c ==> (
                    (#[trigger] blocks@[cc])@.len() == 0
                    || blocks@[cc]@.len() * (b as int) + (after@[cc] as int) <= prompt@.len()
                ),
                forall|cc: int, k: int| 0 <= cc < c && 0 <= k < blocks@[cc]@.len()
                    ==> (#[trigger] blocks@[cc]@[k]).0@ == spec_block_digest(computation, cc as nat,
                        by_content@[cc], after@[cc] as nat, salt, prompt@, inputs@, k, b as nat),
            decreases decls@.len() - c,
        {
            let decl = &decls[c];
            let mut digests: Vec<Key> = Vec::new();
            // Block `k` is keyed through position `(k + 1) * b + after`, inside the record.
            if matches!(decl.kind, Kind::Append) && decl.after <= len {
                let count = (len - decl.after) / b;
                proof {
                    assert((count as int) * (b as int) <= (len - decl.after) as int) by (nonlinear_arith)
                        requires
                            count as int == (len - decl.after) as int / (b as int),
                            b >= 1,
                            decl.after <= len;
                }
                let mut k: usize = 0;
                while k < count
                    invariant
                        b >= 1,
                        len == prompt@.len(),
                        decl.after <= len,
                        count as int == (len - decl.after) as int / (b as int),
                        (count as int) * (b as int) <= (len - decl.after) as int,
                        chain@.len() == (prompt@.len() as int) / (b as int) + 1,
                        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                            == spec_chain(salt, prompt@, inputs@, j as nat, b as nat),
                        k <= count,
                        digests@.len() == k,
                        forall|i: int| 0 <= i < k ==> (#[trigger] digests@[i]).0@ == spec_block_digest(computation, c as nat,
                            decl.by_content, decl.after as nat, salt, prompt@, inputs@, i, b as nat),
                    decreases count - k,
                {
                    proof {
                        assert((k as int + 1) * (b as int) <= (len - decl.after) as int) by (nonlinear_arith)
                            requires
                                k < count,
                                count as int == (len - decl.after) as int / (b as int),
                                b >= 1,
                                decl.after <= len;
                    }
                    let rec_chain = RecordChain {
                        tokens: prompt.as_slice(),
                        inputs: inputs.as_slice(),
                        chain,
                        _salt: Ghost(salt),
                    };
                    let x = block_digest(
                        DigestScope { computation, ctx: c, block_size: b },
                        decl.by_content,
                        decl.after,
                        &rec_chain,
                        k,
                    );
                    digests.push(x);
                    k = k + 1;
                }
            }
            by_content.push(decl.by_content);
            after.push(decl.after);
            blocks.push(digests);
            proof {
                assert forall|cc: int| 0 <= cc < c + 1 implies (
                    (#[trigger] blocks@[cc])@.len() == 0
                    || blocks@[cc]@.len() * (b as int) + (after@[cc] as int) <= prompt@.len()
                ) by {
                    if cc == c {
                        assert(blocks@[cc]@ == digests@);
                    }
                };
                assert forall|cc: int, k: int| 0 <= cc < c + 1 && 0 <= k < blocks@[cc]@.len()
                    implies (#[trigger] blocks@[cc]@[k]).0@ == spec_block_digest(computation, cc as nat,
                        by_content@[cc], after@[cc] as nat, salt, prompt@, inputs@, k, b as nat)
                by {
                    if cc == c {
                        assert(blocks@[cc]@ == digests@);
                    }
                };
            }
            c = c + 1;
        }
        Digests {
            salt: Ghost(salt),
            record: Ghost(prompt@),
            inputs: Ghost(inputs@),
            block_size: Ghost(b as nat),
            computation,
            by_content,
            after,
            blocks,
        }
    }

    /// Extends precomputed digests over a prefix `self.record@` to an extending record `prompt`
    /// with the same `(salt, inputs, b)`: when `(computation, decls)` matches, every already-hashed
    /// block of `self` is copied directly (proved equal via [`lemma_block_digest_extend`]) and only
    /// the suffix blocks beyond `self.blocks[c].len()` are hashed; otherwise hashes from scratch.
    #[verifier::spinoff_prover]
    fn extend_prefix(
        &self,
        Ghost(salt): Ghost<Seq<u8>>,
        prompt: &Vec<Token>,
        inputs: &Vec<Placeholder>,
        chain: &Vec<Key>,
        scope: (usize, Key),
        decls: &[ContextDecl],
    ) -> (res: Self)
        requires
            scope.0 >= 1,
            self.salt@ == salt,
            self.inputs@ == inputs@,
            self.block_size@ == scope.0 as nat,
            self.record@.len() <= prompt@.len(),
            prompt@.subrange(0, self.record@.len() as int) =~= self.record@,
            chain@.len() == (prompt@.len() as int) / (scope.0 as int) + 1,
            forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                == spec_chain(salt, prompt@, inputs@, j as nat, scope.0 as nat),
        ensures
            res.spec_for(salt, prompt@, inputs@, scope.0 as nat),
    {
        let (b, computation) = scope;
        if !self.matches_decls_slice(computation, decls) {
            return Digests::new(Ghost(salt), prompt, inputs, b, chain, computation, decls);
        }
        let len = prompt.len();
        let mut by_content: Vec<bool> = Vec::with_capacity(decls.len());
        let mut after: Vec<usize> = Vec::with_capacity(decls.len());
        let mut blocks: Vec<Vec<Key>> = Vec::with_capacity(decls.len());
        let mut c: usize = 0;
        while c < decls.len()
            invariant
                b >= 1,
                len == prompt@.len(),
                self.salt@ == salt,
                self.inputs@ == inputs@,
                self.block_size@ == b as nat,
                self.record@.len() <= prompt@.len(),
                prompt@.subrange(0, self.record@.len() as int) =~= self.record@,
                self.blocks@.len() == decls@.len(),
                forall|cc: int| 0 <= cc < self.blocks@.len() ==> (
                    (#[trigger] self.blocks@[cc])@.len() == 0
                    || self.blocks@[cc]@.len() * (b as int) + (decls@[cc].after as int) <= self.record@.len()
                ),
                forall|cc: int, k: int| 0 <= cc < self.blocks@.len() && 0 <= k < self.blocks@[cc]@.len()
                    ==> (#[trigger] self.blocks@[cc]@[k]).0@ == spec_block_digest(
                        computation,
                        cc as nat,
                        decls@[cc].by_content,
                        decls@[cc].after as nat,
                        salt,
                        self.record@,
                        inputs@,
                        k,
                        b as nat,
                    ),
                chain@.len() == (prompt@.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                    == spec_chain(salt, prompt@, inputs@, j as nat, b as nat),
                c <= decls@.len(),
                blocks@.len() == c,
                by_content@.len() == c,
                after@.len() == c,
                forall|cc: int| 0 <= cc < c ==> (
                    (#[trigger] blocks@[cc])@.len() == 0
                    || blocks@[cc]@.len() * (b as int) + (after@[cc] as int) <= prompt@.len()
                ),
                forall|cc: int, k: int| 0 <= cc < c && 0 <= k < blocks@[cc]@.len()
                    ==> (#[trigger] blocks@[cc]@[k]).0@ == spec_block_digest(computation, cc as nat,
                        by_content@[cc], after@[cc] as nat, salt, prompt@, inputs@, k, b as nat),
            decreases decls@.len() - c,
        {
            let decl = &decls[c];
            let mut digests: Vec<Key> = Vec::new();
            if matches!(decl.kind, Kind::Append) && decl.after <= len {
                let count = (len - decl.after) / b;
                proof {
                    assert((count as int) * (b as int) <= (len - decl.after) as int) by (nonlinear_arith)
                        requires
                            count as int == (len - decl.after) as int / (b as int),
                            b >= 1,
                            decl.after <= len;
                }
                let prev = &self.blocks[c];
                let reuse = if prev.len() <= count { prev.len() } else { count };
                digests.reserve(count);
                let mut k: usize = 0;
                while k < reuse
                    invariant
                        b >= 1,
                        len == prompt@.len(),
                        decl.after <= len,
                        count as int == (len - decl.after) as int / (b as int),
                        (count as int) * (b as int) <= (len - decl.after) as int,
                        reuse <= count,
                        reuse <= prev@.len(),
                        prev@ == self.blocks@[c as int]@,
                        self.record@.len() <= prompt@.len(),
                        prompt@.subrange(0, self.record@.len() as int) =~= self.record@,
                        prev@.len() == 0
                            || prev@.len() * (b as int) + (decl.after as int) <= self.record@.len(),
                        forall|i: int| 0 <= i < prev@.len() ==> (#[trigger] prev@[i]).0@ == spec_block_digest(
                            computation,
                            c as nat,
                            decl.by_content,
                            decl.after as nat,
                            salt,
                            self.record@,
                            inputs@,
                            i,
                            b as nat,
                        ),
                        k <= reuse,
                        digests@.len() == k,
                        forall|i: int| 0 <= i < k ==> (#[trigger] digests@[i]).0@ == spec_block_digest(computation, c as nat,
                            decl.by_content, decl.after as nat, salt, prompt@, inputs@, i, b as nat),
                    decreases reuse - k,
                {
                    let x = prev[k];
                    proof {
                        assert((k as int + 1) * (b as int) + (decl.after as int) <= self.record@.len()) by (nonlinear_arith)
                            requires
                                0 <= k,
                                k < reuse,
                                reuse <= prev@.len(),
                                b >= 1,
                                prev@.len() * (b as int) + (decl.after as int) <= self.record@.len();
                        lemma_block_digest_extend(
                            computation,
                            c as nat,
                            decl.by_content,
                            decl.after as nat,
                            salt,
                            self.record@,
                            prompt@,
                            inputs@,
                            k as int,
                            b as nat,
                        );
                    }
                    digests.push(x);
                    k = k + 1;
                }
                while k < count
                    invariant
                        b >= 1,
                        len == prompt@.len(),
                        decl.after <= len,
                        count as int == (len - decl.after) as int / (b as int),
                        (count as int) * (b as int) <= (len - decl.after) as int,
                        chain@.len() == (prompt@.len() as int) / (b as int) + 1,
                        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@
                            == spec_chain(salt, prompt@, inputs@, j as nat, b as nat),
                        k <= count,
                        digests@.len() == k,
                        forall|i: int| 0 <= i < k ==> (#[trigger] digests@[i]).0@ == spec_block_digest(computation, c as nat,
                            decl.by_content, decl.after as nat, salt, prompt@, inputs@, i, b as nat),
                    decreases count - k,
                {
                    proof {
                        assert((k as int + 1) * (b as int) <= (len - decl.after) as int) by (nonlinear_arith)
                            requires
                                k < count,
                                count as int == (len - decl.after) as int / (b as int),
                                b >= 1,
                                decl.after <= len;
                    }
                    let rec_chain = RecordChain {
                        tokens: prompt.as_slice(),
                        inputs: inputs.as_slice(),
                        chain,
                        _salt: Ghost(salt),
                    };
                    let x = block_digest(
                        DigestScope { computation, ctx: c, block_size: b },
                        decl.by_content,
                        decl.after,
                        &rec_chain,
                        k,
                    );
                    digests.push(x);
                    k = k + 1;
                }
            }
            by_content.push(decl.by_content);
            after.push(decl.after);
            blocks.push(digests);
            proof {
                assert forall|cc: int| 0 <= cc < c + 1 implies (
                    (#[trigger] blocks@[cc])@.len() == 0
                    || blocks@[cc]@.len() * (b as int) + (after@[cc] as int) <= prompt@.len()
                ) by {
                    if cc == c {
                        assert(blocks@[cc]@ == digests@);
                    }
                };
                assert forall|cc: int, k: int| 0 <= cc < c + 1 && 0 <= k < blocks@[cc]@.len()
                    implies (#[trigger] blocks@[cc]@[k]).0@ == spec_block_digest(computation, cc as nat,
                        by_content@[cc], after@[cc] as nat, salt, prompt@, inputs@, k, b as nat)
                by {
                    if cc == c {
                        assert(blocks@[cc]@ == digests@);
                    }
                };
            }
            c = c + 1;
        }
        Digests {
            salt: Ghost(salt),
            record: Ghost(prompt@),
            inputs: Ghost(inputs@),
            block_size: Ghost(b as nat),
            computation,
            by_content,
            after,
            blocks,
        }
    }

    /// O(C) check that these digests were hashed under computation digest `computation` and
    /// matching per-context `(by_content, after)` settings of slice `decls`.
    fn matches_decls_slice(&self, computation: Key, decls: &[ContextDecl]) -> (ok: bool)
        ensures
            ok ==> {
                &&& self.blocks@.len() == decls@.len()
                &&& forall|c: int| 0 <= c < self.blocks@.len() ==> (
                    (#[trigger] self.blocks@[c])@.len() == 0
                    || self.blocks@[c]@.len() * (self.block_size@ as int) + (decls@[c].after as int) <= self.record@.len()
                )
                &&& forall|c: int, k: int| 0 <= c < self.blocks@.len() && 0 <= k < self.blocks@[c]@.len()
                    ==> (#[trigger] self.blocks@[c]@[k]).0@ == spec_block_digest(
                        computation,
                        c as nat,
                        decls@[c].by_content,
                        decls@[c].after as nat,
                        self.salt@,
                        self.record@,
                        self.inputs@,
                        k,
                        self.block_size@,
                    )
            },
    {
        proof {
            use_type_invariant(self);
        }
        if !self.computation.key_eq(&computation) || self.blocks.len() != decls.len() {
            return false;
        }
        let mut c: usize = 0;
        while c < decls.len()
            invariant
                self.computation == computation,
                self.blocks@.len() == decls@.len(),
                self.by_content@.len() == decls@.len(),
                self.after@.len() == decls@.len(),
                forall|cc: int| 0 <= cc < self.blocks@.len() ==> (
                    (#[trigger] self.blocks@[cc])@.len() == 0
                    || self.blocks@[cc]@.len() * (self.block_size@ as int) + (self.after@[cc] as int) <= self.record@.len()
                ),
                forall|cc: int, k: int| 0 <= cc < self.blocks@.len() && 0 <= k < self.blocks@[cc]@.len()
                    ==> (#[trigger] self.blocks@[cc]@[k]).0@ == spec_block_digest(
                        self.computation,
                        cc as nat,
                        self.by_content@[cc],
                        self.after@[cc] as nat,
                        self.salt@,
                        self.record@,
                        self.inputs@,
                        k,
                        self.block_size@,
                    ),
                c <= decls@.len(),
                forall|cc: int| 0 <= cc < c ==> self.by_content@[cc] == (#[trigger] decls@[cc]).by_content
                    && self.after@[cc] == decls@[cc].after,
            decreases decls@.len() - c,
        {
            if self.by_content[c] != decls[c].by_content || self.after[c] != decls[c].after {
                return false;
            }
            c = c + 1;
        }
        true
    }

    /// O(C) check that these digests were hashed under computation digest `computation` and
    /// matching per-context `(by_content, after)` settings of `decls`.
    fn matches_decls(&self, computation: Key, decls: &Vec<ContextDecl>) -> (ok: bool)
        ensures
            ok ==> {
                &&& self.blocks@.len() == decls@.len()
                &&& forall|c: int| 0 <= c < self.blocks@.len() ==> (
                    (#[trigger] self.blocks@[c])@.len() == 0
                    || self.blocks@[c]@.len() * (self.block_size@ as int) + (decls@[c].after as int) <= self.record@.len()
                )
                &&& forall|c: int, k: int| 0 <= c < self.blocks@.len() && 0 <= k < self.blocks@[c]@.len()
                    ==> (#[trigger] self.blocks@[c]@[k]).0@ == spec_block_digest(
                        computation,
                        c as nat,
                        decls@[c].by_content,
                        decls@[c].after as nat,
                        self.salt@,
                        self.record@,
                        self.inputs@,
                        k,
                        self.block_size@,
                    )
            },
    {
        self.matches_decls_slice(computation, decls.as_slice())
    }

    /// Moves the precomputed per-context block digests out without cloning when the declaration
    /// still matches `(computation, decls)`.
    pub(crate) fn into_memos(
        self,
        computation: Key,
        decls: &Vec<ContextDecl>,
        Ghost(salt): Ghost<Seq<u8>>,
        Ghost(rec): Ghost<Seq<Token>>,
        Ghost(inputs): Ghost<Seq<Placeholder>>,
        Ghost(b): Ghost<nat>,
    ) -> (res: Option<Vec<Vec<Key>>>)
        requires
            self.spec_for(salt, rec, inputs, b),
        ensures
            match res {
                Some(memos) => {
                    &&& memos@.len() == decls@.len()
                    &&& forall|c: int| 0 <= c < memos@.len() ==> (
                        (#[trigger] memos@[c])@.len() == 0
                        || memos@[c]@.len() * (b as int) + (decls@[c].after as int) <= rec.len()
                    )
                    &&& forall|c: int, k: int| 0 <= c < memos@.len() && 0 <= k < memos@[c]@.len()
                        ==> (#[trigger] memos@[c]@[k]).0@ == spec_block_digest(computation, c as nat,
                            decls@[c].by_content, decls@[c].after as nat, salt, rec, inputs, k, b)
                },
                None => true,
            },
    {
        if !self.matches_decls(computation, decls) {
            return None;
        }
        Some(self.blocks)
    }

    /// Borrows the precomputed per-context block digests in place without cloning when the
    /// declaration still matches `(computation, decls)`.
    pub(crate) fn blocks_ref(
        &self,
        computation: Key,
        decls: &Vec<ContextDecl>,
        Ghost(salt): Ghost<Seq<u8>>,
        Ghost(rec): Ghost<Seq<Token>>,
        Ghost(inputs): Ghost<Seq<Placeholder>>,
        Ghost(b): Ghost<nat>,
    ) -> (res: Option<&Vec<Vec<Key>>>)
        requires
            self.spec_for(salt, rec, inputs, b),
        ensures
            match res {
                Some(memos) => {
                    &&& memos@.len() == decls@.len()
                    &&& forall|c: int| 0 <= c < memos@.len() ==> (
                        (#[trigger] memos@[c])@.len() == 0
                        || memos@[c]@.len() * (b as int) + (decls@[c].after as int) <= rec.len()
                    )
                    &&& forall|c: int, k: int| 0 <= c < memos@.len() && 0 <= k < memos@[c]@.len()
                        ==> (#[trigger] memos@[c]@[k]).0@ == spec_block_digest(computation, c as nat,
                            decls@[c].by_content, decls@[c].after as nat, salt, rec, inputs, k, b)
                },
                None => true,
            },
    {
        if !self.matches_decls(computation, decls) {
            return None;
        }
        Some(&self.blocks)
    }

    /// Deep copy preserving `spec_for` for `Chained::clone`.
    fn duplicate(&self) -> (res: Self)
        ensures
            res.spec_for(self.salt@, self.record@, self.inputs@, self.block_size@),
    {
        proof {
            use_type_invariant(self);
        }
        let mut blocks: Vec<Vec<Key>> = Vec::with_capacity(self.blocks.len());
        let mut c: usize = 0;
        while c < self.blocks.len()
            invariant
                c <= self.blocks@.len(),
                blocks@.len() == c,
                forall|cc: int| 0 <= cc < c ==> (#[trigger] blocks@[cc])@ == self.blocks@[cc]@,
            decreases self.blocks@.len() - c,
        {
            blocks.push(copy_vec(&self.blocks[c]));
            c = c + 1;
        }
        let by_content = copy_vec(&self.by_content);
        let after = copy_vec(&self.after);
        proof {
            assert forall|cc: int| 0 <= cc < blocks@.len() implies (
                (#[trigger] blocks@[cc])@.len() == 0
                || blocks@[cc]@.len() * (self.block_size@ as int) + (after@[cc] as int) <= self.record@.len()
            ) by {
                assert(blocks@[cc]@ == self.blocks@[cc]@);
            };
        }
        Digests {
            salt: Ghost(self.salt@),
            record: Ghost(self.record@),
            inputs: Ghost(self.inputs@),
            block_size: Ghost(self.block_size@),
            computation: self.computation,
            by_content,
            after,
            blocks,
        }
    }
}

impl Clone for Digests {
    fn clone(&self) -> (res: Self) {
        self.duplicate()
    }
}

/// Whether `a` and `b` hold the same elements.
fn same_slice<T: TableKey>(a: &[T], b: &[T]) -> (res: bool)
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
        if !a[i].key_eq(&b[i]) {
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

// Plain-Rust trait impls of `Digests`, which holds ghost record metadata: equality and the
// debugging form read its exec fields.

impl PartialEq for Digests {
    fn eq(&self, other: &Self) -> bool {
        self.computation == other.computation
            && self.by_content == other.by_content
            && self.after == other.after
            && self.blocks == other.blocks
    }
}

impl Eq for Digests {}

impl core::fmt::Debug for Digests {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Digests")
            .field("computation", &self.computation)
            .field(
                "blocks",
                &self.blocks.iter().map(Vec::len).collect::<Vec<_>>(),
            )
            .finish()
    }
}
