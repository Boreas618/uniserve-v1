//! R5: the SHA-256 chain keys of the context layer's shared blocks.
//!
//! A request's record is chained block by block: `chain[0]` is a fixed root and `chain[k]` is
//! the [`page_key`] of `chain[k - 1]` over the record's `k`-th block of tokens, so the chain
//! value of a prefix is computed once per block and a key never holds its tokens. The key of a
//! block (or snapshot) is the digest of the declaration's version, the context, the key's form,
//! the chain value of the prefix it covers, and the tokens past the block a context declared
//! `after` depends on.
//!
//! Named backend assumption H1: these digests do not collide. Every comparison of keys in the
//! layer compares digests; the layer's proofs keep each shared position a request maps in a
//! block whose digest equals the digest of the request's own key for it, and H1 makes that the
//! block of the request's own prefix.

use vstd::prelude::*;

use crate::key::{Digest, Key, page_key};
#[cfg(verus_keep_ghost)]
use crate::key::{spec_len_prefixed, spec_page_key_input, spec_u64_to_le_bytes};
#[cfg(verus_keep_ghost)]
use crate::sha256::spec_sha256;

use super::types::*;

verus! {

/// The chain value of the empty prefix.
pub open spec fn spec_chain_root() -> Seq<u8> {
    spec_sha256(spec_len_prefixed(b"evoserve-context-chain"@))
}

/// The chain value of the first `k` blocks of `s` (`b` tokens each).
pub open spec fn spec_chain(s: Seq<Token>, k: nat, b: nat) -> Seq<u8>
    decreases k,
{
    if k == 0 {
        spec_chain_root()
    } else {
        spec_sha256(
            spec_page_key_input(
                spec_chain(s, (k - 1) as nat, b),
                0,
                0,
                s.subrange(((k - 1) * b) as int, (k * b) as int),
            ),
        )
    }
}

pub open spec fn spec_form_tag(form: KeyForm) -> u64 {
    match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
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

/// The digest of block `k` (0-based) of an appended context over the record `s`: with
/// `content` its own tokens, else the chain of the prefix through it and the `after` tokens
/// past it (`spec::block_key_spec`).
pub open spec fn spec_block_digest(
    ver: nat,
    c: nat,
    by_content: bool,
    after: nat,
    s: Seq<Token>,
    k: int,
    b: nat,
) -> Seq<u8> {
    if by_content {
        spec_final(
            ver,
            c,
            KeyForm::Content,
            spec_chain(s.subrange(k * b, (k + 1) * b), 1, b),
            Seq::empty(),
        )
    } else {
        spec_final(
            ver,
            c,
            KeyForm::Prefix,
            spec_chain(s, (k + 1) as nat, b),
            s.subrange((k + 1) * b, (k + 1) * b + after),
        )
    }
}

/// The digest of the snapshot of an overwritten context at block-aligned depth `d`
/// (`spec::snap_key_spec`).
pub open spec fn spec_snap_digest(ver: nat, c: nat, s: Seq<Token>, d: int, b: nat) -> Seq<u8> {
    spec_final(ver, c, KeyForm::Snapshot, spec_chain(s, (d / (b as int)) as nat, b), Seq::empty())
}

/// The chain value of a prefix depends on the prefix alone.
pub proof fn lemma_chain_prefix(s1: Seq<Token>, s2: Seq<Token>, k: nat, b: nat)
    requires
        (k * b) as int <= s1.len(),
        (k * b) as int <= s2.len(),
        s1.subrange(0, (k * b) as int) =~= s2.subrange(0, (k * b) as int),
    ensures
        spec_chain(s1, k, b) == spec_chain(s2, k, b),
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
        lemma_chain_prefix(s1, s2, p, b);
        assert forall|i: int| 0 <= i < (k * b) as int - (p * b) as int implies
            #[trigger] s1.subrange((p * b) as int, (k * b) as int)[i] == s2.subrange((p * b) as int, (k * b) as int)[i]
        by {
            assert(s1.subrange(0, (k * b) as int)[(p * b) as int + i] == s2.subrange(0, (k * b) as int)[(p * b) as int + i]);
        };
        assert(s1.subrange((p * b) as int, (k * b) as int) =~= s2.subrange((p * b) as int, (k * b) as int));
    }
}

/// The chain value of the empty prefix.
pub(crate) fn chain_root() -> (res: Key)
    ensures
        res.0@ == spec_chain_root(),
{
    let digest = Digest::new(b"evoserve-context-chain");
    digest.key()
}

/// The chain value after `prev` and one more block of tokens.
pub(crate) fn chain_next(prev: &Key, block: &[Token]) -> (res: Key)
    ensures
        res.0@ == spec_sha256(spec_page_key_input(prev.0@, 0, 0, block@)),
{
    page_key(prev, 0, 0, block)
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

/// The chain values of every block prefix of `s`: `res[k]` is `spec_chain(s, k)` for
/// `k` in `0 ..= s.len() / b`.
pub(crate) fn chain_of(s: &[Token], b: usize) -> (res: Vec<Key>)
    requires
        b >= 1,
    ensures
        res@.len() == (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < res@.len() ==> (#[trigger] res@[k]).0@ == spec_chain(s@, k as nat, b as nat),
{
    let mut res: Vec<Key> = Vec::new();
    res.push(chain_root());
    extend_chain(&mut res, s, b);
    res
}

/// Extends `chain` (the chain values of a prefix of `s`'s blocks) through every block of `s`.
pub(crate) fn extend_chain(chain: &mut Vec<Key>, s: &[Token], b: usize)
    requires
        b >= 1,
        1 <= old(chain)@.len() <= (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < old(chain)@.len() ==>
            (#[trigger] old(chain)@[k]).0@ == spec_chain(s@, k as nat, b as nat),
    ensures
        final(chain)@.len() == (s@.len() as int) / (b as int) + 1,
        forall|k: int| 0 <= k < old(chain)@.len() ==> final(chain)@[k] == old(chain)@[k],
        forall|k: int| 0 <= k < final(chain)@.len() ==>
            (#[trigger] final(chain)@[k]).0@ == spec_chain(s@, k as nat, b as nat),
{
    let full = s.len() / b;
    while chain.len() <= full
        invariant
            b >= 1,
            full as int == (s@.len() as int) / (b as int),
            1 <= chain@.len() <= full + 1,
            forall|k: int| 0 <= k < old(chain)@.len() ==> chain@[k] == old(chain)@[k],
            forall|k: int| 0 <= k < chain@.len() ==>
                (#[trigger] chain@[k]).0@ == spec_chain(s@, k as nat, b as nat),
            old(chain)@.len() <= chain@.len(),
        decreases full + 1 - chain@.len(),
    {
        let k = chain.len();
        let len = s.len();
        proof {
            assert((k as int) * (b as int) <= s@.len()) by (nonlinear_arith)
                requires k <= full, full as int == (s@.len() as int) / (b as int), b >= 1;
            assert(((k - 1) as int) * (b as int) >= 0) by (nonlinear_arith)
                requires k >= 1, b >= 1;
            assert(((k - 1) as int) * (b as int) + (b as int) == (k as int) * (b as int)) by (nonlinear_arith)
                requires k >= 1;
            assert(((k - 1) as int) * (b as int) <= (k as int) * (b as int)) by (nonlinear_arith)
                requires k >= 1, b >= 1;
            assert(s@.len() == len);
        }
        let block = vstd::slice::slice_subrange(s, (k - 1) * b, k * b);
        let next = chain_next(&chain[k - 1], block);
        proof {
            assert(block@ =~= s@.subrange(((k - 1) * b) as int, (k * b) as int));
            assert(next.0@ == spec_chain(s@, k as nat, b as nat));
        }
        chain.push(next);
    }
}

/// The digest of block `k` of an appended context over the record `s` whose chain values are
/// `chain` (`spec_block_digest`).
pub(crate) fn block_digest(
    ver: usize,
    c: usize,
    by_content: bool,
    after: usize,
    s: &[Token],
    chain: &Vec<Key>,
    k: usize,
    b: usize,
) -> (res: Key)
    requires
        b >= 1,
        (k + 1) * b + after <= s@.len(),
        chain@.len() == (s@.len() as int) / (b as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(s@, j as nat, b as nat),
    ensures
        res.0@ == spec_block_digest(ver as nat, c as nat, by_content, after as nat, s@, k as int, b as nat),
{
    let len = s.len();
    proof {
        assert(((k + 1) as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires (k + 1) * b + after <= s@.len(), b >= 1;
        assert((k as int) * (b as int) <= ((k + 1) as int) * (b as int)) by (nonlinear_arith)
            requires b >= 1, k >= 0;
        assert(((k + 1) as int) * (b as int) + (after as int) <= s@.len());
        assert(s@.len() == len);
        assert(((k + 1) as int) * (b as int) - (k as int) * (b as int) == b as int) by (nonlinear_arith);
    }
    if by_content {
        let root = chain_root();
        let block = vstd::slice::slice_subrange(s, k * b, (k + 1) * b);
        let one = chain_next(&root, block);
        proof {
            let bs = s@.subrange((k * b) as int, ((k + 1) * b) as int);
            assert(block@ =~= bs);
            assert(bs.len() == b as int);
            assert(((1 - 1) * (b as nat)) as int == 0) by (nonlinear_arith);
            assert((1 * (b as nat)) as int == b as int) by (nonlinear_arith);
            assert(bs.subrange(0, (b as int)) =~= bs);
            assert(spec_chain(bs, 0, b as nat) == spec_chain_root());
            assert(spec_chain(bs, 1, b as nat) == spec_sha256(
                spec_page_key_input(spec_chain(bs, 0, b as nat), 0, 0, bs.subrange(0, b as int)),
            ));
            assert(one.0@ == spec_chain(bs, 1, b as nat));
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

/// The digest of the snapshot at block-aligned depth `d` of an overwritten context over the
/// record whose chain values are `chain` (`spec_snap_digest`).
pub(crate) fn snap_digest(ver: usize, c: usize, s: &[Token], chain: &Vec<Key>, d: usize, b: usize) -> (res: Key)
    requires
        b >= 1,
        d <= s@.len(),
        chain@.len() == (s@.len() as int) / (b as int) + 1,
        forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(s@, j as nat, b as nat),
    ensures
        res.0@ == spec_snap_digest(ver as nat, c as nat, s@, d as int, b as nat),
{
    proof {
        assert((d as int) / (b as int) <= (s@.len() as int) / (b as int)) by (nonlinear_arith)
            requires d <= s@.len(), b >= 1;
    }
    let none: Vec<Token> = Vec::new();
    final_digest(ver, c, KeyForm::Snapshot, &chain[d / b], none.as_slice())
}

} // verus!
