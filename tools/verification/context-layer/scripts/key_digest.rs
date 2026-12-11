/// Maps a TLA computation index (`1 .. MaxVersions`) injectively to a 32-byte `Key`.
fn computation_key(ver: usize) -> Key {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&(ver as u64).to_le_bytes());
    Key(bytes)
}

/// The chain value of the first `blocks` blocks of `toks` under `salt` (`spec_chain`).
fn chain(salt: &[u8], toks: &[Token], blocks: usize, b: usize) -> Key {
    let mut root = Digest::new(b"hlse-context-chain");
    root.bytes(salt);
    let mut key = root.key();
    for j in 0..blocks {
        key = page_key(&key, 0, 0, &toks[j * b..(j + 1) * b]);
    }
    key
}

/// `spec_final`: a key's digest from its computation identity, context, form, chain value and tail.
fn final_digest(ver: usize, ctx: usize, form: KeyForm, chain: &Key, tail: &[Token]) -> Key {
    let x = page_key(chain, 0, 1, tail);
    let tag: u64 = match form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
        KeyForm::Tail => 3,
    };
    let computation = computation_key(ver);
    let mut digest = Digest::new(b"hlse-context-key");
    digest.bytes(&computation.0);
    digest.number(ctx as u64);
    digest.number(tag);
    digest.bytes(&x.0);
    digest.key()
}

/// `spec_block_digest`: the digest of block `k` (0-based) of an appended context over the
/// tokens `s`: with `content` its own tokens alone, else the chain through it and the
/// `after` tokens past it.
fn block_digest(ver: usize, c: usize, by_content: bool, after: usize, salt: &[u8], s: &[Token], k: usize, b: usize) -> Key {
    if by_content {
        final_digest(ver, c, KeyForm::Content, &chain(salt, &s[k * b..(k + 1) * b], 1, b), &[])
    } else {
        final_digest(ver, c, KeyForm::Prefix, &chain(salt, s, k + 1, b), &s[(k + 1) * b..(k + 1) * b + after])
    }
}

/// `spec_snap_digest`: the digest of the snapshot at block-aligned depth `d` over `s`.
fn snap_digest(ver: usize, c: usize, salt: &[u8], s: &[Token], d: usize, b: usize) -> Key {
    final_digest(ver, c, KeyForm::Snapshot, &chain(salt, s, d / b, b), &[])
}

/// `spec_tail_digest`: the digest of the tail of the first `e` positions of `s` (`e` not a
/// multiple of `b`): the chain through its full blocks and the tokens of its partial block
/// (the configurations hold no input rows).
fn tail_digest(ver: usize, c: usize, salt: &[u8], s: &[Token], e: usize, b: usize) -> Key {
    let full = e / b;
    final_digest(ver, c, KeyForm::Tail, &chain(salt, s, full, b), &s[full * b..e])
}
