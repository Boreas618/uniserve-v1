//! Behaviour of the context layer through its public interface: the inputs `Contexts::take`
//! accepts, the outputs it gives, and what its accessors state afterwards (cells, committed
//! positions, steps in flight, the shared-block catalogue, `check()` and `footprint()`).
//!
//! Positions are 0-based here: cell `k` of an appended context holds positions
//! `k * B .. (k + 1) * B`.

use super::*;
use crate::key::Key;
use crate::machine::{Machine, drain};

/// Applies `input`, holds the machine to the executable part of its invariant, and returns the
/// outputs the input produced.
fn take(m: &mut Contexts, input: Input) -> Vec<Output> {
    m.take(input);
    let out = drain(m);
    if let Err(err) = m.check() {
        panic!("invariant violated: {err}");
    }
    out
}

fn refused(out: &[Output]) -> bool {
    matches!(out, [Output::Rejected { .. }])
}

fn comp(tag: u8) -> Key {
    Key([tag; 32])
}

fn kv() -> ContextDecl {
    ContextDecl::new("kv", Kind::Append, 0, false)
}

fn recurrent() -> ContextDecl {
    ContextDecl::new("recurrent", Kind::Overwrite, 0, false)
}

/// A multi-token-prediction context: each position embeds the token after it, and a step's
/// drafter writes one position past its bound.
fn mtp() -> ContextDecl {
    ContextDecl::new("mtp", Kind::Append, 0, false)
        .ahead(1)
        .after(1)
}

fn add(m: &mut Contexts, home: usize, prompt: Vec<Token>) -> usize {
    add_salted(m, home, prompt, Vec::new())
}

/// Adds a request of isolation key `salt`.
fn add_salted(m: &mut Contexts, home: usize, prompt: Vec<Token>, salt: Vec<u8>) -> usize {
    let input = Input::AddRequest(NewRequest {
        home,
        prompt,
        inputs: Vec::new(),
        salt,
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    });
    match take(m, input).as_slice() {
        [Output::Added { request }] => *request,
        other => panic!("expected Added, got {other:?}"),
    }
}

/// Adds a request that writes nothing to the prefix cache.
fn add_no_write(m: &mut Contexts, home: usize, prompt: Vec<Token>) -> usize {
    let input = Input::AddRequest(NewRequest {
        home,
        prompt,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: true,
        chain: None,
    });
    match take(m, input).as_slice() {
        [Output::Added { request }] => *request,
        other => panic!("expected Added, got {other:?}"),
    }
}

/// Admits `request` and returns the prefix depth it starts at and the shared blocks it maps.
fn admit_request(m: &mut Contexts, request: usize) -> (usize, Vec<(usize, usize, Key)>) {
    match take(m, Input::Admit { request }).as_slice() {
        [Output::Admitted { prefix, mapped, .. }] => (*prefix, mapped.clone()),
        other => panic!("expected Admitted, got {other:?}"),
    }
}

/// Reserves a step of `bound` positions and returns the `top` its reservation reaches.
fn pick(m: &mut Contexts, request: usize, bound: usize) -> usize {
    match take(m, Input::Pick { request, bound }).as_slice() {
        [Output::Picked { top, .. }] => *top,
        other => panic!("expected Picked, got {other:?}"),
    }
}

fn place(m: &mut Contexts, request: usize, through: usize) {
    let out = take(m, Input::Placed { request, through });
    assert_eq!(out, vec![Output::Placed { request, through }]);
}

fn forward(m: &mut Contexts, request: usize, tokens: Vec<Token>) {
    let out = take(m, Input::Forward { request, tokens });
    assert_eq!(out, vec![Output::Forwarded { request }]);
}

/// What a commit reported: the committed position, the keys it handed the pool, the cells it
/// released, and the cells it left to the pool's answer to an unplaced reservation.
struct Landed {
    committed_pos: usize,
    published: Vec<(usize, usize, BlockKey)>,
    released: Vec<(usize, usize)>,
    dropped: Vec<(usize, usize)>,
}

fn commit(m: &mut Contexts, request: usize, snapshots: Vec<usize>) -> Landed {
    commit_with(m, request, snapshots, Vec::new())
}

fn commit_with(
    m: &mut Contexts,
    request: usize,
    snapshots: Vec<usize>,
    adopted: Vec<CellRange>,
) -> Landed {
    match take(
        m,
        Input::Commit {
            request,
            snapshots,
            adopted,
        },
    )
    .into_iter()
    .next()
    {
        Some(Output::Committed {
            committed_pos,
            published,
            released,
            dropped,
            ..
        }) => Landed {
            committed_pos,
            published,
            released,
            dropped,
        },
        other => panic!("expected Committed, got {other:?}"),
    }
}

/// One whole step of `request`: reserve `bound` positions, have the pool place them, run the
/// step reporting `tokens`, and land it.
fn step(m: &mut Contexts, request: usize, bound: usize, tokens: Vec<Token>) -> Landed {
    let top = pick(m, request, bound);
    place(m, request, top);
    forward(m, request, tokens);
    commit(m, request, Vec::new())
}

fn cell(m: &Contexts, request: usize, ctx: usize, k: usize) -> Cell {
    m.requests()[request].tab[ctx][k]
}

/// The digests group `group` knows, sorted.
fn catalogue(m: &Contexts, group: usize) -> Vec<Key> {
    let mut keys: Vec<Key> = m.shared_blocks(group).map(|(d, _)| d).collect();
    keys.sort();
    keys
}

#[test]
fn prefix_hit_maps_shared_blocks_by_key() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    assert_eq!(admit_request(&mut m, a), (0, Vec::new()));

    // The prompt's positions 0..4 fill blocks 0 and 1, which the commit publishes.
    let landed = step(&mut m, a, 4, Vec::new());
    assert_eq!(landed.committed_pos, 4);
    let keys: Vec<(usize, usize, Key)> = landed
        .published
        .iter()
        .map(|(c, k, key)| (*c, *k, key.digest))
        .collect();
    assert_eq!(
        keys.iter().map(|(c, k, _)| (*c, *k)).collect::<Vec<_>>(),
        [(0, 0), (0, 1)]
    );
    for (_, _, key) in &landed.published {
        assert_eq!(
            (key.computation, key.ctx, key.form),
            (comp(1), 0, KeyForm::Prefix)
        );
    }
    let (d0, d1) = (keys[0].2, keys[1].2);
    assert_eq!(cell(&m, a, 0, 0), Cell::Shared(d0));
    assert_eq!(cell(&m, a, 0, 1), Cell::Shared(d1));

    // A request with the same first four tokens starts after them, holding both blocks.
    let b = add(&mut m, 0, vec![1, 2, 3, 4, 9]);
    assert_eq!(admit_request(&mut m, b), (4, vec![(0, 0, d0), (0, 1, d1)]));
    assert_eq!(m.requests()[b].n, 4);
    assert_eq!(cell(&m, b, 0, 1), Cell::Shared(d1));

    // A shorter common prefix maps only the blocks it covers.
    let c = add(&mut m, 0, vec![1, 2, 7, 7, 7]);
    assert_eq!(admit_request(&mut m, c), (2, vec![(0, 0, d0)]));

    // A key covers the whole prefix through its block: equal later tokens do not match.
    let d = add(&mut m, 0, vec![7, 2, 3, 4, 5]);
    assert_eq!(admit_request(&mut m, d), (0, Vec::new()));
    assert_eq!(catalogue(&m, 0).len(), 2);
}

#[test]
fn requests_of_different_salts_share_no_block_or_snapshot() {
    // An appended, an overwritten and a `content` context.
    let vision = ContextDecl::new("vision", Kind::Append, 0, true);
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent(), vision], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5];
    let a = add_salted(&mut m, 0, prompt.clone(), b"tenant-a".to_vec());
    assert_eq!(admit_request(&mut m, a), (0, Vec::new()));

    // The commit publishes both blocks of `kv` and of `vision`, and the snapshot at 4.
    let top = pick(&mut m, a, 4);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    let landed = commit(&mut m, a, vec![1]);
    assert_eq!(landed.committed_pos, 4);
    assert_eq!(landed.published.len(), 5);
    let published: Vec<Key> = landed
        .published
        .iter()
        .map(|(_, _, key)| key.digest)
        .collect();

    // The same prompt under another salt maps nothing: every key it looks up differs.
    let b = add_salted(&mut m, 0, prompt.clone(), b"tenant-b".to_vec());
    assert_eq!(admit_request(&mut m, b), (0, Vec::new()));
    let landed_b = step(&mut m, b, 4, Vec::new());
    assert!(!landed_b.published.is_empty());
    for (_, _, key) in &landed_b.published {
        assert!(!published.contains(&key.digest));
    }

    // The same prompt under the first salt starts after the four positions it published,
    // mapping its four blocks and its snapshot.
    let c = add_salted(&mut m, 0, prompt, b"tenant-a".to_vec());
    let (prefix, mapped) = admit_request(&mut m, c);
    assert_eq!(prefix, 4);
    assert_eq!(mapped.len(), 5);
    for (_, _, digest) in &mapped {
        assert!(published.contains(digest));
    }
}

/// Adds a request whose chain values and block digests were hashed beforehand as `chain`.
fn add_chained(m: &mut Contexts, prompt: Vec<Token>, chain: Option<Chained>) -> usize {
    let input = Input::AddRequest(NewRequest {
        home: 0,
        prompt,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain,
    });
    match take(m, input).as_slice() {
        [Output::Added { request }] => *request,
        other => panic!("expected Added, got {other:?}"),
    }
}

/// A request registered with its chain and block digests hashed beforehand maps the cached
/// prefix of its own record, the same blocks a request hashed by the layer maps; ones of
/// another record, block size or declaration are not taken for it.
#[test]
fn a_chain_hashed_beforehand_maps_only_its_own_record() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5];
    let a = add(&mut m, 0, prompt.clone());
    admit_request(&mut m, a);
    assert_eq!(step(&mut m, a, 4, Vec::new()).published.len(), 2);
    let hashed = add(&mut m, 0, prompt.clone());
    let expected = admit_request(&mut m, hashed);
    assert_eq!(expected.0, 4);

    // The chain and digests of the same record map both published blocks, as hashing does.
    let computation = m.computation();
    let decls = m.decls().to_vec();
    let own = Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        2,
        computation,
        &decls,
    );
    let b = add_chained(&mut m, prompt.clone(), own);
    assert_eq!(admit_request(&mut m, b), expected);

    // Those of a record that shares no block, of another block size or of another computation
    // identity are hashed again from the record itself, which still maps the published blocks.
    let other = Chained::new(
        Vec::new(),
        vec![9, 9, 9, 9, 9],
        Vec::new(),
        2,
        computation,
        &decls,
    );
    let c = add_chained(&mut m, prompt.clone(), other);
    assert_eq!(admit_request(&mut m, c), expected);
    let wider = Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        4,
        computation,
        &decls,
    );
    let d = add_chained(&mut m, prompt.clone(), wider);
    assert_eq!(admit_request(&mut m, d), expected);
    let stale = Chained::new(Vec::new(), prompt.clone(), Vec::new(), 2, comp(2), &decls);
    let e = add_chained(&mut m, prompt, stale);
    assert_eq!(admit_request(&mut m, e), expected);
}

/// A request starts at the deepest block-aligned depth every context reaches: past the
/// overwritten context's only snapshot its appended blocks reach deeper, so it starts at that
/// snapshot, neither deeper nor at 0, and its admission states the depth the appended blocks
/// reach.
#[test]
fn an_admission_starts_at_the_deepest_depth_every_context_reaches() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    let a = add(&mut m, 0, prompt.clone());
    admit_request(&mut m, a);

    // Positions 0..4 publish blocks 0 and 1 and the snapshot at 4; positions 4..8 publish
    // blocks 2 and 3 and no snapshot.
    let top = pick(&mut m, a, 4);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    assert_eq!(commit(&mut m, a, vec![1]).published.len(), 3);
    assert_eq!(step(&mut m, a, 4, Vec::new()).published.len(), 2);

    // The appended context reaches 8, the overwritten one only 4 (and 0).
    let b = add(&mut m, 0, prompt);
    match take(&mut m, Input::Admit { request: b }).as_slice() {
        [
            Output::Admitted {
                prefix,
                reach,
                mapped,
                ..
            },
        ] => {
            assert_eq!((*prefix, *reach), (4, 8));
            assert_eq!(mapped.len(), 3);
        }
        other => panic!("expected Admitted, got {other:?}"),
    }
}

/// A request whose step ends where the cached appended blocks end takes the overwritten
/// context's snapshot there: a later request of the same prompt starts at that depth.
#[test]
fn a_step_that_ends_at_the_reach_lets_the_next_request_start_there() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    admit_request(&mut m, a);
    // Two steps of 4 positions that take no snapshot: blocks 0..4 alone.
    step(&mut m, a, 4, Vec::new());
    step(&mut m, a, 4, Vec::new());

    // A prompt that leaves `a`'s after 4 positions finds the blocks through 4 and no snapshot
    // past 0; its step that ends at its reach, 4, snapshots the state there.
    let shared = vec![1, 2, 3, 4, 50, 60, 70, 80, 90];
    let b = add(&mut m, 0, shared.clone());
    match take(&mut m, Input::Admit { request: b }).as_slice() {
        [Output::Admitted { prefix, reach, .. }] => assert_eq!((*prefix, *reach), (0, 4)),
        other => panic!("expected Admitted, got {other:?}"),
    }
    let top = pick(&mut m, b, 4);
    place(&mut m, b, top);
    forward(&mut m, b, Vec::new());
    commit(&mut m, b, vec![1]);

    // The next request of that prompt starts at 4.
    let c = add(&mut m, 0, shared);
    match take(&mut m, Input::Admit { request: c }).as_slice() {
        [Output::Admitted { prefix, reach, .. }] => assert_eq!((*prefix, *reach), (4, 4)),
        other => panic!("expected Admitted, got {other:?}"),
    }
}

/// A windowed context keeps only the blocks a step's end still reads, so a request's start stops
/// where a step ended while the unbounded blocks reach deeper: the admission's reach is the
/// depth the unbounded blocks reach, and a step ending there leaves the windowed blocks a later
/// request of the prompt starts from.
#[test]
fn a_windowed_context_s_blocks_are_left_where_the_unbounded_blocks_end() {
    let swa = ContextDecl::new("swa", Kind::Append, 1, false);
    let mut m = Contexts::new(4, 32, 8, 2, vec![kv(), swa], 1, comp(1));
    let a = add(&mut m, 0, (1..=17).collect());
    admit_request(&mut m, a);
    // Two steps of 8 positions: every block of `kv`, and of `swa` only blocks 1 and 3, which
    // the steps' ends read.
    step(&mut m, a, 8, Vec::new());
    step(&mut m, a, 8, Vec::new());

    // A prompt that leaves `a`'s after 12 positions: `kv` reaches 12, `swa` only 8.
    let shared: Vec<Token> = (1..=12).chain(50..55).collect();
    let b = add(&mut m, 0, shared.clone());
    match take(&mut m, Input::Admit { request: b }).as_slice() {
        [Output::Admitted { prefix, reach, .. }] => assert_eq!((*prefix, *reach), (8, 12)),
        other => panic!("expected Admitted, got {other:?}"),
    }
    step(&mut m, b, 4, Vec::new());

    // The next request of that prompt starts at 12.
    let c = add(&mut m, 0, shared);
    match take(&mut m, Input::Admit { request: c }).as_slice() {
        [Output::Admitted { prefix, reach, .. }] => assert_eq!((*prefix, *reach), (12, 12)),
        other => panic!("expected Admitted, got {other:?}"),
    }
}

/// A request that writes nothing publishes nothing: the blocks its commits fill stay its own, a
/// snapshot listed for it is refused, and a later request of its prompt maps nothing of it. It
/// still maps what the cache holds.
#[test]
fn a_request_that_writes_nothing_keeps_the_blocks_it_fills() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5];
    let unwritten = add_no_write(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, unwritten), (0, Vec::new()));

    // Positions 0..4 fill blocks 0 and 1 and cross the boundary at 4.
    let top = pick(&mut m, unwritten, 4);
    place(&mut m, unwritten, top);
    forward(&mut m, unwritten, Vec::new());
    let snapshot = take(
        &mut m,
        Input::Commit {
            request: unwritten,
            snapshots: vec![1],
            adopted: Vec::new(),
        },
    );
    assert!(refused(&snapshot));
    let landed = commit(&mut m, unwritten, Vec::new());
    assert_eq!(landed.committed_pos, 4);
    assert!(landed.published.is_empty());
    assert_eq!(cell(&m, unwritten, 0, 0), Cell::Own);
    assert_eq!(cell(&m, unwritten, 0, 1), Cell::Own);
    assert!(catalogue(&m, 0).is_empty());

    // A request of the same prompt finds nothing cached and publishes what it fills, the
    // snapshot at 4 included.
    let writer = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, writer), (0, Vec::new()));
    let top = pick(&mut m, writer, 4);
    place(&mut m, writer, top);
    forward(&mut m, writer, Vec::new());
    assert_eq!(commit(&mut m, writer, vec![1]).published.len(), 3);

    // A request that writes nothing maps what the cache holds.
    let reader = add_no_write(&mut m, 0, prompt);
    let (prefix, mapped) = admit_request(&mut m, reader);
    assert_eq!((prefix, mapped.len()), (4, 3));
}

#[test]
fn after_one_keys_cover_the_token_after_the_block() {
    // The same prompts over a plain context and over one declared `after(1)`.
    let starts = |decl: ContextDecl| {
        let mut m = Contexts::new(2, 16, 4, 2, vec![decl], 1, comp(1));
        let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
        admit_request(&mut m, a);
        let landed = step(&mut m, a, 4, Vec::new());
        assert_eq!(landed.published.len(), 2);

        let differs_after = add(&mut m, 0, vec![1, 2, 9, 9, 9]);
        let same_after = add(&mut m, 0, vec![1, 2, 3, 8, 8]);
        (
            admit_request(&mut m, differs_after),
            admit_request(&mut m, same_after),
        )
    };

    let (plain_differs, plain_same) = starts(kv());
    assert_eq!(plain_differs.0, 2);
    assert_eq!(plain_same.0, 2);

    // Block 0's key covers tokens 0..=2 under `after(1)`: a request whose token 2 differs
    // shares the block's own tokens but maps nothing.
    let (after_differs, after_same) =
        starts(ContextDecl::new("mtp", Kind::Append, 0, false).after(1));
    assert_eq!(after_differs, (0, Vec::new()));
    assert_eq!(after_same.0, 2);
    assert_eq!(after_same.1.len(), 1);
}

/// The caller lists the overwritten contexts it snapshots on every commit: a step whose kept
/// positions cross a block boundary takes their snapshots there, and one that crosses none (all
/// its drafts past the boundary rejected, or a decode step inside a block) takes none and still
/// commits.
#[test]
fn a_commit_that_crosses_no_boundary_takes_no_snapshot() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    let snapshot = |landed: &Landed| landed.published.iter().any(|(c, _, _)| *c == 1);

    // Positions 0..2 cross the boundary at 2: the snapshot there.
    let top = pick(&mut m, a, 2);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    assert!(snapshot(&commit(&mut m, a, vec![1])));

    // Bound 3 from position 2 computes through 5, past the boundary at 4, but both proposals are
    // rejected: position 2 alone stands, no boundary is crossed, and nothing is snapshotted.
    let top = pick(&mut m, a, 3);
    assert_eq!(top, 5);
    place(&mut m, a, top);
    forward(&mut m, a, vec![9]);
    let landed = commit(&mut m, a, vec![1]);
    assert_eq!(landed.committed_pos, 3);
    assert!(!snapshot(&landed));

    // The next step stands through 4 and crosses the boundary there.
    let top = pick(&mut m, a, 1);
    place(&mut m, a, top);
    forward(&mut m, a, vec![10]);
    let landed = commit(&mut m, a, vec![1]);
    assert_eq!(landed.committed_pos, 4);
    assert!(snapshot(&landed));

    // A context the caller lists must be overwritten.
    let top = pick(&mut m, a, 1);
    place(&mut m, a, top);
    forward(&mut m, a, vec![11]);
    let refused_kv = take(
        &mut m,
        Input::Commit {
            request: a,
            snapshots: vec![0],
            adopted: Vec::new(),
        },
    );
    assert!(refused(&refused_kv));
}

#[test]
fn commit_keeps_only_the_positions_that_stood() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    step(&mut m, a, 2, Vec::new());

    // Bound 3 from position 2 computes positions 2..5 over the record's token 2 and two
    // proposals; one proposal stood, so the step reports it and the token sampled after it.
    let top = pick(&mut m, a, 3);
    assert_eq!(top, 5);
    place(&mut m, a, top);
    forward(&mut m, a, vec![4, 5]);
    let landed = commit(&mut m, a, Vec::new());

    assert_eq!(landed.committed_pos, 4);
    assert_eq!(m.requests()[a].n, 4);
    assert_eq!(m.requests()[a].rec, vec![1, 2, 3, 4, 5]);
    // Block 1 (positions 2, 3) filled and is published; block 2 held only the rejected
    // proposal's position and is released.
    assert_eq!(
        landed
            .published
            .iter()
            .map(|(c, k, _)| (*c, *k))
            .collect::<Vec<_>>(),
        [(0, 1)]
    );
    assert_eq!(landed.released, [(0, 2)]);
    assert_eq!(cell(&m, a, 0, 2), Cell::Empty);
}

#[test]
fn a_commit_hands_the_pool_a_duplicate_once_and_keeps_it_the_requests_own() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    let b = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    // Both start before either published anything.
    assert_eq!(admit_request(&mut m, a), (0, Vec::new()));
    assert_eq!(admit_request(&mut m, b), (0, Vec::new()));

    let first = step(&mut m, a, 4, Vec::new());
    assert_eq!(first.published.len(), 2);
    assert_eq!(cell(&m, a, 0, 0), Cell::Shared(first.published[0].2.digest));

    // The second request's filled blocks are under keys the group holds: it hands the pool
    // its own copies under the same keys, and they stay its own cells, holding the same
    // positions; it releases nothing and the catalogue gains nothing.
    let second = step(&mut m, b, 4, Vec::new());
    assert_eq!(second.published, first.published);
    assert!(second.released.is_empty());
    assert_eq!(cell(&m, b, 0, 0), Cell::Own);
    assert_eq!(cell(&m, b, 0, 1), Cell::Own);
    assert_eq!(catalogue(&m, 0).len(), 2);

    // A later commit neither hands the pool the duplicates again nor gives them up.
    let third = step(&mut m, b, 2, Vec::new());
    assert_eq!(third.committed_pos, 6);
    assert!(third.published.iter().all(|(_, k, _)| *k >= 2));
    assert_eq!(cell(&m, b, 0, 0), Cell::Own);
    assert_eq!(cell(&m, b, 0, 1), Cell::Own);

    // The pool's answer to a duplicate's commit names the block it kept under the key: a known
    // block takes that identity even when it has one; an identity another block holds is
    // refused.
    let key = first.published[0].2.clone();
    let other = first.published[1].2.clone();
    for (block, key) in [
        (10, key.clone()),
        (11, other.clone()),
        (10, key.clone()),
        (12, key.clone()),
    ] {
        let digest = key.digest;
        assert_eq!(
            take(
                &mut m,
                Input::Learned {
                    group: 0,
                    block,
                    key
                }
            ),
            vec![Output::Learned {
                group: 0,
                block,
                digest
            }]
        );
    }
    assert!(refused(&take(
        &mut m,
        Input::Learned {
            group: 0,
            block: 12,
            key: other
        }
    )));
}

#[test]
fn forward_of_an_unplaced_step_is_refused_and_changes_nothing() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    let top = pick(&mut m, a, 2);

    let before = m.clone();
    assert!(refused(&take(
        &mut m,
        Input::Forward {
            request: a,
            tokens: Vec::new()
        }
    )));
    assert_eq!(m, before);
    // An answer naming another reservation than the one asked for is refused too.
    assert!(refused(&take(
        &mut m,
        Input::Placed {
            request: a,
            through: top + 1
        }
    )));
    assert_eq!(m, before);
    // Nothing ran, so nothing lands.
    assert!(refused(&take(
        &mut m,
        Input::Commit {
            request: a,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        }
    )));
    assert_eq!(m, before);

    place(&mut m, a, top);
    assert!(m.requests()[a].steps[0].placed);
    forward(&mut m, a, Vec::new());
    assert!(m.requests()[a].steps[0].forwarded);
}

#[test]
fn ahead_reserves_past_the_bound_until_no_step_stays() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    admit_request(&mut m, a);

    // A step of bound 2 reserves positions 0..2 and the drafter's position 2: cells 0 and 1.
    match take(
        &mut m,
        Input::Pick {
            request: a,
            bound: 2,
        },
    )
    .as_slice()
    {
        [
            Output::Picked {
                base: 0,
                top: 2,
                reserve,
                ..
            },
        ] => assert_eq!(reserve, &[(0, 3)]),
        other => panic!("expected Picked, got {other:?}"),
    }
    assert_eq!(cell(&m, a, 0, 1), Cell::Own);
    // A second step reserves past the first, through position 4 and its drafter's 5.
    let second = pick(&mut m, a, 2);
    assert_eq!(second, 4);
    assert_eq!(cell(&m, a, 0, 2), Cell::Own);
    assert_eq!(m.upper(a), 4);

    place(&mut m, a, 2);
    place(&mut m, a, 4);
    forward(&mut m, a, Vec::new());
    // The first step lands with the second still in flight: its reservation, the drafter's
    // position past it included, stays.
    let landed = commit(&mut m, a, Vec::new());
    assert_eq!(landed.committed_pos, 2);
    assert!(landed.released.is_empty());
    assert_eq!(cell(&m, a, 0, 2), Cell::Own);

    // The last step lands: the drafter's position past it (cell 2) is released and is never
    // published, while the blocks the committed positions filled are.
    forward(&mut m, a, Vec::new());
    let landed = commit(&mut m, a, Vec::new());
    assert_eq!(landed.committed_pos, 4);
    assert_eq!(landed.released, [(0, 2)]);
    assert_eq!(
        landed
            .published
            .iter()
            .map(|(c, k, _)| (*c, *k))
            .collect::<Vec<_>>(),
        [(0, 1)]
    );
    assert_eq!(cell(&m, a, 0, 2), Cell::Empty);
    assert_eq!(m.in_flight(a), 0);
}

#[test]
fn withdraw_and_short_release_only_the_reservations_the_pool_placed() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    admit_request(&mut m, a);
    let first = pick(&mut m, a, 2);
    pick(&mut m, a, 2);
    assert_eq!(cell(&m, a, 0, 2), Cell::Own);

    // Withdrawing the newest step, which the pool has not placed, empties what it alone
    // reserved; the first keeps its drafter's position 2 (cell 1). Cell 2 only an unplaced
    // reservation made private: the pool holds it until it answers that reservation's `Grow`,
    // and gives it up if it answers short, so it is dropped, not released.
    let out = take(&mut m, Input::Withdraw { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: Vec::new(),
            dropped: vec![(0, 2)],
        }]
    );
    assert_eq!((m.in_flight(a), m.upper(a)), (1, 2));
    assert_eq!(cell(&m, a, 0, 1), Cell::Own);

    // The pool places the first step but cannot place the second: Short drops the unplaced
    // one and its positions, and keeps the placed one. Cell 2 only the dropped reservation
    // reserved, and the pool gave it up when it answered short: it is dropped, not released.
    pick(&mut m, a, 2);
    place(&mut m, a, first);
    let out = take(&mut m, Input::Short { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: Vec::new(),
            dropped: vec![(0, 2)],
        }]
    );
    assert_eq!(m.in_flight(a), 1);
    assert!(refused(&take(&mut m, Input::Short { request: a })));

    // A step that ran cannot be withdrawn.
    forward(&mut m, a, Vec::new());
    assert!(refused(&take(&mut m, Input::Withdraw { request: a })));
    commit(&mut m, a, Vec::new());

    // Withdrawing the only step, unplaced, drops its whole reservation, the drafter's
    // included; withdrawing it once placed releases the same cells.
    pick(&mut m, a, 2);
    let out = take(&mut m, Input::Withdraw { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: Vec::new(),
            dropped: vec![(0, 1), (0, 2)],
        }]
    );
    let placed = pick(&mut m, a, 2);
    place(&mut m, a, placed);
    let out = take(&mut m, Input::Withdraw { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: vec![(0, 1), (0, 2)],
            dropped: Vec::new(),
        }]
    );
    assert!(
        m.requests()[a].tab[0][1..]
            .iter()
            .all(|c| *c == Cell::Empty)
    );
}

/// A Short with no step left in flight releases the positions an earlier, placed step reserved
/// through its drafter's `ahead` (the pool holds their pages), and only drops the cells the
/// short reservation itself reserved (the pool gave them up when it answered short).
#[test]
fn short_releases_only_what_the_pool_placed() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    admit_request(&mut m, a);

    // The first step reserves positions 0 .. 2 and its drafter's position 2 (cells 0 and 1),
    // and the pool places it. The second reserves 2 .. 4 and position 4: cell 2 is its own.
    let first = pick(&mut m, a, 2);
    place(&mut m, a, first);
    pick(&mut m, a, 2);
    assert_eq!(cell(&m, a, 0, 2), Cell::Own);

    // The first lands at position 2: the second still reserves through position 4.
    forward(&mut m, a, Vec::new());
    let landed = commit(&mut m, a, Vec::new());
    assert_eq!(landed.committed_pos, 2);
    assert!(landed.released.is_empty());

    // The pool cannot place the second. Cell 1 (the first step's drafter's position) the pool
    // holds and is released; cell 2 only the short reservation reserved and is dropped.
    let out = take(&mut m, Input::Short { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: vec![(0, 1)],
            dropped: vec![(0, 2)],
        }]
    );
    assert_eq!(m.in_flight(a), 0);
    assert!(
        m.requests()[a].tab[0][1..]
            .iter()
            .all(|c| *c == Cell::Empty)
    );
}

/// When several unplaced reservations are dropped, a later one may start below an earlier
/// one (a commit between them shortened the reservation): what Short drops starts at the
/// lowest of their watermarks, so a block a later reservation took back after a commit released
/// it is dropped too.
#[test]
fn short_drops_from_the_lowest_watermark() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1]);
    admit_request(&mut m, a);

    // The first step reserves positions 0 .. 4 and position 4 (cells 0, 1 and 2) and is placed;
    // the second reserves 4 .. 5 and position 5, within cell 2: its watermark is 5.
    let first = pick(&mut m, a, 4);
    place(&mut m, a, first);
    pick(&mut m, a, 1);

    // The first lands at position 1, past the one-token record: the reservation now ends at
    // position 2 and its drafter's 3, so cell 2 is released.
    forward(&mut m, a, vec![9]);
    let landed = commit(&mut m, a, Vec::new());
    assert_eq!(landed.committed_pos, 1);
    assert_eq!(landed.released, [(0, 2)]);

    // A third step reserves positions 2 .. 5 and position 5 from watermark 3: cell 2 is its own
    // again, below the second step's watermark.
    pick(&mut m, a, 3);
    assert_eq!(cell(&m, a, 0, 2), Cell::Own);

    // The pool cannot place either. Cell 1, held since the first step, is released; cell 2,
    // which only the third reserved, is dropped.
    let out = take(&mut m, Input::Short { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 2,
            released: vec![(0, 1)],
            dropped: vec![(0, 2)],
        }]
    );
}

/// A step that lands while the pool has not answered the reservation behind it releases only
/// the blocks the pool holds whatever it answers. The blocks past the shortened reservation that
/// only the unplaced reservation made private the pool holds only until it answers that
/// reservation's `Grow`, and gives up if it answers short: the commit drops them, so a release of
/// them can never reach the pool after it answered short.
#[test]
fn a_commit_before_the_pools_answer_drops_what_only_the_unplaced_reservation_reserved() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1]);
    admit_request(&mut m, a);

    // The first step reserves positions 0 .. 4 and position 4 (cells 0, 1 and 2) and is placed.
    // The second reserves 4 .. 8 and position 8 from watermark 5: cells 3 and 4 are its own, and
    // the pool has not answered it.
    let first = pick(&mut m, a, 4);
    place(&mut m, a, first);
    pick(&mut m, a, 4);
    assert_eq!(cell(&m, a, 0, 4), Cell::Own);

    // The first lands at position 1, past the one-token record: the reservation now ends at
    // position 5 and its drafter's 6, so cells 3 and 4 are emptied. Only the unplaced second
    // reservation made them private: they are dropped, and nothing is released.
    forward(&mut m, a, vec![9]);
    let landed = commit(&mut m, a, Vec::new());
    assert_eq!(landed.committed_pos, 1);
    assert_eq!(landed.released, Vec::<(usize, usize)>::new());
    assert_eq!(landed.dropped, [(0, 3), (0, 4)]);
    assert_eq!(cell(&m, a, 0, 3), Cell::Empty);
    assert_eq!(cell(&m, a, 0, 4), Cell::Empty);

    // The pool then answers short: the second step's other cells, which the first step's
    // placement holds, are released; nothing is dropped twice.
    let out = take(&mut m, Input::Short { request: a });
    assert_eq!(
        out,
        vec![Output::Withdrawn {
            request: a,
            steps: 1,
            released: vec![(0, 1), (0, 2)],
            dropped: Vec::new(),
        }]
    );
}

/// A request discarded while the pool has not answered its newest reservation releases only the
/// blocks the pool holds whatever it answers; the blocks only the unplaced reservation made
/// private it drops, so a release of them can never reach the pool after it answered short.
#[test]
fn a_discard_before_the_pools_answer_drops_what_only_the_unplaced_reservation_reserved() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![mtp()], 1, comp(1));
    let a = add(&mut m, 0, vec![1]);
    admit_request(&mut m, a);

    // The first step reserves positions 0 .. 4 and position 4 (cells 0, 1 and 2) and is placed.
    // The second reserves 4 .. 8 and position 8 from watermark 5: cells 3 and 4 are its own, and
    // the pool has not answered it.
    let first = pick(&mut m, a, 4);
    place(&mut m, a, first);
    pick(&mut m, a, 4);

    let out = take(&mut m, Input::Discard { request: a });
    match out.as_slice() {
        [
            Output::Discarded {
                released, dropped, ..
            },
        ] => {
            let mut released = released.clone();
            released.sort();
            let mut dropped = dropped.clone();
            dropped.sort();
            assert_eq!(released, [(0, 0), (0, 1), (0, 2)]);
            assert_eq!(dropped, [(0, 3), (0, 4)]);
        }
        other => panic!("expected Discarded, got {other:?}"),
    }
}

/// A request ends whatever it has in flight: a waiting one and a running one with no step in
/// flight are discarded too, holding nothing afterwards, and their slots are then reusable. A
/// request that ended is not discarded again.
#[test]
fn a_waiting_or_idle_running_request_is_discarded() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let waiting = add(&mut m, 0, vec![1, 2, 3]);
    let idle = add(&mut m, 0, vec![4, 5, 6]);
    admit_request(&mut m, idle);

    for r in [waiting, idle] {
        assert!(matches!(
            take(&mut m, Input::Discard { request: r }).as_slice(),
            [Output::Discarded { request, .. }] if *request == r
        ));
        assert_eq!(m.requests()[r].state, RequestState::Done);
        assert!(refused(&take(&mut m, Input::Discard { request: r })));
        assert_eq!(
            take(&mut m, Input::Forget { request: r }),
            vec![Output::Forgotten { request: r }]
        );
    }
}

#[test]
fn forget_then_add_request_reuses_the_slot() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    let b = add(&mut m, 0, vec![4, 5, 6]);
    assert_eq!((a, b), (0, 1));
    assert!(refused(&take(&mut m, Input::Forget { request: a })));

    // The request ends with a step in flight the pool has not placed: the cell only that step
    // reserved is dropped, never released.
    admit_request(&mut m, a);
    pick(&mut m, a, 2);
    match take(&mut m, Input::Discard { request: a }).as_slice() {
        [
            Output::Discarded {
                released, dropped, ..
            },
        ] => {
            assert_eq!(released, &[]);
            assert_eq!(dropped, &[(0, 0)]);
        }
        other => panic!("expected Discarded, got {other:?}"),
    }
    assert_eq!(m.requests()[a].state, RequestState::Done);

    assert_eq!(
        take(&mut m, Input::Forget { request: a }),
        vec![Output::Forgotten { request: a }]
    );
    assert_eq!(m.requests()[a].state, RequestState::Free);
    assert!(m.requests()[a].rec.is_empty());

    // The next request takes the lowest free slot; with none free, a new one.
    assert_eq!(add(&mut m, 0, vec![7, 8, 9]), a);
    assert_eq!(m.requests()[a].state, RequestState::Waiting);
    assert_eq!(m.requests()[a].rec, vec![7, 8, 9]);
    assert_eq!(add(&mut m, 0, vec![7, 8, 9]), 2);

    admit_request(&mut m, b);
    assert!(refused(&take(&mut m, Input::Forget { request: b })));
}

#[test]
fn learned_binds_or_adds_a_block_and_reclaim_refuses_a_held_one() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 2, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    let landed = step(&mut m, a, 2, Vec::new());
    let key = landed.published[0].2.clone();
    let digest = key.digest;
    assert_eq!(m.shared_blocks(0).next().unwrap().1.id, None);

    // The pool names the block the commit published in group 0, and states a copy of it in
    // group 1.
    let out = take(
        &mut m,
        Input::Learned {
            group: 0,
            block: 10,
            key: key.clone(),
        },
    );
    assert_eq!(
        out,
        vec![Output::Learned {
            group: 0,
            block: 10,
            digest
        }]
    );
    assert_eq!(m.shared_blocks(0).next().unwrap().1.id, Some(10));
    let out = take(
        &mut m,
        Input::Learned {
            group: 1,
            block: 11,
            key: key.clone(),
        },
    );
    assert_eq!(
        out,
        vec![Output::Learned {
            group: 1,
            block: 11,
            digest
        }]
    );
    assert_eq!(catalogue(&m, 1), [digest]);
    // One identity names one block.
    assert!(refused(&take(
        &mut m,
        Input::Learned {
            group: 1,
            block: 10,
            key: key.clone()
        }
    )));

    // A running request of group 0 holds block 10; nobody holds block 11.
    assert!(refused(&take(&mut m, Input::Reclaim { block: 10 })));
    let out = take(&mut m, Input::Reclaim { block: 11 });
    assert_eq!(
        out,
        vec![Output::Reclaimed {
            group: 1,
            block: 11,
            digest
        }]
    );
    assert!(catalogue(&m, 1).is_empty());

    // A block the pool states in group 1 serves a prefix hit there.
    take(
        &mut m,
        Input::Learned {
            group: 1,
            block: 12,
            key,
        },
    );
    let b = add(&mut m, 1, vec![1, 2, 9]);
    assert_eq!(admit_request(&mut m, b), (2, vec![(0, 0, digest)]));
    assert!(refused(&take(&mut m, Input::Reclaim { block: 12 })));

    // Once no request holds it, the block is reclaimed.
    take(&mut m, Input::Preempt { request: a });
    let out = take(&mut m, Input::Reclaim { block: 10 });
    assert_eq!(
        out,
        vec![Output::Reclaimed {
            group: 0,
            block: 10,
            digest
        }]
    );
    assert!(refused(&take(&mut m, Input::Reclaim { block: 99 })));
}

/// A fault loses the steps in flight on its group only: a request of another group keeps its
/// steps and positions.
#[test]
fn a_fault_of_one_group_leaves_another_groups_requests_untouched() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 2, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    admit_request(&mut m, a);
    let b = add(&mut m, 1, vec![1, 2, 3, 4, 5]);
    admit_request(&mut m, b);
    let top = pick(&mut m, a, 2);
    place(&mut m, a, top);
    let top = pick(&mut m, b, 2);
    place(&mut m, b, top);
    let spared = m.requests()[b].clone();

    match take(&mut m, Input::Fault { group: 0 }).as_slice() {
        [Output::FaultRecovered { reset, kept, .. }] => {
            assert!(reset.is_empty());
            assert_eq!(kept, &[a]);
        }
        other => panic!("expected FaultRecovered, got {other:?}"),
    }
    assert_eq!(m.in_flight(a), 0);
    assert_eq!(m.requests()[b], spared);

    // With no step in flight on group 0 any more, its fault is refused.
    assert!(refused(&take(&mut m, Input::Fault { group: 0 })));
}

#[test]
fn fault_keeps_appended_positions_and_restarts_a_written_overwritten_value() {
    // Appended contexts only: a lost step costs the request nothing it committed.
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    assert!(refused(&take(&mut m, Input::Fault { group: 0 })));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    admit_request(&mut m, a);
    step(&mut m, a, 2, Vec::new());
    let top = pick(&mut m, a, 2);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    match take(&mut m, Input::Fault { group: 0 }).as_slice() {
        [
            Output::FaultRecovered {
                reset,
                kept,
                released,
            },
        ] => {
            assert!(reset.is_empty());
            assert_eq!(kept, &[a]);
            assert_eq!(released, &[(a, 0, 1)]);
        }
        other => panic!("expected FaultRecovered, got {other:?}"),
    }
    assert_eq!(
        (m.requests()[a].state, m.requests()[a].n, m.in_flight(a)),
        (RequestState::Running, 2, 0)
    );

    // With an overwritten context, a step that has not run leaves its value intact...
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    admit_request(&mut m, a);
    let top = pick(&mut m, a, 2);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    let landed = commit(&mut m, a, vec![1]);
    assert_eq!(landed.published.len(), 2);
    pick(&mut m, a, 1);
    take(&mut m, Input::Fault { group: 0 });
    assert_eq!(
        (m.requests()[a].state, m.requests()[a].n),
        (RequestState::Running, 2)
    );
    assert!(m.requests()[a].live[1]);

    // ...but one that ran overwrote it in place: the request starts again from what it can map.
    let top = pick(&mut m, a, 1);
    place(&mut m, a, top);
    forward(&mut m, a, Vec::new());
    match take(&mut m, Input::Fault { group: 0 }).as_slice() {
        [Output::FaultRecovered { reset, kept, .. }] => {
            assert_eq!(reset, &[a]);
            assert!(kept.is_empty());
        }
        other => panic!("expected FaultRecovered, got {other:?}"),
    }
    let req = &m.requests()[a];
    assert_eq!((req.state, req.n), (RequestState::Waiting, 0));
    assert!(req.tab.iter().flatten().all(|c| *c == Cell::Empty) && !req.live[1]);
    // The published block and snapshot at depth 2 restart it there.
    match take(&mut m, Input::Admit { request: a }).as_slice() {
        [
            Output::Admitted {
                prefix: 2, live, ..
            },
        ] => assert_eq!(live, &[1]),
        other => panic!("expected Admitted at depth 2, got {other:?}"),
    }
}

#[test]
fn move_group_keeps_positions_and_copies_the_shared_blocks_the_group_lacks() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 2, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    admit_request(&mut m, a);
    step(&mut m, a, 4, Vec::new());
    let held = catalogue(&m, 0);
    assert_eq!(held.len(), 2);

    pick(&mut m, a, 1);
    assert!(refused(&take(
        &mut m,
        Input::MoveGroup {
            request: a,
            group: 1
        }
    )));
    take(&mut m, Input::Withdraw { request: a });
    assert!(refused(&take(
        &mut m,
        Input::MoveGroup {
            request: a,
            group: 0
        }
    )));
    assert!(refused(&take(
        &mut m,
        Input::MoveGroup {
            request: a,
            group: 2
        }
    )));

    let tab = m.requests()[a].tab.clone();
    match take(
        &mut m,
        Input::MoveGroup {
            request: a,
            group: 1,
        },
    )
    .as_slice()
    {
        [
            Output::MovedGroup {
                from: 0,
                to: 1,
                copied,
                ..
            },
        ] => {
            let mut copied = copied.clone();
            copied.sort();
            assert_eq!(copied, held);
        }
        other => panic!("expected MovedGroup, got {other:?}"),
    }
    let req = &m.requests()[a];
    assert_eq!((req.group, req.state, req.n), (1, RequestState::Running, 4));
    assert_eq!(req.tab, tab);
    assert_eq!(catalogue(&m, 1), held);
    assert!(m.shared_blocks(1).all(|(_, s)| s.id.is_none()));

    // Group 1 now serves the prefix; moving back copies nothing group 0 already holds.
    let b = add(&mut m, 1, vec![1, 2, 3, 4, 9]);
    assert_eq!(admit_request(&mut m, b).0, 4);
    match take(
        &mut m,
        Input::MoveGroup {
            request: a,
            group: 0,
        },
    )
    .as_slice()
    {
        [Output::MovedGroup { copied, .. }] => assert!(copied.is_empty()),
        other => panic!("expected MovedGroup, got {other:?}"),
    }

    // A waiting request moves with nothing to copy.
    let c = add(&mut m, 0, vec![5, 6, 7]);
    match take(
        &mut m,
        Input::MoveGroup {
            request: c,
            group: 1,
        },
    )
    .as_slice()
    {
        [Output::MovedGroup { copied, .. }] => assert!(copied.is_empty()),
        other => panic!("expected MovedGroup, got {other:?}"),
    }
    assert_eq!(m.requests()[c].group, 1);
}

/// The executable state grows linearly with the tokens one request commits.
///
/// A request with a 240-token prompt commits 10,000 steps of one token each over one appended
/// context with 16-position blocks. `footprint()` counts allocated capacity in machine words;
/// for a record of `t` tokens it holds:
/// - the record: its capacity grows by doubling from the prompt's, so it is at most `2t`
///   tokens, two per word: at most `t` words;
/// - the chain: `t / B + 1` digests whose capacity is at most twice that, `KEY` words each;
/// - the catalogue: one entry per filled block, `KEY + SHARED` words each;
/// - the cells and live flags, sized at construction by `max_len`, and the chain and record
///   of the prompt: all in the footprint measured after the prompt's positions committed.
///
/// So `footprint(t) <= a·t + b` with `a = 1 + (3·KEY + SHARED) / B` words per token and `b`
/// the footprint after the prompt plus two digests of rounding.
///
/// The record and the chain double their capacity whenever they fill, so their capacity
/// relative to their length repeats with every doubling of the length. The growth is compared
/// at record lengths 5,120 and 10,240, the same point of that cycle: a linear footprint grows
/// over the last half of the record (5,120 to 10,240 tokens) by no more per token than over
/// the run before it (240 to 5,120 tokens), which starts from the prompt's exact capacity. A
/// term quadratic in the tokens grows three times as much per token over the last half.
#[test]
fn footprint_grows_linearly_with_committed_tokens() {
    const B: usize = 16;
    const PROMPT: usize = 240;
    const STEPS: usize = 10_000;
    const MIDPOINT: usize = 5_120;
    const END: usize = PROMPT + STEPS;

    let word = core::mem::size_of::<usize>();
    let key = core::mem::size_of::<Key>().div_ceil(word);
    let shared = core::mem::size_of::<Shared>().div_ceil(word);

    // The request never reaches its length: one position past the last step stays free.
    let mut m = Contexts::new(B, END + 1, PROMPT, 1, vec![kv()], 1, comp(1));
    let prompt: Vec<Token> = (0..PROMPT as u32).map(|t| t % 7 + 1).collect();
    assert_eq!(prompt.capacity(), PROMPT);
    let r = add(&mut m, 0, prompt);
    admit_request(&mut m, r);
    // The prompt's positions but its last, which the first one-token step computes.
    step(&mut m, r, PROMPT - 1, Vec::new());
    assert_eq!(m.requests()[r].rec.len(), PROMPT);

    let base = m.footprint();
    let bound = |tokens: usize| base + 2 * key + (tokens * (B + 3 * key + shared)).div_ceil(B);
    let mut at_midpoint = 0;

    for i in 0..STEPS {
        // `check()` reads every position; every 1,000 steps keeps the run short in debug.
        let checked = i % 1_000 == 0;
        let token = (i % 4) as Token + 1;
        let n = m.requests()[r].n;
        let inputs = [
            Input::Pick {
                request: r,
                bound: 1,
            },
            Input::Placed {
                request: r,
                through: n + 1,
            },
            Input::Forward {
                request: r,
                tokens: vec![token],
            },
            Input::Commit {
                request: r,
                snapshots: Vec::new(),
                adopted: Vec::new(),
            },
        ];
        for input in inputs {
            m.take(input);
            let out = drain(&mut m);
            assert!(!refused(&out), "step {i} refused: {out:?}");
        }
        if checked && let Err(err) = m.check() {
            panic!("invariant violated at step {i}: {err}");
        }

        let tokens = m.requests()[r].rec.len();
        assert_eq!(tokens, PROMPT + i + 1);
        let footprint = m.footprint();
        assert!(
            footprint <= bound(tokens),
            "footprint {footprint} exceeds {} at {tokens} tokens",
            bound(tokens)
        );
        if tokens == MIDPOINT {
            at_midpoint = footprint;
        }
    }
    let at_end = m.footprint();
    assert_eq!(m.requests()[r].rec.len(), END);
    assert_eq!(END, 2 * MIDPOINT);

    // Per-token growth, compared by cross-multiplying the token counts of the two spans.
    let first = (at_midpoint - base) * (END - MIDPOINT);
    let last = (at_end - at_midpoint) * (MIDPOINT - PROMPT);
    assert!(
        last <= first,
        "growth per token rose: {} words over {} tokens, then {} over {}",
        at_midpoint - base,
        MIDPOINT - PROMPT,
        at_end - at_midpoint,
        END - MIDPOINT
    );
}

/// Names the shared block of group `group` under `digest` as the pool's block `block`.
fn name_block(m: &mut Contexts, group: usize, block: usize, key: BlockKey) {
    let digest = key.digest;
    let out = take(m, Input::Learned { group, block, key });
    assert_eq!(
        out,
        vec![Output::Learned {
            group,
            block,
            digest
        }]
    );
}

#[test]
fn a_demoted_block_counts_for_a_request_only_once_the_pool_loaded_it() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    let key = step(&mut m, a, 2, Vec::new()).published[0].2.clone();
    let digest = key.digest;
    name_block(&mut m, 0, 10, key);

    // A block a running request holds is not evicted; once it ended, the block leaves the
    // group and the tier keeps it.
    assert!(refused(&take(&mut m, Input::Demote { block: 10 })));
    take(&mut m, Input::Discard { request: a });
    let out = take(&mut m, Input::Demote { block: 10 });
    assert_eq!(
        out,
        vec![Output::Demoted {
            group: 0,
            block: 10,
            digest
        }]
    );
    assert!(catalogue(&m, 0).is_empty());
    assert_eq!(m.tier_blocks().len(), 1);

    // A request of the same prefix would map it once loaded; admitted before, it maps nothing.
    let b = add(&mut m, 0, vec![1, 2, 4]);
    assert_eq!(m.tier_hits(b), vec![(0, 0, digest)]);
    assert_eq!(admit_request(&mut m, b), (0, Vec::new()));

    // Loaded into the group, the block maps for the next request.
    let c = add(&mut m, 0, vec![1, 2, 5]);
    let out = take(
        &mut m,
        Input::Load {
            group: 0,
            block: 11,
            digest,
        },
    );
    assert_eq!(
        out,
        vec![Output::Loaded {
            group: 0,
            block: 11,
            digest
        }]
    );
    assert!(m.tier_hits(c).is_empty());
    assert_eq!(admit_request(&mut m, c), (2, vec![(0, 0, digest)]));

    // A load of a digest the group knows, or under an identity the pool named already, is
    // refused; so is a store of a digest the tier holds.
    assert!(refused(&take(
        &mut m,
        Input::Load {
            group: 0,
            block: 12,
            digest
        }
    )));
    assert!(refused(&take(
        &mut m,
        Input::Store {
            group: 0,
            block: 11
        }
    )));
}

/// A block the pool states its host tier holds (another scheduler stored it) counts as a block
/// this layer stored: a request of its prefix is told to load it, and once the pool loaded it,
/// admission maps it. A statement of a digest the tier holds, of a key of another declaration,
/// or of a tail is refused and changes nothing.
#[test]
fn a_block_the_tier_holds_for_another_scheduler_loads_as_a_stored_one() {
    // Another scheduler's layer publishes the block of the prompt's first two positions.
    let mut other = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut other, 0, vec![1, 2, 3]);
    admit_request(&mut other, a);
    let key = step(&mut other, a, 2, Vec::new()).published[0].2.clone();
    let (digest, form) = (key.digest, key.form);

    // This layer knows nothing of it until the pool states its tier holds it.
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let b = add(&mut m, 0, vec![1, 2, 4]);
    assert!(m.tier_hits(b).is_empty());
    let out = take(
        &mut m,
        Input::TierLearned {
            key: BlockKey::stated(comp(1), 0, form, digest),
        },
    );
    assert_eq!(out, vec![Output::TierLearned { digest }]);
    assert!(catalogue(&m, 0).is_empty());
    assert_eq!(m.tier_hits(b), vec![(0, 0, digest)]);

    // Refused, changing nothing: the digest again, an undeclared context, and a tail.
    for key in [
        BlockKey::stated(comp(1), 0, form, digest),
        BlockKey::stated(comp(1), 1, form, Key([9; 32])),
        BlockKey::stated(comp(1), 0, KeyForm::Tail, Key([9; 32])),
    ] {
        assert!(refused(&take(&mut m, Input::TierLearned { key })));
    }
    assert_eq!(m.tier_blocks().len(), 1);

    // Loaded into the group, it maps for the waiting request.
    let out = take(
        &mut m,
        Input::Load {
            group: 0,
            block: 11,
            digest,
        },
    );
    assert_eq!(
        out,
        vec![Output::Loaded {
            group: 0,
            block: 11,
            digest
        }]
    );
    assert!(m.tier_hits(b).is_empty());
    assert_eq!(admit_request(&mut m, b), (2, vec![(0, 0, digest)]));
}

#[test]
fn tier_evict_forgets_detached_tier_blocks_and_allows_re_storing() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);
    let key = step(&mut m, a, 2, Vec::new()).published[0].2.clone();
    let digest = key.digest;
    take(&mut m, Input::Discard { request: a });
    take(
        &mut m,
        Input::Learned {
            group: 0,
            block: 7,
            key: key.clone(),
        },
    );
    take(&mut m, Input::Demote { block: 7 });
    assert_eq!(m.tier_blocks().len(), 1);
    let b = add(&mut m, 0, vec![1, 2, 4]);
    assert_eq!(m.tier_hits(b), vec![(0, 0, digest)]);

    // Evicting the detached tier block removes it from `tier_blocks` and clears `tier_hits`.
    assert_eq!(
        take(&mut m, Input::TierEvict { digest }),
        vec![Output::TierEvicted { digest }]
    );
    assert_eq!(m.tier_blocks().len(), 0);
    assert!(m.tier_hits(b).is_empty());
    assert!(refused(&take(&mut m, Input::TierEvict { digest })));

    // Once recomputed and re-learned on the device, a subsequent switch can store/demote it again.
    take(
        &mut m,
        Input::Learned {
            group: 0,
            block: 9,
            key,
        },
    );
    assert_eq!(
        take(&mut m, Input::Store { group: 0, block: 9 }),
        vec![Output::Stored {
            group: 0,
            block: 9,
            digest
        }]
    );
    assert_eq!(m.tier_blocks().len(), 1);
}

#[test]
fn a_tier_hit_counts_only_through_the_depth_every_context_reaches() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3]);
    admit_request(&mut m, a);

    // The commit publishes the first block of the appended context but takes no snapshot of
    // the overwritten one; the pool stores the block in the tier and evicts it.
    let key = step(&mut m, a, 2, Vec::new()).published[0].2.clone();
    let digest = key.digest;
    name_block(&mut m, 0, 10, key);
    let out = take(
        &mut m,
        Input::Store {
            group: 0,
            block: 10,
        },
    );
    assert_eq!(
        out,
        vec![Output::Stored {
            group: 0,
            block: 10,
            digest
        }]
    );
    take(&mut m, Input::Discard { request: a });
    assert!(refused(&take(
        &mut m,
        Input::Store {
            group: 0,
            block: 10
        }
    )));
    take(&mut m, Input::Demote { block: 10 });

    // The appended context reaches depth 2 through the tier, the overwritten one does not:
    // nothing is worth loading, and admission starts at 0.
    let b = add(&mut m, 0, vec![1, 2, 4]);
    assert!(m.tier_hits(b).is_empty());
    assert_eq!(admit_request(&mut m, b).0, 0);

    // With the block loaded anyway, admission still starts where every context reaches.
    take(
        &mut m,
        Input::Load {
            group: 0,
            block: 11,
            digest,
        },
    );
    let c = add(&mut m, 0, vec![1, 2, 5]);
    assert_eq!(admit_request(&mut m, c), (0, Vec::new()));
}

/// P/D disaggregation: a request imports the positions another host computed as one step that
/// may exceed the step bound, never past its record and never beside a step in flight. The step
/// lands by the ordinary forward and commit: the blocks it filled and the snapshot at the block
/// boundary below its last position are published under the layer's own keys, so a request of
/// the same record maps them (from the boundary below, not from the position the import reached).
#[test]
fn an_import_lands_as_a_step_and_publishes_under_its_own_keys() {
    let mut m = Contexts::new(2, 16, 1, 2, vec![kv(), recurrent()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    let b = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(admit_request(&mut m, a).0, 0);

    // Past the record, refused; through it, a step of five positions past the bound of one.
    assert!(refused(&take(
        &mut m,
        Input::Import {
            request: a,
            through: 6
        }
    )));
    let top = match take(
        &mut m,
        Input::Import {
            request: a,
            through: 5,
        },
    )
    .as_slice()
    {
        [Output::Picked { base: 0, top, .. }] => *top,
        other => panic!("expected Picked, got {other:?}"),
    };
    assert_eq!(top, 5);
    // A second import beside the step in flight is refused, as a pick past the bound is.
    assert!(refused(&take(
        &mut m,
        Input::Import {
            request: a,
            through: 5
        }
    )));
    assert!(refused(&take(
        &mut m,
        Input::Pick {
            request: a,
            bound: 2
        }
    )));

    place(&mut m, a, top);
    forward(&mut m, a, vec![9]);
    let landed = commit(&mut m, a, vec![1]);
    assert_eq!(landed.committed_pos, 5);
    // Two blocks of the appended context and the snapshot at position 4.
    let published: Vec<(usize, usize)> =
        landed.published.iter().map(|(c, k, _)| (*c, *k)).collect();
    assert_eq!(published, vec![(0, 0), (0, 1), (1, 1)]);

    // The other request maps both blocks and the snapshot at 4 under its own keys.
    let (prefix, mapped) = admit_request(&mut m, b);
    assert_eq!(prefix, 4);
    assert_eq!(mapped.len(), 3);
}

/// A running request whose committed positions end inside a block keeps that partial block as a
/// tail, which no request holds; a request that continues its tokens maps the full blocks and
/// starts past the tail in a private copy of it, from which it steps on. A declaration with an
/// overwritten context, and a request that ends at a block boundary, keep no tail.
#[test]
fn a_continuation_clones_the_tail_its_predecessor_kept() {
    let mut m = Contexts::new(4, 32, 8, 2, vec![kv()], 1, comp(1));
    let a = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6]);
    admit_request(&mut m, a);
    let landed = step(&mut m, a, 6, vec![7]);
    assert_eq!(landed.committed_pos, 6);
    let full = landed.published[0].2.digest;

    // Six positions: block 0 full, block 1 holding two.
    let tail = match take(&mut m, Input::KeepTail { request: a }).as_slice() {
        [
            Output::TailKept {
                tokens: 2,
                published,
                ..
            },
        ] => match published.as_slice() {
            [(0, 1, key)] => {
                assert_eq!(key.form, KeyForm::Tail);
                key.digest
            }
            other => panic!("expected one tail, got {other:?}"),
        },
        other => panic!("expected TailKept, got {other:?}"),
    };
    assert_ne!(tail, full);
    assert_eq!(
        cell(&m, a, 0, 1),
        Cell::Own,
        "the tail stays the request's own block"
    );
    assert!(matches!(
        take(&mut m, Input::KeepTail { request: a }).as_slice(),
        [Output::TailKept { published, .. }] if published.is_empty()
    ));
    take(&mut m, Input::Discard { request: a });

    // Its continuation holds its prompt and the token it generated.
    let b = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    match take(&mut m, Input::Admit { request: b }).as_slice() {
        [
            Output::Admitted {
                prefix,
                mapped,
                cloned,
                ..
            },
        ] => {
            assert_eq!(*prefix, 6);
            assert_eq!(mapped, &vec![(0, 0, full)]);
            assert_eq!(cloned, &vec![(0, 1, tail)]);
        }
        other => panic!("expected Admitted, got {other:?}"),
    }
    assert_eq!(cell(&m, b, 0, 1), Cell::Own, "the clone is private");
    assert_eq!(step(&mut m, b, 1, vec![8]).committed_pos, 7);

    // A block boundary leaves no partial block; an overwritten context takes no tail.
    let c = add(&mut m, 0, vec![9, 9, 9, 9, 9]);
    admit_request(&mut m, c);
    step(&mut m, c, 4, Vec::new());
    assert!(refused(&take(&mut m, Input::KeepTail { request: c })));
    let mut hybrid = Contexts::new(4, 32, 8, 2, vec![kv(), recurrent()], 1, comp(1));
    let h = add(&mut hybrid, 0, vec![1, 2, 3, 4, 5, 6]);
    admit_request(&mut hybrid, h);
    step(&mut hybrid, h, 6, vec![7]);
    assert!(refused(&take(&mut hybrid, Input::KeepTail { request: h })));
}

/// Reclaiming unheld blocks and learning new block identities with a full 128K prefix cache and
/// 64 running requests stays bounded per operation instead of scanning every shared block and
/// every running request's table.
#[test]
#[expect(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "times full-cache learn and reclaim to catch O(N^2) regressions"
)]
fn reclaim_and_learned_stay_fast_at_full_prefix_cache_scale() {
    let block_size = 64usize;
    let max_len = 131_072usize;
    let decls = vec![
        ContextDecl::new("rows", Kind::Append, 0, false),
        ContextDecl::new("drafter", Kind::Append, 0, false),
    ];
    let mut m = Contexts::new(block_size, max_len, 16_384, 2, decls, 1, comp(1));

    // Helper calling the machine directly without running the O(R * L) `check()` invariant scan
    // after each of the 20,000+ setup transitions (we check once before and after the timed pass).
    let take_raw = |m: &mut Contexts, input: Input| -> Vec<Output> {
        m.take(input);
        let mut out = Vec::new();
        while let Some(o) = m.next() {
            out.push(o);
        }
        out
    };

    // Populate a shared 124,928-token prefix (1,952 full blocks x 2 contexts = 3,904 shared
    // blocks) by committing one prompt in 16,384-token chunks and learning its block identities.
    let shared_blocks = 1_952usize;
    let shared_len = shared_blocks * block_size;
    let mut prefix: Vec<Token> = (1..=(shared_len as Token)).collect();
    prefix.push(999_999);
    let seed = add(&mut m, 0, prefix.clone());
    admit_request(&mut m, seed);
    let mut next_block_id = 1usize;
    let mut first_held_block_id = None;
    let mut remaining = shared_len;
    while remaining > 0 {
        let chunk = remaining.min(16_384);
        let landed = step(&mut m, seed, chunk, Vec::new());
        remaining -= chunk;
        for (_, _, key) in landed.published {
            let id = next_block_id;
            next_block_id += 1;
            first_held_block_id.get_or_insert(id);
            let out = take_raw(
                &mut m,
                Input::Learned {
                    group: 0,
                    block: id,
                    key,
                },
            );
            assert!(matches!(out.as_slice(), [Output::Learned { .. }]));
        }
    }
    take_raw(&mut m, Input::Discard { request: seed });

    // Admit 64 running requests that each hold all 3,904 shared prefix cells (64 x 3,904 =
    // ~250k held cells).
    for r in 0..64usize {
        let mut prompt = prefix.clone();
        prompt[shared_len] = 1_000_000 + r as Token;
        let out = take_raw(
            &mut m,
            Input::AddRequest(NewRequest {
                home: 0,
                prompt,
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write: false,
                chain: None,
            }),
        );
        let slot = match out.as_slice() {
            [Output::Added { request }] => *request,
            other => panic!("expected Added, got {other:?}"),
        };
        let out = take_raw(&mut m, Input::Admit { request: slot });
        match out.as_slice() {
            [Output::Admitted { prefix, mapped, .. }] => {
                assert_eq!(*prefix, shared_len);
                assert_eq!(mapped.len(), shared_blocks * 2);
            }
            other => panic!("expected Admitted, got {other:?}"),
        }
    }

    // Add 16,918 additional named unheld blocks (total 20,822 shared blocks, matching a full
    // 128K prefix-cache footprint) and measure Learned + Reclaim latency.
    let extra_unheld = 16_918usize;
    let mut unheld_ids = Vec::with_capacity(extra_unheld);
    let t_learn = std::time::Instant::now();
    for i in 0..extra_unheld {
        let id = next_block_id;
        next_block_id += 1;
        let mut digest = [0u8; 32];
        digest[..8].copy_from_slice(&(id as u64).to_le_bytes());
        digest[8] = 0xAB;
        let key = BlockKey::stated(comp(1), i % 2, KeyForm::Prefix, Key(digest));
        let out = take_raw(
            &mut m,
            Input::Learned {
                group: 0,
                block: id,
                key,
            },
        );
        assert!(matches!(out.as_slice(), [Output::Learned { .. }]));
        unheld_ids.push(id);
    }
    let learn_elapsed = t_learn.elapsed();

    assert_eq!(m.unheld_named_count(0, 0), extra_unheld / 2);
    assert_eq!(m.unheld_named_count(0, 1), extra_unheld / 2);

    // A held block must still be refused.
    assert!(refused(&take_raw(
        &mut m,
        Input::Reclaim {
            block: first_held_block_id.unwrap(),
        },
    )));

    // Reclaim 644 unheld blocks (one shortage wave at 128K scale).
    let reclaim_count = 644usize;
    let t_reclaim = std::time::Instant::now();
    for &id in &unheld_ids[..reclaim_count] {
        let out = take_raw(&mut m, Input::Reclaim { block: id });
        assert!(matches!(out.as_slice(), [Output::Reclaimed { block, .. }] if *block == id));
    }
    let reclaim_elapsed = t_reclaim.elapsed();
    assert_eq!(
        m.unheld_named_count(0, 0) + m.unheld_named_count(0, 1),
        extra_unheld - reclaim_count
    );
    m.check().unwrap();

    // O(1) reclaims and learns stay well under the prior O(K * (P + R * C * L)) quadratic cost.
    let reclaim_limit = if cfg!(debug_assertions) { 500 } else { 50 };
    let learn_limit = if cfg!(debug_assertions) { 2_000 } else { 200 };
    assert!(
        reclaim_elapsed < std::time::Duration::from_millis(reclaim_limit),
        "reclaiming {reclaim_count} unheld blocks took {reclaim_elapsed:?}"
    );
    assert!(
        learn_elapsed < std::time::Duration::from_millis(learn_limit),
        "learning {extra_unheld} blocks took {learn_elapsed:?}"
    );
}

#[test]
fn commit_duplicate_keys_and_repeated_overwrite_snapshots_release_prior_snapshot_in_o1() {
    let decls = vec![kv(), recurrent()];
    let mut m = Contexts::new(2, 16, 6, 2, decls, 1, comp(1));
    // Request with identical 2-token blocks `[7, 7]` across boundaries and an overwritten state.
    let r = add(&mut m, 0, vec![7, 7, 7, 7, 7, 7, 7]);
    assert_eq!(admit_request(&mut m, r).0, 0);

    // First step: prefill through position 4 (within prompt len 7, so 0 new tokens) + snapshot
    // of overwritten context 1 at boundary 4 -> slot 1.
    let top1 = pick(&mut m, r, 4);
    place(&mut m, r, top1);
    forward(&mut m, r, Vec::new());
    let _ = commit(&mut m, r, vec![1]);
    let non_empty_1: Vec<usize> = m.requests()[r].tab[1]
        .iter()
        .enumerate()
        .filter_map(|(k, c)| (!matches!(c, Cell::Empty)).then_some(k))
        .collect();
    assert_eq!(non_empty_1, vec![1]);

    // Second step: finish prefill through position 7 (producing 1 token) + snapshot at boundary
    // 6 -> slot 2. O(1) `snap_slot` must release slot 1 and retain only slot 2.
    let top2 = pick(&mut m, r, 3);
    place(&mut m, r, top2);
    forward(&mut m, r, vec![7]);
    let landed2 = commit(&mut m, r, vec![1]);
    assert!(
        landed2.released.contains(&(1, 1)),
        "prior snapshot cell (1, 1) must be released: {:?}",
        landed2.released
    );
    let non_empty_2: Vec<usize> = m.requests()[r].tab[1]
        .iter()
        .enumerate()
        .filter_map(|(k, c)| (!matches!(c, Cell::Empty)).then_some(k))
        .collect();
    assert_eq!(non_empty_2, vec![2]);
}

#[test]
fn shared_blocks_and_tier_blocks_iterators_report_exact_len_and_slice() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    for id in 1..=5usize {
        let k = BlockKey::stated(comp(1), 0, KeyForm::Prefix, Key([id as u8; 32]));
        let _ = take(
            &mut m,
            Input::Learned {
                group: 0,
                block: id,
                key: k,
            },
        );
    }
    for id in 10..=13u8 {
        let k = BlockKey::stated(comp(1), 0, KeyForm::Prefix, Key([id; 32]));
        let _ = take(&mut m, Input::TierLearned { key: k });
    }

    let shared_iter = m.shared_blocks(0);
    assert_eq!(shared_iter.len(), 5);
    assert_eq!(shared_iter.skip(1).take(2).count(), 2);

    let tier_iter = m.tier_blocks();
    assert_eq!(tier_iter.len(), 4);
    assert_eq!(tier_iter.skip(1).take(2).count(), 2);
}

#[test]
fn unheld_named_count_is_computation_isolated_across_replace() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    for id in 1..=3usize {
        let k = BlockKey::stated(comp(1), 0, KeyForm::Prefix, Key([id as u8; 32]));
        let _ = take(
            &mut m,
            Input::Learned {
                group: 0,
                block: id,
                key: k,
            },
        );
    }
    assert_eq!(m.unheld_named_count(0, 0), 3);
    m.check().unwrap();

    // Switch computation via Replace: prior computation's blocks stay in the group catalogue until
    // reclaimed, and must not inflate the new computation's unheld_named_count.
    let _ = take(
        &mut m,
        Input::Replace {
            computation: comp(2),
            decls: None,
        },
    );
    assert_eq!(m.computation(), comp(2));
    assert_eq!(m.unheld_named_count(0, 0), 0);
    m.check().unwrap();

    // New-computation named blocks count cleanly and reclaiming prior-computation blocks keeps
    // accounting consistent without touching the new computation's count.
    let k_v2 = BlockKey::stated(comp(2), 0, KeyForm::Prefix, Key([42u8; 32]));
    let _ = take(
        &mut m,
        Input::Learned {
            group: 0,
            block: 100,
            key: k_v2,
        },
    );
    assert_eq!(m.unheld_named_count(0, 0), 1);
    let _ = take(&mut m, Input::Reclaim { block: 1 });
    assert_eq!(m.unheld_named_count(0, 0), 1);
    m.check().unwrap();

    // Switching back to comp(1) restores the exact remaining unheld count (2 of the 3 blocks).
    let _ = take(
        &mut m,
        Input::Replace {
            computation: comp(1),
            decls: None,
        },
    );
    assert_eq!(m.computation(), comp(1));
    assert_eq!(m.unheld_named_count(0, 0), 2);
    m.check().unwrap();
}

#[test]
fn sliding_window_commit_two_interval_walk_tracks_window_edges_across_steps() {
    // Block size 2, sliding window 6 (3 blocks): decode across n < w and n >= w boundaries.
    let decls = vec![kv(), ContextDecl::new("swa", Kind::Append, 6, false)];
    let mut m = Contexts::new(2, 24, 4, 2, decls, 1, comp(1));
    let r = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(admit_request(&mut m, r).0, 0);

    // Prefill through 4 (n: 0 -> 4 < w=6): publishes blocks 0, 1; nothing slides out.
    let t1 = pick(&mut m, r, 4);
    place(&mut m, r, t1);
    forward(&mut m, r, Vec::new());
    let l1 = commit(&mut m, r, Vec::new());
    assert!(l1.released.is_empty());
    m.check().unwrap();

    // Advance 4 -> 7 (n: 4 -> 7 >= w=6, kept - w = 1 < b=2): still no block slid out yet.
    let t2 = pick(&mut m, r, 3);
    place(&mut m, r, t2);
    forward(&mut m, r, vec![8]);
    let l2 = commit(&mut m, r, Vec::new());
    assert!(l2.released.is_empty());
    m.check().unwrap();

    // Decode 7 -> 8 (kept - w = 2 == b): block 0 of sliding context 1 slides out and is released,
    // while middle blocks 1..3 remain mapped untouched.
    let t3 = pick(&mut m, r, 1);
    place(&mut m, r, t3);
    forward(&mut m, r, vec![9]);
    let l3 = commit(&mut m, r, Vec::new());
    assert!(l3.released.contains(&(1, 0)));
    assert!(matches!(m.requests()[r].tab[1][0], Cell::Empty));
    assert!(matches!(m.requests()[r].tab[1][1], Cell::Shared(_)));
    assert!(matches!(m.requests()[r].tab[1][2], Cell::Shared(_)));
    assert!(matches!(m.requests()[r].tab[1][3], Cell::Shared(_)));
    m.check().unwrap();

    // Decode 8 -> 10 (kept - w = 4 == 2*b): block 1 slides out; blocks 2..4 remain mapped.
    let t4 = pick(&mut m, r, 2);
    place(&mut m, r, t4);
    forward(&mut m, r, vec![10, 11]);
    let l4 = commit(&mut m, r, Vec::new());
    assert!(l4.released.contains(&(1, 1)));
    assert!(matches!(m.requests()[r].tab[1][1], Cell::Empty));
    assert!(matches!(m.requests()[r].tab[1][2], Cell::Shared(_)));
    assert!(matches!(m.requests()[r].tab[1][3], Cell::Shared(_)));
    assert!(matches!(m.requests()[r].tab[1][4], Cell::Shared(_)));
    m.check().unwrap();
}

#[test]
fn tier_hits_reuses_chained_digests_truncates_miss_and_clears_digests() {
    let decls = vec![kv(), recurrent()];
    let mut m = Contexts::new(2, 16, 4, 2, decls.clone(), 1, comp(1));
    let prompt = vec![10, 11, 12, 13, 14];

    // Publish blocks 0, 1 of KV and snapshot at depth 4 of recurrent, then demote all to tier.
    let r0 = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, r0).0, 0);
    let top = pick(&mut m, r0, 4);
    place(&mut m, r0, top);
    forward(&mut m, r0, Vec::new());
    let landed = commit(&mut m, r0, vec![1]);
    let mut ids = Vec::new();
    for (i, (_, _, key)) in landed.published.into_iter().enumerate() {
        let block = 10 + i;
        let _ = take(
            &mut m,
            Input::Learned {
                group: 0,
                block,
                key,
            },
        );
        ids.push(block);
    }
    let _ = take(&mut m, Input::Discard { request: r0 });
    for block in ids {
        let _ = take(&mut m, Input::Demote { block });
    }

    // Waiting request with precomputed Chained: tier_hits borrows digests in place and returns all
    // 3 tier blocks (KV blocks 0, 1 + recurrent snapshot at index 1).
    let ch = Chained::new(
        Vec::new(),
        prompt.clone(),
        Vec::new(),
        2,
        m.computation,
        &decls,
    );
    let r1 = add_chained(&mut m, prompt.clone(), ch);
    assert!(m.requests()[r1].digests.is_some());
    let hits = m.tier_hits(r1);
    assert_eq!(hits.len(), 3);
    assert!(hits.iter().any(|(c, idx, _)| *c == 0 && *idx == 0));
    assert!(hits.iter().any(|(c, idx, _)| *c == 0 && *idx == 1));
    assert!(hits.iter().any(|(c, idx, _)| *c == 1 && *idx == 1));
    // tier_hits did not consume req.digests; admit moves them out leaving None.
    assert!(m.requests()[r1].digests.is_some());
    assert_eq!(admit_request(&mut m, r1).0, 0);
    assert!(m.requests()[r1].digests.is_none());

    // Cold-miss waiting request on unbounded KV stops immediately and returns no tier hits.
    let cold_prompt = vec![99, 98, 97, 96, 95];
    let cold_ch = Chained::new(
        Vec::new(),
        cold_prompt.clone(),
        Vec::new(),
        2,
        m.computation,
        &decls,
    );
    let r2 = add_chained(&mut m, cold_prompt, cold_ch);
    assert!(m.tier_hits(r2).is_empty());

    // Replace switches computation and clears stale waiting digests.
    let _ = take(&mut m, Input::Discard { request: r1 });
    let _ = take(
        &mut m,
        Input::Replace {
            computation: comp(2),
            decls: None,
        },
    );
    assert!(m.requests()[r2].digests.is_none());
    m.check().unwrap();
}

#[test]
fn tail_count_tracks_keep_tail_and_reclaim_and_narrow_stops_on_unbounded_miss() {
    let mut m = Contexts::new(2, 16, 8, 2, vec![kv()], 2, comp(1));

    // Group 0 starts with no tail blocks; a multi-block prompt misses block 0 and starts at 0.
    let r0 = add(&mut m, 0, vec![10, 11, 12, 13, 14]);
    assert_eq!(admit_request(&mut m, r0).0, 0);
    let landed = step(&mut m, r0, 5, vec![15]);
    assert_eq!(landed.committed_pos, 5);

    // Publish the 1-token tail at block 2 into group 0 and learn its pool identity.
    let tail_key = match take(&mut m, Input::KeepTail { request: r0 }).as_slice() {
        [Output::TailKept { published, .. }] => match published.as_slice() {
            [(0, 2, key)] => {
                assert_eq!(key.form, KeyForm::Tail);
                key.clone()
            }
            other => panic!("expected one tail key, got {other:?}"),
        },
        other => panic!("expected TailKept, got {other:?}"),
    };
    let tail_id = 77;
    let _ = take(
        &mut m,
        Input::Learned {
            group: 0,
            block: tail_id,
            key: tail_key,
        },
    );
    let _ = take(&mut m, Input::Discard { request: r0 });

    // Group 0 hits the tail (prefix 5), while group 1 has zero tails and starts at 0.
    let cont = vec![10, 11, 12, 13, 14, 15];
    let r1 = add(&mut m, 0, cont.clone());
    assert_eq!(admit_request(&mut m, r1).0, 5);
    let r2 = add(&mut m, 1, cont.clone());
    assert_eq!(admit_request(&mut m, r2).0, 0);
    let _ = take(&mut m, Input::Discard { request: r1 });
    let _ = take(&mut m, Input::Discard { request: r2 });

    // Reclaiming the tail drops group 0's tail count back to 0: the next continuation falls back
    // to the 2 whole prefix blocks (depth 4), and a cold prompt stops at block 0 (depth 0).
    let _ = take(&mut m, Input::Reclaim { block: tail_id });
    let r3 = add(&mut m, 0, cont);
    assert_eq!(admit_request(&mut m, r3).0, 4);
    let r4 = add(&mut m, 0, vec![99, 98, 97, 96, 95, 94, 93]);
    assert_eq!(admit_request(&mut m, r4).0, 0);
    m.check().unwrap();
}

#[test]
fn free_slot_hint_reuses_lowest_forgotten_slot_and_skips_done() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));

    let r0 = add(&mut m, 0, vec![1, 2]);
    let r1 = add(&mut m, 0, vec![3, 4]);
    let r2 = add(&mut m, 0, vec![5, 6]);
    assert_eq!((r0, r1, r2), (0, 1, 2));

    // Discarding r1 leaves it Done (not Free), so a new request must allocate slot 3.
    let _ = take(&mut m, Input::Discard { request: r1 });
    let r3 = add(&mut m, 0, vec![7, 8]);
    assert_eq!(r3, 3);

    // Forgetting r1 frees slot 1, so the next request reuses slot 1.
    let _ = take(&mut m, Input::Forget { request: r1 });
    let r4 = add(&mut m, 0, vec![9, 10]);
    assert_eq!(r4, 1);

    // Out-of-order forgets (slot 2, then slot 0) still allocate lowest free slot first (0, then 2).
    let _ = take(&mut m, Input::Discard { request: r2 });
    let _ = take(&mut m, Input::Forget { request: r2 });
    let _ = take(&mut m, Input::Discard { request: r0 });
    let _ = take(&mut m, Input::Forget { request: r0 });
    assert_eq!(add(&mut m, 0, vec![11, 12]), 0);
    assert_eq!(add(&mut m, 0, vec![13, 14]), 2);
    assert_eq!(add(&mut m, 0, vec![15, 16]), 4);
    m.check().unwrap();
}

#[test]
fn chained_extend_prefix_and_snapshot_digest_match_full_rehash() {
    let decls = vec![
        kv(),
        ContextDecl::new("swa", Kind::Append, 4, false),
        ContextDecl::new("content", Kind::Append, 0, true),
        mtp(),
        recurrent(),
    ];
    let block = 4usize;
    let computation = comp(7);
    let salt = vec![0xAB, 0xCD, 0xEF];
    let trunk: Vec<u32> = (1..=16).collect(); // 4 full blocks
    let mut full = trunk.clone();
    full.extend(101..=114); // 3 more full blocks + 2 tail tokens

    let trunk_chain = Chained::new(
        salt.clone(),
        trunk.clone(),
        Vec::new(),
        block,
        computation,
        &decls,
    )
    .unwrap();
    let extended = Chained::extend_prefix(&trunk_chain, full.clone(), computation, &decls).unwrap();
    let direct = Chained::new(
        salt.clone(),
        full.clone(),
        Vec::new(),
        block,
        computation,
        &decls,
    )
    .unwrap();

    assert_eq!(extended.prompt(), full.as_slice());
    assert_eq!(extended.block_digests(), direct.block_digests());
    for k in 1..=(full.len() / block) {
        assert_eq!(
            extended.snapshot_digest(computation, 4, k),
            direct.snapshot_digest(computation, 4, k),
            "snapshot mismatch at block boundary k={k}"
        );
    }

    // Verify `Contexts::snapshot_digest` on a live slotted request matches `Chained::snapshot_digest`.
    let mut m = Contexts::new(block, 64, 64, 2, decls.clone(), 1, comp(1));
    let m_comp = m.computation;
    let r = add_chained(
        &mut m,
        full.clone(),
        Chained::new(Vec::new(), full.clone(), Vec::new(), block, m_comp, &decls),
    );
    let _ = admit_request(&mut m, r);
    let _ = step(&mut m, r, full.len(), vec![999]);
    let expected = Chained::new(
        Vec::new(),
        full.clone(),
        Vec::new(),
        block,
        m.computation,
        &decls,
    )
    .unwrap();
    for k in 1..=(full.len() / block) {
        assert_eq!(
            m.snapshot_digest(r, 4, k),
            expected.snapshot_digest(m.computation, 4, k),
            "Contexts::snapshot_digest mismatch at k={k}"
        );
    }
    m.check().unwrap();
}

#[test]
fn skip_reading_prefix_cache_preserves_digests_through_admit_for_commit() {
    let decls = vec![
        kv(),
        ContextDecl::new("swa", Kind::Append, 4, false),
        ContextDecl::new("content", Kind::Append, 0, true),
        recurrent(),
    ];
    let block = 4usize;
    let prompt: Vec<u32> = (10..34).collect(); // 6 full blocks = 24 tokens

    // Reference machine without precomputed digests.
    let mut m_ref = Contexts::new(block, 64, 64, 2, decls.clone(), 1, comp(1));
    let r_ref = match take(
        &mut m_ref,
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: prompt.clone(),
            inputs: Vec::new(),
            salt: vec![1, 2, 3],
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        }),
    )
    .as_slice()
    {
        [Output::Added { request }] => *request,
        other => panic!("unexpected AddRequest output: {other:?}"),
    };
    let _ = take(&mut m_ref, Input::Admit { request: r_ref });
    let ref_landed = step(&mut m_ref, r_ref, prompt.len(), vec![77]);

    // Machine with precomputed `Chained` and `skip_reading_prefix_cache = true`:
    // digests survive `Admit` for `Commit` memo reuse and clear once `Commit` runs.
    let mut m_memo = Contexts::new(block, 64, 64, 2, decls.clone(), 1, comp(1));
    let chain = Chained::new(
        vec![1, 2, 3],
        prompt.clone(),
        Vec::new(),
        block,
        m_memo.computation,
        &decls,
    );
    let r_memo = match take(
        &mut m_memo,
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: prompt.clone(),
            inputs: Vec::new(),
            salt: vec![1, 2, 3],
            skip_reading_prefix_cache: true,
            no_write: false,
            chain,
        }),
    )
    .as_slice()
    {
        [Output::Added { request }] => *request,
        other => panic!("unexpected AddRequest output: {other:?}"),
    };
    assert!(m_memo.requests()[r_memo].digests.is_some());
    let _ = take(&mut m_memo, Input::Admit { request: r_memo });
    assert!(
        m_memo.requests()[r_memo].digests.is_some(),
        "skip_reading_prefix_cache Admit must preserve precomputed digests for Commit"
    );
    let memo_landed = step(&mut m_memo, r_memo, prompt.len(), vec![77]);
    assert!(
        m_memo.requests()[r_memo].digests.is_none(),
        "Commit must clear req.digests after consuming them"
    );
    assert_eq!(memo_landed.published, ref_landed.published);
    m_memo.check().unwrap();
}

#[test]
fn replace_non_monotonic_computation_rehits_cached_blocks_and_tier() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5];

    // Publish two KV blocks and a recurrent snapshot under computation A.
    let r_a = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, r_a), (0, Vec::new()));
    let top = pick(&mut m, r_a, 4);
    place(&mut m, r_a, top);
    forward(&mut m, r_a, Vec::new());
    let landed_a = commit(&mut m, r_a, vec![1]);
    assert_eq!(landed_a.published.len(), 3);
    for (idx, (_, _, key)) in landed_a.published.iter().enumerate() {
        assert_eq!(key.computation, comp(1));
        name_block(&mut m, 0, 10 + idx, key.clone());
    }
    let _ = take(&mut m, Input::Discard { request: r_a });

    // Switch to computation B: blocks of A do not match under B.
    let out = take(
        &mut m,
        Input::Replace {
            computation: comp(2),
            decls: None,
        },
    );
    assert_eq!(
        out,
        vec![Output::Replaced {
            computation: comp(2),
            reset: Vec::new()
        }]
    );
    assert_eq!(m.computation(), comp(2));

    let r_b = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, r_b), (0, Vec::new()));
    let top = pick(&mut m, r_b, 4);
    place(&mut m, r_b, top);
    forward(&mut m, r_b, Vec::new());
    let landed_b = commit(&mut m, r_b, vec![1]);
    assert_eq!(landed_b.published.len(), 3);
    for (idx, (_, _, key)) in landed_b.published.iter().enumerate() {
        assert_eq!(key.computation, comp(2));
        name_block(&mut m, 0, 20 + idx, key.clone());
    }
    let _ = take(&mut m, Input::Discard { request: r_b });
    // Demote one B block into the host tier while B is active.
    let _ = take(&mut m, Input::Demote { block: 20 });

    // Switch back to computation A (A -> B -> A): A's original blocks & snapshot re-hit!
    let out = take(
        &mut m,
        Input::Replace {
            computation: comp(1),
            decls: None,
        },
    );
    assert_eq!(
        out,
        vec![Output::Replaced {
            computation: comp(1),
            reset: Vec::new()
        }]
    );
    let r_a2 = add(&mut m, 0, vec![1, 2, 3, 4, 9]);
    assert!(
        m.tier_hits(r_a2).is_empty(),
        "tier block of B must not match under A"
    );
    let (prefix_a2, mapped_a2) = admit_request(&mut m, r_a2);
    assert_eq!(prefix_a2, 4);
    assert_eq!(mapped_a2.len(), 3);
    let digests_a: Vec<Key> = landed_a
        .published
        .iter()
        .map(|(_, _, k)| k.digest)
        .collect();
    for (_, _, d) in &mapped_a2 {
        assert!(digests_a.contains(d));
    }
    let _ = take(&mut m, Input::Discard { request: r_a2 });

    // Switch back to B: the tier block demoted under B is visible again in `tier_hits`.
    let _ = take(
        &mut m,
        Input::Replace {
            computation: comp(2),
            decls: None,
        },
    );
    let r_b2 = add(&mut m, 0, vec![1, 2, 3, 4, 9]);
    let hits = m.tier_hits(r_b2);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].2, landed_b.published[0].2.digest);
    m.check().unwrap();
}

#[test]
fn set_publishing_false_keeps_filled_blocks_private_and_blocks_snapshots_and_keep_tail() {
    // 1. With KV + recurrent: pausing publication leaves filled blocks `Cell::Own`, publishes
    // nothing into `shared`, and rejects non-empty snapshots.
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv(), recurrent()], 1, comp(1));
    assert!(m.publishing());

    let out = take(&mut m, Input::SetPublishing { publishing: false });
    assert!(out.is_empty());
    assert!(!m.publishing());

    let r0 = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    assert_eq!(admit_request(&mut m, r0), (0, Vec::new()));
    let top = pick(&mut m, r0, 4);
    place(&mut m, r0, top);
    forward(&mut m, r0, Vec::new());
    // Snapshot commit is refused while publication is paused.
    assert!(refused(&take(
        &mut m,
        Input::Commit {
            request: r0,
            snapshots: vec![1],
            adopted: Vec::new(),
        }
    )));
    // Empty-snapshot commit succeeds, leaves blocks 0 and 1 as `Cell::Own`, and publishes nothing.
    let landed = commit(&mut m, r0, Vec::new());
    assert_eq!(landed.committed_pos, 4);
    assert!(landed.published.is_empty());
    assert!(catalogue(&m, 0).is_empty());
    assert_eq!(cell(&m, r0, 0, 0), Cell::Own);
    assert_eq!(cell(&m, r0, 0, 1), Cell::Own);
    m.check().unwrap();

    // Another request with the same prompt maps nothing from the unpublished trial blocks.
    let r1 = add(&mut m, 0, vec![1, 2, 3, 4, 9]);
    assert_eq!(admit_request(&mut m, r1), (0, Vec::new()));

    // Resume publication: subsequent commits publish blocks and snapshots normally.
    let out = take(&mut m, Input::SetPublishing { publishing: true });
    assert!(out.is_empty());
    assert!(m.publishing());
    let top1 = pick(&mut m, r1, 4);
    place(&mut m, r1, top1);
    forward(&mut m, r1, Vec::new());
    let landed1 = commit(&mut m, r1, vec![1]);
    assert_eq!(landed1.published.len(), 3);
    assert_eq!(catalogue(&m, 0).len(), 3);
    m.check().unwrap();

    // 2. With tail-capable KV only: `KeepTail` is rejected while `!publishing` and works once
    // publication resumes.
    let mut m_tail = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let _ = take(&mut m_tail, Input::SetPublishing { publishing: false });
    let rt = add(&mut m_tail, 0, vec![1, 2, 3, 4]);
    assert_eq!(admit_request(&mut m_tail, rt), (0, Vec::new()));
    let landed_t = step(&mut m_tail, rt, 3, Vec::new());
    assert_eq!(landed_t.committed_pos, 3);
    assert!(landed_t.published.is_empty());
    assert!(refused(&take(&mut m_tail, Input::KeepTail { request: rt })));
    assert!(catalogue(&m_tail, 0).is_empty());

    let _ = take(&mut m_tail, Input::SetPublishing { publishing: true });
    let kept = take(&mut m_tail, Input::KeepTail { request: rt });
    assert!(
        matches!(kept.as_slice(), [Output::TailKept { published, .. }] if published.len() == 1)
    );
    m_tail.check().unwrap();
}

#[test]
fn a_trial_s_private_blocks_are_published_by_the_first_commit_after_publication_resumes() {
    // Two trials in a row, each followed by publication resuming (a generation's commit, or a
    // rollback whose trial computed values it trusts): whatever a request filled while
    // publication was suspended is handed the pool by its first commit after publication
    // resumes, together with what that commit itself fills, so the request keeps no trial block
    // private past the trial and a later request finds the whole prefix.
    let mut m = Contexts::new(2, 32, 4, 2, vec![kv()], 1, comp(1));
    let prompt: Vec<Token> = (1..=16).collect();
    let r = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, r), (0, Vec::new()));
    // Block 0 (positions 0..2) is published before any trial.
    assert_eq!(step(&mut m, r, 2, Vec::new()).published.len(), 1);

    let mut published_through = 1;
    for trial in 0..2 {
        let _ = take(&mut m, Input::SetPublishing { publishing: false });
        // The trial fills two blocks and keeps them private.
        let landed = step(&mut m, r, 4, Vec::new());
        assert!(
            landed.published.is_empty(),
            "trial {trial} published a block"
        );
        let filled = landed.committed_pos / 2;
        for k in published_through..filled {
            assert_eq!(cell(&m, r, 0, k), Cell::Own, "trial {trial} block {k}");
        }

        let _ = take(&mut m, Input::SetPublishing { publishing: true });
        // The first commit after publication resumes hands the pool the trial's blocks and the
        // one it fills itself, each under the key of the request's own prefix.
        let landed = step(&mut m, r, 1, Vec::new());
        let ended = landed.committed_pos / 2;
        let indices: Vec<usize> = landed.published.iter().map(|(_, k, _)| *k).collect();
        assert_eq!(
            indices,
            (published_through..ended).collect::<Vec<_>>(),
            "trial {trial}"
        );
        for k in 0..ended {
            assert!(
                matches!(cell(&m, r, 0, k), Cell::Shared(_)),
                "trial {trial} block {k}"
            );
        }
        published_through = ended;
    }

    // A later request with the same prompt maps every block the first one filled, the trials'
    // included.
    let later = add(&mut m, 0, prompt);
    let (prefix, mapped) = admit_request(&mut m, later);
    assert_eq!(prefix, 12);
    assert_eq!(mapped.len(), 6);
}

#[test]
fn a_trial_s_private_blocks_are_never_published_once_their_request_gave_them_up() {
    // A request preempted while publication is suspended (an untrusted rollback preempts every
    // running request before publication resumes) gives up the blocks the trial filled: no
    // commit hands them the pool, and the request starts over from what was published before.
    let mut m = Contexts::new(2, 32, 4, 2, vec![kv()], 1, comp(1));
    let prompt: Vec<Token> = (1..=16).collect();
    let r = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, r), (0, Vec::new()));
    assert_eq!(step(&mut m, r, 2, Vec::new()).published.len(), 1);

    let _ = take(&mut m, Input::SetPublishing { publishing: false });
    assert!(step(&mut m, r, 4, Vec::new()).published.is_empty());
    let out = take(&mut m, Input::Preempt { request: r });
    assert!(
        matches!(out.as_slice(), [Output::Preempted { .. }]),
        "{out:?}"
    );
    let _ = take(&mut m, Input::SetPublishing { publishing: true });
    assert_eq!(catalogue(&m, 0).len(), 1);

    // Readmitted, it maps the block published before the trial only, and its next commit hands
    // the pool what it computes again, never a block the trial filled.
    let (prefix, mapped) = admit_request(&mut m, r);
    assert_eq!((prefix, mapped.len()), (2, 1));
    let landed = step(&mut m, r, 4, Vec::new());
    let indices: Vec<usize> = landed.published.iter().map(|(_, k, _)| *k).collect();
    assert_eq!(indices, vec![1, 2]);
    assert_eq!(catalogue(&m, 0).len(), 3);
}

#[test]
fn prefix_hit_depth_matches_append_sliding_window_and_hybrid_overwrite() {
    // 1. Unbounded append: prompt len 9, block_size 2 -> depths = 5 (blocks 0..4, max depth 8).
    let decls_kv = vec![kv()];
    assert_eq!(
        prefix_hit_depth(&decls_kv, 2, 9, &[vec![true, true, false, true]]),
        4
    );
    assert_eq!(
        prefix_hit_depth(&decls_kv, 2, 9, &[vec![true, true, true, true]]),
        8
    );
    // Exact block-multiple prompt (len 8 -> depths = 4, leaves at least 1 token to compute -> max 6).
    assert_eq!(
        prefix_hit_depth(&decls_kv, 2, 8, &[vec![true, true, true, true]]),
        6
    );

    // 2. Sliding-window append (window = 4 tokens = 2 blocks): missing block 0 does NOT block
    //    depth 6 or 8 because `[0..2)` lies completely before `depth - window`.
    let swa = ContextDecl { window: 4, ..kv() };
    assert_eq!(
        prefix_hit_depth(
            std::slice::from_ref(&swa),
            2,
            9,
            &[vec![false, true, true, true]]
        ),
        8
    );
    assert_eq!(
        prefix_hit_depth(&[swa], 2, 9, &[vec![false, true, false, true]]),
        0
    );

    // 3. Hybrid append + overwrite: deepest depth BOTH contexts reach.
    let hybrid = vec![kv(), recurrent()];
    // KV hits blocks 0, 1, 2 (depth 6), overwrite snapshot present only at depth 4 (j=2).
    assert_eq!(
        prefix_hit_depth(
            &hybrid,
            2,
            9,
            &[
                vec![true, true, true, false],
                vec![false, false, true, false, false],
            ]
        ),
        4
    );
    // Overwrite snapshot missing everywhere -> depth 0.
    assert_eq!(
        prefix_hit_depth(
            &hybrid,
            2,
            9,
            &[vec![true, true, true, true], vec![false; 5]]
        ),
        0
    );
}

/// A duplicate filled block covered by `adopted` transitions directly to `Cell::Shared(d)` inside
/// `Contexts`, incrementing `holder_count`, decrementing `unheld_named_count`, and decrementing
/// cleanly on `Preempt` and `Forget`, while non-adopted duplicate blocks stay `Cell::Own`.
#[test]
fn adopted_duplicate_commit_counts_as_shared_holder_and_releases_on_preempt_and_forget() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];

    // Seed blocks 0, 1, 2 into the catalogue and learn their pool identities, then drop the
    // initial request so all three blocks start named and unheld (`unheld_named_count == 3`).
    let seed = add(&mut m, 0, prompt.clone());
    assert_eq!(admit_request(&mut m, seed), (0, Vec::new()));
    let top = pick(&mut m, seed, 4);
    place(&mut m, seed, top);
    forward(&mut m, seed, Vec::new());
    let first = commit(&mut m, seed, Vec::new());
    let top2 = pick(&mut m, seed, 2);
    place(&mut m, seed, top2);
    forward(&mut m, seed, Vec::new());
    let second = commit(&mut m, seed, Vec::new());
    let mut keys: Vec<BlockKey> = first.published.into_iter().map(|(_, _, k)| k).collect();
    keys.extend(second.published.into_iter().map(|(_, _, k)| k));
    assert_eq!(keys.len(), 3);
    for (id, key) in keys.iter().enumerate() {
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 100 + id,
                key: key.clone(),
            },
        );
    }
    take(&mut m, Input::Discard { request: seed });
    take(&mut m, Input::Forget { request: seed });
    assert_eq!(m.unheld_named_count(0, 0), 3);
    for key in &keys {
        assert_eq!(m.holder_count(0, &key.digest), 0);
    }

    // Continuation imports blocks 0..3 with `skip_reading_prefix_cache = true`, adopting [0, 2)
    // in place via `Take` while block 2 was copied privately (not adopted).
    let cont = match take(
        &mut m,
        Input::AddRequest(NewRequest {
            home: 0,
            prompt,
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        }),
    )
    .as_slice()
    {
        [Output::Added { request }] => *request,
        other => panic!("expected Added, got {other:?}"),
    };
    assert_eq!(admit_request(&mut m, cont), (0, Vec::new()));
    take(
        &mut m,
        Input::Import {
            request: cont,
            through: 6,
        },
    );
    place(&mut m, cont, 6);
    forward(&mut m, cont, Vec::new());
    let landed = commit_with(
        &mut m,
        cont,
        Vec::new(),
        vec![CellRange {
            context: 0,
            start: 0,
            end: 2,
        }],
    );
    assert_eq!(landed.published.len(), 3);
    // Blocks 0 and 1 (adopted in place) became `Cell::Shared` and are held by `cont`; block 2
    // (non-adopted duplicate) stayed `Cell::Own` with 0 holders.
    assert_eq!(cell(&m, cont, 0, 0), Cell::Shared(keys[0].digest));
    assert_eq!(cell(&m, cont, 0, 1), Cell::Shared(keys[1].digest));
    assert_eq!(cell(&m, cont, 0, 2), Cell::Own);
    assert_eq!(m.holder_count(0, &keys[0].digest), 1);
    assert_eq!(m.holder_count(0, &keys[1].digest), 1);
    assert_eq!(m.holder_count(0, &keys[2].digest), 0);
    assert_eq!(m.unheld_named_count(0, 0), 1);
    assert!(refused(&take(&mut m, Input::Reclaim { block: 100 })));
    assert!(refused(&take(&mut m, Input::Reclaim { block: 101 })));
    m.check().unwrap();

    // Preempting `cont` releases its adopted shared holders directly in `Contexts`.
    take(&mut m, Input::Preempt { request: cont });
    assert_eq!(m.holder_count(0, &keys[0].digest), 0);
    assert_eq!(m.holder_count(0, &keys[1].digest), 0);
    assert_eq!(m.unheld_named_count(0, 0), 3);
    m.check().unwrap();
}

/// A non-publishing continuation (`no_write = true`) suppresses prefix-cache publication
/// (`published` empty, catalogue untouched) while emitting `sealed` for every newly filled full
/// private block on continuing steps, without duplicating already-filled blocks or emitting
/// `sealed` when the request finishes (`done == true`).
#[test]
fn no_write_request_emits_sealed_for_newly_filled_blocks_without_publishing() {
    let mut m = Contexts::new(2, 16, 4, 2, vec![kv()], 1, comp(1));
    let r = match take(
        &mut m,
        Input::AddRequest(NewRequest {
            home: 0,
            prompt: vec![10, 20, 30, 40, 50],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: true,
            chain: None,
        }),
    )
    .as_slice()
    {
        [Output::Added { request }] => *request,
        other => panic!("expected Added, got {other:?}"),
    };
    assert_eq!(admit_request(&mut m, r), (0, Vec::new()));

    // Step 1 fills positions 0..4 (blocks 0 and 1): `published` is empty, `sealed` lists (0, 0)
    // and (0, 1), and the shared catalogue remains empty.
    let top = pick(&mut m, r, 4);
    place(&mut m, r, top);
    forward(&mut m, r, Vec::new());
    match take(
        &mut m,
        Input::Commit {
            request: r,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    )
    .into_iter()
    .next()
    {
        Some(Output::Committed {
            committed_pos,
            done,
            published,
            sealed,
            ..
        }) => {
            assert_eq!(committed_pos, 4);
            assert!(!done);
            assert!(published.is_empty());
            assert_eq!(sealed, vec![(0, 0), (0, 1)]);
        }
        other => panic!("expected Committed, got {other:?}"),
    }
    assert!(catalogue(&m, 0).is_empty());
    assert_eq!(cell(&m, r, 0, 0), Cell::Own);
    assert_eq!(cell(&m, r, 0, 1), Cell::Own);

    // Step 2 commits position 5 (partial block 2): no new full block crosses a boundary, so
    // `sealed` is empty and blocks 0..2 are not emitted again.
    let top = pick(&mut m, r, 1);
    place(&mut m, r, top);
    forward(&mut m, r, vec![60]);
    match take(
        &mut m,
        Input::Commit {
            request: r,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    )
    .into_iter()
    .next()
    {
        Some(Output::Committed {
            committed_pos,
            done,
            published,
            sealed,
            ..
        }) => {
            assert_eq!(committed_pos, 5);
            assert!(!done);
            assert!(published.is_empty());
            assert!(sealed.is_empty());
        }
        other => panic!("expected Committed, got {other:?}"),
    }

    // Step 3 fills block 2 (position 6) and continues: `sealed` lists only `(0, 2)`.
    let top = pick(&mut m, r, 1);
    place(&mut m, r, top);
    forward(&mut m, r, vec![70]);
    match take(
        &mut m,
        Input::Commit {
            request: r,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    )
    .into_iter()
    .next()
    {
        Some(Output::Committed {
            committed_pos,
            done,
            published,
            sealed,
            ..
        }) => {
            assert_eq!(committed_pos, 6);
            assert!(!done);
            assert!(published.is_empty());
            assert_eq!(sealed, vec![(0, 2)]);
        }
        other => panic!("expected Committed, got {other:?}"),
    }
    assert!(catalogue(&m, 0).is_empty());
    m.check().unwrap();
}

#[test]
fn set_fenced_blocks_only_fenced_keys_and_preserves_below_fence_prefix_hits() {
    // Three blocks of 2 tokens each: [1,2], [3,4], [5,6], plus last token 7.
    let mut m = Contexts::new(2, 16, 8, 2, vec![kv()], 1, comp(1));
    let r0 = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(admit_request(&mut m, r0), (0, Vec::new()));
    let top = pick(&mut m, r0, 6);
    place(&mut m, r0, top);
    forward(&mut m, r0, Vec::new());
    let mut pub_keys = Vec::new();
    for out in take(
        &mut m,
        Input::Commit {
            request: r0,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    ) {
        if let Output::Committed { published, .. } = out {
            for (_, _, bk) in published {
                pub_keys.push(bk.digest);
            }
        }
    }
    assert_eq!(pub_keys.len(), 3);
    // Fence ONLY the third block (simulating a tail segment fence): blocks 0 and 1 stay readable!
    assert!(
        take(
            &mut m,
            Input::SetFenced {
                group: 0,
                key: pub_keys[2],
                fenced: true,
            },
        )
        .is_empty()
    );
    m.check().unwrap();

    // New arrival hits blocks 0 and 1 (depth 4) and never maps fenced block 2!
    let r1 = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    let (prefix, mapped) = admit_request(&mut m, r1);
    assert_eq!(prefix, 4, "blocks below fenced block must stay readable");
    assert_eq!(mapped.len(), 2);
    assert!(!mapped.iter().any(|(_, _, d)| *d == pub_keys[2]));
    m.check().unwrap();

    // Unfencing block 2 restores full 6-token prefix hit for subsequent arrivals.
    assert!(
        take(
            &mut m,
            Input::SetFenced {
                group: 0,
                key: pub_keys[2],
                fenced: false,
            },
        )
        .is_empty()
    );
    let r2 = add(&mut m, 0, vec![1, 2, 3, 4, 5, 6, 7]);
    let (prefix2, mapped2) = admit_request(&mut m, r2);
    assert_eq!(prefix2, 6, "unfencing must restore full prefix cache hit");
    assert_eq!(mapped2.len(), 3);
    m.check().unwrap();
}

#[test]
fn learned_fast_path_reemits_for_known_identity_and_still_rejects_conflicts() {
    let mut m = Contexts::new(2, 16, 8, 2, vec![kv(), kv()], 1, comp(1));
    let r0 = add(&mut m, 0, vec![1, 2, 3, 4, 5]);
    assert_eq!(admit_request(&mut m, r0), (0, Vec::new()));
    let top = pick(&mut m, r0, 4);
    place(&mut m, r0, top);
    forward(&mut m, r0, Vec::new());

    let mut published = Vec::new();
    for out in take(
        &mut m,
        Input::Commit {
            request: r0,
            snapshots: Vec::new(),
            adopted: Vec::new(),
        },
    ) {
        if let Output::Committed {
            published: blocks, ..
        } = out
        {
            published.extend(blocks);
        }
    }
    let (_, _, key0) = published[0].clone();
    let digest0 = key0.digest;

    // Initial learn binds block id 42.
    assert_eq!(
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 42,
                key: key0.clone(),
            },
        ),
        vec![Output::Learned {
            group: 0,
            block: 42,
            digest: digest0,
        }]
    );
    // Re-learning the exact same `(group, block, key)` hits the O(1) fast path and still emits
    // `Output::Learned` with unchanged catalogue state.
    assert_eq!(
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 42,
                key: key0.clone(),
            },
        ),
        vec![Output::Learned {
            group: 0,
            block: 42,
            digest: digest0,
        }]
    );

    // Mismatched metadata (different `ctx` or `computation`) under the same digest and block id
    // must still be rejected.
    let mut wrong_ctx = key0.clone();
    wrong_ctx.ctx = 1;
    assert!(matches!(
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 42,
                key: wrong_ctx,
            },
        )
        .as_slice(),
        [Output::Rejected { .. }]
    ));

    let mut wrong_comp = key0.clone();
    wrong_comp.computation = comp(99);
    assert!(matches!(
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 42,
                key: wrong_comp,
            },
        )
        .as_slice(),
        [Output::Rejected { .. }]
    ));

    // Reusing block id 42 under a different digest must still be rejected.
    let (_, _, key1) = published[1].clone();
    assert!(matches!(
        take(
            &mut m,
            Input::Learned {
                group: 0,
                block: 42,
                key: key1,
            },
        )
        .as_slice(),
        [Output::Rejected { .. }]
    ));
    m.check().unwrap();
}
