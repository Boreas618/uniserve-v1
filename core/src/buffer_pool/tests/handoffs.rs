use super::*;
use crate::buffer_pool::{Input as PoolInput, Output as PoolOutput, REVOKING};

#[test]
fn a_lend_takes_effect_at_its_stamps_and_its_return_releases_the_owner() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);

    // R3: the lend waits for the batches that may still write the owner's blocks.
    let lend = fixture.submit(
        QUEUE,
        Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: vec![(PREFILL, 2)],
        },
    );
    assert_eq!(fixture.response(lend), None);
    // A lent owner takes no other request.
    assert_eq!(
        fixture.release(1, 0, 1, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );
    fixture.advance(PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(lend), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before - 2, "the lent blocks stay");

    // The importer's return releases the owner as a detach does, and the queue pair that lent
    // it is told, under request number 0.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert_eq!(fixture.drain_completions(), [returned(1)]);
    assert!(
        !fixture.pool.give_back(SERVING, OwnerId(1)),
        "a lend ends once"
    );
}

/// The lender ends its own lend by detaching the lent owner: the owner's blocks and its slot
/// row are released, no lend of it stands (its lease never ends it a second time), and the
/// lender is told nothing but the answer to its `Detach`.
#[test]
fn a_lender_s_detach_of_a_lent_owner_ends_the_lend() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: u64::MAX,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before - 2, "the lent blocks stay");

    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert!(fixture.drain_completions().is_empty());
    assert!(
        !fixture.pool.give_back(SERVING, OwnerId(1)),
        "the lend ended with its owner"
    );
    assert_eq!(fixture.pool.next_deadline(), None);
}

#[test]
fn a_lend_whose_lease_passes_releases_its_owner() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    fixture.pool.tick(100);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 50,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.pool.next_deadline(), Some(150));

    fixture.pool.tick(149);
    assert_eq!(fixture.free(UNITS), before - 1);
    fixture.pool.tick(150);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert_eq!(fixture.pool.next_deadline(), None);
    assert_eq!(fixture.drain_completions(), [returned(1)]);
}

/// The completion that tells the lending queue pair the lend of its owner `owner` ended.
fn returned(owner: u64) -> (QueueId, RequestId, Completion) {
    (
        QUEUE,
        RequestId(0),
        Completion::Returned {
            owner: OwnerId(owner),
        },
    )
}

#[test]
fn an_import_fills_blocks_of_its_own_from_the_lent_ones_which_it_holds_until_its_task_ends() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);

    // The import takes two blocks and a task fills them from the lent ones.
    let id = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(fixture.free(UNITS), before - 4);
    let work = fixture.pool.import_work((QUEUE, id)).unwrap();
    let region = fixture.pool.region_name(UNITS).to_owned();
    let name = |unit: u32| vec![(region.clone(), u64::from(unit) * PAGE, PAGE)];
    let written: Vec<u32> = work
        .pages
        .iter()
        .map(|(.., to, _)| u32::try_from(to[0].1 / PAGE).unwrap())
        .collect();
    assert_eq!(
        work.pages,
        [
            (KV, 0, name(written[0]), vec![(0, name(lent[0]))]),
            (KV, 1, name(written[1]), vec![(1, name(lent[1]))]),
        ]
    );
    assert_eq!(work.lender_memory.as_deref(), Some("prefill"));
    assert_eq!(work.memory, "decode");
    // The importing owner takes no other request meanwhile.
    assert_eq!(
        fixture.release(2, 0, 1, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );

    // R9: the lend ends with the task, and the lent blocks outlive it until the task ends.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 4);
    fixture.pool.ended((QUEUE, id), true);
    fixture.checked();
    let pages = written.iter().map(|unit| page(*unit)).collect();
    assert_eq!(fixture.response(id), Some(Completion::Imported { pages }));
    assert_eq!(fixture.free(UNITS), before - 2);
    assert_eq!(fixture.release(2, 0, 2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before);
}

/// An import whose executor is lost (its connection to the host that writes the blocks failed)
/// is answered `Failed` at once and told to stop, but every block it reads and writes stays held
/// until its end is reported: the other host may still write them, so no request is given them
/// meanwhile (R9).
#[test]
fn an_import_whose_executor_is_lost_fails_and_holds_its_blocks_until_its_end() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);
    let id = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    assert_eq!(fixture.free(UNITS), before - 4);
    assert_eq!(fixture.drain_completions(), [returned(1)]);

    fixture.pool.lost((QUEUE, id));
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Failed));
    assert_eq!(drain_stopped(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(fixture.pool.next_deadline(), None);
    assert!(
        !fixture.pool.tasks(&[(QUEUE, id)]),
        "only the lost task is outstanding"
    );
    assert!(fixture.pool.tasks(&[]));
    // The importing owner takes requests again; the blocks the import wrote are not its own.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    // Neither the lent blocks it reads nor the blocks it writes are given to anyone else.
    assert_eq!(fixture.free(UNITS), before - 4);
    fixture.attach(3, DECODE);
    assert_eq!(
        fixture.grow(3, 1),
        Some(Completion::Shortage {
            owner: Some(OwnerId(3)),
            rollback_pages: Vec::new(),
        }),
        "a lost task's blocks were given to another owner"
    );
    // A second loss changes nothing more.
    fixture.pool.lost((QUEUE, id));
    fixture.checked();
    assert!(fixture.drain_completions().is_empty());

    // Its end, once reported, releases them, and answers nothing more.
    fixture.pool.ended((QUEUE, id), false);
    fixture.checked();
    assert_eq!(fixture.response(id), None);
    assert_eq!(fixture.free(UNITS), before);
    assert!(!fixture.pool.tasks(&[]));
}

/// A handoff's span is its import's task's: it begins as the task starts and ends as it ends,
/// naming the request's trace id and the bytes the task writes into the importer's memory.
#[test]
fn an_import_spans_its_handoff_with_the_bytes_it_writes() {
    // A trace id no other test of the process names: the rings are the process's.
    const TRACE: u64 = 0x5eed_1e9d;
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);

    let traced = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, 2)],
        lender: lender(SERVING, 1),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: TRACE,
    };
    let id = fixture.submit(QUEUE, traced);
    fixture.pool.ended((QUEUE, id), true);

    assert_eq!(
        fixture.pool.next_span(),
        Some(super::super::SpanEvent::Begin {
            trace: TRACE,
            bytes: 128,
        })
    );
    assert_eq!(
        fixture.pool.next_span(),
        Some(super::super::SpanEvent::End { trace: TRACE })
    );
    assert_eq!(fixture.pool.next_span(), None);
}

#[test]
fn an_import_without_a_standing_lend_or_of_taken_positions_changes_nothing() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    fixture.attach(2, DECODE);
    fixture.allocate(2, 0, 1);

    // No lend stands: the import fails at once, taking nothing.
    assert_eq!(fixture.ask(import(2, 1, 1, 1)), Some(Completion::Failed));
    assert_eq!(drain_started(&mut fixture.pool), Vec::new());
    // R1: a position the owner holds already.
    assert_eq!(
        fixture.ask(import(2, 0, 1, 1)),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );

    // A lend that holds no page at a position is no source for it.
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.ask(import(2, 1, 1, 1)), Some(Completion::Failed));

    // A failed task of a lend of another host releases the blocks it took.
    let id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 1, 1)],
            lender: Lender {
                endpoint: Some("lender:1".into()),
                session: SERVING,
                owner: OwnerId(1),
            },
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(fixture.free(UNITS), before - 3);
    fixture.pool.ended((QUEUE, id), false);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), before - 2);
}

/// An update's target copies a running request's committed blocks while the predecessor still
/// computes it: `Owners` lists, for the target's session, the predecessor's owners that address
/// its memory and the runs of positions they hold shared blocks at, and an `Import` naming such
/// an owner reads those blocks with no lend standing. The predecessor runs on meanwhile: it takes
/// requests, evicts its other cached blocks to make room for its own steps, and detaches when its
/// request ends; the block the import reads stays held until the import's task ends, and is an
/// ordinary cached block after it.
#[test]
fn an_import_reads_a_running_owner_s_shared_blocks_while_it_runs_on() {
    fn asked(fixture: &mut Fixture, queue: (u32, u16), request: Request) -> Option<Completion> {
        let id = fixture.submit(queue, request);
        fixture.response(id)
    }

    let mut fixture = Fixture::new();
    fixture.cached(1, 8);
    fixture.attach(2, PREFILL);
    let held = fixture.allocate(2, 0, 2);
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );

    // The target: a session over the same memories whose classes have another encoding (another
    // layout of the same computation), which reads none of the serving session's blocks in place.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![
            (GroupId(0), group(0, 1, regions.clone(), PART)),
            (GroupId(1), group(1, 2, regions, PART)),
        ],
    );
    let target = (2, 0);

    // The running owner's one committed position is listed; the detached owner's cached block and
    // the position its steps still write are not, nor are a session's own owners.
    let listed = Some(Completion::Owners {
        runs: vec![(SERVING, OwnerId(2), KV, 0, 1)],
    });
    assert_eq!(asked(&mut fixture, target, Request::Owners), listed);
    assert_eq!(
        fixture.ask(Request::Owners),
        Some(Completion::Owners { runs: Vec::new() })
    );

    let attach = Request::Attach {
        owner: OwnerId(5),
        group: GroupId(0),
    };
    assert!(matches!(
        asked(&mut fixture, target, attach),
        Some(Completion::Attached { .. })
    ));
    // A position whose block is private is no source.
    let private = Request::Import {
        owner: OwnerId(5),
        tables: vec![(KV, 1, 1)],
        lender: lender(SERVING, 2),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    };
    assert_eq!(
        asked(&mut fixture, target, private),
        Some(Completion::Failed)
    );

    let import = Request::Import {
        owner: OwnerId(5),
        tables: vec![(KV, 0, 1)],
        lender: lender(SERVING, 2),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    };
    let id = fixture.submit(target, import);
    fixture.checked();
    assert_eq!(drain_started(&mut fixture.pool), [(target, id)]);
    let work = fixture.pool.import_work((target, id)).unwrap();
    assert!(!work.lent, "an import of a running owner reads no lend");
    let region = fixture.pool.region_name(UNITS).to_owned();
    let written = u32::try_from(work.pages[0].2[0].1 / PAGE).unwrap();
    assert_eq!(
        work.pages,
        [(
            KV,
            0,
            vec![(region.clone(), u64::from(written) * PAGE, PAGE)],
            vec![(0, vec![(region, u64::from(held[0]) * PAGE, PAGE)])]
        )]
    );
    assert_eq!(fixture.free(UNITS), 0);
    // An importing owner is listed by nobody.
    assert_eq!(
        fixture.ask(Request::Owners),
        Some(Completion::Owners { runs: Vec::new() })
    );

    // The predecessor runs on: short of a page for its next step, it evicts its other cached block
    // and is placed; the block the import reads is held.
    assert_eq!(
        fixture.grow(2, 3),
        Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            rollback_pages: Vec::new(),
        })
    );
    assert_eq!(
        fixture.ask(Request::Evict {
            keys: vec![key(7), key(8)]
        }),
        Some(Completion::Evicted { keys: vec![key(8)] })
    );
    assert_eq!(fixture.allocate(2, 2, 1).len(), 1);

    // Its request ends: what its steps wrote returns at once, the block the import reads does not.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 2);
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );

    // The task's end answers the import and ends no lend; the read block is evictable again.
    fixture.pool.ended((target, id), true);
    fixture.checked();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Imported {
            pages: vec![page(written)]
        })
    );
    assert!(!fixture.pool.give_back(SERVING, OwnerId(2)));
    assert!(fixture.drain_completions().is_empty());
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );
    assert_eq!(fixture.free(UNITS), 3);
}

/// A commit whose key the pool already caches leaves its block private with its owner (R4), yet
/// that block is full and keeps its bytes as a shared one does: `Owners` lists its position, and an
/// `Import` naming the running owner reads it, so an update's target copies it ahead of the switch
/// as it copies the owner's shared blocks, also after the Storage Server passed itself on.
#[test]
fn an_import_reads_a_running_owner_s_duplicate_committed_block() {
    let mut fixture = Fixture::new();

    // Owner 1 commits key 7 first and leaves its block cached; owner 2's commit of the same key
    // answers `Duplicate` and its block stays its own.
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let held = fixture.allocate(2, 0, 1);
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Duplicate)
    );

    // The Storage Server passes itself on in place: the image states the block committed.
    let image = fixture.pool.snapshot().unwrap();
    let (pool, outstanding) = BufferPool::resume(image).unwrap();
    assert!(outstanding.is_empty());
    fixture.pool = pool;

    // The target: a session over the same memories whose classes have another encoding, which
    // reads none of the serving session's blocks in place.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![
            (GroupId(0), group(0, 1, regions.clone(), PART)),
            (GroupId(1), group(1, 2, regions, PART)),
        ],
    );
    let target = (2, 0);

    // The running owner's duplicate position is listed.
    let id = fixture.submit(target, Request::Owners);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Owners {
            runs: vec![(SERVING, OwnerId(2), KV, 0, 1)],
        })
    );

    let id = fixture.submit(
        target,
        Request::Attach {
            owner: OwnerId(5),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Attached { .. })
    ));

    // The import of owner 2's position reads owner 2's own block, not the cached one of key 7.
    let import = Request::Import {
        owner: OwnerId(5),
        tables: vec![(KV, 0, 1)],
        lender: lender(SERVING, 2),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    };
    let id = fixture.submit(target, import);
    fixture.checked();
    assert_eq!(drain_started(&mut fixture.pool), [(target, id)]);
    let work = fixture.pool.import_work((target, id)).unwrap();
    assert!(!work.lent, "an import of a running owner reads no lend");
    let region = fixture.pool.region_name(UNITS).to_owned();
    let written = u32::try_from(work.pages[0].2[0].1 / PAGE).unwrap();
    assert_eq!(
        work.pages,
        [(
            KV,
            0,
            vec![(region.clone(), u64::from(written) * PAGE, PAGE)],
            vec![(0, vec![(region, u64::from(held[0]) * PAGE, PAGE)])]
        )]
    );

    // The read block stays held while the task runs, even after its owner's request ends, and
    // returns to the free blocks with the task's end: it was never cached.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.checked();
    let free = fixture.free(UNITS);
    fixture.pool.ended((target, id), true);
    fixture.checked();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Imported {
            pages: vec![page(written)]
        })
    );
    assert_eq!(fixture.free(UNITS), free + 1);
}

/// A session that reads another session's blocks in place (the same memories, every class in the
/// same region and of the same representation: an update that keeps the layout) is listed none
/// of that session's running owners' blocks that are readable in place (both shared cached blocks
/// and single-arena committed private duplicates), while still listing committed blocks that
/// cannot be adopted in place (such as a block with a deferred commit or a foreign session-scoped
/// block).
#[test]
fn owners_whose_blocks_a_session_reads_in_place_are_not_listed() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    // Owner 3 also holds a committed private duplicate of key 7 in the same shared single-arena
    // region: `Request::Take` can adopt it in place, so `Request::Owners` skips it too.
    fixture.attach(3, PREFILL);
    fixture.allocate(3, 0, 1);
    assert_eq!(
        fixture.commit(3, 0, 7, Vec::new()),
        Some(Completion::Duplicate)
    );
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![
            (GroupId(0), group(0, 1, regions.clone(), PART)),
            (GroupId(1), group(1, 2, regions, PART)),
        ],
    );
    let id = fixture.submit((2, 0), Request::Owners);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Owners { runs: Vec::new() })
    );
}

/// A target of another parallel configuration on the same GPUs (a TP2 group on two of a TP4
/// group's GPUs, or one group over the GPUs of two) names its device memory by another list of
/// the same devices: `Owners` lists it the running owners of every group whose devices its own
/// group shares, and none of a group on other devices.
#[test]
fn a_target_of_another_parallel_configuration_is_listed_the_owners_on_its_devices() {
    let mut fixture = Fixture::new();
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 2);
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );

    // The serving session's groups address the memories named `prefill` and `decode`; the
    // target's one group addresses both devices, under a name of its own. The fixture's four
    // memories keep their numbers.
    let mut reserved = Memories::one(0) | Memories::one(1) | PART | OTHER_PART;
    let across = fixture
        .pool
        .number_memory(("prefill,decode".to_owned(), None), &mut reserved);
    let elsewhere = fixture
        .pool
        .number_memory(("other,devices".to_owned(), None), &mut reserved);
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![(GroupId(0), group(across, 1, regions.clone(), PART))],
    );
    let id = fixture.submit((2, 0), Request::Owners);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Owners {
            runs: vec![(SERVING, OwnerId(2), KV, 0, 1)]
        })
    );

    fixture.pool.open(
        3,
        3,
        false,
        laid_out([9; 32]),
        vec![(GroupId(0), group(elsewhere, 1, regions, PART))],
    );
    let id = fixture.submit((3, 0), Request::Owners);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Owners { runs: Vec::new() })
    );
}

#[test]
fn a_borrow_holds_the_lent_blocks_until_its_peer_releases_them() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));

    let (memory, blocks) = fixture.pool.borrow(7, SERVING, OwnerId(1)).unwrap();
    assert_eq!(memory, "prefill");
    let region = fixture.pool.region_name(UNITS).to_owned();
    assert_eq!(
        blocks,
        [
            (
                KV,
                0,
                vec![(region.clone(), u64::from(lent[0]) * PAGE, PAGE)]
            ),
            (KV, 1, vec![(region, u64::from(lent[1]) * PAGE, PAGE)])
        ]
    );
    assert_eq!(fixture.pool.borrow(7, SERVING, OwnerId(9)), None);

    // The lend's end leaves the borrowed blocks held, until the peer lets them go.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 2);
    assert!(!fixture.pool.release_borrows(8, (SERVING, OwnerId(1))));
    assert!(fixture.pool.release_borrows(7, (SERVING, OwnerId(1))));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
}

/// A borrow whose connection closes while its host may still read the lent blocks (that host's
/// Transfer Server reads them over a path of its own) keeps them: the pool asks for the
/// revocation of what may read them, gives them to no other request meanwhile, and releases them
/// only once the revocation is answered, the lend having ended or not (R9).
#[test]
fn a_borrow_whose_connection_closes_keeps_its_blocks_until_its_revocation_is_answered() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert!(fixture.pool.borrow(7, SERVING, OwnerId(1)).is_some());
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));

    let mut asked = fixture.pool.borrower_gone(7);
    fixture.checked();
    assert_eq!(asked.len(), 1);
    let revoke = asked.remove(0);
    let region = fixture.pool.region_name(UNITS).to_owned();
    assert_eq!(revoke.peer(), 7);
    assert_eq!(revoke.lend(), (SERVING, OwnerId(1)));
    assert_eq!(revoke.memories(), ["prefill".to_owned()]);
    assert_eq!(
        revoke.pages(),
        [
            (region.clone(), u64::from(lent[0]) * PAGE, PAGE),
            (region, u64::from(lent[1]) * PAGE, PAGE)
        ]
    );

    // Nothing else is given the lent blocks while the revocation is not answered.
    assert_eq!(fixture.free(UNITS), before - 2);
    fixture.attach(2, DECODE);
    assert_eq!(
        fixture.grow(2, before - 1),
        Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            rollback_pages: Vec::new(),
        }),
        "a borrowed block was given while what reads it may still run"
    );
    // A closed connection returns nothing, and closes once.
    assert!(!fixture.pool.release_borrows(7, (SERVING, OwnerId(1))));
    assert!(fixture.pool.borrower_gone(7).is_empty());
    assert_eq!(fixture.free(UNITS), before - 2);

    assert!(fixture.pool.revoked(revoke.revoked()));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
}

/// A peer number at or above `REVOKING` names no connection: it borrows, returns and closes
/// nothing, so no borrow held by its revocation is reached through one.
#[test]
fn a_peer_numbered_as_a_revocation_holds_no_borrow() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.pool.borrow(REVOKING + 7, SERVING, OwnerId(1)), None);
    assert!(fixture.pool.borrow(7, SERVING, OwnerId(1)).is_some());
    let asked = fixture.pool.borrower_gone(7);
    assert_eq!(asked.len(), 1);
    assert!(
        !fixture
            .pool
            .release_borrows(REVOKING + 7, (SERVING, OwnerId(1)))
    );
    assert!(fixture.pool.borrower_gone(REVOKING + 7).is_empty());
    fixture.checked();
}

/// Through the machine's interface, a closed connection's borrow is answered by consuming the
/// revocation the pool gave: the answer releases it once, and the pool says so.
#[test]
fn the_machine_asks_a_revocation_and_takes_its_answer() {
    use crate::machine::{Machine, drain};

    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    Machine::take(
        &mut fixture.pool,
        PoolInput::Borrow {
            peer: 3,
            client: SERVING,
            owner: OwnerId(1),
        },
    );
    drain(&mut fixture.pool);
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    assert_eq!(fixture.drain_completions(), [returned(1)]);
    Machine::take(&mut fixture.pool, PoolInput::BorrowerGone { peer: 3 });
    let mut outputs = drain(&mut fixture.pool);
    let Some(PoolOutput::Revoke(revoke)) = outputs.pop() else {
        panic!("the pool asked no revocation: {outputs:?}");
    };
    assert!(outputs.is_empty());
    assert_eq!(fixture.free(UNITS), before - 1);
    Machine::take(&mut fixture.pool, PoolInput::Revoked(revoke.revoked()));
    // The released block's page returns to the allocator with the answer, as nothing reads it.
    let mut outputs = drain(&mut fixture.pool);
    assert_eq!(outputs.pop(), Some(PoolOutput::Changed(true)));
    let [
        PoolOutput::Fixed {
            queue: fixed_queue,
            pages: fixed_pages,
            fixed: true,
        },
        PoolOutput::Freed { queue, pages },
    ] = outputs.as_slice()
    else {
        panic!("the answer freed no page: {outputs:?}");
    };
    assert_eq!(*fixed_queue, QUEUE);
    assert_eq!(fixed_pages, pages);
    assert_eq!(*queue, QUEUE);
    let free = fixture.free_pages.get_mut(&u32::from(UNITS)).unwrap();
    free.extend(pages.iter().map(|page| page.offset));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
}

/// Two replicas that each take prefills and decodes, one KV unit each, and two requests passed
/// off across them: each prefill's lend holds its replica's
/// only unit, so each continuation's import, which reserves the decode's blocks only once the
/// lend it reads stands, finds no room on its replica, and asked again it still finds none: a
/// wait across the two replicas that neither replica's admission sees. The lends' leases end
/// it: once they pass, both units are free, each import fails for want of a standing lend, and
/// each continuation's own admission takes its replica's unit to compute its prompt.
#[test]
fn imports_across_two_replicas_that_wait_on_each_other_s_lends_end_with_the_leases() {
    /// Submits `request` on `queue` and returns its completion.
    fn asked(fixture: &mut Fixture, queue: (u32, u16), request: Request) -> Option<Completion> {
        let id = fixture.submit(queue, request);
        fixture.response(id)
    }

    /// The import, by the continuation of a request whose prefill ran on the replica of session
    /// `from`, of the one page that replica's prefill lent, pushed into a block of its own.
    fn crossing(from: u32) -> Request {
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 1)],
            lender: lender(from, 1),
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        }
    }

    // Each replica is a session of its own: one group over a memory of its own, whose KV blocks
    // are pages of an arena of one page.
    let mut fixture = Fixture::new();
    let mut replicas = Vec::new();
    for (session, space, memory, slots) in [(2, 8, 0, 1), (3, 9, 1, 2)] {
        fixture.pool.grant(space, 0, 1 << 20);
        let name = format!("units of replica {session}");
        let units = fixture
            .pool
            .open_region(&name, Medium::Device, space, (PAGE, PAGE), (0, 2, 2));
        let regions = vec![vec![units], Vec::new(), vec![5, 6], vec![5]];
        fixture.pool.open(
            session,
            u64::from(session),
            false,
            classes(),
            vec![(GroupId(0), group(memory, slots, regions, PART))],
        );
        fixture.arena((session, 0), units, 1);
        replicas.push(((session, 0), units));
    }
    fixture.checked();
    let [(one, units_one), (two, units_two)] = replicas[..] else {
        unreachable!("two replicas")
    };

    // Each replica's prefill (owner 1) computes its request's prompt into the replica's only
    // unit and lends it for 50; owner 2 is the continuation of the other replica's request.
    fixture.pool.tick(100);
    for queue in [one, two] {
        let attach = |owner| Request::Attach {
            owner: OwnerId(owner),
            group: GroupId(0),
        };
        assert!(matches!(
            asked(&mut fixture, queue, attach(1)),
            Some(Completion::Attached { .. })
        ));
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        };
        assert!(matches!(
            asked(&mut fixture, queue, grow),
            Some(Completion::Place { .. })
        ));
        let lend = Request::Lend {
            owner: OwnerId(1),
            lease: 50,
            after: Vec::new(),
        };
        assert_eq!(asked(&mut fixture, queue, lend), Some(Completion::Done));
        assert!(matches!(
            asked(&mut fixture, queue, attach(2)),
            Some(Completion::Attached { .. })
        ));
    }

    // Each continuation's import finds its replica's only page lent to the other's: it takes
    // nothing and starts no task, and its admission returns it to the queue. Asked again before
    // the leases pass, it finds no room still.
    for now in [100, 149] {
        fixture.pool.tick(now);
        fixture.checked();
        let short = Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            rollback_pages: Vec::new(),
        });
        assert_eq!(asked(&mut fixture, one, crossing(3)), short);
        assert_eq!(asked(&mut fixture, two, crossing(2)), short);
        assert_eq!(drain_started(&mut fixture.pool), Vec::new());
        assert_eq!((fixture.free(units_one), fixture.free(units_two)), (0, 0));
    }

    // The leases pass: each lend releases its owner, as a `Detach` would, and frees its unit.
    fixture.pool.tick(150);
    fixture.checked();
    assert_eq!((fixture.free(units_one), fixture.free(units_two)), (1, 1));

    // No lend stands: each import fails at once, taking nothing, and the continuation's own
    // admission takes its replica's unit, into which it computes its prompt.
    for (queue, from, units) in [(one, 3, units_one), (two, 2, units_two)] {
        assert_eq!(
            asked(&mut fixture, queue, crossing(from)),
            Some(Completion::Failed)
        );
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(KV, 1)])],
        };
        assert!(matches!(
            asked(&mut fixture, queue, grow),
            Some(Completion::Place { .. })
        ));
        assert_eq!(fixture.free(units), 0);
    }
}

#[test]
fn a_prefetch_brings_the_leading_keys_into_the_host_tier_by_its_deadline() {
    let mut fixture = Fixture::new();
    let keys = vec![key(1), key(2), key(3)];
    let request = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys,
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, request);

    // The host pool has two units: the task is for the first two keys.
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 2);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!(fixture.listing(), [(key(1), KV, 64, 0b010, 0, 0b11)]);

    // At the deadline the request is responded to with what was found; R9: the
    // block of the second key stays held until the task has ended.
    fixture.pool.tick(50);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched { found: 1 })
    );
    assert_eq!(drain_stopped(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(fixture.free(HOST), 0);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!((fixture.free(HOST), fixture.listing().len()), (1, 1));

    // A key that is on the host counts as found without a task.
    let again = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(1)],
        deadline: 90,
    };
    assert_eq!(
        fixture.ask(again),
        Some(Completion::Prefetched { found: 1 })
    );
}

/// M1 of the data plane's model (`tools/verification/data-plane`): a get by key from the remote
/// store returns the object's content or fails, and a key whose get failed (its object evicted by
/// the master, or the connector lost) is not cached: the prefetch is responded to without it and its
/// host unit is free again, so the decode computes the page.
#[test]
fn a_prefetch_whose_remote_get_failed_caches_nothing_and_frees_its_unit() {
    let mut fixture = Fixture::new();
    let request = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(1), key(2)],
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, request);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 2);

    // The first key's get succeeds; the task then ends failed before the second's.
    fixture.pool.done((QUEUE, id), 64);
    fixture.pool.ended((QUEUE, id), false);
    fixture.checked();

    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched { found: 1 })
    );
    assert_eq!(fixture.listing(), [(key(1), KV, 64, 0b010, 0, 0b11)]);
    assert_eq!(fixture.free(HOST), 1);
}

#[test]
fn tasks_past_their_deadlines_at_one_tick_are_responded_to_in_the_order_of_their_deadlines() {
    // Eight prefetches of one key each, the later submitted with the earlier
    // deadline, all past their deadlines at one tick: the pool responds and
    // stops them in the order of their deadlines, whatever order its tables
    // keep them in, so a replay of its inputs produces the same completions.
    let mut fixture = Fixture::with_host_units(8);
    let ids: Vec<RequestId> = (0..8u64)
        .map(|index| {
            fixture.submit(
                QUEUE,
                Request::Prefetch {
                    group: PREFILL,
                    class: KV,
                    units: 0,
                    keys: vec![key(10 + index as u8)],
                    deadline: 80 - 10 * index,
                },
            )
        })
        .collect();
    assert_eq!(drain_started(&mut fixture.pool).len(), 8);

    fixture.pool.tick(100);
    fixture.checked();
    let responded: Vec<RequestId> = fixture
        .drain_completions()
        .into_iter()
        .map(|(_, request, completion)| {
            assert_eq!(completion, Completion::Prefetched { found: 0 });
            request
        })
        .collect();
    let by_deadline: Vec<RequestId> = ids.iter().rev().copied().collect();
    assert_eq!(responded, by_deadline);
    let stopped: Vec<RequestId> = drain_stopped(&mut fixture.pool)
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(stopped, by_deadline);
}

#[test]
fn a_store_to_the_remote_store_is_responded_to_when_the_connector_has_put_the_keys() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    fixture.finish(store, true);

    let put = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7), key(9)],
            tier: Medium::Remote,
            reservation: None,
        },
    );
    assert_eq!(fixture.response(put), None);
    assert_eq!(
        fixture.pool.work((QUEUE, put)),
        [(
            Some(key(7)),
            vec![run(HOST, 0, 1)],
            vec![run(HOST, 0, 1)],
            Validity::In(PART),
            Memories::NONE
        )]
    );
    fixture.pool.done((QUEUE, put), 0);
    fixture.checked();
    assert_eq!(
        fixture.response(put),
        Some(Completion::Stored { keys: vec![key(7)] })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b111, 0b01, 0b11)]);

    // Nothing left to put: responded at once.
    let again = Request::Store {
        group: PREFILL,
        keys: vec![key(7)],
        tier: Medium::Remote,
        reservation: None,
    };
    assert_eq!(
        fixture.ask(again),
        Some(Completion::Stored { keys: Vec::new() })
    );
}

/// Positional `Take` moves both shared blocks and committed private duplicate blocks directly from
/// a lent owner to the continuation owner with no window where neither holds them, stops at an
/// uncommitted tail, and keeps every taken block alive through cache eviction and the lend's end.
#[test]
fn a_take_moves_shared_and_duplicate_committed_blocks_without_eviction_gap() {
    let mut fixture = Fixture::new();

    // Owner 1 caches key 7 and detaches, leaving its block cached alone.
    fixture.cached(1, 7);

    // Owner 2 allocates three positions: pos 0 hits Duplicate (committed private), pos 1 commits
    // shared under key 8, and pos 2 stays an uncommitted private tail.
    fixture.attach(2, PREFILL);
    let p0 = fixture.allocate(2, 0, 1)[0];
    let p1 = fixture.allocate(2, 1, 1)[0];
    let _p2 = fixture.allocate(2, 2, 1)[0];
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Duplicate)
    );
    assert_eq!(
        fixture.commit(2, 1, 8, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(2),
            lease: 100,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );

    // Target-side eviction pressure: key 7's cached copy is evicted, while owner 2's private
    // committed copy at pos 0 and shared copy at pos 1 stay held by the lend.
    assert_eq!(
        fixture.ask(Request::Evict {
            keys: vec![key(7), key(8)],
        }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );

    // Continuation owner 5 takes pos 0 (private duplicate) and pos 1 (shared), stopping at pos 2.
    fixture.attach(5, PREFILL);
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(5),
            session: SERVING,
            lent: OwnerId(2),
            class: KV,
            at: 0,
            count: 3,
        }),
        Some(Completion::Taken {
            blocks: vec![vec![page(p0)], vec![page(p1)]],
        })
    );
    fixture.checked();

    // Ending the lend frees only the uncommitted tail (p2); p0 and p1 belong to owner 5 now and
    // survive eviction pressure.
    assert!(fixture.pool.give_back(SERVING, OwnerId(2)));
    fixture.checked();
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(8)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );
    // p2 and owner 1's evicted block are free; p0 and p1 are still held by owner 5 (out of 4).
    assert_eq!(fixture.free(UNITS), 2);

    // Detaching owner 5 frees the private duplicate p0 immediately; shared p1 stays cached until
    // evicted.
    assert_eq!(fixture.detach(5, Vec::new()), Some(Completion::Done));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 3);
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(8)] }),
        Some(Completion::Evicted { keys: vec![key(8)] })
    );
    assert_eq!(fixture.free(UNITS), 4);
}

/// `Take` refuses when a target position is already occupied in the asking owner's table and
/// leaves the lent owner's table intact.
#[test]
fn a_take_refuses_occupied_target_positions() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let p0 = fixture.allocate(1, 0, 1)[0];
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 100,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );

    // Owner 2 already holds position 0: Take refuses with Cause::Position.
    fixture.attach(2, PREFILL);
    let _ = fixture.allocate(2, 0, 1);
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(2),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
        }),
        Some(Completion::Refused {
            cause: Cause::Position,
        })
    );
    fixture.checked();

    // The lent block was not removed from owner 1: detaching owner 2 frees a slot row and
    // owner 3 with a free table takes it.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.attach(3, PREFILL);
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(3),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
        }),
        Some(Completion::Taken {
            blocks: vec![vec![page(p0)]],
        })
    );
}

/// Session-scoped cross-layout import deduplication (`SessionScopedImportDedup`):
/// - committed shared-prefix blocks copy once per destination session and zero-copy deduplicate
///   across subsequent owners of the same destination session (including 100%-hit imports with
///   zero transfer work), while uncommitted private tail blocks copy privately per owner,
/// - destination epoch's prefix cache (`Request::List`) stays 100% empty (`NoCachePollution`),
/// - distinct destination sessions never alias each other's dedup table (`CrossSessionDedupLeak`),
/// - multi-hop `session 1 -> session 2 -> session 3` preserves dedup symmetry,
/// - same-session `Request::Take` adopts deduplicated blocks,
/// - failed imports leave `imported_sources` untouched (`CompletedOnly`),
/// - `Snapshot` round-trips `imported_sources`, and `close(dst)` reclaims all entries (`NoLeakOnClose`).
#[test]
fn cross_session_import_deduplicates_shared_prefix_without_cache_pollution() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
        std::collections::BTreeMap::new();
    let mut seq = 0u64;

    let open_session =
        |pool: &mut BufferPool,
         free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
         client: ClientId,
         epoch: u64|
         -> u8 {
            let open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch,
                trial: false,
                regions: vec![
                    OpenRegion {
                        name: format!("kv-{client}"),
                        tier: Medium::Device,
                        space: format!("dev-{client}"),
                        unit_bytes: PAGE,
                        part_bytes: PAGE,
                        reserved: 0,
                        units: 12,
                        limit: 12,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    OpenRegion {
                        name: format!("slots-{client}"),
                        tier: Medium::Device,
                        space: format!("slot-{client}"),
                        unit_bytes: 8,
                        part_bytes: 8,
                        reserved: 1,
                        units: 8,
                        limit: 9,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                ],
                classes: vec![Class {
                    units: 1,
                    host: None,
                    tensors: [0u8; 32],
                    encoding: [epoch as u8; 32],
                    context: Some(Context::Appended { positions: 1 }),
                    pages: vec![(PAGE, PAGE)],
                }],
                trajectory: 0,
                groups: vec![crate::storage::Group {
                    id: GroupId(0),
                    memory: "m0".to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                }],
                schedulers: vec![vec![GroupId(0)]],
            };
            let nums = pool.admit(client, &open).expect("admit session");
            let kv = nums[0].0;
            free.insert(u32::from(kv), (1..=11u64).map(|p| p * PAGE).collect());
            kv
        };

    let answer =
        |pool: &mut BufferPool,
         free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>| {
            while let Some(out) = pool.next_asked() {
                match out {
                    PoolOutput::Allocate(q) => {
                        let arena = q.demands()[0].1.arena;
                        let set = free.entry(arena).or_default();
                        let ans: Vec<Option<u64>> =
                            q.demands().iter().map(|_| set.pop_first()).collect();
                        crate::machine::Machine::take(pool, q.answer(ans));
                    }
                    PoolOutput::Migrate(q) => {
                        crate::machine::Machine::take(pool, q.answer(Vec::new()))
                    }
                    PoolOutput::Move(mv) => {
                        crate::machine::Machine::take(pool, mv.finished(true, Vec::new()))
                    }
                    PoolOutput::Freed { pages, .. } => {
                        for p in pages {
                            free.entry(p.arena).or_default().insert(p.offset);
                        }
                    }
                    _ => {}
                }
            }
        };

    let ask = |pool: &mut BufferPool,
               free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
               seq: &mut u64,
               q: QueueId,
               req: Request|
     -> (RequestId, Option<Completion>) {
        *seq += 1;
        let id = RequestId(*seq);
        pool.take(q, id, req);
        answer(pool, free);
        let mut found = None;
        while let Some((cq, cid, c)) = pool.next_completion() {
            if cq == q && cid == id {
                found = Some(c);
            }
        }
        (id, found)
    };

    let _kv1 = open_session(&mut pool, &mut free, 1, 1);
    let _kv2 = open_session(&mut pool, &mut free, 2, 2);
    let _kv3 = open_session(&mut pool, &mut free, 3, 3);
    let q1: QueueId = (1, 0);
    let q2: QueueId = (2, 0);
    let q3: QueueId = (3, 0);

    // Session 1: owner 1 has committed block 0 (shared prefix) + uncommitted block 1 (private tail).
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(c, Some(Completion::Attached { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    assert!(matches!(c, Some(Completion::Place { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(7),
            tokens: 1,
            after: Vec::new(),
        },
    );
    assert_eq!(c, Some(Completion::Committed));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(1),
            lease: 100_000,
            after: Vec::new(),
        },
    );
    assert_eq!(c, Some(Completion::Done));

    // Also attach owner 2 in session 1 pinning the exact same shared prefix block `key(7)` and
    // lending it, so after owner 12's 100%-hit fast-path returns owner 1's lend, session 3 can
    // still import the exact same source block from session 1 (`CrossSessionDedupLeak` check).
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(c, Some(Completion::Attached { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(7)],
        },
    );
    assert!(matches!(c, Some(Completion::Pinned { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(2),
            lease: 100_000,
            after: Vec::new(),
        },
    );
    assert_eq!(c, Some(Completion::Done));

    // Attach owners 10, 11, 12, 13 in session 2.
    for ow in [10u64, 11, 12, 13] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
        );
        assert!(matches!(c, Some(Completion::Attached { .. })));
    }

    // 1. Failed import must NOT populate `imported_sources` (`CompletedOnly`).
    let (fail_id, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 2)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q2, fail_id)));
    assert_eq!(pool.work((q2, fail_id)).len(), 2);
    pool.ended((q2, fail_id), false);
    answer(&mut pool, &mut free);
    assert_eq!(
        pool.next_completion(),
        Some((q2, fail_id, Completion::Failed))
    );
    assert_eq!(pool.imported_source_count(), 0);

    // 2. Owner 10 succeeds: copies both blocks; only committed block 0 enters `imported_sources`.
    let (imp10, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 2)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q2, imp10)));
    assert_eq!(pool.work((q2, imp10)).len(), 2);
    pool.ended((q2, imp10), true);
    answer(&mut pool, &mut free);
    let Some((_, _, Completion::Imported { pages: pages10 })) = pool.next_completion() else {
        panic!("owner 10 should import");
    };
    assert_eq!(pages10.len(), 2);
    assert_eq!(pool.imported_sources_for(2), 1);

    // 3. Owner 11 in session 2 imports both positions: block 0 deduplicates (0-copy!), ONLY
    //    uncommitted private tail block 1 copies (1 work item instead of 2!).
    let (imp11, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(11),
            tables: vec![(0, 0, 2)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q2, imp11)));
    assert_eq!(
        pool.work((q2, imp11)).len(),
        1,
        "shared prefix block 0 must deduplicate; only private tail block 1 copies"
    );
    pool.ended((q2, imp11), true);
    answer(&mut pool, &mut free);
    let Some((_, _, Completion::Imported { pages: pages11 })) = pool.next_completion() else {
        panic!("owner 11 should import");
    };
    assert_eq!(pages11.len(), 2);
    assert_eq!(
        pages11[0], pages10[0],
        "shared prefix shares exact destination page"
    );
    assert_ne!(
        pages11[1], pages10[1],
        "private tail stays isolated per owner"
    );

    // 4. Owner 12 imports ONLY shared prefix block 0: 100% dedup hit -> completes synchronously
    //    with 0 transfer tasks started, and returns standing lend `OwnerId(1)`!
    let (_, c12) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(12),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(
        pool.next_started().is_none(),
        "100%-hit import starts 0 transfer tasks"
    );
    assert_eq!(
        c12,
        Some(Completion::Imported {
            pages: vec![pages10[0]]
        })
    );

    // 5. NoCachePollution (`D1`): session 2's prefix cache listing stays empty.
    let (_, list2) = ask(&mut pool, &mut free, &mut seq, q2, Request::List);
    assert_eq!(list2, Some(Completion::Listing { keys: Vec::new() }));

    // 6. Same-session `Request::Take` adopts owner 12's deduplicated block into owner 13.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Lend {
            owner: OwnerId(12),
            lease: 100_000,
            after: Vec::new(),
        },
    );
    assert_eq!(c, Some(Completion::Done));
    let (_, c13) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Take {
            owner: OwnerId(13),
            session: 2,
            lent: OwnerId(12),
            class: 0,
            at: 0,
            count: 1,
        },
    );
    assert_eq!(
        c13,
        Some(Completion::Taken {
            blocks: vec![vec![pages10[0]]],
        })
    );
    assert!(pool.give_back(2, OwnerId(12)));
    answer(&mut pool, &mut free);
    while pool.next_completion().is_some() {}

    // 7. Cross-session isolation (`CrossSessionDedupLeak`) + multi-hop symmetry (s1 -> s2 -> s3):
    //    Session 3 importing from session 1 MUST NOT hit session 2's dedup table, and session 3
    //    importing from session 2 (owner 10's `Held::Shared` dedup block) deduplicates within s3!
    for ow in [20u64, 21, 22] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q3,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
        );
        assert!(matches!(c, Some(Completion::Attached { .. })));
    }
    let (imp20, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Import {
            owner: OwnerId(20),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(2),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(c.is_none(), "session 3 must miss session 2's dedup table");
    assert_eq!(pool.next_started(), Some((q3, imp20)));
    pool.ended((q3, imp20), true);
    answer(&mut pool, &mut free);
    let Some((_, _, Completion::Imported { pages: pages20 })) = pool.next_completion() else {
        panic!("owner 20 should import");
    };
    assert_ne!(
        pages20[0], pages10[0],
        "session 3 gets its own physical page"
    );

    // Multi-hop: session 2 lends owner 10; session 3 imports owner 10 into 21 (miss) and 22 (hit!).
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Lend {
            owner: OwnerId(10),
            lease: 100_000,
            after: Vec::new(),
        },
    );
    assert_eq!(c, Some(Completion::Done));
    let (imp21, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Import {
            owner: OwnerId(21),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 2,
                owner: OwnerId(10),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q3, imp21)));
    pool.ended((q3, imp21), true);
    answer(&mut pool, &mut free);
    let Some((_, _, Completion::Imported { pages: pages21 })) = pool.next_completion() else {
        panic!("owner 21 should import from s2");
    };
    let (_, c22) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Import {
            owner: OwnerId(22),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 2,
                owner: OwnerId(10),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(
        pool.next_started().is_none(),
        "multi-hop s2->s3 block must dedup in s3"
    );
    assert_eq!(c22, Some(Completion::Imported { pages: pages21 }));

    // 8. Snapshot round-trip preserves `imported_sources`.
    let snap = pool.snapshot().expect("snapshot with imported_sources");
    let (mut pool, _) = BufferPool::resume(snap).expect("resume with imported_sources");
    assert_eq!(pool.imported_sources_for(2), 1);
    assert_eq!(pool.imported_sources_for(3), 2);
    assert!(pool.check().is_ok());

    // 9. Closing session 2 clears all of session 2's `imported_sources` (`NoLeakOnClose`).
    pool.close(2);
    answer(&mut pool, &mut free);
    assert_eq!(pool.imported_sources_for(2), 0);
    assert!(pool.check().is_ok());
}

/// Regression test for Defect L: a cross-session `Request::Import` whose destination class has
/// the same `(tensors, encoding)` representation as the lender (same-host P/D disaggregation
/// across separate device regions, including dual-arena `WriteProtection::Always`) must mount its
/// copied full blocks as `Held::Private` rather than entering `imported_sources` (`Held::Shared`),
/// so the destination can `Commit` them into its own `cache` (and publish them from `rw` to `ro`
/// in dual-arena mode) without hitting `Cause::Position` or leaking un-evictable entries in
/// `imported_sources`.
#[test]
fn same_representation_cross_session_import_mounts_private_for_commit_and_dual_publish() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
        std::collections::BTreeMap::new();
    let mut seq = 0u64;

    let open_replica =
        |pool: &mut BufferPool,
         free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
         client: ClientId,
         dual: bool|
         -> (u8, Option<u8>) {
            let mut regions = vec![
                OpenRegion {
                    name: format!("kv-rw-{client}"),
                    tier: Medium::Device,
                    space: format!("dev-{client}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 16,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: format!("slots-{client}"),
                    tier: Medium::Device,
                    space: format!("slot-{client}"),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 8,
                    limit: 9,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ];
            let kv_regions = if dual {
                regions.push(OpenRegion {
                    name: format!("kv-ro-{client}"),
                    tier: Medium::Device,
                    space: format!("dev-ro-{client}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 16,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                });
                vec![0, 2]
            } else {
                vec![0]
            };
            let open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions,
                // Identical `(tensors, encoding)` across Prefill and Decode replicas.
                classes: vec![Class {
                    units: 1,
                    host: None,
                    tensors: [7u8; 32],
                    encoding: [11u8; 32],
                    context: Some(Context::Appended { positions: 64 }),
                    pages: vec![(PAGE, PAGE)],
                }],
                trajectory: 0,
                groups: vec![crate::storage::Group {
                    id: GroupId(0),
                    memory: format!("gpu-{client}"),
                    slots: 1,
                    regions: vec![kv_regions],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                }],
                schedulers: vec![vec![GroupId(0)]],
            };
            let nums = pool.admit(client, &open).expect("admit replica");
            let rw = nums[0].0;
            free.insert(u32::from(rw), (1..=15u64).map(|p| p * PAGE).collect());
            let ro = if dual {
                let r = nums[2].0;
                free.insert(u32::from(r), (1..=15u64).map(|p| p * PAGE).collect());
                Some(r)
            } else {
                None
            };
            (rw, ro)
        };

    let mut ro_publish_allocs = 0usize;
    let answer = |pool: &mut BufferPool,
                  free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
                  ro_arena: Option<u32>,
                  ro_allocs: &mut usize| {
        while let Some(out) = pool.next_asked() {
            match out {
                PoolOutput::Allocate(q) => {
                    let arena = q.demands()[0].1.arena;
                    if Some(arena) == ro_arena {
                        *ro_allocs += q.demands().len();
                    }
                    let set = free.entry(arena).or_default();
                    let ans: Vec<Option<u64>> =
                        q.demands().iter().map(|_| set.pop_first()).collect();
                    crate::machine::Machine::take(pool, q.answer(ans));
                }
                PoolOutput::Migrate(q) => {
                    crate::machine::Machine::take(pool, q.answer(Vec::new()));
                }
                _ => {}
            }
        }
    };

    let ask = |pool: &mut BufferPool,
               free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
               seq: &mut u64,
               queue: (ClientId, u16),
               req: Request,
               ro_arena: Option<u32>,
               ro_allocs: &mut usize|
     -> (RequestId, Option<Completion>) {
        *seq += 1;
        let id = RequestId(*seq);
        pool.take(queue, id, req);
        answer(pool, free, ro_arena, ro_allocs);
        let mut got = None;
        while let Some((q, rid, c)) = pool.next_completion() {
            if q == queue && rid == id {
                got = Some(c);
            }
        }
        (id, got)
    };

    // Prefill replica (session 1) and dual-arena Decode replica (session 2, `WriteProtection::Always`).
    let (_p_rw, _) = open_replica(&mut pool, &mut free, 1, false);
    let (_d_rw, d_ro) = open_replica(&mut pool, &mut free, 2, true);
    let ro_arena = d_ro.map(u32::from);
    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);

    // Prefill computes 3 full blocks (positions 0, 1, 2) + 1 private tail (position 3) and lends.
    for ow in [1u64, 2u64] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
            ro_arena,
            &mut ro_publish_allocs,
        );
        assert!(matches!(c, Some(Completion::Attached { .. })));
    }
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 4 * 64)])],
        },
        ro_arena,
        &mut ro_publish_allocs,
    );
    assert!(matches!(c, Some(Completion::Place { .. })));
    for at in 0..3u32 {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(100 + at as u8),
                tokens: 64,
                after: Vec::new(),
            },
            ro_arena,
            &mut ro_publish_allocs,
        );
        assert_eq!(c, Some(Completion::Committed));
    }
    // Second prefill owner pins the same 3 shared blocks + private tail, so we can test a second
    // P/D import hitting `Duplicate` on Commit without leaking into `imported_sources`.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(100), key(101), key(102)],
        },
        ro_arena,
        &mut ro_publish_allocs,
    );
    assert!(matches!(c, Some(Completion::Pinned { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 4 * 64)])],
        },
        ro_arena,
        &mut ro_publish_allocs,
    );
    assert!(matches!(c, Some(Completion::Place { .. })));

    for ow in [1u64, 2u64] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Lend {
                owner: OwnerId(ow),
                lease: 100_000,
                after: Vec::new(),
            },
            ro_arena,
            &mut ro_publish_allocs,
        );
        assert_eq!(c, Some(Completion::Done));
    }

    // Decode attaches owners 10 and 11 and imports all 4 positions (3 committed + 1 tail) each.
    for (decode_ow, prefill_ow, expect_commit) in [
        (10u64, 1u64, Completion::Committed),
        (11u64, 2u64, Completion::Duplicate),
    ] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(decode_ow),
                group: GroupId(0),
            },
            ro_arena,
            &mut ro_publish_allocs,
        );
        assert!(matches!(c, Some(Completion::Attached { .. })));

        let (imp_id, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Import {
                owner: OwnerId(decode_ow),
                tables: vec![(0, 0, 4)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(prefill_ow),
                },
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
            ro_arena,
            &mut ro_publish_allocs,
        );
        assert!(c.is_none());
        assert_eq!(pool.next_started(), Some((q2, imp_id)));
        pool.ended((q2, imp_id), true);
        answer(&mut pool, &mut free, ro_arena, &mut ro_publish_allocs);
        let mut landed = false;
        while let Some((q, rid, comp)) = pool.next_completion() {
            if q == q2 && rid == imp_id {
                assert!(matches!(comp, Completion::Imported { pages } if pages.len() == 4));
                landed = true;
            }
        }
        assert!(landed, "decode owner {decode_ow} import must land");

        // Same-representation P/D import must NOT enter `imported_sources`.
        assert_eq!(pool.imported_source_count(), 0);

        // Decode commits all 3 full imported blocks into its own cache (and dual-arena `ro`):
        // must succeed with `Committed` (first) / `Duplicate` (second), never `Cause::Position`.
        for at in 0..3u32 {
            let (_, c) = ask(
                &mut pool,
                &mut free,
                &mut seq,
                q2,
                Request::Commit {
                    owner: OwnerId(decode_ow),
                    class: 0,
                    at,
                    key: key(100 + at as u8),
                    tokens: 64,
                    after: Vec::new(),
                },
                ro_arena,
                &mut ro_publish_allocs,
            );
            assert_eq!(
                c,
                Some(expect_commit.clone()),
                "decode owner {decode_ow} commit at {at} must succeed"
            );
        }
        assert_eq!(pool.imported_source_count(), 0);
    }

    assert!(
        ro_publish_allocs >= 3,
        "dual-arena decode commit must publish all 3 imported full blocks into ro; got {ro_publish_allocs}"
    );
    assert!(pool.check().is_ok());
}

/// When a paged region hits `Shortage`, `BufferPool::short` emits `Completion::Shortage` strictly
/// before `Completion::Freed` and reclaims ONLY unheld (`refs == 1`) `imported_sources` entries of
/// the short session in that region, leaving live owners (`refs >= 2`) and other sessions'
/// `imported_sources` undisturbed so the next retry succeeds without stranding detached pre-copy
/// blocks while the lender session remains open.
#[test]
fn shortage_reclaims_unheld_imported_sources_without_disturbing_live_owners_or_peers() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Group, Open, Region as OpenRegion, TransportCode, VERSIONS};
    use std::collections::{BTreeMap, BTreeSet};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));

    let open_session = |tag: &str, epoch: u64, pages: u32, enc: [u8; 32]| Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            OpenRegion {
                name: format!("kv-{tag}"),
                tier: Medium::Device,
                space: format!("dev-{tag}"),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: pages + 1,
                limit: pages + 1,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: format!("slots-{tag}"),
                tier: Medium::Device,
                space: format!("slot-{tag}"),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: enc,
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("gpu-{tag}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let n1 = pool
        .admit(1, &open_session("src", 1, 4, [1u8; 32]))
        .expect("admit src");
    let n2 = pool
        .admit(2, &open_session("dst", 2, 2, [2u8; 32]))
        .expect("admit dst");
    let n3 = pool
        .admit(3, &open_session("peer", 3, 2, [3u8; 32]))
        .expect("admit peer");
    let (kv1, kv2, kv3) = (u32::from(n1[0].0), u32::from(n2[0].0), u32::from(n3[0].0));

    let mut free: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
    free.insert(kv1, (1..=4u64).map(|p| p * PAGE).collect());
    // Session 2 has capacity for exactly 2 pages; session 3 has 2 pages in its own region.
    free.insert(kv2, (1..=2u64).map(|p| p * PAGE).collect());
    free.insert(kv3, (1..=2u64).map(|p| p * PAGE).collect());

    let answer =
        |pool: &mut BufferPool,
         free: &mut BTreeMap<u32, BTreeSet<u64>>,
         freed_out: &mut Vec<((ClientId, u16), Vec<crate::storage::Page>)>| {
            while let Some(out) = pool.next_asked() {
                match out {
                    PoolOutput::Allocate(alloc) => {
                        let mut offsets = Vec::with_capacity(alloc.demands().len());
                        let mut all_ok = true;
                        for (_, d) in alloc.demands() {
                            if let Some(off) = free.get_mut(&d.arena).and_then(|s| s.pop_first()) {
                                offsets.push((d.arena, off));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        let reply = if all_ok {
                            offsets.into_iter().map(|(_, o)| Some(o)).collect()
                        } else {
                            for (a, o) in offsets {
                                free.entry(a).or_default().insert(o);
                            }
                            vec![None; alloc.demands().len()]
                        };
                        crate::machine::Machine::take(pool, alloc.answer(reply));
                    }
                    PoolOutput::Migrate(m) => {
                        crate::machine::Machine::take(pool, m.answer(Vec::new()));
                    }
                    PoolOutput::Move(mv) => {
                        crate::machine::Machine::take(pool, mv.finished(true, Vec::new()));
                    }
                    PoolOutput::Freed { queue, pages } => {
                        for p in &pages {
                            free.entry(p.arena).or_default().insert(p.offset);
                        }
                        freed_out.push((queue, pages));
                    }
                    _ => {}
                }
            }
        };

    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);
    let q3 = (3u32, 0u16);
    let mut seq = 0u64;
    type AskOut = (
        RequestId,
        Vec<((ClientId, u16), RequestId, Completion)>,
        Vec<((ClientId, u16), Vec<crate::storage::Page>)>,
    );
    let ask = |pool: &mut BufferPool,
               free: &mut BTreeMap<u32, BTreeSet<u64>>,
               seq: &mut u64,
               q: (ClientId, u16),
               req: Request|
     -> AskOut {
        *seq += 1;
        let rid = RequestId(*seq);
        pool.take(q, rid, req);
        let mut freed_out = Vec::new();
        answer(pool, free, &mut freed_out);
        let mut out = Vec::new();
        while let Some((cq, crid, comp)) = pool.next_completion() {
            out.push((cq, crid, comp));
        }
        (rid, out, freed_out)
    };

    // Session 1 commits and lends positions 0 and 1.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 128)])],
        },
    );
    for at in 0..2u32 {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(50 + at as u8),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(1),
            lease: 100_000,
            after: Vec::new(),
        },
    );

    // Session 2 imports pos 0 into holder owner 10 and pos 1 into live owner 11 (fills 2/2 pages).
    for (ow, at) in [(10u64, 0u32), (11u64, 1u32)] {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
        );
        let (imp_id, _, _) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Import {
                owner: OwnerId(ow),
                tables: vec![(0, at, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert_eq!(pool.next_started(), Some((q2, imp_id)));
        pool.ended((q2, imp_id), true);
        let mut ignored_freed = Vec::new();
        answer(&mut pool, &mut free, &mut ignored_freed);
        while pool.next_completion().is_some() {}
    }
    // Detach holder owner 10: pos 0 drops to refs == 1 (unheld in `imported_sources`),
    // while pos 1 stays refs == 2 (held by live owner 11).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Detach {
            owner: OwnerId(10),
            after: Vec::new(),
        },
    );
    assert_eq!(pool.imported_sources_for(2), 2);
    assert!(
        free[&kv2].is_empty(),
        "session 2 kv_rw must be 2/2 full before shortage"
    );

    // Session 3 also holds an unheld `imported_sources` entry in its own region; must survive.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Attach {
            owner: OwnerId(20),
            group: GroupId(0),
        },
    );
    let (imp3, _, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Import {
            owner: OwnerId(20),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(pool.next_started(), Some((q3, imp3)));
    pool.ended((q3, imp3), true);
    let mut ignored_freed = Vec::new();
    answer(&mut pool, &mut free, &mut ignored_freed);
    while pool.next_completion().is_some() {}
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Detach {
            owner: OwnerId(20),
            after: Vec::new(),
        },
    );
    assert_eq!(pool.imported_sources_for(3), 1);

    // Session 2 attaches owner 12 and grows 1 block: hits Shortage -> atomically reclaims ONLY
    // session 2's unheld pos 0 into `Completion::Shortage { rollback_pages }` (leaving live owner
    // 11 and session 3 intact, with zero split `Output::Freed` timing hazard).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(12),
            group: GroupId(0),
        },
    );
    let (grow_id, comps, freed_out) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(12), vec![(0, 64)])],
        },
    );
    let mut shortage_rollback = Vec::new();
    for (q, r, c) in &comps {
        if *q == q2 && *r == grow_id {
            if let Completion::Shortage { rollback_pages, .. } = c {
                shortage_rollback.extend(rollback_pages.iter().copied());
            }
        }
    }
    assert!(
        comps
            .iter()
            .any(|(q, r, c)| *q == q2 && *r == grow_id && matches!(c, Completion::Shortage { .. })),
        "expected Completion::Shortage on full kv_rw: {comps:?}"
    );
    assert!(
        shortage_rollback.iter().any(|p| p.arena == kv2),
        "shortage must atomically return session 2's reclaimed imported_sources page inside Completion::Shortage {{ rollback_pages }}: {comps:?}, freed_out={freed_out:?}"
    );
    assert!(
        freed_out.is_empty(),
        "rollback pages must travel atomically in Completion::Shortage without split Output::Freed: {freed_out:?}"
    );
    for p in &shortage_rollback {
        free.entry(p.arena).or_default().insert(p.offset);
    }
    assert_eq!(
        pool.imported_sources_for(2),
        1,
        "only session 2's unheld imported_sources entry should be reclaimed; live owner 11 stays"
    );
    assert_eq!(
        pool.imported_sources_for(3),
        1,
        "session 3's unheld imported_sources entry must not be touched by session 2's shortage"
    );
    assert_eq!(free[&kv2].len(), 1);

    // Retry owner 12's Grow now succeeds immediately into the reclaimed page.
    let (retry_id, retry_comps, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(12), vec![(0, 64)])],
        },
    );
    assert!(
        retry_comps
            .iter()
            .any(|(q, r, c)| *q == q2 && *r == retry_id && matches!(c, Completion::Place { .. })),
        "retry grow after reclaiming unheld imported_sources must succeed: {retry_comps:?}"
    );
    assert!(pool.check().is_ok());
}

/// Cross-representation (`TP4 -> TP2`) imported blocks mounted as `Held::Shared` in
/// `imported_sources` can be promoted atomically into `self.cache` via `Request::Commit { after: [] }`
/// with zero duplicate HBM copies:
/// - Both appended KV blocks (class 0) and overwritten recurrent checkpoints (class 1) promote
///   directly from `imported_sources` into `self.cache` and publish to `kv_ro` under dual-arena;
/// - Co-mounted precopy holders (`Held::Shared(bid)`) remain valid and share the promoted block;
/// - Fresh target requests hit `Request::Pin` directly in `kv_ro` (zero recompute);
/// - Duplicate keys answer `Completion::Duplicate` (R4), non-empty `after` and already-cached
///   `Held::Shared` blocks answer `Refused { cause: Cause::Position }`;
/// - An in-flight concurrent `Request::Import` waiting to mount the same `imported_sources` entry
///   blocks promotion (`Cause::Position`) until the import finishes, then promotion succeeds;
/// - Trial-session promotions stay isolated in `kv_rw` (R8) until `BufferPool::promote` publishes
///   them into `kv_ro`.
#[test]
fn cross_repr_imported_prefix_commits_into_cache_and_publishes_to_dual_ro() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
        std::collections::BTreeMap::new();
    let mut seq = 0u64;

    let open_epoch =
        |pool: &mut BufferPool,
         free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
         client: ClientId,
         epoch: u64,
         trial: bool,
         repr_tag: u8|
         -> (u8, u8) {
            let regions = vec![
                OpenRegion {
                    name: format!("b2a-kv-rw-{client}"),
                    tier: Medium::Device,
                    space: format!("b2a-dev-rw-{client}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 16,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: format!("b2a-slots-{client}"),
                    tier: Medium::Device,
                    space: format!("b2a-slot-{client}"),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 8,
                    limit: 9,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: format!("b2a-kv-ro-{client}"),
                    tier: Medium::Device,
                    space: format!("b2a-dev-ro-{client}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 16,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ];
            let open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch,
                trial,
                regions,
                classes: vec![
                    Class {
                        units: 1,
                        host: None,
                        tensors: [repr_tag; 32],
                        encoding: [11u8; 32],
                        context: Some(Context::Appended { positions: 64 }),
                        pages: vec![(PAGE, PAGE)],
                    },
                    Class {
                        units: 1,
                        host: None,
                        tensors: [repr_tag.wrapping_add(10); 32],
                        encoding: [12u8; 32],
                        context: Some(Context::Overwritten),
                        pages: vec![(PAGE, PAGE)],
                    },
                ],
                trajectory: 0,
                groups: vec![crate::storage::Group {
                    id: GroupId(0),
                    memory: format!("b2a-gpu-{client}"),
                    slots: 1,
                    regions: vec![vec![0, 2], vec![0, 2]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                }],
                schedulers: vec![vec![GroupId(0)]],
            };
            let nums = pool.admit(client, &open).expect("admit dual epoch");
            let rw = nums[0].0;
            let ro = nums[2].0;
            free.insert(u32::from(rw), (1..=15u64).map(|p| p * PAGE).collect());
            free.insert(u32::from(ro), (1..=15u64).map(|p| p * PAGE).collect());
            (rw, ro)
        };

    let answer = |pool: &mut BufferPool,
                  free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
                  ro_watch: Option<u32>,
                  ro_allocs: &mut usize| {
        while let Some(out) = pool.next_asked() {
            match out {
                PoolOutput::Allocate(q) => {
                    let arena = q.demands()[0].1.arena;
                    if Some(arena) == ro_watch {
                        *ro_allocs += q.demands().len();
                    }
                    let set = free.entry(arena).or_default();
                    let ans: Vec<Option<u64>> =
                        q.demands().iter().map(|_| set.pop_first()).collect();
                    crate::machine::Machine::take(pool, q.answer(ans));
                }
                PoolOutput::Move(mv) => {
                    crate::machine::Machine::take(pool, mv.finished(true, Vec::new()));
                }
                PoolOutput::Migrate(q) => {
                    crate::machine::Machine::take(pool, q.answer(Vec::new()));
                }
                _ => {}
            }
        }
    };

    let ask = |pool: &mut BufferPool,
               free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
               seq: &mut u64,
               q: (ClientId, u16),
               req: Request,
               ro_watch: Option<u32>,
               ro_allocs: &mut usize|
     -> (RequestId, Option<Completion>) {
        *seq += 1;
        let id = RequestId(*seq);
        pool.take(q, id, req);
        answer(pool, free, ro_watch, ro_allocs);
        let mut got = None;
        while let Some((cq, cid, comp)) = pool.next_completion() {
            if cq == q && cid == id {
                got = Some(comp);
            }
        }
        (id, got)
    };

    // Epoch 1 (TP4 repr=1), Epoch 2 (TP2 repr=2, non-trial), Epoch 3 (TP2 repr=3, trial=true).
    let (_rw1, _ro1) = open_epoch(&mut pool, &mut free, 1, 1, false, 1);
    let (_rw2, ro2) = open_epoch(&mut pool, &mut free, 2, 2, false, 2);
    let (_rw3, ro3) = open_epoch(&mut pool, &mut free, 3, 3, true, 3);
    let q1 = (1, 0);
    let q2 = (2, 0);
    let q3 = (3, 0);
    let mut ro2_publishes = 0usize;
    let mut ro3_publishes = 0usize;

    // Epoch 1 running owner 1 holds:
    // - class 0 (Appended KV) pos 0 (`key(10)`) and pos 1 (`key(11)`),
    // - class 1 (Overwritten checkpoint) pos 2 (`key(12)`), all committed & published to ro1.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
        None,
        &mut ro2_publishes,
    );
    assert!(matches!(c, Some(Completion::Attached { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 128), (1, 2)])],
        },
        None,
        &mut ro2_publishes,
    );
    assert!(matches!(c, Some(Completion::Place { .. })));
    for (cls, pos, k) in [(0u8, 0u32, 10u8), (0, 1, 11), (1, 2, 12)] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: cls,
                at: pos,
                key: key(k),
                tokens: 64,
                after: Vec::new(),
            },
            None,
            &mut ro2_publishes,
        );
        assert_eq!(c, Some(Completion::Committed));
    }

    // 1. Precopy holder Owner 10 on Epoch 2 imports cross-repr KV pos 0..2 + checkpoint pos 2:
    //    all 3 blocks enter `imported_sources` and mount as `Held::Shared`.
    for ow in [10u64, 11, 12, 13] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
            Some(u32::from(ro2)),
            &mut ro2_publishes,
        );
        assert!(matches!(c, Some(Completion::Attached { .. })));
    }
    let (imp10, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 2), (1, 2, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q2, imp10)));
    pool.ended((q2, imp10), true);
    answer(
        &mut pool,
        &mut free,
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, id, Completion::Imported { .. })) if id == imp10
    ));
    assert_eq!(pool.imported_sources_for(2), 3);

    // 2. Prefix-seed Owner 11 imports the exact same positions: 100% dedup hit in
    //    `imported_sources` (zero copies started, zero extra HBM).
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(11),
            tables: vec![(0, 0, 2), (1, 2, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert!(matches!(c, Some(Completion::Imported { .. })));
    assert!(pool.next_started().is_none());
    assert_eq!(pool.imported_sources_for(2), 3);

    // 3. Non-empty `after` on an `imported_sources` `Held::Shared` block is refused cleanly.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Commit {
            owner: OwnerId(11),
            class: 0,
            at: 0,
            key: key(20),
            tokens: 64,
            after: vec![(GroupId(0), 1)],
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert_eq!(
        c,
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
    assert_eq!(pool.imported_sources_for(2), 3);

    // 4. Concurrent in-flight `Import` waiting on `imported_sources` entry blocks promotion so
    //    the concurrent import never fails spuriously.
    //    Start a mixed import on Owner 13 that reuses class 0 pos 0 AND copies class 0 pos 2
    //    (newly committed on Epoch 1) so the task stays in flight with a reused slot for pos 0.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(1), vec![(0, 192)])],
        },
        None,
        &mut ro2_publishes,
    );
    assert!(matches!(c, Some(Completion::Place { .. })));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 2,
            key: key(13),
            tokens: 64,
            after: Vec::new(),
        },
        None,
        &mut ro2_publishes,
    );
    assert_eq!(c, Some(Completion::Committed));

    let (imp13, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(13),
            tables: vec![(0, 0, 1), (0, 2, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q2, imp13)));
    // While `imp13` is in flight with a reused slot for (0, 0), committing (0, 0) refuses.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Commit {
            owner: OwnerId(11),
            class: 0,
            at: 0,
            key: key(20),
            tokens: 64,
            after: Vec::new(),
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert_eq!(
        c,
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
    // Once `imp13` completes, it mounts both positions cleanly without failing!
    pool.ended((q2, imp13), true);
    answer(
        &mut pool,
        &mut free,
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, id, Completion::Imported { .. })) if id == imp13
    ));
    assert_eq!(pool.imported_sources_for(2), 4);

    // 5. Now Owner 11 commits class 0 pos 0 (`key(20)`), class 0 pos 1 (`key(21)`), and class 1
    //    checkpoint pos 2 (`key(22)`): all 3 atomically promote from `imported_sources` into
    //    `self.cache` and publish to `ro2`, while Owner 10 and Owner 13 stay co-mounted!
    for (cls, pos, k) in [(0u8, 0u32, 20u8), (0, 1, 21), (1, 2, 22)] {
        let (_, c) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Commit {
                owner: OwnerId(11),
                class: cls,
                at: pos,
                key: key(k),
                tokens: 64,
                after: Vec::new(),
            },
            Some(u32::from(ro2)),
            &mut ro2_publishes,
        );
        assert_eq!(c, Some(Completion::Committed));
    }
    assert_eq!(
        pool.imported_sources_for(2),
        1,
        "only uncommitted pos 2 remains"
    );
    assert_eq!(
        ro2_publishes, 3,
        "all 3 promoted blocks (KV + overwritten checkpoint) must publish to kv_ro"
    );

    // 6. Re-committing an already-cached `Held::Shared` block returns `Cause::Position`, whereas
    //    committing the remaining `imported_sources` block (pos 2) under an already-cached key
    //    returns `Completion::Duplicate` (R4) without touching `imported_sources`.
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Commit {
            owner: OwnerId(11),
            class: 0,
            at: 0,
            key: key(29),
            tokens: 64,
            after: Vec::new(),
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert_eq!(
        c,
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Commit {
            owner: OwnerId(13),
            class: 0,
            at: 2,
            key: key(20),
            tokens: 64,
            after: Vec::new(),
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert_eq!(c, Some(Completion::Duplicate));
    assert_eq!(pool.imported_sources_for(2), 1);

    // 7. Detach prefix-seed Owner 11; fresh Owner 12 hits `Request::Pin` on BOTH KV keys and the
    //    overwritten checkpoint directly in `ro2` (zero recompute!).
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Detach {
            owner: OwnerId(11),
            after: Vec::new(),
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    assert_eq!(c, Some(Completion::Done));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Pin {
            owner: OwnerId(12),
            class: 0,
            at: 0,
            keys: vec![key(20), key(21)],
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    match c {
        Some(Completion::Pinned { blocks, .. }) => {
            assert_eq!(blocks.len(), 2);
            assert!(blocks.iter().all(|b| b[0].arena == u32::from(ro2)));
        }
        other => panic!("expected 2 KV blocks pinned in ro2, got {other:?}"),
    }
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Pin {
            owner: OwnerId(12),
            class: 1,
            at: 2,
            keys: vec![key(22)],
        },
        Some(u32::from(ro2)),
        &mut ro2_publishes,
    );
    match c {
        Some(Completion::Pinned { blocks, .. }) => {
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0][0].arena, u32::from(ro2));
        }
        other => panic!("expected overwritten checkpoint pinned in ro2, got {other:?}"),
    }

    // 8. Trial session (Epoch 3) promotes an imported block: stays isolated in `rw3` (0 publishes
    //    to `ro3`) until `BufferPool::promote(3)` publishes it into `ro3`!
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Attach {
            owner: OwnerId(30),
            group: GroupId(0),
        },
        Some(u32::from(ro3)),
        &mut ro3_publishes,
    );
    assert!(matches!(c, Some(Completion::Attached { .. })));
    let (imp30, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Import {
            owner: OwnerId(30),
            tables: vec![(0, 0, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
        Some(u32::from(ro3)),
        &mut ro3_publishes,
    );
    assert!(c.is_none());
    assert_eq!(pool.next_started(), Some((q3, imp30)));
    pool.ended((q3, imp30), true);
    answer(
        &mut pool,
        &mut free,
        Some(u32::from(ro3)),
        &mut ro3_publishes,
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, id, Completion::Imported { .. })) if id == imp30
    ));
    let (_, c) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q3,
        Request::Commit {
            owner: OwnerId(30),
            class: 0,
            at: 0,
            key: key(30),
            tokens: 64,
            after: Vec::new(),
        },
        Some(u32::from(ro3)),
        &mut ro3_publishes,
    );
    assert_eq!(c, Some(Completion::Committed));
    assert_eq!(pool.imported_sources_for(3), 0);
    assert_eq!(
        ro3_publishes, 0,
        "trial promotion must not publish into ro3 yet"
    );

    pool.commit_update(3);
    answer(
        &mut pool,
        &mut free,
        Some(u32::from(ro3)),
        &mut ro3_publishes,
    );
    assert_eq!(
        ro3_publishes, 1,
        "commit_update(3) must publish trial-promoted block to ro3"
    );

    // 9. Snapshot / resume round-trip and invariant check.
    let snap = pool
        .snapshot()
        .expect("snapshot after cross-repr prefix commit");
    let (mut restored, outstanding) = BufferPool::resume(snap).expect("resume after commit");
    assert!(outstanding.is_empty());
    assert!(restored.check().is_ok());
    restored.close(2);
    assert_eq!(restored.imported_sources_for(2), 0);
    assert!(restored.check().is_ok());
}

/// Verifies that `Extents`'s `unheld` / `pinned_seg` summaries cover unheld (`refs == 1`)
/// `imported_sources` blocks, so:
/// 1. `running_reach` excludes unheld imported tail blocks;
/// 2. `SetTarget` (`converge_target_slice` with `skip_pinned_leaves = true`) evicts unheld
///    imported tail blocks and shrinks the arena without disturbing live pinned imported blocks.
#[test]
fn set_target_converge_evicts_unheld_imported_sources_with_skip_pinned_leaves() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Group, Open, Region as OpenRegion, TransportCode, VERSIONS};
    use std::collections::{BTreeMap, BTreeSet};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let open_session = |tag: &str, epoch: u64, pages: u32, enc: [u8; 32]| Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            OpenRegion {
                name: format!("kv-{tag}"),
                tier: Medium::Device,
                space: format!("dev-{tag}"),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: pages + 1,
                limit: pages + 1,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: format!("slots-{tag}"),
                tier: Medium::Device,
                space: format!("slot-{tag}"),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: enc,
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("gpu-{tag}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let n1 = pool
        .admit(1, &open_session("src", 1, 4, [1u8; 32]))
        .expect("admit src");
    let n2 = pool
        .admit(2, &open_session("dst", 2, 4, [2u8; 32]))
        .expect("admit dst");
    let (kv1, kv2_u8) = (u32::from(n1[0].0), n2[0].0);
    let kv2 = u32::from(kv2_u8);

    let mut free: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
    free.insert(kv1, (1..=4u64).map(|p| p * PAGE).collect());
    free.insert(kv2, (1..=4u64).map(|p| p * PAGE).collect());

    let answer = |pool: &mut BufferPool, free: &mut BTreeMap<u32, BTreeSet<u64>>| {
        while let Some(out) = pool.next_asked() {
            match out {
                PoolOutput::Allocate(alloc) => {
                    let mut reply = Vec::with_capacity(alloc.demands().len());
                    for (_, d) in alloc.demands() {
                        reply.push(free.get_mut(&d.arena).and_then(|s| s.pop_first()));
                    }
                    crate::machine::Machine::take(pool, alloc.answer(reply));
                }
                PoolOutput::Migrate(m) => {
                    crate::machine::Machine::take(pool, m.answer(Vec::new()));
                }
                PoolOutput::Move(mv) => {
                    crate::machine::Machine::take(pool, mv.finished(true, Vec::new()));
                }
                PoolOutput::Freed { pages, .. } => {
                    for p in &pages {
                        free.entry(p.arena).or_default().insert(p.offset);
                    }
                }
                _ => {}
            }
        }
    };

    let q1: (ClientId, u16) = (1, 0);
    let q2: (ClientId, u16) = (2, 0);
    let mut seq = 0u64;
    let ask = |pool: &mut BufferPool,
               free: &mut BTreeMap<u32, BTreeSet<u64>>,
               seq: &mut u64,
               q: (ClientId, u16),
               req: Request| {
        *seq += 1;
        let rid = RequestId(*seq);
        pool.take(q, rid, req);
        answer(pool, free);
        let mut out = Vec::new();
        while let Some((cq, crid, comp)) = pool.next_completion() {
            out.push((cq, crid, comp));
        }
        (rid, out)
    };

    // Session 1 commits and lends positions 0 and 1.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 128)])],
        },
    );
    for at in 0..2u32 {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(70 + at as u8),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(1),
            lease: 100_000,
            after: Vec::new(),
        },
    );

    // Session 2 imports position 0 into live owner 10 (page 1, stays pinned) and position 1 into
    // owner 11 (page 2, then detached so it becomes an unheld `imported_sources` tail block).
    for (ow, at) in [(10u64, 0u32), (11u64, 1u32)] {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
        );
        let (imp_id, _) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Import {
                owner: OwnerId(ow),
                tables: vec![(0, at, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert_eq!(pool.next_started(), Some((q2, imp_id)));
        pool.ended((q2, imp_id), true);
        answer(&mut pool, &mut free);
        while pool.next_completion().is_some() {}
    }
    assert_eq!(pool.imported_sources_for(2), 2);
    // Both imported blocks are pinned while owners 10 and 11 hold them.
    assert_eq!(pool.running_reach(kv2_u8), 3 * PAGE);

    // Detach owner 11: page 2 becomes an unheld (`refs == 1`) `imported_sources` tail block.
    // `running_reach` must immediately drop to 2 * PAGE (excluding the unheld imported block).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Detach {
            owner: OwnerId(11),
            after: Vec::new(),
        },
    );
    assert_eq!(pool.imported_sources_for(2), 2);
    assert_eq!(pool.running_reach(kv2_u8), 2 * PAGE);

    // `SetTarget` to 2 * PAGE: `converge_target_slice` (with `skip_pinned_leaves = true`) must
    // find and evict the unheld imported tail block at page 2 and shrink `kv2` down to 2 units
    // without disturbing live owner 10 at page 1.
    let (_, comps) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::SetTarget {
            arena: kv2,
            bytes: 2 * PAGE,
        },
    );
    assert!(
        comps
            .iter()
            .any(|(_, _, c)| *c == Completion::Resized { bytes: 2 * PAGE }),
        "SetTarget must evict unheld imported tail block and shrink to 2 * PAGE, got: {comps:?}"
    );
    assert_eq!(pool.region_units(kv2_u8), 2);
    assert_eq!(pool.imported_sources_for(2), 1);
    assert_eq!(pool.running_reach(kv2_u8), 2 * PAGE);
    assert!(pool.check().is_ok());
}

#[test]
fn streaming_follow_copies_committed_blocks_as_lender_commits_and_leaves_only_tail_at_lend() {
    let mut fixture = Fixture::built(PART, PART, 8, 2);
    fixture.attach(1, PREFILL);
    fixture.attach(2, DECODE);
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 3)])],
        }),
        Some(Completion::Place { .. })
    ));

    // Start streaming follow before any block is committed: zero tasks start and zero blocks
    // are allocated on the follower.
    let before_follow = fixture.free(UNITS);
    let follow_id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 3)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert!(drain_started(&mut fixture.pool).is_empty());
    assert_eq!(fixture.free(UNITS), before_follow);
    fixture.checked();

    // Commit position 0: follow launches batch 1 (follow=true, lent=false) for pos 0 only.
    let c0 = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(101),
            tokens: 16,
            after: vec![(PREFILL, 1)],
        },
    );
    fixture.advance(PREFILL, 1);
    assert_eq!(fixture.response(c0), Some(Completion::Committed));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);
    let work1 = fixture
        .pool
        .import_work((QUEUE, follow_id))
        .expect("batch 1 work");
    assert!(work1.follow);
    assert!(!work1.lent);
    assert_eq!(work1.pages.len(), 1);
    assert_eq!((work1.pages[0].0, work1.pages[0].1), (KV, 0));

    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    let comp1 = fixture.response(follow_id).expect("batch 1 completion");
    match comp1 {
        Completion::Followed {
            blocks,
            pages,
            done,
        } => {
            assert_eq!(blocks, vec![(KV, 0)]);
            assert_eq!(pages.len(), 1);
            assert!(!done);
        }
        other => panic!("expected Followed(done=false), got {other:?}"),
    }

    // Commit position 1 -> launches batch 2. While batch 2 is in-flight, lender lends.
    let c1 = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            key: key(102),
            tokens: 16,
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(c1), Some(Completion::Committed));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);
    let work2 = fixture
        .pool
        .import_work((QUEUE, follow_id))
        .expect("batch 2 work");
    assert_eq!(work2.pages.len(), 1);
    assert_eq!((work2.pages[0].0, work2.pages[0].1), (KV, 1));

    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    // Batch 2 ends after lend -> emits Followed(done=true).
    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    let comp2 = fixture.response(follow_id).expect("batch 2 completion");
    match comp2 {
        Completion::Followed {
            blocks,
            pages,
            done,
        } => {
            assert_eq!(blocks, vec![(KV, 1)]);
            assert_eq!(pages.len(), 1);
            assert!(done);
        }
        other => panic!("expected Followed(done=true), got {other:?}"),
    }

    // Final Import only transfers the uncommitted tail position 2!
    let final_id = fixture.submit(QUEUE, import(2, 2, 1, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, final_id)]);
    let final_work = fixture
        .pool
        .import_work((QUEUE, final_id))
        .expect("final import work");
    assert!(!final_work.follow);
    assert!(final_work.lent);
    assert_eq!(final_work.pages.len(), 1);
    assert_eq!((final_work.pages[0].0, final_work.pages[0].1), (KV, 2));
    fixture.pool.ended((QUEUE, final_id), true);
    assert!(matches!(
        fixture.response(final_id),
        Some(Completion::Imported { pages }) if pages.len() == 1
    ));
    fixture.checked();
}

/// A lender that gives back a committed position its follow has not read yet, as a preempted
/// request gives back every position, ends the follow once the batch under way lands: the
/// position becomes readable again only when the lender computes it anew, so no follower is
/// left waiting for it. Giving back a position the follow already reads leaves it open.
#[test]
fn streaming_follow_ends_when_the_lender_gives_back_a_committed_block_it_has_not_read() {
    let mut fixture = Fixture::built(PART, PART, 8, 2);
    fixture.attach(1, PREFILL);
    fixture.attach(2, DECODE);
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 3)])],
        }),
        Some(Completion::Place { .. })
    ));
    let follow_id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 3)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    let commit = |fixture: &mut Fixture, at: u32, after: Vec<(GroupId, u64)>| {
        fixture.submit(
            QUEUE,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at,
                key: key(101 + at as u8),
                tokens: 16,
                after,
            },
        )
    };
    let release = |at: u32| Request::Release {
        owner: OwnerId(1),
        class: KV,
        at,
        count: 1,
        after: Vec::new(),
    };

    // Position 0 commits and its batch starts.
    let c0 = commit(&mut fixture, 0, vec![(PREFILL, 1)]);
    fixture.advance(PREFILL, 1);
    assert_eq!(fixture.response(c0), Some(Completion::Committed));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);

    // The lender gives back position 0 while the batch reads it: the batch holds what it reads,
    // and the follow stays open.
    assert_eq!(fixture.ask(release(0)), Some(Completion::Done));
    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(follow_id),
        Some(Completion::Followed { ref blocks, done: false, .. }) if *blocks == vec![(KV, 0)]
    ));

    // Position 1 commits and its batch starts; position 2 commits while that batch copies, so
    // the follow has not read it yet.
    let c1 = commit(&mut fixture, 1, Vec::new());
    assert_eq!(fixture.response(c1), Some(Completion::Committed));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);
    let c2 = commit(&mut fixture, 2, Vec::new());
    assert_eq!(fixture.response(c2), Some(Completion::Committed));
    assert!(drain_started(&mut fixture.pool).is_empty());

    // The lender gives back position 2 unread: the follow ends with the batch under way.
    assert_eq!(fixture.ask(release(2)), Some(Completion::Done));
    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(follow_id),
        Some(Completion::Followed { ref blocks, done: true, .. }) if *blocks == vec![(KV, 1)]
    ));
    assert!(drain_started(&mut fixture.pool).is_empty());
}

#[test]
fn streaming_follow_abandons_cleanly_on_shortage_without_starving_real_requests() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.attach(2, DECODE);
    fixture.attach(3, DECODE);

    // Grow 2 blocks on lender (pos 0, 1) and fill UNITS so only 1 unit remains free.
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        }),
        Some(Completion::Place { .. })
    ));
    let rem = fixture.free(UNITS);
    assert!(rem > 1);
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: DECODE,
            stamp: 1,
            items: vec![(OwnerId(3), vec![(KV, rem - 1)])],
        }),
        Some(Completion::Place { .. })
    ));
    assert_eq!(fixture.free(UNITS), 1);

    // Commit both positions on lender; then start follow requesting both (needs 2 units > 1 free).
    for (at, k) in [(0, 201), (1, 202)] {
        assert_eq!(
            fixture.ask(Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at,
                key: key(k),
                tokens: 16,
                after: Vec::new(),
            }),
            Some(Completion::Committed)
        );
    }
    let follow_id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert!(drain_started(&mut fixture.pool).is_empty());
    assert!(matches!(
        fixture.response(follow_id),
        Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            ..
        })
    ));
    // Follow consumed zero units; a real request can allocate the remaining unit.
    assert_eq!(fixture.free(UNITS), 1);
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: DECODE,
            stamp: 2,
            items: vec![(OwnerId(3), vec![(KV, rem)])],
        }),
        Some(Completion::Place { .. })
    ));
    assert_eq!(fixture.free(UNITS), 0);
    fixture.checked();
}

#[test]
fn streaming_follow_detach_cancels_and_leaves_zero_block_references() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.attach(2, DECODE);
    assert!(matches!(
        fixture.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        }),
        Some(Completion::Place { .. })
    ));

    // Case 1: detach follower while idle (no committed blocks yet).
    let idle_follow = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(
        fixture.response(idle_follow),
        Some(Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        })
    );
    fixture.checked();

    // Case 2: detach follower while a follow batch is in-flight.
    fixture.attach(4, DECODE);
    assert_eq!(
        fixture.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(211),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );
    let active_follow = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(4),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, active_follow)]);
    assert_eq!(fixture.detach(4, Vec::new()), Some(Completion::Done));
    assert_eq!(drain_stopped(&mut fixture.pool), [(QUEUE, active_follow)]);
    fixture.pool.ended((QUEUE, active_follow), true);
    assert_eq!(
        fixture.response(active_follow),
        Some(Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        })
    );
    fixture.checked();
}

#[test]
fn cross_host_streaming_follow_single_borrow_pushes_batches_and_releases_once() {
    use crate::buffer_pool::{Input, Output};
    use crate::machine::Machine;

    // The lender commits out of position order. A lower position must still be
    // announced once after the peer has already received the higher one.
    let mut lender_fx = Fixture::new();
    lender_fx.attach(1, PREFILL);
    assert!(matches!(
        lender_fx.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        }),
        Some(Completion::Place { .. })
    ));
    assert_eq!(
        lender_fx.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            key: key(221),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );

    // Single borrow_follow returns position 1.
    let initial = lender_fx
        .pool
        .borrow_follow(7, SERVING, OwnerId(1))
        .expect("borrow_follow succeeds");
    assert_eq!(initial.1.len(), 1);
    assert_eq!((initial.1[0].0, initial.1[0].1), (KV, 1));

    // The late commit extends the same borrow.
    assert_eq!(
        lender_fx.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(222),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );
    let batch_out = lender_fx
        .follow_outputs
        .drain(..)
        .next()
        .expect("FollowBatch output");
    match batch_out {
        Output::FollowBatch {
            peer,
            client,
            owner,
            blocks,
        } => {
            assert_eq!((peer, client, owner), (7, SERVING, OwnerId(1)));
            assert_eq!(blocks.len(), 1);
            assert_eq!((blocks[0].0, blocks[0].1), (KV, 0));
        }
        other => panic!("expected Output::FollowBatch, got {other:?}"),
    }

    // Lender lends -> emits Output::FollowEnded, borrow stays held until single release_borrows.
    assert_eq!(
        lender_fx.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    assert_eq!(
        lender_fx.follow_outputs.drain(..).next(),
        Some(Output::FollowEnded {
            peer: 7,
            client: SERVING,
            owner: OwnerId(1),
        })
    );
    assert!(lender_fx.pool.release_borrows(7, (SERVING, OwnerId(1))));
    assert!(!lender_fx.pool.release_borrows(7, (SERVING, OwnerId(1))));
    lender_fx.checked();

    // Receiver host pool: Request::Import(follow=true, remote) -> FollowRemote -> FollowBatch ->
    // StartTask -> Ended -> Followed(done=false) -> FollowEnded -> Followed(done=true) + StopFollowRemote.
    let mut recv_fx = Fixture::new();
    recv_fx.attach(2, DECODE);
    let follow_id = recv_fx.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender: Lender {
                endpoint: Some("prefill-host:9000".into()),
                session: SERVING,
                owner: OwnerId(1),
            },
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert!(matches!(
        recv_fx.follow_outputs.drain(..).next(),
        Some(Output::FollowRemote {
            queue,
            request,
            ..
        }) if queue == QUEUE && request == follow_id
    ));
    Machine::take(
        &mut recv_fx.pool,
        Input::FollowBatch {
            queue: QUEUE,
            request: follow_id,
            positions: vec![(KV, 0, 1)],
        },
    );
    recv_fx.carry_out();
    assert_eq!(drain_started(&mut recv_fx.pool), [(QUEUE, follow_id)]);
    recv_fx.pool.ended((QUEUE, follow_id), true);
    assert!(matches!(
        recv_fx.response(follow_id),
        Some(Completion::Followed { blocks, pages, done: false }) if blocks == vec![(KV, 0)] && pages.len() == 1
    ));
    Machine::take(
        &mut recv_fx.pool,
        Input::FollowEnded {
            queue: QUEUE,
            request: follow_id,
        },
    );
    recv_fx.carry_out();
    assert_eq!(
        recv_fx.response(follow_id),
        Some(Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        })
    );
    assert_eq!(
        recv_fx.follow_outputs.drain(..).next(),
        Some(Output::StopFollowRemote {
            queue: QUEUE,
            request: follow_id,
        })
    );
    recv_fx.checked();
}

#[test]
fn streaming_follow_open_ended_range_streams_initial_and_subsequent_commits_until_lend() {
    let mut fx = Fixture::built(PART, PART, 8, 2);
    fx.attach(1, PREFILL);
    fx.attach(2, DECODE);
    assert!(matches!(
        fx.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 3)])],
        }),
        Some(Completion::Place { .. })
    ));
    // Predecessor already committed block 0 before config-switch pre-copy starts.
    assert_eq!(
        fx.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(231),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );

    // Open-ended follow `(KV, 0, u32::MAX)` must run in O(|committed|), copy initial block 0
    // with `done: false`, stay open for subsequent commit 1, and close only on `Lend`.
    let follow_id = fx.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, u32::MAX)],
            lender: Lender {
                endpoint: None,
                session: SERVING,
                owner: OwnerId(1),
            },
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fx.pool), [(QUEUE, follow_id)]);
    // The third block becomes readable while the first batch is still in flight.
    // Completing that batch must wake the subscription even though the middle
    // position is still private and no further source request has arrived.
    assert_eq!(
        fx.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 2,
            key: key(233),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );
    fx.pool.ended((QUEUE, follow_id), true);
    // Completing the first transfer can ask the allocator for the next block.
    fx.checked();
    assert!(matches!(
        fx.response(follow_id),
        Some(Completion::Followed { blocks, pages, done: false })
            if blocks == vec![(KV, 0)] && pages.len() == 1
    ));

    assert_eq!(drain_started(&mut fx.pool), [(QUEUE, follow_id)]);
    fx.pool.ended((QUEUE, follow_id), true);
    assert!(matches!(
        fx.response(follow_id),
        Some(Completion::Followed { blocks, pages, done: false })
            if blocks == vec![(KV, 2)] && pages.len() == 1
    ));

    // Predecessor commits block 1 after initial precopy caught up.
    assert_eq!(
        fx.ask(Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            key: key(232),
            tokens: 16,
            after: Vec::new(),
        }),
        Some(Completion::Committed)
    );
    assert_eq!(drain_started(&mut fx.pool), [(QUEUE, follow_id)]);
    fx.pool.ended((QUEUE, follow_id), true);
    assert!(matches!(
        fx.response(follow_id),
        Some(Completion::Followed { blocks, pages, done: false })
            if blocks == vec![(KV, 1)] && pages.len() == 1
    ));

    // Only `Lend` closes the open-ended follow with `done: true`.
    assert_eq!(
        fx.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    assert_eq!(
        fx.response(follow_id),
        Some(Completion::Followed {
            blocks: Vec::new(),
            pages: Vec::new(),
            done: true,
        })
    );
    fx.checked();
}

/// The lender's session of [`followed_across_block_sizes`].
const LENDING: u32 = 2;
/// The following session of [`followed_across_block_sizes`].
const FOLLOWING: u32 = 3;

/// A fixture with two more sessions over the serving session's KV arena, whose KV blocks cover
/// `lent` request positions in the lending session ([`LENDING`]) and `followed` in the following
/// one ([`FOLLOWING`]); both state the same tensors and encoding, so a copy between them moves
/// bytes as they lie. The lending session's owner 1 holds `blocks` KV blocks its steps wrote,
/// none committed (none at all for zero), and the following session's owner 5 is attached.
/// Returns the KV pages of owner 1's blocks, by block position.
fn followed_across_block_sizes(lent: u32, followed: u32, blocks: u32) -> (Fixture, Vec<u32>) {
    let mut fixture = Fixture::built(PART, PART, 8, 2);
    let sized = |positions| {
        let (mut classes, trajectory) = classes();
        classes[usize::from(KV)].context = Some(Context::Appended { positions });
        (classes, trajectory)
    };
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    // The lender's group addresses the prefill memory and its slot rows, the follower's the
    // decode memory and its rows.
    for (session, positions, (memory, rows), owner) in
        [(LENDING, lent, (0, 1), 1), (FOLLOWING, followed, (1, 2), 5)]
    {
        fixture.pool.open(
            session,
            u64::from(session),
            false,
            sized(positions),
            vec![(GroupId(0), group(memory, rows, regions.clone(), PART))],
        );
        let id = fixture.submit(
            (session, 0),
            Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            },
        );
        assert!(matches!(
            fixture.response(id),
            Some(Completion::Attached { .. })
        ));
    }

    if blocks == 0 {
        return (fixture, Vec::new());
    }
    let stamp = fixture.pool.group_completed(LENDING, GroupId(0)).unwrap() + 1;
    let id = fixture.submit(
        (LENDING, 0),
        Request::Grow {
            group: GroupId(0),
            stamp,
            // A `Grow` states the request positions the context reaches.
            items: vec![(OwnerId(1), vec![(KV, blocks * lent)])],
        },
    );
    let pages = match fixture.response(id) {
        Some(Completion::Place { blocks: placed, .. }) => {
            let mut by_position: Vec<(u32, u32)> = placed
                .iter()
                .map(|block| (block.1, unit_of(&block.2[0])))
                .collect();
            by_position.sort_unstable();
            by_position.into_iter().map(|(_, unit)| unit).collect()
        }
        other => panic!("grow responded {other:?}"),
    };
    fixture.pool.advance(LENDING, GroupId(0), stamp);
    fixture.checked();
    (fixture, pages)
}

/// The lending session's owner 1 commits its KV block at `at`.
fn commit_lent(fixture: &mut Fixture, at: u32) {
    let id = fixture.submit(
        (LENDING, 0),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at,
            key: key(200 + u8::try_from(at).unwrap()),
            tokens: 64,
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(id), Some(Completion::Committed));
}

/// The following session's owner 5 follows the lending session's owner 1 over its KV blocks
/// `0 .. count`, as its own table numbers them.
fn follow_lent(fixture: &mut Fixture, count: u32) -> RequestId {
    fixture.submit(
        (FOLLOWING, 0),
        Request::Import {
            owner: OwnerId(5),
            tables: vec![(KV, 0, count)],
            lender: lender(LENDING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    )
}

/// Per page of the follow batch `task` copies, the position it writes in the following owner's
/// table and the lent blocks it reads, each as its position in the lender's table and its KV
/// page.
fn followed_reads(fixture: &Fixture, task: RequestId) -> Vec<(u32, Vec<(u32, u32)>)> {
    let work = fixture
        .pool
        .import_work(((FOLLOWING, 0), task))
        .expect("a follow batch runs");
    assert!(work.follow);
    work.pages
        .iter()
        .map(|(class, at, _, reads)| {
            assert_eq!(*class, KV);
            let read = reads
                .iter()
                .map(|(position, pages)| {
                    assert_eq!(pages.len(), 1, "a KV block is one page");
                    (*position, u32::try_from(pages[0].1 / PAGE).unwrap())
                })
                .collect();
            (*at, read)
        })
        .collect()
}

/// A follower whose blocks are half the size of the lender's (the lender's blocks covering 64
/// request positions, the follower's 32) copies each committed lent block into the two blocks
/// that hold its positions: the lent block at position 0 fills the follower's blocks 0 and 1, the
/// one at position 1 its blocks 2 and 3, and no follower block reads a lent block that holds none
/// of its positions.
#[test]
fn a_follow_into_smaller_blocks_fills_both_halves_of_each_committed_lent_block() {
    let (mut fixture, lent) = followed_across_block_sizes(64, 32, 2);
    let task = follow_lent(&mut fixture, 4);
    assert!(drain_started(&mut fixture.pool).is_empty());

    commit_lent(&mut fixture, 0);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(
        followed_reads(&fixture, task),
        [(0, vec![(0, lent[0])]), (1, vec![(0, lent[0])])]
    );
    fixture.pool.ended(((FOLLOWING, 0), task), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(task),
        Some(Completion::Followed { blocks, done: false, .. })
            if blocks == vec![(KV, 0), (KV, 1)]
    ));

    commit_lent(&mut fixture, 1);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(
        followed_reads(&fixture, task),
        [(2, vec![(1, lent[1])]), (3, vec![(1, lent[1])])]
    );
    fixture.pool.ended(((FOLLOWING, 0), task), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(task),
        Some(Completion::Followed { blocks, done: true, .. })
            if blocks == vec![(KV, 2), (KV, 3)]
    ));
}

/// A follower whose blocks are twice the size of the lender's (the lender's blocks covering 32
/// request positions, the follower's 64) copies a block of its own only once both lent blocks
/// that hold its positions are committed, and its copy reads both in position order: one
/// committed lent block starts nothing.
#[test]
fn a_follow_into_larger_blocks_waits_for_every_lent_block_a_block_of_its_own_reads() {
    let (mut fixture, lent) = followed_across_block_sizes(32, 64, 4);
    let task = follow_lent(&mut fixture, 2);
    assert!(drain_started(&mut fixture.pool).is_empty());

    commit_lent(&mut fixture, 0);
    assert!(drain_started(&mut fixture.pool).is_empty());
    commit_lent(&mut fixture, 1);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(
        followed_reads(&fixture, task),
        [(0, vec![(0, lent[0]), (1, lent[1])])]
    );
    fixture.pool.ended(((FOLLOWING, 0), task), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(task),
        Some(Completion::Followed { blocks, done: false, .. }) if blocks == vec![(KV, 0)]
    ));

    commit_lent(&mut fixture, 2);
    assert!(drain_started(&mut fixture.pool).is_empty());
    commit_lent(&mut fixture, 3);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(
        followed_reads(&fixture, task),
        [(1, vec![(2, lent[2]), (3, lent[3])])]
    );
}

/// The following session's owner 5 follows owner 1 of the session of the same number at another
/// host over its KV blocks `0 .. count`, as its own table numbers them.
fn follow_remote(fixture: &mut Fixture, count: u32) -> RequestId {
    let task = fixture.submit(
        (FOLLOWING, 0),
        Request::Import {
            owner: OwnerId(5),
            tables: vec![(KV, 0, count)],
            lender: Lender {
                endpoint: Some("prefill-host:9000".into()),
                session: LENDING,
                owner: OwnerId(1),
            },
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    fixture.follow_outputs.clear();
    task
}

/// The lender of another host announces its committed KV blocks `positions` to follow `task`,
/// each covering `lent` request positions.
fn announce(fixture: &mut Fixture, task: RequestId, positions: &[u32], lent: u32) {
    crate::machine::Machine::take(
        &mut fixture.pool,
        PoolInput::FollowBatch {
            queue: (FOLLOWING, 0),
            request: task,
            positions: positions.iter().map(|&at| (KV, at, lent)).collect(),
        },
    );
    fixture.checked();
}

/// The positions of the following owner's table that the follow batch `task` writes.
fn followed_positions(fixture: &Fixture, task: RequestId) -> Vec<u32> {
    let work = fixture
        .pool
        .import_work(((FOLLOWING, 0), task))
        .expect("a follow batch runs");
    assert!(work.follow);
    work.pages.iter().map(|page| page.1).collect()
}

/// A follow from a lender of another host whose blocks are twice the follower's (64 request
/// positions to the follower's 32) copies, for each announced lent block, the two blocks of its
/// own that hold the block's positions.
#[test]
fn a_cross_host_follow_into_smaller_blocks_fills_both_halves_of_each_announced_block() {
    let (mut fixture, _) = followed_across_block_sizes(64, 32, 0);
    let task = follow_remote(&mut fixture, 4);

    announce(&mut fixture, task, &[0], 64);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(followed_positions(&fixture, task), [0, 1]);
    fixture.pool.ended(((FOLLOWING, 0), task), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(task),
        Some(Completion::Followed { blocks, done: false, .. })
            if blocks == vec![(KV, 0), (KV, 1)]
    ));

    announce(&mut fixture, task, &[1], 64);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(followed_positions(&fixture, task), [2, 3]);
}

/// A follow from a lender of another host whose blocks are half the follower's (32 request
/// positions to the follower's 64) copies a block of its own only once both lent blocks that
/// hold its positions are announced, in whichever batches they arrive.
#[test]
fn a_cross_host_follow_into_larger_blocks_waits_for_every_lent_block_a_block_of_its_own_reads() {
    let (mut fixture, _) = followed_across_block_sizes(32, 64, 0);
    let task = follow_remote(&mut fixture, 2);

    announce(&mut fixture, task, &[0], 32);
    assert!(drain_started(&mut fixture.pool).is_empty());
    announce(&mut fixture, task, &[1, 2], 32);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(followed_positions(&fixture, task), [0]);
    fixture.pool.ended(((FOLLOWING, 0), task), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(task),
        Some(Completion::Followed { blocks, done: false, .. }) if blocks == vec![(KV, 0)]
    ));

    // The lent block at position 2 was announced with position 1 and is still read by the
    // follower's block 1, which position 3 completes.
    announce(&mut fixture, task, &[3], 32);
    assert_eq!(drain_started(&mut fixture.pool), [((FOLLOWING, 0), task)]);
    assert_eq!(followed_positions(&fixture, task), [1]);
}

/// Zero-page same-host `Request::Import { tables: [], follow: false }` (for example after
/// streaming follow already copied every block of a block-aligned prompt) must immediately return
/// the standing lend (`give_back`), emit `Completion::Returned` to the lender, and reclaim the
/// lender owner even with an infinite lease (`u64::MAX`).
#[test]
fn zero_page_same_host_import_immediately_returns_standing_lend() {
    let mut fx = Fixture::new();
    fx.attach(1, PREFILL);
    fx.attach(2, DECODE);
    assert!(matches!(
        fx.ask(Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        }),
        Some(Completion::Place { .. })
    ));
    for (at, k) in [(0, 241), (1, 242)] {
        assert_eq!(
            fx.ask(Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at,
                key: key(k),
                tokens: 16,
                after: Vec::new(),
            }),
            Some(Completion::Committed)
        );
    }
    let follow_id = fx.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fx.pool), [(QUEUE, follow_id)]);
    fx.pool.ended((QUEUE, follow_id), true);
    assert!(matches!(
        fx.response(follow_id),
        Some(Completion::Followed { blocks, done: true, .. }) if blocks == vec![(KV, 0), (KV, 1)]
    ));

    // Prefill lends with infinite lease (`u64::MAX`).
    assert_eq!(
        fx.ask(Request::Lend {
            owner: OwnerId(1),
            lease: u64::MAX,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );

    // Zero-page final import must return `Imported { pages: [] }` and release the standing lend
    // immediately (`Completion::Returned { owner: OwnerId(1) }`).
    let final_id = fx.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: Vec::new(),
            lender: lender(SERVING, 1),
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert!(drain_started(&mut fx.pool).is_empty());
    let mut saw_returned = false;
    let mut saw_imported = false;
    while let Some((_, id, comp)) = fx.pool.next_completion() {
        match (id, comp) {
            (RequestId(0), Completion::Returned { owner: OwnerId(1) }) => {
                saw_returned = true;
            }
            (id, Completion::Imported { pages }) if id == final_id && pages.is_empty() => {
                saw_imported = true;
            }
            other => panic!("unexpected completion: {other:?}"),
        }
    }
    assert!(
        saw_returned,
        "zero-page same-host Import must immediately give_back the standing lend"
    );
    assert!(saw_imported, "zero-page same-host Import must succeed");
    assert!(
        !fx.pool.give_back(SERVING, OwnerId(1)),
        "standing lend must already be cleared after zero-page Import"
    );
    fx.checked();
}

/// Zero-page cross-host `Request::Import { tables: [], follow: false }` must emit a remote
/// `ImportWork` task (with `pages: []`, `lent: true`, `follow: false`), keep `pool.tasks()` active
/// until the remote return finishes, and complete with `Completion::Imported { pages: [] }`.
#[test]
fn zero_page_cross_host_import_emits_return_task_and_completes_cleanly() {
    let mut fx = Fixture::new();
    fx.attach(2, DECODE);
    let final_id = fx.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: Vec::new(),
            lender: Lender {
                endpoint: Some("10.0.0.9:9000".to_owned()),
                session: 42,
                owner: OwnerId(7),
            },
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fx.pool), [(QUEUE, final_id)]);
    assert!(
        fx.pool.tasks(&[]),
        "in-flight zero-page cross-host lend return must block quiescence until ended"
    );
    let work = fx
        .pool
        .import_work((QUEUE, final_id))
        .expect("import_work must exist for zero-page remote return");
    assert!(!work.follow);
    assert!(work.lent);
    assert!(work.pages.is_empty());
    assert_eq!(work.lender.endpoint.as_deref(), Some("10.0.0.9:9000"));
    assert_eq!(work.lender.session, 42);
    assert_eq!(work.lender.owner, OwnerId(7));

    fx.pool.ended((QUEUE, final_id), true);
    assert_eq!(
        fx.response(final_id),
        Some(Completion::Imported { pages: Vec::new() })
    );
    assert!(
        !fx.pool.tasks(&[]),
        "pool must be quiescent once zero-page remote return ends"
    );
    fx.checked();
}

/// Regression for Defect 4a (`a side of the handoff placed no unit`): when a streaming follow
/// holder (`follow: true`) or regular import (`follow: false`) is detached while its paged
/// destination blocks are still waiting on the allocator (`paging.placing` with
/// `Continuation::Task`), `BufferPool::placed` must settle the orphaned import cleanly instead of
/// pushing it to `outbox.started` with a missing owner (which previously fabricated an empty
/// destination memory in `import_work`), must release all placed pages without leaking blocks or
/// tasks, and must emit terminal `Completion::Followed { done: true }` for `follow: true`.
#[test]
fn detached_owner_during_paged_import_placing_settles_without_starting() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    for follow in [true, false] {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
            std::collections::BTreeMap::new();
        let mut seq = 0u64;

        let open_replica =
            |pool: &mut BufferPool,
             free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
             client: ClientId|
             -> u8 {
                let open = Open {
                    oldest: VERSIONS.oldest(),
                    newest: Some(VERSIONS.newest()),
                    epoch: u64::from(client),
                    trial: false,
                    regions: vec![
                        OpenRegion {
                            name: format!("kv-rw-{client}"),
                            tier: Medium::Device,
                            space: format!("dev-{client}"),
                            unit_bytes: PAGE,
                            part_bytes: PAGE,
                            reserved: 0,
                            units: 8,
                            limit: 8,
                            segments: Vec::new(),
                            memory: String::new(),
                        },
                        OpenRegion {
                            name: format!("slots-{client}"),
                            tier: Medium::Device,
                            space: format!("slot-{client}"),
                            unit_bytes: 8,
                            part_bytes: 8,
                            reserved: 1,
                            units: 8,
                            limit: 9,
                            segments: Vec::new(),
                            memory: String::new(),
                        },
                    ],
                    classes: vec![Class {
                        units: 1,
                        host: None,
                        tensors: [3u8; 32],
                        encoding: [if client == 1 { 1u8 } else { 2u8 }; 32],
                        context: Some(Context::Appended { positions: 64 }),
                        pages: vec![(PAGE, PAGE)],
                    }],
                    trajectory: 0,
                    groups: vec![crate::storage::Group {
                        id: GroupId(0),
                        memory: format!("gpu-{client}"),
                        slots: 1,
                        regions: vec![vec![0]],
                        receives: Vec::new(),
                        parts: vec![vec![("host".to_owned(), 0)]],
                    }],
                    schedulers: vec![vec![GroupId(0)]],
                };
                let nums = pool.admit(client, &open).expect("admit replica");
                let rw = nums[0].0;
                free.insert(u32::from(rw), (1..=7u64).map(|p| p * PAGE).collect());
                rw
            };

        let answer_all = |pool: &mut BufferPool,
                          free: &mut std::collections::BTreeMap<
            u32,
            std::collections::BTreeSet<u64>,
        >| {
            while let Some(out) = pool.next_asked() {
                match out {
                    PoolOutput::Allocate(q) => {
                        let arena = q.demands()[0].1.arena;
                        let set = free.entry(arena).or_default();
                        let ans: Vec<Option<u64>> =
                            q.demands().iter().map(|_| set.pop_first()).collect();
                        crate::machine::Machine::take(pool, q.answer(ans));
                    }
                    PoolOutput::Migrate(q) => {
                        crate::machine::Machine::take(pool, q.answer(Vec::new()));
                    }
                    PoolOutput::Freed { pages, .. } => {
                        for page in pages {
                            free.entry(page.arena).or_default().insert(page.offset);
                        }
                    }
                    _ => {}
                }
            }
        };

        let _p_rw = open_replica(&mut pool, &mut free, 1);
        let d_rw = u32::from(open_replica(&mut pool, &mut free, 2));
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);

        // Session 1 attaches owner 1, grows block 0, commits it (and lends for follow=false).
        seq += 1;
        pool.take(
            q1,
            RequestId(seq),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        seq += 1;
        pool.take(
            q1,
            RequestId(seq),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 64)])],
            },
        );
        answer_all(&mut pool, &mut free);
        seq += 1;
        pool.take(
            q1,
            RequestId(seq),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: key(201),
                tokens: 64,
                after: Vec::new(),
            },
        );
        if !follow {
            seq += 1;
            pool.take(
                q1,
                RequestId(seq),
                Request::Lend {
                    owner: OwnerId(1),
                    lease: 10_000,
                    after: Vec::new(),
                },
            );
        }
        answer_all(&mut pool, &mut free);
        while pool.next_completion().is_some() {}

        // Session 2 attaches owner 2 and submits paged Import (paused before allocator replies).
        seq += 1;
        pool.take(
            q2,
            RequestId(seq),
            Request::Attach {
                owner: OwnerId(2),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        let free_before = free[&d_rw].len();

        seq += 1;
        let import_id = RequestId(seq);
        pool.take(
            q2,
            import_id,
            Request::Import {
                owner: OwnerId(2),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                follow,
                transport: TransportCode(0),
                trace: 99,
            },
        );
        assert!(
            drain_started(&mut pool).is_empty(),
            "paged import must wait for allocator placement before starting"
        );
        let mut pending_alloc = None;
        while let Some(out) = pool.next_asked() {
            if let PoolOutput::Allocate(q) = out {
                pending_alloc = Some(q);
            }
        }
        let alloc_question =
            pending_alloc.expect("paged import must ask allocator for destination page");

        // Detach owner 2 BEFORE the allocator replies to `alloc_question`.
        seq += 1;
        let detach_id = RequestId(seq);
        pool.take(
            q2,
            detach_id,
            Request::Detach {
                owner: OwnerId(2),
                after: Vec::new(),
            },
        );
        let mut saw_detach_done = false;
        while let Some((q, id, c)) = pool.next_completion() {
            if q == q2 && id == detach_id && c == Completion::Done {
                saw_detach_done = true;
            }
        }
        assert!(saw_detach_done, "Detach of owner 2 must complete Done");
        assert!(
            pool.is_orphaned_import((q2, import_id)),
            "detached import owner must be classified as orphaned"
        );
        assert!(
            pool.import_work((q2, import_id)).is_none(),
            "import_work must never return empty destination memory for a detached owner"
        );

        // Allocator now answers Place for the detached owner's paged import.
        let page_offset = free.get_mut(&d_rw).unwrap().pop_first().unwrap();
        crate::machine::Machine::take(&mut pool, alloc_question.answer(vec![Some(page_offset)]));
        answer_all(&mut pool, &mut free);

        assert!(
            drain_started(&mut pool).is_empty(),
            "orphaned paged import (follow={follow}) must never enter outbox.started"
        );
        assert!(
            pool.next_stopped().is_none(),
            "orphaned paged import (follow={follow}) detached during placing must not emit StopTask"
        );
        assert!(
            pool.next_span().is_none(),
            "orphaned paged import must not open a dangling trace span"
        );
        assert!(
            !pool.tasks(&[]),
            "orphaned paged import (follow={follow}) must settle cleanly without leaking tasks"
        );
        assert_eq!(
            free[&d_rw].len(),
            free_before,
            "placed destination page must be freed back to the ledger (follow={follow})"
        );

        let mut completions = Vec::new();
        while let Some((q, id, c)) = pool.next_completion() {
            if q == q2 && id == import_id {
                completions.push(c);
            }
        }
        if follow {
            assert_eq!(
                completions,
                vec![Completion::Followed {
                    blocks: Vec::new(),
                    pages: Vec::new(),
                    done: true,
                }],
                "orphaned streaming follow must emit terminal Followed(done=true)"
            );
        } else {
            assert!(
                completions.is_empty(),
                "orphaned non-follow import after Detach emits no late Imported completion"
            );
        }
        assert!(pool.check().is_ok());
    }
}

/// Regression for the permanent switchover boundary leak (`r0` rollback after `dp8` stall): when a
/// session closes while its paged `Request::Import` is still waiting on the allocator in
/// `paging.placing` (`Continuation::Task`, never pushed to `outbox.started`), `close_inner` must
/// settle the unstarted task before `close_ledgers` drops its `placing` entry — even if `tick()`
/// already transitioned the task's copies to `Deadline::Passed`. Otherwise the task stays in
/// `workload.copies` forever, pins its retired destination blocks forever, and keeps
/// `BufferPool::tasks(&[]) == true` permanently.
#[test]
fn session_close_during_paged_import_placing_settles_without_leaking_copies() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    for follow in [true, false] {
        for deadline_passed in [false, true] {
            let mut pool = BufferPool::new((1_000_000, 1_000_000));
            let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
                std::collections::BTreeMap::new();
            let mut seq = 0u64;

            let open_replica =
                |pool: &mut BufferPool,
                 free: &mut std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>>,
                 client: ClientId|
                 -> u8 {
                    let open = Open {
                        oldest: VERSIONS.oldest(),
                        newest: Some(VERSIONS.newest()),
                        epoch: u64::from(client),
                        trial: false,
                        regions: vec![
                            OpenRegion {
                                name: format!("kv-rw-{client}"),
                                tier: Medium::Device,
                                space: format!("dev-{client}"),
                                unit_bytes: PAGE,
                                part_bytes: PAGE,
                                reserved: 0,
                                units: 8,
                                limit: 8,
                                segments: Vec::new(),
                                memory: String::new(),
                            },
                            OpenRegion {
                                name: format!("slots-{client}"),
                                tier: Medium::Device,
                                space: format!("slot-{client}"),
                                unit_bytes: 8,
                                part_bytes: 8,
                                reserved: 1,
                                units: 8,
                                limit: 9,
                                segments: Vec::new(),
                                memory: String::new(),
                            },
                        ],
                        classes: vec![Class {
                            units: 1,
                            host: None,
                            tensors: [3u8; 32],
                            encoding: [if client == 1 { 1u8 } else { 2u8 }; 32],
                            context: Some(Context::Appended { positions: 64 }),
                            pages: vec![(PAGE, PAGE)],
                        }],
                        trajectory: 0,
                        groups: vec![crate::storage::Group {
                            id: GroupId(0),
                            memory: format!("gpu-{client}"),
                            slots: 1,
                            regions: vec![vec![0]],
                            receives: Vec::new(),
                            parts: vec![vec![("host".to_owned(), 0)]],
                        }],
                        schedulers: vec![vec![GroupId(0)]],
                    };
                    let nums = pool.admit(client, &open).expect("admit replica");
                    let rw = nums[0].0;
                    free.insert(u32::from(rw), (1..=7u64).map(|p| p * PAGE).collect());
                    rw
                };

            let answer_all = |pool: &mut BufferPool,
                              free: &mut std::collections::BTreeMap<
                u32,
                std::collections::BTreeSet<u64>,
            >| {
                while let Some(out) = pool.next_asked() {
                    match out {
                        PoolOutput::Allocate(q) => {
                            let arena = q.demands()[0].1.arena;
                            let set = free.entry(arena).or_default();
                            let ans: Vec<Option<u64>> =
                                q.demands().iter().map(|_| set.pop_first()).collect();
                            crate::machine::Machine::take(pool, q.answer(ans));
                        }
                        PoolOutput::Migrate(q) => {
                            crate::machine::Machine::take(pool, q.answer(Vec::new()));
                        }
                        PoolOutput::Freed { pages, .. } => {
                            for page in pages {
                                free.entry(page.arena).or_default().insert(page.offset);
                            }
                        }
                        _ => {}
                    }
                }
            };

            let _p_rw = open_replica(&mut pool, &mut free, 1);
            let _d_rw = open_replica(&mut pool, &mut free, 2);
            let q1 = (1u32, 0u16);
            let q2 = (2u32, 0u16);

            seq += 1;
            pool.take(
                q1,
                RequestId(seq),
                Request::Attach {
                    owner: OwnerId(1),
                    group: GroupId(0),
                },
            );
            seq += 1;
            pool.take(
                q1,
                RequestId(seq),
                Request::Grow {
                    group: GroupId(0),
                    stamp: 1,
                    items: vec![(OwnerId(1), vec![(0, 64)])],
                },
            );
            answer_all(&mut pool, &mut free);
            seq += 1;
            pool.take(
                q1,
                RequestId(seq),
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: key(202),
                    tokens: 64,
                    after: Vec::new(),
                },
            );
            if !follow {
                seq += 1;
                pool.take(
                    q1,
                    RequestId(seq),
                    Request::Lend {
                        owner: OwnerId(1),
                        lease: 10_000_000,
                        after: Vec::new(),
                    },
                );
            }
            answer_all(&mut pool, &mut free);
            while pool.next_completion().is_some() {}

            seq += 1;
            pool.take(
                q2,
                RequestId(seq),
                Request::Attach {
                    owner: OwnerId(2),
                    group: GroupId(0),
                },
            );
            while pool.next_completion().is_some() {}

            // Submit paged Import on session 2 and intentionally leave its Allocate upcall
            // unanswered, simulating a stalled importing worker.
            seq += 1;
            let import_id = RequestId(seq);
            pool.take(
                q2,
                import_id,
                Request::Import {
                    owner: OwnerId(2),
                    tables: vec![(0, 0, 1)],
                    lender: Lender {
                        endpoint: None,
                        session: 1,
                        owner: OwnerId(1),
                    },
                    follow,
                    transport: TransportCode(0),
                    trace: 101,
                },
            );
            assert!(
                drain_started(&mut pool).is_empty(),
                "paged import must wait for allocator placement before starting"
            );
            let mut saw_alloc = false;
            while let Some(out) = pool.next_asked() {
                if matches!(out, PoolOutput::Allocate(_)) {
                    saw_alloc = true;
                }
            }
            assert!(saw_alloc, "paged import must emit an Allocate question");

            if deadline_passed {
                assert!(
                    pool.tick(2_000_000),
                    "tick past transfer deadline must pass the pending import's deadline"
                );
                while pool.next_stopped().is_some() {}
            }

            // Close session 2 (matching Deployment::close's `Close { client, budget: 0 }`) and
            // drain bounded maintenance.
            pool.end_budgeted(2, 0);
            while pool.has_pending_maintenance() {
                pool.step_maintenance(usize::MAX);
            }

            assert!(
                drain_started(&mut pool).is_empty(),
                "unstarted paged import must never enter outbox.started on close \
                 (follow={follow}, deadline_passed={deadline_passed})"
            );
            assert!(
                pool.next_stopped().is_none(),
                "unstarted paged import must not emit StopTask on close \
                 (follow={follow}, deadline_passed={deadline_passed})"
            );
            assert!(
                pool.next_span().is_none(),
                "unstarted paged import must not emit a span event on close \
                 (follow={follow}, deadline_passed={deadline_passed})"
            );
            assert!(
                !pool.tasks(&[]),
                "closed session's unstarted paged import must not keep pool.tasks() true \
                 (follow={follow}, deadline_passed={deadline_passed})"
            );
            let listing = pool.listing("test");
            assert!(
                listing.copies.is_empty(),
                "closed session must leave zero copies in flight \
                 (follow={follow}, deadline_passed={deadline_passed}): {:?}",
                listing.copies
            );
            assert!(
                !listing.blocks.iter().any(|b| b.region == "kv-rw-2"),
                "closed session's paged destination region must retain zero retired blocks \
                 (follow={follow}, deadline_passed={deadline_passed}): {:?}",
                listing.blocks
            );
            assert!(pool.check().is_ok());
        }
    }
}

/// A lent owner's swap to host memory: the swap responds with the copies its group's workers
/// run, from each device page into a host block of the class's host region; once they landed,
/// the owner's positions name the host blocks, its private device pages return to the arena, and
/// a shared block's device copy stays cached for others. An import of the lend then reads the
/// host blocks, and the lend's end gives the private host block back while the session's host
/// copy of the shared block stays until the host region is detached.
#[test]
fn a_swapped_lend_is_imported_from_host_memory() {
    let mut fixture = Fixture::with_host_units(4);
    let device = fixture.free(UNITS);
    let host = fixture.free(HOST);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));

    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    let Some(Completion::Copy {
        group,
        keys,
        from,
        to,
        encodings,
        parts,
    }) = fixture.response(swap)
    else {
        panic!("a swap with blocks on a device copies them");
    };
    assert_eq!(group, PREFILL);
    assert!(keys.is_empty());
    assert_eq!(from, [page(lent[0]), page(lent[1])]);
    assert_eq!(to.len(), 2);
    assert!(
        to.iter()
            .all(|place| place.arena == u32::from(HOST) && place.bytes == 64)
    );
    assert_eq!(encodings, None);
    assert_eq!(parts, [1, 1], "each copy writes the group's one host part");
    assert_eq!(fixture.free(HOST), host - 2);

    // The lend's pages change when the copies land: no import reads it meanwhile.
    fixture.attach(2, DECODE);
    let early = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(
        fixture.response(early),
        Some(Completion::Refused { cause: Cause::Copy })
    );

    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    assert_eq!(
        fixture.free(UNITS),
        device - 1,
        "the private page returns, the shared one stays cached"
    );

    // The import reads the host blocks the copies wrote.
    let id = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    let work = fixture.pool.import_work((QUEUE, id)).unwrap();
    let host_name = fixture.pool.region_name(HOST).to_owned();
    let read: Vec<Vec<(String, u64, u64)>> = work
        .pages
        .iter()
        .flat_map(|(.., read)| read.iter().map(|(_, pages)| pages.clone()))
        .collect();
    let mut wrote: Vec<(String, u64, u64)> = to
        .iter()
        .map(|place| (host_name.clone(), place.offset, place.bytes))
        .collect();
    wrote.sort();
    let mut named: Vec<(String, u64, u64)> = read.into_iter().flatten().collect();
    named.sort();
    assert_eq!(named, wrote);

    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.pool.ended((QUEUE, id), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Imported { .. })
    ));
    assert_eq!(
        fixture.free(HOST),
        host - 1,
        "the session keeps its host copy of the shared block"
    );

    // Detaching the host region, which no class binds any more, retires it: the host copy no
    // owner pins leaves with it, so no unit of the region stays held.
    let (retired, unnamed) = fixture.pool.detach_host(SERVING, HOST);
    fixture.checked();
    assert!(unnamed);
    assert!(
        retired,
        "the host copy no owner pins leaves with the region"
    );
}

/// An image of a format before the one that states a swap's copies is not written while the
/// copies run: the snapshot of the pool states them only in the newest format. Once the copies
/// landed, the positions name their host blocks, which every format states.
#[test]
fn a_swap_whose_copies_run_is_stated_in_the_newest_image_format_alone() {
    let mut fixture = Fixture::with_host_units(4);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));

    let formats = crate::buffer_pool::FORMATS;
    let running = fixture.pool.snapshot().unwrap();
    assert!(running.clone().express(formats.newest()).is_ok());
    let refused = running
        .clone()
        .express(crate::buffer_pool::image::SWAP_COPIES - 1)
        .expect_err("an older format states no swap copy");
    assert!(refused.contains("swap to host memory"), "{refused}");
    // The newest format's image of the running swap restores a pool that holds the copies.
    let (restored, _) = crate::buffer_pool::BufferPool::resume(running.clone()).unwrap();
    restored.check().unwrap();

    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    let landed = fixture.pool.snapshot().unwrap();
    for format in formats.oldest()..=formats.newest() {
        assert!(
            landed.clone().express(format).is_ok(),
            "format {format} states a landed swap"
        );
    }
}

/// The design model's tables name device blocks alone, and a lend holds by place the host blocks
/// a swap gave its owner: once a swap's copies landed, the pool states the swapped positions on
/// the owner's `lent` line, each with the host unit it names, and no longer on its `owner` line.
#[test]
fn a_swapped_lend_states_its_host_blocks_on_its_lent_line() {
    let mut fixture = Fixture::with_host_units(4);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));

    let mut names = crate::buffer_pool::model::SessionNames::default();
    names.update(&fixture.pool.open_sessions());
    let state = fixture.pool.replay_stated(&names, &[], 0);
    let owner = state
        .lines()
        .find(|line| line.starts_with("owner ") && line.contains(" live "))
        .expect("the lent owner is live");
    let name = owner.split(' ').nth(1).unwrap();
    assert!(
        !owner.contains(" p0=") && !owner.contains(" p1="),
        "{state}"
    );
    let lent = state
        .lines()
        .find(|line| line.starts_with(&format!("lent o={name}")))
        .expect("the owner's lend stands");
    for position in ["p0", "p1"] {
        let place = lent
            .split(' ')
            .find_map(|word| word.strip_prefix(&format!("{position}=")))
            .unwrap_or_else(|| panic!("{position} is stated on the lent line: {state}"));
        assert!(place.starts_with(&format!("{HOST}:")), "{state}");
    }
}

/// A lend that ends while its swap's copies run releases its owner, and with it the host blocks
/// the copies write: the pool's records agree with its holders at once, and once the copies land
/// the host blocks go with them, so the host region gets every unit back.
#[test]
fn a_lend_given_back_while_its_swap_runs_lets_the_host_blocks_go() {
    let mut fixture = Fixture::with_host_units(4);
    let host = fixture.free(HOST);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert!(fixture.free(HOST) < host);

    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();

    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    fixture.checked();
    assert_eq!(
        fixture.free(HOST),
        host,
        "the host blocks go with the copies"
    );
}

/// Two lent owners that share a cached block hold one host copy of it: the second swap mounts
/// the copy the first one made and copies nothing.
#[test]
fn swapped_lends_share_one_host_copy_of_a_shared_block() {
    let mut fixture = Fixture::with_host_units(4);
    let host = fixture.free(HOST);
    fixture.cached(1, 7);
    for owner in [2, 3] {
        fixture.attach(owner, PREFILL);
        assert!(matches!(
            fixture.pin(owner, 0, &[7]),
            Some(Completion::Pinned { .. })
        ));
        let lend = Request::Lend {
            owner: OwnerId(owner),
            lease: 1_000,
            after: Vec::new(),
        };
        assert_eq!(fixture.ask(lend), Some(Completion::Done));
    }

    let first = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(2),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(first),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(first, true), Some(Completion::Done));
    assert_eq!(fixture.free(HOST), host - 1);

    assert_eq!(
        fixture.ask(Request::SwapOut {
            owner: OwnerId(3),
            reservations: Vec::new(),
        }),
        Some(Completion::Done)
    );
    assert_eq!(
        fixture.free(HOST),
        host - 1,
        "the second swap mounts the first one's copy"
    );
}

/// A swap takes the host units of the reservation it names for its class, which a swap naming
/// none cannot take: with the region's one unit reserved, the unreserved swap is short of room
/// and the reserved one copies.
#[test]
fn a_swap_takes_the_units_of_the_reservation_it_names() {
    let mut fixture = Fixture::with_host_units(1);
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    assert!(matches!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned { .. })
    ));
    let lend = Request::Lend {
        owner: OwnerId(2),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let reservation = match fixture.pool.reserve_host(QUEUE.0, HOST, 1) {
        Ok(crate::buffer_pool::Reserved::Granted(number)) => number,
        other => panic!("the host region's unit is reservable, got {other:?}"),
    };

    assert!(matches!(
        fixture.ask(Request::SwapOut {
            owner: OwnerId(2),
            reservations: Vec::new(),
        }),
        Some(Completion::Shortage { .. })
    ));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(2),
            reservations: vec![(0, reservation)],
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    assert_eq!(fixture.free(HOST), 0);
    fixture.checked();
}

/// A swap names a lent owner nothing reads: an owner that is not lent is refused, as is a lend an
/// import reads; a host region short of room for every copy changes nothing.
#[test]
fn a_swap_is_refused_for_an_owner_that_is_not_lent_or_whose_lend_is_read() {
    let mut fixture = Fixture::with_host_units(1);
    let device = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    assert_eq!(
        fixture.ask(Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        }),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );

    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    // One host unit holds one of the two copies: the swap takes none.
    assert_eq!(
        fixture.ask(Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        }),
        Some(Completion::Shortage {
            owner: Some(OwnerId(1)),
            rollback_pages: Vec::new()
        })
    );
    assert_eq!(fixture.free(HOST), 1);
    assert_eq!(fixture.free(UNITS), device - 2);

    fixture.attach(2, DECODE);
    let id = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(
        fixture.ask(Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        }),
        Some(Completion::Refused { cause: Cause::Copy })
    );
}

/// A block in host memory is never taken in place: a take of a swapped lend takes nothing, and
/// the continuation imports the blocks from host memory instead.
#[test]
fn a_take_of_a_swapped_lend_takes_no_host_block() {
    let mut fixture = Fixture::with_host_units(4);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));

    fixture.attach(5, PREFILL);
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(5),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
        }),
        Some(Completion::Taken { blocks: Vec::new() })
    );
}

/// The importing epoch's session of [`swapped_lend_and_importer`] and its queue pair.
const IMPORTER: u32 = 2;
const IMPORTER_QUEUE: (u32, u16) = (IMPORTER, 0);

/// A fixture whose serving session lent owner 1 (a committed shared block at position 0 and a
/// private block at position 1) and swapped it to host memory as a whole, beside the session of
/// another epoch, [`IMPORTER`], with a KV arena of its own on the same device and owner 5
/// attached to import the lend. Returns the fixture and the host region's free units before the
/// swap.
fn swapped_lend_and_importer() -> (Fixture, u32) {
    let mut fixture = Fixture::with_host_units(4);
    let host = fixture.free(HOST);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    assert_eq!(
        fixture.free(HOST),
        host - 2,
        "both blocks lie in host memory"
    );

    fixture.pool.grant(8, 0, 1 << 20);
    let other = fixture.pool.open_region(
        "units of the importing epoch",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        IMPORTER,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, PART))],
    );
    fixture.arena(IMPORTER_QUEUE, other, 4);
    let attach = fixture.submit(
        IMPORTER_QUEUE,
        Request::Attach {
            owner: OwnerId(5),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach),
        Some(Completion::Attached { .. })
    ));
    (fixture, host)
}

/// The importer's request to import owner 1's lend of the serving session into its owner 5.
fn import_of_lend() -> Request {
    Request::Import {
        owner: OwnerId(5),
        tables: vec![(KV, 0, 2)],
        lender: lender(SERVING, 1),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    }
}

/// A lend that lies in host memory as a whole is transferred to the session that imports it: the
/// lender is told its lend ended, as by a return, and its session closes while the importer still
/// waits to import; the import then reads the transferred host blocks by the lender's name, and
/// the importer's return of the lend releases them.
#[test]
fn a_lend_in_host_memory_moves_to_its_importer_and_its_lender_closes() {
    let (mut fixture, host) = swapped_lend_and_importer();
    fixture.drain_completions();

    assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));
    fixture.checked();
    assert!(
        fixture.drain_completions().contains(&(
            QUEUE,
            RequestId(0),
            Completion::Returned { owner: OwnerId(1) }
        )),
        "the lender is told its lend ended"
    );
    assert!(
        !fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER),
        "a lend is transferred once"
    );
    // No connection returns or revokes the importing session's borrow: it ends with its
    // transfer alone.
    let holder = crate::buffer_pool::lends::TRANSFERRED | u64::from(IMPORTER);
    assert!(!fixture.pool.release_borrows(holder, (SERVING, OwnerId(1))));
    assert!(fixture.pool.borrower_gone(holder).is_empty());
    fixture.checked();

    // The lender's epoch ends: its session closes, and the host blocks stay held for the import.
    fixture.pool.end(SERVING);
    fixture.checked();
    assert_eq!(
        fixture.free(HOST),
        host - 2,
        "the transferred blocks stay held"
    );

    let id = fixture.submit(IMPORTER_QUEUE, import_of_lend());
    assert_eq!(drain_started(&mut fixture.pool), [(IMPORTER_QUEUE, id)]);
    let work = fixture.pool.import_work((IMPORTER_QUEUE, id)).unwrap();
    let host_name = fixture.pool.region_name(HOST).to_owned();
    assert_eq!(work.pages.len(), 2);
    assert!(
        work.pages.iter().all(|(.., reads)| !reads.is_empty()
            && reads
                .iter()
                .all(|(_, pages)| pages.iter().all(|(name, ..)| *name == host_name))),
        "the import reads the host blocks"
    );

    // The import ends and the importer returns the lend by the lender's name.
    fixture.pool.ended((IMPORTER_QUEUE, id), true);
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Imported { .. })
    ));
    assert!(fixture.pool.return_lend(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(
        fixture.free(HOST),
        host,
        "the transferred blocks are released"
    );
    assert!(!fixture.pool.return_lend(SERVING, OwnerId(1)));
}

/// The transferred blocks are the importing session's: they are released when it closes before
/// it imported them.
#[test]
fn a_transferred_lend_ends_with_its_importing_session() {
    let (mut fixture, host) = swapped_lend_and_importer();
    assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));
    fixture.pool.end(SERVING);
    fixture.checked();
    assert_eq!(fixture.free(HOST), host - 2);

    fixture.pool.end(IMPORTER);
    fixture.checked();
    assert_eq!(
        fixture.free(HOST),
        host,
        "the transferred blocks are released"
    );
}

/// Only a lend that lies in host memory as a whole, that nothing reads, is transferred, and only
/// to another open session; a refused transfer leaves the lend standing for its lender.
#[test]
fn a_lend_is_transferred_only_from_host_memory_to_another_open_session() {
    let mut fixture = Fixture::with_host_units(4);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert!(
        !fixture.pool.transfer_lend(SERVING, OwnerId(1), 9),
        "no session 9 is open"
    );
    assert!(
        !fixture.pool.transfer_lend(SERVING, OwnerId(1), SERVING),
        "a lend is not transferred to its own lender"
    );
    fixture.pool.open(
        IMPORTER,
        2,
        false,
        classes(),
        vec![(
            GroupId(0),
            group(
                0,
                2,
                vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]],
                PART,
            ),
        )],
    );
    assert!(
        !fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER),
        "a lend whose blocks lie on a device is not transferred"
    );
    fixture.checked();
    assert!(
        fixture.pool.give_back(SERVING, OwnerId(1)),
        "the lend still stands"
    );
}

/// A pool with a lend transferred to its importer is stated only by an image of this build's
/// newest format. An older format, which the build an update may roll back to reads, refuses the snapshot
/// and leaves it unchanged while the transfer stands; once the transfer ended, the older format
/// leaves the field out and the image restores.
#[test]
fn an_image_of_an_older_format_waits_for_the_transfers_to_end() {
    let (mut fixture, _) = swapped_lend_and_importer();
    assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));

    let mut older = fixture.pool.snapshot().unwrap();
    assert!(older.express(22).is_err());
    assert_eq!(
        older.transfers.as_ref().map(Vec::len),
        Some(1),
        "a refused snapshot is unchanged"
    );
    let mut newest = fixture.pool.snapshot().unwrap();
    assert!(newest.express(crate::buffer_pool::FORMATS.newest()).is_ok());
    let (restored, _) = BufferPool::resume(newest).unwrap();
    assert!(restored.check().is_ok());
    assert_eq!(
        restored.handoffs.transfers.len(),
        1,
        "the newest format states the transfer"
    );

    assert!(fixture.pool.return_lend(SERVING, OwnerId(1)));
    let mut older = fixture.pool.snapshot().unwrap();
    assert!(older.express(22).is_ok());
    assert!(
        older.transfers.is_none(),
        "an older format leaves the field out"
    );
    let (restored, _) = BufferPool::resume(older).unwrap();
    assert!(restored.check().is_ok());
}

/// Two replica sessions of one computation on the same GPU, each holding its KV blocks as pages of
/// a device arena of its own (sixteen pages): session 1, whose blocks cover `lent` positions
/// each, and session 2, whose blocks cover `own` positions each.
struct Replicas {
    pool: BufferPool,
    free: BTreeMap<u32, BTreeSet<u64>>,
    number: u64,
}

impl Replicas {
    fn new(lent: u32, own: u32) -> Self {
        use crate::storage::{Open, Region as OpenRegion, VERSIONS};

        let mut replicas = Self {
            pool: BufferPool::new((1_000_000, 1_000_000)),
            free: BTreeMap::new(),
            number: 0,
        };
        // Session 1's group spans two GPUs, session 2's the first of them: their memories share
        // a device, as two parallel configurations on the same GPUs do.
        for (client, positions, memory) in [(1u32, lent, "node/0,node/1"), (2, own, "node/0")] {
            let region = |name: String, unit_bytes: u64, reserved: u32, units: u32| OpenRegion {
                name,
                tier: Medium::Device,
                space: format!("space-{client}-{unit_bytes}"),
                unit_bytes,
                part_bytes: unit_bytes,
                reserved,
                units,
                limit: units + reserved,
                segments: Vec::new(),
                memory: String::new(),
            };
            let open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    region(format!("kv-{client}"), PAGE, 0, 16),
                    region(format!("slots-{client}"), 8, 1, 8),
                ],
                classes: vec![Class {
                    units: 1,
                    host: None,
                    tensors: [7; 32],
                    encoding: [client as u8; 32],
                    context: Some(Context::Appended { positions }),
                    pages: vec![(PAGE, PAGE)],
                }],
                trajectory: 0,
                groups: vec![crate::storage::Group {
                    id: GroupId(0),
                    memory: memory.to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: Vec::new(),
                }],
                schedulers: vec![vec![GroupId(0)]],
            };
            let numbers = replicas
                .pool
                .admit(client, &open)
                .expect("the replica opens");
            replicas.free.insert(
                u32::from(numbers[0].0),
                (1..=15u64).map(|page| page * PAGE).collect(),
            );
        }
        replicas
    }

    /// A request of session `client` to the pool, its placements answered from the free pages:
    /// its id and its completion, if it completed.
    fn ask(&mut self, client: u32, request: Request) -> (RequestId, Option<Completion>) {
        self.number += 1;
        let id = RequestId(self.number);
        self.pool.take((client, 0), id, request);
        while let Some(output) = self.pool.next_asked() {
            if let Output::Allocate(question) = output {
                let arena = question.demands()[0].1.arena;
                let pages = self.free.entry(arena).or_default();
                let answer = question
                    .demands()
                    .iter()
                    .map(|_| pages.pop_first())
                    .collect();
                crate::machine::Machine::take(&mut self.pool, question.answer(answer));
            }
        }
        let mut completed = None;
        while let Some((queue, request, completion)) = self.pool.next_completion() {
            if queue == (client, 0) && request == id {
                completed = Some(completion);
            }
        }
        (id, completed)
    }

    /// Owner `owner` of session `client` attaches and computes a request's first `positions`
    /// positions: gives the page offset of each block it holds, by position.
    fn computed(&mut self, client: u32, owner: u64, positions: u32) -> BTreeMap<u32, u64> {
        let attach = Request::Attach {
            owner: OwnerId(owner),
            group: GroupId(0),
        };
        assert!(matches!(
            self.ask(client, attach).1,
            Some(Completion::Attached { .. })
        ));
        let grow = Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(owner), vec![(0, positions)])],
        };
        match self.ask(client, grow).1 {
            Some(Completion::Place { blocks, .. }) => blocks
                .iter()
                .map(|block| (block.1, block.2[0].offset))
                .collect(),
            other => panic!("grow responded {other:?}"),
        }
    }
}

/// What an import between two layouts of different block sizes reads, as the import task states
/// it ([`BufferPool::import_work`]): a lender of session 1 whose KV blocks cover `lent` positions
/// each holds a request's first `prompt` positions and lends them, and an owner of session 2
/// whose blocks cover `own` positions each imports `ceil(prompt / own)` blocks. Gives, per
/// importing block, its position and the lender's positions of the blocks it reads; checks that
/// each block read is the one the lender holds at that position.
fn read_across_block_sizes(lent: u32, own: u32, prompt: u32) -> Vec<(u32, Vec<u32>)> {
    let mut replicas = Replicas::new(lent, own);

    // The lender computes the prompt's positions and lends them.
    let lent_pages = replicas.computed(1, 1, prompt);
    assert_eq!(lent_pages.len(), prompt.div_ceil(lent) as usize);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 100_000,
        after: Vec::new(),
    };
    assert_eq!(replicas.ask(1, lend).1, Some(Completion::Done));

    // The importer takes as many blocks as its own blocks hold the prompt in.
    let attach = Request::Attach {
        owner: OwnerId(10),
        group: GroupId(0),
    };
    assert!(matches!(
        replicas.ask(2, attach).1,
        Some(Completion::Attached { .. })
    ));
    let blocks = prompt.div_ceil(own);
    let import = Request::Import {
        owner: OwnerId(10),
        tables: vec![(0, 0, blocks)],
        lender: lender(1, 1),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    };
    let (id, completed) = replicas.ask(2, import);
    assert_eq!(completed, None, "the import runs as a task");
    let pool = &mut replicas.pool;
    assert_eq!(pool.next_started(), Some(((2, 0), id)));
    let work = pool.import_work(((2, 0), id)).expect("the import's task");
    assert_eq!(work.pages.len(), blocks as usize);

    let read = work
        .pages
        .iter()
        .map(|(class, at, _, reads)| {
            assert_eq!(*class, 0);
            let positions = reads
                .iter()
                .map(|(position, pages)| {
                    assert_eq!(
                        pages[0].1, lent_pages[position],
                        "the page read at lent position {position} is the lender's"
                    );
                    *position
                })
                .collect();
            (*at, positions)
        })
        .collect();

    pool.ended(((2, 0), id), true);
    assert!(pool.check().is_ok());
    read
}

/// The request positions `[start, end)` the blocks `blocks` of a table cover, when each covers
/// `positions`: `None` when they are not consecutive.
fn covered(blocks: &[u32], positions: u32) -> Option<(u32, u32)> {
    let first = *blocks.first()?;
    for (index, block) in blocks.iter().enumerate() {
        if *block != first + index as u32 {
            return None;
        }
    }
    Some((first * positions, (first + blocks.len() as u32) * positions))
}

/// Checks that each importing block of `own` positions reads exactly the lent blocks of `lent`
/// positions that hold its positions within the prompt's first `prompt` positions: consecutive
/// lent blocks, the first holding the block's first position, each meeting the block, and
/// together holding every prompt position the block covers.
fn assert_reads_cover(read: &[(u32, Vec<u32>)], lent: u32, own: u32, prompt: u32) {
    for (at, blocks) in read {
        let start = at * own;
        let end = ((at + 1) * own).min(prompt);
        let (from, to) = covered(blocks, lent).expect("consecutive lent blocks");
        assert!(from <= start, "block {at} reads from its first position");
        assert!(
            to >= end,
            "block {at} reads through its last prompt position"
        );
        for block in blocks {
            assert!(
                block * lent < end && (block + 1) * lent > start,
                "lent block {block} holds a position of importing block {at}"
            );
        }
    }
}

#[test]
fn an_import_into_blocks_half_as_large_reads_half_of_a_lent_block_for_each() {
    let read = read_across_block_sizes(64, 32, 128);
    assert_eq!(
        read,
        [(0, vec![0]), (1, vec![0]), (2, vec![1]), (3, vec![1])]
    );
    assert_reads_cover(&read, 64, 32, 128);
}

#[test]
fn an_import_into_blocks_twice_as_large_reads_two_lent_blocks_for_each() {
    let read = read_across_block_sizes(32, 64, 128);
    assert_eq!(read, [(0, vec![0, 1]), (1, vec![2, 3])]);
    assert_reads_cover(&read, 32, 64, 128);

    // A prompt that ends inside the importer's last block: the lend holds no block past the
    // prompt's last position, and the last importing block reads only the lent blocks before it.
    let read = read_across_block_sizes(32, 64, 96);
    assert_eq!(read, [(0, vec![0, 1]), (1, vec![2])]);
    assert_reads_cover(&read, 32, 64, 96);
}

#[test]
fn an_import_between_equal_block_sizes_reads_the_lent_block_at_its_own_position() {
    let read = read_across_block_sizes(64, 64, 192);
    assert_eq!(read, [(0, vec![0]), (1, vec![1]), (2, vec![2])]);
}

/// The committed runs a session of another block size is told of (`Request::Owners`) are stated
/// in its own blocks: those whose every position the runs' committed blocks hold, so that it
/// imports no position the running owner still writes.
#[test]
fn listed_owners_state_committed_runs_in_the_asking_session_s_blocks() {
    let committed_through = |lent: u32, own: u32, positions: u32, committed: u32| {
        let mut replicas = Replicas::new(lent, own);
        replicas.computed(1, 1, positions);
        for at in 0..committed {
            let commit = Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(100 + at as u8),
                tokens: u16::try_from(lent).unwrap(),
                after: Vec::new(),
            };
            assert_eq!(replicas.ask(1, commit).1, Some(Completion::Committed));
        }
        match replicas.ask(2, Request::Owners).1 {
            Some(Completion::Owners { runs }) => runs,
            other => panic!("owners responded {other:?}"),
        }
    };

    // Two committed blocks of 64 positions hold four blocks of 32.
    assert_eq!(
        committed_through(64, 32, 192, 2),
        [(1, OwnerId(1), 0, 0, 4)]
    );
    // Three committed blocks of 32 positions hold one block of 64 in full; the second holds
    // positions the owner has not committed.
    assert_eq!(
        committed_through(32, 64, 128, 3),
        [(1, OwnerId(1), 0, 0, 1)]
    );
    // Equal block sizes state the run as it is.
    assert_eq!(
        committed_through(64, 64, 192, 2),
        [(1, OwnerId(1), 0, 0, 2)]
    );
}

/// A lend transferred to its importer is imported by the lender's facts the transfer recorded,
/// once the lender's session closed: the lender's blocks cover two request positions each and the
/// importer's one, so each importing block reads the lent block that holds its position, as it
/// would while the lender stood; the import states the lender's memory and epoch from the record.
#[test]
fn a_transferred_lend_pairs_by_the_lender_s_block_size_after_the_lender_closes() {
    let mut fixture = Fixture::with_block_positions(4, 2);
    fixture.attach(1, PREFILL);
    // Owner 1 computes four positions, two blocks of two positions each, and lends them.
    let grow = Request::Grow {
        group: PREFILL,
        stamp: fixture.pool.group_completed(SERVING, PREFILL).unwrap() + 1,
        items: vec![(OwnerId(1), vec![(KV, 4)])],
    };
    let Some(Completion::Place { blocks, .. }) = fixture.ask(grow) else {
        panic!("the lender's blocks are placed");
    };
    assert_eq!(
        blocks.len(),
        2,
        "two blocks of two positions hold four positions"
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    let host_name = fixture.pool.region_name(HOST).to_owned();
    assert_eq!(
        fixture.pool.lent_host_classes(SERVING, OwnerId(1)),
        [(host_name, KV)],
        "the lend lies in host memory as a whole"
    );
    assert_eq!(
        fixture.pool.lend_memory(SERVING, OwnerId(1)).as_deref(),
        Some("prefill")
    );

    // The importing epoch's session, whose blocks cover one position each.
    fixture.pool.grant(8, 0, 1 << 20);
    let other = fixture.pool.open_region(
        "units of the importing epoch",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        IMPORTER,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, PART))],
    );
    fixture.arena(IMPORTER_QUEUE, other, 4);
    let attach = fixture.submit(
        IMPORTER_QUEUE,
        Request::Attach {
            owner: OwnerId(5),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach),
        Some(Completion::Attached { .. })
    ));

    assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));
    assert!(fixture.pool.has_transfer(SERVING, OwnerId(1)));
    fixture.pool.end(SERVING);
    fixture.checked();

    let import = Request::Import {
        owner: OwnerId(5),
        tables: vec![(KV, 0, 4)],
        lender: lender(SERVING, 1),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    };
    let id = fixture.submit(IMPORTER_QUEUE, import);
    assert_eq!(drain_started(&mut fixture.pool), [(IMPORTER_QUEUE, id)]);
    let work = fixture.pool.import_work((IMPORTER_QUEUE, id)).unwrap();
    assert_eq!(
        work.lender_epoch,
        Some(1),
        "the record states the lender's epoch"
    );
    assert_eq!(work.lender_memory.as_deref(), Some("prefill"));
    let read: Vec<(u32, Vec<u32>)> = work
        .pages
        .iter()
        .map(|(_, at, _, reads)| (*at, reads.iter().map(|(position, _)| *position).collect()))
        .collect();
    assert_eq!(
        read,
        [(0, vec![0]), (1, vec![0]), (2, vec![1]), (3, vec![1])],
        "each importing block reads the lent block of two positions that holds its position"
    );

    fixture.pool.ended((IMPORTER_QUEUE, id), true);
    assert!(fixture.pool.return_lend(SERVING, OwnerId(1)));
    assert!(!fixture.pool.has_transfer(SERVING, OwnerId(1)));
    fixture.checked();
}

/// A target epoch with multiple sessions (such as DP4 opening one pool session per replica)
/// shares its transferred host lends across every sibling session of that epoch: a transfer
/// recorded under one sibling session is imported cleanly by another sibling session, survives
/// closing the first sibling by re-homing to the surviving sibling, and releases its host blocks
/// once the last session of the target epoch closes.
#[test]
fn a_transferred_lend_is_imported_by_sibling_sessions_of_same_epoch_and_rehomes_on_close() {
    let mut fixture = Fixture::new();
    let host_before = fixture.free(HOST);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    assert_eq!(fixture.free(HOST), host_before - 2);

    // Target epoch 2 opens two sibling sessions: IMPORTER (session 2) and SIBLING (session 3).
    const SIBLING: u32 = 3;
    const SIBLING_QUEUE: (u32, u16) = (SIBLING, 0);
    fixture.pool.grant(8, 0, 1 << 20);
    let dev_a = fixture.pool.open_region(
        "units of sibling session a",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let dev_b = fixture.pool.open_region(
        "units of sibling session b",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let regions_a = vec![vec![dev_a], Vec::new(), vec![5, 6], vec![5]];
    let regions_b = vec![vec![dev_b], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        IMPORTER,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions_a, PART))],
    );
    fixture.pool.open(
        SIBLING,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions_b, PART))],
    );
    fixture.arena(IMPORTER_QUEUE, dev_a, 4);
    fixture.arena(SIBLING_QUEUE, dev_b, 4);

    // Transfer the host lend to IMPORTER (session 2) and close the lender's session.
    assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));
    fixture.pool.end(SERVING);
    fixture.checked();

    // SIBLING (session 3, same epoch 2) imports the lend transferred to IMPORTER (session 2).
    let attach = fixture.submit(
        SIBLING_QUEUE,
        Request::Attach {
            owner: OwnerId(9),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach),
        Some(Completion::Attached { .. })
    ));
    let id = fixture.submit(
        SIBLING_QUEUE,
        Request::Import {
            owner: OwnerId(9),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fixture.pool), [(SIBLING_QUEUE, id)]);
    fixture.pool.ended((SIBLING_QUEUE, id), true);
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Imported { .. })
    ));
    fixture.checked();

    // Closing IMPORTER re-homes the transfer to SIBLING instead of dropping the host blocks.
    fixture.pool.end(IMPORTER);
    fixture.checked();
    assert!(fixture.pool.has_transfer(SERVING, OwnerId(1)));
    assert_eq!(fixture.free(HOST), host_before - 2);

    // SIBLING can still import the re-homed transfer.
    let attach2 = fixture.submit(
        SIBLING_QUEUE,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach2),
        Some(Completion::Attached { .. })
    ));
    let id2 = fixture.submit(
        SIBLING_QUEUE,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fixture.pool), [(SIBLING_QUEUE, id2)]);
    fixture.pool.ended((SIBLING_QUEUE, id2), true);
    assert!(matches!(
        fixture.response(id2),
        Some(Completion::Imported { .. })
    ));

    // Closing SIBLING (the last session of epoch 2) releases the transfer and its host blocks.
    fixture.pool.end(SIBLING);
    fixture.checked();
    assert!(!fixture.pool.has_transfer(SERVING, OwnerId(1)));
    assert_eq!(fixture.free(HOST), host_before);
}

/// A host-resident lend transferred to a local importing session can still be borrowed across
/// hosts by a remote peer after the lender closes: the peer receives the recorded lender memory
/// and live host blocks, its independent borrow keeps those blocks alive even if the local
/// importing session closes, and releasing both borrows reclaims every host unit cleanly.
#[test]
fn a_transferred_lend_is_borrowed_by_a_remote_peer_and_survives_importer_close() {
    const PEER: u64 = 77;

    let setup = || {
        let (mut fixture, host_before) = swapped_lend_and_importer();
        assert!(fixture.pool.transfer_lend(SERVING, OwnerId(1), IMPORTER));
        fixture.pool.end(SERVING);
        fixture.checked();
        (fixture, host_before)
    };

    // Case 1: peer borrows transferred lend, then local importer closes while peer still holds it.
    let (mut fixture, host_before) = setup();
    let (memory, blocks) = fixture
        .pool
        .borrow(PEER, SERVING, OwnerId(1))
        .expect("peer borrow of a transferred lend must succeed after lender closes");
    assert_eq!(memory, "prefill");
    assert_eq!(blocks.len(), 2);
    assert!(blocks.iter().all(|(class, _, pages)| {
        *class == KV
            && pages
                .iter()
                .all(|(region, ..)| region == fixture.pool.region_name(HOST))
    }));
    fixture.checked();

    // Closing IMPORTER ends the local transfer borrow, but PEER's borrow keeps host blocks alive.
    fixture.pool.end(IMPORTER);
    fixture.checked();
    assert!(!fixture.pool.has_transfer(SERVING, OwnerId(1)));
    assert_eq!(fixture.free(HOST), host_before - 2);

    // Releasing PEER's borrow reclaims every host unit.
    assert!(fixture.pool.release_borrows(PEER, (SERVING, OwnerId(1))));
    fixture.checked();
    assert_eq!(fixture.free(HOST), host_before);
    assert!(fixture.pool.borrow(PEER, SERVING, OwnerId(1)).is_none());

    // Case 2: normal cross-host Return (`release_borrows` + `return_lend` / `ReturnTransfer`).
    let (mut fixture, host_before) = setup();
    assert!(fixture.pool.borrow(PEER, SERVING, OwnerId(1)).is_some());
    assert!(fixture.pool.release_borrows(PEER, (SERVING, OwnerId(1))));
    assert!(fixture.pool.return_lend(SERVING, OwnerId(1)));
    fixture.checked();
    assert!(!fixture.pool.has_transfer(SERVING, OwnerId(1)));
    assert_eq!(fixture.free(HOST), host_before);
    assert!(fixture.pool.borrow(PEER, SERVING, OwnerId(1)).is_none());
}

/// State of a prefill/decode pool immediately before the prefill workers end a move whose
/// block a decode import is copying from its old place.
struct MoveUnderImport {
    pool: BufferPool,
    free: BTreeMap<u32, BTreeSet<u64>>,
    importer_queue: QueueId,
    copy: RequestId,
    old: Page,
}

impl MoveUnderImport {
    /// Answers every allocator question from the free pages, moves nothing on batch-end
    /// migrations, returns freed pages to the free set, and collects any moves and freed pages.
    fn answer(&mut self) -> (Vec<crate::buffer_pool::Move>, Vec<Page>) {
        use crate::machine::Machine;

        let mut moves = Vec::new();
        let mut freed = Vec::new();
        while let Some(output) = self.pool.next_asked() {
            match output {
                PoolOutput::Allocate(question) => {
                    let arena = question.demands()[0].1.arena;
                    let pages = self.free.entry(arena).or_default();
                    let offsets = question
                        .demands()
                        .iter()
                        .map(|_| pages.pop_first())
                        .collect();
                    Machine::take(&mut self.pool, question.answer(offsets));
                }
                PoolOutput::Migrate(question) => {
                    Machine::take(&mut self.pool, question.answer(Vec::new()));
                }
                PoolOutput::Move(token) => moves.push(token),
                PoolOutput::Freed { pages, .. } => {
                    for page in pages {
                        self.free.entry(page.arena).or_default().insert(page.offset);
                        freed.push(page);
                    }
                }
                _ => {}
            }
        }
        (moves, freed)
    }

    /// Ends the decode import copy and returns any moves and freed pages emitted in response.
    fn end_import(&mut self) -> (Vec<crate::buffer_pool::Move>, Vec<Page>) {
        use crate::machine::Machine;

        Machine::take(
            &mut self.pool,
            PoolInput::Ended {
                queue: self.importer_queue,
                request: self.copy,
                ok: true,
            },
        );
        self.answer()
    }
}

/// Opens a session with one KV arena (one page a block) and one slot region on `state`,
/// returning its KV region number.
fn open_move_under_import_session(
    state: &mut MoveUnderImport,
    client: crate::buffer_pool::ClientId,
) -> u8 {
    use crate::storage::{Open, Region as OpenRegion, VERSIONS};

    let region =
        |name: String, unit_bytes: u64, reserved: u32, units: u32, limit: u32| OpenRegion {
            space: format!("{name}-space"),
            name,
            tier: Medium::Device,
            unit_bytes,
            part_bytes: unit_bytes,
            reserved,
            units,
            limit,
            segments: Vec::new(),
            memory: String::new(),
        };
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: u64::from(client),
        trial: false,
        regions: vec![
            region(format!("kv-{client}"), PAGE, 0, 12, 12),
            region(format!("slots-{client}"), 8, 1, 8, 9),
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: [1u8; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![crate::storage::Group {
            id: GroupId(0),
            memory: format!("m{client}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let kv = state
        .pool
        .admit(client, &open)
        .expect("the session is admitted")[0]
        .0;
    state
        .free
        .insert(u32::from(kv), (1..=11u64).map(|page| page * PAGE).collect());
    kv
}

/// Submits `request` on `queue`, answers allocator questions, and returns its request id and
/// completion.
fn ask_move_under_import(
    state: &mut MoveUnderImport,
    seq: &mut u64,
    queue: QueueId,
    request: Request,
) -> (RequestId, Option<Completion>) {
    *seq += 1;
    let id = RequestId(*seq);
    state.pool.take(queue, id, request);
    let _ = state.answer();
    let mut found = None;
    while let Some((at, number, completion)) = state.pool.next_completion() {
        if at == queue && number == id {
            found = Some(completion);
        }
    }
    (id, found)
}

/// Builds a pool whose prefill session (client 1, owner 1) has committed its first block,
/// optionally lent it (`lend == true`), and started an arena move of that block's page, stopping
/// right before the prefill workers report the move finished.
fn setup_moving_prefill_block(
    lend: bool,
    follow_peer: Option<u64>,
) -> (MoveUnderImport, crate::buffer_pool::Move, u8, u64) {
    use crate::machine::Machine;
    use crate::storage::Location;

    let mut state = MoveUnderImport {
        pool: BufferPool::new((1_000_000, 1_000_000)),
        free: BTreeMap::new(),
        importer_queue: (2, 0),
        copy: RequestId(0),
        old: Page {
            arena: 0,
            offset: 0,
            bytes: 0,
        },
    };
    let mut seq = 0u64;
    let kv1 = open_move_under_import_session(&mut state, 1);
    let lender_queue: QueueId = (1, 0);

    let (_, attached) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(attached, Some(Completion::Attached { .. })));

    // Open cross-host streaming follow before commit when requested, mirroring live PD
    // `BORROW_FOLLOW` -> `Commit` -> `FollowBatch` -> `Move`.
    if let Some(peer) = follow_peer {
        Machine::take(
            &mut state.pool,
            PoolInput::BorrowFollow {
                peer,
                client: 1,
                owner: OwnerId(1),
            },
        );
        let Some(PoolOutput::Borrowed(Some(initial))) = state.pool.next_response() else {
            panic!("borrow_follow opens on running owner")
        };
        assert!(initial.1.is_empty());
    }

    let (_, placed) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let Some(Completion::Place { blocks, .. }) = placed else {
        panic!("the step's page is placed: {placed:?}")
    };
    let old = blocks[0].2[0];
    assert_eq!(old.arena, u32::from(kv1));
    state.old = old;

    let (_, committed) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(7),
            tokens: 1,
            after: Vec::new(),
        },
    );
    assert_eq!(committed, Some(Completion::Committed));

    if lend {
        let (_, lent) = ask_move_under_import(
            &mut state,
            &mut seq,
            lender_queue,
            Request::Lend {
                owner: OwnerId(1),
                lease: 100_000,
                after: Vec::new(),
            },
        );
        assert_eq!(lent, Some(Completion::Done));
    }

    // The prefill group's batch 1 ends, and its allocator moves the block's page.
    state.pool.advance(1, GroupId(0), 1);
    let Some(PoolOutput::Migrate(question)) = state.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    let new = state.free.get_mut(&old.arena).unwrap().pop_first().unwrap();
    let new = Page { offset: new, ..old };
    Machine::take(
        &mut state.pool,
        question.answer(vec![(old, Location::Page(new))]),
    );
    let (mut moves, freed) = state.answer();
    assert!(freed.is_empty());
    let token = moves.pop().expect("the ledger accepts the move");
    assert!(moves.is_empty());
    assert_eq!((token.page(), token.to()), (old, Location::Page(new)));

    (state, token, kv1, seq)
}

/// Builds a two-session pool with a lent block being moved by its prefill allocator while a
/// decode session imports that block from its old place, stopping right before the prefill
/// workers report the move finished.
fn setup_move_under_import() -> (MoveUnderImport, crate::buffer_pool::Move) {
    use crate::storage::TransportCode;

    let (mut state, token, kv1, mut seq) = setup_moving_prefill_block(true, None);
    let _kv2 = open_move_under_import_session(&mut state, 2);
    let importer_queue = state.importer_queue;
    let old = state.old;

    // The decode session imports the lent block while the page moves: the import's copy reads the
    // place the block states, the old one.
    let (_, attached) = ask_move_under_import(
        &mut state,
        &mut seq,
        importer_queue,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(attached, Some(Completion::Attached { .. })));
    let import = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, 1)],
        lender: lender(1, 1),
        follow: false,
        transport: TransportCode(0),
        trace: 0,
    };
    let (copy, started) = ask_move_under_import(&mut state, &mut seq, importer_queue, import);
    assert_eq!(started, None);
    assert_eq!(state.pool.next_started(), Some((importer_queue, copy)));
    let work = state.pool.import_work((importer_queue, copy)).unwrap();
    let region = state.pool.region_name(kv1).to_owned();
    assert_eq!(work.pages.len(), 1);
    assert_eq!(work.pages[0].3, vec![(0, vec![(region, old.offset, PAGE)])]);
    state.copy = copy;

    (state, token)
}

/// An import reads the pages its lent blocks stated when it was planned. A move of a lent block
/// that its workers end while the import still copies would make the new place the block's page
/// and retire the old one under the stamps of the batches that read it, none of which is the
/// import's copy: the old place would return to the allocator, which could place it again and
/// have it cleared while the copy reads it. The pool holds such an end until the import ends:
/// the old place stays the block's page and is not freed meanwhile, the move's token is not
/// handed out again, and the old place returns to the allocator once the import ended.
#[test]
fn a_move_that_ends_while_an_import_reads_its_block_frees_the_old_place_after_the_import() {
    use crate::machine::Machine;

    let (mut state, token) = setup_move_under_import();

    // The prefill workers end the move, their batch 1, which ended, the last to read the old
    // place. The import still copies from the old place: it is not freed, and the move's token
    // is not handed out again.
    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        !freed.contains(&state.old),
        "the old place was freed while the import read it"
    );
    assert!(
        !state
            .pool
            .outstanding()
            .iter()
            .any(|output| matches!(output, PoolOutput::Move(_))),
        "a held end's move gave its token out again"
    );

    // The import ends, and the old place returns to the allocator with the move's end.
    let (moves, freed) = state.end_import();
    assert!(moves.is_empty());
    assert!(
        freed.contains(&state.old),
        "the old place is freed once the import ended: {freed:?}"
    );
}

/// A snapshot taken while a move's end is held restores that held end: the restored pool does
/// not hand out the move's token again, keeps the old place until the import ends, and frees
/// the old place once the import ends.
#[test]
fn a_snapshot_restores_a_held_move_end_and_frees_the_old_place_after_the_import() {
    use crate::machine::Machine;

    let (mut state, token) = setup_move_under_import();
    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(!freed.contains(&state.old));

    let snapshot = state
        .pool
        .snapshot()
        .expect("pool snapshots cleanly while a move end is held");
    let mut restored = MoveUnderImport {
        pool: BufferPool::from_snapshot(snapshot)
            .expect("snapshot with a held move end restores cleanly"),
        ..state
    };

    assert!(
        !restored
            .pool
            .outstanding()
            .iter()
            .any(|output| matches!(output, PoolOutput::Move(_))),
        "the restored pool must not re-issue the token of a held move end"
    );

    let (moves, freed) = restored.end_import();
    assert!(moves.is_empty());
    assert!(
        freed.contains(&restored.old),
        "the restored pool frees the old place once the import ends: {freed:?}"
    );
}

/// An image format older than the held-ends format cannot state a held move end: `express(22)`
/// refuses without modifying the snapshot while the move end is held, and succeeds once the
/// import ends and the held end has been given to its ledger.
#[test]
fn a_snapshot_with_a_held_move_end_refuses_format_22_until_the_import_ends() {
    use crate::machine::Machine;

    let (mut state, token) = setup_move_under_import();
    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let _ = state.answer();

    let mut held_snapshot = state
        .pool
        .snapshot()
        .expect("pool snapshots cleanly while a move end is held");
    let before = crate::buffer_pool::image::HELD_ENDS - 1;
    assert!(
        held_snapshot.express(before).is_err(),
        "format {before} must refuse a snapshot with a held move end"
    );
    assert!(
        held_snapshot.express(22).is_err(),
        "format 22 must refuse a snapshot with a held move end"
    );
    // Refusal must leave the snapshot unchanged so it still carries `issued` and `held_ends`.
    assert!(held_snapshot.issued.is_some());
    assert!(held_snapshot.held_ends.is_some());
    let mut restored = MoveUnderImport {
        pool: BufferPool::from_snapshot(held_snapshot)
            .expect("refused snapshot remains valid and unchanged"),
        free: state.free.clone(),
        importer_queue: state.importer_queue,
        copy: state.copy,
        old: state.old,
    };
    assert!(
        !restored
            .pool
            .outstanding()
            .iter()
            .any(|output| matches!(output, PoolOutput::Move(_))),
        "refused snapshot still holds the move end"
    );
    let (_, restored_freed) = restored.end_import();
    assert!(restored_freed.contains(&restored.old));

    // Once the import ends on the original pool, no move end is held and older formats succeed.
    let (_, freed) = state.end_import();
    assert!(freed.contains(&state.old));
    let mut format_24 = state
        .pool
        .snapshot()
        .expect("pool snapshots cleanly after the held move end drains");
    format_24
        .express(before)
        .expect("format 24 accepts the snapshot once no move end is held");
    assert!(format_24.held_ends.is_none());
    assert!(format_24.issued.is_some());
    BufferPool::from_snapshot(format_24).expect("expressed format-24 snapshot restores cleanly");

    let mut format_22 = state
        .pool
        .snapshot()
        .expect("pool snapshots cleanly after the held move end drains");
    format_22
        .express(22)
        .expect("format 22 accepts the snapshot once no move end is held");
    assert!(format_22.held_ends.is_none());
    assert!(format_22.issued.is_none());
    BufferPool::from_snapshot(format_22).expect("expressed format-22 snapshot restores cleanly");
}

/// Restoring an image that holds back two ends of the same move (same ledger and move number)
/// must be rejected.
#[test]
fn from_snapshot_refuses_two_held_ends_of_one_move() {
    use crate::machine::Machine;

    let (mut state, token) = setup_move_under_import();
    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let _ = state.answer();

    let mut snapshot = state
        .pool
        .snapshot()
        .expect("pool snapshots cleanly while a move end is held");
    let list = snapshot
        .held_ends
        .as_mut()
        .expect("newest snapshot carries held_ends");
    assert_eq!(list.len(), 1);
    let duplicate = list[0].clone();
    list.push(duplicate);

    let err = match BufferPool::from_snapshot(snapshot) {
        Ok(_) => panic!("duplicate held move ends for one ledger and move id must be rejected"),
        Err(msg) => msg,
    };
    assert!(
        err.contains("two ends of one move"),
        "expected duplicate held-end rejection, got: {err}"
    );
}

/// A cross-host `Borrow` reads the lent block's pages over RDMA while the peer holds the borrow.
/// Finishing a move of that block while the borrow stands must hold the move's end and keep the
/// old place unfreed until `Input::ReleaseBorrows` ends the borrow.
#[test]
fn a_move_that_ends_while_a_cross_host_borrow_reads_its_block_frees_the_old_place_after_release() {
    use crate::machine::Machine;

    let (mut state, token, kv1, _) = setup_moving_prefill_block(true, None);
    let peer = 501u64;
    Machine::take(
        &mut state.pool,
        PoolInput::Borrow {
            peer,
            client: 1,
            owner: OwnerId(1),
        },
    );
    let Some(PoolOutput::Borrowed(Some((_, borrowed)))) = state.pool.next_response() else {
        panic!("remote peer borrows the lent block")
    };
    let region = state.pool.region_name(kv1).to_owned();
    assert_eq!(
        borrowed,
        vec![(KV, 0, vec![(region, state.old.offset, PAGE)])]
    );

    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        !freed.contains(&state.old),
        "the old place was freed while a cross-host borrow still read it"
    );
    assert!(
        !state
            .pool
            .outstanding()
            .iter()
            .any(|output| matches!(output, PoolOutput::Move(_))),
        "a held end's move gave its token out again while borrowed"
    );

    Machine::take(
        &mut state.pool,
        PoolInput::ReleaseBorrows {
            peer,
            lend: (1, OwnerId(1)),
        },
    );
    assert_eq!(state.pool.next_response(), Some(PoolOutput::Changed(true)));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        freed.contains(&state.old),
        "the old place must be freed once the cross-host borrow ends: {freed:?}"
    );
}

/// A cross-host `BorrowFollow` (`PeerFollow`) appends each newly committed block to the peer's
/// standing borrow before announcing `FollowBatch`. A move finishing while that borrow stands —
/// and even after `Input::BorrowerGone` moves it into revocation — must keep the old place unfreed
/// until `Input::Revoked` confirms all remote reads stopped.
#[test]
fn a_move_that_ends_while_a_cross_host_borrow_follow_reads_its_block_frees_after_revocation() {
    use crate::machine::Machine;

    let peer = 501u64;
    let (mut state, token, _, _) = setup_moving_prefill_block(false, Some(peer));

    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        !freed.contains(&state.old),
        "the old place was freed while a cross-host borrow_follow still read it"
    );

    // Disconnecting the peer moves the borrow to revocation: RDMA reads may still be in flight,
    // so the old place must remain held.
    Machine::take(&mut state.pool, PoolInput::BorrowerGone { peer });
    let mut revocations = Vec::new();
    while let Some(output) = state.pool.next_response() {
        if let PoolOutput::Revoke(revoke) = output {
            revocations.push(revoke);
        }
    }
    assert_eq!(revocations.len(), 1);
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        !freed.contains(&state.old),
        "the old place was freed before borrow revocation completed"
    );

    // Once revocation completes, the held move end drains and frees the old place.
    Machine::take(
        &mut state.pool,
        PoolInput::Revoked(revocations.pop().unwrap().revoked()),
    );
    assert_eq!(state.pool.next_response(), Some(PoolOutput::Changed(true)));
    let (moves, freed) = state.answer();
    assert!(moves.is_empty());
    assert!(
        freed.contains(&state.old),
        "the old place must be freed once borrow revocation completes: {freed:?}"
    );
}

/// `Request::Seal` finalizes a private block (`Block::committed = true`) after its write stamps
/// settle without inserting it into the shared prefix cache:
/// - `Request::List` remains empty;
/// - a live `Follow` wakes when the seal settles and streams the sealed block;
/// - `Request::Take` adopts the sealed private block in place after `Lend`;
/// - same-representation `Import` and `SwapOut` preserve `committed = true` on the copied private
///   block so a subsequent handover can take it in place too.
#[test]
fn request_seal_finalizes_private_block_for_follow_take_and_preserves_across_import_and_swap() {
    let mut fixture = Fixture::with_host_units(8);
    fixture.attach(1, PREFILL);
    fixture.attach(2, PREFILL);
    fixture.allocate(1, 0, 2);

    // Start streaming follow before any block is sealed: nothing starts yet.
    let follow_id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert!(drain_started(&mut fixture.pool).is_empty());

    // Seal position 0 with a deferred write stamp: waits until PREFILL reaches stamp 2.
    let s0 = fixture.submit(
        QUEUE,
        Request::Seal {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            after: vec![(PREFILL, 2)],
        },
    );
    assert_eq!(fixture.response(s0), None);
    assert!(drain_started(&mut fixture.pool).is_empty());

    fixture.advance(PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(s0), Some(Completion::Done));
    // Shared prefix cache stays completely empty.
    assert_eq!(
        fixture.ask(Request::List),
        Some(Completion::Listing { keys: Vec::new() })
    );

    // The live follow automatically woke when the deferred seal settled and started copying pos 0.
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);
    let work = fixture
        .pool
        .import_work((QUEUE, follow_id))
        .expect("sealed block wakes follow");
    assert_eq!(work.pages.len(), 1);
    assert_eq!((work.pages[0].0, work.pages[0].1), (KV, 0));
    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    match fixture.response(follow_id) {
        Some(Completion::Followed { blocks, done, .. }) => {
            assert_eq!(blocks, vec![(KV, 0)]);
            assert!(!done);
        }
        other => panic!("expected Followed for sealed pos 0, got {other:?}"),
    }

    // Seal position 1 immediately, then lend owner 1 so owner 3 can adopt both sealed private
    // blocks in place via `Take` (0 -> 2, NOT taken=0!).
    assert_eq!(
        fixture.ask(Request::Seal {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    // Lending finishes the follow with pos 1.
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(1),
            lease: u64::MAX,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, follow_id)]);
    fixture.pool.ended((QUEUE, follow_id), true);
    fixture.checked();
    match fixture.response(follow_id) {
        Some(Completion::Followed { blocks, done, .. }) => {
            assert_eq!(blocks, vec![(KV, 1)]);
            assert!(done);
        }
        other => panic!("expected final Followed for sealed pos 1, got {other:?}"),
    }

    // Swapping owner 1's sealed private blocks to host and importing them into owner 3 (on DECODE)
    // must preserve `committed = true`. Give back owner 1 to free its PREFILL slot.
    let swap = fixture.submit(
        QUEUE,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert!(matches!(
        fixture.response(swap),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.finish(swap, true), Some(Completion::Done));
    fixture.attach(3, DECODE);
    let imp = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(3),
            tables: vec![(KV, 0, 2)],
            lender: lender(SERVING, 1),
            follow: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, imp)]);
    fixture.pool.ended((QUEUE, imp), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(imp),
        Some(Completion::Imported { .. })
    ));
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.drain_completions();

    // Owner 2 (on PREFILL, whose blocks came from `Follow` -> `mount_imported_private_copy`) must
    // ALSO have `committed = true` preserved so lending owner 2 allows owner 4 (on PREFILL, same
    // memory) to `Take` both blocks in place!
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(2),
            lease: u64::MAX,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    fixture.attach(4, PREFILL);
    match fixture.ask(Request::Take {
        owner: OwnerId(4),
        session: SERVING,
        lent: OwnerId(2),
        class: KV,
        at: 0,
        count: 2,
    }) {
        Some(Completion::Taken { blocks }) => assert_eq!(blocks.len(), 2),
        other => panic!("expected Take to adopt both sealed-then-followed blocks, got {other:?}"),
    }

    // Owner 3 (on DECODE, whose blocks came from SwapOut -> Import) must ALSO have `committed = true`
    // preserved so lending owner 3 allows owner 5 (on DECODE) to `Take` both blocks in place!
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(3),
            lease: u64::MAX,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    fixture.attach(5, DECODE);
    match fixture.ask(Request::Take {
        owner: OwnerId(5),
        session: SERVING,
        lent: OwnerId(3),
        class: KV,
        at: 0,
        count: 2,
    }) {
        Some(Completion::Taken { blocks }) => assert_eq!(blocks.len(), 2),
        other => {
            panic!("expected Take to adopt both swapped-then-imported sealed blocks, got {other:?}")
        }
    }
}

/// Breaks the `SwapOut` vs `Import`/`Follow` circular deadlock inside `BufferPool`:
/// 1. Once an owner is lent, `Request::Owners` skips it and a late `Request::Import { follow: true }`
///    immediately returns `Completion::Followed { done: true }` without leaving a zombie follow.
/// 2. A local `Request::Import` still parked in `paging.placing` (`waits_placing`) is preempted by
///    `Request::SwapOut` (answering the importer with `Completion::Shortage` and clearing
///    `Owner::moving`) so `SwapOut` succeeds instead of deadlocking with `Cause::Copy`, and any
///    late allocator placement for the cancelled set is released cleanly.
/// 3. An actively executing (`!waits_placing`) import still causes `SwapOut` to return `Cause::Copy`.
#[test]
fn swap_out_preempts_waits_placing_import_and_rejects_late_follow_on_lent_owner() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let mut seq = 0u64;
    let mut next_id = || {
        seq += 1;
        RequestId(seq)
    };

    // Session 1: lender with a device KV region and a host swap region.
    let open1 = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-1".to_owned(),
                tier: Medium::Device,
                space: "dev-1".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots-1".to_owned(),
                tier: Medium::Device,
                space: "slot-1".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 8,
                limit: 9,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "host-1".to_owned(),
                tier: Medium::Host,
                space: "host-1".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: [3u8; 32],
            encoding: [1u8; 32],
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![crate::storage::Group {
            id: GroupId(0),
            memory: "gpu-0".to_owned(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let _nums1 = pool.admit(1 as ClientId, &open1).expect("admit session 1");

    // Session 2: paged importer on the same device (`gpu-0`), different encoding.
    let open2 = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 2,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-2".to_owned(),
                tier: Medium::Device,
                space: "dev-2".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots-2".to_owned(),
                tier: Medium::Device,
                space: "slot-2".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 8,
                limit: 9,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [3u8; 32],
            encoding: [2u8; 32],
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![crate::storage::Group {
            id: GroupId(0),
            memory: "gpu-0".to_owned(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let nums2 = pool.admit(2 as ClientId, &open2).expect("admit session 2");
    let kv2 = nums2[0].0;
    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);

    // Session 1 attaches owner 1, allocates and seals 1 block, and lends owner 1.
    let id = next_id();
    pool.take(
        q1,
        id,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, _, Completion::Attached { .. }))
    ));
    let id = next_id();
    pool.take(
        q1,
        id,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let grow_alloc = match pool.next_asked() {
        Some(PoolOutput::Allocate(q)) => q,
        other => panic!("expected session 1 Grow to allocate, got {other:?}"),
    };
    crate::machine::Machine::take(&mut pool, grow_alloc.answer(vec![Some(PAGE)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, _, Completion::Place { .. }))
    ));
    let id = next_id();
    pool.take(
        q1,
        id,
        Request::Seal {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            after: Vec::new(),
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, id, Completion::Done)));
    let id = next_id();
    pool.take(
        q1,
        id,
        Request::Lend {
            owner: OwnerId(1),
            lease: u64::MAX,
            after: Vec::new(),
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, id, Completion::Done)));

    // 1. Lent owner 1 must not be advertised by `Owners` and a late `Follow` must finish immediately.
    let id = next_id();
    pool.take(q2, id, Request::Owners);
    assert_eq!(
        pool.next_completion(),
        Some((q2, id, Completion::Owners { runs: Vec::new() }))
    );
    let id = next_id();
    pool.take(
        q2,
        id,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, _, Completion::Attached { .. }))
    ));
    let follow_id = next_id();
    pool.take(
        q2,
        follow_id,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 1)],
            lender: lender(1, 1),
            follow: true,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q2,
            follow_id,
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            }
        ))
    );

    // 2. One-shot `Import` parks in `paging.placing` (do NOT answer `PoolOutput::Allocate` yet).
    let imp_id = next_id();
    pool.take(
        q2,
        imp_id,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(pool.next_completion().is_none());
    assert!(drain_started(&mut pool).is_empty());
    let pending_alloc = match pool.next_asked() {
        Some(PoolOutput::Allocate(q)) => q,
        other => panic!("expected paged import to wait on Allocate, got {other:?}"),
    };

    // `SwapOut` preempts the parked import (answering it with `Shortage`) and succeeds!
    let swap_id = next_id();
    pool.take(
        q1,
        swap_id,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    let mut saw_shortage = false;
    let mut saw_swap_copy = false;
    while let Some((q, rid, comp)) = pool.next_completion() {
        if (q, rid) == (q2, imp_id) {
            assert!(
                matches!(
                    comp,
                    Completion::Shortage {
                        owner: Some(OwnerId(10)),
                        ..
                    }
                ),
                "expected parked import to receive Shortage, got {comp:?}"
            );
            saw_shortage = true;
        } else if (q, rid) == (q1, swap_id) {
            assert!(
                matches!(comp, Completion::Copy { .. }),
                "expected SwapOut to succeed after preempting parked import, got {comp:?}"
            );
            saw_swap_copy = true;
        }
    }
    assert!(saw_shortage, "parked import must be answered with Shortage");
    assert!(saw_swap_copy, "SwapOut must succeed without Cause::Copy");

    // Answering the stale `Allocate` afterwards releases the late page cleanly without starting
    // the cancelled import.
    crate::machine::Machine::take(&mut pool, pending_alloc.answer(vec![Some(PAGE)]));
    assert!(drain_started(&mut pool).is_empty());
    let mut released_late = false;
    while let Some(out) = pool.next_asked() {
        if let PoolOutput::Freed { queue, pages } = out {
            assert_eq!(queue, q2);
            if pages
                .iter()
                .any(|p| p.arena == u32::from(kv2) && p.offset == PAGE)
            {
                released_late = true;
            }
        }
    }
    assert!(
        released_late,
        "late page for cancelled import must be released"
    );

    // Finish SwapOut, then verify owner 10's `moving` flag was cleared by retrying `Import` from
    // host and verifying that once actively copying (`!waits_placing`), a second `SwapOut` on a
    // device block would still see `Cause::Copy`.
    let fin = next_id();
    pool.take(
        q1,
        fin,
        Request::Finish {
            copy: swap_id,
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, fin, Completion::Done)));

    let retry_id = next_id();
    pool.take(
        q2,
        retry_id,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 1)],
            lender: lender(1, 1),
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    // Owner 10 is no longer stuck in `moving = true`: the retry enters `Allocate` cleanly.
    let mut retry_alloc = None;
    while let Some(out) = pool.next_asked() {
        if let PoolOutput::Allocate(q) = out {
            retry_alloc = Some(q);
            break;
        }
    }
    let retry_alloc =
        retry_alloc.expect("expected retried import to allocate after moving cleared");
    crate::machine::Machine::take(&mut pool, retry_alloc.answer(vec![Some(2 * PAGE)]));
    assert_eq!(drain_started(&mut pool), [(q2, retry_id)]);
    // Actively copying (`!waits_placing`) import must STILL block `SwapOut` with `Cause::Copy`.
    let swap2 = next_id();
    pool.take(
        q1,
        swap2,
        Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, swap2, Completion::Refused { cause: Cause::Copy }))
    );
    pool.ended((q2, retry_id), true);
    assert!(matches!(
        pool.next_completion(),
        Some((q, rid, Completion::Imported { .. })) if (q, rid) == (q2, retry_id)
    ));
    pool.check().unwrap();
}

/// Multiple concurrent copy readers, an unrelated copy completion, a cross-host borrow, and a
/// snapshot roundtrip must keep a held move end alive until the very last reader (both local copy
/// and remote borrow) ends, freeing the old place immediately once the final reader drops.
#[test]
fn reads_set_index_holds_move_end_across_multiple_readers_snapshot_and_unrelated_completions() {
    use crate::machine::Machine;
    use crate::storage::TransportCode;

    let (mut state, token, _kv1, mut seq) = setup_moving_prefill_block(true, None);
    let lender_queue: QueueId = (1, 0);
    let importer_queue = state.importer_queue;

    // Attach and lend a second unrelated block on session 1 so we can complete an unrelated copy
    // while `state.old` has a held move end.
    let (_, attached) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(attached, Some(Completion::Attached { .. })));
    let (_, placed) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(KV, 1)])],
        },
    );
    assert!(matches!(placed, Some(Completion::Place { .. })));
    let (_, committed) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Commit {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(8),
            tokens: 1,
            after: Vec::new(),
        },
    );
    assert_eq!(committed, Some(Completion::Committed));
    let (_, lent) = ask_move_under_import(
        &mut state,
        &mut seq,
        lender_queue,
        Request::Lend {
            owner: OwnerId(2),
            lease: 100_000,
            after: Vec::new(),
        },
    );
    assert_eq!(lent, Some(Completion::Done));

    let _kv2 = open_move_under_import_session(&mut state, 2);

    // Start two independent import copies reading `(1, 1)` (the moving block) plus one unrelated
    // import reading `(1, 2)`.
    let mut start_import = |owner_id: u64, lend_owner: u64| -> RequestId {
        let (_, a) = ask_move_under_import(
            &mut state,
            &mut seq,
            importer_queue,
            Request::Attach {
                owner: OwnerId(owner_id),
                group: GroupId(0),
            },
        );
        assert!(matches!(a, Some(Completion::Attached { .. })));
        let (req_id, started) = ask_move_under_import(
            &mut state,
            &mut seq,
            importer_queue,
            Request::Import {
                owner: OwnerId(owner_id),
                tables: vec![(KV, 0, 1)],
                lender: lender(1, lend_owner),
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert_eq!(started, None);
        assert_eq!(state.pool.next_started(), Some((importer_queue, req_id)));
        req_id
    };

    let copy_a = start_import(20, 1);
    let copy_b = start_import(21, 1);
    let copy_unrelated = start_import(22, 2);

    // Also open a cross-host borrow reading `(1, 1)`.
    let peer = 700u64;
    Machine::take(
        &mut state.pool,
        PoolInput::Borrow {
            peer,
            client: 1,
            owner: OwnerId(1),
        },
    );
    assert!(matches!(
        state.pool.next_response(),
        Some(PoolOutput::Borrowed(Some(_)))
    ));

    // Finish the move: it must be held while 2 local copies and 1 cross-host borrow read it.
    Machine::take(&mut state.pool, token.finished(true, vec![(GroupId(0), 1)]));
    let (_, freed) = state.answer();
    assert!(!freed.contains(&state.old));

    // Idle ticks must not release the held end.
    for now in [10u64, 20, 30] {
        Machine::take(&mut state.pool, PoolInput::Tick(now));
        let _ = state.pool.next_response();
        let (_, freed) = state.answer();
        assert!(!freed.contains(&state.old));
    }

    // Completing the unrelated copy drops a different page set to 0 and must not release `old`.
    state.pool.ended((importer_queue, copy_unrelated), true);
    let (_, freed) = state.answer();
    assert!(!freed.contains(&state.old));

    // Completing the first of two copies reading `old` drops copy refcount 2 -> 1: still held.
    state.pool.ended((importer_queue, copy_a), true);
    Machine::take(&mut state.pool, PoolInput::Tick(40));
    let _ = state.pool.next_response();
    let (_, freed) = state.answer();
    assert!(!freed.contains(&state.old));

    // Snapshot & restore must rebuild both `copy_counts` and `borrow_counts` cleanly.
    let snapshot = state.pool.snapshot().expect("snapshot with held end");
    let mut restored = MoveUnderImport {
        pool: BufferPool::from_snapshot(snapshot).expect("restore with held end"),
        ..state
    };
    Machine::take(&mut restored.pool, PoolInput::Tick(50));
    let _ = restored.pool.next_response();
    let (_, freed) = restored.answer();
    assert!(
        !freed.contains(&restored.old),
        "restored pool must keep old place while copy_b and borrow remain"
    );

    // Completing the second copy drops copy refcount 1 -> 0, but the cross-host borrow still holds it.
    restored.pool.ended((importer_queue, copy_b), true);
    Machine::take(&mut restored.pool, PoolInput::Tick(60));
    let _ = restored.pool.next_response();
    let (_, freed) = restored.answer();
    assert!(
        !freed.contains(&restored.old),
        "old place must stay held until the cross-host borrow also ends"
    );

    // Releasing the final cross-host borrow drops all readers to 0 and frees `old` immediately.
    Machine::take(
        &mut restored.pool,
        PoolInput::ReleaseBorrows {
            peer,
            lend: (1, OwnerId(1)),
        },
    );
    assert_eq!(
        restored.pool.next_response(),
        Some(PoolOutput::Changed(true))
    );
    let (_, freed) = restored.answer();
    assert!(
        freed.contains(&restored.old),
        "old place must be freed once the last reader (borrow) ends: {freed:?}"
    );
}

/// Scale regression test for the O(|held_ends| * |copies|) blowup: 1,024 concurrent in-flight
/// copies across 32 held move ends followed by 2,000 `Tick`s must stay fast (`O(1)` `reads_set`
/// and `O(1)` idle-tick `answer_held_ends`) while preserving exact held-end release semantics.
#[test]
fn held_move_ends_and_ticks_stay_o1_under_thousands_of_concurrent_copies() {
    use crate::machine::Machine;
    use crate::storage::{Location, Open, Region as OpenRegion, TransportCode, VERSIONS};

    const MOVED_BLOCKS: usize = 32;
    const COPIES_PER_BLOCK: usize = 32; // 1,024 concurrent copy tasks
    const TICKS: u64 = 2_000;
    const ARENA_PAGES: u32 = 2_048;

    let mut state = MoveUnderImport {
        pool: BufferPool::new((1_000_000_000, 1_000_000_000)),
        free: BTreeMap::new(),
        importer_queue: (2, 0),
        copy: RequestId(0),
        old: Page {
            arena: 0,
            offset: 0,
            bytes: 0,
        },
    };
    let mut seq = 0u64;

    let open_big = |state: &mut MoveUnderImport, client: crate::buffer_pool::ClientId| -> u8 {
        let region =
            |name: String, unit_bytes: u64, reserved: u32, units: u32, limit: u32| OpenRegion {
                space: format!("{name}-space"),
                name,
                tier: Medium::Device,
                unit_bytes,
                part_bytes: unit_bytes,
                reserved,
                units,
                limit,
                segments: Vec::new(),
                memory: String::new(),
            };
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: u64::from(client),
            trial: false,
            regions: vec![
                region(format!("kv-{client}"), PAGE, 0, ARENA_PAGES, ARENA_PAGES),
                region(format!("slots-{client}"), 8, 1, 2_048, 2_049),
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0u8; 32],
                encoding: [1u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(PAGE, PAGE)],
            }],
            trajectory: 0,
            groups: vec![crate::storage::Group {
                id: GroupId(0),
                memory: format!("m{client}"),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let kv = state.pool.admit(client, &open).expect("admit")[0].0;
        state.free.insert(
            u32::from(kv),
            (1..u64::from(ARENA_PAGES)).map(|p| p * PAGE).collect(),
        );
        kv
    };

    let _kv1 = open_big(&mut state, 1);
    let _kv2 = open_big(&mut state, 2);
    let lender_queue: QueueId = (1, 0);
    let importer_queue: QueueId = (2, 0);

    // Grow, commit, and lend 32 distinct paged blocks on session 1.
    let mut old_pages: Vec<Page> = Vec::with_capacity(MOVED_BLOCKS);
    for i in 0..MOVED_BLOCKS {
        let oid = OwnerId((i + 1) as u64);
        let (_, a) = ask_move_under_import(
            &mut state,
            &mut seq,
            lender_queue,
            Request::Attach {
                owner: oid,
                group: GroupId(0),
            },
        );
        assert!(matches!(a, Some(Completion::Attached { .. })));
        let (_, placed) = ask_move_under_import(
            &mut state,
            &mut seq,
            lender_queue,
            Request::Grow {
                group: GroupId(0),
                stamp: (i + 1) as u64,
                items: vec![(oid, vec![(KV, 1)])],
            },
        );
        let Some(Completion::Place { blocks, .. }) = placed else {
            panic!("place failed: {placed:?}");
        };
        old_pages.push(blocks[0].2[0]);
        let (_, c) = ask_move_under_import(
            &mut state,
            &mut seq,
            lender_queue,
            Request::Commit {
                owner: oid,
                class: KV,
                at: 0,
                key: key((100 + i) as u8),
                tokens: 1,
                after: Vec::new(),
            },
        );
        assert_eq!(c, Some(Completion::Committed));
        let (_, l) = ask_move_under_import(
            &mut state,
            &mut seq,
            lender_queue,
            Request::Lend {
                owner: oid,
                lease: 1_000_000_000,
                after: Vec::new(),
            },
        );
        assert_eq!(l, Some(Completion::Done));
    }

    // Start 32 concurrent arena moves covering all 32 lent blocks.
    state.pool.advance(1, GroupId(0), MOVED_BLOCKS as u64);
    let Some(PoolOutput::Migrate(question)) = state.pool.next_asked() else {
        panic!("expected Migrate question");
    };
    let planned: Vec<(Page, Location)> = old_pages
        .iter()
        .map(|&old| {
            let off = state.free.get_mut(&old.arena).unwrap().pop_first().unwrap();
            (old, Location::Page(Page { offset: off, ..old }))
        })
        .collect();
    Machine::take(&mut state.pool, question.answer(planned));
    let (move_tokens, freed) = state.answer();
    assert!(freed.is_empty());
    assert_eq!(move_tokens.len(), MOVED_BLOCKS);

    // Launch 1,024 concurrent import copy tasks (32 readers per moving block).
    let mut copies_by_block: Vec<Vec<RequestId>> = vec![Vec::new(); MOVED_BLOCKS];
    let mut next_owner = 100u64;
    for (b, block_copies) in copies_by_block.iter_mut().enumerate().take(MOVED_BLOCKS) {
        for _ in 0..COPIES_PER_BLOCK {
            let oid = OwnerId(next_owner);
            next_owner += 1;
            let (_, a) = ask_move_under_import(
                &mut state,
                &mut seq,
                importer_queue,
                Request::Attach {
                    owner: oid,
                    group: GroupId(0),
                },
            );
            assert!(matches!(a, Some(Completion::Attached { .. })));
            let (req_id, started) = ask_move_under_import(
                &mut state,
                &mut seq,
                importer_queue,
                Request::Import {
                    owner: oid,
                    tables: vec![(KV, 0, 1)],
                    lender: lender(1, (b + 1) as u64),
                    follow: false,
                    transport: TransportCode(0),
                    trace: 0,
                },
            );
            assert_eq!(started, None);
            assert_eq!(state.pool.next_started(), Some((importer_queue, req_id)));
            block_copies.push(req_id);
        }
    }

    // Finish all 32 moves while all 1,024 copies are in flight: every move end must be held.
    for token in move_tokens {
        Machine::take(
            &mut state.pool,
            token.finished(true, vec![(GroupId(0), MOVED_BLOCKS as u64)]),
        );
        let (_, freed) = state.answer();
        assert!(freed.is_empty());
    }

    // Fire 2,000 ticks with 1,024 in-flight copies and 32 held move ends: all ticks are O(1)
    // and none of the 32 old pages may be freed.
    for tick in 1..=TICKS {
        Machine::take(&mut state.pool, PoolInput::Tick(tick * 1_000));
        let _ = state.pool.next_response();
        let (_, freed) = state.answer();
        assert!(freed.is_empty());
    }

    // Drain each block's 32 copies one by one: the block's old page must remain unfreed for the
    // first 31 completions and be freed on the 32nd (final) completion.
    let mut all_freed: Vec<Page> = Vec::new();
    for b in 0..MOVED_BLOCKS {
        for (idx, req_id) in copies_by_block[b].iter().enumerate() {
            state.pool.ended((importer_queue, *req_id), true);
            let (_, freed) = state.answer();
            if idx + 1 < COPIES_PER_BLOCK {
                assert!(
                    !freed.contains(&old_pages[b]),
                    "block {b} freed early after {}/{COPIES_PER_BLOCK} copies",
                    idx + 1
                );
            } else {
                assert!(
                    freed.contains(&old_pages[b]),
                    "block {b} old page not freed after final copy ended"
                );
                all_freed.extend(freed);
            }
        }
    }
    for old in &old_pages {
        assert!(all_freed.contains(old));
    }
}

/// Verifies that the O(1) `unheld_imported` index tracks the complete lifecycle of cross-session
/// imported blocks: held imports (`refs >= 2`) are untouched on `Shortage`, detaching drops a
/// block from `2 -> 1` into `unheld_imported`, re-retaining via cross-session deduplication
/// (`1 -> 2`) removes it again, `snapshot -> from_snapshot` rebuilds the exact unheld set, and a
/// subsequent `Shortage` reclaims only the unheld block without disturbing held ones.
#[test]
fn unheld_imported_index_tracks_retain_release_and_snapshot_roundtrip() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Group, Open, Region as OpenRegion, TransportCode, VERSIONS};
    use std::collections::{BTreeMap, BTreeSet};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let open_session = |tag: &str, epoch: u64, pages: u32, enc: [u8; 32]| Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            OpenRegion {
                name: format!("kv-{tag}"),
                tier: Medium::Device,
                space: format!("dev-{tag}"),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: pages + 1,
                limit: pages + 1,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: format!("slots-{tag}"),
                tier: Medium::Device,
                space: format!("slot-{tag}"),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 16,
                limit: 17,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: enc,
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("gpu-{tag}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let n1 = pool
        .admit(1, &open_session("src", 1, 4, [1u8; 32]))
        .expect("admit src");
    let n2 = pool
        .admit(2, &open_session("dst", 2, 3, [2u8; 32]))
        .expect("admit dst");
    let (kv1, kv2) = (u32::from(n1[0].0), u32::from(n2[0].0));

    let mut free: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
    free.insert(kv1, (1..=4u64).map(|p| p * PAGE).collect());
    free.insert(kv2, (1..=3u64).map(|p| p * PAGE).collect());

    let answer =
        |pool: &mut BufferPool,
         free: &mut BTreeMap<u32, BTreeSet<u64>>,
         freed_out: &mut Vec<((ClientId, u16), Vec<crate::storage::Page>)>| {
            while let Some(out) = pool.next_asked() {
                match out {
                    PoolOutput::Allocate(alloc) => {
                        let mut offsets = Vec::with_capacity(alloc.demands().len());
                        let mut all_ok = true;
                        for (_, d) in alloc.demands() {
                            if let Some(off) = free.get_mut(&d.arena).and_then(|s| s.pop_first()) {
                                offsets.push((d.arena, off));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        let reply = if all_ok {
                            offsets.into_iter().map(|(_, o)| Some(o)).collect()
                        } else {
                            for (a, o) in offsets {
                                free.entry(a).or_default().insert(o);
                            }
                            vec![None; alloc.demands().len()]
                        };
                        crate::machine::Machine::take(pool, alloc.answer(reply));
                    }
                    PoolOutput::Migrate(m) => {
                        crate::machine::Machine::take(pool, m.answer(Vec::new()));
                    }
                    PoolOutput::Move(mv) => {
                        crate::machine::Machine::take(pool, mv.finished(true, Vec::new()));
                    }
                    PoolOutput::Freed { queue, pages } => {
                        for p in &pages {
                            free.entry(p.arena).or_default().insert(p.offset);
                        }
                        freed_out.push((queue, pages));
                    }
                    _ => {}
                }
            }
        };

    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);
    let mut seq = 0u64;
    let ask = |pool: &mut BufferPool,
               free: &mut BTreeMap<u32, BTreeSet<u64>>,
               seq: &mut u64,
               q: (ClientId, u16),
               req: Request| {
        *seq += 1;
        let rid = RequestId(*seq);
        pool.take(q, rid, req);
        let mut freed_out = Vec::new();
        answer(pool, free, &mut freed_out);
        let mut out = Vec::new();
        while let Some((cq, crid, comp)) = pool.next_completion() {
            out.push((cq, crid, comp));
        }
        (rid, out, freed_out)
    };

    // Session 1 commits and lends 3 blocks (positions 0, 1, 2).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 192)])],
        },
    );
    for at in 0..3u32 {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(80 + at as u8),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(1),
            lease: 100_000,
            after: Vec::new(),
        },
    );

    // Session 2 owner 10 imports all 3 blocks (fills 3/3 pages of kv2; all refs == 2).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    let (imp10, _, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 3)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(pool.next_started(), Some((q2, imp10)));
    pool.ended((q2, imp10), true);
    let mut ignored = Vec::new();
    answer(&mut pool, &mut free, &mut ignored);
    while pool.next_completion().is_some() {}
    assert!(free[&kv2].is_empty(), "all 3 pages of kv2 should be held");

    // Owner 11 deduplicates position 0 (refs rises 2 -> 3, zero new pages needed).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(11),
            group: GroupId(0),
        },
    );
    let (_, comps11, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(11),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(
        comps11
            .iter()
            .any(|(_, _, c)| matches!(c, Completion::Imported { .. })),
        "dedup hit for pos 0 should complete immediately: {comps11:?}"
    );
    // Zero-page same-host dedup import returns owner 1's standing lend; attach owner 2 pinning
    // the exact same 3 cached blocks (`key(80..83)`) and lend it so owner 13 can later re-retain
    // pos 1 via cross-session deduplication.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let (_, pin2, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(80), key(81), key(82)],
        },
    );
    assert!(
        pin2.iter()
            .any(|(_, _, c)| matches!(c, Completion::Pinned { .. })),
        "owner 2 should pin the exact same 3 cached blocks: {pin2:?}"
    );
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(2),
            lease: 100_000,
            after: Vec::new(),
        },
    );

    // Shortage while all 3 blocks are held: zero pages may be freed.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(12),
            group: GroupId(0),
        },
    );
    let (_, comps_short0, freed_short0) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(12), vec![(0, 64)])],
        },
    );
    assert!(
        comps_short0
            .iter()
            .any(|(_, _, c)| matches!(c, Completion::Shortage { .. })),
        "expected Shortage while all 3 imported blocks are held"
    );
    assert!(
        freed_short0.is_empty() && free[&kv2].is_empty(),
        "no held imported block may be evicted"
    );

    // Detach owner 10: pos 0 stays held by owner 11 (refs 3 -> 2); pos 1 & 2 drop to refs == 1.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Detach {
            owner: OwnerId(10),
            after: Vec::new(),
        },
    );
    assert!(
        free[&kv2].is_empty(),
        "imported_sources keeps unheld blocks until shortage"
    );

    // Re-retain pos 1 via owner 13 (refs rises 1 -> 2, leaving unheld_imported).
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(13),
            group: GroupId(0),
        },
    );
    let (_, comps13, _) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Import {
            owner: OwnerId(13),
            tables: vec![(0, 1, 1)],
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(2),
            },
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    assert!(
        comps13
            .iter()
            .any(|(_, _, c)| matches!(c, Completion::Imported { .. })),
        "dedup hit for pos 1 should re-retain block without allocating: comps13={comps13:?}"
    );

    // Roundtrip snapshot -> from_snapshot to verify rebuild_read_sets restores unheld_imported.
    let snap = pool.snapshot().expect("snapshot");
    pool = BufferPool::from_snapshot(snap).expect("from_snapshot");

    // Trigger Shortage: ONLY pos 2 (refs == 1) may be freed (delivered atomically inside
    // `Completion::Shortage { rollback_pages }`); pos 0 (owner 11) and pos 1 (owner 13) stay held.
    let (_, comps_short1, freed_short1) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(12), vec![(0, 64)])],
        },
    );
    let rollback_count: usize = comps_short1
        .iter()
        .filter_map(|(_, _, c)| match c {
            Completion::Shortage { rollback_pages, .. } => Some(rollback_pages.len()),
            _ => None,
        })
        .sum();
    let extra_freed: usize = freed_short1.iter().map(|(_, ps)| ps.len()).sum();
    assert_eq!(
        rollback_count + extra_freed,
        1,
        "exactly the one unheld imported block (pos 2) must be reclaimed after restore: comps={comps_short1:?} freed={freed_short1:?}"
    );
    assert_eq!(
        pool.imported_sources_for(2),
        2,
        "held pos 0 and re-retained pos 1 must remain in imported_sources"
    );
}

/// Regression test for `#832`/`#833`: repeated `Shortage` notifications while thousands of
/// cross-session imported blocks are held (`refs >= 2`) must remain O(1) per shortage (zero scan
/// of held `imported_sources` entries), and releasing a subset must immediately make only those
/// blocks reclaimable on the next shortage.
#[test]
fn shortage_stays_o1_with_thousands_of_held_imported_blocks() {
    use crate::buffer_pool::ClientId;
    use crate::storage::{Group, Open, Region as OpenRegion, TransportCode, VERSIONS};
    use std::collections::{BTreeMap, BTreeSet};

    const HELD_BLOCKS: u32 = 1_000;
    const RELEASED_BLOCKS: u32 = 10;
    const SHORTAGES: usize = 2_000;

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let open_session = |tag: &str, epoch: u64, pages: u32, enc: [u8; 32]| Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            OpenRegion {
                name: format!("kv-{tag}"),
                tier: Medium::Device,
                space: format!("dev-{tag}"),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: pages + 1,
                limit: pages + 1,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: format!("slots-{tag}"),
                tier: Medium::Device,
                space: format!("slot-{tag}"),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 16,
                limit: 17,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: enc,
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("gpu-{tag}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let n1 = pool
        .admit(1, &open_session("src", 1, HELD_BLOCKS + 1, [1u8; 32]))
        .expect("admit src");
    let n2 = pool
        .admit(2, &open_session("dst", 2, HELD_BLOCKS, [2u8; 32]))
        .expect("admit dst");
    let (kv1, kv2) = (u32::from(n1[0].0), u32::from(n2[0].0));

    let mut free: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
    free.insert(
        kv1,
        (1..=u64::from(HELD_BLOCKS + 1)).map(|p| p * PAGE).collect(),
    );
    free.insert(
        kv2,
        (1..=u64::from(HELD_BLOCKS)).map(|p| p * PAGE).collect(),
    );

    let answer =
        |pool: &mut BufferPool,
         free: &mut BTreeMap<u32, BTreeSet<u64>>,
         freed_out: &mut Vec<((ClientId, u16), Vec<crate::storage::Page>)>| {
            while let Some(out) = pool.next_asked() {
                match out {
                    PoolOutput::Allocate(alloc) => {
                        let mut offsets = Vec::with_capacity(alloc.demands().len());
                        let mut all_ok = true;
                        for (_, d) in alloc.demands() {
                            if let Some(off) = free.get_mut(&d.arena).and_then(|s| s.pop_first()) {
                                offsets.push((d.arena, off));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        let reply = if all_ok {
                            offsets.into_iter().map(|(_, o)| Some(o)).collect()
                        } else {
                            for (a, o) in offsets {
                                free.entry(a).or_default().insert(o);
                            }
                            vec![None; alloc.demands().len()]
                        };
                        crate::machine::Machine::take(pool, alloc.answer(reply));
                    }
                    PoolOutput::Migrate(m) => {
                        crate::machine::Machine::take(pool, m.answer(Vec::new()));
                    }
                    PoolOutput::Move(mv) => {
                        crate::machine::Machine::take(pool, mv.finished(true, Vec::new()));
                    }
                    PoolOutput::Freed { queue, pages } => {
                        for p in &pages {
                            free.entry(p.arena).or_default().insert(p.offset);
                        }
                        freed_out.push((queue, pages));
                    }
                    _ => {}
                }
            }
        };

    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);
    let mut seq = 0u64;
    let ask = |pool: &mut BufferPool,
               free: &mut BTreeMap<u32, BTreeSet<u64>>,
               seq: &mut u64,
               q: (ClientId, u16),
               req: Request| {
        *seq += 1;
        let rid = RequestId(*seq);
        pool.take(q, rid, req);
        let mut freed_out = Vec::new();
        answer(pool, free, &mut freed_out);
        let mut out = Vec::new();
        while let Some((cq, crid, comp)) = pool.next_completion() {
            out.push((cq, crid, comp));
        }
        (rid, out, freed_out)
    };

    // Session 1 commits and lends 1,000 blocks.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, HELD_BLOCKS * 64)])],
        },
    );
    for at in 0..HELD_BLOCKS {
        let mut kbytes = [0u8; 32];
        kbytes[..4].copy_from_slice(&at.to_le_bytes());
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q1,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: crate::key::Key(kbytes),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q1,
        Request::Lend {
            owner: OwnerId(1),
            lease: 1_000_000,
            after: Vec::new(),
        },
    );

    // Session 2 imports RELEASED_BLOCKS into owner 10 and the remaining 990 blocks into owner 11.
    for (owner_id, start, count) in [
        (10u64, 0u32, RELEASED_BLOCKS),
        (11u64, RELEASED_BLOCKS, HELD_BLOCKS - RELEASED_BLOCKS),
    ] {
        let _ = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Attach {
                owner: OwnerId(owner_id),
                group: GroupId(0),
            },
        );
        let (imp_id, _, _) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Import {
                owner: OwnerId(owner_id),
                tables: vec![(0, start, count)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert_eq!(pool.next_started(), Some((q2, imp_id)));
        pool.ended((q2, imp_id), true);
        let mut ignored = Vec::new();
        answer(&mut pool, &mut free, &mut ignored);
        while pool.next_completion().is_some() {}
    }
    assert!(
        free[&kv2].is_empty(),
        "all {HELD_BLOCKS} pages of kv2 should be held"
    );

    // Fire 2,000 Shortages while all 1,000 imported blocks are held (refs == 2):
    // every Shortage hits evict_client_imported_in_region in O(1) and frees 0 pages.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Attach {
            owner: OwnerId(12),
            group: GroupId(0),
        },
    );
    for s in 0..SHORTAGES {
        let (_, comps, freed) = ask(
            &mut pool,
            &mut free,
            &mut seq,
            q2,
            Request::Grow {
                group: GroupId(0),
                stamp: s as u64 + 1,
                items: vec![(OwnerId(12), vec![(0, 64)])],
            },
        );
        assert!(
            comps
                .iter()
                .any(|(_, _, c)| matches!(c, Completion::Shortage { .. }))
        );
        assert!(freed.is_empty());
    }

    // Detach owner 10 (dropping its 10 imported blocks from refs 2 -> 1); the next Shortage must
    // reclaim all 10 unheld pages while keeping the remaining 990 held blocks untouched.
    let _ = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Detach {
            owner: OwnerId(10),
            after: Vec::new(),
        },
    );
    let (_, comps, freed) = ask(
        &mut pool,
        &mut free,
        &mut seq,
        q2,
        Request::Grow {
            group: GroupId(0),
            stamp: SHORTAGES as u64 + 2,
            items: vec![(OwnerId(12), vec![(0, 64)])],
        },
    );
    let rollback_count: usize = comps
        .iter()
        .filter_map(|(_, _, c)| match c {
            Completion::Shortage { rollback_pages, .. } => Some(rollback_pages.len()),
            _ => None,
        })
        .sum();
    let extra_freed: usize = freed.iter().map(|(_, ps)| ps.len()).sum();
    assert_eq!(
        rollback_count + extra_freed,
        RELEASED_BLOCKS as usize,
        "all {RELEASED_BLOCKS} unheld imported blocks must be reclaimed on shortage: comps={comps:?}"
    );
    assert_eq!(
        pool.imported_sources_for(2),
        (HELD_BLOCKS - RELEASED_BLOCKS) as usize,
        "remaining held imported blocks must stay intact"
    );
}

/// Regression test for `#450` Defect 1: destination pages placed for an in-flight `Request::Import`
/// (cross-host or local) must be pinned against arena compaction (`Output::Fixed(true)`) before
/// `StartTask` leaves the pool, remain pinned across `Snapshot`/`from_snapshot`, refuse any
/// `Migrate` move while the Transfer Server copy is in flight, and become movable again
/// (`Output::Fixed(false)`) once `BufferPool::ended` completes the import.
#[test]
fn inflight_import_destination_pages_stay_pinned_against_compaction_until_ended() {
    use crate::buffer_pool::Snapshot;
    use crate::machine::Machine;
    use crate::storage::{Group, Location, Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "dev-rw".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slot-dev".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 0,
                host: None,
                tensors: [0u8; 32],
                encoding: [1u8; 32],
                context: Some(Context::Appended { positions: 64 }),
                pages: vec![(PAGE, PAGE)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [1u8; 32],
                encoding: [2u8; 32],
                context: Some(Context::Overwritten),
                pages: vec![(PAGE, PAGE)],
            },
        ],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu-tp8".to_owned(),
            slots: 1,
            regions: vec![vec![0], vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)], vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let assigned = pool.admit(1, &open).expect("admit target session");
    let kv_arena = u32::from(assigned[0].0);
    let q = (1, 0);

    pool.take(
        q,
        RequestId(1),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    while pool.next_completion().is_some() {}

    // Start a cross-host Import covering class 0 (KV) and class 1 (GDN state).
    let import_id = RequestId(2);
    pool.take(
        q,
        import_id,
        Request::Import {
            owner: OwnerId(1),
            tables: vec![(0, 0, 1), (1, 0, 1)],
            lender: Lender {
                endpoint: Some("remote-lender".to_owned()),
                session: 99,
                owner: OwnerId(99),
            },
            follow: false,
            transport: TransportCode(1),
            trace: 0,
        },
    );

    let kv_page = crate::storage::Page {
        arena: kv_arena,
        offset: 0,
        bytes: PAGE,
    };
    let state_page = crate::storage::Page {
        arena: kv_arena,
        offset: PAGE,
        bytes: PAGE,
    };
    let compact_dst = crate::storage::Page {
        arena: kv_arena,
        offset: 2 * PAGE,
        bytes: PAGE,
    };

    let mut placed_offsets = [Some(kv_page.offset), Some(state_page.offset)].into_iter();
    let mut fixed_events: Vec<(Vec<crate::storage::Page>, bool)> = Vec::new();
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Allocate(alloc) => {
                let off = placed_offsets.next().expect("two allocate questions");
                Machine::take(&mut pool, alloc.answer(vec![off]));
            }
            PoolOutput::Fixed { pages, fixed, .. } => fixed_events.push((pages, fixed)),
            _ => {}
        }
    }

    assert_eq!(pool.next_started(), Some((q, import_id)));
    assert_eq!(
        fixed_events,
        vec![(vec![kv_page], true), (vec![state_page], true)],
        "both freshly placed import destination pages must be stated fixed=true before StartTask"
    );

    // Advance triggers a step-end `Migrate`: attempting to compact `state_page` while the import
    // is still copying into it must be refused with ZERO `Output::Move`.
    pool.advance(1, GroupId(0), 1);
    let mut saw_migrate = false;
    let mut moves_while_inflight = 0usize;
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Migrate(mig) => {
                saw_migrate = true;
                Machine::take(
                    &mut pool,
                    mig.answer(vec![(state_page, Location::Page(compact_dst))]),
                );
            }
            PoolOutput::Move(_) => moves_while_inflight += 1,
            _ => {}
        }
    }
    assert!(saw_migrate, "expected step-end Migrate question");
    assert_eq!(
        moves_while_inflight, 0,
        "compaction must NEVER move an in-flight Import destination page"
    );

    // Snapshot & restore while the import is still in flight must preserve the copy-write pin.
    let snap: Snapshot = pool.snapshot().expect("snapshot with in-flight import");
    let mut restored = BufferPool::from_snapshot(snap).expect("restore snapshot");
    restored.advance(1, GroupId(0), 2);
    let mut moves_after_restore = 0usize;
    while let Some(out) = restored.next_asked() {
        match out {
            PoolOutput::Migrate(mig) => {
                Machine::take(
                    &mut restored,
                    mig.answer(vec![(state_page, Location::Page(compact_dst))]),
                );
            }
            PoolOutput::Move(_) => moves_after_restore += 1,
            _ => {}
        }
    }
    assert_eq!(
        moves_after_restore, 0,
        "compaction must NEVER move an in-flight Import destination page after snapshot restore"
    );

    // Once the Transfer Server finishes (`ended`), both destination pages unpin (`fixed=false`)
    // and compaction can cleanly relocate `state_page`.
    restored.ended((q, import_id), true);
    let mut unfixed: Vec<crate::storage::Page> = Vec::new();
    while let Some(out) = restored.next_asked() {
        if let PoolOutput::Fixed {
            pages,
            fixed: false,
            ..
        } = out
        {
            unfixed.extend(pages);
        }
    }
    assert!(
        unfixed.contains(&kv_page) && unfixed.contains(&state_page),
        "ending import must unfix both destination pages: {unfixed:?}"
    );

    restored.advance(1, GroupId(0), 3);
    let mut moved_after_end = Vec::new();
    while let Some(out) = restored.next_asked() {
        match out {
            PoolOutput::Migrate(mig) => {
                Machine::take(
                    &mut restored,
                    mig.answer(vec![(state_page, Location::Page(compact_dst))]),
                );
            }
            PoolOutput::Move(mv) => moved_after_end.push((mv.page(), mv.to())),
            _ => {}
        }
    }
    assert_eq!(
        moved_after_end,
        vec![(state_page, Location::Page(compact_dst))],
        "destination page must become compactable again once Import ends"
    );
}

/// Multi-class `Import` hitting partial `Shortage` on its second class and worker `Request::Clone`
/// on a paged block must both pin freshly placed copy-write pages while in flight and cleanly
/// release those pins on shortage rollback / `Request::Finish` without leaking stale pins onto
/// reused offsets.
#[test]
fn import_shortage_and_clone_manage_copy_write_pins_cleanly() {
    use crate::machine::Machine;
    use crate::storage::{Group, Location, Open, Region as OpenRegion, TransportCode, VERSIONS};

    let mut pool = BufferPool::new((1_000_000, 1_000_000));
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-rw".to_owned(),
                tier: Medium::Device,
                space: "dev-rw".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 8,
                limit: 8,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots".to_owned(),
                tier: Medium::Device,
                space: "slot-dev".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![
            Class {
                units: 0,
                host: None,
                tensors: [0u8; 32],
                encoding: [1u8; 32],
                context: Some(Context::Appended { positions: 64 }),
                pages: vec![(PAGE, PAGE)],
            },
            Class {
                units: 0,
                host: None,
                tensors: [1u8; 32],
                encoding: [2u8; 32],
                context: Some(Context::Overwritten),
                pages: vec![(PAGE, PAGE)],
            },
        ],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu-tp8".to_owned(),
            slots: 1,
            regions: vec![vec![0], vec![0]],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)], vec![("host".to_owned(), 0)]],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };

    let assigned = pool.admit(1, &open).expect("admit session");
    let kv_arena = u32::from(assigned[0].0);
    let q = (1, 0);
    pool.take(
        q,
        RequestId(1),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    while pool.next_completion().is_some() {}

    // 1) Multi-class Import: class 0 places at offset 0 (write-pinned), class 1 hits Shortage.
    pool.take(
        q,
        RequestId(2),
        Request::Import {
            owner: OwnerId(1),
            tables: vec![(0, 0, 1), (1, 0, 1)],
            lender: Lender {
                endpoint: Some("remote-lender".to_owned()),
                session: 99,
                owner: OwnerId(99),
            },
            follow: false,
            transport: TransportCode(1),
            trace: 0,
        },
    );
    let mut step_num = 0usize;
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Allocate(alloc) => {
                step_num += 1;
                if step_num == 1 {
                    Machine::take(&mut pool, alloc.answer(vec![Some(0)]));
                } else {
                    Machine::take(&mut pool, alloc.answer(vec![None]));
                }
            }
            PoolOutput::Migrate(mig) => {
                Machine::take(&mut pool, mig.answer(Vec::new()));
            }
            _ => {}
        }
    }
    let mut saw_rollback = false;
    while let Some((_, _, comp)) = pool.next_completion() {
        if let Completion::Shortage { rollback_pages, .. } = comp {
            assert_eq!(
                rollback_pages,
                vec![crate::storage::Page {
                    arena: kv_arena,
                    offset: 0,
                    bytes: PAGE,
                }]
            );
            saw_rollback = true;
        }
    }
    assert!(
        saw_rollback,
        "expected Shortage rolling back placed class-0 page"
    );

    // Reallocate offset 0 via Grow + Commit (verifying no stale write pin leaked on offset 0).
    let p0 = crate::storage::Page {
        arena: kv_arena,
        offset: 0,
        bytes: PAGE,
    };
    let p1 = crate::storage::Page {
        arena: kv_arena,
        offset: PAGE,
        bytes: PAGE,
    };
    let p2 = crate::storage::Page {
        arena: kv_arena,
        offset: 2 * PAGE,
        bytes: PAGE,
    };
    pool.take(
        q,
        RequestId(3),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    while let Some(out) = pool.next_asked() {
        if let PoolOutput::Allocate(alloc) = out {
            Machine::take(&mut pool, alloc.answer(vec![Some(p0.offset)]));
        }
    }
    while pool.next_completion().is_some() {}
    pool.advance(1, GroupId(0), 1);
    while let Some(out) = pool.next_asked() {
        if let PoolOutput::Migrate(mig) = out {
            Machine::take(&mut pool, mig.answer(Vec::new()));
        }
    }

    let key = Key([7u8; 32]);
    pool.take(
        q,
        RequestId(4),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key,
            tokens: 64,
            after: vec![(GroupId(0), 1)],
        },
    );
    while pool.next_completion().is_some() {}

    // 2) Worker Clone into offset PAGE: must pin `p1` while Copy is in flight, refuse Migrate on
    // `p1`, and unpin `p1` once `Request::Finish` completes.
    let clone_id = RequestId(5);
    pool.take(
        q,
        clone_id,
        Request::Clone {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            key,
        },
    );
    let mut saw_clone_fixed = false;
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Allocate(alloc) => {
                Machine::take(&mut pool, alloc.answer(vec![Some(p1.offset)]));
            }
            PoolOutput::Fixed {
                pages, fixed: true, ..
            } if pages == [p1] => saw_clone_fixed = true,
            _ => {}
        }
    }
    assert!(
        saw_clone_fixed,
        "Clone destination page must be fixed=true while Copy is in flight"
    );
    while pool.next_completion().is_some() {}

    pool.advance(1, GroupId(0), 2);
    let mut clone_moves = 0usize;
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Migrate(mig) => {
                Machine::take(&mut pool, mig.answer(vec![(p1, Location::Page(p2))]));
            }
            PoolOutput::Move(_) => clone_moves += 1,
            _ => {}
        }
    }
    assert_eq!(
        clone_moves, 0,
        "compaction must not move Clone destination while Copy is in flight"
    );

    pool.take(
        q,
        RequestId(6),
        Request::Finish {
            copy: clone_id,
            ok: true,
            after: vec![(GroupId(0), 2)],
        },
    );
    let mut saw_clone_unfixed = false;
    while let Some(out) = pool.next_asked() {
        if let PoolOutput::Fixed {
            pages,
            fixed: false,
            ..
        } = out
            && pages == [p1]
        {
            saw_clone_unfixed = true;
        }
    }
    assert!(
        saw_clone_unfixed,
        "Request::Finish must unfix Clone destination page"
    );

    pool.advance(1, GroupId(0), 3);
    let mut moved_after_finish = Vec::new();
    while let Some(out) = pool.next_asked() {
        match out {
            PoolOutput::Migrate(mig) => {
                Machine::take(&mut pool, mig.answer(vec![(p1, Location::Page(p2))]));
            }
            PoolOutput::Move(mv) => moved_after_finish.push((mv.page(), mv.to())),
            _ => {}
        }
    }
    assert_eq!(
        moved_after_finish,
        vec![(p1, Location::Page(p2))],
        "Clone destination page must be movable again after Finish"
    );
}

/// Bulk `Request::Take` transfers a contiguous interior slice `[at, at + count)` out of a lender's
/// table (leaving entries before `at` and after `at + count` intact) directly into a target table
/// that already holds entries both before `at` and after `at + count`, and scales linearly to
/// multi-thousand-block runs without losing or corrupting any block.
#[test]
fn a_take_splices_interior_and_large_contiguous_runs_preserving_neighbors() {
    // 1) Interior splice into a non-empty target with entries both before and after `[at, at + 3)`.
    let mut fixture = Fixture::built(PART, PART, 12, 2);
    fixture.attach(1, PREFILL);
    let mut lender_pages = Vec::new();
    for pos in 0..6u32 {
        let p = fixture.allocate(1, pos, 1)[0];
        lender_pages.push(p);
        let mut raw = [0u8; 32];
        raw[0] = (pos + 1) as u8;
        assert_eq!(
            fixture.ask(Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: pos,
                key: Key(raw),
                tokens: 0,
                after: Vec::new(),
            }),
            Some(Completion::Committed)
        );
    }
    assert_eq!(
        fixture.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 100,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );

    // Target owner 2 already holds pos 0 (before the splice) and pos 5 (after the splice), with
    // interior positions 1..5 released so `[2, 5)` is vacant.
    fixture.attach(2, PREFILL);
    let _t = fixture.allocate(2, 0, 6);
    assert_eq!(
        fixture.ask(Request::Release {
            owner: OwnerId(2),
            class: KV,
            at: 1,
            count: 4,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(2),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 2,
            count: 3,
        }),
        Some(Completion::Taken {
            blocks: vec![
                vec![page(lender_pages[2])],
                vec![page(lender_pages[3])],
                vec![page(lender_pages[4])],
            ],
        })
    );
    fixture.checked();

    // Positions 0..2 and 5 remain on lender 1 and can still be taken by another continuation after
    // owner 2 detaches (freeing a slot row on PREFILL).
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.attach(3, PREFILL);
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(3),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 0,
            count: 2,
        }),
        Some(Completion::Taken {
            blocks: vec![vec![page(lender_pages[0])], vec![page(lender_pages[1])]],
        })
    );
    assert_eq!(
        fixture.ask(Request::Take {
            owner: OwnerId(3),
            session: SERVING,
            lent: OwnerId(1),
            class: KV,
            at: 5,
            count: 1,
        }),
        Some(Completion::Taken {
            blocks: vec![vec![page(lender_pages[5])]],
        })
    );
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();

    // 2) Multi-thousand-block run (4,600 committed + 1 uncommitted tail) transfers in one O(N) pass.
    const COMMITTED: u32 = 4_600;
    let mut large = Fixture::built(PART, PART, COMMITTED + 4, 2);
    large.attach(10, PREFILL);
    let pages = large.allocate(10, 0, COMMITTED + 1);
    assert_eq!(pages.len(), (COMMITTED + 1) as usize);
    for pos in 0..COMMITTED {
        let mut raw = [0u8; 32];
        raw[..4].copy_from_slice(&pos.to_le_bytes());
        assert_eq!(
            large.ask(Request::Commit {
                owner: OwnerId(10),
                class: KV,
                at: pos,
                key: Key(raw),
                tokens: 0,
                after: Vec::new(),
            }),
            Some(Completion::Committed)
        );
    }
    assert_eq!(
        large.ask(Request::Lend {
            owner: OwnerId(10),
            lease: 100,
            after: Vec::new(),
        }),
        Some(Completion::Done)
    );
    large.attach(11, PREFILL);
    let expected: Vec<Vec<Page>> = pages[..COMMITTED as usize]
        .iter()
        .map(|&p| vec![page(p)])
        .collect();
    assert_eq!(
        large.ask(Request::Take {
            owner: OwnerId(11),
            session: SERVING,
            lent: OwnerId(10),
            class: KV,
            at: 0,
            count: COMMITTED + 1,
        }),
        Some(Completion::Taken { blocks: expected })
    );
    assert!(large.pool.give_back(SERVING, OwnerId(10)));
    large.checked();
    // Returning the lend freed only the single uncommitted tail block (4 -> 4 free out of COMMITTED + 4).
    assert_eq!(large.free(UNITS), 4);
}
