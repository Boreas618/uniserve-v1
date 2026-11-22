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
    fixture.pool.advance(SERVING, PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(lend), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before - 2, "the lent blocks stay");

    // The importer's return releases the owner as a detach does.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert!(
        !fixture.pool.give_back(SERVING, OwnerId(1)),
        "a lend ends once"
    );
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
    let name = |unit: u32| vec![(region.clone(), unit, 1)];
    let written: Vec<u32> = work.pages.iter().map(|(.., to, _)| to[0].1).collect();
    assert_eq!(
        work.pages,
        [
            (KV, 0, name(written[0]), name(lent[0])),
            (KV, 1, name(written[1]), name(lent[1])),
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
    let runs = written.iter().map(|unit| (UNITS, *unit, 1)).collect();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Imported {
            runs,
            evicted: Vec::new()
        })
    );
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
    let one = Request::Allocate {
        owner: OwnerId(3),
        class: KV,
        at: 0,
        count: 1,
        units: 0,
    };
    assert_eq!(
        fixture.ask(one),
        Some(Completion::Full { region: UNITS }),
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

/// An import naming two classes of different block sizes in the same region (such as 1-unit KV
/// blocks and multi-unit recurrent state blocks) must verify contiguous room for every size and
/// allocate larger blocks first so small blocks never fragment a multi-unit run or produce empty
/// runs.
#[test]
fn an_import_with_multiple_block_sizes_in_one_region_checks_and_packs_all_sizes() {
    const STATE: u8 = 4;
    let mut pool = BufferPool::new((1_000, 1_000));
    for space in 0..8 {
        pool.grant(space, 0, 1 << 20);
    }
    // 10 units total: lender uses 1 KV (1 unit) + 1 state (4 units) = 5 units, leaving 5 free
    // units for the importer (exact fit: 1 unit + 4 contiguous units).
    assert_eq!(
        pool.open_region("units", Medium::Device, 0, (64, 64), 1, 10, 11),
        UNITS
    );
    pool.open_region("prefill rows", Medium::Device, 1, (8, 8), 1, 2, 3);
    pool.open_region("decode rows", Medium::Device, 2, (8, 8), 1, 2, 3);
    let mut reserved = Memories::NONE;
    for memory in [("prefill".to_owned(), None), ("decode".to_owned(), None)] {
        pool.number_memory(memory, &mut reserved);
    }
    let (mut cls, traj) = classes();
    cls.push(Class {
        units: 4,
        host: None,
        tensors: [STATE + 1; 32],
        encoding: [0; 32],
    });
    let regions = || vec![vec![UNITS], Vec::new(), Vec::new(), Vec::new(), vec![UNITS]];
    pool.open(
        SERVING,
        1,
        false,
        (cls, traj),
        vec![
            (PREFILL, Group::new(0, 1, regions())),
            (DECODE, Group::new(1, 2, regions())),
        ],
    );

    let mut number = 0_u64;
    let mut ask = |pool: &mut BufferPool, request| {
        number += 1;
        let id = RequestId(number);
        pool.take(QUEUE, id, request);
        pool.check().unwrap();
        let completion = drain_completions(pool)
.into_iter()
.find(|(queue, done, _)| *queue == QUEUE && *done == id)
.map(|(.., completion)| completion);
        (id, completion)
    };

    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(1),
                group: PREFILL
            }
        )
.1,
        Some(Completion::Attached {.. })
    ));
    assert!(matches!(
        ask(
            &mut pool,
            Request::Allocate {
                owner: OwnerId(1),
                class: KV,
                at: 0,
                count: 1,
                units: 0,
            }
        )
.1,
        Some(Completion::Allocated {.. })
    ));
    assert!(matches!(
        ask(
            &mut pool,
            Request::Allocate {
                owner: OwnerId(1),
                class: STATE,
                at: 0,
                count: 1,
                units: 0,
            }
        )
.1,
        Some(Completion::Allocated {.. })
    ));
    assert_eq!(
        ask(
            &mut pool,
            Request::Lend {
                owner: OwnerId(1),
                lease: 1_000,
                after: Vec::new(),
            }
        )
.1,
        Some(Completion::Done)
    );
    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(2),
                group: DECODE
            }
        )
.1,
        Some(Completion::Attached {.. })
    ));

    // Import 1-unit KV class FIRST and 4-unit STATE class SECOND into the remaining 5 units.
    // A naive single-size room check or small-first allocation would fail or emit empty runs.
    let (id, immediate) = ask(
        &mut pool,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 1), (STATE, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: SERVING,
                owner: OwnerId(1),
            },
            push: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(immediate, None);
    assert_eq!(drain_started(&mut pool), [(QUEUE, id)]);
    let work = pool.import_work((QUEUE, id)).unwrap();
    assert_eq!(work.pages.len(), 2);
    assert_eq!(work.pages[0].0, KV);
    assert_eq!(work.pages[0].2.len(), 1);
    assert_eq!(work.pages[0].2[0].2, 1);
    assert_eq!(work.pages[1].0, STATE);
    assert_eq!(work.pages[1].2.len(), 1);
    assert_eq!(work.pages[1].2[0].2, 4);

    // A second import with only 0 free units left returns `Full` rather than emitting empty runs.
    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(3),
                group: DECODE
            }
        )
.1,
        Some(Completion::Attached {.. })
    ));
    let (_, full) = ask(
        &mut pool,
        Request::Import {
            owner: OwnerId(3),
            tables: vec![(KV, 0, 1), (STATE, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: SERVING,
                owner: OwnerId(1),
            },
            push: false,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        },
    );
    assert_eq!(full, Some(Completion::Full { region: UNITS }));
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
        push: false,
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
            push: true,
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
            (KV, 0, vec![(region.clone(), lent[0], 1)]),
            (KV, 1, vec![(region, lent[1], 1)])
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
        revoke.runs(),
        [(region.clone(), lent[0], 1), (region, lent[1], 1)]
    );

    // Nothing else is given the lent blocks while the revocation is not answered.
    assert_eq!(fixture.free(UNITS), before - 2);
    fixture.attach(2, DECODE);
    let all = Request::Allocate {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        count: before - 1,
        units: 0,
    };
    assert_eq!(
        fixture.ask(all),
        Some(Completion::Full { region: UNITS }),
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
    Machine::take(&mut fixture.pool, PoolInput::BorrowerGone { peer: 3 });
    let mut outputs = drain(&mut fixture.pool);
    let Some(PoolOutput::Revoke(revoke)) = outputs.pop() else {
        panic!("the pool asked no revocation: {outputs:?}");
    };
    assert!(outputs.is_empty());
    assert_eq!(fixture.free(UNITS), before - 1);
    Machine::take(&mut fixture.pool, PoolInput::Revoked(revoke.revoked()));
    assert_eq!(drain(&mut fixture.pool), [PoolOutput::Changed(true)]);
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
            push: true,
            transport: crate::storage::TransportCode(0),
            trace: 0,
        }
    }

    // Each replica is a session of its own: one group over a memory of its own, whose KV blocks
    // are taken from a region of one unit.
    let mut fixture = Fixture::new();
    let mut replicas = Vec::new();
    for (session, space, memory, slots) in [(2, 8, 0, 1), (3, 9, 1, 2)] {
        fixture.pool.grant(space, 0, 1 << 20);
        let name = format!("units of replica {session}");
        let units = fixture
.pool
.open_region(&name, Medium::Device, space, (64, 64), 1, 1, 2);
        let regions = vec![vec![units], Vec::new(), vec![5, 6], vec![5]];
        fixture.pool.open(
            session,
            u64::from(session),
            false,
            classes(),
            vec![(GroupId(0), group(memory, slots, regions, PART))],
        );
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
            Some(Completion::Attached {.. })
        ));
        let allocate = Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        };
        assert!(matches!(
            asked(&mut fixture, queue, allocate),
            Some(Completion::Allocated {.. })
        ));
        let lend = Request::Lend {
            owner: OwnerId(1),
            lease: 50,
            after: Vec::new(),
        };
        assert_eq!(asked(&mut fixture, queue, lend), Some(Completion::Done));
        assert!(matches!(
            asked(&mut fixture, queue, attach(2)),
            Some(Completion::Attached {.. })
        ));
    }

    // Each continuation's import finds its replica's only unit lent to the other's: it takes
    // nothing and starts no task, and its admission returns it to the queue. Asked again before
    // the leases pass, it finds no room still.
    for now in [100, 149] {
        fixture.pool.tick(now);
        fixture.checked();
        let full = |region| Some(Completion::Full { region });
        assert_eq!(asked(&mut fixture, one, crossing(3)), full(units_one));
        assert_eq!(asked(&mut fixture, two, crossing(2)), full(units_two));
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
        let allocate = Request::Allocate {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        };
        assert!(matches!(
            asked(&mut fixture, queue, allocate),
            Some(Completion::Allocated {.. })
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
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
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
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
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
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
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
            assert_eq!(
                completion,
                Completion::Prefetched {
                    found: 0,
                    evicted: Vec::new()
                }
            );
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
fn a_prefetch_into_a_full_host_tier_evicts_in_the_order_and_names_what_it_evicted() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.cached(2, 2);
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(1), key(2)],
            tier: Medium::Host,
        },
    );
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.free(HOST), 0);

    // The host pool's two units hold the two copies; the queue pair's order
    // there names one of them.
    fixture.ask(Request::Victims {
        region: HOST,
        keys: vec![key(2)],
    });
    let prefetch = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(5), key(6)],
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, prefetch);

    // The order makes room for the first key only.
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 1);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched {
            found: 1,
            evicted: vec![key(2)]
        })
    );
    // The listing states the installed order's key first; the tiers are read by key.
    let mut host: Vec<(Key, u8)> = fixture
.listing()
.into_iter()
.map(|(key, _, _, tiers, _, _)| (key, tiers & 0b010))
.collect();
    host.sort_unstable();
    assert_eq!(host, [(key(1), 0b010), (key(2), 0), (key(5), 0b010)]);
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
        },
    );
    fixture.finish(store, true);

    let put = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7), key(9)],
            tier: Medium::Remote,
        },
    );
    assert_eq!(fixture.response(put), None);
    assert_eq!(
        fixture.pool.work((QUEUE, put)),
        [(
            Some(key(7)),
            vec![(HOST, 0, 1)],
            vec![(HOST, 0, 1)],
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
    };
    assert_eq!(
        fixture.ask(again),
        Some(Completion::Stored { keys: Vec::new() })
    );
}
