//! The ledger's refusals, its two new transitions, and its invariant over random operation
//! sequences.

use std::collections::BTreeMap;

use super::*;
use crate::machine::{Machine, drain};

const PAGE: Kind = Kind::Page;
const DEVICE: Holder = Holder::Backend(7);
const PLUGIN: Holder = Holder::Plugin(3);

/// Takes `input` and returns the outputs it gave.
fn take(ledger: &mut Ledger, input: Input) -> Vec<Output> {
    ledger.take(input);
    drain(ledger)
}

fn refusal(outputs: &[Output]) -> Option<Refusal> {
    match outputs {
        [Output::Refused(why)] => Some(*why),
        _ => None,
    }
}

/// Lends `items` and returns the loan with the lender's watch (if its term has one).
fn lend(
    ledger: &mut Ledger,
    holder: Holder,
    term: Term,
    share: u64,
    items: Vec<(ResourceId, Access)>,
) -> (Loan, Option<Watch>) {
    let outputs = take(
        ledger,
        Input::Lend {
            holder,
            term,
            share,
            items,
        },
    );
    let mut loan = None;
    let mut watch = None;
    for output in outputs {
        match output {
            Output::Lent(l) => loan = Some(l),
            Output::Watch(w) => watch = Some(w),
            other => panic!("unexpected output {other:?}"),
        }
    }
    (loan.expect("the loan"), watch)
}

/// A drawn page, written by a device and committed as `name`.
fn committed_page(ledger: &mut Ledger, page: ResourceId, name: u64) {
    assert!(
        take(
            ledger,
            Input::Draw {
                quota: 0,
                resource: page,
                kind: PAGE,
                amount: 1
            }
        )
        .is_empty()
    );
    let (loan, _) = lend(
        ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(page, Access::Whole)],
    );
    assert!(take(ledger, loan.returned()).is_empty());
    assert!(
        take(
            ledger,
            Input::Commit {
                resource: page,
                name
            }
        )
        .is_empty()
    );
}

/// A committed page published as shares of its content.
fn published_page(ledger: &mut Ledger, page: ResourceId, name: u64) {
    committed_page(ledger, page, name);
    assert!(take(ledger, Input::Publish { resource: page }).is_empty());
}

/// Everything a refused input must leave as it was.
fn snapshot(ledger: &Ledger) -> String {
    let resources: BTreeMap<_, _> = ledger.resources().collect();
    let mut fragments: Vec<_> = ledger
        .fragments()
        .map(|f| ((f.generation, f.resource), f))
        .collect();
    fragments.sort_by_key(|(k, _)| *k);
    let quotas: BTreeMap<_, _> = ledger.quotas().collect();
    let mut loans: Vec<_> = ledger
        .loans()
        .map(|(g, h, t, r)| (g, h, t, r.to_vec()))
        .collect();
    loans.sort_by_key(|l| l.0);
    format!("{resources:?}{fragments:?}{quotas:?}{loans:?}")
}

#[test]
fn a_lend_without_the_whole_is_refused() {
    let mut ledger = Ledger::new(vec![(0, 4)]);
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    let (_writer, _) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(1, Access::Whole)],
    );

    // The whole is lent out: neither another whole nor a share can be lent.
    let before = snapshot(&ledger);
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: PLUGIN,
            term: Term::Call,
            share: 1,
            items: vec![(1, Access::Whole)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(1)));
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: PLUGIN,
            term: Term::Call,
            share: 1,
            items: vec![(1, Access::Share)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(1)));
    assert_eq!(snapshot(&ledger), before);

    // Published content is shared: its whole cannot be lent for writing.
    published_page(&mut ledger, 2, 20);
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: DEVICE,
            term: Term::Completion,
            share: 1,
            items: vec![(2, Access::Whole)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(2)));

    // One loan names each resource once, and is refused whole if any item is refused.
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 3,
            kind: PAGE,
            amount: 1,
        },
    );
    let before = snapshot(&ledger);
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: DEVICE,
            term: Term::Completion,
            share: 1,
            items: vec![(3, Access::Whole), (3, Access::Whole)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::Duplicate(3)));
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: DEVICE,
            term: Term::Completion,
            share: 1,
            items: vec![(3, Access::Whole), (1, Access::Whole)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(1)));
    assert_eq!(snapshot(&ledger), before);
}

#[test]
fn a_write_with_a_share_is_refused() {
    let mut ledger = Ledger::new(vec![(0, 4)]);
    published_page(&mut ledger, 1, 10);
    let (reader, _) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(1, Access::Share)],
    );

    let before = snapshot(&ledger);
    let outputs = take(&mut ledger, reader.act(1, Access::Whole));
    assert_eq!(
        refusal(&outputs),
        Some(Refusal::NotPermitted(reader.generation(), 1))
    );
    assert_eq!(snapshot(&ledger), before);

    let outputs = take(&mut ledger, reader.act(1, Access::Share));
    assert!(matches!(outputs.as_slice(), [Output::Allowed(a)] if a.resource() == 1));

    // A loan holds nothing of a resource it was not lent.
    let outputs = take(&mut ledger, reader.act(2, Access::Share));
    assert_eq!(
        refusal(&outputs),
        Some(Refusal::NotHeld(reader.generation(), 2))
    );
}

#[test]
fn a_reclaim_missing_a_share_is_refused() {
    let mut ledger = Ledger::new(vec![(0, 4)]);
    published_page(&mut ledger, 1, 10);
    let (first, _) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        3,
        vec![(1, Access::Share)],
    );
    let (second, _) = lend(&mut ledger, PLUGIN, Term::Call, 5, vec![(1, Access::Share)]);
    assert_eq!(
        ledger.record(1).map(|r| r.lent),
        Some(Element::Frac(8, Content::Named(10)))
    );

    take(&mut ledger, first.returned());
    let before = snapshot(&ledger);
    let outputs = take(&mut ledger, Input::Reclaim { resource: 1 });
    assert_eq!(refusal(&outputs), Some(Refusal::NotWhole(1)));
    assert_eq!(snapshot(&ledger), before);

    take(&mut ledger, second.returned());
    assert!(take(&mut ledger, Input::Reclaim { resource: 1 }).is_empty());
    let record = ledger.record(1).expect("page 1");
    assert_eq!(record.content, Element::Excl(Content::Named(10)));
    assert_eq!(record.lent, Element::Unit);
}

#[test]
fn a_timeout_is_not_evidence() {
    let mut ledger = Ledger::new(vec![(0, 4)]);
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    let remote = Holder::Remote(2);
    let (copy, watch) = lend(
        &mut ledger,
        remote,
        Term::CrossHost,
        1,
        vec![(1, Access::Whole)],
    );
    let watch = watch.expect("a cross-host loan is watched");

    // The remote host does not answer in time: the ledger asks for it to be fenced and keeps the
    // destination lent, so it is neither freed nor lent again.
    let mut outputs = take(&mut ledger, watch.timed_out());
    let fence = match outputs.pop() {
        Some(Output::Fence(fence)) if outputs.is_empty() => fence,
        other => panic!("expected only a fence, got {other:?} after {outputs:?}"),
    };
    assert!(ledger.is_live(copy.generation()));
    assert!(ledger.fragment(copy.generation(), 1).is_some());
    assert_eq!(
        refusal(&take(&mut ledger, Input::Free { resource: 1 })),
        Some(Refusal::NotWhole(1))
    );
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: DEVICE,
            term: Term::Completion,
            share: 1,
            items: vec![(1, Access::Whole)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(1)));

    // An exit status is no evidence for a remote host.
    let outputs = take(&mut ledger, watch.exited(0));
    assert_eq!(
        refusal(&outputs),
        Some(Refusal::WrongTerm(copy.generation()))
    );
    assert!(ledger.is_live(copy.generation()));

    // Completed fencing is: the loan ends and the destination comes back with its content
    // undefined, so it can be neither committed nor published, only rewritten or freed.
    assert!(take(&mut ledger, fence.revoked()).is_empty());
    assert!(!ledger.is_live(copy.generation()));
    assert_eq!(
        ledger.record(1).map(|r| r.content),
        Some(Element::Excl(Content::Undefined))
    );
    assert_eq!(
        refusal(&take(
            &mut ledger,
            Input::Commit {
                resource: 1,
                name: 5
            }
        )),
        Some(Refusal::WrongContent(1))
    );
    assert_eq!(
        refusal(&take(&mut ledger, Input::Publish { resource: 1 })),
        Some(Refusal::WrongContent(1))
    );

    // The late report of the remote's copy, and anything it sends under the ended loan, is
    // refused and changes nothing.
    let before = snapshot(&ledger);
    let outputs = take(&mut ledger, copy.act(1, Access::Whole));
    assert_eq!(
        refusal(&outputs),
        Some(Refusal::NotHeld(copy.generation(), 1))
    );
    let outputs = take(&mut ledger, copy.returned());
    assert_eq!(refusal(&outputs), Some(Refusal::UnknownLoan(0)));
    assert_eq!(snapshot(&ledger), before);

    // A rewrite is a new loan of the whole.
    let (rewrite, _) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(1, Access::Whole)],
    );
    take(&mut ledger, rewrite.returned());
    assert!(
        take(
            &mut ledger,
            Input::Commit {
                resource: 1,
                name: 5
            }
        )
        .is_empty()
    );
}

#[test]
fn a_borrower_that_exits_leaves_its_writes_undefined_and_its_reads_returned() {
    let mut ledger = Ledger::new(vec![(0, 4)]);
    published_page(&mut ledger, 1, 10);
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 2,
            kind: PAGE,
            amount: 1,
        },
    );
    let (batch, watch) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(1, Access::Share), (2, Access::Whole)],
    );
    assert!(take(&mut ledger, watch.expect("watched").exited(139)).is_empty());
    assert!(!ledger.is_live(batch.generation()));
    assert_eq!(ledger.record(1).map(|r| r.lent), Some(Element::Unit));
    assert_eq!(
        ledger.record(1).map(|r| r.content),
        Some(Element::Frac(WHOLE, Content::Named(10)))
    );
    assert_eq!(
        ledger.record(2).map(|r| r.content),
        Some(Element::Excl(Content::Undefined))
    );
    assert!(take(&mut ledger, Input::Free { resource: 2 }).is_empty());
    assert_eq!(ledger.quota(0).map(|q| q.drawn), Some(1));

    // The batch's own end report after its process exited answers nothing.
    let g = batch.generation();
    let outputs = take(&mut ledger, batch.returned());
    assert_eq!(refusal(&outputs), Some(Refusal::UnknownLoan(g)));
}

#[test]
fn an_end_report_for_a_loan_never_made_is_refused() {
    // A loan made by another ledger is a loan this one never made.
    let mut other = Ledger::new(vec![(0, 4)]);
    take(
        &mut other,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    let (foreign, watch) = lend(
        &mut other,
        DEVICE,
        Term::Completion,
        1,
        vec![(1, Access::Whole)],
    );

    let mut ledger = Ledger::new(vec![(0, 4)]);
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    let before = snapshot(&ledger);
    let outputs = take(&mut ledger, watch.expect("watched").exited(0));
    assert_eq!(refusal(&outputs), Some(Refusal::UnknownLoan(0)));
    let outputs = take(&mut ledger, foreign.returned());
    assert_eq!(refusal(&outputs), Some(Refusal::UnknownLoan(0)));
    assert_eq!(snapshot(&ledger), before);
    assert_eq!(ledger.refusals(), 2);
}

#[test]
fn quotas_bound_what_is_drawn() {
    let mut ledger = Ledger::new(vec![(0, 3)]);
    assert!(
        take(
            &mut ledger,
            Input::Draw {
                quota: 0,
                resource: 1,
                kind: PAGE,
                amount: 2
            }
        )
        .is_empty()
    );
    let outputs = take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 2,
            kind: PAGE,
            amount: 2,
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::QuotaExceeded(0)));
    let outputs = take(
        &mut ledger,
        Input::Draw {
            quota: 9,
            resource: 2,
            kind: PAGE,
            amount: 1,
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::UnknownQuota(9)));
    let outputs = take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::ResourceExists(1)));
    assert!(take(&mut ledger, Input::Free { resource: 1 }).is_empty());
    assert_eq!(ledger.quota(0).map(|q| q.drawn), Some(0));
    assert!(
        take(
            &mut ledger,
            Input::Draw {
                quota: 0,
                resource: 2,
                kind: PAGE,
                amount: 3
            }
        )
        .is_empty()
    );
}

#[test]
fn a_decision_rearranges_only_the_candidates_it_was_lent() {
    let mut ledger = Ledger::new(vec![(0, 8)]);
    for request in [1, 2, 3] {
        take(
            &mut ledger,
            Input::Draw {
                quota: 0,
                resource: request,
                kind: Kind::Positions,
                amount: 1,
            },
        );
    }
    published_page(&mut ledger, 9, 90);
    let (decision, _) = lend(
        &mut ledger,
        PLUGIN,
        Term::Call,
        1,
        vec![
            (1, Access::Rearrange),
            (2, Access::Rearrange),
            (9, Access::Share),
        ],
    );

    // A resource the decision was not lent, or may only read, is no candidate.
    let before = snapshot(&ledger);
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: PLUGIN,
            term: Term::Call,
            share: 1,
            items: vec![(1, Access::Rearrange)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(1)));
    assert_eq!(snapshot(&ledger), before);

    // The answer of a chooser that sees only the decision's candidates: every candidate it may
    // rearrange goes to the shared page.
    let input = decision.rearrange(|candidates| {
        let (assignable, readable) =
            candidates.partition(|(_, access)| *access == Access::Rearrange);
        let mut targets = readable.split();
        let Some((target, _)) = targets.pop() else {
            return Vec::new();
        };
        let assigned = assignable
            .split()
            .into_iter()
            .map(|(pick, _)| pick)
            .collect();
        vec![(target, assigned)]
    });
    assert!(take(&mut ledger, input).is_empty());
    assert_eq!(ledger.record(1).map(|r| r.assignment), Some(Some(9)));
    assert_eq!(ledger.record(2).map(|r| r.assignment), Some(Some(9)));
    assert_eq!(ledger.record(3).map(|r| r.assignment), Some(None));
    assert_eq!(ledger.record(1).map(|r| r.deciding), Some(None));
}

#[test]
fn picks_not_built_from_the_candidates_are_refused() {
    let mut ledger = Ledger::new(vec![(0, 8)]);
    for request in [1, 2, 3] {
        take(
            &mut ledger,
            Input::Draw {
                quota: 0,
                resource: request,
                kind: Kind::Positions,
                amount: 1,
            },
        );
    }
    published_page(&mut ledger, 9, 90);
    let items = vec![
        (1, Access::Rearrange),
        (2, Access::Rearrange),
        (9, Access::Share),
    ];

    let cases: [(Vec<(ResourceId, ResourceId)>, fn(Generation) -> Refusal); 4] = [
        // A candidate the decision was not lent.
        (vec![(3, 9)], |g| Refusal::NotHeld(g, 3)),
        // A resource the decision may only read, assigned.
        (vec![(9, 1)], |g| Refusal::NotHeld(g, 9)),
        // A target the decision was not lent.
        (vec![(1, 3)], |g| Refusal::NotHeld(g, 3)),
        // One candidate picked twice.
        (vec![(1, 9), (1, 2)], |_| Refusal::Duplicate(1)),
    ];
    for (picks, why) in cases {
        let (decision, watch) = lend(&mut ledger, PLUGIN, Term::Call, 1, items.clone());
        let g = decision.generation();
        let before = snapshot(&ledger);
        let outputs = take(&mut ledger, decision.rearranged(picks));
        assert_eq!(refusal(&outputs), Some(why(g)));
        assert_eq!(snapshot(&ledger), before);
        // The refused answer left the decision live; its call then ends without an answer.
        assert!(take(&mut ledger, watch.expect("watched").expired()).is_empty());
        assert!(!ledger.is_live(g));
        assert_eq!(
            ledger.record(1).map(|r| (r.assignment, r.deciding)),
            Some((None, None))
        );
    }
}

#[test]
fn an_expired_decision_makes_its_mount_point_fall_back() {
    let mut ledger = Ledger::new(vec![(0, 8)]);
    let point = 100;
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: point,
            kind: Kind::MountPoint,
            amount: 1,
        },
    );
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: Kind::Positions,
            amount: 1,
        },
    );
    let mounted = take(
        &mut ledger,
        Input::Mount {
            point,
            implementation: 1,
        },
    );
    assert_eq!(
        mounted,
        [Output::Mounted {
            point,
            implementation: Some(1)
        }]
    );
    let mounted = take(
        &mut ledger,
        Input::Mount {
            point,
            implementation: 2,
        },
    );
    assert_eq!(
        mounted,
        [Output::Mounted {
            point,
            implementation: Some(2)
        }]
    );
    assert_eq!(ledger.covered(point), [1]);

    // Two decisions at the mount point, each holding a share of it.
    let (first, first_watch) = lend(
        &mut ledger,
        PLUGIN,
        Term::Call,
        1,
        vec![(point, Access::Share), (1, Access::Rearrange)],
    );
    let (second, _) = lend(
        &mut ledger,
        PLUGIN,
        Term::Call,
        1,
        vec![(point, Access::Share)],
    );

    // The implementation cannot be replaced while a decision holds a share of its mount point.
    let before = snapshot(&ledger);
    assert_eq!(
        refusal(&take(
            &mut ledger,
            Input::Mount {
                point,
                implementation: 3
            }
        )),
        Some(Refusal::NotWhole(point))
    );
    assert_eq!(
        refusal(&take(&mut ledger, Input::Unmount { point })),
        Some(Refusal::NotWhole(point))
    );
    assert_eq!(snapshot(&ledger), before);

    // The first decision's call ends without an answer: its candidates return unchanged, and the
    // mount point is faulty: no new decision is lent there, and it falls back once the other
    // decision returns.
    assert!(take(&mut ledger, first_watch.expect("watched").expired()).is_empty());
    assert!(!ledger.is_live(first.generation()));
    assert_eq!(
        ledger.record(1).map(|r| (r.assignment, r.deciding)),
        Some((None, None))
    );
    assert!(ledger.record(point).is_some_and(|r| r.faulty));
    let outputs = take(
        &mut ledger,
        Input::Lend {
            holder: PLUGIN,
            term: Term::Call,
            share: 1,
            items: vec![(point, Access::Share)],
        },
    );
    assert_eq!(refusal(&outputs), Some(Refusal::NotLendable(point)));
    assert_eq!(
        ledger.record(point).map(|r| r.content),
        Some(Element::Frac(WHOLE, Content::Named(2)))
    );

    // The other decision returns: the last share of the mount point comes back, and it falls
    // back to the implementation it covered.
    let fell_back = take(&mut ledger, second.returned());
    assert_eq!(
        fell_back,
        [Output::Mounted {
            point,
            implementation: Some(1)
        }]
    );
    let record = ledger.record(point).expect("the mount point");
    assert_eq!(record.content, Element::Frac(WHOLE, Content::Named(1)));
    assert!(!record.faulty);
    assert!(ledger.covered(point).is_empty());

    // A decision at the revealed implementation is lent again.
    let (third, third_watch) = lend(
        &mut ledger,
        PLUGIN,
        Term::Call,
        1,
        vec![(point, Access::Share)],
    );
    // Expiring the last decision falls back at once: the mount point empties.
    let fell_back = take(&mut ledger, third_watch.expect("watched").expired());
    assert_eq!(
        fell_back,
        [Output::Mounted {
            point,
            implementation: None
        }]
    );
    assert!(!ledger.is_live(third.generation()));
    assert_eq!(
        ledger.record(point).map(|r| r.content),
        Some(Element::Excl(Content::Undefined))
    );
}

#[test]
fn evidence_and_expiry_fit_their_terms() {
    let mut ledger = Ledger::new(vec![(0, 8)]);
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 1,
            kind: PAGE,
            amount: 1,
        },
    );
    let (call, call_watch) = lend(&mut ledger, PLUGIN, Term::Call, 1, vec![(1, Access::Whole)]);
    let call_watch = call_watch.expect("watched");
    // A call is not fenced: its runtime bounds it and reports its expiry.
    assert_eq!(
        refusal(&take(&mut ledger, call_watch.timed_out())),
        Some(Refusal::WrongTerm(call.generation()))
    );
    take(&mut ledger, call.returned());

    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 2,
            kind: PAGE,
            amount: 1,
        },
    );
    let (batch, batch_watch) = lend(
        &mut ledger,
        DEVICE,
        Term::Completion,
        1,
        vec![(2, Access::Whole)],
    );
    // A backend's batch does not expire: it ends by its completion or its process's exit.
    assert_eq!(
        refusal(&take(&mut ledger, batch_watch.expect("watched").expired())),
        Some(Refusal::WrongTerm(batch.generation()))
    );
    assert!(ledger.is_live(batch.generation()));

    // A mount is not watched: it ends when its implementation is unmounted.
    take(
        &mut ledger,
        Input::Draw {
            quota: 0,
            resource: 3,
            kind: Kind::MountPoint,
            amount: 1,
        },
    );
    take(
        &mut ledger,
        Input::Mount {
            point: 3,
            implementation: 1,
        },
    );
    let (mount, watch) = lend(
        &mut ledger,
        Holder::Implementation(1),
        Term::Mount,
        1,
        vec![(3, Access::Share)],
    );
    assert!(watch.is_none());
    assert_eq!(
        refusal(&take(&mut ledger, Input::Unmount { point: 3 })),
        Some(Refusal::NotWhole(3))
    );
    take(&mut ledger, mount.returned());
    assert_eq!(
        take(&mut ledger, Input::Unmount { point: 3 }),
        [Output::Mounted {
            point: 3,
            implementation: None
        }]
    );
}

// ---------------------------------------------------------------------------
// The invariant over random operation sequences
// ---------------------------------------------------------------------------

/// A small deterministic generator (xorshift64*), so every run of the test sees the same sequences.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Checks the ledger's invariant from its tables alone: every resource's fragments combine to
/// what its record says is lent, which fits its authoritative element; at most one decision holds
/// the right to rearrange each resource; every fragment is of a live loan and a live resource;
/// every quota's resources draw exactly its drawn units, within its limit.
fn check(ledger: &Ledger) {
    let live: BTreeMap<Generation, (Holder, Term, Vec<ResourceId>)> = ledger
        .loans()
        .map(|(g, h, t, r)| (g, (h, t, r.to_vec())))
        .collect();
    let resources: BTreeMap<ResourceId, Record> = ledger.resources().collect();
    let mut lent: BTreeMap<ResourceId, Element<Content>> = BTreeMap::new();
    let mut deciding: BTreeMap<ResourceId, Generation> = BTreeMap::new();
    for f in ledger.fragments() {
        let record = resources
            .get(&f.resource)
            .expect("a fragment of a live resource");
        let (holder, term, items) = live.get(&f.generation).expect("a fragment of a live loan");
        assert_eq!((f.holder, f.term), (*holder, *term));
        assert!(items.contains(&f.resource));
        match f.access {
            Access::Rearrange => {
                assert_eq!(f.element, Element::Unit);
                assert!(
                    deciding.insert(f.resource, f.generation).is_none(),
                    "two deciders"
                );
            }
            Access::Whole => {
                assert!(matches!(f.element, Element::Excl(_)));
                assert!(
                    lent.insert(f.resource, f.element).is_none(),
                    "a whole and another fragment"
                );
            }
            Access::Share => {
                let Element::Frac(q, v) = f.element else {
                    panic!("a share that is not a fraction");
                };
                assert!(q > 0);
                assert_eq!(
                    record.content,
                    Element::Frac(WHOLE, v),
                    "a share of unpublished content"
                );
                let total = match lent.get(&f.resource) {
                    None => q,
                    Some(Element::Frac(s, _)) => s.checked_add(q).expect("shares past the whole"),
                    Some(other) => panic!("a share beside {other:?}"),
                };
                lent.insert(f.resource, Element::Frac(total, v));
            }
        }
    }
    for (g, (_, _, items)) in &live {
        for r in items {
            assert!(
                ledger.fragment(*g, *r).is_some(),
                "a loan names a fragment it lacks"
            );
        }
    }
    let mut drawn: BTreeMap<QuotaId, u64> = BTreeMap::new();
    for (r, record) in &resources {
        assert_eq!(
            record.lent,
            lent.get(r).copied().unwrap_or(Element::Unit),
            "resource {r}"
        );
        assert_eq!(record.deciding, deciding.get(r).copied(), "resource {r}");
        match (record.lent, record.content) {
            (Element::Unit, Element::Excl(_)) => {}
            (Element::Unit, Element::Frac(WHOLE, Content::Named(_))) => {}
            (Element::Excl(v), Element::Excl(w)) => assert_eq!(v, w),
            (Element::Frac(_, v), Element::Frac(WHOLE, w)) => assert_eq!(v, w),
            other => panic!("resource {r}: lent and authoritative elements {other:?}"),
        }
        *drawn.entry(record.quota).or_default() += record.amount;
    }
    for (q, quota) in ledger.quotas() {
        assert_eq!(
            quota.drawn,
            drawn.get(&q).copied().unwrap_or(0),
            "quota {q}"
        );
        assert!(quota.drawn <= quota.limit);
    }
}

/// What a test driver holds between steps: the tokens the ledger gave it.
#[derive(Default)]
struct Tokens {
    loans: Vec<Loan>,
    watches: Vec<Watch>,
    fences: Vec<Fence>,
}

/// The access a resource's record would lend: a share of published content, else the whole or the
/// right to rearrange.
fn fitting_access(ledger: &Ledger, resource: ResourceId, random: &mut Random) -> Access {
    match ledger.record(resource).map(|r| r.content) {
        Some(Element::Frac(..)) => Access::Share,
        _ if random.below(3) == 0 => Access::Rearrange,
        _ => Access::Whole,
    }
}

/// A resource whose content is `wanted`, if any, so the core's actions on content are taken where
/// they can be accepted as well as where they cannot.
fn resource_with(
    ledger: &Ledger,
    random: &mut Random,
    wanted: fn(Element<Content>) -> bool,
) -> Option<ResourceId> {
    let fitting: Vec<ResourceId> = ledger
        .resources()
        .filter(|(_, r)| wanted(r.content))
        .map(|(id, _)| id)
        .collect();
    (!fitting.is_empty()).then(|| fitting[random.below(fitting.len() as u64) as usize])
}

/// The next input: half of the time one aimed at what the ledger's state accepts, otherwise any.
fn random_input(random: &mut Random, tokens: &mut Tokens, ledger: &Ledger) -> Input {
    const RESOURCES: u64 = 8;
    let aimed = random.below(2) == 0;
    let resource = random.below(RESOURCES);
    let pick = |random: &mut Random, n: usize| random.below(n as u64) as usize;
    if aimed {
        match random.below(5) {
            0 => {
                if let Some(r) =
                    resource_with(ledger, random, |c| c == Element::Excl(Content::Written))
                {
                    return Input::Commit {
                        resource: r,
                        name: random.below(4),
                    };
                }
            }
            1 => {
                if let Some(r) = resource_with(ledger, random, |c| {
                    matches!(c, Element::Excl(Content::Named(_)))
                }) {
                    return Input::Publish { resource: r };
                }
            }
            2 => {
                if let Some(r) = resource_with(ledger, random, |c| matches!(c, Element::Frac(..))) {
                    return Input::Reclaim { resource: r };
                }
            }
            _ => {
                let count = 1 + random.below(2);
                let items = (0..count)
                    .map(|_| {
                        let r = random.below(RESOURCES);
                        (r, fitting_access(ledger, r, random))
                    })
                    .collect();
                let term = if random.below(2) == 0 {
                    Term::Completion
                } else {
                    Term::Call
                };
                return Input::Lend {
                    holder: DEVICE,
                    term,
                    share: 1 + random.below(1 << 20),
                    items,
                };
            }
        }
    }
    match random.below(16) {
        0 | 1 => Input::Draw {
            quota: random.below(2),
            resource,
            kind: if resource == 0 {
                Kind::MountPoint
            } else {
                PAGE
            },
            amount: 1 + random.below(3),
        },
        2 => Input::Free { resource },
        3..=5 => {
            let count = 1 + random.below(3);
            let items = (0..count)
                .map(|_| {
                    let access = match random.below(3) {
                        0 => Access::Share,
                        1 => Access::Whole,
                        _ => Access::Rearrange,
                    };
                    (random.below(RESOURCES), access)
                })
                .collect();
            let term = match random.below(4) {
                0 => Term::Call,
                1 => Term::Completion,
                2 => Term::Mount,
                _ => Term::CrossHost,
            };
            let holder = Holder::Plugin(random.below(3));
            Input::Lend {
                holder,
                term,
                share: 1 + random.below(1 << 20),
                items,
            }
        }
        6 => Input::Commit {
            resource,
            name: random.below(4),
        },
        7 => Input::Publish { resource },
        8 => Input::Reclaim { resource },
        9 => Input::Mount {
            point: resource,
            implementation: random.below(4),
        },
        10 => Input::Unmount { point: resource },
        11 if !tokens.loans.is_empty() => {
            let i = pick(random, tokens.loans.len());
            let access = if random.below(2) == 0 {
                Access::Share
            } else {
                Access::Whole
            };
            tokens.loans[i].act(random.below(RESOURCES), access)
        }
        12 if !tokens.loans.is_empty() => {
            let i = pick(random, tokens.loans.len());
            let loan = tokens.loans.swap_remove(i);
            if random.below(2) == 0 {
                loan.returned()
            } else {
                let picks = (0..random.below(3))
                    .map(|_| (random.below(RESOURCES), random.below(RESOURCES)))
                    .collect();
                loan.rearranged(picks)
            }
        }
        13 if !tokens.watches.is_empty() => {
            let i = pick(random, tokens.watches.len());
            match random.below(3) {
                0 => tokens.watches[i].timed_out(),
                1 => tokens.watches.swap_remove(i).exited(1),
                _ => tokens.watches.swap_remove(i).expired(),
            }
        }
        14 if !tokens.fences.is_empty() => {
            let i = pick(random, tokens.fences.len());
            tokens.fences.swap_remove(i).revoked()
        }
        _ => Input::Draw {
            quota: 0,
            resource,
            kind: PAGE,
            amount: 1,
        },
    }
}

#[test]
fn the_invariant_holds_over_random_operation_sequences() {
    let mut accepted = 0_u64;
    let mut refused = 0_u64;
    let mut ended = 0_u64;
    let mut published = 0_u64;
    for seed in 1..=64_u64 {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut ledger = Ledger::new(vec![(0, 12), (1, 6)]);
        let mut tokens = Tokens::default();
        for _ in 0..400 {
            let input = random_input(&mut random, &mut tokens, &ledger);
            let before = snapshot(&ledger);
            let ending = matches!(
                input,
                Input::Return(_) | Input::Rearrange(_) | Input::End(_) | Input::Expire(_)
            );
            ledger.take(input);
            let outputs = drain(&mut ledger);
            if refusal(&outputs).is_some() {
                // A refused input changes nothing.
                assert_eq!(snapshot(&ledger), before, "seed {seed}");
                refused += 1;
            } else {
                accepted += 1;
                ended += u64::from(ending);
            }
            for output in outputs {
                match output {
                    Output::Lent(loan) => tokens.loans.push(loan),
                    Output::Watch(watch) => tokens.watches.push(watch),
                    Output::Fence(fence) => tokens.fences.push(fence),
                    _ => {}
                }
            }
            check(&ledger);
            published += ledger
                .resources()
                .filter(|(_, r)| matches!(r.lent, Element::Frac(..)))
                .count() as u64;
        }
    }
    // The generator reaches both outcomes, ends loans and keeps shares out often enough for the
    // checks above to mean something (it gives about 4,800 accepted, 20,800 refused, 850 ended and
    // 21,000 steps with shares out).
    assert!(accepted > 3_000, "accepted {accepted}");
    assert!(refused > 3_000, "refused {refused}");
    assert!(ended > 500, "ended {ended}");
    assert!(published > 1_000, "steps with shares out {published}");
}
