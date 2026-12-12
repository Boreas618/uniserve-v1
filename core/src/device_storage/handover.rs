//! The Storage Server's answer to a demand of an epoch for device memory that a leaving epoch of
//! the same deployment holds.
//!
//! Device memory is unified and used up in the steady state, so every byte a new epoch of a
//! deployment asks for during an update comes from the epoch that leaves (the predecessor of an
//! update, or the target of a rollback). The leaving epoch's holdings are released on different
//! conditions, some of which depend on the new epoch. The leaving epoch therefore states, when
//! the Storage Server asks, a release plan of one GPU ([`ReleaseStep`]): its releasable objects (a
//! region's tail segments and its step-page chunks) in the only order they can be released, since
//! a region gives memory back from its tail and pages that requests hold cannot be moved while
//! they hold them. Each object states its exact bytes and the requests that hold pages in it
//! ([`Holder`]); an object no request holds releases now. The plan leaves out what releases only
//! when the leaving epoch retires (its weights, graph pools and process storage), and it may cover
//! only the tail a demand needs: a later plan extends it toward the regions' heads.
//!
//! A demand is answered at once with one of three answers ([`Answer`]), never with "wait and
//! see":
//!
//! - grant it from the free quota, together with the leading objects of the plan that release now,
//!   which the Storage Server commands the leaving epoch to release;
//! - hand over first a holder of the next object, which only the leaving epoch has to act on: the
//!   holder's request leaves every object it holds once the hand over is done, and the demand is
//!   answered again then;
//! - refuse it with the exact shortfall when no condition the leaving epoch can meet alone gives
//!   the bytes.
//!
//! When the plan ends before the demand is met and the leaving epoch said it could extend it, the
//! Storage Server asks for the next part instead ([`Decision::Extend`]).
//!
//! Progress. [`HandoverBook::measure`] orders the book lexicographically by the bytes the leaving
//! epoch held when it first stated a plan less the bytes its plans covered since, the holdings of
//! the plan by requests no command named yet, the demands without an answer, and the commands not
//! yet done. Every answer and every command done makes it strictly smaller ([`HandoverBook::answer`],
//! [`HandoverBook::released`], [`HandoverBook::handed`]), and a later plan never makes it larger
//! ([`HandoverBook::declare`]), so an update's demands end in finitely many steps whatever the
//! order of events. A wait on the book is always a wait for a command the leaving epoch carries
//! out by itself: a hand over of a request whose pages are lent to the demanding epoch's import is
//! staged through the host, since the import would otherwise have to complete first.

use vstd::prelude::*;

verus! {

/// A request of a deployment, named by the epoch that first admitted it and the request number
/// that epoch's engine gave it. Both stay the same across hand overs and rollbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct RequestKey {
    /// The epoch that first admitted the request.
    pub origin: u64,
    /// The engine's number of the request in its first epoch.
    pub request: u64,
}

/// A request that holds pages in an object of a release plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct Holder {
    /// The request.
    pub request: RequestKey,
    /// Whether the pages are lent to the demanding epoch's import of the request, rather than held
    /// by the request on the leaving epoch.
    pub import: bool,
}

/// One object of a release plan: a region's tail segment or a step-page chunk that the leaving
/// epoch holds alone, whose bytes its ledger counts.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ReleaseStep {
    /// The leaving engine's name of the object, which a command repeats.
    pub object: u64,
    /// The exact bytes the object gives back, never zero.
    pub bytes: u64,
    /// The requests that hold pages in the object. An object without holders releases now: no
    /// request holds what it holds, or what it holds has a host copy or can be stored to the host
    /// first.
    pub holders: Vec<Holder>,
}

/// The answer to one demand.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Answer {
    /// Grant the demand: the free quota and the `release`d objects, which the leaving epoch is
    /// commanded to release, hold its bytes. The released bytes are booked to the demanding epoch.
    Grant { release: Vec<u64> },
    /// Hand `request` over first. With `host_stage`, its blocks are stored to the host and their
    /// device copies released before the demanding epoch loads them, since the demanding epoch's
    /// own import would otherwise have to complete first.
    Hand { request: RequestKey, host_stage: bool },
    /// Refuse the demand: `shortfall` bytes are missing after everything the leaving epoch can
    /// give, and with `retirement` they would be given by its retirement.
    Refuse { shortfall: u64, retirement: bool },
}

/// What the Storage Server does about one waiting demand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Answer it.
    Answer(Answer),
    /// Leave it: it was answered with hand overs not yet done.
    Wait,
    /// Ask the leaving epoch for the next part of its plan: the plan ended before the demand is
    /// met, and the leaving epoch can extend it.
    Extend,
}

/// Whether two request keys name the same request.
fn same_key(a: RequestKey, b: RequestKey) -> (same: bool)
    ensures
        same == (a == b),
{
    a.origin == b.origin && a.request == b.request
}

/// Whether an object releases now.
pub open spec fn releases_now(step: ReleaseStep) -> bool {
    step.holders@.len() == 0
}

/// The holdings of `holders` by requests outside `handing`.
pub open spec fn unnamed(holders: Seq<Holder>, handing: Seq<RequestKey>) -> nat
    decreases holders.len(),
{
    if holders.len() == 0 {
        0
    } else {
        (if handing.contains(holders[0].request) {
            0nat
        } else {
            1nat
        }) + unnamed(holders.drop_first(), handing)
    }
}

/// The holdings of the objects of `steps` by requests outside `handing`.
pub open spec fn bindings(steps: Seq<ReleaseStep>, handing: Seq<RequestKey>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        unnamed(steps[0].holders@, handing) + bindings(steps.drop_first(), handing)
    }
}

/// The bytes of the objects of `steps` that release now.
pub open spec fn now_sum(steps: Seq<ReleaseStep>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        (if releases_now(steps[0]) {
            steps[0].bytes as nat
        } else {
            0nat
        }) + now_sum(steps.drop_first())
    }
}

/// Whether every object of `steps` releases now.
pub open spec fn all_now(steps: Seq<ReleaseStep>) -> bool {
    forall|i: int| 0 <= i < steps.len() ==> releases_now(#[trigger] steps[i])
}

/// Whether every object of `steps` gives back some bytes.
pub open spec fn well_formed(steps: Seq<ReleaseStep>) -> bool {
    forall|i: int| 0 <= i < steps.len() ==> #[trigger] steps[i].bytes > 0
}

/// The bytes of the objects of `steps`.
pub open spec fn bytes_sum(steps: Seq<ReleaseStep>) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        steps[0].bytes as nat + bytes_sum(steps.drop_first())
    }
}

/// The holders of `holders` other than `request`.
pub open spec fn without(holders: Seq<Holder>, request: RequestKey) -> Seq<Holder>
    decreases holders.len(),
{
    if holders.len() == 0 {
        holders
    } else if holders[0].request == request {
        without(holders.drop_first(), request)
    } else {
        seq![holders[0]] + without(holders.drop_first(), request)
    }
}

proof fn lemma_without_concat(a: Seq<Holder>, b: Seq<Holder>, request: RequestKey)
    ensures
        without(a + b, request) == without(a, request) + without(b, request),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a + b =~= b);
        assert(without(a, request) =~= Seq::<Holder>::empty());
        assert(Seq::<Holder>::empty() + without(b, request) =~= without(b, request));
    } else {
        assert((a + b).drop_first() =~= a.drop_first() + b);
        assert((a + b)[0] == a[0]);
        lemma_without_concat(a.drop_first(), b, request);
        if a[0].request != request {
            assert(seq![a[0]] + (without(a.drop_first(), request) + without(b, request)) =~= (seq![
                a[0],
            ] + without(a.drop_first(), request)) + without(b, request));
        }
    }
}

proof fn lemma_now_concat(a: Seq<ReleaseStep>, b: Seq<ReleaseStep>)
    ensures
        now_sum(a + b) == now_sum(a) + now_sum(b),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a + b =~= b);
    } else {
        assert((a + b).drop_first() =~= a.drop_first() + b);
        lemma_now_concat(a.drop_first(), b);
    }
}

proof fn lemma_bindings_concat(a: Seq<ReleaseStep>, b: Seq<ReleaseStep>, h: Seq<RequestKey>)
    ensures
        bindings(a + b, h) == bindings(a, h) + bindings(b, h),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a + b =~= b);
    } else {
        assert((a + b).drop_first() =~= a.drop_first() + b);
        lemma_bindings_concat(a.drop_first(), b, h);
    }
}

/// A plan of one object weighs what the object weighs.
proof fn lemma_single(step: ReleaseStep, h: Seq<RequestKey>)
    ensures
        now_sum(seq![step]) == if releases_now(step) {
            step.bytes as nat
        } else {
            0nat
        },
        bindings(seq![step], h) == unnamed(step.holders@, h),
{
    let one = seq![step];
    assert(one[0] == step);
    assert(one.drop_first() =~= Seq::<ReleaseStep>::empty());
    assert(now_sum(Seq::<ReleaseStep>::empty()) == 0);
    assert(bindings(Seq::<ReleaseStep>::empty(), h) == 0);
}

/// The bytes the leading `k` objects of `steps` release now grow by object `k`'s.
proof fn lemma_now_take(steps: Seq<ReleaseStep>, k: int)
    requires
        0 <= k < steps.len(),
    ensures
        now_sum(steps.take(k + 1)) == now_sum(steps.take(k)) + if releases_now(steps[k]) {
            steps[k].bytes as nat
        } else {
            0nat
        },
{
    assert(steps.take(k + 1) =~= steps.take(k) + seq![steps[k]]);
    lemma_now_concat(steps.take(k), seq![steps[k]]);
    lemma_single(steps[k], Seq::empty());
}

/// Objects without holders count no holdings.
proof fn lemma_bindings_now(steps: Seq<ReleaseStep>, h: Seq<RequestKey>)
    requires
        all_now(steps),
    ensures
        bindings(steps, h) == 0,
    decreases steps.len(),
{
    if steps.len() > 0 {
        assert(releases_now(steps[0]));
        assert(steps[0].holders@ =~= Seq::<Holder>::empty());
        assert forall|i: int| 0 <= i < steps.drop_first().len() implies releases_now(
            #[trigger] steps.drop_first()[i],
        ) by {
            assert(steps.drop_first()[i] == steps[i + 1]);
        };
        lemma_bindings_now(steps.drop_first(), h);
    }
}

/// A well-formed plan whose objects give back no bytes has no objects.
proof fn lemma_bytes_empty(steps: Seq<ReleaseStep>)
    requires
        well_formed(steps),
        bytes_sum(steps) == 0,
    ensures
        steps.len() == 0,
{
    if steps.len() > 0 {
        assert(steps[0].bytes > 0);
    }
}

/// A larger set of named requests leaves no more holdings unnamed, and strictly fewer when one
/// holder's request is named only in the larger set.
proof fn lemma_unnamed_grow(hs: Seq<Holder>, a: Seq<RequestKey>, b: Seq<RequestKey>, j: int)
    requires
        forall|r: RequestKey| a.contains(r) ==> b.contains(r),
    ensures
        unnamed(hs, b) <= unnamed(hs, a),
        0 <= j < hs.len() && b.contains(hs[j].request) && !a.contains(hs[j].request) ==> unnamed(
            hs,
            b,
        ) < unnamed(hs, a),
    decreases hs.len(),
{
    if hs.len() > 0 {
        lemma_unnamed_grow(hs.drop_first(), a, b, j - 1);
        if 0 < j < hs.len() {
            assert(hs.drop_first()[j - 1] == hs[j]);
        }
    }
}

/// Plans of the same objects in which each object leaves no more holdings unnamed leave no more
/// together, and strictly fewer when one object does.
proof fn lemma_bindings_pointwise(
    a: Seq<ReleaseStep>,
    ha: Seq<RequestKey>,
    b: Seq<ReleaseStep>,
    hb: Seq<RequestKey>,
    k: int,
)
    requires
        a.len() == b.len(),
        forall|i: int|
            0 <= i < a.len() ==> unnamed(#[trigger] a[i].holders@, ha) <= unnamed(
                b[i].holders@,
                hb,
            ),
    ensures
        bindings(a, ha) <= bindings(b, hb),
        0 <= k < a.len() && unnamed(a[k].holders@, ha) < unnamed(b[k].holders@, hb) ==> bindings(
            a,
            ha,
        ) < bindings(b, hb),
    decreases a.len(),
{
    if a.len() > 0 {
        assert forall|i: int| 0 <= i < a.drop_first().len() implies unnamed(
            #[trigger] a.drop_first()[i].holders@,
            ha,
        ) <= unnamed(b.drop_first()[i].holders@, hb) by {
            assert(a.drop_first()[i] == a[i + 1]);
            assert(b.drop_first()[i] == b[i + 1]);
        };
        assert(unnamed(a[0].holders@, ha) <= unnamed(b[0].holders@, hb));
        lemma_bindings_pointwise(a.drop_first(), ha, b.drop_first(), hb, k - 1);
        if 0 < k < a.len() {
            assert(a.drop_first()[k - 1] == a[k]);
            assert(b.drop_first()[k - 1] == b[k]);
        }
    }
}

/// Taking a named request out of the holders and out of the named requests leaves the unnamed
/// holdings as they were.
proof fn lemma_unnamed_without(
    hs: Seq<Holder>,
    request: RequestKey,
    before: Seq<RequestKey>,
    after: Seq<RequestKey>,
)
    requires
        before.contains(request),
        forall|r: RequestKey| r != request ==> (after.contains(r) <==> before.contains(r)),
    ensures
        unnamed(without(hs, request), after) == unnamed(hs, before),
    decreases hs.len(),
{
    if hs.len() > 0 {
        lemma_unnamed_without(hs.drop_first(), request, before, after);
        if hs[0].request != request {
            let rest = without(hs.drop_first(), request);
            let w = seq![hs[0]] + rest;
            assert(w[0] == hs[0]);
            assert(w.drop_first() =~= rest);
        }
    }
}

/// Whether `decision` is what [`decide`] decides for a demand of `need` bytes with `free` bytes
/// free, the plan `steps`, the requests whose hand over is commanded `handing`, whether the plan
/// covers every object the leaving epoch can release before it retires (`complete`), and whether
/// it holds bytes on the GPU besides the plan (`retires`).
pub open spec fn decided(
    free: u64,
    need: u64,
    steps: Seq<ReleaseStep>,
    handing: Seq<RequestKey>,
    complete: bool,
    retires: bool,
    decision: Decision,
) -> bool {
    match decision {
        Decision::Answer(answer) => answered(free, need, steps, handing, complete, retires, answer),
        Decision::Wait => waits_for_hand(steps, handing),
        Decision::Extend => !complete && all_now(steps) && free as nat + now_sum(steps)
            < need as nat,
    }
}

/// Whether `answer` is the answer [`decide`] gives (see [`decided`]).
pub open spec fn answered(
    free: u64,
    need: u64,
    steps: Seq<ReleaseStep>,
    handing: Seq<RequestKey>,
    complete: bool,
    retires: bool,
    answer: Answer,
) -> bool {
    match answer {
        Answer::Grant { release } => {
            let k = release@.len() as int;
            &&& k <= steps.len()
            &&& all_now(steps.take(k))
            &&& forall|i: int| 0 <= i < k ==> #[trigger] release@[i] == steps[i].object
            &&& free as nat + now_sum(steps.take(k)) >= need as nat
        },
        Answer::Hand { request, host_stage } => exists|k: int, j: int|
            #![trigger steps[k].holders@[j]]
            0 <= k < steps.len() && all_now(steps.take(k)) && free as nat + now_sum(steps.take(k))
                < need as nat && 0 <= j < steps[k].holders@.len() && steps[k].holders@[j]
                == (Holder { request, import: host_stage }) && !handing.contains(request),
        Answer::Refuse { shortfall, retirement } => complete && all_now(steps) && free as nat
            + now_sum(steps) < need as nat && shortfall as nat == need as nat - free as nat
            - now_sum(steps) && retirement == retires,
    }
}

/// Whether a demand already has its answer in a hand over not yet done: the first object of
/// `steps` that does not release now has holders, all of whose requests are in `handing`.
pub open spec fn waits_for_hand(steps: Seq<ReleaseStep>, handing: Seq<RequestKey>) -> bool {
    exists|k: int|
        #![trigger steps[k]]
        0 <= k < steps.len() && all_now(steps.take(k)) && steps[k].holders@.len() > 0
            && forall|j: int|
            0 <= j < steps[k].holders@.len() ==> handing.contains(
                #[trigger] steps[k].holders@[j].request,
            )
}

/// Whether `handing` contains `key`.
fn contains_key(handing: &Vec<RequestKey>, key: RequestKey) -> (found: bool)
    ensures
        found == handing@.contains(key),
{
    let mut i: usize = 0;
    while i < handing.len()
        invariant
            0 <= i <= handing@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] handing@[j] != key,
        decreases handing@.len() - i,
    {
        if same_key(handing[i], key) {
            proof {
                assert(handing@[i as int] == key);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// What the Storage Server does about a demand of `need` bytes when `free` bytes of the quota are
/// free and the leaving epoch's plan, less the objects already released, is `steps` (tail first).
///
/// Objects are taken in the plan's order: an object can give its bytes back only once every object
/// before it did. The demand is granted when the free bytes and the leading objects that release
/// now hold `need`. Otherwise the first object with holders decides: its first holder no command
/// named yet is handed over, and when a command named every holder the demand waits for them. A
/// plan that ends first is extended unless it is `complete`, and a complete one refuses the demand
/// with the exact shortfall, which the leaving epoch's retirement gives when it `retires`.
fn decide(
    free: u64,
    need: u64,
    steps: &Vec<ReleaseStep>,
    handing: &Vec<RequestKey>,
    complete: bool,
    retires: bool,
) -> (decision: Decision)
    ensures
        decided(free, need, steps@, handing@, complete, retires, decision),
{
    let mut held: u64 = free;
    let mut release: Vec<u64> = Vec::new();
    proof {
        assert(steps@.take(0) =~= Seq::<ReleaseStep>::empty());
    }
    if held >= need {
        return Decision::Answer(Answer::Grant { release });
    }
    let mut k: usize = 0;
    while k < steps.len()
        invariant
            0 <= k <= steps@.len(),
            release@.len() == k,
            all_now(steps@.take(k as int)),
            forall|i: int| 0 <= i < k ==> #[trigger] release@[i] == steps@[i].object,
            held as nat == free as nat + now_sum(steps@.take(k as int)),
            held < need,
        decreases steps@.len() - k,
    {
        let step = &steps[k];
        proof {
            lemma_now_take(steps@, k as int);
        }
        if step.holders.len() == 0 {
            release.push(step.object);
            proof {
                assert forall|i: int| 0 <= i < k + 1 implies releases_now(
                    #[trigger] steps@.take(k as int + 1)[i],
                ) by {
                    if i < k {
                        assert(steps@.take(k as int + 1)[i] == steps@.take(k as int)[i]);
                    }
                };
            }
            if step.bytes >= need - held {
                return Decision::Answer(Answer::Grant { release });
            }
            held = held + step.bytes;
            k = k + 1;
        } else {
            let mut j: usize = 0;
            while j < step.holders.len()
                invariant
                    0 <= j <= step.holders@.len(),
                    forall|m: int| 0 <= m < j ==> handing@.contains(
                        #[trigger] step.holders@[m].request,
                    ),
                    0 <= k < steps@.len(),
                    *step == steps@[k as int],
                    step.holders@.len() > 0,
                    all_now(steps@.take(k as int)),
                    held as nat == free as nat + now_sum(steps@.take(k as int)),
                    held < need,
                decreases step.holders@.len() - j,
            {
                let holder = step.holders[j];
                if !contains_key(handing, holder.request) {
                    return Decision::Answer(
                        Answer::Hand { request: holder.request, host_stage: holder.import },
                    );
                }
                j = j + 1;
            }
            return Decision::Wait;
        }
    }
    proof {
        assert(steps@.take(k as int) =~= steps@);
    }
    if complete {
        Decision::Answer(Answer::Refuse { shortfall: need - held, retirement: retires })
    } else {
        Decision::Extend
    }
}

/// The leaving epoch's plan of one GPU and the state of the commands the Storage Server sent for
/// it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct HandoverBook {
    /// The objects of the plan no grant released yet, tail first.
    steps: Vec<ReleaseStep>,
    /// The requests whose hand over is commanded and not yet done.
    handing: Vec<RequestKey>,
    /// The demands waiting for an answer.
    waiting: u64,
    /// The release commands sent and not yet done.
    releasing: u64,
    /// Whether a plan was taken.
    declared: bool,
    /// Whether the plan covers every object the leaving epoch can release before it retires.
    complete: bool,
    /// The bytes the leaving epoch held alone on the GPU when its first plan was taken: no plan
    /// covers more.
    cap: u64,
    /// The bytes of every object the plans covered, released or not.
    covered: u64,
}

/// The book's progress measure, compared lexicographically.
pub open spec fn measure_lt(a: (nat, nat, nat, nat), b: (nat, nat, nat, nat)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && (a.1 < b.1 || (a.1 == b.1 && (a.2 < b.2 || (a.2 == b.2 && a.3
        < b.3)))))
}

/// The measure is no larger.
pub open spec fn measure_le(a: (nat, nat, nat, nat), b: (nat, nat, nat, nat)) -> bool {
    measure_lt(a, b) || a == b
}

impl HandoverBook {
    /// The well-formedness every operation keeps.
    pub closed spec fn wf(self) -> bool {
        well_formed(self.steps@) && self.covered <= self.cap
    }

    /// The plan's objects no grant released yet.
    pub closed spec fn steps_spec(self) -> Seq<ReleaseStep> {
        self.steps@
    }

    /// The requests whose hand over is commanded and not yet done.
    pub closed spec fn handing_spec(self) -> Seq<RequestKey> {
        self.handing@
    }

    /// The demands waiting for an answer.
    pub closed spec fn waiting_spec(self) -> nat {
        self.waiting as nat
    }

    /// The release commands sent and not yet done.
    pub closed spec fn releasing_spec(self) -> nat {
        self.releasing as nat
    }

    /// Whether a plan was taken.
    pub closed spec fn is_declared_spec(self) -> bool {
        self.declared
    }

    /// Whether the plan covers every object the leaving epoch can release before it retires.
    pub closed spec fn complete_spec(self) -> bool {
        self.complete
    }

    /// The bytes no plan covered yet, the holdings by requests no command named, the demands
    /// without an answer, and the commands not yet done.
    pub closed spec fn measure(self) -> (nat, nat, nat, nat) {
        (
            (self.cap - self.covered) as nat,
            bindings(self.steps@, self.handing@),
            self.waiting as nat,
            self.releasing as nat + self.handing@.len(),
        )
    }

    /// An empty book.
    pub fn new() -> (book: Self)
        ensures
            book.wf(),
            book.measure() == (0nat, 0nat, 0nat, 0nat),
            book.steps_spec().len() == 0,
    {
        Self {
            steps: Vec::new(),
            handing: Vec::new(),
            waiting: 0,
            releasing: 0,
            declared: false,
            complete: false,
            cap: 0,
            covered: 0,
        }
    }

    /// Whether a plan was taken.
    pub fn is_declared(&self) -> (declared: bool)
        ensures
            declared == self.is_declared_spec(),
    {
        self.declared
    }

    /// Whether no demand waits and no command is outstanding.
    pub fn is_settled(&self) -> (settled: bool)
        ensures
            settled == (self.measure().2 == 0 && self.measure().3 == 0),
    {
        self.waiting == 0 && self.releasing == 0 && self.handing.len() == 0
    }

    /// The demands waiting for an answer.
    pub fn waiting(&self) -> (waiting: u64)
        ensures
            waiting as nat == self.waiting_spec(),
    {
        self.waiting
    }

    /// Records a demand that waits for an answer.
    pub fn demand(&mut self)
        requires
            old(self).wf(),
            old(self).waiting_spec() < u64::MAX,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            final(self).measure() == (
                old(self).measure().0,
                old(self).measure().1,
                old(self).measure().2 + 1,
                old(self).measure().3,
            ),
    {
        self.waiting = self.waiting + 1;
    }

    /// Takes back a demand that waits, because its requester left or its update ended.
    pub fn withdraw(&mut self)
        requires
            old(self).wf(),
            old(self).waiting_spec() > 0,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            measure_lt(final(self).measure(), old(self).measure()),
    {
        self.waiting = self.waiting - 1;
    }

    /// The holdings of `holders` by requests outside `handing`.
    fn unnamed_count(holders: &Vec<Holder>, handing: &Vec<RequestKey>) -> (count: u64)
        ensures
            count as nat == unnamed(holders@, handing@),
    {
        let mut count: u64 = 0;
        let mut i: usize = holders.len();
        proof {
            assert(holders@.skip(holders@.len() as int) =~= Seq::<Holder>::empty());
        }
        while i > 0
            invariant
                0 <= i <= holders@.len(),
                count as nat == unnamed(holders@.skip(i as int), handing@),
                count as nat <= holders@.len() - i,
                holders@.len() <= usize::MAX,
            decreases i,
        {
            i = i - 1;
            proof {
                let s = holders@.skip(i as int);
                assert(s[0] == holders@[i as int]);
                assert(s.drop_first() =~= holders@.skip(i + 1));
            }
            if !contains_key(handing, holders[i].request) {
                count = count + 1;
            }
        }
        proof {
            assert(holders@.skip(0) =~= holders@);
        }
        count
    }

    /// The holdings of a plan by requests outside `handing`, or `None` when the plan is not well
    /// formed.
    fn bindings_total(steps: &Vec<ReleaseStep>, handing: &Vec<RequestKey>) -> (total: Option<u128>)
        ensures
            total is Some <==> well_formed(steps@),
            total matches Some(t) ==> t as nat == bindings(steps@, handing@),
    {
        let mut total: u128 = 0;
        let mut i: usize = steps.len();
        proof {
            assert(steps@.skip(steps@.len() as int) =~= Seq::<ReleaseStep>::empty());
        }
        while i > 0
            invariant
                0 <= i <= steps@.len(),
                total as nat == bindings(steps@.skip(i as int), handing@),
                total as nat <= (steps@.len() - i) * (u64::MAX as nat),
                well_formed(steps@.skip(i as int)),
                steps@.len() <= usize::MAX,
            decreases i,
        {
            i = i - 1;
            let step = &steps[i];
            proof {
                assert(steps@.skip(i as int) =~= seq![steps@[i as int]] + steps@.skip(i + 1));
                lemma_bindings_concat(seq![steps@[i as int]], steps@.skip(i + 1), handing@);
                lemma_single(steps@[i as int], handing@);
                assert((steps@.len() - i) * (u64::MAX as nat) == (steps@.len() - (i + 1)) * (
                u64::MAX as nat) + u64::MAX as nat) by (nonlinear_arith);
                assert((steps@.len() - i) * (u64::MAX as nat) <= usize::MAX as nat * (
                u64::MAX as nat)) by (nonlinear_arith)
                    requires
                        steps@.len() - i <= usize::MAX as nat,
                ;
                assert(usize::MAX as nat * (u64::MAX as nat) < u128::MAX as nat) by (
                nonlinear_arith);
            }
            if step.bytes == 0 {
                proof {
                    assert(!well_formed(steps@)) by {
                        assert(steps@[i as int] == *step);
                    };
                }
                return None;
            }
            let count = Self::unnamed_count(&step.holders, handing);
            total = total + count as u128;
            proof {
                assert forall|j: int| 0 <= j < steps@.skip(i as int).len() implies #[trigger] steps@.skip(
                    i as int,
                )[j].bytes > 0 by {
                    if j > 0 {
                        assert(steps@.skip(i as int)[j] == steps@.skip(i + 1)[j - 1]);
                    }
                };
            }
        }
        proof {
            assert(steps@.skip(0) =~= steps@);
        }
        Some(total)
    }

    /// The bytes of `steps[from..]`, saturated at `u64::MAX`.
    fn bytes_from(steps: &Vec<ReleaseStep>, from: usize) -> (total: u64)
        requires
            from <= steps@.len(),
        ensures
            total as nat == if bytes_sum(steps@.skip(from as int)) <= u64::MAX {
                bytes_sum(steps@.skip(from as int))
            } else {
                u64::MAX as nat
            },
    {
        let mut total: u64 = 0;
        let mut i: usize = steps.len();
        proof {
            assert(steps@.skip(steps@.len() as int) =~= Seq::<ReleaseStep>::empty());
        }
        while i > from
            invariant
                from <= i <= steps@.len(),
                total as nat == if bytes_sum(steps@.skip(i as int)) <= u64::MAX {
                    bytes_sum(steps@.skip(i as int))
                } else {
                    u64::MAX as nat
                },
            decreases i - from,
        {
            i = i - 1;
            proof {
                let s = steps@.skip(i as int);
                assert(s[0] == steps@[i as int]);
                assert(s.drop_first() =~= steps@.skip(i + 1));
            }
            total = total.saturating_add(steps[i].bytes);
        }
        total
    }

    /// Takes the leaving epoch's plan of the GPU in place of the objects no grant released yet.
    ///
    /// `complete` states whether the plan covers every object the leaving epoch can release before
    /// it retires. The first plan of a book is taken when it covers no more than `held`, the bytes
    /// the leaving epoch holds alone on the GPU, which bounds every later plan. A later plan begins
    /// with the book's objects, each with the same name and bytes and no more holders no command
    /// named, less any leading ones released already, and may append objects that release after
    /// them, toward the regions' heads, as long as every plan together covers no more than the
    /// first bound. Every object gives back some
    /// bytes. A plan that is not taken (`false`) leaves the book as it was, and the Storage Server
    /// treats the leaving epoch's report as failed.
    pub fn declare(&mut self, steps: Vec<ReleaseStep>, complete: bool, held: u64) -> (taken: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            taken ==> final(self).steps_spec() == steps@,
            !taken ==> *final(self) == *old(self),
            final(self).handing_spec() == old(self).handing_spec(),
            final(self).waiting_spec() == old(self).waiting_spec(),
            final(self).releasing_spec() == old(self).releasing_spec(),
            old(self).is_declared_spec() ==> measure_le(final(self).measure(), old(self).measure()),
    {
        if Self::bindings_total(&steps, &self.handing).is_none() {
            return false;
        }
        assert(well_formed(steps@));
        if !self.declared {
            let total = Self::bytes_from(&steps, 0);
            if total > held || total == u64::MAX {
                return false;
            }
            self.steps = steps;
            self.declared = true;
            self.complete = complete;
            self.cap = held;
            self.covered = total;
            return true;
        }
        let ghost before = self.steps@;
        let ghost handing = self.handing@;
        // The book's leading objects the plan leaves out were released already, by a command on
        // another GPU that releases the same region's segments on every rank.
        let mut dropped: usize = 0;
        if steps.len() == 0 {
            dropped = self.steps.len();
        } else {
            while dropped < self.steps.len() && self.steps[dropped].object != steps[0].object
                invariant
                    0 <= dropped <= self.steps@.len(),
                    steps@.len() > 0,
                decreases self.steps@.len() - dropped,
            {
                dropped = dropped + 1;
            }
        }
        let total = self.steps.len();
        let kept = total - dropped;
        if steps.len() < kept {
            return false;
        }
        let mut i: usize = 0;
        while i < kept
            invariant
                0 <= i <= kept,
                dropped + kept == total,
                total == self.steps@.len(),
                kept <= steps@.len(),
                self.steps@ == before,
                self.handing@ == handing,
                *self == *old(self),
                old(self).wf(),
                old(self).is_declared_spec(),
                well_formed(steps@),
                forall|m: int|
                    0 <= m < i ==> unnamed(#[trigger] steps@[m].holders@, handing) <= unnamed(
                        before[m + dropped].holders@,
                        handing,
                    ),
            decreases kept - i,
        {
            let old_step = &self.steps[dropped + i];
            if steps[i].object != old_step.object || steps[i].bytes != old_step.bytes
                || Self::unnamed_count(&steps[i].holders, &self.handing) > Self::unnamed_count(
                &old_step.holders,
                &self.handing,
            ) {
                return false;
            }
            i = i + 1;
        }
        let added = Self::bytes_from(&steps, kept);
        if added == u64::MAX || added > self.cap - self.covered {
            return false;
        }
        proof {
            let rest = before.skip(dropped as int);
            assert(before =~= before.take(dropped as int) + rest);
            lemma_bindings_concat(before.take(dropped as int), rest, handing);
            let fresh = steps@.skip(kept as int);
            assert(steps@ =~= steps@.take(kept as int) + fresh);
            lemma_bindings_concat(steps@.take(kept as int), fresh, handing);
            assert forall|m: int| 0 <= m < rest.len() implies unnamed(
                #[trigger] steps@.take(kept as int)[m].holders@,
                handing,
            ) <= unnamed(rest[m].holders@, handing) by {
                assert(steps@.take(kept as int)[m] == steps@[m]);
                assert(rest[m] == before[m + dropped]);
            };
            lemma_bindings_pointwise(steps@.take(kept as int), handing, rest, handing, -1);
            if added == 0 {
                lemma_bytes_empty(fresh);
                assert(fresh.len() == 0);
                assert(bindings(fresh, handing) == 0);
            }
        }
        self.steps = steps;
        self.complete = complete;
        self.covered = self.covered + added;
        true
    }

    /// Answers one waiting demand of `need` bytes with `free` bytes of the quota free, and records
    /// the command the answer sends: the objects a grant releases leave the plan, and the request a
    /// hand over names is commanded. `None` leaves the book as it was: the demand already has its
    /// answer, hand overs not yet done. Any answer makes the measure strictly smaller.
    pub fn answer(&mut self, free: u64, need: u64, retires: bool) -> (decision: Decision)
        requires
            old(self).wf(),
            old(self).waiting_spec() > 0,
            old(self).measure().3 < u64::MAX,
        ensures
            final(self).wf(),
            decided(
                free,
                need,
                old(self).steps_spec(),
                old(self).handing_spec(),
                old(self).complete_spec(),
                retires,
                decision,
            ),
            decision is Answer ==> measure_lt(final(self).measure(), old(self).measure()),
            !(decision is Answer) ==> *final(self) == *old(self),
    {
        let decision = decide(free, need, &self.steps, &self.handing, self.complete, retires);
        let ghost before = self.steps@;
        let ghost handing = self.handing@;
        match &decision {
            Decision::Wait | Decision::Extend => {},
            Decision::Answer(Answer::Grant { release }) => {
                let k = release.len();
                let mut removed: usize = 0;
                while removed < k
                    invariant
                        0 <= removed <= k <= before.len(),
                        self.steps@ =~= before.skip(removed as int),
                        self.handing@ == handing,
                    decreases k - removed,
                {
                    let _ = self.steps.remove(0);
                    proof {
                        assert(before.skip(removed as int).remove(0) =~= before.skip(
                            removed + 1,
                        ));
                    }
                    removed = removed + 1;
                }
                proof {
                    assert(before =~= before.take(k as int) + before.skip(k as int));
                    lemma_bindings_concat(before.take(k as int), before.skip(k as int), handing);
                    lemma_bindings_now(before.take(k as int), handing);
                    assert forall|j: int| 0 <= j < self.steps@.len() implies #[trigger] self.steps@[j].bytes
                        > 0 by {
                        assert(self.steps@[j] == before[j + k]);
                    };
                }
                self.waiting = self.waiting - 1;
                if k > 0 {
                    self.releasing = self.releasing + 1;
                }
            },
            Decision::Answer(Answer::Hand { request, .. }) => {
                let ghost staged = match decision {
                    Decision::Answer(Answer::Hand { host_stage, .. }) => host_stage,
                    _ => false,
                };
                let ghost (k, j) = choose|k: int, j: int|
                    #![trigger before[k].holders@[j]]
                    0 <= k < before.len() && all_now(before.take(k)) && free as nat + now_sum(
                        before.take(k),
                    ) < need as nat && 0 <= j < before[k].holders@.len() && before[k].holders@[j]
                        == (Holder { request: *request, import: staged }) && !handing.contains(
                        *request,
                    );
                self.handing.push(*request);
                proof {
                    let after = self.handing@;
                    assert(after =~= handing.push(*request));
                    assert forall|r: RequestKey| handing.contains(r) implies after.contains(r) by {
                        let m = choose|m: int| 0 <= m < handing.len() && handing[m] == r;
                        assert(after[m] == r);
                    };
                    assert(after.contains(*request)) by {
                        assert(after[handing.len() as int] == *request);
                    };
                    assert forall|i: int| 0 <= i < before.len() implies unnamed(
                        #[trigger] before[i].holders@,
                        after,
                    ) <= unnamed(before[i].holders@, handing) by {
                        lemma_unnamed_grow(before[i].holders@, handing, after, -1);
                    };
                    lemma_unnamed_grow(before[k].holders@, handing, after, j);
                    lemma_bindings_pointwise(before, after, before, handing, k);
                }
            },
            Decision::Answer(Answer::Refuse { .. }) => {
                self.waiting = self.waiting - 1;
            },
        }
        decision
    }

    /// The bytes of the plan's objects no grant released yet, saturated at `u64::MAX`.
    pub fn planned_bytes(&self) -> u64 {
        let mut total: u64 = 0;
        let mut i: usize = 0;
        while i < self.steps.len()
            invariant
                0 <= i <= self.steps@.len(),
            decreases self.steps@.len() - i,
        {
            total = total.saturating_add(self.steps[i].bytes);
            i = i + 1;
        }
        total
    }

    /// Records that a release command was done.
    pub fn released(&mut self)
        requires
            old(self).wf(),
            old(self).releasing_spec() > 0,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            measure_lt(final(self).measure(), old(self).measure()),
    {
        self.releasing = self.releasing - 1;
    }

    /// The holders of `holders` other than `request`.
    fn holders_without(holders: &Vec<Holder>, request: RequestKey) -> (kept: Vec<Holder>)
        ensures
            kept@ == without(holders@, request),
    {
        let mut kept: Vec<Holder> = Vec::new();
        let mut i: usize = 0;
        proof {
            assert(holders@.take(0) =~= Seq::<Holder>::empty());
        }
        while i < holders.len()
            invariant
                0 <= i <= holders@.len(),
                kept@ == without(holders@.take(i as int), request),
            decreases holders@.len() - i,
        {
            let holder = holders[i];
            proof {
                assert(holders@.take(i + 1) =~= holders@.take(i as int) + seq![holder]);
                lemma_without_concat(holders@.take(i as int), seq![holder], request);
                let one = seq![holder];
                assert(one[0] == holder);
                assert(one.drop_first() =~= Seq::<Holder>::empty());
                assert(without(Seq::<Holder>::empty(), request) =~= Seq::<Holder>::empty());
                assert(without(one, request) =~= if holder.request == request {
                    Seq::<Holder>::empty()
                } else {
                    one
                }) by {
                    if holder.request != request {
                        assert(seq![one[0]] + without(one.drop_first(), request) =~= one);
                    }
                };
            }
            if !same_key(holder.request, request) {
                kept.push(holder);
            }
            i = i + 1;
        }
        proof {
            assert(holders@.take(holders@.len() as int) =~= holders@);
        }
        kept
    }

    /// Records that the hand over of `request` was done: the request leaves every object's
    /// holders, and the waiting demands are answered again. Returns whether its hand over was
    /// commanded.
    pub fn handed(&mut self, request: RequestKey) -> (found: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            found ==> measure_lt(final(self).measure(), old(self).measure()),
            !found ==> *final(self) == *old(self),
    {
        let mut at: usize = 0;
        while at < self.handing.len() && !same_key(self.handing[at], request)
            invariant
                0 <= at <= self.handing@.len(),
            decreases self.handing@.len() - at,
        {
            at = at + 1;
        }
        if at == self.handing.len() {
            return false;
        }
        let ghost before = self.steps@;
        let ghost handing = self.handing@;
        let mut steps: Vec<ReleaseStep> = Vec::new();
        let mut i: usize = 0;
        while i < self.steps.len()
            invariant
                0 <= i <= self.steps@.len(),
                self.steps@ == before,
                self.handing@ == handing,
                steps@.len() == i,
                forall|m: int|
                    0 <= m < i ==> #[trigger] steps@[m].bytes == before[m].bytes && steps@[m].holders@
                        == without(before[m].holders@, request),
            decreases self.steps@.len() - i,
        {
            let step = &self.steps[i];
            let holders = Self::holders_without(&step.holders, request);
            steps.push(ReleaseStep { object: step.object, bytes: step.bytes, holders });
            i = i + 1;
        }
        let _ = self.handing.remove(at);
        proof {
            let after = self.handing@;
            assert(after =~= handing.remove(at as int));
            assert(handing[at as int] == request);
            assert(handing.contains(request));
            assert forall|r: RequestKey| r != request implies (after.contains(r)
                <==> handing.contains(r)) by {
                if after.contains(r) {
                    let m = choose|m: int| 0 <= m < after.len() && after[m] == r;
                    if m < at {
                        assert(handing[m] == r);
                    } else {
                        assert(handing[m + 1] == r);
                    }
                }
                if handing.contains(r) {
                    let m = choose|m: int| 0 <= m < handing.len() && handing[m] == r;
                    assert(m != at);
                    if m < at {
                        assert(after[m] == r);
                    } else {
                        assert(after[m - 1] == r);
                    }
                }
            };
            assert forall|m: int| 0 <= m < steps@.len() implies unnamed(
                #[trigger] steps@[m].holders@,
                after,
            ) <= unnamed(before[m].holders@, handing) by {
                assert(steps@[m].bytes == before[m].bytes);
                lemma_unnamed_without(before[m].holders@, request, handing, after);
            };
            lemma_bindings_pointwise(steps@, after, before, handing, -1);
            assert forall|m: int| 0 <= m < steps@.len() implies #[trigger] steps@[m].bytes > 0 by {
                assert(steps@[m].bytes == before[m].bytes);
            };
        }
        self.steps = steps;
        true
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn key(request: u64) -> RequestKey {
        RequestKey { origin: 3, request }
    }

    fn now(object: u64, bytes: u64) -> ReleaseStep {
        ReleaseStep {
            object,
            bytes,
            holders: Vec::new(),
        }
    }

    fn held(object: u64, bytes: u64, holders: &[(u64, bool)]) -> ReleaseStep {
        ReleaseStep {
            object,
            bytes,
            holders: holders
                .iter()
                .map(|&(request, import)| Holder {
                    request: key(request),
                    import,
                })
                .collect(),
        }
    }

    fn book(steps: Vec<ReleaseStep>, complete: bool) -> HandoverBook {
        let mut book = HandoverBook::new();
        assert!(book.declare(steps, complete, 16 * GIB));
        book
    }

    fn grant(release: Vec<u64>) -> Decision {
        Decision::Answer(Answer::Grant { release })
    }

    fn hand(request: u64, host_stage: bool) -> Decision {
        Decision::Answer(Answer::Hand {
            request: key(request),
            host_stage,
        })
    }

    #[test]
    fn a_demand_the_free_quota_and_the_leading_releasable_objects_hold_is_granted() {
        let mut book = book(
            vec![now(10, GIB), now(11, GIB), held(12, GIB, &[(1, false)])],
            true,
        );

        book.demand();
        assert_eq!(book.answer(GIB, GIB, false), grant(vec![]));

        book.demand();
        assert_eq!(book.answer(GIB, 3 * GIB, false), grant(vec![10, 11]));
        assert!(!book.is_settled());
        book.released();
        assert!(book.is_settled());
    }

    #[test]
    fn every_holder_of_the_next_object_is_handed_over_before_it_releases() {
        let mut book = book(
            vec![
                now(10, GIB),
                held(11, 2 * GIB, &[(7, true), (8, false)]),
                now(12, GIB),
            ],
            true,
        );
        book.demand();

        assert_eq!(book.answer(0, 3 * GIB, false), hand(7, true));
        assert_eq!(book.answer(0, 3 * GIB, false), hand(8, false));
        // The demand already has its answers until the hand overs are done.
        assert_eq!(book.answer(0, 3 * GIB, false), Decision::Wait);
        assert_eq!(book.waiting(), 1);

        assert!(book.handed(key(7)));
        assert_eq!(book.answer(0, 3 * GIB, false), Decision::Wait);
        assert!(book.handed(key(8)));
        assert_eq!(book.answer(0, 3 * GIB, false), grant(vec![10, 11]));
        assert_eq!(book.waiting(), 0);
    }

    #[test]
    fn a_plan_that_ends_first_is_extended_and_a_complete_one_refuses_the_exact_shortfall() {
        let mut book = book(vec![now(10, GIB)], false);
        book.demand();
        assert_eq!(book.answer(0, 3 * GIB, true), Decision::Extend);

        assert!(book.declare(vec![now(10, GIB), now(11, GIB)], true, 16 * GIB));
        assert_eq!(
            book.answer(0, 3 * GIB, true),
            Decision::Answer(Answer::Refuse {
                shortfall: GIB,
                retirement: true
            }),
        );
    }

    #[test]
    fn a_later_plan_keeps_the_books_objects_first_with_no_more_holders_unnamed() {
        let mut book = book(vec![held(10, GIB, &[(1, false)])], false);

        // More holders in an object already planned, another object first, or no bytes.
        assert!(!book.declare(
            vec![held(10, GIB, &[(1, false), (2, false)])],
            false,
            16 * GIB
        ));
        assert!(!book.declare(
            vec![now(9, GIB), held(10, GIB, &[(1, false)])],
            false,
            16 * GIB
        ));
        assert!(!book.declare(
            vec![held(10, GIB, &[(1, false)]), now(11, 0)],
            false,
            16 * GIB
        ));
        // Every plan together covers no more than the leaving epoch held at the first plan.
        assert!(!book.declare(
            vec![held(10, GIB, &[(1, false)]), now(11, 16 * GIB)],
            false,
            16 * GIB,
        ));

        assert!(book.declare(
            vec![now(10, GIB), held(11, GIB, &[(2, false), (3, true)])],
            true,
            16 * GIB,
        ));
    }

    #[test]
    fn a_later_plan_leaves_out_the_leading_objects_another_gpus_release_freed() {
        let mut book = book(vec![now(10, GIB), held(11, GIB, &[(1, false)])], false);

        // A release on another GPU freed object 10 on every rank: the next plan starts at 11.
        assert!(book.declare(
            vec![held(11, GIB, &[(1, false)]), now(12, GIB)],
            true,
            16 * GIB
        ));
        book.demand();
        assert_eq!(book.answer(0, GIB, false), hand(1, false));
    }
}
