//! The Storage Server's answer to a demand of an epoch for device memory that a leaving epoch of
//! the same deployment holds.
//!
//! Device memory is unified and used up in the steady state, so every byte a new epoch of a
//! deployment asks for during an update comes from the epoch that leaves (the predecessor of an
//! update, or the target of a rollback). The leaving epoch's holdings are released on different
//! conditions, some of which depend on the new epoch. The leaving epoch therefore states, when
//! the Storage Server asks, a release plan of one GPU ([`ReleaseStep`]): its releasable objects (a
//! region's tail segments and its step-page chunks) in the order it prefers to give them back.
//! Each object states its exact bytes, the requests that hold pages in it ([`Holder`]), and the
//! chain it releases in ([`ReleaseStep::chain`]). The objects of one chain release in plan order,
//! each only once every object of its chain before it did: a region gives memory back from its
//! tail, so its tail segments form a chain from the tail toward the head. An object of no chain,
//! a step-page chunk that is mapped and unmapped on its own, releases as soon as no request holds
//! it, wherever it stands in the plan and whatever holds the objects before it. An object releases
//! now ([`ready`]) when no request holds it and no object of its chain before it has holders. The
//! plan leaves out what releases only when the leaving epoch retires (its weights, graph pools and
//! process storage), and it may cover only the part a demand needs: a later plan extends it.
//!
//! A demand is answered at once with one of three answers ([`Answer`]), never with "wait and
//! see":
//!
//! - grant it from the free quota, together with the objects of the plan that release now, taken
//!   in plan order until they hold the demand, which the Storage Server commands the leaving epoch
//!   to release; the released bytes are booked to the demanding epoch at once;
//! - hand over first a holder of the first object in plan order that requests hold, which only the
//!   leaving epoch has to act on: the holder's request leaves every object it holds once the hand
//!   over is done, and the demand is answered again then;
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
//! order of events. A grant takes its objects out of the plan wherever they stand, and the bytes
//! that remain planned and the bytes it releases add up to the bytes planned before it
//! ([`HandoverBook::answer`]); a chain's objects leave the plan in plan order ([`lemma_chain_order`]).
//! A wait on the book is always a wait for a command the leaving epoch carries out by itself: a
//! hand over of a request whose pages are lent to the demanding epoch's import is staged through
//! the host, since the import would otherwise have to complete first.

use vstd::prelude::*;

use crate::Machine;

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
    /// The chain the object releases in, or `None` for an object that releases on its own. The
    /// objects of one chain release in plan order: one releases only once every object of its
    /// chain before it in the plan did (a region's tail segments, from its tail toward its head,
    /// whose chain the region names). An object of no chain (a step-page chunk) releases as soon
    /// as no request holds it, whatever holds the objects before it.
    pub chain: Option<u64>,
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

/// One input to [`HandoverBook`]'s release-plan state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum HandoverInput {
    /// A standing demand of `need` bytes on this GPU with `free` bytes free in the quota; `retires`
    /// states whether the leaving epoch holds bytes on the GPU beyond the plan.
    Ask { free: u64, need: u64, retires: bool },
    /// The leaving epoch answered [`HandoverOutput::Describe`] with a release plan (`steps`,
    /// `complete`, `lends`) while holding `held` plannable bytes on the GPU.
    Declare { steps: Vec<ReleaseStep>, complete: bool, lends: Vec<RequestKey>, held: u64 },
    /// One commanded release finished.
    Released,
    /// The commanded hand over of `request` finished.
    Handed { request: RequestKey },
    /// The standing demand was withdrawn.
    Withdraw,
    /// The leaving epoch answered an in-flight `Describe` question or handover command with a
    /// failure report (`Request::ReclaimFailed`) instead of a `ReleasePlan` or `CommandDone`.
    ///
    /// When an earlier ended plan still had an unanswered `Describe` on the FIFO connection
    /// (`stale_describes > 0`), the failure consumes that stale reply and emits
    /// [`HandoverOutput::StaleFailure`] without disturbing any current plan; otherwise the failed
    /// active plan ends cleanly without recording a phantom stale reply that can never arrive.
    Failed,
    /// The plan ended (demand lifted or epoch stopped leaving); any in-flight `Describe` question
    /// is remembered as stale so its later `Declare` or `Failed` reply is dropped cleanly in FIFO
    /// order.
    End,
}

/// One action [`HandoverBook`] asks the Storage Server to perform.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum HandoverOutput {
    /// Ask the leaving epoch for its release plan (or next part of it) for `need` bytes.
    Describe { need: u64 },
    /// Command the leaving epoch to release `objects`.
    Release { objects: Vec<u64> },
    /// Command the leaving epoch to hand `request` over, staged through the host when `host_stage`
    /// is true.
    Hand { request: RequestKey, host_stage: bool },
    /// The free quota already holds the demand: re-judge waiting requests.
    Granted,
    /// No more objects or lends remain to free before retirement.
    Refuse { shortfall: u64, retirement: bool },
    /// The declared plan answered a `Describe` question from a plan that already ended (`End`);
    /// dropped cleanly without failing the leaving epoch.
    StalePlan,
    /// The failure report answered a `Describe` question from a plan that already ended (`End`);
    /// dropped cleanly without failing any active demand.
    StaleFailure,
    /// The declared plan violated monotonicity, held-bytes cap, non-zero bytes, or protocol order.
    Rejected,
}

/// Whether two request keys name the same request.
fn same_key(a: RequestKey, b: RequestKey) -> (same: bool)
    ensures
        same == (a == b),
{
    a.origin == b.origin && a.request == b.request
}

/// Whether no request holds an object.
pub open spec fn releases_now(step: ReleaseStep) -> bool {
    step.holders@.len() == 0
}

/// Whether object `i` of `steps` releases now: no request holds it, and when it is of a chain, no
/// object of its chain before it in `steps` has holders.
pub open spec fn ready(steps: Seq<ReleaseStep>, i: int) -> bool {
    &&& steps[i].holders@.len() == 0
    &&& steps[i].chain is Some ==> forall|j: int|
        0 <= j < i && #[trigger] steps[j].chain == steps[i].chain ==> steps[j].holders@.len() == 0
}

/// The bytes of the objects among the leading `k` of `steps` that release now.
pub open spec fn ready_sum(steps: Seq<ReleaseStep>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        0
    } else {
        ready_sum(steps, k - 1) + if ready(steps, k - 1) {
            steps[k - 1].bytes as nat
        } else {
            0nat
        }
    }
}

/// The names of the objects among the leading `k` of `steps` that release now, in plan order.
pub open spec fn ready_objects(steps: Seq<ReleaseStep>, k: int) -> Seq<u64>
    decreases k,
{
    if k <= 0 {
        Seq::empty()
    } else if ready(steps, k - 1) {
        ready_objects(steps, k - 1).push(steps[k - 1].object)
    } else {
        ready_objects(steps, k - 1)
    }
}

/// The leading `k` objects of `steps` other than those that release now, in plan order.
pub open spec fn kept(steps: Seq<ReleaseStep>, k: int) -> Seq<ReleaseStep>
    decreases k,
{
    if k <= 0 {
        Seq::empty()
    } else if ready(steps, k - 1) {
        kept(steps, k - 1)
    } else {
        kept(steps, k - 1).push(steps[k - 1])
    }
}

/// Whether the free bytes and every object of `steps` that releases now hold less than `need`.
pub open spec fn short(free: u64, need: u64, steps: Seq<ReleaseStep>) -> bool {
    free as nat + ready_sum(steps, steps.len() as int) < need as nat
}

/// The objects of a chain release in plan order: when an object of a chain releases now, so does
/// every object of its chain before it. A grant takes the objects that release now in plan order,
/// so it never releases an object of a chain before one of the same chain that precedes it.
pub proof fn lemma_chain_order(steps: Seq<ReleaseStep>, i: int, j: int)
    requires
        0 <= j < i < steps.len(),
        ready(steps, i),
        steps[i].chain is Some,
        steps[j].chain == steps[i].chain,
    ensures
        ready(steps, j),
{
    assert(steps[j].holders@.len() == 0);
    assert forall|m: int|
        0 <= m < j && #[trigger] steps[m].chain == steps[j].chain implies steps[m].holders@.len()
        == 0 by {
        assert(steps[m].chain == steps[i].chain);
    };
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

proof fn lemma_bytes_concat(a: Seq<ReleaseStep>, b: Seq<ReleaseStep>)
    ensures
        bytes_sum(a + b) == bytes_sum(a) + bytes_sum(b),
    decreases a.len(),
{
    if a.len() == 0 {
        assert(a + b =~= b);
    } else {
        assert((a + b).drop_first() =~= a.drop_first() + b);
        lemma_bytes_concat(a.drop_first(), b);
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
        bytes_sum(seq![step]) == step.bytes as nat,
        bindings(seq![step], h) == unnamed(step.holders@, h),
{
    let one = seq![step];
    assert(one[0] == step);
    assert(one.drop_first() =~= Seq::<ReleaseStep>::empty());
    assert(bytes_sum(Seq::<ReleaseStep>::empty()) == 0);
    assert(bindings(Seq::<ReleaseStep>::empty(), h) == 0);
}

/// Taking the objects that release now out of the leading `k` objects of a plan leaves their
/// holdings as they were, keeps every object's bytes, and the bytes kept and the bytes taken out
/// add up to the bytes of the `k` objects.
proof fn lemma_kept(steps: Seq<ReleaseStep>, k: int, h: Seq<RequestKey>)
    requires
        0 <= k <= steps.len(),
    ensures
        bindings(kept(steps, k), h) == bindings(steps.take(k), h),
        bytes_sum(kept(steps, k)) + ready_sum(steps, k) == bytes_sum(steps.take(k)),
        well_formed(steps) ==> well_formed(kept(steps, k)),
    decreases k,
{
    if k == 0 {
        assert(steps.take(0) =~= Seq::<ReleaseStep>::empty());
        assert(kept(steps, 0) =~= Seq::<ReleaseStep>::empty());
    } else {
        lemma_kept(steps, k - 1, h);
        let step = steps[k - 1];
        let before = kept(steps, k - 1);
        assert(steps.take(k) =~= steps.take(k - 1) + seq![step]);
        lemma_bindings_concat(steps.take(k - 1), seq![step], h);
        lemma_bytes_concat(steps.take(k - 1), seq![step]);
        lemma_single(step, h);
        if ready(steps, k - 1) {
            assert(kept(steps, k) == before);
            assert(unnamed(step.holders@, h) == 0);
        } else {
            assert(kept(steps, k) =~= before + seq![step]);
            lemma_bindings_concat(before, seq![step], h);
            lemma_bytes_concat(before, seq![step]);
            if well_formed(steps) {
                assert forall|m: int| 0 <= m < kept(steps, k).len() implies #[trigger] kept(
                    steps,
                    k,
                )[m].bytes > 0 by {
                    if m < before.len() {
                        assert(kept(steps, k)[m] == before[m]);
                    } else {
                        assert(kept(steps, k)[m] == step);
                        assert(steps[k - 1].bytes > 0);
                    }
                };
            }
        }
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
        Decision::Wait => short(free, need, steps) && waits_for_hand(steps, handing),
        Decision::Extend => !complete && all_now(steps) && short(free, need, steps),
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
        Answer::Grant { release } => exists|k: int|
            #![trigger ready_objects(steps, k)]
            0 <= k <= steps.len() && release@ == ready_objects(steps, k) && free as nat
                + ready_sum(steps, k) >= need as nat,
        Answer::Hand { request, host_stage } => short(free, need, steps) && exists|k: int, j: int|
            #![trigger steps[k].holders@[j]]
            0 <= k < steps.len() && all_now(steps.take(k)) && 0 <= j < steps[k].holders@.len()
                && steps[k].holders@[j] == (Holder { request, import: host_stage })
                && !handing.contains(request),
        Answer::Refuse { shortfall, retirement } => complete && all_now(steps) && short(
            free,
            need,
            steps,
        ) && shortfall as nat == need as nat - free as nat - ready_sum(steps, steps.len() as int)
            && retirement == retires,
    }
}

/// Whether a demand already has its answer in a hand over not yet done: the first object of
/// `steps` that requests hold has holders all of whose requests are in `handing`.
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

/// Whether two chains are the same.
fn same_chain(a: Option<u64>, b: Option<u64>) -> (same: bool)
    ensures
        same == (a == b),
{
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    }
}

/// Whether object `i` of `steps` releases now ([`ready`]).
fn is_ready(steps: &Vec<ReleaseStep>, i: usize) -> (now: bool)
    requires
        i < steps@.len(),
    ensures
        now == ready(steps@, i as int),
{
    let step = &steps[i];
    if step.holders.len() > 0 {
        return false;
    }
    match step.chain {
        None => return true,
        Some(_) => {},
    }
    let mut j: usize = 0;
    while j < i
        invariant
            0 <= j <= i < steps@.len(),
            *step == steps@[i as int],
            step.holders@.len() == 0,
            step.chain is Some,
            forall|m: int|
                0 <= m < j && #[trigger] steps@[m].chain == steps@[i as int].chain
                    ==> steps@[m].holders@.len() == 0,
        decreases i - j,
    {
        if same_chain(steps[j].chain, step.chain) && steps[j].holders.len() > 0 {
            proof {
                assert(steps@[j as int].chain == steps@[i as int].chain);
                assert(steps@[j as int].holders@.len() > 0);
            }
            return false;
        }
        j = j + 1;
    }
    true
}

/// What the Storage Server does about a demand of `need` bytes when `free` bytes of the quota are
/// free and the leaving epoch's plan, less the objects already released, is `steps`. Returns the
/// decision and, for a grant, the number `k` of leading objects of `steps` among which the grant
/// takes every object that releases now; for any other decision the number is zero.
///
/// The demand is granted when the free bytes and the objects that release now, taken in plan
/// order, hold `need`: an object of no chain releases now whatever holds the objects before it,
/// and an object of a chain only once no object of its chain before it has holders. Otherwise the
/// first object with holders decides: its first holder no command named yet is handed over, and
/// when a command named every holder the demand waits for them. A plan no request holds any part
/// of is extended unless it is `complete`, and a complete one refuses the demand with the exact
/// shortfall, which the leaving epoch's retirement gives when it `retires`.
fn decide(
    free: u64,
    need: u64,
    steps: &Vec<ReleaseStep>,
    handing: &Vec<RequestKey>,
    complete: bool,
    retires: bool,
) -> (result: (Decision, usize))
    ensures
        decided(free, need, steps@, handing@, complete, retires, result.0),
        result.0 matches Decision::Answer(Answer::Grant { release }) ==> result.1 <= steps@.len()
            && release@ == ready_objects(steps@, result.1 as int),
{
    let mut held: u64 = free;
    let mut release: Vec<u64> = Vec::new();
    if held >= need {
        proof {
            assert(release@ =~= ready_objects(steps@, 0));
        }
        return (Decision::Answer(Answer::Grant { release }), 0);
    }
    let mut k: usize = 0;
    while k < steps.len()
        invariant
            0 <= k <= steps@.len(),
            release@ == ready_objects(steps@, k as int),
            held as nat == free as nat + ready_sum(steps@, k as int),
            held < need,
        decreases steps@.len() - k,
    {
        if is_ready(steps, k) {
            release.push(steps[k].object);
            proof {
                assert(ready_objects(steps@, k + 1) == ready_objects(steps@, k as int).push(
                    steps@[k as int].object,
                ));
                assert(ready_sum(steps@, k + 1) == ready_sum(steps@, k as int)
                    + steps@[k as int].bytes as nat);
            }
            if steps[k].bytes >= need - held {
                proof {
                    assert(free as nat + ready_sum(steps@, k + 1) >= need as nat);
                    assert(release@ == ready_objects(steps@, (k + 1) as usize as int));
                }
                return (Decision::Answer(Answer::Grant { release }), k + 1);
            }
            held = held + steps[k].bytes;
        } else {
            proof {
                assert(ready_objects(steps@, k + 1) == ready_objects(steps@, k as int));
                assert(ready_sum(steps@, k + 1) == ready_sum(steps@, k as int));
            }
        }
        k = k + 1;
    }
    // Neither the free bytes nor the objects that release now hold the demand: the first object
    // that requests hold decides.
    let mut first: usize = 0;
    proof {
        assert(steps@.take(0) =~= Seq::<ReleaseStep>::empty());
    }
    while first < steps.len() && steps[first].holders.len() == 0
        invariant
            0 <= first <= steps@.len(),
            all_now(steps@.take(first as int)),
            held as nat == free as nat + ready_sum(steps@, steps@.len() as int),
            held < need,
        decreases steps@.len() - first,
    {
        proof {
            assert forall|i: int| 0 <= i < first + 1 implies releases_now(
                #[trigger] steps@.take(first + 1)[i],
            ) by {
                if i < first {
                    assert(steps@.take(first + 1)[i] == steps@.take(first as int)[i]);
                }
            };
        }
        first = first + 1;
    }
    if first == steps.len() {
        proof {
            assert(steps@.take(first as int) =~= steps@);
        }
        if complete {
            return (
                Decision::Answer(Answer::Refuse { shortfall: need - held, retirement: retires }),
                0,
            );
        }
        return (Decision::Extend, 0);
    }
    let step = &steps[first];
    let mut j: usize = 0;
    while j < step.holders.len()
        invariant
            0 <= j <= step.holders@.len(),
            forall|m: int| 0 <= m < j ==> handing@.contains(#[trigger] step.holders@[m].request),
            0 <= first < steps@.len(),
            *step == steps@[first as int],
            step.holders@.len() > 0,
            all_now(steps@.take(first as int)),
            held as nat == free as nat + ready_sum(steps@, steps@.len() as int),
            held < need,
        decreases step.holders@.len() - j,
    {
        let holder = step.holders[j];
        if !contains_key(handing, holder.request) {
            return (
                Decision::Answer(Answer::Hand { request: holder.request, host_stage: holder.import }),
                0,
            );
        }
        j = j + 1;
    }
    (Decision::Wait, 0)
}

/// The leaving epoch's plan of one GPU and the state of the commands the Storage Server sent for
/// it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct HandoverBook {
    /// The objects of the plan no grant released yet, tail first.
    steps: Vec<ReleaseStep>,
    /// The requests the leaving epoch lent on the GPU that no object of the plan names as a
    /// holder: each is handed over through the host before the book refuses a demand.
    lends: Vec<RequestKey>,
    /// The requests of `lends` already commanded for host-staged hand over (each commanded once).
    lends_handed: Vec<RequestKey>,
    /// The requests whose hand over is commanded and not yet done.
    handing: Vec<RequestKey>,
    /// The demands waiting for an answer.
    waiting: u64,
    /// The release commands sent and not yet done.
    releasing: u64,
    /// Whether a plan was taken.
    declared: bool,
    /// Whether a `Describe` question is in flight awaiting `Declare`.
    asking: bool,
    /// `Describe` questions from plans ended by [`HandoverInput::End`] whose `Declare` answers
    /// have not yet arrived on the FIFO connection.
    stale_describes: u32,
    /// Whether the plan covers every object the leaving epoch can release before it retires.
    complete: bool,
    /// The bytes the leaving epoch held alone on the GPU when its first plan was taken: no plan
    /// covers more.
    cap: u64,
    /// The bytes of every object the plans covered, released or not.
    covered: u64,
    /// The bytes of the standing demand.
    need: u64,
    /// Outputs produced by [`Machine::take`] and not yet drained by [`Machine::next`].
    pending: Vec<HandoverOutput>,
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
    ///
    /// Beyond non-zero step bytes and the covered-bytes bound, a `Describe` question and a
    /// `Release` command are never in flight at the same time (`!(asking && releasing > 0)`), and
    /// nothing is planned or releasing before the first plan is taken.
    pub closed spec fn wf(self) -> bool {
        &&& well_formed(self.steps@)
        &&& self.covered <= self.cap
        &&& !(self.asking && self.releasing > 0)
        &&& (!self.declared ==> self.releasing == 0 && self.steps@.len() == 0 && self.covered == 0
            && self.cap == 0)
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

    /// Whether a `Describe` question is in flight awaiting `Declare`.
    pub closed spec fn is_asking_spec(self) -> bool {
        self.asking
    }

    /// Number of unanswered `Describe` questions from ended plans awaiting stale `Declare` drop.
    pub closed spec fn stale_describes_spec(self) -> u32 {
        self.stale_describes
    }

    /// Whether the plan covers every object the leaving epoch can release before it retires.
    pub closed spec fn complete_spec(self) -> bool {
        self.complete
    }

    /// The bytes of the standing demand.
    pub closed spec fn need_spec(self) -> u64 {
        self.need
    }

    /// Outputs queued by [`Machine::take`] and not yet drained by [`Machine::next`].
    pub closed spec fn pending_spec(self) -> Seq<HandoverOutput> {
        self.pending@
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
            !book.is_declared_spec(),
            !book.is_asking_spec(),
            book.stale_describes_spec() == 0,
            book.pending_spec().len() == 0,
    {
        Self {
            steps: Vec::new(),
            lends: Vec::new(),
            lends_handed: Vec::new(),
            handing: Vec::new(),
            waiting: 0,
            releasing: 0,
            declared: false,
            asking: false,
            stale_describes: 0,
            complete: false,
            cap: 0,
            covered: 0,
            need: 0,
            pending: Vec::new(),
        }
    }

    /// Whether a plan was taken.
    pub fn is_declared(&self) -> (declared: bool)
        ensures
            declared == self.is_declared_spec(),
    {
        self.declared
    }

    /// Whether a `Describe` question is in flight awaiting `Declare`.
    pub fn is_asking(&self) -> (asking: bool)
        ensures
            asking == self.is_asking_spec(),
    {
        self.asking
    }

    /// Whether any unanswered `Describe` question from an ended plan is still in flight.
    pub fn has_stale_describes(&self) -> (stale: bool)
        ensures
            stale == (self.stale_describes_spec() > 0),
    {
        self.stale_describes > 0
    }

    /// Whether no demand waits, no `Describe` is in flight, and no command is outstanding.
    pub fn is_settled(&self) -> (settled: bool)
        ensures
            settled == (self.measure().2 == 0 && self.measure().3 == 0 && !self.is_asking_spec()),
    {
        self.waiting == 0 && self.releasing == 0 && self.handing.len() == 0 && !self.asking
    }

    /// The demands waiting for an answer.
    pub fn waiting(&self) -> (waiting: u64)
        ensures
            waiting as nat == self.waiting_spec(),
    {
        self.waiting
    }

    /// The release commands sent and not yet done.
    pub fn releasing(&self) -> (releasing: u64)
        ensures
            releasing as nat == self.releasing_spec(),
    {
        self.releasing
    }

    /// The bytes of the standing demand.
    pub fn need(&self) -> (need: u64)
        ensures
            need == self.need_spec(),
    {
        self.need
    }

    /// Records a demand that waits for an answer.
    fn demand(&mut self)
        requires
            old(self).wf(),
            old(self).waiting_spec() < u64::MAX,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            final(self).handing_spec() == old(self).handing_spec(),
            final(self).releasing_spec() == old(self).releasing_spec(),
            final(self).is_declared_spec() == old(self).is_declared_spec(),
            final(self).is_asking_spec() == old(self).is_asking_spec(),
            final(self).need_spec() == old(self).need_spec(),
            final(self).pending_spec() == old(self).pending_spec(),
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
    fn withdraw(&mut self)
        requires
            old(self).wf(),
            old(self).waiting_spec() > 0,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            final(self).waiting_spec() == old(self).waiting_spec() - 1,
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
    /// with the book's objects in the book's order, each with the same name, bytes and chain and no
    /// more holders no command named; it leaves out the book's objects released already, wherever
    /// they stand, and may append objects no object of the book names, as long as every plan
    /// together covers no more than the first bound. Every object gives back some bytes. A plan
    /// that is not taken (`false`) leaves the book as it was, and the Storage Server treats the
    /// leaving epoch's report as failed.
    fn declare(&mut self, steps: Vec<ReleaseStep>, complete: bool, held: u64) -> (taken: bool)
        requires
            old(self).wf(),
            old(self).releasing_spec() == 0,
        ensures
            final(self).wf(),
            taken ==> final(self).steps_spec() == steps@,
            !taken ==> *final(self) == *old(self),
            final(self).handing_spec() == old(self).handing_spec(),
            final(self).waiting_spec() == old(self).waiting_spec(),
            final(self).releasing_spec() == old(self).releasing_spec(),
            final(self).is_asking_spec() == old(self).is_asking_spec(),
            final(self).pending_spec() == old(self).pending_spec(),
            final(self).need_spec() == old(self).need_spec(),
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
        // The plan's leading objects are the book's in the book's order. A book object the plan
        // leaves out was released already, by a command on another GPU that released the same
        // object there: a region's segments are released on every rank it spans.
        let total = self.steps.len();
        let mut matched: usize = 0;
        let mut j: usize = 0;
        proof {
            assert(steps@.take(0) =~= Seq::<ReleaseStep>::empty());
            assert(before.take(0) =~= Seq::<ReleaseStep>::empty());
        }
        while j < total
            invariant
                0 <= matched <= j <= total,
                total == before.len(),
                matched <= steps@.len(),
                self.steps@ == before,
                self.handing@ == handing,
                *self == *old(self),
                old(self).wf(),
                old(self).is_declared_spec(),
                well_formed(steps@),
                bindings(steps@.take(matched as int), handing) <= bindings(
                    before.take(j as int),
                    handing,
                ),
            decreases total - j,
        {
            let old_step = &self.steps[j];
            proof {
                assert(before.take(j + 1) =~= before.take(j as int) + seq![before[j as int]]);
                lemma_bindings_concat(before.take(j as int), seq![before[j as int]], handing);
                lemma_single(before[j as int], handing);
            }
            if matched < steps.len() && steps[matched].object == old_step.object {
                if steps[matched].bytes != old_step.bytes || !same_chain(
                    steps[matched].chain,
                    old_step.chain,
                ) || Self::unnamed_count(&steps[matched].holders, &self.handing)
                    > Self::unnamed_count(&old_step.holders, &self.handing) {
                    return false;
                }
                proof {
                    assert(steps@.take(matched + 1) =~= steps@.take(matched as int) + seq![
                        steps@[matched as int],
                    ]);
                    lemma_bindings_concat(
                        steps@.take(matched as int),
                        seq![steps@[matched as int]],
                        handing,
                    );
                    lemma_single(steps@[matched as int], handing);
                }
                matched = matched + 1;
            }
            j = j + 1;
        }
        // The objects the plan appends are new: none names an object of the book.
        let mut a: usize = matched;
        while a < steps.len()
            invariant
                matched <= a <= steps@.len(),
                total == self.steps@.len(),
                *self == *old(self),
                old(self).wf(),
            decreases steps@.len() - a,
        {
            let mut b: usize = 0;
            while b < total
                invariant
                    0 <= b <= total,
                    a < steps@.len(),
                    total == self.steps@.len(),
                    *self == *old(self),
                    old(self).wf(),
                decreases total - b,
            {
                if steps[a].object == self.steps[b].object {
                    return false;
                }
                b = b + 1;
            }
            a = a + 1;
        }
        let added = Self::bytes_from(&steps, matched);
        if added == u64::MAX || added > self.cap - self.covered {
            return false;
        }
        proof {
            assert(before.take(total as int) =~= before);
            let fresh = steps@.skip(matched as int);
            assert(steps@ =~= steps@.take(matched as int) + fresh);
            lemma_bindings_concat(steps@.take(matched as int), fresh, handing);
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

    /// Whether each of the leading `k` objects of `steps` releases now, in plan order.
    fn ready_flags(steps: &Vec<ReleaseStep>, k: usize) -> (flags: Vec<bool>)
        requires
            k <= steps@.len(),
        ensures
            flags@.len() == k,
            forall|m: int| 0 <= m < k ==> #[trigger] flags@[m] == ready(steps@, m),
    {
        let mut flags: Vec<bool> = Vec::new();
        let mut i: usize = 0;
        while i < k
            invariant
                0 <= i <= k <= steps@.len(),
                flags@.len() == i,
                forall|m: int| 0 <= m < i ==> #[trigger] flags@[m] == ready(steps@, m),
            decreases k - i,
        {
            let now = is_ready(steps, i);
            flags.push(now);
            i = i + 1;
        }
        flags
    }

    /// Takes out of the plan the objects among its leading `k` that release now, wherever they
    /// stand, and keeps every other object in plan order.
    fn take_ready(&mut self, k: usize)
        requires
            k <= old(self).steps@.len(),
        ensures
            final(self).steps@ == kept(old(self).steps@, k as int) + old(self).steps@.skip(
                k as int,
            ),
            final(self).lends@ == old(self).lends@,
            final(self).lends_handed@ == old(self).lends_handed@,
            final(self).handing@ == old(self).handing@,
            final(self).waiting == old(self).waiting,
            final(self).releasing == old(self).releasing,
            final(self).cap == old(self).cap,
            final(self).covered == old(self).covered,
            final(self).declared == old(self).declared,
            final(self).asking == old(self).asking,
            final(self).complete == old(self).complete,
            final(self).need == old(self).need,
            final(self).pending@ == old(self).pending@,
    {
        let ghost before = self.steps@;
        let flags = Self::ready_flags(&self.steps, k);
        let total = self.steps.len();
        let mut rest: Vec<ReleaseStep> = Vec::new();
        let mut i: usize = 0;
        while i < k
            invariant
                0 <= i <= k <= total,
                total == before.len(),
                flags@.len() == k,
                forall|m: int| 0 <= m < k ==> #[trigger] flags@[m] == ready(before, m),
                self.steps@ == before.skip(i as int),
                rest@ == kept(before, i as int),
                self.lends@ == old(self).lends@,
                self.lends_handed@ == old(self).lends_handed@,
                self.handing@ == old(self).handing@,
                self.waiting == old(self).waiting,
                self.releasing == old(self).releasing,
                self.cap == old(self).cap,
                self.covered == old(self).covered,
                self.declared == old(self).declared,
                self.asking == old(self).asking,
                self.complete == old(self).complete,
                self.need == old(self).need,
                self.pending@ == old(self).pending@,
            decreases k - i,
        {
            let step = self.steps.remove(0);
            proof {
                assert(step == before[i as int]);
                assert(before.skip(i as int).remove(0) =~= before.skip(i + 1));
            }
            if !flags[i] {
                rest.push(step);
            }
            i = i + 1;
        }
        proof {
            assert(before.skip(k as int).take(0) =~= Seq::<ReleaseStep>::empty());
            assert(rest@ =~= kept(before, k as int) + before.skip(k as int).take(0));
        }
        while i < total
            invariant
                k <= i <= total,
                total == before.len(),
                self.steps@ == before.skip(i as int),
                rest@ == kept(before, k as int) + before.skip(k as int).take(i - k),
                self.lends@ == old(self).lends@,
                self.lends_handed@ == old(self).lends_handed@,
                self.handing@ == old(self).handing@,
                self.waiting == old(self).waiting,
                self.releasing == old(self).releasing,
                self.cap == old(self).cap,
                self.covered == old(self).covered,
                self.declared == old(self).declared,
                self.asking == old(self).asking,
                self.complete == old(self).complete,
                self.need == old(self).need,
                self.pending@ == old(self).pending@,
            decreases total - i,
        {
            let step = self.steps.remove(0);
            proof {
                assert(step == before[i as int]);
                assert(before.skip(i as int).remove(0) =~= before.skip(i + 1));
                assert(before.skip(k as int).take(i + 1 - k) =~= before.skip(k as int).take(
                    i - k,
                ).push(before[i as int]));
            }
            rest.push(step);
            i = i + 1;
        }
        proof {
            assert(before.skip(k as int).take(total - k) =~= before.skip(k as int));
        }
        self.steps = rest;
    }

    /// Answers one waiting demand of `need` bytes with `free` bytes of the quota free, and records
    /// the command the answer sends: the objects a grant releases leave the plan wherever they
    /// stand, and the request a hand over names is commanded. A grant's objects are the leading
    /// objects of the plan that release now, in plan order; the bytes that remain planned and the
    /// bytes they release add up to the bytes planned before. `Wait` and `Extend` leave the book as
    /// it was: the demand already has its answer in hand overs not yet done, or the plan has to be
    /// extended first. Any answer makes the measure strictly smaller.
    fn answer(&mut self, free: u64, need: u64, retires: bool) -> (decision: Decision)
        requires
            old(self).wf(),
            old(self).is_declared_spec(),
            !old(self).is_asking_spec(),
            old(self).waiting_spec() > 0,
            old(self).measure().3 < u64::MAX,
        ensures
            final(self).wf(),
            final(self).is_declared_spec(),
            !final(self).is_asking_spec(),
            final(self).pending_spec() == old(self).pending_spec(),
            final(self).need_spec() == old(self).need_spec(),
            decided(
                free,
                need,
                old(self).steps_spec(),
                old(self).handing_spec(),
                old(self).complete_spec(),
                retires,
                decision,
            ),
            decision matches Decision::Answer(Answer::Grant { release }) ==> exists|k: int|
                #![trigger ready_objects(old(self).steps_spec(), k)]
                0 <= k <= old(self).steps_spec().len() && release@ == ready_objects(
                    old(self).steps_spec(),
                    k,
                ) && final(self).steps_spec() == kept(old(self).steps_spec(), k) + old(
                    self,
                ).steps_spec().skip(k) && bytes_sum(final(self).steps_spec()) + ready_sum(
                    old(self).steps_spec(),
                    k,
                ) == bytes_sum(old(self).steps_spec()),
            decision is Answer ==> measure_lt(final(self).measure(), old(self).measure()),
            !(decision is Answer) ==> *final(self) == *old(self),
    {
        let (decision, k) = decide(free, need, &self.steps, &self.handing, self.complete, retires);
        let ghost before = self.steps@;
        let ghost handing = self.handing@;
        match &decision {
            Decision::Wait | Decision::Extend => {},
            Decision::Answer(Answer::Grant { release }) => {
                self.take_ready(k);
                proof {
                    let rest = kept(before, k as int);
                    let tail = before.skip(k as int);
                    lemma_kept(before, k as int, handing);
                    assert(before =~= before.take(k as int) + tail);
                    lemma_bindings_concat(before.take(k as int), tail, handing);
                    lemma_bindings_concat(rest, tail, handing);
                    lemma_bytes_concat(before.take(k as int), tail);
                    lemma_bytes_concat(rest, tail);
                    assert forall|j: int| 0 <= j < self.steps@.len() implies #[trigger] self.steps@[j].bytes
                        > 0 by {
                        if j < rest.len() {
                            assert(self.steps@[j] == rest[j]);
                        } else {
                            assert(self.steps@[j] == before[j - rest.len() + k]);
                        }
                    };
                    assert(ready_objects(before, k as int) == release@);
                }
                self.waiting = self.waiting - 1;
                if release.len() > 0 {
                    self.releasing = self.releasing + 1;
                }
                proof {
                    let taken = k as int;
                    assert(old(self).steps_spec() == before);
                    assert(self.steps_spec() == self.steps@);
                    assert(0 <= taken <= old(self).steps_spec().len());
                    assert(release@ == ready_objects(old(self).steps_spec(), taken));
                    assert(self.steps_spec() == kept(old(self).steps_spec(), taken) + old(
                        self,
                    ).steps_spec().skip(taken));
                    assert(bytes_sum(self.steps_spec()) + ready_sum(old(self).steps_spec(), taken)
                        == bytes_sum(old(self).steps_spec()));
                }
            },
            Decision::Answer(Answer::Hand { request, .. }) => {
                let ghost staged = match decision {
                    Decision::Answer(Answer::Hand { host_stage, .. }) => host_stage,
                    _ => false,
                };
                let ghost (k, j) = choose|k: int, j: int|
                    #![trigger before[k].holders@[j]]
                    0 <= k < before.len() && all_now(before.take(k)) && 0 <= j
                        < before[k].holders@.len() && before[k].holders@[j] == (Holder {
                        request: *request,
                        import: staged,
                    }) && !handing.contains(*request);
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
    fn released(&mut self)
        requires
            old(self).wf(),
            old(self).releasing_spec() > 0,
        ensures
            final(self).wf(),
            final(self).steps_spec() == old(self).steps_spec(),
            final(self).releasing_spec() == old(self).releasing_spec() - 1,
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
    fn handed(&mut self, request: RequestKey) -> (found: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            found == old(self).handing_spec().contains(request),
            found ==> measure_lt(final(self).measure(), old(self).measure()),
            !found ==> *final(self) == *old(self),
    {
        let mut at: usize = 0;
        while at < self.handing.len() && !same_key(self.handing[at], request)
            invariant
                0 <= at <= self.handing@.len(),
                forall|m: int| 0 <= m < at ==> #[trigger] self.handing@[m] != request,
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
            steps.push(
                ReleaseStep { object: step.object, bytes: step.bytes, chain: step.chain, holders },
            );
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

    /// Returns the first lent request outside the plan not yet commanded for host-staged hand over
    /// and not already in flight.
    fn next_unhanded_lend(&self) -> (next: Option<RequestKey>) {
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                0 <= i <= self.lends@.len(),
            decreases self.lends@.len() - i,
        {
            let req = self.lends[i];
            if !contains_key(&self.lends_handed, req) && !contains_key(&self.handing, req) {
                return Some(req);
            }
            i = i + 1;
        }
        None
    }

    /// Advances the standing demand under `Ask`.
    fn do_ask(&mut self, free: u64, need: u64, retires: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(*old(self), *final(self), HandoverInput::Ask { free, need, retires }),
    {
        let ghost pre = *self;
        self.need = need;
        if self.asking {
            return;
        }
        if self.waiting == 0 {
            self.demand();
        }
        if !self.declared {
            self.asking = true;
            self.pending.push(HandoverOutput::Describe { need });
            return;
        }
        if (self.releasing as u128) + (self.handing.len() as u128) >= (u64::MAX as u128) {
            return;
        }
        let (decision, _) = decide(free, need, &self.steps, &self.handing, self.complete, retires);
        match decision {
            Decision::Wait => {},
            Decision::Extend => {
                if self.releasing == 0 {
                    self.asking = true;
                    self.pending.push(HandoverOutput::Describe { need });
                }
            },
            Decision::Answer(Answer::Refuse { shortfall, retirement }) => {
                if self.releasing > 0 {
                    return;
                }
                if let Some(request) = self.next_unhanded_lend() {
                    self.lends_handed.push(request);
                    self.handing.push(request);
                    self.pending.push(HandoverOutput::Hand { request, host_stage: true });
                    return;
                }
                if self.handing.len() > 0 {
                    return;
                }
                self.waiting = self.waiting - 1;
                self.pending.push(HandoverOutput::Refuse { shortfall, retirement });
            },
            Decision::Answer(Answer::Grant { .. }) | Decision::Answer(Answer::Hand { .. }) => {
                let answered = self.answer(free, need, retires);
                match answered {
                    Decision::Answer(Answer::Grant { release }) => {
                        if release.len() == 0 {
                            self.pending.push(HandoverOutput::Granted);
                        } else {
                            self.pending.push(HandoverOutput::Release { objects: release });
                        }
                    },
                    Decision::Answer(Answer::Hand { request, host_stage }) => {
                        self.pending.push(HandoverOutput::Hand { request, host_stage });
                    },
                    _ => {},
                }
            },
        }
        proof {
            let _ = pre;
        }
    }

    /// Processes a leaving epoch's `Declare` report.
    fn do_declare(
        &mut self,
        steps: Vec<ReleaseStep>,
        complete: bool,
        lends: Vec<RequestKey>,
        held: u64,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(
                *old(self),
                *final(self),
                HandoverInput::Declare { steps, complete, lends, held },
            ),
    {
        if self.stale_describes > 0 {
            self.stale_describes = self.stale_describes - 1;
            self.pending.push(HandoverOutput::StalePlan);
            return;
        }
        if !self.asking || self.releasing > 0 {
            self.pending.push(HandoverOutput::Rejected);
            return;
        }
        self.asking = false;
        if self.declare(steps, complete, held) {
            self.lends = lends;
        } else {
            self.pending.push(HandoverOutput::Rejected);
        }
    }

    /// Records a wire failure report (`Request::ReclaimFailed`) from the leaving epoch's head.
    ///
    /// When an ended plan still has an unanswered `Describe` on the FIFO connection
    /// (`stale_describes > 0`), the failure consumes one stale reply and emits
    /// [`HandoverOutput::StaleFailure`] without disturbing any current plan. Otherwise the failed
    /// active plan (whether in `Describe`, `Release`, or `Hand`) ends cleanly without recording a
    /// phantom stale `Describe` reply that can never arrive.
    fn do_failed(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            Self::machine_step(*old(self), *final(self), HandoverInput::Failed),
    {
        if self.stale_describes > 0 {
            self.stale_describes = self.stale_describes - 1;
            self.pending.push(HandoverOutput::StaleFailure);
            return;
        }
        self.asking = false;
        self.steps = Vec::new();
        self.lends = Vec::new();
        self.lends_handed = Vec::new();
        self.handing = Vec::new();
        self.waiting = 0;
        self.releasing = 0;
        self.declared = false;
        self.complete = false;
        self.cap = 0;
        self.covered = 0;
        self.need = 0;
    }

    /// Ends the current plan while retaining any in-flight `Describe` as a stale wire reply to
    /// drop on arrival.
    fn do_end(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !final(self).is_declared_spec(),
            !final(self).is_asking_spec(),
            final(self).steps_spec().len() == 0,
            final(self).releasing_spec() == 0,
            final(self).waiting_spec() == 0,
            final(self).handing_spec().len() == 0,
            final(self).stale_describes_spec() == if old(self).is_asking_spec() {
                if old(self).stale_describes_spec() < u32::MAX {
                    (old(self).stale_describes_spec() + 1) as u32
                } else {
                    u32::MAX
                }
            } else {
                old(self).stale_describes_spec()
            },
            Self::machine_step(*old(self), *final(self), HandoverInput::End),
    {
        if self.asking {
            self.asking = false;
            if self.stale_describes < u32::MAX {
                self.stale_describes = self.stale_describes + 1;
            }
        }
        self.steps = Vec::new();
        self.lends = Vec::new();
        self.lends_handed = Vec::new();
        self.handing = Vec::new();
        self.waiting = 0;
        self.releasing = 0;
        self.declared = false;
        self.complete = false;
        self.cap = 0;
        self.covered = 0;
        self.need = 0;
    }

    /// Specification step relation for [`Machine::spec_step`].
    pub open spec fn machine_step(pre: Self, post: Self, input: HandoverInput) -> bool {
        match input {
            HandoverInput::Ask { need, .. } => {
                &&& post.need_spec() == need
                &&& (pre.is_asking_spec() ==> (post.steps_spec() == pre.steps_spec()
                    && post.handing_spec() == pre.handing_spec()
                    && post.releasing_spec() == pre.releasing_spec() && post.is_asking_spec()
                    && post.is_declared_spec() == pre.is_declared_spec()
                    && post.pending_spec() == pre.pending_spec()))
                &&& ((!pre.is_asking_spec() && !pre.is_declared_spec()) ==> (post.is_asking_spec()
                    && !post.is_declared_spec() && post.releasing_spec() == 0
                    && post.pending_spec() == pre.pending_spec().push(
                    HandoverOutput::Describe { need },
                )))
                &&& ((!pre.is_asking_spec() && pre.is_declared_spec() && pre.releasing_spec() > 0)
                    ==> (!post.is_asking_spec() && post.pending_spec().len()
                    <= pre.pending_spec().len() + 1 && (post.pending_spec().len()
                    > pre.pending_spec().len() ==> !(post.pending_spec().last() is Describe)
                    && !(post.pending_spec().last() is Refuse))))
                &&& ((!pre.is_asking_spec() && pre.is_declared_spec() && pre.waiting_spec() > 0
                    && post.pending_spec().len() > pre.pending_spec().len() && (
                    post.pending_spec().last() is Release || post.pending_spec().last() is Granted
                    || post.pending_spec().last() is Refuse)) ==> measure_lt(
                    post.measure(),
                    pre.measure(),
                ))
            },
            HandoverInput::Declare { .. } => {
                if pre.stale_describes_spec() > 0 {
                    &&& post.stale_describes_spec() == pre.stale_describes_spec() - 1
                    &&& post.steps_spec() == pre.steps_spec()
                    &&& post.is_declared_spec() == pre.is_declared_spec()
                    &&& post.is_asking_spec() == pre.is_asking_spec()
                    &&& post.pending_spec() == pre.pending_spec().push(HandoverOutput::StalePlan)
                } else {
                    &&& ((!pre.is_asking_spec() || pre.releasing_spec() > 0) ==> (post.steps_spec()
                        == pre.steps_spec() && post.is_declared_spec() == pre.is_declared_spec()
                        && post.pending_spec() == pre.pending_spec().push(HandoverOutput::Rejected)))
                    &&& ((pre.is_asking_spec() && pre.releasing_spec() == 0) ==> (
                        !post.is_asking_spec()
                        && (pre.is_declared_spec() ==> measure_le(post.measure(), pre.measure()))))
                }
            },
            HandoverInput::Released => {
                &&& (pre.releasing_spec() > 0 ==> (post.releasing_spec() == pre.releasing_spec() - 1
                    && measure_lt(post.measure(), pre.measure())))
                &&& (pre.releasing_spec() == 0 ==> post == pre)
            },
            HandoverInput::Handed { request } => {
                &&& (pre.handing_spec().contains(request) ==> measure_lt(
                    post.measure(),
                    pre.measure(),
                ))
                &&& (!pre.handing_spec().contains(request) ==> post == pre)
            },
            HandoverInput::Withdraw => {
                &&& (pre.waiting_spec() > 0 ==> (post.waiting_spec() == pre.waiting_spec() - 1
                    && measure_lt(post.measure(), pre.measure())))
                &&& (pre.waiting_spec() == 0 ==> post == pre)
            },
            HandoverInput::Failed => {
                if pre.stale_describes_spec() > 0 {
                    &&& post.stale_describes_spec() == pre.stale_describes_spec() - 1
                    &&& post.steps_spec() == pre.steps_spec()
                    &&& post.is_declared_spec() == pre.is_declared_spec()
                    &&& post.is_asking_spec() == pre.is_asking_spec()
                    &&& post.pending_spec() == pre.pending_spec().push(HandoverOutput::StaleFailure)
                } else {
                    &&& post.stale_describes_spec() == 0
                    &&& !post.is_declared_spec()
                    &&& !post.is_asking_spec()
                    &&& post.steps_spec().len() == 0
                    &&& post.releasing_spec() == 0
                    &&& post.waiting_spec() == 0
                    &&& post.handing_spec().len() == 0
                    &&& post.pending_spec() == pre.pending_spec()
                }
            },
            HandoverInput::End => {
                &&& !post.is_declared_spec()
                &&& !post.is_asking_spec()
                &&& post.steps_spec().len() == 0
                &&& post.releasing_spec() == 0
                &&& post.waiting_spec() == 0
                &&& post.stale_describes_spec() == if pre.is_asking_spec() {
                    if pre.stale_describes_spec() < u32::MAX {
                        (pre.stale_describes_spec() + 1) as u32
                    } else {
                        u32::MAX
                    }
                } else {
                    pre.stale_describes_spec()
                }
            },
        }
    }
}

impl Machine for HandoverBook {
    type Input = HandoverInput;
    type Output = HandoverOutput;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::machine_step(pre, post, input)
    }

    fn take(&mut self, input: HandoverInput) {
        match input {
            HandoverInput::Ask { free, need, retires } => {
                self.do_ask(free, need, retires);
            },
            HandoverInput::Declare { steps, complete, lends, held } => {
                self.do_declare(steps, complete, lends, held);
            },
            HandoverInput::Released => {
                if self.releasing > 0 {
                    self.released();
                }
            },
            HandoverInput::Handed { request } => {
                let _ = self.handed(request);
            },
            HandoverInput::Withdraw => {
                if self.waiting > 0 {
                    self.withdraw();
                }
            },
            HandoverInput::Failed => {
                self.do_failed();
            },
            HandoverInput::End => {
                self.do_end();
            },
        }
    }

    fn next(&mut self) -> Option<HandoverOutput> {
        if self.pending.len() == 0 {
            None
        } else {
            Some(self.pending.remove(0))
        }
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

    /// An object of `chain` (`None`: of no chain) that the requests `holders` hold.
    fn step(object: u64, bytes: u64, chain: Option<u64>, holders: &[(u64, bool)]) -> ReleaseStep {
        ReleaseStep {
            object,
            bytes,
            chain,
            holders: holders
                .iter()
                .map(|&(request, import)| Holder {
                    request: key(request),
                    import,
                })
                .collect(),
        }
    }

    /// A tail segment of region 1 that no request holds.
    fn now(object: u64, bytes: u64) -> ReleaseStep {
        step(object, bytes, Some(1), &[])
    }

    /// A tail segment of region 1 that `holders` hold.
    fn held(object: u64, bytes: u64, holders: &[(u64, bool)]) -> ReleaseStep {
        step(object, bytes, Some(1), holders)
    }

    /// A tail segment of `region` that `holders` hold.
    fn segment(region: u64, object: u64, holders: &[(u64, bool)]) -> ReleaseStep {
        step(object, GIB, Some(region), holders)
    }

    /// A step-page chunk, of no chain, that `holders` hold.
    fn chunk(object: u64, holders: &[(u64, bool)]) -> ReleaseStep {
        step(object, GIB, None, holders)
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

    #[test]
    fn a_chunk_releases_once_its_holders_leave_whatever_holds_the_objects_before_it() {
        let mut book = book(
            vec![
                segment(1, 10, &[(1, false), (2, false)]),
                chunk(20, &[(2, false)]),
                segment(1, 11, &[]),
            ],
            true,
        );
        assert_eq!(book.planned_bytes(), 3 * GIB);

        book.demand();
        assert_eq!(book.answer(0, GIB, false), hand(1, false));
        assert_eq!(book.answer(0, GIB, false), hand(2, false));
        assert_eq!(book.answer(0, GIB, false), Decision::Wait);

        // Request 2 leaves both objects. The chunk releases at once, although request 1 still
        // holds the segment before it; the segment behind that one stays.
        assert!(book.handed(key(2)));
        assert_eq!(book.answer(0, GIB, false), grant(vec![20]));
        assert_eq!(book.planned_bytes(), 2 * GIB);
        book.released();

        // The region's segments release from its tail, once request 1 left the first.
        book.demand();
        assert_eq!(book.answer(0, 2 * GIB, false), Decision::Wait);
        assert!(book.handed(key(1)));
        assert_eq!(book.answer(0, 2 * GIB, false), grant(vec![10, 11]));
        assert_eq!(book.planned_bytes(), 0);
        book.released();
        assert!(book.is_settled());
    }

    #[test]
    fn a_regions_segments_release_from_its_tail_without_waiting_for_another_region() {
        let mut book = book(
            vec![
                segment(1, 10, &[(1, false)]),
                segment(2, 30, &[]),
                segment(1, 11, &[]),
                segment(2, 31, &[]),
            ],
            true,
        );

        // Region 1's segment 11 waits for segment 10 before it; region 2 gives both its own.
        book.demand();
        assert_eq!(book.answer(0, 2 * GIB, false), grant(vec![30, 31]));
        assert_eq!(book.planned_bytes(), 2 * GIB);

        book.demand();
        assert_eq!(book.answer(0, 2 * GIB, false), hand(1, false));
        assert!(book.handed(key(1)));
        assert_eq!(book.answer(0, GIB, false), grant(vec![10]));
        // What stays planned and what the grants released add up to the plan's bytes.
        assert_eq!(book.planned_bytes(), GIB);
    }

    #[test]
    fn a_later_plan_leaves_out_an_object_released_elsewhere_wherever_it_stands() {
        let mut book = book(
            vec![
                segment(1, 10, &[(1, false)]),
                chunk(20, &[]),
                segment(1, 11, &[]),
            ],
            false,
        );

        // An object keeps its chain.
        assert!(!book.declare(
            vec![
                chunk(10, &[(1, false)]),
                chunk(20, &[]),
                segment(1, 11, &[])
            ],
            false,
            16 * GIB,
        ));
        // The release of chunk 20 on another GPU freed it on this one too.
        assert!(book.declare(
            vec![
                segment(1, 10, &[(1, false)]),
                segment(1, 11, &[]),
                segment(1, 12, &[]),
            ],
            true,
            16 * GIB,
        ));
        assert_eq!(book.planned_bytes(), 3 * GIB);
        book.demand();
        assert_eq!(book.answer(0, GIB, false), hand(1, false));
    }

    #[test]
    fn machine_prevents_duplicate_describe_and_waits_for_in_flight_release_and_lends() {
        let mut book = HandoverBook::new();
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: GIB }]
        );
        assert!(book.is_asking());

        // A second Ask while Describe is in flight emits nothing and updates need.
        book.take(HandoverInput::Ask {
            free: 0,
            need: 2 * GIB,
            retires: true,
        });
        assert!(crate::machine::drain(&mut book).is_empty());
        assert_eq!(book.need(), 2 * GIB);

        // Declare an incomplete plan with 2 GiB ready: grants Release(10) and enters releasing=1.
        book.take(HandoverInput::Declare {
            steps: vec![now(10, 2 * GIB)],
            complete: false,
            lends: Vec::new(),
            held: 16 * GIB,
        });
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());

        book.take(HandoverInput::Ask {
            free: 0,
            need: 2 * GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Release { objects: vec![10] }]
        );
        assert_eq!(book.releasing(), 1);

        // While Release(10) is in flight, Ask must NOT emit Describe (or Refuse), and an
        // unsolicited Declare is Rejected.
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());

        book.take(HandoverInput::Declare {
            steps: vec![now(11, GIB)],
            complete: true,
            lends: Vec::new(),
            held: 16 * GIB,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Rejected]
        );

        // Once Release(10) finishes, Ask emits exactly one extension Describe.
        book.take(HandoverInput::Released);
        assert_eq!(book.releasing(), 0);
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: GIB }]
        );

        // Complete plan with a standing lend outside steps: must hand over the lend and wait for
        // Handed before refusing.
        book.take(HandoverInput::Declare {
            steps: Vec::new(),
            complete: true,
            lends: vec![key(51)],
            held: 16 * GIB,
        });
        assert!(crate::machine::drain(&mut book).is_empty());

        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Hand {
                request: key(51),
                host_stage: true,
            }]
        );
        // While lend hand over is in flight, another Ask waits rather than refusing early.
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert!(crate::machine::drain(&mut book).is_empty());

        book.take(HandoverInput::Handed { request: key(51) });
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Refuse {
                shortfall: GIB,
                retirement: true,
            }]
        );
        assert!(book.is_settled());
    }

    #[test]
    fn end_while_asking_drops_stale_declare_and_accepts_next_plan() {
        let mut book = HandoverBook::new();
        book.take(HandoverInput::Ask {
            free: 0,
            need: 2 * GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: 2 * GIB }]
        );
        assert!(book.is_asking());
        assert!(!book.has_stale_describes());

        // Demand lifts before the first Describe reply arrives: End marks the in-flight Describe
        // as stale instead of losing track of it.
        book.take(HandoverInput::End);
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());
        assert!(!book.is_declared());
        assert!(book.has_stale_describes());

        // A new demand arrives before the stale reply arrives and sends a second Describe.
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: GIB }]
        );
        assert!(book.is_asking());
        assert!(book.has_stale_describes());

        // First (stale) reply arrives: dropped cleanly as StalePlan while keeping the second
        // Describe awaiting its own reply.
        book.take(HandoverInput::Declare {
            steps: vec![now(10, 2 * GIB)],
            complete: false,
            lends: Vec::new(),
            held: 16 * GIB,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::StalePlan]
        );
        assert!(book.is_asking());
        assert!(!book.is_declared());
        assert!(!book.has_stale_describes());

        // Second (current) reply arrives and is accepted cleanly without rejection.
        book.take(HandoverInput::Declare {
            steps: vec![now(11, GIB)],
            complete: true,
            lends: Vec::new(),
            held: 16 * GIB,
        });
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());
        assert!(book.is_declared());

        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Release { objects: vec![11] }]
        );
    }

    #[test]
    fn failed_while_asking_clears_asking_so_end_does_not_leak_stale_describe() {
        let mut book = HandoverBook::new();
        book.take(HandoverInput::Ask {
            free: 0,
            need: 2 * GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: 2 * GIB }]
        );
        assert!(book.is_asking());
        assert!(!book.has_stale_describes());

        // The head answered Describe with ReclaimFailed instead of ReleasePlan, and the Storage
        // Server then ends the plan via LiftReclaim -> End. No stale describe may be recorded.
        book.take(HandoverInput::Failed);
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());
        assert!(!book.has_stale_describes());

        book.take(HandoverInput::End);
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());
        assert!(!book.is_declared());
        assert!(!book.has_stale_describes());
    }

    #[test]
    fn failed_after_end_consumes_stale_describe_without_disturbing_next_describe() {
        let mut book = HandoverBook::new();
        book.take(HandoverInput::Ask {
            free: 0,
            need: 2 * GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: 2 * GIB }]
        );

        // Demand #1 lifts before the head answers Describe #1 -> stale_describes = 1.
        book.take(HandoverInput::End);
        assert!(!book.is_asking());
        assert!(book.has_stale_describes());

        // Demand #2 sends Describe #2 while Describe #1's failure is still in flight.
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Describe { need: GIB }]
        );
        assert!(book.is_asking());
        assert!(book.has_stale_describes());

        // Describe #1 fails on the FIFO wire: absorbed as StaleFailure while keeping Describe #2
        // live.
        book.take(HandoverInput::Failed);
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::StaleFailure]
        );
        assert!(book.is_asking());
        assert!(!book.has_stale_describes());

        // Describe #2's ReleasePlan arrives and is accepted cleanly.
        book.take(HandoverInput::Declare {
            steps: vec![now(11, GIB)],
            complete: true,
            lends: Vec::new(),
            held: 16 * GIB,
        });
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_asking());
        assert!(book.is_declared());

        // If a Release command on that live plan fails, Failed clears the declared plan and
        // outstanding release count cleanly without creating a stale_describes tombstone.
        book.take(HandoverInput::Ask {
            free: 0,
            need: GIB,
            retires: true,
        });
        assert_eq!(
            crate::machine::drain(&mut book),
            vec![HandoverOutput::Release { objects: vec![11] }]
        );
        assert_eq!(book.releasing(), 1);

        book.take(HandoverInput::Failed);
        assert!(crate::machine::drain(&mut book).is_empty());
        assert!(!book.is_declared());
        assert!(!book.is_asking());
        assert!(!book.has_stale_describes());
        assert_eq!(book.releasing(), 0);
        assert!(book.is_settled());
    }
}
