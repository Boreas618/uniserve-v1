//! Abstract TLA+ specification (`Updater.tla`, `Convergence.tla`, `Revisions.tla`)
//! and unbounded Verus inductive safety proofs (C1–C3, E1–E4).

use vstd::prelude::*;

use super::types::*;

mod actions;
mod proofs;
mod properties;

// The parts hold only specification items, which are erased outside Verus.
#[cfg(verus_keep_ghost)]
pub use {actions::*, proofs::*, properties::*};

verus! {

// =============================================================================
// Abstract TLA+ specification types & predicates (Updater.tla / Convergence.tla / Revisions.tla)
// =============================================================================

/// Pure abstract epoch record (`Updater.tla` `recs[e]`).
pub ghost struct SpecEpochRecord {
    pub status: EpochRecordState,
    pub modules: Seq<char>,
    pub previous: Option<Seq<char>>,
    pub generation: Option<u64>,
}

/// Abstract continuation kind pending synchronous node RPC replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecContinuation {
    None,
    CopySources,
    HoldSanitizers,
    SpawnTargets,
    ClaimPrepare,
    ClaimAbandon,
    ClaimCommit,
    ClaimRollback,
    /// [`Program`] effects of a program update in flight.
    Programs,
    /// [`Restart`] effects of a recovery in flight.
    Restarts,
    /// [`Publish`] effects of a committed recovery in flight.
    Publications,
}

/// Pure abstract view of an active update (`Updater.tla` `u`).
pub ghost struct SpecActiveUpdate {
    pub number: u64,
    pub is_epoch: bool,
    pub digest: Seq<char>,
    pub serving_epoch: u64,
    pub stage: Stage,
    pub back: bool,
    pub failed: bool,
    pub commit_asked: bool,
    pub switch_began: bool,
    pub trial_began: bool,
    pub nodes_len: nat,
    pub acked: Set<usize>,
    pub target_epoch: u64,
    pub launches_len: nat,
    pub targets_len: nat,
    pub parked: Set<usize>,
    pub serving: Set<usize>,
    pub draining: bool,
    pub drained: Set<usize>,
    pub targets_draining: bool,
    pub target_left: Set<usize>,
    pub previous_exited: Set<usize>,
    pub relaunch_due: Set<usize>,
    pub claimed: bool,
    /// Whether the update is a recovery ([`UpdateForm::Recovery`]), whose epoch is
    /// `target_epoch`.
    pub recovery: bool,
}

/// Pure abstract view of [`Updater`] (`Updater.tla` daemon state `d`).
pub ghost struct SpecUpdater {
    pub active: Option<SpecActiveUpdate>,
    pub continuation: SpecContinuation,
    pub trial_observing: bool,
    pub records: Map<u64, SpecEpochRecord>,
    pub unavailable: Set<Seq<char>>,
    /// The epochs awaiting retirement (`Updater.tla` `retire`).
    pub retire: Set<u64>,
    /// Each `(epoch, launch)` whose epoch's storage stays held until the engine of `launch` is
    /// proven ended (`Updater.tla` `held`).
    pub held: Set<(u64, u64)>,
    /// Whether the claims of a retirement are in flight (`Updater.tla` `retirement.on`).
    pub retiring: bool,
    pub ended: Seq<(u64, Stage)>,
}

/// Initial abstract daemon state (`Updater.tla` `InitDaemon`).
pub open spec fn spec_updater_init() -> SpecUpdater {
    SpecUpdater {
        active: None,
        continuation: SpecContinuation::None,
        trial_observing: false,
        records: Map::empty(),
        unavailable: Set::empty(),
        retire: Set::empty(),
        held: Set::empty(),
        retiring: false,
        ended: Seq::empty(),
    }
}

/// The end of an update appended to `ended` (`Updater.tla` `Settle`): every end is kept, so a
/// decision about an update (a revision's converge, a reader of its stage) never reads an end
/// that is gone.
pub open spec fn spec_ended_append(ended: Seq<(u64, Stage)>, entry: (u64, Stage)) -> Seq<(u64, Stage)> {
    ended.push(entry)
}

/// Inductive invariant on `SpecUpdater` (`Updater.tla`).
pub open spec fn spec_updater_inv(d: SpecUpdater) -> bool {
    &&& forall|i: int| 0 <= i < d.ended.len() ==> (#[trigger] d.ended[i]).1.spec_ended()
    &&& d.trial_observing ==> d.active.is_some()
    &&& d.active.is_none() ==> d.continuation == SpecContinuation::None
    // A retirement's claims run only while no update is in flight.
    &&& d.retiring ==> d.active.is_none()
    &&& match d.active {
        None => true,
        Some(u) => {
            &&& (!u.stage.spec_ended() || d.continuation != SpecContinuation::None)
            &&& (u.back ==> (u.stage == Stage::Switching || u.stage == Stage::RolledBack))
            &&& (u.stage == Stage::Trial ==> (!u.back && u.switch_began && u.trial_began))
            &&& ((u.stage == Stage::Switching && !u.back) ==> u.switch_began)
            &&& (d.trial_observing ==> (
                u.stage == Stage::Trial
                || (u.stage == Stage::Switching && u.back)
                || u.stage.spec_ended()
            ))
            &&& forall|x: usize| #[trigger] u.acked.contains(x) ==> x < u.nodes_len
            // A recovery starts its replicas at its epoch and commits or is abandoned: it has no
            // switch, trial or rollback.
            &&& (u.recovery ==> {
                &&& !u.is_epoch
                &&& !u.back
                &&& (u.stage == Stage::Preparing || u.stage == Stage::Committed || u.stage == Stage::Abandoned)
                &&& !d.trial_observing
                &&& d.records.contains_key(u.target_epoch)
            })
            &&& (u.is_epoch ==> {
                &&& u.targets_len <= u.launches_len
                &&& forall|x: usize| #[trigger] u.parked.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.serving.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.target_left.contains(x) ==> x < u.targets_len
                &&& forall|x: usize| #[trigger] u.drained.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.previous_exited.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.relaunch_due.contains(x) ==> x < u.nodes_len
                &&& d.records.contains_key(u.target_epoch)
                &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> u.targets_len > 0)
            })
            &&& match d.continuation {
                SpecContinuation::None => true,
                SpecContinuation::CopySources => !u.is_epoch && !u.recovery && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::HoldSanitizers => u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned) && u.targets_len == 0,
                SpecContinuation::SpawnTargets => u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::ClaimPrepare => u.is_epoch && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
                SpecContinuation::ClaimAbandon => u.is_epoch && !u.back && u.stage == Stage::Abandoned,
                SpecContinuation::ClaimCommit => u.is_epoch && !u.back && u.stage == Stage::Committed,
                SpecContinuation::ClaimRollback => u.is_epoch && u.back && u.stage == Stage::Switching,
                SpecContinuation::Programs => !u.is_epoch && !u.recovery && (
                    u.stage == Stage::Preparing
                    || u.stage == Stage::Switching
                    || u.stage == Stage::Abandoned
                ),
                SpecContinuation::Restarts => u.recovery && u.stage == Stage::Preparing,
                SpecContinuation::Publications => u.recovery && u.stage == Stage::Committed,
            }
        }
    }
}

/// Valid monotone stage progression for an active update that remains active across a step.
///
/// Enforces forward-only lifecycle progression:
/// - `Preparing` may remain `Preparing`, enter `Switching(!back)` / `Trial` / `Committed`,
///   enter rollback (`Switching(back)` / `RolledBack`), or abandon (`Abandoned`).
/// - `Switching(!back)` never regresses to `Preparing` and never abandons.
/// - `Trial` never regresses to `Preparing` or `Switching(!back)` and never abandons.
/// - `Switching(back)` stays on the rollback path (`Switching(back)` or `RolledBack`).
/// - Ended stages (`Committed`, `RolledBack`, `Abandoned`) never change stage.
pub open spec fn spec_stage_advances(
    pre_stage: Stage,
    pre_back: bool,
    post_stage: Stage,
    post_back: bool,
) -> bool {
    match (pre_stage, pre_back) {
        (Stage::Preparing, false) => {
            ||| (post_stage == Stage::Preparing && !post_back)
            ||| (post_stage == Stage::Switching && !post_back)
            ||| (post_stage == Stage::Trial && !post_back)
            ||| (post_stage == Stage::Committed && !post_back)
            ||| (post_stage == Stage::Switching && post_back)
            ||| (post_stage == Stage::RolledBack && post_back)
            ||| (post_stage == Stage::Abandoned && !post_back)
        }
        (Stage::Switching, false) => {
            ||| (post_stage == Stage::Switching && !post_back)
            ||| (post_stage == Stage::Trial && !post_back)
            ||| (post_stage == Stage::Committed && !post_back)
            ||| (post_stage == Stage::Switching && post_back)
            ||| (post_stage == Stage::RolledBack && post_back)
        }
        (Stage::Trial, false) => {
            ||| (post_stage == Stage::Trial && !post_back)
            ||| (post_stage == Stage::Committed && !post_back)
            ||| (post_stage == Stage::Switching && post_back)
            ||| (post_stage == Stage::RolledBack && post_back)
        }
        (Stage::Switching, true) => {
            ||| (post_stage == Stage::Switching && post_back)
            ||| (post_stage == Stage::RolledBack && post_back)
        }
        (Stage::Committed, false) => post_stage == Stage::Committed && !post_back,
        (Stage::RolledBack, _) => post_stage == Stage::RolledBack && (pre_back ==> post_back),
        (Stage::Abandoned, false) => post_stage == Stage::Abandoned && !post_back,
        _ => false,
    }
}

/// Terminal stages reachable when settling an active update from `(pre_stage, pre_back)`.
pub open spec fn spec_stage_can_settle(
    pre_stage: Stage,
    pre_back: bool,
    settled: Stage,
) -> bool {
    match (pre_stage, pre_back) {
        (Stage::Preparing, false) =>
            settled == Stage::Abandoned
                || settled == Stage::Committed
                || settled == Stage::RolledBack,
        (Stage::Switching, false) =>
            settled == Stage::Committed || settled == Stage::RolledBack,
        (Stage::Trial, false) =>
            settled == Stage::Committed || settled == Stage::RolledBack,
        (Stage::Switching, true) => settled == Stage::RolledBack,
        (Stage::Committed, false) => settled == Stage::Committed,
        (Stage::RolledBack, _) => settled == Stage::RolledBack,
        (Stage::Abandoned, false) => settled == Stage::Abandoned,
        _ => false,
    }
}

/// Abstract updater transition: `Updater` either stayed on the same update with monotone stage
/// progression (preserving `number`, `is_epoch`, `target_epoch`, and `ended`) or settled into an
/// allowed terminal stage for `(u.stage, u.back)`.
pub open spec fn spec_updater_same_or_settled(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => {
            ||| {
                &&& post.active.is_some()
                &&& post.active.unwrap().number == u.number
                &&& post.active.unwrap().is_epoch == u.is_epoch
                &&& (u.is_epoch ==> post.active.unwrap().target_epoch == u.target_epoch)
                &&& (u.back ==> post.active.unwrap().back)
                &&& spec_stage_advances(
                    u.stage,
                    u.back,
                    post.active.unwrap().stage,
                    post.active.unwrap().back,
                )
                &&& post.ended == pre.ended
            }
            ||| {
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& (
                    (spec_stage_can_settle(u.stage, u.back, Stage::Committed)
                        && post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed)))
                    || (spec_stage_can_settle(u.stage, u.back, Stage::RolledBack)
                        && post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack)))
                    || (spec_stage_can_settle(u.stage, u.back, Stage::Abandoned)
                        && post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned)))
                )
            }
        }
    }
}

/// Concrete updater transition for `switch` (`Preparing -> Switching(!back)`) and
/// `progress_switch` (`Switching(!back) -> Switching(!back) | Trial | Committed | rollback`).
pub open spec fn spec_updater_switch(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => false,
        Some(u) => {
            &&& !u.back
            &&& match u.stage {
                Stage::Preparing => {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& (u.is_epoch ==> post.active.unwrap().target_epoch == u.target_epoch)
                    &&& post.active.unwrap().stage == Stage::Switching
                    &&& !post.active.unwrap().back
                    &&& post.active.unwrap().switch_began
                    &&& post.ended == pre.ended
                }
                Stage::Switching => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch == u.is_epoch
                        &&& (u.is_epoch ==> post.active.unwrap().target_epoch == u.target_epoch)
                        &&& spec_stage_advances(
                            Stage::Switching,
                            false,
                            post.active.unwrap().stage,
                            post.active.unwrap().back,
                        )
                        &&& (post.active.unwrap().stage == Stage::Trial ==> (
                            !post.active.unwrap().back
                            && post.active.unwrap().switch_began
                            && post.active.unwrap().trial_began
                        ))
                        &&& post.ended == pre.ended
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& (
                            post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                            || post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                        )
                    }
                }
                _ => false,
            }
        }
    }
}

/// Whether a pair of `held` names `epoch`: some engine of the epoch is not proven ended.
pub open spec fn spec_holds(held: Set<(u64, u64)>, epoch: u64) -> bool {
    exists|launch: u64| #[trigger] held.contains((epoch, launch))
}

/// `d` with the storage awaiting retirement `from` states (`retire` and `held`).
pub open spec fn spec_with_retirement_of(d: SpecUpdater, from: SpecUpdater) -> SpecUpdater {
    SpecUpdater { retire: from.retire, held: from.held, ..d }
}

/// Abstract updater transition for the exits an `Input::Events` takes before anything else,
/// whatever update is in flight or none (`Updater.tla` `ProveHeld`): pairs of `held` whose engine
/// exited leave, and only an epoch no pair holds any more joins the epochs awaiting retirement;
/// nothing else changes.
pub open spec fn spec_held_proven(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& post.active == pre.active
    &&& post.continuation == pre.continuation
    &&& post.trial_observing == pre.trial_observing
    &&& post.records == pre.records
    &&& post.unavailable == pre.unavailable
    &&& post.retiring == pre.retiring
    &&& post.ended == pre.ended
    &&& post.held.subset_of(pre.held)
    &&& pre.retire.subset_of(post.retire)
    &&& forall|epoch: u64| #[trigger] post.retire.contains(epoch) && !pre.retire.contains(epoch)
        ==> spec_holds(pre.held, epoch) && !spec_holds(post.held, epoch)
}

/// Exits proven one after another prove storage as the exits taken together do.
pub proof fn lemma_held_proven_trans(a: SpecUpdater, b: SpecUpdater, c: SpecUpdater)
    requires
        spec_held_proven(a, b),
        spec_held_proven(b, c),
    ensures
        spec_held_proven(a, c),
{
    assert forall|epoch: u64| #[trigger] c.retire.contains(epoch) && !a.retire.contains(epoch)
        implies spec_holds(a.held, epoch) && !spec_holds(c.held, epoch) by {
        if b.retire.contains(epoch) {
            assert(!spec_holds(b.held, epoch));
            if spec_holds(c.held, epoch) {
                let launch = choose|launch: u64| #[trigger] c.held.contains((epoch, launch));
                assert(b.held.contains((epoch, launch)));
            }
        } else {
            let launch = choose|launch: u64| #[trigger] b.held.contains((epoch, launch));
            assert(a.held.contains((epoch, launch)));
        }
    };
}

/// A step that proves nothing is one of exits proven.
pub proof fn lemma_held_proven_refl(d: SpecUpdater)
    ensures
        spec_held_proven(d, d),
{
}

/// An update in flight that moves on from the state its events' exits proved storage in moves on
/// from the state before them.
pub proof fn lemma_events_after_held(pre: SpecUpdater, mid: SpecUpdater, post: SpecUpdater)
    requires
        spec_held_proven(pre, mid),
        mid.active.is_some(),
        spec_updater_same_or_settled(mid, post),
    ensures
        spec_updater_events(pre, post),
{
    let kept = spec_with_retirement_of(post, pre);
    assert(spec_updater_inv(kept));
    assert(spec_updater_same_or_settled(pre, kept));
}

/// Concrete updater transition for `Input::Events`: its exits prove the storage held for their
/// engines first (`spec_held_proven`, all that moves with no update in flight), and the update in
/// flight obeys monotone stage progression and terminal settlement constraints
/// (`spec_stage_advances` / `spec_stage_can_settle`).
pub open spec fn spec_updater_events(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_same_or_settled(pre, spec_with_retirement_of(post, pre))
    &&& (pre.active.is_none() ==> spec_held_proven(pre, post))
}

/// Abstract updater transition for `Input::Retire` (`Updater.tla` `RetireQueued`): with nothing in
/// flight and epochs awaiting retirement, the retirement's claims go out; otherwise, and with no
/// claim to send, nothing changes.
pub open spec fn spec_updater_retire(pre: SpecUpdater, post: SpecUpdater) -> bool {
    ||| post == pre
    ||| {
        &&& pre.active.is_none()
        &&& !pre.retiring
        &&& post == SpecUpdater { retiring: true, ..pre }
    }
}

/// Abstract updater transition for the end of a claim of the retirement in flight (`Updater.tla`
/// `RetirementClaimed`): the next claim goes out, or, after the last, the retirement ends, the
/// epochs it retired leaving those awaiting retirement unless a claim was refused.
pub open spec fn spec_updater_retirement_done(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& pre.retiring
    &&& post.active == pre.active
    &&& post.continuation == pre.continuation
    &&& post.trial_observing == pre.trial_observing
    &&& post.records == pre.records
    &&& post.unavailable == pre.unavailable
    &&& post.held == pre.held
    &&& post.ended == pre.ended
    &&& post.retire.subset_of(pre.retire)
    &&& (post.retiring ==> post.retire == pre.retire)
}

/// Concrete updater transition for the end of a relaunch (`Updater.tla` `Relaunched`): during
/// rollback (`Switching(back=true)`) it stays in rollback or settles strictly `RolledBack`; on
/// trial, where a lost target is started again, it moves on as an engine's event does (the
/// trial goes on, commits, or goes back when the target did not start); otherwise it changes
/// nothing.
pub open spec fn spec_updater_relaunched(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        Some(u) if (u.stage == Stage::Trial || u.stage == Stage::Switching) && !u.back =>
            spec_updater_same_or_settled(pre, post),
        Some(u) if u.stage == Stage::Switching && u.back => {
            ||| {
                &&& post.active.is_some()
                &&& post.active.unwrap().number == u.number
                &&& post.active.unwrap().is_epoch == u.is_epoch
                &&& (u.is_epoch ==> post.active.unwrap().target_epoch == u.target_epoch)
                &&& post.active.unwrap().back
                &&& (post.active.unwrap().stage == Stage::Switching
                    || post.active.unwrap().stage == Stage::RolledBack)
                &&& post.ended == pre.ended
            }
            ||| {
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
            }
        }
        _ => post == pre,
    }
}

/// Concrete updater transition for `Input::EffectReply`: dispatches on `pre.continuation` so
/// each pending RPC continuation can only stay in its stage, advance to its next continuation,
/// or settle with the exact terminal stage of that continuation.
pub open spec fn spec_updater_effect_reply(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        // With no update in flight, only the claims of a retirement await their ends.
        None => post == pre || spec_updater_retirement_done(pre, post),
        Some(u) => {
            ||| post == pre
            ||| match pre.continuation {
                SpecContinuation::None => post == pre,
                // A program effect's end moves the update on as an engine's event does.
                SpecContinuation::Programs => post == pre,
                // A recovery's effects end through `spec_updater_recovery_done`.
                SpecContinuation::Restarts | SpecContinuation::Publications => post == pre,
                // Sanitizer holds end through `sanitizer_held_done` (`spec_updater_same_or_settled`).
                SpecContinuation::HoldSanitizers => post == pre,
                SpecContinuation::CopySources => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& !post.active.unwrap().is_epoch
                        &&& post.active.unwrap().stage == Stage::Preparing
                        &&& !post.active.unwrap().back
                        // The next copy, or, once the last one ended, a generation update's
                        // preparation or a program update's first program.
                        &&& (post.continuation == SpecContinuation::CopySources
                            || post.continuation == SpecContinuation::Programs
                            || post.continuation == SpecContinuation::None)
                        &&& post.ended == pre.ended
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                    }
                }
                SpecContinuation::SpawnTargets => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch
                        &&& post.active.unwrap().target_epoch == u.target_epoch
                        &&& !post.active.unwrap().back
                        &&& post.ended == pre.ended
                        &&& (
                            (post.active.unwrap().stage == Stage::Preparing
                                && post.active.unwrap().targets_len >= u.targets_len
                                && (post.continuation == SpecContinuation::SpawnTargets
                                    || post.continuation == SpecContinuation::ClaimPrepare
                                    || post.continuation == SpecContinuation::None))
                            || (post.active.unwrap().stage == Stage::Abandoned
                                && post.continuation == SpecContinuation::ClaimAbandon)
                        )
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                    }
                }
                SpecContinuation::ClaimPrepare => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch
                        &&& post.active.unwrap().target_epoch == u.target_epoch
                        &&& !post.active.unwrap().back
                        &&& post.ended == pre.ended
                        &&& (
                            (post.active.unwrap().stage == Stage::Preparing
                                && (post.continuation == SpecContinuation::ClaimPrepare
                                    || post.continuation == SpecContinuation::None))
                            || (post.active.unwrap().stage == Stage::Abandoned
                                && post.continuation == SpecContinuation::ClaimAbandon)
                        )
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                    }
                }
                SpecContinuation::ClaimAbandon => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch
                        &&& post.active.unwrap().target_epoch == u.target_epoch
                        &&& post.active.unwrap().stage == Stage::Abandoned
                        &&& !post.active.unwrap().back
                        &&& post.continuation == SpecContinuation::ClaimAbandon
                        &&& post.ended == pre.ended
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                    }
                }
                SpecContinuation::ClaimCommit => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch
                        &&& post.active.unwrap().target_epoch == u.target_epoch
                        &&& post.active.unwrap().stage == Stage::Committed
                        &&& !post.active.unwrap().back
                        &&& post.continuation == SpecContinuation::ClaimCommit
                        &&& post.ended == pre.ended
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                    }
                }
                SpecContinuation::ClaimRollback => {
                    ||| {
                        &&& post.active.is_some()
                        &&& post.active.unwrap().number == u.number
                        &&& post.active.unwrap().is_epoch
                        &&& post.active.unwrap().target_epoch == u.target_epoch
                        &&& post.active.unwrap().stage == Stage::Switching
                        &&& post.active.unwrap().back
                        &&& post.continuation == SpecContinuation::ClaimRollback
                        &&& post.ended == pre.ended
                    }
                    ||| {
                        &&& post.active.is_none()
                        &&& !post.trial_observing
                        &&& post.continuation == SpecContinuation::None
                        &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                    }
                }
            }
        }
    }
}

/// Abstract updater transition for starting a generation update.
pub open spec fn spec_updater_start_generation(pre: SpecUpdater, post: SpecUpdater, number: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& pre.active.is_none()
    &&& !post.trial_observing
    &&& post.ended == pre.ended
    &&& post.active.is_some()
    &&& post.active.unwrap().number == number
    &&& !post.active.unwrap().is_epoch
    &&& post.active.unwrap().stage == Stage::Preparing
    &&& !post.active.unwrap().back
}

/// Abstract updater transition for starting an epoch update.
///
/// An update whose plan has no target launch has no engine to serve its epoch: it is abandoned
/// at preparation (`Updater.tla` `PrepareEpoch`), ending at once or awaiting its abandon's claims.
pub open spec fn spec_updater_start_epoch(pre: SpecUpdater, post: SpecUpdater, number: u64, target_epoch: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& pre.active.is_none()
    &&& {
        ||| {
            &&& !post.trial_observing
            &&& post.ended == pre.ended
            &&& post.active.is_some()
            &&& post.active.unwrap().number == number
            &&& post.active.unwrap().is_epoch
            &&& post.active.unwrap().target_epoch == target_epoch
            &&& post.active.unwrap().stage == Stage::Preparing
            &&& !post.active.unwrap().back
            &&& post.records.contains_key(target_epoch)
        }
        ||| {
            &&& post.ended == pre.ended
            &&& post.active.is_some()
            &&& post.active.unwrap().number == number
            &&& post.active.unwrap().is_epoch
            &&& post.active.unwrap().target_epoch == target_epoch
            &&& post.active.unwrap().stage == Stage::Abandoned
            &&& !post.active.unwrap().back
        }
        ||| {
            &&& post.active.is_none()
            &&& post.continuation == SpecContinuation::None
            &&& post.ended == spec_ended_append(pre.ended, (number, Stage::Abandoned))
        }
    }
}

/// Whether `d`'s update in flight is a recovery ([`UpdateForm::Recovery`]).
pub open spec fn spec_updater_recovering(d: SpecUpdater) -> bool {
    match d.active {
        Some(u) => u.recovery,
        None => false,
    }
}

/// Abstract updater transition for starting a recovery of epoch `epoch`: the epoch is recorded
/// preparing and the replicas' starts are in flight, or, with no replica to start, the epoch is
/// released and the recovery abandoned.
pub open spec fn spec_updater_start_recovery(pre: SpecUpdater, post: SpecUpdater, number: u64, epoch: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& pre.active.is_none()
    &&& !post.trial_observing
    &&& post.records.contains_key(epoch)
    &&& {
        ||| {
            &&& post.active.is_some()
            &&& post.active.unwrap().number == number
            &&& post.active.unwrap().recovery
            &&& post.active.unwrap().target_epoch == epoch
            &&& post.active.unwrap().stage == Stage::Preparing
            &&& !post.active.unwrap().back
            &&& post.continuation == SpecContinuation::Restarts
            &&& post.ended == pre.ended
            &&& post.records[epoch].status == EpochRecordState::Preparing
        }
        ||| {
            &&& post.active.is_none()
            &&& post.continuation == SpecContinuation::None
            &&& post.ended == spec_ended_append(pre.ended, (number, Stage::Abandoned))
            &&& post.records[epoch].status == EpochRecordState::Released
        }
    }
}

/// Abstract updater transition for the end of an effect while a recovery is in flight: an end of
/// none of its own effects changes nothing; once every start ended, the recovery commits with
/// its epoch recorded serving and its publications in flight (or ends at once, with no host to
/// publish on), or, when no replica started, is abandoned with its epoch released; once every
/// publication ended, the committed recovery ends.
pub open spec fn spec_updater_recovery_done(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => false,
        Some(u) => {
            let epoch = u.target_epoch;
            ||| post == pre
            ||| {
                &&& pre.continuation == SpecContinuation::Restarts
                &&& post.active.is_some()
                &&& post.active.unwrap().number == u.number
                &&& post.active.unwrap().recovery
                &&& post.active.unwrap().target_epoch == epoch
                &&& post.active.unwrap().stage == Stage::Committed
                &&& !post.active.unwrap().back
                &&& post.continuation == SpecContinuation::Publications
                &&& post.ended == pre.ended
                &&& post.records.contains_key(epoch)
                &&& post.records[epoch].status == EpochRecordState::Serving
            }
            ||| {
                &&& pre.continuation == SpecContinuation::Restarts
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& post.records.contains_key(epoch)
                &&& ((post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                        && post.records[epoch].status == EpochRecordState::Serving)
                    || (post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                        && post.records[epoch].status == EpochRecordState::Released))
            }
            ||| {
                &&& pre.continuation == SpecContinuation::Publications
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& post.records == pre.records
                &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
            }
        }
    }
}

/// Abstract updater transition for `Adopt`: the epoch records, unavailable marks and storage
/// awaiting retirement a deployment carries over join the recorded ones; nothing about an update
/// changes.
pub open spec fn spec_updater_adopt(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& post.active == pre.active
    &&& post.continuation == pre.continuation
    &&& post.trial_observing == pre.trial_observing
    &&& pre.retire.subset_of(post.retire)
    &&& pre.held.subset_of(post.held)
    &&& post.retiring == pre.retiring
    &&& post.ended == pre.ended
    &&& pre.records.dom().subset_of(post.records.dom())
    &&& pre.unavailable.subset_of(post.unavailable)
}

/// Abstract updater transition for `Done`: the end of an effect in flight of a continuation
/// moves that continuation on as a node's reply does; any other effect's end moves the update
/// on as an engine's event does.
pub open spec fn spec_updater_done(pre: SpecUpdater, post: SpecUpdater) -> bool {
    if spec_updater_recovering(pre) {
        spec_updater_recovery_done(pre, post)
    } else {
        ||| spec_updater_effect_reply(pre, post)
        ||| spec_updater_same_or_settled(pre, post)
        ||| spec_updater_relaunched(pre, post)
    }
}

/// A step that changes nothing is one that stays on the same update.
pub proof fn lemma_same_or_settled_refl(d: SpecUpdater)
    requires
        spec_updater_inv(d),
    ensures
        spec_updater_same_or_settled(d, d),
{
}

/// Abstract updater transition for `BeginTrial`.
pub open spec fn spec_updater_begin_trial(pre: SpecUpdater, post: SpecUpdater) -> bool {
    match pre.active {
        Some(u) if u.stage == Stage::Trial => {
            post == SpecUpdater { trial_observing: true, ..pre }
        }
        _ => post == pre,
    }
}

/// Abstract updater transition for `Commit`.
pub open spec fn spec_updater_commit(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => match u.stage {
            Stage::Preparing => {
                &&& post.active == Some(SpecActiveUpdate { commit_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.held == pre.held
                &&& post.ended == pre.ended
            }
            Stage::Switching if !u.back => {
                &&& post.active == Some(SpecActiveUpdate { commit_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.held == pre.held
                &&& post.ended == pre.ended
            }
            // An epoch update whose previous epoch has not drained, or whose lost target is being
            // started again, stays on trial with the commit asked.
            Stage::Trial => {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& (post.active.unwrap().stage == Stage::Committed
                        || (u.is_epoch && post.active.unwrap().stage == Stage::Trial))
                    &&& !post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                }
            }
            _ => post == pre,
        }
    }
}

/// Abstract updater transition for `Steer`: the step options of an epoch update in flight change,
/// and the update moves on as an engine's event moves it.
pub open spec fn spec_updater_steer(pre: SpecUpdater, post: SpecUpdater) -> bool {
    spec_updater_same_or_settled(pre, post)
}

/// Abstract updater transition for `Abandon`.
pub open spec fn spec_updater_abandon(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => {
            &&& !u.back
            &&& {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& (u.is_epoch ==> post.active.unwrap().target_epoch == u.target_epoch)
                    &&& post.active.unwrap().stage == Stage::Abandoned
                    &&& !post.active.unwrap().back
                    &&& (pre.continuation == SpecContinuation::None ==> post.continuation == SpecContinuation::ClaimAbandon)
                    &&& (pre.continuation != SpecContinuation::None ==> post.continuation == pre.continuation)
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                }
            }
        }
    }
}

/// Abstract updater transition for `Rollback`.
pub open spec fn spec_updater_rollback(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        None => post == pre,
        Some(u) => match u.stage {
            Stage::Preparing => spec_updater_abandon(pre, post),
            Stage::Switching if !u.back => {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                }
            }
            Stage::Trial => {
                ||| {
                    &&& post.active.is_some()
                    &&& post.active.unwrap().number == u.number
                    &&& post.active.unwrap().is_epoch == u.is_epoch
                    &&& post.active.unwrap().back
                    &&& post.ended == pre.ended
                }
                ||| {
                    &&& post.active.is_none()
                    &&& !post.trial_observing
                    &&& post.continuation == SpecContinuation::None
                    &&& post.ended == spec_ended_append(pre.ended, (u.number, Stage::RolledBack))
                }
            }
            _ => post == pre,
        }
    }
}

/// Abstract updater transition for `ThresholdFailed`.
pub open spec fn spec_updater_threshold(pre: SpecUpdater, post: SpecUpdater, update: u64) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        Some(u) if pre.trial_observing && u.number == update && u.stage == Stage::Trial => {
            spec_updater_rollback(pre, post)
        }
        _ => post == pre,
    }
}

/// Abstract updater transition for `Tick`.
pub open spec fn spec_updater_tick(pre: SpecUpdater, post: SpecUpdater) -> bool {
    ||| post == pre
    ||| (pre.active.is_some()
        && pre.active.unwrap().stage == Stage::Trial
        && spec_updater_commit(pre, post))
}

// =============================================================================
// Full Convergence + Revisions TLA+ Specification (`SpecState`) & Safety Proofs
// =============================================================================

/// Result state of a revision on disk (`Revisions.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevResult {
    Converging,
    Converged,
    RolledBack,
    Abandoned,
}

/// Lifecycle state of an engine process (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngLife {
    Absent,
    Starting,
    Parked,
    Serving,
    Draining,
    Stopped,
    Exited,
}

impl EngLife {
    pub open spec fn alive(self) -> bool {
        match self {
            EngLife::Starting | EngLife::Parked | EngLife::Serving | EngLife::Draining => true,
            EngLife::Absent | EngLife::Stopped | EngLife::Exited => false,
        }
    }

    pub open spec fn dead(self) -> bool {
        !self.alive()
    }
}

/// Generation state of an engine process (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenState {
    Steady,
    Preparing,
    Prepared,
    Switching,
    Trial,
}

/// One job/batch item in a world's ordered stream (`Convergence.tla`).
pub ghost enum StreamJob {
    Batch { bucket: nat },
    Bucket { bucket: nat, generation: nat },
    Rollback { generation: nat, kept: nat },
    Release { generation: nat },
}

/// One executed batch record (`Convergence.tla` `ran`: `<<world, index, rank, gen>>`).
pub ghost struct BatchRun {
    pub world: nat,
    pub index: nat,
    pub rank: nat,
    pub generation: nat,
}

/// Content / cache key of a host device page (`Convergence.tla`).
pub ghost enum PageContent {
    None,
    EpochContent { seed: nat },
    Mixed,
}

/// One device page on a host (`Convergence.tla` `pages[h][k]`).
pub ghost struct SpecPage {
    pub owners: Set<nat>,
    pub holder: Option<nat>,
    pub content: PageContent,
    pub key: PageContent,
}

/// Lifecycle state of an inference request (`Convergence.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqState {
    Idle,
    Running,
    Migrating,
    Done,
}

/// One inference request (`Convergence.tla` `req[q]`).
pub ghost struct SpecReq {
    pub st: ReqState,
    pub replica: nat,
    pub epoch: nat,
    pub engine: nat,
    pub host: nat,
    pub page: nat,
    pub keep: bool,
}

/// Combined TLA+ state of `Updater.tla`, `Convergence.tla`, and `Revisions.tla`.
pub ghost struct SpecState {
    // Daemon updater state (`Updater.tla`).
    pub daemon: SpecUpdater,
    // Revision state (`Revisions.tla`, C1).
    pub revs: Map<nat, RevResult>,
    pub cur: nat,
    pub serves: nat,
    pub leader: bool,
    // Convergence worlds / engines / streams (`Convergence.tla`, C2).
    pub worlds: Set<nat>,
    pub launches: Set<nat>,
    pub buckets: Set<nat>,
    pub head_of: Map<nat, nat>,
    pub host_of: Map<nat, nat>,
    pub epoch_of: Map<nat, nat>,
    pub replica_of: Map<nat, nat>,
    pub eng_life: Map<nat, EngLife>,
    pub eng_gst: Map<nat, GenState>,
    pub eng_gen: Map<nat, nat>,
    pub eng_next: Map<nat, nat>,
    pub eng_numbered: Map<nat, nat>,
    pub stream: Map<nat, Seq<StreamJob>>,
    pub pos: Map<nat, nat>,
    pub graph: Map<nat, Map<nat, nat>>,
    pub installed: Map<nat, Set<(nat, nat)>>,
    pub released: Map<nat, Set<nat>>,
    pub switching: Map<nat, Set<nat>>,
    pub ran: Set<BatchRun>,
    pub misrun: bool,
    pub rolled_at: Map<nat, nat>,
    pub rolled_gens: Set<nat>,
    pub rolled_targets: Set<nat>,
    pub commit_decided: bool,
    // Convergence pages / requests / replicas (`Convergence.tla`, C3 & E1-E4).
    pub replicas: Set<nat>,
    pub requests: Set<nat>,
    pub seed: Map<nat, nat>,
    pub pages: Map<(nat, nat), SpecPage>,
    pub reqs: Map<nat, SpecReq>,
    pub route: Map<nat, nat>,
    pub served_epoch: nat,
    pub role: Map<nat, nat>,
    pub misread: bool,
    pub late: bool,
}

/// Deterministic graph map transition (`ConvergenceInductive.tla` `GraphStep`).
pub open spec fn spec_graph_step(gm: Map<nat, nat>, j: StreamJob, buckets: Set<nat>) -> Map<nat, nat> {
    match j {
        StreamJob::Bucket { bucket, generation } => gm.insert(bucket, generation),
        StreamJob::Rollback { kept, .. } => Map::new(buckets, |_b: nat| kept),
        _ => gm,
    }
}

/// Deterministic graph map after taking the first `k` items of `s` (`ConvergenceInductive.tla` `GraphAt`).
pub open spec fn spec_graph_at(s: Seq<StreamJob>, k: nat, buckets: Set<nat>) -> Map<nat, nat>
    decreases k,
{
    if k == 0 || k > s.len() {
        Map::new(buckets, |_b: nat| 1nat)
    } else {
        spec_graph_step(spec_graph_at(s, (k - 1) as nat, buckets), s[k - 1], buckets)
    }
}

/// Generations released by the first `k` items of `s` (`ConvergenceInductive.tla` `ReleasedAt`).
pub open spec fn spec_released_at(s: Seq<StreamJob>, k: nat) -> Set<nat>
    decreases k,
{
    if k == 0 || k > s.len() {
        Set::empty()
    } else {
        let prev = spec_released_at(s, (k - 1) as nat);
        match s[k - 1] {
            StreamJob::Rollback { generation, .. } => prev.insert(generation),
            StreamJob::Release { generation } => prev.insert(generation),
            _ => prev,
        }
    }
}

/// Expected page content of a running request (`Convergence.tla` `Expected`).
pub open spec fn spec_expected_content(seed: Map<nat, nat>, r: SpecReq) -> PageContent {
    if r.keep {
        PageContent::Mixed
    } else {
        PageContent::EpochContent { seed: seed[r.epoch] }
    }
}

/// Whether update `n` ended in terminal stage `stage` (`Updater.tla` `UpdateEnded`).
pub open spec fn spec_update_ended(d: SpecUpdater, n: nat, stage: Stage) -> bool {
    exists|k: int| 0 <= k < d.ended.len() && (#[trigger] d.ended[k]).0 as nat == n && d.ended[k].1 == stage
}

/// Whether update `n` failed (`Updater.tla` `UpdateFailed`).
pub open spec fn spec_update_failed(d: SpecUpdater, n: nat) -> bool {
    spec_update_ended(d, n, Stage::RolledBack) || spec_update_ended(d, n, Stage::Abandoned)
}

/// Whether update `n` is currently in flight (`Updater.tla` `InFlight`).
pub open spec fn spec_in_flight(d: SpecUpdater, n: nat) -> bool {
    match d.active {
        Some(u) => u.number as nat == n,
        None => false,
    }
}

/// Whether a commit has been decided (`ConvergenceSafety.tla` `CommitDecided`).
pub open spec fn spec_commit_decided(s: SpecState) -> bool {
    ||| s.commit_decided
    ||| (match s.daemon.active { Some(u) => u.stage == Stage::Committed, None => false })
    ||| (exists|k: int| 0 <= k < s.daemon.ended.len() && (#[trigger] s.daemon.ended[k]).1 == Stage::Committed)
}

} // verus!
