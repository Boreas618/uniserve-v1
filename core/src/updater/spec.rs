//! Abstract TLA+ specification (`Updater.tla`, `Convergence.tla`, `Revisions.tla`)
//! and unbounded Verus inductive safety proofs (C1–C3, E1–E4).

use vstd::prelude::*;

use super::types::*;

verus! {

// =============================================================================
// Abstract TLA+ specification types & predicates (Updater.tla / Convergence.tla / Revisions.tla)
// =============================================================================

/// Pure abstract epoch record (`Updater.tla` `recs[e]`).
pub ghost struct SpecEpochRecord {
    pub status: EpochStatus,
    pub modules: Seq<char>,
    pub previous: Option<Seq<char>>,
    pub generation: Option<u64>,
}

/// Abstract continuation kind pending synchronous node RPC replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecContinuation {
    None,
    CopySources,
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
    pub rollback_asked: bool,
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
    pub previous_stopped: bool,
    pub previous_exited: Set<usize>,
    pub weights_kept: Set<usize>,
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
    pub retire: Set<u64>,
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
                &&& forall|x: usize| #[trigger] u.weights_kept.contains(x) ==> x < u.nodes_len
                &&& forall|x: usize| #[trigger] u.relaunch_due.contains(x) ==> x < u.nodes_len
                &&& d.records.contains_key(u.target_epoch)
                &&& ((!u.stage.spec_ended() && u.stage != Stage::Preparing) ==> u.targets_len > 0)
            })
            &&& match d.continuation {
                SpecContinuation::None => true,
                SpecContinuation::CopySources => !u.is_epoch && !u.recovery && !u.back && (u.stage == Stage::Preparing || u.stage == Stage::Abandoned),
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

/// Concrete updater transition for `Input::Events`: obeys monotone stage progression and
/// terminal settlement constraints (`spec_stage_advances` / `spec_stage_can_settle`).
pub open spec fn spec_updater_events(pre: SpecUpdater, post: SpecUpdater) -> bool {
    spec_updater_same_or_settled(pre, post)
}

/// Concrete updater transition for `Input::RoomMade`: no-op outside `Preparing`; in `Preparing`,
/// either leaves `SpecUpdater` unchanged (room granted) or abandons (`spec_updater_abandon`).
pub open spec fn spec_updater_room_made(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& match pre.active {
        Some(u) if u.stage == Stage::Preparing && !u.back => {
            ||| post == pre
            ||| spec_updater_abandon(pre, post)
        }
        _ => post == pre,
    }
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
        None => post == pre,
        Some(u) => {
            ||| post == pre
            ||| match pre.continuation {
                SpecContinuation::None => post == pre,
                // A program effect's end moves the update on as an engine's event does.
                SpecContinuation::Programs => post == pre,
                // A recovery's effects end through `spec_updater_recovery_done`.
                SpecContinuation::Restarts | SpecContinuation::Publications => post == pre,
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
            &&& post.records[epoch].status == EpochStatus::Preparing
        }
        ||| {
            &&& post.active.is_none()
            &&& post.continuation == SpecContinuation::None
            &&& post.ended == spec_ended_append(pre.ended, (number, Stage::Abandoned))
            &&& post.records[epoch].status == EpochStatus::Released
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
                &&& post.records[epoch].status == EpochStatus::Serving
            }
            ||| {
                &&& pre.continuation == SpecContinuation::Restarts
                &&& post.active.is_none()
                &&& !post.trial_observing
                &&& post.continuation == SpecContinuation::None
                &&& post.records.contains_key(epoch)
                &&& ((post.ended == spec_ended_append(pre.ended, (u.number, Stage::Committed))
                        && post.records[epoch].status == EpochStatus::Serving)
                    || (post.ended == spec_ended_append(pre.ended, (u.number, Stage::Abandoned))
                        && post.records[epoch].status == EpochStatus::Released))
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

/// Abstract updater transition for `Adopt`: the epoch records and unavailable marks a
/// deployment carries over join the recorded ones; nothing about an update changes.
pub open spec fn spec_updater_adopt(pre: SpecUpdater, post: SpecUpdater) -> bool {
    &&& spec_updater_inv(post)
    &&& post.active == pre.active
    &&& post.continuation == pre.continuation
    &&& post.trial_observing == pre.trial_observing
    &&& post.retire == pre.retire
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
        ||| spec_updater_room_made(pre, post)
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
                &&& post.ended == pre.ended
            }
            Stage::Switching if !u.back => {
                &&& post.active == Some(SpecActiveUpdate { commit_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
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
                &&& post.active == Some(SpecActiveUpdate { rollback_asked: true, ..u })
                &&& post.continuation == pre.continuation
                &&& post.trial_observing == pre.trial_observing
                &&& post.records == pre.records
                &&& post.unavailable == pre.unavailable
                &&& post.retire == pre.retire
                &&& post.ended == pre.ended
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
    Policy { generation: nat },
    Bucket { bucket: nat, generation: nat },
    Whole { generation: nat },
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
    pub was: nat,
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

// -----------------------------------------------------------------------------
// Safety properties (C1, C2, C3, E1-E4 from ConvergenceSafety.tla & RevisionsSafety.tla)
// -----------------------------------------------------------------------------

/// C1a (`RevisionsSafety.tla` `CurrentConverged`): `current` names a stored, converged revision.
pub open spec fn spec_current_converged(s: SpecState) -> bool {
    s.cur != 0 ==> (s.revs.contains_key(s.cur) && s.revs[s.cur] == RevResult::Converged)
}

/// C1b (`RevisionsSafety.tla` `CurrentCommitted`): `current`'s update neither rolled back nor was abandoned.
pub open spec fn spec_current_committed(s: SpecState) -> bool {
    s.cur != 0 ==> !spec_update_failed(s.daemon, s.cur)
}

/// C1c (`RevisionsSafety.tla` `ServesCurrent`): while the leader runs, the deployment serves `current`.
pub open spec fn spec_serves_current(s: SpecState) -> bool {
    s.leader ==> s.serves == s.cur
}

/// C2a (`ConvergenceSafety.tla` `OneGeneration`): one batch runs one generation's graphs on every rank.
pub open spec fn spec_one_generation(s: SpecState) -> bool {
    forall|x: BatchRun, y: BatchRun|
        #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
            && x.world == y.world && x.index == y.index
            ==> x.generation == y.generation
}

/// C2b (`ConvergenceSafety.tla` `HeldGraphs`): every batch runs on graphs the rank holds (installed, unreleased).
pub open spec fn spec_held_graphs(s: SpecState) -> bool {
    !s.misrun
}

/// C2c (`ConvergenceSafety.tla` `NoNewAfterRollback`): no batch runs a rolled-back generation and no
/// request computes on a rolled-back target.
pub open spec fn spec_no_new_after_rollback(s: SpecState) -> bool {
    &&& !s.late
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.stream.contains_key(x.world)
        &&& forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
            StreamJob::Rollback { generation, .. } => generation != x.generation,
            _ => true,
        }
        &&& (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
            ==> !s.rolled_gens.contains(x.generation))
    }
}

/// C2d (`ConvergenceSafety.tla` `ReleasedAfterCommit`): earlier graphs are released only after a commit
/// (or a rollback of that generation).
pub open spec fn spec_released_after_commit(s: SpecState) -> bool {
    forall|r: nat, g: nat|
        s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g) ==> {
            let w = s.head_of[r];
            ||| (s.stream.contains_key(w) && exists|j: int|
                    0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                        StreamJob::Rollback { generation, .. } => generation == g,
                        _ => false,
                    })
            ||| spec_commit_decided(s)
        }
}

/// C3a (`ConvergenceSafety.tla` `Faithful`): every block a request reads holds what its key names.
pub open spec fn spec_faithful(s: SpecState) -> bool {
    !s.misread
}

/// C3b (`ConvergenceSafety.tla` `Holding`): every request under way holds its page in its epoch's storage.
pub open spec fn spec_holding(s: SpecState) -> bool {
    forall|q: nat|
        s.requests.contains(q) && s.reqs.contains_key(q) && #[trigger] s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
        }
}

/// E1 (`ConvergenceSafety.tla` `RoleOnly`): a role switch changes the role alone.
pub open spec fn spec_role_only(pre: SpecState, post: SpecState) -> bool {
    post.role != pre.role ==> (
        post.pages == pre.pages
        && post.reqs == pre.reqs
        && post.route == pre.route
    )
}

/// E2 (`ConvergenceSafety.tla` `SwitchMovesNoBlock`): a replica's switch to another epoch moves no block.
pub open spec fn spec_switch_moves_no_block(pre: SpecState, post: SpecState) -> bool {
    post.route != pre.route ==> post.pages == pre.pages
}

/// E3 (`ConvergenceSafety.tla` `KeptEpoch`): a request under way keeps the epoch it was routed to.
pub open spec fn spec_kept_epoch(pre: SpecState, post: SpecState) -> bool {
    forall|q: nat|
        pre.requests.contains(q) && pre.reqs.contains_key(q) && post.reqs.contains_key(q)
            && #[trigger] pre.reqs[q].st == ReqState::Running
            && post.reqs[q].st == ReqState::Running
            ==> post.reqs[q].epoch == pre.reqs[q].epoch
}

/// E4 (`ConvergenceSafety.tla` `OneAtATime`): replicas switch one at a time.
pub open spec fn spec_one_at_a_time(pre: SpecState, post: SpecState) -> bool {
    forall|r1: nat, r2: nat|
        pre.replicas.contains(r1) && pre.replicas.contains(r2)
            && pre.route.contains_key(r1) && post.route.contains_key(r1)
            && pre.route.contains_key(r2) && post.route.contains_key(r2)
            && #[trigger] post.route[r1] != pre.route[r1]
            && #[trigger] post.route[r2] != pre.route[r2]
            ==> r1 == r2
}

// -----------------------------------------------------------------------------
// Initial state & Inductive Invariant (`spec_init`, `spec_inv`)
// -----------------------------------------------------------------------------

/// Initial specification state (`Updater.tla` + `Convergence.tla` + `Revisions.tla` `Init`).
pub open spec fn spec_init(s: SpecState) -> bool {
    &&& s.daemon == spec_updater_init()
    &&& s.revs == Map::<nat, RevResult>::empty()
    &&& s.cur == 0
    &&& s.serves == 0
    &&& s.leader
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l) && s.eng_gst[l] == GenState::Steady
        &&& s.eng_gen.contains_key(l) && s.eng_gen[l] == 1
        &&& s.eng_next.contains_key(l) && s.eng_next[l] == 0
        &&& s.eng_numbered.contains_key(l) && s.eng_numbered[l] == 1
        &&& s.pos.contains_key(l) && s.pos[l] == 0
        &&& s.graph.contains_key(l) && s.graph[l] == Map::new(s.buckets, |_b: nat| 1nat)
        &&& s.installed.contains_key(l)
            && (forall|b: nat| #[trigger] s.buckets.contains(b) ==> s.installed[l].contains((b, 1nat)))
        &&& s.released.contains_key(l) && s.released[l] == Set::<nat>::empty()
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> {
        &&& s.stream.contains_key(w) && s.stream[w] == Seq::<StreamJob>::empty()
        &&& s.switching.contains_key(w) && s.switching[w] == Set::<nat>::empty()
        &&& s.rolled_at.contains_key(w) && s.rolled_at[w] == 0
    }
    &&& s.ran == Set::<BatchRun>::empty()
    &&& !s.misrun
    &&& s.rolled_gens == Set::<nat>::empty()
    &&& s.rolled_targets == Set::<nat>::empty()
    &&& !s.commit_decided
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        &&& s.pages[hk].holder.is_none()
        &&& (s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key)
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& s.reqs[q].st == ReqState::Idle
    }
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
    &&& !s.misread
    &&& !s.late
}

/// World-level stream invariant (`ConvergenceInductive.tla` `WorldStreamInv`).
pub open spec fn spec_world_stream_inv(s: SpecState, w: nat) -> bool {
    let st = s.stream[w];
    let len = st.len();
    &&& s.stream.contains_key(w)
    &&& s.switching.contains_key(w)
    &&& s.rolled_at.contains_key(w) && s.rolled_at[w] <= len
    &&& s.eng_gen[w] >= 1 && s.eng_gen[w] <= s.eng_numbered[w]
    &&& (forall|i: int| 0 <= i < len ==> match #[trigger] st[i] {
        StreamJob::Bucket { bucket, generation } =>
            s.buckets.contains(bucket)
            && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((bucket, generation)),
        StreamJob::Rollback { kept, .. } =>
            forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
                ==> s.installed[r].contains((b, kept)),
        StreamJob::Batch { bucket } => s.buckets.contains(bucket),
        StreamJob::Release { .. } => spec_commit_decided(s),
        _ => true,
    })
    &&& (forall|r: nat, b: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w && #[trigger] s.buckets.contains(b)
        ==> s.installed[r].contains((b, s.eng_gen[w])))
    &&& (s.eng_gst[w] == GenState::Steady ==> {
        &&& s.eng_next[w] == 0
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& ((s.eng_gst[w] == GenState::Preparing || s.eng_gst[w] == GenState::Prepared) ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_gen[w]
    })
    &&& (s.eng_gst[w] == GenState::Switching ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==>
            spec_graph_at(st, len, s.buckets)[b] == if s.switching[w].contains(b) { s.eng_next[w] } else { s.eng_gen[w] }
        &&& forall|b: nat, r: nat|
            #[trigger] s.buckets.contains(b) && s.switching[w].contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& (s.eng_gst[w] == GenState::Trial ==> {
        &&& s.eng_next[w] == s.eng_numbered[w]
        &&& s.eng_gen[w] < s.eng_next[w]
        &&& forall|b: nat| #[trigger] s.buckets.contains(b) ==> spec_graph_at(st, len, s.buckets)[b] == s.eng_next[w]
        &&& forall|b: nat, r: nat| #[trigger] s.buckets.contains(b) && #[trigger] s.launches.contains(r) && s.head_of[r] == w
            ==> s.installed[r].contains((b, s.eng_next[w]))
    })
    &&& !spec_released_at(st, len).contains(s.eng_gen[w])
    &&& (s.eng_gst[w] != GenState::Steady ==>
        forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x < s.eng_next[w])
    &&& (forall|x: nat| #[trigger] spec_released_at(st, len).contains(x) ==> x <= s.eng_numbered[w])
    &&& (forall|k: nat, b: nat|
        #![trigger spec_graph_at(st, k, s.buckets)[b]]
        k <= len && s.buckets.contains(b) ==> {
            let g = spec_graph_at(st, k, s.buckets)[b];
            &&& !spec_released_at(st, k).contains(g)
            &&& forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                ==> s.installed[r].contains((b, g))
        })
    &&& (s.rolled_at[w] != 0 ==> {
        &&& forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            s.rolled_at[w] <= k <= len && s.buckets.contains(b)
                ==> !s.rolled_gens.contains(spec_graph_at(st, k, s.buckets)[b])
        &&& forall|x: nat| #[trigger] s.rolled_gens.contains(x) ==> x <= s.eng_numbered[w]
        &&& !s.rolled_gens.contains(s.eng_gen[w])
        &&& (s.eng_gst[w] != GenState::Steady ==> !s.rolled_gens.contains(s.eng_next[w]))
    })
}

/// Complete inductive invariant `spec_inv` (`RevisionsInductive` + `ConvergenceInductive` + `Updater.tla`).
pub open spec fn spec_inv(s: SpecState) -> bool {
    // 1. Daemon updater invariant & revision freshness.
    &&& spec_updater_inv(s.daemon)
    &&& spec_current_converged(s)
    &&& spec_current_committed(s)
    &&& spec_serves_current(s)
    &&& (s.cur != 0 ==> match s.daemon.active {
        Some(u) => u.number as nat != s.cur,
        None => true,
    })
    &&& (spec_commit_decided(s) ==> s.commit_decided)
    // 2. Topology & engine well-formedness.
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> s.launches.contains(w) && s.head_of.contains_key(w) && s.head_of[w] == w
    &&& forall|l: nat| #[trigger] s.launches.contains(l) ==> {
        &&& s.head_of.contains_key(l) && s.worlds.contains(s.head_of[l])
        &&& s.host_of.contains_key(l)
        &&& s.epoch_of.contains_key(l) && s.seed.contains_key(s.epoch_of[l])
        &&& s.replica_of.contains_key(l) && s.replicas.contains(s.replica_of[l])
        &&& s.eng_life.contains_key(l)
        &&& s.eng_gst.contains_key(l)
        &&& s.eng_gen.contains_key(l)
        &&& s.eng_next.contains_key(l)
        &&& s.eng_numbered.contains_key(l)
        &&& s.pos.contains_key(l) && s.pos[l] <= s.stream[s.head_of[l]].len()
        &&& s.graph.contains_key(l) && s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        &&& s.installed.contains_key(l)
        &&& s.released.contains_key(l) && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    }
    &&& forall|w: nat| #[trigger] s.worlds.contains(w) ==> spec_world_stream_inv(s, w)
    &&& !s.misrun
    &&& forall|x: BatchRun| #[trigger] s.ran.contains(x) ==> {
        &&& s.worlds.contains(x.world)
        &&& x.index < s.stream[x.world].len()
        &&& match s.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } => {
                &&& s.buckets.contains(bucket)
                &&& x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]
            }
            _ => false,
        }
    }
    // 3. Rolled-back targets are dead; no late compute.
    &&& !s.late
    &&& forall|l: nat| #[trigger] s.rolled_targets.contains(l) ==> s.launches.contains(l) && s.eng_life[l].dead()
    // 4. Page & request invariants (C3).
    &&& !s.misread
    &&& forall|hk: (nat, nat)| #[trigger] s.pages.contains_key(hk) ==> {
        s.pages[hk].key != PageContent::None ==> s.pages[hk].content == s.pages[hk].key
    }
    &&& forall|q: nat| #[trigger] s.requests.contains(q) ==> {
        &&& s.reqs.contains_key(q)
        &&& (s.reqs[q].st == ReqState::Running ==> {
            let r = s.reqs[q];
            &&& s.launches.contains(r.engine)
            &&& r.host == s.host_of[r.engine]
            &&& r.epoch == s.epoch_of[r.engine]
            &&& s.seed.contains_key(r.epoch)
            &&& (s.eng_life[r.engine] == EngLife::Serving || s.eng_life[r.engine] == EngLife::Draining)
            &&& s.pages.contains_key((r.host, r.page))
            &&& s.pages[(r.host, r.page)].owners.contains(r.epoch)
            &&& s.pages[(r.host, r.page)].holder == Some(q)
            &&& s.pages[(r.host, r.page)].content == spec_expected_content(s.seed, r)
        })
    }
    // 5. Replicas well-formed.
    &&& forall|r: nat| #[trigger] s.replicas.contains(r) ==> {
        &&& s.route.contains_key(r) && s.seed.contains_key(s.route[r])
        &&& s.role.contains_key(r)
    }
}

/// Frame predicate: all non-daemon fields of `SpecState` remain unchanged.
pub open spec fn spec_env_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: all convergence environment fields unchanged (used by revision actions).
pub open spec fn spec_convergence_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.eng_life == pre.eng_life
    &&& post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen
    &&& post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered
    &&& post.stream == pre.stream
    &&& post.pos == pre.pos
    &&& post.graph == pre.graph
    &&& post.installed == pre.installed
    &&& post.released == pre.released
    &&& post.switching == pre.switching
    &&& post.ran == pre.ran
    &&& post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at
    &&& post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.commit_decided == pre.commit_decided
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.pages == pre.pages
    &&& post.reqs == pre.reqs
    &&& post.route == pre.route
    &&& post.served_epoch == pre.served_epoch
    &&& post.role == pre.role
    &&& post.misread == pre.misread
    &&& post.late == pre.late
}

/// Frame predicate: revision + daemon + topology unchanged (used by environment steps).
pub open spec fn spec_daemon_and_revs_unchanged(pre: SpecState, post: SpecState) -> bool {
    &&& post.daemon == pre.daemon
    &&& post.revs == pre.revs
    &&& post.cur == pre.cur
    &&& post.serves == pre.serves
    &&& post.leader == pre.leader
    &&& post.worlds == pre.worlds
    &&& post.launches == pre.launches
    &&& post.buckets == pre.buckets
    &&& post.head_of == pre.head_of
    &&& post.host_of == pre.host_of
    &&& post.epoch_of == pre.epoch_of
    &&& post.replica_of == pre.replica_of
    &&& post.replicas == pre.replicas
    &&& post.requests == pre.requests
    &&& post.seed == pre.seed
    &&& post.commit_decided == pre.commit_decided
}

// -----------------------------------------------------------------------------
// 1-to-1 TLA+ Action spec fns matching Updater.tla & Revisions.tla
// -----------------------------------------------------------------------------

/// 1. Start a generation update (`Updater.tla` `ApplyUpdate` / `Start` for `"generation"`).
pub open spec fn spec_start_generation(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_generation(pre.daemon, post.daemon, number)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2. Start an epoch update (`Updater.tla` `ApplyUpdate` / `PrepareEpoch` for `"epoch"`).
pub open spec fn spec_start_epoch(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64, target_epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_epoch(pre.daemon, post.daemon, number, target_epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2b. Start a recovery (`Updater.tla` `ApplyUpdate` for the `"recovery"` form).
pub open spec fn spec_start_recovery(pre: SpecState, post: SpecState) -> bool {
    exists|number: u64, epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_recovery(pre.daemon, post.daemon, number, epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    }
}

/// 2c. A recovery's start or publication ends (`Updater.tla` `Done` while recovering).
pub open spec fn spec_recovery_step(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_recovering(pre.daemon)
    &&& spec_updater_recovery_done(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 3. Advance preparation acknowledgements / target spawning / claiming (`Updater.tla` `Preparing`).
pub open spec fn spec_prepare(pre: SpecState, post: SpecState) -> bool {
    &&& pre.daemon.active.is_some()
    &&& pre.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.is_some()
    &&& post.daemon.active.unwrap().stage == Stage::Preparing
    &&& post.daemon.active.unwrap().number == pre.daemon.active.unwrap().number
    &&& post.daemon.active.unwrap().is_epoch == pre.daemon.active.unwrap().is_epoch
    &&& !post.daemon.active.unwrap().back
    &&& post.daemon.ended == pre.daemon.ended
    &&& spec_updater_inv(post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// Whether `d` currently shows a committed update (active in `Committed` or recorded in `ended`).
pub open spec fn spec_daemon_has_committed(d: SpecUpdater) -> bool {
    ||| (match d.active { Some(u) => u.stage == Stage::Committed, None => false })
    ||| (exists|k: int| 0 <= k < d.ended.len() && (#[trigger] d.ended[k]).1 == Stage::Committed)
}

/// 4. Switch from `Preparing` to `Switching(back=false)` or from `Switching(back=false)` to `Trial`
/// (`Updater.tla` `Switch` & `ProgressSwitch`).
pub open spec fn spec_switch(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_switch(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 4b. Adopt the epoch records and unavailable marks a deployment carries over (`Updater.tla`
/// `Adopt`).
pub open spec fn spec_adopt(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_adopt(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 5. Arm trial threshold observation (`Updater.tla` `begin_trial`).
pub open spec fn spec_begin_trial(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_begin_trial(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == pre.commit_decided
}

/// 5b. Change the step options of the update in flight (`Updater.tla` `SteerUpdate`).
pub open spec fn spec_steer(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_steer(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 6. Commit an active update (`Updater.tla` `CommitUpdate` / `Committed` / `Settle`).
pub open spec fn spec_commit(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_commit(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 7. Roll back an active update (`Updater.tla` `RollbackUpdate` / `RollBack` / `ProgressRollback`).
pub open spec fn spec_rollback(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_rollback(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 8. Abandon an update before serving (`Updater.tla` `Abandon`).
pub open spec fn spec_abandon(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_abandon(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 9. Threshold crossed during trial (`Updater.tla` `threshold`).
pub open spec fn spec_threshold(pre: SpecState, post: SpecState) -> bool {
    exists|update: u64| {
        &&& spec_updater_threshold(pre.daemon, post.daemon, update)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
    }
}

/// 10. Engine event wake / room reply / relaunch (`Updater.tla` `AdvanceUpdater`, `Relaunched`, `RoomMade`).
pub open spec fn spec_engine_event(pre: SpecState, post: SpecState) -> bool {
    &&& (spec_updater_events(pre.daemon, post.daemon)
        || spec_updater_room_made(pre.daemon, post.daemon)
        || spec_updater_relaunched(pre.daemon, post.daemon))
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 11. Node synchronous RPC reply (`CopySource` / `Spawn` / `Claim` / `KeepWeights` continuation).
pub open spec fn spec_node_reply(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_effect_reply(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 12. Monotonic clock tick auto-committing an expired trial (`Updater::take(Input::Tick)`).
pub open spec fn spec_tick(pre: SpecState, post: SpecState) -> bool {
    &&& spec_updater_tick(pre.daemon, post.daemon)
    &&& spec_env_unchanged(pre, post)
    &&& post.commit_decided == (pre.commit_decided || spec_daemon_has_committed(post.daemon))
}

/// 13. Write a new converging revision on disk (`Revisions.tla` `Begin`).
pub open spec fn spec_rev_begin(pre: SpecState, post: SpecState) -> bool {
    exists|next_rev: nat| {
        &&& pre.leader
        &&& next_rev > pre.cur
        &&& !pre.revs.contains_key(next_rev)
        &&& forall|m: nat| pre.revs.contains_key(m) ==> m < next_rev && pre.revs[m] != RevResult::Converging
        &&& post.revs == pre.revs.insert(next_rev, RevResult::Converging)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 14. Converge a revision (`Revisions.tla` `Converge`, `Updater.tla` `ConvergeAllowed` + `Prune`).
pub open spec fn spec_rev_converge(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, pruned: Set<nat>| {
        &&& pre.leader
        &&& n != 0
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        &&& !spec_in_flight(pre.daemon, n)
        &&& !spec_update_failed(pre.daemon, n)
        &&& !pruned.contains(n)
        &&& (forall|m: nat| pruned.contains(m) ==> pre.revs.contains_key(m) && pre.revs[m] != RevResult::Converging)
        &&& post.revs == pre.revs.insert(n, RevResult::Converged).remove_keys(pruned)
        &&& post.cur == n
        &&& post.serves == n
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 15. End a converging revision without promoting `current` (`Revisions.tla` `End`).
pub open spec fn spec_rev_end(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat, outcome: RevResult| {
        &&& pre.leader
        &&& (outcome == RevResult::RolledBack || outcome == RevResult::Abandoned)
        &&& pre.revs.contains_key(n)
        &&& pre.revs[n] == RevResult::Converging
        // A change waits while another committed update is in flight (`EndAllowed`).
        &&& match pre.daemon.active {
            Some(u) => !(u.number as nat != n && u.stage == Stage::Committed),
            None => true,
        }
        &&& post.revs == pre.revs.insert(n, outcome)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 16. Prune a stored revision that is neither `current` nor converging (`Revisions.tla` `Discard`).
pub open spec fn spec_rev_discard(pre: SpecState, post: SpecState) -> bool {
    exists|n: nat| {
        &&& pre.revs.contains_key(n)
        &&& n != pre.cur
        &&& pre.revs[n] != RevResult::Converging
        &&& post.revs == pre.revs.remove(n)
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& post.leader == pre.leader
        &&& spec_convergence_unchanged(pre, post)
    }
}

/// 17. Leader crash or restart from stored `current` (`Revisions.tla` `Crash` / `Restart`).
pub open spec fn spec_rev_restart(pre: SpecState, post: SpecState) -> bool {
    ||| {
        // Crash: leader stops running.
        &&& pre.leader
        &&& !post.leader
        &&& post.revs == pre.revs
        &&& post.cur == pre.cur
        &&& post.serves == pre.serves
        &&& spec_convergence_unchanged(pre, post)
    }
    ||| {
        // Restart: abandon converging revisions and start from `current`.
        &&& !pre.leader
        &&& post.leader
        &&& post.revs == Map::new(
            pre.revs.dom(),
            |n: nat| if pre.revs[n] == RevResult::Converging { RevResult::Abandoned } else { pre.revs[n] },
        )
        &&& post.cur == pre.cur
        &&& post.serves == pre.cur
        &&& spec_convergence_unchanged(pre, post)
    }
}

// -----------------------------------------------------------------------------
// Convergence environment & data-plane steps (`Convergence.tla` for C2, C3, E1-E4)
// -----------------------------------------------------------------------------

/// A rank captures a bucket graph (`Convergence.tla` `Install`).
pub open spec fn spec_env_install(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, b: nat, g: nat| {
        &&& pre.launches.contains(r)
        &&& pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World begins preparing or enters switching (`Convergence.tla` `Receive` Prepare/Switch).
pub open spec fn spec_env_world_gen_phase(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& {
            ||| {
                // Prepare the generation the daemon numbered: one past every generation the
                // world numbered, which the engine refuses otherwise.
                &&& pre.eng_gst[w] == GenState::Steady
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                &&& exists|g: nat| #![trigger pre.eng_numbered.insert(w, g)]
                        g > pre.eng_numbered[w]
                        && post.eng_next == pre.eng_next.insert(w, g)
                        && post.eng_numbered == pre.eng_numbered.insert(w, g)
                &&& post.switching == pre.switching
            }
            ||| {
                // Begin bucket-by-bucket switch.
                &&& pre.eng_gst[w] == GenState::Prepared
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching.insert(w, Set::empty())
            }
            ||| {
                // End switch once all buckets switched.
                &&& pre.eng_gst[w] == GenState::Switching
                &&& pre.switching[w] == pre.buckets
                &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                &&& post.eng_next == pre.eng_next
                &&& post.eng_numbered == pre.eng_numbered
                &&& post.switching == pre.switching
            }
        }
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.stream == pre.stream && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World switches bucket `b` once every rank installed `(b, next)` (`Convergence.tla` `SwitchBucket`).
pub open spec fn spec_env_switch_bucket(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat|
        #![trigger pre.worlds.contains(w), pre.buckets.contains(b)]
    {
        let g = pre.eng_next[w];
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& pre.eng_gst[w] == GenState::Switching
        &&& !pre.switching[w].contains(b)
        &&& forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
            ==> pre.installed[r].contains((b, g))
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: g }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World commits after `CommitDecided` (`Convergence.tla` `Receive` Commit).
pub open spec fn spec_env_commit_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& pre.eng_gst[w] == GenState::Trial
        &&& spec_commit_decided(pre)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
        &&& post.eng_life == pre.eng_life && post.eng_numbered == pre.eng_numbered
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// World rolls back a generation (`Convergence.tla` `Receive` Rollback / `GoesBack`).
pub open spec fn spec_env_rollback_world(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat| {
        &&& pre.worlds.contains(w)
        &&& (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        &&& post.eng_next == pre.eng_next.insert(w, 0)
        &&& post.stream == pre.stream.insert(
            w,
            pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
        )
        &&& post.eng_life == pre.eng_life && post.eng_gen == pre.eng_gen
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Scheduler appends a batch to its world stream (`Convergence.tla` `Batch`).
pub open spec fn spec_env_batch(pre: SpecState, post: SpecState) -> bool {
    exists|w: nat, b: nat| {
        &&& pre.worlds.contains(w) && pre.buckets.contains(b)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.pos == pre.pos
        &&& post.graph == pre.graph && post.installed == pre.installed
        &&& post.released == pre.released && post.switching == pre.switching
        &&& post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Rank `r` executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run_rank(pre: SpecState, post: SpecState, r: nat) -> bool {
    let w = pre.head_of[r];
    let i = pre.pos[r];
    let j = pre.stream[w][i as int];
    &&& pre.launches.contains(r)
    &&& i < pre.stream[w].len()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.pos == pre.pos.insert(r, i + 1)
    &&& match j {
        StreamJob::Batch { bucket } => {
            let g = pre.graph[r][bucket];
            &&& post.ran == pre.ran.insert(BatchRun { world: w, index: i, rank: r, generation: g })
            &&& post.misrun == (pre.misrun || !pre.installed[r].contains((bucket, g)) || pre.released[r].contains(g))
            &&& post.graph == pre.graph
            &&& post.released == pre.released
        }
        StreamJob::Bucket { bucket, generation } => {
            &&& post.graph == pre.graph.insert(r, pre.graph[r].insert(bucket, generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.released == pre.released
        }
        StreamJob::Rollback { generation, kept } => {
            &&& post.graph == pre.graph.insert(r, Map::new(pre.buckets, |_b: nat| kept))
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun
        }
        StreamJob::Release { generation } => {
            &&& post.released == pre.released.insert(r, pre.released[r].insert(generation))
            &&& post.ran == pre.ran && post.misrun == pre.misrun && post.graph == pre.graph
        }
        _ => {
            &&& post.ran == pre.ran && post.misrun == pre.misrun
            &&& post.graph == pre.graph && post.released == pre.released
        }
    }
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.installed == pre.installed && post.switching == pre.switching
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets && post.pages == pre.pages
    &&& post.reqs == pre.reqs && post.route == pre.route
    &&& post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Rank executes the next job/batch in its world's stream (`Convergence.tla` `Run`).
pub open spec fn spec_env_run(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat| #[trigger] pre.launches.contains(r) && spec_env_run_rank(pre, post, r)
}

pub open spec fn spec_env_arrive_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    r: nat,
    l: nat,
    k: nat,
    keep: bool,
) -> bool {
    let e = pre.route[r];
    let h = pre.host_of[l];
    let expected = if keep { PageContent::Mixed } else { PageContent::EpochContent { seed: pre.seed[e] } };
    &&& pre.requests.contains(q) && pre.replicas.contains(r) && pre.launches.contains(l)
    &&& (pre.reqs[q].st == ReqState::Idle || pre.reqs[q].st == ReqState::Migrating)
    &&& pre.replica_of[l] == r && pre.epoch_of[l] == e
    &&& pre.eng_life[l] == EngLife::Serving
    &&& pre.pages.contains_key((h, k))
    &&& pre.pages[(h, k)].owners.contains(e)
    &&& pre.pages[(h, k)].holder.is_none()
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.late == (pre.late || pre.rolled_targets.contains(l))
    &&& post.misread == pre.misread
    &&& post.pages == pre.pages.insert((h, k), SpecPage {
        owners: pre.pages[(h, k)].owners,
        holder: Some(q),
        content: expected,
        key: PageContent::None,
    })
    &&& post.reqs == pre.reqs.insert(q, SpecReq {
        st: ReqState::Running,
        replica: r,
        epoch: e,
        engine: l,
        host: h,
        page: k,
        keep,
        was: pre.reqs[q].epoch,
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
}

/// Request arrives on a serving engine of its replica's routed epoch (`Convergence.tla` `Arrive`).
pub open spec fn spec_env_arrive(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat, r: nat, l: nat, k: nat|
        #![trigger pre.requests.contains(q), pre.replicas.contains(r), pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
        spec_env_arrive_with(pre, post, q, r, l, k, true)
        || spec_env_arrive_with(pre, post, q, r, l, k, false)
}

/// Running request decodes, reading its held page (`Convergence.tla` `Decode`).
pub open spec fn spec_env_decode(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
    {
        let x = pre.reqs[q];
        &&& pre.requests.contains(q)
        &&& x.st == ReqState::Running
        &&& (pre.eng_life[x.engine] == EngLife::Serving || pre.eng_life[x.engine] == EngLife::Draining)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.misread == (
            pre.misread
            || pre.pages[(x.host, x.page)].content != spec_expected_content(pre.seed, x)
            || pre.pages[(x.host, x.page)].holder != Some(q)
        )
        &&& post.late == (pre.late || pre.rolled_targets.contains(x.engine))
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    }
}

pub open spec fn spec_env_finish_or_migrate_with(
    pre: SpecState,
    post: SpecState,
    q: nat,
    next_st: ReqState,
) -> bool {
    let x = pre.reqs[q];
    let new_key = if x.keep { PageContent::None } else { PageContent::EpochContent { seed: pre.seed[x.epoch] } };
    &&& pre.requests.contains(q)
    &&& x.st == ReqState::Running
    &&& (next_st == ReqState::Done || next_st == ReqState::Migrating)
    &&& spec_daemon_and_revs_unchanged(pre, post)
    &&& post.reqs == pre.reqs.insert(q, SpecReq { st: next_st, ..x })
    &&& post.pages == pre.pages.insert((x.host, x.page), SpecPage {
        holder: None,
        key: new_key,
        ..pre.pages[(x.host, x.page)]
    })
    &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
    &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
    &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
    &&& post.pos == pre.pos && post.graph == pre.graph
    &&& post.installed == pre.installed && post.released == pre.released
    &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
    &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
    &&& post.rolled_targets == pre.rolled_targets
    &&& post.route == pre.route && post.served_epoch == pre.served_epoch && post.role == pre.role
    &&& post.misread == pre.misread && post.late == pre.late
}

/// Running request finishes or migrates (`Convergence.tla` `Finish` / `Migrate`).
pub open spec fn spec_env_finish_or_migrate(pre: SpecState, post: SpecState) -> bool {
    exists|q: nat|
        #![trigger pre.requests.contains(q)]
        spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
        || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating)
}

/// Draining engine gives back an unheld page (`Convergence.tla` `GiveBack`).
pub open spec fn spec_env_give_back(pre: SpecState, post: SpecState) -> bool {
    exists|l: nat, k: nat|
        #![trigger pre.launches.contains(l), pre.pages.contains_key((pre.host_of[l], k))]
    {
        let h = pre.host_of[l];
        let e = pre.epoch_of[l];
        let pg = pre.pages[(h, k)];
        let new_owners = pg.owners.remove(e);
        let new_pg = if new_owners.is_empty() {
            SpecPage { owners: Set::empty(), holder: None, content: pg.content, key: PageContent::None }
        } else {
            SpecPage { owners: new_owners, ..pg }
        };
        &&& pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
        &&& pre.pages.contains_key((h, k))
        &&& pg.owners.contains(e) && pg.holder.is_none()
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.pages == pre.pages.insert((h, k), new_pg)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.reqs == pre.reqs && post.route == pre.route
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica follows the served epoch (`Convergence.tla` `Follow`; establishes E2, E3, E4).
pub open spec fn spec_env_follow(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, e: nat| {
        &&& pre.replicas.contains(r)
        &&& pre.seed.contains_key(e)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.route == pre.route.insert(r, e)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.served_epoch == pre.served_epoch && post.role == pre.role
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// One replica switches its role (`Convergence.tla` `RoleSwitch`; establishes E1).
pub open spec fn spec_env_role_switch(pre: SpecState, post: SpecState) -> bool {
    exists|r: nat, new_role: nat| {
        &&& pre.replicas.contains(r)
        &&& spec_daemon_and_revs_unchanged(pre, post)
        &&& post.role == pre.role.insert(r, new_role)
        &&& post.eng_life == pre.eng_life && post.eng_gst == pre.eng_gst
        &&& post.eng_gen == pre.eng_gen && post.eng_next == pre.eng_next
        &&& post.eng_numbered == pre.eng_numbered && post.stream == pre.stream
        &&& post.pos == pre.pos && post.graph == pre.graph
        &&& post.installed == pre.installed && post.released == pre.released
        &&& post.switching == pre.switching && post.ran == pre.ran && post.misrun == pre.misrun
        &&& post.rolled_at == pre.rolled_at && post.rolled_gens == pre.rolled_gens
        &&& post.rolled_targets == pre.rolled_targets
        &&& post.pages == pre.pages && post.reqs == pre.reqs
        &&& post.route == pre.route && post.served_epoch == pre.served_epoch
        &&& post.misread == pre.misread && post.late == pre.late
    }
}

/// Disjunction of all convergence environment steps.
pub open spec fn spec_env_step(pre: SpecState, post: SpecState) -> bool {
    ||| spec_env_install(pre, post)
    ||| spec_env_world_gen_phase(pre, post)
    ||| spec_env_switch_bucket(pre, post)
    ||| spec_env_commit_world(pre, post)
    ||| spec_env_rollback_world(pre, post)
    ||| spec_env_batch(pre, post)
    ||| spec_env_run(pre, post)
    ||| spec_env_arrive(pre, post)
    ||| spec_env_decode(pre, post)
    ||| spec_env_finish_or_migrate(pre, post)
    ||| spec_env_give_back(pre, post)
    ||| spec_env_follow(pre, post)
    ||| spec_env_role_switch(pre, post)
}

/// 18. Full next-state relation (`Updater.tla` + `Revisions.tla` + `Convergence.tla` `Next` + stutter).
pub open spec fn spec_next(pre: SpecState, post: SpecState) -> bool {
    ||| post == pre
    ||| spec_start_generation(pre, post)
    ||| spec_start_epoch(pre, post)
    ||| spec_start_recovery(pre, post)
    ||| spec_recovery_step(pre, post)
    ||| spec_adopt(pre, post)
    ||| spec_prepare(pre, post)
    ||| spec_switch(pre, post)
    ||| spec_begin_trial(pre, post)
    ||| spec_steer(pre, post)
    ||| spec_commit(pre, post)
    ||| spec_rollback(pre, post)
    ||| spec_abandon(pre, post)
    ||| spec_threshold(pre, post)
    ||| spec_engine_event(pre, post)
    ||| spec_node_reply(pre, post)
    ||| spec_tick(pre, post)
    ||| spec_rev_begin(pre, post)
    ||| spec_rev_converge(pre, post)
    ||| spec_rev_end(pre, post)
    ||| spec_rev_discard(pre, post)
    ||| spec_rev_restart(pre, post)
    ||| spec_env_step(pre, post)
}

// =============================================================================
// Inductive & Safety Proof Lemmas (small modular proofs for fast Z3)
// =============================================================================

pub(super) proof fn lemma_graph_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat, buckets: Set<nat>)
    requires
        k <= s.len(),
    ensures
        spec_graph_at(s.push(j), k, buckets) =~= spec_graph_at(s, k, buckets),
    decreases k,
{
    if k > 0 {
        lemma_graph_at_prefix(s, j, (k - 1) as nat, buckets);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

pub(super) proof fn lemma_released_at_prefix(s: Seq<StreamJob>, j: StreamJob, k: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s.push(j), k) =~= spec_released_at(s, k),
    decreases k,
{
    if k > 0 {
        lemma_released_at_prefix(s, j, (k - 1) as nat);
        assert(s.push(j)[k - 1] == s[k - 1]);
    }
}

pub(super) proof fn lemma_released_at_step(s: Seq<StreamJob>, k: nat)
    requires
        k < s.len(),
    ensures
        match s[k as int] {
            StreamJob::Rollback { generation, .. } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            StreamJob::Release { generation } => spec_released_at(s, k + 1) =~= spec_released_at(s, k).insert(generation),
            _ => spec_released_at(s, k + 1) =~= spec_released_at(s, k),
        },
{
}

pub(super) proof fn lemma_released_at_contains_iff(s: Seq<StreamJob>, k: nat, g: nat)
    requires
        k <= s.len(),
    ensures
        spec_released_at(s, k).contains(g) <==> exists|idx: int|
            0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            },
    decreases k,
{
    if k > 0 {
        lemma_released_at_contains_iff(s, (k - 1) as nat, g);
        if spec_released_at(s, k).contains(g) {
            if !spec_released_at(s, (k - 1) as nat).contains(g) {
                assert(0 <= (k - 1) < k);
            } else {
                let idx = choose|idx: int| 0 <= idx < (k - 1) && match #[trigger] s[idx] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    StreamJob::Release { generation } => generation == g,
                    _ => false,
                };
                assert(0 <= idx < k);
            }
        }
        if exists|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
            StreamJob::Rollback { generation, .. } => generation == g,
            StreamJob::Release { generation } => generation == g,
            _ => false,
        } {
            let idx = choose|idx: int| 0 <= idx < k && match #[trigger] s[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            if idx < k - 1 {
                assert(spec_released_at(s, (k - 1) as nat).contains(g));
            } else {
                assert(idx == k - 1);
            }
        }
    }
}

pub(super) proof fn lemma_ended_append_preserves_not_failed(
    ended: Seq<(u64, Stage)>,
    n: u64,
    st: Stage,
    cur: nat,
)
    requires
        n as nat != cur,
        !exists|k: int| 0 <= k < ended.len() && (#[trigger] ended[k]).0 as nat == cur
            && (ended[k].1 == Stage::RolledBack || ended[k].1 == Stage::Abandoned),
    ensures
        !exists|k: int| 0 <= k < spec_ended_append(ended, (n, st)).len()
            && (#[trigger] spec_ended_append(ended, (n, st))[k]).0 as nat == cur
            && (spec_ended_append(ended, (n, st))[k].1 == Stage::RolledBack
                || spec_ended_append(ended, (n, st))[k].1 == Stage::Abandoned),
{
    let app = spec_ended_append(ended, (n, st));
    if exists|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
        && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned)
    {
        let k = choose|k: int| 0 <= k < app.len() && (#[trigger] app[k]).0 as nat == cur
            && (app[k].1 == Stage::RolledBack || app[k].1 == Stage::Abandoned);
        if k == ended.len() {
            assert(app[k] == (n, st));
            assert(false);
        } else {
            assert(app[k] == ended[k]);
            assert(false);
        }
    }
}

/// Proof that `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: SpecState)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
    assert(spec_updater_inv(s.daemon));
    assert forall|w: nat| #[trigger] s.worlds.contains(w) implies spec_world_stream_inv(s, w) by {
        assert(s.launches.contains(w));
        let st = s.stream[w];
        assert(st.len() == 0);
        assert(spec_released_at(st, 0) == Set::<nat>::empty());
        assert forall|b: nat| #[trigger] s.buckets.contains(b) implies spec_graph_at(st, 0, s.buckets)[b] == s.eng_gen[w] by {
            assert(spec_graph_at(st, 0, s.buckets) == Map::new(s.buckets, |_b: nat| 1nat));
        };
        assert forall|k: nat, b: nat|
            #![trigger spec_graph_at(st, k, s.buckets)[b]]
            k <= 0 && s.buckets.contains(b) implies {
                let g = spec_graph_at(st, k, s.buckets)[b];
                !spec_released_at(st, k).contains(g)
                && forall|r: nat| #[trigger] s.launches.contains(r) && s.head_of[r] == w
                    ==> s.installed[r].contains((b, g))
            } by {
            assert(k == 0);
            assert(spec_graph_at(st, 0, s.buckets)[b] == 1nat);
        };
    };
    assert forall|l: nat| #[trigger] s.launches.contains(l) implies {
        s.graph[l] == spec_graph_at(s.stream[s.head_of[l]], s.pos[l], s.buckets)
        && s.released[l] == spec_released_at(s.stream[s.head_of[l]], s.pos[l])
    } by {
        let w = s.head_of[l];
        assert(s.pos[l] == 0);
        assert(s.graph[l] =~= spec_graph_at(s.stream[w], 0, s.buckets));
        assert(s.released[l] =~= spec_released_at(s.stream[w], 0));
    };
}

/// Helper lemma: any daemon-only step preserving `spec_updater_inv`, `active.number != cur`,
/// `CurrentCommitted`, and `commit_decided` latch preserves `spec_inv`.
pub(super) proof fn lemma_daemon_only_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_unchanged(pre, post),
        spec_updater_inv(post.daemon),
        pre.cur != 0 ==> match post.daemon.active {
            Some(u) => u.number as nat != pre.cur,
            None => true,
        },
        spec_current_committed(post),
        pre.commit_decided ==> post.commit_decided,
        spec_commit_decided(post) ==> post.commit_decided,
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        let st = post.stream[w];
        assert(st == pre.stream[w]);
        assert forall|i: int| 0 <= i < st.len() implies match #[trigger] st[i] {
            StreamJob::Bucket { bucket, generation } =>
                post.buckets.contains(bucket)
                && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w
                    ==> post.installed[r].contains((bucket, generation)),
            StreamJob::Rollback { kept, .. } =>
                forall|r: nat, b: nat| post.launches.contains(r) && post.head_of[r] == w && post.buckets.contains(b)
                    ==> post.installed[r].contains((b, kept)),
            StreamJob::Batch { bucket } => post.buckets.contains(bucket),
            StreamJob::Release { .. } => spec_commit_decided(post),
            _ => true,
        } by {
            match st[i] {
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(pre));
                    assert(pre.commit_decided);
                    assert(post.commit_decided);
                }
                _ => {}
            }
        };
    };
}

pub(super) proof fn lemma_step_daemon_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_generation(pre, post)
            || spec_adopt(pre, post)
            || spec_prepare(pre, post)
            || spec_switch(pre, post)
            || spec_begin_trial(pre, post)
            || spec_steer(pre, post)
            || spec_commit(pre, post)
            || spec_rollback(pre, post)
            || spec_abandon(pre, post)
            || spec_threshold(pre, post)
            || spec_engine_event(pre, post)
            || spec_node_reply(pre, post)
            || spec_tick(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    assert(pre.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != pre.cur,
        None => true,
    });
    assert(spec_current_committed(post)) by {
        if post.cur != 0 {
            if post.daemon.ended != pre.daemon.ended {
                let u = pre.daemon.active.unwrap();
                assert(u.number as nat != pre.cur);
                if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Committed)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Committed, pre.cur);
                } else if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::RolledBack)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::RolledBack, pre.cur);
                } else {
                    assert(post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Abandoned)));
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Abandoned, pre.cur);
                }
            }
        }
    };
    assert(pre.commit_decided ==> post.commit_decided);
    assert(spec_commit_decided(post) ==> post.commit_decided) by {
        if spec_commit_decided(post) && !post.commit_decided {
            if spec_start_generation(pre, post)
                || spec_adopt(pre, post)
                || spec_prepare(pre, post)
                || spec_begin_trial(pre, post)
            {
                assert(post.daemon.ended == pre.daemon.ended);
                assert(spec_commit_decided(pre));
                assert(pre.commit_decided);
            }
        }
    };
    lemma_daemon_only_preserves_inv(pre, post);
}

/// An epoch update's start changes the daemon alone: it preserves `spec_inv`, whether the update
/// prepares or, with no target launch, is abandoned at once.
pub(super) proof fn lemma_step_start_epoch(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_epoch(pre, post),
    ensures
        spec_inv(post),
{
    let (number, target_epoch) = choose|number: u64, target_epoch: u64| {
        &&& (pre.cur != 0 ==> number as nat != pre.cur)
        &&& spec_updater_start_epoch(pre.daemon, post.daemon, number, target_epoch)
        &&& spec_env_unchanged(pre, post)
        &&& post.commit_decided == pre.commit_decided
    };
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    assert(spec_current_committed(post)) by {
        if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
            lemma_ended_append_preserves_not_failed(pre.daemon.ended, number, Stage::Abandoned, pre.cur);
        }
    };
    assert(spec_commit_decided(post) ==> post.commit_decided) by {
        if spec_commit_decided(post) {
            if post.daemon.ended == pre.daemon.ended {
                assert(spec_commit_decided(pre));
            } else if exists|k: int| 0 <= k < post.daemon.ended.len()
                && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed
            {
                let k = choose|k: int| 0 <= k < post.daemon.ended.len()
                    && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed;
                lemma_ended_append_committed(pre.daemon.ended, (number, Stage::Abandoned), k);
                assert(spec_commit_decided(pre));
            }
        }
    };
    lemma_daemon_only_preserves_inv(pre, post);
}

/// A recovery's steps change the daemon alone: they preserve `spec_inv`.
pub(super) proof fn lemma_step_recovery_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_start_recovery(pre, post) || spec_recovery_step(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_env_unchanged(pre, post));
    assert(spec_updater_inv(post.daemon));
    if spec_start_recovery(pre, post) {
        let (number, epoch) = choose|number: u64, epoch: u64| {
            &&& (pre.cur != 0 ==> number as nat != pre.cur)
            &&& spec_updater_start_recovery(pre.daemon, post.daemon, number, epoch)
            &&& spec_env_unchanged(pre, post)
            &&& post.commit_decided == pre.commit_decided
        };
        assert(spec_current_committed(post)) by {
            if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
                lemma_ended_append_preserves_not_failed(pre.daemon.ended, number, Stage::Abandoned, pre.cur);
            }
        };
        assert(spec_commit_decided(post) ==> post.commit_decided) by {
            if spec_commit_decided(post) && post.daemon.ended != pre.daemon.ended {
                if exists|k: int| 0 <= k < post.daemon.ended.len()
                    && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed
                {
                    let k = choose|k: int| 0 <= k < post.daemon.ended.len()
                        && (#[trigger] post.daemon.ended[k]).1 == Stage::Committed;
                    lemma_ended_append_committed(pre.daemon.ended, (number, Stage::Abandoned), k);
                }
            }
        };
    } else {
        let u = pre.daemon.active.unwrap();
        assert(spec_current_committed(post)) by {
            if post.cur != 0 && post.daemon.ended != pre.daemon.ended {
                if post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Committed)) {
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Committed, pre.cur);
                } else {
                    assert(post.daemon.ended == spec_ended_append(pre.daemon.ended, (u.number, Stage::Abandoned)));
                    lemma_ended_append_preserves_not_failed(pre.daemon.ended, u.number, Stage::Abandoned, pre.cur);
                }
            }
        };
    }
    lemma_daemon_only_preserves_inv(pre, post);
}

/// An entry that `ended` holds after appending `entry`, other than `entry`, was there before.
pub(super) proof fn lemma_ended_append_committed(ended: Seq<(u64, Stage)>, entry: (u64, Stage), k: int)
    requires
        0 <= k < spec_ended_append(ended, entry).len(),
        entry.1 != Stage::Committed,
        spec_ended_append(ended, entry)[k].1 == Stage::Committed,
    ensures
        exists|j: int| 0 <= j < ended.len() && (#[trigger] ended[j]).1 == Stage::Committed,
{
    let appended = spec_ended_append(ended, entry);
    assert(appended == ended.push(entry));
    assert(k < ended.len());
    assert(appended[k] == ended[k]);
}

pub(super) proof fn lemma_step_rev_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_rev_begin(pre, post)
            || spec_rev_converge(pre, post)
            || spec_rev_end(pre, post)
            || spec_rev_discard(pre, post)
            || spec_rev_restart(pre, post),
    ensures
        spec_inv(post),
{
    assert(spec_convergence_unchanged(pre, post));
    assert(spec_current_converged(post));
    assert(spec_current_committed(post));
    assert(spec_serves_current(post));
    assert(post.cur != 0 ==> match post.daemon.active {
        Some(u) => u.number as nat != post.cur,
        None => true,
    }) by {
        if spec_rev_converge(pre, post) {
            assert(!spec_in_flight(pre.daemon, post.cur));
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
}

/// A world switching a bucket once every rank installed its next generation keeps the invariant
/// (`Convergence.tla` `SwitchBucket`).
proof fn lemma_step_env_switch_bucket(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_switch_bucket(pre, post),
    ensures
        spec_inv(post),
{
    let (w0, b0) = choose|w: nat, b: nat|
        pre.worlds.contains(w) && pre.buckets.contains(b)
        && pre.eng_gst[w] == GenState::Switching
        && !pre.switching[w].contains(b)
        && (forall|r: nat| pre.launches.contains(r) && pre.head_of[r] == w
            ==> pre.installed[r].contains((b, pre.eng_next[w])))
        && post.switching == pre.switching.insert(w, pre.switching[w].insert(b))
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Bucket { bucket: b, generation: pre.eng_next[w] }));
    let old_st = pre.stream[w0];
    let job = StreamJob::Bucket { bucket: b0, generation: pre.eng_next[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                    if b == b0 {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                    }
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(k == old_st.len() + 1);
                        if b == b0 {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                        } else {
                            assert(spec_graph_at(new_st, k, post.buckets)[b] == spec_graph_at(old_st, old_st.len(), pre.buckets)[b]);
                        }
                    }
                };
            }
        }
    };
}

/// A world committing after `CommitDecided` keeps the invariant (`Convergence.tla` `Receive`
/// Commit).
proof fn lemma_step_env_commit_world(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_commit_world(pre, post),
    ensures
        spec_inv(post),
{
    let w0 = choose|w: nat| {
        pre.worlds.contains(w) && pre.eng_gst[w] == GenState::Trial && spec_commit_decided(pre)
        && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        && post.eng_gen == pre.eng_gen.insert(w, pre.eng_next[w])
        && post.eng_next == pre.eng_next.insert(w, 0)
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Release { generation: pre.eng_gen[w] }))
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Release { generation: pre.eng_gen[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_gen[w0]));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_next[w0]);
                    }
                };
            }
        }
    };
}

/// A world rolling back a generation keeps the invariant (`Convergence.tla` `Receive` Rollback).
proof fn lemma_step_env_rollback_world(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_rollback_world(pre, post),
    ensures
        spec_inv(post),
{
    let w0 = choose|w: nat| {
        pre.worlds.contains(w)
        && (pre.eng_gst[w] == GenState::Switching || pre.eng_gst[w] == GenState::Trial)
        && post.eng_gst == pre.eng_gst.insert(w, GenState::Steady)
        && post.eng_next == pre.eng_next.insert(w, 0)
        && post.stream == pre.stream.insert(
            w,
            pre.stream[w].push(StreamJob::Rollback { generation: pre.eng_next[w], kept: pre.eng_gen[w] }),
        )
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Rollback { generation: pre.eng_next[w0], kept: pre.eng_gen[w0] };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(k == old_st.len() + 1);
                    assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                    assert(pre.eng_gen[w0] < pre.eng_next[w0]);
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()).insert(pre.eng_next[w0]));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets)[b] == pre.eng_gen[w0]);
                    }
                };
            }
        }
    };
}

/// The scheduler appending a batch to a world stream keeps the invariant (`Convergence.tla`
/// `Batch`).
proof fn lemma_step_env_batch(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_batch(pre, post),
    ensures
        spec_inv(post),
{
    let (w0, b0) = choose|w: nat, b: nat| {
        pre.worlds.contains(w) && pre.buckets.contains(b)
        && post.stream == pre.stream.insert(w, pre.stream[w].push(StreamJob::Batch { bucket: b }))
    };
    let old_st = pre.stream[w0];
    let job = StreamJob::Batch { bucket: b0 };
    let new_st = old_st.push(job);
    assert(spec_world_stream_inv(pre, w0));
    lemma_graph_at_prefix(old_st, job, old_st.len(), pre.buckets);
    lemma_released_at_prefix(old_st, job, old_st.len());
    lemma_released_at_step(new_st, old_st.len());
    assert forall|l: nat| post.launches.contains(l) implies {
        post.graph[l] == spec_graph_at(post.stream[post.head_of[l]], post.pos[l], post.buckets)
        && post.released[l] == spec_released_at(post.stream[post.head_of[l]], post.pos[l])
    } by {
        if post.head_of[l] == w0 {
            lemma_graph_at_prefix(old_st, job, pre.pos[l], pre.buckets);
            lemma_released_at_prefix(old_st, job, pre.pos[l]);
        }
    };
    assert forall|x: BatchRun| #[trigger] post.ran.contains(x) implies {
        post.worlds.contains(x.world)
        && x.index < post.stream[x.world].len()
        && match post.stream[x.world][x.index as int] {
            StreamJob::Batch { bucket } =>
                post.buckets.contains(bucket)
                && x.generation == spec_graph_at(post.stream[x.world], x.index, post.buckets)[bucket],
            _ => false,
        }
    } by {
        if x.world == w0 {
            lemma_graph_at_prefix(old_st, job, x.index, pre.buckets);
        }
    };
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
        if w == w0 {
            assert forall|k: nat, b: nat|
                #![trigger spec_graph_at(new_st, k, post.buckets)[b]]
                k <= new_st.len() && post.buckets.contains(b) implies {
                    let g = spec_graph_at(new_st, k, post.buckets)[b];
                    !spec_released_at(new_st, k).contains(g)
                    && forall|r: nat| post.launches.contains(r) && post.head_of[r] == w0
                        ==> post.installed[r].contains((b, g))
                } by {
                if k <= old_st.len() {
                    lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    lemma_released_at_prefix(old_st, job, k);
                } else {
                    assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                    assert(spec_released_at(new_st, k) =~= spec_released_at(old_st, old_st.len()));
                }
            };
            if post.rolled_at[w0] != 0 {
                assert forall|k: nat, b: nat| post.rolled_at[w0] <= k <= new_st.len() && post.buckets.contains(b)
                    implies !post.rolled_gens.contains(spec_graph_at(new_st, k, post.buckets)[b])
                by {
                    if k <= old_st.len() {
                        lemma_graph_at_prefix(old_st, job, k, pre.buckets);
                    } else {
                        assert(spec_graph_at(new_st, k, post.buckets) =~= spec_graph_at(old_st, old_st.len(), pre.buckets));
                    }
                };
            }
        }
    };
}

/// A rank executing the next job of its world's stream keeps the invariant (`Convergence.tla`
/// `Run`).
proof fn lemma_step_env_run(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_run(pre, post),
    ensures
        spec_inv(post),
{
    // spec_env_run
    let r0 = choose|r: nat| pre.launches.contains(r) && spec_env_run_rank(pre, post, r);
    let w = pre.head_of[r0];
    let i = pre.pos[r0];
    let st = pre.stream[w];
    assert(spec_world_stream_inv(pre, w));
    lemma_released_at_step(st, i);
    assert(post.graph[r0] =~= spec_graph_at(st, i + 1, pre.buckets));
    assert(post.released[r0] =~= spec_released_at(st, i + 1));
    match st[i as int] {
        StreamJob::Batch { bucket } => {
            assert(pre.buckets.contains(bucket));
            let g = pre.graph[r0][bucket];
            assert(g == spec_graph_at(st, i, pre.buckets)[bucket]);
            assert(pre.installed[r0].contains((bucket, g)));
            assert(!spec_released_at(st, i).contains(g));
            assert(!pre.released[r0].contains(g));
            assert(!post.misrun);
        }
        _ => {}
    }
    assert forall|w1: nat| post.worlds.contains(w1) implies spec_world_stream_inv(post, w1) by {
        assert(spec_world_stream_inv(pre, w1));
    };
}

/// Every environment action on the generation streams keeps the invariant.
///
/// Each action that edits a world's stream is proved by its own lemma in its own query: proved
/// together, the stream, graph and released-set reasoning of all of them shares one search whose
/// cost depends on the queries the solver ran before it.
pub(super) proof fn lemma_step_env_stream_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_install(pre, post)
            || spec_env_world_gen_phase(pre, post)
            || spec_env_switch_bucket(pre, post)
            || spec_env_commit_world(pre, post)
            || spec_env_rollback_world(pre, post)
            || spec_env_batch(pre, post)
            || spec_env_run(pre, post),
    ensures
        spec_inv(post),
{
    if spec_env_install(pre, post) {
        let (r0, b0, g0) = choose|r: nat, b: nat, g: nat| {
            pre.launches.contains(r) && pre.buckets.contains(b)
            && post.installed == pre.installed.insert(r, pre.installed[r].insert((b, g)))
        };
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_world_gen_phase(pre, post) {
        let w0 = choose|w: nat| pre.worlds.contains(w) && (
            (pre.eng_gst[w] == GenState::Steady
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Prepared)
                && (exists|g: nat| #![trigger pre.eng_numbered.insert(w, g)]
                        g > pre.eng_numbered[w]
                        && post.eng_next == pre.eng_next.insert(w, g)
                        && post.eng_numbered == pre.eng_numbered.insert(w, g))
                && post.switching == pre.switching)
            || (pre.eng_gst[w] == GenState::Prepared
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Switching)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching.insert(w, Set::empty()))
            || (pre.eng_gst[w] == GenState::Switching
                && pre.switching[w] == pre.buckets
                && post.eng_gst == pre.eng_gst.insert(w, GenState::Trial)
                && post.eng_next == pre.eng_next
                && post.eng_numbered == pre.eng_numbered
                && post.switching == pre.switching)
        );
        assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
            assert(spec_world_stream_inv(pre, w));
        };
    } else if spec_env_switch_bucket(pre, post) {
        lemma_step_env_switch_bucket(pre, post);
    } else if spec_env_commit_world(pre, post) {
        lemma_step_env_commit_world(pre, post);
    } else if spec_env_rollback_world(pre, post) {
        lemma_step_env_rollback_world(pre, post);
    } else if spec_env_batch(pre, post) {
        lemma_step_env_batch(pre, post);
    } else if spec_env_run(pre, post) {
        lemma_step_env_run(pre, post);
    }
}

pub(super) proof fn lemma_step_env_block_actions(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_env_arrive(pre, post)
            || spec_env_decode(pre, post)
            || spec_env_finish_or_migrate(pre, post)
            || spec_env_give_back(pre, post)
            || spec_env_follow(pre, post)
            || spec_env_role_switch(pre, post),
    ensures
        spec_inv(post),
{
    assert forall|w: nat| post.worlds.contains(w) implies spec_world_stream_inv(post, w) by {
        assert(spec_world_stream_inv(pre, w));
    };
    if spec_env_arrive(pre, post) {
        let (q0, r0, l0, k0) = choose|q: nat, r: nat, l: nat, k: nat|
            spec_env_arrive_with(pre, post, q, r, l, k, true)
            || spec_env_arrive_with(pre, post, q, r, l, k, false);
        assert(!pre.rolled_targets.contains(l0));
        assert(!post.late);
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.launches.contains(r.engine)
            && r.host == post.host_of[r.engine]
            && r.epoch == post.epoch_of[r.engine]
            && post.seed.contains_key(r.epoch)
            && (post.eng_life[r.engine] == EngLife::Serving || post.eng_life[r.engine] == EngLife::Draining)
            && post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            if q != q0 {
                let r = pre.reqs[q];
                assert(pre.pages[(r.host, r.page)].holder == Some(q));
                assert((r.host, r.page) != (pre.host_of[l0], k0));
            }
        };
    } else if spec_env_finish_or_migrate(pre, post) {
        let q0 = choose|q: nat|
            spec_env_finish_or_migrate_with(pre, post, q, ReqState::Done)
            || spec_env_finish_or_migrate_with(pre, post, q, ReqState::Migrating);
        let x0 = pre.reqs[q0];
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            assert(q != q0);
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert(pre.pages[(x0.host, x0.page)].holder == Some(q0));
            assert((r.host, r.page) != (x0.host, x0.page));
        };
    } else if spec_env_give_back(pre, post) {
        let (l0, k0) = choose|l: nat, k: nat|
            pre.launches.contains(l) && pre.eng_life[l] == EngLife::Draining
            && pre.pages.contains_key((pre.host_of[l], k))
            && pre.pages[(pre.host_of[l], k)].owners.contains(pre.epoch_of[l])
            && pre.pages[(pre.host_of[l], k)].holder.is_none()
            && post.pages == pre.pages.insert(
                (pre.host_of[l], k),
                if pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]).is_empty() {
                    SpecPage {
                        owners: Set::empty(),
                        holder: None,
                        content: pre.pages[(pre.host_of[l], k)].content,
                        key: PageContent::None,
                    }
                } else {
                    SpecPage {
                        owners: pre.pages[(pre.host_of[l], k)].owners.remove(pre.epoch_of[l]),
                        ..pre.pages[(pre.host_of[l], k)]
                    }
                },
            );
        assert forall|q: nat| post.requests.contains(q) && post.reqs[q].st == ReqState::Running implies {
            let r = post.reqs[q];
            post.pages.contains_key((r.host, r.page))
            && post.pages[(r.host, r.page)].owners.contains(r.epoch)
            && post.pages[(r.host, r.page)].holder == Some(q)
            && post.pages[(r.host, r.page)].content == spec_expected_content(post.seed, r)
        } by {
            let r = pre.reqs[q];
            assert(pre.pages[(r.host, r.page)].holder == Some(q));
            assert((r.host, r.page) != (pre.host_of[l0], k0));
        };
    }
}

/// Proof that `spec_inv(pre) && spec_next(pre, post) ==> spec_inv(post)`.
pub proof fn lemma_spec_next_preserves_inv(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
{
    if post == pre {
    } else if spec_start_recovery(pre, post) || spec_recovery_step(pre, post) {
        lemma_step_recovery_actions(pre, post);
    } else if spec_start_epoch(pre, post) {
        lemma_step_start_epoch(pre, post);
    } else if spec_start_generation(pre, post)
        || spec_adopt(pre, post)
        || spec_prepare(pre, post)
        || spec_switch(pre, post)
        || spec_begin_trial(pre, post)
        || spec_steer(pre, post)
        || spec_commit(pre, post)
        || spec_rollback(pre, post)
        || spec_abandon(pre, post)
        || spec_threshold(pre, post)
        || spec_engine_event(pre, post)
        || spec_node_reply(pre, post)
        || spec_tick(pre, post)
    {
        lemma_step_daemon_actions(pre, post);
    } else if spec_rev_begin(pre, post)
        || spec_rev_converge(pre, post)
        || spec_rev_end(pre, post)
        || spec_rev_discard(pre, post)
        || spec_rev_restart(pre, post)
    {
        lemma_step_rev_actions(pre, post);
    } else if spec_env_install(pre, post)
        || spec_env_world_gen_phase(pre, post)
        || spec_env_switch_bucket(pre, post)
        || spec_env_commit_world(pre, post)
        || spec_env_rollback_world(pre, post)
        || spec_env_batch(pre, post)
        || spec_env_run(pre, post)
    {
        lemma_step_env_stream_actions(pre, post);
    } else {
        lemma_step_env_block_actions(pre, post);
    }
}

/// Proof that `spec_inv` implies C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`).
pub proof fn lemma_spec_inv_implies_c1(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_current_converged(s),
        spec_current_committed(s),
        spec_serves_current(s),
{
}

/// Proof that `spec_inv` implies C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`).
pub proof fn lemma_spec_inv_implies_c2(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_one_generation(s),
        spec_held_graphs(s),
        spec_no_new_after_rollback(s),
        spec_released_after_commit(s),
{
    assert(spec_one_generation(s)) by {
        assert forall|x: BatchRun, y: BatchRun|
            #[trigger] s.ran.contains(x) && #[trigger] s.ran.contains(y)
                && x.world == y.world && x.index == y.index
            implies x.generation == y.generation
        by {
            match s.stream[x.world][x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(x.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                    assert(y.generation == spec_graph_at(s.stream[x.world], x.index, s.buckets)[bucket]);
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_no_new_after_rollback(s)) by {
        assert forall|x: BatchRun| #[trigger] s.ran.contains(x) implies {
            s.stream.contains_key(x.world)
            && (forall|j: int| 0 <= j < x.index && j < s.stream[x.world].len() ==> match #[trigger] s.stream[x.world][j] {
                StreamJob::Rollback { generation, .. } => generation != x.generation,
                _ => true,
            })
            && (s.rolled_at.contains_key(x.world) && s.rolled_at[x.world] != 0 && x.index >= s.rolled_at[x.world]
                ==> !s.rolled_gens.contains(x.generation))
        } by {
            assert(spec_world_stream_inv(s, x.world));
            let st = s.stream[x.world];
            match st[x.index as int] {
                StreamJob::Batch { bucket } => {
                    assert(s.buckets.contains(bucket));
                    assert(x.generation == spec_graph_at(st, x.index, s.buckets)[bucket]);
                    assert(!spec_released_at(st, x.index).contains(x.generation));
                    lemma_released_at_contains_iff(st, x.index, x.generation);
                    assert forall|j: int| 0 <= j < x.index && j < st.len() implies match #[trigger] st[j] {
                        StreamJob::Rollback { generation, .. } => generation != x.generation,
                        _ => true,
                    } by {
                        match st[j] {
                            StreamJob::Rollback { generation, .. } => {
                                if generation == x.generation {
                                    assert(0 <= j < x.index);
                                    assert(spec_released_at(st, x.index).contains(x.generation));
                                }
                            }
                            _ => {}
                        }
                    };
                }
                _ => { assert(false); }
            }
        };
    };
    assert(spec_released_after_commit(s)) by {
        assert forall|r: nat, g: nat|
            s.launches.contains(r) && s.released.contains_key(r) && #[trigger] s.released[r].contains(g)
        implies {
            let w = s.head_of[r];
            (s.stream.contains_key(w) && exists|j: int|
                0 <= j < s.stream[w].len() && match #[trigger] s.stream[w][j] {
                    StreamJob::Rollback { generation, .. } => generation == g,
                    _ => false,
                })
            || spec_commit_decided(s)
        } by {
            let w = s.head_of[r];
            assert(spec_world_stream_inv(s, w));
            let st = s.stream[w];
            assert(spec_released_at(st, s.pos[r]).contains(g));
            lemma_released_at_contains_iff(st, s.pos[r], g);
            let idx = choose|idx: int| 0 <= idx < s.pos[r] && match #[trigger] st[idx] {
                StreamJob::Rollback { generation, .. } => generation == g,
                StreamJob::Release { generation } => generation == g,
                _ => false,
            };
            match st[idx] {
                StreamJob::Rollback { generation, .. } => {
                    assert(generation == g);
                }
                StreamJob::Release { .. } => {
                    assert(spec_commit_decided(s));
                }
                _ => { assert(false); }
            }
        };
    };
}

/// Proof that `spec_inv` implies C3 (`Faithful`, `Holding`).
pub proof fn lemma_spec_inv_implies_c3(s: SpecState)
    requires
        spec_inv(s),
    ensures
        spec_faithful(s),
        spec_holding(s),
{
}

/// Proof that every step of `spec_next` satisfies E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`,
/// `KeptEpoch`, `OneAtATime`).
pub proof fn lemma_spec_next_implies_e1_to_e4(pre: SpecState, post: SpecState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_role_only(pre, post),
        spec_switch_moves_no_block(pre, post),
        spec_kept_epoch(pre, post),
        spec_one_at_a_time(pre, post),
{
    if spec_env_follow(pre, post) {
        let (r0, e0) = choose|r: nat, e: nat|
            pre.replicas.contains(r) && pre.seed.contains_key(e) && post.route == pre.route.insert(r, e);
        assert forall|r1: nat, r2: nat|
            pre.replicas.contains(r1) && pre.replicas.contains(r2)
                && pre.route.contains_key(r1) && post.route.contains_key(r1)
                && pre.route.contains_key(r2) && post.route.contains_key(r2)
                && #[trigger] post.route[r1] != pre.route[r1]
                && #[trigger] post.route[r2] != pre.route[r2]
            implies r1 == r2
        by {
            assert(r1 == r0 && r2 == r0);
        };
    }
}


} // verus!
