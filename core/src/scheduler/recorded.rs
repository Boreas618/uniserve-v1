// The scheduler's inputs and outputs.
use super::*;

/// A report of the end of the batch step `step` launched on `group`, whether or not that
/// batch launched or is the group's oldest in flight (`Finish`, `FinishStale`).
pub fn finished(step: u64, group: GroupId) -> Input {
    Input::Finished(Finished { step, group })
}

/// Every request the scheduler holds, ascending by id: the positions stated for its next step
/// (`pending`), the group its steps in flight run on (`group`), their number (`inflight`),
/// and the steps in a row it was ready and passed over (`idle`, not capped).
pub fn requests(scheduler: &Scheduler) -> Vec<(RequestId, u32, Option<GroupId>, u32, u32)> {
    let mut rows: Vec<(RequestId, u32, Option<GroupId>, u32, u32)> = scheduler
        .requests
        .iter()
        .map(|(id, r)| (*id, r.pending, r.group, r.in_flight, r.idle))
        .collect();
    rows.sort_unstable_by_key(|row| row.0);
    rows
}

/// Each group's batches in flight, oldest first: the step that launched each and the
/// requests it names that the scheduler has not dropped (`queue`).
pub fn queues(scheduler: &Scheduler) -> Vec<Vec<(u64, Vec<RequestId>)>> {
    scheduler
        .group_steps
        .iter()
        .zip(&scheduler.group_batches)
        .map(|(steps, batches)| steps.iter().copied().zip(batches.iter().cloned()).collect())
        .collect()
}

/// The step the next decision launches under (`step`).
pub fn step(scheduler: &Scheduler) -> u64 {
    scheduler.step
}
