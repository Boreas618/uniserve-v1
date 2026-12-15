//! The step-page chunks of a scheduler's groups: which chunks every rank of a group maps, and
//! which requests hold each chunk.
//!
//! A group's step pages are split into chunks of a run of request slots each, which the engine
//! maps and releases one by one (`crate::storage::pool::StepChunks`). The scheduler batches a
//! request only on a row whose chunk is mapped, so it learns the mapped chunks from the engine
//! ([`Scheduler::set_step_chunks`]); and a leaving epoch's release plan lists each mapped chunk
//! with the requests whose rows lie in it ([`Scheduler::slot_holders`]), so a chunk is given back
//! once the last of them left.

use std::collections::{BTreeMap, BTreeSet};

use storage::protocol::RequestKey;
use storage::runtime::GroupId;

use super::super::{ChunkHolders, Scheduler};
use crate::storage::pool::StepChunks;

impl Scheduler {
    /// `Message::StepChunks`: the engine states the step-page chunks every rank of group `group`
    /// maps. The waiting continuations are judged again, since a holder's row may lie in a chunk
    /// now mapped.
    pub(in crate::scheduler) fn set_step_chunks(&mut self, group: GroupId, chunks: StepChunks) {
        let Some(stated) = self.groups.iter_mut().find(|stated| stated.id() == group) else {
            return;
        };
        stated.set_step_chunks(chunks);
        self.admit();
    }

    /// `Message::StepChunksFailed`: clears in-flight step-chunk asks that failed to map and
    /// suppresses retries until an arena resize or owner detach changes room.
    pub(in crate::scheduler) fn fail_step_chunks(&mut self, group: GroupId, chunks: &[u32]) {
        if let Some(stated) = self.groups.iter_mut().find(|stated| stated.id() == group) {
            stated.fail_step_chunks(chunks);
        }
    }

    /// When waiting request `id` cannot enter any valid home group solely because every candidate
    /// group's `mapped_slots` is full while `unbacked_rows == 0` and unmapped leading step-page
    /// chunks remain below `capacity.slots.min(max_running_requests)`, asks the engine to map all
    /// missing leading chunks needed for the currently waiting queue share on one candidate group
    /// (`Output::MapStepChunks`) in a single batch so cutover bursts do not pay one roundtrip per
    /// chunk.
    pub(super) fn ask_leading_step_chunk_for(
        &mut self,
        homes: &[usize],
        named: Option<usize>,
        id: proto::request::RequestId,
    ) {
        let running = u32::try_from(self.policy.config.max_running_requests).unwrap_or(u32::MAX);
        let eligible: Vec<usize> = homes
            .iter()
            .copied()
            .filter(|&index| named.is_none_or(|named| named == index))
            .filter(|&index| self.hosts_images(index, id))
            .filter(|&index| {
                self.groups.get(index).is_some_and(|group| {
                    let cap = group.capacity.slots.min(running);
                    group.unbacked_rows == 0 && group.mapped_slots < cap
                })
            })
            .collect();
        if eligible.is_empty() {
            return;
        }
        let waiting_share = u32::try_from(self.requests.waiting.len())
            .unwrap_or(u32::MAX)
            .max(1)
            .div_ceil(u32::try_from(eligible.len()).unwrap_or(1));
        let candidate = eligible
            .into_iter()
            .filter_map(|index| {
                let group = self.groups.get(index)?;
                let cap = group.capacity.slots.min(running);
                let needed_slots = self
                    .group_slot_demand(index)
                    .saturating_add(waiting_share)
                    .min(cap);
                let chunks = group.unmapped_leading_chunks(needed_slots);
                (!chunks.is_empty()).then_some((index, group.mapped_slots, chunks))
            })
            .min_by_key(|&(_, mapped_slots, _)| mapped_slots);
        if let Some((home, _, chunks)) = candidate {
            self.ask_step_chunks(home, chunks);
        }
    }

    /// `Message::SlotHolders`: the holders of each mapped step-page chunk of group `group`,
    /// ascending by chunk, every mapped chunk listed, a chunk no owner is attached in with no
    /// holder. A request holds a chunk when its owner is attached on a row of the chunk's slots;
    /// an owner whose `Attached` is not read yet is on a row the scheduler cannot name, so its
    /// request is counted in every mapped chunk, whose hand over frees the row wherever it lies.
    /// An owner that is no request's marks the chunk `foreign`. A lent owner holds nothing: its
    /// lend settled its ring into the live block, and the pair forgot it then.
    ///
    /// A scheduler that does not drain answers no chunk: it admits, and the buffer pool places a
    /// new owner on any free row of the group's `slots` region, so nothing would keep a new
    /// request off a chunk a plan lists.
    pub(in crate::scheduler) fn slot_holders(&self, group: GroupId) -> Vec<ChunkHolders> {
        if !self.control.is_draining() {
            return Vec::new();
        }
        let Some(chunks) = self
            .groups
            .iter()
            .find(|stated| stated.id() == group)
            .and_then(|stated| stated.step_chunks.as_ref())
        else {
            return Vec::new();
        };

        let mut held: BTreeMap<u32, (BTreeSet<RequestKey>, bool)> = chunks
            .mapped
            .iter()
            .map(|&chunk| (chunk, (BTreeSet::new(), false)))
            .collect();
        for (owner, slot) in self.pair.placed_on(group) {
            if self.handoff.handover.is_lent_owner(owner.0) {
                continue;
            }
            let key = self.request_of(owner).and_then(|id| self.request_key(id));
            let reached: Vec<u32> = match slot {
                Some(slot) => chunks.chunk_of(slot).into_iter().collect(),
                None => chunks.mapped.iter().copied().collect(),
            };
            for chunk in reached {
                let Some((holders, foreign)) = held.get_mut(&chunk) else {
                    continue;
                };
                match key {
                    Some(key) => {
                        holders.insert(key);
                    }
                    None => *foreign = true,
                }
            }
        }

        held.into_iter()
            .map(|(chunk, (holders, foreign))| ChunkHolders {
                chunk,
                holders: holders.into_iter().collect(),
                foreign,
            })
            .collect()
    }

    /// Reports, while the scheduler drains, each mapped step-page chunk of its groups that no
    /// request holds any more and that it did not report yet (`Output::VacantStepChunks`): the
    /// engine releases it at once, so a chunk leaves the epoch with the last request of its rows,
    /// whether that request was handed over, lent or ended, and whether or not a demand of the
    /// other side waits for it. A scheduler that no longer drains forgets what it reported, so a
    /// later drain reports the chunks again.
    pub(in crate::scheduler) fn report_vacant_chunks(&mut self) {
        if !self.control.is_draining() {
            for group in &mut self.groups {
                group.vacated_chunks.clear();
            }
            return;
        }
        for index in 0..self.groups.len() {
            let group = self.groups[index].id();
            let vacant: Vec<u32> = self
                .slot_holders(group)
                .into_iter()
                .filter(|chunk| !chunk.foreign && chunk.holders.is_empty())
                .map(|chunk| chunk.chunk)
                .filter(|chunk| !self.groups[index].vacated_chunks.contains(chunk))
                .collect();
            if vacant.is_empty() {
                continue;
            }
            self.groups[index]
                .vacated_chunks
                .extend(vacant.iter().copied());
            self.emit(crate::scheduler::Output::VacantStepChunks {
                group,
                chunks: vacant,
            });
        }
    }
}
