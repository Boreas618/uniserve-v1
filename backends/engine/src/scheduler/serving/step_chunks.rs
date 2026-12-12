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
        if self.lifecycle.draining.is_none() {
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
            if self.handoff.lent_requests.contains_key(&owner) {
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
        if self.lifecycle.draining.is_none() {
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
