//! The step-page chunks of the leaving epoch in its release plans (`handover`).
//!
//! A request slot's step pages lie in one chunk of [`crate::storage::pool::StepChunks`] slots,
//! which every rank of the slot's worker group maps and releases on its own. A chunk is held by
//! the requests whose owners hold a slot row in it; a lent owner settled its ring into its live
//! block before the lend, so its step pages keep nothing and it holds no chunk. A chunk is
//! therefore released the moment the last request of its rows leaves the epoch, handed over or
//! ended, wherever it lies: it belongs to no release chain (`ReleaseStep::chain` is `None`), and
//! the Storage Server releases it as soon as no holder remains, whatever the plan holds before it.
//!
//! The chunks are listed once the epoch drains and admits nothing: the buffer pool places a new
//! owner on any free row of a group's `slots` region, so while the epoch admits, nothing keeps a
//! new request off a planned chunk. Every byte a chunk frees goes to the demand the Storage
//! Server grants with it, and the release is one command for every rank of the group, so the plan
//! of another GPU of the group drops the chunk the next time it is stated.

use std::collections::BTreeSet;

use anyhow::{Result, anyhow, bail};
use storage::protocol::{Holder, ReleaseStep, RequestKey};
use storage::runtime::GroupId;

use super::handover::Parts;
use crate::process::updates::epoch::{self, ask, stopped};
use crate::scheduler::{ChunkHolders, Message};

/// The bit that marks a plan object as a step-page chunk. A region's tail segment is named by its
/// region's 8-bit number shifted by 32 and its segment's index, so it never sets this bit.
const STEP_OBJECT: u64 = 1 << 63;

/// One step-page chunk of a plan on one GPU.
#[derive(Clone, Debug)]
pub(super) struct StepObject {
    group: GroupId,
    chunk: u32,
    /// The bytes the chunk frees on the plan's GPU.
    bytes: u64,
    /// The requests whose slot rows lie in the chunk.
    holders: Vec<RequestKey>,
    /// The scheduler that places the group's requests.
    pub(super) scheduler: usize,
}

impl StepObject {
    /// A chunk of a plan, for tests of how plans order it.
    #[cfg(test)]
    pub(super) fn new(group: GroupId, chunk: u32, bytes: u64, holders: Vec<RequestKey>) -> Self {
        Self {
            group,
            chunk,
            bytes,
            holders,
            scheduler: 0,
        }
    }

    /// The object's name in the protocol, the same on every GPU the group spans.
    pub(super) fn id(&self) -> u64 {
        object_id(self.group, self.chunk)
    }

    /// The requests that hold the chunk.
    pub(super) fn holders(&self) -> &[RequestKey] {
        &self.holders
    }

    /// Forgets the holders `handed` names: they were handed over and hold no slot row in this
    /// epoch any more.
    pub(super) fn forget(&mut self, handed: impl Fn(&RequestKey) -> bool) {
        self.holders.retain(|key| !handed(key));
    }

    /// The object as the plan states it: of no release chain, so it releases as soon as no
    /// request holds it.
    pub(super) fn step(&self) -> ReleaseStep {
        ReleaseStep {
            object: self.id(),
            bytes: self.bytes,
            chain: None,
            holders: self
                .holders
                .iter()
                .map(|&request| Holder {
                    request,
                    import: false,
                })
                .collect(),
        }
    }
}

fn object_id(group: GroupId, chunk: u32) -> u64 {
    STEP_OBJECT | (u64::from(group.0) << 32) | u64::from(chunk)
}

/// Whether plan object `id` names a step-page chunk rather than a region's tail segment.
pub(super) fn is_step_object(id: u64) -> bool {
    id & STEP_OBJECT != 0
}

fn object_parts(id: u64) -> (GroupId, u32) {
    let rest = id & !STEP_OBJECT;
    let group = u8::try_from(rest >> 32).unwrap_or(u8::MAX);
    let chunk = u32::try_from(rest & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    (GroupId(group), chunk)
}

/// The worker groups of the epoch with a rank on `gpu`, each with the scheduler that places its
/// requests.
fn groups_on(parts: &Parts<'_>, gpu: [u8; 16]) -> Result<Vec<(GroupId, usize)>> {
    let (open, _) = epoch::session(parts.head)?;
    let mut groups = Vec::new();
    for (scheduler, stated) in open.schedulers.iter().enumerate() {
        for &group in stated {
            if !parts.binding.step_chunk_lengths(&[group], gpu).is_empty() {
                groups.push((group, scheduler));
            }
        }
    }
    Ok(groups)
}

/// Asks scheduler `scheduler` which requests hold each mapped chunk of `group`; a scheduler that
/// does not drain answers nothing, since it may still place a new request on any chunk. The
/// scheduler is first told the chunks the ranks map now, and answers the question after it, in
/// the order of its inbox, so the answer covers exactly the chunks the ranks map.
fn holders_of(parts: &Parts<'_>, scheduler: usize, group: GroupId) -> Result<Vec<ChunkHolders>> {
    let inbox = parts
        .schedulers
        .get(scheduler)
        .ok_or_else(|| stopped(scheduler))?;
    let mapped = parts.binding.step_chunks(&[group])?;
    inbox
        .send(Message::StepChunks(group, mapped))
        .map_err(|_| stopped(scheduler))?;
    ask(std::slice::from_ref(inbox), |reply| {
        Message::SlotHolders(group, reply)
    })?
    .into_iter()
    .next()
    .ok_or_else(|| stopped(scheduler))
}

/// The step-page chunks of the epoch on `gpu` that a plan lists beside `listed` (the step
/// objects the plan already lists, by name): each mapped chunk of a draining group that no plan
/// lists yet, in the order no holder first, then fewest holders, so the plan names the chunks
/// that free bytes soonest first. A chunk a slot row of which an owner of no request holds is
/// left out: no hand over releases that owner.
pub(super) fn unlisted(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    listed: &BTreeSet<u64>,
) -> Result<Vec<StepObject>> {
    let mut found = Vec::new();
    for (group, scheduler) in groups_on(parts, gpu)? {
        let lengths = parts.binding.step_chunk_lengths(&[group], gpu);
        for held in holders_of(parts, scheduler, group)? {
            let id = object_id(group, held.chunk);
            if held.foreign || listed.contains(&id) {
                continue;
            }
            let Some(&bytes) = lengths.get(held.chunk as usize) else {
                continue;
            };
            found.push(StepObject {
                group,
                chunk: held.chunk,
                bytes,
                holders: held.holders,
                scheduler,
            });
        }
    }
    found.sort_by_key(|object| (object.holders.len(), object.group.0, object.chunk));
    Ok(found)
}

/// Keeps of `objects` the chunks every rank of their group still maps: a release of the same
/// chunk on another GPU of the group already took the rest.
pub(super) fn still_mapped(parts: &Parts<'_>, objects: &mut Vec<StepObject>) -> Result<()> {
    let groups: BTreeSet<u8> = objects.iter().map(|object| object.group.0).collect();
    let mut mapped = Vec::new();
    for group in groups {
        let chunks = parts.binding.step_chunks(&[GroupId(group)])?;
        mapped.extend(chunks.mapped.iter().map(|&chunk| (group, chunk)));
    }
    objects.retain(|object| mapped.contains(&(object.group.0, object.chunk)));
    Ok(())
}

/// Releases the step-page chunks of `ids` on every rank of their groups, here and on the peers,
/// off the worker threads, then states each group's mapped chunks to its scheduler. Returns the
/// bytes freed on the GPU of the plan, which `lengths` gives per group and chunk.
///
/// # Errors
///
/// A chunk a request still holds (the plan named it as released, so a request took a row of it
/// after the plan), a scheduler that stopped, or a refusal of a rank.
pub(super) fn release(parts: &Parts<'_>, gpu: [u8; 16], ids: &[u64]) -> Result<u64> {
    let (open, _) = epoch::session(parts.head)?;
    let mut by_group: std::collections::BTreeMap<u8, Vec<u32>> = Default::default();
    for &id in ids {
        let (group, chunk) = object_parts(id);
        by_group.entry(group.0).or_default().push(chunk);
    }
    let mut freed = 0u64;
    for (group, chunks) in by_group {
        let group = GroupId(group);
        let scheduler = open
            .schedulers
            .iter()
            .position(|stated| stated.contains(&group))
            .ok_or_else(|| anyhow!("no scheduler of the epoch places group {}", group.0))?;
        // No request may hold a row of a chunk that is released: its step pages would be
        // unmapped under it.
        let held: Vec<u32> = holders_of(parts, scheduler, group)?
            .into_iter()
            .filter(|held| chunks.contains(&held.chunk))
            .filter(|held| held.foreign || !held.holders.is_empty())
            .map(|held| held.chunk)
            .collect();
        if !held.is_empty() {
            bail!(
                "step-page chunks {held:?} of group {} are held by requests the plan did not name",
                group.0
            );
        }
        let lengths = parts.binding.step_chunk_lengths(&[group], gpu);
        let mapped = parts.binding.step_chunks(&[group])?;
        freed = freed.saturating_add(
            chunks
                .iter()
                .filter(|chunk| mapped.mapped.contains(chunk))
                .filter_map(|&chunk| lengths.get(chunk as usize))
                .sum::<u64>(),
        );
        parts
            .binding
            .release_step_chunks(parts.background, &[group], &chunks)?;
        let now = parts.binding.step_chunks(&[group])?;
        let inbox = parts
            .schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        inbox
            .send(Message::StepChunks(group, now))
            .map_err(|_| stopped(scheduler))?;
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step-page chunk's name never collides with a region's tail segment's, and names its
    /// group and chunk back.
    #[test]
    fn a_step_chunk_object_names_its_group_and_chunk_apart_from_every_segment() {
        let id = object_id(GroupId(3), 17);
        assert!(is_step_object(id));
        assert_eq!(object_parts(id), (GroupId(3), 17));
        let segment = (u64::from(u8::MAX) << 32) | u64::from(u32::MAX);
        assert!(!is_step_object(segment));
    }
}
