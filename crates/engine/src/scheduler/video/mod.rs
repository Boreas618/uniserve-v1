//! Group placement selection and cross-process media product crossings (`specs/scheduler-design.md`
//! §3.3, §3.5, §7.3; BP §15 "A product read in another process").
//!
//! Pure read-only queries over a scheduler's groups, session regions, and requests:
//!
//! - **Candidate selection & choice** (`candidates`, `choose`): finds groups serving a phase that
//!   hold a free slot (or already hold the request), preserve video decode/encode host affinity,
//!   and pass products in place (or by a crossing when none does).
//! - **Crossing topology** (`crossings_of`, `writer_region`, `receiving`, `reads_where_written`):
//!   computes which declared results must cross process memories via `Replicate`, and how many
//!   units each crossing consumes in receiving regions.

#[cfg(test)]
mod tests;

use std::cmp::Reverse;

use crate::batch::Phase;
use crate::runner::decoder::RoundConfig;
use storage::runtime::{GroupId, OwnerId};
use uniserve::video::Product;

use super::group::products;
use super::{Request, Scheduler, WorkerGroup};

/// Group candidate selection and choice (SD §3.5 `place`, §7.3 "Routes").
impl Scheduler {
    /// The groups that can run `phase` of `request`, in the order they are configured: those that
    /// serve it ([`WorkerGroup::serves`]), that the request is placed on already or whose slot
    /// region has a free slot, and that pass products in place with every group the request is
    /// placed on ([`Scheduler::passes_products`]); when no group does, those that pass them with
    /// each such group in place or by a crossing. A video encode is offered only the groups whose
    /// codec encodes on the hosts of the request's decoder.
    pub(super) fn candidates(&self, request: &Request, phase: Phase) -> Vec<GroupId> {
        let decoder = (phase == Phase::VideoEncode)
            .then(|| request.placement_of(Phase::VideoDecode))
            .flatten()
            .and_then(|id| self.group(id));
        let placed: Vec<&WorkerGroup> = request
            .placed_groups()
            .into_iter()
            .filter_map(|id| self.group(id))
            .collect();

        let serving: Vec<&WorkerGroup> = self
            .groups
            .iter()
            .filter(|group| group.serves(phase))
            .filter(|group| request.is_placed_on(group.id()) || self.free_slots(group) > 0)
            .filter(|group| {
                decoder.is_none_or(|decoder| group.encodes_on_host_of(decoder, &self.groups))
            })
            .collect();
        let passing = |crossing: bool| -> Vec<GroupId> {
            let passes = |group: &WorkerGroup| {
                placed
                    .iter()
                    .all(|other| self.passes_products(group, other, crossing))
            };
            serving
                .iter()
                .filter(|group| passes(group))
                .map(|group| group.id())
                .collect()
        };

        let in_place = passing(false);
        if in_place.is_empty() {
            passing(true)
        } else {
            in_place
        }
    }

    /// Whether a request's products pass between groups `one` and `other` in place, or with
    /// `crossing` via a receiving region.
    fn passes_products(&self, one: &WorkerGroup, other: &WorkerGroup, crossing: bool) -> bool {
        let last = usize::from(self.kv.trajectory());
        let Some(first) = last.checked_sub(products(&self.groups).len()) else {
            return true;
        };
        (first..last).all(|class| {
            u8::try_from(class).map_or(true, |class| one.passes_class_with(other, class, crossing))
        })
    }

    /// The group, among `candidates`, that a phase of `request` is placed on: a candidate the
    /// request is placed on already (first configured); else, for a request placed nowhere yet,
    /// `named`; else the candidate with the fewest placed requests, then most free slots, then
    /// first configured.
    pub(super) fn choose(
        &self,
        request: &Request,
        candidates: &[GroupId],
        named: Option<usize>,
    ) -> Option<GroupId> {
        let held = request
            .placed_groups()
            .into_iter()
            .filter_map(|id| candidates.iter().position(|candidate| *candidate == id))
            .min();
        if let Some(&held) = held.and_then(|index| candidates.get(index)) {
            return Some(held);
        }

        if request.is_unplaced()
            && let Some(&named) = named.and_then(|index| candidates.get(index))
        {
            return Some(named);
        }

        candidates.iter().copied().min_by_key(|id| {
            self.group(*id).map_or((u32::MAX, Reverse(0)), |group| {
                (group.num_requests(), Reverse(self.free_slots(group)))
            })
        })
    }

    /// The free slots of `group`: available units in its slot region.
    fn free_slots(&self, group: &WorkerGroup) -> u32 {
        self.kv.available(group.slot_region())
    }
}

/// Cross-process media product crossings (SD §3.3, §4.1; BP §15).
impl Scheduler {
    /// The crossings the calls of `request`, as it is placed, wait for, none of them asked.
    pub(super) fn crossings_of(&self, request: &Request) -> Vec<(u32, GroupId, u8, Option<bool>)> {
        let mut crossings = Vec::new();
        for (at, (_, kind)) in (0u32..).zip(request.declared(&self.groups)) {
            let Some(reader) = products(&self.groups).get(kind).map(|spec| spec.reader) else {
                continue;
            };
            let reading = request.placement_of(reader).and_then(|id| self.group(id));
            let (Some(class), Some(group)) = (self.kv.product_class(kind, &self.groups), reading)
            else {
                continue;
            };
            let Some(from) = self.writer_region(request, at, kind) else {
                continue;
            };
            let (Some(written), Some(number)) = (
                self.kv.region_memory(from),
                self.kv.region_number(usize::from(from)),
            ) else {
                continue;
            };
            let elsewhere = self.reading_memories(group, class);
            if elsewhere.iter().any(|memory| *memory != written) {
                crossings.push((at, group.id(), number, None));
            }
        }
        crossings
    }

    /// The region (an index into the session's regions) of the run the writer of `request`'s
    /// declared result `at`, of product kind `kind`, writes it in, where it writes it in one
    /// memory (SD §3.3).
    pub(super) fn writer_region(&self, request: &Request, at: u32, kind: usize) -> Option<u8> {
        let spec = *products(&self.groups).get(kind)?;
        let phase = spec.writer;
        let class = self.kv.product_class(kind, &self.groups)?;
        let writer = self.group(request.placement_of(phase)?)?;
        let regions = writer.regions(class);
        match spec.product {
            Product::VideoLatents
            | Product::AudioLatents
            | Product::VideoUnits
            | Product::VideoTail => None,
            Product::EncodedUnits => {
                let unit =
                    at.checked_sub(request.result_position(spec.product, 0, &self.groups)?)?;
                let decoder = self.group(request.placement_of(Phase::VideoDecode)?)?;
                let block = decoder.decoder_block(&self.groups)?;
                let ranks = block.ranks.iter().map(|&rank| u32::try_from(rank));
                let round = RoundConfig {
                    ranks: ranks.collect::<Result<_, _>>().ok()?,
                    units: u32::try_from(block.rank_units()).ok()?,
                };
                let rank = usize::try_from(round.rank_of(unit)?).ok()?;
                let memory = self.rank_memory(decoder, rank)?;
                regions
                    .iter()
                    .copied()
                    .find(|&region| self.kv.region_memory(region) == Some(memory))
            }
            _ if regions.len() == 1 => regions.first().copied(),
            _ => {
                let ranks = writer.rank_count();
                let serving = writer.first_rank_serving(phase);
                let position = serving.filter(|_| regions.len() == ranks).unwrap_or(0);
                regions.get(position).copied()
            }
        }
    }

    /// The memory of the product buffer of the rank at `position` of `group`.
    fn rank_memory(&self, group: &WorkerGroup, position: usize) -> Option<&str> {
        let ranks = group.rank_count();
        let regions = (0..products(&self.groups).len())
            .filter(|&kind| group.serves(products(&self.groups)[kind].writer))
            .filter_map(|kind| self.kv.product_class(kind, &self.groups))
            .map(|class| group.regions(class))
            .find(|regions| regions.len() == ranks)?;
        self.kv.region_memory(*regions.get(position)?)
    }

    /// The memories `group` reads blocks of `class` in: its regions and receiving regions.
    fn reading_memories(&self, group: &WorkerGroup, class: u8) -> Vec<&str> {
        let receives = group.receiving_regions(class);
        let mut memories: Vec<&str> = group
            .regions(class)
            .iter()
            .chain(receives)
            .filter_map(|&region| self.kv.region_memory(region))
            .collect();
        memories.sort_unstable();
        memories.dedup();
        memories
    }

    /// Per receiving region (an index into the session's regions), the units the crossing of
    /// `request`'s declared result `at` into `group`, read from the run in region `from` (by its
    /// number), takes there (BP §11 `Replicate`).
    pub(super) fn receiving(
        &self,
        request: &Request,
        (at, group, from): (u32, GroupId, u8),
    ) -> Vec<(usize, u32)> {
        let mut taken = Vec::new();
        let Some(&(phase, kind)) = request.declared(&self.groups).get(at as usize) else {
            return taken;
        };
        let writer = request.placement_of(phase).and_then(|id| self.group(id));
        let (Some(class), Some(reader), Some(writer)) = (
            self.kv.product_class(kind, &self.groups),
            self.group(group),
            writer,
        ) else {
            return taken;
        };
        let from = self
            .kv
            .region_index(from)
            .and_then(|index| u8::try_from(index).ok());
        let Some((from, written)) =
            from.and_then(|from| Some((from, self.kv.region_memory(from)?)))
        else {
            return taken;
        };

        let results = self
            .kv
            .declared_results(request, &self.groups)
            .unwrap_or_default();
        let Some(&(_, _, units)) = results.get(at as usize) else {
            return taken;
        };
        let bytes = u64::from(units).saturating_mul(self.kv.region_unit_bytes(from));

        let receives = reader.receiving_regions(class);
        let mut held: Vec<&str> = writer
            .regions(class)
            .iter()
            .filter_map(|&region| self.kv.region_memory(region))
            .collect();
        held.push(written);
        for memory in self.reading_memories(reader, class) {
            if held.contains(&memory) {
                continue;
            }
            let receive = receives
                .iter()
                .copied()
                .find(|&region| self.kv.region_memory(region) == Some(memory));
            if let Some(receive) = receive {
                let units = bytes.div_ceil(self.kv.region_unit_bytes(receive));
                taken.push((
                    usize::from(receive),
                    u32::try_from(units).unwrap_or(u32::MAX),
                ));
            }
        }
        taken
    }

    /// Whether `group` reads the block that `owner` holds at position `at` of `class` in a
    /// memory its writer writes it in (BP §9, obligation 1).
    pub(super) fn reads_where_written(
        &self,
        owner: OwnerId,
        (class, at): (u8, u32),
        group: GroupId,
    ) -> bool {
        let Some(request) = self.request_of(owner) else {
            return true;
        };
        if request
            .attachment(owner)
            .is_some_and(|(home, _)| home == group)
        {
            return true;
        }
        let crossing = request.crossing_source(at, group);
        let (Some(from), Some(reader)) = (crossing, self.group(group)) else {
            return true;
        };
        let from = self
            .kv
            .region_index(from)
            .and_then(|index| u8::try_from(index).ok());
        let written = from.and_then(|from| self.kv.region_memory(from));
        written.is_none_or(|written| self.reading_memories(reader, class).contains(&written))
    }
}
