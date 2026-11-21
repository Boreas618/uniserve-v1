//! Completion application, block commits, sliding-window releases, draft eviction, and write
//! policy decisions on [`Kv`].

use std::ops::Range;
use std::time::Instant;

use proto::config::SchedulerConfig;
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, Medium, OwnerId};

use crate::batch::Batch;
use crate::batch::cache::LIVE;
use crate::scheduler::types::{monotonic_nanos, span};
use crate::scheduler::{Blocks, Budget, Request, RequestStatus, WorkerGroup};

use super::cache::LOW_WATERMARK;
use super::tables::*;
use super::{DEVICE, Kv, REMOTE, Step};

impl Kv {
    /// Applies what one response of `request`'s memory requests states of its tables (SD §3.5
    /// `responded`, §4.2), and returns the requests the response calls for, which the caller asks
    /// like the admission's. `Allocated` and `Cloned` hold private entries; `Pinned`, and the
    /// `Loaded` or `Duplicate` that responds to a `Load`'s copy, hold read-only ones, which extend
    /// `shared` only where they continue it: entries beyond a position the hit lost are given up
    /// at once; a `Commit` responded to with `Duplicate` states nothing of them, its block staying private
    /// and held as it was (BP §11). An encoder output the response did not hold is allocated at
    /// once, so that its encode computes it; one it holds has its position. A `Loaded` that
    /// copied nothing holds no entry:
    /// its `Load` comes narrowed to no key ([`super::covered`]), and the positions it named are
    /// missing like those a short pin leaves, for the admission's last round to allocate. A pin
    /// that falls short of what `cache` expected, and the prefetch it calls for, read the
    /// positions it lost from the lower tiers ([`Kv::reread`]).
    pub(crate) fn filled(
        &mut self,
        request: &mut Request,
        (asked, completion): (&runtime::Request, &Completion),
        step: &Step,
    ) -> Vec<runtime::Request> {
        // A handoff's import holds what its lend held (`handoff.rs`).
        if let runtime::Request::Import { owner, tables, .. } = asked {
            return self.imported(request, (*owner, tables), completion, step);
        }
        let groups = step.groups;
        let mut follow = Vec::new();
        let first_required = shapes(request, groups)
            .iter()
            .position(|(kind, _)| kind.required_rows());
        let block = |class: u8| {
            shapes(request, groups)
                .get(usize::from(class))
                .map_or(0, |&(_, b)| b)
        };
        let Some((owner, Some(class), positions)) = span(asked) else {
            let (
                runtime::Request::Prefetch { class, keys, .. },
                Completion::Prefetched { found, .. },
            ) = (asked, completion)
            else {
                return follow;
            };
            let block = block(*class);

            // A prefetch from the remote store of positions within the expected hit is one a
            // short pin called for ([`Kv::reread`]): what it found is loaded at those positions
            // now. One that deepens the hit is loaded by the admission's next round
            // (`missing_requests`).
            let at = request.keys.get(usize::from(*class)).and_then(|chain| {
                let first = keys.first()?;
                chain.iter().position(|key| key == first).map(count)
            });
            if let (Some(owner), Some(at)) = (kv_owner(request), at)
                && (at + 1).saturating_mul(block) <= request.num_cached_tokens
            {
                let found = keys.get(..*found as usize).unwrap_or(keys);
                if !found.is_empty() {
                    follow.push(runtime::Request::Load {
                        owner,
                        class: *class,
                        at,
                        keys: found.to_vec(),
                    });
                }
            }
            return follow;
        };
        let at = positions.start;
        let keys = match asked {
            runtime::Request::Pin { keys, .. } | runtime::Request::Load { keys, .. } => &keys[..],
            _ => &[],
        };
        let group = request
            .attachment(owner)
            .map_or(GroupId(u8::MAX), |(group, _)| group);
        let held = match (asked, completion) {
            // The live block and a verification's are counted apart from the table's positions.
            (_, Completion::Allocated { .. }) if at >= LIVE => {
                request.live = request.live.max(positions.end - LIVE);
                return follow;
            }
            (_, Completion::Allocated { .. } | Completion::Cloned) => {
                raise_end(request, class, positions.end);
                return follow;
            }
            // A copy holds nothing yet: the response to its `Finish` is its result.
            (_, Completion::Copy { .. }) => return follow,
            // The response states one block per leading key it pinned.
            (_, Completion::Pinned { blocks, .. }) => blocks.len(),
            // A load's copy that found its keys cached meanwhile holds them all the same,
            // read-only; a `Commit` responded to with `Duplicate` leaves its block private, held as it was,
            // and states nothing more of the tables.
            (runtime::Request::Load { .. }, Completion::Duplicate) => keys.len(),
            (_, Completion::Loaded) => self
                .expected_hit(keys, group)
                .iter()
                .take_while(|tier| **tier & DEVICE != 0)
                .count(),
            (runtime::Request::Pin { .. } | runtime::Request::Load { .. }, _) => 0,
            _ => return follow,
        };
        let held = count(held);

        // An encoder output is one block at its position. One the response did not hold is
        // allocated, of its declared result's size for a video request's conditioning and of its
        // rows of features for a chat image's. A video request's conditioning a `Pin` found is
        // read from the cached block's one run when it crosses to another process.
        if let Some((index, _)) = self.encoding_at(request, class, at, groups) {
            let pinned = match completion {
                Completion::Pinned { blocks, .. } => blocks
                    .first()
                    .and_then(|runs| runs.first())
                    .map(|run| run.0),
                _ => None,
            };
            if held == 0 {
                let units = self
                    .encoding_size(request, (class, at), group, groups)
                    .unwrap_or(1);
                follow.push(allocate(owner, class, at, 1, units));
            } else {
                if let Some(entry) = request.encodings.get_mut(index) {
                    entry.1 = Some(at);
                }
                let crossings = request.crossings.iter_mut();
                for crossing in crossings.filter(|(position, ..)| *position == at) {
                    crossing.2 = pinned.unwrap_or(crossing.2);
                }
                raise_end(request, class, at.saturating_add(1));
            }
            return follow;
        }

        let loaded = matches!(completion, Completion::Loaded | Completion::Duplicate);
        let tokens = block(class).saturating_mul(held);
        let state = state_shape(request, groups).map(|(state, _, _)| state);
        let draft =
            draft_class(request, groups).is_some_and(|(draft, _)| draft == usize::from(class));
        let read = count(keys.len());
        let expected = request.num_cached_tokens;
        let allocated_first_chunk = request.status == RequestStatus::WaitingForRemoteKvs
            && request.queued
            && (request.live_asked > 0
                || shapes(request, groups).iter().zip(&request.blocks).any(
                    |(&(kind, block), table)| {
                        !kind.is_optional()
                            && !kind.is_overwrite()
                            && table.asked > expected.div_ceil(block)
                    },
                ));
        let draft_block = block(class);
        let draft_wanted =
            (draft && step.config.draft_tokens > 0 && allocated_first_chunk).then(|| {
                let end = expected.saturating_add(first_chunk(request, expected, step.budget));
                end.div_ceil(draft_block) + LOW_WATERMARK
            });
        let Some(blocks) = request.blocks.get_mut(usize::from(class)) else {
            return follow;
        };
        let continued = at == blocks.shared;
        if continued {
            blocks.shared = at.saturating_add(held);
            blocks.end = blocks.end.max(blocks.shared);
            // A recurrent-state base not found leaves the table its checkpoint ahead, or nothing.
            if held == 0 && state == Some(usize::from(class)) && at == blocks.first {
                let first = if blocks.asked > at + 1 {
                    blocks.asked - 1
                } else {
                    blocks.asked
                };
                (blocks.first, blocks.shared) = (first, first);
                blocks.end = blocks.end.max(first);
            }
            if loaded && first_required == Some(usize::from(class)) {
                request.num_host_tokens = request.num_host_tokens.saturating_add(tokens);
            }
            // A draft cache whose read fell short grows from what it holds: its blocks are
            // outside admission, which settles without them, so no later round asks for the
            // positions the read lost, and a block allocated past them would leave a gap.
            if draft && held < read && blocks.asked == at.saturating_add(read) {
                blocks.asked = blocks.end;
            }
            // Once a draft cache's pin covers the expected hit during an admission whose first
            // chunk was already asked, allocate its private blocks for that chunk before the
            // request runs: a model with a recurrent state cannot refill a draft cache that fell
            // behind on its first prefill.
            if let Some(wanted) = draft_wanted
                && held == read
                && blocks.asked == blocks.end
                && blocks.end == expected / draft_block
                && wanted > blocks.asked
            {
                let count = wanted - blocks.asked;
                follow.push(allocate(owner, class, blocks.asked, count, 0));
                blocks.asked = wanted;
            }
        } else if held > 0 {
            follow.push(release(owner, class, at, held));
            let released = keys.get(..held as usize).unwrap_or_default().to_vec();
            self.unpin(Some(request), &released, groups);
        }

        if let Completion::Pinned { host, .. } = completion
            && continued
            && held < read
        {
            let lost = keys.get(held as usize..).unwrap_or_default();
            let from = at.saturating_add(held);
            follow.extend(self.reread(request, (owner, class, from), lost, *host, step));
        }
        follow
    }

    /// The requests that read again the positions from `at` on of class `class` of `request`'s
    /// admission, whose `keys` a pin did not find valid in the owner's group (SD §4.4 "Pins,
    /// loads, clones and prefetches", BP §12.1): a `Load` of the leading `host` of them, which
    /// the pin's response found on the host; when it found none there, a `Prefetch` from the
    /// remote store of the leading ones `cache` holds there, when they are at least the policy's
    /// `prefetch_min_tokens`, whose response loads what it found ([`Kv::filled`]). The positions
    /// they do not fill are allocated by the admission's last round, from the hit the responses
    /// support. Nothing for a recurrent state or the draft cache, or for a request that is not an
    /// admission.
    fn reread(
        &self,
        request: &Request,
        (owner, class, at): (OwnerId, u8, u32),
        keys: &[Key],
        host: u32,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let admitting = request.queued && request.status == RequestStatus::WaitingForRemoteKvs;
        let (Some(&(kind, block)), Some(group)) = (
            shapes(request, step.groups).get(usize::from(class)),
            kv_group(request, step.groups),
        ) else {
            return Vec::new();
        };
        if !admitting || keys.is_empty() || kind.is_overwrite() || kind.is_optional() {
            return Vec::new();
        }

        if host > 0 {
            let keys = keys.get(..host as usize).unwrap_or(keys);
            return vec![runtime::Request::Load {
                owner,
                class,
                at,
                keys: keys.to_vec(),
            }];
        }
        let stored = self
            .expected_hit(keys, group)
            .iter()
            .take_while(|tier| **tier & REMOTE != 0)
            .count();
        let tokens = count(stored).saturating_mul(block);
        if stored == 0 || tokens < step.prefetch_min_tokens.max(1) {
            return Vec::new();
        }
        let wait = step.config.copy_timeout(tokens).as_nanos();
        let deadline =
            monotonic_nanos(Instant::now()).saturating_add(u64::try_from(wait).unwrap_or(u64::MAX));
        vec![runtime::Request::Prefetch {
            group,
            class,
            units: 0,
            keys: keys[..stored].to_vec(),
            deadline,
        }]
    }

    /// One more round of `request`'s admission, once every response arrived and its entries do not
    /// hold its first call ([`settled`]); the requests to ask, in order (SD §3.5
    /// `allocate_admission`, §4.4). After a round that allocated nothing because it prefetched,
    /// the round asks again for the hit `cache` now expects, beyond what the request holds, and
    /// for the blocks of its first chunk. Otherwise the hit is final: the deepest boundary, at
    /// most the expected hit, whose blocks the read-only entries hold (the cloned partial last
    /// block included where every class holds it); the read-only entries beyond it are given up,
    /// and every position of the first chunk and the low watermark that no entry holds is
    /// allocated.
    pub(crate) fn missing_requests(
        &mut self,
        request: &mut Request,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let groups = step.groups;
        let mut asks = Vec::new();
        if request.generation().is_none() {
            return asks;
        }
        let (Some(owner), Some(group)) = (kv_owner(request), kv_group(request, groups)) else {
            return asks;
        };
        let shapes = shapes(request, groups).to_vec();
        let expected = request.num_cached_tokens;
        let block_step = super::tables::step(&shapes);
        let mut blocks = request.blocks.clone();
        let mut unpinned = Vec::new();

        // Whether an earlier round asked for the first chunk's blocks: a class's positions asked
        // reach beyond what the expected hit reads.
        let allocated = shapes
            .iter()
            .zip(&blocks)
            .find(|((kind, _), _)| !kind.is_optional())
            .is_some_and(|(&(_, block), table)| table.asked > expected.div_ceil(block));
        let cloned = !expected.is_multiple_of(block_step);

        let hit = if !allocated && !cloned {
            let (hit, outlooks) = self.lookup(request, (group, false), groups, step.budget);
            for (index, (outlook, table)) in outlooks.iter().zip(blocks.iter_mut()).enumerate() {
                // What the request holds that the new hit does not continue is given up.
                let continues = outlook.first == table.first && table.shared <= outlook.shared;
                if table.shared > table.first && !continues {
                    let held = table.first..table.shared;
                    give_up(
                        request,
                        (owner, index, held, table.shared),
                        &mut asks,
                        &mut unpinned,
                    );
                    *table = run(outlook.first, outlook.first, outlook.first);
                } else {
                    // Every response arrived: nothing beyond what it holds is held or asked.
                    table.end = table.shared;
                    table.asked = table.shared;
                }
            }
            let round = (&mut blocks[..], &mut asks);
            self.read_asks(request, (owner, group, hit), &outlooks, round, groups);
            self.first_call_asks(request, (owner, hit), (&mut blocks, &mut asks), step);
            hit
        } else {
            let hit = self.supported(
                request,
                (&blocks, expected, block_step),
                groups,
                step.budget,
            );
            let round = (&mut blocks[..], &mut asks, &mut unpinned);
            finalize(request, (owner, expected, hit), round, step);
            hit
        };

        self.unpin(Some(request), &unpinned, groups);
        request.blocks = blocks;
        request.num_cached_tokens = hit;
        request.num_host_tokens = request.num_host_tokens.min(hit);
        asks
    }

    /// The deepest hit of `request`, at most `expected`, whose blocks the read-only entries of
    /// `blocks` hold in every cache class but the draft cache and with which its admission holds
    /// no more than the regions' capacity alone ([`Kv::holds_alone`]): `expected` itself when it
    /// ends in a partial block every class cloned, else a multiple of `step`.
    fn supported(
        &self,
        request: &Request,
        (blocks, expected, step): (&[Blocks], u32, u32),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> u32 {
        let shapes = shapes(request, groups);
        let holds = |boundary: u32, tail: bool| {
            let read = shapes.iter().zip(blocks).all(|(&(kind, block), table)| {
                let range = needed(kind, block, boundary);
                let read =
                    range.is_empty() || (table.first <= range.start && range.end <= table.shared);
                let clone = !tail
                    || boundary.is_multiple_of(block)
                    || (table.shared == boundary / block && table.end > boundary / block);
                kind.is_optional() || (read && clone)
            });
            read && self.holds_alone(request, boundary, groups, budget)
        };
        if !expected.is_multiple_of(step) && holds(expected, true) {
            return expected;
        }
        (1..=expected / step)
            .rev()
            .map(|boundary| boundary * step)
            .find(|&boundary| holds(boundary, false))
            .unwrap_or(0)
    }
}

/// Grows a table's `end` to `end`, as a response that holds private entries does.
fn raise_end(request: &mut Request, class: u8, end: u32) {
    if let Some(blocks) = request.blocks.get_mut(usize::from(class)) {
        blocks.end = blocks.end.max(end);
    }
}

/// Whether the entries of `request`'s admission hold what its first call needs (SD §3.5), once
/// every response arrived: per cache class but the draft cache, the read-only blocks its hit reads
/// with the partial last block it cloned, the private blocks of its first chunk and the low
/// watermark, and the checkpoint the chunk keeps. A video request's blocks are all or none.
/// False while a later round is due ([`Kv::missing_requests`]).
pub(crate) fn settled(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    if request.generation().is_none() {
        return true;
    }
    let hit = request.num_cached_tokens;
    let end = hit.saturating_add(first_chunk(request, hit, budget));
    let interval = state_shape(request, groups).map_or(1, |(_, _, interval)| interval);
    let group_shapes = shapes(request, groups);
    if request.blocks.len() < group_shapes.len() {
        return false;
    }
    let shapes = group_shapes.iter().zip(&request.blocks);
    shapes
        .filter(|((kind, _), _)| !kind.is_optional())
        .all(|(&(kind, block), blocks)| {
            let range = needed(kind, block, hit);
            let read = if kind.is_overwrite()
                && whole_lend(request) == Some(hit)
                && (!hit.is_multiple_of(block) || !keyed(request))
            {
                // A handoff's continuation reads the checkpoint its import brought, of the state
                // after the lend's tokens: committed under its key only for keyed prompts at a
                // block boundary, and the request's own otherwise.
                (blocks.first..blocks.end).contains(&state_position(hit, block))
            } else {
                range.is_empty() || (blocks.first <= range.start && range.end <= blocks.shared)
            };
            let tail = hit.is_multiple_of(block)
                || (blocks.shared == hit / block && blocks.end > hit / block);
            let private = if kind.is_overwrite() {
                kept_for(request, "prefill", (hit, end), block, interval)
                    .is_none_or(|at| checkpoints(blocks).contains(&Some(state_position(at, block))))
            } else {
                blocks.end >= reach(end, block, longest(request, groups))
            };
            read && tail && private
        })
}

/// The tokens of a settled admission's draft cache: the leading draft blocks its hit pinned,
/// within the hit (SD §4.4, the draft cache as full attention over the draft tokens), from which
/// its `num_draft_tokens` starts.
pub(crate) fn draft_tokens(request: &Request, groups: &[WorkerGroup]) -> u32 {
    draft_class(request, groups).map_or(0, |(class, block)| {
        let shared = request.blocks.get(class).map_or(0, |table| table.shared);
        shared.saturating_mul(block).min(request.num_cached_tokens)
    })
}

/// The final round of an admission whose hit is `hit`, `expected` before (SD §4.4 "Pins, loads,
/// clones and prefetches"), per cache class: the read-only entries outside what the hit reads
/// are given up; a recurrent-state table keeps the checkpoint the hit ends at and the one its
/// first chunk keeps; and every position from the hit to the first chunk and the low watermark
/// that holds no private entry (the clone of the expected partial last block, or what an earlier
/// round allocated from the expected hit on) is allocated; the draft cache keeps its read-only
/// entries within the hit and is allocated again over the first chunk. Fills `unpinned` with the
/// keys of the shared entries given up.
fn finalize(
    request: &Request,
    (owner, expected, hit): (OwnerId, u32, u32),
    (blocks, asks, unpinned): (&mut [Blocks], &mut Vec<runtime::Request>, &mut Vec<Key>),
    step: &Step,
) {
    let groups = step.groups;
    let end = hit.saturating_add(first_chunk(request, hit, step.budget));
    let interval = state_shape(request, groups).map_or(1, |(_, _, interval)| interval);
    let shapes = shapes(request, groups).iter().zip(blocks.iter_mut());
    for (index, (&(kind, block), table)) in shapes.enumerate() {
        let Ok(class) = u8::try_from(index) else {
            continue;
        };

        if kind.is_overwrite() {
            let [base, ahead] = checkpoints(table);
            let start = hit.checked_div(block).and_then(|end| end.checked_sub(1));
            let keep = base.filter(|base| Some(*base) == start && table.shared > *base);
            let wanted = kept_for(request, "prefill", (hit, end), block, interval)
                .map(|at| state_position(at, block));
            // The first chunk keeps its checkpoint into a private block: a held one at that
            // position serves only when private, and a read-only one there (a checkpoint the
            // expected hit pinned beyond the hit that holds) is given up and allocated again.
            let private = wanted.filter(|position| {
                [base, ahead].contains(&Some(*position)) && *position >= table.shared
            });
            for position in [base, ahead].into_iter().flatten() {
                if Some(position) != keep && Some(position) != private {
                    let range = position..position + 1;
                    give_up(request, (owner, index, range, table.shared), asks, unpinned);
                }
            }
            // The base the hit restores, then the checkpoint the first chunk keeps.
            *table = keep.map_or_else(Blocks::default, |base| run(base, base + 1, base + 1));
            if let Some(position) = wanted {
                if private.is_some() {
                    let first = keep.unwrap_or(position);
                    *table = run(first, table.shared.max(first), position + 1);
                } else {
                    asks.push(allocate(owner, class, position, 1, 0));
                    ask(table, position, 1);
                }
            }
            continue;
        }

        // The read-only entries the hit reads, and those outside it given up; the draft cache
        // gives up its private entries too, and holds the first chunk again from the end of its
        // read-only ones.
        let keep = if kind.is_optional() {
            0..table.shared.min(hit / block)
        } else {
            needed(kind, block, hit)
        };
        let read = table.first..table.shared;
        let held = if kind.is_optional() {
            table.end.max(read.end)
        } else {
            read.end
        };
        let (before, beyond) = (
            read.start..keep.start.min(read.end),
            keep.end.max(read.start)..held,
        );
        give_up(request, (owner, index, before, read.end), asks, unpinned);
        give_up(request, (owner, index, beyond, read.end), asks, unpinned);
        if kind.is_optional() {
            *table = run(0, keep.end, keep.end);
            let reach = end.div_ceil(block) + LOW_WATERMARK;
            if step.config.draft_tokens > 0 && reach > keep.end {
                asks.push(allocate(owner, class, keep.end, reach - keep.end, 0));
                table.asked = reach;
            }
            continue;
        }

        // The private entries held from the expected hit on.
        let clone = expected / block;
        let held = if !expected.is_multiple_of(block) {
            if table.end > clone {
                clone..clone + 1
            } else {
                clone..clone
            }
        } else {
            let from = expected.div_ceil(block);
            from..table.end.max(from)
        };
        // Up to the first chunk and the low watermark, and up to the blocks held beyond them, so
        // that the private entries are one run.
        let reach = reach(end, block, longest(request, groups));
        let wanted = hit / block..if held.is_empty() {
            reach
        } else {
            reach.max(held.start)
        };
        table.first = keep.start;
        table.shared = keep.end;
        table.end = if held.is_empty() {
            keep.end
        } else {
            keep.end.max(held.end)
        };
        // Every response from earlier rounds has arrived, so nothing past `table.end` remains
        // asked; leaving a stale higher `asked` from a dropped read causes subsequent growth to
        // allocate past the end and leave an unallocated hole in the table (A4).
        table.asked = table.end;
        for missing in [
            wanted.start..held.start.min(wanted.end),
            held.end.max(wanted.start)..wanted.end,
        ] {
            if missing.start < missing.end {
                let count = missing.end - missing.start;
                asks.push(allocate(owner, class, missing.start, count, 0));
                table.asked = table.asked.max(missing.end);
            }
        }
    }
}

/// Gives up positions `range` of a request's class `class` by one `Release`; the keys of the
/// read-only entries among them, those before `shared`, join `unpinned`, to leave the request's
/// holds in `cache`.
fn give_up(
    request: &Request,
    (owner, class, range, shared): (OwnerId, usize, Range<u32>, u32),
    asks: &mut Vec<runtime::Request>,
    unpinned: &mut Vec<Key>,
) {
    let Ok(number) = u8::try_from(class) else {
        return;
    };
    if range.is_empty() {
        return;
    }
    let keys = request.keys.get(class).map_or(&[][..], Vec::as_slice);
    let read_only = range.start as usize..(range.end.min(shared) as usize).min(keys.len());
    unpinned.extend_from_slice(keys.get(read_only).unwrap_or_default());
    asks.push(release(owner, number, range.start, range.end - range.start));
}

/// The checkpoint position the call of `batch`'s row `row`, which started at cache position
/// `start`, kept the recurrent state at: the row's `checkpoints` boundary (`rows.rs`), when the
/// call's tokens from `start` reached it and the tokens it committed reach it. A call behind a
/// verification in flight states the boundary any of its bases keeps and keeps it from the base
/// it started at only where its tokens reach it ([`kept_behind`]), so `start` is the call's own,
/// not the base it was stated at. A verification keeps the state after its tokens up to the
/// boundary, its drafts among them, before it learns which drafts are accepted: when it rejects a
/// draft before the boundary, the checkpoint holds the state of tokens the request does not have,
/// so it is neither committed nor counted as written, and the entry stays writable for the call
/// that next reaches the boundary, which keeps it again.
fn kept_by(
    request: &Request,
    (batch, row, start): (&Batch, usize, u32),
    groups: &[WorkerGroup],
) -> Option<u32> {
    let (_, block, _) = state_shape(request, groups)?;
    let boundary = u32::try_from(*batch.columns.checkpoints.get(row)?).ok()?;
    let committed = request.landed_tokens();
    // The state a handoff keeps at its prompt's end ends no block: it is lent, never committed
    // under a block's key.
    if boundary <= start || boundary > committed || !boundary.is_multiple_of(block) {
        return None;
    }
    (boundary / block).checked_sub(1)
}

/// What a call's output leaves a request's tables to do (SD §3.7, §4.4 "Giving up behind",
/// "Commit", "The write policy", "Drafts first").
impl Kv {
    /// The `Commit`s of the blocks the output of `request`'s call in `batch`'s row `row` showed
    /// full, when the request's keys are given (SD §3.7, §4.4 "Commit"): per class, in index
    /// order from `shared`, every complete block of the tokens written (of the draft cache's, for
    /// the draft class) and the recurrent-state checkpoint the call kept, each under its key with
    /// the class's block size. The caller submits each, whose workers mark the entry read-only
    /// and stamp it; `shared` rises now.
    pub(crate) fn commit_filled(
        &mut self,
        request: &mut Request,
        call: (&Batch, usize, u32),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<runtime::Request> {
        self.extend_keys(request, groups);
        if !writes(request, groups, budget) {
            return Vec::new();
        }
        let checkpoint = kept_by(request, call, groups);
        let commits = self.commits(request, checkpoint, false, groups);
        self.hand_commits(request, commits, groups)
    }

    /// The `Commit`s of what a request that leaves as migratable holds and its continuation
    /// reads, once no call of it is in flight and before its owners' `Detach` (SD §3.7 `free`,
    /// §4.3): every complete block not committed yet and each full-attention and sliding-window
    /// class's partial last block under its tail key, whatever the write switches say; and its
    /// recurrent-state base, when the target wrote it and no refill lags behind it. A request
    /// whose blocks have no keys commits nothing.
    pub(crate) fn commit_tails(
        &mut self,
        request: &mut Request,
        groups: &[WorkerGroup],
        config: &SchedulerConfig,
    ) -> Vec<runtime::Request> {
        self.extend_keys(request, groups);
        if !keyed(request) {
            return Vec::new();
        }
        let base = state_shape(request, groups).and_then(|(class, block, _)| {
            let [base, _] = checkpoints(request.blocks.get(class)?);
            let boundary = (base? + 1) * block;
            let lagging =
                config.draft_tokens > 0 && request.num_draft_tokens < request.landed_tokens();
            let refilled = !lagging || boundary <= request.num_draft_tokens;
            (boundary <= request.num_computed_tokens && refilled).then_some(base?)
        });
        let commits = self.commits(request, base, true, groups);
        self.hand_commits(request, commits, groups)
    }

    /// The commits of [`Kv::commit_filled`] and, with `tails`, of [`Kv::commit_tails`]: per
    /// class the class, the position, the key and the tokens.
    fn commits(
        &self,
        request: &Request,
        checkpoint: Option<u32>,
        tails: bool,
        groups: &[WorkerGroup],
    ) -> Vec<(u8, u32, Key, u16)> {
        let visible = request.landed_tokens();
        let mut commits = Vec::new();
        let classes = shapes(request, groups).iter().zip(&request.blocks);
        for (index, (&(kind, block), table)) in classes.enumerate() {
            let (Ok(class), Some(keys)) = (u8::try_from(index), request.keys.get(index)) else {
                continue;
            };
            let tokens = u16::try_from(block).unwrap_or(u16::MAX);
            if kind.is_overwrite() {
                let held = checkpoint.filter(|position| {
                    *position >= table.shared && checkpoints(table).contains(&Some(*position))
                });
                if let Some((position, key)) = held.and_then(|p| Some((p, *keys.get(p as usize)?)))
                {
                    commits.push((class, position, key, tokens));
                }
                continue;
            }

            // A request that leaves as migratable comes back with its tokens as its prompt and
            // computes the last of them again to sample, so it looks its blocks up to the token
            // before its last (SD §4.4 "The hit": a partial last block ends at most at
            // `prompt_len - 1`); a decode in flight as it left wrote that last token's entry,
            // which no lookup reaches. Its blocks are committed as it looks them up.
            let written = if kind.is_optional() {
                request.num_draft_tokens
            } else if tails {
                visible.min(count(request.token_ids.len()).saturating_sub(1))
            } else {
                visible
            };
            let from = table.shared.max(table.first);
            let complete = (written / block).min(table.end).min(count(keys.len()));
            for position in from..complete {
                commits.push((class, position, keys[position as usize], tokens));
            }
            let (full, rest) = (written / block, written % block);
            if tails
                && kind.required_rows()
                && rest > 0
                && full == complete.max(from)
                && full < table.end
                && let Some(key) = self.tail_key(request, (index, written), groups)
            {
                commits.push((class, full, key, u16::try_from(rest).unwrap_or(u16::MAX)));
            }
        }
        commits
    }

    /// The `Commit`s of `request`'s `commits`, raising `shared` over each. The full pages of the
    /// request's first full-attention class are offered to its KV events with their tokens
    /// (`super::super::events`).
    fn hand_commits(
        &mut self,
        request: &mut Request,
        commits: Vec<(u8, u32, Key, u16)>,
        groups: &[WorkerGroup],
    ) -> Vec<runtime::Request> {
        let Some(owner) = kv_owner(request) else {
            return Vec::new();
        };
        if self.events.publishing() {
            let shapes = shapes(request, groups);
            let published = shapes
                .iter()
                .position(|(policy, _)| policy.is_full_history());
            let isolation = request
                .generation()
                .and_then(|input| input.cache.isolation_key);
            for &(class, at, key, tokens) in &commits {
                let Some(published) = published.filter(|&index| index == usize::from(class)) else {
                    continue;
                };
                let block = shapes[published].1;
                if u32::from(tokens) != block {
                    continue;
                }
                let keys = request.keys.get(published);
                let previous = at
                    .checked_sub(1)
                    .and_then(|previous| keys?.get(previous as usize));
                self.events.offer(
                    key,
                    previous,
                    at as usize,
                    block as usize,
                    &request.token_ids,
                    isolation,
                );
            }
        }
        let mut asks = Vec::with_capacity(commits.len());
        for (class, at, key, tokens) in commits {
            asks.push(commit(owner, class, at, key, tokens));
            if let Some(table) = request.blocks.get_mut(usize::from(class)) {
                table.shared = table.shared.max(at + 1);
            }
        }
        asks
    }

    /// The `Commit` of the encoder output the call in `batch`'s row `row` computed, when the
    /// request writes cached outputs (SD §3.7, §4.3), under its key with its rows as tokens;
    /// either way the request holds it at its position from now on. The output is the one result
    /// the row writes after those it reads: a chat image's encoding writes its encoder input's
    /// output, and a video request's text encoding its conditioning, which a video request that
    /// names no digests has no key for and keeps private.
    pub(crate) fn commit_encoding(
        &self,
        request: &mut Request,
        (batch, row): (&Batch, usize),
        groups: &[WorkerGroup],
    ) -> Option<runtime::Request> {
        let written = batch
            .media
            .get(row)
            .and_then(|media| media.results.get(media.reads as usize));
        let (Some(&at), Some(owner)) = (written, request.owner_on(batch.function.as_ref())) else {
            return None;
        };
        let class = if request.is_video() {
            self.conditioning_class(groups)
        } else {
            self.encoder_class(request, groups)
        }?;
        let (index, rows) = self.encoding_at(request, class, at, groups)?;
        let &(key, _) = request.encodings.get(index)?;
        // A video request names the digests that key its conditioning to have it found and kept.
        let writes = request.generation().is_none_or(|input| input.cache.write);
        if let Some(table) = request.blocks.get_mut(usize::from(class))
            && writes
        {
            table.shared = table.shared.max(at + 1);
        }
        // An output not committed is the request's own: `cache` counts no hold of it.
        if !writes {
            request.unpinned.push(key);
        }
        if let Some(entry) = request.encodings.get_mut(index) {
            entry.1 = Some(at);
        }
        let tokens = u16::try_from(rows).unwrap_or(u16::MAX);
        writes.then(|| commit(owner, class, at, key, tokens))
    }

    /// The `Release`s of what no later call of `request` reads, after the output of its call in
    /// `batch`'s row `row` (SD §4.4 "Giving up behind", `S/kv_cache/mod.rs:2427-2445`): a sliding
    /// window the blocks entirely before `visible - window`; a recurrent-state table, once the
    /// call wrote the checkpoint ahead of its base, its base, unless a refill continues from the
    /// base, which then stays while a checkpoint the target wrote is given up. A full-attention
    /// table keeps everything.
    pub(crate) fn give_up_behind(
        &mut self,
        request: &mut Request,
        call: (&Batch, usize, u32),
        (groups, config): (&[WorkerGroup], &SchedulerConfig),
    ) -> Vec<runtime::Request> {
        let Some(owner) = kv_owner(request) else {
            return Vec::new();
        };
        let batch = call.0;
        let visible = request.landed_tokens();
        let written = kept_by(request, call, groups);
        let lagging = config.draft_tokens > 0 && request.num_draft_tokens < request.landed_tokens();

        let (mut asks, mut unpinned) = (Vec::new(), Vec::new());
        let mut tables = request.blocks.clone();
        for (index, (&(policy, block), table)) in shapes(request, groups)
            .iter()
            .zip(tables.iter_mut())
            .enumerate()
        {
            if let Some(window) = policy.window() {
                let bound = (visible.saturating_sub(window) / block).min(table.end);
                if bound > table.first {
                    let behind = table.first..bound;
                    let given = (owner, index, behind, table.shared);
                    give_up(request, given, &mut asks, &mut unpinned);
                    table.first = bound;
                    table.shared = table.shared.max(bound);
                }
            } else if policy.is_overwrite() {
                let [Some(base), Some(ahead)] = checkpoints(table) else {
                    continue;
                };
                if written != Some(ahead) {
                    continue;
                }
                let continues = batch.function.as_ref() != "refill"
                    && lagging
                    && request.num_draft_tokens == (base + 1) * block;
                if continues {
                    let given = (owner, index, ahead..ahead + 1, table.shared);
                    give_up(request, given, &mut asks, &mut unpinned);
                    table.end = base + 1;
                    table.asked = table.end;
                    table.shared = table.shared.min(table.end);
                } else {
                    let given = (owner, index, base..base + 1, table.shared);
                    give_up(request, given, &mut asks, &mut unpinned);
                    table.first = ahead;
                    table.shared = table.shared.max(ahead);
                }
            }
        }

        request.blocks = tables;
        self.unpin(Some(request), &unpinned, groups);
        asks
    }

    /// What the write policy stores once request `asked` was responded to with `completion` (SD §4.4 "The
    /// write policy", `S/kv_cache/offload.rs:57-80`, `:880-904`): a `Committed` block of a
    /// full-attention class, or of a sliding window that lies in the window before an aligned
    /// boundary, is stored to the host by a group whose memory holds its device copy (the first
    /// that stamped the `Commit`, whose table held the entry), when that group's deployment has a
    /// host tier, the step's values keep it on and the class has a host region; a host `Stored`
    /// is stored on to the remote store when the deployment has one. A block is offered once: a
    /// `Full` or a `Duplicate` stores nothing.
    ///
    /// `holder` is the request of the owner `asked` acts for: a block whose `Committed` arrives
    /// after its owner's `Detach` (a migratable request's tails and last blocks, committed as it
    /// leaves) is stored as any other, its request gone: a sliding window's block is then judged
    /// by the aligned boundaries alone, its prompt's being unknown.
    pub(crate) fn write_policy(
        &self,
        (asked, completion): (&runtime::Request, &Completion),
        holder: Option<&Request>,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Option<runtime::Request> {
        match (asked, completion) {
            (
                runtime::Request::Commit {
                    class,
                    at,
                    key,
                    after,
                    ..
                },
                Completion::Committed,
            ) => {
                let &(stamped, _) = after.first()?;
                let capacity = &group(groups, stamped)?.capacity;
                let kv = capacity.kv_cache.as_ref()?;
                self.classes.get(usize::from(*class))?.host?;
                let shapes = &capacity.cache_groups;
                let &(policy, block) = shapes.get(usize::from(*class))?;
                let prompt = holder.map(|request| request.num_prompt_tokens);
                // The step's values switch the host tier off where the epoch opened it.
                let tier = kv.host_tier && budget.host_tier;
                let stores = if policy.is_full_history() {
                    tier
                } else if let Some(window) = policy.window() {
                    tier && before_boundary(shapes, kv, prompt, *at, block, window)
                } else {
                    false
                };
                stores.then(|| runtime::Request::Store {
                    group: stamped,
                    keys: vec![*key],
                    tier: Medium::Host,
                })
            }
            (
                runtime::Request::Store {
                    group: storing,
                    keys,
                    tier: Medium::Host,
                },
                Completion::Stored { .. },
            ) => {
                let remote = group(groups, *storing)
                    .and_then(|group| group.capacity.kv_cache.as_ref())
                    .is_some_and(|kv| kv.mooncake.is_some());
                (remote && !keys.is_empty()).then(|| runtime::Request::Store {
                    group: *storing,
                    keys: keys.clone(),
                    tier: Medium::Remote,
                })
            }
            _ => None,
        }
    }

    /// The `Release` of `request`'s whole draft table: its draft cache is empty from now on, and
    /// its table starts again at the first block its next call needs (SD §4.2). Returns the
    /// release, per region the units it frees once the buffer pool reclaims them, and the blocks
    /// given up; `None` for a request with no draft table.
    pub(crate) fn give_up_draft(
        &mut self,
        request: &mut Request,
        groups: &[WorkerGroup],
    ) -> Option<(Vec<runtime::Request>, Vec<u32>, u32)> {
        let (owner, group) = (kv_owner(request)?, kv_group(request, groups)?);
        let (index, _) = draft_class(request, groups)?;
        let table = *request.blocks.get(index)?;
        let mut freed = vec![0; self.regions.len()];
        let (mut asks, mut unpinned) = (Vec::new(), Vec::new());
        let held = table.first..table.end;
        give_up(
            request,
            (owner, index, held, table.shared),
            &mut asks,
            &mut unpinned,
        );
        if let Ok(class) = u8::try_from(index) {
            let blocks = table.end - table.first;
            self.charge_units(&mut freed, (group, class), (blocks, 0), groups);
        }

        request.blocks[index] = Blocks::default();
        request.num_draft_tokens = 0;
        self.unpin(Some(request), &unpinned, groups);
        Some((asks, freed, table.end.saturating_sub(table.first)))
    }
}

/// The `running` requests whose draft blocks a shortage of `region` (an index) gives up first,
/// in the order it gives them up (SD §4.4 "Drafts first", `S/speculation.rs:474-525`): those
/// running with no call in flight whose draft table holds blocks in the region and asks for none
/// it does not hold, the fewest tokens left to generate first.
pub(crate) fn draft_order<'a>(
    running: impl IntoIterator<Item = &'a Request>,
    region: usize,
    groups: &[WorkerGroup],
) -> Vec<RequestId> {
    let mut order: Vec<(u64, RequestId)> = running
        .into_iter()
        .filter(|request| request.status == RequestStatus::Running && request.idle())
        .filter_map(|request| {
            let (class, _) = draft_class(request, groups)?;
            let group = kv_worker(request, groups)?;
            let class_regions = group.regions(u8::try_from(class).ok()?);
            if !class_regions.iter().any(|&r| usize::from(r) == region) {
                return None;
            }
            let table = request.blocks.get(class)?;
            let input = request.generation()?;
            let left = u64::try_from(input.max_und_tokens)
                .unwrap_or(u64::MAX)
                .saturating_sub(u64::from(request.generated()));
            (table.first < table.end && table.asked == table.end).then_some((left, request.id))
        })
        .collect();
    order.sort_unstable();
    order.into_iter().map(|(_, id)| id).collect()
}
