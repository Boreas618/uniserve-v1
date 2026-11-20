//! Running-request KV coverage, lookahead allocations, draft-cache ordering, and drain/reserve
//! unit accounting (`specs/scheduler-design.md` §3.4, §3.8, §4.4).

use std::collections::HashSet;

use crate::batch::Phase;
use crate::batch::cache::{CacheGroupKind, LIVE, state_blocks};
use proto::config::SchedulerConfig;
use proto::request::RequestId;
use storage::runtime::GroupId;

use super::super::{Budget, Request, RequestStatus, WorkerGroup};
use super::cache::{Cached, LOW_WATERMARK};
use super::tables::{
    checkpoints, count, first_chunk, group, kept_for, kv_group, kv_worker, longest, needed, reach,
    restored, shapes, state_position, state_shape, transfers, whole_lend,
};
use super::{Kv, Step};

/// The tokens the request's full-attention and sliding-window classes hold blocks for, the
/// least of them: where a call of its target model may write up to (SD §2.2).
pub(super) fn allocated(request: &Request, groups: &[WorkerGroup]) -> u32 {
    shapes(request, groups)
        .iter()
        .enumerate()
        .filter(|(_, (kind, _))| kind.required_rows())
        .filter_map(|(class, &(_, block))| {
            let blocks = request.block_table(class)?;
            Some(blocks.end.saturating_mul(block))
        })
        .min()
        .unwrap_or(u32::MAX)
}

/// The tokens the request's draft class holds blocks for (SD §2.2).
pub(super) fn allocated_draft(request: &Request, groups: &[WorkerGroup]) -> u32 {
    draft_class(request, groups).map_or(0, |(class, block)| {
        let held = request.block_table(class).map_or(0, |blocks| blocks.end);
        held.saturating_mul(block)
    })
}

/// The proposals a verification of the request asks its drafter for, which it writes beyond its
/// own tokens: the deployment's draft count while the draft cache covers the request's tokens.
fn proposals(request: &Request, config: &SchedulerConfig) -> u32 {
    let complete = request.num_draft_tokens() >= request.num_computed_tokens();
    let drafts = u32::try_from(config.draft_tokens).unwrap_or(u32::MAX);
    if complete { drafts } else { 0 }
}

/// Whether the blocks a call of `phase` of `tokens` tokens writes are ones the request holds and
/// may write (SD §3.4, §4.4).
pub(crate) fn holds_blocks_for(
    request: &Request,
    (phase, tokens): (Phase, u32),
    groups: &[WorkerGroup],
    config: &SchedulerConfig,
) -> bool {
    let computed = request.num_computed_tokens();
    let (start, end, draft) = match phase {
        Phase::Prefill | Phase::Decode => (computed, computed.saturating_add(tokens), false),
        Phase::Verify => {
            let end = computed.saturating_add(tokens);
            (
                computed,
                end.saturating_add(proposals(request, config)),
                false,
            )
        }
        Phase::Refill => {
            let start = request.num_draft_tokens();
            (start, start.saturating_add(tokens), true)
        }
        _ => return true,
    };
    let limit = if draft {
        allocated_draft(request, groups)
    } else {
        allocated(request, groups)
    };
    if end > limit {
        return false;
    }

    let writable = shapes(request, groups)
        .iter()
        .enumerate()
        .filter(|(_, (kind, _))| !kind.is_state() && kind.is_draft() == draft)
        .all(|(class, &(_, block))| {
            request
                .block_table(class)
                .is_none_or(|blocks| start / block >= blocks.shared)
        });
    let working = match phase {
        Phase::Verify => 1 + tokens,
        _ => 1,
    };
    writable && holds_state(request, (phase, working), (start, end), groups)
}

/// The recurrent-state part of [`holds_blocks_for`].
fn holds_state(
    request: &Request,
    (phase, working): (Phase, u32),
    (start, end): (u32, u32),
    groups: &[WorkerGroup],
) -> bool {
    let Some((class, block, interval)) = state_shape(request, groups) else {
        return true;
    };
    let Some(blocks) = request.block_table(class) else {
        return false;
    };
    let held = checkpoints(&blocks);

    if request.live() < working {
        return false;
    }

    let seen = request
        .placement_of(phase)
        .is_some_and(|group| request.has_seen_group(group));
    if !seen
        && start > 0
        && restored(request, start, block).is_none_or(|position| !held.contains(&Some(position)))
    {
        return false;
    }
    kept_for(request, phase, (start, end), block, interval).is_none_or(|at| {
        let position = state_position(at, block);
        held.contains(&Some(position)) && position >= blocks.shared
    })
}

/// The tokens of a prefill or refill chunk of at most `tokens` tokens that a model with a
/// recurrent state can run with the checkpoints the request holds.
pub(crate) fn fit_chunk(
    request: &Request,
    phase: Phase,
    tokens: u32,
    groups: &[WorkerGroup],
) -> u32 {
    let start = match phase {
        Phase::Prefill => request.num_computed_tokens(),
        Phase::Refill => request.num_draft_tokens(),
        _ => return tokens,
    };
    let Some((class, block, _)) = state_shape(request, groups) else {
        return tokens;
    };
    let end = start.saturating_add(tokens);
    if end / block * block <= start {
        return tokens;
    }

    let writable = request.block_table(class).and_then(|blocks| {
        let positions = checkpoints(&blocks).into_iter().flatten();
        let ahead = positions.filter(|position| *position >= blocks.shared);
        let boundaries = ahead.map(|position| (position + 1) * block);
        boundaries
            .filter(|boundary| start < *boundary && *boundary <= end)
            .max()
    });
    let fitted = match writable {
        Some(boundary) => end.min(boundary + block - 1) - start,
        None => ((start / block + 1) * block - 1).saturating_sub(start),
    };

    let prompt = request.num_prompt_tokens();
    let last = prompt / block * block;
    let tail = phase == Phase::Prefill
        && transfers(request)
        && start.saturating_add(fitted) >= prompt
        && last < prompt
        && start < last;
    if tail { last - start } else { fitted }
}

/// Where a running token request's next call starts and ends (SD §4.4).
pub(crate) fn next_call(request: &Request, step: &Step) -> Option<(Phase, u32, u32)> {
    let start = request.num_computed_tokens();
    if start < request.num_prompt_tokens() {
        let end = start.saturating_add(first_chunk(request, start, step.budget));
        return Some((Phase::Prefill, start, end));
    }
    if request.reaches_limit() {
        return None;
    }
    if step.config.draft_tokens == 0 {
        return Some((Phase::Decode, start, start.saturating_add(1)));
    }
    let eos = kv_worker(request, step.groups).map_or(&[][..], WorkerGroup::eos_token_ids);
    let verified = 1 + request.drafts(eos) + proposals(request, step.config);
    Some((Phase::Verify, start, start.saturating_add(verified)))
}

/// The `Allocate`s a running token request needs so that the blocks asked for cover its next
/// call and [`LOW_WATERMARK`] blocks beyond it (SD §3.4 `allocate_ahead`, §4.4).
pub(crate) fn ahead(request: &Request, step: &Step) -> Vec<(u8, u32, u32, u32)> {
    let mut asks = Vec::new();
    if request.status() != RequestStatus::Running || request.generation().is_none() {
        return asks;
    }
    let Some((phase, start, end)) = next_call(request, step) else {
        return asks;
    };
    let groups = step.groups;
    let longest = longest(request, groups);
    let drafts = step.config.draft_tokens;
    let state = state_shape(request, groups).map(|(class, block, _)| (class, block));
    let budget = step.budget.tokens;
    let refills = request.placement_of(Phase::Refill).is_some();
    let refill =
        (drafts > 0 && refills && request.num_draft_tokens() < request.refill_end()).then(|| {
            let from = request.refill_start(state);
            (
                from,
                from.saturating_add(request.refill_chunk(budget, state)),
            )
        });
    let refilled = refill.map(|(_, end)| {
        if request.in_flight(Phase::Refill) == 0 {
            return end;
        }
        let held = allocated_draft(request, groups);
        held.saturating_add(budget)
            .min(request.refill_end())
            .max(end)
    });

    for (index, &(kind, block)) in shapes(request, groups).iter().enumerate() {
        let Some(blocks) = request.block_table(index) else {
            continue;
        };
        let Ok(class) = u8::try_from(index) else {
            continue;
        };
        if kind.is_state() {
            let working = state_blocks(u32::try_from(drafts).unwrap_or(u32::MAX));
            if request.live_asked() < working {
                let count = working - request.live_asked();
                asks.push((class, LIVE + request.live_asked(), count, count));
            }
            let target = checkpoint_ahead(request, phase, (start, end), groups);
            let refilled = || {
                let (start, end) = refill?;
                let (position, _) = checkpoint_ahead(request, Phase::Refill, (start, end), groups)?;
                Some((position, false))
            };
            if let Some((position, kept)) = target.or_else(refilled) {
                asks.push((class, position, 1, u32::from(kept)));
            }
            continue;
        }
        let (end, required) = match (kind.is_draft(), refilled) {
            (false, _) => (end, true),
            (true, None) => (end, false),
            (true, Some(end)) => (end, false),
        };
        let written = end.div_ceil(block);
        let wanted = if kind.is_draft() {
            written.saturating_add(LOW_WATERMARK)
        } else {
            reach(end, block, longest)
        };
        if blocks.asked < wanted && (required || drafts > 0) {
            let needed = if required {
                written.saturating_sub(blocks.asked)
            } else {
                0
            };
            asks.push((class, blocks.asked, wanted - blocks.asked, needed));
        }
    }
    asks
}

fn checkpoint_ahead(
    request: &Request,
    phase: Phase,
    (start, end): (u32, u32),
    groups: &[WorkerGroup],
) -> Option<(u32, bool)> {
    let (class, block, interval) = state_shape(request, groups)?;
    let blocks = request.block_table(class)?;
    if blocks.asked > blocks.end || checkpoints(&blocks)[1].is_some() {
        return None;
    }

    let boundary = match phase {
        Phase::Prefill | Phase::Refill => kept_for(request, phase, (start, end), block, interval)?,
        _ => {
            let (mut a, mut b) = (block, interval.max(1));
            while b != 0 {
                (a, b) = (b, a % b);
            }
            let multiple = block / a.max(1) * interval.max(1);
            let next = (start / multiple + 1) * multiple;
            (next <= end.saturating_add(LOW_WATERMARK * block)).then_some(next)?
        }
    };
    let position = state_position(boundary, block);
    let beyond = blocks.first == blocks.end || position >= blocks.end;
    let keeps = kept_for(request, phase, (start, end), block, interval) == Some(boundary);
    beyond.then_some((position, keeps))
}

/// Records that `request` asked for positions `at..at + count` of `class`.
pub(crate) fn count_asked(request: &mut Request, class: u8, at: u32, count: u32) {
    if at >= LIVE {
        request.record_live_asked(at - LIVE, count);
        return;
    }
    request.record_block_asked(usize::from(class), at, count);
}

/// Whether the entries of `request`'s admission hold what its first call needs (SD §3.5).
pub(crate) fn settled(request: &Request, groups: &[WorkerGroup], budget: &Budget) -> bool {
    if request.generation().is_none() {
        return true;
    }
    let hit = request.num_cached_tokens();
    let end = hit.saturating_add(first_chunk(request, hit, budget));
    let interval = state_shape(request, groups).map_or(1, |(_, _, interval)| interval);
    shapes(request, groups)
        .iter()
        .enumerate()
        .filter(|(_, (kind, _))| !kind.is_draft())
        .all(|(class, &(kind, block))| {
            let Some(blocks) = request.block_table(class) else {
                return true;
            };
            let range = needed(kind, block, hit);
            let read = if kind.is_state()
                && whole_lend(request) == Some(hit)
                && !hit.is_multiple_of(block)
            {
                (blocks.first..blocks.end).contains(&state_position(hit, block))
            } else {
                range.is_empty() || (blocks.first <= range.start && range.end <= blocks.shared)
            };
            let tail = hit.is_multiple_of(block)
                || (blocks.shared == hit / block && blocks.end > hit / block);
            let private = if kind.is_state() {
                kept_for(request, Phase::Prefill, (hit, end), block, interval).is_none_or(|at| {
                    checkpoints(&blocks).contains(&Some(state_position(at, block)))
                })
            } else {
                blocks.end >= reach(end, block, longest(request, groups))
            };
            read && tail && private
        })
}

/// The tokens of a settled admission's draft cache: the leading draft blocks its hit pinned.
pub(crate) fn draft_tokens(request: &Request, groups: &[WorkerGroup]) -> u32 {
    draft_class(request, groups).map_or(0, |(class, block)| {
        let shared = request.block_table(class).map_or(0, |table| table.shared);
        shared
            .saturating_mul(block)
            .min(request.num_cached_tokens())
    })
}

/// The class of a token request's draft cache and the tokens of one of its blocks.
pub(crate) fn draft_class(request: &Request, groups: &[WorkerGroup]) -> Option<(usize, u32)> {
    let shapes = shapes(request, groups);
    let class = shapes.iter().position(|(kind, _)| kind.is_draft())?;
    Some((class, shapes[class].1))
}

/// The `running` requests whose draft blocks a shortage of `region` gives up first (SD §4.4).
pub(crate) fn draft_order<'a>(
    running: impl IntoIterator<Item = &'a Request>,
    region: usize,
    groups: &[WorkerGroup],
) -> Vec<RequestId> {
    let mut order: Vec<(u64, RequestId)> = running
        .into_iter()
        .filter(|request| request.status() == RequestStatus::Running && request.idle())
        .filter_map(|request| {
            let (class, _) = draft_class(request, groups)?;
            let group = kv_worker(request, groups)?;
            let class_regions = group.regions(u8::try_from(class).ok()?);
            if !class_regions.iter().any(|&r| usize::from(r) == region) {
                return None;
            }
            let table = request.block_table(class)?;
            let input = request.generation()?;
            let left = u64::try_from(input.max_und_tokens)
                .unwrap_or(u64::MAX)
                .saturating_sub(u64::from(request.generated()));
            (table.first < table.end && table.asked == table.end).then_some((left, request.id()))
        })
        .collect();
    order.sort_unstable();
    order.into_iter().map(|(_, id)| id).collect()
}

/// What the regions hold for running requests (SD §3.8, §4.4).
impl Kv {
    /// Per region (an index into the session's regions), the units `running` requests still
    /// need to reach their next call and the low watermark (SD §4.4 "The admission reserve").
    pub(crate) fn admission_reserve<'a>(
        &self,
        running: impl IntoIterator<Item = &'a Request>,
        step: &Step,
    ) -> Vec<u32> {
        let mut reserve: Vec<u32> = vec![0; self.regions.len()];
        for request in running {
            let Some(group) = kv_group(request, step.groups) else {
                continue;
            };
            let shapes = shapes(request, step.groups);
            for (class, _, count, _) in ahead(request, step) {
                let drafts = shapes
                    .get(usize::from(class))
                    .is_some_and(|(kind, _)| kind.is_draft());
                if !drafts {
                    self.charge_units(&mut reserve, (group, class), (count, 0), step.groups);
                }
            }
        }
        reserve
    }

    /// Per region (an index), the units `running` requests may still take before they end,
    /// beyond the blocks they asked for (SD §3.8).
    pub(crate) fn units_to_end<'a>(
        &self,
        running: impl IntoIterator<Item = &'a Request>,
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        for request in running {
            let (Some(input), Some(group_id)) = (request.generation(), kv_group(request, groups))
            else {
                continue;
            };
            let longest = group(groups, group_id).map_or(u32::MAX, WorkerGroup::max_model_len);
            let left = count(input.max_und_tokens).saturating_sub(request.generated());
            let end = count(request.token_count())
                .saturating_add(left)
                .min(longest);
            let chunk = if request.num_computed_tokens() < request.num_prompt_tokens() {
                first_chunk(request, request.num_computed_tokens(), budget)
            } else {
                1
            };

            for (index, &(kind, block)) in shapes(request, groups).iter().enumerate() {
                let Some(blocks) = request.block_table(index) else {
                    continue;
                };
                let Ok(class) = u8::try_from(index) else {
                    continue;
                };
                let block = block.max(1);
                let most = match kind {
                    CacheGroupKind::Draft => continue,
                    CacheGroupKind::State => 2,
                    CacheGroupKind::SlidingWindow { window } => end
                        .div_ceil(block)
                        .min((window + chunk).div_ceil(block) + 1),
                    CacheGroupKind::Full => end.div_ceil(block),
                };
                let asked = blocks.asked.saturating_sub(blocks.first);
                let ceiling = match kind {
                    CacheGroupKind::State => u32::MAX,
                    _ => longest.div_ceil(block).max(most),
                };
                let need = most
                    .saturating_add(LOW_WATERMARK)
                    .min(ceiling)
                    .saturating_sub(asked);
                self.charge_units(&mut units, (group_id, class), (need, 0), groups);
            }
        }
        units
    }

    /// Per region (an index), the units of the blocks live token `requests`' tables hold or
    /// asked for there (SD §3.8), each shared block counted once per group.
    pub(crate) fn units_asked<'a>(
        &self,
        requests: impl IntoIterator<Item = &'a Request>,
        groups: &[WorkerGroup],
    ) -> Vec<u32> {
        let mut units = vec![0; self.regions.len()];
        let mut read: HashSet<(GroupId, u64)> = HashSet::new();
        for request in requests {
            let (Some(_), Some(group)) = (request.generation(), kv_group(request, groups)) else {
                continue;
            };
            for index in 0..request.block_table_count() {
                let Some(blocks) = request.block_table(index) else {
                    continue;
                };
                let Ok(class) = u8::try_from(index) else {
                    continue;
                };
                let chain = request.class_keys(index);
                let shared = blocks.shared.max(blocks.first).min(blocks.asked);
                let mut held = blocks.asked.saturating_sub(shared);
                for position in blocks.first..shared {
                    let counts = match chain.get(position as usize) {
                        Some(key) if !request.is_unpinned(key) => {
                            read.insert((group, Cached::id(key)))
                        }
                        _ => true,
                    };
                    held += u32::from(counts);
                }
                if shapes(request, groups)
                    .get(index)
                    .is_some_and(|(kind, _)| kind.is_state())
                {
                    held = held.saturating_add(request.live_asked());
                }
                self.charge_units(&mut units, (group, class), (held, 0), groups);
            }
        }
        units
    }
}
