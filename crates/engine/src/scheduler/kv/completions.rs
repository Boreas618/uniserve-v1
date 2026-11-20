//! Buffer-pool completion updates on request tables, follow-up admission rounds, commits,
//! releases, write policy, and draft release (`specs/scheduler-design.md` §3.5, §3.7, §4.4).

use std::ops::Range;
use std::time::Instant;

use crate::batch::cache::{CacheGroupKind, LIVE};
use crate::batch::{Batch, Phase};
use proto::config::SchedulerConfig;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId, Tier};

use super::super::{Blocks, Budget, Request, WorkerGroup, monotonic_nanos};
use super::cache::LOW_WATERMARK;
use super::running::draft_class;
use super::tables::{
    allocate, ask, before_boundary, checkpoints, commit, count, first_chunk, group, kept_for,
    keyed, kv_group, kv_owner, longest, needed, reach, release, run, shapes, state_position,
    state_shape, step, writes,
};
use super::{DEVICE, Kv, REMOTE, Step, span};

/// Completion fills and subsequent admission rounds (SD §3.5, §4.4).
impl Kv {
    /// Applies what one response of `request`'s memory requests states of its tables (SD §3.5
    /// `responded`, §4.2), and returns the requests the response calls for.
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

            let at = {
                let chain = request.class_keys(usize::from(*class));
                keys.first()
                    .and_then(|first| chain.iter().position(|key| key == first).map(count))
            };
            if let (Some(owner), Some(at)) = (kv_owner(request), at)
                && (at + 1).saturating_mul(block) <= request.num_cached_tokens()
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
            (_, Completion::Allocated { .. }) if at >= LIVE => {
                request.record_live_allocated(positions.end - LIVE);
                return follow;
            }
            (_, Completion::Allocated { .. } | Completion::Cloned) => {
                request.raise_block_end(usize::from(class), positions.end);
                return follow;
            }
            (_, Completion::Copy { .. }) => return follow,
            (_, Completion::Pinned { blocks, .. }) => blocks.len(),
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
                request.record_encoding_held(index, at, pinned);
                request.raise_block_end(usize::from(class), at.saturating_add(1));
            }
            return follow;
        }

        let loaded = matches!(completion, Completion::Loaded | Completion::Duplicate);
        let tokens = block(class).saturating_mul(held);
        let state = state_shape(request, groups).map(|(state, _, _)| state);
        let draft =
            draft_class(request, groups).is_some_and(|(draft, _)| draft == usize::from(class));
        let read = count(keys.len());
        let expected = request.num_cached_tokens();
        let allocated_first_chunk = request.is_admitting()
            && (request.live_asked() > 0
                || shapes(request, groups)
                    .iter()
                    .enumerate()
                    .any(|(idx, &(kind, block))| {
                        !kind.is_draft()
                            && !kind.is_state()
                            && request
                                .block_table(idx)
                                .is_some_and(|table| table.asked > expected.div_ceil(block))
                    }));
        let draft_block = block(class);
        let draft_wanted =
            (draft && step.config.draft_tokens > 0 && allocated_first_chunk).then(|| {
                let end = expected.saturating_add(first_chunk(request, expected, step.budget));
                end.div_ceil(draft_block) + LOW_WATERMARK
            });
        let Some(mut blocks) = request.block_table(usize::from(class)) else {
            return follow;
        };
        let continued = at == blocks.shared;
        if continued {
            blocks.shared = at.saturating_add(held);
            blocks.end = blocks.end.max(blocks.shared);
            if held == 0 && state == Some(usize::from(class)) && at == blocks.first {
                let first = if blocks.asked > at + 1 {
                    blocks.asked - 1
                } else {
                    blocks.asked
                };
                (blocks.first, blocks.shared) = (first, first);
                blocks.end = blocks.end.max(first);
            }
            if draft && held < read && blocks.asked == at.saturating_add(read) {
                blocks.asked = blocks.end;
            }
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
            request.replace_block_table(usize::from(class), blocks);
            if loaded && first_required == Some(usize::from(class)) {
                request.add_host_hit_tokens(tokens);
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

    fn reread(
        &self,
        request: &Request,
        (owner, class, at): (OwnerId, u8, u32),
        keys: &[Key],
        host: u32,
        step: &Step,
    ) -> Vec<runtime::Request> {
        let admitting = request.is_admitting();
        let (Some(&(kind, block)), Some(group)) = (
            shapes(request, step.groups).get(usize::from(class)),
            kv_group(request, step.groups),
        ) else {
            return Vec::new();
        };
        if !admitting || keys.is_empty() || kind.is_state() || kind.is_draft() {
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
    /// hold its first call (`settled`).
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
        let expected = request.num_cached_tokens();
        let block_step = self::step(&shapes);
        let mut blocks = request.snapshot_blocks();
        let mut unpinned = Vec::new();

        let allocated = shapes
            .iter()
            .zip(&blocks)
            .find(|((kind, _), _)| !kind.is_draft())
            .is_some_and(|(&(_, block), table)| table.asked > expected.div_ceil(block));
        let cloned = !expected.is_multiple_of(block_step);

        let hit = if !allocated && !cloned {
            let (hit, outlooks) = self.lookup(request, (group, false), groups, step.budget);
            for (index, (outlook, table)) in outlooks.iter().zip(blocks.iter_mut()).enumerate() {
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
        request.apply_admission_round(blocks, hit, false);
        asks
    }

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
                kind.is_draft() || (read && clone)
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

/// The final round of an admission whose hit is `hit`, `expected` before (SD §4.4).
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

        if kind.is_state() {
            let [base, ahead] = checkpoints(table);
            let start = hit.checked_div(block).and_then(|end| end.checked_sub(1));
            let keep = base.filter(|base| Some(*base) == start && table.shared > *base);
            let wanted = kept_for(request, Phase::Prefill, (hit, end), block, interval)
                .map(|at| state_position(at, block));
            let private = wanted.filter(|position| {
                [base, ahead].contains(&Some(*position)) && *position >= table.shared
            });
            for position in [base, ahead].into_iter().flatten() {
                if Some(position) != keep && Some(position) != private {
                    let range = position..position + 1;
                    give_up(request, (owner, index, range, table.shared), asks, unpinned);
                }
            }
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

        let keep = if kind.is_draft() {
            0..table.shared.min(hit / block)
        } else {
            needed(kind, block, hit)
        };
        let read = table.first..table.shared;
        let held = if kind.is_draft() {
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
        if kind.is_draft() {
            *table = run(0, keep.end, keep.end);
            let reach = end.div_ceil(block) + LOW_WATERMARK;
            if step.config.draft_tokens > 0 && reach > keep.end {
                asks.push(allocate(owner, class, keep.end, reach - keep.end, 0));
                table.asked = reach;
            }
            continue;
        }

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
/// read-only entries among them join `unpinned`.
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
    let keys = request.class_keys(class);
    let read_only = range.start as usize..(range.end.min(shared) as usize).min(keys.len());
    unpinned.extend_from_slice(keys.get(read_only).unwrap_or_default());
    asks.push(release(owner, number, range.start, range.end - range.start));
}

/// The checkpoint position the call of `batch`'s row `row` kept the recurrent state at.
fn kept_by(
    request: &Request,
    (batch, row): (&Batch, usize),
    groups: &[WorkerGroup],
) -> Option<u32> {
    let (_, block, _) = state_shape(request, groups)?;
    let boundary = u32::try_from(*batch.columns.checkpoints.get(row)?).ok()?;
    let committed = request
        .num_computed_tokens()
        .saturating_sub(request.in_flight(Phase::Decode));
    if boundary > committed || !boundary.is_multiple_of(block) {
        return None;
    }
    (boundary / block).checked_sub(1)
}

/// What a call's output leaves a request's tables to do (SD §3.7, §4.4).
impl Kv {
    /// The `Commit`s of the blocks the output of `request`'s call in `batch`'s row `row` showed
    /// full, when the request's keys are given.
    pub(crate) fn commit_filled(
        &mut self,
        request: &mut Request,
        (batch, row): (&Batch, usize),
        groups: &[WorkerGroup],
        budget: &Budget,
    ) -> Vec<runtime::Request> {
        self.extend_keys(request, groups);
        if !writes(request, groups, budget) {
            return Vec::new();
        }
        let checkpoint = kept_by(request, (batch, row), groups);
        let commits = self.commits(request, checkpoint, false, groups);
        self.hand_commits(request, commits, groups)
    }

    /// The `Commit`s of what a request that leaves as migratable holds and its continuation reads.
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
            let [base, _] = checkpoints(&request.block_table(class)?);
            let boundary = (base? + 1) * block;
            let lagging = config.draft_tokens > 0
                && request.num_draft_tokens() < request.num_computed_tokens();
            let refilled = !lagging || boundary <= request.num_draft_tokens();
            (boundary <= request.num_computed_tokens() && refilled).then_some(base?)
        });
        let commits = self.commits(request, base, true, groups);
        self.hand_commits(request, commits, groups)
    }

    fn commits(
        &self,
        request: &Request,
        checkpoint: Option<u32>,
        tails: bool,
        groups: &[WorkerGroup],
    ) -> Vec<(u8, u32, Key, u16)> {
        let visible = request
            .num_computed_tokens()
            .saturating_sub(request.in_flight(Phase::Decode));
        let mut commits = Vec::new();
        for (index, &(kind, block)) in shapes(request, groups).iter().enumerate() {
            let Some(table) = request.block_table(index) else {
                continue;
            };
            let Ok(class) = u8::try_from(index) else {
                continue;
            };
            let keys = request.class_keys(index);
            let tokens = u16::try_from(block).unwrap_or(u16::MAX);
            if kind.is_state() {
                let held = checkpoint.filter(|position| {
                    *position >= table.shared && checkpoints(&table).contains(&Some(*position))
                });
                if let Some((position, key)) = held.and_then(|p| Some((p, *keys.get(p as usize)?)))
                {
                    commits.push((class, position, key, tokens));
                }
                continue;
            }

            let written = if kind.is_draft() {
                request.num_draft_tokens()
            } else if tails {
                visible.min(count(request.token_count()).saturating_sub(1))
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
                .position(|(kind, _)| *kind == CacheGroupKind::Full);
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
                let previous = at
                    .checked_sub(1)
                    .and_then(|previous| request.key_at(published, previous as usize));
                self.events.offer(
                    key,
                    previous.as_ref(),
                    at as usize,
                    block as usize,
                    request.all_tokens(),
                    isolation,
                );
            }
        }
        let mut asks = Vec::with_capacity(commits.len());
        for (class, at, key, tokens) in commits {
            asks.push(commit(owner, class, at, key, tokens));
            request.raise_block_shared(usize::from(class), at + 1);
        }
        asks
    }

    /// The `Commit` of the encoder output computed in `batch`'s row `row`.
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
        let (Some(&at), Some(owner)) = (written, request.owner_on(batch.phase)) else {
            return None;
        };
        let class = if request.is_video() {
            self.conditioning_class(groups)
        } else {
            self.encoder_class(request, groups)
        }?;
        let (index, rows) = self.encoding_at(request, class, at, groups)?;
        let (key, _) = request.encoding_entry(index)?;
        let writes = request.generation().is_none_or(|input| input.cache.write);
        if writes {
            request.raise_block_shared(usize::from(class), at + 1);
        } else {
            request.mark_unpinned(&[key]);
        }
        request.record_encoding_held(index, at, None);
        let tokens = u16::try_from(rows).unwrap_or(u16::MAX);
        writes.then(|| commit(owner, class, at, key, tokens))
    }

    /// The `Release`s of what no later call of `request` reads, after `batch`'s row `row`.
    pub(crate) fn give_up_behind(
        &mut self,
        request: &mut Request,
        (batch, row): (&Batch, usize),
        (groups, config): (&[WorkerGroup], &SchedulerConfig),
    ) -> Vec<runtime::Request> {
        let Some(owner) = kv_owner(request) else {
            return Vec::new();
        };
        let visible = request
            .num_computed_tokens()
            .saturating_sub(request.in_flight(Phase::Decode));
        let written = kept_by(request, (batch, row), groups);
        let lagging =
            config.draft_tokens > 0 && request.num_draft_tokens() < request.num_computed_tokens();

        let (mut asks, mut unpinned) = (Vec::new(), Vec::new());
        let mut tables = request.snapshot_blocks();
        for (index, (&(kind, block), table)) in shapes(request, groups)
            .iter()
            .zip(tables.iter_mut())
            .enumerate()
        {
            match kind {
                CacheGroupKind::SlidingWindow { window } => {
                    let bound = (visible.saturating_sub(window) / block).min(table.end);
                    if bound > table.first {
                        let behind = table.first..bound;
                        let given = (owner, index, behind, table.shared);
                        give_up(request, given, &mut asks, &mut unpinned);
                        table.first = bound;
                        table.shared = table.shared.max(bound);
                    }
                }
                CacheGroupKind::State => {
                    let [Some(base), Some(ahead)] = checkpoints(table) else {
                        continue;
                    };
                    if written != Some(ahead) {
                        continue;
                    }
                    let continues = batch.phase != Phase::Refill
                        && lagging
                        && request.num_draft_tokens() == (base + 1) * block;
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
                CacheGroupKind::Full | CacheGroupKind::Draft => {}
            }
        }

        request.commit_block_tables(tables);
        self.unpin(Some(request), &unpinned, groups);
        asks
    }

    /// What the write policy stores once request `asked` was responded to with `completion`.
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
                let group = group(groups, stamped)?;
                let kv = group.kv_cache()?;
                self.classes.get(usize::from(*class))?.host?;
                let shapes = group.cache_groups();
                let &(kind, block) = shapes.get(usize::from(*class))?;
                let prompt = holder.map(Request::num_prompt_tokens);
                let tier = kv.host_tier && budget.host_tier;
                let stores = match kind {
                    CacheGroupKind::Full => tier,
                    CacheGroupKind::SlidingWindow { window } => {
                        tier && before_boundary(shapes, kv, prompt, *at, block, window)
                    }
                    CacheGroupKind::State | CacheGroupKind::Draft => false,
                };
                stores.then(|| runtime::Request::Store {
                    group: stamped,
                    keys: vec![*key],
                    tier: Tier::Host,
                })
            }
            (
                runtime::Request::Store {
                    group: storing,
                    keys,
                    tier: Tier::Host,
                },
                Completion::Stored { .. },
            ) => {
                let remote = group(groups, *storing)
                    .and_then(WorkerGroup::kv_cache)
                    .is_some_and(|kv| kv.mooncake.is_some());
                (remote && !keys.is_empty()).then(|| runtime::Request::Store {
                    group: *storing,
                    keys: keys.clone(),
                    tier: Tier::Remote,
                })
            }
            _ => None,
        }
    }

    /// The `Release` of `request`'s whole draft table (SD §4.2).
    pub(crate) fn give_up_draft(
        &mut self,
        request: &mut Request,
        groups: &[WorkerGroup],
    ) -> Option<(Vec<runtime::Request>, Vec<u32>, u32)> {
        let (owner, group) = (kv_owner(request)?, kv_group(request, groups)?);
        let (index, _) = draft_class(request, groups)?;
        let table = request.block_table(index)?;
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

        request.clear_draft_table(index);
        self.unpin(Some(request), &unpinned, groups);
        Some((asks, freed, table.end.saturating_sub(table.first)))
    }
}
