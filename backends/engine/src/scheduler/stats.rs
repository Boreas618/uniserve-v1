//! What a scheduler reports: counting into
//! [`proto::report::SchedulerStats`] as it works, and `publish_stats`, which sends the report as
//! [`Output::Stats`] once a report period (`worker_config.report_period`) has passed.
//!
//! The report message is the accumulator. Counters add into it where the scheduler acts: a batch
//! submitted, a batch's output applied, a verification's drafts, an admission's queue wait and
//! hit, a call left out of a step because its blocks had not arrived, a transfer's response.
//! Publishing takes the report
//! and starts the next interval from an empty one that keeps the lifetime values (the batches
//! submitted, the longest queue wait, each domain's credits in flight and their peak); the gauges
//! (requests running and waiting, the cache's usage) and the lifetime counts other parts of the
//! scheduler keep (its steps, its schedule's calls) are read as the report leaves, and so are the
//! interval's costs of the ledger's operations and of the boundary's decisions (`cost`), and the
//! tokens its steps committed under vLLM's token counters ([`Committed`]), as counter samples.
//!
//! A call is counted in the domain of its batch's phase: `prefill` for context ingestion
//! (prefills, refills, encodes), `decode` for decodes and verifications, `flow` for media work and
//! latent preparation. A batch's times are its workers' measurements (`BatchOutput::timing`),
//! once per batch in its one domain: the wait in the worker's queue, the device time, and the
//! copy and host time.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::batch::{BatchOutput, CallOutput, CallStatus, ErrorCode, ScheduleOutput};
use proto::report::{DomainSchedulerStats, ForwardStats, Pages, SchedulerStats, live};
use proto::request::RequestId;
use storage::runtime;

use super::{Output, Scheduler};

/// The three reporting domains in wire order: context ingestion, token progress, and other work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Domain {
    Prefill = 0,
    Decode = 1,
    Flow = 2,
}

impl Domain {
    const ALL: [Self; 3] = [Self::Prefill, Self::Decode, Self::Flow];

    const fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Flow => "flow",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// How often a scheduler reports: one report per second.
pub(crate) const STATS_PERIOD: Duration = Duration::from_secs(1);

/// The report a scheduler counts into from its start: every counter zero, with every domain in
/// place.
pub(super) fn empty() -> SchedulerStats {
    SchedulerStats {
        domain_stats: Domain::ALL
            .iter()
            .map(|domain| DomainSchedulerStats {
                domain: domain.name().to_owned(),
                ..DomainSchedulerStats::default()
            })
            .collect(),
        ..SchedulerStats::default()
    }
}

impl Scheduler {
    /// Mirrors live gauges, cumulative `steps`, and any pending prefix-cache hit delta into the
    /// scheduler's shared-memory [`service::AtomicPage`] (~2 ns atomic stores, zero IPC).
    pub(super) fn sync_live_counters(&mut self) {
        let Some(page) = &self.obs.live_page else {
            return;
        };
        let hits = self.obs.stats.prefix_cache_stats.hits;
        let delta_hits = hits.saturating_sub(self.obs.live_synced_prefix_hits);
        if delta_hits > 0 {
            self.obs.live_synced_prefix_hits = hits;
            page.fetch_add(live::PREFIX_CACHE_HIT_TOKENS, delta_hits, Ordering::Relaxed);
        }
        page.store(
            live::NUM_RUNNING_REQS,
            self.serving.held().len() as u64,
            Ordering::Relaxed,
        );
        page.store(
            live::NUM_WAITING_REQS,
            self.requests.waiting.len() as u64,
            Ordering::Relaxed,
        );
        page.store(
            live::BATCHES_IN_FLIGHT,
            self.batches_in_flight(),
            Ordering::Relaxed,
        );
        page.store(live::STEPS, self.control.step(), Ordering::Relaxed);
    }

    /// Updates the interval's peak batches in flight after a group admits a batch to its
    /// executor (`Scheduler::submit_queued`). Live-page gauges are mirrored centrally by
    /// [`Scheduler::sync_live_counters`].
    pub(super) fn record_batches_in_flight(&mut self) {
        let in_flight = self.batches_in_flight();
        self.obs.stats.peak_batches_in_flight =
            self.obs.stats.peak_batches_in_flight.max(in_flight);
    }

    /// Counts a batch passed to its executor: one more batch submitted, and its calls launched in
    /// its function's domain, where each holds a credit until its output is applied. `formed` is the
    /// start of the step that formed the batch: each call is charged the scheduler's time from
    /// there to its submission.
    pub(super) fn count_submitted(&mut self, batch: &ScheduleOutput, formed: Instant) {
        let calls = batch.requests.len() as u64;
        let waited = micros(formed.elapsed());
        add(&mut self.obs.stats.step_counter, 1);
        self.record_batches_in_flight();

        let domain = &mut self.obs.stats.domain_stats[domain_of(&batch.shape).index()];
        add(&mut domain.launched_calls, calls);
        add(&mut domain.active_credits, calls);
        domain.peak_credits = domain.peak_credits.max(domain.active_credits);
        add(&mut domain.queue_us, calls.saturating_mul(waited));
    }

    /// Counts the output of a batch, once, as `update` applies it: its calls return their
    /// credits, failed calls and non-finite logits are counted, and the batch's time, its query
    /// tokens and its workers' forward counters join the interval.
    ///
    /// The batch's roundtrip is the time from its submission to its output as its workers
    /// measured it: the wait in its queue, its device time, and the copy and host time after it.
    pub(super) fn count_batch(&mut self, batch: &ScheduleOutput, output: &BatchOutput) {
        let timing = output.timing;
        let calls = output.calls.len() as u64;
        let failed = output
            .calls
            .iter()
            .filter(|call| call.status == CallStatus::Error)
            .count() as u64;
        let faulted = output
            .calls
            .iter()
            .filter(|call| call.error_code == Some(ErrorCode::NumericalFault))
            .count() as u64;

        let domain = &mut self.obs.stats.domain_stats[domain_of(&batch.shape).index()];
        add(&mut domain.completed_calls, calls);
        add(&mut domain.error_calls, failed);
        add(&mut domain.reclaimed_credits, calls);
        domain.active_credits = domain.active_credits.saturating_sub(calls);
        add(&mut domain.completed_batches, 1);
        add(&mut domain.launch_us, timing.queued_us);
        add(&mut domain.device_us, timing.device_us);
        add(
            &mut domain.completion_us,
            timing.copy_us.saturating_add(timing.host_us),
        );

        // The batch's query tokens are those of its token calls; a media call computes none.
        let tokens = if !batch.shape.is_media() && !batch.shape.is_expert_join() {
            batch.columns.tokens() as u64
        } else {
            0
        };
        let roundtrip = [timing.device_us, timing.copy_us, timing.host_us]
            .into_iter()
            .fold(timing.queued_us, u64::saturating_add);

        let stats = &mut self.obs.stats;
        add(&mut stats.numerical_faults, faulted);
        add(&mut stats.batch_count, 1);
        add(&mut stats.batch_tokens, tokens);
        add(&mut stats.worker_exec_us, timing.device_us);
        add(&mut stats.batch_roundtrip_us, roundtrip);
        self.count_observed(output);
    }

    /// Joins what the workers observed while they ran a batch to the interval: its forwards'
    /// counters and the device time of their streams, the host tier's copy streams among them.
    /// A batch that carries copies alone ([`Scheduler::carry`]) computes nothing and returns no
    /// credit, but the copies it ran are observed with its output and with no other.
    ///
    /// Speculative verification counters (`spec_verify_*`) are owned solely by
    /// [`Scheduler::count_speculation`]; any worker-populated values in those fields are stripped
    /// here so they cannot double-count.
    pub(super) fn count_observed(&mut self, output: &BatchOutput) {
        if let Some(forward) = &output.forward_stats {
            self.count_forward_stats(forward);
        }
    }

    /// Merges worker-observed `ForwardStats` into the current reporting interval, stripping
    /// `spec_verify_*` fields owned exclusively by [`Scheduler::count_speculation`].
    pub(super) fn count_forward_stats(&mut self, forward: &ForwardStats) {
        let target = self
            .obs
            .stats
            .worker_forward_stats
            .get_or_insert_with(ForwardStats::default);
        let has_spec = forward.spec_verify_rows != 0
            || forward.spec_verify_draft_tokens != 0
            || forward.spec_verify_accepted_tokens != 0
            || forward.spec_verify_rejected_tokens != 0
            || forward.spec_verify_committed_tokens != 0;
        if has_spec {
            let mut worker_only = forward.clone();
            worker_only.spec_verify_rows = 0;
            worker_only.spec_verify_draft_tokens = 0;
            worker_only.spec_verify_accepted_tokens = 0;
            worker_only.spec_verify_rejected_tokens = 0;
            worker_only.spec_verify_committed_tokens = 0;
            target.merge(&worker_only);
        } else {
            target.merge(forward);
        }
    }

    /// Counts the verification of row `row` of `batch`, which `call` responded: its drafts are the
    /// call's input tokens after the first, the accepted ones the committed tokens but the last
    /// (a verification commits the drafts its acceptance let stand and the token chosen after
    /// them, whichever rule accepted them, so a committed token equal to its draft need not be
    /// an accepted one), the rejected ones the rest, and the committed ones every token `call`
    /// committed.
    ///
    /// Only device-progress steps ([`crate::batch::StepMode::is_progress`], i.e. decode/verify)
    /// carry speculative drafts after the first token; ingest (`prefill`), host/media, and
    /// auxiliary join batches carry non-draft tokens in `query_offsets` and count nothing here,
    /// as does a single-token decode row.
    pub(super) fn count_speculation(
        &mut self,
        batch: &ScheduleOutput,
        row: usize,
        call: &CallOutput,
    ) {
        if !batch.shape.mode.is_progress() {
            return;
        }
        // The call's input tokens span the query offsets of its rows: the committed token, then
        // the drafts.
        let rows = &batch.columns.rows;
        let offset = |row: u32| usize::try_from(*rows.query_offsets.get(row as usize)?).ok();
        let span = rows.calls.get(row).and_then(|call| {
            Some(offset(call.rows.start)?.saturating_add(1)..offset(call.rows.end)?)
        });
        let drafts = span
            .and_then(|span| batch.columns.input_ids.get(span))
            .unwrap_or_default();
        if drafts.is_empty() {
            return;
        }

        let drafts = drafts.len() as u64;
        let accepted = (call.tokens.len() as u64).saturating_sub(1).min(drafts);
        let committed = call.tokens.len() as u64;

        let forward = self
            .obs
            .stats
            .worker_forward_stats
            .get_or_insert_with(ForwardStats::default);
        add(&mut forward.spec_verify_rows, 1);
        add(&mut forward.spec_verify_draft_tokens, drafts);
        add(&mut forward.spec_verify_accepted_tokens, accepted);
        add(&mut forward.spec_verify_rejected_tokens, drafts - accepted);
        add(&mut forward.spec_verify_committed_tokens, committed);
        if let Some(page) = &self.obs.live_page {
            page.fetch_add(
                live::SPEC_VERIFY_COMMITTED_TOKENS,
                committed,
                Ordering::Relaxed,
            );
            page.fetch_add(live::SPEC_VERIFY_ROWS, 1, Ordering::Relaxed);
            page.fetch_add(
                live::SPEC_VERIFY_ACCEPTED_TOKENS,
                accepted,
                Ordering::Relaxed,
            );
            page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, drafts, Ordering::Relaxed);
        }
    }

    /// Counts `calls` rows set aside from the step's answer because the buffer pool had not
    /// placed their blocks in time ([`Scheduler::defer_withheld`]).
    pub(super) fn count_left_out(&mut self, calls: u64) {
        add(&mut self.obs.stats.calls_without_blocks, calls);
    }

    /// Counts the admission of request `id` at `at`: its wait from arrival, the prefix query of its
    /// prompt, `prompt_len - 1` tokens, whose hit is counted once the machine mapped it
    /// (`Map::prefix`), and for a continuation the positions its record states its previous lives
    /// reached (`CacheResume::num_computed_tokens`), what of them its hit does not find being
    /// counted once the hit is known ([`Scheduler::count_recomputed`]).
    pub(super) fn count_admitted(&mut self, id: RequestId, at: Instant) {
        let Some(entry) = self.requests.get(&id) else {
            return;
        };
        let waited = micros(entry.timing.wait_at(at));
        let query = entry.prompt.len().saturating_sub(1) as u64;
        let resumed = u64::from(recorded_position(entry));

        let stats = &mut self.obs.stats;
        add(&mut stats.num_admitted_reqs, 1);
        add(&mut stats.queue_wait_us_total, waited);
        stats.max_queue_wait_us = stats.max_queue_wait_us.max(waited);
        add(&mut stats.resumed_tokens, resumed);
        add(&mut stats.prefix_cache_stats.queries, query);
        if let Some(page) = &self.obs.live_page
            && query > 0
        {
            page.fetch_add(live::PREFIX_CACHE_QUERIED_TOKENS, query, Ordering::Relaxed);
        }
    }

    /// Counts the positions of request `id`'s record (a continuation's previous lives reached
    /// them) that neither its prefix-cache hit nor an in-place adoption / KV import preserved,
    /// which this engine must compute again (`recomputed_tokens`): called once on the request's
    /// first `Next` before any local forward step runs, when `serving.view(id).computed` holds
    /// the exact positions already present in KV.
    pub(super) fn count_recomputed(&mut self, id: RequestId) {
        let Some(entry) = self.requests.get(&id) else {
            return;
        };
        let already_computed = self
            .serving
            .view(id)
            .and_then(|view| u32::try_from(view.computed).ok())
            .unwrap_or(0);
        let preserved = entry.binding.cached.max(already_computed);
        let recomputed = recorded_position(entry).saturating_sub(preserved);
        add(&mut self.obs.stats.recomputed_tokens, u64::from(recomputed));
    }

    /// Counts the `tokens` tokens the machine committed to request `id` in one step, as vLLM's
    /// iteration counters count a step's outputs ([`Committed`]): every committed token is a
    /// generated one, the end-of-sequence token that ends a record included (the usage counts
    /// it too), and the step that commits a request's first token in any of its lives counts its
    /// prompt. A warm-up request is the engine's own and counts nothing.
    pub(super) fn count_committed(&mut self, id: RequestId, tokens: usize) {
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        if entry.delivery.warm_up {
            return;
        }

        // A continuation (a resumed or handed-off request) carries what its earlier lives
        // generated, and the life that committed the first of them counted the prompt.
        let prompt = entry
            .delivery
            .count_prompt_once()
            .then_some(entry.prompt.len() as u64);
        if let Some(prompt) = prompt {
            add(&mut self.obs.committed.prompt, prompt);
        }
        let generated = tokens as u64;
        add(&mut self.obs.committed.generation, generated);
        if let Some(page) = &self.obs.live_page {
            if let Some(prompt) = prompt
                && prompt > 0
            {
                page.fetch_add(live::PROMPT_TOKENS, prompt, Ordering::Relaxed);
            }
            if generated > 0 {
                page.fetch_add(live::GENERATION_TOKENS, generated, Ordering::Relaxed);
            }
        }
    }

    /// Counts a handoff's import the buffer pool answered: `Some(blocks)` for one that filled
    /// `blocks` blocks and that the request continues from, `None` for one that failed or that
    /// the request cannot continue from, which computes its prompt again.
    pub(super) fn count_import(&mut self, imported: Option<u64>) {
        match imported {
            Some(blocks) => {
                add(&mut self.obs.stats.imports, 1);
                add(&mut self.obs.stats.imported_blocks, blocks);
            }
            None => add(&mut self.obs.stats.failed_imports, 1),
        }
    }

    /// Counts a running request preempted for room: it gave back every page it held and waits, with
    /// its record, to be resumed.
    pub(super) fn count_preempted(&mut self) {
        add(&mut self.obs.stats.preempted_requests, 1);
        if let Some(page) = &self.obs.live_page {
            page.fetch_add(live::PREEMPTED_REQUESTS, 1, Ordering::Relaxed);
        }
    }

    /// Counts `blocks` cached blocks evicted from an arena of this scheduler's.
    pub(super) fn count_evicted(&mut self, blocks: usize) {
        add(&mut self.obs.stats.evicted_blocks, blocks as u64);
    }

    /// The batches the scheduler's groups hold in flight now.
    fn batches_in_flight(&self) -> u64 {
        self.groups
            .iter()
            .map(|group| u64::from(group.in_flight))
            .sum()
    }

    /// The pages held by published blocks in `arenas` that no running request holds, summed over
    /// the groups: what a shortage gives up before any request gives way, and so room for a
    /// request admitted now (`proto::report::Pages::reclaimable`). A page is a part of its arena,
    /// as the report's used pages count it (`pages`). Many blocks share one part, so
    /// the unheld blocks' bytes are summed per arena and stated in parts once, as the arena's held
    /// bytes are: never more than the arena's used pages, and all of them when no running request
    /// holds any of its blocks.
    fn reclaimable_pages(&self, arenas: &[u32]) -> u64 {
        // Bytes of the unheld blocks, per arena.
        let mut unheld_bytes: HashMap<u32, u64> = HashMap::new();
        for (index, group) in self.groups.iter().enumerate() {
            for (ctx, &class) in self.arenas.contexts.iter().enumerate() {
                let unheld = self.serving.contexts().unheld_named_count(index, ctx) as u64;
                if unheld == 0 {
                    continue;
                }
                let regions = group.regions(class);
                let Some(&region) = regions.first() else {
                    continue;
                };
                if !regions.iter().any(|&r| arenas.contains(&self.arena(r))) {
                    continue;
                }
                let arena = self.arena(region);
                let bytes = self.class_block_bytes(class);
                if bytes == 0 {
                    continue;
                }
                let sum = unheld_bytes.entry(arena).or_insert(0);
                *sum = sum.saturating_add(unheld.saturating_mul(bytes));
            }
        }

        unheld_bytes
            .into_iter()
            .map(|(arena, bytes)| {
                let part = self
                    .arenas
                    .part_bytes
                    .get(&arena)
                    .copied()
                    .unwrap_or(0)
                    .max(1);
                bytes.div_ceil(part)
            })
            .fold(0, u64::saturating_add)
    }

    /// When the next report is due: the loop need not wake for statistics before it. When
    /// `worker_config.report_period` is `None`, the runtime cadence is [`STATS_PERIOD`].
    pub(super) fn stats_due(&self) -> Instant {
        self.obs.published + self.policy.config.report_period.unwrap_or(STATS_PERIOD)
    }

    /// Sends the interval's report as [`Output::Stats`] once a report period has passed since the
    /// last, and starts the next interval. Before that, it does nothing.
    pub(super) fn publish_stats(&mut self, now: Instant) {
        if now < self.stats_due() {
            return;
        }
        self.publish_stats_now(now);
    }

    /// Sends the interval's report as [`Output::Stats`] immediately and starts the next interval.
    ///
    /// Triggered on cross-epoch handoff occupancy transitions (`Admit` of an imported request,
    /// `End::Handed`) so overlapping predecessor and successor schedulers publish updated
    /// `num_running_reqs` immediately rather than skewing across independent report periods.
    pub(super) fn publish_stats_now(&mut self, now: Instant) {
        self.obs.stats_dirty = false;
        // Flush any unmirrored interval deltas (e.g. prefix-cache hits) to `live_page` before
        // rolling `self.obs.stats` over so the page's monotonic totals stay strictly aligned with
        // the outgoing `Output::Stats` report.
        self.sync_live_counters();
        self.obs.live_synced_prefix_hits = 0;

        // The interval's counts leave in the report; the lifetime values carry into the next.
        let mut report = std::mem::replace(&mut self.obs.stats, empty());
        self.obs.published = now;
        self.obs.stats.step_counter = report.step_counter;
        self.obs.stats.max_queue_wait_us = report.max_queue_wait_us;
        for (next, ended) in self
            .obs
            .stats
            .domain_stats
            .iter_mut()
            .zip(&report.domain_stats)
        {
            next.active_credits = ended.active_credits;
            next.peak_credits = ended.peak_credits;
        }

        // The gauges as they are now, and the lifetime counts the scheduler keeps elsewhere.
        report.batches_in_flight = self.batches_in_flight();
        self.obs.stats.peak_batches_in_flight = report.batches_in_flight;
        report.num_running_reqs = self.serving.held().len() as u64;
        report.num_waiting_reqs = self.requests.waiting.len() as u64;
        let device = self.arenas(runtime::Medium::Device);
        let host = self.arenas(runtime::Medium::Host);
        report.device_pages = match self.pages(&device) {
            Ok(pages) => pages,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        report.device_pages.reclaimable = self.reclaimable_pages(&device);
        let mut max_positions = 0u64;
        for index in 0..self.groups.len() {
            match self.room_positions(index) {
                Ok(positions) => max_positions = max_positions.max(u64::from(positions)),
                Err(error) => {
                    self.fail(error);
                    return;
                }
            }
        }
        report.device_pages.positions = max_positions;
        let mut host_pages = match self.pages(&host) {
            Ok(pages) => pages,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        let tier_pages = self.host_tier_pages(&host);
        host_pages.capacity = host_pages.capacity.saturating_add(tier_pages.capacity);
        host_pages.used = host_pages.used.saturating_add(tier_pages.used);
        host_pages.reclaimable = host_pages
            .reclaimable
            .saturating_add(tier_pages.reclaimable);
        report.host_pages = host_pages;
        report.prefix_cache_usage = usage(report.device_pages);
        report.queued_tokens = self.queued_tokens();
        report.avg_queue_wait_us = report
            .queue_wait_us_total
            .checked_div(report.num_admitted_reqs)
            .unwrap_or(0);
        report.steps = self.control.step();
        // The interval ran under the step values the scheduler last read.
        report.revision = self.policy.budget.revision;
        report.schedule_calls = self.schedule.calls;
        // What the engine's packages wrote leaves with the first scheduler's report after it.
        report.samples = self
            .obs
            .store
            .take()
            .into_iter()
            .map(|sample| proto::report::Sample {
                kind: sample.kind as u32,
                name: sample.name,
                labels: sample.labels.into_iter().collect(),
                value: sample.value,
            })
            .collect();
        // What the ledger's operations and the boundary's decisions cost in the interval, as
        // counter samples of this scheduler's; the process's routing decisions leave with the
        // first scheduler's report after them (`cost`).
        report
            .samples
            .extend(std::mem::take(&mut self.obs.committed).samples());
        report.samples.extend(self.ledger.samples());
        report.samples.extend(self.schedule.boundary_samples());
        report.samples.extend(super::cost::ROUTES.samples());

        // The worker counters are absent when none changed in the interval.
        if report
            .worker_forward_stats
            .as_ref()
            .is_some_and(ForwardStats::is_empty)
        {
            report.worker_forward_stats = None;
        }

        // An engine that stopped listening takes no report; the scheduler goes on regardless.
        self.emit(Output::Stats(report));
    }

    /// The arenas of the scheduler's groups in memory of `medium`, each once, by the number the
    /// buffer pool gave each one's region ([`Scheduler::arena`]): a group's layout names its
    /// regions by their positions in the session layout, while the allocator and the part bytes
    /// know an arena by its number, which differs from its position once the host holds another
    /// session's regions (P/D's second replica on one host).
    fn arenas(&self, medium: runtime::Medium) -> Vec<u32> {
        let mut arenas: Vec<u32> = self
            .groups
            .iter()
            .flat_map(|group| group.layout.regions.iter().flatten())
            .copied()
            .filter(|&region| {
                self.arenas
                    .layout_regions
                    .get(usize::from(region))
                    .is_some_and(|tier| *tier == medium)
            })
            .map(|region| self.arena(region))
            .collect();
        arenas.sort_unstable();
        arenas.dedup();
        arenas
    }

    /// The prompt tokens no step has computed yet, over the waiting requests and those the
    /// machine holds.
    fn queued_tokens(&self) -> u64 {
        self.requests
            .iter()
            .map(|(id, entry)| {
                let computed = self.serving.view(*id).map_or(0, |view| view.computed);
                entry.prompt.len().saturating_sub(computed) as u64
            })
            .sum()
    }

    /// The pages of `arenas` held and their capacity, in units of each arena's part bytes.
    /// Dual-arena pairs `[rw, ro]` share one physical pool and are counted once at their joint
    /// held bytes and total physical capacity (including unmapped segments in the shared pool).
    fn pages(&self, arenas: &[u32]) -> Result<Pages, super::Error> {
        let mut pages = Pages::default();
        let mut counted_rw: Vec<u32> = Vec::new();
        for &arena in arenas {
            if let Some((rw, _)) = self.dual_pair(arena) {
                if counted_rw.contains(&rw) {
                    continue;
                }
                counted_rw.push(rw);
                let part = self.arenas.part_bytes_of(rw)?;
                let (held, bytes) = self.joint_usage(rw)?;
                pages.capacity += bytes / part;
                pages.used += held.div_ceil(part);
            } else {
                let part = self.arenas.part_bytes_of(arena)?;
                let (held, bytes) = self.allocator.usage(arena);
                pages.capacity += bytes / part;
                pages.used += held.div_ceil(part);
            }
        }
        Ok(pages)
    }

    /// Capacity, used units, and reclaimable units of the scheduler's host KV tier.
    ///
    /// Host KV regions live on `layout_classes[c].host` (managed by the Storage Server's
    /// `BufferPool`, never placed in `group.layout.regions` or the local device `Allocator`), so
    /// capacity comes from each distinct declared `Medium::Host` region's authoritative unit span
    /// (`numbered_bytes / part_bytes`), occupancy comes directly from the verified
    /// `hlse_core::contexts::Contexts::tier_blocks()` catalogue (O(1) when every class takes one
    /// unit per block), and reclaimable units exclude host blocks with an active in-flight load or
    /// prefetch.
    fn host_tier_pages(&self, counted_arenas: &[u32]) -> Pages {
        let mut seen_arenas: Vec<u32> = Vec::new();
        let mut capacity = 0u64;
        for class in &self.arenas.layout_classes {
            let Some((region, _)) = class.host else {
                continue;
            };
            if self.arenas.layout_regions.get(usize::from(region)) != Some(&runtime::Medium::Host) {
                continue;
            }
            let arena = self.arena(region);
            if counted_arenas.contains(&arena) || seen_arenas.contains(&arena) {
                continue;
            }
            seen_arenas.push(arena);
            let Some(part) = self
                .arenas
                .part_bytes
                .get(&arena)
                .copied()
                .filter(|&bytes| bytes > 0)
            else {
                continue;
            };
            let bytes = self.arenas.numbered_bytes.get(&arena).copied().unwrap_or(0);
            capacity = capacity.saturating_add(bytes / part);
        }

        let units_of_class = |class: u8| -> u64 {
            self.arenas
                .layout_classes
                .get(usize::from(class))
                .and_then(|decl| decl.host)
                .map_or(1, |(_, units)| u64::from(units.max(1)))
        };

        let contexts = self.serving.contexts();
        let all_unit_sized = self
            .arenas
            .layout_classes
            .iter()
            .all(|decl| decl.host.is_none_or(|(_, units)| units <= 1));
        let used: u64 = if all_unit_sized {
            contexts.tier_blocks().len() as u64
        } else {
            contexts
                .tier_blocks()
                .map(|(_, shared)| {
                    self.arenas
                        .contexts
                        .get(shared.ctx)
                        .copied()
                        .map_or(1, units_of_class)
                })
                .fold(0u64, u64::saturating_add)
        };

        let pinned: u64 =
            if used == 0 || (self.tier.loading.is_empty() && self.tier.prefetching.is_empty()) {
                0
            } else {
                let mut in_flight: std::collections::HashSet<(u8, storage::Key)> =
                    std::collections::HashSet::new();
                for (class, key) in self.tier.active_load_blocks() {
                    if contexts.has_tier_block(&hlse_core::key::Key(key.0)) {
                        in_flight.insert((class, key));
                    }
                }
                in_flight
                    .into_iter()
                    .map(|(class, _)| units_of_class(class))
                    .fold(0u64, u64::saturating_add)
            };

        // Temporary switch-time host regions (`host_tier = false`, `Message::AttachHost`) are not
        // in `layout_classes`, so keep `capacity >= used` when temporary host blocks are resident.
        let capacity = capacity.max(used);
        let reclaimable = used.saturating_sub(pinned);
        Pages {
            used,
            capacity,
            reclaimable,
            positions: 0,
        }
    }
}

/// The tokens a scheduler committed in a report's interval, which leave as counter samples under
/// vLLM's names (`vllm/v1/metrics/loggers.py`, `vllm:prompt_tokens` and `vllm:generation_tokens`,
/// without the `vllm:` prefix and with Prometheus' `_total`): vLLM counts both per engine
/// iteration from the outputs it returns, so the counters advance while a request runs and a
/// rate over any window reads the tokens produced within it.
///
/// - `generation_tokens_total`: the tokens committed to requests, each step's as it commits them
///   (vLLM's `len(new_token_ids)` of each output);
/// - `prompt_tokens_total`: a request's whole prompt, cached tokens and image rows included, in
///   the step that commits its first token (vLLM's `PromptTokenStats.total`, counted with the
///   output that ends a request's prefill).
#[derive(Debug, Default)]
pub(super) struct Committed {
    prompt: u64,
    generation: u64,
}

impl Committed {
    /// The interval's counts as counter samples; the daemon labels them with the scheduler's
    /// replica and scheduler.
    fn samples(self) -> Vec<proto::report::Sample> {
        let counter = |name: &str, value: u64| proto::report::Sample {
            kind: 0,
            name: name.to_owned(),
            labels: Default::default(),
            value: value as f64,
        };

        vec![
            counter("prompt_tokens_total", self.prompt),
            counter("generation_tokens_total", self.generation),
        ]
    }
}

/// The fraction of `pages` held; 0 without any.
fn usage(pages: Pages) -> f64 {
    if pages.capacity == 0 {
        return 0.0;
    }
    pages.used.min(pages.capacity) as f64 / pages.capacity as f64
}

/// The reporting [`Domain`] a batch's calls are counted in, derived from its step mode flags:
/// `Decode` for token progress, `Flow` for host/media work and expert-join auxiliary steps, and
/// `Prefill` for context ingestion.
fn domain_of(shape: &crate::batch::Shape) -> Domain {
    if shape.mode.is_progress() {
        Domain::Decode
    } else if shape.mode.is_host() || shape.mode.is_join() {
        Domain::Flow
    } else {
        Domain::Prefill
    }
}

/// Adds `value` to a counter, which saturates at the wire's limit as `ForwardStats::merge` does.
fn add(counter: &mut u64, value: u64) {
    *counter = counter.saturating_add(value);
}

/// A duration in whole microseconds, saturating.
fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// The positions request `entry`'s record states its previous lives reached
/// (`CacheResume::num_computed_tokens`, which the daemon keeps from the request's events): 0 for
/// a request in its first life.
fn recorded_position(entry: &super::entry::Entry) -> u32 {
    entry
        .input
        .cache
        .resume
        .as_ref()
        .map_or(0, |resume| resume.num_computed_tokens)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use crate::batch::{BatchExtent, Shape, StepMode};

    use super::{Domain, domain_of};

    fn shape(mode: StepMode) -> Shape {
        Shape {
            function: Cow::Borrowed("test"),
            mode,
            rows: 1,
            tokens: 1,
            extent: BatchExtent::None,
        }
    }

    #[test]
    fn domain_of_classifies_prefill_decode_host_media_and_expert_join() {
        assert_eq!(domain_of(&shape(StepMode::PREFILL_WRITE)), Domain::Prefill);
        assert_eq!(domain_of(&shape(StepMode::PREFILL_OUTPUT)), Domain::Prefill);
        assert_eq!(domain_of(&shape(StepMode::PREFILL_GREEDY)), Domain::Prefill);
        assert_eq!(domain_of(&shape(StepMode::PREFILL_SCORED)), Domain::Prefill);
        assert_eq!(domain_of(&shape(StepMode::DECODE_GREEDY)), Domain::Decode);
        assert_eq!(domain_of(&shape(StepMode::DECODE_SAMPLED)), Domain::Decode);
        assert_eq!(domain_of(&shape(StepMode::HOST)), Domain::Flow);
        assert_eq!(domain_of(&shape(StepMode::EXPERT_JOIN)), Domain::Flow);
    }
}
