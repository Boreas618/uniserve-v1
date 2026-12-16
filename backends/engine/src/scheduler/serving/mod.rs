//! The driver of the serving machine: the scheduler as the backend of
//! [`hlse_core::serving::Serving`].
//!
//! The machine decides; the driver performs. Every output of the machine becomes its effect here,
//! and every completion of an effect goes back to the machine as an input:
//!
//! | Output | Effect | Input fed back |
//! | --- | --- | --- |
//! | `Admit` | execution-cache entry ([`Entry`]), `Attach` of a fresh owner | — |
//! | `Next` | the model's `next` over the request's view | `Next::answer` |
//! | `Grow` | the owner's reaches as an item of the step's `Request::Grow` on its group, stamped with the batch that writes them | the item's `Place` → `placed`, `Shortage` → `short` |
//! | `Launch` | one token batch per function of the group's rows ([`Scheduler::token_batch`]) | every part's output → `finished` |
//! | `Publish` | `Request::Commit` per block (a tail's with its token count) | the identities of the blocks committed → `learned` |
//! | `Map` | `Request::Pin` per run of consecutive blocks of an admission's cached prefix; `Request::Clone` of each tail an admission continues from; a restore of the live state | — |
//! | `Release` | `Request::Release` per run of consecutive blocks | — |
//! | `Reclaim` | granted: `Request::Evict` of the block's key | — |
//! | `Emit` | the client's events, the tokens being `Requests`' committed ones | — |
//! | `Migrate` | `Request::Lend` of the old owner, `Attach` of a new one on the new group, its `Import` of every position, `Commit` of the copied shared blocks | their identities → `migrated` |
//! | `Lend` | `Request::Lend` of the owner for the deployment's lease | `Done` → `taken`, a refusal → `refused` |
//! | `Import` | for a lend of this pool, `Request::Take` of each appended class's committed blocks the group reads in place ([`adoption`]); `Request::Import` of the lent positions the owner does not hold yet from the lender's owner | `Imported` → `imported`, a failure → `failed` |
//! | `Forget` | `Request::Detach` (none for a lent owner); the entry leaves | — |
//! | `Fault` | the schedule's fault ([`Scheduler::schedule_failed`]) | — |
//!
//! The pool's questions to the queue pair's allocator (`Completion::Upcall`) are answered by the
//! allocator host ([`super::allocator`]).
//!
//! Arrivals wait in the scheduler's queue of immutable inputs until a group has a slot: a request
//! reaches the machine (`Input::Arrived`) only while its group holds fewer requests than its
//! slots ([`Scheduler::admit`]), so the context slot the machine gives it is a device slot the
//! group has. While more requests wait than slots are free, which of them take the slots is the
//! schedule's: the step's decision lends them to `pick` as waiting requests and admits those its
//! answer names, in its order ([`Scheduler::enter_named`]).
//!
//! A media request is served through the same machine, its calls its positions
//! ([`super::media`]): its arrival, its home, the model's answer about it, its batches and what a
//! landed call tells its client are the media path's; every other effect is a token request's.
//!
//! The driver gives the machine `MoveGroup` for a request the schedule's answer places on another
//! group than its own (that work is formed in no step: the request moves first), `Lend` for a
//! request submitted to transfer once its first token is committed, `Store` / `Demote` /
//! `Prefetch` for host-tier offloading, eviction, and speculative group prefetching, and an
//! arrival's `import` for one submitted with a lend. A request's input images are inputs of its
//! arrival, whose blocks each step that reaches them encodes before its forward
//! ([`super::images`]).

mod admit;
mod adoption;
mod blocks;
mod bounds;
mod demand;
mod events;
mod handover;
#[cfg(test)]
mod migration_tests;
mod precopy;
pub(in crate::scheduler) use precopy::DEFAULT_FOLLOWER_TTL;
mod relief;
mod reserve;
mod step_chunks;
mod tier;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use hlse_core::Machine as _;
use hlse_core::serving::{
    Event as Emitted, Forget, Grow, Input, Launch, LaunchRow, Load, Output, Prefetch, RowOutcome,
};
use proto::request::{Event, FinishReason, RequestId};
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId};

use crate::batch::{BatchId, ScheduleOutput};
use crate::package::Waiting;

pub(super) use admit::{computation_root, isolation_salt};
pub(super) use bounds::Bound;
pub(super) use handover::{HandoverChannels, LentMeta, RelocateWait};
pub(super) use precopy::PrecopyHandle;
pub(super) use tier::{Listing, TierState};

use super::execution::Launched;
use super::handoff::{AfterReturn, ImportPhase};
use super::package::Fault;
use super::probes::BlockEvent;
use super::types::{Error, GrowItem};
use super::{Scheduler, WorkerGroup};

pub(super) use reserve::{Places, Reserve};

/// The serving schedule's fault for a value the serving machine refused, stated as the
/// router states the same value of a request it routes.
fn illegal(fault: &hlse_core::fault::Fault) -> Fault {
    match fault {
        hlse_core::fault::Fault::BeyondPending {
            request,
            tokens,
            pending,
        } => Fault::Illegal(format!(
            "{tokens} tokens of request {request}, which has {pending} pending"
        )),
        other => Fault::Illegal(format!("{other:?}")),
    }
}

/// How the host-tier store of one key ended ([`Scheduler::stored`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::scheduler::serving) enum StoreEnd {
    /// The host holds the copy this store made.
    Held,
    /// The host holds no copy from this store, for the reason the loss states. A key the pool
    /// copied nothing for ([`StoreLoss::Skipped`]) is not offered again; any other loss leaves
    /// the key to be offered again.
    Lost(crate::scheduler::StoreLoss),
}

impl StoreEnd {
    /// Whether the store failed rather than finding nothing to copy: a refusal, a host region
    /// short of room, a failed copy, a detached tier, or a dropped store.
    fn failed(&self) -> bool {
        matches!(self, Self::Lost(loss) if *loss != crate::scheduler::StoreLoss::Skipped)
    }
}

/// A `Load` under way: the owner the host tier's blocks are loaded into and, per block, its
/// class, position, key and whether its load ended well (`None`: not answered yet).
pub(super) struct Loading {
    pub(in crate::scheduler::serving) load: Load,
    pub(in crate::scheduler::serving) owner: OwnerId,
    /// Group index in [`Scheduler::groups`] hosting this load.
    pub(in crate::scheduler::serving) group: usize,
    pub(in crate::scheduler::serving) blocks: Vec<(u8, u32, Key, Option<bool>)>,
    /// The blocks, by index into `blocks`, whose load the pool found no room for: each is asked
    /// again once room returns ([`Scheduler::load_room`]).
    pub(in crate::scheduler::serving) short: Vec<usize>,
    /// Whether the load gives way to its group's shortage ([`Scheduler::yield_load`]): its
    /// short blocks are not asked again, and once the blocks in flight are answered every page
    /// it loaded is given back and it waits to start again ([`Scheduler::withdraw_load`]).
    pub(in crate::scheduler::serving) yielding: bool,
    /// The blocks, by index into `blocks`, the pool answered `Loaded` without a copy: the
    /// group's device holds the key already, and the owner's pages do not. The machine learns
    /// them as loaded, and the admission's map pins them as any shared block it finds.
    pub(in crate::scheduler::serving) unfilled: Vec<usize>,
    /// Resident device shared-block keys in `group` that this waiting request's prefix relies on
    /// alongside `blocks` to reach its target prefix-hit depth on admission. Protected from
    /// unheld-cache eviction and demotion while the load is non-yielding so loading suffix blocks
    /// from the host tier cannot self-evict the request's own resident prefix.
    pub(in crate::scheduler::serving) protected_keys: HashSet<Key>,
    /// `(context_index, key)` entries matching `protected_keys` for per-context evictable counts.
    pub(in crate::scheduler::serving) protected_by_ctx: Vec<(usize, Key)>,
    /// When the load began, for measuring the host-to-device `load` phase against its calibrated
    /// lower bound.
    pub(in crate::scheduler::serving) started: Instant,
}

/// A speculative group `Prefetch` under way: a temporary helper owner on `group` loading host-tier
/// blocks into the group's shared cache, detached once every block is answered.
pub(super) struct Prefetching {
    pub(in crate::scheduler::serving) prefetch: Prefetch,
    pub(in crate::scheduler::serving) owner: OwnerId,
    /// Group index in [`Scheduler::groups`] hosting this prefetch.
    pub(in crate::scheduler::serving) group: usize,
    pub(in crate::scheduler::serving) blocks: Vec<(u8, u32, Key, Option<bool>)>,
    /// Indices into `blocks` answered `Completion::Loaded` without a copy (already resident on
    /// device or absent on host).
    pub(in crate::scheduler::serving) unfilled: Vec<usize>,
    /// When the prefetch began, for host-to-device phase logging.
    pub(in crate::scheduler::serving) started: Instant,
}

/// The machine's outputs as effects.
impl Scheduler {
    /// Performs every output the machine queued, feeding back what answers at once (the model's
    /// `next`); the step's `Grow`s leave together, stamped per group; the tokens committed are
    /// sent at the end. Returns `(granted_reclaims, schedule_faulted)`.
    pub(super) fn perform(&mut self) -> (u64, bool) {
        self.perform_into(None, None)
    }

    /// Performs every output the machine queued, optionally recording every `Output::Store` key
    /// queued into `issued_stores`, and returns `(granted_reclaims, schedule_faulted)`. Each
    /// store emitted takes its units from the reservation `reservations` names for its class
    /// (a reclaim's stores, [`super::Reservations`]); with none, or for a class they do not
    /// name, from the free units no reservation holds.
    pub(super) fn perform_into(
        &mut self,
        issued_stores: Option<&mut HashSet<storage::Key>>,
        reservations: Option<&super::Reservations>,
    ) -> (u64, bool) {
        self.perform_with_forgets(issued_stores, reservations, None)
    }

    /// Performs every output the machine queued; when `deferred_forgets` is `Some`, pushes
    /// `Output::Forget` tokens there so burst completions (such as coalesced `Request::Lend`
    /// answers) can deliver every `Event::Migratable` before running scheduler-side block-release
    /// cleanup.
    fn perform_with_forgets(
        &mut self,
        mut issued_stores: Option<&mut HashSet<storage::Key>>,
        reservations: Option<&super::Reservations>,
        mut deferred_forgets: Option<&mut Vec<Forget>>,
    ) -> (u64, bool) {
        let mut grows = Vec::new();
        let mut emitted = Vec::new();
        let mut granted_reclaims: u64 = 0;
        let mut faulted = false;
        while let Some(output) = self.serving.next() {
            match output {
                Output::Admit(admit) => {
                    let id = admit.request();
                    self.admitted(id);
                }
                Output::Next(next) => self.ask(next),
                Output::Grow(grow) => grows.push(grow),
                Output::Launch(launch) => self.launch(launch),
                Output::Publish(publish) => self.publish(publish),
                Output::Seal(seal) => self.seal_blocks(seal),
                Output::Map(map) => self.map(&map),
                Output::Release(release) => self.release(&release),
                Output::Reclaim(reclaim) => {
                    if self.reclaimed(&reclaim) {
                        granted_reclaims += 1;
                    }
                }
                Output::Emit(emit) => {
                    let id = emit.request();
                    match emit.into_event() {
                        Emitted::Tokens(tokens) => {
                            self.count_committed(id, tokens.len());
                            let vocab = self.vocab_index();
                            if let Some(entry) = self.requests.get_mut(&id) {
                                if let (Some(matcher), Some(vocab)) =
                                    (&mut entry.grammar, vocab.as_deref())
                                {
                                    for &token in &tokens {
                                        matcher.advance_token(vocab, token);
                                    }
                                }
                                if entry.delivery.unsent.is_empty() && !tokens.is_empty() {
                                    emitted.push(id);
                                }
                                entry.delivery.unsent.extend(tokens);
                            }
                        }
                        Emitted::End(end) => self.end(id, end),
                    }
                }
                Output::Forget(forget) => {
                    if let Some(deferred) = deferred_forgets.as_deref_mut() {
                        deferred.push(forget);
                    } else {
                        self.forget(&forget);
                    }
                }
                Output::Migrate(migrate) => self.migrate(migrate),
                Output::Load(load) => self.load(load),
                Output::List(list) => self.enqueue_arrival_list(list),
                Output::Lend(lend) => self.lend(lend),
                Output::Import(import) => self.import(import),
                Output::Return(token) => self.give_lend_back(token),
                Output::Store(store) => {
                    if let Some(key) = self.store(store, reservations)
                        && let Some(issued) = issued_stores.as_deref_mut()
                    {
                        issued.insert(key);
                    }
                }
                Output::Prefetch(prefetch) => self.prefetch(prefetch),
                Output::Fault(fault) => {
                    faulted = true;
                    self.schedule_failed(illegal(&fault));
                }
            }
        }
        self.grow(grows);
        self.settle_deferred_misses();
        self.offer_blocks();
        if std::mem::take(&mut self.blocks.block_events) {
            self.close_block_event(&BlockEvent::Flush);
        }
        for id in emitted {
            if self
                .requests
                .get(&id)
                .is_some_and(|entry| !entry.delivery.unsent.is_empty())
            {
                self.send_tokens(id);
            }
        }
        self.respond_to_drain();
        (granted_reclaims, faulted)
    }

    /// `Admit`: the request's admission is recorded; its owner was attached as it arrived
    /// ([`Scheduler::admit`]).
    fn admitted(&mut self, id: RequestId) {
        let now = self.clock.now();
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        let handoff = entry.input.lend.is_some();
        entry.timing.admitted = Some(now);
        super::spans::admission_ends(entry);
        self.count_admitted(id, now);
        if handoff {
            self.obs.stats_dirty = true;
        }
    }

    /// `Next`: the model's answer over the request's view, the function interned in the function
    /// table; held while the consumer's window lacks room for the events of the steps in flight
    /// and the next one ([`Entry::has_room`]).
    fn ask(&mut self, next: hlse_core::serving::Next) {
        let id = next.request();
        let view = next.view();
        let forward = self.forward(id, view);

        let Some(entry) = self.requests.get_mut(&id) else {
            self.requests.mark_record_dirty(id);
            self.take(next.answer(forward));
            return;
        };
        if entry.delivery.mark_scheduled() {
            let event = Event::Scheduled {
                queued_at: super::types::unix_secs(entry.timing.arrival),
                scheduled_at: super::types::unix_secs(
                    entry.timing.admitted.unwrap_or(entry.timing.arrival),
                ),
                cached_tokens: entry.binding.cached as usize,
            };
            self.send_event(id, event);
            self.count_recomputed(id);
        }
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        entry.cursor.function = forward.map(|(function, _)| function);
        if self.hands_off(id, view) {
            return;
        }
        if self.holds(id, view, forward) {
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.delivery.held = Some((next, forward));
            }
            return;
        }
        self.requests.mark_record_dirty(id);
        self.take(next.answer(forward));

        // A model that states no next step of a request with nothing in flight ends it: nothing
        // would ask it again.
        if forward.is_none() && view.in_flight == 0 {
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.delivery.cancelled = Some(FinishReason::Stop);
            }
            self.take(Input::Cancelled { request: id });
        }
    }

    /// Whether the answer `forward` about request `id`, asked over `view`, waits:
    ///
    /// - while the consumer's window lacks room for the events of the steps in flight and the
    ///   next one ([`Entry::has_room`]);
    /// - past the record's prompt, while a step is in flight and the next step's row could not be
    ///   stated before it ends: the request bans a word of several tokens, whose ban depends on
    ///   the token the step in flight samples (vLLM's `apply_bad_words`), or the tokens the
    ///   steps in flight commit at least already reach the request's budget, so a step formed
    ///   now would sample past it.
    ///
    /// A held answer is given once credit returns ([`Scheduler::consumed`]) or the request's
    /// launched step ends ([`Scheduler::finish_launch`]).
    fn holds(
        &self,
        id: RequestId,
        view: hlse_core::serving::RequestView,
        forward: Option<(u32, u32)>,
    ) -> bool {
        let Some(entry) = self.requests.get(&id) else {
            return false;
        };
        // A request whose positions are being copied to another group forms no step until the
        // copy ends; one a shortage named to give way forms none until it is preempted; one
        // whose map was a miss forms none over the positions the pool did not pin.
        if entry.handoff.moving
            || entry.binding.admission.is_blocking()
            || self.is_yielding(id)
            || self.is_handing(id)
        {
            return true;
        }
        if let Some(holds) = self.media_holds(id, view) {
            return holds;
        }
        let issued = view.computed.saturating_add(view.in_flight);
        // A request that transfers forms no step past the chunk that ends its prompt: it lends
        // once the steps in flight end ([`Scheduler::hands_off`]).
        if entry.input.transfer
            && !entry.handoff.keeps
            && !entry.delivery.warm_up
            && issued >= view.prompt
        {
            return true;
        }
        let tokens = |positions: usize| {
            if issued < view.prompt {
                1
            } else {
                u32::try_from(positions).unwrap_or(u32::MAX)
            }
        };
        let ahead = tokens(view.in_flight);
        let step = forward.map_or(0, |(_, positions)| tokens(positions as usize));
        if !entry.has_room(ahead.saturating_add(step)) {
            return true;
        }
        if forward.is_none() || view.in_flight == 0 || issued < view.prompt {
            return false;
        }
        // Multi-token `bad_words_ids` and stateful constrained-decoding grammars depend on the
        // exact token committed by the previous step, so their next step waits until any in-flight
        // sampling step lands and advances the state before computing the next ban mask.
        let several = entry.grammar.is_some()
            || entry
                .input
                .sampling
                .bad_words_ids
                .iter()
                .any(|word| word.len() > 1);
        // Walk the request's actual in-flight steps in issue order, starting at `view.computed`.
        // Every step whose end reaches or passes `view.prompt` commits at least one token (the
        // chunk ending the prompt commits 1; every decode or variable-width verification step
        // commits >= 1). Using actual step widths avoids over-launching past `max_und_tokens`
        // when a request runs narrower steps than `1 + self.config.draft_tokens`.
        let mut cursor = view.computed;
        let mut committing = 0usize;
        let mut accounted = 0usize;
        let mut in_flight_steps: Vec<(u64, usize)> = self
            .exec
            .launched
            .values()
            .filter_map(|launched| {
                let bound = launched.pending_bound(id, None);
                (bound > 0).then_some((launched.step(), bound))
            })
            .collect();
        in_flight_steps.sort_unstable_by_key(|&(step, _)| step);
        for (_, bound) in in_flight_steps {
            cursor = cursor.saturating_add(bound);
            accounted = accounted.saturating_add(bound);
            if cursor >= view.prompt {
                committing += 1;
            }
        }
        if let Some(grow) = entry
            .owner
            .and_then(|(owner, _)| self.control.growing(owner.0))
        {
            let (base, top) = grow.positions();
            let bound = top.saturating_sub(base);
            if bound > 0 {
                cursor = cursor.saturating_add(bound);
                accounted = accounted.saturating_add(bound);
                if cursor >= view.prompt {
                    committing += 1;
                }
            }
        }
        if accounted < view.in_flight {
            let remaining = view.in_flight - accounted;
            let max_width = 1 + self.policy.config.draft_tokens;
            let prev_cursor = cursor;
            cursor = cursor.saturating_add(remaining);
            if prev_cursor >= view.prompt {
                committing += remaining.div_ceil(max_width);
            } else if cursor >= view.prompt {
                committing += 1 + (cursor - view.prompt).div_ceil(max_width);
            }
        }
        let budget = entry
            .input
            .max_und_tokens
            .saturating_sub(entry.input.generated_token_ids.len());
        several || view.generated.saturating_add(committing) >= budget
    }

    /// What the model says request `id` computes next over `view`: the function by its number and
    /// at most how many positions. A scheduler that asks no model (or whose model faulted)
    /// computes the rest of the prompt with its group's ingest function, then one position at a
    /// time with its progress function.
    fn forward(
        &mut self,
        id: RequestId,
        view: hlse_core::serving::RequestView,
    ) -> Option<(u32, u32)> {
        if let Some(answer) = self.media_forward(id, view) {
            return answer;
        }
        let issued = view.computed.saturating_add(view.in_flight);
        let constrained = self
            .requests
            .get(&id)
            .is_some_and(|entry| entry.grammar.is_some());
        let drafts = u32::try_from(self.policy.config.draft_tokens).unwrap_or(u32::MAX);
        // Device-proposed speculative drafts are not visible on the host when staging a step's
        // grammar ban mask, so constrained requests decode one token per step (`bound = 1`,
        // co-scheduled inside the active `verify` or `decode` batch) rather than applying state
        // S_0's ban mask across speculative draft positions.
        let effective_drafts = if constrained { 0 } else { drafts };
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let waiting = Waiting {
            prompt: count(view.prompt),
            generated: count(view.generated),
            computed: count(view.computed),
            in_flight: count(view.in_flight),
            uncomputed: if issued < view.prompt {
                count(view.prompt - issued)
            } else {
                1 + effective_drafts
            },
            media: None,
        };
        let empty = std::collections::BTreeMap::new();
        let extras: std::borrow::Cow<'_, std::collections::BTreeMap<String, String>> =
            match self.requests.get(&id) {
                Some(entry) => {
                    let has_forged = entry.input.extras.contains_key(super::ISOLATION_KEY);
                    match (entry.input.cache.isolation_key, has_forged) {
                        (Some(key), _) => {
                            let mut owned = entry.input.extras.clone();
                            owned.insert(super::ISOLATION_KEY.to_owned(), key.to_string());
                            std::borrow::Cow::Owned(owned)
                        }
                        (None, true) => {
                            let mut owned = entry.input.extras.clone();
                            owned.remove(super::ISOLATION_KEY);
                            std::borrow::Cow::Owned(owned)
                        }
                        (None, false) => std::borrow::Cow::Borrowed(&entry.input.extras),
                    }
                }
                None => std::borrow::Cow::Borrowed(&empty),
            };
        let asked = match self.schedule.next(waiting, &extras) {
            Some(Ok(forward)) => Some(forward),
            Some(Err(fault)) => {
                self.schedule_failed(fault);
                None
            }
            None => None,
        };
        let home = self.requests.homes.get(&id).copied().unwrap_or(0);
        // A request that resumed (a handoff's import, or a continuation whose admission found
        // its blocks) with every position but its last sampled token computed, and that has made
        // no call here, feeds that token to the group's progress function as the engine that
        // sampled it would have: the same numerical path, not a one-token ingest of the prompt
        // kernels, whose other rounding changes every later token's logits.
        //
        // On a speculating group (`drafts > 0`), routing directly to the verification function
        // (`count = 1`, `NO_PROPOSAL` in trailing future slots) co-schedules the continuation
        // inside the active verification batch rather than interrupting every decoding stream
        // with a solo 1-token prefill graph: `core` clamps `bound = 1 <= prompt - computed`,
        // `prepare_inputs` marks trailing slots inactive (`real = false`), `accept` commits
        // position 0 under every acceptance rule (greedy, sampled, block, synthetic), and the
        // drafter writes the drafter cache and proposes step 2's drafts in that same step.
        let resumed = view.in_flight == 0
            && view.computed.saturating_add(1) == view.prompt
            && self.requests.get(&id).is_some_and(|entry| {
                !entry.input.generated_token_ids.is_empty() && !entry.cursor.seen
            });
        let capacity = &self.groups.get(home)?.capacity;
        // Prefer a single-token (non-verify) progress function when `positions == 1`, and an
        // exact-stride verify function when `positions > 1`, falling back to `verify_function()`
        // or `progress_function()` so variable per-request step widths route cleanly.
        let progress_for = |positions: u32| -> Option<&str> {
            if positions > 1 {
                capacity
                    .buckets
                    .iter()
                    .find(|shape| {
                        shape.mode.is_progress()
                            && shape.rows > 0
                            && shape.tokens == shape.rows.saturating_mul(positions)
                            && capacity.serves(&shape.function)
                    })
                    .map(|shape| shape.function.as_ref())
                    .or_else(|| capacity.verify_function())
                    .or_else(|| capacity.progress_function())
            } else {
                capacity
                    .buckets
                    .iter()
                    .find(|shape| {
                        shape.mode.is_progress()
                            && shape.rows > 0
                            && shape.tokens == shape.rows
                            && capacity.serves(&shape.function)
                    })
                    .map(|shape| shape.function.as_ref())
                    .or_else(|| capacity.progress_function())
            }
        };
        // The group's batch function of a step of the request now: its ingest function while
        // prompt positions are left, then the progress/verify function matching the requested
        // step width (`positions`), defaulting to verification when the deployment drafts.
        let step = |positions: Option<u32>| {
            if resumed {
                let width = if drafts > 0 { 1 + drafts } else { 1 };
                progress_for(width)
            } else if issued < view.prompt {
                capacity.ingest_function()
            } else {
                let width = positions.unwrap_or(if effective_drafts > 0 {
                    1 + effective_drafts
                } else {
                    1
                });
                progress_for(width)
            }
        };
        let named = match asked {
            // A model names the function of its step (`forward` for a causal model's every
            // step); the group runs it as the batch function of that step, unless the name is
            // one of the group's own batch functions.
            Some(Some(forward)) => {
                let named = forward.function();
                let clamp_single = constrained && issued >= view.prompt;
                let positions = if resumed || clamp_single {
                    1
                } else {
                    forward.positions()
                };
                let function = if resumed {
                    step(Some(1))?
                } else if clamp_single {
                    progress_for(1)?
                } else if capacity.is_ingest(named) || capacity.is_progress(named) {
                    named
                } else {
                    step(Some(positions))?
                };
                Some((function.to_owned(), positions))
            }
            Some(None) => return None,
            None if issued < view.prompt => {
                Some((step(None)?.to_owned(), count(view.prompt - issued)))
            }
            None => {
                let verifies = effective_drafts > 0 && capacity.verify_function().is_some();
                let width = if verifies { 1 + effective_drafts } else { 1 };
                Some((step(Some(width))?.to_owned(), width))
            }
        };
        let named = named.map(|named| self.end_at_reach(id, view, named))?;
        let named = match self.fit_mutable_arena(id, home, view, named) {
            Ok(named) => named,
            Err(error) => {
                self.fail(error);
                return None;
            }
        };
        let (function, positions) = self.fit_images(id, view, named);
        Some((self.function_number(&function), positions))
    }

    /// Bounds a single prefill chunk on a dual-arena group (`[rw, ro]`) to at most the blocks that
    /// physically fit in `rw` at once whenever the request writes full blocks to `ro`: a prompt or
    /// preempted recomputation longer than `rw` otherwise asks `Grow` for more blocks than `rw`
    /// holds and livelocks on `Shortage` whenever `ro` is pinned and `rw` cannot expand. Aligning
    /// the chunk end to `rw`'s block capacity flushes all full blocks to `ro` before the next
    /// chunk allocates in `rw`.
    fn fit_mutable_arena(
        &self,
        id: RequestId,
        home: usize,
        view: hlse_core::serving::RequestView,
        (function, positions): (String, u32),
    ) -> Result<(String, u32), super::Error> {
        let issued = view.computed.saturating_add(view.in_flight);
        if issued >= view.prompt || positions <= 1 {
            return Ok((function, positions));
        }
        if !self
            .requests
            .get(&id)
            .is_some_and(|entry| entry.binding.writes)
        {
            return Ok((function, positions));
        }
        let Some(group) = self.groups.get(home) else {
            return Ok((function, positions));
        };
        let block_size = self.arenas.block_size.max(1);
        let first_block = issued / block_size;
        let mut cap = u32::MAX;
        for &class in &self.arenas.contexts {
            if self.arenas.overwritten.contains(&class) {
                continue;
            }
            let regs = group.regions(class);
            if regs.len() != 2 {
                continue;
            }
            let rw = self.arena(regs[0]);
            let ro = self.arena(regs[1]);
            // Include unmapped shared free-pool capacity that `DualExpandPolicy` can map into
            // `kv_rw` on demand so `fit_mutable_arena` does not artificially over-chunk prompts
            // when `kv_rw` is temporarily shrunk while `free_pool` holds available capacity.
            let rw_bytes = self
                .allocator
                .bytes(rw)
                .saturating_add(self.free_pool_bytes(rw, ro)?);
            let Some(places) = self.class_places(home, class) else {
                continue;
            };
            let block_bytes = places.bytes().get(&rw).copied().unwrap_or(0);
            if rw_bytes == 0 || block_bytes == 0 {
                continue;
            }
            let rw_blocks = usize::try_from(rw_bytes / block_bytes).unwrap_or(usize::MAX);
            if rw_blocks == 0 {
                continue;
            }
            let end_token = first_block
                .saturating_add(rw_blocks)
                .saturating_mul(block_size);
            let max_positions = u32::try_from(end_token.saturating_sub(issued))
                .unwrap_or(u32::MAX)
                .max(1);
            cap = cap.min(max_positions);
        }
        Ok((function, positions.min(cap)))
    }

    /// The prompt step `named` of request `id`, asked over `view`, ending at the nearest block
    /// boundary where the commit must leave an overwritten snapshot or sliding-window blocks
    /// rather than stepping past it:
    ///
    /// 1. The request's reach ([`Entry::reach`]): admission found every unbounded appended
    ///    context cached up to `reach`, yet no snapshot of an overwritten context (a recurrent
    ///    state) or no blocks of a windowed context there. Whenever stepping straight to
    ///    `view.prompt` would skip snapshotting `reach` (`view.prompt >= reach + block`) or pass
    ///    the oldest windowed block still read at `reach`, ending at `reach` commits them where
    ///    the cached blocks end so later prompts sharing that prefix start there. When a single
    ///    step to `view.prompt` already lands its snapshot at `reach` and passes no window block
    ///    read there (for example `reach == last` with `view.prompt % block != 0` and
    ///    block-aligned windows), the step is left unsplit.
    /// 2. The prompt's deepest reusable boundary `last = (view.prompt - 1) / block * block` for a
    ///    fresh prompt (`entry.input.generated_token_ids.is_empty()`) whenever stepping straight
    ///    to `view.prompt` would pass `last` (in particular, any multi-block prompt whose length
    ///    is a multiple of `block`, where `last == view.prompt - block`): otherwise a single
    ///    final step across `last` to `view.prompt` commits its snapshot at `view.prompt` (and
    ///    passes the oldest windowed block read at `last`), leaving nothing at `last` that an
    ///    identical reissue of the prompt can restore (since prefix matching stops strictly below
    ///    `view.prompt`). Ending once at `last` publishes both `last` (for reissues) and
    ///    `view.prompt` (for longer continuations on the following step).
    ///
    /// The positions computed are the same; only the step boundary moves. A request that
    /// publishes nothing, or a model with neither overwritten nor windowed contexts, is left as
    /// stated.
    fn end_at_reach(
        &self,
        id: RequestId,
        view: hlse_core::serving::RequestView,
        named: (String, u32),
    ) -> (String, u32) {
        let Some(entry) = self.requests.get(&id).filter(|entry| entry.binding.writes) else {
            return named;
        };
        let issued = view.computed.saturating_add(view.in_flight);
        if issued >= view.prompt {
            return named;
        }
        let has_overwritten = !self.arenas.overwritten.is_empty();
        let has_windowed = self.arenas.windows.iter().any(|&w| w > 0);
        if !has_overwritten && !has_windowed {
            return named;
        }
        let block = self.arenas.block_size.max(1);
        // Exact predicate matching `Contexts` (`commit_boundary` and `commit_passed`): whether a
        // single step ending at `view.prompt` fails to preserve an overwritten snapshot at block
        // boundary `at` or drops the oldest windowed block still read at `at`.
        let passes_boundary = |at: usize| -> bool {
            if at <= issued {
                return false;
            }
            if has_overwritten && view.prompt >= at.saturating_add(block) {
                return true;
            }
            self.arenas.windows.iter().copied().any(|w| {
                if w == 0 {
                    return false;
                }
                let oldest = at.saturating_sub(w) / block;
                (oldest + 1).saturating_mul(block).saturating_add(w) <= view.prompt
            })
        };
        let reach = entry.binding.reach as usize;
        let last = view.prompt.saturating_sub(1) / block * block;
        let stop_at_reach = passes_boundary(reach);
        let stop_at_last =
            entry.input.generated_token_ids.is_empty() && last > 0 && passes_boundary(last);
        let stop = match (stop_at_reach, stop_at_last) {
            (true, true) => Some(reach.min(last)),
            (true, false) => Some(reach),
            (false, true) => Some(last),
            (false, false) => None,
        };
        let Some(stop) = stop else {
            return named;
        };
        let (function, positions) = named;
        let until = u32::try_from(stop - issued).unwrap_or(u32::MAX);
        (function, positions.min(until))
    }

    /// Takes back every answer of the model that has not launched, at a boundary that changed
    /// the functions the groups serve or the positions a step of each carries (a generation's
    /// graphs, [`Scheduler::set_graphs`]): an answer given before names a function or a width
    /// the groups' graphs may no longer hold. The machine withdraws its open answer and asks
    /// every request again (`Input::Invalidate`); a held answer is formed again over the groups'
    /// graphs now, and the questions are answered over them. The placements a pause held back
    /// for the withdrawn answer are given to the machine after it: it saw those reservations
    /// unplaced, so it keeps their cells until the pool's answer, then releases them and asks
    /// their requests again.
    pub(super) fn invalidate_answers(&mut self) {
        self.control
            .take(hlse_core::serving::ControlInput::TakeDeferredPlaces);
        let mut placed = Vec::new();
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::DeliverPlace(grow) = out {
                placed.push(grow);
            }
        }

        let held: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|(_, entry)| entry.delivery.held.is_some())
            .map(|(id, _)| *id)
            .collect();
        for id in held {
            let Some((next, _)) = self
                .requests
                .get_mut(&id)
                .and_then(|entry| entry.delivery.held.take())
            else {
                continue;
            };
            let view = self.serving.view(id).unwrap_or(next.view());
            let forward = self.forward(id, view);
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.cursor.function = forward.map(|(function, _)| function);
                entry.delivery.held = Some((next, forward));
            }
        }

        self.take(Input::Invalidate);
        for grow in placed {
            self.requests.mark_record_dirty(grow.request());
            self.take(grow.placed());
        }
        self.perform();
    }

    /// Answers the question held about request `id` once it no longer waits
    /// ([`Scheduler::holds`]), over the request's facts as the machine states them now.
    pub(super) fn release_held(&mut self, id: RequestId) {
        let Some(entry) = self.requests.get_mut(&id) else {
            return;
        };
        let Some((next, forward)) = entry.delivery.held.take() else {
            return;
        };
        let view = self.serving.view(id).unwrap_or(next.view());
        if self.hands_off(id, view) {
            self.perform();
            return;
        }
        if self.holds(id, view, forward) {
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.delivery.held = Some((next, forward));
            }
            return;
        }
        self.requests.mark_record_dirty(id);
        self.take(next.answer(forward));
        self.perform();
    }

    /// Whether request `id` transfers (P/D's prefill side): it was submitted to transfer, its
    /// prompt is computed and a token sampled after it, and the pool did not refuse its lend.
    fn transfers(&self, id: RequestId, view: hlse_core::serving::RequestView) -> bool {
        self.requests.get(&id).is_some_and(|entry| {
            entry.input.transfer
                && !entry.handoff.keeps
                && !entry.delivery.warm_up
                && view.generated > 0
                && view.computed >= view.prompt
        })
    }

    /// Lends request `id`'s committed positions to the replica that continues it once it
    /// transfers with nothing in flight ([`Input::Lend`]): its open question is answered by
    /// nothing. Returns whether it did.
    fn hands_off(&mut self, id: RequestId, view: hlse_core::serving::RequestView) -> bool {
        if view.in_flight > 0 || !self.transfers(id, view) {
            return false;
        }
        if let Some(entry) = self.requests.get_mut(&id) {
            entry.delivery.held = None;
        }
        self.take(Input::Lend { request: id });
        true
    }

    /// Updates `entry.input.transfer` on active requests after a committed program swap:
    /// - `keep`: clears `transfer = false` and releases any answer held for a prior transfer so
    ///   the request continues decoding locally without spurious migration;
    /// - `handoff`: sets `transfer = true` and, when the request is already past its prompt and
    ///   idle in `Serving` (no step in flight, no reservation, no move/admission block), lends
    ///   immediately via [`Self::hands_off`]; in-flight decodes and prefills hand off on their
    ///   next step boundary or first token automatically.
    pub(super) fn set_transfer(
        &mut self,
        handoff: Vec<RequestId>,
        keep: Vec<RequestId>,
        reply: crossbeam_channel::Sender<()>,
    ) {
        for id in keep {
            let held = if let Some(entry) = self.requests.get_mut(&id) {
                entry.input.transfer = false;
                entry.delivery.held.is_some()
            } else {
                false
            };
            if held {
                self.release_held(id);
            }
        }
        if !handoff.is_empty() {
            let idle = self.serving.preemptible();
            let mut seen = HashSet::with_capacity(handoff.len());
            let mut lent_any = false;
            for id in handoff {
                if !seen.insert(id) {
                    continue;
                }
                let blocked = match self.requests.get_mut(&id) {
                    Some(entry) => {
                        entry.input.transfer = true;
                        entry.handoff.moving || entry.binding.admission.is_blocking()
                    }
                    None => continue,
                } || self.is_yielding(id)
                    || self.is_handing(id);
                if !blocked
                    && idle.contains(&id)
                    && !self.serving.unanswered(id)
                    && let Some(view) = self.serving.view(id)
                    && self.hands_off(id, view)
                {
                    lent_any = true;
                }
            }
            if lent_any {
                self.perform();
            }
        }
        let _ = reply.send(());
    }

    /// The step's `Grow`s, stamped per group with the sequence of the last batch of the step on
    /// the group, which writes the pages (the group's batches submitted, and one per function its
    /// requests' rows of the step run). The items of one group leave together
    /// (`Pair::submit_grows`): the pool asks its allocator one question for the step's pages,
    /// so the step waits for one round trip rather than one per row in turn. The pool checks a
    /// request's items before it changes anything and refuses the request whole when one of them
    /// fails (an owner moving, a position a copy writes, more bytes than an arena holds); such a
    /// request is asked again item by item, so one row's refusal does not short the step's other
    /// rows ([`Scheduler::grow_alone`]).
    fn grow(&mut self, grows: Vec<Grow>) {
        let mut functions: HashMap<usize, Vec<u32>> = HashMap::new();
        for grow in &grows {
            let id = grow.request();
            let function = self
                .requests
                .get(&id)
                .and_then(|entry| entry.cursor.function);
            let parts = functions.entry(grow.group() as usize).or_default();
            if let Some(function) = function
                && !parts.contains(&function)
            {
                parts.push(function);
            }
        }

        // The items per group, in the machine's order, with the stamp of the group's step.
        let mut steps: Vec<(GroupId, u64, Vec<GrowItem>)> = Vec::new();
        for grow in grows {
            let id = grow.request();
            let index = grow.group() as usize;
            let Some((owner, group)) = self.requests.get(&id).and_then(|entry| entry.owner) else {
                self.requests.mark_record_dirty(id);
                self.take(grow.short());
                continue;
            };
            let parts = functions.get(&index).map_or(1, Vec::len).max(1);
            let stamp = self.groups[index].submitted + parts as u64;
            let (base, top) = grow.positions();
            let checkpoint = self.checkpoint(id, base, top);
            let mut reaches: Vec<(u8, u32)> = grow
                .reserve()
                .iter()
                .filter_map(|&(context, through)| {
                    let class = *self.arenas.contexts.get(context)?;
                    Some((class, u32::try_from(through).unwrap_or(u32::MAX)))
                })
                .collect();
            // Every overwritten context holds its live page from the request's first step, and
            // the checkpoint the step writes.
            for &class in &self.arenas.overwritten {
                if !reaches.iter().any(|(reached, _)| *reached == class) {
                    reaches.push((class, checkpoint));
                }
            }
            match steps
                .iter_mut()
                .find(|(of, at, _)| *of == group && *at == stamp)
            {
                Some((.., items)) => items.push((owner, reaches)),
                None => steps.push((group, stamp, vec![(owner, reaches)])),
            }
            self.control
                .take(hlse_core::serving::ControlInput::TrackGrow {
                    owner: owner.0,
                    grow,
                });
            self.exec.grow_asked.insert(owner, service::span::now());
        }
        for (group, stamp, items) in steps {
            self.pair.submit_grows(group, stamp, items);
        }
    }

    /// The pool answered the reservation of `owner`: its request's `grow` stage ends.
    fn grown(&mut self, owner: OwnerId) {
        let Some(asked) = self.exec.grow_asked.remove(&owner) else {
            return;
        };
        let trace = self
            .control
            .growing(owner.0)
            .and_then(|grow| self.requests.get(&grow.request()))
            .map_or(0, |entry| entry.input.trace);
        super::spans::grown(trace, asked);
    }

    /// Asks again, each alone, the items of a `Grow` of several items the pool refused whole,
    /// those whose step still waits for them: the pool refused the request for one item's sake,
    /// and each item is placed, short or refused on its own.
    fn grow_alone(&mut self, group: GroupId, stamp: u64, items: &[GrowItem]) {
        for item in items {
            if self.control.growing_contains(item.0.0) {
                self.pair.submit(runtime::Request::Grow {
                    group,
                    stamp,
                    items: vec![item.clone()],
                });
            }
        }
    }

    /// `Launch`: the group's rows as one token batch per function, each submitted to the
    /// executor. A row whose request cannot be stated fails, and the rest of its part runs.
    fn launch(&mut self, launch: Launch) {
        let index = launch.group() as usize;
        let Some(group) = self.groups.get(index).map(|group| group.id()) else {
            let rows = launch.rows().len();
            for row in launch.rows() {
                self.requests.mark_record_dirty(row.request);
            }
            self.take(launch.finished((0..rows).map(|_| RowOutcome::Failed).collect()));
            return;
        };
        let rows: Vec<LaunchRow> = launch.rows().clone();
        let mut outcomes: Vec<Option<RowOutcome>> = rows.iter().map(|_| None).collect();

        // The parts, in the order their functions first appear.
        let mut parts: Vec<(u32, Vec<usize>)> = Vec::new();
        for (position, row) in rows.iter().enumerate() {
            match parts
                .iter_mut()
                .find(|(function, _)| *function == row.function)
            {
                Some((_, positions)) => positions.push(position),
                None => parts.push((row.function, vec![position])),
            }
        }

        let key = (launch.step(), index);
        let mut submitted = 0;
        let now = Instant::now();
        for (function, mut positions) in parts {
            let name = self
                .exec
                .functions
                .get(function as usize)
                .cloned()
                .unwrap_or_default();
            let forming = service::span::now();
            let batch = loop {
                if positions.is_empty() {
                    break None;
                }
                let part: Vec<LaunchRow> = positions.iter().map(|&p| rows[p].clone()).collect();
                let id = BatchId(self.exec.next_batch_raw());
                match self.batch_of(id, group, &name, &part) {
                    Ok(batch) => break Some(batch),
                    Err(bad) => {
                        let position = positions.remove(bad.min(positions.len() - 1));
                        tracing::error!(
                            request = %rows[position].request,
                            function = %name,
                            "a launched row states no batch row: it fails"
                        );
                        outcomes[position] = Some(RowOutcome::Failed);
                    }
                }
            };
            let Some(batch) = batch else {
                continue;
            };
            super::spans::placed(batch.id.0, self.exec.answer_asked_ns, forming);
            super::spans::formed(&batch, forming, &self.requests);
            let _ = self.alloc_batch();
            self.exec.batches.insert(batch.id, (key, positions));
            // The batch takes the group's next sequence now, whether it is submitted at once or
            // waits for a place in the group's queue: the batches reach the executor in this
            // order, so the stamp of a `Grow` the step's batches write counts it.
            self.groups[index].submitted += 1;
            self.count_submitted(&batch, now);
            self.exec.queued_at.insert(batch.id.0, service::span::now());
            self.groups[index].queued.push_back(batch);
            submitted += 1;
        }

        // The launch is kept before its batches leave the queue: a batch's rows are stated again
        // from its launched rows as it leaves (`Scheduler::restate`).
        let launched = Launched::new(launch, outcomes, submitted);
        if submitted == 0 {
            self.finish_launch(launched, None);
        } else {
            self.exec.insert_launched(key, launched);
        }
        self.submit_queued(index);
    }

    /// Gives group `group`'s workers a batch of no rows to carry out the moves the last step
    /// passed them, when this step formed none for the group (`worker::empty`): a worker
    /// carries a move out with the next batch it runs, and a group whose requests all wait for
    /// the `Grow` that waits for the move forms none, which would leave the move, the `Grow` and
    /// the requests waiting for ever. A group that formed a batch needs none, so the carrier
    /// takes no place in its queue from a batch with rows. The batch takes the group's next
    /// sequence, as every batch does, runs no forward, and its output changes nothing but the
    /// group's batches in flight ([`Scheduler::update`]).
    pub(super) fn carry(&mut self, group: runtime::GroupId) {
        let Some(index) = self.group_index(group) else {
            return;
        };
        let Some((function, mode)) = carrier_function(&self.groups[index].capacity) else {
            return;
        };
        let function: std::borrow::Cow<'static, str> = function.into();
        let id = self.alloc_batch();
        let batch = ScheduleOutput {
            id,
            group,
            function: function.clone(),
            // Stamped as every batch is (`Scheduler::seal`): the worker runs it under the
            // generation it serves, starts the queued copies and carries the moves the copy
            // budget admits.
            kernels: self.policy.generations.kernels(),
            schedule: self.policy.generations.schedule(),
            revision: self.policy.budget.revision,
            copy_budget: self.policy.budget.copy_budget,
            shape: crate::batch::Shape {
                function,
                mode,
                rows: 0,
                tokens: 0,
                extent: crate::batch::BatchExtent::None,
            },
            requests: Vec::new(),
            columns: crate::batch::Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        };
        self.groups[index].submitted += 1;
        self.exec.queued_at.insert(batch.id.0, service::span::now());
        // If the front queued batch is waiting on a pin or clone copy, place the empty carrier
        // ahead of it so the copy it waits on is not deadlocked behind it.
        let front_waits = self.groups[index].queued.front().is_some_and(|queued| {
            queued.requests.iter().any(|id| {
                self.requests
                    .get(id)
                    .is_some_and(|entry| entry.binding.admission.unanswered > 0)
            })
        });
        if front_waits {
            self.groups[index].queued.push_front(batch);
        } else {
            self.groups[index].queued.push_back(batch);
        }
        self.submit_queued(index);
    }

    /// Submits group `index`'s queued batches, in order, while fewer than its queue depth are on
    /// the device: a step of several functions launches one batch per function, and a group
    /// holds at most `queue_depth` batches at once.
    pub(super) fn submit_queued(&mut self, index: usize) {
        self.submit_queued_while(index, |_| true);
    }

    /// Submits group `index`'s queued batches in FIFO order while fewer than `queue_depth` are on
    /// the device and `ready(front)` holds for the front batch.
    pub(super) fn submit_queued_while(
        &mut self,
        index: usize,
        mut ready: impl FnMut(&ScheduleOutput) -> bool,
    ) {
        loop {
            let Some(group) = self.groups.get(index) else {
                return;
            };
            let depth = u32::try_from(group.config.queue_depth.max(1)).unwrap_or(u32::MAX);
            if group.in_flight >= depth {
                return;
            }
            let Some(front) = group.queued.front() else {
                return;
            };
            if !ready(front) {
                return;
            }
            // A batch reads its rows' earlier positions through the executor's tables. A row
            // whose request waits for a pin's or a clone's answer would read a position the
            // answer has not entered yet. The group's batches wait in order until the answer is
            // read ([`Scheduler::responded`]).
            let waits = front.requests.iter().any(|id| {
                self.requests
                    .get(id)
                    .is_some_and(|entry| entry.binding.admission.unanswered > 0)
            });
            if waits {
                return;
            }
            let Some(group) = self.groups.get_mut(index) else {
                return;
            };
            let Some(mut batch) = group.queued.pop_front() else {
                return;
            };
            group.in_flight += 1;
            let activates =
                (!batch.requests.is_empty() || batch.columns.calls() > 0) && !group.reported_active;
            let group_id = group.layout.id;
            if activates {
                group.reported_active = true;
            }
            self.record_batches_in_flight();
            self.control
                .take(hlse_core::serving::ControlInput::ClearCarrier {
                    group: u32::from(batch.group.0),
                });
            if let Some(formed) = self.exec.queued_at.remove(&batch.id.0) {
                super::spans::submitted(batch.id.0, formed);
            }

            // The releases stated so far reach the workers' tables before the batch, and a row
            // that continues from the device is stated where the machine expects it now: a
            // landing while the batch waited may have taken its request's later steps back and
            // released the blocks past them (`Scheduler::restate`).
            self.pair.flush(self.executor.as_ref());
            if let Some((key, positions)) = self.exec.batches.get(&batch.id)
                && let Some(launched) = self.exec.launched.get(key)
            {
                let step = launched.step();
                let rows = launched.rows_at(positions);
                self.restate(&mut batch, step, &rows);
            }
            if activates {
                self.executor.set_group_active(group_id, true);
            }
            self.executor.submit(batch);
        }
    }

    /// The end of a launched step: every row's outcome, a row with none failed.
    pub(in crate::scheduler::serving) fn finish_launch(
        &mut self,
        launched: Launched,
        batch: Option<u64>,
    ) {
        let (launch, outcomes) = launched.into_finish();
        let requests: Vec<RequestId> = launch.rows().iter().map(|row| row.request).collect();
        // The prompt chunks that computed and sampled nothing: each through the end of the
        // positions it staged.
        let chunks: Vec<(RequestId, usize)> = launch
            .rows()
            .iter()
            .zip(&outcomes)
            .filter_map(|(row, outcome)| match (row.staged, outcome) {
                (Some((_, to)), RowOutcome::Done { tokens, .. }) if tokens.is_empty() => {
                    Some((row.request, to))
                }
                _ => None,
            })
            .collect();
        for &id in &requests {
            self.requests.mark_record_dirty(id);
        }
        let taking = service::span::now();
        self.take(launch.finished(outcomes));
        let performing = service::span::now();
        self.perform();
        if let Some(batch) = batch {
            super::spans::finished(batch, taking, performing);
        }
        // A chunk that samples nothing states the position its request's contexts reached, which
        // the daemon keeps in the request's record (`Event::Commit`); a chunk that samples states
        // its position by its token. Only what the machine committed is stated: a request that
        // ended with the landing is told nothing more.
        for (id, to) in chunks {
            let reached = self
                .serving
                .view(id)
                .is_some_and(|view| view.computed >= to);
            if reached && let Ok(num_computed_tokens) = u32::try_from(to) {
                self.send_event(
                    id,
                    Event::Commit {
                        num_computed_tokens,
                    },
                );
            }
        }
        // Scores of tokens the machine did not commit (past a stop) are not sent; an answer held
        // until a step of the request ended is given now.
        for id in requests {
            if let Some(entry) = self.requests.get_mut(&id) {
                entry.delivery.scores.clear();
            }
            self.release_held(id);
        }
    }

    /// Submits `keys` for batched `Request::Evict`.
    pub(super) fn submit_evicts(&mut self, keys: Vec<storage::Key>) {
        if keys.is_empty() {
            return;
        }
        self.pair.submit_evicts(keys);
    }

    /// Submits any granted reclaim keys queued by [`Scheduler::reclaimed`] in ring-sized `Evict`
    /// batches: maintenance keys on the cold lane, every other key (a shortage reclaim, whose
    /// freed pages a waiting `Grow` is retried on) on the hot lane.
    pub(super) fn flush_evicts(&mut self) {
        if self.blocks.evicts.pending_evicts.is_empty() {
            return;
        }
        let keys = self.blocks.evicts.pending_evicts.take();
        let marked = &self.blocks.evicts.maintenance;
        let (maintenance, online): (Vec<storage::Key>, Vec<storage::Key>) =
            keys.into_iter().partition(|key| marked.contains(key));
        // A mark whose key never became pending (a reclaim the machine refused, or a block that
        // vanished or waits behind its store) is dropped with the rest, so a later reclaim of the
        // same key is classified afresh.
        self.blocks.evicts.maintenance.clear();
        self.pair.submit_maintenance_evicts(maintenance);
        self.submit_evicts(online);
    }

    /// Marks `block`'s coming reclaim as maintenance, before its `Input::Reclaim` or
    /// `Input::Demote` is taken: [`Scheduler::flush_evicts`] submits its eviction on the cold lane.
    pub(in crate::scheduler) fn reclaim_for_maintenance(&mut self, block: usize) {
        if let Some(key) = self.blocks.catalogue.key_of(block) {
            self.blocks.evicts.maintenance.insert(key);
        }
    }

    /// Re-submits keys the buffer pool kept while an in-flight batch held their releasing stamp,
    /// preserving `Lane::Cold` routing for maintenance evictions so retries never jump onto
    /// `Lane::Hot`.
    pub(super) fn evict_kept(&mut self) {
        if self.blocks.evicts.kept.is_empty() {
            return;
        }
        let keys = self.blocks.evicts.kept.take();
        let marked = &self.blocks.evicts.kept_maintenance;
        let (maintenance, online): (Vec<storage::Key>, Vec<storage::Key>) =
            keys.into_iter().partition(|key| marked.contains(key));
        self.blocks.evicts.kept_maintenance.clear();
        self.pair.submit_maintenance_evicts(maintenance);
        self.submit_evicts(online);
    }

    /// Removes keys that `Serving` just learned or committed as live cached blocks from pending
    /// evictions, preventing stale `Request::Evict` submissions from evicting newly re-learned
    /// blocks.
    pub(super) fn clear_evict_retries<S: std::hash::BuildHasher>(
        &mut self,
        keys: &HashSet<storage::Key, S>,
    ) {
        self.blocks.evicts.clear_retries(keys);
        for key in keys {
            self.blocks.reserve.kept(key);
        }
        self.pair.cancel_held_evict_keys(keys);
    }

    /// Single-key variant of [`Self::clear_evict_retries`] for `Completion::Committed` and
    /// `Completion::Duplicate`.
    pub(super) fn clear_evict_retry_key(&mut self, key: &storage::Key) {
        self.blocks.evicts.clear_retry_key(key);
        self.blocks.reserve.kept(key);
        self.pair.cancel_held_evict_key(key);
    }

    /// Whether every group that caches `key` currently holds it (`holder_count > 0`), so no group
    /// may evict it until a holder release drops at least one caching group to zero holders.
    fn is_key_held_all_caching_groups(&self, key: &Key) -> bool {
        let contexts = self.serving.contexts();
        let digest = hlse_core::key::Key(key.0);
        if self.groups.len() <= 1 {
            return contexts.holder_count(0, &digest) > 0;
        }
        let mut any_holder = false;
        for group in 0..self.groups.len() {
            if contexts.holder_count(group, &digest) > 0 {
                any_holder = true;
            } else if contexts
                .shared_entry(group, &digest)
                .is_some_and(|e| e.id.is_some())
            {
                return false;
            }
        }
        any_holder
    }

    /// Synchronizes block `block`'s held flag in `Blocks::evictable` with `Contexts`.
    pub(super) fn sync_catalogue_held(&mut self, block: usize) {
        let Some(key) = self.blocks.catalogue.key_of(block) else {
            return;
        };
        let held = self.is_key_held_all_caching_groups(&key);
        self.blocks.catalogue.set_held(block, held);
    }

    /// Synchronizes held state in `Blocks::evictable` for every block ID in `ids` after an
    /// additive transition (`learned`, `migrated`, `loaded`). Blocks already marked held across
    /// every caching group stay held and are skipped without re-probing `Contexts::holder_count`.
    pub(super) fn sync_catalogue_held_ids(&mut self, ids: &[usize]) {
        for &block in ids {
            if !self.blocks.catalogue.is_held(block) {
                self.sync_catalogue_held(block);
            }
        }
    }

    /// Synchronizes `Blocks::evictable` for any shared block bound to `id` whose holder count in
    /// `Contexts` has already dropped to zero (for example immediately after `Input::Preempt` or
    /// `Input::Cancelled`, before `self.perform()` drains `Output::Release` / `Output::Forget`).
    pub(in crate::scheduler) fn sync_unheld_request_blocks(&mut self, id: RequestId) {
        let Some(entry) = self.requests.get(&id) else {
            return;
        };
        if entry.binding.shared.is_empty() {
            return;
        }
        let home = self.requests.homes.get(&id).copied();
        let contexts = self.serving.contexts();
        let now = Instant::now();
        for &key in entry.binding.shared.descending_values() {
            let now_unheld = match home {
                Some(h) => contexts.holder_count(h, &hlse_core::key::Key(key.0)) == 0,
                None => true,
            };
            if now_unheld {
                let _ = self.blocks.catalogue.release_by_key(&key, now);
            }
        }
    }

    /// Releases resident-prefix load protection on `keys` in `Blocks::evictable`.
    pub(super) fn unprotect_loading_keys<'a>(&mut self, keys: impl IntoIterator<Item = &'a Key>) {
        for key in keys {
            self.blocks.catalogue.unprotect_for_load(key);
        }
    }

    /// Ends the load at `position` of [`Scheduler::loading`], every block of which the pool
    /// answered: the machine learns the identities of the blocks loaded, in the load's order up
    /// to the first not loaded (`Load::loaded`), and admits the request, whose map finds those
    /// positions filled. A block loaded past that one is a page of the owner the machine never
    /// learns: the owner releases it and the pool evicts its copy, so that no page holds room
    /// that nothing names. Then the loads waiting behind may start.
    pub(in crate::scheduler::serving) fn finish_load(&mut self, position: usize) {
        if self.tier.loading[position].yielding {
            self.withdraw_load(position);
            return;
        }
        let loading = self.tier.loading.remove(position);
        self.unprotect_loading_keys(&loading.protected_keys);
        let id = loading.load.request();
        let mut ids = Vec::new();
        let mut filled = Vec::new();
        let mut stray = Vec::new();
        // Past the first block not loaded, the machine learns none.
        let mut past = false;
        for (index, (class, at, key, ok)) in loading.blocks.iter().enumerate() {
            let held = !loading.unfilled.contains(&index);
            match (*ok == Some(true), past) {
                (true, false) => {
                    ids.push(self.blocks.catalogue.identity(*key, *class));
                    if held {
                        self.tier.unfilled_loaded.remove(key);
                        filled.push((*class, *at));
                    } else {
                        self.tier.unfilled_loaded.insert(*key);
                    }
                }
                (true, true) if held => stray.push((*class, *at, *key)),
                (true, true) => {}
                (false, _) => past = true,
            }
        }
        let mut evicts = Vec::with_capacity(stray.len());
        for (class, at, key) in &stray {
            self.pair.submit(runtime::Request::Release {
                owner: loading.owner,
                class: *class,
                at: *at,
                count: 1,
                after: Vec::new(),
            });
            evicts.push(*key);
        }
        self.submit_evicts(evicts);
        // The prompt's tokens the loads cover, each once: a block of every appended context
        // covers the same positions, so the context that loaded the most blocks counts them.
        // A request's host hit is counted once, as its hit is: a request preempted and
        // resumed, which loads again what the device gave up meanwhile, finds no new one.
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        let mut loaded_bytes: u64 = 0;
        for &(class, _) in &filled {
            *per_class.entry(class).or_default() += 1;
            loaded_bytes = loaded_bytes.saturating_add(self.class_block_bytes(class));
        }
        if !filled.is_empty() {
            let load_ms = self
                .clock
                .now()
                .saturating_duration_since(loading.started)
                .as_secs_f64()
                * 1e3;
            let lower_bound_ms = self
                .tier
                .host_link_bytes_per_second
                .filter(|&bps| bps > 0)
                .map(|bps| loaded_bytes as f64 / bps as f64 * 1e3);
            tracing::info!(
                phase = "load",
                scheduler = self.policy.index,
                request = id.0,
                blocks = filled.len(),
                bytes = loaded_bytes,
                load_ms,
                lower_bound_ms,
                "loaded cached KV blocks from host tier"
            );
        }
        let deepest = per_class.values().copied().max().unwrap_or(0);
        let tokens = u32::try_from(deepest * self.arenas.block_size).unwrap_or(u32::MAX);
        if let Some(entry) = self.requests.get_mut(&id)
            && let Some(host_tokens) = entry.binding.admission.record_host_load(filled, tokens)
        {
            self.obs.stats.prefix_cache_stats.host_hits = self
                .obs
                .stats
                .prefix_cache_stats
                .host_hits
                .saturating_add(u64::from(host_tokens));
        }
        self.note_cache_blocks(&ids);
        // The blocks the machine learns below are on the device again.
        let on_device: Vec<Key> = loading
            .blocks
            .iter()
            .take_while(|block| block.3 == Some(true))
            .map(|block| block.2)
            .collect();
        self.take(loading.load.loaded(ids.clone()));
        self.sync_catalogue_held_ids(&ids);
        self.perform();
        self.leave_closed_host(on_device);
        // The loads waiting behind this one may start now that it holds no room unfilled.
        self.start_loads();
        self.try_finish_detach_host();
    }

    /// Ends the load at `position` of [`Scheduler::loading`] that gave way
    /// ([`Scheduler::yield_load`]), every block of which the pool answered, without its
    /// request learning anything: the owner releases every block loaded and the pool evicts
    /// its copy, so the room returns to the group's shortage, and the load waits again at the
    /// head of the loads not started; it starts again once its group has room for its request
    /// ([`Scheduler::start_loads`]). Its request still waits, holding no position, and is
    /// admitted once with the whole of what the host holds for it.
    pub(in crate::scheduler::serving) fn withdraw_load(&mut self, position: usize) {
        let loading = self.tier.loading.remove(position);
        if !loading.yielding {
            self.unprotect_loading_keys(&loading.protected_keys);
        }
        let mut evicts = Vec::new();
        for (index, (class, at, key, ok)) in loading.blocks.iter().enumerate() {
            if *ok != Some(true) || loading.unfilled.contains(&index) {
                continue;
            }
            self.pair.submit(runtime::Request::Release {
                owner: loading.owner,
                class: *class,
                at: *at,
                count: 1,
                after: Vec::new(),
            });
            evicts.push(*key);
        }
        self.submit_evicts(evicts);
        self.tier.loads_waiting.push_front(loading.load);
        self.try_finish_detach_host();
    }

    /// `Forget`: the request's owner is detached and its entry leaves. Its home group holds the
    /// owner's slot row until the pool answers the `Detach` ([`Scheduler::detached`]); a lent
    /// owner's row is the lend's, which the pool gives back when the lend ends.
    /// `Forget`: the request leaves the scheduler. Every slot, owner, and shared-block catalogue
    /// reference is released now.
    fn forget(&mut self, forget: &Forget) {
        self.forget_with_seen(forget, None);
    }

    /// Completes a handoff `Request::Lend` answered `Completion::Done`: updates standing-lend and
    /// drain tracking, informs the serving machine (`lend.taken()` or `lend.refused()` when
    /// cancelled mid-flight), and performs the resulting outputs (emitting `Event::Migratable`
    /// immediately while optionally deferring `Output::Forget` to the end of a coalesced burst).
    pub(in crate::scheduler) fn complete_lent_handoff(
        &mut self,
        owner: OwnerId,
        deferred_forgets: Option<&mut Vec<Forget>>,
    ) {
        let Some(lend) = self.handoff.lending.remove(&owner) else {
            return;
        };
        let id = lend.request();
        // A request that ended while its lend was on the way (a cancellation) was told of its end
        // and of no lend: no continuation will name the lend the pool took, so nothing but its
        // lender ends it. The lend is not kept: the request is forgotten as one that lent nothing,
        // and the `Detach` of its owner that follows ends the lend at the pool with the owner.
        let ended = self
            .requests
            .get(&id)
            .is_none_or(|entry| entry.delivery.ended);
        if ended {
            tracing::info!(
                request = id.0,
                owner = owner.0,
                "a lend of a request that ended is not kept"
            );
            self.hand_lent(id, None);
            self.take(lend.refused());
            self.perform_with_forgets(None, None, deferred_forgets);
            self.note_standing_lend_ended(owner);
            return;
        }
        // The lend holds the committed positions `[0, through)`, which the continuation's prompt
        // (the record whose tokens were all sent) extends.
        let tokens = u32::try_from(lend.through()).unwrap_or(u32::MAX);
        // A drain's lend migrates the request for the drain's cause, so the daemon routes its
        // continuation as a drain's; a P/D lend hands it off.
        let cause = if lend.drains() || self.lends_for_hand(id) {
            self.lifecycle
                .drain
                .as_ref()
                .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause)
        } else {
            proto::request::MigrationCause::Handoff
        };
        // The root of the keys and class representations the request's blocks were computed under:
        // an importer of another root publishes nothing the request commits.
        let root = self
            .requests
            .homes
            .get(&id)
            .map(|&home| self.lend_root(home));
        let mut entered_standing = false;
        if let Some(entry) = self.requests.get_mut(&id) {
            let lent = proto::request::Lend {
                endpoint: self.policy.config.storage.clone(),
                session: self.handoff.session,
                owner: owner.0,
                tokens,
                root,
            };
            entry.handoff.lent = Some((lent, cause));
            // The pool keeps the lent owner's slot row until the lend ends (its importer returns
            // it, its lease passes, or this scheduler detaches the owner): the row counts on its
            // group until then, so that no owner is attached to a row the pool has not freed.
            if let Some(&home) = self.requests.homes.get(&id) {
                self.handoff.standing.insert(
                    owner,
                    super::handoff::StandingLend {
                        request: id,
                        home,
                        drain: lend.drains(),
                        detaching: false,
                    },
                );
                entered_standing = true;
            }
        }
        self.note_lent(id, owner);
        if !entered_standing {
            self.note_standing_lend_ended(owner);
        }
        tracing::info!(
            request = id.0,
            owner = owner.0,
            tokens,
            drain = lend.drains(),
            "a handoff's lend stands"
        );
        // A drain's reply waits until the pool tells that this lend ended. If a rollback `Resume`
        // already cancelled the drain while this `Request::Lend` was in flight, the lend ends at
        // once, so that its pages and its slot row never stand under `kv_cache_config.lease ==
        // None`.
        let mut cancelled_drain_lend = false;
        if lend.drains() {
            self.control
                .take(hlse_core::serving::ControlInput::RecordDrainLent {
                    owner: owner.0,
                    request: id,
                });
            while let Some(out) = self.control.next() {
                if matches!(out, hlse_core::serving::ControlOutput::EndOwnLend { .. }) {
                    cancelled_drain_lend = true;
                }
            }
        }
        self.pair.lent(owner);
        if cancelled_drain_lend {
            if let Some(standing) = self.handoff.standing.get_mut(&owner) {
                standing.detaching = true;
            }
            self.end_own_lend(owner);
        }
        self.hand_lent(id, Some(owner));
        self.take(lend.taken());
        self.perform_with_forgets(None, None, deferred_forgets);
    }

    /// Runs a batch of deferred `Output::Forget` tokens collected across a coalesced `Lend` burst,
    /// deduplicating already-released shared prefix keys within the burst, and triggers
    /// `give_back` once lending drains.
    pub(in crate::scheduler) fn finish_deferred_forgets(
        &mut self,
        forgets: Vec<Forget>,
        check_give_back: bool,
    ) {
        if forgets.len() > 1 {
            let mut seen_unheld: HashSet<Key, super::catalogue::FastBuildHasher> =
                HashSet::default();
            for forget in &forgets {
                self.forget_with_seen(forget, Some(&mut seen_unheld));
            }
        } else {
            for forget in &forgets {
                self.forget_with_seen(forget, None);
            }
        }
        if check_give_back && self.handoff.lending.is_empty() && self.serving.drained() {
            self.give_back();
        }
    }

    fn forget_with_seen(
        &mut self,
        forget: &Forget,
        mut seen_unheld: Option<&mut HashSet<Key, super::catalogue::FastBuildHasher>>,
    ) {
        let id = forget.request();
        self.obs.shortage_warned.remove(&id);
        self.control
            .take(hlse_core::serving::ControlInput::ClearLacked { request: id });
        let home = self.requests.homes.remove(&id);
        let Some(entry) = self.remove_entry(id) else {
            let _ = self.cleanup_request_import(id, None);
            self.unhold(home);
            return;
        };
        // The shared blocks it still held may have lost their last holder. Release in descending
        // `(context, index)` order so leaf/tail blocks enter the oldest end of each class's LRU
        // queue ahead of earlier prefix blocks (protecting block 0 of a prefix hash chain).
        let shared = entry.binding.into_release_order();
        let now = Instant::now();
        let has_bounds = !self.arenas.bounds.is_empty();
        let mut unheld_shared = false;
        let mut unheld_for_bounds: Vec<Key> = Vec::new();
        if !shared.is_empty() {
            let contexts = self.serving.contexts();
            for key in shared {
                if seen_unheld.as_ref().is_some_and(|seen| seen.contains(&key)) {
                    continue;
                }
                let now_unheld = match home {
                    Some(h) => contexts.holder_count(h, &hlse_core::key::Key(key.0)) == 0,
                    None => true,
                };
                if now_unheld {
                    if let Some(seen) = seen_unheld.as_deref_mut() {
                        seen.insert(key);
                    }
                    if self.blocks.catalogue.release_by_key(&key, now) {
                        if home.is_some() {
                            unheld_shared = true;
                        }
                        if has_bounds {
                            unheld_for_bounds.push(key);
                        }
                    }
                }
            }
        }
        for key in unheld_for_bounds {
            self.note_unheld_key_for_bounds(key);
        }
        // A load under way into the owner, or waiting to start, ends with it: the machine
        // forgot the request.
        let mut dropped_loading = Vec::new();
        let mut idx = 0;
        while idx < self.tier.loading.len() {
            if self.tier.loading[idx].load.request() == id {
                dropped_loading.push(self.tier.loading.remove(idx));
            } else {
                idx += 1;
            }
        }
        for loading in dropped_loading {
            if !loading.yielding {
                self.unprotect_loading_keys(&loading.protected_keys);
            }
        }
        self.tier.loads_waiting.retain(|load| load.request() != id);
        // Single reclamation entry point for all active request-owned imports (in-place adoption,
        // cross-replica handoffs, and intra-engine group migrations across Lending, Importing, and
        // Committing stages).
        let (dropped_handoff, dropped_transfer) =
            self.cleanup_request_import(id, entry.owner.map(|(owner, _)| owner));
        if let Some((owner, _)) = entry.owner {
            self.cancel_intra_group_follow(owner);
        }
        match entry.owner {
            Some((owner, _)) if entry.handoff.lent.is_none() => {
                self.control
                    .take(hlse_core::serving::ControlInput::ClearOwnerInflight { owner: owner.0 });
                self.exec.grow_asked.remove(&owner);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
                if unheld_shared && let Some(home) = home {
                    self.arenas.ro_releasing_owners.insert(owner, home);
                }
                match home {
                    Some(home) => {
                        self.control
                            .take(hlse_core::serving::ControlInput::StartDetach {
                                owner: owner.0,
                                home,
                            });
                    }
                    None => self.unhold(home),
                }
            }
            // An owner a lend took is the lend's: the pool keeps it, and its slot row, until
            // the lend ends. The request leaves its group here; the row stays counted with the
            // standing lend ([`HandoffState::standing`]).
            _ => self.unhold(home),
        }
        if unheld_shared
            && entry.handoff.lent.is_none()
            && let Some(home) = home
        {
            self.notify_group_ro_donor_freed(home);
        }
        if dropped_transfer {
            self.wake_short_imports();
        }
        if dropped_handoff && !self.serving.has_pending_imports() {
            self.admit();
        }
        if entry.delivery.warm_up {
            self.arrive_behind_warm_up(id);
        }
    }

    /// The warm-up request `id` left: a request of the daemon that took its id arrives now.
    pub(in crate::scheduler::serving) fn arrive_behind_warm_up(&mut self, id: RequestId) {
        let (behind, others): (Vec<_>, Vec<_>) = std::mem::take(&mut self.requests.behind_warm_up)
            .into_iter()
            .partition(|(input, ..)| input.request_id() == id);
        self.requests.behind_warm_up = others;
        for (input, window, conditions) in behind {
            self.arrive(input, window, false, conditions);
        }
    }
}

impl Scheduler {
    /// Decrements group `home`'s optimistic `held` owner count without signalling that the pool
    /// freed a slot row (used when `Request::Attach` itself failed and never claimed a row in
    /// `BufferPool`).
    fn unwind_held(&mut self, home: Option<usize>) {
        if let Some(group) = home.and_then(|home| self.groups.get_mut(home)) {
            match group.held.checked_sub(1) {
                Some(next) => group.held = next,
                None => {
                    debug_assert!(
                        false,
                        "worker group {} held-slot underflow",
                        group.config.id.0
                    );
                    tracing::error!(
                        group = group.config.id.0,
                        "worker group held-slot counter underflow"
                    );
                }
            }
        }
    }

    /// Group `home` (by index) holds one owner fewer: the request left it.
    pub(in crate::scheduler::serving) fn unhold(&mut self, home: Option<usize>) {
        if home.and_then(|home| self.groups.get(home)).is_some() {
            self.unwind_held(home);
            self.slot_row_freed();
        }
    }

    /// A slot row came free at the pool: an owner was detached, or a standing lend ended. A
    /// row past the step-page-backed slots leaves the region before another owner is attached,
    /// and the moves and returns that waited for a row go on. Waiting requests are admitted by
    /// the step that reads the completion.
    pub(in crate::scheduler::serving) fn slot_row_freed(&mut self) {
        self.trim_slot_rows();
        if self.handoff.has_waiting_move_slots() {
            self.flush_waiting_move_slots();
        }
        if !self.handoff.pending_returns.is_empty() {
            self.flush_pending_returns();
        }
    }

    /// The pool answered the `Detach` of `owner`, or the import of a move that `owner` lent to.
    /// `after` are the stamps of the batches the pool frees the owner's slot row behind: the
    /// stamps the `Detach` it took carries, none for a lend's import (the lend stood only once
    /// its stamps were reached) or for a `Detach` it refused. The home group takes another owner
    /// once each of those batches returned ([`Scheduler::retire`]): an `Attach` the pool takes
    /// before its `completed` word passed them finds the row still taken.
    pub(super) fn detached(&mut self, owner: OwnerId, after: &[(GroupId, u64)]) {
        // A standing lend this scheduler ended by detaching the lent owner
        // ([`Scheduler::end_own_lend`]): the pool freed the row it kept for the lend, and the
        // drain and any `Message::EndLends` stop waiting for it. A `Detach` the pool refused
        // named an owner whose lend its importer had returned already, which `Returned` told.
        let ended_standing = self.handoff.standing.remove(&owner);
        if let Some(standing) = &ended_standing {
            self.slot_row_freed();
            self.note_standing_lend_ended(owner);
            self.obs.emit(super::Output::LendEnded(standing.request));
        }
        self.lend_ended(owner);
        // The pool freed the owner's pages or published them as cached blocks: none is the
        // owner's any more.
        self.allocator.forget_owner(owner);
        if ended_standing.is_some() {
            self.notify_all_ro_donor_freed();
            self.retry_drain_shrink();
            self.respond_to_drain();
        }
        self.handoff.in_place.remove(&owner);
        self.handoff.already_sealed.remove(&owner);
        self.handoff.adoptions_done.remove(&owner);
        let waits: Vec<(usize, u64)> = after
            .iter()
            .filter_map(|&(group, stamp)| {
                let index = self.group_index(group)?;
                (self.groups[index].returned() < stamp).then_some((index, stamp))
            })
            .collect();
        self.control
            .take(hlse_core::serving::ControlInput::Detached {
                owner: owner.0,
                waits,
            });
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::UnholdSlot { home } = out {
                if let Some(index) = home
                    && let Some(group) = self.groups.get_mut(index)
                {
                    group.clear_refused_chunks();
                }
                self.unhold(home);
            }
        }
    }

    /// The batches of group `index` returned up to a later one: each slot row that waited for
    /// no other batch is free at the pool, and its home group takes another owner.
    pub(in crate::scheduler::serving) fn retire(&mut self, index: usize) {
        let Some(returned) = self.groups.get(index).map(WorkerGroup::returned) else {
            return;
        };
        self.control
            .take(hlse_core::serving::ControlInput::GroupReturned {
                group: index,
                stamp: returned,
            });
        let mut freed = Vec::new();
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::UnholdSlot { home: Some(home) } = out {
                freed.push(home);
            }
        }
        for home in freed {
            self.unhold(Some(home));
        }
        if let Some(group_id) = self.groups.get(index).map(WorkerGroup::id) {
            self.clear_bound_deferred_retires(group_id, returned);
        }
    }
}

impl Scheduler {
    /// The host tier's write policy: every block a commit published of a class with a host tier is
    /// offered to the machine to store there, once; a sliding window's block only when the window
    /// still reads it at an aligned boundary of the request's prompt (the deepest a reissue of the
    /// prompt can reuse, and the prompt's last), so that a later prompt that reuses that boundary
    /// finds its window on the host.
    pub(in crate::scheduler::serving) fn offer(
        &mut self,
        request: RequestId,
        blocks: Vec<(usize, usize, Key, usize)>,
    ) {
        if self.tier.hosted.is_empty() {
            return;
        }
        let block = self.arenas.block_size.max(1);
        let prompt = self.requests.get(&request).map(|entry| entry.prompt.len());
        let boundaries: Vec<usize> = prompt
            .map(|len| vec![len.saturating_sub(1) / block * block, len / block * block])
            .unwrap_or_default();
        for (context, index, key, id) in blocks {
            let Some(&class) = self.arenas.contexts.get(context) else {
                continue;
            };
            if !self.tier.hosted.contains(&class) || self.tier.offered.contains(&key) {
                continue;
            }
            let window = self.arenas.windows.get(context).copied().unwrap_or(0);
            let end = (index + 1) * block;
            let kept = window == 0
                || boundaries
                    .iter()
                    .any(|&boundary| end <= boundary && end + window > boundary);
            if !kept {
                continue;
            }
            self.tier.offered.insert(key);
            self.take(Input::Store { block: id });
        }
        self.perform();
    }

    /// Applies a completion the queue pair read, after the executor took what it maps.
    pub(super) fn responded(&mut self, request: Option<runtime::Request>, completion: Completion) {
        let Some(request) = request else {
            return self.unsolicited(completion);
        };
        if let runtime::Request::Detach { owner, after } = &request {
            // The `Detach` the pool took frees its row behind the stamps it carries; one it
            // refused named no owner the pool holds, nor a row.
            let taken = matches!(completion, Completion::Done);
            if !taken {
                self.arenas.ro_releasing_owners.remove(owner);
            }
            self.detached(*owner, if taken { after } else { &[] });
        }
        // A pin's or take's answer, whatever it is, ends the wait of its request's queued batches:
        // the executor's tables now hold what the pool gave (a refusal ends the request instead).
        let held = match &request {
            runtime::Request::Pin { owner, .. } | runtime::Request::Take { owner, .. } => {
                self.request_of(*owner)
            }
            _ => None,
        };
        if let Some(entry) = held.and_then(|id| self.requests.get_mut(&id)) {
            entry.binding.admission.unanswered =
                entry.binding.admission.unanswered.saturating_sub(1);
        }
        match (&request, completion) {
            (runtime::Request::Attach { owner, .. }, Completion::Attached { .. }) => {
                if let Some(id) = self.request_of(*owner)
                    && let Some(entry) = self.requests.get(&id)
                    && entry.input.transfer
                    && entry.input.lend.is_none()
                    && self.handoff.session != 0
                {
                    self.obs.emit(super::Output::FollowReady {
                        request: id,
                        session: self.handoff.session,
                        owner: *owner,
                    });
                }
            }
            (
                runtime::Request::Attach { owner, group },
                completion @ (Completion::Shortage { .. } | Completion::Refused { .. }),
            ) => {
                self.attach_failed(*owner, *group, &completion);
            }
            (runtime::Request::Owners, completion) => self.owners_answered(completion),
            // A take of a continuation's in-place adoption of its lent blocks.
            (
                runtime::Request::Take {
                    owner, class, at, ..
                },
                completion,
            ) if self.adoption_taking(*owner) => {
                self.adoption_taken(*owner, *class, *at, &completion);
            }
            (runtime::Request::Grow { .. }, Completion::Place { owner, blocks, .. }) => {
                // The overwritten classes' positions the placement gave: a live page, of which
                // the machine never has a cell, and checkpoints, which the request holds until a
                // commit snapshots them. A `Grow` answered `Shortage` placed none of them.
                if let Some(entry) = self
                    .request_of(owner)
                    .and_then(|id| self.requests.get_mut(&id))
                {
                    entry.binding.strays.extend(
                        blocks
                            .iter()
                            .filter(|(class, ..)| self.arenas.overwritten.contains(class))
                            .map(|(class, at, _)| (*class, *at)),
                    );
                }
                if let Some(id) = self.request_of(owner) {
                    // Its step is placed: the group owes it nothing any more.
                    self.control
                        .take(hlse_core::serving::ControlInput::ClearLacked { request: id });
                }
                self.grown(owner);
                self.control
                    .take(hlse_core::serving::ControlInput::GrowPlaced { owner: owner.0 });
                let mut deliver = Vec::new();
                while let Some(out) = self.control.next() {
                    if let hlse_core::serving::ControlOutput::DeliverPlace(grow) = out {
                        deliver.push(grow);
                    }
                }
                for grow in deliver {
                    self.requests.mark_record_dirty(grow.request());
                    self.take(grow.placed());
                    self.perform();
                }
            }
            (
                runtime::Request::Grow { items, .. },
                Completion::Shortage {
                    owner,
                    rollback_pages: _,
                },
            ) => {
                let owner = owner.or_else(|| items.first().map(|(owner, _)| *owner));
                if let Some(owner) = owner {
                    self.grown(owner);
                    self.control
                        .take(hlse_core::serving::ControlInput::GrowShort { owner: owner.0 });
                    let mut shorted = Vec::new();
                    while let Some(out) = self.control.next() {
                        if let hlse_core::serving::ControlOutput::GrowShort { grow, credited } = out
                        {
                            shorted.push((grow, Places::from_page_places(&credited)));
                        }
                    }
                    for (grow, credited) in shorted {
                        let (_, top) = grow.positions();
                        let index = grow.group() as usize;
                        let id = grow.request();
                        self.requests.mark_record_dirty(id);
                        self.take(grow.short());
                        self.perform();
                        self.relieve(id, index, top, credited, "shortage");
                    }
                }
            }
            (
                runtime::Request::Grow {
                    group,
                    stamp,
                    items,
                },
                Completion::Refused { .. },
            ) if items.len() > 1 => {
                self.grow_alone(*group, *stamp, items);
            }
            (runtime::Request::Grow { items, .. }, Completion::Refused { cause }) => {
                let mut short = Vec::new();
                for (owner, _) in items {
                    self.grown(*owner);
                    self.control
                        .take(hlse_core::serving::ControlInput::GrowShort { owner: owner.0 });
                    let mut got = None;
                    while let Some(out) = self.control.next() {
                        if let hlse_core::serving::ControlOutput::GrowShort { grow, credited } = out
                        {
                            got = Some((grow, Places::from_page_places(&credited)));
                        }
                    }
                    if let Some((grow, credited)) = got {
                        let id = grow.request();
                        let (_, top) = grow.positions();
                        let index = grow.group() as usize;
                        self.requests.mark_record_dirty(id);
                        self.take(grow.short());
                        // The pool refuses pages past what an arena holds now: a context within
                        // the growth the arena has outstanding waits for the room, as a shortage
                        // does; with none outstanding, it ends.
                        let writes = self
                            .requests
                            .get(&id)
                            .is_none_or(|entry| entry.binding.writes);
                        if cause == runtime::Cause::Size {
                            match self.holds_alone(index, top, writes, relief::Extent::Reach) {
                                Ok(true) => {
                                    short.push((id, index, top, credited));
                                    continue;
                                }
                                Ok(false) => {}
                                Err(error) => {
                                    self.fail(error);
                                    return;
                                }
                            }
                        }
                        self.refuse(
                            id,
                            format!("the buffer pool refused the request's pages: {cause:?}"),
                        );
                    }
                }
                self.perform();
                for (id, index, top, credited) in short {
                    self.relieve(id, index, top, credited, "refused for size");
                }
            }
            // A pin that holds fewer blocks than it named leaves the request's prefix without
            // the values the machine maps there: the request cannot run on it.
            (
                runtime::Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, .. },
            ) if blocks.len() < keys.len() => {
                for key in keys.iter().take(blocks.len()) {
                    self.tier.unfilled_loaded.remove(key);
                }
                // An admission's map short of blocks another session evicted is a miss: the
                // request is admitted again without them once every run of the map is
                // answered ([`Scheduler::map_settled`]). Only a pin of no admission's map ends
                // its request.
                let mapping = self.map_answered(*owner, *class, *at);
                let short = mapping && self.map_short(*owner, *class, *at, keys, blocks.len());
                if short {
                    self.map_settled(*owner);
                } else if let Some(id) = self.request_of(*owner) {
                    self.refuse(
                        id,
                        format!(
                            "the buffer pool holds {} of the {} cached blocks the request's \
                             prefix maps",
                            blocks.len(),
                            keys.len()
                        ),
                    );
                    self.perform();
                }
            }
            (
                runtime::Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Pinned { blocks, .. },
            ) => {
                for key in keys.iter().take(blocks.len()) {
                    self.tier.unfilled_loaded.remove(key);
                }
                // The run is whole: the request goes on once its map's every run is answered.
                if self.map_answered(*owner, *class, *at) {
                    self.map_settled(*owner);
                }
            }
            (
                runtime::Request::Pin {
                    owner,
                    class,
                    at,
                    keys,
                },
                Completion::Refused { cause },
            ) => {
                // A refused run of an admission's map pinned nothing: a miss over the whole run,
                // as a run answered short.
                let mapping = self.map_answered(*owner, *class, *at);
                if mapping && self.map_short(*owner, *class, *at, keys, 0) {
                    tracing::info!(
                        owner = owner.0,
                        ?cause,
                        "the buffer pool refused a run of an admission's map: a miss"
                    );
                    self.map_settled(*owner);
                } else if let Some(id) = self.request_of(*owner) {
                    self.refuse(
                        id,
                        format!("the buffer pool refused the request's cached prefix: {cause:?}"),
                    );
                    self.perform();
                }
            }
            (runtime::Request::Commit { .. }, completion) => {
                self.committed(&request, &completion);
            }
            (
                runtime::Request::Seal {
                    owner, class, at, ..
                },
                completion,
            ) => {
                if !matches!(completion, Completion::Done) {
                    tracing::debug!(
                        owner = owner.0,
                        class = *class,
                        at = *at,
                        completion = ?completion,
                        "pool did not seal private block"
                    );
                }
            }
            (runtime::Request::List, completion) => {
                if self.listed(completion) {
                    self.admit();
                    self.perform();
                }
            }
            // The lend took effect: the request ends here, naming the lend, and its owner is the
            // lend's from now on.
            (runtime::Request::Lend { owner, .. }, Completion::Done)
                if !self.handoff.lending.contains_key(owner) =>
            {
                self.move_lent(*owner);
            }
            (runtime::Request::Lend { owner, .. }, Completion::Done) => {
                self.complete_lent_handoff(*owner, None);
                if self.handoff.lending.is_empty() && self.serving.drained() {
                    self.give_back();
                }
            }
            (runtime::Request::Lend { owner, .. }, Completion::Refused { cause })
                if self.handoff.lending.contains_key(owner) =>
            {
                if let Some(lend) = self.handoff.lending.remove(owner) {
                    let id = lend.request();
                    tracing::warn!(
                        request = id.0,
                        ?cause,
                        "the buffer pool refused a lend: the request runs on here"
                    );
                    if let Some(entry) = self.requests.get_mut(&id) {
                        entry.handoff.keeps = true;
                    }
                    self.hand_lent(id, None);
                    self.take(lend.refused());
                    self.perform();
                    self.note_standing_lend_ended(*owner);
                    if self.handoff.lending.is_empty() && self.serving.drained() {
                        self.give_back();
                    }
                }
            }
            // All `Request::Import` workflows (pre-copy holders, cross-replica handoffs, and
            // intra-engine group migrations) dispatch through the single `HandoffState::imports`
            // table.
            (runtime::Request::Import { owner, tables, .. }, completion) => {
                match self.handoff.imports.get(owner).map(|entry| &entry.phase) {
                    Some(ImportPhase::Following { .. }) => {
                        self.holder_followed(*owner, &completion);
                    }
                    Some(ImportPhase::Handoff { .. }) => match completion {
                        Completion::Imported { .. } => {
                            if let Some(pending) = self.handoff.imports.remove(owner)
                                && let ImportPhase::Handoff { token, transfer } = pending.phase
                            {
                                self.complete_import(
                                    *owner,
                                    token,
                                    tables,
                                    Some((transfer.began, transfer.submitted_at)),
                                );
                                self.perform();
                                self.wake_short_imports();
                                if !self.serving.has_pending_imports() {
                                    self.admit();
                                }
                            }
                        }
                        Completion::Shortage { rollback_pages, .. } => {
                            self.import_short(*owner, !rollback_pages.is_empty());
                        }
                        // The pool copied nothing, and a lend it refused to import from, or
                        // failed to read, may stand still: this request is the one that answers
                        // it. The lend is returned, and the import fails in the machine once the
                        // pool answered the return ([`AfterReturn::Fail`]).
                        Completion::Failed | Completion::Refused { .. } => {
                            if let Some(pending) = self.handoff.imports.remove(owner)
                                && let ImportPhase::Handoff { token, transfer } = pending.phase
                            {
                                tracing::warn!(
                                    request = %token.request(),
                                    owner = owner.0,
                                    ?completion,
                                    "the import of a lend failed: the lend is returned and the \
                                     request computes its prompt here"
                                );
                                self.return_failed_handoff(
                                    *owner,
                                    pending.home,
                                    pending.lender,
                                    token,
                                    transfer.request,
                                );
                            }
                        }
                        _ => {}
                    },
                    // The lend was returned, or stood no more: whatever the pool answered, the
                    // lender waits for this import no longer.
                    Some(ImportPhase::Returning { .. }) => {
                        if let Some(pending) = self.handoff.imports.remove(owner)
                            && let ImportPhase::Returning { then } = pending.phase
                        {
                            match then {
                                AfterReturn::Fail(token) => {
                                    self.count_import(None);
                                    self.release_adopted(*owner);
                                    self.take(token.failed());
                                    self.perform();
                                    self.wake_short_imports();
                                    if !self.serving.has_pending_imports() {
                                        self.admit();
                                    }
                                }
                                AfterReturn::Resume(token) => {
                                    self.take(token.returned());
                                    self.perform();
                                }
                                AfterReturn::Detach(_) => {
                                    self.control.take(
                                        hlse_core::serving::ControlInput::StartDetach {
                                            owner: owner.0,
                                            home: pending.home,
                                        },
                                    );
                                    self.pair.submit(runtime::Request::Detach {
                                        owner: *owner,
                                        after: Vec::new(),
                                    });
                                }
                            }
                        }
                    }
                    Some(ImportPhase::Moving { .. }) => match completion {
                        Completion::Imported { .. } => {
                            self.move_imported(*owner);
                        }
                        Completion::Shortage { rollback_pages, .. } => {
                            self.import_short(*owner, !rollback_pages.is_empty());
                        }
                        Completion::Failed | Completion::Refused { .. } => {
                            tracing::warn!(
                                owner = owner.0,
                                ?completion,
                                "cross-group move import did not succeed"
                            );
                            self.move_failed(*owner);
                        }
                        _ => {}
                    },
                    Some(ImportPhase::Seed { .. } | ImportPhase::Adopting { .. }) | None => {
                        if matches!(completion, Completion::Refused { .. }) {
                            tracing::warn!(
                                ?request,
                                ?completion,
                                "the buffer pool refused a request"
                            );
                        }
                    }
                }
            }
            (
                runtime::Request::Lend { owner, .. },
                completion @ (Completion::Failed | Completion::Refused { .. }),
            ) if !self.handoff.lending.contains_key(owner) => {
                tracing::warn!(
                    owner = owner.0,
                    ?completion,
                    "cross-group move lend did not succeed"
                );
                // A move whose lend failed leaves the request on its old owner; refuse and detach
                // it cleanly without touching the target group.
                if !self.move_failed(*owner) {
                    tracing::warn!(?request, ?completion, "the buffer pool refused a request");
                }
            }
            (runtime::Request::Evict { keys: asked }, Completion::Evicted { keys }) => {
                // `Serving` forgot every reclaimed key; update `Reserve` directly from the pool's
                // receipt (confirmed evicted keys wait on `Completion::Freed`, kept keys clear
                // immediately without any batch-count expiry). Any kept key while a batch is in
                // flight waits behind a stamped `Release`/`Detach` for re-eviction.
                let evicted: HashSet<storage::Key, crate::scheduler::catalogue::FastBuildHasher> =
                    keys.iter().copied().collect();
                for key in asked {
                    if evicted.contains(key) {
                        self.blocks.reserve.confirm_evicted(key);
                    } else {
                        self.blocks.reserve.kept(key);
                    }
                }
                for key in &keys {
                    self.blocks.evicts.clear_evicted(key);
                }
                self.count_evicted(keys.len());
                if !keys.is_empty() {
                    self.wake_short_imports();
                    self.retry_drain_shrink();
                }
                // Retain un-evicted keys whenever an in-flight batch OR an active copy (tail
                // clone, host-tier store, or host-tier load) holds source pages in the buffer
                // pool so `evict_kept()` retries them once that batch or copy's `Finish` lands
                // rather than permanently leaking pages forgotten by `Serving`.
                let has_active_hold = self.groups.iter().any(|group| group.in_flight > 0)
                    || !self.blocks.cloning.is_empty()
                    || !self.tier.store_copies.is_empty()
                    || !self.tier.load_copies.is_empty();
                let from_cold =
                    self.pair.last_completion_lane() == Some(storage::queue::Lane::Cold);
                if has_active_hold {
                    for key in asked {
                        if !evicted.contains(key) {
                            let already_kept = self.blocks.evicts.kept.contains(key);
                            self.blocks.evicts.kept.push(*key);
                            if from_cold && !already_kept {
                                self.blocks.evicts.kept_maintenance.insert(*key);
                            } else if !from_cold {
                                self.blocks.evicts.kept_maintenance.remove(key);
                            }
                        }
                    }
                } else {
                    for key in asked {
                        if !evicted.contains(key) {
                            self.blocks.evicts.clear_evicted(key);
                        }
                    }
                }
                self.respond_to_drain();
            }
            (runtime::Request::Evict { keys }, Completion::Refused { .. }) => {
                for key in keys {
                    self.blocks.reserve.kept(key);
                }
            }
            (runtime::Request::SetTarget { arena, .. }, Completion::Resized { bytes }) => {
                // The bytes the allocator was given before this answer, which a shrink the pool
                // takes short keeps ([`Scheduler::resized`]).
                let given = self.allocator.bytes(*arena);
                if let Err(fault) = self.allocator.resized(*arena, bytes) {
                    self.fail(Error::Schedule(fault));
                    return;
                }
                self.resized(*arena, bytes, given);
            }
            (
                runtime::Request::Release { owner, after, .. }
                | runtime::Request::Detach { owner, after },
                Completion::Done,
            ) => {
                self.note_bound_deferred_retire_for_owner(*owner, after);
                self.handle_release_done(&[*owner]);
            }
            (runtime::Request::SetTarget { arena, bytes }, Completion::Refused { cause }) => {
                self.target_refused(*arena, *bytes, cause);
            }
            (_, Completion::Refused { cause }) => {
                tracing::warn!(?request, ?cause, "the buffer pool refused a request");
            }
            _ => {}
        }
        if held.is_some() {
            for index in 0..self.groups.len() {
                self.submit_queued(index);
            }
        }
    }

    /// A completion the pool wrote of its own: the allocator's question, a move, places freed or
    /// fixed, the end of a lend.
    fn unsolicited(&mut self, completion: Completion) {
        let answers = match completion {
            Completion::Upcall {
                question,
                migrate,
                demands,
                held,
                arena,
            } => {
                let read = service::span::now();
                let migrate_instance = (migrate && demands.is_empty())
                    .then(|| self.allocator.upcall_instance(arena, &demands, &held))
                    .flatten();
                if let Some(ref held_pages) = held
                    && (!self.arenas.in_flight_publishes.is_empty()
                        || !self.arenas.parked_publishes.is_empty())
                {
                    if let Some(target_arena) = arena {
                        self.arenas
                            .in_flight_publishes
                            .prune_absent_held(|dst_arena| dst_arena == target_arena, held_pages);
                        self.arenas
                            .parked_publishes
                            .prune_absent_held(|src_arena| src_arena == target_arena, held_pages);
                    } else if let Some(inst) =
                        self.allocator.upcall_instance(arena, &demands, &held)
                    {
                        let allocator = &self.allocator;
                        self.arenas.in_flight_publishes.prune_absent_held(
                            |dst_arena| allocator.arena_in_instance(dst_arena, inst),
                            held_pages,
                        );
                        self.arenas.parked_publishes.prune_absent_held(
                            |src_arena| allocator.arena_in_instance(src_arena, inst),
                            held_pages,
                        );
                    }
                }
                // An empty periodic `migrate(&[])` that moves nothing is answered without
                // snapshotting all request records and indexing owners on every step completion.
                let answers = if migrate
                    && demands.is_empty()
                    && self.allocator.migrates_nothing(arena)
                {
                    self.allocator
                        .answer((question, true), arena, &demands, held, |_| None, |_| 0)
                } else {
                    if !self.allocator.uses_builtin() {
                        self.sync_schedule_inputs();
                    }
                    if demands.is_empty() {
                        self.allocator.answer(
                            (question, migrate),
                            arena,
                            &demands,
                            held,
                            |_| None,
                            |_| 0,
                        )
                    } else {
                        let requests = &self.requests;
                        let serving = &self.serving;
                        self.allocator.answer(
                            (question, migrate),
                            arena,
                            &demands,
                            held,
                            |owner| requests.request_of(owner),
                            |req_id| {
                                let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
                                if serving.view(req_id).is_some() {
                                    return serving.stated(req_id).unwrap_or(0);
                                }
                                if let Some(record) = serving.requests().get(req_id).filter(|_| {
                                    requests.get(&req_id).is_some_and(|e| !e.delivery.ended)
                                }) {
                                    return count(record.prompt.len() + record.generated.len());
                                }
                                requests
                                    .get(&req_id)
                                    .map_or(0, |entry| count(entry.prompt.len()))
                            },
                        )
                    }
                };
                super::spans::answered(question, &demands, read);
                if let Ok(ref reqs) = answers
                    && migrate_instance.is_some()
                {
                    self.note_compact_migrate_answer(migrate_instance, reqs);
                }
                // Maintain the exact deduplicated set of parked cross-arena dual-arena publish
                // source pages (`kv_rw -> kv_ro`): record every source page whose `Allocate(ro)`
                // returned `None`, and clear every source page that just placed in `ro`.
                if !migrate
                    && let Ok(ref reqs) = answers
                    && let Some(runtime::Request::Reply { offsets, .. }) = reqs.first()
                {
                    for (demand, offset) in demands.iter().zip(offsets.iter()) {
                        if let Some(runtime::Location::Page(src)) = demand.copy_of
                            && src.arena != demand.arena
                            && self.dual_pair(demand.arena) == Some((src.arena, demand.arena))
                        {
                            if offset.is_some() {
                                self.arenas
                                    .parked_publishes
                                    .remove_src(src.arena, src.offset);
                            } else {
                                self.arenas.parked_publishes.record_unplaced(
                                    src.arena,
                                    src.offset,
                                    demand.arena,
                                    demand.bytes,
                                    demand.align.max(1),
                                );
                            }
                        }
                    }
                }
                // When an `allocate` answer leaves demands unplaced in either half of a dual-arena
                // pair (`[rw, ro]`), trigger free-pool expansion, same-side LRU eviction in `ro`,
                // or cross-frontier migration immediately.
                if !migrate
                    && answers.is_ok()
                    && let Some(unplaced_map) =
                        self.allocator.unplaced_places_for_upcall(arena, &demands)
                {
                    let mut unplaced_by_arena: BTreeMap<u32, Places> = BTreeMap::new();
                    for (&(arena, bytes, align), &count) in unplaced_map {
                        if count > 0 {
                            unplaced_by_arena
                                .entry(arena)
                                .or_default()
                                .add((arena, bytes, align), count);
                        }
                    }
                    for (arena, unplaced) in unplaced_by_arena {
                        let missing_bytes = unplaced.bytes().get(&arena).copied().unwrap_or(0);
                        if missing_bytes == 0 {
                            continue;
                        }
                        if let Some((rw, ro)) = self.dual_pair(arena) {
                            if arena == ro {
                                self.relieve_immutable_publish(ro, &unplaced);
                            } else {
                                let can_grow = match self.can_grow_dual_mutable(
                                    rw,
                                    ro,
                                    self.allocator.bytes(ro) > 0,
                                ) {
                                    Ok(v) => v,
                                    Err(error) => {
                                        self.fail(error);
                                        return;
                                    }
                                };
                                if can_grow {
                                    let target_bytes =
                                        self.places_deficit_bytes(rw, &unplaced).max(missing_bytes);
                                    let returning_rw = self.dual_rw_returning(rw);
                                    let lack_bytes =
                                        self.dual_rw_expand_bytes(rw, target_bytes, &returning_rw);
                                    self.expand_arena(rw, lack_bytes);
                                }
                            }
                        }
                    }
                }
                answers
            }
            Completion::Freed { pages } => {
                self.handle_freed(&pages);
                return;
            }
            Completion::Undone { pages } => {
                self.handle_undone(&pages);
                return;
            }
            Completion::Move { id, page, to, .. } => self.allocator.moving(&page, &to).map(|()| {
                match to {
                    runtime::Location::Page(dst) if dst.arena == page.arena => {
                        self.arenas.parked_publishes.rekey_src(
                            page.arena,
                            page.offset,
                            dst.arena,
                            dst.offset,
                        );
                    }
                    _ => {
                        self.arenas
                            .parked_publishes
                            .remove_src(page.arena, page.offset);
                    }
                }
                self.note_compact_move(id, &page, &to, true);
                Vec::new()
            }),
            // Zero-copy duplicate repoint targets an already-resident shared page (no freshly
            // allocated destination range for the allocator to confirm); record intra-arena
            // repoints for active bounds just like `Completion::Move`, while the accompanying
            // `Completion::Fixed` fixes `page` until `Completion::Freed` returns it.
            Completion::Repoint { id, page, to, .. } => {
                if to.arena == page.arena {
                    self.arenas.parked_publishes.rekey_src(
                        page.arena,
                        page.offset,
                        to.arena,
                        to.offset,
                    );
                } else {
                    self.arenas
                        .parked_publishes
                        .remove_src(page.arena, page.offset);
                }
                self.note_compact_move(id, &page, &runtime::Location::Page(to), false);
                Ok(Vec::new())
            }
            // The pool states places fixed before the question that follows them on the same
            // completion queue, which the loop reads in order: the allocator answers that
            // question knowing them.
            Completion::Fixed { pages, fixed } => {
                self.handle_fixed(&pages, fixed);
                return;
            }
            // A lend ended at its importer's return (or its transfer to the importing session).
            // The pool freed the lent owner's pages or published them as cached blocks: none is
            // the owner's any more.
            Completion::Returned { owner } => {
                // The lent owner's slot row is free at the pool.
                if let Some(standing) = self.handoff.standing.remove(&owner) {
                    self.obs.emit(super::Output::LendEnded(standing.request));
                }
                self.slot_row_freed();
                self.note_standing_lend_ended(owner);
                self.lend_ended(owner);
                self.allocator.forget_owner(owner);
                self.notify_all_ro_donor_freed();
                Ok(Vec::new())
            }
            _ => Ok(Vec::new()),
        };
        match answers {
            Ok(answers) => {
                for answer in answers {
                    self.pair.submit(answer);
                }
            }
            Err(fault) => self.fail(Error::Schedule(fault)),
        }
    }

    /// Post-completion bound and import wakeups for one or more coalesced `Release`/`Detach`
    /// `Completion::Done` answers for `owners`.
    ///
    /// Dropping a running owner's reference on a published shared block past an active bound
    /// reduces `refs` to 1 without emitting `Completion::Freed`. Re-approach non-reclaim bounds
    /// and any reclaim bound whose own preempted holders (`yielded_owners`) intersect `owners`,
    /// without letting unrelated active requests' releases flip `freed` on an in-flight reclaim
    /// `SetTarget`.
    pub(super) fn handle_release_done(&mut self, owners: &[OwnerId]) {
        self.wake_bounds_after_release(owners);
        let mut unheld_groups: Vec<usize> = Vec::new();
        for owner in owners {
            if let Some(home) = self.arenas.ro_releasing_owners.remove(owner)
                && !unheld_groups.contains(&home)
            {
                unheld_groups.push(home);
            }
        }
        for home in unheld_groups {
            self.notify_group_ro_donor_freed(home);
        }
        self.wake_short_imports();
    }

    /// Applies `Completion::Fixed { pages, fixed }` to the allocator and, when tail pages unfix
    /// (`fixed == false`, e.g. a cross-arena `Publish` destination transitioning from
    /// `Hold::Moving` to evictable `Hold::Live`), clears matching [`InFlightPublishes`] entries,
    /// wakes `DualExpandPolicy` via [`Self::expand_donor_freed`] for pinned `kv_ro` donors whose
    /// `compact_held` tail just unfixed, and wakes active bounds covering those tail pages.
    pub(super) fn handle_fixed(&mut self, pages: &[runtime::Page], fixed: bool) {
        let answers = match self.allocator.fixed(pages, fixed) {
            Ok(answers) => answers,
            Err(fault) => {
                self.fail(Error::Schedule(fault));
                return;
            }
        };
        for answer in answers {
            self.pair.submit(answer);
        }
        if pages.is_empty() {
            return;
        }
        if fixed {
            for page in pages {
                self.arenas
                    .in_flight_publishes
                    .remove_if_worker_done_by_dst(page.arena, page.offset);
            }
            return;
        }
        let mut unfixed_ro_arenas: Vec<u32> = Vec::new();
        for page in pages {
            self.arenas
                .in_flight_publishes
                .remove_by_dst(page.arena, page.offset);
            if self
                .dual_pair(page.arena)
                .is_some_and(|(_, ro)| ro == page.arena)
                && self
                    .arenas
                    .compact_held
                    .get(&page.arena)
                    .is_some_and(|&(bound_bytes, _)| {
                        page.offset.saturating_add(page.bytes) > bound_bytes
                    })
                && !unfixed_ro_arenas.contains(&page.arena)
            {
                unfixed_ro_arenas.push(page.arena);
            }
        }
        for ro in unfixed_ro_arenas {
            self.expand_donor_freed(ro);
        }
        self.note_bounds_unfixed(pages);
    }

    /// Returns unused tentative pages (`Completion::Undone`) from a failed or unstarted
    /// allocation answer (or failed move destination) back to the slab allocator without
    /// treating them as newly freed held capacity.
    ///
    /// Unlike [`Self::handle_freed`], returning tentative pages restores pre-upcall free offsets
    /// with zero net increase in available room: it MUST NOT wake shortage-parked requests
    /// (`Input::WakeShortage`), wake pinned dual-arena donors (`expand_donor_freed`), credit
    /// eviction reserve (`blocks.reserve.arrived`), or signal shrinking-drain progress
    /// (`ControlInput::DrainFreedPages`), preventing self-exciting `Grow -> Shortage -> Undone ->
    /// WakeShortage` livelocks.
    pub(super) fn handle_undone(&mut self, pages: &[runtime::Page]) {
        for page in pages {
            self.arenas
                .in_flight_publishes
                .remove_by_dst(page.arena, page.offset);
        }
        let answers = self.allocator.freed(pages);
        self.note_compact_freed(pages);
        self.approach_bounds(Some(pages));
        self.give_back();
        self.respond_to_drain();
        match answers {
            Ok(answers) => {
                for answer in answers {
                    self.pair.submit(answer);
                }
            }
            Err(fault) => self.fail(Error::Schedule(fault)),
        }
    }

    /// Processes a (possibly coalesced) batch of unsolicited `Completion::Freed` pages directly
    /// into the native slab allocator (or custom WASM fallback), followed by a single `give_back`
    /// and `approach_bounds` pass.
    pub(super) fn handle_freed(&mut self, pages: &[runtime::Page]) {
        for page in pages {
            self.arenas
                .in_flight_publishes
                .remove_by_dst(page.arena, page.offset);
            self.arenas
                .parked_publishes
                .remove_src(page.arena, page.offset);
        }
        let answers = self.allocator.freed(pages);
        // The freed places count in the allocator's room from now on, so the page reserve's
        // evictions on their way back count them no more.
        let dual_pairs: Vec<(u32, u32)> = self
            .context_arenas()
            .into_iter()
            .filter_map(|arena| self.dual_pair(arena))
            .collect();
        self.blocks
            .reserve
            .arrived(pages.iter().map(|page| (page.arena, page.bytes)), |arena| {
                dual_pairs.iter().find_map(|&(rw, ro)| {
                    (arena == rw).then_some(ro).or((arena == ro).then_some(rw))
                })
            });
        // Notify verified `DualExpandPolicy` deterministically when freed pages genuinely unblock
        // a pinned donor tail, without waking on below-tail frees that cannot shrink a segment:
        // - For `rw` (which shrinks via non-evicting `TailWait::Immediate`): always mark queued
        //   relocation carriers on any freed page (low-offset holes accept relocated tail blocks),
        //   but emit `expand_donor_freed(rw)` only on the tail-clearing edge — `rw` spans more
        //   than its 1-segment floor (`rw_bytes > rw_seg_bytes`), the freed page itself lay inside
        //   the tail physical segment (`page.offset + page.bytes > rw_bytes - rw_seg_bytes`), AND
        //   the post-free high-water reach dropped out of that tail segment (`reach(rw) <=
        //   rw_bytes - rw_seg_bytes`). Checking only `reach(rw)` spins `ExpandArena ->
        //   CancelExpand(donor_pinned)` on every low-offset block free whenever `donor_pinned` was
        //   latched while the tail was already empty (e.g., `ro + rw + free < max_dual`).
        // - For `ro` (which shrinks via `BoundMode::Compact`): emit `expand_donor_freed(ro)` only
        //   when a freed page lies past the held bound of a previous `BoundMode::Compact` refusal
        //   (for instance a retiring tail page whose `Hold::Retiring` deferred release completed
        //   after `answer_held`). Below-bound `ro` LRU frees do not clear `ro_donor_pinned`.
        let mut freed_arenas = Vec::new();
        let mut relocated_rw_arenas = Vec::new();
        for page in pages {
            let (should_wake, is_rw) = match self.dual_pair(page.arena) {
                Some((rw, _)) if page.arena == rw => {
                    let rw_seg_bytes = self
                        .arenas
                        .expand
                        .quantum_units(rw)
                        .and_then(|q| {
                            self.arenas
                                .part_bytes_of(rw)
                                .ok()
                                .map(|p| u64::from(q).saturating_mul(p))
                        })
                        .unwrap_or_else(|| self.part(rw));
                    let rw_bytes = self.allocator.bytes(rw);
                    let tail_bound = rw_bytes.saturating_sub(rw_seg_bytes);
                    // Edge-triggered: wake `donor_pinned(rw)` only when a freed page actually
                    // resided inside `kv_rw`'s tail physical segment AND this batch dropped
                    // `reach(rw)` out of that tail segment. Checking the post-free level alone
                    // (`reach(rw) <= tail_bound`) spins `expand_donor_freed(rw)` on every
                    // low-offset free whenever `CancelExpand(donor_pinned=true)` was latched
                    // while the tail was already empty (e.g., `ro + rw + free < max_dual`,
                    // donor fence, or quota refusal).
                    let tail_segment_cleared = rw_bytes > rw_seg_bytes
                        && page.offset.saturating_add(page.bytes) > tail_bound
                        && self.allocator.reach(rw).0 <= tail_bound;
                    (tail_segment_cleared, true)
                }
                Some((_, ro)) if page.arena == ro => (
                    self.arenas
                        .compact_held
                        .get(&ro)
                        .is_some_and(|&(bound_bytes, _)| {
                            page.offset.saturating_add(page.bytes) > bound_bytes
                        }),
                    false,
                ),
                _ => (false, false),
            };
            if is_rw
                && !relocated_rw_arenas.contains(&page.arena)
                && self.allocator.has_queued_relocations(page.arena)
            {
                relocated_rw_arenas.push(page.arena);
                self.mark_relocation_carriers(page.arena);
            }
            if should_wake && !freed_arenas.contains(&page.arena) {
                freed_arenas.push(page.arena);
                self.expand_donor_freed(page.arena);
            }
        }
        // A shrinking drain gives back, and each bound shrinks its region toward it, what the
        // freed places leave unheld.
        if !pages.is_empty() && self.control.is_draining() {
            self.control
                .take(hlse_core::serving::ControlInput::DrainFreedPages);
        }
        if !pages.is_empty() {
            self.check_relocate_waits(pages);
            self.evict_kept();
            self.wake_short_imports();
        }
        self.respond_to_drain();
        self.give_back();
        self.note_compact_freed(pages);
        self.approach_bounds(Some(pages));
        if !pages.is_empty() {
            self.retry_drain_shrink();
        }
        self.respond_to_drain();
        match answers {
            Ok(answers) => {
                for answer in answers {
                    self.pair.submit(answer);
                }
            }
            Err(fault) => self.fail(Error::Schedule(fault)),
        }
    }

    /// Updates request `id`'s buffer-pool owner, keeping the O(1) `owner_to_request` index synced.
    pub(in crate::scheduler) fn set_entry_owner(
        &mut self,
        id: RequestId,
        owner: OwnerId,
        group: GroupId,
    ) {
        self.requests.set_owner(id, owner, group);
    }

    /// Clears `owner` from request `id` if still attached to it (after a failed `Attach`), so
    /// `forget` decrements `held` directly without submitting a doomed `Detach`.
    pub(in crate::scheduler) fn clear_entry_owner(&mut self, id: RequestId, owner: OwnerId) {
        self.requests.clear_owner(id, owner);
    }

    /// Handles a `Completion::Shortage` or `Completion::Refused` answer to `Request::Attach`:
    /// `BufferPool` did not register `owner` or claim a slot row on `group`, so the scheduler must
    /// unwind its optimistic `held` increment and fail any dependent move or request cleanly
    /// without submitting a doomed `Request::Detach { owner }`.
    fn attach_failed(&mut self, owner: OwnerId, group: GroupId, completion: &Completion) {
        tracing::warn!(
            owner = owner.0,
            group = group.0,
            ?completion,
            "the buffer pool did not attach an owner"
        );
        let home = self.group_index(group);
        if self.prefetch_attach_failed(owner, home) {
            return;
        }
        if let Some(pending) = self.handoff.imports.remove(&owner) {
            match pending.phase {
                ImportPhase::Moving { ref migrate, .. } => {
                    let id = migrate.request();
                    self.handoff.imports.insert(owner, pending);
                    self.clear_entry_owner(id, owner);
                    self.fail_group_move(
                        owner,
                        format!(
                            "the buffer pool could not attach the request to group {}: {completion:?}",
                            group.0
                        ),
                    );
                }
                ImportPhase::Following { .. } => {
                    self.unwind_held(home);
                    self.finish_precopy_if_ready();
                }
                ImportPhase::Seed { .. } => {
                    self.unwind_held(home);
                    self.advance_prefix_seed_after_attach_failure();
                }
                // The return is owed until the pool answered its import: unwind the optimistic
                // `held` increment without pretending a pool slot row came free, and re-queue the
                // lend to retry only when a real slot row frees or admission reopens.
                ImportPhase::Returning {
                    then: AfterReturn::Detach(lend),
                } => {
                    self.unwind_held(home);
                    self.handoff.pending_returns.push_front(lend);
                }
                // The request's owner was refused with its return on the way: the request ends
                // refused, and the machine forgets it once the return is answered for it.
                ImportPhase::Returning {
                    then: AfterReturn::Resume(token),
                } => {
                    let id = token.request();
                    self.clear_entry_owner(id, owner);
                    self.refuse(
                        id,
                        format!(
                            "the buffer pool could not attach the request to group {}: {completion:?}",
                            group.0
                        ),
                    );
                    self.take(token.returned());
                    self.perform();
                }
                ImportPhase::Adopting { token, .. }
                | ImportPhase::Returning {
                    then: AfterReturn::Fail(token),
                } => {
                    self.handoff.adopted.remove(&owner);
                    self.handoff.adoptions_done.remove(&owner);
                    self.handoff.in_place.remove(&owner);
                    self.handoff.already_sealed.remove(&owner);
                    let id = token.request();
                    self.clear_entry_owner(id, owner);
                    self.refuse(
                        id,
                        format!(
                            "the buffer pool could not attach the request to group {}: {completion:?}",
                            group.0
                        ),
                    );
                    self.take(token.failed());
                    self.perform();
                    if !self.serving.has_pending_imports() {
                        self.admit();
                    }
                }
                ImportPhase::Handoff { token, transfer } => {
                    let dropped_transfer = transfer.submitted_at.is_some();
                    self.handoff.adopted.remove(&owner);
                    self.handoff.adoptions_done.remove(&owner);
                    self.handoff.in_place.remove(&owner);
                    self.handoff.already_sealed.remove(&owner);
                    let id = token.request();
                    self.clear_entry_owner(id, owner);
                    self.refuse(
                        id,
                        format!(
                            "the buffer pool could not attach the request to group {}: {completion:?}",
                            group.0
                        ),
                    );
                    self.take(token.failed());
                    self.perform();
                    if dropped_transfer {
                        self.wake_short_imports();
                    }
                    if !self.serving.has_pending_imports() {
                        self.admit();
                    }
                }
            }
            return;
        }
        if let Some(id) = self.request_of(owner) {
            self.clear_entry_owner(id, owner);
            self.refuse(
                id,
                format!(
                    "the buffer pool could not attach the request to group {}: {completion:?}",
                    group.0
                ),
            );
            self.perform();
        } else {
            self.unwind_held(home);
        }
    }

    /// Removes request `id` from the execution cache, keeping `owner_to_request` in sync and
    /// cancelling any pending background prompt-chain hash in O(1).
    pub(in crate::scheduler) fn remove_entry(
        &mut self,
        id: RequestId,
    ) -> Option<super::entry::Entry> {
        self.chains.cancel(id);
        self.requests.remove(id)
    }

    /// The request `owner` acts for, in O(1).
    pub(in crate::scheduler::serving) fn request_of(&self, owner: OwnerId) -> Option<RequestId> {
        self.requests.request_of(owner)
    }

    /// Ends request `id`, a prerequisite of whose step the pool refused, with an error: the
    /// machine ends it as cancelled, and the terminal reports the refusal.
    pub(in crate::scheduler::serving) fn refuse(&mut self, id: RequestId, message: String) {
        tracing::warn!(request = id.0, %message, "a request's prerequisite was refused: it ends");
        if let Some(entry) = self.requests.get_mut(&id) {
            entry
                .delivery
                .terminal
                .get_or_insert(Event::Error { message });
        }
        self.take(Input::Cancelled { request: id });
    }

    #[cfg(test)]
    pub(super) fn lend_root_for_test(&self, index: usize) -> [u8; 32] {
        self.lend_root(index)
    }
}

/// Picks the function and step mode for an empty copy/move carrier batch on a worker group:
/// always prefers a token-step function (`ModelRunner`, served by every rank of a KV-holding group)
/// over a media encoder function that may sort earlier alphabetically (e.g. `encode_image`), and
/// sets `StepMode::HOST` when the group serves only media functions.
fn carrier_function(capacity: &crate::batch::Capacity) -> Option<(String, crate::batch::StepMode)> {
    let function = capacity
        .progress_function()
        .or_else(|| capacity.ingest_function())
        .or_else(|| capacity.functions.keys().next().map(String::as_str))?
        .to_owned();
    let mode = if capacity.is_token_function(&function) {
        crate::batch::StepMode::default()
    } else {
        crate::batch::StepMode::HOST
    };
    Some((function, mode))
}

#[cfg(test)]
mod carrier_tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;

    use super::carrier_function;
    use crate::batch::capacity::CapturedShapes;
    use crate::batch::{BatchExtent, Capacity, Shape, StepMode};

    #[test]
    fn carrier_selects_token_function_over_alphabetically_earlier_media_encoder() {
        let mut capacity = Capacity {
            functions: BTreeMap::from([
                ("encode_image".to_owned(), 4),
                ("prefill".to_owned(), 64),
                ("verify".to_owned(), 64),
            ]),
            slots: 64,
            buckets: CapturedShapes::from(vec![
                Shape {
                    function: Cow::Borrowed("encode_image"),
                    mode: StepMode::HOST,
                    rows: 1,
                    tokens: 0,
                    extent: BatchExtent::None,
                },
                Shape::prefill(32, 1024, StepMode::default()),
                Shape::verify(32, 128, true),
            ]),
            ..Capacity::default()
        };

        let (function, mode) = carrier_function(&capacity).unwrap();
        assert_eq!(function, "verify");
        assert!(!mode.is_host());

        // Media-only groups fall back to the media encoder function with `StepMode::HOST`.
        capacity.functions.remove("prefill");
        capacity.functions.remove("verify");
        let (media_fn, media_mode) = carrier_function(&capacity).unwrap();
        assert_eq!(media_fn, "encode_image");
        assert!(media_mode.is_host());
    }
}
