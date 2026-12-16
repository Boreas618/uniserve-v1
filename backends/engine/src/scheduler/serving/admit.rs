//! Arrival, request validation, admission, and step decision (`Scheduler::arrive`, `admit`,
//! `decide`).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hlse::request::Request as View;
use hlse::schedule::Group;
use hlse_core::Machine as _;
use hlse_core::contexts::ContextDecl;
use hlse_core::decision::Pick;
use hlse_core::requests::Stop;
use hlse_core::serving::{Answer, Arrival, Input};
use proto::request::{Event, RejectionKind, RequestId};
use storage::runtime;

use super::super::entry::Entry;
use super::super::package::Fault;
use super::super::{Error, Scheduler};
use super::precopy::HolderBacking;

/// The rejection of a waiting request the deployment's schedule named in its `reject`.
const REJECTED: &str = "the deployment's schedule rejected the request while it waited";

/// The rejection of a request that arrives while the waiting queue is at its bound.
const QUEUE_FULL: &str = "scheduler waiting queue is full";

/// The rejection of a waiting request whose prompt no group that serves it can hold, even through
/// the growth its arenas have outstanding (`docs/architecture.md`, "Recompute preemption").
const EXCEEDS_CAPACITY: &str = "request exceeds total KV capacity";

/// Arrival and admission.
impl Scheduler {
    /// Queues `input`, a request under the event window `window`, or refuses it: one the
    /// deployment cannot serve is rejected as invalid, one that arrives while the waiting queue
    /// is at its bound as overloaded. A warm-up request's events are dropped.
    pub(in crate::scheduler) fn arrive(
        &mut self,
        input: proto::request::Request,
        window: NonZeroU32,
        warm_up: bool,
        conditions: Vec<std::sync::Arc<proto::MappedMedia>>,
    ) {
        let id = input.request_id();
        let trace = input.trace();
        if trace != 0 {
            service::span::end(service::span::Stage::Enqueue, trace);
        }
        // A request of the daemon that takes the id of a warm-up request the scheduler holds is
        // a request of its own: it arrives once the warm-up request is forgotten.
        if !warm_up
            && self
                .requests
                .get(&id)
                .is_some_and(|entry| entry.delivery.warm_up)
        {
            self.requests
                .behind_warm_up
                .push((input, window, conditions));
            return;
        }
        // Every kind of request the daemon routes is matched here: a media request takes the
        // media path ([`super::media`]).
        let request = match input {
            proto::request::Request::Generation(request) => request,
            proto::request::Request::Media(request) => {
                self.arrive_media(*request, window, warm_up, conditions);
                return;
            }
        };
        let mut entry = Entry::new(
            *request,
            self.policy.epoch,
            self.clock.now(),
            window.get(),
            warm_up,
        );
        let laid = self.lay_out_images(&mut entry);
        let grammar_init = if let Some(raw_grammar) = &entry.input.sampling.grammar {
            if let Some(vocab) = self.vocab_index() {
                match rmp_serde::from_slice::<crate::grammar::Grammar>(raw_grammar) {
                    Ok(grammar) => {
                        let mut matcher = crate::grammar::GrammarMatcher::new(grammar);
                        let mut valid = true;
                        for &token in &entry.input.generated_token_ids {
                            if !matcher.advance_token(&vocab, token) {
                                valid = false;
                                break;
                            }
                        }
                        if valid {
                            entry.grammar = Some(matcher);
                            Ok(())
                        } else {
                            Err("resumed tokens do not match the request grammar".to_owned())
                        }
                    }
                    Err(err) => Err(format!("invalid serialized grammar: {err}")),
                }
            } else {
                Err("constrained decoding requires a checkpoint tokenizer".to_owned())
            }
        } else {
            Ok(())
        };
        let refusal = if self.control.is_draining() {
            // A drain admits nothing: the request continues elsewhere, having computed nothing.
            let cause = self
                .lifecycle
                .drain
                .as_ref()
                .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause);
            Some(super::super::types::migratable(cause))
        } else if let Err(message) = laid.and(grammar_init).and_then(|()| self.validate(&entry)) {
            Some(Event::Rejected {
                kind: RejectionKind::Invalid,
                message,
            })
        } else if self
            .policy
            .budget
            .queued
            .is_some_and(|bound| self.requests.waiting.len() >= bound)
        {
            Some(Event::Rejected {
                kind: RejectionKind::Overloaded,
                message: QUEUE_FULL.to_owned(),
            })
        } else if self.requests.contains_key(&id) {
            Some(Event::Rejected {
                kind: RejectionKind::Invalid,
                message: format!("request {} is served already", id.0),
            })
        } else {
            None
        };
        if let Some(refusal) = refusal {
            // The refused request holds no entry: its event takes no other request's credit.
            // Return any standing lend immediately so it never leaks when `kv_cache_config.lease`
            // is unset.
            if !warm_up {
                if let Some(lend) = &entry.input.lend {
                    self.return_unattached_lend(lend);
                }
                self.send_unheld(id, refusal);
            }
            return;
        }
        // The prompt's chain values and its blocks' digests in each appended context are hashed
        // beside this thread while the request waits, under the machine's current computation
        // identity and declaration. A request with images takes its inputs' rows once its home is
        // chosen; the machine hashes those records itself, as it does one whose computation or
        // declaration changed meanwhile.
        let first_home = (0..self.groups.len()).find(|&index| self.homes_request(index, id));
        if first_home.is_some() && entry.images.is_empty() {
            let salt = salt(&entry.input);
            let contexts = self.serving.contexts();
            let computation = contexts.computation();
            let decls: Arc<[ContextDecl]> = contexts.decls().into();
            let cache = &self.requests;
            self.chains.hash(
                super::super::chains::HashJob {
                    id,
                    salt,
                    prompt: entry.prompt.clone(),
                    block_size: self.arenas.block_size,
                    computation,
                    decls,
                },
                |held| cache.contains_key(held),
            );
        }
        let _ = self.requests.insert(id, entry);
        self.requests.waiting.push_back(id);
    }

    /// Anchors any overwritten snapshot at a shared-prefix branch boundary of `chain` (where at
    /// least one running request on `home` already holds the appended prefix block and holder
    /// count drops on the next block, or holds through the last full block) so eviction order
    /// protects catalogue-learned and reloaded shared branch snapshots as well as newly published
    /// ones.
    ///
    /// When `checkpoint_interval` or chunked prefill placed the actual resident (device or host)
    /// snapshot shallower than the exact branch boundary (`boundary_idx + 1`), walks downward to
    /// anchor the deepest actually-resident snapshot at `k <= boundary_idx + 1` to the shared
    /// appended block at `k - 1` so non-boundary shared checkpoints (e.g. `126,912` below a
    /// `126,976` branch) remain protected across epoch handoffs.
    pub(super) fn anchor_shared_prefix_snapshots(
        &mut self,
        home: usize,
        chain: &hlse_core::contexts::Chained,
    ) {
        if self.arenas.overwritten.is_empty() {
            return;
        }
        let Some(first_appended) = self.first_appended() else {
            return;
        };
        let Some(app_digests) = chain.block_digests().get(first_appended) else {
            return;
        };
        if app_digests.is_empty() {
            return;
        }
        let overwritten_ctxs: Vec<(usize, u8)> = self
            .arenas
            .contexts
            .iter()
            .enumerate()
            .filter_map(|(ctx, &class)| {
                self.arenas
                    .overwritten
                    .contains(&class)
                    .then_some((ctx, class))
            })
            .collect();
        if overwritten_ctxs.is_empty() {
            return;
        }
        let contexts = self.serving.contexts();
        let computation = contexts.computation();
        let mut tier_overwritten_ctxs: HashSet<usize> = HashSet::new();
        let missing_device_overwritten: usize = overwritten_ctxs
            .iter()
            .filter(|&&(_, class)| self.blocks.catalogue.class_count(class) == 0)
            .count();
        if missing_device_overwritten > 0 && contexts.tier_blocks().len() > 0 {
            for (_, shared) in contexts.tier_blocks() {
                if self.arenas.contexts.get(shared.ctx).is_some_and(|class| {
                    self.arenas.overwritten.contains(class)
                        && self.blocks.catalogue.class_count(*class) == 0
                }) && tier_overwritten_ctxs.insert(shared.ctx)
                    && tier_overwritten_ctxs.len() == missing_device_overwritten
                {
                    break;
                }
            }
        }
        let mut boundaries: Vec<usize> = Vec::new();
        let len = app_digests.len();
        let mut prev_holders = 0usize;
        for (idx, digest) in app_digests.iter().enumerate() {
            let h = contexts.holder_count(home, digest);
            if prev_holders >= 1 && h < prev_holders {
                boundaries.push(idx - 1);
            }
            prev_holders = h;
            if h == 0 {
                break;
            }
        }
        if prev_holders >= 1 {
            boundaries.push(len - 1);
        }

        let mut anchors: Vec<(storage::Key, storage::Key)> = Vec::new();
        for boundary_idx in boundaries {
            let exact_app_key = storage::Key(app_digests[boundary_idx].0);
            for &(ctx, class) in &overwritten_ctxs {
                let exact_k = boundary_idx + 1;
                if let Some(snap) = chain.snapshot_digest(computation, ctx, exact_k) {
                    let exact_snap_key = storage::Key(snap.0);
                    anchors.push((exact_snap_key, exact_app_key));
                    if self.blocks.catalogue.id_of(&exact_snap_key).is_some()
                        || contexts.has_tier_block(&snap)
                    {
                        continue;
                    }
                }
                if self.blocks.catalogue.class_count(class) == 0
                    && !tier_overwritten_ctxs.contains(&ctx)
                {
                    continue;
                }
                // Walk downward from `boundary_idx` to locate the deepest actually-resident
                // (device or host-tier) snapshot strictly inside the shared prefix.
                for k in (1..=boundary_idx).rev() {
                    let Some(snap) = chain.snapshot_digest(computation, ctx, k) else {
                        continue;
                    };
                    let snap_key = storage::Key(snap.0);
                    if self.blocks.catalogue.id_of(&snap_key).is_some()
                        || contexts.has_tier_block(&snap)
                    {
                        anchors.push((snap_key, storage::Key(app_digests[k - 1].0)));
                        break;
                    }
                }
            }
        }
        for (snap_key, app_key) in anchors {
            self.blocks.catalogue.anchor_snapshot(snap_key, app_key);
        }
        let contexts = self.serving.contexts();
        self.blocks
            .catalogue
            .prune_snapshot_anchors(|key| contexts.has_tier_block(&hlse_core::key::Key(key.0)));
    }

    /// Synchronizes shared-prefix overwritten snapshot anchors across active running requests
    /// when `shared_snapshot_anchors_dirty` is set (for example right after same-layout in-place
    /// continuation imports before any brand-new request arrives, after a catalogue refresh, or
    /// after a fast arrival whose background chain hash was not ready yet).
    ///
    /// Deduplicates running requests by their deepest shared appended-block leaf (`holders >= 2`)
    /// via binary search so `N` lanes sharing a common prefix hash at most one representative.
    pub(super) fn ensure_shared_prefix_snapshots_anchored(&mut self) {
        if !std::mem::take(&mut self.blocks.shared_snapshot_anchors_dirty) {
            return;
        }
        if self.arenas.overwritten.is_empty() || self.arenas.block_size == 0 {
            return;
        }
        let Some(first_appended) = self.first_appended() else {
            return;
        };
        let mut seen_leaves: HashSet<(usize, storage::Key)> = HashSet::new();
        let mut reps: Vec<(usize, RequestId, usize)> = Vec::new();
        {
            let contexts = self.serving.contexts();
            for (&id, &home) in &self.requests.homes {
                let Some(entry) = self.requests.get(&id) else {
                    continue;
                };
                if entry.delivery.ended {
                    continue;
                }
                let prompt_blocks = entry.prompt.len() / self.arenas.block_size;
                if prompt_blocks == 0 {
                    continue;
                }
                let Some(&block0) = entry.binding.shared.get(&(first_appended, 0)) else {
                    continue;
                };
                if contexts.holder_count(home, &hlse_core::key::Key(block0.0)) < 2 {
                    continue;
                }
                let mut lo = 0usize;
                let mut hi = prompt_blocks;
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    let shared = entry
                        .binding
                        .shared
                        .get(&(first_appended, mid))
                        .is_some_and(|key| {
                            contexts.holder_count(home, &hlse_core::key::Key(key.0)) >= 2
                        });
                    if shared {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                if let Some(&leaf_key) = entry.binding.shared.get(&(first_appended, lo))
                    && seen_leaves.insert((home, leaf_key))
                {
                    reps.push((home, id, lo));
                }
            }
        }
        if reps.is_empty() {
            return;
        }
        let overwritten_ctxs: Vec<(usize, u8)> = self
            .arenas
            .contexts
            .iter()
            .enumerate()
            .filter_map(|(ctx, &class)| {
                self.arenas
                    .overwritten
                    .contains(&class)
                    .then_some((ctx, class))
            })
            .collect();
        if overwritten_ctxs.is_empty() {
            return;
        }
        let contexts = self.serving.contexts();
        let mut tier_overwritten_ctxs: HashSet<usize> = HashSet::new();
        let missing_device_overwritten: usize = overwritten_ctxs
            .iter()
            .filter(|&&(_, class)| self.blocks.catalogue.class_count(class) == 0)
            .count();
        if missing_device_overwritten > 0 && contexts.tier_blocks().len() > 0 {
            for (_, shared) in contexts.tier_blocks() {
                if self.arenas.contexts.get(shared.ctx).is_some_and(|class| {
                    self.arenas.overwritten.contains(class)
                        && self.blocks.catalogue.class_count(*class) == 0
                }) && tier_overwritten_ctxs.insert(shared.ctx)
                    && tier_overwritten_ctxs.len() == missing_device_overwritten
                {
                    break;
                }
            }
        }
        let mut anchors: Vec<(storage::Key, storage::Key)> = Vec::new();
        let mut unslotted_reps: Vec<(usize, RequestId, usize)> = Vec::new();
        for (home, id, lo) in reps {
            // Derive snapshot digests directly from the request's already-maintained `Contexts`
            // block hash chain (`req.chain[k]`) in O(1) per boundary without re-hashing prompt
            // tokens on the scheduler thread.
            let Some(slot) = self.serving.slot(id) else {
                unslotted_reps.push((home, id, lo));
                continue;
            };
            let Some(entry) = self.requests.get(&id) else {
                continue;
            };
            let mut boundaries: Vec<usize> = Vec::new();
            let mut prev_holders = 0usize;
            for idx in 0..=lo {
                let h = entry
                    .binding
                    .shared
                    .get(&(first_appended, idx))
                    .map_or(0, |key| {
                        contexts.holder_count(home, &hlse_core::key::Key(key.0))
                    });
                if prev_holders >= 1 && h < prev_holders {
                    boundaries.push(idx - 1);
                }
                prev_holders = h;
                if h == 0 {
                    break;
                }
            }
            if prev_holders >= 1 {
                boundaries.push(lo);
            }
            for boundary_idx in boundaries {
                let Some(&exact_app_key) =
                    entry.binding.shared.get(&(first_appended, boundary_idx))
                else {
                    continue;
                };
                for &(ctx, class) in &overwritten_ctxs {
                    let exact_k = boundary_idx + 1;
                    if let Some(snap) = contexts.snapshot_digest(slot, ctx, exact_k) {
                        let exact_snap_key = storage::Key(snap.0);
                        anchors.push((exact_snap_key, exact_app_key));
                        if self.blocks.catalogue.id_of(&exact_snap_key).is_some()
                            || contexts.has_tier_block(&snap)
                        {
                            continue;
                        }
                    }
                    if self.blocks.catalogue.class_count(class) == 0
                        && !tier_overwritten_ctxs.contains(&ctx)
                    {
                        continue;
                    }
                    for k in (1..=boundary_idx).rev() {
                        let Some(snap) = contexts.snapshot_digest(slot, ctx, k) else {
                            continue;
                        };
                        let snap_key = storage::Key(snap.0);
                        if (self.blocks.catalogue.id_of(&snap_key).is_some()
                            || contexts.has_tier_block(&snap))
                            && let Some(&app_key) =
                                entry.binding.shared.get(&(first_appended, k - 1))
                        {
                            anchors.push((snap_key, app_key));
                            break;
                        }
                    }
                }
            }
        }
        for (snap_key, app_key) in anchors {
            self.blocks.catalogue.anchor_snapshot(snap_key, app_key);
        }
        if !unslotted_reps.is_empty() {
            let computation = self.serving.contexts().computation();
            let decls: Vec<ContextDecl> = self.serving.contexts().decls().to_vec();
            let max_after = decls.iter().map(|d| d.after).max().unwrap_or(0);
            for (home, id, lo) in unslotted_reps {
                let prefix_tokens = lo
                    .saturating_add(1)
                    .saturating_mul(self.arenas.block_size)
                    .saturating_add(max_after);
                let inputs: Vec<_> = self
                    .image_inputs(id, home)
                    .into_iter()
                    .filter(|p| p.offset + p.length <= prefix_tokens)
                    .collect();
                let Some((salt_bytes, prompt)) = self.requests.get(&id).map(|entry| {
                    let len = prefix_tokens.min(entry.prompt.len());
                    (salt(&entry.input), entry.prompt[..len].to_vec())
                }) else {
                    continue;
                };
                if let Some(chained) = hlse_core::contexts::Chained::new(
                    salt_bytes,
                    prompt,
                    inputs,
                    self.arenas.block_size,
                    computation,
                    &decls,
                ) {
                    self.anchor_shared_prefix_snapshots(home, &chained);
                }
            }
        }
        let contexts = self.serving.contexts();
        self.blocks
            .catalogue
            .prune_snapshot_anchors(|key| contexts.has_tier_block(&hlse_core::key::Key(key.0)));
    }

    /// Serves `request`, a warm-up request of the engine, like a request from the daemon under an
    /// id no request takes, its events dropped.
    pub(in crate::scheduler) fn warm_up(
        &mut self,
        mut request: proto::request::GenerationRequest,
        window: NonZeroU32,
    ) {
        // Warm-up requests take ids from the top of the id space, which the daemon's requests,
        // numbered from the bottom, never reach.
        let id = (0..u64::MAX)
            .map(|offset| RequestId(u64::MAX - offset))
            .find(|id| !self.requests.contains_key(id));
        let Some(id) = id else {
            return;
        };
        request.request_id = id;
        self.arrive(request.into(), window, true, Vec::new());
    }

    /// Checks a token request against the deployment before it is queued; the message rejects it as
    /// invalid. It is refused when no group holds a KV cache, when it fails its own validation
    /// (`GenerationRequest::validate`), when its images are ones no group encodes or no step holds
    /// whole, when the groups do not serve a feature it needs, when its prompt is empty or no
    /// shorter than the longest sequence, and when it needs more than the deployment's generation
    /// limits allow.
    fn validate(&self, entry: &Entry) -> Result<(), String> {
        let request = &entry.input;
        // A group of a model of no token step (its calls are a media request's) ingests no
        // prompt.
        if !self.groups.iter().any(|group| {
            group.capacity.kv_cache.is_some() && group.capacity.ingest_function().is_some()
        }) {
            return Err("generation request requires worker KV resources".to_owned());
        }
        if request.extras.contains_key(super::super::ISOLATION_KEY) {
            return Err(format!(
                "request extras must not set reserved key `{}`",
                super::super::ISOLATION_KEY
            ));
        }
        if let Err(error) = request.validate() {
            return Err(format!("invalid generation request: {error:?}"));
        }
        self.validate_images(entry)?;
        if let Err(feature) = self.policy.limits.covers(self.required_features(entry)) {
            return Err(format!(
                "generation request requires worker feature `{feature}`, but the worker does \
                 not support it"
            ));
        }
        if entry.prompt.is_empty() || entry.prompt.len() >= self.policy.max_len {
            return Err(format!(
                "a {}-token context does not fit a sequence of at most {} tokens",
                entry.prompt.len(),
                self.policy.max_len
            ));
        }
        request
            .validate_resources(&self.policy.limits)
            .map_err(|error| format!("invalid generation resource requirements: {error}"))
    }

    /// Admits the waiting requests ([`Scheduler::admit_waiting`]), one admission at a time. A
    /// request that enters runs the machine's outputs before it returns, and those may ask for
    /// admission themselves (an import with no room abandons the group's followers, whose slots
    /// then take waiting requests). Such a call made while an admission is under way admits
    /// nothing: it is owed, and the admission under way passes over the waiting queue again once
    /// its pass ended. So no pass runs inside another's, and each pass reads a queue only its own
    /// entries change.
    pub(in crate::scheduler) fn admit(&mut self) {
        if self.requests.admitting {
            self.requests.admission_owed = true;
            return;
        }

        self.requests.admitting = true;
        loop {
            self.requests.admission_owed = false;
            self.admit_waiting();
            if !self.requests.admission_owed {
                break;
            }
        }
        self.requests.admitting = false;
    }

    /// One pass over the waiting requests. Those the schedule rejects end now; then, unless they
    /// contend for the slots ([`Scheduler::contended`]), the waiting requests reach the machine
    /// in their order while a group has a slot ([`Scheduler::enter`]). Contending requests wait
    /// for the step's decision, which lends them to the schedule and admits those its answer
    /// names, in its order ([`Scheduler::enter_named`]).
    fn admit_waiting(&mut self) {
        if self.requests.waiting.is_empty()
            || self.control.is_paused()
            || self.control.is_draining()
        {
            return;
        }
        // The catalogue asked at the scheduler's construction is not answered yet: a request
        // admitted now would compute what the pool holds cached ([`Scheduler::new`]).
        if !self.tier.catalogue_known {
            return;
        }
        self.reject_waiting();

        // Pass 1: Waiting continuations that already own a ready follower holder on a valid home
        // group consume zero additional group slots (`groups[home].held` was already charged when
        // the follower attached). Adopting them unconditionally before slot-acquiring admission
        // and slot-contention checks prevents head-of-line deadlocks where a non-adopting request
        // (such as `WarmUp` or a new client arrival) occupies `waiting[0]` while every mapped slot
        // is held by pre-copy/follow holders waiting for their continuations behind it.
        if !(self.lists_first() && self.tier.has_pending_listings()) {
            let waiting: Vec<RequestId> = self.requests.waiting.iter().copied().collect();
            for id in waiting {
                if self.control.is_stopped() {
                    return;
                }
                if !self.requests.waiting.contains(&id) {
                    continue;
                }
                match self.ready_adoptable_holder_home(id) {
                    Ok(Some(_)) => {
                        let _ = self.enter(id, None);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                }
            }
            if self.requests.waiting.is_empty() {
                return;
            }
        }

        if !self.serving.allow_admission(false) {
            // While handoff imports are pending in `Serving`, admit only waiting continuations so
            // brand-new prefills never starve or deadlock pending handoffs inside a tight
            // post-switch `kv_rw` arena.
            let continuations: Vec<RequestId> = self
                .requests
                .waiting
                .iter()
                .copied()
                .filter(|id| {
                    let is_cont = self
                        .requests
                        .get(id)
                        .is_some_and(|entry| entry.input.lend.is_some());
                    self.serving.allow_admission(is_cont)
                })
                .collect();
            for id in continuations {
                if self.chains.is_hashing(id)
                    || self.waiting_on_active_follow(id)
                    || self.awaits_step_pages(id)
                {
                    continue;
                }
                if self.enter(id, None) == Entering::Waits {
                    break;
                }
            }
            return;
        }
        let contended = match self.contended() {
            Ok(contended) => contended,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        if !contended.is_empty() {
            // A prompt no group can ever hold still ends now, not when a schedule names it.
            let ids: Vec<RequestId> = self.requests.waiting.iter().copied().collect();
            for id in ids {
                match self.homes(id) {
                    Ok(None) => self.exceeds_capacity(id),
                    Ok(Some(_)) => {}
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                }
            }
            return;
        }
        let mut idx = 0;
        let mut follow_blocked = false;
        while idx < self.requests.waiting.len() {
            let id = self.requests.waiting[idx];
            if self.chains.is_hashing(id) {
                idx += 1;
                continue;
            }
            // A continuation waiting on its own active streaming follow is not waiting on shared
            // group slots: let ready continuations behind it adopt their finished holders without
            // head-of-line blocking, while still keeping non-continuations behind it.
            if self.waiting_on_active_follow(id) {
                follow_blocked = true;
                idx += 1;
                continue;
            }
            // A continuation that waits for its holder's step pages waits for no group slot:
            // the requests behind it are admitted as the slots allow.
            if self.awaits_step_pages(id) {
                idx += 1;
                continue;
            }
            if follow_blocked {
                let is_cont = self
                    .requests
                    .get(&id)
                    .is_some_and(|entry| entry.input.lend.is_some());
                if !is_cont {
                    idx += 1;
                    continue;
                }
            }
            if self.enter(id, None) == Entering::Waits {
                break;
            }
        }
    }

    /// Whether waiting request `id` is a continuation whose own streaming follower still has an
    /// active `follow: true` import in flight on the buffer pool.
    fn waiting_on_active_follow(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .and_then(|entry| entry.input.lend.as_ref())
            .is_some_and(|lend| self.has_active_follow_for(lend))
    }

    /// Whether waiting request `id` is a continuation whose holder's slot row lies in a step-page
    /// chunk its group's ranks do not all map ([`Scheduler::holder_backing`]). The engine is
    /// asked to map the chunk the row lies in, once until it states the chunk mapped
    /// ([`Scheduler::ask_step_chunk`]), so the continuation waits for exactly that chunk.
    fn awaits_step_pages(&mut self, id: RequestId) -> bool {
        let Some(backing) = self
            .requests
            .get(&id)
            .and_then(|entry| entry.input.lend.as_ref())
            .map(|lend| self.holder_backing(lend))
        else {
            return false;
        };
        if let HolderBacking::Unmapped {
            home,
            chunk: Some(chunk),
        } = backing
        {
            self.ask_step_chunk(home, chunk);
        }
        backing.waits()
    }

    /// Worker-group index of an already-attached follower holder that waiting continuation `id`
    /// can adopt on a valid home group without acquiring a new slot, or `None` if `id` must
    /// acquire a free slot on admission (including when no matching holder exists or the holder
    /// sits on a group outside `self.homes(id)`).
    fn adoptable_holder_home(&mut self, id: RequestId) -> Result<Option<usize>, Error> {
        let Some(holder) = self
            .requests
            .get(&id)
            .and_then(|entry| entry.input.lend.as_ref())
            .and_then(|lend| self.follower_home_for(lend))
        else {
            return Ok(None);
        };
        Ok(self
            .homes(id)?
            .and_then(|homes| homes.contains(&holder).then_some(holder)))
    }

    /// Like [`Self::adoptable_holder_home`], additionally requiring that `id`'s prompt hash and
    /// streaming follower have settled so [`Self::enter`] can adopt the holder immediately.
    fn ready_adoptable_holder_home(&mut self, id: RequestId) -> Result<Option<usize>, Error> {
        if self.chains.is_hashing(id) || self.waiting_on_active_follow(id) {
            return Ok(None);
        }
        self.adoptable_holder_home(id)
    }

    /// Whether the waiting requests contend for the groups' slots: some slot is free, and fewer
    /// are free than slot-acquiring requests wait. Waiting continuations that already own an
    /// adoptable follower holder on a valid home group do not contend for free slots (their slot
    /// is already counted in `group_slot_demand`). Which of the contending requests take the free
    /// slots is then the schedule's choice, as a waiting request's admission is
    /// (`docs/configuration.md`, "Schedule"): taking them in arrival order would serve a schedule
    /// that orders waiting requests otherwise (shortest first, by priority) in arrival order
    /// whenever the slots bind. With no slot free nothing can enter, and the waiting requests are
    /// not lent; with a slot for every one, each enters at once and computes in the step it
    /// arrived for.
    fn contended(&mut self) -> Result<Vec<RequestId>, Error> {
        let free: usize = (0..self.groups.len())
            .map(|index| {
                let held = self.group_slot_demand(index);
                self.slots(index).saturating_sub(held) as usize
            })
            .sum();
        if free == 0 || self.requests.waiting.len() <= free {
            return Ok(Vec::new());
        }
        let mut arrivals = Vec::new();
        let waiting: Vec<RequestId> = self.requests.waiting.iter().copied().collect();
        for id in waiting {
            if self.adoptable_holder_home(id)?.is_none() {
                arrivals.push(id);
            }
        }
        if arrivals.len() <= free {
            arrivals.clear();
        }
        Ok(arrivals)
    }

    /// The waiting requests the decision's answer named, each admitted on the group the answer
    /// named it on ([`Scheduler::enter`]), in the order of that group's work until the first that
    /// cannot enter there: no slot-acquiring request named later on a group takes the slot or the
    /// room an earlier one waits for there, while ready holder-adopting continuations (which need
    /// no additional slot) and other groups' admissions go on.
    ///
    /// The named requests' admission is one admission, as a pass of [`Scheduler::admit`] is: an
    /// admission asked for while they enter is owed, and runs once the last of them was offered.
    pub(in crate::scheduler) fn enter_named(&mut self, named: Vec<(RequestId, usize)>) {
        let nested = std::mem::replace(&mut self.requests.admitting, true);

        let mut blocked: HashSet<usize> = HashSet::new();
        for (id, group) in named {
            if !self.requests.waiting.contains(&id) {
                continue;
            }
            if blocked.contains(&group) {
                match self.ready_adoptable_holder_home(id) {
                    Ok(Some(home)) if home == group => {}
                    Ok(_) => continue,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                }
            }
            // It waits for its holder's step pages, not for the group's slots or room.
            if self.awaits_step_pages(id) {
                continue;
            }
            if self.enter(id, Some(group)) == Entering::Waits {
                blocked.insert(group);
            }
        }

        // An admission that was under way when the named requests entered keeps what is owed.
        self.requests.admitting = nested;
        if !nested && std::mem::take(&mut self.requests.admission_owed) {
            self.admit();
        }
    }

    /// The groups that may be waiting request `id`'s home, before their slots are counted: the
    /// groups that serve it and whose arenas hold its prompt's pages, now or through the growth
    /// they have outstanding ([`Scheduler::reach`]), or, when none does, those whose arenas hold
    /// them at the size their regions are numbered to (`numbered_bytes`), as a promoted target's
    /// arena does once it grew into its predecessor's memory, though it holds its first segments
    /// alone now. `None` for a prompt no serving group can ever hold; an empty list for a
    /// request no group serves (yet) or one the scheduler no longer holds.
    fn homes(&mut self, id: RequestId) -> Result<Option<Vec<usize>>, super::super::Error> {
        let caching = self.policy.budget.prefix_caching;
        let Some((prompt, writes)) = self
            .requests
            .get(&id)
            .map(|entry| (entry.prompt.len(), entry.binding.writes && caching))
        else {
            return Ok(Some(Vec::new()));
        };
        let serving: Vec<usize> = (0..self.groups.len())
            .filter(|&index| self.homes_request(index, id))
            .collect();
        let mut holding = Vec::new();
        let mut numbered = Vec::new();
        for &index in &serving {
            if self.holds_alone(index, prompt, writes, super::relief::Extent::Reach)? {
                holding.push(index);
            }
            if self.holds_alone(index, prompt, writes, super::relief::Extent::Numbered)? {
                numbered.push(index);
            }
        }
        if !serving.is_empty() && numbered.is_empty() {
            return Ok(None);
        }
        // A prompt only the numbered size holds is admitted as one within reach, and waits for
        // the room or ends with the pool's refusal for size as the growth then stated decides.
        Ok(Some(if holding.is_empty() {
            numbered
        } else {
            holding
        }))
    }

    /// Takes request `id` out of the waiting queue, where it is most often the first. Returns
    /// whether it waited.
    fn unqueue(&mut self, id: RequestId) -> bool {
        let position = self
            .requests
            .waiting
            .iter()
            .position(|waiting| *waiting == id);
        if let Some(position) = position {
            self.requests.waiting.remove(position);
        }
        position.is_some()
    }

    /// Rejects waiting request `id` as invalid (`EXCEEDS_CAPACITY`) before any event of its
    /// scheduling: no group serving it can ever hold its prompt, so it is never scheduled and
    /// holds no owner. A warm-up request's id is handed to the request behind it.
    fn exceeds_capacity(&mut self, id: RequestId) {
        self.unqueue(id);
        self.chains.cancel(id);
        let Some(entry) = self.remove_entry(id) else {
            return;
        };
        if entry.delivery.warm_up {
            self.arrive_behind_warm_up(id);
        } else {
            if let Some(lend) = &entry.input.lend {
                if self.is_cross_epoch_handoff(&entry.input) {
                    self.emit(super::super::types::Output::DrainFailed(format!(
                        "target cannot fit migrated cache for request {}: {EXCEEDS_CAPACITY}",
                        id.0
                    )));
                }
                self.return_unattached_lend(lend);
            }
            let rejection = Event::Rejected {
                kind: RejectionKind::Invalid,
                message: EXCEEDS_CAPACITY.to_owned(),
            };
            self.send_unheld(id, rejection);
        }
    }

    /// Waiting request `id` reaches the machine (`Input::Arrived`) on its home: the group `named`
    /// when given, the schedule's choice, else the token group that holds the fewest requests
    /// below its slots; either among the groups that may be its home ([`Scheduler::homes`]),
    /// below its slots, and encoding images for a request with images. A request whose prompt no
    /// group serving it can ever hold ends rejected ([`Scheduler::exceeds_capacity`]).
    fn enter(&mut self, id: RequestId, named: Option<usize>) -> Entering {
        // Wait non-blockingly while a background thread hashes this prompt's chain so the
        // scheduler loop never blocks on `recv()` and keeps feeding live GPU batches.
        if self.chains.is_hashing(id) {
            return Entering::Waits;
        }
        // After a drain, the first arrival asks the pool for its catalogue
        // (`Arrival::continues`); the others wait for that answer, so that none maps a block
        // another session evicted while this scheduler did not serve.
        if self.lists_first() && self.tier.has_pending_listings() {
            return Entering::Waits;
        }
        if !self.requests.contains_key(&id) {
            self.unqueue(id);
            return Entering::Ended;
        }
        let is_continuation = self
            .requests
            .get(&id)
            .is_some_and(|entry| entry.input.lend.is_some());
        if !self.serving.allow_admission(is_continuation) {
            return Entering::Waits;
        }
        let homes = match self.homes(id) {
            Ok(Some(homes)) => homes,
            Ok(None) => {
                self.exceeds_capacity(id);
                return Entering::Ended;
            }
            Err(error) => {
                self.fail(error);
                return Entering::Waits;
            }
        };
        // A continuation of a request the predecessor of an epoch update ran, whose committed
        // blocks a holder copied before the switch, takes that holder: already attached and
        // counted on its group, it holds the copies the request's import then omits
        // ([`Scheduler::adopt`]). A holder on a group that cannot be the request's home is given
        // up, and the request imports every position.
        let lend = self
            .requests
            .get(&id)
            .and_then(|entry| entry.input.lend.clone());
        // Wait for an active streaming follow to emit its terminal `Followed { done: true }`
        // (guaranteed by `BufferPool::lend` closing all follows of the lent owner) so the final
        // batch lands and is adopted cleanly without racing the final `Request::Import`.
        if lend
            .as_ref()
            .is_some_and(|lend| self.has_active_follow_for(lend))
        {
            return Entering::Waits;
        }
        // A holder attached before the group's step-page-backed slots were stated (an epoch
        // update's pre-copy, which precedes the promotion) may hold a slot row whose step-page
        // chunk the ranks do not map. Its continuation waits here, with its holder, and the
        // engine is asked to map exactly that chunk (an exact demand of the chunk's bytes, which
        // the Storage Server answers from what the leaving epoch gives back); the step that
        // reads the engine's statement of the mapped chunks (`Message::StepChunks`) admits it.
        if self.awaits_step_pages(id) {
            return Entering::Waits;
        }
        let mut holder = lend.as_ref().and_then(|lend| self.adopt(lend));
        if let Some(taken) = holder.take_if(|taken| !homes.contains(&taken.home)) {
            self.control
                .take(hlse_core::serving::ControlInput::StartDetach {
                    owner: taken.owner.0,
                    home: taken.home,
                });
            self.pair.submit(runtime::Request::Detach {
                owner: taken.owner,
                after: Vec::new(),
            });
        }
        let home = match &holder {
            Some(taken) => Some(taken.home),
            None => homes
                .iter()
                .copied()
                .filter(|&index| named.is_none_or(|named| named == index))
                .filter(|&index| {
                    self.group_slot_demand(index) < self.slots(index)
                        && self.hosts_images(index, id)
                })
                .min_by_key(|&index| self.group_slot_demand(index)),
        };
        let Some(home) = home else {
            self.ask_leading_step_chunk_for(&homes, named, id);
            return Entering::Waits;
        };
        // The request's place in the waiting queue is the record that the machine does not hold
        // it: its arrival goes to the machine with that place and with nothing else. The machine
        // refuses the arrival of a request it holds, and the scheduler ends a refused arrival as
        // one the machine never held ([`Scheduler::end`]), so an arrival stated for a request
        // that no longer waits would end the request here while the machine kept it.
        if !self.unqueue(id) {
            return Entering::Ended;
        }
        // A lend of a scheduler whose keys or class representations have another root (other
        // weights, another layout/encoding/TP degree, or other kernels) holds KV this scheduler's
        // kernels did not compute: KV computed by another build or representation never serves
        // this scheduler's other requests, so the continuation publishes nothing it commits, its
        // own later blocks included, which depend on it.
        let same_root = lend
            .as_ref()
            .is_none_or(|lend| lend.root == Some(self.lend_root(home)));
        // The machine admits a request as it arrives and maps its cached prefix at once
        // (`Map` before `Admit`): its owner is attached to its home group first, so the
        // map's `Pin` names it and lands ahead of its first `Grow`.
        let group = self.groups[home].id();
        let owner = match holder.as_ref() {
            Some(taken) => taken.owner,
            None => self.alloc_owner(),
        };
        self.set_entry_owner(id, owner, group);
        let Some(entry) = self.requests.get_mut(&id) else {
            return Entering::Ended;
        };
        // A deployment that caches no prefixes (`kv_cache.prefix_caching = false`) publishes
        // nothing a request admitted now commits, for the request's whole life.
        let caching = self.policy.budget.prefix_caching;
        entry.binding.writes = entry.binding.writes && caching && same_root;
        super::super::spans::admission_begins(entry);
        match holder.take() {
            Some(taken) => {
                self.handoff.adopted.insert(owner, taken.held);
            }
            None => {
                self.pair.submit(runtime::Request::Attach { owner, group });
            }
        }
        let adopted = self.handoff.adopted.contains_key(&owner);
        let inputs = self.image_inputs(id, home);
        let Some(entry) = self.requests.get(&id) else {
            return Entering::Ended;
        };
        let mut eos = if entry.input.sampling.ignore_eos {
            Vec::new()
        } else {
            self.groups[home].capacity.eos_token_ids.clone()
        };
        for &stop_id in &entry.input.sampling.stop_token_ids {
            if !eos.contains(&stop_id) {
                eos.push(stop_id);
            }
        }
        let prompt = entry.prompt.clone();
        let input = &entry.input;
        let resumed = input.generated_token_ids.len();
        // Media requests encode their planned calls as prompt positions and complete on their
        // final call via `RowOutcome::Completed` -> `End::Completed` without generating tokens.
        // `Requests` invariant Q5 requires `stop.max_tokens >= 1`, so media arrivals supply `1`
        // while zero-token token requests remain refused.
        let max_tokens = if entry.media.is_some() {
            1
        } else {
            u32::try_from(input.max_und_tokens.saturating_sub(resumed)).unwrap_or(u32::MAX)
        };
        let min_tokens =
            u32::try_from(input.sampling.min_tokens.saturating_sub(resumed)).unwrap_or(u32::MAX);
        let seed = input.sampling.seed.unwrap_or(0);
        // `hlse_core::requests::Stop` skips `eos` checking whenever `ignore_eos` is true; since
        // model EOS tokens were already excluded above when `sampling.ignore_eos` is true, keep
        // `Stop::ignore_eos` false whenever explicit `stop_token_ids` are active.
        let ignore_eos = eos.is_empty();
        let cache_read = input.cache.read;
        let is_migrated = input.is_migrated();
        let prompt_logprobs = input.sampling.prompt_logprobs_requested();
        let lent_here = input.lend.as_ref().is_some_and(|lend| self.lent_here(lend));
        let writes = entry.binding.writes;
        let continues = !input.generated_token_ids.is_empty() || self.lists_first();
        let import = input
            .lend
            .as_ref()
            .map(|lend| (lend.tokens as usize).min(prompt.len()));
        let salt = salt(input);
        let will_transfer = input.transfer;
        let trace = input.trace;
        let chain = self.chains.try_take(id);
        if let Some(ref chained) = chain {
            self.anchor_shared_prefix_snapshots(home, chained);
        } else if !self.arenas.overwritten.is_empty() {
            self.blocks.shared_snapshot_anchors_dirty = true;
        }
        let skip_reading_prefix_cache = !cache_read
            || !(caching || is_migrated)
            || prompt_logprobs
            || adopted
            || lent_here
            || self.bound_skips_prefix_read(home);
        let prompt_len = prompt.len();
        let arrival = Arrival {
            request: id,
            context: hlse_core::serving::NewRequest {
                home,
                prompt,
                inputs,
                salt,
                skip_reading_prefix_cache,
                // A request whose policy writes no cache, or one admitted while the deployment
                // caches no prefixes, publishes nothing it commits.
                no_write: !writes,
                chain,
            },
            seed,
            stop: Stop {
                max_tokens,
                min_tokens,
                eos,
                ignore_eos,
            },
            // A migrated request's prompt holds what another engine generated: its blocks
            // are in the pool, published through that engine's catalogue after this scheduler
            // learned it (`Scheduler::learn_catalogue`).
            continues,
            // P/D: a request whose prompt a prefill replica computed imports the positions
            // its lend holds.
            import,
        };
        // A holder was counted on its group when it was attached.
        if !adopted {
            self.groups[home].held += 1;
        }
        self.requests.homes.insert(id, home);
        self.take(Input::Arrived(arrival));
        self.perform();
        // Intra-engine multi-group streaming follow: when a multi-chunk prompt is admitted on one
        // group of a multi-group scheduler, ask the serving schedule which group will decode it;
        // if that differs from `home`, start a local follower on the predicted decode group.
        let chunk = self
            .policy
            .config
            .chunked_prefill_size
            .map(std::num::NonZeroUsize::get);
        if self.groups.len() > 1
            && !adopted
            && lend.is_none()
            && !will_transfer
            && chunk.is_some_and(|c| prompt_len > c)
            && let Some(dest_home) = self.predict_decode_group(id, home, prompt_len)
            && dest_home != home
        {
            self.start_intra_group_follow(owner, dest_home, prompt_len, trace);
        }
        Entering::Entered
    }

    /// Asks the serving schedule (`schedule.pick`) which worker group would decode request `id`
    /// once its prompt of `prompt_len` tokens finishes computing, using a hypothetical decode-ready
    /// view without mutating serving state.
    fn predict_decode_group(
        &mut self,
        id: RequestId,
        home: usize,
        prompt_len: usize,
    ) -> Option<usize> {
        self.sync_schedule_inputs();
        let mut previous = None;
        self.schedule.update_inputs(|inputs| {
            previous = inputs.set_decode_probe(id.0, u32::try_from(prompt_len).unwrap_or(u32::MAX));
        });
        let budget = self.step_budget();
        let mut groups: Vec<Group> = Vec::with_capacity(self.groups.len());
        for pos in 0..self.groups.len() {
            let free = match self.room_positions(pos) {
                Ok(positions) => positions,
                Err(error) => {
                    self.fail(error);
                    return None;
                }
            };
            let running = if pos == home {
                vec![View::new(id, Some(pos))]
            } else {
                Vec::new()
            };
            groups.push(Group::new(pos, free, running));
        }
        let views = vec![View::new(id, Some(home))];
        let answered = self.schedule.pick(views, groups, budget).ok();
        self.schedule.update_inputs(|inputs| {
            if let Some(fields) = previous {
                inputs.restore_fields(id.0, fields);
            }
        });
        let answered = answered?;
        for (group_idx, work) in answered {
            if work.iter().any(|&(req_idx, _)| req_idx == 0) {
                return Some(group_idx);
            }
        }
        None
    }

    /// The root of the keys of a request homed on group `index`: the page seed of each of the
    /// group's cache classes (the weights of every rank and the class's page layout,
    /// `Capacity::seeds`), bound to the numerics the batches compute with now
    /// ([`crate::batch::numerics::Numerics::key`]), in class order.
    pub(in crate::scheduler) fn key_root(&self, index: usize) -> [u8; 32] {
        computation_root(&self.groups[index].capacity.seeds, self.policy.numerics)
    }

    /// The computation identity keying the serving machine's prefix cache
    /// (`Contexts::computation`): combines the deployment's cache-class page seeds with the
    /// active [`crate::batch::Numerics`] so switching numerics `A -> B -> A` re-hits blocks
    /// previously cached under `A` without contaminating `B`, and blocks written by another
    /// epoch's weights, layout, or kernels are never mapped.
    pub(in crate::scheduler) fn computation_key(&self) -> hlse_core::key::Key {
        let seeds = self
            .groups
            .iter()
            .find(|group| !group.capacity.seeds.is_empty())
            .map(|group| group.capacity.seeds.as_slice())
            .unwrap_or(&[]);
        hlse_core::key::Key(computation_root(seeds, self.policy.numerics))
    }

    /// The root of a lent continuation's numerical and representation compatibility
    /// (`proto::request::Lend::root`): combines [`Self::key_root`] with each context class's
    /// `(tensors, encoding)` representation (`layout_classes`), so a continuation lent by another
    /// representation (such as E4M3 <-> BF16 or TP4 <-> TP8 on single-head KV models) neither
    /// publishes cross-representation KV into this scheduler's prefix cache nor commits blocks
    /// mounted `Held::Shared` by cross-representation `BufferPool::imported_sources` deduplication.
    pub(in crate::scheduler) fn lend_root(&self, index: usize) -> [u8; 32] {
        let mut root = storage::key::Digest::new(b"hlse-lend-root");
        root.bytes(&self.key_root(index));
        root.number(self.arenas.contexts.len() as u64);
        for &class in &self.arenas.contexts {
            if let Some(shape) = self.arenas.layout_classes.get(usize::from(class)) {
                root.bytes(&shape.tensors);
                root.bytes(&shape.encoding);
            }
        }
        root.finish()
    }

    /// The requests a group holds at once while it takes another: its step-page-backed slots
    /// ([`WorkerGroup::open_slots`]), bounded by both its configured slot capacity and the
    /// deployment's running-request limit.
    pub(in crate::scheduler) fn slots(&self, index: usize) -> u32 {
        let running = u32::try_from(self.policy.config.max_running_requests).unwrap_or(u32::MAX);
        self.groups[index]
            .capacity
            .slots
            .min(self.groups[index].open_slots())
            .min(running)
    }

    /// The schedule's `reject`, lent the waiting requests: those it names end as rejected.
    fn reject_waiting(&mut self) {
        let ids: Vec<RequestId> = self.requests.waiting.iter().copied().collect();
        let views = ids.iter().map(|&id| View::new(id, None)).collect();
        self.sync_schedule_inputs();
        match self.schedule.reject(views) {
            Ok(rejected) => {
                for position in rejected {
                    let Some(&id) = ids.get(position) else {
                        continue;
                    };
                    self.requests.waiting.retain(|waiting| *waiting != id);
                    self.chains.cancel(id);
                    if let Some(entry) = self.remove_entry(id)
                        && let Some(lend) = &entry.input.lend
                    {
                        self.return_unattached_lend(lend);
                    }
                    let rejection = Event::Rejected {
                        kind: RejectionKind::Rejected,
                        message: REJECTED.to_owned(),
                    };
                    self.send_unheld(id, rejection);
                }
            }
            Err(fault) => self.schedule_failed(fault),
        }
    }
}

/// The step's decision.
impl Scheduler {
    /// How long a row of the open answer may wait for the pool's placement before it is set
    /// aside: one measured step (the longest the served shapes measured), or `Duration::ZERO` on
    /// cold start before any step has been measured so already-placed rows launch immediately
    /// instead of deadlocking waiting for the first step measurement.
    fn withheld_bound(&self) -> Duration {
        self.exec
            .step_times
            .values()
            .copied()
            .max()
            .filter(|&micros| micros > 0)
            .map_or(Duration::ZERO, Duration::from_micros)
    }

    /// When the open answer's withheld rows are due to be set aside, on the wall clock the loop
    /// waits on; `None` while no answer is open, the scheduler is paused, or no row of the open
    /// answer is placed yet (since `defer_withheld` waits for the pool whenever zero rows are
    /// placed, returning `Some(now)` would busy-spin the scheduler loop).
    pub(in crate::scheduler) fn withheld_due(&self) -> Option<Instant> {
        let asked_ns = self.exec.answer_asked.map(registry::clock::at);
        let bound_ns = u64::try_from(self.withheld_bound().as_nanos()).unwrap_or(u64::MAX);
        let due_ns = self
            .serving
            .withheld_due_at(self.control.is_paused(), asked_ns, bound_ns)?;
        let now = self.clock.now();
        let now_ns = registry::clock::at(now);
        let left = Duration::from_nanos(due_ns.saturating_sub(now_ns));
        Some(now + left)
    }

    /// Reads the scheduler's bounds on `clock` from now on.
    pub fn set_clock(&mut self, clock: super::super::Clock) {
        self.clock = clock;
        self.obs.published = self.clock.now();
    }

    /// Sets aside each row of the open answer the pool has not placed once `withheld_bound` has
    /// elapsed since the answer's reservations were asked, while another row of it is placed
    /// (`Input::Defer`): the placed rows launch without waiting for a placement the pool
    /// withholds, and a row set aside launches once placed, at a later decision. An answer none
    /// of whose rows is placed, such as an answer of one row, waits for the pool. The machine
    /// sets each row aside once.
    pub(in crate::scheduler) fn defer_withheld(&mut self) {
        if !self.serving.deciding() {
            self.exec.answer_asked = None;
            return;
        }
        let now = self.clock.now();
        let Some(asked) = self.exec.answer_asked else {
            self.exec.answer_asked = Some(now);
            return;
        };
        let bound = self.withheld_bound();
        if self.control.is_paused() || now.duration_since(asked) < bound {
            return;
        }
        if !self.serving.has_deferrable_withheld() {
            return;
        }
        let rows = self.serving.open_rows();
        let mut left_out = 0;
        for (request, placed) in rows {
            if !placed {
                tracing::debug!(%request, "a withheld row is set aside from the open answer");
                self.take(Input::Defer { request });
                left_out += 1;
            }
        }
        self.count_left_out(left_out);
        self.perform();
        if !self.serving.deciding() {
            self.exec.answer_asked = None;
        }
    }

    /// Stamps the answer a decision just opened with the time its reservations were asked; the
    /// bound of its withheld placements runs from it ([`Scheduler::defer_withheld`]).
    fn answer_opened(&mut self) {
        self.exec.answer_asked = self.serving.deciding().then(|| self.clock.now());
        self.exec.answer_asked_ns = service::span::now();
    }

    /// Lends the machine's decision to the schedule's `pick`: the ready requests, each on its home
    /// group, then the preempted ones and the arrivals that contend for the slots
    /// ([`Scheduler::contended`]) as waiting requests, and the groups with room, each with the
    /// positions a request can take there ([`Scheduler::room_positions`]), within the step's
    /// budget. The machine checks the answer for the ready requests (each request on its group,
    /// within its stated positions and the budget) and refuses one outside the interface as the
    /// schedule's fault; an accepted answer's reservations leave as `Grow`s. The preempted
    /// requests the answer names are admitted again in the order it names them
    /// ([`Scheduler::readmit`]), and the arrivals it names enter the machine in that order on the
    /// groups it names ([`Scheduler::enter_named`]); both compute from the next step on: the
    /// schedule orders their admission as it orders any waiting request's.
    ///
    /// Whether the schedule was asked: a step that has nothing to decide, or whose machine still
    /// waits for an earlier answer, asks it nothing.
    #[cfg(test)]
    pub(in crate::scheduler) fn dispatch(&mut self) -> bool {
        self.dispatch_budgeted(None, false).0
    }

    /// Runs one scheduling decision with an optional online step-time deadline for bulk
    /// `preempt_yielding` and `readmit` loops. Returns `(asked, more_work)` where `more_work` is
    /// `true` when additional immediately actionable preemptions or readmissions remain for the
    /// next scheduler step.
    pub(in crate::scheduler) fn dispatch_budgeted(
        &mut self,
        deadline: Option<Instant>,
        already_preempted: bool,
    ) -> (bool, bool) {
        if self.control.is_paused() || self.serving.deciding() {
            return (false, false);
        }
        let mut more_work =
            if already_preempted && deadline.is_some_and(|limit| Instant::now() >= limit) {
                false
            } else {
                self.preempt_yielding(deadline)
            };
        self.take(Input::Tick {
            now: self.control.step(),
        });
        self.perform();
        // The rows set aside that the pool placed since launch first, as the open answer of this
        // decision; the schedule is asked once no answer waits.
        let aside_ids = self.serving.aside();
        if !aside_ids.is_empty() {
            for id in aside_ids {
                self.requests.mark_record_dirty(id);
            }
        }
        self.take(Input::Rejoin);
        self.perform();
        if self.serving.deciding() {
            self.answer_opened();
            return (false, more_work);
        }
        // Break a mutual shortage-wait stall per DP group before asking `Serving` for ready
        // candidates, so active traffic on another DP group never masks a stalled group.
        if self.serving.shortage_waiting() > 0 {
            let returning_groups: Vec<u32> = (0..self.groups.len())
                .filter(|&index| self.group_room_pending(index))
                .map(|index| index as u32)
                .collect();
            let before = self.serving.shortage_waiting();
            self.take(Input::ResolveShortageStall { returning_groups });
            if self.serving.shortage_waiting() < before {
                self.requests.mark_records_full_resync();
            }
            self.perform();
        }
        let (active_requests, groups) = self.serving.candidates();
        // A request is judged for starvation only while it is ready (not shortage-parked inside
        // `Serving`) and a group has room.
        if !self.requests.passed_over.is_empty() {
            if groups.is_empty() {
                self.requests.passed_over.clear();
            } else {
                let active_set: HashSet<RequestId> = active_requests.iter().copied().collect();
                self.requests
                    .passed_over
                    .retain(|request, _| active_set.contains(request));
            }
        }
        // Authoritative preempted requests from `Serving` (single source of truth), excluding
        // requests currently awaiting an emitted host-tier `Load` or arrival `List`. While
        // handoff imports are pending, defer re-admitting brand-new non-continuations so they do
        // not re-fill `kv_rw` ahead of imports.
        let mut preempted: Vec<RequestId> = Vec::new();
        for req_id in self.resumable_preempted() {
            let is_continuation = self
                .requests
                .get(&req_id)
                .is_some_and(|entry| entry.input.lend.is_some());
            if !self.serving.allow_admission(is_continuation) {
                continue;
            }
            // While arena growth is still outstanding, do not immediately re-admit a
            // preempted prompt whose full prompt still exceeds the arena's current mapped
            // capacity; doing so would thrash it back into `Shortage` before smaller
            // requests finish and before growth arrives.
            if let (Some(&home), Some(entry)) =
                (self.requests.homes.get(&req_id), self.requests.get(&req_id))
                && self.below_reach(home)
            {
                let fits_now = match self.holds_alone(
                    home,
                    entry.prompt.len(),
                    entry.binding.writes,
                    super::relief::Extent::Now,
                ) {
                    Ok(v) => v,
                    Err(error) => {
                        self.fail(error);
                        return (false, false);
                    }
                };
                if !fits_now {
                    continue;
                }
            }
            preempted.push(req_id);
        }
        preempted.sort_unstable();
        // The slot-acquiring arrivals that contend for the slots, in arrival order
        // ([`Scheduler::contended`]): the answer chooses which enter, as it chooses a preempted
        // request's readmission. Waiting continuations backed by an attached follower holder on a
        // valid home already own their slot and are admitted through Pass 1 once their follow ends.
        // A drain admits nothing.
        let arrivals = if self.control.is_draining() {
            Vec::new()
        } else {
            match self.contended() {
                Ok(arrivals) => arrivals,
                Err(error) => {
                    self.fail(error);
                    return (false, false);
                }
            }
        };
        if (active_requests.is_empty() && preempted.is_empty() && arrivals.is_empty())
            || groups.is_empty()
        {
            return (false, more_work);
        }
        let reached = |serving: &hlse_core::serving::Serving, id: RequestId| {
            serving
                .view(id)
                .map(|view| view.computed.saturating_add(view.in_flight))
        };
        let before: Vec<(RequestId, Option<usize>)> = active_requests
            .iter()
            .map(|&id| (id, reached(&self.serving, id)))
            .collect();

        self.sync_schedule_inputs();
        let budget = self.step_budget();
        // A pick of a request with images holds its blocks whole (`images::hold_whole`).
        let reaches = self.reaches(&active_requests);
        let tokens = budget.tokens;
        let homes: HashMap<RequestId, u32> = active_requests
            .iter()
            .map(|&id| {
                let home = self.requests.homes.get(&id).copied().unwrap_or(0);
                (id, u32::try_from(home).unwrap_or(u32::MAX))
            })
            .collect();
        let mut frees: HashMap<u32, u32> = HashMap::with_capacity(groups.len());
        for &group in &groups {
            let free = match self.room_positions(group as usize) {
                Ok(positions) => positions,
                Err(error) => {
                    self.fail(error);
                    return (false, false);
                }
            };
            frees.insert(group, free);
        }
        // A request whose positions are being copied to another group is lent to no decision
        // until the copy ends. Prune the incrementally-tracked `moving` set in O(moving.len()).
        self.requests.prune_moving();
        let moving = &self.requests.moving;
        let preempted: Vec<RequestId> = if moving.is_empty() {
            preempted
        } else {
            preempted
                .into_iter()
                .filter(|id| !moving.contains(id))
                .collect()
        };

        let schedule = &mut self.schedule;
        let mut fault = None;
        let mut moves: Vec<(RequestId, u32)> = Vec::new();
        // The preempted requests the answer names, in the order it names them.
        let mut admitted: Vec<RequestId> = Vec::new();
        // The arrivals the answer names, in the order it names them, each with the index of the
        // group it names it on.
        let mut entering: Vec<(RequestId, usize)> = Vec::new();
        let started = Instant::now();
        let (first_batch, called) = (self.exec.next_batch_raw(), service::span::now());
        // The machine lends a decision only while no earlier answer waits.
        let mut asked = false;
        self.serving.dispatch(|requests, groups| {
            asked = true;
            let requests: Vec<_> = split(requests)
                .into_iter()
                .filter(|(_, id)| !moving.contains(id))
                .collect();
            let groups = split(groups);
            // The ready requests carrying their actual home group IDs (even when that group is
            // currently busy and absent from `groups`, so schedules never misclassify a running
            // request as a waiting arrival), then the preempted ones and the contending arrivals
            // after them, holding no group (`None`): each waits to be admitted (again), and the
            // schedule names it as it names any waiting request.
            let ready = requests.len();
            let views: Vec<View> = requests
                .iter()
                .map(|(_, id)| View::new(*id, homes.get(id).map(|&home| home as usize)))
                .chain(preempted.iter().map(|&id| View::new(id, None)))
                .chain(arrivals.iter().map(|&id| View::new(id, None)))
                .collect();
            let lent: Vec<Group> = groups
                .iter()
                .map(|(_, id)| {
                    let group_id = *id as usize;
                    let running = requests
                        .iter()
                        .filter(|(_, request)| homes.get(request) == Some(id))
                        .map(|(_, request)| View::new(*request, Some(group_id)))
                        .collect();
                    Group::new(group_id, frees.get(id).copied().unwrap_or(0), running)
                })
                .collect();
            match schedule.pick(views, lent, budget) {
                Ok(answered) => {
                    // A work naming a preempted request admits it again rather than computing a
                    // step of the machine's: it leaves the answer, and the request is resumed on
                    // its own group, whichever group the work names, once the answer is accepted.
                    // A work naming an arrival leaves the answer too: the arrival enters the
                    // machine on the group the work names once the answer is accepted, and
                    // computes from the next step on.
                    let answered: Vec<(usize, Vec<(usize, NonZeroU32)>)> = answered
                        .into_iter()
                        .map(|(group, work)| {
                            let (work, waiting): (Vec<_>, Vec<_>) =
                                work.into_iter().partition(|(request, _)| *request < ready);
                            for (request, _) in waiting {
                                let position = request - ready;
                                if let Some(&id) = preempted.get(position) {
                                    admitted.push(id);
                                } else if let Some(&id) = arrivals.get(position - preempted.len())
                                    && let Some(&(_, home)) = groups.get(group)
                                {
                                    entering.push((id, home as usize));
                                }
                            }
                            (group, work)
                        })
                        .collect();
                    // A request the answer places on another group than its own moves there
                    // first (`Input::MoveGroup`, two phases): this step forms none of its work,
                    // and its later steps run on that group.
                    let answered = answered
                        .into_iter()
                        .map(|(group, work)| {
                            let Some(&(_, to)) = groups.get(group) else {
                                return (group, work);
                            };
                            let (stays, leaves): (Vec<_>, Vec<_>) =
                                work.into_iter().partition(|(request, _)| {
                                    requests.get(*request).is_none_or(|(_, id)| {
                                        homes.get(id).is_none_or(|home| *home == to)
                                    })
                                });
                            for (request, _) in leaves {
                                if let Some(&(_, id)) = requests.get(request) {
                                    moves.push((id, to));
                                }
                            }
                            (group, stays)
                        })
                        .collect();
                    let ids: Vec<RequestId> = requests.iter().map(|(_, id)| *id).collect();
                    let answered =
                        super::super::images::hold_whole(answered, &ids, &reaches, tokens);
                    answer(requests, groups, answered)
                }
                Err(error) => {
                    fault = Some(error);
                    Vec::new()
                }
            }
        });
        self.ledger
            .add(super::super::cost::Operation::Decide, 1, started);
        let answered = service::span::now();
        // The machine refuses an answer outside the interface whole, as the schedule's fault
        // (`Output::Fault`, reported directly by `perform()`): the admissions it named are
        // refused with it.
        let accepted = fault.is_none();
        match fault {
            Some(fault) => self.schedule_failed(fault),
            None => self.schedule.decided(),
        }
        let (_, faulted) = self.perform();
        self.answer_opened();
        super::super::spans::scheduled(first_batch..self.exec.next_batch_raw(), called, answered);
        if accepted && !faulted {
            let more_readmit = self.readmit(admitted, deadline);
            if more_readmit && !self.serving.deciding() {
                more_work = true;
            }
            self.enter_named(entering);
        }

        // A request the decision reserved positions for (or admitted) made progress; one whose
        // home group was offered in this decision and that the decision passed over keeps the
        // instant since which every eligible decision has. A ready request whose home group was
        // busy (absent from `groups`) could not be scheduled on its home group in this step and
        // must neither start a starvation clock nor trip `Fault::Stalled`.
        let now = self.clock.now();
        for (id, reached_before) in before {
            if reached(&self.serving, id) != reached_before {
                self.requests.mark_record_dirty(id);
                self.requests.passed_over.remove(&id);
            } else if homes.get(&id).is_some_and(|home| groups.contains(home)) {
                self.requests.passed_over.entry(id).or_insert(now);
            }
        }
        self.judge_starvation(now, &groups);
        for (request, group) in moves {
            let to = group as usize;
            if to >= self.groups.len() {
                continue;
            }
            let can_move = self
                .requests
                .get(&request)
                .filter(|entry| !entry.handoff.moving && entry.handoff.lent.is_none())
                .is_some_and(|entry| {
                    let has_follower = entry.owner.is_some_and(|(from, _)| {
                        self.handoff
                            .follower_owner_for(None, self.handoff.session, from.0)
                            .and_then(|follower| self.handoff.imports.get(&follower))
                            .is_some_and(|f| f.home == to)
                    });
                    has_follower || self.group_slot_demand(to) < self.slots(to)
                });
            if can_move {
                self.take(Input::MoveGroup { request, group });
                self.perform();
            }
        }
        (asked, more_work)
    }

    /// The starvation bound (`starvation_timeout`): a ready request every decision has passed
    /// over, while its home group had room, for longer than the bound is the serving schedule's
    /// fault (`Fault::Stalled`): a schedule on trial rolls back, and a committed one is
    /// unregistered, so that the schedule it covered (the built-in `arrival`) decides from the
    /// next step. Every request's clock starts over under it.
    fn judge_starvation(&mut self, now: Instant, groups: &[u32]) {
        let Some(timeout) = self
            .policy
            .config
            .starvation_timeout
            .filter(|duration| !duration.is_zero())
        else {
            return;
        };
        let starved = self
            .requests
            .passed_over
            .iter()
            .filter(|(id, since)| {
                let home_lent = self
                    .requests
                    .homes
                    .get(id)
                    .and_then(|&home| u32::try_from(home).ok())
                    .is_none_or(|home| groups.contains(&home));
                home_lent && now.saturating_duration_since(**since) > timeout
            })
            .map(|(id, _)| *id)
            .min_by_key(|id| id.0);
        if let Some(id) = starved {
            self.requests.passed_over.clear();
            self.schedule_failed(Fault::Stalled(id));
        }
    }
}

/// What became of a waiting request offered to the machine ([`Scheduler::enter`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entering {
    /// It reached the machine on its home.
    Entered,
    /// Nothing reached the machine: it left the queue rejected or no longer held, or it had
    /// left the queue already.
    Ended,
    /// It waits: no group it may call home has a slot (or the room) for it now, or the first
    /// listing of the pool's catalogue is still owed.
    Waits,
}

/// Derives the 32-byte computation digest from the cache-class page seeds and active numerics
/// (`hlse_core::contexts::Contexts::computation`).
pub(in crate::scheduler) fn computation_root(
    seeds: &[storage::Key],
    numerics: crate::batch::Numerics,
) -> [u8; 32] {
    let mut root = storage::key::Digest::new(b"hlse-block-root");
    root.number(seeds.len() as u64);
    for seed in seeds {
        root.bytes(&numerics.key(seed).0);
    }
    // A group that states no seed is still keyed by the numerics alone.
    root.bytes(&numerics.0.0);
    root.finish()
}

/// Builds the canonical per-request isolation salt from an optional tenant isolation key and an
/// optional adapter ID. Re-exported from [`storage::key`] so the scheduler, daemon, and router
/// derive byte-identical keys; the computation identity (`computation_root`) lives on the serving
/// machine's declaration (`Contexts::computation`), not in the salt.
pub(in crate::scheduler) use storage::key::isolation_salt;

/// The isolation key a request's blocks are named under (`Arrival::salt`): its client's cache
/// isolation key and the weight adapter it computes under.
fn salt(input: &proto::request::GenerationRequest) -> Vec<u8> {
    isolation_salt(input.cache.isolation_key, input.adapter)
}

/// The candidates a decision lent, each with its pick.
#[expect(
    clippy::disallowed_methods,
    reason = "the base lends the machine's candidates to the schedule package as views at their \
              positions, and maps the package's positions back to the picks"
)]
fn split<T>(candidates: hlse_core::decision::Candidates<'_, T>) -> Vec<(Pick<'_, T>, T)> {
    candidates.split()
}

/// The schedule's answer by positions, as the machine's answer of picks: a position answered twice
/// or of no candidate is left out (the stub refuses both before they get here).
fn answer<'s>(
    requests: Vec<(Pick<'s, RequestId>, RequestId)>,
    groups: Vec<(Pick<'s, u32>, u32)>,
    answered: Vec<(usize, Vec<(usize, NonZeroU32)>)>,
) -> Answer<'s> {
    let mut requests: Vec<Option<Pick<'s, RequestId>>> =
        requests.into_iter().map(|(pick, _)| Some(pick)).collect();
    let mut groups: Vec<Option<Pick<'s, u32>>> =
        groups.into_iter().map(|(pick, _)| Some(pick)).collect();
    answered
        .into_iter()
        .filter_map(|(group, work)| {
            let group = groups.get_mut(group)?.take()?;
            let work = work
                .into_iter()
                .filter_map(|(request, tokens)| Some((requests.get_mut(request)?.take()?, tokens)))
                .collect();
            Some((group, work))
        })
        .collect()
}
