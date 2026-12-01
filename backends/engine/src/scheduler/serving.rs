//! The driver of the serving machine: the scheduler as the backend of
//! [`evoserve_core::serving::Serving`].
//!
//! The machine decides; the driver performs. Every output of the machine becomes its effect here,
//! and every completion of an effect goes back to the machine as an input (core-audit §2,
//! principles 4 and 5):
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
//! | `Import` | `Request::Import` of the lent positions from the lender's owner | `Imported` → `imported`, a failure → `failed` |
//! | `Forget` | `Request::Detach` (none for a lent owner); the entry leaves | — |
//! | `Fault` | the schedule's fault ([`Scheduler::schedule_failed`]) | — |
//!
//! The pool's questions to the queue pair's allocator (`Completion::Ask`) are answered by the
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
//! request submitted to transfer once its first token is committed, and an arrival's `import` for
//! one submitted with a lend. It gives none of the host tier's inputs (`Store`, `Demote`,
//! `Prefetch`). A request's input images are inputs of its arrival, whose blocks each step that
//! reaches them encodes before its forward ([`super::images`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use evoserve::request::{Request as View, RequestId as ViewId};
use evoserve::schedule::{Block, BlockId, Group, Shortage};
use evoserve_core::Machine as _;
use evoserve_core::contexts::KeyForm;
use evoserve_core::decision::Pick;
use evoserve_core::requests::Stop;
use evoserve_core::serving::{
    Answer, Arrival, End, Event as Emitted, Forget, Grow, Input, Launch, LaunchRow, Load, Map,
    Output, Publish, Reclaim, Release, RowOutcome, Store,
};
use proto::request::{Event, FinishReason, PositionLogprobs, RejectionKind, RequestId, StopReason};
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId};

use crate::batch::{Batch, BatchId, BatchOutput, CallStatus, ErrorCode};
use crate::package::Waiting;

use super::Scheduler;
use super::entry::Entry;
use super::package::Fault;
use super::probes::{BlockEvent, DEVICE};
use super::types::{Error, GrowItem};

/// The rejection of a waiting request the deployment's schedule named in its `reject`.
const REJECTED: &str = "the deployment's schedule rejected the request while it waited";

/// The rejection of a request that arrives while the waiting queue is at its bound (SD §7.2).
const QUEUE_FULL: &str = "scheduler waiting queue is full";

/// How the host-tier store of one key ended ([`Scheduler::stored`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum StoreEnd {
    /// The host holds the copy this store made.
    Held,
    /// The pool copied nothing: the host holds the block already, another store fills it, or
    /// no device copy was left to store. The key is not offered again.
    Skipped,
    /// Refused, short of host room, or its copy failed: the key may be offered again.
    Failed,
}

/// The rejection of a waiting request whose prompt no group that serves it can hold, even through
/// the growth its arenas have outstanding (`docs/architecture.md`, "Recompute preemption").
const EXCEEDS_CAPACITY: &str = "request exceeds total KV capacity";

/// A group's launched step: the machine's token, the outcome of each row as its part's output
/// returns, and the parts still running.
pub(super) struct Launched {
    launch: Launch,
    outcomes: Vec<Option<RowOutcome>>,
    parts: usize,
}

impl Launched {
    /// The machine's launch: its step and rows.
    pub(super) fn launch(&self) -> &Launch {
        &self.launch
    }
}

/// A `Publish` whose commits the pool has not all answered: its token, and per block its owner,
/// class, index, key and the identity the pool's answer gave it (`Some(None)`: not published).
pub(super) struct Publishing {
    publish: Publish,
    blocks: Vec<Committing>,
}

/// A block a `Publish` commits: its owner, class, position and key, and the identity the pool's
/// answer gave it (`Some(None)`: not published; `None`: not answered yet).
type Committing = (OwnerId, u8, u32, Key, Option<Option<usize>>);

/// A run of shared blocks an admission's `Map` names for a request's owner, from position `at`
/// of `class`, waiting for the commits of its keys when it cannot be pinned yet. A tail an
/// admission continues from is a run of one key that is cloned into the owner's own pages there
/// (`clone`) rather than pinned.
pub(super) struct Pinning {
    request: RequestId,
    owner: OwnerId,
    class: u8,
    at: u32,
    keys: Vec<Key>,
    clone: bool,
}

/// A `Load` under way: the owner the host tier's blocks are loaded into and, per block, its
/// class, position, key and whether its load ended well (`None`: not answered yet).
pub(super) struct Loading {
    load: Load,
    owner: OwnerId,
    blocks: Vec<(u8, u32, Key, Option<bool>)>,
    /// The blocks, by index into `blocks`, whose load the pool found no room for: each is asked
    /// again once room returns ([`Scheduler::load_room`]).
    short: Vec<usize>,
    /// Whether the load gives way to its group's shortage ([`Scheduler::yield_load`]): its
    /// short blocks are not asked again, and once the blocks in flight are answered every page
    /// it loaded is given back and it waits to start again ([`Scheduler::withdraw_load`]).
    yielding: bool,
    /// The blocks, by index into `blocks`, the pool answered `Loaded` without a copy: the
    /// group's device holds the key already, and the owner's pages do not. The machine learns
    /// them as loaded, and the admission's map pins them as any shared block it finds.
    unfilled: Vec<usize>,
}

/// A request's move to another group (`Migrate`) under way: the pool lends its old owner, the
/// new owner imports every position it holds, and commits the shared blocks the new group did not
/// know under their keys.
pub(super) struct Moving {
    migrate: evoserve_core::serving::Migrate,
    /// The old owner, lent for the import.
    from: OwnerId,
    /// What the new owner imports: `(class, first block, blocks)`.
    tables: Vec<(u8, u32, u32)>,
    /// The copied shared blocks to commit once imported, `(class, position, key)`, in the order
    /// of `Migrate::copied`, each with the identity its commit gave (`Some(None)`: not
    /// published; `None`: not answered yet).
    commits: Vec<(u8, u32, Key, Option<Option<usize>>)>,
}

/// The low watermark of a shortage's relief: the blocks of each appended context a running
/// request takes beyond its next step, which the relief frees ahead for it (SD §4.4).
const LOW_WATERMARK: usize = 1;

/// The requests and shared blocks a scheduler names to the machine and the pool.
#[derive(Default)]
pub(super) struct Blocks {
    /// The identity of each published block by its key, and the key, context class, and
    /// publication time of each identity.
    ids: HashMap<Key, usize>,
    keys: BTreeMap<usize, (Key, u8, Instant)>,
    next: usize,
}

impl Blocks {
    /// The identity of the block published under `key` for context class `class`, given the first
    /// time it is.
    fn identity(&mut self, key: Key, class: u8) -> usize {
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }
        let id = self.next;
        self.next += 1;
        self.ids.insert(key, id);
        self.keys.insert(id, (key, class, Instant::now()));
        id
    }

    /// The context class recorded for block `id`, if still published.
    fn class_of(&self, id: usize) -> Option<u8> {
        self.keys.get(&id).map(|&(_, class, _)| class)
    }

    /// The identities of every block published and not reclaimed.
    pub(super) fn published(&self) -> Vec<usize> {
        self.keys.keys().copied().collect()
    }

    /// The identity and key of every block published and not reclaimed.
    pub(super) fn published_keys(&self) -> Vec<(usize, Key)> {
        self.keys
            .iter()
            .map(|(&id, (key, ..))| (id, *key))
            .collect()
    }

    /// Forgets the block `id`, returning its key.
    fn forget(&mut self, id: usize) -> Option<Key> {
        let (key, ..) = self.keys.remove(&id)?;
        self.ids.remove(&key);
        Some(key)
    }
}

/// Arrival and admission (SD §3.2).
impl Scheduler {
    /// Queues `input`, a request under the event window `window`, or refuses it: one the
    /// deployment cannot serve is rejected as invalid, one that arrives while the waiting queue
    /// is at its bound as overloaded. A warm-up request's events are dropped.
    pub(super) fn arrive(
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
        if !warm_up && self.cache.get(&id).is_some_and(|entry| entry.warm_up) {
            self.behind_warm_up.push((input, window, conditions));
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
        let mut entry = Entry::new(*request, self.epoch, Instant::now(), window.get(), warm_up);
        let laid = self.lay_out_images(&mut entry);
        let refusal = if let Some(drain) = &self.draining {
            // A drain admits nothing: the request continues elsewhere, having computed nothing.
            Some(super::types::migratable(drain.cause))
        } else if let Err(message) = laid.and_then(|()| self.validate(&entry)) {
            Some(Event::Rejected {
                kind: RejectionKind::Invalid,
                message,
            })
        } else if self
            .budget
            .queued
            .is_some_and(|bound| self.waiting.len() >= bound)
        {
            Some(Event::Rejected {
                kind: RejectionKind::Overloaded,
                message: QUEUE_FULL.to_owned(),
            })
        } else if self.cache.contains_key(&id) {
            Some(Event::Rejected {
                kind: RejectionKind::Invalid,
                message: format!("request {} is served already", id.0),
            })
        } else {
            None
        };
        if let Some(refusal) = refusal {
            // The refused request holds no entry: its event takes no other request's credit.
            if !warm_up {
                self.send_unheld(id, refusal);
            }
            return;
        }
        entry.ended = false;
        self.cache.insert(id, entry);
        self.waiting.push_back(id);
    }

    /// Serves `request`, a warm-up request of the engine (SD §3.2), like a request from the daemon
    /// under an id no request takes, its events dropped.
    pub(super) fn warm_up(
        &mut self,
        mut request: proto::request::GenerationRequest,
        window: NonZeroU32,
    ) {
        // Warm-up requests take ids from the top of the id space, which the daemon's requests,
        // numbered from the bottom, never reach.
        let id = (0..u64::MAX)
            .map(|offset| RequestId(u64::MAX - offset))
            .find(|id| !self.cache.contains_key(id));
        let Some(id) = id else {
            return;
        };
        request.request_id = id;
        self.arrive(request.into(), window, true, Vec::new());
    }

    /// Checks a token request against the deployment before it is queued (SD §3.2); the message
    /// rejects it as invalid. It is refused when no group holds a KV cache, when it fails its own
    /// validation (`GenerationRequest::validate`), when its images are ones no group encodes or
    /// no step holds whole, when the groups do not serve a feature it needs, when its
    /// prompt is empty or no shorter than the longest sequence, and when it needs more than the
    /// deployment's generation limits allow.
    fn validate(&self, entry: &Entry) -> Result<(), String> {
        let request = &entry.input;
        // A group of a model of no token step (its calls are a media request's) ingests no
        // prompt.
        if !self.groups.iter().any(|group| {
            group.capacity.kv_cache.is_some() && group.capacity.ingest_function().is_some()
        }) {
            return Err("generation request requires worker KV resources".to_owned());
        }
        if let Err(error) = request.validate() {
            return Err(format!("invalid generation request: {error:?}"));
        }
        self.validate_images(entry)?;
        if let Err(feature) = self.limits.covers(self.required_features(entry)) {
            return Err(format!(
                "generation request requires worker feature `{feature}`, but the worker does \
                 not support it"
            ));
        }
        if entry.prompt.is_empty() || entry.prompt.len() >= self.max_len {
            return Err(format!(
                "a {}-token context does not fit a sequence of at most {} tokens",
                entry.prompt.len(),
                self.max_len
            ));
        }
        request
            .validate_resources(&self.limits)
            .map_err(|error| format!("invalid generation resource requirements: {error}"))
    }

    /// The waiting requests the schedule rejects end now; then, unless they contend for the
    /// slots ([`Scheduler::contended`]), the waiting requests reach the machine in their order
    /// while a group has a slot ([`Scheduler::enter`]). Contending requests wait for the step's
    /// decision, which lends them to the schedule and admits those its answer names, in its order
    /// ([`Scheduler::enter_named`]).
    pub(super) fn admit(&mut self) {
        if self.waiting.is_empty() || self.paused || self.draining.is_some() {
            return;
        }
        self.reject_waiting();

        if self.contended() {
            // A prompt no group can ever hold still ends now, not when a schedule names it.
            let ids: Vec<RequestId> = self.waiting.iter().copied().collect();
            for id in ids {
                if self.homes(id).is_none() {
                    self.exceeds_capacity(id);
                }
            }
            return;
        }
        while let Some(&id) = self.waiting.front() {
            if self.enter(id, None) == Entering::Waits {
                break;
            }
        }
    }

    /// Whether the waiting requests contend for the groups' slots: some slot is free, and fewer
    /// are free than requests wait. Which of them take the slots is then the schedule's choice,
    /// as a waiting request's admission is (`docs/configuration.md`, "Schedules"): taking them
    /// in arrival order would serve a schedule that orders waiting requests otherwise (shortest
    /// first, by priority) in arrival order whenever the slots bind. With no slot free nothing can
    /// enter, and the waiting requests are not lent; with a slot for every one, each enters at
    /// once and computes in the step it arrived for.
    pub(super) fn contended(&self) -> bool {
        let free: usize = (0..self.groups.len())
            .map(|index| {
                let held = self.groups[index].held;
                self.slots(index).saturating_sub(held) as usize
            })
            .sum();
        free > 0 && self.waiting.len() > free
    }

    /// The waiting requests the decision's answer named, each admitted on the group the answer
    /// named it on ([`Scheduler::enter`]), in the order of that group's work until the first that
    /// cannot enter there: no request named later on a group takes the slot or the room an
    /// earlier one waits for there, while the other groups' admissions go on.
    pub(super) fn enter_named(&mut self, named: Vec<(RequestId, usize)>) {
        let mut blocked: HashSet<usize> = HashSet::new();
        for (id, group) in named {
            if blocked.contains(&group) || !self.waiting.contains(&id) {
                continue;
            }
            if self.enter(id, Some(group)) == Entering::Waits {
                blocked.insert(group);
            }
        }
    }

    /// The groups that may be waiting request `id`'s home, before their slots are counted: the
    /// groups that serve it and whose arenas hold its prompt's pages, now or through the growth
    /// they have outstanding ([`Scheduler::reach`]), or, when none does, those whose arenas hold
    /// them at the size their regions are numbered to (`numbered_bytes`), as a promoted target's
    /// arena does once it grew into its predecessor's memory, though it holds its first segments
    /// alone now. `None` for a prompt no serving group can ever hold; an empty list for a
    /// request no group serves (yet) or one the scheduler no longer holds.
    fn homes(&self, id: RequestId) -> Option<Vec<usize>> {
        let caching = self.budget.prefix_caching;
        let Some((prompt, writes)) = self
            .cache
            .get(&id)
            .map(|entry| (entry.prompt.len(), entry.writes && caching))
        else {
            return Some(Vec::new());
        };
        let serving: Vec<usize> = (0..self.groups.len())
            .filter(|&index| self.homes_request(index, id))
            .collect();
        let holding: Vec<usize> = serving
            .iter()
            .copied()
            .filter(|&index| self.shortfall(index, prompt, writes).is_none())
            .collect();
        let numbered: Vec<usize> = serving
            .iter()
            .copied()
            .filter(|&index| self.numbered_holds(index, prompt, writes))
            .collect();
        if !serving.is_empty() && numbered.is_empty() {
            return None;
        }
        // A prompt only the numbered size holds is admitted as one within reach, and waits for
        // the room or ends with the pool's refusal for size as the growth then stated decides.
        Some(if holding.is_empty() {
            numbered
        } else {
            holding
        })
    }

    /// Takes request `id` out of the waiting queue, where it is most often the first.
    fn unqueue(&mut self, id: RequestId) {
        if let Some(position) = self.waiting.iter().position(|waiting| *waiting == id) {
            self.waiting.remove(position);
        }
    }

    /// Rejects waiting request `id` as invalid (`EXCEEDS_CAPACITY`) before any event of its
    /// scheduling: no group serving it can ever hold its prompt, so it is never scheduled and
    /// holds no owner. A warm-up request's id is handed to the request behind it.
    fn exceeds_capacity(&mut self, id: RequestId) {
        self.unqueue(id);
        let Some(entry) = self.cache.remove(&id) else {
            return;
        };
        if entry.warm_up {
            self.arrive_behind_warm_up(id);
        } else {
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
        // With a host tier, the first arrival asks the pool for its catalogue
        // (`Arrival::continues`); the others wait for that answer, so that each finds what an
        // engine before this one left on the host.
        if self.lists_first() && !self.listing.is_empty() {
            return Entering::Waits;
        }
        if !self.cache.contains_key(&id) {
            self.unqueue(id);
            return Entering::Ended;
        }
        let Some(homes) = self.homes(id) else {
            self.exceeds_capacity(id);
            return Entering::Ended;
        };
        let home = homes
            .into_iter()
            .filter(|&index| named.is_none_or(|named| named == index))
            .filter(|&index| {
                self.groups[index].held < self.slots(index) && self.hosts_images(index, id)
            })
            .min_by_key(|&index| self.groups[index].held);
        let Some(home) = home else {
            return Entering::Waits;
        };
        self.unqueue(id);
        // The machine admits a request as it arrives and maps its cached prefix at once
        // (`Map` before `Admit`): its owner is attached to its home group first, so the
        // map's `Pin` names it and lands ahead of its first `Grow`.
        let group = self.groups[home].id();
        let owner = OwnerId(self.next_owner);
        let Some(entry) = self.cache.get_mut(&id) else {
            return Entering::Ended;
        };
        self.next_owner += 1;
        entry.owner = Some((owner, group));
        // A deployment that caches no prefixes (`kv_cache.prefix_caching = false`) publishes
        // nothing a request admitted now commits, for the request's whole life.
        let caching = self.budget.prefix_caching;
        entry.writes = entry.writes && caching;
        super::spans::admission_begins(entry);
        self.pair.submit(runtime::Request::Attach { owner, group });
        let inputs = self.image_inputs(id, home);
        let Some(entry) = self.cache.get(&id) else {
            return Entering::Ended;
        };
        let eos = self.groups[home].capacity.eos_token_ids.clone();
        let input = &entry.input;
        let resumed = input.generated_token_ids.len();
        let arrival = Arrival {
            request: id.0,
            prompt: entry.prompt.clone(),
            seed: input.sampling.seed.unwrap_or(0),
            stop: Stop {
                max_tokens: u32::try_from(input.max_und_tokens.saturating_sub(resumed))
                    .unwrap_or(u32::MAX),
                min_tokens: u32::try_from(input.sampling.min_tokens.saturating_sub(resumed))
                    .unwrap_or(u32::MAX),
                eos,
                ignore_eos: input.sampling.ignore_eos,
            },
            home: u32::try_from(home).unwrap_or(u32::MAX),
            params: Vec::new(),
            inputs,
            salt: salt(&self.key_root(home), input),
            // A request whose policy reads no cache, or one that scores its prompt (every
            // prompt position must be computed to score it), maps no cached prefix; nor does
            // one admitted while its group's arena has a bound outstanding, so that the
            // cached blocks past the bound are let go ([`Scheduler::bound`]). While the
            // deployment caches no prefixes only a migrated request reads the cache: its
            // prompt holds what another engine generated, whose blocks it continues from.
            skip_reading_prefix_cache: !input.cache.read
                || !(caching || input.is_migrated())
                || input.sampling.prompt_logprobs_requested()
                || self.bounded(home),
            // A request whose policy writes no cache, or one admitted while the deployment
            // caches no prefixes, publishes nothing it commits.
            no_write: !entry.writes,
            // A migrated request's prompt holds what another engine generated: its blocks
            // are in the pool, published through that engine's catalogue.
            // Until the scheduler first learned the pool's catalogue, a request's blocks may
            // lie on the host tier from an engine before this one, which it outlives.
            continues: !input.generated_token_ids.is_empty() || self.lists_first(),
            // P/D: a request whose prompt a prefill replica computed imports the positions
            // its lend holds.
            import: input
                .lend
                .as_ref()
                .map(|lend| (lend.tokens as usize).min(entry.prompt.len())),
        };
        self.groups[home].held += 1;
        self.homes.insert(id, home);
        self.take(Input::Arrived(arrival));
        self.perform();
        Entering::Entered
    }

    /// The root of the keys of a request homed on group `index`: the page seed of each of the
    /// group's cache classes (the weights of every rank and the class's page layout,
    /// `Capacity::seeds`), bound to the numerics the batches compute with now
    /// ([`crate::batch::numerics::Numerics::key`]), in class order.
    ///
    /// The machine's keys cover its version and the request's salt, and its version starts
    /// over in every engine process, while the buffer pool and its host tier outlive the
    /// process: rooting the salt here is what keeps a block that other weights, another layout
    /// or other kernels computed from being found by another epoch sharing the pool's regions.
    /// Within one process a change of numerics renames every key by the machine's version
    /// (`Input::Replace`, [`Scheduler::renumber`]).
    fn key_root(&self, index: usize) -> [u8; 32] {
        let mut root = storage::key::Digest::new(b"evoserve-block-root");
        let seeds = &self.groups[index].capacity.seeds;
        root.number(seeds.len() as u64);
        for seed in seeds {
            root.bytes(&self.numerics.key(seed).0);
        }
        // A group that states no seed is still keyed by the numerics alone.
        root.bytes(&self.numerics.0.0);
        root.finish()
    }

    /// The requests a group holds at once: its slots, within the deployment's running requests.
    fn slots(&self, index: usize) -> u32 {
        let running = u32::try_from(self.config.max_running_requests).unwrap_or(u32::MAX);
        self.groups[index].capacity.slots.min(running)
    }

    /// The schedule's `reject`, lent the waiting requests: those it names end as rejected.
    fn reject_waiting(&mut self) {
        let ids: Vec<RequestId> = self.waiting.iter().copied().collect();
        let views = ids.iter().map(|id| View::new(ViewId(id.0), None)).collect();
        let inputs = self.inputs();
        self.schedule.serve(inputs);
        match self.schedule.reject(views) {
            Ok(rejected) => {
                for position in rejected {
                    let Some(&id) = ids.get(position) else {
                        continue;
                    };
                    self.waiting.retain(|waiting| *waiting != id);
                    self.cache.remove(&id);
                    let rejection = Event::Rejected {
                        kind: RejectionKind::Rejected,
                        message: REJECTED.to_owned(),
                    };
                    self.send_event(id, rejection);
                }
            }
            Err(fault) => self.schedule_failed(fault),
        }
    }
}

/// The step's decision (SD §3.4).
impl Scheduler {
    /// How long a row of the open answer may wait for the pool's placement before it is set
    /// aside: one measured step (the longest the served shapes measured), at least a
    /// millisecond.
    fn withheld_bound(&self) -> Duration {
        let micros = self
            .step_times
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .max(1_000);
        Duration::from_micros(micros)
    }

    /// When the open answer's withheld rows are due to be set aside, on the wall clock the loop
    /// waits on; `None` while no answer is open or the scheduler is paused.
    pub(super) fn withheld_due(&self) -> Option<Instant> {
        if self.paused {
            return None;
        }
        let left = self.answer_asked.map(|asked| {
            (asked + self.withheld_bound()).saturating_duration_since(self.clock.now())
        })?;
        Some(Instant::now() + left)
    }

    /// Reads the scheduler's bounds on `clock` from now on.
    pub fn set_clock(&mut self, clock: super::Clock) {
        self.clock = clock;
    }

    /// Sets aside each row of the open answer the pool has not placed one step after the
    /// answer's reservations were asked, while another row of it is placed (`Input::Defer`): the
    /// placed rows launch without waiting for a placement the pool withholds, and a row set aside
    /// launches once placed, at a later decision. An answer none of whose rows is placed, such as
    /// an answer of one row, waits for the pool. The machine sets each row aside once.
    pub(super) fn defer_withheld(&mut self) {
        if !self.serving.deciding() {
            self.answer_asked = None;
            return;
        }
        let now = self.clock.now();
        let Some(asked) = self.answer_asked else {
            self.answer_asked = Some(now);
            return;
        };
        if self.paused || now.duration_since(asked) < self.withheld_bound() {
            return;
        }
        let rows = self.serving.open_rows();
        if !rows.iter().any(|(_, placed)| *placed) {
            return;
        }
        let mut left_out = 0;
        for (request, placed) in rows {
            if !placed {
                tracing::debug!(request, "a withheld row is set aside from the open answer");
                self.take(Input::Defer { request });
                left_out += 1;
            }
        }
        self.count_left_out(left_out);
        self.perform();
        if !self.serving.deciding() {
            self.answer_asked = None;
        }
    }

    /// Stamps the answer a decision just opened with the time its reservations were asked; the
    /// bound of its withheld placements runs from it ([`Scheduler::defer_withheld`]).
    fn answer_opened(&mut self) {
        self.answer_asked = self.serving.deciding().then(|| self.clock.now());
        self.answer_asked_ns = service::span::now();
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
    pub(super) fn decide(&mut self) -> bool {
        if self.paused || self.serving.deciding() {
            return false;
        }
        self.take(Input::Tick { now: self.step });
        self.perform();
        // The rows set aside that the pool placed since launch first, as the open answer of this
        // decision; the schedule is asked once no answer waits.
        self.serving.rejoin();
        self.perform();
        if self.serving.deciding() {
            self.answer_opened();
            return false;
        }
        let (requests, groups) = self.serving.candidates();
        // A request is judged for starvation only while it is ready and a group has room.
        self.passed_over
            .retain(|request, _| !groups.is_empty() && requests.contains(&request.0));
        // The requests the scheduler preempted that wait still: one that ended meanwhile (a
        // cancellation, a drain) is forgotten.
        let waiting: HashSet<u64> = self.serving.preempted().into_iter().collect();
        self.preempted
            .retain(|request| waiting.contains(&request.0));
        let mut preempted: Vec<u64> = self.preempted.iter().map(|request| request.0).collect();
        preempted.sort_unstable();
        // The arrivals that contend for the slots, in arrival order ([`Scheduler::contended`]):
        // the answer chooses which enter, as it chooses a preempted request's readmission. A
        // drain admits nothing.
        let arrivals: Vec<u64> = if self.draining.is_none() && self.contended() {
            self.waiting.iter().map(|id| id.0).collect()
        } else {
            Vec::new()
        };
        if (requests.is_empty() && preempted.is_empty() && arrivals.is_empty()) || groups.is_empty()
        {
            return false;
        }
        let reached = |serving: &evoserve_core::serving::Serving, id: u64| {
            serving
                .view(id)
                .map(|view| view.computed.saturating_add(view.in_flight))
        };
        let before: Vec<(u64, Option<usize>)> = requests
            .iter()
            .map(|&id| (id, reached(&self.serving, id)))
            .collect();

        let inputs = self.inputs();
        self.schedule.serve(inputs);
        let budget = self.step_budget();
        // A pick of a request with images holds its blocks whole (`images::hold_whole`).
        let reaches = self.reaches(&requests);
        let tokens = budget.tokens;
        let homes: HashMap<u64, u32> = requests
            .iter()
            .map(|&id| {
                let home = self.homes.get(&RequestId(id)).copied().unwrap_or(0);
                (id, u32::try_from(home).unwrap_or(u32::MAX))
            })
            .collect();
        let frees: HashMap<u32, u32> = groups
            .iter()
            .map(|&group| (group, self.room_positions(group as usize)))
            .collect();
        // A request whose positions are being copied to another group is lent to no decision
        // until the copy ends.
        let moving: std::collections::HashSet<u64> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.moving)
            .map(|(id, _)| id.0)
            .collect();
        let preempted: Vec<u64> = preempted
            .into_iter()
            .filter(|id| !moving.contains(id))
            .collect();

        let schedule = &mut self.schedule;
        let mut fault = None;
        let mut moves: Vec<(u64, u32)> = Vec::new();
        // The preempted requests the answer names, in the order it names them.
        let mut admitted: Vec<RequestId> = Vec::new();
        // The arrivals the answer names, in the order it names them, each with the index of the
        // group it names it on.
        let mut entering: Vec<(RequestId, usize)> = Vec::new();
        let started = Instant::now();
        let (first_batch, called) = (self.next_batch, service::span::now());
        // The machine lends a decision only while no earlier answer waits.
        let mut asked = false;
        self.serving.decide(|requests, groups| {
            asked = true;
            let requests: Vec<_> = split(requests)
                .into_iter()
                .filter(|(_, id)| !moving.contains(id))
                .collect();
            let groups = split(groups);
            let number = |group: u32| groups.iter().position(|(_, id)| *id == group);
            // The ready requests at their positions, then the preempted ones and the contending
            // arrivals after them, holding no group: each waits to be admitted (again), and the
            // schedule names it as it names any waiting request.
            let ready = requests.len();
            let views: Vec<View> = requests
                .iter()
                .map(|(_, id)| View::new(ViewId(*id), homes.get(id).and_then(|home| number(*home))))
                .chain(preempted.iter().map(|&id| View::new(ViewId(id), None)))
                .chain(arrivals.iter().map(|&id| View::new(ViewId(id), None)))
                .collect();
            let lent: Vec<Group> = groups
                .iter()
                .enumerate()
                .map(|(position, (_, id))| {
                    let running = requests
                        .iter()
                        .filter(|(_, request)| homes.get(request) == Some(id))
                        .map(|(_, request)| View::new(ViewId(*request), Some(position)))
                        .collect();
                    Group::new(position, frees.get(id).copied().unwrap_or(0), running)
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
                                    admitted.push(RequestId(id));
                                } else if let Some(&id) = arrivals.get(position - preempted.len())
                                    && let Some(&(_, home)) = groups.get(group)
                                {
                                    entering.push((RequestId(id), home as usize));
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
                    let ids: Vec<u64> = requests.iter().map(|(_, id)| *id).collect();
                    let answered = super::images::hold_whole(answered, &ids, &reaches, tokens);
                    answer(requests, groups, answered)
                }
                Err(error) => {
                    fault = Some(error);
                    Vec::new()
                }
            }
        });
        self.ledger.add(super::cost::Operation::Decide, 1, started);
        let answered = service::span::now();
        // The machine refuses an answer outside the interface whole, as the schedule's fault
        // (`Output::Fault`, counted when performed): the admissions it named are refused with it.
        let refusals = self.stats.schedule_refusals;
        let accepted = fault.is_none();
        match fault {
            Some(fault) => self.schedule_failed(fault),
            None => self.schedule.decided(),
        }
        self.perform();
        self.answer_opened();
        super::spans::scheduled(first_batch..self.next_batch, called, answered);
        if accepted && self.stats.schedule_refusals == refusals {
            self.readmit(admitted);
            self.enter_named(entering);
        }

        // A request the decision reserved positions for (or admitted) made progress; one it
        // passed over keeps the instant since which every decision has.
        let now = Instant::now();
        for (id, reached_before) in before {
            if reached(&self.serving, id) != reached_before {
                self.passed_over.remove(&RequestId(id));
            } else {
                self.passed_over.entry(RequestId(id)).or_insert(now);
            }
        }
        self.judge_starvation(now);
        for (request, group) in moves {
            if self
                .cache
                .get(&RequestId(request))
                .is_some_and(|entry| !entry.moving && entry.lent.is_none())
            {
                self.take(Input::MoveGroup { request, group });
                self.perform();
            }
        }
        asked
    }

    /// The starvation bound (`starvation_timeout`): a ready request every decision has passed
    /// over, while a group had room, for longer than the bound is the serving schedule's fault
    /// (`Fault::Stalled`): a schedule on trial rolls back, and a committed one is unregistered, so
    /// that the schedule it covered (the built-in `arrival`) decides from the next step. Every
    /// request's clock starts over under it.
    fn judge_starvation(&mut self, now: Instant) {
        let timeout = self.config.starvation_timeout;
        let starved = self
            .passed_over
            .iter()
            .filter(|(_, since)| now.saturating_duration_since(**since) > timeout)
            .map(|(id, _)| *id)
            .min_by_key(|id| id.0);
        if let Some(id) = starved {
            self.passed_over.clear();
            self.schedule_failed(Fault::Stalled(id));
        }
    }

    /// The positions group `index`'s device memory still holds for a request's first context:
    /// the bytes its arena does not hold, in blocks of the class, at the class's positions.
    fn free_positions(&self, index: usize) -> u32 {
        let Some(group) = self.groups.get(index) else {
            return 0;
        };
        let Some((class, positions, bytes)) = self.first_class() else {
            return u32::MAX;
        };
        let Some(&arena) = group.regions(class).first() else {
            return u32::MAX;
        };
        let (held, size) = self.allocator.usage(self.arena(arena));
        let blocks = size.saturating_sub(held) / bytes.max(1);
        u32::try_from(blocks.saturating_mul(u64::from(positions))).unwrap_or(u32::MAX)
    }

    /// The positions a request can take on group `index`: those its device memory still holds
    /// ([`Scheduler::free_positions`]) and those of the published blocks no running request of
    /// the group holds ([`Scheduler::unheld_positions`]). A shortage gives such a block up before
    /// any request gives way ([`Scheduler::relieve`]), so a cache full of blocks no request reads
    /// still has room for the next request. What `pick` is lent as each group's free positions.
    fn room_positions(&self, index: usize) -> u32 {
        let unheld = u32::try_from(self.unheld_positions(index)).unwrap_or(u32::MAX);
        self.free_positions(index).saturating_add(unheld)
    }

    /// The first appended context class: its number, its positions per block and its bytes per
    /// block.
    fn first_class(&self) -> Option<(u8, u32, u64)> {
        self.contexts.iter().find_map(|&class| {
            let shape = self.layout_classes.get(usize::from(class))?;
            match shape.context? {
                runtime::Context::Appended { positions } => {
                    let bytes = shape.pages.iter().map(|(bytes, _)| *bytes).sum();
                    Some((class, positions, bytes))
                }
                runtime::Context::Overwritten => None,
            }
        })
    }
}

/// What became of a waiting request offered to the machine ([`Scheduler::enter`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entering {
    /// It reached the machine on its home.
    Entered,
    /// It left the queue without reaching the machine: rejected, or no longer held.
    Ended,
    /// It waits: no group it may call home has a slot (or the room) for it now, or the first
    /// listing of the pool's catalogue is still owed.
    Waits,
}

/// The isolation key a request's blocks are named under (`Arrival::salt`): `root`, what the
/// bytes of its blocks follow from besides its tokens ([`Scheduler::key_root`]), then its
/// client's cache isolation key and the weight adapter it computes under. Every key the machine
/// names covers it, so a block computed by other weights, in another page layout or by other
/// kernels is never found, nor one of another tenant or another adapter.
fn salt(root: &[u8; 32], input: &proto::request::GenerationRequest) -> Vec<u8> {
    let mut salt = Vec::with_capacity(root.len() + 18);
    salt.extend_from_slice(root);
    if let Some(key) = input.cache.isolation_key {
        salt.push(1);
        salt.extend_from_slice(&key.to_le_bytes());
    }
    if input.adapter != 0 {
        salt.push(2);
        salt.extend_from_slice(&input.adapter.to_le_bytes());
    }
    salt
}

/// The serving schedule's fault for a value the serving machine refused, stated as the
/// router states the same value of a request it routes.
fn illegal(fault: &evoserve_core::fault::Fault) -> Fault {
    match fault {
        evoserve_core::fault::Fault::BeyondPending {
            request,
            tokens,
            pending,
        } => Fault::Illegal(format!(
            "{tokens} tokens of request {request}, which has {pending} pending"
        )),
        other => Fault::Illegal(format!("{other:?}")),
    }
}

/// The candidates a decision lent, each with its pick.
#[expect(
    clippy::disallowed_methods,
    reason = "the base lends the machine's candidates to the schedule package as views at their \
              positions, and maps the package's positions back to the picks"
)]
fn split<T>(candidates: evoserve_core::decision::Candidates<'_, T>) -> Vec<(Pick<'_, T>, T)> {
    candidates.split()
}

/// The schedule's answer by positions, as the machine's answer of picks: a position answered twice
/// or of no candidate is left out (the stub refuses both before they get here).
fn answer<'s>(
    requests: Vec<(Pick<'s, u64>, u64)>,
    groups: Vec<(Pick<'s, u32>, u32)>,
    answered: Vec<(usize, Vec<(usize, NonZeroU32)>)>,
) -> Answer<'s> {
    let mut requests: Vec<Option<Pick<'s, u64>>> =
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

/// The machine's outputs as effects.
impl Scheduler {
    /// Performs every output the machine queued, feeding back what answers at once (the model's
    /// `next`); the step's `Grow`s leave together, stamped per group; the tokens committed are
    /// sent at the end.
    pub(super) fn perform(&mut self) {
        let mut grows = Vec::new();
        while let Some(output) = self.serving.next() {
            match output {
                Output::Admit(admit) => {
                    let id = RequestId(admit.request());
                    self.admitted(id);
                }
                Output::Next(next) => self.ask(next),
                Output::Grow(grow) => grows.push(grow),
                Output::Launch(launch) => self.launch(launch),
                Output::Publish(publish) => self.publish(publish),
                Output::Map(map) => self.map(&map),
                Output::Release(release) => self.release(&release),
                Output::Reclaim(reclaim) => self.reclaimed(&reclaim),
                Output::Emit(emit) => {
                    let id = RequestId(emit.request());
                    match emit.into_event() {
                        Emitted::Tokens(tokens) => {
                            self.count_committed(id, tokens.len());
                            if let Some(entry) = self.cache.get_mut(&id) {
                                entry.generated.extend_from_slice(&tokens);
                                entry.unsent.extend(tokens);
                            }
                        }
                        Emitted::End(end) => self.end(id, end),
                    }
                }
                Output::Forget(forget) => self.forget(&forget),
                Output::Migrate(migrate) => self.migrate(migrate),
                Output::Load(load) => self.load(load),
                Output::List(list) => {
                    self.pair.submit(runtime::Request::List);
                    self.listing.push_back(list);
                }
                Output::Lend(lend) => self.lend(lend),
                Output::Import(import) => self.import(import),
                Output::Store(store) => self.store(store),
                Output::Prefetch(_) => self.unasked("prefetch host-tier blocks", 0),
                Output::Fault(fault) => self.schedule_failed(illegal(&fault)),
            }
        }
        self.grow(grows);
        self.offer_blocks();
        if std::mem::take(&mut self.block_events) {
            self.close_block_event(&BlockEvent::Flush);
        }
        let unsent: Vec<RequestId> = self
            .cache
            .iter()
            .filter(|(_, entry)| !entry.unsent.is_empty())
            .map(|(id, _)| *id)
            .collect();
        for id in unsent {
            self.send_tokens(id);
        }
        self.respond_to_drain();
    }

    /// `Admit`: the request's admission is recorded; its owner was attached as it arrived
    /// ([`Scheduler::admit`]).
    fn admitted(&mut self, id: RequestId) {
        let now = Instant::now();
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        entry.admitted = Some(now);
        super::spans::admission_ends(entry);
        self.count_admitted(id, now);
    }

    /// `Next`: the model's answer over the request's view, the function interned in the function
    /// table; held while the consumer's window lacks room for the events of the steps in flight
    /// and the next one ([`Entry::has_room`]).
    fn ask(&mut self, next: evoserve_core::serving::Next) {
        let id = RequestId(next.request());
        let view = next.view();
        let forward = self.forward(id, view);

        let Some(entry) = self.cache.get_mut(&id) else {
            self.take(next.answer(forward));
            return;
        };
        if !entry.scheduled {
            entry.scheduled = true;
            let event = Event::Scheduled {
                queued_at: super::types::unix_secs(entry.arrival),
                scheduled_at: super::types::unix_secs(entry.admitted.unwrap_or(entry.arrival)),
                cached_tokens: entry.cached as usize,
            };
            self.send_event(id, event);
            self.count_recomputed(id);
        }
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        entry.function = forward.map(|(function, _)| function);
        if self.hands_off(id, view) {
            return;
        }
        if self.holds(id, view, forward) {
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.held = Some((next, forward));
            }
            return;
        }
        self.take(next.answer(forward));

        // A model that states no next step of a request with nothing in flight ends it: nothing
        // would ask it again.
        if forward.is_none() && view.in_flight == 0 {
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.cancelled = Some(FinishReason::Stop);
            }
            self.take(Input::Cancelled { request: id.0 });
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
        view: evoserve_core::serving::RequestView,
        forward: Option<(u32, u32)>,
    ) -> bool {
        let Some(entry) = self.cache.get(&id) else {
            return false;
        };
        // A request whose positions are being copied to another group forms no step until the
        // copy ends; one a shortage named to give way forms none until it is preempted.
        if entry.moving || entry.pins > 0 || self.yielding.contains(&id) {
            return true;
        }
        if let Some(holds) = self.media_holds(id, view) {
            return holds;
        }
        let issued = view.computed.saturating_add(view.in_flight);
        // A request that transfers forms no step past the chunk that ends its prompt: it lends
        // once the steps in flight end ([`Scheduler::hands_off`]).
        if entry.input.transfer && !entry.keeps && !entry.warm_up && issued >= view.prompt {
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
        let several = entry
            .input
            .sampling
            .bad_words_ids
            .iter()
            .any(|word| word.len() > 1);
        // Each step in flight commits at least one token: a prompt chunk that ends the prompt
        // one, a decode one, a verification of `1 + drafts` positions one or more.
        let width = 1 + self.config.draft_tokens;
        let committing = if view.computed >= view.prompt {
            view.in_flight.div_ceil(width)
        } else {
            1 + (issued - view.prompt).div_ceil(width)
        };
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
        view: evoserve_core::serving::RequestView,
    ) -> Option<(u32, u32)> {
        if let Some(answer) = self.media_forward(id, view) {
            return answer;
        }
        let issued = view.computed.saturating_add(view.in_flight);
        let drafts = u32::try_from(self.config.draft_tokens).unwrap_or(u32::MAX);
        let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let waiting = Waiting {
            prompt: count(view.prompt),
            generated: count(view.generated),
            computed: count(view.computed),
            in_flight: count(view.in_flight),
            uncomputed: if issued < view.prompt {
                count(view.prompt - issued)
            } else {
                1 + drafts
            },
            media: None,
        };
        let asked = match self.schedule.next(waiting) {
            Some(Ok(forward)) => Some(forward),
            Some(Err(fault)) => {
                self.schedule_failed(fault);
                None
            }
            None => None,
        };
        let home = self.homes.get(&id).copied().unwrap_or(0);
        // A request that resumed (a handoff's import, or a continuation whose admission found
        // its blocks) with every position but its last sampled token computed, and that has made
        // no call here, feeds that token to a decode as the engine that sampled it would have:
        // the same numerical path, not a one-token ingest of the prompt kernels, whose other
        // rounding changes every later token's logits. A speculating group still ingests it:
        // the call that ends a prompt proposes the drafts its first verification reads.
        let resumed = drafts == 0
            && view.in_flight == 0
            && view.computed.saturating_add(1) == view.prompt
            && self
                .cache
                .get(&id)
                .is_some_and(|entry| !entry.input.generated_token_ids.is_empty() && !entry.seen);
        let capacity = &self.groups.get(home)?.capacity;
        // The group's batch function of a step of the request now: its ingest function while
        // prompt positions are left, then its verification when the deployment drafts, else
        // its progress function.
        let step = || {
            if resumed {
                capacity.progress_function()
            } else if issued < view.prompt {
                capacity.ingest_function()
            } else if drafts > 0 {
                capacity
                    .verify_function()
                    .or_else(|| capacity.progress_function())
            } else {
                capacity.progress_function()
            }
        };
        let named = match asked {
            // A model names the function of its step (`forward` for a causal model's every
            // step); the group runs it as the batch function of that step, unless the name is
            // one of the group's own batch functions.
            Some(Some(forward)) => {
                let named = forward.function();
                let function = if resumed {
                    step()?
                } else if capacity.is_ingest(named) || capacity.is_progress(named) {
                    named
                } else {
                    step()?
                };
                let positions = if resumed { 1 } else { forward.positions() };
                Some((function.to_owned(), positions))
            }
            Some(None) => return None,
            None if issued < view.prompt => Some((step()?.to_owned(), count(view.prompt - issued))),
            None => {
                let verifies = drafts > 0 && capacity.verify_function().is_some();
                Some((step()?.to_owned(), if verifies { 1 + drafts } else { 1 }))
            }
        };
        named
            .map(|named| self.fit_images(id, view, named))
            .map(|(function, positions)| (self.function_number(&function), positions))
    }

    /// The number of `function` in the function table, interned the first time it is named.
    pub(super) fn function_number(&mut self, function: &str) -> u32 {
        let index = match self.functions.iter().position(|known| known == function) {
            Some(index) => index,
            None => {
                self.functions.push(function.to_owned());
                self.functions.len() - 1
            }
        };
        u32::try_from(index).unwrap_or(u32::MAX)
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
        let placed = std::mem::take(&mut self.deferred_places);

        let held: Vec<RequestId> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.held.is_some())
            .map(|(id, _)| *id)
            .collect();
        for id in held {
            let Some((next, _)) = self.cache.get_mut(&id).and_then(|entry| entry.held.take())
            else {
                continue;
            };
            let view = self.serving.view(id.0).unwrap_or(next.view());
            let forward = self.forward(id, view);
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.function = forward.map(|(function, _)| function);
                entry.held = Some((next, forward));
            }
        }

        self.take(Input::Invalidate);
        for grow in placed {
            self.take(grow.placed());
        }
        self.perform();
    }

    /// Answers the question held about request `id` once it no longer waits
    /// ([`Scheduler::holds`]), over the request's facts as the machine states them now.
    pub(super) fn release_held(&mut self, id: RequestId) {
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let Some((next, forward)) = entry.held.take() else {
            return;
        };
        let view = self.serving.view(id.0).unwrap_or(next.view());
        if self.hands_off(id, view) {
            self.perform();
            return;
        }
        if self.holds(id, view, forward) {
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.held = Some((next, forward));
            }
            return;
        }
        self.take(next.answer(forward));
        self.perform();
    }

    /// Whether request `id` transfers (P/D's prefill side): it was submitted to transfer, its
    /// prompt is computed and a token sampled after it, and the pool did not refuse its lend.
    fn transfers(&self, id: RequestId, view: evoserve_core::serving::RequestView) -> bool {
        self.cache.get(&id).is_some_and(|entry| {
            entry.input.transfer
                && !entry.keeps
                && !entry.warm_up
                && view.generated > 0
                && view.computed >= view.prompt
        })
    }

    /// Lends request `id`'s committed positions to the replica that continues it once it
    /// transfers with nothing in flight ([`Input::Lend`]): its open question is answered by
    /// nothing. Returns whether it did.
    fn hands_off(&mut self, id: RequestId, view: evoserve_core::serving::RequestView) -> bool {
        if view.in_flight > 0 || !self.transfers(id, view) {
            return false;
        }
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.held = None;
        }
        self.take(Input::Lend { request: id.0 });
        true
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
            let id = RequestId(grow.request());
            let function = self.cache.get(&id).and_then(|entry| entry.function);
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
            let id = RequestId(grow.request());
            let index = grow.group() as usize;
            let Some((owner, group)) = self.cache.get(&id).and_then(|entry| entry.owner) else {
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
                    let class = *self.contexts.get(context)?;
                    Some((class, u32::try_from(through).unwrap_or(u32::MAX)))
                })
                .collect();
            // Every overwritten context holds its live page from the request's first step, and
            // the checkpoint the step writes.
            for &class in &self.overwritten {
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
            self.growing.insert(owner, grow);
            self.grow_asked.insert(owner, service::span::now());
        }
        for (group, stamp, items) in steps {
            self.pair.submit_grows(group, stamp, items);
        }
    }

    /// The pool answered the reservation of `owner`: its request's `grow` stage ends.
    fn grown(&mut self, owner: OwnerId) {
        let Some(asked) = self.grow_asked.remove(&owner) else {
            return;
        };
        let trace = self
            .growing
            .get(&owner)
            .and_then(|grow| self.cache.get(&RequestId(grow.request())))
            .map_or(0, |entry| entry.input.trace);
        super::spans::grown(trace, asked);
    }

    /// Asks again, each alone, the items of a `Grow` of several items the pool refused whole,
    /// those whose step still waits for them: the pool refused the request for one item's sake,
    /// and each item is placed, short or refused on its own.
    fn grow_alone(&mut self, group: GroupId, stamp: u64, items: &[GrowItem]) {
        for item in items {
            if self.growing.contains_key(&item.0) {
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

        let key = launch.step() << 16 | (index as u64 & 0xffff);
        let mut submitted = 0;
        let now = Instant::now();
        for (function, mut positions) in parts {
            let name = self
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
                let id = BatchId(self.next_batch);
                match self.batch_of(id, group, &name, &part) {
                    Ok(batch) => break Some(batch),
                    Err(bad) => {
                        let position = positions.remove(bad.min(positions.len() - 1));
                        tracing::error!(
                            request = rows[position].request,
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
            super::spans::placed(batch.id.0, self.answer_asked_ns, forming);
            super::spans::formed(&batch, forming, &self.cache);
            self.next_batch += 1;
            self.batches.insert(batch.id, (key, positions));
            // The batch takes the group's next sequence now, whether it is submitted at once or
            // waits for a place in the group's queue: the batches reach the executor in this
            // order, so the stamp of a `Grow` the step's batches write counts it.
            self.groups[index].submitted += 1;
            self.count_submitted(&batch, now);
            self.queued_at.insert(batch.id.0, service::span::now());
            self.groups[index].queued.push_back(batch);
            submitted += 1;
        }

        // The launch is kept before its batches leave the queue: a batch's rows are stated again
        // from its launched rows as it leaves (`Scheduler::restate`).
        let launched = Launched {
            launch,
            outcomes,
            parts: submitted,
        };
        if submitted == 0 {
            self.finish_launch(launched, None);
        } else {
            self.launched.insert(key, launched);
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
        let Some(function) = self.groups[index].capacity.functions.keys().next().cloned() else {
            return;
        };
        let function: std::borrow::Cow<'static, str> = function.into();
        let batch = Batch {
            id: BatchId(self.next_batch),
            group,
            function: function.clone(),
            // Stamped as every batch is (`Scheduler::seal`): the worker runs it under the
            // generation it serves, and starts what the copy budget admits.
            kernels: self.generations.kernels(),
            schedule: self.generations.schedule(),
            revision: self.budget.revision,
            copy_budget: self.budget.copy_budget,
            shape: crate::batch::Shape {
                function,
                mode: crate::batch::StepMode::default(),
                rows: 0,
                tokens: 0,
                extent: crate::batch::Extent::None,
            },
            requests: Vec::new(),
            columns: crate::batch::Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        };
        self.next_batch += 1;
        self.groups[index].submitted += 1;
        self.queued_at.insert(batch.id.0, service::span::now());
        // If the front queued batch is waiting on a pin or clone copy, place the empty carrier
        // ahead of it so the copy it waits on is not deadlocked behind it.
        let front_waits = self.groups[index].queued.front().is_some_and(|queued| {
            queued
                .requests
                .iter()
                .any(|id| self.cache.get(id).is_some_and(|entry| entry.unanswered > 0))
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
        loop {
            let Some(group) = self.groups.get_mut(index) else {
                return;
            };
            let depth = u32::try_from(group.config.queue_depth.max(1)).unwrap_or(u32::MAX);
            if group.in_flight >= depth {
                return;
            }
            // A batch reads its rows' earlier positions through the executor's tables. A row
            // whose request waits for a pin's or a clone's answer would read a position the
            // answer has not entered yet. The group's batches wait in order until the answer is
            // read ([`Scheduler::responded`]).
            let waits = group.queued.front().is_some_and(|batch| {
                batch
                    .requests
                    .iter()
                    .any(|id| self.cache.get(id).is_some_and(|entry| entry.unanswered > 0))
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
            self.pending_carriers.remove(&batch.group);
            if let Some(formed) = self.queued_at.remove(&batch.id.0) {
                super::spans::submitted(batch.id.0, formed);
            }

            // The releases stated so far reach the workers' tables before the batch, and a row
            // that continues from the device is stated where the machine expects it now: a
            // landing while the batch waited may have taken its request's later steps back and
            // released the blocks past them (`Scheduler::restate`).
            self.pair.flush(self.executor.as_ref());
            if let Some((key, positions)) = self.batches.get(&batch.id)
                && let Some(launched) = self.launched.get(key)
            {
                let step = launched.launch.step();
                let rows: Vec<LaunchRow> = positions
                    .iter()
                    .filter_map(|&position| launched.launch.rows().get(position).cloned())
                    .collect();
                self.restate(&mut batch, step, &rows);
            }
            self.executor.submit(batch);
        }
    }

    /// The end of a launched step: every row's outcome, a row with none failed.
    fn finish_launch(&mut self, launched: Launched, batch: Option<u64>) {
        let requests: Vec<RequestId> = launched
            .launch
            .rows()
            .iter()
            .map(|row| RequestId(row.request))
            .collect();
        let outcomes: Vec<RowOutcome> = launched
            .outcomes
            .into_iter()
            .map(|outcome| outcome.unwrap_or(RowOutcome::Failed))
            .collect();
        // The prompt chunks that computed and sampled nothing: each through the end of the
        // positions it staged.
        let chunks: Vec<(RequestId, usize)> = launched
            .launch
            .rows()
            .iter()
            .zip(&outcomes)
            .filter_map(|(row, outcome)| match (row.staged, outcome) {
                (Some((_, to)), RowOutcome::Done { tokens, .. }) if tokens.is_empty() => {
                    Some((RequestId(row.request), to))
                }
                _ => None,
            })
            .collect();
        let taking = service::span::now();
        self.take(launched.launch.finished(outcomes));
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
                .view(id.0)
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
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.scores.clear();
            }
            self.release_held(id);
        }
    }

    /// `Publish`: a `Commit` of each block under its key, the block's identity learned once every
    /// commit is answered.
    fn publish(&mut self, publish: Publish) {
        let id = RequestId(publish.request());
        let owner = self
            .cache
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner);
        let Some(owner) = owner else {
            self.take(publish.learned(Vec::new()));
            return;
        };
        // A tail holds the request's positions past its last full block; it stays the request's
        // own cell, so it names no checkpoint, no shared cell of the request and no offer.
        let tail = publish.tokens();
        let tokens = u16::try_from(tail.unwrap_or(self.block_size)).unwrap_or(u16::MAX);
        let snapshots = self.cells(publish.blocks().iter().map(|(c, k, _)| (*c, *k)));
        if tail.is_none()
            && let Some(entry) = self.cache.get_mut(&id)
        {
            for place in snapshots {
                entry.checkpoints.remove(&place);
            }
            entry.shared.extend(
                publish
                    .blocks()
                    .iter()
                    .map(|(context, index, key)| ((*context, *index), Key(key.digest.0))),
            );
        }
        if tail.is_none()
            && self.block_events_observed()
            && let Some(first) = self.first_appended()
        {
            self.offers.extend(
                publish
                    .blocks()
                    .iter()
                    .filter(|(context, ..)| *context == first)
                    .map(|(context, index, key)| (id, *context, *index, Key(key.digest.0))),
            );
        }
        let mut blocks = Vec::new();
        for (context, index, key) in publish.blocks() {
            let Some(&class) = self.contexts.get(*context) else {
                continue;
            };
            let at = self.position(class, *index);
            let key = Key(key.digest.0);
            blocks.push((owner, class, at, key, None));
            self.pair.submit(runtime::Request::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after: Vec::new(),
            });
        }
        if blocks.is_empty() {
            self.take(publish.learned(Vec::new()));
            return;
        }
        self.publishing.push(Publishing { publish, blocks });
    }

    /// The pool's answer to a block's `Commit`: `Committed` and `Duplicate` publish it under its
    /// key, anything else does not. A `Publish` whose commits are all answered learns the
    /// identities of its blocks, up to the first not published.
    fn committed(&mut self, request: &runtime::Request, completion: &Completion) {
        let runtime::Request::Commit {
            owner,
            class,
            at,
            key,
            ..
        } = request
        else {
            return;
        };
        let published = matches!(completion, Completion::Committed | Completion::Duplicate);
        let identity = published.then(|| self.blocks.identity(*key, *class));
        // Every page a commit names was placed by the step's `Grow` (a checkpoint as the reach
        // of its overwritten class), so a refusal is no lack of a page: the machine took the
        // block as published, and the request cannot run on a block the pool did not take. It
        // ends with the refusal's cause; its `Publish` learns the block unpublished.
        if let Completion::Refused { cause } = completion
            && let Some(id) = self.request_of(*owner)
        {
            self.refuse(
                id,
                format!(
                    "the buffer pool refused the commit of the block at position {at} of class \
                     {class}: {cause:?}"
                ),
            );
            self.perform();
        }
        // The block's event: stored on the device, or its publication ended unstored. A
        // duplicate is the block another commit stored.
        if self.block_events_observed()
            && self
                .first_appended()
                .and_then(|context| self.contexts.get(context))
                == Some(class)
        {
            match completion {
                Completion::Committed => self.block_event(BlockEvent::Changed {
                    key: key.0,
                    tiers: DEVICE,
                }),
                Completion::Duplicate => {}
                _ => self.block_event(BlockEvent::Settled { key: key.0 }),
            }
        }
        // A move's commit of a copied block.
        if let Some(moving) = self.moving.get_mut(owner)
            && let Some(commit) = moving
                .commits
                .iter_mut()
                .find(|commit| commit.0 == *class && commit.1 == *at && commit.3.is_none())
        {
            commit.3 = Some(identity);
            if moving.commits.iter().all(|commit| commit.3.is_some()) {
                self.moved(*owner);
            }
            self.pin_committed();
            return;
        }
        let Some(position) = self.publishing.iter().position(|waiting| {
            waiting.blocks.iter().any(|block| {
                block.0 == *owner && block.1 == *class && block.2 == *at && block.4.is_none()
            })
        }) else {
            return;
        };
        let waiting = &mut self.publishing[position];
        if let Some(block) = waiting.blocks.iter_mut().find(|block| {
            block.0 == *owner && block.1 == *class && block.2 == *at && block.4.is_none()
        }) {
            block.4 = Some(identity);
        }
        // The maps that waited for this block's commit are pinned now; every `Publish` whose
        // commits are all answered learns its blocks' identities; then a migration that waited
        // for its owner's commits leaves.
        self.pin_committed();
        while let Some(position) = self
            .publishing
            .iter()
            .position(|waiting| waiting.blocks.iter().all(|block| block.4.is_some()))
        {
            let waiting = self.publishing.remove(position);
            let ids: Vec<usize> = waiting
                .blocks
                .iter()
                .map_while(|block| block.4.flatten())
                .collect();
            // The blocks published, with their identities, which the host tier's write policy
            // offers once the machine knows them; a tail is never stored.
            let request = RequestId(waiting.publish.request());
            let offered: Vec<(usize, usize, Key, usize)> = match waiting.publish.tokens() {
                Some(_) => Vec::new(),
                None => waiting
                    .publish
                    .blocks()
                    .iter()
                    .zip(&ids)
                    .map(|((context, index, key), id)| (*context, *index, Key(key.digest.0), *id))
                    .collect(),
            };
            self.take(waiting.publish.learned(ids));
            self.perform();
            self.offer(request, offered);
        }
        // The terminals that waited for these commits leave once the machine knows the blocks'
        // identities: a shrinking drain answered then reclaims every block it published.
        self.send_migrations();
    }

    /// `Map`: the cached prefix an admission (or a resumption) continues from: a `Pin` of each
    /// run of consecutive shared blocks of a context. A map whose overwritten contexts continue a
    /// cached prefix restores the checkpoint the prefix ends at before the request's first row.
    /// A commit maps nothing: a block it fills whose key the group holds stays the request's
    /// own, so no commit gives up pages the request reads for a block the pool may no longer
    /// hold.
    fn map(&mut self, map: &Map) {
        let id = RequestId(map.request());
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let Some((owner, _)) = entry.owner else {
            return;
        };
        if map.prefix() > 0 {
            if entry.cached == 0 {
                entry.cached = u32::try_from(map.prefix()).unwrap_or(u32::MAX);
                self.stats.prefix_cache_stats.base.hits = self
                    .stats
                    .prefix_cache_stats
                    .base
                    .hits
                    .saturating_add(map.prefix() as u64);
            }
            // The overwritten contexts continue from the checkpoint the prefix ends at: the
            // state table's column `prefix / block` ([`Scheduler::position`]).
            if !map.live().is_empty() && self.block_size > 0 {
                let checkpoint = map.prefix() / self.block_size;
                entry.restore = (checkpoint > 0)
                    .then(|| u32::try_from(checkpoint).ok())
                    .flatten();
            }
        }

        let mut runs: Vec<(u8, u32, Vec<Key>)> = Vec::new();
        let mut blocks: Vec<(usize, usize, Key)> = map
            .blocks()
            .iter()
            .map(|(context, index, key)| (*context, *index, Key(key.0)))
            .collect();
        blocks.sort_by_key(|(context, index, _)| (*context, *index));
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.shared.extend(
                blocks
                    .iter()
                    .map(|(context, index, key)| ((*context, *index), *key)),
            );
        }
        // An admission's blocks its loads already put in the owner's pages are not pinned
        // again.
        let loaded = match self.cache.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.loaded),
            None => Vec::new(),
        };
        // A block a load put in the owner's pages that the map does not reach (a block of the
        // prefix before it left the device while the load waited, so the prefix ends short of
        // it) is a position the request computes and writes: the owner gives the loaded block
        // back, which stays cached under its key, before its first step grows over that
        // position, so the step's `Grow` places a page of its own there and no write lands in
        // the loaded block (A4).
        let mapped: Vec<(u8, u32)> = blocks
            .iter()
            .filter_map(|(context, index, _)| {
                let class = *self.contexts.get(*context)?;
                Some((class, self.position(class, *index)))
            })
            .collect();
        for &(class, at) in loaded.iter().filter(|block| !mapped.contains(block)) {
            self.pair.submit(runtime::Request::Release {
                owner,
                class,
                at,
                count: 1,
                after: Vec::new(),
            });
        }
        for (context, index, key) in blocks {
            let Some(&class) = self.contexts.get(context) else {
                continue;
            };
            let at = self.position(class, index);
            if loaded.contains(&(class, at)) {
                continue;
            }
            match runs.last_mut() {
                Some((last, start, keys))
                    if *last == class
                        && u32::try_from(keys.len())
                            .ok()
                            .and_then(|len| start.checked_add(len))
                            == Some(at) =>
                {
                    keys.push(key);
                }
                _ => runs.push((class, at, vec![key])),
            }
        }
        // Each tail the admission continues from is cloned into the owner's own pages at the
        // block where its prefix ends: the request writes its next positions into the copy.
        let clones = map.cloned().iter().filter_map(|(context, index, key)| {
            let class = *self.contexts.get(*context)?;
            Some((class, self.position(class, *index), vec![Key(key.0)], true))
        });
        let runs: Vec<(u8, u32, Vec<Key>, bool)> = runs
            .into_iter()
            .map(|(class, at, keys)| (class, at, keys, false))
            .chain(clones)
            .collect();
        for (class, at, keys, clone) in runs {
            let run = Pinning {
                request: id,
                owner,
                class,
                at,
                keys,
                clone,
            };
            // A block the machine took as published may still be committing at the pool (its
            // `Commit` waits for the batches that write it): a pin of its key would find no
            // block there. Such a run waits for those commits, and its request forms no step
            // meanwhile ([`Scheduler::holds`]).
            if run.keys.iter().any(|key| self.committing(key)) {
                if let Some(entry) = self.cache.get_mut(&id) {
                    entry.pins += 1;
                }
                self.pinning.push(run);
            } else {
                self.pin(run);
            }
        }
    }

    /// Submits `run`'s pin. The request's batches formed meanwhile reach the executor only once
    /// the pin's answer is read ([`Entry::unanswered`]).
    fn pin(&mut self, run: Pinning) {
        let Pinning {
            request,
            owner,
            class,
            at,
            keys,
            clone,
        } = run;
        // A clone's copy fills the owner's pages at `at` before the request grows past them:
        // the pool grows no position a copy writes, so the request forms no step until the
        // copy's `Finish` is answered ([`Scheduler::holds`], [`Scheduler::copied`]).
        if clone {
            for key in keys {
                self.pair.submit(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                });
                // Its `Finish` enters the filled pages in the executor's tables when its answer
                // is read, as a pin's answer does: the request's batches wait for it.
                if let Some(entry) = self.cache.get_mut(&request) {
                    entry.pins += 1;
                    entry.unanswered += 1;
                }
            }
            return;
        }
        self.pair.submit(runtime::Request::Pin {
            owner,
            class,
            at,
            keys,
        });
        if let Some(entry) = self.cache.get_mut(&request) {
            entry.unanswered += 1;
            // An admission's map holds the request until its answer, so that a map the pool
            // answers short finds it with no step formed ([`Scheduler::map_settled`]).
            entry.pins += 1;
            self.mapping_pins.insert((owner, class, at));
        }
    }

    /// The pool answered the pin of `owner`'s run at `(class, at)`. Returns whether it was an
    /// admission's map, which then holds the request no more.
    fn map_answered(&mut self, owner: OwnerId, class: u8, at: u32) -> bool {
        if !self.mapping_pins.remove(&(owner, class, at)) {
            return false;
        }
        if let Some(entry) = self
            .request_of(owner)
            .and_then(|id| self.cache.get_mut(&id))
        {
            entry.pins = entry.pins.saturating_sub(1);
        }
        true
    }

    /// An admission's map of `owner` at `(class, at)` named `keys` and the pool pinned the first
    /// `pinned` of them: it holds no device copy of the rest, which another session sharing the
    /// regions evicted after this scheduler learned them (the pool pins up to the first key no
    /// device copy serves). The run is kept with the request's other short runs until every
    /// run of its map is answered ([`Scheduler::map_settled`]).
    ///
    /// Returns `false`, keeping nothing, when the miss cannot stand for the run: a request that
    /// missed before, or vanished keys the machine does not know. The caller then ends the
    /// request as for any other short pin.
    fn map_short(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: &[Key],
        pinned: usize,
    ) -> bool {
        let Some(id) = self.request_of(owner) else {
            return false;
        };
        let vanished: Vec<usize> = keys
            .iter()
            .skip(pinned)
            .filter_map(|key| self.blocks.ids.get(key).copied())
            .collect();
        let Some(entry) = self.cache.get_mut(&id).filter(|entry| !entry.missed) else {
            return false;
        };
        if vanished.is_empty() {
            return false;
        }
        let named = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        let held = u32::try_from(pinned).unwrap_or(u32::MAX);
        entry.missing.push((
            class,
            at.saturating_add(held),
            at.saturating_add(named),
            vanished,
        ));
        true
    }

    /// Every run of `owner`'s admission map answered, the request goes on. With every block
    /// mapped, it forms its steps once nothing else holds it. With runs short of blocks another
    /// session evicted ([`Scheduler::map_short`]), the map is a miss: the request, which formed
    /// no step meanwhile, is preempted, giving back what it holds (the pinned blocks, not the
    /// positions the pool never pinned); the machine forgets each vanished block, keeping its
    /// host copy when the tier holds one (`Demote`; `Reclaim` otherwise), without an eviction;
    /// and the request is resumed as preempted requests are, mapping what the device and the
    /// host tier still hold and computing the rest. A request that cannot be preempted ends as
    /// for any other short pin.
    fn map_settled(&mut self, owner: OwnerId) {
        if self.mapping_pins.iter().any(|(of, ..)| *of == owner) {
            return;
        }
        let Some(id) = self.request_of(owner) else {
            return;
        };
        // A run of the map that waits for its blocks' commits is pinned, and answered, later.
        if self.pinning.iter().any(|run| run.request == id) {
            return;
        }
        let missing = match self.cache.get_mut(&id) {
            Some(entry) => std::mem::take(&mut entry.missing),
            None => return,
        };
        if missing.is_empty() {
            if self.cache.get(&id).is_some_and(|entry| entry.pins == 0) {
                self.release_held(id);
            }
            return;
        }
        if !self.serving.preemptible().contains(&id.0) {
            self.refuse(
                id,
                "the buffer pool holds fewer of the cached blocks the request's prefix maps \
                 than it named"
                    .to_owned(),
            );
            self.perform();
            return;
        }

        let vanished: usize = missing.iter().map(|(.., blocks)| blocks.len()).sum();
        tracing::info!(
            request = id.0,
            vanished,
            "an admission's map found blocks the pool no longer holds: the request is \
             admitted again without them"
        );
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.missed = true;
        }
        let spans = self.unpinned.entry(owner).or_default();
        spans.extend(
            missing
                .iter()
                .map(|(class, first, end, _)| (*class, *first, *end)),
        );
        self.preempt(id);

        let tier: std::collections::HashSet<evoserve_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .into_iter()
            .map(|(digest, _)| digest)
            .collect();
        for block in missing.into_iter().flat_map(|(.., blocks)| blocks) {
            let Some(key) = self.blocks.keys.get(&block).map(|(key, ..)| *key) else {
                continue;
            };
            self.vanished.insert(block);
            if tier.contains(&evoserve_core::key::Key(key.0)) {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
        }
        self.perform();
    }

    /// Whether a `Commit` of `owner` waits for the pool's answer.
    fn commits_pending(&self, owner: OwnerId) -> bool {
        self.publishing
            .iter()
            .flat_map(|waiting| &waiting.blocks)
            .any(|block| block.0 == owner && block.4.is_none())
    }

    /// Sends each held migration terminal whose owner's commits have all completed.
    fn send_migrations(&mut self) {
        let ready: Vec<RequestId> = self
            .migrations
            .iter()
            .filter(|(_, (owner, _))| !self.commits_pending(*owner))
            .map(|(id, _)| *id)
            .collect();
        for id in ready {
            if let Some((_, terminal)) = self.migrations.remove(&id) {
                self.send_event(id, terminal);
            }
        }
        self.respond_to_drain();
    }

    /// Whether a block published under `key` waits for the pool's answer to its `Commit`.
    fn committing(&self, key: &Key) -> bool {
        self.publishing
            .iter()
            .flat_map(|waiting| &waiting.blocks)
            .any(|block| block.3 == *key && block.4.is_none())
            || self
                .moving
                .values()
                .flat_map(|moving| &moving.commits)
                .any(|commit| commit.2 == *key && commit.3.is_none())
    }

    /// Submits each waiting pin whose keys committed (or whose request left), and gives a
    /// request whose pins are all submitted its held answer.
    fn pin_committed(&mut self) {
        let waiting = std::mem::take(&mut self.pinning);
        let mut released = Vec::new();
        for run in waiting {
            let gone = self
                .cache
                .get(&run.request)
                .is_none_or(|entry| entry.owner.map(|(owner, _)| owner) != Some(run.owner));
            if gone {
                continue;
            }
            if run.keys.iter().any(|key| self.committing(key)) {
                self.pinning.push(run);
                continue;
            }
            let id = run.request;
            self.pin(run);
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.pins = entry.pins.saturating_sub(1);
                if entry.pins == 0 {
                    released.push(id);
                }
            }
        }
        for id in released {
            self.release_held(id);
        }
    }

    /// The index of the first appended context, whose blocks' events the scheduler states.
    fn first_appended(&self) -> Option<usize> {
        self.contexts
            .iter()
            .position(|class| !self.overwritten.contains(class))
    }

    /// States `event` and marks the pass for a `flush` event.
    fn block_event(&mut self, event: BlockEvent) {
        self.close_block_event(&event);
        self.block_events = true;
    }

    /// States the offers of the blocks this pass published, now that the tokens the pass
    /// committed are recorded: each block's own tokens, the key of the block before it, and its
    /// request's isolation key. An offer carries one block's tokens whatever its position, so a
    /// prompt's offers cost the scheduler and the KV event probes time linear in its length; the
    /// probes chain a block's hash from the block before it, which they were offered first.
    fn offer_blocks(&mut self) {
        let block = self.block_size.max(1);
        for (id, context, index, key) in std::mem::take(&mut self.offers) {
            let Some(entry) = self.cache.get(&id) else {
                continue;
            };
            let start = index.saturating_mul(block);
            let tokens: Vec<u32> = entry
                .prompt
                .iter()
                .chain(&entry.generated)
                .skip(start)
                .take(block)
                .copied()
                .collect();
            if tokens.len() < block {
                continue;
            }
            let previous = index
                .checked_sub(1)
                .and_then(|before| entry.shared.get(&(context, before)))
                .map(|key| key.0);
            let event = BlockEvent::Offer {
                key: key.0,
                previous,
                position: index,
                tokens,
                isolation: entry.input.cache.isolation_key,
            };
            self.block_event(event);
        }
    }

    /// The position in the pool's table of `class` (and the device's) of the machine's cell
    /// `index` of the context of that class.
    ///
    /// An appended context's cell `i` is block `i`. An overwritten context's table holds its live
    /// page at position 0 and the checkpoint after `k` blocks at position `k` (the state table's
    /// column `k`, which `prepare_inputs` reads), while the machine numbers the snapshot after
    /// `k` blocks as its cell `k - 1`: the cell is at position `index + 1`.
    fn position(&self, class: u8, index: usize) -> u32 {
        let index = if self.overwritten.contains(&class) {
            index.saturating_add(1)
        } else {
            index
        };
        u32::try_from(index).unwrap_or(u32::MAX)
    }

    /// The `(class, position)` of each cell `(context, index)` of an overwritten context, as
    /// [`Scheduler::position`] translates it: the checkpoints those cells name.
    fn cells(&self, cells: impl Iterator<Item = (usize, usize)>) -> Vec<(u8, u32)> {
        cells
            .filter_map(|(context, index)| {
                let class = *self.contexts.get(context)?;
                self.overwritten
                    .contains(&class)
                    .then(|| (class, self.position(class, index)))
            })
            .collect()
    }

    /// `Release`: a `Release` of each run of consecutive blocks of a context.
    fn release(&mut self, release: &Release) {
        let id = RequestId(release.request());
        // A lent owner's cells are the lend's: the pool releases them when the lend ends.
        let Some((owner, _)) = self
            .cache
            .get(&id)
            .filter(|entry| entry.lent.is_none())
            .and_then(|entry| entry.owner)
        else {
            return;
        };
        let mut cells: Vec<(usize, usize)> = release.cells().clone();
        cells.sort_unstable();
        if let Some(entry) = self.cache.get_mut(&id) {
            for cell in &cells {
                entry.shared.remove(cell);
            }
        }
        // The checkpoints the machine releases leave the request's own; a preempted request
        // also gives back those no commit snapshotted, and the live page of each overwritten
        // context (position 0), of neither of which the machine has a cell: it computes its
        // record again when it resumes, and its next `Grow` places the live page anew.
        let released = self.cells(cells.iter().copied());
        let preempted = self.serving.preempted().contains(&id.0);
        if preempted {
            // The runs of shared blocks its maps named that wait for their commits are the
            // preempted request's no more: the machine took back every cell they would enter,
            // and a pin submitted once the commit lands would map those blocks into the slot
            // again, under the positions its resumption places anew.
            self.pinning.retain(|run| run.request != id);
            if let Some(entry) = self.cache.get_mut(&id) {
                entry.pins = 0;
            }
        }
        let mut strays: Vec<(u8, u32)> = Vec::new();
        if let Some(entry) = self.cache.get_mut(&id) {
            for place in released {
                entry.checkpoints.remove(&place);
            }
            if preempted {
                strays = std::mem::take(&mut entry.checkpoints).into_iter().collect();
            }
        }
        if preempted {
            let mut live: Vec<(u8, u32)> =
                self.overwritten.iter().map(|&class| (class, 0)).collect();
            live.sort_unstable();
            strays.splice(0..0, live);
        }
        let mut runs: Vec<(u8, u32, u32)> = strays
            .into_iter()
            .map(|(class, at)| (class, at, 1))
            .collect();
        for (context, index) in cells {
            let Some(&class) = self.contexts.get(context) else {
                continue;
            };
            let at = self.position(class, index);
            match runs.last_mut() {
                Some((last, start, count))
                    if *last == class && start.checked_add(*count) == Some(at) =>
                {
                    *count += 1;
                }
                _ => runs.push((class, at, 1)),
            }
        }
        // The positions a short admission map named and the pool never pinned are not the
        // owner's: each run leaves them out.
        if let Some(unpinned) = self.unpinned.remove(&owner) {
            runs = runs
                .into_iter()
                .flat_map(|run| without(run, &unpinned))
                .collect();
        }
        let releases = runs
            .into_iter()
            .map(|(class, at, count)| runtime::Request::Release {
                owner,
                class,
                at,
                count,
                after: Vec::new(),
            });
        // A pin of the request answered after a release names positions the release took
        // enters none of them in the executor's tables (`queue`'s superseded entries).
        for release in releases {
            self.pair.submit(release);
        }
    }

    /// Submits any granted reclaim keys queued by [`Scheduler::reclaimed`] in ring-sized `Evict`
    /// batches.
    pub(super) fn flush_evicts(&mut self) {
        if self.pending_evicts.is_empty() {
            return;
        }
        let keys = std::mem::take(&mut self.pending_evicts);
        self.pair.submit_evicts(keys);
    }

    /// Asks the pool again to evict the blocks it kept ([`Scheduler::kept`]); a key still
    /// retained is kept again and waits for the next completed batch or freed places.
    pub(super) fn evict_kept(&mut self) {
        if self.kept.is_empty() && self.aside.is_empty() {
            return;
        }
        let mut keys = std::mem::take(&mut self.kept);
        keys.append(&mut self.aside);
        self.pair.submit_evicts(keys);
    }

    /// `Reclaim`: a granted block is queued for batched eviction under its key.
    fn reclaimed(&mut self, reclaim: &Reclaim) {
        let vanished = self.vanished.remove(&reclaim.block());
        if !reclaim.granted() {
            return;
        }
        self.granted += 1;
        if let Some(key) = self.blocks.forget(reclaim.block()) {
            if self.block_events_observed() {
                self.block_event(BlockEvent::Changed {
                    key: key.0,
                    tiers: 0,
                });
                self.block_event(BlockEvent::Settled { key: key.0 });
            }
            // A block whose device copy the pool no longer holds has nothing to evict.
            if vanished {
                return;
            }
            // A store under way copies the block from its device pages, which the pool keeps
            // until the copy ends: the eviction waits for it.
            if self.storing.contains_key(&key) {
                self.behind_stores.push(key);
                return;
            }
            self.pending_evicts.push(key);
        }
    }

    /// `Lend` (P/D's prefill side, or a drain's lend): the owner's `Lend` for the replica that
    /// continues the request, stamped behind the batches that may still write its pages, for the
    /// deployment's lease; a drain's lend for no longer than the drain's span, so that the pages
    /// of a continuation that never imports return within the drain's own time.
    fn lend(&mut self, lend: evoserve_core::serving::Lend) {
        let id = RequestId(lend.request());
        // A drain does not lend a request whose positions are still being copied to another
        // group (`Migrate`): the copy has not filled its owner's pages yet. The refusal ends it
        // as the drain evicts.
        let Some((owner, _)) = self
            .cache
            .get(&id)
            .filter(|entry| !(lend.drains() && entry.moving))
            .and_then(|entry| entry.owner)
        else {
            self.take(lend.refused());
            return;
        };
        // A drain's lend has the KV cache's lease, as a P/D lend has: the continuation imports
        // once the replica that serves next has room for its pages, which that replica's arena
        // grows into only as this epoch gives its memory back.
        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        self.pair.submit(runtime::Request::Lend {
            owner,
            lease,
            after: Vec::new(),
        });
        self.lending.insert(owner, lend);
    }

    /// `Import` (P/D's decode side): the owner's `Import` of the positions `[base, top)` the
    /// prefill replica computed from the owner its lend names, which the pool places and fills.
    /// An appended context imports the blocks through `top`, an overwritten one its live value
    /// (position 0, the state after the lent positions) and the checkpoint the imported step's
    /// commit publishes ([`Scheduler::checkpoint`]).
    fn import(&mut self, import: evoserve_core::serving::Import) {
        let id = RequestId(import.request());
        let Some(entry) = self.cache.get(&id) else {
            self.count_import(None);
            self.take(import.failed());
            return;
        };
        let (Some((owner, _)), Some(lend)) = (entry.owner, entry.input.lend.clone()) else {
            self.count_import(None);
            self.take(import.failed());
            return;
        };
        let trace = entry.input.trace;
        // The pages are read over the first transport the session's Storage Server crosses
        // hosts by; a server that states none imports nothing, and the request computes its
        // prompt here.
        let Some(&transport) = self.transports.first() else {
            tracing::warn!(
                request = id.0,
                "the Storage Server states no handoff transport: the request computes its \
                 prompt here"
            );
            self.count_import(None);
            self.take(import.failed());
            return;
        };
        let (base, top) = import.positions();
        let block = self.block_size.max(1);
        // The imported step's commit snapshots the state at the last block boundary below `top`,
        // as a step that computed the positions here would: the import brings that checkpoint
        // from the lender's table beside the live value.
        let checkpoint = self.checkpoint(id, base, top);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for &class in &self.contexts {
            if self.overwritten.contains(&class) {
                tables.push((class, 0, 1));
                if checkpoint > 0 {
                    tables.push((class, checkpoint, 1));
                }
                continue;
            }
            let first = base / block;
            let end = top.div_ceil(block);
            if end > first {
                let at = u32::try_from(first).unwrap_or(u32::MAX);
                let count = u32::try_from(end - first).unwrap_or(u32::MAX);
                tables.push((class, at, count));
            }
        }
        // Every lend names the Storage Server of its lender's host when that server listens at a
        // TCP endpoint. A lend that names this scheduler's own server lies in the pool this
        // import is submitted to, which reaches it by its session and owner alone: the import
        // names no endpoint, as the pool's `Import` states a lend of its own. Naming the endpoint
        // would have this host's server borrow from itself and its Transfer Server read its own
        // registrations as another host's.
        let endpoint = lend
            .endpoint
            .filter(|at| Some(at) != self.config.storage.as_ref());
        tracing::info!(
            request = id.0,
            lender = ?endpoint,
            session = lend.session,
            owner = lend.owner,
            positions = ?(base, top),
            transport = ?runtime::transport_from_code(transport),
            "a handoff's import starts"
        );
        let request = runtime::Request::Import {
            owner,
            tables,
            lender: runtime::Lender {
                endpoint,
                session: lend.session,
                owner: OwnerId(lend.owner),
            },
            // The importer's host reads the lent pages (a device copy on one host).
            push: false,
            transport,
            trace,
        };
        let index = import.group() as usize;
        self.importing.insert(owner, import);
        self.import_rooms
            .insert(owner, (request, index, top, Instant::now(), None));
        self.submit_roomed_imports();
    }

    /// Submits each import waiting for room whose group's arenas hold its pages now, and starts
    /// its bound then: the bound times the copy of the positions it moves, never the wait for the
    /// room its pages are placed in (a promoted target's arena growing into its predecessor's
    /// memory, a release of another request's pages). An import whose pages its group's arenas
    /// cannot hold even at the size their regions are numbered to, or one waiting while the
    /// scheduler drains, is given up: its request computes its prompt here.
    pub(super) fn submit_roomed_imports(&mut self) {
        let waiting: Vec<(OwnerId, usize, usize)> = self
            .import_rooms
            .iter()
            .filter(|(_, (_, _, _, _, submitted))| submitted.is_none())
            .map(|(owner, (_, index, top, _, _))| (*owner, *index, *top))
            .collect();
        for (owner, index, top) in waiting {
            let never = !self.numbered_holds(index, top, true) || self.draining.is_some();
            if never {
                self.import_rooms.remove(&owner);
                if let Some(import) = self.importing.remove(&owner) {
                    tracing::warn!(
                        request = import.request(),
                        "no room will hold the pages of an import: the request computes its \
                         prompt here"
                    );
                    self.count_import(None);
                    self.take(import.failed());
                    self.perform();
                }
                continue;
            }
            if !self.free_holds(index, top, true) {
                continue;
            }
            let Some((request, _, _, _, submitted)) = self.import_rooms.get_mut(&owner) else {
                continue;
            };
            *submitted = Some(Instant::now());
            self.pair.submit(request.clone());
        }
    }

    /// The pool answered the import of `owner` short of room for its pages, which it gave up
    /// whole: the import waits for the room again, and is submitted anew once its group's arenas
    /// hold its pages ([`Scheduler::submit_roomed_imports`]).
    fn import_short(&mut self, owner: OwnerId) {
        if let Some((_, _, _, _, submitted)) = self.import_rooms.get_mut(&owner) {
            *submitted = None;
        }
        self.submit_roomed_imports();
    }

    /// The table position of the checkpoint a step of request `id` over the positions
    /// `[base, top)` writes, which its commit snapshots: the state after the last whole block the
    /// step crosses (the machine's cell `k - 1`, the overwritten table's position `k`). `0`, the
    /// live page's position, when the step crosses no block's end or the request writes nothing
    /// to the cache.
    fn checkpoint(&self, id: RequestId, base: usize, top: usize) -> u32 {
        let block = self.block_size.max(1);
        let crossed = top / block;
        let writes = self.cache.get(&id).is_some_and(|entry| entry.writes);
        if writes && crossed * block > base {
            u32::try_from(crossed).unwrap_or(u32::MAX)
        } else {
            0
        }
    }

    /// `Migrate`: request `id` moved to another group of this scheduler with every position it
    /// holds. A new owner on the new group imports each of them from the old owner, which the pool
    /// lends for it (an appended context's blocks through its committed positions, an overwritten
    /// context's live value), then commits the shared blocks the new group did not know under
    /// their keys; the old owner is the lend's from then on, released when the import ends. The
    /// request forms no step until the copy ends ([`Scheduler::moved`]); its sampling state starts
    /// again on the new group's slot.
    fn migrate(&mut self, migrate: evoserve_core::serving::Migrate) {
        let id = RequestId(migrate.request());
        let to = migrate.to() as usize;
        let computed = self.serving.view(id.0).map_or(0, |view| view.computed);
        let (Some(group), Some(entry)) = (
            self.groups.get(to).map(|group| group.id()),
            self.cache.get(&id),
        ) else {
            return;
        };
        let Some((from, _)) = entry.owner else {
            return;
        };

        // Every position the request holds, by class: appended blocks through its committed
        // positions (a windowed context's from the first block its window still reads), and
        // each overwritten context's live value.
        let block = self.block_size.max(1);
        let mut tables: Vec<(u8, u32, u32)> = Vec::new();
        for (context, &class) in self.contexts.iter().enumerate() {
            if self.overwritten.contains(&class) {
                tables.push((class, 0, 1));
                continue;
            }
            let window = self.windows.get(context).copied().unwrap_or(0);
            let first = if window == 0 {
                0
            } else {
                computed.saturating_sub(window) / block
            };
            let end = computed.div_ceil(block);
            if end > first {
                let at = u32::try_from(first).unwrap_or(u32::MAX);
                let count = u32::try_from(end - first).unwrap_or(u32::MAX);
                tables.push((class, at, count));
            }
        }
        // The copied shared blocks, by the cells the request holds them in.
        let commits: Vec<(u8, u32, Key, Option<Option<usize>>)> = migrate
            .copied()
            .iter()
            .filter_map(|digest| {
                let (&(context, index), _) =
                    entry.shared.iter().find(|(_, key)| key.0 == digest.0)?;
                let class = *self.contexts.get(context)?;
                Some((class, self.position(class, index), Key(digest.0), None))
            })
            .collect();

        let owner = OwnerId(self.next_owner);
        self.next_owner += 1;
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.owner = Some((owner, group));
            entry.moving = true;
            entry.seen = false;
        }
        // The old owner, lent for the import, holds its slot row of the group it leaves until
        // the pool takes the import, which gives the lend back: the group counts it held until
        // the import is answered ([`Scheduler::detached`]).
        if let Some(home) = self.homes.get(&id).copied() {
            self.detaching.insert(from, home);
        }
        self.homes.insert(id, to);
        if let Some(joined) = self.groups.get_mut(to) {
            joined.held += 1;
        }

        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        self.pair.submit(runtime::Request::Lend {
            owner: from,
            lease,
            after: Vec::new(),
        });
        self.pair.submit(runtime::Request::Attach { owner, group });
        self.moving.insert(
            owner,
            Moving {
                migrate,
                from,
                tables,
                commits,
            },
        );
    }

    /// The end of a move's copy: the machine learns the identities of the blocks committed in
    /// the new group, and the request's held answer is given.
    fn moved(&mut self, owner: OwnerId) {
        let Some(moving) = self.moving.remove(&owner) else {
            return;
        };
        let id = RequestId(moving.migrate.request());
        let ids: Vec<usize> = moving
            .commits
            .iter()
            .map_while(|(.., identity)| identity.flatten())
            .collect();
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.moving = false;
        }
        self.take(moving.migrate.migrated(ids));
        self.perform();
        self.release_held(id);
    }

    /// An effect the machine asks only after an input this driver never gives (the host tier's
    /// `Store`/`Demote`/`Prefetch`): one that arrives is a fault of the machine's composition
    /// with this driver.
    fn unasked(&mut self, effect: &str, request: u64) {
        self.fail(Error::Executor(format!(
            "the serving machine asked to {effect} (request {request}), which this scheduler \
             never asked of it"
        )));
    }

    /// The pool's listing of the blocks it holds, the answer to the oldest `List` the machine
    /// asked: the blocks usable in that list's group, each by the identity the scheduler names
    /// its key by, its context and its key's form (a snapshot of an overwritten class, a tail
    /// where it holds fewer positions than a block, else by content or by prefix as its context
    /// is declared). A refusal lists nothing; the request is admitted either way.
    ///
    /// The listing of a scheduler that serves again after a drain ([`Scheduler::lists_first`])
    /// also corrects what the machine knows: each block of the group the machine knows and the
    /// pool no longer lists as held (another session evicted it meanwhile) is forgotten before
    /// the request is admitted, keeping its host copy when the tier holds one (`Demote`;
    /// `Reclaim` otherwise), without an eviction, as a map's miss forgets what it found gone.
    /// A block still committing is not yet listed and is kept.
    fn listed(&mut self, completion: Completion) {
        let Some(list) = self.listing.pop_front() else {
            return;
        };
        let relist = std::mem::take(&mut self.relist);
        let mut blocks = Vec::new();
        let mut tiered = Vec::new();
        let mut held_keys = std::collections::HashSet::new();
        let listing = matches!(completion, Completion::Listing { .. });
        if let Completion::Listing { keys } = completion {
            let bit = 1u64.checked_shl(list.group()).unwrap_or(0);
            let decls = self.serving.contexts().decls().to_vec();
            for (key, class, tokens, _, held, hosts) in keys {
                // A block the host tier holds and the group can load, of a class with a host
                // tier, is learned as the tier's, whether or not the group's device holds it
                // too: once the device copy leaves, the host copy still serves the prefix. A
                // tail is never stored there. A host copy is not offered for storing again.
                let loadable = hosts & bit != 0
                    && self.hosted.contains(&class)
                    && usize::from(tokens) >= self.block_size;
                if let (true, Some(context)) =
                    (loadable, self.contexts.iter().position(|of| *of == class))
                {
                    let form = if decls.get(context).is_some_and(|decl| decl.by_content) {
                        KeyForm::Content
                    } else {
                        KeyForm::Prefix
                    };
                    tiered.push((evoserve_core::key::Key(key.0), context, form));
                    self.offered.insert(key);
                }
                if held & bit == 0 {
                    continue;
                }
                held_keys.insert(key);
                let Some(context) = self.contexts.iter().position(|of| *of == class) else {
                    continue;
                };
                let form = if self.overwritten.contains(&class) {
                    KeyForm::Snapshot
                } else if usize::from(tokens) < self.block_size {
                    KeyForm::Tail
                } else if decls.get(context).is_some_and(|decl| decl.by_content) {
                    KeyForm::Content
                } else {
                    KeyForm::Prefix
                };
                let digest = evoserve_core::key::Key(key.0);
                blocks.push((self.blocks.identity(key, class), digest, context, form));
            }
        }
        if relist && listing {
            self.forget_unlisted(list.group() as usize, &held_keys);
        }
        let first = !self.listed_once || relist;
        self.listed_once = true;
        self.take(list.listed(blocks, tiered));
        self.perform();
        // The arrivals held for the first listing arrive now.
        if first {
            self.admit();
            self.perform();
        }
    }

    /// The machine forgets each block of group `group` it knows by an identity whose key the
    /// pool's listing does not hold there (`held`) and that no commit of this scheduler still
    /// waits for: its host copy is kept when the tier holds one (`Demote`), else it is reclaimed
    /// (`Reclaim`), without an eviction of a key the pool no longer holds.
    fn forget_unlisted(&mut self, group: usize, held: &std::collections::HashSet<Key>) {
        let tier: std::collections::HashSet<evoserve_core::key::Key> = self
            .serving
            .contexts()
            .tier_blocks()
            .into_iter()
            .map(|(digest, _)| digest)
            .collect();
        let gone: Vec<(usize, evoserve_core::key::Key)> = self
            .serving
            .contexts()
            .shared_blocks(group)
            .into_iter()
            .filter_map(|(digest, shared)| shared.id.map(|id| (id, digest)))
            .filter(|(_, digest)| {
                let key = Key(digest.0);
                !held.contains(&key) && !self.committing(&key)
            })
            .collect();
        if !gone.is_empty() {
            tracing::info!(
                group,
                forgotten = gone.len(),
                "blocks the machine knows are no longer in the pool after a drain: the machine                  forgets them"
            );
        }
        for (block, digest) in gone {
            self.vanished.insert(block);
            if tier.contains(&digest) {
                self.take(Input::Demote { block });
            } else {
                self.take(Input::Reclaim { block });
            }
        }
    }

    /// Whether an arrival asks the pool for its catalogue before any other does: with a host
    /// tier, which outlives the engines, until the scheduler first learned the catalogue; and
    /// after a drain, until the scheduler learned the catalogue again.
    fn lists_first(&self) -> bool {
        self.relist || (!self.hosted.is_empty() && !self.listed_once)
    }

    /// `Load`: the host tier's blocks a waiting request's start reaches are copied into its
    /// owner's pages at their positions, a `Load` per block; once every one is answered the
    /// machine learns the identities of those loaded (`Load::loaded`) and admits the request,
    /// whose map finds those positions filled. The load waits its turn behind the loads the
    /// machine gave before it ([`Scheduler::start_loads`]).
    fn load(&mut self, load: Load) {
        self.loads_waiting.push_back(load);
        self.start_loads();
    }

    /// Starts the waiting loads in the machine's order while the next one's group has room for
    /// its request's record ([`Scheduler::spare_positions`]), or holds no running request and
    /// no load under way; the first that does not start waits, and those behind it with it, as
    /// preempted requests resume ([`Scheduler::readmit`]).
    ///
    /// A request waiting for its loads holds the pages placed for them while it is no running
    /// request. Loads started side by side into room for one of them would each hold part of
    /// it, and a load that finds a running request holding the room would take it from a
    /// request that runs. So a load starts only into the room its group's running requests and
    /// loads under way do not still need; a load short of room anyway (a running request grew
    /// into it) gives way to its group's shortage in the schedule's order like a running request
    /// ([`Scheduler::relieve`]).
    pub(super) fn start_loads(&mut self) {
        while let Some(load) = self.loads_waiting.front() {
            let id = RequestId(load.request());
            let owner = self
                .cache
                .get(&id)
                .and_then(|entry| entry.owner)
                .map(|(owner, _)| owner);
            let home = self.homes.get(&id).copied();
            let (Some(owner), Some(home)) = (owner, home) else {
                // The request has no owner to load into: nothing is loaded.
                let Some(load) = self.loads_waiting.pop_front() else {
                    break;
                };
                self.take(load.loaded(Vec::new()));
                self.perform();
                continue;
            };
            // No load starts in a step whose decision found its group short.
            if self.shortages.contains(&home) {
                return;
            }
            let busy = self.loading_in(home).next().is_some()
                || self.homes.iter().any(|(request, group)| {
                    *group == home && self.serving.view(request.0).is_some()
                });
            if busy && self.spare_positions(home) < self.waiting_record(id) {
                return;
            }
            let Some(load) = self.loads_waiting.pop_front() else {
                break;
            };
            self.begin_load(load, owner);
        }
    }

    /// Asks the pool for every block of `load` into `owner`'s pages.
    fn begin_load(&mut self, load: Load, owner: OwnerId) {
        let mut blocks = Vec::new();
        for (context, index, digest) in load.blocks() {
            let Some(&class) = self.contexts.get(*context) else {
                continue;
            };
            let at = self.position(class, *index);
            let key = Key(digest.0);
            self.pair.submit(runtime::Request::Load {
                owner,
                class,
                at,
                keys: vec![key],
            });
            blocks.push((class, at, key, None));
        }
        if blocks.is_empty() {
            self.take(load.loaded(Vec::new()));
            self.perform();
            return;
        }
        self.loading.push(Loading {
            load,
            owner,
            blocks,
            short: Vec::new(),
            yielding: false,
            unfilled: Vec::new(),
        });
    }

    /// The loads under way into requests of group `index`.
    fn loading_in(&self, index: usize) -> impl Iterator<Item = &Loading> {
        self.loading.iter().filter(move |loading| {
            self.homes.get(&RequestId(loading.load.request())) == Some(&index)
        })
    }

    /// The blocks of `loading` whose pages the pool placed, in its deepest class: those loaded
    /// into the owner's pages and those whose copy is under way. Every appended context's
    /// blocks cover the same positions.
    fn load_placed(&self, loading: &Loading) -> usize {
        let copying: Vec<(u8, u32)> = self
            .load_copies
            .values()
            .filter(|(owner, ..)| *owner == loading.owner)
            .map(|(_, class, at)| (*class, *at))
            .collect();
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        for (index, (class, at, _, ok)) in loading.blocks.iter().enumerate() {
            let placed = match ok {
                Some(ok) => *ok && !loading.unfilled.contains(&index),
                None => copying.contains(&(*class, *at)),
            };
            if placed {
                *per_class.entry(*class).or_default() += 1;
            }
        }
        per_class.values().copied().max().unwrap_or(0)
    }

    /// The blocks of `loading` the pool has not placed, in its deepest class: what the load
    /// still lacks, those found short and those not answered yet alike.
    fn load_lacks(&self, loading: &Loading) -> usize {
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        for (class, ..) in &loading.blocks {
            *per_class.entry(*class).or_default() += 1;
        }
        let blocks = per_class.values().copied().max().unwrap_or(0);
        blocks.saturating_sub(self.load_placed(loading))
    }

    /// The positions of waiting request `id`'s record: its prompt and the tokens it generated.
    fn waiting_record(&self, id: RequestId) -> usize {
        let prompt = self.cache.get(&id).map_or(0, |entry| entry.prompt.len());
        self.record_len(id.0).max(prompt)
    }

    /// The positions of group `index` a waiting request may start into, a load or a preempted
    /// request's resumption: those free or held by published blocks no running request holds
    /// ([`Scheduler::room_positions`]), less those its running requests are still to take
    /// ([`Scheduler::promised`]) and those of the records of the requests loading there that
    /// their loads have not placed.
    fn spare_positions(&self, index: usize) -> usize {
        let block = self.block_size.max(1);
        let loading: usize = self
            .loading_in(index)
            .map(|loading| {
                let id = RequestId(loading.load.request());
                self.waiting_record(id)
                    .saturating_sub(self.load_placed(loading).saturating_mul(block))
            })
            .sum();
        (self.room_positions(index) as usize)
            .saturating_sub(self.promised(index))
            .saturating_sub(loading)
    }

    /// The load of request `id` gives way to its group's shortage: its blocks the pool found no
    /// room for are not asked again, and once those in flight are answered every block it
    /// loaded is given back and the load waits to start again ([`Scheduler::withdraw_load`]).
    fn yield_load(&mut self, id: RequestId) {
        let Some(position) = self
            .loading
            .iter()
            .position(|loading| RequestId(loading.load.request()) == id)
        else {
            return;
        };
        let loading = &mut self.loading[position];
        loading.yielding = true;
        for index in std::mem::take(&mut loading.short) {
            if let Some(block) = loading.blocks.get_mut(index) {
                block.3 = Some(false);
            }
        }
        if self.loading[position]
            .blocks
            .iter()
            .all(|block| block.3.is_some())
        {
            self.finish_load(position);
        }
    }

    /// The pool found no room for the pages of `owner`'s block at `(class, at)` that a `Load`
    /// fills. The block waits, unanswered, while the request's group is relieved as for a
    /// prompt's reservation through the load's last block ([`Scheduler::relieve`]: cached
    /// blocks no request holds are reclaimed first, and the group's requests, this one among
    /// them, give way in the schedule's order): a load is the prompt's own positions, whose
    /// pages the request takes either way, and loading every block the host holds keeps what
    /// the request finds cached independent of the device's occupancy. A block of a load that
    /// gives way is not loaded.
    fn load_short(&mut self, owner: OwnerId, class: u8, at: u32) {
        let Some(position) = self
            .loading
            .iter()
            .position(|loading| loading.owner == owner)
        else {
            return;
        };
        let loading = &mut self.loading[position];
        let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        else {
            return;
        };
        if loading.yielding {
            loading.blocks[index].3 = Some(false);
            if loading.blocks.iter().all(|block| block.3.is_some()) {
                self.finish_load(position);
            }
            return;
        }
        // The load's blocks the pool finds short in one turn are relieved once, for all it
        // lacks: the relief asked for the first frees the room the next ones wait for, until
        // they are asked again ([`Scheduler::load_room`]).
        let relieved = !loading.short.is_empty();
        if !loading.short.contains(&index) {
            loading.short.push(index);
        }
        if relieved {
            return;
        }
        let id = RequestId(loading.load.request());
        let last = loading
            .blocks
            .iter()
            .map(|block| block.1)
            .max()
            .unwrap_or(at);
        let top = (last as usize + 1).saturating_mul(self.block_size.max(1));
        let group = self
            .cache
            .get(&id)
            .and_then(|entry| entry.owner)
            .and_then(|(_, group)| self.group_index(group));
        if let Some(group) = group {
            self.relieve(
                id,
                group,
                top,
                HashMap::new(),
                "short of room for a host load",
            );
        }
    }

    /// Room returned to the pool (an eviction, a release, a detach or an arena's resize): the
    /// blocks whose loads found none are asked again.
    fn load_room(&mut self) {
        let mut loads = Vec::new();
        for loading in &mut self.loading {
            for index in std::mem::take(&mut loading.short) {
                let (class, at, key, _) = loading.blocks[index];
                loads.push(runtime::Request::Load {
                    owner: loading.owner,
                    class,
                    at,
                    keys: vec![key],
                });
            }
        }
        for load in loads {
            self.pair.submit(load);
        }
        self.start_loads();
    }

    /// The pool's answer to a block's `Load` of `owner`, at `(class, at)`: loaded (`Some`), the
    /// owner's pages filled with it (`Some(true)`) or the device holding it already
    /// (`Some(false)`), or not loaded (`None`). A `Load` whose blocks are all answered ends
    /// ([`Scheduler::finish_load`]).
    fn loaded(&mut self, owner: OwnerId, class: u8, at: u32, loaded: Option<bool>) {
        let ok = loaded.is_some();
        let Some(position) = self.loading.iter().position(|loading| {
            loading.owner == owner
                && loading
                    .blocks
                    .iter()
                    .any(|block| block.0 == class && block.1 == at && block.3.is_none())
        }) else {
            return;
        };
        let loading = &mut self.loading[position];
        if let Some(index) = loading
            .blocks
            .iter()
            .position(|block| block.0 == class && block.1 == at && block.3.is_none())
        {
            loading.blocks[index].3 = Some(ok);
            if loaded == Some(false) {
                loading.unfilled.push(index);
            }
        }
        if loading.blocks.iter().any(|block| block.3.is_none()) {
            return;
        }
        self.finish_load(position);
    }

    /// Ends the load at `position` of [`Scheduler::loading`], every block of which the pool
    /// answered: the machine learns the identities of the blocks loaded, in the load's order up
    /// to the first not loaded (`Load::loaded`), and admits the request, whose map finds those
    /// positions filled. A block loaded past that one is a page of the owner the machine never
    /// learns: the owner releases it and the pool evicts its copy, so that no page holds room
    /// that nothing names. Then the loads waiting behind may start.
    fn finish_load(&mut self, position: usize) {
        if self.loading[position].yielding {
            self.withdraw_load(position);
            return;
        }
        let loading = self.loading.remove(position);
        let id = RequestId(loading.load.request());
        let mut ids = Vec::new();
        let mut filled = Vec::new();
        let mut stray = Vec::new();
        // Past the first block not loaded, the machine learns none.
        let mut past = false;
        for (index, (class, at, key, ok)) in loading.blocks.iter().enumerate() {
            let held = !loading.unfilled.contains(&index);
            match (*ok == Some(true), past) {
                (true, false) => {
                    ids.push(self.blocks.identity(*key, *class));
                    if held {
                        filled.push((*class, *at));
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
        self.pair.submit_evicts(evicts);
        // The prompt's tokens the loads cover, each once: a block of every appended context
        // covers the same positions, so the context that loaded the most blocks counts them.
        // A request's host hit is counted once, as its hit is: a request preempted and
        // resumed, which loads again what the device gave up meanwhile, finds no new one.
        let mut per_class: HashMap<u8, usize> = HashMap::new();
        for (class, _) in &filled {
            *per_class.entry(*class).or_default() += 1;
        }
        let deepest = per_class.values().copied().max().unwrap_or(0);
        let tokens = u32::try_from(deepest * self.block_size).unwrap_or(u32::MAX);
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.loaded.extend(filled);
            if entry.hosted == 0 {
                entry.hosted = tokens;
                self.stats.prefix_cache_stats.host_hits = self
                    .stats
                    .prefix_cache_stats
                    .host_hits
                    .saturating_add(u64::from(tokens));
            }
        }
        self.take(loading.load.loaded(ids));
        self.perform();
        // The loads waiting behind this one may start now that it holds no room unfilled.
        self.start_loads();
    }

    /// Ends the load at `position` of [`Scheduler::loading`] that gave way
    /// ([`Scheduler::yield_load`]), every block of which the pool answered, without its
    /// request learning anything: the owner releases every block loaded and the pool evicts
    /// its copy, so the room returns to the group's shortage, and the load waits again at the
    /// head of the loads not started; it starts again once its group has room for its request
    /// ([`Scheduler::start_loads`]). Its request still waits, holding no position, and is
    /// admitted once with the whole of what the host holds for it.
    fn withdraw_load(&mut self, position: usize) {
        let loading = self.loading.remove(position);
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
        self.pair.submit_evicts(evicts);
        self.loads_waiting.push_front(loading.load);
    }

    /// `Forget`: the request's owner is detached and its entry leaves. Its home group holds the
    /// owner's slot row until the pool answers the `Detach` ([`Scheduler::detached`]); a lent
    /// owner's row is the lend's, which the pool gives back when the lend ends.
    fn forget(&mut self, forget: &Forget) {
        let id = RequestId(forget.request());
        let home = self.homes.remove(&id);
        let Some(entry) = self.cache.remove(&id) else {
            self.unhold(home);
            return;
        };
        // A load under way into the owner, or waiting to start, ends with it: the machine
        // forgot the request.
        self.loading
            .retain(|loading| RequestId(loading.load.request()) != id);
        self.loads_waiting
            .retain(|load| RequestId(load.request()) != id);
        // An owner a lend took is the lend's: the pool releases it once its importer returns
        // it or its lease passes.
        match entry.owner {
            Some((owner, _)) if entry.lent.is_none() => {
                self.growing.remove(&owner);
                self.grow_asked.remove(&owner);
                self.credited.remove(&owner);
                self.pair.submit(runtime::Request::Detach {
                    owner,
                    after: Vec::new(),
                });
                match home {
                    Some(home) => {
                        self.detaching.insert(owner, home);
                    }
                    None => self.unhold(home),
                }
            }
            _ => self.unhold(home),
        }
        if entry.warm_up {
            self.arrive_behind_warm_up(id);
        }
    }

    /// The warm-up request `id` left: a request of the daemon that took its id arrives now.
    fn arrive_behind_warm_up(&mut self, id: RequestId) {
        let (behind, others): (Vec<_>, Vec<_>) = std::mem::take(&mut self.behind_warm_up)
            .into_iter()
            .partition(|(input, ..)| input.request_id() == id);
        self.behind_warm_up = others;
        for (input, window, conditions) in behind {
            self.arrive(input, window, false, conditions);
        }
    }
}

impl Scheduler {
    /// Group `home` (by index) holds one owner fewer: the request left it.
    fn unhold(&mut self, home: Option<usize>) {
        if let Some(group) = home.and_then(|home| self.groups.get_mut(home)) {
            group.held = group.held.saturating_sub(1);
        }
    }

    /// The pool answered the `Detach` of `owner`, or the import of a move that `owner` lent to:
    /// its slot row is free, and its home group takes another owner.
    fn detached(&mut self, owner: OwnerId) {
        let home = self.detaching.remove(&owner);
        self.unhold(home);
    }
}

/// The pool's completions.
impl Scheduler {
    /// Follows the copy of a tail an admission clones: the pool answers the `Clone` (request
    /// `number`) with the copy its workers carry out with the next batch of the copy's group
    /// (a batch of no rows when the group forms none: the request it fills forms no step
    /// meanwhile), and their `Finish` of that copy with `Cloned` once the owner's pages hold the
    /// tail; the request forms steps from then on.
    ///
    /// A refusal (the pool no longer holds the tail under its key), or a copy that failed or was
    /// given up at its bound, leaves the request's prefix without the positions the machine
    /// mapped there: the tail is a miss, as a block another session evicted is for a pin
    /// ([`Scheduler::map_settled`]). The request, which formed no step meanwhile, is preempted,
    /// the machine forgets the tail (keeping its host copy when the tier holds one), and the
    /// request is resumed from the blocks its group still caches, computing the tail's positions
    /// again on this engine. A refused tail took no page of the owner's, so its positions are
    /// not released. Only a request the machine cannot preempt, or a tail it does not know,
    /// ends as migratable, to compute its prefix where the daemon submits it again.
    pub(super) fn copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        self.store_copied(number, request, completion);
        let (tail, refused, failed) = match (request, completion) {
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Copy { group, .. },
            ) => {
                self.cloning.insert(number.0, (*owner, *class, *at, *key));
                self.pending_carriers.insert(*group);
                return;
            }
            (
                Some(runtime::Request::Clone {
                    owner,
                    class,
                    at,
                    key,
                }),
                Completion::Refused { cause },
            ) => (
                (*owner, *class, *at, *key),
                true,
                Some(format!(
                    "the buffer pool refused the request's tail: {cause:?}"
                )),
            ),
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                let Some(tail) = self.cloning.remove(&copy.0) else {
                    return;
                };
                let failed = (*completion != Completion::Cloned)
                    .then(|| format!("the copy of the request's tail ended {completion:?}"));
                (tail, false, failed)
            }
            _ => return,
        };
        let (owner, class, at, key) = tail;
        let Some(id) = self.request_of(owner) else {
            return;
        };
        let held = self.cache.get_mut(&id).is_some_and(|entry| {
            entry.pins = entry.pins.saturating_sub(1);
            entry.unanswered = entry.unanswered.saturating_sub(1);
            entry.pins > 0
        });
        let Some(message) = failed else {
            if !held {
                self.release_held(id);
            }
            return;
        };

        // The tail is a miss the request computes here, settled with the rest of its map.
        let block = self.blocks.ids.get(&key).copied();
        let missed = self.cache.get(&id).is_some_and(|entry| entry.missed);
        match block {
            Some(block) if !missed && self.serving.preemptible().contains(&id.0) => {
                tracing::warn!(
                    request = id.0,
                    %message,
                    "a request's tail is a miss: it computes the tail again"
                );
                // A refused clone took no page at the tail's position; a copy given up holds
                // the page it was filling, which the preemption releases.
                let unpinned = if refused { at.saturating_add(1) } else { at };
                if let Some(entry) = self.cache.get_mut(&id) {
                    entry.missing.push((class, at, unpinned, vec![block]));
                }
                self.map_settled(owner);
            }
            _ => {
                self.migrate_away(id, message);
                self.perform();
            }
        }
    }

    /// Ends request `id`, a copy for which failed (`message`), as migratable: the machine ends it
    /// as cancelled, and its terminal tells the daemon to submit it again.
    fn migrate_away(&mut self, id: RequestId, message: String) {
        tracing::warn!(request = id.0, %message, "a request's copy failed: it migrates");
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.terminal.get_or_insert(super::types::migratable(
                proto::request::MigrationCause::Transfer,
            ));
        }
        self.take(Input::Cancelled { request: id.0 });
    }

    /// Follows the host tier's stores: the pool answers a `Store` with the copy its workers carry
    /// out with the next batch of the group (a batch of no rows when the group forms none: a
    /// stopping engine's last blocks are copied all the same), whose `Finish` is answered `Stored`
    /// once the host holds them; with `Stored` at once when it copies nothing (the host holds the
    /// block already, another store fills it, or the pool holds no device copy to store); or with
    /// a refusal, or `Shortage` when the host region has no room. Every answer ends the store of
    /// each key it names: a key the host then holds answers the machine's `Store` of it, one the
    /// pool copied nothing for answers none and is not offered again, and one refused, short of
    /// room or whose copy failed answers none and may be offered again.
    fn store_copied(
        &mut self,
        number: runtime::RequestId,
        request: Option<&runtime::Request>,
        completion: &Completion,
    ) {
        match (request, completion) {
            // A host-tier block's load into a waiting request's owner: copied by the group's
            // workers with their next batch, its `Finish` answered `Loaded` once the owner's
            // pages hold it.
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Copy { group, .. },
            ) => {
                self.load_copies.insert(number.0, (*owner, *class, *at));
                self.pending_carriers.insert(*group);
            }
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Loaded,
            ) => self.loaded(*owner, *class, *at, Some(false)),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Shortage { .. },
            ) => self.load_short(*owner, *class, *at),
            (
                Some(runtime::Request::Load {
                    owner, class, at, ..
                }),
                Completion::Refused { .. } | Completion::Done,
            ) => self.loaded(*owner, *class, *at, None),
            (Some(runtime::Request::Evict { .. }), Completion::Evicted { keys })
                if !keys.is_empty() =>
            {
                self.load_room();
            }
            (
                Some(
                    runtime::Request::Release { .. }
                    | runtime::Request::Detach { .. }
                    | runtime::Request::Resize { .. },
                ),
                Completion::Done | Completion::Resized { .. },
            ) => self.load_room(),
            (Some(runtime::Request::Finish { copy, .. }), completion)
                if self.load_copies.contains_key(&copy.0) =>
            {
                if let Some((owner, class, at)) = self.load_copies.remove(&copy.0) {
                    let ok = matches!(completion, Completion::Loaded | Completion::Duplicate);
                    self.loaded(owner, class, at, ok.then_some(true));
                }
            }
            (
                Some(runtime::Request::Store { keys, .. }),
                Completion::Copy {
                    group,
                    keys: copied,
                    ..
                },
            ) => {
                if copied.len() < keys.len() {
                    let copied_set: HashSet<Key> = copied.iter().copied().collect();
                    let skipped: Vec<(Key, StoreEnd)> = keys
                        .iter()
                        .filter(|key| !copied_set.contains(key))
                        .map(|key| (*key, StoreEnd::Skipped))
                        .collect();
                    self.stored(skipped);
                }
                self.store_copies.insert(number.0, copied.clone());
                self.pending_carriers.insert(*group);
            }
            // Answered at once, the store copied nothing but the keys it names.
            (Some(runtime::Request::Store { keys, .. }), Completion::Stored { keys: held }) => {
                let held_set: HashSet<Key> = held.iter().copied().collect();
                self.stored(keys.iter().map(|key| {
                    let end = if held_set.contains(key) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Skipped
                    };
                    (*key, end)
                }));
            }
            // A refusal, a host region short of room, or any other answer ends the store
            // without a copy.
            (Some(runtime::Request::Store { keys, .. }), _) => {
                self.stored(keys.iter().map(|key| (*key, StoreEnd::Failed)));
            }
            (Some(runtime::Request::Finish { copy, .. }), completion) => {
                // The answer to a store's `Finish` names no key: the copy's are those of its
                // `Store`.
                if let Some(keys) = self.store_copies.remove(&copy.0) {
                    let end = if matches!(completion, Completion::Stored { .. }) {
                        StoreEnd::Held
                    } else {
                        StoreEnd::Failed
                    };
                    self.stored(keys.into_iter().map(|key| (key, end)));
                }
            }
            _ => {}
        }
    }

    /// The stores of `ended`'s keys ended as each states: the host holds a key's copy and the
    /// machine's `Store` of it is answered, or the store ended without one and the `Store` is
    /// dropped (its key offered again later only after a failure). A `Demote` whose stores all
    /// ended is replied to with the blocks it demoted, and a drain no store holds back any more
    /// is responded to.
    fn stored(&mut self, ended: impl IntoIterator<Item = (Key, StoreEnd)>) {
        for (key, end) in ended {
            if let Some((group, bytes)) = self.store_key_bytes.remove(&key)
                && let Some(in_flight) = self.store_bytes_in_flight.get_mut(&group)
            {
                *in_flight = in_flight.saturating_sub(bytes);
                if *in_flight == 0 {
                    self.store_bytes_in_flight.remove(&group);
                }
            }
            let Some(store) = self.storing.remove(&key) else {
                continue;
            };
            match end {
                StoreEnd::Held => self.take(store.stored()),
                StoreEnd::Skipped => {}
                StoreEnd::Failed => {
                    self.offered.remove(&key);
                }
            }
            if let Some((_, pending, demoted)) = self.demoting.as_mut()
                && pending.remove(&key)
                && end == StoreEnd::Held
            {
                *demoted += 1;
            }
        }
        // The reclaimed blocks whose stores ended give their device pages back now.
        if !self.behind_stores.is_empty() {
            let storing = &self.storing;
            let (waiting, ended): (Vec<storage::Key>, Vec<storage::Key>) =
                std::mem::take(&mut self.behind_stores)
                    .into_iter()
                    .partition(|key| storing.contains_key(key));
            self.behind_stores = waiting;
            if !ended.is_empty() {
                self.pair.submit_evicts(ended);
            }
        }
        self.perform();
        self.reply_to_demote();
        self.respond_to_drain();
    }

    /// Replies to the `Demote` under way once every store it issued ended.
    pub(super) fn reply_to_demote(&mut self) {
        if self
            .demoting
            .as_ref()
            .is_some_and(|(_, pending, _)| pending.is_empty())
            && let Some((reply, _, demoted)) = self.demoting.take()
        {
            let _ = reply.send(demoted);
        }
    }

    /// The host tier's write policy (SD §4.4 "The write policy"): every block a commit
    /// published of a class with a host tier is offered to the machine to store there, once; a
    /// sliding window's block only when the window still reads it at an aligned boundary of
    /// the request's prompt (the deepest a reissue of the prompt can reuse, and the prompt's
    /// last), so that a later prompt that reuses that boundary finds its window on the host.
    fn offer(&mut self, request: RequestId, blocks: Vec<(usize, usize, Key, usize)>) {
        if self.hosted.is_empty() {
            return;
        }
        let block = self.block_size.max(1);
        let prompt = self.cache.get(&request).map(|entry| entry.prompt.len());
        let boundaries: Vec<usize> = prompt
            .map(|len| vec![len.saturating_sub(1) / block * block, len / block * block])
            .unwrap_or_default();
        for (context, index, key, id) in blocks {
            let Some(&class) = self.contexts.get(context) else {
                continue;
            };
            if !self.hosted.contains(&class) || self.offered.contains(&key) {
                continue;
            }
            let window = self.windows.get(context).copied().unwrap_or(0);
            let end = (index + 1) * block;
            let kept = window == 0
                || boundaries
                    .iter()
                    .any(|&boundary| end <= boundary && end + window > boundary);
            if !kept {
                continue;
            }
            self.offered.insert(key);
            self.take(Input::Store { block: id });
        }
        self.perform();
    }

    /// `Store`: queues the block for a `copy_budget`-paced host-tier `Request::Store` wave grouped
    /// by `(group, class)` ([`Scheduler::flush_stores`]).
    fn store(&mut self, store: Store) {
        let key = Key(store.digest().0);
        // The machine names a group by its index among the scheduler's groups.
        let Some(group) = usize::try_from(store.group())
            .ok()
            .and_then(|index| self.groups.get(index))
            .map(|group| group.id())
        else {
            return;
        };
        let class = self.blocks.class_of(store.block()).unwrap_or(0);
        if let Some((_, pending, _)) = self.demoting.as_mut() {
            pending.insert(key);
        }
        self.storing.insert(key, store);
        self.pending_stores
            .entry((group, class))
            .or_default()
            .push_back(key);
    }

    /// Submits batched `Request::Store` waves within each group's remaining `copy_budget` so
    /// copies start immediately on the next batch instead of queueing thousands of individual
    /// `Store` requests whose copy timeouts expire while waiting behind `copy_budget`.
    pub(super) fn flush_stores(&mut self) {
        /// Upper bound on keys per batched `Request::Store` wave so a near-full host tier only
        /// rejects at most one modest wave on shortage.
        const MAX_STORE_WAVE_KEYS: usize = 64;

        if self.pending_stores.is_empty() {
            return;
        }
        let max_ring_keys = self.pair.max_store_keys();
        let buckets: Vec<(runtime::GroupId, u8)> = self.pending_stores.keys().copied().collect();
        for (group, class) in buckets {
            let block_bytes = self.class_block_bytes(class).max(1);
            let in_flight = self.store_bytes_in_flight.get(&group).copied().unwrap_or(0);
            let remaining = self.budget.copy_budget.saturating_sub(in_flight);
            let by_budget = if in_flight == 0 {
                usize::try_from(remaining / block_bytes)
                    .unwrap_or(usize::MAX)
                    .max(1)
            } else {
                usize::try_from(remaining / block_bytes).unwrap_or(usize::MAX)
            };
            let limit = by_budget.min(max_ring_keys).min(MAX_STORE_WAVE_KEYS);
            if limit == 0 {
                continue;
            }
            let mut keys = Vec::with_capacity(limit);
            let empty = if let Some(queue) = self.pending_stores.get_mut(&(group, class)) {
                while keys.len() < limit {
                    let Some(key) = queue.pop_front() else {
                        break;
                    };
                    keys.push(key);
                }
                queue.is_empty()
            } else {
                true
            };
            if empty {
                self.pending_stores.remove(&(group, class));
            }
            if !keys.is_empty() {
                let wave_bytes = (keys.len() as u64).saturating_mul(block_bytes);
                for &key in &keys {
                    self.store_key_bytes.insert(key, (group, block_bytes));
                }
                let entry = self.store_bytes_in_flight.entry(group).or_default();
                *entry = entry.saturating_add(wave_bytes);
                self.pair.submit(runtime::Request::Store {
                    group,
                    keys,
                    tier: runtime::Medium::Host,
                });
            }
        }
    }

    /// Total device bytes of one block of context class `class`.
    fn class_block_bytes(&self, class: u8) -> u64 {
        self.layout_classes
            .get(usize::from(class))
            .map_or(0, |class| {
                class
                    .pages
                    .iter()
                    .map(|&(bytes, _)| bytes)
                    .fold(0u64, u64::saturating_add)
            })
    }

    /// Applies a completion the queue pair read, after the executor took what it maps.
    pub(super) fn responded(&mut self, request: Option<runtime::Request>, completion: Completion) {
        let Some(request) = request else {
            return self.unsolicited(completion);
        };
        match &request {
            runtime::Request::Detach { owner, .. } => self.detached(*owner),
            // A move's import, answered, has given the old owner's slot row back. An import of
            // another session's lend (a handoff) names a lender that is none of this scheduler's
            // owners.
            runtime::Request::Import { owner, lender, .. } if self.moving.contains_key(owner) => {
                self.detached(lender.owner);
            }
            _ => {}
        }
        // A pin's answer, whatever it is, ends the wait of its request's queued batches: the
        // executor's tables now hold what the pin gave (a refusal ends the request instead).
        let pinned = match &request {
            runtime::Request::Pin { owner, .. } => self.request_of(*owner),
            _ => None,
        };
        if let Some(entry) = pinned.and_then(|id| self.cache.get_mut(&id)) {
            entry.unanswered = entry.unanswered.saturating_sub(1);
        }
        match (&request, completion) {
            (runtime::Request::Grow { .. }, Completion::Place { owner, blocks, .. }) => {
                // The checkpoints the placement gave (an overwritten class's positions past its
                // live page), which the request holds until a commit snapshots them.
                if let Some(entry) = self
                    .request_of(owner)
                    .and_then(|id| self.cache.get_mut(&id))
                {
                    entry.checkpoints.extend(
                        blocks
                            .iter()
                            .filter(|(class, at, _)| *at > 0 && self.overwritten.contains(class))
                            .map(|(class, at, _)| (*class, *at)),
                    );
                }
                self.credited.remove(&owner);
                self.grown(owner);
                if let Some(grow) = self.growing.remove(&owner) {
                    // The placement launches the answer once every reservation is placed: a
                    // paused scheduler forms no batch, so it gives the machine the placement at
                    // `Resume`.
                    if self.paused {
                        self.deferred_places.push(grow);
                        return;
                    }
                    self.take(grow.placed());
                    self.perform();
                }
            }
            (runtime::Request::Grow { items, .. }, Completion::Shortage { owner }) => {
                let owner = owner.or_else(|| items.first().map(|(owner, _)| *owner));
                if let Some(owner) = owner {
                    self.grown(owner);
                }
                if let Some(owner) = owner
                    && let Some(grow) = self.growing.remove(&owner)
                {
                    let credited = self.credited.remove(&owner).unwrap_or_default();
                    let (_, top) = grow.positions();
                    let index = grow.group() as usize;
                    let id = RequestId(grow.request());
                    self.take(grow.short());
                    self.perform();
                    self.relieve(id, index, top, credited, "shortage");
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
                    if let Some(grow) = self.growing.remove(owner) {
                        let credited = self.credited.remove(owner).unwrap_or_default();
                        let id = RequestId(grow.request());
                        let (_, top) = grow.positions();
                        let index = grow.group() as usize;
                        self.take(grow.short());
                        // The pool refuses pages past what an arena holds now: a context within
                        // the growth the arena has outstanding waits for the room, as a shortage
                        // does; with none outstanding, it ends.
                        let writes = self.cache.get(&id).is_none_or(|entry| entry.writes);
                        if cause == runtime::Cause::Size && self.fits(index, top, writes) {
                            short.push((id, index, top, credited));
                            continue;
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
                // An admission's map short of blocks another session evicted is a miss: the
                // request is admitted again without them once every run of the map is
                // answered. Any other short pin ends it.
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
                    owner, class, at, ..
                },
                Completion::Pinned { .. },
            ) => {
                // The run is whole: the request goes on once its map's every run is answered.
                if self.map_answered(*owner, *class, *at) {
                    self.map_settled(*owner);
                }
            }
            (
                runtime::Request::Pin {
                    owner, class, at, ..
                },
                Completion::Refused { cause },
            ) => {
                self.map_answered(*owner, *class, *at);
                if let Some(id) = self.request_of(*owner) {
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
            (runtime::Request::List, completion) => self.listed(completion),
            // The lend took effect: the request ends here, naming the lend, and its owner is the
            // lend's from now on.
            (runtime::Request::Lend { owner, .. }, Completion::Done)
                if !self.lending.contains_key(owner) =>
            {
                // A move's old owner is lent: the new owner imports from it.
                let found = self
                    .moving
                    .iter()
                    .find(|(_, moving)| moving.from == *owner)
                    .map(|(new, moving)| (*new, moving.tables.clone(), moving.migrate.request()));
                if let Some((new, tables, request)) = found {
                    self.pair.lent(*owner);
                    let trace = self
                        .cache
                        .get(&RequestId(request))
                        .map_or(0, |entry| entry.input.trace);
                    self.pair.submit(runtime::Request::Import {
                        owner: new,
                        tables,
                        lender: runtime::Lender {
                            endpoint: None,
                            session: self.session,
                            owner: *owner,
                        },
                        push: false,
                        transport: runtime::transport_code(evoserve::kv::Transport::Nixl),
                        trace,
                    });
                }
            }
            (runtime::Request::Lend { owner, .. }, Completion::Done) => {
                if let Some(lend) = self.lending.remove(owner) {
                    let id = RequestId(lend.request());
                    // The lend holds the committed positions `[0, through)`, which the
                    // continuation's prompt (the record whose tokens were all sent) extends.
                    let tokens = u32::try_from(lend.through()).unwrap_or(u32::MAX);
                    // A drain's lend migrates the request for the drain's cause, so the daemon
                    // routes its continuation as a drain's; a P/D lend hands it off.
                    let cause = if lend.drains() {
                        self.draining
                            .as_ref()
                            .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause)
                    } else {
                        proto::request::MigrationCause::Handoff
                    };
                    if let Some(entry) = self.cache.get_mut(&id) {
                        let lent = proto::request::Lend {
                            endpoint: self.config.storage.clone(),
                            session: self.session,
                            owner: owner.0,
                            tokens,
                            stored: 0,
                        };
                        entry.lent = Some((lent, cause));
                    }
                    tracing::info!(
                        request = id.0,
                        owner = owner.0,
                        tokens,
                        drain = lend.drains(),
                        "a handoff's lend stands"
                    );
                    // A drain's reply waits until the pool tells that this lend ended.
                    if lend.drains()
                        && let Some(drain) = self.draining.as_mut()
                    {
                        drain.lent.insert(*owner);
                    }
                    self.pair.lent(*owner);
                    self.take(lend.taken());
                    self.perform();
                }
            }
            (runtime::Request::Lend { owner, .. }, Completion::Refused { cause })
                if self.lending.contains_key(owner) =>
            {
                if let Some(lend) = self.lending.remove(owner) {
                    let id = RequestId(lend.request());
                    tracing::warn!(
                        request = id.0,
                        ?cause,
                        "the buffer pool refused a lend: the request runs on here"
                    );
                    if let Some(entry) = self.cache.get_mut(&id) {
                        entry.keeps = true;
                    }
                    self.take(lend.refused());
                    self.perform();
                }
            }
            // The import placed and filled the lent positions: the prefill replica's step lands
            // as the request's. Its token past them is the record's own (the continuation
            // carries the token the prefill sampled), unless the lend reaches the record's end.
            // A move's import landed: the copied shared blocks are committed under their keys.
            (runtime::Request::Import { owner, .. }, Completion::Imported { .. })
                if self.moving.contains_key(owner) =>
            {
                let commits: Vec<(u8, u32, Key)> = self.moving[owner]
                    .commits
                    .iter()
                    .map(|(class, at, key, _)| (*class, *at, *key))
                    .collect();
                if commits.is_empty() {
                    self.moved(*owner);
                    return;
                }
                let tokens = u16::try_from(self.block_size).unwrap_or(u16::MAX);
                for (class, at, key) in commits {
                    self.pair.submit(runtime::Request::Commit {
                        owner: *owner,
                        class,
                        at,
                        key,
                        tokens,
                        after: Vec::new(),
                    });
                }
            }
            (runtime::Request::Import { owner, tables, .. }, Completion::Imported { .. }) => {
                let timing = self.import_rooms.remove(owner);
                if let Some(import) = self.importing.remove(owner) {
                    let id = RequestId(import.request());
                    let (_, top) = import.positions();
                    let record = self.cache.get(&id).map_or(0, |entry| entry.prompt.len());
                    let blocks = tables.iter().map(|(_, _, count)| u64::from(*count)).sum();
                    let input = if top < record {
                        // The wait for room, from the import's beginning to its submission, and
                        // the copy, from the submission to the pool's answer, whose stages the
                        // Storage Server's logs of the import break down.
                        let (waited_ms, elapsed_ms) = timing
                            .map(|(_, _, _, began, submitted)| {
                                let submitted = submitted.unwrap_or(began);
                                (
                                    submitted.saturating_duration_since(began).as_millis() as u64,
                                    submitted.elapsed().as_millis() as u64,
                                )
                            })
                            .unwrap_or_default();
                        tracing::info!(
                            request = id.0,
                            blocks,
                            waited_ms,
                            elapsed_ms,
                            "a handoff's import landed"
                        );
                        self.count_import(Some(blocks));
                        // The import wrote the state after the lent positions into each
                        // overwritten context's live page (and, when they cross a block's end,
                        // brought the checkpoint its step's commit holds in place of the one the
                        // admission mapped): the request continues from its live page and
                        // restores no checkpoint. A failed import keeps the restore, since the
                        // request then computes the positions from the mapped prefix's
                        // checkpoint.
                        if let Some(entry) = self.cache.get_mut(&id) {
                            entry.restore = None;
                        }
                        import.imported(Vec::new())
                    } else {
                        self.count_import(None);
                        import.failed()
                    };
                    self.take(input);
                    self.perform();
                }
            }
            (
                runtime::Request::Lend { owner, .. } | runtime::Request::Import { owner, .. },
                Completion::Failed | Completion::Refused { .. },
            ) if !self.lending.contains_key(owner) && !self.importing.contains_key(owner) => {
                // A move whose lend or import failed leaves the request without its positions on
                // the new group: it ends.
                let found = self
                    .moving
                    .iter()
                    .find(|(new, moving)| **new == *owner || moving.from == *owner)
                    .map(|(new, moving)| (*new, moving.migrate.request()));
                if let Some((new, request)) = found {
                    self.moving.remove(&new);
                    if let Some(entry) = self.cache.get_mut(&RequestId(request)) {
                        entry.moving = false;
                    }
                    self.refuse(
                        RequestId(request),
                        "the buffer pool could not copy the request's positions to another group"
                            .to_owned(),
                    );
                    self.perform();
                } else {
                    tracing::warn!(?request, "the buffer pool refused a request");
                }
            }
            // The pool found no room for the import's pages and gave it up whole: it waits for
            // the room again rather than fail, since what holds it off is room, not the copy.
            (runtime::Request::Import { owner, .. }, Completion::Shortage { .. })
                if self.importing.contains_key(owner) =>
            {
                self.import_short(*owner);
            }
            (
                runtime::Request::Import { owner, .. },
                Completion::Failed | Completion::Refused { .. },
            ) => {
                self.import_rooms.remove(owner);
                if let Some(import) = self.importing.remove(owner) {
                    tracing::warn!(
                        request = import.request(),
                        "the import of a lend failed: the request computes its prompt here"
                    );
                    self.count_import(None);
                    self.take(import.failed());
                    self.perform();
                }
            }
            (runtime::Request::Evict { keys: asked }, Completion::Evicted { keys }) => {
                // The machine forgot every key it granted. A key the pool kept is still retained
                // by a release that waits for the batches it was stamped behind: it is evicted
                // again once they complete, so that its pages return to the grows.
                let evicted: HashSet<storage::Key> = keys.iter().copied().collect();
                let kept: Vec<storage::Key> = asked
                    .iter()
                    .filter(|key| !evicted.contains(key))
                    .copied()
                    .collect();
                self.count_evicted(keys.len());
                for key in &keys {
                    self.asked_idle.remove(key);
                }
                if !kept.is_empty() {
                    let idle = self.groups.iter().all(|group| group.in_flight == 0);
                    if idle {
                        // Nothing is in flight: every stamp a release waits for has completed,
                        // and the pool reads the groups' completed words before the requests of
                        // its next turn, so a key asked again now finds its releases done. Each
                        // key is asked so once per batch completed or places freed; one kept
                        // again after it is set aside for the next of those ([`Scheduler::aside`]).
                        let (again, waiting): (Vec<storage::Key>, Vec<storage::Key>) = kept
                            .into_iter()
                            .partition(|key| !self.asked_idle.contains(key));
                        if !waiting.is_empty() {
                            tracing::warn!(
                                kept = ?waiting,
                                "the buffer pool kept blocks the machine gave up with nothing in \
                                 flight; they wait for a completed batch or freed places"
                            );
                            self.aside.extend(waiting);
                        }
                        if !again.is_empty() {
                            self.asked_idle.extend(again.iter().copied());
                            self.pair.submit_evicts(again);
                        }
                    } else {
                        self.kept.extend(kept);
                    }
                }
                // A drain waits for the kept blocks before its shrink to nothing.
                self.retry_drain_shrink();
                self.respond_to_drain();
            }
            (runtime::Request::Resize { arena, .. }, Completion::Resized { bytes }) => {
                self.allocator.resized(*arena, bytes);
                self.resized(*arena, bytes);
            }
            (_, Completion::Refused { cause }) => {
                tracing::warn!(?request, ?cause, "the buffer pool refused a request");
            }
            _ => {}
        }
        if pinned.is_some() {
            for index in 0..self.groups.len() {
                self.submit_queued(index);
            }
        }
    }

    /// A completion the pool wrote of its own: the allocator's question, a move, places freed,
    /// the end of a lend.
    fn unsolicited(&mut self, completion: Completion) {
        let answers = match completion {
            Completion::Ask {
                question,
                migrate,
                demands,
                held,
            } => {
                let read = service::span::now();
                let inputs = self.inputs();
                self.schedule.serve(inputs);
                let owners = &self.owners_index();
                let answers = self
                    .allocator
                    .answer((question, migrate), &demands, held, |owner| {
                        owners.get(&owner).copied()
                    });
                super::spans::answered(question, &demands, read);
                answers
            }
            Completion::Freed { pages } => {
                let answers = self.allocator.freed(&pages);
                // A shrinking drain gives back, and each bound shrinks its region toward it,
                // what the freed places leave unheld.
                self.give_back();
                self.approach_bounds(true);
                // Freed places may be the last holder of a kept block letting go or the last
                // retiring page a shrinking drain waits on before its final shrink to zero.
                self.asked_idle.clear();
                self.evict_kept();
                self.retry_drain_shrink();
                self.respond_to_drain();
                answers
            }
            Completion::Move { page, to, .. } => {
                self.allocator.moving(&page, &to);
                Ok(Vec::new())
            }
            // A drain's lend ended: the loop's next `respond_to_drain` sees it. The end of any
            // other lend (P/D, a group move's) changes nothing here.
            Completion::Returned { owner } => {
                if let Some(drain) = self.draining.as_mut() {
                    drain.lent.remove(&owner);
                }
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

    /// Every owner's request.
    fn owners_index(&self) -> HashMap<OwnerId, RequestId> {
        self.cache
            .iter()
            .filter_map(|(id, entry)| entry.owner.map(|(owner, _)| (owner, *id)))
            .collect()
    }

    /// The request `owner` acts for.
    fn request_of(&self, owner: OwnerId) -> Option<RequestId> {
        self.cache
            .iter()
            .find(|(_, entry)| entry.owner.is_some_and(|(known, _)| known == owner))
            .map(|(id, _)| *id)
    }

    /// Ends request `id`, a prerequisite of whose step the pool refused, with an error: the
    /// machine ends it as cancelled, and the terminal reports the refusal.
    fn refuse(&mut self, id: RequestId, message: String) {
        tracing::warn!(request = id.0, %message, "a request's prerequisite was refused: it ends");
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.terminal.get_or_insert(Event::Error { message });
        }
        self.take(Input::Cancelled { request: id.0 });
    }

    /// Request `id`'s reservation through `top` on group `index` found no room. A request whose
    /// contexts need more pages through `top` than the group's arenas reach
    /// ([`Scheduler::reach`]) can never be placed: one whose prompt does ends with an error, as a pool refuses
    /// pages past its size, and one whose decode outgrew the cache ends where it is full
    /// (`CacheCapacity`), as does a decoding request alone on its group that nothing gives way
    /// to while no growth is outstanding (with growth outstanding it waits for the room).
    /// Otherwise the
    /// schedule's `preempt`, lent the group's requests that can give way
    /// (`Serving::preemptible`) and the published blocks, names what gives way, in its order.
    /// What gives way is counted in the bytes it frees per arena: a block its class's pages, a
    /// request the pages it holds. A block is offered to the machine (`Input::Reclaim`, granted
    /// when no request of the group holds it) until the freed bytes cover the step's lack
    /// ([`Scheduler::step_lack`]) and one step's room beside it ([`Scheduler::step_reserve`]),
    /// so that the next steps do not each fall short by a block; a request is preempted
    /// (`Input::Preempt`), giving every position it holds back, only while the lack itself is
    /// uncovered, and waits to be admitted again by a decision that names it, once its group
    /// has room ([`Scheduler::readmit`]).
    ///
    /// `answer` names what the pool answered the request's `Grow` with (`Shortage`, or a
    /// refusal for size), which the shortage's record states. `credited` is the bytes per arena
    /// other requests of the group gave back by giving way while that `Grow` waited for its
    /// answer ([`Scheduler::credit_given_way`]): the pool answered without them, so they count
    /// as freed, and a lack they cover names no further victim (two requests short at once give
    /// up one of them, not both).
    fn relieve(
        &mut self,
        id: RequestId,
        index: usize,
        top: usize,
        credited: HashMap<u32, u64>,
        answer: &'static str,
    ) {
        // A request whose decode outgrew the whole cache ends where the cache is full: its next
        // step needs more pages than the group's arenas hold at all.
        let decoding = self
            .serving
            .view(id.0)
            .is_some_and(|view| view.computed >= view.prompt);
        let writes = self.cache.get(&id).is_none_or(|entry| entry.writes);
        self.record_shortage(id, (index, top, writes), answer);
        if !self.fits(index, top, writes) && decoding {
            self.end_at_capacity(id);
            return;
        }
        if let Some((arena, need, size)) = self.shortfall(index, top, writes) {
            self.refuse(
                id,
                format!(
                    "the arenas of worker group {index} cannot hold the pages of a \
                     {top}-position context ({need} bytes of arena {arena}, which reaches \
                     {size}): {:?}",
                    runtime::Cause::Size
                ),
            );
            self.perform();
            return;
        }

        // The step's lack in bytes per arena: the pages its `Grow` places past what the request
        // holds, of every class, so a recurrent state's checkpoint page counts beside the
        // appended blocks; a load lacks the blocks the pool found no room for.
        let loading = self
            .loading
            .iter()
            .find(|loading| RequestId(loading.load.request()) == id);
        let lack = match loading {
            Some(loading) => {
                Self::scaled(&self.block_bytes(index), self.load_lacks(loading).max(1))
            }
            None => {
                let held = self.serving.view(id.0).map_or(0, |view| view.computed);
                self.step_lack(index, (held, top), writes)
            }
        };
        // What the relief evicts of the cached blocks no request holds: the lack and the room
        // one step of the group takes beside it ([`Scheduler::step_reserve`]), so that the
        // steps after it place their pages without a shortage of their own. Running requests
        // give way for the lack alone.
        let target = Self::summed(&lack, &self.step_reserve(index));

        // The group's loads under way: each request loading there, the bytes per arena its
        // placed pages hold and whether it gives way already ([`Scheduler::yield_load`]).
        let block_bytes = self.block_bytes(index);
        let loads: HashMap<RequestId, (HashMap<u32, u64>, bool)> = self
            .loading_in(index)
            .map(|loading| {
                let request = RequestId(loading.load.request());
                let placed = Self::scaled(&block_bytes, self.load_placed(loading));
                (request, (placed, loading.yielding))
            })
            .collect();
        // The bytes per arena a running request's pages hold through its computed positions.
        let held_bytes = |request: RequestId| {
            let computed = self.serving.view(request.0).map_or(0, |view| view.computed);
            let writes = self.cache.get(&request).is_none_or(|entry| entry.writes);
            self.needs(index, computed, writes).unwrap_or_default()
        };
        // The requests already giving way free their pages once their steps end, and the loads
        // giving way once their copies in flight end: the request waits for them rather than
        // take more victims than its step lacks.
        let mut freed: HashMap<u32, u64> = credited;
        for request in &self.yielding {
            if self.homes.get(request) == Some(&index) {
                freed = Self::summed(&freed, &held_bytes(*request));
            }
        }
        for (placed, _) in loads.values().filter(|(_, yielding)| *yielding) {
            freed = Self::summed(&freed, placed);
        }
        if Self::covers(&freed, &lack) {
            self.adjust_credited(index, id, &HashMap::new(), &lack);
            return;
        }
        // Every running request of the group can give way, the short one too unless it runs
        // alone there (its own pages are all it would free): one with a step in flight is
        // preempted once that step ends ([`Scheduler::preempt_yielding`]). So can each request
        // loading there, ranked by the schedule as any request: a load holds the pages placed
        // for it while its request is no running one, and loads that each held part of the
        // room would otherwise wait for one another for ever, or a load would take the room of
        // a request that runs ahead of it in the schedule's order.
        let alone = self.groups.get(index).is_some_and(|group| group.held <= 1);
        // While the group's arena has growth outstanding, the growth brings the room: no running
        // request gives way for it, only cached blocks no request holds.
        let growing = self.below_reach(index);
        let preempted_now = self.serving.preempted();
        let mut lent: Vec<(RequestId, HashMap<u32, u64>)> = self
            .homes
            .iter()
            .filter(|(request, home)| {
                !growing
                    && **home == index
                    && !(alone && **request == id)
                    && !self.yielding.contains(request)
                    && !preempted_now.contains(&request.0)
                    && self.serving.view(request.0).is_some()
            })
            .map(|(request, _)| (*request, held_bytes(*request)))
            .collect();
        lent.extend(
            loads
                .iter()
                .filter(|(request, (_, yielding))| {
                    !growing && !*yielding && !(alone && **request == id)
                })
                .map(|(request, (placed, _))| (*request, placed.clone())),
        );
        lent.sort_unstable_by_key(|(request, _)| request.0);
        let contexts = self.serving.contexts();
        let blocks: Vec<(usize, Block)> = self
            .blocks
            .keys
            .iter()
            .filter_map(|(&id, (key, _, published))| {
                let at = evoserve::time::Instant::from_nanos(registry::clock::at(*published));
                let holders =
                    u32::try_from(contexts.holder_count(index, &evoserve_core::key::Key(key.0)))
                        .unwrap_or(u32::MAX);
                if growing && holders > 0 {
                    return None;
                }
                let lent = Block::new(
                    BlockId(id as u64),
                    holders,
                    at,
                    u32::try_from(self.block_size).unwrap_or(u32::MAX),
                );
                Some((id, lent))
            })
            .collect();
        // Nothing gives way. With growth outstanding the request waits for the room it brings.
        // Otherwise a request alone on its group has the whole cache, and what it lacks is held
        // outside it (another epoch's memory, which no growth is coming from): a decoding one
        // ends where the cache is full, and a prompt is refused for size, rather than wait for
        // room nothing will free.
        if lent.is_empty() && blocks.is_empty() {
            // A shortage answered before the arena grew, which finds room now, asks again; so
            // does one while room is returning: pages a release gave up wait for the batches it
            // was stamped behind, and blocks the pool kept wait for their release's retirement
            // ([`Scheduler::returning`]). The request is decided once nothing returns.
            if alone && !growing && !self.returning() && !self.free_holds(index, top, writes) {
                if decoding {
                    self.end_at_capacity(id);
                } else {
                    self.refuse(
                        id,
                        format!(
                            "the arenas of worker group {index} hold no room for a \
                             {top}-position context, nothing gives way and no growth is \
                             outstanding: {:?}",
                            runtime::Cause::Size
                        ),
                    );
                    self.perform();
                }
            }
            return;
        }

        // Each published block's pages: its class's page bytes in the arena the class's pages
        // of the group lie in.
        let block_pages: HashMap<usize, (u32, u64)> = self
            .serving
            .contexts()
            .shared_blocks(index)
            .into_iter()
            .filter_map(|(_, shared)| {
                let class = *self.contexts.get(shared.ctx)?;
                Some((shared.id?, self.class_pages(index, class)?))
            })
            .collect();
        let views = lent
            .iter()
            .map(|(request, _)| View::new(ViewId(request.0), Some(index)))
            .collect();
        let (ids, lent_blocks): (Vec<usize>, Vec<Block>) = blocks.into_iter().unzip();
        let inputs = self.inputs();
        self.schedule.serve(inputs);
        let positions = u32::try_from(top).unwrap_or(u32::MAX);
        let victims =
            match self
                .schedule
                .preempt(views, lent_blocks, Shortage::new(index, positions))
            {
                Ok(victims) => victims,
                Err(fault) => return self.schedule_failed(fault),
            };
        self.shortages.insert(index);

        let mut evicted = false;
        let mut preempted = false;
        let mut yielding = false;
        let mut self_gave_way = false;
        let mut evicted_bytes: HashMap<u32, u64> = HashMap::new();
        let mut preempted_bytes: HashMap<u32, u64> = HashMap::new();
        for victim in victims {
            if Self::covers(&freed, &target) {
                break;
            }
            match victim {
                Err(position) => {
                    let Some(&block) = ids.get(position) else {
                        continue;
                    };
                    // A block of an arena that lacks nothing frees no room the step needs.
                    let pages = block_pages.get(&block).copied();
                    if pages.is_some_and(|(arena, _)| !target.contains_key(&arena)) {
                        continue;
                    }
                    if self.reclaim(block) {
                        evicted = true;
                        if let Some((arena, bytes)) = pages {
                            *freed.entry(arena).or_default() += bytes;
                            *evicted_bytes.entry(arena).or_default() += bytes;
                        }
                    }
                }
                Ok(position) => {
                    // A running request gives way for what the step lacks, never for the
                    // reserve: the cached blocks before it already freed what they could.
                    if Self::covers(&freed, &lack) {
                        break;
                    }
                    if let Some((request, bytes)) = lent.get(position) {
                        let request = *request;
                        if loads.contains_key(&request) {
                            self.yield_load(request);
                            yielding = true;
                        } else if self.serving.preemptible().contains(&request.0) {
                            self.preempt(request);
                            preempted_bytes = Self::summed(&preempted_bytes, bytes);
                            preempted = true;
                        } else {
                            self.yielding.insert(request);
                            yielding = true;
                        }
                        // The short request giving way itself needs no room any more.
                        if request == id {
                            self_gave_way = true;
                            break;
                        }
                        freed = Self::summed(&freed, bytes);
                    }
                }
            }
        }
        // Share the bytes reclaimed or preempted in this wave with concurrent unanswered `Grow`s on
        // the same group, deducting what `id` itself needs to retry so concurrent shortages neither
        // cascade-evict nor double-count a small eviction.
        let newly_freed = Self::summed(&evicted_bytes, &preempted_bytes);
        if !newly_freed.is_empty() || Self::covers(&freed, &lack) {
            let empty = HashMap::new();
            let consumed = if self_gave_way { &empty } else { &lack };
            self.adjust_credited(index, id, &newly_freed, consumed);
        }
        if !evicted && !preempted && !yielding {
            // What holds the group's memory when nothing gives way: the arenas' bytes held
            // against their sizes, the requests the group holds and the published blocks.
            let arenas: Vec<(u32, u64, u64)> = self
                .context_arenas()
                .into_iter()
                .map(|arena| {
                    let (held, size) = self.allocator.usage(arena);
                    (arena, held, size)
                })
                .collect();
            tracing::warn!(
                request = id.0,
                group = index,
                top,
                held_requests = self.groups.get(index).map_or(0, |group| group.held),
                published = self.blocks.keys.len(),
                ?arenas,
                "a shortage found nothing that gives way"
            );
            // A bound outstanding on the group's arenas returns their room to the request at its
            // deadline at the latest ([`Scheduler::expire_bounds`]): the request waits for it.
            if alone && decoding && !self.bounded(index) {
                self.end_at_capacity(id);
                return;
            }
        }
        if preempted {
            self.reclaim_unheld(index);
        }
        self.perform();
        self.flush_evicts();
    }

    /// The arena class `class`'s pages lie in on group `index`, and the bytes of one block of
    /// it: the sum of its page shapes. `None` for a class the group places nowhere.
    fn class_pages(&self, index: usize, class: u8) -> Option<(u32, u64)> {
        let group = self.groups.get(index)?;
        let region = *group.regions(class).first()?;
        let shape = self.layout_classes.get(usize::from(class))?;
        let bytes = shape.pages.iter().map(|(bytes, _)| *bytes).sum();
        Some((self.arena(region), bytes))
    }

    /// The bytes per arena of one block of positions of every appended context on group
    /// `index`: what a block of a request's record takes across its appended classes.
    fn block_bytes(&self, index: usize) -> HashMap<u32, u64> {
        let mut bytes: HashMap<u32, u64> = HashMap::new();
        for &class in &self.contexts {
            if self.overwritten.contains(&class) {
                continue;
            }
            if let Some((arena, each)) = self.class_pages(index, class) {
                *bytes.entry(arena).or_default() += each;
            }
        }
        bytes
    }

    /// The bytes per arena a step through `top` of a request holding `held` computed positions
    /// on group `index` places: each appended context's blocks past the held ones (a sliding
    /// window's at most those its window reads and the block it writes), at least one block,
    /// and, for a request that `writes` the cache, the checkpoint page each overwritten context
    /// takes where the step crosses a block's end. An upper bound: a step that crosses no
    /// block's end places no checkpoint, and such a step is rarely short.
    fn step_lack(
        &self,
        index: usize,
        (held, top): (usize, usize),
        writes: bool,
    ) -> HashMap<u32, u64> {
        let block = self.block_size.max(1);
        let lacking = top.div_ceil(block).saturating_sub(held / block).max(1);
        let mut lack: HashMap<u32, u64> = HashMap::new();
        for (context, &class) in self.contexts.iter().enumerate() {
            let Some((arena, each)) = self.class_pages(index, class) else {
                continue;
            };
            let blocks = if self.overwritten.contains(&class) {
                usize::from(writes)
            } else {
                let window = self.windows.get(context).copied().unwrap_or(0);
                if window == 0 {
                    lacking
                } else {
                    lacking.min(window.div_ceil(block) + 1)
                }
            };
            *lack.entry(arena).or_default() += each.saturating_mul(blocks as u64);
        }
        lack
    }

    /// The bytes per arena one step of group `index` may place (SD §4.5, as main's victim
    /// reserve states it): per class, the blocks of the step's tokens and
    /// [`LOW_WATERMARK`] blocks per running request of an appended context, and a checkpoint
    /// page per running request of an overwritten one.
    fn step_reserve(&self, index: usize) -> HashMap<u32, u64> {
        let block = self.block_size.max(1);
        let running = self
            .groups
            .get(index)
            .map_or(0, |group| usize::try_from(group.held).unwrap_or(usize::MAX));
        let tokens = usize::try_from(self.budget.tokens).unwrap_or(usize::MAX);
        let mut reserve: HashMap<u32, u64> = HashMap::new();
        for &class in &self.contexts {
            let Some((arena, each)) = self.class_pages(index, class) else {
                continue;
            };
            let blocks = if self.overwritten.contains(&class) {
                running
            } else {
                tokens
                    .div_ceil(block)
                    .saturating_add(LOW_WATERMARK.saturating_mul(running))
            };
            *reserve.entry(arena).or_default() += each.saturating_mul(blocks as u64);
        }
        reserve
    }

    /// `bytes` per arena, `count` times.
    fn scaled(bytes: &HashMap<u32, u64>, count: usize) -> HashMap<u32, u64> {
        bytes
            .iter()
            .map(|(&arena, &each)| (arena, each.saturating_mul(count as u64)))
            .collect()
    }

    /// The per-arena sum of `one` and `other`.
    fn summed(one: &HashMap<u32, u64>, other: &HashMap<u32, u64>) -> HashMap<u32, u64> {
        let mut sum = one.clone();
        for (&arena, &bytes) in other {
            let entry = sum.entry(arena).or_default();
            *entry = entry.saturating_add(bytes);
        }
        sum
    }

    /// Whether `freed` holds at least `need`'s bytes in every arena `need` names.
    fn covers(freed: &HashMap<u32, u64>, need: &HashMap<u32, u64>) -> bool {
        need.iter()
            .all(|(arena, &bytes)| freed.get(arena).copied().unwrap_or(0) >= bytes)
    }

    /// The pages of `arenas` that the published blocks no running request holds take, summed
    /// over the groups: what a shortage gives up before any request gives way
    /// ([`Scheduler::relieve`]), and so room for a request admitted now
    /// (`proto::report::Pages::reclaimable`). A page is a part of its arena, as the report's
    /// used pages count it; a block takes the parts its class's page shapes fill.
    pub(super) fn reclaimable_pages(&self, arenas: &[u32]) -> u64 {
        let contexts = self.serving.contexts();
        let mut pages: u64 = 0;
        for (index, group) in self.groups.iter().enumerate() {
            for (ctx, &class) in self.contexts.iter().enumerate() {
                let unheld = contexts.unheld_named_count(index, ctx) as u64;
                if unheld == 0 {
                    continue;
                }
                let Some(&region) = group.regions(class).first() else {
                    continue;
                };
                let arena = self.arena(region);
                if !arenas.contains(&arena) {
                    continue;
                }
                let Some(shape) = self.layout_classes.get(usize::from(class)) else {
                    continue;
                };
                let bytes: u64 = shape.pages.iter().map(|(bytes, _)| *bytes).sum();
                let part = self.part_bytes.get(&arena).copied().unwrap_or(0).max(1);
                pages = pages.saturating_add(unheld.saturating_mul(bytes.div_ceil(part)));
            }
        }
        pages
    }

    /// Reclaims the published blocks of group `index` no running request holds: a preempted
    /// request's blocks give way too, so that its resumption finds the room the shortage took
    /// rather than its own blocks.
    fn reclaim_unheld(&mut self, index: usize) {
        let contexts = self.serving.contexts();
        let unheld: Vec<usize> = self
            .blocks
            .keys
            .iter()
            .filter(|(_, (key, ..))| {
                contexts.holder_count(index, &evoserve_core::key::Key(key.0)) == 0
            })
            .map(|(&id, _)| id)
            .collect();
        for block in unheld {
            self.reclaim(block);
        }
    }

    /// Preempts each request giving way ([`Scheduler::yielding`]) whose steps in flight ended,
    /// and forgets one that ended meanwhile. Its group resumes nothing in this step, as in the
    /// step of a shortage that preempted at once.
    pub(super) fn preempt_yielding(&mut self) {
        if self.yielding.is_empty() {
            return;
        }
        let preemptible = self.serving.preemptible();
        let mut yielding: Vec<RequestId> = self.yielding.iter().copied().collect();
        yielding.sort_unstable_by_key(|request| request.0);
        for request in yielding {
            if self.serving.view(request.0).is_none()
                || self.serving.preempted().contains(&request.0)
            {
                self.yielding.remove(&request);
                continue;
            }
            if !preemptible.contains(&request.0) {
                continue;
            }
            self.yielding.remove(&request);
            // The bytes per arena its pages hold, which its preemption gives back.
            let home = self.homes.get(&request).copied();
            let bytes = home.map(|home| {
                let computed = self.serving.view(request.0).map_or(0, |view| view.computed);
                let writes = self.cache.get(&request).is_none_or(|entry| entry.writes);
                self.needs(home, computed, writes).unwrap_or_default()
            });
            self.preempt(request);
            if let (Some(home), Some(bytes)) = (home, bytes) {
                self.adjust_credited(home, request, &bytes, &HashMap::new());
                self.shortages.insert(home);
                self.reclaim_unheld(home);
            }
        }
        self.perform();
        self.flush_evicts();
    }

    /// Updates the pending-relief credit ([`Scheduler::credited`]) of every unanswered reservation
    /// of another request on group `index` after a shortage or yielding preemption freed `added`
    /// bytes per arena and claimed `consumed` bytes for its own retry: each waiting reservation
    /// receives `(credit + added).saturating_sub(consumed)` per arena.
    fn adjust_credited(
        &mut self,
        index: usize,
        exclude: RequestId,
        added: &HashMap<u32, u64>,
        consumed: &HashMap<u32, u64>,
    ) {
        let waiting: Vec<OwnerId> = self
            .growing
            .iter()
            .filter(|(_, grow)| grow.group() as usize == index && grow.request() != exclude.0)
            .map(|(owner, _)| *owner)
            .collect();
        for owner in waiting {
            let credit = self.credited.entry(owner).or_default();
            for (&arena, &bytes) in added {
                let entry = credit.entry(arena).or_default();
                *entry = entry.saturating_add(bytes);
            }
            for (&arena, &bytes) in consumed {
                if let Some(entry) = credit.get_mut(&arena) {
                    *entry = entry.saturating_sub(bytes);
                }
            }
        }
    }

    /// Ends request `id` where the cache is full (`FinishReason::CacheCapacity`), its committed
    /// tokens sent.
    fn end_at_capacity(&mut self, id: RequestId) {
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.cancelled = Some(FinishReason::CacheCapacity);
        }
        self.take(Input::Cancelled { request: id.0 });
        self.perform();
    }

    /// Offers published block `block` to the machine for reclaim; whether it was granted (no
    /// request of its group holds it), and queued for batched eviction.
    fn reclaim(&mut self, block: usize) -> bool {
        let granted = self.granted;
        self.take(Input::Reclaim { block });
        self.perform();
        self.granted > granted
    }

    /// Records a shortage of request `id` for a `top`-position context on group `index`, of a
    /// request that `writes` the cache or not, which the pool `answer`ed: each arena the context
    /// takes pages of with the bytes they need, the bytes held there and the bytes it holds, and
    /// the published blocks the scheduler knows, held by a request or not. Observation only: it
    /// keeps nothing and decides nothing.
    fn record_shortage(
        &self,
        id: RequestId,
        (index, top, writes): (usize, usize, bool),
        answer: &str,
    ) {
        let arenas: Vec<(u32, u64, u64, u64)> = self
            .needs(index, top, writes)
            .into_iter()
            .flatten()
            .map(|(arena, need)| {
                let (held, bytes) = self.allocator.usage(arena);
                (arena, need, held, bytes)
            })
            .collect();
        let contexts = self.serving.contexts();
        let held_blocks = self
            .blocks
            .keys
            .values()
            .filter(|(key, ..)| contexts.holder_count(index, &evoserve_core::key::Key(key.0)) > 0)
            .count();
        tracing::warn!(
            request = id.0,
            group = index,
            top,
            answer,
            // Per arena: its number, the bytes the context needs there, those held, its bytes.
            ?arenas,
            published = self.blocks.keys.len(),
            published_held = held_blocks,
            published_unheld = self.blocks.keys.len() - held_blocks,
            running = self.groups.get(index).map_or(0, |group| group.held),
            "a request's pages found no room"
        );
    }

    /// Whether group `index`'s arenas hold the pages a request's contexts need through `top`
    /// positions at their reach ([`Scheduler::reach`]), were nothing else placed there:
    /// each appended context's blocks through `top`
    /// (a sliding window's only those its window reads, and the block it writes), and each
    /// overwritten context's pages ([`Scheduler::needs`]), summed per arena.
    fn fits(&self, index: usize, top: usize, writes: bool) -> bool {
        self.groups.get(index).is_some() && self.shortfall(index, top, writes).is_none()
    }

    /// The arena of group `index` that cannot hold the pages of a `top`-position context of a
    /// request that `writes` the cache or not ([`Scheduler::fits`]), with the bytes those pages
    /// need and the bytes the arena holds; `None` when every arena holds them.
    fn shortfall(&self, index: usize, top: usize, writes: bool) -> Option<(u32, u64, u64)> {
        self.shortfall_of(self.needs(index, top, writes)?)
    }

    /// Whether room may still return to the scheduler's arenas: a batch is in flight, behind
    /// which the pages a release gave up retire; the pool owes a response, a release's or a
    /// placement's among them; or blocks the pool kept wait to be evicted again
    /// ([`Scheduler::kept`]). Each ends: the batches return, the pool answers, the kept blocks'
    /// releases retire.
    fn returning(&self) -> bool {
        self.groups
            .iter()
            .any(|group| group.in_flight > 0 || !group.queued.is_empty())
            || self.pair.owes()
            || !self.kept.is_empty()
    }

    /// Whether the free bytes of group `index`'s arenas, what they hold now less what is held
    /// there, take the pages of a `top`-position context of a request that `writes` the cache or
    /// not: a shortage answered before the arena grew finds room once it did.
    fn free_holds(&self, index: usize, top: usize, writes: bool) -> bool {
        self.needs(index, top, writes).is_some_and(|needs| {
            needs.into_iter().all(|(arena, need)| {
                let (held, bytes) = self.allocator.usage(arena);
                need <= bytes.saturating_sub(held)
            })
        })
    }

    /// The bytes the pages of a `top`-position context of a request that `writes` the cache or
    /// not take in each arena of group `index` ([`Scheduler::fits`]); `None` for no such group.
    fn needs(&self, index: usize, top: usize, writes: bool) -> Option<HashMap<u32, u64>> {
        let group = self.groups.get(index)?;
        let block = self.block_size.max(1);
        let mut needs: HashMap<u32, u64> = HashMap::new();
        for (context, &class) in self.contexts.iter().enumerate() {
            let Some(shape) = self.layout_classes.get(usize::from(class)) else {
                continue;
            };
            let Some(&arena) = group.regions(class).first() else {
                continue;
            };
            let bytes: u64 = shape.pages.iter().map(|(bytes, _)| *bytes).sum();
            let blocks = match shape.context {
                Some(runtime::Context::Appended { .. }) => {
                    let window = self.windows.get(context).copied().unwrap_or(0);
                    let all = top.div_ceil(block);
                    if window == 0 {
                        all
                    } else {
                        all.min(window.div_ceil(block) + 1)
                    }
                }
                // The live page and the one checkpoint the request holds at a time: the one its
                // admission mapped, or the one its last commit took, which gives up the
                // checkpoints taken before it to the cache (`Contexts` `Commit`). A request that
                // writes also holds the checkpoint each step in flight writes where it crosses a
                // block's end, in a page the step's `Grow` placed: at most one per step, and at
                // most `call_window` steps in flight. A prompt's length therefore adds no page of
                // an overwritten context.
                Some(runtime::Context::Overwritten) if writes => {
                    2 + group.capacity.call_window as usize
                }
                Some(runtime::Context::Overwritten) => 2,
                None => 0,
            };
            let need = needs.entry(self.arena(arena)).or_default();
            *need = need.saturating_add(bytes.saturating_mul(blocks as u64));
        }
        Some(needs)
    }

    /// The first arena of `needs` (bytes by arena) that reaches fewer bytes than needed, as
    /// `(arena, needed, reach)`: what a refusal for size states. An arena with growth outstanding
    /// holds fewer bytes now than it reaches: a context within its reach waits for the room
    /// ([`Scheduler::reach`]).
    fn shortfall_of(&self, needs: HashMap<u32, u64>) -> Option<(u32, u64, u64)> {
        let mut needs: Vec<(u32, u64)> = needs.into_iter().collect();
        needs.sort_unstable();
        needs.into_iter().find_map(|(arena, need)| {
            let reach = self.reach(arena);
            (need > reach).then_some((arena, need, reach))
        })
    }

    /// Whether group `index`'s arenas hold the pages of a `top`-position context of a request
    /// that `writes` the cache or not at the size their regions are numbered to, or at what they
    /// reach now when that is more ([`Scheduler::fits`]).
    fn numbered_holds(&self, index: usize, top: usize, writes: bool) -> bool {
        self.needs(index, top, writes).is_some_and(|needs| {
            needs.into_iter().all(|(arena, need)| {
                let numbered = self.numbered_bytes.get(&arena).copied().unwrap_or(0);
                need <= self.reach(arena).max(numbered)
            })
        })
    }

    /// The bytes arena `arena` reaches: what it holds now, or, while it has growth outstanding
    /// (`Message::Growing`), what that growth brings it to when that is more. Growth is finite and
    /// known: the engine creating segments, or the memory of the deployment's other epochs
    /// returning to the quota as they drain; an arena below its numbering with none, as after a
    /// warm give-back that stays, reaches what it holds. A bound outstanding (`Message::Bound`)
    /// lowers what the arena places pages within, not what it reaches: no request is refused for
    /// size, or ended at capacity, for a bound that its own pages may still be holding off.
    fn reach(&self, arena: u32) -> u64 {
        let held = self.allocator.bytes(arena);
        self.growth.get(&arena).copied().unwrap_or(held).max(held)
    }

    /// Whether an arena of group `index` holds fewer bytes now than it reaches through growth
    /// outstanding ([`Scheduler::reach`]): a request it cannot hold now waits for the room.
    fn below_reach(&self, index: usize) -> bool {
        let Some(group) = self.groups.get(index) else {
            return false;
        };
        self.contexts.iter().any(|&class| {
            group.regions(class).first().is_some_and(|&region| {
                let arena = self.arena(region);
                self.allocator.bytes(arena) < self.reach(arena)
            })
        })
    }

    /// Preempts request `id`: the machine takes every position it holds back (its cells
    /// released to the pool) and it waits, its slot and entry kept, until a decision admits it
    /// again ([`Scheduler::readmit`]). An answer held about it is dropped: the machine answers no
    /// question about a preempted request.
    fn preempt(&mut self, id: RequestId) {
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.held = None;
        }
        self.take(Input::Preempt { request: id.0 });
        if self.serving.preempted().contains(&id.0) {
            self.preempted.insert(id);
            self.count_preempted();
        }
    }

    /// Resumes the preempted requests a decision's answer `named`, in the order it named them,
    /// each on its own group, while that group has room for its whole record, free or held by
    /// published blocks no running request holds, beyond the room the group's other running
    /// requests and loads under way are still to take ([`Scheduler::spare_positions`], the rule
    /// a waiting load starts by); the first that does not fit waits,
    /// and those named after it with it, as the base admits waiting requests "until the first
    /// whose memory it cannot place" (`Schedule::pick`). The schedule's order is the order of
    /// admission: one that gives way lowest priority first and admits highest priority first
    /// resumes a request given up for its low priority after every request of higher priority
    /// that waits with it.
    ///
    /// The room a resumed request is promised is the room it finds: the scheduler's machine
    /// assumes that a resumed request eventually gets the positions it computes again (its
    /// progress obligation), and two requests resumed into room only one of them fits would
    /// each fall short, give way to the other and be resumed again, for ever. So a request is
    /// resumed only into what the running requests of its group, those resumed before it among
    /// them, and its loads under way do not still need: the positions of their records they have
    /// not reserved or loaded, and those their `Grow`s reserved that the pool has not placed yet.
    /// With nothing else running
    /// there, the first request named resumes whenever its record alone fits, so the rule
    /// trades no livelock for starvation.
    pub(super) fn readmit(&mut self, named: Vec<RequestId>) {
        for id in named {
            if !self.preempted.contains(&id) || !self.serving.preempted().contains(&id.0) {
                continue;
            }
            let Some(&home) = self.homes.get(&id) else {
                continue;
            };
            // A reservation of it withdrawn before the pool answered its `Grow` waits for that
            // answer, which may still change what the pool holds at its positions.
            if self.serving.unanswered(id.0) {
                return;
            }
            // No resumption on a group short since the last decision (vLLM admits no waiting
            // request in a step that preempted): the published blocks no request holds give way
            // to the short request's pages first (a short `Grow` reclaims them,
            // [`Scheduler::relieve`]).
            if self.shortages.contains(&home) {
                return;
            }
            if self.spare_positions(home) < self.waiting_record(id) {
                return;
            }
            self.preempted.remove(&id);
            self.take(Input::Resume { request: id.0 });
            self.perform();
        }
    }

    /// The positions of the published blocks no running request of group `index` holds: room
    /// a shortage there reclaims ([`Scheduler::relieve`]). Counted in the blocks of the first
    /// appended context, as [`Scheduler::free_positions`] counts the free room, of the blocks the
    /// group knows and the pool has named (one it has not is still being published).
    fn unheld_positions(&self, index: usize) -> usize {
        let Some((class, positions, _)) = self.first_class() else {
            return 0;
        };
        let contexts = self.serving.contexts();
        let unheld: usize = self
            .contexts
            .iter()
            .enumerate()
            .filter(|(_, c)| **c == class)
            .map(|(ctx, _)| contexts.unheld_named_count(index, ctx))
            .fold(0usize, usize::saturating_add);
        unheld.saturating_mul(positions as usize)
    }

    /// The positions of request `request`'s record: its prompt and the tokens it generated.
    fn record_len(&self, request: u64) -> usize {
        self.serving
            .requests()
            .get(request)
            .map_or(0, |record| record.prompt.len() + record.generated.len())
    }

    /// The positions group `index`'s running requests are still to take there: of each, the
    /// positions of its record past those its steps computed or reserved, and the positions its
    /// `Grow` in flight reserved, which the pool has not placed yet and the group's free
    /// positions still count free.
    fn promised(&self, index: usize) -> usize {
        let unreserved: usize = self
            .homes
            .iter()
            .filter(|(_, home)| **home == index)
            .filter_map(|(request, _)| {
                let view = self.serving.view(request.0)?;
                let reserved = view.computed.saturating_add(view.in_flight);
                Some(self.record_len(request.0).saturating_sub(reserved))
            })
            .sum();
        let growing: usize = self
            .growing
            .values()
            .filter(|grow| grow.group() as usize == index)
            .map(|grow| {
                let (base, top) = grow.positions();
                top.saturating_sub(base)
            })
            .sum();

        unreserved.saturating_add(growing)
    }
}

/// Batch outputs (SD §7.2).
impl Scheduler {
    /// Applies a batch's output: each row's outcome joins its launched step's, a failed call's
    /// error is kept for its request's terminal, and once every part of the step returned the
    /// machine takes the step's end. A batch's error fails each of its rows.
    pub(super) fn update(&mut self, batch: Batch, output: Result<BatchOutput, Error>) {
        if let Some(index) = self.group_index(batch.group) {
            let group = &mut self.groups[index];
            group.in_flight = group.in_flight.saturating_sub(1);
            self.submit_queued(index);
        }
        // A batch that completed may be the stamp a kept block's release waited for.
        self.asked_idle.clear();
        self.evict_kept();
        let Some((key, positions)) = self.batches.remove(&batch.id) else {
            // A carrier of copies alone: what its workers observed is all its output holds.
            if let Ok(output) = &output {
                self.count_observed(output);
            }
            return;
        };

        let mut outcomes: Vec<RowOutcome> = Vec::with_capacity(positions.len());
        match output {
            Err(error) => {
                tracing::error!(batch = batch.id.0, %error, "a batch failed: its rows fail");
                for id in &batch.requests {
                    if let Some(entry) = self.cache.get_mut(id) {
                        entry.terminal.get_or_insert(Event::Error {
                            message: format!("batch {} failed: {error}", batch.id.0),
                        });
                    }
                    outcomes.push(RowOutcome::Failed);
                }
            }
            // An output of other calls than the batch's rows breaks the executor's contract (the
            // architecture's errors: a broken invariant is fatal): the scheduler stops, and every
            // request it holds leaves to be served again.
            Ok(output) if output.calls.len() != batch.requests.len() => {
                return self.fail(Error::Executor(format!(
                    "batch {} was answered with {} calls for its {} rows",
                    batch.id.0,
                    output.calls.len(),
                    batch.requests.len()
                )));
            }
            Ok(output) => {
                self.count_batch(&batch, &output);
                self.measure_step(&batch, &output);
                self.close_run(&batch, &output);
                let mut faulted = Vec::new();
                for (row, (call, id)) in output.calls.iter().zip(&batch.requests).enumerate() {
                    if call.status == CallStatus::Ok {
                        self.media_landed(&batch, row, *id, call);
                        self.count_speculation(&batch, row, call);
                        if let Some(entry) = self.cache.get_mut(id) {
                            if entry.input.sampling.generated_logprobs_requested() {
                                entry.scores = call.token_logprobs.iter().cloned().collect();
                            }
                            if entry.input.sampling.prompt_logprobs_requested()
                                && !call.prompt_logprobs.is_empty()
                            {
                                let count = entry.input.sampling.n_prompt_logprobs;
                                let positions = call
                                    .prompt_logprobs
                                    .iter()
                                    .map(|entries| {
                                        let mut entries = entries.clone();
                                        requested_candidates(&mut entries, count);
                                        PositionLogprobs { entries }
                                    })
                                    .collect();
                                self.send_event(*id, Event::PromptLogprobs { positions });
                            }
                        }
                        outcomes.push(RowOutcome::Done {
                            tokens: call.tokens.clone(),
                            named: BTreeMap::new(),
                        });
                        continue;
                    }
                    if call.error_code.is_some_and(ErrorCode::fatal) {
                        let message = call.error_message.as_deref().unwrap_or("no message");
                        return self.fail(Error::Executor(format!(
                            "a worker's control-plane invariant failed in batch {}, call {row}: \
                             {message}",
                            batch.id.0
                        )));
                    }
                    // A failed call ends its request: the engine's log states why, as the
                    // client's terminal does.
                    tracing::warn!(
                        request = id.0,
                        batch = batch.id.0,
                        function = %batch.function,
                        code = ?call.error_code,
                        message = call.error_message.as_deref().unwrap_or(""),
                        "a call failed: its request ends"
                    );
                    if call.error_code == Some(ErrorCode::NumericalFault) {
                        faulted.push(*id);
                    }
                    let terminal = if call.error_code == Some(ErrorCode::InputError) {
                        Event::Rejected {
                            kind: RejectionKind::Invalid,
                            message: call.error_message.clone().unwrap_or_else(|| {
                                "the worker refused the request's inputs".to_owned()
                            }),
                        }
                    } else {
                        Event::Error {
                            message: format!(
                                "call {row} of batch {} ({}) failed: {}",
                                batch.id.0,
                                batch.function,
                                call.error_message.as_deref().unwrap_or("no message")
                            ),
                        }
                    };
                    if let Some(entry) = self.cache.get_mut(id) {
                        entry.terminal.get_or_insert(terminal);
                    }
                    outcomes.push(RowOutcome::Failed);
                }
                if !faulted.is_empty() {
                    self.emit(super::Output::NumericalFault(batch.id, faulted));
                }
            }
        }

        let Some(launched) = self.launched.get_mut(&key) else {
            return;
        };
        for (position, outcome) in positions.into_iter().zip(outcomes) {
            if let Some(slot) = launched.outcomes.get_mut(position) {
                *slot = Some(outcome);
            }
        }
        launched.parts = launched.parts.saturating_sub(1);
        if launched.parts == 0
            && let Some(launched) = self.launched.remove(&key)
        {
            self.finish_launch(launched, Some(batch.id.0));
        }
    }
}

/// The client's events.
impl Scheduler {
    /// Sends the tokens `Requests` committed to request `id` that are not sent yet, each with its
    /// scores when the request asks for them.
    fn send_tokens(&mut self, id: RequestId) {
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let tokens = std::mem::take(&mut entry.unsent);
        let count = entry.input.sampling.n_logprobs;
        let scored = entry.input.sampling.generated_logprobs_requested();
        let mut events = Vec::with_capacity(tokens.len());
        for token in tokens {
            let candidates = if scored {
                entry.scores.pop_front().map(|mut entries| {
                    requested_candidates(&mut entries, count);
                    entries
                })
            } else {
                None
            };
            let logprob = candidates
                .as_ref()
                .and_then(|entries| entries.first())
                .map(|entry| entry.logprob);
            events.push(Event::TextToken { id: token, logprob });
            if let Some(candidates) = candidates.filter(|entries| !entries.is_empty()) {
                events.push(Event::TokenLogprobs {
                    id: token,
                    candidates,
                });
            }
            entry.sent = entry.sent.saturating_add(1);
        }
        entry.emitted = Instant::now();
        for event in events {
            self.send_event(id, event);
        }
    }

    /// The end of request `id`'s record: its last committed tokens are sent (an end-of-sequence
    /// token that ended it is not), then its terminal: the one the scheduler chose, or the
    /// machine's end as the client reads it.
    fn end(&mut self, id: RequestId, end: End) {
        let eos = self
            .homes
            .get(&id)
            .and_then(|home| self.groups.get(*home))
            .map(|group| group.capacity.eos_token_ids.clone())
            .unwrap_or_default();
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let mut reason = FinishReason::MaxTokens;
        let mut stop_reason: Option<StopReason> = None;
        // The end-of-sequence token that ended the record is generated but not sent: the usage
        // counts it (vLLM's `num_generation_tokens` counts the stop token).
        let mut unsent_eos = 0;
        if end == End::Stopped {
            let last = entry.unsent.last().copied();
            if let Some(last) = last
                && !entry.input.sampling.ignore_eos
                && eos.contains(&last)
            {
                reason = FinishReason::Eos;
                unsent_eos = 1;
                entry.unsent.pop();
            } else if let Some(last) = last
                && entry.input.generated_token_ids.len() + entry.sent as usize + entry.unsent.len()
                    < entry.input.max_und_tokens
            {
                reason = FinishReason::Stop;
                stop_reason = Some(StopReason::Token(last));
            }
        }
        let cancelled = entry.cancelled.take();
        let chosen = entry.terminal.take();
        self.send_tokens(id);

        // The owner whose commits a migration's terminal waits for, if any are on their way.
        let committing = self
            .cache
            .get(&id)
            .and_then(|entry| entry.owner)
            .map(|(owner, _)| owner)
            .filter(|owner| self.commits_pending(*owner));
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        let finished = |reason: FinishReason, stop_reason: Option<StopReason>, entry: &Entry| {
            Event::Finished {
                reason,
                stop_reason,
                prompt_tokens: entry.input.prompt_token_ids.len(),
                completion_tokens: entry.input.generated_token_ids.len()
                    + entry.sent as usize
                    + unsent_eos,
            }
        };
        let mut terminals = Vec::new();
        match (chosen, end) {
            (Some(error @ Event::Error { .. }), _) => {
                terminals.push(error);
                terminals.push(finished(FinishReason::Error, None, entry));
            }
            (Some(terminal), _) => terminals.push(terminal),
            (None, End::Stopped | End::Length) => {
                terminals.push(finished(reason, stop_reason, entry));
            }
            (None, End::Cancelled) => terminals.push(finished(
                cancelled.unwrap_or(FinishReason::Cancelled),
                None,
                entry,
            )),
            (None, End::Failed) => {
                terminals.push(Event::Error {
                    message: "a step of the request failed".to_owned(),
                });
                terminals.push(finished(FinishReason::Error, None, entry));
            }
            (None, End::Refused) => terminals.push(Event::Rejected {
                kind: RejectionKind::Invalid,
                message: "the serving machine refused the request".to_owned(),
            }),
            // A drain evicted the request: it may continue elsewhere from the tokens it was sent.
            (None, End::Evicted) => {
                let cause = self
                    .draining
                    .as_ref()
                    .map_or(proto::request::MigrationCause::Drain, |drain| drain.cause);
                let terminal = super::types::migratable(cause);
                // A commit reaches the pool once the groups that wrote its block stamp it: a
                // terminal sent before would let the engine that serves next look the request's
                // blocks up before they are published. It waits for the owner's commits.
                match committing {
                    Some(owner) => {
                        self.migrations.insert(id, (owner, terminal));
                    }
                    None => terminals.push(terminal),
                }
            }
            // The request's positions were lent to the replica that continues it, which the
            // migratable event names, for the cause the lend stated (a P/D handoff, or a drain).
            (None, End::Handed) => {
                let (lend, cause) = match &entry.lent {
                    Some((lend, cause)) => (Some(lend.clone()), *cause),
                    None => (None, proto::request::MigrationCause::Handoff),
                };
                terminals.push(Event::Migratable {
                    cause,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend,
                });
            }
        }
        entry.ended = true;
        for terminal in terminals {
            self.send_event(id, terminal);
        }
        // A refused arrival was never held: nothing forgets it but its end, which detaches the
        // owner its arrival attached.
        if end == End::Refused {
            let home = self.homes.remove(&id);
            match self.cache.remove(&id).and_then(|entry| entry.owner) {
                Some((owner, _)) => {
                    self.pair.submit(runtime::Request::Detach {
                        owner,
                        after: Vec::new(),
                    });
                    match home {
                        Some(home) => {
                            self.detaching.insert(owner, home);
                        }
                        None => self.unhold(home),
                    }
                }
                None => self.unhold(home),
            }
        }
        self.respond_to_drain();
    }

    /// Ends request `id` on the daemon's word: one still waiting is gone at once; one the machine
    /// holds ends there, its steps in flight running on with their outputs dropped.
    pub(super) fn cancel(&mut self, id: RequestId, reason: FinishReason) {
        if self.waiting.contains(&id) {
            self.waiting.retain(|waiting| *waiting != id);
            if let Some(entry) = self.cache.remove(&id) {
                let event = Event::Finished {
                    reason,
                    stop_reason: None,
                    prompt_tokens: entry.input.prompt_token_ids.len(),
                    completion_tokens: entry.input.generated_token_ids.len(),
                };
                if !entry.warm_up {
                    self.send_event(id, event);
                }
            }
            return;
        }
        let Some(entry) = self.cache.get_mut(&id) else {
            return;
        };
        if entry.ended {
            return;
        }
        entry.cancelled = Some(reason);
        self.take(Input::Cancelled { request: id.0 });
        self.perform();
    }

    /// Events of a request its consumer took: their credit returns, up to the consumer's window,
    /// and a question held for credit is answered once its step's events fit.
    pub(super) fn consumed(&mut self, id: RequestId, events: u32) {
        if let Some(entry) = self.cache.get_mut(&id) {
            entry.credit = entry.credit.saturating_add(events).min(entry.window);
        }
        self.release_held(id);
    }

    /// Sends the event of a request the scheduler holds no entry of (a refused arrival) to the
    /// daemon, with the events of the batch output being applied, if any.
    fn send_unheld(&mut self, id: RequestId, event: Event) {
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            None => {
                let _ = self.output.send(super::Output::Events(vec![(id, event)]));
            }
        }
    }

    /// Sends a request's event to the daemon, one event of its consumer's credit: with the rest
    /// of the batch output's events while an output is applied, and at once otherwise. The events
    /// of a warm-up request are dropped.
    pub(super) fn send_event(&mut self, id: RequestId, event: Event) {
        if let Some(entry) = self.cache.get_mut(&id) {
            if entry.warm_up {
                return;
            }
            entry.credit = entry.credit.saturating_sub(1);
        }
        match &mut self.outbox {
            Some(events) => events.push((id, event)),
            // An engine that no longer listens has stopped this scheduler's epoch.
            None => {
                let _ = self.output.send(super::Output::Events(vec![(id, event)]));
            }
        }
    }
}

/// Keeps of one scored position the candidates its request asks for: the position's own token,
/// then the first `count` of the position's most likely tokens without the token itself (vLLM's
/// `{token} ∪ top-count`, the token first).
fn requested_candidates(entries: &mut Vec<proto::request::TokenLogprob>, count: u32) {
    let Some(own) = entries.first().map(|entry| entry.token_id) else {
        return;
    };
    let mut kept = 1;
    for index in 1..entries.len().min(1 + count as usize) {
        if entries[index].token_id != own {
            entries.swap(kept, index);
            kept += 1;
        }
    }
    entries.truncate(kept);
}

/// The parts of the release run `(class, at, count)` outside every span `(class, first, end)`
/// of `spans` of its class, as runs of the same form.
fn without(run: (u8, u32, u32), spans: &[(u8, u32, u32)]) -> Vec<(u8, u32, u32)> {
    let (class, at, count) = run;
    let mut parts = vec![(at, at.saturating_add(count))];
    for &(_, first, end) in spans.iter().filter(|(of, ..)| *of == class) {
        parts = parts
            .into_iter()
            .flat_map(|(start, stop)| [(start, stop.min(first)), (start.max(end), stop)])
            .filter(|(start, stop)| start < stop)
            .collect();
    }
    parts
        .into_iter()
        .map(|(start, stop)| (class, start, stop - start))
        .collect()
}
