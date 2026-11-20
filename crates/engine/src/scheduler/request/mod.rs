//! One request of a scheduler from its arrival to its end (`specs/scheduler-design.md` §2.2):
//! [`Request`], its status ([`RequestStatus`]) and its table of each class at the buffer pool as
//! the scheduler counts it ([`Blocks`]).
//!
//! A request owns its arrival record, placement, attachments, per-phase call counters, token and
//! video progress, buffer-pool table counts, and terminal event state. It holds no unit and no
//! run: a batch names its slot and positions, and the workers find its blocks through their device
//! block tables. Everything else about it is derived from these fields (SD §2.2, §3.3, §7.3).
//!
//! # A token request's context
//!
//! The context is what its prefill writes: the prompt's text tokens with the blocks of its input
//! images, then the tokens a resumed request generated before. Each encoder input of an image
//! writes one block of `num_cache_tokens` rows, before the prompt token at the image's position,
//! the encoders of an image in order and images at one position in input order. `token_ids` holds
//! one id per cache position (an image block's rows are id 0), so `num_prompt_tokens` is the
//! context's length and `num_computed_tokens` counts cache positions, image rows included
//! ([`Request::image_spans`]). A chunk takes a block whole or ends before it, so a block is
//! either written or wholly ahead of `num_computed_tokens`.
//!
//! Encoder input `i` (in context order) has its output at entry `i` of `encodings`. The entry's
//! position is set once the request holds that output: from `Pinned` at its admission, or once
//! the encode call that computed it was applied. An encoder input whose entry has no position
//! still needs its encode call.

#[cfg(test)]
mod tests;

use std::iter;
use std::ops::Range;
use std::time::Instant;

use crate::batch::{Extent, Phase, Shape};
use proto::request::{
    CacheResume, ConditionExtent, DiffusionRequest, Event, FinishReason, GenerationRequest,
    ImageEncoder, ImageEncoderInput, ImageInput, MigrationCause, RequestId, StopReason,
};
use storage::Key;
use storage::key::latent_content;
use storage::runtime::{GroupId, OwnerId};
use uniserve::video::{Extent as ProductBlocks, Product, ProductSpec};

use super::group::{WorkerGroup, pipeline, products};

/// The events a request's window keeps free for its terminal events (SD §7.1).
const TERMINAL_RESERVE: u32 = 2;

/// Whether a call of `phase` is a token call, which writes the request's cache.
pub(super) fn writes_tokens(phase: Phase) -> bool {
    matches!(
        phase,
        Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill
    )
}

/// Where a request is (vLLM's `RequestStatus`).
///
/// Only `Running` requests are in batches; `Finished` is absorbing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestStatus {
    Waiting,
    /// Responses of its admission (an import among them) or of its lend are outstanding at the
    /// buffer pool.
    WaitingForRemoteKvs,
    Running,
    Finished,
}

/// A request's table of one class at the buffer pool, as the scheduler counts it.
///
/// Invariant: `first <= shared <= end <= asked`. The counts are positions in the table of the
/// owner on the group that writes the class; in a cache group's table a position is the logical
/// index of its block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Blocks {
    /// Entries before it were given up or never asked for: for a sliding window, its window's
    /// first block.
    pub first: u32,
    /// Entries before it are read-only: pinned, loaded, or committed through the executor.
    pub shared: u32,
    /// Entries held. Raised only by completions.
    pub end: u32,
    /// Entries asked for, held or not.
    pub asked: u32,
}

/// How far a request has come, as what its model's `next` reads of it changes: the tokens
/// computed or scheduled, those its prefix hit holds, those it generated, and whether it waits
/// for admission. A request asked at one is asked again at any other: after a step it
/// computed, a hit, or a preemption that sent it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Progress {
    computed: u32,
    cached: u32,
    generated: u32,
    queued: bool,
}

/// A request of the scheduler.
///
/// Invariants: `completed[p] <= scheduled[p]` and `num_computed_tokens <= token_ids.len()`; no
/// call writes a block the request does not hold or one that is read-only; it holds one owner
/// per group it is attached to, from that group's `Attach` until that owner's `Detach`, or its
/// `Lend` once the lend took effect.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    // Immutable arrival fields.
    id: RequestId,
    input: proto::request::Request,
    arrival: Instant,

    // Lifecycle, placement, and per-phase call tracking.
    status: RequestStatus,
    placement: [Option<GroupId>; Phase::COUNT],
    /// `(group, owner, slot, seen)` per attached worker group.
    attachments: Vec<(GroupId, OwnerId, u32, bool)>,
    scheduled: [u32; Phase::COUNT],
    completed: [u32; Phase::COUNT],
    plan: Option<[u32; Phase::COUNT]>,
    /// Out-of-order completed `(phase, call_index)` awaiting earlier calls.
    early: Vec<(Phase, u32)>,
    blocks: Vec<Blocks>,
    queued: bool,
    pending: u32,

    // Token and media progress.
    token_ids: Vec<u32>,
    num_prompt_tokens: u32,
    num_computed_tokens: u32,
    num_cached_tokens: u32,
    num_host_tokens: u32,
    listing: u64,
    keys: Vec<Vec<Key>>,
    spec_token_ids: Vec<u32>,
    num_draft_tokens: u32,
    /// Recurrent-state live blocks held (`live`) and requested (`live_asked`).
    live: u32,
    live_asked: u32,
    num_encoded_inputs: u32,
    /// `(key, table_position)` per encoder input in context order.
    encodings: Vec<(Key, Option<u32>)>,
    /// Keys held privately (not counted in `Cached::pins`).
    unpinned: Vec<Key>,
    /// Cross-process video product replications `(at, target_group, from_region, state)`.
    crossings: Vec<(u32, GroupId, u8, Option<bool>)>,
    num_acknowledged_tokens: u32,

    // Output, flow control, and clocks.
    terminal: Option<Event>,
    event_credit: u32,
    event_window: u32,
    draft_limit: u32,
    last_progress: Instant,
    callable: bool,
    path: Option<scheduling::kv::Path>,
}

/// Core construction, queries, and state transitions.
impl Request {
    /// A request as the daemon submitted it, waiting from `arrival` (SD §3.2).
    pub(crate) fn new(
        input: proto::request::Request,
        epoch: u64,
        arrival: Instant,
        window: std::num::NonZeroU32,
        draft_limit: u32,
        listing: u64,
    ) -> Self {
        let mut input = input;
        let token_ids = match &mut input {
            proto::request::Request::Generation(request) => {
                if request.cache.resume.is_none() {
                    request.cache.resume = Some(CacheResume {
                        epoch,
                        request_id: request.request_id.0,
                        num_computed_tokens: 0,
                    });
                }
                context(request)
            }
            // A video request's prompt is its text encoding's input, which reads `input`.
            proto::request::Request::Diffusion(_) => Vec::new(),
        };
        let num_prompt_tokens = len32(token_ids.len());

        Self {
            id: input.request_id(),
            input,
            arrival,
            status: RequestStatus::Waiting,
            placement: [None; Phase::COUNT],
            attachments: Vec::new(),
            scheduled: [0; Phase::COUNT],
            completed: [0; Phase::COUNT],
            plan: None,
            early: Vec::new(),
            blocks: Vec::new(),
            queued: true,
            pending: 0,
            token_ids,
            num_prompt_tokens,
            num_computed_tokens: 0,
            num_cached_tokens: 0,
            num_host_tokens: 0,
            listing,
            keys: Vec::new(),
            spec_token_ids: Vec::new(),
            num_draft_tokens: 0,
            live: 0,
            live_asked: 0,
            num_encoded_inputs: 0,
            encodings: Vec::new(),
            unpinned: Vec::new(),
            crossings: Vec::new(),
            num_acknowledged_tokens: 0,
            terminal: None,
            event_credit: window.get(),
            event_window: window.get(),
            draft_limit,
            last_progress: arrival,
            callable: true,
            path: None,
        }
    }

    pub(crate) fn id(&self) -> RequestId {
        self.id
    }

    pub(crate) fn arrival(&self) -> Instant {
        self.arrival
    }

    pub(crate) fn status(&self) -> RequestStatus {
        self.status
    }

    pub(crate) fn is_queued(&self) -> bool {
        self.queued
    }

    pub(crate) fn is_admitting(&self) -> bool {
        self.queued && self.status == RequestStatus::WaitingForRemoteKvs
    }

    pub(crate) fn is_running_or_transferring(&self) -> bool {
        matches!(
            self.status,
            RequestStatus::Running | RequestStatus::WaitingForRemoteKvs
        ) && !self.queued
    }

    pub(crate) fn pending(&self) -> u32 {
        self.pending
    }

    pub(crate) fn last_progress(&self) -> Instant {
        self.last_progress
    }

    pub(crate) fn is_callable(&self) -> bool {
        self.callable
    }

    pub(crate) fn listing(&self) -> u64 {
        self.listing
    }

    pub(crate) fn path(&self) -> Option<scheduling::kv::Path> {
        self.path
    }

    pub(crate) fn trace(&self) -> u64 {
        self.input.trace()
    }

    pub(crate) fn priority(&self) -> i32 {
        self.input.priority()
    }

    pub(crate) fn generation(&self) -> Option<&GenerationRequest> {
        match &self.input {
            proto::request::Request::Generation(request) => Some(request),
            proto::request::Request::Diffusion(_) => None,
        }
    }

    pub(crate) fn video(&self) -> Option<&DiffusionRequest> {
        match &self.input {
            proto::request::Request::Diffusion(video) => Some(video),
            proto::request::Request::Generation(_) => None,
        }
    }

    pub(crate) fn is_video(&self) -> bool {
        self.video().is_some()
    }

    pub(crate) fn usage_tokens(&self) -> (usize, usize) {
        match &self.input {
            proto::request::Request::Generation(input) => {
                let completed = if self.queued {
                    0
                } else {
                    self.generated() as usize
                };
                (input.prompt_token_ids.len(), completed)
            }
            proto::request::Request::Diffusion(input) => (input.prompt_token_ids.len(), 0),
        }
    }

    pub(crate) fn video_extent(&self) -> Option<Extent> {
        let input = self.video()?;
        Some(Extent::Request {
            frames: input.sampling.num_frames,
            width: input.sampling.width,
            height: input.sampling.height,
            text_rows: u32::try_from(input.prompt_token_ids.len()).ok()?,
            condition_rows: input.sampling.condition_rows,
        })
    }

    pub(crate) fn num_prompt_tokens(&self) -> u32 {
        self.num_prompt_tokens
    }

    pub(crate) fn num_computed_tokens(&self) -> u32 {
        self.num_computed_tokens
    }

    pub(crate) fn num_cached_tokens(&self) -> u32 {
        self.num_cached_tokens
    }

    pub(crate) fn num_host_tokens(&self) -> u32 {
        self.num_host_tokens
    }

    pub(crate) fn num_draft_tokens(&self) -> u32 {
        self.num_draft_tokens
    }

    pub(crate) fn num_encoded_inputs(&self) -> u32 {
        self.num_encoded_inputs
    }

    pub(crate) fn live(&self) -> u32 {
        self.live
    }

    pub(crate) fn live_asked(&self) -> u32 {
        self.live_asked
    }

    pub(crate) fn event_credit(&self) -> u32 {
        self.event_credit
    }

    pub(crate) fn has_terminal(&self) -> bool {
        self.terminal.is_some()
    }

    pub(crate) fn is_migrating(&self) -> bool {
        matches!(self.terminal, Some(Event::Migratable { .. }))
    }

    pub(crate) fn has_plan(&self) -> bool {
        self.plan.is_some()
    }

    pub(crate) fn token_count(&self) -> usize {
        self.token_ids.len()
    }

    pub(crate) fn token_slice(&self, range: Range<usize>) -> Option<&[u32]> {
        self.token_ids.get(range)
    }

    pub(crate) fn output_slice(&self) -> Option<&[u32]> {
        self.token_ids
            .get(usize::try_from(self.num_prompt_tokens).ok()?..)
    }

    pub(crate) fn all_tokens(&self) -> &[u32] {
        self.token_ids.as_slice()
    }

    pub(crate) fn spec_tokens(&self, count: usize) -> Option<&[u32]> {
        self.spec_token_ids.get(..count)
    }

    pub(crate) fn scheduled_count(&self, phase: Phase) -> u32 {
        self.scheduled.get(phase.index()).copied().unwrap_or(0)
    }

    pub(crate) fn completed_count(&self, phase: Phase) -> u32 {
        self.completed.get(phase.index()).copied().unwrap_or(0)
    }

    pub(crate) fn computed(&self) -> Progress {
        Progress {
            computed: self.num_computed_tokens,
            cached: self.num_cached_tokens,
            generated: self.generated(),
            queued: self.queued,
        }
    }

    pub(crate) fn placement_of(&self, phase: Phase) -> Option<GroupId> {
        self.placement.get(phase.index()).copied().flatten()
    }

    pub(crate) fn is_placed_on(&self, group: GroupId) -> bool {
        self.placement.contains(&Some(group))
    }

    pub(crate) fn is_unplaced(&self) -> bool {
        self.placement.iter().all(Option::is_none)
    }

    pub(crate) fn first_placed_group(&self) -> Option<GroupId> {
        self.placement.iter().flatten().next().copied()
    }

    pub(crate) fn placed_groups(&self) -> Vec<GroupId> {
        let mut groups = Vec::new();
        for group in self.placement.iter().flatten() {
            if !groups.contains(group) {
                groups.push(*group);
            }
        }
        groups
    }

    pub(crate) fn snapshot_placement(&self) -> [Option<GroupId>; Phase::COUNT] {
        self.placement
    }

    pub(crate) fn assign_phase(&mut self, phase: Phase, group: GroupId) {
        if let Some(slot) = self.placement.get_mut(phase.index()) {
            *slot = Some(group);
        }
    }

    pub(crate) fn restore_placement(&mut self, before: &[Option<GroupId>; Phase::COUNT]) {
        self.placement.copy_from_slice(before);
    }

    pub(crate) fn replace_decode_verify_steps(&mut self, groups: &[WorkerGroup]) {
        let serves = |id: GroupId, phase: Phase| {
            groups
                .iter()
                .any(|group| group.id() == id && group.serves(phase))
        };
        for (from, to) in [
            (Phase::Decode, Phase::Verify),
            (Phase::Verify, Phase::Decode),
        ] {
            let Some(group) = self.placement[from.index()] else {
                continue;
            };
            if serves(group, from) || !serves(group, to) {
                continue;
            }
            self.placement[from.index()] = None;
            self.placement[to.index()] = Some(group);
            let refill = Phase::Refill.index();
            if to == Phase::Verify
                && self.placement[refill].is_none()
                && serves(group, Phase::Refill)
            {
                self.placement[refill] = Some(group);
            }
        }
    }

    pub(crate) fn attachment(&self, owner: OwnerId) -> Option<(GroupId, u32)> {
        self.attachments
            .iter()
            .find(|(_, attached, _, _)| *attached == owner)
            .map(|&(group, _, slot, _)| (group, slot))
    }

    pub(crate) fn slot_on(&self, group: GroupId) -> Option<u32> {
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, _, slot, _)| slot)
    }

    pub(crate) fn slot_and_seen_on(&self, group: GroupId) -> Option<(u32, bool)> {
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, _, slot, seen)| (slot, seen))
    }

    pub(crate) fn slot_or_pending_owner(&self, group: GroupId) -> Option<Result<u32, OwnerId>> {
        self.attachments
            .iter()
            .find(|(attached, ..)| *attached == group)
            .map(|&(_, owner, slot, _)| if slot == 0 { Err(owner) } else { Ok(slot) })
    }

    pub(crate) fn has_seen_group(&self, group: GroupId) -> bool {
        self.attachments
            .iter()
            .any(|&(attached, _, _, seen)| attached == group && seen)
    }

    pub(crate) fn mark_group_seen(&mut self, group: GroupId) {
        for attachment in &mut self.attachments {
            if attachment.0 == group {
                attachment.3 = true;
            }
        }
    }

    pub(crate) fn owner_on(&self, phase: Phase) -> Option<OwnerId> {
        let group = self.placement.get(phase.index()).copied().flatten()?;
        self.attachments
            .iter()
            .find(|(attached, _, _, _)| *attached == group)
            .map(|&(_, owner, _, _)| owner)
    }

    pub(crate) fn attached_owners(&self) -> Vec<OwnerId> {
        self.attachments
            .iter()
            .map(|&(_, owner, ..)| owner)
            .collect()
    }

    pub(crate) fn attached_groups(&self) -> Vec<(GroupId, OwnerId)> {
        self.attachments
            .iter()
            .map(|&(group, owner, ..)| (group, owner))
            .collect()
    }

    pub(crate) fn attach_group(&mut self, group: GroupId, owner: OwnerId) {
        self.attachments.push((group, owner, 0, false));
    }

    pub(crate) fn detach_owner(&mut self, owner: OwnerId) {
        self.attachments.retain(|attachment| attachment.1 != owner);
    }

    pub(crate) fn set_owner_slot(&mut self, owner: OwnerId, slot: u32) {
        for attachment in &mut self.attachments {
            if attachment.1 == owner {
                attachment.2 = slot;
            }
        }
    }

    pub(crate) fn block_table(&self, class: usize) -> Option<Blocks> {
        self.blocks.get(class).copied()
    }

    pub(crate) fn block_table_count(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn snapshot_blocks(&self) -> Vec<Blocks> {
        self.blocks.clone()
    }

    pub(crate) fn replace_block_table(&mut self, class: usize, table: Blocks) {
        if let Some(entry) = self.blocks.get_mut(class) {
            *entry = table;
        }
    }

    pub(crate) fn commit_block_tables(&mut self, tables: Vec<Blocks>) {
        if self.blocks.len() != tables.len() || self.blocks != tables {
            self.blocks = tables;
        }
    }

    pub(crate) fn record_block_asked(&mut self, class: usize, at: u32, count: u32) {
        if let Some(table) = self.blocks.get_mut(class) {
            if table.first == table.asked {
                *table = Blocks {
                    first: at,
                    shared: at,
                    end: at,
                    asked: at,
                };
            }
            table.asked = table.asked.max(at.saturating_add(count));
        }
    }

    pub(crate) fn raise_block_end(&mut self, class: usize, end: u32) {
        if let Some(table) = self.blocks.get_mut(class) {
            table.end = table.end.max(end);
        }
    }

    pub(crate) fn raise_block_shared(&mut self, class: usize, shared: u32) {
        if let Some(table) = self.blocks.get_mut(class) {
            table.shared = table.shared.max(shared);
        }
    }

    pub(crate) fn rewind_asked_to_end(&mut self, class: usize) {
        if let Some(table) = self.blocks.get_mut(class) {
            table.asked = table.end;
        }
    }

    pub(crate) fn clear_draft_table(&mut self, class: usize) {
        if let Some(table) = self.blocks.get_mut(class) {
            *table = Blocks::default();
        }
        self.num_draft_tokens = 0;
    }

    pub(crate) fn reset_live_state(&mut self) {
        self.live = 0;
        self.live_asked = 0;
    }

    pub(crate) fn record_live_asked(&mut self, offset: u32, count: u32) {
        self.live_asked = self.live_asked.max(offset.saturating_add(count));
    }

    pub(crate) fn record_live_allocated(&mut self, end_offset: u32) {
        self.live = self.live.max(end_offset);
    }

    pub(crate) fn reset_for_handoff_import(&mut self, class_count: usize) {
        self.blocks = vec![Blocks::default(); class_count];
        self.live = 0;
        self.live_asked = 0;
        self.num_cached_tokens = 0;
        self.num_host_tokens = 0;
    }

    pub(crate) fn apply_admission_round(
        &mut self,
        blocks: Vec<Blocks>,
        hit: u32,
        reset_host_tokens: bool,
    ) {
        self.blocks = blocks;
        self.num_cached_tokens = hit;
        if reset_host_tokens {
            self.num_host_tokens = 0;
        } else {
            self.num_host_tokens = self.num_host_tokens.min(hit);
        }
    }

    pub(crate) fn apply_handoff_imported(&mut self, reached: u32, blocks: Vec<Blocks>) {
        let bounded = reached.min(self.num_prompt_tokens);
        if self.num_cached_tokens != bounded || self.blocks != blocks {
            self.num_cached_tokens = bounded;
            self.blocks = blocks;
        }
    }

    pub(crate) fn add_host_hit_tokens(&mut self, tokens: u32) {
        self.num_host_tokens = self.num_host_tokens.saturating_add(tokens);
    }

    pub(crate) fn has_keys_or_encodings(&self) -> bool {
        !self.keys.is_empty() || !self.encodings.is_empty()
    }

    pub(crate) fn install_keys(&mut self, keys: Vec<Vec<Key>>, encodings: Vec<(Key, Option<u32>)>) {
        if self.keys.is_empty() && self.encodings.is_empty() {
            self.keys = keys;
            self.encodings = encodings;
        }
    }

    pub(crate) fn ensure_key_classes(&mut self, classes: usize) {
        if self.keys.len() < classes {
            self.keys.resize(classes, Vec::new());
        }
    }

    pub(crate) fn push_class_key(&mut self, class: usize, key: Key) {
        if let Some(chain) = self.keys.get_mut(class) {
            chain.push(key);
        }
    }

    pub(crate) fn class_keys(&self, class: usize) -> &[Key] {
        self.keys.get(class).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn key_at(&self, class: usize, index: usize) -> Option<Key> {
        self.keys.get(class)?.get(index).copied()
    }

    pub(crate) fn held_keys(&self) -> Vec<Key> {
        let mut keys = Vec::new();
        for (blocks, chain) in self.blocks.iter().zip(&self.keys) {
            let end = (blocks.shared as usize).min(chain.len());
            let start = (blocks.first as usize).min(end);
            keys.extend_from_slice(&chain[start..end]);
        }
        keys.extend(
            self.encodings
                .iter()
                .filter(|(_, position)| position.is_some())
                .map(|(key, _)| *key),
        );
        keys
    }

    pub(crate) fn encoding_entry(&self, index: usize) -> Option<(Key, Option<u32>)> {
        self.encodings.get(index).copied()
    }

    pub(crate) fn encoding_entries(&self) -> Vec<(Key, Option<u32>)> {
        self.encodings.clone()
    }

    pub(crate) fn record_encoding_held(
        &mut self,
        index: usize,
        at: u32,
        crossing_source: Option<u8>,
    ) {
        if let Some(entry) = self.encodings.get_mut(index) {
            entry.1 = Some(at);
        }
        if let Some(source) = crossing_source {
            for crossing in self.crossings.iter_mut().filter(|(pos, ..)| *pos == at) {
                crossing.2 = source;
            }
        }
    }

    pub(crate) fn skip_held_encodings(&mut self) {
        let next = self
            .encodings
            .iter()
            .position(|(_, position)| position.is_none())
            .unwrap_or(self.encodings.len());
        self.num_encoded_inputs = len32(next);
    }

    pub(crate) fn mark_unpinned(&mut self, keys: &[Key]) {
        self.unpinned.extend_from_slice(keys);
    }

    pub(crate) fn is_unpinned(&self, key: &Key) -> bool {
        self.unpinned.contains(key)
    }

    pub(crate) fn take_unpinned(&mut self, key: &Key) -> bool {
        match self.unpinned.iter().position(|held| held == key) {
            Some(at) => {
                self.unpinned.swap_remove(at);
                true
            }
            None => false,
        }
    }

    pub(crate) fn install_crossings(&mut self, crossings: Vec<(u32, GroupId, u8, Option<bool>)>) {
        if self.is_video() {
            self.crossings = crossings;
        }
    }

    pub(crate) fn unasked_crossings(&self) -> Vec<(u32, GroupId, u8)> {
        self.crossings
            .iter()
            .filter(|(.., state)| state.is_none())
            .map(|&(at, group, from, _)| (at, group, from))
            .collect()
    }

    pub(crate) fn due_crossings(&self, groups: &[WorkerGroup]) -> Vec<(usize, u32, GroupId, u8)> {
        self.crossings
            .iter()
            .enumerate()
            .filter(|&(_, &(at, _, _, state))| {
                state.is_none() && self.reads_result(at, groups) && self.written(at, groups)
            })
            .map(|(index, &(at, group, from, _))| (index, at, group, from))
            .collect()
    }

    pub(crate) fn crossing_source(&self, at: u32, group: GroupId) -> Option<u8> {
        self.crossings
            .iter()
            .find(|(position, into, ..)| *position == at && *into == group)
            .map(|&(_, _, from, _)| from)
    }

    pub(crate) fn mark_crossing_asked(&mut self, index: usize) {
        if let Some(crossing) = self.crossings.get_mut(index) {
            crossing.3 = Some(false);
        }
    }

    pub(crate) fn mark_crossing_responded(&mut self, at: u32, group: GroupId, replicated: bool) {
        if let Some(crossing) = self
            .crossings
            .iter_mut()
            .find(|(position, into, ..)| *position == at && *into == group)
        {
            crossing.3 = replicated.then_some(true);
        }
    }

    pub(crate) fn reset_conditioning_crossing(&mut self, at: u32, source: u8) {
        if let Some(entry) = self.encodings.first_mut() {
            entry.1 = None;
        }
        for crossing in self.crossings.iter_mut().filter(|(pos, ..)| *pos == at) {
            crossing.2 = source;
        }
    }

    pub(crate) fn begin_admission(&mut self) {
        if self.status == RequestStatus::Waiting {
            self.status = RequestStatus::WaitingForRemoteKvs;
        }
    }

    pub(crate) fn begin_handoff_admission(&mut self) -> Option<scheduling::kv::Path> {
        self.status = RequestStatus::WaitingForRemoteKvs;
        if self.path.is_none() {
            self.pending += 1;
        }
        self.path
    }

    pub(crate) fn set_handoff_path(&mut self, path: scheduling::kv::Path) -> bool {
        if self.path.is_some() {
            return false;
        }
        self.path = Some(path);
        self.status == RequestStatus::WaitingForRemoteKvs && self.queued
    }

    pub(crate) fn begin_transfer(&mut self) {
        self.status = RequestStatus::WaitingForRemoteKvs;
        self.pending = 1;
    }

    pub(crate) fn finish_transfer(&mut self, owner: OwnerId) -> u32 {
        self.status = RequestStatus::Running;
        self.pending = 0;
        self.attachments.retain(|attachment| attachment.1 != owner);
        self.num_prompt_tokens
    }

    pub(crate) fn note_request_asked(&mut self) {
        self.pending = self.pending.saturating_add(1);
    }

    pub(crate) fn note_response_arrived(&mut self) -> bool {
        self.pending = self.pending.saturating_sub(1);
        self.pending == 0
    }

    pub(crate) fn admit(&mut self, drafted: u32, now: Instant) {
        self.num_computed_tokens = self.num_cached_tokens;
        self.num_draft_tokens = drafted;
        self.status = RequestStatus::Running;
        self.queued = false;
        self.last_progress = now;
    }

    pub(crate) fn reset_for_requeue(&mut self) {
        self.status = RequestStatus::Waiting;
        self.pending = 0;
        self.placement = [None; Phase::COUNT];
        self.attachments.clear();
        self.blocks.clear();
        self.live = 0;
        self.live_asked = 0;
        self.num_cached_tokens = 0;
        self.num_host_tokens = 0;
        self.num_encoded_inputs = 0;
        for encoding in &mut self.encodings {
            encoding.1 = None;
        }
        self.unpinned.clear();
        // A restored trajectory is restored again by the next admission.
        self.scheduled[Phase::Denoise.index()] = 0;
        self.completed[Phase::Denoise.index()] = 0;
    }

    pub(crate) fn clear_denoising_progress(&mut self) {
        self.scheduled[Phase::Denoise.index()] = 0;
        self.completed[Phase::Denoise.index()] = 0;
    }

    pub(crate) fn restore_denoised_steps(&mut self) {
        let steps = self
            .video()
            .map_or(0, |video| video.trajectory.denoised_steps);
        self.scheduled[Phase::Denoise.index()] = steps;
        self.completed[Phase::Denoise.index()] = steps;
    }

    pub(crate) fn record_scheduled_call(&mut self, phase: Phase, tokens: u32) {
        if let Some(count) = self.scheduled.get_mut(phase.index()) {
            *count += 1;
        }
        if matches!(phase, Phase::Prefill | Phase::Decode | Phase::Verify) {
            self.num_computed_tokens += tokens;
        }
    }

    pub(crate) fn complete(&mut self, phase: Phase, index: u32) {
        let Some(completed) = self.completed.get_mut(phase.index()) else {
            return;
        };
        if index > *completed {
            if !self.early.contains(&(phase, index)) {
                self.early.push((phase, index));
            }
            return;
        }
        if index < *completed {
            return;
        }

        *completed += 1;
        while let Some(at) = self
            .early
            .iter()
            .position(|&(early, call)| early == phase && call == *completed)
        {
            self.early.swap_remove(at);
            *completed += 1;
        }
    }

    pub(crate) fn touch_progress(&mut self, now: Instant) {
        self.last_progress = self.last_progress.max(now);
    }

    pub(crate) fn update_callable(&mut self, holds_blocks: bool, has_event_room: bool) {
        self.callable = holds_blocks && has_event_room;
    }

    pub(crate) fn clamp_draft_limit(&mut self, max_drafts: u32) {
        self.draft_limit = self.draft_limit.min(max_drafts);
    }

    pub(crate) fn install_video_plan(&mut self, plan: [u32; Phase::COUNT]) {
        if self.is_video() {
            self.plan = Some(plan);
        }
    }

    pub(crate) fn update_draft_proposals(&mut self, proposals: &[u32]) {
        self.spec_token_ids.clear();
        self.spec_token_ids.extend_from_slice(proposals);
    }

    pub(crate) fn apply_decode_outcome(&mut self, rejected: u32, proposals: &[u32]) {
        self.num_computed_tokens = self.num_computed_tokens.saturating_sub(rejected);
        self.spec_token_ids.clear();
        self.spec_token_ids.extend_from_slice(proposals);
    }

    pub(crate) fn extend_draft_cache(&mut self, start: u32, end: u32) {
        if self.num_draft_tokens >= start {
            self.num_draft_tokens = self.num_draft_tokens.max(end);
        }
    }

    pub(crate) fn commit_token(
        &mut self,
        token: u32,
        eos: &[u32],
    ) -> (Option<(FinishReason, Option<StopReason>)>, bool) {
        self.token_ids.push(token);
        let stop = self.check_stop(token, eos);
        let publish = self.publishes(token, stop.as_ref(), eos);
        (stop, publish)
    }

    pub(crate) fn acknowledge_tokens(&mut self, tokens: u32) -> bool {
        self.num_acknowledged_tokens = self.num_acknowledged_tokens.max(tokens);
        self.status == RequestStatus::Finished
    }

    pub(crate) fn return_event_credit(&mut self, events: u32) {
        self.event_credit = self
            .event_credit
            .saturating_add(events)
            .min(self.event_window);
    }

    pub(crate) fn consume_event_credit(&mut self) {
        self.event_credit = self.event_credit.saturating_sub(1);
    }

    pub(crate) fn mark_finished(&mut self, terminal: Event) -> bool {
        if self.status == RequestStatus::Finished {
            return false;
        }
        self.status = RequestStatus::Finished;
        self.queued = false;
        self.terminal = Some(terminal);
        true
    }

    pub(crate) fn take_terminal(&mut self) -> Option<Event> {
        if self.status == RequestStatus::Finished {
            self.terminal.take()
        } else {
            None
        }
    }

    pub(crate) fn fail_take_terminal(&mut self) -> (Option<Event>, bool) {
        let held = self.terminal.take();
        let sent = self.status == RequestStatus::Finished && held.is_none();
        self.status = RequestStatus::Finished;
        (held, sent)
    }

    pub(crate) fn record_saved_trajectory(&mut self, stored: bool) {
        let steps = if stored {
            self.completed[Phase::Denoise.index()]
        } else {
            0
        };
        if let Some(Event::Migratable {
            denoised_steps,
            stored_layout,
            ..
        }) = &mut self.terminal
        {
            *denoised_steps = steps;
            stored_layout.clear();
        }
    }

    pub(crate) fn upgrade_stop_terminal(&mut self) -> bool {
        if let Some(Event::Finished {
            reason: held,
            stop_reason,
            ..
        }) = &mut self.terminal
        {
            *held = FinishReason::Stop;
            *stop_reason = None;
            true
        } else {
            false
        }
    }

    pub(crate) fn terminal_held(&self, idle: bool, eos: &[u32]) -> bool {
        match &self.terminal {
            Some(Event::Migratable { .. }) => !idle,
            Some(Event::Finished { .. }) => self.awaits_acknowledgement(eos),
            _ => false,
        }
    }

    /// Whether a finished request's `Finished` waits for the daemon's decoder (SD §7.2 "Stop
    pub(crate) fn awaits_acknowledgement(&self, eos: &[u32]) -> bool {
        let Some(input) = self.generation() else {
            return false;
        };
        let Some(Event::Finished {
            reason,
            stop_reason,
            ..
        }) = &self.terminal
        else {
            return false;
        };
        let decoded = matches!(
            reason,
            FinishReason::Error | FinishReason::Cancelled | FinishReason::Aborted
        ) || (*reason == FinishReason::Stop && stop_reason.is_none());
        if input.stop_strings.is_empty() || decoded {
            return false;
        }

        let output = len32(self.token_ids.len()).saturating_sub(self.num_prompt_tokens);
        let end = (reason.clone(), stop_reason.clone());
        let unpublished = self
            .token_ids
            .last()
            .filter(|_| output > 0)
            .is_some_and(|&last| !self.publishes(last, Some(&end), eos));
        output.saturating_sub(u32::from(unpublished)) > self.num_acknowledged_tokens
    }

    pub(crate) fn holds_stage(&self, phase: Phase, group: &WorkerGroup) -> bool {
        match group.stage(phase) {
            Phase::Denoise => {
                self.scheduled[Phase::LatentPrepare.index()] > 0
                    && self.completed[Phase::Denoise.index()] < self.denoise_steps(group)
            }
            _ => self.in_flight(phase) > 0,
        }
    }

    pub(crate) fn finished_denoising(&self, group: &WorkerGroup) -> bool {
        self.completed[Phase::Denoise.index()] == self.denoise_steps(group)
    }

    pub(crate) fn held_stages_on(&self, group: &WorkerGroup) -> Vec<Phase> {
        let id = Some(group.id());
        Phase::ALL
            .into_iter()
            .filter(|&phase| {
                self.placement[phase.index()] == id
                    && group.stage(phase) == phase
                    && self.holds_stage(phase, group)
            })
            .collect()
    }
}

/// Token progress, readiness, stop conditions, speculation, and image spans (SD §3.3, §7.2).
impl Request {
    pub(crate) fn resumes(&self) -> bool {
        match &self.input {
            proto::request::Request::Generation(request) => request.is_migrated(),
            proto::request::Request::Diffusion(video) => video.trajectory.denoised_steps > 0,
        }
    }

    pub(crate) fn recorded_position(&self) -> u32 {
        self.generation()
            .and_then(|request| request.cache.resume)
            .map_or(0, |resume| resume.num_computed_tokens)
    }

    pub(crate) fn generated(&self) -> u32 {
        let resumed = self
            .generation()
            .map_or(0, |request| len32(request.generated_token_ids.len()));
        resumed.saturating_add(self.output_tokens())
    }

    pub(crate) fn in_flight(&self, phase: Phase) -> u32 {
        let index = phase.index();
        match (self.scheduled.get(index), self.completed.get(index)) {
            (Some(scheduled), Some(completed)) => scheduled.saturating_sub(*completed),
            _ => 0,
        }
    }

    pub(crate) fn idle(&self) -> bool {
        Phase::ALL
            .into_iter()
            .all(|phase| self.in_flight(phase) == 0)
    }

    pub(crate) fn image_spans(
        &self,
    ) -> impl Iterator<Item = (u32, u32, &ImageInput, &ImageEncoderInput)> + '_ {
        let images = self
            .generation()
            .map_or(&[][..], |request| &request.multimodal_inputs.images[..]);
        images
            .iter()
            .flat_map(|image| image.encoders.iter().map(move |input| (image, input)))
            .scan(0u32, |before, (image, input)| {
                // A block starts after the prompt tokens before its image and every earlier block.
                let start = image.position.saturating_add(*before);
                let rows = rows(input);
                *before = before.saturating_add(rows);
                Some((start, rows, image, input))
            })
    }

    pub(crate) fn needed(&self, phase: Phase, groups: &[WorkerGroup]) -> u32 {
        if self.is_video() {
            return self.video_needed(phase, groups);
        }
        match phase {
            Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill => u32::MAX,
            Phase::VisionEncode => self.encodings_of(ImageEncoder::Vision),
            Phase::LatentEncode => self.encodings_of(ImageEncoder::Latent),
            _ => 0,
        }
    }

    pub(crate) fn ready(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        if self.status != RequestStatus::Running {
            return false;
        }
        let Some(request) = self.generation() else {
            return self.video_ready(phase, groups);
        };
        let left = self
            .scheduled
            .get(phase.index())
            .is_some_and(|&scheduled| scheduled < self.needed(phase, groups));
        let Some(group) = self.placed(phase, groups).filter(|_| left) else {
            return false;
        };

        let computed = self.num_computed_tokens >= self.num_prompt_tokens;
        let speculates = groups.iter().any(|group| group.serves(Phase::Verify));
        let window = group.call_window();
        let acknowledged = request.stop_strings.is_empty() || self.unacknowledged() < window;
        // A request that transfers generates nothing past the first token its prompt samples: a
        // decode pipelined behind that chunk would keep a call of it in flight at every step, and
        // it would never be idle to lend.
        let generates = computed && !request.transfer;
        match phase {
            Phase::Prefill => acknowledged && !computed && self.idle() && !self.awaits_encoding(),
            Phase::VisionEncode => self.idle() && self.encodes_next(ImageEncoder::Vision, groups),
            Phase::LatentEncode => self.idle() && self.encodes_next(ImageEncoder::Latent, groups),
            Phase::Decode => {
                acknowledged && generates && !speculates && self.pipelines(request, window)
            }
            Phase::Verify => acknowledged && generates && speculates && self.idle(),
            Phase::Refill => {
                acknowledged
                    && computed
                    && speculates
                    && self.idle()
                    && self.num_draft_tokens < self.refill_end()
            }
            _ => false,
        }
    }

    pub(crate) fn ready_phases<'a>(
        &'a self,
        groups: &'a [WorkerGroup],
    ) -> impl Iterator<Item = Phase> + 'a {
        let order: &[Phase] = match pipeline(groups) {
            Some(pipeline) if self.is_video() => &pipeline.phases,
            _ if self.is_video() => &[],
            _ => &Phase::ALL,
        };
        order
            .iter()
            .copied()
            .filter(move |&phase| phase != Phase::Refill && self.ready(phase, groups))
    }

    /// The end the latest token of a token request gives it, if any (`S/output.rs:794-812`).
    pub(crate) fn check_stop(
        &self,
        token: u32,
        eos: &[u32],
    ) -> Option<(FinishReason, Option<StopReason>)> {
        let request = self.generation()?;
        let generated = usize::try_from(self.generated()).unwrap_or(usize::MAX);
        let floor = generated <= request.sampling.min_tokens;

        if !floor && request.stop_token_ids.contains(&token) {
            Some((FinishReason::Stop, Some(StopReason::Token(token))))
        } else if generated >= request.max_und_tokens {
            Some((FinishReason::MaxTokens, None))
        } else if !floor && !request.sampling.ignore_eos && eos.contains(&token) {
            Some((FinishReason::Eos, None))
        } else {
            None
        }
    }

    pub(crate) fn publishes(
        &self,
        token: u32,
        stop: Option<&(FinishReason, Option<StopReason>)>,
        eos: &[u32],
    ) -> bool {
        match stop {
            None => true,
            Some((_, Some(StopReason::Token(_)))) => self
                .generation()
                .is_some_and(|request| request.include_stop_token),
            Some((FinishReason::Eos, _)) => !eos.contains(&token),
            Some(_) => true,
        }
    }

    pub(crate) fn has_event_room(&self, phase: Phase) -> bool {
        let bound = |phase| output_bound(phase, self.draft_limit);
        let in_flight = Phase::ALL
            .into_iter()
            .map(|phase| self.in_flight(phase).saturating_mul(bound(phase)))
            .fold(0, u32::saturating_add);
        let needed = in_flight
            .saturating_add(TERMINAL_RESERVE)
            .saturating_add(bound(phase));
        self.event_credit >= needed
    }

    pub(crate) fn drafts(&self, eos: &[u32]) -> u32 {
        let Some(request) = self.generation() else {
            return 0;
        };
        if self.num_draft_tokens < self.num_computed_tokens {
            return 0;
        }

        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        let remaining = limit
            .saturating_sub(u64::from(self.generated()))
            .saturating_sub(1);
        let most = self
            .spec_token_ids
            .len()
            .min(self.draft_limit as usize)
            .min(usize::try_from(remaining).unwrap_or(usize::MAX));
        let proposals = self.spec_token_ids.get(..most).unwrap_or_default();

        let first = self.banned(eos, 0, &[]);
        let uniform = (1..=most)
            .take_while(|&ahead| {
                self.banned(eos, 0, proposals.get(..ahead).unwrap_or_default()) == first
            })
            .count();
        len32(uniform)
    }

    pub(crate) fn banned(&self, eos: &[u32], ahead: u32, drafts: &[u32]) -> Vec<u32> {
        let Some(request) = self.generation() else {
            return Vec::new();
        };
        let sampling = &request.sampling;
        let generated = self.generated_ids();

        let mut banned = Vec::new();
        let count = usize::try_from(self.generated().saturating_add(ahead)).unwrap_or(usize::MAX);
        if count.saturating_add(drafts.len()) < sampling.min_tokens {
            banned.extend_from_slice(eos);
        }
        for word in &sampling.bad_words_ids {
            let Some((&last, prefix)) = word.split_last() else {
                continue;
            };
            let matches = if prefix.len() <= drafts.len() {
                drafts.ends_with(prefix)
            } else {
                let (head, tail) = prefix.split_at(prefix.len() - drafts.len());
                tail == drafts && generated.ends_with(head)
            };
            if matches {
                banned.push(last);
            }
        }
        banned.sort_unstable();
        banned.dedup();
        banned
    }

    pub(crate) fn refill_start(&self, state: Option<(usize, u32)>) -> u32 {
        let start = self.num_draft_tokens;
        let resumes = match state {
            None => true,
            Some(_) if start == 0 => true,
            Some((class, block)) => {
                block > 0
                    && start.is_multiple_of(block)
                    && self.blocks.get(class).is_some_and(|table| {
                        let position = start / block - 1;
                        table.first <= position && position < table.end
                    })
            }
        };
        if resumes { start } else { 0 }
    }

    pub(crate) fn refill_end(&self) -> u32 {
        let image = self
            .image_spans()
            .filter(|&(_, rows, ..)| rows > 0)
            .find(|&(block, rows, ..)| block.saturating_add(rows) > self.num_draft_tokens);
        match image {
            Some((block, ..)) => block.saturating_sub(1).min(self.num_computed_tokens),
            None => self.num_computed_tokens,
        }
    }

    pub(crate) fn refill_chunk(&self, budget: u32, state: Option<(usize, u32)>) -> u32 {
        let start = self.refill_start(state);
        let target = self.refill_end();
        let mut end = start.saturating_add(budget).min(target);
        if end < target
            && let Some((_, block)) = state
            && block > 0
        {
            end = end / block * block;
        }
        end.saturating_sub(start)
    }

    pub(crate) fn clip_to_images(&self, tokens: u32) -> u32 {
        let start = self.num_computed_tokens;
        let mut end = start.saturating_add(tokens);
        for (index, (block, rows, _, input)) in self.image_spans().enumerate() {
            if block < start || rows == 0 {
                continue;
            }
            if block >= end {
                break;
            }

            let first = block == start;
            let held = self.holds_encoding(index);
            match input.encoder {
                ImageEncoder::Latent => return if first && held { rows } else { block - start },
                ImageEncoder::Vision if !held => return block - start,
                ImageEncoder::Vision if first => end = end.max(block.saturating_add(rows)),
                ImageEncoder::Vision if block.saturating_add(rows) > end => return block - start,
                ImageEncoder::Vision => {}
            }
        }
        end - start
    }

    fn output_tokens(&self) -> u32 {
        len32(self.token_ids.len()).saturating_sub(self.num_prompt_tokens)
    }

    /// The generated tokens in order: a resumed request's, which end its context, then this
    pub(super) fn generated_ids(&self) -> &[u32] {
        let resumed = self
            .generation()
            .map_or(0, |request| request.generated_token_ids.len());
        let start = (self.num_prompt_tokens as usize).saturating_sub(resumed);
        self.token_ids.get(start..).unwrap_or_default()
    }

    fn unacknowledged(&self) -> u32 {
        self.output_tokens()
            .saturating_sub(self.num_acknowledged_tokens)
    }

    fn placed<'a>(&self, phase: Phase, groups: &'a [WorkerGroup]) -> Option<&'a WorkerGroup> {
        let id = self.placement.get(phase.index()).copied().flatten()?;
        groups.iter().find(|group| group.id() == id)
    }

    fn holds_encoding(&self, index: usize) -> bool {
        self.encodings
            .get(index)
            .is_some_and(|(_, position)| position.is_some())
    }

    fn encodings_of(&self, kind: ImageEncoder) -> u32 {
        let lacking = self
            .image_spans()
            .enumerate()
            .filter(|(index, (_, _, _, input))| {
                input.encoder == kind && !self.holds_encoding(*index)
            })
            .count();
        let phase = match kind {
            ImageEncoder::Vision => Phase::VisionEncode,
            ImageEncoder::Latent => Phase::LatentEncode,
        };
        self.completed[phase.index()].saturating_add(len32(lacking))
    }

    fn awaits_encoding(&self) -> bool {
        self.image_spans()
            .enumerate()
            .any(|(index, (start, rows, _, _))| {
                start == self.num_computed_tokens && rows > 0 && !self.holds_encoding(index)
            })
    }

    fn encodes_next(&self, kind: ImageEncoder, groups: &[WorkerGroup]) -> bool {
        let computed = self.num_computed_tokens;
        let text = self.text_before(computed);
        let reach = self
            .placed(Phase::Prefill, groups)
            .map_or(u32::MAX, WorkerGroup::widest_prefill);

        for (index, (start, _, image, input)) in self.image_spans().enumerate() {
            if start < computed {
                continue;
            }
            let lacking = !self.holds_encoding(index);
            match input.encoder {
                ImageEncoder::Latent => {
                    return lacking && kind == ImageEncoder::Latent && start == computed;
                }
                ImageEncoder::Vision if lacking => {
                    let near = image.position <= text || image.position - text < reach;
                    return kind == ImageEncoder::Vision && near;
                }
                ImageEncoder::Vision => {}
            }
        }
        false
    }

    fn text_before(&self, position: u32) -> u32 {
        let rows = self
            .image_spans()
            .filter(|&(start, _, _, _)| start < position)
            .map(|(_, rows, _, _)| rows)
            .fold(0, u32::saturating_add);
        position.saturating_sub(rows)
    }

    fn pipelines(&self, request: &GenerationRequest, window: u32) -> bool {
        let ahead = self
            .in_flight(Phase::Prefill)
            .saturating_add(self.in_flight(Phase::Decode));
        if ahead == 0 {
            return true;
        }

        let others = Phase::ALL
            .into_iter()
            .filter(|phase| !matches!(phase, Phase::Prefill | Phase::Decode))
            .any(|phase| self.in_flight(phase) > 0);
        let single = request
            .sampling
            .bad_words_ids
            .iter()
            .all(|word| word.len() <= 1);
        !others && single && ahead < window && !self.reaches_limit()
    }

    pub(crate) fn reaches_limit(&self) -> bool {
        let Some(request) = self.generation() else {
            return false;
        };
        let ahead = [Phase::Prefill, Phase::Decode, Phase::Verify]
            .into_iter()
            .map(|phase| u64::from(self.in_flight(phase)))
            .sum::<u64>();
        let limit = u64::try_from(request.max_und_tokens).unwrap_or(u64::MAX);
        u64::from(self.generated()) + ahead >= limit
    }
}

/// A sum over a video request's conditions.
pub(super) fn condition_total(
    video: &DiffusionRequest,
    extent: impl Fn(&ConditionExtent) -> u64,
) -> u64 {
    video
        .conditions
        .iter()
        .map(extent)
        .fold(0, u64::saturating_add)
}

/// A video request's calls, products, and trajectory (SD §3.3, §3.8, §4.3, §4.4, §7.3).
impl Request {
    pub(crate) fn video_needed(&self, phase: Phase, groups: &[WorkerGroup]) -> u32 {
        let Some(video) = self.video() else {
            return 0;
        };
        let planned = |phase: Phase, own: u32| self.plan.map_or(own, |plan| plan[phase.index()]);
        match phase {
            Phase::MediaRead => u32::from(!video.conditions.is_empty()),
            Phase::TextEncode if self.found_conditioning() => 0,
            Phase::TextEncode | Phase::LatentPrepare | Phase::AudioDecode => planned(phase, 1),
            Phase::AudioEncode => u32::from(self.video_needed(Phase::AudioDecode, groups) > 0),
            Phase::Denoise => {
                let steps = self.serving(Phase::Denoise, groups);
                planned(phase, steps.map_or(0, WorkerGroup::denoise_steps))
            }
            Phase::VideoDecode | Phase::VideoEncode => {
                let units = planned(Phase::VideoDecode, video.sampling.video_units);
                units.div_ceil(self.width(groups))
            }
            Phase::Mux => self
                .video_needed(Phase::VideoEncode, groups)
                .saturating_add(1),
            _ => 0,
        }
    }

    pub(crate) fn denoise_steps(&self, group: &WorkerGroup) -> u32 {
        self.plan
            .map_or(group.denoise_steps(), |plan| plan[Phase::Denoise.index()])
    }

    pub(crate) fn video_ready(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        if self.video().is_none() || phase.index() >= Phase::COUNT {
            return false;
        }
        let needed = |phase: Phase| self.video_needed(phase, groups);
        let scheduled = |phase: Phase| self.scheduled[phase.index()];
        let completed = |phase: Phase| self.completed[phase.index()];
        let in_flight = |phase: Phase| scheduled(phase).saturating_sub(completed(phase));
        let done = |phase: Phase| completed(phase) >= needed(phase);
        let passed = |before: Phase| {
            let group = self.placement[before.index()];
            let along = group.is_some()
                && group == self.placement[phase.index()]
                && self
                    .serving(phase, groups)
                    .is_some_and(|group| group.orders_phases(before, phase));
            let count = if along {
                scheduled(before)
            } else {
                completed(before)
            };
            count >= needed(before)
        };

        if scheduled(phase) >= needed(phase) {
            return false;
        }
        if phase != Phase::MediaRead && !done(Phase::MediaRead) {
            return false;
        }
        if !self.crossed(phase, groups) {
            return false;
        }
        match phase {
            Phase::MediaRead | Phase::TextEncode => true,
            Phase::LatentPrepare => passed(Phase::TextEncode),
            Phase::Denoise => {
                passed(Phase::LatentPrepare)
                    && self
                        .serving(phase, groups)
                        .is_some_and(|group| in_flight(Phase::Denoise) < group.call_window())
            }
            Phase::VideoDecode => passed(Phase::Denoise) && in_flight(Phase::VideoDecode) == 0,
            Phase::AudioDecode => passed(Phase::Denoise),
            Phase::VideoEncode => completed(Phase::VideoDecode) > scheduled(Phase::VideoEncode),
            Phase::AudioEncode => done(Phase::AudioDecode),
            Phase::Mux => {
                let next = scheduled(Phase::Mux);
                let passed_on = if next < needed(Phase::VideoEncode) {
                    completed(Phase::VideoEncode) > next
                } else {
                    done(Phase::VideoEncode) && done(Phase::AudioEncode)
                };
                in_flight(Phase::Mux) == 0 && passed_on
            }
            _ => false,
        }
    }

    pub(crate) fn round_units(
        &self,
        phase: Phase,
        call: u32,
        groups: &[WorkerGroup],
    ) -> Range<u32> {
        let Some(video) = self.video() else {
            return 0..0;
        };
        if !matches!(phase, Phase::VideoDecode | Phase::VideoEncode) {
            return 0..0;
        }
        let (width, units) = (self.width(groups), video.sampling.video_units);
        let start = call.saturating_mul(width);
        if start >= units {
            return 0..0;
        }
        start..start.saturating_add(width).min(units)
    }

    pub(crate) fn round_of(&self, unit: u32, groups: &[WorkerGroup]) -> u32 {
        unit / self.width(groups)
    }

    pub(crate) fn results(
        &self,
        phase: Phase,
        call: u32,
        groups: &[WorkerGroup],
    ) -> (Vec<u32>, u32) {
        let last = call.saturating_add(1) == self.video_needed(phase, groups);
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for spec in products(groups) {
            let product = spec.product;
            match spec.extent {
                ProductBlocks::Request => {
                    let declared = self.result_position(product, 0, groups);
                    if spec.reader == phase && spec.writer != phase {
                        reads.extend(declared);
                    }
                    if spec.writer == phase && (phase != Phase::Denoise || last) {
                        writes.extend(declared);
                    }
                }
                ProductBlocks::Unit => {
                    let round = self.round_units(spec.writer, call, groups);
                    let blocks = |units: Range<u32>| -> Vec<u32> {
                        units
                            .filter_map(|unit| self.result_position(product, unit, groups))
                            .collect()
                    };
                    if spec.writer == phase {
                        if spec.reader == phase {
                            let before = round.start.checked_sub(1);
                            reads.extend(
                                before.and_then(|unit| self.result_position(product, unit, groups)),
                            );
                        }
                        writes.extend(blocks(round));
                    } else if spec.reader == phase && call < self.video_needed(spec.writer, groups)
                    {
                        reads.extend(blocks(round));
                    }
                }
            }
        }

        let count = u32::try_from(reads.len()).unwrap_or(u32::MAX);
        reads.append(&mut writes);
        (reads, count)
    }

    pub(crate) fn media_shape<'a>(
        &self,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a (Shape, u64, Vec<u64>)> {
        let video = self.video()?;
        self.serving(Phase::Denoise, groups)?.captured_media(video)
    }

    /// Whether a video request stores its trajectory before it leaves (SD §3.8, §7.3).
    pub(crate) fn stores_trajectory(&self) -> bool {
        let Some(video) = self.video() else {
            return false;
        };
        let preempted = matches!(
            self.terminal,
            Some(Event::Migratable {
                cause: MigrationCause::Drain | MigrationCause::Transfer,
                ..
            })
        );
        let attached = self.placement[Phase::Denoise.index()]
            .and_then(|group| self.slot_on(group))
            .is_some();
        preempted
            && video.trajectory.id.is_some()
            && self.completed[Phase::Denoise.index()] > 0
            && attached
    }

    pub(crate) fn trajectory_key(&self, seed: u64) -> Option<Key> {
        let video = self.video()?;
        let steps = self.completed[Phase::Denoise.index()];
        let trajectory = video.trajectory.id?;
        Some(Key(latent_content(seed, trajectory.get(), steps)))
    }

    pub(crate) fn restore_key(&self, seed: u64, groups: &[WorkerGroup]) -> Option<Key> {
        let trajectory = &self.video()?.trajectory;
        let steps = trajectory.denoised_steps;
        if steps == 0 || steps >= self.video_needed(Phase::Denoise, groups) {
            return None;
        }
        let seed = trajectory.state_seed.unwrap_or(seed);
        Some(Key(latent_content(seed, trajectory.id?.get(), steps)))
    }

    pub(crate) fn runs_to_end(&self, groups: &[WorkerGroup]) -> bool {
        self.is_video()
            && self.scheduled[Phase::Denoise.index()] >= self.video_needed(Phase::Denoise, groups)
    }

    pub(crate) fn progress(&self, phase: Phase, groups: &[WorkerGroup]) -> Option<Event> {
        self.video()?;
        let denoised = self.completed[Phase::Denoise.index()];
        let name = match phase {
            Phase::MediaRead | Phase::TextEncode => "preparing",
            Phase::LatentPrepare | Phase::Denoise
                if denoised >= self.video_needed(Phase::Denoise, groups) =>
            {
                "decoding"
            }
            Phase::LatentPrepare | Phase::Denoise => "denoising",
            Phase::VideoDecode | Phase::AudioDecode | Phase::VideoEncode | Phase::AudioEncode => {
                "decoding"
            }
            Phase::Mux => "finalizing",
            _ => return None,
        };
        Some(Event::MediaProgress {
            phase: name.to_owned(),
            completed_steps: denoised,
        })
    }

    pub(crate) fn declared(&self, groups: &[WorkerGroup]) -> Vec<(Phase, usize)> {
        products(groups)
            .iter()
            .enumerate()
            .flat_map(|(kind, spec)| {
                let count = usize::try_from(self.declares(spec)).unwrap_or(0);
                iter::repeat_n((spec.writer, kind), count)
            })
            .collect()
    }

    pub(crate) fn conditioning_position(&self, groups: &[WorkerGroup]) -> Option<u32> {
        self.result_position(Product::Conditioning, 0, groups)
    }

    pub(crate) fn result_position(
        &self,
        product: Product,
        index: u32,
        groups: &[WorkerGroup],
    ) -> Option<u32> {
        let mut position: u32 = 0;
        for spec in products(groups) {
            let count = self.declares(spec);
            if spec.product == product {
                return (index < count).then(|| position.saturating_add(index));
            }
            position = position.saturating_add(count);
        }
        None
    }

    fn found_conditioning(&self) -> bool {
        let held = self.encodings.first().is_some_and(|(_, at)| at.is_some());
        held && self.completed[Phase::TextEncode.index()] == 0
    }

    fn declares(&self, spec: &ProductSpec) -> u32 {
        let Some(video) = self.video() else {
            return 0;
        };
        let has =
            |extent: fn(&ConditionExtent) -> u64| u32::from(condition_total(video, extent) > 0);
        match (spec.extent, spec.product) {
            (ProductBlocks::Unit, _) => video.sampling.video_units,
            (_, Product::ConditionPixels) => has(|condition| condition.pixel_bytes / 3),
            (_, Product::ConditionSamples) => has(|condition| condition.audio_samples),
            (_, Product::VisionPixels) => has(|condition| condition.vision_patches),
            _ => 1,
        }
    }

    pub(crate) fn serving<'a>(
        &self,
        phase: Phase,
        groups: &'a [WorkerGroup],
    ) -> Option<&'a WorkerGroup> {
        match self.placement.get(phase.index()).copied().flatten() {
            Some(id) => groups.iter().find(|group| group.id() == id),
            None => groups.iter().find(|group| group.serves(phase)),
        }
    }

    fn width(&self, groups: &[WorkerGroup]) -> u32 {
        let Some(block) = self
            .serving(Phase::VideoDecode, groups)
            .and_then(|group| group.decoder_block(groups))
        else {
            return 1;
        };
        let units = block.ranks.len().saturating_mul(block.rank_units());
        u32::try_from(units).unwrap_or(u32::MAX).max(1)
    }

    fn crossed(&self, phase: Phase, groups: &[WorkerGroup]) -> bool {
        let group = self.placement[phase.index()];
        if group.is_none() || self.crossings.is_empty() {
            return true;
        }
        let call = self.scheduled[phase.index()];
        let (results, reads) = self.results(phase, call, groups);
        let read = &results[..(reads as usize).min(results.len())];
        self.crossings
            .iter()
            .filter(|(at, into, ..)| Some(*into) == group && read.contains(at))
            .all(|(.., state)| *state == Some(true))
    }

    pub(crate) fn reads_result(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        self.declared(groups)
            .get(at as usize)
            .and_then(|&(_, kind)| products(groups).get(kind))
            .is_some_and(|spec| self.video_needed(spec.reader, groups) > 0)
    }

    pub(crate) fn written(&self, at: u32, groups: &[WorkerGroup]) -> bool {
        let Some(&(phase, kind)) = self.declared(groups).get(at as usize) else {
            return false;
        };
        if Some(at) == self.conditioning_position(groups) && self.found_conditioning() {
            return true;
        }
        let spec = products(groups).get(kind);
        let unit = spec
            .filter(|spec| spec.extent == ProductBlocks::Unit)
            .and_then(|spec| self.result_position(spec.product, 0, groups))
            .map(|first| at.saturating_sub(first));
        let call = match unit {
            Some(unit) => self.round_of(unit, groups),
            None => self.video_needed(phase, groups).saturating_sub(1),
        };
        self.completed[phase.index()] > call || self.early.contains(&(phase, call))
    }
}

/// The ids of a token request's context, one per cache position, as the module documentation
/// lays it out: the prompt with each image block's rows (id 0) before the prompt token at its
/// image's position, then the tokens a resumed request generated.
fn context(request: &GenerationRequest) -> Vec<u32> {
    let prompt = &request.prompt_token_ids;
    let blocks: usize = request
        .multimodal_inputs
        .images
        .iter()
        .flat_map(|image| &image.encoders)
        .map(|input| rows(input) as usize)
        .sum();
    let mut ids = Vec::with_capacity(prompt.len() + blocks + request.generated_token_ids.len());

    let mut text = 0;
    for image in &request.multimodal_inputs.images {
        let at = (image.position as usize).clamp(text, prompt.len());
        ids.extend_from_slice(prompt.get(text..at).unwrap_or_default());
        text = at;
        for input in &image.encoders {
            ids.resize(ids.len() + rows(input) as usize, 0);
        }
    }
    ids.extend_from_slice(prompt.get(text..).unwrap_or_default());
    ids.extend_from_slice(&request.generated_token_ids);
    ids
}

/// The cache rows of an encoder input's block: its exact KV length, which admission requires.
fn rows(input: &ImageEncoderInput) -> u32 {
    input.num_cache_tokens.unwrap_or(0)
}

/// The most events one call of `phase` adds to its request's stream (SD §7.1).
const fn output_bound(phase: Phase, drafts: u32) -> u32 {
    match phase {
        Phase::Prefill | Phase::Refill | Phase::Decode => 4,
        Phase::Verify => 4u32.saturating_add(drafts),
        Phase::Denoise => 3,
        _ => 2,
    }
}

/// A count as the `u32` the request's counters hold, saturated.
fn len32(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}
