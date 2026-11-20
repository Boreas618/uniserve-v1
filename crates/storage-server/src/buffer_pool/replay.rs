//! The replay of a buffer pool's trace and the pool's states in the terms of the design model
//! (`specs/buffer-pool.md` §18): verification, not serving. The Storage Server records traces
//! ([`super::trace`]); this module, built for the buffer pool's tests and with the crate's
//! `verification` feature (the `buffer-pool-verify` command), reads them back.
//!
//! [`replay`] drives a new buffer pool with a trace's inputs, checks every completion it
//! produces against the run's, and writes after every input the pool's state in the terms of
//! the design model ([`stated`]), which `tools/verification/buffer-pool/scripts/steps.py` checks against the
//! model's steps. The enumeration of small configurations ([`super::enumeration`]) drives its
//! pools with the same inputs ([`apply`]) and writes its states in the same terms.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use storage::protocol::{Key, Segment};
use storage::runtime::{Completion, GroupId, OwnerId, Request, RequestId, Stamps, Tier};

use super::trace::{
    BORROW, CLOCK, CLOSE, COMPLETED, COMPLETION, DONE, ENDED, GIVE_BACK, GRANT, HOLD, HOLDINGS,
    IMAGE, Input, OPEN, PUBLISH, RELEASE_BORROWS, RELEASE_HOLDS, REQUEST, ROLL_BACK, START, TICK,
    Task, WITHDRAW,
};
use super::{Block, BufferPool, ClientId, Copy, Deferred, Held, Memories, QueueId, Target};

/// Acts on an input as the buffer pool's thread does: the replay's pool and
/// the enumeration's are driven by the same inputs the thread records. An
/// unreadable request is responded to by the thread and changes nothing.
///
/// Returns the pool's response to an input that has one (an `Open`, a grant, a
/// withdrawal): admitted, or refused and why, having changed nothing.
///
/// # Errors
///
/// Fails on an image that is not one.
pub(crate) fn apply(
    pool: &mut BufferPool,
    input: &Input,
) -> Result<Option<Result<(), String>>, String> {
    match input {
        Input::Image(image) => {
            *pool = rmp_serde::from_slice(image).map_err(|error| error.to_string())?;
        }
        Input::Open(client, open, _) => {
            return Ok(Some(pool.admit(*client, open).map(|_| ())));
        }
        Input::Close(client) => pool.end(*client),
        Input::Request(queue, record) => {
            if let Ok((id, request)) = Request::decode(record) {
                pool.take(*queue, id, request);
            }
        }
        Input::Completed(client, group, value) => pool.advance(*client, *group, *value),
        Input::Tick(now) => {
            pool.tick(*now);
        }
        Input::Start(_) => {}
        Input::Done(task, tokens) => pool.done(*task, *tokens),
        Input::Ended(task, ok) => pool.ended(*task, *ok),
        Input::Publish(epoch) => pool.commit_update(*epoch),
        Input::RollBack(epoch) => pool.roll_back(*epoch),
        Input::Hold(holder, keys) => {
            pool.hold(*holder, keys);
        }
        Input::ReleaseHolds(holder) => {
            pool.release_holds(*holder);
        }
        // The server records a grant or a withdrawal only of a region the pool names.
        Input::Grant(region, segment, first, units, _) => {
            let response = match pool.region_number(region) {
                Some(number) => pool.grant_segment(number, *segment, *first, *units),
                None => Err(format!("no region {region}")),
            };
            return Ok(Some(response));
        }
        Input::Withdraw(region, segment, _) => {
            let response = match pool.region_number(region) {
                Some(number) => pool.withdraw_segment(number, *segment),
                None => Err(format!("no region {region}")),
            };
            return Ok(Some(response));
        }
        Input::Borrow(peer, client, owner) => {
            pool.borrow(*peer, *client, *owner);
        }
        Input::GiveBack(client, owner) => {
            pool.give_back(*client, *owner);
        }
        Input::ReleaseBorrows(peer, lend) => {
            pool.release_borrows(*peer, *lend);
        }
    }
    Ok(None)
}

/// The response the run recorded for an input that has one.
fn recorded_response(input: &Input) -> Option<&Result<(), String>> {
    match input {
        Input::Open(_, _, response)
        | Input::Grant(.., response)
        | Input::Withdraw(_, _, response) => Some(response),
        _ => None,
    }
}

/// A response as a replay's report states it.
fn response_shown(response: &Result<(), String>) -> String {
    match response {
        Ok(()) => "admitted it".into(),
        Err(refusal) => format!("refused it ({refusal})"),
    }
}

/// The copies a completion asks a worker to run: the model's `ncopy`
/// counts them.
pub(crate) fn copies_asked(completion: &Completion) -> u32 {
    match completion {
        Completion::Copy { to, .. } => to.len() as u32,
        _ => 0,
    }
}

/// A completion's record as a replay states it.
fn shown(record: &[u8]) -> String {
    match Completion::decode(record) {
        Ok((request, completion)) => format!("{completion:?} for request {}", request.0),
        Err(error) => format!("an unreadable completion ({error})"),
    }
}

/// Replays the trace whose inputs are in the file `inputs` (the completions
/// are beside it, [`files`]) on a new buffer pool. Each completion the pool
/// produces is checked against the run's, in order; the pool's own check
/// holds after every input; and each task the run started is the next the
/// pool started. With `states`, the pool's state in the model's terms is
/// written there after every input ([`stated`], with [`classes`]), each
/// after the step that led to it (`step N N+1 <input>`, [`stated_input`])
/// and after the layout of the session ([`layout`]) whenever an input may
/// change it. The owners stated are those an `Attach` names. A run's last
/// completions may be missing from its file when the run stopped before it
/// wrote them; any other difference is an error.
///
/// Returns how many inputs of the trace it replayed, and how many of them were requests
/// taken.
///
/// # Errors
///
/// The first difference: the input after which it arose, with the run's
/// record and the replay's.
pub fn replay(inputs: &Path, mut states: Option<&mut dyn Write>) -> Result<(u64, u64), String> {
    let read =
        |path: &Path| std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()));
    let bytes = read(inputs)?;
    let mut records = Vec::new();
    for (at, kind, body) in frames(&bytes)? {
        // A clock record places the trace in time, a holdings record marks a report: no input.
        if kind == CLOCK || kind == HOLDINGS {
            continue;
        }
        let input = Input::decode(kind, body)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        records.push((at, input));
    }
    let completions = read(&inputs.with_extension("completions"))?;
    let mut recorded = VecDeque::new();
    for (at, kind, mut body) in frames(&completions)? {
        if kind != COMPLETION {
            return Err(format!("the completion at byte {at} is of the kind {kind}"));
        }
        recorded.push_back((at, queue(&mut body)?, body.to_vec()));
    }

    // An attach is written alike in every version, so this build's reads
    // each one, whatever its session's version.
    let mut owners = Vec::new();
    for (_, input) in &records {
        if let Input::Request(queue, record) = input
            && let Ok((_, Request::Attach { owner, .. })) = Request::decode(record)
            && !owners.contains(&(*queue, owner))
        {
            owners.push((*queue, owner));
        }
    }

    let mut pool = BufferPool::new((0, 0));
    let mut granted = Grants::default();
    let mut names = SessionNames::default();
    let mut started = VecDeque::new();
    let (mut copies, mut replayed, mut requests) = (0, 0, 0);
    let mut write = |text: String| match states.as_mut() {
        Some(states) => states
            .write_all(text.as_bytes())
            .map_err(|error| error.to_string()),
        None => Ok(()),
    };
    write(format!(
        "{}state 0\n{}\n\n",
        pool.replay_layout(&names),
        pool.replay_stated(&names, &owners, 0)
    ))?;
    for (at, input) in &records {
        let named = |pool: &BufferPool, names: &SessionNames| {
            format!(
                "the input at byte {at} ({})",
                stated_input(pool, names, input)
            )
        };
        if let Input::Start(task) = input {
            match started.pop_front() {
                Some(found) if found == *task => continue,
                found => {
                    return Err(format!(
                        "{}: the run started the task of request {}, the replay {:?}",
                        named(&pool, &names),
                        task.1.0,
                        found.map(|(_, request): Task| request.0)
                    ));
                }
            }
        }
        // The input as the pool it acts on names it: a closing session's
        // epoch is named before it closes.
        let text = stated_input(&pool, &names, input);
        let response = apply(&mut pool, input)
            .map_err(|error| format!("{}: {error}", named(&pool, &names)))?;
        // The replay's pool responds to an `Open`, a grant and a withdrawal as the run's did.
        if let (Some(ran), Some(replayed)) = (recorded_response(input), &response)
            && ran != replayed
        {
            return Err(format!(
                "{}: the run's pool {}, the replay's {}",
                named(&pool, &names),
                response_shown(ran),
                response_shown(replayed)
            ));
        }
        granted
            .follow(&pool, input)
            .map_err(|error| format!("{}: {error}", named(&pool, &names)))?;
        names.update(&pool.open_sessions());
        if let Input::Image(_) = input {
            // The tasks a pool started and the run did not record are gone with it.
            started.clear();
        }
        replayed += 1;
        if let Input::Request(..) = input {
            requests += 1;
        }

        while let Some((queue, request, completion)) = pool.next_completion() {
            copies += copies_asked(&completion);
            let mut record = Vec::new();
            completion.encode(request, &mut record);
            match recorded.pop_front() {
                Some((_, ran, ran_record)) if ran == queue && ran_record == record => {}
                Some((_, ran, ran_record)) => {
                    return Err(format!(
                        "after {}: the run completed {} on queue pair {ran:?}, the replay {completion:?} for request {} on {queue:?}",
                        named(&pool, &names),
                        shown(&ran_record),
                        request.0
                    ));
                }
                None => {}
            }
        }
        while let Some(task) = pool.next_started() {
            started.push_back(task);
        }
        while pool.next_stopped().is_some() {}
        pool.check()
            .map_err(|inconsistency| format!("after {}: {inconsistency}", named(&pool, &names)))?;
        granted
            .check(&pool)
            .map_err(|inconsistency| format!("after {}: {inconsistency}", named(&pool, &names)))?;

        let changes_layout = matches!(input, Input::Image(_) | Input::Open(..) | Input::Close(_));
        write(format!(
            "step {} {replayed} {}\n{}state {replayed}\n{}\n{}\n\n",
            replayed - 1,
            text,
            if changes_layout {
                pool.replay_layout(&names)
            } else {
                String::new()
            },
            pool.replay_stated(&names, &owners, copies),
            pool.replay_classes(&names)
        ))?;
    }
    if let Some((at, queue, record)) = recorded.pop_front() {
        return Err(format!(
            "the run completed {} on queue pair {queue:?} (byte {at} of its completions), and the replay did not",
            shown(&record)
        ));
    }
    Ok((replayed, requests))
}

/// The region condition of a replay: R10 read against the responses the run
/// recorded. Each memory space's memory is what the trace states it was
/// granted: the units of the segments an admitted `Open` stated and an admitted
/// grant added, less those of the segments an admitted withdrawal took out,
/// and, for a space new to the pool whose first region states no segment, the
/// units that region asks for on the device or its whole numbering on the
/// host. After every input, the bytes of each space's free ranges and of its
/// regions' units are exactly that memory, and the space's segment table is
/// the one the recorded responses leave. Nothing here reads the replay's own
/// responds or infers a response from the states that follow it: a response the
/// replay's pool gives otherwise is a difference of its own ([`replay`]).
#[derive(Default)]
struct Grants {
    /// Per memory space, by the name sessions state it under: its byte
    /// ranges as `(offset, bytes)`, sorted and joined.
    memory: BTreeMap<String, Vec<(u64, u64)>>,
    /// Per memory space, its segment table, by first unit.
    segments: BTreeMap<String, storage::runtime::Segments>,
    /// Per region, by its name: its memory space, the bytes of its unit and
    /// its reserved units, which no segment's grant allocates.
    regions: BTreeMap<String, (String, u64, u32)>,
}

impl Grants {
    /// Follows an input by the response the run recorded for it.
    ///
    /// # Errors
    ///
    /// A recorded grant or withdrawal of a region no recorded `Open` stated,
    /// or a withdrawal of a segment or of bytes the recorded responses never
    /// granted.
    fn follow(&mut self, pool: &BufferPool, input: &Input) -> Result<(), String> {
        match input {
            // The image is the recorded pool the trace goes on from.
            Input::Image(_) => self.restart(pool),
            Input::Open(_, open, Ok(())) => {
                for stated in &open.regions {
                    self.regions.entry(stated.name.clone()).or_insert_with(|| {
                        (stated.space.clone(), stated.unit_bytes, stated.reserved)
                    });
                    if !self.memory.contains_key(&stated.space) {
                        self.memory.insert(stated.space.clone(), Vec::new());
                        if stated.segments.is_empty() {
                            let end = match stated.tier {
                                Tier::Host => stated.limit,
                                Tier::Device | Tier::Remote => stated.reserved + stated.units,
                            };
                            let units = (stated.reserved, end - stated.reserved);
                            self.add(&stated.space, stated.unit_bytes, units);
                        }
                    }
                    for segment in &stated.segments {
                        let table = self.segments.entry(stated.space.clone()).or_default();
                        if !table.contains(segment) {
                            self.enter(&stated.name, *segment)?;
                        }
                    }
                }
            }
            Input::Grant(region, segment, first, units, Ok(())) => {
                self.enter(region, (*segment, *first, *units))?;
            }
            Input::Withdraw(region, segment, Ok(())) => {
                let (space, unit_bytes, reserved) = self.region(region)?;
                let table = self.segments.entry(space.clone()).or_default();
                let at = table
                    .iter()
                    .position(|(found, _, _)| found == segment)
                    .ok_or_else(|| {
                        format!(
                            "segment {}/{} was withdrawn and no recorded response granted it",
                            segment.epoch, segment.ordinal
                        )
                    })?;
                let (_, first, units) = table.remove(at);
                let from = first.max(reserved);
                let count = (first + units).saturating_sub(from);
                let ranges = self.memory.entry(space.clone()).or_default();
                let (offset, bytes) = (u64::from(from) * unit_bytes, u64::from(count) * unit_bytes);
                if bytes > 0 && !take_out(ranges, offset, bytes) {
                    return Err(format!(
                        "memory space {space}: bytes {offset}..{} were withdrawn and not granted",
                        offset + bytes
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The pool a trace goes on from: every space's memory and table as
    /// the image states them.
    fn restart(&mut self, pool: &BufferPool) {
        let (memory, segments, regions) = pool.snapshot_grants();
        self.memory = memory;
        self.segments = segments;
        self.regions = regions;
    }

    /// A region's memory space, unit bytes and reserved units.
    fn region(&self, name: &str) -> Result<(String, u64, u32), String> {
        self.regions
            .get(name)
            .cloned()
            .ok_or_else(|| format!("region {name} is in no recorded `Open`"))
    }

    /// Enters a segment of region `region` into its space's table, and the
    /// bytes of its units past the region's reserved ones into its memory.
    fn enter(&mut self, region: &str, stated: (Segment, u32, u32)) -> Result<(), String> {
        let (space, unit_bytes, reserved) = self.region(region)?;
        let (_, first, units) = stated;
        let table = self.segments.entry(space.clone()).or_default();
        let at = table.partition_point(|(_, from, _)| *from < first);
        table.insert(at, stated);
        let from = first.max(reserved);
        self.add(
            &space,
            unit_bytes,
            (from, (first + units).saturating_sub(from)),
        );
        Ok(())
    }

    /// Adds `units` (first, count) of `unit_bytes` bytes to a space's memory.
    fn add(&mut self, space: &str, unit_bytes: u64, units: (u32, u32)) {
        let ranges = self.memory.entry(space.to_owned()).or_default();
        let (first, count) = units;
        if count > 0 {
            ranges.push((u64::from(first) * unit_bytes, u64::from(count) * unit_bytes));
            *ranges = joined(std::mem::take(ranges));
        }
    }

    /// The region condition on `pool`.
    ///
    /// # Errors
    ///
    /// The first memory space whose memory or segment table is not what the
    /// recorded responses state.
    fn check(&self, pool: &BufferPool) -> Result<(), String> {
        pool.check_grants(&self.memory, &self.segments)
    }
}

impl BufferPool {
    /// Snapshots every space's held memory, segment table, and region metadata for `Grants::restart`.
    #[expect(
        clippy::type_complexity,
        reason = "mirrors Grants' three tables without introducing a one-off snapshot struct"
    )]
    fn snapshot_grants(
        &self,
    ) -> (
        BTreeMap<String, Vec<(u64, u64)>>,
        BTreeMap<String, storage::runtime::Segments>,
        BTreeMap<String, (String, u64, u32)>,
    ) {
        let mut memory = BTreeMap::new();
        let mut segments = BTreeMap::new();
        for (number, name) in self.spaces.iter().enumerate() {
            memory.insert(name.clone(), self.held_memory(number));
            let table = self.segments.get(number).cloned().unwrap_or_default();
            segments.insert(name.clone(), table);
        }
        let mut regions = BTreeMap::new();
        for region in &self.regions {
            let space = self.spaces[usize::from(region.space)].clone();
            let entry = (space, region.unit_bytes, region.span().0);
            regions.insert(region.name.clone(), entry);
        }
        (memory, segments, regions)
    }

    /// Checks every space's held memory and segment table against recorded grant responses.
    fn check_grants(
        &self,
        memory: &BTreeMap<String, Vec<(u64, u64)>>,
        segments: &BTreeMap<String, storage::runtime::Segments>,
    ) -> Result<(), String> {
        for (number, name) in self.spaces.iter().enumerate() {
            let held = self.held_memory(number);
            let granted = memory.get(name).map_or(&[][..], Vec::as_slice);
            if held != granted {
                return Err(format!(
                    "memory space {name}: the pool's free ranges and regions hold bytes {held:?}, the recorded responses granted {granted:?}"
                ));
            }
            let table = self.segments.get(number).map_or(&[][..], Vec::as_slice);
            let recorded = segments.get(name).map_or(&[][..], Vec::as_slice);
            if table != recorded {
                return Err(format!(
                    "memory space {name}: the pool's segment table is {table:?}, the recorded responses leave {recorded:?}"
                ));
            }
        }
        Ok(())
    }

    /// The bytes of memory space `space` that its free ranges and its regions' units hold,
    /// sorted and joined.
    fn held_memory(&self, space: usize) -> Vec<(u64, u64)> {
        let mut ranges: Vec<(u64, u64)> = self
            .quota
            .get(space)
            .into_iter()
            .flatten()
            .map(|(offset, bytes)| (*offset, *bytes))
            .collect();
        for region in self
            .regions
            .iter()
            .filter(|region| usize::from(region.space) == space)
        {
            let (mut next, limit) = region.span();
            let bytes = |first: u32, last: u32| {
                (
                    u64::from(first) * region.unit_bytes,
                    u64::from(last - first) * region.unit_bytes,
                )
            };
            for (first, count) in region.outside_runs() {
                if first > next {
                    ranges.push(bytes(next, first));
                }
                next = next.max(first + count);
            }
            if limit > next {
                ranges.push(bytes(next, limit));
            }
        }
        joined(ranges)
    }

    /// Currently open sessions sorted by client id.
    pub(crate) fn open_sessions(&self) -> Vec<(ClientId, u64)> {
        let mut open: Vec<(ClientId, u64)> = self
            .sessions
            .iter()
            .map(|(client, epoch)| (*client, *epoch))
            .collect();
        open.sort_unstable();
        open
    }
}

/// Byte ranges sorted, with those that touch or overlap joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|(_, bytes)| *bytes > 0);
    ranges.sort_unstable();
    let mut found: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (offset, bytes) in ranges {
        match found.last_mut() {
            Some((first, length)) if *first + *length >= offset => {
                *length = (*length).max(offset + bytes - *first);
            }
            _ => found.push((offset, bytes)),
        }
    }
    found
}

/// Takes `bytes` from `offset` out of joined ranges; false, changing
/// nothing, when a part of them is in none.
fn take_out(ranges: &mut Vec<(u64, u64)>, offset: u64, bytes: u64) -> bool {
    let Some(at) = ranges
        .iter()
        .position(|(first, length)| *first <= offset && offset + bytes <= first + length)
    else {
        return false;
    };
    let (first, length) = ranges.remove(at);
    let tail = (offset + bytes, first + length - offset - bytes);
    for piece in [(first, offset - first), tail] {
        if piece.1 > 0 {
            ranges.push(piece);
        }
    }
    *ranges = joined(std::mem::take(ranges));
    true
}

/// The names of the sessions in the terms of [`stated`], which qualify
/// their owners and groups (`<session>.<owner>`, `<session>.g<group>`). A
/// session is one of the model's epochs (`KvCore`'s `Epochs`: the clients,
/// one session each), named after its engine epoch: `e<epoch>`, or
/// `e<epoch>-<n>` for the n-th session of an epoch that had others, as an
/// engine with a parked standby has (a session per engine). A session is
/// named when it opens and keeps its name until it closes, so a standby's
/// session keeps its name when the serving engine's session closes and the
/// standby takes over. A session never named is `e<epoch>`. A closed
/// session's name stays with its client until the client opens a session
/// again, so that what outlives the session (an import's task, R9) is named
/// by the session it was the owner's in.
#[derive(Clone, Default)]
pub(crate) struct SessionNames {
    names: BTreeMap<ClientId, String>,
    /// The names of closed sessions, by client.
    closed: BTreeMap<ClientId, String>,
    /// Per engine epoch, the sessions of it named so far.
    opened: BTreeMap<u64, u32>,
}

impl SessionNames {
    /// Names the open `(client, epoch)` sessions that have no name yet, in the
    /// order of their clients, and sets aside those of closed sessions.
    pub(crate) fn update(&mut self, open: &[(ClientId, u64)]) {
        let closing: Vec<ClientId> = self
            .names
            .keys()
            .filter(|client| open.iter().all(|(id, _)| id != *client))
            .copied()
            .collect();
        for client in closing {
            if let Some(name) = self.names.remove(&client) {
                self.closed.insert(client, name);
            }
        }
        for &(client, epoch) in open {
            if self.names.contains_key(&client) {
                continue;
            }
            self.closed.remove(&client);
            let count = self.opened.entry(epoch).or_insert(0);
            *count += 1;
            let name = match *count {
                1 => format!("e{epoch}"),
                n => format!("e{epoch}-{n}"),
            };
            self.names.insert(client, name);
        }
    }

    /// The name of a client's session given its current open epoch (if any): its open session's,
    /// else its last closed session's; `e?` for a client that never had one named.
    fn of(&self, epoch: Option<u64>, client: ClientId) -> String {
        match epoch {
            None => self
                .closed
                .get(&client)
                .cloned()
                .unwrap_or_else(|| "e?".to_owned()),
            Some(epoch) => self
                .names
                .get(&client)
                .cloned()
                .unwrap_or_else(|| format!("e{epoch}")),
        }
    }
}

/// An input to `pool` as `tools/verification/buffer-pool/scripts/steps.py` reads it: its
/// kind, and what it names in the terms of [`stated`] (owners and groups
/// qualified by their session's name, positions by number, keys by their
/// 32 bytes in hex, stamps as `<group>:<sequence>`, a request's session as
/// `e=`; an update's commit and rollback name the engine epoch, `e<epoch>`).
pub(crate) fn stated_input(pool: &BufferPool, names: &SessionNames, input: &Input) -> String {
    let session = |client: ClientId| names.of(pool.epoch(client), client);
    match input {
        Input::Image(_) => "image".into(),
        Input::Open(_, _, response) => format!("open ok={}", u8::from(response.is_ok())),
        Input::Close(client) => format!("close e={}", session(*client)),
        Input::Request(queue, record) => match Request::decode(record) {
            Ok((_, request)) => stated_request(&request, &session(queue.0), &session),
            Err(_) => "unreadable".into(),
        },
        Input::Completed(client, group, value) => format!(
            "completed g={}.g{} value={value}",
            session(*client),
            group.0
        ),
        Input::Tick(_) => "tick".into(),
        Input::Start(_) => "start".into(),
        Input::Done(..) => "done".into(),
        Input::Ended(_, ok) => format!("ended ok={}", u8::from(*ok)),
        Input::Publish(epoch) => format!("publish e=e{epoch}"),
        Input::RollBack(epoch) => format!("roll-back e=e{epoch}"),
        Input::Hold(..) => "hold".into(),
        Input::ReleaseHolds(_) => "release-holds".into(),
        Input::Grant(.., response) => format!("grant ok={}", u8::from(response.is_ok())),
        Input::Withdraw(_, _, response) => format!("withdraw ok={}", u8::from(response.is_ok())),
        Input::Borrow(_, client, owner) => format!("borrow o={}.{}", session(*client), owner.0),
        Input::GiveBack(client, owner) => format!("give-back o={}.{}", session(*client), owner.0),
        // The borrows of one lend, or every borrow of the peer.
        Input::ReleaseBorrows(_, Some((client, owner))) => {
            format!("release-borrows o={}.{}", session(*client), owner.0)
        }
        Input::ReleaseBorrows(_, None) => "release-borrows".into(),
    }
}

/// A request as [`stated_input`] states it, on a queue pair of the session named `session`;
/// `of` names the session of another client, as a lender's.
fn stated_request(request: &Request, session: &str, of: &dyn Fn(ClientId) -> String) -> String {
    let owned = |owner: &OwnerId| format!("{session}.{}", owner.0);
    let keys = |keys: &[Key]| {
        let named: Vec<String> = keys.iter().map(Key::hex).collect();
        named.join(",")
    };
    let after = |stamps: &Stamps| {
        let named: Vec<String> = stamps
            .iter()
            .map(|(group, at)| format!("{session}.g{}:{at}", group.0))
            .collect();
        named.join(",")
    };
    let span = |at: u32, count: usize| {
        let named: Vec<String> = (0..count as u32)
            .map(|offset| (at + offset).to_string())
            .collect();
        named.join(",")
    };
    let text = match request {
        Request::Attach { owner, group } => {
            format!("attach o={} g={session}.g{}", owned(owner), group.0)
        }
        Request::Detach {
            owner,
            after: stamps,
        } => format!("detach o={} after={}", owned(owner), after(stamps)),
        Request::Allocate {
            owner,
            class,
            at,
            count,
            ..
        } => {
            format!(
                "allocate o={} class={class} ps={}",
                owned(owner),
                span(*at, *count as usize)
            )
        }
        Request::Pin {
            owner,
            class,
            at,
            keys: named,
        } => format!(
            "pin o={} class={class} ps={} ks={}",
            owned(owner),
            span(*at, named.len()),
            keys(named)
        ),
        Request::Release {
            owner,
            class,
            at,
            count,
            after: stamps,
        } => format!(
            "release o={} class={class} ps={} after={}",
            owned(owner),
            span(*at, *count as usize),
            after(stamps)
        ),
        Request::Commit {
            owner,
            class,
            at,
            key,
            after: stamps,
            ..
        } => format!(
            "commit o={} class={class} ps={at} ks={} after={}",
            owned(owner),
            keys(&[*key]),
            after(stamps)
        ),
        Request::Clone {
            owner,
            class,
            at,
            key,
        } => {
            format!(
                "clone o={} class={class} ps={at} ks={}",
                owned(owner),
                keys(&[*key])
            )
        }
        Request::Lend {
            owner,
            after: stamps,
            ..
        } => format!("lend o={} after={}", owned(owner), after(stamps)),
        Request::Import {
            owner,
            tables,
            lender,
            ..
        } => {
            // The positions of the KV class; a table of another class names its class.
            let class = tables
                .iter()
                .map(|(class, ..)| *class)
                .find(|class| *class != 0)
                .unwrap_or(0);
            let positions: Vec<String> = tables
                .iter()
                .filter(|(class, ..)| *class == 0)
                .flat_map(|(_, at, count)| *at..at.saturating_add(*count))
                .map(|position| position.to_string())
                .collect();
            // A lend of this pool by its owner; one of another host's pool as `-`.
            let lent = if lender.endpoint.is_none() {
                format!("{}.{}", of(lender.session), lender.owner.0)
            } else {
                "-".to_owned()
            };
            format!(
                "import o={} class={class} ps={} lender={lent}",
                owned(owner),
                positions.join(",")
            )
        }
        Request::Evict { keys: named } => format!("evict ks={}", keys(named)),
        Request::Victims { .. } => "victims".into(),
        Request::List => "list".into(),
        Request::Resize { .. } => "resize".into(),
        Request::Tail { .. } => "tail".into(),
        Request::Load {
            owner,
            class,
            at,
            keys: named,
        } => format!(
            "load o={} class={class} ps={} ks={}",
            owned(owner),
            span(*at, named.len()),
            keys(named)
        ),
        Request::Store {
            group,
            keys: named,
            tier,
        } => {
            let tier = match tier {
                Tier::Device => "device",
                Tier::Host => "host",
                Tier::Remote => "remote",
            };
            format!(
                "store g={session}.g{} ks={} tier={tier}",
                group.0,
                keys(named)
            )
        }
        Request::Save { owner, key, .. } => format!("save o={} ks={}", owned(owner), keys(&[*key])),
        Request::Restore { owner, key } => {
            format!("restore o={} ks={}", owned(owner), keys(&[*key]))
        }
        Request::Finish {
            ok, after: stamps, ..
        } => format!("finish ok={} after={}", u8::from(*ok), after(stamps)),
        Request::Prefetch {
            group,
            class,
            keys: named,
            ..
        } => {
            format!(
                "prefetch g={session}.g{} class={class} ks={}",
                group.0,
                keys(named)
            )
        }
        Request::Replicate {
            owner,
            class,
            at,
            group,
            after: stamps,
            ..
        } => format!(
            "replicate o={} class={class} ps={at} to={session}.g{} after={}",
            owned(owner),
            group.0,
            after(stamps)
        ),
    };
    format!("{text} e={session}")
}

impl BufferPool {
    /// What a state in the model's terms leaves out and the model has no terms
    /// for, in lines that start with `#`, which `tools/verification/buffer-pool/scripts/steps.py`
    /// reads and `agreement.py` never sees.
    pub(crate) fn replay_classes(&self, names: &SessionNames) -> String {
        let classes: BTreeMap<String, u8> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.class != 0)
            .map(|(key, entry)| (key.hex(), entry.class))
            .collect();
        let mut lines: Vec<String> = classes
            .into_iter()
            .map(|(key, class)| format!("# class {key} {class}"))
            .collect();
        // A key cached on the device in several regions (one per layout): the
        // model caches a key in one device block.
        let mut copies: Vec<String> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.device.len() > 1)
            .map(|(key, entry)| format!("# device {} {}", key.hex(), entry.device.len()))
            .collect();
        copies.sort_unstable();
        lines.extend(copies);
        // The units of an owner's tables of the other classes, in any region:
        // a draft model's cache pages, say, taken from the region of the class 0.
        let mut held = Vec::new();
        for ((client, number), owner) in &self.owners {
            if !self.sessions.contains_key(client) {
                continue;
            }
            for (class, table) in owner.tables.iter().enumerate().skip(1) {
                // Each run of a block as `region:first-last`, or `region:unit`.
                let units: Vec<String> = table
                    .values()
                    .flat_map(|entry| entry.block().stated())
                    .map(|(region, first, count)| match count {
                        1 => format!("{region}:{first}"),
                        _ => format!("{region}:{first}-{}", first + count - 1),
                    })
                    .collect();
                if !units.is_empty() {
                    held.push(format!(
                        "# held {}.{} class={class} {}",
                        names.of(self.epoch(*client), *client),
                        number.0,
                        units.join(" ")
                    ));
                }
            }
        }
        held.sort_unstable();
        lines.extend(held);
        lines.join("\n")
    }

    /// The layout of the pool's sessions in the terms of [`Self::replay_stated`], or `layout
    /// none` while no session is open.
    pub(crate) fn replay_layout(&self, names: &SessionNames) -> String {
        if self.sessions.is_empty() {
            return "layout none\n".into();
        }
        let mut text = String::new();
        // By epoch, session and group.
        let groups: BTreeMap<(u64, ClientId, u8), _> = self
            .groups
            .iter()
            .filter_map(|((client, group), found)| {
                let epoch = self.sessions.get(client)?;
                Some(((*epoch, *client, group.0), found))
            })
            .collect();
        let mut named = BTreeSet::new();
        for ((_, client, group), found) in groups {
            let kv: Vec<u8> = found
                .regions
                .first()
                .into_iter()
                .flatten()
                .copied()
                .collect();
            named.extend(kv.iter().copied());
            named.insert(found.slots);
            let kv: Vec<String> = kv.iter().map(u8::to_string).collect();
            let parts = found.parts.first().copied().unwrap_or(Memories::NONE);
            let parts: Vec<String> = parts.iter().map(|memory| format!("m{memory}")).collect();
            let _ = writeln!(
                text,
                "layout group {}.g{group} memory m{} rows {} kv {} parts {}",
                names.of(self.epoch(client), client),
                found.memory,
                found.slots,
                kv.join(","),
                parts.join(",")
            );
        }
        let mut sessions: Vec<(u64, ClientId)> = self
            .sessions
            .iter()
            .map(|(client, epoch)| (*epoch, *client))
            .collect();
        sessions.sort_unstable();
        for (_, client) in sessions {
            let _ = writeln!(
                text,
                "layout session {}",
                names.of(self.epoch(client), client)
            );
        }
        let hosts: BTreeSet<u8> = self
            .classes
            .values()
            .flat_map(|(classes, _)| {
                classes
                    .iter()
                    .filter_map(|class| class.host.map(|(region, _)| region))
            })
            .collect();
        for region in &hosts {
            let _ = writeln!(text, "layout host {region}");
        }
        for region in named.iter().chain(&hosts) {
            if let Some(found) = self.regions.get(usize::from(*region)) {
                let _ = writeln!(
                    text,
                    "layout region {region} space {} bytes {}",
                    found.space, found.unit_bytes
                );
            }
        }
        text
    }

    /// The pool's state in the terms of the design model, one line per fact.
    pub(crate) fn replay_stated(
        &self,
        names: &SessionNames,
        owners: &[(QueueId, OwnerId)],
        copies: u32,
    ) -> String {
        let unit = |block: &Rc<Block>| {
            let runs: Vec<String> = block
                .stated()
                .into_iter()
                .map(|run| format!("{}:{}", run.0, run.1))
                .collect();
            runs.join("+")
        };
        let units = |blocks: BTreeSet<String>| blocks.into_iter().collect::<Vec<_>>().join(" ");
        // Memories by their numbers: `m2,m3`.
        let bits = |memories: Memories| {
            let named: Vec<String> = memories.iter().map(|memory| format!("m{memory}")).collect();
            named.join(",")
        };
        let mut lines = vec![format!("ncopy {copies}")];

        // Each group of an open session, qualified by its epoch.
        let group_name = |client: ClientId, group: GroupId| {
            format!("{}.g{}", names.of(self.epoch(client), client), group.0)
        };
        let owner_name = |client: ClientId, owner: OwnerId| {
            format!("{}.{}", names.of(self.epoch(client), client), owner.0)
        };
        let completed: BTreeMap<String, u64> = self
            .groups
            .iter()
            .filter(|((client, _), _)| self.sessions.contains_key(client))
            .map(|((client, group), found)| (group_name(*client, *group), found.completed))
            .collect();
        lines.push(
            completed
                .iter()
                .fold("completed".to_owned(), |line, (group, at)| {
                    format!("{line} {group}={at}")
                }),
        );

        // Each of the model's epochs the state names: an open session, with its
        // engine epoch's trial; and an engine epoch with no session open that is
        // still on trial, or whose update was rolled back and that made a copy
        // still cached (R8), as `e<epoch>`.
        let trial = |epoch: u64| match self.trial.get(&epoch) {
            Some(true) => "yes",
            Some(false) => "no",
            None => "rolled",
        };
        for (client, epoch) in &self.sessions {
            let name = names.of(self.epoch(*client), *client);
            lines.push(format!("epoch {name} open trial={}", trial(*epoch)));
        }
        let mut closed: BTreeSet<u64> = self
            .trial
            .iter()
            .filter(|(_, trial)| **trial)
            .map(|(epoch, _)| *epoch)
            .collect();
        closed.extend(
            self.cache
                .values()
                .flat_map(|entry| entry.copies().filter_map(|(_, maker)| *maker)),
        );
        for epoch in closed {
            if !self.sessions.values().any(|of| *of == epoch) {
                lines.push(format!("epoch e{epoch} closed trial={}", trial(epoch)));
            }
        }

        // The free units as runs, `region:first-last` or `region:unit` for one,
        // each as long as it can be, by region and first unit: a state grows with
        // what is held, not with the regions' size.
        let mut free = Vec::new();
        for (id, region) in self.regions.iter().enumerate() {
            let mut runs: Vec<(u32, u32)> = region
                .free_runs()
                .filter(|(_, count)| *count > 0)
                .map(|(first, count)| (first, first + count - 1))
                .collect();
            runs.sort_unstable();
            let mut joined: Vec<(u32, u32)> = Vec::with_capacity(runs.len());
            for (first, last) in runs {
                match joined.last_mut() {
                    Some(previous) if previous.1 + 1 == first => previous.1 = last,
                    _ => joined.push((first, last)),
                }
            }
            free.extend(joined.into_iter().map(|(first, last)| {
                if first == last {
                    format!("{id}:{first}")
                } else {
                    format!("{id}:{first}-{last}")
                }
            }));
        }
        lines.push(format!("free {}", free.join(" ")));

        // An owner's number is taken once on its queue pair: a number at or
        // below the highest taken there that names no owner is of one that is
        // gone. The owners stated are those of `owners` and every live one (a
        // pool's image hands over owners no input of the trace attaches), of
        // the open sessions.
        let mut stated_owners = BTreeMap::new();
        for (queue, number) in owners {
            if !self.sessions.contains_key(&queue.0)
                || self.owners.contains_key(&(queue.0, *number))
            {
                continue;
            }
            let taken = self.numbers.get(queue).map_or(0, |numbers| numbers.0);
            let is = if number.0 <= taken { "gone" } else { "new" };
            let name = owner_name(queue.0, *number);
            stated_owners.insert(name.clone(), format!("owner {name} {is}"));
        }
        for ((client, number), owner) in &self.owners {
            if !self.sessions.contains_key(client) {
                continue;
            }
            let name = owner_name(*client, *number);
            let mut line = format!(
                "owner {name} live {} slot={}",
                group_name(*client, owner.group),
                unit(&owner.slot)
            );
            for (position, held) in owner.tables.first().into_iter().flatten() {
                let kind = if matches!(held, Held::Private(_)) {
                    "private"
                } else {
                    "shared"
                };
                let _ = write!(line, " p{position}={kind}:{}", unit(held.block()));
            }
            stated_owners.insert(name, line);
        }
        lines.extend(stated_owners.into_values());

        let mut valid = BTreeMap::new();
        let mut note = |block: &Rc<Block>| {
            // A noted block is a KV block, never a slot row, so its validity names its memories.
            let held_in = block.valid.get().memories().unwrap_or(Memories::NONE);
            let memories: Vec<String> = held_in.iter().map(|memory| format!("m{memory}")).collect();
            valid.insert(unit(block), memories.join(" "));
        };
        for owner in self.owners.values() {
            owner
                .tables
                .first()
                .into_iter()
                .flatten()
                .for_each(|(_, held)| note(held.block()));
        }
        // A commit that waits holds its block, whose memories the commit's
        // effect keeps when the owner is gone.
        for (_, work) in self.groups.values().flat_map(|group| &group.deferred) {
            if let Deferred::Commit { block, .. } = work {
                note(block);
            }
        }
        for (key, entry) in &self.cache {
            entry.device.iter().for_each(|(block, _)| note(block));
            entry.host.iter().for_each(|(block, ..)| note(block));
            let device = entry
                .device
                .first()
                .map_or("-".to_owned(), |(block, _)| unit(block));
            let host = entry
                .host
                .as_ref()
                .map_or("-".to_owned(), |(block, ..)| unit(block));
            // The epoch on trial each copy is visible to alone (R8), or `-`.
            let maker =
                |maker: Option<u64>| maker.map_or("-".to_owned(), |epoch| format!("e{epoch}"));
            let made = entry
                .device
                .first()
                .map_or("-".to_owned(), |(_, of)| maker(*of));
            let host_made = entry
                .host
                .as_ref()
                .map_or("-".to_owned(), |(_, of, _)| maker(*of));
            lines.push(format!(
                "key {} d={device} h={host} remote={} vd={made} vh={host_made}",
                key.hex(),
                u8::from(entry.remote)
            ));
        }
        lines.extend(
            valid
                .into_iter()
                .map(|(unit, memories)| format!("valid {unit} {memories}").trim_end().to_owned()),
        );

        let copy_line = |client: ClientId, copy: &Copy| {
            // The key a copy caches its block under: a load's, a store's and a
            // save's; a clone and a restore cache nothing.
            let key = match &copy.to {
                Target::Owner { key: Some(key), .. } | Target::Entry { key, .. } => key.hex(),
                _ => "-".to_owned(),
            };
            let (kind, owner, position, memory) = match copy.to {
                Target::Owner {
                    owner,
                    at,
                    key: None,
                    ..
                } => (
                    "clone",
                    owner_name(client, owner),
                    at.to_string(),
                    copy.memory,
                ),
                Target::Owner {
                    owner,
                    at,
                    key: Some(_),
                    ..
                } => (
                    "load",
                    owner_name(client, owner),
                    at.to_string(),
                    copy.memory,
                ),
                Target::Slot { owner } => (
                    "restore",
                    owner_name(client, owner),
                    "-".to_owned(),
                    Memories::NONE,
                ),
                Target::Entry { .. }
                    if copy
                        .reads
                        .first()
                        .is_some_and(|block| block.class.is_none()) =>
                {
                    // A save reads its owner's slot, while that owner is there.
                    let owner = self
                        .owners
                        .iter()
                        .find(|(_, owner)| Rc::ptr_eq(&owner.slot, &copy.reads[0]));
                    let owner =
                        owner.map_or("-".to_owned(), |((of, owner), _)| owner_name(*of, *owner));
                    ("save", owner, "-".to_owned(), Memories::NONE)
                }
                _ => ("store", "-".to_owned(), "-".to_owned(), Memories::NONE),
            };
            // A copy into device memory writes one memory.
            let memory = memory
                .iter()
                .next()
                .map_or("-".to_owned(), |memory| format!("m{memory}"));
            // The host parts a store or a save writes: a store's fill those its
            // host block lacks, otherwise those of its group.
            let parts = if matches!(kind, "store" | "save") {
                bits(copy.memory)
            } else {
                String::new()
            };
            // The session whose request asked for the copy.
            format!(
                "kind={kind} o={owner} p={position} read={} write={} fill={} mem={memory} k={key} parts={parts} s={}",
                unit(&copy.reads[0]),
                unit(&copy.write),
                u8::from(copy.fill),
                names.of(self.epoch(client), client)
            )
        };

        // The stamps work still waits for: the one it waits at and those of its
        // `rest` that its group's `completed` word has not reached, by group.
        let pending = |client: ClientId, at: (GroupId, u64), rest: &Stamps| {
            let completed = |group: GroupId| {
                self.groups
                    .get(&(client, group))
                    .map_or(0, |found| found.completed)
            };
            let waits: BTreeMap<String, u64> = std::iter::once(at)
                .chain(rest.iter().copied())
                .filter(|(group, stamp)| *stamp > completed(*group))
                .map(|(group, stamp)| (group_name(client, group), stamp))
                .collect();
            let named: Vec<String> = waits
                .into_iter()
                .map(|(group, stamp)| format!("{group}:{stamp}"))
                .collect();
            named.join(",")
        };

        for ((client, group), found) in &self.groups {
            for (stamp, work) in &found.deferred {
                let at = (*group, *stamp);
                match work {
                    Deferred::Release { blocks } => {
                        let held: BTreeSet<String> = blocks.iter().map(&unit).collect();
                        lines.push(format!(
                            "release after={} {}",
                            pending(*client, at, &Vec::new()),
                            units(held)
                        ));
                    }
                    Deferred::Commit {
                        owner,
                        at: position,
                        block,
                        key,
                        rest,
                        ..
                    } => lines.push(format!(
                        "commit o={} p={position} u={} k={} after={}",
                        owner_name(*client, *owner),
                        unit(block),
                        key.hex(),
                        pending(*client, at, rest)
                    )),
                    Deferred::Finish {
                        queue,
                        copy,
                        ok,
                        rest,
                        ..
                    } => {
                        let copies = self
                            .copies
                            .get(&(*queue, *copy))
                            .map_or(&[][..], Vec::as_slice);
                        let after = pending(*client, at, rest);
                        lines.extend(copies.iter().map(|copy| {
                            format!(
                                "finish ok={} after={after} {}",
                                u8::from(*ok),
                                copy_line(queue.0, copy)
                            )
                        }));
                    }
                    Deferred::Lend { owner, rest, .. } => lines.push(format!(
                        "lend o={} after={}",
                        owner_name(*client, *owner),
                        pending(*client, at, rest)
                    )),
                    Deferred::Replicate {
                        owner,
                        at: position,
                        block,
                        to,
                        rest,
                        ..
                    } => lines.push(format!(
                        "replicate o={} p={position} to={} u={} after={}",
                        owner_name(*client, *owner),
                        group_name(*client, *to),
                        unit(block),
                        pending(*client, at, rest)
                    )),
                }
            }
        }

        // A lend that stands, of an owner that is there: a lend of an owner that is gone lends
        // nothing, as none stands.
        for (client, owner) in self.lends.keys() {
            if self.sessions.contains_key(client) && self.owners.contains_key(&(*client, *owner)) {
                lines.push(format!("lent o={}", owner_name(*client, *owner)));
            }
        }
        // A borrow of a lend holds the lent blocks for another host's import, whichever peer holds
        // it.
        for ((_, client, owner), blocks) in &self.borrows {
            let held: BTreeSet<String> = blocks.iter().map(&unit).collect();
            lines.push(
                format!("borrow o={} {}", owner_name(*client, *owner), units(held))
                    .trim_end()
                    .to_owned(),
            );
        }

        for (task, copies) in &self.copies {
            let expired = u8::from(!self.responses.contains_key(task));
            // An import, of pages or of none: the block each position takes, and the lent blocks
            // it reads.
            if let Some(importing) = self.imports.get(task) {
                let mut line = format!("task import o={}", owner_name(task.0.0, importing.owner));
                let mut reads = BTreeSet::new();
                for copy in copies {
                    if let Target::Import { class, at, .. } = copy.to {
                        let place = if class == 0 {
                            format!("p{at}")
                        } else {
                            format!("c{class}p{at}")
                        };
                        let _ = write!(line, " {place}={}", unit(&copy.write));
                    }
                    reads.extend(copy.reads.iter().map(&unit));
                }
                let reads: Vec<String> = reads.into_iter().collect();
                let reads = if reads.is_empty() {
                    "-".to_owned()
                } else {
                    reads.join(",")
                };
                let _ = write!(line, " reads={reads}");
                lines.push(line);
                continue;
            }
            match copies.first().map(|copy| &copy.to) {
                Some(Target::Memory {
                    owner, at, group, ..
                }) => lines.push(format!(
                    "task replicate o={} p={at} to={} u={}",
                    owner_name(task.0.0, *owner),
                    group_name(task.0.0, *group),
                    unit(&copies[0].write)
                )),
                Some(Target::Entry { remote, .. }) if copies[0].deadline.is_some() => {
                    // A task of several keys is a task per key to the model,
                    // which makes one per key. A prefetch writes the host parts
                    // of the group that asked for it; a put writes none.
                    let kind = if *remote { "put" } else { "prefetch" };
                    for copy in copies {
                        if let Target::Entry { key, .. } = &copy.to {
                            // A prefetch's session, whose group's host parts it
                            // writes; a put's is none of the model's.
                            let asked = if *remote {
                                "-".to_owned()
                            } else {
                                names.of(self.epoch(task.0.0), task.0.0)
                            };
                            lines.push(format!(
                                "task {kind} h={} expired={expired} k={} parts={} s={asked}",
                                unit(&copy.write),
                                key.hex(),
                                bits(copy.memory)
                            ));
                        }
                    }
                }
                _ => lines.extend(
                    copies
                        .iter()
                        .map(|copy| format!("copy {}", copy_line(task.0.0, copy))),
                ),
            }
        }
        // A fact is stated once: two releases of the same blocks at the same
        // stamp are one line, as they are one release of the model.
        lines.sort_unstable();
        lines.dedup();
        lines.join("\n")
    }
}

/// A trace's records read back: the inverse of [`Input::encode`].
impl Input {
    /// The input of a record of the kind `kind` with the body `body`.
    pub(super) fn decode(kind: u8, mut body: &[u8]) -> Result<Self, String> {
        let body = &mut body;
        let input = match kind {
            IMAGE => Self::Image(rest(body)),
            OPEN => {
                let client = u32::from_le_bytes(field(body)?);
                let response = response(body)?;
                let open = rmp_serde::from_slice(&rest(body)).map_err(|error| error.to_string())?;
                Self::Open(client, open, response)
            }
            CLOSE => Self::Close(u32::from_le_bytes(field(body)?)),
            REQUEST => Self::Request(queue(body)?, rest(body)),
            COMPLETED => Self::Completed(
                u32::from_le_bytes(field(body)?),
                GroupId(u8::from_le_bytes(field(body)?)),
                u64::from_le_bytes(field(body)?),
            ),
            TICK => Self::Tick(u64::from_le_bytes(field(body)?)),
            START => Self::Start(task(body)?),
            DONE => Self::Done(task(body)?, u16::from_le_bytes(field(body)?)),
            ENDED => Self::Ended(task(body)?, field::<1>(body)? != [0]),
            PUBLISH => Self::Publish(u64::from_le_bytes(field(body)?)),
            ROLL_BACK => Self::RollBack(u64::from_le_bytes(field(body)?)),
            HOLD => {
                let holder = u64::from_le_bytes(field(body)?);
                let mut keys = Vec::new();
                while !body.is_empty() {
                    keys.push(Key(field(body)?));
                }
                Self::Hold(holder, keys)
            }
            RELEASE_HOLDS => Self::ReleaseHolds(u64::from_le_bytes(field(body)?)),
            GRANT => {
                let segment = segment(body)?;
                let (first, units) = (
                    u32::from_le_bytes(field(body)?),
                    u32::from_le_bytes(field(body)?),
                );
                let response = response(body)?;
                Self::Grant(named(body)?, segment, first, units, response)
            }
            WITHDRAW => {
                let segment = segment(body)?;
                let response = response(body)?;
                Self::Withdraw(named(body)?, segment, response)
            }
            BORROW => Self::Borrow(
                u64::from_le_bytes(field(body)?),
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
            ),
            GIVE_BACK => Self::GiveBack(
                u32::from_le_bytes(field(body)?),
                OwnerId(u64::from_le_bytes(field(body)?)),
            ),
            RELEASE_BORROWS => {
                let peer = u64::from_le_bytes(field(body)?);
                let lend = if body.is_empty() {
                    None
                } else {
                    Some((
                        u32::from_le_bytes(field(body)?),
                        OwnerId(u64::from_le_bytes(field(body)?)),
                    ))
                };
                Self::ReleaseBorrows(peer, lend)
            }
            other => return Err(format!("no input is of the kind {other}")),
        };
        if body.is_empty() {
            Ok(input)
        } else {
            Err("a record has bytes after its last field".into())
        }
    }
}

/// The next `N` bytes of a body.
fn field<const N: usize>(body: &mut &[u8]) -> Result<[u8; N], String> {
    let (head, tail) = body
        .split_first_chunk::<N>()
        .ok_or("a record ends inside a field")?;
    *body = tail;
    Ok(*head)
}

/// The bytes left of a body.
fn rest(body: &mut &[u8]) -> Vec<u8> {
    std::mem::take(body).to_vec()
}

fn queue(body: &mut &[u8]) -> Result<QueueId, String> {
    Ok((
        u32::from_le_bytes(field(body)?),
        u16::from_le_bytes(field(body)?),
    ))
}

fn task(body: &mut &[u8]) -> Result<Task, String> {
    Ok((queue(body)?, RequestId(u64::from_le_bytes(field(body)?))))
}

fn segment(body: &mut &[u8]) -> Result<Segment, String> {
    Ok(Segment {
        epoch: u64::from_le_bytes(field(body)?),
        ordinal: u32::from_le_bytes(field(body)?),
    })
}

/// The pool's response a record states (`super::trace`'s `responded`).
fn response(body: &mut &[u8]) -> Result<Result<(), String>, String> {
    match field::<1>(body)? {
        [0] => Ok(Ok(())),
        [1] => {
            let length = u32::from_le_bytes(field(body)?) as usize;
            if body.len() < length {
                return Err("a record ends inside a refusal".into());
            }
            let (text, tail) = body.split_at(length);
            *body = tail;
            let refusal = String::from_utf8(text.to_vec()).map_err(|error| error.to_string())?;
            Ok(Err(refusal))
        }
        [other] => Err(format!("a response of the kind {other}")),
    }
}

fn named(body: &mut &[u8]) -> Result<String, String> {
    String::from_utf8(rest(body)).map_err(|error| error.to_string())
}

/// A record of a file: where it begins, in bytes, its kind and its body.
pub(super) type Record<'a> = (u64, u8, &'a [u8]);

/// The records of a file.
pub(super) fn frames(bytes: &[u8]) -> Result<Vec<Record<'_>>, String> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let length = bytes.get(at + 1..at + 5).map(|length| {
            u32::from_le_bytes([length[0], length[1], length[2], length[3]]) as usize
        });
        let body = length.and_then(|length| bytes.get(at + 5..at + 5 + length));
        let Some(body) = body else {
            return Err(format!("the record at byte {at} ends early"));
        };
        found.push((at as u64, bytes[at], body));
        at += 5 + body.len();
    }
    Ok(found)
}
