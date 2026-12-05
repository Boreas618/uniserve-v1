//! The replay of a buffer pool's trace and the pool's states in the terms of the design model:
//! verification, not serving. The Storage Server records traces
//! ([`super::trace`]); this module, built for the buffer pool's tests and with the crate's
//! `verification` feature (the `buffer-pool-verify` command), reads them back.
//!
//! [`replay`] drives a new buffer pool with a trace's inputs, checks every completion it
//! produces against the run's, and writes after every input the pool's state in the terms of
//! the design model ([`stated`]), which `tools/verification/buffer-pool/scripts/steps.py` checks against the
//! model's steps. The enumeration of small configurations ([`super::enumeration`]) drives its
//! pools with the same inputs ([`apply`]) and writes its states in the same terms.

use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::path::Path;

use storage::protocol::{Key, Segment};
use storage::runtime::{Completion, GroupId, Medium, OwnerId, Request, RequestId};

use super::outstanding::Outstanding;
use super::trace::{
    BORROW, BORROWER_GONE, CLOCK, CLOSE, COMPLETED, COMPLETION, DONE, ENDED, GIVE_BACK, GRANT,
    HOLD, HOLDINGS, IMAGE, Input, LOST, OPEN, PUBLISH, RELEASE_BORROWS, RELEASE_HOLDS, REQUEST,
    RETIRE_REGION, REVOKED, ROLL_BACK, START, TICK, Task, WITHDRAW,
};
use super::{BufferPool, ClientId, QueueId, Revoke};
use hlse_core::Machine;
pub(crate) use hlse_core::buffer_pool::model::{SessionNames, joined, stated_request};

/// What the buffer pool's thread holds for a pool between its inputs, as a replay holds it:
/// the revocations the pool asked and no input answered yet, the tokens of what it asked its
/// queue pairs' allocators ([`Outstanding`]), and the completions under request number 0 that
/// stated them, in order, until the replay takes them.
#[derive(Default)]
pub(crate) struct Held {
    pub(crate) revoking: Vec<Revoke>,
    pub(crate) outstanding: Outstanding,
    pub(crate) asked: VecDeque<(QueueId, Completion)>,
}

impl Held {
    /// Takes what the pool asked its allocators as the thread takes it: each token held, each
    /// completion that states one kept in order.
    fn take_asked(&mut self, pool: &mut BufferPool) {
        while let Some(output) = pool.next_asked() {
            if let Ok(stated) = self.outstanding.take(output) {
                self.asked.push_back(stated);
            }
        }
    }
}

/// Acts on an input as the buffer pool's thread does: the replay's pool and
/// the enumeration's are driven by the same inputs the thread records. An
/// unreadable request is responded to by the thread and changes nothing. The revocations the
/// pool asked and that no input answered yet wait in `held`: an answer is made from the
/// revocation it answers, as the server makes it. So do the tokens of what the pool asked its
/// allocators, taken after every input: a reply consumes the token it names, and one that names
/// none changes nothing; a session that closes leaves its questions unanswered and ends its
/// moves unfinished.
///
/// Returns the pool's response to an input that has one (an `Open`, a grant, a
/// withdrawal): admitted, or refused and why, having changed nothing.
///
/// # Errors
///
/// Fails on an image that is not one, and on an answer to a revocation the pool did not ask.
pub(crate) fn apply(
    pool: &mut BufferPool,
    held: &mut Held,
    input: &Input,
) -> Result<Option<Result<(), String>>, String> {
    let response = act(pool, held, input)?;
    held.take_asked(pool);
    Ok(response)
}

fn act(
    pool: &mut BufferPool,
    held: &mut Held,
    input: &Input,
) -> Result<Option<Result<(), String>>, String> {
    let revoking = &mut held.revoking;
    match input {
        Input::Image(image) => {
            let (restored, outstanding) =
                super::serde_image::from_slice(image).map_err(|error| error.to_string())?;
            *pool = restored;
            held.outstanding = Outstanding::default();
            held.outstanding.resume(outstanding);
        }
        Input::Open(client, open, _) => {
            return Ok(Some(pool.admit(*client, open).map(|_| ())));
        }
        Input::Close(client) => {
            pool.end(*client);
            held.take_asked(pool);
            for ended in held.outstanding.close(*client) {
                Machine::take(pool, ended);
            }
        }
        Input::Request(queue, record) => match Request::decode(record) {
            Ok((_, request)) if Outstanding::replies(&request) => {
                if let Some(reply) = held.outstanding.reply(*queue, request) {
                    Machine::take(pool, reply);
                }
            }
            Ok((id, request)) => pool.take(*queue, id, request),
            Err(_) => {}
        },
        Input::Completed(client, group, value) => pool.advance(*client, *group, *value),
        Input::Tick(now) => {
            pool.tick(*now);
        }
        Input::Start(_) => {}
        Input::Done(task, tokens) => pool.done(*task, *tokens),
        Input::Ended(task, ok) => pool.ended(*task, *ok),
        Input::Lost(task) => pool.lost(*task),
        Input::Publish(epoch) => pool.commit_update(*epoch),
        Input::RollBack(epoch) => pool.roll_back(*epoch),
        Input::Hold(holder, keys) => {
            pool.hold(*holder, keys);
        }
        Input::ReleaseHolds(holder) => {
            pool.release_holds(*holder);
        }
        // The server records a grant or a withdrawal only of a region the pool names.
        Input::Grant(region, first, run, _) => {
            let response = match pool.region_number(region) {
                Some(number) => pool.grant_segments(number, *first, run),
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
        Input::BorrowerGone(peer) => revoking.extend(pool.borrower_gone(*peer)),
        Input::Revoked(peer, lend) => {
            let asked = revoking
                .iter()
                .position(|revoke| revoke.peer() == *peer && revoke.lend() == *lend)
                .ok_or_else(|| {
                    format!(
                        "an answer to a revocation of the borrow of {}.{} by {peer} the pool did \
                         not ask",
                        lend.0, lend.1.0
                    )
                })?;
            pool.revoked(revoking.remove(asked).revoked());
        }
        // The server retires only a region the pool names.
        Input::RetireRegion(region) => {
            if let Some(number) = pool.region_number(region) {
                pool.retire_region(number);
            }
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
/// The `completed` words the pool of the trace `inputs` acted on, each as `(time, group,
/// value)`: the time is the real time of the first clock record after it (the end of the
/// interval in which the pool acted on it), or of the last clock record when none follows, in
/// nanoseconds since the Unix epoch. A memory trace's reports are joined against them
/// (`crate::device_trace::join`).
///
/// # Errors
///
/// A trace that cannot be read or decoded.
pub fn completed_words(inputs: &Path) -> Result<Vec<(u64, u8, u64)>, String> {
    let bytes = std::fs::read(inputs).map_err(|error| format!("{}: {error}", inputs.display()))?;
    let mut words = Vec::new();
    // The words since the last clock record, which the next one places in time.
    let mut waiting = Vec::new();
    let mut last = 0;
    for (at, kind, body) in frames(&bytes)? {
        if kind == CLOCK {
            let real = body
                .get(8..16)
                .and_then(|field| field.try_into().ok())
                .map_or(0, u64::from_le_bytes);
            last = real;
            words.extend(waiting.drain(..).map(|(group, value)| (real, group, value)));
            continue;
        }
        if kind == COMPLETED
            && let Input::Completed(_, group, value) = Input::decode(kind, body)
                .map_err(|error| format!("the input at byte {at}: {error}"))?
        {
            waiting.push((group.0, value));
        }
    }
    words.extend(waiting.drain(..).map(|(group, value)| (last, group, value)));
    Ok(words)
}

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
    // The completions of requests, and apart from them those under request number 0, which
    // state what the pool asked its allocators and which lends ended (`Returned`): the thread
    // takes each kind in its own order.
    let mut recorded = VecDeque::new();
    let mut recorded_asked = VecDeque::new();
    for (at, kind, mut body) in frames(&completions)? {
        if kind != COMPLETION {
            return Err(format!("the completion at byte {at} is of the kind {kind}"));
        }
        let queue = queue(&mut body)?;
        match storage::runtime::number(body) {
            Some(RequestId(0)) => recorded_asked.push_back((at, queue, body.to_vec())),
            _ => recorded.push_back((at, queue, body.to_vec())),
        }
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
    let mut held = Held::default();
    let mut granted = Grants::default();
    let mut names = SessionNames::default();
    let mut started = VecDeque::new();
    let (mut copies, mut replayed, mut requests) = (0, 0, 0);
    // A state is rendered only when it is written: rendering reads the whole pool, so a replay
    // that rendered one after every input and dropped it would cost the trace's length times the
    // pool's size, while the checks it runs after every input are the verification itself.
    let stating = states.is_some();
    let mut write = |text: String| match states.as_mut() {
        Some(states) => states
            .write_all(text.as_bytes())
            .map_err(|error| error.to_string()),
        None => Ok(()),
    };
    if stating {
        write(format!(
            "{}state 0\n{}\n\n",
            pool.replay_layout(&names),
            pool.replay_stated(&names, &owners, 0)
        ))?;
    }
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
        let text = stating.then(|| stated_input(&pool, &names, input));
        let response = apply(&mut pool, &mut held, input)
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
            // A completion that responds to no request (`Returned`) was recorded under request
            // number 0, with what the pool asked its allocators: the thread delivers an input's
            // completions before its asks, as this loop takes them before `held.asked`'s.
            let run = match request {
                RequestId(0) => &mut recorded_asked,
                _ => &mut recorded,
            };
            match run.pop_front() {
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
        while let Some((queue, completion)) = held.asked.pop_front() {
            let mut record = Vec::new();
            completion.encode(RequestId(0), &mut record);
            match recorded_asked.pop_front() {
                Some((_, ran, ran_record)) if ran == queue && ran_record == record => {}
                Some((_, ran, ran_record)) => {
                    return Err(format!(
                        "after {}: the run asked {} on queue pair {ran:?}, the replay {completion:?} on {queue:?}",
                        named(&pool, &names),
                        shown(&ran_record)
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

        let Some(text) = text else {
            continue;
        };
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
    if let Some((at, queue, record)) = recorded.pop_front().or_else(|| recorded_asked.pop_front()) {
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
                                Medium::Host => stated.limit,
                                Medium::Device | Medium::Remote => stated.reserved + stated.units,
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
            Input::Grant(region, first, run, Ok(())) => {
                let mut from = *first;
                for &(segment, units) in run {
                    self.enter(region, (segment, from, units))?;
                    from = from.saturating_add(units);
                }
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

/// Formats one replayed buffer-pool input using `names` to qualify session-scoped identifiers.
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
        Input::Lost(_) => "lost".into(),
        Input::Publish(epoch) => format!("publish e=e{epoch}"),
        Input::RollBack(epoch) => format!("roll-back e=e{epoch}"),
        Input::Hold(..) => "hold".into(),
        Input::ReleaseHolds(_) => "release-holds".into(),
        Input::Grant(.., response) => format!("grant ok={}", u8::from(response.is_ok())),
        Input::Withdraw(_, _, response) => format!("withdraw ok={}", u8::from(response.is_ok())),
        Input::Borrow(_, client, owner) => format!("borrow o={}.{}", session(*client), owner.0),
        Input::GiveBack(client, owner) => format!("give-back o={}.{}", session(*client), owner.0),
        // A return of a borrow, and the answer to a revocation, end one borrow; a closed
        // connection ends none.
        Input::ReleaseBorrows(_, (client, owner)) | Input::Revoked(_, (client, owner)) => {
            format!("release-borrows o={}.{}", session(*client), owner.0)
        }
        Input::BorrowerGone(_) => "borrower-gone".into(),
        Input::RetireRegion(region) => format!("retire-region r={region}"),
    }
}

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
            LOST => Self::Lost(task(body)?),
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
                let first = u32::from_le_bytes(field(body)?);
                let length = u32::from_le_bytes(field(body)?);
                let mut run = Vec::new();
                for _ in 0..length {
                    run.push((segment(body)?, u32::from_le_bytes(field(body)?)));
                }
                let response = response(body)?;
                Self::Grant(named(body)?, first, run, response)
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
            RELEASE_BORROWS | REVOKED => {
                let peer = u64::from_le_bytes(field(body)?);
                let lend = (
                    u32::from_le_bytes(field(body)?),
                    OwnerId(u64::from_le_bytes(field(body)?)),
                );
                if kind == REVOKED {
                    Self::Revoked(peer, lend)
                } else {
                    Self::ReleaseBorrows(peer, lend)
                }
            }
            BORROWER_GONE => Self::BorrowerGone(u64::from_le_bytes(field(body)?)),
            RETIRE_REGION => Self::RetireRegion(named(body)?),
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
