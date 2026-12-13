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

use storage::protocol::Segment;
use storage::runtime::{Completion, Medium, Request, RequestId};

use super::log::{Held, apply};
use super::trace::{CLOCK, COMPLETED, COMPLETION, Input, Task, frames, queue};
use super::{BufferPool, ClientId};
pub(crate) use hlse_core::buffer_pool::model::{SessionNames, joined, stated_request};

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

/// Replays a buffer-pool trace (`inputs` and the completions file beside it, [`files`]) on a new
/// buffer pool. Each completion the pool produces is checked against the run's, in order; the
/// pool's own check holds after every input; and each task the run started is the next the pool
/// started. With `states`, the pool's state in the model's terms is written there after every
/// input (`stated`, with `classes`), each after the step that led to it
/// (`step N N+1 <input>`, `stated_input`) and after the layout of the session (`layout`) whenever
/// an input may change it. The owners stated are those an `Attach` names. A run's last
/// completions may be missing from its file when the run stopped before it wrote them; any other
/// difference is an error.
///
/// Returns how many inputs of the trace it replayed, and how many of them were requests taken.
///
/// # Errors
///
/// The first difference: the input after which it arose, with the run's record and the replay's.
pub fn replay(inputs: &Path, mut states: Option<&mut dyn Write>) -> Result<(u64, u64), String> {
    let read =
        |path: &Path| std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()));
    let bytes = read(inputs)?;
    let mut records = Vec::new();
    for (at, kind, body) in frames(&bytes)? {
        // A clock record places the trace in time: no input.
        if kind == CLOCK {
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
        if let Input::Request(queue, _, record) = input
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
        if let (Some(ran), Some(replayed)) = (input.response(), &response)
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
        let changes_layout = matches!(input, Input::Image(_) | Input::Open(..) | Input::Close(..));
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

/// What a pool sent its queue pairs after an input: each completion under its request number
/// and each question or move it asked an allocator (under request number 0), with its queue
/// pair, in the order the thread writes them. Drains the pool's and `held`'s outputs.
fn sent(pool: &mut BufferPool, held: &mut Held) -> Vec<(super::QueueId, RequestId, Completion)> {
    let mut sent = Vec::new();
    while let Some(completion) = pool.next_completion() {
        sent.push(completion);
    }
    while let Some((queue, completion)) = held.asked.pop_front() {
        sent.push((queue, RequestId(0), completion));
    }
    super::log::discard_effects(pool, held);
    sent
}

/// The image a switchover makes of `pool`.
fn image_of(pool: &BufferPool) -> Result<Vec<u8>, String> {
    super::serde_image::to_newest(pool)
}

/// Where two images first differ, as their snapshots' debug renderings show it.
fn first_difference(one: &[u8], other: &[u8]) -> String {
    let shown = |bytes: &[u8]| {
        rmp_serde::from_slice::<hlse_core::buffer_pool::Snapshot>(bytes)
            .map(|snapshot| format!("{snapshot:?}"))
            .unwrap_or_else(|error| format!("<{error}>"))
    };
    let (one, other) = (shown(one), shown(other));
    let at = one
        .bytes()
        .zip(other.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(one.len().min(other.len()));
    let from = at.saturating_sub(400);
    format!(
        "at character {at}: ...{}... against ...{}...",
        one.get(from..(at + 300).min(one.len())).unwrap_or_default(),
        other
            .get(from..(at + 300).min(other.len()))
            .unwrap_or_default()
    )
}

/// A pool handed over at one input of a trace: the successor's pool, restored from the image
/// the run's pool had after that input, and the inputs it has still to act on beside the run's.
struct Successor {
    /// The byte of the trace's input after which the pool was handed over.
    at: u64,
    pool: BufferPool,
    held: Held,
    left: usize,
}

/// Hands the pool of a trace over at every `every`-th input, as a Storage Server's switchover
/// does (`super::log`), and checks that the successor goes on as the run did: the successor's
/// pool is restored from the image the run's pool has after that input, with the tokens of what
/// it asked held as the thread holds them, and acts on the trace's next `span` inputs beside the
/// run's pool. After each, both must send their queue pairs the same completions and questions
/// and wait for the same answers ([`super::outstanding::Awaited`]); and the image the successor's
/// pool makes as it is restored must be the image it was restored from. An input after which a
/// maintenance is pending is passed over, as the
/// switchover drains maintenance before it makes the image, and so is one after which a
/// revocation is unanswered, which the switchover passes at its boundary rather than in the
/// image.
///
/// Returns how many handovers were checked and how many inputs the trace holds.
///
/// # Errors
///
/// The first input at which a successor differs from the run's pool, naming the input after
/// which it was handed over and what differs; or a trace that does not read.
pub fn handover(inputs: &Path, every: usize, span: usize) -> Result<(u64, u64), String> {
    let bytes = std::fs::read(inputs).map_err(|error| format!("{}: {error}", inputs.display()))?;
    let mut records = Vec::new();
    for (at, kind, body) in frames(&bytes)? {
        if kind == CLOCK {
            continue;
        }
        let input = Input::decode(kind, body)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        records.push((at, input));
    }

    let mut pool = BufferPool::new((0, 0));
    let mut held = Held::default();
    let mut names = SessionNames::default();
    let mut successors: Vec<Successor> = Vec::new();
    let mut checked = 0u64;
    for (index, (at, input)) in records.iter().enumerate() {
        // The input as the pool it acts on names it, for a difference a successor may show:
        // rendered only while a successor runs, as rendering reads the whole pool.
        let stated = if successors.is_empty() {
            String::new()
        } else {
            stated_input(&pool, &names, input)
        };
        apply(&mut pool, &mut held, input)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        names.update(&pool.open_sessions());
        let ours = sent(&mut pool, &mut held);
        let awaited = (!successors.is_empty()).then(|| super::outstanding::Awaited::of(&pool));
        for successor in &mut successors {
            let named = || {
                format!(
                    "handed over after the input at byte {}, at the input at byte {at} ({stated})",
                    successor.at
                )
            };
            apply(&mut successor.pool, &mut successor.held, input)
                .map_err(|error| format!("{}: the successor: {error}", named()))?;
            let theirs = sent(&mut successor.pool, &mut successor.held);
            if theirs != ours {
                return Err(format!(
                    "{}: the run's pool sent {ours:?}, the successor's {theirs:?}",
                    named()
                ));
            }
            if let Some(difference) = awaited.as_ref().and_then(|awaited| {
                awaited.difference(&super::outstanding::Awaited::of(&successor.pool))
            }) {
                return Err(format!(
                    "{}: the run's pool and the successor's wait for other answers: {difference}",
                    named()
                ));
            }
            successor.left -= 1;
        }
        let before = successors.len();
        successors.retain(|successor| successor.left > 0);
        checked += (before - successors.len()) as u64;

        if (index + 1) % every == 0 && !pool.has_pending_maintenance() && held.revoking.is_empty() {
            let image = image_of(&pool)?;
            let (restored, tokens) = super::serde_image::from_slice(&image)
                .map_err(|error| format!("the image after the input at byte {at}: {error}"))?;
            // The successor's pool states the image it was restored from.
            let again = image_of(&restored)?;
            if again != image {
                return Err(format!(
                    "the image after the input at byte {at} restores a pool whose image differs: {}",
                    first_difference(&image, &again)
                ));
            }
            let mut successor_held = Held::default();
            successor_held
                .outstanding
                .resume(&mut successor_held.gate, tokens);
            successors.push(Successor {
                at: *at,
                pool: restored,
                held: successor_held,
                left: span,
            });
        }
    }
    Ok((checked, records.len() as u64))
}

/// The region condition of a replay: R10 read against the responses the run
/// recorded. Each memory space's memory is what the trace states it was
/// granted: the units of the segments an admitted `Open` stated and an admitted
/// grant added, less those of the segments an admitted withdrawal took out,
/// and, for a space new to the pool whose first region states no segment, the
/// units that region asks for on the device or its whole numbering on the
/// host. A space an admitted `Open` retired (no region, borrow or segment held
/// it) leaves with its memory, and a later space of its name starts anew. After every input, the bytes of each space's free ranges and of its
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
                // The spaces the admission retired: a retired space held no segment.
                let retired: Vec<String> = self
                    .memory
                    .keys()
                    .filter(|name| !pool.holds_space(name))
                    .cloned()
                    .collect();
                for name in retired {
                    if self
                        .segments
                        .get(&name)
                        .is_some_and(|table| !table.is_empty())
                    {
                        return Err(format!(
                            "memory space {name} left the pool with segments the recorded responses leave"
                        ));
                    }
                    self.memory.remove(&name);
                    self.segments.remove(&name);
                }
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
            Input::Grant(region, first, run, _, Ok(())) => {
                let mut from = *first;
                for &(segment, units) in run {
                    self.enter(region, (segment, from, units))?;
                    from = from.saturating_add(units);
                }
            }
            Input::Withdraw(region, segment, _, Ok(())) => {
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
        let hlse_core::buffer_pool::model::GrantsSnapshot {
            memory,
            segments,
            regions,
        } = pool.snapshot_grants();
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
        Input::Close(client, _) => format!("close e={}", session(*client)),
        Input::Request(queue, _, record) => match Request::decode(record) {
            Ok((_, request)) => stated_request(&request, &session(queue.0), &session),
            Err(_) => "unreadable".into(),
        },
        Input::StepMaintenance(budget) => format!("step-maintenance budget={budget}"),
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
        Input::RollBack(epoch, _) => format!("roll-back e=e{epoch}"),
        Input::Hold(..) => "hold".into(),
        Input::ReleaseHolds(_) => "release-holds".into(),
        Input::Grant(.., response) => format!("grant ok={}", u8::from(response.is_ok())),
        Input::Withdraw(.., response) => format!("withdraw ok={}", u8::from(response.is_ok())),
        Input::Borrow(_, client, owner) => format!("borrow o={}.{}", session(*client), owner.0),
        Input::BorrowFollow(_, client, owner) => {
            format!("borrow-follow o={}.{}", session(*client), owner.0)
        }
        Input::FollowRemoteBatch(_, positions) => {
            format!("follow-remote-batch n={}", positions.len())
        }
        Input::FollowRemoteEnded(_) => "follow-remote-ended".into(),
        Input::GiveBack(client, owner) => format!("give-back o={}.{}", session(*client), owner.0),
        Input::TransferLend(client, owner, to) => format!(
            "transfer o={}.{} s={}",
            session(*client),
            owner.0,
            session(*to)
        ),
        // A return of a borrow, and the answer to a revocation, end one borrow; a closed
        // connection ends none.
        Input::ReleaseBorrows(_, (client, owner)) | Input::Revoked(_, (client, owner)) => {
            format!("release-borrows o={}.{}", session(*client), owner.0)
        }
        Input::BorrowerGone(_) => "borrower-gone".into(),
        Input::RetireRegion(region, _) => format!("retire-region r={region}"),
        Input::AttachHost(client, attach) => {
            format!(
                "attach-host s={} r={}",
                session(*client),
                attach.region.name
            )
        }
        Input::DetachHost(client, region, _) => {
            format!("detach-host s={} r={region}", session(*client))
        }
        Input::ReserveHost(client, region, units) => {
            format!("reserve-host s={} r={region} u={units}", session(*client))
        }
        Input::GrowHost(client, region, units) => {
            format!("grow-host s={} r={region} u={units}", session(*client))
        }
        Input::EndReservation(client, reservation) => {
            format!("end-reservation s={} n={reservation}", session(*client))
        }
    }
}
