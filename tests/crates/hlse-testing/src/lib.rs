//! A base for the unit tests of packages.
//!
//! [`Base`] implements the base-object `#[interface]` traits (`Scheduler`, `Metrics`, `Io`)
//! directly over in-memory test records, and installs them
//! safely on the test thread via [`hlse::base::test_objects`] while a package's method runs.
//! The outbound connections reach the network peers a test states ([`Base::serve`]), the
//! boundary a package's clients cross.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use hlse::allocator::{Arena, Page};
use hlse::base::test_objects::{Dispatcher, scope};
use hlse::controller::{Event, Trial};
use hlse::decision::Brand;
use hlse::interface::Interface;
use hlse::objects::{Io, Metrics, Scheduler};
use hlse::options::Options;
use hlse::request::{Request, RequestId};
use hlse::schedule::{Block, Budget, Group, GroupId, Queue, Schedule, Shortage, Victim};
use hlse::time::Instant;
use hlse::{Error, Result};

/// What the base records of one request, as the test states it. Instants are nanoseconds of the
/// base's clock.
#[derive(Clone, Debug, Default)]
pub struct Record {
    /// The priority the client stated; lower is served first.
    pub priority: i32,
    pub arrived_at: u64,
    /// When the request last emitted output; `0` reads as its arrival.
    pub emitted_at: u64,
    pub generated: u32,
    pub pending: u32,
    /// The prompt's positions.
    pub prompt: u32,
    /// The positions whose results reached the host.
    pub computed: u32,
    /// The positions the request's steps still on the device may commit at most: the sum of
    /// their bounds.
    pub in_flight: u32,
    /// The group that holds the request's private contexts: `Some` for a running request,
    /// `None` for a waiting one.
    pub group: Option<GroupId>,
    /// Whether the base has started the admission of the waiting request.
    pub admitting: bool,
    /// The record of a media request (`Request::media`); `None` for a token request.
    pub media: Option<hlse::request::Media>,
    /// The named outputs of the request's last step.
    pub outputs: Vec<(String, Vec<f32>)>,
    /// The extra fields the handler stored.
    pub extras: Vec<(String, String)>,
}

/// A network peer a test states: given every byte a connection wrote to it so far, the bytes it
/// answers once they form a whole request, or `None` while they do not.
#[derive(Clone)]
pub struct Peer(Arc<Mutex<Answer>>);

/// What a [`Peer`] answers the bytes written to it.
type Answer = dyn FnMut(&[u8]) -> Option<Vec<u8>> + Send;

impl fmt::Debug for Peer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Peer")
    }
}

/// An outbound connection a package dialed: its peer's address, what it wrote and what the peer
/// answered that it has not read.
#[derive(Clone, Debug, Default)]
struct Dialed {
    address: String,
    written: Vec<u8>,
    unread: Vec<u8>,
    answered: bool,
}

/// One metric sample emitted by a package through [`hlse::counter!`], [`hlse::gauge!`], or
/// [`hlse::histogram!`] during a [`Base::run`] call.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordedMetric {
    /// Instrument kind (`0` = counter, `1` = gauge, `2` = histogram).
    pub kind: u32,
    /// Metric name.
    pub name: String,
    /// Label `(key, value)` pairs in emission order.
    pub labels: Vec<(String, String)>,
    /// Recorded value.
    pub value: f64,
}

/// The base of a test: request records by identifier, the serving options, each group's hit of
/// each request, the arenas of the host and the pages held in them, the value each time series
/// reads, and the instant of the step.
#[derive(Clone, Debug)]
pub struct Base {
    records: BTreeMap<u64, Record>,
    hits: BTreeMap<(u32, u64), u32>,
    options: Options,
    /// The arenas of the host, in the order the test stated them.
    arenas: Vec<Arena>,
    /// The pages the base holds, in the order the test stated them.
    held: Vec<Page>,
    /// Each named series and the value every window of it reads, by the series' handle (its
    /// index plus one: the handle `0` names no series).
    series: Vec<(String, f64)>,
    now: u64,
    trial: Option<Trial>,
    /// The lifecycle events `controller::events()` lends, oldest first.
    events: Vec<Event>,
    /// The network peers the package's connections reach, by address.
    peers: BTreeMap<String, Peer>,
    /// The package's open connections, by handle.
    connections: BTreeMap<u32, Dialed>,
    /// The records the package logged, by level number and message, oldest first.
    logged: Vec<(u32, String)>,
    /// The metric samples the package wrote, oldest first.
    metrics: Vec<RecordedMetric>,
}

impl Default for Base {
    /// One group of one rank, the serving defaults of `docs/configuration.md`.
    fn default() -> Self {
        Self::new(Options {
            model: "model".to_owned(),
            max_model_len: 32768,
            max_num_batched_tokens: 8192,
            max_running_requests: 256,
            chunked_prefill_size: 8192,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
            balance_abs_threshold: hlse::options::DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: hlse::options::DEFAULT_BALANCE_REL_THRESHOLD,
            extra: BTreeMap::new(),
        })
    }
}

impl Base {
    /// A base serving with `options`, at instant zero, holding no request.
    pub fn new(options: Options) -> Self {
        Self {
            records: BTreeMap::new(),
            hits: BTreeMap::new(),
            options,
            arenas: Vec::new(),
            held: Vec::new(),
            series: Vec::new(),
            now: 0,
            trial: None,
            events: Vec::new(),
            peers: BTreeMap::new(),
            connections: BTreeMap::new(),
            logged: Vec::new(),
            metrics: Vec::new(),
        }
    }

    /// The metric samples the package wrote, oldest first.
    pub fn metrics(&self) -> &[RecordedMetric] {
        &self.metrics
    }

    /// Clears recorded metric samples so subsequent assertions inspect only new emissions.
    pub fn clear_metrics(&mut self) {
        self.metrics.clear();
    }

    /// The messages the package logged, oldest first.
    pub fn logged(&self) -> Vec<&str> {
        self.logged
            .iter()
            .map(|(_, message)| message.as_str())
            .collect()
    }

    /// States the network peer at `address`, which a package's connection to it reaches:
    /// `answer` is handed every byte the connection wrote so far, and returns what the peer
    /// sends back once those bytes form a whole request.
    pub fn serve(
        &mut self,
        address: &str,
        answer: impl FnMut(&[u8]) -> Option<Vec<u8>> + Send + 'static,
    ) {
        self.peers
            .insert(address.to_owned(), Peer(Arc::new(Mutex::new(answer))));
    }

    /// Sets the active update trial observed by `controller::trial()`.
    pub fn set_trial(&mut self, trial: Option<Trial>) {
        self.trial = trial;
    }

    /// Sets the lifecycle events `controller::events()` lends, oldest first.
    pub fn set_events(&mut self, events: Vec<Event>) {
        self.events = events;
    }

    /// The options the base serves with.
    pub fn options_mut(&mut self) -> &mut Options {
        &mut self.options
    }

    /// Records request `id`, replacing any earlier record of it.
    pub fn record(&mut self, id: u64, record: Record) {
        self.records.insert(id, record);
    }

    /// The record of request `id`.
    ///
    /// # Panics
    ///
    /// The base records no request `id`.
    #[expect(clippy::expect_used, reason = "a test names the requests it recorded")]
    pub fn record_mut(&mut self, id: u64) -> &mut Record {
        self.records
            .get_mut(&id)
            .expect("the test recorded the request")
    }

    /// Ends request `id`: it is in no view from here on.
    pub fn finish(&mut self, id: u64) {
        self.records.remove(&id);
    }

    /// States that group `group` holds `positions` of the positions request `request` reads
    /// next.
    pub fn hit(&mut self, group: GroupId, request: u64, positions: u32) {
        self.hits.insert((group as u32, request), positions);
    }

    /// States an arena of the host, replacing the one of the same number.
    pub fn arena(&mut self, arena: Arena) {
        self.arenas.retain(|known| known.index != arena.index);
        self.arenas.push(arena);
    }

    /// States that the base holds `page` in its arena, as a page an earlier allocator instance
    /// placed: an allocator reads it the first time it names the arena.
    pub fn hold(&mut self, page: Page) {
        self.held.push(page);
    }

    /// States that every window of the time series `name` reads `value`: its quantiles and its
    /// rate alike. A series the test states nothing of reads zero, as one with no observation.
    pub fn series(&mut self, name: &str, value: f64) {
        match self.series.iter_mut().find(|(series, _)| series == name) {
            Some((_, read)) => *read = value,
            None => self.series.push((name.to_owned(), value)),
        }
    }

    /// The value the series of handle `handle` reads, if recorded.
    fn read_opt(&self, handle: u32) -> Option<f64> {
        handle
            .checked_sub(1)
            .and_then(|index| self.series.get(index as usize))
            .map(|(_, value)| *value)
    }

    /// Sets the instant of the next step, in nanoseconds.
    pub fn at(&mut self, nanos: u64) {
        self.now = nanos;
    }

    /// The queue of the recorded requests over groups with `free` positions each, indexed as
    /// given: running and waiting requests in arrival order (ties by identifier), each group's
    /// running requests those whose record names it. What a probe of a step reads.
    pub fn queue(&self, free: &[u32]) -> Queue {
        let (running, waiting) = self.requests();
        Queue::new(
            running,
            waiting,
            self.groups(free),
            Instant::from_nanos(self.now),
        )
    }

    /// The step's decision, lent to `schedule` as the base lends it: the recorded requests
    /// (the running ones, then the waiting ones, each in arrival order) and groups with `free`
    /// positions each, within `budget`. Its answer, each work as (group, request, tokens) in the
    /// order its batches state them.
    pub fn pick<S: Schedule + ?Sized>(
        &mut self,
        schedule: &mut S,
        free: &[u32],
        budget: Budget,
    ) -> Vec<(GroupId, u64, u32)> {
        let (running, waiting) = self.requests();
        let requests: Vec<Request> = running.into_iter().chain(waiting).collect();
        let ids: Vec<u64> = requests.iter().map(|request| request.id().0).collect();
        let groups = self.groups(free);
        let numbers: Vec<GroupId> = groups.iter().map(Group::id).collect();

        self.run(|| {
            Brand::new(|brand| {
                let answer =
                    schedule.pick(brand.candidates(requests), brand.candidates(groups), budget);
                let mut work = Vec::new();
                for batch in answer {
                    let group = numbers[brand.integer(batch.group)];
                    for entry in batch.work {
                        work.push((group, ids[brand.integer(entry.request)], entry.tokens.get()));
                    }
                }
                work
            })
        })
    }

    /// The step's rejection, lent to `schedule` as the base lends it: the waiting requests whose
    /// admission has not started, in arrival order. The requests it ends.
    pub fn reject<S: Schedule + ?Sized>(&mut self, schedule: &mut S) -> Vec<u64> {
        let (_, waiting) = self.requests();
        let requests: Vec<Request> = waiting
            .into_iter()
            .filter(|request| !self.records[&request.id().0].admitting)
            .collect();
        let ids: Vec<u64> = requests.iter().map(|request| request.id().0).collect();

        self.run(|| {
            Brand::new(|brand| {
                let rejected = schedule.reject(brand.candidates(requests));
                rejected
                    .into_iter()
                    .map(|request| ids[brand.integer(request)])
                    .collect()
            })
        })
    }

    /// A shortage of a group, lent to `schedule` as the base lends it: the running requests and
    /// the shared `blocks`. Each victim as `"block <id>"` or `"request <id>"`, in the order the
    /// schedule gave them up.
    pub fn preempt<S: Schedule + ?Sized>(
        &mut self,
        schedule: &mut S,
        shortage: Shortage,
        blocks: Vec<Block>,
    ) -> Vec<String> {
        let (running, _) = self.requests();
        let ids: Vec<u64> = running.iter().map(|request| request.id().0).collect();
        let named: Vec<u64> = blocks.iter().map(|block| block.id().0).collect();

        self.run(|| {
            Brand::new(|brand| {
                let victims = schedule.preempt(
                    brand.candidates(running),
                    brand.candidates(blocks),
                    shortage,
                );
                victims
                    .into_iter()
                    .map(|victim| match victim {
                        Victim::Block(block) => format!("block {}", named[brand.integer(block)]),
                        Victim::Request(request) => {
                            format!("request {}", ids[brand.integer(request)])
                        }
                    })
                    .collect()
            })
        })
    }

    /// The recorded requests' views, the running ones and the waiting ones, each in arrival
    /// order.
    fn requests(&self) -> (Vec<Request>, Vec<Request>) {
        let view = |id: u64| Request::new(RequestId(id), self.records[&id].group);
        self.arrival_order()
            .into_iter()
            .map(view)
            .partition(|request| request.group().is_some())
    }

    /// Groups with `free` positions each, indexed as given, each one's running requests those
    /// whose record names it.
    fn groups(&self, free: &[u32]) -> Vec<Group> {
        let ordered = self.arrival_order();
        free.iter()
            .enumerate()
            .map(|(group, &free)| {
                let running = ordered
                    .iter()
                    .filter(|id| self.records[id].group == Some(group))
                    .map(|&id| Request::new(RequestId(id), Some(group)))
                    .collect();
                Group::new(group, free, running)
            })
            .collect()
    }

    /// Runs `call`, a call of the base into a package, with this base serving the package's
    /// base-object calls.
    pub fn run<R>(&mut self, call: impl FnOnce() -> R) -> R {
        let state = std::sync::Arc::new(std::sync::Mutex::new(self.clone()));
        let (_, result) = scope(Box::new(SharedBase(std::sync::Arc::clone(&state))), call);
        if let Ok(updated) = state.lock() {
            *self = updated.clone();
        }
        result
    }

    /// The recorded requests' identifiers in arrival order, ties by identifier.
    fn arrival_order(&self) -> Vec<u64> {
        let mut ordered: Vec<u64> = self.records.keys().copied().collect();
        ordered.sort_by_key(|id| (self.records[id].arrived_at, *id));
        ordered
    }
}

struct SharedBase(std::sync::Arc<std::sync::Mutex<Base>>);

impl Dispatcher for SharedBase {
    fn call(&mut self, handle: u32, interface: &str, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        if interface == "Io" {
            let mut connection = Connection {
                base: Arc::clone(&self.0),
                handle,
            };
            return <dyn Io as Interface>::dispatch(&mut connection, method, input);
        }
        let mut base = self
            .0
            .lock()
            .map_err(|_| Error::new("test base mutex poisoned"))?;
        match interface {
            "Scheduler" => <dyn Scheduler as Interface>::dispatch(&mut *base, method, input),
            "Metrics" if handle != u32::MAX => {
                let mut reader = SeriesReader(base.read_opt(handle));
                <dyn Metrics as Interface>::dispatch(&mut reader, method, input)
            }
            "Metrics" => <dyn Metrics as Interface>::dispatch(&mut *base, method, input),
            other => Err(Error::new(format!(
                "test base holds no handle for `{other}`"
            ))),
        }
    }

    fn startup(&mut self, interface: &str) -> Result<u32> {
        // Every service the test base serves is named by one handle, which no series has.
        match interface {
            "Scheduler" | "Metrics" | "Io" => Ok(u32::MAX),
            other => Err(Error::new(format!("test base lends no `{other}`"))),
        }
    }
}

/// The `Connection` service (handle `u32::MAX`) and the connections it dialed (their handles).
struct Connection {
    base: Arc<Mutex<Base>>,
    handle: u32,
}

impl Connection {
    fn base(&self) -> Result<std::sync::MutexGuard<'_, Base>> {
        self.base
            .lock()
            .map_err(|_| Error::new("test base mutex poisoned"))
    }

    /// Runs `body` on the connection's state.
    fn with<R>(&self, body: impl FnOnce(&mut Dialed) -> R) -> Result<R> {
        let mut base = self.base()?;
        base.connections
            .get_mut(&self.handle)
            .map(body)
            .ok_or_else(|| Error::new(format!("connection {} is not open", self.handle)))
    }
}

impl Io for Connection {
    fn connect(&mut self, address: &str) -> Result<u32> {
        let mut base = self.base()?;
        if !base.peers.contains_key(address) {
            return Err(Error::new(format!("no peer listens at {address}")));
        }
        let handle = base
            .connections
            .keys()
            .next_back()
            .map_or(1, |last| last + 1);
        base.connections.insert(
            handle,
            Dialed {
                address: address.to_owned(),
                ..Dialed::default()
            },
        );
        Ok(handle)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.with(|dialed| dialed.written.extend_from_slice(bytes))
    }

    /// What the peer answered and was not read: its whole answer once the bytes written form a
    /// request, nothing before.
    fn read(&mut self, max_bytes: u32) -> Result<Vec<u8>> {
        let (address, written, answered) = self.with(|dialed| {
            (
                dialed.address.clone(),
                dialed.written.clone(),
                dialed.answered,
            )
        })?;
        if !answered {
            // The peer runs without the base's lock, as a remote process would.
            let peer = self.base()?.peers[&address].clone();
            let answer = peer
                .0
                .lock()
                .map_err(|_| Error::new("a test peer panicked"))?(&written);
            if let Some(answer) = answer {
                self.with(|dialed| {
                    dialed.unread = answer;
                    dialed.answered = true;
                })?;
            }
        }
        self.with(|dialed| {
            let taken = dialed.unread.len().min(max_bytes as usize);
            dialed.unread.drain(..taken).collect()
        })
    }

    fn close(&mut self) -> Result<()> {
        self.base()?
            .connections
            .remove(&self.handle)
            .map(drop)
            .ok_or_else(|| Error::new(format!("connection {} is not open", self.handle)))
    }

    /// The test base serves no inbound connection: a listen is refused, as the daemon refuses
    /// a bind it cannot make.
    fn listen(&mut self, address: &str) -> Result<u32> {
        Err(Error::new(format!(
            "the test base listens on no address: {address}"
        )))
    }

    fn accept(&mut self) -> Result<Option<u32>> {
        Err(Error::new(format!("handle {} is no listener", self.handle)))
    }
}

struct SeriesReader(Option<f64>);

impl Metrics for SeriesReader {
    fn quantile(&self, _window_ns: u64, _quantile: f64) -> f64 {
        self.0.unwrap_or(0.0)
    }

    fn rate(&self, _window_ns: u64) -> f64 {
        self.0.unwrap_or(0.0)
    }

    fn sum(&self, _window_ns: u64) -> f64 {
        self.0.unwrap_or(0.0)
    }

    fn max(&self, _window_ns: u64) -> f64 {
        self.0.unwrap_or(f64::NAN)
    }

    fn count(&self, _window_ns: u64) -> u64 {
        u64::from(self.0.is_some())
    }
}

impl Scheduler for Base {
    #[expect(
        clippy::expect_used,
        reason = "the options are a plain struct, whose encoding cannot fail"
    )]
    fn options(&self) -> Vec<u8> {
        hlse::abi::encode(&self.options).expect("the options encode")
    }

    fn group_hit(&self, group: u32, request: u64) -> u32 {
        self.hits.get(&(group, request)).copied().unwrap_or(0)
    }

    fn request_field(&self, request: u64, field: u32) -> u64 {
        let Some(record) = self.records.get(&request) else {
            return 0;
        };

        // The fields by their index at the boundary: priority, arrival, last emission,
        // generated, pending, prompt, (at 7 and 8) computed and in flight, and (at 9) whether
        // the admission started.
        match field {
            0 => record.priority as i64 as u64,
            1 => record.arrived_at,
            2 if record.emitted_at == 0 => record.arrived_at,
            2 => record.emitted_at,
            3 => u64::from(record.generated),
            4 => u64::from(record.pending),
            5 => u64::from(record.prompt),
            7 => u64::from(record.computed),
            8 => u64::from(record.in_flight),
            9 => u64::from(record.admitting),
            _ => 0,
        }
    }

    fn request_output(&self, request: u64, name: &str) -> Vec<f32> {
        self.records
            .get(&request)
            .and_then(|record| record.outputs.iter().find(|(output, _)| output == name))
            .map(|(_, values)| values.clone())
            .unwrap_or_default()
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        self.records
            .get(&request)?
            .extras
            .iter()
            .find(|(extra, _)| extra == name)
            .map(|(_, value)| value.clone())
    }

    fn request_media(&self, request: u64) -> Option<hlse::request::Media> {
        self.records.get(&request)?.media.clone()
    }

    fn arenas(&self) -> Vec<Arena> {
        self.arenas.clone()
    }

    fn held(&self, arena: u32, from: u64) -> Vec<Page> {
        // The pages are stated in any order and served sorted by offset.
        let mut pages: Vec<Page> = self
            .held
            .iter()
            .filter(|page| page.arena == arena && page.offset >= from)
            .copied()
            .collect();
        pages.sort_unstable();

        pages
    }

    fn trial(&self) -> Option<Trial> {
        self.trial.clone()
    }

    fn events(&self) -> Vec<Event> {
        self.events.clone()
    }
}

impl Metrics for Base {
    fn series(&mut self, name: &str) -> u32 {
        let index = match self.series.iter().position(|(series, _)| series == name) {
            Some(index) => index,
            None => {
                self.series.push((name.to_owned(), 0.0));
                self.series.len() - 1
            }
        };
        u32::try_from(index + 1).unwrap_or(0)
    }

    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        if let Ok((name, labels)) = hlse::abi::decode::<(String, Vec<(String, String)>)>(message) {
            self.metrics.push(RecordedMetric {
                kind,
                name,
                labels,
                value,
            });
        }
    }

    fn log(&mut self, level: u32, message: &str) {
        self.logged.push((level, message.to_owned()));
    }

    fn now(&self) -> u64 {
        self.now
    }
}

/// A step's budget of `tokens` tokens and `requests` work entries, with no prepared shapes.
pub fn budget(tokens: u32, requests: u32) -> Budget {
    Budget {
        tokens,
        requests,
        buckets: Vec::new(),
    }
}

/// Reusable in-memory [`hlse::objects::Checkpoint`] double for package unit tests.
///
/// Serves static file bytes (or explicit per-file errors) without each model package duplicating
/// a custom `Checkpoint` + `Dispatcher` pair.
#[derive(Clone, Debug)]
pub struct FakeCheckpoint {
    files: BTreeMap<String, std::result::Result<Vec<u8>, String>>,
    format: String,
    chat: hlse::processor::ChatOptions,
}

impl Default for FakeCheckpoint {
    fn default() -> Self {
        Self {
            files: BTreeMap::new(),
            format: "safetensors".to_owned(),
            chat: hlse::processor::ChatOptions::default(),
        }
    }
}

impl FakeCheckpoint {
    /// Creates an empty checkpoint double with `"safetensors"` format and default chat options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a file's raw bytes under `name`.
    #[must_use]
    pub fn with_file(mut self, name: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.files.insert(name.into(), Ok(bytes.into()));
        self
    }

    /// Registers an explicit error returned when `name` is read.
    #[must_use]
    pub fn with_error(mut self, name: impl Into<String>, error: impl Into<String>) -> Self {
        self.files.insert(name.into(), Err(error.into()));
        self
    }

    /// Overrides the checkpoint format string returned by [`hlse::objects::Checkpoint::format`].
    #[must_use]
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = format.into();
        self
    }

    /// Overrides the chat options returned by [`hlse::objects::Checkpoint::chat`].
    #[must_use]
    pub fn with_chat(mut self, chat: hlse::processor::ChatOptions) -> Self {
        self.chat = chat;
        self
    }
}

impl hlse::objects::Checkpoint for FakeCheckpoint {
    fn file(&self, name: &str) -> Result<Vec<u8>> {
        match self.files.get(name) {
            Some(Ok(bytes)) => Ok(bytes.clone()),
            Some(Err(message)) => Err(Error::new(message.clone())),
            None => Err(Error::new(format!("reading {name}: no such file"))),
        }
    }

    fn format(&self) -> String {
        self.format.clone()
    }

    fn chat(&self) -> Result<hlse::processor::ChatOptions> {
        Ok(self.chat.clone())
    }
}

struct CheckpointDispatcher {
    checkpoint: FakeCheckpoint,
}

impl Dispatcher for CheckpointDispatcher {
    fn call(
        &mut self,
        _handle: u32,
        interface: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        if interface != "Checkpoint" {
            return Err(Error::new(format!(
                "FakeCheckpoint dispatcher does not serve interface {interface}"
            )));
        }
        <dyn hlse::objects::Checkpoint as Interface>::dispatch(&mut self.checkpoint, method, input)
    }

    fn startup(&mut self, interface: &str) -> Result<u32> {
        Err(Error::new(format!(
            "FakeCheckpoint dispatcher does not serve startup {interface}"
        )))
    }
}

/// Runs `f` with a lent [`hlse::checkpoint::Checkpoint`] backed by `checkpoint`.
pub fn with_checkpoint<T>(
    checkpoint: FakeCheckpoint,
    f: impl FnOnce(&hlse::checkpoint::Checkpoint) -> T,
) -> T {
    scope(Box::new(CheckpointDispatcher { checkpoint }), || {
        hlse::checkpoint::lend_checkpoint(1, f)
    })
    .1
}
