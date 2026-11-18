//! A base for the unit tests of packages.
//!
//! A package's calls to the base (a request's fields, the serving options, the positions a group
//! holds of a request) reach the [`Host`] the base installed on the thread
//! ([`uniserve::host::native::enter`]). [`Base`] is such a host over records a test states, and
//! builds the views a schedule reads from the same records, so a test states each request once.
//!
//! ```text
//! let mut base = Base::default();
//! base.record(1, Record { pending: 100, ..Record::default() });
//! let queue = base.queue(&[4096]);
//! let batches = base.run(|| schedule.pick(&queue, &budget(8192, 256)));
//! assert_eq!(work(&batches), [(0, 1, 100)]);
//! ```

use std::collections::BTreeMap;

use uniserve::host::{Host, native};
use uniserve::options::Options;
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Budget, Group, GroupId, Queue, Victim};
use uniserve::time::Instant;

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
    /// The group that holds the request's private contexts: `Some` for a running request,
    /// `None` for a waiting one.
    pub group: Option<GroupId>,
    /// The named outputs of the request's last step.
    pub outputs: Vec<(String, Vec<f32>)>,
    /// The extra fields the handler stored.
    pub extras: Vec<(String, String)>,
}

/// The base of a test: request records by identifier, the serving options, each group's hit of
/// each request, and the instant of the step.
#[derive(Debug)]
pub struct Base {
    records: BTreeMap<u64, Record>,
    hits: BTreeMap<(u32, u64), u32>,
    options: Options,
    now: u64,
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
            now: 0,
        }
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

    /// Sets the instant of the next step, in nanoseconds.
    pub fn at(&mut self, nanos: u64) {
        self.now = nanos;
    }

    /// The queue of the recorded requests over groups with `free` positions each, indexed as
    /// given: running and waiting requests in arrival order (ties by identifier), each group's
    /// running requests those whose record names it.
    pub fn queue(&self, free: &[u32]) -> Queue {
        let ordered = self.arrival_order();
        let view = |id: u64| Request::new(RequestId(id), self.records[&id].group);

        let running = ordered
            .iter()
            .filter(|id| self.records[id].group.is_some())
            .map(|&id| view(id))
            .collect();
        let waiting = ordered
            .iter()
            .filter(|id| self.records[id].group.is_none())
            .map(|&id| view(id))
            .collect();
        let groups = free
            .iter()
            .enumerate()
            .map(|(group, &free)| {
                let running = ordered
                    .iter()
                    .filter(|id| self.records[id].group == Some(group))
                    .map(|&id| view(id))
                    .collect();
                Group::new(group, free, running)
            })
            .collect();

        Queue::new(running, waiting, groups, Instant::from_nanos(self.now))
    }

    /// Runs `call`, a call of the base into a package, with this base answering the package's
    /// calls to it.
    pub fn run<R>(&mut self, call: impl FnOnce() -> R) -> R {
        native::enter(self, call)
    }

    /// The recorded requests' identifiers in arrival order, ties by identifier.
    fn arrival_order(&self) -> Vec<u64> {
        let mut ordered: Vec<u64> = self.records.keys().copied().collect();
        ordered.sort_by_key(|id| (self.records[id].arrived_at, *id));
        ordered
    }
}

impl Host for Base {
    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let Some(record) = self.records.get(&request) else {
            return 0;
        };

        // The fields by their index at the boundary: priority, arrival, last emission,
        // generated, pending.
        match field {
            0 => record.priority as i64 as u64,
            1 => record.arrived_at,
            2 if record.emitted_at == 0 => record.arrived_at,
            2 => record.emitted_at,
            3 => u64::from(record.generated),
            4 => u64::from(record.pending),
            _ => 0,
        }
    }

    fn request_output(&mut self, request: u64, name: &str) -> Vec<f32> {
        self.records
            .get(&request)
            .and_then(|record| record.outputs.iter().find(|(output, _)| output == name))
            .map(|(_, values)| values.clone())
            .unwrap_or_default()
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        self.records
            .get(&request)?
            .extras
            .iter()
            .find(|(extra, _)| extra == name)
            .map(|(_, value)| value.clone())
    }

    #[expect(
        clippy::expect_used,
        reason = "the options are a plain struct, whose encoding cannot fail"
    )]
    fn queue_options(&mut self) -> Vec<u8> {
        uniserve::abi::encode(&self.options).expect("the options encode")
    }

    fn group_hit(&mut self, group: u32, request: u64) -> u32 {
        self.hits.get(&(group, request)).copied().unwrap_or(0)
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

/// Every work entry of `batches` as (group, request, tokens), in the order the batches state
/// them.
pub fn work(batches: &[Batch]) -> Vec<(GroupId, u64, u32)> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .work
                .iter()
                .map(|work| (batch.group, work.request.0, work.tokens))
        })
        .collect()
}

/// Each victim as `"block <id>"` or `"request <id>"`, in the order the schedule gave them up.
pub fn victims(victims: &[Victim]) -> Vec<String> {
    victims
        .iter()
        .map(|victim| match victim {
            Victim::Block(block) => format!("block {}", block.0),
            Victim::Request(request) => format!("request {}", request.0),
        })
        .collect()
}
