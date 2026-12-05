//! The check of an engine's memory trace (`platform::trace`) against the device interface's
//! machine, `hlse_core::device::DeviceModel` (`tools/verification/device`).
//!
//! A trace states what one process did with the device: uses of named ranges on streams, points
//! recorded and observed, waits, reports, leases and mappings. The check replays it record by
//! record as inputs of a new `DeviceModel`, which refuses an input whose rule does not hold. The
//! device's own progress is not in the trace: before an observation the check passes the
//! observed point's stream up to it (and, for a wait it meets, the waited stream up to the
//! waited point), as late as the observation allows, which is the order in which the device
//! passed the least before each record. Nothing the check adds can make a refused input taken.
//!
//! What the check adds besides passes, each counted in the result:
//! - a mapping of a directly addressed range the trace grants a lease of, releases or unmaps
//!   without stating its mapping first (memory mapped by an owner the trace does not follow,
//!   such as a test's allocation);
//! - nothing for a wait or an observation of a point the trace never recorded (an event
//!   recorded under capture, or before the trace began), which is skipped;
//! - nothing for a wait of a stream on its own point, which orders nothing and is skipped;
//! - a write, observed, of a range the trace reads before it states any write or placement of it
//!   (contents written before the trace began or by work it does not state, such as a forward's
//!   writes of pages), on a stream of the check's own; a range the trace placed or wrote is
//!   followed from then on.
//!
//! The joining of a memory trace with the buffer pool's (`join`) checks the `completed` words
//! the pool acted on against the reports of the engine traces beside it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::io::Write;
use std::path::Path;

use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Item, Rule};
use hlse_core::machine::Machine;

/// One record of a memory trace, by its kind and fields (`platform::trace`).
#[derive(Clone, Debug)]
pub struct Record {
    /// The line the record is on, from 1.
    pub line: usize,
    /// When it was written, in nanoseconds since the Unix epoch.
    pub at: u64,
    pub kind: String,
    fields: Vec<(String, String)>,
}

impl Record {
    fn field(&self, key: &str) -> Result<&str, String> {
        self.fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
            .ok_or_else(|| format!("line {}: a {} record without {key}", self.line, self.kind))
    }

    fn number(&self, key: &str) -> Result<u64, String> {
        let value = self.field(key)?;
        value
            .parse()
            .map_err(|_| format!("line {}: {key}={value} is no number", self.line))
    }
}

impl fmt::Display for Record {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.kind)?;
        for (key, value) in &self.fields {
            write!(formatter, " {key}={value}")?;
        }
        Ok(())
    }
}

/// Reads the records of the trace at `path`.
///
/// # Errors
///
/// A file that cannot be read, or a line that is no record.
pub fn read(path: &Path) -> Result<Vec<Record>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut records = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let mut words = line.split_whitespace();
        let Some(kind) = words.next() else {
            continue;
        };
        let mut fields = Vec::new();
        let mut at = 0;
        for word in words {
            let (key, value) = word
                .split_once('=')
                .ok_or_else(|| format!("line {}: {word} is no field", index + 1))?;
            if key == "t" {
                at = value
                    .parse()
                    .map_err(|_| format!("line {}: t={value} is no time", index + 1))?;
            } else {
                fields.push((key.to_owned(), value.to_owned()));
            }
        }
        records.push(Record {
            line: index + 1,
            at,
            kind: kind.to_owned(),
            fields,
        });
    }
    Ok(records)
}

/// A refused record: the rule its input broke.
#[derive(Clone, Debug)]
pub struct Refusal {
    pub record: Record,
    pub rule: Rule,
}

/// What a check found.
#[derive(Debug, Default)]
pub struct Checked {
    pub records: usize,
    /// Inputs given to the machine, passes included.
    pub inputs: usize,
    pub uses: usize,
    pub moves: usize,
    pub reports: usize,
    pub observations: usize,
    pub leases: usize,
    pub unmaps: usize,
    /// Passes the check added before observations.
    pub passes: usize,
    /// Mappings the check added for ranges the trace leased or released without mapping them.
    pub untracked: usize,
    /// Waits and observations of points the trace never recorded, skipped.
    pub unknown_points: usize,
    /// Waits of a stream on its own point, skipped.
    pub own_waits: usize,
    /// Writes the check added before reads of ranges whose contents the trace does not follow.
    pub unwritten: usize,
    /// Every refusal, in the order of the records.
    pub refusals: Vec<Refusal>,
    /// Each rank's reports, `(time, batch)`, by rank.
    pub reports_by_rank: BTreeMap<String, Vec<(u64, u64)>>,
}

impl fmt::Display for Checked {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} records, {} inputs ({} uses of which {} page-move copies, {} reports, {} \
             observations, {} leases, {} unmaps, {} passes added), {} untracked mappings, {} \
             untracked contents, {} unknown points, {} own-stream waits",
            self.records,
            self.inputs,
            self.uses,
            self.moves,
            self.reports,
            self.observations,
            self.leases,
            self.unmaps,
            self.passes,
            self.untracked,
            self.unwritten,
            self.unknown_points,
            self.own_waits,
        )
    }
}

/// The name of the check's own stream.
const UNTRACKED: &str = "untracked";

/// Dense numbers of the names a trace uses.
#[derive(Default)]
struct Names {
    streams: HashMap<String, usize>,
    ranks: HashMap<String, usize>,
    ranges: HashMap<String, usize>,
    direct: Vec<bool>,
    /// The arena units the device tables name, by their first address.
    units: HashMap<String, usize>,
    /// The device-table entries written, by `(stream, arena/entry)`.
    entries: HashMap<(String, String), usize>,
    /// Per entry index, its owning stream index.
    entry_streams: Vec<usize>,
    /// Last line in the trace that references each traced point id (`record`/`wait`/`observe`),
    /// so `Replay` can forget points from `DeviceModel` as soon as no later record names them.
    last_point_line: HashMap<u64, usize>,
}

impl Names {
    fn of(records: &[Record]) -> Result<Self, String> {
        let mut names = Self::default();
        for record in records {
            if let Ok(stream) = record.field("s") {
                let next = names.streams.len();
                names.streams.entry(stream.to_owned()).or_insert(next);
            }
            if let Ok(rank) = record.field("rank")
                && rank != "-"
            {
                let next = names.ranks.len();
                names.ranks.entry(rank.to_owned()).or_insert(next);
            }
            if matches!(record.kind.as_str(), "record" | "wait" | "observe")
                && let Ok(p) = record.number("p")
            {
                names.last_point_line.insert(p, record.line);
            }
            if record.kind == "entry" {
                let stream_name = record.field("s")?;
                let stream = names.streams[stream_name];
                let arena = record.field("arena").unwrap_or("-");
                let key = (
                    stream_name.to_owned(),
                    format!("{arena}/{}", record.field("e")?),
                );
                if !names.entries.contains_key(&key) {
                    names.entries.insert(key, names.entry_streams.len());
                    names.entry_streams.push(stream);
                }
                if let Ok(unit) = record.field("unit")
                    && unit != "-"
                {
                    let next = names.units.len();
                    names.units.entry(unit.to_owned()).or_insert(next);
                }
            }
            if let Ok(range) = record.field("range")
                && !names.ranges.contains_key(range)
            {
                names.ranges.insert(range.to_owned(), names.direct.len());
                names.direct.push(range.starts_with("addr:"));
            }
        }
        // The stream the check states the writes of contents the trace does not follow on.
        let next = names.streams.len();
        names.streams.insert(UNTRACKED.to_owned(), next);
        Ok(names)
    }
}

/// The replay of one trace.
struct Replay<'a> {
    model: DeviceModel,
    names: Names,
    /// The trace's point numbers, by the machine's.
    points: HashMap<u64, usize>,
    /// The trace's lease numbers, by the machine's.
    leases: HashMap<u64, usize>,
    /// The directly addressed ranges the trace stated a mapping, release or unmap of.
    followed: HashSet<usize>,
    /// Subset of `followed` mapped only implicitly via `follow` (untracked allocations or
    /// narrowed slice leases without explicit `map`/`unmap`).
    implicit_followed: HashSet<usize>,
    /// The ranges whose contents the trace follows: it placed or filled them.
    written: HashSet<usize>,
    /// Ranges with a non-filling write since their last fill/map, so an untracked fill before a
    /// read runs on the reader's stream rather than racing with its own unobserved partial write.
    unobserved_writes: HashSet<usize>,
    /// Arena units already mapped, named by an entry, or given back: the initial startup `map` of
    /// an untouched held unit needs no `Grow` because `DeviceModel::new` starts every unit held.
    units_seen: HashSet<usize>,
    checked: Checked,
    /// Where each input goes, for the model check (`tools/verification/device/scripts/trace.py`).
    steps: Option<&'a mut dyn Write>,
}

impl Replay<'_> {
    /// Gives `input` to the machine; the rule it broke when it was refused.
    fn take(&mut self, input: DeviceInput) -> Result<Option<Rule>, String> {
        self.checked.inputs += 1;
        self.model.take(input);
        let mut refused = None;
        while let Some(DeviceOutput::Refused { rule }) = self.model.next() {
            refused = Some(rule);
        }
        // A refused input is marked, which the model check holds the model's own refusal to.
        if let Some(steps) = self.steps.as_mut() {
            let mark = if refused.is_some() { " refused" } else { "" };
            writeln!(steps, "{}{mark}", step(&input)).map_err(|error| error.to_string())?;
        }
        Ok(refused)
    }

    /// Passes the device up to the machine's point `point`; false when it cannot (a lost
    /// stream, or a wait on a point that cannot pass).
    fn pass_to(&mut self, point: usize) -> Result<bool, String> {
        loop {
            let Some((stream, passed)) = self.model.point(point) else {
                return Ok(false);
            };
            if passed {
                return Ok(true);
            }
            if !self.pass_one(stream)? {
                return Ok(false);
            }
        }
    }

    /// Passes one item on `stream`, recursively advancing any stream its head `Wait` is blocked
    /// on (reading `(stream, pos)` directly from the queued `Wait`, so waited points may already
    /// have been forgotten).
    fn pass_one(&mut self, stream: usize) -> Result<bool, String> {
        if self.model.is_lost(stream) {
            return Ok(false);
        }
        while let Some(blocker) = self.model.next_wait_blocker(stream) {
            if !self.pass_one(blocker)? {
                return Ok(false);
            }
        }
        self.checked.passes += 1;
        Ok(self.take(DeviceInput::Pass { stream })?.is_none())
    }

    /// Drops `traced` from live point state when `line` was the last trace line referencing it.
    fn maybe_forget_point(&mut self, traced: u64, line: usize) {
        if self.names.last_point_line.get(&traced) == Some(&line)
            && let Some(point) = self.points.remove(&traced)
        {
            self.model.forget_point(point);
        }
    }

    fn stream(&self, record: &Record) -> Result<usize, String> {
        let name = record.field("s")?;
        self.names
            .streams
            .get(name)
            .copied()
            .ok_or_else(|| format!("line {}: stream {name} unnamed", record.line))
    }

    fn range(&self, record: &Record) -> Result<usize, String> {
        let name = record.field("range")?;
        self.names
            .ranges
            .get(name)
            .copied()
            .ok_or_else(|| format!("line {}: range {name} unnamed", record.line))
    }

    /// States the mapping of a direct range the trace did not follow before its first lease,
    /// release or unmap.
    fn follow(&mut self, range: usize) -> Result<(), String> {
        if self.followed.insert(range) {
            self.implicit_followed.insert(range);
            self.checked.untracked += 1;
            self.take(DeviceInput::Map { range })?;
        }
        Ok(())
    }

    /// States a write, observed, of `range`, whose contents the trace does not follow, before
    /// its first read: on the check's own stream (or on `on_stream` when `range` already holds an
    /// unobserved partial write), holding `lease`. Returns `Some(rule)` if the synthetic fill was
    /// refused (e.g. cross-stream `Rule::Order` conflict).
    fn fill(
        &mut self,
        on_stream: usize,
        range: usize,
        lease: Option<usize>,
    ) -> Result<Option<Rule>, String> {
        if self.written.contains(&range) {
            return Ok(None);
        }
        self.checked.unwritten += 1;
        if self.unobserved_writes.contains(&range) {
            let refused = self.take(DeviceInput::Issue {
                stream: on_stream,
                rank: None,
                batch: 0,
                range,
                write: true,
                fill: true,
                moved: false,
                lease,
                tables: false,
            })?;
            if refused.is_none() {
                self.written.insert(range);
            }
            return Ok(refused);
        }
        let stream = self.names.streams[UNTRACKED];
        let refused = self.take(DeviceInput::Issue {
            stream,
            rank: None,
            batch: 0,
            range,
            write: true,
            fill: true,
            moved: false,
            lease,
            tables: false,
        })?;
        if refused.is_some() {
            return Ok(refused);
        }
        self.written.insert(range);
        let point = self.model.counts().1;
        self.take(DeviceInput::Record { stream })?;
        self.pass_to(point)?;
        self.take(DeviceInput::Observe { point })?;
        self.model.forget_point(point);
        Ok(None)
    }

    /// Passes table writes sitting at the head of streams whose host entries already cleared
    /// `unit`, before a `Grow` of `unit` (`Grow` requires neither `tbl` nor `dtbl` to name it).
    /// Never passes uses, records, or waits.
    fn pass_cleared_tables(&mut self, unit: usize) -> Result<(), String> {
        if self.model.unit_dtbl_refs(unit) == 0 {
            return Ok(());
        }
        for entry in 0..self.model.entries_len() {
            if self.model.dtbl_unit(entry) == Some(unit) && self.model.tbl_unit(entry) != Some(unit)
            {
                let stream = self.names.entry_streams[entry];
                while !self.model.is_lost(stream)
                    && matches!(self.model.next_item(stream), Some(Item::Table(_)))
                {
                    self.checked.passes += 1;
                    if self.take(DeviceInput::Pass { stream })?.is_some() {
                        break;
                    }
                    if self.model.dtbl_unit(entry) != Some(unit) {
                        break;
                    }
                }
                if self.model.unit_dtbl_refs(unit) == 0 {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Gives `input` to the machine and records any refusal against `record`.
    fn apply(&mut self, record: &Record, input: DeviceInput) -> Result<(), String> {
        if let Some(rule) = self.take(input)? {
            self.checked.refusals.push(Refusal {
                record: record.clone(),
                rule,
            });
        }
        Ok(())
    }

    /// Replays one record, appending any refusals to `self.checked.refusals`.
    fn replay(&mut self, record: &Record) -> Result<(), String> {
        if record.kind == "entry" {
            // An entry is one of an arena's tables, written and read on one stream.
            let arena = record.field("arena").unwrap_or("-");
            let key = (
                record.field("s")?.to_owned(),
                format!("{arena}/{}", record.field("e")?),
            );
            let entry = self.names.entries[&key];
            let unit = match record.field("unit")? {
                "-" => None,
                name => {
                    let id = self.names.units[name];
                    self.units_seen.insert(id);
                    Some(id)
                }
            };
            return self.apply(record, DeviceInput::SetEntry { entry, unit });
        }
        let input = match record.kind.as_str() {
            "issue" => {
                let range = self.range(record)?;
                let rank = match record.field("rank")? {
                    "-" => None,
                    name => self.names.ranks.get(name).copied(),
                };
                let lease = match record.field("lease")? {
                    "-" => None,
                    _ => {
                        let traced = record.number("lease")?;
                        Some(self.leases.get(&traced).copied().unwrap_or(usize::MAX))
                    }
                };
                let moved = record.field("move")? == "1";
                let write = record.field("w")? == "1";
                // A trace written before `fill` was stated took every write for a fill.
                let fill = record.field("fill").map_or(write, |fill| fill == "1");
                let tables = record.field("tables") == Ok("1");
                let stream = self.stream(record)?;
                if fill {
                    self.written.insert(range);
                    self.unobserved_writes.remove(&range);
                } else if write {
                    self.unobserved_writes.insert(range);
                } else if let Some(rule) = self.fill(stream, range, lease)? {
                    self.checked.refusals.push(Refusal {
                        record: record.clone(),
                        rule,
                    });
                    return Ok(());
                }
                self.checked.uses += 1;
                self.checked.moves += usize::from(moved);
                DeviceInput::Issue {
                    stream,
                    rank,
                    batch: record.number("batch")?,
                    range,
                    write,
                    fill,
                    moved,
                    lease,
                    tables,
                }
            }
            "record" => {
                let traced = record.number("p")?;
                let point = self.model.counts().1;
                if let Some(previous) = self.points.insert(traced, point) {
                    self.model.forget_point(previous);
                }
                let input = DeviceInput::Record {
                    stream: self.stream(record)?,
                };
                self.apply(record, input)?;
                self.maybe_forget_point(traced, record.line);
                return Ok(());
            }
            "wait" => {
                let stream = self.stream(record)?;
                let traced = record.number("p")?;
                let Some(&point) = self.points.get(&traced) else {
                    self.checked.unknown_points += 1;
                    return Ok(());
                };
                if self.model.point(point).map(|(on, _)| on) == Some(stream) {
                    self.checked.own_waits += 1;
                    self.maybe_forget_point(traced, record.line);
                    return Ok(());
                }
                self.apply(record, DeviceInput::Wait { stream, point })?;
                self.maybe_forget_point(traced, record.line);
                return Ok(());
            }
            "observe" => {
                let traced = record.number("p")?;
                let Some(&point) = self.points.get(&traced) else {
                    self.checked.unknown_points += 1;
                    return Ok(());
                };
                self.checked.observations += 1;
                self.pass_to(point)?;
                self.apply(record, DeviceInput::Observe { point })?;
                self.maybe_forget_point(traced, record.line);
                return Ok(());
            }
            "report" => {
                let name = record.field("rank")?;
                let batch = record.number("batch")?;
                self.checked.reports += 1;
                self.checked
                    .reports_by_rank
                    .entry(name.to_owned())
                    .or_default()
                    .push((record.at, batch));
                let rank = self
                    .names
                    .ranks
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("line {}: rank {name} unnamed", record.line))?;
                DeviceInput::Report { rank, batch }
            }
            "grant" => {
                let range = self.range(record)?;
                self.follow(range)?;
                let lease = self.model.counts().3;
                self.leases.insert(record.number("l")?, lease);
                self.checked.leases += 1;
                DeviceInput::Grant { range }
            }
            "return" => {
                let traced = record.number("l")?;
                let lease = self.leases.get(&traced).copied().unwrap_or(usize::MAX);
                if let Some(rule) = self.take(DeviceInput::Return { lease })? {
                    self.checked.refusals.push(Refusal {
                        record: record.clone(),
                        rule,
                    });
                } else {
                    self.leases.remove(&traced);
                }
                return Ok(());
            }
            "map" => {
                let name = record.field("range")?;
                if let Some(&unit) = self.names.units.get(name)
                    && !(self.units_seen.insert(unit) && self.model.unit_held(unit))
                {
                    self.pass_cleared_tables(unit)?;
                    self.apply(record, DeviceInput::Grow { unit })?;
                }
                let range = self.range(record)?;
                if self.implicit_followed.remove(&range) {
                    self.apply(record, DeviceInput::Release { range })?;
                    if let Some(rule) = self.take(DeviceInput::Unmap { range })? {
                        self.checked.refusals.push(Refusal {
                            record: record.clone(),
                            rule,
                        });
                        return Ok(());
                    }
                    self.followed.remove(&range);
                }
                if let Some(rule) = self.take(DeviceInput::Map { range })? {
                    self.checked.refusals.push(Refusal {
                        record: record.clone(),
                        rule,
                    });
                    return Ok(());
                }
                self.followed.insert(range);
                self.written.remove(&range);
                self.unobserved_writes.remove(&range);
                return Ok(());
            }
            "place" => {
                let range = self.range(record)?;
                self.written.insert(range);
                DeviceInput::Place { range }
            }
            "release" => {
                let range = self.range(record)?;
                self.follow(range)?;
                DeviceInput::Release { range }
            }
            "remap" => {
                let range = self.range(record)?;
                self.follow(range)?;
                DeviceInput::Remap { range }
            }
            "unmap" => {
                let name = record.field("range")?;
                if let Some(&unit) = self.names.units.get(name) {
                    self.units_seen.insert(unit);
                    // A unit unmapped because its owner dropped took the tables that named it
                    // along: clear any entry naming it (stamping all steps issued so far) before
                    // checking the give-back.
                    if record.field("drop") == Ok("1") && self.model.unit_tbl_refs(unit) != 0 {
                        for entry in 0..self.model.entries_len() {
                            if self.model.tbl_unit(entry) == Some(unit) {
                                self.take(DeviceInput::SetEntry { entry, unit: None })?;
                                if self.model.unit_tbl_refs(unit) == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    self.apply(record, DeviceInput::GiveBack { unit })?;
                }
                let range = self.range(record)?;
                self.follow(range)?;
                self.checked.unmaps += 1;
                if let Some(rule) = self.take(DeviceInput::Unmap { range })? {
                    self.checked.refusals.push(Refusal {
                        record: record.clone(),
                        rule,
                    });
                    return Ok(());
                }
                self.followed.remove(&range);
                self.implicit_followed.remove(&range);
                return Ok(());
            }
            // What spare segments and captured graphs' views are, for reading beside the device's
            // faults; the machine's ranges and leases state what it checks of them.
            "arena" | "spare" | "capture" | "captured" | "view" => return Ok(()),
            other => return Err(format!("line {}: no record kind {other}", record.line)),
        };
        self.apply(record, input)
    }
}

/// Replays `records` on a new machine; with `steps`, writes every input given to it.
///
/// # Errors
///
/// A record the check cannot read; a refusal is a finding, not an error.
pub fn check(records: &[Record], steps: Option<&mut dyn Write>) -> Result<Checked, String> {
    let names = Names::of(records)?;
    let mut replay = Replay {
        model: DeviceModel::new(
            names.streams.len(),
            names.ranks.len(),
            &names.direct,
            names.units.len(),
            &names.entry_streams,
        ),
        names,
        points: HashMap::new(),
        leases: HashMap::new(),
        followed: HashSet::new(),
        implicit_followed: HashSet::new(),
        written: HashSet::new(),
        unobserved_writes: HashSet::new(),
        units_seen: HashSet::new(),
        checked: Checked::default(),
        steps,
    };
    if let Some(steps) = replay.steps.as_mut() {
        let entries = if replay.names.entry_streams.is_empty() {
            "-".to_owned()
        } else {
            replay
                .names
                .entry_streams
                .iter()
                .map(|stream| stream.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        writeln!(
            steps,
            "streams={} ranks={} direct={} units={} entries={entries}",
            replay.names.streams.len(),
            replay.names.ranks.len(),
            replay
                .names
                .direct
                .iter()
                .map(|direct| if *direct { '1' } else { '0' })
                .collect::<String>(),
            replay.names.units.len(),
        )
        .map_err(|error| error.to_string())?;
    }
    for record in records {
        replay.checked.records += 1;
        replay.replay(record)?;
    }
    Ok(replay.checked)
}

/// One input as a line of the steps the model check reads.
fn step(input: &DeviceInput) -> String {
    let optional = |value: Option<usize>| value.map_or("-".to_owned(), |value| value.to_string());
    match *input {
        DeviceInput::Issue {
            stream,
            rank,
            batch,
            range,
            write,
            fill,
            moved,
            lease,
            tables,
        } => format!(
            "issue {stream} {} {batch} {range} {} {} {} {} {}",
            optional(rank),
            u8::from(write),
            u8::from(fill),
            u8::from(moved),
            optional(lease),
            u8::from(tables)
        ),
        DeviceInput::Record { stream } => format!("record {stream}"),
        DeviceInput::Wait { stream, point } => format!("wait {stream} {point}"),
        DeviceInput::Pass { stream } => format!("pass {stream}"),
        DeviceInput::Lose { stream } => format!("lose {stream}"),
        DeviceInput::Observe { point } => format!("observe {point}"),
        DeviceInput::Report { rank, batch } => format!("report {rank} {batch}"),
        DeviceInput::Grant { range } => format!("grant {range}"),
        DeviceInput::Return { lease } => format!("return {lease}"),
        DeviceInput::Map { range } => format!("map {range}"),
        DeviceInput::Release { range } => format!("release {range}"),
        DeviceInput::Unmap { range } => format!("unmap {range}"),
        DeviceInput::Place { range } => format!("place {range}"),
        DeviceInput::Remap { range } => format!("remap {range}"),
        DeviceInput::SetEntry { entry, unit } => format!("entry {entry} {}", optional(unit)),
        DeviceInput::GiveBack { unit } => format!("giveback {unit}"),
        DeviceInput::Grow { unit } => format!("grow {unit}"),
    }
}

/// The `completed` word a buffer pool acted on, joined against the engines' reports.
#[derive(Debug)]
pub struct Joined {
    /// `completed` values the pool acted on.
    pub words: usize,
    /// Values whose group no engine trace beside them reports.
    pub unmatched: usize,
    /// Values above what every rank of their group had reported by then, with their time.
    pub ahead: Vec<(u8, u64, u64)>,
}

/// Checks each `completed` word in `words` (`(time, group, value)`, from a buffer pool's trace)
/// against the reports of the engine traces beside it: a word the pool acted on at a time is at
/// most the smallest, over the group's ranks, of the last batch each had reported by then. The
/// ranks are named `<instance>:<group>.<rank>` (`platform::trace::Rank`).
pub fn join(words: &[(u64, u8, u64)], reports: &BTreeMap<String, Vec<(u64, u64)>>) -> Joined {
    let mut joined = Joined {
        words: words.len(),
        unmatched: 0,
        ahead: Vec::new(),
    };
    for &(at, group, value) in words {
        // A rank is named `<instance>:<group>.<rank>`.
        let named = format!(":{group}.");
        let ranks: Vec<_> = reports
            .iter()
            .filter(|(rank, _)| rank.contains(&named))
            .collect();
        if ranks.is_empty() {
            joined.unmatched += 1;
            continue;
        }
        let reported = ranks
            .iter()
            .map(|(_, reports)| {
                reports
                    .iter()
                    .filter(|(time, _)| *time <= at)
                    .map(|(_, batch)| *batch)
                    .max()
                    .unwrap_or(0)
            })
            .min()
            .unwrap_or(0);
        if value > reported {
            joined.ahead.push((group, value, at));
        }
    }
    joined
}

/// A one-line description of the first refusals of `checked`, by rule.
pub fn describe(checked: &Checked, first: usize) -> String {
    let mut by_rule: BTreeMap<String, usize> = BTreeMap::new();
    for refusal in &checked.refusals {
        *by_rule.entry(format!("{:?}", refusal.rule)).or_default() += 1;
    }
    let mut text = String::new();
    for (rule, count) in &by_rule {
        let _ = write!(text, "{rule} {count}; ");
    }
    for refusal in checked.refusals.iter().take(first) {
        let _ = write!(
            text,
            "line {} `{}` broke {:?}; ",
            refusal.record.line, refusal.record, refusal.rule
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(text: &str) -> Vec<Record> {
        let path = std::env::temp_dir().join(format!(
            "device-trace-{}-{}.trace",
            std::process::id(),
            text.len()
        ));
        std::fs::write(&path, text).unwrap();
        let read = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        read
    }

    /// A batch that carries a page move and nothing else, as a batch with no rows does: its
    /// report needs a point behind the move that the host observed.
    const MOVE: &str = "\
issue t=1 s=0x10 rank=0.0 batch=1 range=page:1:0 w=0 move=1 lease=-
issue t=2 s=0x10 rank=0.0 batch=1 range=page:1:4096 w=1 move=1 lease=-
";

    #[test]
    fn a_batch_reported_before_its_move_was_observed_is_refused() {
        let checked = check(
            &records(&format!("{MOVE}report t=3 rank=0.0 batch=1\n")),
            None,
        )
        .unwrap();
        assert_eq!(checked.refusals.len(), 1);
        assert_eq!(checked.refusals[0].rule, Rule::Completion);
        assert_eq!(checked.refusals[0].record.line, 3);
    }

    #[test]
    fn a_batch_reported_once_a_point_behind_its_move_was_observed_is_taken() {
        let text =
            format!("{MOVE}record t=3 s=0x10 p=7\nobserve t=4 p=7\nreport t=5 rank=0.0 batch=1\n");
        let checked = check(&records(&text), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
    }

    /// A page given to a new holder holds the previous holder's bytes: a read before the new
    /// holder writes it (masked attention over a KV page placed where a recurrent state was)
    /// reads them.
    #[test]
    fn a_read_of_a_placed_page_before_its_write_is_refused() {
        let text = "\
issue t=1 s=0x10 rank=- batch=0 range=page:1:0 w=1 move=0 lease=-
record t=2 s=0x10 p=1
observe t=3 p=1
place t=4 range=page:1:0
issue t=5 s=0x10 rank=- batch=0 range=page:1:0 w=0 move=0 lease=-
issue t=6 s=0x10 rank=- batch=0 range=page:1:0 w=1 move=0 lease=-
issue t=7 s=0x10 rank=- batch=0 range=page:1:0 w=0 move=0 lease=-
";
        let checked = check(&records(text), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Unwritten);
        assert_eq!(checked.refusals[0].record.line, 5);
    }

    /// A KV page placed where a recurrent state was holds the state's bytes until cleared:
    /// a forward that writes its new token's slots and reads the whole page through masked
    /// attention reads them. With the page cleared at its placement, the read is taken.
    #[test]
    fn a_placed_page_read_whole_after_a_partial_write_is_refused_unless_cleared() {
        let placed = "\
issue t=1 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-
place t=2 range=page:1:0
";
        let forward = "\
issue t=4 s=0x10 rank=0.0 batch=1 range=page:1:0 w=1 fill=0 move=0 lease=-
issue t=5 s=0x10 rank=0.0 batch=1 range=page:1:0 w=0 fill=0 move=0 lease=-
";
        let checked = check(&records(&format!("{placed}{forward}")), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Unwritten);
        assert_eq!(checked.refusals[0].record.line, 4);

        let clear = "issue t=3 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-\n";
        let checked = check(&records(&format!("{placed}{clear}{forward}")), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
    }

    /// A unit an entry named is given back while a step issued against it has not passed: the
    /// arena fault family's order (a give-back, then the step that read the larger extent).
    #[test]
    fn a_unit_given_back_before_the_steps_that_read_it_ended_is_found() {
        let text = "\
map t=1 range=addr:0x1000
grant t=2 l=3 range=addr:0x1000
entry t=3 s=0x10 e=0.1.0 unit=addr:0x8000
issue t=4 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=0 move=0 tables=1 lease=3
entry t=5 s=0x10 e=0.1.0 unit=-
release t=6 range=addr:0x8000
unmap t=7 range=addr:0x8000
";
        let checked = check(&records(text), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Stamp);
        assert_eq!(checked.refusals[0].record.line, 7);

        // Once the step's point was observed, the give-back is in order.
        let observed = text.replace(
            "release t=6",
            "record t=5 s=0x10 p=9\nobserve t=5 p=9\nrelease t=6",
        );
        let checked = check(&records(&observed), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
    }

    #[test]
    fn a_unit_given_back_while_an_entry_names_it_is_refused() {
        let text = "\
map t=1 range=addr:0x8000
entry t=2 s=0x10 arena=addr:0x5000 e=0.1.0 unit=addr:0x8000
release t=3 range=addr:0x8000
unmap t=4 range=addr:0x8000
";
        let checked = check(&records(text), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Table);
        assert_eq!(checked.refusals[0].record.line, 4);
    }

    /// A teardown unmap (`drop=1`) clears entries that still name the unit, so a clean teardown
    /// is taken, while an in-flight step that read the entry is still refused (`Rule::Stamp`).
    #[test]
    fn a_teardown_unmap_still_refuses_an_in_flight_table_reading_step() {
        let base = "\
map t=1 range=addr:0x1000
grant t=2 l=3 range=addr:0x1000
map t=3 range=addr:0x8000
entry t=4 s=0x10 arena=addr:0x5000 e=0.1.0 unit=addr:0x8000
issue t=5 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=0 move=0 tables=1 lease=3
release t=6 range=addr:0x8000
unmap t=7 range=addr:0x8000 drop=1
";
        let checked = check(&records(base), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Stamp);
        assert_eq!(checked.refusals[0].record.line, 7);

        let observed = base.replace(
            "release t=6",
            "record t=5 s=0x10 p=9\nobserve t=5 p=9\nrelease t=6",
        );
        let checked = check(&records(&observed), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
    }

    /// Two ranks (two streams) owning distinct entries naming the same arena unit: giving the unit
    /// back and regrowing it succeeds once both entries are cleared and steps ended, and fails if
    /// either stream's entry still names the unit.
    #[test]
    fn multi_stream_table_entries_give_back_and_grow_round_trip() {
        let text = "\
map t=1 range=addr:0x1000
grant t=2 l=1 range=addr:0x1000
map t=3 range=addr:0x2000
grant t=4 l=2 range=addr:0x2000
map t=5 range=addr:0x8000
entry t=6 s=0x10 arena=addr:0x5000 e=0.0.0 unit=addr:0x8000
entry t=7 s=0x20 arena=addr:0x6000 e=0.0.0 unit=addr:0x8000
issue t=8 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=0 move=0 tables=1 lease=1
issue t=9 s=0x20 rank=- batch=0 range=addr:0x2000 w=1 fill=0 move=0 tables=1 lease=2
record t=10 s=0x10 p=1
record t=11 s=0x20 p=2
observe t=12 p=1
observe t=13 p=2
entry t=14 s=0x10 arena=addr:0x5000 e=0.0.0 unit=-
entry t=15 s=0x20 arena=addr:0x6000 e=0.0.0 unit=-
release t=16 range=addr:0x8000
unmap t=17 range=addr:0x8000
map t=18 range=addr:0x8000
entry t=19 s=0x20 arena=addr:0x6000 e=0.0.0 unit=addr:0x8000
issue t=20 s=0x20 rank=- batch=0 range=addr:0x2000 w=1 fill=0 move=0 tables=1 lease=2
record t=21 s=0x20 p=3
observe t=22 p=3
";
        let mut steps = Vec::new();
        let checked = check(&records(text), Some(&mut steps)).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
        let steps_text = String::from_utf8(steps).unwrap();
        assert!(steps_text.contains("giveback 0"));
        assert!(steps_text.contains("grow 0"));
        assert!(steps_text.contains("entry 0 0"));
        assert!(steps_text.contains("entry 1 0"));
    }

    #[test]
    fn a_region_unmapped_while_a_lease_of_it_lives_is_refused() {
        let text = "\
map t=1 range=addr:0x1000
grant t=2 l=5 range=addr:0x1000
issue t=3 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 move=0 lease=5
record t=4 s=0x10 p=1
observe t=5 p=1
release t=6 range=addr:0x1000
unmap t=7 range=addr:0x1000
return t=8 l=5
";
        let checked = check(&records(text), None).unwrap();
        assert_eq!(checked.refusals.len(), 1);
        assert_eq!(checked.refusals[0].rule, Rule::Leased);
    }

    #[test]
    fn a_word_above_what_a_rank_of_its_group_reported_fails_the_join() {
        let reports = BTreeMap::from([
            ("1:3.0".to_owned(), vec![(10, 4)]),
            ("1:3.1".to_owned(), vec![(10, 2), (30, 4)]),
        ]);
        let joined = join(&[(20, 3, 2), (25, 3, 3), (40, 3, 4), (40, 9, 1)], &reports);
        assert_eq!(joined.words, 4);
        assert_eq!(joined.unmatched, 1);
        assert_eq!(joined.ahead, vec![(3, 3, 25)]);
    }

    /// A cross-stream wait whose waited point is never directly observed (so `Replay` forgets it
    /// right after `wait`) still passes cleanly when the waiting stream's later point is observed.
    #[test]
    fn cross_stream_wait_passes_after_waited_point_is_forgotten() {
        let text = "\
map t=1 range=addr:0x1000
grant t=2 l=1 range=addr:0x1000
issue t=3 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=1 move=0 lease=1
record t=4 s=0x10 p=10
wait t=5 s=0x20 p=10
issue t=6 s=0x20 rank=- batch=0 range=addr:0x1000 w=0 fill=0 move=0 lease=1
record t=7 s=0x20 p=20
observe t=8 p=20
return t=9 l=1
release t=10 range=addr:0x1000
unmap t=11 range=addr:0x1000
";
        let checked = check(&records(text), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));
    }

    /// Compaction bounds live executable state across long runs while keeping every refusal rule
    /// identical to full history (`Rule::Unknown`, `Rule::Table`, `Rule::Stamp`, `Rule::Leased`).
    #[test]
    fn compaction_bounds_live_state_across_long_runs_and_preserves_refusals() {
        let mut model = DeviceModel::new(2, 1, &vec![true], 1, &vec![0]);
        let step = |model: &mut DeviceModel, input: DeviceInput| -> Option<Rule> {
            model.take(input);
            let mut refused = None;
            while let Some(DeviceOutput::Refused { rule }) = model.next() {
                refused = Some(rule);
            }
            refused
        };

        assert_eq!(step(&mut model, DeviceInput::Map { range: 0 }), None);

        for round in 1..=10_000u64 {
            let lease = model.counts().3;
            assert_eq!(step(&mut model, DeviceInput::Grant { range: 0 }), None);
            assert_eq!(
                step(
                    &mut model,
                    DeviceInput::SetEntry {
                        entry: 0,
                        unit: Some(0),
                    },
                ),
                None
            );
            assert_eq!(
                step(
                    &mut model,
                    DeviceInput::Issue {
                        stream: 0,
                        rank: Some(0),
                        batch: round,
                        range: 0,
                        write: true,
                        fill: true,
                        moved: false,
                        lease: Some(lease),
                        tables: true,
                    },
                ),
                None
            );
            let p0 = model.counts().1;
            assert_eq!(step(&mut model, DeviceInput::Record { stream: 0 }), None);
            assert_eq!(
                step(
                    &mut model,
                    DeviceInput::Wait {
                        stream: 1,
                        point: p0,
                    },
                ),
                None
            );
            // Forget `p0` immediately: `Pass(1)` still sees `(stream=0, pos)` inline on the wait.
            model.forget_point(p0);
            assert_eq!(
                step(&mut model, DeviceInput::Observe { point: p0 }),
                Some(Rule::Unknown)
            );

            assert_eq!(
                step(
                    &mut model,
                    DeviceInput::SetEntry {
                        entry: 0,
                        unit: None,
                    },
                ),
                None
            );
            // Step on stream 0 has not ended yet: GiveBack must refuse with `Rule::Stamp`.
            if round == 10_000 {
                assert_eq!(
                    step(&mut model, DeviceInput::GiveBack { unit: 0 }),
                    Some(Rule::Stamp)
                );
            }

            let p1 = model.counts().1;
            assert_eq!(step(&mut model, DeviceInput::Record { stream: 1 }), None);
            // Pass stream 0 through SetEntry(Some), Issue, Record(p0), SetEntry(None).
            for _ in 0..4 {
                assert_eq!(step(&mut model, DeviceInput::Pass { stream: 0 }), None);
            }
            // Pass stream 1 through Wait(p0), Record(p1).
            for _ in 0..2 {
                assert_eq!(step(&mut model, DeviceInput::Pass { stream: 1 }), None);
            }
            assert_eq!(step(&mut model, DeviceInput::Observe { point: p1 }), None);
            model.forget_point(p1);
            assert_eq!(
                step(
                    &mut model,
                    DeviceInput::Report {
                        rank: 0,
                        batch: round,
                    },
                ),
                None
            );
            assert_eq!(step(&mut model, DeviceInput::Return { lease }), None);
            assert_eq!(step(&mut model, DeviceInput::GiveBack { unit: 0 }), None);
            assert_eq!(step(&mut model, DeviceInput::Grow { unit: 0 }), None);
        }

        // All live containers stay empty after draining, while total historical counts advanced.
        assert_eq!(model.live_counts(), (0, 0, 0, 0));
        assert_eq!(model.counts(), (2, 20_000, 10_000, 10_000));
        assert!(!model.faulted());
    }

    /// Virtual-address reuse between untracked allocations (implicit `follow`) and explicit
    /// tracked mappings (`map`/`release`/`unmap`) succeeds when old leases have returned, while
    /// still refusing double explicit `map` (`Rule::Address`) and mapping over a live lease
    /// (`Rule::Leased`).
    #[test]
    fn va_reuse_between_untracked_and_tracked_mappings_enforces_leases_and_double_map() {
        let clean = "\
grant t=1 l=1 range=addr:0x6000
return t=2 l=1
map t=3 range=addr:0x6000
release t=4 range=addr:0x6000
unmap t=5 range=addr:0x6000
grant t=6 l=2 range=addr:0x6000
return t=7 l=2
map t=8 range=addr:0x6000
";
        let checked = check(&records(clean), None).unwrap();
        assert!(checked.refusals.is_empty(), "{}", describe(&checked, 3));

        let double_map = "\
map t=1 range=addr:0x6000
map t=2 range=addr:0x6000
";
        let checked = check(&records(double_map), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Address);

        let still_leased = "\
grant t=1 l=1 range=addr:0x6000
map t=2 range=addr:0x6000
";
        let checked = check(&records(still_leased), None).unwrap();
        assert_eq!(checked.refusals.len(), 1, "{}", describe(&checked, 3));
        assert_eq!(checked.refusals[0].rule, Rule::Leased);
    }
}
