//! The check of an engine's memory trace (`platform::trace`) against the device interface's
//! machine, `hlse_core::device::DeviceModel`, through the shared [`platform::ledger::DeviceMonitor`].
//!
//! A trace states what one process did with the device: uses of named ranges on streams, points
//! recorded and observed, waits, reports, leases, mappings (including read-only and guard regions),
//! page placements, and device-table entries. [`check`] parses each record and feeds it to the
//! exact same [`DeviceMonitor`] that checks live engines, keeping online and offline enforcement
//! identical.
//!
//! The joining of a memory trace with the buffer pool's (`join`) checks the `completed` words
//! the pool acted on against the reports of the engine traces beside it.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::io::Write;
use std::path::Path;

use platform::ledger::{DeviceMonitor, Mode, RangeRegistry, RegionAccess};
use platform::trace::{IssueOp, Range, Rank};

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

    fn optional_field(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    fn number(&self, key: &str) -> Result<u64, String> {
        let value = self.field(key)?;
        parse_u64(value, self.line, key)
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

fn parse_u64(raw: &str, line: usize, key: &str) -> Result<u64, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|_| format!("line {}: {key}={raw} is no hex number", line))
    } else {
        raw.parse()
            .map_err(|_| format!("line {}: {key}={raw} is no number", line))
    }
}

fn parse_stream(raw: &str, fallback: &mut HashMap<String, usize>) -> usize {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X"))
        && let Ok(handle) = usize::from_str_radix(hex, 16)
    {
        return handle;
    }
    if let Ok(handle) = raw.parse::<usize>() {
        return handle;
    }
    let next = usize::MAX - fallback.len();
    *fallback.entry(raw.to_owned()).or_insert(next)
}

fn parse_rank(raw: &str, line: usize) -> Result<Option<Rank>, String> {
    if raw == "-" {
        return Ok(None);
    }
    let (instance, rest) = match raw.split_once(':') {
        Some((inst, rest)) => (
            inst.parse::<u32>()
                .map_err(|_| format!("line {line}: rank={raw} has invalid instance"))?,
            rest,
        ),
        None => (0, raw),
    };
    let (group, rank) = rest
        .split_once('.')
        .ok_or_else(|| format!("line {line}: rank={raw} is no group.rank"))?;
    Ok(Some(Rank {
        instance,
        group: group
            .parse()
            .map_err(|_| format!("line {line}: rank={raw} has invalid group"))?,
        rank: rank
            .parse()
            .map_err(|_| format!("line {line}: rank={raw} has invalid rank"))?,
    }))
}

fn parse_address(raw: &str, line: usize, key: &str) -> Result<u64, String> {
    let addr = raw
        .strip_prefix("addr:")
        .ok_or_else(|| format!("line {line}: {key}={raw} is no addr:"))?;
    parse_u64(addr, line, key)
}

fn parse_range(raw: &str, line: usize) -> Result<Range, String> {
    if let Some(addr) = raw.strip_prefix("addr:") {
        return Ok(Range::Address(parse_u64(addr, line, "range")?));
    }
    if let Some(rest) = raw.strip_prefix("page:") {
        let mut parts = rest.split(':');
        let first = parts
            .next()
            .ok_or_else(|| format!("line {line}: range={raw} is incomplete"))?;
        let second = parts
            .next()
            .ok_or_else(|| format!("line {line}: range={raw} is incomplete"))?;
        return match parts.next() {
            Some(third) if parts.next().is_none() => Ok(Range::Page {
                base: parse_u64(first, line, "range")?,
                arena: second
                    .parse()
                    .map_err(|_| format!("line {line}: range={raw} has invalid arena"))?,
                offset: parse_u64(third, line, "range")?,
            }),
            None => Ok(Range::Page {
                base: 0,
                arena: first
                    .parse()
                    .map_err(|_| format!("line {line}: range={raw} has invalid arena"))?,
                offset: parse_u64(second, line, "range")?,
            }),
            _ => Err(format!("line {line}: range={raw} has too many fields")),
        };
    }
    Err(format!("line {line}: range={raw} is no range"))
}

fn parse_entry(raw: &str, line: usize) -> Result<(u8, u32, u32), String> {
    let mut parts = raw.split('.');
    let class = parts
        .next()
        .ok_or_else(|| format!("line {line}: e={raw} is incomplete"))?
        .parse()
        .map_err(|_| format!("line {line}: e={raw} has invalid class"))?;
    let slot = parts
        .next()
        .ok_or_else(|| format!("line {line}: e={raw} is incomplete"))?
        .parse()
        .map_err(|_| format!("line {line}: e={raw} has invalid slot"))?;
    let position = parts
        .next()
        .ok_or_else(|| format!("line {line}: e={raw} is incomplete"))?
        .parse()
        .map_err(|_| format!("line {line}: e={raw} has invalid position"))?;
    if parts.next().is_some() {
        return Err(format!("line {line}: e={raw} has too many parts"));
    }
    Ok((class, slot, position))
}

fn parse_access(raw: &str, line: usize) -> Result<RegionAccess, String> {
    match raw {
        "rw" => Ok(RegionAccess::ReadWrite),
        "ro" => Ok(RegionAccess::ReadOnly),
        "guard" => Ok(RegionAccess::Guard),
        other => Err(format!("line {line}: unknown access={other}")),
    }
}

/// Per-rank `(time_ns, batch)` report sequences extracted from a trace for [`join`].
pub type ReportsByRank = BTreeMap<String, Vec<(u64, u64)>>;

/// Replays `records` through [`DeviceMonitor`]; with `steps`, writes the model header and every
/// input given to `DeviceModel`.
///
/// Returns the populated ledger (carrying counts, summary, and kept refusals) and each rank's
/// `(time, batch)` reports for [`join`].
///
/// # Errors
///
/// A record that cannot be parsed or a write failure on `steps`; a model refusal is recorded on
/// the returned ledger rather than returned as `Err`.
pub fn check(
    records: &[Record],
    steps: Option<&mut dyn Write>,
) -> Result<(DeviceMonitor, ReportsByRank), String> {
    let mut last_point_line: HashMap<u64, usize> = HashMap::new();
    for record in records {
        if matches!(record.kind.as_str(), "record" | "wait" | "observe")
            && let Ok(p) = record.number("p")
        {
            last_point_line.insert(p, record.line);
        }
    }

    let mut ledger = DeviceMonitor::with_mode(Mode::Report);
    if steps.is_some() {
        ledger.enable_step_recording();
    }
    let mut ranges = RangeRegistry::new();
    let mut fallback_streams: HashMap<String, usize> = HashMap::new();
    let mut reports_by_rank: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();

    for record in records {
        match record.kind.as_str() {
            "issue" => {
                let stream = parse_stream(record.field("s")?, &mut fallback_streams);
                let range = parse_range(record.field("range")?, record.line)?;
                let rank = match parse_rank(record.field("rank")?, record.line)? {
                    Some(r) => Some((r, record.number("batch")?)),
                    None => None,
                };
                let lease = match record.field("lease")? {
                    "-" => 0,
                    _ => record.number("lease")?,
                };
                let moved = record.field("move")? == "1";
                let write = record.field("w")? == "1";
                let fill = record.field("fill")? == "1";
                let tables = record.optional_field("tables") == Some("1");
                let _ = ledger.issue(
                    &mut ranges,
                    stream,
                    rank,
                    IssueOp {
                        range,
                        write,
                        fill,
                        moved,
                        lease,
                    },
                    tables,
                );
            }
            "record" => {
                let stream = parse_stream(record.field("s")?, &mut fallback_streams);
                let point = record.number("p")?;
                let _ = ledger.record(&ranges, stream, point);
                if last_point_line.get(&point) == Some(&record.line) {
                    ledger.forget_point(point);
                }
            }
            "wait" => {
                let stream = parse_stream(record.field("s")?, &mut fallback_streams);
                let point = record.number("p")?;
                let _ = ledger.wait(&ranges, stream, point);
                if last_point_line.get(&point) == Some(&record.line) {
                    ledger.forget_point(point);
                }
            }
            "observe" => {
                let point = record.number("p")?;
                let _ = ledger.observe(&ranges, point);
                if last_point_line.get(&point) == Some(&record.line) {
                    ledger.forget_point(point);
                }
            }
            "report" => {
                let raw_rank = record.field("rank")?;
                let rank = parse_rank(raw_rank, record.line)?
                    .ok_or_else(|| format!("line {}: report with rank=-", record.line))?;
                let batch = record.number("batch")?;
                reports_by_rank
                    .entry(raw_rank.to_owned())
                    .or_default()
                    .push((record.at, batch));
                let _ = ledger.report(&ranges, rank, batch);
            }
            "grant" => {
                let lease = record.number("l")?;
                let range = parse_range(record.field("range")?, record.line)?;
                let _ = ledger.grant(&mut ranges, lease, range);
            }
            "return" => {
                let lease = record.number("l")?;
                let _ = ledger.return_lease(&ranges, lease);
            }
            "map" => {
                let range = parse_range(record.field("range")?, record.line)?;
                let bytes = match record.optional_field("bytes") {
                    Some(value) => parse_u64(value, record.line, "bytes")?,
                    None => 0,
                };
                let access = match record.optional_field("access") {
                    Some(value) => parse_access(value, record.line)?,
                    None => RegionAccess::ReadWrite,
                };
                if access == RegionAccess::Guard {
                    if let Range::Address(start) = range {
                        let _ = ledger.declare_guard(&mut ranges, start, bytes);
                    }
                } else {
                    let _ = ledger.map_with(&mut ranges, range, bytes, access);
                }
            }
            "place" => {
                let range = parse_range(record.field("range")?, record.line)?;
                let _ = ledger.place(&mut ranges, range);
            }
            "release" => {
                let range = parse_range(record.field("range")?, record.line)?;
                let _ = ledger.release(&mut ranges, range);
            }
            "remap" => {
                let range = parse_range(record.field("range")?, record.line)?;
                let bytes = match record.optional_field("bytes") {
                    Some(value) => parse_u64(value, record.line, "bytes")?,
                    None => 0,
                };
                match record.optional_field("access") {
                    Some(value) => {
                        let access = parse_access(value, record.line)?;
                        let _ = ledger.remap_with(&mut ranges, range, bytes, access);
                    }
                    None => {
                        let _ = ledger.remap(&mut ranges, range);
                    }
                }
            }
            "unmap" => {
                let range = parse_range(record.field("range")?, record.line)?;
                let dropped = record.optional_field("drop") == Some("1");
                let _ = ledger.unmap(&mut ranges, range, dropped);
            }
            "entry" => {
                let stream = parse_stream(record.field("s")?, &mut fallback_streams);
                let arena = match record.optional_field("arena") {
                    Some("-") | None => 0,
                    Some(raw) => parse_address(raw, record.line, "arena")?,
                };
                let entry = parse_entry(record.field("e")?, record.line)?;
                let unit = match record.field("unit")? {
                    "-" => None,
                    raw => Some(parse_address(raw, record.line, "unit")?),
                };
                let _ = ledger.entry(&ranges, stream, arena, entry, unit);
            }
            // Diagnostic layout records ignored by the device model.
            "arena" | "spare" | "capture" | "captured" | "view" => {}
            other => return Err(format!("line {}: no record kind {other}", record.line)),
        }
    }

    if let Some(writer) = steps {
        ledger
            .write_steps(writer)
            .map_err(|error| error.to_string())?;
    }
    Ok((ledger, reports_by_rank))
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
pub fn join(words: &[(u64, u8, u64)], reports: &ReportsByRank) -> Joined {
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

/// A one-line description of the first refusals recorded by `ledger`, by rule.
pub fn describe(ledger: &DeviceMonitor, first: usize) -> String {
    let mut by_rule: BTreeMap<&str, usize> = BTreeMap::new();
    for refusal in ledger.kept() {
        *by_rule.entry(refusal.rule.as_str()).or_default() += 1;
    }
    let mut text = String::new();
    for (rule, count) in &by_rule {
        let _ = write!(text, "{rule} {count}; ");
    }
    for refusal in ledger.kept().iter().take(first) {
        let _ = write!(text, "`{}` broke {}; ", refusal.input, refusal.rule);
    }
    text
}

#[cfg(test)]
mod tests {
    use hlse_core::device::{DeviceInput, DeviceModel, DeviceOutput, Rule};
    use hlse_core::machine::Machine;

    use super::*;

    fn records(text: &str) -> Vec<Record> {
        use std::io::Write as _;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.flush().unwrap();
        read(file.path()).unwrap()
    }

    /// A batch that carries a page move and nothing else, as a batch with no rows does: its
    /// report needs a point behind the move that the host observed.
    const MOVE: &str = "\
issue t=1 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-
issue t=2 s=0x10 rank=0.0 batch=1 range=page:1:0 w=0 fill=0 move=1 lease=-
issue t=3 s=0x10 rank=0.0 batch=1 range=page:1:4096 w=1 fill=1 move=1 lease=-
";

    #[test]
    fn a_batch_reported_before_its_move_was_observed_is_refused() {
        let (ledger, _) = check(
            &records(&format!("{MOVE}report t=4 rank=0.0 batch=1\n")),
            None,
        )
        .unwrap();
        assert_eq!(ledger.refusals(), 1);
        assert_eq!(ledger.kept()[0].rule, "Completion");
        assert_eq!(ledger.kept()[0].operation, "report");
    }

    #[test]
    fn a_batch_reported_once_a_point_behind_its_move_was_observed_is_taken() {
        let text =
            format!("{MOVE}record t=4 s=0x10 p=7\nobserve t=5 p=7\nreport t=6 rank=0.0 batch=1\n");
        let (ledger, _) = check(&records(&text), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
    }

    /// A page given to a new holder holds the previous holder's bytes: a read before the new
    /// holder writes it (masked attention over a KV page placed where a recurrent state was)
    /// reads them.
    #[test]
    fn a_read_of_a_placed_page_before_its_write_is_refused() {
        let text = "\
issue t=1 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-
record t=2 s=0x10 p=1
observe t=3 p=1
place t=4 range=page:1:0
issue t=5 s=0x10 rank=- batch=0 range=page:1:0 w=0 fill=0 move=0 lease=-
issue t=6 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-
issue t=7 s=0x10 rank=- batch=0 range=page:1:0 w=0 fill=0 move=0 lease=-
";
        let (ledger, _) = check(&records(text), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Unwritten");
        assert_eq!(ledger.kept()[0].operation, "issue");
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
        let (ledger, _) = check(&records(&format!("{placed}{forward}")), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Unwritten");
        assert_eq!(ledger.kept()[0].operation, "issue");

        let clear = "issue t=3 s=0x10 rank=- batch=0 range=page:1:0 w=1 fill=1 move=0 lease=-\n";
        let (ledger, _) = check(&records(&format!("{placed}{clear}{forward}")), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
    }

    /// A unit an entry named is given back while a step issued against it has not passed: the
    /// arena fault family's order (a give-back, then the step that read the larger extent).
    #[test]
    fn a_unit_given_back_before_the_steps_that_read_it_ended_is_found() {
        let text = "\
map t=1 range=addr:0x1000
grant t=2 l=3 range=addr:0x1000
map t=3 range=addr:0x8000
entry t=4 s=0x10 e=0.1.0 unit=addr:0x8000
issue t=5 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=0 move=0 tables=1 lease=3
entry t=6 s=0x10 e=0.1.0 unit=-
release t=7 range=addr:0x8000
unmap t=8 range=addr:0x8000
";
        let (ledger, _) = check(&records(text), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Stamp");
        assert_eq!(ledger.kept()[0].operation, "giveback");

        // Once the step's point was observed, the give-back is in order.
        let observed = text.replace(
            "release t=7",
            "record t=6 s=0x10 p=9\nobserve t=6 p=9\nrelease t=7",
        );
        let (ledger, _) = check(&records(&observed), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
    }

    #[test]
    fn a_unit_given_back_while_an_entry_names_it_is_refused() {
        let text = "\
map t=1 range=addr:0x8000
entry t=2 s=0x10 arena=addr:0x5000 e=0.1.0 unit=addr:0x8000
release t=3 range=addr:0x8000
unmap t=4 range=addr:0x8000
";
        let (ledger, _) = check(&records(text), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Table");
        assert_eq!(ledger.kept()[0].operation, "giveback");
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
        let (ledger, _) = check(&records(base), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Stamp");
        assert_eq!(ledger.kept()[0].operation, "giveback");

        let observed = base.replace(
            "release t=6",
            "record t=5 s=0x10 p=9\nobserve t=5 p=9\nrelease t=6",
        );
        let (ledger, _) = check(&records(&observed), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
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
record t=16 s=0x10 p=3
record t=17 s=0x20 p=4
observe t=18 p=3
observe t=19 p=4
release t=20 range=addr:0x8000
unmap t=21 range=addr:0x8000
map t=22 range=addr:0x8000
entry t=23 s=0x20 arena=addr:0x6000 e=0.0.0 unit=addr:0x8000
issue t=24 s=0x20 rank=- batch=0 range=addr:0x2000 w=1 fill=0 move=0 tables=1 lease=2
record t=25 s=0x20 p=5
observe t=26 p=5
";
        let mut steps = Vec::new();
        let (ledger, _) = check(&records(text), Some(&mut steps)).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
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
issue t=3 s=0x10 rank=- batch=0 range=addr:0x1000 w=1 fill=1 move=0 lease=5
record t=4 s=0x10 p=1
observe t=5 p=1
release t=6 range=addr:0x1000
unmap t=7 range=addr:0x1000
return t=8 l=5
";
        let (ledger, _) = check(&records(text), None).unwrap();
        assert_eq!(ledger.refusals(), 1);
        assert_eq!(ledger.kept()[0].rule, "Leased");
    }

    #[test]
    fn issue_without_fill_field_is_rejected() {
        let text = "issue t=1 s=0x10 rank=- batch=0 range=page:1:0 w=1 move=0 lease=-\n";
        assert!(check(&records(text), None).is_err());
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

    /// A cross-stream wait whose waited point is never directly observed (so offline replay forgets
    /// it right after `wait`) still passes cleanly when the waiting stream's later point is observed.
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
        let (ledger, _) = check(&records(text), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));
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
            assert_eq!(
                step(&mut model, DeviceInput::ForgetPoint { point: p0 }),
                None
            );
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
            assert_eq!(
                step(&mut model, DeviceInput::ForgetPoint { point: p1 }),
                None
            );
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

    /// Granting a lease on an unmapped address must be refused (`Rule::Owner`), while explicit
    /// tracked mappings enforce double-map (`Rule::Address`) and unmap-while-leased
    /// (`Rule::Leased`) across VA reuse.
    #[test]
    fn va_reuse_requires_explicit_mapping_and_enforces_leases_and_double_map() {
        let unmapped = "\
grant t=1 l=1 range=addr:0x6000
";
        let (ledger, _) = check(&records(unmapped), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Owner");

        let clean = "\
map t=1 range=addr:0x6000
grant t=2 l=1 range=addr:0x6000
return t=3 l=1
release t=4 range=addr:0x6000
unmap t=5 range=addr:0x6000
map t=6 range=addr:0x6000
grant t=7 l=2 range=addr:0x6000
return t=8 l=2
release t=9 range=addr:0x6000
unmap t=10 range=addr:0x6000
";
        let (ledger, _) = check(&records(clean), None).unwrap();
        assert_eq!(ledger.refusals(), 0, "{}", describe(&ledger, 3));

        let double_map = "\
map t=1 range=addr:0x6000
map t=2 range=addr:0x6000
";
        let (ledger, _) = check(&records(double_map), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Address");

        let still_leased = "\
map t=1 range=addr:0x6000
grant t=2 l=1 range=addr:0x6000
release t=3 range=addr:0x6000
unmap t=4 range=addr:0x6000
";
        let (ledger, _) = check(&records(still_leased), None).unwrap();
        assert_eq!(ledger.refusals(), 1, "{}", describe(&ledger, 3));
        assert_eq!(ledger.kept()[0].rule, "Leased");
    }

    /// Offline trace replay enforces `access=ro` and `access=guard` spans (including sub-slices
    /// and in-place `remap access=...`) and emits `read_only=` / `guard=` bitstrings in `--steps`.
    #[test]
    fn offline_replay_enforces_read_only_and_guard_access_and_emits_step_headers() {
        let text = "\
map t=1 range=addr:0x10000 bytes=8192 access=ro
grant t=2 l=1 range=addr:0x11000
issue t=3 s=0x10 rank=- batch=0 range=addr:0x11000 w=0 fill=0 move=0 lease=1
issue t=4 s=0x10 rank=- batch=0 range=addr:0x11000 w=1 fill=1 move=0 lease=1
record t=5 s=0x10 p=1
observe t=6 p=1
remap t=7 range=addr:0x10000 bytes=8192 access=rw
issue t=8 s=0x10 rank=- batch=0 range=addr:0x11000 w=1 fill=1 move=0 lease=1
map t=9 range=addr:0x20000 bytes=4096 access=guard
issue t=10 s=0x10 rank=- batch=0 range=addr:0x20400 w=0 fill=0 move=0 lease=-
unmap t=11 range=addr:0x20000
map t=12 range=addr:0x20000 bytes=4096 access=rw
grant t=13 l=2 range=addr:0x20400
issue t=14 s=0x10 rank=- batch=0 range=addr:0x20400 w=1 fill=1 move=0 lease=2
";
        let mut steps = Vec::new();
        let (ledger, _) = check(&records(text), Some(&mut steps)).unwrap();
        assert_eq!(ledger.refusals(), 2, "{}", describe(&ledger, 5));
        assert_eq!(ledger.kept()[0].rule, "ReadOnly");
        assert_eq!(ledger.kept()[1].rule, "Guard");

        let steps_text = String::from_utf8(steps).unwrap();
        let header = steps_text.lines().next().unwrap();
        assert!(
            header.contains("read_only="),
            "missing read_only header: {header}"
        );
        assert!(header.contains("guard="), "missing guard header: {header}");
        assert!(
            header
                .split_whitespace()
                .find_map(|field| field.strip_prefix("read_only="))
                .is_some_and(|bits| bits.contains('1')),
            "expected at least one ReadOnly bit in header: {header}"
        );
        assert!(
            header
                .split_whitespace()
                .find_map(|field| field.strip_prefix("guard="))
                .is_some_and(|bits| bits.contains('1')),
            "expected at least one Guard bit in header: {header}"
        );
    }
}
