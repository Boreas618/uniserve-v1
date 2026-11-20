//! The buffer pool's part of a trace of the KV data plane (`tools/verification/data-plane`,
//! `specs/kv-data-plane.md` §6): verification, not serving.
//!
//! [`observe`] replays a buffer pool's trace ([`super::trace`]) on a new pool, as
//! [`super::replay::replay`] does, and writes after every input one JSON line of what the data
//! plane's model reads of the pool, as changes since the line before: the owners (each with its
//! group and its table of every class: a position's block, private or shared), the cache (each
//! key with its device blocks, its host block and whether the remote store holds it), the lent
//! owners with the ends of their leases, and the imports in flight (each with its owner, its
//! lender, whether it pushes, its request's trace id and its copies). Each line carries the
//! input as the model's steps name it ([`stated_input`]), the fields of the requests the data
//! plane reads, the pool's monotonic clock and the real-time clock the trace's clock records
//! state beside it, so that the traces of several hosts are placed on one time line.
//! `tools/verification/data-plane/scripts/trace.py` composes the lines of every host into the
//! states of the model and checks every transition as a step of it.
//!
//! A block is named by its runs (`<region>:<first unit>`, runs joined by `+`), an owner by its
//! session's client and its number (`<client>.<owner>`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use serde_json::{Value, json};
use storage::runtime::{Request, Tier};

use super::replay::{SessionNames, apply, frames, stated_input};
use super::trace::{CLOCK, HOLDINGS, Input};
use super::{Block, BufferPool, Held, Target};

/// A block's name: its runs.
fn unit(block: &Rc<Block>) -> String {
    let runs: Vec<String> = block
        .stated()
        .into_iter()
        .map(|run| format!("{}:{}", run.0, run.1))
        .collect();
    runs.join("+")
}

impl BufferPool {
    /// What the data plane's model reads of this pool, by part and by entry, each entry as its
    /// JSON text: equal texts are an unchanged entry.
    fn plane_view(&self) -> BTreeMap<&'static str, BTreeMap<String, String>> {
        let mut parts: BTreeMap<&'static str, BTreeMap<String, String>> = BTreeMap::new();

        let owners = parts.entry("owners").or_default();
        for ((client, number), owner) in &self.owners {
            let mut table = Vec::new();
            for (class, held) in owner.tables.iter().enumerate() {
                for (position, entry) in held {
                    let kind = if matches!(entry, Held::Private(_)) {
                        "p"
                    } else {
                        "s"
                    };
                    table.push(json!([class, position, kind, unit(entry.block())]));
                }
            }
            let text = json!({ "g": owner.group.0, "t": table }).to_string();
            owners.insert(format!("{client}.{}", number.0), text);
        }

        let cache = parts.entry("cache").or_default();
        for (key, entry) in &self.cache {
            let device: Vec<String> = entry.device.iter().map(|(block, _)| unit(block)).collect();
            let host = entry.host.as_ref().map(|(block, ..)| unit(block));
            let text = json!({ "c": entry.class, "d": device, "h": host, "r": entry.remote });
            cache.insert(key.hex(), text.to_string());
        }

        let lends = parts.entry("lends").or_default();
        for ((client, owner), end) in &self.lends {
            lends.insert(format!("{client}.{}", owner.0), end.to_string());
        }

        let imports = parts.entry("imports").or_default();
        for ((queue, request), importing) in &self.imports {
            let copies: Vec<Value> = self
                .copies
                .get(&(*queue, *request))
                .into_iter()
                .flatten()
                .filter_map(|copy| match copy.to {
                    Target::Import { class, at, .. } => {
                        let reads: Vec<String> = copy.reads.iter().map(unit).collect();
                        Some(json!([class, at, unit(&copy.write), reads]))
                    }
                    _ => None,
                })
                .collect();
            let lender = &importing.lender;
            let text = json!({
                "o": format!("{}.{}", queue.0, importing.owner.0),
                "lender": [lender.endpoint, lender.session, lender.owner.0],
                "push": importing.push,
                "trace": self.traces.get(&(*queue, *request)),
                "c": copies,
            });
            imports.insert(
                format!("{}.{}.{}", queue.0, queue.1, request.0),
                text.to_string(),
            );
        }
        parts
    }

    /// The pool's sessions and regions as the model's constants name them: each session's engine
    /// epoch and its groups' device memories, and each region's name, tier and memory space.
    fn plane_layout(&self) -> Value {
        let sessions: BTreeMap<String, u64> = self
            .sessions
            .iter()
            .map(|(client, epoch)| (client.to_string(), *epoch))
            .collect();
        let groups: BTreeMap<String, String> = self
            .groups
            .iter()
            .map(|((client, group), found)| {
                let memory = self
                    .memories
                    .get(usize::from(found.memory))
                    .map_or_else(String::new, |(name, _)| name.clone());
                (format!("{client}.{}", group.0), memory)
            })
            .collect();
        let regions: Vec<Value> = self
            .regions
            .iter()
            .enumerate()
            .map(|(number, region)| {
                let tier = match region.tier {
                    Tier::Device => "device",
                    Tier::Host => "host",
                    Tier::Remote => "remote",
                };
                let space = self.spaces.get(usize::from(region.space)).cloned();
                json!([number, region.name, tier, space, region.unit_bytes])
            })
            .collect();
        json!({ "sessions": sessions, "groups": groups, "regions": regions })
    }
}

/// The fields of an input's request that the data plane's model reads: an owner's attach, its
/// allocations, pins, commits, releases, detach and lend, and an import with its lender, its
/// tables, whether it pushes and its request's trace id. `None` for any other input.
fn fields(input: &Input) -> Option<Value> {
    let Input::Request(queue, record) = input else {
        return None;
    };
    let (id, request) = Request::decode(record).ok()?;
    let owner = |number: u64| format!("{}.{number}", queue.0);
    let value = match request {
        Request::Attach { owner: o, group } => {
            json!({ "k": "attach", "o": owner(o.0), "g": group.0 })
        }
        Request::Detach { owner: o, .. } => json!({ "k": "detach", "o": owner(o.0) }),
        Request::Lend {
            owner: o, lease, ..
        } => {
            json!({ "k": "lend", "o": owner(o.0), "lease": lease })
        }
        Request::Allocate {
            owner: o,
            class,
            at,
            count,
            ..
        } => json!({ "k": "allocate", "o": owner(o.0), "c": class, "at": at, "n": count }),
        Request::Pin {
            owner: o,
            class,
            at,
            keys,
        } => {
            let keys: Vec<String> = keys.iter().map(|key| key.hex()).collect();
            json!({ "k": "pin", "o": owner(o.0), "c": class, "at": at, "keys": keys })
        }
        Request::Commit {
            owner: o,
            class,
            at,
            key,
            ..
        } => json!({ "k": "commit", "o": owner(o.0), "c": class, "at": at, "key": key.hex() }),
        Request::Release {
            owner: o,
            class,
            at,
            count,
            ..
        } => json!({ "k": "release", "o": owner(o.0), "c": class, "at": at, "n": count }),
        Request::Import {
            owner: o,
            tables,
            lender,
            push,
            trace,
            ..
        } => json!({
            "k": "import",
            "o": owner(o.0),
            "tables": tables,
            "lender": [lender.endpoint, lender.session, lender.owner.0],
            "push": push,
            "trace": trace,
        }),
        _ => return None,
    };
    let mut value = value;
    value["q"] = json!([queue.0, queue.1, id.0]);
    Some(value)
}

/// The real time of the pool's clock `now`, by the offset of the last clock record: none for a
/// pool never told the time (a new pool's image, whose clock is 0).
fn real_time(clock: Option<(u64, u64)>, now: u64) -> Option<u64> {
    let (mono, real) = clock.filter(|_| now > 0)?;
    Some(real.saturating_add(now).saturating_sub(mono))
}

/// Replays the trace whose inputs are in the file `inputs` on a new buffer pool and writes, after
/// its first state and after every input, one JSON line of the pool's view as it changed
/// (`{"n", "mono", "real", "input", "fields", "layout", "owners", "cache", "lends", "imports"}`;
/// an entry that left a part is `null`). Returns the inputs replayed.
///
/// # Errors
///
/// A trace that cannot be read, or an output that cannot be written.
pub fn observe(inputs: &Path, out: &mut dyn Write) -> Result<u64, String> {
    let bytes = std::fs::read(inputs).map_err(|error| format!("{}: {error}", inputs.display()))?;
    let mut pool = BufferPool::new((0, 0));
    let mut names = SessionNames::default();
    let mut before: BTreeMap<&'static str, BTreeMap<String, String>> = BTreeMap::new();
    // The real-time clock the last clock record states, against the pool's clock it states.
    let mut clock: Option<(u64, u64)> = None;
    let mut replayed = 0;
    let mut write = |line: Value| writeln!(out, "{line}").map_err(|error| error.to_string());

    write(json!({ "n": 0, "input": "start", "layout": pool.plane_layout() }))?;
    for (at, kind, body) in frames(&bytes)? {
        if kind == CLOCK {
            let mono = body
                .get(..8)
                .and_then(|field| field.try_into().ok())
                .map(u64::from_le_bytes);
            let real = body
                .get(8..16)
                .and_then(|field| field.try_into().ok())
                .map(u64::from_le_bytes);
            // A pool's clock of 0 is one never told the time, which pairs with no real time.
            clock = mono.zip(real).filter(|(mono, _)| *mono > 0).or(clock);
            continue;
        }
        if kind == HOLDINGS {
            // The node's report to the cluster directory reads the pool as it stands here.
            let real = real_time(clock, pool.now);
            write(json!({ "n": replayed, "mono": pool.now, "real": real, "input": "report" }))?;
            continue;
        }
        let input = Input::decode(kind, body)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        let text = stated_input(&pool, &names, &input);
        apply(&mut pool, &input).map_err(|error| format!("the input at byte {at}: {error}"))?;
        names.update(&pool.open_sessions());
        replayed += 1;
        // The tasks the pool started and stopped are the Transfer Server's: the view reads the
        // copies they keep, not the transfer.
        while pool.next_completion().is_some() {}
        while pool.next_started().is_some() {}
        while pool.next_stopped().is_some() {}

        let now = pool.plane_view();
        let mut line = json!({
            "n": replayed,
            "mono": pool.now,
            // The real time of the pool's clock, by the last clock record's offset.
            "real": real_time(clock, pool.now),
            "input": text,
        });
        if let Some(found) = fields(&input) {
            line["fields"] = found;
        }
        if matches!(input, Input::Image(_) | Input::Open(..) | Input::Close(_)) {
            line["layout"] = pool.plane_layout();
        }
        for (part, entries) in &now {
            let old = before.get(part);
            let mut changed = serde_json::Map::new();
            for (name, text) in entries {
                if old.and_then(|old| old.get(name)) != Some(text) {
                    let value: Value =
                        serde_json::from_str(text).map_err(|error| error.to_string())?;
                    changed.insert(name.clone(), value);
                }
            }
            for name in old.into_iter().flat_map(BTreeMap::keys) {
                if !entries.contains_key(name) {
                    changed.insert(name.clone(), Value::Null);
                }
            }
            if !changed.is_empty() {
                line[*part] = Value::Object(changed);
            }
        }
        before = now;
        write(line)?;
    }
    Ok(replayed)
}
