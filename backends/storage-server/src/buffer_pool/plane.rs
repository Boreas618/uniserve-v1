//! The buffer pool's part of a trace of the KV data plane (`tools/verification/data-plane`,
//! the architecture documentation): verification, not serving.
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

use serde_json::{Value, json};
use storage::runtime::{Medium, Request};

use super::BufferPool;
use super::log::{Held, apply};
use super::replay::{SessionNames, stated_input};
use super::trace::{CLOCK, HOLDINGS, Input, frames};

/// A block's name: its runs.
/// Projects `pool`'s snapshot into the JSON entries the data-plane model compares.
fn plane_view(pool: &BufferPool) -> BTreeMap<&'static str, BTreeMap<String, String>> {
    let snap = pool.plane_snapshot();
    let mut parts: BTreeMap<&'static str, BTreeMap<String, String>> = BTreeMap::new();

    let owners = parts.entry("owners").or_default();
    for (id, group, table) in snap.owners {
        let entries: Vec<Value> = table
            .into_iter()
            .map(|(class, pos, private, u)| json!([class, pos, if private { "p" } else { "s" }, u]))
            .collect();
        owners.insert(id, json!({ "g": group, "t": entries }).to_string());
    }

    let cache = parts.entry("cache").or_default();
    for (key, class, device, host, remote) in snap.cache {
        cache.insert(
            key,
            json!({ "c": class, "d": device, "h": host, "r": remote }).to_string(),
        );
    }

    let lends = parts.entry("lends").or_default();
    for (id, end) in snap.lends {
        lends.insert(id, end.to_string());
    }

    let imports = parts.entry("imports").or_default();
    for import in snap.imports {
        let copy_vals: Vec<Value> = import
            .copies
            .into_iter()
            .map(|copy| json!([copy.class, copy.at, copy.write, copy.reads]))
            .collect();
        let text = json!({
            "o": import.owner,
            "lender": [import.endpoint, import.session, import.lender_owner],
            "follow": import.follow,
            "trace": import.trace,
            "c": copy_vals,
        });
        imports.insert(import.id, text.to_string());
    }

    parts
}

/// Projects `pool`'s layout snapshot into the JSON object the data-plane model reads.
fn plane_layout(pool: &BufferPool) -> Value {
    let snap = pool.plane_layout_snapshot();
    let regions: Vec<Value> = snap
        .regions
        .into_iter()
        .map(|(number, name, tier, space, unit_bytes)| {
            let tier = match tier {
                Medium::Device => "device",
                Medium::Host => "host",
                Medium::Remote => "remote",
            };
            json!([number, name, tier, space, unit_bytes])
        })
        .collect();
    json!({ "sessions": snap.sessions, "groups": snap.groups, "regions": regions })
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
        Request::Grow {
            group,
            stamp,
            items,
        } => {
            let items: Vec<(String, Vec<(u8, u32)>)> = items
                .iter()
                .map(|(o, reaches)| (owner(o.0), reaches.clone()))
                .collect();
            json!({ "k": "grow", "g": group.0, "stamp": stamp, "items": items })
        }
        Request::Pin {
            owner: o,
            class,
            at,
            keys,
        } => {
            let keys: Vec<String> = keys.iter().map(|key| key.hex()).collect();
            json!({ "k": "pin", "o": owner(o.0), "c": class, "at": at, "keys": keys })
        }
        Request::Take {
            owner: o,
            session,
            lent,
            class,
            at,
            count,
        } => json!({
            "k": "take",
            "o": owner(o.0),
            "s": session,
            "l": lent.0,
            "c": class,
            "at": at,
            "n": count,
        }),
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
            follow,
            trace,
            ..
        } => json!({
            "k": "import",
            "o": owner(o.0),
            "tables": tables,
            "lender": [lender.endpoint, lender.session, lender.owner.0],
            "follow": follow,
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
    let mut held = Held::default();
    let mut names = SessionNames::default();
    let mut before: BTreeMap<&'static str, BTreeMap<String, String>> = BTreeMap::new();
    // The real-time clock the last clock record states, against the pool's clock it states.
    let mut clock: Option<(u64, u64)> = None;
    let mut replayed = 0;
    let mut write = |line: Value| writeln!(out, "{line}").map_err(|error| error.to_string());

    write(json!({ "n": 0, "input": "start", "layout": plane_layout(&pool) }))?;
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
            let real = real_time(clock, pool.now());
            write(json!({ "n": replayed, "mono": pool.now(), "real": real, "input": "report" }))?;
            continue;
        }
        let input = Input::decode(kind, body)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        let text = stated_input(&pool, &names, &input);
        apply(&mut pool, &mut held, &input)
            .map_err(|error| format!("the input at byte {at}: {error}"))?;
        names.update(&pool.open_sessions());
        replayed += 1;
        // The tasks the pool started and stopped are the Transfer Server's: the view reads the
        // copies they keep, not the transfer.
        while pool.next_completion().is_some() {}
        held.asked.clear();
        while pool.next_started().is_some() {}
        while pool.next_stopped().is_some() {}

        let now = plane_view(&pool);
        let mut line = json!({
            "n": replayed,
            "mono": pool.now(),
            // The real time of the pool's clock, by the last clock record's offset.
            "real": real_time(clock, pool.now()),
            "input": text,
        });
        if let Some(found) = fields(&input) {
            line["fields"] = found;
        }
        if matches!(input, Input::Image(_) | Input::Open(..) | Input::Close(_)) {
            line["layout"] = plane_layout(&pool);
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
