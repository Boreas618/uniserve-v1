//! Model-level state projection for [`BufferPool`] verification.
//!
//! Pure functions projecting a [`BufferPool`] and its inputs into the canonical text format
//! checked against `KvCore.tla` (`tools/verification/buffer-pool/scripts/steps.py` and
//! `agreement.sh`). Compiled only under `test` or `feature = "verification"`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::key::Key;
use crate::storage::{GroupId, Medium, OwnerId, Request, Segments, Stamps};

use super::{BlockId, BufferPool, ClientId, Copy, Deferred, Memories, QueueId, Target};

/// Snapshot of every space's held memory, segment table, and region metadata for `Grants::restart`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantsSnapshot {
    pub memory: BTreeMap<String, Vec<(u64, u64)>>,
    pub segments: BTreeMap<String, Segments>,
    pub regions: BTreeMap<String, (String, u64, u32)>,
}

impl BufferPool {
    /// Snapshots every space's held memory, segment table, and region metadata for `Grants::restart`.
    pub fn snapshot_grants(&self) -> GrantsSnapshot {
        let mut memory = BTreeMap::new();
        let mut segments = BTreeMap::new();
        for (number, name) in self.topology.spaces.iter().enumerate() {
            // A number with no name holds no space.
            if name.is_empty() {
                continue;
            }
            memory.insert(name.clone(), self.held_memory(number));
            let table = self
                .topology
                .segments
                .get(number)
                .cloned()
                .unwrap_or_default();
            segments.insert(name.clone(), table);
        }
        let mut regions = BTreeMap::new();
        for region in &self.topology.regions {
            let space = self.topology.spaces[usize::from(region.space)].clone();
            let entry = (space, region.unit_bytes, region.span().0);
            regions.insert(region.name.clone(), entry);
        }
        GrantsSnapshot {
            memory,
            segments,
            regions,
        }
    }

    /// Whether the pool holds a memory space named `name`; an empty name names none.
    pub fn holds_space(&self, name: &str) -> bool {
        !name.is_empty() && self.topology.spaces.iter().any(|held| held == name)
    }

    /// Checks every space's held memory and segment table against recorded grant responses.
    pub fn check_grants(
        &self,
        memory: &BTreeMap<String, Vec<(u64, u64)>>,
        segments: &BTreeMap<String, Segments>,
    ) -> Result<(), String> {
        for (number, name) in self.topology.spaces.iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            let held = self.held_memory(number);
            let granted = memory.get(name).map_or(&[][..], Vec::as_slice);
            if held != granted {
                return Err(format!(
                    "memory space {name}: the pool's free ranges and regions hold bytes {held:?}, the recorded responses granted {granted:?}"
                ));
            }
            let table = self
                .topology
                .segments
                .get(number)
                .map_or(&[][..], Vec::as_slice);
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
            .topology
            .quota
            .get(space)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        for region in self
            .topology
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
            for run in region.outside_slice() {
                let first = run.first();
                let count = run.count();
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
    pub fn open_sessions(&self) -> Vec<(ClientId, u64)> {
        let mut open: Vec<(ClientId, u64)> = self
            .topology
            .sessions
            .iter()
            .map(|(&c, &e)| (c, e))
            .collect();
        open.sort_unstable();
        open
    }

    /// A block's places in the design model's terms: each place as `region:unit`, its offset
    /// counted in the part bytes of the region (or arena) it lies in, `region:first-last` for a
    /// place of several units, joined by `+`. A region's places are numbered as the region
    /// numbers its units; an arena reserves none, its unit `i` at offset `i` units.
    fn block_unit_str(&self, bid: BlockId) -> String {
        let places: Vec<String> = self
            .block_stated(bid)
            .into_iter()
            .map(|place| {
                let part = self.part_bytes(place.arena as u8);
                if part == 0 || place.offset % part != 0 || place.bytes % part != 0 {
                    return format!("{}:@{}+{}", place.arena, place.offset, place.bytes);
                }
                let first = place.offset / part;
                let count = place.bytes / part;
                if count <= 1 {
                    format!("{}:{first}", place.arena)
                } else {
                    format!("{}:{first}-{}", place.arena, first + count - 1)
                }
            })
            .collect();
        places.join("+")
    }

    /// The units of arena region `region` no range of its ledger holds (a live page, bytes a page
    /// left that wait for their readers, or a move's destination), in the design model's
    /// numbering; `None` when no ledger holds the region (a region of units).
    fn arena_free_units(&self, region: u8) -> Option<Vec<u32>> {
        let lidx = self.arena_ledger(region)?;
        let part = self.part_bytes(region);
        let units = self.topology.regions.get(usize::from(region))?.units();
        let ledger = self.paging.ledgers.val_at(lidx);
        let arena = ledger
            .arenas()
            .iter()
            .find(|arena| arena.index() == u32::from(region))?;
        let held = arena.held();
        let free = (0..units)
            .filter(|&unit| {
                let start = u64::from(unit) * part;
                let end = start + part;
                !held
                    .iter()
                    .any(|range| range.offset < end && start < range.offset + range.bytes)
            })
            .collect();
        Some(free)
    }
}

/// `e<epoch>-<n>` for the n-th session of an epoch that had others.
#[derive(Clone, Default)]
pub struct SessionNames {
    names: BTreeMap<ClientId, String>,
    closed: BTreeMap<ClientId, String>,
    opened: BTreeMap<u64, u32>,
}

impl SessionNames {
    /// Names the open `(client, epoch)` sessions that have no name yet, in the
    /// order of their clients, and sets aside those of closed sessions.
    pub fn update(&mut self, open: &[(ClientId, u64)]) {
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

    /// The name of a client's session given its current open epoch (if any).
    pub fn of(&self, epoch: Option<u64>, client: ClientId) -> String {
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

/// A request as `stated_input` states it, on a queue pair of the session named `session`;
/// `of` names the session of another client, as a lender's.
pub fn stated_request(request: &Request, session: &str, of: &dyn Fn(ClientId) -> String) -> String {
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
        Request::Grow { group, items, .. } => {
            let owners: Vec<String> = items
                .iter()
                .map(|(owner, reaches)| {
                    let reached: Vec<String> = reaches
                        .iter()
                        .map(|(class, through)| format!("{class}:{through}"))
                        .collect();
                    format!("{}@{}", owned(owner), reached.join("+"))
                })
                .collect();
            format!("grow g={session}.g{} os={}", group.0, owners.join(","))
        }
        Request::Reply { question, .. } => format!("answer q={question}"),
        Request::Moved { id, ok, .. } => format!("moved m={id} ok={ok}"),
        Request::Instance => "instance".into(),
        Request::Lease { arena } => format!("lease a={arena}"),
        Request::Owners => "owners".to_owned(),
        Request::Admission { open } => format!("admission open={open}"),
        Request::Take {
            owner,
            session: from,
            lent,
            class,
            at,
            count,
        } => format!(
            "take o={} from={from}.{} class={class} ps={}",
            owned(owner),
            lent.0,
            span(*at, *count as usize)
        ),
        Request::SwapOut {
            owner,
            reservations,
        } => {
            let reserved: Vec<String> = reservations
                .iter()
                .map(|(class, number)| format!("{class}:{number}"))
                .collect();
            let reserved = if reserved.is_empty() {
                String::new()
            } else {
                format!(" reservations={}", reserved.join(","))
            };
            format!("swapout o={}{reserved}", owned(owner))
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
        Request::Seal {
            owner,
            class,
            at,
            after: stamps,
        } => format!(
            "seal o={} class={class} ps={at} after={}",
            owned(owner),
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
            follow,
            ..
        } => {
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
            let lent = if lender.endpoint.is_none() {
                format!("{}.{}", of(lender.session), lender.owner.0)
            } else {
                "-".to_owned()
            };
            if *follow {
                format!(
                    "follow o={} class={class} ps={} lender={lent}",
                    owned(owner),
                    positions.join(",")
                )
            } else {
                format!(
                    "import o={} class={class} ps={} lender={lent}",
                    owned(owner),
                    positions.join(",")
                )
            }
        }
        Request::Evict { keys: named } => format!("evict ks={}", keys(named)),
        Request::EvictHost { keys: named } => format!("evict_host ks={}", keys(named)),
        Request::List => "list".into(),
        Request::SetTarget { .. } => "set_target".into(),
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
            reservation,
        } => {
            let tier = match tier {
                Medium::Device => "device",
                Medium::Host => "host",
                Medium::Remote => "remote",
            };
            let reserved =
                reservation.map_or(String::new(), |number| format!(" reservation={number}"));
            format!(
                "store g={session}.g{} ks={} tier={tier}{reserved}",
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
    /// What a state in the model's terms leaves out and the model has no terms for.
    pub fn replay_classes(&self, names: &SessionNames) -> String {
        let entry_has_open_copy = |entry: &super::Entry| -> bool {
            entry.remote
                || entry
                    .device
                    .iter()
                    .any(|&(bid, _)| !self.block_in_closed_region(bid))
                || entry
                    .host
                    .is_some_and(|(bid, ..)| !self.block_in_closed_region(bid))
        };
        let classes: BTreeMap<String, u8> = self
            .store
            .cache
            .iter()
            .filter(|(_, entry)| entry.class != 0 && entry_has_open_copy(entry))
            .map(|(key, entry)| (key.hex(), entry.class))
            .collect();
        let mut lines: Vec<String> = classes
            .into_iter()
            .map(|(key, class)| format!("# class {key} {class}"))
            .collect();
        let mut copies: Vec<String> = self
            .store
            .cache
            .iter()
            .filter_map(|(key, entry)| {
                let open_devices = entry
                    .device
                    .iter()
                    .filter(|&&(bid, _)| !self.block_in_closed_region(bid))
                    .count();
                (open_devices > 1).then(|| format!("# device {} {open_devices}", key.hex()))
            })
            .collect();
        copies.sort_unstable();
        lines.extend(copies);
        let mut held = Vec::new();
        for ((client, number), owner) in self.workload.owners.iter() {
            if !self.has_session(*client) {
                continue;
            }
            for (class, table) in owner.tables.iter().enumerate().skip(1) {
                let units: Vec<String> = table
                    .iter()
                    .flat_map(|(_, entry)| self.block_stated(entry.block_id()))
                    .map(|place| format!("{}:{}+{}", place.arena, place.offset, place.bytes))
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

    /// The layout of the pool's sessions in the terms of [`Self::replay_stated`].
    pub fn replay_layout(&self, names: &SessionNames) -> String {
        if self.topology.sessions.is_empty() {
            return "layout none\n".into();
        }
        let mut text = String::new();
        let groups: BTreeMap<(u64, ClientId, u8), _> = self
            .workload
            .groups
            .iter()
            .filter_map(|((client, group), found)| {
                let epoch = self.epoch(*client)?;
                Some(((epoch, *client, group.0), found))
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
            .topology
            .sessions
            .iter()
            .map(|(&client, &epoch)| (epoch, client))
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
            .topology
            .classes
            .iter()
            .flat_map(|(_, (classes, _))| {
                classes
                    .iter()
                    .filter_map(|class| class.host.map(|(region, _)| region))
            })
            .collect();
        for region in &hosts {
            let _ = writeln!(text, "layout host {region}");
        }
        for region in named.iter().chain(&hosts) {
            if let Some(found) = self.topology.regions.get(usize::from(*region)) {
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
    pub fn replay_stated(
        &self,
        names: &SessionNames,
        owners: &[(QueueId, OwnerId)],
        copies: u32,
    ) -> String {
        let unit = |bid: BlockId| self.block_unit_str(bid);
        let units = |blocks: BTreeSet<String>| blocks.into_iter().collect::<Vec<_>>().join(" ");
        let bits = |memories: Memories| {
            let named: Vec<String> = memories.iter().map(|memory| format!("m{memory}")).collect();
            named.join(",")
        };
        let mut lines = vec![format!("ncopy {copies}")];

        let group_name = |client: ClientId, group: GroupId| {
            format!("{}.g{}", names.of(self.epoch(client), client), group.0)
        };
        let owner_name = |client: ClientId, owner: OwnerId| {
            format!("{}.{}", names.of(self.epoch(client), client), owner.0)
        };
        let completed: BTreeMap<String, u64> = self
            .workload
            .groups
            .iter()
            .filter(|((client, _), _)| self.has_session(*client))
            .map(|((client, group), found)| (group_name(*client, *group), found.completed))
            .collect();
        lines.push(
            completed
                .iter()
                .fold("completed".to_owned(), |line, (group, at)| {
                    format!("{line} {group}={at}")
                }),
        );

        let trial = |epoch: u64| match self.trial_state(epoch) {
            Some(true) => "yes",
            Some(false) => "no",
            None => "rolled",
        };
        for (&client, &epoch) in self.topology.sessions.iter() {
            let name = names.of(self.epoch(client), client);
            lines.push(format!("epoch {name} open trial={}", trial(epoch)));
        }
        let mut closed: BTreeSet<u64> = self
            .topology
            .trial
            .iter()
            .filter(|(_, is_trial)| **is_trial)
            .map(|(&epoch, _)| epoch)
            .collect();
        for (_, entry) in self.store.cache.iter() {
            for &(bid, maker) in &entry.device {
                if !self.block_in_closed_region(bid)
                    && let Some(ep) = maker
                {
                    closed.insert(ep);
                }
            }
            if let Some((bid, Some(ep), _)) = entry.host
                && !self.block_in_closed_region(bid)
            {
                closed.insert(ep);
            }
        }
        for epoch in closed {
            if !self.topology.sessions.iter().any(|(_, &of)| of == epoch) {
                lines.push(format!("epoch e{epoch} closed trial={}", trial(epoch)));
            }
        }

        let mut free = Vec::new();
        for (id, region) in self.topology.regions.iter().enumerate() {
            if region.is_closed() {
                continue;
            }
            // An arena's units are free where its ledger holds no range; a unit region's are its
            // free runs.
            let mut runs: Vec<(u32, u32)> = match self.arena_free_units(id as u8) {
                Some(units) => units.into_iter().map(|unit| (unit, unit)).collect(),
                None => region
                    .free_slice()
                    .iter()
                    .filter(|run| run.count() > 0)
                    .map(|run| (run.first(), run.first() + run.count() - 1))
                    .collect(),
            };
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

        let mut stated_owners = BTreeMap::new();
        for (queue, number) in owners {
            if !self.has_session(queue.0) || self.workload.owners_find(queue.0, *number).is_some() {
                continue;
            }
            let taken = self
                .workload
                .numbers
                .get(queue)
                .map_or(0, |numbers| numbers.0);
            let is = if number.0 <= taken { "gone" } else { "new" };
            let name = owner_name(queue.0, *number);
            stated_owners.insert(name.clone(), format!("owner {name} {is}"));
        }
        for ((client, number), owner) in self.workload.owners.iter() {
            if !self.has_session(*client) {
                continue;
            }
            let name = owner_name(*client, *number);
            let mut line = format!(
                "owner {name} live {} slot={}",
                group_name(*client, owner.group),
                unit(owner.slot)
            );
            // A position whose block a swap moved to host memory is the lend's, stated on its
            // `lent` line: the design model's tables name device blocks alone.
            for &(position, held) in owner.tables.first().into_iter().flatten() {
                if self.lies_on_host(held.block_id()) {
                    continue;
                }
                let kind = if held.is_private() {
                    "private"
                } else {
                    "shared"
                };
                let _ = write!(line, " p{position}={kind}:{}", unit(held.block_id()));
            }
            stated_owners.insert(name, line);
        }
        lines.extend(stated_owners.into_values());

        let mut valid = BTreeMap::new();
        let mut note = |bid: BlockId| {
            let held_in = self.store.valid(bid).memories().unwrap_or(Memories::NONE);
            let memories: Vec<String> = held_in.iter().map(|memory| format!("m{memory}")).collect();
            valid.insert(unit(bid), memories.join(" "));
        };
        for (_, owner) in self.workload.owners.iter() {
            for &(_, held) in owner.tables.first().into_iter().flatten() {
                note(held.block_id());
            }
        }
        for (_, group) in self.workload.groups.iter() {
            for (_, work) in &group.deferred {
                if let Deferred::Commit { block, .. } | Deferred::Seal { block, .. } = work {
                    note(*block);
                }
            }
        }
        for (key, entry) in self.store.cache.iter() {
            let mut open_device: Option<(BlockId, Option<u64>)> = None;
            for &(bid, maker) in &entry.device {
                if !self.block_in_closed_region(bid) {
                    note(bid);
                    if open_device.is_none() {
                        open_device = Some((bid, maker));
                    }
                }
            }
            let open_host = entry
                .host
                .filter(|&(bid, ..)| !self.block_in_closed_region(bid));
            if let Some((bid, _, _)) = open_host {
                note(bid);
            }
            if open_device.is_none() && open_host.is_none() && !entry.remote {
                continue;
            }
            let device = open_device.map_or("-".to_owned(), |(bid, _)| unit(bid));
            let host = open_host.map_or("-".to_owned(), |(bid, ..)| unit(bid));
            let maker =
                |maker: Option<u64>| maker.map_or("-".to_owned(), |epoch| format!("e{epoch}"));
            let made = open_device.map_or("-".to_owned(), |(_, of)| maker(of));
            let host_made = open_host.map_or("-".to_owned(), |(_, of, _)| maker(of));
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
                Target::Swap { owner, at, .. } => (
                    "swap",
                    owner_name(client, owner),
                    at.to_string(),
                    copy.memory,
                ),
                Target::Entry { .. }
                    if copy
                        .reads
                        .first()
                        .is_some_and(|&bid| self.store.class(bid).is_none()) =>
                {
                    let read0 = copy.reads[0];
                    let owner = self
                        .workload
                        .owners
                        .iter()
                        .find(|(_, owner)| owner.slot == read0);
                    let owner =
                        owner.map_or("-".to_owned(), |((of, owner), _)| owner_name(*of, *owner));
                    ("save", owner, "-".to_owned(), Memories::NONE)
                }
                _ => ("store", "-".to_owned(), "-".to_owned(), Memories::NONE),
            };
            let memory = memory
                .iter()
                .next()
                .map_or("-".to_owned(), |memory| format!("m{memory}"));
            let parts = if matches!(kind, "store" | "save") {
                bits(copy.memory)
            } else {
                String::new()
            };
            format!(
                "kind={kind} o={owner} p={position} read={} write={} fill={} mem={memory} k={key} parts={parts} s={}",
                unit(copy.reads[0]),
                unit(copy.write),
                u8::from(copy.fill),
                names.of(self.epoch(client), client)
            )
        };

        let pending = |client: ClientId, at: (GroupId, u64), rest: &Stamps| {
            let completed = |group: GroupId| self.group_completed(client, group).unwrap_or(0);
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

        for ((client, group), found) in self.workload.groups.iter() {
            for (stamp, work) in &found.deferred {
                let at = (*group, *stamp);
                match work {
                    Deferred::Release { blocks } => {
                        let held: BTreeSet<String> = blocks.iter().copied().map(&unit).collect();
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
                        unit(*block),
                        key.hex(),
                        pending(*client, at, rest)
                    )),
                    Deferred::Seal {
                        owner,
                        at: position,
                        block,
                        rest,
                        ..
                    } => lines.push(format!(
                        "seal o={} p={position} u={} after={}",
                        owner_name(*client, *owner),
                        unit(*block),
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
                            .workload
                            .copies_find((*queue, *copy))
                            .map_or(&[][..], |idx| self.workload.copies.val_at(idx).as_slice());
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
                        unit(*block),
                        pending(*client, at, rest)
                    )),
                }
            }
        }

        for (&(client, owner), _) in self.handoffs.lends.iter() {
            if !self.has_session(client) {
                continue;
            }
            let Some(oidx) = self.workload.owners_find(client, owner) else {
                continue;
            };
            // The lend holds the host blocks a swap gave its positions (`Request::SwapOut`),
            // which the design model states by place, as an import task's writes.
            let mut line = format!("lent o={}", owner_name(client, owner));
            for (class, table) in self.workload.owners.val_at(oidx).tables.iter().enumerate() {
                for &(position, held) in table.iter() {
                    if !self.lies_on_host(held.block_id()) {
                        continue;
                    }
                    let place = if class == 0 {
                        format!("p{position}")
                    } else {
                        format!("c{class}p{position}")
                    };
                    let _ = write!(line, " {place}={}", unit(held.block_id()));
                }
            }
            lines.push(line);
        }
        for (&(peer, client, owner), blocks) in self.handoffs.borrows.iter() {
            // A lend transferred to its importing session: the borrow names that session, and
            // each block by its position in the lender's tables, as an import task's line does.
            let transfer = self
                .handoffs
                .transfers
                .iter()
                .find(|(lender, _)| *lender == (client, owner))
                .map(|(_, transfer)| transfer);
            if peer < super::lends::REVOKING
                && peer & super::lends::TRANSFERRED != 0
                && let Some(transfer) = transfer
            {
                let to = transfer.to;
                let mut line = format!(
                    "borrow o={} s={}",
                    owner_name(client, owner),
                    names.of(self.epoch(to), to)
                );
                for (&(class, at, _), &block) in transfer.positions.iter().zip(blocks.iter()) {
                    let place = if class == 0 {
                        format!("p{at}")
                    } else {
                        format!("c{class}p{at}")
                    };
                    let _ = write!(line, " {place}={}", unit(block));
                }
                lines.push(line);
                continue;
            }
            let held: BTreeSet<String> = blocks.iter().copied().map(&unit).collect();
            lines.push(
                format!("borrow o={} {}", owner_name(client, owner), units(held))
                    .trim_end()
                    .to_owned(),
            );
        }

        for (&task, copies) in self.workload.copies.iter() {
            let expired = u8::from(self.workload.responses_find(task).is_none());
            if let Some(iidx) = self.handoffs.imports_find(task) {
                let importing = self.handoffs.imports.val_at(iidx);
                let mut line = format!("task import o={}", owner_name(task.0.0, importing.owner));
                let mut reads = BTreeSet::new();
                for copy in copies {
                    if let Target::Import { class, at, .. } = copy.to {
                        let place = if class == 0 {
                            format!("p{at}")
                        } else {
                            format!("c{class}p{at}")
                        };
                        let _ = write!(line, " {place}={}", unit(copy.write));
                    }
                    reads.extend(copy.reads.iter().copied().map(&unit));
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
                // An import whose executor was lost: answered `Failed` and its importing record
                // gone, its copies keep what they read and write until its end (R9).
                Some(Target::Import { .. }) => {
                    let reads: BTreeSet<String> = copies
                        .iter()
                        .flat_map(|copy| copy.reads.iter().copied().map(&unit))
                        .collect();
                    let writes: BTreeSet<String> =
                        copies.iter().map(|copy| unit(copy.write)).collect();
                    let joined = |set: BTreeSet<String>| {
                        if set.is_empty() {
                            "-".to_owned()
                        } else {
                            set.into_iter().collect::<Vec<_>>().join(",")
                        }
                    };
                    lines.push(format!(
                        "task lost reads={} writes={} s={}",
                        joined(reads),
                        joined(writes),
                        names.of(self.epoch(task.0.0), task.0.0)
                    ));
                }
                Some(Target::Memory {
                    owner, at, group, ..
                }) => lines.push(format!(
                    "task replicate o={} p={at} to={} u={}",
                    owner_name(task.0.0, *owner),
                    group_name(task.0.0, *group),
                    unit(copies[0].write)
                )),
                Some(Target::Entry { remote, .. }) if copies[0].deadline.is_some() => {
                    let kind = if *remote { "put" } else { "prefetch" };
                    for copy in copies {
                        if let Target::Entry { key, .. } = &copy.to {
                            let asked = if *remote {
                                "-".to_owned()
                            } else {
                                names.of(self.epoch(task.0.0), task.0.0)
                            };
                            lines.push(format!(
                                "task {kind} h={} expired={expired} k={} parts={} s={asked}",
                                unit(copy.write),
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
        lines.sort_unstable();
        lines.dedup();
        lines.join("\n")
    }
}

pub fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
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

/// Owner table entry in a [`PlaneSnapshot`]: `(class, position, is_private, unit)`.
pub type PlaneOwnerEntry = (usize, u32, bool, String);

/// Owner record in a [`PlaneSnapshot`]: `(owner_name, group_id, entries)`.
pub type PlaneOwner = (String, u8, Vec<PlaneOwnerEntry>);

/// Cache record in a [`PlaneSnapshot`]: `(key_hex, class, device_units, host_unit, remote)`.
pub type PlaneCacheEntry = (String, u8, Vec<String>, Option<String>, bool);

/// Import copy record in a [`PlaneSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneImportCopy {
    pub class: u8,
    pub at: u32,
    pub write: String,
    pub reads: Vec<String>,
}

/// In-flight import record in a [`PlaneSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneImport {
    pub id: String,
    pub owner: String,
    pub endpoint: Option<String>,
    pub session: u32,
    pub lender_owner: u64,
    pub follow: bool,
    pub trace: Option<u64>,
    pub copies: Vec<PlaneImportCopy>,
}

/// Snapshot of a [`BufferPool`] for data-plane verification (`plane.rs`), without external crates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneSnapshot {
    pub owners: Vec<PlaneOwner>,
    pub cache: Vec<PlaneCacheEntry>,
    pub lends: Vec<(String, u64)>,
    pub imports: Vec<PlaneImport>,
}

/// Layout snapshot of a [`BufferPool`] for data-plane verification (`plane.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    pub sessions: BTreeMap<String, u64>,
    pub groups: BTreeMap<String, String>,
    pub regions: Vec<(usize, String, Medium, Option<String>, u64)>,
}

impl BufferPool {
    /// Whether `client` currently has an open session.
    pub fn has_session(&self, client: ClientId) -> bool {
        self.topology.sessions_find(client).is_some()
    }

    /// The `completed` word last read for `group` of `client`, if open.
    pub fn group_completed(&self, client: ClientId, group: GroupId) -> Option<u64> {
        self.workload
            .groups_find(client, group)
            .map(|idx| self.workload.groups.val_at(idx).completed)
    }

    /// Forces `completed` for `group` of `client` (used to forge an illegal transition).
    ///
    /// # Errors
    ///
    /// Returns an error if `(client, group)` is not currently open.
    pub fn set_group_completed(
        &mut self,
        client: ClientId,
        group: GroupId,
        value: u64,
    ) -> Result<(), String> {
        match self.workload.groups_find(client, group) {
            Some(idx) => {
                self.workload.groups.val_mut(idx).completed = value;
                Ok(())
            }
            None => Err("the forged transition's group is not open".to_owned()),
        }
    }

    /// Current units in `region`.
    pub fn region_units(&self, region: u8) -> u32 {
        self.topology.regions[usize::from(region)].units()
    }

    /// Whether `epoch` is currently on trial (`Some(true)`), committed (`Some(false)`), or absent.
    pub fn trial_state(&self, epoch: u64) -> Option<bool> {
        self.topology
            .trial_find(epoch)
            .map(|idx| *self.topology.trial.val_at(idx))
    }

    /// Whether `task` is an active import task.
    pub fn has_import(&self, task: &((u32, u16), crate::storage::RequestId)) -> bool {
        self.handoffs.imports_find(*task).is_some()
    }

    /// Whether `task` is an import whose executor was lost: answered, it holds its copies until
    /// its end.
    pub fn lost_import(&self, task: &((u32, u16), crate::storage::RequestId)) -> bool {
        self.handoffs.imports_find(*task).is_none()
            && self.workload.copies_find(*task).is_some_and(|idx| {
                matches!(
                    self.workload
                        .copies
                        .val_at(idx)
                        .first()
                        .map(|copy| &copy.to),
                    Some(Target::Import { .. })
                )
            })
    }

    /// Copies in flight by the request that started each: worker copies (`tasks == false`) or
    /// tasks (`tasks == true`, including empty imports).
    pub fn in_flight(&self, tasks: bool) -> Vec<((u32, u16), crate::storage::RequestId)> {
        let of_kind = |id: &((u32, u16), crate::storage::RequestId), copies: &Vec<Copy>| {
            let import = self.handoffs.imports_find(*id).is_some();
            if tasks {
                import || copies.first().is_some_and(|copy| copy.deadline.is_some())
            } else {
                !import && copies.first().is_some_and(|copy| copy.deadline.is_none())
            }
        };
        let mut found: Vec<_> = self
            .workload
            .copies
            .iter()
            .filter(|(id, copies)| of_kind(id, copies))
            .map(|(id, _)| *id)
            .collect();
        found.sort_unstable();
        found
    }

    /// Whether a prefetch or a put is in flight.
    pub fn has_tier_task(&self) -> bool {
        let tier = |copies: &Vec<Copy>| {
            matches!(
                copies.first(),
                Some(Copy {
                    to: Target::Entry { .. },
                    deadline: Some(_),
                    ..
                })
            )
        };
        self.workload.copies.iter().any(|(_, copies)| tier(copies))
    }

    /// Appends each region's returned-row order to `identity`.
    pub fn append_returned_rows(&self, identity: &mut String) {
        for (id, region) in self.topology.regions.iter().enumerate() {
            let _ = write!(identity, "\n# rows {id} {:?}", region.returned());
        }
    }

    /// Numbers a memory name into `self.topology.memories` for small-configuration verification setup.
    pub fn number_memory_for_verification(
        &mut self,
        memory: (String, Option<u32>),
        reserved: &mut Memories,
    ) -> u8 {
        self.number_memory(memory, reserved)
    }

    /// Runs `settle` directly (used by forged-transition verification).
    pub fn settle_for_verification(&mut self) {
        self.settle();
    }

    /// Returns a pure-Rust snapshot of owners, cache, lends, and imports for data-plane checking.
    pub fn plane_snapshot(&self) -> PlaneSnapshot {
        let mut owners = Vec::new();
        for ((client, number), owner) in self.workload.owners.iter() {
            let mut table = Vec::new();
            for (class, held) in owner.tables.iter().enumerate() {
                for &(position, entry) in held {
                    table.push((
                        class,
                        position,
                        entry.is_private(),
                        self.block_unit_str(entry.block_id()),
                    ));
                }
            }
            owners.push((format!("{client}.{}", number.0), owner.group.0, table));
        }
        let mut cache = Vec::new();
        for (key, entry) in self.store.cache.iter() {
            let device: Vec<String> = entry
                .device
                .iter()
                .map(|&(bid, _)| self.block_unit_str(bid))
                .collect();
            let host = entry.host.map(|(bid, ..)| self.block_unit_str(bid));
            cache.push((key.hex(), entry.class, device, host, entry.remote));
        }
        let lends = self
            .handoffs
            .lends
            .iter()
            .map(|(&(client, owner), &(end, _))| (format!("{client}.{}", owner.0), end))
            .collect();
        let mut imports = Vec::new();
        for (&(queue, request), importing) in self.handoffs.imports.iter() {
            let copies = self
                .workload
                .copies_find((queue, request))
                .into_iter()
                .flat_map(|idx| self.workload.copies.val_at(idx).iter())
                .filter_map(|copy| match copy.to {
                    Target::Import { class, at, .. } => {
                        let reads: Vec<String> = copy
                            .reads
                            .iter()
                            .map(|&bid| self.block_unit_str(bid))
                            .collect();
                        Some(PlaneImportCopy {
                            class,
                            at,
                            write: self.block_unit_str(copy.write),
                            reads,
                        })
                    }
                    _ => None,
                })
                .collect();
            imports.push(PlaneImport {
                id: format!("{}.{}.{}", queue.0, queue.1, request.0),
                owner: format!("{}.{}", queue.0, importing.owner.0),
                endpoint: importing.lender.endpoint.clone(),
                session: importing.lender.session,
                lender_owner: importing.lender.owner.0,
                follow: importing.follow,
                trace: self.handoffs.traces_get((queue, request)),
                copies,
            });
        }
        PlaneSnapshot {
            owners,
            cache,
            lends,
            imports,
        }
    }

    /// Returns a pure-Rust layout snapshot of sessions, groups, and regions for data-plane checking.
    pub fn plane_layout_snapshot(&self) -> PlaneLayout {
        let sessions = self
            .topology
            .sessions
            .iter()
            .map(|(&client, &epoch)| (client.to_string(), epoch))
            .collect();
        let groups = self
            .workload
            .groups
            .iter()
            .map(|((client, group), found)| {
                let memory = self
                    .topology
                    .memories
                    .get(usize::from(found.memory))
                    .map_or_else(String::new, |(name, _)| name.clone());
                (format!("{client}.{}", group.0), memory)
            })
            .collect();
        let regions = self
            .topology
            .regions
            .iter()
            .enumerate()
            .map(|(number, region)| {
                let space = self.topology.spaces.get(usize::from(region.space)).cloned();
                (
                    number,
                    region.name.clone(),
                    region.tier,
                    space,
                    region.unit_bytes,
                )
            })
            .collect();
        PlaneLayout {
            sessions,
            groups,
            regions,
        }
    }
}
