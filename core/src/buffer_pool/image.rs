//! The pool's whole state as a pure value image: what a restart in place hands to
//! its successor, and what the enumeration of request sequences branches a state from.
//!
//! Converts between [`BufferPool`] and plain data structures with zero mandatory external
//! dependencies (optional `serde` derives activate only when the `serde` feature is enabled
//! outside Verus verification).
//!
//! An image is in the newest format of the build that wrote it ([`FORMATS`]).

use std::collections::{BTreeMap, HashMap};

use crate::key::Key;
use crate::storage::{
    Class, Completion, GroupId, Lender, Medium, OwnerId, RequestId, Segment, TransportCode,
};

use super::lends::Import;
use super::region::{Region, Run};
use super::{
    Block, BlockId, BufferPool, ClientId, Copy, Deadline, Deferred, Encoding, Entry, Group, Held,
    Memories, Owner, QueueId, Target, Validity,
};

/// The formats of the images this build reads, of which it writes the newest.
pub const FORMATS: crate::storage::Versions = crate::storage::Versions::one(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageKey(pub [u8; 32]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageGroupId(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageTransportCode(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageMedium {
    Device,
    Host,
    Remote,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageClass {
    pub units: u32,
    pub host: Option<(u8, u32)>,
    pub tensors: [u8; 32],
    pub encoding: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageSegment {
    pub epoch: u64,
    pub ordinal: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageLender {
    pub endpoint: Option<String>,
    pub session: u32,
    pub owner: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageRun {
    pub region: u8,
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageRegion {
    pub id: u8,
    pub name: String,
    pub tier: ImageMedium,
    pub space: u8,
    pub unit_bytes: u64,
    pub part_bytes: u64,
    pub memory: Option<u8>,
    pub closed: bool,
    pub free: Vec<ImageRun>,
    pub outside: Vec<ImageRun>,
    pub units: u32,
    pub span: (u32, u32),
    pub returned: Vec<u32>,
    pub orders: Vec<(QueueId, Vec<ImageKey>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct ImageMemories(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageValidity {
    Everywhere,
    In(ImageMemories),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageBlock {
    pub class: Option<u8>,
    pub runs: Vec<ImageRun>,
    pub valid: ImageValidity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageHeld {
    Private(u32),
    Shared(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageOwner {
    pub group: ImageGroupId,
    pub slot: u32,
    pub tables: Vec<BTreeMap<u32, ImageHeld>>,
    pub moving: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageEntry {
    pub class: u8,
    pub device: Vec<(u32, Option<u64>)>,
    pub host: Option<(u32, Option<u64>, Encoding)>,
    pub tokens: u16,
    pub remote: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageDeferred {
    Release {
        blocks: Vec<u32>,
    },
    Commit {
        queue: QueueId,
        request: u64,
        owner: u64,
        class: u8,
        at: u32,
        block: u32,
        key: ImageKey,
        tokens: u16,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Lend {
        queue: QueueId,
        request: u64,
        owner: u64,
        lease: u64,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Finish {
        queue: QueueId,
        request: u64,
        copy: u64,
        ok: bool,
        rest: Vec<(ImageGroupId, u64)>,
    },
    Replicate {
        queue: QueueId,
        request: u64,
        owner: u64,
        class: u8,
        at: u32,
        block: u32,
        from: u8,
        to: ImageGroupId,
        rest: Vec<(ImageGroupId, u64)>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageGroup {
    pub memory: u8,
    pub slots: u8,
    pub regions: Vec<Vec<u8>>,
    pub receives: Vec<Vec<u8>>,
    pub parts: Vec<ImageMemories>,
    pub completed: u64,
    pub deferred: Vec<(u64, ImageDeferred)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageTarget {
    Owner {
        owner: u64,
        class: u8,
        at: u32,
        key: Option<ImageKey>,
    },
    Entry {
        key: ImageKey,
        remote: bool,
    },
    Slot {
        owner: u64,
    },
    Import {
        owner: u64,
        class: u8,
        at: u32,
    },
    Memory {
        owner: u64,
        class: u8,
        at: u32,
        group: ImageGroupId,
        from: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ImageDeadline {
    At(u64),
    Passed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageCopy {
    pub memory: ImageMemories,
    pub reads: Vec<u32>,
    pub write: u32,
    pub to: ImageTarget,
    pub fill: bool,
    pub deadline: Option<ImageDeadline>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageImport {
    pub owner: u64,
    pub lender: ImageLender,
    pub push: bool,
    pub transport: ImageTransportCode,
    pub evicted: Vec<ImageKey>,
}

/// Complete portable snapshot of a [`BufferPool`]. Maps keyed by more than a number are lists of
/// pairs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct PoolImage {
    pub classes: Vec<(ClientId, Vec<ImageClass>, u8)>,
    pub regions: Vec<ImageRegion>,
    pub spaces: Vec<String>,
    pub memories: Vec<(String, Option<u32>)>,
    pub quota: Vec<BTreeMap<u64, u64>>,
    pub segments: Vec<Vec<(ImageSegment, u32, u32)>>,
    /// Every block a holder holds, once.
    pub blocks: Vec<ImageBlock>,
    pub cache: Vec<(ImageKey, ImageEntry)>,
    pub owners: Vec<(ClientId, u64, ImageOwner)>,
    pub groups: Vec<(ClientId, ImageGroupId, ImageGroup)>,
    pub copies: Vec<(QueueId, u64, Vec<ImageCopy>)>,
    pub responses: Vec<(QueueId, u64, Vec<ImageKey>)>,
    pub sessions: Vec<(ClientId, u64)>,
    pub trial: Vec<(u64, bool)>,
    pub numbers: Vec<(QueueId, (u64, u64))>,
    pub limits: (u64, u64),
    pub now: u64,
    /// The completions not yet written, each as its record (`Completion::encode`).
    pub completions: Vec<(QueueId, Vec<u8>)>,
    pub started: Vec<(QueueId, u64)>,
    pub stopped: Vec<(QueueId, u64)>,
    pub holds: Vec<(u64, Vec<u32>)>,
    pub lends: Vec<(ClientId, u64, u64)>,
    pub imports: Vec<(QueueId, u64, ImageImport)>,
    pub borrows: Vec<(u64, ClientId, u64, Vec<u32>)>,
}

fn to_image_key(k: Key) -> ImageKey {
    ImageKey(k.0)
}

fn from_image_key(k: ImageKey) -> Key {
    Key(k.0)
}

fn to_image_medium(m: Medium) -> ImageMedium {
    match m {
        Medium::Device => ImageMedium::Device,
        Medium::Host => ImageMedium::Host,
        Medium::Remote => ImageMedium::Remote,
    }
}

fn from_image_medium(m: ImageMedium) -> Medium {
    match m {
        ImageMedium::Device => Medium::Device,
        ImageMedium::Host => Medium::Host,
        ImageMedium::Remote => Medium::Remote,
    }
}

fn to_image_stamps(stamps: &[(GroupId, u64)]) -> Vec<(ImageGroupId, u64)> {
    stamps.iter().map(|&(g, s)| (ImageGroupId(g.0), s)).collect()
}

fn from_image_stamps(stamps: Vec<(ImageGroupId, u64)>) -> Vec<(GroupId, u64)> {
    stamps.into_iter().map(|(g, s)| (GroupId(g.0), s)).collect()
}

fn to_image_validity(v: Validity) -> ImageValidity {
    match v {
        Validity::Everywhere => ImageValidity::Everywhere,
        Validity::In(m) => ImageValidity::In(ImageMemories(m.0)),
    }
}

fn from_image_validity(v: ImageValidity) -> Validity {
    match v {
        ImageValidity::Everywhere => Validity::Everywhere,
        ImageValidity::In(ImageMemories(m)) => Validity::In(Memories(m)),
    }
}

fn to_image_target(t: Target) -> ImageTarget {
    match t {
        Target::Owner {
            owner,
            class,
            at,
            key,
        } => ImageTarget::Owner {
            owner: owner.0,
            class,
            at,
            key: key.map(to_image_key),
        },
        Target::Entry { key, remote } => ImageTarget::Entry {
            key: to_image_key(key),
            remote,
        },
        Target::Slot { owner } => ImageTarget::Slot { owner: owner.0 },
        Target::Import { owner, class, at } => ImageTarget::Import {
            owner: owner.0,
            class,
            at,
        },
        Target::Memory {
            owner,
            class,
            at,
            group,
            from,
        } => ImageTarget::Memory {
            owner: owner.0,
            class,
            at,
            group: ImageGroupId(group.0),
            from,
        },
    }
}

fn from_image_target(t: ImageTarget) -> Target {
    match t {
        ImageTarget::Owner {
            owner,
            class,
            at,
            key,
        } => Target::Owner {
            owner: OwnerId(owner),
            class,
            at,
            key: key.map(from_image_key),
        },
        ImageTarget::Entry { key, remote } => Target::Entry {
            key: from_image_key(key),
            remote,
        },
        ImageTarget::Slot { owner } => Target::Slot {
            owner: OwnerId(owner),
        },
        ImageTarget::Import { owner, class, at } => Target::Import {
            owner: OwnerId(owner),
            class,
            at,
        },
        ImageTarget::Memory {
            owner,
            class,
            at,
            group,
            from,
        } => Target::Memory {
            owner: OwnerId(owner),
            class,
            at,
            group: GroupId(group.0),
            from,
        },
    }
}

fn to_image_deadline(d: Deadline) -> ImageDeadline {
    match d {
        Deadline::At(t) => ImageDeadline::At(t),
        Deadline::Passed => ImageDeadline::Passed,
    }
}

fn from_image_deadline(d: ImageDeadline) -> Deadline {
    match d {
        ImageDeadline::At(t) => Deadline::At(t),
        ImageDeadline::Passed => Deadline::Passed,
    }
}

fn to_image_region(r: &Region) -> ImageRegion {
    ImageRegion {
        id: r.id,
        name: r.name.clone(),
        tier: to_image_medium(r.tier),
        space: r.space,
        unit_bytes: r.unit_bytes,
        part_bytes: r.part_bytes,
        memory: r.memory(),
        closed: r.is_closed(),
        free: r
            .free_slice()
            .iter()
            .map(|run| ImageRun {
                region: run.region(),
                first: run.first(),
                count: run.count(),
            })
            .collect(),
        outside: r
            .outside_slice()
            .iter()
            .map(|run| ImageRun {
                region: run.region(),
                first: run.first(),
                count: run.count(),
            })
            .collect(),
        units: r.units(),
        span: r.span(),
        returned: r.returned_slice().to_vec(),
        orders: r
            .orders_slice()
            .iter()
            .map(|(q, ks)| (*q, ks.iter().copied().map(to_image_key).collect()))
            .collect(),
    }
}

fn from_image_region(r: ImageRegion) -> Region {
    let free = r
        .free
        .into_iter()
        .map(|run| Run::from_raw(run.region, run.first, run.count))
        .collect();
    let outside = r
        .outside
        .into_iter()
        .map(|run| Run::from_raw(run.region, run.first, run.count))
        .collect();
    let orders = r
        .orders
        .into_iter()
        .map(|(q, ks)| (q, ks.into_iter().map(from_image_key).collect()))
        .collect();
    Region::from_image_parts(
        r.id,
        r.name,
        from_image_medium(r.tier),
        r.space,
        r.unit_bytes,
        r.part_bytes,
        r.memory,
        r.closed,
        free,
        outside,
        r.units,
        r.span,
        r.returned,
        orders,
    )
}

impl BufferPool {
    /// Captures the pool's whole state as a portable [`PoolImage`].
    ///
    /// # Errors
    ///
    /// Fails if the pool holds more blocks than `u32::MAX` or references an absent arena slot.
    pub fn to_image(&self) -> Result<PoolImage, String> {
        let held = self.blocks_scan();
        if held.len() > u32::MAX as usize {
            return Err("the pool holds too many blocks for an image".to_owned());
        }
        let mut index: HashMap<BlockId, u32> = HashMap::with_capacity(held.len());
        let mut blocks: Vec<ImageBlock> = Vec::with_capacity(held.len());
        for (number, &(bid, _, _)) in held.iter().enumerate() {
            let block = self
                .blocks
                .get(bid)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| "scanned block missing from arena".to_owned())?;
            index.insert(bid, number as u32);
            blocks.push(ImageBlock {
                class: block.class,
                runs: block
                    .runs
                    .iter()
                    .map(|r| ImageRun {
                        region: r.region(),
                        first: r.first(),
                        count: r.count(),
                    })
                    .collect(),
                valid: to_image_validity(block.valid),
            });
        }
        let name = |bid: BlockId| -> Result<u32, String> {
            index
                .get(&bid)
                .copied()
                .ok_or_else(|| "a holder holds a block the pool does not list".to_owned())
        };

        let mut cache = Vec::with_capacity(self.cache.len());
        for (key, entry) in self.cache.iter() {
            let mut device = Vec::with_capacity(entry.device.len());
            for &(bid, maker) in &entry.device {
                device.push((name(bid)?, maker));
            }
            let host = match entry.host {
                Some((bid, maker, enc)) => Some((name(bid)?, maker, enc)),
                None => None,
            };
            cache.push((
                to_image_key(*key),
                ImageEntry {
                    class: entry.class,
                    device,
                    host,
                    tokens: entry.tokens,
                    remote: entry.remote,
                },
            ));
        }
        cache.sort_unstable_by(|a, b| a.0.0.cmp(&b.0.0));

        let mut owners = Vec::with_capacity(self.owners.len());
        for ((client, owner), found) in self.owners.iter() {
            let mut tables = Vec::with_capacity(found.tables.len());
            for table in &found.tables {
                let mut mapped = BTreeMap::new();
                for &(pos, held) in table {
                    let s_held = match held {
                        Held::Private(bid) => ImageHeld::Private(name(bid)?),
                        Held::Shared(bid) => ImageHeld::Shared(name(bid)?),
                    };
                    mapped.insert(pos, s_held);
                }
                tables.push(mapped);
            }
            owners.push((
                *client,
                owner.0,
                ImageOwner {
                    group: ImageGroupId(found.group.0),
                    slot: name(found.slot)?,
                    tables,
                    moving: found.moving,
                },
            ));
        }

        let mut groups = Vec::with_capacity(self.groups.len());
        for ((client, group), found) in self.groups.iter() {
            let mut deferred = Vec::with_capacity(found.deferred.len());
            for (stamp, work) in &found.deferred {
                let sw = match work {
                    Deferred::Release { blocks } => {
                        let mut mapped = Vec::with_capacity(blocks.len());
                        for &bid in blocks {
                            mapped.push(name(bid)?);
                        }
                        ImageDeferred::Release { blocks: mapped }
                    }
                    Deferred::Commit {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        key,
                        tokens,
                        rest,
                    } => ImageDeferred::Commit {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        class: *class,
                        at: *at,
                        block: name(*block)?,
                        key: to_image_key(*key),
                        tokens: *tokens,
                        rest: to_image_stamps(rest),
                    },
                    Deferred::Lend {
                        queue,
                        request,
                        owner,
                        lease,
                        rest,
                    } => ImageDeferred::Lend {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        lease: *lease,
                        rest: to_image_stamps(rest),
                    },
                    Deferred::Finish {
                        queue,
                        request,
                        copy,
                        ok,
                        rest,
                    } => ImageDeferred::Finish {
                        queue: *queue,
                        request: request.0,
                        copy: copy.0,
                        ok: *ok,
                        rest: to_image_stamps(rest),
                    },
                    Deferred::Replicate {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        from,
                        to,
                        rest,
                    } => ImageDeferred::Replicate {
                        queue: *queue,
                        request: request.0,
                        owner: owner.0,
                        class: *class,
                        at: *at,
                        block: name(*block)?,
                        from: *from,
                        to: ImageGroupId(to.0),
                        rest: to_image_stamps(rest),
                    },
                };
                deferred.push((*stamp, sw));
            }
            groups.push((
                *client,
                ImageGroupId(group.0),
                ImageGroup {
                    memory: found.memory,
                    slots: found.slots,
                    regions: found.regions.clone(),
                    receives: found.receives.clone(),
                    parts: found.parts.iter().map(|m| ImageMemories(m.0)).collect(),
                    completed: found.completed,
                    deferred,
                },
            ));
        }

        let mut copies = Vec::with_capacity(self.copies.len());
        for ((queue, request), found) in self.copies.iter() {
            let mut mapped = Vec::with_capacity(found.len());
            for cp in found {
                let mut reads = Vec::with_capacity(cp.reads.len());
                for &bid in &cp.reads {
                    reads.push(name(bid)?);
                }
                mapped.push(ImageCopy {
                    memory: ImageMemories(cp.memory.0),
                    reads,
                    write: name(cp.write)?,
                    to: to_image_target(cp.to),
                    fill: cp.fill,
                    deadline: cp.deadline.map(to_image_deadline),
                });
            }
            copies.push((*queue, request.0, mapped));
        }

        let mut holds = Vec::with_capacity(self.holds.len());
        for (holder, blks) in self.holds.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(name(bid)?);
            }
            holds.push((*holder, mapped));
        }

        let mut borrows = Vec::with_capacity(self.borrows.len());
        for ((peer, client, owner), blks) in self.borrows.iter() {
            let mut mapped = Vec::with_capacity(blks.len());
            for &bid in blks {
                mapped.push(name(bid)?);
            }
            borrows.push((*peer, *client, owner.0, mapped));
        }

        let completions: Vec<(QueueId, Vec<u8>)> = self
            .completions
            .active_slice()
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|(queue, request, completion)| {
                let mut record = Vec::new();
                completion.encode(*request, &mut record);
                (*queue, record)
            })
            .collect();

        let mut lends: Vec<(ClientId, u64, u64)> = self
            .lends
            .iter()
            .map(|((c, o), d)| (*c, o.0, *d))
            .collect();
        lends.sort_unstable_by_key(|&(c, o, _)| (c, o));

        Ok(PoolImage {
            classes: self
                .classes
                .iter()
                .map(|(client, (classes, traj))| {
                    (
                        *client,
                        classes
                            .iter()
                            .map(|c| ImageClass {
                                units: c.units,
                                host: c.host,
                                tensors: c.tensors,
                                encoding: c.encoding,
                            })
                            .collect(),
                        *traj,
                    )
                })
                .collect(),
            regions: self.regions.iter().map(to_image_region).collect(),
            spaces: self.spaces.clone(),
            memories: self.memories.clone(),
            quota: self
                .quota
                .iter()
                .map(|ranges| ranges.iter().copied().collect())
                .collect(),
            segments: self
                .segments
                .iter()
                .map(|segs| {
                    segs.iter()
                        .map(|&(seg, first, units)| {
                            (
                                ImageSegment {
                                    epoch: seg.epoch,
                                    ordinal: seg.ordinal,
                                },
                                first,
                                units,
                            )
                        })
                        .collect()
                })
                .collect(),
            blocks,
            cache,
            owners,
            groups,
            copies,
            responses: self
                .responses
                .iter()
                .map(|((q, r), ks)| (*q, r.0, ks.iter().copied().map(to_image_key).collect()))
                .collect(),
            sessions: self.sessions.iter().map(|(&c, &e)| (c, e)).collect(),
            trial: self.trial.iter().map(|(&e, &t)| (e, t)).collect(),
            numbers: self.numbers.iter().map(|(&q, &n)| (q, n)).collect(),
            limits: self.limits,
            now: self.now,
            completions,
            started: self
                .started
                .active_slice()
                .iter()
                .filter_map(|slot| slot.as_ref())
                .map(|&(q, id)| (q, id.0))
                .collect(),
            stopped: self
                .stopped
                .active_slice()
                .iter()
                .filter_map(|slot| slot.as_ref())
                .map(|&(q, id)| (q, id.0))
                .collect(),
            holds,
            lends,
            imports: self
                .imports
                .iter()
                .map(|((q, r), imp)| {
                    (
                        *q,
                        r.0,
                        ImageImport {
                            owner: imp.owner.0,
                            lender: ImageLender {
                                endpoint: imp.lender.endpoint.clone(),
                                session: imp.lender.session,
                                owner: imp.lender.owner.0,
                            },
                            push: imp.push,
                            transport: ImageTransportCode(imp.transport.0),
                            evicted: imp.evicted.iter().copied().map(to_image_key).collect(),
                        },
                    )
                })
                .collect(),
            borrows,
        })
    }

    /// Reconstructs a pool from its [`PoolImage`].
    ///
    /// # Errors
    ///
    /// Fails if the image references an out-of-range block index or a malformed completion record.
    pub fn from_image(image: PoolImage) -> Result<Self, String> {
        let num_blocks = image.blocks.len();
        let check_id = |index: u32| -> Result<BlockId, String> {
            let bid = index as usize;
            if bid < num_blocks {
                Ok(bid)
            } else {
                Err(format!("the image holds no block {index}"))
            }
        };

        let mut pool = Self::new(image.limits);
        pool.blocks = image
            .blocks
            .into_iter()
            .map(|sb| {
                let runs = sb
                    .runs
                    .into_iter()
                    .map(|r| Run::from_raw(r.region, r.first, r.count))
                    .collect();
                Some(Block::new(
                    sb.class,
                    runs,
                    from_image_validity(sb.valid),
                    0,
                    1,
                ))
            })
            .collect();
        for (client, classes, traj) in image.classes {
            let converted = classes
                .into_iter()
                .map(|c| Class {
                    units: c.units,
                    host: c.host,
                    tensors: c.tensors,
                    encoding: c.encoding,
                })
                .collect();
            let _ = pool.classes.insert(client, (converted, traj));
        }
        pool.regions = image.regions.into_iter().map(from_image_region).collect();
        pool.spaces = image.spaces;
        pool.memories = image.memories;
        pool.quota = image
            .quota
            .into_iter()
            .map(|m| m.into_iter().collect())
            .collect();
        pool.segments = image
            .segments
            .into_iter()
            .map(|segs| {
                segs.into_iter()
                    .map(|(s, first, units)| {
                        (
                            Segment {
                                epoch: s.epoch,
                                ordinal: s.ordinal,
                            },
                            first,
                            units,
                        )
                    })
                    .collect()
            })
            .collect();

        for (key, se) in image.cache {
            let mut device = Vec::with_capacity(se.device.len());
            for (idx, maker) in se.device {
                device.push((check_id(idx)?, maker));
            }
            let host = match se.host {
                Some((idx, maker, enc)) => Some((check_id(idx)?, maker, enc)),
                None => None,
            };
            let _ = pool.cache.insert(
                from_image_key(key),
                Entry {
                    class: se.class,
                    device,
                    host,
                    tokens: se.tokens,
                    remote: se.remote,
                },
            );
        }

        for (client, owner, so) in image.owners {
            let mut tables = Vec::with_capacity(so.tables.len());
            for table in so.tables {
                let mut vec_table = Vec::with_capacity(table.len());
                for (pos, sh) in table {
                    let h = match sh {
                        ImageHeld::Private(i) => Held::Private(check_id(i)?),
                        ImageHeld::Shared(i) => Held::Shared(check_id(i)?),
                    };
                    vec_table.push((pos, h));
                }
                tables.push(vec_table);
            }
            let _ = pool.owners.insert(
                (client, OwnerId(owner)),
                Owner {
                    group: GroupId(so.group.0),
                    slot: check_id(so.slot)?,
                    tables,
                    moving: so.moving,
                },
            );
        }

        for (client, group, sg) in image.groups {
            let mut deferred = Vec::with_capacity(sg.deferred.len());
            for (stamp, sw) in sg.deferred {
                let w = match sw {
                    ImageDeferred::Release { blocks } => {
                        let mut mapped = Vec::with_capacity(blocks.len());
                        for i in blocks {
                            mapped.push(check_id(i)?);
                        }
                        Deferred::Release { blocks: mapped }
                    }
                    ImageDeferred::Commit {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        key,
                        tokens,
                        rest,
                    } => Deferred::Commit {
                        queue,
                        request: RequestId(request),
                        owner: OwnerId(owner),
                        class,
                        at,
                        block: check_id(block)?,
                        key: from_image_key(key),
                        tokens,
                        rest: from_image_stamps(rest),
                    },
                    ImageDeferred::Lend {
                        queue,
                        request,
                        owner,
                        lease,
                        rest,
                    } => Deferred::Lend {
                        queue,
                        request: RequestId(request),
                        owner: OwnerId(owner),
                        lease,
                        rest: from_image_stamps(rest),
                    },
                    ImageDeferred::Finish {
                        queue,
                        request,
                        copy,
                        ok,
                        rest,
                    } => Deferred::Finish {
                        queue,
                        request: RequestId(request),
                        copy: RequestId(copy),
                        ok,
                        rest: from_image_stamps(rest),
                    },
                    ImageDeferred::Replicate {
                        queue,
                        request,
                        owner,
                        class,
                        at,
                        block,
                        from,
                        to,
                        rest,
                    } => Deferred::Replicate {
                        queue,
                        request: RequestId(request),
                        owner: OwnerId(owner),
                        class,
                        at,
                        block: check_id(block)?,
                        from,
                        to: GroupId(to.0),
                        rest: from_image_stamps(rest),
                    },
                };
                deferred.push((stamp, w));
            }
            let _ = pool.groups.insert(
                (client, GroupId(group.0)),
                Group {
                    memory: sg.memory,
                    slots: sg.slots,
                    regions: sg.regions,
                    receives: sg.receives,
                    parts: sg.parts.into_iter().map(|m| Memories(m.0)).collect(),
                    completed: sg.completed,
                    deferred,
                },
            );
        }

        for (queue, request, scs) in image.copies {
            let mut copies = Vec::with_capacity(scs.len());
            for sc in scs {
                let mut reads = Vec::with_capacity(sc.reads.len());
                for i in sc.reads {
                    reads.push(check_id(i)?);
                }
                copies.push(Copy {
                    memory: Memories(sc.memory.0),
                    reads,
                    write: check_id(sc.write)?,
                    to: from_image_target(sc.to),
                    fill: sc.fill,
                    deadline: sc.deadline.map(from_image_deadline),
                });
            }
            let _ = pool.copies.insert((queue, RequestId(request)), copies);
        }

        for (holder, held) in image.holds {
            let mut mapped = Vec::with_capacity(held.len());
            for i in held {
                mapped.push(check_id(i)?);
            }
            let _ = pool.holds.insert(holder, mapped);
        }

        for (c, o, d) in image.lends {
            let _ = pool.lends.insert((c, OwnerId(o)), d);
        }

        for (q, r, si) in image.imports {
            let _ = pool.imports.insert(
                (q, RequestId(r)),
                Import {
                    owner: OwnerId(si.owner),
                    lender: Lender {
                        endpoint: si.lender.endpoint,
                        session: si.lender.session,
                        owner: OwnerId(si.lender.owner),
                    },
                    push: si.push,
                    transport: TransportCode(si.transport.0),
                    evicted: si.evicted.into_iter().map(from_image_key).collect(),
                },
            );
        }

        for (peer, client, owner, held) in image.borrows {
            let mut mapped = Vec::with_capacity(held.len());
            for i in held {
                mapped.push(check_id(i)?);
            }
            let _ = pool.borrows.insert((peer, client, OwnerId(owner)), mapped);
        }

        for (q, r, ks) in image.responses {
            let _ = pool.responses.insert(
                (q, RequestId(r)),
                ks.into_iter().map(from_image_key).collect(),
            );
        }
        for (c, e) in image.sessions {
            let _ = pool.sessions.insert(c, e);
        }
        for (e, t) in image.trial {
            let _ = pool.trial.insert(e, t);
        }
        for (q, n) in image.numbers {
            let _ = pool.numbers.insert(q, n);
        }
        pool.now = image.now;

        for (queue, record) in image.completions {
            let (request, completion) =
                Completion::decode(&record).map_err(|error| error.to_string())?;
            pool.completions.push_back((queue, request, completion));
        }
        for (queue, id) in image.started {
            pool.started.push_back((queue, RequestId(id)));
        }
        for (queue, id) in image.stopped {
            pool.stopped.push_back((queue, RequestId(id)));
        }

        pool.recount();
        Ok(pool)
    }
}
