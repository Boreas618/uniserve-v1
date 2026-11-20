//! MessagePack wire serialization adapter for [`uniserve_core::buffer_pool::BufferPool`].
//!
//! `uniserve-core` has zero `serde` dependency; this adapter maps [`PoolImage`] 1:1 onto the
//! exact MessagePack wire format (`FORMATS = Versions::one(10)`).

use std::collections::BTreeMap;

use serde::de::Error as _;
use serde::ser::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uniserve_core::buffer_pool::image::{
    ImageBlock, ImageClass, ImageCopy, ImageDeadline, ImageDeferred, ImageEntry, ImageGroup,
    ImageGroupId, ImageHeld, ImageImport, ImageKey, ImageLender, ImageMedium, ImageMemories,
    ImageOwner, ImageRegion, ImageRun, ImageSegment, ImageTarget, ImageTransportCode,
    ImageValidity, PoolImage,
};
use uniserve_core::buffer_pool::{BufferPool, ClientId, Encoding, QueueId};

#[derive(Serialize, Deserialize)]
#[serde(transparent)]
struct WireKey([u8; 32]);

#[derive(Serialize, Deserialize)]
#[serde(transparent)]
struct WireGroupId(u8);

#[derive(Serialize, Deserialize)]
#[serde(transparent)]
struct WireTransportCode(u8);

#[derive(Serialize, Deserialize)]
enum WireMedium {
    Device,
    Host,
    Remote,
}

#[derive(Serialize, Deserialize)]
struct WireClass {
    units: u32,
    host: Option<(u8, u32)>,
    tensors: [u8; 32],
    encoding: [u8; 32],
}

#[derive(Serialize, Deserialize)]
struct WireSegment {
    epoch: u64,
    ordinal: u32,
}

#[derive(Serialize, Deserialize)]
struct WireLender {
    endpoint: Option<String>,
    session: u32,
    owner: u64,
}

#[derive(Serialize, Deserialize)]
struct WireRun {
    region: u8,
    first: u32,
    count: u32,
}

#[derive(Serialize, Deserialize)]
struct WireRegion {
    id: u8,
    name: String,
    tier: WireMedium,
    space: u8,
    unit_bytes: u64,
    part_bytes: u64,
    memory: Option<u8>,
    closed: bool,
    free: Vec<WireRun>,
    outside: Vec<WireRun>,
    units: u32,
    span: (u32, u32),
    returned: Vec<u32>,
    orders: Vec<(QueueId, Vec<WireKey>)>,
}

#[derive(Serialize, Deserialize)]
#[serde(transparent)]
struct WireMemories(u64);

#[derive(Serialize, Deserialize)]
enum WireValidity {
    Everywhere,
    In(WireMemories),
}

#[derive(Serialize, Deserialize)]
struct WireBlock {
    class: Option<u8>,
    runs: Vec<WireRun>,
    valid: WireValidity,
}

#[derive(Serialize, Deserialize)]
enum WireHeld {
    Private(u32),
    Shared(u32),
}

#[derive(Serialize, Deserialize)]
struct WireOwner {
    group: WireGroupId,
    slot: u32,
    tables: Vec<BTreeMap<u32, WireHeld>>,
    moving: bool,
}

#[derive(Serialize, Deserialize)]
struct WireEntry {
    class: u8,
    device: Vec<(u32, Option<u64>)>,
    host: Option<(u32, Option<u64>, Encoding)>,
    tokens: u16,
    remote: bool,
}

#[derive(Serialize, Deserialize)]
enum WireDeferred {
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
        key: WireKey,
        tokens: u16,
        rest: Vec<(WireGroupId, u64)>,
    },
    Lend {
        queue: QueueId,
        request: u64,
        owner: u64,
        lease: u64,
        rest: Vec<(WireGroupId, u64)>,
    },
    Finish {
        queue: QueueId,
        request: u64,
        copy: u64,
        ok: bool,
        rest: Vec<(WireGroupId, u64)>,
    },
    Replicate {
        queue: QueueId,
        request: u64,
        owner: u64,
        class: u8,
        at: u32,
        block: u32,
        from: u8,
        to: WireGroupId,
        rest: Vec<(WireGroupId, u64)>,
    },
}

#[derive(Serialize, Deserialize)]
struct WireGroup {
    memory: u8,
    slots: u8,
    regions: Vec<Vec<u8>>,
    receives: Vec<Vec<u8>>,
    parts: Vec<WireMemories>,
    completed: u64,
    deferred: Vec<(u64, WireDeferred)>,
}

#[derive(Serialize, Deserialize)]
enum WireTarget {
    Owner {
        owner: u64,
        class: u8,
        at: u32,
        key: Option<WireKey>,
    },
    Entry {
        key: WireKey,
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
        group: WireGroupId,
        from: u8,
    },
}

#[derive(Serialize, Deserialize)]
enum WireDeadline {
    At(u64),
    Passed,
}

#[derive(Serialize, Deserialize)]
struct WireCopy {
    memory: WireMemories,
    reads: Vec<u32>,
    write: u32,
    to: WireTarget,
    fill: bool,
    deadline: Option<WireDeadline>,
}

#[derive(Serialize, Deserialize)]
struct WireImport {
    owner: u64,
    lender: WireLender,
    push: bool,
    transport: WireTransportCode,
    evicted: Vec<WireKey>,
}

#[derive(Serialize, Deserialize)]
struct WireImage {
    classes: Vec<(ClientId, Vec<WireClass>, u8)>,
    regions: Vec<WireRegion>,
    spaces: Vec<String>,
    memories: Vec<(String, Option<u32>)>,
    quota: Vec<BTreeMap<u64, u64>>,
    segments: Vec<Vec<(WireSegment, u32, u32)>>,
    blocks: Vec<WireBlock>,
    cache: Vec<(WireKey, WireEntry)>,
    owners: Vec<(ClientId, u64, WireOwner)>,
    groups: Vec<(ClientId, WireGroupId, WireGroup)>,
    copies: Vec<(QueueId, u64, Vec<WireCopy>)>,
    responses: Vec<(QueueId, u64, Vec<WireKey>)>,
    sessions: Vec<(ClientId, u64)>,
    trial: Vec<(u64, bool)>,
    numbers: Vec<(QueueId, (u64, u64))>,
    limits: (u64, u64),
    now: u64,
    completions: Vec<(QueueId, Vec<u8>)>,
    started: Vec<(QueueId, u64)>,
    stopped: Vec<(QueueId, u64)>,
    holds: Vec<(u64, Vec<u32>)>,
    lends: Vec<(ClientId, u64, u64)>,
    imports: Vec<(QueueId, u64, WireImport)>,
    borrows: Vec<(u64, ClientId, u64, Vec<u32>)>,
}

impl From<PoolImage> for WireImage {
    fn from(img: PoolImage) -> Self {
        let to_run = |r: ImageRun| WireRun {
            region: r.region,
            first: r.first,
            count: r.count,
        };
        let to_med = |m: ImageMedium| match m {
            ImageMedium::Device => WireMedium::Device,
            ImageMedium::Host => WireMedium::Host,
            ImageMedium::Remote => WireMedium::Remote,
        };
        let to_val = |v: ImageValidity| match v {
            ImageValidity::Everywhere => WireValidity::Everywhere,
            ImageValidity::In(ImageMemories(m)) => WireValidity::In(WireMemories(m)),
        };
        let to_stamps = |s: Vec<(ImageGroupId, u64)>| {
            s.into_iter().map(|(g, n)| (WireGroupId(g.0), n)).collect()
        };
        Self {
            classes: img
                .classes
                .into_iter()
                .map(|(c, cs, t)| {
                    (
                        c,
                        cs.into_iter()
                            .map(|x| WireClass {
                                units: x.units,
                                host: x.host,
                                tensors: x.tensors,
                                encoding: x.encoding,
                            })
                            .collect(),
                        t,
                    )
                })
                .collect(),
            regions: img
                .regions
                .into_iter()
                .map(|r| WireRegion {
                    id: r.id,
                    name: r.name,
                    tier: to_med(r.tier),
                    space: r.space,
                    unit_bytes: r.unit_bytes,
                    part_bytes: r.part_bytes,
                    memory: r.memory,
                    closed: r.closed,
                    free: r.free.into_iter().map(to_run).collect(),
                    outside: r.outside.into_iter().map(to_run).collect(),
                    units: r.units,
                    span: r.span,
                    returned: r.returned,
                    orders: r
                        .orders
                        .into_iter()
                        .map(|(q, ks)| (q, ks.into_iter().map(|k| WireKey(k.0)).collect()))
                        .collect(),
                })
                .collect(),
            spaces: img.spaces,
            memories: img.memories,
            quota: img.quota,
            segments: img
                .segments
                .into_iter()
                .map(|ss| {
                    ss.into_iter()
                        .map(|(s, f, u)| {
                            (
                                WireSegment {
                                    epoch: s.epoch,
                                    ordinal: s.ordinal,
                                },
                                f,
                                u,
                            )
                        })
                        .collect()
                })
                .collect(),
            blocks: img
                .blocks
                .into_iter()
                .map(|b| WireBlock {
                    class: b.class,
                    runs: b.runs.into_iter().map(to_run).collect(),
                    valid: to_val(b.valid),
                })
                .collect(),
            cache: img
                .cache
                .into_iter()
                .map(|(k, e)| {
                    (
                        WireKey(k.0),
                        WireEntry {
                            class: e.class,
                            device: e.device,
                            host: e.host,
                            tokens: e.tokens,
                            remote: e.remote,
                        },
                    )
                })
                .collect(),
            owners: img
                .owners
                .into_iter()
                .map(|(c, o, ow)| {
                    (
                        c,
                        o,
                        WireOwner {
                            group: WireGroupId(ow.group.0),
                            slot: ow.slot,
                            tables: ow
                                .tables
                                .into_iter()
                                .map(|t| {
                                    t.into_iter()
                                        .map(|(p, h)| {
                                            (
                                                p,
                                                match h {
                                                    ImageHeld::Private(i) => WireHeld::Private(i),
                                                    ImageHeld::Shared(i) => WireHeld::Shared(i),
                                                },
                                            )
                                        })
                                        .collect()
                                })
                                .collect(),
                            moving: ow.moving,
                        },
                    )
                })
                .collect(),
            groups: img
                .groups
                .into_iter()
                .map(|(c, g, gr)| {
                    (
                        c,
                        WireGroupId(g.0),
                        WireGroup {
                            memory: gr.memory,
                            slots: gr.slots,
                            regions: gr.regions,
                            receives: gr.receives,
                            parts: gr.parts.into_iter().map(|m| WireMemories(m.0)).collect(),
                            completed: gr.completed,
                            deferred: gr
                                .deferred
                                .into_iter()
                                .map(|(s, d)| {
                                    (
                                        s,
                                        match d {
                                            ImageDeferred::Release { blocks } => {
                                                WireDeferred::Release { blocks }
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
                                            } => WireDeferred::Commit {
                                                queue,
                                                request,
                                                owner,
                                                class,
                                                at,
                                                block,
                                                key: WireKey(key.0),
                                                tokens,
                                                rest: to_stamps(rest),
                                            },
                                            ImageDeferred::Lend {
                                                queue,
                                                request,
                                                owner,
                                                lease,
                                                rest,
                                            } => WireDeferred::Lend {
                                                queue,
                                                request,
                                                owner,
                                                lease,
                                                rest: to_stamps(rest),
                                            },
                                            ImageDeferred::Finish {
                                                queue,
                                                request,
                                                copy,
                                                ok,
                                                rest,
                                            } => WireDeferred::Finish {
                                                queue,
                                                request,
                                                copy,
                                                ok,
                                                rest: to_stamps(rest),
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
                                            } => WireDeferred::Replicate {
                                                queue,
                                                request,
                                                owner,
                                                class,
                                                at,
                                                block,
                                                from,
                                                to: WireGroupId(to.0),
                                                rest: to_stamps(rest),
                                            },
                                        },
                                    )
                                })
                                .collect(),
                        },
                    )
                })
                .collect(),
            copies: img
                .copies
                .into_iter()
                .map(|(q, r, cs)| {
                    (
                        q,
                        r,
                        cs.into_iter()
                            .map(|cp| WireCopy {
                                memory: WireMemories(cp.memory.0),
                                reads: cp.reads,
                                write: cp.write,
                                to: match cp.to {
                                    ImageTarget::Owner {
                                        owner,
                                        class,
                                        at,
                                        key,
                                    } => WireTarget::Owner {
                                        owner,
                                        class,
                                        at,
                                        key: key.map(|k| WireKey(k.0)),
                                    },
                                    ImageTarget::Entry { key, remote } => WireTarget::Entry {
                                        key: WireKey(key.0),
                                        remote,
                                    },
                                    ImageTarget::Slot { owner } => WireTarget::Slot { owner },
                                    ImageTarget::Import { owner, class, at } => {
                                        WireTarget::Import { owner, class, at }
                                    }
                                    ImageTarget::Memory {
                                        owner,
                                        class,
                                        at,
                                        group,
                                        from,
                                    } => WireTarget::Memory {
                                        owner,
                                        class,
                                        at,
                                        group: WireGroupId(group.0),
                                        from,
                                    },
                                },
                                fill: cp.fill,
                                deadline: cp.deadline.map(|d| match d {
                                    ImageDeadline::At(t) => WireDeadline::At(t),
                                    ImageDeadline::Passed => WireDeadline::Passed,
                                }),
                            })
                            .collect(),
                    )
                })
                .collect(),
            responses: img
                .responses
                .into_iter()
                .map(|(q, r, ks)| (q, r, ks.into_iter().map(|k| WireKey(k.0)).collect()))
                .collect(),
            sessions: img.sessions,
            trial: img.trial,
            numbers: img.numbers,
            limits: img.limits,
            now: img.now,
            completions: img.completions,
            started: img.started,
            stopped: img.stopped,
            holds: img.holds,
            lends: img.lends,
            imports: img
                .imports
                .into_iter()
                .map(|(q, r, imp)| {
                    (
                        q,
                        r,
                        WireImport {
                            owner: imp.owner,
                            lender: WireLender {
                                endpoint: imp.lender.endpoint,
                                session: imp.lender.session,
                                owner: imp.lender.owner,
                            },
                            push: imp.push,
                            transport: WireTransportCode(imp.transport.0),
                            evicted: imp.evicted.into_iter().map(|k| WireKey(k.0)).collect(),
                        },
                    )
                })
                .collect(),
            borrows: img.borrows,
        }
    }
}

impl From<WireImage> for PoolImage {
    fn from(img: WireImage) -> Self {
        let from_run = |r: WireRun| ImageRun {
            region: r.region,
            first: r.first,
            count: r.count,
        };
        let from_med = |m: WireMedium| match m {
            WireMedium::Device => ImageMedium::Device,
            WireMedium::Host => ImageMedium::Host,
            WireMedium::Remote => ImageMedium::Remote,
        };
        let from_val = |v: WireValidity| match v {
            WireValidity::Everywhere => ImageValidity::Everywhere,
            WireValidity::In(WireMemories(m)) => ImageValidity::In(ImageMemories(m)),
        };
        let from_stamps = |s: Vec<(WireGroupId, u64)>| {
            s.into_iter().map(|(g, n)| (ImageGroupId(g.0), n)).collect()
        };
        Self {
            classes: img
                .classes
                .into_iter()
                .map(|(c, cs, t)| {
                    (
                        c,
                        cs.into_iter()
                            .map(|x| ImageClass {
                                units: x.units,
                                host: x.host,
                                tensors: x.tensors,
                                encoding: x.encoding,
                            })
                            .collect(),
                        t,
                    )
                })
                .collect(),
            regions: img
                .regions
                .into_iter()
                .map(|r| ImageRegion {
                    id: r.id,
                    name: r.name,
                    tier: from_med(r.tier),
                    space: r.space,
                    unit_bytes: r.unit_bytes,
                    part_bytes: r.part_bytes,
                    memory: r.memory,
                    closed: r.closed,
                    free: r.free.into_iter().map(from_run).collect(),
                    outside: r.outside.into_iter().map(from_run).collect(),
                    units: r.units,
                    span: r.span,
                    returned: r.returned,
                    orders: r
                        .orders
                        .into_iter()
                        .map(|(q, ks)| (q, ks.into_iter().map(|k| ImageKey(k.0)).collect()))
                        .collect(),
                })
                .collect(),
            spaces: img.spaces,
            memories: img.memories,
            quota: img.quota,
            segments: img
                .segments
                .into_iter()
                .map(|ss| {
                    ss.into_iter()
                        .map(|(s, f, u)| {
                            (
                                ImageSegment {
                                    epoch: s.epoch,
                                    ordinal: s.ordinal,
                                },
                                f,
                                u,
                            )
                        })
                        .collect()
                })
                .collect(),
            blocks: img
                .blocks
                .into_iter()
                .map(|b| ImageBlock {
                    class: b.class,
                    runs: b.runs.into_iter().map(from_run).collect(),
                    valid: from_val(b.valid),
                })
                .collect(),
            cache: img
                .cache
                .into_iter()
                .map(|(k, e)| {
                    (
                        ImageKey(k.0),
                        ImageEntry {
                            class: e.class,
                            device: e.device,
                            host: e.host,
                            tokens: e.tokens,
                            remote: e.remote,
                        },
                    )
                })
                .collect(),
            owners: img
                .owners
                .into_iter()
                .map(|(c, o, ow)| {
                    (
                        c,
                        o,
                        ImageOwner {
                            group: ImageGroupId(ow.group.0),
                            slot: ow.slot,
                            tables: ow
                                .tables
                                .into_iter()
                                .map(|t| {
                                    t.into_iter()
                                        .map(|(p, h)| {
                                            (
                                                p,
                                                match h {
                                                    WireHeld::Private(i) => ImageHeld::Private(i),
                                                    WireHeld::Shared(i) => ImageHeld::Shared(i),
                                                },
                                            )
                                        })
                                        .collect()
                                })
                                .collect(),
                            moving: ow.moving,
                        },
                    )
                })
                .collect(),
            groups: img
                .groups
                .into_iter()
                .map(|(c, g, gr)| {
                    (
                        c,
                        ImageGroupId(g.0),
                        ImageGroup {
                            memory: gr.memory,
                            slots: gr.slots,
                            regions: gr.regions,
                            receives: gr.receives,
                            parts: gr.parts.into_iter().map(|m| ImageMemories(m.0)).collect(),
                            completed: gr.completed,
                            deferred: gr
                                .deferred
                                .into_iter()
                                .map(|(s, d)| {
                                    (
                                        s,
                                        match d {
                                            WireDeferred::Release { blocks } => {
                                                ImageDeferred::Release { blocks }
                                            }
                                            WireDeferred::Commit {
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
                                                queue,
                                                request,
                                                owner,
                                                class,
                                                at,
                                                block,
                                                key: ImageKey(key.0),
                                                tokens,
                                                rest: from_stamps(rest),
                                            },
                                            WireDeferred::Lend {
                                                queue,
                                                request,
                                                owner,
                                                lease,
                                                rest,
                                            } => ImageDeferred::Lend {
                                                queue,
                                                request,
                                                owner,
                                                lease,
                                                rest: from_stamps(rest),
                                            },
                                            WireDeferred::Finish {
                                                queue,
                                                request,
                                                copy,
                                                ok,
                                                rest,
                                            } => ImageDeferred::Finish {
                                                queue,
                                                request,
                                                copy,
                                                ok,
                                                rest: from_stamps(rest),
                                            },
                                            WireDeferred::Replicate {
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
                                                queue,
                                                request,
                                                owner,
                                                class,
                                                at,
                                                block,
                                                from,
                                                to: ImageGroupId(to.0),
                                                rest: from_stamps(rest),
                                            },
                                        },
                                    )
                                })
                                .collect(),
                        },
                    )
                })
                .collect(),
            copies: img
                .copies
                .into_iter()
                .map(|(q, r, cs)| {
                    (
                        q,
                        r,
                        cs.into_iter()
                            .map(|cp| ImageCopy {
                                memory: ImageMemories(cp.memory.0),
                                reads: cp.reads,
                                write: cp.write,
                                to: match cp.to {
                                    WireTarget::Owner {
                                        owner,
                                        class,
                                        at,
                                        key,
                                    } => ImageTarget::Owner {
                                        owner,
                                        class,
                                        at,
                                        key: key.map(|k| ImageKey(k.0)),
                                    },
                                    WireTarget::Entry { key, remote } => ImageTarget::Entry {
                                        key: ImageKey(key.0),
                                        remote,
                                    },
                                    WireTarget::Slot { owner } => ImageTarget::Slot { owner },
                                    WireTarget::Import { owner, class, at } => {
                                        ImageTarget::Import { owner, class, at }
                                    }
                                    WireTarget::Memory {
                                        owner,
                                        class,
                                        at,
                                        group,
                                        from,
                                    } => ImageTarget::Memory {
                                        owner,
                                        class,
                                        at,
                                        group: ImageGroupId(group.0),
                                        from,
                                    },
                                },
                                fill: cp.fill,
                                deadline: cp.deadline.map(|d| match d {
                                    WireDeadline::At(t) => ImageDeadline::At(t),
                                    WireDeadline::Passed => ImageDeadline::Passed,
                                }),
                            })
                            .collect(),
                    )
                })
                .collect(),
            responses: img
                .responses
                .into_iter()
                .map(|(q, r, ks)| (q, r, ks.into_iter().map(|k| ImageKey(k.0)).collect()))
                .collect(),
            sessions: img.sessions,
            trial: img.trial,
            numbers: img.numbers,
            limits: img.limits,
            now: img.now,
            completions: img.completions,
            started: img.started,
            stopped: img.stopped,
            holds: img.holds,
            lends: img.lends,
            imports: img
                .imports
                .into_iter()
                .map(|(q, r, imp)| {
                    (
                        q,
                        r,
                        ImageImport {
                            owner: imp.owner,
                            lender: ImageLender {
                                endpoint: imp.lender.endpoint,
                                session: imp.lender.session,
                                owner: imp.lender.owner,
                            },
                            push: imp.push,
                            transport: ImageTransportCode(imp.transport.0),
                            evicted: imp.evicted.into_iter().map(|k| ImageKey(k.0)).collect(),
                        },
                    )
                })
                .collect(),
            borrows: img.borrows,
        }
    }
}

/// Borrowed wrapper serializing a [`BufferPool`] in the `FORMATS` MessagePack layout.
pub(crate) struct PoolRef<'a>(pub(crate) &'a BufferPool);

impl Serialize for PoolRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let img = self.0.to_image().map_err(S::Error::custom)?;
        WireImage::from(img).serialize(serializer)
    }
}

/// Owned wrapper deserializing a [`BufferPool`] from the `FORMATS` MessagePack layout.
pub(crate) struct PoolOwned(pub(crate) BufferPool);

impl<'de> Deserialize<'de> for PoolOwned {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = WireImage::deserialize(deserializer)?;
        BufferPool::from_image(PoolImage::from(wire))
            .map(PoolOwned)
            .map_err(D::Error::custom)
    }
}

/// Encodes `pool` into a MessagePack image byte vector.
pub(crate) fn to_vec(pool: &BufferPool) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    rmp_serde::to_vec(&PoolRef(pool))
}

/// Decodes a [`BufferPool`] from a MessagePack image byte slice.
#[cfg_attr(not(any(test, feature = "verification")), allow(dead_code))]
pub(crate) fn from_slice(bytes: &[u8]) -> Result<BufferPool, rmp_serde::decode::Error> {
    rmp_serde::from_slice::<PoolOwned>(bytes).map(|p| p.0)
}
