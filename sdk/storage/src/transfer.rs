//! Transfer regions, spans, links, unit layouts, and lent handoff records.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::handshake::{Child, ErrorKind, Scope};
use crate::quota::Quota;
use crate::records::{
    FabricHandle, HostStorage, Key, Location, Sharing, StorageRecord, TensorRecord,
};

/// Storage a transfer copies from or into, as its client names it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Region {
    /// The storage of the retained tensor `key`, which a scope of the
    /// caller's deployment holds. Offsets count from the tensor's first
    /// byte, and a copy reaches the tensor's own bytes alone (its elements'
    /// extent): a span or an exposure that reaches past them, into the other
    /// tensors packed in its storage, is refused. Only an exclusive tensor is
    /// written: a read-only tensor is immutable. A key with copies at
    /// several locations names the copy at `at`; `None` names the key's
    /// only copy.
    Tensor { key: Key, at: Option<Location> },
    /// Rank `rank`'s part of the host region `region` of the caller's deployment's buffer pool
    /// ([`Request::HostPart`](crate::protocol::Request::HostPart)); offsets count from unit 0, at
    /// `unit × bytes` for the part's bytes of a unit.
    Part { region: String, rank: u32 },
    /// A device allocation of another host that shares this host's NVLink
    /// fabric (multi-node NVLink): its 64-byte fabric handle, which the
    /// process that created the allocation exported, its GPU and size, and
    /// the byte offsets count from `offset`. The handle imports only while
    /// that process holds the allocation's creating handle: CUDA exports no
    /// fabric handle from an allocation imported through its POSIX
    /// descriptor, and a fabric handle stops importing once its creator
    /// released the creating handle or ended. Storage a Storage Server
    /// retains was created by its Transfer Server, which holds the creating
    /// handle until the server frees the storage. Copies import the handle
    /// into this host's Transfer Server.
    Fabric {
        handle: FabricHandle,
        gpu: [u8; 16],
        bytes: u64,
        offset: u64,
    },
    /// Storage of another host that this host's Transfer Server READs or WRITEs over `transport`
    /// (NIXL, or Mooncake Transfer Engine): `region`, a retained tensor or a host region's part of
    /// the caller's deployment, as a client of that host names it, at the Storage Server listening
    /// at `endpoint` (that server's [`Request::Status`](crate::protocol::Request::Status), `peer`).
    /// Offsets count as they do in `region`. A span's source lies on another host, and this host
    /// posts a READ, or its destination does, of a span whose source is this host's, and this host
    /// posts a WRITE; never both. That host's server checks each range the task copies against its
    /// region (a range it writes against a read-only tensor too) once the task runs, and its
    /// Transfer Server registers exactly those ranges with the transport, for reads alone unless
    /// the task writes them, so a region of another deployment, a span past its end or a write of a
    /// read-only tensor fails the task instead of refusing it.
    Remote {
        endpoint: String,
        region: Box<Region>,
        transport: hlse::kv::Transport,
    },
}

/// A contiguous byte range `[offset, offset + bytes)` within a storage region or buffer.
///
/// Unified byte-interval value type shared across transfer spans, exposures, and RDMA regions.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct ByteSpan {
    pub offset: u64,
    pub bytes: u64,
}

impl ByteSpan {
    /// Constructs a contiguous byte range `[offset, offset + bytes)`.
    pub const fn new(offset: u64, bytes: u64) -> Self {
        Self { offset, bytes }
    }

    /// Whether the range contains zero bytes.
    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// Exclusive end byte offset (`offset + bytes`), returning `None` on overflow.
    pub const fn checked_end(&self) -> Option<u64> {
        self.offset.checked_add(self.bytes)
    }

    /// Whether `other` lies completely inside `self`.
    pub const fn contains(&self, other: Self) -> bool {
        match (self.checked_end(), other.checked_end()) {
            (Some(end), Some(other_end)) => other.offset >= self.offset && other_end <= end,
            _ => false,
        }
    }
}

/// One copy of a transfer: `rows` rows of `bytes` bytes, row `r` from
/// `source_offset + r * source_pitch` of `source` to `destination_offset +
/// r * destination_pitch` of `destination`. One row copies `bytes` bytes
/// and its pitches are unused; rows at a pitch, each at least `bytes`, copy
/// a strided region as one span (a column of a row-major matrix, a part of
/// every expert's rows), which the Transfer Server runs as pitched copies.
/// The spans of a task run in no fixed order, so no span writes bytes
/// another span of the task reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span<S = Region, D = S> {
    pub source: S,
    pub source_offset: u64,
    pub destination: D,
    pub destination_offset: u64,
    pub bytes: u64,
    pub rows: u64,
    pub source_pitch: u64,
    pub destination_pitch: u64,
}

/// The rounds a task's spans copy in, in their order: the index of the first span of each round
/// after the first, increasing and within the spans. A round starts once every copy of the round
/// before it completed, so a copy plan whose rounds each give every link end one partner (the
/// rounds of a permutation decomposition) runs as planned instead of contending at an end the
/// free-running copies of several sources crowd. No index: one round, every span copying at once.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rounds(pub Vec<u32>);

impl Rounds {
    /// The round of each of `spans` spans: 0 before the first index, then one more at each.
    ///
    /// # Errors
    ///
    /// Fails when the indices do not increase strictly, or one is 0 or past the spans.
    pub fn of(&self, spans: usize) -> std::result::Result<Vec<u32>, String> {
        let increasing = self.0.windows(2).all(|pair| pair[0] < pair[1]);
        let within = self
            .0
            .iter()
            .all(|&start| start > 0 && (start as usize) < spans);
        if !increasing || !within {
            return Err(format!(
                "rounds starting at spans {:?} of {spans} do not increase within the spans",
                self.0
            ));
        }
        let mut rounds = Vec::with_capacity(spans);
        let mut round = 0;
        for index in 0..spans {
            if self.0.get(round as usize) == Some(&(index as u32)) {
                round += 1;
            }
            rounds.push(round);
        }
        Ok(rounds)
    }
}

/// The rounds of spans given the round of each span in their order: a round starts at each span
/// whose round differs from the one before it, so rounds that do not decrease (a manifest's
/// [`crate::manifest::BoundManifest::spans`], or any subsequence of them) keep their order, and
/// a round no span takes is no round.
impl FromIterator<u32> for Rounds {
    fn from_iter<I: IntoIterator<Item = u32>>(rounds: I) -> Self {
        let mut starts = Vec::new();
        let mut previous = None;
        for (index, round) in rounds.into_iter().enumerate() {
            if previous.is_some_and(|previous| previous != round) {
                starts.push(index as u32);
            }
            previous = Some(round);
        }
        Self(starts)
    }
}

impl<S, D> Span<S, D> {
    /// The bytes the span copies: its rows' bytes.
    pub fn copied(&self) -> u64 {
        self.bytes.saturating_mul(self.rows)
    }

    /// Returns a span with the same offsets, row dimensions, and pitches over new endpoints.
    pub fn with_ends<S2, D2>(&self, source: S2, destination: D2) -> Span<S2, D2> {
        Span {
            source,
            source_offset: self.source_offset,
            destination,
            destination_offset: self.destination_offset,
            bytes: self.bytes,
            rows: self.rows,
            source_pitch: self.source_pitch,
            destination_pitch: self.destination_pitch,
        }
    }

    /// Folds a 2D span whose rows are strictly contiguous on both sides
    /// (`rows > 1 && source_pitch == bytes && destination_pitch == bytes`) into a single
    /// contiguous row when `rows * bytes` does not overflow.
    pub fn folded_rows(&self) -> (u64, u64) {
        if self.rows > 1
            && self.bytes > 0
            && self.source_pitch == self.bytes
            && self.destination_pitch == self.bytes
            && let Some(total) = self.rows.checked_mul(self.bytes)
        {
            return (1, total);
        }
        (self.rows, self.bytes)
    }

    /// Contiguous bounding byte span touched on the source region (`None` on overflow).
    pub fn source_span(&self) -> Option<ByteSpan> {
        let len = if self.rows == 0 {
            0
        } else {
            self.rows
                .checked_sub(1)?
                .checked_mul(self.source_pitch)?
                .checked_add(self.bytes)?
        };
        Some(ByteSpan::new(self.source_offset, len))
    }

    /// Contiguous bounding byte span touched on the destination region (`None` on overflow).
    pub fn destination_span(&self) -> Option<ByteSpan> {
        let len = if self.rows == 0 {
            0
        } else {
            self.rows
                .checked_sub(1)?
                .checked_mul(self.destination_pitch)?
                .checked_add(self.bytes)?
        };
        Some(ByteSpan::new(self.destination_offset, len))
    }
}

/// The order in which the tasks on one link take their turns, highest
/// first. A link runs a chunk of the highest priority that has one, and the
/// tasks of one priority in the order they were submitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// What an epoch's promotion waits for: the data the in-flight requests
    /// wrote after the next epoch's store was warmed.
    Promotion,
    /// Warming the next epoch's store while the executing epoch runs: the
    /// pages the in-flight requests filled, copied ahead of the promotion.
    Warming,
    /// Weight moves and every other copy no promotion waits for.
    Background,
    /// What a request waits for at its admission: the pages a scheduler
    /// reads from another host's pools for a prompt. Such a load is short
    /// and bounded per request, so it ranks above a promotion, whose copies
    /// yield to it between chunks.
    Request,
}

impl Priority {
    /// The number of priorities.
    pub const COUNT: usize = 4;

    /// Every priority, highest first.
    pub const ORDER: [Priority; Self::COUNT] = [
        Priority::Request,
        Priority::Promotion,
        Priority::Warming,
        Priority::Background,
    ];

    /// The priority's position in [`Self::ORDER`]: 0 is the highest.
    pub fn rank(self) -> usize {
        match self {
            Priority::Request => 0,
            Priority::Promotion => 1,
            Priority::Warming => 2,
            Priority::Background => 3,
        }
    }
}

/// One end of a [`Link`]: host storage, the storage of one GPU, or storage of
/// another host.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkEnd {
    Host,
    /// The GPU with this UUID.
    Device {
        gpu: [u8; 16],
    },
    /// Storage of another host, which a READ reaches through the network
    /// adapters: the host whose Storage Server listens at `endpoint`, and
    /// there the GPU `gpu`, or host storage when `None`.
    Remote {
        endpoint: String,
        gpu: Option<[u8; 16]>,
    },
}

/// The path a copy takes, from the storage it reads to the storage it writes.
/// The Transfer Server copies by its host's calibration, which states each
/// link within the host and the rate of copies from another host into each
/// end here; it cuts copies into chunks by the bandwidth, and keeps a byte
/// budget per link.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Link {
    pub source: LinkEnd,
    pub destination: LinkEnd,
}

/// A change of links' byte budgets, which the head of the executing epoch
/// makes when its scheduler steps slow down while transfers run.
///
/// A link's budget is a share of its bandwidth, whole at first. The policy is part of this
/// interface, so the Transfer Server that applies it and every client that prepares around it read
/// one definition: a halving divides the share by two down to [`Throttle::FLOOR`], and a
/// restoration grows it back by [`Throttle::RESTORE_PER_SECOND`] of the bandwidth per second
/// until it is whole, so a head's once-a-second statistics see each step of the recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Throttle {
    /// Halve each link's budget, down to [`Throttle::FLOOR`]; a restoration under way stops.
    Halve,
    /// Raise each link's budget back to its bandwidth, by [`Throttle::RESTORE_PER_SECOND`] of it
    /// per second.
    Restore,
}

impl Throttle {
    /// The least share of its bandwidth a halved link keeps.
    pub const FLOOR: f64 = 1.0 / 64.0;

    /// The share of its bandwidth a restored link's budget regains per second.
    pub const RESTORE_PER_SECOND: f64 = 1.0 / 8.0;

    /// The halvings that take a whole budget to [`Throttle::FLOOR`].
    pub fn halvings_to_floor() -> u32 {
        // The floor is a power of two: its exponent is exact.
        (1.0 / Self::FLOOR).log2().ceil() as u32
    }

    /// The longest restoration: from [`Throttle::FLOOR`] back to the whole bandwidth.
    pub fn restoration() -> Duration {
        Duration::from_secs_f64((1.0 - Self::FLOOR) / Self::RESTORE_PER_SECOND)
    }
}

/// How a transfer task ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Every span was copied.
    Complete,
    /// The task was cancelled; its destinations hold any part of the spans.
    Cancelled,
    /// A span could not be copied, or the Transfer Server ended; its
    /// destinations hold any part of the spans. `failure` states why, and
    /// `message` tells it.
    Failed {
        failure: TaskFailure,
        message: String,
    },
    /// The Transfer Server did not see every copy of the task end: a copy with another host (a
    /// READ or a WRITE) neither completed nor was seen to stop, within its bound or after it
    /// failed, so it may still read the task's sources and write its destinations at any time.
    /// Whoever holds them keeps them out of use; `message` tells why.
    Lost { message: String },
}

/// Why a transfer task failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskFailure {
    /// A copy on this host failed: a mapping or registration of its storage,
    /// a GPU context or stream, or a READ the network or the other host
    /// failed.
    Copy,
    /// The Storage Server of another host a source lies on could not be
    /// reached, or its connection failed.
    Unreachable,
    /// Another host's Storage Server refused to expose a source, for the
    /// reason its error kind states.
    Refused { kind: ErrorKind },
    /// The Transfer Server ended while the task ran.
    Ended,
}

/// One allocation of the server's, as the server names it to its Transfer
/// Server, or an allocation of another host the Transfer Server imports.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    /// The storage the server numbers `storage`.
    Storage { storage: u64 },
    /// A device allocation of another host of the NVLink fabric, `bytes`
    /// long, on the GPU `gpu`, by its fabric handle.
    Fabric {
        handle: FabricHandle,
        gpu: [u8; 16],
        bytes: u64,
    },
    /// The region `region` of `deployment` at the Storage Server of another
    /// host listening at `endpoint`, as a [`Region::Remote`] names it: the
    /// Transfer Server has that server expose it over `transport`
    /// ([`Request::Expose`](crate::protocol::Request::Expose)) and READs or WRITEs it.
    Remote {
        endpoint: String,
        deployment: String,
        region: Box<Region>,
        transport: hlse::kv::Transport,
    },
}

/// A link's bandwidth as its host's calibration states it: a link within the
/// host, or a link from another host's storage, which the Transfer Server
/// reports once a task first copies over it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkBandwidth {
    pub link: Link,
    pub bytes_per_second: u64,
}

/// Pre-copy demand on one physical link: total bytes to move and an optional deadline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkDemand {
    pub link: Link,
    pub bytes: u64,
    pub deadline: Option<Duration>,
}

/// Planned bandwidth share in `[Throttle::FLOOR, 1.0]` for one link of a pre-copy task,
/// represented in parts per million (`1..=LinkShare::FULL`), enforced through the Transfer
/// Server's per-link token bucket alongside serving-step feedback ([`Throttle`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LinkShare {
    pub link: Link,
    /// Share of the link's calibrated bandwidth in parts per million (`1_000_000` = 100%).
    pub share_ppm: u32,
}

impl LinkShare {
    /// Full link bandwidth (100% share) in parts per million.
    pub const FULL: u32 = 1_000_000;

    /// Encodes a floating-point share in `[Throttle::FLOOR, 1.0]` into parts per million.
    pub fn from_share(link: Link, share: f64) -> Self {
        let clamped = share.clamp(Throttle::FLOOR, 1.0);
        let ppm = (clamped * Self::FULL as f64).round() as u32;
        Self {
            link,
            share_ppm: ppm.clamp(1, Self::FULL),
        }
    }

    /// Decodes the share as a fraction in `[Throttle::FLOOR, 1.0]`.
    pub fn share(&self) -> f64 {
        let raw = (self.share_ppm.min(Self::FULL) as f64) / (Self::FULL as f64);
        raw.clamp(Throttle::FLOOR, 1.0)
    }
}

/// What one end of a host sustains while it copies over all of its links at once, as its host's
/// calibration states it: a GPU's egress while it copies into every other GPU of the host that
/// it reaches, its ingress while every such GPU copies into it, and its duplex while both run
/// together; host storage's egress while it copies into every GPU, its ingress while every GPU
/// copies into it, and its duplex while both run together.
///
/// On a switched fabric (NVSwitch) the links of one GPU share its ports, so a GPU's egress and
/// ingress are less than the sum of its links' bandwidths, each measured alone ([`LinkBandwidth`]).
/// A copy manifest bounds the copies that leave an end by its egress and those that enter it by
/// its ingress, besides each link's own bandwidth (`crate::manifest::Request::ends`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndBandwidth {
    pub end: LinkEnd,
    /// Bytes per second leaving the end while it copies over all of its links at once.
    pub egress: u64,
    /// Bytes per second entering the end while all of its links copy into it at once.
    pub ingress: u64,
    /// Bytes per second leaving and entering the end together while it copies over all of its
    /// links in both directions at once.
    pub duplex: u64,
}

/// The platform descriptor reported by a host's hardware inventory ([`crate::hardware`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Platform {
    /// The platform's reported device product name.
    pub name: String,
    /// Whether the platform's pool structure has been measured by calibration on this host.
    pub validated: bool,
}

/// What shares the rate of a [`Pool`]: the host-interconnect hardware a pool's links cross.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum PoolKind {
    /// Shared host-interconnect budget for one OS NUMA node: every copy between host storage on
    /// that node and any GPU attached to it, in either direction, shares this budget.
    HostNode { numa_node: u32 },
    /// One GPU's bidirectional host port: its copies into and out of host storage together.
    HostPort { gpu: [u8; 16] },
}

/// Links of one host whose copies share one rate beyond what each link and each end sustains
/// alone ([`LinkBandwidth`], [`EndBandwidth`]): a budget that spans several ends, which no end's
/// egress, ingress or duplex states. Shared host pools are derived from OS NUMA affinity
/// ([`crate::hardware::host_link_pools`]); calibration measures each pool's rate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Pool {
    pub kind: PoolKind,
    /// The links that share the rate, each from the storage a copy reads to the one it writes.
    pub links: Vec<Link>,
}

/// A pool's rate as the host's calibration measured it: the bytes per second of every link of
/// the pool copying at once.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolBandwidth {
    pub pool: Pool,
    pub bytes_per_second: u64,
}

/// A class of links within one host whose copies run on the same kind of engine path: the
/// rate pitched copies reach on one of them is the rate they reach on the others
/// ([`RowBandwidth`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkClass {
    /// A GPU's storage to itself.
    Within,
    /// One GPU's storage to another GPU's of the host.
    Peer,
    /// Host storage to a GPU.
    HostToDevice,
    /// A GPU to host storage.
    DeviceToHost,
}

impl LinkClass {
    /// The class of the link from `source` to `destination`; `None` for host storage to itself
    /// and for a link from another host, whose copies are not pitched copies of this host's
    /// copy engines.
    pub fn of(source: &LinkEnd, destination: &LinkEnd) -> Option<Self> {
        match (source, destination) {
            (LinkEnd::Device { gpu: from }, LinkEnd::Device { gpu: into }) if from == into => {
                Some(Self::Within)
            }
            (LinkEnd::Device { .. }, LinkEnd::Device { .. }) => Some(Self::Peer),
            (LinkEnd::Host, LinkEnd::Device { .. }) => Some(Self::HostToDevice),
            (LinkEnd::Device { .. }, LinkEnd::Host) => Some(Self::DeviceToHost),
            _ => None,
        }
    }
}

/// How fast a class of links copies rows at a pitch, as the host's calibration timed it on one
/// link of the class: the rate of whole chunks (`contiguous`), and for each row width it timed
/// the rate of a pitched copy of rows of that width, each row twice its width after the last
/// (one row of every two, as a head of two or a half of a row-split matrix lies). A copy
/// engine's pitched copy moves a short row at a fraction of the link's rate: each row is a
/// descriptor of its own, so the rate grows with the row until the link bounds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowBandwidth {
    pub class: LinkClass,
    /// Bytes per second of contiguous copies of the class's timed link.
    pub contiguous: u64,
    /// `(row bytes, bytes per second)` of pitched copies, by increasing row width.
    pub rows: Vec<(u64, u64)>,
}

impl RowBandwidth {
    /// The share of a link's contiguous rate a pitched copy of rows of `row_bytes` reaches, in
    /// `(0, 1]`: between two timed widths interpolated linearly in the logarithm of the width;
    /// below the narrowest, that width's share scaled down in proportion to the row, since a
    /// row costs its descriptor whatever its bytes; at or above the widest, the widest's share.
    /// One when nothing was timed.
    pub fn efficiency(&self, row_bytes: u64) -> f64 {
        let contiguous = self.contiguous as f64;
        let share = |rate: u64| (rate as f64 / contiguous).clamp(f64::MIN_POSITIVE, 1.0);
        let (Some(&(narrowest, narrow_rate)), Some(&(widest, wide_rate))) =
            (self.rows.first(), self.rows.last())
        else {
            return 1.0;
        };
        if self.contiguous == 0 {
            return 1.0;
        }
        let row = row_bytes.max(1);
        if row <= narrowest {
            return (share(narrow_rate) * row as f64 / narrowest as f64).max(f64::MIN_POSITIVE);
        }
        if row >= widest {
            return share(wide_rate);
        }
        let (log, point) = (
            (row as f64).log2(),
            self.rows.partition_point(|(w, _)| *w <= row),
        );
        let ((low, low_rate), (high, high_rate)) = (self.rows[point - 1], self.rows[point]);
        let (low_log, high_log) = ((low as f64).log2(), (high as f64).log2());
        let fraction = (log - low_log) / (high_log - low_log);
        share(low_rate) + fraction * (share(high_rate) - share(low_rate))
    }
}

/// The rate of NIXL READs from another host into one end of this host, host storage or a GPU,
/// as its host's calibration timed them through the host's RDMA ports (`calibrate --reads`).
/// A copy manifest copies a weight from another host's GPU into a GPU here at this rate until
/// the Transfer Server reported the rate of a copy over that link itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadBandwidth {
    pub destination: LinkEnd,
    /// Bytes per second of READs long enough that their fixed cost does not count.
    pub bytes_per_second: u64,
}

/// A range of storage a Transfer Server registered with its NIXL agent, as a
/// peer's READ names it: NIXL finds the registration in the agent's
/// metadata by the range's key, address and length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registration {
    /// Host storage, or the GPU with this UUID, of the registering host.
    pub end: LinkEnd,
    /// The key the agent registered the range under, which no other
    /// registration of the agent takes, so that a peer that loaded the
    /// metadata of a registration since undone at the same address does not
    /// mistake it for this one.
    pub key: u64,
    /// The address of the range's first byte in the registering process.
    pub address: u64,
    /// The range's length in bytes.
    pub bytes: u64,
    /// The fabric handle of the device allocation the range lies in, when
    /// the server's record names one ([`StorageRecord::fabric`]): a reader whose
    /// GPU imports it copies the range over the NVLink fabric rather than
    /// READ it.
    pub fabric: Option<FabricExport>,
}

/// A byte range of a region another host's Transfer Server copies, as its exposure names it
/// ([`Request::Expose`](crate::protocol::Request::Expose)): `bytes` from byte `offset` of `region`,
/// a retained tensor or a host region's part of this host, its offsets counted as a span's are.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Extent {
    pub region: Region,
    pub offset: u64,
    pub bytes: u64,
}

impl Extent {
    /// The contiguous byte span `[offset, offset + bytes)` within `region`.
    pub const fn byte_span(&self) -> ByteSpan {
        ByteSpan::new(self.offset, self.bytes)
    }
}

/// A byte range the server has its Transfer Server register for one exposure
/// ([`Event::Register`](crate::protocol::Event::Register)): `bytes` from byte `offset` of
/// `allocation`, an allocation given before.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Exposed {
    pub allocation: Allocation,
    pub offset: u64,
    pub bytes: u64,
}

impl Exposed {
    /// The contiguous byte span `[offset, offset + bytes)` within `allocation`.
    pub const fn byte_span(&self) -> ByteSpan {
        ByteSpan::new(self.offset, self.bytes)
    }
}

/// A device allocation's fabric handle, as an exposure names it: the
/// allocation's length, which an import maps whole, and the offset of the
/// exposed range's first byte in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FabricExport {
    pub handle: FabricHandle,
    pub bytes: u64,
    pub offset: u64,
}

/// Where one run of a buffer pool region's units lies in one rank, for one
/// field of a unit: for each unit `u` in `first..first + count`, `bytes`
/// bytes at `offset + (u - first) * bytes` of the retained exclusive tensor
/// `key` at `location`. This is the content of a rank's cache plane run
/// (`engine::storage::pool::info::CachePlaneRun`), with the GPU stated as the location.
///
/// A unit is not one byte range: its value planes, flags, scales and state
/// planes are fields of their own. The runs of one field hold that field's
/// bytes of every unit once, and two ranks of one layout name the same
/// fields at the same bytes per unit, so a unit copies between them field
/// by field, from the run of one holding the unit to the run of the other.
/// A field is named by what a unit holds, never by its region: a crossing
/// (`crate::runtime::Request::Replicate`) copies a unit from one region into
/// another (one rank's product buffer into another's), reading for each
/// field the destination's runs name the source's run of that field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRun {
    pub field: String,
    pub key: Key,
    pub location: Location,
    pub first: u32,
    pub count: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// The fields of a KV region's unit, as a rank names its [`UnitRun`]s: each storage holds the
/// cells of every column, field `{name}/{column}` being one column's cells, one per unit.
pub mod planes {
    /// The key and the value planes: a cell is one layer's `[block_size, kv_heads, head_dim]`
    /// of one page, row-major, the rank's heads `kv_head_offset ..` of the layer's.
    pub const VALUES: [&str; 2] = ["prefix_cache.key.values", "prefix_cache.value.values"];
    /// Whether a plane was written: one byte a cell.
    pub const FLAGS: [&str; 2] = [
        "prefix_cache.key.initialized",
        "prefix_cache.value.initialized",
    ];
    /// The FP8 scale of a plane: one F32 a cell, over the rank's heads of the plane.
    pub const SCALES: [&str; 2] = ["prefix_cache.key.scale", "prefix_cache.value.scale"];
    /// The index keys a layer keeps beside its keys and values, which every rank holds whole.
    pub const INDEX_KEYS: &str = "prefix_cache.index_key.values";

    /// The field of column `column` of the storage `name`.
    pub fn field(name: &str, column: u32) -> String {
        format!("{name}/{column}")
    }
}

/// How one rank lays out its part of a KV region ([`Request::Place`](crate::protocol::Request::Place)):
/// what a handoff between replicas of any two layouts copies a block by. A device arena's pages lie
/// inside units at offsets their allocator chose; `paged` states each class's blocks in the copy
/// manifest's vocabulary (from version 49): a block's parts, the logical tensors their entries
/// hold, and where an E4M3 part's scales lie. A running request's pages and states, a lend's and a
/// prefill handoff's alike, are copied through one copy manifest computed from both sides' layouts
/// (`crate::manifest::pages`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitLayout {
    /// Per class of the arena whose every field the rank describes, its block; a class it does
    /// not describe moves only between replicas of one layout.
    #[serde(default)]
    pub paged: Vec<ArenaClass>,
}

/// The block of an arena class on one rank, in the order the session's class states its pages
/// (`runtime::Class::pages`: one page, the block).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaClass {
    /// The class, as the session's layout numbers it.
    pub class: u8,
    /// The request positions one block of an appended class holds (the block size): a part of
    /// `per_page` entries holds `positions / per_page` consecutive positions an entry, so the
    /// entries of the positions below an import's top are exactly known, and a request's blocks
    /// are its consecutive entries. Zero for an overwritten class, whose every block is one state
    /// of its own.
    pub positions: u64,
    pub pages: Vec<ArenaPage>,
    /// Where the scales of each E4M3 part lie: the rank's scale plane of it.
    pub scales: Vec<ScalePlane>,
}

impl ArenaClass {
    /// Whether a block holds a request's positions (an appended context) rather than one state.
    pub fn appended(&self) -> bool {
        self.positions > 0
    }
}

/// One page of an arena class on one rank: its bytes, as its allocator places them, and the parts
/// of them that hold the model's fields, each from its offset in the page. Bytes no part holds
/// are padding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaPage {
    pub bytes: u64,
    pub parts: Vec<crate::manifest::pages::Part>,
}

/// Where the scales of an E4M3 part of every block of a class lie on one rank: the part of the
/// block at byte `page` of the arena has its F32 scale at byte `4 · ((page + offset) / align)` of
/// the retained tensor `key` at `location`. A scale plane holds one scale per index of its
/// alignment; the parts of one block that use one plane (a field's part of each layer's page) lie
/// at other `offset`s of the block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalePlane {
    /// The part, by its index among a page's parts.
    pub part: u32,
    pub key: Key,
    pub location: Location,
    pub offset: u64,
    pub align: u64,
}

/// The blocks a lent owner holds ([`Request::Borrow`](crate::protocol::Request::Borrow)) and where
/// the ranks of its group hold their units: per class and position, the block's pages by the names
/// of their regions; per rank part, its place of the region those pages lie in, with the layout of
/// its pages a copy manifest of the import states.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lent {
    pub ranks: Vec<LentRank>,
    pub pages: Vec<(u8, u32, Vec<NamedPage>)>,
}

/// A page by the name of its region: the region, its first byte and its bytes, counted in one
/// rank's part of the region (a page of an arena region lies inside a unit, at any offset its
/// allocator chose).
pub type NamedPage = (String, u64, u64);

/// Where one rank of a lent owner's group holds its part of the units of a region: on the host
/// whose Storage Server listens at `endpoint` (`None` for the host that responds), in the runs
/// it placed there, laid out as `layout` states. When the lent pages lie in a host region of
/// that host's pool (swapped out or transferred to the importing epoch), `host_part` names that
/// host region so the importing host's planner exposes `Region::Part { region, rank: part }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LentRank {
    pub region: String,
    pub part: u32,
    pub endpoint: Option<String>,
    pub runs: Vec<UnitRun>,
    pub layout: Option<UnitLayout>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_part: Option<String>,
}

/// The device storage the Transfer Server's CUDA context takes on one GPU,
/// as NVML attributes it to the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBytes {
    pub gpu: [u8; 16],
    pub bytes: u64,
}

impl From<Location> for LinkEnd {
    /// The end of a link a copy of storage at `location` runs over: its GPU, or host storage.
    fn from(location: Location) -> Self {
        match location {
            Location::Device { gpu } => Self::Device { gpu },
            Location::Host { .. } => Self::Host,
        }
    }
}

/// The tensors a [`Request::Get`](crate::protocol::Request::Get) found, over `storages`, which they
/// name by index, and the keys it did not find.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tensors {
    pub tensors: Vec<TensorRecord>,
    pub storages: Vec<StorageRecord>,
    pub missing: Vec<Key>,
}

/// The quotas a [`Request::Quota`](crate::protocol::Request::Quota) or a
/// [`Request::Usage`](crate::protocol::Request::Usage) names, what the host admits of new host
/// storage, and, for a [`Request::Usage`](crate::protocol::Request::Usage), what the tasks of the
/// asking deployment copied, by priority.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub quotas: Vec<Quota>,
    pub host: HostStorage,
    pub tasks: Vec<TaskTotal>,
}

/// What a server holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listing {
    pub tensors: Vec<TensorListing>,
    /// Bytes of device storages per GPU (by UUID) and per scope that holds a
    /// tensor in them; a storage shared by scopes counts for each.
    pub device_bytes: Vec<ScopeBytes>,
    /// Bytes of host storages, per scope.
    pub host_bytes: Vec<ScopeBytes>,
    /// The deployments claimed, and whether their head is connected.
    pub deployments: Vec<DeploymentListing>,
    /// Whether the Mooncake connector is connected.
    pub connector: bool,
    /// The child processes the server runs, as their supervisor sees them.
    pub children: Vec<ChildListing>,
    /// The Transfer Server, while it is connected.
    pub transfer: Option<TransferListing>,
    /// Every deployment's quota of every GPU the server reserves.
    pub quotas: Vec<Quota>,
    /// The buffer pool of every deployment that opened a session.
    pub buffer_pools: Vec<BufferPoolListing>,
}

/// A child process of the server, its Mooncake connector or its Transfer Server, in a
/// [`Listing`]: the server starts it again when it ends, waiting the longer the more often it
/// ended in a row without connecting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildListing {
    pub child: Child,
    /// The running process.
    pub pid: Option<u32>,
    /// How many processes in a row ended before they connected.
    pub failures: u32,
    /// How the last process ended (its exit status), once one did.
    pub ended: Option<String>,
    /// While none runs, the time until the next starts, in milliseconds.
    pub restart_in_ms: Option<u64>,
}

pub use hlse_core::storage::{
    BlockCount, BlockState, BufferPoolListing, CopyListing, GroupListing, Waiting,
};

/// Measured link, endpoint, remote-read, shared-pool, and pitched-row bandwidths of a host.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bandwidths {
    /// The links a host's calibration states, and those from other hosts a task copied over;
    /// empty until reported.
    #[serde(default)]
    pub links: Vec<LinkBandwidth>,
    /// What each end of the host sustains over all of its links at once, as its calibration
    /// states it; empty until reported.
    #[serde(default)]
    pub ends: Vec<EndBandwidth>,
    /// The rate of remote READs from another host into each end of the host, as its calibration
    /// states it; empty until reported, and for a host whose deployment spans no other host.
    #[serde(default)]
    pub reads: Vec<ReadBandwidth>,
    /// The rate of each pool of links of the host that share one rate across ends, as its
    /// calibration measured it; empty until reported.
    #[serde(default)]
    pub pools: Vec<PoolBandwidth>,
    /// The rate pitched copies reach on each class of links of the host, by row width, as its
    /// calibration timed them; empty until reported.
    #[serde(default)]
    pub rows: Vec<RowBandwidth>,
}

/// The Transfer Server in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferListing {
    /// Its process id.
    pub pid: i32,
    /// The host's measured link, end, remote-read, pool, and pitched-row bandwidths; empty until
    /// reported.
    #[serde(default)]
    pub bandwidths: Bandwidths,
    /// The fixed cost of one task, in nanoseconds: the time from a task's hand-off to the
    /// Transfer Server to the server's handling of its end, of a one-page copy between host
    /// storages the server timed once this Transfer Server reported its links; `None` until
    /// it did (from version 46). A task pays it once however many links it copies over.
    #[serde(default)]
    pub task_ns: Option<u64>,
    /// The platform its host's hardware plugin describes; `None` for a host whose GPUs no
    /// plugin describes, and until it reported its links (from version 49).
    #[serde(default)]
    pub platform: Option<Platform>,
    /// The device storage its CUDA context takes on each GPU it uses.
    pub contexts: Vec<ContextBytes>,
    /// The tasks it runs.
    pub tasks: Vec<TaskListing>,
}

/// One transfer task in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskListing {
    pub task: u64,
    pub deployment: String,
    /// The update a head's task serves; `None` for a task the Storage Server runs for itself.
    pub update: Option<u64>,
    pub priority: Priority,
    /// The bytes of all its spans.
    pub bytes: u64,
    /// The bytes copied so far.
    pub copied: u64,
    /// Whether it is being cancelled.
    pub cancelled: bool,
}

/// What the transfer tasks of one deployment at one priority copied on a
/// host since its Storage Server started (a restart in place passes the totals
/// over): the tasks the deployment's heads and workers submitted and the
/// weight moves the server made for it, ended or running.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskTotal {
    pub priority: Priority,
    /// The bytes of every span of the tasks submitted.
    pub bytes: u64,
    /// The bytes of them copied so far: those of every task that ended,
    /// cancelled or failed ones included, and the progress the running
    /// ones reported.
    pub copied: u64,
}

/// One retained tensor in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorListing {
    pub key: Key,
    pub name: String,
    pub scopes: Vec<Scope>,
    /// The `(scope, epoch)` pairs that retain the tensor.
    pub retainers: Vec<Retainer>,
    pub location: Location,
    /// Bytes of the tensor's storage.
    pub storage_bytes: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub access: Sharing,
    /// The process id of the tensor's writer, for an exclusive tensor that
    /// has one.
    pub writer: Option<i32>,
    /// The epoch of its deployment that published the tensor (from version 48).
    #[serde(default)]
    pub publisher: u64,
    /// Whether the publishing epoch is private to the server: claimed and not published yet, or
    /// discarded. A get grants such a tensor to that epoch's processes alone, so no other epoch
    /// maps it ([`Self::maps_in`]). False in a listing of a server before version 48, which
    /// states no publication.
    #[serde(default)]
    pub private: bool,
}

impl TensorListing {
    /// Whether a process of `epoch` of the tensor's deployment maps the tensor: whether the
    /// server's get grants it to that process. An epoch maps what it published itself and what
    /// every epoch that is not private published, so a listing names more tensors than an epoch
    /// may map, and what an epoch counts as retained for its own use is what it maps.
    pub fn maps_in(&self, epoch: u64) -> bool {
        !self.private || self.publisher == epoch
    }
}

/// Storage bytes one scope of one epoch holds on one location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeBytes {
    /// The GPU's UUID for device bytes; `None` for host bytes.
    pub gpu: Option<[u8; 16]>,
    pub scope: Scope,
    /// The epoch whose scope holds the bytes.
    pub epoch: u64,
    pub bytes: u64,
}

/// One use that keeps a tensor: a scope of one epoch.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Retainer {
    pub scope: Scope,
    pub epoch: u64,
}

/// One `(epoch, claimant, scope)` entry currently retained in a deployment's ledger on the Storage
/// Server, exported in [`DeploymentListing::claimed`] so a node daemon can reconcile its local GPU
/// retention table against the server's authoritative state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ClaimedScope {
    pub epoch: u64,
    pub claimant: crate::Claimant,
    pub scope: Scope,
}

/// One claimed deployment in a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeploymentListing {
    pub deployment: String,
    pub head_connected: bool,
    /// Authoritative `(epoch, claimant, scope)` claims currently retained by the server's ledger.
    #[serde(default)]
    pub claimed: Vec<ClaimedScope>,
}

/// One weights manifest a host retains, read from its host storage
/// (`crate::manifest::weights::NAME`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightsManifest {
    pub key: Key,
    pub text: String,
}

/// The shared tensors and weights manifests one host retains for a deployment, as
/// [`Request::PeerWeights`] and [`Request::Weights`] return them.
///
/// [`Request::PeerWeights`]: crate::protocol::Request::PeerWeights
/// [`Request::Weights`]: crate::protocol::Request::Weights
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedWeights {
    /// Every shared tensor of the deployment retained on that host (device weights and host
    /// weights manifests).
    pub tensors: Vec<TensorListing>,
    /// The UTF-8 texts of the deployment's retained weights manifests on that host, each keyed
    /// by its tensor key.
    pub manifests: Vec<WeightsManifest>,
}

#[cfg(test)]
mod tests {
    use super::{Allocation, Rounds, Span};

    /// Each span takes the round its index falls in; no index is one round; indices that do not
    /// increase strictly within the spans are refused.
    #[test]
    fn spans_take_the_round_their_index_falls_in() {
        assert_eq!(Rounds::default().of(3).unwrap(), vec![0, 0, 0]);
        assert_eq!(Rounds(vec![1, 3]).of(5).unwrap(), vec![0, 1, 1, 2, 2]);
        for refused in [vec![0], vec![2, 2], vec![3, 1], vec![5]] {
            assert!(Rounds(refused.clone()).of(5).is_err(), "{refused:?}");
        }
    }

    /// Spans kept from rounds that do not decrease start a round wherever the kept round
    /// changes, so a round none of them takes is no round, and the rounds read back.
    #[test]
    fn the_rounds_of_kept_spans_start_where_their_round_changes() {
        let kept: Rounds = [0, 0, 2, 2, 2, 5].into_iter().collect();
        assert_eq!(kept, Rounds(vec![2, 5]));
        assert_eq!(kept.of(6).unwrap(), vec![0, 0, 1, 1, 1, 2]);
        assert_eq!([3, 3].into_iter().collect::<Rounds>(), Rounds::default());
    }

    /// Generic `Span<Allocation>` keeps identical MessagePack named-field wire encoding and
    /// preserves row shape across endpoint rewrites and contiguous 2D folding.
    #[test]
    fn generic_span_preserves_wire_fields_and_folds_contiguous_rows() {
        let span = Span {
            source: Allocation::Storage { storage: 7 },
            source_offset: 64,
            destination: Allocation::Storage { storage: 9 },
            destination_offset: 128,
            bytes: 256,
            rows: 4,
            source_pitch: 256,
            destination_pitch: 256,
        };
        let encoded = service::msgpack::encode(&span).unwrap();
        let decoded: Span<Allocation> = service::msgpack::decode(&encoded).unwrap();
        assert_eq!(decoded, span);
        assert_eq!(span.folded_rows(), (1, 1024));

        let strided = Span {
            destination_pitch: 512,
            ..span.with_ends(1u32, 2u64)
        };
        assert_eq!(strided.source, 1u32);
        assert_eq!(strided.destination, 2u64);
        assert_eq!(strided.folded_rows(), (4, 256));
    }
}
