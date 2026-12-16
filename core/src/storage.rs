//! Pure buffer-pool queue-pair records, version windows, and state listings.
//!
//! Queue-pair records use hand-written little-endian `encode` / `decode` functions with zero
//! external dependencies.

use std::fmt;

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

#[cfg(verus_keep_ghost)]
use crate::collections::spec_mix64;
use crate::collections::{TableKey, mix64};
use crate::key::Key;

mod completions;
mod encoding;
mod reader;
mod requests;

pub use requests::number;
// The parts' specification items, public where they were; erased outside Verus.
#[cfg(verus_keep_ghost)]
pub use {completions::*, encoding::*, requests::*};
use {encoding::*, reader::*, requests::*};

verus! {

/// Little-endian 2-byte encoding of a `u16`.
#[verifier::opaque]
pub open spec fn spec_u16_to_le_bytes(x: u16) -> Seq<u8> {
    seq![(x & 0xff) as u8, ((x >> 8) & 0xff) as u8]
}

/// Little-endian decoding of a 2-byte sequence to `u16`.
#[verifier::opaque]
pub open spec fn spec_u16_from_le_bytes(s: Seq<u8>) -> u16 {
    (s[0] as u16) | ((s[1] as u16) << 8)
}

/// Little-endian 4-byte encoding of a `u32`.
#[verifier::opaque]
pub open spec fn spec_u32_to_le_bytes(x: u32) -> Seq<u8> {
    seq![
        (x & 0xff) as u8,
        ((x >> 8) & 0xff) as u8,
        ((x >> 16) & 0xff) as u8,
        ((x >> 24) & 0xff) as u8,
    ]
}

/// Little-endian decoding of a 4-byte sequence to `u32`.
#[verifier::opaque]
pub open spec fn spec_u32_from_le_bytes(s: Seq<u8>) -> u32 {
    (s[0] as u32) | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | ((s[3] as u32) << 24)
}

/// Little-endian 8-byte encoding of a `u64`.
#[verifier::opaque]
pub open spec fn spec_u64_to_le_bytes(x: u64) -> Seq<u8> {
    seq![
        (x & 0xff) as u8,
        ((x >> 8) & 0xff) as u8,
        ((x >> 16) & 0xff) as u8,
        ((x >> 24) & 0xff) as u8,
        ((x >> 32) & 0xff) as u8,
        ((x >> 40) & 0xff) as u8,
        ((x >> 48) & 0xff) as u8,
        ((x >> 56) & 0xff) as u8,
    ]
}

/// Little-endian decoding of an 8-byte sequence to `u64`.
#[verifier::opaque]
pub open spec fn spec_u64_from_le_bytes(s: Seq<u8>) -> u64 {
    (s[0] as u64)
        | ((s[1] as u64) << 8)
        | ((s[2] as u64) << 16)
        | ((s[3] as u64) << 24)
        | ((s[4] as u64) << 32)
        | ((s[5] as u64) << 40)
        | ((s[6] as u64) << 48)
        | ((s[7] as u64) << 56)
}

proof fn lemma_u16_from_to_le(s: Seq<u8>)
    requires
        s.len() == 2,
    ensures
        spec_u16_to_le_bytes(spec_u16_from_le_bytes(s)) =~= s,
{
    reveal(spec_u16_to_le_bytes);
    reveal(spec_u16_from_le_bytes);
    let s0 = s[0];
    let s1 = s[1];
    let x = (s0 as u16) | ((s1 as u16) << 8);
    assert((x & 0xff) as u8 == s0 && ((x >> 8) & 0xff) as u8 == s1) by (bit_vector)
        requires
            x == ((s0 as u16) | ((s1 as u16) << 8)),
;
}

proof fn lemma_u32_from_to_le(s: Seq<u8>)
    requires
        s.len() == 4,
    ensures
        spec_u32_to_le_bytes(spec_u32_from_le_bytes(s)) =~= s,
{
    reveal(spec_u32_to_le_bytes);
    reveal(spec_u32_from_le_bytes);
    let s0 = s[0];
    let s1 = s[1];
    let s2 = s[2];
    let s3 = s[3];
    let x = (s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 16) | ((s3 as u32) << 24);
    assert(
        (x & 0xff) as u8 == s0
            && ((x >> 8) & 0xff) as u8 == s1
            && ((x >> 16) & 0xff) as u8 == s2
            && ((x >> 24) & 0xff) as u8 == s3
    ) by (bit_vector)
        requires
            x == ((s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 16) | ((s3 as u32) << 24)),
;
}

proof fn lemma_u64_to_from_le(x: u64)
    ensures
        spec_u64_to_le_bytes(x).len() == 8,
        spec_u64_from_le_bytes(spec_u64_to_le_bytes(x)) == x,
{
    reveal(spec_u64_to_le_bytes);
    reveal(spec_u64_from_le_bytes);
    let b0 = (x & 0xff) as u8;
    let b1 = ((x >> 8) & 0xff) as u8;
    let b2 = ((x >> 16) & 0xff) as u8;
    let b3 = ((x >> 24) & 0xff) as u8;
    let b4 = ((x >> 32) & 0xff) as u8;
    let b5 = ((x >> 40) & 0xff) as u8;
    let b6 = ((x >> 48) & 0xff) as u8;
    let b7 = ((x >> 56) & 0xff) as u8;
    assert(
        ((b0 as u64)
            | ((b1 as u64) << 8)
            | ((b2 as u64) << 16)
            | ((b3 as u64) << 24)
            | ((b4 as u64) << 32)
            | ((b5 as u64) << 40)
            | ((b6 as u64) << 48)
            | ((b7 as u64) << 56)) == x
    ) by (bit_vector)
        requires
            b0 == (x & 0xff) as u8,
            b1 == ((x >> 8) & 0xff) as u8,
            b2 == ((x >> 16) & 0xff) as u8,
            b3 == ((x >> 24) & 0xff) as u8,
            b4 == ((x >> 32) & 0xff) as u8,
            b5 == ((x >> 40) & 0xff) as u8,
            b6 == ((x >> 48) & 0xff) as u8,
            b7 == ((x >> 56) & 0xff) as u8,
;
}

proof fn lemma_u64_from_to_le(s: Seq<u8>)
    requires
        s.len() == 8,
    ensures
        spec_u64_to_le_bytes(spec_u64_from_le_bytes(s)) =~= s,
{
    reveal(spec_u64_to_le_bytes);
    reveal(spec_u64_from_le_bytes);
    let s0 = s[0];
    let s1 = s[1];
    let s2 = s[2];
    let s3 = s[3];
    let s4 = s[4];
    let s5 = s[5];
    let s6 = s[6];
    let s7 = s[7];
    let x = (s0 as u64)
        | ((s1 as u64) << 8)
        | ((s2 as u64) << 16)
        | ((s3 as u64) << 24)
        | ((s4 as u64) << 32)
        | ((s5 as u64) << 40)
        | ((s6 as u64) << 48)
        | ((s7 as u64) << 56);
    assert(
        (x & 0xff) as u8 == s0
            && ((x >> 8) & 0xff) as u8 == s1
            && ((x >> 16) & 0xff) as u8 == s2
            && ((x >> 24) & 0xff) as u8 == s3
            && ((x >> 32) & 0xff) as u8 == s4
            && ((x >> 40) & 0xff) as u8 == s5
            && ((x >> 48) & 0xff) as u8 == s6
            && ((x >> 56) & 0xff) as u8 == s7
    ) by (bit_vector)
        requires
            x == ((s0 as u64)
                | ((s1 as u64) << 8)
                | ((s2 as u64) << 16)
                | ((s3 as u64) << 24)
                | ((s4 as u64) << 32)
                | ((s5 as u64) << 40)
                | ((s6 as u64) << 48)
                | ((s7 as u64) << 56)),
;
}

/// A window of interface versions from `oldest` to `newest` (both inclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(try_from = "VersionsWire"))]
pub struct Versions {
    oldest: u32,
    newest: u32,
}

impl Versions {
    /// Structural invariant: versions start at 1 and `oldest <= newest`.
    pub closed spec fn wf(self) -> bool {
        self.oldest > 0 && self.oldest <= self.newest
    }

    /// Oldest version in the window (spec).
    pub closed spec fn spec_oldest(self) -> u32 {
        self.oldest
    }

    /// Newest version in the window (spec).
    pub closed spec fn spec_newest(self) -> u32 {
        self.newest
    }

    /// Whether `version` lies in the window (spec).
    pub open spec fn spec_speaks(self, version: u32) -> bool {
        self.spec_oldest() <= version && version <= self.spec_newest()
    }

    /// Window from `oldest` to `newest` (inclusive).
    pub const fn new(oldest: u32, newest: u32) -> (res: Self)
        requires
            oldest > 0,
            oldest <= newest,
        ensures
            res.wf(),
            res.spec_oldest() == oldest,
            res.spec_newest() == newest,
    {
        assert!(oldest > 0, "versions start at 1");
        assert!(
            oldest <= newest,
            "a window's oldest version is not above its newest"
        );
        Self { oldest, newest }
    }

    /// Window of a single version.
    pub const fn one(version: u32) -> (res: Self)
        requires
            version > 0,
        ensures
            res.wf(),
            res.spec_oldest() == version,
            res.spec_newest() == version,
    {
        Self::new(version, version)
    }

    /// Window stated by `(oldest, newest)` where `newest == 0` means `oldest` alone.
    pub fn stated(oldest: u32, newest: u32) -> (res: Option<Self>)
        ensures
            ({
                let effective = if newest == 0 { oldest } else { newest };
                if oldest > 0 && oldest <= effective {
                    res.is_some()
                        && res.unwrap().wf()
                        && res.unwrap().spec_oldest() == oldest
                        && res.unwrap().spec_newest() == effective
                } else {
                    res.is_none()
                }
            }),
    {
        let effective = if newest == 0 { oldest } else { newest };
        if oldest > 0 && oldest <= effective {
            Some(Self {
                oldest,
                newest: effective,
            })
        } else {
            None
        }
    }

    /// Oldest version in the window.
    pub const fn oldest(self) -> (res: u32)
        ensures
            res == self.spec_oldest(),
    {
        self.oldest
    }

    /// Newest version in the window.
    pub const fn newest(self) -> (res: u32)
        ensures
            res == self.spec_newest(),
    {
        self.newest
    }

    /// Whether `version` lies in the window.
    pub const fn speaks(self, version: u32) -> (res: bool)
        ensures
            res <==> self.spec_speaks(version),
    {
        self.oldest <= version && version <= self.newest
    }

    /// Newest version spoken by both windows, or `None` if disjoint.
    pub fn agree(self, other: Self) -> (res: Option<u32>)
        ensures
            match res {
                Some(v) => {
                    &&& self.spec_speaks(v)
                    &&& other.spec_speaks(v)
                    &&& forall|w: u32| self.spec_speaks(w) && other.spec_speaks(w) ==> w <= v
                }
                None => forall|w: u32| !(self.spec_speaks(w) && other.spec_speaks(w)),
            },
    {
        let hi = if self.newest < other.newest {
            self.newest
        } else {
            other.newest
        };
        let lo = if self.oldest > other.oldest {
            self.oldest
        } else {
            other.oldest
        };
        if hi >= lo {
            Some(hi)
        } else {
            None
        }
    }
}

/// The versions of the buffer-pool runtime interface this build speaks: 21 through 25.
/// 21 replaces `Request::Import::push` with `follow: bool` and adds `Completion::Followed` for
/// streaming block-by-block follow transfers. 22 adds the swap of a lent owner's blocks to host
/// memory (`Request::SwapOut`, record 29). 23 adds a host store that names the reservation it
/// takes its units from (`Request::Store::reservation`, record 30), the eviction of host copies
/// the scheduler forgot (`Request::EvictHost`, record 31) and a swap that names the reservation
/// of each class it stores (`Request::SwapOut::reservations`, record 32). A session of an older
/// version sends none of a newer version's records, and its records read alike in every version.
/// 24 adds a session's admission (`Request::Admission`, record 33, [`ADMISSION`]): an engine
/// closes it when it drains, before it lends any owner; a session of an earlier version never
/// closes it, so it bounds the growth of a newer session sharing its regions until it closes.
/// 25 adds zero-copy page-table repointing (`Completion::Repoint`, record 34, [`REPOINT`]):
/// when a `Commit` hits an already-cached shared copy, the pool atomically switches the owner
/// to the shared copy and repoints its page table without copying before freeing the duplicate
/// page once `Request::Moved` completes.
/// 26 adds private block finalization (`Request::Seal`, record 34, [`SEAL`]): marks a private
/// block committed without publishing it into the shared prefix cache, so cross-layout
/// continuations (`no_write = true`) expose their full blocks to `Owners`, `Follow`, and `Take`.
/// 27 adds `Completion::Undone` (record 35, [`UNDONE`]): returns unused tentative pages from a
/// failed or unstarted allocation answer (or failed move destination) without falsely signaling
/// that previously held capacity was freed.
pub exec const VERSIONS: Versions
    ensures
        VERSIONS.wf(),
        VERSIONS.spec_oldest() == 21,
        VERSIONS.spec_newest() == 27,
{
    Versions {
        oldest: 21,
        newest: 27,
    }
}

/// The version of the buffer-pool runtime interface that adds `Request::Admission`.
pub const ADMISSION: u32 = 24;

/// The version of the buffer-pool runtime interface that adds zero-copy `Completion::Repoint`.
pub const REPOINT: u32 = 25;

/// The version of the buffer-pool runtime interface that adds `Request::Seal`.
pub const SEAL: u32 = 26;

/// The version of the buffer-pool runtime interface that distinguishes unused tentative allocation
/// rollbacks (`Completion::Undone`) from genuinely freed held pages (`Completion::Freed`).
pub const UNDONE: u32 = 27;

/// Error decoding a queue-pair wire record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireError(pub String);

/// Whether a stored block or tensor is immutable and shared among readers or privately owned by
/// one writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Sharing {
    /// Immutable after publish; any number of readers.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(alias = "read_only"))]
    Shared,
    /// One writer at a time.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(alias = "exclusive"))]
    Private,
}

/// One segment of a memory region's backing storage: the epoch that created it and its ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Segment {
    pub epoch: u64,
    pub ordinal: u32,
}

/// A request's number on its queue pair, drawn by the scheduler from a counter and never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct RequestId(pub u64);

impl TableKey for RequestId {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self.0)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(self.0)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0 == other.0
    }
}

/// An owner's number within its session: a request's attachment to one worker group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct OwnerId(pub u64);

impl TableKey for OwnerId {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self.0)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(self.0)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0 == other.0
    }
}

/// A worker group of the session's engine epoch, numbered below [`GROUPS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct GroupId(pub u8);

impl TableKey for GroupId {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self.0 as u64)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(self.0 as u64)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0 == other.0
    }
}

/// Maximum number of worker groups in one session (`Groups::BITS`).
pub const GROUPS: u8 = 64;

/// Bitmask of a session's worker groups (`bit n` stands for `GroupId(n)`).
pub type Groups = u64;

impl GroupId {
    /// Spec bitmask of this group, or `0` when out of range.
    pub open spec fn spec_bit(self) -> Groups {
        if self.0 < 64 {
            1u64 << (self.0 as u64)
        } else {
            0u64
        }
    }

    /// The group's bit in a set of [`Groups`], or 0 when out of range.
    pub fn bit(self) -> (res: Groups)
        ensures
            res == self.spec_bit(),
            self.0 < 64 ==> res != 0,
            self.0 >= 64 ==> res == 0,
    {
        if self.0 < 64 {
            let res = 1u64 << (self.0 as u32);
            proof {
                let s = self.0 as u64;
                assert(res == (1u64 << s) && res != 0) by (bit_vector)
                    requires
                        s < 64u64,
                        res == (1u64 << s),
;
            }
            res
        } else {
            0
        }
    }
}

/// Wire tag identifying a registered cross-host transfer transport (`0` / `1`, mapped to
/// transport registrations outside `hlse-core` so core carries no vendor names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct TransportCode(pub u8);

/// Highest valid wire [`TransportCode`] value (inclusive: `0` and `1`).
pub(super) const MAX_TRANSPORT_CODE: u8 = 1;

/// Where a copy of a block lies in the buffer pool's memory hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Medium {
    Device,
    Host,
    Remote,
}

/// What a refused request named that does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum Cause {
    Owner,
    Position,
    Key,
    Group,
    Class,
    Size,
    Copy,
    Request,
}

/// A region's segment table: `(segment, first_unit, units)` in ascending unit order.
pub type Segments = Vec<(Segment, u32, u32)>;

/// What an engine epoch states to open its session with the buffer pool.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Open {
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename = "version"))]
    pub oldest: u32,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub newest: Option<u32>,
    pub epoch: u64,
    pub trial: bool,
    pub regions: Vec<Region>,
    pub classes: Vec<Class>,
    pub trajectory: u8,
    pub groups: Vec<Group>,
    pub schedulers: Vec<Vec<GroupId>>,
}

/// One memory region in a session layout.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Region {
    pub name: String,
    pub tier: Medium,
    pub space: String,
    pub unit_bytes: u64,
    pub part_bytes: u64,
    pub reserved: u32,
    pub units: u32,
    pub limit: u32,
    pub segments: Segments,
    pub memory: String,
}

/// Host part `(host, part)` pairs belonging to one block class.
pub type ClassHostParts = (u8, Vec<(String, u32)>);

/// Per-group host part attachment: `(group, [(class, [(host, part), ...]), ...])`.
pub type GroupHostParts = (GroupId, Vec<ClassHostParts>);

/// A host region attached to an open session after [`Open`], with the class bindings and
/// per-group host parts that copy into it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct HostAttachment {
    pub region: Region,
    /// `(class, host_units)` pairs to bind to `region`.
    pub bindings: Vec<(u8, u32)>,
    /// Per group of the session, `(group, [(class, [(host, part), ...]), ...])`.
    pub parts: Vec<GroupHostParts>,
}

/// A kind of block declared by a session layout.
///
/// A class of a context the model declares (`context` stated) holds its blocks as pages of the
/// arena of its owner's group, each block one page of every shape of `pages`, placed by the
/// arena's allocator. Any other class (encoder outputs, stored trajectories) holds its blocks as
/// units of a region.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Class {
    pub units: u32,
    pub host: Option<(u8, u32)>,
    pub tensors: [u8; 32],
    pub encoding: [u8; 32],
    /// How the context of the class's blocks grows with a request.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub context: Option<Context>,
    /// The pages of one block, `(bytes, alignment)` each, in the order the kernels read them.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub pages: Vec<(u64, u64)>,
}

/// How a context grows with its request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Context {
    /// Appended to as the request advances: one block every `positions` positions.
    Appended { positions: u32 },
    /// Kept once per request and overwritten as it advances (a recurrent state): one block.
    Overwritten,
}

impl Class {
    /// The request positions one block of the class covers: the `positions` of an appended
    /// context, and one for any other class (an overwritten state, an encoder output, a stored
    /// trajectory), whose blocks a handoff pairs by their position in the table alone. A session
    /// whose appended class states zero positions is refused when it opens, so a block always
    /// covers at least one position.
    pub fn positions(&self) -> (n: u32)
        ensures
            n >= 1,
    {
        match self.context {
            Some(Context::Appended { positions }) => {
                if positions > 0 {
                    positions
                } else {
                    1
                }
            },
            _ => 1,
        }
    }
}

/// The request positions a block covers when its class states `positions` per block: a class
/// stating zero covers one, as [`Class::positions`] does.
pub open spec fn spec_block_positions(positions: u32) -> int {
    if positions == 0 {
        1
    } else {
        positions as int
    }
}

/// The blocks of another table that hold the request positions block `at` of a table holds,
/// when each block of the table covers `own` positions and each block of the other covers
/// `other` (each as [`Class::positions`] states it): `(first, last)`, both inclusive.
///
/// Block `at` covers positions `[at * own, (at + 1) * own)` of the request, and block `q` of the
/// other table covers `[q * other, (q + 1) * other)`; the result is every `q` whose positions
/// meet block `at`'s. A handoff between two layouts whose block sizes differ pairs an importing
/// block with the lent blocks this names (each half of a lent block when the importer's blocks
/// are half as large, two lent blocks when they are twice as large), and with the lent block at
/// its own position alone when the sizes are equal. The bounds are `u64` since a block of a
/// table with larger blocks covers blocks of the other beyond `u32::MAX`, which no table holds.
pub fn covering(at: u32, own: u32, other: u32) -> (res: (u64, u64))
    ensures
        ({
            let o = spec_block_positions(own);
            let t = spec_block_positions(other);
            let start = at as int * o;
            let end = (at as int + 1) * o - 1;
            &&& res.0 as int == start / t
            &&& res.1 as int == end / t
            &&& res.0 <= res.1
            // The first block holds block `at`'s first position, and the last its last.
            &&& t * (res.0 as int) <= start < t * (res.0 as int) + t
            &&& t * (res.1 as int) <= end < t * (res.1 as int) + t
        }),
        own == other ==> res == (at as u64, at as u64),
{
    let o: u64 = if own == 0 {
        1
    } else {
        own as u64
    };
    let t: u64 = if other == 0 {
        1
    } else {
        other as u64
    };
    proof {
        assert(at as u64 * o <= 0xffff_ffffu64 * 0xffff_ffffu64) by (nonlinear_arith)
            requires
                at as u64 <= 0xffff_ffffu64,
                1 <= o <= 0xffff_ffffu64,
        ;
    }
    // Both fit `u64`: `at` and `o` are below 2^32, so `at * o + o - 1` is below 2^64.
    let start: u64 = at as u64 * o;
    let end: u64 = start + (o - 1);
    let first = start / t;
    let last = end / t;
    proof {
        let ti = t as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(start as int, ti);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(end as int, ti);
        vstd::arithmetic::div_mod::lemma_mod_bound(start as int, ti);
        vstd::arithmetic::div_mod::lemma_mod_bound(end as int, ti);
        vstd::arithmetic::div_mod::lemma_div_is_ordered(start as int, end as int, ti);
        assert(end as int == (at as int + 1) * (o as int) - 1) by (nonlinear_arith)
            requires
                start as int == at as int * o as int,
                end as int == start as int + o as int - 1,
        ;
        if own == other {
            assert(t == o);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                start as int,
                ti,
                at as int,
                0,
            );
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                end as int,
                ti,
                at as int,
                ti - 1,
            );
        }
    }
    (first, last)
}

/// One worker group of a session layout.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Group {
    pub id: GroupId,
    pub memory: String,
    pub slots: u8,
    pub regions: Vec<Vec<u8>>,
    pub receives: Vec<Vec<u8>>,
    pub parts: Vec<Vec<(String, u32)>>,
}

/// The response to [`Open`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Opened {
    pub regions: Vec<(u8, u32)>,
    pub segments: Vec<Segments>,
    pub limits: Vec<u32>,
    pub registers: Vec<Registers>,
    pub session: u32,
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub version: Option<u32>,
    /// The transports the Storage Server's Transfer Server crosses hosts by in a handoff, the
    /// first preferred, as its `storage_config.handoff_transports` lists them; none from a
    /// server that states none.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub transports: Vec<TransportCode>,
}

impl Open {
    /// The version window stated by this `Open`.
    pub fn versions(&self) -> (res: Option<Versions>)
        ensures
            ({
                let newest = match self.newest {
                    Some(n) => n,
                    None => 0u32,
                };
                let effective = if newest == 0 { self.oldest } else { newest };
                if self.oldest > 0 && self.oldest <= effective {
                    res.is_some()
                        && res.unwrap().wf()
                        && res.unwrap().spec_oldest() == self.oldest
                        && res.unwrap().spec_newest() == effective
                } else {
                    res.is_none()
                }
            }),
    {
        let newest = match self.newest {
            Some(n) => n,
            None => 0,
        };
        Versions::stated(self.oldest, newest)
    }

    /// Verified version agreement for [`Self::agree`].
    pub fn agree_version(&self, spoken: Versions) -> (res: Option<u32>)
        ensures
            match res {
                Some(v) => spoken.spec_speaks(v),
                None => true,
            },
    {
        match self.versions() {
            Some(offered) => offered.agree(spoken),
            None => None,
        }
    }
}

impl Opened {
    /// Verified version validation for [`Self::agreed`].
    pub fn agreed_version(&self, offered: Versions) -> (res: Option<u32>)
        ensures
            match self.version {
                None => res == Some(offered.spec_oldest()),
                Some(v) => if offered.spec_speaks(v) {
                    res == Some(v)
                } else {
                    res.is_none()
                },
            },
    {
        match self.version {
            None => Some(offered.oldest()),
            Some(version) => {
                if offered.speaks(version) {
                    Some(version)
                } else {
                    None
                }
            }
        }
    }
}

/// The owner whose blocks another replica imports in a handoff.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Lender {
    pub endpoint: Option<String>,
    pub session: u32,
    pub owner: OwnerId,
}

/// The registers of one scheduler's queue pair.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Registers {
    pub completed: Vec<u32>,
}

/// Stamps `(group, sequence)` that deferred work waits for.
pub type Stamps = Vec<(GroupId, u64)>;

/// A page's place: an arena, by its number on the host, and the page's bytes there, in the bytes
/// of one rank's part (the ranks of a group share every offset). An arena is memory mapped once:
/// a group's device arena, whose pages the queue pair's allocator places, or a region of the
/// session layout, whose units a block of the region holds (`offset` is then its first unit
/// times the region's part bytes). A page grants nothing: it states a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Page {
    pub arena: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// Where a page's bytes are, or go: a place in an arena, or a tier by its number among the tiers
/// the deployment registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum Location {
    Page(Page),
    Tier(u32),
}

/// A page a step needs, or a copy the base may keep, as the queue pair's allocator is asked for
/// it (`hlse::allocator::Demand`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Demand {
    /// The request whose context grows, or whose page the copy duplicates.
    pub owner: OwnerId,
    /// The context, as its class.
    pub context: u32,
    /// The position after the page's last one.
    pub position: u32,
    /// The arena the page goes in.
    pub arena: u32,
    pub bytes: u64,
    /// The alignment its kernel reads it at: the offset must be a multiple of it.
    pub align: u64,
    /// Whether the base may go without the page.
    pub optional: bool,
    /// What the page copies: `None` for bytes a step computes, else where they are now.
    pub copy_of: Option<Location>,
}

/// A request on the buffer pool's submission queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    Attach {
        owner: OwnerId,
        group: GroupId,
    },
    Detach {
        owner: OwnerId,
        after: Stamps,
    },
    Pin {
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: Vec<Key>,
    },
    Release {
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
        after: Stamps,
    },
    Commit {
        owner: OwnerId,
        class: u8,
        at: u32,
        key: Key,
        tokens: u16,
        after: Stamps,
    },
    Clone {
        owner: OwnerId,
        class: u8,
        at: u32,
        key: Key,
    },
    Lend {
        owner: OwnerId,
        lease: u64,
        after: Stamps,
    },
    Evict {
        keys: Vec<Key>,
    },
    /// Drops the host copies of `keys` that nothing but the cache holds, in host regions the
    /// asking session names (`Completion::Evicted` with the keys whose copies left): the
    /// scheduler forgot their blocks, so the units they take return to the region even while a
    /// sibling epoch's session names the same permanent host region. Any copy pinned by an active
    /// load or copy stays until that hold ends.
    EvictHost {
        keys: Vec<Key>,
    },
    Load {
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: Vec<Key>,
    },
    /// Stores the device copies of `keys` of group `group` in `tier`. A host store naming
    /// `reservation` takes its units from that reservation of the session's
    /// (`BufferPool::reserve_host`) and from nothing else; one naming none takes only the free
    /// units no reservation holds.
    Store {
        group: GroupId,
        keys: Vec<Key>,
        tier: Medium,
        reservation: Option<u64>,
    },
    Save {
        owner: OwnerId,
        key: Key,
        units: u32,
    },
    Restore {
        owner: OwnerId,
        key: Key,
    },
    Finish {
        copy: RequestId,
        ok: bool,
        after: Stamps,
    },
    Prefetch {
        group: GroupId,
        class: u8,
        units: u32,
        keys: Vec<Key>,
        deadline: u64,
    },
    List,
    /// Declarative monotonic target capacity for arena `arena`: persists `bytes` as the arena's
    /// target quota, growing immediately when `bytes` exceeds the current size and converging
    /// incrementally from tail leaves downwards when `bytes` shrinks (`Completion::Resized`).
    SetTarget {
        arena: u32,
        bytes: u64,
    },
    Replicate {
        owner: OwnerId,
        class: u8,
        at: u32,
        from: u8,
        group: GroupId,
        after: Stamps,
    },
    Import {
        owner: OwnerId,
        tables: Vec<(u8, u32, u32)>,
        lender: Lender,
        follow: bool,
        transport: TransportCode,
        trace: u64,
    },
    /// The step of group `group` whose batch `stamp` writes the pages it needs: each item is an
    /// owner and its reaches, each a context class and the position after the last one the step
    /// needs placed in it (the contexts of one model reach different positions: one that reads
    /// ahead of the step's tokens reaches past the others). The reach of an overwritten class
    /// names instead the checkpoint the step writes, the state after that many blocks at that
    /// position of the class's table, or 0 for none; its live page (position 0) is placed with
    /// it. The pool asks the queue pair's allocator for the pages of the blocks they reach that
    /// the owner does not hold, each item's placed whole or not at all, and responds to each item
    /// with `Place`, or with `Shortage` once the allocator found no room after migrating. A
    /// context class an item names no reach of grows no block.
    Grow {
        group: GroupId,
        stamp: u64,
        items: Vec<(OwnerId, Vec<(u8, u32)>)>,
    },
    /// The allocator's answer to the question `question` (`Completion::Upcall`): `offsets` to
    /// `allocate`, `moves` to `migrate`. The Storage Server answers the question it holds with it.
    Reply {
        question: u64,
        offsets: Vec<Option<u64>>,
        moves: Vec<(Page, Location)>,
    },
    /// The end of the move `id` (`Completion::Move`): `ok` when its copy and the repointing of
    /// its tables were carried out, with the stamps of the last batches launched with the page's
    /// old place.
    Moved {
        id: u64,
        ok: bool,
        after: Stamps,
    },
    /// A new allocator instance answers the queue pair's questions from now on: the next
    /// question states every place its arenas hold.
    Instance,
    /// The queue pair takes the lease of the ledger that holds arena region `arena`, as an engine
    /// does when it is promoted: from now on its allocator answers for every arena of that ledger,
    /// and its `Grow`s place pages there. The session must map every arena of the ledger. The
    /// previous lessee's open question and waiting demands end short, and its pages stay its own
    /// blocks', which no move of the new lessee's allocator touches. A session granted the lease
    /// at its admission (the first to name the arenas, or the first after the lessee's session
    /// closed) needs none.
    Lease {
        arena: u32,
    },
    /// The owners an `Import` may read while they run: those of the pool's other sessions whose
    /// groups address a device memory sharing a device with a memory one of the asking session's
    /// groups addresses (a target of another parallel configuration on the same GPUs names its
    /// memory by another list of those devices), neither lent nor importing, with the blocks they
    /// hold committed (`Completion::Owners`): shared blocks, and private blocks a commit left with
    /// the owner because the pool already held the key. A committed block is full and keeps its
    /// bytes, so an update's target copies a running request's committed blocks into its own
    /// representation while the request still runs on its predecessor. An
    /// owner whose blocks a group of the asking session reads in place (the same memory, every
    /// class in the same region and of the same representation) is not listed: nothing needs
    /// copying.
    Owners,
    /// Owner `owner` takes from the lent owner `lent` of session `session` of this pool its
    /// committed blocks of class `class` at positions `at` to `at + count`, each at the same
    /// position, by their places and with no byte copied (`Completion::Taken`): the continuation
    /// of a lent request holds the blocks its group reads in place (the same device memory, every
    /// class in the same region and of the same representation) as the lent owner held them. A
    /// committed block is a shared one or a private one a commit left with the lent owner as a
    /// duplicate of a cached key; either is full and keeps its bytes. The lend must stand. The
    /// take stops at the first position the lent owner holds no committed block at, whose block
    /// the asking group cannot read in place or whose page another queue pair's workers move;
    /// a session that reads the lent owner's group in no place takes none. The taken positions
    /// are the asking owner's from then on and the lent owner's no longer: neither the lend's
    /// end nor the predecessor's exit releases them, and a block taken private stays private,
    /// so at no moment does neither owner hold it. Every position taken must be free in the
    /// asking owner's table.
    Take {
        owner: OwnerId,
        session: u32,
        lent: OwnerId,
        class: u8,
        at: u32,
        count: u32,
    },
    /// The lent owner `owner` swaps its blocks out to host memory: every position keeps its
    /// owner and its table, and the block it names moves from device memory to the host region
    /// its class binds (`Class::host`). A private block (a running request's tail among them) is
    /// copied into a private host block; a shared block is replaced by its key's host copy, which
    /// the request then pins, so that requests sharing a prefix hold one host copy of it: the
    /// key's existing host copy when every epoch may use it and it is valid in the group's host
    /// parts of the class, otherwise a new one the swap copies and caches. The device blocks are
    /// let go once the copies landed; a shared block's device copy stays cached for its other
    /// holders. The lend must stand and nothing may read it (no import of this pool, no borrow of
    /// another host's server, no swap already running): an import reads the pages the lend
    /// names, which must not change while it runs.
    ///
    /// Responded to with `Completion::Copy` when copies are needed: the group's workers copy
    /// each device block into its host block and end the copies with a `Finish` naming this
    /// request, which completes `Done` once the stamps it names are reached; the positions then
    /// name their host blocks. Responded to with `Done` at once when no position needs a copy,
    /// and with `Shortage` when the host regions hold no room for every copy, changing nothing.
    /// Refused with `Cause::Copy` while something reads the lend, `Cause::Owner` for an owner
    /// that is not lent, and `Cause::Class` for a class that binds no host region or host parts.
    ///
    /// The host blocks of a class `reservations` names (`(class, reservation)`) take their units
    /// from that reservation of the session's alone (`BufferPool::reserve_host`); those of any
    /// other class take only the free units no reservation holds.
    SwapOut {
        owner: OwnerId,
        reservations: Vec<(u8, u64)>,
    },
    /// Whether the session attaches owners from now on (`Completion::Done`). An engine closes
    /// its admission when its drain begins, before it lends any owner, and opens it again when it
    /// admits again (a rollback's `Resume`). While its admission is closed, its `Attach` is
    /// refused with `Cause::Request`, and once it also holds no owner it has not lent it runs no
    /// step, so it no longer bounds how far a newer session that shares its regions grows them
    /// (`Completion::Resized`, `Output::RegionCapLifted`).
    Admission {
        open: bool,
    },
    /// Finalizes the private block at `(class, at)` of `owner` once every stamp in `after` is
    /// reached (`Completion::Done`), marking `Block::committed = true` without inserting into the
    /// shared prefix cache or triggering immutable-cache publication.
    Seal {
        owner: OwnerId,
        class: u8,
        at: u32,
        after: Stamps,
    },
}

/// The result a completion on the buffer pool's completion queue carries.
///
/// `Upcall`, `Move`, `Freed`, `Fixed` and `Returned` respond to no request: they are written under
/// request number 0, which no request takes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub enum Completion {
    Done,
    Refused {
        cause: Cause,
    },
    Attached {
        slot: u32,
    },
    Pinned {
        blocks: Vec<Vec<Page>>,
        host: u32,
    },
    Committed,
    Duplicate,
    Copy {
        group: GroupId,
        keys: Vec<Key>,
        from: Vec<Page>,
        to: Vec<Page>,
        encodings: Option<([u8; 32], [u8; 32])>,
        parts: Vec<u64>,
    },
    Cloned,
    Loaded,
    Stored {
        keys: Vec<Key>,
    },
    Saved,
    Restored,
    Failed,
    Imported {
        pages: Vec<Page>,
    },
    Evicted {
        keys: Vec<Key>,
    },
    Prefetched {
        found: u32,
    },
    Listing {
        keys: Vec<(Key, u8, u16, u8, Groups, Groups)>,
    },
    /// The arena's bytes after a `Resize`.
    Resized {
        bytes: u64,
    },
    Replicated {
        pages: Vec<Page>,
    },
    /// A question to the queue pair's allocator, which `Request::Reply` answers:
    /// `allocate(demands)`, or `migrate(demands)` when `migrate`. `held` states every place the
    /// ledger's arenas hold, to an allocator instance that answers its first question. When a
    /// queue pair leases multiple ledgers (e.g. an epoch-private mutable ledger and a shared
    /// immutable ledger), `arena` names one arena owned by the asking ledger so the engine routes
    /// the upcall to that ledger's allocator instance even when `demands` is empty.
    Upcall {
        question: u64,
        migrate: bool,
        demands: Vec<Demand>,
        held: Option<Vec<Page>>,
        arena: Option<u32>,
    },
    /// The pages of a `Grow` item: every block of each context class up to the position the item
    /// reaches in it is placed, `through` is the furthest of the positions its appended classes
    /// reach, and `blocks` states the new blocks as `(class, position, pages)`.
    Place {
        owner: OwnerId,
        through: u32,
        blocks: Vec<(u8, u32, Vec<Page>)>,
    },
    /// A move to carry out: copy `page` to `to` after the batches `after`, repoint the tables,
    /// and report its end with `Request::Moved`.
    Move {
        id: u64,
        page: Page,
        to: Location,
        after: Stamps,
    },
    /// A zero-copy page-table repoint to carry out: repoint every table entry naming `page` to
    /// the already-resident shared page `to` without copying bytes, and report its end with
    /// `Request::Moved` carrying the stamps of the last batches launched before the repoint so
    /// the pool frees `page` once those batches complete.
    Repoint {
        id: u64,
        page: Page,
        to: Page,
        after: Stamps,
    },
    /// Places the queue pair's allocator learns are free (`Allocator::deallocate`) because
    /// previously held blocks or pages were released.
    Freed {
        pages: Vec<Page>,
    },
    /// Unused tentative pages returned from a failed or unstarted allocation answer (or failed
    /// move destination) that were never committed (`Allocator::deallocate`). Returning them
    /// restores pre-upcall free offsets without releasing any previously held capacity.
    Undone {
        pages: Vec<Page>,
    },
    /// A request's pages found no room once the allocator migrated, or a region no units: the
    /// owner whose context it grew, if any, together with any rolled-back pages released
    /// atomically by this shortage so they are never split into an isolated `Freed` packet.
    /// Nothing of it is held.
    Shortage {
        owner: Option<OwnerId>,
        rollback_pages: Vec<Page>,
    },
    /// The lend of the queue pair's owner `owner` ended (`Request::Lend`): its importer gave it
    /// back or its lease passed, and the pool released the owner as a `Detach` releases it. Only
    /// the queue pair whose `Lend` took effect is told.
    Returned {
        owner: OwnerId,
    },
    /// Places in the queue pair's arenas whose blocks another queue pair's tables name (a lease
    /// passed while they were live, another session pins them, a step of a queue pair that does
    /// not hold the lease placed them), which the pool refuses to move: with `fixed`, from now on
    /// the allocator neither moves them nor counts as room what moving them would free; without
    /// it, they may move again. A fixed place that is freed arrives as `Freed` and is fixed no
    /// longer. The pool states it before any question that follows it, so the allocator answers
    /// that question knowing it.
    Fixed {
        pages: Vec<Page>,
        fixed: bool,
    },
    /// The response to `Request::Owners`: per owner, each run of consecutive positions of one
    /// class it holds committed blocks at (shared, or private duplicates a commit left with it), as `(session, owner, class, at, count)`, in the pool's
    /// order of owners and by ascending position. A run is stated in the asking session's blocks
    /// of the class: those whose every request position the run's committed blocks hold
    /// ([`Class::positions`]), the run itself when both sessions' blocks cover as many positions.
    Owners {
        runs: Vec<(u32, OwnerId, u8, u32, u32)>,
    },
    /// The response to `Request::Take`: the places of each block taken, from the run's first
    /// position on, as `Pinned` states them.
    Taken {
        blocks: Vec<Vec<Page>>,
    },
    /// Incremental or final response to a streaming follow `Request::Import { follow: true, .. }`:
    /// `blocks` lists each `(class, position)` landed in this batch in exact correspondence with
    /// `pages` (mounted into the follower owner's table); `done` is `true` once the follow has
    /// ended (all requested positions landed, lender lent/detached, or target space ran short).
    Followed {
        blocks: Vec<(u8, u32)>,
        pages: Vec<Page>,
        done: bool,
    },
}

/// One deployment's buffer pool listing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct BufferPoolListing {
    pub deployment: String,
    pub blocks: Vec<BlockCount>,
    pub groups: Vec<GroupListing>,
    pub copies: Vec<CopyListing>,
}

/// The blocks of one region and class observed in one state.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct BlockCount {
    pub region: String,
    pub class: Option<u8>,
    pub state: BlockState,
    pub blocks: u32,
}

/// What a block is observed as from its holders: shared, private, or retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum BlockState {
    Shared,
    Private,
    Retired,
}

/// One worker group of a session in a listing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct GroupListing {
    pub epoch: u64,
    pub group: u8,
    pub completed: u64,
    pub waiting: Vec<(u64, Waiting)>,
}

/// What deferred work performs when its stamp is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
pub enum Waiting {
    Release,
    Commit,
    Lend,
    Finish,
    Replicate,
}

/// One in-flight copy batch in a listing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct CopyListing {
    pub epoch: Option<u64>,
    pub scheduler: u16,
    pub request: u64,
    pub copies: u32,
    pub deadline: Option<u64>,
}

} // verus!

impl fmt::Display for Versions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.oldest == self.newest {
            write!(formatter, "{}", self.oldest)
        } else {
            write!(formatter, "{} to {}", self.oldest, self.newest)
        }
    }
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WireError {}

impl Open {
    /// The newest version both this `Open` and `spoken` speak.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic describing both windows when they are disjoint.
    pub fn agree(&self, spoken: Versions) -> Result<u32, String> {
        self.agree_version(spoken).ok_or_else(|| {
            let offered = self.versions().map_or_else(
                || format!("{} to {}", self.oldest, self.newest.unwrap_or(0)),
                |window| window.to_string(),
            );
            format!(
                "the engine speaks versions {offered} of the buffer pool's interface and the \
                 buffer pool {spoken}, which share none"
            )
        })
    }
}

impl Opened {
    /// The version agreed on by the session, validated against `offered`.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer pool stated a version outside `offered`.
    pub fn agreed(&self, offered: Versions) -> Result<u32, String> {
        self.agreed_version(offered).ok_or_else(|| {
            let version = self.version.unwrap_or(0);
            format!(
                "the buffer pool opened the session in version {version} of its interface, \
                 which an engine of versions {offered} does not speak"
            )
        })
    }
}

impl Request {
    /// Reads a request and its number from a wire record.
    ///
    /// # Errors
    ///
    /// Returns [`WireError`] when the record is malformed or of another version.
    pub fn decode(record: &[u8]) -> Result<(RequestId, Self), WireError> {
        let (id, raw) = Self::decode_raw(record)?;
        let req = match raw {
            DecodedRequest::Ready(req) => req,
            DecodedRequest::Import {
                owner,
                tables,
                endpoint,
                session,
                lender_owner,
                follow,
                transport,
                trace,
            } => {
                let endpoint = match endpoint {
                    None => None,
                    Some(bytes) => Some(
                        String::from_utf8(bytes)
                            .map_err(|_| WireError("a text is not UTF-8".into()))?,
                    ),
                };
                Self::Import {
                    owner,
                    tables,
                    lender: Lender {
                        endpoint,
                        session,
                        owner: lender_owner,
                    },
                    follow,
                    transport,
                    trace,
                }
            }
        };
        Ok((id, req))
    }
}

#[cfg(all(not(verus_keep_ghost), feature = "serde"))]
// The verification audit (`tools/verification/scripts/verus_core.sh`) admits a `serde`
// attribute only as one line guarded by `cfg_attr`: the item keeps rustfmt off its attributes.
#[rustfmt::skip]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename = "Versions"))]
struct VersionsWire {
    oldest: u32,
    newest: u32,
}

#[cfg(all(not(verus_keep_ghost), feature = "serde"))]
impl TryFrom<VersionsWire> for Versions {
    type Error = String;

    fn try_from(wire: VersionsWire) -> Result<Self, Self::Error> {
        if wire.oldest == 0 || wire.oldest > wire.newest {
            Err(format!(
                "invalid version window {}..={}",
                wire.oldest, wire.newest
            ))
        } else {
            Ok(Self::new(wire.oldest, wire.newest))
        }
    }
}

impl Page {
    /// The byte after the page's last.
    pub const fn end(&self) -> u64 {
        self.offset + self.bytes
    }
}

#[cfg(test)]
mod tests;
