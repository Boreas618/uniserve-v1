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

use crate::collections::{TableKey, mix64};
#[cfg(verus_keep_ghost)]
use crate::collections::spec_mix64;
use crate::key::Key;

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

/// The versions of the buffer-pool runtime interface this build speaks.
pub exec const VERSIONS: Versions
    ensures
        VERSIONS.wf(),
        VERSIONS.spec_oldest() == 13,
        VERSIONS.spec_newest() == 13,
{
    Versions {
        oldest: 13,
        newest: 13,
    }
}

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
/// transport registrations outside `evoserve-core` so core carries no vendor names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct TransportCode(pub u8);

/// Where a copy of a block lies in the buffer pool's memory hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// A kind of block declared by a session layout.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct Class {
    pub units: u32,
    pub host: Option<(u8, u32)>,
    pub tensors: [u8; 32],
    pub encoding: [u8; 32],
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
    pub capacity: Vec<(u8, u32)>,
}

/// Stamps `(group, sequence)` that deferred work waits for.
pub type Stamps = Vec<(GroupId, u64)>;

/// A run of units `(region, first_unit, count)`.
pub type Run = (u8, u32, u32);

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
    Allocate {
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
        units: u32,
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
    Victims {
        region: u8,
        keys: Vec<Key>,
    },
    Load {
        owner: OwnerId,
        class: u8,
        at: u32,
        keys: Vec<Key>,
    },
    Store {
        group: GroupId,
        keys: Vec<Key>,
        tier: Medium,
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
    Resize {
        region: u8,
        units: u32,
    },
    Tail {
        region: u8,
        units: u32,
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
        push: bool,
        transport: TransportCode,
        trace: u64,
    },
}

/// The result a completion on the buffer pool's completion queue carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Completion {
    Done,
    Refused {
        cause: Cause,
    },
    Full {
        region: u8,
    },
    Attached {
        slot: u32,
    },
    Allocated {
        runs: Vec<Run>,
        evicted: Vec<Key>,
    },
    Pinned {
        blocks: Vec<Vec<Run>>,
        host: u32,
    },
    Committed,
    Duplicate,
    Copy {
        group: GroupId,
        keys: Vec<Key>,
        from: Vec<Run>,
        to: Vec<Run>,
        evicted: Vec<Key>,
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
        runs: Vec<Run>,
        evicted: Vec<Key>,
    },
    Evicted {
        keys: Vec<Key>,
    },
    Prefetched {
        found: u32,
        evicted: Vec<Key>,
    },
    Listing {
        keys: Vec<(Key, u8, u16, u8, Groups, Groups)>,
    },
    Resized {
        units: u32,
        evicted: Vec<Key>,
    },
    Tail {
        keys: Vec<Key>,
    },
    Replicated {
        runs: Vec<Run>,
        evicted: Vec<Key>,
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

// ---------------------------------------------------------------------------
// Wire encoding & decoding specifications and verified implementation
// ---------------------------------------------------------------------------

/// Wire tag byte for [`Medium`].
pub open spec fn spec_tier_byte(tier: Medium) -> u8 {
    match tier {
        Medium::Device => 0,
        Medium::Host => 1,
        Medium::Remote => 2,
    }
}

/// Wire tag byte for [`Cause`].
pub open spec fn spec_cause_byte(cause: Cause) -> u8 {
    match cause {
        Cause::Owner => 0,
        Cause::Position => 1,
        Cause::Key => 2,
        Cause::Group => 3,
        Cause::Class => 4,
        Cause::Size => 5,
        Cause::Copy => 6,
        Cause::Request => 7,
    }
}

/// Spec encoding of a sequence of 32-byte keys (without the leading count).
pub open spec fn spec_keys_body(keys: Seq<Key>) -> Seq<u8>
    decreases keys.len(),
{
    if keys.len() == 0 {
        Seq::empty()
    } else {
        spec_keys_body(keys.drop_last()) + keys.last().0@
    }
}

/// Spec encoding of a length-prefixed key list.
pub open spec fn spec_encode_keys(keys: Seq<Key>) -> Seq<u8> {
    spec_u32_to_le_bytes(keys.len() as u32) + spec_keys_body(keys)
}

/// Spec encoding of one [`Run`].
pub open spec fn spec_encode_run(run: Run) -> Seq<u8> {
    seq![run.0] + spec_u32_to_le_bytes(run.1) + spec_u32_to_le_bytes(run.2)
}

/// Spec encoding of a sequence of runs (without the leading count).
pub open spec fn spec_runs_body(runs: Seq<Run>) -> Seq<u8>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Seq::empty()
    } else {
        spec_runs_body(runs.drop_last()) + spec_encode_run(runs.last())
    }
}

/// Spec encoding of a length-prefixed run list.
pub open spec fn spec_encode_runs(runs: Seq<Run>) -> Seq<u8> {
    spec_u32_to_le_bytes(runs.len() as u32) + spec_runs_body(runs)
}

/// Spec encoding of a sequence of stamps (without the leading count).
pub open spec fn spec_stamps_body(stamps: Seq<(GroupId, u64)>) -> Seq<u8>
    decreases stamps.len(),
{
    if stamps.len() == 0 {
        Seq::empty()
    } else {
        let last = stamps.last();
        spec_stamps_body(stamps.drop_last()) + seq![last.0.0] + spec_u64_to_le_bytes(last.1)
    }
}

/// Spec encoding of a length-prefixed stamp list.
pub open spec fn spec_encode_stamps(stamps: Seq<(GroupId, u64)>) -> Seq<u8> {
    spec_u32_to_le_bytes(stamps.len() as u32) + spec_stamps_body(stamps)
}

/// Spec encoding of an optional UTF-8 byte payload.
pub open spec fn spec_encode_opt_bytes(text: Option<Seq<u8>>) -> Seq<u8> {
    match text {
        None => seq![0u8],
        Some(bytes) => seq![1u8] + spec_u32_to_le_bytes(bytes.len() as u32) + bytes,
    }
}

/// Spec encoding of a sequence of `u64` words (without leading count).
pub open spec fn spec_u64s_body(values: Seq<u64>) -> Seq<u8>
    decreases values.len(),
{
    if values.len() == 0 {
        Seq::empty()
    } else {
        spec_u64s_body(values.drop_last()) + spec_u64_to_le_bytes(values.last())
    }
}

/// Spec encoding of a sequence of run-lists (`Vec<Vec<Run>>`, without leading count).
pub open spec fn spec_blocks_body(blocks: Seq<Vec<Run>>) -> Seq<u8>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::empty()
    } else {
        spec_blocks_body(blocks.drop_last()) + spec_encode_runs(blocks.last()@)
    }
}

/// Spec encoding of one listing entry.
pub open spec fn spec_encode_listing_entry(e: (Key, u8, u16, u8, Groups, Groups)) -> Seq<u8> {
    e.0.0@
        + seq![e.1]
        + spec_u16_to_le_bytes(e.2)
        + seq![e.3]
        + spec_u64_to_le_bytes(e.4)
        + spec_u64_to_le_bytes(e.5)
}

/// Spec encoding of listing entries (without leading count).
pub open spec fn spec_listing_body(entries: Seq<(Key, u8, u16, u8, Groups, Groups)>) -> Seq<u8>
    decreases entries.len(),
{
    if entries.len() == 0 {
        Seq::empty()
    } else {
        spec_listing_body(entries.drop_last()) + spec_encode_listing_entry(entries.last())
    }
}

/// Spec encoding of a [`Request`] record under `id`.
pub open spec fn spec_encode_request(id: RequestId, req: Request) -> Seq<u8> {
    spec_u64_to_le_bytes(id.0) + match req {
        Request::Attach { owner, group } => {
            seq![0u8] + spec_u64_to_le_bytes(owner.0) + seq![group.0]
        }
        Request::Detach { owner, after } => {
            seq![1u8] + spec_u64_to_le_bytes(owner.0) + spec_encode_stamps(after@)
        }
        Request::Allocate { owner, class, at, count, units } => {
            seq![2u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_u32_to_le_bytes(count)
                + spec_u32_to_le_bytes(units)
        }
        Request::Pin { owner, class, at, keys } => {
            seq![3u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_encode_keys(keys@)
        }
        Request::Release { owner, class, at, count, after } => {
            seq![4u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_u32_to_le_bytes(count)
                + spec_encode_stamps(after@)
        }
        Request::Commit { owner, class, at, key, tokens, after } => {
            seq![5u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + key.0@
                + spec_u16_to_le_bytes(tokens)
                + spec_encode_stamps(after@)
        }
        Request::Clone { owner, class, at, key } => {
            seq![6u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + key.0@
        }
        Request::Lend { owner, lease, after } => {
            seq![7u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_u64_to_le_bytes(lease)
                + spec_encode_stamps(after@)
        }
        Request::Evict { keys } => {
            seq![8u8] + spec_encode_keys(keys@)
        }
        Request::Victims { region, keys } => {
            seq![9u8] + seq![region] + spec_encode_keys(keys@)
        }
        Request::Load { owner, class, at, keys } => {
            seq![10u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + spec_encode_keys(keys@)
        }
        Request::Store { group, keys, tier } => {
            seq![11u8] + seq![group.0] + spec_encode_keys(keys@) + seq![spec_tier_byte(tier)]
        }
        Request::Save { owner, key, units } => {
            seq![12u8] + spec_u64_to_le_bytes(owner.0) + key.0@ + spec_u32_to_le_bytes(units)
        }
        Request::Restore { owner, key } => {
            seq![13u8] + spec_u64_to_le_bytes(owner.0) + key.0@
        }
        Request::Finish { copy, ok, after } => {
            seq![14u8]
                + spec_u64_to_le_bytes(copy.0)
                + seq![if ok { 1u8 } else { 0u8 }]
                + spec_encode_stamps(after@)
        }
        Request::Prefetch { group, class, units, keys, deadline } => {
            seq![15u8]
                + seq![group.0]
                + seq![class]
                + spec_u32_to_le_bytes(units)
                + spec_encode_keys(keys@)
                + spec_u64_to_le_bytes(deadline)
        }
        Request::List => seq![16u8],
        Request::Resize { region, units } => {
            seq![17u8] + seq![region] + spec_u32_to_le_bytes(units)
        }
        Request::Tail { region, units } => {
            seq![20u8] + seq![region] + spec_u32_to_le_bytes(units)
        }
        Request::Replicate { owner, class, at, from, group, after } => {
            seq![18u8]
                + spec_u64_to_le_bytes(owner.0)
                + seq![class]
                + spec_u32_to_le_bytes(at)
                + seq![from]
                + seq![group.0]
                + spec_encode_stamps(after@)
        }
        Request::Import { owner, tables, lender, push, transport, trace } => {
            let endpoint_bytes = match lender.endpoint {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            };
            seq![19u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_encode_runs(tables@)
                + spec_encode_opt_bytes(endpoint_bytes)
                + spec_u32_to_le_bytes(lender.session)
                + spec_u64_to_le_bytes(lender.owner.0)
                + seq![if push { 1u8 } else { 0u8 }]
                + seq![transport.0]
                + spec_u64_to_le_bytes(trace)
        }
    }
}

/// Spec encoding of a [`Completion`] record under `id`.
pub open spec fn spec_encode_completion(id: RequestId, comp: Completion) -> Seq<u8> {
    spec_u64_to_le_bytes(id.0) + match comp {
        Completion::Done => seq![0u8],
        Completion::Refused { cause } => seq![1u8] + seq![spec_cause_byte(cause)],
        Completion::Full { region } => seq![2u8] + seq![region],
        Completion::Attached { slot } => seq![3u8] + spec_u32_to_le_bytes(slot),
        Completion::Allocated { runs, evicted } => {
            seq![4u8] + spec_encode_runs(runs@) + spec_encode_keys(evicted@)
        }
        Completion::Pinned { blocks, host } => {
            seq![5u8]
                + spec_u32_to_le_bytes(blocks@.len() as u32)
                + spec_blocks_body(blocks@)
                + spec_u32_to_le_bytes(host)
        }
        Completion::Committed => seq![6u8],
        Completion::Duplicate => seq![7u8],
        Completion::Copy { group, keys, from, to, evicted, encodings, parts } => {
            let enc_bytes = match encodings {
                None => seq![0u8],
                Some((src, dst)) => seq![1u8] + src@ + dst@,
            };
            seq![8u8]
                + seq![group.0]
                + spec_encode_keys(keys@)
                + spec_encode_runs(from@)
                + spec_encode_runs(to@)
                + spec_encode_keys(evicted@)
                + enc_bytes
                + spec_u32_to_le_bytes(parts@.len() as u32)
                + spec_u64s_body(parts@)
        }
        Completion::Cloned => seq![9u8],
        Completion::Loaded => seq![10u8],
        Completion::Stored { keys } => seq![11u8] + spec_encode_keys(keys@),
        Completion::Saved => seq![12u8],
        Completion::Restored => seq![13u8],
        Completion::Imported { runs, evicted } => {
            seq![14u8] + spec_encode_runs(runs@) + spec_encode_keys(evicted@)
        }
        Completion::Failed => seq![15u8],
        Completion::Evicted { keys } => seq![16u8] + spec_encode_keys(keys@),
        Completion::Prefetched { found, evicted } => {
            seq![17u8] + spec_u32_to_le_bytes(found) + spec_encode_keys(evicted@)
        }
        Completion::Listing { keys } => {
            seq![18u8] + spec_u32_to_le_bytes(keys@.len() as u32) + spec_listing_body(keys@)
        }
        Completion::Resized { units, evicted } => {
            seq![19u8] + spec_u32_to_le_bytes(units) + spec_encode_keys(evicted@)
        }
        Completion::Replicated { runs, evicted } => {
            seq![20u8] + spec_encode_runs(runs@) + spec_encode_keys(evicted@)
        }
        Completion::Tail { keys } => seq![21u8] + spec_encode_keys(keys@),
    }
}

fn push_u8_decimal(out: &mut String, n: u8) {
    if n >= 100 {
        out.push((b'0' + (n / 100)) as char);
        out.push((b'0' + ((n / 10) % 10)) as char);
        out.push((b'0' + (n % 10)) as char);
    } else if n >= 10 {
        out.push((b'0' + (n / 10)) as char);
        out.push((b'0' + (n % 10)) as char);
    } else {
        out.push((b'0' + n) as char);
    }
}

fn wire_err(msg: &str) -> WireError {
    WireError(msg.to_owned())
}

fn wire_err_u8(prefix: &str, value: u8, suffix: &str) -> WireError {
    let mut s = prefix.to_owned();
    push_u8_decimal(&mut s, value);
    s.push_str(suffix);
    WireError(s)
}

fn tier_byte(tier: Medium) -> (res: u8)
    ensures
        res == spec_tier_byte(tier),
{
    match tier {
        Medium::Device => 0,
        Medium::Host => 1,
        Medium::Remote => 2,
    }
}

fn cause_byte(cause: Cause) -> (res: u8)
    ensures
        res == spec_cause_byte(cause),
{
    match cause {
        Cause::Owner => 0,
        Cause::Position => 1,
        Cause::Key => 2,
        Cause::Group => 3,
        Cause::Class => 4,
        Cause::Size => 5,
        Cause::Copy => 6,
        Cause::Request => 7,
    }
}

fn push_u16_le(out: &mut Vec<u8>, value: u16)
    ensures
        final(out)@ =~= old(out)@ + spec_u16_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    proof {
        reveal(spec_u16_to_le_bytes);
    }
}

fn push_u32_le(out: &mut Vec<u8>, value: u32)
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    out.push(((value >> 16) & 0xff) as u8);
    out.push(((value >> 24) & 0xff) as u8);
    proof {
        reveal(spec_u32_to_le_bytes);
    }
}

fn push_u64_le(out: &mut Vec<u8>, value: u64)
    ensures
        final(out)@ =~= old(out)@ + spec_u64_to_le_bytes(value),
{
    out.push((value & 0xff) as u8);
    out.push(((value >> 8) & 0xff) as u8);
    out.push(((value >> 16) & 0xff) as u8);
    out.push(((value >> 24) & 0xff) as u8);
    out.push(((value >> 32) & 0xff) as u8);
    out.push(((value >> 40) & 0xff) as u8);
    out.push(((value >> 48) & 0xff) as u8);
    out.push(((value >> 56) & 0xff) as u8);
    proof {
        reveal(spec_u64_to_le_bytes);
    }
}

fn push_slice(out: &mut Vec<u8>, bytes: &[u8])
    ensures
        final(out)@ =~= old(out)@ + bytes@,
{
    let ghost base = old(out)@;
    let mut i: usize = 0;
    while i < bytes.len()
        invariant
            i <= bytes@.len(),
            out@ =~= base + bytes@.subrange(0, i as int),
        decreases bytes@.len() - i,
    {
        out.push(bytes[i]);
        proof {
            assert(bytes@.subrange(0, (i + 1) as int) =~= bytes@.subrange(0, i as int).push(bytes@[i as int]));
        }
        i += 1;
    }
    proof {
        assert(bytes@.subrange(0, bytes@.len() as int) =~= bytes@);
    }
}

fn push_keys(out: &mut Vec<u8>, keys: &[Key])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_keys(keys@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(keys@.len() as u32);
    push_u32_le(out, keys.len() as u32);
    let mut i: usize = 0;
    while i < keys.len()
        invariant
            i <= keys@.len(),
            out@ =~= base + spec_keys_body(keys@.subrange(0, i as int)),
        decreases keys@.len() - i,
    {
        let ghost prev = keys@.subrange(0, i as int);
        let ghost next = keys@.subrange(0, (i + 1) as int);
        push_slice(out, &keys[i].0);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == keys@[i as int]);
            assert(spec_keys_body(next) =~= spec_keys_body(prev) + keys@[i as int].0@);
            assert((base + spec_keys_body(prev)) + keys@[i as int].0@ =~= base + spec_keys_body(next));
        }
        i += 1;
    }
    proof {
        assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
    }
}

fn push_run(out: &mut Vec<u8>, run: &Run)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_run(*run),
{
    out.push(run.0);
    push_u32_le(out, run.1);
    push_u32_le(out, run.2);
}

fn push_runs(out: &mut Vec<u8>, runs: &[Run])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_runs(runs@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(runs@.len() as u32);
    push_u32_le(out, runs.len() as u32);
    let mut i: usize = 0;
    while i < runs.len()
        invariant
            i <= runs@.len(),
            out@ =~= base + spec_runs_body(runs@.subrange(0, i as int)),
        decreases runs@.len() - i,
    {
        let ghost prev = runs@.subrange(0, i as int);
        let ghost next = runs@.subrange(0, (i + 1) as int);
        push_run(out, &runs[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == runs@[i as int]);
            assert(spec_runs_body(next) =~= spec_runs_body(prev) + spec_encode_run(runs@[i as int]));
            assert((base + spec_runs_body(prev)) + spec_encode_run(runs@[i as int])
                =~= base + spec_runs_body(next));
        }
        i += 1;
    }
    proof {
        assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
    }
}

fn push_stamps(out: &mut Vec<u8>, stamps: &Stamps)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_stamps(stamps@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(stamps@.len() as u32);
    push_u32_le(out, stamps.len() as u32);
    let mut i: usize = 0;
    while i < stamps.len()
        invariant
            i <= stamps@.len(),
            out@ =~= base + spec_stamps_body(stamps@.subrange(0, i as int)),
        decreases stamps@.len() - i,
    {
        let ghost prev = stamps@.subrange(0, i as int);
        let ghost next = stamps@.subrange(0, (i + 1) as int);
        let (group, sequence) = stamps[i];
        out.push(group.0);
        push_u64_le(out, sequence);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == stamps@[i as int]);
            assert(spec_stamps_body(next)
                =~= spec_stamps_body(prev) + seq![group.0] + spec_u64_to_le_bytes(sequence));
            assert(((base + spec_stamps_body(prev)) + seq![group.0]) + spec_u64_to_le_bytes(sequence)
                =~= base + spec_stamps_body(next));
        }
        i += 1;
    }
    proof {
        assert(stamps@.subrange(0, stamps@.len() as int) =~= stamps@);
    }
}

fn push_opt_text(out: &mut Vec<u8>, text: &Option<String>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_opt_bytes(
            match *text {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            },
        ),
{
    match text {
        None => {
            out.push(0);
        }
        Some(s) => {
            out.push(1);
            let bytes = s.as_str().as_bytes();
            push_u32_le(out, bytes.len() as u32);
            push_slice(out, bytes);
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    spec fn wf(&self) -> bool {
        self.pos <= self.buf@.len()
    }

    spec fn rem(&self) -> Seq<u8> {
        self.buf@.subrange(self.pos as int, self.buf@.len() as int)
    }

    fn new(buf: &'a [u8]) -> (res: Self)
        ensures
            res.wf(),
            res.pos == 0,
            res.rem() =~= buf@,
    {
        Self { buf, pos: 0 }
    }

    fn take_offset(&mut self, count: usize) -> (res: Result<usize, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            old(self).rem().len() < count ==> res.is_err() && final(self).pos == old(self).pos,
            old(self).rem().len() >= count ==> (
                res == Ok(old(self).pos)
                && final(self).pos == old(self).pos + count
                && final(self).rem() =~= old(self).rem().skip(count as int)
            ),
    {
        if self.buf.len() - self.pos < count {
            return Err(wire_err("a record ends inside a field"));
        }
        let start = self.pos;
        self.pos = start + count;
        Ok(start)
    }

    fn byte(&mut self) -> (res: Result<u8, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 1
                    &&& v == old(self).rem()[0]
                    &&& final(self).pos == old(self).pos + 1
                    &&& old(self).rem() =~= seq![v] + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 1,
            },
    {
        let start = self.take_offset(1)?;
        let v = self.buf[start];
        proof {
            assert(old(self).rem() =~= seq![v] + self.rem());
        }
        Ok(v)
    }

    fn short(&mut self) -> (res: Result<u16, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 2
                    &&& v == spec_u16_from_le_bytes(old(self).rem().subrange(0, 2))
                    &&& final(self).pos == old(self).pos + 2
                    &&& old(self).rem() =~= spec_u16_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 2,
            },
    {
        let start = self.take_offset(2)?;
        let v = (self.buf[start] as u16) | ((self.buf[start + 1] as u16) << 8);
        proof {
            reveal(spec_u16_from_le_bytes);
            lemma_u16_from_to_le(old(self).rem().subrange(0, 2));
            assert(old(self).rem() =~= spec_u16_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    fn word(&mut self) -> (res: Result<u32, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 4
                    &&& v == spec_u32_from_le_bytes(old(self).rem().subrange(0, 4))
                    &&& final(self).pos == old(self).pos + 4
                    &&& old(self).rem() =~= spec_u32_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 4,
            },
    {
        let start = self.take_offset(4)?;
        let v = (self.buf[start] as u32)
            | ((self.buf[start + 1] as u32) << 8)
            | ((self.buf[start + 2] as u32) << 16)
            | ((self.buf[start + 3] as u32) << 24);
        proof {
            reveal(spec_u32_from_le_bytes);
            lemma_u32_from_to_le(old(self).rem().subrange(0, 4));
            assert(old(self).rem() =~= spec_u32_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    fn long(&mut self) -> (res: Result<u64, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(v) => {
                    &&& old(self).rem().len() >= 8
                    &&& v == spec_u64_from_le_bytes(old(self).rem().subrange(0, 8))
                    &&& final(self).pos == old(self).pos + 8
                    &&& old(self).rem() =~= spec_u64_to_le_bytes(v) + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 8,
            },
    {
        let start = self.take_offset(8)?;
        let v = (self.buf[start] as u64)
            | ((self.buf[start + 1] as u64) << 8)
            | ((self.buf[start + 2] as u64) << 16)
            | ((self.buf[start + 3] as u64) << 24)
            | ((self.buf[start + 4] as u64) << 32)
            | ((self.buf[start + 5] as u64) << 40)
            | ((self.buf[start + 6] as u64) << 48)
            | ((self.buf[start + 7] as u64) << 56);
        proof {
            reveal(spec_u64_from_le_bytes);
            lemma_u64_from_to_le(old(self).rem().subrange(0, 8));
            assert(old(self).rem() =~= spec_u64_to_le_bytes(v) + self.rem());
        }
        Ok(v)
    }

    fn digest(&mut self) -> (res: Result<[u8; 32], WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(d) => {
                    &&& old(self).rem().len() >= 32
                    &&& final(self).pos == old(self).pos + 32
                    &&& old(self).rem() =~= d@ + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 32,
            },
    {
        let start = self.take_offset(32)?;
        let mut digest = [0u8; 32];
        let mut i: usize = 0;
        while i < 32
            invariant
                i <= 32,
                start <= self.buf.len() - 32,
                digest@.subrange(0, i as int) =~= self.buf@.subrange(start as int, (start + i) as int),
            decreases 32 - i,
        {
            digest[i] = self.buf[start + i];
            i += 1;
        }
        proof {
            assert(digest@ =~= old(self).rem().subrange(0, 32));
            assert(old(self).rem() =~= digest@ + self.rem());
        }
        Ok(digest)
    }

    fn key(&mut self) -> (res: Result<Key, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(k) => {
                    &&& old(self).rem().len() >= 32
                    &&& final(self).pos == old(self).pos + 32
                    &&& old(self).rem() =~= k.0@ + final(self).rem()
                }
                Err(_) => old(self).rem().len() < 32,
            },
    {
        let d = self.digest()?;
        Ok(Key(d))
    }

    fn length(&mut self, least: usize) -> (res: Result<usize, WireError>)
        requires
            old(self).wf(),
            least > 0,
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(n) => {
                    &&& n <= u32::MAX
                    &&& (n as int) * (least as int) <= final(self).rem().len()
                    &&& old(self).rem() =~= spec_u32_to_le_bytes(n as u32) + final(self).rem()
                }
                Err(_) => {
                    old(self).rem().len() < 4
                        || (spec_u32_from_le_bytes(old(self).rem().subrange(0, 4)) as int)
                            * (least as int) > old(self).rem().len() - 4
                }
            },
    {
        let raw = self.word()?;
        let length = raw as usize;
        let rem = self.buf.len() - self.pos;
        if length > rem / least {
            proof {
                assert((length as int) * (least as int) > rem as int) by (nonlinear_arith)
                    requires
                        least > 0,
                        length > rem / least,
;
            }
            return Err(wire_err("a list is longer than its record"));
        }
        proof {
            assert((length as int) * (least as int) <= rem as int) by (nonlinear_arith)
                requires
                    least > 0,
                    length <= rem / least,
;
        }
        Ok(length)
    }

    fn keys(&mut self) -> (res: Result<Vec<Key>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ks) => {
                    &&& ks@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_keys(ks@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(32)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Key> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_keys_body(out@) + self.rem(),
            decreases count - i,
        {
            let k = self.key()?;
            let ghost prev_out = out@;
            out.push(k);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == k);
                assert(spec_keys_body(out@) =~= spec_keys_body(prev_out) + k.0@);
                assert(after_len =~= spec_keys_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_keys(out@) + self.rem());
        }
        Ok(out)
    }

    fn run(&mut self) -> (res: Result<Run, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(r) => old(self).rem() =~= spec_encode_run(r) + final(self).rem(),
                Err(_) => old(self).rem().len() < 9,
            },
    {
        let r0 = self.byte()?;
        let r1 = self.word()?;
        let r2 = self.word()?;
        proof {
            assert(old(self).rem() =~= spec_encode_run((r0, r1, r2)) + self.rem());
        }
        Ok((r0, r1, r2))
    }

    fn runs(&mut self) -> (res: Result<Vec<Run>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(rs) => {
                    &&& rs@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_runs(rs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Run> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_runs_body(out@) + self.rem(),
            decreases count - i,
        {
            let r = self.run()?;
            let ghost prev_out = out@;
            out.push(r);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == r);
                assert(spec_runs_body(out@) =~= spec_runs_body(prev_out) + spec_encode_run(r));
                assert(after_len =~= spec_runs_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_runs(out@) + self.rem());
        }
        Ok(out)
    }

    fn stamps(&mut self) -> (res: Result<Stamps, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ss) => {
                    &&& ss@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_stamps(ss@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Stamps = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_stamps_body(out@) + self.rem(),
            decreases count - i,
        {
            let g = self.byte()?;
            let seq_num = self.long()?;
            let ghost prev_out = out@;
            out.push((GroupId(g), seq_num));
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == (GroupId(g), seq_num));
                assert(spec_stamps_body(out@)
                    =~= spec_stamps_body(prev_out) + seq![g] + spec_u64_to_le_bytes(seq_num));
                assert(after_len =~= spec_stamps_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_stamps(out@) + self.rem());
        }
        Ok(out)
    }

    fn flag(&mut self) -> (res: Result<bool, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(b) => old(self).rem() =~= seq![if b { 1u8 } else { 0u8 }] + final(self).rem(),
                Err(_) => old(self).rem().len() < 1 || (old(self).rem()[0] != 0 && old(self).rem()[0] != 1),
            },
    {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(wire_err_u8("", other, " is not a flag")),
        }
    }

    fn opt_bytes(&mut self) -> (res: Result<Option<Vec<u8>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(None) => old(self).rem() =~= spec_encode_opt_bytes(None) + final(self).rem(),
                Ok(Some(v)) => {
                    &&& v@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_opt_bytes(Some(v@)) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        if !self.flag()? {
            return Ok(None);
        }
        let length = self.length(1)?;
        let start = self.take_offset(length)?;
        let mut bytes: Vec<u8> = Vec::with_capacity(length);
        let mut i: usize = 0;
        while i < length
            invariant
                i <= length,
                start <= self.buf.len() - length,
                bytes@ =~= self.buf@.subrange(start as int, (start + i) as int),
            decreases length - i,
        {
            bytes.push(self.buf[start + i]);
            proof {
                assert(self.buf@.subrange(start as int, (start + i + 1) as int)
                    =~= self.buf@.subrange(start as int, (start + i) as int).push(self.buf@[(start + i) as int]));
            }
            i += 1;
        }
        proof {
            assert(bytes@ =~= self.buf@.subrange(start as int, (start + length) as int));
            assert(old(self).rem() =~= spec_encode_opt_bytes(Some(bytes@)) + self.rem());
        }
        Ok(Some(bytes))
    }

    fn end(&self) -> (res: Result<(), WireError>)
        requires
            self.wf(),
        ensures
            res.is_ok() <==> self.rem().len() == 0,
    {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(wire_err("a record has bytes after its last field"))
        }
    }
}

/// The request number a record begins with, readable even when the rest is malformed.
pub fn number(record: &[u8]) -> (res: Option<RequestId>)
    ensures
        record@.len() < 8 ==> res.is_none(),
        record@.len() >= 8 ==> res == Some(RequestId(spec_u64_from_le_bytes(record@.subrange(0, 8)))),
{
    if record.len() < 8 {
        return None;
    }
    let id = (record[0] as u64)
        | ((record[1] as u64) << 8)
        | ((record[2] as u64) << 16)
        | ((record[3] as u64) << 24)
        | ((record[4] as u64) << 32)
        | ((record[5] as u64) << 40)
        | ((record[6] as u64) << 48)
        | ((record[7] as u64) << 56);
    proof {
        reveal(spec_u64_from_le_bytes);
    }
    Some(RequestId(id))
}

/// Any encoded [`Request`] record begins with its [`RequestId`], so [`number`] always recovers it.
pub proof fn lemma_number_of_encoded_request(id: RequestId, req: Request)
    ensures
        spec_encode_request(id, req).len() >= 8,
        spec_u64_from_le_bytes(spec_encode_request(id, req).subrange(0, 8)) == id.0,
{
    lemma_u64_to_from_le(id.0);
    assert(spec_encode_request(id, req).subrange(0, 8) =~= spec_u64_to_le_bytes(id.0));
}

/// Any encoded [`Completion`] record begins with its [`RequestId`], so [`number`] always recovers it.
pub proof fn lemma_number_of_encoded_completion(id: RequestId, comp: Completion)
    ensures
        spec_encode_completion(id, comp).len() >= 8,
        spec_u64_from_le_bytes(spec_encode_completion(id, comp).subrange(0, 8)) == id.0,
{
    lemma_u64_to_from_le(id.0);
    assert(spec_encode_completion(id, comp).subrange(0, 8) =~= spec_u64_to_le_bytes(id.0));
}

/// Intermediate decoded form of [`Request`] carrying raw UTF-8 bytes for `Import::lender.endpoint`
/// so all wire-level bounds checks and framing invariants verify inside `verus!`.
enum DecodedRequest {
    Ready(Request),
    Import {
        owner: OwnerId,
        tables: Vec<(u8, u32, u32)>,
        endpoint: Option<Vec<u8>>,
        session: u32,
        lender_owner: OwnerId,
        push: bool,
        transport: TransportCode,
        trace: u64,
    },
}

impl DecodedRequest {
    spec fn spec_encode(self, id: RequestId) -> Seq<u8> {
        match self {
            Self::Ready(req) => spec_encode_request(id, req),
            Self::Import {
                owner,
                tables,
                endpoint,
                session,
                lender_owner,
                push,
                transport,
                trace,
            } => {
                let ep = match endpoint {
                    Some(v) => Some(v@),
                    None => None,
                };
                spec_u64_to_le_bytes(id.0)
                    + seq![19u8]
                    + spec_u64_to_le_bytes(owner.0)
                    + spec_encode_runs(tables@)
                    + spec_encode_opt_bytes(ep)
                    + spec_u32_to_le_bytes(session)
                    + spec_u64_to_le_bytes(lender_owner.0)
                    + seq![if push { 1u8 } else { 0u8 }]
                    + seq![transport.0]
                    + spec_u64_to_le_bytes(trace)
            }
        }
    }
}

fn push_blocks(out: &mut Vec<u8>, blocks: &[Vec<Run>])
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(blocks@.len() as u32)
            + spec_blocks_body(blocks@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(blocks@.len() as u32);
    push_u32_le(out, blocks.len() as u32);
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            i <= blocks@.len(),
            out@ =~= base + spec_blocks_body(blocks@.subrange(0, i as int)),
        decreases blocks@.len() - i,
    {
        let ghost prev = blocks@.subrange(0, i as int);
        let ghost next = blocks@.subrange(0, (i + 1) as int);
        push_runs(out, blocks[i].as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == blocks@[i as int]);
            assert(spec_blocks_body(next)
                =~= spec_blocks_body(prev) + spec_encode_runs(blocks@[i as int]@));
            assert((base + spec_blocks_body(prev)) + spec_encode_runs(blocks@[i as int]@)
                =~= base + spec_blocks_body(next));
        }
        i += 1;
    }
    proof {
        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
    }
}

fn push_u64s(out: &mut Vec<u8>, parts: &[u64])
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(parts@.len() as u32)
            + spec_u64s_body(parts@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(parts@.len() as u32);
    push_u32_le(out, parts.len() as u32);
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
            out@ =~= base + spec_u64s_body(parts@.subrange(0, i as int)),
        decreases parts@.len() - i,
    {
        let ghost prev = parts@.subrange(0, i as int);
        let ghost next = parts@.subrange(0, (i + 1) as int);
        push_u64_le(out, parts[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == parts@[i as int]);
            assert(spec_u64s_body(next)
                =~= spec_u64s_body(prev) + spec_u64_to_le_bytes(parts@[i as int]));
            assert((base + spec_u64s_body(prev)) + spec_u64_to_le_bytes(parts@[i as int])
                =~= base + spec_u64s_body(next));
        }
        i += 1;
    }
    proof {
        assert(parts@.subrange(0, parts@.len() as int) =~= parts@);
    }
}

fn push_listing_entries(out: &mut Vec<u8>, keys: &[(Key, u8, u16, u8, Groups, Groups)])
    ensures
        final(out)@ =~= old(out)@ + spec_u32_to_le_bytes(keys@.len() as u32)
            + spec_listing_body(keys@),
{
    let ghost base = out@ + spec_u32_to_le_bytes(keys@.len() as u32);
    push_u32_le(out, keys.len() as u32);
    let mut i: usize = 0;
    while i < keys.len()
        invariant
            i <= keys@.len(),
            out@ =~= base + spec_listing_body(keys@.subrange(0, i as int)),
        decreases keys@.len() - i,
    {
        let ghost prev = keys@.subrange(0, i as int);
        let ghost next = keys@.subrange(0, (i + 1) as int);
        let (key, class, tokens, tiers, groups, hosts) = keys[i];
        push_slice(out, &key.0);
        out.push(class);
        push_u16_le(out, tokens);
        out.push(tiers);
        push_u64_le(out, groups);
        push_u64_le(out, hosts);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == keys@[i as int]);
            assert(spec_listing_body(next)
                =~= spec_listing_body(prev) + spec_encode_listing_entry(keys@[i as int]));
            assert((base + spec_listing_body(prev)) + spec_encode_listing_entry(keys@[i as int])
                =~= base + spec_listing_body(next));
        }
        i += 1;
    }
    proof {
        assert(keys@.subrange(0, keys@.len() as int) =~= keys@);
    }
}

fn read_blocks(reader: &mut Reader<'_>) -> (res: Result<Vec<Vec<Run>>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(bs) => {
                &&& bs@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(bs@.len() as u32)
                    + spec_blocks_body(bs@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(4)?;
    let ghost after_len = reader.rem();
    let mut blocks: Vec<Vec<Run>> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            blocks@.len() == i,
            after_len =~= spec_blocks_body(blocks@) + reader.rem(),
        decreases count - i,
    {
        let runs = reader.runs()?;
        let ghost prev = blocks@;
        blocks.push(runs);
        proof {
            assert(blocks@.drop_last() =~= prev);
            assert(blocks@.last() == runs);
            assert(spec_blocks_body(blocks@) =~= spec_blocks_body(prev) + spec_encode_runs(runs@));
            assert(after_len =~= spec_blocks_body(blocks@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(blocks@.len() as u32)
            + spec_blocks_body(blocks@) + reader.rem());
    }
    Ok(blocks)
}

fn read_u64s(reader: &mut Reader<'_>) -> (res: Result<Vec<u64>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(ps) => {
                &&& ps@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(ps@.len() as u32)
                    + spec_u64s_body(ps@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(8)?;
    let ghost after_len = reader.rem();
    let mut parts: Vec<u64> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            parts@.len() == i,
            after_len =~= spec_u64s_body(parts@) + reader.rem(),
        decreases count - i,
    {
        let p = reader.long()?;
        let ghost prev = parts@;
        parts.push(p);
        proof {
            assert(parts@.drop_last() =~= prev);
            assert(parts@.last() == p);
            assert(spec_u64s_body(parts@) =~= spec_u64s_body(prev) + spec_u64_to_le_bytes(p));
            assert(after_len =~= spec_u64s_body(parts@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(parts@.len() as u32)
            + spec_u64s_body(parts@) + reader.rem());
    }
    Ok(parts)
}

fn read_listing_entries(
    reader: &mut Reader<'_>,
) -> (res: Result<Vec<(Key, u8, u16, u8, Groups, Groups)>, WireError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).buf == old(reader).buf,
        match res {
            Ok(ks) => {
                &&& ks@.len() <= u32::MAX
                &&& old(reader).rem() =~= spec_u32_to_le_bytes(ks@.len() as u32)
                    + spec_listing_body(ks@) + final(reader).rem()
            }
            Err(_) => true,
        },
{
    let count = reader.length(52)?;
    let ghost after_len = reader.rem();
    let mut keys: Vec<(Key, u8, u16, u8, Groups, Groups)> = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count
        invariant
            i <= count,
            count <= u32::MAX,
            reader.wf(),
            reader.buf == old(reader).buf,
            keys@.len() == i,
            after_len =~= spec_listing_body(keys@) + reader.rem(),
        decreases count - i,
    {
        let k = reader.key()?;
        let class = reader.byte()?;
        let tokens = reader.short()?;
        let tiers = reader.byte()?;
        let groups = reader.long()?;
        let hosts = reader.long()?;
        let entry = (k, class, tokens, tiers, groups, hosts);
        let ghost prev = keys@;
        keys.push(entry);
        proof {
            assert(keys@.drop_last() =~= prev);
            assert(keys@.last() == entry);
            assert(spec_listing_body(keys@)
                =~= spec_listing_body(prev) + spec_encode_listing_entry(entry));
            assert(after_len =~= spec_listing_body(keys@) + reader.rem());
        }
        i += 1;
    }
    proof {
        assert(old(reader).rem() =~= spec_u32_to_le_bytes(keys@.len() as u32)
            + spec_listing_body(keys@) + reader.rem());
    }
    Ok(keys)
}

impl Request {
    fn encode_part_a(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Attach {.. }
                    | Self::Detach {.. }
                    | Self::Allocate {.. }
                    | Self::Pin {.. }
                    | Self::Release {.. }
                    | Self::Commit {.. }
                    | Self::Clone {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Attach { owner, group } => {
                record.push(0);
                push_u64_le(record, owner.0);
                record.push(group.0);
            }
            Self::Detach { owner, after } => {
                record.push(1);
                push_u64_le(record, owner.0);
                push_stamps(record, after);
            }
            Self::Allocate { owner, class, at, count, units } => {
                record.push(2);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_u32_le(record, *count);
                push_u32_le(record, *units);
            }
            Self::Pin { owner, class, at, keys } => {
                record.push(3);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_keys(record, keys.as_slice());
            }
            Self::Release { owner, class, at, count, after } => {
                record.push(4);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_u32_le(record, *count);
                push_stamps(record, after);
            }
            Self::Commit { owner, class, at, key, tokens, after } => {
                record.push(5);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_slice(record, &key.0);
                push_u16_le(record, *tokens);
                push_stamps(record, after);
            }
            Self::Clone { owner, class, at, key } => {
                record.push(6);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_slice(record, &key.0);
            }
            _ => {}
        }
    }

    fn encode_part_b(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Lend {.. }
                    | Self::Evict {.. }
                    | Self::Victims {.. }
                    | Self::Load {.. }
                    | Self::Store {.. }
                    | Self::Save {.. }
                    | Self::Restore {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Lend { owner, lease, after } => {
                record.push(7);
                push_u64_le(record, owner.0);
                push_u64_le(record, *lease);
                push_stamps(record, after);
            }
            Self::Evict { keys } => {
                record.push(8);
                push_keys(record, keys.as_slice());
            }
            Self::Victims { region, keys } => {
                record.push(9);
                record.push(*region);
                push_keys(record, keys.as_slice());
            }
            Self::Load { owner, class, at, keys } => {
                let ghost base = record@;
                record.push(10);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                push_keys(record, keys.as_slice());
                proof {
                    assert(record@ =~= base + seq![10u8] + spec_u64_to_le_bytes(owner.0)
                        + seq![*class] + spec_u32_to_le_bytes(*at) + spec_encode_keys(keys@));
                }
            }
            Self::Store { group, keys, tier } => {
                let ghost base = record@;
                record.push(11);
                record.push(group.0);
                push_keys(record, keys.as_slice());
                record.push(tier_byte(*tier));
                proof {
                    assert(record@ =~= base + seq![11u8] + seq![group.0]
                        + spec_encode_keys(keys@) + seq![spec_tier_byte(*tier)]);
                }
            }
            Self::Save { owner, key, units } => {
                record.push(12);
                push_u64_le(record, owner.0);
                push_slice(record, &key.0);
                push_u32_le(record, *units);
            }
            Self::Restore { owner, key } => {
                record.push(13);
                push_u64_le(record, owner.0);
                push_slice(record, &key.0);
            }
            _ => {}
        }
    }

    fn encode_import(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(*self, Self::Import {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        if let Self::Import {
            owner,
            tables,
            lender,
            push,
            transport,
            trace,
        } = self
        {
            let ghost base = record@;
            let ghost hdr = spec_u64_to_le_bytes(id.0);
            push_u64_le(record, id.0);
            let ghost b0 = seq![19u8];
            record.push(19);
            proof {
                assert(record@ == (base + hdr) + b0);
                lemma_seq_append(base, hdr, b0);
            }
            let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
            push_u64_le(record, owner.0);
            proof {
                lemma_seq_append(base, hdr + b0, spec_u64_to_le_bytes(owner.0));
                lemma_seq_append(hdr, b0, spec_u64_to_le_bytes(owner.0));
            }
            let ghost b2 = b1 + spec_encode_runs(tables@);
            push_runs(record, tables.as_slice());
            proof {
                lemma_seq_append(base, hdr + b1, spec_encode_runs(tables@));
                lemma_seq_append(hdr, b1, spec_encode_runs(tables@));
            }
            let ghost ep = match &lender.endpoint {
                Some(s) => Some(encode_utf8(s@)),
                None => None,
            };
            let ghost b3 = b2 + spec_encode_opt_bytes(ep);
            push_opt_text(record, &lender.endpoint);
            proof {
                lemma_seq_append(base, hdr + b2, spec_encode_opt_bytes(ep));
                lemma_seq_append(hdr, b2, spec_encode_opt_bytes(ep));
            }
            let ghost b4 = b3 + spec_u32_to_le_bytes(lender.session);
            push_u32_le(record, lender.session);
            proof {
                lemma_seq_append(base, hdr + b3, spec_u32_to_le_bytes(lender.session));
                lemma_seq_append(hdr, b3, spec_u32_to_le_bytes(lender.session));
            }
            let ghost b5 = b4 + spec_u64_to_le_bytes(lender.owner.0);
            push_u64_le(record, lender.owner.0);
            proof {
                lemma_seq_append(base, hdr + b4, spec_u64_to_le_bytes(lender.owner.0));
                lemma_seq_append(hdr, b4, spec_u64_to_le_bytes(lender.owner.0));
            }
            let push_b = if *push { 1u8 } else { 0u8 };
            let ghost b6 = b5 + seq![push_b];
            record.push(push_b);
            proof {
                assert(record@ == (base + (hdr + b5)) + seq![push_b]);
                lemma_seq_append(base, hdr + b5, seq![push_b]);
                lemma_seq_append(hdr, b5, seq![push_b]);
            }
            let ghost b7 = b6 + seq![transport.0];
            record.push(transport.0);
            proof {
                assert(record@ == (base + (hdr + b6)) + seq![transport.0]);
                lemma_seq_append(base, hdr + b6, seq![transport.0]);
                lemma_seq_append(hdr, b6, seq![transport.0]);
            }
            let ghost b8 = b7 + spec_u64_to_le_bytes(*trace);
            push_u64_le(record, *trace);
            proof {
                lemma_seq_append(base, hdr + b7, spec_u64_to_le_bytes(*trace));
                lemma_seq_append(hdr, b7, spec_u64_to_le_bytes(*trace));
                assert(spec_encode_request(id, *self) == hdr + b8);
            }
        }
    }

    fn encode_part_c(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Finish {.. }
                    | Self::Prefetch {.. }
                    | Self::List
                    | Self::Resize {.. }
                    | Self::Tail {.. }
                    | Self::Replicate {.. }
                    | Self::Import {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        match self {
            Self::Import {.. } => {
                self.encode_import(id, record);
            }
            Self::Finish { copy, ok, after } => {
                push_u64_le(record, id.0);
                record.push(14);
                push_u64_le(record, copy.0);
                record.push(if *ok { 1 } else { 0 });
                push_stamps(record, after);
            }
            Self::Prefetch { group, class, units, keys, deadline } => {
                push_u64_le(record, id.0);
                record.push(15);
                record.push(group.0);
                record.push(*class);
                push_u32_le(record, *units);
                push_keys(record, keys.as_slice());
                push_u64_le(record, *deadline);
            }
            Self::List => {
                push_u64_le(record, id.0);
                record.push(16);
            }
            Self::Resize { region, units } => {
                push_u64_le(record, id.0);
                record.push(17);
                record.push(*region);
                push_u32_le(record, *units);
            }
            Self::Tail { region, units } => {
                push_u64_le(record, id.0);
                record.push(20);
                record.push(*region);
                push_u32_le(record, *units);
            }
            Self::Replicate { owner, class, at, from, group, after } => {
                push_u64_le(record, id.0);
                record.push(18);
                push_u64_le(record, owner.0);
                record.push(*class);
                push_u32_le(record, *at);
                record.push(*from);
                record.push(group.0);
                push_stamps(record, after);
            }
            _ => {}
        }
    }

    /// Appends the wire record of this request under `id` to `record`.
    pub fn encode(&self, id: RequestId, record: &mut Vec<u8>)
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        match self {
            Self::Attach {.. }
            | Self::Detach {.. }
            | Self::Allocate {.. }
            | Self::Pin {.. }
            | Self::Release {.. }
            | Self::Commit {.. }
            | Self::Clone {.. } => self.encode_part_a(id, record),
            Self::Lend {.. }
            | Self::Evict {.. }
            | Self::Victims {.. }
            | Self::Load {.. }
            | Self::Store {.. }
            | Self::Save {.. }
            | Self::Restore {.. } => self.encode_part_b(id, record),
            Self::Finish {.. }
            | Self::Prefetch {.. }
            | Self::List
            | Self::Resize {.. }
            | Self::Tail {.. }
            | Self::Replicate {.. }
            | Self::Import {.. } => self.encode_part_c(id, record),
        }
    }

    fn decode_commit(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![5u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let owner = OwnerId(reader.long()?);
        let class = reader.byte()?;
        let at = reader.word()?;
        let ghost mid = reader.rem();
        proof {
            assert(old(reader).rem() =~= spec_u64_to_le_bytes(owner.0) + seq![class]
                + spec_u32_to_le_bytes(at) + mid);
        }
        let key = reader.key()?;
        let tokens = reader.short()?;
        let after = reader.stamps()?;
        proof {
            assert(mid =~= key.0@ + spec_u16_to_le_bytes(tokens)
                + spec_encode_stamps(after@) + reader.rem());
        }
        Ok(DecodedRequest::Ready(Self::Commit {
            owner,
            class,
            at,
            key,
            tokens,
            after,
        }))
    }

    fn decode_allocate(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![2u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![2u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let count = reader.word()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_u32_to_le_bytes(count);
        proof {
            lemma_seq_step(b3, spec_u32_to_le_bytes(count), r4, r3);
        }
        let units = reader.word()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u32_to_le_bytes(units);
        let decoded = DecodedRequest::Ready(Self::Allocate {
            owner,
            class,
            at,
            count,
            units,
        });
        proof {
            lemma_seq_step(b4, spec_u32_to_le_bytes(units), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(decoded)
    }

    fn decode_release(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![4u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![4u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let count = reader.word()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_u32_to_le_bytes(count);
        proof {
            lemma_seq_step(b3, spec_u32_to_le_bytes(count), r4, r3);
        }
        let after = reader.stamps()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Release {
            owner,
            class,
            at,
            count,
            after,
        });
        proof {
            lemma_seq_step(b4, spec_encode_stamps(after@), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(decoded)
    }

    fn decode_pin(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![3u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![3u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        let decoded = DecodedRequest::Ready(Self::Pin {
            owner,
            class,
            at,
            keys,
        });
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(decoded)
    }

    fn decode_tag_a(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            tag <= 6,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            0 => Ok(DecodedRequest::Ready(Self::Attach {
                owner: OwnerId(reader.long()?),
                group: GroupId(reader.byte()?),
            })),
            1 => Ok(DecodedRequest::Ready(Self::Detach {
                owner: OwnerId(reader.long()?),
                after: reader.stamps()?,
            })),
            2 => Self::decode_allocate(Ghost(id), reader),
            3 => Self::decode_pin(Ghost(id), reader),
            4 => Self::decode_release(Ghost(id), reader),
            5 => Self::decode_commit(Ghost(id), reader),
            _ => Ok(DecodedRequest::Ready(Self::Clone {
                owner: OwnerId(reader.long()?),
                class: reader.byte()?,
                at: reader.word()?,
                key: reader.key()?,
            })),
        }
    }

    fn decode_load(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![10u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![10u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let at = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(at);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(at), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        let decoded = DecodedRequest::Ready(Self::Load {
            owner,
            class,
            at,
            keys,
        });
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(decoded)
    }

    fn decode_store(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![11u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![11u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let keys = reader.keys()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_keys(keys@);
        proof {
            lemma_seq_step(b1, spec_encode_keys(keys@), r2, r1);
        }
        let tier_raw = reader.byte()?;
        let tier = match tier_raw {
            1 => Medium::Host,
            2 => Medium::Remote,
            other => return Err(wire_err_u8("a store names tier ", other, "")),
        };
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + seq![spec_tier_byte(tier)];
        let decoded = DecodedRequest::Ready(Self::Store { group, keys, tier });
        proof {
            assert(tier_raw == spec_tier_byte(tier));
            lemma_seq_step(b2, seq![spec_tier_byte(tier)], r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    fn decode_lend(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![7u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![7u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let lease = reader.long()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u64_to_le_bytes(lease);
        proof {
            lemma_seq_step(b1, spec_u64_to_le_bytes(lease), r2, r1);
        }
        let after = reader.stamps()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Lend { owner, lease, after });
        proof {
            lemma_seq_step(b2, spec_encode_stamps(after@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    fn decode_save(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![12u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![12u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let key = reader.key()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + key.0@;
        proof {
            lemma_seq_step(b1, key.0@, r2, r1);
        }
        let units = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(units);
        let decoded = DecodedRequest::Ready(Self::Save { owner, key, units });
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(units), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    /// Decodes request variants 7 through 13 after the record's identity and tag.
    ///
    /// Every variant of three or more fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far. Proving such a variant's re-encoding inline
    /// leaves the solver to rediscover the concatenation's associativity through extensional
    /// sequence reasoning, and with several such variants sharing one query that search grows
    /// large enough for its cost to vary with the queries the solver ran before it.
    fn decode_tag_b(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            7 <= tag && tag <= 13,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            7 => Self::decode_lend(Ghost(id), reader),
            8 => Ok(DecodedRequest::Ready(Self::Evict {
                keys: reader.keys()?,
            })),
            9 => Ok(DecodedRequest::Ready(Self::Victims {
                region: reader.byte()?,
                keys: reader.keys()?,
            })),
            10 => Self::decode_load(Ghost(id), reader),
            11 => Self::decode_store(Ghost(id), reader),
            12 => Self::decode_save(Ghost(id), reader),
            _ => Ok(DecodedRequest::Ready(Self::Restore {
                owner: OwnerId(reader.long()?),
                key: reader.key()?,
            })),
        }
    }

    fn decode_replicate(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![18u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let owner = OwnerId(reader.long()?);
        let class = reader.byte()?;
        let at = reader.word()?;
        let ghost mid = reader.rem();
        proof {
            assert(old(reader).rem() =~= spec_u64_to_le_bytes(owner.0) + seq![class]
                + spec_u32_to_le_bytes(at) + mid);
        }
        let from = reader.byte()?;
        let group = GroupId(reader.byte()?);
        let after = reader.stamps()?;
        proof {
            assert(mid =~= seq![from] + seq![group.0] + spec_encode_stamps(after@) + reader.rem());
        }
        Ok(DecodedRequest::Ready(Self::Replicate {
            owner,
            class,
            at,
            from,
            group,
            after,
        }))
    }

    fn decode_import(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![19u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = spec_u64_to_le_bytes(id.0) + seq![19u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let tables = reader.runs()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_runs(tables@);
        proof {
            lemma_seq_step(b1, spec_encode_runs(tables@), r2, r1);
        }
        let endpoint = reader.opt_bytes()?;
        let ghost r3 = reader.rem();
        let ghost ep = match &endpoint {
            Some(v) => Some(v@),
            None => None,
        };
        let ghost b3 = b2 + spec_encode_opt_bytes(ep);
        proof {
            lemma_seq_step(b2, spec_encode_opt_bytes(ep), r3, r2);
        }
        let session = reader.word()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_u32_to_le_bytes(session);
        proof {
            lemma_seq_step(b3, spec_u32_to_le_bytes(session), r4, r3);
        }
        let lender_owner = OwnerId(reader.long()?);
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u64_to_le_bytes(lender_owner.0);
        proof {
            lemma_seq_step(b4, spec_u64_to_le_bytes(lender_owner.0), r5, r4);
        }
        let push = reader.flag()?;
        let ghost r6 = reader.rem();
        let ghost b6 = b5 + seq![if push { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b5, seq![if push { 1u8 } else { 0u8 }], r6, r5);
        }
        let code = reader.byte()?;
        if code > 1 {
            return Err(wire_err_u8("an import names transport ", code, ""));
        }
        let ghost r7 = reader.rem();
        let ghost b7 = b6 + seq![code];
        proof {
            lemma_seq_step(b6, seq![code], r7, r6);
        }
        let trace = reader.long()?;
        let ghost r8 = reader.rem();
        let ghost b8 = b7 + spec_u64_to_le_bytes(trace);
        let decoded = DecodedRequest::Import {
            owner,
            tables,
            endpoint,
            session,
            lender_owner,
            push,
            transport: TransportCode(code),
            trace,
        };
        proof {
            lemma_seq_step(b7, spec_u64_to_le_bytes(trace), r8, r7);
            assert(b0 + r0 == b8 + r8);
            assert(decoded.spec_encode(id) == b8);
        }
        Ok(decoded)
    }

    fn decode_prefetch(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![15u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![15u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let class = reader.byte()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![class];
        proof {
            lemma_seq_step(b1, seq![class], r2, r1);
        }
        let units = reader.word()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_u32_to_le_bytes(units);
        proof {
            lemma_seq_step(b2, spec_u32_to_le_bytes(units), r3, r2);
        }
        let keys = reader.keys()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_keys(keys@);
        proof {
            lemma_seq_step(b3, spec_encode_keys(keys@), r4, r3);
        }
        let deadline = reader.long()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_u64_to_le_bytes(deadline);
        let decoded = DecodedRequest::Ready(Self::Prefetch {
            group,
            class,
            units,
            keys,
            deadline,
        });
        proof {
            lemma_seq_step(b4, spec_u64_to_le_bytes(deadline), r5, r4);
            assert(b0 + r0 == b5 + r5);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b5);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b5, r5, b5 + r5);
        }
        Ok(decoded)
    }

    fn decode_tag_c(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            14 <= tag && tag <= 20,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            14 => Ok(DecodedRequest::Ready(Self::Finish {
                copy: RequestId(reader.long()?),
                ok: reader.flag()?,
                after: reader.stamps()?,
            })),
            15 => Self::decode_prefetch(Ghost(id), reader),
            16 => Ok(DecodedRequest::Ready(Self::List)),
            17 => Ok(DecodedRequest::Ready(Self::Resize {
                region: reader.byte()?,
                units: reader.word()?,
            })),
            18 => Self::decode_replicate(Ghost(id), reader),
            19 => Self::decode_import(Ghost(id), reader),
            _ => Ok(DecodedRequest::Ready(Self::Tail {
                region: reader.byte()?,
                units: reader.word()?,
            })),
        }
    }

    /// Verified wire decoder proving bounds safety and exact encode-decode soundness:
    /// every decoded request re-encodes to the exact input byte sequence.
    fn decode_raw(record: &[u8]) -> (res: Result<(RequestId, DecodedRequest), WireError>)
        ensures
            match res {
                Ok((id, decoded)) => record@ =~= decoded.spec_encode(id),
                Err(_) => true,
            },
    {
        let mut reader = Reader::new(record);
        let id = RequestId(reader.long()?);
        let tag = reader.byte()?;
        let request = if tag <= 6 {
            Self::decode_tag_a(Ghost(id), tag, &mut reader)?
        } else if tag <= 13 {
            Self::decode_tag_b(Ghost(id), tag, &mut reader)?
        } else if tag <= 20 {
            Self::decode_tag_c(Ghost(id), tag, &mut reader)?
        } else {
            return Err(wire_err_u8(
                "request variant ",
                tag,
                " is of no version this build speaks (13)",
            ));
        };
        reader.end()?;
        proof {
            assert(record@ =~= request.spec_encode(id));
        }
        Ok((id, request))
    }
}

proof fn lemma_seq_append(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        (a + b) + c == a + (b + c),
{
    assert((a + b) + c =~= a + (b + c));
}

proof fn lemma_seq_step(prefix: Seq<u8>, chunk: Seq<u8>, rest: Seq<u8>, rem: Seq<u8>)
    requires
        rem == chunk + rest,
    ensures
        prefix + rem == (prefix + chunk) + rest,
{
    assert(prefix + rem =~= (prefix + chunk) + rest);
}

proof fn lemma_seq_step2(
    prefix: Seq<u8>,
    c1: Seq<u8>,
    c2: Seq<u8>,
    rest: Seq<u8>,
    rem: Seq<u8>,
)
    requires
        rem == c1 + c2 + rest,
    ensures
        prefix + rem == (prefix + c1 + c2) + rest,
{
    assert(prefix + rem =~= (prefix + c1 + c2) + rest);
}

impl Completion {
    fn encode_part_a(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Done
                    | Self::Refused {.. }
                    | Self::Full {.. }
                    | Self::Attached {.. }
                    | Self::Allocated {.. }
                    | Self::Pinned {.. }
                    | Self::Committed
                    | Self::Duplicate
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Done => {
                record.push(0);
            }
            Self::Refused { cause } => {
                record.push(1);
                record.push(cause_byte(*cause));
            }
            Self::Full { region } => {
                record.push(2);
                record.push(*region);
            }
            Self::Attached { slot } => {
                record.push(3);
                push_u32_le(record, *slot);
            }
            Self::Allocated { runs, evicted } => {
                record.push(4);
                push_runs(record, runs.as_slice());
                push_keys(record, evicted.as_slice());
            }
            Self::Pinned { blocks, host } => {
                record.push(5);
                push_blocks(record, blocks.as_slice());
                push_u32_le(record, *host);
            }
            Self::Committed => {
                record.push(6);
            }
            Self::Duplicate => {
                record.push(7);
            }
            _ => {}
        }
    }

    fn encode_copy(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(*self, Self::Copy {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        if let Self::Copy {
            group,
            keys,
            from,
            to,
            evicted,
            encodings,
            parts,
        } = self
        {
            let ghost base = record@;
            let ghost hdr = spec_u64_to_le_bytes(id.0);
            push_u64_le(record, id.0);
            let ghost b0 = seq![8u8];
            record.push(8);
            proof {
                assert(record@ == (base + hdr) + b0);
                lemma_seq_append(base, hdr, b0);
            }
            let ghost b1 = b0 + seq![group.0];
            record.push(group.0);
            proof {
                assert(record@ == (base + (hdr + b0)) + seq![group.0]);
                lemma_seq_append(base, hdr + b0, seq![group.0]);
                lemma_seq_append(hdr, b0, seq![group.0]);
            }
            let ghost b2 = b1 + spec_encode_keys(keys@);
            push_keys(record, keys.as_slice());
            proof {
                lemma_seq_append(base, hdr + b1, spec_encode_keys(keys@));
                lemma_seq_append(hdr, b1, spec_encode_keys(keys@));
            }
            let ghost b3 = b2 + spec_encode_runs(from@);
            push_runs(record, from.as_slice());
            proof {
                lemma_seq_append(base, hdr + b2, spec_encode_runs(from@));
                lemma_seq_append(hdr, b2, spec_encode_runs(from@));
            }
            let ghost b4 = b3 + spec_encode_runs(to@);
            push_runs(record, to.as_slice());
            proof {
                lemma_seq_append(base, hdr + b3, spec_encode_runs(to@));
                lemma_seq_append(hdr, b3, spec_encode_runs(to@));
            }
            let ghost b5 = b4 + spec_encode_keys(evicted@);
            push_keys(record, evicted.as_slice());
            proof {
                lemma_seq_append(base, hdr + b4, spec_encode_keys(evicted@));
                lemma_seq_append(hdr, b4, spec_encode_keys(evicted@));
            }
            let ghost enc_bytes = match *encodings {
                None => seq![0u8],
                Some((src, dst)) => seq![1u8] + src@ + dst@,
            };
            let ghost before_enc = record@;
            match encodings {
                Some((source, destination)) => {
                    record.push(1);
                    push_slice(record, source);
                    push_slice(record, destination);
                    proof {
                        assert(record@ =~= before_enc + enc_bytes);
                    }
                }
                None => {
                    record.push(0);
                    proof {
                        assert(record@ =~= before_enc + enc_bytes);
                    }
                }
            }
            let ghost b6 = b5 + enc_bytes;
            proof {
                lemma_seq_append(base, hdr + b5, enc_bytes);
                lemma_seq_append(hdr, b5, enc_bytes);
            }
            let ghost plen = spec_u32_to_le_bytes(parts@.len() as u32);
            let ghost pbody = spec_u64s_body(parts@);
            let ghost b7 = b6 + plen;
            let ghost b8 = b7 + pbody;
            push_u64s(record, parts.as_slice());
            proof {
                lemma_seq_append(base, hdr + b6, plen);
                lemma_seq_append(hdr, b6, plen);
                lemma_seq_append(base, hdr + b7, pbody);
                lemma_seq_append(hdr, b7, pbody);
                assert(spec_encode_completion(id, *self) == hdr + b8);
            }
        }
    }

    fn encode_part_b(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Copy {.. }
                    | Self::Cloned
                    | Self::Loaded
                    | Self::Stored {.. }
                    | Self::Saved
                    | Self::Restored
                    | Self::Imported {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        match self {
            Self::Copy {.. } => {
                self.encode_copy(id, record);
            }
            Self::Cloned => {
                push_u64_le(record, id.0);
                record.push(9);
            }
            Self::Loaded => {
                push_u64_le(record, id.0);
                record.push(10);
            }
            Self::Stored { keys } => {
                push_u64_le(record, id.0);
                record.push(11);
                push_keys(record, keys.as_slice());
            }
            Self::Saved => {
                push_u64_le(record, id.0);
                record.push(12);
            }
            Self::Restored => {
                push_u64_le(record, id.0);
                record.push(13);
            }
            Self::Imported { runs, evicted } => {
                push_u64_le(record, id.0);
                record.push(14);
                push_runs(record, runs.as_slice());
                push_keys(record, evicted.as_slice());
            }
            _ => {}
        }
    }

    fn encode_part_c(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Failed
                    | Self::Evicted {.. }
                    | Self::Prefetched {.. }
                    | Self::Listing {.. }
                    | Self::Resized {.. }
                    | Self::Replicated {.. }
                    | Self::Tail {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Failed => {
                record.push(15);
            }
            Self::Evicted { keys } => {
                record.push(16);
                push_keys(record, keys.as_slice());
            }
            Self::Prefetched { found, evicted } => {
                record.push(17);
                push_u32_le(record, *found);
                push_keys(record, evicted.as_slice());
            }
            Self::Listing { keys } => {
                record.push(18);
                push_listing_entries(record, keys.as_slice());
            }
            Self::Resized { units, evicted } => {
                record.push(19);
                push_u32_le(record, *units);
                push_keys(record, evicted.as_slice());
            }
            Self::Replicated { runs, evicted } => {
                record.push(20);
                push_runs(record, runs.as_slice());
                push_keys(record, evicted.as_slice());
            }
            Self::Tail { keys } => {
                record.push(21);
                push_keys(record, keys.as_slice());
            }
            _ => {}
        }
    }

    /// Appends the wire record of this completion of request `id` to `record`.
    pub fn encode(&self, id: RequestId, record: &mut Vec<u8>)
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        match self {
            Self::Done
            | Self::Refused {.. }
            | Self::Full {.. }
            | Self::Attached {.. }
            | Self::Allocated {.. }
            | Self::Pinned {.. }
            | Self::Committed
            | Self::Duplicate => self.encode_part_a(id, record),
            Self::Copy {.. }
            | Self::Cloned
            | Self::Loaded
            | Self::Stored {.. }
            | Self::Saved
            | Self::Restored
            | Self::Imported {.. } => self.encode_part_b(id, record),
            Self::Failed
            | Self::Evicted {.. }
            | Self::Prefetched {.. }
            | Self::Listing {.. }
            | Self::Resized {.. }
            | Self::Replicated {.. }
            | Self::Tail {.. } => self.encode_part_c(id, record),
        }
    }

    fn decode_tag_a(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            tag <= 7,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            0 => Ok(Self::Done),
            1 => {
                let cause = match reader.byte()? {
                    0 => Cause::Owner,
                    1 => Cause::Position,
                    2 => Cause::Key,
                    3 => Cause::Group,
                    4 => Cause::Class,
                    5 => Cause::Size,
                    6 => Cause::Copy,
                    7 => Cause::Request,
                    other => {
                        return Err(wire_err_u8("a refusal states cause ", other, ""));
                    }
                };
                Ok(Self::Refused { cause })
            }
            2 => Ok(Self::Full {
                region: reader.byte()?,
            }),
            3 => Ok(Self::Attached {
                slot: reader.word()?,
            }),
            4 => Ok(Self::Allocated {
                runs: reader.runs()?,
                evicted: reader.keys()?,
            }),
            5 => {
                let blocks = read_blocks(reader)?;
                let host = reader.word()?;
                Ok(Self::Pinned { blocks, host })
            }
            6 => Ok(Self::Committed),
            _ => Ok(Self::Duplicate),
        }
    }

    fn read_opt_encodings(
        reader: &mut Reader<'_>,
    ) -> (res: Result<Option<([u8; 32], [u8; 32])>, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(None) => old(reader).rem() =~= seq![0u8] + final(reader).rem(),
                Ok(Some((src, dst))) => old(reader).rem()
                    =~= (seq![1u8] + src@ + dst@) + final(reader).rem(),
                Err(_) => true,
            },
    {
        if reader.flag()? {
            let src = reader.digest()?;
            let dst = reader.digest()?;
            proof {
                assert(old(reader).rem() =~= (seq![1u8] + src@ + dst@) + reader.rem());
            }
            Ok(Some((src, dst)))
        } else {
            Ok(None)
        }
    }

    fn decode_copy(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![8u8] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![8u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let keys = reader.keys()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_keys(keys@);
        proof {
            lemma_seq_step(b1, spec_encode_keys(keys@), r2, r1);
        }
        let from = reader.runs()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_runs(from@);
        proof {
            lemma_seq_step(b2, spec_encode_runs(from@), r3, r2);
        }
        let to = reader.runs()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_runs(to@);
        proof {
            lemma_seq_step(b3, spec_encode_runs(to@), r4, r3);
        }
        let evicted = reader.keys()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b4 + spec_encode_keys(evicted@);
        proof {
            lemma_seq_step(b4, spec_encode_keys(evicted@), r5, r4);
        }
        let encodings = Self::read_opt_encodings(reader)?;
        let ghost r6 = reader.rem();
        let ghost enc_bytes = match encodings {
            None => seq![0u8],
            Some((src, dst)) => seq![1u8] + src@ + dst@,
        };
        let ghost b6 = b5 + enc_bytes;
        proof {
            lemma_seq_step(b5, enc_bytes, r6, r5);
        }
        let parts = read_u64s(reader)?;
        let ghost r7 = reader.rem();
        let ghost plen = spec_u32_to_le_bytes(parts@.len() as u32);
        let ghost pbody = spec_u64s_body(parts@);
        let ghost b8 = b6 + plen + pbody;
        let comp = Self::Copy {
            group,
            keys,
            from,
            to,
            evicted,
            encodings,
            parts,
        };
        proof {
            lemma_seq_step2(b6, plen, pbody, r7, r6);
            assert(b0 + r0 == b8 + r7);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b8);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b8, r7, b8 + r7);
        }
        Ok(comp)
    }

    fn decode_tag_b(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            8 <= tag && tag <= 14,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            8 => Self::decode_copy(Ghost(id), reader),
            9 => Ok(Self::Cloned),
            10 => Ok(Self::Loaded),
            11 => Ok(Self::Stored {
                keys: reader.keys()?,
            }),
            12 => Ok(Self::Saved),
            13 => Ok(Self::Restored),
            _ => Ok(Self::Imported {
                runs: reader.runs()?,
                evicted: reader.keys()?,
            }),
        }
    }

    fn decode_tag_c(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            15 <= tag && tag <= 21,
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![tag] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        match tag {
            15 => Ok(Self::Failed),
            16 => Ok(Self::Evicted {
                keys: reader.keys()?,
            }),
            17 => Ok(Self::Prefetched {
                found: reader.word()?,
                evicted: reader.keys()?,
            }),
            18 => Ok(Self::Listing {
                keys: read_listing_entries(reader)?,
            }),
            19 => Ok(Self::Resized {
                units: reader.word()?,
                evicted: reader.keys()?,
            }),
            20 => Ok(Self::Replicated {
                runs: reader.runs()?,
                evicted: reader.keys()?,
            }),
            _ => Ok(Self::Tail {
                keys: reader.keys()?,
            }),
        }
    }

    /// Reads a completion and the number of the request it responds to from a wire record.
    ///
    /// # Errors
    ///
    /// Returns [`WireError`] when the record is malformed or of another version.
    pub fn decode(record: &[u8]) -> (res: Result<(RequestId, Self), WireError>)
        ensures
            match res {
                Ok((id, comp)) => record@ =~= spec_encode_completion(id, comp),
                Err(_) => true,
            },
    {
        let mut reader = Reader::new(record);
        let id = RequestId(reader.long()?);
        let tag = reader.byte()?;
        let completion = if tag <= 7 {
            Self::decode_tag_a(Ghost(id), tag, &mut reader)?
        } else if tag <= 14 {
            Self::decode_tag_b(Ghost(id), tag, &mut reader)?
        } else if tag <= 21 {
            Self::decode_tag_c(Ghost(id), tag, &mut reader)?
        } else {
            return Err(wire_err_u8(
                "completion variant ",
                tag,
                " is of no version this build speaks (13)",
            ));
        };
        reader.end()?;
        proof {
            assert(record@ =~= spec_encode_completion(id, completion));
        }
        Ok((id, completion))
    }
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
                push,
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
                    push,
                    transport,
                    trace,
                }
            }
        };
        Ok((id, req))
    }
}

#[cfg(not(verus_keep_ghost))]
#[allow(dead_code)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename = "Versions"))]
struct VersionsWire {
    oldest: u32,
    newest: u32,
}

#[cfg(not(verus_keep_ghost))]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_window_agreement_and_bounds() {
        let a = Versions::new(10, 13);
        let b = Versions::new(12, 15);
        assert_eq!(a.agree(b), Some(13));
        assert_eq!(b.agree(a), Some(13));
        assert!(a.speaks(10));
        assert!(a.speaks(13));
        assert!(!a.speaks(14));
        assert_eq!(Versions::stated(0, 0), None);
        assert_eq!(Versions::stated(5, 3), None);
        assert_eq!(Versions::stated(5, 0), Some(Versions::one(5)));
        assert_eq!(Versions::stated(5, 7), Some(Versions::new(5, 7)));
        assert_eq!(Versions::new(1, 2).agree(Versions::new(3, 4)), None);
    }

    #[test]
    fn group_id_bit_handles_in_and_out_of_range() {
        assert_eq!(GroupId(0).bit(), 1);
        assert_eq!(GroupId(63).bit(), 1u64 << 63);
        assert_eq!(GroupId(64).bit(), 0);
        assert_eq!(GroupId(255).bit(), 0);
    }

    #[test]
    fn wire_records_round_trip() {
        let req = Request::Import {
            owner: OwnerId(9),
            tables: vec![(0, 1, 2)],
            lender: Lender {
                endpoint: Some("host:1234".into()),
                session: 42,
                owner: OwnerId(7),
            },
            push: true,
            transport: TransportCode(1),
            trace: 99,
        };
        let mut buf = Vec::new();
        req.encode(RequestId(55), &mut buf);
        assert_eq!(number(&buf), Some(RequestId(55)));
        assert_eq!(Request::decode(&buf).unwrap(), (RequestId(55), req));

        let comp = Completion::Copy {
            group: GroupId(2),
            keys: vec![Key([3; 32])],
            from: vec![(1, 2, 3)],
            to: vec![(4, 5, 6)],
            evicted: vec![Key([4; 32])],
            encodings: Some(([5; 32], [6; 32])),
            parts: vec![7, 8],
        };
        let mut cbuf = Vec::new();
        comp.encode(RequestId(77), &mut cbuf);
        assert_eq!(number(&cbuf), Some(RequestId(77)));
        assert_eq!(Completion::decode(&cbuf).unwrap(), (RequestId(77), comp));
    }
}
