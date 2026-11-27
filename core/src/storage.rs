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
        VERSIONS.spec_oldest() == 16,
        VERSIONS.spec_newest() == 16,
{
    Versions {
        oldest: 16,
        newest: 16,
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
    // NAME-PENDING: `context`; `kv_cache_spec` (vLLM v1 `KVCacheSpec`, vllm/v1/kv_cache_interface.py).
    pub context: Option<Context>,
    /// The pages of one block, `(bytes, alignment)` each, in the order the kernels read them.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    // NAME-PENDING: `pages`; `page_sizes` (vLLM v1 `KVCacheSpec.page_size_bytes`), `shapes` (NumPy array shape).
    pub pages: Vec<(u64, u64)>,
}

/// How a context grows with its request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(rename_all = "snake_case"))]
// NAME-PENDING: `Context`; `KVCacheSpec` with `Appended` as `FullAttentionSpec` and `Overwritten` as `MambaSpec` (vLLM v1, vllm/v1/kv_cache_interface.py).
pub enum Context {
    /// Appended to as the request advances: one block every `positions` positions.
    Appended { positions: u32 },
    /// Kept once per request and overwritten as it advances (a recurrent state): one block.
    Overwritten,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
// NAME-PENDING: `Page` (Linux mm `struct page`; vLLM PagedAttention, Kwon et al., SOSP 2023); `Block` (vLLM `KVCacheBlock`).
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
// NAME-PENDING: `Location`; `Backing` (Linux mm backing store, `struct backing_dev_info`), `Tier` (Linux mm/memory-tiers.c).
pub enum Location {
    Page(Page),
    Tier(u32),
}

/// A page a step needs, or a copy the base may keep, as the queue pair's allocator is asked for
/// it (`evoserve::allocator::Demand`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
// NAME-PENDING: `Demand`; `AllocContext` (Linux mm/internal.h `struct alloc_context`), `Reservation` (Linux hugetlb reservations, mm/hugetlb.c).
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
    /// The quota of arena `arena` changed: it takes `bytes`, which it does when it grows, and when
    /// it shrinks once no page it holds reaches past them (`Completion::Resized`).
    Resize {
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
        push: bool,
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
    // NAME-PENDING: `Grow`; `AllocExtend` (SGLang `TokenToKVPoolAllocator.alloc_extend`), `AppendSlots` (vLLM v0 `BlockSpaceManager.append_slots`).
    // NAME-PENDING: reach `(class, through)`; `ExtendRange` (SGLang `extend_seq_lens` per request), `Reservation` (Linux hugetlb `struct resv_map`).
    Grow {
        group: GroupId,
        stamp: u64,
        items: Vec<(OwnerId, Vec<(u8, u32)>)>,
    },
    /// The allocator's answer to the question `question` (`Completion::Ask`): `offsets` to
    /// `allocate`, `moves` to `migrate`. The Storage Server answers the question it holds with it.
    // NAME-PENDING: `Answer`; `Reply` (seL4 `seL4_Reply`; L4 IPC reply, Liedtke 1995).
    Answer {
        question: u64,
        offsets: Vec<Option<u64>>,
        moves: Vec<(Page, Location)>,
    },
    /// The end of the move `id` (`Completion::Move`): `ok` when its copy and the repointing of
    /// its tables were carried out, with the stamps of the last batches launched with the page's
    /// old place.
    // NAME-PENDING: `Moved`; `Migrated` (Linux mm/migrate.c `migrate_pages`, `nr_succeeded`).
    Moved {
        id: u64,
        ok: bool,
        after: Stamps,
    },
    /// A new allocator instance answers the queue pair's questions from now on: the next
    /// question states every place its arenas hold.
    // NAME-PENDING: `Instance`; `Register` (Linux `register_shrinker`), `Rebind` (Zircon `zx_pager_create` binding a pager to its VMOs).
    Instance,
    /// The queue pair takes the lease of the ledger that holds arena region `arena`, as an engine
    /// does when it is promoted: from now on its allocator answers for every arena of that ledger,
    /// and its `Grow`s place pages there. The session must map every arena of the ledger. The
    /// previous lessee's open question and waiting demands end short, and its pages stay its own
    /// blocks', which no move of the new lessee's allocator touches. A session granted the lease
    /// at its admission (the first to name the arenas, or the first after the lessee's session
    /// closed) needs none.
    // NAME-PENDING: `Lease`; `Lease` (Gray and Cheriton, SOSP 1989; Chubby), `Grant` (L4 grant, Liedtke 1995).
    Lease {
        arena: u32,
    },
}

/// The result a completion on the buffer pool's completion queue carries.
///
/// `Ask`, `Move`, `Freed` and `Returned` respond to no request: they are written under request
/// number 0, which no request takes.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// A question to the queue pair's allocator, which `Request::Answer` answers:
    /// `allocate(demands)`, or `migrate(demands)` when `migrate`. `held` states every place the
    /// queue pair's arenas hold, to an allocator instance that answers its first question.
    // NAME-PENDING: `Ask`; `Fault` (the L4 pager protocol: the kernel sends a page fault to the user-level pager, Liedtke 1995; seL4 fault endpoints), `Upcall` (Clark, SOSP 1985).
    Ask {
        question: u64,
        migrate: bool,
        demands: Vec<Demand>,
        held: Option<Vec<Page>>,
    },
    /// The pages of a `Grow` item: every block of each context class up to the position the item
    /// reaches in it is placed, `through` is the furthest of the positions its appended classes
    /// reach, and `blocks` states the new blocks as `(class, position, pages)`.
    // NAME-PENDING: `Place`; `Map` (L4 `map` operation, Liedtke 1995; seL4 `seL4_ARM_Page_Map`).
    Place {
        owner: OwnerId,
        through: u32,
        blocks: Vec<(u8, u32, Vec<Page>)>,
    },
    /// A move to carry out: copy `page` to `to` after the batches `after`, repoint the tables,
    /// and report its end with `Request::Moved`.
    // NAME-PENDING: `Move`; `Migrate` (Linux mm/migrate.c `migrate_pages`).
    Move {
        id: u64,
        page: Page,
        to: Location,
        after: Stamps,
    },
    /// Places the queue pair's allocator learns are free (`Allocator::deallocate`).
    // NAME-PENDING: `Freed`; `Unmap` (L4 `unmap`, Liedtke 1995), `ReleasePages` (Linux mm/swap.c `release_pages`).
    Freed {
        pages: Vec<Page>,
    },
    /// A request's pages found no room once the allocator migrated, or a region no units: the
    /// owner's whose context it grew, if any. Nothing of it is held.
    // NAME-PENDING: `Shortage`; `Oom` (Linux mm/oom_kill.c), `Preempted` (vLLM scheduler preemption by recomputation).
    Shortage {
        owner: Option<OwnerId>,
    },
    /// The lend of the queue pair's owner `owner` ended (`Request::Lend`): its importer gave it
    /// back or its lease passed, and the pool released the owner as a `Detach` releases it. Only
    /// the queue pair whose `Lend` took effect is told.
    Returned {
        owner: OwnerId,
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

/// Spec encoding of one entry of an import's tables, `(class, first position, count)`.
pub open spec fn spec_encode_table(table: (u8, u32, u32)) -> Seq<u8> {
    seq![table.0] + spec_u32_to_le_bytes(table.1) + spec_u32_to_le_bytes(table.2)
}

/// Spec encoding of an import's tables (without the leading count).
pub open spec fn spec_tables_body(tables: Seq<(u8, u32, u32)>) -> Seq<u8>
    decreases tables.len(),
{
    if tables.len() == 0 {
        Seq::empty()
    } else {
        spec_tables_body(tables.drop_last()) + spec_encode_table(tables.last())
    }
}

/// Spec encoding of an import's length-prefixed tables.
pub open spec fn spec_encode_tables(tables: Seq<(u8, u32, u32)>) -> Seq<u8> {
    spec_u32_to_le_bytes(tables.len() as u32) + spec_tables_body(tables)
}

/// Spec encoding of one [`Page`].
pub open spec fn spec_encode_page(page: Page) -> Seq<u8> {
    spec_u32_to_le_bytes(page.arena) + spec_u64_to_le_bytes(page.offset) + spec_u64_to_le_bytes(page.bytes)
}

/// Spec encoding of a sequence of pages (without the leading count).
pub open spec fn spec_pages_body(pages: Seq<Page>) -> Seq<u8>
    decreases pages.len(),
{
    if pages.len() == 0 {
        Seq::empty()
    } else {
        spec_pages_body(pages.drop_last()) + spec_encode_page(pages.last())
    }
}

/// Spec encoding of a length-prefixed page list.
pub open spec fn spec_encode_pages(pages: Seq<Page>) -> Seq<u8> {
    spec_u32_to_le_bytes(pages.len() as u32) + spec_pages_body(pages)
}

/// Spec encoding of one [`Location`].
pub open spec fn spec_encode_location(location: Location) -> Seq<u8> {
    match location {
        Location::Page(page) => seq![0u8] + spec_encode_page(page),
        Location::Tier(tier) => seq![1u8] + spec_u32_to_le_bytes(tier),
    }
}

/// Spec encoding of what a demand copies.
pub open spec fn spec_encode_copy_of(copy_of: Option<Location>) -> Seq<u8> {
    match copy_of {
        None => seq![0u8],
        Some(location) => seq![1u8] + spec_encode_location(location),
    }
}

/// Spec encoding of one [`Demand`].
pub open spec fn spec_encode_demand(d: Demand) -> Seq<u8> {
    spec_u64_to_le_bytes(d.owner.0)
        + spec_u32_to_le_bytes(d.context)
        + spec_u32_to_le_bytes(d.position)
        + spec_u32_to_le_bytes(d.arena)
        + spec_u64_to_le_bytes(d.bytes)
        + spec_u64_to_le_bytes(d.align)
        + seq![if d.optional { 1u8 } else { 0u8 }]
        + spec_encode_copy_of(d.copy_of)
}

/// Spec encoding of a sequence of demands (without the leading count).
pub open spec fn spec_demands_body(demands: Seq<Demand>) -> Seq<u8>
    decreases demands.len(),
{
    if demands.len() == 0 {
        Seq::empty()
    } else {
        spec_demands_body(demands.drop_last()) + spec_encode_demand(demands.last())
    }
}

/// Spec encoding of a length-prefixed demand list.
pub open spec fn spec_encode_demands(demands: Seq<Demand>) -> Seq<u8> {
    spec_u32_to_le_bytes(demands.len() as u32) + spec_demands_body(demands)
}

/// Spec encoding of one offset an allocator answered.
pub open spec fn spec_encode_offset(offset: Option<u64>) -> Seq<u8> {
    match offset {
        None => seq![0u8],
        Some(o) => seq![1u8] + spec_u64_to_le_bytes(o),
    }
}

/// Spec encoding of a sequence of offsets (without the leading count).
pub open spec fn spec_offsets_body(offsets: Seq<Option<u64>>) -> Seq<u8>
    decreases offsets.len(),
{
    if offsets.len() == 0 {
        Seq::empty()
    } else {
        spec_offsets_body(offsets.drop_last()) + spec_encode_offset(offsets.last())
    }
}

/// Spec encoding of a length-prefixed offset list.
pub open spec fn spec_encode_offsets(offsets: Seq<Option<u64>>) -> Seq<u8> {
    spec_u32_to_le_bytes(offsets.len() as u32) + spec_offsets_body(offsets)
}

/// Spec encoding of one move an allocator answered.
pub open spec fn spec_encode_move(m: (Page, Location)) -> Seq<u8> {
    spec_encode_page(m.0) + spec_encode_location(m.1)
}

/// Spec encoding of a sequence of moves (without the leading count).
pub open spec fn spec_moves_body(moves: Seq<(Page, Location)>) -> Seq<u8>
    decreases moves.len(),
{
    if moves.len() == 0 {
        Seq::empty()
    } else {
        spec_moves_body(moves.drop_last()) + spec_encode_move(moves.last())
    }
}

/// Spec encoding of a length-prefixed move list.
pub open spec fn spec_encode_moves(moves: Seq<(Page, Location)>) -> Seq<u8> {
    spec_u32_to_le_bytes(moves.len() as u32) + spec_moves_body(moves)
}

/// Spec encoding of one reach of a `Grow` item: a context class and the position after the last
/// one its owner's step needs placed in it.
pub open spec fn spec_encode_reach(reach: (u8, u32)) -> Seq<u8> {
    seq![reach.0] + spec_u32_to_le_bytes(reach.1)
}

/// Spec encoding of a sequence of reaches (without the leading count).
pub open spec fn spec_reaches_body(reaches: Seq<(u8, u32)>) -> Seq<u8>
    decreases reaches.len(),
{
    if reaches.len() == 0 {
        Seq::empty()
    } else {
        spec_reaches_body(reaches.drop_last()) + spec_encode_reach(reaches.last())
    }
}

/// Spec encoding of a length-prefixed reach list.
pub open spec fn spec_encode_reaches(reaches: Seq<(u8, u32)>) -> Seq<u8> {
    spec_u32_to_le_bytes(reaches.len() as u32) + spec_reaches_body(reaches)
}

/// Spec encoding of one item of a `Grow`: its owner and the reach of each of its context classes.
pub open spec fn spec_encode_item(item: (OwnerId, Vec<(u8, u32)>)) -> Seq<u8> {
    spec_u64_to_le_bytes(item.0.0) + spec_encode_reaches(item.1@)
}

/// Spec encoding of a sequence of `Grow` items (without the leading count).
pub open spec fn spec_items_body(items: Seq<(OwnerId, Vec<(u8, u32)>)>) -> Seq<u8>
    decreases items.len(),
{
    if items.len() == 0 {
        Seq::empty()
    } else {
        spec_items_body(items.drop_last()) + spec_encode_item(items.last())
    }
}

/// Spec encoding of a length-prefixed item list.
pub open spec fn spec_encode_items(items: Seq<(OwnerId, Vec<(u8, u32)>)>) -> Seq<u8> {
    spec_u32_to_le_bytes(items.len() as u32) + spec_items_body(items)
}

/// Spec encoding of one block a `Place` states: its class, position and pages.
pub open spec fn spec_encode_placed(block: (u8, u32, Vec<Page>)) -> Seq<u8> {
    seq![block.0] + spec_u32_to_le_bytes(block.1) + spec_encode_pages(block.2@)
}

/// Spec encoding of a sequence of placed blocks (without the leading count).
pub open spec fn spec_placed_body(blocks: Seq<(u8, u32, Vec<Page>)>) -> Seq<u8>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::empty()
    } else {
        spec_placed_body(blocks.drop_last()) + spec_encode_placed(blocks.last())
    }
}

/// Spec encoding of a length-prefixed list of placed blocks.
pub open spec fn spec_encode_placed_blocks(blocks: Seq<(u8, u32, Vec<Page>)>) -> Seq<u8> {
    spec_u32_to_le_bytes(blocks.len() as u32) + spec_placed_body(blocks)
}

/// Spec encoding of the places a question states as held.
pub open spec fn spec_encode_held(held: Option<Vec<Page>>) -> Seq<u8> {
    match held {
        None => seq![0u8],
        Some(pages) => seq![1u8] + spec_encode_pages(pages@),
    }
}

/// Spec encoding of an optional owner.
pub open spec fn spec_encode_opt_owner(owner: Option<OwnerId>) -> Seq<u8> {
    match owner {
        None => seq![0u8],
        Some(o) => seq![1u8] + spec_u64_to_le_bytes(o.0),
    }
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

/// Spec encoding of a sequence of page lists (`Vec<Vec<Page>>`, without leading count).
pub open spec fn spec_blocks_body(blocks: Seq<Vec<Page>>) -> Seq<u8>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Seq::empty()
    } else {
        spec_blocks_body(blocks.drop_last()) + spec_encode_pages(blocks.last()@)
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
        Request::Resize { arena, bytes } => {
            seq![17u8] + spec_u32_to_le_bytes(arena) + spec_u64_to_le_bytes(bytes)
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
                + spec_encode_tables(tables@)
                + spec_encode_opt_bytes(endpoint_bytes)
                + spec_u32_to_le_bytes(lender.session)
                + spec_u64_to_le_bytes(lender.owner.0)
                + seq![if push { 1u8 } else { 0u8 }]
                + seq![transport.0]
                + spec_u64_to_le_bytes(trace)
        }
        Request::Grow { group, stamp, items } => {
            seq![21u8] + seq![group.0] + spec_u64_to_le_bytes(stamp) + spec_encode_items(items@)
        }
        Request::Answer { question, offsets, moves } => {
            seq![22u8]
                + spec_u64_to_le_bytes(question)
                + spec_encode_offsets(offsets@)
                + spec_encode_moves(moves@)
        }
        Request::Moved { id, ok, after } => {
            seq![23u8]
                + spec_u64_to_le_bytes(id)
                + seq![if ok { 1u8 } else { 0u8 }]
                + spec_encode_stamps(after@)
        }
        Request::Instance => seq![24u8],
        Request::Lease { arena } => seq![25u8] + spec_u32_to_le_bytes(arena),
    }
}

/// Spec encoding of a [`Completion`] record under `id`.
pub open spec fn spec_encode_completion(id: RequestId, comp: Completion) -> Seq<u8> {
    spec_u64_to_le_bytes(id.0) + match comp {
        Completion::Done => seq![0u8],
        Completion::Refused { cause } => seq![1u8] + seq![spec_cause_byte(cause)],
        Completion::Attached { slot } => seq![3u8] + spec_u32_to_le_bytes(slot),
        Completion::Pinned { blocks, host } => {
            seq![5u8]
                + spec_u32_to_le_bytes(blocks@.len() as u32)
                + spec_blocks_body(blocks@)
                + spec_u32_to_le_bytes(host)
        }
        Completion::Committed => seq![6u8],
        Completion::Duplicate => seq![7u8],
        Completion::Copy { group, keys, from, to, encodings, parts } => {
            let enc_bytes = match encodings {
                None => seq![0u8],
                Some((src, dst)) => seq![1u8] + src@ + dst@,
            };
            seq![8u8]
                + seq![group.0]
                + spec_encode_keys(keys@)
                + spec_encode_pages(from@)
                + spec_encode_pages(to@)
                + enc_bytes
                + spec_u32_to_le_bytes(parts@.len() as u32)
                + spec_u64s_body(parts@)
        }
        Completion::Cloned => seq![9u8],
        Completion::Loaded => seq![10u8],
        Completion::Stored { keys } => seq![11u8] + spec_encode_keys(keys@),
        Completion::Saved => seq![12u8],
        Completion::Restored => seq![13u8],
        Completion::Imported { pages } => seq![14u8] + spec_encode_pages(pages@),
        Completion::Failed => seq![15u8],
        Completion::Evicted { keys } => seq![16u8] + spec_encode_keys(keys@),
        Completion::Prefetched { found } => seq![17u8] + spec_u32_to_le_bytes(found),
        Completion::Listing { keys } => {
            seq![18u8] + spec_u32_to_le_bytes(keys@.len() as u32) + spec_listing_body(keys@)
        }
        Completion::Resized { bytes } => seq![19u8] + spec_u64_to_le_bytes(bytes),
        Completion::Replicated { pages } => seq![20u8] + spec_encode_pages(pages@),
        Completion::Ask { question, migrate, demands, held } => {
            seq![22u8]
                + spec_u64_to_le_bytes(question)
                + seq![if migrate { 1u8 } else { 0u8 }]
                + spec_encode_demands(demands@)
                + spec_encode_held(held)
        }
        Completion::Place { owner, through, blocks } => {
            seq![23u8]
                + spec_u64_to_le_bytes(owner.0)
                + spec_u32_to_le_bytes(through)
                + spec_encode_placed_blocks(blocks@)
        }
        Completion::Move { id, page, to, after } => {
            seq![24u8]
                + spec_u64_to_le_bytes(id)
                + spec_encode_page(page)
                + spec_encode_location(to)
                + spec_encode_stamps(after@)
        }
        Completion::Freed { pages } => seq![25u8] + spec_encode_pages(pages@),
        Completion::Shortage { owner } => seq![26u8] + spec_encode_opt_owner(owner),
        Completion::Returned { owner } => seq![27u8] + spec_u64_to_le_bytes(owner.0),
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

fn push_table(out: &mut Vec<u8>, table: &(u8, u32, u32))
    ensures
        final(out)@ =~= old(out)@ + spec_encode_table(*table),
{
    out.push(table.0);
    push_u32_le(out, table.1);
    push_u32_le(out, table.2);
}

fn push_tables(out: &mut Vec<u8>, tables: &[(u8, u32, u32)])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_tables(tables@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(tables@.len() as u32);
    push_u32_le(out, tables.len() as u32);
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables@.len(),
            out@ =~= base + spec_tables_body(tables@.subrange(0, i as int)),
        decreases tables@.len() - i,
    {
        let ghost prev = tables@.subrange(0, i as int);
        let ghost next = tables@.subrange(0, (i + 1) as int);
        push_table(out, &tables[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == tables@[i as int]);
            assert(spec_tables_body(next) =~= spec_tables_body(prev) + spec_encode_table(tables@[i as int]));
            assert((base + spec_tables_body(prev)) + spec_encode_table(tables@[i as int])
                =~= base + spec_tables_body(next));
        }
        i += 1;
    }
    proof {
        assert(tables@.subrange(0, tables@.len() as int) =~= tables@);
    }
}

fn push_page(out: &mut Vec<u8>, page: &Page)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_page(*page),
{
    push_u32_le(out, page.arena);
    push_u64_le(out, page.offset);
    push_u64_le(out, page.bytes);
}

fn push_pages(out: &mut Vec<u8>, pages: &[Page])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_pages(pages@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(pages@.len() as u32);
    push_u32_le(out, pages.len() as u32);
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            i <= pages@.len(),
            out@ =~= base + spec_pages_body(pages@.subrange(0, i as int)),
        decreases pages@.len() - i,
    {
        let ghost prev = pages@.subrange(0, i as int);
        let ghost next = pages@.subrange(0, (i + 1) as int);
        push_page(out, &pages[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == pages@[i as int]);
            assert(spec_pages_body(next) =~= spec_pages_body(prev) + spec_encode_page(pages@[i as int]));
            assert((base + spec_pages_body(prev)) + spec_encode_page(pages@[i as int])
                =~= base + spec_pages_body(next));
        }
        i += 1;
    }
    proof {
        assert(pages@.subrange(0, pages@.len() as int) =~= pages@);
    }
}

fn push_location(out: &mut Vec<u8>, location: &Location)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_location(*location),
{
    match location {
        Location::Page(page) => {
            out.push(0);
            push_page(out, page);
        }
        Location::Tier(tier) => {
            out.push(1);
            push_u32_le(out, *tier);
        }
    }
}

fn push_copy_of(out: &mut Vec<u8>, copy_of: &Option<Location>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_copy_of(*copy_of),
{
    match copy_of {
        None => out.push(0),
        Some(location) => {
            out.push(1);
            push_location(out, location);
        }
    }
}

fn push_demand(out: &mut Vec<u8>, demand: &Demand)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_demand(*demand),
{
    let ghost base = old(out)@;
    push_u64_le(out, demand.owner.0);
    push_u32_le(out, demand.context);
    push_u32_le(out, demand.position);
    push_u32_le(out, demand.arena);
    push_u64_le(out, demand.bytes);
    push_u64_le(out, demand.align);
    out.push(if demand.optional { 1 } else { 0 });
    push_copy_of(out, &demand.copy_of);
    proof {
        assert(out@ =~= base + spec_u64_to_le_bytes(demand.owner.0) + spec_u32_to_le_bytes(demand.context)
            + spec_u32_to_le_bytes(demand.position) + spec_u32_to_le_bytes(demand.arena)
            + spec_u64_to_le_bytes(demand.bytes) + spec_u64_to_le_bytes(demand.align)
            + seq![if demand.optional { 1u8 } else { 0u8 }] + spec_encode_copy_of(demand.copy_of));
    }
}

fn push_demands(out: &mut Vec<u8>, demands: &[Demand])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_demands(demands@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(demands@.len() as u32);
    push_u32_le(out, demands.len() as u32);
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            i <= demands@.len(),
            out@ =~= base + spec_demands_body(demands@.subrange(0, i as int)),
        decreases demands@.len() - i,
    {
        let ghost prev = demands@.subrange(0, i as int);
        let ghost next = demands@.subrange(0, (i + 1) as int);
        push_demand(out, &demands[i]);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == demands@[i as int]);
            assert(spec_demands_body(next) =~= spec_demands_body(prev) + spec_encode_demand(demands@[i as int]));
            assert((base + spec_demands_body(prev)) + spec_encode_demand(demands@[i as int])
                =~= base + spec_demands_body(next));
        }
        i += 1;
    }
    proof {
        assert(demands@.subrange(0, demands@.len() as int) =~= demands@);
    }
}

fn push_offsets(out: &mut Vec<u8>, offsets: &[Option<u64>])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_offsets(offsets@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(offsets@.len() as u32);
    push_u32_le(out, offsets.len() as u32);
    let mut i: usize = 0;
    while i < offsets.len()
        invariant
            i <= offsets@.len(),
            out@ =~= base + spec_offsets_body(offsets@.subrange(0, i as int)),
        decreases offsets@.len() - i,
    {
        let ghost prev = offsets@.subrange(0, i as int);
        let ghost next = offsets@.subrange(0, (i + 1) as int);
        match offsets[i] {
            None => out.push(0),
            Some(offset) => {
                out.push(1);
                push_u64_le(out, offset);
            }
        }
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == offsets@[i as int]);
            assert(spec_offsets_body(next) =~= spec_offsets_body(prev) + spec_encode_offset(offsets@[i as int]));
            assert((base + spec_offsets_body(prev)) + spec_encode_offset(offsets@[i as int])
                =~= base + spec_offsets_body(next));
        }
        i += 1;
    }
    proof {
        assert(offsets@.subrange(0, offsets@.len() as int) =~= offsets@);
    }
}

fn push_moves(out: &mut Vec<u8>, moves: &[(Page, Location)])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_moves(moves@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(moves@.len() as u32);
    push_u32_le(out, moves.len() as u32);
    let mut i: usize = 0;
    while i < moves.len()
        invariant
            i <= moves@.len(),
            out@ =~= base + spec_moves_body(moves@.subrange(0, i as int)),
        decreases moves@.len() - i,
    {
        let ghost prev = moves@.subrange(0, i as int);
        let ghost next = moves@.subrange(0, (i + 1) as int);
        push_page(out, &moves[i].0);
        push_location(out, &moves[i].1);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == moves@[i as int]);
            assert(spec_moves_body(next) =~= spec_moves_body(prev) + spec_encode_move(moves@[i as int]));
            assert((base + spec_moves_body(prev)) + spec_encode_move(moves@[i as int])
                =~= base + spec_moves_body(next));
        }
        i += 1;
    }
    proof {
        assert(moves@.subrange(0, moves@.len() as int) =~= moves@);
    }
}

fn push_reaches(out: &mut Vec<u8>, reaches: &[(u8, u32)])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_reaches(reaches@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(reaches@.len() as u32);
    push_u32_le(out, reaches.len() as u32);
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            i <= reaches@.len(),
            out@ =~= base + spec_reaches_body(reaches@.subrange(0, i as int)),
        decreases reaches@.len() - i,
    {
        let ghost prev = reaches@.subrange(0, i as int);
        let ghost next = reaches@.subrange(0, (i + 1) as int);
        out.push(reaches[i].0);
        push_u32_le(out, reaches[i].1);
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == reaches@[i as int]);
            assert(spec_reaches_body(next) =~= spec_reaches_body(prev) + spec_encode_reach(reaches@[i as int]));
            assert((base + spec_reaches_body(prev)) + spec_encode_reach(reaches@[i as int])
                =~= base + spec_reaches_body(next));
        }
        i += 1;
    }
    proof {
        assert(reaches@.subrange(0, reaches@.len() as int) =~= reaches@);
    }
}

fn push_items(out: &mut Vec<u8>, items: &[(OwnerId, Vec<(u8, u32)>)])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_items(items@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(items@.len() as u32);
    push_u32_le(out, items.len() as u32);
    let mut i: usize = 0;
    while i < items.len()
        invariant
            i <= items@.len(),
            out@ =~= base + spec_items_body(items@.subrange(0, i as int)),
        decreases items@.len() - i,
    {
        let ghost prev = items@.subrange(0, i as int);
        let ghost next = items@.subrange(0, (i + 1) as int);
        push_u64_le(out, items[i].0.0);
        push_reaches(out, items[i].1.as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == items@[i as int]);
            assert(spec_items_body(next) =~= spec_items_body(prev) + spec_encode_item(items@[i as int]));
            assert((base + spec_items_body(prev)) + spec_encode_item(items@[i as int])
                =~= base + spec_items_body(next));
        }
        i += 1;
    }
    proof {
        assert(items@.subrange(0, items@.len() as int) =~= items@);
    }
}

fn push_placed_blocks(out: &mut Vec<u8>, blocks: &[(u8, u32, Vec<Page>)])
    ensures
        final(out)@ =~= old(out)@ + spec_encode_placed_blocks(blocks@),
{
    let ghost base = old(out)@ + spec_u32_to_le_bytes(blocks@.len() as u32);
    push_u32_le(out, blocks.len() as u32);
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            i <= blocks@.len(),
            out@ =~= base + spec_placed_body(blocks@.subrange(0, i as int)),
        decreases blocks@.len() - i,
    {
        let ghost prev = blocks@.subrange(0, i as int);
        let ghost next = blocks@.subrange(0, (i + 1) as int);
        out.push(blocks[i].0);
        push_u32_le(out, blocks[i].1);
        push_pages(out, blocks[i].2.as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == blocks@[i as int]);
            assert(spec_placed_body(next) =~= spec_placed_body(prev) + spec_encode_placed(blocks@[i as int]));
            assert((base + spec_placed_body(prev)) + spec_encode_placed(blocks@[i as int])
                =~= base + spec_placed_body(next));
        }
        i += 1;
    }
    proof {
        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
    }
}

fn push_held(out: &mut Vec<u8>, held: &Option<Vec<Page>>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_held(*held),
{
    match held {
        None => out.push(0),
        Some(pages) => {
            out.push(1);
            push_pages(out, pages.as_slice());
        }
    }
}

fn push_opt_owner(out: &mut Vec<u8>, owner: &Option<OwnerId>)
    ensures
        final(out)@ =~= old(out)@ + spec_encode_opt_owner(*owner),
{
    match owner {
        None => out.push(0),
        Some(o) => {
            out.push(1);
            push_u64_le(out, o.0);
        }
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

    fn table(&mut self) -> (res: Result<(u8, u32, u32), WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(t) => old(self).rem() =~= spec_encode_table(t) + final(self).rem(),
                Err(_) => old(self).rem().len() < 9,
            },
    {
        let t0 = self.byte()?;
        let t1 = self.word()?;
        let t2 = self.word()?;
        proof {
            assert(old(self).rem() =~= spec_encode_table((t0, t1, t2)) + self.rem());
        }
        Ok((t0, t1, t2))
    }

    fn tables(&mut self) -> (res: Result<Vec<(u8, u32, u32)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ts) => {
                    &&& ts@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_tables(ts@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32, u32)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_tables_body(out@) + self.rem(),
            decreases count - i,
        {
            let t = self.table()?;
            let ghost prev_out = out@;
            out.push(t);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == t);
                assert(spec_tables_body(out@) =~= spec_tables_body(prev_out) + spec_encode_table(t));
                assert(after_len =~= spec_tables_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_tables(out@) + self.rem());
        }
        Ok(out)
    }

    fn page(&mut self) -> (res: Result<Page, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(p) => old(self).rem() =~= spec_encode_page(p) + final(self).rem(),
                Err(_) => true,
            },
    {
        let arena = self.word()?;
        let offset = self.long()?;
        let bytes = self.long()?;
        let page = Page { arena, offset, bytes };
        proof {
            assert(old(self).rem() =~= spec_encode_page(page) + self.rem());
        }
        Ok(page)
    }

    fn pages(&mut self) -> (res: Result<Vec<Page>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ps) => {
                    &&& ps@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_pages(ps@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(20)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Page> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_pages_body(out@) + self.rem(),
            decreases count - i,
        {
            let p = self.page()?;
            let ghost prev_out = out@;
            out.push(p);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == p);
                assert(spec_pages_body(out@) =~= spec_pages_body(prev_out) + spec_encode_page(p));
                assert(after_len =~= spec_pages_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_pages(out@) + self.rem());
        }
        Ok(out)
    }

    fn location(&mut self) -> (res: Result<Location, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(l) => old(self).rem() =~= spec_encode_location(l) + final(self).rem(),
                Err(_) => true,
            },
    {
        let tag = self.byte()?;
        let ghost r1 = self.rem();
        if tag == 0 {
            let page = self.page()?;
            proof {
                assert(old(self).rem() =~= seq![0u8] + r1);
                assert(old(self).rem() =~= spec_encode_location(Location::Page(page)) + self.rem());
            }
            Ok(Location::Page(page))
        } else if tag == 1 {
            let tier = self.word()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_location(Location::Tier(tier)) + self.rem());
            }
            Ok(Location::Tier(tier))
        } else {
            Err(wire_err_u8("a location states kind ", tag, ""))
        }
    }

    fn copy_of(&mut self) -> (res: Result<Option<Location>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(c) => old(self).rem() =~= spec_encode_copy_of(c) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let location = self.location()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_copy_of(Some(location)) + self.rem());
            }
            Ok(Some(location))
        } else {
            Ok(None)
        }
    }

    fn demand(&mut self) -> (res: Result<Demand, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(d) => old(self).rem() =~= spec_encode_demand(d) + final(self).rem(),
                Err(_) => true,
            },
    {
        let ghost r0 = self.rem();
        let owner = OwnerId(self.long()?);
        let ghost r1 = self.rem();
        let context = self.word()?;
        let ghost r2 = self.rem();
        let position = self.word()?;
        let ghost r3 = self.rem();
        let arena = self.word()?;
        let ghost r4 = self.rem();
        let bytes = self.long()?;
        let ghost r5 = self.rem();
        let align = self.long()?;
        let ghost r6 = self.rem();
        let optional = self.flag()?;
        let ghost r7 = self.rem();
        let copy_of = self.copy_of()?;
        let demand = Demand { owner, context, position, arena, bytes, align, optional, copy_of };
        proof {
            let b1 = spec_u64_to_le_bytes(owner.0);
            let b2 = b1 + spec_u32_to_le_bytes(context);
            let b3 = b2 + spec_u32_to_le_bytes(position);
            let b4 = b3 + spec_u32_to_le_bytes(arena);
            let b5 = b4 + spec_u64_to_le_bytes(bytes);
            let b6 = b5 + spec_u64_to_le_bytes(align);
            let b7 = b6 + seq![if optional { 1u8 } else { 0u8 }];
            let b8 = b7 + spec_encode_copy_of(copy_of);
            lemma_seq_step(Seq::empty(), b1, r1, r0);
            lemma_seq_step(b1, spec_u32_to_le_bytes(context), r2, r1);
            lemma_seq_step(b2, spec_u32_to_le_bytes(position), r3, r2);
            lemma_seq_step(b3, spec_u32_to_le_bytes(arena), r4, r3);
            lemma_seq_step(b4, spec_u64_to_le_bytes(bytes), r5, r4);
            lemma_seq_step(b5, spec_u64_to_le_bytes(align), r6, r5);
            lemma_seq_step(b6, seq![if optional { 1u8 } else { 0u8 }], r7, r6);
            lemma_seq_step(b7, spec_encode_copy_of(copy_of), self.rem(), r7);
            assert(Seq::<u8>::empty() + r0 =~= r0);
            assert(spec_encode_demand(demand) == b8);
        }
        Ok(demand)
    }

    fn demands(&mut self) -> (res: Result<Vec<Demand>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ds) => {
                    &&& ds@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_demands(ds@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(38)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Demand> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_demands_body(out@) + self.rem(),
            decreases count - i,
        {
            let d = self.demand()?;
            let ghost prev_out = out@;
            out.push(d);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == d);
                assert(spec_demands_body(out@) =~= spec_demands_body(prev_out) + spec_encode_demand(d));
                assert(after_len =~= spec_demands_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_demands(out@) + self.rem());
        }
        Ok(out)
    }

    fn offset(&mut self) -> (res: Result<Option<u64>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(o) => old(self).rem() =~= spec_encode_offset(o) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let offset = self.long()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_offset(Some(offset)) + self.rem());
            }
            Ok(Some(offset))
        } else {
            Ok(None)
        }
    }

    fn offsets(&mut self) -> (res: Result<Vec<Option<u64>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(os) => {
                    &&& os@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_offsets(os@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(1)?;
        let ghost after_len = self.rem();
        let mut out: Vec<Option<u64>> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_offsets_body(out@) + self.rem(),
            decreases count - i,
        {
            let o = self.offset()?;
            let ghost prev_out = out@;
            out.push(o);
            proof {
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == o);
                assert(spec_offsets_body(out@) =~= spec_offsets_body(prev_out) + spec_encode_offset(o));
                assert(after_len =~= spec_offsets_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_offsets(out@) + self.rem());
        }
        Ok(out)
    }

    fn moves(&mut self) -> (res: Result<Vec<(Page, Location)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(ms) => {
                    &&& ms@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_moves(ms@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(25)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(Page, Location)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_moves_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let page = self.page()?;
            let ghost r1 = self.rem();
            let to = self.location()?;
            let m = (page, to);
            let ghost prev_out = out@;
            out.push(m);
            proof {
                lemma_seq_step(Seq::empty(), spec_encode_page(page), r1, r0);
                lemma_seq_step(spec_encode_page(page), spec_encode_location(to), self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_move(m) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == m);
                assert(spec_moves_body(out@) =~= spec_moves_body(prev_out) + spec_encode_move(m));
                assert(after_len =~= spec_moves_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_moves(out@) + self.rem());
        }
        Ok(out)
    }

    fn reaches(&mut self) -> (res: Result<Vec<(u8, u32)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(rs) => {
                    &&& rs@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_reaches(rs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(5)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_reaches_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let class = self.byte()?;
            let ghost r1 = self.rem();
            let through = self.word()?;
            let reach = (class, through);
            let ghost prev_out = out@;
            out.push(reach);
            proof {
                lemma_seq_step(Seq::empty(), seq![class], r1, r0);
                lemma_seq_step(seq![class], spec_u32_to_le_bytes(through), self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_reach(reach) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == reach);
                assert(spec_reaches_body(out@) =~= spec_reaches_body(prev_out) + spec_encode_reach(reach));
                assert(after_len =~= spec_reaches_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_reaches(out@) + self.rem());
        }
        Ok(out)
    }

    fn items(&mut self) -> (res: Result<Vec<(OwnerId, Vec<(u8, u32)>)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(is) => {
                    &&& is@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_items(is@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(12)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(OwnerId, Vec<(u8, u32)>)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_items_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let owner = OwnerId(self.long()?);
            let ghost r1 = self.rem();
            let reaches = self.reaches()?;
            let ghost encoded = spec_encode_reaches(reaches@);
            let item = (owner, reaches);
            let ghost prev_out = out@;
            out.push(item);
            proof {
                lemma_seq_step(Seq::empty(), spec_u64_to_le_bytes(owner.0), r1, r0);
                lemma_seq_step(spec_u64_to_le_bytes(owner.0), encoded, self.rem(), r1);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(r0 =~= spec_encode_item(item) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(out@.last() == item);
                assert(spec_items_body(out@) =~= spec_items_body(prev_out) + spec_encode_item(item));
                assert(after_len =~= spec_items_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_items(out@) + self.rem());
        }
        Ok(out)
    }

    fn placed_blocks(&mut self) -> (res: Result<Vec<(u8, u32, Vec<Page>)>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(bs) => {
                    &&& bs@.len() <= u32::MAX
                    &&& old(self).rem() =~= spec_encode_placed_blocks(bs@) + final(self).rem()
                }
                Err(_) => true,
            },
    {
        let count = self.length(9)?;
        let ghost after_len = self.rem();
        let mut out: Vec<(u8, u32, Vec<Page>)> = Vec::with_capacity(count);
        let mut i: usize = 0;
        while i < count
            invariant
                i <= count,
                count <= u32::MAX,
                self.wf(),
                self.buf == old(self).buf,
                out@.len() == i,
                after_len =~= spec_placed_body(out@) + self.rem(),
            decreases count - i,
        {
            let ghost r0 = self.rem();
            let class = self.byte()?;
            let ghost r1 = self.rem();
            let at = self.word()?;
            let ghost r2 = self.rem();
            let pages = self.pages()?;
            let ghost pages_view = pages@;
            let block = (class, at, pages);
            let ghost prev_out = out@;
            out.push(block);
            proof {
                lemma_seq_step(Seq::empty(), seq![class], r1, r0);
                lemma_seq_step(seq![class], spec_u32_to_le_bytes(at), r2, r1);
                lemma_seq_step(seq![class] + spec_u32_to_le_bytes(at), spec_encode_pages(pages_view), self.rem(), r2);
                assert(Seq::<u8>::empty() + r0 =~= r0);
                assert(out@.last() == block);
                assert(r0 =~= spec_encode_placed(out@.last()) + self.rem());
                assert(out@.drop_last() =~= prev_out);
                assert(spec_placed_body(out@) =~= spec_placed_body(prev_out) + spec_encode_placed(out@.last()));
                assert(after_len =~= spec_placed_body(out@) + self.rem());
            }
            i += 1;
        }
        proof {
            assert(old(self).rem() =~= spec_encode_placed_blocks(out@) + self.rem());
        }
        Ok(out)
    }

    fn held(&mut self) -> (res: Result<Option<Vec<Page>>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(h) => old(self).rem() =~= spec_encode_held(h) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let pages = self.pages()?;
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_held(Some(pages)) + self.rem());
            }
            Ok(Some(pages))
        } else {
            Ok(None)
        }
    }

    fn opt_owner(&mut self) -> (res: Result<Option<OwnerId>, WireError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).buf == old(self).buf,
            match res {
                Ok(o) => old(self).rem() =~= spec_encode_opt_owner(o) + final(self).rem(),
                Err(_) => true,
            },
    {
        if self.flag()? {
            let ghost r1 = self.rem();
            let owner = OwnerId(self.long()?);
            proof {
                assert(old(self).rem() =~= seq![1u8] + r1);
                assert(old(self).rem() =~= spec_encode_opt_owner(Some(owner)) + self.rem());
            }
            Ok(Some(owner))
        } else {
            Ok(None)
        }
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
                    + spec_encode_tables(tables@)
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

fn push_blocks(out: &mut Vec<u8>, blocks: &[Vec<Page>])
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
        push_pages(out, blocks[i].as_slice());
        proof {
            assert(next.drop_last() =~= prev);
            assert(next.last() == blocks@[i as int]);
            assert(spec_blocks_body(next)
                =~= spec_blocks_body(prev) + spec_encode_pages(blocks@[i as int]@));
            assert((base + spec_blocks_body(prev)) + spec_encode_pages(blocks@[i as int]@)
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

fn read_blocks(reader: &mut Reader<'_>) -> (res: Result<Vec<Vec<Page>>, WireError>)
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
    let mut blocks: Vec<Vec<Page>> = Vec::with_capacity(count);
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
        let pages = reader.pages()?;
        let ghost prev = blocks@;
        blocks.push(pages);
        proof {
            assert(blocks@.drop_last() =~= prev);
            assert(blocks@.last() == pages);
            assert(spec_blocks_body(blocks@) =~= spec_blocks_body(prev) + spec_encode_pages(pages@));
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
            let ghost b2 = b1 + spec_encode_tables(tables@);
            push_tables(record, tables.as_slice());
            proof {
                lemma_seq_append(base, hdr + b1, spec_encode_tables(tables@));
                lemma_seq_append(hdr, b1, spec_encode_tables(tables@));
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
            Self::Resize { arena, bytes } => {
                push_u64_le(record, id.0);
                record.push(17);
                push_u32_le(record, *arena);
                push_u64_le(record, *bytes);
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

    fn encode_part_d(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(*self, Self::Grow {.. } | Self::Answer {.. } | Self::Moved {.. } | Self::Instance | Self::Lease {.. }),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_request(id, *self),
    {
        push_u64_le(record, id.0);
        match self {
            Self::Grow { group, stamp, items } => {
                record.push(21);
                record.push(group.0);
                push_u64_le(record, *stamp);
                push_items(record, items.as_slice());
            }
            Self::Answer { question, offsets, moves } => {
                let ghost base = record@;
                record.push(22);
                push_u64_le(record, *question);
                push_offsets(record, offsets.as_slice());
                push_moves(record, moves.as_slice());
                proof {
                    assert(record@ =~= base + seq![22u8] + spec_u64_to_le_bytes(*question)
                        + spec_encode_offsets(offsets@) + spec_encode_moves(moves@));
                }
            }
            Self::Moved { id: moved, ok, after } => {
                record.push(23);
                push_u64_le(record, *moved);
                record.push(if *ok { 1 } else { 0 });
                push_stamps(record, after);
            }
            Self::Instance => {
                record.push(24);
            }
            Self::Lease { arena } => {
                record.push(25);
                push_u32_le(record, *arena);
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
            | Self::Pin {.. }
            | Self::Release {.. }
            | Self::Commit {.. }
            | Self::Clone {.. } => self.encode_part_a(id, record),
            Self::Lend {.. }
            | Self::Evict {.. }
            | Self::Load {.. }
            | Self::Store {.. }
            | Self::Save {.. }
            | Self::Restore {.. } => self.encode_part_b(id, record),
            Self::Finish {.. }
            | Self::Prefetch {.. }
            | Self::List
            | Self::Resize {.. }
            | Self::Replicate {.. }
            | Self::Import {.. } => self.encode_part_c(id, record),
            Self::Grow {.. } | Self::Answer {.. } | Self::Moved {.. } | Self::Instance | Self::Lease {.. } => {
                self.encode_part_d(id, record)
            }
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
            2 => Err(wire_err("request variant 2 is of no version this build speaks")),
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
            9 => Err(wire_err("request variant 9 is of no version this build speaks")),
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
        let tables = reader.tables()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_tables(tables@);
        proof {
            lemma_seq_step(b1, spec_encode_tables(tables@), r2, r1);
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
                arena: reader.word()?,
                bytes: reader.long()?,
            })),
            18 => Self::decode_replicate(Ghost(id), reader),
            19 => Self::decode_import(Ghost(id), reader),
            _ => Err(wire_err("request variant 20 is of no version this build speaks")),
        }
    }

    fn decode_grow(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![21u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![21u8];
        let ghost r0 = reader.rem();
        let group = GroupId(reader.byte()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + seq![group.0];
        proof {
            lemma_seq_step(b0, seq![group.0], r1, r0);
        }
        let stamp = reader.long()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u64_to_le_bytes(stamp);
        proof {
            lemma_seq_step(b1, spec_u64_to_le_bytes(stamp), r2, r1);
        }
        let items = reader.items()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_items(items@);
        let decoded = DecodedRequest::Ready(Self::Grow { group, stamp, items });
        proof {
            lemma_seq_step(b2, spec_encode_items(items@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    fn decode_answer(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![22u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![22u8];
        let ghost r0 = reader.rem();
        let question = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(question);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(question), r1, r0);
        }
        let offsets = reader.offsets()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_offsets(offsets@);
        proof {
            lemma_seq_step(b1, spec_encode_offsets(offsets@), r2, r1);
        }
        let moves = reader.moves()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_moves(moves@);
        let decoded = DecodedRequest::Ready(Self::Answer { question, offsets, moves });
        proof {
            lemma_seq_step(b2, spec_encode_moves(moves@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    fn decode_moved(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(decoded) => spec_u64_to_le_bytes(id.0) + seq![23u8] + old(reader).rem()
                    =~= decoded.spec_encode(id) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![23u8];
        let ghost r0 = reader.rem();
        let moved = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(moved);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(moved), r1, r0);
        }
        let ok = reader.flag()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![if ok { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b1, seq![if ok { 1u8 } else { 0u8 }], r2, r1);
        }
        let after = reader.stamps()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_stamps(after@);
        let decoded = DecodedRequest::Ready(Self::Moved { id: moved, ok, after });
        proof {
            lemma_seq_step(b2, spec_encode_stamps(after@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(decoded.spec_encode(id) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(decoded)
    }

    /// Decodes request variants 21 through 25 after the record's identity and tag.
    ///
    /// Every variant of three fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far, as [`Self::decode_tag_b`] does.
    fn decode_tag_d(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<DecodedRequest, WireError>)
        requires
            old(reader).wf(),
            21 <= tag && tag <= 25,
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
            21 => Self::decode_grow(Ghost(id), reader),
            22 => Self::decode_answer(Ghost(id), reader),
            23 => Self::decode_moved(Ghost(id), reader),
            24 => Ok(DecodedRequest::Ready(Self::Instance)),
            _ => Ok(DecodedRequest::Ready(Self::Lease { arena: reader.word()? })),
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
        } else if tag <= 25 {
            Self::decode_tag_d(Ghost(id), tag, &mut reader)?
        } else {
            return Err(wire_err_u8(
                "request variant ",
                tag,
                " is of no version this build speaks (16)",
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
                    | Self::Attached {.. }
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
            Self::Attached { slot } => {
                record.push(3);
                push_u32_le(record, *slot);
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
            let ghost b3 = b2 + spec_encode_pages(from@);
            push_pages(record, from.as_slice());
            proof {
                lemma_seq_append(base, hdr + b2, spec_encode_pages(from@));
                lemma_seq_append(hdr, b2, spec_encode_pages(from@));
            }
            let ghost b5 = b3 + spec_encode_pages(to@);
            push_pages(record, to.as_slice());
            proof {
                lemma_seq_append(base, hdr + b3, spec_encode_pages(to@));
                lemma_seq_append(hdr, b3, spec_encode_pages(to@));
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
            Self::Imported { pages } => {
                push_u64_le(record, id.0);
                record.push(14);
                push_pages(record, pages.as_slice());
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
            Self::Prefetched { found } => {
                record.push(17);
                push_u32_le(record, *found);
            }
            Self::Listing { keys } => {
                record.push(18);
                push_listing_entries(record, keys.as_slice());
            }
            Self::Resized { bytes } => {
                record.push(19);
                push_u64_le(record, *bytes);
            }
            Self::Replicated { pages } => {
                record.push(20);
                push_pages(record, pages.as_slice());
            }
            _ => {}
        }
    }

    fn encode_part_d(&self, id: RequestId, record: &mut Vec<u8>)
        requires
            matches!(
                *self,
                Self::Ask {.. } | Self::Place {.. } | Self::Move {.. } | Self::Freed {.. } | Self::Shortage {.. }
                    | Self::Returned {.. }
            ),
        ensures
            final(record)@ =~= old(record)@ + spec_encode_completion(id, *self),
    {
        let ghost start = record@;
        push_u64_le(record, id.0);
        let ghost base = record@;
        match self {
            Self::Ask { question, migrate, demands, held } => {
                record.push(22);
                push_u64_le(record, *question);
                record.push(if *migrate { 1 } else { 0 });
                push_demands(record, demands.as_slice());
                push_held(record, held);
                proof {
                    assert(record@ =~= base + seq![22u8] + spec_u64_to_le_bytes(*question)
                        + seq![if *migrate { 1u8 } else { 0u8 }] + spec_encode_demands(demands@)
                        + spec_encode_held(*held));
                }
            }
            Self::Place { owner, through, blocks } => {
                record.push(23);
                push_u64_le(record, owner.0);
                push_u32_le(record, *through);
                push_placed_blocks(record, blocks.as_slice());
                proof {
                    assert(record@ =~= base + seq![23u8] + spec_u64_to_le_bytes(owner.0)
                        + spec_u32_to_le_bytes(*through) + spec_encode_placed_blocks(blocks@));
                }
            }
            Self::Move { id: moved, page, to, after } => {
                record.push(24);
                push_u64_le(record, *moved);
                push_page(record, page);
                push_location(record, to);
                push_stamps(record, after);
                proof {
                    assert(record@ =~= base + seq![24u8] + spec_u64_to_le_bytes(*moved)
                        + spec_encode_page(*page) + spec_encode_location(*to) + spec_encode_stamps(after@));
                }
            }
            Self::Freed { pages } => {
                record.push(25);
                push_pages(record, pages.as_slice());
            }
            Self::Shortage { owner } => {
                record.push(26);
                push_opt_owner(record, owner);
            }
            Self::Returned { owner } => {
                record.push(27);
                push_u64_le(record, owner.0);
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
            | Self::Attached {.. }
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
            | Self::Replicated {.. } => self.encode_part_c(id, record),
            Self::Ask {.. }
            | Self::Place {.. }
            | Self::Move {.. }
            | Self::Freed {.. }
            | Self::Shortage {.. }
            | Self::Returned {.. } => self.encode_part_d(id, record),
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
            2 | 4 => Err(wire_err_u8(
                "completion variant ",
                tag,
                " is of no version this build speaks",
            )),
            3 => Ok(Self::Attached {
                slot: reader.word()?,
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
        let from = reader.pages()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_pages(from@);
        proof {
            lemma_seq_step(b2, spec_encode_pages(from@), r3, r2);
        }
        let to = reader.pages()?;
        let ghost r5 = reader.rem();
        let ghost b5 = b3 + spec_encode_pages(to@);
        proof {
            lemma_seq_step(b3, spec_encode_pages(to@), r5, r3);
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
                pages: reader.pages()?,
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
            }),
            18 => Ok(Self::Listing {
                keys: read_listing_entries(reader)?,
            }),
            19 => Ok(Self::Resized {
                bytes: reader.long()?,
            }),
            20 => Ok(Self::Replicated {
                pages: reader.pages()?,
            }),
            _ => Err(wire_err("completion variant 21 is of no version this build speaks")),
        }
    }

    fn decode_ask(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![22u8] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![22u8];
        let ghost r0 = reader.rem();
        let question = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(question);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(question), r1, r0);
        }
        let migrate = reader.flag()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + seq![if migrate { 1u8 } else { 0u8 }];
        proof {
            lemma_seq_step(b1, seq![if migrate { 1u8 } else { 0u8 }], r2, r1);
        }
        let demands = reader.demands()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_demands(demands@);
        proof {
            lemma_seq_step(b2, spec_encode_demands(demands@), r3, r2);
        }
        let held = reader.held()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_held(held);
        let comp = Self::Ask { question, migrate, demands, held };
        proof {
            lemma_seq_step(b3, spec_encode_held(held), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(comp)
    }

    fn decode_place(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![23u8] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![23u8];
        let ghost r0 = reader.rem();
        let owner = OwnerId(reader.long()?);
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(owner.0);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(owner.0), r1, r0);
        }
        let through = reader.word()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_u32_to_le_bytes(through);
        proof {
            lemma_seq_step(b1, spec_u32_to_le_bytes(through), r2, r1);
        }
        let blocks = reader.placed_blocks()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_placed_blocks(blocks@);
        let comp = Self::Place { owner, through, blocks };
        proof {
            lemma_seq_step(b2, spec_encode_placed_blocks(blocks@), r3, r2);
            assert(b0 + r0 == b3 + r3);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b3);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b3, r3, b3 + r3);
        }
        Ok(comp)
    }

    fn decode_move(
        Ghost(id): Ghost<RequestId>,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
        ensures
            final(reader).wf(),
            final(reader).buf == old(reader).buf,
            match res {
                Ok(comp) => spec_u64_to_le_bytes(id.0) + seq![24u8] + old(reader).rem()
                    =~= spec_encode_completion(id, comp) + final(reader).rem(),
                Err(_) => true,
            },
    {
        let ghost b0 = seq![24u8];
        let ghost r0 = reader.rem();
        let moved = reader.long()?;
        let ghost r1 = reader.rem();
        let ghost b1 = b0 + spec_u64_to_le_bytes(moved);
        proof {
            lemma_seq_step(b0, spec_u64_to_le_bytes(moved), r1, r0);
        }
        let page = reader.page()?;
        let ghost r2 = reader.rem();
        let ghost b2 = b1 + spec_encode_page(page);
        proof {
            lemma_seq_step(b1, spec_encode_page(page), r2, r1);
        }
        let to = reader.location()?;
        let ghost r3 = reader.rem();
        let ghost b3 = b2 + spec_encode_location(to);
        proof {
            lemma_seq_step(b2, spec_encode_location(to), r3, r2);
        }
        let after = reader.stamps()?;
        let ghost r4 = reader.rem();
        let ghost b4 = b3 + spec_encode_stamps(after@);
        let comp = Self::Move { id: moved, page, to, after };
        proof {
            lemma_seq_step(b3, spec_encode_stamps(after@), r4, r3);
            assert(b0 + r0 == b4 + r4);
            assert(spec_encode_completion(id, comp) == spec_u64_to_le_bytes(id.0) + b4);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b0, r0, b0 + r0);
            lemma_seq_step(spec_u64_to_le_bytes(id.0), b4, r4, b4 + r4);
        }
        Ok(comp)
    }

    /// Decodes completion variants 22 through 27 after the record's identity and tag.
    ///
    /// Every variant of three or more fields is decoded by its own function whose proof chains
    /// [`lemma_seq_step`] over the fields read so far: proving such a variant's re-encoding
    /// inline leaves the solver to rediscover the concatenation's associativity through
    /// extensional sequence reasoning, and with several such variants sharing one query that
    /// search grows large enough for its cost to vary with the queries the solver ran before it.
    fn decode_tag_d(
        Ghost(id): Ghost<RequestId>,
        tag: u8,
        reader: &mut Reader<'_>,
    ) -> (res: Result<Self, WireError>)
        requires
            old(reader).wf(),
            22 <= tag && tag <= 27,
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
            22 => Self::decode_ask(Ghost(id), reader),
            23 => Self::decode_place(Ghost(id), reader),
            24 => Self::decode_move(Ghost(id), reader),
            25 => Ok(Self::Freed {
                pages: reader.pages()?,
            }),
            26 => Ok(Self::Shortage {
                owner: reader.opt_owner()?,
            }),
            _ => Ok(Self::Returned {
                owner: OwnerId(reader.long()?),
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
        } else if tag <= 27 {
            Self::decode_tag_d(Ghost(id), tag, &mut reader)?
        } else {
            return Err(wire_err_u8(
                "completion variant ",
                tag,
                " is of no version this build speaks (16)",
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
// The verification audit (`tools/verification/scripts/verus_core.sh`) admits a `serde`
// attribute only as one line guarded by `cfg_attr`: the item keeps rustfmt off its attributes.
#[rustfmt::skip]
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
            from: vec![Page {
                arena: 1,
                offset: 2 << 20,
                bytes: 4096,
            }],
            to: vec![Page {
                arena: 4,
                offset: 5,
                bytes: 6,
            }],
            encodings: Some(([5; 32], [6; 32])),
            parts: vec![7, 8],
        };
        let mut cbuf = Vec::new();
        comp.encode(RequestId(77), &mut cbuf);
        assert_eq!(number(&cbuf), Some(RequestId(77)));
        assert_eq!(Completion::decode(&cbuf).unwrap(), (RequestId(77), comp));
    }

    /// The records of the arena's questions, placements and moves read back as written.
    #[test]
    fn arena_records_round_trip() {
        let page = Page {
            arena: 3,
            offset: 128 << 10,
            bytes: 128 << 10,
        };
        let requests = [
            Request::Grow {
                group: GroupId(1),
                stamp: 9,
                items: vec![
                    (OwnerId(4), vec![(0, 8192), (1, 8192)]),
                    (OwnerId(5), vec![(0, 64)]),
                ],
            },
            Request::Answer {
                question: 11,
                offsets: vec![Some(0), None, Some(u64::MAX)],
                moves: vec![(page, Location::Page(page)), (page, Location::Tier(2))],
            },
            Request::Moved {
                id: 12,
                ok: false,
                after: vec![(GroupId(0), 3)],
            },
            Request::Instance,
            Request::Lease { arena: 3 },
            Request::Resize {
                arena: 3,
                bytes: 8_523_776_000,
            },
        ];
        for request in requests {
            let mut buf = Vec::new();
            request.encode(RequestId(21), &mut buf);
            assert_eq!(Request::decode(&buf).unwrap(), (RequestId(21), request));
        }

        let demand = Demand {
            owner: OwnerId(4),
            context: 1,
            position: 8256,
            arena: 3,
            bytes: 2 << 20,
            align: 256,
            optional: true,
            copy_of: Some(Location::Page(page)),
        };
        let completions = [
            Completion::Ask {
                question: 11,
                migrate: false,
                demands: vec![
                    demand,
                    Demand {
                        copy_of: None,
                        ..demand
                    },
                ],
                held: Some(vec![page]),
            },
            Completion::Ask {
                question: 12,
                migrate: true,
                demands: Vec::new(),
                held: None,
            },
            Completion::Place {
                owner: OwnerId(4),
                through: 8192,
                blocks: vec![(0, 127, vec![page; 10]), (1, 0, Vec::new())],
            },
            Completion::Move {
                id: 12,
                page,
                to: Location::Tier(1),
                after: vec![(GroupId(0), 3), (GroupId(1), 2)],
            },
            Completion::Freed { pages: vec![page] },
            Completion::Shortage {
                owner: Some(OwnerId(4)),
            },
            Completion::Shortage { owner: None },
            Completion::Resized { bytes: 1 << 33 },
        ];
        for completion in completions {
            let mut buf = Vec::new();
            completion.encode(RequestId(0), &mut buf);
            assert_eq!(
                Completion::decode(&buf).unwrap(),
                (RequestId(0), completion)
            );
        }
    }
}
