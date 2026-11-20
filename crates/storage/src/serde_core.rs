//! Serde adapters for pure `uniserve_core::key` and `uniserve_core::storage` wire types.
//!
//! `uniserve-core` has zero `serde` dependency so its state machines and codecs verify in place
//! with Verus. Every adapter here preserves the exact JSON and MessagePack (`rmp_serde`) wire
//! layout previously derived directly on the core types.

use serde::ser::SerializeSeq as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uniserve_core::key::Key;
use uniserve_core::storage::{
    BlockCount, BlockState, BufferPoolListing, Class, CopyListing, Group, GroupId, GroupListing,
    Lender, Medium, Open, Opened, OwnerId, Region, Registers, Segment, Segments, Sharing,
    TransportCode, Versions, Waiting,
};

#[derive(Serialize, Deserialize)]
#[serde(remote = "Key", rename = "Key")]
struct KeyRemote([u8; 32]);

#[derive(Serialize, Deserialize)]
#[serde(remote = "Sharing", rename = "Sharing", rename_all = "snake_case")]
enum SharingRemote {
    #[serde(alias = "read_only")]
    Shared,
    #[serde(alias = "exclusive")]
    Private,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Segment", rename = "Segment")]
struct SegmentRemote {
    epoch: u64,
    ordinal: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "OwnerId", transparent)]
struct OwnerIdRemote(u64);

#[derive(Serialize, Deserialize)]
#[serde(remote = "GroupId", rename = "GroupId")]
struct GroupIdRemote(u8);

#[derive(Serialize, Deserialize)]
#[serde(remote = "TransportCode", transparent)]
struct TransportCodeRemote(u8);

#[derive(Serialize, Deserialize)]
#[serde(remote = "Medium", rename = "Medium", rename_all = "snake_case")]
enum MediumRemote {
    Device,
    Host,
    Remote,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Class", rename = "Class")]
struct ClassRemote {
    units: u32,
    host: Option<(u8, u32)>,
    tensors: [u8; 32],
    encoding: [u8; 32],
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Region", rename = "Region")]
struct RegionRemote {
    name: String,
    #[serde(with = "medium")]
    tier: Medium,
    space: String,
    unit_bytes: u64,
    part_bytes: u64,
    reserved: u32,
    units: u32,
    limit: u32,
    #[serde(with = "segments")]
    segments: Segments,
    memory: String,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Group", rename = "Group")]
struct GroupRemote {
    #[serde(with = "group_id")]
    id: GroupId,
    memory: String,
    slots: u8,
    regions: Vec<Vec<u8>>,
    receives: Vec<Vec<u8>>,
    parts: Vec<Vec<(String, u32)>>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Open", rename = "Open")]
struct OpenRemote {
    #[serde(rename = "version")]
    oldest: u32,
    #[serde(default)]
    newest: Option<u32>,
    epoch: u64,
    trial: bool,
    #[serde(with = "vec_region")]
    regions: Vec<Region>,
    #[serde(with = "vec_class")]
    classes: Vec<Class>,
    trajectory: u8,
    #[serde(with = "vec_group")]
    groups: Vec<Group>,
    #[serde(with = "vec_vec_group_id")]
    schedulers: Vec<Vec<GroupId>>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Registers", rename = "Registers")]
struct RegistersRemote {
    completed: Vec<u32>,
    capacity: Vec<(u8, u32)>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Opened", rename = "Opened")]
struct OpenedRemote {
    regions: Vec<(u8, u32)>,
    #[serde(with = "vec_segments")]
    segments: Vec<Segments>,
    limits: Vec<u32>,
    #[serde(with = "vec_registers")]
    registers: Vec<Registers>,
    session: u32,
    #[serde(default)]
    version: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Lender", rename = "Lender")]
struct LenderRemote {
    endpoint: Option<String>,
    session: u32,
    #[serde(with = "owner_id")]
    owner: OwnerId,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "BlockState", rename = "BlockState", rename_all = "snake_case")]
enum BlockStateRemote {
    Shared,
    Private,
    Retired,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "BlockCount", rename = "BlockCount")]
struct BlockCountRemote {
    region: String,
    class: Option<u8>,
    #[serde(with = "block_state")]
    state: BlockState,
    blocks: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Waiting", rename = "Waiting", rename_all = "snake_case")]
enum WaitingRemote {
    Release,
    Commit,
    Lend,
    Finish,
    Replicate,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "GroupListing", rename = "GroupListing")]
struct GroupListingRemote {
    epoch: u64,
    group: u8,
    completed: u64,
    #[serde(with = "vec_u64_waiting")]
    waiting: Vec<(u64, Waiting)>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "CopyListing", rename = "CopyListing")]
struct CopyListingRemote {
    epoch: Option<u64>,
    scheduler: u16,
    request: u64,
    copies: u32,
    deadline: Option<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "BufferPoolListing", rename = "BufferPoolListing")]
struct BufferPoolListingRemote {
    deployment: String,
    #[serde(with = "vec_block_count")]
    blocks: Vec<BlockCount>,
    #[serde(with = "vec_group_listing")]
    groups: Vec<GroupListing>,
    #[serde(with = "vec_copy_listing")]
    copies: Vec<CopyListing>,
}

struct KeyRef<'a>(&'a Key);
impl Serialize for KeyRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        KeyRemote::serialize(self.0, serializer)
    }
}

struct KeyOwned(Key);
impl<'de> Deserialize<'de> for KeyOwned {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        KeyRemote::deserialize(deserializer).map(Self)
    }
}

struct SegmentRef<'a>(&'a Segment);
impl Serialize for SegmentRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        SegmentRemote::serialize(self.0, serializer)
    }
}

struct SegmentOwned(Segment);
impl<'de> Deserialize<'de> for SegmentOwned {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        SegmentRemote::deserialize(deserializer).map(Self)
    }
}

struct GroupIdRef<'a>(&'a GroupId);
impl Serialize for GroupIdRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        GroupIdRemote::serialize(self.0, serializer)
    }
}

struct GroupIdOwned(GroupId);
impl<'de> Deserialize<'de> for GroupIdOwned {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        GroupIdRemote::deserialize(deserializer).map(Self)
    }
}

struct WaitingRef<'a>(&'a Waiting);
impl Serialize for WaitingRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        WaitingRemote::serialize(self.0, serializer)
    }
}

struct WaitingOwned(Waiting);
impl<'de> Deserialize<'de> for WaitingOwned {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        WaitingRemote::deserialize(deserializer).map(Self)
    }
}

/// Serde adapter for [`Key`].
pub mod key {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Key, serializer: S) -> Result<S::Ok, S::Error> {
        KeyRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Key, D::Error> {
        KeyRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Vec<Key>`.
pub mod vec_key {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[Key], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&KeyRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Key>, D::Error> {
        let items = Vec::<KeyOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|KeyOwned(k)| k).collect())
    }
}

/// Serde adapter for `Vec<Vec<Key>>`.
pub mod vec_vec_key {
    use super::*;

    struct SliceRef<'a>(&'a [Key]);
    impl Serialize for SliceRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            vec_key::serialize(self.0, serializer)
        }
    }

    struct VecOwned(Vec<Key>);
    impl<'de> Deserialize<'de> for VecOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            vec_key::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(values: &[Vec<Key>], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&SliceRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<Key>>, D::Error> {
        let items = Vec::<VecOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|VecOwned(v)| v).collect())
    }
}

/// Serde adapter for `Vec<(Key, T)>` for any serializable/deserializable `T`.
pub mod vec_key_pair {
    use super::*;

    pub fn serialize<T: Serialize, S: Serializer>(
        values: &[(Key, T)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for (k, v) in values {
            seq.serialize_element(&(KeyRef(k), v))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(Key, T)>, D::Error> {
        let items = Vec::<(KeyOwned, T)>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|(KeyOwned(k), v)| (k, v)).collect())
    }
}

/// Serde adapter for [`Sharing`].
pub mod sharing {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Sharing, serializer: S) -> Result<S::Ok, S::Error> {
        SharingRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Sharing, D::Error> {
        SharingRemote::deserialize(deserializer)
    }
}

/// Serde adapter for [`Segment`].
pub mod segment {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Segment, serializer: S) -> Result<S::Ok, S::Error> {
        SegmentRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Segment, D::Error> {
        SegmentRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Option<Segment>`.
pub mod opt_segment {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<Segment>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.as_ref().map(SegmentRef).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Segment>, D::Error> {
        Option::<SegmentOwned>::deserialize(deserializer).map(|opt| opt.map(|SegmentOwned(s)| s))
    }
}

/// Serde adapter for [`Segments`] (`Vec<(Segment, u32, u32)>`).
pub mod segments {
    use super::*;

    pub fn serialize<S: Serializer>(
        values: &[(Segment, u32, u32)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for (seg, first, count) in values {
            seq.serialize_element(&(SegmentRef(seg), *first, *count))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Segments, D::Error> {
        let items = Vec::<(SegmentOwned, u32, u32)>::deserialize(deserializer)?;
        Ok(items
            .into_iter()
            .map(|(SegmentOwned(seg), first, count)| (seg, first, count))
            .collect())
    }
}

/// Serde adapter for `Vec<Segments>`.
pub mod vec_segments {
    use super::*;

    struct SegmentsRef<'a>(&'a [(Segment, u32, u32)]);
    impl Serialize for SegmentsRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            segments::serialize(self.0, serializer)
        }
    }

    struct SegmentsOwned(Segments);
    impl<'de> Deserialize<'de> for SegmentsOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            segments::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[Segments],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&SegmentsRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Segments>, D::Error> {
        let items = Vec::<SegmentsOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|SegmentsOwned(v)| v).collect())
    }
}

/// Serde adapter for [`OwnerId`].
pub mod owner_id {
    use super::*;

    pub fn serialize<S: Serializer>(value: &OwnerId, serializer: S) -> Result<S::Ok, S::Error> {
        OwnerIdRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<OwnerId, D::Error> {
        OwnerIdRemote::deserialize(deserializer)
    }
}

/// Serde adapter for [`GroupId`].
pub mod group_id {
    use super::*;

    pub fn serialize<S: Serializer>(value: &GroupId, serializer: S) -> Result<S::Ok, S::Error> {
        GroupIdRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<GroupId, D::Error> {
        GroupIdRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Vec<GroupId>`.
pub mod vec_group_id {
    use super::*;

    pub fn serialize<S: Serializer>(values: &[GroupId], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&GroupIdRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<GroupId>, D::Error> {
        let items = Vec::<GroupIdOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|GroupIdOwned(g)| g).collect())
    }
}

/// Serde adapter for `Vec<Vec<GroupId>>`.
pub mod vec_vec_group_id {
    use super::*;

    struct SliceRef<'a>(&'a [GroupId]);
    impl Serialize for SliceRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            vec_group_id::serialize(self.0, serializer)
        }
    }

    struct VecOwned(Vec<GroupId>);
    impl<'de> Deserialize<'de> for VecOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            vec_group_id::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[Vec<GroupId>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&SliceRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<GroupId>>, D::Error> {
        let items = Vec::<VecOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|VecOwned(v)| v).collect())
    }
}

/// Serde adapter for `Vec<(GroupId, T)>` for any serializable/deserializable `T`.
pub mod vec_group_id_pair {
    use super::*;

    pub fn serialize<T: Serialize, S: Serializer>(
        values: &[(GroupId, T)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for (g, v) in values {
            seq.serialize_element(&(GroupIdRef(g), v))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(GroupId, T)>, D::Error> {
        let items = Vec::<(GroupIdOwned, T)>::deserialize(deserializer)?;
        Ok(items
            .into_iter()
            .map(|(GroupIdOwned(g), v)| (g, v))
            .collect())
    }
}

/// Serde adapter for `Vec<(Vec<GroupId>, T)>`.
pub mod vec_vec_group_id_pair {
    use super::*;

    struct SliceRef<'a>(&'a [GroupId]);
    impl Serialize for SliceRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            vec_group_id::serialize(self.0, serializer)
        }
    }

    struct VecOwned(Vec<GroupId>);
    impl<'de> Deserialize<'de> for VecOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            vec_group_id::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<T: Serialize, S: Serializer>(
        values: &[(Vec<GroupId>, T)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for (gs, v) in values {
            seq.serialize_element(&(SliceRef(gs), v))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(Vec<GroupId>, T)>, D::Error> {
        let items = Vec::<(VecOwned, T)>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|(VecOwned(gs), v)| (gs, v)).collect())
    }
}

/// Serde adapter for [`TransportCode`].
pub mod transport_code {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &TransportCode,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        TransportCodeRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<TransportCode, D::Error> {
        TransportCodeRemote::deserialize(deserializer)
    }
}

/// Serde adapter for [`Medium`].
pub mod medium {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Medium, serializer: S) -> Result<S::Ok, S::Error> {
        MediumRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Medium, D::Error> {
        MediumRemote::deserialize(deserializer)
    }
}

/// Serde adapter for [`Versions`].
pub mod versions {
    use serde::de::Error as _;

    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(rename = "Versions")]
    struct Wire {
        oldest: u32,
        newest: u32,
    }

    pub fn serialize<S: Serializer>(value: &Versions, serializer: S) -> Result<S::Ok, S::Error> {
        Wire {
            oldest: value.oldest(),
            newest: value.newest(),
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Versions, D::Error> {
        let wire = Wire::deserialize(deserializer)?;
        if wire.oldest == 0 || wire.oldest > wire.newest {
            return Err(D::Error::custom(format!(
                "invalid version window {}..={}",
                wire.oldest, wire.newest
            )));
        }
        Ok(Versions::new(wire.oldest, wire.newest))
    }
}

/// Serde adapter for `Vec<Region>`.
pub mod vec_region {
    use super::*;

    struct RegionRef<'a>(&'a Region);
    impl Serialize for RegionRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            RegionRemote::serialize(self.0, serializer)
        }
    }

    struct RegionOwned(Region);
    impl<'de> Deserialize<'de> for RegionOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            RegionRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(values: &[Region], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&RegionRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Region>, D::Error> {
        let items = Vec::<RegionOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|RegionOwned(r)| r).collect())
    }
}

/// Serde adapter for `Vec<Class>`.
pub mod vec_class {
    use super::*;

    struct ClassRef<'a>(&'a Class);
    impl Serialize for ClassRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ClassRemote::serialize(self.0, serializer)
        }
    }

    struct ClassOwned(Class);
    impl<'de> Deserialize<'de> for ClassOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            ClassRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(values: &[Class], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&ClassRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Class>, D::Error> {
        let items = Vec::<ClassOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|ClassOwned(c)| c).collect())
    }
}

/// Serde adapter for `Vec<Group>`.
pub mod vec_group {
    use super::*;

    struct GroupRef<'a>(&'a Group);
    impl Serialize for GroupRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            GroupRemote::serialize(self.0, serializer)
        }
    }

    struct GroupOwned(Group);
    impl<'de> Deserialize<'de> for GroupOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            GroupRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(values: &[Group], serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&GroupRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Group>, D::Error> {
        let items = Vec::<GroupOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|GroupOwned(g)| g).collect())
    }
}

/// Serde adapter for [`Open`].
pub mod open {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Open, serializer: S) -> Result<S::Ok, S::Error> {
        OpenRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Open, D::Error> {
        OpenRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Box<Open>`.
pub mod box_open {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Open, serializer: S) -> Result<S::Ok, S::Error> {
        OpenRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Box<Open>, D::Error> {
        OpenRemote::deserialize(deserializer).map(Box::new)
    }
}

/// Serde adapter for `Vec<Registers>`.
pub mod vec_registers {
    use super::*;

    struct RegistersRef<'a>(&'a Registers);
    impl Serialize for RegistersRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            RegistersRemote::serialize(self.0, serializer)
        }
    }

    struct RegistersOwned(Registers);
    impl<'de> Deserialize<'de> for RegistersOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            RegistersRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[Registers],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&RegistersRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Registers>, D::Error> {
        let items = Vec::<RegistersOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|RegistersOwned(r)| r).collect())
    }
}

/// Serde adapter for [`Opened`].
pub mod opened {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Opened, serializer: S) -> Result<S::Ok, S::Error> {
        OpenedRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Opened, D::Error> {
        OpenedRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Box<Opened>`.
pub mod box_opened {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Opened, serializer: S) -> Result<S::Ok, S::Error> {
        OpenedRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Box<Opened>, D::Error> {
        OpenedRemote::deserialize(deserializer).map(Box::new)
    }
}

/// Serde adapter for [`Lender`].
pub mod lender {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Lender, serializer: S) -> Result<S::Ok, S::Error> {
        LenderRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Lender, D::Error> {
        LenderRemote::deserialize(deserializer)
    }
}

/// Serde adapter for [`BlockState`].
pub mod block_state {
    use super::*;

    pub fn serialize<S: Serializer>(value: &BlockState, serializer: S) -> Result<S::Ok, S::Error> {
        BlockStateRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BlockState, D::Error> {
        BlockStateRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Vec<BlockCount>`.
pub mod vec_block_count {
    use super::*;

    struct BlockCountRef<'a>(&'a BlockCount);
    impl Serialize for BlockCountRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            BlockCountRemote::serialize(self.0, serializer)
        }
    }

    struct BlockCountOwned(BlockCount);
    impl<'de> Deserialize<'de> for BlockCountOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            BlockCountRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[BlockCount],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&BlockCountRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<BlockCount>, D::Error> {
        let items = Vec::<BlockCountOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|BlockCountOwned(b)| b).collect())
    }
}

/// Serde adapter for `Vec<(u64, Waiting)>`.
pub mod vec_u64_waiting {
    use super::*;

    pub fn serialize<S: Serializer>(
        values: &[(u64, Waiting)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for (stamp, waiting) in values {
            seq.serialize_element(&(*stamp, WaitingRef(waiting)))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(u64, Waiting)>, D::Error> {
        let items = Vec::<(u64, WaitingOwned)>::deserialize(deserializer)?;
        Ok(items
            .into_iter()
            .map(|(stamp, WaitingOwned(w))| (stamp, w))
            .collect())
    }
}

/// Serde adapter for `Vec<GroupListing>`.
pub mod vec_group_listing {
    use super::*;

    struct GroupListingRef<'a>(&'a GroupListing);
    impl Serialize for GroupListingRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            GroupListingRemote::serialize(self.0, serializer)
        }
    }

    struct GroupListingOwned(GroupListing);
    impl<'de> Deserialize<'de> for GroupListingOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            GroupListingRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[GroupListing],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&GroupListingRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<GroupListing>, D::Error> {
        let items = Vec::<GroupListingOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|GroupListingOwned(g)| g).collect())
    }
}

/// Serde adapter for `Vec<CopyListing>`.
pub mod vec_copy_listing {
    use super::*;

    struct CopyListingRef<'a>(&'a CopyListing);
    impl Serialize for CopyListingRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            CopyListingRemote::serialize(self.0, serializer)
        }
    }

    struct CopyListingOwned(CopyListing);
    impl<'de> Deserialize<'de> for CopyListingOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            CopyListingRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[CopyListing],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&CopyListingRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<CopyListing>, D::Error> {
        let items = Vec::<CopyListingOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|CopyListingOwned(c)| c).collect())
    }
}

/// Serde adapter for [`BufferPoolListing`].
pub mod buffer_pool_listing {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &BufferPoolListing,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        BufferPoolListingRemote::serialize(value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BufferPoolListing, D::Error> {
        BufferPoolListingRemote::deserialize(deserializer)
    }
}

/// Serde adapter for `Vec<BufferPoolListing>`.
pub mod vec_buffer_pool_listing {
    use super::*;

    struct ListingRef<'a>(&'a BufferPoolListing);
    impl Serialize for ListingRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            BufferPoolListingRemote::serialize(self.0, serializer)
        }
    }

    struct ListingOwned(BufferPoolListing);
    impl<'de> Deserialize<'de> for ListingOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            BufferPoolListingRemote::deserialize(deserializer).map(Self)
        }
    }

    pub fn serialize<S: Serializer>(
        values: &[BufferPoolListing],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            seq.serialize_element(&ListingRef(value))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<BufferPoolListing>, D::Error> {
        let items = Vec::<ListingOwned>::deserialize(deserializer)?;
        Ok(items.into_iter().map(|ListingOwned(b)| b).collect())
    }
}

/// Standalone serializable wrapper around `&Open` for direct `rmp_serde` / `serde_json` calls.
#[derive(Serialize)]
#[serde(transparent)]
pub struct OpenRef<'a>(#[serde(with = "open")] pub &'a Open);

/// Standalone deserializable wrapper producing an owned `Open`.
#[derive(Deserialize)]
#[serde(transparent)]
pub struct OpenOwned(#[serde(with = "open")] pub Open);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        ClientMessage, Event, Holding, Listing, Mode, Request, Response, ServerMessage,
        StorageRecord, TensorRecord, decode, encode,
    };
    use crate::records::Location;

    #[test]
    fn wire_formats_match_exact_json_and_msgpack_shapes() {
        // Sharing snake_case + legacy aliases (`read_only`, `exclusive`)
        #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct SharingBox {
            #[serde(with = "sharing")]
            s: Sharing,
        }
        assert_eq!(
            serde_json::to_string(&SharingBox { s: Sharing::Shared }).unwrap(),
            r#"{"s":"shared"}"#
        );
        assert_eq!(
            serde_json::to_string(&SharingBox {
                s: Sharing::Private
            })
            .unwrap(),
            r#"{"s":"private"}"#
        );
        assert_eq!(
            serde_json::from_str::<SharingBox>(r#"{"s":"read_only"}"#).unwrap(),
            SharingBox { s: Sharing::Shared }
        );
        assert_eq!(
            serde_json::from_str::<SharingBox>(r#"{"s":"exclusive"}"#).unwrap(),
            SharingBox {
                s: Sharing::Private
            }
        );

        // Open renames `oldest` -> `version` and defaults omitted `newest` to `None`.
        let open_val = Open {
            oldest: 13,
            newest: Some(13),
            epoch: 2,
            trial: true,
            regions: vec![Region {
                name: "kv".into(),
                tier: Medium::Device,
                space: "gpu0".into(),
                unit_bytes: 4096,
                part_bytes: 2048,
                reserved: 1,
                units: 8,
                limit: 16,
                segments: vec![(
                    Segment {
                        epoch: 2,
                        ordinal: 0,
                    },
                    0,
                    8,
                )],
                memory: "m0".into(),
            }],
            classes: vec![Class {
                units: 1,
                host: Some((1, 1)),
                tensors: [7; 32],
                encoding: [8; 32],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "m0".into(),
                slots: 4,
                regions: vec![vec![0]],
                receives: vec![],
                parts: vec![vec![("host".into(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let open_json = serde_json::to_value(OpenRef(&open_val)).unwrap();
        assert_eq!(open_json["version"], 13);
        assert_eq!(open_json["newest"], 13);
        assert_eq!(open_json["regions"][0]["tier"], "device");
        let open_msgpack = rmp_serde::to_vec(&OpenRef(&open_val)).unwrap();
        let open_back: OpenOwned = rmp_serde::from_slice(&open_msgpack).unwrap();
        assert_eq!(open_back.0, open_val);

        // Full storage protocol ClientMessage / ServerMessage round-trip via service::msgpack
        let req = ClientMessage::Request {
            id: 1,
            request: Request::Open(open_val),
        };
        assert_eq!(decode::<ClientMessage>(&encode(&req).unwrap()).unwrap(), req);

        let put = ClientMessage::Request {
            id: 2,
            request: Request::Put {
                tensors: vec![TensorRecord {
                    key: Key([9; 32]),
                    name: "w".into(),
                    storage: 0,
                    offset: 0,
                    dtype: "bfloat16".into(),
                    shape: vec![4],
                    strides: vec![1],
                    access: Sharing::Shared,
                }],
                storages: vec![StorageRecord {
                    location: Location::Host { numa_node: None },
                    bytes: 8,
                    segment: Some(Segment {
                        epoch: 1,
                        ordinal: 2,
                    }),
                    fabric: None,
                }],
            },
        };
        assert_eq!(decode::<ClientMessage>(&encode(&put).unwrap()).unwrap(), put);

        let get = ClientMessage::Request {
            id: 3,
            request: Request::Get {
                keys: vec![Key([1; 32]), Key([2; 32])],
                mode: Mode::Read,
                at: vec![],
            },
        };
        assert_eq!(decode::<ClientMessage>(&encode(&get).unwrap()).unwrap(), get);

        let holdings = ClientMessage::Request {
            id: 4,
            request: Request::Holdings {
                deployment: "d".into(),
                node: "n".into(),
                tiers: vec![Holding {
                    tier: Medium::Host,
                    keys: vec![Key([3; 32])],
                    capacity: 100,
                }],
            },
        };
        assert_eq!(
            decode::<ClientMessage>(&encode(&holdings).unwrap()).unwrap(),
            holdings
        );

        let listing = ServerMessage::Response {
            id: 5,
            response: Response::Listing(Listing {
                buffer_pools: vec![BufferPoolListing {
                    deployment: "d".into(),
                    blocks: vec![BlockCount {
                        region: "kv".into(),
                        class: Some(0),
                        state: BlockState::Shared,
                        blocks: 5,
                    }],
                    groups: vec![GroupListing {
                        epoch: 1,
                        group: 0,
                        completed: 42,
                        waiting: vec![(43, Waiting::Commit)],
                    }],
                    copies: vec![CopyListing {
                        epoch: Some(1),
                        scheduler: 0,
                        request: 9,
                        copies: 2,
                        deadline: Some(99),
                    }],
                }],
                ..Listing::default()
            }),
        };
        let listing_json = serde_json::to_vec(&listing).unwrap();
        assert_eq!(
            serde_json::from_slice::<ServerMessage>(&listing_json).unwrap(),
            listing
        );
        assert_eq!(
            decode::<ServerMessage>(&encode(&listing).unwrap()).unwrap(),
            listing
        );

        let upload = ServerMessage::Event(Event::Upload {
            task: 1,
            pool: 2,
            pages: vec![(Key([4; 32]), 7)],
        });
        assert_eq!(
            decode::<ServerMessage>(&encode(&upload).unwrap()).unwrap(),
            upload
        );
    }
}
