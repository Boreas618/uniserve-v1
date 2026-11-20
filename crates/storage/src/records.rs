//! Storage identifiers, physical locations, allocations, and tensor records.

use serde::{Deserialize, Serialize};

/// A content address: the 32-byte digest of everything that determines a
/// tensor's bytes, computed by the client.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key(pub [u8; 32]);

impl Key {
    /// The key's lowercase hexadecimal form.
    pub fn hex(&self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

impl std::fmt::Debug for Key {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Key({})", self.hex())
    }
}

/// Where a storage's physical storage is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Location {
    /// A CUDA VMM allocation on the GPU with this UUID, held through a POSIX
    /// file descriptor handle.
    Device { gpu: [u8; 16] },
    /// A host memfd, bound to a NUMA node when the client stated one.
    Host { numa_node: Option<u32> },
}

/// One physical allocation. Its descriptor travels with the message that
/// names it, in the order the message lists its storages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageRecord {
    pub location: Location,
    /// The allocation's size, a multiple of the device's allocation
    /// granularity for device storage.
    pub bytes: u64,
    /// The KV cache segment the storage is part of, which its GPU's quota
    /// reserves as that segment ([`Item::CacheSegment`]); `None` for any other
    /// storage.
    pub segment: Option<Segment>,
    /// The fabric handle the device allocation's creator exported, when it
    /// holds the allocation and its GPU belongs to an NVLink fabric
    /// (multi-node NVLink): another host of the fabric imports the handle
    /// to copy the storage over NVLink while the creator holds it. `None`
    /// for host storage, for an allocation without one, and for every
    /// storage of a client that states none.
    pub fabric: Option<FabricHandle>,
}

/// A device allocation's 64-byte fabric handle (`CU_MEM_HANDLE_TYPE_FABRIC`),
/// which only the process that created the allocation exports, and which
/// imports only while that process holds the allocation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FabricHandle(pub [u8; 64]);

impl std::fmt::Debug for FabricHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "FabricHandle(")?;
        for byte in &self.0[..8] {
            write!(formatter, "{byte:02x}")?;
        }
        write!(formatter, "..)")
    }
}

impl Serialize for FabricHandle {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // As a sequence of bytes, the encoding of `Region::Fabric`'s handle.
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for FabricHandle {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        let handle = <[u8; 64]>::try_from(bytes.as_slice())
            .map_err(|_| serde::de::Error::invalid_length(bytes.len(), &"64 bytes"))?;
        Ok(Self(handle))
    }
}

/// One segment of a KV cache's value planes: the epoch that created its
/// storage and its ordinal there. A segment is one storage per layer and
/// plane, which a quota reserves together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Segment {
    pub epoch: u64,
    pub ordinal: u32,
}

/// A GPU's UUID as `nvidia-smi` prints it: `GPU-` and its bytes in groups
/// of 8, 4, 4, 4 and 12 hexadecimal digits.
pub fn gpu_name(gpu: &[u8; 16]) -> String {
    let hex: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
    format!(
        "GPU-{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// How a tensor may be accessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Access {
    /// Immutable after `put`; any number of readers.
    ReadOnly,
    /// One writer at a time.
    Exclusive,
}

/// One tensor: a strided window of one storage, with DLPack metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorRecord {
    pub key: Key,
    /// A readable name, for listing and diagnostics.
    pub name: String,
    /// Index of the storage, in the message that carries this record.
    pub storage: u32,
    /// Byte offset of the first element in the storage.
    pub offset: u64,
    /// DLPack data type name, such as `bfloat16` or `float8_e4m3fn`.
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Strides in elements.
    pub strides: Vec<u64>,
    pub access: Access,
}

/// What the pages of a pool the connector maps are (a rank's part of a
/// buffer pool's host region, [`Event::Pool`]): their byte layout, the kv
/// heads a page holds and its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageShape {
    /// The digest of a page's byte layout, computed by the worker: the page
    /// encoding version, the cache dtype, every cache group's block size,
    /// layers and heads, and the group the pool holds. The model's weights
    /// and code are not part of it: the pages of an engine and of its
    /// standby with other code share their pools, and their keys differ,
    /// since the content the worker reports (the model fingerprint with
    /// this layout) seeds them.
    pub layout: Key,
    /// The first kv head the pages hold.
    pub kv_head_offset: u32,
    /// The number of kv heads the pages hold.
    pub kv_head_count: u32,
    /// The bytes of one page.
    pub page_bytes: u64,
}

/// How a `get` takes the tensors it finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Map read-only; exclusive tensors are refused.
    Read,
    /// Become the writer of the exclusive tensors, once their previous
    /// writer is out; read-only tensors are taken for reading.
    Write,
    /// Map exclusive tensors without becoming their writer, to be promoted
    /// later.
    Standby,
    /// Map exclusive tensors writable without becoming their writer: the
    /// storage of a buffer pool region, which every session that names the
    /// region maps writable at once, and whose blocks the buffer pool, not
    /// a writer, keeps apart. No writer is recorded and none is shot down.
    Region,
}

/// What a host's Storage Server admits of new host storage (host regions,
/// staging, weights moved to the host): the host's available storage less
/// the server's reserve and what its retained storage has yet to allocate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostStorage {
    /// The host's `MemAvailable`.
    pub available: u64,
    /// What the server leaves to the host's other processes.
    pub reserve: u64,
    /// Unallocated bytes of host regions and retained host storages.
    pub unallocated: u64,
}

impl HostStorage {
    /// The bytes of new host storage the server admits now.
    pub fn room(&self) -> u64 {
        self.available
            .saturating_sub(self.reserve)
            .saturating_sub(self.unallocated)
    }
}
