//! Storage identifiers, physical locations, allocations, and tensor records.

use serde::{Deserialize, Serialize};

pub use hlse_core::key::Key;
pub use hlse_core::storage::{Segment, Sharing};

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
    /// The allocation's size as its creator observed it (the server's memfd, the Transfer
    /// Server's device allocation): a multiple of the device's allocation granularity for
    /// device storage.
    pub bytes: u64,
    /// The KV cache segment the storage is part of, which its GPU's quota reserves as that segment
    /// ([`StorageTag::CacheSegment`](crate::quota::StorageTag::CacheSegment)); `None` for any other storage.
    pub segment: Option<Segment>,
    /// The fabric handle the server's Transfer Server exported when it created
    /// the device storage on a GPU of an NVLink fabric (multi-node NVLink):
    /// another host of the fabric imports the handle to copy the storage over
    /// NVLink while that Transfer Server's process holds the storage's creating
    /// handle. `None` for host storage, for device storage without one, and
    /// once the Transfer Server that created it ended.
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
    /// The tensor's length in bytes from its offset: its range of the storage, which lies
    /// within the storage.
    pub bytes: u64,
    /// DLPack data type name, such as `bfloat16` or `float8_e4m3fn`.
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Strides in elements.
    pub strides: Vec<u64>,
    pub access: Sharing,
}

/// What the pages of a pool the connector maps are (a rank's part of a buffer pool's host region,
/// [`Event::Pool`](crate::protocol::Event::Pool)): their byte layout, the kv heads a page holds and
/// its bytes.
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
}

/// What a host's Storage Server admits of new host storage (host regions,
/// staging, weights moved to the host): the host's available storage, with
/// what the host regions no session names return as they retire for it, less
/// the server's reserve and what its retained storage has yet to allocate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostStorage {
    /// The host's `MemAvailable`.
    pub available: u64,
    /// What the server leaves to the host's other processes.
    pub reserve: u64,
    /// Unallocated bytes of host regions and retained host storages.
    pub unallocated: u64,
    /// The bytes the host regions no session names return to the host as they retire, which
    /// they do for new host storage that does not fit otherwise: what their parts promise,
    /// allocated or not, and that of the regions already retiring. Stated from protocol version
    /// [`UNNAMED_HOST_REGIONS`](crate::protocol::UNNAMED_HOST_REGIONS); zero from a server before
    /// it, whose room counts no such region.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unnamed: u64,
}

impl HostStorage {
    /// The bytes of new host storage the server admits now: the returned bytes add to what is
    /// available before the reserve and the unallocated promises are taken from it, as the
    /// unnamed regions' unallocated promises are among the latter.
    pub fn room(&self) -> u64 {
        self.available
            .saturating_add(self.unnamed)
            .saturating_sub(self.reserve)
            .saturating_sub(self.unallocated)
    }

    /// The bytes the host must get back before it holds `bytes` more: what `bytes`, the reserve
    /// and the unallocated promises take beyond the memory available now. The unnamed regions
    /// return them as they retire when `bytes` fits the room.
    pub fn lacking(&self, bytes: u64) -> u64 {
        bytes
            .saturating_add(self.reserve)
            .saturating_add(self.unallocated)
            .saturating_sub(self.available)
    }
}

/// Whether `bytes` is zero: a field a protocol version added is left out of a message that
/// states none of it.
fn is_zero(bytes: &u64) -> bool {
    *bytes == 0
}

#[cfg(test)]
mod tests {
    use serde::Serialize;

    use super::HostStorage;
    use crate::protocol::{decode, encode};

    /// The room adds the bytes the unnamed regions return to what is available before the
    /// reserve and the unallocated promises are taken from it: when those exceed what is
    /// available, the returned bytes first make up the difference.
    #[test]
    fn the_room_counts_the_unnamed_bytes_before_the_reserve_and_the_promises() {
        let host = HostStorage {
            available: 100,
            reserve: 30,
            unallocated: 20,
            unnamed: 0,
        };
        assert_eq!(host.room(), 50);
        assert_eq!(host.lacking(50), 0);
        assert_eq!(
            HostStorage {
                unnamed: 40,
                ..host
            }
            .room(),
            90
        );

        // The reserve and the promises take 40 bytes more than is available: 50 returned bytes
        // leave a room of 10, and 10 bytes lack all 50 of them.
        let short = HostStorage {
            available: 10,
            reserve: 30,
            unallocated: 20,
            unnamed: 50,
        };
        assert_eq!(short.room(), 10);
        assert_eq!(short.lacking(10), 50);
        assert_eq!(short.lacking(11), 51);
    }

    /// A server of a version before the field states no unnamed bytes: its report reads as none,
    /// and a report of none leaves the field out, so such a peer reads it as it always did.
    #[test]
    fn a_report_without_unnamed_bytes_reads_as_none() {
        #[derive(Serialize)]
        struct Before {
            available: u64,
            reserve: u64,
            unallocated: u64,
        }

        let before = encode(&Before {
            available: 100,
            reserve: 30,
            unallocated: 20,
        })
        .unwrap();
        let read: HostStorage = decode(&before).unwrap();
        assert_eq!(
            read,
            HostStorage {
                available: 100,
                reserve: 30,
                unallocated: 20,
                unnamed: 0,
            }
        );
        assert_eq!(encode(&read).unwrap(), before);
    }
}
