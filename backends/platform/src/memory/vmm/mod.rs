//! Virtual memory management: shareable physical allocations, their handles,
//! and mappings of other allocations into this process.

mod dual;
mod handle;
mod physical;
mod range;
mod release;

pub use dual::{
    DetachedReleaseUnmap, DualMapping, DualParkCommit, DualView, ExecutedReleaseUnmap,
    LocalAllocation, SegmentKind,
};
pub(super) use handle::import_descriptor;
pub use handle::{HandleType, Protection, ShareableHandle};
pub(crate) use handle::{OwnedAllocationHandle, ReservedAddress};
pub use physical::{PhysicalAllocation, created_bytes};
pub(crate) use range::VirtualRange;
pub use release::{PendingRelease, ReleasedSegments, StreamFence};
