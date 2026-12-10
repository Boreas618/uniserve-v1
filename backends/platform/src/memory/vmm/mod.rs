//! Virtual memory management: shareable physical allocations, their handles,
//! and mappings of other allocations into this process.

mod dual;
mod handle;
mod physical;
mod range;
mod release;
mod segmented;

pub use dual::{
    DualMapAbort, DualMapParkedOutcome, DualMapParkedPlan, DualMapReservation, DualMappedBatch,
    DualMapping, DualMoveCommit, DualMoveOutcome, DualMovePlan, DualParkCommit, DualUnmapOutcome,
    DualUnmapPlan, DualView, SegmentKind,
};
pub(super) use handle::import_descriptor;
pub use handle::{HandleType, Protection, ShareableHandle};
pub(crate) use handle::{OwnedAllocationHandle, ReservedAddress};
pub(crate) use physical::count_created;
pub use physical::{PhysicalAllocation, created_bytes};
pub(crate) use range::VirtualRange;
pub use release::ReleasedSegments;
pub use segmented::{
    SegmentedAbort, SegmentedCreatePlan, SegmentedCreated, SegmentedImportPlan, SegmentedImported,
    SegmentedMapping, SegmentedUnmapOutcome, SegmentedUnmapPlan,
};
