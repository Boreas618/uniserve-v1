//! Device and host memory management: VMM, allocations, pools, allocator, and stream-ordered copies.

pub(crate) mod allocation;
pub(crate) mod allocator;
pub(crate) mod copy;
pub(crate) mod lease;
pub(crate) mod pool;
pub(crate) mod vmm;
