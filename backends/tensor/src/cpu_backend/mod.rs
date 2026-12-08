//! The CPU backend: host storage, host array conversion, and host kernels.

mod conv2d;
mod device;
mod kernels;
mod storage;
mod utils;

pub use device::NdArray;
pub(crate) use device::{from_raw_bytes, write_bytes};
pub use storage::CpuStorage;
