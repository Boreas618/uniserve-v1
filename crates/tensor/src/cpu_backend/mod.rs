//! The CPU backend: host storage, device allocation, executor, and host kernels.

mod conv2d;
mod device;
mod executor;
mod kernels;
mod storage;
mod utils;

pub use device::{CpuDevice, NdArray};
pub(crate) use device::{from_raw_bytes, write_bytes};
pub use executor::{CpuExecutor, ExecutorConfig};
pub use storage::{CpuStorage, CpuStorageRef};
pub use utils::{
    Map1, Map1Any, Map2, Map2InPlace, Map2U8, binary_map, binary_map_vec, binary_map_vec_par,
    unary_map, unary_map_vec, unary_map_vec_par,
};
