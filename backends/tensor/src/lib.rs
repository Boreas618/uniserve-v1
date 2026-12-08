//! Tensors for HLSE: n-dimensional arrays of one element type on a device, their views and
//! the operations on them.
//!
//! ```rust
//! use tensor::{Tensor, DType, Device};
//! # use tensor::Error;
//! # fn main() -> Result<(), Error>{
//!
//! let a = Tensor::arange(0f32, 6f32, &Device::Cpu)?.reshape((2, 3))?;
//! let b = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?;
//! let c = a.matmul(&b)?;
//!
//! # Ok(())}
//! ```
//!
//! The crate serves inference only: a tensor is a value, it records no computation graph and
//! there are no gradients.
//!
//! ## Devices
//!
//! A [`Device`] is the CPU, whose backend is built into this crate, or a backend device
//! implemented outside of it through the two object-safe traits of [`backend`]:
//! [`backend::BackendDevice`] and [`backend::BackendStorage`]. Tensor operations are the same on
//! every device; each one checks its operands and calls one primitive of the storage's backend.
//! The operands of one operation are on the same device, and [`Tensor::to_device`] moves a
//! tensor between the CPU and a backend device.
//!
//! ## Storage access
//!
//! [`Tensor::from_storage`], [`Tensor::from_layout`] and [`Tensor::storage_and_layout`] give a
//! backend access to the storage under a tensor.
//!
//! ## Origin
//!
//! The crate is derived from `candle-core` of
//! [huggingface/candle](https://github.com/huggingface/candle); see the repository's README.

pub mod backend;
pub mod conv;
mod cpu_backend;
mod display;
mod dtype;
mod error;
mod layout;
pub mod nditer;
pub mod op;
pub mod scalar;
mod storage;
mod tensor;
mod tensor_ops;

pub use cpu_backend::{CpuStorage, NdArray};
pub use dtype::{DType, DeviceLocation};
pub use error::{Context, Error, Result};
pub use layout::{D, Dim, Dims, Layout, Shape, ShapeWithOneHole};
pub use scalar::{IntDType, WithDType};
pub use storage::{Device, Storage, StorageRef};
pub use tensor::{IndexOp, Tensor, TensorIndexer};
