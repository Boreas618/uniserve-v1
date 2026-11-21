//! The fused operators and the stateless functions: one function each, over tensors.
//!
//! A fused operator is a computation the kernel library has one kernel for where a composition of
//! tensor operations would launch several and round between them: a normalization with its row
//! statistics, a product over packed weights. Each is one function that checks its call and
//! states it as a value of a call type implementing [`common::Fused`], whose two implementations
//! state the same arithmetic on the two kinds of device a tensor is on:
//!
//! - the **CPU device** computes the operator's formula with the tensor library's operations, in
//!   FP32, rounding where the kernel rounds (`Fused::cpu`);
//! - the **device backend** takes the outputs from the context's allocator (`ops::empty`),
//!   states the arguments (`ops::operand`) and calls the operator (`ops::call`), whose kernel the
//!   call's key resolves (`Fused::launch`). Under a meta context the call states the modules it
//!   reaches and computes nothing.
//!
//! `common::compute` is the one place the implementation is chosen, by the device of the call's
//! tensors; mixing devices is refused by the tensor operation or the operand that meets the other
//! device.

pub(crate) mod common;
mod linear;
mod nvfp4;

pub use linear::{WeightOrder, dynamic_scales, linear, linear_dequant, linear_fp8, linear_nvfp4};
