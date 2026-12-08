# tensor

The tensor library of [HLSE](../../README.md): n-dimensional arrays of one element type on a device, their views, the operations on them, a safe scalar CPU backend, and an open interface through which every other device is implemented outside this crate.

The crate serves inference only. A tensor is a value: it records no computation graph, and there are no gradients, variables or random initializers. The entire crate forbids `unsafe` (`unsafe_code = "forbid"`) and starts no threads.

```rust
use tensor::{Device, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::arange(0f32, 6f32, &Device::Cpu)?.reshape((2, 3))?;
    let b = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?;
    let c = a.matmul(&b)?;
    assert_eq!(c.dims(), [2, 4]);
    Ok(())
}
```

## What the crate provides

- `Tensor`: a reference-counted view (`Layout`: shape, strides, start offset) over a reference-counted `Storage`. Views (`narrow`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `broadcast_as`, `chunk`, `t`, indexing with `i(...)`) share the storage of the tensor they come from.
- Tensor operations built from backend primitives: element-wise arithmetic and comparisons with broadcasting, the integer operations `remainder`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_left_shift` and `bitwise_right_shift`, `where_cond`, reductions, `to_dtype`, `view` (reinterpreting bytes as another whole-byte element type), `contiguous`, `cat`, `stack`, `pad_with_zeros`, `gather`, `index_select`, `index_add`, `slice_set`, `matmul`, `conv1d`, `conv_transpose1d`, `conv2d`, 2D pooling and 2D nearest upsampling.
- `DType`: `U8`, `U32`, `I16`, `I32`, `I64`, `BF16`, `F16`, `F32`, `F64`, `F8E4M3`, `I8`, `F8E8M0`, and `F4` (FP4 E2M1 packed two to a byte). `DType::size_in_bytes` is the size of one element (`None` for `F4`), and `DType::storage_bytes` is the packed byte count for any element type. An `F4` tensor keeps the packed bytes it was built from with `Tensor::from_raw_buffer`, moves them between devices whole and writes them out with `Tensor::write_bytes`; the CPU backend refuses element-wise compute on packed/opaque storage types (`F4`, `I8`, `F8E8M0`).
- `Shape`, `Dim`, `D`, `Layout`, `NdArray`, `CpuStorage`, and `WithDType` for building tensors from host values and reading them back (`to_scalar`, `to_vec1`, `to_vec2`, `to_vec3`).
- `Tensor::from_raw_buffer` and `Tensor::write_bytes`: a tensor built from the little-endian bytes of its elements, and those bytes written out.
- `Display` and `Debug` for tensors and the crate's `Error`. `Debug` never triggers a blocking device-to-host transfer: CPU tensors format values, whereas non-CPU backend tensors format shape, dtype, and device location metadata only.

Index tensors of `index_select`, `gather`, and `index_add` may be `U8`, `U32`, `I16`, `I32`, or `I64`. Across all backends, an index equal to its integer type's maximum value (`I::MAX`, the `ABSENT` sentinel) writes zeros on `index_select`/`gather` and is skipped on `index_add`.

Arithmetic follows PyTorch where the two have the same expression:

- An integer tensor computes in its element type: `+`, `-` and `*` wrap, `/` truncates toward zero (`torch.div(.., rounding_mode="trunc")`), and `remainder` is `torch.remainder`, whose result is zero or has the sign of the divisor. A zero integer divisor is an error on the CPU backend.
- A unary operation on an integer tensor is computed when its result is an integer of the element type (`abs`, which wraps for the smallest signed value, `relu`, `sign`, `floor`, `ceil`, `round`) and is an error otherwise (`exp`, `neg`, `sqr`, `sqrt`, `gelu`, ...).
- A scalar operand of an integer tensor (`&x + 1.0`, `7.0 / &x`) is an integer of the element type and the operation is the one of two tensors, so it is exact for every value. No operation changes the element type: a scalar with a fractional part or out-of-range value is an error; a caller that wants the float result converts the tensor with `to_dtype` first.
- Sums, convolutions, and matrix products of `BF16` and `F16` tensors accumulate in `F32` on the CPU backend and round once into the element type.
- `Tensor::view(dtype)` is PyTorch's `Tensor.view(dtype)` between whole-byte element types. When a backend reports `BackendStorage::view_aliases() == true` (such as `ops`'s CUDA/meta storage), the returned tensor shares the same backing storage lock (`same_storage` returns `true`) with zero copy. On the CPU backend, storage is a typed vector, so `view` copies the reinterpreted bytes.

## Devices and the backend interface

A `Device` is `Cpu` or `Backend(Arc<dyn BackendDevice>)`, and a `Storage` is `Cpu(CpuStorage)` or `Backend(Box<dyn BackendStorage>)`. The CPU backend is built in. Any other device is a pair of types implementing the two object-safe traits of `tensor::backend` in another crate:

- `BackendDevice` states the device's `DeviceLocation` (a kind such as `"cuda"` and an ordinal), decides with `same_device` which devices may meet in one operation, allocates storages (`zeros`, `alloc_uninit`), copies host values to the device (`storage_from_cpu_storage`), waits for issued work (`synchronize`), and optionally records/replays execution graphs (`capture`, `replay`).
- `BackendStorage` holds the elements of a tensor and implements the primitives tensor operations are built from: `affine`, `unary`, `binary`, `cmp`, `where_cond`, `reduce`, `to_dtype`, `view`, `view_aliases`, `matmul`, `index_select`, `gather`, `index_add`, `copy_strided_src`, `copy2d`, `const_set`, `conv1d`, `conv_transpose1d`, `conv2d`, `avg_pool2d`, `max_pool2d`, `upsample_nearest2d`, together with `try_clone` and the device-to-host copy `to_cpu_storage`. Operations are named by the enums `UnaryOp`, `BinaryOp`, `CmpOp` and `ReduceOp`.

Tensor operations validate shapes, element types, and device agreement before invoking backend primitives. What a backend uses to reach storage:

- `Tensor::from_storage(storage, shape)` and `Tensor::from_layout(storage, layout)` build a tensor over caller-created storage.
- `Tensor::storage_and_layout()` locks the storage under a tensor for reading and returns it with the tensor's layout.

`tests/common/mod.rs` holds a complete backend written against the public interface only, which keeps its elements in host memory and computes with `CpuStorage`. The integration tests run on both `Device::Cpu` and that host backend device.

## Building

The crate builds in pure safe Rust with no target-specific `rustflags` or Cargo features. It is the workspace member `backends/tensor` of HLSE, inherits the workspace edition and lints (`unsafe_code = "forbid"`), and enforces the workspace disallowed-API list via `backends/tensor/clippy.toml`.

```sh
cargo build -p tensor
cargo clippy -p tensor --all-targets -- -D warnings
cargo fmt -p tensor -- --check
cargo test -p tensor
```

## Origin and license

This crate is derived from `candle-core` of [huggingface/candle](https://github.com/huggingface/candle), imported at upstream commit `cfcbd7186d13271843ce7eb41d25659bd0835850`. Candle is licensed under either of the MIT license or the Apache License, Version 2.0, at your option; this crate is distributed under the same terms, unlike the rest of the workspace, and both license texts, with the upstream copyright notices, are kept beside this README (`LICENSE-MIT`, `LICENSE-APACHE`).

"Candle" names the upstream project only; this crate is not candle and is not endorsed by its authors.
