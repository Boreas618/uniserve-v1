//! Core transformer and causal-LM built-in kernels compiled into `hlse-builtins`:
//! elementwise/gather/embedding, dense/MXFP8 GEMM, normalization, rotary embeddings,
//! NVSwitch multicast collectives, and distributed argmax.

mod argmax;
mod collective;
mod element;
mod linear;
mod norm;
mod rotary;

pub(crate) use collective::{Buffer, multicast_capable, reserve_ar_grn_bt_buffer};
pub use collective::{CollectiveTactic, register_collective};
pub(crate) use element::{
    BuiltinActAndMul, ROW_GATHER_CUDA_SOURCE, batched_row_gather_kernel, elem_gather_kernel,
};
pub(crate) use rotary::launch_qk_norm_rope;

pub(crate) fn register() {
    element::register();
    linear::register();
    norm::register();
    rotary::register();
    collective::register();
    argmax::register();
}
