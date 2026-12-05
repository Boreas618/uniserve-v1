//! The GB200 plugin.
//!
//! A GB200 superchip is one Grace CPU and two Blackwell GPUs; a compute tray holds two. Each GPU
//! reaches the other GPUs of the NVLink domain through its NVLink switch ports, which the
//! calibration measures as the GPU's egress, ingress and duplex (an end of the protocol). Each
//! GPU reaches host storage through the chip-to-chip interconnect of its superchip's Grace,
//! whose memory is the GPU's host NUMA node. The interconnect is one budget per Grace, shared
//! by both directions and both GPUs: measured on four GB200s of one tray, one GPU moves
//! 192 GB/s from device to host and 209 GB/s from host to device alone, 328 GB/s in both
//! directions together, and the two GPUs of one Grace 331-364 GB/s together whatever the mix of
//! directions; NVLink copies run beside them unslowed. So the plugin pools, per Grace, the host
//! links of its two GPUs, and per GPU its own host links ([`super::grace_pools`]).
//!
//! The same measurement found that the copy engines move short rows far below a link's rate
//! (64 KiB runs at 118 GB/s as a batch, 4 MiB at 709 GB/s), so pitched copies are timed from a
//! row of 256 bytes, one key or value head of 128 BF16 elements, to 4 MiB.

use super::{Gpu, Hardware};
use crate::transfer::{Platform, Pool};

/// The GB200 platform.
pub struct Gb200;

impl Hardware for Gb200 {
    fn platform(&self) -> Platform {
        Platform {
            name: "GB200".to_owned(),
            validated: true,
        }
    }

    fn describes(&self, product: &str) -> bool {
        product.contains("GB200")
    }

    fn pools(&self, gpus: &[Gpu]) -> Vec<Pool> {
        super::grace_pools(gpus)
    }

    fn row_widths(&self) -> &'static [u64] {
        &[
            256,
            1 << 10,
            4 << 10,
            16 << 10,
            64 << 10,
            256 << 10,
            1 << 20,
            4 << 20,
        ]
    }
}
