//! The GB300 plugin, written from the vendor's specifications alone: no GB300 host has been
//! measured, so its platform states itself unvalidated ([`Platform::validated`] is false) and no
//! report may present a plan or a rate of it as checked.
//!
//! The vendor describes the GB300 superchip as the GB200's is built: one Grace CPU and two
//! Blackwell Ultra GPUs joined by the NVLink chip-to-chip interconnect (900 GB/s between the
//! Grace and its GPUs, both directions together), each GPU on fifth-generation NVLink switch
//! ports (1.8 TB/s per GPU, both directions together). The plugin therefore states the same
//! sharing as the GB200 plugin (per Grace, the host links of its GPUs; per GPU, its own) and
//! times the same row widths; whether the interconnect is one budget per Grace on this platform
//! too is the hypothesis the first GB300 calibration must confirm, by its pools' rates against
//! their links' rates measured alone.

use super::{Gpu, Hardware};
use crate::transfer::{Platform, Pool};

/// The GB300 platform.
pub struct Gb300;

impl Hardware for Gb300 {
    fn platform(&self) -> Platform {
        Platform {
            name: "GB300".to_owned(),
            validated: false,
        }
    }

    fn describes(&self, product: &str) -> bool {
        product.contains("GB300")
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
