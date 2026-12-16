//! Whole decoder-layer steps as native CUDA modules over hyper-connected streams across four or
//! eight tensor-parallel ranks, each one operator of `crate::fused::ops`, and the open-time packs
//! of their weights.
//!
//! - `gdn`: one gated delta + routed experts layer step ([`crate::fused::ops::GatedDeltaMoe`]) and
//!   the packing of its weights ([`crate::fused::ops::GatedDeltaMoePack`]), at every rank shape of
//!   [`crate::fused::ops::DeltaShape`] (four or eight ranks).
//! - `qsa`: the sparse layer ([`crate::fused::ops::SparseLayer`]), indexed sparse attention and a
//!   sparse MoE, and the packs of its weights, at every rank shape of
//!   [`crate::fused::ops::SparseShape`] (four or eight ranks).

use hlse::compute::{self, Properties};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

mod experts;
mod gdn;
mod prefill_select;
mod qsa;

/// Registers every kernel of the package.
pub fn register() {
    experts::register();
    gdn::register();
    prefill_select::register();
    qsa::register();
}

/// Verifies that the active device has compute capability SM10x (`10.x`) required by `tcgen05`
/// (`sm_100a`) modules and returns its properties.
pub(crate) fn require_tcgen05_sm10x(operator: &str) -> Result<Properties> {
    let properties = compute::properties()?;
    if properties.capability.0 != 10 {
        return Err(Error::new(format!(
            "{operator}: the tcgen05 module requires SM10x (compute capability 10.x), not {:?}",
            properties.capability
        )));
    }
    Ok(properties)
}

/// Verifies that the active device meets at least `(major, minor)` compute capability and returns
/// its properties. Used by portable CUDA modules that do not emit architecture-pinned `tcgen05`
/// instructions.
pub(crate) fn require_capability_at_least(
    operator: &str,
    major: u32,
    minor: u32,
) -> Result<Properties> {
    let properties = compute::properties()?;
    if properties.capability < (major, minor) {
        return Err(Error::new(format!(
            "{operator}: requires compute capability >= {major}.{minor}, not {:?}",
            properties.capability
        )));
    }
    Ok(properties)
}

/// Refuses `tensor` unless it is row-major contiguous with exact `shape` and `dtype`.
pub(crate) fn expect_contiguous(
    operator: &str,
    name: &str,
    tensor: &Tensor,
    shape: &[usize],
    dtype: DType,
) -> Result<()> {
    let strides = tensor.strides();
    let contiguous = strides.len() == shape.len() && {
        let mut expected = 1_usize;
        let mut ok = true;
        for (&extent, &actual) in shape.iter().zip(strides.iter()).rev() {
            if actual != expected {
                ok = false;
                break;
            }
            expected *= extent;
        }
        ok
    };
    if tensor.shape() != shape || tensor.dtype() != dtype || !contiguous {
        return Err(Error::new(format!(
            "{operator}: {name} is {:?} {:?} at strides {strides:?}, contiguous {shape:?} \
             {dtype:?} expected",
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::interface::{Interface, output};
    use hlse::objects::Device;

    use super::*;

    struct CapDevice(u32, u32, u32);

    impl Dispatcher for CapDevice {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            _input: &[u8],
        ) -> Result<Vec<u8>> {
            match (
                interface,
                <dyn Device as Interface>::METHODS
                    .get(method as usize)
                    .copied(),
            ) {
                ("Device", Some("properties")) => output(&Properties {
                    capability: (self.0, self.1),
                    multiprocessors: self.2,
                    memory_bandwidth: 0,
                    bf16_throughput: None,
                    nvfp4_throughput: None,
                }),
                other => Err(Error::new(format!("unexpected call {other:?}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(u32::MAX),
                other => Err(Error::new(format!("unexpected startup {other}"))),
            }
        }
    }

    #[test]
    fn require_tcgen05_sm10x_accepts_sm10x_steppings_and_rejects_other_majors() -> Result<()> {
        for (major, minor, sms, expected_ok) in [
            (10, 0, 128, true),
            (10, 3, 160, true),
            (9, 0, 132, false),
            (11, 0, 192, false),
        ] {
            let (_, res) = test_objects::scope(Box::new(CapDevice(major, minor, sms)), || {
                require_tcgen05_sm10x("test")
            });
            assert_eq!(res.is_ok(), expected_ok);
            if let Ok(props) = res {
                assert_eq!(props.multiprocessors, sms);
            }
        }
        Ok(())
    }

    #[test]
    fn require_capability_at_least_accepts_target_and_newer_architectures() -> Result<()> {
        for (major, minor, sms, expected_ok) in [
            (8, 0, 108, false),
            (9, 0, 132, false),
            (10, 0, 148, true),
            (10, 3, 160, true),
            (11, 0, 192, true),
        ] {
            let (_, res) = test_objects::scope(Box::new(CapDevice(major, minor, sms)), || {
                require_capability_at_least("test", 10, 0)
            });
            assert_eq!(res.is_ok(), expected_ok);
            if let Ok(props) = res {
                assert_eq!(props.multiprocessors, sms);
            }
        }
        Ok(())
    }
}
