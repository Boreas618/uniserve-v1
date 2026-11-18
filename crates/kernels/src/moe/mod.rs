//! The kernels of `ops::moe`'s operators: the router's top-k, the sort of routes into expert
//! tiles, the grouped expert products, the combine of each token's routes and the expert-parallel
//! exchange.

use ops::abi;
use ops::{Error, Operand, Registry, Result};
use tensor::DType;

pub(crate) mod combine;
mod exchange;
pub(crate) mod grouped;
mod routing;
pub(crate) mod sort;

pub(crate) fn register(registry: &mut Registry) {
    combine::register(registry);
    exchange::register(registry);
    grouped::register(registry);
    routing::register(registry);
    sort::register(registry);
}

/// The elements between consecutive rows of a view.
fn row_stride(view: &Operand) -> u64 {
    if view.rank() >= 2 {
        view.stride(view.rank() - 2)
    } else {
        0
    }
}

/// An extent as the `i64` an entry reads.
fn to_i64(operator: &'static str, value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::argument(operator, "an extent above i64::MAX"))
}

/// An extent as the `i32` a kernel reads.
fn to_i32(operator: &'static str, value: u64) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::argument(operator, "an extent above i32::MAX"))
}

/// Check that `view` is a `u32` metadata vector whose elements are contiguous.
///
/// The entries index this metadata from its first element, so what they need is a unit stride on
/// the last axis. They do **not** need a row width of one: a vector's last axis is its length, so a
/// width check here refuses every list longer than a single element, which is every list a real
/// batch produces.
fn require_u32_vector(operator: &'static str, view: &Operand) -> Result<()> {
    if view.dtype != DType::U32 {
        return Err(Error::argument(
            operator,
            format!("expected u32 metadata, found {}", abi::name(view.dtype)),
        ));
    }
    if view.last_stride() != 1 {
        return Err(Error::argument(
            operator,
            format!(
                "expected a unit stride on the metadata's last axis, found {}",
                view.last_stride()
            ),
        ));
    }
    Ok(())
}

/// A device address as a call structure's pointer.
fn address<T>(operand: &Operand) -> *const T {
    operand.ptr.address() as usize as *const T
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    /// A sort's tile and route lists are as long as the sort's bounds say.
    ///
    /// A check that demanded a row width of one on these lists holds only for a sort of a single
    /// tile: a decode batch of 15 tokens with 8 routes each has 120 tiles.
    #[test]
    fn a_metadata_vector_longer_than_one_element_is_accepted() {
        let list = Operand::new(DevicePtr::from_address(0x1000), DType::U32, &[120]);
        assert!(require_u32_vector("moe_sort", &list).is_ok());
    }

    /// The same check still refuses what the entries cannot read.
    #[test]
    fn a_metadata_vector_of_the_wrong_element_type_is_refused() {
        let list = Operand::new(DevicePtr::from_address(0x1000), DType::BF16, &[120]);
        let error = require_u32_vector("moe_sort", &list).unwrap_err();
        assert!(
            error.to_string().contains("expected u32 metadata"),
            "{error}"
        );
    }
}
