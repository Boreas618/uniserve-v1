//! The kernels of `ops::attention`'s operators, and what their launches share.
//!
//! - `paged_attention` ([`paged`]): trtllm-gen's FMHA kernels for a cache of the queries' own
//!   16-bit type at the head and page widths its library holds kernels for, registered at those
//!   keys, and this package's Triton programs for every other cache (an E4M3 page with one scale
//!   per page, a dense page of another type than the queries), registered at the operator's name;
//! - `dense_attention` ([`dense`]): the FP32 module (cuBLASLt products and a softmax kernel) at
//!   `f32`, and FlashAttention-4's forward pass at `bf16` and `f16`;
//! - `sparse_attention` ([`sparse`]): one kernel over three modules, the one for the target's
//!   architecture (tcgen05 on data-center Blackwell, wgmma on Hopper, FlashInfer's CuTe DSL pass
//!   on SM120);
//! - `index_scores` and `indexed_attention` ([`indexed`]): Triton programs.
//!
//! A native module is handed its call structure (`Call`, `DenseCall`, `SparseCall`), whose C
//! declaration is generated from it (`crate::headers`) with its layout asserted.

mod dense;
mod indexed;
mod paged;
mod sparse;

use ops::{Error, Operand, Registry, Result, abi};

#[cfg(test)]
pub(crate) use dense::{DenseCall, Mask};
#[cfg(test)]
pub(crate) use paged::Call;
#[cfg(test)]
pub(crate) use sparse::SparseCall;

pub(crate) fn register(registry: &mut Registry) {
    paged::register(registry);
    dense::register(registry);
    sparse::register(registry);
    indexed::register(registry);
}

/// The elements between consecutive rows of a `[rows, heads, dim]` view.
///
/// Every attention program takes a row's stride and a head's stride as separate launch values, so
/// an axis is named here by its distance from the last one — element last, head second to last,
/// row third to last — and never by its index in a rank-2 view. Reading the head axis as the row
/// axis states `head_dim` where the program expects `heads * head_dim`, which traverses every head of
/// a row two bytes into the row and breaks the sixteen-byte vector loads the sm100 programs are
/// compiled for.
fn row_stride(view: &Operand) -> u64 {
    axis_stride(view, 2)
}

/// The elements between consecutive heads of a `[rows, heads, dim]` view.
fn head_stride(view: &Operand) -> u64 {
    axis_stride(view, 1)
}

/// The stride of the axis `from_last` positions from the last, or `0` when the view has no such
/// axis.
fn axis_stride(view: &Operand, from_last: usize) -> u64 {
    match view.rank().checked_sub(from_last + 1) {
        Some(axis) => view.stride(axis),
        None => 0,
    }
}

/// The alignment every attention program states for its tensor operands, in bytes.
///
/// The tensor-core programs move rows with sixteen-byte vector loads and 128-byte-swizzled TMA
/// boxes (`gmemalign16`) and take `i64` strides, so an operand's base and every axis they traverse
/// must fall on a whole sixteen-byte unit.
const ATTENTION_ALIGNMENT: u64 = 16;

/// Refuses an operand the tensor-core programs cannot address.
///
/// Their descriptors state a sixteen-byte-aligned tensor pointer and take the strides of the axes
/// they traverse, so every address they form must be a whole number of sixteen-byte units: the base,
/// and each stride of an axis that is not the vectorized last one. A view carved at an odd element
/// offset faults inside the kernel with no word about which operand, so it is refused here, by
/// name.
fn check_vector_alignment(operator: &'static str, name: &str, view: &Operand) -> Result<()> {
    // A four-bit element type packs two elements a byte, so "sixteen bytes" is not a whole number
    // of its elements and the kernels that read one state their own alignment.
    let Some(bytes) = abi::bytes(view.dtype).filter(|bytes| *bytes > 0) else {
        return Ok(());
    };
    if !ATTENTION_ALIGNMENT.is_multiple_of(bytes) {
        return Ok(());
    }

    let unit = ATTENTION_ALIGNMENT / bytes;
    let address = view.ptr.address();
    if !address.is_multiple_of(ATTENTION_ALIGNMENT) {
        return Err(Error::argument(
            operator,
            format!(
                "the {name} starts at {address:#x}, which is not {ATTENTION_ALIGNMENT} bytes aligned"
            ),
        ));
    }
    for axis in 0..view.rank().saturating_sub(1) {
        let stride = view.stride(axis);
        if !stride.is_multiple_of(unit) {
            return Err(Error::argument(
                operator,
                format!(
                    "the {name} has a stride of {stride} elements on axis {axis}, which is not a \
                     whole number of {unit}-element ({ATTENTION_ALIGNMENT}-byte) units"
                ),
            ));
        }
    }
    Ok(())
}

/// An extent as the C ABI's `i64`, or an argument error naming `operator`.
fn to_i64(operator: &'static str, value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::argument(operator, "an extent above i64::MAX"))
}

/// The device address of an operand, as a call structure's pointer field holds it.
fn pointer<T>(view: &Operand) -> *const T {
    view.ptr.address() as usize as *const T
}

/// The device address of an operand a native module writes.
fn pointer_mut<T>(view: &Operand) -> *mut T {
    view.ptr.address() as usize as *mut T
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;
    use tensor::DType;

    use super::*;

    /// A `[tokens, heads, dim]` view states its row stride and its head stride, not the two
    /// strides nearest the last axis: 32 heads of 128 elements put the next token 4096 elements
    /// on, and the next head 128.
    #[test]
    fn a_rows_strides_are_the_rows_and_not_the_head() {
        let view = Operand::new(
            DevicePtr::from_address(0x1_0000),
            DType::BF16,
            &[15, 32, 128],
        );
        assert_eq!(row_stride(&view), 4096);
        assert_eq!(head_stride(&view), 128);
    }

    /// A view whose base or whose traversed stride is not a whole sixteen-byte unit is refused,
    /// naming the operand.
    #[test]
    fn a_misaligned_operand_is_refused_by_name() {
        let ok = Operand::new(
            DevicePtr::from_address(0x1_0000),
            DType::BF16,
            &[15, 32, 128],
        );
        check_vector_alignment("test", "query", &ok).unwrap();

        let odd_base = Operand::new(
            DevicePtr::from_address(0x1_0002),
            DType::BF16,
            &[15, 32, 128],
        );
        let refusal = check_vector_alignment("test", "query", &odd_base).unwrap_err();
        assert!(
            refusal.to_string().contains("16 bytes aligned"),
            "{refusal}"
        );

        // A row of 100 BF16 elements is 200 bytes: every second row starts eight bytes off.
        let narrow = Operand::new(DevicePtr::from_address(0x1_0000), DType::BF16, &[4, 100]);
        let refusal = check_vector_alignment("test", "key", &narrow).unwrap_err();
        assert!(refusal.to_string().contains("stride of 100"), "{refusal}");
    }
}
