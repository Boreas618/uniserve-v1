//! Shared symmetric-staging helpers for collective-fused residual norms.

use hlse::Result;
use hlse::compute::{self, collective};
use hlse::mesh::Axis;

/// Descriptor of a named multicast symmetric buffer of a fused all-reduce collective.
#[derive(Clone, Copy)]
pub struct SymmetricBufferConfig {
    pub name: &'static str,
    pub region_bytes: usize,
    pub local_bytes: usize,
}

/// Symmetric staging descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_STAGING: SymmetricBufferConfig = SymmetricBufferConfig {
    name: "builtin-kernels/all_reduce_gated_residual_norm",
    region_bytes: 40 * 1024 * 1024 + 384,
    local_bytes: 768,
};

/// 3-ring BT two-shot symmetric descriptor for [`crate::ops::AllReduceGatedResidualNorm`].
pub const AR_GRN_BT_STAGING: SymmetricBufferConfig = SymmetricBufferConfig {
    name: "builtin-kernels/all_reduce_gated_residual_norm_bt",
    region_bytes: 108 * 1024 * 1024,
    local_bytes: 256,
};

/// Returns the direct epilogue publish mode (`0` = none, `2` = Path 2 BT 2-shot) supported for a
/// `[2 * tokens, hidden]` (`[branch; shared]`) BF16 input immediately consumed by
/// [`crate::ops::AllReduceGatedResidualNorm`] along `axis`. Path 1 Lamport (`total_bytes * ranks
/// <= 4 MiB`, e.g. BS=1) returns `0` because `all_reduce_gated_residual_norm`'s 1024-thread
/// single-pass `multimem.st` beats publishing from 512-thread `combine_normed`.
pub fn ar_grn_direct_publish_mode(axis: Axis, tokens: usize, hidden: usize) -> Result<usize> {
    const MIB: usize = 1024 * 1024;
    const LAMPORT_SLOT_BYTES: usize = 4 * MIB;
    const BT_BYTES: usize = 18 * MIB;

    if tokens == 0
        || hidden == 0
        || hidden > 8192
        || !hidden.is_multiple_of(8)
        || !compute::properties().is_ok_and(|properties| properties.capability >= (9, 0))
    {
        return Ok(0);
    }
    let Some(sym) = collective::symmetric(
        axis,
        AR_GRN_STAGING.name,
        AR_GRN_STAGING.region_bytes,
        AR_GRN_STAGING.local_bytes,
        collective::Fill::Zero,
    )?
    else {
        return Ok(0);
    };
    let ranks = sym.ranks as usize;
    if !matches!(ranks, 2 | 4 | 8) {
        return Ok(0);
    }
    let row_bytes = hidden * 2;
    let total_rows = 2 * tokens;
    let total_bytes = total_rows * row_bytes;
    if total_bytes * ranks <= LAMPORT_SLOT_BYTES {
        return Ok(0);
    }
    let owned_rows = total_rows.div_ceil(ranks);
    if total_bytes <= BT_BYTES
        && owned_rows * row_bytes <= BT_BYTES / ranks
        && collective::symmetric(
            axis,
            AR_GRN_BT_STAGING.name,
            AR_GRN_BT_STAGING.region_bytes,
            AR_GRN_BT_STAGING.local_bytes,
            collective::Fill::Bits16(0x8000),
        )?
        .is_some()
    {
        return Ok(2);
    }
    Ok(0)
}
