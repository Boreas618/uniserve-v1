//! What the fused decoder layers ([`super::GatedDeltaMoeLayer`], [`super::IndexedMoeLayer`]) read
//! of a checkpoint's routed experts to pack them at open: the rank's block of every expert's
//! NVFP4 columns and the block's scales.

use std::ops::Range;

use evoserve::Result;
use evoserve::checkpoint::{Selection, Weights};
use evoserve::kernel::call;
use evoserve::tensor::{DType, Tensor};

use crate::ops::{DynamicScale, DynamicScaleArgs};

/// The routed experts of a checkpoint that stores one module an expert
/// (`<experts>.<e>.{gate,up,down}_proj`) and the rank's block of each one's columns.
pub(super) struct Stack<'s, 'c> {
    pub(super) experts: Weights<'c>,
    pub(super) count: usize,
    pub(super) columns: &'s Range<usize>,
    pub(super) hidden: usize,
}

impl Stack<'_, '_> {
    /// The `leaf` field of every expert's gate rows then its up rows of the rank's columns,
    /// `[experts, 2 · width, hidden / per]` of `dtype`, `per` elements of a row a stored element.
    pub(super) fn up_gate(&self, leaf: &str, per: usize, dtype: DType) -> Result<Tensor> {
        let selection = [(0, std::slice::from_ref(self.columns))];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = (0..self.count)
            .flat_map(|expert| {
                ["gate_proj", "up_proj"].map(|name| {
                    (
                        self.experts.at(expert).at(name).at(leaf).with_dtype(dtype),
                        &selection[..],
                    )
                })
            })
            .collect();
        Weights::concat(
            &[self.count, 2 * self.columns.len(), self.hidden / per],
            &parts,
        )
    }

    /// The `leaf` field of every expert's down projection, its columns of the rank's,
    /// `[experts, hidden, width / per]` of `dtype`.
    pub(super) fn down(&self, leaf: &str, per: usize, dtype: DType) -> Result<Tensor> {
        let columns = self.columns.start / per..self.columns.end / per;
        let selection = [(1, std::slice::from_ref(&columns))];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = (0..self.count)
            .map(|expert| {
                (
                    self.experts
                        .at(expert)
                        .at("down_proj")
                        .at(leaf)
                        .with_dtype(dtype),
                    &selection[..],
                )
            })
            .collect();
        Weights::concat(&[self.count, self.hidden, columns.len()], &parts)
    }

    /// The scalar `leaf` of each of `projections` of every expert, projection by projection:
    /// `[projections · experts]` F32.
    pub(super) fn scales(&self, projections: &[&str], leaf: &str) -> Result<Tensor> {
        let whole: Selection<'_> = &[];
        let parts: Vec<(Weights<'_>, Selection<'_>)> = projections
            .iter()
            .flat_map(|name| {
                (0..self.count).map(move |expert| {
                    (
                        self.experts
                            .at(expert)
                            .at(name)
                            .at(leaf)
                            .with_dtype(DType::F32),
                        whole,
                    )
                })
            })
            .collect();
        Weights::concat(&[projections.len() * self.count], &parts)
    }
}

/// The largest of the positive `scales`, `[1]` F32.
pub(super) fn largest(scales: &Tensor) -> Result<Tensor> {
    let mut scale = Tensor::temporary(&[1], DType::F32);
    call::<DynamicScale>(DynamicScaleArgs {
        x: scales,
        range: 1.0,
        scale: &mut scale,
    })?;
    Ok(scale)
}
