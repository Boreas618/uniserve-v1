//! N-dimensional strided run enumeration and adjacent copy/fill coalescing.

use super::super::layout::Logical;
use super::super::region::IndexRange;
use super::super::{Copy, Error, Fill, Result};
use super::context::View;

/// Every box of a part: the product of its segments.
pub(super) fn product_spans(logical: &Logical) -> Vec<Vec<IndexRange>> {
    if logical.segments.iter().all(|segments| segments.len() == 1) {
        return vec![
            logical
                .segments
                .iter()
                .map(|segments| segments[0].span)
                .collect(),
        ];
    }
    let mut boxes = vec![Vec::new()];
    for segments in &logical.segments {
        boxes = boxes
            .into_iter()
            .flat_map(|prefix| {
                segments.iter().map(move |segment| {
                    let mut next = prefix.clone();
                    next.push(segment.span);
                    next
                })
            })
            .collect();
    }
    boxes
}

/// Inline dimension capacity for stack-allocated run enumeration without heap allocations.
const STACK_DIMS: usize = 8;

/// Visits every strided run moving the logical box `logical` from `from` to `into` without
/// intermediate heap allocations for tensors of up to [`STACK_DIMS`] dimensions.
pub(super) fn for_each_region_run(
    logical: &[IndexRange],
    from: &View<'_>,
    into: &View<'_>,
    emit: impl FnMut(Run) -> Result<()>,
) -> Result<()> {
    if from.element != into.element {
        return Err(Error::Manifest(
            "a block's source and target elements differ in size".into(),
        ));
    }
    if logical.len() <= STACK_DIMS {
        let n = logical.len();
        let mut dims = [(0_u64, 0_u64, 0_u64); STACK_DIMS];
        let mut source_local = [0_u64; STACK_DIMS];
        let mut target_local = [0_u64; STACK_DIMS];
        for (dim, span) in logical.iter().enumerate() {
            let missing = || Error::Manifest(format!("a block is not held along dimension {dim}"));
            let (source_start, source_step) = from.locate(dim, span).ok_or_else(missing)?;
            let (target_start, target_step) = into.locate(dim, span).ok_or_else(missing)?;
            source_local[dim] = source_start;
            target_local[dim] = target_start;
            dims[dim] = (
                span.count,
                source_step * from.strides[dim] * from.element,
                target_step * into.strides[dim] * into.element,
            );
        }
        let source_base = from.address(&source_local[..n]);
        let target_base = into.address(&target_local[..n]);
        return for_each_run_two_sides(source_base, target_base, &dims[..n], from.element, emit);
    }
    let mut dims = Vec::with_capacity(logical.len());
    let mut source_local = Vec::with_capacity(logical.len());
    let mut target_local = Vec::with_capacity(logical.len());
    for (dim, span) in logical.iter().enumerate() {
        let missing = || Error::Manifest(format!("a block is not held along dimension {dim}"));
        let (source_start, source_step) = from.locate(dim, span).ok_or_else(missing)?;
        let (target_start, target_step) = into.locate(dim, span).ok_or_else(missing)?;
        source_local.push(source_start);
        target_local.push(target_start);
        dims.push((
            span.count,
            source_step * from.strides[dim] * from.element,
            target_step * into.strides[dim] * into.element,
        ));
    }
    let source_base = from.address(&source_local);
    let target_base = into.address(&target_local);
    for_each_run_two_sides(source_base, target_base, &dims, from.element, emit)
}

pub(super) type Run = ((u64, u64), u64, u64, (u64, u64));

/// Visits the strided runs covering a box whose dimension `d` has `dims[d] =
/// (count, source byte stride, target byte stride)`: the innermost
/// dimensions contiguous on both sides form a run, the next dimension its
/// rows, and the rest are enumerated.
fn for_each_run_two_sides(
    source: u64,
    target: u64,
    dims: &[(u64, u64, u64)],
    element: u64,
    mut emit: impl FnMut(Run) -> Result<()>,
) -> Result<()> {
    if dims.iter().any(|(count, _, _)| *count == 0) {
        return Ok(());
    }
    if dims.len() <= STACK_DIMS {
        let mut ordered = [(0_u64, 0_u64, 0_u64); STACK_DIMS];
        let mut len = 0;
        for &entry in dims {
            if entry.0 > 1 {
                ordered[len] = entry;
                len += 1;
            }
        }
        ordered[..len].sort_by_key(|&(_, source_stride, target_stride)| {
            (
                std::cmp::Reverse(target_stride),
                std::cmp::Reverse(source_stride),
            )
        });
        let mut length = element;
        while len > 0 {
            let (count, source_stride, target_stride) = ordered[len - 1];
            if source_stride == length && target_stride == length {
                length *= count;
                len -= 1;
            } else {
                break;
            }
        }
        let (rows, source_pitch, target_pitch) = if len > 0 {
            len -= 1;
            ordered[len]
        } else {
            (1, 0, 0)
        };
        let mut index = [0_u64; STACK_DIMS];
        loop {
            let (mut s, mut t) = (source, target);
            for position in 0..len {
                let (_, source_stride, target_stride) = ordered[position];
                s += index[position] * source_stride;
                t += index[position] * target_stride;
            }
            emit(((s, t), length, rows, (source_pitch, target_pitch)))?;
            let mut dim = len;
            loop {
                if dim == 0 {
                    return Ok(());
                }
                dim -= 1;
                index[dim] += 1;
                if index[dim] < ordered[dim].0 {
                    break;
                }
                index[dim] = 0;
            }
        }
    }
    let mut ordered: Vec<(u64, u64, u64)> = dims
        .iter()
        .copied()
        .filter(|(count, _, _)| *count > 1)
        .collect();
    ordered.sort_by_key(|&(_, source_stride, target_stride)| {
        (
            std::cmp::Reverse(target_stride),
            std::cmp::Reverse(source_stride),
        )
    });
    let mut length = element;
    while let Some(&(count, source_stride, target_stride)) = ordered.last() {
        if source_stride == length && target_stride == length {
            length *= count;
            ordered.pop();
        } else {
            break;
        }
    }
    let (rows, source_pitch, target_pitch) = ordered.pop().unwrap_or((1, 0, 0));
    let mut index = vec![0_u64; ordered.len()];
    loop {
        let (mut s, mut t) = (source, target);
        for (position, (_, source_stride, target_stride)) in ordered.iter().enumerate() {
            s += index[position] * source_stride;
            t += index[position] * target_stride;
        }
        emit(((s, t), length, rows, (source_pitch, target_pitch)))?;
        let mut dim = ordered.len();
        loop {
            if dim == 0 {
                return Ok(());
            }
            dim -= 1;
            index[dim] += 1;
            if index[dim] < ordered[dim].0 {
                break;
            }
            index[dim] = 0;
        }
    }
}

/// The strided runs covering a box of one side, as [`for_each_run_two_sides`].
pub(super) fn runs_one_side(
    base: u64,
    counts: &[u64],
    strides: &[u64],
    element: u64,
) -> Vec<(u64, u64, u64, u64)> {
    let dims: Vec<(u64, u64, u64)> = counts
        .iter()
        .zip(strides)
        .map(|(count, stride)| (*count, *stride, *stride))
        .collect();
    let mut out = Vec::new();
    let _ = for_each_run_two_sides(
        base,
        base,
        &dims,
        element,
        |((offset, _), length, rows, (pitch, _))| {
            out.push((offset, length, rows, pitch));
            Ok(())
        },
    );
    out
}

/// Merge copies that continue one another into longer runs or more rows.
pub(super) fn merge_copies(mut copies: Vec<Copy>) -> Vec<Copy> {
    // Disjoint target writes make `(target.rank, target.space, target.offset)` unique, so
    // unstable sort produces the exact same canonical order without merge-buffer allocation.
    copies.sort_unstable_by_key(|copy| {
        (
            copy.target.rank,
            copy.target.space,
            copy.source.rank,
            copy.source.space,
            copy.target.offset,
        )
    });
    let mut merged: Vec<Copy> = Vec::with_capacity(copies.len());
    for copy in copies {
        if let Some(last) = merged.last_mut()
            && last.target.rank == copy.target.rank
            && last.target.space == copy.target.space
            && last.source.rank == copy.source.rank
            && last.source.space == copy.source.space
        {
            // One row continuing another into one longer row.
            if last.rows == 1
                && copy.rows == 1
                && copy.target.offset == last.target.offset + last.length
                && copy.source.offset == last.source.offset + last.length
            {
                last.length += copy.length;
                continue;
            }
            // Rows continuing another's at the same pitches, both sides
            // advancing by at least a row.
            if copy.length == last.length
                && copy.source.offset > last.source.offset
                && copy.target.offset > last.target.offset
            {
                let (source_pitch, target_pitch) = if last.rows == 1 {
                    (
                        copy.source.offset - last.source.offset,
                        copy.target.offset - last.target.offset,
                    )
                } else {
                    (last.source_pitch, last.target_pitch)
                };
                let continues = source_pitch >= last.length
                    && target_pitch >= last.length
                    && copy.source.offset == last.source.offset + last.rows * source_pitch
                    && copy.target.offset == last.target.offset + last.rows * target_pitch
                    && (copy.rows == 1
                        || (copy.source_pitch == source_pitch
                            && copy.target_pitch == target_pitch));
                if continues {
                    last.source_pitch = source_pitch;
                    last.target_pitch = target_pitch;
                    last.rows += copy.rows;
                    continue;
                }
            }
        }
        merged.push(copy);
    }
    merged
}

/// Merge fills that continue one another.
pub(super) fn merge_fills(mut fills: Vec<Fill>) -> Vec<Fill> {
    fills.sort_by_key(|fill| (fill.rank, fill.storage, fill.offset));
    let mut merged: Vec<Fill> = Vec::with_capacity(fills.len());
    for fill in fills {
        if let Some(last) = merged.last_mut()
            && last.rank == fill.rank
            && last.storage == fill.storage
            && last.rows == 1
            && fill.rows == 1
            && fill.offset == last.offset + last.length
        {
            last.length += fill.length;
            continue;
        }
        merged.push(fill);
    }
    merged
}
