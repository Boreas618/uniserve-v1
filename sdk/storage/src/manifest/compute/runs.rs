//! N-dimensional strided run enumeration and adjacent copy/fill coalescing.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

use super::super::layout::Logical;
use super::super::region::IndexRange;
use super::super::{Copy, Error, Fill, Result, Space};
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

/// Target-space 2D strided byte extent `(offset, length, rows, pitch)`.
#[derive(Clone, Copy)]
struct TargetRegion {
    offset: u64,
    length: u64,
    rows: u64,
    pitch: u64,
}

impl TargetRegion {
    fn of_copy(copy: &Copy) -> Self {
        Self {
            offset: copy.target.offset,
            length: copy.length,
            rows: copy.rows,
            pitch: copy.target_pitch,
        }
    }

    fn of_fill(fill: &Fill) -> Self {
        Self {
            offset: fill.offset,
            length: fill.length,
            rows: fill.rows,
            pitch: fill.pitch,
        }
    }

    /// Exclusive mathematical end byte in 128-bit arithmetic, matching
    /// `hlse_core::transfer_plan::strided_end`.
    fn end(self) -> u128 {
        u128::from(self.offset)
            + u128::from(self.rows.saturating_sub(1)) * u128::from(self.pitch)
            + u128::from(self.length)
    }

    /// Bounding-box span `end - offset`, saturated to `u64::MAX`.
    fn span(self) -> u64 {
        u64::try_from(self.end() - u128::from(self.offset)).unwrap_or(u64::MAX)
    }
}

/// Returns whether two valid strided target regions are provably disjoint under
/// `hlse_core::transfer_plan::check_plan`'s verified bounding-box and modular column-slice
/// disjointness checks.
///
/// Whenever at least one of two mathematically byte-disjoint regions has `rows == 1`, it either
/// lies outside the other's bounding box or inside a single pitch gap, so this predicate is
/// guaranteed to return `true`. Two `rows > 1` regions whose bounding boxes overlap require a
/// compatible pitch (`a.pitch | b.pitch` or `b.pitch | a.pitch` with disjoint modular columns).
fn plan_pair_disjoint(a: TargetRegion, b: TargetRegion) -> bool {
    if a.length == 0 || a.rows == 0 || b.length == 0 || b.rows == 0 {
        return false;
    }
    if (a.rows > 1 && a.pitch < a.length) || (b.rows > 1 && b.pitch < b.length) {
        return false;
    }
    if a.end() <= u128::from(b.offset) || b.end() <= u128::from(a.offset) {
        return true;
    }
    let mod_disjoint = |p: u64| -> bool {
        if (a.rows > 1 && !a.pitch.is_multiple_of(p)) || (b.rows > 1 && !b.pitch.is_multiple_of(p))
        {
            return false;
        }
        let (first, second) = if a.offset <= b.offset { (a, b) } else { (b, a) };
        let delta = (second.offset - first.offset) % p;
        first.length <= delta && second.length <= p && delta <= p - second.length
    };
    (a.rows > 1 && a.pitch > 0 && mod_disjoint(a.pitch))
        || (b.rows > 1 && b.pitch > 0 && mod_disjoint(b.pitch))
}

/// Spatial index of `rows > 1` writes in one target space, enabling O(log M + k) compatibility
/// queries against overlapping multi-row writes during 2D copy coalescing.
struct MultiRowIndex {
    entries: BTreeMap<(u64, usize), TargetRegion>,
    widest: u64,
}

impl MultiRowIndex {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            widest: 0,
        }
    }

    fn insert(&mut self, id: usize, region: TargetRegion) {
        self.widest = self.widest.max(region.span());
        self.entries.insert((region.offset, id), region);
    }

    fn remove(&mut self, id: usize, offset: u64) {
        self.entries.remove(&(offset, id));
    }

    fn compatible(&self, candidate: TargetRegion, skip_a: usize, skip_b: usize) -> bool {
        if self.entries.is_empty() {
            return true;
        }
        let low = candidate.offset.saturating_sub(self.widest);
        let upper = match u64::try_from(candidate.end()) {
            Ok(end) => Bound::Excluded((end, 0)),
            Err(_) => Bound::Unbounded,
        };
        for (&(_, id), &other) in self.entries.range((Bound::Included((low, 0)), upper)) {
            if id == skip_a || id == skip_b {
                continue;
            }
            if !plan_pair_disjoint(candidate, other) {
                return false;
            }
        }
        true
    }
}

/// Checks whether `copy` continues `last` as a 2D strided run from the same source space,
/// returning `(source_pitch, target_pitch)` when it does.
fn pitched_continuation(last: &Copy, copy: &Copy) -> Option<(u64, u64)> {
    if copy.length != last.length
        || copy.source.offset <= last.source.offset
        || copy.target.offset <= last.target.offset
    {
        return None;
    }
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
        && last
            .rows
            .checked_mul(source_pitch)
            .and_then(|delta| last.source.offset.checked_add(delta))
            == Some(copy.source.offset)
        && last
            .rows
            .checked_mul(target_pitch)
            .and_then(|delta| last.target.offset.checked_add(delta))
            == Some(copy.target.offset)
        && (copy.rows == 1
            || (copy.source_pitch == source_pitch && copy.target_pitch == target_pitch));
    continues.then_some((source_pitch, target_pitch))
}

/// Coalesces copies belonging to a single `(target.rank, target.space)` while preserving
/// verifier-provable 2D disjointness against all sibling copies and multi-row fills in that space.
fn merge_space_copies(space_copies: &[Copy], space_fills: &[TargetRegion], out: &mut Vec<Copy>) {
    // Stage 1: unconditional contiguous 1D merging (`rows == 1`, zero gap on both sides).
    let mut stage1: Vec<Copy> = Vec::with_capacity(space_copies.len());
    for &copy in space_copies {
        if let Some(last) = stage1.last_mut()
            && last.source.rank == copy.source.rank
            && last.source.space == copy.source.space
            && last.rows == 1
            && copy.rows == 1
            && copy.target.offset == last.target.offset + last.length
            && copy.source.offset == last.source.offset + last.length
        {
            last.length += copy.length;
            continue;
        }
        stage1.push(copy);
    }

    let mut multi_rows = MultiRowIndex::new();
    for (id, copy) in stage1.iter().enumerate() {
        if copy.rows > 1 {
            multi_rows.insert(id, TargetRegion::of_copy(copy));
        }
    }
    let fill_base = stage1.len();
    for (offset, &fill) in space_fills.iter().enumerate() {
        multi_rows.insert(fill_base + offset, fill);
    }

    // Stage 2: target-contiguous (`target_pitch == length`), source-strided 2D merging.
    // Prioritizing zero-target-gap merges avoids letting an unrelated cross-gap merge straddle a
    // contiguous target run with an incompatible pitch (e.g., overlapping source layouts retained
    // in different storages on the same GPU).
    let mut stage2: Vec<(usize, Copy)> = Vec::with_capacity(stage1.len());
    for (copy_id, copy) in stage1.into_iter().enumerate() {
        if let Some(&mut (last_id, ref mut last)) = stage2.last_mut()
            && last.source.rank == copy.source.rank
            && last.source.space == copy.source.space
            && let Some((source_pitch, target_pitch)) = pitched_continuation(last, &copy)
            && target_pitch == last.length
        {
            let candidate = TargetRegion {
                offset: last.target.offset,
                length: last.length,
                rows: last.rows + copy.rows,
                pitch: target_pitch,
            };
            if multi_rows.compatible(candidate, last_id, copy_id) {
                if copy.rows > 1 {
                    multi_rows.remove(copy_id, copy.target.offset);
                }
                last.source_pitch = source_pitch;
                last.target_pitch = target_pitch;
                last.rows += copy.rows;
                multi_rows.insert(last_id, candidate);
                continue;
            }
        }
        stage2.push((copy_id, copy));
    }

    // Stage 3: target-strided (`target_pitch > length`) 2D merging, accepted only when the
    // widened bounding box stays verifier-compatible with every other multi-row write in this
    // target space.
    let mut stage3: Vec<(usize, Copy)> = Vec::with_capacity(stage2.len());
    for (copy_id, copy) in stage2 {
        if let Some(&mut (last_id, ref mut last)) = stage3.last_mut()
            && last.source.rank == copy.source.rank
            && last.source.space == copy.source.space
            && let Some((source_pitch, target_pitch)) = pitched_continuation(last, &copy)
        {
            let candidate = TargetRegion {
                offset: last.target.offset,
                length: last.length,
                rows: last.rows + copy.rows,
                pitch: target_pitch,
            };
            if multi_rows.compatible(candidate, last_id, copy_id) {
                if copy.rows > 1 {
                    multi_rows.remove(copy_id, copy.target.offset);
                }
                last.source_pitch = source_pitch;
                last.target_pitch = target_pitch;
                last.rows += copy.rows;
                multi_rows.insert(last_id, candidate);
                continue;
            }
        }
        stage3.push((copy_id, copy));
    }

    // Stage 4: resolve any pre-existing incompatible multi-row pair emitted directly by
    // `for_each_region_run` (or conflicting with a multi-row fill) by decomposing the side with
    // fewer rows into its exact `rows == 1` copies. Decomposing never changes the set of written
    // bytes, so any genuine byte overlap is still caught by `check_plan`.
    if multi_rows.entries.len() < 2 {
        out.extend(stage3.into_iter().map(|(_, copy)| copy));
        return;
    }

    let mut writes: Vec<(TargetRegion, Option<usize>)> =
        Vec::with_capacity(multi_rows.entries.len());
    for (pos, (_, copy)) in stage3.iter().enumerate() {
        if copy.rows > 1 {
            writes.push((TargetRegion::of_copy(copy), Some(pos)));
        }
    }
    for &fill in space_fills {
        writes.push((fill, None));
    }
    writes.sort_unstable_by_key(|(region, copy_pos)| (region.offset, *copy_pos));

    let mut decomposed = vec![false; stage3.len()];
    let mut active: Vec<(TargetRegion, u128, Option<usize>)> = Vec::new();
    let mut next_active: Vec<(TargetRegion, u128, Option<usize>)> = Vec::new();
    for (region, copy_pos) in writes {
        let start = u128::from(region.offset);
        let end = region.end();
        next_active.clear();
        let mut current_decomposed = false;
        for (a_reg, a_end, a_pos) in active.drain(..) {
            if a_end <= start {
                continue;
            }
            if current_decomposed || plan_pair_disjoint(a_reg, region) {
                next_active.push((a_reg, a_end, a_pos));
                continue;
            }
            let decompose_current = match (a_pos, copy_pos) {
                (None, Some(_)) => true,
                (Some(_), None) => false,
                (Some(_), Some(_)) => region.rows <= a_reg.rows,
                (None, None) => false,
            };
            if decompose_current {
                if let Some(pos) = copy_pos {
                    decomposed[pos] = true;
                }
                current_decomposed = true;
                next_active.push((a_reg, a_end, a_pos));
            } else if let Some(pos) = a_pos {
                decomposed[pos] = true;
            } else {
                next_active.push((a_reg, a_end, a_pos));
            }
        }
        if !current_decomposed {
            next_active.push((region, end, copy_pos));
        }
        std::mem::swap(&mut active, &mut next_active);
    }

    for (pos, (_, copy)) in stage3.into_iter().enumerate() {
        if decomposed[pos] {
            for row in 0..copy.rows {
                out.push(Copy {
                    source: super::super::Endpoint {
                        offset: copy.source.offset + row * copy.source_pitch,
                        ..copy.source
                    },
                    target: super::super::Endpoint {
                        offset: copy.target.offset + row * copy.target_pitch,
                        ..copy.target
                    },
                    length: copy.length,
                    rows: 1,
                    source_pitch: 0,
                    target_pitch: 0,
                });
            }
        } else {
            out.push(copy);
        }
    }
}

/// Merge copies that continue one another into longer runs or more rows while keeping every
/// target space's 2D strided writes provably disjoint under `hlse_core::transfer_plan::check_plan`.
pub(super) fn merge_copies(mut copies: Vec<Copy>, fills: &[Fill]) -> Vec<Copy> {
    if copies.is_empty() {
        return copies;
    }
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

    let mut multi_row_fills: HashMap<(u32, Space), Vec<TargetRegion>> = HashMap::new();
    for fill in fills {
        if fill.rows > 1 {
            multi_row_fills
                .entry((
                    fill.rank,
                    Space::Storage {
                        storage: fill.storage,
                    },
                ))
                .or_default()
                .push(TargetRegion::of_fill(fill));
        }
    }

    let mut merged: Vec<Copy> = Vec::with_capacity(copies.len());
    let mut start = 0;
    while start < copies.len() {
        let key = (copies[start].target.rank, copies[start].target.space);
        let mut end = start + 1;
        while end < copies.len()
            && copies[end].target.rank == key.0
            && copies[end].target.space == key.1
        {
            end += 1;
        }
        let space_fills = multi_row_fills.get(&key).map_or(&[][..], Vec::as_slice);
        merge_space_copies(&copies[start..end], space_fills, &mut merged);
        start = end;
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
