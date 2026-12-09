//! Overlap indexing, transfer cost matrix evaluation, and Hungarian GPU rank assignment.

use std::collections::HashMap;

use super::super::layout::{Field, Logical};
use super::super::{Costs, Error, Names, Request, Result, Side};
use super::context::{Context, FieldRef};

/// The source fields of each logical tensor ordered along the tensor's first dimension, so that
/// a target field visits only the source fields whose first-dimension indices can meet its own
/// ([`Context::costs`]). A checkpoint that stacks a layer's experts along a tensor's first
/// dimension gives each side one field per expert and rank of that one tensor: visiting every
/// source field of the tensor from every target field would be quadratic in the experts, for
/// every rank and GPU the costs are computed over. A source field the index leaves out shares
/// no element with the target field, so its costs are the same either way.
pub(super) struct Overlaps<'r> {
    by_tensor: HashMap<&'r str, Ordered, Names>,
}

/// One tensor's source fields: those with first-dimension indices, as `(first index, last
/// index, position among the tensor's sources, field)` ordered by first index, the widest
/// `last - first` among them, and the fields that hold no first-dimension index (a scalar),
/// which every target field meets.
struct Ordered {
    fields: Vec<(u64, u64, usize, FieldRef)>,
    widest: u64,
    unordered: Vec<(usize, FieldRef)>,
}

impl<'r> Overlaps<'r> {
    /// The index of the source fields' regions as they are stored.
    pub(super) fn of(context: &Context<'r>) -> Self {
        Self::by(context, |field| &field.logical)
    }

    /// The index of the source fields' regions as `held` states each: as stored, or in the form
    /// a copy reads it in.
    pub(super) fn by(context: &Context<'r>, held: impl Fn(&'r Field) -> &'r Logical) -> Self {
        let by_tensor = context
            .sources
            .iter()
            .map(|(tensor, sources)| {
                let mut ordered = Ordered {
                    fields: Vec::with_capacity(sources.len()),
                    widest: 0,
                    unordered: Vec::new(),
                };
                for (position, source) in sources.iter().enumerate() {
                    match first_indices(held(context.field(Side::Source, *source))) {
                        Some((first, last)) => {
                            ordered.widest = ordered.widest.max(last - first);
                            ordered.fields.push((first, last, position, *source));
                        }
                        None => ordered.unordered.push((position, *source)),
                    }
                }
                ordered
                    .fields
                    .sort_unstable_by_key(|entry| (entry.0, entry.2));
                (*tensor, ordered)
            })
            .collect();
        Self { by_tensor }
    }

    /// The source fields of `field`'s tensor whose first-dimension indices can meet `field`'s,
    /// in the order the request states them, so sums over them add in one order.
    pub(super) fn meeting(&self, field: &Field) -> Vec<FieldRef> {
        self.meeting_indices(&field.tensor, first_indices(&field.logical))
    }

    /// The source fields of `tensor` whose first-dimension indices can meet `indices` (the first
    /// and last index; `None` meets every field), in the order the request states them.
    pub(super) fn meeting_indices(
        &self,
        tensor: &str,
        indices: Option<(u64, u64)>,
    ) -> Vec<FieldRef> {
        let Some(ordered) = self.by_tensor.get(tensor) else {
            return Vec::new();
        };
        let mut met: Vec<(usize, FieldRef)> = ordered.unordered.clone();
        match indices {
            Some((first, last)) => {
                // A source meets `first..=last` only if it begins at or before `last` and ends
                // at or after `first`, so it begins no earlier than `first - widest`.
                let low = ordered
                    .fields
                    .partition_point(|entry| entry.0.saturating_add(ordered.widest) < first);
                let high = ordered.fields.partition_point(|entry| entry.0 <= last);
                met.extend(
                    ordered.fields[low..high.max(low)]
                        .iter()
                        .filter(|entry| entry.1 >= first)
                        .map(|entry| (entry.2, entry.3)),
                );
            }
            None => met.extend(ordered.fields.iter().map(|entry| (entry.2, entry.3))),
        }
        met.sort_unstable_by_key(|entry| entry.0);
        met.into_iter().map(|(_, source)| source).collect()
    }
}

/// The first and last first-dimension indices `logical` holds; `None` for a tensor of no
/// dimension or one holding no index of its first.
fn first_indices(logical: &Logical) -> Option<(u64, u64)> {
    let segments = logical.segments.first()?;
    let first = segments
        .iter()
        .filter(|segment| segment.span.count > 0)
        .map(|segment| segment.span.start)
        .min()?;
    let last = segments
        .iter()
        .filter_map(|segment| segment.span.last())
        .max()?;
    Some((first, last))
}

/// The number of logical elements both parts hold.
pub(super) fn shared_elements(one: &Logical, other: &Logical) -> u64 {
    if one.shape != other.shape {
        return 0;
    }
    one.segments
        .iter()
        .zip(&other.segments)
        .map(|(mine, theirs)| {
            mine.iter()
                .flat_map(|a| theirs.iter().map(move |b| (a, b)))
                .filter_map(|(a, b)| a.span.intersect(&b.span))
                .map(|span| span.count)
                .sum::<u64>()
        })
        .product()
}

/// The GPU assignment (target rank to index of a GPU) of the most bytes the ranks find on their
/// GPUs, and among the assignments of that many, of the least link load: the least sum over the
/// ranks of the busiest link into each one's GPU (`seconds[rank][gpu]`). One Hungarian solve over
/// the lexicographic cost `(−local bytes, link seconds)`: the seconds, in nanoseconds, are
/// weighted below the bytes by more than any assignment's total seconds, so they decide only
/// between assignments of equal local bytes.
///
/// # Errors
///
/// Fails when the costs exceed 128-bit arithmetic, which no request's bytes and seconds reach.
fn assignment(local: &[Vec<u64>], seconds: &[Vec<f64>], gpus: usize) -> Result<Vec<usize>> {
    let nanoseconds: Vec<Vec<i128>> = seconds
        .iter()
        .map(|row| {
            row.iter()
                .map(|seconds| i128::from(saturating_nanoseconds(*seconds)))
                .collect()
        })
        .collect();
    // An upper bound on any assignment's total nanoseconds: every rank's largest.
    let weight = nanoseconds
        .iter()
        .map(|row| row.iter().copied().max().unwrap_or(0))
        .try_fold(1_i128, i128::checked_add);
    let overflow = || Error::Manifest("the GPU assignment's costs exceed 128 bits".into());
    let weight = weight.ok_or_else(overflow)?;
    let mut cost = Vec::with_capacity(local.len());
    for (bytes, nanoseconds) in local.iter().zip(&nanoseconds) {
        let row = bytes
            .iter()
            .zip(nanoseconds)
            .map(|(bytes, nanoseconds)| {
                i128::from(*bytes)
                    .checked_mul(weight)
                    .and_then(|primary| nanoseconds.checked_sub(primary))
            })
            .collect::<Option<Vec<i128>>>()
            .ok_or_else(overflow)?;
        cost.push(row);
    }
    Ok(hungarian(&cost, gpus))
}

/// `seconds` in whole nanoseconds, rounded up, at most `u64::MAX`.
fn saturating_nanoseconds(seconds: f64) -> u64 {
    // A float cast saturates: NaN and negative values become 0, overlarge ones `u64::MAX`.
    (seconds * 1e9).ceil() as u64
}

/// The assignment of ranks (rows of `cost`) to distinct GPUs (its columns) of the least total
/// cost, by the Hungarian method.
fn hungarian(cost: &[Vec<i128>], gpus: usize) -> Vec<usize> {
    let ranks = cost.len();
    let cost = |rank: usize, gpu: usize| -> i128 { cost[rank][gpu] };
    // Potentials and matching with 1-based sentinels (rows: ranks, columns:
    // GPUs).
    let (mut u, mut v) = (vec![0_i128; ranks + 1], vec![0_i128; gpus + 1]);
    let mut matched = vec![0_usize; gpus + 1];
    let mut way = vec![0_usize; gpus + 1];
    for rank in 1..=ranks {
        matched[0] = rank;
        let mut column = 0;
        let mut least = vec![i128::MAX; gpus + 1];
        let mut visited = vec![false; gpus + 1];
        loop {
            visited[column] = true;
            let row = matched[column];
            let mut delta = i128::MAX;
            let mut next = 0;
            for gpu in 1..=gpus {
                if visited[gpu] {
                    continue;
                }
                let reduced = cost(row - 1, gpu - 1) - u[row] - v[gpu];
                if reduced < least[gpu] {
                    least[gpu] = reduced;
                    way[gpu] = column;
                }
                if least[gpu] < delta {
                    delta = least[gpu];
                    next = gpu;
                }
            }
            for gpu in 0..=gpus {
                if visited[gpu] {
                    u[matched[gpu]] += delta;
                    v[gpu] -= delta;
                } else {
                    least[gpu] -= delta;
                }
            }
            column = next;
            if matched[column] == 0 {
                break;
            }
        }
        loop {
            let previous = way[column];
            matched[column] = matched[previous];
            column = previous;
            if column == 0 {
                break;
            }
        }
    }
    let mut assignment = vec![0; ranks];
    for gpu in 1..=gpus {
        if matched[gpu] > 0 {
            assignment[matched[gpu] - 1] = gpu - 1;
        }
    }
    assignment
}

/// What placing each target rank of `request` on each of its GPUs costs ([`Costs`]).
///
/// # Errors
///
/// Fails when the request's layouts are inconsistent ([`Context::new`]).
pub(in crate::manifest) fn costs(request: &Request) -> Result<Costs> {
    let context = Context::new(request)?;
    Ok(context.costs())
}

/// The placement of the least cost ([`Costs`], [`assignment`]): for each target rank, the index
/// of its GPU among the GPUs the costs were computed over.
///
/// # Errors
///
/// Fails when the costs are not one row per rank of one entry per GPU, name fewer GPUs than
/// ranks, or exceed 128-bit arithmetic.
pub(in crate::manifest) fn place(costs: &Costs) -> Result<Vec<usize>> {
    let gpus = costs.local.first().map_or(0, Vec::len);
    let rectangular = costs.local.len() == costs.seconds.len()
        && costs
            .local
            .iter()
            .zip(&costs.seconds)
            .all(|(local, seconds)| local.len() == gpus && seconds.len() == gpus);
    if !rectangular || gpus < costs.local.len() {
        return Err(Error::Manifest(format!(
            "a placement's costs state {} ranks over {gpus} GPUs, not one entry per rank and GPU \
             with a GPU for each rank",
            costs.local.len()
        )));
    }
    assignment(&costs.local, &costs.seconds, gpus)
}
