//! The weights of a rank's copy manifest that a conversion between layouts gives: an encoded
//! weight whose partition cuts through its matrices (an expert stack of another tensor degree),
//! or a weight whose element type differs from its sources' (BF16 values widened to F32, or read
//! as BF16 from such a weight), which no byte copy writes, derived on the rank's GPU from the
//! encoded copies of its sources (`docs/architecture.md`, Copy manifests).
//!
//! The manifest states such a weight in canonical form: each source group it reads converts to
//! its canonical form (`encodes`), copies move canonical regions into the target group's
//! canonical form (`copies` into a staging space), and the target group converts to its encoding
//! (`decodes`); other regions of the weight are copied as stored or padded. The rank runs all of
//! it on its own GPU, so no source process computes anything:
//!
//! 1. Staging: the Storage Server derives one read-only record on the rank's GPU holding the
//!    stored bytes of every source range the weight reads ([`Converted::reads`]), copies of
//!    retained tensors as any derivation's are.
//! 2. One gather of runs writes the weight from the staging ([`Converted::runs`]): each run of
//!    the weight composed through the source's canonical form, the manifest's copies and the
//!    target's encoding into the one run of the staging it holds, or zeros where the weight
//!    pads. The composition is computed here, on the host, at the finest run every form and
//!    copy of the weight divides.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use storage::Location;
use storage::manifest::{
    ConversionField, Copy as ManifestCopy, Encoding, Field, Fill, Manifest, Request, Side, Space,
    Staging, Storage as ManifestStorage,
};
use storage::protocol::Region;

use crate::storage::manifest::WIDENED;

/// How the planned weights read the bytes of one staging: a run of the staging's bytes.
type Position = u64;

/// One source range a staging holds: `bytes` bytes from byte `offset` of the retained tensor
/// `source`, at byte `at` of the staging.
pub(super) struct Read {
    pub(super) source: Region,
    pub(super) offset: u64,
    pub(super) at: u64,
    pub(super) bytes: u64,
}

/// One contiguous range of output matrices within a [`Converted`] weight that share an identical
/// single-matrix [`weights::Runs`] gather table, stepping by `runs.input` bytes in staging per matrix.
pub(super) struct PeriodicSlice {
    /// Byte offset inside the target weight where this slice's first output matrix begins.
    pub(super) output_offset: u64,
    /// 16-byte-aligned byte offset inside the weight's staging where matrix 0 of this slice reads.
    pub(super) staging_offset: u64,
    /// Number of consecutive output matrices covered by this slice (`>= 1`).
    pub(super) matrices: u64,
    /// The gather that writes one matrix of this slice from `staging + staging_offset`, repeated
    /// `matrices` times stepping `runs.input` bytes per matrix.
    pub(super) runs: Arc<weights::Runs>,
}

/// One converted weight: the source ranges its staging copies and the gather slices that write it.
pub(super) struct Converted {
    /// The weight's position among the manifest's target storages.
    pub(super) storage: u32,
    /// The copies that fill the staging.
    pub(super) reads: Vec<Read>,
    /// The bytes of the staging.
    pub(super) staging: u64,
    /// Disjoint contiguous output slices covering `[0..target_bytes)`; unsplit periodic stacks
    /// emit 1 slice (`matrices = M`), multi-GPU apportioned stacks emit 1 slice per contiguous
    /// source assignment sharing one memoized `Arc<weights::Runs>`, and irregular weights emit 1
    /// whole-weight slice (`matrices = 1`).
    pub(super) slices: Vec<PeriodicSlice>,
}

/// One copy operation of matrix 0 of a periodic stacked conversion, used both to verify
/// periodicity across all matrices and as a memoization key across identical layers.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatrixCopyKey {
    base: i64,
    src_form: usize,
    src_offset: u64,
    src_pitch: u64,
    tgt_offset: u64,
    tgt_pitch: u64,
    length: u64,
    rows: u64,
}

/// Cache key for periodic single-matrix [`weights::Runs`] shared across layers with identical shapes
/// and staging layouts. Valid for the lifetime of one [`plan`] call where [`FormCache`] keeps
/// every referenced `Arc<Form>` alive at a stable address.
#[derive(PartialEq, Eq, Hash)]
struct RunsCacheKey {
    target_form: usize,
    run: u64,
    input_stride: u64,
    ops: Vec<MatrixCopyKey>,
}

type RunsCache = HashMap<RunsCacheKey, Arc<weights::Runs>>;

/// An encoded group's conversion between its stored and its canonical bytes: matrix by matrix,
/// at the runs of its layout.
struct Form {
    /// Each canonical run's held run (`weights::canonical_runs`) and each held run's canonical run or
    /// [`weights::Runs::ZERO`] (`weights::arrange_runs`), of one matrix.
    held_of: Vec<u32>,
    canonical_of: Vec<u32>,
    /// The bytes of a run, of one canonical and of one held matrix.
    run: u64,
    canonical: u64,
    held: u64,
}

/// Memoized per-matrix conversion tables keyed by `(layout, rows, cols, element)`: stacked
/// expert weights repeat the same matrix geometry across hundreds of experts and dozens of layers.
type FormCache = HashMap<(weights::Layout, usize, usize, usize), Option<Arc<Form>>>;

impl Form {
    /// The form of the encoded field `field`; `None` for an affine field or an encoding this
    /// process does not name.
    fn of(field: &Field, cache: &mut FormCache) -> Option<Arc<Self>> {
        let Encoding::Encoded {
            name,
            canonical: Some(canonical),
            ..
        } = &field.encoding
        else {
            return None;
        };
        if name == WIDENED {
            static WIDENED_FORM: std::sync::LazyLock<Arc<Form>> =
                std::sync::LazyLock::new(|| Arc::new(Form::widened()));
            return Some(Arc::clone(&WIDENED_FORM));
        }
        let layout: weights::Layout = name.parse().ok()?;
        let dims: Vec<usize> = canonical
            .parameters
            .get("shape")?
            .as_array()?
            .iter()
            .map(|extent| extent.as_u64().map(|extent| extent as usize))
            .collect::<Option<_>>()?;
        let &[.., rows, cols] = dims.as_slice() else {
            return None;
        };
        let element = usize::try_from(field.element).ok()?;
        cache
            .entry((layout, rows, cols, element))
            .or_insert_with(|| {
                let canonical_runs = weights::canonical_runs(rows, cols, element, layout).ok()?;
                let arrange_runs = weights::arrange_runs(rows, cols, element, layout).ok()?;
                Some(Arc::new(Self {
                    run: canonical_runs.run as u64,
                    canonical: (rows * cols * element) as u64,
                    held: arrange_runs.output() as u64,
                    held_of: canonical_runs.index,
                    canonical_of: arrange_runs.index,
                }))
            })
            .clone()
    }

    /// The form of BF16 values widened to F32 ([`WIDENED`]), one element a matrix of one run of
    /// two bytes: the canonical BF16 value is the held F32 element's upper (second) run, and its
    /// lower run is zeros.
    fn widened() -> Self {
        Self {
            held_of: vec![1],
            canonical_of: vec![weights::Runs::ZERO, 0],
            run: 2,
            canonical: 2,
            held: 4,
        }
    }

    /// The held byte of canonical byte `byte` of the group.
    fn held(&self, byte: u64) -> Option<u64> {
        let (matrix, within) = (byte / self.canonical, byte % self.canonical);
        let run = *self.held_of.get((within / self.run) as usize)?;
        (run != weights::Runs::ZERO)
            .then(|| matrix * self.held + u64::from(run) * self.run + within % self.run)
    }

    /// The canonical byte of held byte `byte` of the group, `None` where the layout pads.
    fn canonical(&self, byte: u64) -> Option<u64> {
        let (matrix, within) = (byte / self.held, byte % self.held);
        let run = *self.canonical_of.get((within / self.run) as usize)?;
        (run != weights::Runs::ZERO)
            .then(|| matrix * self.canonical + u64::from(run) * self.run + within % self.run)
    }
}

/// One encoded group a conversion reads or writes: the storage holding it, its stored bytes'
/// first byte and length there, and its form.
struct Group {
    rank: u32,
    storage: u32,
    start: u64,
    length: u64,
    form: Arc<Form>,
}

/// The group the fields `fields` of `staging` form on `storages`.
///
/// Every field of a group shares the group's stored byte range (`offset..offset + length`) and
/// encoding form; looking up `fields.first()` by its exact `(storage, field)` index avoids
/// aliasing when multiple encoded groups in one storage share a logical tensor name (such as a
/// stacked 3D expert tensor).
fn group(
    staging: &Staging,
    storages: &[ManifestStorage],
    fields: &[ConversionField],
    forms: &mut FormCache,
) -> Option<Group> {
    let first = fields.first()?;
    let field = storages
        .get(first.storage as usize)?
        .layout
        .fields
        .get(first.field as usize)?;
    match &field.encoding {
        Encoding::Encoded { group, .. } if *group == staging.group => {}
        _ => return None,
    }
    let bytes = field.bytes();
    Some(Group {
        rank: staging.rank,
        storage: first.storage,
        start: bytes.start,
        length: bytes.end - bytes.start,
        form: Form::of(field, forms)?,
    })
}

/// The weights of target rank `rank` of `plan` (computed for `request`, each target rank on its
/// GPU) that a conversion between layouts gives whole, each with its staging and its gather:
/// those of the rank's target storages `wanted` whose every byte a copy, a conversion or padding
/// writes.
pub(super) fn plan(
    request: &Request,
    plan: &Manifest,
    rank: u32,
    wanted: &[u32],
) -> Vec<Converted> {
    let source_storages = |rank: u32| source_storages(request, rank);
    let target_storages = request
        .target
        .ranks
        .get(rank as usize)
        .map(|rank| rank.storages.as_slice())
        .unwrap_or_default();

    // The source groups each source staging converts from, and the target group each target
    // staging converts into, sharing `Form` tables across repeated matrix geometries.
    let mut forms = FormCache::new();
    let mut sources: HashMap<u32, Group> = HashMap::with_capacity(plan.encodes.len());
    for encode in &plan.encodes {
        let Some(staging) = plan.stagings.get(encode.staging as usize) else {
            continue;
        };
        if staging.side == Side::Source
            && let Some(group) = group(
                staging,
                source_storages(staging.rank),
                &encode.fields,
                &mut forms,
            )
        {
            sources.insert(encode.staging, group);
        }
    }
    let mut targets_by_storage: HashMap<u32, Vec<(u32, Group)>> = HashMap::new();
    let mut staging_storage: HashMap<u32, u32> = HashMap::with_capacity(plan.decodes.len());
    for decode in &plan.decodes {
        let Some(staging) = plan.stagings.get(decode.staging as usize) else {
            continue;
        };
        if staging.side == Side::Target
            && staging.rank == rank
            && let Some(group) = group(staging, target_storages, &decode.fields, &mut forms)
        {
            staging_storage.insert(decode.staging, group.storage);
            targets_by_storage
                .entry(group.storage)
                .or_default()
                .push((decode.staging, group));
        }
    }

    // Partition target copies and fills by destination storage once so large stacked expert
    // manifests plan in linear time.
    let mut copies_by_storage: HashMap<u32, Vec<&ManifestCopy>> = HashMap::new();
    for copy in &plan.copies {
        if copy.target.rank != rank {
            continue;
        }
        let destination = match copy.target.space {
            Space::Storage { storage } => Some(storage),
            Space::Staging { staging } => staging_storage.get(&staging).copied(),
        };
        if let Some(storage) = destination {
            copies_by_storage.entry(storage).or_default().push(copy);
        }
    }
    let mut fills_by_storage: HashMap<u32, Vec<&Fill>> = HashMap::new();
    for fill in &plan.fills {
        if fill.rank == rank {
            fills_by_storage.entry(fill.storage).or_default().push(fill);
        }
    }

    let mut runs_cache = RunsCache::new();
    wanted
        .iter()
        .filter_map(|&storage| {
            let target = target_storages.get(storage as usize)?;
            let stagings = targets_by_storage
                .get(&storage)
                .map_or(&[][..], Vec::as_slice);
            let copies = copies_by_storage
                .get(&storage)
                .map_or(&[][..], Vec::as_slice);
            let fills = fills_by_storage
                .get(&storage)
                .map_or(&[][..], Vec::as_slice);
            weight(
                request,
                &sources,
                stagings,
                copies,
                fills,
                (storage, target),
                &mut runs_cache,
            )
        })
        .collect()
}

/// The storages of source rank `rank` of `request`.
fn source_storages(request: &Request, rank: u32) -> &[ManifestStorage] {
    request
        .source
        .ranks
        .get(rank as usize)
        .map(|rank| rank.storages.as_slice())
        .unwrap_or_default()
}

/// The conversion of target storage `storage` (`target`), or `None` when some byte of it no copy,
/// conversion or padding writes, or its sources are not retained device tensors of this host or a
/// peer host.
fn weight(
    request: &Request,
    sources: &HashMap<u32, Group>,
    stagings: &[(u32, Group)],
    copies: &[&ManifestCopy],
    fills: &[&Fill],
    (storage, target): (u32, &ManifestStorage),
    runs_cache: &mut RunsCache,
) -> Option<Converted> {
    let length = target.layout.bytes;

    // The source ranges the weight reads, each source storage's as one covering range.
    let mut ranges: BTreeMap<(u32, u32), (u64, u64)> = BTreeMap::new();
    let mut cover = |key: (u32, u32), (start, end): (u64, u64)| {
        let range = ranges.entry(key).or_insert((start, end));
        *range = (range.0.min(start), range.1.max(end));
    };
    for copy in copies {
        match copy.source.space {
            Space::Staging { staging } => {
                let group = sources.get(&staging)?;
                cover(
                    (group.rank, group.storage),
                    (group.start, group.start + group.length),
                );
            }
            Space::Storage { storage: read } => {
                let last = copy.source.offset + (copy.rows - 1) * copy.source_pitch;
                cover(
                    (copy.source.rank, read),
                    (copy.source.offset, last + copy.length),
                );
            }
        }
    }

    // The staging: each range at an offset aligned for the gather's widest unit.
    let mut placed: BTreeMap<(u32, u32), (u64, u64)> = BTreeMap::new();
    let mut staging = 0;
    let mut reads = Vec::with_capacity(ranges.len());
    for (&(rank, read), &(start, end)) in &ranges {
        // A weight is one chunk, bound where its rank's GPU retains it.
        let source_rank = request.source.ranks.get(rank as usize)?;
        let chunk = source_rank.storages.get(read as usize)?.chunks.first()?;
        let source = chunk.binding.region(chunk.key, source_rank.gpu).ok()?;
        let is_device = match &source {
            Region::Tensor {
                at: Some(Location::Device { .. }),
                ..
            } => true,
            Region::Remote { region, .. } => matches!(
                region.as_ref(),
                Region::Tensor {
                    at: Some(Location::Device { .. }),
                    ..
                }
            ),
            _ => false,
        };
        if !is_device {
            return None;
        }
        // Align `staging` so `staging - start` is 128-byte aligned: every complete matrix after
        // a split keeps its natural alignment in staging (preserving wide gather runs and matching
        // source/destination copy alignment).
        let want_mod = start % 128;
        let cur_mod = staging % 128;
        staging += (want_mod + 128 - cur_mod) % 128;
        placed.insert((rank, read), (start, staging));
        reads.push(Read {
            source,
            offset: chunk.storage_offset + start - chunk.offset,
            at: staging,
            bytes: end - start,
        });
        staging += end - start;
    }

    // Fast path for stacked multi-matrix weights (e.g. 256 MoE experts): partition output
    // matrices into maximal contiguous periodic slices (1 slice for unsplit stacks, 2+ slices
    // when source apportionment splits experts across GPUs) so every slice shares the memoized
    // single-matrix `weights::Runs` index instead of expanding tens of millions of runs.
    if let Some(slices) = try_periodic_slices(
        sources, stagings, copies, fills, length, staging, &placed, runs_cache,
    ) {
        return Some(Converted {
            storage,
            reads,
            staging,
            slices,
        });
    }

    // General fallback: compute one whole-weight gather (`matrices = 1`).
    let runs = unfactored_runs(
        sources, stagings, copies, fills, length, staging, &ranges, &placed,
    )?;
    Some(Converted {
        storage,
        reads,
        staging,
        slices: vec![PeriodicSlice {
            output_offset: 0,
            staging_offset: 0,
            matrices: 1,
            runs: Arc::new(runs),
        }],
    })
}

/// Resolves one manifest copy's staging base offset, optional source [`Form`], and canonical
/// geometry into a comparable [`MatrixCopyKey`] plus borrowed [`Form`].
fn resolve_matrix_copy<'a>(
    copy: &ManifestCopy,
    sources: &'a HashMap<u32, Group>,
    placed: &BTreeMap<(u32, u32), (u64, u64)>,
) -> Option<(MatrixCopyKey, Option<&'a Form>)> {
    let (base, src_form, src_offset) = match copy.source.space {
        Space::Staging { staging } => {
            let group = sources.get(&staging)?;
            let &(start, at) = placed.get(&(group.rank, group.storage))?;
            // Signed because a right-half TP slice or mid-matrix split can have `start > group.start`
            // with `at == 0`; `base + form.held(...)` is always non-negative for every copied run.
            let base = i64::try_from(at)
                .ok()?
                .checked_add(i64::try_from(group.start).ok()?)?
                .checked_sub(i64::try_from(start).ok()?)?;
            (base, Some(group.form.as_ref()), copy.source.offset)
        }
        Space::Storage { storage: read } => {
            let &(start, at) = placed.get(&(copy.source.rank, read))?;
            let base = i64::try_from(at)
                .ok()?
                .checked_add(i64::try_from(copy.source.offset).ok()?)?
                .checked_sub(i64::try_from(start).ok()?)?;
            (base, None, 0)
        }
    };
    let src_form_ptr = src_form.map_or(0, |form| std::ptr::from_ref(form) as usize);
    Some((
        MatrixCopyKey {
            base,
            src_form: src_form_ptr,
            src_offset,
            src_pitch: copy.source_pitch,
            tgt_offset: copy.target.offset,
            tgt_pitch: copy.target_pitch,
            length: copy.length,
            rows: copy.rows,
        },
        src_form,
    ))
}

/// Factors a stacked multi-matrix conversion into maximal contiguous [`PeriodicSlice`]s, each
/// reusing a memoized single-matrix [`weights::Runs`] repeated `matrices` times (`gather_runs.cu`
/// addresses `source + staging_offset + matrix * input + index[run] * run_bytes`).
///
/// Normalizing each slice's staging bases relative to its 16-byte-aligned `staging_offset` lets
/// multi-GPU apportioned expert stacks (e.g. experts `0..k` from GPU A and `k..M` from GPU B)
/// share the exact same single-matrix `Arc<weights::Runs>` across both slices and across layers.
#[allow(clippy::too_many_arguments)]
fn try_periodic_slices(
    sources: &HashMap<u32, Group>,
    stagings: &[(u32, Group)],
    copies: &[&ManifestCopy],
    fills: &[&Fill],
    length: u64,
    staging_bytes: u64,
    placed: &BTreeMap<(u32, u32), (u64, u64)>,
    runs_cache: &mut RunsCache,
) -> Option<Vec<PeriodicSlice>> {
    /// Maximum periodic slices allowed per stacked weight before falling back to one unfactored
    /// gather launch, bounding per-weight kernel launches while covering multi-GPU splits.
    const MAX_SLICES: usize = 32;

    if !fills.is_empty() || stagings.len() < 2 || copies.is_empty() {
        return None;
    }
    let mut ordered: Vec<(u32, &Group)> = stagings.iter().map(|(id, group)| (*id, group)).collect();
    ordered.sort_unstable_by_key(|(_, group)| group.start);

    let matrix_count = ordered.len();
    let first_form = &ordered[0].1.form;
    let matrix_bytes = first_form.held;
    if matrix_bytes == 0 || (matrix_count as u64).checked_mul(matrix_bytes) != Some(length) {
        return None;
    }
    let mut staging_to_matrix: HashMap<u32, usize> = HashMap::with_capacity(matrix_count);
    for (matrix, &(id, group)) in ordered.iter().enumerate() {
        if group.start != matrix as u64 * matrix_bytes
            || group.length != matrix_bytes
            || !Arc::ptr_eq(&group.form, first_form)
        {
            return None;
        }
        staging_to_matrix.insert(id, matrix);
    }

    let mut per_matrix: Vec<Vec<&ManifestCopy>> = vec![Vec::new(); matrix_count];
    for &copy in copies {
        let Space::Staging { staging } = copy.target.space else {
            return None;
        };
        let &matrix = staging_to_matrix.get(&staging)?;
        per_matrix[matrix].push(copy);
    }
    if per_matrix.iter().any(Vec::is_empty) {
        return None;
    }
    for list in &mut per_matrix {
        list.sort_unstable_by_key(|copy| {
            (
                copy.target.offset,
                copy.target_pitch,
                copy.rows,
                copy.length,
            )
        });
    }

    let mut resolved_ops: Vec<Vec<MatrixCopyKey>> = Vec::with_capacity(matrix_count);
    let mut resolved_forms: Vec<Vec<Option<&Form>>> = Vec::with_capacity(matrix_count);
    for list in &per_matrix {
        let mut ops = Vec::with_capacity(list.len());
        let mut forms = Vec::with_capacity(list.len());
        for &copy in list {
            let (key, form) = resolve_matrix_copy(copy, sources, placed)?;
            ops.push(key);
            forms.push(form);
        }
        resolved_ops.push(ops);
        resolved_forms.push(forms);
    }

    let same_shape = |a: &MatrixCopyKey, b: &MatrixCopyKey| {
        a.src_form == b.src_form
            && a.src_offset == b.src_offset
            && a.src_pitch == b.src_pitch
            && a.tgt_offset == b.tgt_offset
            && a.tgt_pitch == b.tgt_pitch
            && a.length == b.length
            && a.rows == b.rows
    };

    let mut slices = Vec::new();
    let mut start = 0_usize;
    while start < matrix_count {
        if slices.len() >= MAX_SLICES {
            return None;
        }
        let base_ops = &resolved_ops[start];
        let base_forms = &resolved_forms[start];

        // Find the longest contiguous run `[start..end)` stepping by a constant non-negative
        // staging stride across every copy of the matrix.
        let mut end = start + 1;
        let mut input_stride = 0_u64;
        if end < matrix_count && resolved_ops[end].len() == base_ops.len() {
            let next_ops = &resolved_ops[end];
            if let Some(stride_i64) = next_ops[0].base.checked_sub(base_ops[0].base)
                && let Ok(stride) = u64::try_from(stride_i64)
                && base_ops.iter().zip(next_ops).all(|(a, b)| {
                    same_shape(a, b) && a.base.checked_add(stride_i64) == Some(b.base)
                })
            {
                input_stride = stride;
                end += 1;
                while end < matrix_count && resolved_ops[end].len() == base_ops.len() {
                    let Some(delta) = i64::try_from(end - start)
                        .ok()
                        .and_then(|step| step.checked_mul(stride_i64))
                    else {
                        break;
                    };
                    let cand_ops = &resolved_ops[end];
                    if base_ops
                        .iter()
                        .zip(cand_ops)
                        .all(|(a, b)| same_shape(a, b) && a.base.checked_add(delta) == Some(b.base))
                    {
                        end += 1;
                    } else {
                        break;
                    }
                }
            }
        }

        let slice_matrices = (end - start) as u64;
        // Anchor the slice's staging base on a 16-byte boundary so `Converter::convert` keeps
        // 16-byte `u128` vectorization while normalizing offsets across identical source slices.
        // Clamp to 0 when `min_base < 0` (right-half slice / mid-matrix split where `start > group.start`).
        let min_base = base_ops.iter().map(|op| op.base).min()?;
        let staging_offset = if min_base > 0 {
            (min_base as u64) & !15_u64
        } else {
            0
        };
        let norm_ops: Vec<MatrixCopyKey> = base_ops
            .iter()
            .map(|op| MatrixCopyKey {
                base: op.base - staging_offset as i64,
                ..*op
            })
            .collect();

        // Finest run dividing this slice's forms, copy geometry, and normalized staging offsets.
        let mut run = 0_u64;
        let mut divide = |value: u64| run = gcd(run, value);
        for value in [first_form.run, first_form.held, first_form.canonical] {
            divide(value);
        }
        for (op, form) in norm_ops.iter().zip(base_forms) {
            for value in [
                op.base.unsigned_abs(),
                op.src_offset,
                op.src_pitch,
                op.tgt_offset,
                op.tgt_pitch,
                op.length,
            ] {
                divide(value);
            }
            if let Some(form) = form {
                for value in [form.run, form.held, form.canonical] {
                    divide(value);
                }
            }
        }
        if run == 0 {
            return None;
        }

        let cache_key = RunsCacheKey {
            target_form: Arc::as_ptr(first_form) as usize,
            run,
            input_stride,
            ops: norm_ops.clone(),
        };
        let runs = if let Some(cached) = runs_cache.get(&cache_key) {
            let max_end = cached
                .index
                .iter()
                .filter(|&&slot| slot != weights::Runs::ZERO)
                .copied()
                .max()
                .map_or(0, |slot| (u64::from(slot) + 1) * run);
            if max_end > 0 {
                let last_end = staging_offset
                    .checked_add((slice_matrices - 1).checked_mul(input_stride)?)?
                    .checked_add(max_end)?;
                if last_end > staging_bytes {
                    return None;
                }
            }
            Arc::clone(cached)
        } else {
            let mut canonical: Vec<Option<Position>> =
                vec![None; (first_form.canonical / run) as usize];
            let mut max_pos = 0_u64;
            let mut has_pos = false;
            for (op, form) in norm_ops.iter().zip(base_forms) {
                for row in 0..op.rows {
                    let (from, into) = (
                        op.src_offset + row * op.src_pitch,
                        op.tgt_offset + row * op.tgt_pitch,
                    );
                    for done in (0..op.length).step_by(run as usize) {
                        let held_offset = match form {
                            Some(form) => form.held(from + done)?,
                            None => from + done,
                        };
                        let position =
                            u64::try_from(op.base.checked_add(i64::try_from(held_offset).ok()?)?)
                                .ok()?;
                        if !position.is_multiple_of(run) {
                            return None;
                        }
                        max_pos = max_pos.max(position);
                        has_pos = true;
                        *canonical.get_mut(((into + done) / run) as usize)? = Some(position);
                    }
                }
            }
            if has_pos {
                let last_end = staging_offset
                    .checked_add((slice_matrices - 1).checked_mul(input_stride)?)?
                    .checked_add(max_pos)?
                    .checked_add(run)?;
                if last_end > staging_bytes {
                    return None;
                }
            }

            let mut written: Vec<Option<u32>> = vec![None; (matrix_bytes / run) as usize];
            for held in (0..matrix_bytes).step_by(run as usize) {
                let position = match first_form.canonical(held) {
                    None => weights::Runs::ZERO,
                    Some(byte) => {
                        let pos = (*canonical.get((byte / run) as usize)?)?;
                        let index = u32::try_from(pos / run).ok()?;
                        if index == weights::Runs::ZERO {
                            return None;
                        }
                        index
                    }
                };
                *written.get_mut((held / run) as usize)? = Some(position);
            }
            let index: Vec<u32> = written.into_iter().collect::<Option<_>>()?;
            let built = Arc::new(weights::Runs {
                run: usize::try_from(run).ok()?,
                input: usize::try_from(input_stride).ok()?,
                index,
            });
            runs_cache.insert(cache_key, Arc::clone(&built));
            built
        };

        slices.push(PeriodicSlice {
            output_offset: start as u64 * matrix_bytes,
            staging_offset,
            matrices: slice_matrices,
            runs,
        });
        start = end;
    }

    Some(slices)
}

/// General whole-weight gather (`matrices = 1`), covering irregular layouts, widened 1D tensors,
/// padding fills, and non-periodic splits.
#[allow(clippy::too_many_arguments)]
fn unfactored_runs(
    sources: &HashMap<u32, Group>,
    stagings: &[(u32, Group)],
    copies: &[&ManifestCopy],
    fills: &[&Fill],
    length: u64,
    staging: u64,
    ranges: &BTreeMap<(u32, u32), (u64, u64)>,
    placed: &BTreeMap<(u32, u32), (u64, u64)>,
) -> Option<weights::Runs> {
    // The finest run: every form's run, every copy's offsets, lengths and pitches, and every
    // range and group bound divides it.
    let mut run = 0_u64;
    let mut divide = |value: u64| run = gcd(run, value);
    for (_, group) in stagings {
        for value in [group.form.run, group.start, group.length] {
            divide(value);
        }
    }
    for copy in copies {
        for value in [
            copy.source.offset,
            copy.target.offset,
            copy.length,
            copy.source_pitch,
            copy.target_pitch,
        ] {
            divide(value);
        }
        if let Space::Staging { staging } = copy.source.space {
            let group = sources.get(&staging)?;
            for value in [group.form.run, group.start, group.length] {
                divide(value);
            }
        }
    }
    for (&key, &(start, _)) in ranges {
        let (_, at) = placed[&key];
        divide(start);
        divide(at);
    }
    divide(length);
    if run == 0 {
        return None;
    }

    // The canonical bytes of each target staging, run by run, and the weight's stored bytes.
    let mut canonical: HashMap<u32, Vec<Option<Position>>> = stagings
        .iter()
        .map(|(staging, group)| {
            let bytes = group.length / group.form.held * group.form.canonical;
            (*staging, vec![None; (bytes / run) as usize])
        })
        .collect();
    let mut written: Vec<Option<u32>> = vec![None; (length / run) as usize];
    for copy in copies {
        // Where the copy's source lies in the staging, resolved once per copy: a source group's
        // canonical byte through its form at the group's place, or a storage's byte at the
        // storage's place.
        let (at, start, form) = match copy.source.space {
            Space::Staging { staging } => {
                let group = sources.get(&staging)?;
                let (start, at) = placed.get(&(group.rank, group.storage))?;
                (at + group.start, *start, Some(group.form.as_ref()))
            }
            Space::Storage { storage: read } => {
                let (start, at) = placed.get(&(copy.source.rank, read))?;
                (*at, *start, None)
            }
        };
        let mut into_staging = match copy.target.space {
            Space::Staging { staging } => Some(canonical.get_mut(&staging)?),
            Space::Storage { .. } => None,
        };
        for row in 0..copy.rows {
            let (from, into) = (
                copy.source.offset + row * copy.source_pitch,
                copy.target.offset + row * copy.target_pitch,
            );
            for done in (0..copy.length).step_by(run as usize) {
                let position = match form {
                    Some(form) => at + form.held(from + done)? - start,
                    None => at + from + done - start,
                };
                let slot = ((into + done) / run) as usize;
                match &mut into_staging {
                    Some(runs) => *runs.get_mut(slot)? = Some(position),
                    None => *written.get_mut(slot)? = Some(u32::try_from(position / run).ok()?),
                }
            }
        }
    }
    for (staging, group) in stagings {
        let runs = canonical.get(staging)?;
        for held in (0..group.length).step_by(run as usize) {
            let position = match group.form.canonical(held) {
                // A position the layout pads holds zeros.
                None => weights::Runs::ZERO,
                Some(byte) => u32::try_from((*runs.get((byte / run) as usize)?)? / run).ok()?,
            };
            *written.get_mut(((group.start + held) / run) as usize)? = Some(position);
        }
    }
    for fill in fills {
        for row in 0..fill.rows {
            for done in (0..fill.length).step_by(run as usize) {
                let at = fill.offset + row * fill.pitch + done;
                *written.get_mut((at / run) as usize)? = Some(weights::Runs::ZERO);
            }
        }
    }
    let index: Vec<u32> = written.into_iter().collect::<Option<_>>()?;

    Some(weights::Runs {
        run: run as usize,
        input: staging as usize,
        index,
    })
}

/// The greatest common divisor of `a` and `b` (`b` when `a` is zero).
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
impl Converted {
    /// Applies every slice's gather over `staging` using the exact addressing of
    /// `gather_runs.cu`: `target[output_offset + m * output + r] =
    /// staging[staging_offset + m * runs.input + runs.index[r] * runs.run]`.
    fn apply(&self, staging: &[u8]) -> Vec<u8> {
        let total_output: usize = self
            .slices
            .iter()
            .map(|slice| {
                slice.output_offset as usize + slice.matrices as usize * slice.runs.output()
            })
            .max()
            .unwrap_or(0);
        let mut output = vec![0u8; total_output];
        for slice in &self.slices {
            let matrices = slice.matrices as usize;
            let matrix_output = slice.runs.output();
            let run = slice.runs.run;
            let out_base = slice.output_offset as usize;
            let stg_base = slice.staging_offset as usize;
            for matrix in 0..matrices {
                let into = &mut output
                    [out_base + matrix * matrix_output..out_base + (matrix + 1) * matrix_output];
                let source_base = stg_base + matrix * slice.runs.input;
                for (slot, &source_run) in slice.runs.index.iter().enumerate() {
                    if source_run != weights::Runs::ZERO {
                        let from = source_base + source_run as usize * run;
                        into[slot * run..(slot + 1) * run]
                            .copy_from_slice(&staging[from..from + run]);
                    }
                }
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use nn_testing::{CpuWeights, stored, write_checkpoint};
    use storage::manifest::{Epoch, Rank};
    use storage::protocol::{Link, LinkBandwidth, LinkEnd};
    use weights::{
        Checkpoint, CheckpointLoader, DType, Layout, PartBlock, Rows, Shape, Tiles, WeightKey,
        WeightLoader as _, WeightSource,
    };

    use super::*;
    use crate::storage::manifest::storage;
    use crate::storage::weights::storage_key;

    /// Every layout's name reads back as the layout, padded and expanded ones among them.
    #[test]
    fn a_layout_is_read_back_from_its_name() {
        for layout in [
            Layout::ROW_MAJOR,
            UP_GATE,
            UP_GATE.padded(128, 1),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK).padded(1, 64),
            Layout::new(Rows::Stored, Tiles::Swizzled),
            Layout::new(Rows::Expanded { block: 32 }, Tiles::Swizzled),
        ] {
            assert_eq!(
                layout.to_string().parse::<Layout>().ok(),
                Some(layout),
                "{layout}"
            );
        }
    }

    /// The layout trtllm-gen holds a gated expert stack's first product in.
    const UP_GATE: Layout = Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK);

    /// Two experts, each a `[64, 64]` tensor of distinct values.
    fn checkpoint(directory: &std::path::Path) -> Checkpoint {
        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = ["e0", "e1"]
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let values = (0..64 * 64)
                    .map(|value| ((index * 4096 + value) % 1000) as f32)
                    .collect();
                (*name, vec![64, 64], values)
            })
            .collect();
        write_checkpoint(directory, &[&stored(DType::BF16, &tensors)]);
        Checkpoint::open(directory).unwrap()
    }

    /// The stack of both experts' rows `first..first + count`, in [`UP_GATE`].
    fn stack(checkpoint: &Checkpoint, first: u64, count: u64) -> WeightKey {
        let store = CpuWeights::new();
        let loader = CheckpointLoader::new(checkpoint, &store, None);
        let shape = Shape::from((2, count as usize, 64));
        let parts = ["e0", "e1"]
            .iter()
            .map(|name| {
                let block = PartBlock {
                    start: first * 64,
                    rows: count,
                    columns: 64,
                    row_stride: 64,
                };
                ((*name).to_owned(), block)
            })
            .collect();
        let source = WeightSource::Blocks {
            parts,
            shape: shape.clone(),
        };
        loader
            .load("experts", &source, UP_GATE, &shape, None, false)
            .unwrap();
        store.keys().pop().unwrap()
    }

    /// The bytes a load of `key` arranges: each region's rows of the checkpoint, arranged.
    fn arranged(checkpoint: &Checkpoint, key: &WeightKey) -> Vec<u8> {
        let mut plain = Vec::new();
        for region in &key.regions {
            let stored = checkpoint.read(&region.tensor).unwrap();
            for &(first, count) in &region.runs[0] {
                let at = (first * 64 * 2) as usize;
                plain.extend_from_slice(&stored[at..at + (count * 64 * 2) as usize]);
            }
        }
        weights::arrange(&plain, key.shape.dims(), 2, key.layout).unwrap()
    }

    fn gpu(index: u8) -> [u8; 16] {
        [index + 1; 16]
    }

    /// A stack of whole experts on one GPU becomes each half of its rows on another, as a
    /// tensor-parallel rank of degree two holds them: no copy writes a half in the stack's
    /// encoding, so the rank stages the source stack's stored bytes and one gather of runs gives
    /// the bytes a load of its half arranges.
    #[test]
    fn a_half_of_an_encoded_stack_is_gathered_from_the_whole_stacks_staging() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let whole = stack(&checkpoint, 0, 64);
        let held = storage::key::device_weight(&storage_key(&whole), &gpu(0));
        let source = Epoch {
            ranks: vec![Rank {
                gpu: Some(gpu(0)),
                storages: vec![storage(&whole, held).unwrap()],
            }],
        };
        let links = (0..2)
            .flat_map(|from| (0..2).map(move |to| (from, to)))
            .map(|(from, to)| LinkBandwidth {
                link: Link {
                    source: LinkEnd::Device { gpu: gpu(from) },
                    destination: LinkEnd::Device { gpu: gpu(to) },
                },
                bytes_per_second: 1 << 38,
            })
            .collect::<Vec<_>>();

        for first in [0, 32] {
            let half = stack(&checkpoint, first, 32);
            let record = storage::key::device_weight(&storage_key(&half), &gpu(1));
            let request = Request {
                source: source.clone(),
                target: Epoch {
                    ranks: vec![Rank {
                        gpu: Some(gpu(1)),
                        storages: vec![storage(&half, record).unwrap()],
                    }],
                },
                gpus: vec![gpu(1)],
                links: links.clone(),
                ends: Vec::new(),
                task_ns: 0,
                pools: Vec::new(),
                rows: Vec::new(),
            };
            let manifest = Manifest::compute(&request).unwrap();
            assert!(!manifest.decodes.is_empty(), "the half converts");

            let converted = plan(&request, &manifest, 0, &[0]);
            let [weight] = converted.as_slice() else {
                panic!("one weight converts, not {}", converted.len());
            };
            // Every read is of the whole stack's record on its GPU.
            for read in &weight.reads {
                assert_eq!(
                    read.source,
                    Region::Tensor {
                        key: held,
                        at: Some(Location::Device { gpu: gpu(0) })
                    }
                );
            }
            // The staging: each read's stored bytes of the whole stack at its place.
            let image = arranged(&checkpoint, &whole);
            let mut staging = vec![0xEE_u8; weight.staging as usize];
            for read in &weight.reads {
                let (from, at, bytes) =
                    (read.offset as usize, read.at as usize, read.bytes as usize);
                staging[at..at + bytes].copy_from_slice(&image[from..from + bytes]);
            }
            assert_eq!(weight.slices.len(), 1);
            assert_eq!(
                weight.slices[0].matrices, 2,
                "two identical experts factor into matrices=2"
            );
            assert_eq!(
                weight.apply(&staging),
                arranged(&checkpoint, &half),
                "rows {first}.. of each expert"
            );
        }
    }

    /// A stack of whole experts retained on another host's GPU stages remote READs into this
    /// rank's GPU and gathers the exact bytes of each half.
    #[test]
    fn a_half_of_an_encoded_stack_on_another_host_stages_remote_reads() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let whole = stack(&checkpoint, 0, 64);
        let held = storage::key::device_weight(&storage_key(&whole), &gpu(0));
        let endpoint = "10.0.0.1:4100";
        let mut remote = storage(&whole, held).unwrap();
        for chunk in &mut remote.chunks {
            chunk.binding = storage::manifest::Binding::Remote {
                endpoint: endpoint.to_owned(),
                at: Location::Device { gpu: gpu(0) },
            };
        }
        let source = Epoch {
            ranks: vec![Rank {
                gpu: Some(gpu(0)),
                storages: vec![remote],
            }],
        };
        // Target host's Transfer Server states its own GPU's within-GPU link, and
        // `add_remote_links` adds the cross-host link from the peer GPU at the READ rate the
        // target host's calibration timed into the target GPU.
        let mut links = vec![LinkBandwidth {
            link: Link {
                source: LinkEnd::Device { gpu: gpu(1) },
                destination: LinkEnd::Device { gpu: gpu(1) },
            },
            bytes_per_second: 1_000_000_000_000,
        }];
        let reads = [storage::protocol::ReadBandwidth {
            destination: LinkEnd::Device { gpu: gpu(1) },
            bytes_per_second: 46_000_000_000,
        }];
        storage::manifest::weights::add_remote_links(&mut links, &[gpu(0)], &[gpu(1)], &reads);

        let half = stack(&checkpoint, 32, 32);
        let record = storage::key::device_weight(&storage_key(&half), &gpu(1));
        let request = Request {
            source,
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(1)),
                    storages: vec![storage(&half, record).unwrap()],
                }],
            },
            gpus: vec![gpu(1)],
            links,
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
        assert!(!manifest.decodes.is_empty(), "the half converts");

        let converted = plan(&request, &manifest, 0, &[0]);
        let [weight] = converted.as_slice() else {
            panic!("one weight converts, not {}", converted.len());
        };
        for read in &weight.reads {
            assert_eq!(
                read.source,
                Region::Remote {
                    endpoint: endpoint.to_owned(),
                    region: Box::new(Region::Tensor {
                        key: held,
                        at: Some(Location::Device { gpu: gpu(0) }),
                    }),
                    transport: hlse::kv::Transport::Nixl,
                }
            );
        }
        let image = arranged(&checkpoint, &whole);
        let mut staging = vec![0xEE_u8; weight.staging as usize];
        for read in &weight.reads {
            let (from, at, bytes) = (read.offset as usize, read.at as usize, read.bytes as usize);
            staging[at..at + bytes].copy_from_slice(&image[from..from + bytes]);
        }
        assert_eq!(weight.apply(&staging), arranged(&checkpoint, &half));
    }

    /// Loads `source` with `layout` and `shape` through `WeightLoader`, returning the retained
    /// key and its arranged bytes (BF16 or U8).
    fn load_arranged(
        checkpoint: &Checkpoint,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
    ) -> (WeightKey, Vec<u8>) {
        load_held(checkpoint, name, source, layout, shape, None)
    }

    /// As [`load_arranged`], holding the weight in `dtype` when it is stated (BF16, F32 or U8).
    fn load_held(
        checkpoint: &Checkpoint,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        dtype: Option<DType>,
    ) -> (WeightKey, Vec<u8>) {
        let store = CpuWeights::new();
        let loader = CheckpointLoader::new(checkpoint, &store, None);
        let tensor = loader
            .load(name, source, layout, shape, dtype, false)
            .unwrap();
        let key = store.keys().pop().unwrap();
        let bytes = match tensor.dtype() {
            DType::U8 => tensor.flatten_all().unwrap().to_vec1::<u8>().unwrap(),
            DType::F32 => tensor
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            DType::BF16 => tensor
                .flatten_all()
                .unwrap()
                .to_vec1::<half::bf16>()
                .unwrap()
                .into_iter()
                .flat_map(half::bf16::to_le_bytes)
                .collect(),
            other => panic!("unexpected test dtype {other:?}"),
        };
        (key, bytes)
    }

    /// Full all-to-all device links for `count` GPUs.
    fn all_links(count: u8) -> Vec<LinkBandwidth> {
        (0..count)
            .flat_map(|from| (0..count).map(move |to| (from, to)))
            .map(|(from, to)| LinkBandwidth {
                link: Link {
                    source: LinkEnd::Device { gpu: gpu(from) },
                    destination: LinkEnd::Device { gpu: gpu(to) },
                },
                bytes_per_second: 1 << 38,
            })
            .collect()
    }

    /// Stages `weight.reads` from `images` (keyed by `(source_rank, source_storage)`) and runs
    /// `weight.runs.apply`, asserting byte-exact equality with `expected`.
    fn assert_converted_bytes(
        source_ranks: &[(u8, WeightKey, Vec<u8>)],
        target_gpu: u8,
        target_key: &WeightKey,
        expected: &[u8],
        label: &str,
    ) {
        let mut by_key: HashMap<storage::Key, &[u8]> = HashMap::new();
        let ranks: Vec<Rank> = source_ranks
            .iter()
            .map(|(g, key, image)| {
                let record = storage::key::device_weight(&storage_key(key), &gpu(*g));
                by_key.insert(record, image.as_slice());
                Rank {
                    gpu: Some(gpu(*g)),
                    storages: vec![storage(key, record).unwrap()],
                }
            })
            .collect();
        let target_record = storage::key::device_weight(&storage_key(target_key), &gpu(target_gpu));
        let request = Request {
            source: Epoch { ranks },
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(target_gpu)),
                    storages: vec![storage(target_key, target_record).unwrap()],
                }],
            },
            gpus: vec![gpu(target_gpu)],
            links: all_links(target_gpu + 1),
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(
            manifest.missing.is_empty(),
            "{label}: missing {:?}",
            manifest.missing
        );
        assert!(
            !manifest.encodes.is_empty() || !manifest.decodes.is_empty(),
            "{label}: expected a conversion"
        );
        let converted = plan(&request, &manifest, 0, &[0]);
        let [weight] = converted.as_slice() else {
            panic!(
                "{label}: expected 1 converted weight, got {}",
                converted.len()
            );
        };
        let mut staging = vec![0xEE_u8; weight.staging as usize];
        for read in &weight.reads {
            let Region::Tensor { key, .. } = read.source else {
                panic!("{label}: unexpected non-tensor read {:?}", read.source);
            };
            let image = by_key[&key];
            let (from, at, bytes) = (read.offset as usize, read.at as usize, read.bytes as usize);
            staging[at..at + bytes].copy_from_slice(&image[from..from + bytes]);
        }
        assert_eq!(weight.apply(&staging), expected, "{label}");
    }

    /// A 3D stacked checkpoint tensor (`[experts, 2 * inter, hidden]` for `gate_up_proj` and
    /// `[experts, hidden, inter]` for `down_proj`, Qwen3.6 `Held::stacked` format) holds every
    /// expert as its own encoded group under the same logical tensor name. Splitting TP1 -> TP2
    /// and joining TP2 -> TP1 must convert every expert bit-exact, both for aligned widths
    /// (`inter = 128`) and unaligned padded widths (`inter = 192` -> `96` padded to `128`).
    #[test]
    fn a_stacked_3d_expert_tensor_converts_between_tp1_and_tp2_for_every_expert() {
        let up_gate_layout = UP_GATE.padded(128, 1);
        let down_layout =
            Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK).padded(1, 64);

        for (inter, hidden) in [(128usize, 64usize), (192usize, 64usize)] {
            let experts = 4usize;
            let directory = tempfile::tempdir().unwrap();
            let up_gate_vals: Vec<f32> = (0..experts * 2 * inter * hidden)
                .map(|i| ((i * 7 + 3) % 1021) as f32 * 0.25)
                .collect();
            let down_vals: Vec<f32> = (0..experts * hidden * inter)
                .map(|i| ((i * 11 + 5) % 1019) as f32 * 0.25)
                .collect();
            write_checkpoint(
                directory.path(),
                &[&stored(
                    DType::BF16,
                    &[
                        (
                            "gate_up_proj",
                            vec![experts, 2 * inter, hidden],
                            up_gate_vals,
                        ),
                        ("down_proj", vec![experts, hidden, inter], down_vals),
                    ],
                )],
            );
            let checkpoint = Checkpoint::open(directory.path()).unwrap();

            // Helper matching `Held::stacked` for `gate_up_proj`: per expert, up rows then gate
            // rows of `col_start..col_start + width`.
            let load_up_gate = |col_start: usize, width: usize| {
                let mut parts = Vec::with_capacity(experts * 2);
                for expert in 0..experts {
                    let base = (expert * 2 * inter * hidden) as u64;
                    // Up half (`inter + col_start..inter + col_start + width`), then gate half.
                    parts.push((
                        "gate_up_proj".to_owned(),
                        PartBlock {
                            start: base + ((inter + col_start) * hidden) as u64,
                            rows: width as u64,
                            columns: hidden as u64,
                            row_stride: hidden as u64,
                        },
                    ));
                    parts.push((
                        "gate_up_proj".to_owned(),
                        PartBlock {
                            start: base + (col_start * hidden) as u64,
                            rows: width as u64,
                            columns: hidden as u64,
                            row_stride: hidden as u64,
                        },
                    ));
                }
                let shape = Shape::from((experts, 2 * width, hidden));
                load_arranged(
                    &checkpoint,
                    "gate_up_proj",
                    &WeightSource::Blocks {
                        parts,
                        shape: shape.clone(),
                    },
                    up_gate_layout,
                    &shape,
                )
            };

            let load_down = |col_start: usize, width: usize| {
                let parts = (0..experts)
                    .map(|expert| {
                        let base = (expert * hidden * inter) as u64;
                        (
                            "down_proj".to_owned(),
                            PartBlock {
                                start: base + col_start as u64,
                                rows: hidden as u64,
                                columns: width as u64,
                                row_stride: inter as u64,
                            },
                        )
                    })
                    .collect();
                let shape = Shape::from((experts, hidden, width));
                load_arranged(
                    &checkpoint,
                    "down_proj",
                    &WeightSource::Blocks {
                        parts,
                        shape: shape.clone(),
                    },
                    down_layout,
                    &shape,
                )
            };

            let half = inter / 2;
            let (ug_full_k, ug_full_b) = load_up_gate(0, inter);
            let (ug_r0_k, ug_r0_b) = load_up_gate(0, half);
            let (ug_r1_k, ug_r1_b) = load_up_gate(half, half);
            assert_converted_bytes(
                &[(0, ug_full_k.clone(), ug_full_b.clone())],
                1,
                &ug_r0_k,
                &ug_r0_b,
                &format!("gate_up inter={inter} TP1->TP2 rank0"),
            );
            assert_converted_bytes(
                &[(0, ug_full_k.clone(), ug_full_b.clone())],
                1,
                &ug_r1_k,
                &ug_r1_b,
                &format!("gate_up inter={inter} TP1->TP2 rank1"),
            );
            assert_converted_bytes(
                &[
                    (0, ug_r0_k.clone(), ug_r0_b.clone()),
                    (1, ug_r1_k.clone(), ug_r1_b.clone()),
                ],
                2,
                &ug_full_k,
                &ug_full_b,
                &format!("gate_up inter={inter} TP2->TP1"),
            );

            let (dn_full_k, dn_full_b) = load_down(0, inter);
            let (dn_r0_k, dn_r0_b) = load_down(0, half);
            let (dn_r1_k, dn_r1_b) = load_down(half, half);
            assert_converted_bytes(
                &[(0, dn_full_k.clone(), dn_full_b.clone())],
                1,
                &dn_r0_k,
                &dn_r0_b,
                &format!("down inter={inter} TP1->TP2 rank0"),
            );
            assert_converted_bytes(
                &[(0, dn_full_k.clone(), dn_full_b.clone())],
                1,
                &dn_r1_k,
                &dn_r1_b,
                &format!("down inter={inter} TP1->TP2 rank1"),
            );
            assert_converted_bytes(
                &[
                    (0, dn_r0_k.clone(), dn_r0_b.clone()),
                    (1, dn_r1_k.clone(), dn_r1_b.clone()),
                ],
                2,
                &dn_full_k,
                &dn_full_b,
                &format!("down inter={inter} TP2->TP1"),
            );
        }
    }

    /// Block scales stored in `expanded32_swizzled_128x4` (`Rows::Expanded { block: 32 }`,
    /// `Tiles::Swizzled`) convert bit-exact across TP splits.
    #[test]
    fn expanded_swizzled_scale_matrix_converts_across_splits() {
        let layout = Layout::new(Rows::Expanded { block: 32 }, Tiles::Swizzled);
        let directory = tempfile::tempdir().unwrap();
        let raw: Vec<u8> = (0..8 * 8).map(|i| ((i * 13 + 7) % 251) as u8).collect();
        write_checkpoint(
            directory.path(),
            &[&[("scale", DType::U8, vec![8, 8], raw)]],
        );
        let checkpoint = Checkpoint::open(directory.path()).unwrap();

        let load_rows = |start_row: u64, count: usize| {
            let shape = Shape::from((count, 8usize));
            load_arranged(
                &checkpoint,
                "scale",
                &WeightSource::Region {
                    tensor: "scale".to_owned(),
                    start: start_row * 8,
                    shape: shape.clone(),
                },
                layout,
                &shape,
            )
        };
        let (full_k, full_b) = load_rows(0, 8);
        let (r0_k, r0_b) = load_rows(0, 4);
        let (r1_k, r1_b) = load_rows(4, 4);
        assert_converted_bytes(
            &[(0, full_k.clone(), full_b.clone())],
            1,
            &r0_k,
            &r0_b,
            "expanded32_swizzled_128x4 TP1->TP2 rank0",
        );
        assert_converted_bytes(
            &[(0, full_k.clone(), full_b.clone())],
            1,
            &r1_k,
            &r1_b,
            "expanded32_swizzled_128x4 TP1->TP2 rank1",
        );
        assert_converted_bytes(
            &[(0, r0_k, r0_b), (1, r1_k, r1_b)],
            2,
            &full_k,
            &full_b,
            "expanded32_swizzled_128x4 TP2->TP1",
        );
    }

    /// A `[8, 4]` checkpoint tensor stored as `stored`, of distinct values every element type
    /// here holds exactly.
    fn vector_checkpoint(directory: &std::path::Path, stored_as: DType) -> Checkpoint {
        let values: Vec<f32> = (0..8 * 4)
            .map(|index| ((index * 37) % 251) as f32 - 125.0)
            .collect();
        write_checkpoint(
            directory,
            &[&stored(stored_as, &[("conv", vec![8, 4], values)])],
        );
        Checkpoint::open(directory).unwrap()
    }

    /// Rows `first..first + count` of the checkpoint's `conv`, row-major, held in `dtype`.
    fn conv_rows(
        checkpoint: &Checkpoint,
        first: u64,
        count: usize,
        dtype: DType,
    ) -> (WeightKey, Vec<u8>) {
        let shape = Shape::from((count, 4usize));
        load_held(
            checkpoint,
            "conv",
            &WeightSource::Region {
                tensor: "conv".to_owned(),
                start: first * 4,
                shape: shape.clone(),
            },
            Layout::ROW_MAJOR,
            &shape,
            Some(dtype),
        )
    }

    /// A checkpoint's BF16 tensor held as F32 by one tensor-parallel configuration (as a fused
    /// decoder layer holds its small parameters) and as BF16 by another: each holder's rows are
    /// derived from the other's, exactly, in both directions, whatever the split.
    #[test]
    fn widened_and_bf16_holders_of_one_tensor_derive_each_other_exactly() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = vector_checkpoint(directory.path(), DType::BF16);

        let whole_bf16 = conv_rows(&checkpoint, 0, 8, DType::BF16);
        let whole_f32 = conv_rows(&checkpoint, 0, 8, DType::F32);
        for first in [0, 4] {
            let half_bf16 = conv_rows(&checkpoint, first, 4, DType::BF16);
            let half_f32 = conv_rows(&checkpoint, first, 4, DType::F32);
            assert_converted_bytes(
                std::slice::from_ref(&(0, whole_bf16.0.clone(), whole_bf16.1.clone())),
                1,
                &half_f32.0,
                &half_f32.1,
                &format!("BF16 TP1 -> F32 TP2 rows {first}.."),
            );
            assert_converted_bytes(
                std::slice::from_ref(&(0, whole_f32.0.clone(), whole_f32.1.clone())),
                1,
                &half_bf16.0,
                &half_bf16.1,
                &format!("F32 TP1 -> BF16 TP2 rows {first}.."),
            );
        }

        let halves_bf16 = [0, 4].map(|first| conv_rows(&checkpoint, first, 4, DType::BF16));
        let halves_f32 = [0, 4].map(|first| conv_rows(&checkpoint, first, 4, DType::F32));
        let sources = |halves: &[(WeightKey, Vec<u8>); 2]| {
            [0, 1].map(|rank| (rank as u8, halves[rank].0.clone(), halves[rank].1.clone()))
        };
        assert_converted_bytes(
            &sources(&halves_bf16),
            2,
            &whole_f32.0,
            &whole_f32.1,
            "BF16 TP2 -> F32 TP1",
        );
        assert_converted_bytes(
            &sources(&halves_f32),
            2,
            &whole_bf16.0,
            &whole_bf16.1,
            "F32 TP2 -> BF16 TP1",
        );
    }

    /// A checkpoint's F32 tensor held as BF16 holds that tensor's rounding, values no F32 holder
    /// holds: the manifest gives no source for it, so the load reads the checkpoint.
    #[test]
    fn a_narrowed_f32_tensor_has_no_f32_source() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = vector_checkpoint(directory.path(), DType::F32);
        let (whole, _) = conv_rows(&checkpoint, 0, 8, DType::F32);
        let (half, _) = conv_rows(&checkpoint, 4, 4, DType::BF16);

        let held = storage::key::device_weight(&storage_key(&whole), &gpu(0));
        let record = storage::key::device_weight(&storage_key(&half), &gpu(1));
        let request = Request {
            source: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(0)),
                    storages: vec![storage(&whole, held).unwrap()],
                }],
            },
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(1)),
                    storages: vec![storage(&half, record).unwrap()],
                }],
            },
            gpus: vec![gpu(1)],
            links: all_links(2),
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.copies.is_empty(), "{:?}", manifest.copies);
        assert!(
            !manifest.missing.is_empty()
                && manifest
                    .missing
                    .iter()
                    .all(|missing| missing.reason == storage::manifest::Reason::Absent),
            "{:?}",
            manifest.missing
        );
    }

    /// Two stacked expert layers with identical shapes share one memoized single-matrix `weights::Runs`
    /// (`Arc::ptr_eq`) and factor into `matrices == experts` on both splitting (`TP1 -> TP2`) and
    /// joining (`TP2 -> TP1`).
    #[test]
    fn stacked_expert_layers_factor_periodically_and_share_runs() {
        let up_gate_layout = UP_GATE.padded(128, 1);
        let experts = 4usize;
        let inter = 128usize;
        let hidden = 64usize;
        let directory = tempfile::tempdir().unwrap();
        let vals = |seed: usize| -> Vec<f32> {
            (0..experts * 2 * inter * hidden)
                .map(|i| ((i * seed + 3) % 1021) as f32 * 0.25)
                .collect()
        };
        write_checkpoint(
            directory.path(),
            &[&stored(
                DType::BF16,
                &[
                    ("layer0.gate_up", vec![experts, 2 * inter, hidden], vals(7)),
                    ("layer1.gate_up", vec![experts, 2 * inter, hidden], vals(13)),
                ],
            )],
        );
        let checkpoint = Checkpoint::open(directory.path()).unwrap();

        let load_layer = |name: &str, col_start: usize, width: usize| {
            let mut parts = Vec::with_capacity(experts * 2);
            for expert in 0..experts {
                let base = (expert * 2 * inter * hidden) as u64;
                parts.push((
                    name.to_owned(),
                    PartBlock {
                        start: base + ((inter + col_start) * hidden) as u64,
                        rows: width as u64,
                        columns: hidden as u64,
                        row_stride: hidden as u64,
                    },
                ));
                parts.push((
                    name.to_owned(),
                    PartBlock {
                        start: base + (col_start * hidden) as u64,
                        rows: width as u64,
                        columns: hidden as u64,
                        row_stride: hidden as u64,
                    },
                ));
            }
            let shape = Shape::from((experts, 2 * width, hidden));
            load_arranged(
                &checkpoint,
                name,
                &WeightSource::Blocks {
                    parts,
                    shape: shape.clone(),
                },
                up_gate_layout,
                &shape,
            )
        };

        let half = inter / 2;
        let (l0_r0_k, l0_r0_b) = load_layer("layer0.gate_up", 0, half);
        let (l0_r1_k, l0_r1_b) = load_layer("layer0.gate_up", half, half);
        let (l1_r0_k, l1_r0_b) = load_layer("layer1.gate_up", 0, half);
        let (l1_r1_k, l1_r1_b) = load_layer("layer1.gate_up", half, half);
        let (l0_full_k, l0_full_b) = load_layer("layer0.gate_up", 0, inter);
        let (l1_full_k, l1_full_b) = load_layer("layer1.gate_up", 0, inter);

        let r0_rec0 = storage::key::device_weight(&storage_key(&l0_r0_k), &gpu(0));
        let r0_rec1 = storage::key::device_weight(&storage_key(&l1_r0_k), &gpu(0));
        let r1_rec0 = storage::key::device_weight(&storage_key(&l0_r1_k), &gpu(1));
        let r1_rec1 = storage::key::device_weight(&storage_key(&l1_r1_k), &gpu(1));
        let tgt_rec0 = storage::key::device_weight(&storage_key(&l0_full_k), &gpu(2));
        let tgt_rec1 = storage::key::device_weight(&storage_key(&l1_full_k), &gpu(2));

        let request = Request {
            source: Epoch {
                ranks: vec![
                    Rank {
                        gpu: Some(gpu(0)),
                        storages: vec![
                            storage(&l0_r0_k, r0_rec0).unwrap(),
                            storage(&l1_r0_k, r0_rec1).unwrap(),
                        ],
                    },
                    Rank {
                        gpu: Some(gpu(1)),
                        storages: vec![
                            storage(&l0_r1_k, r1_rec0).unwrap(),
                            storage(&l1_r1_k, r1_rec1).unwrap(),
                        ],
                    },
                ],
            },
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(2)),
                    storages: vec![
                        storage(&l0_full_k, tgt_rec0).unwrap(),
                        storage(&l1_full_k, tgt_rec1).unwrap(),
                    ],
                }],
            },
            gpus: vec![gpu(2)],
            links: all_links(3),
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        let manifest = Manifest::compute(&request).unwrap();
        let converted = plan(&request, &manifest, 0, &[0, 1]);
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].slices.len(), 1);
        assert_eq!(converted[1].slices.len(), 1);
        assert_eq!(converted[0].slices[0].matrices, experts as u64);
        assert_eq!(converted[1].slices[0].matrices, experts as u64);
        assert!(
            Arc::ptr_eq(&converted[0].slices[0].runs, &converted[1].slices[0].runs),
            "identical stacked layers must share one memoized Arc<weights::Runs>"
        );

        let by_key: HashMap<storage::Key, &[u8]> = HashMap::from([
            (r0_rec0, l0_r0_b.as_slice()),
            (r0_rec1, l1_r0_b.as_slice()),
            (r1_rec0, l0_r1_b.as_slice()),
            (r1_rec1, l1_r1_b.as_slice()),
        ]);
        for (weight, expected) in converted.iter().zip([&l0_full_b, &l1_full_b]) {
            let mut staging = vec![0xEE_u8; weight.staging as usize];
            for read in &weight.reads {
                let Region::Tensor { key, .. } = read.source else {
                    panic!("expected tensor read");
                };
                let image = by_key[&key];
                let (from, at, bytes) =
                    (read.offset as usize, read.at as usize, read.bytes as usize);
                staging[at..at + bytes].copy_from_slice(&image[from..from + bytes]);
            }
            assert_eq!(weight.apply(&staging), *expected);
        }
    }

    /// When a stacked expert weight's experts span multiple source storages with stride
    /// discontinuities and right-half slices (`start > group.start`, yielding negative
    /// `MatrixCopyKey::base` on matrix 0), `plan` factors it into 3 single-matrix periodic slices
    /// instead of falling back to an unfactored whole-weight gather and reproduces exact bytes.
    #[test]
    fn apportioned_stacked_experts_factor_into_shared_periodic_slices() {
        let up_gate_layout = UP_GATE.padded(128, 1);
        let experts = 8usize;
        let inter = 128usize;
        let hidden = 64usize;
        let directory = tempfile::tempdir().unwrap();
        let vals: Vec<f32> = (0..experts * 2 * inter * hidden)
            .map(|i| ((i * 19 + 5) % 1021) as f32 * 0.25)
            .collect();
        write_checkpoint(
            directory.path(),
            &[&stored(
                DType::BF16,
                &[("e.gate_up", vec![experts, 2 * inter, hidden], vals)],
            )],
        );
        let checkpoint = Checkpoint::open(directory.path()).unwrap();

        let load_range =
            |expert_start: usize, expert_count: usize, col_start: usize, width: usize| {
                let mut parts = Vec::with_capacity(expert_count * 2);
                for expert in expert_start..expert_start + expert_count {
                    let base = (expert * 2 * inter * hidden) as u64;
                    parts.push((
                        "e.gate_up".to_owned(),
                        PartBlock {
                            start: base + ((inter + col_start) * hidden) as u64,
                            rows: width as u64,
                            columns: hidden as u64,
                            row_stride: hidden as u64,
                        },
                    ));
                    parts.push((
                        "e.gate_up".to_owned(),
                        PartBlock {
                            start: base + (col_start * hidden) as u64,
                            rows: width as u64,
                            columns: hidden as u64,
                            row_stride: hidden as u64,
                        },
                    ));
                }
                let shape = Shape::from((expert_count, 2 * width, hidden));
                load_arranged(
                    &checkpoint,
                    "e.gate_up",
                    &WeightSource::Blocks {
                        parts,
                        shape: shape.clone(),
                    },
                    up_gate_layout,
                    &shape,
                )
            };

        // Place 3 source storages with a different intermediate width in the middle:
        // - GPU 0 holds experts 0..3 at width `inter` (right half `inter/2..inter`, so expert 0's
        //   read starts past `group.start`, exercising negative `MatrixCopyKey::base`).
        // - GPU 1 holds experts 3..5 at width `3 * inter / 4` (still requires conversion into
        //   `inter/2` with a different `input_stride` -> forces a distinct periodic slice).
        // - GPU 2 holds experts 5..8 at width `inter` (third periodic slice).
        let (src0_k, src0_b) = load_range(0, 3, 0, inter);
        let (src1_k, src1_b) = load_range(3, 2, inter / 4, 3 * inter / 4);
        let (src2_k, src2_b) = load_range(5, 3, 0, inter);
        let (tgt_k, tgt_b) = load_range(0, experts, inter / 2, inter / 2);
        let src0_rec = storage::key::device_weight(&storage_key(&src0_k), &gpu(0));
        let src1_rec = storage::key::device_weight(&storage_key(&src1_k), &gpu(1));
        let src2_rec = storage::key::device_weight(&storage_key(&src2_k), &gpu(2));
        let tgt_rec = storage::key::device_weight(&storage_key(&tgt_k), &gpu(3));

        let request = Request {
            source: Epoch {
                ranks: vec![
                    Rank {
                        gpu: Some(gpu(0)),
                        storages: vec![storage(&src0_k, src0_rec).unwrap()],
                    },
                    Rank {
                        gpu: Some(gpu(1)),
                        storages: vec![storage(&src1_k, src1_rec).unwrap()],
                    },
                    Rank {
                        gpu: Some(gpu(2)),
                        storages: vec![storage(&src2_k, src2_rec).unwrap()],
                    },
                ],
            },
            target: Epoch {
                ranks: vec![Rank {
                    gpu: Some(gpu(3)),
                    storages: vec![storage(&tgt_k, tgt_rec).unwrap()],
                }],
            },
            gpus: vec![gpu(3)],
            links: all_links(4),
            ends: Vec::new(),
            task_ns: 0,
            pools: Vec::new(),
            rows: Vec::new(),
        };
        let manifest = Manifest::compute(&request).unwrap();
        let converted = plan(&request, &manifest, 0, &[0]);
        assert_eq!(converted.len(), 1);
        let weight = &converted[0];
        assert_eq!(
            weight.slices.len(),
            3,
            "expected 3 periodic slices across stride discontinuities, got {}",
            weight.slices.len()
        );
        assert_eq!(
            weight.slices.iter().map(|s| s.matrices).collect::<Vec<_>>(),
            vec![3, 2, 3]
        );
        for slice in &weight.slices {
            assert_eq!(
                slice.staging_offset % 16,
                0,
                "slice staging_offset must stay 16-byte aligned for u128 gather"
            );
            assert!(
                slice.runs.output() == tgt_b.len() / experts,
                "every slice must hold a single-matrix gather table, not an unfactored full-weight table"
            );
        }

        let by_key: HashMap<storage::Key, &[u8]> = HashMap::from([
            (src0_rec, src0_b.as_slice()),
            (src1_rec, src1_b.as_slice()),
            (src2_rec, src2_b.as_slice()),
        ]);
        let mut staging = vec![0xEE_u8; weight.staging as usize];
        for read in &weight.reads {
            let Region::Tensor { key, .. } = read.source else {
                panic!("expected tensor read");
            };
            let image = by_key[&key];
            let (from, at, len) = (read.offset as usize, read.at as usize, read.bytes as usize);
            staging[at..at + len].copy_from_slice(&image[from..from + len]);
        }
        assert_eq!(weight.apply(&staging), tgt_b);
    }
}
