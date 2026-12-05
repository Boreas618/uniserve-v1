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

use crate::memory::manifest::WIDENED;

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

/// One converted weight: the source ranges its staging copies and the gather that writes it.
pub(super) struct Converted {
    /// The weight's position among the manifest's target storages.
    pub(super) storage: u32,
    /// The copies that fill the staging.
    pub(super) reads: Vec<Read>,
    /// The bytes of the staging.
    pub(super) staging: u64,
    /// The gather that writes the weight from the staging (one input matrix, the staging).
    pub(super) runs: nn::Runs,
}

/// An encoded group's conversion between its stored and its canonical bytes: matrix by matrix,
/// at the runs of its layout.
struct Form {
    /// Each canonical run's held run (`nn::canonical_runs`) and each held run's canonical run or
    /// [`nn::Runs::ZERO`] (`nn::arrange_runs`), of one matrix.
    held_of: Vec<u32>,
    canonical_of: Vec<u32>,
    /// The bytes of a run, of one canonical and of one held matrix.
    run: u64,
    canonical: u64,
    held: u64,
}

/// Memoized per-matrix conversion tables keyed by `(layout, rows, cols, element)`: stacked
/// expert weights repeat the same matrix geometry across hundreds of experts and dozens of layers.
type FormCache = HashMap<(nn::Layout, usize, usize, usize), Option<Arc<Form>>>;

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
            return Some(Arc::new(Self::widened()));
        }
        let layout: nn::Layout = name.parse().ok()?;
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
                let canonical_runs = nn::canonical_runs(rows, cols, element, layout).ok()?;
                let arrange_runs = nn::arrange_runs(rows, cols, element, layout).ok()?;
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
            canonical_of: vec![nn::Runs::ZERO, 0],
            run: 2,
            canonical: 2,
            held: 4,
        }
    }

    /// The held byte of canonical byte `byte` of the group.
    fn held(&self, byte: u64) -> Option<u64> {
        let (matrix, within) = (byte / self.canonical, byte % self.canonical);
        let run = *self.held_of.get((within / self.run) as usize)?;
        (run != nn::Runs::ZERO)
            .then(|| matrix * self.held + u64::from(run) * self.run + within % self.run)
    }

    /// The canonical byte of held byte `byte` of the group, `None` where the layout pads.
    fn canonical(&self, byte: u64) -> Option<u64> {
        let (matrix, within) = (byte / self.held, byte % self.held);
        let run = *self.canonical_of.get((within / self.run) as usize)?;
        (run != nn::Runs::ZERO)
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
        placed.insert((rank, read), (start, staging));
        reads.push(Read {
            source,
            offset: chunk.storage_offset + start - chunk.offset,
            at: staging,
            bytes: end - start,
        });
        staging = (staging + end - start).next_multiple_of(256);
    }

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
    for (&key, &(start, _)) in &ranges {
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
                None => nn::Runs::ZERO,
                Some(byte) => u32::try_from((*runs.get((byte / run) as usize)?)? / run).ok()?,
            };
            *written.get_mut(((group.start + held) / run) as usize)? = Some(position);
        }
    }
    for fill in fills {
        for row in 0..fill.rows {
            for done in (0..fill.length).step_by(run as usize) {
                let at = fill.offset + row * fill.pitch + done;
                *written.get_mut((at / run) as usize)? = Some(nn::Runs::ZERO);
            }
        }
    }
    let index: Vec<u32> = written.into_iter().collect::<Option<_>>()?;

    Some(Converted {
        storage,
        reads,
        staging,
        runs: nn::Runs {
            run: run as usize,
            input: staging as usize,
            index,
        },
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
mod tests {
    use nn::{
        Checkpoint, DType, Layout, PartBlock, Rows, Shape, Tiles, WeightKey, WeightLoader,
        WeightSource,
    };
    use nn_testing::{CpuWeights, stored, write_checkpoint};
    use storage::manifest::{Epoch, Rank};
    use storage::protocol::{Link, LinkBandwidth, LinkEnd};

    use super::*;
    use crate::memory::manifest::storage;
    use crate::memory::weights::storage_key;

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
        let loader = WeightLoader::new(checkpoint, &store, None);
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
        nn::arrange(&plain, key.shape.dims(), 2, key.layout).unwrap()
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
            assert_eq!(
                weight.runs.apply(&staging, 1).unwrap(),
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
        assert_eq!(
            weight.runs.apply(&staging, 1).unwrap(),
            arranged(&checkpoint, &half)
        );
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
        let loader = WeightLoader::new(checkpoint, &store, None);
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
        assert_eq!(weight.runs.apply(&staging, 1).unwrap(), expected, "{label}");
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
}
