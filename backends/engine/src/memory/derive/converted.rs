//! The weights of a rank's copy manifest that a conversion between layouts gives: an encoded
//! weight whose partition cuts through its matrices (an expert stack of another tensor degree),
//! which no byte copy writes, derived on the rank's GPU from the encoded copies of its sources
//! (`docs/architecture.md`, Copy manifests).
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

use std::collections::BTreeMap;

use storage::Location;
use storage::manifest::{
    Encoding, Field, Manifest, Request, Side, Space, Storage as ManifestStorage,
};
use storage::protocol::Region;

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

impl Form {
    /// The form of the encoded field `field`; `None` for an affine field or a layout this
    /// process does not name.
    fn of(field: &Field) -> Option<Self> {
        let Encoding::Encoded {
            name,
            canonical: Some(canonical),
            ..
        } = &field.encoding
        else {
            return None;
        };
        let layout = layout_named(name)?;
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
        let canonical_runs = nn::canonical_runs(rows, cols, element, layout).ok()?;
        let arrange_runs = nn::arrange_runs(rows, cols, element, layout).ok()?;
        Some(Self {
            run: canonical_runs.run as u64,
            canonical: (rows * cols * element) as u64,
            held: arrange_runs.output() as u64,
            held_of: canonical_runs.index,
            canonical_of: arrange_runs.index,
        })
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

/// The layout a weight's encoding names (its `nn::Layout` written out): a row order beside a tile
/// packing, and the padding's multiples when it pads (`_padded_<rows>x<columns>`).
fn layout_named(name: &str) -> Option<nn::Layout> {
    let (base, padding) = match name.split_once("_padded_") {
        Some((base, padding)) => {
            let (rows, columns) = padding.split_once('x')?;
            (base, Some((rows.parse().ok()?, columns.parse().ok()?)))
        }
        None => (name, None),
    };
    let rows = [
        nn::Rows::Stored,
        nn::Rows::Shuffled { gated: false },
        nn::Rows::Shuffled { gated: true },
    ];
    let tiles = [
        nn::Tiles::RowMajor,
        nn::Tiles::BlockMajorK,
        nn::Tiles::Swizzled,
    ];
    let layout = rows
        .iter()
        .flat_map(|rows| tiles.iter().map(|tiles| nn::Layout::new(*rows, *tiles)))
        .find(|layout| layout.to_string() == base)?;
    Some(match padding {
        Some((rows, columns)) => layout.padded(rows, columns),
        None => layout,
    })
}

/// One encoded group a conversion reads or writes: the storage holding it, its stored bytes'
/// first byte and length there, and its form.
struct Group {
    rank: u32,
    storage: u32,
    start: u64,
    length: u64,
    form: Form,
}

/// The group the fields `fields` of a conversion's storages form, on rank `rank` of `storages`.
fn group(rank: u32, storages: &[ManifestStorage], fields: &[(u32, String)]) -> Option<Group> {
    let (storage, tensor) = fields.first()?;
    let field = storages
        .get(*storage as usize)?
        .layout
        .fields
        .iter()
        .find(|field| field.tensor == *tensor)?;
    let bytes = field.bytes();
    Some(Group {
        rank,
        storage: *storage,
        start: bytes.start,
        length: bytes.end - bytes.start,
        form: Form::of(field)?,
    })
}

/// The weights of `plan` (computed for `request`, one target rank on its GPU) that a conversion
/// between layouts gives whole, each with its staging and its gather: those of the target
/// storages `wanted` whose every byte a copy, a conversion or padding writes.
pub(super) fn plan(request: &Request, plan: &Manifest, wanted: &[u32]) -> Vec<Converted> {
    let source_storages = |rank: u32| source_storages(request, rank);
    let target_storages = request
        .target
        .ranks
        .first()
        .map(|rank| rank.storages.as_slice())
        .unwrap_or_default();

    // The source groups each source staging converts from, and the target group each target
    // staging converts into.
    let mut sources: BTreeMap<u32, Group> = BTreeMap::new();
    for encode in &plan.encodes {
        let Some(staging) = plan.stagings.get(encode.staging as usize) else {
            continue;
        };
        if staging.side == Side::Source
            && let Some(group) = group(staging.rank, source_storages(staging.rank), &encode.fields)
        {
            sources.insert(encode.staging, group);
        }
    }
    let mut targets: BTreeMap<u32, Group> = BTreeMap::new();
    for decode in &plan.decodes {
        if let Some(group) = group(0, target_storages, &decode.fields) {
            targets.insert(decode.staging, group);
        }
    }

    wanted
        .iter()
        .filter_map(|&storage| {
            weight(
                (request, plan),
                (&sources, &targets),
                (storage, target_storages.get(storage as usize)?),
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
    (request, plan): (&Request, &Manifest),
    (sources, targets): (&BTreeMap<u32, Group>, &BTreeMap<u32, Group>),
    (storage, target): (u32, &ManifestStorage),
) -> Option<Converted> {
    let length = target.layout.bytes;
    let stagings: BTreeMap<u32, &Group> = targets
        .iter()
        .filter(|(_, group)| group.storage == storage)
        .map(|(staging, group)| (*staging, group))
        .collect();
    let into_weight = |space: Space| match space {
        Space::Storage { storage: written } => written == storage,
        Space::Staging { staging } => stagings.contains_key(&staging),
    };
    let copies: Vec<_> = plan
        .copies
        .iter()
        .filter(|copy| copy.target.rank == 0 && into_weight(copy.target.space))
        .collect();

    // The source ranges the weight reads, each source storage's as one covering range.
    let mut ranges: BTreeMap<(u32, u32), (u64, u64)> = BTreeMap::new();
    let mut cover = |key: (u32, u32), (start, end): (u64, u64)| {
        let range = ranges.entry(key).or_insert((start, end));
        *range = (range.0.min(start), range.1.max(end));
    };
    for copy in &copies {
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
    for group in stagings.values() {
        for value in [group.form.run, group.start, group.length] {
            divide(value);
        }
    }
    for copy in &copies {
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
    let mut canonical: BTreeMap<u32, Vec<Option<Position>>> = stagings
        .iter()
        .map(|(staging, group)| {
            let bytes = group.length / group.form.held * group.form.canonical;
            (*staging, vec![None; (bytes / run) as usize])
        })
        .collect();
    let mut written: Vec<Option<u32>> = vec![None; (length / run) as usize];
    for copy in &copies {
        // Where the copy's source lies in the staging, resolved once per copy: a source group's
        // canonical byte through its form at the group's place, or a storage's byte at the
        // storage's place.
        let (at, start, form) = match copy.source.space {
            Space::Staging { staging } => {
                let group = sources.get(&staging)?;
                let (start, at) = placed.get(&(group.rank, group.storage))?;
                (at + group.start, *start, Some(&group.form))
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
    for (staging, group) in &stagings {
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
    for fill in plan.fills.iter().filter(|fill| fill.storage == storage) {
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

    /// Every layout's name reads back as the layout, padded ones among them.
    #[test]
    fn a_layout_is_read_back_from_its_name() {
        for layout in [
            Layout::ROW_MAJOR,
            UP_GATE,
            UP_GATE.padded(128, 1),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK).padded(1, 64),
            Layout::new(Rows::Stored, Tiles::Swizzled),
        ] {
            assert_eq!(layout_named(&layout.to_string()), Some(layout), "{layout}");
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
            };
            let manifest = Manifest::compute(&request).unwrap();
            assert!(!manifest.decodes.is_empty(), "the half converts");

            let converted = plan(&request, &manifest, &[0]);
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
        // Target host's Transfer Server always states its own GPU's within-GPU link, and
        // `add_remote_links` adds the conservative cross-host link from the peer GPU.
        let mut links = vec![LinkBandwidth {
            link: Link {
                source: LinkEnd::Device { gpu: gpu(1) },
                destination: LinkEnd::Device { gpu: gpu(1) },
            },
            bytes_per_second: 1_000_000_000_000,
        }];
        storage::manifest::weights::add_remote_links(&mut links, &[gpu(0)], &[gpu(1)]);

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
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
        assert!(!manifest.decodes.is_empty(), "the half converts");

        let converted = plan(&request, &manifest, &[0]);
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
                    transport: evoserve::kv::Transport::Nixl,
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
}
