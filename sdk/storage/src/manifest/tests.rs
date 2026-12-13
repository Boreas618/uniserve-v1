//! Manifests applied to byte images of both epochs: the target's bytes
//! after the mappings, conversions, copies and fills equal what the
//! target holds when it loads its regions directly.

use std::collections::{BTreeMap, BTreeSet};

use crate::records::{Location, Sharing};
use crate::transfer::{
    EndBandwidth, Link, LinkBandwidth, LinkEnd, Listing, ReadBandwidth, Region, Retainer,
    TensorListing, TransferListing,
};

use super::*;

/// The allocation granularity of these epochs: small, so that shards of a
/// few kilobytes lie on chunk bounds as gigabyte shards do on devices.
const GRANULARITY: u64 = 256;

/// The element of logical tensor `tensor` at `index` in the element type
/// `dtype`, as the bytes every epoch holding it stores: a hash of the two
/// for integers, a finite value of a magnitude that varies with the index
/// for bfloat16.
fn element(tensor: &str, index: &[u64], dtype: &str) -> Vec<u8> {
    let mut value: u32 = tensor
        .bytes()
        .fold(17, |hash, byte| hash.wrapping_mul(31) ^ u32::from(byte));
    for coordinate in index {
        value = value
            .wrapping_mul(1_000_003)
            .wrapping_add(*coordinate as u32 + 1);
    }
    match dtype {
        "uint32" => value.to_le_bytes().to_vec(),
        "bfloat16" => {
            let magnitude = 2f32.powi((value % 7) as i32 - 3);
            let signed = ((value >> 3) % 2001) as f32 / 1000.0 - 1.0;
            half::bf16::from_f32(signed * magnitude)
                .to_le_bytes()
                .to_vec()
        }
        other => panic!("no test elements of {other}"),
    }
}

/// A row-major `u32` field holding the segments `segments` of a logical
/// tensor of `shape`, at `offset`.
fn field(
    tensor: &str,
    offset: u64,
    shape: &[u64],
    segments: Vec<Vec<Segment>>,
    units: Vec<u64>,
) -> Field {
    let local: Vec<u64> = segments
        .iter()
        .map(|segments| {
            segments
                .iter()
                .map(|segment| segment.local + segment.span.count)
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut strides = vec![1; local.len()];
    for dim in (0..local.len().saturating_sub(1)).rev() {
        strides[dim] = strides[dim + 1] * local[dim + 1];
    }
    Field {
        tensor: tensor.into(),
        source: "model".into(),
        dtype: "uint32".into(),
        element: 4,
        offset,
        shape: local,
        strides,
        logical: Logical {
            shape: shape.to_vec(),
            dims: (0..shape.len()).map(|dim| format!("d{dim}")).collect(),
            units,
            segments,
        },
        encoding: Encoding::Affine,
    }
}

fn whole(extent: u64) -> Vec<Segment> {
    vec![Segment {
        span: IndexRange::range(0, extent),
        local: 0,
    }]
}

fn part(start: u64, count: u64) -> Vec<Segment> {
    vec![Segment {
        span: IndexRange::range(start, count),
        local: 0,
    }]
}

/// Lay fields out back to back in one storage each `per_storage` fields,
/// aligning each storage's fields to 64 bytes.
fn storage(mut fields: Vec<Field>) -> Storage {
    let mut offset = 0;
    for field in &mut fields {
        field.offset = offset;
        offset = (field.bytes().end).next_multiple_of(64);
    }
    let layout = StorageLayout {
        bytes: offset,
        fields,
    };
    Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap()
}

/// What a rank of a small mixture-of-experts model holds under tensor
/// parallelism `tp` (rank `t`) and expert parallelism `ep` (rank `e`):
/// queries split by heads, an output projection split by columns, eight
/// experts whose up and gate rows split by channels without expert
/// parallelism, a padded vocabulary
/// split by rows and a replicated norm.
fn moe_rank(tp: u64, t: u64, ep: u64, e: u64) -> Vec<Storage> {
    let (heads, head_dim, hidden) = (8, 4, 16);
    let q_rows = heads * head_dim / tp;
    let q = field(
        "q",
        0,
        &[heads * head_dim, hidden],
        vec![part(t * q_rows, q_rows), whole(hidden)],
        vec![head_dim, 0],
    );
    let o_columns = heads * head_dim / tp;
    let o = field(
        "o",
        0,
        &[hidden, heads * head_dim],
        vec![whole(hidden), part(t * o_columns, o_columns)],
        vec![0, head_dim],
    );
    let (experts, intermediate) = (8, 8);
    let local_experts = experts / ep;
    // An expert layer is partitioned over one group at a time: its
    // channels split over the tensor-parallel ranks without expert
    // parallelism only.
    let (channels, channel) = if ep > 1 { (1, 0) } else { (tp, t) };
    let width = intermediate / channels;
    let up_gate = field(
        "up_gate",
        0,
        &[experts, 2 * intermediate, hidden],
        vec![
            part(e * local_experts, local_experts),
            vec![
                Segment {
                    span: IndexRange::range(channel * width, width),
                    local: 0,
                },
                Segment {
                    span: IndexRange::range(intermediate + channel * width, width),
                    local: width,
                },
            ],
            whole(hidden),
        ],
        vec![1, 1, 0],
    );
    let down = field(
        "down",
        0,
        &[experts, hidden, intermediate],
        vec![
            part(e * local_experts, local_experts),
            whole(hidden),
            part(channel * width, width),
        ],
        vec![1, 0, 1],
    );
    // 50 tokens padded to 52 rows: the last shard ends in padding.
    let vocabulary: u64 = 50;
    let rows = 52 / tp;
    let held = rows.min(vocabulary.saturating_sub(t * rows));
    let mut embedding = field(
        "embedding",
        0,
        &[vocabulary, hidden],
        vec![part(t * rows, held), whole(hidden)],
        vec![1, 0],
    );
    embedding.shape[0] = rows;
    embedding.strides = vec![hidden, 1];
    let norm = field("norm", 0, &[hidden], vec![whole(hidden)], vec![0]);
    vec![
        storage(vec![q]),
        storage(vec![o]),
        storage(vec![up_gate]),
        storage(vec![down]),
        storage(vec![embedding]),
        storage(vec![norm]),
    ]
}

fn gpu(index: usize) -> Gpu {
    [index as u8 + 1; 16]
}

/// Links between `gpus` GPUs as a Transfer Server measures them, with the
/// host's.
fn links(gpus: usize) -> Vec<LinkBandwidth> {
    let mut links = vec![LinkBandwidth {
        link: Link {
            source: LinkEnd::Host,
            destination: LinkEnd::Host,
        },
        bytes_per_second: 50_000_000_000,
    }];
    for source in 0..gpus {
        for target in 0..gpus {
            links.push(LinkBandwidth {
                link: Link {
                    source: LinkEnd::Device { gpu: gpu(source) },
                    destination: LinkEnd::Device { gpu: gpu(target) },
                },
                // A copy within a GPU is faster than one between GPUs.
                bytes_per_second: if source == target {
                    4_000_000_000_000
                } else {
                    400_000_000_000
                },
            });
        }
    }
    links
}

/// The stored bytes of encoded field `field` whose canonical form holds
/// `canonical`: an E4M3 page encoding's, or this test's encoding
/// (`reversed`): elements in reverse order, each byte inverted.
fn encode(field: &Field, canonical: &[u8]) -> Vec<u8> {
    match &field.encoding {
        Encoding::Encoded { name, .. } if name == pages::E4M3_PAGES => {
            pages::encode(field, canonical).unwrap()
        }
        _ => canonical
            .chunks(4)
            .rev()
            .flat_map(|element| element.iter().map(|byte| !byte))
            .collect(),
    }
}

/// The canonical bytes of encoded field `field` whose stored bytes are
/// `stored` ([`encode`]).
fn decode(field: &Field, stored: &[u8]) -> Vec<u8> {
    match &field.encoding {
        Encoding::Encoded { name, .. } if name == pages::E4M3_PAGES => {
            pages::decode(field, stored).unwrap()
        }
        _ => encode(field, stored),
    }
}

/// The bytes of logical element `index` of tensor `tensor` in an element
/// type: what an image holds there.
type Values<'a> = &'a dyn Fn(&str, &[u64], &str) -> Vec<u8>;

/// The bytes of a field holding the logical elements `value` gives, its
/// padding zero; an encoded field stored, unless `canonical`, as its
/// encoding writes the canonical form of them.
fn field_image_of(field: &Field, canonical: bool, value: Values<'_>) -> Vec<u8> {
    if matches!(field.encoding, Encoding::Encoded { .. }) && !canonical {
        return encode(field, &field_image_of(field, true, value));
    }
    let (shape, strides, logical, dtype, element) = match (&field.encoding, canonical) {
        (
            Encoding::Encoded {
                canonical: Some(canonical),
                ..
            },
            true,
        ) => (
            &canonical.shape,
            &canonical.strides,
            &canonical.logical,
            &canonical.dtype,
            canonical.element,
        ),
        _ => (
            &field.shape,
            &field.strides,
            &field.logical,
            &field.dtype,
            field.element,
        ),
    };
    let numel: u64 = shape.iter().product();
    // The bytes from the first element to the last, gaps between rows of
    // a view included (their contents are no field's, left zero).
    let extent = shape
        .iter()
        .zip(strides)
        .map(|(size, stride)| size.saturating_sub(1) * stride)
        .sum::<u64>()
        + 1;
    let mut bytes = vec![0; (extent * element) as usize];
    let mut index = vec![0_u64; shape.len()];
    for _ in 0..numel {
        let held: Option<Vec<u64>> = index
            .iter()
            .enumerate()
            .map(|(dim, local)| {
                logical.segments[dim].iter().find_map(|segment| {
                    segment
                        .locals()
                        .contains(local)
                        .then(|| segment.span.index(local - segment.local))
                })
            })
            .collect();
        if let Some(logical_index) = held {
            let at =
                (index.iter().zip(strides).map(|(i, s)| i * s).sum::<u64>() * element) as usize;
            bytes[at..at + element as usize].copy_from_slice(&value(
                &field.tensor,
                &logical_index,
                dtype,
            ));
        }
        for dim in (0..index.len()).rev() {
            index[dim] += 1;
            if index[dim] < shape[dim] {
                break;
            }
            index[dim] = 0;
        }
    }
    bytes
}

/// An epoch's storages as loading writes them.
fn image(epoch: &Epoch) -> Vec<Vec<Vec<u8>>> {
    image_of(epoch, &element)
}

/// An epoch's storages holding the logical elements `value` gives.
fn image_of(epoch: &Epoch, value: Values<'_>) -> Vec<Vec<Vec<u8>>> {
    epoch
        .ranks
        .iter()
        .map(|rank| {
            rank.storages
                .iter()
                .map(|storage| {
                    let mut bytes = vec![0xAB; storage.layout.padded(GRANULARITY) as usize];
                    for field in &storage.layout.fields {
                        let range = field.bytes();
                        bytes[range.start as usize..range.end as usize]
                            .copy_from_slice(&field_image_of(field, false, value));
                    }
                    bytes
                })
                .collect()
        })
        .collect()
}

/// The target epoch's storages after executing `manifest` on the source
/// epoch's bytes, starting from garbage.
fn apply(request: &Request, manifest: &Manifest) -> Vec<Vec<Vec<u8>>> {
    let source = image(&request.source);
    let mut target: Vec<Vec<Vec<u8>>> = request
        .target
        .ranks
        .iter()
        .map(|rank| {
            rank.storages
                .iter()
                .map(|storage| vec![0xCD; storage.layout.padded(GRANULARITY) as usize])
                .collect()
        })
        .collect();
    let mut stagings: Vec<Vec<u8>> = manifest
        .stagings
        .iter()
        .map(|staging| vec![0xEF; staging.bytes as usize])
        .collect();
    for mapping in &manifest.mappings {
        let from = &request.source.ranks[mapping.source_rank as usize].storages
            [mapping.source_storage as usize];
        let chunk = &from.chunks[mapping.source_chunk as usize];
        let into = &request.target.ranks[mapping.rank as usize].storages[mapping.storage as usize]
            .chunks[mapping.chunk as usize];
        assert_eq!(chunk.key, into.key);
        let bytes = source[mapping.source_rank as usize][mapping.source_storage as usize]
            [chunk.offset as usize..(chunk.offset + chunk.length) as usize]
            .to_vec();
        target[mapping.rank as usize][mapping.storage as usize]
            [into.offset as usize..(into.offset + into.length) as usize]
            .copy_from_slice(&bytes);
    }
    let fields_of = |epoch: &Epoch, rank: u32, conversion: &Conversion| -> Vec<(u32, Field)> {
        conversion
            .fields
            .iter()
            .map(|member| {
                let field = epoch.ranks[rank as usize].storages[member.storage as usize]
                    .layout
                    .fields[member.field as usize]
                    .clone();
                (member.storage, field)
            })
            .collect()
    };
    for conversion in &manifest.encodes {
        let staging = &manifest.stagings[conversion.staging as usize];
        for (storage, field) in fields_of(&request.source, staging.rank, conversion) {
            let range = field.bytes();
            let stored = &source[staging.rank as usize][storage as usize]
                [range.start as usize..range.end as usize];
            let Encoding::Encoded {
                canonical: Some(canonical),
                ..
            } = &field.encoding
            else {
                panic!("an encode converts encoded fields");
            };
            let canonical_bytes = decode(&field, stored);
            let at = canonical.offset as usize;
            stagings[conversion.staging as usize][at..at + canonical_bytes.len()]
                .copy_from_slice(&canonical_bytes);
        }
    }
    for copy in &manifest.copies {
        for row in 0..copy.rows {
            let from = copy.source.offset + row * copy.source_pitch;
            let bytes = match copy.source.space {
                Space::Storage { storage } => source[copy.source.rank as usize][storage as usize]
                    [from as usize..(from + copy.length) as usize]
                    .to_vec(),
                Space::Staging { staging } => stagings[staging as usize]
                    [from as usize..(from + copy.length) as usize]
                    .to_vec(),
            };
            let to = (copy.target.offset + row * copy.target_pitch) as usize;
            match copy.target.space {
                Space::Storage { storage } => target[copy.target.rank as usize][storage as usize]
                    [to..to + bytes.len()]
                    .copy_from_slice(&bytes),
                Space::Staging { staging } => {
                    stagings[staging as usize][to..to + bytes.len()].copy_from_slice(&bytes);
                }
            }
        }
    }
    for conversion in &manifest.decodes {
        let staging = &manifest.stagings[conversion.staging as usize];
        for (storage, field) in fields_of(&request.target, staging.rank, conversion) {
            let Encoding::Encoded {
                canonical: Some(canonical),
                ..
            } = &field.encoding
            else {
                panic!("a decode converts encoded fields");
            };
            let length = canonical.bytes();
            let stored = encode(
                &field,
                &stagings[conversion.staging as usize][length.start as usize..length.end as usize],
            );
            let range = field.bytes();
            target[staging.rank as usize][storage as usize]
                [range.start as usize..range.end as usize]
                .copy_from_slice(&stored);
        }
    }
    for fill in &manifest.fills {
        for row in 0..fill.rows {
            let at = (fill.offset + row * fill.pitch) as usize;
            target[fill.rank as usize][fill.storage as usize][at..at + fill.length as usize]
                .fill(0);
        }
    }
    target
}

/// Assert that every target field holds the bytes loading would write.
fn assert_fields_equal(request: &Request, applied: &[Vec<Vec<u8>>]) {
    assert_fields_hold(request, applied, &image(&request.target));
}

/// Assert that every target field holds the bytes of `expected`, an image
/// of the target epoch.
fn assert_fields_hold(request: &Request, applied: &[Vec<Vec<u8>>], expected: &[Vec<Vec<u8>>]) {
    for (rank, storages) in request.target.ranks.iter().enumerate() {
        for (storage, held) in storages.storages.iter().enumerate() {
            for field in &held.layout.fields {
                // Every element of the field; the gaps of a view are no
                // field's bytes.
                let mut index = vec![0_u64; field.shape.len()];
                for _ in 0..field.numel() {
                    let at = field.address(&index) as usize;
                    let range = at..at + field.element as usize;
                    assert!(
                        applied[rank][storage][range.clone()] == expected[rank][storage][range],
                        "rank {rank} field {} differs at {index:?}",
                        field.tensor
                    );
                    for dim in (0..index.len()).rev() {
                        index[dim] += 1;
                        if index[dim] < field.shape[dim] {
                            break;
                        }
                        index[dim] = 0;
                    }
                }
            }
        }
    }
}

fn epoch(ranks: Vec<(Option<Gpu>, Vec<Storage>)>) -> Epoch {
    Epoch {
        ranks: ranks
            .into_iter()
            .map(|(gpu, storages)| Rank { gpu, storages })
            .collect(),
    }
}

#[test]
fn tensor_parallel_replicas_become_expert_parallel_ranks() {
    // Two replicas of tensor parallelism 2 on GPUs 0..4, then each GPU a
    // data-parallel rank of the four-way expert partition.
    let source = epoch(
        (0..4)
            .map(|index| (Some(gpu(index)), moe_rank(2, index as u64 % 2, 1, 0)))
            .collect(),
    );
    let target = epoch((0..4).map(|rank| (None, moe_rank(1, 0, 4, rank))).collect());
    let request = Request {
        task_ns: 0,
        source,
        target,
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
    // The query rows and the norm each target finds on its GPU are mapped.
    let mapped: BTreeMap<u32, u64> =
        manifest
            .mappings
            .iter()
            .fold(BTreeMap::new(), |mut sum, mapping| {
                let chunk = &request.target.ranks[mapping.rank as usize].storages
                    [mapping.storage as usize]
                    .chunks[mapping.chunk as usize];
                *sum.entry(mapping.rank).or_default() += chunk.length;
                sum
            });
    assert_eq!(mapped.len(), 4);
    // Every span stays inside one chunk on each side, named at its GPU, and
    // the spans write exactly the target bytes the copies write, a strided
    // copy as spans of rows rather than a span per row.
    let spans: Vec<crate::transfer::Span> = manifest
        .bind(&request, &request.source)
        .spans()
        .map(|spanned| spanned.map(|(_, span)| span))
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(
        spans.iter().map(crate::transfer::Span::copied).sum::<u64>(),
        manifest.copied_bytes()
    );
    let rows: u64 = manifest.copies.iter().map(|copy| copy.rows).sum();
    assert!(
        (spans.len() as u64) < rows,
        "{} spans for {rows} rows",
        spans.len()
    );
    // A chunk's GPU, key and offset in its storage, by its key at a GPU.
    let chunk = |region: &Region, epoch: &Epoch, gpus: &[Gpu]| {
        let Region::Tensor {
            key,
            at: Some(Location::Device { gpu }),
        } = region
        else {
            panic!("a span names a chunk at its GPU");
        };
        epoch
            .ranks
            .iter()
            .zip(gpus)
            .enumerate()
            .filter(|(_, (_, held))| *held == gpu)
            .flat_map(|(rank, (held, _))| {
                held.storages
                    .iter()
                    .enumerate()
                    .flat_map(move |(storage, value)| {
                        value.chunks.iter().map(move |chunk| (rank, storage, chunk))
                    })
            })
            .find(|(_, _, chunk)| chunk.key == *key)
            .map(|(rank, storage, chunk)| (rank, storage, chunk.offset, chunk.length))
            .expect("a span names a chunk its rank holds")
    };
    let source_gpus: Vec<Gpu> = request
        .source
        .ranks
        .iter()
        .map(|rank| rank.gpu.unwrap())
        .collect();
    let mut written = BTreeSet::new();
    for span in &spans {
        let extent = |pitch: u64| (span.rows - 1) * pitch + span.bytes;
        let (_, _, _, source_length) = chunk(&span.source, &request.source, &source_gpus);
        assert!(span.source_offset + extent(span.source_pitch) <= source_length);
        let (rank, storage, start, length) =
            chunk(&span.destination, &request.target, &manifest.gpus);
        assert!(span.destination_offset + extent(span.destination_pitch) <= length);
        for row in 0..span.rows {
            let first = start + span.destination_offset + row * span.destination_pitch;
            for byte in first..first + span.bytes {
                assert!(
                    written.insert((rank, storage, byte)),
                    "a byte is written twice"
                );
            }
        }
    }
    let mut expected = BTreeSet::new();
    for copy in &manifest.copies {
        let Space::Storage { storage } = copy.target.space else {
            continue;
        };
        for row in 0..copy.rows {
            let first = copy.target.offset + row * copy.target_pitch;
            for byte in first..first + copy.length {
                expected.insert((copy.target.rank as usize, storage as usize, byte));
            }
        }
    }
    assert_eq!(written, expected);
}

#[test]
fn ranks_take_the_gpus_that_hold_their_experts() {
    // Two expert-parallel ranks on GPUs 0 and 1, then four ranks with
    // tensor-parallel attention and four-way experts on GPUs 0..4: the
    // ranks whose experts GPUs 0 and 1 hold take them.
    let source = epoch(vec![
        (Some(gpu(0)), moe_rank(1, 0, 2, 0)),
        (Some(gpu(1)), moe_rank(1, 0, 2, 1)),
    ]);
    let target = epoch(
        (0..4)
            .map(|rank| (None, moe_rank(4, rank, 4, rank)))
            .collect(),
    );
    let request = Request {
        task_ns: 0,
        source,
        target,
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
    let holder = |rank: usize| manifest.gpus[rank];
    assert!(
        [holder(0), holder(1)].contains(&gpu(0)) && [holder(2), holder(3)].contains(&gpu(1)),
        "{:?}",
        manifest.gpus
    );
    // Each kept GPU maps its rank's experts instead of copying them.
    for rank in 0..4 {
        let on_kept_gpu = [gpu(0), gpu(1)].contains(&holder(rank));
        let experts_mapped = manifest
            .mappings
            .iter()
            .any(|mapping| mapping.rank == rank as u32 && mapping.storage == 2);
        assert_eq!(experts_mapped, on_kept_gpu, "rank {rank}");
    }
}

#[test]
fn running_target_ranks_keep_their_gpus() {
    // The same change with target ranks already running on GPUs 0..4 in
    // order: rank 1, whose experts GPU 0 holds, copies them to GPU 1.
    let source = epoch(vec![
        (Some(gpu(0)), moe_rank(1, 0, 2, 0)),
        (Some(gpu(1)), moe_rank(1, 0, 2, 1)),
    ]);
    let target = epoch(
        (0..4)
            .map(|rank| (Some(gpu(rank as usize)), moe_rank(4, rank, 4, rank)))
            .collect(),
    );
    let request = Request {
        task_ns: 0,
        source,
        target,
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_eq!(manifest.gpus, (0..4).map(gpu).collect::<Vec<_>>());
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
    let experts_mapped = |rank: u32| {
        manifest
            .mappings
            .iter()
            .any(|mapping| mapping.rank == rank && mapping.storage == 2)
    };
    assert!(experts_mapped(0) && !experts_mapped(1));

    let mut partial = request.clone();
    partial.target.ranks[1].gpu = None;
    assert!(Manifest::compute(&partial).is_err());
}

/// Of GPUs on which a rank finds equally many bytes, it takes the one its sources reach
/// fastest: a tie of local bytes is broken by the load of the links into each GPU.
#[test]
fn a_tie_of_local_bytes_goes_to_the_gpu_the_sources_reach_fastest() {
    let holds = || {
        vec![storage(vec![field(
            "weight",
            0,
            &[1024],
            vec![whole(1024)],
            vec![1],
        )])]
    };
    let source = epoch(vec![(Some(gpu(0)), holds())]);
    let target = epoch(vec![(None, holds())]);
    let link = |source: usize, destination: usize, bytes_per_second: u64| LinkBandwidth {
        link: Link {
            source: LinkEnd::Device { gpu: gpu(source) },
            destination: LinkEnd::Device {
                gpu: gpu(destination),
            },
        },
        bytes_per_second,
    };
    // Neither GPU 1 nor GPU 2 holds the weight; GPU 0 reaches GPU 2 four times faster.
    for (slow, fast) in [(1, 2), (2, 1)] {
        let request = Request {
            task_ns: 0,
            source: source.clone(),
            target: target.clone(),
            gpus: vec![gpu(1), gpu(2)],
            bandwidths: Bandwidths {
                links: vec![
                    link(0, slow, 100_000_000_000),
                    link(0, fast, 400_000_000_000),
                ],
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert_eq!(manifest.gpus, [gpu(fast)]);
        assert_fields_equal(&request, &apply(&request, &manifest));
    }
}

#[test]
fn ranks_on_another_host_receive_over_the_links_from_its_gpus() {
    // Two expert-parallel ranks on GPUs 0 and 1 of one host grow to four
    // ranks on GPUs 0..4, GPUs 2 and 3 on another host: that host's
    // Transfer Server measured GPUs 0 and 1 by READ, and GPU 1 over the
    // NVLink fabric too.
    let source = epoch(vec![
        (Some(gpu(0)), moe_rank(1, 0, 2, 0)),
        (Some(gpu(1)), moe_rank(1, 0, 2, 1)),
    ]);
    let target = epoch(
        (0..4)
            .map(|rank| (None, moe_rank(4, rank, 4, rank)))
            .collect(),
    );
    let read = |source: usize, destination: usize, bytes_per_second: u64| LinkBandwidth {
        link: Link {
            source: LinkEnd::Remote {
                endpoint: "10.0.0.1:4100".into(),
                gpu: Some(gpu(source)),
            },
            destination: LinkEnd::Device {
                gpu: gpu(destination),
            },
        },
        bytes_per_second,
    };
    let mut measured = links(4);
    measured.retain(|measured| {
        let host = |end: &LinkEnd| match end {
            LinkEnd::Device { gpu: on } => (0..4)
                .position(|index| gpu(index) == *on)
                .map(|index| index / 2),
            _ => None,
        };
        host(&measured.link.source) == host(&measured.link.destination)
    });
    for destination in [2, 3] {
        measured.push(read(0, destination, 80_000_000_000));
        measured.push(read(1, destination, 80_000_000_000));
    }
    let request = Request {
        task_ns: 0,
        source,
        target,
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: measured.clone(),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
    // The ranks on the other host receive from both source GPUs.
    let remote = [
        LinkEnd::Device { gpu: gpu(2) },
        LinkEnd::Device { gpu: gpu(3) },
    ];
    let received: BTreeSet<LinkEnd> = manifest
        .links
        .iter()
        .filter(|load| remote.contains(&load.target) && load.bytes > 0)
        .map(|load| load.source.clone())
        .collect();
    assert_eq!(
        received,
        BTreeSet::from([
            LinkEnd::Device { gpu: gpu(0) },
            LinkEnd::Device { gpu: gpu(1) }
        ])
    );

    // The fabric's bandwidth stands for a pair also measured by READ.
    let mut fabric = request.clone();
    for destination in [2, 3] {
        fabric.bandwidths.links.push(LinkBandwidth {
            link: Link {
                source: LinkEnd::Device { gpu: gpu(1) },
                destination: LinkEnd::Device {
                    gpu: gpu(destination),
                },
            },
            bytes_per_second: 400_000_000_000,
        });
    }
    let manifest = Manifest::compute(&fabric).unwrap();
    let seconds = |source: usize| {
        manifest
            .links
            .iter()
            .filter(|load| {
                load.source == LinkEnd::Device { gpu: gpu(source) } && remote.contains(&load.target)
            })
            .map(|load| load.seconds * 400e9 / load.bytes as f64)
            .collect::<Vec<_>>()
    };
    assert!(
        seconds(1).iter().all(|scale| (scale - 1.0).abs() < 1e-9),
        "{:?}",
        seconds(1)
    );

    // Without a link from the other host's GPUs, no copy reads them: what
    // only they hold is missing, for the target to load.
    let mut unmeasured = request;
    unmeasured
        .bandwidths
        .links
        .retain(|measured| !matches!(measured.link.source, LinkEnd::Remote { .. }));
    let manifest = Manifest::compute(&unmeasured).unwrap();
    assert!(
        manifest
            .links
            .iter()
            .all(|load| !matches!(load.source, LinkEnd::Remote { .. }))
    );
    assert!(!manifest.missing.is_empty());
    // The other host's GPUs hold what is missing: it is unreachable, not absent.
    assert!(
        manifest
            .missing
            .iter()
            .all(|missing| missing.reason == Reason::Unreachable),
        "{:?}",
        manifest.missing
    );

    // A source that holds none of the target's weights leaves every region absent.
    let mut unheld = unmeasured;
    for rank in &mut unheld.source.ranks {
        rank.storages.clear();
    }
    let manifest = Manifest::compute(&unheld).unwrap();
    assert!(!manifest.missing.is_empty());
    assert!(
        manifest
            .missing
            .iter()
            .all(|missing| missing.reason == Reason::Absent),
        "{:?}",
        manifest.missing
    );
}

/// A `u32` field of `tokens` positions of 8 channels holding `segments`.
fn tokens(tensor: &str, total: u64, segments: Vec<Segment>) -> Field {
    field(tensor, 0, &[total, 8], vec![segments, whole(8)], vec![1, 0])
}

#[test]
fn position_mod_n_and_strided_indices_redistribute() {
    // 32 positions split contiguously over two ranks become position-mod-2
    // shares, and a compressed index of one entry per 4 positions, split
    // contiguously, lies with the positions its entries stand for.
    let contiguous = |rank: u64| {
        vec![
            storage(vec![tokens("kv", 32, part(16 * rank, 16))]),
            storage(vec![tokens("index", 8, part(4 * rank, 4))]),
        ]
    };
    let cyclic = |rank: u64| {
        vec![
            storage(vec![tokens(
                "kv",
                32,
                vec![Segment {
                    span: IndexRange {
                        start: rank,
                        count: 16,
                        step: 2,
                    },
                    local: 0,
                }],
            )]),
            // Entry j stands for position 4j + 1, which lies on rank
            // (4j + 1) mod 2 = 1: rank 0 holds no entry.
            storage(vec![tokens(
                "index",
                8,
                if rank == 1 { part(0, 8) } else { Vec::new() },
            )]),
        ]
    };
    let mut target_ranks = Vec::new();
    for rank in 0..2 {
        let mut storages = cyclic(rank);
        if storages[1].layout.fields[0].logical.segments[0].is_empty() {
            storages.pop();
        }
        target_ranks.push((None, storages));
    }
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), contiguous(0)),
            (Some(gpu(1)), contiguous(1)),
        ]),
        target: epoch(target_ranks),
        gpus: (0..2).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
}

/// The columns `first..first + count` of a `[rows, columns]` matrix as a
/// view of the whole matrix's storage: rows `columns` elements apart, the
/// other columns between them.
fn column_view(rows: u64, columns: u64, first: u64, count: u64) -> Storage {
    let mut view = field(
        "o",
        0,
        &[rows, columns],
        vec![whole(rows), part(first, count)],
        vec![0, 1],
    );
    view.offset = first * view.element;
    view.strides = vec![columns, 1];
    let layout = StorageLayout {
        bytes: rows * columns * view.element,
        fields: vec![view],
    };
    Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap()
}

#[test]
fn column_views_with_gaps_between_rows_redistribute() {
    // Quarters of a matrix's columns, each a view into a storage of the
    // whole matrix, become halves; the gaps are no field's bytes.
    let request = Request {
        task_ns: 0,
        source: epoch(
            (0..4)
                .map(|rank| {
                    (
                        Some(gpu(rank as usize)),
                        vec![column_view(64, 32, 8 * rank, 8)],
                    )
                })
                .collect(),
        ),
        target: epoch(
            (0..2)
                .map(|rank| (None, vec![column_view(64, 32, 16 * rank, 16)]))
                .collect(),
        ),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
}

#[test]
fn borrowed_regions_copy_between_offsets_of_the_same_allocation() {
    let mut source = storage(vec![field("page", 0, &[64], vec![whole(64)], vec![0])]);
    assert_eq!(source.chunks.len(), 1);
    source.chunks[0].storage_offset = 64;
    let mut target = source.clone();
    target.chunks[0].storage_offset = 512;
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), vec![source])]),
        target: epoch(vec![(Some(gpu(0)), vec![target])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: links(1),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    let mut allocation = vec![0_u8; 1_024];
    let expected: Vec<u8> = (0..256).map(|byte| (byte % 251) as u8).collect();
    allocation[64..320].copy_from_slice(&expected);
    for span in manifest.bind(&request, &request.source).spans() {
        let (_, span) = span.unwrap();
        for row in 0..span.rows {
            let source = (span.source_offset + row * span.source_pitch) as usize;
            let target = (span.destination_offset + row * span.destination_pitch) as usize;
            allocation.copy_within(source..source + span.bytes as usize, target);
        }
    }
    assert_eq!(&allocation[512..768], expected.as_slice());
    assert_eq!(&allocation[64..320], expected.as_slice());
}

#[test]
fn mixed_host_and_device_chunks_use_their_physical_links() {
    let mut source = storage(vec![field("page", 0, &[128], vec![whole(128)], vec![0])]);
    source = Storage::paged(source.layout, 256, &|_| Some([3; 32])).unwrap();
    let target = source.clone();
    source.chunks[0].binding = Binding::Local {
        at: Location::Host { numa_node: Some(0) },
    };
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), vec![source])]),
        target: epoch(vec![(Some(gpu(1)), vec![target])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: vec![
                LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Host,
                        destination: LinkEnd::Device { gpu: gpu(1) },
                    },
                    bytes_per_second: 128,
                },
                LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu(0) },
                        destination: LinkEnd::Device { gpu: gpu(1) },
                    },
                    bytes_per_second: 256,
                },
            ],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    let traffic: BTreeMap<_, _> = manifest
        .links
        .iter()
        .map(|load| (load.source.clone(), (load.bytes, load.seconds)))
        .collect();
    assert_eq!(
        traffic,
        BTreeMap::from([
            (LinkEnd::Host, (256, 2.0)),
            (LinkEnd::Device { gpu: gpu(0) }, (256, 1.0))
        ])
    );
    let spans = manifest
        .bind(&request, &request.source)
        .spans()
        .map(|spanned| spanned.map(|(_, span)| span))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        spans.iter().map(crate::transfer::Span::copied).sum::<u64>(),
        512
    );
    assert!(spans.iter().any(|span| matches!(
        span.source,
        Region::Tensor {
            at: Some(Location::Host { numa_node: Some(0) }),
            ..
        }
    )));
    assert!(spans.iter().any(|span| matches!(span.source, Region::Tensor { at: Some(Location::Device { gpu: on }), .. } if on == gpu(0))));
}

#[test]
fn host_staging_round_trip_preserves_borrowed_region_offsets() {
    let mut device = storage(vec![field("page", 0, &[64], vec![whole(64)], vec![0])]);
    device.chunks[0].storage_offset = 64;
    let mut host = device.clone();
    host.chunks[0].storage_offset = 512;
    host.chunks[0].binding = Binding::Local {
        at: Location::Host { numa_node: None },
    };
    for (source, target, from, into) in [
        (
            device.clone(),
            host.clone(),
            LinkEnd::Device { gpu: gpu(0) },
            LinkEnd::Host,
        ),
        (host, device, LinkEnd::Host, LinkEnd::Device { gpu: gpu(0) }),
    ] {
        let request = Request {
            task_ns: 0,
            source: epoch(vec![(Some(gpu(0)), vec![source])]),
            target: epoch(vec![(Some(gpu(0)), vec![target])]),
            gpus: vec![gpu(0)],
            bandwidths: Bandwidths {
                links: vec![LinkBandwidth {
                    link: Link {
                        source: from.clone(),
                        destination: into.clone(),
                    },
                    bytes_per_second: 256,
                }],
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert_eq!(manifest.copied_bytes(), 256);
        assert_eq!(
            manifest.links,
            vec![LinkLoad {
                source: from.clone(),
                target: into,
                bytes: 256,
                seconds: 1.0
            }]
        );
        let spans = manifest
            .bind(&request, &request.source)
            .spans()
            .map(|spanned| spanned.map(|(_, span)| span))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let [span] = spans.as_slice() else {
            panic!("one contiguous page transfer")
        };
        let host_source = from == LinkEnd::Host;
        assert_eq!(
            (span.source_offset, span.destination_offset),
            if host_source { (512, 64) } else { (64, 512) }
        );
        assert_eq!(
            matches!(
                span.source,
                Region::Tensor {
                    at: Some(Location::Host { .. }),
                    ..
                }
            ),
            host_source
        );
        assert_eq!(
            matches!(
                span.destination,
                Region::Tensor {
                    at: Some(Location::Host { .. }),
                    ..
                }
            ),
            !host_source
        );
    }
}

#[test]
fn remote_host_sources_use_the_measured_endpoint_bandwidth() {
    let page = storage(vec![field("page", 0, &[64], vec![whole(64)], vec![0])]);
    let mut sources = Vec::new();
    let mut measured = Vec::new();
    for (endpoint, rate) in [("host-a:4100", 128), ("host-b:4100", 256)] {
        let mut source = page.clone();
        source.chunks[0].binding = Binding::Remote {
            endpoint: endpoint.into(),
            at: Location::Host { numa_node: None },
        };
        sources.push((None, vec![source]));
        measured.push(LinkBandwidth {
            link: Link {
                source: LinkEnd::Remote {
                    endpoint: endpoint.into(),
                    gpu: None,
                },
                destination: LinkEnd::Device { gpu: gpu(0) },
            },
            bytes_per_second: rate,
        });
    }
    let request = Request {
        task_ns: 0,
        source: epoch(sources),
        target: epoch(vec![(Some(gpu(0)), vec![page])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: measured,
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    // Each host carries its share of the page at its bandwidth: 256 bytes over 128 + 256 bytes
    // per second finish in 2/3 s, up to a row of four bytes on the slower READ.
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    let carried: BTreeMap<String, u64> = manifest
        .links
        .iter()
        .map(|load| match &load.source {
            LinkEnd::Remote { endpoint, .. } => (endpoint.clone(), load.bytes),
            other => panic!("a READ from {other:?}"),
        })
        .collect();
    assert_eq!(carried.values().sum::<u64>(), 256);
    assert_eq!(carried.len(), 2, "{carried:?}");
    assert!(
        (manifest.makespan - 2.0 / 3.0).abs() <= 4.0 / 128.0,
        "{}",
        manifest.makespan
    );
    let mut read = BTreeSet::new();
    for span in manifest.bind(&request, &request.source).spans() {
        let (_, span) = span.unwrap();
        let Region::Remote {
            endpoint, region, ..
        } = span.source
        else {
            panic!("remote host READ")
        };
        read.insert(endpoint);
        assert!(matches!(
            *region,
            Region::Tensor {
                at: Some(Location::Host { .. }),
                ..
            }
        ));
    }
    assert_eq!(
        read,
        BTreeSet::from(["host-a:4100".into(), "host-b:4100".into()])
    );
}

/// Ranks on two hosts read the sources at other times and bind them from
/// their own hosts: they compute from the storages both read, in the first
/// reader's order and bindings, and each binds that epoch from its host.
#[test]
fn ranks_on_two_hosts_compute_from_the_sources_both_read() {
    let page = |name: &str| storage(vec![field(name, 0, &[64], vec![whole(64)], vec![0])]);
    let remote = |mut storage: Storage, gpu: Gpu| {
        for chunk in &mut storage.chunks {
            chunk.binding = Binding::Remote {
                endpoint: "host-a:4100".into(),
                at: Location::Device { gpu },
            };
        }
        storage
    };
    // Host A holds GPU 0's storages: its reader binds them locally and
    // read before the second was published; host B's reader reads both
    // from host A's server.
    let first = epoch(vec![(Some(gpu(0)), vec![page("a")])]);
    let second = epoch(vec![(
        Some(gpu(0)),
        vec![remote(page("b"), gpu(0)), remote(page("a"), gpu(0))],
    )]);

    let agreed = first.common([&second]);
    assert_eq!(agreed, first);
    assert!(
        first
            .common([&second])
            .same_storage(&second.common([&first]))
    );

    let reading = second.reading_of(&agreed).unwrap();
    assert!(reading.same_storage(&agreed));
    assert_eq!(reading.ranks[0].storages, vec![remote(page("a"), gpu(0))]);
    assert_eq!(first.reading_of(&agreed).unwrap(), first);
    // A reader that lacks a storage of the manifest cannot bind it.
    assert!(first.reading_of(&second).is_none());
}

#[test]
fn one_gpu_copy_manifest_binds_to_each_submitting_host() {
    let page = storage(vec![field("page", 0, &[64], vec![whole(64)], vec![0])]);
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), vec![page.clone()])]),
        target: epoch(vec![(Some(gpu(1)), vec![page])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let mut remote = request.source.clone();
    for chunk in &mut remote.ranks[0].storages[0].chunks {
        chunk.binding = Binding::Remote {
            endpoint: "source:4100".into(),
            at: Location::Device { gpu: gpu(0) },
        };
    }
    assert!(request.source.same_storage(&remote));
    let manifest = Manifest::compute(&request).unwrap();
    let local_spans = manifest
        .bind(&request, &request.source)
        .spans()
        .map(|spanned| spanned.map(|(_, span)| span))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let remote_spans = manifest
        .bind(&request, &remote)
        .spans()
        .map(|spanned| spanned.map(|(_, span)| span))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        remote_spans
            .iter()
            .map(crate::transfer::Span::copied)
            .sum::<u64>(),
        256
    );
    for (local, remote) in local_spans.iter().zip(&remote_spans) {
        let Region::Remote {
            endpoint, region, ..
        } = &remote.source
        else {
            panic!("the submitting host reads remote bytes")
        };
        assert_eq!(endpoint, "source:4100");
        assert_eq!(**region, local.source);
        assert_eq!(remote.destination, local.destination);
        assert_eq!(
            (
                remote.source_offset,
                remote.destination_offset,
                remote.bytes,
                remote.rows
            ),
            (
                local.source_offset,
                local.destination_offset,
                local.bytes,
                local.rows
            )
        );
    }
    // The same physical GPU remains a zero-copy source even when another
    // computing host describes its transport as remote.
    let local_target = Request {
        task_ns: 0,
        source: remote,
        target: request.source.clone(),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    assert_eq!(Manifest::compute(&local_target).unwrap().copied_bytes(), 0);
}

/// A field stored in this test's encoding, whose canonical form is the
/// affine field itself at offset zero of its group's staging space.
fn encoded(mut field: Field, group: &str) -> Field {
    field.encoding = Encoding::Encoded {
        name: "reversed".into(),
        group: group.into(),
        canonical: Some(Box::new(Canonical {
            offset: 0,
            dtype: field.dtype.clone(),
            element: field.element,
            shape: field.shape.clone(),
            strides: field.strides.clone(),
            logical: field.logical.clone(),
            parameters: serde_json::Value::Null,
        })),
    };
    field
}

#[test]
fn encoded_fields_move_in_canonical_form() {
    // An encoded matrix split by rows over two ranks becomes the whole
    // matrix: each source converts to canonical, the target converts back.
    let rows = |start: u64, count: u64| {
        encoded(
            field(
                "scales",
                0,
                &[64, 16],
                vec![part(start, count), whole(16)],
                vec![1, 0],
            ),
            "scales",
        )
    };
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), vec![storage(vec![rows(0, 32)])]),
            (Some(gpu(1)), vec![storage(vec![rows(32, 32)])]),
        ]),
        target: epoch(vec![(None, vec![storage(vec![rows(0, 64)])])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_eq!(manifest.encodes.len(), 2);
    assert_eq!(manifest.decodes.len(), 1);
    assert!(manifest.mappings.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
    // The receiver holds a complete target plus one gathered source and
    // its canonical form, each rounded to the device's allocation unit.
    assert_eq!(manifest.conversion_bytes(&request, 0, 4096), 3 * 4096);
    // Source gathering and the receiver's canonical copies both consume
    // link bandwidth; each moves the 64-by-16 matrix of four-byte values.
    assert_eq!(
        manifest.links.iter().map(|link| link.bytes).sum::<u64>(),
        2 * 64 * 16 * 4
    );

    // The same encoded region on another GPU moves as it is stored.
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(1)), vec![storage(vec![rows(0, 64)])])]),
        target: epoch(vec![(None, vec![storage(vec![rows(0, 64)])])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.encodes.is_empty() && manifest.decodes.is_empty());
    assert_fields_equal(&request, &apply(&request, &manifest));
}

#[test]
fn stacked_encoded_groups_sharing_a_tensor_name_convert_independently() {
    // Four experts stored in one 3D logical tensor (`[4, 64, 16]`): each expert is its own
    // encoded group within the same storage, all sharing `field.tensor = "experts/data"`.
    // Splitting rows 0..64 into [0..32] and [32..64] (and merging back) must convert each
    // expert's own slice rather than aliasing experts 1..3 onto expert 0.
    let stack = |start: u64, count: u64| {
        let matrix_bytes = count * 16 * 4;
        let fields = (0..4_u64)
            .map(|expert| {
                encoded(
                    field(
                        "experts",
                        expert * matrix_bytes,
                        &[4, 64, 16],
                        vec![part(expert, 1), part(start, count), whole(16)],
                        vec![0, 1, 0],
                    ),
                    &format!("expert-{expert}-{start}-{count}"),
                )
            })
            .collect();
        storage(fields)
    };

    // TP1 -> TP2 (split each expert's rows on a new GPU).
    for start in [0, 32] {
        let request = Request {
            source: epoch(vec![(Some(gpu(0)), vec![stack(0, 64)])]),
            target: epoch(vec![(None, vec![stack(start, 32)])]),
            gpus: vec![gpu(1)],
            bandwidths: Bandwidths {
                links: links(2),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
        assert_eq!(manifest.encodes.len(), 4);
        assert_eq!(manifest.decodes.len(), 4);
        assert_fields_equal(&request, &apply(&request, &manifest));
    }

    // TP2 -> TP1 (join two ranks' halves across all 4 experts).
    let request = Request {
        source: epoch(vec![
            (Some(gpu(0)), vec![stack(0, 32)]),
            (Some(gpu(1)), vec![stack(32, 32)]),
        ]),
        target: epoch(vec![(None, vec![stack(0, 64)])]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: links(3),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
    assert_eq!(manifest.encodes.len(), 8);
    assert_eq!(manifest.decodes.len(), 4);
    assert_fields_equal(&request, &apply(&request, &manifest));
}

#[test]
fn multi_field_encoded_group_sharing_stored_bytes_copies_once_across_gpus() {
    // Models a fused encoded weight (e.g. qkv_proj / gate_up_proj from `engine::storage::manifest`)
    // where multiple logical fields in the same `Encoding::Encoded` group declare the identical
    // stored byte span `[0..total_bytes)` and disjoint canonical offsets. Cross-GPU derivation
    // (e.g. DP 1 -> DP 2) must emit a single non-overlapping stored copy verified by `check_plan`.
    let total_rows = 64_u64;
    let cols = 16_u64;
    let stored_bytes = total_rows * cols * 4;
    let fused_field = |tensor: &str, canonical_offset: u64, rows: u64, canonical: bool| {
        let logical = Logical {
            shape: vec![rows, cols],
            dims: vec!["d0".into(), "d1".into()],
            units: vec![1, 0],
            segments: vec![whole(rows), whole(cols)],
        };
        Field {
            tensor: tensor.into(),
            source: "model".into(),
            dtype: "uint32".into(),
            element: 4,
            offset: 0,
            shape: vec![total_rows, cols],
            strides: vec![cols, 1],
            logical: logical.clone(),
            encoding: Encoding::Encoded {
                name: "reversed".into(),
                group: "fused-qkv".into(),
                canonical: canonical.then(|| {
                    Box::new(Canonical {
                        offset: canonical_offset,
                        dtype: "uint32".into(),
                        element: 4,
                        shape: vec![rows, cols],
                        strides: vec![cols, 1],
                        logical,
                        parameters: serde_json::Value::Null,
                    })
                }),
            },
        }
    };
    let shared_storage = |fields: Vec<Field>| {
        let layout = StorageLayout {
            bytes: stored_bytes,
            fields,
        };
        Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap()
    };
    let qkv = |canonical: bool| {
        let part_bytes = 16 * cols * 4;
        shared_storage(vec![
            fused_field("q_proj", 0, 32, canonical),
            fused_field("k_proj", 2 * part_bytes, 16, canonical),
            fused_field("v_proj", 3 * part_bytes, 16, canonical),
        ])
    };

    // 1. Convertible multi-field group copied from GPU 0 to GPU 1 (DP 1 -> DP 2).
    let request = Request {
        source: epoch(vec![(Some(gpu(0)), vec![qkv(true)])]),
        target: epoch(vec![(Some(gpu(1)), vec![qkv(true)])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&request).unwrap();
    manifest.verify(&request).unwrap();
    assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
    assert!(manifest.encodes.is_empty() && manifest.decodes.is_empty());
    assert_eq!(manifest.copies.len(), 1);
    assert_eq!(manifest.copies[0].source.rank, 0);
    assert_eq!(
        manifest.copies[0].source.space,
        Space::Storage { storage: 0 }
    );
    assert_eq!(manifest.copies[0].source.offset, 0);
    assert_eq!(manifest.copies[0].target.rank, 0);
    assert_eq!(
        manifest.copies[0].target.space,
        Space::Storage { storage: 0 }
    );
    assert_eq!(manifest.copies[0].target.offset, 0);
    assert_eq!(manifest.copies[0].length, stored_bytes);
    assert_eq!(manifest.copies[0].rows, 1);
    assert_eq!(manifest.copied_bytes(), stored_bytes);

    // 2. Non-convertible (`canonical: None`) multi-field group copied across GPUs.
    let opaque_request = Request {
        source: epoch(vec![(Some(gpu(0)), vec![qkv(false)])]),
        target: epoch(vec![(Some(gpu(1)), vec![qkv(false)])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let opaque = Manifest::compute(&opaque_request).unwrap();
    opaque.verify(&opaque_request).unwrap();
    assert!(opaque.missing.is_empty(), "{:?}", opaque.missing);
    assert_eq!(opaque.copies.len(), 1);
    assert_eq!(opaque.copied_bytes(), stored_bytes);

    // 3. Partial source (only matching one field of the shared byte span) is rejected in favor
    //    of the source holding the complete group.
    let partial_source = shared_storage(vec![fused_field("q_proj", 0, 32, true)]);
    let mixed = Request {
        source: epoch(vec![
            (Some(gpu(0)), vec![partial_source]),
            (Some(gpu(1)), vec![qkv(true)]),
        ]),
        target: epoch(vec![(Some(gpu(2)), vec![qkv(true)])]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: links(3),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&mixed).unwrap();
    manifest.verify(&mixed).unwrap();
    assert_eq!(manifest.copies.len(), 1);
    assert_eq!(manifest.copies[0].source.rank, 1);
    assert_eq!(manifest.copied_bytes(), stored_bytes);

    // 4. When no single source span holds every field of the shared target span, a convertible
    //    group falls back to canonical conversion instead of copying an incomplete source.
    let split_fallback = Request {
        source: epoch(vec![
            (
                Some(gpu(0)),
                vec![shared_storage(vec![fused_field("q_proj", 0, 32, true)])],
            ),
            (
                Some(gpu(1)),
                vec![shared_storage(vec![
                    fused_field("k_proj", 2 * 16 * cols * 4, 16, true),
                    fused_field("v_proj", 3 * 16 * cols * 4, 16, true),
                ])],
            ),
        ]),
        target: epoch(vec![(Some(gpu(2)), vec![qkv(true)])]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: links(3),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let fallback = Manifest::compute(&split_fallback).unwrap();
    fallback.verify(&split_fallback).unwrap();
    assert!(fallback.missing.is_empty(), "{:?}", fallback.missing);
    assert_eq!(fallback.decodes.len(), 1);
    assert_eq!(fallback.encodes.len(), 2);
}

/// A tensor a listing lists: `key` at `location`, retained by `epoch` of
/// deployment `model`.
fn listed(key: Key, name: &str, location: Location, epoch: u64) -> TensorListing {
    let scope = crate::Scope {
        deployment: "model".into(),
        group: "model".into(),
        rank: 0,
    };
    TensorListing {
        key,
        name: name.into(),
        scopes: vec![scope.clone()],
        retainers: vec![Retainer { scope, epoch }],
        location,
        storage_bytes: 0,
        dtype: "uint8".into(),
        shape: vec![0],
        access: Sharing::Shared,
        writer: None,
        publisher: epoch,
        private: false,
    }
}

/// A weight manifest's text naming `storages` on the rank's first device,
/// of sources with the digests `fingerprints`.
fn weight_manifest(fingerprints: &[(&str, &str)], storages: &[&Storage]) -> String {
    let fingerprints: BTreeMap<String, String> = fingerprints
        .iter()
        .map(|(source, digest)| (source.to_string(), digest.to_string()))
        .collect();
    let storages: Vec<weights::RetainedStorage> = storages
        .iter()
        .map(|storage| weights::RetainedStorage {
            device: Some(0),
            storage: (*storage).clone(),
        })
        .collect();
    serde_json::json!({
        "version": weights::VERSION,
        "fingerprints": fingerprints,
        "tensors": [],
        "storages": storages,
    })
    .to_string()
}

#[test]
fn a_epochs_weight_manifests_are_sources_on_the_gpus_holding_all_their_chunks() {
    let held = storage(vec![field("w/data", 0, &[256], vec![whole(256)], vec![1])]);
    let partial = storage(vec![field("v/data", 0, &[256], vec![whole(256)], vec![1])]);
    let other = storage(vec![field("u/data", 0, &[256], vec![whole(256)], vec![1])]);
    assert!(held.chunks.len() > 1);
    let ours = [("w", "weights-w"), ("v", "weights-v"), ("u", "weights-u")];
    let manifests: BTreeMap<Key, String> = [
        // Two of epoch 1's ranks name the same storage.
        (Key([1; 32]), weight_manifest(&ours, &[&held, &partial])),
        (Key([2; 32]), weight_manifest(&ours, &[&held])),
        // A storage of another checkpoint holds no bytes this rank needs.
        (
            Key([3; 32]),
            weight_manifest(&[("u", "another")], &[&other]),
        ),
        // Epoch 2's manifest is not epoch 1's.
        (Key([4; 32]), weight_manifest(&ours, &[&other])),
    ]
    .into_iter()
    .collect();
    let host = Location::Host { numa_node: None };
    let device = |index| Location::Device { gpu: gpu(index) };
    let mut tensors = vec![
        listed(Key([1; 32]), weights::NAME, host, 1),
        listed(Key([2; 32]), weights::NAME, host, 1),
        listed(Key([3; 32]), weights::NAME, host, 1),
        listed(Key([4; 32]), weights::NAME, host, 2),
    ];
    // GPU 0 holds every chunk of both storages, GPU 1 all of `held` but
    // not the last chunk of `partial`; the storage of the other checkpoint
    // and epoch 2's lie on GPU 0 too.
    for chunk in &held.chunks {
        tensors.push(listed(chunk.key, "weights", device(0), 1));
        tensors.push(listed(chunk.key, "weights", device(1), 1));
    }
    for (index, chunk) in partial.chunks.iter().enumerate() {
        tensors.push(listed(chunk.key, "weights", device(0), 1));
        if index + 1 < partial.chunks.len() {
            tensors.push(listed(chunk.key, "weights", device(1), 1));
        }
    }
    for chunk in &other.chunks {
        tensors.push(listed(chunk.key, "weights", device(0), 1));
    }
    let mut listing = Listing {
        tensors,
        transfer: Some(TransferListing {
            pid: 1,
            bandwidths: Bandwidths {
                links: links(2),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: None,
            platform: None,
            contexts: Vec::new(),
            tasks: Vec::new(),
        }),
        ..Default::default()
    };
    let fingerprints: weights::Fingerprints = ours.iter().copied().collect();
    let read = |key: Key| Ok::<_, ()>(manifests.get(&key).cloned());

    let sources = weights::sources(&listing, "model", Some(&[1]), &fingerprints, read)
        .unwrap()
        .unwrap();
    let mut on_first = vec![held.clone(), partial.clone()];
    on_first.sort_by_key(|storage| serde_json::to_vec(storage).unwrap());
    assert_eq!(
        sources.epoch,
        Epoch {
            ranks: vec![
                Rank {
                    gpu: Some(gpu(0)),
                    storages: on_first,
                },
                Rank {
                    gpu: Some(gpu(1)),
                    storages: vec![held.clone()],
                },
            ]
        }
    );
    assert_eq!(sources.bandwidths.links, links(2));

    // A coupled reshape can read multiple predecessor epochs. Storage
    // described by the second epoch then becomes an eligible source too.
    let combined = weights::sources(&listing, "model", Some(&[1, 2]), &fingerprints, read)
        .unwrap()
        .unwrap();
    let mut expected = vec![held.clone(), partial, other];
    expected.sort_by_key(|storage| serde_json::to_vec(storage).unwrap());
    assert_eq!(combined.epoch.ranks[0].storages, expected);
    assert_eq!(combined.epoch.ranks[1].storages, vec![held]);

    // Another deployment retains none of them.
    assert!(
        weights::sources(&listing, "other", Some(&[1]), &fingerprints, read)
            .unwrap()
            .is_none()
    );
    // A Transfer Server that measured no link copies nothing, and the
    // weights on each GPU are still its sources, to map in place.
    listing.transfer = None;
    let uncalibrated = weights::sources(&listing, "model", Some(&[1]), &fingerprints, read)
        .unwrap()
        .unwrap();
    assert_eq!(uncalibrated.epoch, sources.epoch);
    assert!(uncalibrated.bandwidths.links.is_empty());
}

#[test]
fn the_keys_retained_on_a_gpu_are_the_shared_tensors_the_selected_epochs_hold_there() {
    let host = Location::Host { numa_node: None };
    let device = |index| Location::Device { gpu: gpu(index) };
    let mut private = listed(Key([5; 32]), "weights", device(0), 1);
    private.access = Sharing::Private;
    let mut elsewhere = listed(Key([6; 32]), "weights", device(0), 1);
    for retainer in &mut elsewhere.retainers {
        retainer.scope.deployment = "other".into();
    }
    let listing = Listing {
        tensors: vec![
            listed(Key([1; 32]), "weights", device(0), 1),
            listed(Key([2; 32]), "weights", device(0), 2),
            // On another GPU, or in host storage: nothing a rank on GPU 0 maps.
            listed(Key([3; 32]), "weights", device(1), 1),
            listed(Key([4; 32]), weights::NAME, host, 1),
            // A tensor its writer keeps private, and one another deployment retains.
            private,
            elsewhere,
        ],
        ..Default::default()
    };

    let keys = |epochs: Option<&[u64]>| {
        let mut keys: Vec<Key> = weights::retained_on(&listing, "model", epochs, gpu(0))
            .into_iter()
            .collect();
        keys.sort();
        keys
    };
    assert_eq!(keys(None), vec![Key([1; 32]), Key([2; 32])]);
    assert_eq!(keys(Some(&[1])), vec![Key([1; 32])]);
    assert_eq!(
        weights::retained_on(&listing, "model", None, gpu(1))
            .into_iter()
            .collect::<Vec<_>>(),
        vec![Key([3; 32])]
    );
    assert!(weights::retained_on(&listing, "absent", None, gpu(0)).is_empty());
}

#[test]
fn unchanged_fields_of_a_packed_weight_storage_remain_transfer_sources() {
    let packed = storage(vec![
        field("w/data", 0, &[128], vec![whole(128)], vec![1]),
        field("v/data", 128, &[128], vec![whole(128)], vec![1]),
    ]);
    let manifest_key = Key([91; 32]);
    let text = weight_manifest(&[("w", "same"), ("v", "previous")], &[&packed]);
    let mut tensors = vec![listed(
        manifest_key,
        weights::NAME,
        Location::Host { numa_node: None },
        1,
    )];
    tensors.extend(
        packed
            .chunks
            .iter()
            .map(|chunk| listed(chunk.key, "weights", Location::Device { gpu: gpu(0) }, 1)),
    );
    let listing = Listing {
        tensors,
        transfer: Some(TransferListing {
            pid: 1,
            bandwidths: Bandwidths {
                links: links(2),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: None,
            platform: None,
            contexts: Vec::new(),
            tasks: Vec::new(),
        }),
        ..Default::default()
    };
    let wanted: weights::Fingerprints = [("w", "same"), ("v", "current")].into_iter().collect();
    let source = weights::sources(&listing, "model", Some(&[1]), &wanted, |_| {
        Ok::<_, ()>(Some(text.clone()))
    })
    .unwrap()
    .unwrap()
    .epoch;
    let request = Request {
        task_ns: 0,
        source,
        target: epoch(vec![(
            None,
            vec![storage(vec![field(
                "w/data",
                0,
                &[128],
                vec![whole(128)],
                vec![1],
            )])],
        )]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    // The changed tensor cannot be supplied under the requested identity.
    assert!(
        request
            .source
            .ranks
            .iter()
            .flat_map(|rank| &rank.storages)
            .flat_map(|storage| &storage.layout.fields)
            .all(|field| field.tensor != "v/data")
    );
}

/// A storage holding rows `start..start + count` of two `u32` tensors of
/// 64 rows by 16 columns, the first at byte 0 and the second at byte
/// `second`, in pages of 1 KiB: 64 bytes a row, 16 rows a page.
fn paged_rows(start: u64, count: u64, second: u64, content: [u8; 32]) -> Storage {
    let rows = |tensor: &str, offset: u64| {
        field(
            tensor,
            offset,
            &[64, 16],
            vec![part(start, count), whole(16)],
            vec![1, 0],
        )
    };
    let fields = vec![rows("first", 0), rows("second", second)];
    let layout = StorageLayout {
        bytes: fields.iter().map(|field| field.bytes().end).max().unwrap(),
        fields,
    };
    Storage::paged(layout, 1024, &|_| Some(content)).unwrap()
}

#[test]
fn a_page_is_keyed_by_what_it_holds_and_where() {
    // Rows 0..32 of both tensors on one rank of two, or all 64 rows on one
    // rank: the first pages hold the same rows of the first tensor at the
    // same positions under both, and the pages past them hold other rows.
    let content = [5; 32];
    let half = paged_rows(0, 32, 2048, content);
    let whole_rows = paged_rows(0, 64, 4096, content);
    let keys =
        |storage: &Storage| -> Vec<Key> { storage.chunks.iter().map(|chunk| chunk.key).collect() };
    let (half, whole_rows) = (keys(&half), keys(&whole_rows));
    assert_eq!((half.len(), whole_rows.len()), (4, 8));
    assert_eq!(half[..2], whole_rows[..2]);
    assert_ne!(half[2], whole_rows[2]);
    // Pages of distinct contents never share a key, nor do the pages of
    // one storage.
    let other = keys(&paged_rows(0, 32, 2048, [6; 32]));
    assert!(half.iter().zip(&other).all(|(one, two)| one != two));
    let distinct: BTreeSet<Key> = half.iter().copied().collect();
    assert_eq!(distinct.len(), 4);
    // Pages of no bytes are refused.
    let empty = StorageLayout {
        bytes: 0,
        fields: Vec::new(),
    };
    assert!(Storage::paged(empty, 0, &|_| Some(content)).is_err());
}

#[test]
fn peer_weight_manifests_bind_remote_chunks_and_plan_over_stated_cross_host_links() {
    use crate::transfer::{RetainedWeights, WeightsManifest};

    let held = storage(vec![field("w/data", 0, &[128], vec![whole(128)], vec![1])]);
    let manifest_key = Key([92; 32]);
    let text = weight_manifest(&[("w", "digest-w")], &[&held]);
    let mut tensors = vec![listed(
        manifest_key,
        weights::NAME,
        Location::Host { numa_node: None },
        1,
    )];
    tensors.extend(
        held.chunks
            .iter()
            .map(|chunk| listed(chunk.key, "weights", Location::Device { gpu: gpu(0) }, 1)),
    );
    let peer = RetainedWeights {
        tensors,
        manifests: vec![WeightsManifest {
            key: manifest_key,
            text,
        }],
    };
    let fingerprints: weights::Fingerprints = [("w", "digest-w")].into_iter().collect();
    let endpoint = "10.0.0.1:4100";
    let source = weights::peer_sources(endpoint, &peer, "model", None, &fingerprints).unwrap();
    assert_eq!(source.ranks.len(), 1);
    assert_eq!(source.ranks[0].gpu, Some(gpu(0)));
    for chunk in &source.ranks[0].storages[0].chunks {
        assert_eq!(
            chunk.binding,
            Binding::Remote {
                endpoint: endpoint.to_owned(),
                at: Location::Device { gpu: gpu(0) },
            }
        );
    }

    // Without cross-host links in `links`, a link at the READ rate the calibration timed into
    // the target lets the planner schedule cross-host copies whose bound spans target
    // `Region::Remote`; a target into which no READ was timed gets none.
    let reads = [ReadBandwidth {
        destination: LinkEnd::Device { gpu: gpu(1) },
        bytes_per_second: 46_000_000_000,
    }];
    let mut measured = Vec::new();
    weights::add_remote_links(&mut measured, &[gpu(0)], &[gpu(2)], &reads);
    assert!(measured.is_empty());
    weights::add_remote_links(&mut measured, &[gpu(0)], &[gpu(1)], &reads);
    assert_eq!(measured.len(), 1);
    assert_eq!(measured[0].bytes_per_second, 46_000_000_000);
    // Calling `add_remote_links` again does not duplicate or overwrite an already-stated link.
    measured[0].bytes_per_second = 400_000_000_000;
    weights::add_remote_links(&mut measured, &[gpu(0)], &[gpu(1)], &reads);
    assert_eq!(measured.len(), 1);
    assert_eq!(measured[0].bytes_per_second, 400_000_000_000);

    let request = Request {
        source,
        target: epoch(vec![(
            Some(gpu(1)),
            vec![storage(vec![field(
                "w/data",
                0,
                &[128],
                vec![whole(128)],
                vec![1],
            )])],
        )]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: measured,
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
    let spans: Vec<_> = manifest
        .bind(&request, &request.source)
        .spans()
        .map(|spanned| spanned.map(|(_, span)| span))
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(spans.len(), held.chunks.len());
    for (span, chunk) in spans.iter().zip(&held.chunks) {
        assert_eq!(
            span.source,
            Region::Remote {
                endpoint: endpoint.to_owned(),
                region: Box::new(Region::Tensor {
                    key: chunk.key,
                    at: Some(Location::Device { gpu: gpu(0) }),
                }),
                transport: hlse::kv::Transport::Nixl,
            }
        );
    }
}
/// A `u32` matrix `tensor` of `rows` rows of 4, held whole.
fn matrix(tensor: &str, rows: u64) -> Field {
    field(
        tensor,
        0,
        &[rows, 4],
        vec![whole(rows), whole(4)],
        vec![1, 0],
    )
}

/// The link from GPU `source` to GPU `target` at `bytes_per_second`.
fn peer(source: usize, target: usize, bytes_per_second: u64) -> LinkBandwidth {
    LinkBandwidth {
        link: Link {
            source: LinkEnd::Device { gpu: gpu(source) },
            destination: LinkEnd::Device { gpu: gpu(target) },
        },
        bytes_per_second,
    }
}

/// GPU `index`'s egress and ingress, and a duplex that never binds: both added.
fn shared(index: usize, egress: u64, ingress: u64) -> EndBandwidth {
    duplexed(index, egress, ingress, egress + ingress)
}

/// GPU `index`'s egress, ingress and duplex.
fn duplexed(index: usize, egress: u64, ingress: u64, duplex: u64) -> EndBandwidth {
    EndBandwidth {
        end: LinkEnd::Device { gpu: gpu(index) },
        egress,
        ingress,
        duplex,
    }
}

/// A block two GPUs hold is divided between them so that both links finish together: 16,000
/// bytes over links of 300 and 100 bytes per second take 40 s, where reading it whole from the
/// faster source, as the earlier greedy choice of one source per block did, takes 53.3 s. With
/// the receiver's ingress stated at 200 bytes per second, the ingress binds: 80 s.
#[test]
fn a_block_several_gpus_hold_is_divided_so_its_links_finish_together() {
    let holder = || vec![storage(vec![matrix("w", 1000)])];
    let mut request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), holder()), (Some(gpu(1)), holder())]),
        target: epoch(vec![(Some(gpu(2)), holder())]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: vec![peer(0, 2, 300), peer(1, 2, 100)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    // The lower bound: the block's bytes over the rates of every link that reaches the target.
    assert!(
        (manifest.makespan - 16_000.0 / 400.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );
    let carried: BTreeMap<LinkEnd, u64> = manifest
        .links
        .iter()
        .map(|load| (load.source.clone(), load.bytes))
        .collect();
    assert_eq!(
        carried,
        BTreeMap::from([
            (LinkEnd::Device { gpu: gpu(0) }, 12_000),
            (LinkEnd::Device { gpu: gpu(1) }, 4_000)
        ])
    );

    request.bandwidths.ends = vec![shared(2, 1_000, 200)];
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 16_000.0 / 200.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );
}

/// The links of one GPU share its egress. GPU 0 holds `a` and `b`, GPU 1 only `a`; GPU 2 needs
/// `a` and GPU 3 needs `b`, 4,000 bytes each, over links of 100 bytes per second and an egress
/// of 100 for each source GPU. `b` must leave GPU 0, which takes 40 s, the lower bound; the
/// solve reads `a` from GPU 1 and meets it. Taking each link as independent, as the earlier
/// greedy choice did, reads `a` from GPU 0 as well (its first source, finishing as early on its
/// own link) and takes 80 s through GPU 0's egress.
#[test]
fn the_links_of_one_gpu_share_its_egress() {
    let a = || matrix("a", 250);
    let b = || matrix("b", 250);
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), vec![storage(vec![a()]), storage(vec![b()])]),
            (Some(gpu(1)), vec![storage(vec![a()])]),
        ]),
        target: epoch(vec![
            (Some(gpu(2)), vec![storage(vec![a()])]),
            (Some(gpu(3)), vec![storage(vec![b()])]),
        ]),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: vec![
                peer(0, 2, 100),
                peer(0, 3, 100),
                peer(1, 2, 100),
                peer(1, 3, 100),
            ],
            ends: vec![shared(0, 100, 1_000), shared(1, 100, 1_000)],
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 40.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );
    let carried: BTreeMap<(LinkEnd, LinkEnd), u64> = manifest
        .links
        .iter()
        .map(|load| ((load.source.clone(), load.target.clone()), load.bytes))
        .collect();
    let device = |index: usize| LinkEnd::Device { gpu: gpu(index) };
    assert_eq!(
        carried,
        BTreeMap::from([
            ((device(1), device(2)), 4_000),
            ((device(0), device(3)), 4_000)
        ])
    );
}

/// A small deterministic generator (xorshift64*), so that the property cases are reproducible.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// The makespan of `loads` under `request`'s rates, as the manifest documentation defines it.
fn makespan_of(request: &Request, loads: &BTreeMap<(LinkEnd, LinkEnd), u64>) -> f64 {
    let rate = |pair: &(LinkEnd, LinkEnd)| {
        request
            .bandwidths
            .links
            .iter()
            .find(|measured| measured.link.source == pair.0 && measured.link.destination == pair.1)
            .map(|measured| measured.bytes_per_second as f64)
            .unwrap()
    };
    let mut longest = 0.0_f64;
    for (pair, bytes) in loads {
        longest = longest.max(*bytes as f64 / rate(pair));
    }
    for stated in &request.bandwidths.ends {
        let leaving: u64 = loads
            .iter()
            .filter(|((from, into), _)| *from == stated.end && from != into)
            .map(|(_, bytes)| bytes)
            .sum();
        let entering: u64 = loads
            .iter()
            .filter(|((from, into), _)| *into == stated.end && from != into)
            .map(|(_, bytes)| bytes)
            .sum();
        longest = longest
            .max(leaving as f64 / stated.egress as f64)
            .max(entering as f64 / stated.ingress as f64)
            .max((leaving + entering) as f64 / stated.duplex as f64);
        // Both directions at once, each at half the duplex (or its own rate, if less) until
        // the shorter ends, then the longer at its own rate.
        let (egress, ingress, duplex) = (
            stated.egress as f64,
            stated.ingress as f64,
            stated.duplex as f64,
        );
        let (inward, outward) = (ingress.min(duplex / 2.0), egress.min(duplex / 2.0));
        let (into, out) = (entering as f64, leaving as f64);
        let phases = if out / outward <= into / inward {
            out / outward + (into - out * inward / outward) / ingress
        } else {
            into / inward + (out - into * outward / inward) / egress
        };
        longest = longest.max(phases);
    }
    longest
}

/// Over random redistributions of whole matrices among four GPUs, each held by a random set of
/// GPUs, with random link rates and random egress and ingress: the manifest writes every target
/// byte, its makespan is that of the loads it states, and no assignment of each block whole to
/// one of its sources (what any choice of one source per block, greedy or not, can reach)
/// finishes earlier, but by the rounding of the division to rows.
#[test]
fn the_division_is_feasible_and_no_whole_assignment_finishes_earlier() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for case in 0..60 {
        let tensors = 1 + random.below(3) as usize;
        let rows: Vec<u64> = (0..tensors).map(|_| 20 + random.below(200)).collect();
        // Each tensor's holders among GPUs 0..4, at least one.
        let holders: Vec<Vec<usize>> = (0..tensors)
            .map(|_| {
                loop {
                    let set: Vec<usize> = (0..4).filter(|_| random.below(2) == 0).collect();
                    if !set.is_empty() {
                        break set;
                    }
                }
            })
            .collect();
        let sources = epoch(
            (0..4)
                .map(|index| {
                    let held: Vec<Storage> = (0..tensors)
                        .filter(|tensor| holders[*tensor].contains(&index))
                        .map(|tensor| storage(vec![matrix(&format!("t{tensor}"), rows[tensor])]))
                        .collect();
                    (Some(gpu(index)), held)
                })
                .filter(|(_, held)| !held.is_empty())
                .collect(),
        );
        // Two target ranks on random distinct GPUs, each packing the tensors it needs into one
        // storage, so that no chunk maps and every block copies.
        let first = random.below(4) as usize;
        let second = (first + 1 + random.below(3) as usize) % 4;
        let mut needs = Vec::new();
        let mut targets = Vec::new();
        for on in [first, second] {
            let wanted: Vec<usize> = (0..tensors).filter(|_| random.below(3) > 0).collect();
            let wanted = if wanted.is_empty() { vec![0] } else { wanted };
            let fields: Vec<Field> = wanted
                .iter()
                .map(|tensor| matrix(&format!("t{tensor}"), rows[*tensor]))
                .collect();
            // A storage longer than its fields: no chunk of it has a source's key.
            let mut layout = storage(fields).layout;
            layout.bytes += GRANULARITY;
            let packed =
                Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap();
            needs.extend(wanted.iter().map(|tensor| (on, *tensor)));
            targets.push((Some(gpu(on)), vec![packed]));
        }
        let mut links = Vec::new();
        for from in 0..4 {
            for into in 0..4 {
                let bytes_per_second = if from == into {
                    2_000
                } else {
                    50 + 50 * random.below(8)
                };
                links.push(peer(from, into, bytes_per_second));
            }
        }
        // Half the GPUs state their ends, a duplex between the larger of egress and ingress
        // and their sum.
        let mut ends = Vec::new();
        for index in 0..4 {
            if random.below(2) == 0 {
                let egress = 100 + 50 * random.below(8);
                let ingress = 100 + 50 * random.below(8);
                let duplex = egress.max(ingress) + random.below(egress.min(ingress) + 1);
                ends.push(duplexed(index, egress, ingress, duplex));
            }
        }
        let request = Request {
            task_ns: 0,
            source: sources,
            target: epoch(targets),
            gpus: (0..4).map(gpu).collect(),
            bandwidths: Bandwidths {
                links,
                ends,
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.missing.is_empty());
        assert_fields_equal(&request, &apply(&request, &manifest));

        let loads: BTreeMap<(LinkEnd, LinkEnd), u64> = manifest
            .links
            .iter()
            .map(|load| ((load.source.clone(), load.target.clone()), load.bytes))
            .collect();
        let stated = makespan_of(&request, &loads);
        assert!(
            (stated - manifest.makespan).abs() <= 1e-9 * stated,
            "case {case}: {stated} != {}",
            manifest.makespan
        );

        // Every whole assignment of the blocks: one holder per needed block.
        let mut best = f64::INFINITY;
        let mut choice = vec![0_usize; needs.len()];
        loop {
            let mut whole: BTreeMap<(LinkEnd, LinkEnd), u64> = BTreeMap::new();
            for ((on, tensor), pick) in needs.iter().zip(&choice) {
                let from = holders[*tensor][*pick];
                *whole
                    .entry((
                        LinkEnd::Device { gpu: gpu(from) },
                        LinkEnd::Device { gpu: gpu(*on) },
                    ))
                    .or_default() += rows[*tensor] * 16;
            }
            best = best.min(makespan_of(&request, &whole));
            let mut position = 0;
            loop {
                if position == choice.len() {
                    break;
                }
                choice[position] += 1;
                if choice[position] < holders[needs[position].1].len() {
                    break;
                }
                choice[position] = 0;
                position += 1;
            }
            if position == choice.len() {
                break;
            }
        }
        // Each cut of a block at a row moves less than a row (16 bytes) from the solve's
        // division, on links and ends of at least 50 bytes per second.
        let rounding = needs.len() as f64 * 16.0 / 50.0;
        assert!(
            manifest.makespan <= best + rounding,
            "case {case}: {} exceeds the best whole assignment's {best}",
            manifest.makespan
        );
    }
}

/// A GPU that sends and receives at once moves both at its duplex, less than its egress and
/// ingress added. GPU 1 needs `p`, which GPUs 0 and 2 hold; GPU 2 needs `q`, which GPUs 1 and 3
/// hold; 4,000 bytes each, links and every egress, ingress and duplex at 100 bytes per second.
/// Each receiver must take its 4,000 bytes through its ingress: 40 s, the lower bound, which
/// leaves a receiver's duplex no room to send. Reading `p` from GPU 2 and `q` from GPU 1, an
/// exchange, finishes as early by links, egress and ingress alone, but moves 8,000 bytes through
/// each exchanging GPU's duplex: 80 s. The solve reads `p` from GPU 0 and `q` from GPU 3.
#[test]
fn a_gpu_sending_and_receiving_at_once_shares_its_duplex() {
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), vec![storage(vec![matrix("p", 250)])]),
            (Some(gpu(1)), vec![storage(vec![matrix("q", 250)])]),
            (Some(gpu(2)), vec![storage(vec![matrix("p", 250)])]),
            (Some(gpu(3)), vec![storage(vec![matrix("q", 250)])]),
        ]),
        target: epoch(vec![
            (Some(gpu(1)), vec![storage(vec![matrix("p", 250)])]),
            (Some(gpu(2)), vec![storage(vec![matrix("q", 250)])]),
        ]),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: vec![
                peer(0, 1, 100),
                peer(2, 1, 100),
                peer(1, 2, 100),
                peer(3, 2, 100),
            ],
            ends: (0..4).map(|index| duplexed(index, 100, 100, 100)).collect(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 40.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );
    let carried: BTreeMap<(LinkEnd, LinkEnd), u64> = manifest
        .links
        .iter()
        .map(|load| ((load.source.clone(), load.target.clone()), load.bytes))
        .collect();
    let device = |index: usize| LinkEnd::Device { gpu: gpu(index) };
    assert_eq!(
        carried,
        BTreeMap::from([
            ((device(0), device(1)), 4_000),
            ((device(3), device(2)), 4_000)
        ])
    );
}

/// Every GPU holds every tensor and every rate is equal: a program of many tied, degenerate
/// vertices. The division is still exact: each target's bytes over its ingress, or over its
/// links from the three other GPUs when no ingress is stated, the lower bound.
#[test]
fn ties_of_equal_rates_and_full_replicas_reach_the_lower_bound() {
    for stated in [false, true] {
        let all = || vec![storage(vec![matrix("a", 300), matrix("b", 300)])];
        let mut layout = storage(vec![matrix("a", 300), matrix("b", 300)]).layout;
        layout.bytes += GRANULARITY;
        let packed = Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap();
        let mut links = Vec::new();
        for from in 0..4 {
            for into in 0..4 {
                links.push(peer(from, into, if from == into { 1_000_000 } else { 100 }));
            }
        }
        let ends = if stated {
            (0..4).map(|index| duplexed(index, 150, 150, 200)).collect()
        } else {
            Vec::new()
        };
        let request = Request {
            task_ns: 0,
            source: epoch((0..4).map(|index| (Some(gpu(index)), all())).collect()),
            target: epoch(vec![
                (Some(gpu(0)), vec![packed.clone()]),
                (Some(gpu(1)), vec![packed]),
            ]),
            gpus: (0..4).map(gpu).collect(),
            bandwidths: Bandwidths {
                links,
                ends,
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
        };
        let manifest = Manifest::compute(&request).unwrap();
        assert_fields_equal(&request, &apply(&request, &manifest));
        // Each target holds both tensors on its own GPU: it copies them over its own link, at
        // a million bytes per second, 9,600 bytes in under 10 ms.
        assert!(manifest.makespan < 0.01, "{stated}: {}", manifest.makespan);
    }
}

/// The program's size follows the sets of links blocks may take, not the blocks: 2,000
/// tensors two GPUs both hold, laid out back to back, make one demand of two links. The solve
/// gives the faster link three quarters of it and the slower one the rest, the share's blocks
/// in order, so the copies merge into one run from each source.
#[test]
fn many_blocks_of_one_set_of_links_make_one_demand() {
    let tensors: Vec<Field> = (0..2_000)
        .map(|index| matrix(&format!("t{index}"), 4))
        .collect();
    let holder = || vec![storage(tensors.clone())];
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), holder()), (Some(gpu(1)), holder())]),
        target: epoch(vec![(Some(gpu(2)), holder())]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: vec![peer(0, 2, 300), peer(1, 2, 100)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 2_000.0 * 64.0 / 400.0).abs() < 1e-6,
        "{}",
        manifest.makespan
    );
    let mut sources: Vec<u32> = manifest
        .copies
        .iter()
        .map(|copy| copy.source.rank)
        .collect();
    sources.sort_unstable();
    assert_eq!(sources, [0, 1]);
}

/// Halves held twice (GPUs 0 and 2 the first, GPUs 1 and 3 the second) become quarters on GPUs
/// 0..4: GPUs 1 and 2 must each receive a quarter, which fixes the makespan, and GPUs 0 and 3
/// hold their quarters themselves. Of the divisions that meet the makespan, the solve takes
/// one that copies those two quarters within their GPUs and moves no more than the two
/// quarters GPUs 1 and 2 need over the links between GPUs.
#[test]
fn bytes_a_gpu_holds_stay_on_it_when_the_makespan_allows() {
    let half = |first: u64| {
        let mut held = matrix("w", 64);
        held.logical.shape = vec![128, 4];
        held.logical.segments[0] = part(first, 64);
        vec![storage(vec![held])]
    };
    let quarter = |index: u64| {
        let mut held = matrix("w", 32);
        held.logical.shape = vec![128, 4];
        held.logical.segments[0] = part(32 * index, 32);
        let mut layout = storage(vec![held]).layout;
        layout.bytes += GRANULARITY;
        vec![Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap()]
    };
    let mut links = Vec::new();
    for from in 0..4 {
        for into in 0..4 {
            links.push(peer(from, into, if from == into { 2_800 } else { 780 }));
        }
    }
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), half(0)),
            (Some(gpu(1)), half(64)),
            (Some(gpu(2)), half(0)),
            (Some(gpu(3)), half(64)),
        ]),
        target: epoch(
            (0..4)
                .map(|index| (Some(gpu(index as usize)), quarter(index)))
                .collect(),
        ),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links,
            ends: (0..4)
                .map(|index| duplexed(index, 810, 778, 1_410))
                .collect(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    // A quarter of 32 rows of 16 bytes into GPU 1, and one into GPU 2, through their ingress,
    // up to a row of rounding on a resource the division fills.
    let least = 512.0 / 778.0;
    assert!(
        manifest.makespan >= least - 1e-9 && manifest.makespan <= least + 16.0 / 778.0,
        "{}",
        manifest.makespan
    );
    let between: u64 = manifest
        .links
        .iter()
        .filter(|load| load.source != load.target)
        .map(|load| load.bytes)
        .sum();
    assert_eq!(between, 2 * 512, "{:?}", manifest.links);
}

/// Every rank computes the manifest itself and binds the same copies, so the division is a
/// function of the request: computed again, from a copy of the request (whose hash maps
/// iterate in another order), the manifest is the same, tied optima included.
#[test]
fn the_same_request_divides_the_same_way() {
    let half = |first: u64| {
        let mut held = matrix("w", 64);
        held.logical.shape = vec![128, 4];
        held.logical.segments[0] = part(first, 64);
        vec![storage(vec![held])]
    };
    let whole_on = |index: usize| (Some(gpu(index)), vec![storage(vec![matrix("w", 128)])]);
    let mut links = Vec::new();
    for from in 0..4 {
        for into in 0..4 {
            links.push(peer(from, into, if from == into { 2_800 } else { 780 }));
        }
    }
    let request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), half(0)),
            (Some(gpu(1)), half(64)),
            (Some(gpu(2)), half(0)),
            (Some(gpu(3)), half(64)),
        ]),
        target: epoch(vec![(None, whole_on(0).1), (None, whole_on(1).1)]),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links,
            ends: (0..4)
                .map(|index| duplexed(index, 810, 778, 1_410))
                .collect(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    // Everything the manifest directs and estimates, but the time computing it took here.
    let divided = |request: &Request| Manifest {
        planning: super::Planning::default(),
        ..Manifest::compute(request).unwrap()
    };
    let first = divided(&request);
    for _ in 0..8 {
        assert_eq!(divided(&request.clone()), first);
    }
}

/// The copies run as one transfer task, which pays its fixed cost once whatever links it
/// copies over: the makespan is that cost and the bandwidth's time, and a request that copies
/// nothing takes no time.
#[test]
fn the_makespan_counts_one_tasks_fixed_cost() {
    let holder = || vec![storage(vec![matrix("w", 1000)])];
    let request = Request {
        task_ns: 500_000_000,
        source: epoch(vec![(Some(gpu(0)), holder()), (Some(gpu(1)), holder())]),
        target: epoch(vec![(Some(gpu(2)), holder())]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: vec![peer(0, 2, 300), peer(1, 2, 100)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert!(
        (manifest.makespan - (0.5 + 40.0)).abs() < 1e-9,
        "{}",
        manifest.makespan
    );

    let mapped = Request {
        source: request.target.clone(),
        ..request
    };
    let manifest = Manifest::compute(&mapped).unwrap();
    assert!(manifest.copies.is_empty());
    assert_eq!(manifest.makespan, 0.0);
}

/// A GPU that sends and receives at once runs each direction at half its duplex until the
/// shorter ends, then the longer at its own rate. GPU 1 receives 4,000 bytes from GPU 0 and
/// sends 3,200 to GPU 2, egress and ingress 100 bytes per second, duplex 160: both directions
/// at 80 until the sending ends at 40 s, then the last 800 bytes in at 100: 48 s, where the
/// duplex alone states 45 and the ingress 40. When GPU 3 holds what GPU 2 needs too, the solve
/// reads it from there and GPU 1 only receives: 40 s.
#[test]
fn a_gpu_sending_and_receiving_at_once_runs_in_phases() {
    let held = |name: &str, rows: u64| vec![storage(vec![matrix(name, rows)])];
    let mut links = Vec::new();
    for from in 0..4 {
        for into in 0..4 {
            links.push(peer(from, into, 1_000));
        }
    }
    let mut request = Request {
        task_ns: 0,
        source: epoch(vec![
            (Some(gpu(0)), held("p", 250)),
            (Some(gpu(1)), held("q", 200)),
        ]),
        target: epoch(vec![
            (Some(gpu(1)), held("p", 250)),
            (Some(gpu(2)), held("q", 200)),
        ]),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links,
            ends: (0..4).map(|index| duplexed(index, 100, 100, 160)).collect(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 48.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );

    request.source.ranks.push(Rank {
        gpu: Some(gpu(3)),
        storages: held("q", 200),
    });
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    assert!(
        (manifest.makespan - 40.0).abs() < 1e-9,
        "{}",
        manifest.makespan
    );
    let device = |index: usize| LinkEnd::Device { gpu: gpu(index) };
    let carried: BTreeMap<(LinkEnd, LinkEnd), u64> = manifest
        .links
        .iter()
        .map(|load| ((load.source.clone(), load.target.clone()), load.bytes))
        .collect();
    assert_eq!(
        carried,
        BTreeMap::from([
            ((device(0), device(1)), 4_000),
            ((device(3), device(2)), 3_200)
        ])
    );
}

/// Rounding the division to whole rows never opens a link the division barely uses. A block
/// of 100 rows of 16 bytes two GPUs hold, over links of 1,000 and 6.036 bytes per second: the
/// division gives the slow link 9.6 bytes, less than a row, so it takes none, and the fast
/// link carries the block, within a row of the least makespan.
#[test]
fn rounding_opens_no_link_for_less_than_a_row() {
    let holder = || vec![storage(vec![matrix("w", 100)])];
    let request = Request {
        task_ns: 0,
        source: epoch(vec![(Some(gpu(0)), holder()), (Some(gpu(1)), holder())]),
        target: epoch(vec![(Some(gpu(2)), holder())]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: vec![peer(0, 2, 1_000_000), peer(1, 2, 6_036)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    let sources: Vec<&LinkEnd> = manifest.links.iter().map(|load| &load.source).collect();
    assert_eq!(sources, [&LinkEnd::Device { gpu: gpu(0) }]);
    let least = 1_600.0 / 1_006_036.0;
    assert!(
        manifest.makespan <= least + 16.0 / 1_000_000.0,
        "{} against {least}",
        manifest.makespan
    );
}

/// What tensor-parallel rank `t` of `tp` holds of a dense layer: the rows of a column-parallel
/// projection and the columns of a row-parallel one, each split evenly.
fn dense_rank(tp: u64, t: u64) -> Vec<Storage> {
    let (rows, columns) = (64, 16);
    let share = rows / tp;
    vec![
        storage(vec![field(
            "up",
            0,
            &[rows, columns],
            vec![part(t * share, share), whole(columns)],
            vec![1, 1],
        )]),
        storage(vec![field(
            "down",
            0,
            &[columns, rows],
            vec![whole(columns), part(t * share, share)],
            vec![1, 1],
        )]),
    ]
}

/// What tensor-parallel rank `t` of `tp` holds of a mixture-of-experts layer whose checkpoint
/// stacks its experts along the first dimension of one tensor: a field per expert, each the
/// expert's rows split evenly, in one storage per expert.
fn stacked_rank(tp: u64, t: u64) -> Vec<Storage> {
    let (experts, rows, columns) = (32, 64, 16);
    let share = rows / tp;
    (0..experts)
        .map(|expert| {
            storage(vec![field(
                "experts",
                0,
                &[experts, rows, columns],
                vec![part(expert, 1), part(t * share, share), whole(columns)],
                vec![1, 1, 1],
            )])
        })
        .collect()
}

/// Every placement of `ranks` ranks on as many GPUs, as each rank's index of its GPU.
fn permutations(ranks: usize) -> Vec<Vec<usize>> {
    if ranks == 0 {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for shorter in permutations(ranks - 1) {
        for position in 0..ranks {
            let mut longer = shorter.clone();
            longer.insert(position, ranks - 1);
            all.push(longer);
        }
    }
    all
}

/// The bytes of one dense rank's regions at tensor degree `tp`.
fn dense_bytes(tp: u64) -> u64 {
    dense_rank(tp, 0)
        .iter()
        .flat_map(|storage| &storage.layout.fields)
        .map(|field| field.shape.iter().product::<u64>() * field.element)
        .sum()
}

/// A change of tensor degree in both directions on one host's four GPUs, the serving ranks on
/// them in an order that puts no target rank on what it reads when the ranks take the GPUs in
/// order: the placement holds the most bytes any placement holds (every permutation counted).
/// From four ranks to eight, the host's four target ranks each find their regions on the GPU of
/// the serving rank whose rows they split, two of them at most; from eight to four, each of the
/// host's two first target ranks finds half of its regions on either GPU of the two serving
/// ranks it joins, the other host's serving ranks lying on GPUs no target rank here takes.
#[test]
fn a_change_of_tensor_degree_places_the_ranks_on_the_gpus_holding_their_rows() {
    let host: Vec<Gpu> = (0..4).map(gpu).collect();
    let on = |shuffled: [usize; 4], rank: usize| if rank < 4 { shuffled[rank] } else { rank };

    let change = |from: u64, to: u64, shuffled: [usize; 4]| Request {
        task_ns: 0,
        source: epoch(
            (0..from as usize)
                .map(|rank| (Some(gpu(on(shuffled, rank))), dense_rank(from, rank as u64)))
                .collect(),
        ),
        target: epoch((0..4).map(|rank| (None, dense_rank(to, rank))).collect()),
        gpus: host.clone(),
        bandwidths: Bandwidths {
            links: links(from.max(4) as usize),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };

    // Four serving ranks on this host to the first four of eight; eight serving ranks, the
    // first four on this host and the others on another host's GPUs, to four on this host.
    for request in [change(4, 8, [2, 0, 3, 1]), change(8, 4, [1, 2, 0, 3])] {
        let costs = Manifest::costs(&request).unwrap();
        let placement = place(&costs).unwrap();
        let best = permutations(4)
            .iter()
            .map(|placement| costs.local_bytes(placement))
            .max()
            .unwrap();
        assert_eq!(costs.local_bytes(&placement), best);
        assert_eq!(best, 2 * dense_bytes(8));
        assert_eq!(costs.local_bytes(&[0, 1, 2, 3]), 0);

        // The manifest takes the same placement.
        let manifest = Manifest::compute(&request).unwrap();
        let taken: Vec<Gpu> = placement.iter().map(|index| host[*index]).collect();
        assert_eq!(manifest.gpus, taken);
        assert_fields_equal(&request, &apply(&request, &manifest));
    }
}

/// The same change of tensor degree over a layer whose experts are stacked in one tensor, each
/// side holding a field per expert of it: each target rank's experts are found on the GPU of
/// the serving rank whose rows they split, every expert of them, and on no other.
#[test]
fn a_change_of_tensor_degree_over_stacked_experts_places_the_ranks_on_their_rows() {
    let host: Vec<Gpu> = (0..4).map(gpu).collect();
    let shuffled = [2, 0, 3, 1];
    let bytes = |tp: u64| -> u64 {
        stacked_rank(tp, 0)
            .iter()
            .flat_map(|storage| &storage.layout.fields)
            .map(|field| field.shape.iter().product::<u64>() * field.element)
            .sum()
    };
    let request = Request {
        task_ns: 0,
        source: epoch(
            (0..4)
                .map(|rank| (Some(gpu(shuffled[rank])), stacked_rank(4, rank as u64)))
                .collect(),
        ),
        target: epoch((0..4).map(|rank| (None, stacked_rank(8, rank))).collect()),
        gpus: host.clone(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };

    let costs = Manifest::costs(&request).unwrap();
    // Target rank r splits the rows of serving rank r / 2, which lies on GPU shuffled[r / 2].
    for (rank, local) in costs.local.iter().enumerate() {
        let expected: Vec<u64> = (0..4)
            .map(|gpu| {
                if gpu == shuffled[rank / 2] {
                    bytes(8)
                } else {
                    0
                }
            })
            .collect();
        assert_eq!(local, &expected, "target rank {rank}");
    }
    let placement = place(&costs).unwrap();
    assert_eq!(costs.local_bytes(&placement), 2 * bytes(8));
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
}

/// Costs that are no entry per rank and GPU, or that leave a rank no GPU, place nothing.
#[test]
fn a_placement_needs_a_gpu_for_each_rank() {
    let costs = Costs {
        local: vec![vec![1, 0], vec![0, 1], vec![1, 1]],
        seconds: vec![vec![0.0, 0.0]; 3],
    };
    assert!(place(&costs).is_err());
    let ragged = Costs {
        local: vec![vec![1, 0], vec![0]],
        seconds: vec![vec![0.0, 0.0]; 2],
    };
    assert!(place(&ragged).is_err());
}

/// Host storage bound to NUMA node 0, holding the `u32` matrix `tensor` of `rows`
/// rows of 4: one chunk per page, every chunk in host storage.
fn hosted(tensor: &str, rows: u64) -> Storage {
    let mut held = storage(vec![matrix(tensor, rows)]);
    for chunk in &mut held.chunks {
        chunk.binding = Binding::Local {
            at: Location::Host { numa_node: Some(0) },
        };
    }
    held
}

/// The link from `source` to `destination` at `bytes_per_second`.
fn link(source: LinkEnd, destination: LinkEnd, bytes_per_second: u64) -> LinkBandwidth {
    LinkBandwidth {
        link: Link {
            source,
            destination,
        },
        bytes_per_second,
    }
}

/// The host-node pool of GPUs `gpus`: both directions of each one's link to host storage, sharing
/// `bytes_per_second`.
fn host_node_pool(gpus: &[usize], bytes_per_second: u64) -> crate::transfer::PoolBandwidth {
    let links = gpus
        .iter()
        .flat_map(|&index| {
            let device = LinkEnd::Device { gpu: gpu(index) };
            [
                Link {
                    source: LinkEnd::Host,
                    destination: device.clone(),
                },
                Link {
                    source: device,
                    destination: LinkEnd::Host,
                },
            ]
        })
        .collect();
    crate::transfer::PoolBandwidth {
        pool: crate::transfer::Pool {
            kind: crate::transfer::PoolKind::HostNode { numa_node: 0 },
            links,
        },
        bytes_per_second,
    }
}

/// Two GPUs on one host NUMA node restore their weights from its memory: 16,000 bytes each over
/// links of 200 bytes per second, which alone take 80 s. The shared host-node interconnect carries
/// both at 320 bytes per second together, so the copies take 32,000 / 320 = 100 s, and a plan that
/// ignored the pool would promise 80 s. With a third GPU on another host node holding both weights
/// in device storage, the
/// division reads over its NVLink egress (100 bytes per second) what the pool cannot carry in
/// time: 32,000 / (320 + 100) s, the lower bound of the two budgets together.
#[test]
fn a_host_node_pool_bounds_the_host_copies_of_both_its_gpus() {
    let host_links = vec![
        link(LinkEnd::Host, LinkEnd::Device { gpu: gpu(0) }, 200),
        link(LinkEnd::Host, LinkEnd::Device { gpu: gpu(1) }, 200),
    ];
    let mut request = Request {
        source: epoch(vec![(
            Some(gpu(5)),
            vec![hosted("a", 1_000), hosted("b", 1_000)],
        )]),
        target: epoch(vec![
            (Some(gpu(0)), vec![storage(vec![matrix("a", 1_000)])]),
            (Some(gpu(1)), vec![storage(vec![matrix("b", 1_000)])]),
        ]),
        gpus: vec![gpu(0), gpu(1)],
        bandwidths: Bandwidths {
            links: host_links.clone(),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let alone = Manifest::compute(&request).unwrap();
    assert!((alone.makespan - 80.0).abs() < 1e-9, "{}", alone.makespan);

    request.bandwidths.pools = vec![host_node_pool(&[0, 1], 320)];
    let pooled = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &pooled));
    assert!(
        (pooled.makespan - 100.0).abs() < 1e-9,
        "{}",
        pooled.makespan
    );

    // GPU 2, on another host node, holds both weights on the device.
    request.source.ranks.push(Rank {
        gpu: Some(gpu(2)),
        storages: vec![
            storage(vec![matrix("a", 1_000)]),
            storage(vec![matrix("b", 1_000)]),
        ],
    });
    request.bandwidths.links = host_links;
    request
        .bandwidths
        .links
        .extend([peer(2, 0, 100), peer(2, 1, 100)]);
    request.bandwidths.ends = vec![shared(2, 100, 1_000)];
    let routed = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &routed));
    let bound = 32_000.0 / 420.0;
    // The division is cut at whole rows of 16 bytes: within a row's time of the bound.
    assert!(
        routed.makespan >= bound - 1e-9 && routed.makespan <= bound + 16.0 / 100.0,
        "{} against {bound}",
        routed.makespan
    );
    let from_host: u64 = routed
        .links
        .iter()
        .filter(|load| load.source == LinkEnd::Host)
        .map(|load| load.bytes)
        .sum();
    assert!(
        from_host as f64 <= 320.0 * routed.makespan + 1e-6,
        "{from_host} bytes cross the host node in {} s",
        routed.makespan
    );
}

/// A share of a link's rate per row width interpolates in the logarithm of the width between
/// timed widths, scales with the row below the narrowest, and keeps the widest's share above it.
#[test]
fn a_row_width_reaches_its_interpolated_share_of_the_link() {
    let rows = crate::transfer::RowBandwidth {
        class: crate::transfer::LinkClass::Peer,
        contiguous: 800,
        rows: vec![(256, 100), (1024, 400), (4096, 720)],
    };
    let close = |width: u64, share: f64| {
        let found = rows.efficiency(width);
        assert!(
            (found - share).abs() < 1e-12,
            "{width}: {found} against {share}"
        );
    };
    close(256, 0.125);
    close(128, 0.0625);
    close(512, 0.125 + 0.5 * (0.5 - 0.125));
    close(1024, 0.5);
    close(4096, 0.9);
    close(1 << 20, 0.9);
    let untimed = crate::transfer::RowBandwidth {
        class: crate::transfer::LinkClass::Peer,
        contiguous: 800,
        rows: Vec::new(),
    };
    assert_eq!(untimed.efficiency(64), 1.0);
}

/// Half of a `[64, 32]` matrix's columns, held compactly by the target, from two sources over
/// links of 400 bytes per second: GPU 0 holds the whole matrix, so its copy is 64 rows of
/// 64 bytes at a pitch of 128, which the host's calibration timed at a quarter of the link's
/// rate; GPU 1 holds the same half compactly, one contiguous copy. Splitting the 4,096 bytes
/// evenly, as rates without row widths would, promises 5.12 s and takes 2,048 · 4 / 400 =
/// 20.5 s over GPU 0's link. The division gives GPU 0 a fifth: 4,096 / (400 / 4 + 400) =
/// 8.19 s, every link's time stated as the time its copies hold it.
#[test]
fn short_rows_hold_their_link_longer_and_the_division_avoids_them() {
    let half = |strides: Vec<u64>, bytes: u64| {
        let mut view = field("o", 0, &[64, 32], vec![whole(64), part(0, 16)], vec![0, 1]);
        view.strides = strides;
        let layout = StorageLayout {
            bytes,
            fields: vec![view],
        };
        Storage::chunked(layout, GRANULARITY, &[1, 2, 4], &|_| Some([3; 32])).unwrap()
    };
    let compact = || half(vec![16, 1], 64 * 16 * 4);
    let request = Request {
        source: epoch(vec![
            (Some(gpu(0)), vec![column_view(64, 32, 0, 32)]),
            (Some(gpu(1)), vec![compact()]),
        ]),
        target: epoch(vec![(Some(gpu(2)), vec![compact()])]),
        gpus: vec![gpu(2)],
        bandwidths: Bandwidths {
            links: vec![peer(0, 2, 400), peer(1, 2, 400)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: vec![crate::transfer::RowBandwidth {
                class: crate::transfer::LinkClass::Peer,
                contiguous: 1_000,
                rows: vec![(64, 250), (4096, 1_000)],
            }],
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    let bound = 4_096.0 / 500.0;
    // Cut at whole rows of 64 bytes: within a row's held time of the bound.
    assert!(
        manifest.makespan >= bound - 1e-9 && manifest.makespan <= bound + 4.0 * 64.0 / 400.0,
        "{} against {bound}",
        manifest.makespan
    );
    for load in &manifest.links {
        let held = if load.source == (LinkEnd::Device { gpu: gpu(0) }) {
            4.0
        } else {
            1.0
        };
        assert!(
            (load.seconds - load.bytes as f64 * held / 400.0).abs() < 1e-9,
            "{load:?}"
        );
    }
}

/// Placing a rank on a GPU costs at least the time its inbound copies take through each pool
/// their links share: the rank's 16 000 bytes from host storage take 80 s over the 200 B/s link
/// alone, and 160 s through a pool that carries 100 B/s.
#[test]
fn a_placement_costs_the_time_through_the_pools_of_its_inbound_links() {
    let mut request = Request {
        source: epoch(vec![(Some(gpu(5)), vec![hosted("a", 1_000)])]),
        target: epoch(vec![(None, vec![storage(vec![matrix("a", 1_000)])])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: vec![link(LinkEnd::Host, LinkEnd::Device { gpu: gpu(0) }, 200)],
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let alone = Manifest::costs(&request).unwrap();
    assert!((alone.seconds[0][0] - 80.0).abs() < 1e-9, "{alone:?}");

    request.bandwidths.pools = vec![host_node_pool(&[0], 100)];
    let pooled = Manifest::costs(&request).unwrap();
    assert!((pooled.seconds[0][0] - 160.0).abs() < 1e-9, "{pooled:?}");
}

/// A matrix split by rows on a host's four GPUs becoming one split by columns on the same GPUs,
/// each target rank kept on its GPU: every GPU sends a quarter of its rows to every other. The
/// spans carry rounds in which each GPU sends to one GPU and receives from one, as many rounds as
/// GPUs other than itself, and the copies applied in their rounds give the target's regions.
/// With no end limit stated, the links all run at once in the bound, and the prediction counts
/// the three rounds one after another.
#[test]
fn spans_between_gpus_carry_permutation_rounds() {
    let (rows, columns) = (64, 16);
    let by_rows = |rank: u64| {
        vec![storage(vec![field(
            "up",
            0,
            &[rows, columns],
            vec![part(rank * rows / 4, rows / 4), whole(columns)],
            vec![1, 1],
        )])]
    };
    let by_columns = |rank: u64| {
        vec![storage(vec![field(
            "up",
            0,
            &[rows, columns],
            vec![whole(rows), part(rank * columns / 4, columns / 4)],
            vec![1, 1],
        )])]
    };
    let request = Request {
        task_ns: 0,
        source: epoch(
            (0..4)
                .map(|rank| (Some(gpu(rank)), by_rows(rank as u64)))
                .collect(),
        ),
        target: epoch(
            (0..4)
                .map(|rank| (Some(gpu(rank)), by_columns(rank as u64)))
                .collect(),
        ),
        gpus: (0..4).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    assert_fields_equal(&request, &apply(&request, &manifest));
    // Each pair carries a quarter of a GPU's rows' quarter: 16 rows of 4 elements.
    let pair_seconds = (16 * 4 * 4) as f64 / 400_000_000_000.0;
    assert!(
        (manifest.bound - pair_seconds).abs() <= 1e-9 * pair_seconds,
        "{manifest:?}"
    );
    assert!(manifest.makespan >= manifest.bound);
    assert!(
        (manifest.predicted - 3.0 * pair_seconds).abs() <= 1e-9 * pair_seconds,
        "{}",
        manifest.predicted
    );

    let device = |region: &Region| match region {
        Region::Tensor {
            at: Some(Location::Device { gpu }),
            ..
        } => Some(*gpu),
        _ => None,
    };
    let mut pairs: BTreeMap<u32, Vec<(Gpu, Gpu)>> = BTreeMap::new();
    let mut previous = 0;
    for spanned in manifest.bind(&request, &request.source).spans() {
        let (round, span) = spanned.unwrap();
        assert!(round >= previous, "rounds do not decrease along the spans");
        previous = round;
        if let (Some(source), Some(target)) = (device(&span.source), device(&span.destination))
            && source != target
        {
            pairs.entry(round).or_default().push((source, target));
        }
    }
    assert_eq!(pairs.len(), 3, "{pairs:?}");
    for (round, pairs) in &pairs {
        let pairs: BTreeSet<(Gpu, Gpu)> = pairs.iter().copied().collect();
        let sources: BTreeSet<Gpu> = pairs.iter().map(|(source, _)| *source).collect();
        let targets: BTreeSet<Gpu> = pairs.iter().map(|(_, target)| *target).collect();
        assert_eq!(sources.len(), pairs.len(), "round {round}: {pairs:?}");
        assert_eq!(targets.len(), pairs.len(), "round {round}: {pairs:?}");
    }
}

#[test]
fn verified_plan_checker_rejects_corrupted_manifests() {
    let (rows, columns) = (64, 16);
    let by_rows = |rank: u64| {
        vec![storage(vec![field(
            "up",
            0,
            &[rows, columns],
            vec![part(rank * rows / 2, rows / 2), whole(columns)],
            vec![1, 1],
        )])]
    };
    let by_columns = |rank: u64| {
        vec![storage(vec![field(
            "up",
            0,
            &[rows, columns],
            vec![whole(rows), part(rank * columns / 2, columns / 2)],
            vec![1, 1],
        )])]
    };
    let request = Request {
        task_ns: 0,
        source: epoch(
            (0..2)
                .map(|rank| (Some(gpu(rank)), by_rows(rank as u64)))
                .collect(),
        ),
        target: epoch(
            (0..2)
                .map(|rank| (Some(gpu(rank)), by_columns(rank as u64)))
                .collect(),
        ),
        gpus: (0..2).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
    };
    let manifest = Manifest::compute(&request).unwrap();
    manifest.verify(&request).unwrap();

    // Duplicate target GPU assignment is rejected.
    let mut dup_gpu = manifest.clone();
    dup_gpu.gpus[1] = dup_gpu.gpus[0];
    assert!(dup_gpu.verify(&request).is_err());

    // Target out-of-bounds offset is rejected.
    let mut oob = manifest.clone();
    oob.copies[0].target.offset += 1 << 20;
    assert!(oob.verify(&request).is_err());

    // Duplicate/overlapping target write is rejected.
    let mut overlap = manifest.clone();
    let extra = overlap.copies[0];
    overlap.copies.push(extra);
    assert!(overlap.verify(&request).is_err());

    // Non-monotonic rounds are rejected.
    let mut bad_rounds = manifest.clone();
    bad_rounds.rounds = crate::transfer::Rounds(vec![1, 1]);
    assert!(bad_rounds.verify(&request).is_err());
}

/// The KV heads and channels of a head of the attention layer of the
/// request contexts below, and the tokens the request holds: the last page
/// of every page size below is partial.
const KV_HEADS: u64 = 4;
const HEAD_DIM: u64 = 8;
const TOKENS: u64 = 150;

/// The heads tensor-parallel rank `rank` of `ranks` holds of [`KV_HEADS`]:
/// its block, or the one head consecutive ranks share when they outnumber
/// the heads.
fn kv_heads(rank: u64, ranks: u64) -> Segment {
    let span = if ranks <= KV_HEADS {
        IndexRange::range(rank * KV_HEADS / ranks, KV_HEADS / ranks)
    } else {
        IndexRange::range(rank / (ranks / KV_HEADS), 1)
    };
    Segment { span, local: 0 }
}

/// The key and value planes of layer 0 of a request of [`TOKENS`] tokens on
/// rank `rank` of `ranks` tensor-parallel ranks, in pages of `per_page`
/// tokens, in bfloat16 or in E4M3: a page holds its keys then its values,
/// and lies in the allocation `side` names, the pages in reverse order of
/// their tokens and apart from one another; an E4M3 page's scales lie in a
/// scale plane of their own.
fn kv_rank(side: u8, rank: u64, ranks: u64, per_page: u64, e4m3: bool) -> Vec<Storage> {
    let heads = kv_heads(rank, ranks);
    let pages = TOKENS.div_ceil(per_page);
    let element = if e4m3 { 1 } else { 2 };
    let entry_bytes = heads.span.count * HEAD_DIM * element;
    let plane = per_page * entry_bytes;
    // Each page from a multiple of 256 bytes, with room between pages.
    let page_bytes = (2 * plane).next_multiple_of(256) + 256;
    let allocation = |plane: u8| {
        let mut key = [0; 32];
        key[..3].copy_from_slice(&[side, rank as u8, plane]);
        Key(key)
    };
    let piece = |key: Key, offset: u64, bytes: u64| pages::Piece {
        key,
        offset,
        bytes,
        binding: Binding::Rank,
    };
    ["keys", "values"]
        .into_iter()
        .enumerate()
        .map(|(index, plane_name)| {
            let index = index as u64;
            let part = pages::Part {
                offset: index * plane,
                per_page,
                entry_bytes,
                fields: vec![pages::EntryField {
                    tensor: format!("kv/0/{plane_name}"),
                    dtype: "bfloat16".into(),
                    element: 2,
                    offset: 0,
                    entry: vec![KV_HEADS, HEAD_DIM],
                    dims: vec!["kv_head".into(), "channel".into()],
                    units: vec![1, 0],
                    held: vec![vec![heads], whole(HEAD_DIM)],
                    strides: vec![HEAD_DIM, 1],
                }],
                scaled: e4m3,
                local: false,
            };
            let page_pieces: Vec<Vec<pages::Piece>> = (0..pages)
                .map(|page| {
                    vec![piece(
                        allocation(0),
                        (pages - 1 - page) * page_bytes + part.offset,
                        plane,
                    )]
                })
                .collect();
            let scales: Vec<pages::Piece> = match e4m3 {
                true => (0..pages)
                    .map(|page| piece(allocation(1 + index as u8), 4 * (pages - 1 - page), 4))
                    .collect(),
                false => Vec::new(),
            };
            let held = pages::PartEntries {
                extent: 4096,
                first: 0,
                entries: TOKENS,
                pages: &page_pieces,
                scales: &scales,
            };
            part.storage(held, "").unwrap()
        })
        .collect()
}

/// A request's planes laid out by `from` (ranks, tokens a page, E4M3)
/// moving into a layout `to`, the source's ranks on the first GPUs.
fn kv_request(from: (u64, u64, bool), to: (u64, u64, bool)) -> Request {
    let gpus = from.0.max(to.0) as usize;
    Request {
        source: epoch(
            (0..from.0)
                .map(|rank| {
                    (
                        Some(gpu(rank as usize)),
                        kv_rank(1, rank, from.0, from.1, from.2),
                    )
                })
                .collect(),
        ),
        target: epoch(
            (0..to.0)
                .map(|rank| (None, kv_rank(2, rank, to.0, to.1, to.2)))
                .collect(),
        ),
        gpus: (0..gpus).map(gpu).collect(),
        bandwidths: Bandwidths {
            links: links(gpus),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    }
}

/// The logical elements an epoch's fields hold as loading writes them, as
/// their canonical forms read them (an E4M3 page's decoded values), by
/// tensor and index.
fn held_values(epoch: &Epoch) -> BTreeMap<(String, Vec<u64>), Vec<u8>> {
    held_values_in(epoch, &image(epoch))
}

/// The logical elements an epoch's fields hold in the storages `images`, as
/// their canonical forms read them, by tensor and index.
fn held_values_in(epoch: &Epoch, images: &[Vec<Vec<u8>>]) -> BTreeMap<(String, Vec<u64>), Vec<u8>> {
    let mut values = BTreeMap::new();
    for (rank, held) in epoch.ranks.iter().enumerate() {
        for (storage, held) in held.storages.iter().enumerate() {
            for field in &held.layout.fields {
                let range = field.bytes();
                let stored = &images[rank][storage][range.start as usize..range.end as usize];
                let (bytes, shape, strides, logical, element) = match &field.encoding {
                    Encoding::Encoded {
                        canonical: Some(canonical),
                        ..
                    } => (
                        decode(field, stored),
                        &canonical.shape,
                        &canonical.strides,
                        &canonical.logical,
                        canonical.element,
                    ),
                    _ => (
                        stored.to_vec(),
                        &field.shape,
                        &field.strides,
                        &field.logical,
                        field.element,
                    ),
                };
                let mut index = vec![0_u64; shape.len()];
                for _ in 0..shape.iter().product::<u64>() {
                    let held: Option<Vec<u64>> = index
                        .iter()
                        .enumerate()
                        .map(|(dim, local)| {
                            logical.segments[dim].iter().find_map(|segment| {
                                segment
                                    .locals()
                                    .contains(local)
                                    .then(|| segment.span.index(local - segment.local))
                            })
                        })
                        .collect();
                    if let Some(logical_index) = held {
                        let at = (index.iter().zip(strides).map(|(i, s)| i * s).sum::<u64>()
                            * element) as usize;
                        let value = bytes[at..at + element as usize].to_vec();
                        let previous =
                            values.insert((field.tensor.clone(), logical_index), value.clone());
                        assert!(
                            previous.is_none_or(|previous| previous == value),
                            "replicas of {} hold other values",
                            field.tensor
                        );
                    }
                    for dim in (0..index.len()).rev() {
                        index[dim] += 1;
                        if index[dim] < shape[dim] {
                            break;
                        }
                        index[dim] = 0;
                    }
                }
            }
        }
    }
    values
}

/// Computes `request`'s manifest, applies it, and asserts that the target
/// holds what the source's fields hold, written in the target's encoding:
/// bfloat16 as the source holds it or decodes it, E4M3 quantized from that
/// by the page scale rule over the target's own pages. Returns the
/// manifest.
fn assert_kv_moves(request: &Request) -> Manifest {
    let manifest = Manifest::compute(request).unwrap();
    assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
    let held = held_values(&request.source);
    let value = |tensor: &str, index: &[u64], _: &str| {
        held.get(&(tensor.to_owned(), index.to_vec()))
            .cloned()
            .unwrap_or_else(|| panic!("no source holds {tensor} {index:?}"))
    };
    let expected = image_of(&request.target, &value);
    assert_fields_hold(request, &apply(request, &manifest), &expected);
    manifest
}

/// Pages of 64 tokens become pages of 32 and pages of 16 pages of 64, the
/// last page of each partial, alone and combined with a change of
/// tensor-parallel ranks that splits, gathers or replicates the heads: the
/// copies of bfloat16 pages are plain strided copies, no conversion.
#[test]
fn pages_of_one_size_map_onto_pages_of_another() {
    for (from, to) in [
        ((1, 64), (1, 32)),
        ((1, 16), (1, 64)),
        ((2, 64), (1, 32)),
        ((1, 16), (2, 64)),
        ((2, 32), (4, 16)),
        ((4, 64), (8, 16)),
        ((8, 16), (2, 64)),
    ] {
        let request = kv_request((from.0, from.1, false), (to.0, to.1, false));
        let manifest = assert_kv_moves(&request);
        assert!(
            manifest.stagings.is_empty() && manifest.encodes.is_empty(),
            "{from:?} into {to:?}"
        );
        // Every target byte of a held token is copied once: two planes of
        // the tokens' heads each target rank holds.
        let held: u64 = (0..to.0).map(|rank| kv_heads(rank, to.0).span.count).sum();
        assert_eq!(
            manifest.copied_bytes(),
            2 * TOKENS * held * HEAD_DIM * 2,
            "{from:?} into {to:?}"
        );
    }
}

/// Bfloat16 pages become E4M3 pages, across page sizes and tensor-parallel
/// layouts: each target page holds the direct quantization of its own
/// tokens and heads by the page scale rule, its scale included.
#[test]
fn bfloat16_pages_quantize_into_e4m3_pages_by_their_page_scale() {
    for (from, to) in [((1, 64), (1, 64)), ((2, 64), (1, 32)), ((1, 16), (2, 64))] {
        let request = kv_request((from.0, from.1, false), (to.0, to.1, true));
        let manifest = assert_kv_moves(&request);
        // The bfloat16 values are the canonical form: copied into the
        // target's staging and quantized there, the sources not converted.
        assert!(manifest.encodes.is_empty());
        assert_eq!(manifest.decodes.len() as u64, 2 * to.0);
        // Direct quantization of the logical values is what the target
        // holds: the bfloat16 source holds them exactly.
        assert_fields_equal(&request, &apply(&request, &manifest));
    }
}

/// E4M3 pages become bfloat16 pages holding their decoded values, and E4M3
/// pages that gather tokens or heads of several source pages (a larger page
/// size, fewer tensor-parallel ranks) hold those values quantized anew over
/// their own pages; E4M3 pages of the same layout copy their bytes, scales
/// included, as they are.
#[test]
fn e4m3_pages_convert_through_their_decoded_values() {
    let request = kv_request((1, 16, true), (2, 64, false));
    let manifest = assert_kv_moves(&request);
    assert_eq!((manifest.encodes.len(), manifest.decodes.len()), (2, 0));

    for (from, to) in [((1, 16), (2, 64)), ((2, 64), (1, 32)), ((2, 32), (2, 64))] {
        let request = kv_request((from.0, from.1, true), (to.0, to.1, true));
        let manifest = assert_kv_moves(&request);
        assert!(!manifest.encodes.is_empty() && !manifest.decodes.is_empty());
    }

    let request = kv_request((2, 32, true), (2, 32, true));
    let manifest = assert_kv_moves(&request);
    assert!(manifest.stagings.is_empty());
    let source = image(&request.source);
    let applied = apply(&request, &manifest);
    for rank in 0..2 {
        for plane in 0..2 {
            let bytes = request.target.ranks[rank].storages[plane].layout.fields[0].bytes();
            let bytes = bytes.start as usize..bytes.end as usize;
            assert_eq!(
                applied[rank][plane][bytes.clone()],
                source[rank][plane][bytes]
            );
        }
    }
}

/// Every logical element the E4M3 page fields of an epoch hold in the
/// storages `images`, by tensor and index: its stored E4M3 byte and the
/// four bytes of the scale of the page holding it.
fn e4m3_held(
    epoch: &Epoch,
    images: &[Vec<Vec<u8>>],
) -> BTreeMap<(String, Vec<u64>), (u8, [u8; 4])> {
    let mut held = BTreeMap::new();
    for (rank, storages) in epoch.ranks.iter().enumerate() {
        for (storage, stored) in storages.storages.iter().enumerate() {
            for field in &stored.layout.fields {
                let Encoding::Encoded {
                    name,
                    canonical: Some(canonical),
                    ..
                } = &field.encoding
                else {
                    continue;
                };
                assert_eq!(name, pages::E4M3_PAGES);
                let per_page =
                    serde_json::from_value::<pages::PageScale>(canonical.parameters.clone())
                        .unwrap()
                        .entries;
                let values: u64 = canonical.shape.iter().product();
                let bytes = &images[rank][storage];
                let mut index = vec![0_u64; canonical.shape.len()];
                for flat in 0..values {
                    let logical: Option<Vec<u64>> = index
                        .iter()
                        .enumerate()
                        .map(|(dim, local)| {
                            canonical.logical.segments[dim].iter().find_map(|segment| {
                                segment
                                    .locals()
                                    .contains(local)
                                    .then(|| segment.span.index(local - segment.local))
                            })
                        })
                        .collect();
                    if let Some(logical) = logical {
                        // The values are row-major, one byte an element; the
                        // scales follow them, one a page.
                        let byte = bytes[(field.offset + flat) as usize];
                        let at = (field.offset + values + 4 * (index[0] / per_page)) as usize;
                        let scale: [u8; 4] = bytes[at..at + 4].try_into().unwrap();
                        let previous = held.insert((field.tensor.clone(), logical), (byte, scale));
                        assert!(
                            previous.is_none_or(|previous| previous == (byte, scale)),
                            "replicas of {} hold other bytes",
                            field.tensor
                        );
                    }
                    for dim in (0..index.len()).rev() {
                        index[dim] += 1;
                        if index[dim] < canonical.shape[dim] {
                            break;
                        }
                        index[dim] = 0;
                    }
                }
            }
        }
    }
    held
}

/// E4M3 pages cut from pages of the source (a smaller page size, more
/// tensor-parallel ranks splitting or replicating the heads, both, or
/// neither) are plain copies, the last page of each partial: no conversion
/// runs, and every token and head a target page holds has the source's E4M3
/// byte under the scale of the source page holding it, so the target's
/// pages decode to the source's values bit for bit.
#[test]
fn e4m3_pages_cut_from_one_source_page_copy_its_bytes_and_scale() {
    for (from, to) in [
        ((1, 64), (1, 32)),
        ((1, 64), (2, 64)),
        ((1, 64), (2, 32)),
        ((2, 32), (4, 16)),
        ((4, 64), (8, 16)),
        ((2, 32), (2, 32)),
    ] {
        let request = kv_request((from.0, from.1, true), (to.0, to.1, true));
        let manifest = Manifest::compute(&request).unwrap();
        assert!(manifest.missing.is_empty(), "{from:?} into {to:?}");
        assert!(
            manifest.stagings.is_empty()
                && manifest.encodes.is_empty()
                && manifest.decodes.is_empty(),
            "{from:?} into {to:?} converts"
        );

        let source = image(&request.source);
        let applied = apply(&request, &manifest);
        let lent = e4m3_held(&request.source, &source);
        let copied = e4m3_held(&request.target, &applied);
        // The target ranks together hold every token of every head of both
        // planes, replicas of a head holding the same bytes.
        assert_eq!(
            copied.len() as u64,
            2 * TOKENS * KV_HEADS * HEAD_DIM,
            "{from:?} into {to:?}"
        );
        for (element, bytes) in &copied {
            assert_eq!(
                Some(bytes),
                lent.get(element),
                "{from:?} into {to:?}: {element:?}"
            );
        }
        let decoded = held_values(&request.source);
        for (element, value) in held_values_in(&request.target, &applied) {
            assert_eq!(Some(&value), decoded.get(&element), "{from:?} into {to:?}");
        }
    }
}

/// The bound copies of a change of page size and heads land in each target
/// page at its address in its allocation, reading each source page at its
/// own: executed on the allocations' bytes with the conversions and fills,
/// the target's pages read back through its page table hold the request's
/// values.
#[test]
fn paged_copies_bind_to_each_page_s_address() {
    for e4m3 in [false, true] {
        let request = kv_request((2, 64, e4m3), (1, 32, e4m3));
        let manifest = Manifest::compute(&request).unwrap();

        // Every allocation's bytes, the source's written through its pages.
        let mut memory: BTreeMap<Key, Vec<u8>> = BTreeMap::new();
        let through = |storage: &Storage, offset: u64| -> (Key, usize) {
            let chunk = storage
                .chunks
                .iter()
                .find(|chunk| chunk.offset <= offset && offset < chunk.offset + chunk.length)
                .unwrap();
            (
                chunk.key,
                (chunk.storage_offset + offset - chunk.offset) as usize,
            )
        };
        for (epoch, written) in [(&request.source, true), (&request.target, false)] {
            let images = image(epoch);
            for (rank, held) in epoch.ranks.iter().enumerate() {
                for (storage, held) in held.storages.iter().enumerate() {
                    let field = held.layout.fields[0].bytes();
                    for offset in field {
                        let (key, at) = through(held, offset);
                        let bytes = memory.entry(key).or_default();
                        if bytes.len() <= at {
                            bytes.resize(at + 1, 0xCD);
                        }
                        if written {
                            bytes[at] = images[rank][storage][offset as usize];
                        }
                    }
                }
            }
        }

        // Conversions run on the staging spaces, around the bound copies.
        let mut stagings: Vec<Vec<u8>> = manifest
            .stagings
            .iter()
            .map(|staging| vec![0xEF; staging.bytes as usize])
            .collect();
        let read_field = |memory: &BTreeMap<Key, Vec<u8>>, storage: &Storage| -> Vec<u8> {
            storage.layout.fields[0]
                .bytes()
                .map(|offset| {
                    let (key, at) = through(storage, offset);
                    memory[&key][at]
                })
                .collect()
        };
        for conversion in &manifest.encodes {
            let staging = &manifest.stagings[conversion.staging as usize];
            let storage = &request.source.ranks[staging.rank as usize].storages
                [conversion.fields[0].storage as usize];
            let field = &storage.layout.fields[0];
            let canonical = decode(field, &read_field(&memory, storage));
            stagings[conversion.staging as usize][..canonical.len()].copy_from_slice(&canonical);
        }
        let region = |memory: &mut BTreeMap<Key, Vec<u8>>, region: &Region| -> Option<Key> {
            let Region::Tensor { key, .. } = region else {
                panic!("a local span names a tensor");
            };
            memory.contains_key(key).then_some(*key)
        };
        for span in manifest.bind(&request, &request.source).spans() {
            let (_, span) = span.unwrap();
            for row in 0..span.rows {
                let from = (span.source_offset + row * span.source_pitch) as usize;
                let into = (span.destination_offset + row * span.destination_pitch) as usize;
                let length = span.bytes as usize;
                let staging_of = |region: &Region| {
                    manifest
                        .stagings
                        .iter()
                        .enumerate()
                        .find(|(index, _)| {
                            matches!(region, Region::Tensor { key, .. }
                                if *key == manifest.staging_key(*index as u32))
                        })
                        .map(|(index, _)| index)
                };
                let bytes = match (region(&mut memory, &span.source), staging_of(&span.source)) {
                    (Some(key), _) => memory[&key][from..from + length].to_vec(),
                    (None, Some(staging)) => stagings[staging][from..from + length].to_vec(),
                    _ => panic!("a span reads neither an allocation nor a staging space"),
                };
                match (
                    region(&mut memory, &span.destination),
                    staging_of(&span.destination),
                ) {
                    (Some(key), _) => {
                        memory.get_mut(&key).unwrap()[into..into + length].copy_from_slice(&bytes);
                    }
                    (None, Some(staging)) => {
                        stagings[staging][into..into + length].copy_from_slice(&bytes);
                    }
                    _ => panic!("a span writes neither an allocation nor a staging space"),
                }
            }
        }
        for conversion in &manifest.decodes {
            let staging = &manifest.stagings[conversion.staging as usize];
            let storage = &request.target.ranks[staging.rank as usize].storages
                [conversion.fields[0].storage as usize];
            let field = &storage.layout.fields[0];
            let Encoding::Encoded {
                canonical: Some(canonical),
                ..
            } = &field.encoding
            else {
                panic!("a decode converts an encoded field");
            };
            let length = canonical.bytes();
            let stored = encode(
                field,
                &stagings[conversion.staging as usize][length.start as usize..length.end as usize],
            );
            for (offset, byte) in field.bytes().zip(stored) {
                let (key, at) = through(storage, offset);
                memory.get_mut(&key).unwrap()[at] = byte;
            }
        }

        // The padding of the last pages is zeroed through the page table.
        for fill in &manifest.fills {
            let storage = &request.target.ranks[fill.rank as usize].storages[fill.storage as usize];
            for row in 0..fill.rows {
                for offset in 0..fill.length {
                    let (key, at) = through(storage, fill.offset + row * fill.pitch + offset);
                    memory.get_mut(&key).unwrap()[at] = 0;
                }
            }
        }

        let held = held_values(&request.source);
        let value = |tensor: &str, index: &[u64], _: &str| {
            held[&(tensor.to_owned(), index.to_vec())].clone()
        };
        let expected = image_of(&request.target, &value);
        for (storage, held) in request.target.ranks[0].storages.iter().enumerate() {
            let field = held.layout.fields[0].bytes();
            let field = field.start as usize..field.end as usize;
            assert_eq!(
                read_field(&memory, held),
                expected[0][storage][field],
                "E4M3 {e4m3}"
            );
        }
    }
}

#[test]
fn all_twelve_topology_edges_tp4_tep4_dp4_dep4_verify_and_reconstruct_bytes() {
    // Models a hybrid GQA + linear-attention + sparse-MoE architecture across all 4 topologies
    // on 4 GPUs:
    // - TP4  (tp=4, ep=1): tensor-sharded projections + TP-sharded experts + overlapping auxiliary
    //   fused layout (`w_lin`, holding all 4 ranks' shared gate/up slices interleaved) retained on
    //   each rank beside `fused_in`.
    // - TEP4 (tp=4, ep=4): tensor-sharded projections + auxiliary `w_lin`, expert-parallel full-
    //   width experts (1/4 of experts per rank).
    // - DP4  (tp=1, ep=1): 4 independent single-rank full replicas (each GPU plans on its own).
    // - DEP4 (tp=1, ep=4): replicated dense projections (`tp=1`), expert-parallel full-width
    //   experts across all 4 GPUs in one coordinated manifest.
    //
    // Exercises replicated KV heads (`num_kv_heads = 2 < TP = 4`), padded repeated
    // `shared_expert_gate` rows, overlapping multi-storage sources on the same GPU, 2D column-
    // sharded projections, and encoded stacked MoE experts across all 12 directed topology edges.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Topology {
        Tp4,
        Tep4,
        Dp4,
        Dep4,
    }

    let hidden = 16_u64;
    let head_dim = 8_u64;
    let num_heads = 8_u64;
    let num_kv_heads = 2_u64; // < TP = 4 -> replicated across rank pairs (0,1) and (2,3)
    let lin_k_width = 8_u64;
    let lin_v_width = 16_u64;
    let lin_channels = 2 * lin_k_width + lin_v_width;
    let num_experts = 8_u64;
    let expert_inter = 16_u64;
    let gate_stride = 4_u64;
    let shared_inter = 16_u64;

    let bf16_field = |tensor: &str, shape: &[u64], segments: Vec<Vec<Segment>>| -> Field {
        let local: Vec<u64> = segments
            .iter()
            .map(|segs| {
                segs.iter()
                    .map(|s| s.local + s.span.count)
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let mut strides = vec![1; local.len()];
        for dim in (0..local.len().saturating_sub(1)).rev() {
            strides[dim] = strides[dim + 1] * local[dim + 1];
        }
        Field {
            tensor: tensor.into(),
            source: "model".into(),
            dtype: "bfloat16".into(),
            element: 2,
            offset: 0,
            shape: local,
            strides,
            logical: Logical {
                shape: shape.to_vec(),
                dims: (0..shape.len()).map(|d| format!("axis{d}")).collect(),
                units: vec![0; shape.len()],
                segments,
            },
            encoding: Encoding::Affine,
        }
    };

    let one_chunk_storage = |fields: Vec<Field>| -> Storage {
        let mut placed = Vec::with_capacity(fields.len());
        let mut offset = 0_u64;
        for mut f in fields {
            f.offset = offset;
            offset = f.bytes().end;
            placed.push(f);
        }
        let layout = StorageLayout {
            bytes: offset,
            fields: placed,
        };
        let mut d = crate::key::Digest::new(b"topo-12-edge-weight");
        d.number(offset);
        for f in &layout.fields {
            d.text(&f.tensor);
            d.number(f.offset);
            d.numbers(&f.shape);
            if let Encoding::Encoded { name, group, .. } = &f.encoding {
                d.text(name);
                d.text(group);
            }
            for segs in &f.logical.segments {
                for s in segs {
                    d.numbers(&[s.span.start, s.span.count, s.local]);
                }
            }
        }
        Storage {
            chunks: vec![Chunk {
                offset: 0,
                length: offset,
                key: crate::Key(d.finish()),
                storage_offset: 0,
                binding: Binding::Rank,
            }],
            layout,
        }
    };

    let encoded_experts_storage = |tensor: &str,
                                   expert_range: std::ops::Range<u64>,
                                   col_start: u64,
                                   col_count: u64,
                                   total_cols: u64,
                                   is_up_gate: bool|
     -> Storage {
        let mut fields = Vec::new();
        let rows_per_expert = if is_up_gate { 2 * col_count } else { hidden };
        let cols_per_expert = if is_up_gate { hidden } else { col_count };
        let matrix_bytes = rows_per_expert * cols_per_expert * 4;
        let logical_shape = if is_up_gate {
            vec![num_experts, 2 * total_cols, hidden]
        } else {
            vec![num_experts, hidden, total_cols]
        };
        let mut offset = 0_u64;
        for expert in expert_range {
            let segments = if is_up_gate {
                vec![
                    part(expert, 1),
                    vec![
                        Segment {
                            span: IndexRange::range(total_cols + col_start, col_count),
                            local: 0,
                        },
                        Segment {
                            span: IndexRange::range(col_start, col_count),
                            local: col_count,
                        },
                    ],
                    whole(hidden),
                ]
            } else {
                vec![part(expert, 1), whole(hidden), part(col_start, col_count)]
            };
            let logical = Logical {
                shape: logical_shape.clone(),
                dims: vec!["expert".into(), "row".into(), "col".into()],
                units: vec![0, 0, 0],
                segments,
            };
            let group = format!("{tensor}-e{expert}-c{col_start}+{col_count}");
            let canonical = Canonical {
                offset: 0,
                shape: vec![1, rows_per_expert, cols_per_expert],
                strides: vec![rows_per_expert * cols_per_expert, cols_per_expert, 1],
                logical: logical.clone(),
                dtype: "uint32".into(),
                element: 4,
                parameters: serde_json::Value::Null,
            };
            fields.push(Field {
                tensor: tensor.into(),
                source: "model".into(),
                dtype: "uint32".into(),
                element: 4,
                offset,
                shape: vec![rows_per_expert, cols_per_expert],
                strides: vec![cols_per_expert, 1],
                logical,
                encoding: Encoding::Encoded {
                    name: "reversed".into(),
                    group,
                    canonical: Some(Box::new(canonical)),
                },
            });
            offset += matrix_bytes;
        }
        let layout = StorageLayout {
            bytes: offset,
            fields,
        };
        let mut d = crate::key::Digest::new(b"topo-12-edge-experts");
        d.text(tensor);
        d.number(offset);
        for f in &layout.fields {
            if let Encoding::Encoded { group, .. } = &f.encoding {
                d.text(group);
            }
        }
        Storage {
            chunks: vec![Chunk {
                offset: 0,
                length: offset,
                key: crate::Key(d.finish()),
                storage_offset: 0,
                binding: Binding::Rank,
            }],
            layout,
        }
    };

    let rank_storages = |topo: Topology, rank: u64| -> Vec<Storage> {
        let (tp, tp_rank, ep, ep_rank) = match topo {
            Topology::Tp4 => (4_u64, rank, 1_u64, 0_u64),
            Topology::Tep4 => (4_u64, rank, 4_u64, rank),
            Topology::Dp4 => (1_u64, 0_u64, 1_u64, 0_u64),
            Topology::Dep4 => (1_u64, 0_u64, 4_u64, rank),
        };
        let expert_tp = if ep == 1 { tp } else { 1 };
        let expert_tp_rank = if ep == 1 { tp_rank } else { 0 };
        let mut out = Vec::new();

        // 1. GQA `qkv_gate`: interleaved `[Q | Gate]` + replicated KV heads when `tp > num_kv_heads`.
        let heads_per_rank = num_heads / tp;
        let q_start_head = tp_rank * heads_per_rank;
        let q_segs: Vec<Segment> = (0..heads_per_rank)
            .map(|i| {
                let h = q_start_head + i;
                Segment {
                    span: IndexRange::range(h * 2 * head_dim, head_dim),
                    local: i * head_dim,
                }
            })
            .collect();
        let g_segs: Vec<Segment> = (0..heads_per_rank)
            .map(|i| {
                let h = q_start_head + i;
                Segment {
                    span: IndexRange::range(h * 2 * head_dim + head_dim, head_dim),
                    local: i * head_dim,
                }
            })
            .collect();
        let (kv_start, kv_count) = if tp <= num_kv_heads {
            let per = num_kv_heads / tp;
            (tp_rank * per * head_dim, per * head_dim)
        } else {
            let replicas = tp / num_kv_heads;
            ((tp_rank / replicas) * head_dim, head_dim)
        };
        out.push(one_chunk_storage(vec![
            bf16_field(
                "attn.q_proj",
                &[num_heads * 2 * head_dim, hidden],
                vec![q_segs, whole(hidden)],
            ),
            bf16_field(
                "attn.q_proj",
                &[num_heads * 2 * head_dim, hidden],
                vec![g_segs, whole(hidden)],
            ),
            bf16_field(
                "attn.k_proj",
                &[num_kv_heads * head_dim, hidden],
                vec![part(kv_start, kv_count), whole(hidden)],
            ),
            bf16_field(
                "attn.v_proj",
                &[num_kv_heads * head_dim, hidden],
                vec![part(kv_start, kv_count), whole(hidden)],
            ),
        ]));

        // 2. Column-sharded `o_proj`.
        let q_width = num_heads * head_dim;
        let local_q = q_width / tp;
        out.push(one_chunk_storage(vec![bf16_field(
            "attn.o_proj",
            &[hidden, q_width],
            vec![whole(hidden), part(tp_rank * local_q, local_q)],
        )]));

        // 3. Linear-attention `in_proj` + `out_proj`.
        let lk = lin_k_width / tp;
        let lv = lin_v_width / tp;
        let qkv_segs = if tp == 1 {
            whole(lin_channels)
        } else {
            vec![
                Segment {
                    span: IndexRange::range(tp_rank * lk, lk),
                    local: 0,
                },
                Segment {
                    span: IndexRange::range(lin_k_width + tp_rank * lk, lk),
                    local: lk,
                },
                Segment {
                    span: IndexRange::range(2 * lin_k_width + tp_rank * lv, lv),
                    local: 2 * lk,
                },
            ]
        };
        out.push(one_chunk_storage(vec![
            bf16_field(
                "lin.in_proj_qkv",
                &[lin_channels, hidden],
                vec![qkv_segs, whole(hidden)],
            ),
            bf16_field(
                "lin.in_proj_z",
                &[lin_v_width, hidden],
                vec![part(tp_rank * lv, lv), whole(hidden)],
            ),
        ]));
        out.push(one_chunk_storage(vec![bf16_field(
            "lin.out_proj",
            &[hidden, lin_v_width],
            vec![whole(hidden), part(tp_rank * lv, lv)],
        )]));

        // 4. SparseMoE `fused_in` (router + repeated `shared_expert_gate` + TP-sharded shared
        //    gate/up) + `shared_down`.
        let local_shared = shared_inter / tp;
        let shared_start = tp_rank * local_shared;
        let mut fused_fields = Vec::new();
        fused_fields.push(bf16_field(
            "mlp.gate",
            &[num_experts, hidden],
            vec![whole(num_experts), whole(hidden)],
        ));
        for _ in 0..gate_stride {
            fused_fields.push(bf16_field(
                "mlp.shared_expert_gate",
                &[1, hidden],
                vec![whole(1), whole(hidden)],
            ));
        }
        fused_fields.push(bf16_field(
            "mlp.shared_expert.gate_proj",
            &[shared_inter, hidden],
            vec![part(shared_start, local_shared), whole(hidden)],
        ));
        fused_fields.push(bf16_field(
            "mlp.shared_expert.up_proj",
            &[shared_inter, hidden],
            vec![part(shared_start, local_shared), whole(hidden)],
        ));
        out.push(one_chunk_storage(fused_fields));

        // On TP4/TEP4 ranks, retain an overlapping auxiliary layout (like `RouteLin`'s `w_lin`)
        // that interleaves every TP rank's `[shared_gate_r, shared_up_r]` in the same storage.
        if tp == 4 {
            let mut aux_fields = Vec::new();
            aux_fields.push(bf16_field(
                "mlp.gate",
                &[num_experts, hidden],
                vec![whole(num_experts), whole(hidden)],
            ));
            for _ in 0..gate_stride {
                aux_fields.push(bf16_field(
                    "mlp.shared_expert_gate",
                    &[1, hidden],
                    vec![whole(1), whole(hidden)],
                ));
            }
            for r in 0..4_u64 {
                let r_start = r * local_shared;
                aux_fields.push(bf16_field(
                    "mlp.shared_expert.gate_proj",
                    &[shared_inter, hidden],
                    vec![part(r_start, local_shared), whole(hidden)],
                ));
                aux_fields.push(bf16_field(
                    "mlp.shared_expert.up_proj",
                    &[shared_inter, hidden],
                    vec![part(r_start, local_shared), whole(hidden)],
                ));
            }
            out.push(one_chunk_storage(aux_fields));
        }

        out.push(one_chunk_storage(vec![bf16_field(
            "mlp.shared_expert.down_proj",
            &[hidden, shared_inter],
            vec![whole(hidden), part(shared_start, local_shared)],
        )]));

        // 5. Encoded stacked MoE experts (`up_gate` & `down`), sharded along TP or EP.
        let experts_per_rank = num_experts / ep;
        let expert_range = ep_rank * experts_per_rank..(ep_rank + 1) * experts_per_rank;
        let col_count = expert_inter / expert_tp;
        let col_start = expert_tp_rank * col_count;
        out.push(encoded_experts_storage(
            "mlp.experts.gate_up_proj",
            expert_range.clone(),
            col_start,
            col_count,
            expert_inter,
            true,
        ));
        out.push(encoded_experts_storage(
            "mlp.experts.down_proj",
            expert_range,
            col_start,
            col_count,
            expert_inter,
            false,
        ));

        out
    };

    let build_source = |topo: Topology| -> Epoch {
        epoch(
            (0..4)
                .map(|r| (Some(gpu(r)), rank_storages(topo, r as u64)))
                .collect(),
        )
    };

    let sample_links = || {
        let mut ls = Vec::new();
        for s in 0..4 {
            for d in 0..4 {
                ls.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu(s) },
                        destination: LinkEnd::Device { gpu: gpu(d) },
                    },
                    bytes_per_second: if s == d {
                        3_500_000_000_000
                    } else {
                        780_000_000_000 + ((s * 7 + d * 13) as u64) * 1_000_000_000
                    },
                });
            }
        }
        ls
    };
    let sample_ends = || {
        (0..4)
            .map(|i| EndBandwidth {
                end: LinkEnd::Device { gpu: gpu(i) },
                egress: 823_000_000_000,
                ingress: 823_000_000_000,
                duplex: 1_480_000_000_000,
            })
            .collect::<Vec<_>>()
    };

    let topologies = [Topology::Tp4, Topology::Tep4, Topology::Dp4, Topology::Dep4];
    let mut edge_count = 0_usize;
    for &src in &topologies {
        let source = build_source(src);
        for &dst in &topologies {
            if src == dst {
                continue;
            }
            edge_count += 1;
            if dst == Topology::Dp4 {
                // DP4 starts 4 independent 1-rank engines, one pinned to each GPU.
                for g in 0..4 {
                    let target = epoch(vec![(Some(gpu(g)), rank_storages(Topology::Dp4, 0))]);
                    let req = Request {
                        source: source.clone(),
                        target,
                        gpus: vec![gpu(g)],
                        bandwidths: Bandwidths {
                            links: sample_links(),
                            ends: sample_ends(),
                            reads: Vec::new(),
                            pools: Vec::new(),
                            rows: Vec::new(),
                        },
                        task_ns: 0,
                    };
                    let manifest = Manifest::compute(&req)
                        .unwrap_or_else(|err| panic!("edge {src:?} -> DP4(gpu={g}) failed: {err}"));
                    manifest.verify(&req).unwrap();
                    assert!(
                        manifest.missing.is_empty(),
                        "edge {src:?} -> DP4(gpu={g}) missing: {:?}",
                        manifest.missing
                    );
                    let actual = apply(&req, &manifest);
                    assert_fields_equal(&req, &actual);
                    for span in manifest.bind(&req, &req.source).spans() {
                        span.expect("every bound span must resolve");
                    }
                }
            } else {
                let target = epoch(
                    (0..4)
                        .map(|r| (Some(gpu(r)), rank_storages(dst, r as u64)))
                        .collect(),
                );
                let req = Request {
                    source: source.clone(),
                    target,
                    gpus: (0..4).map(gpu).collect(),
                    bandwidths: Bandwidths {
                        links: sample_links(),
                        ends: sample_ends(),
                        reads: Vec::new(),
                        pools: Vec::new(),
                        rows: Vec::new(),
                    },
                    task_ns: 0,
                };
                let manifest = Manifest::compute(&req)
                    .unwrap_or_else(|err| panic!("edge {src:?} -> {dst:?} failed: {err}"));
                manifest.verify(&req).unwrap();
                assert!(
                    manifest.missing.is_empty(),
                    "edge {src:?} -> {dst:?} missing: {:?}",
                    manifest.missing
                );
                let actual = apply(&req, &manifest);
                assert_fields_equal(&req, &actual);
                for span in manifest.bind(&req, &req.source).spans() {
                    span.expect("every bound span must resolve");
                }
            }
        }
    }
    assert_eq!(edge_count, 12);
}

#[test]
fn strided_coalescing_and_interleaved_mappings_preserve_plan_verification() {
    // 1. Pre-existing 3D strided incompatibility from `for_each_region_run`:
    //    Target `[2, 4, 4]` (row-major, element=4).
    //    - Source 0 holds `[:, 0:1, :]` -> emits `rows=2, target_pitch=16*4` (`[0, 80)`).
    //    - Source 1 holds `[0:1, 1:4, :]` with non-contiguous source stride `8` on axis 1
    //      -> emits `rows=3, source_pitch=8*4, target_pitch=4*4` (`[16, 64)`).
    //    - Source 2 holds `[1:2, 1:4, :]` contiguously.
    //    The two multi-row copies are byte-disjoint but have incompatible pitches (64 vs 16 with
    //    delta = 16 % 16 == 0); `merge_copies` must decompose the smaller multi-row copy so
    //    `check_plan` accepts the plan and bytes match exactly.
    let target_field = field(
        "t3d",
        0,
        &[2, 4, 4],
        vec![whole(2), whole(4), whole(4)],
        vec![0, 0, 0],
    );
    let src0 = field(
        "t3d",
        0,
        &[2, 4, 4],
        vec![whole(2), part(0, 1), whole(4)],
        vec![0, 0, 0],
    );
    let src1 = Field {
        tensor: "t3d".into(),
        source: "model".into(),
        dtype: "uint32".into(),
        element: 4,
        offset: 0,
        shape: vec![1, 3, 4],
        strides: vec![24, 8, 1],
        logical: Logical {
            shape: vec![2, 4, 4],
            dims: vec!["d0".into(), "d1".into(), "d2".into()],
            units: vec![0, 0, 0],
            segments: vec![part(0, 1), part(1, 3), whole(4)],
        },
        encoding: Encoding::Affine,
    };
    let src2 = field(
        "t3d",
        0,
        &[2, 4, 4],
        vec![part(1, 1), part(1, 3), whole(4)],
        vec![0, 0, 0],
    );
    let req_3d = Request {
        source: epoch(vec![(
            Some(gpu(0)),
            vec![
                storage(vec![src0]),
                storage(vec![src1]),
                storage(vec![src2]),
            ],
        )]),
        target: epoch(vec![(Some(gpu(1)), vec![storage(vec![target_field])])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest_3d = Manifest::compute(&req_3d).unwrap();
    manifest_3d.verify(&req_3d).unwrap();
    assert!(manifest_3d.missing.is_empty());
    assert_fields_equal(&req_3d, &apply(&req_3d, &manifest_3d));

    // 2. Multi-row padding `Fill` coexisting with a target-contiguous source-strided `Copy`:
    //    Target `[2, 4, 4]` padded along axis 1 to `[2, 5, 4]` (last row of each outer slice is
    //    zero padding -> `Fill` with `rows=2, pitch=20*4`), while Source 1 supplies `[0:1, 1:4, :]`
    //    with `source_pitch=8*4, target_pitch=4*4` inside the fill's bounding box.
    let mut padded_target = field(
        "t3d_pad",
        0,
        &[2, 4, 4],
        vec![whole(2), whole(4), whole(4)],
        vec![0, 0, 0],
    );
    padded_target.shape = vec![2, 5, 4];
    padded_target.strides = vec![20, 4, 1];
    let pad_src0 = field(
        "t3d_pad",
        0,
        &[2, 4, 4],
        vec![whole(2), part(0, 1), whole(4)],
        vec![0, 0, 0],
    );
    let pad_src1 = Field {
        tensor: "t3d_pad".into(),
        source: "model".into(),
        dtype: "uint32".into(),
        element: 4,
        offset: 0,
        shape: vec![1, 3, 4],
        strides: vec![24, 8, 1],
        logical: Logical {
            shape: vec![2, 4, 4],
            dims: vec!["d0".into(), "d1".into(), "d2".into()],
            units: vec![0, 0, 0],
            segments: vec![part(0, 1), part(1, 3), whole(4)],
        },
        encoding: Encoding::Affine,
    };
    let pad_src2 = field(
        "t3d_pad",
        0,
        &[2, 4, 4],
        vec![part(1, 1), part(1, 3), whole(4)],
        vec![0, 0, 0],
    );
    let req_pad = Request {
        source: epoch(vec![(
            Some(gpu(0)),
            vec![
                storage(vec![pad_src0]),
                storage(vec![pad_src1]),
                storage(vec![pad_src2]),
            ],
        )]),
        target: epoch(vec![(Some(gpu(1)), vec![storage(vec![padded_target])])]),
        gpus: vec![gpu(1)],
        bandwidths: Bandwidths {
            links: links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest_pad = Manifest::compute(&req_pad).unwrap();
    manifest_pad.verify(&req_pad).unwrap();
    assert!(manifest_pad.missing.is_empty());
    assert!(!manifest_pad.fills.is_empty());
    assert_fields_equal(&req_pad, &apply(&req_pad, &manifest_pad));

    // 3. Interleaved affine field (`nested_order() == None`, non-aliasing) spanning two chunks
    //    where chunk 0 has a matching source key on the same GPU and chunk 1 does not: chunk 0
    //    must be unmapped so the whole-field copy does not overlap a read-only `Mapping`.
    //    With `shape = [2, 2, 32]` and `strides = [2, 5, 4]`, `(2*i + 5*k + 4*j) mod 4` takes the
    //    four distinct residues `{0, 2, 1, 3}` for `(i, k) in {0,1}x{0,1}`, so all 128 elements
    //    have distinct addresses while dim 1 (`stride = 5`) interleaves with dim 2 (`span = 127`).
    let interleaved = Field {
        tensor: "interleaved".into(),
        source: "model".into(),
        dtype: "uint32".into(),
        element: 4,
        offset: 0,
        shape: vec![2, 2, 32],
        strides: vec![2, 5, 4],
        logical: Logical {
            shape: vec![2, 2, 32],
            dims: vec!["d0".into(), "d1".into(), "d2".into()],
            units: vec![0, 0, 0],
            segments: vec![whole(2), whole(2), whole(32)],
        },
        encoding: Encoding::Affine,
    };
    let total_bytes = interleaved.bytes().end;
    assert!(total_bytes > GRANULARITY);
    let shared_chunk_key = crate::Key([0x42; 32]);
    let target_storage = Storage {
        layout: StorageLayout {
            bytes: total_bytes,
            fields: vec![interleaved.clone()],
        },
        chunks: vec![
            Chunk {
                offset: 0,
                length: GRANULARITY,
                key: shared_chunk_key,
                storage_offset: 0,
                binding: Binding::Rank,
            },
            Chunk {
                offset: GRANULARITY,
                length: total_bytes - GRANULARITY,
                key: crate::Key([0x99; 32]),
                storage_offset: 0,
                binding: Binding::Rank,
            },
        ],
    };
    let source_storage = Storage {
        layout: StorageLayout {
            bytes: total_bytes,
            fields: vec![interleaved],
        },
        chunks: vec![
            Chunk {
                offset: 0,
                length: GRANULARITY,
                key: shared_chunk_key,
                storage_offset: 0,
                binding: Binding::Rank,
            },
            Chunk {
                offset: GRANULARITY,
                length: total_bytes - GRANULARITY,
                key: crate::Key([0x77; 32]),
                storage_offset: 0,
                binding: Binding::Rank,
            },
        ],
    };
    let req_interleaved = Request {
        source: epoch(vec![(Some(gpu(0)), vec![source_storage])]),
        target: epoch(vec![(Some(gpu(0)), vec![target_storage])]),
        gpus: vec![gpu(0)],
        bandwidths: Bandwidths {
            links: links(1),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
    };
    let manifest_interleaved = Manifest::compute(&req_interleaved).unwrap();
    manifest_interleaved.verify(&req_interleaved).unwrap();
    assert!(manifest_interleaved.mappings.is_empty());
    assert!(manifest_interleaved.missing.is_empty());
    assert_fields_equal(
        &req_interleaved,
        &apply(&req_interleaved, &manifest_interleaved),
    );
}
