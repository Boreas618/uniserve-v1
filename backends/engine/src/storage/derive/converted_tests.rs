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
            bandwidths: storage::protocol::Bandwidths {
                links: links.clone(),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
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
            let (from, at, bytes) = (read.offset as usize, read.at as usize, read.bytes as usize);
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
        task_ns: 0,
        bandwidths: storage::protocol::Bandwidths {
            links,
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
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

/// A predecessor may use an encoding this engine cannot read. The daemon must receive
/// the failure even when the names of all the affected fields exceed a control frame.
#[test]
fn the_daemon_receives_a_large_weight_conversion_failure() {
    use proto::request::wire::{EngineState, FromEngine, State, from_engine};
    use service::{Connection, Message};

    let directory = tempfile::tempdir().unwrap();
    let checkpoint = checkpoint(directory.path());
    let whole = stack(&checkpoint, 0, 64);
    let half = stack(&checkpoint, 0, 32);
    let count = 128;
    let name = "w".repeat(FromEngine::MAX_BYTES / count / half.regions.len());
    let rank = |device: u8, key: &WeightKey| {
        let storages = (0..count)
            .map(|index| {
                let record =
                    storage::key::device_weight(&storage::Key([index as u8; 32]), &gpu(device));
                let mut weight = storage(key, record).unwrap();
                for field in &mut weight.layout.fields {
                    field.tensor = format!("{index}.{}.{name}", field.tensor);
                    if let Encoding::Encoded { name, group, .. } = &mut field.encoding {
                        *group = format!("{index}.{group}");
                        if device == 0 {
                            *name = "unknown".to_owned();
                        }
                    }
                }
                weight
            })
            .collect();
        Rank {
            gpu: Some(gpu(device)),
            storages,
        }
    };
    let request = Request {
        source: Epoch {
            ranks: vec![rank(0, &whole)],
        },
        target: Epoch {
            ranks: vec![rank(1, &half)],
        },
        gpus: vec![gpu(1)],
        bandwidths: storage::protocol::Bandwidths {
            links: all_links(2),
            ..Default::default()
        },
        task_ns: 0,
    };
    let manifest = Manifest::compute(&request).unwrap();
    let Err(error) = crate::storage::derive::part((&request, &manifest), 0, count) else {
        panic!("the source encoding cannot be converted");
    };
    let (mut engine, mut daemon) = Connection::pair().unwrap();
    engine
        .deliver(&FromEngine {
            kind: Some(from_engine::Kind::State(State {
                state: EngineState::Failed as i32,
                error: error.to_string(),
                ..Default::default()
            })),
        })
        .unwrap();
    let Some(from_engine::Kind::State(state)) = daemon.recv_next::<FromEngine>().unwrap().kind
    else {
        panic!("the daemon must receive the failed state");
    };
    assert_eq!(
        state.error,
        "the copy manifest covers 128 weights without a conversion. The first is on rank 0 in storage 0 with 2 fields"
    );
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
        bandwidths: storage::protocol::Bandwidths {
            links: all_links(target_gpu + 1),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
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

/// Each expert is a separate encoding group. After a tensor degree change, the bytes of every
/// projection shard must match a direct checkpoint load, including interleaved rows and padding.
#[test]
fn stacked_experts_derive_each_shard_from_other_degrees_and_layouts() {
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
        let load_up_gate = |col_start: usize, width: usize, layout: Layout| {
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
                layout,
                &shape,
            )
        };

        let load_down = |col_start: usize, width: usize, layout: Layout| {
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
                layout,
                &shape,
            )
        };

        // Use the checkpoint as the reference for each shard to detect symmetric conversion errors.
        let interleaved = Rows::Interleaved { block: 8 };
        let blocked = |column_major| Tiles::Blocked {
            rows: 64,
            columns: 32,
            width: 8,
            column_major,
        };
        // Each projection's layout below two ranks, and the layouts it is held in above them.
        let projections = [
            (
                up_gate_layout,
                vec![Layout::new(interleaved, blocked(false))],
            ),
            (down_layout, vec![Layout::new(Rows::Stored, blocked(true))]),
            (
                Layout::new(Rows::Shuffled { gated: false }, Tiles::Swizzled),
                vec![
                    Layout::new(Rows::Stored, Tiles::SwizzledK),
                    Layout::new(Rows::Stored, Tiles::Swizzled),
                ],
            ),
        ];
        for (projection, (standard, layouts)) in projections.into_iter().enumerate() {
            for &layout in &layouts {
                let shards = |degree: usize| {
                    let width = inter / degree;
                    let order = if degree <= 2 {
                        standard
                    } else {
                        layout.padded(1, 16)
                    };
                    (0..degree)
                        .map(|rank| {
                            let (key, bytes) = if projection == 0 {
                                load_up_gate(rank * width, width, order)
                            } else {
                                load_down(rank * width, width, order)
                            };
                            (rank as u8, key, bytes)
                        })
                        .collect::<Vec<_>>()
                };
                let degrees = [1, 2, 4, 8].map(shards);
                for pair in degrees.windows(2) {
                    // One rank and two ranks both hold the standard layout, whichever layout the
                    // larger degrees hold, so that pair is checked once a projection.
                    if pair[0].len() == 1 && layout != layouts[0] {
                        continue;
                    }
                    for (source, target) in [(&pair[0], &pair[1]), (&pair[1], &pair[0])] {
                        for (rank, key, bytes) in target {
                            assert_converted_bytes(
                                source,
                                source.len() as u8,
                                key,
                                bytes,
                                &format!(
                                    "projection {projection} TP{} -> TP{} rank {rank}",
                                    source.len(),
                                    target.len()
                                ),
                            );
                        }
                    }
                }
            }
        }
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
        bandwidths: storage::protocol::Bandwidths {
            links: all_links(2),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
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
        bandwidths: storage::protocol::Bandwidths {
            links: all_links(3),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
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
            let (from, at, bytes) = (read.offset as usize, read.at as usize, read.bytes as usize);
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

    let load_range = |expert_start: usize, expert_count: usize, col_start: usize, width: usize| {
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
        bandwidths: storage::protocol::Bandwidths {
            links: all_links(4),
            ends: Vec::new(),
            reads: Vec::new(),
            pools: Vec::new(),
            rows: Vec::new(),
        },
        task_ns: 0,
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

/// End-to-end pure-CPU validation of all 12 directed topology edges among `TP4`, `TEP4`, `DP4`,
/// and `DEP4` through real `CheckpointLoader` -> `engine::storage::manifest::storage` ->
/// `Manifest::compute` (`check_plan`) -> `derive::part` -> `hlse_core::transfer_plan::check_derive`
/// and bit-exact byte reconstruction (both direct copies and `Converted::apply`).
///
/// Exercises replicated KV heads (`num_kv_heads = 2 < TP = 4`), repeated `shared_expert_gate`
/// rows, overlapping auxiliary `w_lin` layouts retained on `TP4`/`TEP4` alongside `fused_in`,
/// column-sharded `o_proj`/`shared_down`, and `UP_GATE`-encoded MoE expert stacks.
#[test]
fn all_twelve_topology_edges_derive_through_engine_manifest_without_overlap() {
    use std::collections::BTreeSet;

    use hlse_core::transfer_plan::{Strided, TargetWrite, check_derive};
    use storage::protocol::{EndBandwidth, Rounds};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Topology {
        Tp4,
        Tep4,
        Dp4,
        Dep4,
    }

    let hidden = 64_usize;
    let head_dim = 8_usize;
    let num_heads = 8_usize;
    let num_kv_heads = 2_usize; // < TP = 4 -> replicated across (0,1) and (2,3)
    let num_experts = 4_usize;
    let expert_inter = 64_usize; // /4 = 16 -> 2 * 16 = 32 rows per expert in UP_GATE
    let gate_stride = 8_usize;
    let shared_inter = 32_usize; // /4 = 8 rows per TP rank

    let directory = tempfile::tempdir().unwrap();
    let make_values = |seed: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((seed * 131 + i * 17) % 997) as f32 - 500.0) * 0.01)
            .collect()
    };
    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (
            "q_proj",
            vec![num_heads * 2 * head_dim, hidden],
            make_values(1, num_heads * 2 * head_dim * hidden),
        ),
        (
            "k_proj",
            vec![num_kv_heads * head_dim, hidden],
            make_values(2, num_kv_heads * head_dim * hidden),
        ),
        (
            "v_proj",
            vec![num_kv_heads * head_dim, hidden],
            make_values(3, num_kv_heads * head_dim * hidden),
        ),
        (
            "o_proj",
            vec![hidden, num_heads * head_dim],
            make_values(4, hidden * num_heads * head_dim),
        ),
        (
            "mlp.gate",
            vec![num_experts, hidden],
            make_values(5, num_experts * hidden),
        ),
        (
            "mlp.shared_expert_gate",
            vec![1, hidden],
            make_values(6, hidden),
        ),
        (
            "mlp.shared_expert.gate_proj",
            vec![shared_inter, hidden],
            make_values(7, shared_inter * hidden),
        ),
        (
            "mlp.shared_expert.up_proj",
            vec![shared_inter, hidden],
            make_values(8, shared_inter * hidden),
        ),
        (
            "mlp.shared_expert.down_proj",
            vec![hidden, shared_inter],
            make_values(9, hidden * shared_inter),
        ),
        (
            "mlp.experts.gate_up_proj",
            vec![num_experts, 2 * expert_inter, hidden],
            make_values(10, num_experts * 2 * expert_inter * hidden),
        ),
    ];
    write_checkpoint(directory.path(), &[&stored(DType::BF16, &tensors)]);
    let cp = Checkpoint::open(directory.path()).unwrap();

    let rows_part = |name: &str, first: usize, count: usize, cols: usize| -> (String, PartBlock) {
        (
            name.to_owned(),
            PartBlock {
                start: (first * cols) as u64,
                rows: count as u64,
                columns: cols as u64,
                row_stride: cols as u64,
            },
        )
    };

    let load_rank = |topo: Topology, rank: usize| -> Vec<(WeightKey, Vec<u8>)> {
        let (tp, tp_rank, ep, ep_rank) = match topo {
            Topology::Tp4 => (4_usize, rank, 1_usize, 0_usize),
            Topology::Tep4 => (4_usize, rank, 4_usize, rank),
            Topology::Dp4 => (1_usize, 0_usize, 1_usize, 0_usize),
            Topology::Dep4 => (1_usize, 0_usize, 4_usize, rank),
        };
        let expert_tp = if ep == 1 { tp } else { 1 };
        let expert_tp_rank = if ep == 1 { tp_rank } else { 0 };

        let mut loaded: Vec<(WeightKey, Vec<u8>)> = Vec::new();
        let mut push_load = |name: &str, source: WeightSource, layout: Layout, shape: Shape| {
            loaded.push(load_arranged(&cp, name, &source, layout, &shape));
        };

        // 1. GQA `qkv_gate`: interleaved `[Q | Gate]` + replicated KV heads when `tp > num_kv_heads`.
        let heads_per_rank = num_heads / tp;
        let q_start = tp_rank * heads_per_rank;
        let mut qkv_parts = Vec::new();
        for i in 0..heads_per_rank {
            let h = q_start + i;
            qkv_parts.push(rows_part("q_proj", h * 2 * head_dim, head_dim, hidden));
        }
        for i in 0..heads_per_rank {
            let h = q_start + i;
            qkv_parts.push(rows_part(
                "q_proj",
                h * 2 * head_dim + head_dim,
                head_dim,
                hidden,
            ));
        }
        let (kv_start, kv_count) = if tp <= num_kv_heads {
            let per = num_kv_heads / tp;
            (tp_rank * per * head_dim, per * head_dim)
        } else {
            let replicas = tp / num_kv_heads;
            ((tp_rank / replicas) * head_dim, head_dim)
        };
        qkv_parts.push(rows_part("k_proj", kv_start, kv_count, hidden));
        qkv_parts.push(rows_part("v_proj", kv_start, kv_count, hidden));
        let qkv_rows = 2 * heads_per_rank * head_dim + 2 * kv_count;
        push_load(
            "qkv_gate",
            WeightSource::Blocks {
                parts: qkv_parts,
                shape: Shape::from((qkv_rows, hidden)),
            },
            Layout::ROW_MAJOR,
            Shape::from((qkv_rows, hidden)),
        );

        // 2. Column-sharded `o_proj`.
        let q_width = num_heads * head_dim;
        let local_q = q_width / tp;
        let o_parts: Vec<(String, PartBlock)> = (0..hidden)
            .map(|r| {
                (
                    "o_proj".to_owned(),
                    PartBlock {
                        start: (r * q_width + tp_rank * local_q) as u64,
                        rows: 1,
                        columns: local_q as u64,
                        row_stride: q_width as u64,
                    },
                )
            })
            .collect();
        push_load(
            "o_proj",
            WeightSource::Blocks {
                parts: o_parts,
                shape: Shape::from((hidden, local_q)),
            },
            Layout::ROW_MAJOR,
            Shape::from((hidden, local_q)),
        );

        // 3. `fused_in`: router + 8x repeated `shared_expert_gate` + TP-sharded shared gate/up.
        let local_shared = shared_inter / tp;
        let shared_start = tp_rank * local_shared;
        let mut fused_parts = Vec::new();
        fused_parts.push(rows_part("mlp.gate", 0, num_experts, hidden));
        for _ in 0..gate_stride {
            fused_parts.push(rows_part("mlp.shared_expert_gate", 0, 1, hidden));
        }
        fused_parts.push(rows_part(
            "mlp.shared_expert.gate_proj",
            shared_start,
            local_shared,
            hidden,
        ));
        fused_parts.push(rows_part(
            "mlp.shared_expert.up_proj",
            shared_start,
            local_shared,
            hidden,
        ));
        let fused_rows = num_experts + gate_stride + 2 * local_shared;
        push_load(
            "fused_in",
            WeightSource::Blocks {
                parts: fused_parts,
                shape: Shape::from((fused_rows, hidden)),
            },
            Layout::ROW_MAJOR,
            Shape::from((fused_rows, hidden)),
        );

        // 4. On TP4/TEP4, retain overlapping `w_lin` interleaving all 4 ranks' shared gate/up.
        if tp == 4 {
            let mut w_lin_parts = Vec::new();
            w_lin_parts.push(rows_part("mlp.gate", 0, num_experts, hidden));
            for _ in 0..gate_stride {
                w_lin_parts.push(rows_part("mlp.shared_expert_gate", 0, 1, hidden));
            }
            for r in 0..4_usize {
                let r_start = r * local_shared;
                w_lin_parts.push(rows_part(
                    "mlp.shared_expert.gate_proj",
                    r_start,
                    local_shared,
                    hidden,
                ));
                w_lin_parts.push(rows_part(
                    "mlp.shared_expert.up_proj",
                    r_start,
                    local_shared,
                    hidden,
                ));
            }
            let w_lin_rows = num_experts + gate_stride + 2 * shared_inter;
            push_load(
                "w_lin",
                WeightSource::Blocks {
                    parts: w_lin_parts,
                    shape: Shape::from((w_lin_rows, hidden)),
                },
                Layout::ROW_MAJOR,
                Shape::from((w_lin_rows, hidden)),
            );
        }

        // 5. Column-sharded `shared_down`.
        let sd_parts: Vec<(String, PartBlock)> = (0..hidden)
            .map(|r| {
                (
                    "mlp.shared_expert.down_proj".to_owned(),
                    PartBlock {
                        start: (r * shared_inter + shared_start) as u64,
                        rows: 1,
                        columns: local_shared as u64,
                        row_stride: shared_inter as u64,
                    },
                )
            })
            .collect();
        push_load(
            "shared_down",
            WeightSource::Blocks {
                parts: sd_parts,
                shape: Shape::from((hidden, local_shared)),
            },
            Layout::ROW_MAJOR,
            Shape::from((hidden, local_shared)),
        );

        // 6. `UP_GATE`-encoded stacked MoE experts (`gate_up_proj`: up rows then gate rows).
        let experts_per_rank = num_experts / ep;
        let expert_start = ep_rank * experts_per_rank;
        let col_width = expert_inter / expert_tp;
        let col_start = expert_tp_rank * col_width;
        let expert_stride = 2 * expert_inter * hidden;
        let mut exp_parts = Vec::new();
        for e in expert_start..expert_start + experts_per_rank {
            let base = e * expert_stride;
            exp_parts.push((
                "mlp.experts.gate_up_proj".to_owned(),
                PartBlock {
                    start: (base + (expert_inter + col_start) * hidden) as u64,
                    rows: col_width as u64,
                    columns: hidden as u64,
                    row_stride: hidden as u64,
                },
            ));
            exp_parts.push((
                "mlp.experts.gate_up_proj".to_owned(),
                PartBlock {
                    start: (base + col_start * hidden) as u64,
                    rows: col_width as u64,
                    columns: hidden as u64,
                    row_stride: hidden as u64,
                },
            ));
        }
        let exp_shape = Shape::from((experts_per_rank, 2 * col_width, hidden));
        push_load(
            "experts_up_gate",
            WeightSource::Blocks {
                parts: exp_parts,
                shape: exp_shape.clone(),
            },
            UP_GATE,
            exp_shape,
        );

        loaded
    };

    let nvlink_links = || {
        let mut ls = Vec::new();
        for s in 0..4_u8 {
            for d in 0..4_u8 {
                ls.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu(s) },
                        destination: LinkEnd::Device { gpu: gpu(d) },
                    },
                    bytes_per_second: if s == d {
                        3_500_000_000_000
                    } else {
                        780_000_000_000 + (u64::from(s) * 7 + u64::from(d) * 13) * 1_000_000_000
                    },
                });
            }
        }
        ls
    };
    let nvlink_ends = || {
        (0..4_u8)
            .map(|i| EndBandwidth {
                end: LinkEnd::Device { gpu: gpu(i) },
                egress: 823_000_000_000,
                ingress: 823_000_000_000,
                duplex: 1_480_000_000_000,
            })
            .collect::<Vec<_>>()
    };

    type RankWeights = Vec<(WeightKey, Vec<u8>)>;

    let topologies = [Topology::Tp4, Topology::Tep4, Topology::Dp4, Topology::Dep4];
    let rank_data: HashMap<Topology, Vec<RankWeights>> = topologies
        .iter()
        .map(|&topo| {
            let ranks: Vec<_> = (0..4).map(|r| load_rank(topo, r)).collect();
            (topo, ranks)
        })
        .collect();

    let mut edges = 0_usize;
    for &src in &topologies {
        let mut source_ranks = Vec::new();
        let mut source_by_key: HashMap<(storage::Key, storage::Location), Vec<u8>> = HashMap::new();
        for (r, items) in rank_data[&src].iter().enumerate() {
            let own = gpu(r as u8);
            let mut storages = Vec::new();
            for (key, bytes) in items {
                let rec = storage::key::device_weight(&storage_key(key), &own);
                storages.push(storage(key, rec).unwrap());
                source_by_key.insert((rec, storage::Location::Device { gpu: own }), bytes.clone());
            }
            source_ranks.push(Rank {
                gpu: Some(own),
                storages,
            });
        }
        let source_epoch = Epoch {
            ranks: source_ranks,
        };

        for &dst in &topologies {
            if src == dst {
                continue;
            }
            edges += 1;

            let target_groups: Vec<Vec<(usize, RankWeights)>> = if dst == Topology::Dp4 {
                (0..4)
                    .map(|g| vec![(g, rank_data[&Topology::Dp4][g].clone())])
                    .collect()
            } else {
                vec![(0..4).map(|r| (r, rank_data[&dst][r].clone())).collect()]
            };

            for group in target_groups {
                let gpus: Vec<[u8; 16]> = group.iter().map(|(g, _)| gpu(*g as u8)).collect();
                let mut target_ranks = Vec::new();
                let mut target_records: Vec<Vec<(storage::Key, storage::Location, Vec<u8>)>> =
                    Vec::new();
                for (g, items) in &group {
                    let own = gpu(*g as u8);
                    let mut storages = Vec::new();
                    let mut recs = Vec::new();
                    for (key, bytes) in items {
                        let rec = storage::key::device_weight(&storage_key(key), &own);
                        storages.push(storage(key, rec).unwrap());
                        recs.push((rec, storage::Location::Device { gpu: own }, bytes.clone()));
                    }
                    target_ranks.push(Rank {
                        gpu: Some(own),
                        storages,
                    });
                    target_records.push(recs);
                }

                let request = Request {
                    source: source_epoch.clone(),
                    target: Epoch {
                        ranks: target_ranks,
                    },
                    gpus,
                    bandwidths: storage::protocol::Bandwidths {
                        links: nvlink_links(),
                        ends: nvlink_ends(),
                        reads: Vec::new(),
                        pools: Vec::new(),
                        rows: Vec::new(),
                    },
                    task_ns: 0,
                };
                let manifest = Manifest::compute(&request)
                    .unwrap_or_else(|err| panic!("edge {src:?} -> {dst:?} failed: {err}"));
                assert!(
                    manifest.missing.is_empty(),
                    "edge {src:?} -> {dst:?} missing: {:?}",
                    manifest.missing
                );

                // Validate `derive::part` classifies every weight cleanly and check `check_derive`
                // on all directly derived tensors plus exact byte reconstruction.
                let mut direct_ids: HashMap<(storage::Key, storage::Location), usize> =
                    HashMap::new();
                let mut direct_bytes: Vec<u64> = Vec::new();
                let mut direct_buffers: Vec<Vec<u8>> = Vec::new();
                let mut direct_expected: Vec<Vec<u8>> = Vec::new();
                for (rank_idx, recs) in target_records.iter().enumerate() {
                    let part =
                        super::super::part((&request, &manifest), rank_idx as u32, recs.len())
                            .unwrap_or_else(|err| {
                                panic!("edge {src:?} -> {dst:?} rank {rank_idx} part failed: {err}")
                            });
                    assert!(part.absent.is_empty() && part.unreachable.is_empty());
                    let covered: BTreeSet<usize> = part
                        .mapped
                        .iter()
                        .map(|&s| s as usize)
                        .chain(part.derived.iter().copied())
                        .chain(part.conversions.iter().map(|c| c.storage as usize))
                        .collect();
                    assert_eq!(covered.len(), recs.len());

                    for &pos in &part.derived {
                        let (rec, loc, expected) = &recs[pos];
                        let id = direct_bytes.len();
                        direct_ids.insert((*rec, *loc), id);
                        direct_bytes.push(expected.len() as u64);
                        direct_buffers.push(vec![0xAA; expected.len()]);
                        direct_expected.push(expected.clone());
                    }

                    // Verify converted weights (e.g. encoded expert stacks) reconstruct bit-exact.
                    for weight in &part.conversions {
                        let mut staging = vec![0xEE_u8; weight.staging as usize];
                        for read in &weight.reads {
                            let Region::Tensor { key, at: Some(loc) } = read.source else {
                                panic!("expected tensor read with location");
                            };
                            let src_img = &source_by_key[&(key, loc)];
                            let (from, at, len) =
                                (read.offset as usize, read.at as usize, read.bytes as usize);
                            staging[at..at + len].copy_from_slice(&src_img[from..from + len]);
                        }
                        assert_eq!(
                            weight.apply(&staging),
                            recs[weight.storage as usize].2,
                            "converted weight mismatch on {src:?} -> {dst:?} rank {rank_idx}"
                        );
                    }
                }

                if !direct_bytes.is_empty() {
                    let mut spans_with_rounds = Vec::new();
                    for spanned in manifest.bind(&request, &request.source).spans() {
                        let (round, span) = spanned.unwrap();
                        if let Region::Tensor { key, at: Some(loc) } = span.destination
                            && let Some(&target_id) = direct_ids.get(&(key, loc))
                        {
                            spans_with_rounds.push((round, target_id, span));
                        }
                    }
                    let rounds: Rounds = spans_with_rounds.iter().map(|(r, _, _)| *r).collect();
                    let derive_writes: Vec<TargetWrite> = spans_with_rounds
                        .iter()
                        .map(|(_, target_id, span)| TargetWrite {
                            space: *target_id as u32,
                            region: Strided {
                                offset: span.destination_offset,
                                length: span.bytes,
                                rows: span.rows,
                                pitch: span.destination_pitch,
                            },
                        })
                        .collect();
                    let mut order: Vec<usize> = (0..derive_writes.len()).collect();
                    order.sort_unstable_by_key(|&i| {
                        (derive_writes[i].space, derive_writes[i].region.offset)
                    });
                    check_derive(&direct_bytes, &derive_writes, &rounds.0, &order).unwrap_or_else(
                        |err| panic!("check_derive failed on {src:?} -> {dst:?}: {err:?}"),
                    );

                    for (_, target_id, span) in spans_with_rounds {
                        let Region::Tensor { key, at: Some(loc) } = span.source else {
                            panic!("expected tensor source");
                        };
                        let src_img = &source_by_key[&(key, loc)];
                        for row in 0..span.rows {
                            let from = (span.source_offset + row * span.source_pitch) as usize;
                            let to =
                                (span.destination_offset + row * span.destination_pitch) as usize;
                            let len = span.bytes as usize;
                            direct_buffers[target_id][to..to + len]
                                .copy_from_slice(&src_img[from..from + len]);
                        }
                    }
                    for (idx, (got, exp)) in direct_buffers.iter().zip(&direct_expected).enumerate()
                    {
                        assert_eq!(
                            got, exp,
                            "direct weight {idx} mismatch on {src:?} -> {dst:?}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(edges, 12);
}

/// Missing derivation sources and refused-derivation source listings can span thousands of keys
/// and retainers. Both errors must remain O(1)-bounded so the daemon receives them in one control
/// frame rather than failing with a frame-limit error.
#[test]
fn missing_sources_and_held_listing_errors_fit_in_one_control_frame() {
    use std::collections::BTreeSet;

    use proto::request::wire::{EngineState, FromEngine, State, from_engine};
    use service::Connection;
    use storage::protocol::{Listing, Retainer, Sharing, TensorListing};
    use storage::{Key, Location, Scope};

    let mut keys = BTreeSet::new();
    let mut sources = BTreeSet::new();
    let mut tensors = Vec::new();
    let many_retainers: Vec<Retainer> = (0u64..1024)
        .map(|epoch| Retainer {
            scope: Scope {
                deployment: format!("deployment-scope-{epoch:04}"),
                group: "g0".to_owned(),
                rank: 0,
            },
            epoch,
        })
        .collect();
    for index in 0u32..4096 {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&index.to_be_bytes());
        let key = Key(bytes);
        let at = Location::Device { gpu: gpu(0) };
        keys.insert(key);
        sources.insert((key, at));
        if index < 2048 {
            tensors.push(TensorListing {
                key,
                name: format!("weight-{index}"),
                scopes: Vec::new(),
                retainers: many_retainers.clone(),
                location: at,
                storage_bytes: 4096,
                dtype: "BF16".to_owned(),
                shape: vec![64, 32],
                access: Sharing::Shared,
                writer: None,
                publisher: 1,
                private: false,
            });
        }
    }

    let missing_err = crate::storage::derive::local::format_missing_sources(
        Location::Device { gpu: gpu(0) },
        &keys,
        &BTreeSet::new(),
    )
    .expect("missing sources must produce an error");
    assert!(
        missing_err.contains("4096 of the 4096 sources"),
        "{missing_err}"
    );
    assert!(missing_err.contains("first missing is"), "{missing_err}");

    let held_partial = crate::storage::derive::waves::summarize_held(
        &sources,
        Ok(&Listing {
            tensors: tensors.clone(),
            ..Listing::default()
        }),
    );
    assert!(
        held_partial.contains("4096 sources (2048 listed, 2048 not listed; first missing is"),
        "{held_partial}"
    );

    let all_listed_sources: BTreeSet<(Key, Location)> =
        sources.iter().take(2048).copied().collect();
    let held_listed = crate::storage::derive::waves::summarize_held(
        &all_listed_sources,
        Ok(&Listing {
            tensors,
            ..Listing::default()
        }),
    );
    assert!(
        held_listed.contains("2048 sources (2048 listed; first is"),
        "{held_listed}"
    );
    assert!(held_listed.contains("1024 retainer(s)"), "{held_listed}");

    let held_err =
        crate::storage::derive::waves::summarize_held(&sources, Err("storage disconnected"));
    assert_eq!(
        held_err,
        "4096 sources (listing sources failed: storage disconnected)"
    );

    let (mut engine, mut daemon) = Connection::pair().unwrap();
    for message in [missing_err, held_partial, held_listed, held_err] {
        assert!(message.len() < 1024, "summary must stay O(1): {message}");
        engine
            .deliver(&FromEngine {
                kind: Some(from_engine::Kind::State(State {
                    state: EngineState::Failed as i32,
                    error: message.clone(),
                    ..Default::default()
                })),
            })
            .unwrap();
        let Some(from_engine::Kind::State(state)) = daemon.recv_next::<FromEngine>().unwrap().kind
        else {
            panic!("the daemon must receive the failed state");
        };
        assert_eq!(state.error, message);
    }
}
