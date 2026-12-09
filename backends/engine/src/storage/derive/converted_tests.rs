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
