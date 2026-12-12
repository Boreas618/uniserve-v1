//! The loading boundary's behaviour: a checkpoint read through its index, its file identities,
//! the loader's conversion, fusion and key reuse, the packed fields of a calibrated export, and
//! a meta load against a load that reads the payload.
//!
//! These tests write their own shards, header and payload, so they need no checkpoint and no
//! device: weights are published to the CPU store, whose tensors hold what was published.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]
#![expect(
    clippy::disallowed_methods,
    reason = "integration tests create temporary checkpoint directories and fixtures"
)]

use std::collections::BTreeMap;
use std::path::Path;

use nn_testing::{CpuWeights, Stored, encode, stored, values, write_checkpoint, write_file};
use proto::checkpoint::RootFile;
use weights::{
    Checkpoint, CheckpointLoader, DType, Device, Layout, Library, MetaWeights, PartBlock,
    PipelineIndex, Rows, Shape, Source, Tensor, Tiles, WeightKey, WeightLoader, WeightSource,
    arrange, check_arrange,
};

/// The local directory `directory`.
fn local(directory: &Path) -> Source {
    Source::Local(directory.to_path_buf())
}

/// The BF16 values of the tensor `name` of `checkpoint`, as a read returns them.
fn read_bf16(checkpoint: &Checkpoint, name: &str) -> Vec<f32> {
    ops::values::decode(DType::BF16, &checkpoint.read(name).unwrap()).unwrap()
}

/// The whole of `tensor`, `shape` elements from its first.
fn region(tensor: &str, shape: impl Into<Shape>) -> WeightSource {
    WeightSource::Region {
        tensor: tensor.to_owned(),
        start: 0,
        shape: shape.into(),
    }
}

/// A plain load of `source` as `shape`, row-major, unpinned and not asked to hold a value.
fn load(loader: &dyn WeightLoader, source: &WeightSource, shape: impl Into<Shape>) -> Tensor {
    loader
        .load(
            "weight",
            source,
            Layout::ROW_MAJOR,
            &shape.into(),
            None,
            false,
        )
        .unwrap()
}

/// The bytes of `tensor`, a U8 tensor.
fn bytes(tensor: &Tensor) -> Vec<u8> {
    tensor.flatten_all().unwrap().to_vec1().unwrap()
}

/// The key among `keys` whose text holds `piece`.
fn key_of<'k>(keys: &'k [WeightKey], piece: &str) -> &'k WeightKey {
    keys.iter()
        .find(|key| key.to_string().contains(piece))
        .unwrap_or_else(|| panic!("no key holds `{piece}`: {keys:#?}"))
}

// ---- Checkpoints ------------------------------------------------------------------------------

#[test]
fn a_checkpoint_is_read_through_its_index() {
    let directory = tempfile::tempdir().unwrap();
    let numbers = [1.0_f32, 2.0, 3.0, 4.0];
    let first: &[Stored<&str>] = &[(
        "model.embed_tokens.weight",
        DType::BF16,
        vec![2, 2],
        encode(DType::BF16, &numbers),
    )];
    let second: &[Stored<&str>] = &[(
        "lm_head.weight",
        DType::BF16,
        vec![2, 2],
        encode(DType::BF16, &numbers),
    )];
    write_checkpoint(directory.path(), &[first, second]);

    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    assert_eq!(checkpoint.len(), 2);
    assert_eq!(checkpoint.files().len(), 2);

    let located = checkpoint.locate("model.embed_tokens.weight").unwrap();
    assert_eq!(
        (located.dtype, located.shape.dims()),
        (DType::BF16, &[2, 2][..])
    );
    assert_eq!(
        checkpoint.read("model.embed_tokens.weight").unwrap(),
        encode(DType::BF16, &numbers)
    );
    assert!(checkpoint.tensor("lm_head.weight").is_some());
    assert!(checkpoint.tensor("absent").is_none());

    // Two files of one checkpoint have different identities.
    let first_identity = checkpoint.identity("model.embed_tokens.weight").unwrap();
    let second_identity = checkpoint.identity("lm_head.weight").unwrap();
    assert_ne!(first_identity, second_identity);
}

/// A file is identified by where its caller states it comes from: a snapshot's file by the
/// repository, the commit and its path in the snapshot, whatever directory holds it; a local file
/// by its status, so two copies are two files and one file read twice is one.
#[test]
fn a_file_is_identified_by_the_source_its_caller_states() {
    let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    for directory in [&first, &second] {
        write_checkpoint(
            directory.path(),
            &[&stored(DType::BF16, &[("weight", vec![2], vec![1.0, 2.0])])],
        );
    }
    let identity = |source: Source| {
        Checkpoint::shards(&source, Library::Transformers)
            .unwrap()
            .identity("weight")
            .unwrap()
            .clone()
    };
    let snapshot = |revision: &str, directory: &Path| {
        Source::snapshot("owner/model", revision, directory.to_path_buf())
    };

    // Two copies of one commit's snapshot hold the same files; another commit holds others, the
    // same bytes notwithstanding.
    assert_eq!(
        identity(snapshot("a1b2", first.path())),
        identity(snapshot("a1b2", second.path()))
    );
    assert_ne!(
        identity(snapshot("a1b2", first.path())),
        identity(snapshot("c3d4", first.path()))
    );

    // A local file just written is one file however often it is read, and its copy another.
    assert_eq!(identity(local(first.path())), identity(local(first.path())));
    assert_ne!(
        identity(local(first.path())),
        identity(local(second.path()))
    );
}

#[test]
fn a_reading_names_the_tensors_a_load_never_asked_for() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[
                ("a", vec![2], vec![1.0, 2.0]),
                ("b", vec![2], vec![3.0, 4.0]),
                ("c", vec![2], vec![5.0, 6.0]),
            ],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    checkpoint.read("a").unwrap();
    assert_eq!(
        checkpoint.reading(),
        (vec!["a".to_owned()], vec!["b".to_owned(), "c".to_owned()])
    );

    // Reading the rest completes it.
    checkpoint.read("b").unwrap();
    checkpoint.read("c").unwrap();
    assert!(checkpoint.reading().1.is_empty());

    // A pipeline lists its stages' names qualified, and a stage that was not read whole.
    let root = tempfile::tempdir().unwrap();
    let (transformer, vae) = (root.path().join("transformer"), root.path().join("vae"));
    std::fs::create_dir_all(&transformer).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    write_checkpoint(
        &transformer,
        &[&stored(DType::BF16, &[("weight", vec![2], vec![1.0, 2.0])])],
    );
    write_checkpoint(
        &vae,
        &[&stored(DType::BF16, &[("weight", vec![2], vec![3.0, 4.0])])],
    );

    let stages = BTreeMap::from([
        (
            "transformer".to_owned(),
            Checkpoint::open(&transformer).unwrap(),
        ),
        ("vae".to_owned(), Checkpoint::open(&vae).unwrap()),
    ]);
    let pipeline = Checkpoint::compose(local(root.path()), stages, BTreeMap::new()).unwrap();
    assert!(pipeline.is_pipeline());
    pipeline
        .stage("transformer")
        .unwrap()
        .read("weight")
        .unwrap();
    assert_eq!(
        pipeline.reading(),
        (
            vec!["transformer/weight".to_owned()],
            vec!["vae/weight".to_owned()]
        )
    );
}

/// A checkpoint released apart from a model's, such as a drafter's, is composed as a component
/// of the model's: its tensors are read from its own shards, under their own file identities,
/// and its configuration from its own directory, while the model stays one model's shards. A
/// component of a name the model's checkpoint composes, or holds tensors below, is refused.
#[test]
fn a_checkpoint_released_apart_is_composed_as_a_component() {
    let (target, drafter) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    write_checkpoint(
        target.path(),
        &[&stored(
            DType::BF16,
            &[("model.norm.weight", vec![2], vec![1.0, 2.0])],
        )],
    );
    write_checkpoint(
        drafter.path(),
        &[&stored(
            DType::BF16,
            &[("layers.0.weight", vec![2], vec![3.0, 4.0])],
        )],
    );
    std::fs::write(
        drafter.path().join("config.json"),
        r#"{"architectures": ["DSparkDraftModel"], "num_hidden_layers": 1}"#,
    )
    .unwrap();

    let composed = Checkpoint::open(target.path())
        .unwrap()
        .with_component("drafter", Checkpoint::open(drafter.path()).unwrap())
        .unwrap();
    assert!(!composed.is_pipeline());
    assert_eq!(composed.root(), target.path());
    assert_eq!(composed.component("drafter"), Some(drafter.path()));
    assert_eq!(read_bf16(&composed, "model.norm.weight"), [1.0, 2.0]);

    let part = composed.stage("drafter").unwrap();
    assert_eq!(read_bf16(part, "layers.0.weight"), [3.0, 4.0]);
    assert_ne!(
        part.identity("layers.0.weight"),
        composed.identity("model.norm.weight"),
        "the part's tensors are kept under its own files"
    );
    let config = composed.sidecar("drafter/config.json").unwrap().unwrap();
    assert_eq!(config["num_hidden_layers"], 1);

    let twice = composed.with_component("drafter", Checkpoint::open(drafter.path()).unwrap());
    assert!(twice.is_err());

    let shadowing = tempfile::tempdir().unwrap();
    write_checkpoint(
        shadowing.path(),
        &[&stored(
            DType::BF16,
            &[("drafter.norm.weight", vec![2], vec![1.0, 2.0])],
        )],
    );
    let refused = Checkpoint::open(shadowing.path())
        .unwrap()
        .with_component("drafter", Checkpoint::open(drafter.path()).unwrap())
        .err()
        .expect("refused");
    assert!(
        refused.to_string().contains("drafter.norm.weight"),
        "{refused}"
    );
}

/// A shard set is read through the names its library declares, one shard or an index of
/// several; another file is no shard set, and a directory that states both is refused.
#[test]
fn a_shard_set_is_read_only_through_its_librarys_names() {
    let directory = tempfile::tempdir().unwrap();
    let tensors = [(
        "weight",
        DType::BF16,
        vec![2],
        encode(DType::BF16, &[1.0, 2.0]),
    )];

    write_file(&directory.path().join("weights.safetensors"), &[], &tensors);
    let error = Checkpoint::open(directory.path()).err().expect("refused");
    assert!(error.to_string().contains("model.safetensors"), "{error}");

    // A diffusers shard set is read by the diffusers names alone.
    write_file(
        &directory.path().join("diffusion_pytorch_model.safetensors"),
        &[],
        &tensors,
    );
    assert!(Checkpoint::open(directory.path()).is_err());
    let diffusers = Checkpoint::shards(&local(directory.path()), Library::Diffusers).unwrap();
    assert!(diffusers.tensor("weight").is_some());

    // One shard and an index of several are two statements of one set.
    write_checkpoint(directory.path(), &[&tensors]);
    std::fs::write(
        directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"weight": "model.safetensors"}}"#,
    )
    .unwrap();
    let error = Checkpoint::open(directory.path()).err().expect("refused");
    assert!(error.to_string().contains("twice"), "{error}");
}

/// A pipeline's stages are the components its index declares, each in the directory the index
/// names and read by its library's names; a directory the index does not declare is not one.
#[test]
fn a_pipelines_stages_are_the_components_its_index_declares() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("modular_model_index.json"),
        r#"{
            "_class_name": "Pipeline",
            "_diffusers_version": "0.36.0",
            "transformer": ["diffusers", "Network", {"subfolder": "network"}],
            "text_encoder": ["transformers", "Encoder"],
            "scheduler": ["diffusers", "Scheduler"],
            "audio_vae": ["diffusers", "AudioVae"],
            "tokenizer": [null, null]
        }"#,
    )
    .unwrap();
    for directory in ["network", "text_encoder", "scheduler", "extra"] {
        std::fs::create_dir_all(root.path().join(directory)).unwrap();
    }
    let tensors = |value: f32| {
        [(
            "weight",
            DType::BF16,
            vec![1],
            encode(DType::BF16, &[value]),
        )]
    };
    write_file(
        &root
            .path()
            .join("network")
            .join("diffusion_pytorch_model.safetensors"),
        &[],
        &tensors(1.0),
    );
    write_checkpoint(&root.path().join("text_encoder"), &[&tensors(2.0)]);
    write_checkpoint(&root.path().join("extra"), &[&tensors(3.0)]);

    let source = local(root.path());
    let index = PipelineIndex::read(&source, RootFile::ModularIndex).unwrap();
    assert_eq!(index.class(), "Pipeline");
    assert!(index.declares("transformer") && index.declares("scheduler"));
    assert!(!index.declares("tokenizer"), "declared absent");
    assert!(!index.declares("extra"), "a directory is not a declaration");

    let network = index.stage("transformer", &source).unwrap();
    assert_eq!(network.root(), root.path().join("network"));
    assert_eq!(read_bf16(&network, "weight"), [1.0]);
    assert!(index.stage("extra", &source).is_err());
    assert!(
        index.stage("scheduler", &source).is_err(),
        "it holds no shard set"
    );
    assert!(index.directory("scheduler", &source).is_ok());

    // Opened whole, the pipeline is every declared component its source holds: a stage where
    // its directory holds a shard set, a directory of configuration where it holds none, and
    // nothing of a declared component it does not hold (`audio_vae`).
    assert!(index.declares("audio_vae"));
    let pipeline = index.open(&source, None).unwrap();
    assert_eq!(
        pipeline.stages().collect::<Vec<_>>(),
        ["text_encoder", "transformer"]
    );
    assert_eq!(
        pipeline.components().collect::<Vec<_>>(),
        ["text_encoder", "transformer", "scheduler"]
    );
    assert_eq!(
        read_bf16(pipeline.stage("transformer").unwrap(), "weight"),
        [1.0]
    );
    assert_eq!(
        pipeline.component("scheduler"),
        Some(root.path().join("scheduler").as_path())
    );

    // A declared directory its source does not hold is refused, not skipped.
    let empty = tempfile::tempdir().unwrap();
    assert!(index.directory("scheduler", &local(empty.path())).is_err());
    assert!(index.open(&local(empty.path()), None).is_err());
    let error = PipelineIndex::read(&local(empty.path()), RootFile::ModularIndex).unwrap_err();
    assert!(
        error.to_string().contains("modular_model_index.json"),
        "{error}"
    );
}

/// A composed pipeline reads each component's files from the one source it was composed from,
/// and its own statements from its root, whatever another directory holds; an export opened over
/// the base release it continues is composed so.
#[test]
fn a_composed_pipeline_reads_each_component_from_its_source() {
    let (export, base) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    std::fs::write(
        export.path().join("modular_model_index.json"),
        r#"{"_class_name": "Pipeline", "transformer": ["diffusers", "Network"],
            "text_encoder": ["transformers", "Encoder"], "scheduler": ["diffusers", "Scheduler"],
            "audio_scheduler": ["diffusers", "Scheduler"], "vae": ["diffusers", "Decoder"]}"#,
    )
    .unwrap();
    std::fs::write(export.path().join("manifest.json"), r#"{"from": "export"}"#).unwrap();
    for (root, directory) in [
        (export.path(), "transformer"),
        (export.path(), "text_encoder"),
        (base.path(), "text_encoder"),
        (base.path(), "scheduler"),
        (export.path(), "audio_scheduler"),
        (base.path(), "audio_scheduler"),
    ] {
        let directory = root.join(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let from = if root == export.path() {
            "export"
        } else {
            "base"
        };
        std::fs::write(
            directory.join("config.json"),
            format!(r#"{{"from": "{from}"}}"#),
        )
        .unwrap();
    }
    let tensors = [("weight", DType::BF16, vec![1], encode(DType::BF16, &[1.0]))];
    write_file(
        &export
            .path()
            .join("transformer")
            .join("diffusion_pytorch_model.safetensors"),
        &[],
        &tensors,
    );
    write_checkpoint(&base.path().join("text_encoder"), &[&tensors]);

    let (export_source, base_source) = (local(export.path()), local(base.path()));
    let index = PipelineIndex::read(&export_source, RootFile::ModularIndex).unwrap();
    let stages = BTreeMap::from([
        (
            "transformer".to_owned(),
            index.stage("transformer", &export_source).unwrap(),
        ),
        (
            "text_encoder".to_owned(),
            index.stage("text_encoder", &base_source).unwrap(),
        ),
    ]);
    let directories = BTreeMap::from([(
        "scheduler".to_owned(),
        index.directory("scheduler", &base_source).unwrap(),
    )]);
    let pipeline = Checkpoint::compose(export_source.clone(), stages, directories).unwrap();

    let from = |relative: &str| pipeline.sidecar(relative).unwrap().unwrap()["from"].clone();
    assert_eq!(from("manifest.json"), "export");
    assert_eq!(from("transformer/config.json"), "export");
    assert_eq!(
        from("text_encoder/config.json"),
        "base",
        "not the export's stray copy"
    );
    assert_eq!(from("scheduler/config.json"), "base");

    // A component is a stage or a directory, not both.
    let twice = Checkpoint::compose(
        export_source.clone(),
        BTreeMap::from([(
            "scheduler".to_owned(),
            index.stage("transformer", &export_source).unwrap(),
        )]),
        BTreeMap::from([("scheduler".to_owned(), base_source.clone())]),
    );
    assert!(twice.is_err());

    // Opened over its base, the export composes the same pipeline: each stage from the first
    // source that holds its shards, each directory of configuration from the first that holds
    // it (the export's own `audio_scheduler` over the base's), and nothing of a component
    // neither holds (`vae`).
    let opened = index.open(&export_source, Some(&base_source)).unwrap();
    let from = |relative: &str| opened.sidecar(relative).unwrap().unwrap()["from"].clone();
    assert_eq!(from("manifest.json"), "export");
    assert_eq!(from("transformer/config.json"), "export");
    assert_eq!(from("text_encoder/config.json"), "base");
    assert_eq!(from("scheduler/config.json"), "base");
    assert_eq!(from("audio_scheduler/config.json"), "export");
    assert_eq!(
        opened.stages().collect::<Vec<_>>(),
        ["text_encoder", "transformer"]
    );
    assert_eq!(
        opened.components().collect::<Vec<_>>(),
        [
            "text_encoder",
            "transformer",
            "audio_scheduler",
            "scheduler"
        ]
    );
    assert_eq!(
        read_bf16(opened.stage("text_encoder").unwrap(), "weight"),
        [1.0]
    );

    // Without its base, the export is the components it holds: its stray configuration of the
    // text encoder is a directory, not a stage.
    let alone = index.open(&export_source, None).unwrap();
    assert_eq!(alone.stages().collect::<Vec<_>>(), ["transformer"]);
    assert_eq!(
        alone.sidecar("text_encoder/config.json").unwrap().unwrap()["from"],
        "export"
    );
}

// ---- Dense loads ------------------------------------------------------------------------------

#[test]
fn a_region_is_converted_once_and_reused_by_its_key() {
    let directory = tempfile::tempdir().unwrap();
    let numbers: Vec<f32> = (0..8).map(|index| index as f32).collect();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[("weight", vec![2, 4], numbers.clone())],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();

    // The launch states FP32, so the BF16 tensor is converted, once.
    let loader = CheckpointLoader::new(&checkpoint, &store, Some(DType::F32));
    let first = load(&loader, &region("weight", (2, 4)), (2, 4));
    assert_eq!((first.dtype(), first.dims()), (DType::F32, &[2, 4][..]));
    assert_eq!(values(&first), numbers);
    assert_eq!(store.keys().len(), 1);

    // The same weight is served from retained storage by another loader: no second publish.
    let loader = CheckpointLoader::new(&checkpoint, &store, Some(DType::F32));
    let second = load(&loader, &region("weight", (2, 4)), (2, 4));
    assert_eq!(values(&second), numbers);
    assert_eq!(store.keys().len(), 1);

    // The key names the file, the retained element type, the layout and the region.
    let file = checkpoint.identity("weight").unwrap();
    assert_eq!(
        store.keys()[0].to_string(),
        format!("{file}|f32|row_major|weight|weight[2, 4]{{0+2;0+4}}[2, 4]")
    );

    // A window of its rows is another region, and a pin another element type.
    let rows = loader.root().get_rows((1, 4), "weight", 1).unwrap();
    assert_eq!(values(&rows), numbers[4..]);
    let pinned = loader
        .root()
        .to_dtype(DType::BF16)
        .get((2, 4), "weight")
        .unwrap();
    assert_eq!(pinned.dtype(), DType::BF16);
    assert_eq!(store.keys().len(), 3);
}

/// A weight is keyed by the logical indices it holds, not by how a read named them: the rows of
/// a tensor read as a flat range, as one block, or as a block a row are one weight, and other
/// rows are another.
#[test]
fn reads_of_the_same_rows_are_one_weight() {
    let directory = tempfile::tempdir().unwrap();
    let numbers: Vec<f32> = (0..12).map(|index| index as f32).collect();
    write_checkpoint(
        directory.path(),
        &[&stored(DType::BF16, &[("w", vec![3, 4], numbers.clone())])],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);

    // Rows 1 and 2 as elements 4..12.
    let flat = WeightSource::Region {
        tensor: "w".to_owned(),
        start: 4,
        shape: Shape::from((2, 4)),
    };
    // The same rows as one block, and as a block of one row each.
    let block = |rows: &[(u64, u64)]| WeightSource::Blocks {
        parts: rows
            .iter()
            .map(|(first, count)| {
                let block = PartBlock {
                    start: first * 4,
                    rows: *count,
                    columns: 4,
                    row_stride: 4,
                };
                ("w".to_owned(), block)
            })
            .collect(),
        shape: Shape::from((2, 4)),
    };
    for source in [flat, block(&[(1, 2)]), block(&[(1, 1), (2, 1)])] {
        assert_eq!(values(&load(&loader, &source, (2, 4))), numbers[4..]);
    }
    assert_eq!(store.keys().len(), 1);

    // The same two rows in the other order hold other bytes: another weight.
    let swapped = load(&loader, &block(&[(2, 1), (1, 1)]), (2, 4));
    assert_eq!(values(&swapped), [&numbers[8..], &numbers[4..8]].concat());
    assert_eq!(store.keys().len(), 2);
}

#[test]
fn fused_parts_are_joined_in_the_order_the_operator_reads() {
    let directory = tempfile::tempdir().unwrap();
    let gate: Vec<f32> = (0..4).map(|index| 10.0 + index as f32).collect();
    let up: Vec<f32> = (0..4).map(|index| 20.0 + index as f32).collect();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[
                ("gate", vec![2, 2], gate.clone()),
                ("up", vec![2, 2], up.clone()),
            ],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, Some(DType::F32));

    // `up` before `gate`, concatenated in part order.
    let parts = vec!["up".to_owned(), "gate".to_owned()];
    let fused = WeightSource::Parts {
        parts: parts.clone(),
        shape: Shape::from((4, 2)),
        block: None,
    };
    let weight = loader
        .load(
            "experts.up_gate",
            &fused,
            Layout::ROW_MAJOR,
            &Shape::from((4, 2)),
            None,
            false,
        )
        .unwrap();
    assert_eq!(weight.dims(), [4, 2]);
    assert_eq!(values(&weight), [up.clone(), gate.clone()].concat());
    let key = store.keys()[0].to_string();
    assert!(
        key.contains("|row_major|up+gate|up[2, 2]{0+2;0+2}+gate[2, 2]{0+2;0+2}[4, 2]"),
        "{key}"
    );

    // A rank's block of each part: the second column of both, under a key of its own.
    let block = WeightSource::Parts {
        parts,
        shape: Shape::from((4, 1)),
        block: Some(PartBlock {
            start: 1,
            rows: 2,
            columns: 1,
            row_stride: 2,
        }),
    };
    let shard = loader
        .load(
            "experts.up_gate",
            &block,
            Layout::ROW_MAJOR,
            &Shape::from((4, 1)),
            None,
            false,
        )
        .unwrap();
    assert_eq!(values(&shard), [21.0, 23.0, 11.0, 13.0]);
    assert!(store.keys().iter().any(|key| {
        key.to_string()
            .ends_with("up[2, 2]{0+2;1+1}+gate[2, 2]{0+2;1+1}[4, 1]")
    }));
    assert_eq!(store.keys().len(), 2);
}

#[test]
fn a_strided_row_parallel_shard_gathers_its_columns() {
    let directory = tempfile::tempdir().unwrap();
    // Four rows of six elements: row r holds 6r .. 6r+5.
    let numbers: Vec<f32> = (0..24).map(|value| value as f32).collect();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[("o_proj.weight", vec![4, 6], numbers)],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);

    let columns = |first: u64| WeightSource::Strided {
        tensor: "o_proj.weight".to_owned(),
        start: first,
        shape: Shape::from((4, 3)),
        row_stride: 6,
    };
    let weight = load(&loader, &columns(0), (4, 3));
    assert_eq!(
        values(&weight),
        [
            0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 12.0, 13.0, 14.0, 18.0, 19.0, 20.0
        ],
        "columns 0..2 of every row, rows contiguous"
    );

    // The same source reuses the retained weight; a second column block of the same extents is
    // another key.
    load(&loader, &columns(0), (4, 3));
    assert_eq!(store.keys().len(), 1);
    load(&loader, &columns(3), (4, 3));
    assert_eq!(store.keys().len(), 2);
}

/// A tensor whose every stored byte is zero is a missing export, not a value, when the load
/// asks for a value: the check reads the region the caller asked for, so a rank whose own block
/// is zero is refused even when the rest of the matrix holds values.
#[test]
fn a_region_of_zeros_is_refused_when_the_load_asks_for_a_value() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[
                ("v_proj.weight", vec![2, 2], vec![0.0; 4]),
                ("k_proj.weight", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            ],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);
    let asked = |loader: &dyn WeightLoader, tensor: &str, nonzero: bool| {
        loader.load(
            tensor,
            &region(tensor, (2, 2)),
            Layout::ROW_MAJOR,
            &Shape::from((2, 2)),
            None,
            nonzero,
        )
    };

    let text = asked(&loader, "v_proj.weight", true)
        .unwrap_err()
        .to_string();
    assert!(text.contains("v_proj.weight"), "{text}");
    assert!(
        text.contains("every stored byte of the region is zero"),
        "{text}"
    );

    // Without the question the same bytes load: a zero norm's scale and a zero bias are values.
    asked(&loader, "v_proj.weight", false).unwrap();
    asked(&loader, "k_proj.weight", true).unwrap();

    // A meta loader reads no payload, so the zeros are not there for it to refuse.
    let store = MetaWeights::new();
    let meta = CheckpointLoader::new(&checkpoint, &store, None);
    asked(&meta, "v_proj.weight", true).unwrap();
}

#[test]
fn a_weight_normalized_convolution_is_computed_once_at_load() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&stored(
            DType::BF16,
            &[
                // Two output channels of two elements: v = [[3, 4], [0, 1]].
                ("conv.weight_v", vec![2, 2], vec![3.0, 4.0, 0.0, 1.0]),
                // PyTorch keeps the gain as [channels, 1, 1].
                ("conv.weight_g", vec![2, 1, 1], vec![5.0, 10.0]),
                ("short.weight_v", vec![2, 2], vec![3.0, 4.0, 0.0, 1.0]),
                ("short.weight_g", vec![3, 1, 1], vec![5.0, 10.0, 1.0]),
            ],
        )],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);

    // v · g / ‖v‖ per channel: [3, 4] · 5/5 and [0, 1] · 10/1.
    let weight = loader.root().pp("conv").weight_norm("weight").unwrap();
    assert_eq!((weight.dtype(), weight.dims()), (DType::BF16, &[2, 2][..]));
    assert_eq!(values(&weight), [3.0, 4.0, 0.0, 10.0]);

    // A second load reuses the retained weight, under a key that names both sources.
    loader.root().pp("conv").weight_norm("weight").unwrap();
    assert_eq!(store.keys().len(), 1);
    let key = store.keys()[0].to_string();
    assert!(
        key.contains("conv.weight__weight_norm+conv.weight_v+conv.weight_g"),
        "{key}"
    );

    // A gain that is not one magnitude per output channel is refused before anything is read.
    assert!(loader.root().pp("short").weight_norm("weight").is_err());
    assert_eq!(store.keys().len(), 1);
}

// ---- Computed constants -----------------------------------------------------------------------

/// A computed weight is named by what computed it, not by the label its model chose: two
/// deployments that both call their fused output heads one name and compute different numbers
/// are two weights.
#[test]
fn a_computed_weight_is_named_by_its_provenance_and_not_by_its_label_alone() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&stored(DType::BF16, &[("weight", vec![1], vec![1.0])])],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);

    let (name, shape) = ("denoiser.video.student_heads.weight", Shape::from(2));
    let (base, reference) = (
        encode(DType::F32, &[0.5, 0.25]),
        encode(DType::F32, &[1.0, 2.0]),
    );
    let constant = |bytes: &[u8], producer: &'static str| {
        loader
            .constant(name, DType::F32, &shape, bytes, producer)
            .unwrap()
    };

    let first = constant(&base, "transformer");
    let second = constant(&reference, "transformer_ref");
    assert_eq!(values(&first), [0.5, 0.25]);
    assert_eq!(values(&second), [1.0, 2.0]);
    assert_eq!(store.keys().len(), 2);
    assert!(
        store.keys()[0]
            .to_string()
            .contains("|computed:transformer")
    );
    assert!(store.keys()[0].files.is_empty());

    // The same numbers by the same class are one weight: a later load finds what the first
    // published instead of computing it again.
    constant(&base, "transformer");
    assert_eq!(store.keys().len(), 2);

    // The same numbers by another class are another weight: the producer is part of the
    // provenance even when the bytes agree.
    constant(&base, "transformer_ref");
    assert_eq!(store.keys().len(), 3);

    // A byte count that does not match the extents is refused before anything is published.
    let short = loader.constant(name, DType::F32, &shape, &base[..4], "transformer");
    assert!(short.is_err());
    assert_eq!(store.keys().len(), 3);
}

#[test]
fn a_builder_names_its_constants_by_its_module_path_and_encodes_their_type() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&stored(DType::BF16, &[("weight", vec![1], vec![1.0])])],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);
    let vb = loader.root().pp("model").pp("rotary_emb");
    assert_eq!(vb.path(), "model.rotary_emb");
    assert_eq!(vb.name("inv_freq"), "model.rotary_emb.inv_freq");
    assert!(!vb.contains("inv_freq") && loader.root().contains("weight"));

    let table = vb
        .constant("inv_freq", DType::BF16, 2, &[0.5, 0.25])
        .unwrap();
    assert_eq!(
        (table.dtype(), values(&table)),
        (DType::BF16, vec![0.5, 0.25])
    );

    // An index row and a table of zeros are CPU tensors published as they are.
    let rows = vb
        .constant_from("rows", &Tensor::arange(3_u32, 5, &Device::Cpu).unwrap())
        .unwrap();
    assert_eq!(rows.dtype(), DType::U32);
    assert_eq!(rows.to_vec1::<u32>().unwrap(), [3, 4]);
    let pad = vb
        .constant_from(
            "pad",
            &Tensor::zeros((1, 3), DType::F32, &Device::Cpu).unwrap(),
        )
        .unwrap();
    assert_eq!(pad.dims(), [1, 3]);

    // A value count that is not the shape's is refused.
    assert!(vb.constant("short", DType::F32, 3, &[1.0]).is_err());

    // A writable table is this load's own: it is published under no retained key.
    let zeros = vb.writable_zeros("layers", DType::BF16, (2, 2)).unwrap();
    assert_eq!(values(&zeros), [0.0; 4]);

    let keys = store.keys();
    assert_eq!(keys.len(), 3);
    for (name, dtype) in [("inv_freq", "bf16"), ("rows", "u32"), ("pad", "f32")] {
        let key = key_of(&keys, &format!("model.rotary_emb.{name}"));
        // The producer of a module's constants is part of every stored key of one.
        assert!(
            key.to_string()
                .starts_with(&format!("|{dtype}|row_major|model.rotary_emb.{name}|")),
            "{key}"
        );
        assert!(
            key.to_string().contains("|computed:weights::VarBuilder:"),
            "{key}"
        );
    }
}

// ---- Weight layouts ---------------------------------------------------------------------------

/// Every combination of `Rows` and `Tiles` transforms each matrix according to the layout
/// specification across 1-, 2-, and 4-byte elements and 2D/3D stacks, zero-padding swizzled
/// tiles and rejecting shapes that violate divisibility or rank invariants.
#[test]
fn weight_layout_arrange_covers_all_rows_and_tiles_combinations() {
    let all_rows = [
        Rows::Stored,
        Rows::Shuffled { gated: false },
        Rows::Shuffled { gated: true },
        Rows::Interleaved { block: 8 },
    ];
    let all_tiles = [
        Tiles::RowMajor,
        Tiles::BlockMajorK,
        Tiles::Swizzled,
        Tiles::SwizzledK,
        Tiles::Blocked {
            rows: 32,
            columns: 32,
            width: 16,
            column_major: false,
        },
        Tiles::Blocked {
            rows: 32,
            columns: 32,
            width: 16,
            column_major: true,
        },
        Tiles::Xor {
            rows: 32,
            width: 16,
            period: 4,
        },
    ];

    // Expected element index inside one matrix for each (Rows, Tiles) combination.
    let expected_row = |rows_mode: Rows, r: usize, rows: usize| -> usize {
        match rows_mode {
            Rows::Stored => r,
            Rows::Shuffled { gated } => {
                let half = rows / 2;
                let inter = if gated {
                    if r < half { 2 * r } else { 2 * (r - half) + 1 }
                } else {
                    r
                };
                (inter / 32) * 32 + (inter % 4) * 8 + (inter % 32) / 4
            }
            Rows::Interleaved { block } => {
                let block = block as usize;
                let index = r % (rows / 2);
                let group = 2 * (index / block) + usize::from(r < rows / 2);
                group * block + index % block
            }
            // A stored row lands on several rows: its own cases follow the swizzle cases.
            Rows::Expanded { .. } => unreachable!("not one of `all_rows`"),
        }
    };

    for &element in &[1usize, 2, 4] {
        for &shape in &[&[64usize, 64][..], &[3usize, 256, 64][..]] {
            let total_elems: usize = shape.iter().product();
            let src: Vec<u8> = (0..total_elems * element)
                .map(|i| ((i * 131 + i / 251 + 17) & 0xff) as u8)
                .collect();
            let (matrices, rows, cols) = match *shape {
                [r, c] => (1, r, c),
                [m, r, c] => (m, r, c),
                _ => unreachable!(),
            };

            for &rows_mode in &all_rows {
                for &tiles in &all_tiles {
                    let layout = Layout::new(rows_mode, tiles);
                    let got = arrange(&src, shape, element, layout).unwrap();
                    let held = layout.extents(shape);
                    let held_elems: usize = held.iter().product();
                    assert_eq!(got.len(), held_elems * element, "{layout} {shape:?}");

                    let padded_rows = if matches!(tiles, Tiles::Swizzled | Tiles::SwizzledK) {
                        rows.div_ceil(128) * 128
                    } else {
                        rows
                    };
                    let padded_cols = if matches!(tiles, Tiles::Swizzled | Tiles::SwizzledK) {
                        cols.div_ceil(4) * 4
                    } else {
                        cols
                    };
                    let mut written = vec![false; held_elems];
                    let src_m_elems = rows * cols;
                    let dst_m_elems = padded_rows * padded_cols;

                    for m in 0..matrices {
                        for r in 0..rows {
                            let dr = expected_row(rows_mode, r, rows);
                            for c in 0..cols {
                                let dst_in_m = match tiles {
                                    Tiles::RowMajor => dr * cols + c,
                                    Tiles::BlockMajorK => {
                                        (c / 64) * (rows * 64) + dr * 64 + (c % 64)
                                    }
                                    Tiles::Blocked { column_major, .. } => {
                                        // Each 32-by-32 tile consists of two 16-column panels.
                                        let tile = if column_major {
                                            (c / 32) * (rows / 32) + dr / 32
                                        } else {
                                            (dr / 32) * (cols / 32) + c / 32
                                        };
                                        tile * 1024 + ((c / 16) % 2) * 512 + dr % 32 * 16 + c % 16
                                    }
                                    Tiles::Xor { .. } => {
                                        // SW32 swaps adjacent 16-byte vectors every four rows.
                                        let base = (dr / 32 * (cols / 32) + c / 32) * 1024;
                                        let offset = dr % 32 * 32 + c % 32;
                                        base + (offset ^ ((offset & 128) >> 3))
                                    }
                                    Tiles::SwizzledK => {
                                        (c / 4 * padded_rows / 128 + dr / 128) * 512
                                            + (dr % 32) * 16
                                            + ((dr % 128) / 32) * 4
                                            + c % 4
                                    }
                                    Tiles::Swizzled => {
                                        (dr / 128) * (128 * padded_cols)
                                            + (dr % 32) * 16
                                            + ((dr % 128) / 32) * 4
                                            + (c / 4) * 512
                                            + (c % 4)
                                    }
                                };
                                let src_idx = m * src_m_elems + r * cols + c;
                                let dst_idx = m * dst_m_elems + dst_in_m;
                                written[dst_idx] = true;
                                assert_eq!(
                                    &got[dst_idx * element..(dst_idx + 1) * element],
                                    &src[src_idx * element..(src_idx + 1) * element],
                                    "{layout} elem={element} m={m} r={r} c={c}"
                                );
                            }
                        }
                    }

                    // Any swizzled padding element must be zero.
                    for (idx, &is_written) in written.iter().enumerate() {
                        if !is_written {
                            assert!(
                                got[idx * element..(idx + 1) * element]
                                    .iter()
                                    .all(|&b| b == 0),
                                "{layout} non-zero padding at elem {idx}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Non-multiple swizzled dimensions pad to 128x4 and place entries at the exact atom offset.
    let small_src: Vec<u8> = (0..16).map(|i| 0x30 + i).collect();
    let swizzled = arrange(
        &small_src,
        &[4, 4],
        1,
        Layout::new(Rows::Stored, Tiles::Swizzled),
    )
    .unwrap();
    assert_eq!(swizzled.len(), 128 * 4);
    for r in 0..4 {
        for c in 0..4 {
            assert_eq!(swizzled[c + 16 * r], small_src[r * 4 + c]);
        }
    }
    assert_eq!(swizzled.iter().filter(|&&b| b != 0).count(), 16);

    // Expanded rows state each stored row `block` times before the tiles: two scale rows of a
    // weight scaled in blocks of 32 rows hold the 64 rows of one 128x4 atom.
    let expanded_layout = Layout::new(Rows::Expanded { block: 32 }, Tiles::Swizzled);
    assert_eq!(expanded_layout.extents(&[2, 4]), vec![128, 4]);
    let expanded = arrange(&small_src[..8], &[2, 4], 1, expanded_layout).unwrap();
    assert_eq!(expanded.len(), 128 * 4);
    for r in 0..64 {
        for c in 0..4 {
            assert_eq!(
                expanded[c + (r % 32) * 16 + (r / 32) * 4],
                small_src[(r / 32) * 4 + c]
            );
        }
    }
    assert_eq!(expanded.iter().filter(|&&b| b != 0).count(), 64 * 4);

    // Invalid rank and divisibility are refused by `check_arrange`.
    assert!(check_arrange("w", &[64], Layout::new(Rows::Stored, Tiles::Swizzled)).is_err());
    assert!(
        check_arrange(
            "w",
            &[16, 64],
            Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor)
        )
        .is_err()
    );
    assert!(
        check_arrange(
            "w",
            &[32, 32],
            Layout::new(Rows::Stored, Tiles::BlockMajorK)
        )
        .is_err()
    );
    assert!(
        check_arrange(
            "w",
            &[4, 4],
            Layout::new(Rows::Expanded { block: 0 }, Tiles::Swizzled)
        )
        .is_err()
    );
}

/// The rows `rows` of each `[rows, columns]` matrix of `bytes` (`element`-byte elements), each
/// followed by `zeros` zero rows: a matrix's halves extended separately when `rows` is half of
/// the matrix's rows.
fn extend_rows(
    bytes: &[u8],
    (rows, columns): (usize, usize),
    zeros: usize,
    element: usize,
) -> Vec<u8> {
    let run = rows * columns * element;
    bytes
        .chunks(run)
        .flat_map(|part| [part.to_vec(), vec![0; zeros * columns * element]])
        .flatten()
        .collect()
}

/// Each row of `columns` elements of `bytes` followed by `zeros` zero elements.
fn extend_columns(bytes: &[u8], columns: usize, zeros: usize, element: usize) -> Vec<u8> {
    bytes
        .chunks(columns * element)
        .flat_map(|row| [row.to_vec(), vec![0; zeros * element]])
        .flatten()
        .collect()
}

/// A padded layout extends each matrix with zeros after its rows are ordered and before its
/// elements are tiled. A gated stack of experts whose width (48 rows a half) is no multiple of
/// the routed products' 64 holds, padded to whole 128-row tiles, what FlashInfer prepares for
/// such an expert: each half extended by 16 zero rows, then interleaved and shuffled. A down
/// stack padded to whole 64-element blocks holds each row's elements, then zeros. The block
/// scales' 128x4 tiles pad an unpadded stack as the codes' padding pads it. Aligned extents are
/// held unchanged.
#[test]
fn a_padded_layout_extends_each_half_of_an_expert_and_each_row_with_zeros() {
    let (experts, half, padded_half, features) = (2, 48, 64, 64);
    for element in [1usize, 2] {
        let pattern = |count: usize| -> Vec<u8> {
            (0..count * element)
                .map(|i| ((i * 131 + 17) % 251 + 1) as u8)
                .collect()
        };

        // The gated stack: each expert's up rows, then its gate rows.
        let up_gate = pattern(experts * 2 * half * features);
        let halves = extend_rows(&up_gate, (half, features), padded_half - half, element);
        for tiles in [Tiles::RowMajor, Tiles::BlockMajorK] {
            let padded = Layout::new(Rows::Shuffled { gated: true }, tiles).padded(128, 1);
            let shape = [experts, 2 * half, features];
            assert_eq!(padded.extents(&shape), [experts, 2 * padded_half, features]);
            assert_eq!(
                arrange(&up_gate, &shape, element, padded).unwrap(),
                arrange(
                    &halves,
                    &[experts, 2 * padded_half, features],
                    element,
                    Layout::new(Rows::Shuffled { gated: true }, tiles),
                )
                .unwrap(),
                "{padded}, {element}-byte elements"
            );
        }
        let scales = Layout::new(Rows::Shuffled { gated: true }, Tiles::Swizzled);
        assert_eq!(
            arrange(&up_gate, &[experts, 2 * half, features], element, scales).unwrap(),
            arrange(
                &halves,
                &[experts, 2 * padded_half, features],
                element,
                scales
            )
            .unwrap(),
            "{scales}, {element}-byte elements"
        );

        // The down stack: each expert's features over its width.
        let (width, padded_width) = (40, 64);
        let down = pattern(experts * features * width);
        let rows = extend_columns(&down, width, padded_width - width, element);
        for tiles in [Tiles::RowMajor, Tiles::BlockMajorK] {
            let padded = Layout::new(Rows::Shuffled { gated: false }, tiles).padded(1, 64);
            let shape = [experts, features, width];
            assert_eq!(padded.extents(&shape), [experts, features, padded_width]);
            assert_eq!(
                arrange(&down, &shape, element, padded).unwrap(),
                arrange(
                    &rows,
                    &[experts, features, padded_width],
                    element,
                    Layout::new(Rows::Shuffled { gated: false }, tiles),
                )
                .unwrap(),
                "{padded}, {element}-byte elements"
            );
        }
        // An expert of 160 columns has 10 blocks a row, its padding to 192 columns 12.
        let scales = Layout::new(Rows::Shuffled { gated: false }, Tiles::Swizzled);
        let (blocks, padded_blocks) = (10, 12);
        let down_scales = pattern(experts * features * blocks);
        assert_eq!(
            arrange(&down_scales, &[experts, features, blocks], element, scales).unwrap(),
            arrange(
                &extend_columns(&down_scales, blocks, padded_blocks - blocks, element),
                &[experts, features, padded_blocks],
                element,
                scales
            )
            .unwrap(),
            "{scales}, {element}-byte elements"
        );

        // Aligned extents gain no zeros.
        let aligned = Layout::new(Rows::Shuffled { gated: true }, Tiles::RowMajor);
        assert_eq!(
            arrange(
                &halves,
                &[experts, 2 * padded_half, features],
                element,
                aligned.padded(128, 1)
            )
            .unwrap(),
            arrange(
                &halves,
                &[experts, 2 * padded_half, features],
                element,
                aligned
            )
            .unwrap()
        );
    }
}

/// Loading one tensor under distinct layouts publishes separate retained keys, returns padded
/// extents for swizzled layouts, and agrees with a meta load on both extents and refusals.
#[test]
fn weight_loader_publishes_arranged_layouts_under_distinct_keys() {
    let directory = tempfile::tempdir().unwrap();
    let scales: Vec<u8> = (0..16).map(|byte| 0x30 + byte).collect();
    let weights = vec![1_u8; 32 * 64 * 2];
    write_checkpoint(
        directory.path(),
        &[&[
            ("w_scale", DType::U8, vec![4, 4], scales.clone()),
            ("w_bf16", DType::BF16, vec![32, 64], weights),
        ]],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);

    let swizzled_layout = Layout::new(Rows::Stored, Tiles::Swizzled);
    let swizzled = loader
        .load(
            "w_scale",
            &region("w_scale", (4, 4)),
            swizzled_layout,
            &Shape::from((4, 4)),
            None,
            false,
        )
        .unwrap();
    assert_eq!(swizzled.dims(), [128, 4]);
    let table = bytes(&swizzled);
    for r in 0..4 {
        for c in 0..4 {
            assert_eq!(table[c + 16 * r], scales[r * 4 + c]);
        }
    }

    let up_gate_k = Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK);
    let packed = loader
        .load(
            "w_bf16",
            &region("w_bf16", (32, 64)),
            up_gate_k,
            &Shape::from((32, 64)),
            None,
            false,
        )
        .unwrap();
    assert_eq!(packed.dims(), [32, 64]);

    let keys = store.keys();
    assert_eq!(key_of(&keys, "|w_scale[").layout, swizzled_layout);
    assert!(
        key_of(&keys, "|w_bf16[")
            .to_string()
            .contains("|up_gate_block_k|")
    );

    // Meta loader agrees on held extents for swizzled and block-K layouts without reading payloads.
    let meta_store = MetaWeights::new();
    let meta = CheckpointLoader::new(&checkpoint, &meta_store, None);
    let meta_swizzled = meta
        .load(
            "w_scale",
            &region("w_scale", (4, 4)),
            swizzled_layout,
            &Shape::from((4, 4)),
            None,
            false,
        )
        .unwrap();
    assert_eq!(meta_swizzled.dims(), [128, 4]);
}

// ---- Stages and policies ----------------------------------------------------------------------

/// A pipeline's stages keep their indexes apart; one loader reborrows another checkpoint and
/// keeps the store, so the two stages share the conversion path and its retained weights.
#[test]
fn a_loader_borrows_another_stage_s_checkpoint_and_keeps_the_store() {
    let root = tempfile::tempdir().unwrap();
    let (transformer, vae) = (root.path().join("transformer"), root.path().join("vae"));
    std::fs::create_dir_all(&transformer).unwrap();
    std::fs::create_dir_all(&vae).unwrap();
    write_checkpoint(
        &transformer,
        &[&stored(DType::BF16, &[("weight", vec![2], vec![1.0, 2.0])])],
    );
    write_checkpoint(
        &vae,
        &[&stored(DType::BF16, &[("weight", vec![2], vec![1.0, 2.0])])],
    );

    let transformer = Checkpoint::open(&transformer).unwrap();
    let vae = Checkpoint::open(&vae).unwrap();
    let store = CpuWeights::new();
    let loader = CheckpointLoader::new(&transformer, &store, Some(DType::F32));

    let first = load(&loader, &region("weight", 2), 2);
    let second = load(&loader.reborrow(&vae).unwrap(), &region("weight", 2), 2);
    assert_eq!((first.dtype(), second.dtype()), (DType::F32, DType::F32));

    // Read again through the first loader: the store holds it, nothing is published a third
    // time.
    load(&loader, &region("weight", 2), 2);

    // Same tensor name, same bytes, two stages: the keys differ by the file that holds them.
    let keys = store.keys();
    assert_eq!(keys.len(), 2);
    assert_ne!(keys[0].files, keys[1].files);

    // A policy that does not describe a stage is refused when the loader is borrowed for it:
    // an encoded stage is not read at a stated floating-point type.
    let encoded = root.path().join("encoded");
    std::fs::create_dir_all(&encoded).unwrap();
    write_checkpoint(
        &encoded,
        &[&[("weight", DType::F8E4M3, vec![2], vec![0x38; 2])]],
    );
    let encoded = Checkpoint::open(&encoded).unwrap();
    let refused = loader.reborrow(&encoded).err().unwrap();
    assert!(
        matches!(refused, weights::Error::Policy { .. }),
        "{refused}"
    );
}

// ---- Meta loads -------------------------------------------------------------------------------

/// A dense checkpoint: a projection, a row-parallel matrix, two fusable parts and a
/// weight-normalized pair, all BF16 with values in every byte.
fn dense_checkpoint(directory: &Path) -> Checkpoint {
    let numbers = |count: usize| (1..=count).map(|value| value as f32).collect::<Vec<_>>();
    write_checkpoint(
        directory,
        &[&stored(
            DType::BF16,
            &[
                ("proj.weight", vec![4, 8], numbers(32)),
                ("rows.weight", vec![4, 8], numbers(32)),
                ("experts.0.up", vec![2, 8], numbers(16)),
                ("experts.0.gate", vec![2, 8], numbers(16)),
                ("conv.weight_v", vec![2, 3, 1], numbers(6)),
                ("conv.weight_g", vec![2, 1, 1], numbers(2)),
            ],
        )],
    );
    Checkpoint::open(directory).unwrap()
}

/// Every kind of dense load, in one order: a pinned region, a strided column block, fused
/// parts, a tensor-parallel block of each part, a weight-normalized weight and a computed
/// constant; each as its element type and extents.
fn dense_loads(loader: &dyn WeightLoader) -> Vec<(DType, Vec<usize>)> {
    let parts = vec!["experts.0.up".to_owned(), "experts.0.gate".to_owned()];
    let fused = |shape: (usize, usize), block| {
        loader
            .load(
                "experts.0.up_gate",
                &WeightSource::Parts {
                    parts: parts.clone(),
                    shape: Shape::from(shape),
                    block,
                },
                Layout::ROW_MAJOR,
                &Shape::from(shape),
                None,
                false,
            )
            .unwrap()
    };

    let loaded = [
        loader
            .load(
                "proj.weight",
                &region("proj.weight", (4, 8)),
                Layout::ROW_MAJOR,
                &Shape::from((4, 8)),
                Some(DType::F32),
                true,
            )
            .unwrap(),
        load(
            loader,
            &WeightSource::Strided {
                tensor: "rows.weight".to_owned(),
                start: 4,
                shape: Shape::from((4, 4)),
                row_stride: 8,
            },
            (4, 4),
        ),
        fused((4, 8), None),
        fused(
            (4, 4),
            Some(PartBlock {
                start: 4,
                rows: 2,
                columns: 4,
                row_stride: 8,
            }),
        ),
        loader
            .weight_norm("conv.weight", "conv.weight_v", "conv.weight_g", None)
            .unwrap(),
        loader
            .constant(
                "table",
                DType::I32,
                &Shape::from(2),
                &[1, 0, 0, 0, 2, 0, 0, 0],
                "test",
            )
            .unwrap(),
    ];
    loaded
        .iter()
        .map(|tensor| (tensor.dtype(), tensor.dims().to_vec()))
        .collect()
}

/// A meta load of a dense checkpoint returns the element type and extents a load that reads
/// the payload returns for every kind of source, as meta tensors, and reads no tensor of the
/// checkpoint.
#[test]
fn a_meta_load_returns_what_a_load_of_the_payload_returns() {
    let directory = tempfile::tempdir().unwrap();
    let checkpoint = dense_checkpoint(directory.path());

    let store = MetaWeights::new();

    let meta = CheckpointLoader::new(&checkpoint, &store, None);
    let from_headers = dense_loads(&meta);
    assert_eq!(
        checkpoint.reading().0,
        Vec::<String>::new(),
        "a meta load reads no tensor"
    );

    let store = CpuWeights::new();
    let from_payload = dense_loads(&CheckpointLoader::new(&checkpoint, &store, None));
    assert_eq!(from_headers, from_payload);
    assert_eq!(
        from_headers,
        [
            (DType::F32, vec![4, 8]),
            (DType::BF16, vec![4, 4]),
            (DType::BF16, vec![4, 8]),
            (DType::BF16, vec![4, 4]),
            (DType::BF16, vec![2, 3, 1]),
            (DType::I32, vec![2]),
        ]
    );

    // A meta weight is a tensor of the meta device with no data to read, and a key asked for
    // twice is the same tensor, as a retained store returns a key it holds.
    let weight = load(&meta, &region("proj.weight", (4, 8)), (4, 8));
    assert!(!matches!(weight.device(), Device::Cpu));
    assert!(
        weight.to_vec2::<f32>().is_err(),
        "a meta tensor has no data"
    );

    let again = load(&meta, &region("proj.weight", (4, 8)), (4, 8));
    let address = |tensor: &Tensor| ops::operand(tensor).unwrap().address();
    assert_eq!(address(&weight), address(&again));
    let other = load(&meta, &region("rows.weight", (4, 8)), (4, 8));
    assert_ne!(address(&weight), address(&other));

    // A loader borrowed for another checkpoint shares the meta tensors.
    let borrowed = meta.reborrow(&checkpoint).unwrap();
    let shared = load(&borrowed, &region("proj.weight", (4, 8)), (4, 8));
    assert_eq!(address(&weight), address(&shared));
}

/// What the header contradicts is refused by a meta load with the other load's own refusal: a
/// region past its tensor, parts of different tails, a gain of the wrong length and an expert
/// stack whose block scales are not the linear table of its values.
#[test]
fn a_meta_load_refuses_what_the_header_contradicts() {
    let directory = tempfile::tempdir().unwrap();
    let checkpoint = dense_checkpoint(directory.path());
    let store = CpuWeights::new();
    let payload = CheckpointLoader::new(&checkpoint, &store, None);
    let store = MetaWeights::new();
    let meta = CheckpointLoader::new(&checkpoint, &store, None);

    let past = region("proj.weight", (8, 8));
    let tails = WeightSource::Parts {
        parts: vec!["experts.0.up".to_owned(), "conv.weight_v".to_owned()],
        shape: Shape::from((4, 8)),
        block: None,
    };
    for (source, shape, layout) in [
        (&past, (8, 8), Layout::ROW_MAJOR),
        (&tails, (4, 8), Layout::ROW_MAJOR),
        (
            &region("proj.weight", (4, 8)),
            (4, 8),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor),
        ),
        (
            &region("proj.weight", (4, 8)),
            (4, 8),
            Layout::new(Rows::Stored, Tiles::BlockMajorK),
        ),
    ] {
        let refusal = |loader: &dyn WeightLoader| {
            loader
                .load("weight", source, layout, &Shape::from(shape), None, false)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(refusal(&meta), refusal(&payload));
    }

    let gain = |loader: &dyn WeightLoader| {
        loader
            .weight_norm("conv.weight", "conv.weight_v", "proj.weight", None)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(gain(&meta), gain(&payload));
}

/// A tensor scale is read and refused by its value over every store: a zero scale encodes no
/// product, whether the load publishes its weights or states meta tensors.
#[test]
fn a_tensor_scale_is_refused_by_its_value_over_every_store() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(
        directory.path(),
        &[&[(
            "proj.weight_scale_2",
            DType::F32,
            vec![1],
            encode(DType::F32, &[0.0]),
        )]],
    );
    let checkpoint = Checkpoint::open(directory.path()).unwrap();
    let (store, meta) = (CpuWeights::new(), MetaWeights::new());

    for loader in [
        CheckpointLoader::new(&checkpoint, &store, None),
        CheckpointLoader::new(&checkpoint, &meta, None),
    ] {
        let refused = loader.tensor_scale("proj.weight_scale_2").unwrap_err();
        assert!(
            refused.to_string().contains("not a positive number"),
            "{refused}"
        );
    }
}
