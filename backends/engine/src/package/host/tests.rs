use std::collections::HashMap;
use std::path::PathBuf;

use hlse::mesh::Split;
use registry::Handles;
use tensor::{DType, Device, Tensor};

use super::{Files, Runtime, Slot, Weights, code, lend_slot, rebind_slot};

const ROW_MAJOR: hlse::checkpoint::Layout = hlse::checkpoint::Layout::ROW_MAJOR;

/// A model opened again after a trap reads its weights from what its first `open` read: the
/// new instance's host has no loader, and a weight stored as it is read binds the tensor the
/// first `open` read.
#[test]
fn a_model_opened_again_reads_its_weights_without_a_loader() {
    let weight = Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap();
    let name = "layers.0.mlp.down_proj.weight";
    let mut host = Runtime::reopened(
        Files::at(PathBuf::from("/nonexistent")),
        Weights {
            tensors: HashMap::from([(name.to_owned(), weight)]),
            extents: HashMap::from([(name.to_owned(), (vec![2, 3], DType::BF16))]),
            ..Weights::default()
        },
    );
    let mut handles = Handles::new();

    let handle = host
        .checkpoint_tensor(
            &mut handles,
            name,
            (0, Split::WHOLE),
            DType::BF16,
            ROW_MAJOR,
            false,
        )
        .expect("a weight the first open read");
    assert_eq!(host.tensor(&handles, handle).unwrap().dims(), [2, 3]);

    // A weight the first open did not read needs the loader a reopened host has none of.
    let refused = host.checkpoint_tensor(
        &mut handles,
        "layers.1.mlp.down_proj.weight",
        (0, Split::WHOLE),
        DType::BF16,
        ROW_MAJOR,
        false,
    );
    assert!(refused.is_err());
}

/// A tensor lent to another instance for a reference call and written there in place is
/// still the caller's object once the call returns, so the identity the step's contexts are
/// lent under (a present half) names it for the forward's later calls; one the reference
/// bound anew is bound back to the caller's handle.
#[test]
fn a_reference_call_keeps_the_identity_of_a_tensor_it_wrote_in_place() {
    use hlse::abi::Argument;
    use hlse_core::Access;

    let mut host = Runtime::reopened(Files::at(PathBuf::from("/nonexistent")), Weights::default());
    let (mut caller, mut callee) = (Handles::new(), Handles::new());
    // A tensor the reference writes in place, as a step's present half is.
    let in_place = Tensor::zeros((0,), DType::U8, &Device::Cpu).unwrap();
    let written = lend_slot(&mut caller, Slot::Bound(in_place), Access::Write);
    let output = lend_slot(
        &mut caller,
        Slot::Bound(Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap()),
        Access::Write,
    );
    let identity = |handles: &Handles<_>, handle| registry::koid(handles, handle).unwrap();
    let (kept, replaced) = (identity(&caller, written), identity(&caller, output));

    let arguments = [Argument::Write(written), Argument::Write(output)];
    let (listed, lent) = host
        .bridge_arguments(&arguments, &caller, &mut callee)
        .unwrap();
    // The reference binds a tensor of its own at the second handle.
    let Argument::Write(there) = listed[1] else {
        panic!("a written tensor is bridged written");
    };
    let fresh = Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap();
    rebind_slot(&mut callee, there, Slot::Bound(fresh.clone())).unwrap();
    host.return_bridged(
        lent,
        Ok(Vec::new()),
        "paged_attention",
        &mut caller,
        &mut callee,
    )
    .unwrap();

    assert_eq!(identity(&caller, written), kept);
    assert_ne!(identity(&caller, output), replaced);
    assert!(host.tensor(&caller, output).unwrap().same_storage(&fresh));
}

/// A weight read in another floating type than the checkpoint stores loads converted through
/// the weight store, without the stored type and without a writable table; a read in the
/// stored type loads as stored; and a host opened again without a loader serves both from
/// the first open's reads.
#[test]
fn a_read_in_another_floating_type_publishes_the_converted_weight_alone() {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use safetensors::tensor::{Dtype as SafeDtype, TensorView};
    use weights::{Checkpoint, CheckpointLoader, RetainedWeights, Shape, WeightKey};

    #[derive(Default)]
    struct RecordingStore {
        published: Mutex<Vec<(String, DType, Vec<usize>)>>,
        writable: Mutex<Vec<String>>,
    }

    impl RetainedWeights for RecordingStore {
        fn retained(&self, _key: &WeightKey, _shape: &Shape) -> weights::Result<Option<Tensor>> {
            Ok(None)
        }

        fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> weights::Result<Tensor> {
            self.published.lock().unwrap().push((
                key.tensors.join(","),
                key.dtype,
                shape.dims().to_vec(),
            ));
            let tensor = match key.dtype {
                DType::F32 => {
                    let vals: Vec<f32> = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect();
                    Tensor::from_vec(vals, shape.clone(), &Device::Cpu)?
                }
                DType::F16 => {
                    let vals: Vec<half::f16> = bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(half::f16::from_le_bytes)
                        .collect();
                    Tensor::from_vec(vals, shape.clone(), &Device::Cpu)?
                }
                other => panic!("unexpected dtype {other:?}"),
            };
            Ok(tensor)
        }

        fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
            self.writable.lock().unwrap().push(key.tensors.join(","));
            Ok(Tensor::zeros(shape.clone(), key.dtype, &Device::Cpu)?)
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let keep_bytes: Vec<u8> = [5.0f32, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensors = BTreeMap::from([
        (
            "cast.weight".to_owned(),
            TensorView::new(SafeDtype::F32, vec![2, 2], &f32_bytes).unwrap(),
        ),
        (
            "keep.weight".to_owned(),
            TensorView::new(SafeDtype::F32, vec![2], &keep_bytes).unwrap(),
        ),
    ]);
    let shard = dir.path().join("model.safetensors");
    safetensors::serialize_to_file(&tensors, None, &shard).unwrap();

    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let store = Arc::new(RecordingStore::default());
    let loader = CheckpointLoader::new(&checkpoint, store.as_ref(), None);
    let mut host = Runtime::new(Files::at(dir.path().to_path_buf()));
    let mut handles = Handles::new();

    // SAFETY: `loader` outlives all calls before `end_lending`.
    host.opening = Some(super::Opening {
        loader: Some(std::ptr::from_ref(&loader).cast::<weights::CheckpointLoader<'static>>()),
        ..super::Opening::default()
    });
    let read = |host: &mut Runtime, handles: &mut Handles<_>, name: &str, dtype| {
        host.checkpoint_tensor(handles, name, (0, Split::WHOLE), dtype, ROW_MAJOR, false)
            .unwrap()
    };
    let cast = read(&mut host, &mut handles, "cast.weight", DType::F16);
    let keep = read(&mut host, &mut handles, "keep.weight", DType::F32);
    host.end_lending(&mut handles);

    assert_eq!(host.tensor(&handles, cast).unwrap().dtype(), DType::F16);
    assert_eq!(host.tensor(&handles, keep).unwrap().dtype(), DType::F32);
    assert!(store.writable.lock().unwrap().is_empty());
    assert_eq!(
        store.published.lock().unwrap().clone(),
        vec![
            ("cast.weight".to_owned(), DType::F16, vec![2, 2]),
            ("keep.weight".to_owned(), DType::F32, vec![2]),
        ]
    );

    let mut reopened = Runtime::reopened(
        Files::at(PathBuf::from("/nonexistent")),
        std::mem::take(&mut host.weights),
    );
    let mut reopen_handles = Handles::new();
    let cast = read(
        &mut reopened,
        &mut reopen_handles,
        "cast.weight",
        DType::F16,
    );
    let keep = read(
        &mut reopened,
        &mut reopen_handles,
        "keep.weight",
        DType::F32,
    );
    reopened.end_lending(&mut reopen_handles);
    assert_eq!(
        reopened.tensor(&reopen_handles, cast).unwrap().dtype(),
        DType::F16
    );
    assert_eq!(
        reopened.tensor(&reopen_handles, keep).unwrap().dtype(),
        DType::F32
    );
}

/// A model whose deployment states its drafter as a checkpoint of its own reads the
/// drafter's tensors under the `drafter` component through the same reads as its own, and
/// the drafter's `config.json` below it; each weight is kept under the files it was read
/// from, so the drafter's under the drafter's own. A model of a deployment that states no
/// drafter is told which options state one.
#[test]
fn a_drafter_released_apart_is_read_as_a_component_of_the_models_checkpoint() {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use hlse::checkpoint::DRAFTER;
    use safetensors::tensor::{Dtype as SafeDtype, TensorView};
    use weights::{CheckpointLoader, FileIdentity, RetainedWeights, Shape, WeightKey};

    /// The files each published weight was keyed by, by its tensors.
    #[derive(Default)]
    struct KeyedStore(Mutex<BTreeMap<String, Vec<FileIdentity>>>);

    impl RetainedWeights for KeyedStore {
        fn retained(&self, _key: &WeightKey, _shape: &Shape) -> weights::Result<Option<Tensor>> {
            Ok(None)
        }

        fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> weights::Result<Tensor> {
            self.0
                .lock()
                .unwrap()
                .insert(key.tensors.join(","), key.files.clone());
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            Ok(Tensor::from_vec(values, shape.clone(), &Device::Cpu)?)
        }

        fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
            Ok(Tensor::zeros(shape.clone(), key.dtype, &Device::Cpu)?)
        }
    }

    /// A transformers checkpoint in `directory` of one F32 tensor `name` and `config`.
    fn write(directory: &std::path::Path, name: &str, values: [f32; 2], config: &str) {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensors = BTreeMap::from([(
            name.to_owned(),
            TensorView::new(SafeDtype::F32, vec![2], &bytes).unwrap(),
        )]);
        safetensors::serialize_to_file(&tensors, None, &directory.join("model.safetensors"))
            .unwrap();
        std::fs::write(directory.join("config.json"), config).unwrap();
    }

    let (target, drafter) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    write(
        target.path(),
        "model.norm.weight",
        [1.0, 2.0],
        r#"{"architectures": ["ErgoForCausalLM"]}"#,
    );
    write(
        drafter.path(),
        "layers.0.input_layernorm.weight",
        [3.0, 4.0],
        r#"{"architectures": ["DSparkDraftModel"], "block_size": 8}"#,
    );
    let checkpoint =
        crate::package::open_checkpoint(target.path(), None, Some(drafter.path())).unwrap();

    let store = KeyedStore::default();
    let loader = CheckpointLoader::new(&checkpoint, &store, None);
    let mut host = Runtime::new(Files::of(&checkpoint));
    let mut handles = Handles::new();
    // SAFETY: `loader` outlives all calls before `end_lending`.
    host.opening = Some(super::Opening {
        loader: Some(std::ptr::from_ref(&loader).cast::<weights::CheckpointLoader<'static>>()),
        ..super::Opening::default()
    });
    let mut read = |name: &str| {
        host.checkpoint_tensor(
            &mut handles,
            name,
            (0, Split::WHOLE),
            DType::F32,
            ROW_MAJOR,
            false,
        )
        .unwrap()
    };
    let drafted = read(&format!("{DRAFTER}.layers.0.input_layernorm.weight"));
    let own = read("model.norm.weight");
    host.end_lending(&mut handles);

    let values = |handle| -> Vec<f32> {
        host.tensor(&handles, handle)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    assert_eq!(values(drafted), [3.0, 4.0]);
    assert_eq!(values(own), [1.0, 2.0]);
    let keys = store.0.lock().unwrap();
    assert_eq!(
        keys["layers.0.input_layernorm.weight"],
        [checkpoint
            .stage(DRAFTER)
            .unwrap()
            .identity("layers.0.input_layernorm.weight")
            .unwrap()
            .clone()]
    );
    assert_ne!(
        keys["layers.0.input_layernorm.weight"],
        keys["model.norm.weight"]
    );

    let config: serde_json::Value = serde_json::from_slice(
        &Files::of(&checkpoint)
            .read(&format!("{DRAFTER}/config.json"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(config["block_size"], 8);

    let alone = crate::package::open_checkpoint(target.path(), None, None).unwrap();
    let refused = Files::of(&alone)
        .read(&format!("{DRAFTER}/config.json"))
        .unwrap_err();
    assert!(refused.contains("speculative_config.model"), "{refused}");
}

/// The base objects of a rank's host over no checkpoint, which a package reaches through
/// `Objects::dispatch_object` as its calls do.
fn rank_objects() -> (registry::Objects, std::sync::Arc<std::sync::Mutex<Runtime>>) {
    let store = std::sync::Arc::new(crate::stats::Store::new());
    let (mut objects, host) = super::runtime_objects(
        Runtime::new(Files::at(PathBuf::from("/nonexistent"))),
        &store,
        std::sync::Arc::new(registry::Unreachable),
    );
    // The calls run in an instance of their own, lent the rank's services when it started.
    let instance = objects.instantiate().unwrap();
    objects.enter(instance);
    (objects, host)
}

/// Calls `method` of `interface` on `handle` as a package does: a boundary fault, or the
/// method's reply (its value, or its refusal's text).
fn call<T: serde::de::DeserializeOwned>(
    objects: &mut registry::Objects,
    (handle, interface): (registry::Handle, &str),
    method: u32,
    input: &impl serde::Serialize,
) -> Result<Result<T, String>, registry::Fault> {
    let input = hlse::abi::encode(input).unwrap();
    let reply = objects.dispatch_object(handle, interface, method, &input)?;
    Ok(reply
        .map(|bytes| hlse::abi::decode::<T>(&bytes[1..]).unwrap())
        .map_err(|error| error.to_string()))
}

const TENSOR: &str = registry::Objects::TENSOR_INTERFACE;

/// A view of a tensor as another element type is a view of its source's storage: from a
/// four-byte buffer broadcast to three rows, a view as `u32` keeps the broadcast stride, so
/// it reaches the source's four bytes and no byte past them, and it is no more writable and
/// lives no longer than its source. A layout that groups into no whole wider element is
/// refused.
#[test]
fn a_view_as_another_element_type_reaches_only_the_bytes_of_its_source() {
    let (mut objects, _host) = rank_objects();
    let buffer = ops::meta_at(0x4000, 4usize, DType::U8).unwrap();
    let lent = super::lend_slot(
        objects.handles_mut(),
        super::Slot::Bound(buffer),
        registry::Access::Write,
    );

    let rows: u32 = call(&mut objects, (lent, TENSOR), 17, &(vec![3u64, 4],))
        .unwrap()
        .unwrap();
    let words: u32 = call(
        &mut objects,
        (rows, TENSOR),
        18,
        &(code(DType::U32).unwrap(),),
    )
    .unwrap()
    .unwrap();
    let shape: Vec<u64> = call(&mut objects, (words, TENSOR), 0, &())
        .unwrap()
        .unwrap();
    let strides: Vec<u64> = call(&mut objects, (words, TENSOR), 13, &())
        .unwrap()
        .unwrap();
    assert_eq!((shape, strides), (vec![3, 1], vec![0, 1]));

    let wide: Result<u32, String> = call(
        &mut objects,
        (rows, TENSOR),
        18,
        &(code(DType::I64).unwrap(),),
    )
    .unwrap();
    assert!(wide.is_err(), "{wide:?}");

    objects.end_call();
    let ended: Result<Result<Vec<u64>, String>, _> = call(&mut objects, (words, TENSOR), 0, &());
    assert_eq!(ended.unwrap_err(), registry::Fault::Stale(words));
}

/// A view names the bytes of its source's storage it reaches, within the bytes its source
/// names and with no more access: a view of a lent head of a buffer that reaches the rest of
/// the buffer is refused, and a view of a tensor lent to read only reads.
#[test]
fn a_view_outside_its_source_or_writing_what_it_reads_is_refused() {
    let (mut objects, _host) = rank_objects();
    let buffer = ops::meta_at(0x6000, 16usize, DType::U8).unwrap();
    let head = buffer.narrow(0, 0, 4).unwrap();
    let lent = super::lend_slot(
        objects.handles_mut(),
        super::Slot::Bound(head),
        registry::Access::Write,
    );

    let whole = super::derive_slot(
        objects.handles_mut(),
        lent,
        super::Slot::Bound(buffer.clone()),
    );
    assert_eq!(whole, Err(registry::Fault::OutOfRange(lent).to_string()));
    let rows: u32 = call(&mut objects, (lent, TENSOR), 3, &(0u32, 1u64, 2u64))
        .unwrap()
        .unwrap();
    assert!(
        call::<u64>(&mut objects, (rows, TENSOR), 14, &())
            .unwrap()
            .is_ok()
    );

    let read = super::lend_slot(
        objects.handles_mut(),
        super::Slot::Bound(buffer.narrow(0, 8, 8).unwrap()),
        registry::Access::Read,
    );
    let narrowed: u32 = call(&mut objects, (read, TENSOR), 3, &(0u32, 0u64, 4u64))
        .unwrap()
        .unwrap();
    let written: Result<Result<(), String>, _> =
        call(&mut objects, (narrowed, TENSOR), 5, &(rows,));
    assert_eq!(written.unwrap_err(), registry::Fault::ReadOnly(narrowed));
}

/// Copying into a declared tensor copies into storage of its own, of its declared shape:
/// a read-only source stays the only handle of its storage, and a source of another shape is
/// refused.
#[test]
fn a_copy_into_a_declared_tensor_writes_storage_of_its_own_of_the_declared_shape() {
    let context = ops::Context::meta(None);
    context.set_kernels(std::sync::Arc::new(
        crate::modules::kernels::meta_generation(0),
    ));
    let _context = context.enter();
    let _packages = ops::packages::enter(crate::runner::graphs::tests::packages());

    let (mut objects, host) = rank_objects();
    let source = ops::meta_at(0x5000, 4usize, DType::U8).unwrap();
    let source = super::lend_slot(
        objects.handles_mut(),
        super::Slot::Bound(source),
        registry::Access::Read,
    );
    let u8 = code(DType::U8).unwrap();
    let device = objects.startup("Device").unwrap();
    let declared: u32 = call(&mut objects, (device, "Device"), 0, &(vec![4u64], u8))
        .unwrap()
        .unwrap();

    let copied: Result<(), String> = call(&mut objects, (declared, TENSOR), 5, &(source,)).unwrap();
    copied.unwrap();
    let address = |handle| {
        let host = service::lock(&host);
        let tensor = host.tensor(objects.handles(), handle).unwrap().clone();
        ops::operand(&tensor).unwrap().address()
    };
    assert_ne!(address(declared), address(source));
    let shape: Vec<u64> = call(&mut objects, (declared, TENSOR), 0, &())
        .unwrap()
        .unwrap();
    assert_eq!(shape, [4]);

    // The source is still read-only, through its handle and through none other.
    let refused: Result<Result<(), String>, _> =
        call(&mut objects, (source, TENSOR), 5, &(declared,));
    assert_eq!(refused.unwrap_err(), registry::Fault::ReadOnly(source));

    let short: u32 = call(&mut objects, (device, "Device"), 0, &(vec![2u64], u8))
        .unwrap()
        .unwrap();
    let mismatched: Result<(), String> =
        call(&mut objects, (short, TENSOR), 5, &(source,)).unwrap();
    assert!(mismatched.unwrap_err().contains("copy_from"));
}

/// The present half of an appended context names no bytes of the base: written, it writes
/// nothing, and through it a kernel is lent the context's field with the base's control data
/// (the rows' tables, lengths and the tokens' slots) read-only.
#[test]
fn the_present_half_of_a_context_lends_the_bases_control_data_read_only() {
    let meta = |dims: &[usize], dtype| ops::meta_tensor(dims, dtype).unwrap();
    let rows = 2;
    let batch = ops::ForwardBatch {
        token_ids: None,
        token_history: None,
        positions: meta(&[rows], DType::I32),
        seq_lens: meta(&[rows], DType::U32),
        query_offsets: meta(&[rows + 1], DType::U32),
        queries: meta(&[rows], DType::U32),
        logits_rows: meta(&[rows], DType::U32),
        decode: true,
        page_size: 4,
        num_tokens: rows as u32,
        max_kv_len: 4,
        content: None,
        live_tokens: None,
        state_offsets: None,
        state_lens: None,
        state_pages: None,
        checkpoints: None,
        checkpoint_pages: None,
        token_pages: None,
        parents: None,
        draws: None,
        following: None,
        draft: None,
        draft_rows: None,
    };
    // One layer of one head of 8 BF16 elements in blocks of 4 positions, the rows on their
    // slots, each token's slot stated.
    let field = |name: &str| crate::storage::context::StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![1, 8],
    };
    let keys = crate::storage::context::ContextLayout::appended_planes(
        "kv",
        (0, 0),
        1,
        vec![field("keys"), field("values")],
    );
    let arena = crate::storage::pool::meta_arena(
        &[keys],
        (4, DType::BF16),
        (rows as u32, 1),
        Default::default(),
    )
    .unwrap();
    // The step's rows are the tables' first `rows`: a view, which a meta tensor takes without
    // an execution context.
    let mut blocks = arena.blocks(0).unwrap().part(0..rows, 0..0).unwrap();
    blocks.slots = Some(meta(&[1, rows], DType::I64));

    let (mut objects, host) = rank_objects();
    let (present, identity) = {
        let mut host = service::lock(&host);
        let marker = Runtime::present(&ops::meta()).unwrap();
        let present = host.lend(objects.handles_mut(), marker, registry::Access::Write);
        let identity = registry::koid(objects.handles(), present).unwrap();
        (present, identity)
    };
    let fields = vec!["keys".to_owned(), "values".to_owned()];
    Runtime::with_step(
        &host,
        &batch,
        vec![(identity, &blocks, fields)],
        None,
        (None, Vec::new()),
        None,
        || {
            let shape: Vec<u64> = call(&mut objects, (present, TENSOR), 0, &())
                .unwrap()
                .unwrap();
            assert_eq!(shape, [0]);

            let (lent, _): (Vec<u32>, Vec<u64>) =
                call(&mut objects, (present, TENSOR), 20, &(0u64, "keys"))
                    .unwrap()
                    .unwrap();
            let [entries, _, _, tables, lengths, _, _, slots, writable, _] = lent[..] else {
                panic!("a field of an appended context is ten tensors, not {lent:?}");
            };
            for control in [tables, lengths, slots, writable] {
                let written: Result<Result<(), String>, _> =
                    call(&mut objects, (control, TENSOR), 5, &(entries,));
                assert_eq!(written.unwrap_err(), registry::Fault::ReadOnly(control));
            }
        },
    );
    service::lock(&host).end_lending(objects.handles_mut());
}

/// A profile run states, for the diagnostic forwards of each bucket, the page-locked bytes the
/// package host's comparison of one of the bucket's calls reads back at once
/// (`Graphs::comparison_staging`): the slots of an index plane the call writes, eight bytes a
/// token, or a page column of the field of an overwritten context the call asks for while it
/// runs, eight bytes a state row, in whole units of 256 bytes. Both reads here are larger than
/// the differences area of 4096 pairs of 8 bytes, which a comparison reads after them.
#[test]
fn a_profile_run_states_the_read_backs_of_the_package_hosts_comparisons() {
    use registry::sanitizer::CompareHook;

    use crate::runner::buckets::Bucket;

    let meta = |dims: &[usize], dtype| ops::meta_tensor(dims, dtype).unwrap();
    // The step's state rows, whose page column of a field is read as 72 000 bytes, and the
    // tokens whose slots of the index plane are read as 48 000 bytes.
    let rows = 9_000;
    let tokens = 6_000;
    let batch = ops::ForwardBatch {
        token_ids: None,
        token_history: None,
        positions: meta(&[tokens], DType::I32),
        seq_lens: meta(&[rows], DType::U32),
        query_offsets: meta(&[rows + 1], DType::U32),
        queries: meta(&[rows], DType::U32),
        logits_rows: meta(&[rows], DType::U32),
        decode: false,
        page_size: 4,
        num_tokens: tokens as u32,
        max_kv_len: 4,
        content: None,
        live_tokens: None,
        state_offsets: Some(meta(&[rows + 1], DType::U32)),
        state_lens: Some(meta(&[rows], DType::U32)),
        state_pages: Some(meta(&[1, rows], DType::I64)),
        checkpoints: Some(meta(&[rows], DType::U32)),
        checkpoint_pages: Some(meta(&[1, rows], DType::I64)),
        token_pages: None,
        parents: None,
        draws: None,
        following: None,
        draft: None,
        draft_rows: None,
    };
    // One layer of index keys of 64 BF16 elements kept once every two of a page's four
    // positions: two entries fill the page's 256-byte part alone, so the keys are a contiguous
    // plane whose rows the tokens' slots name.
    let field = crate::storage::context::StateField {
        name: "keys".to_owned(),
        dtype: DType::BF16,
        dims: vec![1, 64],
    };
    let keys =
        crate::storage::context::ContextLayout::appended_planes("index", (0, 0), 1, vec![field])
            .strides(vec![2]);
    let arena = crate::storage::pool::meta_arena(
        &[keys],
        (4, DType::BF16),
        (rows as u32, 1),
        Default::default(),
    )
    .unwrap();
    let mut blocks = arena.blocks(0).unwrap().part(0..rows, 0..0).unwrap();
    blocks.slots = Some(meta(&[1, tokens], DType::I64));
    let view = arena.view();

    let (mut objects, host) = rank_objects();
    let (keys_present, keys_identity, state_present, state_identity, output) = {
        let mut host = service::lock(&host);
        let keys = host.lend(
            objects.handles_mut(),
            Runtime::present(&ops::meta()).unwrap(),
            registry::Access::Write,
        );
        let state = host.lend(
            objects.handles_mut(),
            Runtime::present(&ops::meta()).unwrap(),
            registry::Access::Write,
        );
        let output = host.lend(
            objects.handles_mut(),
            meta(&[4], DType::F32),
            registry::Access::Write,
        );
        let identity = |handle| registry::koid(objects.handles(), handle).unwrap();
        (keys, identity(keys), state, identity(state), output)
    };
    // The overwritten context keeps one field of eight BF16 elements in each state row's page.
    let overwritten = vec![super::Overwritten {
        present: state_identity,
        row: 0,
        fields: vec!["state".to_owned()],
        elements: vec![8],
        dtypes: vec![DType::BF16],
    }];
    let mut hook = super::compare::SanitizerCompare {
        runtime: std::sync::Arc::clone(&host),
        compare: service::lock(&host).compare(),
    };

    // A package's call of a kernel as the registry makes it while a profile run records: the
    // call begins, the comparison hook records it until it ran, and the hook ends it.
    let record_call = |objects: &mut registry::Objects,
                       hook: &mut super::compare::SanitizerCompare,
                       (key, written): (&str, u32),
                       run: &mut dyn FnMut(&mut registry::Objects)| {
        ops::begin_call(key).unwrap();
        let arguments = [registry::Argument::Write(written)];
        hook.begin_recorded(objects.handles(), key, &arguments, &[written]);
        run(objects);
        hook.end_recorded(key, key).unwrap();
    };

    let graphs = crate::runner::graphs::Graphs::meta(
        std::sync::Arc::new(crate::modules::kernels::meta_generation(1)),
        0,
    );
    let packages = crate::runner::graphs::tests::packages;
    let (plane, state) = (Bucket::decode(2, true), Bucket::decode(4, true));
    Runtime::with_step(
        &host,
        &batch,
        vec![(keys_identity, &blocks, vec!["keys".to_owned()])],
        None,
        (Some(&view), overwritten),
        None,
        || {
            // A call writes the plane of index keys the step lends the package.
            graphs
                .profile_with(&plane, packages(), || {
                    let (lent, _): (Vec<u32>, Vec<u64>) = call(
                        &mut objects,
                        (keys_present, TENSOR),
                        <dyn hlse::objects::Tensor>::CONTEXT_PAGES,
                        &(0u64, "keys"),
                    )
                    .unwrap()
                    .unwrap();
                    record_call(
                        &mut objects,
                        &mut hook,
                        ("plane_writer/decode", lent[0]),
                        &mut |_| {},
                    );
                    Ok(())
                })
                .unwrap();

            // A call asks for the field of the overwritten context while it runs.
            graphs
                .profile_with(&state, packages(), || {
                    let ask = &mut |objects: &mut registry::Objects| {
                        let _: (Vec<u32>, Vec<u64>) = call(
                            objects,
                            (state_present, TENSOR),
                            <dyn hlse::objects::Tensor>::CONTEXT_FIELD,
                            &(0u64, "state"),
                        )
                        .unwrap()
                        .unwrap();
                    };
                    record_call(
                        &mut objects,
                        &mut hook,
                        ("field_reader/decode", output),
                        ask,
                    );
                    Ok(())
                })
                .unwrap();
        },
    );
    service::lock(&host).end_lending(objects.handles_mut());

    let units = |bytes: usize| (bytes as u64).next_multiple_of(256);
    let slots = units(tokens * std::mem::size_of::<i64>());
    let pages = units(rows * std::mem::size_of::<i64>());
    assert_eq!(
        graphs.comparison_staging(std::slice::from_ref(&plane)),
        slots
    );
    assert_eq!(
        graphs.comparison_staging(std::slice::from_ref(&state)),
        pages
    );
    assert_eq!(graphs.comparison_staging(&[plane, state]), pages.max(slots));
}

/// Open-time derived weights computed via `Tensor::new` and kernel launches are retained by
/// canonical provenance (input weights, dead intermediate temporaries, and kernel sources):
/// a second open (even with a different toolchain string, as across a sysroot move) maps the
/// retained tensors with zero recomputation and zero writable tables; changing a packing
/// kernel's source invalidates the key and recomputes; and multi-output groups (shared scratch)
/// plus narrowed multi-step writes match `MetaWeights` key-for-key.
#[test]
fn derived_open_weights_are_retained_by_provenance_and_reused_across_opens() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, HashMap};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use builder::Build;
        use hlse::abi::Argument;
        use ops::compute::Sources;
        use safetensors::tensor::{Dtype as SafeDtype, TensorView};
        use weights::{Checkpoint, CheckpointLoader, RetainedWeights, Shape, WeightKey};

        #[derive(Default)]
        struct CacheStore {
            retained: Mutex<HashMap<String, Tensor>>,
            derived_keys: Mutex<Vec<WeightKey>>,
            derive_misses: AtomicUsize,
            writable_calls: AtomicUsize,
        }

        impl RetainedWeights for CacheStore {
            fn retained(&self, key: &WeightKey, _shape: &Shape) -> weights::Result<Option<Tensor>> {
                Ok(self.retained.lock().unwrap().get(&key.to_string()).cloned())
            }

            fn publish(
                &self,
                key: &WeightKey,
                shape: &Shape,
                _bytes: &[u8],
            ) -> weights::Result<Tensor> {
                let tensor = ops::meta_tensor(shape.clone(), key.dtype)?;
                self.retained
                    .lock()
                    .unwrap()
                    .insert(key.to_string(), tensor.clone());
                Ok(tensor)
            }

            fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
                self.writable_calls.fetch_add(1, Ordering::Relaxed);
                Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
            }

            fn derive(
                &self,
                outputs: &[(&WeightKey, &Shape)],
                write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
            ) -> weights::Result<Vec<Tensor>> {
                let cache = self.retained.lock().unwrap();
                let mut hits = Vec::with_capacity(outputs.len());
                let mut all_hit = true;
                for (key, _) in outputs {
                    if let Some(tensor) = cache.get(&key.to_string()).cloned() {
                        hits.push(tensor);
                    } else {
                        all_hit = false;
                        break;
                    }
                }
                if all_hit {
                    return Ok(hits);
                }
                drop(cache);

                self.derive_misses.fetch_add(1, Ordering::Relaxed);
                let mut fresh = Vec::with_capacity(outputs.len());
                for (key, shape) in outputs {
                    fresh.push(ops::meta_tensor((*shape).clone(), key.dtype)?);
                }
                write(&fresh)?;

                let mut cache = self.retained.lock().unwrap();
                let mut recorded = self.derived_keys.lock().unwrap();
                for ((key, _), tensor) in outputs.iter().zip(&fresh) {
                    cache.insert(key.to_string(), tensor.clone());
                    recorded.push((*key).clone());
                }
                Ok(fresh)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let w_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tensors = BTreeMap::from([(
            "layer.weight".to_owned(),
            TensorView::new(SafeDtype::F32, vec![2, 2], &w_bytes).unwrap(),
        )]);
        safetensors::serialize_to_file(&tensors, None, &dir.path().join("model.safetensors"))
            .unwrap();
        let checkpoint = Checkpoint::open(dir.path()).unwrap();

        let run_open = |store: &dyn RetainedWeights, toolchain: &str, pack_src: &str| {
            let build = Build::new(toolchain, "test-arch", "test-gpu");
            let sources = Sources::of([
                ("test-pkg", "pack.cu", pack_src),
                ("test-pkg", "tmp.cu", "extern \"C\" void tmp() {}"),
            ]);
            let ctx = ops::Context::meta(None);
            ctx.set_kernels(Arc::new(
                ops::Generation::new(1)
                    .with_build(Arc::new(build))
                    .with_sources(Arc::new(sources)),
            ));
            ctx.record_launches();
            let _guard = ctx.enter();

            let loader = CheckpointLoader::new(&checkpoint, store, None);
            let stats_store = std::sync::Arc::new(crate::stats::Store::new());
            let (mut objects, host) = super::runtime_objects(
                Runtime::new(Files::at(dir.path().to_path_buf())),
                &stats_store,
                std::sync::Arc::new(registry::Unreachable),
            );
            let instance = objects.instantiate().unwrap();
            objects.enter(instance);
            let device = objects.startup("Device").unwrap();

            // SAFETY: `loader` outlives all calls before `end_lending`.
            service::lock(&host).opening = Some(super::Opening {
                loader: Some(
                    std::ptr::from_ref(&loader).cast::<weights::CheckpointLoader<'static>>(),
                ),
                ..super::Opening::default()
            });
            let weight = service::lock(&host)
                .checkpoint_tensor(
                    objects.handles_mut(),
                    "layer.weight",
                    (0, Split::WHOLE),
                    DType::F32,
                    ROW_MAJOR,
                    false,
                )
                .unwrap();

            const TMP_FILES: &[hlse::compute::File] = &[hlse::compute::File {
                path: "tmp.cu",
                package: "test-pkg",
                file: "tmp.cu",
            }];
            const PACK_FILES: &[hlse::compute::File] = &[hlse::compute::File {
                path: "pack.cu",
                package: "test-pkg",
                file: "pack.cu",
            }];
            let compile_src =
                |objects: &mut registry::Objects, files: &'static [hlse::compute::File]| -> u32 {
                    let payload = hlse::abi::encode(&(
                        hlse::compute::Source::Cuda {
                            files,
                            module: "build",
                        },
                        Vec::<(&str, hlse::compute::Value)>::new(),
                    ))
                    .unwrap();
                    call::<u32>(objects, (device, "Device"), 3, &(payload,))
                        .unwrap()
                        .unwrap()
                };
            ops::begin_call("test_pack").unwrap();
            let m_tmp = compile_src(&mut objects, TMP_FILES);
            let m_pack = compile_src(&mut objects, PACK_FILES);
            let f32_code = code(DType::F32).unwrap();

            // Dead temporary (`DynamicScale` pattern) consumed by `single_out`.
            let tmp: u32 = call(&mut objects, (device, "Device"), 0, &(vec![1u64], f32_code))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_tmp, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![Argument::Read(weight), Argument::Write(tmp)],
                ),
            )
            .unwrap()
            .unwrap();
            let single_out: u32 =
                call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                    .unwrap()
                    .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Read(tmp),
                        Argument::Write(single_out),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            // Drop the dead temporary before `Model::open` finishes.
            let _: () = call(&mut objects, (tmp, TENSOR), 4, &()).unwrap().unwrap();

            // Multi-output group (`PackExperts` pattern: `b` written by both launches).
            let a: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let b: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let c: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(c),
                        Argument::Write(b),
                        Argument::Integer(1),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(a),
                        Argument::Write(b),
                        Argument::Integer(2),
                    ],
                ),
            )
            .unwrap()
            .unwrap();

            // Narrowed multi-step write (`padded` pattern).
            let padded: u32 = call(
                &mut objects,
                (device, "Device"),
                1,
                &(vec![4u64, 2], f32_code),
            )
            .unwrap()
            .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![Argument::Write(padded), Argument::Integer(3)],
                ),
            )
            .unwrap()
            .unwrap();
            let top: u32 = call(&mut objects, (padded, TENSOR), 3, &(0u32, 0u64, 2u64))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(top),
                        Argument::Integer(4),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            let _: () = call(&mut objects, (top, TENSOR), 4, &()).unwrap().unwrap();
            ops::end_call("test_pack", ops::PACKAGE, (0, 0)).unwrap();

            service::lock(&host).finalize_open(background).unwrap();
            let open_launches = ctx.take_launches();
            service::lock(&host).end_lending(objects.handles_mut());

            let host_guard = service::lock(&host);
            let out_tensors = [single_out, a, b, c, padded]
                .map(|h| host_guard.tensor(objects.handles(), h).unwrap().clone());
            let cloned = host_guard.cloned_from(
                Files::at(dir.path().to_path_buf()),
                Vec::new(),
                hlse::mesh::DeviceMesh::WHOLE,
                ops::family::ExpertOrder::new(),
            );
            (out_tensors, open_launches, cloned)
        };

        let store = CacheStore::default();
        // 1. Cold open: 3 derived groups (`single_out`, `{a,b,c}`, `padded`), 0 writable tables.
        let (first, launches_1, _) = run_open(&store, "tc-sysroot-1", "void pack_v1() {}");
        assert_eq!(launches_1.len(), 1, "meta open must record open_keys call");
        let keys_1: std::collections::BTreeSet<ops::LaunchRecord> = launches_1
            .into_iter()
            .map(|record| record.key_only())
            .collect();
        let modules_1 = crate::modules::kernels::module_keys(&keys_1).unwrap();
        assert_eq!(
            modules_1.len(),
            2,
            "meta open must record both tmp.cu and pack.cu module keys"
        );
        assert_eq!(store.writable_calls.load(Ordering::Relaxed), 0);
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 3);

        // 2. Warm open under a different toolchain string (moved sysroot): 100% cache hit.
        let (second, _, _) = run_open(&store, "tc-sysroot-2", "void pack_v1() {}");
        assert_eq!(store.writable_calls.load(Ordering::Relaxed), 0);
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 3);
        for (one, two) in first.iter().zip(&second) {
            assert!(
                one.same_storage(two),
                "warm open must reuse retained storage"
            );
        }

        // 3. `MetaWeights` produces identical keys with `writable = false` for every derived output
        //    AND caches its derived meta tensors so `clone_instance` (`enter_cached_reopen`) leaves
        //    every derived tensor bound instead of `Slot::Declared` (qwen4-exp MTP-off regression).
        let meta = weights::MetaWeights::new();
        let (meta_outs, _, cloned_meta) = run_open(&meta, "tc-sysroot-2", "void pack_v1() {}");
        let meta_loads = meta.into_loads();
        let meta_derived: Vec<WeightKey> = meta_loads
            .iter()
            .filter(|(k, writable, _)| {
                assert!(!writable, "derived outputs must not be marked writable");
                k.provenance.is_some()
            })
            .map(|(k, _, _)| k.clone())
            .collect();
        assert_eq!(meta_derived, *store.derived_keys.lock().unwrap());

        // Replay `Model::open` over `cloned_meta` under `enter_cached_reopen` (matching
        // `PackageModel::clone_instance` during `generation::measure` when `num_speculative_tokens` changes):
        // open-time kernel launches are no-ops, so every kept `open_tensor_{seq}` must hit the cached
        // meta tensor and stay readable after `end_lending`.
        {
            let stats_store = std::sync::Arc::new(crate::stats::Store::new());
            let (mut objects, host) = super::runtime_objects(
                cloned_meta,
                &stats_store,
                std::sync::Arc::new(registry::Unreachable),
            );
            let instance = objects.instantiate().unwrap();
            objects.enter(instance);
            let device = objects.startup("Device").unwrap();
            let f32_code = code(DType::F32).unwrap();
            let _reopen = super::enter_cached_reopen();
            // Match the exact `Device::temporary` sequence from `run_open`:
            // 0: `tmp` (dead), 1: `single_out` (kept), 2..=4: `a, b, c` (kept), 5: `padded` (kept).
            let _tmp: u32 = call(&mut objects, (device, "Device"), 0, &(vec![1u64], f32_code))
                .unwrap()
                .unwrap();
            let single_out: u32 =
                call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                    .unwrap()
                    .unwrap();
            let a: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let b: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let c: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let padded: u32 = call(
                &mut objects,
                (device, "Device"),
                1,
                &(vec![4u64, 2], f32_code),
            )
            .unwrap()
            .unwrap();
            service::lock(&host).end_lending(objects.handles_mut());
            let host_guard = service::lock(&host);
            for (handle, expected) in [single_out, a, b, c, padded].into_iter().zip(&meta_outs) {
                let bound = host_guard
                    .tensor(objects.handles(), handle)
                    .expect("cached reopen of meta model must bind derived open tensor");
                assert_eq!(bound.dims(), expected.dims());
                assert_eq!(bound.dtype(), expected.dtype());
            }
        }

        // 4. Editing the packing kernel source invalidates all 3 derived groups cleanly.
        let (third, _, _) = run_open(&store, "tc-sysroot-2", "void pack_v2() {}");
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 6);
        for (one, three) in first.iter().zip(&third) {
            assert!(
                !one.same_storage(three),
                "changed kernel source must invalidate retained derived weights"
            );
        }
    })
}

#[test]
fn with_reference_clears_every_lent_pointer_including_sampling() {
    let host = std::sync::Arc::new(std::sync::Mutex::new(Runtime::new(Files::at(
        std::path::PathBuf::new(),
    ))));
    let step = super::Step::dangling_for_test();

    let result: Result<(), &str> = Runtime::with_reference(&host, &step, &[], || {
        let guard = service::lock(&host);
        assert!(guard.step.is_some());
        Err("simulated early error")
    });
    assert_eq!(result, Err("simulated early error"));

    let guard = service::lock(&host);
    assert!(
        guard.step.is_none(),
        "with_reference must drop Step atomically, clearing batch/exchange/state/sampling"
    );
}

#[test]
fn reopened_and_cloned_host_preserve_blocks_and_end_lending_clears_transient_state() {
    let blocks = std::collections::BTreeMap::from([(
        "transformer".to_owned(),
        hlse::mesh::DeviceMesh::WHOLE,
    )]);
    let mut host = Runtime::new(Files::at(std::path::PathBuf::new()))
        .bracketing(vec!["probe_fn".to_owned()])
        .placed_in(blocks.clone());
    host.compare.set_active_for_test(true);

    let cloned = host.cloned_from(
        Files::at(std::path::PathBuf::new()),
        Vec::new(),
        hlse::mesh::DeviceMesh::WHOLE,
        ops::family::ExpertOrder::new(),
    );
    assert_eq!(cloned.blocks.as_ref(), Some(&blocks));

    let mut handles = Handles::new();
    let dummy = ops::meta_tensor(tensor::Shape::from(vec![1]), DType::F32).unwrap();
    let h = host.lend(&mut handles, dummy.clone(), registry::Access::Write);
    host.compare.push_lent_for_test(h, dummy);
    host.end_lending(&mut handles);
    assert!(host.compare.is_clean());
    assert!(
        host.probe
            .as_ref()
            .is_some_and(|probe| service::lock(probe).is_empty())
    );
    assert!(
        host.opening.is_none(),
        "end_lending must drop opening state"
    );

    let reopened = host.reopened_from(
        Files::at(std::path::PathBuf::new()),
        Vec::new(),
        hlse::mesh::DeviceMesh::WHOLE,
        ops::family::ExpertOrder::new(),
    );
    assert_eq!(reopened.blocks.as_ref(), Some(&blocks));
}

#[test]
fn meta_abi_supports_normal_and_start_along_and_files_reject_overflow() {
    let checkpoint =
        std::sync::Arc::new(weights::Checkpoint::config_only(std::path::Path::new(".")));
    let store = std::sync::Arc::new(crate::stats::Store::new());
    let (mut objects, _) = super::Meta::new(checkpoint)
        .into_objects(&store, std::sync::Arc::new(registry::Unreachable));
    let instance = objects.instantiate().unwrap();
    objects.enter(instance);
    let device_handle = objects.startup("Device").expect("Device service handle");

    // Device::normal (method 12) returns one meta F32 tensor per requested shape.
    let handles: Vec<u32> = call(
        &mut objects,
        (device_handle, "Device"),
        12,
        &(vec![vec![2u64, 8u64], vec![16u64]], 42u64),
    )
    .unwrap()
    .unwrap();
    assert_eq!(handles.len(), 2);

    // Module::start_along (method 3) returns 0 handle cleanly on the meta backend.
    let module_handle: u32 = call(
        &mut objects,
        (device_handle, "Device"),
        3,
        &(b"".as_slice()),
    )
    .unwrap()
    .unwrap();
    let started: u32 = call(
        &mut objects,
        (module_handle, "Module"),
        3,
        &(0u32, [1u64, 1, 1], Vec::<registry::Argument>::new()),
    )
    .unwrap()
    .unwrap();
    assert_eq!(started, 0);

    // Overflowing host_tensor shapes and selection ranges return errors without panicking.
    assert!(super::files::host_tensor(&[usize::MAX, 2], DType::F32, &[]).is_err());
    assert!(
        super::files::concatenated(&[("w".to_owned(), vec![(0, vec![(u64::MAX, 2)])])], |_| {
            Some(vec![16])
        },)
        .is_err()
    );
}

/// Regression test for `#1252`: zero-element `Slot::Declared` temporaries (e.g.
/// `MtpChain::propose_steps(..., 0)` returning `[rows, 0]`) materialize cleanly to empty tensors
/// with zero allocation / zero DMA on `take`, `resolve_tensor`, and `read_bytes`, while non-empty
/// unwritten temporaries still fail with `output <handle> was never written`.
#[test]
fn zero_element_declared_output_materializes_while_non_empty_unwritten_still_fails() {
    let (mut objects, host) = rank_objects();
    let device = objects.startup("Device").unwrap();
    let u32_code = code(DType::U32).unwrap();
    let i32_code = code(DType::I32).unwrap();

    // `[4, 0]` zero-element temporary read and taken without launching any kernel.
    let empty_tokens: u32 = call(
        &mut objects,
        (device, "Device"),
        0,
        &(vec![4u64, 0], u32_code),
    )
    .unwrap()
    .unwrap();
    let bytes: Vec<u8> = call(&mut objects, (empty_tokens, TENSOR), 19, &())
        .unwrap()
        .unwrap();
    assert!(bytes.is_empty());

    let taken = service::lock(&host)
        .take(objects.handles_mut(), empty_tokens)
        .expect("zero-element temporary output must materialize cleanly");
    assert_eq!(taken.dims(), [4, 0]);
    assert_eq!(taken.dtype(), DType::U32);
    assert_eq!(taken.elem_count(), 0);

    // Non-empty unwritten `[4, 2]` temporary MUST still fail with `output <h> was never written`.
    let unwritten: u32 = call(
        &mut objects,
        (device, "Device"),
        0,
        &(vec![4u64, 2], i32_code),
    )
    .unwrap()
    .unwrap();
    let err = service::lock(&host)
        .take(objects.handles_mut(), unwritten)
        .expect_err("non-empty unwritten temporary must still be rejected");
    assert!(
        err.contains("was never written"),
        "expected unwritten error, got: {err}"
    );
}

/// Independent lock domains: `ProbeStack`, `RequestStore` (`Scheduler`), and `Compare`
/// (`compares` / `reruns`) operate without acquiring the `Runtime` mutex.
#[test]
fn independent_lock_domains_do_not_contend_with_runtime_lock() {
    use hlse::objects::Scheduler as _;

    let store = std::sync::Arc::new(crate::stats::Store::new());
    let host = Runtime::new(Files::at(PathBuf::from("/nonexistent")))
        .bracketing(vec!["decode_step".to_owned()]);
    let probe = host.probe_stack().expect("probe stack enabled");
    let requests = host.requests_store();
    let compare = host.compare();
    let _ = requests.begin_one(super::Record {
        extra: HashMap::from([("k".to_owned(), "v".to_owned())]),
        computed: 7,
        ..super::Record::default()
    });
    let (_objects, host) =
        super::runtime_objects(host, &store, std::sync::Arc::new(registry::Unreachable));

    // Hold `Runtime` lock across all three independent domain calls; any shared-lock
    // dependency would deadlock here.
    let _held = service::lock(&host);
    service::lock(&probe).bracket(0, false);
    service::lock(&probe).bracket(0, true);
    assert_eq!(requests.request_extra(0, "k").as_deref(), Some("v"));
    assert_eq!(
        requests.request_field(0, hlse::base::RequestField::Computed as u32),
        7
    );
    assert!(compare.reruns());
    assert!(!compare.compares("matmul"));
}

/// Shared wire-dispatch parity: `ObjectWire` enforces joint anti-aliasing borrow checks
/// (`COPY_FROM` self-aliasing) and decodes `(width, fill)` on `TOKEN_HISTORY` identically
/// across both CUDA `Runtime` and Meta `Meta`.
#[test]
fn shared_wire_dispatch_enforces_borrow_and_abi_parity_across_cuda_and_meta_hosts() {
    let checkpoint =
        std::sync::Arc::new(weights::Checkpoint::config_only(std::path::Path::new(".")));
    let store = std::sync::Arc::new(crate::stats::Store::new());
    let (mut meta_objects, meta_host) = super::Meta::new(checkpoint)
        .into_objects(&store, std::sync::Arc::new(registry::Unreachable));
    let meta_inst = meta_objects.instantiate().unwrap();
    meta_objects.enter(meta_inst);
    let meta_dev = meta_objects.startup("Device").unwrap();

    let (mut cuda_objects, _cuda_host) = rank_objects();
    let cuda_dev = cuda_objects.startup("Device").unwrap();

    let u32_code = code(DType::U32).unwrap();
    for (objects, dev) in [(&mut meta_objects, meta_dev), (&mut cuda_objects, cuda_dev)] {
        let t: u32 = call(objects, (dev, "Device"), 0, &(vec![4u64], u32_code))
            .unwrap()
            .unwrap();
        // Self-aliasing `COPY_FROM(t, t)` must fault identically on both Meta and CUDA backends.
        let alias = call::<()>(objects, (t, TENSOR), 5, &(t,));
        assert!(
            alias.is_err(),
            "self-aliasing copy_from must fault under unified TensorBackend"
        );
    }

    // `Device::TOKEN_HISTORY` (method 11) decodes `(width, fill)` on the unified `DeviceBackend`.
    let hist_h: u32 = call(&mut meta_objects, (meta_dev, "Device"), 11, &(8u32, 99u32))
        .unwrap()
        .unwrap();
    let hist_shape: Vec<u64> = call(&mut meta_objects, (hist_h, TENSOR), 0, &())
        .unwrap()
        .unwrap();
    assert_eq!(hist_shape, [1, 8]);
    assert_eq!(service::lock(&meta_host).summary().history, Some((8, 99)));
}

/// During cached `Model::open` reopen (`Runtime::cloned_from` / `enter_cached_reopen`), open-time
/// `compute::module` / `launch` / `plan` calls referencing kernel files that exist ONLY in a
/// hot-update generation's `Generation::with_sources` (absent from gen-0 `SourceScope::sources()`)
/// must succeed on both the model's `Runtime` and a base-dispatched `Kernels` `Runtime`, while
/// reusing a cached-reopen placeholder outside cached reopen must fail explicitly.
#[test]
fn cached_reopen_isolates_open_time_kernel_sources_from_stale_gen0_scope() {
    let scope = ops::SourceScope::new();
    let _scope_guard = scope.enter();

    let source: hlse::compute::Source = hlse::compute::Source::Cuda {
        files: &[hlse::compute::File {
            path: "pack_hot.cu",
            package: "hot_update_pkg",
            file: "pack_hot.cu",
        }],
        module: "pack_hot",
    };
    let encoded = hlse::abi::encode(&(source, Vec::<(&str, hlse::compute::Value)>::new())).unwrap();

    // Verify gen-0 `SourceScope` genuinely lacks the hot-update kernel source, whereas gen 2's
    // `Generation::with_sources` resolves it cleanly.
    let gen0 = std::sync::Arc::new(crate::modules::kernels::generation_in(&scope, 0));
    let gen2_sources = ops::compute::Sources::of([(
        "hot_update_pkg",
        "pack_hot.cu",
        "extern \"C\" __global__ void pack_hot() {}",
    )]);
    let gen2 = std::sync::Arc::new(gen0.next(2).with_sources(std::sync::Arc::new(gen2_sources)));

    let ctx_gen0 = ops::Context::meta(None);
    ctx_gen0.set_kernels(std::sync::Arc::clone(&gen0));
    let ctx_gen2 = ops::Context::meta(None);
    ctx_gen2.set_kernels(std::sync::Arc::clone(&gen2));

    let mut plain_handles = registry::Handles::new();
    let mut plain_host = Runtime::new(Files::default());
    {
        let _g2 = ctx_gen2.enter();
        plain_host
            .compile_module(&mut plain_handles, &encoded)
            .expect("gen-2 with_sources resolves hot-update kernel source");
    }
    {
        let _g0 = ctx_gen0.enter();
        let err = plain_host
            .compile_module(&mut plain_handles, &encoded)
            .expect_err(
                "stale gen-0 scope must reject hot-update-only source outside cached reopen",
            );
        assert!(
            err.contains("hot_update_pkg") || err.contains("pack_hot.cu"),
            "{err}"
        );
    }

    // 1. Model host in cached reopen (`cloned_from` sets `opening` with `loader: None`) under
    //    stale gen-0 context: `compile_module`, `issue_module`, and `plan_module` all succeed.
    let _g0 = ctx_gen0.enter();
    let mut reopened_host = plain_host.cloned_from(
        Files::default(),
        Vec::new(),
        hlse::mesh::DeviceMesh::WHOLE,
        ops::family::ExpertOrder::new(),
    );
    let mut reopened_handles = registry::Handles::new();
    let placeholder = reopened_host
        .compile_module(&mut reopened_handles, &encoded)
        .expect("cached reopen model host must not consult stale gen-0 SourceScope");
    assert_eq!(
        reopened_host
            .issue_module(
                &mut reopened_handles,
                placeholder,
                [1, 1, 1],
                &[],
                (
                    super::super::compute::Issue::Launch,
                    super::super::compute::Reach::Rank,
                ),
            )
            .expect("cached reopen issue_module is a safe no-op"),
        0
    );
    assert_eq!(
        reopened_host
            .plan_module(&mut reopened_handles, placeholder, &[])
            .expect("cached reopen plan_module is a safe no-op"),
        0
    );

    // Leaving cached reopen (`opening = None`) without `end_call` must explicitly refuse any
    // attempt to launch or plan the placeholder handle.
    reopened_host.opening = None;
    let launch_err = reopened_host
        .issue_module(
            &mut reopened_handles,
            placeholder,
            [1, 1, 1],
            &[],
            (
                super::super::compute::Issue::Launch,
                super::super::compute::Reach::Rank,
            ),
        )
        .expect_err("placeholder module must fail outside cached reopen");
    assert!(
        launch_err.contains("outside cached Model::open"),
        "{launch_err}"
    );
    let plan_err = reopened_host
        .plan_module(&mut reopened_handles, placeholder, &[])
        .expect_err("placeholder plan must fail outside cached reopen");
    assert!(
        plan_err.contains("outside cached Model::open"),
        "{plan_err}"
    );

    // 2. Base-dispatched `Kernels` host (whose own `opening` is `None`) invoked inside
    //    `enter_cached_reopen()` under stale gen-0 context also succeeds cleanly.
    let mut kernels_host = Runtime::new(Files::default());
    let mut kernels_handles = registry::Handles::new();
    let guard = super::enter_cached_reopen();
    let k_placeholder = kernels_host
        .compile_module(&mut kernels_handles, &encoded)
        .expect("Kernels host under enter_cached_reopen must not consult stale gen-0 scope");
    assert_eq!(
        kernels_host
            .issue_module(
                &mut kernels_handles,
                k_placeholder,
                [1, 1, 1],
                &[],
                (
                    super::super::compute::Issue::Launch,
                    super::super::compute::Reach::Rank,
                ),
            )
            .unwrap(),
        0
    );
    drop(guard);
    kernels_handles.end_call();
}

/// Typed Wasm host-import errors carrying CUDA OOM or storage quota pressure must survive the
/// string-typed Wasm ABI boundary via [`super::HostOpsFaultScope`] and classify as transient
/// memory pressure in [`crate::error::Error::is_transient_memory_pressure`], while non-OOM errors
/// and recovered calls never pollute outer or subsequent scopes.
#[test]
fn host_ops_fault_scope_preserves_typed_transient_oom_across_wasm_boundary() {
    // 1. Nested `ops::Error::Launch` carrying CUDA OOM is preserved verbatim through `record_ops_error`.
    {
        let mut scope = super::capture_ops_fault();
        let msg = super::record_ops_error(ops::Error::Launch {
            operator: std::borrow::Cow::Borrowed("attention"),
            key: "flashinfer/prefill".into(),
            source: Box::new(ops::Error::Platform(platform::Error::Driver {
                call: "cuMemCreate",
                code: 2,
                name: "CUDA_ERROR_OUT_OF_MEMORY",
                message: "out of memory",
            })),
        });
        assert!(msg.contains("CUDA_ERROR_OUT_OF_MEMORY"));
        let captured = scope
            .take()
            .expect("typed transient OOM must be captured across Wasm boundary");
        let engine_err = crate::error::Error::Weights(weights::Error::Ops(captured));
        assert!(engine_err.is_transient_memory_pressure());
    }

    // 2. Non-transient errors (even if their text mentions "out of memory") are NEVER captured.
    {
        let mut scope = super::capture_ops_fault();
        let _ = super::record_ops_error(ops::Error::Unsupported {
            operation: "attention",
            reason: "synthetic out of memory text".into(),
        });
        assert!(scope.take().is_none());
    }

    // 3. `tensor::Error::Backend(ops::Error::Platform(Quota))` and nested scopes isolate cleanly.
    {
        let mut outer = super::capture_ops_fault();
        {
            let mut inner = super::capture_ops_fault();
            let _ = super::record_tensor_error_ctx(
                "copy to device",
                tensor::Error::Backend(Box::new(ops::Error::Platform(platform::Error::Quota(
                    "device quota".into(),
                )))),
            );
            let captured = inner
                .take()
                .expect("typed quota error inside tensor::Error must be captured");
            assert!(
                crate::error::Error::Weights(weights::Error::Ops(captured))
                    .is_transient_memory_pressure()
            );
        }
        assert!(
            outer.take().is_none(),
            "dropping inner scope must restore outer scope untouched"
        );
    }

    // 4. Outside any scope, recording a transient error is a clean no-op and never leaks into the
    //    next scope.
    let _ = super::record_ops_error(ops::Error::Platform(platform::Error::Quota(
        "unscoped quota".into(),
    )));
    let mut fresh = super::capture_ops_fault();
    assert!(fresh.take().is_none());
}

#[test]
fn open_constants_with_identical_initial_bytes_diverge_cleanly_on_reload() {
    let checkpoint = weights::Checkpoint::config_only(std::path::Path::new("."));
    let open_slots = |layers: [&[u32]; 2]| -> Vec<(weights::WeightKey, bool)> {
        let meta = weights::MetaWeights::new();
        let loader = weights::CheckpointLoader::new(&checkpoint, &meta, None);
        let runtime = Runtime::new(Files::at(std::path::PathBuf::from(".")));
        let stats_store = std::sync::Arc::new(crate::stats::Store::new());
        let (mut objects, host) = super::runtime_objects(
            runtime,
            &stats_store,
            std::sync::Arc::new(registry::Unreachable),
        );
        let instance = objects.instantiate().unwrap();
        objects.enter(instance);
        service::lock(&host).opening = Some(super::Opening {
            loader: Some(std::ptr::from_ref(&loader).cast::<weights::CheckpointLoader<'static>>()),
            ..super::Opening::default()
        });
        for slots in layers {
            let bytes: Vec<u8> = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut rt = service::lock(&host);
            let src = rt
                .device_host(
                    objects.handles_mut(),
                    &[slots.len() as u64],
                    DType::U32,
                    &bytes,
                )
                .unwrap();
            let dst = rt
                .device_temporary(objects.handles_mut(), &[slots.len() as u64], DType::U32)
                .unwrap();
            rt.copy(objects.handles_mut(), dst, src).unwrap();
        }
        service::lock(&host).opening = None;
        meta.into_order()
    };

    let identity = [0u32, 1, 2, 3];
    let serving = open_slots([&identity, &identity]);
    assert_eq!(serving.len(), 2);
    assert_ne!(
        serving[0].0, serving[1].0,
        "distinct open-time constants must get distinct weight keys even with identical initial bytes"
    );
    assert_eq!(serving[0].0.tensors, vec!["open.const.0".to_owned()]);
    assert_eq!(serving[1].0.tensors, vec!["open.const.1".to_owned()]);

    // Reopening with identical bytes requires zero replacements (100% cache hit).
    let unchanged = open_slots([&identity, &identity]);
    let noop_pairs = crate::storage::reload::paired(&serving, &unchanged).unwrap();
    assert!(noop_pairs.is_empty());

    // Divergent per-layer tables after EPLB rebalance pair cleanly into 2 fixed-VA replacements.
    let layer0 = [3u32, 2, 1, 0];
    let layer1 = [1u32, 0, 3, 2];
    let rebalanced = open_slots([&layer0, &layer1]);
    let pairs = crate::storage::reload::paired(&serving, &rebalanced).unwrap();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].0, serving[0].0);
    assert_eq!(pairs[0].1, rebalanced[0].0);
    assert_eq!(pairs[1].0, serving[1].0);
    assert_eq!(pairs[1].1, rebalanced[1].0);
}
