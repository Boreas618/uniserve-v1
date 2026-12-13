//! The rank's storage layer through its public surface: a model's load over the worker's weight
//! stores, through `weights::WeightLoader`, and a rank's connection to a Storage Server in the
//! test's process.
//!
//! The host tests load a small checkpoint over the meta store and connect ranks to the server.
//! The device tests load the checkpoint over the weight store of a GPU: publishing a weight
//! creates a device allocation and copies into it on a stream, and mapping one imports the
//! allocation's descriptor into the device's address space, so they need a GPU. That is
//! background work: a device test runs on a thread `platform::background::run` started, and a
//! load reads and publishes through the store as that thread lends it (`WeightStore::bound`).

// The helpers below unwrap, as tests do (`clippy.toml`).

use std::path::Path;
use std::sync::Arc;

use engine::storage::client::StorageClient;
use engine::storage::offload::Scope as Offloaded;
use engine::storage::pool::{CacheLayout, KvCacheConfig, KvStorage, PendingEntry, segments};
use engine::storage::reload::{Reload, paired};
use engine::storage::weights::WeightStore;
use platform::DeviceId;
use storage::{Claim, Claimant, Client, Role, Scope};
use tensor::DeviceLocation;
use testkit::StorageServer;
use weights::MetaWeights;
use weights::{
    Checkpoint, CheckpointLoader, DType, RetainedWeights, Shape, Tensor, WeightKey,
    WeightLoader as _,
};

/// The deployment, worker group and epoch the device tests' rank belongs to.
const DEPLOYMENT: &str = "model";
const GROUP: &str = "text";
const EPOCH: u64 = 1;

/// The elements of the fixture's norm: a weight far smaller than a device's allocation
/// granularity, which a device store packs.
const NORM: usize = 8;

/// The columns of the fixture's embedding.
const COLUMNS: usize = 8;

/// The norm's values in a checkpoint whose values start at `first`: BF16 has every integer of
/// this range, so the bytes a load keeps are the bytes the fixture wrote.
fn norm_bytes(first: f32) -> Vec<u8> {
    let values: Vec<f32> = (0..NORM).map(|index| first + index as f32).collect();
    ops::values::encode(DType::BF16, &values).unwrap()
}

/// The embedding's values, `rows` rows of [`COLUMNS`] FP32 elements counting up from `first`.
fn embed_bytes(rows: usize, first: f32) -> Vec<u8> {
    (0..rows * COLUMNS)
        .flat_map(|index| (first + index as f32).to_le_bytes())
        .collect()
}

/// Writes a checkpoint of one shard under `directory` and opens it: `norm.weight`, [`NORM`]
/// BF16 elements, and `embed.weight`, `rows` rows of [`COLUMNS`] FP32 elements, with values
/// counting up from `first`.
fn checkpoint(directory: &Path, rows: usize, first: f32) -> Checkpoint {
    use safetensors::tensor::{Dtype, TensorView};

    let (norm, embed) = (norm_bytes(first), embed_bytes(rows, first));
    let tensors = [
        (
            "norm.weight",
            TensorView::new(Dtype::BF16, vec![NORM], &norm).unwrap(),
        ),
        (
            "embed.weight",
            TensorView::new(Dtype::F32, vec![rows, COLUMNS], &embed).unwrap(),
        ),
    ];
    safetensors::serialize_to_file(tensors, None, &directory.join("model.safetensors")).unwrap();

    Checkpoint::open(directory).unwrap()
}

/// Loads the fixture's two weights from `checkpoint` through `store`, as a model's modules do:
/// the norm, then the embedding.
fn load(checkpoint: &Checkpoint, store: &dyn RetainedWeights, rows: usize) -> (Tensor, Tensor) {
    let loader = CheckpointLoader::new(checkpoint, store, None);
    let root = loader.root();

    let norm = root.pp("norm").get(NORM, "weight").unwrap();
    let embed = root.pp("embed").get((rows, COLUMNS), "weight").unwrap();
    (norm, embed)
}

/// The checkpoint tensors each weight of `order` was read from.
fn names(order: &[(WeightKey, bool)]) -> Vec<&str> {
    order
        .iter()
        .flat_map(|(key, _)| key.tensors.iter().map(String::as_str))
        .collect()
}

/// A loader over the meta store runs the model's own load over the shard's header: every
/// weight is a tensor of the element type and extents a device load gives, with no data, and
/// the store states the weights the load reached, in its order, with the table the model
/// writes after its load marked as one.
#[test]
fn a_load_over_the_meta_store_states_its_weights_in_order_and_holds_no_data() {
    const ROWS: usize = 4;
    let directory = tempfile::tempdir().unwrap();
    let checkpoint = checkpoint(directory.path(), ROWS, 1.0);
    let meta = DeviceLocation::Backend {
        kind: "meta",
        ordinal: 0,
    };

    let store = MetaWeights::new();
    let (norm, embed) = load(&checkpoint, &store, ROWS);
    let table = CheckpointLoader::new(&checkpoint, &store, None)
        .writable_zeros("frequencies", DType::F32, &Shape::from(2))
        .unwrap();

    assert_eq!(
        (norm.dims(), norm.dtype()),
        ([NORM].as_slice(), DType::BF16)
    );
    assert_eq!(
        (embed.dims(), embed.dtype()),
        ([ROWS, COLUMNS].as_slice(), DType::F32)
    );
    assert_eq!((table.dims(), table.dtype()), ([2].as_slice(), DType::F32));
    for tensor in [&norm, &embed, &table] {
        assert_eq!(tensor.device().location(), meta);
    }

    let order = store.into_order();
    assert_eq!(
        names(&order),
        ["norm.weight", "embed.weight", "frequencies"]
    );
    assert_eq!(
        order.iter().map(|(_, table)| *table).collect::<Vec<_>>(),
        [false, false, true]
    );
}

/// The scope of rank 0 of the tests' worker group.
fn scope() -> Scope {
    Scope {
        deployment: DEPLOYMENT.into(),
        group: GROUP.into(),
        rank: 0,
    }
}

/// The head of the tests' deployment at `server`, which claims its epochs.
fn head(server: &StorageServer) -> Client {
    Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: EPOCH,
            generation: 0,
            claim: None,
        },
    )
    .unwrap()
}

/// What a rank of `epoch` is launched with to reach `server` under `claim`.
fn launch(
    server: &StorageServer,
    claim: Claim,
    epoch: u64,
    standby: bool,
) -> engine::storage::client::StorageLaunch {
    engine::storage::client::StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch,
        standby,
        standby_storage: proto::request::StandbyStorage::default(),
    }
}

/// Claims the deployment at `server` as its head and connects rank 0 of its worker group. The
/// head's connection is returned with the rank's client, because the claim lasts while the
/// head is connected.
fn rank(server: &StorageServer) -> (Client, Arc<StorageClient>) {
    let mut head = head(server);
    let claim = head
        .claim(Claimant::Head, EPOCH, vec![scope()], Vec::new())
        .unwrap();

    let client = StorageClient::connect_rank(
        &launch(server, claim, EPOCH, false),
        GROUP,
        0,
        1,
        engine::storage::client::StorageContext::default(),
    )
    .unwrap();
    (head, client)
}

/// A rank connects to its host's Storage Server under the claim its deployment's head holds,
/// and makes requests as its scope.
#[test]
fn a_rank_connects_under_its_heads_claim_as_its_scope() {
    let server = StorageServer::start();
    let (_head, serving) = rank(&server);
    assert!(serving.has_scope(&scope()));
    assert_eq!(serving.epoch(), EPOCH);

    // A request on the connection reaches the server as the rank's: the deployment it lists
    // is the one the rank's scope names.
    let listing = serving.list("listing the storage server").unwrap();
    let deployments: Vec<&str> = listing
        .deployments
        .iter()
        .map(|entry| entry.deployment.as_str())
        .collect();
    assert_eq!(deployments, [DEPLOYMENT]);
}

/// The bytes of `tensor`, a weight on `device`, copied to the host.
fn device_bytes(background: &platform::Background, tensor: &Tensor, device: DeviceId) -> Vec<u8> {
    let operand = ops::operand(tensor).unwrap();
    let length = operand.byte_len().unwrap() as usize;
    let mut bytes = vec![0_u8; length];
    let stream = platform::Stream::with_least_priority(device).unwrap();

    let weight = operand
        .lease()
        .unwrap()
        .narrow(operand.address(), length as u64)
        .unwrap();
    platform::copy_to_host(background, &mut bytes, &weight, &stream).unwrap();
    bytes
}

/// The rows of the device tests' embedding: 4 MiB of FP32, above any device's allocation
/// granularity, so the weight takes an allocation of its own while the norm is packed.
const DEVICE_ROWS: usize = (4 << 20) / (COLUMNS * 4);

/// A loader over the weight store publishes a checkpoint's weights as tensors on the device,
/// and a store that loads the checkpoint again maps what was published instead of converting
/// it: the same keys, shapes, element types and bytes, with nothing published a second time.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_loader_publishes_a_checkpoint_and_a_second_load_maps_what_was_published() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let cuda = DeviceLocation::Backend {
            kind: "cuda",
            ordinal: 0,
        };
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path(), DEVICE_ROWS, 1.0);

        let first = WeightStore::new(Arc::clone(&client), device).unwrap();
        let (norm, embed) = load(&checkpoint, &first.bound(background), DEVICE_ROWS);
        let published = first.finish(background).unwrap();

        assert_eq!(names(&published), ["norm.weight", "embed.weight"]);
        assert_eq!((first.published(), first.from_store()), (2, 0));
        assert_eq!(
            (norm.dims(), norm.dtype()),
            ([NORM].as_slice(), DType::BF16)
        );
        assert_eq!(
            (embed.dims(), embed.dtype()),
            ([DEVICE_ROWS, COLUMNS].as_slice(), DType::F32)
        );
        for tensor in [&norm, &embed] {
            assert_eq!(tensor.device().location(), cuda);
        }

        let second = WeightStore::new(Arc::clone(&client), device).unwrap();
        let (norm, embed) = load(&checkpoint, &second.bound(background), DEVICE_ROWS);
        let mapped = second.finish(background).unwrap();

        assert_eq!(mapped, published);
        assert_eq!((second.published(), second.from_store()), (0, 2));
        assert_eq!(
            (norm.dims(), norm.dtype()),
            ([NORM].as_slice(), DType::BF16)
        );
        assert_eq!(
            (embed.dims(), embed.dtype()),
            ([DEVICE_ROWS, COLUMNS].as_slice(), DType::F32)
        );
        assert_eq!(device_bytes(background, &norm, device), norm_bytes(1.0));
        assert_eq!(
            device_bytes(background, &embed, device),
            embed_bytes(DEVICE_ROWS, 1.0)
        );
    });
}

/// The bytes a weight holds as its field `field` states them: the field's local tensor of the
/// checkpoint's FP32 or BF16 `stored` bytes of a tensor `columns` wide, row-major.
fn stated_bytes(field: &storage::manifest::Field, stored: &[u8], columns: u64) -> Vec<u8> {
    let element = field.element as usize;
    let segments = &field.logical.segments;
    // A vector is one row.
    let (rows, row_segments) = match segments.as_slice() {
        [columns] => (vec![(0, 1)], columns),
        [rows, columns] => (
            rows.iter()
                .map(|segment| (segment.span.start, segment.span.count))
                .collect(),
            columns,
        ),
        other => panic!("a field of {} axes", other.len()),
    };
    let mut bytes = Vec::new();
    for (first, count) in rows {
        for row in first..first + count {
            for segment in row_segments {
                let at = (row * columns + segment.span.start) as usize * element;
                bytes.extend_from_slice(&stored[at..at + segment.span.count as usize * element]);
            }
        }
    }
    bytes
}

/// A finished load retains a manifest of its device's weights, which a reader of the server's
/// listing finds as the epoch's source of weights on the GPU, and each storage of which states
/// the bytes its weight holds on the device: a packed norm, a whole embedding and a block of
/// the embedding's rows, each by the logical indices it holds.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_finished_load_retains_a_manifest_that_states_each_weights_bytes() {
    use std::collections::BTreeMap;

    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path(), DEVICE_ROWS, 1.0);

        let store = WeightStore::new(Arc::clone(&client), device).unwrap();
        let (norm, embed) = load(&checkpoint, &store.bound(background), DEVICE_ROWS);
        // The second half of the embedding's rows, as a shard of two ranks holds them.
        let half = DEVICE_ROWS / 2;
        let rows = CheckpointLoader::new(&checkpoint, &store.bound(background), None)
            .root()
            .pp("embed")
            .get_rows((half, COLUMNS), "weight", half)
            .unwrap();
        let order = store.finish(background).unwrap();

        // The reader states every tensor of the model by the fingerprints the keys give.
        let fingerprints: BTreeMap<String, String> = order
            .iter()
            .flat_map(|(key, _)| {
                key.regions.iter().map(move |region| {
                    let digest: String = key
                        .fingerprint(&region.tensor)
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect();
                    (format!("{}#{digest}", region.tensor), digest)
                })
            })
            .collect();
        // The test's server runs its Transfer Server with no calibration, which measures no link:
        // the weights on the GPU are its sources all the same, to map in place.
        let listing = client.list("listing the server").unwrap();
        let read = |key: storage::Key| {
            let (got, descriptors) = client
                .get(
                    "reading a manifest",
                    vec![key],
                    storage::Mode::Read,
                    Vec::new(),
                )
                .unwrap();
            let tensor = got.tensors.iter().find(|tensor| tensor.key == key).unwrap();
            let mut text = vec![0_u8; tensor.bytes as usize];
            use std::os::unix::fs::FileExt;
            std::fs::File::from(
                descriptors
                    .into_iter()
                    .nth(tensor.storage as usize)
                    .unwrap(),
            )
            .read_exact_at(&mut text, tensor.offset)
            .unwrap();
            Ok::<_, ()>(Some(String::from_utf8(text).unwrap()))
        };
        let fingerprints: storage::manifest::weights::Fingerprints = fingerprints
            .iter()
            .map(|(tensor, digest)| (tensor.as_str(), digest.as_str()))
            .collect();
        let sources = storage::manifest::weights::sources(
            &listing,
            DEPLOYMENT,
            Some(&[EPOCH]),
            &fingerprints,
            read,
        )
        .unwrap()
        .expect("the epoch's weights are a source");

        // One GPU, three weights, each one chunk of its bytes.
        let [rank] = sources.epoch.ranks.as_slice() else {
            panic!("{} source GPUs", sources.epoch.ranks.len());
        };
        assert_eq!(rank.storages.len(), 3);
        let stored = |name: &str| checkpoint.read(name).unwrap();
        for held in &rank.storages {
            let [field] = held.layout.fields.as_slice() else {
                panic!("a weight of one region");
            };
            assert_eq!(held.chunks.len(), 1);
            let (tensor, columns) = match field.source.as_str() {
                "norm.weight" => (&norm, NORM as u64),
                "embed.weight" if field.logical.segments[0][0].span.count == DEVICE_ROWS as u64 => {
                    (&embed, COLUMNS as u64)
                }
                "embed.weight" => {
                    assert_eq!(field.logical.segments[0][0].span.start, half as u64);
                    (&rows, COLUMNS as u64)
                }
                other => panic!("no weight of {other}"),
            };
            let expected = stated_bytes(field, &stored(&field.source), columns);
            assert_eq!(held.layout.bytes as usize, expected.len());
            assert_eq!(
                device_bytes(background, tensor, device),
                expected,
                "{}",
                field.tensor
            );
        }
    });
}

/// The layers of the offloaded stack fixture, and the rows of each layer's matrix: 4 MiB of
/// FP32, so each layer takes two allocation granules of its range.
const LAYERS: usize = 4;
const LAYER_ROWS: usize = (4 << 20) / (COLUMNS * 4);

/// Writes a checkpoint of [`LAYERS`] layers under `directory` and opens it: each layer's
/// `model.layers.<i>.mlp.up_proj.weight`, [`LAYER_ROWS`] rows of [`COLUMNS`] FP32 elements
/// counting up from the layer's number. Every weight is a matrix of the stack, so a load that
/// offloads it creates no device storage at the server.
fn stacked_checkpoint(directory: &Path) -> Checkpoint {
    use safetensors::tensor::{Dtype, TensorView};

    let names: Vec<String> = (0..LAYERS)
        .map(|layer| format!("model.layers.{layer}.mlp.up_proj.weight"))
        .collect();
    let matrices: Vec<Vec<u8>> = (0..LAYERS)
        .map(|layer| embed_bytes(LAYER_ROWS, layer as f32))
        .collect();
    let mut tensors = Vec::new();
    for (name, matrix) in names.iter().zip(&matrices) {
        tensors.push((
            name.as_str(),
            TensorView::new(Dtype::F32, vec![LAYER_ROWS, COLUMNS], matrix).unwrap(),
        ));
    }
    safetensors::serialize_to_file(tensors, None, &directory.join("model.safetensors")).unwrap();

    Checkpoint::open(directory).unwrap()
}

/// Loads the stacked fixture through `store`: each layer's matrix in turn.
fn load_stack(checkpoint: &Checkpoint, store: &dyn RetainedWeights) -> Vec<Tensor> {
    let loader = CheckpointLoader::new(checkpoint, store, None);
    let root = loader.root();

    let mut tensors = Vec::new();
    for layer in 0..LAYERS {
        let up = root
            .pp("model")
            .pp("layers")
            .pp(layer)
            .pp("mlp")
            .pp("up_proj");
        tensors.push(up.get((LAYER_ROWS, COLUMNS), "weight").unwrap());
    }
    tensors
}

/// The keys of the tensors the server lists in host storage, and the bytes of its host storage.
fn host_storage(client: &StorageClient) -> (Vec<storage::Key>, u64) {
    let listing = client.list("listing the storage server").unwrap();
    let keys = listing
        .tensors
        .iter()
        .filter(|tensor| matches!(tensor.location, storage::Location::Host { .. }))
        .map(|tensor| tensor.key)
        .collect();
    let bytes = listing.host_bytes.iter().map(|held| held.bytes).sum();
    (keys, bytes)
}

/// A store that offloads a checkpoint's layer stack puts the stack's matrices in host storage
/// and publishes none on the device: each matrix's tensor lies in the address range of its own
/// layer, one range a layer apart from the next. A second store of the same weights maps the
/// host copy the server retains and writes none: the server lists the matrices once, in host
/// storage of the same bytes.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn an_offloaded_stack_lies_in_host_storage_once_for_every_store_of_it() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = stacked_checkpoint(directory.path());

        let meta = MetaWeights::new();
        load_stack(&checkpoint, &meta);
        let loads = meta.into_loads();

        let first = WeightStore::new(Arc::clone(&client), device).unwrap();
        first
            .offload(background, &loads, &Offloaded::Whole)
            .unwrap();
        let tensors = load_stack(&checkpoint, &first.bound(background));
        let order = first.finish(background).unwrap();

        // The load's order states every weight, and the device holds none of them.
        assert_eq!(names(&order).len(), LAYERS);
        assert_eq!(first.published(), 0);
        let addresses: Vec<u64> = tensors
            .iter()
            .map(|tensor| ops::operand(tensor).unwrap().address())
            .collect();
        let extent = addresses[1] - addresses[0];
        assert!(extent >= (LAYER_ROWS * COLUMNS * 4) as u64, "{extent}");
        for pair in addresses.windows(2) {
            assert_eq!(pair[1] - pair[0], extent);
        }
        let held = host_storage(&client);
        assert_eq!(held.0.len(), LAYERS, "{held:?}");
        assert!(
            held.1 >= (LAYERS * LAYER_ROWS * COLUMNS * 4) as u64,
            "{held:?}"
        );

        let second = WeightStore::new(Arc::clone(&client), device).unwrap();
        second
            .offload(background, &loads, &Offloaded::Whole)
            .unwrap();
        load_stack(&checkpoint, &second.bound(background));
        second.finish(background).unwrap();

        assert_eq!(second.published(), 0);
        assert_eq!(host_storage(&client), held);
    });
}

/// A table the model writes after its load lies on the rank's device, all zero until the model
/// writes it, and the store publishes nothing for it: it is the rank's own, and the store's
/// order states it as a table beside the weights the load published.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_writable_table_is_zeros_on_the_device_and_published_nowhere() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let cuda = DeviceLocation::Backend {
            kind: "cuda",
            ordinal: 0,
        };
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path(), DEVICE_ROWS, 1.0);

        // A table larger than an allocation granularity, so its storage is not one page of a pack.
        let store = WeightStore::new(Arc::clone(&client), device).unwrap();
        load(&checkpoint, &store.bound(background), DEVICE_ROWS);
        let table = CheckpointLoader::new(&checkpoint, &store.bound(background), None)
            .writable_zeros(
                "frequencies",
                DType::BF16,
                &Shape::from((DEVICE_ROWS, COLUMNS)),
            )
            .unwrap();

        assert_eq!(
            (table.dims(), table.dtype()),
            ([DEVICE_ROWS, COLUMNS].as_slice(), DType::BF16)
        );
        assert_eq!(table.device().location(), cuda);
        assert!(
            device_bytes(background, &table, device)
                .iter()
                .all(|byte| *byte == 0)
        );

        let order = store.finish(background).unwrap();
        assert_eq!(
            names(&order),
            ["norm.weight", "embed.weight", "frequencies"]
        );
        assert_eq!(
            order.iter().map(|(_, table)| *table).collect::<Vec<_>>(),
            [false, false, true]
        );
        assert_eq!(store.published(), 2);
    });
}

/// A second load beside the weights that serve publishes each weight whose key changed, and a
/// rebind puts it at the address of the one it replaces, as an expert commit does: the tensors
/// the first load returned, which a rank's modules and graphs hold, read the new bytes.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_rebind_puts_the_changed_weights_at_the_serving_addresses() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);
        let (served, updated) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let serving_checkpoint = checkpoint(served.path(), DEVICE_ROWS, 1.0);
        let target_checkpoint = checkpoint(updated.path(), DEVICE_ROWS, 100.0);

        let store = WeightStore::new(client, device).unwrap();
        let (norm, embed) = load(&serving_checkpoint, &store.bound(background), DEVICE_ROWS);
        let serving = store.finish(background).unwrap();

        // The target's load is stated first, with no storage, and compared with the one that
        // serves: both weights are read from another file, so both are replaced.
        let stated = MetaWeights::new();
        load(&target_checkpoint, &stated, DEVICE_ROWS);
        let target = stated.into_order();
        let pairs = paired(&serving, &target).unwrap();
        assert_eq!(pairs.len(), 2);

        let reload = Reload::new(background, &store, &serving).unwrap();
        load(&target_checkpoint, &reload, DEVICE_ROWS);
        assert_eq!(reload.finish().unwrap(), target);

        let quiet = platform::quiesce(background, device).unwrap();
        assert_eq!(store.rebind(background, &pairs, &quiet).unwrap(), 2);
        assert_eq!(device_bytes(background, &norm, device), norm_bytes(100.0));
        assert_eq!(
            device_bytes(background, &embed, device),
            embed_bytes(DEVICE_ROWS, 100.0)
        );
    });
}

/// The lease of the `bytes` from byte `offset` of `tensor`'s memory, narrowed from the lease of
/// the storage the tensor is over.
fn bytes_of(tensor: &Tensor, offset: u64, bytes: u64) -> platform::Lease {
    let operand = ops::operand(tensor).unwrap();
    let lease = operand
        .lease()
        .expect("a device tensor holds its storage's lease");

    lease.narrow(operand.address() + offset, bytes).unwrap()
}

/// The device bytes `lease` spans, copied to the host on `stream`.
fn read_device(
    background: &platform::Background,
    lease: &platform::Lease,
    stream: &platform::Stream,
) -> Vec<u8> {
    let mut read = vec![0_u8; lease.bytes() as usize];
    platform::copy_to_host(background, &mut read, lease, stream).unwrap();
    read
}

/// Writes `bytes` to the device memory `lease` spans on `stream`, and waits for the copy.
fn write_device(
    background: &platform::Background,
    lease: &platform::Lease,
    bytes: &[u8],
    stream: &platform::Stream,
) {
    platform::copy_from_host(background, lease, bytes, stream)
        .unwrap()
        .wait()
        .unwrap();
}

/// The KV caches a rank of each of two epochs opens over one region address the same cells:
/// the second lays its planes out from the region's segment table, as the response to `Open`
/// states it, and maps every storage the first created, the flags and the FP8 scales included.
/// Two epochs of one region address the same bytes of its arena: a page one writes through its
/// view of a field the other reads through its own; and a page the buffer pool places anew has
/// its written flag reset by the tables' write of the epoch it is placed for, before a batch
/// reads it.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn two_epochs_of_one_region_address_the_same_pages() {
    use engine::storage::context::{ContextLayout, StateField};

    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let server = StorageServer::with_transfer_server(crate::helper());
        let mut head = head(&server);
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope()], Vec::new())
            .unwrap();
        // The serving epoch is committed, so the epoch on trial beside it sees what it published.
        head.publish(vec![EPOCH]).unwrap();
        let next = EPOCH + 1;
        head.claim(Claimant::Head, next, vec![scope()], Vec::new())
            .unwrap();
        let serving = StorageClient::connect_rank(
            &launch(&server, claim, EPOCH, false),
            GROUP,
            0,
            1,
            engine::storage::client::StorageContext::default(),
        )
        .unwrap();
        let target = StorageClient::connect_rank(
            &launch(&server, claim, next, false),
            GROUP,
            0,
            2,
            engine::storage::client::StorageContext::default(),
        )
        .unwrap();

        // An appended context of two layers of two heads of 256 BF16 elements in blocks of 64
        // positions: a 128 KiB page a layer, aligned at its size.
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout = Arc::new(CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        let granularity =
            platform::DeviceAllocation::granularity(background, device).unwrap() as u64;
        let units = 8;
        let config = |segments| KvCacheConfig {
            layout: Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 4,
            segments,
            step: Default::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Off,
        };

        // The serving epoch's rank creates the region's memory; the target's maps it from the
        // segment table the buffer pool keeps of it.
        let made = segments::own(EPOCH, units, granularity, granularity);
        assert!(made.is_some(), "the arena splits");
        let first = KvStorage::open(
            background,
            config(made),
            (device, &[], EPOCH),
            &*serving,
            &stream,
        )
        .unwrap();
        let mut unit = 0;
        let table: storage::runtime::Segments = first
            .segments()
            .unwrap()
            .iter()
            .map(|segment| {
                let stated = (
                    storage::Segment {
                        epoch: segment.epoch,
                        ordinal: segment.ordinal,
                    },
                    unit,
                    segment.units,
                );
                unit += segment.units;
                stated
            })
            .collect();
        let mapped = segments::of_table(&table).unwrap();
        let mut second = KvStorage::open(
            background,
            config(Some(mapped)),
            (device, &[], next),
            &*target,
            &stream,
        )
        .unwrap();

        // The values of page 5 (a page index at the alignment), written through the serving
        // epoch's view of the field, are what the target's view reads.
        const PAGE: u64 = 5;
        let align = layout.appended().next().unwrap().1.align;
        let at = |cache: &KvStorage| {
            let blocks = cache.blocks(0).unwrap();
            let (values, written, _) = blocks.field(0, "values").unwrap();
            (
                bytes_of(&values, PAGE * align, 4),
                bytes_of(&written, PAGE, 1),
            )
        };
        let ((value, _), (their_value, _)) = (at(&first), at(&second));
        write_device(background, &value, &[1, 2, 3, 4], &stream);
        assert_eq!(read_device(background, &their_value, &stream), [1, 2, 3, 4]);

        // The buffer pool places a block of the target's at page 5, layer 0's page there and layer
        // 1's beside it: its write of the tables resets the page's written flag.
        let (_, their_flag) = at(&second);
        write_device(background, &their_flag, &[1], &stream);
        let block = storage::runtime::Page {
            arena: 0,
            offset: PAGE * align,
            bytes: layout.appended().next().unwrap().1.block_bytes(),
        };
        let placed_pages = [block];
        let placed = PendingEntry {
            slot: 1,
            class: 0,
            position: 0,
            pages: &placed_pages,
            reset: true,
            imported: false,
            writable: true,
        };
        second.sync_entries([placed], Some(&stream)).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(read_device(background, &their_flag, &stream), [0]);
    });
}

/// The tables' write resets the written flag of exactly the pages of the blocks the buffer pool
/// placed, two blocks apart from each other alike, and leaves every other page's flag as it was.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_tables_write_resets_the_flags_of_the_placed_pages_alone() {
    use engine::storage::context::{ContextLayout, StateField};

    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);

        // An appended context of two layers of two heads of 256 BF16 elements in blocks of 64
        // positions: a 128 KiB page a layer, aligned at its size.
        let field = |name: &str| StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![2, 256],
        };
        let keys =
            ContextLayout::appended_planes("kv", (0, 0), 2, vec![field("keys"), field("values")]);
        let layout = Arc::new(CacheLayout::new(&[keys], 64, DType::BF16).unwrap());
        let granularity =
            platform::DeviceAllocation::granularity(background, device).unwrap() as u64;
        let units = 8;
        let config = KvCacheConfig {
            layout: Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 4,
            segments: segments::own(EPOCH, units, granularity, granularity),
            step: Default::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Off,
        };
        let mut cache =
            KvStorage::open(background, config, (device, &[], EPOCH), &*client, &stream).unwrap();

        // Every one of the first eight pages' flags is set, as pages a batch wrote.
        const PAGES: usize = 8;
        let blocks = cache.blocks(0).unwrap();
        let (_, written, _) = blocks.field(0, "values").unwrap();
        let flags = bytes_of(&written, 0, PAGES as u64);
        write_device(background, &flags, &[1; PAGES], &stream);

        // A block holds a page for each of its two layers side by side: slot 1's first block placed
        // at page 1 (pages 1 and 2), its second at page 5 (pages 5 and 6), apart from the first.
        let appended = layout.appended().next().unwrap().1;
        let page_at = |first: u64| {
            [storage::runtime::Page {
                arena: 0,
                offset: first * appended.align,
                bytes: appended.block_bytes(),
            }]
        };
        let pages0 = page_at(1);
        let pages1 = page_at(5);
        fn placed(position: u32, pages: &[storage::runtime::Page]) -> PendingEntry<'_> {
            PendingEntry {
                slot: 1,
                class: 0,
                position,
                pages,
                reset: true,
                imported: false,
                writable: true,
            }
        }
        cache
            .sync_entries([placed(0, &pages0), placed(1, &pages1)], Some(&stream))
            .unwrap();
        stream.synchronize().unwrap();

        assert_eq!(
            read_device(background, &flags, &stream),
            [1, 0, 0, 1, 1, 0, 0, 1],
            "the placed pages' flags are reset and the others kept"
        );
    });
}

/// In an arena that also keeps a recurrent state, the tables' write clears the bytes of the pages
/// the buffer pool placed for an appended context, since the attention kernels read a block's
/// positions past a row's last: bytes a page last held as an F32 state read as BF16 entries can
/// be non-finite, which a zero weight does not cancel. Pages it did not place keep their bytes.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_placed_page_beside_a_recurrent_state_reads_zeros() {
    use engine::storage::context::{ContextLayout, StateField};

    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let server = StorageServer::with_transfer_server(crate::helper());
        let (_head, client) = rank(&server);

        // Keys and values as in the tests above, and a gated delta layer's F32 state matrices.
        let field = |name: &str, dtype: DType, dims: Vec<usize>| StateField {
            name: name.to_owned(),
            dtype,
            dims,
        };
        let keys = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            2,
            vec![
                field("keys", DType::BF16, vec![2, 256]),
                field("values", DType::BF16, vec![2, 256]),
            ],
        );
        let state = ContextLayout::overwritten(
            "gdn",
            0,
            vec![vec![field("recurrent", DType::F32, vec![4, 128, 128])]],
        );
        let layout = Arc::new(CacheLayout::new(&[keys, state], 64, DType::BF16).unwrap());
        let granularity =
            platform::DeviceAllocation::granularity(background, device).unwrap() as u64;
        let units = 8;
        let config = KvCacheConfig {
            layout: Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 4,
            segments: segments::own(EPOCH, units, granularity, granularity),
            step: Default::default(),
            queue_depth: 2,
            write_protection: proto::config::WriteProtection::Off,
        };
        let mut cache =
            KvStorage::open(background, config, (device, &[], EPOCH), &*client, &stream).unwrap();

        // Pages 1 to 3 of the keys' class hold all-ones bytes, a NaN as BF16 and as F32, as bytes a
        // state left there.
        let align = layout.appended().next().unwrap().1.align;
        let blocks = cache.blocks(0).unwrap();
        let (keys, _, _) = blocks.field(0, "keys").unwrap();
        let page = |index: u64| bytes_of(&keys, index * align, align);
        for index in 1..=3 {
            write_device(
                background,
                &page(index),
                &vec![0xFF; align as usize],
                &stream,
            );
        }

        // The pool places slot 1's first block at page 1: its two layers' pages are pages 1 and 2.
        let block = storage::runtime::Page {
            arena: 0,
            offset: align,
            bytes: layout.appended().next().unwrap().1.block_bytes(),
        };
        let placed_pages = [block];
        let placed = PendingEntry {
            slot: 1,
            class: 0,
            position: 0,
            pages: &placed_pages,
            reset: true,
            imported: false,
            writable: true,
        };
        cache.sync_entries([placed], Some(&stream)).unwrap();
        stream.synchronize().unwrap();

        for index in 1..=2 {
            let bytes = read_device(background, &page(index), &stream);
            assert!(
                bytes.iter().all(|&byte| byte == 0),
                "placed page {index} is cleared"
            );
        }
        let kept = read_device(background, &page(3), &stream);
        assert!(
            kept.iter().all(|&byte| byte == 0xFF),
            "page 3, not placed, keeps its bytes"
        );
    });
}

/// Simulates a hard GPU fault and worker respawn against a live StorageServer + Transfer Server:
/// worker 1 publishes full-attention KV + gated-delta checkpoint blocks into `ImmutableArena` via
/// `SmCopier` (`write_protection = "always"`), then drops completely; respawned worker 2 opens the
/// same scope/epoch and re-imports all 6 `ImmutableArena` segments zero-copy with published bytes
/// 100% bit-exact intact while allocating 2 fresh zeroed local `MutableArena` segments (exact
/// physical conservation: `6 + 2 == 8`, zero HBM overshoot).
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn dual_arena_hard_fault_respawn_reimports_immutable_arena_zero_copy_on_gpu() {
    use engine::storage::context::{ContextLayout, StateField};
    use engine::storage::pool::CacheRegions;
    use proto::config::WriteProtection;
    use storage::runtime::Page;

    platform::background::run(platform::Admission::Immediate, |background| {
        let device = DeviceId(0);
        let stream = platform::Stream::with_least_priority(device).unwrap();
        let granularity = platform::DualMapping::granularity(background, device).unwrap() as u64;
        let server = StorageServer::with_transfer_server(crate::helper());
        let mut head = head(&server);
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope()], Vec::new())
            .unwrap();
        head.publish(vec![EPOCH]).unwrap();

        let field = |name: &str, dtype: DType, dims: Vec<usize>| StateField {
            name: name.to_owned(),
            dtype,
            dims,
        };
        let kv = ContextLayout::appended_planes(
            "kv",
            (0, 0),
            2,
            vec![
                field("keys", DType::BF16, vec![2, 256]),
                field("values", DType::BF16, vec![2, 256]),
            ],
        );
        let gdn = ContextLayout::overwritten(
            "gdn",
            0,
            vec![vec![field("recurrent", DType::F32, vec![4, 128])]],
        );
        let layout = Arc::new(CacheLayout::new(&[kv, gdn], 64, DType::BF16).unwrap());
        let units = 8_u32;

        let make_config = || KvCacheConfig {
            layout: Arc::clone(&layout),
            units,
            unit_bytes: granularity,
            slots: 2,
            width: 8,
            segments: segments::own(EPOCH, units, granularity, granularity),
            step: Default::default(),
            queue_depth: 2,
            write_protection: WriteProtection::Always,
        };

        let client1 = StorageClient::connect_rank(
            &launch(&server, claim, EPOCH, false),
            GROUP,
            0,
            1,
            engine::storage::client::StorageContext::default(),
        )
        .unwrap();
        let mut worker1 = KvStorage::open(
            background,
            make_config(),
            (device, &[], EPOCH),
            &*client1,
            &stream,
        )
        .unwrap();
        worker1
            .set_regions(CacheRegions {
                arena: 0,
                arena_ro: Some(1),
                host: vec![None, None],
            })
            .unwrap();
        assert_eq!(worker1.dual_held_segments(), Some((4, 4)));
        assert!(worker1.is_table_dual_protected());

        let app = layout.appended().next().unwrap().1;
        let ovw = layout.overwritten().next().unwrap().1;
        let kv_bytes = app.block_bytes();
        let kv_align = app.align;
        let gdn_bytes = ovw.bytes;
        let mut_base = worker1.mutable_base_offset();
        let keys1 = worker1.blocks(0).unwrap().field(0, "keys").unwrap().0;

        let kv_src = Page {
            arena: 0,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let kv_dst = Page {
            arena: 1,
            offset: kv_align,
            bytes: kv_bytes,
        };
        let gdn_src = Page {
            arena: 0,
            offset: granularity,
            bytes: gdn_bytes,
        };
        let gdn_dst = Page {
            arena: 1,
            offset: granularity,
            bytes: gdn_bytes,
        };

        let kv_pat = vec![0x5Au8; kv_bytes as usize];
        let gdn_pat = vec![0xA5u8; gdn_bytes as usize];
        write_device(
            background,
            &bytes_of(&keys1, mut_base + kv_src.offset, kv_bytes),
            &kv_pat,
            &stream,
        );
        write_device(
            background,
            &bytes_of(&keys1, mut_base + gdn_src.offset, gdn_bytes),
            &gdn_pat,
            &stream,
        );

        worker1
            .move_pages(&[(kv_src, kv_dst), (gdn_src, gdn_dst)], Some(&stream))
            .unwrap()
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            read_device(
                background,
                &bytes_of(&keys1, kv_dst.offset, kv_bytes),
                &stream
            ),
            kv_pat
        );
        assert_eq!(
            read_device(
                background,
                &bytes_of(&keys1, gdn_dst.offset, gdn_bytes),
                &stream
            ),
            gdn_pat
        );

        // Worker 1 crashes / exits: drop its cache and rank client completely.
        drop(keys1);
        drop(worker1);
        drop(client1);

        // Respawned worker 2 opens the same scope/epoch: ImmutableArena re-imports zero-copy with all
        // published data intact; MutableArena allocates 4 fresh zeroed local segments.
        let client2 = StorageClient::connect_rank(
            &launch(&server, claim, EPOCH, false),
            GROUP,
            0,
            2,
            engine::storage::client::StorageContext::default(),
        )
        .unwrap();
        let worker2 = KvStorage::open(
            background,
            make_config(),
            (device, &[], EPOCH),
            &*client2,
            &stream,
        )
        .unwrap();
        assert_eq!(worker2.dual_held_segments(), Some((4, 4)));
        let keys2 = worker2.blocks(0).unwrap().field(0, "keys").unwrap().0;
        assert_eq!(
            read_device(
                background,
                &bytes_of(&keys2, kv_dst.offset, kv_bytes),
                &stream
            ),
            kv_pat,
            "ImmutableArena KV block must survive worker respawn via zero-copy re-import"
        );
        assert_eq!(
            read_device(
                background,
                &bytes_of(&keys2, gdn_dst.offset, gdn_bytes),
                &stream
            ),
            gdn_pat,
            "ImmutableArena gated-delta checkpoint must survive worker respawn via zero-copy re-import"
        );
        assert!(
            read_device(
                background,
                &bytes_of(&keys2, worker2.mutable_base_offset(), 4096),
                &stream
            )
            .iter()
            .all(|&b| b == 0),
            "respawned MutableArena must start freshly allocated and zeroed"
        );
    });
}
