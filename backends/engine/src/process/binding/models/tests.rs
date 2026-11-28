//! The commit of a kernel generation that changed a rank's model, on a peer's process, through
//! the weight binding over one rank of a GPU at a Storage Server in the test's process.
//!
//! The case needs a GPU and the engine's helper executable, which runs the server's Transfer
//! Server: build it beside the test binary first (`cargo build -p engine --bin engine-helper`).

use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use nn::{DType, FileIdentity, Layout, RetainedWeights as _, Source, WeightKey};
use platform::{DeviceId, Stream};
use storage::{Claimant, Client, Item, Role, Scope};
use tensor::{Shape, Tensor};
use testkit::StorageServer;

use super::{Drafting, Loaded};
use crate::memory::client::{StorageClient, StorageLaunch};
use crate::memory::graph_pool::GraphPool;
use crate::memory::weights::WeightStore;
use crate::process::binding::{ModelLoad, Rank, Target, WeightBinding};
use crate::runner::RunnerId;

const DEPLOYMENT: &str = "model";
const GROUP: &str = "text";
const EPOCH: u64 = 1;
const MIB: u64 = 1 << 20;

/// Rows of the fixture's weights: 2 MiB of F32 each, a whole allocation granule, so each weight
/// takes an allocation of its own at the server rather than a share of a packed one.
const ROWS: usize = 512;
const COLUMNS: usize = 1024;

/// The engine's helper executable, which serves the `storage-server` command the Transfer
/// Server runs from: `target/<profile>/engine-helper`, beside the directory of the test binary.
fn helper() -> storage_server::Program {
    let test = std::env::current_exe().unwrap();
    let path = test
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .join("engine-helper");
    assert!(
        path.exists(),
        "{} is missing: build it with `cargo build -p engine --bin engine-helper`",
        path.display()
    );
    storage_server::Program::open(&path, Vec::new()).unwrap()
}

/// Claims the deployment at `server` as its head and connects rank 0 of its worker group. The
/// head's connection is returned with the rank's client, because the claim lasts while the
/// head is connected.
fn rank_client(server: &StorageServer) -> (Client, Arc<StorageClient>) {
    let scope = Scope {
        deployment: DEPLOYMENT.into(),
        group: GROUP.into(),
        rank: 0,
    };
    let mut head = Client::connect(
        &server.socket,
        Role::Head {
            deployment: DEPLOYMENT.into(),
            epoch: EPOCH,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, EPOCH, vec![scope], Vec::new())
        .unwrap();

    let launch = StorageLaunch {
        socket: server.socket.to_string_lossy().into_owned(),
        deployment: DEPLOYMENT.into(),
        claim: claim.0,
        tcp: None,
        peers: Vec::new(),
        epoch: EPOCH,
        standby: false,
        standby_storage: proto::request::StandbyStorage::default(),
    };
    let client = StorageClient::connect_rank(&launch, GROUP, 0, 1).unwrap();
    (head, client)
}

/// A model the test never loads: the generation's models are stated as a load left them.
struct Unloaded;

impl ModelLoad for Unloaded {
    fn load(&self, _: &Target, _: &dyn nn::RetainedWeights) -> Result<(), String> {
        Err("the test loads no model".to_owned())
    }

    fn model(
        &self,
        _: &Target,
        _: &dyn nn::RetainedWeights,
    ) -> Result<crate::runner::model::Model, String> {
        Err("the test loads no model".to_owned())
    }

    fn expert_layers(&self) -> std::collections::BTreeMap<String, u32> {
        std::collections::BTreeMap::new()
    }
}

/// The key of checkpoint tensor `tensor`, `[ROWS, COLUMNS]` F32 elements of file `file` of a
/// snapshot at `directory`.
fn key(directory: &Path, file: &str, tensor: &str) -> WeightKey {
    let snapshot = Source::snapshot(
        "owner/model",
        "0123456789abcdef0123456789abcdef01234567",
        directory.to_path_buf(),
    );
    let identity: FileIdentity = snapshot.identity(&directory.join(file)).unwrap();
    WeightKey {
        files: vec![identity],
        dtype: DType::F32,
        layout: Layout::ROW_MAJOR,
        tensors: vec![tensor.to_owned()],
        start: 0,
        shape: Shape::from((ROWS, COLUMNS)),
        stride: None,
        provenance: None,
    }
}

/// `[ROWS, COLUMNS]` F32 elements, each `value`, as bytes.
fn filled(value: f32) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), ROWS * COLUMNS)
        .flatten()
        .collect()
}

/// The bytes of `tensor` read back from `device`.
fn device_bytes(tensor: &Tensor, device: DeviceId) -> Vec<u8> {
    let operand = ops::operand(tensor).unwrap();
    let length = operand.byte_len().unwrap() as usize;
    let mut bytes = vec![0_u8; length];
    let stream = Stream::new(device).unwrap();

    // SAFETY: the vector holds `length` writable bytes, read only after the stream completed the
    // copy; the copy fails, and the test with it, when nothing is mapped at the weight's address.
    unsafe {
        platform::memcpy_async(
            bytes.as_mut_ptr() as u64,
            operand.ptr.address(),
            length,
            &stream,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    bytes
}

/// The device bytes of the weights the Storage Server retains on `device`.
fn retained(client: &StorageClient, device: DeviceId) -> u64 {
    let (quota, _) = client.usage(device).unwrap();
    quota.bytes(|reservation| reservation.item == Item::Weights)
}

/// The commit of a generation that changed the rank's model reaches a peer's process before the
/// scheduler node's commit reaches the peer's ranks, which until then replay the kept
/// generation's graphs for the buckets still held: those graphs read the weights only the kept
/// model read, and address the runner's region the generation's shape replaced. Both stay mapped
/// and retained after the peer's commit, and go back at the next generation's preparation.
#[test]
#[ignore = "requires a GPU"]
fn a_peer_s_commit_keeps_what_the_kept_generation_reads_until_the_next_preparation() {
    let device = DeviceId(0);
    let server = StorageServer::with_transfer_server(helper());
    let (_head, client) = rank_client(&server);
    let directory = tempfile::tempdir().unwrap();

    // The kept model reads `shared` and `dropped`; the generation's reads `shared` alone.
    let weights = Arc::new(WeightStore::new(Arc::clone(&client), device).unwrap());
    let shape = Shape::from((ROWS, COLUMNS));
    let shared = key(directory.path(), "model.safetensors", "model.embed.weight");
    let dropped = key(directory.path(), "model.safetensors", "model.mtp.weight");
    weights.publish(&shared, &shape, &filled(1.0)).unwrap();
    let read = weights.publish(&dropped, &shape, &filled(2.0)).unwrap();
    let serving = weights.finish().unwrap();
    let both = retained(&client, device);

    // The runner's region, and the one generation 2 mapped for its shape.
    let mut pool = GraphPool::open(
        Arc::clone(&client),
        (device, &[]),
        0.5,
        &[(RunnerId(0), 2 * MIB)],
        0,
    )
    .unwrap();
    let kept_region = pool.region(RunnerId(0)).unwrap();
    let shaped = pool.open_region(RunnerId(0), 2, 4 * MIB).unwrap();
    let mapped = pool.mapped();
    let graphs = Arc::new(Mutex::new(pool));

    let target = Target::of(
        &testkit::serving::launch().engine_config,
        std::collections::BTreeMap::new(),
    );
    let rank = Rank {
        rank: 0,
        worker: Weak::new(),
        device,
        fraction: 0.5,
        client: Arc::clone(&client),
        weights: Arc::clone(&weights),
        cache: None,
        min_cache_units: 0,
        graphs: Arc::clone(&graphs),
        stream: Stream::new(device).unwrap(),
        unattributed: 0,
        update_reserve: 0,
        model: Arc::new(Unloaded),
        serving,
        encodes: false,
    };
    let binding = WeightBinding::new(vec![rank], target, Vec::new());
    // Generation 2's load, as it left the rank: the model reads `shared` and nothing it added.
    *service::lock(&binding.models) = Some(Drafting {
        generation: 2,
        target: binding.target(),
        ranks: vec![Loaded {
            rank: 0,
            order: vec![(shared.clone(), false)],
            added: Vec::new(),
        }],
    });

    binding.commit_on_peer(2);
    platform::reclaim::flush().unwrap();

    // The generation's region is the runner's from the commit on.
    assert_eq!(service::lock(&graphs).region(RunnerId(0)).unwrap(), shaped);
    // What the kept generation's graphs read is still retained and mapped.
    assert_eq!(retained(&client, device), both);
    assert_eq!(service::lock(&graphs).mapped(), mapped);
    assert_eq!(device_bytes(&read, device), filled(2.0));

    // The next generation's preparation, once the ranks ended generation 2's update, gives
    // them back.
    binding.release_regions_before(3).unwrap();
    binding.release_models_before(3).unwrap();
    platform::reclaim::flush().unwrap();

    assert!(retained(&client, device) < both);
    assert_eq!(
        service::lock(&graphs).mapped(),
        mapped - kept_region.bytes() as u64
    );
}
