//! The commit and the discard of a kernel generation that changed a rank's model, through the
//! weight binding over one rank of a GPU at a Storage Server in the test's process.
//!
//! The case needs a GPU and the engine's helper executable, which runs the server's Transfer
//! Server: build it beside the test binary first (`cargo build -p engine --bin engine-helper`).

use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use platform::Lease;

use platform::{DeviceId, Stream};
use storage::{Claimant, Client, Role, Scope, StorageTag};
use tensor::{Shape, Tensor};
use testkit::StorageServer;
use weights::{DType, FileIdentity, Layout, RetainedWeights as _, Source, WeightKey};

use super::{Drafting, LoadedCandidate};
use crate::process::topology::binding::{ModelLoad, Rank, Target, WeightBinding};
use crate::runner::RunnerId;
use crate::storage::client::{StorageClient, StorageLaunch};
use crate::storage::graph_pool::GraphPool;
use crate::storage::weights::WeightStore;

const DEPLOYMENT: &str = "model";
const GROUP: &str = "text";
const EPOCH: u64 = 1;
const MIB: u64 = 1 << 20;

/// Rows of the fixture's weights: 2 MiB of F32 each, a whole allocation granule, so each weight
/// takes an allocation of its own at the server rather than a share of a packed one.
const ROWS: usize = 512;
const COLUMNS: usize = 1024;

/// The body of this test binary's supervisor shell (`service::shell::testing`), which starts
/// the Transfer Server child process for the in-process Storage Server.
#[test]
fn supervisor_shell() {
    service::shell::testing::entry();
}

/// The engine's helper executable, which serves the `storage-server` command the Transfer
/// Server runs from: `target/<profile>/engine-helper`, beside the directory of the test binary.
fn helper() -> storage_server::Program {
    service::shell::testing::install("process::topology::binding::models::tests::supervisor_shell");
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
    let client = StorageClient::connect_rank(
        &launch,
        GROUP,
        0,
        1,
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    (head, client)
}

/// A model the test never loads: the generation's models are stated as a load left them.
struct Unloaded;

impl ModelLoad for Unloaded {
    fn load(
        &self,
        _: &platform::Background,
        _: &Target,
        _: &dyn weights::RetainedWeights,
    ) -> Result<(), String> {
        Err("the test loads no model".to_owned())
    }

    fn model(
        &self,
        _: &platform::Background,
        _: &Target,
        _: &dyn weights::RetainedWeights,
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
        stored: DType::F32,
        layout: Layout::ROW_MAJOR,
        tensors: vec![tensor.to_owned()],
        shape: Shape::from((ROWS, COLUMNS)),
        regions: vec![weights::Region::whole(
            tensor,
            &[ROWS as u64, COLUMNS as u64],
        )],
        provenance: None,
        residency: weights::Residency::Device,
    }
}

/// `[ROWS, COLUMNS]` F32 elements, each `value`, as bytes.
fn filled(value: f32) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), ROWS * COLUMNS)
        .flatten()
        .collect()
}

/// The bytes of `tensor` read back from `device`.
fn device_bytes(background: &platform::Background, tensor: &Tensor, device: DeviceId) -> Vec<u8> {
    let operand = ops::operand(tensor).unwrap();
    let length = operand.byte_len().unwrap() as usize;
    let mut bytes = vec![0_u8; length];
    let stream = Stream::with_least_priority(device).unwrap();

    // The copy reads the weight through the tensor's lease.
    let from = operand
        .lease()
        .unwrap()
        .narrow(operand.address(), length as u64)
        .unwrap();
    platform::copy_to_host(background, &mut bytes, &from, &stream).unwrap();
    bytes
}

/// The device bytes of the weights the Storage Server retains on `device`.
fn retained(client: &StorageClient, device: DeviceId) -> u64 {
    let (quota, _) = client.usage(device).unwrap();
    quota.bytes(|reservation| reservation.tag == StorageTag::Weights)
}

/// One rank's binding over a GPU: the rank's store, which published `shared` and `dropped` for the
/// model that serves, and `added` for generation 2's, whose load reads `shared` and `added`; the
/// runner's region and the region generation 2 mapped for its shape.
struct Bench {
    binding: WeightBinding,
    graphs: Arc<Mutex<GraphPool>>,
    client: Arc<StorageClient>,
    /// A tensor over `dropped`, which only the serving model reads: what a graph of it holds.
    dropped: Tensor,
    /// The runner's region, as a graph of the serving shape holds it.
    region: Lease,
    _server: StorageServer,
    _head: Client,
    _directory: tempfile::TempDir,
}

impl Bench {
    fn open(background: &platform::Background) -> Self {
        let device = DeviceId(0);
        let server = StorageServer::with_transfer_server(helper());
        let (head, client) = rank_client(&server);
        let directory = tempfile::tempdir().unwrap();

        let weights = Arc::new(WeightStore::new(Arc::clone(&client), device).unwrap());
        let shape = Shape::from((ROWS, COLUMNS));
        let shared = key(directory.path(), "model.safetensors", "model.embed.weight");
        let dropped = key(directory.path(), "model.safetensors", "model.mtp.weight");
        let bound = weights.bound(background);
        bound.publish(&shared, &shape, &filled(1.0)).unwrap();
        let dropped_tensor = bound.publish(&dropped, &shape, &filled(2.0)).unwrap();
        let serving = weights.finish(background).unwrap();

        // Generation 2's load adds a weight of its own beside the shared one.
        let added = key(directory.path(), "model.safetensors", "model.draft.weight");
        bound.publish(&added, &shape, &filled(3.0)).unwrap();
        weights.finish(background).unwrap();

        let mut pool = GraphPool::open(
            background,
            Arc::clone(&client),
            (device, &[]),
            0.5,
            &[(RunnerId(0), 2 * MIB)],
            0,
        )
        .unwrap();
        let region = pool.region(RunnerId(0)).unwrap();
        drop(
            pool.open_region(background, RunnerId(0), 2, 4 * MIB)
                .unwrap(),
        );
        let graphs = Arc::new(Mutex::new(pool));

        let target = Target::of(
            &testkit::serving::launch().engine_config,
            std::collections::BTreeMap::new(),
        );
        let rank = Rank {
            rank: 0,
            host: "localhost".to_owned(),
            worker: Weak::new(),
            device,
            fraction: 0.5,
            client: Arc::clone(&client),
            weights: Arc::clone(&weights),
            cache: None,
            graphs: Arc::clone(&graphs),
            stream: Stream::with_least_priority(device).unwrap(),
            _private: None,
            model: Arc::new(Unloaded),
            serving,
            encodes: false,
        };
        let binding = WeightBinding::new(vec![rank], target, Vec::new());
        // Generation 2's load, as it left the rank.
        *service::lock(&binding.models.drafting) = Some(Drafting {
            generation: 2,
            target: binding.target(),
            ranks: vec![LoadedCandidate {
                rank: 0,
                order: vec![(shared, false), (added.clone(), false)],
                added: vec![added],
            }],
        });

        Self {
            binding,
            graphs,
            client,
            dropped: dropped_tensor,
            region,
            _server: server,
            _head: head,
            _directory: directory,
        }
    }

    fn mapped(&self) -> u64 {
        service::lock(&self.graphs).mapped()
    }

    /// Drops every GPU resource and flushes deferred `cuda-reclaim` budget releases while the
    /// in-process Storage Server and head claim are still alive, so no deferred `reserve(0)`
    /// races server shutdown and leaks into process-wide `platform::reclaim` failures.
    fn close(self, background: &platform::Background) {
        let Self {
            binding,
            graphs,
            client,
            dropped,
            region,
            _head,
            _server,
            _directory,
        } = self;
        drop((region, dropped, binding, graphs, client));
        platform::reclaim::flush(background).unwrap();
        drop((_head, _server, _directory));
    }
}

/// The commit of a generation that changed the rank's model gives back the weights only the
/// replaced model read and the region its shape replaced, whether the commit reaches the process
/// before its ranks dropped the graphs of the kept generation (a peer's process) or after: what a
/// kept graph still holds stays mapped, with its bytes, until the graph lets it go.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_commit_keeps_what_a_kept_graph_holds_until_it_lets_go() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let bench = Bench::open(background);
        let device = DeviceId(0);
        let mapped = bench.mapped();

        bench.binding.commit_regions(background, 2).unwrap();
        bench.binding.commit_models(background, 2).unwrap();
        platform::reclaim::flush(background).unwrap();

        // The weight the kept graph reads keeps its mapping and its bytes; the region it addresses
        // stays mapped, retiring.
        assert_eq!(
            device_bytes(background, &bench.dropped, device),
            filled(2.0)
        );
        assert_eq!(bench.mapped(), mapped);
        assert_eq!(service::lock(&bench.graphs).retiring(), 1);

        // The graph lets go: the region goes back at the pool's next operation. Keep `_head` and
        // `_server` alive until `graphs` drops and `VirtualPool::drop`'s deferred `reserve(0)` is
        // flushed.
        let Bench {
            binding,
            graphs,
            client,
            region,
            dropped,
            _head,
            _server,
            _directory,
        } = bench;
        let kept = region.bytes();
        drop((region, dropped));
        {
            let mut pool = service::lock(&graphs);
            pool.reap(background).unwrap();
            assert_eq!(pool.retiring(), 0);
            assert_eq!(pool.mapped(), mapped - kept);
        }
        drop((binding, graphs, client));
        platform::reclaim::flush(background).unwrap();
        drop((_head, _server, _directory));
    });
}

/// A generation a device did not discard may still be held there: its region and the weights its
/// load added stay until the epoch ends. A discard every device took gives them back.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_failed_discard_keeps_the_generation_s_region_and_models() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let bench = Bench::open(background);
        let device = DeviceId(0);
        let (mapped, retained_before) = (bench.mapped(), retained(&bench.client, device));

        // A worker that takes no job any longer refuses the generation's release.
        let node = crate::process::updates::operations::tests::Node::start(background);
        node.workers[0].close_queue();
        let failed = crate::process::updates::generation::discard(
            background,
            &node.workers,
            &bench.binding,
            2,
        );
        assert!(failed.is_err());
        platform::reclaim::flush(background).unwrap();
        assert_eq!(bench.mapped(), mapped);
        assert_eq!(retained(&bench.client, device), retained_before);

        // Every device took it: the region and the added weight go back.
        crate::process::updates::generation::discard(background, &[], &bench.binding, 2).unwrap();
        platform::reclaim::flush(background).unwrap();
        assert!(bench.mapped() < mapped);
        assert!(retained(&bench.client, device) < retained_before);
        bench.close(background);
    });
}
