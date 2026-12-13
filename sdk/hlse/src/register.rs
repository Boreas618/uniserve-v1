//! Registration of the standard interfaces: one line each over [`interface::register`].
//!
//! A package calls these in its `register` function, which the deployment's `main` calls once
//! when the base loads the deployment.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::checkpoint::Checkpoint;
use crate::context::Context;
use crate::interface::{self, Interface, output, unknown};
use crate::kernel::{Kernel, Op};
use crate::mesh::DeviceMesh;
use crate::model::{AdapterFormat, Batch, Contexts, Forward, Model, Outputs, Submodel, Workspace};
use crate::request::Request;
use crate::runner::Runner;
use crate::tensor::Tensor;
use crate::tier::Tier;
use crate::{Error, Result, abi};

/// A model as the loop calls it: its type's functions without its type.
pub trait Architecture {
    /// `Model::blocks` of the architecture's model, of the checkpoint the base lent.
    fn blocks(&self, checkpoint: &Checkpoint) -> Result<Vec<Submodel>>;

    /// `Model::adapter_format` of the architecture's model.
    fn adapter_format(&self) -> Option<AdapterFormat>;

    /// Opens the model on this rank and returns an opaque handle kept for the instance's lifetime.
    fn open(&mut self, checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<u64>;

    /// `Model::contexts` of the opened model: every context of a request with its name.
    fn contexts(&self, model: u64) -> Result<Vec<(&'static str, Context)>>;

    /// `Model::next` of the opened model.
    fn next(&self, model: u64, request: &Request) -> Option<Forward>;

    /// `Model::forward` of the opened model, on a batch whose contexts the base lent:
    /// `contexts` holds each context's two halves by its name.
    fn forward(
        &self,
        model: u64,
        batch: Batch<'_>,
        contexts: Vec<(String, Tensor, Tensor)>,
    ) -> Result<Outputs>;

    /// `Model::compute_logits` of the opened model, of the hidden rows the base lent.
    fn compute_logits(&self, model: u64, hidden: &Tensor) -> Result<Tensor>;

    /// `Model::workspace` of the opened model, for the media request the base lent.
    fn workspace(&self, model: u64, request: &Request) -> Result<Vec<Workspace>>;
}

impl Interface for dyn Architecture {
    const NAME: &'static str = crate::model::methods::NAME;
    const METHODS: &'static [&'static str] = crate::model::methods::METHODS;
    const ACCESS: &'static [interface::Access] = crate::model::methods::ACCESS;

    fn dispatch(architecture: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        use crate::model::methods;

        match method {
            // open(checkpoint, mesh) -> the opened model, which lives as long as the instance.
            methods::OPEN => {
                let (checkpoint, mesh): (u32, DeviceMesh) = abi::decode(input)?;
                let model = architecture.open(&Checkpoint { id: checkpoint }, &mesh)?;

                output(&model)
            }

            // contexts(model) -> the declaration of each context.
            methods::CONTEXTS => {
                let model: u64 = abi::decode(input)?;
                let contexts = architecture.contexts(model)?;

                output(&contexts)
            }

            // next(model, request) -> the call, or none.
            methods::NEXT => {
                let (model, request): (u64, Request) = abi::decode(input)?;

                output(&architecture.next(model, &request))
            }

            // forward(model, function, batch, [ids, parents, positions, offsets, logits, draws,
            // sampling, following, draft, draft_rows], contexts, requests, workspace) -> the
            // outputs, whose tensors the base holds from here on.
            methods::FORWARD => {
                type DecodedArgs = (
                    u64,
                    String,
                    u32,
                    crate::model::BatchHandles,
                    Vec<(String, u32, u32)>,
                    Vec<Request>,
                    Vec<(String, u32)>,
                );
                let (model, function, id, inputs, contexts, requests, workspace): DecodedArgs =
                    abi::decode(input)?;
                let workspace: Vec<(String, Tensor)> = workspace
                    .into_iter()
                    .map(|(name, handle)| (name, Tensor::from_handle(handle)))
                    .collect();
                let [
                    ids,
                    parents,
                    positions,
                    offsets,
                    logits,
                    draws,
                    sampling,
                    following,
                    draft,
                    draft_rows,
                ] = inputs.map(Tensor::from_handle);
                let contexts = contexts
                    .into_iter()
                    .map(|(name, past, present)| {
                        (
                            name,
                            Tensor::from_handle(past),
                            Tensor::from_handle(present),
                        )
                    })
                    .collect();

                let outputs = architecture.forward(
                    model,
                    Batch {
                        ids: &ids,
                        parents: &parents,
                        positions: &positions,
                        offsets: &offsets,
                        logits: &logits,
                        draws: &draws,
                        sampling: &sampling,
                        following: &following,
                        draft: &draft,
                        draft_rows: &draft_rows,
                        requests: &requests,
                        contexts: &mut (),
                        workspace: &workspace,
                        function: &function,
                        // Non-token forwards (vision encoding, video stages) lend an unbound `ids`
                        // handle (0); querying its shape would fault across the boundary.
                        tokens: if ids.is_bound() {
                            u32::try_from(ids.len()).unwrap_or(u32::MAX)
                        } else {
                            0
                        },
                        id,
                    },
                    contexts,
                )?;

                // The message names each output by its handle; the package's hold of them ends
                // without releasing them.
                let outputs = std::mem::ManuallyDrop::new(outputs);
                output(&*outputs)
            }

            // compute_logits(model, hidden) -> the logits, which the base holds from here on.
            methods::COMPUTE_LOGITS => {
                let (model, hidden): (u64, u32) = abi::decode(input)?;
                let hidden = Tensor::from_handle(hidden);
                let logits = architecture.compute_logits(model, &hidden)?;

                // The package's hold of the logits ends without releasing them.
                let logits = std::mem::ManuallyDrop::new(logits);
                output(&*logits)
            }

            // blocks(checkpoint) -> the blocks of the model the checkpoint holds.
            methods::BLOCKS => {
                let checkpoint: u32 = abi::decode(input)?;

                output(&architecture.blocks(&Checkpoint { id: checkpoint })?)
            }

            // workspace(model, request) -> the buffers of the media request's calls.
            methods::WORKSPACE => {
                let (model, request): (u64, Request) = abi::decode(input)?;

                output(&architecture.workspace(model, &request)?)
            }

            // adapter_format() -> optional declarative weight-adapter container format.
            methods::ADAPTER_FORMAT => output(&architecture.adapter_format()),

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// Monotonic guest-local handle allocator shared across models and processors in one module
/// instance so opened handles are non-zero and never alias across architectures or types.
static NEXT_GUEST_HANDLE: AtomicU64 = AtomicU64::new(1);

/// Allocates the next non-zero opaque handle for a guest-owned model or processor instance.
pub(crate) fn next_guest_handle() -> u64 {
    NEXT_GUEST_HANDLE.fetch_add(1, Ordering::Relaxed)
}

struct ErasedModel<M> {
    models: Vec<(u64, M)>,
}

impl<M> ErasedModel<M> {
    const fn new() -> Self {
        Self { models: Vec::new() }
    }
}

impl<M: Model> ErasedModel<M> {
    fn model(&self, handle: u64) -> Result<&M> {
        self.models
            .iter()
            .find_map(|(id, model)| (*id == handle).then_some(model))
            .ok_or_else(|| Error::new("the model was opened by another architecture"))
    }
}

impl<M: Model> Architecture for ErasedModel<M> {
    fn blocks(&self, checkpoint: &Checkpoint) -> Result<Vec<Submodel>> {
        M::blocks(checkpoint)
    }

    fn adapter_format(&self) -> Option<AdapterFormat> {
        M::adapter_format()
    }

    fn open(&mut self, checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<u64> {
        let model = M::open(checkpoint, mesh)?;
        let handle = next_guest_handle();
        self.models.push((handle, model));
        Ok(handle)
    }

    fn contexts(&self, model: u64) -> Result<Vec<(&'static str, Context)>> {
        let mut contexts = self.model(model)?.contexts();

        Ok(contexts
            .named()
            .into_iter()
            .map(|(name, context)| (name, context.declaration()))
            .collect())
    }

    fn next(&self, model: u64, request: &Request) -> Option<Forward> {
        self.model(model).ok()?.next(request)
    }

    fn forward(
        &self,
        model: u64,
        batch: Batch<'_>,
        mut contexts: Vec<(String, Tensor, Tensor)>,
    ) -> Result<Outputs> {
        let model = self.model(model)?;

        // The declaration names the contexts; each is bound to the halves the base lent under
        // its name.
        let mut declared = model.contexts();
        for (name, context) in declared.named() {
            let lent = contexts
                .iter()
                .position(|(lent, ..)| lent == name)
                .ok_or_else(|| Error::new(format!("the base lent no context `{name}`")))?;
            let (_, past, present) = contexts.swap_remove(lent);

            context.lend(past, present);
        }

        model.forward(&mut Batch {
            ids: batch.ids,
            parents: batch.parents,
            positions: batch.positions,
            offsets: batch.offsets,
            logits: batch.logits,
            draws: batch.draws,
            sampling: batch.sampling,
            following: batch.following,
            draft: batch.draft,
            draft_rows: batch.draft_rows,
            requests: batch.requests,
            contexts: &mut declared,
            workspace: batch.workspace,
            function: batch.function,
            tokens: batch.tokens,
            id: batch.id,
        })
    }

    fn compute_logits(&self, model: u64, hidden: &Tensor) -> Result<Tensor> {
        self.model(model)?.compute_logits(hidden)
    }

    fn workspace(&self, model: u64, request: &Request) -> Result<Vec<Workspace>> {
        Ok(self.model(model)?.workspace(request))
    }
}

/// Model and companion processor registrations (`model` family).
pub mod model {
    use crate::interface;
    use crate::model::Model;
    use crate::processor::Processor;
    #[cfg(not(hlse_slice = "device"))]
    use crate::processor::{self, Processing};

    use super::{Architecture, ErasedModel};

    /// Registers the model `M` for checkpoints whose `config.json` states `architecture`.
    pub fn register<M: Model>(architecture: &str) {
        interface::register::<dyn Architecture>(architecture, Box::new(ErasedModel::<M>::new()));
    }

    /// Registers the model `M` together with its companion request processor `P` for
    /// checkpoints whose `config.json` states `architecture`.
    pub fn with_processor<M: Model, P: Processor>(architecture: &str) {
        register::<M>(architecture);
        processor::<P>(architecture);
    }

    /// Registers the request processor `P` for checkpoints whose `config.json` states
    /// `architecture`.
    pub fn processor<P: Processor>(architecture: &str) {
        #[cfg(not(hlse_slice = "device"))]
        {
            interface::register::<dyn Processing>(
                architecture,
                Box::new(processor::ErasedProcessor::<P>::new()),
            );
        }
        #[cfg(hlse_slice = "device")]
        {
            let _ = architecture;
        }
    }
}

/// Registers `kernel` for the calls of the operator `O` whose key path begins with `path`
/// (`"prefill"`, `"bf16"`); the empty path covers every call (`kernel` family). A lookup prefers
/// the kernel at the longest matching path, and host-side queries reach [`Kernel::query`] on the
/// same registration.
pub fn kernel<O: Op>(path: &str, kernel: impl Kernel<O>) {
    let key = match path {
        "" => O::NAME.to_owned(),
        path => format!("{}/{path}", O::NAME),
    };

    interface::register::<dyn Kernel<O>>(&key, Box::new(kernel));
}

/// Host-side policy registrations sharing [`Checkpointable`](crate::Checkpointable) soft-state
/// save/restore (`policy` family: [`Schedule`](crate::schedule::Schedule),
/// [`Allocator`](crate::allocator::Allocator), [`KvConnector`](crate::kv::KvConnector), and
/// [`Controller`](crate::controller::Controller)).
pub mod policy {
    use crate::allocator::Allocator;
    use crate::controller::Controller;
    use crate::interface;
    use crate::kv::KvConnector;
    use crate::schedule::Schedule;

    use super::host;

    /// Registers the deployment's schedule at `"schedule"`.
    pub fn schedule(schedule: impl Schedule + 'static) {
        schedule_at("schedule", schedule);
    }

    /// Registers `schedule` at `path`: below `"schedule"`, a child path where a schedule mounted
    /// above it lends decisions on (`interface::mounted`).
    pub fn schedule_at(path: &str, schedule: impl Schedule + 'static) {
        host(schedule, |schedule| {
            interface::register::<dyn Schedule>(path, Box::new(schedule));
        });
    }

    /// Registers the deployment's page allocator at `"allocator"`.
    pub fn allocator(allocator: impl Allocator + 'static) {
        host(allocator, |allocator| {
            interface::register::<dyn Allocator>("allocator", Box::new(allocator));
        });
    }

    /// Registers the deployment's KV connector at `"kv"`.
    pub fn kv(connector: impl KvConnector + 'static) {
        host(connector, |connector| {
            interface::register::<dyn KvConnector>("kv", Box::new(connector));
        });
    }

    /// Registers a controller under `name`. Every registered controller is called at its period.
    pub fn controller(name: &str, controller: impl Controller + 'static) {
        host(controller, |controller| {
            interface::register::<dyn Controller>(name, Box::new(controller));
        });
    }
}

/// Registers the deployment's step runner (`runner` family).
pub fn runner(runner: impl Runner + 'static) {
    interface::register::<dyn Runner>("runner", Box::new(runner));
}

/// Registers a storage [`Tier`] implementation under `name` (such as `"mock"` or `"host"`)
/// (`tier` family).
pub fn tier(name: &str, tier: impl Tier + 'static) {
    interface::register::<dyn Tier>(name, Box::new(tier));
}

/// Wire protocol handlers and observation probes (`protocol` family:
/// [`Handler`](crate::handler::Handler) and [`Probe`](crate::probe::Probe)).
pub mod protocol {
    use crate::handler::Handler;
    use crate::interface;
    use crate::probe::Probe;

    use super::host;

    /// Registers the handler of the API path `path`.
    pub fn handler(path: &str, handler: impl Handler + 'static) {
        host(handler, |handler| {
            interface::register::<dyn Handler>(path, Box::new(handler));
        });
    }

    /// Registers a probe under `name`. Probes do not replace one another: every registered probe
    /// is attached.
    pub fn probe(name: &str, probe: impl Probe + 'static) {
        host(probe, |probe| {
            interface::register::<dyn Probe>(name, Box::new(probe));
        });
    }
}

/// Registers `implementation`, a host-side implementation (`Schedule`, `Allocator`, `KvConnector`,
/// `Controller`, `Handler`, `Processor`, or `Probe`: code the base calls on the host, never while
/// a device computes), through `register`.
///
/// A module's device slice is the module built with `--cfg hlse_slice="device"`: the program
/// slice of the module whose criterion is its device-side registrations (`Model`, `Kernel`,
/// `Runner`, `Tier`, and every interface a package declares itself). There the implementation is
/// constructed as in the module, and so are its effects, but kept without being registered or
/// dropped, as the module keeps a registration for its instance's lifetime: no code of it is
/// reachable, and the linker leaves it out. Two modules whose device slices are equal compute
/// alike on the devices, which is how the base tells an edit of host code alone
/// (`proto::reload::UpdateKind::Program`) from one a generation takes.
#[cfg(hlse_slice = "device")]
fn host<T>(implementation: T, _register: impl FnOnce(T)) {
    let _kept = std::mem::ManuallyDrop::new(implementation);
}

#[cfg(not(hlse_slice = "device"))]
fn host<T>(implementation: T, register: impl FnOnce(T)) {
    register(implementation);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    struct DummyModel;

    impl Model for DummyModel {
        type Contexts = ();

        fn open(_checkpoint: &Checkpoint, _mesh: &DeviceMesh) -> Result<Self> {
            Ok(Self)
        }

        fn contexts(&self) -> Self::Contexts {}

        fn next(&self, _request: &Request) -> Option<Forward> {
            None
        }

        fn forward(&self, batch: &mut Batch<Self::Contexts>) -> Result<Outputs> {
            assert_eq!(batch.function(), "encode");
            assert_eq!(batch.tokens(), 0);
            assert!(!batch.ids.is_bound());
            Ok(Outputs::default())
        }
    }

    #[test]
    fn forward_with_unbound_ids_does_not_query_handle_zero() {
        let mut arch = ErasedModel::<DummyModel>::new();
        let open_input = abi::encode(&(0u32, DeviceMesh::WHOLE)).unwrap();
        let open_reply =
            <dyn Architecture as Interface>::dispatch(&mut arch, 0, &open_input).unwrap();
        let model: u64 = abi::decode(&open_reply[1..]).unwrap();

        // Dispatch `forward` with `BatchHandles::default()` (as `encode` and non-token stages pass)
        // with no test object dispatcher installed: any call to handle 0 would fail immediately.
        let forward_input = abi::encode(&(
            model,
            "encode".to_owned(),
            0u32,
            crate::model::BatchHandles::default(),
            Vec::<(String, u32, u32)>::new(),
            Vec::<Request>::new(),
            Vec::<(String, u32)>::new(),
        ))
        .unwrap();
        let forward_reply = <dyn Architecture as Interface>::dispatch(&mut arch, 3, &forward_input)
            .expect("non-token forward with unbound ids must succeed without querying handle 0");
        let _outputs: Outputs = abi::decode(&forward_reply[1..]).unwrap();
    }

    #[test]
    fn handle_from_another_architecture_is_refused_safely() {
        let mut first = ErasedModel::<DummyModel>::new();
        let second = ErasedModel::<DummyModel>::new();
        let open_input = abi::encode(&(0u32, DeviceMesh::WHOLE)).unwrap();
        let open_reply =
            <dyn Architecture as Interface>::dispatch(&mut first, 0, &open_input).unwrap();
        let handle: u64 = abi::decode(&open_reply[1..]).unwrap();

        assert!(first.contexts(handle).is_ok());
        assert!(second.contexts(handle).is_err());
        assert!(first.contexts(0).is_err());
        assert!(first.contexts(u64::MAX).is_err());
    }
}
