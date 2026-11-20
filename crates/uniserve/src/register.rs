//! Registration of the standard interfaces: one line each over [`interface::register`].
//!
//! A package calls these in its `register` function, which the deployment's `main` calls once
//! when the base loads the deployment.

use std::any::Any;
use std::marker::PhantomData;

use crate::checkpoint::Checkpoint;
use crate::context::Context;
use crate::controller::Controller;
use crate::handler::{Handler, Processor};
use crate::interface::{self, Interface, output, unknown};
use crate::kv::KvPolicy;
use crate::mesh::DeviceMesh;
use crate::model::{Batch, Call, Model, Outputs, State};
use crate::ops::{Kernel, Op};
use crate::probe::Probe;
use crate::request::Request;
use crate::runner::Runner;
use crate::schedule::Schedule;
use crate::tensor::Tensor;
use crate::{Error, Result, abi};

/// A model as the loop calls it: its type's functions without its type.
pub trait Architecture {
    /// Opens the model on this rank.
    fn open(&self, checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Box<dyn Any>>;

    /// `Model::state` of the opened model: every context of a request with its name.
    fn state(&self, model: &dyn Any) -> Result<Vec<(&'static str, Context)>>;

    /// `Model::next` of the opened model.
    fn next(&self, model: &dyn Any, request: &Request) -> Option<Call>;

    /// `Model::forward` of the opened model, on a batch whose contexts the base lent:
    /// `contexts` holds each context's two halves by its name.
    fn forward(
        &self,
        model: &dyn Any,
        batch: Batch<'_>,
        contexts: Vec<(String, Tensor, Tensor)>,
    ) -> Result<Outputs>;

    /// `Model::compute_logits` of the opened model, of the hidden rows the base lent.
    fn compute_logits(&self, model: &dyn Any, hidden: &Tensor) -> Result<Tensor>;
}

impl Interface for dyn Architecture {
    const NAME: &'static str = "Model";
    const METHODS: &'static [&'static str] =
        &["open", "state", "next", "forward", "compute_logits"];
    const ACCESS: &'static [interface::Access] = &[
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
    ];

    fn dispatch(architecture: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            // open(checkpoint, mesh) -> the opened model, which lives as long as the instance.
            0 => {
                let (checkpoint, mesh): (u32, DeviceMesh) = abi::decode(input)?;
                let model = architecture.open(&Checkpoint { id: checkpoint }, &mesh)?;

                output(&(Box::into_raw(Box::new(model)) as usize as u64))
            }

            // state(model) -> the declaration of each context.
            1 => {
                let model: u64 = abi::decode(input)?;
                let contexts = architecture.state(opened(model))?;

                output(&contexts)
            }

            // next(model, request) -> the call, or none.
            2 => {
                let (model, request): (u64, Request) = abi::decode(input)?;

                output(&architecture.next(opened(model), &request))
            }

            // forward(model, function, batch, [ids, positions, offsets, logits, sampling],
            // contexts, requests) -> the outputs, whose tensors the base holds from here on.
            3 => {
                type Lent = (
                    u64,
                    String,
                    u32,
                    [u32; 5],
                    Vec<(String, u32, u32)>,
                    Vec<Request>,
                );
                let (model, function, id, inputs, contexts, requests): Lent = abi::decode(input)?;
                let [ids, positions, offsets, logits, sampling] = inputs.map(Tensor::from_handle);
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
                    opened(model),
                    Batch {
                        ids: &ids,
                        positions: &positions,
                        offsets: &offsets,
                        logits: &logits,
                        sampling: &sampling,
                        requests: &requests,
                        state: &mut (),
                        function: &function,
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
            4 => {
                let (model, hidden): (u64, u32) = abi::decode(input)?;
                let hidden = Tensor::from_handle(hidden);
                let logits = architecture.compute_logits(opened(model), &hidden)?;

                // The package's hold of the logits ends without releasing them.
                let logits = std::mem::ManuallyDrop::new(logits);
                output(&*logits)
            }

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// The model `open` made, by the handle it returned.
fn opened(model: u64) -> &'static dyn Any {
    // SAFETY: the base passes back a handle `open` returned, a leaked `Box<Box<dyn Any>>` that
    // lives as long as the instance.
    unsafe { &**(model as usize as *const Box<dyn Any>) }
}

struct Typed<M>(PhantomData<M>);

impl<M: Model> Typed<M> {
    fn model(model: &dyn Any) -> Result<&M> {
        model
            .downcast_ref::<M>()
            .ok_or_else(|| Error::new("the model was opened by another architecture"))
    }
}

impl<M: Model> Architecture for Typed<M> {
    fn open(&self, checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Box<dyn Any>> {
        Ok(Box::new(M::open(checkpoint, mesh)?))
    }

    fn state(&self, model: &dyn Any) -> Result<Vec<(&'static str, Context)>> {
        let mut state = Self::model(model)?.state();

        Ok(state
            .contexts()
            .into_iter()
            .map(|(name, context)| (name, context.declaration()))
            .collect())
    }

    fn next(&self, model: &dyn Any, request: &Request) -> Option<Call> {
        Self::model(model).ok()?.next(request)
    }

    fn forward(
        &self,
        model: &dyn Any,
        batch: Batch<'_>,
        mut contexts: Vec<(String, Tensor, Tensor)>,
    ) -> Result<Outputs> {
        let model = Self::model(model)?;

        // The declaration names the contexts; each is bound to the halves the base lent under
        // its name.
        let mut state = model.state();
        for (name, context) in state.contexts() {
            let lent = contexts
                .iter()
                .position(|(lent, ..)| lent == name)
                .ok_or_else(|| Error::new(format!("the base lent no context `{name}`")))?;
            let (_, past, present) = contexts.swap_remove(lent);

            context.lend(past, present);
        }

        model.forward(&mut Batch {
            ids: batch.ids,
            positions: batch.positions,
            offsets: batch.offsets,
            logits: batch.logits,
            sampling: batch.sampling,
            requests: batch.requests,
            state: &mut state,
            function: batch.function,
            id: batch.id,
        })
    }

    fn compute_logits(&self, model: &dyn Any, hidden: &Tensor) -> Result<Tensor> {
        Self::model(model)?.compute_logits(hidden)
    }
}

/// Registers the model `M` for checkpoints whose `config.json` states `architecture`.
pub fn model<M: Model>(architecture: &str) {
    interface::register::<dyn Architecture>(architecture, Box::new(Typed::<M>(PhantomData)));
}

/// Registers the video model `M` and its rules `V` for checkpoints whose pipeline index states
/// `architecture`: `M` computes the pipeline's functions, `V` states its pipeline and the rules of
/// its requests ([`crate::video::Video`]).
pub fn video<M: Model, V: crate::video::Video>(architecture: &str) {
    model::<M>(architecture);
    interface::register::<dyn crate::video::Rules>(
        architecture,
        Box::new(crate::video::Typed::<V>(PhantomData)),
    );
}

/// Registers `kernel` for the calls of the operator `O` whose key path begins with `path`
/// (`"prefill"`, `"bf16"`); the empty path covers every call. A lookup prefers the kernel at
/// the longest matching path.
pub fn kernel<O: Op>(path: &str, kernel: impl Kernel<O>) {
    let key = match path {
        "" => O::NAME.to_owned(),
        path => format!("{}/{path}", O::NAME),
    };

    interface::register::<dyn Kernel<O>>(&key, Box::new(kernel));
}

/// Registers the deployment's schedule.
pub fn schedule(schedule: impl Schedule + 'static) {
    interface::register::<dyn Schedule>("schedule", Box::new(schedule));
}

/// Registers the deployment's runner.
pub fn runner(runner: impl Runner + 'static) {
    interface::register::<dyn Runner>("runner", Box::new(runner));
}

/// Registers a probe under `name`. Probes do not replace one another: every registered probe
/// is attached.
pub fn probe(name: &str, probe: impl Probe + 'static) {
    interface::register::<dyn Probe>(name, Box::new(probe));
}

/// Registers a controller under `name`. Every registered controller is called at its period.
pub fn controller(name: &str, controller: impl Controller + 'static) {
    interface::register::<dyn Controller>(name, Box::new(controller));
}

/// Registers the handler of the API path `path`.
pub fn handler(path: &str, handler: impl Handler + 'static) {
    interface::register::<dyn Handler>(path, Box::new(handler));
}

/// Registers the processor of the models whose `config.json` states `architecture`.
pub fn processor(architecture: &str, processor: impl Processor + 'static) {
    interface::register::<dyn Processor>(architecture, Box::new(processor));
}

/// Registers the deployment's KV movement policy.
pub fn kv(policy: impl KvPolicy + 'static) {
    interface::register::<dyn KvPolicy>("kv", Box::new(policy));
}
