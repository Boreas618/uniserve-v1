//! A deployment of the registry's tests: what each of the core's five things is shown on.
//!
//! - `Toy` (`ToyForCausalLM`): a model of one appended context whose `forward` calls the
//!   operator `double` and the base's `sample`, and whose function `trap` panics and `spin`
//!   never returns; `media_once` calls the base's media service once before forwarding, and
//!   `media_spin` calls it without end.
//! - Two kernels of `double`, at `double` and at the narrower `double/fast`: each calls a
//!   different kernel of the base, so a test sees which one a call resolved to.
//! - `Fifo`: a schedule that takes every waiting request whole into group 0, through the
//!   function `waiting_first`, which a probed copy of the module brackets.
//! - `Picks`: a probe of `Schedule::pick` and of `waiting_first`: the queue's waiting requests as
//!   a gauge, and each call's duration as a histogram labelled by the function.
//! - `Faulty`: a probe that attaches to nothing and traps when asked about the function
//!   `registry_deployment::faults`.
//! - `Stepping`: a controller that asks for one more running request every call and one more
//!   for each lifecycle event the call lends, and traps when the options it reads state
//!   `registry_deployment.traps`.

use std::num::NonZeroU32;

use layers::ops::{Add, AddArgs, Cat, CatArgs};
use layers::prelude::*;
use hlse::compute::Arg;
use hlse::controller::{self, Controller};
use hlse::options::Options;
use hlse::time::{Duration, secs};
use hlse::decision::{Candidates, Pick};
use hlse::request::Request;
use hlse::schedule::{self, Block, Budget, Group, Schedule, Shortage, Victim};

/// `out = 2 x`, by one of two kernels.
struct Double;

struct DoubleArgs<'a> {
    x: &'a Tensor,
    out: &'a mut Tensor,
    fast: bool,
}

impl Op for Double {
    const NAME: &'static str = "double";
    type Args<'a> = DoubleArgs<'a>;

    fn key(arguments: &DoubleArgs<'_>) -> String {
        match arguments.fast {
            true => "fast".to_owned(),
            false => String::new(),
        }
    }

    fn arguments<'a>(arguments: &'a mut DoubleArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Write(arguments.out)]
    }

    /// `fast` is read by the key alone, which the base resolved before.
    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<DoubleArgs<'a>> {
        let [x, out] = hlse::kernel::listed(Self::NAME, arguments)?;
        Ok(DoubleArgs {
            x: x.read()?,
            out: out.write()?,
            fast: false,
        })
    }
}

/// `double` as two additions of the base's `scaled_add`.
struct Adding;

impl Kernel<Double> for Adding {
    fn launch(&self, arguments: DoubleArgs<'_>) -> Result<()> {
        call::<Add>(AddArgs {
            x: arguments.x,
            into: arguments.out,
        })?;
        call::<Add>(AddArgs {
            x: arguments.x,
            into: arguments.out,
        })
    }
}

/// `double` as one `cat` of the base, at the narrower key.
struct Concatenating;

impl Kernel<Double> for Concatenating {
    fn launch(&self, arguments: DoubleArgs<'_>) -> Result<()> {
        call::<Cat>(CatArgs {
            left: arguments.x,
            right: arguments.x,
            out: arguments.out,
        })
    }
}

#[derive(Contexts)]
struct ToyState {
    kv: Context,
}

struct Toy {
    width: usize,
    weight: Tensor,
}

impl Model for Toy {
    type Contexts = ToyState;

    fn open(checkpoint: &Checkpoint, _mesh: &DeviceMesh) -> Result<Self> {
        let config: serde_json::Value = checkpoint.config()?;
        let width = config["hidden_size"]
            .as_u64()
            .ok_or_else(|| Error::new("no hidden_size"))? as usize;
        let weight = checkpoint
            .weights(DType::Bf16)
            .at("w")
            .tensor(&[width], Parallel::None)?;

        Ok(Self { width, weight })
    }

    fn contexts(&self) -> ToyState {
        ToyState {
            // One layer keeping `4 · width` bytes at every position.
            kv: Context::append(1, &[("kv", DType::U8, &[self.width * 4])]),
        }
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        match request.pending() {
            0 => None,
            tokens => Some(Forward::new("forward", tokens)),
        }
    }

    fn forward(&self, batch: &mut Batch<ToyState>) -> Result<Outputs> {
        match batch.function() {
            "trap" => panic!("the toy model traps on purpose"),
            "spin" => loop {
                std::hint::black_box(&batch.ids);
            },
            "write_weight" => {
                // Attempt to write a read-only weight handle via `all_reduce`.
                hlse::base::all_reduce(
                    hlse::mesh::Axis::Tensor,
                    self.weight.handle(),
                )?;
                unreachable!("writing a weight must fault at the handle boundary");
            }
            "write_past" => {
                let (past, _) = batch.contexts.kv.split();
                hlse::base::copy(past.handle(), batch.ids.handle())?;
                unreachable!("writing past must fault at the handle boundary");
            }
            "register_late" => {
                register::policy::schedule(Fifo);
                unreachable!("registering after main must fault with Sealed");
            }
            // One call of the base's media service, then the forward as usual.
            "media_once" => {
                let _ = hlse::media::probe("image", &[]);
            }
            // Calls of the base's media service for as long as the call is let run.
            "media_spin" => loop {
                let _ = hlse::media::probe("image", &[]);
            },
            _ => {}
        }

        let fast = batch.function() == "fast";
        let (past, present) = batch.contexts.kv.split();
        let mut doubled = past.like();
        call::<Double>(DoubleArgs {
            x: past,
            out: &mut doubled,
            fast,
        })?;
        call::<Add>(AddArgs {
            x: &doubled,
            into: present,
        })?;

        let tokens = layers::nn::sample(&doubled, batch.sampling)?;
        Ok(Outputs::tokens(tokens).with("doubled", doubled))
    }
}

/// Every waiting request whole into group 0.
struct Fifo;

/// The batch of every request of `waiting`, one token each, into `group`: a function of its own,
/// which a probe attaches to by its name.
#[inline(never)]
fn waiting_first<'s>(
    waiting: Candidates<'s, Request>,
    group: Pick<'s, Group>,
) -> schedule::Batch<'s> {
    let mut batch = schedule::Batch::new(group);
    for (request, _) in waiting.split() {
        batch.push(request, NonZeroU32::MIN);
    }
    batch
}

impl hlse::Checkpointable for Fifo {}

impl Schedule for Fifo {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        _budget: Budget,
    ) -> Vec<schedule::Batch<'s>> {
        let (_, waiting) = requests.partition(|request| request.group().is_some());
        // Trigger a forbidden kernel launch inside `Schedule::pick` when request 999 is queued.
        if waiting.iter().any(|request| request.id().0 == 999) {
            let _ = hlse::base::launch(1, [1, 1, 1], &[]);
            return Vec::new();
        }
        let Some((group, _)) = groups.split().into_iter().next() else {
            return Vec::new();
        };

        vec![waiting_first(waiting, group)]
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        _blocks: Candidates<'s, Block>,
        _shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        requests
            .split()
            .into_iter()
            .map(|(request, _)| Victim::Request(request))
            .collect()
    }

    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

/// The waiting requests of every pick, and the duration of every call it attached to.
struct Picks;

impl Probe for Picks {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Schedule::pick") || function.is("registry_deployment::waiting_first")
    }

    fn on_close(&mut self, span: &Span) {
        let function = span.function();
        if function.is("Schedule::pick") {
            gauge!("waiting").set(span.queue().waiting().count());
        }

        histogram!("call_seconds", "function" => function.name()).record(span.duration());
    }
}

/// The function [`Faulty`] traps when asked whether it attaches to.
const FAULTS: &str = "registry_deployment::faults";

/// A probe that attaches to nothing, and traps when asked whether it attaches to [`FAULTS`].
struct Faulty;

impl Probe for Faulty {
    fn enabled(&self, function: &Function) -> bool {
        if function.is(FAULTS) {
            panic!("the probe traps on purpose");
        }
        false
    }

    fn on_close(&mut self, _span: &Span) {}
}

/// The entry of `Options::extra` whose presence makes [`Stepping`] trap.
const TRAPS: &str = "registry_deployment.traps";

/// A controller that answers every call with the options it read and one more running request,
/// plus one for each lifecycle event the call lends, and traps when the options state [`TRAPS`].
struct Stepping;

impl hlse::Checkpointable for Stepping {}

impl Controller for Stepping {
    fn period(&self) -> Duration {
        secs(1)
    }

    fn tune(&mut self, options: &Options) -> Option<Options> {
        if options.extra(TRAPS).is_some() {
            panic!("the controller traps on purpose");
        }
        let lent = u32::try_from(controller::events().len()).unwrap_or(u32::MAX);
        let mut next = options.clone();
        next.max_running_requests = next.max_running_requests.saturating_add(1 + lent);
        Some(next)
    }
}

fn main() {
    register::model::register::<Toy>("ToyForCausalLM");
    register::kernel::<Double>("", Adding);
    register::kernel::<Double>("fast", Concatenating);
    register::policy::schedule(Fifo);
    register::protocol::probe("picks", Picks);
    register::protocol::probe("faulty", Faulty);
    register::policy::controller("stepping", Stepping);
}
