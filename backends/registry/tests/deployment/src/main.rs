//! A deployment of the registry's tests: what each of the core's five things is shown on.
//!
//! - `Toy` (`ToyForCausalLM`): a model of one appended context whose `forward` calls the
//!   operator `double` and the base's `sample`, and whose function `trap` panics and `spin`
//!   never returns.
//! - Two kernels of `double`, at `double` and at the narrower `double/fast`: each calls a
//!   different kernel of the base, so a test sees which one a call resolved to.
//! - `Fifo`: a schedule that takes every waiting request whole into group 0, through the
//!   function `waiting_first`, which a probed copy of the module brackets.
//! - `Picks`: a probe of `Schedule::pick` and of `waiting_first`: the queue's waiting requests as
//!   a gauge, and each call's duration as a histogram labelled by the function.
//! - `Faulty`: a probe that attaches to nothing and traps when asked about the function
//!   `registry_deployment::faults`.

use layers::ops::{Add, AddArgs, Cat, CatArgs};
use layers::prelude::*;
use uniserve::compute::Arg;
use uniserve::request::RequestId;
use uniserve::schedule::{Batch as Work, Budget, Queue, Schedule, Shortage, Victim};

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
        let [x, out] = uniserve::kernel::listed(Self::NAME, arguments)?;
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
                uniserve::base::all_reduce(
                    uniserve::mesh::Axis::Tensor,
                    self.weight.handle(),
                )?;
                unreachable!("writing a weight must fault at the handle boundary");
            }
            "write_past" => {
                let (past, _) = batch.contexts.kv.split();
                uniserve::base::copy(past.handle(), batch.ids.handle())?;
                unreachable!("writing past must fault at the handle boundary");
            }
            "register_late" => {
                register::schedule(Fifo);
                unreachable!("registering after main must fault with Sealed");
            }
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

/// The batch of every waiting request of `queue`, one token each, into `group`: a function of
/// its own, which a probe attaches to by its name.
#[inline(never)]
fn waiting_first(queue: &Queue, group: &uniserve::schedule::Group) -> Work {
    let mut batch = Work::new(group);
    for request in queue.waiting() {
        batch.work.push(uniserve::schedule::Work {
            request: request.id(),
            tokens: 1,
        });
    }
    batch
}

impl Schedule for Fifo {
    fn pick(&mut self, queue: &Queue, _budget: &Budget) -> Vec<Work> {
        // Trigger a forbidden kernel launch inside `Schedule::pick` when request 999 is queued.
        if queue.waiting().any(|request| request.id().0 == 999) {
            let _ = uniserve::base::launch(1, [1, 1, 1], &[]);
            return Vec::new();
        }
        let Some(group) = queue.groups().first() else {
            return Vec::new();
        };

        vec![waiting_first(queue, group)]
    }

    fn preempt(&mut self, queue: &Queue, _shortage: &Shortage) -> Vec<Victim> {
        queue.running().map(Victim::from).collect()
    }

    fn reject(&mut self, _queue: &Queue) -> Vec<RequestId> {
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

fn main() {
    register::model::<Toy>("ToyForCausalLM");
    register::kernel::<Double>("", Adding);
    register::kernel::<Double>("fast", Concatenating);
    register::schedule(Fifo);
    register::probe("picks", Picks);
    register::probe("faulty", Faulty);
}
