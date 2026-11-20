//! Graph state, generation transitions, axis configuration, and shadow helpers for [`Graphs`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use ops::allocator::ALIGNMENT;
use ops::breaks::BREAK;
use ops::collective::Meet;
use ops::moe::ExchangeTransport;
use ops::{Context, Generation, Group};
use platform::{DeviceAllocation, DeviceRange, Event, Stream};
use proto::report::KernelLaunch;
use tensor::{Device, Tensor};

use super::capture::Executable;
use super::input_buffer::InputBuffer;
use super::load::Counters;
use super::{Axes, Bucket, Copies, Costs, Graphs, Recorded, Table};
use crate::error::{Error, Result};

/// The device side of a runner's graphs.
pub(super) struct Cuda {
    pub(super) stream: Stream,
    /// The stream these graphs' captures are replayed on: their own, or for graphs beside a
    /// runner's, the runner's, whose step markers the captured range markers read.
    pub(super) replays_on: Stream,
    /// The context that launches: a serving runner's eager and paired forwards compute under
    /// it, and graphs beside them capture under it. A rehearsal's graphs derive each rehearsal's
    /// context from it.
    pub(super) launching: Context,
    /// The runner's region: its input tensors, then its allocator's.
    pub(super) region: DeviceRange,
    /// Recorded on the stream behind each replay and eager forward: what a reader of the
    /// outputs waits on.
    pub(super) done: Event,
    /// The device memory of a rehearsal's graphs, while a generation is rehearsed: a region as
    /// large as the runner's.
    pub(super) rehearsal: RefCell<Option<DeviceAllocation>>,
    /// The runner's expert load, which the launching context lends its forwards, once it was
    /// given its routed layers ([`Graphs::set_expert_load`]).
    pub(super) load: RefCell<Option<Counters>>,
}

/// What changes while a runner serves.
pub(super) struct State {
    /// The generation that serves whole: eager forwards launch its kernels, and every bucket not
    /// switched ahead of it replays its graphs.
    pub(super) serving: Arc<Generation>,
    /// The generation update in flight.
    pub(super) update: Update,
    /// The kernel generation the step being prepared was stamped with ([`Graphs::stamp`]): the
    /// newest generation its replay may take a graph of.
    pub(super) stamp: Option<u64>,
    /// The launch table of each profiled bucket.
    pub(super) profiles: HashMap<Bucket, Table>,
    /// The most one paired call of each profiled bucket's forward carves from a shadow region
    /// ([`shadowed`]).
    pub(super) shadows: HashMap<Bucket, u64>,
    /// The values area of a slot that holds the copies of each profiled bucket's forward at any
    /// offsets ([`input_bound`]).
    pub(super) inputs: HashMap<Bucket, u64>,
    /// The graph of each captured bucket, by the generation it was captured for.
    pub(super) graphs: HashMap<(Bucket, u64), Graph>,
    /// The replays of each bucket since the graphs were made: what orders a generation's
    /// captures, the most used bucket first ([`Graphs::prepare`]).
    pub(super) uses: HashMap<Bucket, u64>,
    /// The input buffer: page-locked for graphs that serve or rehearse, and made at the first
    /// use over ordinary host memory for graphs that hold no device or capture beside.
    pub(super) buffer: Option<InputBuffer>,
    /// The step prepared for a bucket, until the replay, the eager forward or the paired
    /// forward that issues it.
    pub(super) prepared: Option<Prepared>,
    /// The step the next replay or eager forward is, when the worker stated one
    /// ([`Graphs::mark_step`]): its batch's number.
    pub(super) step: Option<u64>,
    /// The step id for aligning local TP ranks in [`Graphs::replay`]; kept independent of
    /// `step` so [`Graphs::bracket_step`] can consume `step` without suppressing replay alignment.
    pub(super) align_step: Option<u64>,
    /// What paired forwards are compared with, once the device's scratch pool gave its region
    /// ([`Graphs::set_shadow`]).
    pub(super) shadow: Option<Arc<Mutex<ops::Comparison>>>,
    /// The pairs the paired forwards of the generation being prepared could not compare, each
    /// with the reason.
    pub(super) uncompared: Vec<String>,
    /// The kernels the serving forwards launched since the graphs were made: a replay's
    /// captured kernel nodes, an eager forward's launches ([`Graphs::launches`]).
    pub(super) launches: u64,
    /// The serving forwards since the graphs were made, by how they ran: graphs replayed, and
    /// forwards run eagerly ([`Graphs::forwards`]).
    pub(super) replays: u64,
    pub(super) eager: u64,
    /// The serving forwards not yet counted by operator and key, by bucket and the generation
    /// of the graph replayed (`None` for a forward run eagerly, which launched what the
    /// bucket's profile run did). A step only adds to its entry; [`Graphs::take_kernels`]
    /// expands the entries through their launch tables, and a graph is expanded before it is
    /// released ([`State::settle`]).
    pub(super) pending: HashMap<(Bucket, Option<u64>), u64>,
    /// The operator launches counted from `pending` and not yet taken.
    pub(super) kernels: BTreeMap<KernelLaunch, u64>,
}

/// The step prepared for a bucket ([`Graphs::prepare_inputs`], [`Graphs::unpaired`]).
pub(super) enum Prepared {
    /// The bucket's inputs, in this slot of the input buffer, for the graph of the generation
    /// of this number (`None` for an eager forward), with the leading column bytes to copy.
    Inputs(Bucket, usize, Option<u64>, u64),
    /// A paired forward of the bucket that its runner prepared no inputs for, with the reason:
    /// it runs nothing, and the operator it was to compare is reported uncompared.
    Unpaired(Bucket, String),
}

impl Prepared {
    /// The bucket the step is of.
    pub(super) const fn bucket(&self) -> &Bucket {
        match self {
            Self::Inputs(bucket, _, _, _) | Self::Unpaired(bucket, _) => bucket,
        }
    }
}

/// Where a generation update stands.
pub(super) enum Update {
    /// One generation serves and no other is held.
    Steady,
    /// `next` is prepared beside the serving generation. `pending` are the captured buckets
    /// whose result the capture thread has not installed; `switched` the installed ones that
    /// serve from `next` ahead of the others ([`Graphs::switch_buckets`]).
    Preparing {
        next: Arc<Generation>,
        pending: BTreeSet<Bucket>,
        switched: BTreeSet<Bucket>,
    },
    /// The prepared generation serves whole, on trial, and `kept` is the one it replaced.
    Trial { kept: Arc<Generation> },
}

/// One bucket's captured forward, as a capture made it.
pub struct Graph {
    /// The launches of the forward, with a [`BREAK`] entry at each graph break.
    pub(super) table: Table,
    /// The input copies a replay issues before the launch.
    pub(super) copies: Copies,
    /// The forward's outputs, at the addresses the capture allocated.
    pub(super) outputs: Vec<Tensor>,
    /// The kernels the graph was captured with: what the forward of `prepare_inputs` runs
    /// under before its replay.
    pub(super) kernels: Arc<Generation>,
    /// What a replay launches; `None` for graphs that hold no device.
    pub(super) executable: Option<Executable>,
    /// What the capture cost.
    pub(super) costs: Costs,
}

impl Graph {
    /// What the capture of this graph cost.
    pub fn costs(&self) -> Costs {
        self.costs
    }
}

impl Graphs {
    /// The group of the runner's partitioned forwards: this rank is member `rank` of `ranks`,
    /// and collectives are issued through `group`. The meta contexts take the split alone.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_group`.
    pub(crate) fn set_group(&self, group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Result<()> {
        self.set_axes(vec![(group, rank, ranks)])
    }

    /// The axes of the runner's forwards partitioned along several: per axis, in the order the
    /// model addresses them by (`nn::collective::along`), its group and this rank's place in it
    /// as [`Graphs::set_group`] takes one. The meta contexts take the splits alone.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_axes`.
    pub(crate) fn set_axes(&self, axes: Axes) -> Result<()> {
        let splits: Axes = axes
            .iter()
            .map(|(_, rank, ranks)| (None, *rank, *ranks))
            .collect();
        self.profile.set_axes(splits.clone())?;
        self.preparing.set_axes(splits)?;

        if let Some(cuda) = &self.device {
            cuda.launching.set_axes(axes)?;
        }
        Ok(())
    }

    /// The groups the runner's forwards communicate over (`ops::Context::groups`): its launching
    /// context's; none for graphs that hold no device.
    pub(crate) fn groups(&self) -> Vec<Arc<Group>> {
        self.device
            .as_ref()
            .map(|cuda| cuda.launching.groups())
            .unwrap_or_default()
    }

    /// The expert exchange of the runner's forwards (`ops::Context::set_exchange`).
    pub(crate) fn set_exchange(&self, transport: Option<ExchangeTransport>, meet: Option<Meet>) {
        if let Some(cuda) = &self.device {
            cuda.launching.set_exchange(transport, meet);
        }
    }

    /// Counts the tokens each expert of `layers`, the model's routed layers by module path with
    /// their expert counts, takes in the serving forwards of these graphs: zeroed counters on
    /// the device, which the launching context lends the forwards as their expert load
    /// (`ops::moe::ExpertLoad`) and [`Graphs::take_expert_tokens`] reads. Graphs that hold no
    /// device count nothing.
    ///
    /// Set it before graphs beside these are made ([`Graphs::beside`]): their context lends the
    /// load as it stands, so the graphs they capture count into the same counters. A rehearsal
    /// and a paired forward count nothing.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the counters' memory, or a layer of no expert.
    pub fn set_expert_load(&self, layers: &BTreeMap<String, u32>) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };

        let (counters, load) = Counters::new(layers, &cuda.stream)?;
        cuda.launching.set_expert_load(Some(load));
        *cuda.load.borrow_mut() = Some(counters);
        Ok(())
    }

    /// The tokens each routed layer's experts took in the serving forwards these graphs issued
    /// up to the previous take, since the take before it, by layer module path and the model's
    /// own expert id, of the layers whose experts took any. The device is not waited for: the
    /// counts of a take's own period are read behind the stream and stated by the next one.
    /// Empty for graphs that count no expert load.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the read.
    pub fn take_expert_tokens(&self) -> Result<BTreeMap<String, Vec<u64>>> {
        let Some(cuda) = &self.device else {
            return Ok(BTreeMap::new());
        };

        match cuda.load.borrow_mut().as_mut() {
            Some(counters) => counters.take(),
            None => Ok(BTreeMap::new()),
        }
    }

    /// The splits of the axes the profile context holds, with no group: what the meta contexts
    /// of graphs beside these take.
    pub(super) fn splits(&self) -> Result<Axes> {
        Ok(self
            .profile
            .splits()
            .into_iter()
            .map(|(rank, ranks)| (None, rank, ranks))
            .collect())
    }

    // ---- The profile run ----

    // ---- Generations ----

    /// The number of the generation that serves whole.
    pub fn generation(&self) -> u64 {
        self.state.borrow().serving.number()
    }

    /// The generation that serves whole: the kernels an eager forward launches, which the
    /// device's context loaded. The engine builds the next generation of the device from it,
    /// and the memories of the device's rank launch their own work from it.
    pub fn kernels(&self) -> Arc<Generation> {
        Arc::clone(&self.state.borrow().serving)
    }

    /// Installs a captured graph of `bucket` for the generation of `number`, the serving one at
    /// warm-up or the one being prepared, or for the one being prepared the finding that the
    /// bucket keeps its graph (`graph` is `None`). The bucket is then ready to switch.
    ///
    /// # Errors
    ///
    /// When `number` is neither, or the bucket was installed already.
    pub fn install(&self, bucket: &Bucket, number: u64, graph: Option<Graph>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        validate_install_state(&mut state, bucket, number, graph.is_some())?;
        if let Some(graph) = graph {
            record_installed_graph(&mut state, bucket.clone(), number, graph);
        }
        Ok(())
    }

    /// Begins preparing `next` beside the serving generation for paired forwards alone, when the
    /// generation captures the runner's graphs for another shape of it (`Runner::reshape`): no
    /// bucket of these graphs is examined, since the shape's graphs are captured for graphs of
    /// their own ([`Graphs::over`]), and a paired forward of a bucket of these graphs compares
    /// each function the generation changes with the serving one ([`Graphs::compare`]). The
    /// preparation ends with [`Graphs::rollback`] of `next`, at the switch to the shape as when
    /// the generation is given back. Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// As [`Graphs::prepare`].
    pub fn pair(&self, next: Arc<Generation>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        check_steady_for_next(&state, &next)?;

        state.uncompared.clear();
        state.update = Update::Preparing {
            next,
            pending: BTreeSet::new(),
            switched: BTreeSet::new(),
        };
        Ok(())
    }

    /// The buckets of the generation being prepared whose result is not installed yet, in
    /// ascending order; empty when every one is, or no generation is being prepared.
    pub(crate) fn pending(&self) -> Vec<Bucket> {
        match &self.state.borrow().update {
            Update::Preparing { pending, .. } => pending.iter().cloned().collect(),
            _ => Vec::new(),
        }
    }

    /// Switches `buckets` to the prepared generation `number` ahead of the others: from the
    /// next step on, a batch stamped with it ([`Graphs::stamp`]) replays their graphs of that
    /// generation, or the graph each kept. A bucket these graphs hold no graph of is none of
    /// theirs and is passed over.
    ///
    /// # Errors
    ///
    /// When `number` is not the generation being prepared, or a bucket's result is not
    /// installed yet.
    pub fn switch_buckets(&self, number: u64, buckets: &[Bucket]) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let held: BTreeSet<Bucket> = state
            .graphs
            .keys()
            .map(|(bucket, _)| bucket.clone())
            .collect();

        let Update::Preparing {
            next,
            pending,
            switched,
        } = &mut state.update
        else {
            return Err(Error::Invariant(format!(
                "generation {number} is not being prepared"
            )));
        };
        if next.number() != number {
            return Err(Error::Invariant(format!(
                "generation {number} is not being prepared: generation {} is",
                next.number()
            )));
        }

        for bucket in buckets.iter().filter(|bucket| held.contains(bucket)) {
            if pending.contains(bucket) {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} switches to generation {number} before its capture was \
                     installed"
                )));
            }
            switched.insert(bucket.clone());
        }
        Ok(())
    }

    /// Switches to the prepared generation `number` whole: from the next step on every bucket
    /// replays its graph of it, or the graph it kept, eager forwards launch its kernels, and it
    /// serves on trial, the generation it replaces kept.
    ///
    /// # Errors
    ///
    /// When `number` is not the prepared generation, or a bucket's result is not installed.
    pub fn switch(&self, number: u64) -> Result<()> {
        let mut state = self.state.borrow_mut();

        let next = match &state.update {
            Update::Preparing { next, pending, .. } if next.number() == number => {
                if let Some(bucket) = pending.first() {
                    return Err(Error::Invariant(format!(
                        "generation {number} is not prepared: bucket {bucket} is still to be \
                         examined"
                    )));
                }
                Arc::clone(next)
            }
            _ => {
                return Err(Error::Invariant(format!(
                    "generation {number} was not prepared: generation {} serves",
                    state.serving.number()
                )));
            }
        };

        if let Some(cuda) = &self.device {
            cuda.launching.set_kernels(Arc::clone(&next));
        }
        let kept = std::mem::replace(&mut state.serving, next);
        state.update = Update::Trial { kept };
        Ok(())
    }

    /// Gives these graphs the region the shadow outputs of compared calls are written in:
    /// device memory of the scratch pool, which no serving forward reads.
    ///
    /// # Errors
    ///
    /// For graphs that hold no device.
    pub fn set_shadow(&self, region: platform::Buffer) -> Result<()> {
        self.cuda()?;

        self.state.borrow_mut().shadow = Some(Arc::new(Mutex::new(ops::Comparison::new(region))));
        Ok(())
    }

    /// The pairs the paired forwards of the generation being prepared could not compare, each
    /// with the reason: what the update has no evidence for.
    pub fn uncompared(&self) -> Vec<String> {
        self.state.borrow().uncompared.clone()
    }

    /// Commits the trial of generation `number`: the kept generation is released, with every
    /// graph a newer one replaced and the kernels only they held, once the device has passed
    /// the last batch that replayed one.
    ///
    /// # Errors
    ///
    /// When `number` is not serving on trial, or the device cannot be waited for.
    pub fn commit(&self, number: u64) -> Result<()> {
        {
            let state = self.state.borrow();
            if !matches!(state.update, Update::Trial { .. }) || state.serving.number() != number {
                return Err(Error::Invariant(format!(
                    "generation {number} is not on trial: generation {} serves",
                    state.serving.number()
                )));
            }
        }
        self.settle()?;

        let mut state = self.state.borrow_mut();
        let replaced = replaced_graph_keys(&state);
        state.settle();
        for key in replaced {
            state.graphs.remove(&key);
        }

        // The last reference to the kept generation's kernels that no graph holds drops here.
        state.update = Update::Steady;
        drop(state);
        let _ = platform::reclaim::flush();
        if let Some(cuda) = &self.device {
            let _ = cuda.stream.device().trim_graph_memory();
        }
        Ok(())
    }

    /// Rolls generation `number` back. Being prepared, its buckets switched ahead serve their
    /// kept graphs again from the next batch on and its graphs are released; on trial, the kept
    /// generation serves again from the next batch on and the rolled-back generation's graphs
    /// are released. A graph is released once the device has passed the last batch that
    /// replayed it.
    ///
    /// # Errors
    ///
    /// When `number` is neither on trial nor being prepared, or the device cannot be waited
    /// for.
    pub fn rollback(&self, number: u64) -> Result<()> {
        check_rollback_target(&self.state.borrow(), number)?;
        self.settle()?;

        let mut state = self.state.borrow_mut();
        if let Update::Trial { kept } = std::mem::replace(&mut state.update, Update::Steady) {
            if let Some(cuda) = &self.device {
                cuda.launching.set_kernels(Arc::clone(&kept));
            }
            state.serving = kept;
        }
        state.settle();
        state
            .graphs
            .retain(|(_, generation), _| *generation != number);
        drop(state);
        let _ = platform::reclaim::flush();
        if let Some(cuda) = &self.device {
            let _ = cuda.stream.device().trim_graph_memory();
        }
        Ok(())
    }

    /// The device bytes a generation that replaces `operators` takes beside the serving graphs
    /// until its commit: the instantiations of the serving graphs that launch one of them, each
    /// captured again for it, and, when any does, a rehearsal's memory, a region as large as
    /// the runner's. Each graph's figure is what its capture measured ([`Costs::bytes`]).
    pub(crate) fn update_bytes(&self, operators: &BTreeSet<String>) -> u64 {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let mut graphs = 0;
        let mut any = false;
        for ((bucket, generation), graph) in &state.graphs {
            let served = served(&state.graphs, serving, bucket).map(|(newest, _)| newest);
            let launches = graph
                .table
                .iter()
                .any(|(operator, _, _)| operators.contains(operator.as_ref()));
            if served == Some(*generation) && launches {
                graphs += graph.costs.bytes;
                any = true;
            }
        }

        let rehearsal = match &self.device {
            Some(cuda) if any => cuda.region.bytes() as u64,
            _ => 0,
        };
        graphs + rehearsal
    }

    /// The device bytes one graph of these graphs' instantiations takes, at the mean of the
    /// serving graphs' that were instantiated, at their first replay (`Costs::bytes`): what a
    /// generation that captures the buckets of another shape of the runner counts for each of
    /// them beside the serving graphs until it commits. Zero for graphs that hold no device, no
    /// graph or none replayed yet.
    pub(crate) fn graph_bytes(&self) -> u64 {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let (mut bytes, mut graphs) = (0_u64, 0_u64);
        for ((bucket, generation), graph) in &state.graphs {
            let served = served(&state.graphs, serving, bucket).map(|(newest, _)| newest);
            let instantiated = graph
                .executable
                .as_ref()
                .is_some_and(|executable| executable.renewed().is_some());
            if served == Some(*generation) && instantiated {
                bytes += graph.costs.bytes;
                graphs += 1;
            }
        }
        bytes.checked_div(graphs).unwrap_or(0)
    }
}

/// `tokens`, a step's chosen tokens on the device, on the host as `u32`s.
///
/// # Errors
///
/// A tensor of no integer element type, or a device that cannot be read.
/// What reads a forward's chosen tokens, and its most likely tokens at each position when the
/// runner states them, from the forward's outputs ([`Graphs::agreement`]).
pub(crate) type Read<'a> = dyn Fn(&[Tensor]) -> Option<(Tensor, Option<Tensor>)> + 'a;

/// What one side of a paired forward chose ([`Graphs::agreement`]): the token at each position,
/// and the most likely tokens at each, most likely first (empty when the runner states none).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Chosen {
    pub(crate) tokens: Vec<u32>,
    pub(crate) candidates: Vec<Vec<u32>>,
}

/// The rows of `rows`, a `[positions, k]` tensor of token ids, on the host.
pub(super) fn host_rows(rows: &Tensor) -> Result<Vec<Vec<u32>>> {
    let read = match rows.dtype() {
        tensor::DType::U32 => rows.to_vec2::<u32>(),
        _ => rows
            .to_dtype(tensor::DType::U32)
            .and_then(|rows| rows.to_vec2::<u32>()),
    };
    read.map_err(|error| Error::Invalid(format!("reading the most likely tokens: {error}")))
}

pub(super) fn host_tokens(tokens: &Tensor) -> Result<Vec<u32>> {
    let read = match tokens.dtype() {
        tensor::DType::U32 => tokens.to_vec1::<u32>(),
        tensor::DType::I64 => tokens
            .to_vec1::<i64>()
            .map(|tokens| tokens.into_iter().map(|token| token as u32).collect()),
        _ => tokens
            .to_dtype(tensor::DType::U32)
            .and_then(|tokens| tokens.to_vec1::<u32>()),
    };
    read.map_err(|error| Error::Invalid(format!("reading the chosen tokens: {error}")))
}

/// Whether two launch tables hold the same launches: the same operators with the same keys in
/// the same order, breaks included. Module paths are not compared: they name where a launch
/// was issued, not what it launches.
pub(super) fn same_launches(
    left: &[(std::borrow::Cow<'static, str>, String, String)],
    right: &Table,
) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|((operator, key, _), (other, other_key, _))| {
                operator == other && key == other_key
            })
}

/// Whether `next` launches `operator` under `key` with another kernel than `serving`.
fn kernel_changed(operator: &str, key: &str, serving: &Generation, next: &Generation) -> bool {
    let (held, new) = (serving.images(operator, key), next.images(operator, key));
    held.len() != new.len()
        || held
            .iter()
            .zip(&new)
            .any(|(held, new)| !Arc::ptr_eq(held, new))
}

/// The launches of `table` whose kernel is another in `next` than in `serving`, as indices
/// into the table's launches in launch order, breaks not counted.
fn changed_launches(table: &Table, serving: &Generation, next: &Generation) -> Vec<usize> {
    table
        .iter()
        .filter(|(operator, _, _)| operator.as_ref() != BREAK)
        .enumerate()
        .filter(|(_, (operator, key, _))| kernel_changed(operator, key, serving, next))
        .map(|(index, _)| index)
        .collect()
}

/// Whether `bucket` needs a fresh capture for `next` beside `serving` and its `held` table.
pub(super) fn needs_generation_capture(
    profiled: &Table,
    held: Option<&[(std::borrow::Cow<'static, str>, String, String)]>,
    serving: Option<&Generation>,
    next: &Generation,
) -> bool {
    let probes_moved = |serving: &Generation| {
        crate::profiling::markers::Markers::installed()
            .is_some_and(|markers| markers.moved(serving.number(), next.number()))
    };
    match (held, serving) {
        (Some(held), Some(serving)) => {
            !same_launches(held, profiled)
                || !changed_launches(profiled, serving, next).is_empty()
                || probes_moved(serving)
        }
        _ => true,
    }
}

/// Whether a captured `profiled` bucket launches any non-cubin kernel that needs rehearsal.
pub(super) fn needs_generation_rehearsal(
    profiled: &Table,
    held: Option<&[(std::borrow::Cow<'static, str>, String, String)]>,
    serving: Option<&Generation>,
    next: &Generation,
) -> bool {
    let new_shapes = held.is_none_or(|held| !same_launches(held, profiled));
    profiled.iter().any(|(operator, key, _)| {
        let held = serving.map(|serving| serving.images(operator, key));
        next.images(operator, key).iter().any(|kernel| {
            !kernel.is_cubin()
                && (new_shapes
                    || held
                        .as_ref()
                        .is_none_or(|held| !held.iter().any(|held| Arc::ptr_eq(held, kernel))))
        })
    })
}

/// Returns the device address and byte length to rehearse in: the runner's region when `alone`,
/// or a dedicated rehearsal allocation lazily created on `cuda`.
pub(super) fn acquire_rehearsal_memory(cuda: &Cuda, alone: bool) -> Result<(u64, usize)> {
    let bytes = cuda.region.bytes();
    let memory = match alone {
        true => cuda.region.ptr().address(),
        false => {
            let mut held = cuda.rehearsal.borrow_mut();
            if held.is_none() {
                *held = Some(DeviceAllocation::linear(cuda.stream.device(), bytes)?);
            }
            held.as_ref().map(DeviceAllocation::address).unwrap_or(0)
        }
    };
    Ok((memory, bytes))
}

/// Checks that captured host-to-device input copies match the meta-prepared copies of `bucket`.
pub(super) fn check_prepared_copies(
    bucket: &Bucket,
    prepared: &Copies,
    copies: &Copies,
) -> Result<()> {
    if prepared != copies {
        return Err(Error::Invariant(format!(
            "the forward of bucket {bucket} makes {} host-to-device copies when it is \
             captured and {} under the meta context, or makes them at other offsets or \
             addresses: its host values do not follow from the bucket alone",
            copies.len(),
            prepared.len()
        )));
    }
    Ok(())
}

/// Verifies `state` is steady and `next` is distinct from the currently serving generation.
pub(super) fn check_steady_for_next(state: &State, next: &Generation) -> Result<()> {
    if !matches!(state.update, Update::Steady) {
        return Err(Error::State(
            "a generation update is in flight: commit or roll it back first",
        ));
    }
    if state.serving.number() == next.number() {
        return Err(Error::Invariant(format!(
            "generation {} serves and cannot be prepared beside itself",
            next.number()
        )));
    }
    Ok(())
}

/// Validates and consumes the pending slot in `state` for installing `bucket` of `number`.
fn validate_install_state(
    state: &mut State,
    bucket: &Bucket,
    number: u64,
    has_graph: bool,
) -> Result<()> {
    let serving = state.serving.number();
    match &mut state.update {
        Update::Preparing { next, pending, .. } if next.number() == number => {
            if !pending.remove(bucket) {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} of generation {number} was installed already, or is \
                     none the generation examines"
                )));
            }
        }
        Update::Steady if serving == number => {
            if !has_graph {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} is warmed up with no graph"
                )));
            }
        }
        _ => {
            return Err(Error::Invariant(format!(
                "generation {number} is neither being prepared nor warmed up: generation \
                 {serving} serves"
            )));
        }
    }
    Ok(())
}

/// Inserts an installed `graph` for `(bucket, number)` and updates input-value bounds and profile.
fn record_installed_graph(state: &mut State, bucket: Bucket, number: u64, graph: Graph) {
    let bound = input_bound(&graph.copies);
    let held = state.inputs.entry(bucket.clone()).or_default();
    *held = (*held).max(bound);
    state
        .profiles
        .entry(bucket.clone())
        .or_insert_with(|| graph.table.clone());
    state.graphs.insert((bucket, number), graph);
}

/// Lists `(bucket, generation)` entries superseded by a newer generation for the same bucket.
fn replaced_graph_keys(state: &State) -> Vec<(Bucket, u64)> {
    state
        .graphs
        .keys()
        .filter(|(bucket, generation)| {
            state
                .graphs
                .keys()
                .any(|(other, newer)| other == bucket && newer > generation)
        })
        .cloned()
        .collect()
}

/// Validates that `number` is either currently on trial or being prepared for rollback.
fn check_rollback_target(state: &State, number: u64) -> Result<()> {
    let named = match &state.update {
        Update::Trial { .. } => state.serving.number() == number,
        Update::Preparing { next, .. } => next.number() == number,
        Update::Steady => false,
    };
    if !named {
        return Err(Error::Invariant(format!(
            "generation {number} is neither on trial nor being prepared: generation {} serves",
            state.serving.number()
        )));
    }
    Ok(())
}

impl State {
    pub(super) fn new(serving: Arc<Generation>, buffer: Option<InputBuffer>) -> Self {
        Self {
            serving,
            update: Update::Steady,
            stamp: None,
            profiles: HashMap::new(),
            shadows: HashMap::new(),
            inputs: HashMap::new(),
            graphs: HashMap::new(),
            uses: HashMap::new(),
            buffer,
            prepared: None,
            step: None,
            align_step: None,
            shadow: None,
            uncompared: Vec::new(),
            launches: 0,
            replays: 0,
            eager: 0,
            pending: HashMap::new(),
            kernels: BTreeMap::new(),
        }
    }

    /// Counts every pending forward by operator and descriptor key, through the launch table of
    /// the graph it replayed or the profile run of the bucket it ran eagerly. A forward whose
    /// table is gone counts nothing; every graph is settled before it is released.
    pub(super) fn settle(&mut self) {
        for ((bucket, generation), forwards) in self.pending.drain() {
            let table = match generation {
                Some(generation) => self
                    .graphs
                    .get(&(bucket, generation))
                    .map(|graph| &graph.table),
                None => self.profiles.get(&bucket),
            };
            for (operator, key, _) in table.into_iter().flatten() {
                // A graph break is an entry of the table, not a launch.
                if operator.as_ref() == BREAK {
                    continue;
                }
                let launch = KernelLaunch {
                    operator: operator.as_ref().to_owned(),
                    kernel: key.clone(),
                };
                *self.kernels.entry(launch).or_default() += forwards;
            }
        }
    }

    /// The graph the serving generation serves `bucket` from, with the generation it was
    /// captured for.
    pub(super) fn served(&self, bucket: &Bucket) -> Option<(u64, &Graph)> {
        served(&self.graphs, self.serving.number(), bucket)
    }

    /// The graph a step of `bucket` stamped with kernel generation `stamp` replays, with its
    /// generation: the newest at or below the generation the bucket serves from (the one being
    /// prepared when the bucket switched to it ahead of the others, otherwise the one that
    /// serves) and at or below the stamp.
    pub(super) fn chosen(&self, bucket: &Bucket, stamp: Option<u64>) -> Option<(u64, &Graph)> {
        let mut top = self.serving.number();
        if let Update::Preparing { next, switched, .. } = &self.update
            && switched.contains(bucket)
        {
            top = next.number();
        }
        if let Some(stamp) = stamp {
            top = top.min(stamp);
        }
        served(&self.graphs, top, bucket)
    }
}

/// Splits `region`, a runner's region, into the address of its input tensors, at its first
/// aligned address, and the region of the allocator, which follows them.
///
/// # Errors
///
/// When the region cannot hold `inputs` bytes of input tensors.
pub(super) fn split_region(region: DeviceRange, inputs: u64) -> Result<(u64, DeviceRange)> {
    let start = region.ptr().address();
    let base = start.next_multiple_of(ALIGNMENT);
    let taken = (base - start) + inputs.next_multiple_of(ALIGNMENT);
    let rest = (region.bytes() as u64).checked_sub(taken).ok_or_else(|| {
        Error::Invalid(format!(
            "a region of {} bytes cannot hold {inputs} bytes of input tensors",
            region.bytes()
        ))
    })?;

    let allocator = DeviceRange::new(
        platform::DevicePtr::from_address(start + taken),
        rest as usize,
    );
    Ok((base, allocator))
}

/// Runs `run`, a step's launches on `stream`, between the step's range markers when the worker
/// stated a step and the process holds range markers (`Markers::bracket`), and alone otherwise.
/// The device backend of the GPU `stream` issues on: what captures and replays its graphs.
pub(super) fn backend(stream: &Stream) -> Result<Arc<dyn tensor::backend::BackendDevice>> {
    let ordinal = usize::try_from(stream.device().0)
        .map_err(|_| Error::Invariant(format!("a stream of device {}", stream.device().0)))?;
    match ops::cuda(ordinal) {
        Device::Backend(backend) => Ok(backend),
        Device::Cpu => Err(Error::Invariant(
            "the CUDA device is not a backend device".into(),
        )),
    }
}

pub(super) fn bracket<T>(stream: &Stream, step: Option<u64>, run: impl FnOnce() -> T) -> Result<T> {
    match (step, crate::profiling::markers::Markers::installed()) {
        (Some(step), Some(markers)) => markers.bracket(stream, step, run),
        _ => Ok(run()),
    }
}

/// The graph `bucket` serves from at generation `top`: the one of the newest generation at or
/// below it that holds a graph of the bucket.
///
/// A bucket none of whose kernels changed has no graph of the newer generation and keeps
/// serving from the one it has, and a generation prepared and not yet switched to serves
/// nothing.
pub(super) fn served<'a>(
    graphs: &'a HashMap<(Bucket, u64), Graph>,
    top: u64,
    bucket: &Bucket,
) -> Option<(u64, &'a Graph)> {
    graphs
        .iter()
        .filter(|((held, generation), _)| held == bucket && *generation <= top)
        .max_by_key(|((_, generation), _)| *generation)
        .map(|((_, generation), graph)| (*generation, graph))
}

/// The bytes a slot's values area needs to hold `copies`, a forward's input copies, at any
/// offsets: each copy's bytes and the most its start's alignment can add to them.
///
/// A copy starts at the first aligned offset after the one before it ends (`ops::input`), so the
/// copies of another forward of no more copies and no more bytes in all end within this, however
/// their sizes fall against the alignment.
pub(super) fn input_bound(copies: &Copies) -> u64 {
    copies
        .iter()
        .map(|(_, _, bytes)| bytes + (ALIGNMENT - 1))
        .sum()
}

/// The launch table of the forward `recorded` states, and the most one of its launches carves
/// from a shadow region when it is paired: its outputs and the operands it writes in place. A
/// graph break carves nothing.
pub(super) fn shadowed(recorded: Recorded) -> (Table, u64) {
    let mut most = 0;
    let mut table = Vec::with_capacity(recorded.len());

    for (operator, key, path, bytes) in recorded {
        most = most.max(bytes);
        table.push((operator, key, path));
    }
    (table, most)
}
