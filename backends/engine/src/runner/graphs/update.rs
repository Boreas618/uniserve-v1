//! Graph state, generation transitions, axis configuration, and profile helpers for [`Graphs`].

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use ops::allocator::ALIGNMENT;
use ops::breaks::BREAK;
use ops::collective::Meet;
use ops::moe::{ExchangeTransport, ExpertLoad};
use ops::{Context, Generation, Group};
use platform::{DeviceAllocation, Event, Lease, Stream};
use proto::report::KernelLaunch;
use tensor::backend::Recording;
use tensor::{DType, Device, Tensor};

use super::capture::Executable;
use super::input_buffer::InputBuffer;
use super::load::Counters;
use super::{Axes, Bucket, Copies, Costs, Graphs, PROBE_BYTES, Recorded, Table, spread};
use crate::error::{Error, Result};

/// Module images a retarget replaces, each with the image that replaces it.
type ImagePairs = Vec<(Arc<ops::Image>, Arc<ops::Image>)>;

/// A retarget's cloned graph templates, the images they launch, and the replaced images.
type Templates = (Box<dyn Recording>, Vec<Arc<ops::Image>>, ImagePairs);

/// The rehearsal region of a runner's standing update room (`docs/configuration.md`): device
/// memory sized for the captured buckets of the generation it was made for
/// ([`Graphs::rehearsal_peak`]), which a rehearsal of a bucket on the capture thread
/// ([`Graphs::rehearse`]) computes in, its input tensors at its start and its allocations after
/// them. A rehearsal takes the region's turn for its whole use and returns it only once the device
/// passed what it issued there, so no two rehearsals compute in it at once.
pub(crate) struct RehearsalRegion {
    pub(super) memory: Arc<DeviceAllocation>,
    /// Held by the rehearsal computing in the region, so no two do at once.
    pub(super) turn: std::sync::Mutex<()>,
}

impl RehearsalRegion {
    /// A region of `bytes` bytes of `device`'s memory.
    pub(super) fn new(device: platform::DeviceId, bytes: usize) -> Result<Self> {
        Ok(Self {
            memory: Arc::new(DeviceAllocation::linear(device, bytes)?),
            turn: std::sync::Mutex::new(()),
        })
    }
}

/// The device side of a runner's graphs.
pub(super) struct Cuda {
    pub(super) stream: Stream,
    /// The stream these graphs' captures are replayed on: their own, or for graphs beside a
    /// runner's, the runner's, whose step markers the captured range markers read.
    pub(super) replays_on: Stream,
    /// The context that launches: a serving runner's eager forwards compute under it, and graphs beside them capture under it. A rehearsal's graphs derive each rehearsal's
    /// context from it.
    pub(super) launching: Context,
    /// The lease of the runner's region: its input tensors, then its allocator's. Every input
    /// tensor, every tensor a forward allocates and every graph captured over them holds it.
    pub(super) region: Lease,
    /// Recorded on the stream behind each replay and eager forward: what a reader of the
    /// outputs waits on.
    pub(super) done: Event,
    /// The device memory rehearsals of these graphs' buckets run in, sized for the captured
    /// buckets of the generation it was made for ([`Graphs::rehearsal_peak`]): made by the first
    /// [`Graphs::rehearsal`] of the graphs and shared by every graphs made from them so, and by
    /// the graphs of a shape whose rehearsals it holds ([`Graphs::over`]). Held for as long as
    /// any of them, so no generation that rehearses within it allocates or releases it beside
    /// the serving graphs. `None` until the first such graphs are made.
    pub(super) rehearsal: RefCell<Option<Arc<RehearsalRegion>>>,
    /// The runner's expert load, which the launching context lends its forwards, once it was
    /// given its routed layers ([`Graphs::set_expert_load`]).
    pub(super) load: RefCell<Option<Counters>>,
    /// The memory trace's lease of `region`, which these graphs' forwards hold and which is
    /// given back when the graphs drop.
    pub(super) lease: platform::trace::Lease,
}

impl Cuda {
    /// States, in the memory trace and live ledger, a forward these graphs issued on their stream
    /// over their region, holding their lease: called before the point recorded behind it.
    pub(super) fn traced_forward(&self) -> Result<()> {
        // A forward writes some of its region's bytes, which fills it for no reader, and reads
        // the device tables written on its stream.
        platform::trace::try_step(
            self.stream.raw(),
            platform::trace::Range::Address(self.region.ptr().address()),
            self.lease.id(),
        )?;
        Ok(())
    }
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
    /// Distinct `(dtype, merged_rank)` layouts written during profiling: what a per-operator
    /// comparison of the resident shadow sandbox compiles its `difference` kernels for.
    pub(super) written_layouts: std::collections::HashSet<(tensor::DType, usize)>,
    /// The most one compared call of each profiled bucket's forward carves from a shadow region
    /// ([`shadowed`]).
    pub(super) shadows: HashMap<Bucket, u64>,
    /// The values area of a slot that holds the copies of each profiled bucket's forward at any
    /// offsets ([`input_bound`]).
    pub(super) inputs: HashMap<Bucket, u64>,
    /// The furthest byte of the allocator's region each profiled bucket's forward reached: what
    /// a rehearsal of the bucket allocates in the rehearsal region after the input tensors
    /// ([`Graphs::rehearsal_peak`]).
    pub(super) peaks: HashMap<Bucket, u64>,
    /// The furthest bytes of the allocator's region and of the input buffer the forwards of a
    /// profile pass these graphs adopted reached ([`Graphs::adopt_profiles`]).
    pub(super) adopted: (u64, u64),
    /// The graph of each captured bucket, by the generation it was captured for.
    pub(super) graphs: HashMap<(Bucket, u64), Graph>,
    /// The replays of each bucket since the graphs were made: what orders a generation's
    /// captures, the most used bucket first ([`Graphs::prepare`]).
    pub(super) uses: HashMap<Bucket, u64>,
    /// The input buffer: page-locked for graphs that serve or rehearse, and made at the first
    /// use over ordinary host memory for graphs that hold no device or capture beside.
    pub(super) buffer: Option<InputBuffer>,
    /// The step prepared for a bucket, until the replay or the eager forward that issues it.
    pub(super) prepared: Option<Prepared>,
    /// The step the next replay or eager forward is, when the worker stated one
    /// ([`Graphs::mark_step`]): its batch's number.
    pub(super) step: Option<u64>,
    /// The step id for aligning local TP ranks in [`Graphs::replay`]; kept independent of
    /// `step` so [`Graphs::bracket_step`] can consume `step` without suppressing replay alignment.
    pub(super) align_step: Option<u64>,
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
    /// What the instantiation of a first share of the graphs took of the device, with the kernel
    /// nodes it covered ([`Graphs::probe`]); `None` before a probe, and for graphs that hold no
    /// device.
    pub(super) probed: Option<Probed>,
}

/// The device bytes the instantiation of some graphs took, both executables of each (the graph's
/// own and its copy for the standing update room), and the kernel nodes those graphs launch: the
/// measured cost of a kernel node's instantiation on the device ([`Graphs::probe`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probed {
    /// The fall of the device's free memory across the instantiations.
    pub bytes: u64,
    /// The kernel nodes of the graphs instantiated.
    pub nodes: u64,
}

impl Probed {
    /// The device bytes the instantiation of graphs of `nodes` kernel nodes takes at the
    /// measured cost per node, both executables of each.
    pub fn projected(&self, nodes: u64) -> u64 {
        if self.nodes == 0 {
            return 0;
        }
        let bytes = u128::from(nodes) * u128::from(self.bytes) / u128::from(self.nodes);
        u64::try_from(bytes).unwrap_or(u64::MAX)
    }
}

/// The step prepared for a bucket ([`Graphs::prepare_inputs`]).
pub(super) enum Prepared {
    /// The bucket's inputs, in this slot of the input buffer, for the graph of the generation
    /// of this number (`None` for an eager forward), with the leading column bytes to copy.
    Inputs(Bucket, usize, Option<u64>, u64),
}

impl Prepared {
    /// The bucket the step is of.
    pub(super) const fn bucket(&self) -> &Bucket {
        match self {
            Self::Inputs(bucket, _, _, _) => bucket,
        }
    }
}

/// Where a generation update stands.
pub(super) enum Update {
    /// One generation serves and no other is held.
    Steady,
    /// `next` is prepared beside the serving generation. `examined` are the buckets the
    /// generation captures again, `pending` those of them whose result the capture thread has
    /// not installed, and `switched` the installed ones that serve from `next` ahead of the
    /// others ([`Graphs::switch_buckets`]). Every other bucket keeps its graph.
    Preparing {
        next: Arc<Generation>,
        examined: BTreeSet<Bucket>,
        pending: BTreeSet<Bucket>,
        switched: BTreeSet<Bucket>,
    },
    /// The prepared generation serves whole, on trial, and `kept` is the one it replaced.
    /// `held` are the buckets it captures again that every rank has not switched yet: each
    /// serves from the kept generation's graph until its own is installed on every rank and
    /// switched ([`Graphs::switch_buckets`]), and `pending` those of them whose capture is still
    /// to be installed here. The trial commits once none is pending, switching the held ones
    /// ([`Graphs::commit`]).
    Trial {
        kept: Arc<Generation>,
        held: BTreeSet<Bucket>,
        pending: BTreeSet<Bucket>,
    },
}

/// What one bucket's forward launches over the runner's region, as a meta forward of it states
/// it ([`Graphs::forward_launches`]): its launch table, the fingerprint of each entry
/// (`ops::fingerprint`) and its input copies. Two forwards of a bucket whose launches are equal
/// capture the same graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launches {
    pub(crate) table: Table,
    pub(crate) prints: Vec<u64>,
    pub(crate) copies: Copies,
}

/// One bucket's captured forward, as a capture made it.
pub struct Graph {
    /// The launches of the forward, with a [`BREAK`] entry at each graph break.
    pub(super) table: Table,
    /// The fingerprint of each entry of `table`, as the capture recorded it over the runner's
    /// region ([`Graphs::capture`]): what a later generation's forward of the bucket, a meta
    /// forward over the same region, is compared with ([`needs_generation_capture`]).
    pub(super) prints: Vec<u64>,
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
    /// Whether the graph is instantiated at its first replay alone, which a start's
    /// instantiation ([`Graphs::instantiate`]) and the standing update room leave out
    /// ([`Graphs::install_at_first_replay`]).
    pub(super) at_first_replay: bool,
}

/// Off-thread plan for retargeting one serving graph to a new kernel-source generation.
///
/// Created on the worker thread without calling CUDA (`ops::clone_templates` clones only template
/// handles), then executed on the background capture thread pool so cloning and patching CUDA
/// graph templates never stalls serving decode steps.
pub(crate) struct RetargetPlan {
    table: Table,
    prints: Vec<u64>,
    copies: Copies,
    outputs: Vec<Tensor>,
    next: Arc<Generation>,
    costs: Costs,
    /// The cloned graph templates, the images they launch and the images the retarget replaces
    /// in them; `None` for a graph that holds no templates.
    templates: Option<Templates>,
    pre_instantiate: bool,
}

impl RetargetPlan {
    /// Clones and retargets the CUDA graph templates, and instantiates the copy when the serving
    /// graph it replaces is instantiated ([`Graphs::plan_retarget`]).
    ///
    /// # Errors
    ///
    /// Returns any CUDA driver error from cloning, retargeting, or instantiating the graph.
    pub(crate) fn build(self) -> Result<(Graph, usize)> {
        let (executable, nodes) = match self.templates {
            Some((recording, kernels, pairs)) => {
                let (retargeted, nodes) = ops::retarget(&*recording, &pairs)?;
                let mut executable = Executable::new(retargeted, kernels);
                if self.pre_instantiate {
                    executable.refresh()?;
                }
                (Some(executable), nodes)
            }
            None => (None, 0),
        };
        let graph = Graph {
            table: self.table,
            prints: self.prints,
            copies: self.copies,
            outputs: self.outputs,
            kernels: self.next,
            executable,
            costs: self.costs,
            at_first_replay: false,
        };
        Ok((graph, nodes))
    }
}

impl Graph {
    /// Instantiates the graph's executable on `device`, off the thread that replays it: a graph
    /// captured beside serving for a bucket that serves is then replayed after the switch with
    /// its launch alone. `bytes` is the device memory the instantiation of the bucket's serving
    /// graph took ([`Costs::bytes`]), which this graph of the same bucket states in its place;
    /// `None` has the instantiation measured ([`Graphs::replay`]). A graph that holds no
    /// executable has nothing to instantiate, and a renewal declared later instantiates it
    /// again at its next replay.
    ///
    /// # Errors
    ///
    /// When the device refuses the instantiation; the graph then stays uninstantiated.
    pub(crate) fn instantiate(
        &mut self,
        device: platform::DeviceId,
        bytes: Option<u64>,
    ) -> Result<()> {
        let Some(executable) = self.executable.as_mut() else {
            return Ok(());
        };
        self.costs.bytes = bytes;
        executable.refresh_costs(device, &mut self.costs)
    }

    /// What the capture of this graph cost.
    pub fn costs(&self) -> Costs {
        self.costs
    }

    /// Builds a [`RetargetPlan`] for generation `next` without invoking CUDA, cloning only metadata
    /// and uninstantiated template handles so the background capture pool can perform
    /// `cuGraphClone` / `cuGraphKernelNodeSetParams` without blocking serving steps.
    fn plan_retarget(
        &self,
        next: &Arc<Generation>,
        replaced: &BTreeMap<compile::Key, compile::Key>,
        pairs: Vec<(Arc<ops::Image>, Arc<ops::Image>)>,
        pre_instantiate: bool,
    ) -> Result<RetargetPlan> {
        let table: Table = self
            .table
            .iter()
            .map(|(operator, entry, path)| {
                let entry = entry
                    .split(' ')
                    .map(|word| {
                        compile::Key::parse(word)
                            .ok()
                            .and_then(|key| replaced.get(&key))
                            .map_or_else(|| word.to_owned(), |key| key.as_str().to_owned())
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                (operator.clone(), entry, path.clone())
            })
            .collect();
        let templates = match &self.executable {
            Some(executable) => {
                let kernels = super::capture::kernels_of(next, &table)?;
                let recording = executable.clone_templates()?;
                Some((recording, kernels, pairs))
            }
            None => None,
        };
        Ok(RetargetPlan {
            table,
            prints: self.prints.clone(),
            copies: self.copies.clone(),
            outputs: self.outputs.clone(),
            next: Arc::clone(next),
            costs: self.costs,
            templates,
            pre_instantiate,
        })
    }
}

/// The modules `graph`, the graph `bucket` serves from, launches that `next` compiles under the
/// keys `replaced` maps them to, each with its image in `next`, the kept one first: what a copy of
/// the graph launches in their place. `None` when the call of such a
/// module may launch the new one otherwise ([`ops::Replacement::Capture`]).
///
/// # Errors
///
/// A module the generations do not hold, or a new module of other parameters than its call's
/// launch packs.
fn retargeted_pairs(
    bucket: &Bucket,
    graph: &Graph,
    next: &Generation,
    replaced: &BTreeMap<compile::Key, compile::Key>,
) -> Result<Option<ImagePairs>> {
    let mut pairs: ImagePairs = Vec::new();
    for (operator, entry, _) in &graph.table {
        if operator.as_ref() == BREAK {
            continue;
        }
        for word in entry.split(' ').skip(2) {
            let Some((key, next_key)) = compile::Key::parse(word)
                .ok()
                .and_then(|key| replaced.get(&key).map(|next_key| (key, next_key)))
            else {
                continue;
            };
            let kept = graph.kernels.module(&key).ok_or_else(|| {
                Error::Invariant(format!("bucket {bucket}'s graph holds no module {key}"))
            })?;
            let image = next.module(next_key).ok_or_else(|| {
                Error::Invariant(format!(
                    "generation {} holds no module {next_key}",
                    next.number()
                ))
            })?;
            match kept.replacement(&image)? {
                ops::Replacement::Function => {
                    if !pairs.iter().any(|(held, _)| Arc::ptr_eq(held, &kept)) {
                        pairs.push((kept, image));
                    }
                }
                ops::Replacement::Capture => return Ok(None),
            }
        }
    }
    Ok(Some(pairs))
}

/// What a generation of other kernel sources does with the graph a bucket serves from
/// ([`Graphs::retargets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retargeted {
    /// The graph launches no module the generation compiles from a changed source: it serves
    /// the generation as it is.
    Kept,
    /// The generation holds the graph's copy whose kernel nodes launch the modules compiled from
    /// the changed sources, this many nodes of it.
    Nodes(usize),
    /// A module of the graph the generation compiles from a changed source launches otherwise
    /// (a native module, other definitions, scratch, cluster or launch modes): the bucket is
    /// captured again under the generation.
    Capture,
}

impl Graphs {
    /// The group of the runner's partitioned forwards: this rank is member `rank` of `ranks`,
    /// and collectives are issued through `group`. The meta contexts take the split alone.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_group`.
    pub(crate) fn set_group(&self, group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Result<()> {
        self.set_axes(vec![ops::Member::new(group, rank, ranks)])
    }

    /// The axes of the runner's forwards partitioned along several: per axis, in the order the
    /// model addresses them by (`nn::collective::along`), its group and this rank's place in it
    /// as [`Graphs::set_group`] takes one. The meta contexts take the places without the groups
    /// ([`ops::Member::split`]): a profile run issues no collective, and reserves the symmetric
    /// buffers of the groups' communicators as the launching context does.
    ///
    /// # Errors
    ///
    /// As `ops::Context::set_axes`.
    pub(crate) fn set_axes(&self, axes: Axes) -> Result<()> {
        let splits: Axes = axes.iter().map(ops::Member::split).collect();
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
    /// and a shadow probe step count nothing.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the counters' memory, or a layer of no expert.
    pub fn set_expert_load(&self, layers: &BTreeMap<String, u32>) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };

        let (counters, load) = Counters::new(layers, &cuda.stream)?;
        self.lend_expert_load(load);
        *cuda.load.borrow_mut() = Some(counters);
        Ok(())
    }

    /// Lends `load` to the forwards of these graphs: those the launching context issues and
    /// captures, and the meta forwards that state a bucket's launches and their fingerprints
    /// ([`Graphs::forward_launches`], the captures of graphs that hold no device). The counters'
    /// addresses are operands of every routed layer's launch, so a meta forward that lent no load
    /// would state launches other than the graphs captured, and a generation would capture again
    /// every bucket on the rank that counts the load, and none on the ranks of its group that
    /// count none. The caller keeps the counters valid for as long as a graph captured under them
    /// replays ([`Graphs::set_expert_load`]).
    pub(crate) fn lend_expert_load(&self, load: ExpertLoad) {
        if let Some(cuda) = &self.device {
            cuda.launching.set_expert_load(Some(load.clone()));
        }
        self.preparing.set_expert_load(Some(load));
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

    /// The places on the axes the profile context holds, with no group: what the meta contexts
    /// of graphs beside these take.
    pub(super) fn splits(&self) -> Result<Axes> {
        Ok(self.profile.members())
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

    /// Installs `graph` as [`Graphs::install`] does, to be instantiated at its first replay: a
    /// start's instantiation of every graph ([`Graphs::instantiate`]) and the standing update
    /// room leave it out. What a runner installs whose buckets a workload replays few of (a media
    /// runner's request shapes, each a graph), so only the shapes served take an executable's
    /// host and device memory, and the first replay of each its instantiation.
    ///
    /// # Errors
    ///
    /// As [`Graphs::install`].
    pub(crate) fn install_at_first_replay(
        &self,
        bucket: &Bucket,
        number: u64,
        mut graph: Graph,
    ) -> Result<()> {
        graph.at_first_replay = true;
        self.install(bucket, number, Some(graph))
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

    /// What generation `next`, of the serving modules byte for byte and other kernel sources,
    /// does with the graph `bucket` serves from ([`Retargeted`]), where `replaced` maps the keys
    /// of the serving modules compiled from a changed source to the keys `next` compiles them
    /// under ([`ops::Generation::replaced`]): a graph that launches none of them serves `next` as
    /// it is, one that launches them as their calls launch the new modules is copied
    /// ([`Graphs::retargets`]), and one that launches any otherwise ([`ops::Replacement::Capture`])
    /// is captured again. Nothing is changed.
    ///
    /// # Errors
    ///
    /// A module the generations do not hold, or a module compiled from a changed source that
    /// takes other parameters than the call's launch packs: the update is refused while it
    /// prepares, the serving graphs untouched.
    pub(crate) fn retargets(
        &self,
        bucket: &Bucket,
        next: &Generation,
        replaced: &BTreeMap<compile::Key, compile::Key>,
    ) -> Result<Retargeted> {
        let state = self.state.borrow();
        let Some((_, graph)) = state.served(bucket) else {
            return Ok(Retargeted::Kept);
        };
        Ok(match retargeted_pairs(bucket, graph, next, replaced)? {
            None => Retargeted::Capture,
            Some(pairs) if pairs.is_empty() => Retargeted::Kept,
            Some(_) => Retargeted::Nodes(0),
        })
    }

    /// Creates an off-thread [`RetargetPlan`] for `bucket` under generation `number` without
    /// calling CUDA on the worker serving thread. The resulting graph is later installed through
    /// [`Graphs::install`] once the background capture pool finishes cloning and patching its
    /// templates.
    ///
    /// # Errors
    ///
    /// When `number` is not being prepared, `bucket` has no retargetable serving graph, or a
    /// module image is missing.
    pub(crate) fn plan_retarget(
        &self,
        number: u64,
        bucket: &Bucket,
        replaced: &BTreeMap<compile::Key, compile::Key>,
    ) -> Result<RetargetPlan> {
        let state = self.state.borrow();
        let next = match &state.update {
            Update::Preparing { next, .. } if next.number() == number => Arc::clone(next),
            _ => {
                return Err(Error::Invariant(format!(
                    "generation {number} is not being prepared: generation {} serves",
                    state.serving.number()
                )));
            }
        };
        let Some((_, graph)) = state.served(bucket) else {
            return Err(Error::Invariant(format!(
                "bucket {bucket} has no serving graph to retarget for generation {number}"
            )));
        };
        let pairs = match retargeted_pairs(bucket, graph, &next, replaced)? {
            Some(pairs) if !pairs.is_empty() => pairs,
            _ => {
                return Err(Error::Invariant(format!(
                    "bucket {bucket} is not retargetable for generation {number}"
                )));
            }
        };
        // A copy of a graph whose serving executable is instantiated is instantiated beside
        // serving, as a graph captured again for its bucket is (`worker::capture`): every
        // bucket the warm-up instantiated, whether a workload replayed it yet or not, so no
        // first replay after the switch takes a `cuGraphInstantiate` on the serving thread. Its
        // device memory lies in the rank's standing update room, which holds a second executable
        // of every such graph (`Graphs::instantiate`).
        let pre_instantiate = !graph.at_first_replay
            && graph
                .executable
                .as_ref()
                .is_some_and(|executable| executable.renewed().is_some());
        graph.plan_retarget(&next, replaced, pairs, pre_instantiate)
    }

    /// Begins preparing `next` beside the serving generation when the generation captures the
    /// runner's graphs for another shape of it (`Runner::reshape`): no bucket of these graphs is
    /// examined, since the shape's graphs are captured for graphs of their own
    /// ([`Graphs::over`]). The preparation ends with [`Graphs::rollback`] of `next`, at the switch
    /// to the shape as when the generation is given back. Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// As [`Graphs::prepare`].
    pub fn prepare_shape(&self, next: Arc<Generation>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        check_steady_for_next(&state, &next)?;

        state.update = Update::Preparing {
            next,
            examined: BTreeSet::new(),
            pending: BTreeSet::new(),
            switched: BTreeSet::new(),
        };
        Ok(())
    }

    /// The buckets of the generation being prepared, or on trial, whose result is not installed
    /// yet, in ascending order; empty when every one is, or no generation is in flight.
    pub(crate) fn pending(&self) -> Vec<Bucket> {
        match &self.state.borrow().update {
            Update::Preparing { pending, .. } | Update::Trial { pending, .. } => {
                pending.iter().cloned().collect()
            }
            Update::Steady => Vec::new(),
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
    /// On trial, the buckets of `buckets` the kept generation still serves switch to the
    /// generation on trial the same way, which serves them from then on.
    pub fn switch_buckets(&self, number: u64, buckets: &[Bucket]) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let serving = state.serving.number();
        let graphed: BTreeSet<Bucket> = state
            .graphs
            .keys()
            .map(|(bucket, _)| bucket.clone())
            .collect();

        let (pending, switched): (&BTreeSet<Bucket>, &mut BTreeSet<Bucket>) =
            match &mut state.update {
                Update::Preparing {
                    next,
                    pending,
                    switched,
                    ..
                } if next.number() == number => (pending, switched),
                Update::Trial { held, pending, .. } if serving == number => {
                    for bucket in buckets.iter().filter(|bucket| held.contains(bucket)) {
                        if pending.contains(bucket) {
                            return Err(Error::Invariant(format!(
                                "bucket {bucket} switches to generation {number} before its \
                             capture was installed"
                            )));
                        }
                    }
                    for bucket in buckets {
                        held.remove(bucket);
                    }
                    return Ok(());
                }
                _ => {
                    return Err(Error::Invariant(format!(
                        "generation {number} is neither being prepared nor on trial: generation \
                     {serving} serves"
                    )));
                }
            };

        for bucket in buckets.iter().filter(|bucket| graphed.contains(bucket)) {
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
    /// it keeps the graph of and every bucket switched ahead replays that graph, eager forwards
    /// launch its kernels, and it serves on trial, the generation it replaces kept. A bucket it
    /// captures again that has not switched ahead is held: the kept generation's graph serves it
    /// until its capture is installed on every rank and it switches ([`Graphs::switch_buckets`]),
    /// its capture going on meanwhile.
    ///
    /// # Errors
    ///
    /// When `number` is not the prepared generation.
    pub fn switch(&self, number: u64) -> Result<()> {
        let mut state = self.state.borrow_mut();

        let (next, held, pending) = match &mut state.update {
            Update::Preparing {
                next,
                examined,
                pending,
                switched,
            } if next.number() == number => {
                let held: BTreeSet<Bucket> = examined.difference(switched).cloned().collect();
                (Arc::clone(next), held, std::mem::take(pending))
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
        state.update = Update::Trial {
            kept,
            held,
            pending,
        };
        Ok(())
    }

    /// Commits the trial of generation `number`: every bucket the generation still held switches
    /// to its graph, and the kept generation is released, with every graph a newer one replaced
    /// and the kernels only they held, once the device has passed the last batch that replayed
    /// one.
    ///
    /// The released graphs and buffers go to the process's reclaimer (`platform::reclaim`), and
    /// the commit does not wait for it: the reclaimer serves every device of the process, and a
    /// release on another rank's device may synchronize that device (`cuMemFree`), whose next
    /// batch's collectives wait for this rank's. The process flushes the
    /// releases and trims the devices' graph memory at a boundary where no rank has a
    /// collective in flight (`generation::reclaim_at_boundary`).
    ///
    /// # Errors
    ///
    /// When `number` is not serving on trial, or the device cannot be waited for.
    pub fn commit(&self, number: u64) -> Result<()> {
        {
            let state = self.state.borrow();
            let Update::Trial { pending, .. } = &state.update else {
                return Err(Error::Invariant(format!(
                    "generation {number} is not on trial: generation {} serves",
                    state.serving.number()
                )));
            };
            if state.serving.number() != number {
                return Err(Error::Invariant(format!(
                    "generation {number} is not on trial: generation {} serves",
                    state.serving.number()
                )));
            }
            // A bucket the generation holds switches here, which every rank does between the
            // same two batches: its capture is installed, so the kept graph has a successor.
            if let Some(bucket) = pending.first() {
                return Err(Error::Invariant(format!(
                    "generation {number} commits while bucket {bucket}'s capture is still to be \
                     installed"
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
        // Keep `state.profiles` synchronized with every graph committed by this generation so
        // `Graphs::keys()` and subsequent kernel-source updates (including reverts) resolve
        // replaced module keys against the active serving graphs rather than startup profiles.
        let committed_tables: Vec<(Bucket, Table)> = state
            .graphs
            .iter()
            .filter(|((_, generation), _)| *generation == number)
            .map(|((bucket, _), graph)| (bucket.clone(), graph.table.clone()))
            .collect();
        for (bucket, table) in committed_tables {
            state.profiles.insert(bucket, table);
        }

        // The last reference to the kept generation's kernels that no graph holds drops here.
        state.update = Update::Steady;
        drop(state);
        Ok(())
    }

    /// Rolls generation `number` back. Being prepared, its buckets switched ahead serve their
    /// kept graphs again from the next batch on and its graphs are released; on trial, the kept
    /// generation serves again from the next batch on and the rolled-back generation's graphs
    /// are released. A graph is released once the device has passed the last batch that
    /// replayed it, through the process's reclaimer, which the rollback does not wait for (as
    /// [`Graphs::commit`]).
    ///
    /// # Errors
    ///
    /// When `number` is neither on trial nor being prepared, or the device cannot be waited
    /// for.
    pub fn rollback(&self, number: u64) -> Result<()> {
        check_rollback_target(&self.state.borrow(), number)?;
        self.settle()?;

        let mut state = self.state.borrow_mut();
        if let Update::Trial { kept, .. } = std::mem::replace(&mut state.update, Update::Steady) {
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
        Ok(())
    }

    /// The device bytes a generation that captures `buckets` again (every bucket when `None`)
    /// takes beside the serving graphs until its commit: the instantiations of their serving
    /// graphs, each captured again for it and instantiated beside serving. Each graph's figure is
    /// what its instantiation measured ([`Costs::bytes`]). The rehearsals' memory is not counted:
    /// it is held from the worker's start ([`Graphs::rehearsal`]). With `None`, the graphs part
    /// of the standing update room a rank reserves once its graphs are instantiated
    /// (`WeightBinding::reserve_serving`).
    pub(crate) fn update_bytes(&self, buckets: Option<&BTreeSet<Bucket>>) -> u64 {
        let state = self.state.borrow();
        let serving = state.serving.number();

        state
            .graphs
            .iter()
            .filter(|((bucket, generation), _)| {
                let served = served(&state.graphs, serving, bucket).map(|(newest, _)| newest);
                served == Some(*generation)
                    && buckets.is_none_or(|buckets| buckets.contains(bucket))
            })
            .map(|(_, graph)| graph.costs.bytes.unwrap_or(0))
            .sum()
    }

    /// The device bytes the instantiations of the graphs that launch a module of a key of
    /// `replaced` take, each at what its serving graph's measured ([`Costs::bytes`]): what a
    /// generation of other kernel sources takes beside the serving graphs when it copies each of
    /// them ([`Graphs::retarget_bytes`]), known before its modules are compiled.
    pub(crate) fn named_bytes(&self, replaced: &BTreeMap<compile::Key, compile::Key>) -> u64 {
        let state = self.state.borrow();
        let serving = state.serving.number();
        state
            .graphs
            .iter()
            .filter(|((bucket, generation), _)| {
                served(&state.graphs, serving, bucket).map(|(newest, _)| newest)
                    == Some(*generation)
            })
            .filter(|(_, graph)| {
                graph.table.iter().any(|(_, entry, _)| {
                    entry.split(' ').skip(2).any(|word| {
                        compile::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key))
                    })
                })
            })
            .map(|(_, graph)| graph.costs.bytes.unwrap_or(0))
            .sum()
    }

    /// The device bytes generation `next`, of the serving modules and other kernel sources,
    /// takes beside the serving graphs until its commit ([`Graphs::retargets`]): the
    /// instantiation of each graph it copies or captures again, each at what its serving
    /// graph's measured ([`Costs::bytes`]), as [`Graphs::update_bytes`] counts them. The buckets
    /// it captures again rehearse in the runner's rehearsal region, which is held from the
    /// worker's start and so is not counted.
    ///
    /// # Errors
    ///
    /// As [`Graphs::retargets`].
    pub(crate) fn retarget_bytes(
        &self,
        next: &Generation,
        replaced: &BTreeMap<compile::Key, compile::Key>,
    ) -> Result<u64> {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let mut graphs = 0;
        for ((bucket, generation), graph) in &state.graphs {
            let served = served(&state.graphs, serving, bucket).map(|(newest, _)| newest);
            if served != Some(*generation) {
                continue;
            }
            // A graph whose kernels the generation leaves as they are is kept, not copied; every
            // other one is copied or captured again beside the serving one.
            match retargeted_pairs(bucket, graph, next, replaced)? {
                Some(pairs) if pairs.is_empty() => {}
                _ => graphs += graph.costs.bytes.unwrap_or(0),
            }
        }
        Ok(graphs)
    }

    /// The device bytes one graph of these graphs' instantiations takes, at the mean of the
    /// serving graphs' whose instantiation was measured (`Costs::bytes`): what a generation that
    /// captures the buckets of another shape of the runner counts for each of them beside the
    /// serving graphs until it commits. Zero for graphs that hold no device, no graph or none
    /// measured yet.
    pub(crate) fn graph_bytes(&self) -> u64 {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let (mut bytes, mut graphs) = (0_u64, 0_u64);
        for ((bucket, generation), graph) in &state.graphs {
            let served = served(&state.graphs, serving, bucket).map(|(newest, _)| newest);
            // A graph whose bytes no instantiation measured yet states none to average.
            if served == Some(*generation)
                && let Some(measured) = graph.costs.bytes
            {
                bytes += measured;
                graphs += 1;
            }
        }
        bytes.checked_div(graphs).unwrap_or(0)
    }

    /// The launches of every captured bucket's graph the serving generation serves from
    /// ([`Graphs::served_launches`]), with the replays of the bucket since the graphs were made:
    /// what a generation's forward of each bucket is compared with before it is captured again.
    pub(crate) fn held(&self) -> Vec<(Bucket, Launches, u64)> {
        let buckets: BTreeSet<Bucket> = self
            .state
            .borrow()
            .graphs
            .keys()
            .map(|(bucket, _)| bucket.clone())
            .collect();

        buckets
            .into_iter()
            .filter_map(|bucket| {
                let launches = self.served_launches(&bucket)?;
                let uses = self.state.borrow().uses.get(&bucket).copied().unwrap_or(0);
                Some((bucket, launches, uses))
            })
            .collect()
    }

    /// The serving generation's resident set: every bucket whose serving graph is instantiated,
    /// each with the device bytes its instantiation took ([`Costs::bytes`]), which a graph
    /// captured again for it states in its place. Every graph is instantiated by the end of the
    /// warm-up ([`Graphs::instantiate`]), and a generation's graphs of these buckets are
    /// instantiated beside serving, so the set is every bucket the runner serves a graph of.
    pub(crate) fn resident(&self) -> Vec<(Bucket, u64)> {
        let state = self.state.borrow();
        let mut buckets: Vec<(Bucket, u64)> = state
            .graphs
            .keys()
            .filter_map(|(bucket, _)| {
                let (_, graph) = state.served(bucket)?;
                Some((bucket.clone(), graph.costs.bytes?))
            })
            .collect();
        buckets.sort_by(|a, b| a.0.cmp(&b.0));
        buckets.dedup_by(|a, b| a.0 == b.0);
        buckets
    }

    /// Instantiates graphs not yet instantiated, spread evenly over their sizes ([`spread`]),
    /// both executables of each (the graph's own and the copy [`Graphs::instantiate`] makes for
    /// the standing update room), until the device's free memory fell by at least
    /// [`PROBE_BYTES`] or none is left, and
    /// keeps what that took with the kernel nodes it covered ([`Probed`]): the measured cost of
    /// a kernel node's instantiation on this device, for this model and these kernels, from which
    /// the warm-up projects what the rest of its instantiation takes
    /// ([`Graphs::instantiation_ahead`]) before the start makes room for it. A second probe
    /// returns the first's figure. `None` for graphs that hold no device.
    ///
    /// # Errors
    ///
    /// When the driver refuses an instantiation or the device's memory cannot be read.
    pub fn probe(&self) -> Result<Option<Probed>> {
        let Some(cuda) = &self.device else {
            return Ok(None);
        };
        let device = cuda.stream.device();

        let mut state = self.state.borrow_mut();
        if let Some(probed) = state.probed {
            return Ok(Some(probed));
        }
        let mut pending: Vec<&mut Graph> = state
            .graphs
            .values_mut()
            .filter(|graph| !graph.at_first_replay)
            .filter(|graph| {
                graph
                    .executable
                    .as_ref()
                    .is_some_and(|executable| executable.renewed().is_none())
            })
            .collect();
        // A cross-section of the graphs, spread evenly over their sizes: what a graph's
        // instantiation takes a kernel node differs between graphs of different sizes, and the
        // probe stands for all of them.
        pending.sort_by_key(|graph| {
            graph
                .executable
                .as_ref()
                .map_or(0, Executable::kernel_nodes)
        });
        let order = spread(pending.len());
        let mut pending: Vec<Option<&mut Graph>> = pending.into_iter().map(Some).collect();

        let began = device.memory_info()?.free;
        let mut nodes = 0_u64;
        // The copies are held until the figure is read, as `instantiate` holds its own; the
        // driver keeps their memory once they are destroyed, for the instantiations after them.
        let mut copies = Vec::new();
        for index in order {
            let Some(graph) = pending[index].take() else {
                continue;
            };
            let Some(executable) = graph.executable.as_mut() else {
                continue;
            };
            executable.refresh_costs(device, &mut graph.costs)?;
            let mut copy = executable.clone_templates()?;
            copy.instantiate()?;
            copies.push(copy);
            nodes = nodes.saturating_add(executable.kernel_nodes());
            if began.saturating_sub(device.memory_info()?.free) >= PROBE_BYTES {
                break;
            }
        }
        let bytes = began.saturating_sub(device.memory_info()?.free);
        drop(copies);

        let probed = Probed { bytes, nodes };
        state.probed = Some(probed);
        Ok(Some(probed))
    }

    /// The device bytes the instantiation of every graph not yet instantiated takes, both
    /// executables of each, at the cost per kernel node the probe measured
    /// ([`Graphs::probe`]): what the rest of the warm-up's instantiation adds to the process.
    /// Zero before a probe, once every graph is instantiated, and for graphs that hold no device.
    pub fn instantiation_ahead(&self) -> u64 {
        let state = self.state.borrow();
        let Some(probed) = state.probed else {
            return 0;
        };
        let nodes = state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .filter(|executable| executable.renewed().is_none())
            .map(Executable::kernel_nodes)
            .sum();
        probed.projected(nodes)
    }

    /// The graphs the warm-up has yet to instantiate, and the kernel nodes they launch: what a
    /// start that cannot make room for them names.
    pub fn instantiation_left(&self) -> (usize, u64) {
        let state = self.state.borrow();
        state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .filter(|executable| executable.renewed().is_none())
            .fold((0, 0), |(graphs, nodes), executable| {
                (graphs + 1, nodes + executable.kernel_nodes())
            })
    }

    /// What the probe of these graphs' instantiation measured ([`Graphs::probe`]); `None` before
    /// it, and for graphs that hold no device.
    pub fn probed(&self) -> Option<Probed> {
        self.state.borrow().probed
    }

    /// Instantiates every graph these graphs hold that is not instantiated, each measuring the
    /// device bytes its instantiation takes ([`Costs::bytes`]): what a worker does at the end of
    /// its warm-up, before it serves (`Worker::instantiate`). No replay then instantiates a
    /// graph on the serving thread, and the bytes of every serving graph are known when the rank
    /// reserves its standing update room. A graph's executable costs about three times its
    /// template's host memory (6.2 against 1.9 KiB a kernel node on GB200), for every bucket
    /// whether a workload replays it or not. Graphs that hold no device instantiate nothing.
    ///
    /// # Errors
    ///
    /// When the driver refuses an instantiation or the device's memory cannot be read.
    pub fn instantiate(&self) -> Result<()> {
        let Some(cuda) = &self.device else {
            return Ok(());
        };
        let device = cuda.stream.device();

        let mut state = self.state.borrow_mut();
        // A graph installed to be instantiated at its first replay is left to it.
        for graph in state
            .graphs
            .values_mut()
            .filter(|graph| !graph.at_first_replay)
        {
            if let Some(executable) = graph.executable.as_mut() {
                executable.refresh_costs(device, &mut graph.costs)?;
            }
        }

        // A second executable of every graph, held together and then destroyed: the driver
        // keeps the memory of a destroyed executable for its next instantiations, so the
        // graphs a generation instantiates beside serving take memory the driver holds already
        // rather than allocating it while the serving thread issues, which held the serving
        // thread's driver calls for 75 to 1,160 ms in a process's first preparation. The memory
        // is the standing update room's graphs part, which the measurement of the process then
        // counts (`process::binding::Rank::update_reserve`).
        let copies = state
            .graphs
            .values()
            .filter(|graph| !graph.at_first_replay)
            .filter_map(|graph| graph.executable.as_ref())
            .map(|executable| {
                let mut copy = executable.clone_templates()?;
                copy.instantiate()?;
                Ok(copy)
            })
            .collect::<Result<Vec<_>>>()?;
        drop(copies);
        Ok(())
    }

    /// The launches of the graph the serving generation serves `bucket` from ([`Launches`]):
    /// its launch table, each entry's fingerprint and its input copies; `None` for a bucket with
    /// no graph.
    pub fn served_launches(&self, bucket: &Bucket) -> Option<Launches> {
        let state = self.state.borrow();
        let (_, graph) = state.served(bucket)?;
        Some(Launches {
            table: graph.table.clone(),
            prints: graph.prints.clone(),
            copies: graph.copies.clone(),
        })
    }

    /// The bytes of host values one slot of the runner's input buffer holds: what a forward of
    /// another generation's model may copy per replay before the runner reshapes. Zero for
    /// graphs that hold no page-locked buffer.
    pub(crate) fn values_bytes(&self) -> u64 {
        self.state
            .borrow()
            .buffer
            .as_ref()
            .map_or(0, InputBuffer::values_bytes)
    }

    /// The generation the next step of `bucket` computes at, under the stamp of the batch being
    /// prepared ([`Graphs::stamp`]): the generation whose model writes its host values before
    /// its replay (`update::State::computes_at`).
    pub(crate) fn computes_at(&self, bucket: &Bucket) -> u64 {
        let state = self.state.borrow();
        state.computes_at(bucket, state.stamp)
    }

    /// The kernels the profiled buckets launch, as `(operator, key)`: what the engine resolves
    /// for a generation these graphs serve.
    pub fn keys(&self) -> BTreeSet<(Cow<'static, str>, String)> {
        let state = self.state.borrow();

        state
            .profiles
            .values()
            .flatten()
            .filter(|(operator, _, _)| operator.as_ref() != BREAK)
            .map(|(operator, key, _)| (operator.clone(), key.clone()))
            .collect()
    }

    /// Distinct `(dtype, merged_rank)` layouts written during the profile runs of these graphs.
    pub fn written_layouts(&self) -> std::collections::HashSet<(DType, usize)> {
        self.state.borrow().written_layouts.clone()
    }

    /// The bytes of device memory a runner of the profiled buckets needs for its region: its
    /// input tensors, and the furthest byte any profiled forward allocated.
    pub fn peak(&self) -> u64 {
        let (adopted, _) = self.state.borrow().adopted;

        // One alignment unit covers a region whose first address is not aligned.
        ALIGNMENT + self.inputs.next_multiple_of(ALIGNMENT) + self.profile.peak().max(adopted)
    }

    /// The bytes of the shadow region a per-operator comparison of the profiled buckets needs
    /// ([`Graphs::run_shadow_diagnostic`]): the most one launch of any profiled forward carves
    /// from it, its outputs and the operands it writes in place (`ops::call`). The comparison
    /// compares each call as soon as both kernels ran it, so the region holds one call's shadow
    /// outputs at a time.
    pub fn shadow_peak(&self) -> u64 {
        self.state
            .borrow()
            .shadows
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    /// The bytes of the values area of one slot of the input buffer: what the host values of
    /// any profiled forward take there, each copy at the most its alignment adds to it
    /// ([`input_bound`]). A forward of no more copies and no more bytes than a profiled one
    /// fits whatever its sizes, which is what bounds an eager forward over shapes no profile
    /// ran: its runner profiles a forward that dominates it in both.
    pub fn input_peak(&self) -> u64 {
        let state = self.state.borrow();
        let bound = state.inputs.values().copied().max().unwrap_or(0);
        let held = state.buffer.as_ref().map_or(0, InputBuffer::values_bytes);
        let (_, adopted) = state.adopted;

        bound.max(held).max(self.profile.input_peak()).max(adopted)
    }

    /// The launch table of `bucket`: its serving graph's when it is captured, otherwise its
    /// profile run's; `None` for a bucket neither captured nor profiled.
    pub fn launch_table(
        &self,
        bucket: &Bucket,
    ) -> Option<Vec<(Cow<'static, str>, String, String)>> {
        let state = self.state.borrow();

        match state.served(bucket) {
            Some((_, graph)) => Some(graph.table.clone()),
            None => state.profiles.get(bucket).cloned(),
        }
    }

    /// The input copies of `bucket`'s serving graph, as
    /// `(offset in the slot's values, device address, bytes)`; `None` for an uncaptured bucket.
    pub fn input_copies(&self, bucket: &Bucket) -> Option<Copies> {
        let state = self.state.borrow();
        state.served(bucket).map(|(_, graph)| graph.copies.clone())
    }

    // ---- Replay ----

    /// The smallest captured bucket the serving generation serves from that `holds` a batch.
    ///
    /// `None` is the caller's error once warm-up has captured the runner's buckets: a batch no
    /// bucket holds is not served from another graph.
    pub fn select(&self, holds: impl Fn(&Bucket) -> bool) -> Option<Bucket> {
        let state = self.state.borrow();
        let serving = state.serving.number();

        state
            .graphs
            .keys()
            .filter(|(bucket, generation)| *generation <= serving && holds(bucket))
            .map(|(bucket, _)| bucket.clone())
            .min()
    }

    /// The captured buckets the serving generation serves from, in ascending order.
    pub(crate) fn buckets(&self) -> Vec<Bucket> {
        let state = self.state.borrow();
        let serving = state.serving.number();

        let buckets: BTreeSet<Bucket> = state
            .graphs
            .keys()
            .filter(|(_, generation)| *generation <= serving)
            .map(|(bucket, _)| bucket.clone())
            .collect();
        buckets.into_iter().collect()
    }

    /// Issues the step [`Graphs::prepare_inputs`] prepared for `bucket`: the batched copy of
    /// the slot's bytes to the input tensors and to the destinations of the graph's input
    /// copies, then the graph's launch. Returns the graph's output tensors, which hold the
    /// step's results once the stream has passed the launch ([`Graphs::wait`]) and until the
    /// next forward on these graphs.
    ///
    /// # Errors
    ///
    /// When no inputs are prepared for `bucket`, the bucket has no graph, these graphs hold no
    /// device, or the driver refuses the copies or the launch.
    pub fn replay(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let cuda = self.cuda()?;
        let (slot, generation, copy_bytes) = self.take_prepared(bucket)?;
        let generation = generation.ok_or_else(|| {
            Error::Invariant(format!("bucket {bucket} has no captured graph to replay"))
        })?;

        let mut state = self.state.borrow_mut();
        let State {
            graphs,
            buffer,
            step,
            align_step,
            launches,
            replays,
            uses,
            pending,
            ..
        } = &mut *state;
        let graph = graphs
            .get_mut(&(bucket.clone(), generation))
            .ok_or_else(|| {
                Error::Invariant(format!(
                    "bucket {bucket} has no graph of generation {generation} to replay"
                ))
            })?;
        let (Some(executable), Some(buffer)) = (graph.executable.as_mut(), buffer.as_mut()) else {
            return Err(Error::State("the graph holds no executable to replay"));
        };
        // A graph is instantiated at its first replay, and an executable the process declared
        // stale since its instantiation (a remapping of the storage it addresses, a change of
        // how CUPTI traces graphs) again before this launch, and no other bucket's with it. The
        // first instantiation states the costs: its host time, and the device memory a graph
        // takes beside its region, what two generations' graphs of a bucket hold together until
        // the commit.
        executable.refresh_costs(cuda.stream.device(), &mut graph.costs)?;

        // The copies and the launch return their leases behind one point, after the launch.
        let mut held = self.launch_leases(cuda);
        held.join(buffer.issue(
            slot,
            &cuda.stream,
            self.inputs_at().as_ref(),
            copy_bytes,
            &graph.copies,
        )?)?;
        buffer.release(slot, &cuda.stream)?;

        // Align all local ranks of a TP group right before `cuGraphLaunch` so Layer-0
        // collectives never absorb host scheduling or input-copy stagger.
        if let Some(align) = align_step.take()
            && let Some(barrier) = self.launch_barrier.borrow().as_ref()
        {
            barrier.wait(align);
        }

        // The backend launches the recording on the stream of the context installed here.
        let step = step.take();
        let backend = backend(&cuda.stream)?;
        let _guard = cuda.launching.enter();
        if let Some(step_id) = step {
            cuda.launching.sync_step(step_id);
        }
        let launched = bracket(&cuda.stream, step, || executable.launch(&*backend));
        drop(held);
        launched??;
        cuda.traced_forward()?;
        cuda.done.record(&cuda.stream)?;
        *launches += executable.kernel_nodes();
        *replays += 1;
        *uses.entry(bucket.clone()).or_default() += 1;
        *pending
            .entry((bucket.clone(), Some(generation)))
            .or_default() += 1;

        Ok(graph.outputs.clone())
    }

    /// The kernels the serving forwards of these graphs launched since they were made: every
    /// kernel node of each replayed graph and every launch of each eager forward. Rehearsals and
    /// captures are not serving forwards; graphs that hold no device launch none.
    pub(crate) fn launches(&self) -> u64 {
        self.state.borrow().launches
    }

    /// The operator launches of the serving forwards since the last take, by operator and
    /// descriptor key: each entry of a replayed graph's launch table, and of the profile run's
    /// table of a forward run eagerly.
    pub fn take_kernels(&self) -> BTreeMap<KernelLaunch, u64> {
        let mut state = self.state.borrow_mut();
        state.settle();
        std::mem::take(&mut state.kernels)
    }

    /// The serving forwards of these graphs since they were made, by how they ran: the graphs
    /// [`Graphs::replay`] launched, then the forwards [`Graphs::eager`] ran to the end.
    /// Rehearsals and captures are not serving forwards; graphs that hold no device run none.
    pub(crate) fn forwards(&self) -> (u64, u64) {
        let state = self.state.borrow();
        (state.replays, state.eager)
    }

    // ---- Capture: the capture thread's graphs ----

    /// Begins preparing `next` beside the serving generation over `buckets`, the buckets it
    /// examines, and returns them in the order the capture thread takes them: those the serving
    /// generation serves no graph of first (a bucket another runner policy captures, which no
    /// kept graph serves until it switches), then the most replayed, and otherwise in the order
    /// given. The capture thread examines and, where it needs, captures each, and the worker
    /// installs the results ([`Graphs::install`]); every other bucket keeps its graph, as one a
    /// generation examined and found unchanged does. Beginning runs no forward.
    ///
    /// # Errors
    ///
    /// When an update is already in flight, or `next` is the serving generation's number.
    pub fn prepare(&self, buckets: Vec<Bucket>, next: Arc<Generation>) -> Result<Vec<Bucket>> {
        let mut state = self.state.borrow_mut();
        check_steady_for_next(&state, &next)?;

        let mut order = buckets;
        // A stable sort keeps the given order among buckets of as many replays.
        order.sort_by_key(|bucket| {
            let served = state.served(bucket).is_some();
            let uses = state.uses.get(bucket).copied().unwrap_or(0);
            (served, std::cmp::Reverse(uses))
        });

        begin_preparing(&mut state, next, &order);
        Ok(order)
    }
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

/// Whether `next` launches the call under `key` with another kernel than `serving`.
fn kernel_changed(key: &str, serving: &Generation, next: &Generation) -> bool {
    let (held, new) = (serving.images(key), next.images(key));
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
        .filter(|(_, (_, key, _))| kernel_changed(key, serving, next))
        .map(|(index, _)| index)
        .collect()
}

/// Whether a bucket whose forward under `next` launches `profiled` needs a fresh capture beside
/// `serving` and `held`, the launches of the graph it serves from: it has no graph, its launches
/// are not the held graph's (another table, another fingerprint of an entry, other input
/// copies), a launch's kernel is another image in `next`, or `next` places other probe points.
/// A bucket none of these holds for captures the graph it holds.
pub(super) fn needs_generation_capture(
    profiled: &Launches,
    held: Option<&Launches>,
    serving: Option<&Generation>,
    next: &Generation,
) -> bool {
    let probes_moved = |serving: &Generation| {
        crate::profiling::markers::Markers::installed()
            .is_some_and(|markers| markers.moved(serving.number(), next.number()))
    };
    match (held, serving) {
        (Some(held), Some(serving)) => {
            held != profiled
                || !changed_launches(&profiled.table, serving, next).is_empty()
                || probes_moved(serving)
        }
        _ => true,
    }
}

/// The native kernels `profiled`, a bucket's launch table for `bucket`, launches under `next`
/// whose first use for that bucket's shape on the device has not run (`used` holds the ones that
/// ran, [`super::FirstUses`]), each once, in launch order: what a rehearsal of the bucket runs
/// first, before it is captured. A cubin has no first use a capture cannot record.
pub(super) fn first_uses(
    profiled: &Table,
    next: &Generation,
    used: &super::FirstUses,
) -> Vec<Arc<ops::Image>> {
    let mut first: Vec<Arc<ops::Image>> = Vec::new();
    for (_, key, _) in profiled {
        for kernel in next.images(key) {
            let address = Arc::as_ptr(&kernel) as usize;
            let ran = used
                .get(&address)
                .is_some_and(|used| used.strong_count() > 0);
            if !kernel.is_cubin() && !ran && !first.iter().any(|held| Arc::ptr_eq(held, &kernel)) {
                first.push(kernel);
            }
        }
    }
    first
}

/// Checks that the host-to-device copies `prepared`, which the meta forward before a replay of
/// `bucket` made as it wrote the step's host values, are `copies`, those the bucket's capture
/// recorded: the replay then issues the values where the graph reads them. A forward whose host
/// values do not follow from the bucket alone fails its replay here.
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

/// The buckets of a generation's preparation that its order `buckets` examines: they are
/// pending until installed.
pub(super) fn begin_preparing(state: &mut State, next: Arc<Generation>, buckets: &[Bucket]) {
    let examined: BTreeSet<Bucket> = buckets.iter().cloned().collect();
    state.update = Update::Preparing {
        next,
        pending: examined.clone(),
        examined,
        switched: BTreeSet::new(),
    };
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
        // A bucket the generation on trial still captures is installed beside the kept graph
        // that serves it until it switches.
        Update::Trial { pending, .. } if serving == number => {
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
            written_layouts: std::collections::HashSet::new(),
            shadows: HashMap::new(),
            inputs: HashMap::new(),
            peaks: HashMap::new(),
            adopted: (0, 0),
            graphs: HashMap::new(),
            uses: HashMap::new(),
            buffer,
            prepared: None,
            step: None,
            align_step: None,
            launches: 0,
            replays: 0,
            eager: 0,
            pending: HashMap::new(),
            kernels: BTreeMap::new(),
            probed: None,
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
        served(&self.graphs, self.computes_at(bucket, stamp), bucket)
    }

    /// The generation a step of `bucket` stamped with kernel generation `stamp` computes at: the
    /// one the bucket serves from (the one being prepared when the bucket switched to it ahead of
    /// the others, the kept one while the generation on trial holds the bucket, otherwise the one
    /// that serves), at most the stamp. Its graph is the newest at or below it ([`served`]), and
    /// its forward is the model of that generation's ([`Graphs::computes_at`]).
    pub(super) fn computes_at(&self, bucket: &Bucket, stamp: Option<u64>) -> u64 {
        let mut top = self.serving.number();
        match &self.update {
            Update::Preparing { next, switched, .. } if switched.contains(bucket) => {
                top = next.number();
            }
            Update::Trial { kept, held, .. } if held.contains(bucket) => {
                top = kept.number();
            }
            _ => {}
        }
        if let Some(stamp) = stamp {
            top = top.min(stamp);
        }
        top
    }
}

/// Splits `region`, a runner's region, into the lease of its input tensors' block, from its
/// first aligned address, and the lease of the allocator's region, which follows it.
///
/// # Errors
///
/// When the region cannot hold `inputs` bytes of input tensors.
pub(super) fn split_region(region: &Lease, inputs: u64) -> Result<(Lease, Lease)> {
    let start = region.address();
    let base = start.next_multiple_of(ALIGNMENT);
    let block = inputs.next_multiple_of(ALIGNMENT);
    let taken = (base - start) + block;
    let rest = region.bytes().checked_sub(taken).ok_or_else(|| {
        Error::Invalid(format!(
            "a region of {} bytes cannot hold {inputs} bytes of input tensors",
            region.bytes()
        ))
    })?;

    Ok((
        region.narrow(base, block)?,
        region.narrow(start + taken, rest)?,
    ))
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
pub(crate) fn input_bound(copies: &[ops::InputCopy]) -> u64 {
    copies
        .iter()
        .map(|copy| copy.bytes() + (ALIGNMENT - 1))
        .sum()
}

/// The launch table of the forward `recorded` states, the fingerprint of each entry, and the
/// most one of its launches carves from a shadow region when it is compared: its outputs and the
/// operands it writes in place. A graph break carves nothing.
pub(super) fn shadowed(recorded: Recorded) -> (Table, Vec<u64>, u64) {
    let mut most = 0;
    let mut table = Vec::with_capacity(recorded.len());
    let mut prints = Vec::with_capacity(recorded.len());

    for (operator, key, path, bytes, print) in recorded {
        most = most.max(bytes);
        table.push((operator, key, path));
        prints.push(print);
    }
    (table, prints, most)
}
