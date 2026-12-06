//! The operator's operations inside an epoch (`docs/admin.md`): sleep and wake, the room the KV
//! cache makes in its devices' quotas, a cache flush, the commit of an expert redistribution, the
//! operations every rank runs beside the batches (LoRA adapters, the experts' copies:
//! [`on_ranks`]), and the scheduling limits.
//!
//! Each operation is a job: a function of the parts it reads, which returns once the operation
//! ended and touches nothing of the control thread's. One that changes what a batch reads does so
//! at a batch boundary of every scheduler ([`at_boundary`]): every scheduler is paused, the work
//! runs once none has a batch in flight, and every scheduler resumes, whatever the work did.
//! The control thread runs these jobs one at a time on its
//! operations thread, so two boundaries never interleave; the operations beside the batches run
//! on threads of their own.
//!
//! The schedulers are named by their inboxes, in the order of the session's schedulers
//! (`Open::schedulers`); the head is the engine's connection to its host's Storage Server, which
//! states each change of the KV planes' segments (`crate::process::binding`, "The KV planes'
//! memory"). A `Resume` ends a drain as well as a pause, so no job that pauses the schedulers runs
//! while the engine drains.
//!
//! Every operation acts on the ranks of the epoch's peers too, through the weight binding's
//! links (`crate::process::binding`, "Ranks on other hosts"): a peer runs each that reaches it on
//! its own binding ([`operator`]), and the scheduler node's pause orders a boundary operation
//! against the batches of every rank, a peer's included.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::executor::messages::{DataOperation, RankOperation, RankReports};
use crate::executor::upstream::Operate;
use crate::process::binding::{ProcessUse, WeightsUpdated};
use anyhow::{Context as _, Result, anyhow, bail};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use proto::config::Tuning;

use service::lock;

use super::epoch::{self, PeerModules, ask, at_boundary, resume, stopped};
use crate::memory::client::StorageClient;
use crate::process::binding::WeightBinding;
use crate::process::shadow::ShadowMember;
use crate::scheduler::{Bounded, Message};
use crate::worker::Worker;

/// Puts the engine to sleep (`asleep = true`, `docs/admin.md`, Operations): every scheduler drains
/// at once with its device memory given back, as a drain to another layout does (token requests
/// leave as migratable and are computed again, video requests at the denoising step boundary their
/// calls in flight end at with their trajectories stored, and one whose steps are all scheduled
/// runs to its end), the head withdraws every segment of the KV planes, and the ranks release them
/// and suspend their graph pools. The drained schedulers form no batch until [`wake`].
///
/// # Errors
///
/// A scheduler that stopped, the Storage Server's refusal of a withdrawal, or a rank's failure;
/// [`wake`] undoes what was done.
pub(crate) fn sleep(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<()> {
    let drained = epoch::drain(schedulers, Some(Instant::now()), true, false)?;
    for (index, replied) in drained.into_iter().enumerate() {
        replied.recv().map_err(|_| stopped(index))?;
    }

    // Every segment of every device region of the KV planes leaves its
    // space's quota before any rank releases it: a segment the quota still held would be given
    // to a region with no memory behind it.
    {
        let mut head = lock(head);
        let regions = epoch::kv_regions(epoch::session(&head)?.0);
        for index in regions {
            let (_, withdrawn) = epoch::withdraw_from(&mut head, index, 0);
            withdrawn.context("withdrawing the KV cache's segments for the sleep")?;
        }
    }
    binding.sleep()?;
    binding.place_peers(&mut lock(head), None)?;
    Ok(())
}

/// Wakes the engine from [`sleep`] (`asleep = false`, `docs/admin.md`, Operations): the ranks
/// restore their graph pools, then create the segments of their KV planes their quotas hold beside
/// what they reserve, their warm processes included, as a grow does ([`epoch::create_fitting`]),
/// the head grants them, every scheduler grows its device regions back into them, and admits again.
/// Returns each device region's number with the units it reached.
///
/// # Errors
///
/// A rank's failure, the Storage Server's refusal of a grant, or a scheduler that stopped.
pub(crate) fn wake(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    binding
        .restore_graphs()
        .context("restoring the graph pools")?;
    epoch::create_fitting(&mut lock(head), binding, None, None)?;

    // The regions are grown first, so the first request admitted finds its units.
    let reached = epoch::grow_regions(schedulers, head)?;
    resume(schedulers);
    Ok(reached)
}

/// Gives the KV cache's tail segments back until every device of the engine has the room the
/// device's quota must hold beside everything it reserves: `bytes`, or for a GPU `devices` names
/// by its identity, the bytes stated for it (`ResizeCache { MakeRoom }`). The requests that hold
/// the tail run on, and the release takes it once they let it go (`Message::Bound`), within
/// `wait`, the update's preparation bound; [`epoch::grow`] takes it back. With `demote`, as a
/// generation update's room asks, each region's scheduler first stores to the host tier the
/// cached blocks its shrink evicts that have no host copy (`Message::Demote`), so the prefixes
/// the yield takes from the device stay reusable from host memory, and the requests that hold
/// the tail do not run on: they give way at once, their KV kept in the host tier, and resume
/// from it once the region has room for them (a yielding `Message::Bound`), since a generation
/// update cannot wait for them to end.
///
/// For each region of the KV planes, the segments released are the fewest from the tail whose
/// release leaves every device of the region's ranks the room; segment 0 is kept. Every region
/// is decided before any changes.
///
/// # Errors
///
/// When even a release of every segment past the first leaves a device too little room, with
/// nothing changed; a region whose pages still reach past what its release keeps once `wait`
/// passed, naming the units past it and the running requests that hold them, one whose bound
/// a drain ended, or, with `demote`, one whose requests past the bound the host tier cannot
/// keep, with the regions decided before it released; a scheduler that stopped, the Storage
/// Server's refusal, or a rank's failure.
pub(crate) fn make_room(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    (bytes, devices): (u64, &BTreeMap<[u8; 16], u64>),
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let needed = |gpu: &[u8; 16]| devices.get(gpu).copied().unwrap_or(bytes);

    // Per region of the KV planes whose release makes room: its index, its number, the
    // scheduler that resizes it, the first segment released and the units the region keeps,
    // those below that segment's. Multiple KV regions on the same GPU (such as main KV cache
    // plus a smaller speculative drafter cache) share the device's memory pool, so bytes freed
    // by earlier regions count toward later regions' GPU targets and feasibility is checked
    // across all regions together.
    let mut releases = Vec::new();
    let mut freed_by_gpu: BTreeMap<[u8; 16], u64> = BTreeMap::new();
    let mut gpu_rooms = BTreeMap::new();
    {
        let head = lock(head);
        let (open, opened) = epoch::session(&head)?;
        for index in epoch::kv_regions(open) {
            let (Some(stated), Some(&(number, _)), Some(table)) = (
                open.regions.get(index),
                opened.regions.get(index),
                opened.segments.get(index),
            ) else {
                continue;
            };
            let rooms = binding.device_rooms(&epoch::groups_of(open, index), number)?;
            for (gpu, room, _) in &rooms {
                gpu_rooms.entry(*gpu).or_insert(*room);
            }

            // The release from `first` on gives each device the bytes of the segments there,
            // on top of bytes already planned for release from earlier KV regions on that GPU.
            let leaves_room = |first: usize| {
                let units: u64 = table
                    .iter()
                    .skip(first)
                    .map(|&(_, _, units)| u64::from(units))
                    .sum();
                rooms.iter().all(|(gpu, room, unit_bytes)| {
                    let already = freed_by_gpu.get(gpu).copied().unwrap_or(0);
                    let total_freed = already.saturating_add(units.saturating_mul(*unit_bytes));
                    room.holds(needed(gpu), total_freed)
                })
            };
            // Segment 0 holds the unit a pooled table names where a row holds no page: it stays.
            // If this region alone cannot satisfy every device yet, plan releasing all segments
            // past segment 0 so its freed bytes contribute toward the shared GPU target.
            let held = table.len();
            let first = (1..=held.max(1))
                .rev()
                .find(|first| leaves_room(*first))
                .unwrap_or(1);
            let Some(&(_, start, _)) = table.get(first) else {
                continue;
            };

            let released_units: u64 = table
                .iter()
                .skip(first)
                .map(|&(_, _, units)| u64::from(units))
                .sum();
            for (gpu, _, unit_bytes) in &rooms {
                let entry = freed_by_gpu.entry(*gpu).or_insert(0);
                *entry = entry.saturating_add(released_units.saturating_mul(*unit_bytes));
            }

            let scheduler = epoch::scheduler_of(open, opened, number)?;
            let kept = start.saturating_sub(stated.reserved);
            releases.push((index, number, scheduler, first, kept));
        }
    }

    for (gpu, room) in &gpu_rooms {
        let freed = freed_by_gpu.get(gpu).copied().unwrap_or(0);
        if !room.holds(needed(gpu), freed) {
            bail!(
                "a release of every KV cache segment past the first across all regions leaves \
                 a device too little room for {bytes} bytes (by device {devices:?}, freed \
                 {freed}): {room:?}"
            );
        }
    }

    for (index, number, scheduler, first, kept) in releases {
        // The region gives back its units from the segment's first on; the requests that hold
        // some of them run on, and the scheduler responds once the region reached the units it
        // keeps, which it does as they let them go.
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        if demote {
            let demoted = ask(std::slice::from_ref(inbox), |reply| {
                Message::Demote(number, kept, reply)
            })?;
            tracing::info!(
                region = number,
                kept,
                demoted = demoted.first().copied().unwrap_or(0),
                "the KV cache demoted the blocks its yield evicts to the host tier"
            );
        }
        let deadline = Instant::now() + wait;
        let bounded = ask(std::slice::from_ref(inbox), |reply| {
            Message::Bound(number, kept, deadline, demote, reply)
        })?;
        match bounded.first() {
            Some(Bounded::Reached(_)) | None => {}
            Some(Bounded::Held {
                units,
                reach,
                requests,
            }) => bail!(
                "region {number} still holds {units} units after {} s, the update's preparation \
                 bound: its pages reach unit {reach}, {} units past the {kept} a release of its \
                 tail keeps, and {requests} running requests hold pages there",
                wait.as_secs(),
                reach.saturating_sub(kept)
            ),
            Some(Bounded::Ended(units)) => bail!(
                "region {number} holds {units} units, past the {kept} a release of its tail \
                 keeps: a drain or a new quota of the region ended its bound before its requests \
                 let the units past it go"
            ),
            Some(Bounded::Unkept { requests }) => bail!(
                "{requests} running requests hold region {number}'s pages past the {kept} units \
                 a release of its tail keeps, and the host tier cannot keep their KV while they \
                 give way: no host tier serves the region's classes, or a store of their blocks \
                 failed"
            ),
        }

        // Withdraw and release the whole tail in one batch: `WeightBinding::release_segments`
        // detaches the segments on each rank's worker in <1 ms and performs the CUDA VMM unmaps
        // and Storage Server retention release off the worker thread, so serving batches keep
        // running without paying per-chunk RPC/unmap overhead.
        let (from, withdrawn, groups) = {
            let mut head = lock(head);
            let (from, withdrawn) = epoch::withdraw_from(&mut head, index, first);
            (
                from,
                withdrawn,
                epoch::groups_of(epoch::session(&head)?.0, index),
            )
        };
        // What the head withdrew is released whatever stopped the withdrawals.
        binding.release_segments(&groups, number, u32::try_from(from).unwrap_or(u32::MAX))?;
        binding.place_peers(&mut lock(head), Some(&groups))?;
        withdrawn.context("withdrawing the KV cache's tail segments")?;
    }
    Ok(())
}

/// Charges what a generation's preparation grew the epoch's processes by in their GPUs' quotas,
/// once the preparation allocated its storages (its kernel modules loaded, what a native module
/// allocated for itself) and before it reports the generation prepared. `grown` is each process
/// on a GPU that measured past its reservation there ([`WeightBinding::process_use`]), which
/// holds the growth part of the ranks' standing update rooms beside what the process measured
/// when it last settled: the process's `StorageTag::Process` is raised to what it measured, out of
/// what the quota leaves. The KV cache gives nothing back for it. The reservations return to
/// what the processes measure with the growth part once the update's commit, rollback or
/// discard released the superseded storages (`WeightBinding::settle_process`).
///
/// # Errors
///
/// The quota's refusal of a raise, naming the growth past the standing room. The preparation
/// fails with it, and its discard releases what it allocated.
pub(crate) fn charge_process(binding: &WeightBinding, grown: &[ProcessUse]) -> Result<()> {
    tracing::info!(
        ?grown,
        "a generation's preparation grew the process past its standing update room"
    );
    let measured: BTreeMap<[u8; 16], u64> = grown
        .iter()
        .map(|process| (process.gpu, process.measured))
        .collect();
    binding.charge_process(&measured).with_context(|| {
        let past: u64 = grown.iter().map(ProcessUse::growth).sum();
        format!(
            "the generation grew the process {past} bytes past its standing update room, and the \
             GPU's quota holds no more for it"
        )
    })
}

/// Raises each process's `StorageTag::Process` to what it settles at once a generation update ended
/// (its commit, rollback or discard released the superseded storages at a batch boundary):
/// what the process measures with the growth part of its standing update room
/// ([`ProcessUse::settled`]), on every GPU where that passes what the reservation charges, this
/// process's and every peer's. The boundary lowered every reservation that falls
/// (`WeightBinding::settle_process`) and ended the generation's lend; a rise returns what the
/// generation's storages were lent of the reservation (`WeightBinding::lend_published`), which
/// the superseded storages' release gave the quota back, and beyond it is storage the process
/// keeps past the update, which the GPU's quota holds from the KV cache: its tail segments are given back first, as a
/// `ResizeCache { MakeRoom }` gives them ([`make_room`], the blocks the yield evicts demoted to
/// the host tier), until each GPU's quota has room for the rise beside the Transfer Server's
/// headroom, and only then is the reservation raised. Runs on the operations thread, after the
/// boundary and before the update's grow, which grows the cache into what remains.
///
/// # Errors
///
/// As [`make_room`], when the cache cannot give the room back, or the quota's refusal of the
/// raise; the reservations stand as the boundary left them.
pub(crate) fn settle_raises(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    wait: Duration,
) -> Result<()> {
    let raised: Vec<ProcessUse> = binding
        .process_use()?
        .into_iter()
        .filter(|process| process.settle_raise() > 0)
        .collect();
    if raised.is_empty() {
        return Ok(());
    }
    tracing::info!(
        ?raised,
        "the processes keep storage past the update's end: the KV cache gives their GPUs' quotas \
         the room before their reservations rise"
    );

    // The room each GPU's quota must have beside what it reserves: the rise, not yet reserved.
    let rises: BTreeMap<[u8; 16], u64> = raised
        .iter()
        .map(|process| (process.gpu, process.settle_raise()))
        .collect();
    make_room(schedulers, head, binding, (0, &rises), true, wait)
        .context("making room in the GPUs' quotas for the processes' storage past the update")?;

    let settled: BTreeMap<[u8; 16], u64> = raised
        .iter()
        .map(|process| (process.gpu, process.settled()))
        .collect();
    binding
        .charge_process(&settled)
        .context("raising the processes' reservations to what they hold past the update")
}

/// Sets every rank's share of its GPU to `fractions`'s, by the rank's number, and the fraction
/// an epoch update lends the quota beside it to `lent` (`ResizeCache { Fraction }`): each GPU's
/// cache gives back its tail segments until it fits the part of the new limit the cache may
/// fill, the lend aside ([`make_room`], whose requests are waited for within `wait`; with
/// `demote` the blocks the shrink evicts are stored to the host tier first and the requests that
/// hold the tail give way), and every rank then reserves under the share with the lend. A share
/// that does not fall gives nothing back, and neither does a lend that grows or ends: the cache
/// never took any of it.
///
/// # Errors
///
/// As [`make_room`], with nothing changed, when the cache cannot give back enough; the quota's
/// refusal of the new limit.
pub(crate) fn set_shares(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    (fractions, lent): (&BTreeMap<u32, f64>, f64),
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let lowered = binding.lowered_limits(fractions)?;
    if !lowered.is_empty() {
        make_room(schedulers, head, binding, (0, &lowered), demote, wait)?;
    }
    binding
        .set_fractions(fractions, lent)
        .context("reserving under the shares of the GPUs")
}

/// Flushes the cache (`flush`, `docs/admin.md`, Operations): at one boundary every scheduler
/// evicts every cached block it knows of; the requests it holds keep theirs.
///
/// # Errors
///
/// A scheduler that stopped.
pub(crate) fn flush(schedulers: &[Sender<Message>]) -> Result<()> {
    at_boundary(schedulers, || ask(schedulers, Message::Flush).map(drop))
}

/// Puts the redistribution of the routed experts the weight binding holds ready in place, at one
/// boundary of every scheduler, and returns each rank's report (`docs/admin.md`, "Expert
/// redistribution"). The numerical weights are the same, so nothing is flushed.
///
/// # Errors
///
/// As [`WeightBinding::commit_experts`], or a scheduler that stopped.
pub(crate) fn commit_experts(
    schedulers: &[Sender<Message>],
    binding: &WeightBinding,
    order: &BTreeMap<String, Vec<u32>>,
) -> Result<Vec<WeightsUpdated>> {
    at_boundary(schedulers, || {
        binding
            .commit_experts(order)
            .context("putting the experts' new order in place")
    })
}

/// Runs `operation`, which the daemon commands on every rank, beside the batches, on this
/// process's ranks and then on every peer's, each of which runs it on its own as this process
/// does ([`operate`]), and returns every rank's reports, this process's first. Nothing here
/// changes what a batch reads: a redistribution copies into new storage, and its change of the
/// served weights is [`commit_experts`].
///
/// # Errors
///
/// The operation's failure on a rank of this process or of a peer.
pub(crate) fn on_ranks(
    binding: &Arc<WeightBinding>,
    operation: &RankOperation,
) -> Result<RankReports> {
    // Every process runs the operation at once, the peers' share on a thread of its own while
    // this process's ranks run theirs: an operation that lasts, as an expert redistribution's
    // copies do, takes as long as its slowest process.
    let (here, peers) = std::thread::scope(|scope| {
        let peers = scope.spawn(|| binding.on_peers(operation));
        (here(binding, operation), peers.join())
    });
    let mut reports = here?;
    let peers = peers.map_err(|_| anyhow!("relaying a rank operation to the peers panicked"))??;
    for peer in peers {
        reports.append(peer).map_err(|error| anyhow!(error))?;
    }
    Ok(reports)
}

/// Runs `operation` on this process's own ranks and returns their reports.
///
/// # Errors
///
/// The operation's failure.
fn here(binding: &Arc<WeightBinding>, operation: &RankOperation) -> Result<RankReports> {
    Ok(match operation {
        RankOperation::PrepareExperts { orders } => {
            RankReports::ExpertAllocations(binding.prepare_experts(orders)?)
        }
        RankOperation::StartExperts => {
            binding.start_experts()?;
            RankReports::None
        }
        RankOperation::AbortExperts => {
            binding.abort_experts()?;
            RankReports::None
        }
        RankOperation::LoadAdapter { slot, path } => {
            RankReports::Adapters(binding.load_adapter(*slot, path)?)
        }
        RankOperation::UnloadAdapter { slot } => {
            RankReports::Adapters(binding.unload_adapter(*slot))
        }
        // The step values and host probes are no rank's: each process takes them directly
        // ([`operate`]).
        RankOperation::Tune(_) | RankOperation::ServeProbes { .. } => RankReports::None,
        RankOperation::ReadSpans { since } => RankReports::Spans(vec![read_spans(*since)]),
    })
}

/// The spans this process keeps in its rings (`service::span`) that ended at or after
/// `since` (nanoseconds since the Unix epoch): its control thread's, its schedulers' and its
/// workers'.
fn read_spans(since: u64) -> Vec<service::span::Span> {
    service::span::spans_in(&service::span::records(), since, None)
}

/// What a peer runs each operation of the scheduler node's data plane with
/// (`crate::executor::upstream::Upstream::serve`): [`operate`] on `binding` and `workers`, this
/// process's, with `tuning`, the peer's step values, which a relayed `Tune` replaces. `config` is the epoch's engine configuration, whose bounds the graph
/// options of a measured generation are resolved against.
pub(crate) fn operator(
    (binding, workers): (Arc<WeightBinding>, Vec<Arc<Worker>>),
    (peer_modules, shadow): (Arc<PeerModules>, Arc<ShadowMember>),
    tuning: Arc<ArcSwap<Tuning>>,
    config: proto::config::EngineConfig,
) -> Operate {
    Box::new(move |operation| {
        operate(
            (&binding, &workers, &config),
            (&peer_modules, &shadow, &*tuning),
            operation,
        )
        .map_err(|error| format!("{error:#}"))
    })
}

/// Runs `operation`, which the scheduler node relayed, on this peer's `binding` and `workers`, and
/// returns its value in the peer link's encoding, as the scheduler node's binding reads it.
///
/// # Errors
///
/// What the operation fails with.
fn operate(
    (binding, workers, config): (
        &Arc<WeightBinding>,
        &[Arc<Worker>],
        &proto::config::EngineConfig,
    ),
    (peer_modules, shadow, tuning): (&Arc<PeerModules>, &ShadowMember, &ArcSwap<Tuning>),
    operation: DataOperation,
) -> Result<Vec<u8>> {
    use DataOperation as Operation;

    let operation = match binding.run_data_operation(operation)? {
        Ok(bytes) => return Ok(bytes),
        Err(remaining) => remaining,
    };
    let reply = match operation {
        Operation::UpdateRoom { options } => {
            // Options that shape the runners otherwise measure their shapes; options of other
            // modules alone keep them, and every graph of them is counted.
            let serving = config.graph_options();
            let reshapes = options
                .as_ref()
                .is_some_and(|options| options.reshapes(&serving));
            let shapes = match &options {
                Some(options) if reshapes => super::generation::measure_for_room(
                    workers,
                    binding,
                    options,
                    &super::shapes::runner_options(config, options)?,
                )?,
                _ => super::generation::Shapes::new(),
            };
            encoded(&super::generation::update_room_here(
                workers, binding, &shapes,
            )?)
        }
        Operation::AwaitModules { generation } => {
            let bound = tuning.load().compare_timeout;
            encoded(&peer_modules.await_staged(generation, bound)?)
        }
        Operation::LoadModules { generation } => encoded(&peer_modules.run_load(generation)?),
        Operation::Reclaim => encoded(&super::generation::reclaim_local(workers, binding)?),
        Operation::StartShadowMember(start) => encoded(&shadow.start(&start)?),
        Operation::EndShadowMember { instance } => encoded(&shadow.end(instance)),
        // A peer runs the operation on its own ranks alone: the scheduler node asks every peer.
        // The scheduler node's step values become this peer's snapshot, which its control
        // thread takes at its next turn (`MainProcess::retune`).
        Operation::Rank(RankOperation::Tune(values)) => {
            crate::profiling::ranges::set_enabled(values.nvtx_ranges);
            crate::profiling::kernel_records::set(values.kernel_records.as_deref());
            tuning.store(Arc::new(*values));
            encoded(&RankReports::None)
        }
        Operation::Rank(RankOperation::ServeProbes {
            builtins,
            package,
            built,
        }) => {
            crate::modules::installed(&builtins, Some(&built.0))?;
            if let Some(package) = package.as_ref() {
                crate::modules::installed(package, built.1.as_ref())?;
            }
            crate::probes::serve(&builtins, package.as_ref());
            encoded(&RankReports::None)
        }
        Operation::Rank(operation) => encoded(&here(binding, &operation)?),
        _ => unreachable!("handled by WeightBinding::run_data_operation"),
    };
    reply.context("encoding the operation's value")
}

/// An operation's value in the peer link's own encoding (MessagePack).
fn encoded(value: &impl serde::Serialize) -> Result<Vec<u8>, rmp_serde::encode::Error> {
    rmp_serde::to_vec(value)
}

#[cfg(test)]
pub(super) mod tests;
