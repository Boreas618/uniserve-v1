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

pub(crate) mod reclaim;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::executor::messages::{DataOperation, RankOperation, RankReports};
use crate::executor::upstream::Operate;
use crate::process::binding::WeightsUpdated;
use anyhow::{Context as _, Result, anyhow, bail};
use arc_swap::ArcSwap;
use crossbeam_channel::Sender;
use proto::config::Tuning;

use service::lock;

use super::epoch::{self, PeerModules, ask, at_boundary, resume, stopped};
use crate::memory::client::StorageClient;
use crate::process::binding::WeightBinding;
use crate::process::sanitizer::SanitizerMember;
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
    let reached = epoch::grow_regions(schedulers, head, binding)?;
    resume(schedulers);
    Ok(reached)
}

/// Gives the KV cache's tail segments back until every device `devices` names (by GPU UUID)
/// has the room its quota must hold beside everything it reserves (used by in-place
/// `mem_fraction_static` lowering and in-place expert redistribution). The requests that hold
/// the tail run on, and the release takes it once they let it go (`Message::Bound`), within
/// `wait`; [`epoch::grow`] takes it back. With `demote`, each region's scheduler first stores to
/// the host tier the cached blocks its shrink evicts that have no host copy (`Message::Demote`),
/// and requests holding the tail give way to host memory.
///
/// For each region of the KV planes, the segments released are the fewest from the tail whose
/// release leaves every device of the region's ranks the room; segment 0 is kept. Every region
/// is decided before any changes.
///
/// # Errors
///
/// When even a release of every segment past the first leaves a device too little room, with
/// nothing changed; a region whose pages still reach past what its release keeps once `wait`
/// passed, one whose bound a drain ended, or, with `demote`, one whose requests past the bound
/// the host tier cannot keep; a scheduler that stopped, the Storage Server's refusal, or a rank's
/// failure.
pub(crate) fn shrink_for_limits(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    devices: &BTreeMap<[u8; 16], u64>,
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let needed = |gpu: &[u8; 16]| devices.get(gpu).copied().unwrap_or(0);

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
        let dual_mutable = epoch::dual_mutable_regions(open);
        for index in epoch::kv_regions(open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            let unsegmented = dual_mutable.contains(&index);
            let groups = epoch::groups_of(open, index);
            let table = epoch::region_segment_table(open, opened, binding, index, number, &groups)?;
            let rooms = binding.device_rooms(&groups, number)?;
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
            releases.push((index, number, scheduler, first, kept, unsegmented));
        }
    }

    for (gpu, room) in &gpu_rooms {
        let freed = freed_by_gpu.get(gpu).copied().unwrap_or(0);
        if !room.holds(needed(gpu), freed) {
            bail!(
                "a release of every KV cache segment past the first across all regions leaves \
                 a device too little room (by device {devices:?}, freed {freed}): {room:?}"
            );
        }
    }

    for (index, number, scheduler, first, kept, unsegmented) in releases {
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
            let groups = epoch::groups_of(epoch::session(&head)?.0, index);
            if unsegmented {
                (first, Ok(()), groups)
            } else {
                let (from, withdrawn) = epoch::withdraw_from(&mut head, index, first);
                (from, withdrawn, groups)
            }
        };
        // What the head withdrew is released whatever stopped the withdrawals.
        binding.release_segments(&groups, number, u32::try_from(from).unwrap_or(u32::MAX))?;
        binding.place_peers(&mut lock(head), Some(&groups))?;
        withdrawn.context("withdrawing the KV cache's tail segments")?;
    }
    Ok(())
}

/// Sets every rank's share of its GPU to `fractions`'s, by the rank's number
/// (`ResizeCache { Fraction }`): each GPU's cache gives back its tail segments until it fits the
/// new limit ([`shrink_for_limits`], whose requests are waited for within `wait`; with `demote`
/// the blocks the shrink evicts are stored to the host tier first and the requests that hold the
/// tail give way), and every rank then reserves under the new share. A share that does not fall
/// gives nothing back.
///
/// # Errors
///
/// As [`shrink_for_limits`], with nothing changed, when the cache cannot give back enough; the
/// quota's refusal of the new limit.
pub(crate) fn set_shares(
    schedulers: &[Sender<Message>],
    head: &Mutex<StorageClient>,
    binding: &WeightBinding,
    fractions: &BTreeMap<u32, f64>,
    demote: bool,
    wait: Duration,
) -> Result<()> {
    let lowered = binding.lowered_limits(fractions)?;
    if !lowered.is_empty() {
        shrink_for_limits(schedulers, head, binding, &lowered, demote, wait)?;
    }
    binding
        .set_fractions(fractions)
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
/// process's, with `tuning`, the peer's step values, which a relayed `Tune` replaces.
pub(crate) fn operator(
    (binding, workers): (Arc<WeightBinding>, Vec<Arc<Worker>>),
    (peer_modules, sanitizer, hosts): (
        Arc<PeerModules>,
        Arc<SanitizerMember>,
        Arc<Mutex<StorageClient>>,
    ),
    tuning: Arc<ArcSwap<Tuning>>,
) -> Operate {
    Box::new(move |operation| {
        operate(
            (&binding, &workers),
            (&peer_modules, &sanitizer, &hosts, &*tuning),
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
    (binding, workers): (&Arc<WeightBinding>, &[Arc<Worker>]),
    (peer_modules, sanitizer, hosts, tuning): (
        &Arc<PeerModules>,
        &SanitizerMember,
        &Mutex<StorageClient>,
        &ArcSwap<Tuning>,
    ),
    operation: DataOperation,
) -> Result<Vec<u8>> {
    use DataOperation as Operation;

    let operation = match binding.run_data_operation(operation)? {
        Ok(bytes) => return Ok(bytes),
        Err(remaining) => remaining,
    };
    let reply = match operation {
        Operation::AwaitModules { generation } => {
            let bound = tuning.load().sanitizer.timeout;
            encoded(&peer_modules.await_staged(generation, bound)?)
        }
        Operation::LoadModules { generation } => encoded(&peer_modules.run_load(generation)?),
        Operation::Reclaim => encoded(&super::generation::reclaim_local(workers, binding)?),
        Operation::StartSanitizerMember(start) => encoded(&sanitizer.start(&start)?),
        Operation::EndSanitizerMember { instance } => encoded(&sanitizer.end(instance)),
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
        Operation::AttachHost {
            attachments,
            entries,
        } => {
            {
                let mut hosts = lock(hosts);
                for attach in &attachments {
                    // Peer Storage Server holds a host-only session (`open_hosts`), so attach
                    // the region without scheduler class bindings or group parts.
                    let peer_attach = storage::runtime::HostAttachment {
                        region: attach.region.clone(),
                        bindings: Vec::new(),
                        parts: Vec::new(),
                    };
                    hosts.attach_host(peer_attach)?;
                }
            }
            binding.attach_temporary_host_parts_here(&attachments, &entries)?;
            encoded(&())
        }
        Operation::DetachHost { names } => {
            binding.detach_temporary_host_parts_here(&names)?;
            let mut hosts = lock(hosts);
            for name in names {
                let _ = hosts.detach_host(name);
            }
            encoded(&())
        }
        Operation::ReclaimGpuInfo { gpu } => encoded(&lock(hosts).reclaim_gpu_info(gpu)),
        Operation::ReportReclaimed { gpu, exhausted } => {
            lock(hosts).reclaimed(gpu, exhausted)?;
            encoded(&())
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
