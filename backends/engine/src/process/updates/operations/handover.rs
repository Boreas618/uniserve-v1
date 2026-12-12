//! The leaving epoch's engine head in an update's request-granular hand over of device memory
//! (the Storage Server protocol's release plans: `Event::DescribeRelease`, `Event::Release`,
//! `Event::Hand`, `Event::LiftReclaim`).
//!
//! Device memory is unified and used up in the steady state, so every byte the new epoch of a
//! deployment asks for during an update comes from the epoch that leaves. The Storage Server
//! decides each such demand (`hlse_core::device_storage::handover`): it asks the leaving epoch for
//! a release plan of the GPU, grants the demand from the free quota and the leading objects of the
//! plan that nobody holds, or has the leaving epoch hand over the first request that holds the
//! next object, or refuses with the exact shortfall. The head carries out the three commands:
//!
//! - **The plan** ([`describe_release`]). The objects are the tail segments of the epoch's KV
//!   regions on the GPU, from each region's tail toward its head, the only order a region gives
//!   memory back in: each region's segments form one release chain, which the region's number
//!   names, so a region's held segment holds back only that region's segments. A segment shared
//!   with the other epoch frees no byte of this epoch's and is not listed, nor is segment 0. Each object states the bytes it frees on the GPU and the
//!   requests that hold a page of it (`crate::scheduler::Message::Holders`); the regions' tails
//!   are merged by taking, each time, the region tail with the fewest holders. A plan lists
//!   objects until they cover the demand; a later plan starts with the objects that remain and
//!   appends more, and it is `complete` once it lists every segment the epoch can release before
//!   it retires. Each region is fenced at its lowest planned segment
//!   (`crate::scheduler::Message::Fence`), so no planned object gains a holder.
//! - **A release** ([`release`]). The named objects of a region form its planned tail from some
//!   segment on, and no request holds them any more. Their cached blocks no request holds are
//!   demoted to the switch's host memory, the region is bounded at the first released segment,
//!   which it reaches once the pool's shrink evicted them, and the segments are withdrawn and
//!   released on every rank.
//! - **A hand over** ([`hand`]). The scheduler that holds the request stops it at a step
//!   boundary and lends it; the switch's host region grows by exactly the host units its lent
//!   owner's pages and unhosted blocks take; the pool swaps the lent owner out to the host; the
//!   demanding epoch's import reads the request from there once it serves. The request then holds
//!   nothing in this epoch's device memory.
//!
//! Every command is answered with `Request::CommandDone`, or with `Request::ReclaimFailed` and
//! the cause when it fails, so no demand waits on an answer that never comes. No wait here has a
//! deadline: each waits for a scheduler or the pool to carry out what was asked, none for the
//! other epoch to advance.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;
use storage::protocol::{Holder, ReleaseStep, RequestKey};

use super::handover_steps::{self, StepObject};
use super::reclaim::{self, HostContext, ReclaimState, ensure_switch_host_attached};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask, receive, stopped};
use crate::scheduler::{BoundMode, Bounded, Handed, Message, SegmentHolders};
use crate::storage::client::StorageClient;

/// The buffer pool runtime interface version that adds `Request::SwapOut` (queue-pair record 29):
/// a hand over swaps the lent owner's blocks out to the host only in a session of this version or
/// a later one.
const SWAP_OUT: u32 = 22;

/// The engine's parts a hand over command reads.
pub(crate) struct Parts<'a> {
    pub(crate) schedulers: &'a [Sender<Message>],
    pub(crate) head: &'a StorageClient,
    pub(crate) binding: &'a WeightBinding,
    pub(crate) switch_host: &'a Mutex<ReclaimState>,
    pub(crate) config: &'a EngineConfig,
    pub(crate) plans: &'a Mutex<Plans>,
}

/// The release plans the head stated, by GPU.
#[derive(Default)]
pub(crate) struct Plans {
    gpus: HashMap<[u8; 16], GpuPlan>,
    /// One release at a time per GPU: the objects of a region are released from its tail on.
    releasing: HashMap<[u8; 16], Arc<Mutex<()>>>,
    /// One swap-out at a time: each sizes the switch's host region by what it holds then.
    swapping: Arc<Mutex<()>>,
}

/// The plan of one GPU: the objects not yet released, in plan order, and the scheduler that
/// reported each holder.
#[derive(Default)]
struct GpuPlan {
    /// The regions' tail segments the plan lists.
    objects: Vec<Object>,
    /// The step-page chunks the plan lists (`handover_steps`).
    chunks: Vec<StepObject>,
    /// The names of the objects of `objects` and `chunks` in the order the plan first listed
    /// them: every later plan states the objects that remain in this order.
    order: Vec<u64>,
    holders: HashMap<RequestKey, usize>,
}

/// One object of a plan: a tail segment of a KV region.
#[derive(Clone, Debug)]
struct Object {
    region: u8,
    segment: usize,
    bytes: u64,
    holders: Vec<(RequestKey, bool)>,
}

impl Object {
    /// The object's name in the protocol: its region's number and its segment's index, the same
    /// on every GPU the region spans.
    fn id(&self) -> u64 {
        object_id(self.region, self.segment)
    }

    /// The object as the plan states it. A region gives memory back from its tail, so its
    /// segments release in one chain, which the region's number names.
    fn step(&self) -> ReleaseStep {
        ReleaseStep {
            object: self.id(),
            bytes: self.bytes,
            chain: Some(u64::from(self.region)),
            holders: self
                .holders
                .iter()
                .map(|&(request, import)| Holder { request, import })
                .collect(),
        }
    }
}

/// The plan's objects as it states them, in the order it first listed them; objects listed for
/// the first time are appended to that order, tail segments before chunks being immaterial since
/// chunks are of no chain.
fn ordered_steps(plan: &mut GpuPlan) -> Vec<ReleaseStep> {
    let present: Vec<u64> = plan
        .objects
        .iter()
        .map(Object::id)
        .chain(plan.chunks.iter().map(StepObject::id))
        .collect();
    plan.order.retain(|id| present.contains(id));
    for id in present {
        if !plan.order.contains(&id) {
            plan.order.push(id);
        }
    }
    plan.order
        .iter()
        .filter_map(|&id| {
            plan.objects
                .iter()
                .find(|object| object.id() == id)
                .map(Object::step)
                .or_else(|| {
                    plan.chunks
                        .iter()
                        .find(|chunk| chunk.id() == id)
                        .map(StepObject::step)
                })
        })
        .collect()
}

fn object_id(region: u8, segment: usize) -> u64 {
    (u64::from(region) << 32) | u64::try_from(segment).unwrap_or(u64::from(u32::MAX))
}

fn object_parts(id: u64) -> (u8, usize) {
    let region = u8::try_from(id >> 32).unwrap_or(u8::MAX);
    let segment = usize::try_from(id & u64::from(u32::MAX)).unwrap_or(usize::MAX);
    (region, segment)
}

/// A KV region of the epoch that spans the GPU, as the session states it now.
struct Region {
    index: usize,
    number: u8,
    name: String,
    scheduler: usize,
    reserved: u32,
    part_bytes: u64,
    groups: Vec<storage::runtime::GroupId>,
    /// The bytes one unit of the region takes on the GPU.
    unit_bytes: u64,
    /// `(segment, first unit, units)` of each segment the region holds.
    table: Vec<(storage::Segment, u32, u32)>,
    /// The first segment the epoch alone holds from there on to the tail.
    tail_start: usize,
    retained: bool,
}

impl Region {
    /// The region's byte offset where segment `segment` starts.
    fn start_bytes(&self, segment: usize) -> u64 {
        u64::from(self.kept_units(segment)).saturating_mul(self.part_bytes.max(1))
    }

    /// The units the region keeps when it releases from segment `segment` on.
    fn kept_units(&self, segment: usize) -> u32 {
        self.table
            .get(segment)
            .map_or(0, |&(_, start, _)| start.saturating_sub(self.reserved))
    }

    /// The bytes segment `segment` frees on the GPU.
    fn segment_bytes(&self, segment: usize) -> u64 {
        self.table.get(segment).map_or(0, |&(_, _, units)| {
            u64::from(units).saturating_mul(self.unit_bytes)
        })
    }
}

/// The KV regions of the epoch that span `gpu` and can give segments back.
fn regions_on(parts: &Parts<'_>, gpu: [u8; 16]) -> Result<Vec<Region>> {
    let shared = reclaim::gpu_reclaim_info(parts.head, parts.binding, gpu)?.shared_cache_segments;
    let _held = parts.binding.restructuring();
    let (open, opened) = epoch::session(parts.head)?;
    let dual_mutable = epoch::dual_mutable_regions(&open);
    let retained_regions = reclaim::retained_regions(&open);
    let mut regions = Vec::new();
    for index in epoch::kv_regions(&open) {
        // A dual arena's writable half holds no segment of its own: its pages lie in the
        // segments of the read-only half, which is planned instead.
        if dual_mutable.contains(&index) {
            continue;
        }
        let (Some(stated), Some(&(number, _))) =
            (open.regions.get(index), opened.regions.get(index))
        else {
            continue;
        };
        let groups = epoch::groups_of(&open, index);
        let rooms = parts.binding.device_rooms(&groups, number)?;
        let unit_bytes = if rooms.is_empty() {
            stated.part_bytes
        } else {
            match rooms.iter().find(|(uuid, _, _)| *uuid == gpu) {
                Some(&(_, _, unit_bytes)) => unit_bytes,
                None => continue,
            }
        };
        let table =
            epoch::region_segment_table(&open, &opened, parts.binding, index, number, &groups)?;
        if table.len() <= 1 {
            continue;
        }
        let retained = retained_regions.contains(&index);
        let tail_start = reclaim::unshared_tail_start(&table, &shared);
        regions.push(Region {
            index,
            number,
            name: stated.name.clone(),
            scheduler: epoch::scheduler_of(&open, &opened, number)?,
            reserved: stated.reserved,
            part_bytes: stated.part_bytes,
            groups,
            unit_bytes,
            table,
            tail_start,
            retained,
        });
    }
    Ok(regions)
}

/// The segments of `region` that the writable half of its dual arena maps now, after the
/// writable half gave back, without waiting on any request, the ones it maps past the pages its
/// running requests hold (the dual arena's peer return, `epoch::return_peer_borrowed_tail`). Empty
/// for a region that is no dual arena's read-only half.
fn lent_to_peer(parts: &Parts<'_>, region: &Region) -> Result<BTreeSet<storage::Segment>> {
    let mut held = parts.binding.restructuring();
    let Some(info) = parts.binding.dual_layout(&region.groups, region.number)? else {
        return Ok(BTreeSet::new());
    };
    if info.peer_borrowed > 0 {
        let never = || false;
        let target = epoch::PeerReturnTarget {
            index: region.index,
            region: region.number,
            reserved: region.reserved,
            unsegmented: false,
            name: &region.name,
            scheduler: region.scheduler,
            part_bytes: region.part_bytes,
            groups: &region.groups,
            info,
        };
        let options = epoch::PeerReturnOptions {
            protect_writable: true,
            restore_writable_headroom: true,
            allow_partial_park: true,
            is_cancelled: &never,
            wait: epoch::TailWait::Immediate,
        };
        let _ = epoch::return_peer_borrowed_tail(
            parts.schedulers,
            parts.head,
            parts.binding,
            &mut held,
            &target,
            options,
        )?;
    }
    let lent = parts
        .binding
        .lent_segments(&region.groups, region.number)?
        .map(|(_, lent)| lent.into_iter().map(|(segment, _)| segment).collect())
        .unwrap_or_default();
    Ok(lent)
}

/// Asks `inbox` and waits for its one reply.
fn ask_one<T>(
    inbox: &Sender<Message>,
    scheduler: usize,
    message: impl Fn(Sender<T>) -> Message,
) -> Result<T> {
    ask(std::slice::from_ref(inbox), message)?
        .into_iter()
        .next()
        .ok_or_else(|| stopped(scheduler))
}

/// The holders of segments `segments` (ascending) of `region`, from the scheduler that owns it
/// and the cached blocks the pool resolves past the first of them.
fn holders_of(
    parts: &Parts<'_>,
    region: &Region,
    segments: &[usize],
) -> Result<Vec<SegmentHolders>> {
    let Some(&first) = segments.first() else {
        return Ok(Vec::new());
    };
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let kept = region.kept_units(first);
    let pages = ask_one(inbox, region.scheduler, |reply| {
        Message::TailPages(region.number, kept, reply)
    })?;
    let blocks: Arc<[storage::protocol::CachedBlock]> = if pages.offsets.is_empty() {
        Arc::from([])
    } else {
        parts.head.cached_blocks(&region.name, pages)?.into()
    };
    let starts: Vec<u64> = segments
        .iter()
        .map(|&segment| region.start_bytes(segment))
        .collect();
    ask_one(inbox, region.scheduler, |reply| {
        Message::Holders(region.number, starts.clone(), Arc::clone(&blocks), reply)
    })
}

/// Fences `region` at the byte start of segment `segment`: no page is placed and no cached block
/// mapped there from now on.
fn fence(parts: &Parts<'_>, region: &Region, segment: usize) -> Result<()> {
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    inbox
        .send(Message::Fence(
            region.number,
            Some(region.start_bytes(segment)),
        ))
        .map_err(|_| stopped(region.scheduler))
}

/// Answers `Event::DescribeRelease { gpu, need }`: states the epoch's release plan of `gpu`
/// (`Request::ReleasePlan`). The objects that remain from the last plan come first, as they
/// were; segments below them are appended, region tail by region tail, the tail with the fewest
/// holders first, until the plan's bytes cover `need` or every releasable segment is listed.
///
/// # Errors
///
/// A scheduler that stopped, or the Storage Server's refusal of a query or of the plan.
pub(crate) fn describe_release(parts: &Parts<'_>, gpu: [u8; 16], need: u64) -> Result<()> {
    // Physical memory the process keeps parked for reuse holds no object of any plan: it goes
    // back to the driver at once.
    let parked = parts.binding.release_free_slabs_for_gpu(gpu, u64::MAX);
    // A plan of the GPU is stated or released one at a time: a release changes the objects a
    // later plan starts with.
    let serial = Arc::clone(lock(parts.plans).releasing.entry(gpu).or_default());
    let _serial = lock(&serial);
    let regions = regions_on(parts, gpu)?;
    let mut plan = lock(parts.plans).gpus.remove(&gpu).unwrap_or_default();
    // The objects whose segments a release on another GPU of their region already took leave the
    // plan wherever they stand; the rest begins the new plan as they were, in their order.
    plan.objects.retain(|object| {
        regions
            .iter()
            .find(|region| region.number == object.region)
            .is_some_and(|region| object.segment < region.table.len())
    });
    // So do the step-page chunks a release on another GPU of their group took. The chunks of
    // the draining groups no plan lists yet come next; they cover the demand before any further
    // tail segment, since they need no host copy of a cached block.
    handover_steps::still_mapped(parts, &mut plan.chunks)?;
    let listed_chunks: BTreeSet<u64> = plan.chunks.iter().map(StepObject::id).collect();
    for chunk in handover_steps::unlisted(parts, gpu, &listed_chunks)? {
        for &key in chunk.holders() {
            plan.holders.insert(key, chunk.scheduler);
        }
        plan.chunks.push(chunk);
    }

    // What each region still has to give below the objects already planned. A segment of a dual
    // arena's read-only half that the writable half maps is not this region's to give: the
    // region's part of the plan ends above it.
    let mut listed: u64 = plan.objects.iter().map(|object| object.bytes).sum::<u64>()
        + plan
            .chunks
            .iter()
            .map(|chunk| chunk.step().bytes)
            .sum::<u64>();
    let mut queues: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut lent_cut: BTreeSet<u8> = BTreeSet::new();
    for (at, region) in regions.iter().enumerate() {
        let planned_floor = plan
            .objects
            .iter()
            .filter(|object| object.region == region.number)
            .map(|object| object.segment)
            .min()
            .unwrap_or(region.table.len());
        let lent = lent_to_peer(parts, region)?;
        let mut candidates: Vec<usize> = Vec::new();
        for segment in (region.tail_start.max(1)..planned_floor).rev() {
            if lent.contains(&region.table[segment].0) {
                lent_cut.insert(region.number);
                break;
            }
            candidates.push(segment);
        }
        if !candidates.is_empty() {
            queues.push((at, candidates));
        }
    }

    // The lowest segment of each region that a plan of another GPU holds: a fence never rises
    // above it.
    let mut planned: BTreeMap<u8, usize> = BTreeMap::new();
    for object in lock(parts.plans)
        .gpus
        .values()
        .flat_map(|other| &other.objects)
        .chain(&plan.objects)
    {
        planned
            .entry(object.region)
            .and_modify(|segment| *segment = (*segment).min(object.segment))
            .or_insert(object.segment);
    }

    // Each region is fenced, before its holders are read, at the lowest segment the plan could
    // take from it: what covers the rest of the demand by this region alone.
    let mut holders: HashMap<(usize, usize), SegmentHolders> = HashMap::new();
    for (at, candidates) in &mut queues {
        let region = &regions[*at];
        let mut covered = listed;
        let mut take = 0;
        for &segment in candidates.iter() {
            if covered >= need && take > 0 {
                break;
            }
            covered = covered.saturating_add(region.segment_bytes(segment));
            take += 1;
        }
        candidates.truncate(take);
        let Some(&lowest) = candidates.last() else {
            continue;
        };
        let floor = planned
            .get(&region.number)
            .map_or(lowest, |&segment| segment.min(lowest));
        fence(parts, region, floor)?;
        let mut ascending = candidates.clone();
        ascending.reverse();
        for (segment, found) in ascending.iter().zip(holders_of(parts, region, &ascending)?) {
            holders.insert((*at, *segment), found);
        }
    }

    // Merge the region tails: each time the next segment of the region whose next segment has
    // the fewest holders. A segment a foreign owner holds ends its region's part of the plan.
    let mut cursors: Vec<(usize, std::vec::IntoIter<usize>, Option<usize>)> = queues
        .into_iter()
        .map(|(at, candidates)| {
            let mut iter = candidates.into_iter();
            let next = iter.next();
            (at, iter, next)
        })
        .collect();
    let mut appended = 0usize;
    while listed < need {
        let pick = cursors
            .iter()
            .enumerate()
            .filter_map(|(slot, (at, _, next))| {
                let segment = (*next)?;
                let found = holders.get(&(*at, segment))?;
                (!found.foreign).then_some((found.holders.len(), slot))
            })
            .min();
        let Some((_, slot)) = pick else {
            break;
        };
        let (at, iter, next) = &mut cursors[slot];
        let Some(segment) = next.take() else {
            break;
        };
        *next = iter.next();
        let region = &regions[*at];
        let found = holders.remove(&(*at, segment)).unwrap_or_default();
        for &(key, _) in &found.holders {
            plan.holders.insert(key, region.scheduler);
        }
        let bytes = region.segment_bytes(segment);
        listed = listed.saturating_add(bytes);
        appended += 1;
        plan.objects.push(Object {
            region: region.number,
            segment,
            bytes,
            holders: found.holders,
        });
    }

    // The requests whose lends stand and that no planned object names: their pages lie in
    // segment 0, in segments shared with the other epoch or in no segment the plan lists, yet
    // each keeps this epoch's session until it is handed over.
    let named: BTreeSet<RequestKey> = plan
        .objects
        .iter()
        .flat_map(|object| object.holders.iter().map(|&(key, _)| key))
        .chain(
            plan.chunks
                .iter()
                .flat_map(|chunk| chunk.holders().iter().copied()),
        )
        .collect();
    let mut lends: BTreeSet<RequestKey> = BTreeSet::new();
    for (scheduler, inbox) in parts.schedulers.iter().enumerate() {
        for key in ask_one(inbox, scheduler, Message::Lends)? {
            if !named.contains(&key) {
                lends.insert(key);
            }
        }
    }

    // Each region's fence stands at its lowest segment any GPU's plan holds: a region spans the
    // GPUs of its ranks, and each GPU's plan lists the same segments. A region of which no plan
    // took anything is not fenced.
    let mut plans = lock(parts.plans);
    plans.gpus.insert(gpu, plan);
    let mut lowest: BTreeMap<u8, usize> = BTreeMap::new();
    for object in plans.gpus.values().flat_map(|plan| &plan.objects) {
        lowest
            .entry(object.region)
            .and_modify(|segment| *segment = (*segment).min(object.segment))
            .or_insert(object.segment);
    }
    let plan = plans
        .gpus
        .get(&gpu)
        .ok_or_else(|| anyhow!("the plan of the GPU vanished"))?;
    for region in &regions {
        let inbox = parts
            .schedulers
            .get(region.scheduler)
            .ok_or_else(|| stopped(region.scheduler))?;
        let at = lowest
            .get(&region.number)
            .map(|&segment| region.start_bytes(segment));
        inbox
            .send(Message::Fence(region.number, at))
            .map_err(|_| stopped(region.scheduler))?;
    }

    // Complete once no region has a releasable segment left below the plan, or the rest of a
    // region is held by an owner no hand over releases, which only the epoch's retirement does.
    // A region whose next segment a foreign owner holds gives nothing more before the epoch
    // retires: no hand over releases that owner.
    let mut blocked: BTreeSet<u8> = cursors
        .iter()
        .filter(|(at, _, next)| {
            next.is_some_and(|segment| {
                holders
                    .get(&(*at, segment))
                    .is_some_and(|found| found.foreign)
            })
        })
        .map(|(at, _, _)| regions[*at].number)
        .collect();
    // A region whose next segment the writable half of its dual arena maps gives nothing more
    // through this plan: no hand over moves the writable half's units off it.
    blocked.extend(lent_cut.iter().copied());
    let complete = regions.iter().all(|region| {
        let floor = region.tail_start.max(1);
        blocked.contains(&region.number)
            || floor >= region.table.len()
            || plan
                .objects
                .iter()
                .filter(|object| object.region == region.number)
                .any(|object| object.segment <= floor)
    });
    let cut_by_foreign = !blocked.is_empty();
    let steps = ordered_steps(
        plans
            .gpus
            .get_mut(&gpu)
            .ok_or_else(|| anyhow!("the plan of the GPU vanished"))?,
    );
    let held: usize = steps.iter().filter(|step| !step.holders.is_empty()).count();
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        need,
        parked,
        objects = steps.len(),
        appended,
        held,
        listed,
        complete,
        cut_by_foreign,
        lends = lends.len(),
        "stated the epoch's release plan to the Storage Server"
    );
    drop(plans);
    report_plan(parts, gpu, steps, complete, lends.into_iter().collect())
}

/// Answers `Event::Release { gpu, command, objects }`: releases the named objects, which no
/// request holds, and reports `command` done.
///
/// # Errors
///
/// An object the plan does not hold, a region whose named objects are not its planned tail, a
/// host that cannot keep the unheld cached blocks, a scheduler that stopped, or a refusal of the
/// Storage Server or a rank.
pub(crate) fn release(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    command: u64,
    objects: &[u64],
) -> Result<()> {
    let serial = Arc::clone(lock(parts.plans).releasing.entry(gpu).or_default());
    let _serial = lock(&serial);

    // Step-page chunks are named apart from the regions' tail segments and released on their
    // own, wherever the plan lists them.
    let (chunks, segments): (Vec<u64>, Vec<u64>) = objects
        .iter()
        .partition(|&&id| handover_steps::is_step_object(id));
    let mut freed = if chunks.is_empty() {
        0
    } else {
        handover_steps::release(parts, gpu, &chunks)?
    };
    let mut by_region: BTreeMap<u8, BTreeSet<usize>> = BTreeMap::new();
    for &id in &segments {
        let (region, segment) = object_parts(id);
        by_region.entry(region).or_default().insert(segment);
    }
    let regions = regions_on(parts, gpu)?;
    for (number, segments) in &by_region {
        let Some(&from) = segments.first() else {
            continue;
        };
        // A segment the region no longer holds was released already, by the release of the same
        // object on another GPU the region spans.
        let Some(region) = regions.iter().find(|region| region.number == *number) else {
            continue;
        };
        if from >= region.table.len() {
            continue;
        }
        let missing: Vec<usize> = (from..region.table.len())
            .filter(|segment| !segments.contains(segment))
            .collect();
        if !missing.is_empty() {
            bail!(
                "the release of region {number} from segment {from} names no segment {missing:?}: \
                 a region gives its tail back from the end"
            );
        }
        freed = freed.saturating_add(release_tail(parts, gpu, region, from)?);
    }
    {
        let mut plans = lock(parts.plans);
        if let Some(plan) = plans.gpus.get_mut(&gpu) {
            plan.objects
                .retain(|object| !objects.contains(&object.id()));
            plan.chunks.retain(|chunk| !objects.contains(&chunk.id()));
            plan.order.retain(|id| !objects.contains(id));
        }
    }
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        command,
        objects = objects.len(),
        freed,
        "released the plan's objects the Storage Server named"
    );
    command_done(parts, gpu, command)
}

/// Releases the segments of `region` from `from` on: demotes the cached blocks no request holds
/// there to the switch's host memory, bounds the region at `from`, which it reaches once the
/// pool's shrink evicted them, and withdraws and releases the segments on every rank. Returns
/// the bytes freed on `gpu`.
fn release_tail(parts: &Parts<'_>, gpu: [u8; 16], region: &Region, from: usize) -> Result<u64> {
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let kept = region.kept_units(from);
    demote_unheld(parts, gpu, region, kept)?;

    let bounded = ask_one(inbox, region.scheduler, |reply| {
        Message::Bound(region.number, kept, None, BoundMode::Wait, reply)
    })?;
    let reached = match bounded {
        Bounded::Reached(units) => units,
        other => bail!(
            "region {} did not reach the {kept} units a release from segment {from} keeps: {other:?}",
            region.number
        ),
    };
    let bounded_mapped = epoch::bounded_mapped_segments(&region.table, region.reserved, reached);

    let _held = parts.binding.restructuring();
    // A planned segment gains no unit of the writable half while the plan stands only as long as
    // the writable half borrows no parked handle of it; one it borrowed since is named here.
    if let Some((_, lent)) = parts.binding.lent_segments(&region.groups, region.number)?
        && let Some((segment, slot)) = lent.iter().find(|(segment, _)| {
            region.table[from..]
                .iter()
                .any(|&(planned, _, _)| planned == *segment)
        })
    {
        bail!(
            "segment {}/{} of region {} that the release names is mapped by slot {slot} of the \
             writable half of its dual arena",
            segment.epoch,
            segment.ordinal,
            region.number
        );
    }
    // What the release starts from: the units the bound reached, and, for a dual arena, how many
    // of this half's handles the other half maps, which a withdrawal of their segments meets.
    let before = parts.binding.dual_layout(&region.groups, region.number)?;
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        region = region.number,
        from,
        segments = region.table.len(),
        kept,
        reached,
        bounded_mapped,
        peer_borrowed = before.map(|layout| layout.peer_borrowed),
        peer_borrowed_floor = before.map(|layout| layout.peer_borrowed_floor),
        borrowed_tail = before.map(|layout| layout.borrowed_tail),
        mapped = before.map(|layout| layout.mapped),
        owned = before.map(|layout| layout.owned),
        "a planned KV tail is withdrawn and released"
    );
    let (released_from, withdrawn) =
        epoch::withdraw_from_reclaim(parts.head, region.index, from, region.retained);
    let first = u32::try_from(released_from).unwrap_or(u32::MAX);
    let layout = parts.binding.dual_layout(&region.groups, region.number)?;
    let keep_owned = layout.map_or(first, |layout| {
        layout.safe_keep_owned(first, bounded_mapped)
    });
    parts.binding.release_segments_bounded(
        &region.groups,
        region.number,
        keep_owned,
        bounded_mapped,
    )?;
    let _ = parts.binding.release_free_slabs_for_gpu(gpu, u64::MAX);
    parts
        .binding
        .place_peers(parts.head, Some(&region.groups))?;
    // A dual arena's writable half places its pages in the free units the release left.
    if let Some(layout) = layout
        && let Some(pool) = parts
            .binding
            .dual_pool_units_versioned(&region.groups, region.number)?
    {
        let _ = inbox.send(Message::PoolFree(
            layout.peer_region,
            pool.free_units,
            pool.version,
        ));
    }
    withdrawn.context("withdrawing the released KV tail segments")?;
    Ok((released_from..region.table.len())
        .map(|segment| region.segment_bytes(segment))
        .sum())
}

/// Demotes the published blocks no request holds past `kept` units of `region` to the switch's
/// host memory, so the shrink that releases them drops none: resolves the tail's pages to blocks
/// by address, counts the host copies they need (`Message::TailDemand`), grows the switch's host
/// regions by exactly that and has the scheduler store and evict them (`Message::DemoteUnheld`).
fn demote_unheld(parts: &Parts<'_>, gpu: [u8; 16], region: &Region, kept: u32) -> Result<()> {
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let pages = ask_one(inbox, region.scheduler, |reply| {
        Message::TailPages(region.number, kept, reply)
    })?;
    if pages.offsets.is_empty() {
        return Ok(());
    }
    let blocks: Arc<[storage::protocol::CachedBlock]> =
        parts.head.cached_blocks(&region.name, pages)?.into();
    if blocks.is_empty() {
        return Ok(());
    }
    let demand = ask_one(inbox, region.scheduler, |reply| {
        Message::TailDemand(Arc::clone(&blocks), reply)
    })?;
    grow_host(parts, gpu, (region.scheduler, region.number), &[], &demand)?;
    let demoted = ask_one(inbox, region.scheduler, |reply| {
        Message::DemoteUnheld(region.number, Arc::clone(&blocks), reply)
    })?;
    if let Some(failure) = &demoted.unkept {
        bail!(
            "the host could not keep the cached blocks no request holds past unit {kept} of region \
             {}: {failure}",
            region.number
        );
    }
    Ok(())
}

/// Grows the switch's host regions so that they take `units[class]` more blocks of each context
/// class for the scheduler `scheduler`, whose region `number` reports the blocks its host tier
/// holds; `occupied[class]` more units hold the private pages of earlier swap-outs.
fn grow_host(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    (scheduler, number): (usize, u8),
    occupied: &[u32],
    units: &[u32],
) -> Result<()> {
    if units.iter().all(|&count| count == 0) {
        return Ok(());
    }
    let inbox = parts
        .schedulers
        .get(scheduler)
        .ok_or_else(|| stopped(scheduler))?;
    let mut tail = ask_one(inbox, scheduler, |reply| {
        Message::InspectTail(number, u32::MAX, reply)
    })?;
    if tail.hosted_by_class.len() < occupied.len() {
        tail.hosted_by_class.resize(occupied.len(), 0);
    }
    for (hosted, &more) in tail.hosted_by_class.iter_mut().zip(occupied) {
        *hosted = hosted.saturating_add(more);
    }
    let info = reclaim::gpu_reclaim_info(parts.head, parts.binding, gpu)?;
    let never = || false;
    let host = HostContext {
        schedulers: parts.schedulers,
        head: parts.head,
        binding: parts.binding,
        switch_host: parts.switch_host,
        config: parts.config,
        gpu,
        host_link_bps: info.host_link_bytes_per_second,
        is_cancelled: &never,
    };
    let missing = ensure_switch_host_attached(&host, &tail.hosted_by_class, units)?;
    if missing > 0 {
        bail!("the host lacks {missing} bytes to keep the KV the hand over moves there");
    }
    Ok(())
}

/// Answers `Event::Hand { gpu, command, request }`: hands `request` over to the deployment's
/// other epoch and reports `command` done once it holds nothing in this epoch's device memory.
///
/// # Errors
///
/// No scheduler that holds the request, a host that cannot keep its KV, a refusal of the pool, or
/// a scheduler that stopped.
pub(crate) fn hand(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    command: u64,
    request: RequestKey,
) -> Result<()> {
    // A session opened in an interface older than the swap-out cannot move a lent owner to the
    // host: the request is not lent at all then, and the command fails with the reason.
    let (open, opened) = epoch::session(parts.head)?;
    let agreed = open
        .versions()
        .and_then(|offered| opened.agreed_version(offered));
    if agreed.is_none_or(|version| version < SWAP_OUT) {
        bail!(
            "the epoch's buffer pool session speaks version {agreed:?} of its interface, which \
             cannot swap a lent owner out (from version {SWAP_OUT})"
        );
    }
    let known = lock(parts.plans)
        .gpus
        .get(&gpu)
        .and_then(|plan| plan.holders.get(&request).copied());
    // The scheduler that reported the request as a holder, or else each in turn.
    let order: Vec<usize> = match known {
        Some(scheduler) => vec![scheduler],
        None => (0..parts.schedulers.len()).collect(),
    };
    for scheduler in order {
        let inbox = parts
            .schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        let (reply, replies) = crossbeam_channel::bounded(2);
        inbox
            .send(Message::Hand(request, reply))
            .map_err(|_| stopped(scheduler))?;
        // One swap-out at a time per epoch: each grows the switch's host region by exactly the
        // units it takes beside what the region holds when it starts.
        let swapping = Arc::clone(&lock(parts.plans).swapping);
        let _swapping = lock(&swapping);
        let (units, occupied) = match receive(replies.clone())?.ok_or_else(|| stopped(scheduler))? {
            Handed::Absent => continue,
            Handed::Done => {
                return command_done(parts, gpu, command);
            }
            Handed::Failed(reason) => return Err(anyhow!(reason)),
            Handed::Lent { units, occupied } => (units, occupied),
        };
        let region = regions_on(parts, gpu)?
            .into_iter()
            .find(|region| region.scheduler == scheduler)
            .map(|region| region.number)
            .ok_or_else(|| anyhow!("scheduler {scheduler} holds no KV region on the GPU"))?;
        grow_host(parts, gpu, (scheduler, region), &occupied, &units)?;
        inbox
            .send(Message::SwapOut(request))
            .map_err(|_| stopped(scheduler))?;
        return match receive(replies)?.ok_or_else(|| stopped(scheduler))? {
            Handed::Done => {
                tracing::info!(
                    gpu = %platform::DeviceUuid(gpu),
                    command,
                    origin = request.origin,
                    number = request.request,
                    "handed a request over to the deployment's other epoch"
                );
                command_done(parts, gpu, command)
            }
            Handed::Failed(reason) => Err(anyhow!(reason)),
            other => Err(anyhow!("an unexpected answer to a swap-out: {other:?}")),
        };
    }
    // No scheduler holds the request: it ended, so it holds nothing.
    command_done(parts, gpu, command)
}

/// States the plan of `gpu` to the Storage Server that owns it: this host's, or a peer's.
fn report_plan(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    steps: Vec<ReleaseStep>,
    complete: bool,
    lends: Vec<RequestKey>,
) -> Result<()> {
    if parts
        .binding
        .report_peer_release_plan(gpu, &steps, complete, &lends)?
    {
        return Ok(());
    }
    parts.head.release_plan(gpu, steps, complete, lends)
}

/// Reports `command` on `gpu` done to the Storage Server that owns the GPU.
fn command_done(parts: &Parts<'_>, gpu: [u8; 16], command: u64) -> Result<()> {
    if parts.binding.report_peer_command_done(gpu, command)? {
        return Ok(());
    }
    parts.head.command_done(gpu, command)
}

/// Reports to the Storage Server that owns `gpu` that a hand over command failed with `error`:
/// it refuses the demands waiting on this epoch with the cause, so none waits for an answer that
/// never comes.
pub(crate) fn report_failed(parts: &Parts<'_>, gpu: [u8; 16], error: &anyhow::Error) {
    let reason = format!("{error:#}");
    tracing::error!(gpu = %platform::DeviceUuid(gpu), %reason, "a hand over command failed");
    if let Err(report) = reclaim::report_reclaim_failed(parts.head, parts.binding, gpu, &reason) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            error = %report,
            "reporting the failed hand over command to the Storage Server failed"
        );
    }
}

/// Answers `Event::LiftReclaim { gpu }` for the plans: the epoch is no longer leaving on `gpu`.
/// Its plan is forgotten, and once no GPU has one, every fence is lifted and the terminals of the
/// requests handed over are sent (`Message::Unfence`).
pub(crate) fn lift(schedulers: &[Sender<Message>], plans: &Mutex<Plans>, gpu: [u8; 16]) {
    let mut plans = lock(plans);
    plans.gpus.remove(&gpu);
    plans.releasing.remove(&gpu);
    if plans.gpus.is_empty() {
        for inbox in schedulers {
            let _ = inbox.send(Message::Unfence);
        }
    }
}

#[cfg(test)]
mod tests {
    use storage::runtime::GroupId;

    use super::*;

    fn segment(region: u8, segment: usize, holders: &[u64]) -> Object {
        Object {
            region,
            segment,
            bytes: 100,
            holders: holders
                .iter()
                .map(|&request| (RequestKey { origin: 1, request }, false))
                .collect(),
        }
    }

    fn chunk(group: u8, chunk: u32, holders: &[u64]) -> StepObject {
        StepObject::new(
            GroupId(group),
            chunk,
            200,
            holders
                .iter()
                .map(|&request| RequestKey { origin: 1, request })
                .collect(),
        )
    }

    /// A plan states its step-page chunks of no chain beside the regions' tail segments, each
    /// chunk with the requests whose rows lie in it; a later plan states the objects that remain
    /// in the order it first listed them, leaves out the chunks a release took wherever they
    /// stood, and appends what it lists for the first time.
    #[test]
    fn a_later_plan_keeps_the_remaining_objects_in_order_and_appends_new_chunks() {
        let mut plan = GpuPlan {
            objects: vec![segment(2, 5, &[7])],
            chunks: vec![chunk(0, 1, &[]), chunk(0, 3, &[8, 9])],
            ..GpuPlan::default()
        };
        let first = ordered_steps(&mut plan);
        let names: Vec<u64> = first.iter().map(|step| step.object).collect();
        assert_eq!(names, plan.order);
        assert_eq!(first[0].chain, Some(2));
        assert_eq!(first[1].chain, None);
        assert!(first[1].holders.is_empty());
        assert_eq!(first[2].chain, None);
        assert_eq!(
            first[2]
                .holders
                .iter()
                .map(|holder| holder.request.request)
                .collect::<Vec<_>>(),
            vec![8, 9]
        );

        // Chunk 1 was released; a new tail segment and a new chunk are listed.
        plan.chunks.retain(|object| object.id() != names[1]);
        plan.objects.push(segment(2, 4, &[]));
        plan.chunks.push(chunk(1, 0, &[]));
        let later = ordered_steps(&mut plan);
        let later_names: Vec<u64> = later.iter().map(|step| step.object).collect();
        assert_eq!(&later_names[..2], &[names[0], names[2]]);
        assert_eq!(later_names.len(), 4);
        assert!(!later_names.contains(&names[1]));
    }
}
