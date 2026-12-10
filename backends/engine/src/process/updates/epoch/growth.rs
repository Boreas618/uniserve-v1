//! Incremental KV storage growth, segment fitting, warm settling, and quota grants/withdrawals.

use std::collections::{BTreeSet, HashMap};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::Sender;
use storage::Segment;
use storage::runtime::GroupId;

use super::dual_arena::{
    dual_mutable_regions, dual_pairs, map_parked_owned_after_grow, sync_dual_rw_demand,
};
use super::rpc::{
    ask_resizes, device_regions, groups_of, index_of, kv_regions, mapped_units, reached,
    scheduler_of, session, stopped,
};
use crate::process::topology::binding::WeightBinding;
use crate::scheduler::Message;
use crate::storage::client::StorageClient;
use crate::storage::pool::info::CacheTable;

/// Maximum segments per region created in one live grow round: [`SplitRestore::run`] creates
/// segments off worker threads in `<= 8`-segment serialized slices with `4 * dt` closed-loop
/// quiet windows, so 16-segment rounds (2 slices/rank) keep each `Lane::Serial` occupancy brief
/// while regrowing tens of GiB cleanly at <= 20% GPU/RM duty cycle.
pub(crate) const MAX_GROW_ROUND: u32 = 16;

/// Executes one incremental grow round of at most `round` segments per region: updates exact live
/// `kv_rw` demand first, creates fitting segments (`kv_rw` prioritized before `kv_ro`), maps any
/// newly parked `free_slots` handles back into their owning subregion (so `Grow` never hoards
/// thousands of unmapped zombie segments in `free_slots`), grants segmented regions, and resizes
/// schedulers. Returns `(created, reached)`.
pub(crate) fn grow_round(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    round: u32,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<(usize, Vec<(u8, u32)>)> {
    // Re-evaluate contiguous segment grants fresh on each round so a transient `"is free or in a
    // region"` overlap while another session drains or shrinks never freezes `BufferPool::mapped`
    // for the rest of the engine's lifetime.
    blocked_grants.clear();
    sync_dual_rw_demand(schedulers, head, binding)?;
    let created = create_fitting_with_blocked(head, binding, None, Some(round), blocked_grants)?;
    if created > 0 {
        map_parked_owned_after_grow(head, binding, blocked_grants)?;
    }
    // Expand trailing chunked step pages only AFTER KV segments and only on solo GPUs
    // (`room.elsewhere == 0` enforced inside `WeightBinding::grow_step_pages`) so coexisting
    // epochs keep step pages demand-paged and leave full HBM headroom for KV cache.
    let step_mapped = binding.grow_step_pages()? as usize;
    let reached = grow_regions(schedulers, head, binding)?;
    Ok((created + step_mapped, reached))
}

/// Grows the engine's regions into the memory its GPUs' quotas hold now (`Promote { grow }`,
/// `ResizeCache { Grow }`): the ranks of each region of the KV planes create as many of the
/// segments they gave back as their quotas and devices have room for, the head grants them, and
/// every scheduler resizes its regions to the units the session states of them ([`grow_regions`]),
/// which each reaches as far as its space's free ranges go. Returns each region's number with the
/// units it reached.
///
/// The regions grow in rounds, each creating at most twice the segments per region of the round
/// before, from one, and resizing the schedulers' regions after it, until a round creates none.
/// The driver creates a segment's parts one at a time (one allocation per column of each plane,
/// some 6,000 for a 64-segment region of a data-parallel rank of a 48-layer model, which take
/// seconds), and the ranks of one process create no faster at once than one after another, so a
/// grow that created each region whole before resizing any left every region without units
/// until the last was created: a promotion of an engine whose drain gave all its memory back, a
/// rollback's, admitted nothing for as long. Rounds give every region units within the first,
/// and double what each holds every round after, in as many rounds as the bits of its count.
///
/// # Errors
///
/// A rank's failure or refusal, the Storage Server's refusal of a grant, or a scheduler that
/// stopped.
///
pub(crate) fn grow(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    // The regions below their numbering grow while the rounds run: a request they cannot hold
    // yet waits for them, and is decided once the grow ended ([`state_growth`]).
    state_growth(schedulers, head, binding, true)?;
    let grown = (|| -> Result<Vec<(u8, u32)>> {
        let mut round = 1_u32;
        let mut blocked_grants: BTreeSet<usize> = BTreeSet::new();
        loop {
            let (created, reached) =
                grow_round(schedulers, head, binding, round, &mut blocked_grants)?;
            if created == 0 {
                return Ok(reached);
            }
            round = round.saturating_mul(2).min(MAX_GROW_ROUND);
        }
    })();
    let stated = state_growth(schedulers, head, binding, false);
    let reached = grown?;
    stated?;
    Ok(reached)
}

pub(crate) fn state_growth(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    growing: bool,
) -> Result<()> {
    let regions: Vec<(usize, u8, u32, u32, Vec<GroupId>, bool)> = {
        let (open, opened) = session(head)?;
        let pairs = dual_pairs(&open, &opened);
        kv_regions(&open)
            .into_iter()
            .filter_map(|index| {
                let stated = open.regions.get(index)?;
                let &(number, _) = opened.regions.get(index)?;
                let scheduler = scheduler_of(&open, &opened, number).ok()?;
                let numbered = stated.limit.saturating_sub(stated.reserved);
                let serves = stated.units.min(numbered);
                let is_dual = pairs
                    .iter()
                    .any(|&(_, rw, ro, _)| number == rw || number == ro);
                let fallback_held = if is_dual {
                    if let Some(&(_, rw_num, ro_num, _)) = pairs
                        .iter()
                        .find(|&&(_, rw, ro, _)| number == rw || number == ro)
                    {
                        let peer_num = if number == rw_num { ro_num } else { rw_num };
                        let own_held = mapped_units(stated.reserved, opened.segments.get(index));
                        let peer_held = index_of(&opened, peer_num).ok().map_or(0, |peer_idx| {
                            let peer_reserved = open
                                .regions
                                .get(peer_idx)
                                .map_or(0, |region| region.reserved);
                            mapped_units(peer_reserved, opened.segments.get(peer_idx))
                        });
                        if own_held == 0 && peer_held > 0 {
                            serves
                        } else {
                            own_held.saturating_add(peer_held)
                        }
                    } else {
                        mapped_units(stated.reserved, opened.segments.get(index))
                    }
                } else {
                    mapped_units(stated.reserved, opened.segments.get(index))
                };
                Some((
                    scheduler,
                    number,
                    fallback_held,
                    serves,
                    groups_of(&open, index),
                    is_dual,
                ))
            })
            .collect()
    };

    for (scheduler, number, fallback_held, serves, groups, is_dual) in regions {
        let held = if is_dual
            && let Some((ro_units, rw_units, free_units, _)) =
                binding.dual_pool_units(&groups, number)?
        {
            ro_units.saturating_add(rw_units).saturating_add(free_units)
        } else {
            fallback_held
        };
        let outstanding = held < serves
            && (growing
                || binding
                    .device_rooms(&groups, number)?
                    .iter()
                    .any(|(_, room, _)| room.elsewhere > 0));
        let inbox = schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        inbox
            .send(Message::Growing(number, outstanding.then_some(serves)))
            .map_err(|_| stopped(scheduler))?;
    }
    Ok(())
}

/// The ranks' side of a grow ([`grow`]) and of a warm start: the ranks of each device region of
/// the KV planes create as many of the segments they gave back as their quotas and devices have
/// room for, every rank up to the same segment ([`WeightBinding::grow_segments`]), and the head
/// grants them. A start creates only its regions' fewest segments before its warm-up, so what it
/// creates here, once its graphs are instantiated and its warm processes reserved
/// ([`settle_warm`]), is the rest of its cache; a relaunch, which created none past the memory its
/// lost predecessor left, creates here what its quota holds past it once its warm process has
/// taken that predecessor's reservation over.
///
/// `arena` is the bytes a deployment states each rank's device arena takes
/// (`kv_cache_config.arena_bytes`) when a start creates its regions: such a region is created
/// whole, and refused, naming the stated bytes and the warm processes of this process's ranks, when a rank's quota cannot hold what
/// it gave back even as the epochs it starts beside drain (`Room::elsewhere`); what those epochs
/// hold now it grows into by `Grow` as they drain. `limit` caps the segments each region creates
/// past the most any of its ranks holds, a round of a grow's ([`grow`]); `None` creates every one
/// that fits. Returns the segments the
/// head granted, over every region.
///
/// # Errors
///
/// A stated arena the quota cannot hold, a rank's failure or refusal, or the Storage
/// Server's refusal of a grant.
pub(crate) fn create_fitting(
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
) -> Result<usize> {
    let mut blocked_grants = BTreeSet::new();
    create_fitting_with_blocked(head, binding, arena, limit, &mut blocked_grants)
}

pub(super) fn create_fitting_with_blocked(
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
    limit: Option<u32>,
    blocked_grants: &mut BTreeSet<usize>,
) -> Result<usize> {
    /// Maximum immediate retries for an auto-sized (`arena.is_none()`) batch if concurrent GPU
    /// allocations shrink available quota between `fitting_segments` and `create_segments`.
    const QUOTA_RETRIES: usize = 2;
    /// Maximum retries with `TRANSIENT_BACKOFF` when an unsplit startup/wake grow
    /// (`limit.is_none()`) hits a transient Storage Server deferral caused by an active GPU
    /// measurement window (e.g., `TransferServer` retaining its CUDA primary context after its
    /// idle grace) or active derivation.
    const TRANSIENT_RETRIES: usize = 25;
    const TRANSIENT_BACKOFF: std::time::Duration = std::time::Duration::from_millis(200);

    let grow_with_retries = |groups: &[GroupId],
                             number: u8,
                             name: &str,
                             batch_limit: Option<u32>|
     -> Result<
        Option<Vec<Option<crate::storage::pool::info::CacheTable>>>,
    > {
        let mut quota_attempt = 0;
        let mut transient_attempt = 0;
        loop {
            match binding.grow_segments(groups, number, batch_limit) {
                Ok(tables) => return Ok(tables),
                Err(error)
                    if limit.is_none()
                        && transient_attempt < TRANSIENT_RETRIES
                        && is_transient_deferral(&error) =>
                {
                    transient_attempt += 1;
                    tracing::info!(
                        region = %name,
                        attempt = transient_attempt,
                        %error,
                        "waiting for transient GPU measurement window or derivation before retrying grow"
                    );
                    std::thread::sleep(TRANSIENT_BACKOFF);
                }
                Err(error)
                    if arena.is_none()
                        && quota_attempt < QUOTA_RETRIES
                        && is_quota_refusal(&error) =>
                {
                    quota_attempt += 1;
                    tracing::info!(
                        region = %name,
                        attempt = quota_attempt,
                        %error,
                        "re-reading exact GPU quota after concurrent quota refusal during grow"
                    );
                }
                Err(error) => return Err(error.into()),
            }
        }
    };

    struct GrowCandidate {
        index: usize,
        number: u8,
        name: String,
        groups: Vec<GroupId>,
        is_primary: bool,
        held: u32,
        budget: u32,
    }

    let regions = device_regions(head)?;
    let (open, _) = session(head)?;
    let dual_mutable = dual_mutable_regions(&open);
    let primary_regions: BTreeSet<usize> = open
        .groups
        .iter()
        .flat_map(|group| group.regions.iter())
        .filter_map(|regions| regions.first().map(|&region| usize::from(region)))
        .collect();
    let mut ranked: Vec<GrowCandidate> = Vec::with_capacity(regions.len());
    let mut min_unfilled_primary: HashMap<Vec<GroupId>, u32> = HashMap::new();
    for (index, number, name, groups) in regions {
        let is_primary = primary_regions.contains(&index);
        let (held, budget) = if limit.is_some() {
            let tables = binding.segment_tables(&groups, number)?;
            let held = tables
                .iter()
                .flatten()
                .map(|table| table.held)
                .min()
                .unwrap_or(0);
            let budget = tables
                .iter()
                .flatten()
                .map(|table| table.segments.len() as u32)
                .min()
                .unwrap_or(0);
            if is_primary && held < budget {
                min_unfilled_primary
                    .entry(groups.clone())
                    .and_modify(|min_h| *min_h = (*min_h).min(held))
                    .or_insert(held);
            }
            (held, budget)
        } else {
            (0, 0)
        };
        ranked.push(GrowCandidate {
            index,
            number,
            name,
            groups,
            is_primary,
            held,
            budget,
        });
    }
    if limit.is_some() {
        // Fund primary (`kv_rw`) arenas first whenever they still have uncreated budget so active
        // decodes and cross-layout `Import` destinations never starve behind `kv_ro`.
        ranked.sort_by_key(|c| (!c.is_primary, c.held));
    }

    let mut grew_groups: BTreeSet<Vec<GroupId>> = BTreeSet::new();
    let mut progress = 0;
    for GrowCandidate {
        index,
        number,
        name,
        groups,
        is_primary,
        held,
        budget,
    } in ranked
    {
        // During incremental `epoch::grow` (`limit.is_some()`), when a read-only subregion
        // (`!is_primary`, i.e. `kv_ro`) is already ahead of a lagging primary subregion (`kv_rw`)
        // on the same worker groups that grew in this round, defer `kv_ro` until `kv_rw` catches
        // up. Never defer `kv_rw` behind `kv_ro`.
        if limit.is_some()
            && !is_primary
            && held < budget
            && min_unfilled_primary
                .get(&groups)
                .is_some_and(|&min_h| held > min_h)
            && grew_groups.contains(&groups)
        {
            continue;
        }
        let unsegmented = dual_mutable.contains(&index);
        // On an unsplit batch (`limit.is_none()`, i.e. startup settle or wake), prime one segment
        // first so every local and peer `TransferServer` retains its CUDA context and settles
        // exact `Item::TransferContext` before `fitting_segments` sizes the remaining segments.
        if limit.is_none()
            && let Some(tables) = grow_with_retries(&groups, number, &name, Some(1))?
        {
            binding.place_peers(head, Some(&groups))?;
            let granted = if unsegmented {
                0
            } else {
                grant_held_with_blocked(head, index, &tables, blocked_grants)?
            };
            progress += granted.max(1);
        }
        if let Some(bytes) = arena {
            whole(binding, &groups, number, (&name, bytes))?;
        }
        let tables = grow_with_retries(&groups, number, &name, limit)?;
        let Some(tables) = tables else {
            // During post-promotion/post-lift `epoch::grow` (`limit.is_some()`), a segmented
            // region whose ranks already hold their full segment budget may still have mapped
            // segments missing from the Storage Server's segment table. Re-grant them contiguously
            // without allocating new rank segments. Epoch-private `MutableArena` (`kv_rw`) is
            // unsegmented and never enters `BufferPool::segments`.
            if limit.is_some() && !unsegmented {
                let tables = binding.segment_tables(&groups, number)?;
                let granted = grant_held_with_blocked(head, index, &tables, blocked_grants)?;
                if granted > 0 {
                    progress += granted;
                    tracing::info!(
                        region = %name,
                        granted,
                        "re-granted already-mapped segments to the Storage Server"
                    );
                }
            }
            continue;
        };
        // Where the peers' ranks keep the created units is stated before they are granted.
        binding.place_peers(head, Some(&groups))?;
        let granted = if unsegmented {
            0
        } else {
            grant_held_with_blocked(head, index, &tables, blocked_grants)?
        };
        grew_groups.insert(groups.clone());
        // Pre-map newly parked dual-arena free-pool segments into `Mutable` (up to its warm
        // target) and `Immutable` (the remainder) right after both startup (`limit.is_none()`)
        // and post-switch `epoch::grow` (`limit.is_some()`) rounds so freed HBM from a retiring
        // predecessor is immediately usable by `grow_regions` without waiting for shortage relief.
        if let Some((_, _, free, _)) = binding.dual_pool_units(&groups, number)?
            && free > 0
            && binding.premap_dual_buffers(&groups, number)?.is_some()
        {
            binding.place_peers(head, Some(&groups))?;
        }
        progress += granted.max(1);
        tracing::info!(
            region = %name,
            granted,
            unsegmented,
            "the ranks created the segments their quotas hold"
        );
    }
    Ok(progress)
}

/// Synchronizes `head`'s local cached segment tables (`opened.segments`) to the segments every
/// rank actually mapped after `open_ranks` (for example after `pre_reclaim` shrank a shared
/// `ImmutableArena` table between `Open` and `Arena::open`). Releases any excess tail segments on
/// ranks that mapped further than a peer rank so every rank agrees on the same prefix.
pub(crate) fn sync_mapped_tables(head: &StorageClient, binding: &WeightBinding) -> Result<()> {
    let regions = device_regions(head)?;
    let dual_mutable = dual_mutable_regions(&session(head)?.0);
    for (index, number, name, groups) in regions {
        let tables = binding.segment_tables(&groups, number)?;
        let Some(min_held) = tables.iter().flatten().map(|table| table.held).min() else {
            continue;
        };
        let max_held = tables
            .iter()
            .flatten()
            .map(|table| table.held)
            .max()
            .unwrap_or(min_held);
        if min_held < max_held {
            binding.release_segments(&groups, number, min_held)?;
            binding.place_peers(head, Some(&groups))?;
        }
        if dual_mutable.contains(&index) {
            continue;
        }
        let truncated = {
            let (_, opened) = session(head)?;
            let Some(local) = opened.segments.get(index) else {
                continue;
            };
            if local.len() <= min_held as usize {
                None
            } else {
                Some(local[..min_held as usize].to_vec())
            }
        };
        if let Some(entries) = truncated {
            tracing::info!(
                region = %name,
                mapped = entries.len(),
                "trimmed head's cached segment table to the segments the ranks actually mapped"
            );
            head.set_local_table(&name, entries);
        }
    }
    Ok(())
}

/// Whether `error` is a Storage Server `ErrorKind::Quota` refusal (locally typed or relayed over
/// a peer link).
fn is_quota_refusal(error: &crate::worker::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(storage::Error::Server {
            kind: storage::protocol::ErrorKind::Quota,
            ..
        }) = current.downcast_ref::<storage::Error>()
        {
            return true;
        }
        source = current.source();
    }
    matches!(
        error,
        crate::worker::Error::Transport {
            source: None,
            what,
        } if what.contains("quota") || what.contains("Quota")
    )
}

/// Whether `error` is a transient Storage Server deferral (`ErrorKind::Quota`) caused by an
/// in-flight GPU measurement window or active derivation rather than insufficient GPU room.
/// Matches both locally typed `ErrorKind::Quota` errors and peer-relayed transport messages.
fn is_transient_deferral(error: &crate::worker::Error) -> bool {
    let text = error.to_string();
    text.contains("deferred while")
        && (text.contains("measurement window") || text.contains("active derivation"))
}

/// Settles a start's memory once its ranks are warm, here and on every peer: the ranks
/// instantiate their graphs, the warm processes are reserved in their GPUs' quotas, and only then
/// does the KV cache take the quota past the fewest segments the start created before its
/// warm-up (`ModelRunner::divide`). Every start settles before it reports `Parked` or serves,
/// so its promotion admits at once.
///
/// Any GPU shortfall during graph instantiation or process reservation is handled directly by the
/// Storage Server's non-blocking reclaim queue (`Event::Reclaim` / temporary switch-time host
/// offload on any predecessor epoch).
///
/// # Errors
///
/// A driver that refuses an instantiation, a quota that refuses the reservation, or a stated arena
/// the quota cannot hold.
pub(crate) fn settle_warm(
    head: &StorageClient,
    binding: &WeightBinding,
    arena: Option<u64>,
) -> Result<()> {
    binding
        .instantiate_graphs()
        .context("instantiating the warm-up's graphs")?;
    binding
        .reserve_serving()
        .context("reserving the warm processes in their GPUs' quotas")?;
    import_shared_segments(head, binding)
        .context("importing deferred shared predecessor KV segments")?;
    sync_mapped_tables(head, binding)?;
    create_fitting(head, binding, arena, None)?;
    // Expand trailing chunked step pages only AFTER KV segments and only on solo GPUs
    // (`room.elsewhere == 0`): cold starts already mapped all chunks in `Arena::open`, while
    // coexisting/replacing epochs stay demand-paged until their predecessor retires.
    binding
        .grow_step_pages()
        .context("expanding chunked VMM step pages for warm serving")?;
    if arena.is_none() {
        raise_stated_units_to_mapped(head, binding)?;
    }
    Ok(())
}

/// When no explicit `kv_cache_config.arena_bytes` cap was stated, ensures each device KV region's
/// local `stated.units` covers every segment this engine's ranks actually map (for example, on
/// same-epoch rollback where startup `divide` saw the epoch's own existing shared `kv_ro`
/// segments deducted from `alone` and under-split `stated.units`).
fn raise_stated_units_to_mapped(head: &StorageClient, binding: &WeightBinding) -> Result<()> {
    let updates: Vec<(usize, u32)> = {
        let (open, opened) = session(head)?;
        let dual_mutable = dual_mutable_regions(&open);
        let mut out = Vec::new();
        for index in kv_regions(&open) {
            let (Some(stated), Some(&(number, _))) =
                (open.regions.get(index), opened.regions.get(index))
            else {
                continue;
            };
            let mapped = if dual_mutable.contains(&index) {
                let groups = groups_of(&open, index);
                match binding.dual_pool_units(&groups, number)? {
                    Some((_, rw_units, _, _)) => rw_units,
                    None => mapped_units(stated.reserved, opened.segments.get(index)),
                }
            } else {
                mapped_units(stated.reserved, opened.segments.get(index))
            };
            if mapped > stated.units {
                out.push((index, mapped));
            }
        }
        out
    };
    for (index, mapped) in updates {
        head.set_region_units(index, mapped)?;
    }
    Ok(())
}

/// Zero-copy imports any predecessor-owned retained KV segments whose mapping was deferred past
/// `Arena::open` so the predecessor could reclaim unshared tail segments while `step_pages`,
/// `Slots`, warm-up, graph instantiation, and process reservation settled.
fn import_shared_segments(head: &StorageClient, binding: &WeightBinding) -> Result<()> {
    let (epoch, dual_mutable) = {
        let open = session(head)?.0;
        (open.epoch, dual_mutable_regions(&open))
    };
    let regions = device_regions(head)?;
    for (index, number, name, groups) in regions {
        if dual_mutable.contains(&index) {
            continue;
        }
        let tables = binding.segment_tables(&groups, number)?;
        let held = tables.iter().flatten().map(|table| table.held).min();
        let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) else {
            continue;
        };
        let server_table = head.server_segments(&name)?;
        let mut import_to = held as usize;
        while import_to < server_table.len() && import_to < table.segments.len() {
            let expected = table.segments[import_to];
            if expected.epoch == epoch {
                break;
            }
            let stated = Segment {
                epoch: expected.epoch,
                ordinal: expected.ordinal,
            };
            if server_table[import_to].0 != stated {
                break;
            }
            import_to += 1;
        }
        if import_to > held as usize {
            binding.import_segments(
                &groups,
                number,
                u32::try_from(import_to).unwrap_or(u32::MAX),
            )?;
            binding.place_peers(head, Some(&groups))?;
        }
    }
    Ok(())
}

/// Refuses a device region `name` (numbered `number`) of a deployment that states an arena of
/// `bytes` bytes whose ranks, those of the worker groups `groups`, cannot hold every segment
/// they gave back: what the deployment's quota
/// of a rank's GPU and its device have room for, with what other epochs of the deployment hold
/// there, which returns as they drain ([`create_fitting`]).
///
/// # Errors
///
/// The refusal, naming the stated arena, the bytes the given-back segments take on the rank's GPU, its
/// room, and the warm processes this process's ranks reserved; a rank's failure to state its
/// segments or its room.
fn whole(
    binding: &WeightBinding,
    groups: &[GroupId],
    number: u8,
    (name, stated): (&str, u64),
) -> Result<()> {
    // Every rank of a region holds the same segments; the units given back are the most any
    // rank's table leaves uncreated.
    let given_back: u64 = binding
        .segment_tables(groups, number)?
        .iter()
        .flatten()
        .map(|table| {
            table
                .segments
                .iter()
                .skip(table.held as usize)
                .map(|segment| u64::from(segment.units))
                .sum()
        })
        .max()
        .unwrap_or(0);
    if given_back == 0 {
        return Ok(());
    }

    for (gpu, room, unit_bytes) in binding.device_rooms(groups, number)? {
        let needed = given_back.saturating_mul(unit_bytes);
        if room.holds(needed, room.elsewhere) {
            continue;
        }
        let processes: Vec<String> = binding
            .warm_processes()
            .into_iter()
            .map(|(device, bytes)| format!("{bytes} bytes on device {}", device.0))
            .collect();
        let gpu: String = gpu.iter().map(|byte| format!("{byte:02x}")).collect();
        bail!(
            "kv_cache_config.arena_bytes = {stated} does not fit beside the warm process: \
             region {name} needs {needed} more bytes on GPU {gpu}, whose quota leaves {} and \
             whose device has {} free, with {} that other epochs hold; the warm processes of \
             this process's ranks hold {}",
            room.quota,
            room.free,
            room.elsewhere,
            if processes.is_empty() {
                "nothing reserved".to_owned()
            } else {
                processes.join(", ")
            }
        );
    }
    Ok(())
}

/// Withdraws the segments of the session's region at `index` from position `first` of its
/// segment table on, the last first, so that what is withdrawn is always the table's tail.
/// Returns the position of the lowest segment withdrawn (the table's length when none was), from
/// which the ranks release them, and the first refusal, which leaves that segment and the ones
/// below it in the table: the Storage Server refuses a segment a region holds a unit of.
pub(in crate::process::updates) fn withdraw_from(
    head: &StorageClient,
    index: usize,
    first: usize,
) -> (usize, Result<()>) {
    withdraw_from_reclaim(head, index, first, true)
}

pub(in crate::process::updates) fn withdraw_from_reclaim(
    head: &StorageClient,
    index: usize,
    first: usize,
    retained: bool,
) -> (usize, Result<()>) {
    let (name, table) = match session(head) {
        Ok((open, opened)) => (
            open.regions.get(index).map(|region| region.name.clone()),
            opened.segments.get(index).cloned().unwrap_or_default(),
        ),
        Err(error) => return (0, Err(error)),
    };
    let Some(name) = name else {
        return (table.len(), Ok(()));
    };
    if first >= table.len() {
        return (table.len(), Ok(()));
    }
    let mut server_table = match head.server_segments(&name) {
        Ok(live) => live,
        Err(error) => return (table.len(), Err(error)),
    };

    let mut from = table.len();
    for at in (first..table.len()).rev() {
        let Some(&(segment, _, _)) = table.get(at) else {
            break;
        };
        if server_table
            .last()
            .is_some_and(|&(tail, _, _)| tail == segment)
        {
            if let Err(refusal) = head.withdraw(&name, segment) {
                return (from, Err(refusal));
            }
            server_table.pop();
            from = at;
        } else if !retained || !server_table.iter().any(|&(other, _, _)| other == segment) {
            // Either already absent from the Storage Server table or an own-epoch MutableArena
            // segment sitting below another epoch's tail: drop only from this head's local table
            // so the rank still frees its own column-3 storage without punching a hole in the
            // server table.
            head.remove_local_segment(&name, segment);
            from = at;
        } else {
            break;
        }
    }
    (from, Ok(()))
}

/// Whether a Storage Server grant refusal reports that at least one unit of the run is already
/// in the memory space's free ranges or held by a region (for example when dual-arena `kv_ro`
/// borrowed units from `kv_rw` via `grow_dual_from_peer`, or when a predecessor epoch withdrew
/// segments whose unit range is still held by this epoch's region).
pub(in crate::process::updates) fn is_unit_already_held(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains("is free or in a region")
}

/// Grants the longest contiguous leading prefix of `run` whose units are not already free or held
/// by a region, stopping immediately at the first `"is free or in a region"` refusal so the
/// Storage Server's segment table NEVER acquires an interior hole (`segments_layout` requires
/// segments to lie back to back from unit `0`, `#749`). Returns `(granted_count, hit_held_unit)`.
/// Every other Storage Server refusal is returned unchanged.
fn grant_contiguous_prefix(
    head: &StorageClient,
    region: &str,
    run: &[(Segment, u32, u32)],
) -> Result<(usize, bool)> {
    if run.is_empty() {
        return Ok((0, false));
    }
    match head.grant(region, run) {
        Ok(()) => Ok((run.len(), false)),
        Err(error) if is_unit_already_held(&error) => {
            if run.len() == 1 {
                let entry = run[0];
                tracing::debug!(
                    region,
                    segment = %format!("{}/{}", entry.0.epoch, entry.0.ordinal),
                    first = entry.1,
                    units = entry.2,
                    "stopping contiguous segment grant at already-held unit range"
                );
                return Ok((0, true));
            }
            let mid = run.len() / 2;
            let (left, stopped) = grant_contiguous_prefix(head, region, &run[..mid])?;
            if stopped {
                return Ok((left, true));
            }
            let (right, stopped) = grant_contiguous_prefix(head, region, &run[mid..])?;
            Ok((left + right, stopped))
        }
        Err(error) => Err(error),
    }
}

/// Grants the segments every rank of the session's region at `index` holds now beyond those the
/// Storage Server's authoritative segment table currently holds, as `tables` (the region's ranks',
/// none for a rank whose planes are not split) state them: segment `i` holds the units from the
/// sum of the units of the segments before it. Synchronizes the head's local table strictly to the
/// prefix `[0..held)` mapped by this engine's ranks so rollback `mapped_units` never exceeds rank
/// mappings. Returns how many missing segments were granted to the Storage Server.
///
/// # Errors
///
/// The Storage Server's refusal.
#[cfg(test)]
pub(in crate::process::updates) fn grant_held(
    head: &StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
) -> Result<usize> {
    let mut blocked = BTreeSet::new();
    grant_held_with_blocked(head, index, tables, &mut blocked)
}

pub(in crate::process::updates) fn grant_held_with_blocked(
    head: &StorageClient,
    index: usize,
    tables: &[Option<CacheTable>],
    blocked: &mut BTreeSet<usize>,
) -> Result<usize> {
    // A segment joins the space only once every rank that maps the region holds it.
    let held = tables.iter().flatten().map(|table| table.held).min();
    let (Some(table), Some(held)) = (tables.iter().flatten().next(), held) else {
        return Ok(0);
    };

    let (name, reserved, stated_units) = {
        let (open, _) = session(head)?;
        open.regions
            .get(index)
            .map(|region| (region.name.clone(), region.reserved, region.units))
            .context("the session states no such region")?
    };

    let server_table = head.server_segments(&name)?;
    // Compute the end of the Storage Server table's contiguous prefix starting from unit 0 so we
    // only ever append strictly back-to-back segments from `server_end` and never punch a hole.
    let mut server_end = 0_u32;
    for &(_, s_from, s_units) in &server_table {
        if s_from != server_end {
            break;
        }
        server_end = s_from.saturating_add(s_units);
    }

    let mut first: u32 = 0;
    let mut expected = Vec::with_capacity(held as usize);
    let mut missing = Vec::new();
    let mut next_grant = server_end;
    for segment in table.segments.iter().take(held as usize) {
        let entry = (
            Segment {
                epoch: segment.epoch,
                ordinal: segment.ordinal,
            },
            first,
            segment.units,
        );
        expected.push(entry);
        if first == next_grant {
            missing.push(entry);
            next_grant = next_grant.saturating_add(segment.units);
        }
        first = first.saturating_add(segment.units);
    }
    let mut granted = 0usize;
    let mut granted_end = server_end;
    if !missing.is_empty() && !blocked.contains(&index) {
        let (n, stopped) = grant_contiguous_prefix(head, &name, &missing)?;
        granted = n;
        if stopped {
            blocked.insert(index);
        }
        if granted > 0 {
            granted_end = server_end.saturating_add(
                missing[..granted]
                    .iter()
                    .map(|&(_, _, units)| units)
                    .sum::<u32>(),
            );
            let mapped = granted_end.saturating_sub(reserved);
            if mapped > stated_units {
                head.set_region_units(index, mapped)?;
            }
        }
    }
    // Keep `opened.segments[index]` strictly within the prefix actually granted at the Storage
    // Server (`granted_end`, matching `BufferPool::mapped[(client, region)]`) so `ask_resizes`
    // and `expand_dual_arena` never resize `kv_ro` past `BufferPool::mapped`.
    expected.retain(|&(_, first, units)| first.saturating_add(units) <= granted_end);
    head.set_local_table(&name, expected);
    Ok(granted)
}

/// Resizes the regions each scheduler's queue pair uses to the units the session states each
/// serves, within the numbering the buffer pool holds for it, and returns each region's number
/// with the units it reached. A device region of the KV planes serves the
/// epoch's capacity, from the numbering the epoch's own division stated (`StorageClient::open`),
/// and never past the units of the segments the engine's ranks map ([`mapped_units`]);
/// every other region serves what the epoch's layout asked for, or the fewer a region of a warm
/// media rank's slots kept (`StorageClient::keep_units`). A grow takes what its space's free
/// ranges hold and a shrink frees what its blocks let it; either may stop short, and a scheduler
/// whose shrink stopped short shrinks the region again as the units held past it come free.
/// Every region is asked before any reply is waited for.
///
/// The session asks for no unit of a region whose memory the ranks create once it is open, so
/// this is how a promoted engine's regions ([`promote`]), and a woken engine's, reach the
/// segments the head granted. A region an earlier epoch opened keeps that epoch's numbering and
/// units at `Open`, so this is how the epoch's own statement of its device arena
/// (`kv_cache_config.arena_bytes`) and of its host tier (`kv_cache_config.host_gib`) takes effect
/// on a region of the same layout, a shrink to fewer units and a
/// grow back alike, once the epoch is promoted.
///
/// # Errors
///
/// When the head opened no session, or a scheduler has stopped.
pub(in crate::process::updates) fn grow_regions(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
) -> Result<Vec<(u8, u32)>> {
    reached(ask_resizes(schedulers, head, binding)?.0)
}
