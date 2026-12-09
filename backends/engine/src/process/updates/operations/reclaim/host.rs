//! Temporary switch-time host DRAM region attachment, adoption, reclaim lifting, and detachment.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::Result;
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;

use super::state::{SwitchHostState, TemporaryHost, wait_workers_idle};
use super::{ReleaseContext, gpu_reclaim_info};
use crate::process::topology::binding::WeightBinding;
use crate::process::topology::ranks::switch_host_attachments;
use crate::process::updates::epoch::{self, ask};
use crate::scheduler::Message;
use crate::storage::client::StorageClient;

/// Computes per-class temporary host active-unit targets while accounting for units already live
/// on the Storage Server from sibling sessions sharing the same canonical host region (for
/// example, `DP4` replicas sharing `host kv <class> <hash>` or a successor that adopted a
/// predecessor's occupied switch host region).
///
/// Only slack from units this session itself previously added (`owned_units - local_hosted`)
/// offsets the new `tail` demand; units allocated by sibling sessions are preserved as a floor so
/// sibling attach/growth always grows the canonical host region by the needed delta instead of
/// attaching with `missing = 0`.
///
/// Even when `tail == 0` for an already-attached class, if a sibling session grew the shared
/// canonical host region on the Storage Server past this session's local `active_units`
/// (`server_units > cur_active`), returns `server_units` so this session pre-registers its local
/// worker mappings up to the live BufferPool extent before submitting `DemoteUnheld` copies.
pub(super) fn shared_host_needed_by_class(
    tail_by_class: &[u32],
    hosted_by_class: &[u32],
    attached_units_by_class: &BTreeMap<u8, (u32, u32)>,
    owned_by_class: &BTreeMap<u8, u32>,
    server_units_by_class: &BTreeMap<u8, u32>,
) -> Vec<u32> {
    let max_attached_len = attached_units_by_class
        .keys()
        .copied()
        .max()
        .map_or(0, |class| usize::from(class) + 1);
    let class_count = tail_by_class.len().max(max_attached_len);
    (0..class_count)
        .map(|idx| {
            let tail = tail_by_class.get(idx).copied().unwrap_or(0);
            let local_hosted = hosted_by_class.get(idx).copied().unwrap_or(0);
            let local_needed = local_hosted.saturating_add(tail);
            let Ok(class_u8) = u8::try_from(idx) else {
                return if tail == 0 { 0 } else { local_needed };
            };
            let server_units = server_units_by_class.get(&class_u8).copied().unwrap_or(0);
            if tail == 0 {
                let cur_active = attached_units_by_class
                    .get(&class_u8)
                    .map_or(0, |&(active, _)| active);
                return if cur_active > 0 && server_units > cur_active {
                    server_units
                } else {
                    0
                };
            }
            let owned = owned_by_class.get(&class_u8).copied().unwrap_or(0);
            let local_slack = owned.saturating_sub(local_hosted);
            let extra_needed = tail.saturating_sub(local_slack);
            server_units.saturating_add(extra_needed).max(local_needed)
        })
        .collect()
}

/// Lazily attaches or incrementally grows temporary canonical host regions via Interface v19
/// `AttachHost` for eligible context classes that have unheld tail blocks past `kept` in
/// `tail_by_class` and run with `host_tier = false`, and proactively catches up local CUDA host
/// registration whenever a sibling session grew an already-attached shared canonical host region.
pub(super) fn ensure_switch_host_attached(
    ctx: &ReleaseContext<'_>,
    tail_by_class: &[u32],
    hosted_by_class: &[u32],
    resident_by_class: &[u32],
) -> Result<()> {
    let host_op = lock(ctx.switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    if ctx.is_cancelled() {
        return Ok(());
    }
    let Some((cache_layout, _arena_bytes)) = ctx.binding.cache_layout() else {
        // Rankless CPU test harness: no device arena to map host parts onto.
        return Ok(());
    };
    let page_size = crate::storage::pool::host_pages::os_page_size();
    let (open, _) = epoch::session(ctx.head)?;

    let (mut attached_units, owned_units, attached_regions, attached_names, already_bytes) = {
        let state = lock(ctx.switch_host);
        (
            state.attached_units(),
            state.owned_units(),
            state.attached_region_numbers(),
            state.attached_names(),
            state.attached_bytes(),
        )
    };

    // Query Storage Server's live active units for BOTH:
    // 1. every already-attached temporary host class (so sibling DP sessions that grew the shared
    //    canonical host region trigger background worker registration even when `tail == 0`), and
    // 2. any not-yet-attached class with pending tail offload.
    let mut server_units_by_class: BTreeMap<u8, u32> = BTreeMap::new();
    for (class, name) in &attached_names {
        if let Ok((_, Some(units), _)) = ctx.head.server_region_state(name) {
            server_units_by_class.insert(*class, units);
        }
    }
    let probe_needed: Vec<u32> = tail_by_class
        .iter()
        .enumerate()
        .map(|(idx, &tail)| {
            let already = u8::try_from(idx).is_ok_and(|class| attached_units.contains_key(&class));
            u32::from(tail > 0 && !already)
        })
        .collect();
    if probe_needed.iter().any(|&needed| needed > 0) {
        let empty_attached = BTreeMap::new();
        let probe_plans = switch_host_attachments(
            ctx.config,
            &cache_layout,
            &open,
            &probe_needed,
            &probe_needed,
            &empty_attached,
            u64::MAX / 2,
            page_size,
        )?;
        for plan in probe_plans {
            if let Ok((_, Some(units), _)) =
                ctx.head.server_region_state(&plan.attachment.region.name)
            {
                server_units_by_class.insert(plan.class, units);
            }
        }
    }

    let needed_by_class = shared_host_needed_by_class(
        tail_by_class,
        hosted_by_class,
        &attached_units,
        &owned_units,
        &server_units_by_class,
    );
    // `attached_units` already carries the Storage Server's authoritative `limit_units` returned
    // by `attach_host_with_limit`. Only raise `limit_cap` to match `server_units` if an older
    // server omitted `limit` and a sibling session grew the region past our local record; never
    // bump `limit_cap` to unbounded local `needed` past the BufferPool / HostPart unit ceiling.
    for (&class_u8, &server_units) in &server_units_by_class {
        if let Some((_, limit_cap)) = attached_units.get_mut(&class_u8) {
            *limit_cap = (*limit_cap).max(server_units);
        }
    }
    let group_scale = u32::try_from(open.groups.len().max(1)).unwrap_or(u32::MAX);
    let scaled_resident: Vec<u32> = resident_by_class
        .iter()
        .map(|&resident| resident.saturating_mul(group_scale))
        .collect();

    let host_available = platform::host::available_memory().unwrap_or(0);
    let reserve = storage::ServerSettings::default().host_reserve_bytes();
    // Respect both Storage Server's host-tier half-of-available cap (`fit_host_tiers`) and its
    // host admission reserve (`admit_host`) so `HostPart` creation never oversubscribes host RAM.
    let host_budget = (host_available / 2)
        .min(host_available.saturating_sub(reserve))
        .saturating_sub(already_bytes);
    let plans = switch_host_attachments(
        ctx.config,
        &cache_layout,
        &open,
        &needed_by_class,
        &scaled_resident,
        &attached_units,
        host_budget,
        page_size,
    )?;
    if plans.is_empty() || ctx.is_cancelled() {
        return Ok(());
    }

    apply_switch_host_plans(
        plans,
        &attached_regions,
        &server_units_by_class,
        ctx.switch_host,
        (
            |attachment| ctx.head.attach_host_with_limit(attachment),
            |names| {
                for name in names {
                    let _ = ctx.head.detach_host(name.clone());
                }
            },
        ),
        (
            |attachments, entries| {
                ctx.binding
                    .attach_temporary_host_parts(attachments, entries)
                    .map_err(Into::into)
            },
            |names| {
                let _ = ctx.binding.detach_temporary_host_parts(names);
            },
        ),
        |new_classes| {
            ask(ctx.schedulers, |reply| {
                Message::AttachHost(new_classes.clone(), ctx.host_link_bps, reply)
            })
            .map(drop)
        },
    )
}

/// Applies temporary switch-time host attachment and in-place growth plans while upholding the
/// strict registration-before-publication invariant:
/// - **In-place growth (`plan.is_growth == true`)**: extends CUDA host mapping registration on
///   every local and peer worker BEFORE calling `attach_server` (`Request::AttachHost`) so the
///   Storage Server never exposes newly grown units to concurrent `Store`/`Demote` copies while
///   any rank's `HostMapping::registered_bytes` still reflects the smaller prefix. If another
///   epoch concurrently extended the same shared canonical region beyond `target_units`, a
///   follow-up registration covers the extra suffix.
/// - **Initial attach (`plan.is_growth == false`)**: creates the region on the Storage Server
///   first (while schedulers do not yet know the class has a host tier), maps and registers it on
///   every local and peer worker, and only then opens the class on schedulers via
///   `Message::AttachHost`.
pub(super) fn apply_switch_host_plans(
    plans: Vec<crate::process::topology::ranks::SwitchHostAttachment>,
    attached_regions: &BTreeMap<u8, u8>,
    pre_server_units: &BTreeMap<u8, u32>,
    switch_host: &Mutex<SwitchHostState>,
    (mut attach_server, mut detach_server): (
        impl FnMut(storage::runtime::HostAttachment) -> Result<(u8, u32, u32)>,
        impl FnMut(&[String]),
    ),
    (mut register_workers, mut detach_workers): (
        impl FnMut(&[storage::runtime::HostAttachment], &[(u8, String, u64, u8)]) -> Result<()>,
        impl FnMut(&[String]),
    ),
    mut open_schedulers: impl FnMut(Vec<u8>) -> Result<()>,
) -> Result<()> {
    let mut growth_plans = Vec::new();
    let mut new_plans = Vec::new();
    for plan in plans {
        if plan.is_growth
            && let Some(&region_number) = attached_regions.get(&plan.class)
        {
            growth_plans.push((plan, region_number));
        } else {
            new_plans.push(plan);
        }
    }

    // Phase 1: pre-register the target grown prefix on every local and peer worker before the
    // Storage Server expands the live host region.
    if !growth_plans.is_empty() {
        let pre_attachments: Vec<storage::runtime::HostAttachment> = growth_plans
            .iter()
            .map(|(plan, _)| plan.attachment.clone())
            .collect();
        let pre_entries: Vec<(u8, String, u64, u8)> = growth_plans
            .iter()
            .map(|(plan, region_number)| {
                (
                    plan.class,
                    plan.attachment.region.name.clone(),
                    plan.attachment.region.part_bytes,
                    *region_number,
                )
            })
            .collect();
        register_workers(&pre_attachments, &pre_entries)?;
    }

    // Phase 2: commit growth and initial-attach plans on the Storage Server.
    let mut post_entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut post_attachments: Vec<storage::runtime::HostAttachment> = Vec::new();
    let mut new_classes = Vec::new();
    let mut newly_recorded = Vec::new();
    let mut grown_updates: Vec<(u8, u8, u32, u32, u64)> = Vec::new();

    let server_result: Result<()> = (|| {
        for (mut plan, existing_region) in growth_plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let limit_units = plan.attachment.region.limit;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let pre_registered_units = plan.attachment.region.units;
            let (region_number, actual_units, actual_limit) =
                attach_server(plan.attachment.clone())?;
            let effective_limit = if actual_limit > 0 {
                actual_limit.max(actual_units)
            } else {
                limit_units.max(actual_units)
            };
            plan.attachment.region.units = actual_units;
            plan.attachment.region.limit = effective_limit;
            let pinned_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
            let effective_limit_bytes = if effective_limit == limit_units && plan.limit_bytes > 0 {
                plan.limit_bytes
            } else {
                u64::from(effective_limit).saturating_mul(unit_bytes)
            };
            tracing::info!(
                class,
                region = %name,
                region_number,
                active_units = actual_units,
                limit_units = effective_limit,
                part_bytes,
                pinned_bytes,
                limit_bytes = effective_limit_bytes,
                is_growth = true,
                "attached temporary switch-time host region for KV offload"
            );
            grown_updates.push((
                class,
                region_number,
                actual_units,
                effective_limit,
                unit_bytes,
            ));
            if actual_units > pre_registered_units
                || effective_limit > limit_units
                || region_number != existing_region
            {
                post_entries.push((class, name, part_bytes, region_number));
                post_attachments.push(plan.attachment);
            }
        }

        for mut plan in new_plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let limit_units = plan.attachment.region.limit;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let (region_number, actual_units, actual_limit) =
                attach_server(plan.attachment.clone())?;
            let effective_limit = if actual_limit > 0 {
                actual_limit.max(actual_units)
            } else {
                limit_units.max(actual_units)
            };
            let effective_limit_bytes = if effective_limit == limit_units && plan.limit_bytes > 0 {
                plan.limit_bytes
            } else {
                u64::from(effective_limit).saturating_mul(unit_bytes)
            };
            plan.attachment.region.units = actual_units;
            plan.attachment.region.limit = effective_limit;
            let pinned_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
            tracing::info!(
                class,
                region = %name,
                region_number,
                active_units = actual_units,
                limit_units = effective_limit,
                part_bytes,
                pinned_bytes,
                limit_bytes = effective_limit_bytes,
                is_growth = plan.is_growth,
                "attached temporary switch-time host region for KV offload"
            );
            post_entries.push((class, name.clone(), part_bytes, region_number));
            post_attachments.push(plan.attachment);
            if plan.is_growth {
                grown_updates.push((
                    class,
                    region_number,
                    actual_units,
                    effective_limit,
                    unit_bytes,
                ));
            } else {
                let pre_server = pre_server_units.get(&class).copied().unwrap_or(0);
                new_classes.push(class);
                newly_recorded.push(TemporaryHost {
                    class,
                    name,
                    region_number,
                    limit_units: effective_limit,
                    active_units: actual_units,
                    owned_units: actual_units.saturating_sub(pre_server),
                    limit_bytes: effective_limit_bytes,
                });
            }
        }
        Ok(())
    })();

    // Persist any already-committed growth before propagating errors from later plans.
    if !grown_updates.is_empty() {
        let mut state = lock(switch_host);
        for &(class, region_number, active_units, effective_limit, unit_bytes) in &grown_updates {
            if let Some(entry) = state.attached.iter_mut().find(|entry| entry.class == class) {
                let baseline = entry
                    .active_units
                    .max(pre_server_units.get(&class).copied().unwrap_or(0));
                entry.region_number = region_number;
                entry.owned_units = entry
                    .owned_units
                    .saturating_add(active_units.saturating_sub(baseline));
                entry.active_units = entry.active_units.max(active_units);
                entry.limit_units = effective_limit.max(entry.active_units);
                entry.limit_bytes = u64::from(entry.limit_units).saturating_mul(unit_bytes);
            }
        }
    }

    if let Err(error) = server_result {
        if !newly_recorded.is_empty() {
            let names: Vec<String> = newly_recorded
                .iter()
                .map(|entry| entry.name.clone())
                .collect();
            detach_server(&names);
        }
        return Err(error);
    }

    // Phase 3: map and register newly attached classes (plus any externally extended suffix) on
    // every local and peer worker before opening new classes to schedulers.
    if !post_entries.is_empty()
        && let Err(error) = register_workers(&post_attachments, &post_entries)
    {
        if !newly_recorded.is_empty() {
            let names: Vec<String> = newly_recorded
                .iter()
                .map(|entry| entry.name.clone())
                .collect();
            detach_workers(&names);
            detach_server(&names);
        }
        return Err(error);
    }

    // Phase 4: open newly attached classes on schedulers and record them in `SwitchHostState`.
    // Roll back newly registered workers and server regions if any scheduler rejects or stopped.
    if !new_classes.is_empty()
        && let Err(error) = open_schedulers(new_classes)
    {
        if !newly_recorded.is_empty() {
            let names: Vec<String> = newly_recorded
                .iter()
                .map(|entry| entry.name.clone())
                .collect();
            detach_workers(&names);
            detach_server(&names);
        }
        return Err(error);
    }
    if !newly_recorded.is_empty() {
        lock(switch_host).attached.extend(newly_recorded);
    }
    Ok(())
}

/// Zero-copy adopts any live canonical temporary switch-time host regions (`host kv <class> <hash>`)
/// already created by a same-layout predecessor on the Storage Server, maps their active host
/// parts on every rank, attaches their classes on all schedulers (`Message::AttachHost`), and
/// refreshes each scheduler's catalogue (`Message::Relist`).
///
/// Called for same-layout successors (`shares_regions == Some(true)`) before parking
/// (`ReadyPromotionJob`) and again asynchronously after promotion (`MainProcess::opened`, outside
/// the admission-pause critical section):
/// - Keeps the Storage Server session refcount above zero so predecessor shutdown preserves host
///   memfds until this epoch finishes regrowing `kv_ro` after predecessor exit.
/// - Probes `server_region_state` first and skips `attach_host` when an already-adopted class has
///   not grown; only maps new parts and sends `Message::Relist` when a new class is adopted or an
///   existing host region actually grew (`!entries.is_empty()`).
/// - Returns the number of live switch-host classes currently attached after the probe.
pub(crate) fn adopt_existing_switch_host(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    config: &EngineConfig,
) -> Result<usize> {
    let host_op = lock(switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    let Some((cache_layout, _arena_bytes)) = binding.cache_layout() else {
        // Rankless CPU test harness: no device arena to map host parts onto.
        return Ok(0);
    };
    let class_count = cache_layout.classes.len();
    if class_count == 0 {
        return Ok(0);
    }

    let ones = vec![1u32; class_count];
    let empty_attached = BTreeMap::new();
    let page_size = crate::storage::pool::host_pages::os_page_size();
    let plans = {
        let (open, _) = epoch::session(head)?;
        switch_host_attachments(
            config,
            &cache_layout,
            &open,
            &ones,
            &ones,
            &empty_attached,
            u64::MAX / 2,
            page_size,
        )?
    };
    if plans.is_empty() {
        return Ok(0);
    }

    let existing_attached = lock(switch_host).attached_units();
    let mut entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut raw_attachments = Vec::new();
    let mut new_classes = Vec::new();
    let mut newly_recorded = Vec::new();
    let mut grown_updates: Vec<(u8, u8, u32, u32, u64)> = Vec::new();
    for mut plan in plans {
        let class = plan.class;
        let name = plan.attachment.region.name.clone();
        let part_bytes = plan.attachment.region.part_bytes;
        let unit_bytes = plan.attachment.region.unit_bytes;

        let Ok((_, server_units, _)) = head.server_region_state(&name) else {
            continue;
        };
        if server_units == Some(0) {
            continue;
        }
        if let Some(&(cur_active, _)) = existing_attached.get(&class)
            && server_units.is_some_and(|units| units <= cur_active)
        {
            continue;
        }

        plan.attachment.region.units = 0;
        let (region_number, actual_units, actual_limit) =
            head.attach_host_with_limit(plan.attachment.clone())?;
        if actual_units == 0 {
            if !existing_attached.contains_key(&class) {
                let _ = head.detach_host(name);
            }
            continue;
        }
        let effective_limit = if actual_limit > 0 {
            actual_limit.max(actual_units)
        } else {
            plan.attachment.region.limit.max(actual_units)
        };
        let pinned_bytes = u64::from(actual_units).saturating_mul(unit_bytes);
        let limit_bytes = u64::from(effective_limit).saturating_mul(unit_bytes);

        if let Some(&(cur_active, _)) = existing_attached.get(&class) {
            if actual_units <= cur_active {
                continue;
            }
            plan.attachment.region.units = actual_units;
            plan.attachment.region.limit = effective_limit;
            entries.push((class, name, part_bytes, region_number));
            raw_attachments.push(plan.attachment);
            grown_updates.push((
                class,
                region_number,
                actual_units,
                effective_limit,
                limit_bytes,
            ));
        } else {
            plan.attachment.region.units = actual_units;
            plan.attachment.region.limit = effective_limit;
            tracing::info!(
                class,
                region = %name,
                region_number,
                active_units = actual_units,
                limit_units = effective_limit,
                part_bytes,
                pinned_bytes,
                limit_bytes,
                "adopted predecessor's live temporary switch-time host region"
            );
            entries.push((class, name.clone(), part_bytes, region_number));
            raw_attachments.push(plan.attachment);
            new_classes.push(class);
            newly_recorded.push(TemporaryHost {
                class,
                name,
                region_number,
                limit_units: effective_limit,
                active_units: actual_units,
                // Adopted units already hold the predecessor's offloaded blocks; count zero
                // self-owned slack so any future offload by this session grows past them.
                owned_units: 0,
                limit_bytes,
            });
        }
    }

    if !entries.is_empty() {
        let attach_result = binding.attach_temporary_host_parts(&raw_attachments, &entries);
        if let Err(error) = attach_result {
            if !newly_recorded.is_empty() {
                let names: Vec<String> = newly_recorded
                    .iter()
                    .map(|entry| entry.name.clone())
                    .collect();
                let _ = binding.detach_temporary_host_parts(&names);
                for name in names {
                    let _ = head.detach_host(name);
                }
            }
            return Err(error.into());
        }
        // Persist already-committed growth on existing regions before opening brand-new classes
        // so a Phase 4 scheduler error never drops recorded growth while rolling back new regions.
        if !grown_updates.is_empty() {
            let mut state = lock(switch_host);
            for (class, region_number, active_units, effective_limit, limit_bytes) in grown_updates
            {
                if let Some(entry) = state.attached.iter_mut().find(|entry| entry.class == class) {
                    entry.region_number = region_number;
                    entry.active_units = entry.active_units.max(active_units);
                    entry.limit_units = effective_limit.max(entry.active_units);
                    entry.limit_bytes = entry.limit_bytes.max(limit_bytes);
                }
            }
        }
        if !new_classes.is_empty()
            && let Err(error) = ask(schedulers, |reply| {
                Message::AttachHost(new_classes.clone(), None, reply)
            })
        {
            if !newly_recorded.is_empty() {
                let names: Vec<String> = newly_recorded
                    .iter()
                    .map(|entry| entry.name.clone())
                    .collect();
                let _ = binding.detach_temporary_host_parts(&names);
                for name in names {
                    let _ = head.detach_host(name);
                }
            }
            return Err(error);
        }
        if !newly_recorded.is_empty() {
            lock(switch_host).attached.extend(newly_recorded);
        }
        for scheduler in schedulers {
            let _ = scheduler.send(Message::Relist);
        }
    }

    let total_attached = lock(switch_host).attached.len();
    Ok(total_attached)
}

/// Responds to `Event::LiftReclaim { gpu }` on the serial operations thread: regrows KV cache
/// segments into newly available room and detaches temporary switch host regions once no GPU
/// remains under active reclaim and this lift has not been superseded by a newer reclaim.
pub(crate) fn lift_reclaim(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    gpu: [u8; 16],
    lift_gen: u64,
) -> Result<()> {
    let (should_grow_and_detach, workers) = {
        let mut state = lock(switch_host);
        if !state.is_current_lift(gpu, lift_gen) {
            return Ok(());
        }
        state.active_gpus.remove(&gpu);
        (
            state.active_gpus.is_empty() && state.pending_reclaim.is_empty(),
            state.worker_tracker(),
        )
    };

    if !should_grow_and_detach {
        return Ok(());
    }

    // Let any cancelled detached reclaim worker finish unwinding before regrowing KV segments or
    // detaching temporary host regions, then re-verify no newer `Event::Reclaim` arrived meanwhile.
    wait_workers_idle(&workers, Duration::from_secs(2));
    {
        let state = lock(switch_host);
        if !state.is_current_lift(gpu, lift_gen)
            || !state.active_gpus.is_empty()
            || !state.pending_reclaim.is_empty()
        {
            return Ok(());
        }
    }

    // Re-issue region resizes up to already-mapped segments BEFORE checking `has_other_epoch(gpu)`:
    // `Event::LiftReclaim` is also triggered by `Output::RegionCapLifted` when an older predecessor
    // transitions to passive read-only lender or closes while still holding non-KV reservations.
    // `epoch::grow_regions` allocates zero GPU segments and lets the buffer pool enforce any
    // remaining active-writer peer cap authoritatively.
    if let Err(error) = epoch::grow_regions(schedulers, head, binding) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            %error,
            "re-issuing region resizes after Event::LiftReclaim failed"
        );
    }

    // While another epoch of this deployment still holds reservations on `gpu` (an epoch switch is
    // still preparing beside this predecessor), defer regrowing reclaimed KV segments and
    // detaching temporary switch host regions so we do not immediately steal back the space we
    // just freed for the successor. On rollback or promotion, `Command::Grow` / `CacheChange::Grow`
    // or a subsequent `LiftReclaim` once the other epoch exits regrows and detaches cleanly.
    if gpu_reclaim_info(head, binding, gpu).is_ok_and(|info| info.has_other_epoch) {
        return Ok(());
    }

    if let Err(error) = epoch::grow(schedulers, head, binding) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            %error,
            "regrowing KV cache after Event::LiftReclaim encountered an error"
        );
    }

    // Re-check after `grow`: only detach temporary switch host regions if no new `Event::Reclaim`
    // arrived while `grow` ran (`force = false` verifies atomically under `switch_host` lock).
    if lock(switch_host).ready_to_detach() {
        detach_switch_host(schedulers, head, binding, switch_host, false)?;
    }
    Ok(())
}

/// Takes attached temporary host regions for detachment. When `force` is false, requires
/// `ready_to_detach()` atomically under lock and never clears concurrently arrived `active_gpus`.
pub(super) fn take_attached_for_detach(
    switch_host: &Mutex<SwitchHostState>,
    force: bool,
) -> Vec<TemporaryHost> {
    let mut state = lock(switch_host);
    if force {
        state.active_gpus.clear();
        std::mem::take(&mut state.attached)
    } else if state.ready_to_detach() {
        std::mem::take(&mut state.attached)
    } else {
        Vec::new()
    }
}

/// Detaches all temporary switch-time host regions from schedulers, ranks (local + peers), and
/// the Storage Server head connection, restoring steady-state `host_tier = false` cleanly.
///
/// When `force` is false (normal lift/grow paths), detachment proceeds only if no GPU still has
/// active or pending reclaim under `switch_host`'s lock and never wipes concurrently arrived
/// `active_gpus` markers. Orderly shutdown passes `force = true`.
pub(crate) fn detach_switch_host(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<SwitchHostState>,
    force: bool,
) -> Result<()> {
    let host_op = lock(switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    let attached = take_attached_for_detach(switch_host, force);
    if attached.is_empty() {
        return Ok(());
    }

    let classes: Vec<u8> = attached.iter().map(|entry| entry.class).collect();
    let names: Vec<String> = attached.iter().map(|entry| entry.name.clone()).collect();

    // Ignore stopped schedulers during shutdown/drain cleanup.
    let _ = ask(schedulers, |reply| {
        Message::DetachHost(classes.clone(), reply)
    });
    let detach_result = binding.detach_temporary_host_parts(&names);
    if let Err(error) = detach_result {
        tracing::warn!(%error, "detaching temporary switch host parts on ranks failed");
    }
    for name in names {
        match head.detach_host(name.clone()) {
            Ok(retired) => {
                tracing::info!(
                    region = %name,
                    retired,
                    "detached temporary switch-time host region"
                );
            }
            Err(error) => {
                tracing::warn!(
                    region = %name,
                    %error,
                    "detaching temporary switch-time host region at Storage Server failed"
                );
            }
        }
    }
    Ok(())
}
