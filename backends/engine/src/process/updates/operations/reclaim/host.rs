//! Event-driven on-demand switch-time host DRAM offload for `kv_cache.host_tier = false`.
//!
//! When a serving epoch with `host_tier = false` receives a switch-time `Event::Reclaim` and its
//! KV tail holds unheld cached blocks, [`ensure_switch_host_attached`] attaches canonical host
//! regions via `Request::AttachHost`, maps rank host parts outside `Mutex<KvStorage>`, and enables
//! `TierState::switch_hosted` via `Message::AttachHost` so `Message::DemoteUnheld` offloads those
//! blocks to host DRAM rather than discarding them. [`detach_switch_hosts`] cleanly drains in-flight
//! host copies via `Message::DetachHost`, unregisters rank host parts, and detaches the regions on
//! the Storage Server when the epoch exits.
//!
//! When the switch ends while the epoch keeps serving (its reclaim lifts once solo, or a
//! `Command::Grow` follows a rollback or a predecessor's retirement), the regions are closed
//! instead ([`close_switch_hosts`]): they take no more stores, so the cache the epoch serves from
//! is the steady state's, and the blocks they hold are loaded back by the requests that hit
//! them. The regions are detached once they hold no block, or at once when the host's memory
//! cannot keep them.

use std::sync::Mutex;

use anyhow::Result;
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;
use storage::runtime::{GroupId, HostAttachment, Medium, Open, Region};

/// Per-group `(class, [(host, part)])` descriptors matching `HostAttachment::parts`.
type GroupHostParts = (GroupId, Vec<(u8, Vec<(String, u32)>)>);

use super::ReleaseContext;
use super::state::{AttachedSwitchHost, ReclaimState};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask};
use crate::scheduler::{Message, TailState};
use crate::storage::client::StorageClient;
use crate::storage::pool::CacheLayout;
use crate::storage::pool::layout::{Class as ArenaClass, Part};

/// One planned canonical switch-time host region attachment or extension for a context class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SwitchHostPlan {
    pub(super) class: u8,
    pub(super) is_new: bool,
    pub(super) attachment: HostAttachment,
}

/// Canonical host-KV region name matching `ranks::layout::host_kv` bit-for-bit so same-layout
/// successor epochs can reuse offloaded blocks across epoch transitions.
fn canonical_host_kv_name(
    class: u8,
    encoding: &[u8; 32],
    pages: &[(u64, u64)],
    tensor: u64,
) -> String {
    let mut digest = storage::key::Digest::new(b"hlse.host-kv");
    digest.bytes(encoding);
    for &(bytes, align) in pages {
        digest.numbers(&[bytes, align]);
    }
    digest.number(tensor);
    let short: String = digest.finish()[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("host kv {class} {short}")
}

/// Whether `class` is eligible for raw byte-for-byte host offload (skipping scaled E4M3 classes
/// whose per-page scales lie outside the block bytes, matching `ranks::layout::host_copied`).
fn class_supports_host_copy(cache_layout: Option<&CacheLayout>, class_idx: usize) -> bool {
    let Some(layout) = cache_layout else {
        return true;
    };
    match layout.classes.get(class_idx) {
        Some(ArenaClass::Appended(appended)) => !appended.parts.iter().any(Part::scaled),
        Some(ArenaClass::Overwritten(_)) => true,
        None => false,
    }
}

/// Builds per-group `(host, part)` descriptors matching `ranks::layout::text_layout` (falling back
/// to parsing `group.memory` on synthetic rankless test layouts where `worker_groups` is empty).
fn group_host_parts(config: &EngineConfig, open: &Open, class: u8) -> (u64, Vec<GroupHostParts>) {
    let mut tensor = 1u64;
    let mut parts = Vec::with_capacity(open.groups.len());

    let configured = if !config.parallel.worker_groups.is_empty() {
        crate::process::topology::ranks::group_numbers(
            &config.parallel.worker_groups,
            config.parallel.data_parallel_size.get(),
        )
        .ok()
    } else {
        None
    };

    for group in &open.groups {
        let ranks: Vec<(String, u32)> = if let Some((ref numbers, _)) = configured
            && let Some(pos) = numbers.iter().position(|id| *id == group.id)
            && let Some(wg) = config.parallel.worker_groups.get(pos)
            && !wg.ranks.is_empty()
        {
            (0u32..)
                .zip(crate::process::topology::ranks::member_order(wg))
                .map(|(part, member)| (wg.ranks[member].host.clone(), part))
                .collect()
        } else {
            let parsed: Vec<(String, u32)> = group
                .memory
                .split(',')
                .filter(|entry| !entry.is_empty())
                .enumerate()
                .map(|(part, entry)| {
                    let host = entry.split('/').next().unwrap_or("localhost");
                    (host.to_owned(), u32::try_from(part).unwrap_or(u32::MAX))
                })
                .collect();
            if parsed.is_empty() {
                vec![("localhost".to_owned(), 0)]
            } else {
                parsed
            }
        };
        tensor = tensor.max(ranks.len() as u64);
        parts.push((group.id, vec![(class, ranks)]));
    }

    (tensor, parts)
}

/// Computes exact per-class temporary switch-time host attachments for every eligible context
/// class that needs to keep blocks on the host (`tail_by_class[c] > 0`) and lacks a permanent
/// `host_tier = true` host region. A tail is indivisible once bounded.
/// Report the exact extra bytes needed before attaching any class.
pub(super) fn build_switch_host_plans(
    config: &EngineConfig,
    cache_layout: Option<&CacheLayout>,
    open: &Open,
    (tail_by_class, hosted_by_class, resident_by_class): (&[u32], &[u32], &[u32]),
    attached: &[AttachedSwitchHost],
    available_host_bytes: u64,
) -> Result<Vec<SwitchHostPlan>, u64> {
    if config.kv_cache.host_tier || !config.kv_cache.prefix_caching {
        return Ok(Vec::new());
    }

    let mut remaining_host_bytes = available_host_bytes;
    for entry in attached {
        let used = u64::from(entry.active_units).saturating_mul(entry.unit_bytes);
        remaining_host_bytes = remaining_host_bytes.saturating_sub(used);
    }

    let mut plans = Vec::new();
    let mut required = 0u64;
    let budget = remaining_host_bytes;
    let mut outside_mapping = 0u64;
    for (idx, class_decl) in open.classes.iter().enumerate() {
        let Ok(class) = u8::try_from(idx) else {
            break;
        };
        if class_decl.context.is_none() || class_decl.host.is_some() || class_decl.pages.is_empty()
        {
            continue;
        }
        if !class_supports_host_copy(cache_layout, idx) {
            continue;
        }
        let tail = tail_by_class.get(idx).copied().unwrap_or(0);
        if tail == 0 {
            continue;
        }

        let part_bytes: u64 = class_decl
            .pages
            .iter()
            .map(|&(bytes, _)| bytes)
            .fold(0u64, u64::saturating_add)
            .max(1);
        let (tensor, parts) = group_host_parts(config, open, class);
        let unit_bytes = part_bytes.saturating_mul(tensor).max(1);

        let local_hosted = hosted_by_class.get(idx).copied().unwrap_or(0);
        let resident = resident_by_class.get(idx).copied().unwrap_or(0);
        let existing = attached.iter().find(|entry| entry.class == class);
        let cur_active = existing.map_or(0, |entry| entry.active_units);
        let cur_limit = existing.map_or(0, |entry| entry.limit_units);

        let desired_units = local_hosted.saturating_add(tail);
        if desired_units <= cur_active {
            continue;
        }

        let delta_units = desired_units.saturating_sub(cur_active);
        let affordable_delta = u32::try_from(remaining_host_bytes / unit_bytes).unwrap_or(u32::MAX);
        let needed = u64::from(delta_units).saturating_mul(unit_bytes);
        required = required.saturating_add(needed);
        if existing.is_some() && desired_units > cur_limit {
            let extra = u64::from(desired_units - cur_limit).saturating_mul(unit_bytes);
            outside_mapping = outside_mapping.saturating_add(extra);
        }
        if required > budget || outside_mapping > 0 {
            continue;
        }
        let target_units = desired_units;
        let max_affordable_limit = cur_active.saturating_add(affordable_delta);
        // A shared sparse mapping has one immutable address range for
        // every replica. A single scheduler's catalogue cannot bound
        // what the other sessions can store. Size the shared range by
        // the host budget, and only register the active prefix returned
        // by the pool. A private mapping can use its own catalogue.
        let addressable = if config.parallel.data_parallel_size.get() > 1 {
            max_affordable_limit
        } else {
            resident
        };
        let target_limit = addressable
            .max(target_units)
            .min(max_affordable_limit)
            .max(cur_limit)
            .max(target_units);
        remaining_host_bytes -= needed;

        let name = canonical_host_kv_name(class, &class_decl.encoding, &class_decl.pages, tensor);
        plans.push(SwitchHostPlan {
            class,
            is_new: existing.is_none(),
            attachment: HostAttachment {
                region: Region {
                    space: name.clone(),
                    name,
                    tier: Medium::Host,
                    unit_bytes,
                    part_bytes,
                    reserved: 0,
                    units: target_units,
                    limit: target_limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                bindings: vec![(class, 1)],
                parts,
            },
        });
    }

    let missing = required.saturating_sub(budget).max(outside_mapping);
    if missing > 0 { Err(missing) } else { Ok(plans) }
}

/// Lazily attaches or grows temporary switch-time host regions when `kv_cache.host_tier = false`
/// and `tail` reports missing host copies (`tail.tail_by_class`), enabling
/// `Message::DemoteUnheld` to offload them to host DRAM. Returns the
/// byte shortfall if this tail cannot fit, or zero when it fits.
pub(super) fn ensure_switch_host_attached(
    ctx: &ReleaseContext<'_>,
    tail: &TailState,
    tail_by_class: &[u32],
) -> Result<u64> {
    if ctx.config.kv_cache.host_tier
        || !ctx.config.kv_cache.prefix_caching
        || tail_by_class.iter().all(|&count| count == 0)
        || ctx.is_cancelled()
    {
        return Ok(0);
    }

    let host_op = lock(ctx.switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    if ctx.is_cancelled() {
        return Ok(0);
    }

    let (open, _) = epoch::session(ctx.head)?;
    let attached = lock(ctx.switch_host).attached_hosts();
    let cache_layout = ctx.binding.cache_layout();
    let budget = switch_host_budget(ctx.config, &attached);
    let plans = match build_switch_host_plans(
        ctx.config,
        cache_layout.as_deref(),
        &open,
        (
            tail_by_class,
            &tail.hosted_by_class,
            &tail.resident_by_class,
        ),
        &attached,
        budget,
    ) {
        Ok(plans) => plans,
        Err(missing) => return Ok(missing),
    };
    let reopened = lock(ctx.switch_host).reopen_hosts();
    if !reopened.is_empty() {
        let _ = ask(ctx.schedulers, |reply| {
            Message::AttachHost(reopened.clone(), ctx.host_link_bps, reply)
        })?;
    }
    if plans.is_empty() {
        return Ok(0);
    }

    let mut newly_server_attached: Vec<String> = Vec::new();
    let mut attached_specs: Vec<HostAttachment> = Vec::new();
    let mut mapped_entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut committed_records: Vec<AttachedSwitchHost> = Vec::new();
    let mut new_classes: Vec<u8> = Vec::new();
    let mut parts_attached = false;
    let mut scheduler_attempted = false;

    let attach_result: Result<()> = (|| {
        for plan in plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let req_limit = plan.attachment.region.limit;
            let requested = plan.attachment.region.units;
            let mut spec = plan.attachment.clone();
            let (region_number, actual_units, actual_limit) =
                ctx.head.attach_host_with_limit(plan.attachment)?;
            if plan.is_new {
                newly_server_attached.push(name.clone());
                new_classes.push(class);
            }
            let effective_limit = if actual_limit > 0 {
                actual_limit.max(actual_units)
            } else {
                actual_units.max(req_limit)
            };
            spec.region.units = actual_units;
            spec.region.limit = effective_limit;
            attached_specs.push(spec);
            mapped_entries.push((class, name.clone(), part_bytes, region_number));
            committed_records.push(AttachedSwitchHost {
                class,
                name: name.clone(),
                region_number,
                // Other sessions' reservations extend this mapping but
                // cannot satisfy this scheduler's next storage demand.
                active_units: requested.min(actual_units),
                limit_units: effective_limit,
                unit_bytes,
            });
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                class,
                region = %name,
                region_number,
                requested,
                active_units = actual_units,
                limit_units = effective_limit,
                part_bytes,
                "attached switch-time host region for KV reclaim offload"
            );
        }

        ctx.binding
            .attach_temporary_host_parts(
                ctx.head,
                &attached_specs,
                &mapped_entries,
                &newly_server_attached,
            )
            .map_err(anyhow::Error::from)?;
        parts_attached = true;

        if !new_classes.is_empty() {
            scheduler_attempted = true;
            let _ = ask(ctx.schedulers, |reply| {
                Message::AttachHost(new_classes.clone(), ctx.host_link_bps, reply)
            })?;
        }
        Ok(())
    })();

    if let Err(error) = attach_result {
        if scheduler_attempted && !new_classes.is_empty() {
            let _ = ask(ctx.schedulers, |reply| {
                Message::DetachHost(new_classes.clone(), reply)
            });
        }
        if parts_attached && !newly_server_attached.is_empty() {
            ctx.binding
                .detach_temporary_host_parts(&newly_server_attached);
        }
        for name in newly_server_attached {
            let _ = ctx.head.detach_host(name);
        }
        return Err(error);
    }

    let mut state = lock(ctx.switch_host);
    for record in committed_records {
        state.upsert_attached_host(record);
    }
    Ok(0)
}

/// The host memory switch-time host regions may take together when `available` bytes of host
/// memory are free: the measured-memory budget of `ranks::layout::layout` when `host_gib` is
/// unset, so two overlapping epochs stay within half of host DRAM, or the explicit
/// `kv_cache.host_gib` ceiling bounded by `available`.
fn host_budget(config: &EngineConfig, available: u64) -> u64 {
    match config.kv_cache.host_gib {
        Some(gib) => gib.get().saturating_mul(1 << 30).min(available),
        None => crate::process::topology::ranks::auto_host_budget(available),
    }
}

/// The host bytes the attached switch-time host regions hold: the units each was granted for
/// this scheduler's stores, at the region's unit size.
fn attached_host_bytes(attached: &[AttachedSwitchHost]) -> u64 {
    attached
        .iter()
        .map(|host| u64::from(host.active_units).saturating_mul(host.unit_bytes))
        .fold(0, u64::saturating_add)
}

/// The budget the attached regions and every later attachment of the same switch share
/// ([`host_budget`]), taken over the host memory that would be free without the attached
/// regions' own bytes. The regions' stored blocks are no longer free host memory, and the
/// planner charges their bytes against the budget once again ([`build_switch_host_plans`]);
/// a budget taken over the memory available now would count them twice, and every attachment
/// after the first would find the budget spent before a block of its own was stored.
fn switch_host_budget(config: &EngineConfig, attached: &[AttachedSwitchHost]) -> u64 {
    let available = platform::host::available_memory().unwrap_or(0);
    host_budget(
        config,
        available.saturating_add(attached_host_bytes(attached)),
    )
}

/// Ends the switch for the attached switch-time host regions of an epoch that keeps serving.
///
/// The regions are closed to stores at every scheduler (`Message::CloseHost`) and stay attached
/// while they hold blocks, which the requests that hit them load back. The call returns once
/// every scheduler answered: when all report their blocks gone, the regions are detached and
/// their host memory returns; when a switch reclaim opened the regions again meanwhile, they
/// stay attached for it. The wait is the schedulers' reply, so the caller runs this off the
/// control and serial operations threads.
///
/// When the host's memory cannot keep the regions (their bytes exceed the budget an attach is
/// granted from, counted with the bytes they hold now), they are detached at once and the
/// blocks only they held are dropped, which the log states with the bytes and the budget.
pub(crate) fn close_switch_hosts(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    config: &EngineConfig,
) -> Result<()> {
    let number = {
        let host_op = lock(switch_host).host_op_lock();
        let _host_guard = lock(&host_op);

        let attached = lock(switch_host).attached_hosts();
        if attached.is_empty() {
            return Ok(());
        }
        let held_bytes = attached_host_bytes(&attached);
        let budget = switch_host_budget(config, &attached);

        if held_bytes > budget {
            tracing::warn!(
                held_bytes,
                budget,
                regions = attached.len(),
                "the host's memory cannot keep the switch-time host regions after the switch: \
                 detaching them drops the blocks only they hold"
            );
            None
        } else {
            match lock(switch_host).begin_close() {
                Some(number) => Some(number),
                // A close of these regions already waits for their blocks.
                None => return Ok(()),
            }
        }
    };

    let Some(number) = number else {
        return detach_switch_hosts(schedulers, head, binding, switch_host);
    };

    let emptied = match ask(schedulers, Message::CloseHost) {
        Ok(answers) => answers.into_iter().all(|emptied| emptied),
        Err(error) => {
            lock(switch_host).end_close(number);
            return Err(error);
        }
    };
    if !emptied {
        // A switch reclaim stores to the regions again, or they were detached: nothing to do.
        lock(switch_host).end_close(number);
        return Ok(());
    }

    detach_hosts_while(schedulers, head, binding, switch_host, |state| {
        state.is_closing(number)
    })
}

/// Drains all in-flight host copies via `Message::DetachHost`, unregisters local rank host parts,
/// and detaches every temporary switch-time host region from the Storage Server (idempotent).
pub(crate) fn detach_switch_hosts(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
) -> Result<()> {
    detach_hosts_while(schedulers, head, binding, switch_host, |_| true)
}

/// [`detach_switch_hosts`] when `still` holds of the state once this call owns the host
/// operations: a close detaches only the regions no switch reclaim opened again meanwhile.
fn detach_hosts_while(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
    still: impl Fn(&ReclaimState) -> bool,
) -> Result<()> {
    let host_op = lock(switch_host).host_op_lock();
    let _host_guard = lock(&host_op);

    if !still(&lock(switch_host)) {
        return Ok(());
    }
    let attached = lock(switch_host).take_attached_hosts();
    if attached.is_empty() {
        return Ok(());
    }

    let classes: Vec<u8> = attached.iter().map(|entry| entry.class).collect();
    if !schedulers.is_empty()
        && let Err(error) = ask(schedulers, |reply| {
            Message::DetachHost(classes.clone(), reply)
        })
    {
        tracing::warn!(
            %error,
            "scheduler DetachHost during switch host teardown encountered an error"
        );
    }

    let names: Vec<String> = attached.iter().map(|entry| entry.name.clone()).collect();
    binding.detach_temporary_host_parts(&names);

    let mut first_error = None;
    for entry in attached {
        match head.detach_host(entry.name.clone()) {
            Ok(retired) => {
                tracing::info!(
                    class = entry.class,
                    region = %entry.name,
                    retired,
                    "detached switch-time host region"
                );
            }
            Err(error) => {
                tracing::warn!(
                    class = entry.class,
                    region = %entry.name,
                    %error,
                    "detaching switch-time host region at Storage Server failed"
                );
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    if let Some(error) = first_error {
        return Err(error);
    }
    Ok(())
}
