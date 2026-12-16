//! Event-driven on-demand switch-time host DRAM offload for `kv_cache.host_tier = false`.
//!
//! When a serving epoch with `host_tier = false` receives a switch-time `Event::Reclaim` and its
//! KV tail holds cached blocks that need host copies, [`reserve_switch_host`] attaches canonical
//! host regions via `Request::AttachHost` (which binds the classes and grows nothing), reserves in
//! each the exact units the class's tail takes via `Request::ReserveHost` (which alone grows a
//! region, by the units it lacks), maps the regions' new active prefix on every rank outside
//! `Mutex<KvStorage>`, and enables `TierState::switch_hosted` via `Message::AttachHost`. The
//! reclaim's stores name the reservations ([`HostReservations`]), so the units they take are
//! theirs whatever else stores into the regions meanwhile (an eviction's demotion, the write
//! policy), and nothing is demoted or preempted before every reservation stands. The regions
//! together take at most the host memory the deployment states its KV may take on a host
//! (`kv_cache_config.host_gib`, [`host_budget`]), which a deployment package without a host tier
//! must state; a tail that needs more host copies than it allows is refused with the bytes it
//! lacks.
//! [`detach_switch_hosts`] cleanly drains in-flight host copies via `Message::DetachHost`,
//! unregisters rank host parts, and detaches the regions on the Storage Server when the epoch
//! exits.
//!
//! When the switch ends while the epoch keeps serving (its reclaim lifts once solo, or a
//! `Command::Grow` follows a rollback or a predecessor's retirement), the regions are closed
//! instead ([`close_switch_hosts`]): they take no more stores, so the cache the epoch serves from
//! is the steady state's, and the blocks they hold are loaded back by the requests that hit
//! them. The regions are detached once they hold no block.

use std::sync::Mutex;

use anyhow::Result;
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;
use storage::runtime::{GroupId, HostAttachment, Medium, Open, Region};

/// Per-group `(class, [(host, part)])` descriptors matching `HostAttachment::parts`.
type GroupHostParts = (GroupId, Vec<(u8, Vec<(String, u32)>)>);

use super::ReleaseContext;
use super::state::{AttachedHost, ReclaimState};
use crate::process::topology::binding::WeightBinding;
use crate::process::updates::epoch::{self, ask};
use crate::scheduler::{Message, Reservations};
use crate::storage::client::StorageClient;
use crate::storage::pool::CacheLayout;
use platform::Background;

/// One planned reservation of switch-time host region units for a context class: the attachment
/// that binds the class to its canonical region, and the units the class's tail takes there, one
/// a block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SwitchHostPlan {
    pub(super) class: u8,
    pub(super) is_new: bool,
    pub(super) attachment: HostAttachment,
    pub(super) units: u32,
}

/// The reservations of switch-time host region units the stores of one reclaim take, one per
/// context class whose tail needs host copies (`(class, reservation, units granted)`), ended at
/// the Storage Server when dropped: once the reclaim's demotions and yielding stores ended, or
/// when it fails or is cancelled first. A reservation also ends with its session and when its
/// region detaches.
pub(crate) struct HostReservations<'a> {
    head: &'a StorageClient,
    by_class: Vec<(u8, u64, u32)>,
    /// Reservations a class's renewed reservation replaced ([`renew_switch_host`]): the stores
    /// already queued under them still take their units, so they end with the others.
    superseded: Vec<u64>,
}

impl<'a> HostReservations<'a> {
    /// No reservation: a reclaim whose tail needs no host copy.
    pub(in crate::process::updates::operations) fn none(head: &'a StorageClient) -> Self {
        Self {
            head,
            by_class: Vec::new(),
            superseded: Vec::new(),
        }
    }

    /// Takes over the reservations of `renewed`: each replaces this one's reservation of its
    /// class, which ends with the others when this one is dropped.
    fn adopt(&mut self, mut renewed: HostReservations<'a>) {
        for entry in std::mem::take(&mut renewed.by_class) {
            match self.by_class.iter_mut().find(|held| held.0 == entry.0) {
                Some(held) => {
                    self.superseded.push(held.1);
                    *held = entry;
                }
                None => self.by_class.push(entry),
            }
        }
    }

    /// The reservations as the scheduler's stores name them.
    pub(crate) fn reservations(&self) -> Reservations {
        Reservations::new(self.by_class.clone())
    }

    /// The reservations the stores take now, `(class, reservation, units granted)`.
    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<(u8, u64, u32)> {
        self.by_class.clone()
    }

    /// The context classes that hold a reservation.
    #[cfg(test)]
    pub(super) fn classes(&self) -> Vec<u8> {
        self.by_class.iter().map(|&(class, ..)| class).collect()
    }
}

impl std::fmt::Debug for HostReservations<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostReservations")
            .field("by_class", &self.by_class)
            .finish_non_exhaustive()
    }
}

impl Drop for HostReservations<'_> {
    fn drop(&mut self) {
        let superseded = self
            .superseded
            .iter()
            .map(|&reservation| (None, reservation));
        let held = self
            .by_class
            .iter()
            .map(|&(class, reservation, _)| (Some(class), reservation));
        for (class, reservation) in superseded.chain(held) {
            // A reservation the server cannot end ends with the session or the region's
            // detachment; what it still holds stays out of other stores' reach until then.
            if let Err(error) = self.head.end_reservation(reservation) {
                tracing::warn!(
                    ?class,
                    reservation,
                    %error,
                    "ending a reservation of switch-time host region units failed"
                );
            }
        }
    }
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

/// Plans, for every context class of `cache_layout` whose tail needs host copies
/// (`tail_by_class[c] > 0`) and that lacks a permanent `host_tier = true` host region, the
/// reservation of its tail's units in the class's canonical switch-time host region. A unit holds
/// a block's host copy on one rank (`Class::host_bytes`: its pages, then the scales of the fields
/// it stores in E4M3).
///
/// The attachment binds the class to the region and grows nothing (its `units` are none): the
/// units the reclaim's stores take are those the reservation states, and the Storage Server grows
/// the region by exactly the units it lacks for them. Each region's address range (`limit`) is
/// the whole budget in the region's units, reserved once when the region is first attached, as a
/// region's address range cannot change once its parts exist.
pub(super) fn build_switch_host_plans(
    config: &EngineConfig,
    cache_layout: &CacheLayout,
    open: &Open,
    tail_by_class: &[u32],
    attached: &[AttachedHost],
    budget: u64,
) -> Vec<SwitchHostPlan> {
    if config.kv_cache.host_tier || !config.kv_cache.prefix_caching {
        return Vec::new();
    }

    let mut plans = Vec::new();
    for (idx, class_decl) in open.classes.iter().enumerate() {
        let Ok(class) = u8::try_from(idx) else {
            break;
        };
        if class_decl.context.is_none() || class_decl.host.is_some() || class_decl.pages.is_empty()
        {
            continue;
        }
        let units = tail_by_class.get(idx).copied().unwrap_or(0);
        if units == 0 {
            continue;
        }

        let Some(class_layout) = cache_layout.classes.get(idx) else {
            continue;
        };
        let part_bytes = class_layout.host_bytes().max(1);
        let (tensor, parts) = group_host_parts(config, open, class);
        let unit_bytes = part_bytes.saturating_mul(tensor).max(1);

        let existing = attached.iter().find(|entry| entry.class == class);
        let cur_active = existing.map_or(0, |entry| entry.active_units);
        let cur_limit = existing.map_or(0, |entry| entry.limit_units);
        // The address range the budget allows this region, which every replica of a shared
        // region names alike.
        let budget_units = u32::try_from(budget / unit_bytes).unwrap_or(u32::MAX);
        let limit = budget_units.max(cur_limit).max(cur_active);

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
                    units: 0,
                    limit,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                bindings: vec![(class, 1)],
                parts,
            },
            units,
        });
    }
    plans
}

/// What reserving switch-time host region units reads: the engine's parts, the GPU whose demand
/// it serves, and whether the work it serves was cancelled meanwhile.
pub(in crate::process::updates::operations) struct HostContext<'a, 'b> {
    pub(in crate::process::updates::operations) background: &'b Background,
    pub(in crate::process::updates::operations) schedulers: &'b [Sender<Message>],
    pub(in crate::process::updates::operations) head: &'a StorageClient,
    pub(in crate::process::updates::operations) binding: &'b WeightBinding,
    pub(in crate::process::updates::operations) switch_host: &'b Mutex<ReclaimState>,
    pub(in crate::process::updates::operations) config: &'b EngineConfig,
    pub(in crate::process::updates::operations) gpu: [u8; 16],
    pub(in crate::process::updates::operations) host_link_bps: Option<u64>,
    pub(in crate::process::updates::operations) is_cancelled: &'b dyn Fn() -> bool,
}

/// The most active units the region of `class` may hold within the deployment's host `budget`:
/// what the budget leaves past the active units of the other switch-time regions `attached`
/// holds, in the region's units of `unit_bytes`.
pub(super) fn budget_limit(
    budget: u64,
    attached: &[AttachedHost],
    class: u8,
    unit_bytes: u64,
) -> u32 {
    let others = attached
        .iter()
        .filter(|entry| entry.class != class)
        .fold(0u64, |held, entry| {
            held.saturating_add(u64::from(entry.active_units).saturating_mul(entry.unit_bytes))
        });
    u32::try_from(budget.saturating_sub(others) / unit_bytes.max(1)).unwrap_or(u32::MAX)
}

/// Reserves, in the switch-time host region of every class whose tail needs host copies
/// (`tail_by_class`, from `Message::TailDemand`), the exact units the class's tail takes, when
/// `kv_cache.host_tier = false`: attaches a region not yet attached (binding its class, growing
/// nothing), asks the Storage Server for the reservation, which grows the region by exactly the
/// units it lacks within the deployment's host budget ([`host_budget`]) and the host's memory,
/// maps the regions' new active prefix on every rank and on the hosts of the other ranks, and
/// opens the classes to stores at the schedulers.
///
/// Returns the reservations, which the reclaim's stores name and which end when dropped, or the
/// host bytes the tail lacks when some class's reservation cannot be held, having reserved
/// nothing then: the reclaim demotes and preempts nothing for a tail it cannot keep.
pub(super) fn reserve_switch_host<'a>(
    background: &Background,
    ctx: &ReleaseContext<'a>,
    tail_by_class: &[u32],
) -> Result<std::result::Result<HostReservations<'a>, u64>> {
    let is_cancelled = || ctx.is_cancelled();
    let host = HostContext {
        background,
        schedulers: ctx.schedulers,
        head: ctx.head,
        binding: ctx.binding,
        switch_host: ctx.switch_host,
        config: ctx.config,
        gpu: ctx.gpu,
        host_link_bps: ctx.host_link_bps,
        is_cancelled: &is_cancelled,
    };
    reserve_switch_host_with_cache(&host, ctx.cache.as_deref(), tail_by_class)
}

/// [`reserve_switch_host`] over a borrowed [`HostContext`], shared by switch reclaim and the
/// leaving epoch's request-granular hand over (`operations::handover`).
pub(in crate::process::updates::operations) fn reserve_switch_host_for<'a>(
    ctx: &HostContext<'a, '_>,
    tail_by_class: &[u32],
) -> Result<std::result::Result<HostReservations<'a>, u64>> {
    let cache = ctx.binding.cache_layout();
    reserve_switch_host_with_cache(ctx, cache.as_deref(), tail_by_class)
}

fn reserve_switch_host_with_cache<'a>(
    ctx: &HostContext<'a, '_>,
    cache: Option<&CacheLayout>,
    tail_by_class: &[u32],
) -> Result<std::result::Result<HostReservations<'a>, u64>> {
    let mut reserved = HostReservations::none(ctx.head);
    if !ctx.config.kv_cache.prefix_caching
        || tail_by_class.iter().all(|&count| count == 0)
        || (ctx.is_cancelled)()
    {
        return Ok(Ok(reserved));
    }
    if ctx.config.kv_cache.host_tier {
        return reserve_permanent_host(ctx, tail_by_class);
    }

    let host_op = lock(ctx.switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    if (ctx.is_cancelled)() {
        return Ok(Ok(reserved));
    }

    let (open, _) = epoch::session(ctx.head)?;
    let mut attached = lock(ctx.switch_host).attached_hosts();
    // Every rank of the deployment lays its cache out alike: a unit of a class's region holds
    // one block's host copy as that layout states it.
    let cache_layout = cache.ok_or_else(|| {
        anyhow::anyhow!(
            "the epoch states no cache layout, by which a switch-time host region holds its blocks"
        )
    })?;
    let budget = host_budget(ctx.config);
    let plans = build_switch_host_plans(
        ctx.config,
        cache_layout,
        &open,
        tail_by_class,
        &attached,
        budget,
    );
    let reopened = lock(ctx.switch_host).reopen_hosts();
    if !reopened.is_empty() {
        let _ = ask(ctx.schedulers, |reply| {
            Message::AttachHost(reopened.clone(), ctx.host_link_bps, reply)
        })?;
    }
    if plans.is_empty() {
        return Ok(Ok(reserved));
    }

    let mut newly_server_attached: Vec<String> = Vec::new();
    let mut grown_specs: Vec<HostAttachment> = Vec::new();
    let mut mapped_entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut committed_records: Vec<AttachedHost> = Vec::new();
    // Pre-existing regions grown on the Storage Server during this round: even if a later class
    // fails or hits a budget shortfall, these regions remain attached at their new `active_units`
    // on the Storage Server, so their newly active prefix must still be mapped on ranks and
    // recorded in `ReclaimState` to prevent stale budget accounting or unmapped host leases.
    let mut preexisting_grown_specs: Vec<HostAttachment> = Vec::new();
    let mut preexisting_mapped_entries: Vec<(u8, String, u64, u8)> = Vec::new();
    let mut preexisting_committed_records: Vec<AttachedHost> = Vec::new();
    let mut new_classes: Vec<u8> = Vec::new();
    let mut parts_attached = false;
    let mut scheduler_attempted = false;
    let mut missing = 0u64;

    let attach_result: Result<()> = (|| {
        for plan in plans {
            let class = plan.class;
            let name = plan.attachment.region.name.clone();
            let part_bytes = plan.attachment.region.part_bytes;
            let unit_bytes = plan.attachment.region.unit_bytes;
            let mut spec = plan.attachment.clone();
            let known = attached.iter().find(|entry| entry.class == class).cloned();
            let (region_number, attached_units, limit_units) = match &known {
                Some(entry) => (entry.region_number, entry.active_units, entry.limit_units),
                None => {
                    let (number, units, limit) =
                        ctx.head.attach_host_with_limit(plan.attachment.clone())?;
                    newly_server_attached.push(name.clone());
                    new_classes.push(class);
                    let limit = if limit > 0 {
                        limit.max(units)
                    } else {
                        units.max(spec.region.limit)
                    };
                    (number, units, limit)
                }
            };
            let most = budget_limit(budget, &attached, class, unit_bytes);
            // The reservation grows the region only by the units of `plan.units` it lacks, so the
            // region holds at most `attached_units + plan.units` active units after it, and never
            // more than `most`. This process's parts register those units before the Storage
            // Server is asked, so no step's host page lease lands in an unregistered segment
            // ([`WeightBinding::register_host_ahead`]).
            ctx.binding.register_host_ahead(
                ctx.background,
                Some(ctx.head.deployment()),
                &name,
                attached_units.saturating_add(plan.units).min(most),
            )?;
            let mut asked = ctx.head.reserve_host(name.clone(), (plan.units, most))?;
            if let Err(lacking) = asked {
                // The class's host copies that no request holds and no device keeps are cache the
                // host may give up now: once the schedulers released up to the units lacking and
                // the pool answered their evictions, the pool answers the reservation again from
                // the free units it then holds.
                if release_host_cache(ctx.schedulers, class, lacking)? > 0 {
                    asked = ctx.head.reserve_host(name.clone(), (plan.units, most))?;
                }
            }
            let active = match asked {
                Ok((reservation, active)) => {
                    reserved.by_class.push((class, reservation, plan.units));
                    active
                }
                Err(lacking) => {
                    missing = u64::from(lacking).saturating_mul(unit_bytes);
                    tracing::info!(
                        gpu = %platform::DeviceUuid(ctx.gpu),
                        class,
                        region = %name,
                        units = plan.units,
                        lacking,
                        missing,
                        budget_units = most,
                        "the host cannot hold the reservation a reclaim tail needs"
                    );
                    attached_units
                }
            };
            let record = AttachedHost {
                class,
                name: name.clone(),
                region_number,
                active_units: active,
                limit_units: limit_units.max(active),
                unit_bytes,
            };
            match attached.iter_mut().find(|entry| entry.class == class) {
                Some(entry) => *entry = record.clone(),
                None => attached.push(record.clone()),
            }
            committed_records.push(record.clone());
            if known.is_none() || active > attached_units {
                spec.region.units = active;
                spec.region.limit = limit_units.max(active);
                if known.is_some() && active > attached_units {
                    preexisting_grown_specs.push(spec.clone());
                    preexisting_mapped_entries.push((
                        class,
                        name.clone(),
                        part_bytes,
                        region_number,
                    ));
                    preexisting_committed_records.push(record);
                }
                grown_specs.push(spec);
                mapped_entries.push((class, name.clone(), part_bytes, region_number));
            }
            tracing::info!(
                gpu = %platform::DeviceUuid(ctx.gpu),
                class,
                region = %name,
                region_number,
                units = plan.units,
                active_units = active,
                limit_units,
                part_bytes,
                "reserved switch-time host region units for KV reclaim offload"
            );
            if missing > 0 {
                return Ok(());
            }
        }

        ctx.binding
            .attach_temporary_host_parts(
                ctx.background,
                ctx.head,
                &grown_specs,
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

    let failed = attach_result.is_err() || missing > 0;
    if failed {
        // Nothing of this reservation round's reservations or brand-new regions stays: the
        // reservations end on drop, and regions newly attached by this round are detached again.
        drop(reserved);
        if scheduler_attempted && !new_classes.is_empty() {
            let _ = ask(ctx.schedulers, |reply| {
                Message::DetachHost(new_classes.clone(), reply)
            });
        }
        if parts_attached && !newly_server_attached.is_empty() {
            ctx.binding
                .detach_temporary_host_parts(&newly_server_attached);
        }
        for name in &newly_server_attached {
            if let Ok(true) = ctx.head.detach_host(name.clone()) {
                ctx.binding
                    .host_parts()
                    .evict_region(Some(ctx.head.deployment()), name);
            }
        }
        // Any pre-existing host region that already grew on the Storage Server before a later
        // class failed stays at its new `active_units` server-side: ensure its newly active prefix
        // is mapped on ranks and commit its updated `AttachedHost` record so `ReclaimState` and
        // rank mappings never diverge from the Storage Server.
        if !preexisting_committed_records.is_empty() {
            let mut preexisting_mapped = parts_attached;
            if !preexisting_mapped && !preexisting_grown_specs.is_empty() {
                match ctx.binding.attach_temporary_host_parts(
                    ctx.background,
                    ctx.head,
                    &preexisting_grown_specs,
                    &preexisting_mapped_entries,
                    &[],
                ) {
                    Ok(()) => preexisting_mapped = true,
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            "mapping already-grown switch-time host prefix during partial-failure rollback failed"
                        );
                    }
                }
            }
            if preexisting_mapped {
                let mut state = lock(ctx.switch_host);
                for record in preexisting_committed_records {
                    state.upsert_attached_host(record);
                }
            }
        }
        attach_result?;
        return Ok(Err(missing));
    }

    let mut state = lock(ctx.switch_host);
    for record in committed_records {
        state.upsert_attached_host(record);
    }
    Ok(Ok(reserved))
}

/// Reserves host units for switch-time reclaim/handover on a deployment whose classes already
/// carry permanent `host_tier = true` host regions.
///
/// Unlike temporary switch-time host regions, permanent host regions are never attached, grown,
/// closed, or detached by a reclaim (`limit = 0` in `reserve_host`). When a full permanent host
/// region answers `Err(lacking)`, this evicts up to `lacking` oldest LRU host-only blocks via
/// `Message::EvictHost` (`release_host_cache`) and retries the reservation so `DemoteUnheld` and
/// yielding `BoundMode::Reclaim` stores hold dedicated units instead of failing with `Shortage`.
fn reserve_permanent_host<'a>(
    ctx: &HostContext<'a, '_>,
    tail_by_class: &[u32],
) -> Result<std::result::Result<HostReservations<'a>, u64>> {
    let mut reserved = HostReservations::none(ctx.head);
    let host_op = lock(ctx.switch_host).host_op_lock();
    let _host_guard = lock(&host_op);
    if (ctx.is_cancelled)() {
        return Ok(Ok(reserved));
    }

    let (open, _) = epoch::session(ctx.head)?;
    for (class_index, &blocks) in tail_by_class.iter().enumerate() {
        if blocks == 0 {
            continue;
        }
        let Ok(class) = u8::try_from(class_index) else {
            continue;
        };
        let Some((region_idx, units_per_block)) =
            open.classes.get(class_index).and_then(|decl| decl.host)
        else {
            continue;
        };
        let Some(region) = open.regions.get(usize::from(region_idx)) else {
            continue;
        };
        if region.tier != Medium::Host {
            continue;
        }
        let units = blocks.saturating_mul(units_per_block.max(1));
        if units == 0 {
            continue;
        }
        let name = region.name.clone();
        // `limit = 0` reserves strictly from existing units of the permanent host region without
        // growing past its already-mapped active span.
        let mut asked = ctx.head.reserve_host(name.clone(), (units, 0))?;
        while let Err(lacking) = asked {
            if (ctx.is_cancelled)() {
                return Ok(Ok(HostReservations::none(ctx.head)));
            }
            let freed = release_host_cache(ctx.schedulers, class, lacking)?;
            if freed == 0 {
                break;
            }
            let next = ctx.head.reserve_host(name.clone(), (units, 0))?;
            if let Err(still_lacking) = next
                && still_lacking >= lacking
            {
                asked = Err(still_lacking);
                break;
            }
            asked = next;
        }
        match asked {
            Ok((reservation, _)) => {
                reserved.by_class.push((class, reservation, units));
            }
            Err(lacking) => {
                let missing = u64::from(lacking).saturating_mul(region.unit_bytes);
                tracing::info!(
                    gpu = %platform::DeviceUuid(ctx.gpu),
                    class,
                    region = %name,
                    units,
                    lacking,
                    missing,
                    "permanent host tier cannot satisfy reclaim reservation after LRU eviction"
                );
                drop(reserved);
                return Ok(Err(missing));
            }
        }
    }
    Ok(Ok(reserved))
}

/// Renews, for every class `needs` names (`(class, units)`), the reservation of `reservations`
/// with a fresh one of exactly those units: a yielding bound found that the stores it is to make
/// before its requests give way need them ([`crate::scheduler::Bounded::Short`]), having
/// preempted nothing and stored nothing. The fresh reservations are made as the reclaim's first
/// ones are ([`reserve_switch_host`]); each replaces its class's in `reservations`, the replaced
/// one ending with the others. Returns the host bytes lacking when the host cannot hold some
/// class's units, having renewed nothing then.
pub(super) fn renew_switch_host<'a>(
    background: &Background,
    ctx: &ReleaseContext<'a>,
    reservations: &mut HostReservations<'a>,
    needs: &[(u8, u32)],
) -> Result<std::result::Result<(), u64>> {
    let mut by_class: Vec<u32> = Vec::new();
    for &(class, units) in needs {
        let index = usize::from(class);
        if by_class.len() <= index {
            by_class.resize(index + 1, 0);
        }
        by_class[index] = units;
    }
    match reserve_switch_host(background, ctx, &by_class)? {
        Ok(renewed) => {
            // Only a class the reclaim reserved for can be short, and its region is attached:
            // a renewal that reserves no unit for such a class would bound the tail again with
            // the same reservations.
            if let Some(&(class, _)) = needs
                .iter()
                .find(|&&(class, _)| !renewed.by_class.iter().any(|held| held.0 == class))
            {
                anyhow::bail!(
                    "a yielding bound needs host units of class {class}, for which the reclaim \
                     reserves none"
                );
            }
            reservations.adopt(renewed);
            Ok(Ok(()))
        }
        Err(missing) => Ok(Err(missing)),
    }
}

/// Has the schedulers, one after the other, give up the host copies of `class` that no request
/// holds and no device keeps, up to `units` units in all (`Message::EvictHost`), each answering
/// once the pool evicted them. Returns the units the evictions released.
fn release_host_cache(schedulers: &[Sender<Message>], class: u8, units: u32) -> Result<u32> {
    let mut released = 0u32;
    for inbox in schedulers {
        let remaining = units.saturating_sub(released);
        if remaining == 0 {
            break;
        }
        let freed = ask(std::slice::from_ref(inbox), |reply| {
            Message::EvictHost(class, remaining, reply)
        })?
        .into_iter()
        .next()
        .unwrap_or(0);
        released = released.saturating_add(freed);
    }
    Ok(released)
}

/// The host bytes the switch-time host regions of a deployment of `config` may take together on
/// a host: the deployment's typed statement of the host memory its KV may take there,
/// `kv_cache_config.host_gib`, which the daemon requires of a package that caches prefixes
/// without a host tier, and none for a configuration built otherwise. The budget is the
/// deployment's configuration, not a share of the memory the host has available at the moment of
/// a switch: the host's Storage Server admits each region part whole against the memory it
/// measures then (less its reserve) and refuses one it cannot hold, so the budget only bounds
/// what the deployment may ask for. A tail the budget cannot hold is refused with the bytes it
/// lacks ([`reserve_switch_host`]), which the reclaim reports.
fn host_budget(config: &EngineConfig) -> u64 {
    config
        .kv_cache
        .host_gib
        .map_or(0, |gib| gib.get().saturating_mul(1 << 30))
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
/// The regions may stay attached as long as they hold blocks: an attachment is planned within
/// the deployment's host budget ([`host_budget`]) and admitted whole by the host's Storage
/// Server, so what they hold never exceeds what the deployment states it may take.
pub(crate) fn close_switch_hosts(
    schedulers: &[Sender<Message>],
    head: &StorageClient,
    binding: &WeightBinding,
    switch_host: &Mutex<ReclaimState>,
) -> Result<()> {
    let number = {
        let host_op = lock(switch_host).host_op_lock();
        let _host_guard = lock(&host_op);

        match lock(switch_host).begin_close() {
            Some(number) => number,
            // No region is attached, or a close of them already waits for their blocks.
            None => return Ok(()),
        }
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
                if retired {
                    binding
                        .host_parts()
                        .evict_region(Some(head.deployment()), &entry.name);
                }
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
