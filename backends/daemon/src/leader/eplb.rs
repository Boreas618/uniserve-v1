//! Automatic zero-downtime Expert Parallelism Load Balancing (EPLB) driven by the daemon leader.
//!
//! Reads per-replica sliding windows of `hlse_expert_tokens_total` (emitted asynchronously by each
//! engine rank from `ForwardStats::expert_tokens`), computes a deterministic physical placement
//! (`replicate_experts` + `balanced_packing`, supporting both pure permutations and
//! `moe_config.redundant_experts` replicas), and applies improved layers in-epoch via
//! [`super::experts::reorder`] (`PrepareExperts` -> copy stream -> `CommitExperts` ->
//! `ResizeCache(Grow)`).
//!
//! Disabled unless `moe_config.eplb` is explicitly configured; every threshold and cadence comes
//! strictly from [`proto::config::EplbConfig`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use proto::config::{EngineConfig, EplbConfig, WorkerGroupRole};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::leader::{Leader, experts};
use crate::observation::Stats;

/// Canonical initial physical expert order of length `logical_experts + redundant_experts`:
/// `0..logical_experts` followed by `0..redundant_experts` modulo `logical_experts`.
#[must_use]
pub(crate) fn canonical_order(logical_experts: usize, redundant_experts: usize) -> Vec<u32> {
    if logical_experts == 0 {
        return Vec::new();
    }
    let mut order = Vec::with_capacity(logical_experts + redundant_experts);
    for expert in 0..logical_experts {
        order.push(expert as u32);
    }
    for replica in 0..redundant_experts {
        order.push((replica % logical_experts) as u32);
    }
    order
}

/// Allocates `physical_experts` replicas across `loads.len()` logical experts using greedy
/// D'Hondt apportionment (`argmax_e (loads[e] / replicas[e])`, lowest-index tie-break),
/// returning one `(logical_expert_id, discrete_replica_load)` item per physical slot.
///
/// Under deterministic per-rank static routing across `ep_ranks` ranks, `c` replicas split the
/// `ep_ranks` ranks into `ep_ranks % c` replicas receiving `ceil(ep_ranks / c) / ep_ranks` of
/// `load` and the remainder receiving `floor(ep_ranks / c) / ep_ranks`. Emitting these exact
/// discrete shares lets [`balanced_packing`] place heavy replicas on distinct low-load ranks
/// (lowest slot index first, matching `resolve_expert_order`'s lowest-slot tie-break).
#[must_use]
pub(crate) fn replicate_experts(
    loads: &[f64],
    physical_experts: usize,
    ep_ranks: usize,
) -> Vec<(u32, f64)> {
    let logical = loads.len();
    if logical == 0 || physical_experts < logical {
        return Vec::new();
    }
    let mut replicas = vec![1usize; logical];
    let extra = physical_experts - logical;
    for _ in 0..extra {
        let mut best_expert = 0usize;
        let mut best_score = -1.0f64;
        for (expert, (&load, &count)) in loads.iter().zip(&replicas).enumerate() {
            let score = load / (count as f64);
            if score > best_score {
                best_score = score;
                best_expert = expert;
            }
        }
        replicas[best_expert] += 1;
    }

    let mut items = Vec::with_capacity(physical_experts);
    let ranks = ep_ranks.max(1);
    for (expert, (&load, &count)) in loads.iter().zip(&replicas).enumerate() {
        if count == 1 || ranks == 1 {
            items.push((expert as u32, load));
            continue;
        }
        let base_ranks = ranks / count;
        let extra_ranks = ranks % count;
        for rep in 0..count {
            let assigned = base_ranks + usize::from(rep < extra_ranks);
            let share = load * (assigned as f64 / ranks as f64);
            items.push((expert as u32, share));
        }
    }
    items
}

/// Deterministic LPT bin-packing of `items` (`(logical_id, per_replica_load)`) into `ep_ranks`
/// equal-sized rank bins (`items.len() / ep_ranks` physical slots per rank).
///
/// Replicas of the same logical expert are placed on distinct ranks first so per-rank local-first
/// routing maximizes NVLink-free local hits and cross-rank parallelism while minimizing peak rank
/// load.
#[must_use]
pub(crate) fn balanced_packing(items: &[(u32, f64)], ep_ranks: usize) -> Vec<u32> {
    if items.is_empty() || ep_ranks == 0 || !items.len().is_multiple_of(ep_ranks) {
        return Vec::new();
    }
    let held = items.len() / ep_ranks;
    let mut sorted = items.to_vec();
    sorted.sort_by(|(id_a, load_a), (id_b, load_b)| {
        load_b.total_cmp(load_a).then_with(|| id_a.cmp(id_b))
    });

    let mut pack_loads = vec![0.0f64; ep_ranks];
    let mut pack_slots: Vec<Vec<u32>> = vec![Vec::with_capacity(held); ep_ranks];

    for (logical_id, load) in sorted {
        let mut best_pack = 0usize;
        let mut best_key: Option<(usize, u64, usize)> = None;
        for pack in 0..ep_ranks {
            if pack_slots[pack].len() >= held {
                continue;
            }
            let dup_count = pack_slots[pack]
                .iter()
                .filter(|&&existing| existing == logical_id)
                .count();
            let load_bits = pack_loads[pack].to_bits();
            let candidate = (dup_count, load_bits, pack);
            if best_key.is_none_or(|current| candidate < current) {
                best_key = Some(candidate);
                best_pack = pack;
            }
        }
        pack_slots[best_pack].push(logical_id);
        pack_loads[best_pack] += load;
    }

    let mut phy2log = Vec::with_capacity(items.len());
    for mut slots in pack_slots {
        slots.sort_unstable();
        phy2log.extend(slots);
    }
    phy2log
}

/// Computes `max_rank_load / mean_rank_load` across `ep_ranks` for `order` (`phy2log`) under
/// `loads` (`[logical_experts]`), modeling the exact deterministic local-first + balanced remote
/// per-rank routing table used by the model.
#[must_use]
pub(crate) fn rank_imbalance_ratio(loads: &[f64], order: &[u32], ep_ranks: usize) -> f64 {
    let logical = loads.len();
    if logical == 0
        || ep_ranks <= 1
        || order.len() < logical
        || !order.len().is_multiple_of(ep_ranks)
    {
        return 1.0;
    }
    let total_load: f64 = loads.iter().sum();
    if total_load <= 0.0 {
        return 1.0;
    }
    let held = order.len() / ep_ranks;
    let mut replicas: Vec<Vec<usize>> = vec![Vec::new(); logical];
    for (slot, &expert) in order.iter().enumerate() {
        if let Some(list) = replicas.get_mut(expert as usize) {
            list.push(slot);
        }
    }

    let mut rank_loads = vec![0.0f64; ep_ranks];
    let per_rank_fraction = 1.0 / (ep_ranks as f64);
    for (expert, reps) in replicas.iter().enumerate() {
        if reps.is_empty() {
            continue;
        }
        let load = loads[expert];
        if load <= 0.0 {
            continue;
        }
        if reps.len() == 1 {
            rank_loads[reps[0] / held] += load;
            continue;
        }
        // Mirror `resolve_expert_order`: each rank `r` routes `load / ep_ranks` to its
        // deterministic chosen replica (local-first, then least-loaded replica).
        let mut assigned_counts = vec![0usize; reps.len()];
        let mut rank_choice = vec![None::<usize>; ep_ranks];
        for (r, choice) in rank_choice.iter_mut().enumerate() {
            let best_local = reps
                .iter()
                .enumerate()
                .filter(|(_, p)| **p / held == r)
                .min_by_key(|(idx, p)| (assigned_counts[*idx], **p))
                .map(|(idx, _)| idx);
            if let Some(idx) = best_local {
                assigned_counts[idx] += 1;
                *choice = Some(idx);
            }
        }
        for choice in &mut rank_choice {
            if choice.is_none() {
                let best = reps
                    .iter()
                    .enumerate()
                    .min_by_key(|(idx, p)| (assigned_counts[*idx], **p))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                assigned_counts[best] += 1;
                *choice = Some(best);
            }
        }
        for chosen in rank_choice.into_iter().flatten() {
            let dst_rank = reps[chosen] / held;
            rank_loads[dst_rank] += load * per_rank_fraction;
        }
    }

    let mean = total_load / (ep_ranks as f64);
    let max_load = rank_loads.into_iter().fold(0.0f64, f64::max);
    if mean > 0.0 { max_load / mean } else { 1.0 }
}

/// Plans updated per-layer physical expert orders for every observed routed layer whose rank-load
/// imbalance meets `config.min_imbalance_ratio` and strictly improves after rebalancing.
///
/// Returns `None` when no layer warrants rebalancing.
#[must_use]
pub(crate) fn plan_rebalance(
    current_order: &BTreeMap<String, Vec<u32>>,
    observed: &BTreeMap<String, BTreeMap<u32, u64>>,
    logical_experts_by_layer: &BTreeMap<String, usize>,
    ep_ranks: usize,
    redundant_experts: usize,
    config: &EplbConfig,
) -> Option<BTreeMap<String, Vec<u32>>> {
    if ep_ranks <= 1 || !config.min_imbalance_ratio.is_finite() || config.min_imbalance_ratio <= 1.0
    {
        return None;
    }
    let min_tokens = config.min_layer_tokens.get();
    let mut updated = current_order.clone();
    let mut changed = false;

    for (layer, counts) in observed {
        let Some(&logical) = logical_experts_by_layer.get(layer) else {
            continue;
        };
        let physical = logical.saturating_add(redundant_experts);
        if logical == 0 || !physical.is_multiple_of(ep_ranks) {
            continue;
        }
        let total: u64 = counts.values().copied().sum();
        if total < min_tokens {
            continue;
        }
        let mut loads = vec![0.0f64; logical];
        for (&expert, &count) in counts {
            if let Some(slot) = loads.get_mut(expert as usize) {
                *slot = count as f64;
            }
        }

        let serving = current_order
            .get(layer)
            .filter(|order| order.len() == physical)
            .cloned()
            .unwrap_or_else(|| canonical_order(logical, redundant_experts));
        let current_ratio = rank_imbalance_ratio(&loads, &serving, ep_ranks);
        if current_ratio < config.min_imbalance_ratio {
            continue;
        }

        let items = replicate_experts(&loads, physical, ep_ranks);
        let candidate = balanced_packing(&items, ep_ranks);
        if candidate.len() != physical || candidate == serving {
            continue;
        }
        let candidate_ratio = rank_imbalance_ratio(&loads, &candidate, ep_ranks);
        if candidate_ratio < current_ratio {
            updated.insert(layer.clone(), candidate);
            changed = true;
        }
    }

    changed.then_some(updated)
}

/// Expert-parallel shard count for `config` (0 or 1 when routed experts are not sharded).
fn ep_ranks_of(config: &EngineConfig) -> usize {
    if !config.moe.expert_parallel {
        return config.parallel.tensor_parallel_size.get();
    }
    let groups = &config.parallel.worker_groups;
    let dedicated: usize = groups
        .iter()
        .filter(|group| group.role == WorkerGroupRole::Experts)
        .map(|group| group.ranks.len())
        .sum();
    if dedicated > 0 {
        return dedicated;
    }
    if config.expert_union() {
        return groups
            .iter()
            .filter(|group| group.role.serves_requests())
            .map(|group| group.ranks.len())
            .sum();
    }
    config.parallel.tensor_parallel_size.get()
}

/// Resolves each observed layer's exact logical expert count from `observed_widths` (recorded
/// directly from `ForwardStats::expert_tokens` vector lengths) or an already-serving
/// `expert_order`. Layers whose exact width is not yet known are skipped until reported.
fn resolve_logical_experts(
    current_order: &BTreeMap<String, Vec<u32>>,
    observed_widths: &BTreeMap<String, usize>,
    redundant_experts: usize,
) -> BTreeMap<String, usize> {
    let mut counts = observed_widths.clone();
    for (layer, order) in current_order {
        if let Some(logical) = order.len().checked_sub(redundant_experts)
            && logical > 0
        {
            counts.entry(layer.clone()).or_insert(logical);
        }
    }
    counts
}

/// Periodic leader task that evaluates `moe_config.eplb` per serving replica and triggers
/// zero-downtime [`experts::reorder`] when live expert load imbalance exceeds the configured
/// threshold.
pub(crate) async fn run(leader: Arc<Leader>, stats: Stats, stop: CancellationToken) {
    let period = stats.fine_width_duration();
    let mut ticks = tokio::time::interval(period);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut last_rebalance: HashMap<usize, Instant> = HashMap::new();

    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticks.tick() => {}
        }

        if leader.updater().in_flight().is_some() {
            continue;
        }

        for replica in leader.replicas() {
            let Some(client) = replica.client() else {
                continue;
            };
            let snapshot = {
                let guard = service::lock(&replica.serving);
                let Some(served) = guard.0.as_ref() else {
                    continue;
                };
                let Some(eplb) = served.engine_config.moe.eplb.clone() else {
                    continue;
                };
                (
                    eplb,
                    served.engine_config.moe.redundant_experts,
                    served.engine_config.moe.expert_order.clone(),
                    ep_ranks_of(&served.engine_config),
                )
            };
            let (eplb, redundant, current_order, ep_ranks) = snapshot;
            if ep_ranks <= 1 {
                continue;
            }
            let interval = Duration::from_secs(eplb.rebalance_interval_secs.get());
            if last_rebalance
                .get(&replica.ordinal)
                .is_some_and(|at| at.elapsed() < interval)
            {
                continue;
            }
            let Ok(_guard) = replica.replacing.try_lock() else {
                continue;
            };

            let window = Duration::from_secs(eplb.window_secs.get());
            let observed = stats.expert_tokens(replica.ordinal, window);
            if observed.is_empty() {
                continue;
            }
            let observed_widths = stats.expert_layer_widths();
            let logical_counts =
                resolve_logical_experts(&current_order, &observed_widths, redundant as usize);
            let Some(target_order) = plan_rebalance(
                &current_order,
                &observed,
                &logical_counts,
                ep_ranks,
                redundant as usize,
                &eplb,
            ) else {
                continue;
            };

            info!(
                replica = replica.ordinal,
                layers = target_order.len(),
                redundant_experts = redundant,
                ep_ranks,
                "eplb triggering zero-downtime expert rebalance"
            );
            last_rebalance.insert(replica.ordinal, Instant::now());
            let applied = target_order.clone();
            match experts::reorder(
                replica.ordinal,
                &client,
                &current_order,
                &target_order,
                redundant,
                || {
                    if let Some(served) = service::lock(&replica.serving).0.as_mut() {
                        served.engine_config.moe.expert_order = applied;
                    }
                },
            )
            .await
            {
                Ok(()) => {}
                Err(error) => {
                    warn!(
                        replica = replica.ordinal,
                        %error,
                        "eplb expert rebalance skipped or failed"
                    );
                }
            }
            debug!(replica = replica.ordinal, "eplb rebalance cycle completed");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;

    fn sample_config() -> EplbConfig {
        EplbConfig {
            rebalance_interval_secs: NonZeroU64::new(30).unwrap(),
            window_secs: NonZeroU64::new(30).unwrap(),
            min_imbalance_ratio: 1.05,
            min_layer_tokens: NonZeroU64::new(100).unwrap(),
        }
    }

    #[test]
    fn permutation_eplb_balances_rank_skew_across_four_ranks() {
        // 16 logical experts across 4 ranks (4/rank), 0 redundant: rank 0 holds all 4 hot experts.
        let mut loads = vec![10.0; 16];
        loads[..4].fill(100.0);
        let identity = canonical_order(16, 0);
        let before = rank_imbalance_ratio(&loads, &identity, 4);
        assert!(before > 3.0, "expected heavy initial skew, got {before}");

        let items = replicate_experts(&loads, 16, 4);
        let packed = balanced_packing(&items, 4);
        assert_eq!(packed.len(), 16);
        let after = rank_imbalance_ratio(&loads, &packed, 4);
        assert!(
            (after - 1.0).abs() < 1e-9,
            "expected exact 1.0 balance after LPT packing, got {after}"
        );
    }

    #[test]
    fn redundant_experts_split_super_hot_expert_across_ranks() {
        // 384 logical + 4 redundant = 388 physical (97/rank) across DEP4, matching EI decode EPLB.
        // Hot experts 50 & 51 start un-replicated on rank 0 under canonical_order(384, 4).
        let mut loads = vec![10.0; 384];
        loads[50] = 2000.0;
        loads[51] = 1500.0;
        let initial = canonical_order(384, 4);
        let before = rank_imbalance_ratio(&loads, &initial, 4);

        let items = replicate_experts(&loads, 388, 4);
        assert_eq!(items.len(), 388);
        let e50_reps = items.iter().filter(|(id, _)| *id == 50).count();
        let e51_reps = items.iter().filter(|(id, _)| *id == 51).count();
        assert!(
            e50_reps >= 2,
            "hot expert 50 must be replicated, got {e50_reps}"
        );
        assert!(
            e51_reps >= 2,
            "hot expert 51 must be replicated, got {e51_reps}"
        );

        let packed = balanced_packing(&items, 4);
        assert_eq!(packed.len(), 388);
        let distinct: std::collections::BTreeSet<u32> = packed.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            384,
            "every logical expert must stay covered"
        );

        // Replicas of expert 50 must be spread onto distinct ranks rather than stacked on rank 0.
        let e50_ranks: std::collections::BTreeSet<usize> = packed
            .iter()
            .enumerate()
            .filter(|(_, id)| **id == 50)
            .map(|(slot, _)| slot / 97)
            .collect();
        assert_eq!(e50_ranks.len(), e50_reps.min(4));

        let after = rank_imbalance_ratio(&loads, &packed, 4);
        assert!(
            after < before,
            "redundant EPLB must reduce rank imbalance ({before} -> {after})"
        );
        assert!(
            after < 1.15,
            "expected tight balance after EPLB, got {after}"
        );
    }

    #[test]
    fn plan_rebalance_respects_min_tokens_and_imbalance_threshold() {
        let cfg = sample_config();
        let mut logical = BTreeMap::new();
        logical.insert("layers.0.ffn".to_owned(), 8);

        // Below min_layer_tokens -> no rebalance.
        let mut low = BTreeMap::new();
        low.insert("layers.0.ffn".to_owned(), [(0u32, 50u64)].into());
        assert!(plan_rebalance(&BTreeMap::new(), &low, &logical, 4, 0, &cfg).is_none());

        // Perfectly balanced above min_layer_tokens -> below min_imbalance_ratio -> no rebalance.
        let mut balanced = BTreeMap::new();
        balanced.insert(
            "layers.0.ffn".to_owned(),
            (0u32..8).map(|e| (e, 50u64)).collect(),
        );
        assert!(plan_rebalance(&BTreeMap::new(), &balanced, &logical, 4, 0, &cfg).is_none());

        // Skewed above both thresholds -> produces balanced plan.
        let mut skewed = BTreeMap::new();
        skewed.insert(
            "layers.0.ffn".to_owned(),
            [(0u32, 200u64), (1u32, 200u64), (2u32, 10u64), (3u32, 10u64)].into(),
        );
        let planned = plan_rebalance(&BTreeMap::new(), &skewed, &logical, 4, 0, &cfg)
            .expect("skewed layer must trigger rebalance");
        assert_eq!(planned["layers.0.ffn"].len(), 8);
    }
}
