//! The experts' order (`moe_config.expert_order`) changed within the serving epoch, through
//! retained weight copy manifests.

use std::collections::{BTreeMap, BTreeSet};

use proto::request::wire;

use crate::engine::client::{EngineClient, EngineOp, EngineReply};
use crate::updates::UpdateError;

/// The order of every named layer's experts, as the request interface states it.
fn wire_orders(
    orders: &BTreeMap<String, Vec<u32>>,
) -> std::collections::HashMap<String, wire::ExpertOrder> {
    orders
        .iter()
        .map(|(module, experts)| {
            (
                module.clone(),
                wire::ExpertOrder {
                    experts: experts.clone(),
                },
            )
        })
        .collect()
}

/// One rank's prepared allocation for a new expert order: the orders it took
/// (the `PrepareExperts` report).
struct Allocation {
    orders: BTreeMap<String, Vec<u32>>,
}

impl TryFrom<wire::ExpertAllocation> for Allocation {
    type Error = String;

    fn try_from(allocation: wire::ExpertAllocation) -> Result<Self, Self::Error> {
        let _: storage::manifest::Gpu = allocation.gpu.as_slice().try_into().map_err(|_| {
            format!(
                "a rank allocated on a GPU named by {} bytes, not a UUID's 16",
                allocation.gpu.len()
            )
        })?;
        Ok(Self {
            orders: allocation
                .order
                .into_iter()
                .map(|(module, order)| (module, order.experts))
                .collect(),
        })
    }
}

/// Whether `error` reports that a wave's temporary expert staging footprint exceeded the device's
/// currently releasable KV cache headroom (`operations::shrink_for_limits`), so splitting the wave
/// into fewer layers can fit without changing serving behavior.
fn is_staging_headroom_error(error: &str) -> bool {
    error.contains("leaves a device too little room")
        || (error.contains("past the") && error.contains("a release of its tail keeps"))
}

/// Computes the deterministic list of per-layer expert-order changes needed to move from `current`
/// to `target` (including reverting removed layers to their canonical initial order).
fn changed_orders(
    current: &BTreeMap<String, Vec<u32>>,
    target: &BTreeMap<String, Vec<u32>>,
    redundant_experts: u32,
) -> Vec<(String, Vec<u32>)> {
    let mut orders: BTreeMap<String, Vec<u32>> = target
        .iter()
        .filter(|(module, order)| current.get(*module) != Some(*order))
        .map(|(module, order)| (module.clone(), order.clone()))
        .collect();
    // A layer the target no longer names takes the canonical initial order back: its logical
    // experts `0..logical` followed by `redundant_experts` initial replicas.
    for (module, order) in current {
        if !target.contains_key(module) {
            let logical = order.len().saturating_sub(redundant_experts as usize);
            orders.insert(
                module.clone(),
                super::eplb::canonical_order(logical, redundant_experts as usize),
            );
        }
    }
    orders.into_iter().collect()
}

trait ExpertWaveOps {
    fn prepare(
        &mut self,
        wave: BTreeMap<String, Vec<u32>>,
    ) -> impl std::future::Future<Output = Result<(), String>>;
    fn abort(&mut self) -> impl std::future::Future<Output = Result<(), String>>;
    fn commit(
        &mut self,
        committed: BTreeMap<String, Vec<u32>>,
    ) -> impl std::future::Future<Output = Result<(), String>>;
    fn grow_cache(&mut self) -> impl std::future::Future<Output = Result<(), String>>;
}

struct EngineWaveOps<'a>(&'a EngineClient);

impl ExpertWaveOps for EngineWaveOps<'_> {
    async fn prepare(&mut self, wave: BTreeMap<String, Vec<u32>>) -> Result<(), String> {
        prepare(self.0, &wave).await.map(|_| ())
    }

    async fn abort(&mut self) -> Result<(), String> {
        self.0.operate(EngineOp::AbortExperts).await.map(|_| ())
    }

    async fn commit(&mut self, committed: BTreeMap<String, Vec<u32>>) -> Result<(), String> {
        self.0
            .operate(EngineOp::CommitExperts(wire_orders(&committed)))
            .await
            .map(|_| ())
    }

    async fn grow_cache(&mut self) -> Result<(), String> {
        self.0
            .operate(EngineOp::ResizeCache(wire::CacheChange::Grow))
            .await
            .map(|_| ())
    }
}

/// Moves replica `ordinal`'s routed experts, on the engine `client` serves with, from the order
/// `current` states to the order `target` states (`moe_config.expert_order`) within the serving
/// epoch: every layer whose order changes is prepared on the copy stream beside the batches and
/// committed at one computation boundary, the numerical shapes and the epoch staying. A layer
/// `target` no longer names returns to the checkpoint's order.
///
/// When the combined staging bytes of all changed layers exceed a GPU's releasable KV cache
/// headroom, the redistribution automatically halves the wave size until a wave fits, committing
/// each wave and growing the cache back (releasing the replaced weights' physical memory) before
/// staging the next wave. `on_commit` runs right before each wave's commit with the cumulative
/// serving `expert_order`, so recovery always matches the exact layers committed so far.
///
/// Copies run alongside inference; only each wave's commit drains computations, remaps fixed weight
/// addresses, and updates the routing tensors' contents.
///
/// # Errors
///
/// Refuses an order a rank cannot take (a layer that is not a routed expert layer, an order
/// that is not a permutation of the layer's experts, or a single layer whose staging exceeds
/// device headroom), after which any uncommitted layers' routing is unchanged; fails when a
/// commit or the cache's growth back fails.
pub(crate) async fn reorder(
    ordinal: usize,
    client: &EngineClient,
    current: &BTreeMap<String, Vec<u32>>,
    target: &BTreeMap<String, Vec<u32>>,
    redundant_experts: u32,
    on_commit: impl FnMut(&BTreeMap<String, Vec<u32>>),
) -> Result<(), UpdateError> {
    reorder_waves(
        ordinal,
        &mut EngineWaveOps(client),
        current,
        target,
        redundant_experts,
        on_commit,
    )
    .await
}

async fn reorder_waves(
    ordinal: usize,
    ops: &mut impl ExpertWaveOps,
    current: &BTreeMap<String, Vec<u32>>,
    target: &BTreeMap<String, Vec<u32>>,
    redundant_experts: u32,
    mut on_commit: impl FnMut(&BTreeMap<String, Vec<u32>>),
) -> Result<(), UpdateError> {
    let pending = changed_orders(current, target, redundant_experts);
    if pending.is_empty() {
        return Ok(());
    }

    // Track both the engine's cumulative `target.experts` map (which `CommitExperts` validates for
    // exact equality against `replacement.target.experts`) and the daemon's serving config map
    // (which omits layers dropped from `target`).
    let mut engine_order = current.clone();
    let mut served_order = current.clone();
    let mut wave_size = pending.len();
    let mut cursor = 0usize;
    let mut waves_committed = 0usize;

    while cursor < pending.len() {
        let count = wave_size.min(pending.len() - cursor);
        let wave: BTreeMap<String, Vec<u32>> =
            pending[cursor..cursor + count].iter().cloned().collect();

        if let Err(error) = ops.prepare(wave.clone()).await {
            // A rank may have prepared before another rejected its order or staging headroom was
            // exceeded. Abort releases only incoming allocations; live routing is intact.
            if let Err(cleanup) = ops.abort().await {
                return Err(UpdateError::Failed(anyhow::anyhow!(
                    "{error}; releasing expert preparation failed: {cleanup}"
                )));
            }
            ops.grow_cache().await.map_err(|cleanup| {
                UpdateError::Failed(anyhow::anyhow!(
                    "{error}; restoring cache capacity failed: {cleanup}"
                ))
            })?;
            if count > 1 && is_staging_headroom_error(&error) {
                let next = count / 2;
                tracing::info!(
                    replica = ordinal,
                    failed_layers = count,
                    next_layers = next,
                    remaining = pending.len() - cursor,
                    %error,
                    "expert reorder wave exceeds device staging room; splitting wave"
                );
                wave_size = next;
                continue;
            }
            return Err(UpdateError::Refused(error));
        }

        for (module, order) in &wave {
            engine_order.insert(module.clone(), order.clone());
            if target.contains_key(module) {
                served_order.insert(module.clone(), order.clone());
            } else {
                served_order.remove(module);
            }
        }

        // Once a rank starts remapping, a relaunch and a standby must load this order: the launch
        // they start from states it before the commit.
        on_commit(&served_order);

        ops.commit(engine_order.clone()).await.map_err(|error| {
            UpdateError::Failed(anyhow::anyhow!(
                "expert publication failed; engine recovery will load the committed order: {error}"
            ))
        })?;
        ops.grow_cache().await.map_err(|error| {
            UpdateError::Failed(anyhow::anyhow!(
                "experts committed; restoring cache capacity failed: {error}"
            ))
        })?;
        cursor += count;
        waves_committed += 1;
    }

    tracing::info!(
        replica = ordinal,
        layers = pending.len(),
        waves = waves_committed,
        "the experts' new order is committed"
    );
    Ok(())
}

/// Prepares `orders` on every rank of `client`'s engine: each rank allocates the copies of its
/// new experts beside the serving ones, the KV cache makes room for them where a GPU's quota
/// lacks it, and the copies run; responds once every rank's copies completed.
async fn prepare(
    client: &EngineClient,
    orders: &BTreeMap<String, Vec<u32>>,
) -> Result<Vec<Allocation>, String> {
    let EngineReply::ExpertAllocations(raw) = client
        .operate(EngineOp::PrepareExperts(wire_orders(orders)))
        .await?
    else {
        return Err("preparing experts returned an unexpected reply".to_owned());
    };
    let allocations = raw
        .into_iter()
        .map(Allocation::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let names: BTreeSet<_> = allocations
        .iter()
        .flat_map(|allocation| allocation.orders.keys())
        .collect();
    if let Some(unknown) = orders.keys().find(|name| !names.contains(name)) {
        return Err(format!("{unknown:?} is not a routed expert layer"));
    }
    // The engine shrinks its KV tail for the prepared allocations and responds once every rank's
    // copies completed.
    client.operate(EngineOp::StartExperts).await?;
    Ok(allocations)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    struct FakeWaveEngine {
        max_layers_per_wave: usize,
        non_headroom_error: Option<String>,
        active_order: BTreeMap<String, Vec<u32>>,
        prepared_target: Option<BTreeMap<String, Vec<u32>>>,
        prepared_sizes: Vec<usize>,
        committed_waves: Vec<BTreeMap<String, Vec<u32>>>,
        aborts: usize,
        grows: usize,
    }

    impl FakeWaveEngine {
        fn new(max_layers_per_wave: usize, initial: BTreeMap<String, Vec<u32>>) -> Self {
            Self {
                max_layers_per_wave,
                non_headroom_error: None,
                active_order: initial,
                prepared_target: None,
                prepared_sizes: Vec::new(),
                committed_waves: Vec::new(),
                aborts: 0,
                grows: 0,
            }
        }
    }

    impl ExpertWaveOps for FakeWaveEngine {
        async fn prepare(&mut self, wave: BTreeMap<String, Vec<u32>>) -> Result<(), String> {
            assert!(
                self.prepared_target.is_none(),
                "prepare called while a prior wave was still prepared"
            );
            self.prepared_sizes.push(wave.len());
            if let Some(error) = &self.non_headroom_error {
                return Err(error.clone());
            }
            let mut next = self.active_order.clone();
            next.extend(wave.clone());
            self.prepared_target = Some(next);
            if wave.len() > self.max_layers_per_wave {
                return Err(
                    "a release of every KV cache segment past the first across all regions leaves \
                     a device too little room (by device {gpu: 73150000000}, freed 69260000000)"
                        .to_owned(),
                );
            }
            Ok(())
        }

        async fn abort(&mut self) -> Result<(), String> {
            self.prepared_target = None;
            self.aborts += 1;
            Ok(())
        }

        async fn commit(&mut self, committed: BTreeMap<String, Vec<u32>>) -> Result<(), String> {
            let expected = self
                .prepared_target
                .take()
                .expect("commit requires a prepared wave");
            // Mirror `WeightBinding::commit_experts_here` exact-equality check.
            assert_eq!(committed, expected);
            self.active_order = committed.clone();
            self.committed_waves.push(committed);
            Ok(())
        }

        async fn grow_cache(&mut self) -> Result<(), String> {
            self.grows += 1;
            Ok(())
        }
    }

    fn layers_order(count: usize, order: &[u32]) -> BTreeMap<String, Vec<u32>> {
        (0..count)
            .map(|i| (format!("layers.{i}.mlp"), order.to_vec()))
            .collect()
    }

    #[tokio::test]
    async fn splits_waves_by_device_headroom_and_commits_cumulatively() {
        // 40 layers need 73.15 GB > 69.26 GB (fits <= 37 layers): first attempt of 40 fails with
        // headroom error, halves to 20, then commits two 20-layer waves cleanly.
        let current = BTreeMap::new();
        let target = layers_order(40, &[3, 2, 1, 0]);
        let mut engine = FakeWaveEngine::new(37, current.clone());
        let mut observed_served = Vec::new();

        reorder_waves(0, &mut engine, &current, &target, 0, |served| {
            observed_served.push(served.clone());
        })
        .await
        .expect("40-layer reorder should succeed in two 20-layer waves");

        assert_eq!(engine.prepared_sizes, vec![40, 20, 20]);
        assert_eq!(engine.aborts, 1);
        assert_eq!(engine.committed_waves.len(), 2);
        assert_eq!(engine.committed_waves[0].len(), 20);
        assert_eq!(engine.committed_waves[1], target);
        assert_eq!(observed_served.len(), 2);
        assert_eq!(observed_served[0].len(), 20);
        assert_eq!(observed_served[1], target);
        // 1 grow after abort + 1 grow after each of the 2 committed waves.
        assert_eq!(engine.grows, 3);
    }

    #[tokio::test]
    async fn multi_wave_removal_reverts_engine_to_canonical_and_drops_from_served() {
        let current = layers_order(4, &[3, 2, 1, 0]);
        let mut target = BTreeMap::new();
        target.insert("layers.0.mlp".to_owned(), vec![1, 0, 3, 2]);
        target.insert("layers.2.mlp".to_owned(), vec![2, 3, 0, 1]);
        let mut engine = FakeWaveEngine::new(2, current.clone());
        let mut last_served = BTreeMap::new();

        reorder_waves(0, &mut engine, &current, &target, 0, |served| {
            last_served = served.clone();
        })
        .await
        .expect("2-wave update + removal should commit cleanly");

        assert_eq!(engine.prepared_sizes, vec![4, 2, 2]);
        assert_eq!(last_served, target);
        assert_eq!(
            engine.active_order.get("layers.1.mlp"),
            Some(&vec![0, 1, 2, 3])
        );
        assert_eq!(
            engine.active_order.get("layers.3.mlp"),
            Some(&vec![0, 1, 2, 3])
        );
    }

    #[tokio::test]
    async fn refuses_immediately_on_non_headroom_or_single_layer_shortage() {
        let current = BTreeMap::new();
        let target = layers_order(8, &[1, 0, 2, 3]);

        // Non-headroom refusal must not split waves.
        let mut invalid = FakeWaveEngine::new(8, current.clone());
        invalid.non_headroom_error = Some("\"bad\" is not a routed expert layer".to_owned());
        let err = reorder_waves(0, &mut invalid, &current, &target, 0, |_| {})
            .await
            .expect_err("non-headroom error must refuse without splitting");
        assert!(matches!(err, UpdateError::Refused(_)));
        assert_eq!(invalid.prepared_sizes, vec![8]);

        // Even a single layer exceeding headroom terminates cleanly as Refused.
        let mut zero_room = FakeWaveEngine::new(0, current.clone());
        let err = reorder_waves(0, &mut zero_room, &current, &target, 0, |_| {})
            .await
            .expect_err("0-layer capacity must refuse once wave reaches 1");
        assert!(matches!(err, UpdateError::Refused(_)));
        assert_eq!(zero_room.prepared_sizes, vec![8, 4, 2, 1]);
    }
}
