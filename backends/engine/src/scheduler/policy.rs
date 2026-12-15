//! Scheduler configuration, live tuning budget, graph limits, numerics renumbering, and rank
//! identity.

use std::collections::HashSet;
use std::sync::Arc;

use arc_swap::ArcSwap;
use hlse_core::Machine as _;
use hlse_core::serving::Input;
use proto::config::{KvEventsConfig, SchedulerConfig, Tuning};
use proto::request::{GenerationLimits, RequestId};

use crate::batch::{Generations, Numerics};

use super::group::resolved;
use super::types::{Budget, Ceilings, Error, GraphLimits, ceilings};
use super::{Scheduler, WorkerGroup};

/// Configuration, live tuning, captured-graph ceilings, numerics, and rank identity of one
/// scheduler.
pub(super) struct StepPolicy {
    pub(super) config: SchedulerConfig,
    /// The configuration `config` was resolved from against the groups ([`resolved`]), which a
    /// kernel generation's graphs replace ([`Scheduler::set_graphs`]).
    pub(super) stated: SchedulerConfig,
    /// The engine's current step values, which the control thread replaces (`Tune`).
    pub(super) tuning: Arc<ArcSwap<Tuning>>,
    /// What the step that runs may assemble: the snapshot of `tuning` it began with, lowered to
    /// the ceilings ([`Budget::of`]).
    pub(super) budget: Budget,
    /// What the groups' workers captured bounds a step to.
    pub(super) ceilings: Ceilings,
    /// The generation limits requests are checked against at their arrival.
    pub(super) limits: GenerationLimits,
    /// The engine epoch of the session, which names the private continuation of a token request
    /// that arrives without one (`cache.resume`).
    pub(super) epoch: u64,
    /// The longest sequence a request may reach.
    pub(super) max_len: usize,
    /// The kernel and schedule generations batches are stamped with.
    pub(super) generations: Arc<Generations>,
    /// The numerics the batches compute with, which every key the machine names covers.
    pub(super) numerics: Numerics,
    /// The scheduler's data-parallel rank, its index in the session.
    pub(super) index: u32,
    /// Total number of data-parallel schedulers declared in the session layout.
    pub(super) data_parallel_size: u32,
    /// Its number across the deployment.
    pub(super) ordinal: u32,
    /// Deployment ordinals of the target schedulers that query this host's buffer pool.
    pub(super) precopy_targets: Vec<u32>,
    /// Whether the encoded `hlse::options::Options` cached in schedule `Records` must be
    /// refreshed before the next schedule/allocator call.
    pub(super) options_dirty: bool,
}

impl StepPolicy {
    /// Refreshes the step budget and every live-tuned scheduler policy field from `tuning`,
    /// returning the updated `kv_events` endpoint config.
    pub(super) fn apply_tuning(&mut self, tuning: &Tuning) -> Option<KvEventsConfig> {
        let next_budget = Budget::of(tuning, &self.ceilings, &self.config);
        if next_budget.tokens != self.budget.tokens
            || next_budget.chunk != self.budget.chunk
            || tuning.balance_abs_threshold != self.config.balance_abs_threshold
            || tuning.balance_rel_threshold.to_bits() != self.config.balance_rel_threshold.to_bits()
        {
            self.options_dirty = true;
        }
        self.budget = next_budget;
        self.config.apply_step_policies(tuning);
        Some(tuning.kv_events.clone()).filter(|config| config.endpoint.is_some())
    }

    /// Re-resolves worker group capacities, scheduler config, ceilings, and generation limits
    /// against `limits` after a kernel generation graph update.
    pub(super) fn apply_graph_limits(&mut self, limits: &GraphLimits, groups: &mut [WorkerGroup]) {
        for group in groups.iter_mut() {
            if let Some((_, functions)) = limits.functions.iter().find(|(id, _)| *id == group.id())
            {
                group.capacity.functions.clone_from(functions);
            }
            let Some((_, buckets)) = limits.buckets.iter().find(|(id, _)| *id == group.id()) else {
                continue;
            };
            if group.capacity.buckets != *buckets {
                group.capacity.buckets = buckets.clone().into();
                let calls = buckets.iter().map(|shape| shape.rows).max();
                let window = crate::storage::capacity::CapacityPlanner::call_window(
                    group.config.queue_depth,
                    calls.unwrap_or(1).max(1) as usize,
                );
                if let Ok(window) = window {
                    group.capacity.call_window = u32::try_from(window).unwrap_or(u32::MAX);
                }
            }
        }
        let mut stated = limits.config.clone();
        stated.apply_step_policies(&self.tuning.load());
        stated.storage = self.config.storage.clone();
        match resolved(stated.clone(), groups) {
            Ok(config) => {
                self.stated = stated;
                self.config = config;
            }
            Err(error) => {
                tracing::error!(%error, "a generation's graphs give no configuration");
            }
        }
        self.ceilings = ceilings(groups.iter().map(|group| &group.capacity));
        self.limits.max_logprobs = limits.max_logprobs;
        self.options_dirty = true;
    }
}

impl Scheduler {
    /// Forms every batch from the next step on within `limits`, a kernel generation's graphs: the
    /// groups' captured shapes and functions, and the configuration lowered to the groups again.
    /// Every answer of the model that has not launched is taken back and asked again over them
    /// ([`Scheduler::invalidate_answers`]).
    pub(super) fn set_graphs(&mut self, limits: &GraphLimits) {
        self.policy.apply_graph_limits(limits, &mut self.groups);
        self.served_shapes = Self::compute_served_shapes(&self.groups);
        // The model each request is asked of from here on is the generation's: opened over its
        // checkpoint (another drafter composed into it) at its drafts, again only where either
        // differs from the one the scheduler asks.
        let drafts = u32::try_from(self.policy.config.draft_tokens).unwrap_or(u32::MAX);
        let checkpoint = limits.model.as_ref().map(|model| &model.0);
        self.schedule.follow_model(checkpoint, drafts);
        self.policy.options_dirty = true;

        // The answers given before name the functions and widths of the graphs replaced: none
        // launches from here on, and each request is asked again over the graphs now.
        self.invalidate_answers();
    }

    /// Takes the step values of `tuning` the scheduler keeps beside the step's budget: the report
    /// period, the schedule's fuel, which the allocator's calls share, and whether the deployment
    /// asks for KV events.
    pub(super) fn retune(&mut self, tuning: &Tuning) {
        let kv_events = self.policy.apply_tuning(tuning);
        // A publication that changed is flushed at the next pass, so the probes open its sockets
        // before the scheduler's next event.
        self.blocks.block_events |= kv_events.is_some() && kv_events != self.blocks.kv_events;
        self.blocks.kv_events = kv_events;
        let fuel = tuning.schedule_fuel.get();
        self.schedule.set_fuel(fuel);
        self.allocator.set_fuel(fuel);
        self.allocator
            .set_copy_budget(self.policy.budget.copy_budget);
        let checkpoint_interval = tuning.checkpoint_interval.get();
        self.allocator.set_checkpoint_interval(checkpoint_interval);
        self.take(Input::SetCheckpointInterval {
            interval: checkpoint_interval as usize,
        });
    }

    /// A generation's switch, commit or rollback at a boundary of the scheduler: the batches
    /// compute with `numerics` from the next on. When `numerics` differs from the scheduler's, or
    /// when `force_preempt` is set (an untrusted rollback of a trial whose numerics matched the
    /// kept generation), the machine's computation identity is replaced (`Input::Replace`): the
    /// answer whose placements a pause held back is withdrawn whole first (none of its steps
    /// launched), and so are the rows set aside from earlier answers; every running request is
    /// preempted by the replacement, and each is resumed at once, while its group has room for
    /// its record ([`Scheduler::readmit`]), re-hitting any blocks cached for the resulting
    /// computation identity; one without room waits to be admitted again by a decision, as a
    /// request preempted for room does. A refused replacement would leave blocks of other
    /// numerics or untrusted trial state active, so it fails the scheduler.
    pub(super) fn renumber(&mut self, numerics: Numerics, force_preempt: bool) {
        if self.policy.numerics == numerics && !force_preempt {
            return;
        }
        self.policy.numerics = numerics;
        // Release every streaming follower holder (CrossReplica, IntraGroup, and Precopy) whose
        // blocks were computed under the prior numerics/seeds so no stale-numerics KV can be
        // adopted after `Input::Replace` (preserving `KvPlane.tla`'s `ps[q] = ds[q]` invariant).
        self.abort_precopy();
        self.release_all_followers();
        self.control
            .take(hlse_core::serving::ControlInput::TakeDeferredPlaces);
        let mut placed = Vec::new();
        while let Some(out) = self.control.next() {
            if let hlse_core::serving::ControlOutput::DeliverPlace(grow) = out {
                placed.push(grow);
            }
        }
        if self.serving.deciding() || !self.serving.aside().is_empty() {
            self.take(Input::Withdraw);
        }
        for grow in placed {
            self.take(grow.placed());
        }
        self.perform();

        let waiting: HashSet<RequestId> = self.serving.preempted().into_iter().collect();
        let refused = self.serving.refusals();
        self.take(Input::Replace {
            computation: self.computation_key(),
            decls: None,
            snapshots: None,
        });
        if self.serving.refusals() > refused {
            return self.fail(Error::InvalidRequest(
                "the serving machine refused to replace its declarations at a change of the \
                 numerics its keys cover"
                    .into(),
            ));
        }
        self.perform();
        // The requests the replacement preempted ran a moment ago: they continue in slot order.
        let replaced: Vec<RequestId> = self
            .serving
            .preempted()
            .into_iter()
            .filter(|request| !waiting.contains(request))
            .collect();
        let _ = self.readmit(replaced, None);
    }
}
