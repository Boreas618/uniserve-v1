//! Where each rank of the sandbox stands, which the sandbox's reader thread answers the engine's
//! `SanitizerRequest::Diagnose` with: the engine asks before it kills a sandbox that sent no frame
//! within a bound, so the kill reports what every rank was computing instead of a bare timeout.
//!
//! Each rank's thread states its phase as it enters one, and the probe step it computes; its
//! [`Watch`], the profiler of the rank's eager forwards, keeps the module the forward is inside
//! and the last call it launched. Eager forwards launch synchronously with the host as far as
//! their collectives go (a collective meets its group on the host first), so a rank whose host
//! thread waits on a peer names the module and the call it waits after.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use platform::Stream;
use serde::{Deserialize, Serialize};

type ProfilerResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Every rank's [`Watch`] of this process, in rank order.
#[derive(Default)]
pub(super) struct Progress {
    watches: Mutex<Vec<Arc<Watch>>>,
}

impl Progress {
    /// The watch of the sandbox's rank `rank`, by its number in the deployment: a sandbox across
    /// hosts reports every process's ranks under their own numbers.
    pub(super) fn watch(&self, rank: usize) -> Arc<Watch> {
        let mut watches = service::lock(&self.watches);
        let watch = Arc::new(Watch {
            rank,
            state: Mutex::new(State {
                phase: "loaded",
                since: Instant::now(),
                step: None,
                modules: Vec::new(),
                depth: 0,
                operator: None,
            }),
        });
        watches.push(Arc::clone(&watch));
        watch
    }

    /// Where every rank stands now.
    pub(super) fn report(&self) -> Vec<Standing> {
        let watches = service::lock(&self.watches).clone();
        watches.iter().map(|watch| watch.standing()).collect()
    }
}

/// Where one rank stands, as the engine logs it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Standing {
    pub(super) rank: usize,
    /// What the rank computes (its phase), and for how long it has, in milliseconds.
    pub(super) phase: String,
    pub(super) for_ms: u64,
    /// The probe step the rank computes, within a suite.
    pub(super) step: Option<String>,
    /// The innermost module of the model the rank's eager forward is inside.
    pub(super) module: Option<String>,
    /// The last call the rank's eager forward launched, as its operator's key.
    pub(super) operator: Option<String>,
}

impl std::fmt::Display for Standing {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "rank {}: {} for {} ms",
            self.rank, self.phase, self.for_ms
        )?;
        if let Some(step) = &self.step {
            write!(formatter, ", {step}")?;
        }
        if let Some(module) = &self.module {
            write!(formatter, ", in {module}")?;
        }
        if let Some(operator) = &self.operator {
            write!(formatter, ", last launched {operator}")?;
        }
        Ok(())
    }
}

/// One rank's standing as its thread updates it; a profiler of the rank's eager forwards
/// ([`ops::Profiler`]) that records the active module range and last launched operator.
pub(super) struct Watch {
    rank: usize,
    state: Mutex<State>,
}

/// What [`Watch`] guards.
struct State {
    phase: &'static str,
    since: Instant,
    step: Option<String>,
    /// Reusable stack of module range paths (`modules[..depth]` are active, innermost last) so
    /// eager `enter`/`exit` calls per probe suite avoid per-call `String` allocations.
    modules: Vec<String>,
    depth: usize,
    operator: Option<String>,
}

impl Watch {
    /// The rank enters `phase`: its step, modules and last call are those of the phase from now.
    pub(super) fn phase(&self, phase: &'static str) {
        let mut state = service::lock(&self.state);
        state.phase = phase;
        state.since = Instant::now();
        state.step = None;
        state.depth = 0;
        state.operator = None;
    }

    /// The rank computes the probe step `step` of its suite.
    pub(super) fn step(&self, step: String) {
        let mut state = service::lock(&self.state);
        state.step = Some(step);
        state.depth = 0;
        state.operator = None;
    }

    fn standing(&self) -> Standing {
        let state = service::lock(&self.state);
        Standing {
            rank: self.rank,
            phase: state.phase.to_owned(),
            for_ms: state.since.elapsed().as_millis() as u64,
            step: state.step.clone(),
            module: state
                .depth
                .checked_sub(1)
                .and_then(|last| state.modules.get(last))
                .cloned(),
            operator: state.operator.clone(),
        }
    }
}

impl ops::Profiler for Watch {
    fn enter(&self, class: &str, path: &str, _: &Stream) -> ProfilerResult<Option<u32>> {
        // A probed function of a deployment's module enters with its name alone.
        let module = if path.is_empty() { class } else { path };
        let mut state = service::lock(&self.state);
        let depth = state.depth;
        if let Some(slot) = state.modules.get_mut(depth) {
            slot.clear();
            slot.push_str(module);
        } else {
            state.modules.push(module.to_owned());
        }
        state.depth = depth + 1;
        // Any instance: the exit pops the innermost range, which is the one it ends.
        Ok(Some(0))
    }

    fn exit(&self, _: u32, _: &Stream) -> ProfilerResult<()> {
        let mut state = service::lock(&self.state);
        state.depth = state.depth.saturating_sub(1);
        Ok(())
    }

    fn launch(&self, _: &str, key: &str, _: &str, _: &Stream) -> ProfilerResult<Option<u32>> {
        let mut state = service::lock(&self.state);
        match &mut state.operator {
            Some(op) => {
                op.clear();
                op.push_str(key);
            }
            None => state.operator = Some(key.to_owned()),
        }
        Ok(None)
    }

    fn launched(&self, _: u32, _: &Stream) -> ProfilerResult<()> {
        Ok(())
    }
}
