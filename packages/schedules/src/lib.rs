//! WebAssembly scheduling library: classic scheduling classes and zero-cost static composition.
//!
//! All twelve built-in and optional scheduling policies live here as modules and can be registered
//! standalone or statically combined at zero runtime cost via [`SchedClass`] and [`Compose`]:
//!
//! - [`class`]: [`SchedClass`] trait, [`Compose<A, B>`] combinator, and [`AdmissionDecision`] result.
//! - [`arrival`]: built-in FCFS schedule with decode/prefill alternation and round-robin placement.
//! - [`shortest_first`]: shortest-remaining-pending-tokens admission and preemption.
//! - [`priority`]: strict priority, least-service fairness, and arrival ordering.
//! - [`chunked_prefill`]: decodes first, running/waiting prefills chunked into remaining budget.
//! - [`prefill_share`]: decodes first with prefill bounded to a fraction of step tokens.
//! - [`cache_aware`]: prefix-hit-aware group placement.
//! - [`deadline`]: priority-keyed prefill deadline rejection (wraps any inner schedule or composes
//!   as a [`SchedClass`]).
//! - [`disaggregation`]: demand-driven prefill/decode group split.
//! - [`pd_schedule`]: latency-driven TTFT/TPOT prefill/decode split with cache-aware routing and
//!   speculative survival filtering.
//! - [`reclaim`]: shared-block-first (unheld then held LRU) and lowest-priority reclamation.
//! - [`speculation`]: survival- and acceptance-driven draft verification length.
//! - [`hierarchical`]: multi-level schedule mounting by role or tenant.

pub mod arrival;
pub mod cache_aware;
mod checkpoint;
pub mod chunked_prefill;
pub mod class;
pub mod deadline;
pub mod disaggregation;
pub mod hierarchical;
pub mod pd_schedule;
mod phase;
pub mod placement;
pub mod prefill_share;
pub mod priority;
pub mod reclaim;
mod roles;
pub mod shortest_first;
pub mod speculation;
pub mod survival;

pub use arrival::Fcfs;
pub use cache_aware::CacheAware;
pub use chunked_prefill::ChunkedPrefill;
pub use class::{AdmissionDecision, Compose, SchedClass};
pub use deadline::Deadline;
pub use disaggregation::DemandSplit;
pub use hierarchical::{Division, Hierarchical};
pub use pd_schedule::LatencySplit;
pub use prefill_share::PrefillShare;
pub use priority::Priority;
pub use reclaim::Reclaim;
pub use roles::RoleOrder;
pub use shortest_first::ShortestFirst;
pub use speculation::Speculation;
