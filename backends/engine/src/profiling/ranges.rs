//! NVTX ranges of the `hlse.worker` domain, switched at run time.
//!
//! An external profiler's timeline (Nsight Systems) shows each host phase of
//! a batch and each storage job beside the kernels they issue, and when the scheduler applies a
//! batch's output and the control thread writes its events to the daemon. These ranges mark what
//! a thread of the engine does on the host; the time a kernel or a function of the model takes on
//! the device is a probe's ([`super::markers`]). Ranges are cheap and switched: the switch starts
//! as the launch's `profiling_config.nvtx_ranges` states, set as the start instruments the
//! devices, and the step values change it while the process serves ([`set_enabled`]).
//!
//! NVTX reaches a tool through its injection when the process makes its first NVTX call:
//! `platform` registers the CUPTI the process loads as NVTX's static injection
//! ([`platform::cupti::initialize_nvtx_injection`]), which a profiler that names its own injection
//! library (Nsight Systems) overrides, so that profiler records the ranges.

use std::ffi::CStr;
use std::sync::OnceLock;

use nvtx::{Domain, domain::LocalRange};

/// Marks a synchronous phase on its executing thread when `enabled` is true, using the caller's
/// explicit per-slot toggle. The range closes when the returned guard drops.
///
/// `batch` is the payload: the batch the phase belongs to, so a timeline can line the ranges up
/// with the scheduler's steps, or for an event the request it is of; a phase with neither passes
/// `None`.
pub(crate) fn range_if(
    enabled: bool,
    name: &'static CStr,
    batch: Option<u64>,
) -> Option<LocalRange<'static>> {
    static DOMAIN: OnceLock<Domain> = OnceLock::new();

    if !enabled {
        return None;
    }
    let domain = DOMAIN.get_or_init(|| Domain::new(c"hlse.worker"));
    let mut attributes = domain.event_attributes_builder().message(name);
    if let Some(batch) = batch {
        attributes = attributes.payload(batch);
    }
    Some(domain.local_range(attributes.build()))
}
