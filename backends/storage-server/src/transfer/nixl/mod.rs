//! NIXL agents with the UCX backend: registration of host and device
//! storage, exchange of agent metadata, and READs the destination posts and
//! waits for on the host.
//!
//! A transfer between two agents takes three steps:
//!
//! 1. each process creates an [`Agent`] and registers the storage a transfer
//!    reads or writes ([`Agent::register`]), device storage (including
//!    storage `platform::vmm` maps) or host storage, each region under a key of
//!    its own ([`Region::key`]) and for the access it needs ([`Access`]):
//!    a READ's destination for reads and writes, a source mapped read-only
//!    for reads alone;
//! 2. the source's metadata ([`Agent::metadata`]) and the source regions
//!    with their keys travel to the destination over the caller's channel,
//!    and the destination loads the metadata ([`Agent::load_peer`]);
//! 3. the destination posts a READ of spans of the source's regions into its
//!    own ([`Agent::read`]) and polls it until it completes ([`Transfer::poll`]).
//!
//! The module binds NIXL's C API itself, resolving the entry points it calls when the library
//! loads at run time from the loader's default search path ([`library`]): building the Storage
//! Server needs no NIXL installation, no binary links NIXL, and a process that creates no agent
//! (every process but a Transfer Server that READs from or is read by another host) never loads
//! it. A registration for reads alone ([`Access::Read`]) needs the read-only registration of the
//! NIXL and UCX packages `docs/nixl.md` names.

mod agent;
mod capi;
mod library;
mod regions;

pub(crate) use agent::{Agent, Backend, Registration, Transfer, agent_name};
pub(crate) use regions::{Access, Region, Segment, Span};

pub(crate) use crate::Error;

/// The NIXL release whose C API these bindings bind.
pub(crate) const RELEASE: &str = "1.5.1";

/// The UCX settings a process shown no GPU holds from its exec, which UCX reads from the
/// environment once, when its library loads.
///
/// At its first context UCX loads every module of its module directory. Its CUDA modules
/// (`cuda`, `cuda_gdrcopy`, and the `ib_mlx5_gda` module that links them) link libcuda and
/// libnvidia-ml, and initializing them opens every GPU's device file of the host, whatever
/// `CUDA_VISIBLE_DEVICES` shows. `MODULES` is UCX's list of the module names it loads, here every
/// one but those; the network and shared-memory transports a host's storage is read over stay.
pub(crate) const NO_GPU_ENVIRONMENT: [(&str, &str); 1] = [("UCX_MODULES", "^*cuda*,*gda*")];

pub(crate) type Result<T, E = Error> = std::result::Result<T, E>;

/// `Ok` for a call that returned `SUCCESS`, the failure of `call` otherwise.
pub(crate) fn check(call: &'static str, status: capi::Status) -> Result<()> {
    if status == capi::SUCCESS {
        Ok(())
    } else {
        Err(Error::Nixl { call, status })
    }
}

#[cfg(test)]
mod tests;
