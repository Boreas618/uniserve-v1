//! The storage server: the deployment's storage on one node, served by a thread of the node's
//! state-holding process (the daemon, the architecture documentation), whose contents outlive every
//! engine process.
//!
//! The server holds descriptors of physical allocations (CUDA VMM allocations through their POSIX
//! file descriptor handles, and host memfds), the tensors clients publish over them, and which
//! client may write each exclusive tensor. It never maps, reads or writes the storage and never
//! creates a CUDA context: device copies run on the workers' streams. The physical storage of a
//! storage lives while the server holds its descriptor or any process maps it.
//!
//! Its Mooncake connector ([`mooncake`], run as a child process) writes the pages of the buffer
//! pools' host regions to the KV storage and reads them back. Its Transfer Server ([`transfer`],
//! another child process) copies bytes between the storage the server holds, for the tasks heads
//! and workers submit; that process, not the server, holds the CUDA contexts the copies need.
//!
//! The server also keeps one buffer pool per deployment ([`buffer_pool`]): the blocks every
//! request of the deployment's engines holds on the device and on the host, which an engine epoch
//! reaches through the queue pairs of its session.
//!
//! [`Storage`] runs the server on its thread of the state-holding process, and passes it across
//! the process's `exec`. [`command`] is the `hlse storage-server` command, the operator's
//! commands against a running server: [`list`] is its listing.

pub mod buffer_pool;
mod child;
pub mod command;
mod control;
#[cfg(feature = "verification")]
pub mod device_trace;
mod directory;
mod dlopen;
mod error;
mod memory;
pub mod mooncake;
mod server;
mod timer;
pub mod transfer;

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, RwLock};

use ::storage::protocol::PeerSecret;

pub use child::{Children, Program};
pub use error::Error;
pub use server::{Control, Handle, Rendering, Server, Storage, Succession, Switchover, list};

pub(crate) type ClientId = u64;

/// The peer secret of each deployment the server serves, as its claim's holder stated it,
/// shared by the server and every helper of its that connects to another host.
#[derive(Clone, Default)]
pub(crate) struct Secrets(Arc<RwLock<BTreeMap<String, PeerSecret>>>);

impl Secrets {
    /// The secrets a predecessor passed on.
    pub(crate) fn of(secrets: Vec<(String, PeerSecret)>) -> Self {
        Self(Arc::new(RwLock::new(secrets.into_iter().collect())))
    }

    /// The peer secret of `deployment`, once its claim's holder stated one.
    pub(crate) fn get(&self, deployment: &str) -> Option<PeerSecret> {
        read_secrets(&self.0).get(deployment).copied()
    }

    /// Every deployment's secret, as an exec of the process passes them on.
    pub(crate) fn all(&self) -> Vec<(String, PeerSecret)> {
        read_secrets(&self.0)
            .iter()
            .map(|(deployment, secret)| (deployment.clone(), *secret))
            .collect()
    }

    /// States `secret` as `deployment`'s; returns whether it changed.
    pub(crate) fn set(&self, deployment: &str, secret: PeerSecret) -> bool {
        #[expect(
            clippy::expect_used,
            reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
        )]
        let mut secrets = self
            .0
            .write()
            .expect("a thread panicked while it held the peer secrets");
        secrets.insert(deployment.to_owned(), secret) != Some(secret)
    }
}

#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
fn read_secrets(
    secrets: &RwLock<BTreeMap<String, PeerSecret>>,
) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, PeerSecret>> {
    secrets
        .read()
        .expect("a thread panicked while it held the peer secrets")
}

/// This host's name, as the kernel states it (`uname(2)`'s node name), which a calibration's
/// loopback pair of Transfer Engines names the host by: only this host reaches them. A node of a
/// deployment is named by its entry of the deployment's `hosts` instead (`Children::node`).
///
/// # Errors
///
/// Fails when the name is not UTF-8.
pub(crate) fn host_name() -> io::Result<String> {
    rustix::system::uname()
        .nodename()
        .to_str()
        .map(str::to_owned)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "this host's name is not UTF-8"))
}
