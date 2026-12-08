//! The node's GPU registration: which deployment each GPU of the node belongs to.
//!
//! A GPU belongs to one deployment. Every node keeps one registration file for all deployments
//! of every user ([`NODE`]), and the daemon of a deployment claims each GPU it starts an engine
//! on there before the engine starts ([`Gpus::claim`]): a GPU another deployment holds is
//! refused, naming the holder, and the engine does not start. The only sharing left on a GPU is
//! between two epochs of one deployment, whose quota the deployment's Storage Server keeps.
//!
//! The file holds one slot of [`SLOT`] bytes per GPU, at the GPU's node ordinal: a claim is an
//! open file description lock (`F_OFD_SETLK`) on the GPU's slot, and the slot's bytes name the
//! holder, which they do only while its lock is held. The kernel releases the locks when the
//! process ends, however it ends, so a claim never outlives its daemon's process. An exec hands
//! the file's descriptor to the daemon's next image, which goes on holding the claims
//! ([`Gpus::hand_over`], [`Gpus::adopt`]).
//!
//! A daemon holds a GPU for as long as its deployment uses it on the node, and releases it once
//! nothing of the deployment is left there ([`Gpus::release`]), so a deployment that an update
//! moved to other GPUs or hosts leaves the GPUs it left free for other deployments. Two things
//! keep a GPU: a process of the deployment that the daemon supervises on it (until it was
//! reaped), and storage of an epoch on it ([`Retention`]): the GPUs the ranks of each epoch
//! were launched on, by the Storage Server scope each rank retains its storage under, for as long
//! as some claimant of the epoch names the scope at the node's Storage Server. An epoch's
//! retirement, a claimant's later claim without the scope and the release of a scope end that
//! (the claims of `super::claims`, which this daemon makes itself), so the epochs a deployment
//! keeps (the serving one, a target on trial, a previous epoch kept as its weights on the GPUs
//! or in host storage, a standby, the storage a lost rank left for its relaunch) keep
//! their GPUs, and a rollback that starts a previous epoch again finds them still held. A GPU
//! that was released and is needed again (a later epoch placed on it) is claimed again by the
//! spawn that needs it, which another deployment's claim meanwhile refuses: the spawn fails, and
//! the GPU is never shared. The deployment's quota of a released GPU needs no release of its own:
//! the Storage Server counts it from the storages and reservations of the deployment's epochs
//! there, which ended with them.
//!
//! A daemon that stops releases its claims itself once its processes ended (dropping its
//! [`Gpus`] unlocks each slot it holds), so the GPUs are free when its stop returns, and a daemon
//! started next in the same process (the current revision a failed start rolls back to) claims
//! them again. Closing the descriptor would not do, for a release or a stop: a child that any
//! thread of the process forks holds a duplicate of every descriptor of the process until its
//! exec closes them, and the open file description and its locks last until the last duplicate
//! closes; an unlock acts on the open file description itself.
//!
//! Daemons of `evoserve` builds register their GPUs in a file of their own ([`FOREIGN`]), whose
//! locks this file's claims do not see. A claim therefore also reads that file, when the node
//! has one, and refuses a GPU locked there, naming the file and the holder: the GPU belongs to a
//! deployment this registry cannot otherwise know about.
//!
//! A GPU is named by its ordinal among the node's GPUs: the CUDA ordinal a launch states, read
//! through `CUDA_VISIBLE_DEVICES` when the daemon's environment narrows the devices it sees, so
//! every deployment names one physical GPU alike.

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd as _, OwnedFd};
use std::os::unix::fs::{FileExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

/// The node's registration file: one for the deployments of every user of the node, in the
/// system's temporary directory, which every user writes.
pub(crate) const NODE: &str = "hlse-gpus";

/// The registration files of other builds' daemons on the node, beside [`NODE`] and laid out as
/// it is (one [`SLOT`] per GPU, locked while held): `evoserve` daemons register in
/// `evoserve-gpus`. A GPU locked in one of them is refused ([`Foreign`]).
pub(crate) const FOREIGN: &[&str] = &["evoserve-gpus"];

/// The bytes of one GPU's slot: the holder's description, padded with NULs.
const SLOT: u64 = 256;

/// The mode of the registration file: every user's daemons claim in it.
const SHARED: u32 = 0o666;

/// The node's registration file, at [`NODE`] in the system's temporary directory.
pub(crate) fn node() -> PathBuf {
    std::env::temp_dir().join(NODE)
}

/// A daemon's claims of its node's GPUs for its deployment, which end when it is dropped.
#[derive(Debug)]
pub(crate) struct Gpus {
    /// The registration file, opened once: its open file description holds the claims.
    file: File,
    /// How a slot this daemon holds names it.
    holder: String,
    /// The GPUs this daemon holds, by node ordinal: those its drop releases.
    held: BTreeSet<u32>,
    /// The GPUs the deployment's epochs keep storage on.
    retention: Retention,
    /// The registration files of other builds' daemons ([`FOREIGN`]) beside this one, read for
    /// a GPU's holder before each new claim.
    foreign: Vec<PathBuf>,
}

/// A GPU another deployment holds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("GPU {gpu} belongs to another deployment ({holder}): a GPU serves one deployment")]
pub(crate) struct Held {
    /// The GPU, by node ordinal.
    pub(crate) gpu: u32,
    /// The holder as its slot names it.
    pub(crate) holder: String,
}

/// A GPU that a daemon of another build holds in its own registration file ([`FOREIGN`]).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "GPU {gpu} is registered in {} by another build's daemon ({holder}): a GPU serves one \
     deployment",
    registry.display()
)]
pub(crate) struct Foreign {
    /// The GPU, by node ordinal.
    pub(crate) gpu: u32,
    /// The registration file that holds it.
    pub(crate) registry: PathBuf,
    /// The holder as that file's slot names it.
    pub(crate) holder: String,
}

/// A rank of the deployment as the node's Storage Server retains its storage: its worker group,
/// and its number among the ranks of the deployment's worker groups in their order (the scope of
/// `proto::process::Claim`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub(crate) struct Scope {
    pub(crate) group: String,
    pub(crate) rank: u32,
}

impl From<&proto::process::Scope> for Scope {
    fn from(scope: &proto::process::Scope) -> Self {
        Self {
            group: scope.group.clone(),
            rank: scope.rank,
        }
    }
}

/// A claim of the deployment's storage that the node's Storage Server took, as it bears on the
/// GPUs the deployment's epochs keep ([`Gpus::claimed`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct StorageClaim<'a> {
    /// Whose claim it is: the scopes it names replace the ones it named of the epoch before.
    pub(crate) claimant: storage::Claimant,
    pub(crate) epoch: u64,
    /// The scopes the claimant names of the epoch from now on.
    pub(crate) scopes: &'a [Scope],
    /// The epochs whose storage on the node ended.
    pub(crate) retire: &'a [u64],
    /// The scopes of the epoch that every claimant of it stopped naming.
    pub(crate) release: &'a [Scope],
}

/// The GPUs the deployment's epochs keep storage on, as the claims this daemon made at the
/// node's Storage Server leave them: a scope of an epoch retains its storage while some claimant
/// of the epoch names it (`storage::Claimant`), and that storage lies on the GPU the scope's rank
/// was launched on. Only the claims this daemon makes end a retention here; whatever the server
/// ended without one stating it (an epoch on trial that a new head's claim rolls back) stays
/// kept, so a GPU may be kept longer than storage lies on it, never shorter.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Retention {
    /// Each rank of each epoch launched on the node, with the GPU it was launched on.
    placed: BTreeSet<Placed>,
    /// Each scope each claimant of each epoch names at the node's Storage Server.
    named: BTreeSet<Named>,
    /// The GPUs a previous image of the daemon held without stating what keeps them (one that
    /// predates releases): they are kept until the daemon stops.
    unaccounted: BTreeSet<u32>,
}

/// A rank of an epoch, launched on a GPU of the node.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
struct Placed {
    epoch: u64,
    scope: Scope,
    gpu: u32,
}

/// A scope a claimant of an epoch names at the node's Storage Server.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
struct Named {
    epoch: u64,
    claimant: storage::Claimant,
    scope: Scope,
}

impl Retention {
    /// The GPUs storage of an epoch may lie on: each GPU a rank was launched on whose scope a
    /// claimant of its epoch names, and every GPU held without a record of what keeps it.
    fn kept(&self) -> BTreeSet<u32> {
        let named: BTreeSet<(u64, &Scope)> = self
            .named
            .iter()
            .map(|named| (named.epoch, &named.scope))
            .collect();
        self.placed
            .iter()
            .filter(|placed| named.contains(&(placed.epoch, &placed.scope)))
            .map(|placed| placed.gpu)
            .chain(self.unaccounted.iter().copied())
            .collect()
    }

    /// Takes `claim`: the retired epochs keep nothing, the claimant names the claim's scopes of
    /// its epoch in place of the ones it named, and no claimant names a released one. The
    /// retirement is taken first, so a claim that names an epoch it also retires keeps what it
    /// names.
    fn claimed(&mut self, claim: StorageClaim<'_>) {
        self.named
            .retain(|named| !claim.retire.contains(&named.epoch));
        self.placed
            .retain(|placed| !claim.retire.contains(&placed.epoch));
        self.named
            .retain(|named| named.epoch != claim.epoch || named.claimant != claim.claimant);
        self.named.extend(claim.scopes.iter().map(|scope| Named {
            epoch: claim.epoch,
            claimant: claim.claimant,
            scope: scope.clone(),
        }));
        self.named
            .retain(|named| named.epoch != claim.epoch || !claim.release.contains(&named.scope));
    }
}

/// Serializable snapshot of [`Gpus`] crossing a daemon checkpoint/restore boundary, storing the
/// registration file descriptor slot inside [`service::FdTable`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct GpusSnapshot {
    fd: usize,
    holder: String,
    held: BTreeSet<u32>,
    /// Absent from a previous image that predates releases: the next image then keeps every GPU
    /// held until it stops ([`Retention::unaccounted`]).
    #[serde(default)]
    retention: Option<Retention>,
}

impl Gpus {
    /// The claims of `deployment` in the registration file `path`, created readable and
    /// writable by every user when absent; none is held yet.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be opened or created.
    pub(crate) fn open(path: &Path, deployment: &str) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(SHARED)
            .open(path)?;
        // The creating process's umask narrows the mode it was created with; its owner widens
        // it again so every user's daemons claim in it. Another user's file is left as it is.
        let owner = rustix::process::getuid().as_raw();
        let metadata = file.metadata()?;
        if std::os::unix::fs::MetadataExt::uid(&metadata) == owner
            && metadata.permissions().mode() & 0o777 != SHARED
        {
            file.set_permissions(std::fs::Permissions::from_mode(SHARED))?;
        }
        Ok(Self {
            file,
            holder: format!(
                "deployment {deployment} of user {owner}, daemon process {}",
                ::service::shell::process_id()
            ),
            held: BTreeSet::new(),
            retention: Retention::default(),
            foreign: foreign(path),
        })
    }

    /// Claims `gpus`, by node ordinal, for this deployment: the GPUs it holds already are kept,
    /// and each other is locked and named this daemon's.
    ///
    /// # Errors
    ///
    /// [`Held`] for the first GPU another deployment holds in this file, [`Foreign`] for the
    /// first one a daemon of another build holds in its own; the GPUs claimed before it stay
    /// claimed until the next [`Gpus::release`]. Another failure of a file as [`io::Error`] in
    /// [`Refusal::Io`].
    pub(crate) fn claim(&mut self, gpus: &[u32]) -> Result<(), Refusal> {
        for &gpu in gpus {
            if self.held.contains(&gpu) {
                continue;
            }
            // The other builds' files are read before this file's slot is locked, so a refused
            // GPU is never held here, not even for a moment.
            for registry in &self.foreign {
                if let Some(holder) = holder_in(registry, gpu)? {
                    return Err(Refusal::Foreign(Foreign {
                        gpu,
                        registry: registry.clone(),
                        holder,
                    }));
                }
            }
            if !lock(&self.file, gpu)? {
                return Err(Refusal::Held(Held {
                    gpu,
                    holder: self.named(gpu)?,
                }));
            }
            let mut slot = self.holder.as_bytes().to_vec();
            slot.resize(SLOT as usize, 0);
            self.file.write_all_at(&slot, offset(gpu))?;
            self.held.insert(gpu);
            tracing::info!(gpu, "claimed a GPU for the deployment");
        }
        Ok(())
    }

    /// Records that the ranks `ranks` of `epoch`, each by its scope and the GPU it runs on, were
    /// launched on the node: the GPU keeps the epoch's storage of the scope for as long as some
    /// claimant of the epoch names the scope.
    pub(crate) fn place(&mut self, epoch: u64, ranks: impl IntoIterator<Item = (Scope, u32)>) {
        self.retention
            .placed
            .extend(
                ranks
                    .into_iter()
                    .map(|(scope, gpu)| Placed { epoch, scope, gpu }),
            );
    }

    /// Records the claim `claim`, which the node's Storage Server took: what it retires or stops
    /// naming no longer keeps a GPU from here on ([`Gpus::release`]).
    pub(crate) fn claimed(&mut self, claim: StorageClaim<'_>) {
        self.retention.claimed(claim);
    }

    /// Releases every GPU this daemon holds that no process of `running` uses (the GPUs of the
    /// deployment's processes this daemon supervises, those ending among them) and no epoch keeps
    /// storage on, and returns them: another deployment claims each from here on. A GPU whose
    /// unlock fails stays held, and is released again by the next call or the daemon's stop.
    pub(crate) fn release(&mut self, running: &BTreeSet<u32>) -> Vec<u32> {
        let kept = self.retention.kept();
        let unused: Vec<u32> = self
            .held
            .iter()
            .copied()
            .filter(|gpu| !running.contains(gpu) && !kept.contains(gpu))
            .collect();
        let mut released = Vec::with_capacity(unused.len());
        for gpu in unused {
            match unlock(&self.file, gpu) {
                Ok(()) => {
                    self.held.remove(&gpu);
                    released.push(gpu);
                    tracing::info!(
                        gpu,
                        "released a GPU the deployment no longer uses: no process of it runs \
                         there and no epoch keeps storage there"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        gpu,
                        %error,
                        "a GPU's claim could not be released; it stays held"
                    );
                }
            }
        }
        released
    }

    /// The GPUs this daemon holds, by node ordinal.
    #[cfg(test)]
    pub(crate) fn held(&self) -> &BTreeSet<u32> {
        &self.held
    }

    /// Whether this daemon holds GPUs inherited from an older image without a retention record.
    pub(crate) fn has_unaccounted(&self) -> bool {
        !self.retention.unaccounted.is_empty()
    }

    /// Reconstructs retention records after adopting claims from an older image that predates
    /// per-GPU release (`handoff.retention == None`).
    ///
    /// Each entry in `placements` supplies `(epoch, claimant, ranks)` from an adopted launch on
    /// this node. `retained_epochs` lists every epoch currently retaining device storage at this
    /// node's Storage Server (empty when no Storage Server is running; `None` if the server could
    /// not be queried). Unaccounted GPUs are cleared only once every retained device epoch is
    /// covered by the reconstructed placements; otherwise unaccounted GPUs stay conservatively
    /// pinned until the daemon stops.
    pub(crate) fn reconstruct(
        &mut self,
        placements: impl IntoIterator<Item = (u64, storage::Claimant, Vec<(Scope, u32)>)>,
        retained_epochs: Option<&BTreeSet<u64>>,
    ) {
        if self.retention.unaccounted.is_empty() {
            return;
        }
        let mut accounted_epochs = BTreeSet::new();
        for (epoch, claimant, ranks) in placements {
            accounted_epochs.insert(epoch);
            for (scope, gpu) in ranks {
                self.retention.placed.insert(Placed {
                    epoch,
                    scope: scope.clone(),
                    gpu,
                });
                self.retention.named.insert(Named {
                    epoch,
                    claimant,
                    scope,
                });
            }
        }
        if let Some(retained) = retained_epochs
            && retained.is_subset(&accounted_epochs)
        {
            self.retention.unaccounted.clear();
        }
    }

    /// The holder `gpu`'s slot names.
    fn named(&self, gpu: u32) -> io::Result<String> {
        let mut slot = vec![0; SLOT as usize];
        let read = self.file.read_at(&mut slot, offset(gpu))?;
        slot.truncate(read);
        let named = slot.split(|&byte| byte == 0).next().unwrap_or_default();
        Ok(String::from_utf8_lossy(named).into_owned())
    }

    /// Checkpoints the claims in place into `fds`, leaving `self` holding none so its drop keeps
    /// the locks active for the successor that restores the snapshot.
    ///
    /// # Errors
    ///
    /// Fails when the descriptor cannot be duplicated; this daemon keeps its claims then.
    pub(crate) fn checkpoint_in_place(
        &mut self,
        fds: &mut service::FdTable,
    ) -> io::Result<GpusSnapshot> {
        let fd = fds.push(OwnedFd::from(self.file.try_clone()?));
        Ok(GpusSnapshot {
            fd,
            holder: self.holder.clone(),
            held: std::mem::take(&mut self.held),
            retention: Some(std::mem::take(&mut self.retention)),
        })
    }
}

impl service::Checkpointable for Gpus {
    type Snapshot = GpusSnapshot;
    type Context = ();
    type Error = io::Error;

    fn checkpoint(mut self, fds: &mut service::FdTable) -> io::Result<GpusSnapshot> {
        self.checkpoint_in_place(fds)
    }

    fn restore(snap: GpusSnapshot, fds: &mut service::FdTable, _ctx: &()) -> io::Result<Self> {
        let descriptor = fds.take(snap.fd)?;
        let retention = snap.retention.unwrap_or_else(|| Retention {
            unaccounted: snap.held.clone(),
            ..Retention::default()
        });
        Ok(Self {
            file: File::from(descriptor),
            holder: snap.holder,
            held: snap.held,
            retention,
            foreign: foreign(&node()),
        })
    }
}

impl Drop for Gpus {
    /// Releases every GPU this daemon holds. The supervisor that owns the claims ends its
    /// processes before its fields drop, so no engine of the deployment runs on a GPU it
    /// releases. The unlock acts on the open file description itself, which a descriptor that a
    /// child forked meanwhile duplicated shares, so the GPUs are free once this returns. A slot's
    /// bytes are left: they name a holder only while its lock is held, and the next holder
    /// writes its own.
    fn drop(&mut self) {
        for &gpu in &self.held {
            match unlock(&self.file, gpu) {
                Ok(()) => tracing::info!(gpu, "released a GPU of the deployment"),
                // The lock then ends with this process.
                Err(error) => tracing::warn!(gpu, %error, "a GPU's claim could not be released"),
            }
        }
    }
}

/// Why a claim was refused.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Refusal {
    #[error(transparent)]
    Held(#[from] Held),
    #[error(transparent)]
    Foreign(#[from] Foreign),
    #[error("the GPU registration file failed: {0}")]
    Io(#[from] io::Error),
}

/// Where `gpu`'s slot begins.
fn offset(gpu: u32) -> u64 {
    u64::from(gpu) * SLOT
}

/// The other builds' registration files ([`FOREIGN`]) in the directory of the registration file
/// `path`.
fn foreign(path: &Path) -> Vec<PathBuf> {
    let directory = path.parent().unwrap_or(Path::new("/"));
    FOREIGN.iter().map(|name| directory.join(name)).collect()
}

/// The holder that the registration file `registry` names for `gpu`, when an open file
/// description holds the lock of its slot there; `None` when it does not, or when the node has
/// no such file. The file is only read: the lock is tested (`F_OFD_GETLK`), never taken.
fn holder_in(registry: &Path, gpu: u32) -> io::Result<Option<String>> {
    let file = match File::open(registry) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!(
                    "reading the registration file {}: {error}",
                    registry.display()
                ),
            ));
        }
    };
    // SAFETY: `flock` is a plain C struct of integers, for which all zero bytes are a value.
    let mut range: libc::flock = unsafe { std::mem::zeroed() };
    range.l_type = libc::F_WRLCK as libc::c_short;
    range.l_whence = libc::SEEK_SET as libc::c_short;
    range.l_start = libc::off_t::try_from(offset(gpu)).map_err(io::Error::other)?;
    range.l_len = SLOT as libc::off_t;
    // SAFETY: fcntl reads and rewrites the lock description it is given, on a descriptor `file`
    // owns. A test needs no write access: the file stays read-only to this daemon.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_GETLK, &mut range) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if range.l_type == libc::F_UNLCK as libc::c_short {
        return Ok(None);
    }
    let mut slot = vec![0; SLOT as usize];
    let read = file.read_at(&mut slot, offset(gpu))?;
    slot.truncate(read);
    let named = slot.split(|&byte| byte == 0).next().unwrap_or_default();
    Ok(Some(String::from_utf8_lossy(named).into_owned()))
}

/// Takes the open file description lock of `gpu`'s slot in `file` without waiting; whether it
/// was taken, `false` when another open file description holds it.
fn lock(file: &File, gpu: u32) -> io::Result<bool> {
    set_lock(file, gpu, libc::F_WRLCK)
}

/// Releases the open file description lock of `gpu`'s slot in `file`, which another open file
/// description never refuses.
fn unlock(file: &File, gpu: u32) -> io::Result<()> {
    set_lock(file, gpu, libc::F_UNLCK).map(drop)
}

/// Sets the open file description lock of `gpu`'s slot in `file` to `kind` (`F_WRLCK` or
/// `F_UNLCK`) without waiting; whether it was set, `false` when another open file description
/// holds a lock that conflicts with it.
fn set_lock(file: &File, gpu: u32, kind: libc::c_int) -> io::Result<bool> {
    // SAFETY: `flock` is a plain C struct of integers, for which all zero bytes are a value.
    let mut range: libc::flock = unsafe { std::mem::zeroed() };
    range.l_type = kind as libc::c_short;
    range.l_whence = libc::SEEK_SET as libc::c_short;
    range.l_start = libc::off_t::try_from(offset(gpu)).map_err(io::Error::other)?;
    range.l_len = SLOT as libc::off_t;
    loop {
        // SAFETY: fcntl reads the lock description it is given, on a descriptor `file` owns.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_OFD_SETLK, &range) } == 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EAGAIN | libc::EACCES) => return Ok(false),
            Some(libc::EINTR) => {}
            _ => return Err(error),
        }
    }
}

/// The node ordinal of the GPU a launch names by `ordinal`: the ordinal itself, or, when the
/// daemon's environment narrows the devices it sees (`CUDA_VISIBLE_DEVICES`), the physical device
/// ordinal that entry names (by integer index or `GPU-<uuid>` resolved through NVIDIA procfs).
///
/// # Errors
///
/// Fails when the variable lists no such entry, or names a device whose physical ordinal cannot be
/// resolved.
pub(crate) fn physical(ordinal: u32) -> Result<u32, String> {
    let Ok(visible) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return Ok(ordinal);
    };
    let entry = visible
        .split(',')
        .map(str::trim)
        .nth(ordinal as usize)
        .ok_or_else(|| {
            format!("CUDA_VISIBLE_DEVICES ({visible}) lists no device of ordinal {ordinal}")
        })?;
    if let Ok(index) = entry.parse::<u32>() {
        return Ok(index);
    }
    if entry.starts_with("GPU-")
        && let Some(minor) = nvidia_minor_for_uuid(Path::new("/proc/driver/nvidia/gpus"), entry)
    {
        return Ok(minor);
    }
    Err(format!(
        "CUDA_VISIBLE_DEVICES names device {entry}, which is neither an integer ordinal nor a \
         resolvable NVIDIA GPU UUID"
    ))
}

/// Resolves a `GPU-<uuid>` (full or prefix match) to its NVIDIA `Device Minor` ordinal under
/// `gpus_dir` (`/proc/driver/nvidia/gpus`).
fn nvidia_minor_for_uuid(gpus_dir: &Path, uuid: &str) -> Option<u32> {
    let entries = std::fs::read_dir(gpus_dir).ok()?;
    for entry in entries.flatten() {
        let info = std::fs::read_to_string(entry.path().join("information")).ok()?;
        if let Some(minor) = parse_nvidia_info_minor(&info, uuid) {
            return Some(minor);
        }
    }
    None
}

/// Parses one `/proc/driver/nvidia/gpus/*/information` file and returns `Device Minor` when its
/// `GPU UUID` matches `uuid` (exact or prefix, matching CUDA's UUID matching rule).
fn parse_nvidia_info_minor(info: &str, uuid: &str) -> Option<u32> {
    let mut found_uuid = None;
    let mut minor = None;
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("GPU UUID:") {
            found_uuid = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("Device Minor:") {
            minor = rest.trim().parse::<u32>().ok();
        }
    }
    let found = found_uuid?;
    (found == uuid || found.starts_with(uuid)).then_some(minor?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU belongs to the one deployment that claimed it: another deployment's claim of it is
    /// refused, naming the holder, while the GPUs no one holds are claimed, and a deployment
    /// claims its own GPUs again.
    #[test]
    fn a_second_deployment_is_refused_a_held_gpu_naming_the_holder() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();
        let mut second = Gpus::open(&path, "second").unwrap();

        first.claim(&[0, 1]).unwrap();
        first.claim(&[1, 0]).unwrap();
        let Err(Refusal::Held(held)) = second.claim(&[2, 1]) else {
            panic!("a held GPU was claimed again");
        };
        assert_eq!(held.gpu, 1);
        assert!(held.holder.contains("deployment first"), "{}", held.holder);
        assert!(held.to_string().contains("deployment first"), "{held}");
        // The GPU before the held one was claimed.
        assert_eq!(second.held(), &BTreeSet::from([2]));
        assert!(matches!(first.claim(&[2]), Err(Refusal::Held(_))));
    }

    /// A GPU that a daemon of another build locks in its own registration file beside this one
    /// is refused, naming that file and its holder, and is not claimed here; the GPUs it does
    /// not lock are claimed, and the GPU is claimed once that lock ends.
    #[test]
    fn a_gpu_registered_by_another_build_is_refused_naming_its_file() {
        let directory = tempfile::tempdir().unwrap();
        let registry = directory.path().join(FOREIGN[0]);
        // That build's daemon holds GPU 1 as its own registration does: its slot names it and
        // an open file description of the file locks the slot.
        let other = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&registry)
            .unwrap();
        other.write_all_at(b"deployment old", offset(1)).unwrap();
        assert!(lock(&other, 1).unwrap());
        let mut claims = Gpus::open(&directory.path().join(NODE), "new").unwrap();

        let Err(Refusal::Foreign(foreign)) = claims.claim(&[0, 1]) else {
            panic!("a GPU another build holds was claimed");
        };
        assert_eq!(foreign.gpu, 1);
        assert_eq!(foreign.registry, registry);
        assert_eq!(foreign.holder, "deployment old");
        assert!(
            foreign
                .to_string()
                .contains(&registry.display().to_string()),
            "{foreign}"
        );
        assert_eq!(claims.held(), &BTreeSet::from([0]));

        unlock(&other, 1).unwrap();
        claims.claim(&[1]).unwrap();
        assert_eq!(claims.held(), &BTreeSet::from([0, 1]));
    }

    /// A claim held by another process is refused, and ends when that process exits.
    #[test]
    fn a_claim_of_another_process_ends_with_its_exit() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        // The registration makes the file, which the holder opens without creating it, so it
        // exists before the holder starts.
        let mut claims = Gpus::open(&path, "this").unwrap();
        // A process of its own takes the lock of GPU 0's slot as a daemon's claim does, and
        // holds it until it reads its standard input's end.
        let mut holder = std::process::Command::new("python3")
            .arg("-c")
            .arg(
                "import fcntl, os, struct, sys\n\
                 fd = os.open(sys.argv[1], os.O_RDWR)\n\
                 os.pwrite(fd, b'deployment other', 0)\n\
                 fcntl.fcntl(fd, 37, struct.pack('hhqqi', fcntl.F_WRLCK, 0, 0, 256, 0))\n\
                 print('held', flush=True)\n\
                 sys.stdin.read()\n",
            )
            .arg(&path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        std::io::BufRead::read_line(
            &mut std::io::BufReader::new(holder.stdout.take().unwrap()),
            &mut line,
        )
        .unwrap();
        assert_eq!(line.trim(), "held");

        let Err(Refusal::Held(held)) = claims.claim(&[0]) else {
            panic!("a GPU another process holds was claimed");
        };
        assert_eq!(held.holder, "deployment other");

        drop(holder.stdin.take());
        assert!(holder.wait().unwrap().success());
        claims.claim(&[0]).unwrap();
    }

    /// A daemon's claims end when it drops them, while a child forked by another thread of its
    /// process still holds a duplicate of the registration's descriptor: the child holds every
    /// descriptor of the process from its fork until its exec closes them.
    #[test]
    fn a_dropped_claim_ends_while_a_forked_child_holds_the_descriptor() {
        use std::io::{Read as _, Write as _};
        use std::os::fd::AsRawFd as _;
        use std::os::unix::process::CommandExt as _;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();
        first.claim(&[0]).unwrap();

        // The child reports its fork on `forked` and waits on `release` before it executes, so it
        // holds the registration's descriptor across the drop below.
        let (mut forked, forked_end) = std::io::pipe().unwrap();
        let (release_end, mut release) = std::io::pipe().unwrap();
        let (forked_end, release_end) = (forked_end.as_raw_fd(), release_end.as_raw_fd());
        let mut command = std::process::Command::new("true");
        // SAFETY: the closure runs in the forked child between fork and exec and calls only
        // `write` and `read`, which are async-signal-safe, on descriptors this test holds open
        // until the child exited.
        unsafe {
            command.pre_exec(move || {
                let mut byte = 0_u8;
                if libc::write(forked_end, std::ptr::from_ref(&byte).cast(), 1) != 1
                    || libc::read(release_end, std::ptr::from_mut(&mut byte).cast(), 1) != 1
                {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        // A spawn returns once its child executed, so it runs on a thread of its own.
        let child = std::thread::spawn(move || command.spawn().unwrap().wait().unwrap());
        forked.read_exact(&mut [0]).unwrap();

        drop(first);
        let mut second = Gpus::open(&path, "second").unwrap();
        let claimed = second.claim(&[0]);

        release.write_all(&[1]).unwrap();
        assert!(child.join().unwrap().success());
        claimed.expect("the dropped claim of GPU 0 ended");
    }

    /// The next image of an exec holds the claims of the descriptor it was passed: the claims
    /// outlive the previous image, and end with the next image.
    #[test]
    fn a_successor_goes_on_with_the_claims() {
        use service::{Checkpointable as _, FdTable};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut previous = Gpus::open(&path, "first").unwrap();
        previous.claim(&[0]).unwrap();
        let mut fds = FdTable::new();
        let snap = previous.checkpoint(&mut fds).unwrap();
        let next = Gpus::restore(snap, &mut fds, &()).unwrap();
        assert_eq!(next.held(), &BTreeSet::from([0]));

        let mut other = Gpus::open(&path, "second").unwrap();
        assert!(other.claim(&[0]).is_err());

        drop(next);
        other.claim(&[0]).unwrap();
    }

    /// The scope of rank `rank` of worker group `group`.
    fn scope(group: &str, rank: u32) -> Scope {
        Scope {
            group: group.to_owned(),
            rank,
        }
    }

    /// Places epoch `epoch` on `gpus` as an engine does, one rank of group `engine` per GPU in
    /// order, and has the engine, claimant `engine`, claim its scopes: what a spawn of the epoch
    /// and its engine's claim leave.
    fn serve(gpus: &mut Gpus, epoch: u64, engine: u64, devices: &[u32]) -> Vec<Scope> {
        gpus.claim(devices).unwrap();
        let scopes: Vec<Scope> = (0..)
            .map(|rank| scope("engine", rank))
            .take(devices.len())
            .collect();
        gpus.place(epoch, scopes.iter().cloned().zip(devices.iter().copied()));
        gpus.claimed(StorageClaim {
            claimant: storage::Claimant::Engine(engine),
            epoch,
            scopes: &scopes,
            retire: &[],
            release: &[],
        });
        scopes
    }

    /// An epoch update that moves a deployment from GPUs 0 and 1 to GPUs 2 and 3 leaves 0 and 1
    /// to other deployments once the previous epoch's processes ended and its commit retired its
    /// storage, and not before: its processes running, or its storage retained, keep them.
    #[test]
    fn the_gpus_an_epoch_update_left_are_released_once_the_previous_epoch_retired() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();
        let mut second = Gpus::open(&path, "second").unwrap();

        serve(&mut first, 1, 1, &[0, 1]);
        let target = serve(&mut first, 2, 2, &[2, 3]);
        // Both epochs' processes run.
        assert!(first.release(&BTreeSet::from([0, 1, 2, 3])).is_empty());

        // The previous epoch's processes ended; its storage is retained until the commit.
        assert!(first.release(&BTreeSet::from([2, 3])).is_empty());
        assert!(matches!(second.claim(&[0]), Err(Refusal::Held(_))));

        // The commit's claim of the target retires the previous epoch.
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 2,
            scopes: &target,
            retire: &[1],
            release: &[],
        });
        assert_eq!(first.release(&BTreeSet::from([2, 3])), vec![0, 1]);
        assert_eq!(first.held(), &BTreeSet::from([2, 3]));
        second.claim(&[0, 1]).unwrap();
        assert!(matches!(second.claim(&[2]), Err(Refusal::Held(_))));
    }

    /// A previous epoch kept as its weights while its successor is on trial keeps its GPUs once
    /// its processes exited: a rollback starts it again on them, which finds them still held,
    /// and the target's GPUs, which the rollback retires, are released.
    #[test]
    fn a_previous_epoch_kept_as_its_weights_keeps_its_gpus_for_a_rollback() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();
        let mut second = Gpus::open(&path, "second").unwrap();

        let previous = serve(&mut first, 1, 1, &[0, 1]);
        serve(&mut first, 2, 2, &[2, 3]);
        // The previous epoch's processes exited as the trial began, its weights retained.
        assert!(first.release(&BTreeSet::from([2, 3])).is_empty());
        assert!(matches!(second.claim(&[1]), Err(Refusal::Held(_))));

        // The rollback stops the target and retires its storage with a claim of the previous
        // epoch, then starts the previous epoch again on its GPUs.
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 1,
            scopes: &previous,
            retire: &[2],
            release: &[],
        });
        assert_eq!(first.release(&BTreeSet::new()), vec![2, 3]);
        first.claim(&[0, 1]).unwrap();
        second.claim(&[2, 3]).unwrap();
    }

    /// A GPU released and needed again is claimed again, unless another deployment took it
    /// meanwhile: the claim is refused naming the holder, so the GPU is never shared.
    #[test]
    fn a_released_gpu_is_claimed_again_unless_another_deployment_took_it() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();
        let mut second = Gpus::open(&path, "second").unwrap();

        serve(&mut first, 1, 1, &[0, 1]);
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 2,
            scopes: &[],
            retire: &[1],
            release: &[],
        });
        assert_eq!(first.release(&BTreeSet::new()), vec![0, 1]);

        first.claim(&[0]).unwrap();
        second.claim(&[1]).unwrap();
        let Err(Refusal::Held(held)) = first.claim(&[1]) else {
            panic!("a GPU another deployment took was claimed again");
        };
        assert_eq!(held.gpu, 1);
        assert!(held.holder.contains("deployment second"), "{}", held.holder);
    }

    /// The scopes an update moved to another epoch end the retention of their GPUs alone: the
    /// epoch keeps the GPUs of the scopes it still serves. A claimant that stops naming a scope
    /// leaves it retained while another claimant of the epoch names it.
    #[test]
    fn a_scope_keeps_its_gpu_while_some_claimant_names_it() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut first = Gpus::open(&path, "first").unwrap();

        let scopes = serve(&mut first, 1, 1, &[0, 1]);
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 1,
            scopes: &scopes,
            retire: &[],
            release: &[],
        });
        // The engine claims again without its second rank: the head still names it.
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Engine(1),
            epoch: 1,
            scopes: &scopes[..1],
            retire: &[],
            release: &[],
        });
        assert!(first.release(&BTreeSet::new()).is_empty());

        // An update moved the second rank's replica to another epoch: the epoch's retention of
        // its scope ends, whichever claimant named it.
        first.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 1,
            scopes: &scopes[..1],
            retire: &[],
            release: &scopes[1..],
        });
        assert_eq!(first.release(&BTreeSet::new()), vec![1]);
        assert_eq!(first.held(), &BTreeSet::from([0]));
    }

    /// The next image of an exec releases what the previous image would have: what keeps each
    /// GPU crosses the exec with the claims. A previous image that predates releases states
    /// nothing of it, and the next image keeps every GPU it held until it stops.
    #[test]
    fn what_keeps_a_gpu_crosses_the_exec() {
        use service::{Checkpointable as _, FdTable};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut previous = Gpus::open(&path, "first").unwrap();
        serve(&mut previous, 1, 1, &[0]);
        serve(&mut previous, 2, 2, &[1]);
        let mut fds = FdTable::new();
        let snap = previous.checkpoint(&mut fds).unwrap();
        let mut next = Gpus::restore(snap, &mut fds, &()).unwrap();
        next.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 2,
            scopes: &[scope("engine", 0)],
            retire: &[1],
            release: &[],
        });
        assert_eq!(next.release(&BTreeSet::new()), vec![0]);
        let mut fds = FdTable::new();
        let snap = next.checkpoint(&mut fds).unwrap();

        // The same snapshot as an image that predates releases writes it.
        let mut stated = serde_json::to_value(&snap).unwrap();
        stated.as_object_mut().unwrap().remove("retention");
        let older: GpusSnapshot = serde_json::from_value(stated).unwrap();
        let mut next = Gpus::restore(older, &mut fds, &()).unwrap();
        assert!(next.release(&BTreeSet::new()).is_empty());
        assert_eq!(next.held(), &BTreeSet::from([1]));
    }

    /// Adopting from an older image without a retention record reconstructs GPU retention from
    /// the adopted launches once every epoch retaining device storage at the Storage Server is
    /// accounted for, allowing GPUs to be released when that epoch later retires. If the Storage
    /// Server retains an unaccounted epoch (or cannot be queried), GPUs stay conservatively held.
    #[test]
    fn an_older_images_claims_are_reconstructed_and_released_on_retirement() {
        use service::{Checkpointable as _, FdTable};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(NODE);
        let mut previous = Gpus::open(&path, "first").unwrap();
        serve(&mut previous, 1, 1, &[0, 1]);
        let mut fds = FdTable::new();
        let snap = previous.checkpoint(&mut fds).unwrap();

        // Strip `retention` to simulate an older daemon image.
        let mut stated = serde_json::to_value(&snap).unwrap();
        stated.as_object_mut().unwrap().remove("retention");
        let older: GpusSnapshot = serde_json::from_value(stated).unwrap();
        let mut next = Gpus::restore(older, &mut fds, &()).unwrap();
        assert!(next.has_unaccounted());

        let ranks = vec![(scope("engine", 0), 0), (scope("engine", 1), 1)];

        // Unknown extra retained epoch at the Storage Server keeps GPUs conservatively pinned.
        next.reconstruct(
            [
                (1, storage::Claimant::Head, ranks.clone()),
                (1, storage::Claimant::Engine(1), ranks.clone()),
            ],
            Some(&BTreeSet::from([1, 99])),
        );
        assert!(next.has_unaccounted());
        assert!(next.release(&BTreeSet::new()).is_empty());

        // Once every retained device epoch is accounted for, unaccounted clears; epoch 1 still
        // keeps GPUs 0 and 1 until retired, then releases both.
        next.reconstruct(
            [
                (1, storage::Claimant::Head, ranks.clone()),
                (1, storage::Claimant::Engine(1), ranks),
            ],
            Some(&BTreeSet::from([1])),
        );
        assert!(!next.has_unaccounted());
        assert!(next.release(&BTreeSet::new()).is_empty());

        next.claimed(StorageClaim {
            claimant: storage::Claimant::Head,
            epoch: 2,
            scopes: &[],
            retire: &[1],
            release: &[],
        });
        assert_eq!(next.release(&BTreeSet::new()), vec![0, 1]);
        assert!(next.held().is_empty());
    }

    /// A launch's ordinal names the device the daemon's visible devices list at it.
    #[test]
    fn an_ordinal_names_the_physical_gpu() {
        // The test's environment states no narrowing of its devices, or one by ordinals.
        if let Ok(visible) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let first = visible.split(',').next().unwrap().trim();
            if let Ok(first) = first.parse::<u32>() {
                assert_eq!(physical(0), Ok(first));
            }
        } else {
            assert_eq!(physical(5), Ok(5));
        }
    }
}
