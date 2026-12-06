//! Device quotas, reservations, and host storage room records.

pub use hlse_core::device_storage::{QuotaClass, StorageTag};
use serde::{Deserialize, Serialize};

use crate::handshake::Scope;
use crate::records::{Segment, gpu_name};

/// One deployment's quota of one GPU: everything the deployment's
/// epochs hold on it, and the Transfer Server's items there, beside which
/// every deployment that uses the GPU holds its storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quota {
    /// The GPU's UUID.
    pub gpu: [u8; 16],
    /// The deployment; `None` for the quota of a GPU only the Transfer Server reserves.
    pub deployment: Option<String>,
    /// The GPU's total storage, as the processes that use it state it; 0
    /// until one does.
    pub total: u64,
    /// `⌊total × fraction⌋` for the smallest fraction an epoch of the
    /// deployment states for the GPU; `None` until one states one.
    pub limit: Option<u64>,
    pub reservations: Vec<Reservation>,
    /// The bandwidth of copies from host storage to the GPU, in bytes per
    /// second, as the host's Transfer Server measured it when it started;
    /// `None` while none did. What returns from host storage to the GPU
    /// takes its bytes over this time.
    pub host_link_bytes_per_second: Option<u64>,
    /// The device storage the Transfer Server's CUDA context takes on the
    /// GPU while it holds one, as the host's transfer calibration states it,
    /// whether or not a Transfer Server is connected now (one restarting, or
    /// the next of an exec); 0 for a GPU the host's calibration does not
    /// measure. The quota reserves it as an entry
    /// ([`StorageTag::TransferContext`]) only while the Transfer Server holds the
    /// context, from its first work on the GPU to its last, so a division of the GPU that
    /// leaves room for transfers counts it whether or not it is reserved.
    pub transfer_context: u64,
    /// The device storage the stagings the Transfer Server keeps for the deployment's other
    /// hosts may still take on the GPU: [`STAGING_BYTES`](crate::protocol::STAGING_BYTES), the
    /// bound of one peer's staging on one end, for each of the deployment's other hosts
    /// (`storage_config.peer_hosts`), less the stagings the quota reserves now
    /// ([`StorageTag::Staging`] of the Transfer Server). The Transfer Server reserves a staging
    /// chunk as a peer's exposure needs it, so a division of the GPU that leaves room for
    /// transfers counts it beside the context. 0 for a deployment of one host, and on a
    /// connection of a version before 40, which states none.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub transfer_staging: u64,
}

/// Whether `bytes` is zero: a quota that states no staging room sends none.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if passes the field by reference"
)]
fn is_zero(bytes: &u64) -> bool {
    *bytes == 0
}

/// One entry of a [`Quota`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reservation {
    /// Diagnostic storage tag for logs, `/metrics`, and per-subsystem slot attribution.
    pub tag: StorageTag,
    /// The worker scope that holds it; `None` for the Transfer Server's
    /// items and for storages several scopes hold.
    pub scope: Option<Scope>,
    /// The epochs that hold it: one for an epoch's own, two for the storages
    /// a successor epoch maps of its predecessor, which are reserved once;
    /// none for the Transfer Server's items.
    pub epochs: Vec<u64>,
    /// The segment of a [`StorageTag::CacheSegment`].
    pub segment: Option<Segment>,
    pub bytes: u64,
}

impl Quota {
    /// The bytes every reservation inside the deployment's quota takes: what its quota limit
    /// holds (every entry whose [`QuotaClass`] is in-quota, i.e., not [`QuotaClass::DeviceRoomOnly`]).
    pub fn usage(&self) -> u64 {
        self.bytes(|reservation| reservation.quota_class().in_quota())
    }

    /// The bytes of the entries `select` picks.
    pub fn bytes(&self, select: impl Fn(&Reservation) -> bool) -> u64 {
        self.reservations
            .iter()
            .filter(|reservation| select(reservation))
            .map(|reservation| reservation.bytes)
            .sum()
    }

    /// Every entry, one per line, for a refusal or a log.
    pub fn describe(&self) -> String {
        let limit = self.limit.map_or_else(
            || "no limit".to_owned(),
            |limit| format!("a limit of {limit}"),
        );
        let holder = self.deployment.as_deref().unwrap_or("the Transfer Server");
        let mut lines = vec![format!(
            "GPU {} of {holder}: {} bytes reserved of {limit}",
            gpu_name(&self.gpu),
            self.usage(),
        )];
        for reservation in &self.reservations {
            lines.push(format!("  {}", reservation.describe()));
        }
        lines.join("\n")
    }
}

impl Reservation {
    /// The 3-class accounting domain governing quota inequalities for this reservation.
    pub const fn quota_class(&self) -> QuotaClass {
        self.tag.quota_class()
    }

    /// The entry on one line: its tag, holder and bytes.
    pub fn describe(&self) -> String {
        let epochs: Vec<String> = self.epochs.iter().map(u64::to_string).collect();
        let holder = match (&self.scope, epochs.is_empty()) {
            (None, true) => "the Transfer Server".to_owned(),
            (Some(scope), _) => format!("{scope} of epoch {}", epochs.join(" and ")),
            (None, false) => format!("epoch {}", epochs.join(" and ")),
        };
        let segment = self
            .segment
            .map(|segment| format!(" {}/{}", segment.epoch, segment.ordinal))
            .unwrap_or_default();
        format!(
            "{}{segment} of {holder}: {} bytes",
            self.tag.name(),
            self.bytes
        )
    }
}
