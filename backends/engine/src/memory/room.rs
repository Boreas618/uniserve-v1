//! Room in a GPU's quota and expert-commit weight reports.

use serde::{Deserialize, Serialize};

use super::division;

/// The room one device has beside what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Room {
    /// Bytes the deployment's quota of the GPU leaves beside its current reservations.
    pub quota: u64,
    /// Bytes by which `quota.usage()` currently exceeds `quota.limit` (zero when within limit).
    /// Preserved so [`Self::holds`] requires `given_back` to cover both this overhang and the
    /// requested `bytes` rather than losing the deficit to saturation.
    #[serde(default)]
    pub quota_deficit: u64,
    /// Bytes the device has free.
    pub free: u64,
    /// Bytes of the quota that other epochs of the deployment hold and the rank's does not
    /// (`division::held_elsewhere`), which return to the quota and the device as those epochs
    /// drain: what the rank's epoch holds beside the rest as if it served the GPU alone.
    pub elsewhere: u64,
}

impl Room {
    /// The room of a device whose deployment's quota is `quota` and which has `free` bytes free,
    /// for a rank of `epoch`: what the quota leaves, what the device has free, and what other
    /// epochs of the deployment hold of the quota. A quota of no limit leaves what the device has.
    pub(crate) fn of(quota: &storage::Quota, free: u64, epoch: u64) -> Self {
        let reserved = quota.usage();

        Self {
            quota: quota
                .limit
                .map_or(free, |limit| limit.saturating_sub(reserved)),
            quota_deficit: quota
                .limit
                .map_or(0, |limit| reserved.saturating_sub(limit)),
            free,
            elsewhere: division::held_elsewhere(quota, epoch),
        }
    }

    /// Whether a load of `bytes` fits here once `given_back` bytes of the device leave. The graph
    /// pools a process gives back free the device and the quota alike, because a rank that serves
    /// reserves them in the quota and a suspension takes them out of it.
    pub(crate) fn holds(self, bytes: u64, given_back: u64) -> bool {
        let quota = self
            .quota
            .saturating_add(given_back)
            .saturating_sub(self.quota_deficit);
        let free = self.free.saturating_add(given_back);
        bytes <= quota.min(free)
    }
}

/// What a rank responds of an expert commit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WeightsUpdated {
    /// The rank's worker group and rank; `None` from a worker of no
    /// storage scope.
    #[serde(default)]
    pub(crate) group: Option<String>,
    #[serde(default)]
    pub(crate) rank: Option<u32>,
    /// The weights the commit mapped at the addresses of the ones they replace.
    #[serde(default)]
    pub(crate) moved: usize,
}
