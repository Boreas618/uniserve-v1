//! Stream-ordered publisher state and [`platform::SmCopier`] owner for `MutableArena` (`arena_rw`)
//! into hardware read-only `ImmutableArena` (`arena_ro`) transfers via the base-private `immut_rw`
//! `Lease<ReadWrite>` alias.
//!
//! Locked to the shared [`platform::SmCopier`] batched SM copy kernel (`pdl: false` unconditionally)
//! per the GB200 hardware gate: intra-GPU D2D `cuMemcpyBatchAsync_v2` falls back to SM on driver
//! 580.82.07 and breaches TTFT/P2P redlines, whereas `SmCopier` publishes 61.4 MiB in ~26 µs with
//! zero P2P interference and full static CUDA graph compatibility.
//!
//! All live `MutableArena -> ImmutableArena` publications flow through a single path,
//! [`super::KvStorage::move_pages`], which enforces:
//! 1. **Trial isolation**: while a trial generation is active (`trial_generation == Some(gen)`),
//!    cross-subregion moves into `ImmutableArena` are refused before any GPU work is issued.
//! 2. **Single-stream ordering without unused streams**: copies submit directly onto the caller's
//!    stream (`SmCopier`, `pdl: false`) using a zero-copy device-mapped pinned host descriptor
//!    ring (zero GPU VRAM allocated for descriptors).

use platform::{DeviceId, SmCopier};

use crate::error::Result;

/// Single-path `MutableArena -> ImmutableArena` publication guard and [`SmCopier`] owner.
pub(crate) struct Publisher {
    copier: Option<SmCopier>,
    /// Active uncommitted trial generation whose blocks must not cross into `ImmutableArena`.
    trial_generation: Option<u64>,
}

impl Publisher {
    /// A host-only publisher for meta arenas or modes that never publish (`"off"`).
    pub(crate) fn none() -> Self {
        Self {
            copier: None,
            trial_generation: None,
        }
    }

    /// A device publisher on `device` owning an [`SmCopier`] locked to `batched_sm_copy`
    /// (`pdl: false`), using a zero-copy device-mapped pinned host descriptor ring (zero GPU VRAM
    /// allocated for descriptors).
    pub(crate) fn new(device: DeviceId) -> Result<Self> {
        Ok(Self {
            copier: Some(SmCopier::new(device)?),
            trial_generation: None,
        })
    }

    /// Whether an uncommitted trial generation barrier is currently active.
    pub(crate) fn is_trial_active(&self) -> bool {
        self.trial_generation.is_some()
    }

    /// Marks `generation` as an uncommitted trial: any cross-subregion publication into
    /// `ImmutableArena` is refused until [`Self::commit_trial`] or [`Self::rollback_trial`].
    pub(crate) fn begin_trial(&mut self, generation: u64) {
        self.trial_generation = Some(generation);
    }

    /// Lifts the trial publication barrier once `generation::commit` succeeds.
    pub(crate) fn commit_trial(&mut self, generation: u64) {
        if self.trial_generation == Some(generation) {
            self.trial_generation = None;
        }
    }

    /// Lifts the trial publication barrier after `generation` rolls back and its `MutableState` is
    /// discarded.
    pub(crate) fn rollback_trial(&mut self, generation: u64) {
        if self.trial_generation == Some(generation) {
            self.trial_generation = None;
        }
    }

    /// Exposes the underlying [`SmCopier`] for intra-GPU copy-on-publish and page-move batches so
    /// every dual-arena device copy shares the same SM copy kernel and descriptor staging.
    pub(crate) fn copier_mut(&mut self) -> Option<&mut SmCopier> {
        self.copier.as_mut()
    }

    /// Non-blocking reclamation of completed descriptor slices held by [`SmCopier`].
    pub(crate) fn reclaim_completed(&mut self) -> Result<()> {
        if let Some(copier) = &mut self.copier {
            copier.reclaim_completed()?;
        }
        Ok(())
    }
}
