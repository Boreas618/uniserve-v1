//! Stream-ordered [`platform::SmCopier`] owner for `MutableArena` (`arena_rw`) into hardware
//! read-only `ImmutableArena` (`arena_ro`) transfers via the base-private `immut_rw`
//! `Lease<ReadWrite>` alias.
//!
//! Uses the shared [`platform::SmCopier`] batched SM copy kernel (`pdl: false` unconditionally)
//! for intra-GPU D2D publication with zero P2P interference and full static CUDA graph
//! compatibility.
//!
//! All live `MutableArena -> ImmutableArena` publications flow through a single path,
//! [`super::KvStorage::move_pages`], submitting directly onto the caller's stream using a
//! zero-copy device-mapped pinned host descriptor ring (zero GPU VRAM allocated for descriptors).
//! Trial isolation is enforced in the core context state machine (`Contexts::publishing = false`
//! during an uncommitted trial), so every block scheduled for publication is already trusted.

use platform::Background;
use platform::{DeviceId, SmCopier};

use crate::error::Result;

/// Single-path `MutableArena -> ImmutableArena` [`SmCopier`] owner.
pub(crate) struct Publisher {
    copier: Option<SmCopier>,
}

impl Publisher {
    /// A host-only publisher for meta arenas or modes that never publish (`"off"`).
    pub(crate) fn none() -> Self {
        Self { copier: None }
    }

    /// A device publisher on `device` owning an [`SmCopier`] locked to `batched_sm_copy`
    /// (`pdl: false`), using a zero-copy device-mapped pinned host descriptor ring (zero GPU VRAM
    /// allocated for descriptors).
    pub(crate) fn new(background: &Background, device: DeviceId) -> Result<Self> {
        Ok(Self {
            copier: Some(SmCopier::new(background, device)?),
        })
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
