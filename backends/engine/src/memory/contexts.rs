//! Declaration-driven context layer over `uniserve_core::contexts::Contexts`.
//!
//! Every model — dense causal LM, sliding-window attention, hybrid recurrent state (Qwen3.6),
//! vision-language encoders (Qwen3-VL), and multi-context video diffusion (`H3State` in
//! `packages/minimax-h3`) — declares its contexts by [`ContextDecl`]. The base runs one uniform
//! [`Contexts`] state machine (aligned with `Contexts.tla` and proven by Verus) for admission,
//! prefix lookup across device blocks and registered [`TierRegistry`] backends, sliding-window
//! release, COW snapshots on `Overwrite` contexts, V1 read-only block protection on commit,
//! preemption, reclamation, fault rollback, and group migration.

use uniserve_core::contexts::{BlockKey, ContextDecl, Contexts, Input, KeyForm, Output, Token};
use uniserve_core::key::Digest;
use uniserve_core::{Key, Machine};

use crate::error::{Error, Result};
use crate::memory::tier::TierRegistry;

/// One recorded transition of the engine's context layer, structured for `Contexts.tla` trace
/// alignment (`tools/verification/context-layer/scripts/trace.py`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextTraceEntry {
    pub step: u64,
    pub action: String,
    pub outputs: Vec<Output>,
}

/// Computes the stable 256-bit storage [`Key`] of a context layer [`BlockKey`] for tier lookups
/// (`TierBackend::holds` / `get` / `put`).
pub fn storage_key(key: &BlockKey) -> Key {
    let mut digest = Digest::new(b"uniserve-context-block");
    digest.number(key.ver as u64);
    digest.number(key.ctx as u64);
    digest.number(match key.form {
        KeyForm::Content => 0,
        KeyForm::Prefix => 1,
        KeyForm::Snapshot => 2,
    });
    for &tok in &key.tokens {
        digest.number(u64::from(tok));
    }
    Key(digest.finish())
}

/// Engine-side driver binding the verified [`Contexts`] machine to registered [`TierRegistry`]
/// backends (host memory, `mock`, remote stores) and recording `Contexts.tla`-compatible traces.
pub struct ContextManager {
    core: Contexts,
    tiers: TierRegistry,
    /// Pending hardware V1 read-only protection requests (`block_id`) emitted on `Commit`.
    pending_readonly: Vec<usize>,
    /// Optional trace buffer recording every input/output step for `Contexts.tla` replay.
    trace: Option<Vec<ContextTraceEntry>>,
    step: u64,
}

impl ContextManager {
    /// Creates a new declaration-driven context manager over `decls`.
    pub fn new(
        block_size: usize,
        max_len: usize,
        decls: Vec<ContextDecl>,
        caps: Vec<usize>,
        total_blocks: usize,
        tiers: TierRegistry,
    ) -> Self {
        Self {
            core: Contexts::new(block_size, max_len, decls, caps, total_blocks),
            tiers,
            pending_readonly: Vec::new(),
            trace: None,
            step: 0,
        }
    }

    /// Enables recording every transition for `Contexts.tla` trace verification.
    pub fn enable_trace(&mut self) {
        if self.trace.is_none() {
            self.trace = Some(Vec::new());
        }
    }

    /// Returns the recorded context trace entries, if tracing is enabled.
    pub fn trace(&self) -> &[ContextTraceEntry] {
        self.trace.as_deref().unwrap_or(&[])
    }

    /// Read-only access to the underlying verified [`Contexts`] machine.
    pub fn core(&self) -> &Contexts {
        &self.core
    }

    /// Mutable access to the tier registry (for registering/unregistering `mock` or remote tiers).
    pub fn tiers_mut(&mut self) -> &mut TierRegistry {
        &mut self.tiers
    }

    /// Drives one [`Input`] through the verified `Contexts` machine, checks its invariants,
    /// captures any read-only block publications, and returns all emitted [`Output`]s.
    pub fn apply(&mut self, label: &str, input: Input) -> Result<Vec<Output>> {
        self.core.take(input);
        let mut outs = Vec::new();
        while let Some(out) = self.core.next() {
            if let Output::Committed {
                ref protect_read_only,
                ..
            } = out
            {
                self.pending_readonly.extend_from_slice(protect_read_only);
            }
            outs.push(out);
        }
        self.core.check().map_err(|msg| {
            Error::Invariant(format!("Contexts invariant failed after {label}: {msg}"))
        })?;
        self.step += 1;
        if let Some(trace) = self.trace.as_mut() {
            trace.push(ContextTraceEntry {
                step: self.step,
                action: label.to_owned(),
                outputs: outs.clone(),
            });
        }
        Ok(outs)
    }

    /// Drains block ids newly published as read-only for V1 hardware protection (`cuMemSetAccess`).
    pub fn take_pending_readonly(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.pending_readonly)
    }

    /// Registers a request with `prompt` on `home` group and admits it, consulting registered
    /// [`TierRegistry`] backends (`"host"`, `"mock"`, remote tiers) for every full prompt block
    /// missing from device memory.
    ///
    /// When `packages/mock` registers `"mock"` (`Tier: mock`), `holds` returns `true` for every
    /// full prompt block; each block is loaded directly into the device pool as shared so the
    /// request enters running state at the deepest prompt block boundary without running prefill
    /// over those blocks.
    ///
    /// Returns `(request_id, admitted_prefix_positions, outputs)`.
    pub fn admit_with_tiers(
        &mut self,
        home: usize,
        prompt: Vec<Token>,
    ) -> Result<(usize, usize, Vec<Output>)> {
        let mut all_outputs = Vec::new();
        let added = self.apply(
            "AddRequest",
            Input::AddRequest {
                home,
                prompt: prompt.clone(),
            },
        )?;
        let req_id = added
            .iter()
            .find_map(|o| match *o {
                Output::Added { request } => Some(request),
                _ => None,
            })
            .ok_or_else(|| Error::Invariant("AddRequest produced no request id".into()))?;
        all_outputs.extend(added);

        // Probe registered tiers for every full prompt block across all declared contexts.
        let full_blocks = prompt.len() / self.core.block_size();
        let num_ctxs = self.core.decls().len();
        for blk_idx in 0..full_blocks {
            for ctx in 0..num_ctxs {
                let Some(bkey) = self.core.key_for(ctx, &prompt, blk_idx) else {
                    continue;
                };
                if self.core.lookup(home, &bkey).is_some() {
                    continue;
                }
                let skey = storage_key(&bkey);
                if self.tiers.holds(&skey) {
                    let bytes =
                        self.core.decls()[ctx].bytes_per_position as usize * self.core.block_size();
                    let mut scratch = vec![0u8; bytes.max(64)];
                    let _ = self.tiers.get(&skey, &mut scratch)?;
                    if let Some(block_id) = self.core.load_tier_block(home, bkey) {
                        // A tier-loaded shared block is immediately read-only under V1.
                        self.pending_readonly.push(block_id);
                    }
                }
            }
        }

        let admit_outs = self.apply("Admit", Input::Admit { request: req_id })?;
        let prefix = admit_outs
            .iter()
            .find_map(|o| match *o {
                Output::Admitted { prefix, .. } => Some(prefix),
                _ => None,
            })
            .unwrap_or(0);
        all_outputs.extend(admit_outs);
        Ok((req_id, prefix, all_outputs))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use uniserve_core::contexts::Kind;

    use super::*;
    use crate::memory::tier::TierBackend;

    /// Deterministic test double that satisfies every prefix lookup without backing storage.
    struct SyntheticHitTier {
        seed: u64,
    }

    impl TierBackend for SyntheticHitTier {
        fn name(&self) -> &str {
            "synthetic"
        }

        fn holds(&self, _key: &Key) -> bool {
            true
        }

        fn get(&self, key: &Key, dst: &mut [u8]) -> Result<()> {
            let mut state = self.seed ^ u64::from_le_bytes(key.0[0..8].try_into().unwrap());
            for byte in dst.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (state >> 56) as u8;
            }
            Ok(())
        }

        fn put(&self, _key: &Key, _src: &[u8]) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn synthetic_tier_skips_prefill_and_starts_decode_directly() {
        let decls = vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("recurrent", Kind::Overwrite, 0, false),
        ];
        let mut tiers = TierRegistry::with_host(1 << 20);
        tiers.register(Arc::new(SyntheticHitTier { seed: 42 }));

        let mut mgr = ContextManager::new(4, 32, decls, vec![32], 32, tiers);
        mgr.enable_trace();

        // 17-token prompt = 4 full blocks of 4 tokens + 1 final token: `Tier: mock` serves every
        // full prefix block, so admission reaches position 16 immediately (leaving only the 1
        // final token, matching `Contexts.tla` `Depths(r) = 0..(Len-1)`).
        let prompt: Vec<Token> = (1..=17).collect();
        let (req, prefix, _) = mgr.admit_with_tiers(0, prompt).unwrap();
        assert_eq!(
            prefix, 16,
            "mock tier hits all full prompt prefix blocks on admission"
        );
        assert_eq!(mgr.core().requests()[req].n, 16);
        assert!(!mgr.take_pending_readonly().is_empty());
        assert!(mgr.trace().len() >= 2);
    }

    #[test]
    fn multi_context_video_h3_state_sliding_window_and_fault_preserve_invariants() {
        // MiniMax-H3 `H3State` (4 contexts) + sliding window + content-keyed context.
        let decls = vec![
            ContextDecl::new("text", Kind::Append, 8, false),
            ContextDecl::new("conditioning", Kind::Append, 0, true),
            ContextDecl::new("video", Kind::Overwrite, 0, false),
            ContextDecl::new("audio", Kind::Overwrite, 0, false),
        ];
        let tiers = TierRegistry::with_host(1 << 20);
        let mut mgr = ContextManager::new(4, 32, decls, vec![32, 32], 64, tiers);
        mgr.enable_trace();

        let prompt: Vec<Token> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let (req, prefix, _) = mgr.admit_with_tiers(0, prompt).unwrap();
        assert_eq!(prefix, 0);

        // Pick -> Forward -> Commit 4 positions (1 full block) with snapshots on both Overwrite
        // contexts (`video` and `audio`), verifying V1 read-only block publication.
        mgr.apply(
            "Pick",
            Input::Pick {
                request: req,
                tokens: 4,
                drafts: Vec::new(),
            },
        )
        .unwrap();
        mgr.apply("Forward", Input::Forward { request: req })
            .unwrap();
        mgr.apply(
            "Commit",
            Input::Commit {
                request: req,
                accepted: 0,
                sampled: None,
                snapshots: vec![2, 3],
            },
        )
        .unwrap();
        assert_eq!(mgr.core().requests()[req].n, 4);
        assert!(
            !mgr.take_pending_readonly().is_empty(),
            "committing full block publishes V1 read-only blocks"
        );

        // Package trap during next Pick (before Forward writes Overwrite live blocks):
        // Fault discards uncommitted step while preserving committed prefix of 4 positions.
        mgr.apply(
            "Pick",
            Input::Pick {
                request: req,
                tokens: 4,
                drafts: Vec::new(),
            },
        )
        .unwrap();
        mgr.apply("Fault", Input::Fault).unwrap();
        assert_eq!(mgr.core().requests()[req].n, 4);

        // Group migration preserves committed positions without recomputation.
        mgr.apply(
            "MoveGroup",
            Input::MoveGroup {
                request: req,
                group: 1,
            },
        )
        .unwrap();
        assert_eq!(mgr.core().requests()[req].group, 1);
        assert_eq!(mgr.core().requests()[req].n, 4);
    }
}
