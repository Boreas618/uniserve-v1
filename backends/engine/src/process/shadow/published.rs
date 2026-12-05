//! The baseline a sandbox publishes on its host's Storage Server for the epoch that succeeds its
//! engine's, and the comparison that epoch's sandbox makes with it.
//!
//! Each process of a sandbox that holds a rank computing logits publishes that first rank's
//! baseline suite ([`Published`]) as one read-only host tensor, under a scope of its own
//! ([`BASELINE_GROUP`], the process's first rank on its host) in its engine's epoch: once its baseline is
//! computed and again whenever a commit makes another generation the baseline, each publication
//! releasing the one before it. The tensor outlives the sandbox (an epoch update ends the
//! predecessor's sandbox before its targets start) and is released with the epoch. Its key is
//! the digest of its bytes; its name states the epoch and when it was published
//! ([`name_prefix`]), by which the successor finds the latest.
//!
//! An epoch update's target computes its own baseline, reads the predecessor's on its host, and
//! runs its suite once more forced onto the predecessor's choices, as a candidate generation's
//! runs forced onto the baseline's: the rows of both then read the same inputs, and the same
//! judge compares them under the same bounds (`super::worker`). The comparison is made only when
//! both suites are of the same checkpoint, the same prompt tokens and the same steps
//! ([`Identity`]); otherwise its reason is the update's `uncompared`.

use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use std::collections::BTreeSet;

use anyhow::{Context as _, Result, bail};
use proto::config::ParallelConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, TensorRecord};

use crate::memory::client::{StorageClient, StorageLaunch};

use super::probes::SuiteOutputs;

/// The worker group of the scope a sandbox publishes its baseline under: a scope of its own, so
/// no serving rank's retention (which releases what its scope retains beyond the keys it lists)
/// reaches the baseline, which every claim of the epoch on the host names (the daemon's
/// `host_scopes`), so the epoch retains it as long as it is on the host.
const BASELINE_GROUP: &str = proto::SHADOW_BASELINE_GROUP;

/// What a suite's logits rows are of: two suites compare row for row only when all of it is
/// alike.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Identity {
    /// The checkpoint the ranks read their weights from.
    pub(super) checkpoint: String,
    /// The digest of the suite's prompt tokens (`super::probes::ProbeText::digest`): another
    /// tokenizer changes it.
    pub(super) tokens: [u8; 32],
    /// The digest of the suite's steps (`super::probes::ProbePlan::digest`).
    pub(super) suite: [u8; 32],
    /// The parallel layout the ranks computed the suite under ([`layout`]): two layouts compute
    /// the same rows with their reductions in another order.
    pub(super) layout: String,
}

/// The parallel layout of `parallel`'s computation, which orders its reductions: the role of
/// each worker group and the degrees and distribution of each of its blocks. Where the ranks
/// lie, a group's copies and the data-parallel schedulers repeat one computation and are no part
/// of it, so the groups' statements are kept once each, in order.
pub(super) fn layout(parallel: &ParallelConfig) -> String {
    let groups: BTreeSet<String> = parallel
        .worker_groups
        .iter()
        .map(|group| {
            let blocks: Vec<String> = group
                .blocks
                .iter()
                .map(|(name, block)| {
                    format!(
                        "{name} tp{} pp{} {:?} {:?}",
                        block.tensor_parallel_size,
                        block.pipeline_parallel_size,
                        block.sequence_parallel,
                        block.distribution
                    )
                })
                .collect();
            format!("{:?} [{}]", group.role, blocks.join(", "))
        })
        .collect();

    groups.into_iter().collect::<Vec<_>>().join("; ")
}

impl Identity {
    /// Why a suite of `self` is not compared with the predecessor epoch `predecessor`'s suite of
    /// `theirs`; `None` when both are alike.
    pub(super) fn uncompared(&self, theirs: &Self, predecessor: u64) -> Option<String> {
        if self.checkpoint != theirs.checkpoint {
            return Some(format!(
                "the checkpoint changed from epoch {predecessor}'s {} to {}: the shadow \
                 sandbox compares the probe suites of one checkpoint",
                theirs.checkpoint, self.checkpoint
            ));
        }
        if self.tokens != theirs.tokens {
            return Some(format!(
                "the checkpoint's tokenizer encodes the probe prompts otherwise than epoch \
                 {predecessor}'s did: the probe suites read other tokens"
            ));
        }
        if self.suite != theirs.suite {
            return Some(format!(
                "the probe suite's steps differ from epoch {predecessor}'s (its decode rows or \
                 draft tokens changed): no row of one suite reads the inputs of the other's"
            ));
        }
        None
    }

    /// Why the rows of `self` may differ from the predecessor epoch `predecessor`'s suite of
    /// `theirs` though both compute the same functions on the same inputs: another parallel
    /// layout reduces its partial sums in another order. `None` when both layouts are alike. The
    /// suites are compared and judged under the same bounds either way; the reason goes with the
    /// verdict.
    pub(super) fn reordered(&self, theirs: &Self, predecessor: u64) -> Option<String> {
        (self.layout != theirs.layout).then(|| {
            format!(
                "cross-layout reduction order: epoch {predecessor} computed the probe suite \
                 under {}, the target under {}",
                theirs.layout, self.layout
            )
        })
    }
}

/// The baseline a process publishes: what its suite is of, and its first rank's outputs.
#[derive(Deserialize)]
pub(super) struct Published {
    pub(super) identity: Identity,
    pub(super) outputs: SuiteOutputs,
}

/// [`Published`] as a process encodes it, over the suite it holds.
#[derive(Serialize)]
struct Publishing<'a> {
    identity: &'a Identity,
    outputs: &'a SuiteOutputs,
}

/// The start of the name of every baseline an engine of epoch `epoch` published; the rest is
/// the time of its publication in nanoseconds since the Unix epoch.
fn name_prefix(epoch: u64) -> String {
    format!("{BASELINE_GROUP}/epoch-{epoch}/")
}

/// A process's connection for its baseline, opened at its first publication or read.
pub(super) struct Publisher {
    storage: StorageLaunch,
    /// The process's first rank, which names its scope on the host.
    rank: u32,
    client: Option<Arc<StorageClient>>,
    /// The key of the baseline the process published last, which its scope retains.
    latest: Option<Key>,
}

impl Publisher {
    /// The publisher of the process whose first rank is `rank`, over the Storage Server
    /// `storage` names.
    pub(super) fn new(storage: StorageLaunch, rank: u32) -> Self {
        Self {
            storage,
            rank,
            client: None,
            latest: None,
        }
    }

    /// The connection, opened as the process's baseline scope in its engine's epoch.
    fn client(&mut self) -> Result<Arc<StorageClient>> {
        if let Some(client) = &self.client {
            return Ok(Arc::clone(client));
        }
        let client = StorageClient::connect_rank(
            &self.storage,
            BASELINE_GROUP,
            self.rank,
            crate::process::ranks::SHADOW_ENGINE_ID,
        )
        .context("connecting the shadow sandbox's baseline scope to the Storage Server")?;
        self.client = Some(Arc::clone(&client));
        Ok(client)
    }

    /// Publishes `outputs`, a suite of `identity`, as the epoch's latest baseline on the host,
    /// and releases the one published before it.
    ///
    /// # Errors
    ///
    /// The baseline does not encode, or the server refuses its storage or its put.
    pub(super) fn publish(&mut self, identity: &Identity, outputs: &SuiteOutputs) -> Result<()> {
        let client = self.client()?;
        let bytes = service::msgpack::encode(&Publishing { identity, outputs })
            .context("encoding the baseline")?;
        let length = bytes.len() as u64;
        let key = Key(Sha256::digest(&bytes).into());
        let at = || Location::Host { numa_node: None };

        let (storage, _, descriptor) = client
            .call("creating the baseline's host storage", |c| {
                c.allocate(at(), length, None)
            })?;
        std::fs::File::from(descriptor)
            .write_all_at(&bytes, 0)
            .context("writing the baseline to its host storage")?;
        let published_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let record = TensorRecord {
            key,
            name: format!("{}{published_ns}", name_prefix(self.storage.epoch)),
            storage: 0,
            offset: 0,
            bytes: length,
            dtype: "uint8".into(),
            shape: vec![length],
            strides: vec![1],
            access: Sharing::Shared,
        };
        client.call("publishing the baseline", |c| {
            c.put(vec![storage], vec![record])
        })?;
        // The scope retains this baseline alone from now on.
        client.call("releasing the earlier baseline", |c| {
            c.retain(vec![key], vec![at()])
        })?;
        self.latest = Some(key);
        tracing::info!(
            epoch = self.storage.epoch,
            bytes = length,
            "the shadow sandbox published its baseline on the host"
        );
        Ok(())
    }

    /// The latest baseline an engine of epoch `epoch` published on the host; `None` when it
    /// published none here.
    ///
    /// # Errors
    ///
    /// The server refuses the listing or the read, or the baseline does not decode.
    pub(super) fn read(&mut self, epoch: u64) -> Result<Option<Published>> {
        let client = self.client()?;
        let listing = client.call("listing the host's baselines", |c| c.list())?;
        let prefix = name_prefix(epoch);
        let latest = listing
            .tensors
            .iter()
            .filter(|tensor| matches!(tensor.location, Location::Host { .. }))
            .filter_map(|tensor| {
                let published_ns: u128 = tensor.name.strip_prefix(&prefix)?.parse().ok()?;
                Some((published_ns, tensor.key))
            })
            .max_by_key(|(published_ns, _)| *published_ns);
        let Some((_, key)) = latest else {
            return Ok(None);
        };

        let (got, descriptors) = client.call("reading the predecessor's baseline", |c| {
            c.get(
                vec![key],
                Mode::Read,
                vec![Location::Host { numa_node: None }],
            )
        })?;
        // The baseline was released between the listing and the read: a later one replaced it,
        // which the next read finds.
        let Some(tensor) = got.tensors.first() else {
            bail!("epoch {epoch}'s baseline was released as it was read");
        };
        let descriptor = descriptors
            .into_iter()
            .nth(tensor.storage as usize)
            .context("the baseline's storage came with no descriptor")?;
        let mut bytes = vec![0_u8; tensor.bytes as usize];
        std::fs::File::from(descriptor)
            .read_exact_at(&mut bytes, tensor.offset)
            .context("reading the baseline from its host storage")?;
        // The read retained the predecessor's baseline in this scope as well: the scope keeps
        // its own latest baseline alone again.
        let own: Vec<Key> = self.latest.into_iter().collect();
        client.call("releasing the predecessor's baseline", |c| {
            c.retain(own, vec![Location::Host { numa_node: None }])
        })?;
        let published = service::msgpack::decode(&bytes).context("decoding the baseline")?;
        Ok(Some(published))
    }
}
