//! The start of a rank of a model that computes no token step: a model whose contexts are no
//! attention layer's keys and values (a diffusion pipeline, MiniMax-H3, whose requests are media
//! requests: its prompt's features and conditioning keyed by content, its latents overwritten).
//!
//! Such a rank holds the same owners as a text rank, laid out from the contexts the model
//! declares and nothing else (`crate::memory::pool::layout`):
//!
//! - its arena holds the classes of the model's overwritten contexts alone, a checkpoint after
//!   every position since no appended class sets a block size (`super::memory::block_positions`),
//!   no attention workspace and no step pages; it is sized for its request slots' live states and
//!   no more ([`ModelRunner::media_arena_units`]): a media request maps no snapshot (it computes
//!   its calls again from its first after a preemption), and the rest of a request's memory is
//!   its buffers in the media region;
//! - its runner is a media runner (`crate::runner::media`) computing the calls of the functions
//!   of the blocks that place the rank ([`ModelRunner::media_functions`]), each as a host-mode
//!   bucket of one row, which warm-up captures none of;
//! - its region of the graph pool is the media region: what its profile run measured of one
//!   call's activations beside every slot's buffers ([`ModelRunner::media_region`]), over
//!   requests of the largest extents the deployment admits ([`ModelRunner::media_records`]).

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use evoserve::processor::Video;
use evoserve::request::Media;

use super::model::ModelRunner;
use crate::batch::StepMode;
use crate::memory::context;
use crate::package::processor::{Modules, Processors};
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step::StepConfig;

/// Whether `model` computes token steps: it declares an appended context of attention planes,
/// whose pages its steps write. A model that declares none computes calls of media requests.
pub(crate) fn computes_tokens(model: &crate::package::PackageModel) -> bool {
    context::pages(&model.contexts()).is_some()
}

/// A prompt the profile run's requests state: the request's prompt rows are its capacity's
/// whatever its tokens, so its words change nothing the calls compute over.
const PROFILE_PROMPT: &str = "A profile run of the deployment's largest request.";

impl ModelRunner {
    /// Every function the model's blocks compute, in the order the model declares them, and
    /// those this rank computes the calls of: each function of a model-parallel block that places
    /// the rank, which every rank of the block computes its part of, and each function of a block
    /// of units whose first rank the rank is.
    ///
    /// A batch of a call runs on every rank of the request's group, so every rank serves every
    /// function; a rank that computes none of a call passes it. A block of units deals its calls
    /// to its first rank: it computes a request's units in order there, a splice reading its
    /// predecessor's raster on the same rank.
    ///
    /// # Errors
    ///
    /// A model that is not placed by blocks of its own (a model of no token step names its
    /// functions through its blocks), or a group the blocks' statement refuses.
    pub(crate) fn media_functions(&self) -> Result<(Vec<String>, Vec<String>)> {
        let declared = self.declared.as_ref().with_context(|| {
            "a model of no token step is placed by its blocks, which name its functions, and \
             this one declares none of its own"
                .to_owned()
        })?;
        let group = self
            .worker_group()
            .with_context(|| format!("the deployment states no worker group {}", self.group))?;
        let stated = super::blocks::stated(declared, group)?;
        let position = self.member.position as usize;

        // A request's calls read what earlier calls wrote on the same rank (its prompt's
        // features, its conditioning, its latents): no rank receives a context another rank
        // wrote. Every model-parallel block therefore holds every rank of the group, and a block
        // of units, whose calls read the latents, deals them to one of those ranks.
        let ranks = group.ranks.len();
        for (name, config) in &stated {
            let parallel = declared.iter().any(|block| {
                block.name == *name
                    && matches!(block.partition, evoserve::model::Partition::Mesh(_))
                    && config.distribution.is_none()
            });
            if parallel && config.ranks.len() != ranks {
                bail!(
                    "worker group {} places the block `{name}` of a model of no token step on {} \
                     of its {ranks} ranks: a request's calls read the contexts earlier calls \
                     wrote on their own ranks, and no rank receives a context another wrote, so \
                     each model-parallel block holds every rank of its group",
                    group.id,
                    config.ranks.len()
                );
            }
        }

        let (mut functions, mut computes) = (Vec::new(), Vec::new());
        for block in declared.iter() {
            let computed = stated.get(&block.name).is_some_and(|config| {
                match (&block.partition, config.distribution) {
                    (evoserve::model::Partition::Units, _) | (_, Some(_)) => {
                        config.ranks.first() == Some(&position)
                    }
                    (evoserve::model::Partition::Mesh(_), None) => config.ranks.contains(&position),
                }
            });
            for function in &block.functions {
                if !functions.contains(function) {
                    functions.push(function.clone());
                }
                if computed && !computes.contains(function) {
                    computes.push(function.clone());
                }
            }
        }
        Ok((functions, computes))
    }

    /// The config of the runner of a rank of a model of no token step: a host-mode bucket of
    /// one row for each of its functions ([`Self::media_functions`]), its slots, and blocks of
    /// one position.
    ///
    /// # Errors
    ///
    /// As [`Self::media_functions`].
    pub(crate) fn media_config(&self) -> Result<StepConfig> {
        let (functions, _) = self.media_functions()?;
        let buckets = Buckets::new(
            functions
                .iter()
                .map(|function| Bucket::step(function.clone(), StepMode::HOST, 1, 0)),
        );
        Ok(StepConfig {
            functions,
            buckets,
            slots: self.slots(),
            page_size: 1,
            max_kv_len: self.engine_config().model.max_model_len,
            candidates: 0,
            scratch_pages: 0,
        })
    }

    /// The model's request processors and the modules that register them: what lowers the
    /// profile run's requests and muxes a request's video.
    pub(crate) fn processors(&self) -> (Arc<Processors>, Modules) {
        let config = self.engine_config();
        (
            Arc::new(Processors::new(self.checkpoint())),
            Modules::of(&config.builtins, config.package.as_ref()),
        )
    }

    /// The records of the requests of the largest extents the deployment admits, one at each
    /// size it serves: its longest video, lowered by the model's processor, in its largest
    /// prompt capacity. What the profile run computes the rank's calls over.
    ///
    /// # Errors
    ///
    /// A deployment that states no size, or a request its processor refuses.
    pub(crate) fn media_records(
        &self,
        processors: &Processors,
        modules: &Modules,
    ) -> Result<Vec<Arc<Media>>> {
        let config = self.engine_config();
        let served = crate::process::video::served(&config.video, config.model.max_model_len)
            .map_err(|error| anyhow::anyhow!("reading the deployment's video sizes: {error}"))?;
        if served.sizes.is_empty() {
            bail!("the deployment serves no video size (`video_config.sizes`)");
        }
        let widest = served.text_capacities.iter().copied().max().unwrap_or(0);

        served
            .sizes
            .iter()
            .map(|&size| {
                let video = Video {
                    prompt: PROFILE_PROMPT.to_owned(),
                    size: Some(size),
                    seconds: served.max_seconds,
                    ..Video::default()
                };
                let mut media = processors
                    .process(modules, &video, &served)
                    .map_err(|error| anyhow::anyhow!("the model's processor: {error}"))?
                    .map_err(|refusal| {
                        anyhow::anyhow!(
                            "the model's processor refuses the deployment's largest {}x{} \
                             request: {}",
                            size.0,
                            size.1,
                            refusal.message
                        )
                    })?;
                media.capacity.text_rows = media.capacity.text_rows.max(widest);
                Ok(Arc::new(media))
            })
            .collect()
    }

    /// The bytes of the media region of a rank whose profile run measured `(peak, buffers)`
    /// ([`crate::runner::media::MediaRunner::profile`]): one call's peak with one request's
    /// buffers held, and every other slot's buffers beside it.
    pub(crate) fn media_region(&self, (peak, buffers): (u64, u64)) -> u64 {
        let others = u64::from(self.slots().saturating_sub(1));
        peak.saturating_add(others.saturating_mul(buffers))
    }
}
