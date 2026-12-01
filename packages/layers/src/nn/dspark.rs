//! DSpark drafters: a block drafter over a target's hidden states whose drafts a Markov head
//! chains depth by depth.
//!
//! A DSpark drafter runs inside its target's forward, after the target chose (or, in a
//! verification, committed) its tokens, and proposes the drafts the request's next step verifies
//! (`evoserve::model::Proposal`). It drafts one block a row of the step: the anchor (the token the
//! step committed last) and `width − 1` mask tokens, at the positions after the row's last
//! standing one. Its decoder layers turn the block into one hidden state a depth, which the
//! target's head projects to each depth's **base logits**; the Markov head ([`Markov`]) then
//! corrects them depth by depth with the token drafted at the depth before:
//!
//! ```text
//! bias(prev)  = head · embed[prev]                 rank r: embed [vocabulary, r], head [vocabulary, r]
//! corrected_d = step(step(base_d) + step(bias(draft_{d−1})))         draft_{−1} = the anchor
//! draft_d     = argmax corrected_d                                   the greedy chain
//!             ~ softmax(corrected_d / T)                             the sampled chain
//! ```
//!
//! `step` rounds to the chain's step type (`Markov::stepped`): none for an FP32 chain, BF16 for
//! a chain whose reference adds the BF16 base logits of a BF16 head and a BF16 bias in BF16
//! (SGLang's `VanillaMarkov`, its step logits in the promoted type of the two). The greedy chain
//! reduces each depth's argmax over the ranks' vocabulary shards, 8 bytes a row. The sampled
//! chain draws each depth's draft at the request's temperature with the request's draft draw of
//! that position (`Batch::draws`). Where the deployment's verifications read the drafts'
//! distributions it gathers each depth's whole corrected logits, draws from them and states the
//! distribution it drew from (`Proposal::drawn_from`); where none reads them it draws on each
//! rank's shard by the Gumbel-max rule and reduces the shards' best keys as the greedy chain's
//! argmax, 8 bytes a row, from the same law and without gathering logits ([`Markov::draw`]).
//!
//! [`Drafter`] is the block drafter of SGLang's `DSparkDraftModel` (a Qwen3 decoder,
//! `model_type = "qwen3"`), released as a checkpoint of its own and composed as the model's
//! drafter component: it projects the target's hidden states at its `target_layer_ids` through
//! `fc` and `hidden_norm` into one context entry a position, whose keys and values each of its
//! layers keeps in the model's draft cache ([`Drafter::context`]), and attends them from the
//! block, causally over a sliding window as its `sliding_attention` layers state.
//! DeepSeek-V4.1's drafter, its own package's code, chains its drafts with the same [`Markov`]
//! head.

use std::ops::Range;

use evoserve::checkpoint::Selection;
use evoserve::model::Proposal;
use evoserve::progress::Drafting;
use serde::Deserialize;

use super::layers::{
    AR_ADD_RMS_NORM_STAGING, Attention, Embedding, Head, Heads, Linear, Mlp, Partial, Placement,
    RmsNorm, Rotary, attention_context, kv_split, symmetric_staging_or_temp,
};
use crate::ops::{
    AllReduceArgmax, AllReduceArgmaxArgs, BlockSlots, BlockSlotsArgs, DraftBlock, DraftBlockArgs,
    KEYS, LocalArgmax, LocalArgmaxArgs, MarkovArgmax, MarkovArgmaxArgs, MarkovChain,
    MarkovChainArgs, MarkovCorrect, MarkovCorrectArgs, MarkovSample, MarkovSampleArgs,
    MarkovShardDraw, MarkovShardDrawArgs, ReduceArgmax, ReduceArgmaxArgs, RopeKvWrite,
    RopeKvWriteArgs, TensorExt, VocabUnpad, VocabUnpadArgs, concat,
};
use crate::prelude::*;
use crate::quantization::Quantization;

/// The Markov head of a DSpark drafter: `bias(prev) = head · embed[prev]` over the vocabulary, of
/// rank `r`, the embedding whole on every rank and the head split by vocabulary rows as the
/// target's head is (`Head::vocab_parallel`), so each rank corrects its own shard of the base
/// logits. The chain's step type ([`Markov::stepped`]) states how each depth's corrected logits
/// round.
pub struct Markov {
    /// `[vocabulary, r]` BF16: the previous token's latent.
    embed: Tensor,
    /// `[columns, r]` BF16: this rank's rows of the head, the tokens of its shard.
    head: Tensor,
    /// The type a depth's corrected logits are rounded to: F32 (none) or BF16.
    step: DType,
    vocabulary: usize,
    /// The token ids of this rank's shard.
    shard: Range<usize>,
    /// The ranks the vocabulary is split over.
    ranks: usize,
}

impl Markov {
    /// The Markov head of rank `rank` over `vocabulary` tokens: its embedding at `embed` and its
    /// head at `head` (each a module of a `weight`, `[vocabulary, rank]`), the head's rows split
    /// over the tensor axis by `split` as the target's head is (every rank `⌈vocabulary /
    /// ranks⌉` of them). An FP32 chain until [`Markov::stepped`] states another step type.
    ///
    /// # Errors
    ///
    /// A split that leaves a rank a shorter shard than the others, and any failure to read the
    /// weights.
    pub fn new(
        (embed, head): (Weights<'_>, Weights<'_>),
        (vocabulary, rank): (usize, usize),
        split: Split,
    ) -> Result<Self> {
        let ranks = split.parts.max(1) as usize;
        let shard = split.range(vocabulary);
        if ranks > 1 && shard.len() != vocabulary.div_ceil(ranks) {
            return Err(Error::new(format!(
                "a Markov head of {vocabulary} rows over {ranks} ranks leaves rank {} a shorter \
                 shard",
                split.index
            )));
        }
        let parallel = match ranks {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };

        Ok(Self {
            embed: embed
                .at("weight")
                .tensor(&[vocabulary, rank], Parallel::None)?,
            head: head.at("weight").tensor(&[vocabulary, rank], parallel)?,
            step: DType::F32,
            vocabulary,
            shard,
            ranks,
        })
    }

    /// The token ids of this rank's shard: the base logits' columns it corrects, which are the
    /// target head's shard of the same split.
    pub fn shard(&self) -> Range<usize> {
        self.shard.clone()
    }

    /// This head rounding each depth's corrected logits to `step` (F32 or BF16) as its
    /// reference adds its base logits and its bias in that type.
    #[must_use]
    pub fn stepped(mut self, step: DType) -> Self {
        self.step = step;
        self
    }

    /// The greedy chain over `depths` depths: each depth's draft the largest corrected logit, the
    /// lowest token among equals, `[rows]` U32 a depth.
    ///
    /// `base` is this rank's base logits, `[rows · depths, stride]` F32, row `r`'s depth `d` at
    /// row `r · depths + d`; `anchors` the `[rows]` U32 tokens each row's chain follows.
    /// `reduce` takes each depth's `[rows, 2]` I32 pairs of this rank's largest value bits and
    /// its token id (`LocalArgmax`'s) to the `[rows]` U32 tokens of the largest over every
    /// rank: a reduction over the tensor axis ([`reduce_best`], or a model's own transport of the
    /// same pairs).
    ///
    /// # Errors
    ///
    /// Any failure of the chain's operators or of `reduce`.
    pub fn greedy(
        &self,
        base: &Tensor,
        anchors: &Tensor,
        depths: usize,
        reduce: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let rows = anchors.len();
        let mut drafts: Vec<Tensor> = Vec::with_capacity(depths);
        for depth in 0..depths {
            let prev = match depth {
                0 => anchors,
                _ => &drafts[depth - 1],
            };
            let mut best = Tensor::temporary(&[rows, 2], DType::I32);
            match self.step {
                // Both FP32 and BF16 steps fuse the bias product and local argmax in one pass.
                DType::F32 | DType::Bf16 => call::<MarkovArgmax>(MarkovArgmaxArgs {
                    embed: &self.embed,
                    prev,
                    head: &self.head,
                    base,
                    best: &mut best,
                    columns: self.shard.len(),
                    first: self.shard.start,
                    depth,
                    depths,
                    rounded: usize::from(self.step == DType::Bf16),
                })?,
                _ => {
                    let corrected = self.correct(base, prev, depth, depths)?;
                    call::<LocalArgmax>(LocalArgmaxArgs {
                        local_logits: &corrected,
                        out_best: &mut best,
                        valid_cols: self.shard.len(),
                        rank_base: self.shard.start,
                    })?;
                }
            }
            drafts.push(reduce(&best)?);
        }
        Ok(drafts)
    }

    /// The greedy chain over `depths` depths reduced over the tensor axis, as [`Markov::greedy`]
    /// with [`reduce_best`] computes it, in one operator: `[rows, depths]` U32, row `r`'s draft
    /// at depth `d` at `[r, d]`. On Blackwell NVSwitch it is one kernel a rank for every depth
    /// and every reduction (`MarkovChain`).
    ///
    /// `base` and `anchors` are [`Markov::greedy`]'s.
    ///
    /// # Errors
    ///
    /// Any failure of the chain's operator.
    pub fn chain(&self, base: &Tensor, anchors: &Tensor, depths: usize) -> Result<Tensor> {
        let mut drafts = Tensor::temporary(&[anchors.len(), depths], DType::U32);
        call::<MarkovChain>(MarkovChainArgs {
            axis: Axis::Tensor.code() as usize,
            embed: &self.embed,
            anchors,
            head: &self.head,
            base,
            drafts: &mut drafts,
            columns: self.shard.len(),
            first: self.shard.start,
            depths,
            ranks: self.ranks,
            rounded: usize::from(self.step == DType::Bf16),
        })?;
        Ok(drafts)
    }

    /// The sampled chain over the depths of `uniforms`: each depth's draft drawn from the
    /// softmax of its whole corrected logits at each row's temperature, `[rows]` U32 a depth.
    ///
    /// `base` and `anchors` are [`Markov::greedy`]'s. `temperatures` is `[rows]` F32, zero for a
    /// row that takes its largest logit; `uniforms` `[depths, rows]` F32 holds each depth's draw
    /// of each row in `[0, 1)`. With `distributions`, `[rows, depths, vocabulary]` F32, row `r`'s
    /// depth `d` receives the distribution draft `d` of row `r` was drawn from (one-hot at a
    /// temperature of zero), and the draw reads it as written.
    ///
    /// # Errors
    ///
    /// Distributions of another shape, and any failure of the chain's operators.
    pub fn sample(
        &self,
        base: &Tensor,
        anchors: &Tensor,
        (temperatures, uniforms): (&Tensor, &Tensor),
        distributions: Option<&mut Tensor>,
    ) -> Result<Vec<Tensor>> {
        let rows = anchors.len();
        let depths = uniforms.shape().first().copied().unwrap_or(0);
        if let Some(kept) = distributions.as_deref()
            && kept.shape() != [rows, depths, self.vocabulary]
        {
            return Err(Error::new(format!(
                "the distributions of {rows} rows of {depths} drafts over {} tokens are \
                 [rows, drafts, vocabulary], not {:?}",
                self.vocabulary,
                kept.shape()
            )));
        }

        let mut drafts: Vec<Tensor> = Vec::with_capacity(depths);
        for depth in 0..depths {
            let prev = match depth {
                0 => anchors,
                _ => &drafts[depth - 1],
            };
            let corrected = self.correct(base, prev, depth, depths)?;
            let whole = self.gather(&corrected)?;
            drop(corrected);

            // Each rank draws the same draft: the same whole logits, temperature and draw. The
            // depth's distributions are a view of rows `depths · vocabulary` apart.
            let mut tokens = Tensor::temporary(&[rows], DType::U32);
            let uniform = uniforms.narrow(0, depth, 1)?.reshape(&[rows])?;
            let (mut written, keeps) = match distributions.as_deref() {
                Some(kept) => (
                    kept.reshape(&[rows, depths * self.vocabulary])?.narrow(
                        1,
                        depth * self.vocabulary,
                        self.vocabulary,
                    )?,
                    1,
                ),
                None => (Tensor::temporary(&[1], DType::F32), 0),
            };
            call::<MarkovSample>(MarkovSampleArgs {
                logits: &whole,
                temperatures,
                uniforms: &uniform,
                distributions: &mut written,
                tokens: &mut tokens,
                keeps,
            })?;
            drafts.push(tokens);
        }
        Ok(drafts)
    }

    /// The sampled chain over the depths of `uniforms` where no verification reads the drafts'
    /// distributions: each depth's draft drawn on this rank's shard by the Gumbel-max rule
    /// (`MarkovShardDraw`, a draw from the softmax of the whole corrected logits at each row's
    /// temperature, the largest logit at zero) and reduced over the ranks by `reduce`, as
    /// [`Markov::greedy`]'s pairs are, `[rows]` U32 a depth.
    ///
    /// `base`, `anchors` and `reduce` are [`Markov::greedy`]'s; `temperatures` and `uniforms`
    /// [`Markov::sample`]'s. A draft is a function of its row's uniform, the same on every rank,
    /// and follows the law [`Markov::sample`] draws from, by another rule: the drafts of a row at
    /// a temperature above zero are not [`Markov::sample`]'s drafts of the same uniforms.
    ///
    /// # Errors
    ///
    /// Any failure of the chain's operators or of `reduce`.
    pub fn draw(
        &self,
        base: &Tensor,
        anchors: &Tensor,
        (temperatures, uniforms): (&Tensor, &Tensor),
        reduce: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let rows = anchors.len();
        let depths = uniforms.shape().first().copied().unwrap_or(0);
        let mut drafts: Vec<Tensor> = Vec::with_capacity(depths);
        for depth in 0..depths {
            let prev = match depth {
                0 => anchors,
                _ => &drafts[depth - 1],
            };
            let corrected = self.correct(base, prev, depth, depths)?;
            let uniform = uniforms.narrow(0, depth, 1)?.reshape(&[rows])?;
            let mut best = Tensor::temporary(&[rows, 2], DType::I32);
            call::<MarkovShardDraw>(MarkovShardDrawArgs {
                logits: &corrected,
                temperatures,
                uniforms: &uniform,
                best: &mut best,
                columns: self.shard.len(),
                first: self.shard.start,
            })?;
            drop(corrected);
            drafts.push(reduce(&best)?);
        }
        Ok(drafts)
    }

    /// One depth's corrected logits on this rank's shard, `[rows, stride]` F32, `-inf` past the
    /// shard's held columns.
    fn correct(&self, base: &Tensor, prev: &Tensor, depth: usize, depths: usize) -> Result<Tensor> {
        let mut corrected = Tensor::temporary(&[prev.len(), base.width()], DType::F32);
        call::<MarkovCorrect>(MarkovCorrectArgs {
            embed: &self.embed,
            prev,
            head: &self.head,
            base,
            out: &mut corrected,
            columns: self.shard.len(),
            depth,
            depths,
            rounded: usize::from(self.step == DType::Bf16),
        })?;
        Ok(corrected)
    }

    /// The whole `[rows, vocabulary]` F32 logits of every rank's `local` shard.
    fn gather(&self, local: &Tensor) -> Result<Tensor> {
        let rows = local.len();
        let gathered;
        let shards = match self.ranks {
            1 => local,
            ranks => {
                let mut shards = Tensor::temporary(&[rows, local.width() * ranks], local.dtype());
                collective::all_gather(Axis::Tensor, local, &mut shards)?;
                gathered = shards;
                &gathered
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);
        call::<VocabUnpad>(VocabUnpadArgs {
            projected: shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;
        Ok(logits)
    }
}

/// The `[rows]` U32 tokens of the largest value over every rank of the tensor axis from each
/// rank's `[rows, 2]` I32 pairs of its largest value's bits and token id (`LocalArgmax`'s), the
/// lowest token among equals: one gather of 8 bytes a row and rank, then one reduction.
///
/// # Errors
///
/// Any failure of the gather or the reduction.
pub fn reduce_best(best: &Tensor, ranks: usize, vocabulary: usize) -> Result<Tensor> {
    let rows = best.len();
    let mut tokens = Tensor::temporary(&[rows], DType::U32);
    if ranks <= 1 {
        call::<ReduceArgmax>(ReduceArgmaxArgs {
            all_best: best,
            out_tok: &mut tokens,
            ranks: 1,
            vocab: vocabulary,
        })?;
    } else {
        call::<AllReduceArgmax>(AllReduceArgmaxArgs {
            axis: Axis::Tensor.code() as usize,
            local_logits: best,
            out_tok: &mut tokens,
            valid_cols: 2,
            rank_base: 0,
            vocab: vocabulary,
            ranks,
        })?;
    }
    Ok(tokens)
}

/// What a DSpark block drafter's `config.json` states (SGLang's `DSparkDraftModel` of
/// `model_type = "qwen3"`, its `dflash_config`), normalized once where the model package reads
/// the drafter's checkpoint.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    /// The tokens a block holds: its anchor and the mask tokens after it.
    pub block_size: usize,
    /// Each layer's attention: `"sliding_attention"`, causal over the last `sliding_window`
    /// keys (vLLM's and SGLang's reading of a layer type that states no `is_causal`).
    pub layer_types: Vec<String>,
    /// The keys a sliding-window layer's query sees, its own included.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default = "silu")]
    pub hidden_act: String,
    /// Whether the block's anchor row samples the first draft (SGLang's default) rather than a
    /// row before it.
    #[serde(default = "yes")]
    pub sample_from_anchor: bool,
    pub dflash_config: Dflash,
}

/// The drafter's own fields of [`Config`] (`dflash_config`).
#[derive(Clone, Debug, Deserialize)]
pub struct Dflash {
    /// The token the block's positions after its anchor hold.
    pub mask_token_id: u32,
    /// The target layers whose hidden states the drafter projects, in the order `fc` reads them.
    pub target_layer_ids: Vec<usize>,
    /// The Markov head's rank.
    pub markov_rank: usize,
    /// The Markov head: `"vanilla"`, the bias of the previous token's embedding alone.
    #[serde(default = "vanilla")]
    pub markov_head_type: String,
}

fn silu() -> String {
    "silu".to_owned()
}

fn yes() -> bool {
    true
}

fn vanilla() -> String {
    "vanilla".to_owned()
}

/// The layer type of a causal sliding-window drafter layer.
const SLIDING: &str = "sliding_attention";

impl Config {
    /// The drafter's configuration from its `config.json`, refused where the drafter computes
    /// something [`Drafter`] does not: another activation or Markov head, a block drafted
    /// before its anchor's row, a layer other than a causal sliding-window one.
    ///
    /// # Errors
    ///
    /// A malformed file, or a message naming the field it refuses.
    pub fn read(json: &[u8]) -> Result<Self> {
        let config: Self = serde_json::from_slice(json)
            .map_err(|error| Error::new(format!("the drafter's config.json: {error}")))?;
        let refusal = if config.hidden_act != "silu" {
            Some(format!("hidden_act `{}`", config.hidden_act))
        } else if config.dflash_config.markov_head_type != "vanilla" {
            Some(format!(
                "markov_head_type `{}`",
                config.dflash_config.markov_head_type
            ))
        } else if !config.sample_from_anchor {
            Some("sample_from_anchor = false".to_owned())
        } else if config.layer_types.len() != config.num_hidden_layers
            || config.layer_types.iter().any(|kind| kind != SLIDING)
            || config.sliding_window.is_none()
        {
            Some(format!(
                "layer_types {:?} over {} layers (sliding window {:?}): each layer a causal \
                 sliding-window one",
                config.layer_types, config.num_hidden_layers, config.sliding_window
            ))
        } else if config.dflash_config.target_layer_ids.is_empty() || config.block_size == 0 {
            Some("a drafter of no target layer or an empty block".to_owned())
        } else {
            None
        };
        match refusal {
            Some(field) => Err(Error::new(format!(
                "a DSpark drafter of {field} is not computed"
            ))),
            None => Ok(config),
        }
    }

    /// The keys a layer's query sees, its own included.
    pub fn window(&self) -> usize {
        self.sliding_window.unwrap_or(0)
    }
}

/// One decoder layer of the drafter: a Qwen3 layer, pre-norm attention and a SiLU-gated MLP over
/// a BF16 residual stream.
struct DraftLayer {
    input_norm: RmsNorm,
    attention: Attention,
    post_norm: RmsNorm,
    mlp: Mlp,
}

/// The step a DSpark drafter proposes after: the target's inputs and choices of a prompt chunk
/// or a verification, as `Batch` lends them and the target's forward computed them.
pub struct Step<'a> {
    /// `[tokens, layers · hidden]` BF16: the target's hidden states after each of the drafter's
    /// target layers ([`Drafter::targets`]), concatenated in that order.
    pub captured: &'a Tensor,
    /// `[tokens]` I32: each token's position (`Batch::positions`).
    pub positions: &'a Tensor,
    /// `[rows + 1]` U32: where each row's tokens begin (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// The step's logits rows (`Batch::logits`).
    pub logits: &'a Tensor,
    /// `[tokens]` U32: the prompt token after each staged token (`Batch::following`).
    pub following: &'a Tensor,
    /// In a verification the token committed after each position, `[tokens]` U32 (`Accept`'s
    /// `committed`); in a forward the token chosen at each logits row, `[logits]` U32.
    pub chosen: &'a Tensor,
    /// `[tokens]` U32: a verification's commit flags; `None` in a forward.
    pub commit: Option<&'a Tensor>,
    /// `[logits, columns]` F32: the rows' sampling parameters (`Batch::sampling`), no columns
    /// in a step that takes every row's largest logit.
    pub parameters: &'a Tensor,
    /// `[2 + drafts, tokens]` F32: the step's draws, the draft draws among them (`Batch::draws`).
    pub draws: &'a Tensor,
}

/// The target's computations a DSpark drafter shares: its token embedding, which embeds the
/// block, and its head, which projects the block's hidden states to the base logits.
pub struct Target<'a> {
    pub embedding: &'a Embedding,
    pub head: &'a Head,
}

/// A DSpark block drafter over a target's hidden states (SGLang's `DSparkDraftModel`): `fc` and
/// `hidden_norm` project the target's states at its target layers into one context entry a
/// position, its Qwen3 layers attend them and the block causally over a sliding window, and its
/// Markov head chains the block's drafts (module documentation).
pub struct Drafter {
    /// The projection of the target's states, its output features split over the tensor axis
    /// as a column-parallel projection's ([`Drafter::project`]).
    fc: Linear,
    /// The ranks `fc`'s output features are split over.
    fc_ranks: usize,
    hidden_norm: RmsNorm,
    /// Stacked `[layers * 2 * local_kv_width, hidden]` projection (`[K_0, V_0, ...]`) and
    /// `[layers, head_dim]` key RMSNorm gains so context-entry KV writes across all draft layers
    /// run in one GEMM and one multi-layer PDL kernel.
    context_kv: Option<Linear>,
    context_k_weights: Option<Tensor>,
    layers: Vec<DraftLayer>,
    norm: RmsNorm,
    markov: Markov,
    rotary: Rotary,
    /// The target layers whose hidden states `fc` reads, in its order.
    targets: Vec<usize>,
    /// The token after the anchor at every other position of a block.
    mask: u32,
    /// The drafts a block proposes: its tokens.
    drafts: usize,
    /// How the drafts are chosen: the chain's argmax, or a draw.
    drafting: Drafting,
    /// Whether the proposal states the distributions its drafts were drawn from, which the
    /// deployment's verifications read (`Acceptance::keeps_distributions`).
    keeps: bool,
}

impl Drafter {
    /// The draft cache of a drafter of `config` on a rank of the tensor split `split`, proposing
    /// `drafts` drafts a step: each layer's keys and values of the rank's key/value heads in
    /// `dtype`, one
    /// entry a position, the block written up to `drafts` positions past what a step commits
    /// (`Context::ahead`). A model whose deployment composes the drafter declares it whatever the
    /// drafts, zero among them, so the cache's layout is the same for every count and a kernel
    /// generation that starts drafting finds it laid out.
    pub fn context(config: &Config, split: Split, dtype: DType, drafts: usize) -> Context {
        let heads = Slice::of(split, config.num_key_value_heads);
        attention_context(config.num_hidden_layers, heads, config.head_dim, dtype)
            .ahead(drafts)
            .draft()
    }

    /// Opens the drafter of `config` at `weights` (the drafter component's root), proposing
    /// `drafts` drafts a step over a target of `vocabulary` tokens, as `drafting` chooses them;
    /// `keeps` states whether its proposals state their drafts' distributions
    /// (`Acceptance::keeps_distributions`). Its attention, MLP and Markov head are split over
    /// the tensor axis as the target's are.
    ///
    /// # Errors
    ///
    /// More drafts than a block holds, a vocabulary other than the target's, a split that does
    /// not divide the drafter's heads, and any failure to read the weights.
    pub fn open(
        config: &Config,
        weights: &Weights<'_>,
        mesh: &DeviceMesh,
        (vocabulary, drafts): (usize, usize),
        (drafting, keeps): (Drafting, bool),
    ) -> Result<Self> {
        if drafts == 0 || drafts > config.block_size || config.vocab_size != vocabulary {
            return Err(Error::new(format!(
                "a DSpark drafter of blocks of {} over {} tokens proposes 1 to {} drafts over the \
                 target's {vocabulary}, not {drafts}",
                config.block_size, config.vocab_size, config.block_size
            )));
        }
        let hidden = config.hidden_size;
        let eps = config.rms_norm_eps;
        let parallel = match mesh.tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(mesh.tensor),
        };
        let heads = Heads {
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            max_kv_len: config.max_position_embeddings,
        };
        let layers = (0..config.num_hidden_layers)
            .map(|index| {
                let layer = weights.at("layers").at(index);
                Ok(DraftLayer {
                    input_norm: RmsNorm::new(layer.at("input_layernorm"), hidden, eps)?,
                    attention: Attention::new(
                        layer.at("self_attn"),
                        &Quantization::DENSE,
                        hidden,
                        heads,
                        parallel,
                        eps,
                    )?
                    .window(config.window()),
                    post_norm: RmsNorm::new(layer.at("post_attention_layernorm"), hidden, eps)?,
                    mlp: Mlp::new(
                        layer.at("mlp"),
                        &Quantization::DENSE,
                        hidden,
                        config.intermediate_size,
                        parallel,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (context_kv, context_k_weights) = if config.num_hidden_layers > 1 {
            let kv = kv_split(mesh.tensor, heads.heads, heads.kv_heads)?;
            let kv_width = heads.kv_heads * heads.head_dim;
            let kv_rows = [kv.range(kv_width)];
            let mut kv_modules: Vec<(Weights<'_>, &[Range<usize>])> =
                Vec::with_capacity(config.num_hidden_layers * 2);
            let whole: Selection<'_> = &[];
            let mut k_norm_parts: Vec<(Weights<'_>, Selection<'_>)> =
                Vec::with_capacity(config.num_hidden_layers);
            for index in 0..config.num_hidden_layers {
                let attn = weights.at("layers").at(index).at("self_attn");
                kv_modules.push((attn.at("k_proj"), &kv_rows[..]));
                kv_modules.push((attn.at("v_proj"), &kv_rows[..]));
                k_norm_parts.push((attn.at("k_norm").at("weight"), whole));
            }
            let stacked_kv = Linear::concat(&Quantization::DENSE, hidden, &kv_modules)?;
            let stacked_k_norm =
                Weights::concat(&[config.num_hidden_layers * heads.head_dim], &k_norm_parts)?
                    .reshape(&[config.num_hidden_layers, heads.head_dim])?;
            (Some(stacked_kv), Some(stacked_k_norm))
        } else {
            (None, None)
        };
        let targets = &config.dflash_config.target_layer_ids;
        let markov = weights.at("markov_head");

        Ok(Self {
            // Each rank projects its block of the output features over every input feature, so
            // each feature is one rank's whole sum; the ranks' blocks are gathered after.
            fc: Linear::new(
                weights.at("fc"),
                &Quantization::DENSE,
                targets.len() * hidden,
                hidden,
                parallel,
            )?,
            fc_ranks: mesh.tensor.parts.max(1) as usize,
            hidden_norm: RmsNorm::new(weights.at("hidden_norm"), hidden, eps)?,
            context_kv,
            context_k_weights,
            layers,
            norm: RmsNorm::new(weights.at("norm"), hidden, eps)?,
            // SGLang adds a BF16 bias to the BF16 base logits of a BF16 head and keeps their sum
            // in BF16, the promoted type of the two.
            markov: Markov::new(
                (markov.at("markov_w1"), markov.at("markov_w2")),
                (vocabulary, config.dflash_config.markov_rank),
                mesh.tensor,
            )?
            .stepped(DType::Bf16),
            rotary: Rotary::new(config.rope_theta, config.head_dim)?,
            targets: targets.clone(),
            mask: config.dflash_config.mask_token_id,
            drafts,
            drafting,
            keeps,
        })
    }

    /// The target layers whose hidden states the drafter reads, in the order [`Step::captured`]
    /// concatenates them: the state after each layer.
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }

    /// The drafts a block proposes.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// The drafts of the rows of `step` ([`Step`]), as the target's forward hands them over
    /// (module documentation): writes each position's context entry into the draft cache
    /// `context`, drafts one block a row past the row's last standing position, and returns the
    /// `[rows, drafts]` proposal, with the distributions its drafts were drawn from when the
    /// deployment's verifications read them.
    ///
    /// # Errors
    ///
    /// A sampled chain given fewer draft draws than drafts, and any failure of the drafter's
    /// operators.
    pub fn propose(
        &self,
        step: &Step<'_>,
        target: &Target<'_>,
        context: &mut Context,
    ) -> Result<Proposal> {
        let rows = step.offsets.len().saturating_sub(1);
        let width = self.drafts;
        let vocabulary = target.head.vocabulary();
        let sampled = self.drafting == Drafting::Sampled;
        // A sampled chain reads a draft draw a depth after each token's two; a greedy one reads
        // none of the step's draws.
        let draft_draws = match sampled {
            true => step
                .draws
                .shape()
                .first()
                .map_or(0, |held| held.saturating_sub(2)),
            false => 0,
        };
        if sampled && draft_draws < width {
            return Err(Error::new(format!(
                "a sampled chain of {width} drafts from {draft_draws} draft draws a token"
            )));
        }

        // 1. Each position's context entry: the projection of the target's states, gathered
        //    across the tensor axis and RMS-normalized in one fused NVSwitch kernel, then written
        //    as every layer's keys and values at the position's own slot.
        let entries = self.project_and_norm(step.captured)?;
        let (cos, sin) = self.rotary.forward(step.positions)?;
        if let (Some(context_kv), Some(context_k_weights), Some(first)) = (
            &self.context_kv,
            &self.context_k_weights,
            self.layers.first(),
        ) {
            let entry_tokens = entries.len();
            let kv_heads = first.attention.kv_heads();
            let head_dim = first.attention.head_dim();
            let kv = context_kv.forward(&entries)?.reshape(&[
                entry_tokens,
                self.layers.len() * 2 * kv_heads,
                head_dim,
            ])?;
            let (past, present) = context.split();
            call::<RopeKvWrite>(RopeKvWriteArgs {
                kv: &kv,
                key_weights: context_k_weights,
                cos: &cos,
                sin: &sin,
                eps: first.attention.key_norm_eps(),
                centred: first.attention.key_norm_is_centred(),
                interleaved: first.attention.rotation_is_pairs(),
                past,
                present,
                first_layer: 0,
                layers: self.layers.len(),
                kv_heads,
            })?;
        } else {
            for (index, layer) in self.layers.iter().enumerate() {
                layer
                    .attention
                    .write(&entries, Some((&cos, &sin)), context, index)?;
            }
        }
        drop((entries, cos, sin));

        // 2. The block of each row, its coordinates, temperature and draft draws.
        let mut anchors = Tensor::temporary(&[rows], DType::U32);
        let mut ids = Tensor::temporary(&[rows, width], DType::U32);
        let mut positions = Tensor::temporary(&[rows, width], DType::I32);
        let mut lengths = Tensor::temporary(&[rows], DType::U32);
        let mut offsets = Tensor::temporary(&[rows + 1], DType::U32);
        let mut queries = Tensor::temporary(&[rows], DType::U32);
        let mut temperatures = Tensor::temporary(&[rows], DType::F32);
        // A greedy chain reads no draws: one unwritten row stands for its uniforms.
        let mut uniforms = Tensor::temporary(&[if sampled { width } else { 1 }, rows], DType::F32);
        let mut parents = Tensor::temporary(&[rows, width], DType::I32);
        call::<DraftBlock>(DraftBlockArgs {
            positions: step.positions,
            offsets: step.offsets,
            logits: step.logits,
            chosen: step.chosen,
            commit: step.commit.unwrap_or(&Tensor::unbound()),
            following: step.following,
            parameters: step.parameters,
            draws: step.draws,
            anchors: &mut anchors,
            ids: &mut ids,
            block_positions: &mut positions,
            lengths: &mut lengths,
            block_offsets: &mut offsets,
            queries: &mut queries,
            temperatures: &mut temperatures,
            uniforms: &mut uniforms,
            parents: &mut parents,
            mask: self.mask as usize,
            vocabulary,
        })?;

        // 3. The block through the drafter's layers: causal attention over the draft cache, each
        //    row's block its `width` strided queries past the row's standing positions.
        let tokens = rows * width;
        let mut residual = target
            .embedding
            .forward_as(&ids.reshape(&[tokens])?, DType::Bf16)?;
        drop(ids);
        let block_positions = positions.reshape(&[tokens])?;
        let (cos, sin) = self.rotary.forward(&block_positions)?;

        let mut hidden: Option<Partial> = None;
        let slots = self.slots(context, 0, &positions, &queries)?;
        let placement = Placement {
            lengths: &lengths,
            offsets: &offsets,
            queries: &queries,
            slots: &slots,
            span: width,
        };
        for (index, layer) in self.layers.iter().enumerate() {
            let normalized = match hidden.take() {
                None => layer.input_norm.forward(&residual)?,
                Some(fed) => layer.input_norm.add(fed, &mut residual)?,
            };
            let attended = match layer.attention.over() {
                Some(axis) => {
                    let mut buf = symmetric_staging_or_temp(
                        axis,
                        AR_ADD_RMS_NORM_STAGING,
                        tokens,
                        normalized.width(),
                        normalized.dtype(),
                    )?;
                    let over = layer.attention.forward_at_into(
                        &normalized,
                        Some((&cos, &sin)),
                        context,
                        index,
                        &placement,
                        &mut buf,
                    )?;
                    Partial::new(buf, over)
                }
                None => layer.attention.forward_at(
                    &normalized,
                    Some((&cos, &sin)),
                    context,
                    index,
                    &placement,
                )?,
            };
            drop(normalized);
            let normalized = layer.post_norm.add(attended, &mut residual)?;
            let fed = match layer.mlp.over() {
                Some(axis) => {
                    let mut buf = symmetric_staging_or_temp(
                        axis,
                        AR_ADD_RMS_NORM_STAGING,
                        tokens,
                        normalized.width(),
                        normalized.dtype(),
                    )?;
                    let over = layer.mlp.forward_into(&normalized, &mut buf)?;
                    Partial::new(buf, over)
                }
                None => layer.mlp.forward(&normalized)?,
            };
            hidden = Some(fed);
        }
        drop(slots);
        let fed = hidden.ok_or_else(|| Error::new("a DSpark drafter of no layers"))?;
        let normalized = self.norm.add(fed, &mut residual)?;
        drop((
            residual,
            cos,
            sin,
            block_positions,
            positions,
            lengths,
            offsets,
            queries,
        ));

        // 4. Each depth's base logits on this rank's shard, then the Markov chain.
        // The chain reads FP32 base logits: a head whose product is FP32 (Ergo's) hands them
        // over as they are.
        let local = target.head.local(&normalized)?;
        drop(normalized);
        let base = match local.dtype() {
            DType::F32 => local,
            _ => local.to_dtype(DType::F32)?,
        };
        let mut distributions = match self.keeps {
            true => Some(Tensor::temporary(&[rows, width, vocabulary], DType::F32)),
            false => None,
        };
        let reduce = |best: &Tensor| reduce_best(best, target.head.ranks(), vocabulary);
        // A step that lends no sampling parameters (`[_, 0]`) has temperature 0 on every row,
        // so without kept distributions the sampled draw equals the fused greedy argmax.
        let all_greedy =
            step.parameters.shape().len() == 2 && step.parameters.width() == 0;
        // A chain of `[rows]` drafts a depth, as the sampled chains return them, as the
        // `[rows, width]` proposal; the greedy chain returns that layout itself.
        let by_row = |drafts: Vec<Tensor>| -> Result<Tensor> {
            let columns = drafts
                .iter()
                .map(|column| column.reshape(&[rows, 1]))
                .collect::<Result<Vec<_>>>()?;
            concat(&columns.iter().collect::<Vec<_>>(), 1)
        };
        let tokens = match (sampled, distributions.as_mut()) {
            // The verifications read the distributions: drawn from the whole logits.
            (true, Some(kept)) => by_row(self.markov.sample(
                &base,
                &anchors,
                (&temperatures, &uniforms),
                Some(kept),
            )?)?,
            (true, None) if all_greedy => self.markov.chain(&base, &anchors, width)?,
            (true, None) => by_row(self.markov.draw(
                &base,
                &anchors,
                (&temperatures, &uniforms),
                reduce,
            )?)?,
            (false, _) => self.markov.chain(&base, &anchors, width)?,
        };
        drop((base, anchors, temperatures, uniforms));

        let proposal = Proposal::new(tokens, parents);
        Ok(match distributions {
            Some(distributions) => proposal.drawn_from(distributions),
            None => proposal,
        })
    }

    /// `fc` over `captured`, `[tokens, targets · hidden]`, gathered over the tensor axis into the
    /// whole `[tokens, hidden]` projection and RMS-normalized through `hidden_norm` in one fused
    /// NVSwitch collective kernel.
    fn project_and_norm(&self, captured: &Tensor) -> Result<Tensor> {
        let local = self.fc.forward(captured)?;
        self.hidden_norm
            .gather_forward(Axis::Tensor, &local, self.fc_ranks)
    }

    /// The cache slot of each token of each row's block in layer `layer` of the draft cache.
    fn slots(
        &self,
        context: &mut Context,
        layer: usize,
        positions: &Tensor,
        queries: &Tensor,
    ) -> Result<Tensor> {
        let pages = evoserve::context::pages(context.split().1, layer, KEYS)?;
        let mut slots = Tensor::temporary(&positions.shape(), DType::U32);
        call::<BlockSlots>(BlockSlotsArgs {
            tables: &pages.tables,
            writable: &pages.writable,
            positions,
            queries,
            slots: &mut slots,
            page: pages.page,
        })?;
        slots.reshape(&[slots.len() * self.drafts])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Amazon-FMR/Ergo-dspark's `config.json` (revision dd6ea892), the fields the drafter reads.
    const ERGO_DSPARK: &str = r#"{
        "architectures": ["DSparkDraftModel"],
        "block_size": 8,
        "dflash_config": {
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 4,
            "target_layer_ids": [1, 16, 31, 46, 61]
        },
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 8192,
        "intermediate_size": 16384,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "max_position_embeddings": 1048576,
        "num_attention_heads": 64,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "sliding_window": 32768,
        "vocab_size": 262144
    }"#;

    fn edited(edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
        let mut config: serde_json::Value = serde_json::from_str(ERGO_DSPARK).unwrap();
        edit(&mut config);
        serde_json::to_vec(&config).unwrap()
    }

    #[test]
    fn ergo_s_drafter_reads_as_a_causal_sliding_window_block_drafter() {
        let config = Config::read(ERGO_DSPARK.as_bytes()).unwrap();

        assert_eq!(config.block_size, 8);
        assert_eq!(config.dflash_config.mask_token_id, 4);
        assert_eq!(config.dflash_config.target_layer_ids, [1, 16, 31, 46, 61]);
        assert_eq!(config.dflash_config.markov_rank, 256);
        assert_eq!(config.window(), 32768);
    }

    #[test]
    fn a_drafter_it_does_not_compute_is_refused_naming_the_field() {
        let refusals = [
            // A full-attention layer attends its block non-causally (no `is_causal` stated).
            (
                edited(|config| config["layer_types"][2] = "full_attention".into()),
                "layer_types",
            ),
            (
                edited(|config| config["dflash_config"]["markov_head_type"] = "gated".into()),
                "markov_head_type",
            ),
            (
                edited(|config| config["sample_from_anchor"] = false.into()),
                "sample_from_anchor",
            ),
            (
                edited(|config| config["hidden_act"] = "gelu".into()),
                "hidden_act",
            ),
        ];
        for (json, field) in refusals {
            let refusal = Config::read(&json).unwrap_err().to_string();
            assert!(refusal.contains(field), "{refusal}");
        }
    }
}
