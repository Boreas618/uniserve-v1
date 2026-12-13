//! Causal self-attention with per-head Q/K RMSNorm, configurable position rotation, paged KV
//! context, and optional Ulysses sequence parallelism.

use std::ops::Range;

use hlse::Result;
use hlse::checkpoint::Weights;
use hlse::compute::collective;
use hlse::context::{AxisRange, Context};
use hlse::kernel::call;
use hlse::mesh::{Axis, DeviceMesh, Parallel, Projection, Split};
use hlse::tensor::{DType, Tensor};
use serde::Deserialize;

use super::linear::{Linear, Partial, RowLinear, split_of};
use super::norm::RmsNorm;
use crate::ops::{
    KEYS, RopeKvStage, RopeKvStageArgs, StagedAttention, StagedAttentionArgs, TensorExt, VALUES,
    concat,
};
use crate::quantization::{Quantization, Scheme};

/// Shared grouped-query attention dimensions (`num_attention_heads`, `num_key_value_heads`,
/// `head_dim`), deserialized directly from Hugging Face model configurations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct AttentionConfig {
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
}

impl AttentionConfig {
    /// Whole-rank [`Heads`] bound to `max_kv_len`.
    #[must_use]
    pub const fn heads(self, max_kv_len: usize) -> Heads {
        Heads {
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            max_kv_len,
        }
    }

    /// Number of key/value heads held by a rank under `split` ([`kv_split`]).
    pub fn kv_heads(self, split: Split) -> Result<usize> {
        Ok(self.num_key_value_heads
            / kv_split(split, self.num_attention_heads, self.num_key_value_heads)?.parts as usize)
    }

    /// Key/value head slice held by a rank under `split`, or an empty slice when the split is
    /// invalid (for context declaration before layer construction refuses it).
    #[must_use]
    pub fn kv_slice_or_empty(self, split: Split) -> AxisRange {
        let total = self.num_key_value_heads;
        kv_split(split, self.num_attention_heads, total).map_or(
            AxisRange {
                extent: total,
                start: 0,
                count: 0,
            },
            |kv| AxisRange::of(kv, total),
        )
    }
}

/// Attention head dimensions and KV context bound.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_kv_len: usize,
}

impl Heads {
    /// This rank's share of the heads under `split`: its block of the query heads, and the
    /// key/value heads those queries read ([`kv_split`]), a block of them or the one head
    /// several ranks share.
    ///
    /// # Errors
    ///
    /// As [`kv_split`].
    pub fn split(self, split: Split) -> Result<Self> {
        let kv = kv_split(split, self.heads, self.kv_heads)?;

        Ok(Self {
            heads: self.heads / split.parts.max(1) as usize,
            kv_heads: self.kv_heads / kv.parts as usize,
            ..self
        })
    }

    /// The key/value heads of the layer that a rank of `split` holds, as its context declares
    /// them ([`attention_context`]): its block of them, or the one head it shares with the
    /// ranks that replicate it ([`kv_split`]).
    ///
    /// # Errors
    ///
    /// As [`kv_split`].
    pub fn kv_slice(self, split: Split) -> Result<AxisRange> {
        let kv = kv_split(split, self.heads, self.kv_heads)?;
        Ok(AxisRange::of(kv, self.kv_heads))
    }
}

/// How an attention of `heads` query and `kv_heads` key/value heads splits them over the ranks
/// of `split`: the split of the key/value heads, whose `Split::range` names a rank's heads.
/// That is `split` itself when its parts divide the key/value heads, and when the parts
/// outnumber them, each head held whole by `parts / kv_heads` consecutive ranks ([`Split::over`],
/// vLLM's replicated key/value heads). The query heads are always divided, rank `index` holding
/// block `index` of `parts`.
///
/// Either way a rank holds the key/value heads its block of the query heads reads under
/// grouped-query attention, where query head `q` reads key/value head `q / (heads / kv_heads)`:
/// rank `index`'s `heads / parts` query heads start at `index · heads / parts`, so they read the
/// `max(1, kv_heads / parts)` heads from `⌊index · kv_heads / parts⌋`, which is the block
/// `Split::over` gives it. Every attention that splits its heads over a tensor or sequence split
/// takes its key/value heads from this rule.
///
/// # Errors
///
/// A split whose parts do not divide the query heads, or neither divide the key/value heads nor
/// are a multiple of them; the message names both head counts.
pub fn kv_split(split: Split, heads: usize, kv_heads: usize) -> Result<Split> {
    let parts = split.parts.max(1) as usize;
    if !heads.is_multiple_of(parts) {
        return Err(hlse::Error::new(format!(
            "a split of {parts} ranks does not divide the {heads} query heads (of {kv_heads} \
             key/value heads)"
        )));
    }

    split.over(kv_heads).map_err(|_| {
        hlse::Error::new(format!(
            "a split of {parts} ranks neither divides nor replicates the {kv_heads} key/value \
             heads (of {heads} query heads)"
        ))
    })
}

/// The appended context `layers` attention layers keep on a rank that holds `heads` of their
/// key/value heads, of `head_dim` elements each: each position's keys and values in `dtype`
/// ([`KEYS`], [`VALUES`]), `[heads.count, head_dim]` each, which [`crate::ops::PagedAttention`] writes and
/// attends. Both are split over the tensor-parallel group by their heads (`Context::shard`):
/// `heads` is the rank's slice of the layer's key/value heads, the one its projections compute,
/// which other ranks also hold when the group outnumbers the heads ([`kv_split`]).
pub fn attention_context(
    layers: usize,
    heads: AxisRange,
    head_dim: usize,
    dtype: DType,
) -> Context {
    let entry = [heads.count, head_dim];
    Context::append(layers, &[(KEYS, dtype, &entry), (VALUES, dtype, &entry)])
        .shard(KEYS, 0, &[heads])
        .shard(VALUES, 0, &[heads])
}

/// How an attention layer encodes the positions of its queries and keys after their per-head
/// norm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rotation {
    /// Rotary embedding turning channel `i` with channel `i + d/2` (GPT-NeoX's split halves,
    /// Hugging Face's `rotate_half`).
    #[default]
    Halves,
    /// Rotary embedding turning channel `2i` with channel `2i + 1` (GPT-J's adjacent pairs,
    /// Hugging Face's interleaved rotation, vLLM's `is_neox_style=False`).
    Pairs,
    /// No position encoding (NoPE): the queries and keys are normalized and not rotated.
    None,
}

/// Where one layer's queries of a step lie in its context in place of the coordinates the
/// context lends ([`Attention::forward_at`]): a drafter's block, which attends positions past
/// the step's own tokens. Each row holds `queries[r]` queries, the last at position
/// `lengths[r] − 1`, its keys through it; its queries begin at `offsets[r]` in the step's
/// layout, `span` a row when strided (0 packed); `slots` names each query token's cache slot in
/// the layer, which the layer writes its key and value at where the row's table gives the
/// token's position (`PagedAttentionArgs::slots`).
pub struct AttentionMetadata<'a> {
    /// `[rows]` U32: the keys each row holds once the step's are written.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32: where each row's queries begin, with the total after the last.
    pub offsets: &'a Tensor,
    /// `[rows]` U32: the queries each row holds.
    pub queries: &'a Tensor,
    /// `[tokens]` I64: each query token's cache slot in the layer, `-1` for none.
    pub slots: &'a Tensor,
    /// The tokens of a row in a strided layout, 0 for a packed one.
    pub span: usize,
}

/// How an attention layer stores its Q, K, and V input projections: one dense matrix
/// (`[queries | keys | values]`) whose output is sliced zero-copy, or three separate maps when
/// quantized or exchanging per-projection heads across sequence ranks.
enum Projections {
    Fused(Linear),
    Separate {
        query: Linear,
        key: Linear,
        value: Linear,
    },
}

/// Causal self-attention with per-head Q/K RMSNorm, a position encoding ([`Rotation`]) and a
/// paged KV context, attending every earlier key or a sliding window of them
/// ([`Attention::window`]).
pub struct Attention {
    projections: Projections,
    output: RowLinear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: Heads,
    scale: f32,
    sequence: Split,
    projection: Projection,
    /// The members of the sequence split that share each key/value head when they outnumber
    /// the heads ([`kv_split`]), one otherwise: an exchanging member repeats each head of
    /// its rows' keys and values this many times, so that every member receives the head its
    /// queries read.
    kv_replicas: usize,
    rotation: Rotation,
    /// The keys each query sees, its own included; zero for every earlier key.
    window: usize,
}

/// The column-parallel sharding of a projection whose output features `split` divides: the
/// whole projection when the split has one part.
fn columns(split: Split) -> Parallel {
    match split.parts {
        0 | 1 => Parallel::None,
        _ => Parallel::Column(split),
    }
}

/// Loads separate `q_proj`, `k_proj`, and `v_proj` modules as one fused dense matrix when all
/// three are dense and `fuse_dense` is true, or as three separate projections otherwise.
fn load_qkv_projections(
    weights: &Weights<'_>,
    quantization: &Quantization,
    hidden: usize,
    heads: Heads,
    (q_split, kv_split): (Split, Split),
    fuse_dense: bool,
) -> Result<Projections> {
    let query_width = heads.heads * heads.head_dim;
    let kv_width = heads.kv_heads * heads.head_dim;
    let (q_mod, k_mod, v_mod) = (
        weights.at("q_proj"),
        weights.at("k_proj"),
        weights.at("v_proj"),
    );

    if fuse_dense
        && quantization.scheme(&q_mod)? == Scheme::Dense
        && quantization.scheme(&k_mod)? == Scheme::Dense
        && quantization.scheme(&v_mod)? == Scheme::Dense
    {
        let q_rows = [q_split.range(query_width)];
        let kv_rows = [kv_split.range(kv_width)];
        return Ok(Projections::Fused(Linear::concat(
            quantization,
            hidden,
            &[
                (q_mod, &q_rows[..]),
                (k_mod, &kv_rows[..]),
                (v_mod, &kv_rows[..]),
            ],
        )?));
    }

    let (query_columns, kv_columns) = match fuse_dense {
        true => (columns(q_split), columns(kv_split)),
        false => (Parallel::None, Parallel::None),
    };
    Ok(Projections::Separate {
        query: Linear::new(q_mod, quantization, hidden, query_width, query_columns)?,
        key: Linear::new(k_mod, quantization, hidden, kv_width, kv_columns)?,
        value: Linear::new(v_mod, quantization, hidden, kv_width, kv_columns)?,
    })
}

impl Attention {
    /// Assembles an [`Attention`] layer from its already-loaded projections, output projection,
    /// per-head norms, and local head layout.
    fn from_parts(
        projections: Projections,
        output: RowLinear,
        (query_norm, key_norm): (RmsNorm, RmsNorm),
        heads: Heads,
    ) -> Self {
        Self {
            projections,
            output,
            query_norm,
            key_norm,
            scale: 1.0 / (heads.head_dim as f32).sqrt(),
            heads,
            sequence: Split::WHOLE,
            projection: Projection::Gather,
            kv_replicas: 1,
            rotation: Rotation::default(),
            window: 0,
        }
    }

    /// Attention over `hidden` features with full model head layout `heads`, sharded by
    /// `parallel`: each rank projects its block of the query heads and the key/value heads they
    /// read ([`kv_split`]), a block of them or, when the split outnumbers them, the one
    /// head it shares with consecutive ranks; the output projection sums the ranks' heads.
    ///
    /// # Errors
    ///
    /// A split that does not divide the query heads, or neither divides nor replicates the
    /// key/value heads; weights the checkpoint lacks.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        parallel: Parallel,
        eps: f32,
    ) -> Result<Self> {
        let tensor = split_of(parallel);
        let kv = kv_split(tensor, heads.heads, heads.kv_heads)?;
        let projections =
            load_qkv_projections(&weights, quantization, hidden, heads, (tensor, kv), true)?;
        let output = RowLinear::new(
            weights.at("o_proj"),
            quantization,
            heads.heads * heads.head_dim,
            hidden,
            tensor,
        )?;
        let norms = (
            RmsNorm::new(weights.at("q_norm"), heads.head_dim, eps)?,
            RmsNorm::new(weights.at("k_norm"), heads.head_dim, eps)?,
        );
        Ok(Self::from_parts(
            projections,
            output,
            norms,
            heads.split(tensor)?,
        ))
    }

    /// Attention whose query, key and value projections the checkpoint stores as one fused
    /// matrix (`[queries | keys | values]` rows, as Ergo's `wqkv`) at `projections.0` and whose
    /// output projection is at `projections.1`, with its per-head norms at `q_norm` and `k_norm`
    /// in FP32, over `hidden` features with full head layout `heads`, sharded by `parallel`:
    /// each rank reads its heads' rows of each part of the fused matrix.
    pub fn fused(
        weights: Weights<'_>,
        projections: (&str, &str),
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        parallel: Parallel,
        eps: f32,
    ) -> Result<Self> {
        let tensor_split = split_of(parallel);
        let query_width = heads.heads * heads.head_dim;
        let kv_width = heads.kv_heads * heads.head_dim;
        let local = heads.split(tensor_split)?;

        // Each rank's block of every part's rows: its query heads' rows, then the rows of the
        // key/value heads those queries read ([`kv_split`]: a block of them, or the one head
        // the rank shares when the split outnumbers them) in the keys' and the values' parts.
        let q_rows = tensor_split.range(query_width);
        let keys = kv_split(tensor_split, heads.heads, heads.kv_heads)?.range(kv_width);
        let part = |start: usize, rows: &Range<usize>| start + rows.start..start + rows.end;
        let k_rows = part(query_width, &keys);
        let v_rows = part(query_width + kv_width, &keys);
        let fused = weights.at(projections.0);
        let qkv = if quantization.scheme(&fused)? == Scheme::Dense {
            let runs = [q_rows, k_rows, v_rows];
            Projections::Fused(Linear::concat(quantization, hidden, &[(fused, &runs[..])])?)
        } else {
            let project = |rows: Range<usize>| -> Result<Linear> {
                Linear::concat(
                    quantization,
                    hidden,
                    &[(fused.clone(), std::slice::from_ref(&rows))],
                )
            };
            Projections::Separate {
                query: project(q_rows)?,
                key: project(k_rows)?,
                value: project(v_rows)?,
            }
        };
        let norm =
            |name: &str| RmsNorm::new(weights.at(name).with_dtype(DType::F32), heads.head_dim, eps);
        let output = RowLinear::new(
            weights.at(projections.1),
            quantization,
            query_width,
            hidden,
            tensor_split,
        )?;
        Ok(Self::from_parts(
            qkv,
            output,
            (norm("q_norm")?, norm("k_norm")?),
            local,
        ))
    }

    /// Ulysses sequence-parallel attention over `hidden` features with full head layout `heads`:
    /// each member of the sequence split attends its block of the query heads and the
    /// key/value heads they read, as a rank of a tensor split of as many parts holds them
    /// ([`Attention::new`]).
    ///
    /// # Errors
    ///
    /// As [`Attention::new`] for the sequence split.
    pub fn sequence(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        heads: Heads,
        eps: f32,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let split = mesh.sequence;
        let kv = kv_split(split, heads.heads, heads.kv_heads)?;
        // A gathering member projects its own heads of every row; an exchanging member projects
        // every head of its own rows.
        let projections = load_qkv_projections(
            &weights,
            quantization,
            hidden,
            heads,
            (split, kv),
            mesh.projection == Projection::Gather,
        )?;
        let output = RowLinear::new(
            weights.at("o_proj"),
            quantization,
            heads.heads * heads.head_dim,
            hidden,
            Split::WHOLE,
        )?;
        let norms = (
            RmsNorm::new(weights.at("q_norm"), heads.head_dim, eps)?,
            RmsNorm::new(weights.at("k_norm"), heads.head_dim, eps)?,
        );
        Ok(Self {
            sequence: split,
            projection: mesh.projection,
            kv_replicas: split.parts.max(1) as usize / kv.parts as usize,
            ..Self::from_parts(projections, output, norms, heads.split(split)?)
        })
    }

    /// This layer's attention logits multiplied by `factor` beside `1 / sqrt(head_dim)` (a
    /// global layer's `global_attention_scale`).
    #[must_use]
    pub fn scaled(mut self, factor: f32) -> Self {
        self.scale *= factor;
        self
    }

    /// This layer encoding positions by `rotation` ([`Rotation::Halves`] unless stated).
    #[must_use]
    pub fn rotation(mut self, rotation: Rotation) -> Self {
        self.rotation = rotation;
        self
    }

    /// This layer attending a sliding window of `positions` keys: a query at position `p` sees
    /// the keys `[p − positions + 1, p]`, its own included (Hugging Face's `sliding_window`,
    /// vLLM's `per_layer_sliding_window`); `0` sees every key up to `p`, as a layer does unless
    /// this states otherwise. The layer's context may keep as few as `positions` positions
    /// (`Context::window`).
    #[must_use]
    pub fn window(mut self, positions: usize) -> Self {
        self.window = positions;
        self
    }

    /// The axis the output's sum runs over, `None` for a map no rank splits.
    pub fn over(&self) -> Option<Axis> {
        self.output.over()
    }

    /// Local key/value head count on this rank.
    pub fn kv_heads(&self) -> usize {
        self.heads.kv_heads
    }

    /// Per-head feature dimension.
    pub fn head_dim(&self) -> usize {
        self.heads.head_dim
    }

    /// Key RMSNorm epsilon.
    pub fn key_norm_eps(&self) -> f32 {
        self.key_norm.eps()
    }

    /// Whether the key RMSNorm uses zero-centred (`1 + weight`) gains.
    pub fn key_norm_is_centred(&self) -> bool {
        self.key_norm.is_centred()
    }

    /// Whether this layer applies adjacent-pair (`Rotation::Pairs`) rotation.
    pub fn rotation_is_pairs(&self) -> bool {
        self.rotation == Rotation::Pairs
    }

    /// The layer's output over `x`: this rank's addend of the output projection's sum over the
    /// tensor axis.
    ///
    /// `rope` is the step's rotary factors, `[tokens, pairs]` cosine and sine tables over the
    /// whole sequence (every rank's tokens under a sequence split), which a rotating layer turns
    /// its queries and keys by; a layer of [`Rotation::None`] turns nothing and takes them, when
    /// given, only for the step's token count, which it otherwise reads from the context's lent
    /// write slots.
    ///
    /// # Errors
    ///
    /// A rotating layer given no factors, a context that keeps fewer positions than the layer's
    /// window, and any failure of the layer's operators.
    pub fn forward(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
    ) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.output.features()], x.dtype());
        let over = self.attend_into(x, rope, context, layer, None, &mut out)?;
        Ok(Partial::new(out, over))
    }

    /// [`Attention::forward`] of queries `placement` places in the context: a drafter's block,
    /// past the positions the step's own tokens take. `rope` holds the queries' own factors.
    ///
    /// # Errors
    ///
    /// Those of [`Attention::forward`].
    pub fn forward_at(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        placement: &AttentionMetadata<'_>,
    ) -> Result<Partial> {
        let mut out = Tensor::temporary(&[x.len(), self.output.features()], x.dtype());
        let over = self.attend_into(x, rope, context, layer, Some(placement), &mut out)?;
        Ok(Partial::new(out, over))
    }

    /// Writes the keys and values of `x`'s rows into the context at the step's own tokens'
    /// slots, attending nothing: the context entries of a drafter that attends them from later
    /// queries (a DSpark drafter's projection of the target's hidden states). The keys are
    /// normalized and turned as [`Attention::forward`] turns them, by `rope` at the tokens'
    /// positions.
    ///
    /// # Errors
    ///
    /// A rotating layer given no factors, and any failure of the layer's operators.
    pub fn write(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
    ) -> Result<()> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            ..
        } = self.heads;
        let factors = self.factors(rope, layer)?;
        let tokens = x.len();

        let (key, value) = match &self.projections {
            Projections::Fused(qkv) => {
                let q_width = heads * head_dim;
                let kv_width = kv_heads * head_dim;
                let kv = match qkv.narrow_rows(q_width, 2 * kv_width)? {
                    Some(kv_proj) => {
                        kv_proj
                            .forward(x)?
                            .reshape(&[tokens, 2 * kv_heads, head_dim])?
                    }
                    None => qkv
                        .forward(x)?
                        .reshape(&[tokens, heads + 2 * kv_heads, head_dim])?
                        .narrow(1, heads, 2 * kv_heads)?,
                };
                (
                    kv.narrow(1, 0, kv_heads)?,
                    kv.narrow(1, kv_heads, kv_heads)?,
                )
            }
            Projections::Separate { key, value, .. } => (
                key.forward(x)?.reshape(&[tokens, kv_heads, head_dim])?,
                value.forward(x)?.reshape(&[tokens, kv_heads, head_dim])?,
            ),
        };

        // Fuse key RMSNorm + optional RoPE + paged KV cache write into a single launch.
        let unbound = Tensor::unbound();
        let (cos, sin) = factors.unwrap_or((&unbound, &unbound));
        let (past, present) = context.split();
        call::<RopeKvStage>(RopeKvStageArgs {
            query: &unbound,
            key: &key,
            value: &value,
            query_weight: &unbound,
            key_weight: self.key_norm.weight(),
            cos,
            sin,
            eps: self.key_norm.eps(),
            centred: self.key_norm.is_centred(),
            interleaved: self.rotation == Rotation::Pairs,
            past,
            present,
            layer,
            lengths: &unbound,
            offsets: &unbound,
            queries: &unbound,
            slots: &unbound,
            span: crate::ops::DEFAULT_SPAN,
            out: None,
        })
    }

    /// The rotary factors a layer of this rotation turns by: `rope` for a rotating layer, none
    /// for a layer of [`Rotation::None`].
    fn factors<'r>(
        &self,
        rope: Option<(&'r Tensor, &'r Tensor)>,
        layer: usize,
    ) -> Result<Option<(&'r Tensor, &'r Tensor)>> {
        match (self.rotation, rope) {
            (Rotation::None, _) => Ok(None),
            (_, Some(rope)) => Ok(Some(rope)),
            (rotation, None) => Err(hlse::Error::new(format!(
                "attention layer {layer} rotates by {rotation:?} and was given no rotary factors"
            ))),
        }
    }

    /// The layer's output over `x` at the context's lent coordinates or at `placement`, written
    /// directly into `out`.
    fn attend_into(
        &self,
        x: &Tensor,
        rope: Option<(&Tensor, &Tensor)>,
        context: &mut Context,
        layer: usize,
        placement: Option<&AttentionMetadata<'_>>,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        let Heads {
            heads,
            head_dim,
            max_kv_len,
            ..
        } = self.heads;

        // A context that releases what lies before its window must keep every key the layer's
        // window reads: the kernels read from each query's window start and would find those
        // keys' blocks released.
        if let Some(kept) = context.kept()
            && (self.window == 0 || self.window > kept)
        {
            return Err(hlse::Error::new(format!(
                "attention layer {layer} sees {} keys a query, and its context keeps the last \
                 {kept} positions",
                match self.window {
                    0 => "all earlier".to_owned(),
                    window => window.to_string(),
                },
            )));
        }

        let factors = self.factors(rope, layer)?;
        let own = x.len();
        let tokens = match (rope, placement) {
            (Some((cos, _)), _) => cos.len(),
            (None, Some(placed)) => placed.slots.len(),
            // The step writes one slot a token, its whole sequence's under a sequence split.
            (None, None) => hlse::context::pages(context.split().1, layer, KEYS)?
                .slots
                .len(),
        };

        let [query, key, value] = self.project(x, tokens)?;

        // Unbound factors (NoPE) select per-head normalization without rotation.
        let unbound = Tensor::unbound();
        let (cos, sin) = factors.unwrap_or((&unbound, &unbound));
        let (past, present) = context.split();

        // The context's lent coordinates, or the ones the caller places the queries at.
        let (lengths, offsets, queries, slots, span) = match placement {
            Some(placed) => (
                placed.lengths,
                placed.offsets,
                placed.queries,
                placed.slots,
                placed.span,
            ),
            None => (
                &unbound,
                &unbound,
                &unbound,
                &unbound,
                crate::ops::DEFAULT_SPAN,
            ),
        };
        let out_dtype = query.dtype();
        let mut staged_q = Tensor::unbound();
        call::<RopeKvStage>(RopeKvStageArgs {
            query: &query,
            key: &key,
            value: &value,
            query_weight: self.query_norm.weight(),
            key_weight: self.key_norm.weight(),
            cos,
            sin,
            eps: self.query_norm.eps(),
            centred: self.query_norm.is_centred(),
            interleaved: self.rotation == Rotation::Pairs,
            past,
            present,
            layer,
            lengths,
            offsets,
            queries,
            slots,
            span,
            out: Some(&mut staged_q),
        })?;
        drop((query, key, value));

        let mut attended = Tensor::temporary(&[tokens, heads, head_dim], out_dtype);
        call::<StagedAttention>(StagedAttentionArgs {
            query: &staged_q,
            past,
            present,
            layer,
            scale: self.scale,
            max_kv_len,
            out: &mut attended,
            lengths,
            offsets,
            queries,
            slots,
            span,
            window: self.window,
            unstage: true,
        })?;
        drop(staged_q);

        self.project_out_into(&attended.reshape(&[tokens, heads * head_dim])?, own, out)
    }

    fn project(&self, x: &Tensor, rows: usize) -> Result<[Tensor; 3]> {
        let Heads {
            heads,
            kv_heads,
            head_dim,
            ..
        } = self.heads;
        let split_qkv = |input: &Tensor| -> Result<[Tensor; 3]> {
            match &self.projections {
                Projections::Fused(qkv) => {
                    let projected =
                        qkv.forward(input)?
                            .reshape(&[rows, heads + 2 * kv_heads, head_dim])?;
                    Ok([
                        projected.narrow(1, 0, heads)?,
                        projected.narrow(1, heads, kv_heads)?,
                        projected.narrow(1, heads + kv_heads, kv_heads)?,
                    ])
                }
                Projections::Separate { query, key, value } => Ok([
                    query.forward(input)?.reshape(&[rows, heads, head_dim])?,
                    key.forward(input)?.reshape(&[rows, kv_heads, head_dim])?,
                    value.forward(input)?.reshape(&[rows, kv_heads, head_dim])?,
                ]),
            }
        };
        let members = self.sequence.parts as usize;
        if members <= 1 {
            return split_qkv(x);
        }

        match self.projection {
            Projection::Gather => {
                let mut gathered = Tensor::temporary(&[members * x.len(), x.width()], x.dtype());
                collective::all_gather(Axis::Sequence, x, &mut gathered)?;
                let sequence = gathered.narrow(0, 0, rows)?;
                split_qkv(&sequence)
            }
            Projection::Exchange => {
                let Projections::Separate { query, key, value } = &self.projections else {
                    return Err(hlse::Error::new(
                        "sequence-exchange attention requires separate Q, K, and V projections",
                    ));
                };
                let own = x.len();
                // Member `m` receives block `m` of each projection's features. A projection of
                // fewer heads than members (replicated key/value heads) repeats each head for
                // the `replicas` consecutive members that share it first, `[own, heads, head_dim]`
                // → `[own, heads · replicas, head_dim]`, so block `m` is head `m / replicas`.
                let deliver =
                    |projection: &Linear, replicas: usize, out_heads: usize| -> Result<Tensor> {
                        let mut projected = projection.forward(x)?;
                        if replicas > 1 {
                            let local_heads = projected.width() / head_dim;
                            projected = projected
                                .reshape(&[own, local_heads, 1, head_dim])?
                                .broadcast_as(&[own, local_heads, replicas, head_dim])?
                                .contiguous()?
                                .reshape(&[own, local_heads * replicas * head_dim])?;
                        }
                        let block = projected.width() / members;
                        let blocks = projected
                            .reshape(&[own, members, block])?
                            .transpose(0, 1)?
                            .contiguous()?;
                        let mut received = blocks.like();
                        collective::all_to_all(Axis::Sequence, &blocks, &mut received)?;

                        received
                            .reshape(&[members * own, block])?
                            .narrow(0, 0, rows)?
                            .reshape(&[rows, out_heads, head_dim])
                    };
                Ok([
                    deliver(query, 1, heads)?,
                    deliver(key, self.kv_replicas, kv_heads)?,
                    deliver(value, self.kv_replicas, kv_heads)?,
                ])
            }
        }
    }

    fn project_out_into(
        &self,
        attended: &Tensor,
        own: usize,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        let members = self.sequence.parts as usize;
        if members <= 1 {
            return self.output.forward_into(attended, out);
        }

        let (rows, width) = (attended.len(), attended.width());
        let padded = members * own;
        let padding;
        let send = match padded > rows {
            true => {
                padding = concat(
                    &[
                        attended,
                        &attended.zeros_on(&[padded - rows, width], attended.dtype())?,
                    ],
                    0,
                )?;
                &padding
            }
            false => attended,
        };

        let mut received = send.like();
        collective::all_to_all(Axis::Sequence, send, &mut received)?;
        let merged = received
            .reshape(&[members, own, width])?
            .transpose(0, 1)?
            .contiguous()?
            .reshape(&[own, members * width])?;
        self.output.forward_into(&merged, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heads of a model of `heads` query and `kv_heads` key/value heads of 128 elements.
    fn heads(heads: usize, kv_heads: usize) -> Heads {
        Heads {
            heads,
            kv_heads,
            head_dim: 128,
            max_kv_len: 4096,
        }
    }

    /// Rank `index` of a split of `parts`.
    fn rank(parts: u32, index: u32) -> Split {
        Split { parts, index }
    }

    /// The key/value heads the query heads of rank `index` of a split of `parts` read under the
    /// whole model's grouped-query attention, where query head `q` reads key/value head
    /// `q / (heads / kv_heads)`, and the rank's query heads are the block `index` of `parts`.
    fn read_by_queries(model: Heads, parts: usize, index: usize) -> Vec<usize> {
        let (local, group) = (model.heads / parts, model.heads / model.kv_heads);
        let mut read: Vec<usize> = (index * local..(index + 1) * local)
            .map(|query| query / group)
            .collect();
        read.dedup();
        read
    }

    /// Qwen3-30B-A3B's 32 query and 4 key/value heads: a split that divides the key/value heads
    /// gives each rank its block of them; a split of 8 or 16 holds each key/value head on 2 or 4
    /// consecutive ranks, each rank keeping that one head.
    #[test]
    fn key_value_heads_are_divided_or_replicated_by_the_split() {
        let model = heads(32, 4);
        // Each rank's key/value heads, `(start, count)`, in rank order.
        type Held = &'static [(usize, usize)];
        let cases: [(u32, usize, Held); 4] = [
            (1, 32, &[(0, 4)]),
            (2, 16, &[(0, 2), (2, 2)]),
            (4, 8, &[(0, 1), (1, 1), (2, 1), (3, 1)]),
            (
                8,
                4,
                &[
                    (0, 1),
                    (0, 1),
                    (1, 1),
                    (1, 1),
                    (2, 1),
                    (2, 1),
                    (3, 1),
                    (3, 1),
                ],
            ),
        ];
        for (parts, local_heads, held) in cases {
            for (index, &(start, count)) in held.iter().enumerate() {
                let split = rank(parts, index as u32);
                let local = model.split(split).unwrap();
                assert_eq!(
                    (local.heads, local.kv_heads, local.head_dim),
                    (local_heads, count, 128),
                    "rank {index} of {parts}"
                );
                assert_eq!(
                    model.kv_slice(split).unwrap(),
                    AxisRange {
                        extent: 4,
                        start,
                        count
                    },
                    "rank {index} of {parts}"
                );
            }
        }

        let sixteen = (0..16)
            .map(|index| model.kv_slice(rank(16, index)).unwrap().start)
            .collect::<Vec<_>>();
        assert_eq!(sixteen, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
    }

    /// Every rank of every split a model's heads admit holds exactly the key/value heads its
    /// query heads read under the whole model's grouped-query attention, and as many as it
    /// attends over: the mapping of a rank's local query heads to its local key/value heads is
    /// the model's.
    #[test]
    fn a_rank_holds_the_key_value_heads_its_query_heads_read() {
        for (query, kv) in [(32, 4), (4, 2), (64, 8), (16, 1), (40, 8), (12, 4)] {
            let model = heads(query, kv);
            for parts in (1..=query).filter(|parts| query.is_multiple_of(*parts)) {
                let admitted = kv.is_multiple_of(parts) || parts.is_multiple_of(kv);
                for index in 0..parts {
                    let split = rank(parts as u32, index as u32);
                    let what =
                        format!("{query} query and {kv} key/value heads, rank {index} of {parts}");
                    if !admitted {
                        assert!(model.split(split).is_err(), "{what}");
                        continue;
                    }

                    let slice = model.kv_slice(split).unwrap();
                    let held: Vec<usize> = (slice.start..slice.start + slice.count).collect();
                    assert_eq!(held, read_by_queries(model, parts, index), "{what}");

                    // The rank's attention groups its local query heads over its local
                    // key/value heads (local query `i` reads local head `i / (heads /
                    // kv_heads)`), which must name the model's head for each of its queries.
                    let local = model.split(split).unwrap();
                    assert_eq!(local.kv_heads, slice.count, "{what}");
                    let group = local.heads / local.kv_heads;
                    for i in 0..local.heads {
                        let global = (index * local.heads + i) / (query / kv);
                        assert_eq!(slice.start + i / group, global, "{what}, local query {i}");
                    }
                }
            }
        }
    }

    /// A split that does not divide the query heads, or neither divides the key/value heads
    /// nor is a multiple of them, is refused, naming both head counts.
    #[test]
    fn a_split_that_neither_divides_nor_replicates_the_heads_is_refused() {
        let refusals = [
            // 6 does not divide 32 query heads.
            (
                heads(32, 4),
                6,
                "does not divide the 32 query heads (of 4 key/value heads)",
            ),
            // 64 ranks outnumber the 32 query heads.
            (
                heads(32, 4),
                64,
                "does not divide the 32 query heads (of 4 key/value heads)",
            ),
            // 6 divides 24 query heads but neither divides 4 key/value heads nor is a multiple.
            (
                heads(24, 4),
                6,
                "neither divides nor replicates the 4 key/value heads (of 24 query heads)",
            ),
            (
                heads(12, 6),
                4,
                "neither divides nor replicates the 6 key/value heads (of 12 query heads)",
            ),
        ];
        for (model, parts, reason) in refusals {
            for index in [0, parts - 1] {
                let split = rank(parts, index);
                let refused = model.split(split).unwrap_err().to_string();
                assert!(
                    refused.contains(&format!("a split of {parts} ranks {reason}")),
                    "{refused}"
                );
                assert!(model.kv_slice(split).is_err(), "{parts} ranks");
            }
        }
    }

    #[test]
    fn attention_config_deserializes_hf_fields_and_computes_kv_slices() {
        let config: AttentionConfig = serde_json::from_value(serde_json::json!({
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128
        }))
        .unwrap();
        let heads = config.heads(8192);
        assert_eq!(
            (
                heads.heads,
                heads.kv_heads,
                heads.head_dim,
                heads.max_kv_len
            ),
            (16, 4, 128, 8192)
        );
        assert_eq!(config.kv_heads(rank(2, 0)).unwrap(), 2);
        assert_eq!(
            config.kv_slice_or_empty(rank(2, 1)),
            AxisRange {
                extent: 4,
                start: 2,
                count: 2
            }
        );
        assert_eq!(config.kv_slice_or_empty(rank(6, 0)).count, 0);
    }
}
