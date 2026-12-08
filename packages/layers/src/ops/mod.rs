//! Numerical operators of the layer library.

#[macro_use]
mod core;
mod functional;
mod gated_delta_moe;
mod indexed;
mod moe;
mod quantized;
mod recurrent;
mod sparse_layer;
mod speculative;
mod tensor;

pub use core::{
    ActAndMul, ActAndMulArgs, ActLinear, ActLinearArgs, Add, AddArgs, AddRmsNorm, AddRmsNormArgs,
    AllGatherRmsNorm, AllGatherRmsNormArgs, AllReduce, AllReduceAddRmsNorm,
    AllReduceAddRmsNormArgs, AllReduceArgmax, AllReduceArgmaxArgs, AllReduceArgs,
    AllReduceGatedResidualNorm, AllReduceGatedResidualNormArgs, Cat, CatArgs, Contiguous,
    ContiguousArgs, DEFAULT_SPAN, Distribution, DistributionArgs, Embedding, EmbeddingArgs,
    GatedResidualNorm, GatedResidualNormArgs, GatedRmsNorm, GatedRmsNormArgs, GatedScatter,
    GatedScatterArgs, Gemm, GemmArgs, IndexSelect, IndexSelectArgs, InvFreq, InvFreqArgs,
    LmHeadArgmax, LmHeadArgmaxArgs, LocalArgmax, LocalArgmaxArgs, Mxfp8Gemm, Mxfp8GemmArgs,
    PagedAttention, PagedAttentionArgs, QkNormRope, QkNormRopeArgs, ReduceArgmax, ReduceArgmaxArgs,
    RmsNorm, RmsNormArgs, RopeKvStage, RopeKvStageArgs, RopeKvWrite, RopeKvWriteArgs, Rotary,
    RotaryArgs, Sample, SampleArgs, SiluAndMul, SiluAndMulArgs, StagedAttention,
    StagedAttentionArgs, VocabEmbedding, VocabEmbeddingArgs, VocabUnpad, VocabUnpadArgs,
    WeightOrder, activation,
};
pub use functional::{
    Activation1d, Activation1dArgs, AdaptiveAvgPool, AdaptiveAvgPoolArgs, AddNoise, AddNoiseArgs,
    ApplyRotaryEmb, ApplyRotaryEmbArgs, Blend, BlendArgs, CausalPad, CausalPadArgs, DenseAttention,
    DenseAttentionArgs, DenseAttentionVarlen, DenseAttentionVarlenArgs, EulerStep, EulerStepArgs,
    FrameNormPad, FrameNormPadArgs, GatedResidual, GatedResidualArgs, GridPositions,
    GridPositionsArgs, LayerNorm, LayerNormArgs, Linear, LinearArgs, ModulatedRmsNorm,
    ModulatedRmsNormArgs, ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs, Patchify,
    PatchifyArgs, PhiloxNormalLike, PhiloxNormalLikeArgs, QkRmsRope, QkRmsRopeArgs, ResizeBicubic,
    ResizeBicubicArgs, RmsNormAs, RmsNormAsArgs, RopeFrequencies, RopeFrequenciesArgs,
    RotaryFactors, RotaryFactorsArgs, ScaleNoise, ScaleNoiseArgs, ScaledResidualLayerNorm,
    ScaledResidualLayerNormArgs, ScaledResidualRmsNorm, ScaledResidualRmsNormArgs, Sinusoidal,
    SinusoidalArgs, Snake, SnakeArgs, SparseAttention, SparseAttentionArgs, StitchTiles,
    StitchTilesArgs, ValueFirstSwiglu, ValueFirstSwigluArgs, VsaAddGatedTiles,
    VsaAddGatedTilesArgs, VsaComposeGatedRows, VsaComposeGatedRowsArgs, VsaCompressPooled,
    VsaCompressPooledArgs, VsaPrepareTiles, VsaPrepareTilesArgs, VsaScores, VsaScoresArgs,
    VsaSelectTiles, VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs, padding,
};
pub use gated_delta_moe::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
};
pub use hlse::checkpoint::{Load, LoadArgs};
pub use hlse::kernel::{Arg, Kernel, Op, call, listed};
pub use hlse::probe::{RangeMarker, RangeMarkerArgs};
pub use hlse::progress::{Accept, AcceptArgs};
pub use indexed::{
    INDEX_KEYS, IndexPut, IndexPutArgs, IndexScores, IndexScoresArgs, IndexedAttention,
    IndexedAttentionArgs, KEYS, KvWrite, KvWriteArgs, RING_KEYS, RING_POSITIONS, TopK, TopKArgs,
    VALUES,
};
pub use moe::{
    FusedMoe, FusedMoeArgs, RoutedExperts, RoutedExpertsArgs, SharedExpertAdd, SharedExpertAddArgs,
    SigmoidGatedAdd, SigmoidGatedAddArgs, SparseExperts, SparseExpertsArgs, TopkSigmoid,
    TopkSigmoidArgs, TopkSoftmax, TopkSoftmaxArgs,
};
pub use quantized::{
    DequantFusedMoe, DequantFusedMoeArgs, DequantGemm, DequantGemmArgs, DynamicScale,
    DynamicScaleArgs, FP8_RANGE, Fp8Gemm, Fp8GemmArgs, Fp8Quantize, Fp8QuantizeArgs, MX_BLOCK,
    Mxfp4FusedMoe, Mxfp4FusedMoeArgs, Mxfp4SparseExperts, Mxfp4SparseExpertsArgs, NVFP4_BLOCK,
    NVFP4_RANGE, Nvfp4FusedMoe, Nvfp4FusedMoeArgs, Nvfp4Gemm, Nvfp4GemmArgs, Nvfp4Quantize,
    Nvfp4QuantizeArgs,
};
pub use recurrent::{
    CausalConv1d, CausalConv1dArgs, GatedDelta, GatedDeltaArgs, GatedDeltaRule, GatedDeltaRuleArgs,
    MATRICES, WINDOW, axes,
};
pub use sparse_layer::{
    PackDenseTiles, PackDenseTilesArgs, PackExperts, PackExpertsArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_DOWN_ROWS, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS,
    SparseLayer, SparseLayerArgs, SparseLayerAttention, SparseLayerAttentionArgs, SparseShape,
};
pub use speculative::{
    BlockSlots, BlockSlotsArgs, DraftBlock, DraftBlockArgs, MarkovArgmax, MarkovArgmaxArgs,
    MarkovChain, MarkovChainArgs, MarkovCorrect, MarkovCorrectArgs, MarkovSample, MarkovSampleArgs,
    MarkovShardDraw, MarkovShardDrawArgs,
};
pub use tensor::{Matmul, MatmulArgs, TensorExt, Window, concat, conv, made};
