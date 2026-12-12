// SPDX-License-Identifier: Apache-2.0
//
// The sparse layer's routed experts: `k_expert` of the gated delta layer (`gdn/experts.cuh`) on a
// step the sparse layer routed (`experts.h`). The kernel and its parameters are the gated delta
// layer's; this unit maps a step onto them, as that layer's chain does for its own steps
// (`Runner::expert` in `gdn/chain.cu`).

#include "experts.h"

#include "gdn/experts.cuh"

static_assert(gdn::NE == 512 && gdn::TOPK == 10 && gdn::HIDDEN == 2560,
    "the sparse layer routes 10 of 512 experts over 2560 features");

int routed_parts(int rows) { return rows <= 16 ? gdn::NPART : 1; }

cudaError_t routed_experts_attributes() {
    cudaFuncAttributes now{};
    cudaError_t status = cudaFuncGetAttributes(&now, gdn::k_expert<false>);
    if (status != cudaSuccess) return status;
    if (now.maxDynamicSharedSizeBytes < gdn::X_DYN)
        status = cudaFuncSetAttribute(gdn::k_expert<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, gdn::X_DYN);
    return status;
}

cudaError_t routed_experts(const RoutedExperts& step, cudaStream_t stream) {
    if (step.rows < 1 || step.rows > gdn::T_MAX) return cudaErrorInvalidValue;
    gdn::ExpertP p{};
    p.w13 = step.up_gate;
    p.sf13 = step.up_gate_scales;
    p.w2 = step.down;
    p.sf2 = step.down_scales;
    p.alpha1 = reinterpret_cast<const float2*>(step.first_scales);
    p.scales = step.first_scales + 2 * gdn::NE;
    p.alpha2 = step.second_scales;
    p.cnt = step.counts;
    p.next_job = step.counts + gdn::NE;
    p.list_pack = step.lists;
    p.sel = step.choice_experts;
    p.selw = step.choice_weights;
    p.sela = step.choice_scales;
    p.xq = step.quantized;
    p.routed = step.routed;
    p.T = step.rows;
    // Up to 16 rows every (token, choice, part) is its own work and has its own slot; past that
    // the kernel takes each expert's tokens in chunks from the lists, every part of a chunk in one
    // CTA, and starts each CTA's first chunk on the expert of its index.
    p.pairs = step.rows <= 16;
    p.split_parts = routed_parts(step.rows) > 1;
    p.touch = !p.pairs && !p.split_parts;
    // Nothing runs beside this kernel: it releases the combine after it as it starts.
    p.late_launch = 0;
    p.sy = gdn::Sync{nullptr};
    p.tr = gdn::Trace{nullptr, 0};

    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(step.multiprocessors);
    config.blockDim = dim3(gdn::X_THREADS);
    config.dynamicSmemBytes = gdn::X_DYN;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    void* arguments[] = {&p};
    return cudaLaunchKernelExC(&config, reinterpret_cast<const void*>(gdn::k_expert<false>), arguments);
}
