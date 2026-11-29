// The kernels of the symmetric buffer tests, compiled with NVRTC for the device
// they run on. They address a rank's memory only through a symmetric buffer of
// the communicator's heap: `peers` holds every rank's memory side by side, rank
// `r`'s at `peers + r * bytes`, and `multicast` is this rank's mapping of the
// multicast object those memories are bound to.

// Each thread `p` of one block stores `marker` at byte `offset + rank * 8` of
// rank `p`'s memory: after every rank ran it, rank `p` holds every rank's marker,
// in rank order, at `offset`.
extern "C" __global__ void store_to_peers(
    char *peers, unsigned long long bytes, unsigned long long offset,
    unsigned int rank, unsigned int ranks, unsigned long long marker) {
    const unsigned int peer = threadIdx.x;
    if (peer < ranks) {
        auto *slot = reinterpret_cast<unsigned long long *>(
            peers + peer * bytes + offset + rank * 8ull);
        *slot = marker;
    }
}

// Thread 0 stores `marker` at byte `offset + rank * 8` of every rank's memory at
// once, through the multicast mapping: after every rank ran it, every rank holds
// every rank's marker, in rank order, at `offset`.
extern "C" __global__ void store_through_multicast(
    char *multicast, unsigned long long offset, unsigned int rank,
    unsigned long long marker) {
    if (threadIdx.x == 0) {
        char *slot = multicast + offset + rank * 8ull;
        asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(marker)
                     : "memory");
    }
}

// An empty element: memory the buffer's fill zeroed, and what a slot is cleared
// to. A value whose bits are all zero (+0.0) is sent as -0.0 instead, which sums
// the same.
__device__ __forceinline__ unsigned int lamport(float value) {
    const unsigned int bits = __float_as_uint(value);
    return bits == 0u ? 0x80000000u : bits;
}

__device__ __forceinline__ void store_relaxed(unsigned int *address, unsigned int bits) {
    asm volatile("st.relaxed.sys.global.b32 [%0], %1;" ::"l"(address), "r"(bits) : "memory");
}

// Waits until another rank's store filled the element at `address`.
__device__ __forceinline__ unsigned int await_filled(const unsigned int *address) {
    unsigned int bits = 0u;
    do {
        asm volatile("ld.relaxed.sys.global.b32 %0, [%1];" : "=r"(bits) : "l"(address) : "memory");
    } while (bits == 0u);
    return bits;
}

// A barrier-free two-shot sum of every rank's `x` (FP32, `count` elements) into
// every rank's `x`, in place: the Lamport protocol, in which a filled element is
// its own flag.
//
// Rank `p` reduces shard `p`, elements `[p * chunk, (p + 1) * chunk)`. Each call
// uses slot `seq % 3` of every rank's memory, `slot_bytes` bytes at
// `slot * slot_bytes`, laid out as a scatter region (`ranks * chunk` elements:
// rank `r`'s part of this rank's shard at `r * chunk`) and a gather region
// (`ranks * chunk` elements: the whole sum).
//   1. every rank stores its part of shard `p` into rank `p`'s scatter region,
//      through `peers`;
//   2. rank `p` waits for every part, sums them in rank order and stores the
//      sum once through `multicast`, which fills every rank's gather region;
//   3. every rank waits for the whole sum in its own gather region;
//   4. every rank clears slot `(seq + 2) % 3` of its own memory, the slot of the
//      previous call, which every rank finished filling before this rank could
//      finish that call, and which no rank fills again before the call after
//      next. It clears what that call filled, which its own count sized: a
//      call of another count lays the slot out otherwise, and an element of an
//      earlier, larger call left behind would read as filled.
// `state` is this rank's zeroed local memory: `[0]` the calls completed, `[1]`
// the blocks that finished, `[2 + s]` the elements the last call through slot
// `s` filled; the last block of a call records its slot's extent and advances
// `[0]` after every block read them. Every launch takes the same grid, small
// enough for every block to be resident, so a waiting block never keeps a
// filling one off the device.
extern "C" __global__ void two_shot_sum(
    float *x, char *peers, char *multicast, unsigned long long bytes,
    unsigned long long slot_bytes, unsigned long long *state, unsigned int rank,
    unsigned int ranks, unsigned long long count) {
    const unsigned long long seq = state[0];
    const unsigned long long chunk = (count + ranks - 1) / ranks;
    const unsigned long long slot = seq % 3;
    const unsigned long long cleared = (seq + 2) % 3;
    const unsigned long long filled = 2 * ranks * chunk;
    const unsigned long long stale = state[2 + cleared];

    const unsigned long long first = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = gridDim.x * blockDim.x;

    char *own = peers + rank * bytes;
    auto *scatter = reinterpret_cast<unsigned int *>(own + slot * slot_bytes);
    auto *gather = scatter + ranks * chunk;

    // 1. Scatter: element `i` belongs to shard `i / chunk`.
    for (unsigned long long i = first; i < count; i += stride) {
        const unsigned long long shard = i / chunk;
        auto *target = reinterpret_cast<unsigned int *>(peers + shard * bytes + slot * slot_bytes);
        store_relaxed(target + rank * chunk + (i - shard * chunk), lamport(x[i]));
    }

    // 2. Reduce this rank's shard and broadcast it.
    const unsigned long long begin = rank * chunk;
    const unsigned long long end = begin + chunk < count ? begin + chunk : count;
    auto *broadcast = reinterpret_cast<float *>(multicast + slot * slot_bytes) + ranks * chunk;
    for (unsigned long long i = begin + first; i < end; i += stride) {
        float sum = 0.0f;
        for (unsigned int r = 0; r < ranks; ++r) {
            sum += __uint_as_float(await_filled(scatter + r * chunk + (i - begin)));
        }
        const float value = __uint_as_float(lamport(sum));
        asm volatile("multimem.st.relaxed.sys.global.f32 [%0], %1;" ::"l"(broadcast + i), "f"(value)
                     : "memory");
    }

    // 3. Gather the whole sum.
    for (unsigned long long i = first; i < count; i += stride) {
        x[i] = __uint_as_float(await_filled(gather + i));
    }

    // 4. Clear the previous call's slot of this rank's memory.
    auto *previous = reinterpret_cast<unsigned int *>(own + cleared * slot_bytes);
    for (unsigned long long i = first; i < stale; i += stride) {
        previous[i] = 0u;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long blocks = gridDim.x;
        if (atomicAdd(&state[1], 1ull) + 1 == (seq + 1) * blocks) {
            state[2 + slot] = filled;
            state[0] = seq + 1;
        }
    }
}
