// SPDX-License-Identifier: Apache-2.0
//
// The attention block's epilogue of the dense projection and the indexer's scores.
//
// `prepare_kernel` turns a token's projected row (`[q | gate] × HEADS, k, v, index q × 4, raw
// index key`, `QKV` columns) into what the attention and the indexer read:
//
//   query[h]       = bf16(rope(gemma(q_h; q_norm)))                     the rank's heads of 256
//   key            = bf16(rope(gemma(k; k_norm))),  value = v           into a BF16 cache, or staged
//                                                                         for the runtime's write
//   index_query[h] = bf16(rope(gemma(iq_h; index_q_norm)))              four heads of 128
//
// and, once per request of the step, keeps the indexer's state: the compressed key of the group of
// four positions a token of the step completes,
//
//   index_key[g]   = bf16(rope(gemma(bf16(mean of the group's four raw keys); index_k_norm)))
//
// turned at the group's first position, into the layer's index keys (`INDEX_KEYS`), and the
// request's last raw keys into its ring (`RING_KEYS`, `RING_POSITIONS`, row `position mod
// capacity`). A group's members before the step come from the ring, read before the step's own
// rows overwrite it. RoPE is NeoX over the first 64 channels: channel `i < 32` turns with `i + 32`
// by `position · inv_freq[i]`, its cosine and sine rounded to BF16.
//
// A token of the step is described by the columns the model computes for it: its attention entry
// (its row of the block tables), its position, its request's entry of the ring's pages, whether
// it belongs to a request at all (`live`), and the tokens of its request before and after it in
// the step (`leading`, `trailing`). A request's tokens are consecutive; at most four a request.
//
// `index_scores_kernel` scores every group a token sees, `relu`-summed over the index heads:
//
//   score[t, g] = Σ_h relu(index_query[t, h] · index_key[g])   for g < (position[t] + 1) / 4
//
// one block per request and 64 groups per tile, the request's queries (up to four tokens of four
// heads) one 16-row MMA operand. Groups past a token's visible ones score −inf; groups past the
// request's last token's are not written.

#pragma once

namespace qsa {

/// What `prepare_kernel` reads and writes; pointers into device memory.
struct Prepare {
    const bf16* projected;
    const bf16* q_norm;
    const bf16* k_norm;
    const bf16* index_q_norm;
    const bf16* index_k_norm;
    const float* inv_freq;
    // The step's per-token columns.
    const int* position;
    const uint32_t* entry;
    const uint32_t* state_entry;
    const uint8_t* live;
    const int* leading;
    const int* trailing;
    int tokens;
    // Outputs of every token row.
    // The queries: BF16 for a BF16 cache, E4M3 (rounded from BF16) for an E4M3 cache, whose
    // attention multiplies E4M3 operands.
    void* query;
    bool query_fp8;
    bf16* index_query;
    bf16* key;
    bf16* value;
    // A BF16 cache the step writes directly (null for a cache the runtime's write keeps, an E4M3
    // one): each token's key and value row at its slot (`slots`), in blocks `cache_stride`
    // elements apart of `page` positions, the blocks' written flags raised.
    bf16* cache_keys;
    bf16* cache_values;
    int64_t cache_stride;
    int page;
    uint8_t* key_written;
    uint8_t* value_written;
    // The layer's index keys: `[blocks, groups_per_block, 128]` at `index_stride` elements a
    // block, through `index_tables` (`[rows, index_width]` U32), the block's written flag raised.
    bf16* index_keys;
    int64_t index_stride;
    int groups_per_block;
    const uint32_t* index_tables;
    int index_width;
    uint8_t* index_written;
    // The cache slot of each token, `-1` for a token that writes none.
    const int64_t* slots;
    // The ring: the arena's element views of its two fields, each request's page of each as a
    // byte offset (−1 for none), and each token's pages of a verification (null outside one).
    bf16* ring_keys;
    int* ring_positions;
    const int64_t* ring_key_pages;
    const int64_t* ring_position_pages;
    const int64_t* token_key_pages;
    const int64_t* token_position_pages;
    const uint32_t* ring_override;
    int capacity;
    int lanes;
    int axes;
};

/// The largest ring a request keeps.
constexpr int RING_ROWS = 8;
/// Columns of the projected row: the key after the rank's heads' `[q | gate]` pairs, the value,
/// the index queries, the raw index key.
constexpr int KEY_COLUMN = HEADS * 2 * HD, VALUE_COLUMN = KEY_COLUMN + HD,
              INDEX_COLUMN = VALUE_COLUMN + HD, RAW_COLUMN = INDEX_COLUMN + 4 * ID;
static_assert(RAW_COLUMN + ID == QKV, "the projected row's columns");

/// The warps of a token row's block of `prepare_kernel`: a query head's each, the key's with the
/// value's, then an index head's each (eleven at six heads, eight at three).
constexpr int KEY_WARP = HEADS, INDEX_WARP = HEADS + 1, PREPARE_WARPS = HEADS + 5;
constexpr int PREPARE_THREADS = 32 * PREPARE_WARPS;

/// cos and sin of `position` for channel `lane` (and `lane + 32`), rounded to BF16.
__device__ __forceinline__ void rotation(int64_t position, float frequency, float& co, float& si) {
    float c, s;
    sincosf(float(position) * frequency, &s, &c);
    co = float(__float2bfloat16_rn(c));
    si = float(__float2bfloat16_rn(s));
}

/// RMSNorm (centred gain) of `v`, a warp's 32 · J channels at `lane + 32 j`, then the rotation of
/// channels `lane` and `lane + 32`, each rounded to BF16 as the reference rounds them.
template<int J>
__device__ __forceinline__ void norm_rotate(float* v, const float* gain, float co, float si) {
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < J; ++j) ss = fmaf(v[j], v[j], ss);
    float inv = rsqrtf(warp_sum(ss) * (1.f / (32 * J)) + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < J; ++j) v[j] = float(__float2bfloat16_rn(v[j] * inv * (1.f + gain[j])));
    float a = v[0], c = v[1];
    v[0] = a * co - c * si;
    v[1] = c * co + a * si;
}

/// Coherent 32-bit global load: prevents `nvcc` from promoting reads of step-produced `const
/// uint32_t*` buffers inside a PDL kernel into non-coherent `ld.global.nc.u32` loads.
__device__ __forceinline__ uint32_t coherent_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

/// Coherent 64-bit global load for step-produced `const int64_t*` cache slots inside a PDL kernel.
__device__ __forceinline__ int64_t coherent_i64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

/// The request work of `prepare_kernel`: one warp for the request whose first token of the step
/// is `t`.
__device__ __forceinline__ void prepare_request(const Prepare& p, int t, int lane) {
    int n = min(p.trailing[t] + 1, min(4, p.tokens - t));
    int64_t first = p.position[t];
    uint32_t ring_idx = p.ring_override ? coherent_u32(p.ring_override + t) : coherent_u32(p.state_entry + t);
    int64_t page = p.ring_override ? p.token_key_pages[ring_idx] : p.ring_key_pages[ring_idx];
    int64_t position_page = p.ring_override ? p.token_position_pages[ring_idx] : p.ring_position_pages[ring_idx];
    int capacity = p.capacity;
    float gain[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) gain[j] = float(p.index_k_norm[lane + 32 * j]);
    float frequency = p.inv_freq[lane];

    // The ring as it stood before the step: every row's keys at this lane's channels, and this
    // lane's word of the coordinate rows.
    bf16 old_keys[RING_ROWS][4];
    int old_position = 0;
    const bf16* ring = page >= 0 ? p.ring_keys + page / int64_t(sizeof(bf16)) : nullptr;
    int* coordinates = position_page >= 0 ? p.ring_positions + position_page / int64_t(sizeof(int)) : nullptr;
    #pragma unroll
    for (int r = 0; r < RING_ROWS; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            old_keys[r][j] = r < capacity && ring ? ring[r * ID + lane + 32 * j] : __float2bfloat16_rn(0.f);
    if (coordinates && lane < capacity * p.lanes) old_position = coordinates[lane];

    const bf16* rows = p.projected + int64_t(t) * QKV + RAW_COLUMN;

    // The group the request's tokens complete, if one does: its last member at `last`.
    for (int u = 0; u < n; ++u) {
        int64_t last = first + u;
        if ((last + 1) % COMPRESS) continue;
        int64_t member0 = last - (COMPRESS - 1);
        float pooled[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x[COMPRESS];
            #pragma unroll
            for (int m = 0; m < COMPRESS; ++m) {
                int64_t at = member0 + m;
                x[m] = at >= first ? float(rows[(at - first) * QKV + lane + 32 * j])
                                   : float(old_keys[int(at % capacity)][j]);
            }
            pooled[j] = float(__float2bfloat16_rn((x[0] + x[1] + x[2] + x[3]) * .25f));
        }
        float co, si;
        rotation(member0, frequency, co, si);
        norm_rotate<4>(pooled, gain, co, si);
        int64_t group = last / COMPRESS;
        int64_t column = group / p.groups_per_block;
        bool writes = coherent_i64(p.slots + t + u) >= 0 && column < p.index_width;
        if (writes) {
            uint32_t block = coherent_u32(p.index_tables + int64_t(coherent_u32(p.entry + t)) * p.index_width + column);
            if (block != NO_BLOCK) {
                bf16* destination = p.index_keys + int64_t(block) * p.index_stride
                    + (group % p.groups_per_block) * ID;
                #pragma unroll
                for (int j = 0; j < 4; ++j) destination[lane + 32 * j] = __float2bfloat16_rn(pooled[j]);
                if (p.index_written && lane == 0) p.index_written[block] = 1;
            }
        }
    }
    // Every lane has read the ring before any lane overwrites it.
    __syncwarp();
    if (page < 0 || position_page < 0) return;

    // The ring keeps the request's last `capacity` raw keys and their rotary coordinates.
    bf16* live_keys = p.ring_keys + page / int64_t(sizeof(bf16));
    for (int u = 0; u < n; ++u) {
        if (p.trailing[t + u] >= capacity) continue;
        int64_t at = first + u;
        int r = int(at % capacity);
        #pragma unroll
        for (int j = 0; j < 4; ++j) live_keys[r * ID + lane + 32 * j] = rows[u * QKV + lane + 32 * j];
        if (lane < p.lanes) coordinates[r * p.lanes + lane] = lane < p.axes ? int(at) : 0;
    }

    // A verification keeps the ring after each token in that token's page: each row the latest
    // position at or before the token with the row's residue, from the step where the step holds
    // it and from the ring before the step otherwise.
    if (p.ring_override || !p.token_key_pages || !p.token_position_pages) return;
    for (int u = 0; u < n; ++u) {
        int64_t snapshot = p.token_key_pages[t + u], words_page = p.token_position_pages[t + u];
        if (snapshot < 0 || words_page < 0) continue;
        int64_t through = first + u;
        bf16* keys = p.ring_keys + snapshot / int64_t(sizeof(bf16));
        int* words = p.ring_positions + words_page / int64_t(sizeof(int));
        for (int r = 0; r < capacity; ++r) {
            int64_t at = through - ((through - r) % capacity + capacity) % capacity;
            bool stepped = at >= first;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                keys[r * ID + lane + 32 * j] = stepped ? rows[(at - first) * QKV + lane + 32 * j]
                                                       : old_keys[r][j];
        }
        if (lane < capacity * p.lanes) {
            int r = lane / p.lanes, word = lane % p.lanes;
            int64_t at = through - ((through - r) % capacity + capacity) % capacity;
            words[lane] = at >= first ? (word < p.axes ? int(at) : 0) : old_position;
        }
    }
}

/// Blocks `[0, rows)`: a token row each, `PREPARE_WARPS` warps (the rank's query heads, the key
/// with the value, four index heads). Blocks `[rows, 2 · rows)`: the request whose first token is the block's row
/// minus `rows`, one warp. Launched as a programmatic dependent of the projection: before the grid
/// dependency it reads only parameters (the norms' gains, the rotary frequencies) and writes
/// nothing; the step's columns (`live`, `leading`, `position`, ...), which an earlier kernel of the
/// step may still be writing when this one starts, and every output follow it.
template<bool Dependency>
__global__ __launch_bounds__(PREPARE_THREADS) void prepare_kernel(const Prepare p, int rows) {
    cudaTriggerProgrammaticLaunchCompletion();
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (blockIdx.x >= rows) {
        int t = blockIdx.x - rows;
        if (warp != 0 || t >= p.tokens) return;
        if constexpr (Dependency) cudaGridDependencySynchronize();
        if (!p.live[t] || p.leading[t] != 0) return;
        prepare_request(p, t, lane);
        return;
    }
    // The warp's gains: a query head's eight (warps below `KEY_WARP`), the key's eight
    // (`KEY_WARP`), an index head's four (the four from `INDEX_WARP`).
    const bf16* weight = warp < KEY_WARP ? p.q_norm : warp == KEY_WARP ? p.k_norm : p.index_q_norm;
    float gain[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        gain[j] = j < 4 || warp < INDEX_WARP ? float(weight[lane + 32 * j]) : 0.f;
    float frequency = p.inv_freq[lane];
    if constexpr (Dependency) cudaGridDependencySynchronize();
    int64_t row = blockIdx.x;
    bool live = row < p.tokens && p.live[row];
    if (!live) {
        // A row of no request: zeros, so nothing downstream reads unwritten memory.
        if (warp < KEY_WARP)
            for (int d = lane; d < HD; d += 32) {
                if (p.query_fp8) reinterpret_cast<fp8*>(p.query)[(row * HEADS + warp) * HD + d] = fp8(0.f);
                else reinterpret_cast<bf16*>(p.query)[(row * HEADS + warp) * HD + d] = __float2bfloat16_rn(0.f);
            }
        else if (warp == KEY_WARP && !p.cache_keys)
            for (int d = lane; d < HD; d += 32) {
                p.key[row * HD + d] = __float2bfloat16_rn(0.f);
                p.value[row * HD + d] = __float2bfloat16_rn(0.f);
            }
        else if (warp >= INDEX_WARP)
            for (int d = lane; d < ID; d += 32)
                p.index_query[(row * 4 + warp - INDEX_WARP) * ID + d] = __float2bfloat16_rn(0.f);
        return;
    }
    int64_t position = p.position[row];
    float co, si;
    rotation(position, frequency, co, si);
    if (warp >= INDEX_WARP) {
        int head = warp - INDEX_WARP;
        const bf16* raw = p.projected + row * QKV + INDEX_COLUMN + head * ID;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = float(raw[lane + 32 * j]);
        norm_rotate<4>(v, gain, co, si);
        bf16* destination = p.index_query + (row * 4 + head) * ID;
        #pragma unroll
        for (int j = 0; j < 4; ++j) destination[lane + 32 * j] = __float2bfloat16_rn(v[j]);
        return;
    }
    // A query head, or the key with the value: RMSNorm, rotation.
    const bf16* raw = p.projected + row * QKV + (warp < KEY_WARP ? warp * 512 : KEY_COLUMN);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = float(raw[lane + 32 * j]);
    norm_rotate<8>(v, gain, co, si);
    if (warp < KEY_WARP) {
        if (p.query_fp8) {
            fp8* destination = reinterpret_cast<fp8*>(p.query) + (row * HEADS + warp) * HD;
            #pragma unroll
            for (int j = 0; j < 8; ++j) destination[lane + 32 * j] = fp8(float(__float2bfloat16_rn(v[j])));
        } else {
            bf16* destination = reinterpret_cast<bf16*>(p.query) + (row * HEADS + warp) * HD;
            #pragma unroll
            for (int j = 0; j < 8; ++j) destination[lane + 32 * j] = __float2bfloat16_rn(v[j]);
        }
    } else {
        const bf16* value = p.projected + row * QKV + VALUE_COLUMN;
        int64_t slot = coherent_i64(p.slots + row);
        bf16* key_row = p.key + row * HD;
        bf16* value_row = p.value + row * HD;
        if (p.cache_keys) {
            if (slot < 0) return;
            int64_t block = slot / int64_t(p.page);
            int64_t at = block * p.cache_stride + (slot % int64_t(p.page)) * HD;
            key_row = p.cache_keys + at;
            value_row = p.cache_values + at;
            if (lane == 0) {
                if (p.key_written) p.key_written[block] = 1;
                if (p.value_written) p.value_written[block] = 1;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + 32 * j;
            key_row[d] = __float2bfloat16_rn(v[j]);
            value_row[d] = value[d];
        }
    }
}

/// What `index_scores_kernel` reads and writes.
struct Scores {
    const bf16* index_query;
    const bf16* index_keys;
    int64_t index_stride;
    int groups_per_block;
    const uint32_t* index_tables;
    int index_width;
    const int* position;
    const uint32_t* entry;
    const uint8_t* live;
    const int* leading;
    const int* trailing;
    int tokens;
    float* scores;
    int64_t columns;
    int row_start;
    int row_end;
};

/// Rows of the shared tiles, in BF16 elements: 128 channels and 8 of padding, so the rows of a
/// matrix fragment fall in distinct banks.
constexpr int SCORE_STRIDE = 136;

__device__ __forceinline__ void copy_async16(void* destination, const void* source, bool valid) {
    uint32_t address = uint32_t(__cvta_generic_to_shared(destination));
    int bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(address), "l"(source), "r"(bytes) : "memory");
}

/// Dynamic shared memory size for the 3-stage `groups_per_block == 16` index-scores fast path:
/// 16 query rows (4,352 B rounded to 4,480 B) plus three 64-group key stages (3 × 17,408 B).
constexpr int INDEX_GPB16_SMEM = 4480 + 3 * 64 * SCORE_STRIDE * int(sizeof(bf16));

/// 3-stage `cp.async.cg` index-scores fast path for `groups_per_block == 16` (`page == 64`):
/// holds all 8 K-slices of the 16 query rows in registers (eliminating per-tile query SMEM loads
/// and local stack spills), hoists the 4 page-table loads per 64-group tile, overlaps 3 HBM key
/// stages with MMA, streams scores via `st.global.cs.v2.f32`, and defers programmatic launch
/// completion until tile streaming finishes so `histogram_select` does not steal SM residency.
__global__ __launch_bounds__(128, 4) void index_scores_gpb16_kernel(const Scores s) {
    extern __shared__ __align__(128) uint8_t index_gpb16_smem[];
    bf16* queries = reinterpret_cast<bf16*>(index_gpb16_smem);
    bf16* keys_base = reinterpret_cast<bf16*>(index_gpb16_smem + 4480);

    const int base_t = s.row_start > 3 ? s.row_start - 3 : 0;
    const int t = base_t + int(blockIdx.x);
    if (t >= s.row_end || t >= s.tokens) return;
    // A programmatic dependent: step columns (`live`, `leading`, `trailing`, `position`, `entry`)
    // and index queries/keys are read only after the dependency wait.
    cudaGridDependencySynchronize();
    if (!s.live[t] || s.leading[t] != 0) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int n = min(s.trailing[t] + 1, min(4, s.tokens - t));
    if (t + n <= s.row_start) return;
    const int64_t first = s.position[t];
    const int64_t visible_last = (first + n) / COMPRESS;
    const int64_t base0 = int64_t(blockIdx.y) * 64;
    if (base0 >= visible_last) return;
    const uint32_t* table = s.index_tables + int64_t(s.entry[t]) * s.index_width;

    // Issue query loads first (oldest `cp.async` group).
    for (int i = tid; i < 16 * 16; i += 128) {
        int row = i >> 4, chunk = i & 15;
        bool valid = row < n * 4;
        copy_async16(queries + row * SCORE_STRIDE + chunk * 8,
            s.index_query + (int64_t(t) * 4 + (valid ? row : 0)) * ID + chunk * 8, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    const int chunk = tid & 15;
    const int r0 = tid >> 4;
    const int64_t stride = int64_t(gridDim.y) * 64;
    const int64_t num_tiles = (visible_last - base0 + stride - 1) / stride;

    auto issue_keys = [&](int st, int64_t base) {
        bf16* dst = keys_base + st * (64 * SCORE_STRIDE);
        const int64_t b0 = base >> 4;
        uint32_t blk[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            blk[q] = (base + q * 16 < visible_last) ? table[b0 + q] : NO_BLOCK;
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int row = r0 + it * 8;
            const int64_t group = base + row;
            const uint32_t block = group < visible_last ? blk[row >> 4] : NO_BLOCK;
            const bool valid = block != NO_BLOCK;
            const bf16* source = s.index_keys;
            if (valid)
                source += int64_t(block) * s.index_stride + (row & 15) * ID + chunk * 8;
            copy_async16(dst + row * SCORE_STRIDE + chunk * 8, source, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Prime up to 3 key stages while waiting only for the query group behind them.
    const int prime = num_tiles < 3 ? int(num_tiles) : 3;
    for (int st = 0; st < prime; ++st) {
        issue_keys(st, base0 + int64_t(st) * stride);
    }
    if (prime == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else if (prime == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else asm volatile("cp.async.wait_group 3;" ::: "memory");
    __syncthreads();

    // Load all 8 K-slices of the 16 query rows into registers once per CTA.
    unsigned qa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k = ks * 16;
        uint32_t query_address = uint32_t(__cvta_generic_to_shared(
            queries + (lane % 16) * SCORE_STRIDE + k + (lane / 16) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(qa[ks][0]), "=r"(qa[ks][1]), "=r"(qa[ks][2]), "=r"(qa[ks][3])
            : "r"(query_address));
    }

    int in_flight = prime;
    for (int64_t iter = 0; iter < num_tiles; ++iter) {
        const int st = int(iter % 3);
        const int64_t base = base0 + iter * stride;
        const int wait_n = in_flight - 1;
        if (wait_n == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else if (wait_n == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        --in_flight;

        const bf16* cur_keys = keys_base + st * (64 * SCORE_STRIDE);
        float accum[2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k = ks * 16;
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                int key_row = warp * 16 + part * 8 + (lane & 7);
                unsigned b0, b1;
                uint32_t key_address = uint32_t(__cvta_generic_to_shared(
                    cur_keys + key_row * SCORE_STRIDE + k + ((lane >> 3) & 1) * 8));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(key_address));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(accum[part][0]), "+f"(accum[part][1]),
                      "+f"(accum[part][2]), "+f"(accum[part][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]),
                      "r"(b0), "r"(b1));
            }
        }
        // Release stage `st` for the next tile immediately after consuming `cur_keys`.
        const int64_t next_iter = iter + 3;
        if (next_iter < num_tiles) {
            __syncthreads();
            issue_keys(st, base0 + next_iter * stride);
            ++in_flight;
        }

        // Reduce the 4 index heads of each token and stream scores to HBM (`st.global.cs`).
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float pair[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(accum[part][half * 2 + j], 0.f);
                    float h1 = __shfl_down_sync(0xffffffff, v, 4, 16);
                    float h2 = __shfl_down_sync(0xffffffff, v, 8, 16);
                    float h3 = __shfl_down_sync(0xffffffff, v, 12, 16);
                    pair[j] = ((v + h1) + h2) + h3;
                }
                int u = (lane >> 4) + half * 2;
                int64_t group = base + warp * 16 + part * 8 + (lane & 3) * 2;
                if ((lane & 15) < 4 && u < n && group < visible_last) {
                    int64_t visible = (first + u + 1) / COMPRESS;
                    float* row = s.scores + int64_t(t + u) * s.columns;
                    float s0 = group < visible ? pair[0] : -CUDART_INF_F;
                    if (group + 1 < visible_last) {
                        float s1 = group + 1 < visible ? pair[1] : -CUDART_INF_F;
                        if ((reinterpret_cast<uintptr_t>(row + group) & 7u) == 0u) {
                            asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};"
                                :: "l"(row + group), "f"(s0), "f"(s1) : "memory");
                        } else {
                            row[group] = s0;
                            row[group + 1] = s1;
                        }
                    } else {
                        row[group] = s0;
                    }
                }
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

__global__ __launch_bounds__(128) void index_scores_kernel(const Scores s) {
    __shared__ __align__(128) bf16 queries[16 * SCORE_STRIDE];
    __shared__ __align__(128) bf16 keys[2][64 * SCORE_STRIDE];
    const int base_t = s.row_start > 3 ? s.row_start - 3 : 0;
    const int t = base_t + int(blockIdx.x);
    if (t >= s.row_end || t >= s.tokens) return;
    // A programmatic dependent: the step's columns (`live`, `leading`, `trailing`, `position`,
    // `entry`), like the index queries and keys, are read after the dependency wait.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if (!s.live[t] || s.leading[t] != 0) return;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int n = min(s.trailing[t] + 1, min(4, s.tokens - t));
    if (t + n <= s.row_start) return;
    int64_t first = s.position[t];
    int64_t visible_last = (first + n) / COMPRESS;   // the groups the request's last token sees
    const int64_t base0 = int64_t(blockIdx.y) * 64;
    if (base0 >= visible_last) return;
    const uint32_t* table = s.index_tables + int64_t(s.entry[t]) * s.index_width;

    // The request's queries: row `4 u + h` is token `t + u`'s head `h`; rows past its tokens zero.
    for (int i = threadIdx.x; i < 16 * 16; i += 128) {
        int row = i / 16, chunk = i % 16;
        bool valid = row < n * 4;
        copy_async16(queries + row * SCORE_STRIDE + chunk * 8,
            s.index_query + (int64_t(t) * 4 + (valid ? row : 0)) * ID + chunk * 8, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    // Helper to issue one 64-group tile of index keys into shared stage `dst`.
    auto issue_keys = [&](bf16* dst, int64_t base) {
        #pragma unroll
        for (int i = threadIdx.x; i < 64 * 16; i += 128) {
            int row = i / 16, chunk = i % 16;
            int64_t group = base + row;
            uint32_t block = group < visible_last ? table[group / s.groups_per_block] : NO_BLOCK;
            bool valid = block != NO_BLOCK;
            const bf16* source = s.index_keys;
            if (valid)
                source += int64_t(block) * s.index_stride + (group % s.groups_per_block) * ID + chunk * 8;
            copy_async16(dst + row * SCORE_STRIDE + chunk * 8, source, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Double-buffered 2-stage cp.async pipeline overlapping HBM key loads with MMA + stores.
    const int64_t stride = int64_t(gridDim.y) * 64;
    issue_keys(keys[0], base0);
    int stage = 0;

    for (int64_t base = base0; base < visible_last; base += stride) {
        const int64_t next_base = base + stride;
        const bool has_next = next_base < visible_last;
        if (has_next) {
            issue_keys(keys[1 - stage], next_base);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const bf16* cur_keys = keys[stage];
        float accum[2][4] = {};
        #pragma unroll
        for (int k = 0; k < ID; k += 16) {
            unsigned a0, a1, a2, a3;
            uint32_t query_address = uint32_t(__cvta_generic_to_shared(
                queries + (lane % 16) * SCORE_STRIDE + k + (lane / 16) * 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(query_address));
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                int key_row = warp * 16 + part * 8 + lane % 8;
                unsigned b0, b1;
                uint32_t key_address = uint32_t(__cvta_generic_to_shared(
                    cur_keys + key_row * SCORE_STRIDE + k + ((lane / 8) % 2) * 8));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(key_address));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(accum[part][0]), "+f"(accum[part][1]),
                      "+f"(accum[part][2]), "+f"(accum[part][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        // A fragment row is `4 u + h`: the four heads of token `u` are four rows, summed by
        // shuffles over lanes four apart.
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float pair[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(accum[part][half * 2 + j], 0.f);
                    float h1 = __shfl_down_sync(0xffffffff, v, 4, 16);
                    float h2 = __shfl_down_sync(0xffffffff, v, 8, 16);
                    float h3 = __shfl_down_sync(0xffffffff, v, 12, 16);
                    pair[j] = ((v + h1) + h2) + h3;
                }
                int u = lane / 16 + half * 2;
                int64_t group = base + warp * 16 + part * 8 + (lane % 4) * 2;
                if (lane % 16 < 4 && u < n && group < visible_last) {
                    int64_t visible = (first + u + 1) / COMPRESS;
                    float* row = s.scores + int64_t(t + u) * s.columns;
                    float s0 = group < visible ? pair[0] : -CUDART_INF_F;
                    if (group + 1 < visible_last) {
                        float s1 = group + 1 < visible ? pair[1] : -CUDART_INF_F;
                        if ((reinterpret_cast<uintptr_t>(row + group) & 7u) == 0u) {
                            *reinterpret_cast<float2*>(row + group) = make_float2(s0, s1);
                        } else {
                            row[group] = s0;
                            row[group + 1] = s1;
                        }
                    } else {
                        row[group] = s0;
                    }
                }
            }
        }
        if (has_next) {
            __syncthreads();
            stage ^= 1;
        }
    }
}

}  // namespace qsa
