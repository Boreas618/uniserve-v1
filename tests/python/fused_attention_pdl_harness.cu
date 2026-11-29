// The host program of tests/python/test_fused_attention_pdl_cuda.py: a predecessor that releases
// its dependents at once and writes the slots 50 us later, the fused rope/KV stage launched behind
// it with and without programmatic dependent launch, and a byte comparison of everything the
// stage writes. Exit status 0 when every launch with PDL wrote what the serial launch wrote, 1
// when one did not, 2 on a CUDA error.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "fused_attention.cu"

#define CHECK(call)                                                                \
  do {                                                                             \
    cudaError_t status = (call);                                                   \
    if (status != cudaSuccess) {                                                   \
      std::printf("CUDA error %s at line %d\n", cudaGetErrorString(status), __LINE__); \
      return 2;                                                                    \
    }                                                                              \
  } while (0)

// Qwen3.6-35B-A3B at tensor parallel 4, one rank: 16 / 4 query heads, its KV head, 256 dims.
constexpr int TOKENS = 32;
constexpr int Q_HEADS = 4;
constexpr int KV_HEADS = 1;
constexpr int DIM = 256;
constexpr int PAIRS = 32;
constexpr int PAGE = 64;
constexpr int PAGES = 8;
// The slots the buffer holds before the predecessor writes: in range, four pages away.
constexpr unsigned STALE_PAGES = 4;

__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Releases its dependents first, then writes token `i`'s slot `i` after `delay_ns`.
__global__ void late_slots(uint32_t* slots, int tokens, unsigned long long delay_ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned long long start = now_ns();
  while (now_ns() - start < delay_ns) {
    __nanosleep(1000);
  }
  for (int i = threadIdx.x; i < tokens; i += blockDim.x) {
    slots[i] = static_cast<uint32_t>(i);
  }
}

struct Buffers {
  __nv_bfloat16 *query, *key, *value, *q_weight, *k_weight, *staged_q, *key_cache, *value_cache;
  float *cos, *sin;
  uint32_t *queries, *slots;
  uint8_t *key_written, *value_written;
};

static size_t cache_elements() { return static_cast<size_t>(PAGES) * PAGE * KV_HEADS * DIM; }

// One run: stale slots, the predecessor, then the stage (with PDL when `pdl`); returns the bytes
// the stage wrote, staged queries, both caches and both written-flag columns.
static int run(const Buffers& b, bool pdl, std::vector<unsigned char>* written) {
  std::vector<uint32_t> stale(TOKENS);
  for (int i = 0; i < TOKENS; ++i) stale[i] = static_cast<uint32_t>(i + STALE_PAGES * PAGE);
  CHECK(cudaMemcpy(b.slots, stale.data(), TOKENS * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(b.staged_q, 0, TOKENS * Q_HEADS * DIM * sizeof(__nv_bfloat16)));
  CHECK(cudaMemset(b.key_cache, 0, cache_elements() * sizeof(__nv_bfloat16)));
  CHECK(cudaMemset(b.value_cache, 0, cache_elements() * sizeof(__nv_bfloat16)));
  CHECK(cudaMemset(b.key_written, 0, PAGES));
  CHECK(cudaMemset(b.value_written, 0, PAGES));
  CHECK(cudaDeviceSynchronize());

  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  late_slots<<<1, 32, 0, stream>>>(b.slots, TOKENS, 50000ull);
  CHECK(cudaGetLastError());

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(TOKENS, Q_HEADS + KV_HEADS, 1);
  config.blockDim = dim3(32, 1, 1);
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = pdl ? 1 : 0;
  const int64_t q_stride = Q_HEADS * DIM, kv_stride = KV_HEADS * DIM;
  const int64_t page_stride = static_cast<int64_t>(PAGE) * KV_HEADS * DIM;
  const int64_t pos_stride = KV_HEADS * DIM, head_stride = DIM;
  CHECK(cudaLaunchKernelEx(
      &config, evoserve_rope_kv_stage_256_bf16, b.query, b.key, b.value, b.q_weight, b.k_weight,
      b.cos, b.sin, b.queries, b.slots, b.staged_q, b.key_cache, b.value_cache, b.key_written,
      b.value_written, q_stride, kv_stride, kv_stride, page_stride, pos_stride, head_stride,
      Q_HEADS, KV_HEADS, DIM, PAIRS, PAGE, /*span=*/1, /*centred=*/1, 1e-6f));
  CHECK(cudaStreamSynchronize(stream));
  CHECK(cudaStreamDestroy(stream));

  const size_t parts[5] = {TOKENS * Q_HEADS * DIM * sizeof(__nv_bfloat16),
                           cache_elements() * sizeof(__nv_bfloat16),
                           cache_elements() * sizeof(__nv_bfloat16), PAGES, PAGES};
  const void* sources[5] = {b.staged_q, b.key_cache, b.value_cache, b.key_written,
                            b.value_written};
  written->clear();
  for (int p = 0; p < 5; ++p) {
    const size_t at = written->size();
    written->resize(at + parts[p]);
    CHECK(cudaMemcpy(written->data() + at, sources[p], parts[p], cudaMemcpyDeviceToHost));
  }
  return 0;
}

template <typename T>
static int upload(T** device, const std::vector<T>& host) {
  CHECK(cudaMalloc(device, host.size() * sizeof(T)));
  CHECK(cudaMemcpy(*device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return 0;
}

int main() {
  srand(7);
  const auto bf = [](float x) { return __float2bfloat16(x); };
  const auto noise = [] { return static_cast<float>(rand()) / RAND_MAX - 0.5f; };
  std::vector<__nv_bfloat16> query(TOKENS * Q_HEADS * DIM), key(TOKENS * KV_HEADS * DIM),
      value(TOKENS * KV_HEADS * DIM), q_weight(DIM), k_weight(DIM);
  for (auto& x : query) x = bf(noise());
  for (auto& x : key) x = bf(noise());
  for (auto& x : value) x = bf(noise());
  for (auto& x : q_weight) x = bf(0.1f * noise());
  for (auto& x : k_weight) x = bf(0.1f * noise());
  std::vector<float> cos(TOKENS * PAIRS), sin(TOKENS * PAIRS);
  for (int t = 0; t < TOKENS; ++t) {
    for (int p = 0; p < PAIRS; ++p) {
      const float angle = t * powf(10000.0f, -static_cast<float>(p) / PAIRS);
      cos[t * PAIRS + p] = cosf(angle);
      sin[t * PAIRS + p] = sinf(angle);
    }
  }

  Buffers b = {};
  if (upload(&b.query, query) || upload(&b.key, key) || upload(&b.value, value) ||
      upload(&b.q_weight, q_weight) || upload(&b.k_weight, k_weight) || upload(&b.cos, cos) ||
      upload(&b.sin, sin)) {
    return 2;
  }
  std::vector<uint32_t> queries(TOKENS, 1u);
  if (upload(&b.queries, queries)) return 2;
  CHECK(cudaMalloc(&b.slots, TOKENS * sizeof(uint32_t)));
  CHECK(cudaMalloc(&b.staged_q, TOKENS * Q_HEADS * DIM * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&b.key_cache, cache_elements() * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&b.value_cache, cache_elements() * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&b.key_written, PAGES));
  CHECK(cudaMalloc(&b.value_written, PAGES));

  std::vector<unsigned char> serial, dependent;
  if (run(b, /*pdl=*/false, &serial)) return 2;
  // Several launches: the race, when the stage reads early, shows on every one.
  for (int attempt = 0; attempt < 8; ++attempt) {
    if (run(b, /*pdl=*/true, &dependent)) return 2;
    size_t differing = 0;
    for (size_t i = 0; i < serial.size(); ++i) differing += serial[i] != dependent[i];
    if (differing != 0) {
      std::printf("launch %d with PDL wrote %zu bytes otherwise than after its predecessor\n",
                  attempt, differing);
      return 1;
    }
  }
  std::printf("every launch with PDL wrote what the serial launch wrote\n");
  return 0;
}
