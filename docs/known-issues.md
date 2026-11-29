# Known issues

Defects observed in the platforms EvoServe runs on, the conditions under which they appear, and how EvoServe avoids them. Each entry states what was observed, not a model of the vendor component's internals.

## Batched copies with a host end

**Platform.** NVIDIA GB200, NVIDIA open kernel module 580.82.07, GPU firmware 580.82.07, video BIOS 97.00.b9.00.99, CUDA 13.0 driver API, Linux 6.8 on aarch64 with 64 KiB pages.

**What is observed.** A serving engine that issues `cuMemcpyBatchAsync_v2` with a host end on every step loses its device contexts:

- The kernel log records Xid 31 on several GPUs within a second: `MMU Fault: ENGINE GR_HOST0 HUBCLIENT_ESC0 faulted @ 0x2_xxx00000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ`, at 2 MiB-aligned GPU virtual addresses between 8 and 9 GiB.
- Every context of the process then reports `CUDA_ERROR_LAUNCH_FAILED` as its sticky error.
- Each faulting address lies inside one of the driver's own host-memory mappings of the process: the shared `/dev/zero` mappings the driver places from 8 GiB of the address space. Those mappings stay mapped on the CPU side until the process exits.
- None of the faulting addresses is an allocation the process made with `cuMemHostAlloc` or `cuMemHostRegister`. The process freed or unregistered none of its page-locked memory before the fault.

The fault appears both with pageable sources read during the call (`CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL`) and with page-locked sources read in stream order (`CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`).

**Conditions.**

- Four GPUs serve one tensor-parallel model with CUDA graphs, NCCL collectives, a virtual-memory-managed arena and CUPTI activity records subscribed.
- With a batched host-to-device copy of a few hundred scattered ranges on every step, the first fault comes about one minute into serving.
- With only a few batched host copies per step, faults are rarer. They come within seconds to minutes under Nsight Systems with CUDA graph node tracing.
- A standalone program that issues the same batched page-locked copies on four GPUs ran 180 s with no fault, both with and without CUPTI activity records.

**How EvoServe avoids it.** EvoServe submits copies through the driver's batched calls only when both ends of a copy are device storage. Every copy names its ends by leases (`platform::Lease`), and each lease states the kind of memory it lends (`platform::Memory`), set by the owner that minted it, so the submission follows from the ends themselves:

- both ends `Memory::Device`: batched (`platform::CopyBatch`, `platform::PitchedBatch`);
- an end `Memory::PageLocked` (pinned or registered host memory, the Transfer Server's host storage included): one `cuMemcpyAsync` per copy, or one `cuMemcpy2DAsync_v2` per layer of a pitched copy, read in stream order;
- pageable host memory: one call per copy (`platform::copy_from_host`, `platform::copy_to_host`), staged or completed during the call; it never enters a batch.

The batched three-dimensional call (`cuMemcpy3DBatchAsync_v2`) follows the same rule. Its fault with a host end was not observed separately.
