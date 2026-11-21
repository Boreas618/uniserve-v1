# Expert parallelism

Mixture-of-experts models can shard their routed experts across GPUs. EvoServe supports three deployments: schedulers that shard the experts among themselves and exchange tokens at every expert layer, the tensor-parallel ranks of each scheduler sharding its experts among themselves without exchanging tokens, and dedicated expert workers that hold the experts while attention workers route tokens to them.

## Schedulers sharing their experts

```toml
# qwen3-moe/Cargo.toml
[package]
name = "qwen3-moe"
version = "0.1.0"
edition = "2024"

[package.metadata.evoserve]
model = "Qwen/Qwen3-30B-A3B"
served_model_name = "qwen3-moe"
data_parallel_size = 2

[package.metadata.evoserve.moe_config]
expert_parallel = true
```

```bash
CUDA_VISIBLE_DEVICES=0,1 evoserve serve qwen3-moe
```

The packages below state their options the same way, under `[package.metadata.evoserve]` of the crate's `Cargo.toml` ([Configuration](configuration.md#package)); each block shows that table's options.

Every scheduler keeps its own KV cache and attention, and its worker holds `1 / N` of each layer's routed experts. The schedulers run every expert layer together: before each forward, their workers agree over a host connection on which scheduler's batch runs and on the step's per-scheduler token capacity, and every other worker joins the step without tokens of its own, so its experts serve the tokens routed to them. A worker that is idle keeps joining. Schedulers sharing their experts each run one one-rank worker group.

At every routed layer each worker dispatches its tokens' rows to the workers that hold their experts, computes its experts over the rows it received with the same kernels that compute experts a rank holds without exchanging, and combines the sums back to the workers the rows came from. The dispatch and the combine are the base's collectives along the expert axis; the expert computation between them is the kernel package's. The base chooses the transport once from the deployment's shape:

| Transport | Data flow | Requirements |
| --- | --- | --- |
| `alltoall` | FlashInfer's NVLink all-to-all: every worker maps every worker's workspace and moves rows with plain stores and loads | NVLink peers (MNNVL fabric or peer storage); no attention ranks |
| `deepep` | DeepEP's elastic dispatch and combine | Dedicated expert workers |

A worker that joins a step without tokens of its own runs the forward of one row that holds no token: the row writes no cache entry and sends no route, and the worker's experts compute the rows the other workers route to them.

Each step's capacity is the smallest power of two (or the batch token bound) that holds the largest participating batch, so startup captures every graph shape at every capacity that can hold it; this lengthens startup in proportion to the number of capacities. Different peer batches change the expert kernels' batching and can change floating-point rounding.

## Tensor-parallel ranks sharing their experts

```toml
model = "Qwen/Qwen3-30B-A3B"
served_model_name = "qwen3-moe"
tensor_parallel_size = 4

[moe_config]
expert_parallel = true
```

Without dedicated expert workers and without schedulers of one rank each, expert parallelism shards the experts over the ranks of each scheduler's tensor-parallel worker group: attention and the other layers stay tensor-parallel, and rank `r` of `P` keeps the whole experts `[r * E / P, (r + 1) * E / P)` of every layer, at their full intermediate width, instead of `1 / P` of every expert's channels. The ranks hold every token of the batch, so no exchange moves tokens: each runs its experts over all of them, routes to the other ranks' experts contributing nothing, and the group sums the ranks' outputs with the all-reduce that sums tensor-parallel expert shards. The key/value cache is laid out as the same group's without the flag, and the shards of a calibrated NVFP4 checkpoint's experts are read whole, unpadded.

```toml
model = "Qwen/Qwen3-30B-A3B"
served_model_name = "qwen3-moe"
tensor_parallel_size = 2
data_parallel_size = 2

[moe_config]
expert_parallel = true
```

Several such schedulers exchange nothing with each other, so they are independent replicas, each an engine of its own as without the flag, and each shards its experts over its own tensor-parallel ranks: `tensor_parallel_size = 2` with `data_parallel_size = 2` runs two replicas of two ranks, each rank holding half the experts. A deployment layout's tensor-parallel groups shard their experts the same way; a group split over pipeline stages or sequence members has no tensor-parallel ranks to shard the experts over and is refused with the flag.

## Dedicated expert workers

A deployment layout places attention and experts on different workers:

```toml
model = "Qwen/Qwen3-30B-A3B"

[moe_config]
expert_parallel = true

[[worker_groups]]
id = "attention"
ranks = ["cuda:0"]
queue_depth = 2

[worker_groups.blocks.model]

[[worker_groups]]
id = "experts"
role = "experts"
ranks = ["cuda:1"]
queue_depth = 2
```

Attention ranks hold no routed-expert weights; expert ranks hold every routed expert, partitioned among themselves, and own no request state. Dedicated expert workers run over `deepep`. The package `configs/afd/qwen3_moe` places a tensor-parallel attention group on its first host and two expert workers on its second; its `hosts` name the hosts it serves on.

## Microbatches

The deployment's runner may cut a step of an expert union into microbatches (`evoserve::schedule::Bucket::microbatches`, which `warm_up` returns for each shape): the built-in runner runs every shape whole until an end-to-end measurement of the cut (`tools/cases/microbatches/measure.sh`) shows it gains, and a deployment cuts each decode or verification shape of at least `rows` rows into two with `graph_runner::register_split(rows)` (`u32::MAX` cuts none). The base cuts such a step's rows into consecutive parts and runs the model's forward once a part, under one captured graph per shape: each part's work is a branch of the graph of its own, and the graph orders the branches so that the parts' computations run one at a time in turn and their collectives one at a time in turn, an exchange's dispatch and combine with the experts between them holding the transport for one part, so one part's exchange runs while another part computes. Every rank of the union orders the same launches alike, so each exchange meets its peers' same exchange. A step is cut only when every member with rows of its own asks for the same count; otherwise every member runs it whole, and a member that joins (an expert rank, or a member without a batch) runs its join once a part. A step executed now rather than replayed runs its parts one after another.
