# Architecture

HLSE (Humanity's Last Serving Engine) is a Rust serving system. Rust owns the control plane, the data plane and the numerical computation. No serving process carries a Python interpreter; Python appears only in the compile environment that compiles Triton, CuTe DSL and CUDA kernel sources ([The compile cache](#the-compile-cache)) and in the evaluation client.

This document states how a deployment is organized into processes and threads, how a request travels through them, what the numerical library supplies to models and what models supply to execution, and who owns storage. Operating a deployment is described in [docs/admin.md](admin.md) and its options in [docs/configuration.md](configuration.md).

- A **node** is one host of a deployment. A **main process** (engine process) is the `hlse engine` process of one node and one epoch.
- A **scheduler** schedules one data-parallel (DP) rank, one replica of the deployment; its **executor** numbers its batches per worker group and hands them to the group's workers.
- A **worker group** is the ranks that run one role's stages together; a **rank** is a member of a group; a **worker** is the thread that issues one device's work.
- An **epoch** is one engine build with its build configuration, executed; a **generation** is the set of modules an epoch's engines execute at a time ([Epochs](#epochs)).

## Principles

1. **Rust owns the control and data planes.** Requests, admission, slots, request progress, batch order, storage, streams, transfers and failure handling belong to Rust code that names no model: it dispatches by a model's capabilities, never by its identity.
2. **Core, backends and packages are three layers.** `hlse-core` (`core/`) holds pure state machines that implement `Machine` (`take`/`next`, with a Verus invariant and step relation), depends only on Verus's `vstd` and builtins (`serde` is an optional feature), and verifies in place (`tools/verification/scripts/verus_core.sh`, [the verification README](../tools/verification/README.md)). Backends (`backends/`) register native resources behind `#[interface]` objects. Every policy, protocol, processor, probe, model and kernel is a WebAssembly package executed inside the engine; the daemon executes no package code.
3. **A layout with two readers is defined once.** The batch a scheduler submits and a runner reads is one type (`engine::batch::Batch`), whose host columns the scheduler builds (`backends/engine/src/scheduler/rows.rs`) and the runner copies into its input tensors (`backends/engine/src/runner/step/columns.rs`).
4. **One thread issues a device.** Each device has one worker thread, the only issuer of work on that device's streams, so a stream's order is the order the worker took its jobs in.

## Processes

| Process | Role |
| --- | --- |
| `hlse serve` (supervisor shell) | One per node for the deployment's lifetime: the foreground process the operator started, whose process id the node is known by (`sdk/service/src/shell.rs`). It holds no state of the deployment. It is the child subreaper of everything below it, holds the write end of the lifeline every process of the node follows (each ends at once when the shell ended), starts the serving process as its child, and starts every engine and Storage Server child on the serving process's request, so each outlives the serving process that asked for it. It reaps such a process only when the serving process asks, since an unreaped process keeps its id and its session's from being reused while the serving process still ends that session, and reaps every other process that ends up its child at once. It forwards `SIGINT` and `SIGTERM` to the serving process and ends the way the serving process ended |
| `hlse serve` (daemon, the serving process) | The shell's child, the node's state-holding process. It holds the listening sockets, connection buffers (`Connections`) and the observation store, serves the deployment's storage on a thread of its own ([The Storage Server](#the-storage-server)), supervises the node's engine processes through their pidfds and claims their GPUs. It is replaced by handing its storage server (pre-copied while serving) and main-loop state with descriptors to a started successor process (`serve --succeed FD`), then passing shell supervision to it, after which the shell executes the same image in place of its own ([admin](admin.md#the-daemons-exec)). The leader's daemon (first entry of `hosts`) also accepts the other nodes, applies packages, routes requests, runs updates and holds each request's durable record: the request as last submitted with the tokens its engines committed and the positions its contexts reached (`RequestEvents`, `backends/daemon/src/leader/migration.rs`), from which the engine that serves next continues it |
| `hlse engine` (main process) | One per node per epoch, started from the daemon's image as `hlse engine --launch <fd>` by the shell on the daemon's request. It runs one scheduler per DP rank (on the node that schedules), one worker per local device, and the WebAssembly `Registry` that executes every package. Each scheduler is the backend of the verified serving machine (`hlse_core::serving::Serving`), which composes the request records of its requests' steps (`Requests`), their contexts (`Contexts`) and the step loop (`Scheduler`) |
| Transfer Server (`hlse storage-server child`) | One per node, which the shell starts from the daemon's image on the Storage Server's request; the Storage Server starts it again when it ends. Across a daemon succession it is handed over as a live handle without restarting (continuing on its started build until it restarts). It holds the CUDA contexts of copies between the storage the daemon holds, so a fault in a copy never ends the daemon ([Transfers](#transfers)) |
| Compile jobs (`hlse-compile`) | Python processes a main process starts while it prepares, each compiling one kernel module the compile cache lacks |

`hlse` (`cli/src/cli.rs`) is the one executable: `serve`, `engine` (hidden), `storage-server` and `stats`. A daemon starts every main process from its own image (`/proc/self/exe`), so engines run their daemon's build (`EngineConfig::executable`). A main process reads its whole launch (`EngineArgs`) from an inherited sealed memfd (`backends/daemon/src/engine/launch.rs`). A deployment of several nodes lists them in its package's `hosts`, leader first, and starts `hlse serve` with the same package on each; the leader's engines start once every node joined ([configuration](configuration.md#nodes)).

### The request interface

The leader's daemon and each engine exchange the request interface (`sdk/proto/src/request.proto`), spoken in a window of versions ([Interface versions](#interface-versions)).

- **Start.** The engine says hello with its window of the engine interface (`proto::ENGINE_INTERFACE`) and its build, then reports `Starting`, builds its modules, loads its kernels, captures its graphs and reports `Serving` (or `Parked` when its launch names an engine it succeeds, or `Failed`). Every HTTP response comes from a package an engine runs, so while no engine serves the node answers `503` with `Retry-After`. Submissions pass the leader's hold (`RequestHold`, `backends/daemon/src/engine/hold.rs`), which waits while no engine serves and fails them once none will.
- **Requests.** The leader chooses each request's replica by the deployment's schedule ([configuration](configuration.md#replicas)); the engine hands the tokenized request to that scheduler and responds `Accepted`, or ends it with `Rejected`. Events flow under a per-request credit window (`event_window`), so a slow client holds back only its own request. The lifecycle commands `Promote` and `Drain` travel on the process interface (`sdk/proto/src/process.proto`).
- **Migration.** An engine ends a token request it cannot finish with a `Migratable` event naming the cause (`MigrationCause`: `Drain`, `Loss`, `Transfer`, `Handoff`), and the leader's `Migrator` (`backends/daemon/src/leader/migration.rs`) submits it with its generated tokens to the engine that serves next. The request's record (tokens, seed, committed position) is the daemon's, so the next engine maps the blocks the buffer pool keeps under its keys, recomputes only the rest, and repeats its draws, which are keyed by seed and position; the client reads one uninterrupted stream.
- **Recompute preemption.** Admission reserves what a prompt takes, not what a request will generate. When the buffer pool answers a `Grow` with `Shortage`, the scheduler relieves it at once (`Scheduler::relieve`, `backends/engine/src/scheduler/serving/relief.rs`): the schedule's `preempt` names victims among cached blocks and running requests, and a preempted request gives back its pages, keeps its slot and is readmitted when its group has room (`Scheduler::readmit`), recomputing what the cache lost. A decode that cannot grow and has nothing to preempt ends with finish reason `cache_capacity`.
- **Media requests.** A video request is lowered by the model's processor into a media request whose calls are its positions; the scheduler asks the model's `next` for each call and forms it as a batch of one function (`backends/engine/src/scheduler/media.rs`). Condition media named by URL are fetched by the leader daemon ([configuration](configuration.md#media-component)), so the engine makes no network connection. Background video jobs are records of the leader daemon (`backends/daemon/src/leader/jobs.rs`) that outlive the engine and epoch computing them ([configuration](configuration.md#server_config)).
- **Video preemption.** A media request maps no snapshot, since its prompt features live in its ranks' buffers: a preempted, drained or migrated media request computes its calls again from its first and produces the same video.
- **Connections.** A package dials or listens (`hlse::base::connect`, `hlse::base::listen`) only through the leader's daemon, within `server_config.egress` ([admin](admin.md#listeners)).

### Epochs

An epoch's number keys its ranks' storage at the Storage Server. The daemon moves a deployment between configurations while it serves: `backends/daemon/src/updates/` decides what a change needs and runs one phase machine (`updates/update.rs`) whose phases end only on the engines' acknowledgements ([admin](admin.md#updates)). An update has two forms:

- **Generation.** A change of the modules an engine executes (root package, built-in packages, kernel sources, graph options) is prepared inside the serving engines: `Prepare` builds and loads it, captures again only the buckets whose launches changed and verifies a kernel change in the shadow sandbox ([admin](admin.md#the-shadow-sandbox)); `Switch` moves every scheduler at one batch boundary; after the trial `Commit` releases the previous generation or `Rollback` returns to it.
- **Epoch.** A change of the build, build configuration or checkpoint starts target engines beside the serving ones, which load, warm up and settle their memory (below), reserve their processes in the GPUs' quotas and state their regions' growth (`epoch::ready_promotion`) before they report `Parked`, so a target admits the moment it is promoted: `Promote` sends each target scheduler its regions' resizes, with the lease of each arena's ledger, and `Resume` behind them, and waits for the resizes' replies only once admission opened (`epoch::promote`); `Drain` then stops each serving engine at its next step boundary: it admits nothing more, and once its steps in flight landed each running request ends as migratable, lending its committed positions to its continuation on the target unless `update_config.in_flight = recompute`. Once drained, the previous epoch stays parked through the trial with its processes and everything they hold; a fault or the trial controller ([configuration](configuration.md#the-trial-controller)) rolls back to it by promoting it, as the switch promoted the targets, and drains the targets at their next step boundary the same way. Only an engine of it that exited is started again; when one does not start, the targets that still serve its replica go on serving it on the target epoch, unless the update failed on a wrong value a target computed ([admin](admin.md#a-rollback-whose-previous-engine-does-not-start-again)). The commit stops the previous epoch, its storage is retired and the target's KV cache grows into what that freed (`Grow`).

**Memory across an update.** No epoch keeps room for a successor, and no KV segment of the serving epoch is given back while a target instantiates. Before it measures that memory, the leader has every serving engine the update replaces end its shadow sandbox and waits until the sandbox's processes exited (`HoldShadow`), releasing the hold on every path out of the update but its commit. The leader lends the deployment's quota the device memory NVML shows free outside every quota at the update, the least over the deployment's GPUs (`leader::updates::lendable`), by raising the targets' fractions (`Predecessor::lent`) and stating the lend beside the serving engines' shares (`ResizeCache::lent`). A lend is the update's, never a KV cache's: each rank keeps it apart from its share (`binding::Rank::lent`), its warm process and graph pools may take it, and its cache grows only within its share, so the serving KV cache keeps its size through the update. A target loads, divides its GPUs and warms up in it, creating only its regions' fewest segments, and settles before it reports `Parked` (`epoch::settle_warm`): it instantiates its graphs, reserves its warm processes under its share with the lend beside the serving epoch's, and creates the segments its share holds past what it maps, none while the serving cache fills the share. A target the quota cannot hold asks the leader (`RoomAsk`, `RoomWanted` from a peer host), which refuses it: the target's start fails and the update is abandoned while the serving epoch serves on. A target of its predecessor's layout maps the predecessor's whole cache, sized beside the predecessor's warm process; the segments the two epochs share count in the quota until the commit's claim retires the predecessor's epoch, so the target holds the lend through the switch and the trial, and its first grow after that gives back the cache's tail past its share and states its share alone (`epoch::return_lend`). Every other path out of the update ends the serving engines' lend again. The previous epoch stays parked through the trial, and an epoch update hands every request over at one step boundary, so it refuses a `share` below 1. A start of no predecessor that maps the cache its lost engine left first gives back that cache's tail until its warm processes fit beside it; its regions hold no request before its promotion, and only such a recovery is given room by the leader. In steady state each GPU keeps out of its KV cache only the ranks' standing update room ([configuration](configuration.md#kv_cache_config)).

Nothing of the cache is handed over in bulk: the target learns the buffer pool's tables by `List`. Two epochs of one layout whose models lay pages out alike share their device regions. Each scheduler of the target learns the pool's catalogue before its engine reports `Parked` (`Scheduler::learn_catalogue`): every block the pool holds in its groups, the predecessor's included, so a new request's first admission on the target maps a prefix the predecessor cached as deep as the predecessor would, and no request waits for a listing. Once the target's first grow after the commit returned the lend, the predecessor's storage is retired and it publishes nothing more: each scheduler then learns the catalogue again with no request waiting, which adds the blocks the predecessor committed while it drained and forgets those it evicted. The line `the scheduler learned the buffer pool's catalogue` states each listing's blocks and how long it took. A drained request's continuation is admitted on the target as a new request naming its lend, and lists the pool for its own committed blocks as it arrives. Where the regions are shared it finds its committed full blocks by key and imports from the lend, as one step, only what lies past them: the partial last block and the state of each overwritten context (a recurrent layer's live value and the checkpoint its step's commit publishes); an epoch of another layout imports every lent position into its own regions. Sampling is keyed by the request's seed and position, so the continuation draws at each position what the predecessor would have drawn there; draft tokens not yet verified are not lent, so the target's first step of the request commits one token. With `update_config.in_flight = recompute` nothing is lent and the continuation recomputes from its tokens.

### The channel

An epoch whose worker groups span hosts runs one main process per host: the scheduler node's, which holds rank 0 and the schedulers, and a peer on every other host. They exchange the messages of `backends/engine/src/executor/messages.rs` over one stream connection per peer (`backends/engine/src/executor/peers.rs`); an epoch on one host has no channel.

- **Start.** The leader starts every process of the epoch together (`EngineControl::start_world`). Each peer registers before it loads anything (`PeerRegistration`); one of another build is refused, and one that misses `worker_config.join_timeout` fails the start. The ranks then form the host group and their communicators (`backends/engine/src/process/ranks/`, `backends/engine/src/parallel.rs`).
- **The session.** The scheduler node opens the epoch's session with its host's buffer pool and relays it to every peer (`MainProcessRequest::Session`), which opens its host regions at its own Storage Server and responds once its ranks are warm (`MainProcessResponse::Placed`).
- **Batches.** The executor hands a batch to every local rank of its group (`Batch::group`) and, as `MainProcessRequest::Submit`, to every peer holding ranks of it; the group's batch completes when every rank's did and fails if any failed. Operations on the ranks (`Data`) and generation commands (`Switch`, `Commit`, `Rollback`) are ordered between the same two batches of every group.
- **Lifetime.** A connection's close is the only death signal of the process at its other end: a peer's loss ends the scheduler node's process and vice versa. An orderly end sends `Close` and waits, within `PEER_CLOSE`, for every peer to close its connection, which a peer does only after destroying its communicators and resetting its devices.

### Interface versions

Every interface between a deployment's processes is spoken in a window of versions (`service::Versions`): peers agree at the hello on the newest version both speak, and refuse each other with a typed refusal naming both windows when they share none. A version changes its messages only by additions, so one set of types reads the whole window, which holds at least the previous release's version and the current one.

| Interface | Window | Agreed at |
| --- | --- | --- |
| Engine interface: process, request and handoff messages (`sdk/proto`) | `proto::ENGINE_INTERFACE` | Each hello of the process and request sockets |
| Storage Server protocol | `storage::protocol::VERSIONS` | Each connection's `Hello` |
| Buffer pool runtime interface | `storage::runtime::VERSIONS` | Each session's `Open` |

The daemon's exec goes on only when the next image's windows hold every version its connections and sessions agreed on ([admin](admin.md#the-daemons-exec)).

## The threads of a main process

Threads exchange messages only (`backends/engine/src/process/mod.rs`).

| Thread | One per | Does |
| --- | --- | --- |
| Control | process | Blocks in one `Select` over its inbox and the schedulers' outputs; holds the lifecycle, updates, requests and event streams, and starts jobs. It never waits for a job |
| Readers | daemon connection | Hand each frame of the request or process interface to the control thread |
| Start | process, once | Loads the ranks, opens the Storage Server session, starts the schedulers |
| Operations | process | Runs in order every job that pauses the schedulers or changes device memory, so two pause sequences never interleave |
| Work pool | fixed pool | Jobs beside the batches: a preparation, an adapter, a drain's wait |
| Peer links | peer | The connection to another main process of the epoch |
| Scheduler | DP rank | Request state, scheduling decisions, batches and the buffer pool's queue pair |
| Executor waiters | worker group, two | Wait in order for the group's batches and maps, and for its stamps, and post completions to the scheduler |
| Worker | device | The only issuer of work on its device's streams, in job order (`backends/engine/src/worker/`) |
| Capture | device | Profiles, plans and captures graphs beside the worker ([CUDA graphs](#cuda-graphs)) |

A worker posts a job's completion once it has issued the work; storage a job used is reused only behind a stream event or fence. A runner is called only on its device's worker thread, one job at a time, so its job methods take `&mut self` and carry no synchronization (`backends/engine/src/runner/mod.rs`).

## The numerical library

One forward runs the chain runner → model → layer → operator → kernel:

- `backends/tensor` is the tensor library (`Tensor`, `DType`, `Shape`, `Layout`, `Device`, `Storage`, a CPU backend); it knows nothing of HLSE.
- `backends/ops` is its device side: CUDA and meta devices, the execution context (`ops::context`), the allocator, collectives and operators. An operator (`ops::Op`) resolves a call at its key (`Op::key`) to the kernel registered at the most specific path under its name.
- `backends/nn` is the engine's library for checkpoint reading, weight loading and quantized formats (`nn::VarBuilder`, `nn::WeightLoader`), fused operators and the batch values passed to a model.
- `sdk/hlse` is the interface crate packages are written against: package traits, the calls a package makes to the base (`hlse::checkpoint`, `hlse::compute`, `hlse::context`, `hlse::mesh`) and the boundary ABI. `packages/layers` holds the operators and layers models compose, each constructor declaring its weight shapes and element types.

**What the library supplies to a model** is numerical. A model computes with tensors, operators (`hlse::kernel::call`) and layers, and holds no runtime object. The worker installs one execution context per runner (stream, loaded kernels, allocator region, input buffer, communicators) on its thread around each model call; a model cannot create a stream, allocate outside that allocator, capture a graph or select a package. A partitioned model reads its place from its `DeviceMesh` (`Checkpoint::mesh` per block) and communicates only through `hlse::compute::collective` (`all_reduce`, `all_gather`, `all_to_all`, `broadcast`, each along an axis). It reaches its contexts through lending calls: `hlse::context::pages` for an appended context's pages and block tables, `hlse::context::field` for an overwritten context's pages. On GPU tensors a forward launches kernels; on meta tensors it states the kernels it would launch, which is a profile run: the same `forward` is both. Communicator creation, stream selection, allocator regions and the ordering of concurrent invocations are the worker's.

**What a model supplies to execution** is one contract, `hlse::model::Model` (`sdk/hlse/src/runtime/model.rs`), and execution calls nothing else:

| Method | Called by | Contract |
| --- | --- | --- |
| `blocks` | startup | The parts worker groups place by name, each with the checkpoint components it reads, the functions it computes and the partitions it admits; the default is one block of the whole model |
| `open` | startup, every rank | Opens the model from the checkpoint at the rank's place in the mesh |
| `contexts` | startup | What a request keeps on the device: appended contexts (fields kept at every position, such as keys and values, `Context::append`) and overwritten ones (state kept per request, such as recurrent state or latents, `Context::overwrite`); the base lays out and manages every page from this declaration |
| `next` | the scheduler | Which function a request runs next and the most positions it may commit; `None` ends the request |
| `forward` | the runner | One step of a batch of one function (`forward` for a prompt chunk or decode, `verify`, `encode`, or a media function), depending only on the batch's shape so it can be captured and replayed; returns `Outputs`: chosen tokens, their commit flags, the last hidden states and, when speculating, the next steps' `Proposal` |
| `compute_logits` | the runner | Projects hidden rows to logits for prompt scoring |
| `workspace` | the media runner | The buffers a media request's calls are lent beside its contexts |

A drafter is part of the model's own `forward`, returning the next drafts as its `Proposal` (Qwen3.6's MTP layer, `packages/models/qwen36/src/mtp.rs`; the DSpark drafter of `packages/layers`). Sampling (`sample`) and acceptance (`accept`) are operators the forward calls over the sampling record and draws the runner lends. Every input and output is a borrowed view or a small plain value: no request identity, sampling state, pool slot or execution observation crosses the boundary. A diffusion schedule and solver stay computation; selecting and committing a request's steps stays execution.

A model package also registers its request processor, `hlse::processor::Processor` (`open`, `render`, `parse`, and for media `process`, `mux`, `dummy_requests`), written with `packages/chat`. The engine resolves a checkpoint by its root files (`architectures[0]` of `config.json`, or the pipeline class of a diffusers `modular_model_index.json`) to the model and processor registered for it. Adding a model is adding its package under `packages/models/` and registering both.

### Runners

A runner serves one stage a rank holds over the loaded model package (`PackageModel`, `backends/engine/src/package`) and its `Graphs` (`backends/engine/src/runner/graphs`), which hold the execution context. There is one runner per capability: `StepRunner` (`backends/engine/src/runner/step/`) serves causal language models (prompt chunks, decodes, verifications), and `MediaRunner` (`backends/engine/src/runner/media.rs`) serves media calls eagerly, replaying a request's repeated calls from graphs captured per request shape. What runners share (profile run, capture, replay, input buffer, generations) is `Graphs`'s, reached through `Forward::buckets` and `Forward::forward`. For every batch the worker calls `Runner::write_tables`, `Runner::copy`, `Runner::execute` and `Runner::wait_copies`. Which buckets are captured and whether a step replays is the deployment's runner policy, `hlse::runner::Runner` (`buckets`, `warm_up`, `run`, `backends/engine/src/runner/policy.rs`).

### Model packages

Every package is WebAssembly. The built-in packages (`packages/builtins/Cargo.toml`) are built into one module, `hlse-builtins`, from the source tree the executable was built from (`EngineConfig::builtins`), and the deployment's module ([The deployment's module](#the-deployments-module)) is layered over it in one `Registry` (`backends/registry`): the most specific path wins, and at one path the deployment's registration covers the built-in one. Packages register through `hlse::register` (`model`, `processor`, `kernel`, `schedule`, `runner`, `handler`, `controller`, `probe`, `tier`, `kv`, `allocator`).

Each module instance reaches the base only through its own handle table (`Handles`, `core/src/handles.rs`), whose entries record a byte range, an access (`Access { Read, Write }`) and a term: an ended term is refused as stale (`Fault::Stale`) and a view stays within its source with no more access (`Fault::OutOfRange`, `Fault::ReadOnly`). The tables refine the core's ownership ledger (`core/src/handles/refinement.rs`). A trap, exhausted fuel or an answer the interface does not allow is the package's fault: a faulting deployment handler or model is unregistered (`Registry::unregister`) so the registration it covered serves, and a faulting schedule is replaced by the kept or a fresh instance.

### The profile run

A main process installs exactly the kernels its forwards launch, learned from the forwards themselves: at load each runner's forward runs for every bucket under a meta context, yielding its launch table (each call's operator, kernel and module keys), allocator peak and input copies. The engine compiles and loads the modules the tables name and divides device memory by the peaks. The pass runs once per start (`Graphs::adopt_profiles`) and every capture is checked against it; a module a device launches that its profile run did not name is a refusal. Every launch is counted as `hlse_kernel_launches_total`.

### The compile cache

A kernel is source in its package (Triton, CuTe DSL or CUDA C++), compiled in its `launch` with the constants the launch computes (`ops::compute::module`). The built-in kernel package (`packages/kernels/builtin-kernels`) is the base registry; a deployment registers its own with `hlse::register::kernel`. Under a meta context `module` only computes the module's key; while serving, a key the generation did not load is an error, so nothing compiles while the engine serves.

The cache (`backends/compile`) stores each module under its key (`compile::Key`), the SHA-256 of the source's files, constants, toolchain, GPU target and device model, in read-only roots searched first and one writable root (`compile::Cache`). A module is published whole by one rename with a sealed record of its files. A missing module is compiled by a confined job (`compile::Jobs`) running `hlse-compile` from the compile environment of the executable's sysroot ([configuration](configuration.md#sysroot)), bounded by `compile_config.max_jobs`, `compile_config.host_reserve` and `compile_config.peak_memory` so compilation never takes memory from serving ([configuration](configuration.md#compile_config)). A generation update loads its modules at one brief batch boundary, so driver loads never race with collectives. The revision records every module key its engines loaded (`module_keys`, [configuration](configuration.md#revisions)), so a relaunch or restart compiles nothing, and a populated writable root can ship as a read-only root (`compile_config.read_only_roots`) to hosts without a compile environment.

### Computations and their batches

A batch is plain data (`engine::batch::Batch`, `backends/engine/src/batch/`): one function of one step on one worker group, one call per request. It holds no device address: a row names a request's memory by positions in its tables at the buffer pool, and the worker computes addresses from its device block tables (`backends/engine/src/memory/tables/`), which only the buffer pool's completions feed. The runner picks the smallest prepared bucket that holds the batch (`backends/engine/src/runner/buckets.rs`). A token step takes two turns of the worker: `Runner::start` issues it with a copy of its outputs to pinned host memory behind an event (`backends/engine/src/runner/step/readback.rs`), and `Runner::execute` returns them once it landed, the worker issuing the next batch in between. Values the next step reads stay in the slot tables on the device (`backends/engine/src/runner/step/slots.rs`).

## CUDA graphs

A runner's region is its input tensors at fixed addresses followed by its allocator region, emptied at the start of every forward, so a bucket's forward receives the same addresses at capture and at every replay.

- **Capture.** Each worker captures on a capture thread beside it (`backends/engine/src/worker/capture.rs`) over graphs sharing the runner's addresses (`Graphs::beside`). A bucket is captured only after a planning walk of its forward handed each native call to its module's plan entry, which does the host work the call's first launch of its shape would do; the walk launches nothing of the forward, issues no copy and meets no other rank, and an entry runs a kernel only where that work is done by running one, once per device, in the rank's planning region (`Graphs::plan`, `backends/ops/src/plan.rs`). A rank's load walks every bucket its runner captures right after its weights are mapped and before the division of the GPU's quota, with no capture of the process open: the walks' allocations, including the workspaces plan entries state, size the runner's region of the graph pool in place of the profiled peaks, and the planning region they grew, exactly the largest scratch any walk requested, is process memory the division measures and the worker keeps (`process/ranks/load.rs`). Warm-up then only captures every bucket, largest first, and instantiates every graph before the rank serves; a later generation plans a bucket before its capture when it launches a kernel the device never planned.
- **Replay.** `Graphs::prepare_inputs` writes the inputs and any host values the model computes into the input buffer; the replay copies them in one batch and launches the graph. No host callback is placed on a stream or in a graph.
- **Generations.** Buckets whose launches did not change keep their graphs; the others are captured again while the worker serves, and every rank switches a bucket between the same two batches. Replaced graphs stay until the commit for a rollback. The engine reports `Committed` only once the commit's job released the kept generation on every worker; a `Prepare` that arrives before then waits for that end and is taken after it. A generation's captures live in the rank's standing update room, which the KV cache never grows into.

## Storage and device storage

| Owner | Allocated by | Contents |
| --- | --- | --- |
| Rust | the CUDA driver | request state and storage that crosses a process: the KV cache's arena, slot tables, forward inputs and outputs, the pinned input buffer |
| Rust | `platform`'s allocator | graph pools and operator scratch: reserved address ranges mapped in segments (`platform::VirtualPool`), fixed while any graph addresses them |
| Rust | the CUDA driver's virtual memory | weights, in retained storages ([The Storage Server](#the-storage-server)) |

A rank divides its share of the device when it starts among weights, runners' regions, slot storage and the KV cache (`backends/engine/src/memory/division.rs`). The share comes from the GPU's quota, `⌊total × mem_fraction_static⌋`, shared by every epoch of the deployment and the Transfer Server. The buffer pool places every page of a request's contexts in the rank's arena (`backends/engine/src/memory/pool/`) at a byte range its allocator package chose (`hlse::allocator`, the built-in `slab` or the deployment's).

### Pages, arenas and slots

| Word | Meaning |
| --- | --- |
| **page** | The placement quantum of one context: for an appended context `block_size` consecutive positions of one request (a block), for an overwritten context one copy of its state |
| **arena** | Device memory the buffer pool places pages in, one per scheduler's groups, sized by `kv_cache_config.arena_bytes` or what remains of the rank's share |
| **slot** | The row of the per-request device tables a running request occupies, `1..`, row 0 being padding |

The pool holds no index: which cached prefix a request maps, which pages a step reserves and when a request ends are the serving machine's decisions (`hlse_core::serving::Serving`), which the scheduler carries out at the buffer pool (`backends/engine/src/scheduler/serving/`).

A request starts at the deepest block boundary where its group holds what every context needs there: every block below it of an unbounded appended context, the blocks its window still reads of a windowed one, and a snapshot of an overwritten one (a recurrent state). The last two exist only where a committed step ended: a snapshot is taken at the block boundary a step crosses, and a step publishes only the windowed blocks its end still reads. An admission therefore also states its reach (`Map::reach`): how deep the blocks of the unbounded appended contexts alone are cached. A request whose reach lies past its start ends its prompt step at the reach. The commit of that step leaves the snapshot and the windowed blocks where the cached blocks end, so a later request whose prompt shares those positions starts there rather than at the last boundary an earlier chunk happened to end at. The positions computed are the same; only the step boundary moves.

### The deployment's module

A root package that depends on `hlse` has one module: its binary built for `wasm32-unknown-unknown` (`registry::Module::build`). Every engine process builds it on its own host with `cargo` and the crate's pinned toolchain, into `$XDG_CACHE_HOME/hlse/packages/targets`, so a change rebuilds only the crates that changed; in a deployment of several nodes the leader first copies the module's source to every node (`backends/daemon/src/package/copy.rs`). Its `main` registers what the deployment composes. Its source digest is part of the engine configuration (`EngineConfig::package`), so a package of another digest is a generation update ([admin](admin.md#updates)); a module that does not build fails the start or the preparation with serving untouched. Kernels compile through [the compile cache](#the-compile-cache), not the module's build.

### The Storage Server

The daemon of each node serves the deployment's storage on a thread of its own (`backends/storage-server`), pre-copied and handed to the daemon's successor process while serving with every connection, block, buffer pool and live child handle (`backends/storage-server/src/server/succession.rs`). The server starts at the node's first claim, or on the leader's node when a claim of another node needs its cluster directory endpoint, on a thread of its own (`backends/daemon/src/supervision/claims.rs`): its bind, the transfer calibration it reads (the record `storage_config.transfer_calibration` names, or the host's, measured first when it has none current) and its construction never hold up the daemon's service thread, which answers the nodes' heartbeats and its connections throughout, and answers the claims that waited once the server serves. Clients connect through a Unix socket in `$XDG_RUNTIME_DIR/hlse/deployments/<name>/` and pass descriptors with `SCM_RIGHTS`. The server keeps descriptors of CUDA VMM allocations and host memfds and never interprets them: it creates no CUDA context and moves no bytes. `hlse storage-server list` prints what it holds.

- **Claims.** A process reaches storage only under the deployment's current claim and for an epoch it holds, and never another deployment's. A GPU belongs to one deployment: the daemon locks its slot in the node's registration file before starting an engine on it (`backends/daemon/src/supervision/gpus.rs`). One verified ledger (`hlse_core::device_storage::DeviceStorage`, `backends/storage-server/src/server/ledger.rs`) records claims, epochs, storages, quotas and reservations.
- **Weights.** Loaded parameters live in read-only retained storage, one device copy per GPU per weight key (`backends/engine/src/memory/weights/`), so a later load of the key on that GPU (another rank, a relaunch, a standby, a successor epoch) maps it without reading the checkpoint.
- **Copy manifests.** One epoch's weights become another's under another parallel configuration by a manifest computed from both epochs' storages (`sdk/storage/src/manifest`): matching chunks map read-only, other regions are copied from their sources so the copies finish earliest at the calibrated link rates, and differently encoded weights are converted on the rank's GPU (`backends/engine/src/memory/derive/`). Before an epoch update or a recovery whose target states no devices starts anything, the leader places the target's ranks on the GPUs that already hold their weights (`backends/daemon/src/leader/updates/placement.rs`): each host's node runs the engine command's describe mode (`hlse engine --describe`, `backends/engine/src/process/describe.rs`), a process of its own beside the serving engines that opens the target's model on the meta device, reads the host's retained weights manifests as an operator of its Storage Server, which retains nothing for it, and states for each of the host's ranks and each GPU its launch gives them the bytes that GPU already holds and the link time for the rest (`Manifest::costs`). The leader solves the assignment of the most local bytes, then the least link time, exactly in one Hungarian solve (`storage::manifest::place`) and permutes each host's GPUs among that host's ranks; ranks stay on their hosts, since each host's costs are independent of the others' assignment, and the numbered order stays unless the solve is strictly better. A description that fails refuses the change, naming the host; one that does not end within 600 seconds is killed by its node and fails alike. Besides each link and each end, the plan honours the rates the host's calibration measured for the pools its hardware plugin states (`sdk/storage/src/hardware`, chosen by the GPUs' product name: on GB200 each Grace's chip-to-chip interconnect, shared by both directions of both its GPUs' host copies, and each GPU's own port), and charges a pitched copy of narrow rows the longer time the copy engines take for it at the measured rate of its row width; a GB300 plugin follows the vendor's specifications and states itself unvalidated until a GB300 host is measured. The copies between GPUs run in permutation rounds (`Manifest::rounds`): the plan decomposes them so that in each round every GPU sends to one GPU and receives from one, and a round starts once every copy of the round before it completed, instead of free-running copies of several sources contending at one GPU's end. Every manifest records the time it predicts for its copies as it orders them (`Manifest::predicted`: the task's fixed cost, then the longer of the division's time and the rounds' durations in sum) beside the least time any division of its blocks takes over the measured links, ends and pools (`Manifest::bound`, the optimum of the division's linear program), and how long each stage of its computation took (`Manifest::planning`), so a migration's measured time is read against both. The starting ranks of one host compute one manifest together (`backends/engine/src/memory/derive/host.rs`): each states the weights it needs on its GPU, and one of them computes the manifest whose target holds every rank fixed on its GPU, so the copies of all of them are planned and rounded together. Each rank then derives every weight it copies, and the staging of every weight it converts, in one request to its Storage Server (`Request::Derive`), which runs their copies as one Transfer Server task in those rounds and publishes all of the weights once every copy landed, or none.
- **Exclusive storages and quotas.** KV cache planes are exclusive storages of one writer, in segments, so the cache's tail can be given back and created again at its addresses, and a relaunched rank takes what its predecessor left. The server keeps one quota per GPU per deployment (`backends/storage-server/src/server/quota.rs`) and refuses anything past it ([admin](admin.md#status)). Beside those deployment quotas, when the Storage Server starts it calibrates each served GPU's whole-device room once from NVML's free memory (`Input::Calibrate`, handed over across succession); every storage, every worker reservation — including `Item::Shadow` outside deployment quotas — and every Transfer Server reservation is counted against that GPU's room and refused past it. Bytes outside the ledger that appear after startup (another process, driver growth, or off-ledger allocations) are not tracked by that room and surface as CUDA out-of-memory errors.
- **The buffer pool.** One buffer pool per deployment (`backends/storage-server/src/buffer_pool/`, over `hlse_core::BufferPool`) holds the blocks of every request on the device and the host, reached through the queue pairs of an epoch's session (`Open`, `Grow`, `Lend`, `Import`, `List`, `Resize`). A page's key chains from the request's prefix and binds the numerics of the serving kernels, so pages of other weights, shapes or kernels never match. With `kv_cache_config.mooncake`, a Mooncake connector child writes host pages to Mooncake Store, the host memory pool across nodes.

### Transfers

A main process moves no bytes to another process itself: every copy between processes or hosts is a Storage Server transfer task (`Request::Submit`) run by the host's Transfer Server (`backends/storage-server/src/transfer`). It copies on copy engines in chunks paced to each link's calibrated bandwidth (`hlse storage-server calibrate`), highest priority first. Across hosts it reads through the other host's Storage Server, which exposes only checked byte ranges through staging of its own, over NIXL, the Mooncake Transfer Engine or the NVLink fabric.

- **Handoffs between replicas.** A request whose prompt a prefill replica computed continues on a decode replica ([configuration](configuration.md#replicas)). The prefill scheduler submits `Lend`, the buffer pool keeps the request's blocks for `kv_cache_config.lease`, and the request ends as migratable (`MigrationCause::Handoff`). The decode scheduler submits `Import` once it has room, and the pages are read over the first transport of `storage_config.handoff_transports`, resharded where the model splits a context's fields over the tensor-parallel group (`hlse::context::Context::shard`), so the replicas may differ in tensor-parallel degree. On `Failed` the request computes its prompt.
- **Cluster directory.** Every node's Storage Server reports its buffer pools' holdings to the leader node's server every `storage_config.directory_period_ms` (`backends/storage-server/src/directory/`); the directory may lag, and every read by key is answered by the tier that holds the page.

## Startup

Every rank of a group runs these phases in the same order, because several are collective:

1. The main process reads its launch, says hello and states `Starting`. The error it ends with, a panic included, is written to an inherited file (`HLSE_EXIT_REASON_FD`, `sdk/service/src/exit_reason.rs`) that the daemon reads as it reaps it.
2. The checkpoint resolves to its model package (`backends/engine/src/process/ranks/model.rs`), which opens at the rank's place and refuses a split it does not divide; a model of several blocks is placed block by block (`backends/engine/src/process/ranks/blocks.rs`).
3. Each rank connects to the Storage Server, takes its share of the GPU's quota, joins the host group and forms its communicators.
4. The profile runs state the kernels ([The profile run](#the-profile-run)), which are compiled and loaded as the first generation.
5. The weights are loaded, mapped from what an earlier load retained, or derived from another epoch's.
6. The scheduler node opens the epoch's session with its host's buffer pool; every rank maps the segments it states, creates only the fewest that hold its fewest units, and opens its graph pool, KV cache and runners.
7. The workers warm up together, capturing every bucket, then instantiate every graph, reserve their processes and create the rest of the KV cache, an epoch update's target beside its serving predecessor before it reports `Parked` ([Epochs](#epochs)); each worker group states what it serves (`engine::batch::Capacity`).
8. When admission first opens, the engine runs one short greedy request per scheduler through the serving path (`backends/engine/src/process/requests.rs`).

## Serving

**A text step.** The scheduler asks the model's `next` what each request computes, asks the deployment's schedule (`hlse::schedule::Schedule::pick`) which requests and tokens the step computes, reserves the step's pages (`Grow`) and submits a `Batch`. On each rank the `StepRunner` writes its inputs and replays the bucket's graph or runs it eagerly. The forward runs the model's step whole on the device, token selection included, and commits the selections into the slot tables so the next step is issued before this one's readback lands. With tensor parallelism every rank replays the same graph, its collectives captured with it.

**A speculative step.** A decoding request's call is a verification of its committed token and the drafts proposed after its previous step. The forward judges the drafts with the `accept` operator (by `rejection_sample_method`), returns the committed tokens with their commit flags, and proposes the next drafts in the same forward; the runner applies both to the slots on the device.

**A chat request.** The daemon accepts the connection into its `Connections` buffers, and the leader's daemon keeps the request's record (`RequestEvents`); framing, routing, chat rendering and parsing run in the engine as packages ([configuration](configuration.md#handlers)), `openai` registering `/v1/chat/completions`, `/v1/completions` and `/v1/models`. The engine renders the conversation with the architecture's `Processor`, tokenizes and validates it and submits it through the leader's hold. The engine writes the events one step produced for a request as one frame (`Events`), which the daemon hands the response as one unit; each step's events are detokenized with stop strings, parsed for reasoning and tool calls, and handed to the handler's `respond` in one call, so a streamed response writes one chunk per step. A processor parses the whole completion at each call and a handler keeps nothing between calls, so the daemon's next image continues a response across an exec.

**An image.** The cache blocks over an image are keyed with its encoding digest (`backends/engine/src/scheduler/images.rs`), so a cached prefix is reused through an image only when it was encoded alike. Before the prefill's forward the model's `encode` turns the decoded image into features in the runner's content staging (`backends/engine/src/runner/step/content.rs`), which lives for that prefill.

## Parallelism

- **Streams.** A rank issues every forward on its primary stream; the stages' streams fork from it, so their work overlaps on the device. A rank that maps part of a host region also has a copy stream.
- **Collectives.** In serving a layer's collectives are NCCL collectives bound to the forward's stream (`backends/platform/src/nccl`), captured with the forward. A kernel that meets the other ranks through memory reserves symmetric buffers bound to an NVSwitch multicast object (`hlse::compute::collective::symmetric`) and launches as a collective of its axis; without multicast it takes NCCL's path. A buffer is its name and its reservation (bytes, local bytes, fill), so a generation whose kernel states another reservation of a made name reserves a buffer of its own beside the serving one, and a generation update may resize it.
- **Blocks.** Every block a worker group states must be declared by the model and stated in a partition it admits; every rank derives the same collective groups, one per block and axis, over the epoch's host group.
- **Schedulers and replicas.** Each DP rank has a scheduler with its own thread, KV cache and worker groups (`WorkerGroupConfig::scheduler_blocks`). Every replica is built to serve both prefill and decode, and the deployment's schedule decides which computes a prompt and which generates its tokens ([configuration](configuration.md#replicas)). Independent replicas run an engine each; replicas that exchange experts (`moe_config.expert_parallel`) run in one engine as an expert union (`backends/engine/src/runner/step/experts.rs`), whose members agree on each step's capacity and replay its graph, a member without tokens included.

## Failure handling

A failed job fails its batch and the jobs behind it still run; a sticky device error (an illegal memory access, a device-side assert) fails every later job of the device, and the control thread fails the epoch at once (`backends/engine/src/worker/mod.rs`). A job in flight past `worker_config.watchdog_timeout` is reported (`Stalled`) and fails the epoch too. A package's fault stays the package's ([Model packages](#model-packages)).

A lost engine is replaced, never the daemon, which holds the request records and the blocks. A closed link does not prove an engine ended, so the daemon first stops the process through its supervision and only then ends its requests as migratable; a request whose engine cannot be proven stopped ends with an error rather than being computed twice. On a node the leader lost, the node's lease (`admin_config.node_lease`, `backends/daemon/src/supervision/lease.rs`) ends its processes. The engine's failure domain (every main process sharing a cross-node epoch, `backends/daemon/src/leader/standby/mod.rs`) is then replaced by promoting every member's parked standby (`worker_config.standby`) or, failing that, by relaunching the domain, whose ranks find their weights and cache segments retained. Its requests are routed again over the replicas serving then.

**The orderly close.** A main process's orderly close releases its runners and graphs, destroys its NCCL communicators (removing their `/dev/shm/nccl-*` segments) and resets its devices' primary contexts before it exits; in an epoch over several hosts every peer closes first. A process that is killed or crashes leaves those segments, so each main process states the segments it maps in an inherited file (`HLSE_SHARED_MEMORY_FD`, `sdk/service/src/shared_memory.rs`), and the daemon, once it reaped the process, removes each one no process of the host still maps.

## Repository layout

```text
cli/                    the `hlse` executable: `serve`, `engine` (hidden), `storage-server`, `stats`
core/                   `hlse-core`: Verus-verified state machines, handle tables and registry, content keys
sdk/
  hlse/                 the interface crate of packages: package traits, base calls, boundary ABI
  proto/                cross-build Protobuf messages and configuration types
  service/              runtime directories, endpoints, readiness, framing, MessagePack, logging
  storage/              Storage Server protocol and client, buffer pool runtime interface, copy manifests
backends/
  daemon/               the node daemon: supervision, GPU claims, exec handover, routing, updates, observation
  engine/               a node's main process for one epoch (modules below)
  registry/             the wasmtime backend of the registry and handles, and package builds
  storage-server/       the Storage Server, buffer pools, Transfer Server, cluster directory, Mooncake connector
  platform/             CUDA, NCCL, NVML and CUPTI bindings; no other crate calls CUDA
  tensor/               the tensor library and its CPU backend
  ops/                  CUDA and meta devices, execution context, allocator, collectives, operator dispatch
  nn/                   checkpoint reading, weight loading, quantized formats, fused operators
  compile/              the compile cache and compile jobs; `python/` is the compile environment
  download/             checkpoint and media downloads in a subprocess (`hlse-download`)
  media/                H.264/AAC encoding, MP4 muxing and condition media decoding
packages/
  builtins/             `hlse-builtins`, the root crate bundling the built-in packages
  layers/               operators and neural-network layers for models
  chat/                 chat templates and reasoning and tool-call formats
  models/               `deepseek-v41`, `ergo`, `minimax-h3`, `qwen3`, `qwen3-vl`, `qwen36`, `qwen4-exp`
  protocols/            `dynamo`, `http-api`, `kv-events`, `openai`, `sql-query`, `telemetry`
  schedules/            schedule packages (`arrival` is the built-in)
  allocators/           page allocators (`slab` is the built-in, and `bands`)
  runners/              runner policies (`graph-runner`)
  tiers/                storage tiers (`host`)
  probes/               `latency`, `request-probes`, `step-probes`
  controllers/          `agreement`, `chunk`, `layout`, `trial`
  kernels/              `accept`, `builtin-kernels`, `fused-layers`
configs/                published deployment packages
tests/                  Rust test crates, test-only packages, test deployments, Python suites
tools/
  eval/                 `hlse-eval`, the evaluator
  profile/              `hlse-profile`, timeline export and analysis
  verification/         TLA+ models, TLAPS and Verus proofs, TLC checks, trace alignment
docs/                   user documentation
```

### The engine's modules

| Module (`backends/engine/src`) | What it holds | Thread |
| --- | --- | --- |
| `process` | The control thread: daemon interfaces, lifecycle, routing to schedulers, reports, rank startup (`process::ranks`), generation updates, the shadow sandbox, operations on the ranks (`process::binding`) | control, operations, start |
| `scheduler` | One scheduler per DP rank: requests, admission, the serving machine over the buffer pool, batches, drains, schedule and model calls | one per DP rank |
| `batch` | Plain batch types: `Batch`, `BatchOutput`, `Capacity` | — |
| `executor` | `Executor` and `WorkerExecutor` over the node's `Route` and the peer links | two waiters per worker group |
| `worker` | One `Worker` per device: job queue, completion, watchdog, capture thread | one per device |
| `runner` | `StepRunner`, `MediaRunner`, `Graphs`, buckets, the runner policy | worker, capture |
| `memory` | Block tables, the context pool, weights, offload, derivation, quota division, graph pool, Storage Server client | worker, start |
| `package` | The host side of packages: `PackageModel`, host objects, the `load` operator, profile runs, kernel registration | worker, start |
| `modules` | Module builds and kernel compilation and loading (`modules::kernels`) | start, jobs |
| `profiling`, `parallel.rs` | Device ranges, CUPTI counters, host collectives | worker |
