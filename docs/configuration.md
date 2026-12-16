# Configuration

An HLSE deployment is a package: a Rust crate whose `Cargo.toml` states the package's name, which is the deployment's, the packages the deployment is composed of as ordinary `[dependencies]`, and the option values in `[package.metadata.hlse]`, the table Cargo leaves to external tools. The options are one tree: its top level holds the options most deployments state, under the names vLLM's and SGLang's command lines give them (`--max-model-len` is `max_model_len`), the rest sit in `*_config` tables, one per part of the system they configure, and `[[worker_groups]]` tables state the [deployment layout](#deployment-layout). There are no options on the command line and no other configuration file, and no deployment setting is read from the environment.

## Package

The smallest deployment is `cargo new` and two lines, `model` and `mem_fraction_static`:

```bash
cargo new qwen3 && cd qwen3
cat >> Cargo.toml <<'TOML'

[package.metadata.hlse]
model = "Qwen/Qwen3-8B"
mem_fraction_static = 0.85
TOML
hlse serve .
```

A table of the tree is written under the same prefix (`[package.metadata.hlse.moe_config]`, `[[package.metadata.hlse.worker_groups]]`), for example a 4-GPU tensor-parallel MoE deployment:

```toml
[package.metadata.hlse]
model = "Qwen/Qwen3-30B-A3B"
mem_fraction_static = 0.85

[package.metadata.hlse.moe_config]
expert_parallel = true

[[package.metadata.hlse.worker_groups]]
id = "model"
ranks = ["cuda:0-3"]
queue_depth = 2

[package.metadata.hlse.worker_groups.blocks.model]
tensor_parallel_size = 4
```

`hlse serve <address>` takes one thing, the address of the package: a local directory, or a git address (`https://`, `ssh://`, `git@host:path`, `file://`, with `#<reference>` naming a branch, tag or commit), which is cloned into the user's cache and checked out at the commit the reference names. A package whose dependencies reach the interface crate `hlse` (`sdk/hlse`), directly or through another package, has a module: the engines build it with cargo for `wasm32-unknown-unknown`, offline, and its `main` registers the packages it composes (schedules, runners, controllers, handlers, processors, models, kernels, probes) by calling each one's `register`. A package whose dependencies do not reach it serves what is built in. Only the root package's options are read; a package's own parameters are the arguments of its `register`. The registry crates a module builds with must lie in Cargo's cache beforehand: `cargo fetch --manifest-path "$(hlse sysroot)/Cargo.toml"` fetches what every package of the sysroot builds with.

A package's kernel sources are the files of its `kernels` directory, beside `src`: data the base reads and compiles through the kernel builder cache ([`builder_config`](#builder_config)), never part of the module, so an edit of one changes the kernels compiled from it, not the module.

The first run of a package's name on a node starts serving it, in the foreground; ending the command (`SIGINT` or `SIGTERM`) stops serving. **Running the command again while that name serves is the deployment's update** ([admin](admin.md#updates)): the command finds the daemon that serves the name, submits the address, and the daemon reads the package, compares it with the current revision and decides how each difference takes effect ([Effects](#effects)). The command prints the update's phases and ends with status 0 once the change converged, or status 1 with the reason; while it runs the change is on trial, and interrupting it rolls the change back. `hlse stats <address>` prints the time series of the deployment the package's name serves.

```console
$ hlse serve ./qwen3            # edited: max_num_batched_tokens = 4096
hlse: updating qwen3 to /srv/qwen3 (5f1c2a9e0b7d)
hlse: revision 7 converged (effect step, 30.0 s)
hlse:   max_num_batched_tokens default -> 4096 (step)
```

Every option is checked by its type when the package is read, and an error names its path: an unknown option, a value its option does not take, or zero for a positive count. A value is written as TOML writes it: `2`, `true`, `"text"`, `[1024, 4096]`, `{ kind = "ulysses", ulysses_degree = 4 }`. A duration is whole seconds or text with units (`"500ms"`, `"30s"`, `"5m"`, `"1h"`). A byte size is whole bytes or text with a decimal (`"20MB"`) or binary (`"512MiB"`) unit. A package is checked the same way whether it starts the deployment or changes it.

Some options configure one kind of model: `max_num_batched_tokens`, `scheduler_config.chunked_prefill_size`, `speculative_config`, `moe_config`, `kv_events_config`, `chat_config` and `adapters` configure chat models; `lora`, `lora_dir`, `video_config` and `media_config` configure video generation. A start refuses such an option stated for a model of the other kind, naming the option.

### Sysroot

An `hlse` executable serves with sources it reads as it serves, which lie in its sysroot, a directory laid out as the repository lays them out: the built-in packages (`packages/builtins`), the packages a deployment composes by path (under `packages/`, the interface crate under `sdk/hlse`), the workspace manifest, lockfile and pinned toolchain, and the compile environment's project (`backends/builder/python`). A checkout of the repository is a sysroot. `hlse sysroot` prints the executable's, which it finds by the first of:

1. `HLSE_SYSROOT`, a directory named explicitly.
2. The live source of a development build: the checkout the executable was compiled in (a Cargo build of `hlse` or the editable install of the development environment).
3. The installation's: `<prefix>/share/hlse` beside `<prefix>/bin/hlse`.

An installation's sysroot is written as it serves (Cargo writes its workspace's lockfile), so its prefix is one the serving user can write; the compile environment is created outside it, under `builder_config.environments`. A deployment's package names a package of the sysroot by its path there, `hlse = { path = "<sysroot>/sdk/hlse" }`. An update run by another `hlse` executable, or with another `HLSE_SYSROOT`, moves the deployment to that executable's sysroot ([Dual-process daemon switchover](admin.md#dual-process-daemon-switchover)); when the new sysroot locks another compile environment, or the executable is of another engine build, the change is an epoch.

### Nodes

A deployment's nodes are its `hosts`, the leader first, each by an address every other node resolves to reach it: a DNS name or an IP literal. The entry also names the node in the deployment (the ranks a layout places on it, `engine_host`). Every node runs `hlse serve` with the same package and finds its place as the one entry that resolves to an address of its own; a node that no single entry resolves to (one of two nodes sharing a machine, or one behind an address translation) is started as its entry, `hlse serve <package> --node <entry>`. List nodes by names every node resolves, not by `uname -n`. A package that lists no hosts is one node on whichever host serves it.

```toml
hosts = ["rank-0.pods.example.svc.cluster.local", "rank-1.pods.example.svc.cluster.local"]

[[worker_groups]]
id = "model"
ranks = ["cuda:0-3", "rank-1.pods.example.svc.cluster.local/cuda:0-3"]
queue_depth = 2
```

The leader serves the API, applies every package and runs the engines' control; every other node joins the leader at the first entry's `admin_config.join` port and runs the processes the layout places on it under a lease (`admin_config.node_lease`): a node that loses the leader for a third of the lease ends its processes, and the leader takes a lost node's processes as ended once the whole lease passed. A leader's daemon switchover renews no heartbeat until its successor serves, so the leader states the switchover to the nodes first with its deadline (two minutes): a node holds its lease that much longer and still ends its processes if the successor renewed nothing by then, and the leader takes a node it loses meanwhile as ended no earlier than the whole lease and the deadline past that statement. A node other than the leader reads its own package's `hosts`, `admin_config.join` and `storage_config`; the rest of the deployment is the leader's. An update is the command run again on the leader's host, which carries the change and the module's source to the other nodes. A deployment of one node grows to several by an update of `hosts` (a daemon switchover, then an epoch on trial whose engines start on the new nodes once each runs `hlse serve <package>` there and joins), and leadership moves to another joined node by an update that puts it first in `hosts`.

### Revisions

Every package a deployment converged to is a revision, numbered upward and kept in the deployment's state directory on each node, `$XDG_STATE_HOME/hlse/deployments/<name>` (`~/.local/state/hlse/deployments/<name>` without `XDG_STATE_HOME`):

```text
<state>/
  revisions/
    41/  source/  module_keys  revision.toml
    42/  source/  module_keys  revision.toml
  current -> revisions/42
```

`source/` holds the root package's own files. `module_keys` records the key of every compiled kernel module the revision's engines loaded ([The kernel builder cache](architecture.md#the-kernel-builder-cache)), so engines started for it compile none of them. `revision.toml` records the change: when it began (`time`); who submitted it (`submitter`: `start`, `operator`, or the name of the controller whose options it is, [Controllers](#controllers)); where the package was read from (`source`: its `address`, `directory`, git `commit` and module `digest`); the commit each checkpoint resolved to (`checkpoints`, each `hf://<owner>/<name>@<commit>[/<folder>]`); the `hlse` version and executable digest (`hlse`); each option it changed with its effect and its values before and after (`changes`); its heaviest effect (`effect`); how it ended (`result`: `converging`, `converged`, `rolled_back` or `abandoned`), why (`reason`) and how long it took (`seconds`). A converged change replaces `current` in one rename. A revision started again (a restart on the current revision's package, or a change a daemon `Switchover` goes on converging) resolves each checkpoint through the commit it recorded, never through the reference its package states. The newest 64 revisions are kept. To undo a change that converged, run the command on the package of the revision before it.

### Schedule

Who computes in a step, on which group and how many tokens is the deployment's **schedule**: the implementation of `hlse::schedule::Schedule` registered under the `policy` family (`packages/schedules` provides composable `SchedClass` + `Compose` policies). A deployment that registers none is served by the built-in `arrival` schedule; a deployment whose `main` registers another schedule covers it, and an edit of the schedule is a `program` change, swapped at the engines' next step ([Effects](#effects)).

```rust
pub trait Schedule {
    /// Once a step: every group's batch, of picks of the requests and groups lent.
    fn pick<'s>(&mut self, requests: Candidates<'s, Request>, groups: Candidates<'s, Group>,
                budget: Budget) -> Vec<Batch<'s>>;
    /// In a shortage: who gives up, in order, of the running requests and shared blocks lent.
    fn preempt<'s>(&mut self, requests: Candidates<'s, Request>, blocks: Candidates<'s, Block>,
                   shortage: Shortage) -> Vec<Victim<'s>>;
    /// Once a step, before `pick`: of the waiting requests lent, those that end now with an error.
    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>>;
    /// When an update replaces it: its soft state, for the schedule that replaces it (default none).
    fn save(&mut self) -> Vec<u8>;
    /// Before it serves in place of another: what that one saved (default ignores it).
    fn restore(&mut self, state: Vec<u8>);
}
```

The same schedule decides at two places: every scheduler calls `pick` once a step over its worker groups, with the step's budget (`max_num_batched_tokens`, `scheduler_config.max_batch` and the captured buckets), and the leader calls it for each new request over the replicas' schedulers ([Replicas](#replicas)). A request `reject` picks ends with the error kind `rejected` (OpenAI `503`, `request_rejected`). Beside the schedule, a submission beyond `scheduler_config.max_queued_requests` waiting requests or `server_config.max_concurrent_requests` is refused as overloaded. A schedule's answer that names what it was not lent, a trap, a call past `scheduler_config.schedule_fuel`, and a ready request left without progress past `scheduler_config.starvation_timeout` are the package's fault: the scheduler serves the schedule the registration covered (the built-in one) instead, and an update on trial rolls back. A schedule composes others mounted at child paths (`register::schedule_at`), as `hierarchical` does.

```rust
// The deployment's main: one schedule for the prefill groups, one for the decode groups.
fn main() {
    hierarchical::register(hierarchical::Division::role());
    hierarchical::register_child(hierarchical::PREFILL, shortest_first::ShortestFirst);
    hierarchical::register_child(hierarchical::DECODE, arrival::Arrival::default());
}
```

The `packages/schedules` library crate provides built-in `SchedClass` policies (which also compose statically via `Compose<A, B>`):

| Package | Decision |
| --- | --- |
| `arrival` | The built-in schedule: running requests in arrival order; each waiting request to the group computing the fewest requests among those with room for it; in a shortage the unheld cached blocks least recently read, then the short group's lowest-priority latest request |
| `shortest-first` | Waiting requests admitted by the fewest pending tokens first |
| `priority` | Requests ordered by `priority()`, then fewest generated tokens, then arrival |
| `chunked-prefill` | Decodes first, then each prompt at most `chunked_prefill_size` tokens a step |
| `deadline` | `register(deadlines)`: rejects a waiting request whose wait plus estimated prefill exceeds its priority's deadline |
| `prefill-share` | Decodes first, then prompts within a stated share of the step's tokens |
| `cache-aware` | Each waiting request to the group holding most of its prefix |
| `disaggregation` | Prompts on the first groups, generated tokens on the rest, in a ratio that follows demand |
| `pd-schedule` | `register(targets, pinned)`: prefill and decode disaggregation whose ratio follows the TTFT and TPOT targets, with cache-aware prompt placement |
| `speculation` | A decoding request verifies the drafts whose survival is at least a stated bound |
| `reclaim` | In a shortage every shared block first, then the short group's lowest-priority latest requests |
| `hierarchical` | `register(division)`: each decision divided between the schedules mounted at its child paths, by role (prefill and decode) or by tenant (cache isolation key) |

### Runner

How a step executes is the deployment's **runner**: the implementation of `hlse::runner::Runner` (`buckets`, `warm_up`, `run`) registered with `hlse::register::runner`. Capture and replay are the base's; the runner decides which shapes it captures (`hlse::compute::capture`) and, every step, whether it replays a graph (`hlse::compute::replay`) or executes eagerly (`hlse::compute::execute`), at the smallest prepared shape that holds the step. A deployment that registers none is served by `packages/runners/graph-runner`, which captures every prepared shape of [`cuda_graph_config`](#cuda_graph_config); `hlse::runner::EagerRunner` captures nothing, and `hlse::runner::GraphRunner::new(buckets)` captures the given buckets. A change of the runner is a `generation`.

```rust
// The deployment's main: execute every step, capturing nothing.
fn main() {
    qwen3::register();
    hlse::register::runner(hlse::runner::EagerRunner);
}
```

### Controllers

A controller proposes the deployment's next options: an implementation of `hlse::controller::Controller` (`period`, `tune`, and `target_lost`) that the deployment's `main` registers under its name with `hlse::register::controller`. It runs in the engine's WebAssembly runtime: `tune` is called every `period`, at each lifecycle event the deployment records (`hlse::controller::events()`) and, during an update's trial, at each report of the trial's schedulers, with the serving options (`hlse::options::Options`: `model`, `max_model_len`, `max_num_batched_tokens`, `max_running_requests`, `chunked_prefill_size`, `tensor_parallel_size`, `data_parallel_size`), and it reads the deployment's time series with `hlse::stats::stats(name)` (`.window(span).p99()`, `.p50()`, `.rate()`). What `tune` returns, unless `None` or the same options, is submitted as an update whose revision names the controller as its `submitter`, with the effects its options declare: the options it changed take its values and every other option keeps the serving revision's. During a trial `hlse::controller::trial()` states the kept side's options, and an answer equal to them rolls the update back. Options the deployment refused are not submitted again from the same controller while the same revision serves.

Every policy package implementing `hlse::Checkpointable` (`Schedule`, `Allocator`, `KvConnector`, and `Controller`) has its soft state persisted by the leader daemon through one unified path: the daemon captures updated state bytes after controller evaluations and before epoch launches or daemon handovers, restores them before the first scheduling step or controller call on a new epoch, replaced engine, or reloaded package, and carries them across in-place daemon restarts and cross-host leader switchovers.

```rust
// The deployment's main: halve the chunk while p99 TPOT misses 50 ms, double it while p99 TTFT
// misses 1 s, within [512, 8192].
fn main() {
    chunk::register(chunk::Bounds {
        tpot: std::time::Duration::from_millis(50),
        ttft: std::time::Duration::from_secs(1),
        low: 512,
        high: 8192,
    });
}
```

The built-in controllers in `packages/controllers`:

| Controller | Returns |
| --- | --- |
| `chunk` | `chunked_prefill_size`: halved while p99 TPOT is over `tpot`, down to `low`; doubled while p99 TTFT is over `ttft` and TPOT is not, up to `high` |
| `layout` | `tensor_parallel_size` and `data_parallel_size`: tries each unmeasured listed `(tp, dp)` layout once per running-request range, publishes every measured throughput as `hlse_layout_tokens_per_second`, and thereafter switches only when another layout's measured throughput exceeds the serving one's by more than `margin`. Applies only to deployments describing their parallel layout with `tensor_parallel_size` and `data_parallel_size` (deployments using custom explicit `worker_groups` layouts or unlisted sizes are left untouched). |
| `trial` (built in) | The kept side's options, which rolls the update back, when a threshold of its `Thresholds` is passed ([The trial controller](#the-trial-controller)) |

#### The trial controller

The built-in packages register the trial controller (`packages/controllers`) under `trial` with `trial::Thresholds::default()`, which states no threshold and rolls an epoch update back when it loses a target. A deployment states its thresholds by registering `trial` again in its `main`, which covers the built-in registration; a deployment whose thresholds state no readable bound does not load. Before a kernel generation prepares or a successor epoch promotes, the on-demand colocated `Sanitizer` evaluates the candidate on real `ReplayBuffer` traffic under [`sanitizer_config`](#sanitizer_config) ([admin](admin.md#the-sanitizer)).

```rust
// The deployment's main: roll a trial back once a tenth of its requests failed, or once its
// steps over the last 30 s take 20% longer than the previous epoch's before the switch.
fn main() {
    trial::register(trial::Thresholds {
        failure_rate: Some(0.1),
        step_time_regression: Some(0.2),
        window: Some(std::time::Duration::from_secs(30)),
        ..trial::Thresholds::default()
    });
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `failure_rate` | `None` | The trial rolls back when the share of failed inference requests exceeds this threshold in (0, 1]. The controller uses the same cumulative counts as the trial status. It includes every request ending after the trial began, even within the first partial second. |
| `step_time_regression` | `None` | How much longer than the previous side's average step before the switch the target's may take over the last `window`, as a positive fraction (`0.2` for 20%) |
| `throughput_regression` | `None` | How much lower than the previous side's token throughput before the switch the target's may fall over the last `window`, as a positive fraction |
| `window` | `None` | The span the regressions average over; required, and nonzero, with either regression |
| `metrics` | `{}` | Bounds on any series of the deployment by name: the most it may add up over the trial, zero or more |
| `target_lost` | `TargetLost::Rollback` | What an epoch update's lost target makes of the update: `Rollback` rolls it back at once; `Relaunch` starts the lost process again in its place and the trial goes on |

While an update is on trial the leader publishes `hlse_trial_requests_ended_total`, `hlse_trial_requests_failed_total`, `hlse_trial_step_seconds`, `hlse_trial_tokens_per_second`, and the previous side's `hlse_trial_kept_step_seconds` and `hlse_trial_kept_tokens_per_second` over `update_config.baseline` before the switch; the update's status shows them under `update.trial` ([admin](admin.md#status)). Independently of the thresholds, a fault of the successor (an error that leaves a main process unusable, a stalled job, non-finite logits) rolls the trial back.

### Processors

A chat request is rendered into a prompt, and its response parsed into reasoning, content and tool calls, by the processor registered for the checkpoint's architecture (the first of `architectures` in its `config.json`). Each model package binds its processor to the checkpoint's tokenizer, chat template and generation defaults; the built-in packages carry Qwen3, Qwen3.6 and the Qwen4 experiment, and other families (`packages/models/`) are packages a deployment depends on. A deployment covers the processor of an architecture by registering an implementation of `hlse::handler::Processor` (`render`, `parse`, `delimiters`) at it with `hlse::register::processor`. An edit of a processor is a `program` change: requests that arrive once it converged use the new one, and requests in flight keep theirs. [`chat_config`](#chat_config) states the template and parsing options every processor reads.

### Handlers

For a video deployment, `GET /v1/capabilities` lists the accepted JSON and multipart field names in `video.request_fields` and the prompt token limit in `video.max_prompt_tokens`. The flags `video.media.data`, `video.media.http` and `video.media.file` indicate whether the deployment accepts inline data, HTTP or HTTPS URLs and local file URLs, respectively. The configured network and directory restrictions still apply. The total media limit in bytes is `video.media.max_request_bytes`, which is null for an unbounded total. The processor describes model-specific constraints in `video.model`, and `video_jobs` states the daemon's retention limits.

A synchronous video response (`POST /v1/videos/sync`) is the video itself; its headers state the shape it generated and where the request's time went:

| Header | Value |
| --- | --- |
| `x-video-size`, `x-video-num-frames`, `x-video-fps` | The generated raster as `WxH` in pixels, the number of frames and the frame rate |
| `x-inference-time-s` | Seconds the request spent in the phases of its generation, with three decimals |
| `server-timing` | The inference time as the Server-Timing metric `generation;dur=<milliseconds>` |
| `x-stage-durations` | A JSON object of the seconds the request spent in each stage, by stage name |

The stages are `queued`, from the request's arrival at its engine's scheduler to its admission; `preparing`, its calls before the denoising steps (encoding the prompt, drawing the noise, conditioning); `denoising`, the schedule's steps; and `decoding`, its calls after them (decoding the audio and the video and muxing the response's container). The scheduler measures them on its monotonic clock by cutting the request's time at its admission and at each of its calls that lands: the interval that ends at an admission is `queued`, and the interval that ends at a landed call belongs to the call's phase. `preparing`, `denoising` and `decoding` therefore sum to the inference time, and the four stages sum to the request's time on the engine, from its arrival to the landing of its last call. The time before the request reaches the scheduler (reading its body, fetching its condition media) and after its last call (writing the response) belongs to no stage. A request that an epoch change or a lost engine moved to another engine computes its calls again there, and its durations sum the time on every engine that computed it.

A background job's document (`GET /v1/videos/{id}`) states the same values as `inference_time_s` and `stage_durations`, summed over the progress its engine reported so far; both are null before the first report. During an update between builds, a request computed by an engine whose build reports no time has no timing: its synchronous response carries none of the three timing headers, and its job's two values stay null.

Every network protocol and endpoint is a handler: an implementation of `hlse::handler::Handler` (`accept`, `respond`) registered at its path with `hlse::register::handler`. The built-in protocol packages are `http-api` (HTTP framing and `/health`), `openai` (`POST /v1/chat/completions`, `/v1/completions`, `GET /v1/models`, `/v1/videos` and its subpaths, `GET /v1/capabilities`), `telemetry` (`/metrics`), `sql-query` (`/admin/query`), `kv-events` and `dynamo` (`/dynamo`). A request goes to the handler registered at the most specific path covering its path, and at one path the deployment's registration covers the built-in one; a path no handler covers is `404` (`route_not_found`). `accept` translates a protocol request into the base's typed request (`hlse::request::Request::generate` with an `hlse::request::Generate`, `Request::video`, or an operation on a kept job record) or answers it whole; `respond` turns the request's outputs into the protocol's response. A handler keeps nothing between calls: protocol state is returned in `Response::state` and handed back with the next call. A package may dial out only to addresses `server_config.egress` lists.

```rust
// The deployment's main: a plain-text endpoint, and the built-in chat endpoint wrapped
// (`tests/deployments/qwen3-echo`).
fn main() {
    qwen3::register();
    hlse::register::handler("/v1/echo", Echo);
    hlse::register::handler("/v1/chat/completions", Greedy);
}
```

### Dynamo

The built-in `dynamo` package serves Dynamo's TCP request plane at `/dynamo` and streams each response to the frontend's response server, whose address must be an entry of `server_config.egress` (pin it on the frontend with `DYN_TCP_RESPONSE_STREAM_HOST` and `DYN_TCP_RESPONSE_STREAM_PORT`). A deployment registers as a Dynamo worker by calling `dynamo::register_with(settings)` in its `main`:

```rust
fn main() {
    let mut settings = dynamo::Settings::new("etcd.internal:2379", "10.0.0.5:8000", 16);
    settings.served_model_name = Some("qwen3".to_owned());
    dynamo::register_with(settings);
}
```

The worker registers through etcd's JSON gateway at `Settings::etcd` (listed in `server_config.egress`) under a lease of `lease_ttl`, its model card stating `block_size` (`kv_cache_config.block_size`) and its instance reachable at `Settings::address`; its data-parallel ranks are the deployment's replicas. With `planner` set (the default) it applies Dynamo planner decisions for decode workers as `data_parallel_size` updates. With `events` set (a port), scheduler `n` publishes Dynamo KV events on a ZMQ PUB socket at that port plus `n`, which needs `kv_events_config.endpoint` stated.

### Model packages

A model package registers, with `hlse::register::model`, an implementation of `hlse::model::Model` (`blocks`, `open`, `contexts`, `next`, `forward`, `compute_logits`) for a checkpoint architecture, which the engines serve in place of their built-in family of that architecture ([Model packages](architecture.md#model-packages)). Each rank opens the model at its place in the `DeviceMesh`; the model declares its blocks, which the [deployment layout](#deployment-layout) places, and its contexts (its KV cache, recurrent states and draft cache), which the KV cache lays out. A change of the deployment's module is a `generation` when the model it computes reads the weights the serving epoch holds: the serving engines open the model in the new module beside the serving one over the same weights, capture every graph with it, and switch at a step boundary. A module whose model reads weights the serving epoch does not hold (another checkpoint mapping, another layout of a weight, another derived table) changes the epoch's weights, and its change is an `epoch` ([Updates](admin.md#updates)).

### Effects

Every option declares how a change of it takes effect, and a change takes the heaviest effect its options need, merged per process.

| Effect | What happens |
| --- | --- |
| `step` | Takes effect at each scheduler's next step (the step values) or the daemon's next operation, and converges at once |
| `program` | An edit of host code alone in the modules (a `Schedule`, `Allocator`, `Handler`, `Processor`, `Controller`, `KvConnector` or `Probe`) that leaves the module's device slice unchanged: swapped at the next step boundary, with no graph captured, converging at once |
| `order` | The experts' new order (`moe_config.expert_order`) is prepared beside the batches and committed at one computation boundary, converging at once |
| `generation` | A change of a module's device code (a `Model`, `Kernel`, `Runner` or `Tier`), a kernel source, or a graph-shaping option (`cuda_graph_config`, `max_logprobs`, `speculative_config`): the serving engines compile and load the new kernels through `builder_config`, verify them with the on-demand `Sanitizer`, capture their graphs beside the serving ones and switch to them, as an update on trial |
| `epoch` | New engines start beside the serving ones, verify with `Sanitizer`, migrate in-flight requests, and the previous epoch drains, as an update on trial |
| `daemon` | The daemon executes a dual-process `Switchover` (`Checkpoint`/`Restore` to a started successor process via `serve --succeed FD`, [Dual-process daemon switchover](admin.md#dual-process-daemon-switchover)), keeping every connection, `Wal` request record and `StorageServer` block, and its successor applies the rest of the change; an update run by another `hlse` executable starts that executable as the successor |

An update on trial (`generation` or `epoch`) commits by itself once it served for `update_config.trial` with no fault and no threshold rolling it back. The options tables below state each option's effect where a section's options differ.

### A deployment's servers

Each node of a deployment runs the daemon (`hlse serve`), the node's state-holding process, and its `hlse engine` processes started from the daemon's image. Current-build epochs on a node are multiplexed inside a resident `hlse engine` host process (`--host-control`), sharing one device runtime (resident primary CUDA contexts, coarse VMM `SlabPool`, and intra-process `CopyEngine` for same-PID local KV copies) while isolating each epoch's kernel sources via thread-scoped `SourceScope`; cross-build upgrades launch an isolated standalone `hlse engine` process. The daemon serves the deployment's storage on the node itself, `StorageServer` ([The Storage Server](architecture.md#the-storage-server)), configured by [`storage_config`](#storage_config); copies between separate OS processes or across hosts run in its Transfer Server, a child process that holds the CUDA contexts those copies need. Kernels compile in build jobs ([`builder_config`](#builder_config)), and every engine builds the deployment's module itself (the daemon executes no package code). No server is shared between deployments, and each GPU belongs to one deployment: before an engine starts, the daemon claims its GPUs in the node's GPU registration file (`hlse-gpus` in the system's temporary directory), and a GPU another deployment holds refuses the start, naming the holder. GPUs are named by their CUDA ordinal on the node, through `CUDA_VISIBLE_DEVICES` when the daemon's environment narrows its devices. `hlse storage-server status` and `hlse storage-server list` print the running `StorageServer`'s readiness record and what it holds.

### Media component

Every probe, decode, encode and mux of audio and video runs in the media component, `hlse-media`, a program each process that handles them starts as a child (`backends/media`): a video deployment's engines encode its videos there, and a request's audio inputs and reference videos are probed and decoded there. Images are not ([Image inputs](#image-inputs)). The media component links an FFmpeg built with libx264, which makes it a work under the GPL-3.0-or-later, so it is a separate, optional component installed apart from `hlse` ([its README](../backends/media/README.md)): `uv pip install ./backends/media/package` (or `--extra media` of the repository's environment), or `cargo build --release -p media --bin hlse-media --features vendored`. A process finds it by the first of:

1. `HLSE_MEDIA_BIN`, the path of the executable named explicitly; a path there that is not an executable file is an error, and nothing else is searched.
2. `hlse-media` beside the running `hlse` executable's own file.
3. `hlse-media` in the directories of `PATH`.

A host that serves chat, with or without image inputs, needs no media component. On a host where it is found nowhere, a video deployment's start, or an update to one, is refused with an error that begins `this host cannot serve a video deployment`, and a request whose audio or video input needs it fails with the same error. Every node of a video deployment needs it.

### Image inputs

An image input, of a chat model as of a video model, is read in the engine's process by the `image` crate's Rust decoders (`backends/media`, MIT OR Apache-2.0), so every installation reads images. The formats are those OpenAI's image inputs accept: PNG, JPEG, WebP and GIF (an animated GIF's first frame), detected from the bytes, and each image is converted to RGB with its EXIF orientation applied. Another format, bytes that do not decode, and an image of more than 178,956,970 pixels are refused with the request; a chat request's image arrives as a base64 `data:` URL of at most 20 MB.

## Options

Each table states an option's name, its default, and its meaning. Effects follow the [Effects](#effects) table.

### Top level

| Option | Default | Effect | Meaning |
| --- | --- | --- | --- |
| `model` | Required, or `model_dir` | `epoch` | The Hugging Face checkpoint, `<owner>/<name>[@<revision>][/<folder>]`: a repository at its default branch or a branch, tag or commit, and the folder that holds the checkpoint when it is not the root. The leader resolves the revision to its commit, downloads what the standard Hugging Face cache (`HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`) lacks, and records the commit in the revision; `HF_ENDPOINT`, `HF_TOKEN` and `HF_HUB_OFFLINE=1` apply. A root `config.json` is a transformers checkpoint, a root `modular_model_index.json` a diffusers modular pipeline (a video model) |
| `model_dir` | Unset | `epoch` | A local checkpoint directory, read in place, instead of `model`; stating both is refused |
| `served_model_name` | `model` or `model_dir` | `step` | The model name the API serves; a request naming a former name is refused |
| `max_model_len` | The checkpoint's `max_position_embeddings` (top level or under `text_config`) | `epoch` | Longest sequence a request may reach, in tokens |
| `lora` | Unset | `epoch` | A weight adapter fused into a video model's weights at load, for every request: a Hugging Face repository or folder resolved as `model` is, holding the adapter and the contract of the student it is, each in the file its family declares (MiniMax-H3: `adapter_model.safetensors` and `fastvideo_inference.json`); the model, its schedulers and its request processor read the contract over the release's own files, and an adapter without one is refused; video models only |
| `lora_dir` | Unset | `epoch` | The adapter as a local directory, instead of `lora`; stating both is refused |
| `dtype` | `"bfloat16"` | `epoch` | Element type of parameters and activations: `bfloat16`, `float16` or `float32` |
| `load_format` | Unset | `epoch` | The weight loader format, in place of `load_config.format` when set |
| `mm_processor_kwargs` | `{}` | `epoch` | Options of the model's multimodal processor, which refuses one it does not take (MiniMax-H3: `reference_image_short_edge`, `enlarge_references`) |
| `max_running_requests` | `128` | `epoch` | Concurrently running requests, clamped to what the workers' memory holds |
| `max_num_batched_tokens` | What the captured prefill buckets bound a step to | `step` if no wider, else `epoch` | Token work admitted in one scheduling step, the budget each scheduler hands the schedule; it also bounds the prefill buckets captured. Chat models only |
| `max_logprobs` | `20` | `generation` | The most likely tokens a request may ask for at a position (`top_logprobs`, `prompt_logprobs`); a request asking for more is refused |
| `mem_fraction_static` | Required | `step` if lowered, else `epoch` | Each device's share, in (0, 1], for weights, static allocations, graph pools and the KV cache; a worker group's own `mem_fraction_static` overrides it for its ranks. Lowered, the KV cache gives back segments in place |
| `tensor_parallel_size` | `1` | `epoch` | Tensor-parallel ranks of each scheduler's group without `worker_groups`; refused beside `worker_groups` |
| `data_parallel_size` | `1` | `epoch` | Replicas, each a scheduler with its own KV cache and worker groups ([Replicas](#replicas)); with `worker_groups`, the groups that serve requests form the schedulers as equal consecutive blocks |
| `worker_groups` | Unset | `step` for queue depths and lowered shares alone, else `epoch` | The [deployment layout](#deployment-layout) |
| `hosts` | `[]` | `daemon` when one node becomes several or the leader moves, else `epoch` | The deployment's nodes, the leader first ([Nodes](#nodes)) |
| `engine_host` | The first rank's host, else the leader's | `epoch` | The host of `hosts` that runs the engine and the ranks without an explicit host |
| `paused` | `false` | `step` | Whether new requests wait in the daemon instead of reaching an engine; requests in flight go on |
| `asleep` | `false` | `step` | Whether the engines give back their KV cache and CUDA graph storage and keep their weights; new requests wait, and on waking token requests in flight are recomputed |
| `flush` | `0` | `step` | A counter: each change revokes every cached prefix page at the next step boundary |
| `adapters` | `{}` | `step` | LoRA adapters the workers hold (`[adapters]`), each a PEFT adapter directory under the name a request states as its `model`; chat models only ([admin](admin.md)) |

A checkpoint that declares its quantization in `config.json`'s `quantization_config` is read in the representation it declares; the producer served is ModelOpt (`quant_method: modelopt`: `NVFP4`, and `MIXED_PRECISION` exports of `FP8`, `NVFP4`, `W4A16_NVFP4` and `FP8_PB_WO` modules). Another producer's declaration is refused at load, naming the module.

**Derived package-module fields (`package`, `builtins`).** The daemon's lowered configuration (`backends/daemon/src/config/mod.rs`) also carries two internal top-level fields — `package` and `builtins` — that **cannot** be stated in `[package.metadata.hlse]` (specifying either key in `Cargo.toml` is refused when reading the manifest, `backends/daemon/src/package/mod.rs`). Instead, when `hlse serve` reads and lowers a deployment package, the daemon populates `package` automatically from the served root package (its directory, transitive path-package source digest, and `kernels/` digests whenever its dependencies reach `hlse`) and populates `builtins` automatically from the executable sysroot's `packages/builtins` source tree and digest. Both fields participate in revision diffing (`revision.toml` `changes`) with declared effect `generation`, which the revision records as `program` when only host-side Wasm code changed, and as `epoch` when the model of the new modules reads weights the serving epoch does not hold.

### `server_config`

How the client API responds; where the daemon listens is `admin_config`'s. Effect: `step`.

| Option | Default | Meaning |
| --- | --- | --- |
| `api_key` | Unset | Bearer token every `/v1/*` route and every Dynamo request-plane frame (`authorization: Bearer <key>` in its header map) requires; not empty, never printed |
| `request_timeout` | Unset | Time until a response head is sent, else `504`; streamed bodies are not bounded |
| `max_concurrent_requests` | Unset | In-flight chat and synchronous video requests above which requests are shed with `503` |
| `shutdown_timeout` | `"30s"` | Longest drain of in-flight requests at shutdown; `0` stops at once |
| `request_id_headers` | `false` | Add `X-Request-Id` to every response with the ID the request ran under (the client's, within `max_request_id`, else a generated one) |
| `max_request_head` | `"64KiB"` | Largest request head and chunked trailer section; larger is `431` |
| `max_request_body` | `"64MiB"` | Largest request body of every route but video submissions, which take `media_config.max_request_bytes` of base64 media on top; larger is `413` |
| `stream_keep_alive` | `"15s"` | Silence after which a server-sent-events response sends a keep-alive comment; `0` sends none |
| `max_request_id` | `128` | Longest client `X-Request-Id`, in bytes, taken as the request's ID |
| `retry_after` | `"1s"` | `Retry-After` of a shed request |
| `video_jobs` | `{ max_jobs = 1024, max_retained_bytes = "1GiB", retention = "1h" }` | Background video job records the leader keeps: at most `max_jobs` (beyond, `429` `job_capacity_exceeded`), at most `max_retained_bytes` of completed media (beyond, `507` `artifact_capacity_exceeded`), each kept `retention` after it finished |
| `egress` | `[]` | The addresses a package may dial (`<host>:<port>` or `unix:<absolute path>`); a dial of any other is refused, so empty admits none |

### `admin_config`

The daemon's listeners. The admin API is served apart, on the Unix socket `admin.sock` of the daemon's instance directory ([admin](admin.md#listeners)). Effect: `daemon`.

| Option | Default | Meaning |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | TCP address of the client API |
| `port` | `0` | TCP port of the client API; `0` picks a free one, which the readiness record states |
| `uds` | Unset | Unix domain socket of the client API instead of TCP |
| `join` | `29700` | The port the leader accepts the other nodes on, on every interface; nonzero for a deployment of several nodes |
| `node_lease` | `"30s"` | The lease under which nodes other than the leader run the deployment's processes ([Nodes](#nodes)); at least `"30s"` |

### `storage_config`

The settings of the Storage Server on every node ([A deployment's servers](#a-deployments-servers)). Effect: `step` for the settings the running server reads when it acts; `daemon` for `tcp`, `transfer_calibration`, `nixl_transports`, `buffer_pool_trace` and `server_trace` (and the two deadlines while a buffer pool trace records), which the server takes across a daemon switchover. A deployment of several nodes accepts other hosts on `0.0.0.0:0` unless `tcp` states an endpoint.

| Option | Default | Meaning |
| --- | --- | --- |
| `tcp` | Unset | TCP endpoint (`HOST:PORT`, port `0` picks one) on which the server also accepts other hosts; local connections only when unset |
| `host_reserve_gib` | `10` | Host memory, in GiB, that new host storage (host KV regions, host copies of weights) leaves to the host's other processes. A host KV region that no running epoch names, such as the host tier of a layout an update left, keeps its cached copies for a later epoch of its layout until new host storage does not fit; the regions unnamed longest then retire, only as many as cover the shortfall, and none when all of them together would not |
| `transfer_calibration` | The host's own record | The host's transfer calibration, the JSON `hlse storage-server calibrate --output PATH` writes. Unset, the server uses `hlse/transfer-calibration.json` in the user's state directory (`transfer-calibration-<devices>.json` when `CUDA_VISIBLE_DEVICES` names the devices), recording the host into it at its first start while its GPUs are quiet. Calibration happens only when the Storage Server starts: across a daemon switchover of a live update the server keeps the calibration its previous image copied by, or reads this record when it is current, and only times, with bounded copies, a path from another host the deployment now copies over that neither states; the next start remeasures records whose format, contents or paths no longer meet the deployment's needs. The server validates the entire record even if the format number matches. It renews an unreadable automatic cache using the default measurement settings. An explicitly named record must still identify the sampling method, devices and paths to remeasure. Filesystem access errors remain fatal. A deployment over several hosts needs NIXL READs timed (`calibrate --reads`), which needs the NIXL 1.5.1 and UCX packages and a usable RDMA port; `--mooncake-reads` times Mooncake Transfer Engine READs |
| `transfer_chunk_us` | `1000` | Duration of one chunk of the Transfer Server's copies at the link's bandwidth, in microseconds |
| `transfer_progress_ms` | `100` | Most frequent progress report of a transfer task, in milliseconds |
| `nixl_transports` | `"selected"` | Transports the Transfer Server's NIXL agent takes between hosts: `"selected"`, those UCX selects plus NVLink fabric handles when available; `"rdma"`, RDMA between processes and CUDA copies within one, without NVLink fabric bypass. NIXL transfers need the NIXL 1.5.1 and UCX packages installed on each host, so the loader's default path finds `libnixl_capi.so` |
| `child_restart_s` | `5` | Seconds before a child process (Mooncake connector, Transfer Server) is started again, doubled for each start in a row that failed |
| `child_restart_max_s` | `300` | Longest such wait, in seconds |
| `transfer_deadline_s` | `60` | Seconds a buffer pool's transfer of a request between worker groups may take before it fails |
| `put_deadline_s` | `60` | Seconds a buffer pool's put of host copies to the remote store may take |
| `shoot_down_s` | `60` | Seconds a killed or exited process may take to leave every GPU it held before the shoot-down fails (the GPU then needs a reset) |
| `buffer_pool_trace` | Unset | Directory to record every buffer pool's inputs in, for `tools/verification/` |
| `server_trace` | Unset | Directory to record the server's trace in, for `tools/verification/device-storage` |
| `peer_hosts` | Set from `hosts` | The deployment's other hosts, for which each GPU keeps room in its quota for incoming transfer staging |
| `peer_staging_bytes` | Unset | Optional per-peer transfer staging cap on each exposed GPU or host end, in bytes; when unset, staging is bounded only by the host's available device or host quota |
| `handoff_transports` | `["nixl"]` | RDMA `Transport` backends cross-host KV migration (`KvConnector`) may use: `"nixl"` and `"mooncake"` (Mooncake Transfer Engine, which needs the Mooncake 0.3.13.post1 package with `libtransfer_engine.so` on each host); empty, a cross-host decode replica recomputes the prompt ([Replicas](#replicas)) |

### `load_config`

Effect: `epoch`.

| Option | Default | Meaning |
| --- | --- | --- |
| `format` | `"safetensors"` | The weight loader (`load/<format>/<dtype>`): `"safetensors"` reads the checkpoint's safetensors files; `"dummy"` reads only `config.json` and fills deterministic synthetic weights. The top-level `load_format` overrides it |

### `kv_cache_config`

Effect: `epoch`, except `prefix_caching` and `host_tier` switched off (`step`), `checkpoint_interval` (`step`), and `boundary_interval`, `prefetch_timeout_base`, `prefetch_timeout_per_ki_token` and `lease` (`step`). Every rank's device KV cache is backed by a single dynamic VMM-aligned physical segment pool (`Arena`, with no static read-only/writable split), sized to the resident engine's coarse physical `SlabPool` granularity (the smallest power-of-two multiple of hardware CUDA VMM granularity that covers the GPU's memory within the POSIX `FD_SETSIZE` exportable-handle bound, recycled across co-resident epochs, alongside hardware VMM granularity-aligned `StorageServer`-retained segments) and accounted strictly by exact `DeviceStorage` requests and serialized per-process NVML device windows. When an update encounters a GPU memory shortfall, unheld cached KV blocks are offloaded to temporary host storage rather than dropped (`host_tier = false` keeps steady-state capacity unchanged).

| Option | Default | Meaning |
| --- | --- | --- |
| `arena_bytes` | The device storage left after weights, workspaces and graphs | Bytes of each rank's single dynamic device `Arena`, which holds every context's pages |
| `block_size` | `64` | Tokens per page of the cache group with the widest token rows, a power of two |
| `dtype` | Each layer's compute type | `bfloat16`, `float16`, `float32` or `float8_e4m3fn`. A `float8_e4m3fn` cache keeps one F32 scale per page and field; a host copy of a block (`host_tier`, or a switch's temporary host storage) holds the block's pages and then those scales, so a block loaded back is bit for bit the one stored. A model whose cache holds its own encoding (DeepSeek-V4.1) refuses any type but the one it declares |
| `dtypes` | `{}` | Element type by context kind, in place of `dtype` for that kind: `full_attention`, `sliding_window`, `draft` (vLLM's `--kv-cache-dtype-skip-layers`) |
| `prefix_caching` | `true` | Reuse and retain cached prompt prefixes across requests |
| `host_tier` | `true` | With `prefix_caching`, offload prompt pages to `HostCache` on each host's `StorageServer` and load them back on a later prefix match; setting `false` disables steady-state host caching while still permitting temporary switch-time host offload, within `host_gib`, on GPU memory shortfall |
| `host_ratio` | `2.0` | With `host_tier` and no `host_gib`, the `HostCache`'s tokens over the device KV cache's (SGLang's `--hicache-ratio`). The `StorageServer` admits the tier whole against the host memory available when the epoch opens, less `host_reserve_gib`, and an epoch whose tier does not fit fails to open with the bytes the host lacks. The tier, sized by `host_ratio` or by `host_gib`, is split over the model's contexts by what a cached prefix stores of each: a block of every appended context per `block_size` positions, and room for a recurrent state's checkpoint wherever a block ends on a multiple of `checkpoint_interval`, the most checkpoints a prefix stores |
| `host_gib` | Unset; required with `prefix_caching` and `host_tier = false` | The host memory, in GiB, the deployment's KV may take on each host. With `host_tier`, the size of `HostCache`, in place of `host_ratio` (SGLang's `--hicache-size`), admitted as `host_ratio`'s size is. Without `host_tier`, the most the temporary host storage an update's reclaim offloads cached blocks to takes together, so a package that caches prefixes without a host tier must state it: `hlse serve` refuses the package otherwise. A switch whose cache tail needs more host memory than `host_gib` is refused with the host bytes it lacks. A deployment that owns its hosts states the host's total memory less what the host does not have available while the deployment serves, what its daemon and engines grow by during a switch, and the Storage Server's `host_reserve_gib` |
| `mooncake` | Unset | With `host_tier`, keep `HostCache`'s pages in Mooncake Store and prefetch long hits back: `master` (`host:port`, required), `metadata` (`"P2PHANDSHAKE"`, the default, or an `http://`, `etcd://` or `redis://` URL), `transport` (`"tcp"`, the default, or `"rdma"`), `device` (RDMA devices, automatic when empty), `segment_gib` (host memory each host contributes, `0`), `events` (the master's KV event publisher, `host:port`). Needs the Mooncake 0.3.13.post1 package on each host, whose `libmooncake_store.so` (built with `WITH_STORE_C_SHARED`) the loader's default path finds |
| `boundary_interval` | `64` | With `host_tier`, the pages between the aligned boundaries a long prompt offloads its sliding windows before |
| `prefetch_timeout_base` | Unset | Optional base time a copy of cached blocks may take whatever its size before the scheduler gives it up and computes those tokens (SGLang's `prefetch_timeout_base`); when both `prefetch_timeout_base` and `prefetch_timeout_per_ki_token` are unset, copy deadlines are derived from measured link bandwidth |
| `prefetch_timeout_per_ki_token` | Unset | Optional additional time such a copy may take beyond the base for every 1024 tokens |
| `lease` | Unset (falls back to `admin_config.node_lease`, `"30s"` by default) | How long a prefill replica keeps a migrated request's KV for the decode replica's import, at most ([Replicas](#replicas)) |
| `write_protection` | `"always"` | Hardware write-protection mode for device KV storage (`"always"` or `"off"`). `"always"` maps the single dynamic physical segment pool through dual read-only and writable virtual windows separated by an unmapped guard page (zero static partition split, zero steady-state VMM calls), with hardware read-only device page tables (`DeviceTables`) and stream-ordered copy-on-publish of committed blocks; `"off"` disables KV and page-table dual mapping while retaining hardware read-only weights, host-RAM `Wal` fault recovery, and `Sanitizer`. Effect: `epoch` |
| `checkpoint_interval` | `64` | Periodic recurrent-state checkpoint interval in positions (matching `block_size`), published into the read-only KV window for soft-fault and hard-fault `Recovery`. Effect: `step` |

### `scheduler_config`

The limits each scheduler obeys and hands the schedule ([Schedule](#schedule)). Effect: `step`.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_queued_requests` | Unbounded | Waiting requests, and finished ones with undelivered events, before a submission is refused as overloaded |
| `chunked_prefill_size` | The step's token budget | Prompt tokens one request prefills in one step; chat models only |
| `max_batch` | `128` | Calls assembled into one forward batch, clamped to the captured buckets and `max_running_requests` |
| `schedule_fuel` | `10000000` | Wasmtime fuel each call into the schedule may consume per 256 candidates it is lent; a call past it is the package's fault |
| `starvation_timeout` | Unset | Optional bound on how long a ready request that waits for no transfer may go without progress before the stall is treated as the schedule's fault; positive when set, disabled when unset |
| `prefetch_min_tokens` | Unset | Optional smallest prefix-hit deepening worth fetching from another tier, in tokens |
| `balance_abs_threshold` | `32` | Minimum running-request gap (`max - min`) required before cache-aware placement treats replicas as imbalanced and overrides prefix affinity with least-loaded selection |
| `balance_rel_threshold` | `1.0001` | Minimum running-request ratio (`max > min × balance_rel_threshold`) required alongside `balance_abs_threshold` before cache-aware placement overrides prefix affinity with least-loaded selection |

### `speculative_config`

Speculative decoding with the model's drafter: the multi-token-prediction layer its checkpoint declares (`mtp_num_hidden_layers`), or a drafter released as a checkpoint of its own (`model`, `model_dir`). Every step, a decoding request's verification evaluates its last token and its drafts and commits the drafts the method accepts plus the model's token after them. Chat models only. Effect: `generation`.

| Option | Default | Meaning |
| --- | --- | --- |
| `num_speculative_tokens` | Unset (`0` when `[speculative_config]` is omitted; checkpoint native `dspark_block_size` / drafter `block_size` when `[speculative_config]` is stated without it) | The most draft tokens a verification carries per request (vLLM's `speculative_config.num_speculative_tokens`); `0` explicitly disables speculation. The draft cache is laid out whatever the count, so a later generation can start or stop drafting |
| `rejection_sample_method` | `"standard"` | How drafts are accepted (vLLM's names): `"standard"`, a draft stands when the model's own sample at its position equals it (speculative sampling over sampled drafts), keeping the model's distribution; `"block"`, block verification (Sun et al., 2024); `"synthetic"`, acceptance by `synthetic_acceptance_length` whatever the tokens, for measurement at a fixed acceptance |
| `draft_sample_method` | `"greedy"` | How the drafter chooses each draft: `"greedy"`, its argmax; `"probabilistic"`, a draw from its distribution at the request's temperature, kept per request slot for the verification. A model whose verification reads only argmax drafts (Qwen3.6's MTP layer, DeepSeek-V4.1's DSpark) refuses it and `"block"` |
| `model` | Unset | The drafter as a Hugging Face checkpoint, `<owner>/<name>[@<revision>][/<folder>]`, resolved as the top-level `model` is (vLLM's `speculative_config.model`); unset, the model drafts with the drafter its own checkpoint carries |
| `model_dir` | Unset | The drafter as a local checkpoint directory instead of `model`; stating both is refused |
| `synthetic_acceptance_length` | Unset | Mean tokens a verification commits under `"synthetic"`, in `[1, num_speculative_tokens + 1]`, resolved to vLLM's minimum-variance acceptance rates; stated exactly when the method is `"synthetic"` |

### `migration_config`

A token request moves to the engine that serves next when its epoch parks for an update or a rollback, or loses its workers, and continues after the last token it delivered. Effect: `step`.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_migrations` | `3` | Migrations caused by lost workers, a lost engine process or a failed epoch on trial that a request survives; migrations of an update or a rollback are not counted |

### `update_config`

How an update keeps and judges what it replaces ([admin](admin.md#updates)); when a trial rolls back by itself is [the trial controller](#the-trial-controller)'s decision. Effect: `step`, from the next update on; during an epoch update, a package that differs in `in_flight` and `share` alone steers that update.

| Option | Default | Meaning |
| --- | --- | --- |
| `trial` | `"30s"` | How long an update is on trial before it commits by itself |
| `in_flight` | `"keep"` | How requests an epoch's switch migrates continue on a target of other numerics: `keep`, with the state they reached; `recompute`, computing their state again from their tokens |
| `share` | `1` | Fraction of the moved replicas' new requests the targets take during the trial, in `[0, 1]`. Every update refuses a share below `1`: a generation moves every request at once, and an epoch update hands every request over at one step boundary |
| `transfer_slowdown` | Unset | How much longer than before the change a serving scheduler's step may take while the successor prepares, as a positive fraction, past which the leader halves the byte budgets of the change's transfer links until the steps are back within it. Measure it on the target hardware and workload by comparing serving step times with the Transfer Server copying into the serving GPU at fractions of a link's budget; unset, transfers take their links' whole budgets |
| `baseline` | `"60s"` | Span of serving steps before a preparation or switch that the baseline step times are read from |
| `baseline_batches` | `20` | Fewest batches of one batch-size range that make a baseline in that range |
| `trace` | Unset | Directory the leader records its convergence trace in, for `tools/verification/convergence` |
| `post_commit_stall_rollback_count` | `0` | Consecutive post-commit engine losses (`Stalled`, fatal `Fault`, or unexpected process exit on a serving revision without an intervening completed healthy request) before the leader marks that serving revision's engine digest unavailable and rolls back automatically to the most recent earlier converged revision (`0` disables automatic post-commit rollback) |

### `device_config`

Places ranks without a deployment layout: each option is refused beside `worker_groups`. Effect: `epoch`, except `queue_depth` (`step`).

| Option | Default | Meaning |
| --- | --- | --- |
| `device` | `"cuda"` | Device kind of every rank: `cuda`, `cpu`, or `meta` (shapes without storage) |
| `devices` | `[]` | Each rank's CUDA device index on its host, in rank order. Empty, a deployment's start numbers each host's ranks from zero, and an epoch update or a recovery whose target states none of `devices`, `device` and `worker_groups` places each host's ranks among the GPUs the numbering gives that host so that they find the most of their weights already on their GPUs, then the least link time ([Copy manifests](architecture.md#the-storage-server)); a host that retains none of the target's weights keeps the numbered order, ranks never move to another host, and a change in place keeps the devices the engines run on. A host that cannot describe the target refuses the change |
| `worker_hosts` | `[]` | Hosts after this one the ranks spread across, in equal blocks |
| `queue_depth` | `2` | Batches in flight per rank |

### `moe_config`

Chat models only.

| Option | Default | Effect | Meaning |
| --- | --- | --- | --- |
| `expert_parallel` | `false` | `epoch` | Shard routed experts, each rank holding whole experts: across schedulers of one rank each (`data_parallel_size` above one, forming one intra-host expert union per host of equal size `>= 2`), or over each scheduler's tensor-parallel ranks; refused with pipeline or sequence splits |
| `expert_order` | The checkpoint's order | `order` | For each routed expert layer, by module path, the logical expert IDs in the order of the physical slots that hold them |
| `beside_rows` | `1024` | `epoch` | Rows per rank of an expert union's middle capture class (a few prompts prefilled beside decodes) |

### `cuda_graph_config`

Effect: `generation`: the serving engines capture the new buckets beside the serving graphs and switch to them at a batch boundary.

| Option | Default | Meaning |
| --- | --- | --- |
| `decode_batch_sizes` | The worker's buckets | Decode batch sizes captured, strictly increasing |
| `prefill_token_sizes` | The worker's buckets | Prefill token counts captured, strictly increasing; those above `max_num_batched_tokens` are left out |

### `worker_config`

Effect: `step` for `watchdog_timeout`, `join_timeout` (read by the next process start), `report_period` and `copy_budget`; `epoch` for `standby`, `standby_storage`, `host_threads`, `host_queue_depth` and `device_check`.

| Option | Default | Meaning |
| --- | --- | --- |
| `watchdog_timeout` | `"150s"` | Time a job may stay in flight on a worker before it is reported stalled, which fails the epoch (an update on trial rolls back); positive when set |
| `join_timeout` | `"5m"` | How long the main processes of an epoch spanning several hosts wait for one another as they start |
| `report_period` | Unset (runtime cadence, `"1s"` for periodic scheduler stats) | Optional reporting interval for each main process's metrics and each scheduler's statistics; positive when set |
| `copy_budget` | Unset (no cap) | Optional byte cap, summed over a worker group's ranks, on the page moves one batch carries (a larger move starts alone) and on the host-tier stores a group has in flight; the block copies between device and host memory start with the next batch whatever their size, and a batch's output never waits for them |
| `host_threads` | Half the CPUs the process may run on | Threads of a main process's host work: its media pool and condition media conversion |
| `host_queue_depth` | `4` | Tasks one media pool thread has room for |
| `standby` | `false` | Keep a parked standby beside every node's main process of the serving epoch, promoted in place on `Failover` when its failure domain fails; each holds its own CUDA context, graph pools and workspaces within `mem_fraction_static` |
| `device_check` | `false` | Check every device operation of the epoch's engine processes, from each process's first one on, against the verified device model, and report what was checked and refused ([admin](admin.md#checking-the-device-interface)); a refused operation is counted and serving goes on. Off, the processes run no checker |
| `standby_storage` | `"auto"` | How a parked standby keeps its graph pools, scratch, expert all-to-all workspaces and NCCL communicators: `resident`; `suspended`, released and restored at promotion; `auto`, resident while every device keeps a tenth of its storage free beside it. A domain whose standby would be suspended keeps none when the host storage of one of its nodes cannot hold the graph pools, counting what the host regions no running epoch names return as they retire |

### `sanitizer_config`

Pre-switch in-process full-SM sanitizer configuration ([admin](admin.md#the-sanitizer)). Runs on demand inside `hlse engine` (`0` idle threads at cold start) colocated on the serving GPUs' shared `PrimaryContext` with all SMs via hardware least-priority streams and least-priority NCCL collectives, replaying real captured batches from the leader's in-memory `ReplayBuffer` (with CUDA graph replay for decode and repeated buckets) against the epoch's pinned Gen 0 reference inside a quiet-NaN poisoned KV pool, followed by teacher-forced decode steps and matched-sample self-calibrated Jensen–Shannon gating (`NumericGate`). No option bounds the sanitizer's device memory: it reserves exactly what each verification needs under `QuotaClass::DeviceRoomOnly` (`StorageTag::Sanitizer`), admitted against the GPU's calibrated room, and a package that states the removed `memory_limit` option is refused with that statement ([admin](admin.md#the-sanitizer)). Effect: `step`.

| Option | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Whether pre-switch `Sanitizer` verification runs before preparing generations and promoting successor epochs |
| `timeout` | `"5m"` | Wall-clock deadline for one sanitizer verification pass (waiting for `ReplayBuffer` traffic, replay, and judgement); positive |
| `replay_tokens` | `8192` | Maximum total prompt and decode tokens selected from `ReplayBuffer` per pass; positive |
| `tolerance` | `2.0` | Fixed multiplier applied to the matched-sample natural noise floor in `NumericGate`; finite positive |

### `builder_config`

The kernel builder cache the engines find and compile their kernels' modules in ([The kernel builder cache](architecture.md#the-kernel-builder-cache), `backends/builder`). Engines compile while they prepare, before their first serving step (and off the control loop during generation updates), with the compile environment of the executable's [sysroot](#sysroot) ([its README](../backends/builder/python/README.md)), which the engine creates with uv; a host that cannot create it compiles nothing and serves what the roots hold. Effect: `epoch`.

| Option | Default | Meaning |
| --- | --- | --- |
| `read_only_roots` | `[]` | Roots searched in order before the writable root and never written, such as a module root a release ships |
| `writable_root` | `$XDG_CACHE_HOME/hlse/deployments/<name>/modules` (`~/.cache/...` without it) | The root build jobs publish into, its modules sealed under the key the root holds in `.keys` (readable by the user alone), so every host that mounts the root finds the modules any of them published. Ranks of one tensor group across hosts state one writable root on storage every host mounts at one path |
| `environments` | `$XDG_CACHE_HOME/hlse/environments` (`~/.cache/...` without it) | The directory the compile environments are kept in, one per lock of the compile environment's project (`<environments>/<SHA-256 of its uv.lock>`): the locked compilers and the packages kernel sources import, installed once per lock and shared by every build whose sysroot locks the same environment, while each build's own compile driver and kernel library are read from its sysroot ([its README](../backends/builder/python/README.md)). Hosts that state one directory on storage every host mounts at one path install each lock once between them |
| `max_jobs` | `4` | Build jobs the host runs at once, and the compiler processes each job runs |
| `host_reserve` | `"8GiB"` | Host memory build jobs leave free: a job starts only when available memory less this holds its reservation |
| `peak_memory` | `{}` (`triton`, `cute_dsl`, `cuda` all unset) | Optional per-toolchain host memory reservation overrides (`triton`, `cute_dsl`, `cuda`); when unset, the builder derives job memory budgets dynamically from host available memory |
| `timeout` | `"5m"` | Wall-clock deadline enforced on each kernel build job and sanitizer module compilation; positive |

To ship precompiled kernels for hosts of the same GPU model, start the deployment once on a host with the target GPU and compile environment, distribute its `writable_root` (with its `toolchain` record, and without its `.keys` directory: a read-only root is verified by its content), and name it in `read_only_roots`:

```toml
[package.metadata.hlse]
model = "Qwen/Qwen3-8B"
mem_fraction_static = 0.85
builder_config = { read_only_roots = ["/opt/hlse/modules"] }
```

### `profiling_config`

Effect: `step`, but `counters` is `epoch`. What a deployment measures of its own calls and kernels is its probes' (`hlse::probe::Probe`), which its package registers.

| Option | Default | Meaning |
| --- | --- | --- |
| `nvtx_ranges` | `false` | Whether every main process emits its host NVTX ranges (the `hlse.worker` domain) for a profiler such as Nsight Systems |
| `kernel_records` | Unset | A directory each main process writes CUPTI's record of every kernel its ranks run to, as `kernel-records-<pid>.jsonl`; while set, graph launches are recorded kernel by kernel |
| `span_window` | `"5m"` | How far back a read of the request timeline spans reaches |
| `counters` | `true` | Whether each main process subscribes to CUPTI as it starts, for the counters it reports beside its batches: the driver calls that made its threads wait for the device and its streams' device time. `false` keeps CUPTI unloaded in every process (neither the counters nor NVTX's injection open `libcupti`), and the processes serve without these counters; `kernel_records` is then refused. A process subscribes or keeps CUPTI unloaded once, as its first epoch starts, so a change starts a new epoch in an `hlse engine` host process of the new setting (a resident host process takes only epochs of its own setting) |

A deployment that is measured against another system without in-process instrumentation switches the counters off:

```toml
[package.metadata.hlse]
model = "Qwen/Qwen3-8B"
mem_fraction_static = 0.85
profiling_config = { counters = false }
```

### `kv_events_config`

KV events in SGLang's ZMQ format (`packages/protocols/kv-events`), for KV-aware routers such as `sgl-router` and Dynamo's SGLang adapter: `BlockStored` and `BlockRemoved` for the pages of the model's first full-attention cache group, one batch per step. Scheduler `n` publishes at the endpoint's port plus `n`. Chat models only. Effect: `step`.

| Option | Default | Meaning |
| --- | --- | --- |
| `endpoint` | Unset | `tcp://<host>:<port>` of the publishers: a wildcard host (`*` or IPv6) is bound on the leader's node; any other host is a subscriber's socket the publisher dials, which `server_config.egress` lists. Unset, nothing is published |
| `replay_endpoint` | Unset | `tcp://<host>:<port>` each publisher's replay ROUTER socket binds, offset as `endpoint` |
| `topic` | `""` | Topic every batch is published under |
| `buffer_steps` | `10000` | Batches each publisher keeps for replay |

### `logging_config`

Effect: `daemon`.

| Option | Default | Meaning |
| --- | --- | --- |
| `log_requests` | `false` | Log a summary line for each completed request |
| `log_stats` | `true` | Log engine statistics periodically |
| `stats_interval` | `"10s"` | Interval of the statistics line, over which its throughput is averaged |

### `chat_config`

Every chat processor reads these options as it opens; a template file is read on the leader when the package is read. Chat models only. Effect: `epoch`.

| Option | Default | Meaning |
| --- | --- | --- |
| `template` | The checkpoint's | The chat template, exactly as written: `{ file = "/path/chat.jinja" }` or `{ inline = "..." }` |
| `template_kwargs` | Unset | Keyword arguments bound into every render, beneath a request's own `chat_template_kwargs` |
| `template_content_format` | `"auto"` | How message content renders: `string` or `openai`; `auto` detects it from the template |
| `reasoning_parser` | `"auto"` | `auto` splits the model's reasoning from `content` in its format: a chat completion's message, and each streamed delta, carries it in `reasoning`; `none` streams reasoning delimiters as content |

A chat family that takes images (Qwen3.6-35B-A3B) serves `image_url` parts given as base64 `data:` URIs through the vision tower its checkpoint declares; each image takes cache tokens that count against `max_model_len` and `max_num_batched_tokens`. Other families refuse an image part with `unsupported multimodal content: image_url`.

### `video_config`

Video models only. Effect: `epoch`.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_seconds` | The family's longest output (15 for MiniMax-H3) | Longest admitted output, in seconds, within the model's own bounds |
| `sizes` | The family's sizes (`["1344x768", "768x1344"]` for MiniMax-H3) | Output sizes startup prepares, each `WxH`, the first the default |
| `text_capacities` | `1024`, then steps of 2048, below `max_model_len` | Prompt capacities startup captures, strictly increasing and none above `max_model_len`, which completes them |
| `max_condition_rows` | The largest condition set | Denoiser rows one request's conditions may take |

### `media_config`

Condition media of video requests. A `file://` or `http(s)://` reference is resolved by the leader's daemon under these rules; audio and reference video is probed and decoded by the [media component](#media-component), images in the engine ([Image inputs](#image-inputs)). Video models only. Effect: `daemon`.

| Option | Default | Meaning |
| --- | --- | --- |
| `directory` | Unset | Directory `file://` media resolves under, by its canonical path; `file://` is refused when unset |
| `allow_remote` | `true` | Fetch `http(s)://` media |
| `allow_private` | `false` | Allow `http(s)` URLs resolving to addresses outside global unicast (loopback, private, link-local, cloud metadata and the like) |
| `timeout` | `"60s"` | Time to fetch one medium, redirects and body included |
| `connect_timeout` | `"10s"` | Time to establish one connection |
| `max_redirects` | `3` | Redirects one fetch follows; none may go from `https` to `http` |
| `max_concurrent_fetches` | `64` | Downloads in progress at once |
| `max_bytes` | `"256MiB"` | Largest medium, fetched, read or `data:` |
| `max_request_bytes` | `"256MiB"` | Media one request may carry in total |
| `probe_timeout` | `"30s"` | Time a demuxer may take to read one audio or video medium's streams |
| `max_concurrent_probes` | The engine process's available parallelism | Media probed at once across requests |

## Replicas

A deployment's replicas are its schedulers, `data_parallel_size` of them, each with its own KV cache and worker groups; a replica's id is its scheduler's index, which labels the observations' `replica` rows. Every replica is built to serve both phases. Which replica computes a request's prompt and which generates its tokens is the deployment's schedule's decision on the leader ([Schedule](#schedule)): the built-in schedule sends a request to the replica with the fewest requests in flight and generates it there; `disaggregation` computes prompts on the first replicas and generates tokens on the others. Replicas of one rank each with `moe_config.expert_parallel` share their experts within each host as an independent intra-host expert union engine (with cross-host unions migrating KV over `KvConnector`).

```rust
// The deployment's main: prompts on the first replicas, tokens on the others.
fn main() {
    disaggregation::register();
}
```

A route that names two replicas migrates the request's KV via `KvConnector`:

1. The prefill replica computes the prompt and samples the first token, which the client receives, and lends the request's pages for at most `kv_cache_config.lease`. Multi-chunk prompts can also begin streaming committed blocks to the decode replica before the prompt finishes.
2. The decode replica imports the lent pages: for co-resident epochs inside one engine host process, `StorageServer` delegates same-PID device-to-device spans directly to the importing engine's in-process `CopyEngine` (`LocalCopy`); across separate processes on one host it runs a device copy through the Transfer Server; and across hosts it executes a READ over the first `Transport` of `storage_config.handoff_transports` ([Transfers](architecture.md#transfers)).
3. Pages of contexts the model splits by heads or channels are resharded, so the two replicas may run other tensor-parallel degrees; other contexts need replicas split alike. A model with a recurrent state migrates its state with its pages. An import that fails computes the prompt again on the decode replica, and the import's end releases the prefill replica's pages.

## Deployment layout

The `worker_groups` option is the deployment layout: one `[[worker_groups]]` table per group, placing it on devices and hosts, and one `[worker_groups.blocks.<name>]` table per block it runs (under `[package.metadata.hlse]`). For example, FastH3 on eight GPUs of one host, two copies each running a TP4 text encoder, Ulysses4 denoiser, and temporal-unit decoders inside one worker group:

```toml
[[worker_groups]]
id = "model"
copies = 2
ranks = ["cuda:0-7"]
queue_depth = 6

[worker_groups.blocks.text_encoder]
tensor_parallel_size = 4

[worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 4, projection = "exchange" }

[worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
```

The blocks a group may state are those the served model declares (`hlse::model::Model::blocks`): a text model declares the one block `model`; MiniMax-H3 declares `text_encoder`, a denoiser per network the checkpoint presents (`transformer`, and `transformer_ref` of a reference release), `video_decoder` and `audio_decoder`. Startup refuses a block the model does not declare, a split along an axis the block does not admit, and a layout in which any group serving requests omits a block needed to compute one of the model's functions (blocks may still be placed on disjoint ranks within the same worker group). The collective groups of each block's axes are formed at startup ([Parallelism](architecture.md#parallelism)).

A `[[worker_groups]]` table takes:

| Key | Default | Meaning |
| --- | --- | --- |
| `id` | Required | Group name (ASCII alphanumerics, `-`, `_`); copy `i` of a copied group is `<id>-<i>` |
| `role` | `"model"` | `model` for a group serving the model's blocks; `experts` for dedicated expert ranks, which take no blocks |
| `copies` | `1` | Copies of the group, each over the next equal block of `ranks`, under one scheduler that binds each request to one copy |
| `ranks` | Required | The group's ranks, every copy's together, in rank order |
| `queue_depth` | Required | Batches in flight per rank; a rank that keeps video requests running takes three positions per request |
| `mem_fraction_static` | Top-level `mem_fraction_static` | Each rank's share of its GPU's storage for this group; the shares of the ranks placed on one GPU add up to at most the whole GPU |

A `ranks` entry is `[HOST/]DEVICE`. `DEVICE` is one device (`cuda:0`, `cpu`), an inclusive range (`cuda:0-3`) or a device repeated for CPU workers (`cpu*4`). Without `HOST` the ranks run on `engine_host`; `gb200-b/cuda:0-3` places four ranks on the node whose entry of `hosts` is `gb200-b` ([Nodes](#nodes)).

A block table, the block table of a group, takes:

| Key | Default | Meaning |
| --- | --- | --- |
| `ranks` | Every rank of the copy | Indices into one copy's ranks; their order assigns each rank its position in the parallel degrees or the unit schedule. A denoiser block's positions run over the Ulysses degree fastest, then the tensor degree, then the all-gather degree, and the pipeline degree slowest |
| `tensor_parallel_size`, `pipeline_parallel_size` | `1` | Model-parallel degrees |
| `sequence_parallel` | `{ kind = "local" }` | `{ kind = "ulysses", ulysses_degree = N }` with an optional `projection` (`gather`, the default, or `exchange`), `{ kind = "allgather", allgather_degree = N }`, or `{ kind = "hybrid", ulysses_degree = N, allgather_degree = M }` |
| `distribution` | Unset | `temporal_units`: every rank runs its own copy of the block and independent media units are dealt among the ranks; admitted only by a block of units (MiniMax-H3's decoders) |
| `units_per_rank` | `1` | Consecutive units each rank takes under `distribution` |
| `weights` | `"device"` | Where the block keeps its weights: `device`; or `host`, the matrices of its repeated layer stack kept in the host's Storage Server and streamed into four device slots ahead of each layer's use, for a block with such a stack |

Without a distribution, a block's ranks number the product of its degrees. A text model's `model` block splits the model along one axis: `tensor_parallel_size` must divide the attention's query heads, and divides the key/value heads or is a multiple of them (each key/value head then replicated over consecutive ranks); `pipeline_parallel_size` gives each rank an equal contiguous share of the decoder layers, its stages on one host; a `ulysses` split serves neither a model with a recurrent state nor speculative decoding. A block with two degrees above one, the `allgather` and `hybrid` kinds, and serving groups that split the model differently are refused for a text model.
