# Observation and profiling

A serving deployment measures itself with probes: any function is a probe point, and a probe is a package that says in code which functions it attaches to and what it records of each call. The base's own request and step probes are built in and always attached; a deployment attaches more by registering a probe package in its `main` and running its command again, an ordinary update. What probes measure becomes the deployment's time series, which the command prints, `/metrics` exports, schedules and controllers read, and an update compares before and after its switch.

Beside the probes, every main process subscribes to NVIDIA's CUPTI once, as it starts, for two always-on counters; the routed experts' load is counted for their redistribution; every request's host stages are `span` events of the observation store (`/admin/query`, [admin](admin.md)), which `hlse-profile` exports as a Perfetto trace; and `hlse-profile` reads captures of Nsight Systems and cProfile, producing hints about host waits, GIL ownership, copies and language crossings. None of them changes what a forward computes.

## Probes

### A probe point is a function

A probe is an implementation of `hlse::probe::Probe` (`enabled`, `on_close`) a package registers under its name with `register::probe`. Probes do not cover one another: every registered key is a probe of its own, and a deployment's probe at a key covers the built-in one at that key. When the deployment's module is loaded the base asks each probe, for every function it knows, whether it attaches to it (`enabled`); from then on each call of an attached function closes a span, which the base hands to every probe attached to it (`on_close`). A failure stays with the probe that failed: a probe whose `enabled` traps or refuses attaches to nothing and its key returns to the built-in probe it covered, if any, while the other probes attach as they answer; a deployment module that does not build or load leaves the built-in probes attached alone. A function is observed one of three ways:

| Function | Named | Observed | Span's times |
| --- | --- | --- | --- |
| A function of an interface the base calls | `Handler::respond`, `Schedule::pick`, `Runner::run`, `Model::forward` | The base makes the call and reads its clock before and after it | Host |
| Another function of a package | Its demangled symbol: `qwen3::model::DecoderLayer::forward` | A copy of the module calls the base at the function's entry and exit (`registry::Module::probed`): each chosen function's body moves to a new function and the function calls `probe(id, 0)`, the moved body and `probe(id, 1)`, every function index re-encoded, so direct calls, the function table and exports all pass both points | Host, or inside `forward` on a rank, the device's |
| A kernel | `kernel::<operator>`: `kernel::add_rms_norm`, `kernel::gemm` | The graphs that launch it are captured again with the `range_marker` operator's stamp before and after every launch of the operator ([below](#probe-points-on-the-device)) | Device |

A function the compiler inlined has no symbol and no body of its own, and is no probe point; a kernel is the smallest point. A trap inside a probed function reports its entry and no exit, as the trap ends the instance.

```rust
// packages/probes/latency: time to first token, the queue's length, each kernel's device time.
impl Probe for KernelTime {
    fn enabled(&self, function: &Function) -> bool {
        function.is_kernel()
    }

    fn on_close(&mut self, span: &Span) {
        let kernel = span.function();
        histogram!("kernel_seconds", "kernel" => kernel.name()).record(span.duration());
    }
}
```

A span holds the whole call: the function, its start and end (nanoseconds since the UNIX epoch, the one clock of every process and host of a deployment), the step, and the arguments the function itself saw, which the probe reads through the base while `on_close` runs: `span.request()` (`Handler::respond`'s request, with its `arrived_at`, `admitted_at`, `emitted_at`, `prompt`, `generated` and `pending`), `span.queue()` (`Schedule::pick`'s running and waiting requests), `span.batch()` (`Runner::run`'s work, request by request), `span.tokens()` (the tokens a response wrote, or a forward chose), `span.candidates()` (a forward's most likely tokens at each position, most likely first: the `max_logprobs` candidates every sampling graph computes), `span.record()` and `span.reference()` (the same call computed by the other side of an update).

Each engine process closes its spans on a thread of its own, holding an instance of the deployment's module for its probes beside the built-in probe packages (`registry::Runtime`) across both protocol/request calls (`Handler::*`, `Processor::*`, `Controller::*`) and the step loop and devices (`Schedule::*`, `Runner::*`, `Model::*`, kernels, the module's functions); the daemon holds the observation store and executes no package code. A call records its span where it returns and hands it over a bounded queue, so no response or step waits for a probe; a probe slower than the calls it observes drops the spans beyond 65,536 waiting, and the log says so.

### What the base observes

| Function | Where | A span every |
| --- | --- | --- |
| `Handler::respond` | The engine's protocol handler, as it writes a request's output | Write of tokens (`span.tokens()` holds them), and once when the request ends, with nothing pending |
| `Schedule::pick` | The engine's scheduler, around the step's decision | Step, with the queue it decided over |
| `Runner::run` | The engine's scheduler, from a batch's submission to its output | Batch, with its work |
| `kv.block_event` | The engine's scheduler, as a block of the model's first appended context it publishes changes, while the deployment states `kv_events_config.endpoint` | Change of a block, its record JSON tagged by `op`: `offer` (the block's `key`, the `previous` block's key, its `position`, the block's own `tokens`, the request's `isolation` key; a probe chains the block's hash from the `previous` block's, offered before it) when a commit publishes it, `changed` (`key`, `tiers`, bit 0 the device) when the buffer pool stores it and when a reclaim evicts it, `settled` (`key`) when its publication ends unstored or it is evicted; and a `flush` once per pass of the scheduler that stated any, at its first pass and the first after `kv_events_config` changed, and once a report period (`worker_config.report_period`) otherwise, which the KV event probes publish as one batch (`packages/protocols/kv-events`, `packages/protocols/dynamo`) and which states the publication for this scheduler: its `endpoint` and `replay` addresses (`<host>:<port>`, ports offset by the scheduler's number), whether it binds the endpoint (`bind`), the `topic` and the batches kept for replay (`buffer`). Every record names the deployment's `scheduler` |
| `Model::forward` | The engine's main process, for each generation its shadow sandbox verifies ([admin](admin.md#the-shadow-sandbox)) | Verification: the sandbox's probe steps computed whole by each side over the same inputs, the generation being prepared's tokens and most likely tokens at every probe row (`span.tokens()`, `span.candidates()`) and the serving generation's as `span.reference()` |
| `kernel::<operator>`, a package's function | The engine's worker, after each batch, from the device's stamps | Launch, or call, at every step |

### Metrics and their readers

A probe writes what it measured as metrics of Prometheus' three types: `counter!(name).increment(n)`, `gauge!(name).set(value)`, `histogram!(name).record(value)`, each with labels (`histogram!("kernel_seconds", "kernel" => name)`). The engine's probes' values leave with the schedulers' statistics (`SchedulerStats.samples`); the daemon writes them and its own probes' into the observation store's `stats` table, which keeps every series in buckets of a second (an hour of them, then a minute's for seven days), under the revision that serves. The base's own metrics carry the `hlse_` prefix; a probe's metric is named by its package. A series has four readers, none written by the probe:

- **The command's output.** The daemon, in the foreground, logs one line a second of what the probes measured in the second before (`probes: name reading | ...`: a histogram's median, 99th percentile and count, a counter's increase, a gauge's reading) and, as it stops, the whole run's. A run of the command that updates the deployment prints the same line each second from the switch on (`hlse: probes: ...`). `hlse stats <address> [NAME]... [--last SECONDS] [--every SECONDS]` prints any series of the serving deployment the package names, read from its daemon on this node (the leader's) over the command's socket, at any time, such as before an edit and after a switch: every metric the probes wrote when no name is given, each label set's reading over the last `--last` seconds (60 by default) and then its reading in each interval of `--every` seconds (10 by default), oldest first, as `HH:MM:SS reading` in UTC, `-` for an interval of no value; a name the store holds no value of prints `name: -`.
- **`/metrics`** on the deployment's listener, in Prometheus' text format 0.0.4: every series of the store that stands now, a counter as its total, a gauge as its latest reading, a histogram as cumulative `_bucket{le}` counts at the store's bucket bounds (each `2^(1/8)` wide) with `_sum` and `_count`. A series that ended is absent from it, as a Prometheus server drops a gone target's series ([Status](admin.md#status)), and stays in the store's history.
- **An OTLP collector**, when the deployment's `main` registers the push (`telemetry::register_with(telemetry::OtlpConfig::parse_endpoint("collector:4318", "prod", 10_000_000_000)?)`, the collector listed in `server_config.egress`): every `period_ns` it posts the series and events the collector has not taken as OTLP/HTTP Protobuf (`/v1/metrics`, `/v1/logs`), and a push the collector does not answer with a 2xx is sent again at the next. The push is plain HTTP; an `https://` endpoint is refused.
- **Every package**, a schedule's and a controller's among them, through `stats(name).window(secs(10)).p99()` (and `p50`, `rate`) over the same series: once a second the leader daemon hands each engine every metric's buckets of the last five seconds (every label set and revision combined), a bucket handed again replacing the one the engine holds, and the engine keeps the last fifteen minutes of what it was handed, so a window reads the buckets that began within it and since the engine started, as the daemon last handed them. A window of no value reads `NaN` (a quantile, a rate, a maximum) or `0` (a sum, a count).
- **An update's comparison.** Before it ends, the updating command prints each probe metric before and after the switch side by side, over as long before the switch as the change lived after it (`hlse: before and after the switch:`, then `name: before ... | after ...`).

```text
hlse: switching
hlse: probes: generation_tokens_total +142 | inter_token_latency_seconds p50 20.41ms p99 20.84ms n 136 | kernel_seconds p50 9.4us p99 112.1us n 2610 | num_requests_running 6
hlse: before and after the switch:
hlse:   inter_token_latency_seconds: before p50 19.92ms p99 20.61ms n 2051 | after p50 20.41ms p99 20.90ms n 2014
```

### Attaching a probe

Attaching a probe is registering one more package in the deployment's `main` and running the command again: an update on the fast path. The probes of the new package close spans from the switch on, the engine's and the daemon's, and a rollback restores the serving package's. A probe that attaches to a kernel or to a package's function places probe points in the graphs, so its update captures every bucket again with the stamps, and the update that removes it captures them again with none: which device functions a generation's graphs carry stamps for is a function of its package alone (`crate::probes::device`).

### Built-in probes

The request and step probes are built-in packages, always attached to interface functions alone, so nothing is rewritten and no graph carries a stamp. Their metrics take vLLM's names (`vllm/v1/metrics/loggers.py`, without the `vllm:` prefix):

| Package, probe | Function | Metric | Type | Observation |
| --- | --- | --- | --- | --- |
| `request-probes`, `latency` | `Handler::respond` | `time_to_first_token_seconds` | histogram | The write of a request's first tokens since it arrived |
| | | `inter_token_latency_seconds` | histogram | Every later write of tokens since the write before it |
| `request-probes`, `requests` | `Handler::respond`, at a request's end | `e2e_request_latency_seconds` | histogram | The end since the arrival |
| | | `request_queue_time_seconds` | histogram | The admission since the arrival |
| | | `request_inference_time_seconds` | histogram | The end since the admission |
| | | `request_prompt_tokens`, `request_generation_tokens` | histogram | The prompt's and the generated tokens |
| | | `request_success_total` | counter | One per request that ended |
| `step-probes`, `steps` | `Runner::run` | `iteration_tokens_total` | histogram | The tokens of each batch |

vLLM's queue gauges, `num_requests_running` and `num_requests_waiting`, are set by the daemon from each scheduler's statistics, labelled by `replica` and `scheduler`: they state the requests running and waiting as each report leaves, so an idle scheduler reads none running rather than the queue of the last step it took.

A request the client abandons, or one that fails, writes no end; `hlse_requests_total{finish_reason}` counts every request's finish reason.

vLLM's token counters advance with every engine iteration, not at a request's end, so the base's schedulers count them as they commit tokens, under the same names, and report them with their statistics each second, labelled by `replica` and `scheduler`: `generation_tokens_total` advances by the tokens each step commits to requests (the end-of-sequence token that ends a request included, as its usage counts it), and `prompt_tokens_total` by a request's whole prompt (cached tokens and image rows included) in the step that commits its first token. A rate of either over a window is the tokens generated or prefilled within it, a running request's included, whether or not its client streams; a continuation's prompt is counted once, by the life that committed its first token, and a warm-up request is not counted. The `requests` probe's histograms state the same counts per request at its end.

The probes run on a thread of their own, which no step and no response waits for. A request's spans (`Handler::respond`) reach it on a lane that holds every one, so each request's first tokens, every later write of tokens and its end are observed exactly once; the step loop's spans (`Schedule::pick`, `Runner::run`, the KV block events) reach it on a lane of 65,536 spans, and while the thread is that far behind the loop the step spans beyond are dropped. The values the probes and the packages write wait for the next statistics of a scheduler, at most 65,536 of them. Nothing is dropped silently: `hlse_probe_spans_dropped_total` counts the dropped spans and `hlse_metric_values_dropped_total` the dropped values, both reported with the statistics (labelled by `replica` and `scheduler`), and the engine's log states each kind of drop as a warning, one line per 10 seconds at most.

### The reference probes

`packages/probes/latency` registers `latency` (the same rule as the built-in one, which it covers) and `kernel_time` (`kernel_seconds{kernel}`, the device time of every launch of every kernel). `packages/controllers/agreement` registers `agreement`, an update's judge: it attaches to `Model::forward` and counts the positions the two sides of a verification computed (`compared_tokens_total`), those where the side being judged chose another token (`differing_tokens_total`), and of those the ones that are no near tie (`departed_tokens_total`): a differing choice is a near tie when each side's token is among the other side's five most likely tokens at that position, vLLM's rule (`check_logprobs_close`), since a kernel that is not batch-invariant may move a choice there. It judges the generation updates made after it is attached: while one prepares, the engine's shadow sandbox computes its probe steps whole with the serving generation and with the generation being prepared over the same inputs ([admin](admin.md#the-shadow-sandbox)), and the probe counts the tokens each side chose at every probe row.

### Probe points on the device

A kernel or a package's function inside `forward` is timed by stamps of the device's timer that a capture places before and after it and that every replay of the graph runs. The context a runner captures a graph under carries the process's range markers as its profiler (`ops::Context::set_profiler`) while the stream captures and the generation places points: an operator call of an attached kernel gets one stamp before its launches and one after (`ops::Profiler::launch`, `launched`), a kernel of the base and one the deployment's module registers alike (a module's kernel reaches the backend through `hlse::compute::launch`, and its call is bracketed where the module's instance resolves it, `ops::begin_call` and `end_call`), and an attached function of the deployment's module one at its entry and one at its exit, which the rank's probed copy of the module reports (`ops::profiler::enter`, `Range::exit`). Each stamp is a launch of the built-in kernel package's `range_marker` stamp kernel (`packages/kernels/builtin-kernels/kernels/sequence/range_marker`), single-threaded, on the forward's stream; the start compiles it through the compile cache and loads it on every device. A worker brackets each batch's execution with a step marker of the same kernel on the runner's stream at either end while some generation places points, which stores the batch's id in the stream's step cell that the stamps read, so every stamp names its step.

A stamp reads `%globaltimer`, takes the next sequence number from a device counter, and writes 16 bytes (time, marker, step and an epoch tag) into its slot of a double buffer in pinned host storage, 4096 stamps a half; the stamp that completes a half publishes it, and a stamp's tagged word and a half's publication are stores with release semantics at system scope, so a reader that acquires them reads every stamp they cover. Each worker reads its device's stamps after every batch, without any device synchronization; a slot of a complete half without its epoch's tag was overwritten before the reader took it, and the steps open across such a loss are not measured. At a step's end its stamps are sorted by time and each instance's entry is paired with its next exit: one span of the instance's function, its times converted to the host's clock through the device's latest calibration (a clock kernel's read against the host's clock around it, the least uncertain of three samples, taken again every 10 s), its step the batch's id. The spans go to the engine's probes.

## CUPTI in a main process

A main process loads CUPTI as `libcupti.so.13`, the soname NVIDIA's CUPTI package of CUDA 13 installs on the loader's default search path, and accepts CUPTI 13.4.92 (API version 130401) or later: an older CUPTI is refused with an error naming the release to install, and the process logs that CUPTI is not subscribed and serves without it. Earlier CUDA 13 releases fail the work they record: the CUDA 13.0 toolkit's own CUPTI (2025.3.0, API version 130000) stalls a process that replays CUDA graphs while kernels are recorded and faults inside `cuGraphLaunch` once graph launches traced by node have filled the device buffers it pre-allocates, and 13.0.85 has the device write kernel timestamps into host records that may already be freed. The same CUPTI is the process's NVTX injection: the `hlse` executable registers it with NVTX, so the `hlse.worker` ranges reach a timeline with no variable in the process's environment, and a profiler that names its own NVTX injection library (Nsight Systems) takes them instead. CUPTI accepts one subscriber per process, so the process subscribes once, before it loads a module, and the counters enable the callbacks and activity records they need on that subscription. A process a profiler already subscribed, such as Nsight Systems tracing CUDA, logs that CUPTI is not subscribed and reports neither counter; the probes do not use CUPTI and stay as attached. The subscription lasts as long as the process.

CUDA graph executables are instantiated in their current CUPTI tracing mode: whole-graph records (`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`) or node records. The always-on counters' whole-graph record is held from before a worker's warmup captures, so that each executable, made at its bucket's first replay, is instantiated once, in the mode it serves in; switched on later, it would have each bucket's next replay instantiate it again. A process whose CUPTI records graphs by node replaces its executables the same way after it unmaps or maps again storage its graphs address (a sleep and wake, a cache's giving back or growth, a change of the weights' mappings, a committed expert redistribution): with `nvidia-cuda-cupti` 13.0.85 and driver 580.82.07 on GB200, an executable CUPTI instrumented by node before such a remapping faults inside CUPTI in `cuGraphLaunch` at its next launch, while one instantiated after it replays correctly. An executable instantiated for whole-graph records, the mode a serving process holds, replays correctly after a remapping (CUPTI 13.4, `backends/platform/tests/it/cupti.rs`) and is kept, so a segment round does not have the serving thread instantiate every replayed graph again while the round's unmaps hold the driver's resource lock. Executables instantiated for whole-graph tracing must not run in node mode: with `nvidia-cuda-cupti` 13.0.85 on GB200, that combination retains timestamp slots until CUPTI exhausts its profiling buffers.

## Watch host waits and stream idle time while serving

A serving rank reports two counters from CUPTI with every batch result, which reach the daemon with the scheduler's statistics and which it records as `stats` rows labelled by replica and scheduler:

| Metric | Labels | What it counts |
| --- | --- | --- |
| `hlse_blocking_calls_total` | `thread`, `call` | Driver calls that made a serving thread wait for the device: stream, event and context synchronization, synchronous copies, `cuMemFree`, `cuMemFreeHost` and `cuMemUnmap`. `thread` is `device` (a rank's device thread, which waits for its own work by design) or `control` (the control thread, which must not wait) |
| `hlse_stream_seconds_total` | `stream`, `state` | Seconds of the device time of each observed stream, `device` (the streams a rank's runners compute on), from CUPTI's activity records of the kernels, copies and fills on the stream and of its graph launches (a launch is one record): `busy` is the length of the union of their intervals, `gap` the time the stream had nothing to run between its first operation and its latest end, whether it waited for the host, for another stream or for any work, and `late` the time of records that arrived after the two seconds of device time the union keeps behind the stream's latest end, counted in neither; and `copy` (the streams a rank's copies between its device and the host regions run on), whose `busy` is the time between CUDA events recorded before and after each issue of copies, since CUPTI records no batch of copies (`cuMemcpyBatchAsync`) |

Both counters stay on while the process serves. On GB200, one request of Qwen3-30B-A3B in bfloat16 decoded 149.2 tokens a second without CUPTI and 146.8 with the counters. Recording each node of a graph, which the counters do not, costs every kernel timestamps: the same request decoded 133.0 tokens a second.

The module boundary's own cost is counted the same way: `hlse_module_crossings_total` (labelled by replica and scheduler) counts the crossings of the boundary between the base and the WebAssembly modules (`hlse-builtins` and the deployment's module) that a rank's forwards made, each call of the base into the module and each call of the base from the module's code once with its return, from the module's instances on the rank's worker thread (wasmtime's call hook, `registry::take_crossings`). Every package—built-in and deployment alike—runs on this single WebAssembly path. A forward replayed from a captured graph crosses nothing; a forward the module runs eagerly crosses once per operator call it makes, so the counter divided by `hlse_forwards_total{mode="eager"}` is the crossings of one eager forward (`hlse_forward_seconds_total`). A forward a graph captures runs once in the module on the worker's capture thread: the log line of each captured bucket (`a bucket was captured beside the serving graphs`) states its crossings (`crossings`) beside its time (`capture_ms`).

Every launch a serving deployment makes is counted, by the launch tables of the graphs and eager forwards its steps ran, in the counter `hlse_kernel_launches_total`, labelled by operator (`op`) and launch table entry (`kernel`: the path its call resolved to, its kernel's identity and the keys of its modules): the deployment's kernel inventory, which one query of `/admin/query` reads, with no probe attached.

## Kernel records

A deployment that sets `profiling_config.kernel_records` to a directory has each main process write CUPTI's record of every kernel its ranks run to `kernel-records-<pid>.jsonl` in it, from the engines' next step until the value is unset or changed (a step value: no generation, no new process). This is the device timeline of a serving step, kernel by kernel, with the graphs, the programmatic dependent launches and the streams the deployment serves with, and no launch added: the kernel records are the same CUPTI activity records the always-on counters read.

The counters record each graph launch as one record, under which a graph's kernels have none of their own, so while the directory is set the process gives that hold up: CUPTI's mode changes, then every executable is declared stale and instantiated again for node records before its next replay (each graph's first replay after the switch pays its instantiation). Recording each node costs each kernel its timestamps, so the steps run slower while it is set than while it is not (on GB200 one request of Qwen3-30B-A3B decoded 133.0 tokens a second recorded by node against 146.8 recorded whole); compare a kernel's time and the gaps between kernels within one recording, and the step's own time with the counters'. Unsetting it writes out every record CUPTI completed, holds the whole-graph record again and renews the executables once more.

The records are written on CUPTI's flush thread as CUPTI delivers them, every 100 ms, never on a serving thread, in delivery order, which is not device order. A kernel's name is written once, the first time a record names it, and each record names the kernel by that id:

```json
{"kernel_id":3,"name":"_Z14rms_norm_kernelILi128EEvPK13__nv_bfloat16"}
{"device":0,"stream":13,"start":1764820000123456789,"end":1764820000123460123,"correlation":88213,"graph":7,"node":412,"grid":[132,1,1],"block":[256,1,1],"kernel":3}
```

`device` is the CUDA device ordinal and `stream` CUPTI's stream id; `start` and `end` are CUPTI's timestamps in nanoseconds; the kernels of one graph launch share its `cuGraphLaunch`'s `correlation`, and `graph` and `node` are the graph's and node's ids (0 for a kernel launched outside a graph). Sorting one device's records by `start` and grouping them by `correlation` gives each replayed step's kernels in device order, and the difference between a kernel's `start` and the previous kernel's `end` its gap. A file takes at most 4,194,304 records (about 600 MB, more than a thousand steps of DeepSeek V4.1 Flash at one request); the process logs what each file took as it closes it.

## Expert load

A serving deployment counts the tokens each expert of each routed layer processes, always on, from the router's top-k: the input an expert redistribution balances (`moe_config.expert_order`, [admin](admin.md#expert-redistribution)). Each rank's runner owns one `[experts]` I64 counter per routed layer in its device memory, zeroed when the runner is made, and its launching context lends the counters to the forwards by the layer's module path (`ops::moe::ExpertLoad`). The top-k kernel that selects a layer's experts adds one to the counter of the logical expert of each route of a live token, before the logical-to-physical map writes the route's slot, so the counts do not depend on where the experts lie, and a captured bucket's rows past its batch (beyond `live_tokens`) count nothing. The counters are launch values of the same kernel, so a graph captured with them adds into them on every replay and an eager forward does the same; no kernel is added and no launch key changes. A rehearsal counts nothing, and the shadow sandbox counts in its own process, so every served token is counted once.

About once a second, with a batch result, the worker copies its runners' counters to page-locked host memory behind everything its stream holds and records an event behind the copy; the next period reads the copy once that event has completed and states what each counter gained, so no step waits for the device and the counts reach the daemon one period after the steps that made them. The ranks of a tensor-parallel group route the same tokens, so only its first rank counts; pipeline stages and sequence members count their own layers and rows, and a batch's output adds its ranks' counts. A sequence member is not lent the batch's live count, so its share of a bucket's padding rows is counted with its tokens. The daemon records the counts as one counter per expert:

| Metric | Labels | What it counts |
| --- | --- | --- |
| `hlse_expert_tokens_total` | `replica`, `scheduler`, `layer`, `expert` | Tokens the router sent to expert `expert` (the model's own expert id, `0..experts`) of the routed layer at module path `layer` (`layers.N.mlp.experts`, the key `moe_config.expert_order` states it by); an expert that took no token in an interval writes no row |

```sql
-- Each expert's share of a layer's tokens over the last ten minutes
SELECT labels['expert'] AS expert, sum(value) AS tokens FROM stats
WHERE name = 'hlse_expert_tokens_total' AND labels['layer'] = 'layers.0.mlp.experts'
  AND time > now() - INTERVAL '10 minutes'
GROUP BY 1 ORDER BY tokens DESC;
```

**Cost.** Counting adds no launch: each route of a live token costs its top-k one device-wide atomic add, and the host's read is one copy of `8 · Σ experts` bytes a second (48 KiB for Qwen3-30B-A3B's 48 layers of 128 experts), issued behind the stream and never waited for. On GB200 the 48 router launches of one Qwen3-30B-A3B step (BF16 scores over 128 experts, top 8, with the logical-to-physical map), replayed as one CUDA graph, took 163.8 µs a step before the counting and 178.3 µs counting a batch of 1 token, 168.1 and 178.3 µs at 32 tokens, and 174.2 and 193.0 µs at 256 tokens (medians of 30 rounds of 200 replays, standard deviation below 0.1 µs): about 10 µs of a decode step, which against the 6.7 ms step of one request decoding 149.2 tokens a second is 0.15%, and 17 µs at 256 tokens. A rank that counts nothing (a tensor group's other ranks) passes null counters and pays the 4 µs or less the two launch values cost.

## Request timelines

Every request has a timeline of its own: the stages it passes through in the daemon, its engine's handlers and scheduler, its workers and the Storage Server, and the steps of the batches it was a member of. Every request is traced; there is no sampling. They are `span` events of the observation store (`kind = 'span'`), which stay in the rings of the processes that recorded them until `/admin/query` reads them.

**Host stages.** Each stage writes two records of 16 bytes into a ring of its thread, one as it begins and one as it ends: the host's `CLOCK_REALTIME` in nanoseconds and one word holding the owner's id (48 bits), the stage (14 bits) and the record's mark (2 bits). A record takes a clock read and three stores, with no lock and no allocation (`service::span`). Each thread writes two rings, each claimed at its first record of it and freed as the thread exits, and each keeping the last 65,536 records written to it, overwriting the oldest: one of the stages a request passes on its way to its first step (`receive`, `parse`, `fetch`, `template`, `tokenize`, `preprocess`, `route`, `submit`, `enqueue`, `admit` and `handoff`), and one of the stages that repeat with every step, batch and piece of output (every other stage, and the membership records). A request's arrival is therefore overwritten only by later requests' arrivals, never by the steps and tokens of the requests beside it: a scheduler that forms batches of 64 requests writes a membership record per request per batch, thousands a second, which in one ring would overwrite each request's `enqueue` and `admit` within seconds. The stages, by process:

| Process | Stage | Owner | What it spans |
| --- | --- | --- | --- |
| daemon | `receive` | request | From the handler call of the bytes that complete the request until its engine's handler answered what to do with it; the handler's stages of the request run within it |
| handler | `parse` | request | The request framed, parsed and validated by its protocol handler (`accept`); a video request's body parsed again into its video |
| | `fetch` | request | One of its media read by the processor through the base's `Media` service: probed for its format and size, or decoded |
| | `template` | request | A conversation rendered by the architecture's processor (`render`), the `fetch`es of its media within it |
| | `tokenize` | request | One piece of the prompt tokenized: the whole text, or each text between two images |
| | `preprocess` | request | Its media placed for the model's encoders: a chat prompt's image blocks spliced at their placeholders, and each image the processor resizes |
| daemon | `route` | request | The replica and scheduler chosen |
| | `submit` | request | The hand-over to the engine, until the engine accepted it |
| handler | `detokenize` | request | One run of a choice's engine events decoded and parsed into its outputs |
| | `assemble` | request | One `respond` call: the outputs assembled into the response's chunks or document |
| daemon | `send` | request | One formatted piece of the response written to the client's connection |
| scheduler | `enqueue` | request | From the main process's receipt until its scheduler took it |
| | `admit` | request | The admission: from the request leaving the waiting queue for a group's slot, its owner attached at the buffer pool, until the serving machine admitted it |
| | `schedule` | batch | The call of the schedule's `pick` in the step that decided the batch |
| | `batch` | batch | The batch's formation from the decision's launch; each traced request in it writes a membership record |
| | `place` | batch | The step's placement, before its formation: from the decision asking the buffer pool for the pages its rows write until the pool placed every one and the step launched |
| | `grow` | request | One growth of the request's pages for a step: from its reservation's `Grow` until the pool's placement or shortage of it was read |
| | `output` | batch | The application of the batch's outputs: its rows' tokens, commits and events, and the requests they submit; the loop reads no completion of the buffer pool meanwhile |
| | `read` | submission | One completion of the buffer pool read: the record decoded, the request it answers found, and what it maps passed to the executor |
| | `respond` | submission | One completion applied: the machine's input and every output it performs, and the requests those submit |
| | `queued` | batch | The batch in its group's queue: from its formation until it was submitted to the executor, once fewer of the group's batches than its queue depth were in flight and no row waited for a pin's or a clone's answer |
| | `finish` | batch | The serving machine taking a launched step's end, at the application of its last batch's outputs: its rows' outcomes |
| | `perform` | batch | The performing of every output the machine gave for that step's end: commits, publishes, releases, events and the requests they submit |
| | `answer` | question | The answer to one of the buffer pool's questions to the scheduler's allocator: from reading the question until the answer was submitted, the schedule served before the allocator's call within it, with the `bytes` of the pages it asks for |
| worker | `wait` | batch | The batch in its worker's queue: from its submission until the worker took it, behind the jobs submitted before it |
| | `prepare` | batch | The worker's work ahead of the batch's launch: the moves it carries out, the table changes it writes and the copies it starts with the batch |
| | `tables` | batch | Within `prepare`, the table changes written to every runner: the per-page state of the pages placed since reset and the changed rows written |
| | `copy_in` | batch | The batch's columns, slots and inputs, up to the replay |
| | `launch` | batch | The replay of its graph |
| | `copy_out` | batch | From the issue of its outputs' copy until the host holds them |
| | `postprocess` | batch | The calls' outputs assembled on the host: sampled tokens, stop conditions, logprobs |
| storage | `handoff` | request | A prefill-to-decode handoff: the decode replica's import of the request's lent blocks into blocks of its own, with the `bytes` it wrote |
| | `question` | question | One of the buffer pool's questions to a scheduler's allocator: from the pool stating it on the scheduler's queue pair until it took the reply, with the `bytes` of the pages it asks for. A queue pair has one question open at a time, so a placement that needs several asks them one after another |
| | `held` | submission | A request in the buffer pool: from the pool taking it from its submission queue until it wrote its completion, waiting meanwhile behind its owner's earlier requests, the pool's open question, or, for a stamped request, its group's `completed` word reaching its stamp |

A request's id is its trace id, which the daemon gives it as it receives it: the daemon numbers every handler call of a connection's bytes (its start second in the high 24 of the id's 48 bits, a count in the low 24) and hands the number with the bytes (`HandleBytes.trace`), so the engine's handler records its stages of the request under it and every request it lowers carries it to the scheduler (`Request.trace`, each choice of a request of several alike) and to the Storage Server (`Transfer.trace`). It stays the same when the request migrates, and the request's `request` event states it as its `request` field, which joins the event to the spans. A request whose trace id is 0, such as a warm-up request, records no span. The handler's stages are spans of the `handler` process, which an engine leaves out of what it answers a daemon of an interface before `proto::HANDLER_SPANS`. A batch's id is its scheduler's number of it, which carries the scheduler's data-parallel rank from bit 40. As the scheduler forms a batch it writes a membership record for each request in it, which joins the request to the batch.

**Reading.** A query whose `kind` condition admits `span`, or that states none, has the leader read the spans: every replica's engine reads its processes' rings (its control thread's, handler threads', schedulers' and workers'; a peer's through the peer link), and every node's daemon reads its own and its Storage Server's. Each process names its own records, so a reader of another build reads them. Only the spans that ended within `profiling_config.span_window` (5 minutes by default) are read: each process leaves out those that ended before it. A read arrives in pages, each within half of what one message of the engine's and the nodes' interfaces takes (32 MiB of spans), the earliest ends first, and the leader asks for pages until the last, so a read of any size reaches the leader and leaves the engine serving. They are the query's rows only: an SSE stream of `events` carries none.

A span's labels are where it ran: `process` (`daemon`, `handler`, `scheduler`, `worker` or `storage`), an engine's `replica`, a daemon's or Storage Server's `host`, a scheduler's `scheduler`, a worker's `group` and `rank`. Its fields are `start` and `end`, in nanoseconds since the Unix epoch on the host clock, the `request` (the trace id), the `batch` (`<epoch>.<batch id>`), the `question` or the `submission` (a buffer pool's question, or a request a scheduler submitted to it, by its number on the scheduler's queue pair: `<session>.<number>` on the Storage Server, and the plain number on the scheduler's `answer`, which joins it to the question by the number), the host stage's name (`stage`), and the `bytes` a stage moved. A span that names both a request and a batch is the scheduler's membership record of the request in the batch, spanning the batch's formation, which joins a request to its batches; a batch's worker spans join it to its steps.

```bash
curl --unix-socket "$admin" -G http://admin/admin/query --data-urlencode "q=
  SELECT fields['request'] AS request, fields['latency'] AS latency
  FROM events WHERE kind = 'request' ORDER BY time DESC LIMIT 5"
```

**Cost.** On GB200, a host record (`cargo bench -p service --bench span`) took 33.3 ns on the Grace CPU, of which 30.1 ns is the read of `CLOCK_REALTIME`. A text chat request writes 16 records before its first step (two a stage, `receive` through `admit`; a request with media two more per medium read and per image placed), then per step a membership record in the scheduler and, per formatted run of its events, six more: `detokenize` and `assemble` in the engine's handler thread, `send` in the daemon. A streamed request that decodes 512 tokens one event a step writes about 3,600 records, about 120 µs of CPU over its life (35 µs of it in the daemon), against the milliseconds of each of its 512 decode steps. No request is sampled out for its cost; what bounds a read at high rates is the rings' retention: each ring's 65,536 records hold its last 32,768 stages. A thread's arrival ring holds the arrivals of its last thousands of requests: a scheduler writes three arrival records a request (the end of its `enqueue`, and its `admit`), so its arrival ring holds its last 21,845 requests, the whole `span_window` at up to 72 requests a second per scheduler. A daemon, handler or scheduler thread that streams tens of thousands of tokens a second keeps seconds of its progress stages, not the whole `span_window`.

`hlse-profile timeline` reads the spans through the admin socket and writes them as one trace in the Trace Event Format, which the Perfetto UI opens:

```bash
target/release/hlse-profile timeline --admin "unix:$admin" --request "$REQUEST" -o request.json
target/release/hlse-profile timeline --admin "unix:$admin" --batch 7.4182 -o batch.json
target/release/hlse-profile timeline --admin "unix:$admin" --last 5 -o recent.json
target/release/hlse-profile timeline --admin "unix:$admin" --from "$FROM_NS" --to "$TO_NS" -o window.json
```

| Option | Spans selected |
| --- | --- |
| `--request ID` | The request's own spans, its membership records and the spans of every batch it was a member of |
| `--batch ID` | The batch's spans, the membership records of its requests among them |
| `--from NS`, `--to NS` | The spans that end at or after `--from` and start at or before `--to`, in nanoseconds since the Unix epoch |
| `--last SECONDS` | The spans that end within the last `SECONDS` of the daemon's clock |

The conditions combine; none selects every span the store retains. The trace has a process per place a span ran (the daemon, each replica's scheduler, each worker rank and each Storage Server), ordered along a request's path; in each, a track per request for that request's spans and tracks for the batches' spans, each slice carrying its span's other labels and fields as arguments. Spans of one track that overlap without nesting take a further track of the same name. A membership record is a slice on its request's track, with a flow arrow to its batch's first span in every process. Times start at the earliest span, in microseconds.

## The draw's cost in a decode step

A drawn token is two launches: `logits_shape`, then `sampling_from_logits`, one block per row, which finds the row's top-k, nucleus and min-p boundaries by radix selection over the logits' order-preserving keys and draws in ascending token id with integer masses, ordering nothing (the built-in kernel package's `sampling_from_logits`, `packages/kernels/builtin-kernels/src/sampling.rs`). When the first 11-bit digit bounds a row's candidates to 2048 tokens, as a top-k width of 20 does, the block reads the row twice and selects among the candidates in shared memory; a nucleus alone reads it three times; a width or a nucleus wider than that is selected digit by digit over the row. The draw's own step is the same whatever the request's filters, because the bucket's graph launches the one kernel for every row.

On GB200, one block replaying the kernel alone in a CUDA graph over Qwen3-30B-A3B's 151936-token rows took 41 µs a row at the checkpoint's defaults (top-k 20, top-p 0.95), 70 µs for a nucleus of 0.95 alone and 42 µs for the whole row, at one row and at 32 rows alike. Timed on the device at every step of a serving deployment at 32 requests, its median was 46.0 µs of a 7.68 ms device step.

The decode step time under the checkpoint's generation defaults was measured with the step markers of that tree (Qwen3-30B-A3B in bfloat16 on one GB200, requests that state no sampling parameter and decode 512 tokens each, five 60 s windows a point after 20 s, the step time as the point's forward seconds over its graph replays), on one source tree with and without this kernel; the selection it replaced kept the whole vocabulary as candidates, sorted (`top_k`, a single program per row, 10.2 ms a step in a single request's kernel timeline), filtered, reordered by token id (2.6 ms), normalized and inverted:

| Requests | Sorted selection | `sampling_from_logits` | Greedy, same server |
| --- | --- | --- | --- |
| 1 | 35.49 ± 0.50 ms | 9.207 ± 0.058 ms | 9.83 ± 0.32 ms |
| 32 | 41.45 ± 0.51 ms | 15.076 ± 0.022 ms | 12.21 ± 0.31 ms |

The spread is the standard deviation of the windows (three for the greedy points); the host ran other work throughout, which moved single windows by up to 3%. At one request the drawn step equals the greedy one within that spread. At 32 requests the drawn step is 2.9 ms longer than the greedy one while its kernel takes 46 µs of the device step, so the remainder lies outside the draw's kernel.

## Capture and inspect a CUDA timeline with Nsight Systems

Set `profiling_config.nvtx_ranges = true` in the deployment to start its ranges on. Each worker, the thread of one device, marks every job it runs with a synchronous range of the `hlse.worker` domain named for the job's kind: `hlse.worker.execute`, `resume`, `pass`, `map`, `stamp`, `capture`, `prepare`, `switch`, `commit`, `rollback` and `control`; `execute` and `resume` carry the batch ID as a numeric payload. Native ranges use the NVIDIA NVTX SDK directly and issue no CUDA operations. Nsight Systems holds CUPTI's subscription in the processes it traces, so they report no CUPTI counter.

Capture a representative workload with Nsight Systems. `CAPTURE` is an output prefix and `PACKAGE` a deployment package whose `Cargo.toml` states `profiling_config.nvtx_ranges = true` under `[package.metadata.hlse]`; run the fixed workload against the server the command starts.

```bash
nsys profile \
  --trace=cuda,nvtx --cuda-trace-all-apis=true \
  --cuda-graph-trace=graph --sample=process-tree \
  --cudabacktrace=sync:0,storage:0 \
  --export=sqlite --output="$CAPTURE" \
  hlse serve "$PACKAGE"

target/release/hlse-profile trace "$CAPTURE.sqlite"
target/release/hlse-profile trace "$CAPTURE.sqlite" --json
```

The capture holds the daemon, its engines and the processes they start, except the toolchain children: the confined `cargo` builds of the deployment's modules and the kernels' compile jobs (`backends/compile/src/child.rs`) start without the injection Nsight Systems hands down (`LD_PRELOAD` entries of its target directory, `CUDA_INJECTION64_PATH`, and the `NSYS_` and `QUADD_` variables). Their confinement keeps them from the profiler's agent, so an injected child would fail as it starts; they run no device work the capture is for.

The reader uses the Nsight Systems 2025.4 SQLite export schema. It opens the file read-only. `--scope PREFIX` selects synchronous NVTX ranges by name, defaulting to `hlse.`; repeated `--rule NAME` options select individual rules. Hints do not cause a failing exit status. Invalid inputs or unreadable exports do.

| Rule | Execution expectation | Evidence and interpretation |
| --- | --- | --- |
| `host-sync` | Batch advancement should enqueue work or query readiness without waiting for unrelated device completion. | A Runtime or Driver device, context, stream or event synchronization call occurred inside the selected scope. Immediate result consumption, initialization, shutdown and failure cleanup may require it. Stream event waits and queries are not host waits. |
| `gil-held-wait` | A native GPU wait should release the GIL so independent Python work can proceed. | A CUDA host synchronization call overlaps a GIL ownership interval on the same thread. The hint reports overlap duration and retains any other threads in the process waiting for the GIL during that overlap. No duration threshold establishes harm; trace overhead, interpreter identity and workload dependencies limit the conclusion. |
| `sync-copy` | Host/device copies should overlap independent work when their consumer allows it. | A synchronous copy API has a correlated host/device transfer. An immediately consumed result or startup transfer can justify synchronous execution. |
| `pageable-copy` | Repeated asynchronous host/device transfers should use reusable pinned host buffers when useful. | A correlated copy uses pageable host storage. An Async API may stage or block; a one-time transfer may not justify pinning. |
| `device-roundtrip` | Intermediate numerical values and device decisions should stay on device when practical. | A D→H copy completes before an H→D submission on the same thread, device and NVTX scope. This ordering does **not** establish that the copies carry the same data; independent inputs or required CPU computation can explain it. |

Each hint retains API names, nanosecond intervals, global thread and CUDA correlation IDs, enclosing scope, batch number when available, native stacks when captured, and correlated copy sizes, streams and memory kinds. Nested numerical scopes inherit the native batch number. Backtrace activity records contribute stacks to their API call rather than another invocation. Copy correlation includes the process, keeping rank-local correlation IDs separate.

GIL evidence comes from Nsight's `GIL Trace` NVTX domain, including the original holding and waiting intervals. The reader matches domains within each process and ownership on the CUDA caller's thread. It omits unclosed intervals and reports the coverage gap. Missing GIL tracing means ownership is unknown; CUDA wait duration and cProfile cannot supply it. A captured waiter establishes temporal contention evidence, not a proven deadlock or a dependency on that GPU operation. The export does not identify individual Python interpreter locks. CPU-only GIL contention, mutex waits and callback dependencies are outside this rule's coverage.

CUDA Graph execution does not itself need the GIL once submitted. Python preparation, submission, callbacks, result handling and final-reference destruction can still acquire or hold it. Use the same GIL rule for graph and eager workloads; it describes observed waits rather than assuming that graph replay eliminates language interaction. Nsight's [Python GIL tracing](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#python-gil-tracing) supports CPython 3.9 or later on Arm SBSA, Linux x86 and Windows, excluding interpreters built with `Py_GIL_DISABLED=1`.

Coverage counts describe recorded activities. A missing activity, missing stack or unmatched scope is a coverage gap. No hints does not mean no unnecessary synchronization. GPU graph-level capture does not expose every graph node; Python metadata accesses and dependency relationships between independent batches are not inferred from CUDA timing. Use Nsight's timeline and native reports for GPU gaps, utilization and stream dependencies.

CUDA's [synchronization semantics](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) depend on operation and memory kind. Nsight's [analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html) describes the export and built-in reports. The `trace` rules are advisory interpretations of those activities.

## Inspect Python/native call edges

A Python client of the server can be read the same way: standard cProfile captures some Python/native calls and callbacks. Select the native function names to inspect; the analyzer matches builtin labels, with no assumptions about installation paths.

```bash
.venv/bin/python -m cProfile -o "$CALLS" "$CLIENT"
target/release/hlse-profile calls "$CALLS" \
  --native "$NATIVE"
```

`NATIVE` is a substring of the builtin's cProfile label, such as `torch._C`; repeat `--native` to select more.

The report shows repeated edges in both directions, call counts and inclusive time. Use it to locate repeated metadata conversion or per-row callbacks for further investigation. A repeated batch numerical call is expected. Inclusive time includes the callee's work and must not be summed or interpreted as FFI overhead.

cProfile supplies no temporal ordering or batch attribution. Its capture does not automatically cover native worker threads; many C API attribute accesses and extension constructors are absent. The report lists the selected native functions actually captured and reports an unknown coverage result when none match. Use this evidence alongside the CUDA timeline, not as a complete crossing count.
