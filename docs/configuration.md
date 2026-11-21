# Configuration

A UniServe deployment is a package and nothing else: a Rust crate whose `Cargo.toml` states the package's name, which is the deployment's, the packages the deployment is composed of as ordinary `[dependencies]`, and the option values in `[package.metadata.uniserve]`, the table Cargo leaves to external tools. The options are one tree: its top level holds the options most deployments state, under the names vLLM's and SGLang's command lines give them (`--max-model-len` is `max_model_len`), the rest sit in `*_config` tables, one per part of the system they configure, and `[[worker_groups]]` tables state the [deployment layout](#deployment-layout) of a parallel configuration other than one tensor-parallel worker group per scheduler. There are no options on the command line and no other configuration file, and the base reads no deployment setting from the environment.

## Package

The smallest deployment is `cargo new` and one line, `model`:

```bash
cargo new qwen3 && cd qwen3
cat >> Cargo.toml <<'TOML'

[package.metadata.uniserve]
model = "Qwen/Qwen3-8B"
TOML
uniserve serve .
```

```toml
# configs/minimax_h3/ulysses4/Cargo.toml
[package]
name = "minimax-h3-ulysses4"
version = "0.1.0"
edition = "2024"

[package.metadata.uniserve]
model = "FastVideo/FastVideo-FastH3-8-Step-V2"
served_model_name = "FastH3"

[[package.metadata.uniserve.worker_groups]]
id = "model"
ranks = ["cuda:0-3"]
# ...
```

`uniserve serve <address>` takes one thing, the address of the package: a local directory, or a git address (`https://`, `ssh://`, `git@host:path`, `file://`, or a path ending in `.git`, with `#<reference>` naming a branch, tag or commit; the default branch otherwise), which the base clones into `$XDG_CACHE_HOME/uniserve/sources/` and checks out at the commit the reference names each time the command runs. The address is never something built: a package that depends on the interface crate `uniserve` has a module, which the engines build with cargo for `wasm32-unknown-unknown` into the base's cache and load, its `main` registering the packages it composes; a package that does not depend on it has no module and serves what is built in. Only the root package's options are read, as Cargo reads `[profile]` and `[patch]` at the root alone; a package's own parameters are the arguments of its `register`.

A package's kernel sources are the files of its `kernels` directory, beside `src`: the Triton programs, CuTe DSL build modules and CUDA C++ its kernels compile. They are data of the package, which the base reads and compiles, and never part of its module: a kernel names each file of its source by its path there (`uniserve::kernel_file!("gdn_cuda.cu", "recurrent/gdn_cuda.cu")`, the file's path in the compile job's workspace and its path in the calling package's `kernels` directory), and the base refuses a module whose build reads one (cargo's dep-info of the build lists every file the compiler read). The module's digest covers every file of every path package it is built from but those of their `kernels` directories, and each kernel source is recorded apart by the digest of its bytes (`proto::config::Package::kernels`) and kept on the host by that digest (`$XDG_CACHE_HOME/uniserve/kernels/<digest>`), so an edit of a kernel source changes the module of no package: it changes the modules the base compiles for the calls whose sources name the file, which an update takes as a generation of the same module ([admin](admin.md#updates)). What a revision records is what its engines build: the daemon that reads a package keeps a copy of every file its module's digest covers, the deployment's and the built-in packages' alike (`$XDG_CACHE_HOME/uniserve/sources/<digest>`, its workspace manifests naming the packages the copy holds), and every engine builds the module from that copy and compiles the kernel sources by their digests, so an edit of the working tree after the command read it reaches no update in flight, and a relaunch or a rollback builds exactly what its revision recorded.

The first run of a package's name on a node starts serving it, in the foreground; ending the command (`SIGINT` or `SIGTERM`) stops serving. **Running the command again while that name serves is the deployment's update** ([admin](admin.md#updates)): the command finds the daemon that serves the name through its socket in the deployment's runtime directory (`$XDG_RUNTIME_DIR/uniserve/deployments/<name>/daemon.sock`) and submits the address and its own executable; the daemon reads the package itself, compares it with the current revision and decides how each difference takes effect ([Effects](#effects)). A command of another `uniserve` executable has that executable read the package: the daemon executes it in place with the address before it reads anything ([The daemon's exec](admin.md#the-daemons-exec)), so an option the new executable adds is read by the configuration that has it. The command prints the update's phases and the revision's record, and ends with the change: with status 0 once it converged, otherwise with status 1 and the reason. While the command runs the change is on trial; its normal end follows the commit, and interrupting it rolls the change back. `uniserve stats <address>` reads the time series of the deployment the package's name serves from the same socket, at any time ([profiling](profiling.md#metrics-and-their-readers)).

```console
$ uniserve serve ./qwen3            # edited: max_num_batched_tokens = 4096
uniserve: updating qwen3 to /srv/qwen3 (5f1c2a9e0b7d)
uniserve: revision 7 converged (effect step, 30.0 s)
uniserve:   max_num_batched_tokens default -> 4096 (step)
```

What the deployment's module is built from is its source, identified by a digest: the lockfile of the package's workspace, every file of every path package the root package depends on, transitively, build products left out, the manifest of each workspace those packages inherit their fields from, and the toolchain and cargo configuration files (`rust-toolchain.toml`, `rust-toolchain`, `.cargo/config.toml`, `.cargo/config`) of the root package's directory and its parents. The root package's options are no part of it. Another digest is another module ([Effects](#effects)).

Every option is checked by its type when the package is read, and an error names its path: an unknown option, a value its option does not take, or zero for a positive count. A value is written as TOML writes it: `2`, `true`, `"text"`, `[1024, 4096]`, `{ mode = "quality" }`. A duration is whole seconds or text with units (`"500ms"`, `"30s"`, `"5m"`, `"1h"`). A byte size is whole bytes or text of an integer with a decimal (`"20MB"`) or binary (`"512MiB"`) unit. Paths in options resolve against the server's working directory. A package is checked the same way whether it starts the deployment or changes it: a target is refused while the deployment serves exactly when a start with it would be.

### Nodes

A deployment's nodes are its `hosts`, by host name, the leader first. Every node runs `uniserve serve` with the same package and finds its place in the list by its own host name (`uname -n`); the leader serves the API, applies every package and runs the engines' control, and every other node joins the leader at the first host's `admin_config.join` port (`29700` by default) and supervises the processes the layout places on its host. Each host resolves the leader's name. A package that lists no hosts is one node on whichever host serves it, and a host that does not find itself in a package that lists hosts refuses to serve it, naming the hosts. A rank whose `ranks` entry names no host runs on the leader's host.

```toml
hosts = ["gb200-a", "gb200-b"]

[[worker_groups]]
id = "model"
ranks = ["gb200-a/cuda:0-3", "gb200-b/cuda:0-3"]
```

A node other than the leader reads its own package's `hosts`, `admin_config.join` and `storage_config`; the rest of the deployment is the leader's. The packages of the hosts state the same `hosts` and join port. A deployment's update is the command run again on the leader's host: the leader carries the change to the other nodes, and a run of the command on another node while it serves is refused with the leader's name. A host that joins the deployment by a change of `hosts` runs the command there, its first run of the name.

The leader carries the deployment's module to the other nodes as its source. As it reads a package with a module whose `hosts` name several nodes, the leader keeps a copy of the module's source under its digest (`$XDG_CACHE_HOME/uniserve/sources/<digest>`, every file at its absolute path on the leader beneath it), and before it starts an engine on another node, and before the serving engines prepare a generation of another module, it sends that node the copy, which the node keeps under the same digest (`proto::process::CopySource`, `daemon::package::copy`). Every process of a node builds the module of a digest from the node's copy, at the root package's place in it, so a node builds the source the leader read whatever its own copy of the package holds, an update that changes any package's code reaches every node, and a relaunch or a rollback builds the source its launch names. A path dependency named by a relative path lies in the copy; one named by an absolute path is read at that path on every node. A root package that is a member of a workspace of other members it does not depend on builds on the leader alone.

### Revisions

Every package a deployment converged to is a revision, numbered upward and kept in the deployment's persistent state directory on each node, `$XDG_STATE_HOME/uniserve/deployments/<name>` (`~/.local/state/uniserve/deployments/<name>` without `XDG_STATE_HOME`), never in the runtime directory, which ends with the user's session:

```text
<state>/
  revisions/
    41/  source/  module_keys  revision.toml
    42/  source/  module_keys  revision.toml
  current -> revisions/42
```

`source/` holds the root package's own files (`Cargo.toml` with its options, `Cargo.lock`, `src/`), build products and nested repositories left out. `module_keys` records the key of every compiled module the revision's engines loaded, one per line (the digest of the module's source, constants, toolchain and GPU, [The compile cache](architecture.md#the-compile-cache)): a revision begins with the current one's keys and gains each key an engine reports while it is the newest, and every engine started for it finds those modules in the compile cache by their keys and compiles none of them. `revision.toml` records the change: when it began (`time`); who submitted it (`submitter`: `start` for the package a node started with, `operator` for a run of the command while the deployment serves, or the name of the controller whose returned options it is ([Controllers](#controllers))); where the package was read from (`source`: its `address`, its `directory`, the git `commit` it resolved to or the commit of the repository it lies in, and the `digest` of what its module is built from); the checkpoint's revision (`checkpoint`: the commit of the Hugging Face snapshot `model` resolves to); the version of `uniserve` that converged it with the digest of its executable (`uniserve`); each option it changed with its effect and its value before and after (`changes`); its heaviest effect (`effect`, `daemon` for a change that runs another `uniserve` executable, whatever options it changes); how it ended (`result`: `converging`, `converged`, `rolled_back` or `abandoned`); why it did not converge (`reason`); and how long it took (`seconds`). A change writes its revision's directory and syncs it before it executes, and replaces `current` with a link to it in one rename once the deployment converged; a change that did not converge records why and leaves `current` where it was. A revision a leader left converging when it ended is recorded `abandoned` when the deployment starts again. The newest 64 revisions are kept beside `current` and the one that converges. To undo a change that converged, run the command on the package of the revision before it (its `source/`, or its address at its commit).

A node started with the package its current revision holds starts that revision from its `source/`. A node started with another package starts it as a change of the current revision: it becomes current once the deployment serves, and the current revision starts instead when it does not come up.

### Schedule

Who computes in a step, on which group and how many tokens is the deployment's **schedule**: the implementation of `uniserve::schedule::Schedule` registered at the key `schedule`. A deployment that registers none is served by the built-in package `packages/schedules/arrival`; a deployment whose root crate depends on a schedule package and calls its `register` in `main` covers the built-in one, and an edit of the schedule is a program, swapped at the engines' next step ([admin](admin.md#updates)).

```rust
// src/main.rs of the deployment's root crate
fn main() {
    priority::register(); // packages/schedules/priority: register::schedule(Priority)
}
```

```rust
pub trait Schedule {
    /// Once a step: every group's batch.
    fn pick(&mut self, queue: &Queue, budget: &Budget) -> Vec<Batch>;
    /// In a shortage: who gives up, in order.
    fn preempt(&mut self, queue: &Queue, shortage: &Shortage) -> Vec<Victim>;
    /// Once a step, before `pick`: the waiting requests that end now with an error.
    fn reject(&mut self, queue: &Queue) -> Vec<RequestId>;
}
```

The same schedule decides at two places. The leader calls `pick` for each new request over the serving replicas' schedulers as its groups ([Replicas](#replicas)): the group of the batch the request first appears in computes its prompt, and asked again with the request running there with one token generated, the group it appears in generates its tokens, another group being a handoff. On that path `queue.stats(name)` reads the deployment's time series as a controller does (the observation store's `stats` table by metric name), and a metric the schedule records is written to the store, so a schedule's soft state it publishes as a gauge is one of the deployment's series. Every scheduler (one per replica) calls `pick` once a step over its worker groups that serve requests, numbered from zero: the `Queue` lists its running requests and its waiting requests in arrival order, a request's fields read through the base (`pending()`, `generated()`, `priority()`, `arrived_at()`, `emitted_at()`, `group()`, `extra(name)`, `output(name)`), each group's free positions and the requests it computes, the serving options and the instant; the `Budget` is the step's tokens (`max_num_batched_tokens`) and requests (`max_batch`, lowered to the captured buckets) and the captured buckets. A batch is a group and the work of the step there: `(request, tokens)`. A waiting request named in a batch is admitted there, in the order of the work, until the first whose memory the scheduler cannot place; a running request computes its next call (a prefill chunk of the tokens it was given, a decode, a verification of one token and the drafts it was given), or the refill of its draft cache in place of it while the cache is behind. In a shortage of a region's units the scheduler calls `preempt` with the group that is short, the positions it lacks and the shared blocks no request holds, each with its holders, its last read and its positions; it takes the victims in their order, a block evicted and a request ending as migratable to continue from its shared blocks, until what they free covers the shortage.

Before `pick`, every step, the scheduler calls `reject` on the same queue: the waiting requests it names end at once, each with an error of kind `rejected`, which the OpenAI handler responds to with `503` and the code `request_rejected`, and `pick` is then asked on the queue without them; a waiting request neither rejected nor named in a batch waits. A schedule rejects by its own rule: an overload, a tenant's quota, a deadline a request can no longer meet. A waiting request whose admission has started (`request.admitting()`) is past rejection: its memory is being placed, and naming it in a batch continues its admission. The leader's routing asks no `reject`. Two limits stay the base's, since they bound the memory the base spends on request records: a submission beyond `scheduler_config.max_queued_requests` waiting requests is refused as overloaded (`503`, `server_overloaded`), and so is a request beyond `server_config.max_concurrent_requests`; below them, which waiting request ends is the schedule's decision alone. The built-in schedule rejects none.

The scheduler holds every value a schedule returns to the interface before it uses any: a batch names a group of the queue; a request appears at most once in a step and is one the queue lists; a running request computes on the group that holds it, and a waiting request starts on a group that serves its first call; a work computes at least one token and no more than the request's `pending()`; the running requests' tokens are within the budget's tokens and their work within its requests (an admission computes nothing in the step that starts it); a victim is a running request or a block the shortage stated; a rejection names a waiting request whose admission has not started, once. A value outside these is refused, a rejection answer whole (none of its requests ends): the step forms nothing of it, the refusal is counted (`uniserve_schedule_refusals_total`), and the serving instance, whole, is asked again at the next step; while a generation's schedule stands its trial, the schedule the trial kept serves again and the scheduler reports `schedule_rolled_back`. A trap or a call past `scheduler_config.schedule_fuel` is the package's fault: the step forms nothing, the scheduler serves the schedule a trial kept (or a fresh instance of the serving one) and reports `schedule_rolled_back`, and a fresh instance that faults again before it decided a step fails the scheduler. A generation on trial rolls back on the report.

`packages/schedules/` holds schedule packages for the known decisions, each a library crate whose `register` registers it (some take an argument, as `register(share)`), with a deployment crate under `tests/deployments/<name>` that registers it:

| Package | Decision | What it returns |
| --- | --- | --- |
| `arrival` | The built-in schedule | Running requests in arrival order, decodes and prompt chunks in turn from step to step; each waiting request with its first chunk to the group computing the fewest requests among those whose free positions hold it, equally loaded groups in turn; in a shortage the unheld blocks least recently read first, then the short group's lowest-priority latest request |
| `shortest-first` | Admission and order | Waiting requests admitted by the fewest pending tokens first |
| `priority` | Fairness and priority | Running and waiting requests by `priority()`, then fewest `generated()`, then arrival; admission stops at the first that fits nowhere |
| `chunked-prefill` | Chunked prefill | Decodes first, then each prompt at most `chunked_prefill_size` tokens a step |
| `deadline` | Rejection by deadline | `register(deadlines)`, a deadline per priority: a waiting request of a bounded priority is rejected once its wait plus its estimated prefill (its pending tokens in chunks of `chunked_prefill_size`, each at the step time the base measured for the smallest prefill bucket that holds it) exceeds its priority's deadline; requests of other priorities are never rejected; `pick` and `preempt` are the built-in schedule's |
| `prefill-share` | The share of prefill and decode in a step | Decodes first, then prompts within the stated share of `budget.tokens` |
| `cache-aware` | Routing | Each waiting request to the group with the largest `group.hit(request)`, then the most free positions, then the fewest requests |
| `disaggregation` | Prefill and decode disaggregation and its ratio | Requests without a token on the first groups, the others on the rest, as many groups of each as the smoothed demand of each asks, at least one of each with two groups or more |
| `pd-schedule` | Prefill and decode disaggregation whose ratio follows the latencies, the verification length, the order in a shortage | `register(targets, pinned)`: requests without a token on the first groups, the others on the rest, each new prompt to the prefill group holding most of it unless the prefill groups' loads are out of balance (SGLang's cache-aware rule), a decode moving to the decode group computing the fewest requests; the prefill groups, from half the groups, one more every 5 s while the p99 `time_to_first_token_seconds` over 10 s misses `targets.ttft` and the p99 `inter_token_latency_seconds` meets `targets.tpot`, one fewer in the opposite case, published as the gauge `prefill_groups`, or `pinned` groups whatever they measure; a decode verifies its drafts whose `survival` is at least `targets.keep`; in a shortage every shared block, unheld first and least recently read first, then the short group's latest arrivals |
| `speculation` | Verification length | A decoding request's work is one plus the drafts whose survival, `request.output("survival")` or its measured acceptance, is at least the stated bound |
| `reclaim` | Preemption and reclamation | In a shortage every shared block first, unheld before held and least recently read first, then the short group's requests, the lowest priority and latest first |

### Runner

How a step executes is the deployment's **runner**: the implementation of `uniserve::runner::Runner` registered at the key `runner` with `uniserve::register::runner`. Capture and replay are the base's mechanism, the device backend's; the runner is the policy over them. Before serving, `warm_up` is handed the shapes the base prepared, the buckets of [`cuda_graph_config`](#cuda_graph_config) as `uniserve::schedule::Bucket`s (`function` the step's kind, `prefill`, `decode` or `verify`, or the drafter's `draft` of a deployment that speculates; `tokens`; `requests`, its rows; `microbatches`, the parts the base cuts a step of the shape into and runs interleaved, which `buckets` states and which is part of the shape, [Expert parallelism](expert_parallelism.md#microbatches)), captures each shape it will replay with `uniserve::compute::capture`, and returns the shapes it serves: batches are formed against those alone, and the schedule reads them in its budget (`Budget::buckets`), each with the step time the base measured at it, the device time of the batches that ran at the shape, smoothed a quarter of the weight to each new one, zero until one ran. Every step, `run` is handed the step's batch (its function, `batch.function()`, its tokens, `batch.tokens()`, and its requests), and for each function the step computes, its own and after it `draft` when the deployment speculates, replays one of its graphs (`uniserve::compute::replay`) or executes it now (`uniserve::compute::execute`), at the smallest prepared shape that holds it. A capture or a returned shape the base did not prepare, a replay of a graph that does not hold the step, a function computed twice, and a `run` that leaves a function of the step undone fail the step as the package's fault. A deployment that registers none is served by the built-in package `packages/runners/graph-runner` (`uniserve::speculative::SpeculativeRunner::default()`), which captures every prepared shape and replays the smallest that holds a step, the drafter's after it when the deployment speculates; a speculating deployment whose steps all execute registers `SpeculativeRunner::over(EagerRunner)`:

```rust
// The deployment's main: execute every step, capturing nothing.
fn main() {
    qwen3::register();
    uniserve::register::runner(uniserve::runner::EagerRunner);
}
```

`uniserve::runner::GraphRunner::new(buckets)` captures those of `buckets` the base prepared and executes a step none of them holds. A change of the runner is a change of the deployment's module: a kernel generation, whose new side warms the new runner up beside the serving one and switches at a step boundary. The runner decides for a causal model's steps and its drafter's; an expert join follows the step it runs beside, and the media runners capture every bucket they state.

### Controllers

A controller is a package that proposes the deployment's next options: an implementation of `uniserve::controller::Controller` (`period`, `tune`) that a package registers under its name with `uniserve::register::controller`, from the `main` of the deployment's root package. Every registered controller executes inside the engine's WebAssembly runtime (the daemon holds durable state and executes no package code): every `period` it calls `tune` with the options that serve (`uniserve::options::Options`: `model`, `max_model_len`, `max_num_batched_tokens`, `max_running_requests`, `chunked_prefill_size`, `tensor_parallel_size`, `data_parallel_size`, an unset count reading `0` and an unset chunk the step's whole token budget), and the controller reads the deployment's time series through `uniserve::stats::stats(name)` (the observation store's `stats` table by metric name: `.window(span).p99()`, `.p50()`, `.rate()`; a window of no observation is not a number). What `tune` returns, unless it is `None` or the same options, is the next package: the daemon submits it as an update whose revision names the controller as its `submitter`, on trial as any update and with the effects its options declare ([Effects](#effects)). The options it changed take its values and every other option keeps the value of the revision that serves when the update is applied, so submitters that change different options do not undo one another; options a start would refuse write no revision. A controller's calls do not overlap: its next call waits for its update to end and reads what it did. A controller's fields are its soft state: a change of the deployment's module starts its controllers anew, and a controller whose instance traps is loaded again at its next period.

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

The tree's controller packages, each a library crate under `packages/controllers/` a deployment depends on:

| Package | Reads | Returns |
| --- | --- | --- |
| `chunk` | `uniserve_tpot_seconds` and `uniserve_ttft_seconds` p99 over 10 s, every 10 s | `chunked_prefill_size`: halved while TPOT is over `tpot`, down to `low`; doubled while TTFT is over `ttft` and TPOT is not, up to `high` and the step's token budget |
| `layout` | `uniserve_scheduler_running_requests` median over `window`, `uniserve_generation_tokens_total` rate over a minute, every minute | `tensor_parallel_size` and `data_parallel_size` of the listed layout whose average throughput at the running requests' range (`running` bounds it) exceeds the serving one's by more than `margin` once both averaged `samples` values; options of no listed layout stay the operator's |

### Processors

A chat request is rendered into a prompt and its response parsed into reasoning, content and tool calls by the processor registered for the checkpoint's architecture (the first of `architectures` in its `config.json`). Each model package (`packages/models/{qwen3,qwen36,qwen4-exp}`, built into `uniserve-builtins` alongside shared chat helpers in `packages/chat`) binds its processor to the checkpoint's files (its tokenizer, its chat template, its generation defaults), renders with its template and parses with the reasoning and tool-call formats the model names; all package execution runs in the engine under wasmtime rather than in the daemon. A deployment covers it for an architecture by registering an implementation of `uniserve::handler::Processor` (`render`, `parse`) at that architecture with `uniserve::register::processor`: the engine then renders every chat request of the architecture with `render` (the conversation as JSON: `messages`, `tools`, `chat_template_kwargs`, `reasoning_effort`) and tokenizes the text it returns, and while the response streams it calls `parse` with the text generated so far and whether generation ended, emitting what the returned message (`content`, `reasoning_content`, `tool_calls`) gained since the previous call. A parse that takes back what it returned before fails the response. An edit of a processor, in the deployment's package or in the built-in packages and whether or not its crate also registers the model, is a program ([Effects](#effects)): the requests that arrive once it converged are processed by the new one, the requests in flight keep the one they arrived with.

### Handlers

Every network protocol and endpoint is a handler: an implementation of `uniserve::handler::Handler` (`accept`, `respond`) registered at its path with `uniserve::register::handler`. The daemon holds raw connections and byte streams (`uniserve-core`'s `Connections` machine) without executing package code; HTTP framing (`packages/protocols/http-api`), OpenAI and video endpoints (`packages/protocols/openai`), SQL queries (`packages/protocols/sql-query`), Dynamo registration (`packages/protocols/dynamo`), KV event publishing (`packages/protocols/kv-events`), and Prometheus/OTLP telemetry (`packages/protocols/telemetry`) are built-in packages compiled into `uniserve-builtins` and executed in the engine over `Connection`, `Request`, and `Series` handles. The built-in `openai` package registers `POST /v1/chat/completions` (`openai::ChatCompletions`), `GET /v1/models` (`openai::Models`), `/v1/videos` and its subpaths (`openai::Videos`), and `GET /v1/capabilities` (`openai::Capabilities`). A deployment's `main` registers its own beside them, or covers one: a request goes to the handler registered at the most specific path covering its path, and at one path the deployment's registration covers the built-in one. A path no handler covers is not found (`404`, `route_not_found`); a handler serves every method of its path and refuses the ones it does not take. Every handled path takes the API key and is admitted under `server_config.max_concurrent_requests` and `server_config.request_timeout`, and its requests are counted under the path of the handler that serves them.

The leader's daemon holds the raw connection buffers and durable request records while the engine's WebAssembly protocol packages frame HTTP and dispatch handlers and processors. `accept` is handed the request's method, path, headers (lowercase names; `x-request-id` is the request's identifier) and body, and returns either the whole response (a status, headers and a body: a listing, a refusal) or what it asks of the base (`uniserve::request::Action`): a new request, `Request::chat(body)` with `body` a chat completion request in OpenAI's schema, `Request::completion(body)` with a completion request in OpenAI's schema (`/v1/completions`: a prompt of text, which request processing tokenizes without a chat template, or of token identifiers, which it computes as they are, or a list of either) or `Request::video(content_type, body)` with a video request (JSON, or a `multipart/form-data` form of text parts), `streamed()` when the handler responds to each step and `background()` when the base computes it apart from its connection and keeps its record (a video job); or an operation on a kept record: `Request::retrieve(id)`, `list()`, `cancel(id)` and `content(id)`, its video. Extra fields the handler reads back when it responds are stored with `with_extra` and read with `extra`. Request processing parses and validates the chat completion or completion request (a request that does not parse, names no served model or that the processor refuses is answered with the standard error document, `{"error": {"message", "type", "param", "code"}}`), renders a chat request with the architecture's processor, and computes each choice of the response as a generation request of its own: one for a chat request, and for a completion one per prompt and sample (`n`), choice `prompt · n + sample`, every sample of a prompt the same prompt tokens and cache policy. Engine events are lowered into the request's outputs (`uniserve::handler::Output`: for each choice the prompt's tokens and what an `echo` prepends, the text, reasoning and tool-call deltas the processor parsed (a completion's text is parsed into none), each step's tokens with their log probabilities and their offset among the listed tokens' texts, and the choice's finish with its usage, the choice the outputs belong to stated by `Output::Choice` for a request of several; then `Output::Done` with the usage over every choice, each prompt counted once; or the failure with its status), and `respond` is called with them: a streamed request's handler is called once at once with no outputs, whose status and headers are the response's head (`text/event-stream` keeps the connection alive with comments while the request waits), then once a step of a choice with that step's outputs, each call's body appended to the response, the choices' steps interleaved as they come; any other request's handler is called once when the request ends, with every output, and that call's response is the whole response. A handler keeps nothing between calls: what a response needs of its earlier calls (the text a stop string may still complete, the outputs a document gathers until a stop condition ends it) is the request's protocol state, which `respond` returns as `Response::state` and the base holds with the request and hands back as `Request::state` at the next call, so the calls of one response may run on different instances, and a response an exec hands to the daemon's next image or an epoch's switch hands to the next engine goes on there with the handler at its path. A background request is responded to once at once with its record (`Output::Job`), and so are the operations on records; a video's response is the handler's head for its record and media (`Output::Media`), whose bytes are streamed as the body: the artifact's for `POST /v1/videos/sync`, a job's retained media for a download, which an exec hands to the daemon's next image between two chunks. The job store retains completed or failed jobs for one hour within 1 GiB of retained video by default. `uniserve::handler::models()` lists the names a request may name the served model by (the served model name, then each LoRA adapter's), and `uniserve::handler::capabilities()` what the base serves a video model with (its video rules and the jobs' retention, as JSON). A change of the deployment's module serves the requests that arrive after it converged with its handlers.

```rust
// The deployment's main: a plain-text prompt in at `/v1/echo`, its completion out, and the
// built-in chat endpoint wrapped to decode greedily (`tests/deployments/qwen3-echo`).
fn main() {
    qwen3::register();
    uniserve::register::handler("/v1/echo", Echo);
    uniserve::register::handler("/v1/chat/completions", Greedy);
}

impl Handler for Greedy {
    fn accept(&self, http: &http::Request) -> Result<Request, http::Response> {
        // ... the body with `temperature` set to 0 ...
        ChatCompletions.accept(&greedy)
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> http::Response {
        ChatCompletions.respond(request, outputs)
    }
}
```

### Model packages

The model a deployment's `main` registers for the checkpoint's architecture (`architectures[0]` of `config.json`), an implementation of `uniserve::model::Model` (`open`, `contexts`, `next`, `forward`, and `compute_logits` of a model that scores prompts; `next` returns a `uniserve::model::Forward`, the function a request runs next and the most positions it may commit) registered with `uniserve::register::model`, is a model package, which the engines serve in its module in place of their own family of the architecture: the model's `forward` runs in the module once per captured bucket and is replayed from then on. Each rank opens the model at its place in the `DeviceMesh` (`Model::open`), so a model package serves dense and routed models across tensor, pipeline, Ulysses sequence and expert splits ([Model packages](architecture.md#model-packages)). Its memory is laid out from the contexts its `contexts` declares (`#[derive(Contexts)]` on the struct of them, which the base owns and lends each forward): one appended context of every attention layer's keys and values, its cache, and any number of overwritten contexts, each a recurrent state a request keeps, whose snapshots are checkpoints at page boundaries: the layers its forward writes through the recurrent operators (`causal_conv1d`'s window of a convolution's last inputs, `gated_delta_rule`'s FP32 matrices), each with the fields they write and the declared bytes in all, or one field of its bytes when no such operator writes it; an appended context keyed by content, one row of the model's width a position, is the model's encoder output (`packages/models/qwen36`'s images): the rank sizes each image of a request and lays its pixels out as patch rows by the image processor the checkpoint's family binds to its processor files, the rules request processing sized the image's block by, and calls the model's function `encode` with the context's two halves (the image's patch rows and the rows to write) and the image's patch grid in its one request's record (`grid`, `"time,rows,columns"`), into the rank's encoder outputs, which are keyed by the image's digest and shared between requests; a prefill lends the context back as the rows its image tokens take and one U8 mark a token, each token's M-RoPE coordinates being its positions; a context with a window refuses the model, and so do two contexts keyed by content and an appended context neither the forward's attention, the draft's attention, nor the forward's kept rows write. A model whose `forward` is called with the function `draft` and writes keys and values into an appended context of its own there has a drafter (`packages/models/qwen36-mtp`): that context is the draft cache, an appended context its forward copies its last hidden states into (`compute::copy`) is the rows the draft continues from, and a deployment that speculates (`speculative_config`) verifies through the model's forward and drafts through its `draft`, each choosing its tokens through the runner's selection; which drafts stand is the runner's rejection rule. A prefill that scores its prompt (`prompt_logprobs`) chooses its rows' tokens in the package's forward like any other prefill, and the runner then scores every prompt token through the model's `compute_logits` of the hidden states the forward returned, 64 rows at a time: the runner's region and its shadow region hold one such chunk's logits, never every token's of the widest bucket. A routed block's experts are held in the checkpoint's order. A forward that traps ends the package's instance: the engine loads the package again in a new instance over the weights the first one read, runs the forward again when the trapped one launched nothing, and the requests in flight go on with the blocks they hold. A change of the deployment's module (another digest: its `main` edited, a dependency pointed at another package or edited) is a kernel generation: the serving engines open the model in the new module beside the serving one over the same weights, capture every graph with it, and switch to it whole at a step boundary, the requests in flight continuing; the trial and its rollback are a generation's ([Updates](admin.md#updates))

### Effects

Every option declares how a change of it takes effect, and a change takes the least its options need: the effects of the options it changes, merged per process (the daemon, the engines, the Storage Server).

| Effect | What happens |
| --- | --- |
| `step` | Takes effect immediately at the next step (and wakes idle schedulers) or next daemon operation, converging without waiting for `update_config.trial`. Every scheduler and router reads the updated step values (`proto::config::Tuning`, relayed to peers before schedulers step), including `chunked_prefill_size`, `max_batch`, `max_num_batched_tokens`, `starvation_timeout`, `prefetch_min_tokens`, `schedule_fuel`, `prefetch_timeout_base`, `prefetch_timeout_per_ki_token`, `lease`, `boundary_interval`, `state_interval`, `compare_tolerance`, and `speculative_config.rejection_sample_method` with `speculative_config.synthetic_acceptance_length`; live daemon policy (`server_config`, `update_config`, `migration_config`, `profiling_config.span_window`, `served_model_name`, `paused`, `asleep`, `flush`, `adapters`, and live `storage_config` fields) updates immediately in place |
| `program` | An edit of host code alone in the modules, the deployment's package's or the built-in packages': a change of the module whose device slice, the program slice of the module that holds only its device-side registrations ([its build](#a-deployments-servers)), stays as it was in every layer, with the same kernel sources and probes attached to the same device functions. Such an edit changes a `Schedule`, `Allocator`, `Handler`, `Processor`, `Controller`, `KvPolicy` or `Probe` wherever it lies, a crate that also registers a model or kernels among them, and nothing the devices compute. Built once on replica 0, whose engine compares the slices, installed from its `.wasm` bytes on sibling replicas, peer hosts and parked standbys without another `cargo build`, and swapped at the next step boundary with no model loaded, no bucket profiled, no graph captured and no paired forward; it converges immediately. Requests that arrive from the swap on are processed by the new processors; the requests in flight keep the ones they arrived with |
| `order` | The experts' new order is prepared beside the batches and committed at one computation boundary, converging immediately |
| `generation` | A change of a module that changes its device slice (code a `Model`, `Kernel`, `Runner`, `Tier` or a package's own interface reaches), a kernel source, a probe of another device function, or a graph-shaping option (`cuda_graph_config`, `max_logprobs`, `speculative_config.num_draft_tokens`). The serving engines compile through the compile cache and load the kernel modules the new launch tables name ([`compile_config`](#compile_config)), capture their graphs in the background and switch to them, as an update on trial |
| `epoch` | A new epoch's engines start beside the serving ones, take over its requests, and the previous epoch drains, as an update on trial. The daemon starts every engine from its own image, so an apply by a daemon whose image is of another build than the serving epoch's engines is an epoch too, whatever options it changes ([Updates](admin.md#updates)) |
| `daemon` | The daemon executes its image again in place ([The daemon's exec](admin.md#the-daemons-exec)), keeping its process id, every connection, the request records and every block, and its next image applies the rest of the change; a command of another `uniserve` executable executes that executable instead |

The effects are the two paths a change takes. On the fast path, `step`, `program`, `order`, and `generation`, the serving engine process takes the change; `step`, `program`, and `order` take effect at the next step boundary and converge immediately, while `generation` captures new CUDA graphs beside the serving ones and runs on trial. On the slow path the daemon executes its image again (`daemon`) and a new engine process starts beside the serving one (`epoch`); a command of another `uniserve` executable takes both, its engines being of the new image's build. An update on trial (`generation` or `epoch`) commits by itself once it served for `update_config.trial` with no fault and no threshold rolling it back ([`update_config`](#update_config)); its change converges then. On an engine, an epoch includes every lighter effect, and the daemon executes first, its next image applying the rest. The option tables below name each option's owner: what builds a main process takes an epoch, the modules' device code, the kernel sources and the graphs' options a generation, an edit of the modules' host code alone a step-boundary program swap, and startup-only daemon options the daemon's exec.

### A deployment's servers

Each node of a deployment runs two processes: the daemon (`uniserve serve`), the node's state-holding process, and the engine process (`uniserve engine`, started by the daemon from its own image). The daemon serves the deployment's storage on the node itself, on a thread of its own (`backends/storage-server`, see `architecture.md`): the listening socket engines reach it at, every block in host and device memory by its file descriptor, the buffer pool, the claims and the GPUs' quotas; it creates no CUDA context. The copies between the storage it holds run in its Transfer Server, a child process the daemon starts from its own image, which holds the CUDA contexts the copies need. A deployment's kernels compile in compile jobs, processes of the compile environment its engines start while they prepare ([`compile_config`](#compile_config)), and its module is built by every engine process (below). No server is shared between deployments, and each GPU belongs to one deployment. The storage server keeps its socket, lock and readiness record in the deployment's runtime directory, `$XDG_RUNTIME_DIR/uniserve/deployments/<name>/`, the name being the package's: `storage-server.sock`, with `storage-server.ready` and `storage-server.lock` beside it, and the command's socket `daemon.sock` lies there too. An operator's command names the server it reaches by `--deployment NAME`, or by `--socket PATH`.

Before a node's daemon starts an engine there, it claims the engine's GPUs for the deployment in the node's GPU registration file, `uniserve-gpus` in the system's temporary directory, one for every deployment of every user of the node: a GPU another deployment holds refuses the engine's start with an error naming the holding deployment, its user and its daemon's process. A claim lasts as long as the daemon that holds it, across its execs: it ends when the daemon stops, once its engines ended, or when its process ends, however it ends. GPUs are named by their node ordinal: the CUDA ordinal the deployment places a rank on, read through `CUDA_VISIBLE_DEVICES` when the daemon's environment narrows its devices, which then names them by ordinal.

The daemon's storage server serves with the settings of one document (`storage::Settings`), which the deployment states (`storage_config` below, with the connector of `kv_cache_config.mooncake`): the daemon starts the server with them when the node first needs it, and a change of them reaches the running server: it takes the settings it reads when it acts at once (`Request::Configure`), and the others across the daemon's exec, whose next image goes on with the server under them (below). The server binds its socket and its TCP endpoint before anything else (port `0` allowed) and reports both in its readiness record (`storage`, `peer`) with its settings, which the daemon's own record states once it serves. `uniserve storage-server status` prints that record from the running server, and `uniserve storage-server list` prints what it holds, with the deployment's buffer pool on lines led by `buffer pool of NAME:` (the blocks of each region and class that are shared, private or retired, each worker group's last completed batch and the stamps its deferred releases, commits, transfers and copy ends wait for, and the requests whose copies are in flight), or with `--json` the same listing as one JSON document (`storage::protocol::Listing`) for tools. A deployment's host KV cache is the host regions of its buffer pool, one memfd per rank index, which the server admits against the host's storage when a session first states the region. The storage lives as long as the daemon: the daemon's end, at its stop signal, releases the deployment's weights and caches on the node ([admin API](admin.md#nodes)).

The deployment's module is built by every engine process on its own host for its models, schedules, runners, handlers, processors, controllers, kernels, and probes (the daemon executes no package code). Each builds the root crate from its host's copy of the module's source when the host holds one, on every node of a deployment of several ([Nodes](#nodes)), and from the package's directory otherwise, with `cargo build --release --offline` for `wasm32-unknown-unknown` (passing `--config target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]` so out-of-tree crates need no `.cargo/config.toml` to link cleanly against `uniserve`'s host imports), with the toolchain channel the crate pins (its `rust-toolchain.toml`, or the one of the workspace it lies in, read by the engine and named to rustup; a toolchain file that names a `path` is refused), through the cargo `CARGO` names, else rustup's in `$HOME/.cargo/bin`, else `cargo` on the search path. The build runs the package's own code (its build scripts and procedural macros), so cargo runs confined (Landlock): it writes only its target directory and its workspace's `Cargo.lock`, reads no file of the user's sealing key directory (`keys` of the user's cache directory), and every process of it is killed once it runs past 30 minutes or holds more than half the host's available memory beyond 8 GiB; a host whose kernel cannot confine it builds no module. The daemon reads a package without running any program the package names: its `cargo metadata` runs confined, from a directory outside the package, so neither the package's cargo configuration nor its toolchain file is read. cargo's target directory is `packages` of the user's cache directory (`$XDG_CACHE_HOME/uniserve/packages`, else `~/.cache/uniserve/packages`), which every deployment of the user shares, so a change rebuilds only the crates that changed. The build is offline: the registry sources the crate's lockfile names lie in cargo's own cache beforehand. No option configures the build, and no built product is named anywhere: an engine builds the module once per process for each digest of what it is built from, and keeps the module's bytes, its device slice and its compiled machine code sealed (the digest of each, tagged under the user's sealing key), so a process reads back only what an engine wrote, and a crate that does not build, or a module that does not compile, fails the engine's start or the preparation of the generation that names it. The built-in packages (`packages/builtins` of the UniServe source tree the executable was built from, the schedule `arrival` among them) are built the same way into a module of their own, under the digest of their source, and the deployment's module's registrations cover theirs at the paths they register at. Every build of a module also builds its device slice, at the same time and from the same sources, into `slice` of the target directory, with `--cfg uniserve_slice="device"` added: under it the interface crate constructs each host-side implementation a package registers (`uniserve::register::schedule`, `handler`, `processor`, `controller`, `kv`, `probe`) without registering it, so the linker leaves out every function only host code reaches, and what remains is all the code that can run while a device computes or a graph is captured. The digest of the slice's sections other than its custom sections, kept beside the cached module, decides whether a change of the module is a `program` or a `generation` ([Effects](#effects)): equal slices compute alike on the devices. A slice that registers nothing has the empty digest, which is also that of no module; a module whose build recorded no slice compares as computing otherwise. Code that host and device registrations both reach is in the slice, and a reorganization of a crate's modules can move its device code within the slice: either takes a generation. The build compiles no kernel: kernels compile through the compile cache, whose roots and bounds `compile_config` states ([`compile_config`](#compile_config)).

Some options configure one kind of model, by what the served model family serves: `max_num_batched_tokens`, `scheduler_config.chunked_prefill_size`, `speculative_config`, `moe_config`, `kv_events_config`, `chat_config` and `adapters` configure chat models (such as Qwen3, Qwen3.6, Qwen3.8 Flash Next and DeepSeek-V4.1); `lora`, `lora_dir`, `video_config` and `media_config` configure video generation (MiniMax-H3). Startup refuses such an option stated for a model of the other kind, naming the option and the served family.

## Options

Each option's destination follows what its value is used for: a value that builds the main process is **build config**; one that selects an implementation is a **module selection**; one that only steers a decision is a **package parameter**; what the daemon reads stays in the **host layer**. An option a section does not name separately has the destination stated under that section's heading; the sections whose options split state it per field below.

### Top level

| Destination | Options |
| --- | --- |
| Operations the daemon applies in place (`step`, [admin API](admin.md#operations)) | `served_model_name`, `paused`, `asleep`, `flush`, `adapters` |
| Build config | `model`, `model_dir`, `max_model_len`, `lora`, `lora_dir`, `dtype`, `quantization`, `max_running_requests`, `mem_fraction_static`, `tensor_parallel_size`, `data_parallel_size`, `worker_groups`, `hosts`, `engine_host` |
| Host layer | `mm_processor_kwargs` |
| Step value | `max_num_batched_tokens`, the step's token budget every scheduler hands the deployment's schedule |
| Retired, refused by name | `quantization_config`: the option is stated as `quantization`, and the retired spelling is refused with the name to state instead |

| Option | Default | Meaning |
| --- | --- | --- |
| `model` | Required, or `model_dir` | The Hugging Face checkpoint the deployment serves, `<owner>/<name>[@<revision>][/<folder>]`: a repository at its default branch or at a branch, tag or commit, and the folder of it that holds the checkpoint when it is not the root. The leader resolves the revision to its commit and reads the checkpoint from the standard Hugging Face cache's snapshot of that commit (`HF_HUB_CACHE`, else `$HF_HOME/hub`, `~/.cache/huggingface/hub` by default), downloading what the snapshot lacks. A snapshot is read once it holds every file the Hub lists for the commit, each at its listed size and, for an LFS file, its listed SHA-256; a download that ended early is resumed by the next resolution, and a snapshot another Hub client placed is checked against the Hub's listing before it is read. `HF_ENDPOINT` names a mirror and `HF_TOKEN` the access token (else the token `hf auth login` wrote); `HF_HUB_DOWNLOAD_TIMEOUT` bounds, in seconds, how long a Hub connection or response may wait for the peer and `HF_HUB_ETAG_TIMEOUT` how long the revision's listing may take (10 each by default); with `HF_HUB_OFFLINE=1` nothing is downloaded, and the cache must hold the revision's snapshot. The engines open the snapshot, so every node of the deployment reads the same cache path |
| `model_dir` | Unset | A local checkpoint directory the deployment serves, read in place, instead of a repository; stating both is refused |
| `served_model_name` | `model` or `model_dir` | The single model name the API serves; a change renames the API from the next request on: a request naming the former name is refused, and the requests in flight under it end as they would have |
| `max_model_len` | The context length the checkpoint states where its family keeps it (a Qwen3 checkpoint's `max_position_embeddings`, a Qwen3.6 or Qwen3.8 Flash Next checkpoint's `text_config.max_position_embeddings`); a checkpoint that states none is refused, and a media pipeline (MiniMax-H3) has none, so its deployment must state it | Longest sequence a request may reach, in tokens; for a media pipeline the longest prompt presentation it admits |
| `lora` | Unset | A weight adapter fused into the checkpoint's weights at load and serving every request: the Hugging Face repository, or the folder of one, `<owner>/<name>[@<revision>][/<folder>]`, resolved as `model` is, that holds the adapter in its family's declared file and the contract of the student the adapter is, which states the network it edits, its schedule and its attention; video families only, and an adapter without a contract is refused (MiniMax-H3: `adapter_model.safetensors` and `fastvideo_inference.json`, [FastH3 adapters](minimax_h3/minimax_h3.md#fasth3-adapters)) |
| `lora_dir` | Unset | The adapter as a local directory holding the same two files, read in place, instead of a repository; stating both is refused |
| `dtype` | `"bfloat16"` | Element type of parameters and activations: `bfloat16`, `float16` or `float32` |
| `quantization` | `{}` | Precision policy: `mode` (`quality`, `balanced`, `performance`, `maximum`) and representations selected by module under `modules` (`bf16`, `fp16`, `fp8`, `nvfp4`); empty selects the checkpoint's own quantization. The model family interprets it when the engine opens the checkpoint and refuses a policy it does not serve, naming each module: MiniMax-H3 serves every mode and selection but `video_vae = "bf16"` over a dense checkpoint, converting its FP8 and NVFP4 modules' projections at load and measuring each activation's scale on every call ([FastH3 precision](minimax_h3/minimax_h3.md#precision)); the chat families state no mode and no module, and a checkpoint that declares its own quantization takes no policy |
| `mm_processor_kwargs` | `{}` | Options of the model's multimodal processor; MiniMax-H3 takes `reference_image_short_edge` and `enlarge_references` ([FastH3 guide](minimax_h3/minimax_h3.md#startup-and-capacity)) |
| `max_running_requests` | `128` | Concurrently running requests, clamped to what the workers hold: each worker group holds this many request slots, or as many as its ranks' shares of their GPUs hold beside the weights, the graph pools and the fewest KV units when fewer fit (a slot holds a token request's slot state and, for a model that keeps a recurrent state, one checkpoint of it, or a video request's trajectory and its products on the rank), and a start whose share holds no slot fails, naming the bytes one slot needs |
| `max_logprobs` | `20` | The most likely tokens a request may ask for at a generated or a prompt position (`top_logprobs`, `prompt_logprobs`), which every sampling graph computes for each row it samples; a request asking for more is refused. A change is a kernel generation (`generation`): the serving engines capture every graph again for the new candidates in the background, with the kept rows of a speculating runner sized for them, and switch to them whole at one batch boundary; until the update commits the API admits requests within the lower of the two counts, and after a rollback within the serving one |
| `max_num_batched_tokens` | The widest prefill batch the workers' captured graphs hold; `8192` when they capture none | Token work admitted in one scheduling step, the budget each scheduler hands the deployment's schedule; token models only |
| `mem_fraction_static` | `0.7` | The deployment's share of each device's storage for weights, static allocations, graph pools and the KV cache, in (0, 1]: the limit `⌊total × fraction⌋` of the GPU's quota, which both epochs of a configuration change and the host's Transfer Server share (`docs/admin.md`); a deployment group's `mem_fraction_static` overrides it for the group's ranks, and a GPU that holds ranks of several groups has the shares of them all (below). A lower share takes effect in the serving engines (`step`): each GPU's KV cache gives back its tail segments, the blocks the shrink evicts demoted to the host tier first, until the GPU's usage fits the lower limit, under which every rank then reserves; a higher share takes a new epoch, whose ranks divide it, and so does a change of a group's own share that raises it or states one where it stated none |
| `tensor_parallel_size` | `1` | Tensor-parallel workers of each scheduler's group without `worker_groups` |
| `data_parallel_size` | `1` | DP ranks, each a scheduler with its own KV cache and worker groups. Independent replicas each run an engine of their own, and the leader sends a request to the one with the fewest in flight, equally loaded ones in turn. With `moe_config.expert_parallel`, replicas of one rank each (`tensor_parallel_size` 1) share their experts and exchange tokens, so one engine runs every replica's scheduler and the request names the scheduler the leader chose for it; replicas of several tensor-parallel ranks each shard their experts over their own ranks and stay independent replicas. With `worker_groups`, the file's groups that serve requests form the schedulers as equal consecutive blocks |
| `worker_groups` | Unset | The [deployment layout](#deployment-layout): `[[worker_groups]]` tables placing worker groups and their blocks |
| `hosts` | `[]` | The deployment's nodes, by host name (`uname -n`), the leader first ([Nodes](#nodes)); empty, the deployment is one node on whichever host serves it |
| `engine_host` | The leader's host | The host of `hosts` that runs the engine and any ranks without an explicit host. Changing it starts a successor epoch there while the daemon that serves the API remains on the leader |
| `paused` | `false` | Whether new requests wait in the daemon instead of reaching an engine; the requests in flight go on. A change takes effect from the next request on |
| `asleep` | `false` | Whether the engines give back their KV cache and CUDA graph storage and keep their weights. While asleep new requests wait; once awake again, the token requests that were in flight are recomputed and the video requests continue from their stored step. A change takes effect at the engines' next step boundary |
| `flush` | `0` | How many times the prefix cache was flushed: each change of the number revokes every cached prefix page at the engines' next step boundary, the requests in flight keeping the pages they hold |
| `adapters` | `{}` | The LoRA adapters the workers hold (`[adapters]`), each the directory of a PEFT adapter under the name a request states as its `model` to compute with it; a change loads the adapters it adds into free slots of the workers' adapter pool and unloads the ones it removes, from the next request on, and an engine that starts later loads every one of them ([admin API](admin.md#lora-adapters)) |

A checkpoint that declares its own quantization in `config.json`'s `quantization_config` is read in the representation each weight's declaration and shard state; the declaration's `quant_method` names its producer, and the producer served is ModelOpt (`modelopt`), read in its own fields (`quant_algo`, `quantized_layers`). NVFP4 (`quant_algo: NVFP4`) runs NVFP4 products over activations encoded to NVFP4. A `MIXED_PRECISION` export states one algorithm per module in `quantized_layers`, and each module is read in its own: `FP8` is a per-tensor E4M3 product whose activation is encoded at the calibrated static `input_scale`; `NVFP4` as above. The weight-only algorithms keep the activations in their 16-bit type and are multiplied by products that decode the stored weight tile by tile as they multiply it (`dequant_gemm` for a projection, `gather_dequant_gemm` and `route_dequant_gemm` for routed experts): `W4A16_NVFP4` is the four NVFP4 fields of a projection with its `input_scale` unread, and `FP8_PB_WO` an E4M3 `weight` beside an FP32 `weight_scale` that holds one scale per block of the matrix, the blocks' extents being the two tables' ratio; no dense matrix is made of either. Routed experts of an export are read as it stores them, stacked in one tensor a projection or one module an expert. Qwen3.6-35B-A3B-NVFP4 (FP8 attention and gated delta projections, `W4A16_NVFP4` experts, shared experts and head) serves this way. Another producer's declaration (such as `quant_method: fp8` with a `weight_block_size`) and a shard that stores a `weight_scale_inv` beside a weight are refused at load, naming the module. A packed ModelOpt export of a diffusers pipeline declares its quantization in `modelopt_manifest.json` at its root instead: its calibrated projections are stored as `weight_packed`, `weight_scale` and `weight_tensor_scale`, run the same NVFP4 products, and encode their activations at the tensor scale the manifest states for each module (`activation_amax / (6 · 448)`). The key/value cache keeps the element type `kv_cache_config` states, the activations' otherwise.

### `server_config`

**Destination: host layer.** The leader daemon's application server reads these: how the HTTP and OpenAI API response; where the daemon listens is `admin_config`'s.


| Option | Default | Meaning |
| --- | --- | --- |
| `api_key` | Unset | Bearer token every route but `/health` requires; a Dynamo request-plane frame carries it as the `authorization` entry of its header map (`Bearer <key>`), and one without it is refused before any handler reads it and its connection closed. The configuration is its one source, and a stated key is not empty. Never printed |
| `request_timeout` | Unset | Time until a response head is sent, responded with 504 when it expires; streamed bodies are not bounded |
| `max_concurrent_requests` | Unset | In-flight chat and synchronous video requests above which requests are shed with 503 |
| `shutdown_timeout` | `"30s"` | Longest drain of in-flight requests at shutdown; `0` stops at once |
| `request_id_headers` | `false` | Add an `X-Request-Id` response header with the ID the request ran under |
| `max_request_head` | `"64KiB"` | Largest request head (request line and headers), and largest trailer section of a chunked request body; a larger head is responded to with 431 |
| `max_request_body` | `"64MiB"` | Largest request body of every route but the video submissions, which take what `media_config.max_request_bytes` of base64 media needs on top of it; a larger body is responded to with 413 |
| `stream_keep_alive` | `"15s"` | Time a server-sent-events response waits for its next event before a comment (`:`) keeps the connection alive |
| `max_request_id` | `128` | Longest client `X-Request-Id`, in bytes, taken as the request's ID; a longer one is replaced by a generated ID |
| `retry_after` | `"1s"` | `Retry-After` of a request the concurrency limit sheds, in whole seconds |

Every response states its body's framing in its head: `Content-Length` when its length is known, chunked otherwise; an HTTP/1.0 client, which cannot read chunks, reads a body of unknown length to the end of its connection. A request body may be chunked, with chunk extensions and a trailer section, which the server reads and discards.

### `admin_config`

**Destination: the daemon's own options.** The daemon's listeners read it: the client API's address, the admin API's Unix socket, `admin.sock` in the daemon's instance directory, which it serves apart from the client API ([admin API](admin.md#listeners)), and the port the leader accepts the deployment's other nodes on. The daemon binds every listener when it starts and states the endpoints it bound in its readiness record.

| Option | Default | Meaning |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | TCP address the daemon's client API listens on |
| `port` | `0` | TCP port the daemon's client API listens on; `0` picks a free one, which the readiness record states (`client`) |
| `uds` | Unset | Unix domain socket the client API listens on instead of TCP, owned through the lock `NAME.lock` beside it: a socket file a daemon that is gone left is replaced, a path another daemon owns is refused, and the file is removed at shutdown |
| `join` | `29700` | The TCP port the leader accepts the deployment's other nodes on, on every interface, and the port they join it at on the first host of `hosts`; bound only by a deployment of several nodes ([Nodes](#nodes)) |

### `storage_config`

**Destination: the storage server of the deployment's daemon on each node.** The settings of the storage server the daemon serves on every node (`[server]` of the server's settings document): the daemon starts its server with them, and a change of them reaches the running servers. A deployment of several nodes (`hosts`) has its servers accept other hosts on `0.0.0.0:0` unless `tcp` states an endpoint.

A change takes effect at the next step (`step`) when the running servers take every changed setting, each the next time it acts on it: `host_reserve_gib` at the next admission of host storage, `transfer_chunk_us` at each copy thread's next chunk and `transfer_progress_ms` at each task's next report, `child_restart_s` and `child_restart_max_s` at a child's next start, `shoot_down_s` at each shoot-down's next check, `directory` and `directory_period_ms` at the next report to the cluster directory, `handoff_transports` at the next handoff, and `transfer_deadline_s` and `put_deadline_s` for the tasks that start from then on while no `buffer_pool_trace` records. Otherwise the change is the daemon's exec (`daemon`): the server passes itself on to the daemon's next image with the new settings, which goes on with every connection, tensor and buffer pool ([The daemon's exec](admin.md#the-daemons-exec)). That is so for `tcp` (the listener for other hosts), `transfer_calibration` and `nixl_transports` (which the Transfer Server and its NIXL agent read once when they start), `buffer_pool_trace` (a trace starts from each pool's image, which states a pool faithfully only while none of its tasks is in flight, as at an exec) and, while a trace records, the two deadlines, which are part of each pool's state the trace holds only in an image; a change of `kv_cache_config.mooncake`, the connector the server runs as its child, takes the exec as well. The leader has every node's server take the change before the engines follow, and gives the servers back the serving settings when the change does not converge.

| Option | Default | Meaning |
| --- | --- | --- |
| `tcp` | Unset | The TCP endpoint (`HOST:PORT`, port `0` picks one) on which the server also accepts other hosts' heads and peers, which its readiness record states as `peer`; local connections only when unset. The endpoint is not authenticated |
| `host_reserve_gib` | `10` | Host storage, in GiB, that new host storage (a buffer pool's host region, the host copy of an epoch's weights) leaves to the host's other processes: storage the host's available storage less the reserve cannot hold is refused |
| `transfer_calibration` | Unset | The host's transfer calibration, the JSON document `uniserve storage-server calibrate --output PATH` writes on each host the deployment serves on (below): the server reads it when it starts and refuses to start on one it cannot read or that does not hold together. Unset: the server runs no Transfer Server, and refuses transfers as unavailable |
| `transfer_chunk_us` | `1000` | How long one chunk of the Transfer Server's copies lasts at the link's bandwidth, in microseconds; a chunk lasts at least the link's calibrated per-copy cost |
| `transfer_progress_ms` | `100` | How often a running transfer task reports the bytes it copied at most, in milliseconds |
| `nixl_transports` | `"selected"` | The transports the Transfer Server's NIXL agent takes between hosts, over the host's usable RDMA ports ([NIXL transfers](nixl.md)): `"selected"`, those UCX selects by itself; `"rdma"`, RDMA between processes and CUDA copies within one, so that a READ between two processes of one host crosses the network adapter as one between hosts does |
| `child_restart_s` | `5` | Seconds the server waits before it starts a child process again (its Mooncake connector or its Transfer Server), doubled for each process in a row that ended before it connected |
| `child_restart_max_s` | `300` | The longest wait, in seconds, before a child process starts again |
| `transfer_deadline_s` | `60` | How long a buffer pool's transfer of a request between worker groups may take, in seconds, before it is cancelled and responded as failed |
| `put_deadline_s` | `60` | How long a buffer pool's put of host copies to the remote store may take, in seconds, before it is stopped and responded with the keys put so far |
| `shoot_down_s` | `60` | How long a process the server killed (a previous writer) or followed (an engine that is gone) may take, in seconds, to leave every GPU whose storage it held once it exited; past it the shoot-down fails, the GPU needs a reset, and the requests that waited for it fail |
| `buffer_pool_trace` | Unset | A directory under which the server records every buffer pool's inputs and completions, in a subdirectory of its host's name so that a deployment's hosts share it, with the pool's response to each session's open and each segment's grant and withdrawal, the real time beside the pool's clock, and where each report to the cluster directory read the pool; the buffer pool's model and the data plane's check a run against it (`tools/verification/`); a failure to write stops the trace, not the pool |
| `server_trace` | Unset | A directory the server records its trace in, one file of JSON lines per server process: every claim, retention, tensor, storage, reservation, shoot-down, Transfer Server task and exec, with the server's state after each in the terms of its model (`tools/verification/device-storage`), against which a run is checked; a failure to write stops the trace, not the server |
| `directory` | Unset | The TCP endpoint (`HOST:PORT`) of the leader node's Storage Server, which holds the deployment's cluster directory (below): the server reports its node's pages there every `directory_period_ms`. The leader's daemon states it for every other node from its own server's endpoint, and leaves it unset on its own node; a leader whose server accepts no other hosts leaves each node's server to a directory of its own node alone |
| `directory_period_ms` | `1000` | How often, in milliseconds, the server reports what its node holds to the cluster directory: what the directory states of a node lags its pages by up to this period |
| `handoff_transports` | `["nixl"]` | The transports a handoff's pages may cross hosts by, which the KV program's handoff hook chooses among ([Replicas](#replicas)): `"nixl"`, NIXL ([NIXL transfers](nixl.md)), and `"mooncake"`, Mooncake Transfer Engine ([Mooncake](mooncake.md)). With `"mooncake"` listed, a server that accepts other hosts starts its Transfer Server's engine when the Transfer Server starts. Empty, a handoff that crosses hosts takes no transport, and its decode replica computes the prompt |

The cluster directory states which pages each node of the deployment holds on its device caches and its host KV cache, and which pages Mooncake Store holds: every node's server reports its own node every `directory_period_ms` to the leader node's server (`directory`), whose report replaces what the directory held of the node, and the leader's server forgets a node whose reporting connection closed until it reports again; nothing of it is written to disk. With `kv_cache_config.mooncake.events`, the leader's server subscribes to the Mooncake master's object events and keeps which pages the store holds, a page while any object of its key stands. The KV program's tiering hook steps over it on the leader's node. What the directory states may lag the tiers: a page it names that is gone is computed, and nothing else follows from it, since every read of a page by key is responded to by the tier that holds it.

The Transfer Server copies by its host's calibration, which `uniserve storage-server calibrate --output PATH` measures on the host and `transfer_calibration` names (`backends/storage-server/src/transfer/calibration`). The calibration states the GPUs the Transfer Server copies on (with `--host-only`, none, and the Transfer Server loads no CUDA driver), the device storage its CUDA context takes on each GPU as NVML attributes it, and each path's bandwidth and per-copy cost: each GPU to itself, each pair of GPUs that can address each other, each GPU to and from host storage on its NUMA node, and host storage to itself; with `--reads`, NIXL READs into host storage and each GPU through the host's RDMA ports (two agents of the step, limited to RDMA, which needs the NIXL package and a usable RDMA port); with `--mooncake-reads`, Mooncake Transfer Engine READs into host storage and each GPU through the same ports (two engines of the step, which needs the Mooncake package, [Mooncake](mooncake.md)), the rate the Transfer Server paces the spans that cross hosts over Mooncake at; with `--fabric`, copies into each GPU from another GPU's allocation imported by its fabric handle (which needs GPUs that export fabric handles), the slowest over the host's other GPUs. Each path's bandwidth is one untimed copy of `--sample-mib` MiB (default `64`) and then `--samples` timed ones (default `8`), and its per-copy cost the least time of as many copies of one page, from submission to the host's observation of the completion. A copy over a path the calibration does not state fails, naming the path; the Transfer Server measures nothing itself. A link's chunks last `transfer_chunk_us` at its bandwidth, and at least its per-copy cost, in whole pages; a copy engine or a READ keeps one chunk copying and as many more in flight as the per-copy cost lasts chunks. A link's byte budget is a share of its calibrated bandwidth, which a head halves down to 1/64 and restores by 1/8 of the bandwidth per second, so a restoration from the floor lasts at most 7.9 s (the storage protocol's `Throttle::FLOOR`, `Throttle::RESTORE_PER_SECOND` and `Throttle::restoration`).

### `load_config`

**Destination: build config.**


| Option | Default | Meaning |
| --- | --- | --- |
| `load_format` | `"safetensors"` | First path segment of the `load` operator key (`load/<load_format>/<dtype>`): `"safetensors"` reads checkpoint safetensors files; `"dummy"` reads only `config.json` and dispatches to `load/dummy` (deterministic synthetic weights on the real device for rapid startup, profiling, and update testing alongside `tests/packages/mock`) |

### `kv_cache_config`

**Destination: build config**, except two switches. `prefix_caching` and `host_tier` switched off take effect at the schedulers' next step (`step`): from it on no step reads or writes a cached prefix, or offloads a page to the host tier, and the pages cached so far leave by eviction. Switched on, each takes a new epoch (`epoch`), which lays out the storage the capability needs (the host region). The host tier's size (`host_ratio`, `host_gib`) takes a new epoch: the host region is created at its size when the deployment's first epoch opens it, under a name its size is no part of.


| Option | Default | Meaning |
| --- | --- | --- |
| `max_tokens` | Sized from storage: what `mem_fraction_static` of the device leaves once the weights, the graph pools and the process's allowance are counted | Capacity in tokens. A model that keeps a recurrent state per request keeps its checkpoints in a region of their own beside the KV cache: one checkpoint per request slot, and of the storage left beyond those and the KV cache's fixed parts, as many bytes for further checkpoints as for the KV cache (SGLang's proportion of its Mamba pool to its KV pool); with `max_tokens` stated, as many bytes as the stated capacity's pages take |
| `block_size` | `64`, the largest page the paged-attention kernels read | Tokens per page of the cache group with the widest token rows, a power of two the attention kernels read; a block of the buffer pool's KV classes is one page |
| `dtype` | Each layer's compute type | `bfloat16`, `float16`, `float32` or `float8_e4m3fn`. A dense cache of another type than the layers' (a `bfloat16` model's `float16` cache) holds each key and value rounded to nearest into its type as the cache write stores it, and is read by the built-in kernel package's Triton attention programs, since trtllm-gen has kernels only for a cache of the queries' own type (`architecture.md`, Attention) |
| `prefix_caching` | `true` | Reuse and retain cached prompt prefixes across requests |
| `host_tier` | `true` | With `prefix_caching`, offload prompt pages to the host KV cache of each host's Storage Server and load them back when a later prompt's prefix continues past the device cache's match: every published page of a full-attention cache group, and a sliding-window group's window before each aligned boundary (`boundary_interval`) |
| `host_ratio` | `2.0` | With `host_tier`, the host KV cache's token count over the device KV cache's, the same on every rank of an epoch (as SGLang's `--hicache-ratio`): each cache group's host region holds that many tokens' pages, and all of them together at most half of the host memory available when the epoch opens its session beside the graphs its warm-up captures then (24 MiB of host memory a bucket, the most a captured graph holds), every group keeping the same share of its pages |
| `host_gib` | None | With `host_tier`, the deployment's host KV cache on each host, in GiB, in place of `host_ratio` (as SGLang's `--hicache-size`): each cache group's host region holds as many pages as this holds over the bytes a page takes on the group's ranks. The host's Storage Server refuses a host region its available storage cannot hold |
| `mooncake` | None | With `host_tier`, keep every page of the host KV cache in Mooncake, the KV storage, and prefetch hits of at least 256 tokens back into the host KV cache at admission; the pages an epoch change evicts from the device pass through the host KV cache into Mooncake: an object with `master` (`host:port`, required), `metadata` (`"P2PHANDSHAKE"`, or an `http://`, `etcd://` or `redis://` metadata server URL), `transport` (`"tcp"` or `"rdma"`, `"tcp"`), `device` (RDMA devices, automatic when empty) `segment_gib` (host storage each host contributes to Mooncake, `0`) and `events` (`host:port`, the master's KV event publisher, `--kv_events_bind_endpoint`, whose stored and removed object events the cluster directory follows for the store's pages; none when unset). It is part of the settings of the deployment's Storage Servers, whose connector opens Mooncake Store's C API (`libmooncake_store.so`, built with `WITH_STORE_C_SHARED`) from the loader's default search path and names its host by the host's own name |
| `boundary_interval` | `64` | With `host_tier`, the pages of the largest block size between the aligned boundaries a long prompt offloads its sliding windows before; a prompt also offloads them before the last boundary a reissue of it reuses and before its last full page. Larger intervals offload fewer windows, and a prompt that continues one offloaded earlier reuses less of it |
| `state_interval` | `256` | For a model that keeps a recurrent state per request, the decoded tokens between two checkpoints of a request's state (as SGLang's `--mamba-track-interval`); a prompt call checkpoints the last page boundary it reaches whatever the interval. A request resumed by its tokens (a migration, an epoch change, a prefix reuse) recomputes at most this many decoded tokens; a checkpoint, every recurrent layer's state, is one block of the cache's state group, a run of KV units the pool numbers as it numbers pages (`state_units`), so pages and checkpoints divide one region by what the requests hold |
| `prefetch_timeout_base` | `"1s"` | The time a copy of cached blocks the scheduler asks for may take whatever its size before it gives the copy up and the request computes those tokens, starts from noise or leaves with no stored step instead (as SGLang's `prefetch_timeout_base`): a prefetch from Mooncake, a load from or store to the host KV cache, and a stored trajectory's restore |
| `lease` | `"30s"` | How long a prefill replica keeps the KV of a request it transferred for the decode replica to import, at most ([Replicas](#replicas)): the decode replica's import returns it earlier, and a lease that passes releases the pages and leaves the continuation to compute its prompt again |
| `prefetch_timeout_per_ki_token` | `"250ms"` | The time such a copy may take beyond `prefetch_timeout_base` for every 1024 tokens it moves (as SGLang's `prefetch_timeout_per_ki_token`) |

### `scheduler_config`

**Destination, per field:** `max_queued_requests`, `chunked_prefill_size`, `max_batch` and `max_num_batched_tokens` are the limits each scheduler obeys and the budget it hands the deployment's schedule ([Schedule](#schedule)), bounded by the build config's limits, which a change applies at each scheduler's next step within the batch the running processes were started for; `starvation_timeout` and `prefetch_min_tokens` take effect at each scheduler's next step; `schedule_fuel` is what every call into the deployment's schedule runs within, from the next generation on.

**Read at:** the options are the schedulers' limits (`proto::config::SchedulerConfig::of`), where the captured decode graphs' rows and the deployment's running requests bound `max_batch`; a `max_num_batched_tokens` above the buckets is refused at load rather than clamped.


| Option | Default | Meaning |
| --- | --- | --- |
| `max_queued_requests` | Unbounded | Waiting requests, and finished ones with undelivered events, before a submission is refused as overloaded |
| `chunked_prefill_size` | `8192` | Prompt tokens one request prefills in one step; token models only |
| `max_batch` | `128` | Calls assembled into one forward batch, clamped to what the workers accept |
| `schedule_fuel` | `10000000` | The fuel (wasmtime's count of executed instructions) one call into the deployment's schedule may consume; a call that runs past its fuel is the package's fault, which ends its instance. Far above what a schedule's `pick` of a step over a thousand running requests consumes, and a bound on a call that never returns |
| `starvation_timeout` | `"30s"` | How long a running request that waits for no transfer may go without progressing before its scheduler ends it as starved (with nothing else of the scheduler running, the scheduler fails) |
| `prefetch_min_tokens` | `256` | The smallest prefix-hit deepening worth fetching from the host or the remote tier, in tokens; a shorter hit is computed faster than it is fetched |

### `speculative_config`

**Destination:** `num_draft_tokens`, a kernel generation (the serving engines load the model again for the new count beside the serving weights, its drafter's weights added or released, and capture its graphs in the background); `rejection_sample_method` and `synthetic_acceptance_length`, the step values (`step`).

**Read at:** where the draft is built, and by each scheduler, which bounds every request's drafts by it and gives every verification batch the acceptance rule of its revision.


Speculative decoding with the model's own drafter, the multi-token prediction layer a checkpoint declares (`mtp_num_hidden_layers`); token models only. Every step, each decoding request's verification evaluates its committed token followed by the draft tokens the drafter proposed after its last step and commits the longest prefix of drafts the model's own selections agree with, plus the model's token after it, so a request generates the tokens it would without speculation, one or more per step. The scheduler chooses each request's draft count every step: the drafts proposed, at most `num_draft_tokens` and one fewer than the tokens the request may still generate. The drafter keeps a cache of its own per request, the draft cache: optional state held in its own group of the KV cache, published, reused and offloaded to the host KV cache as the other groups' pages are, and released from a running request when another request's required pages need the units. A request without its draft cache (a prompt prefix reused without it, a request an epoch change moved from an epoch that did not speculate, a draft cache released for another request) verifies no drafts, a verification of one token, and decodes as without speculation; a refill then evaluates the model again over the positions before the draft cache entries the request wrote itself, in chunks of the token budget the step leaves: the scheduler runs it in place of the request's verification whenever the draft cache is behind and its draft blocks can be written. The verification's drafts are what the deployment's schedule gave the request: its tokens in a step are one and the drafts verified, at most those proposed ([Schedule](#schedule)). A new request writes its draft cache while it prefills and speculates from its first decoding step. A deployment that speculates captures and replays its prefill, verification and drafter graphs. Each position of a verification samples as a decode at that position would, with the uniform its request's seed and position address, and a draft is accepted exactly when that sample equals it: the drafter proposes the argmax of its own logits, so this is the rejection rule for a deterministic drafter, and a request's outputs keep the model's distribution; a greedy request generates the tokens it would without speculation, up to the rounding of the decode kernels, which reduce a verification's rows in another order than a decode of one row (a near-even split may then fall the other way, as it may between two decode batch sizes), and a seeded sampled request reproduces. That is the standard rejection sampling method; the synthetic one (`rejection_sample_method = "synthetic"`) accepts drafts by a stated acceptance length instead of the model's samples, for measuring a deployment at a fixed acceptance (below). A model that keeps a recurrent state per request (Qwen3.6-35B-A3B's gated delta networks) advances it over a verification's accepted tokens only, and refills no draft cache: its request without one verifies no drafts. Speculation needs the checkpoint's multi-token-prediction layers (`mtp_num_hidden_layers` above zero), which load only when it is set, and a deployment whose experts are not split across ranks. `/metrics` reports `uniserve_spec_verify_rows_total`, `_draft_tokens`, `_accepted_tokens`, `_rejected_tokens` and `_committed_tokens` over the verifications that carried drafts, and `uniserve_spec_decode_accepted_length`, the tokens such a verification committed on average over the last report.

| Option | Default | Meaning |
| --- | --- | --- |
| `num_draft_tokens` | `0` | The most draft tokens a verification carries per request; `0` does not speculate. A change is a kernel generation (`generation`) inside the serving engines: each rank loads the model again for the new count beside the serving weights (from zero it adds the drafter's weights, to zero it releases them at the commit), the verification buckets and the kept rows are captured for the new count, and the shapes switch whole at one batch boundary, a request in flight carrying no more drafts than the new count from the switch on. The draft cache is laid out whether or not the deployment speculates, so a request that starts speculating at the switch verifies over it; a request of a model that keeps a recurrent state, which refills no draft cache, verifies no drafts until it ends. A request's recurrent state lives in blocks of the cache's state group (its live block and, when speculating, per-token verification blocks), which every shape addresses alike. The checkpoints of the prefix cache keep the state a request resumes from at a block boundary, which no count of drafts changes, so those on the GPUs and in host memory serve every count. The extra GPU memory the new weights and graphs take beside the serving ones counts in the room the generation makes: KV pages are demoted to host memory and the cache gives back segments until the commit |
| `rejection_sample_method` | `"standard"` | Which drafts a verification accepts: vLLM 0.34.0's option, with its methods `"standard"` and `"synthetic"`. `"standard"` accepts a draft when the model's own sample at its position equals it, which keeps the model's distribution (above). `"synthetic"` accepts by `synthetic_acceptance_length` whatever the tokens: the draft at offset `i` stands when every earlier one stood and the request's acceptance draw at its position, a uniform of the request's random stream (its seed, or its identity without one) at the position at a stage of its own, is below offset `i`'s conditional rate (vLLM's `u < rate`), so a seeded request accepts alike in every batch. A verification commits its accepted drafts and the model's token after them under either method, its output, scores and draft cache reading those tokens. A change is a step value (`step`): the rule and the rates are device columns of every verification batch, so the serving graphs switch at the next step of each scheduler, with no kernel generation and no shadow comparison |
| `synthetic_acceptance_length` | Unset | The mean tokens a verification of `num_draft_tokens` drafts commits under the synthetic method (vLLM's `synthetic_acceptance_length`), in `[1, num_draft_tokens + 1]`; stated exactly when `rejection_sample_method` is `"synthetic"`, otherwise refused at startup and at an update with vLLM's rules. It resolves to vLLM's minimum-variance table: with `a = length − 1`, the first `⌊a⌋` drafts stand always, the next with probability `a − ⌊a⌋` and the rest never (vLLM's `_acceptance_length_to_rates`), each offset's conditional rate being its rate over the one before it (`unconditional_to_conditional_rates`); `3.25` over three drafts is the rates `[1, 1, 0.25]`. While a generation of another `num_draft_tokens` is not yet switched to, its verifications take the first rates of the table and reject past them. A change is a step value (`step`) |

### `migration_config`

**Destination: host layer.**


A token request that generates text moves to the engine that serves next when its epoch parks for an epoch change or a rollback, or loses the workers that hold it; it continues after the last token it delivered, with the same output and usage.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_migrations` | `3` | Migrations caused by lost workers, a lost engine process or a failed epoch on trial that a request survives before it fails; migrations of an epoch change or a rollback are not counted |

### `update_config`

**Destination: the daemon's own options.**

How an update keeps and judges what it replaces ([admin API](admin.md#updates)): how long its trial lasts before it commits by itself, how the requests it migrates continue, what the previous epoch keeps for a rollback, and when the trial rolls back without the operator. The options govern every update of the deployment; a change of them is a change of the daemon's own options, the daemon's exec.

| Option | Default | Meaning |
| --- | --- | --- |
| `trial` | `"30s"` | How long an update is on trial: an update that no fault and no threshold rolled back by then commits, the kept side is released, and its change converges |
| `in_flight` | `"keep"` | How the requests an epoch's switch migrates continue on the target when it computes other numerics than the epoch they ran on: `keep`, each continuing with the state it reached, which the target reads as its own (the pages it writes afterwards reach no shared tier); `recompute`, each computing its state again from its tokens, exactly |
| `previous_epoch` | `"parked"` | What the previous epoch keeps while its successor is on trial: `parked`, its drained processes, communicators, graph storage and weights, so that a rollback serves it again at once; `weights`, its weights alone, its processes exiting as the trial begins and the rest of its storage released, so that a rollback starts it again on them; `host`, as `weights` with the weights its successor does not map moved to host storage through each host's Transfer Server, and a rollback returns them to the GPUs as it starts the previous epoch again. A host whose Storage Server runs no Transfer Server, or that cannot hold them under its host-storage rule, keeps them on its GPUs, and the update's `log` events report the previous epoch kept as `weights` with each host's reason (`epoch_form`'s `previous_epoch_kept` and `host_refused`, [admin API](admin.md#status)) |
| `drain_s` | `5` | Seconds a serving engine steps its running requests at an epoch switch, beside the target that was promoted before it: a request that ends within them ends there, and one still running then ends as migratable and continues on the target. It bounds the time both epochs share each GPU; zero ends every running request at the drain. A rollback drains the target with the same deadline. A switch to model files that process requests otherwise reads none of it: the draining side runs every request it holds to its end ([Admin API](admin.md), Updates) |
| `transfer_slowdown` | Unset | How much longer than before the change a serving scheduler's step may take while the successor prepares, as a fraction (`0.1` for 10%), past which the leader halves the byte budgets of the links the change's transfers use on every node, each second while it lasts, and restores them once every scheduler's steps are back within it. It has no default: measure it on the target hardware and workload (below); unset, the transfers take their links' whole budgets |
| `baseline` | `"60s"` | The span of serving steps before a preparation that each scheduler's baseline step times for `transfer_slowdown` are read from |
| `baseline_batches` | `20` | The fewest batches of one batch-size range that make a scheduler's baseline step time in that range, so that a range the load visited for a few steps sets none |
| `trace` | Unset | A directory the leader's daemon records its trace of convergence in, one file of JSON lines per daemon process (`<deployment>-<pid>.jsonl`): every input its updater and the deployment's revisions act on (an apply, the engines' events of one wake, a commit, a rollback, a threshold crossed, a relaunch, a revision begun, locked, converged or ended), what the daemon sent doing so and the state it left, in the terms of the convergence model that `tools/verification/convergence` checks it against; a failure to write stops the trace, not the daemon |
| `rollback.failure_rate` | Unset | The share of the requests that end during the trial, in (0, 1], past which a trial whose requests failed rolls back |
| `rollback.step_time_regression` | Unset | How much longer than the previous epoch's average step before the switch the successor's may take, as a fraction (`0.2` for 20%), before the trial rolls back |
| `rollback.throughput_regression` | Unset | How much lower than the previous epoch's token throughput before the switch the successor's may fall, as a fraction, before the trial rolls back |
| `rollback.window` | Unset | The span step time and throughput are averaged over, up to the switch and up to now during the trial; a regression decides nothing before a whole span of the trial passed, or for a previous epoch that ran no batch in its span; required with either regression |
| `rollback.metrics` | `{}` | Thresholds on any metric of the deployment's time series, by the metric's name: the most its series may add up over the trial (a counter's increase, a histogram's sum of observations), past which the trial rolls back. A probe judges updates this way: with the `agreement` probe attached, `{ departed_tokens_total = 0 }` rolls an update back at the first chosen token it departs on from the code it replaces beyond a near tie ([profiling](profiling.md#the-reference-probes)); a series that holds no value of the trial decides nothing |

A trial also rolls back, whatever these state, on a fault of the successor: an error that leaves a main process unusable (an illegal memory access), a stalled job, non-finite logits, or a main process's exit. None of the thresholds has a default: each is measured on the deployment's own workload. A threshold that is passed rolls the update back as a fault does, with the threshold's name as the failure's `kind` (`metrics` for a metric's, whose `reason` names the metric) and what it read as the `reason`; the status's report states the trial under `update.trial` ([admin API](admin.md#status)): the thresholds, the requests that ended and failed, and each replica's baseline and rates. The same thresholds decide a generation update on trial.

`transfer_slowdown` compares each scheduler's steps with its own steps of the same size before the preparation (`backends/daemon/src/updates/interference.rs`). A step's time is a report's host-observed batch time over its batches, the step time the rollback thresholds read; a step's size is the power-of-two range of the report's query tokens per batch, since a step computing more tokens takes longer whatever the transfers do. A scheduler's baseline in a range is its batch time per batch over the `baseline` before the preparation, once its reports there hold `baseline_batches` batches; a report in a range without a baseline decides nothing. The leader decides as each report arrives, on the reports that arrived since its previous decision. The update's status gives the latest ratio and the halvings and restorations the leader sent (`transfers`). The halving takes every link a task of the deployment copies over at that moment (a deployment changes one epoch at a time), and the restoration every link a halving reduced, which the Transfer Server grows back by 1/8 of its bandwidth per second; the end of the preparation restores them too.

How a value is measured, as one measurement on GB200 chose 0.1 for its workload (protocol, raw data and tables in `artifacts/transfer-interference/`): Qwen3-30B-A3B served on one GPU in BF16 under a closed-loop decode load of 64 concurrent requests of 128 prompt and 1024 output tokens (68 query tokens per step, 20.5 ms steps), while the Transfer Server copied into that GPU at a link's whole budget and at 1/4, 1/16 and 1/64 of it, 30 s per point, in three runs, each with a fresh server. The step time is the one the leader reads, per once-a-second report.

| Copies into the serving GPU | Budget 1 | 1/4 | 1/16 | 1/64 |
| --- | --- | --- | --- | --- |
| Within the GPU (1.82 TB/s at budget 1) | ×2.96 | ×1.60 | ×1.14 | ×1.03 |
| From host storage (209 GB/s) | ×1.16 | ×1.02 | ×1.00 | ×1.00 |
| From another GPU of the host (779 GB/s) | ×1.08 | ×1.01 | ×1.00 | ×1.00 |

Each entry is the median over the point's reports of the step time over its run's median without copies (the three runs agree within 0.04). Without copies, a report's step time departs from the median by at most 4.4% in 99% of reports, and one report of 354 exceeds it by more than 10% (15%). Read as the leader decides, one report at a time, a tolerance of 0.1 is exceeded by 0.3% of the reports without copies, by every report of copies within the GPU at budgets down to 1/16 and by 98% of those from host storage at its whole budget, which slow the steps by 14% or more, and by 10% of the reports of copies from another GPU at its whole budget, which slow them by 8%. A tolerance of 0.05 would be exceeded by 0.8% of the reports without copies and by up to 20% of those of copies that slow the steps by 3% or less (within the GPU at 1/64 of its budget), which 0.1 exceeds in at most 5%; one of 0.15 would let copies within the GPU at 1/16 of their budget (14%) through in 59% of the reports. Other hardware, models and loads are measured the same way before a value is stated for them.

### `device_config`

**Destination: build config** — it decides where ranks run, by the rule that places `worker_groups` and `engine_host` there — except `queue_depth`, which no storage is sized by: the schedulers keep that many of each group's batches in flight from their next step on (`step`), a group with more in flight submitting none until they end, and so does a change of the queue depths of `worker_groups` alone.


`device`, `devices`, `worker_hosts` and `queue_depth` place ranks without a deployment layout, so each is refused together with `worker_groups`, as is `tensor_parallel_size`.

| Option | Default | Meaning |
| --- | --- | --- |
| `device` | `"cuda"` | Device kind of every rank: `cuda` numbers each host's GPUs from zero (`cuda:<index>`), `cpu` places every rank of a host on its CPU, and `meta` builds the modules' shapes without storage |
| `devices` | `[]` | Each rank's CUDA device index on its host, in rank order; empty numbers each host's ranks from zero. A change of the parallel configuration that does not state it takes the order that leaves the most weights on the GPUs already holding them, and reports it |
| `worker_hosts` | `[]` | Hosts after this one the ranks spread across, in equal blocks |
| `queue_depth` | `2` | Batches in flight per rank; a deployment group states its own |

### `moe_config`

**Destination, per field:** `expert_parallel` is build config. The microbatches an expert union's steps are cut into are the runner's, per shape ([Expert parallelism](expert_parallelism.md#microbatches)).


[Expert parallelism](expert_parallelism.md) describes each exchange.

| Option | Default | Meaning |
| --- | --- | --- |
| `expert_parallel` | `false` | Shard routed experts across the deployment's expert workers, across schedulers of one rank each (`data_parallel_size` above one), or otherwise over the tensor-parallel ranks of each scheduler's worker group, each rank holding whole experts; a group split over pipeline stages or sequence members is refused with it |
| `expert_order` | The checkpoint's order | The experts' order (`[moe_config.expert_order]`): for each routed expert layer, by its module path, the logical expert IDs in the order of the physical slots that hold them, across the layer's expert ranks; a layer it does not name keeps the checkpoint's order. A change takes the `order` effect: it is prepared on the copy stream beside the batches and committed at one computation boundary, the epoch, the graphs' addresses and the requests staying ([admin API](admin.md#expert-redistribution)). An epoch starts with the order stated |
| `beside_rows` | `1024` | The rows per rank of the middle capture class of an expert union's steps, a step in which another member prefills a few prompts while this one decodes, beside the class of its decode buckets and the class of the union's whole capacity; not captured when a decode bucket reaches it or it lies within a quarter of the whole capacity |

### `cuda_graph_config`

**Destination: kernel generation.** A change of the buckets is a kernel generation (`generation`): every serving engine measures each runner's shape under the new buckets (its input layout, its region's peak, its ban masks, a speculating runner's kept rows, the kernels its buckets launch), compiles through the compile cache and loads the modules its launch tables name that the serving generation lacks, and captures every bucket of the shape in the background beside the serving graphs, in the runner's region or, when the shape's peak exceeds it, in a region of its own. Once every rank captured every bucket the engines switch to the new graphs whole at one batch boundary, with the schedulers' capacities, ceilings, step budget and graph tiers; the replaced graphs and their storage stay until the commit and serve again after a rollback. When a GPU cannot hold both sets of graphs and storage, its KV cache demotes the pages it gives up to the host tier and gives back tail segments until the update ends. Buckets that serve other phases (one with no decode size, for example) are refused at the preparation, and so is a size a deployment's bounds refuse. The buckets are no part of the layout that names the device KV regions (`EngineConfig::layout`).


| Option | Default | Meaning |
| --- | --- | --- |
| `decode_batch_sizes` | Worker buckets | Decode batch sizes captured, strictly increasing; the largest decode batch the worker admits is captured besides them |
| `prefill_token_sizes` | Worker buckets | Prefill token counts captured, strictly increasing; the batch token bound is captured besides them, for every row bucket up to the largest batch the worker admits |

### `worker_config`

**Destination, per field:** `compare_tolerance`, `standby`, `standby_storage`, `host_threads` and `host_queue_depth` are build config. `watchdog_timeout`, `compare_timeout`, `report_period` and `copy_budget` take effect at the engines' next step (`step`): every main process takes the bounds and the period at the next turn of its control loop, and every batch carries the copy budget of the step that assembled it, so every rank of a group starts the same copies with it. `join_timeout` is read only as processes start, so a change of it bounds the next start (a relaunch, a standby, another epoch) and moves no process. The media pool (`host_threads`, `host_queue_depth`) is a pool of threads of the main process, which a video epoch creates with the host phase's request capacity the scheduler admits under, so a change of it takes a new epoch.


| Option | Default | Meaning |
| --- | --- | --- |
| `watchdog_timeout` | `"150s"` | Time a job may stay in flight on a worker before the worker reports it stalled, which fails the epoch: the worker group is replaced, and an update on trial rolls back |
| `join_timeout` | `"5m"` | How long the main processes of an epoch whose ranks span several hosts wait for one another as they start: the scheduler node for every peer's registration, a peer for the scheduler node's acceptance, and every process for the others at the ranks' host-group rendezvous. A process that connected and then exits or loses its host fails the start at once; the bound covers a process that never arrives |
| `compare_timeout` | `"5m"` | Time a generation update's shadow pass waits for the running requests of every scheduler to run a step its changed functions are compared on, and for every peer main process to end its own preparation of the generation; a scheduler that hands the pass no batch for a second, or whose batches pair nothing, is compared on steps the engine forms itself ([admin](admin.md)), and an update not compared within it is abandoned |
| `compare_tolerance` | `1.6e-2` | The largest difference a generation's changed function may show against the function it replaces (the serving module's kernel at the call, else the base's) when both compute the same inputs on the shadow pass's paired forward: each written tensor's largest absolute difference over its largest absolute reference value (the relative tolerance `torch.testing.assert_close` holds BF16 results to). A call beyond it refuses the update while it prepares, and the serving generation goes on |
| `report_period` | `"1s"` | How often each main process states its metrics and each scheduler its statistics to the daemon, each report covering the period since the last |
| `copy_budget` | `"512MiB"` | The bytes, summed over a worker group's ranks, that the copies started with one batch may move together on the devices' copy streams beside its forward; a larger copy starts alone. The default bounds the copies to 2.6 ms of one GB200 GPU's 209 GB/s link to host storage, an eighth of a 20.5 ms decode step, measured with the interference measurement under `update_config.transfer_slowdown`; a host of another link bandwidth or step time states its own |
| `host_threads` | Half the CPUs the process may run on | The threads of a main process's host work: the width of its media pool and the threads a conversion of a request's condition media shares its work over. Unset, half the CPUs its affinity mask holds within its cgroup's CPU quota, at least one, the other half left to its workers', schedulers' and communicators' threads |
| `host_queue_depth` | `4` | The tasks of host work one thread of the media pool has room for: a host phase (media read, encodes, muxing) serves `host_threads` times this many requests at once |
| `standby` | `false` | Keep a parked standby beside every node's main process of the serving epoch. The standby is a second child of the same group, rank and epoch at the next launch generation, with its own CUDA contexts: it maps the epoch's weights, captures its graphs on the warmup scratch units, keeps its graph pools, scratch and communicators resident or suspended per `standby_storage`, and parks; it reports `Parked` when it is ready, and `Promoted` when the promotion took effect: an update's target is parked by the switch that starts it and responds to those reports to it, while the standby a serving epoch keeps parks while it starts and is promoted in place when its failure domain fails, without an update in flight. When the serving main process fails with a process-fatal fault, its whole failure domain — the node's main process plus every cross-node group it is in — promotes one parked child per node, every promotion issued before any response is awaited, and each node then starts a new standby at the generation after the promoted one. A member of the domain without a parked standby makes the domain relaunch instead, and a GPU that needs a reset takes its node's standby with it, so only migration to another node or replica helps. No standby exists while the epoch prepares or is on trial: a fault there rolls the update back, and the epoch is started again rather than promoted. Each standby child holds a CUDA context, graph pools and workspaces of its own, which the device storage `mem_fraction_static` leaves must hold. |
| `standby_storage` | `auto` | How a parked standby (a node's standby child, a group's standby rank group or a failure domain's standby epoch) keeps the device storage of its graph pools, operator scratch, expert all-to-all workspaces and NCCL communicators: `resident`; `suspended`, released on the device and restored at the promotion, before its graphs run (the graph storage is copied to host storage and back with its contents at unchanged addresses; the `alltoall` exchange's MNNVL workspace is unmapped and mapped again at its addresses by every rank of the epoch together; NCCL communicators are suspended and resumed, and every engine captures their collectives without NCCL graph buffer registration (the engine process states `NCCL_GRAPH_REGISTER=0` for its NCCL library itself), since a registered buffer's peers keep mapping the storage the suspension gave back; the `deepep` exchange's windows, which cannot keep their addresses, are freed, and the promotion creates them again and captures the graphs that run expert steps anew); or `auto`, resident while every device keeps beside it a tenth of its storage, the share a serving worker leaves for graphs and activations, and suspended otherwise. The ranks of an epoch, group or domain take one mode: one rank's crowded device suspends them all. A standby that lacks that share even suspended is not kept |

A worker compiles no kernel: the kernels a main process's forwards launch are compiled while it prepares, before its first serving step, through the compile cache ([`compile_config`](#compile_config)).

### `compile_config`

**Destination: build config.** Every engine process reads the table when it starts, so a change of it is an epoch (`epoch`), whose engines start with the new roots and bounds.

The compile cache a deployment's engines find and compile their kernels' modules in ([The compile cache](architecture.md#the-compile-cache)). A kernel is source in its package, and an engine names the modules its forwards launch by running each bucket's profile run on the meta backend; while it prepares, before its first serving step or an update's switch, it compiles the modules no root holds and loads every one, and a module it lacks while it serves is an error. A module is a directory named by its key, the SHA-256 of what it was compiled from (the source's files, the constants, the toolchain's identity, the GPU target and the device model), so a root serves a module only for those inputs.

| Option | Default | Meaning |
| --- | --- | --- |
| `read_only_roots` | `[]` | Roots searched in their order before the writable root and never written: a pre-populated module root shipped with a release or shared by several hosts. A host without a compile environment computes its keys against the toolchain identity the first of them records, and serves what they hold |
| `writable_root` | `$XDG_CACHE_HOME/uniserve/deployments/<name>/modules`, else `~/.cache/uniserve/deployments/<name>/modules` | The root compile jobs publish into, each module whole in one rename; it records the identity of the toolchain its modules were compiled with (`toolchain`) |
| `max_jobs` | `4` | The compile jobs this host runs at once, and the compiler processes each job runs. The jobs' slots are lock files in the user's runtime directory (`$XDG_RUNTIME_DIR/uniserve/compile-jobs`), shared by every process of the host that compiles |
| `host_reserve` | `"8GiB"` | The host memory compile jobs leave free: a job starts only once the host's available memory (`MemAvailable` of `/proc/meminfo`) less this reserve holds its toolchain's `peak_memory` |
| `peak_memory` | `{ triton = "8GiB", cute_dsl = "10GiB", cuda = "4GiB" }` | The host memory one job of each toolchain reserves before it starts: a Triton job holds a kernel's IR, its LLVM module and ptxas at once; a CuTe DSL job traces the kernel in its interpreter and runs ptxas and the host link; a CUDA job runs nvcc, cicc and ptxas over one translation unit |

An engine compiles with the compile environment of the UniServe source tree its `uniserve` executable was built from: the locked Python project `backends/compile/python`, which the engine's start creates with uv, or brings to its lock, and whose program `uniserve-compile` runs every job ([the compile environment](../backends/compile/python/README.md)). The pinned third-party sources a build fetches are kept in `pins` of the deployment's cache directory. A host whose executable has no such tree, or where uv cannot create the environment, compiles nothing: it serves the modules the roots hold, and one they lack fails the start or the update that needs it, naming the source and why the host compiles nothing.

To ship a precompiled cache root for hosts of the same GPU model without a compile environment, start the deployment once on a host with the target GPU and compile environment, distribute the resulting `writable_root` (including its `toolchain` record), and point target deployments at it via `read_only_roots`:

```toml
[package.metadata.uniserve]
model = "Qwen/Qwen3-8B"
compile_config = { read_only_roots = ["/opt/uniserve/modules"] }
```

### `profiling_config`

**Destination, per field:** `nvtx_ranges` switches every main process's host NVTX ranges at the engines' next step (`step`, via `Tuning`); `span_window` is read by the leader at each query (`step`).

The engine's host NVTX ranges and how far back the observation store reads request timeline spans ([observation and profiling](profiling.md)). What a deployment measures of its own calls, kernels and functions is its probes' (`uniserve::probe::Probe`, [probes](profiling.md#probes)), which its root package registers.

| Option | Default | Meaning |
| --- | --- | --- |
| `nvtx_ranges` | `false` | Whether every main process emits its NVTX ranges (the `uniserve.worker` domain, the scheduler's and the control thread's) for an external profiler such as Nsight Systems. Host ranges no graph captures; switched in place at the next step (`step`) |
| `span_window` | `"5m"` | How far back a read of the `span` events reaches: spans that ended longer ago are not read, whatever the processes' rings still hold. The leader reads it at each query |

### `kv_events_config`

**Destination, per field:** every field takes effect at the schedulers' next step (`step`); token models only.

Each scheduler publishes which pages its KV cache holds on which medium as KV events in SGLang's ZMQ format through the built-in `kv-events` package (`packages/protocols/kv-events`, executing over `Connection` handles), for KV-aware routers outside the deployment: Dynamo's router, `sgl-router` and Mooncake's conductor. The events state the pages of the model's first full-attention cache group that the scheduler's queue pair commits, as the scheduler learns them enter and leave the device (`GPU`), the host KV cache (`CPU_PINNED`) and Mooncake (`EXTERNAL`): `BlockStored` with the pages' `block_hashes`, the `parent_block_hash` of the first, their `token_ids`, `block_size` (the page size, `kv_cache_config.block_size`) and `medium`, `BlockRemoved` with the hashes and the medium, and `AllBlocksCleared` when a publisher starts, followed by a store of every page it tracks. A step's events are one batch, sent as three frames: the topic, the batch's sequence number (eight bytes, big-endian, from 0) and the batch in MessagePack, `[ts, events, attn_dp_rank]`, each event a map tagged by `type`, the rank being the scheduler's number. A page's block hash is SGLang's: the SHA-256 digest of the previous page's digest (none for a request's first page) and the page's tokens as little-endian 32-bit integers, its first eight bytes read as a big-endian signed integer, so a consumer that hashes the tokens itself (Dynamo, with the page size as its block size) needs no mapping of UniServe's page keys, and one that indexes SGLang's hashes (the conductor) finds them. The hashes of a request with an isolation key (a cache salt or an adapter) are namespaced by it, as SGLang namespaces an adapter's, and match no other request's. A scheduler states what its queue pair committed and what it learned of those pages since: a page committed before its publisher started, or held only by another scheduler's commit, has no event, which costs a router reuse and never a wrong page.

| Option | Default | Meaning |
| --- | --- | --- |
| `endpoint` | Unset | The `tcp://<host>:<port>` endpoint the publishers bind, `*` for every interface; the deployment's scheduler `n` binds the port plus `n`, as SGLang's data-parallel rank `n` does, the schedulers numbered across the replicas in the order the worker groups state them. Unset publishes nothing |
| `replay_endpoint` | Unset | The endpoint each publisher's replay socket binds, offset as `endpoint` is: a subscriber that sends a starting sequence number (eight bytes, big-endian) after an empty frame receives every batch the publisher still keeps from there, each as the subscriber's three frames after an empty one, then an empty topic, sequence number -1 and an empty payload. Unset, there is none |
| `topic` | `""` | The topic every batch is published under |
| `buffer_steps` | `10000` | The batches a publisher keeps for its replay socket |

### `logging_config`

**Destination: host layer, daemon.**


| Option | Default | Meaning |
| --- | --- | --- |
| `log_requests` | `false` | Log a summary line for each completed request |
| `log_stats` | `true` | Log engine statistics periodically: request throughput, scheduler occupancy, cache usage and prefix-cache hit rate, as structured fields |
| `stats_interval` | `"10s"` | Interval of the statistics log line, over which its throughput is averaged |

### `chat_config`

**Destination: host layer.**


| Option | Default | Meaning |
| --- | --- | --- |
| `template` | The checkpoint's | The chat template, read exactly as written: `{ file = "/path/chat.jinja" }` names a file of Jinja source, `{ inline = "..." }` states the source itself. Unset, the checkpoint's own template renders, read where its family's checkpoints keep it: its standalone `chat_template.jinja`, else the `chat_template` of its `tokenizer_config.json`, for Qwen3-MoE, whose releases keep it in the field and later exports in the file alone; the file alone for Qwen3.6 and Qwen3.8 Flash Next, whose checkpoints all publish it |
| `template_kwargs` | Unset | Keyword arguments bound into every chat-template render |
| `template_content_format` | `"auto"` | How message content renders: `string` or `openai`; `auto` detects it from the template, keeping each message's own shape for a template that reads both |
| `reasoning_parser` | `"auto"` | `auto` splits `reasoning` from `content`; `none` streams reasoning delimiters as content |

A chat family that takes images (Qwen3.6-35B-A3B, BF16 and NVFP4) serves `image_url` parts, URLs and `data:` URIs alike, through the vision tower its configuration declares (`vision_config`): every deployment serves a declared tower, and a checkpoint that declares one without its weights or its processor files (`preprocessor_config.json`, `video_preprocessor_config.json`) is refused at load. Each image is sized by the processor's rule (`smart_resize` to whole 32-pixel merged tokens within the processor's pixel bounds, its EXIF orientation applied) and takes as many cache tokens as merged tokens, which count against `max_model_len` and, with the prompt, against `max_num_batched_tokens`. The rank holds eight images' features at once, each slot sized for the largest image the processor admits, so a request reads at most eight images. Every other family refuses an image part with `unsupported feature image_input`.

### `video_config`

**Destination: build config.**


The [FastH3 guide](minimax_h3/minimax_h3.md#startup-and-capacity) explains how these options size startup and capacity.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_seconds` | The model family's longest output (15 for MiniMax-H3) | Longest admitted output, in seconds: a positive number, which the served model also holds to its own bounds when its request processor binds (4 to 15 for MiniMax-H3) |
| `sizes` | The model family's sizes (`["1344x768", "768x1344"]` for MiniMax-H3) | Output sizes startup prepares and requests may name, each `WxH` in pixels, the first the size of a request that names none; the served model refuses at startup a size its checkpoint does not generate |
| `text_capacities` | `1024`, then steps of 2048, below `max_model_len` | Prompt capacities startup captures, strictly increasing and none above `max_model_len`; `max_model_len` itself completes them as the largest, so every admitted prompt runs in the smallest capacity that holds it |
| `max_condition_rows` | Largest condition set | Denoiser rows one request's conditions may take |
| `latent_page_bytes` | `1048576` (one MiB) | Bytes of one page of a denoising rank's host latent region, where a preempted request's trajectory is saved; a whole number of float32 samples. A saved trajectory takes whole pages |

### `media_config`

**Destination: host layer.**


Condition media of video requests.

| Option | Default | Meaning |
| --- | --- | --- |
| `directory` | Unset | Directory `file://` media resolves under, stated by its canonical path (an absolute path through no symbolic link), which `file://` URLs name it by; `file://` is refused when unset |
| `allow_remote` | `true` | Fetch `http(s)://` media |
| `allow_private` | `false` | Allow `http(s)` URLs resolving to an address outside IANA's global unicast space or in a block of its special-purpose registries: loopback, private, shared, link-local (cloud metadata services), unique-local, documentation and the rest; IPv6 forms that carry an IPv4 address are judged by it |
| `timeout` | `"60s"` | Time to fetch one `http(s)` medium, redirects and body included |
| `connect_timeout` | `"10s"` | Time to establish one connection |
| `max_redirects` | `3` | Redirects one fetch follows; each hop is checked again, and none may go from `https` to `http` |
| `max_concurrent_fetches` | `64` | `http(s)` downloads in progress at once; further fetches wait |
| `max_bytes` | `"256MiB"` | Largest medium, fetched, read or `data:` |
| `max_request_bytes` | `"256MiB"` | Media one request may carry in total; a video model's request body limit follows it |
| `probe_timeout` | `"30s"` | Time a demuxer may take to read one audio or video medium's streams |
| `max_concurrent_probes` | The daemon's available parallelism | Media probed at once across requests |

Reference videos are decoded through the FFmpeg libraries the `uniserve` executable links, with no external program.

## Replicas

A deployment's replicas are its schedulers, `data_parallel_size` of them, each with its own KV cache and worker groups; a replica's id is its scheduler's index, `0` up to `data_parallel_size` less one in the order of the worker groups, and the observations label its rows `replica` by the same id. Every replica is built to serve both phases: both phases' graph buckets, chunk and workspace sizes and its whole KV capacity. Which replica computes a request's prompt and which generates its tokens is the deployment's schedule's decision on the leader's request path ([Schedule](#schedule)): the leader calls `pick` once for a new request, waiting, over the serving schedulers as groups, and once more with it running on the group it first appeared in, with one token generated and one pending; a continuation (a handoff's or another migration's, which carries the tokens it generated) is asked once and computed where it is admitted. What the leader responds to the schedule from there: a group's running requests are the scheduler's requests in flight, each with nothing pending; its free positions are the device pages its scheduler last reported free; `group.hit(request)` is the leading pages of the request's prompt the leader routed to that scheduler before, a prefix record kept per scheduler of the most recent 65,536 pages, as SGLang's cache-aware router keeps one per worker, which may lag the device cache and costs only reuse when it does. The built-in schedule thus sends a request to the replica with the fewest requests in flight, equally loaded replicas in turn, and generates it there; `disaggregation` computes prompts on the first replicas and generates tokens on the others. A value outside the interface, a trap or exhausted fuel is the schedule's fault there too: the leader logs it, routes the request to the replica with the fewest requests in flight, and loads the module again for the next request.

```rust
// The deployment's main: prompts on the first replicas, tokens on the others.
fn main() {
    disaggregation::register();
}
```

A route that names two replicas is a handoff:

1. The prefill replica computes the prompt and samples the first token, which the client receives; its buffer pool then lends the request's pages (`Lend`, stamped by its workers) for at most `kv_cache_config.lease`, and the request leaves it as migratable with the lend.
2. The decode replica's engine asks its host's Storage Server how the pages arrive, which the KV policy's handoff hook decides (`uniserve::kv::KvPolicy`) from the pages and the tail, the leading pages the decode replica's tiers already hold, whether the lend lies on this host, and the transports: a directed push, the lender's host writing the pages into the decode replica's (a WRITE); a direct read, the decode replica's host reading them (a READ, or a device copy on one host); or a pull by key, the decode replica reading the full pages from a tier that holds them as any admission reads a prefix and computing the tail. A push or a read between two hosts names its transport, one of `storage_config.handoff_transports`: NIXL or Mooncake Transfer Engine. Without a hook, or for an output the handoff cannot take, the pages are pushed over the first of `handoff_transports`.
3. A push or a read imports every page of the lend into blocks of the decode replica's own (`Import`), resharded when the two replicas split the KV heads differently: each page moves as one copy per head range, from the source rank that holds those heads into the destination rank that holds them (`backends/storage-server/src/server/sessions/handoff.rs`); the two replicas keep the same page size. The request continues from the lend's tokens. A model that keeps a recurrent state (Qwen3.6-35B-A3B's gated delta networks) hands its state off as it does its pages: the handoff hook is shown no page on a tier a pull reads, so the path is a push or a read. The prefill replica computes such a prompt up to its last page boundary, whose checkpoint the prefix cache keeps, and its tail in a chunk of its own, which keeps the state at the prompt's end in the checkpoint of the page that holds it; the import brings that checkpoint, copied unit by unit from each rank of the prefill replica into the rank of the same part of the decode replica (the two replicas split the state alike), and the request continues from the lend's tokens, computing none of the prompt again. A checkpoint inside a page is the request's own and is never published. An import that fails computes the prompt again. The import's end returns the lend, which releases the prefill replica's pages.

## Deployment layout

The `worker_groups` option is the deployment layout: it places worker groups on devices and hosts and names the blocks each runs. It is part of the configuration tree, one `[[worker_groups]]` table per group and one `[worker_groups.blocks.<name>]` table per block of the group; the deployment crates of `configs/minimax_h3` state a layout each beside the model they serve, as `configs/minimax_h3/fasth3-ulysses4x2/Cargo.toml` does under `[package.metadata.uniserve]`. A change states the layout it moves to in its own package.

```toml
# FastH3 on eight GPUs of one host: two Ulysses4 denoiser copies, each with
# its own TP4 text encoder.

[[worker_groups]]
id = "text"
copies = 2
ranks = ["cuda:0-7"]
queue_depth = 6
mem_fraction_static = 0.26

[worker_groups.blocks.text_encoder]
tensor_parallel_size = 4

[[worker_groups]]
id = "flow"
copies = 2
ranks = ["cuda:0-7"]
queue_depth = 6
mem_fraction_static = 0.73

[worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 4, projection = "exchange" }

[worker_groups.blocks.video_decoder]
distribution = "temporal_units"

[worker_groups.blocks.audio_decoder]
distribution = "temporal_units"

[worker_groups.blocks.latent_encoder]
distribution = "temporal_units"

# The host media blocks, on each replica's CUDA ranks.
[worker_groups.blocks.video_codec]
distribution = "temporal_units"

[worker_groups.blocks.muxer]
ranks = [0]

[worker_groups.blocks.media_reader]
ranks = [0]
```

The host media blocks, the H.264 encoders (`video_codec`), the muxer and the media reader, run on the host inside the main process of the ranks they are placed on, and a main process serves CUDA devices only, so a deployment places them on CUDA ranks: a rank on `cpu` is refused when the node is launched.

A `[[worker_groups]]` table takes:

| Key | Default | Meaning |
| --- | --- | --- |
| `id` | Required | Group name; copy `i` of a copied group is `<id>-<i>` |
| `role` | `model` | `model` for a group serving the model's blocks; `experts` for dedicated expert ranks, which take no blocks |
| `copies` | `1` | Copies of the group, each over the next equal block of `ranks`. The copies' blocks are copies of the same blocks under one scheduler, which binds each request to one copy |
| `ranks` | Required | The group's ranks, every copy's together, in rank order |
| `queue_depth` | Required | Batches in flight per rank. A rank that keeps video requests running takes three positions per request, so such a group holds up to `queue_depth / 3` requests at once; a group serving several replicas, such as a shared text encoder, needs positions for all of them |
| `mem_fraction_static` | Top-level `mem_fraction_static` | Each rank's share of its GPU's storage for this group, which bounds what the rank divides. The deployment's quota of a GPU is limited to the shares of the ranks placed there: each rank of a group that states its own adds it, the ranks of groups that state none hold the top-level fraction together, and the sum is at most the whole GPU |

A `ranks` entry is `[HOST/]DEVICE`. `DEVICE` is one device (`cuda:0`, `cpu`), an inclusive index range (`cuda:0-3`) or a device repeated for CPU workers (`cpu*4`). Without `HOST` the ranks run on the leader's host, the first of `hosts`; `gb200-b/cuda:0-3` places four ranks on the node of `hosts` whose host name is `gb200-b` ([Nodes](#nodes)).

A block table takes:

| Key | Default | Meaning |
| --- | --- | --- |
| `ranks` | Every rank of the replica | Indices into one replica's ranks; their order assigns each rank its position in the parallel degrees or the unit schedule. A denoiser block's positions run over the Ulysses degree fastest, then the tensor degree, then the all-gather degree, and the pipeline degree slowest: in a block of `tensor_parallel_size = 2` and Ulysses degree 2, positions 0 and 1 are one Ulysses group and positions 0 and 2 one tensor group |
| `tensor_parallel_size`, `pipeline_parallel_size` | `1` | Model-parallel degrees |
| `sequence_parallel` | `{ kind = "local" }` | `{ kind = "ulysses", ulysses_degree = N }` with optional `projection` and `projection_rows`, `{ kind = "allgather", allgather_degree = N }`, or `{ kind = "hybrid", ulysses_degree = N, allgather_degree = M }` |
| `distribution` | Unset | `temporal_units` runs its own copy of the block on every rank and deals independent media units among them. Each block admits the forms its owner declares, which startup checks: the model family's for a part of its pipeline (MiniMax-H3's video decoder deals one unit per rank, its text encoder and denoisers take none), the engine's for the host blocks `media_reader` and `muxer` (one rank, no distribution) and `video_codec` (one unit per rank) |
| `units_per_rank` | `1` | Consecutive units each rank takes under `distribution` |
| `weights` | `device` | `host` keeps the dense projection weights of the block's repeated layer stack in page-locked host storage and serves it without CUDA graphs |

Without a distribution, a block's ranks number the product of its degrees. `configs/` holds the published deployments, and the [FastH3 guide](minimax_h3/minimax_h3.md#deployments) lists the FastH3 files.

A text model's `model` block splits the model along one axis. `tensor_parallel_size` splits every layer's heads and projections. `pipeline_parallel_size` gives each rank, in the block's rank order, an equal contiguous share of the decoder layers, each share holding as many attention layers as the others, and every rank keeps the embedding, the head, the drafter and the vision tower whole; the stages of a step run one after another, the last stage's final rows reaching every stage, and a group's stages lie on one host. A `ulysses` sequence split gives each rank a share of every batch's rows and of the attention and key/value heads, which its degree must divide, under either projection; it serves neither a model whose layers keep a recurrent state nor speculative decoding, and `projection_rows` is refused. A block with two degrees above one, the `allgather` and `hybrid` kinds, and serving groups of one deployment that split the model differently are refused at startup.
