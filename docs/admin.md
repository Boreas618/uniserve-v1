# Admin API and nodes

A deployment changes one way: `hlse serve <address>` run again while the package's name serves, which submits the next package ([Packages](#packages)). It is read through the admin API, which the leader daemon serves on a Unix socket of its own, apart from the client API ([Listeners](#listeners)); access is the socket's file permissions, its owner alone. Every operation on a serving deployment is an option of its package ([Operations](#operations)), and everything the deployment executes, owns and did is a row of its observation store, read with SQL through `/admin/query` ([Observation](#observation), [Status](#status)). A deployment of several nodes is changed and read at its leader ([Nodes](#nodes)).

## Endpoints

| Endpoint | What it does | Response |
| --- | --- | --- |
| `GET /admin/query?q=SQL` | Runs one read-only statement (`SELECT`, `SHOW TABLES`, `SHOW COLUMNS FROM <table>`) over the tables `stats` and `events` ([Observation](#observation)) | `200` with a JSON array of row objects; `400` (`sql_error`, `invalid_query`) for a statement that does not parse, names another table or is not read-only; `500` (`snapshot_error`) when the store could not be read; `507` (`result_too_large`) for a result that does not fit in the memory of the query handler's instance, which a narrower `WHERE`, a `LIMIT` or fewer columns avoids (an `ORDER BY ... LIMIT n` holds only `n` rows however many it ranks) |
| `POST /admin/query` | The same, for a long statement: `q` in the URL, a form-encoded body field `q`, a JSON body `{"q": "..."}`, or the statement as the raw body | As `GET`; another method is answered `405` |
| `GET` or `POST /admin/query` with `Accept: text/event-stream` | Follows `events` with a statement that reads `events` alone | A server-sent event stream ([Observation](#observation)) |

An error's body is `{"error": {"code": "...", "message": "..."}}`. `/admin` paths resolve only on the admin socket (the client listener answers them `404`); the admin socket also answers the client API's routes, `/v1/*` under `server_config.api_key`.

`/admin/query` is served by the built-in query package (`packages/protocols/sql-query`) in a serving engine. While no engine of the deployment serves (as it comes up, while a lost engine is replaced, after a rollback could not start the previous epoch again and kept no target serving, and as it comes down; an epoch update hands its replicas from one epoch's engines to the next with no such interval) the daemon answers every request of the admin socket itself, at once: `503 Service Unavailable` with `Retry-After: 1` and an error naming the reason, then closes the connection. A client asks again after the `Retry-After` delay. When a replica is closed, so that no engine serves it until the deployment's next package (as when no healthy free GPU can take it off a GPU that requires a reset), the error's message also states each closed replica and the reason it closed, for example `replica 0 is closed: cannot fail over replica: GPU 0 on rank-3 (GPU reset required); …`, so the reason the deployment stopped is read from the admin API while nothing serves it.

## Packages

A deployment is a package ([`docs/configuration.md`](configuration.md)), and every change of it is the next package, applied whole: edit the package and run `hlse serve` on it again. The command finds the daemon serving the package's name on this node through `$XDG_RUNTIME_DIR/hlse/deployments/<name>/daemon.sock` (mode `0600`) and submits the package's address and its own executable. The leader compares the package with the current revision option by option through each option's declared effect, writes it as the next revision, executes it, and makes it current once the deployment converged ([Revisions](configuration.md#revisions)). A start is the same apply from nothing.

The command prints the update's phases and the revision's record, and exits `0` once the change converged, `1` when it was refused, abandoned or rolled back:

```console
$ hlse serve ./qwen3
hlse: updating qwen3 to ./qwen3 (9a03be71c2d4)
hlse: preparing
hlse: switching
hlse: trial
hlse: committed
hlse: revision 12 converged (effect generation, 74.2 s)
hlse:   package <before> -> <after> (generation)
```

- **On trial while the command runs.** An epoch or generation update commits once `update_config.trial` (30 s by default) elapsed with no fault or threshold breach, and rolls back when the command ends first (`SIGINT`, or its process ending in any way). `step`, `order` and `program` changes converge at once.
- **No-ops and refusals.** A package equal to the current revision's, run by the same executable, changes nothing. A package of another name, or one a start would refuse, is refused and writes no revision.
- **One change at a time.** A change submitted while a committed update still releases what it kept waits for it; one submitted while an uncommitted update is in flight is refused as in progress, unless it steers that update ([Steering an update](#steering-an-update)).
- **The executable is part of the comparison.** A command whose `hlse` executable (by digest) or sysroot is not the daemon's makes the daemon execute a dual-process `Switchover` to the command's executable first ([Dual-process daemon switchover](#dual-process-daemon-switchover)); within the same update the engines then switch to the new build at a new epoch. The revision records the effect `daemon` (`converged (effect daemon, …)`), and each option line its own option's effect.
- **Precompiled kernels.** Starting a package once on a host with the target GPU model and compile environment fills `builder_config.writable_root` with every kernel module the start loads; naming that directory in `builder_config.read_only_roots` lets hosts of the same GPU model without a compile environment serve from it ([`builder_config`](configuration.md#builder_config)).

Submitters are `start` (the first package), `operator` and the deployment's controllers (by name); the last change wins. To undo a change that converged, run the command on the package of the revision before it. Every change's result is its `revision` event:

```sql
SELECT time, labels['submitter'] AS submitter, fields['revision'] AS revision, fields['result'] AS result, fields['reason'] AS reason
FROM events WHERE kind = 'revision' ORDER BY time DESC LIMIT 20
```

## Operations

Each operation is an option of the package, applied as every change is ([Packages](#packages)); the command ends once it took effect.

| Operation | Option | Effect | What a change does |
| --- | --- | --- | --- |
| Hold new requests, and serve them again | `paused` (`false`) | `step` | While `true`, new requests wait in the daemon (`hlse_requests_held`); requests in flight go on |
| Sleep, and wake | `asleep` (`false`) | `step` | While `true`, the engines give back their KV cache and CUDA graph storage and keep their weights, and new requests wait. Once `false` again the storage is restored, token requests that were in flight are recomputed and video requests continue from their stored denoising step ([The KV cache's storage and the weights](#the-kv-caches-storage-and-the-weights)) |
| Flush the prefix cache | `flush` (a count, `0`) | `step` | Each change of the number revokes every cached prefix page at the engines' next step boundary; requests in flight keep the pages they hold |
| Load and unload LoRA adapters | `[adapters]` | `step` | Added entries load into free slots, removed ones unload, from the next request on ([LoRA adapters](#lora-adapters)) |
| Redistribute the routed experts | `[moe_config.expert_order]` | `order` | The new order is prepared beside the batches and committed at one computation boundary ([Expert redistribution](#expert-redistribution)) |
| Rename the served model | `served_model_name` | `step` | From the next request on the API serves under the new name and refuses the former one |
| Serve other weights or another model | `model`, `model_dir`, `dtype`, `load_format` | `epoch` | New engines load the other checkpoint beside the serving ones and serve on trial ([Updates](#updates)). Files that process requests otherwise (another tokenizer, chat template, generation defaults) get a request processor of their own, and the serving epoch runs every request it holds to its end, none migrating |
| Draft with another drafter | `speculative_config.model`, `speculative_config.model_dir` | `generation` | The serving engines load the drafter's weights beside the serving ones, capture its graphs in the background and switch on trial |
| Switch over the daemon to a successor | `admin_config`, `logging_config`, `media_config`, a storage setting the storage server takes only at its start | `daemon` | The daemon executes a dual-process `Switchover` (`Checkpoint`/`Restore`) to a started successor process without closing a connection ([Dual-process daemon switchover](#dual-process-daemon-switchover)) |
| Bring the deployment down | — | — | `SIGTERM` or `SIGINT` to its `hlse serve` process ([Nodes](#nodes)) |

A change of several operations takes them together: an engine that wakes does so before anything else of the change reaches it, and one that falls asleep does so last. A step option a replica does not take (an adapter that does not load, an order that is no permutation) fails the change and records the revision `rolled_back`. For example, to hold new requests:

```bash
# in [package.metadata.hlse] of qwen3/Cargo.toml: paused = true
hlse serve ./qwen3
```

## Observation

The observation store lives in the leader daemon (`backends/daemon/src/observation/`); statements run in the built-in `sql-query` package. It has two tables:

| Table | A row | Columns |
| --- | --- | --- |
| `stats` | The value of one metric series in one time bucket | `time` (the bucket's start), `name`, `labels`, `value`, `histogram`, `revision` |
| `events` | One thing that happened | `time`, `kind`, `labels`, `fields`, `revision` |

- **Columns.** `time` is a UTC timestamp in nanoseconds (`CAST(time AS BIGINT)` gives nanoseconds since the Unix epoch; `now()` is the daemon's clock). `labels` and `fields` are maps of strings: `labels['replica']` reads an entry, `NULL` when absent; a non-string field is its JSON text. `revision` is the configuration revision the row was measured under.
- **Values.** A `stats` value is a counter's increase within the bucket, a gauge's latest reading, or a histogram's mean observation with its distribution (`count`, `sum`, `min`, `max`, `buckets`) in `histogram`. The sum of a counter's values is its total since the oldest bucket kept.
- **Retention.** One-second buckets for an hour, one-minute buckets for seven days, then a summary per series and revision, read as one timeline without overlap. `events` keeps the last hour.
- **Names.** Prometheus conventions: the `hlse_` prefix, seconds and bytes, counters ending in `_total` (written in `backends/daemon/src/observation/record.rs`; state gauges in [Status](#status)). A condition on `name` or `kind` reads only those rows, which matters for a routed-expert deployment, whose `hlse_expert_tokens_total` writes up to one row per expert per layer per second.
- **Other readers.** `/metrics` on the client listener exports every series that stands now in the Prometheus text format. `hlse stats <address> [NAME]... [--last SECONDS] [--every SECONDS]` prints series of the deployment the package names.

| `kind` | One row | `labels` | `fields` |
| --- | --- | --- | --- |
| `request` | A request that ended | `replica`, `scheduler` | `request` (its trace id), `arrival` (seconds since the Unix epoch), `finish_reason` (`stop`, `length`, `repetition`, `cache_capacity`, `abort`, `error`), `latency`, and with usage `prompt_tokens`, `cached_tokens`, `output_tokens`, `queue`, `ttft`, `tpot` (seconds) |
| `revision` | How a revision's change ended | `submitter` | The revision's record: `revision`, `time`, `submitter`, `changes`, `effect`, `result` (`converged`, `rolled_back`, `abandoned`; `refused` for a controller's refused proposal), `reason`, `seconds` |
| `process` | A state an engine process entered | `host`, `group`, `rank` | `generation` (its launch generation), `pid`, `epoch`, `state` (`starting`, `serving`, `parked`, `stopped`, `failed`), `reason` |
| `span` | A host stage a request or batch passed through | `process` (`daemon`, `handler`, `scheduler`, `worker`, `storage`), `replica`, `host`, `scheduler`, `group`, `rank` | `start`, `end` (nanoseconds since the Unix epoch), `request`, `batch`, `question` or `submission`, `stage`, `bytes` |
| `log` | A transition of the deployment's state | `source` ([Status](#status)) | `message`, and what its source states |

**Request timelines.** Every request is traced: its stages in the daemon, its engine's handler and scheduler, its workers and the Storage Server are `span` events, held in lock-free per-thread `service::span` rings (`sdk/service/src/span.rs`) in the recording processes until a statement whose `kind` condition admits `span` reads them. Only spans that ended within `profiling_config.span_window` (5 minutes by default) are read. A `request` event's `request` field is the trace id its spans name; a span naming both a request and a batch is the request's membership in that batch. `hlse-profile timeline --admin unix:<socket> [--request ID | --batch ID | --from NS --to NS | --last SECONDS] -o trace.json` (`tools/profile`) writes the selected spans as one Trace Event Format file for the Perfetto UI.

**Contention and slow-driver warnings.** Latency and stall diagnosis builds directly on the existing channels (`service::span` rings feeding `events`, `stats` / `hlse stats`, and `/metrics` Prometheus histograms written through `engine::profiling::stats`, alongside CUPTI blocking and stream-activity counters when `profiling_config.counters = true`) without introducing parallel ring buffers or wrapper mutex types:

- **Host lock contention (`service::lock`):** Mutex acquisition passes through `service::lock` (`sdk/service/src/lib.rs`), keeping the uncontended `try_lock()` path free of clock reads and atomic writes and timing only contended acquisitions to emit rate-limited `tracing::warn!` messages carrying the `#[track_caller]` call site when wait time exceeds threshold.
- **Slow CUDA FFI and `driver_gate` waits (`platform::set_slow_op_sink`):** Engine and Storage Server processes connect slow CUDA driver FFI calls (`cuMemCreate`, `cuMemMap`, `cuMemRelease`, `cuMemHostRegister_v2`, `cuGraphInstantiateWithFlags`, `cuLibraryLoadData`, `cuMulticast*`) and `driver_gate` contention (with holder `tag@file:line` attribution) through the process-wide `platform::set_slow_op_sink` callback directly into rate-limited `tracing::warn!` logs (no-op and zero-allocation below threshold).

**Event streams.** With `Accept: text/event-stream`, each message is the statement's rows over the events appended since the previous message, as a JSON array (`data:`), with the identity of the last of those events (`id:`); a batch of no rows sends nothing, and spans are never streamed. The stream starts from the oldest event kept, or after the event a reconnecting client names in `Last-Event-ID`, and lasts until the client closes it. A statement that fails ends it with an `error` event. A daemon switchover ends the stream and starts a new store whose identities start over.

```bash
q() { curl -s --unix-socket "$admin" -G http://admin/admin/query --data-urlencode "q=$1"; }
# requests that ended, by finish reason, since the oldest bucket kept
q "SELECT labels['finish_reason'] AS finish_reason, sum(value) AS requests FROM stats
   WHERE name = 'hlse_requests_total' GROUP BY 1 ORDER BY 1"
# mean time to first token of the requests that ended under revision 42
q "SELECT avg(CAST(fields['ttft'] AS DOUBLE)) AS ttft FROM events WHERE kind = 'request' AND revision = 42"
# every new update phase, as it is appended
curl -N --unix-socket "$admin" -H 'Accept: text/event-stream' -G http://admin/admin/query \
  --data-urlencode "q=SELECT time, labels['update'] AS update, fields['phase'] AS phase FROM events
  WHERE kind = 'log' AND labels['source'] = 'update'"
```

## Status

What a deployment is doing is rows of its store (`backends/daemon/src/node/status.rs`). Each transition is a `log` event whose `source` label names what changed, with a human `message`:

| `labels['source']` | Other labels | Fields |
| --- | --- | --- |
| `node` | — | `state` (`starting`, `serving`, `stopping`, `idle`), `deployment`, `error` |
| `engine` | `replica` | `from`, `to` (`starting`, `parked`, `serving`, `draining`, `stopped`, `failed`, `holding` while an engine is replaced, `closed` once none will serve), `reason` |
| `update` | `update` (the revision that started it) | The update's report as it entered a phase: `phase` (`preparing`, `switching`, `trial`, `committed`, `rolled_back`, `abandoned`), `change` (`generation`, `program`, `epoch`, `recovery`), `epoch`, `generation`, `rollback`, `switch_ms`, `trial_s`, `failure` (`kind`, `reason`), `uncompared`, `unserved`, `on_target`, `epoch_form`, `trial` (requests ended and failed on trial, each replica's rates against its baseline) |

What stands now is a gauge the leader samples every second; a series that ended is absent from the latest bucket and from `/metrics`:

| Gauge | Labels | Value |
| --- | --- | --- |
| `hlse_requests_held` | — | New requests held: while `paused`, while `asleep`, or while no engine is ready |
| `hlse_requests_in_flight` | `replica` | Requests the replica's engine has in flight |
| `hlse_replica_state` | `replica`, `state` | `1` for the state the replica's engine is in |
| `hlse_replica_epoch`, `hlse_replica_revision` | `replica` | The epoch and revision the replica serves |
| `hlse_replica_generation` | `replica` | The serving engine's launch generation |
| `hlse_replica_standby_generation` | `replica`, `member` | Each parked standby member's launch generation |
| `hlse_epoch_state` | `epoch`, `state` | `1` for each recorded epoch's state (`preparing`, `serving`, `trial`, `released`) |
| `hlse_gpu_total_bytes`, `hlse_gpu_quota_bytes` | `host`, `gpu`, `deployment` | The GPU's total storage and the deployment's quota limit on it |
| `hlse_gpu_reserved_bytes` | `host`, `gpu`, `deployment`, `item`, `scope`, `epochs` | Bytes the quota reserves for one item (weights, a KV cache segment, a process, staging) |
| `hlse_host_available_bytes`, `hlse_host_reserve_bytes`, `hlse_host_unallocated_bytes` | `host` | Host storage available, the reserve kept, and what no deployment holds |

An engine's own gauge series (such as `hlse_kv_cache_used_pages`, `hlse_scheduler_running_requests`, `hlse_scheduler_waiting_requests`) leave `/metrics` once that engine ended or was replaced, while monotonic counters stay cumulative across live replica and topology changes and leave `/metrics` once the deployment's last engine stops; the store keeps their history.

```sql
-- each replica's engine now
SELECT labels['replica'] AS replica, labels['state'] AS state FROM stats
WHERE name = 'hlse_replica_state' AND time = (SELECT max(time) FROM stats WHERE name = 'hlse_replica_state');

-- the phases of update 42
SELECT time, fields['phase'] AS phase, fields['failure'] AS failure FROM events
WHERE kind = 'log' AND labels['source'] = 'update' AND labels['update'] = '42' ORDER BY time;
```

## Checking the device interface

The engines' device operations (the uses each batch issues over device ranges, the points recorded on streams and their observations, waits, each rank's reports of ended batches, leases of graph regions, maps and unmaps of the graph pool and its segments, and device-table writes) follow a set of rules that the device model `hlse_core::device::DeviceModel` states and Verus proves its implementation of ([`tools/verification/device`](../tools/verification/device/README.md)). A deployment can check every operation of its serving engines against that model while it serves, and an operator can gate a change on the result.

**Turning it on.** Set `device_check = true` in the package's `worker_config` table and run `hlse serve <package>` ([`worker_config`](configuration.md#worker_config)). The option takes the `epoch` effect: the update starts new engines, and each engine process runs the device ledger (`platform::ledger::DeviceLedger`) from its first device operation on, so no operation of the epoch goes unchecked. The ledger only reports: an operation the model refuses is counted and its first sixteen are kept with their fields, and the process goes on serving. Turning the option off takes another epoch update, after which the engines run no checker.

**What it records.** Each engine's main process reports every `report_period`, per checker, the operations it checked and refused since the process started, the epoch's record; the leader writes it as gauges, labelled `replica`, `epoch` (the epoch the engine serves, which tells an update's target from the engines it replaces) and `checker`, in every report, so the newest reading stands at the record's totals however long ago the epoch started, and after a daemon switchover into another image (whose store starts empty) the engine's next report writes it again. Each kept refusal is an event:

| Row | Labels | Value or fields |
| --- | --- | --- |
| `hlse_conformance_inputs` | `replica`, `epoch`, `checker` | Device operations the checker took since the engine process started |
| `hlse_conformance_refusals` | `replica`, `epoch`, `checker` | Operations it refused since the engine process started (`0` while none) |
| `log` event, `source` `conformance` | `replica`, `epoch`, `checker` | `operation`, `rule`, `input` (the refused operation's fields), `message` |

Two checkers report in these rows. `device_model` is the device ledger, which runs only in an epoch with `device_check = true`. `permission_map` is the region permission map (`hlse_core::regions::PermissionMap`, proved with Verus beside the device model), which every engine process runs always: each map, unmap and in-place remap of a directly addressed region (a graph-pool block, a weight's mapping, an allocation of the process) asks it first, and an operation it refuses is not made, so the region stays mapped and its memory leaks rather than being released early. A refusal of either checker fails the gate.

**The gate.** Once the update converged, the gate command reads these rows through the admin socket and judges the epoch every replica serves now:

```bash
hlse serve ./qwen3 --ready-fd 3 3>ready.jsonl
admin=$(jq -r 'select(.state == "serving") | .endpoints.admin | ltrimstr("unix:")' ready.jsonl)
hlse live-gate --admin "$admin" --revision 12
```

`--revision` is the revision the update wrote ([Packages](#packages)): a replica that still serves an earlier one makes the verdict inconclusive. `--checker NAME` (repeatable, default `device_model` and `permission_map`) names the checkers every serving replica must have reported; any other checker a replica reported is judged as well. The command prints the rules it checked, then one line per serving replica and checker with the operations checked and refused, and exits with one of three statuses:

| Status | Verdict | Meaning |
| --- | --- | --- |
| `0` | `ok` | Every required checker reported operations for every serving replica, and none was refused |
| `1` | `FAIL` | A checker refused at least one operation of a serving epoch; the first refusals are printed |
| `2` | `INCONCLUSIVE` | A required checker reported nothing for a serving replica (the option is off for the epoch, or its engines have not reported yet), a replica serves a revision before `--revision`, or the store could not be read |

The rules, each enforced by the model's refusal rules named in parentheses:

| Rule | Statement |
| --- | --- |
| completion | A rank reports batches ended only once every use of them was observed (`Completion`) |
| order | A use of a range that a use on another stream touches, one of the two writing, is issued only once that use ended, a wait of the issuing stream covers it, or its rank reported its batch ended (`Order`, `Wait`) |
| lease | A use of a directly addressed range holds a live lease of the range's mapping; a lease returns only once every use that held it ended; an owner grants and releases only a range it holds mapped, and unmaps it only once given up with no live lease (`Lease`, `Return`, `Owner`, `Leased`) |
| truth | Nothing but an observed point ends a use, and a point is observed only once the device passed it; a lost stream passes nothing (`Passed`, `Lost`) |
| address | A range is mapped again only once it was unmapped (`Address`) |
| contents | A use reads a range only after a write that fills every byte of it was issued since the range was mapped or placed for a new holder (`Unwritten`, `Access`, `Page`); read-only aliases accept reads directly without a prior write on that alias |
| tables | A device-table entry names only a held arena unit; a unit is given back or grown only once no entry names it and every table-reading step issued while one did ended (`Unit`, `Table`, `Stamp`) |
| read-only | A directly addressed range inside a read-only region is read only and never written through the platform device interface (`ReadOnly`) |
| guard | A guard page virtual address range is never mapped, leased, read, or written (`Guard`) |
| region | A region is mapped only over addresses no held region covers; it is unmapped only once its owner retired it and no lease of it is held; its backing or access permission is replaced in place or given back only while every use its device was given was observed (`Empty`, `Overlap`, `State`, `Device`) |

An operation that names a stream, rank, range, point or lease the ledger does not hold (`Unknown`), a batch out of a rank's order (`Batch`) or a count past what the model counts (`Capacity`) is refused as not well formed. Kernel-internal out-of-bounds writes do not pass through the platform layer's device operations and therefore are not intercepted by the software checker; they remain intercepted by the hardware read-only VMM mappings and unmapped guard pages (`CUDA_ERROR_ILLEGAL_ADDRESS`).

**Reading a failure.** Each printed refusal names the replica and epoch, the operation (`issue`, `record`, `wait`, `pass`, `observe`, `report`, `grant`, `return`, `map`, `release`, `unmap`, `place`, `entry`, `giveback`, `grow`; `stream`, `rank`, `range` or `unit` for a new identity past the model's count), the model rule it broke with the interface rule that rule enforces, and the operation's fields in the memory trace's terms: `s` the stream, `rank` and `batch`, `range` as `addr:` a mapped address or `page:` a KV page, `w` a write, `fill` a write of every byte, `move` a page move, `lease` and `tables`. For example, `unmap refused by Leased` with `unmap range=addr:0x60000000` is a range unmapped while a runner's graphs still held a lease of it. The refusal points at the owner of the operation; the ledger refuses the operation and keeps its state, so the refusals after the first can follow from it. The events are kept for an hour; the epoch's record stands while its engines serve. To see the operations that led to a refusal, run the same workload in a process started with `HLSE_MEMORY_TRACE` and replay its trace with `device-verify check` and `trace.py` ([The memory trace and its check](../tools/verification/device/README.md#the-memory-trace-and-its-check)).

```sql
-- the refusals of epoch 7, oldest first
SELECT time, labels['replica'] AS replica, fields['operation'] AS operation, fields['rule'] AS rule, fields['input'] AS input
FROM events WHERE kind = 'log' AND labels['source'] = 'conformance' AND labels['epoch'] = '7' ORDER BY time
```

## Updates

An update moves a deployment to another package while it serves, as a trial that commits by itself or rolls back. The daemon compares the applied package with what the serving epoch runs, and the change takes the heaviest effect among the options it changes ([`docs/configuration.md`](configuration.md)):

- **`step`**: nothing an engine executes changed; step options and [operations](#operations) take effect at the next step.
- **`order`**: the experts' order changes at one computation boundary ([Expert redistribution](#expert-redistribution)).
- **`daemon`**: the daemon's own options, a storage setting taken only at `StorageServer`'s start, another `hlse` executable or sysroot, or `hosts` growing from one node or naming another leader ([Dual-process daemon switchover](#dual-process-daemon-switchover)).
- **`program`**: only host code changed in the deployment's or the built-in packages' modules (a `Schedule`, `Handler`, `Processor`, `Controller`, `KvConnector`, `Allocator` or `Probe`), with every device-side slice and kernel source unchanged. Every replica installs the new modules and every scheduler swaps at its next step boundary; nothing is loaded, captured or compared. A replica that refuses, is lost or does not answer within 600 s rolls the update back; one whose device slices differ continues it as a generation.
- **`generation`**: a kernel source or a module changed otherwise, or a graph option (`cuda_graph_config`, `max_logprobs`, `speculative_config.num_draft_tokens`, the drafter), and the model of the new modules reads only the weights the serving epoch holds. The serving engines compile and load the new modules off the control loop ([The kernel builder cache](architecture.md#the-kernel-builder-cache)), verify the generation in the on-demand colocated [`Sanitizer`](#the-sanitizer), and capture again, beside the serving graphs, only the buckets whose launches changed, switching bucket by bucket. Exact GPU storage is tracked in `DeviceStorage` (`ReclaimQueue`, offloading unheld cached KV to temporary host storage on shortfall rather than using memory estimates).
- **`recovery`**: a replica's engine is gone and could not be replaced; its engine is first started directly on the target at a new epoch.
- **`epoch`**: the engines' build, the build configuration or the checkpoint changed (`builder_config`, the parallel shape, `hosts`, `dtype`, the KV layout, `max_running_requests`, the model's files, `mm_processor_kwargs`, `chat_config`), or the modules changed and the model they compute reads weights the serving epoch does not hold (another checkpoint mapping, another layout of a weight, another derived table). Before it plans a change of the modules, the leader has every host that runs a rank of the first replica's serving engine hold the target's source and kernel sources, as it does before an engine's launch, and then asks that engine which weights the model of the target's modules reads that its ranks do not serve; a host that cannot be given them refuses the change, naming the host. The engine builds the modules, opens the model on the meta device on every rank of every host of the epoch, reading no weight's bytes, and compares the weights its load reaches with the ones each rank serves; modules whose device slices are the serving ones' compute the serving model and are answered without opening it. Any such weight makes the update an epoch, logged as `the target's modules read weights the serving epoch does not hold` with the count, the bytes and the first weight, and the revision records the modules' change as `epoch`. An engine that speaks an engine interface older than the question (one started while its daemon could still roll back to an earlier image speaks that image's version for its whole life) cannot tell, and the update is an epoch, logged as `the serving engine speaks an engine interface too old to tell which weights the target's modules read`; an engine that speaks the question and fails to answer it refuses the change. Target engines start beside the serving ones under exact `DeviceStorage` accounting (`ReclaimQueue` and switch-time temporary host offload) and verify against the pinned Gen 0 baseline via `Sanitizer` before they park ([Epochs](architecture.md#epochs)); an epoch update refuses a `share` below 1, naming the option; only the replicas whose configuration requires an epoch move (every replica when their number changes).

The engines a daemon starts run its own image, so an update that executes another build, the same package included, switches the engines at a new epoch once the next image took the deployment over; its revision records the effect `daemon`. An epoch target maps every weight the serving epoch published under the same key and loads only the rest, from the serving epoch's retained copies where they exist.

A trial rolls back when the submitting command ends first, on a process-fatal fault, a stalled job, non-finite logits or an engine's exit, or when a controller answers with the kept side's options: the built-in trial controller does on a threshold the deployment registers ([The trial controller](configuration.md#the-trial-controller)), with the failure kind `decision`. An epoch update also ends on such a fault of a serving engine whose device regions a target maps (one of the same layout whose regions the buffer pool states shared), abandoned while it prepares and rolled back from its switch on: the fault cannot be told apart from one the target's writes into the shared regions caused. A serving engine's fault where no target maps its regions leaves the update going. A rollback on a fault, a stalled job, non-finite logits, an engine's own rollback or an engine's exit leaves what the trial's side computed untrusted: a response that already carried its tokens ends with an error for the client to ask again (a stream with a final `server_error` document), and every other request in flight continues whole on the kept side. A rollback on a decision or on the trial's deadline keeps every response in flight whole ([Failure handling](architecture.md#failure-handling)). A rolled-back target is marked unavailable to controllers; the operator's command can apply it again. The command ends with the update: the revision converged, or recorded `rolled_back` with the update's failure as the reason (an engine's exit names its status and error, [Startup](architecture.md#startup)). `update_config.in_flight` states how requests an epoch switch migrates continue: `keep` (a target of the same layout takes their committed KV blocks in place by position and imports their tail; a target of another layout copies their committed blocks while the predecessor serves and imports what is left at the switch, [KV during an update](architecture.md#kv-during-an-update)) or `recompute`. An update does not cross a daemon switchover: the switchover waits until it ends.

### The sanitizer

An engine whose weights are a checkpoint's (not `dummy`) and that computes on devices verifies every candidate generation and successor epoch on demand via the in-process full-SM `Sanitizer` (`backends/engine/src/process/sanitizer/`), configured by [`sanitizer_config`](configuration.md#sanitizer_config). Unlike a resident verifier, `Sanitizer` keeps **`0` idle threads at cold start**: the engine logs `the engines serve the epoch` as soon as the serving epoch is ready, and spawns sanitizer verification threads inside `hlse engine` only when an update requires verification. A serving epoch computes its Gen 0 reference in the preparation of its first update (when the serving engine is held for an epoch update, or in the session that verifies a candidate generation) and computes nothing while it only serves.

- **In-process full-SM execution, stream priority isolation & zero-copy weight sharing.** `Sanitizer` runs inside `hlse engine` (across every host of a multi-host engine via leader/member coordination) directly on the shared CUDA `PrimaryContext` with all physical SMs (no Green Context SM reduction and no separate `--sanitizer` child process). Live serving, side work, transfers, and sanitizer replay use the four-tier CUDA hardware stream priority hierarchy queried from `cuCtxGetStreamPriorityRange`: `Sanitizer` executes on hardware least-priority streams (`Stream::with_sanitizer_priority`) and least-priority NCCL collectives (`ops::Group::with_least_priority`), with CUDA graph replay for decode and repeated replay buckets, isolated per-session `StreamScope`/`SourceScope`/`PrivateScope`, and automatic zero-copy P2P offload onto disjoint healthy idle GPUs when available on the host. Stream priority does not preempt kernels that already run, so on every GPU the sanitizer shares with a serving engine, in any topology, each sanitizer step takes a place between two serving steps (`SanitizerSlot`): the serving worker of that GPU launches the step in its job order, the step starts on the device once the serving work issued before it has completed, and serving work issued after it starts once the step has completed. A serving step therefore waits for at most one sanitizer step, and only while a verification replays. The scheduler node of the serving engine places the step among the batches of every rank of the group: a sanitizer whose session spans that node has it place the step, and a sanitizer that runs only on another host of the group asks it to over the serving engine's peer link. A sanitizer that is cancelled (its update is abandoned, or its epoch stops) stops waiting for the serving engine: a step not yet agreed across its hosts is aborted on all of them, and a sanitizer on one host also withdraws an agreed step that no serving worker has launched, which the serving workers then pass. It maps `WeightStore` read-only zero-copy from `StorageServer` and books its device allocations outside deployment quotas under `QuotaClass::DeviceRoomOnly` (`StorageTag::Sanitizer`), strictly bounded by `sanitizer_config.memory_limit` (default `2GiB`). Every wait obeys `CancelSignal` for millisecond cancellation on disconnect/discard/close, and teardown releases only the sanitizer's scoped allocations and streams without resetting live primary contexts. Before an epoch update places new target engines, the serving engine publishes its Gen 0 reference on the update's real batches when the epoch has none yet (an epoch that an earlier update already published for computes nothing) and then ensures no sanitizer holds device memory during placement; identical weights, format, parallel layout, kernels, and numerical options pass via fail-closed cryptographic isomorphic skip.
- **Real `ReplayBuffer` traffic & pinned Gen 0 reference.** `Sanitizer` replays only real captured prefill and decode batches from the leader's pure in-memory `ReplayBuffer` (selected within `sanitizer_config.replay_tokens` and `memory_limit`, never persisted to disk, with **no synthetic fallback**). A daemon succession passes the ring's batches to its successor: the predecessor saves them while the deployment serves, before its boundary, into a sealed shared-memory file the boundary passes by descriptor, and the successor places them, older than anything it records itself, before an update reads the ring (`the replay ring goes to the successor`, `the predecessor's replay batches are restored`). A planned leader switchover to another host carries them the same way inline in its payload: the old leader saves them before the freeze, and the new leader places them once it leads. An update hands its sanitizer only batches of at least four concurrent real requests (two rows for each half of the self-calibration): the natural-noise bound is twice the largest divergence between the halves, and a batch of one or a few rows makes that maximum an under-sampled estimate, which a single near-tie position decides. A generation update that finds no such batch waits for one for at most `sanitizer_config.timeout`: the daemon logs `the update waits for real requests`, the submitting `hlse serve` prints `waiting up to N s for real requests`, and the update goes on as soon as such a batch is recorded (`real requests arrived`); when none arrives within the timeout, the update is refused with that reason. An epoch update waits the same way when the ring recorded traffic but no batch of four requests. A deployment therefore needs at least four concurrent requests before its first verified update. `memory_limit` holds two kinds of storage: the storage a verification requires (what loading the Gen 0 reference leaves on each GPU, measured, and the candidate's own modules, derived storage and activation region) and the replay content (the batch's rows and tokens, with its `PoisonPool` arena, KV structures and activation region). The content is selected within what the required storage leaves: when a candidate's storage is refused under the limit, the verification runs again over content narrowed by the exact room the refused request lacked, instead of refusing the update. When the required storage leaves less than the smallest real batch takes, the error states the limit, the bytes the loaded reference holds, the bytes the candidate needs and the bytes of the smallest batch; raise `memory_limit` by the difference. Every candidate generation is compared against the epoch's pinned Gen 0 baseline (eliminating multi-generation cumulative drift; weight or layout changes start a new epoch that establishes a new Gen 0 baseline).
- **Poisoned pool, teacher-forced rollout, and matched-sample `NumericGate`.** Before each replay, `Sanitizer` fills every unallocated and bystander KV page with a quiet-NaN poison pattern (never zero), replays the captured batch, and runs multi-step teacher-forced decode rollout. Hard requirements: `0` crashes, `0` timeouts, `0` hardware faults, `0` non-finite logits, and `0` tampered bytes in bystander poisoned pages (`poison_tampered_bytes = 0`). Numerical acceptance measures the baseline's natural floating-point and MoE routing noise floor in Jensen–Shannon divergence (nats) by running the same real rows again on the baseline in different batch compositions. The sample is the pinned batch that the candidate is compared on and every other captured batch of the pass that replays in the memory the sanitizer already holds for the pinned batch, together within `sanitizer_config.replay_tokens`; a batch that does not fit whole joins as its widest row prefix or prefix-trimmed form that does, and is left out when none does. Each batch is split into two half-batches once for each bit of a row's index in the batch, the rows with the bit clear against the rows with it set, so every two rows are replayed both together and apart (a batch of `B` rows splits `ceil(log2(B))` ways, and a single-row batch feeds its prompt in two prefill passes), and every row of a half is compared with the same row of the whole batch. The noise floor is the maximum and the mean over every scored row of every batch and split. The candidate is admitted only when both its max and its mean divergence stay within `sanitizer_config.tolerance` (default `2.0`, fixed and never relaxed) times that floor and below the internal catastrophic ceiling. The calibration is published with the Gen 0 reference together with its sample (batches, splits and rows). Later updates of the epoch reuse it for as long as the pinned batch stays the same, and a successor epoch keeps the larger of its predecessor's floor and its own. Per-operator comparison runs only offline after a refusal to localize the discrepancy, naturally admitting cross-operator fusions.
- **Verdict logging.** The engine logs `the sanitizer evaluated the candidate generation on real ReplayBuffer traffic` (for generations) or `the sanitizer judged the epoch update's target against its predecessor` (for epochs) with `verdict=Admitted` or `verdict=Refused`, `d_max`, `d_mean`, `eps_nat_max`, `eps_nat_mean`, `max_bound`, `mean_bound`, `poison_tampered_bytes`, and `non_finite_rows`. The calibration itself is logged as `sanitizer completed pinned Gen 0 GoldenRef B/2 self-calibration` with `eps_nat_max`, `eps_nat_mean` and its sample: `batches`, `bisections` (splits summed over the batches), `rows`, and `session_batches` (the captured batches the pass received); one `sanitizer self-calibrated pinned Gen 0 GoldenRef on one real batch` line per batch states that batch's rows, tokens and largest divergence. A refusal abandons the update while the serving generation or epoch continues untouched. Compilation uses `builder_config.timeout` (`5m` default) and replay verification uses `sanitizer_config.timeout` (`5m` default).

### One update, two forms

An update has one phase machine in the daemon (`backends/daemon/src/updates/update.rs`); every phase ends on the engines' acknowledgements.

| Phase | Meaning | Ends when |
| --- | --- | --- |
| `preparing` | The new is made ready beside the old | Every engine is ready, or one failed and the update is `abandoned` |
| `switching` | Service moves at a boundary: to the new, or back on a rollback (`"rollback": true`) | Every engine acknowledged the switch |
| `trial` | The new serves and the old is kept | `update_config.trial` elapsed and it commits, or a fault or threshold rolls it back |
| `committed`, `rolled_back` | The kept side is released | — |

| | Generation | Epoch |
| --- | --- | --- |
| Preparing | Each serving engine builds and loads the new modules off the control loop, verifies them in its on-demand `Sanitizer` and captures the changed buckets | For a same-build epoch update, each node multiplexes the target epoch inside its resident `hlse engine` host process (`--host-control`), reusing primary CUDA contexts and `SlabPool` slabs while isolating per-epoch kernel sources; for a cross-build update, each node starts an isolated standalone `hlse engine` process. Targets load, verify via `Sanitizer`, capture and park |
| Switching | The schedule and the first buckets switch at one batch boundary, the rest as every rank captured them | Targets, warm since they parked, are promoted and take every new request at once (`the engine admits from its promotion`); each serving engine stops at its next step boundary (`the engine drains at its next step boundary`), and each request it ran continues on the target from its committed positions |
| Kept during the trial | The previous generation, inside the engine (Gen 0 baseline stays pinned) | The previous epoch, parked through the trial (as a hosted epoch or standalone process) with everything it holds; the commit stops it |
| Rollback | Every bucket returns to its kept graph at a batch boundary | The previous epoch serves again (`Wal`/`Recovery` discards uncommitted mutable state, restores read-only device page tables and recurrent checkpoints, and recomputes only the uncommitted tail) and the targets drain at their next step boundary and stop. The daemon stops a target as soon as it either reports its drain ended or, by the daemon's own account, runs no request the daemon gave it and lends nothing a continuation still reads (`a target the update returned from holds no request any more`), so a target whose own drain never ends cannot hold the rollback, and the submission the rollback answers, open |
| Commit | The previous generation's graphs and kernels are released | The previous epoch stops (returning its slabs to `SlabPool` without resetting the shared device runtime for a hosted epoch, or terminating a standalone process), its storage is retired and the target's KV caches grow into what that freed |

#### A rollback whose previous engine does not start again

An epoch rollback starts again each previous engine that exited during the update. When one does not start, the target engines of its replica that still serve it go on serving the replica on the target epoch: the rollback neither drains nor stops them, the target epoch is not retired while one of them serves and its record stays `serving`, and the update still ends `rolled_back`, its report naming the replica under `on_target`. When the update failed on a wrong value a target computed (non-finite logits, a device fault or corrupt weights), or no target of the replica still serves, the targets drain and stop with the others, the report names the replica under `unserved`, and the replica's requests wait in its hold while the daemon starts its engine again as a recovery; a recovery that fails leaves them waiting.

#### Storage of an engine whose end is not proven

An update retires an epoch's storage only once every engine of the epoch that it stopped is proven ended: its node reaped the process. When a stop ends without that proof (no node replied in time, or a node was lost), the update leaves the epoch's storage held, names it under `storage_kept` in its report, and ends. The storage stays held for each such engine until its node reports the engine's exit, whatever update is in flight then, none included; an engine whose exit the daemon read before its stop reached the node is proven ended by that exit. Once no engine of the epoch is unproven, the epoch awaits retirement: an epoch update that starts then retires it with its first claim, and with nothing in flight the leader retires it at once by claims of its own, stating the engines that serve as an update's start states them and claiming each serving epoch on every host the serving engines and the retired epoch's engines ran on. While those claims are in flight, an update is refused as `a change of the deployment is in progress`; when a host refuses one, the epoch keeps awaiting retirement, and the next epoch update's first claim retires it. A daemon's next image takes over the storage held and the epochs awaiting retirement, so neither is lost across a handover.

### Steering an update

An epoch update in flight accepts steering for `update_config.in_flight` (`keep` or `recompute`) while it runs: a package that differs from the one that started the update in `update_config.in_flight` alone steers it instead of being refused, writing no revision and following the update to its end. A controller's answer during the trial that changes only this option steers it likewise.

Both generation updates and epoch updates currently refuse `update_config.share` below `1`, because a generation switches every request at once and an epoch update hands every request over at one step boundary.

### Epochs, generations and launch generations

An **epoch** numbers one engine build with its build configuration, and keys its storage at the Storage Server; each replica serves the epoch that last moved it. Same-build epochs on a node run as isolated hosted epochs inside one resident `hlse engine` host process (`--host-control`), sharing primary CUDA contexts, `SlabPool`, and intra-process `CopyEngine` while isolating each epoch's kernel sources via thread-scoped `SourceScope`; a cross-build epoch runs in its own standalone `hlse engine` process. A **generation** numbers the kernel and package modules an engine executes; the engine assigns it. A **launch generation** identifies one hosted epoch instance or standalone engine process of a worker group and rank (a serving engine, its standby, an update's target, a relaunch), allocated by the daemon, which addresses every command by it.

### Startup

Starting is not an update. On a node's first current-build launch, the supervisor shell starts a resident `hlse engine` host process (`--host-control`); subsequent same-build launches of the same `profiling_config.counters` multiplex onto that ready host over its control channel (CUPTI is subscribed or kept unloaded once per process, so a launch of the other setting starts a resident host process of its own), while retained previous-build launches start as standalone `hlse engine` processes. Each hosted epoch builds the package's module, compiles the kernels no cache root holds ([`builder_config`](configuration.md#builder_config)), captures its graphs and serves (logging `the engines serve the epoch`, with `0` idle `Sanitizer` threads), or parks when its launch names the engine it succeeds. When a hosted epoch exits while sibling epochs remain active, only its state drops and its slabs return to `SlabPool` without disrupting siblings; when the last active hosted epoch exits, the host stops accepting new epochs cleanly (causing the daemon to spawn a fresh host for future launches) and resets devices on exit.

### The standby

With `worker_config.standby`, the daemon keeps a parked engine of the serving epoch beside every serving engine, with its own CUDA contexts. A process-fatal fault triggers `Failover`, promoting the failure domain's standbys while each node starts new ones; a domain without a parked standby is relaunched on its retained weights and committed read-only KV segments. A standby exists only while its epoch serves. `worker_config.standby_storage` keeps its graph storage on the device (`resident`), in host storage until its promotion (`suspended`), or chooses by the device's free share (`auto`, the default).

## Listeners

Every daemon owns an instance directory, `daemon.XXXXXX` in `$XDG_RUNTIME_DIR/hlse` (mode `0700`), created when it starts and removed when it ends. Without `XDG_RUNTIME_DIR` it warns and uses `/run/user/<uid>` when private to the user, else `hlse-<uid>` in the system temporary directory.

| Listener | Socket | Mode | Serves |
| --- | --- | --- | --- |
| Client API | `admin_config.host` (`127.0.0.1`) and `port` (`0`, a free port), or `admin_config.uds` | — | The OpenAI API, `/health`, `/version`, `/metrics`; no `/admin` route |
| Admin API | `admin.sock` in the instance directory | `0600` | `/admin/query` ([Endpoints](#endpoints)) |
| The command's socket | `daemon.sock` in `$XDG_RUNTIME_DIR/hlse/deployments/<name>/` | `0600` | `hlse serve` submissions and `hlse stats` |
| Join | `admin_config.join` (`29700`) on every interface, on the leader of several nodes | — | The deployment's other nodes ([Nodes](#nodes)) |

The daemon binds every listener when it starts, before it loads anything, and reports them in its readiness record: one JSON line written to the descriptor passed with `--ready-fd FD`, `{"state": "listening", ...}` once bound and `{"state": "serving", ...}` once it serves, after which the descriptor closes (a daemon that ends first closes it without the second line). A record states `pid` (the supervisor shell's, the foreground `hlse serve`), `instance` and `endpoints` (`client`, `admin`, `join`, `storage`, `peer`; `null` when absent, `unix:PATH` or `HOST:PORT`).

Every listener crosses a daemon `Switchover`; a connection that arrives meanwhile waits in the backlog. A change of the client address moves the listener in the switchover, and an address the next image cannot bind refuses the switchover, leaving the previous image serving. Since the old listener stays open while the new one binds, an overlapping address (`127.0.0.1:8000` to `0.0.0.0:8000`) takes two updates: first to a free port, then to the address meant.

```bash
hlse serve ./qwen3 --ready-fd 3 3>ready.jsonl >serve.log &
# once ready.jsonl holds the line whose state is "serving":
admin=$(jq -r 'select(.state == "serving") | .endpoints.admin | ltrimstr("unix:")' ready.jsonl)
curl --unix-socket "$admin" -G http://admin/admin/query \
  --data-urlencode "q=SELECT name, labels, value FROM stats WHERE name = 'hlse_replica_state'
  AND time = (SELECT max(time) FROM stats WHERE name = 'hlse_replica_state')"
```

## Dual-process daemon switchover

The daemon, the node's state-holding process, performs a zero-downtime dual-process `Switchover` (`Checkpoint` / `Restore` via `sdk/service::Checkpointable` + `FdTable`) when a submitted package needs it:

- the submitting command runs another `hlse` executable than the daemon's, or locates another sysroot ([Sysroot](configuration.md#sysroot)): the supervisor shell starts the command's executable as the successor;
- the package changes `admin_config`, `logging_config`, `media_config`, or a `storage_config` setting `StorageServer` takes only at its start: the shell starts a successor of the daemon's own image;
- `hosts` grows from one node to several, or names another leader ([Nodes](#nodes)).

The foreground `hlse serve` is the node's supervisor shell, and the daemon is its child, the serving process ([Processes](architecture.md#processes)); the shell keeps its process id, and every engine, Transfer Server and Mooncake connector stays the shell's child throughout. The predecessor keeps every connection, `Wal` continuity record, every block and `StorageServer` while its successor starts:

1. **Pre-start and proposal.** Before the deployment stops, the predecessor seals a resident copy of the next image in memory (`sdk/service/src/image.rs`) so page faults never hit a network file system, and asks the supervisor shell to start it in the target sysroot environment as `hlse serve --succeed FD` over a Unix socket pair. The predecessor proposes the checkpoint format, the protocol and runtime versions its connections agreed on, the configuration and any moved client address. The successor validates the proposal and binds any moved client listener before any descriptor crosses; if it refuses, it exits and the predecessor keeps serving untouched.
2. **Storage pre-copy and `Checkpoint`/`Restore`.** While the predecessor still serves, `StorageServer` transfers itself to the successor over a second socket pair (`backends/storage-server/src/server/succession.rs`): it sends storage descriptors in batches, checkpoints each buffer pool's image and streams its input log as the pools serve, then places a brief boundary to transfer the remaining device-storage ledger, descriptors, queue pairs and the live Transfer Server and Mooncake connector handles without killing or restarting them.
3. **Boundary and shell pass.** The predecessor then stops at a boundary: no engine is replaced meanwhile, parked standbys end, new connections wait in the backlog, and every response in flight pauses at its next engine event boundary: a response reads the pause wherever it waits, for its next event or while a step is formatted (the step then crosses unformatted and the successor formats it), so no response is ended by the pause; only a document that carries a media artifact, a job operation's answer and a refusal finish their formatting first, which ends with the engine's answer or with its link. Each response's choices cross on the replica whose engine streams them at the boundary, whatever replica they were submitted to, since engines number their requests each on its own; the successor takes each over there from the position its consumer reached, and cancels after the takeover one it cannot go on with. A request that no engine admitted yet (one waiting at an engine's admission gate) crosses as a continuation the successor submits from its record. The predecessor cancels on its own connection every request it does not hand over, the not yet admitted ones included, and its engine connections write those commands before the boundary goes on, so no request is left running without a consumer; an engine whose daemon fails cancels at the daemon's connection close the requests no successor may take over any more. The predecessor checkpoints its main-loop state with its `FdTable` descriptors into a single MessagePack frame and waits for the successor to restore it, re-bind the predecessor's storage clients and report serving. Once the successor serves, the predecessor passes shell supervision to it, notifies it, and exits without running destructors; the successor has the shell execute the same image in place of its own (`the supervisor shell runs this image`), which pauses nothing because no stream passes through the shell.

Whenever the successor refuses or abandons after taking `StorageServer` over, it transfers `StorageServer` back over a new socket pair and exits without running destructors on inherited objects, leaving the predecessor serving with everything it held. **First-upgrade cold start:** upgrading from a build predating dual-process switchover (`serve --succeed FD`), incompatible checkpoint/wire formats, or the current configuration schema cannot happen in place and requires a fresh cold start. A transferred Transfer Server keeps running its previous build's image until it restarts. The rest of the change converges on trial while the command runs: the command's normal end commits, and its interruption or the update's rollback switches back to a successor of the previous image. Until the change commits, the Storage Server writes the buffer pools' images it hands over in the format its predecessor wrote, which the previous image reads, so a rollback at any point before the commit hands the server back to that image; it writes its own build's newest format once the change commits. A pool in a state that older format cannot state (a ledger whose step-end migrate waits for an open question) sends its image once the pool left that state, and the boundary waits for it. No member lease waits on the leader's switchover or on the node's own work: the leader states the switchover to its members with its deadline first ([Nodes](configuration.md#nodes)), and the service thread that renews the members' heartbeats runs long work on a thread of its own.

A lost engine process is replaced, not the daemon: each request in flight continues on the new engine from its zero-clone `Wal` record, recomputing only the uncommitted tail (`hlse_request_resumed_tokens_total`, `hlse_request_recomputed_tokens_total`; [The request interface](architecture.md#the-request-interface)). An engine counts as lost only once its end is proven; one whose end is not proven is replaced by nothing, and its requests end with an error. A target whose loss rolls its update back is not replaced: the update returns to the previous epoch, and its responses end or continue as an untrusted rollback's do ([Updates](#updates)).

## The KV cache's storage and the weights

A device KV cache (`KvStorage`, `backends/engine/src/storage/pool/`) uses one dynamic pool of VMM-aligned physical segments (`Arena`, with no static read-only/writable split) mapped at fixed virtual addresses (dual read-only and writable windows separated by an unmapped guard page when `write_protection = "always"`) so segments can be remapped, given back and restored while CUDA graphs keep their addresses and steady-state inference makes `0` VMM calls per step. While `StorageServer`-retained exportable segments follow hardware CUDA VMM granularity (for example, `2 MiB`), a resident engine host's `SlabPool` (`backends/platform/src/runtime/slab.rs`) sizes coarse process-local physical slabs as the smallest power-of-two multiple of hardware VMM granularity that covers the GPU's memory within the POSIX `FD_SETSIZE` exportable-handle bound (or an explicit granularity-multiple override). Each rank aligns its KV plane segment granularity to `SlabPool`'s device slab size so process-local segments recycle resident slabs across co-resident same-build epochs without repeated CUDA VMM allocation churn.

- **Exact GPU quota and `DeviceStorage`.** A GPU belongs to one deployment, claimed before an engine starts on it and released once nothing of the deployment uses it. The deployment's `StorageServer` keeps an exact quota per GPU (`⌊total × mem_fraction_static⌋`, zero estimation formulas or multipliers) organized into three `QuotaClass` accounting domains (`ServerRetained`, `ProcessQuota`, `DeviceRoomOnly`) plus diagnostic `StorageTag` labels. Beside per-deployment quotas, `StorageServer` calibrates each served GPU's whole-device room once at startup from NVML's free memory (preserved across `Switchover`); every storage, every worker reservation (including outside-quota `QuotaClass::DeviceRoomOnly` / `StorageTag::Sanitizer`), and every Transfer Server reservation counts against that room (`hlse_gpu_quota_bytes`, `hlse_gpu_reserved_bytes`). Memory outside the ledger that appears after startup surfaces as CUDA out-of-memory errors.
- **Shared weights.** A target epoch maps every hardware read-only weight the serving epoch published under the same key (`WeightStore`) and publishes only the rest; adding a drafter takes the drafter's weights, not a second copy of the model.
- **Reclaim and switch-time host offload.** All GPU admission requests flow through one ordered `ReclaimQueue`. When an update encounters a GPU storage shortfall, `StorageServer` reclaims free/cached KV segments, offloading unheld cached KV blocks to temporary host storage rather than dropping them while preserving steady-state capacity (`host_tier = false` unchanged in steady state). The temporary host storage takes at most the deployment's `kv_cache_config.host_gib` on each host, which `hlse serve` requires of a package that caches prefixes with `host_tier = false`; a reclaim whose cache tail needs more host copies than it allows is refused with the host bytes it lacks. Before a reclaim stores any block of a tail on the host or asks any request to give way, it reserves in each class's temporary host region the exact units the tail's host copies take (`Request::ReserveHost`): the region grows by exactly the units its unreserved free units lack, within the budget and what the host admits, and the reclaim's stores take their units from the reservation alone, while every other host store (an eviction's demotion, the write policy) takes only unreserved units; a reservation the host region cannot grow to first has the schedulers give up that class's host copies no request holds and no device keeps, up to the units lacking (`Message::EvictHost`), and is asked again once; a request past the bound gives way only once the scheduler found the reservations holding a unit for every host copy its stores still need, and otherwise the bound answers each short class's need (`Bounded::Short`) having preempted and stored nothing, and the reclaim reserves exactly that need afresh before bounding the tail again; a tail whose reservation cannot be held is refused with the bytes it lacks before anything is demoted or preempted, and the reservation ends once the reclaim's stores ended. The bytes a serving epoch releases at the Storage Server's demand are booked to the epoch that succeeds it until the update commits or rolls back: the serving epoch's own reservations and allocations are admitted only beside them, and refused with the bytes they lack otherwise. The moment an update rolls back or is abandoned, the daemon gives its target epoch up at each node's Storage Server (`Request::GiveUp`): what was booked to the target and is unused returns to the quota at once, and what the target releases from then on is booked the other way, to the epoch that serves again, beside which alone the target's own raises are admitted, until a claim retires the target. Once the switch ends for an epoch that keeps serving, its temporary host storage takes no further blocks: a request that hits an offloaded block loads it back to the device, and the storage is returned when it holds no block. A start or preparation that still lacks exact room fails cleanly while the serving epoch serves on untouched.
- **Epoch switches and in-process `LocalCopy`.** A target replica of the same layout (parallel configuration, slots, KV block size and element type) shares the serving replica's cache regions, and the requests it takes over keep their committed blocks where they lie; one of another layout grows its cache into the memory the serving replica gives back as it drains, and streams the running requests' committed blocks into its layout before the switch ([KV during an update](architecture.md#kv-during-an-update)). When source and target epochs run co-resident inside the same engine host PID, `StorageServer` delegates same-PID device-to-device import spans directly to the importing engine head (`LocalCopy`) for zero-IPC execution on `CopyEngine` over `DeviceBufferRegistry` (`backends/engine/src/storage/pool/local_copy.rs`); cross-process and cross-host spans fall back cleanly to the Transfer Server. Adding or removing data-parallel replicas moves no memory of the replicas that stay.
- **Sleep.** `asleep = true` holds new requests, preempts requests in flight (a video request whose denoising steps are all scheduled finishes), gives back every segment and suspends the CUDA graph storage; `asleep = false` restores both at the same addresses and lets the held requests through.
- **Across hosts.** A decode replica imports a request's pages from its prefill replica through the two hosts' Storage Servers ([Transfers](architecture.md#transfers)), and the host KV cache reaches other nodes through Mooncake Store (`kv_cache_config.mooncake`). Cross-host lending needs a Storage Server TCP endpoint (`storage_config.tcp`, port `0` allowed; `peer` in the readiness record). Every connection there proves the deployment's peer secret (32 random bytes the leader draws once and hands each node's Storage Server locally) by an HMAC-SHA-256 challenge, and reaches only its own deployment's storage. The proof authenticates a connection's start, not its traffic, which is neither encrypted nor bound to it: serving hosts must share a network no other party can reach or alter. `hlse storage-server list --deployment NAME` shows what the node's Storage Server holds.

## Expert redistribution

`moe_config.expert_order` states, for each routed expert layer by its module path (`layers.N.mlp.experts` in the bundled models, the `layer` label of `hlse_expert_tokens_total`), the logical expert IDs in global physical-slot order: a complete permutation that keeps each rank's slot count. A layer it does not name keeps the checkpoint's order, and an epoch starts with the order its package states.

```toml
[moe_config.expert_order]
"layers.0.mlp.experts" = [3, 0, 1, 2, 7, 4, 5, 6]
```

A change takes the `order` effect: an invalid permutation or unknown layer is refused before copying; otherwise each rank prepares the new stacks beside the batches (from copies other GPUs of the host hold, or the checkpoint), taking room from the KV cache's tail as needed, and at one computation boundary maps them with the new logical-to-physical table at the addresses the graphs captured. The epoch, graphs, requests and numerical weights stay. A failure while preparing leaves the active order intact; a redistribution that does not commit records the revision `rolled_back`. The per-expert load to balance:

```sql
SELECT labels['expert'] AS expert, sum(value) AS tokens FROM stats
WHERE name = 'hlse_expert_tokens_total' AND labels['layer'] = 'layers.0.mlp.experts'
GROUP BY 1 ORDER BY tokens DESC
```

## LoRA adapters

The `[adapters]` table names the LoRA adapters the workers hold: the name a request states as its `model`, and a PEFT adapter directory (`adapter_model.safetensors`). An added adapter takes the lowest free slot and every rank maps its tensors read-only through the Storage Server; its name serves once every replica loaded it, `/v1/models` lists it, and its prefix and encoder cache entries are kept apart. An adapter removed, or given another directory, leaves the registry at once. An engine that replaces another loads every adapter again before it serves. An adapter named as the served model is refused.

```toml
[adapters]
tuned = "/models/adapters/tuned"
```

Computing with a slot's adapter is a kernel package's job, and this repository holds none, so a request that names a loaded adapter is refused rather than served by the base model. An adapter applied to every request is fused into the weights at load with `lora` or `lora_dir` ([`docs/configuration.md`](configuration.md)) and needs no slot.

## Evaluation and measurement lock

Formal benchmark and evaluation runs executed via `hlse-eval run` (`tools/eval/src/main.rs`) require the `HLSE_MEASURE_LOCK` environment variable to name the host's shared measurement lock file. Every measurement run acquires a non-blocking exclusive `flock(2)` on that file so concurrent benchmark launchers or harnesses never overlap on the same host:

- If `HLSE_MEASURE_LOCK` is unset, or another process currently holds the lock, `hlse-eval run` refuses to start immediately.
- When a launcher already holds the lock and runs `hlse-eval` underneath it (for example `flock "$HLSE_MEASURE_LOCK" target/release/hlse-eval run ...` or `exec 9>"$HLSE_MEASURE_LOCK"; flock 9`), `hlse-eval` detects the inherited open descriptor matching the lock file's `(dev, ino)` in `/proc/self/fd` and duplicates it so nested invocation under the lock holder succeeds without self-blocking.

```bash
export HLSE_MEASURE_LOCK=/tmp/hlse-measure.lock
flock "$HLSE_MEASURE_LOCK" target/release/hlse-eval run --config <profile.toml> <point>
```

## Nodes

`hlse serve ADDRESS` starts a node for the package's deployment, which it brings up at once and lives as long as. A node is the entry of the package's `hosts` that resolves to an address of its own; one no single entry resolves to (several nodes sharing a machine, an address translation) is started as `hlse serve ADDRESS --node ENTRY` ([Nodes](configuration.md#nodes)). The entry is the `host` label of the node's records.

- **Client API.** While no engine serves (coming up, while a lost engine is replaced, after a rollback could not start the previous epoch again and kept no target serving, coming down; never across an epoch update's switch, whose holds move from one epoch's engine to the next directly) each request is answered at once with `503 Service Unavailable`, the error code `no_deployment` and `Retry-After: 1`, and the connection closes.
- **Admin API.** It answers through the deployment's whole life ([Endpoints](#endpoints)); the deployment's life is its `node` events ([Status](#status)).
- **Several nodes.** The leader is the first entry of `hosts`; it binds the join listener and serves once every node joined. A deployment started as one node binds it in the daemon switchover of the update that lists several `hosts`; an epoch's start on a node that has not joined waits up to 90 seconds and is then refused, naming the node. Other nodes run the deployment's processes under `admin_config.node_lease`.
- **Moving the leader.** A package that lists another joined node first in `hosts` hands it the leadership and the API address without restarting its engines or Storage Server; the outgoing leader stops its processes and exits.

`SIGTERM` or `SIGINT` (Ctrl-C) to `hlse serve` brings the deployment down: the node stops accepting connections, lets requests in flight finish within `server_config.shutdown_timeout` (30 s by default), shuts its engines down, and its storage server releases the deployment's weights and caches on the node.
