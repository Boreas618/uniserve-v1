# Admin API and nodes

A deployment changes one way: `hlse serve <address>` run again while the package's name serves, which submits the next package ([Packages](#packages)). It is read through the admin API, which the leader daemon serves on a Unix socket of its own, apart from the client API ([Listeners](#listeners)); access is the socket's file permissions, its owner alone. Every operation on a serving deployment is an option of its package ([Operations](#operations)), and everything the deployment executes, owns and did is a row of its observation store, read with SQL through `/admin/query` ([Observation](#observation), [Status](#status)). A deployment of several nodes is changed and read at its leader ([Nodes](#nodes)).

## Endpoints

| Endpoint | What it does | Response |
| --- | --- | --- |
| `GET /admin/query?q=SQL` | Runs one read-only statement (`SELECT`, `SHOW TABLES`, `SHOW COLUMNS FROM <table>`) over the tables `stats` and `events` ([Observation](#observation)) | `200` with a JSON array of row objects; `400` (`sql_error`, `invalid_query`) for a statement that does not parse, names another table or is not read-only; `500` (`snapshot_error`) when the store could not be read |
| `POST /admin/query` | The same, for a long statement: `q` in the URL, a form-encoded body field `q`, a JSON body `{"q": "..."}`, or the statement as the raw body | As `GET`; another method is answered `405` |
| `GET` or `POST /admin/query` with `Accept: text/event-stream` | Follows `events` with a statement that reads `events` alone | A server-sent event stream ([Observation](#observation)) |

An error's body is `{"error": {"code": "...", "message": "..."}}`. `/admin` paths resolve only on the admin socket (the client listener answers them `404`); the admin socket also answers the client API's routes, `/v1/*` under `server_config.api_key`.

`/admin/query` is served by the built-in query package (`packages/protocols/sql-query`) in a serving engine. While no engine of the deployment serves (as it comes up, while a lost engine is replaced, after a rollback could not start the previous epoch again and kept no target serving, and as it comes down; an epoch update hands its replicas from one epoch's engines to the next with no such interval) the daemon answers every request of the admin socket itself, at once: `503 Service Unavailable` with `Retry-After: 1` and an error naming the reason, then closes the connection. A client asks again after the `Retry-After` delay.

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
- **The executable is part of the comparison.** A command whose `hlse` executable (by digest) or sysroot is not the daemon's makes the daemon execute the command's executable first ([The daemon's exec](#the-daemons-exec)); within the same update the engines then switch to the new build at a new epoch. The revision records the effect `daemon` (`converged (effect daemon, …)`), and each option line its own option's effect.
- **Precompiled kernels.** Starting a package once on a host with the target GPU model and compile environment fills `compile_config.writable_root` with every kernel module the start loads; naming that directory in `compile_config.read_only_roots` lets hosts of the same GPU model without a compile environment serve from it ([`compile_config`](configuration.md#compile_config)).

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
| Hand the daemon to a successor | `admin_config`, `logging_config`, `media_config`, a storage setting the storage server takes only at its start | `daemon` | The daemon hands its deployment to a started successor process without closing a connection ([The daemon's exec](#the-daemons-exec)) |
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

**Request timelines.** Every request is traced: its stages in the daemon, its engine's handler and scheduler, its workers and the Storage Server are `span` events, held in the recording processes' rings until a statement whose `kind` condition admits `span` reads them. Only spans that ended within `profiling_config.span_window` (5 minutes by default) are read. A `request` event's `request` field is the trace id its spans name; a span naming both a request and a batch is the request's membership in that batch. `hlse-profile timeline --admin unix:<socket> [--request ID | --batch ID | --from NS --to NS | --last SECONDS] -o trace.json` (`tools/profile`) writes the selected spans as one Trace Event Format file for the Perfetto UI.

**Event streams.** With `Accept: text/event-stream`, each message is the statement's rows over the events appended since the previous message, as a JSON array (`data:`), with the identity of the last of those events (`id:`); a batch of no rows sends nothing, and spans are never streamed. The stream starts from the oldest event kept, or after the event a reconnecting client names in `Last-Event-ID`, and lasts until the client closes it. A statement that fails ends it with an `error` event. A daemon's exec ends the stream and starts a new store whose identities start over.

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

An engine's own series (such as `hlse_kv_cache_used_pages`, `hlse_scheduler_running_requests`, `hlse_scheduler_waiting_requests`) leave `/metrics` once that engine ended or was replaced; the store keeps their history.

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

**What it records.** Each engine's main process reports every `report_period`, per checker, the operations it checked and refused since the process started, the epoch's record; the leader writes it as gauges, labelled `replica`, `epoch` (the epoch the engine serves, which tells an update's target from the engines it replaces) and `checker`, in every report, so the newest reading stands at the record's totals however long ago the epoch started, and after an exec of the daemon into another image (whose store starts empty) the engine's next report writes it again. Each kept refusal is an event:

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
python3 -I tools/verification/device/scripts/live_gate.py --admin "$admin" --revision 12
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
| contents | A use reads a range only after a write that fills every byte of it was issued since the range was mapped or placed for a new holder (`Unwritten`, `Access`, `Page`) |
| tables | A device-table entry names only a held arena unit; a unit is given back or grown only once no entry names it and every table-reading step issued while one did ended (`Unit`, `Table`, `Stamp`) |
| region | A region is mapped only over addresses no held region covers; it is unmapped only once its owner retired it and no lease of it is held; its backing is replaced in place or given back only while every use its device was given was observed (`Empty`, `Overlap`, `State`, `Device`) |

An operation that names a stream, rank, range, point or lease the ledger does not hold (`Unknown`), a batch out of a rank's order (`Batch`) or a count past what the model counts (`Capacity`) is refused as not well formed.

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
- **`daemon`**: the daemon's own options, a storage setting taken only at the storage server's start, another `hlse` executable or sysroot, or `hosts` growing from one node or naming another leader ([The daemon's exec](#the-daemons-exec)).
- **`program`**: only host code changed in the deployment's or the built-in packages' modules (a schedule, handler, processor, controller, KV policy or probe), with every device-side slice and kernel source unchanged. Every replica installs the new modules and every scheduler swaps at its next step boundary; nothing is loaded, captured or compared. A replica that refuses, is lost or does not answer within 600 s rolls the update back; one whose device slices differ continues it as a generation.
- **`generation`**: a kernel source or a module changed otherwise, or a graph option (`cuda_graph_config`, `max_logprobs`, `speculative_config.num_draft_tokens`, the drafter). The serving engines compile and load the new modules ([The compile cache](architecture.md#the-compile-cache)), verify the generation in their [shadow sandbox](#the-shadow-sandbox), and capture again, beside the serving graphs, only the buckets whose launches changed, switching bucket by bucket. A preparation takes the ranks' standing update room and the quota's room beside it; one that needs more is refused, and no KV segment is given back for it.
- **`recovery`**: a replica's engine is gone and could not be replaced; its engine is first started directly on the target at a new epoch.
- **`epoch`**: the engines' build, the build configuration or the checkpoint changed (`compile_config`, the parallel shape, `hosts`, `dtype`, the KV layout, `max_running_requests`, the model's files, `mm_processor_kwargs`, `chat_config`). Target engines start beside the serving ones, in device memory the update lends the quota, and settle their memory before they park ([Epochs](architecture.md#epochs)); an epoch update refuses a `share` below 1, naming the option; only the replicas whose configuration requires an epoch move (every replica when their number changes).

The engines a daemon starts run its own image, so an update that executes another build, the same package included, switches the engines at a new epoch once the next image took the deployment over; its revision records the effect `daemon`. An epoch target maps every weight the serving epoch published under the same key and loads only the rest, from the serving epoch's retained copies where they exist.

A trial rolls back when the submitting command ends first, on a process-fatal fault, a stalled job, non-finite logits or an engine's exit, or when a controller answers with the kept side's options: the built-in trial controller does on a threshold the deployment registers ([The trial controller](configuration.md#the-trial-controller)), with the failure kind `decision`. An epoch update also ends on such a fault of a serving engine whose device regions a target maps (one of the same layout whose regions the buffer pool states shared), abandoned while it prepares and rolled back from its switch on: the fault cannot be told apart from one the target's writes into the shared regions caused. A serving engine's fault where no target maps its regions leaves the update going. A rolled-back target is marked unavailable to controllers; the operator's command can apply it again. The command ends with the update: the revision converged, or recorded `rolled_back` with the update's failure as the reason (an engine's exit names its status and error, [Startup](architecture.md#startup)). `update_config.in_flight` states how requests an epoch switch migrates continue: `keep` (a target of the same layout takes their committed KV blocks in place by position and imports their tail; a target of another layout copies their committed blocks while the predecessor serves and imports what is left at the switch, [KV during an update](architecture.md#kv-during-an-update)) or `recompute`. An update does not cross the daemon's exec: the exec waits until it ends.

### The shadow sandbox

An engine whose weights are a checkpoint's (not `dummy`) and that computes on devices starts a resident shadow sandbox before its start ends: a process (`hlse engine --shadow-worker`, `backends/engine/src/process/shadow/`) that loads every rank through the engine's own start, maps the serving weights read-only and serves nothing. An engine whose ranks span hosts runs its sandbox across the same hosts: the scheduler node's engine starts the sandbox's leader, which holds its host's ranks and alone speaks with the engine, and each peer engine starts a member on its own host, which holds that host's ranks. The sandbox's ranks form their own host group and communicators across the hosts, at a rendezvous the scheduler node's engine binds for each sandbox, so its probe steps run the deployment's collectives across the hosts as serving does. The leader relays every request of the engine to the members, paces their baseline by the engine's grant, and takes each decision that depends on every rank (whether the candidate built everywhere, the probe metrics over every rank, the per-operator comparison) from what every process reports, so the verdict covers every rank. A process that fails ends the whole sandbox, which is restarted in the background. A generation is reported `uncompared` only by an engine that runs no sandbox at all (`dummy` weights, or no device); an update that needs the sandbox while it starts waits for its baseline, and one whose sandbox does not start is refused. An epoch update holds the sandbox of every serving engine it replaces ended before it measures its lend and starts any target (`HoldShadow`): each engine ends its sandbox, members on the peers' hosts included, and answers once the sandbox's processes exited, so the targets' starts and sandboxes take the device memory it held. An update that ends with those engines serving on (abandoned or rolled back) releases the hold, and each starts its sandbox again; a committed update's predecessors exit. An engine of a build before this hold is not asked, and its sandbox stays resident through the update.

The sandbox computes a fixed probe suite (prompts of fixed technical and code passages, a chunked continuation, decodes across a page boundary, a long prompt, multi-row decodes and, when the deployment speculates, verifications) of the serving generation as its baseline, only while every scheduler is idle or an update needs it; the engine logs `the shadow sandbox is ready` once it exists. A generation that changes kernels is computed on the same suite before the engine loads any of it, and judged under [`worker_config.shadow`](configuration.md#worker_config):

1. A logit that is not finite, or a suite of other steps, refuses it.
2. A largest relative logit difference from the baseline (`l_inf`) within `strict_tolerance` passes it.
3. Between `strict_tolerance` and `logit_ceiling`, it passes only when every probe row's token distribution agrees with the baseline's within `js_max`, `l1_mean` and `top1_dlogp_p95`, every differing choice is a near tie (`near_tie`), and a per-operator comparison of the changed functions on the most divergent step lies within `operator_tolerance`.
4. Anything else refuses it; a refusal past `logit_ceiling` or `operator_tolerance` by at most a quarter, with every distribution bound met, is judged once more on a rerun.

**A pass means the generation computes the probe suite within the deployment's numerical bounds of the serving generation; a refusal abandons the update and the serving generation goes on untouched.** The engine logs each verdict (`the shadow sandbox computed the generation's probe steps`) with its metrics, worst step and worst operator. A kernel only another kind of step launches (such as a verification's `accept`) is not compared and is judged by the trial. The sandbox has five minutes to compile and load a generation and `worker_config.compare_timeout` for its probe steps; one that misses either, exits or faults is restarted in the background and the update abandoned. A commit makes the generation the new baseline.

An epoch update is judged the same way. Each process of a sandbox that holds a rank computing logits publishes that rank's baseline on its host's Storage Server once the baseline computes and again after every commit, as a read-only host tensor of the engine's epoch under a scope of its own that every claim of the epoch names (`shadow.baseline`, numbered by the host's first rank), so the baseline outlives the sandbox and is released with the epoch. A target's start ends once its own sandbox holds its baseline and has compared it with its predecessor's: each of its processes reads the predecessor's latest baseline on its host, every rank runs the suite once more with the target's generation, the ranks that compute logits going on from the predecessor's choices so their rows read the same inputs, and the rows are judged against the predecessor's under the same bounds (no per-operator comparison: the predecessor's functions run in another process). The engine logs the verdict (`the shadow sandbox judged the epoch update's target against its predecessor`) with its metrics and worst step. A target of another parallel layout (another tensor-parallel degree, such as TP4 to TP8) computes the same rows with its reductions in another order: it is compared and judged under the same bounds, and its verdict line (`reordered`) and a refusal's reason name the cross-layout reduction order and both layouts. A refusal, or a sandbox that does not compute its baseline or the comparison, fails the target's start, and the update is abandoned while the predecessor serves on. A target of another checkpoint, another tokenizer (another encoding of the probe prompts) or another probe suite (another number of rows decoded together or of draft tokens), one whose predecessor published no baseline on its hosts, or one that runs no sandbox is not compared, and its `Parked` report states why.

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
| Preparing | Each serving engine builds and loads the new modules, verifies them in its sandbox and captures the changed buckets | Each node starts the target's engines from a launch file of the epoch's build configuration; they load, capture and park |
| Switching | The schedule and the first buckets switch at one batch boundary, the rest as every rank captured them | Targets, warm since they parked, are promoted and take every new request at once (`the engine admits from its promotion`, with `admission_pause_ms`); each serving engine stops at its next step boundary (`the engine drains at its next step boundary`), and each request it ran continues on the target from its committed positions (`a request lends its committed positions to its continuation`, then on the target `a handoff's import starts`, `a handoff's import landed` and `a lent request's continuation sent its first tokens`) |
| Kept during the trial | The previous generation, inside the engine | The previous epoch, parked through the trial with its processes and everything they hold; the commit stops it |
| Rollback | Every bucket returns to its kept graph at a batch boundary | The previous epoch serves again and the targets drain at their next step boundary, their requests continuing on the previous epoch from their committed positions, and stop |
| Commit | The previous generation's graphs and kernels are released | The previous epoch's storage is retired, each target gives back its KV cache's tail past its share and returns the lend, and the target's KV caches grow into the rest |

#### A rollback whose previous engine does not start again

An epoch rollback starts again each previous engine that exited during the update. When one does not start, the target engines of its replica that still serve it go on serving the replica on the target epoch: the rollback neither drains nor stops them, the target epoch is not retired while one of them serves and its record stays `serving`, and the update still ends `rolled_back`, its report naming the replica under `on_target`. When the update failed on a wrong value a target computed (non-finite logits, a device fault or corrupt weights), or no target of the replica still serves, the targets drain and stop with the others, the report names the replica under `unserved`, and the replica's requests wait in its hold while the daemon starts its engine again as a recovery; a recovery that fails leaves them waiting.

### Steering an update

An epoch update in flight takes two options while it runs: `update_config.in_flight` and `share`. A package that differs from the one that started the update in these alone steers it instead of being refused: its command writes no revision and follows the update to its end. A controller's answer during the trial that changes only these steers it likewise.

With `share` below `1`, each target serves beside the replica it replaces, which serves on in the previous epoch, and the targets take exactly their share of every thousand new requests. A steer to `1`, or the commit, sends every new request to the targets and drains the previous epoch; a rollback sends them all back. A target lost while it serves a part share rolls the update back, or is started again when the trial controller's `target_lost` is `Relaunch`. A generation update refuses a share below `1`.

### Epochs, generations and launch generations

An **epoch** numbers one engine build with its build configuration, and keys its storage at the Storage Server; each replica serves the epoch that last moved it. A **generation** numbers the kernel and package modules an engine executes; the engine assigns it. A **launch generation** identifies one process of a worker group and rank (a serving engine, its standby, an update's target, a relaunch), allocated by the daemon, which addresses every command by it.

### Startup

Starting is not an update. Every engine starts from a launch file stating its epoch's build configuration: it builds the package's module, compiles the kernels no cache root holds ([`compile_config`](configuration.md#compile_config)), captures its graphs and serves, or parks when its launch names the engine it succeeds.

### The standby

With `worker_config.standby`, the daemon keeps a parked engine of the serving epoch beside every serving engine, with its own CUDA contexts. A process-fatal fault promotes the failure domain's standbys and each node starts new ones; a domain without a parked standby is relaunched on its retained weights. A standby exists only while its epoch serves. `worker_config.standby_storage` keeps its graph storage on the device (`resident`), in host storage until its promotion (`suspended`), or chooses by the device's free share (`auto`, the default).

## Listeners

Every daemon owns an instance directory, `daemon.XXXXXX` in `$XDG_RUNTIME_DIR/hlse` (mode `0700`), created when it starts and removed when it ends. Without `XDG_RUNTIME_DIR` it warns and uses `/run/user/<uid>` when private to the user, else `hlse-<uid>` in the system temporary directory.

| Listener | Socket | Mode | Serves |
| --- | --- | --- | --- |
| Client API | `admin_config.host` (`127.0.0.1`) and `port` (`0`, a free port), or `admin_config.uds` | — | The OpenAI API, `/health`, `/version`, `/metrics`; no `/admin` route |
| Admin API | `admin.sock` in the instance directory | `0600` | `/admin/query` ([Endpoints](#endpoints)) |
| The command's socket | `daemon.sock` in `$XDG_RUNTIME_DIR/hlse/deployments/<name>/` | `0600` | `hlse serve` submissions and `hlse stats` |
| Join | `admin_config.join` (`29700`) on every interface, on the leader of several nodes | — | The deployment's other nodes ([Nodes](#nodes)) |

The daemon binds every listener when it starts, before it loads anything, and reports them in its readiness record: one JSON line written to the descriptor passed with `--ready-fd FD`, `{"state": "listening", ...}` once bound and `{"state": "serving", ...}` once it serves, after which the descriptor closes (a daemon that ends first closes it without the second line). A record states `pid` (the supervisor shell's, the foreground `hlse serve`), `instance` and `endpoints` (`client`, `admin`, `join`, `storage`, `peer`; `null` when absent, `unix:PATH` or `HOST:PORT`).

Every listener crosses the daemon's exec; a connection that arrives meanwhile waits in the backlog. A change of the client address moves the listener in the exec, and an address the next image cannot bind refuses the handoff, leaving the previous image serving. Since the old listener stays open while the new one binds, an overlapping address (`127.0.0.1:8000` to `0.0.0.0:8000`) takes two updates: first to a free port, then to the address meant.

```bash
hlse serve ./qwen3 --ready-fd 3 3>ready.jsonl >serve.log &
# once ready.jsonl holds the line whose state is "serving":
admin=$(jq -r 'select(.state == "serving") | .endpoints.admin | ltrimstr("unix:")' ready.jsonl)
curl --unix-socket "$admin" -G http://admin/admin/query \
  --data-urlencode "q=SELECT name, labels, value FROM stats WHERE name = 'hlse_replica_state'
  AND time = (SELECT max(time) FROM stats WHERE name = 'hlse_replica_state')"
```

## The daemon's exec

The daemon, the node's state-holding process, hands its deployment to a started successor process (`backends/daemon/src/node/handoff/`) when a submitted package needs it:

- the submitting command runs another `hlse` executable than the daemon's, or locates another sysroot ([Sysroot](configuration.md#sysroot)): the supervisor shell starts the command's executable as the successor;
- the package changes `admin_config`, `logging_config`, `media_config`, or a `storage_config` setting the storage server takes only at its start: the shell starts a successor of the daemon's own image;
- `hosts` grows from one node to several, or names another leader ([Nodes](#nodes)).

The foreground `hlse serve` is the node's supervisor shell, and the daemon is its child, the serving process ([Processes](architecture.md#processes)); the shell keeps its process id, and every engine, Transfer Server and Mooncake connector stays the shell's child throughout. The predecessor keeps every connection, the request records, every block and the storage server while its successor starts:

1. **Pre-start and proposal.** Before the deployment stops, the predecessor seals a resident copy of the next image in memory (`sdk/service/src/image.rs`) so page faults never hit a network file system, and asks the supervisor shell (`spawn_successor`) to start it in the target sysroot environment as `hlse serve --succeed FD` over a Unix socket pair. The predecessor proposes the handoff format, the protocol and runtime versions its connections agreed on, the configuration and any moved client address. The successor validates the proposal and binds any moved client listener before any descriptor crosses; if it refuses, it exits and the predecessor keeps serving untouched.
2. **Storage pre-copy and handover.** While the predecessor still serves, its Storage Server passes itself to the successor over a second socket pair (`backends/storage-server/src/server/succession.rs`): it sends storage descriptors in batches, snapshots each buffer pool and streams its input log as the pools serve, then places a brief boundary (`encoded_ms`) to hand over the remaining main-loop state, descriptors, queue pairs and the live Transfer Server and Mooncake connector handles without killing or restarting them.
3. **Boundary and shell pass.** The predecessor then stops at a boundary: no engine is replaced meanwhile, parked standbys end, new connections wait in the backlog, and every response in flight pauses at its next engine event boundary (one that reaches none within 2 seconds is ended, with a `503` when its head has not left). The predecessor encodes its main-loop state with its descriptors into a single MessagePack frame (sent in batches of at most 253 descriptors per `sendmsg`) and waits for the successor to restore it (`restore_ms`), re-bind the predecessor's storage clients and report serving (`boundary_ms` logs the pause from stop to serving). Once the successor serves, the predecessor passes shell supervision to it (`shell.pass`), notifies it, and exits without running destructors; the successor has the shell execute the same image in place of its own (`the supervisor shell runs this image`), which pauses nothing because no stream passes through the shell.

Whenever the successor refuses or abandons after taking the storage server over, it hands the storage server back over a new socket pair and exits without running destructors on inherited objects, leaving the predecessor serving with everything it held. Upgrading from a build before this two-process succession cannot happen in place because this build no longer accepts `--exec` and requires a fresh start; a handed-over Transfer Server keeps running its previous build's image until it restarts. The rest of the change converges on trial while the command runs: the command's normal end commits, and its interruption or the update's rollback hands the deployment back to a successor of the previous image. No member lease waits on the leader's succession or on the node's own work: the leader states the exec to its members with its deadline first ([Nodes](configuration.md#nodes)), and the service thread that renews the members' heartbeats (or sends a member's) runs any work that may outlast a third of the lease, a storage server's start and its handoff among it, on a thread of its own.

A lost engine process is replaced, not the daemon: each request in flight continues on the new engine from its record, recomputing only the positions it finds no retained KV block for (`hlse_request_resumed_tokens_total`, `hlse_request_recomputed_tokens_total`; [The request interface](architecture.md#the-request-interface)). An engine counts as lost only once its end is proven; one whose end is not proven is replaced by nothing, and its requests end with an error.

## The KV cache's storage and the weights

A device KV cache is split into segments, each layer plane's part an allocation mapped at a fixed address, so its tail can be given back and created again while CUDA graphs keep their addresses (`backends/engine/src/memory/pool/`).

- **GPU quota.** A GPU belongs to one deployment, claimed before an engine starts on it and released once nothing of the deployment uses it. The deployment's Storage Server keeps a quota per GPU: the limit `⌊total × mem_fraction_static⌋`, and a reservation for every item the deployment's epochs and the Transfer Server hold there (weights, KV cache segments, the buffer pool, each worker's graph pool and process storage, staging). Beside per-deployment quotas, the Storage Server calibrates each served GPU's whole-device room once at startup from NVML's free memory (preserved across succession); all storages, worker reservations (including `Item::Shadow`, which sits outside deployment quotas), and Transfer Server reservations count against that room. Anything past the deployment quota or the calibrated GPU room is refused (`hlse_gpu_quota_bytes`, `hlse_gpu_reserved_bytes`). Memory outside the ledger that appears after Storage Server startup (another process, driver growth, or off-ledger allocations) is not counted by the room and surfaces as CUDA out-of-memory errors.
- **Shared weights.** A target epoch maps every weight the serving epoch published under the same key (checkpoint files, element type, layout and region) and publishes only the rest; adding a drafter takes the drafter's weights, not a second copy of the model.
- **Making room.** No KV segment is given back for an update. An epoch update lends the quota the device memory NVML shows free outside every quota at the update, the least over the deployment's GPUs, by raising the target engines' fractions and stating the lend beside the serving engines' shares; no KV cache grows into a lend, so the serving cache keeps its size. The targets load, warm up, instantiate their graphs and reserve their warm processes beside the serving epoch in it before they park, and create their KV caches within their own share. A target holds the lend through the switch and the trial and returns it at its first grow after the commit retired its predecessor's storage, giving back the cache's tail past its share first; every other path out of the update ends the serving lend again. A start or a preparation that still lacks room asks the leader, which makes room only for a recovery, from the closed epochs' storage, and otherwise refuses, abandoning the update with the GPUs and bytes it lacked. In steady state each GPU keeps out of its KV cache only the ranks' standing update room.
- **Epoch switches.** A target replica of the same layout (parallel configuration, slots, KV block size and element type) shares the serving replica's cache regions, and the requests it takes over keep their committed blocks where they lie; one of another layout grows its cache into the memory the serving replica gives back as it drains, and copies the running requests' committed blocks into its layout before the switch ([KV during an update](architecture.md#kv-during-an-update)). Adding or removing data-parallel replicas moves no memory of the replicas that stay.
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

## Nodes

`hlse serve ADDRESS` starts a node for the package's deployment, which it brings up at once and lives as long as. A node is the entry of the package's `hosts` that resolves to an address of its own; one no single entry resolves to (several nodes sharing a machine, an address translation) is started as `hlse serve ADDRESS --node ENTRY` ([Nodes](configuration.md#nodes)). The entry is the `host` label of the node's records.

- **Client API.** While no engine serves (coming up, while a lost engine is replaced, after a rollback could not start the previous epoch again and kept no target serving, coming down; never across an epoch update's switch, whose holds move from one epoch's engine to the next directly) each request is answered at once with `503 Service Unavailable`, the error code `no_deployment` and `Retry-After: 1`, and the connection closes.
- **Admin API.** It answers through the deployment's whole life ([Endpoints](#endpoints)); the deployment's life is its `node` events ([Status](#status)).
- **Several nodes.** The leader is the first entry of `hosts`; it binds the join listener and serves once every node joined. A deployment started as one node binds it in the daemon's exec of the update that lists several `hosts`; an epoch's start on a node that has not joined waits up to 90 seconds and is then refused, naming the node. Other nodes run the deployment's processes under `admin_config.node_lease`.
- **Moving the leader.** A package that lists another joined node first in `hosts` hands it the leadership and the API address without restarting its engines or Storage Server; the outgoing leader stops its processes and exits.

`SIGTERM` or `SIGINT` (Ctrl-C) to `hlse serve` brings the deployment down: the node stops accepting connections, lets requests in flight finish within `server_config.shutdown_timeout` (30 s by default), shuts its engines down, and its storage server releases the deployment's weights and caches on the node.
