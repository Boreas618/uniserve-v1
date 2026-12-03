# Ownership

EvoServe admits plugins at every layer: schedules, routers, allocators, protocol handlers, controllers, models and kernels are WebAssembly packages a deployment can replace while it serves ([Architecture](architecture.md#principles), principle 4). A system that admits plugins has to answer three questions at once: whether a faulty plugin can damage another request's data (isolation), whether two plugins mounted together can conflict (composition), and what happens to work in progress when a plugin is replaced while serving (evolution). EvoServe answers all three with one model: the base owns every resource, plugins and the native code that performs effects only borrow, and making a decision is itself a form of borrowing. Isolation, composition and live replacement are then theorems of three rules, proved over the verified core, rather than three families of checks.

This document states the model and its rules, how each part of the system follows them (decisions, effects, the plugin boundary, sharing, device storage, mounting and updates, failure), how the rules are enforced, what is proved and what is trusted, and the measured cost and effect of the design. The numbered definitions, rules and theorems below are the ones the core's sources cite (`core/src/ledger/`).

## The model

**Definition 1 (Resource).** A resource is anything two parties cannot freely act on at the same time without error. The ledger's kinds (`evoserve_core::ledger::ObjectType`) are: a page (a byte range of device or host memory that a kernel reads from one starting address), the next positions of a request, one step of a group of GPUs, the unread or unsent bytes of a connection, an in-flight copy or device batch, and the decision right at a mount point of the plugin registry. Resources are drawn from and returned to quotas.

**Definition 2 (Ledger and fragments).** Following Iris [Iris], ownership is a resource algebra: a partial commutative monoid whose elements combine, with a validity predicate on the combinations (`core/src/ledger/algebra.rs`). It has three kinds of element. `Excl(v)` is the whole of a resource with value `v`; two exclusive elements never combine validly. `Frac(q, v)` with `0 < q ≤ 1` is a fractional share [Boyland, Bornat] of agreed content `v`; shares combine by adding `q`, validly only while the total stays within the whole. `Ag(v)` is agreed, immutable content; two combine validly exactly when their values are equal. For every resource the core holds an authoritative element `●a`, and every other party holds fragments `◯b`; validity requires that the combination of all fragments of a resource is included in `a`. The tables follow the flat permission layout of Atmosphere [Atmosphere]: one map from resource to its authoritative record and one map of fragments, each named by the generation of the loan that lent it.

**Definition 3 (Action).** An action of a party is a frame-preserving update of the fragment it holds: `b ⇝ b'` such that for every frame `f`, if `b · f` is valid then `b' · f` is valid. A holder of `Excl` may rewrite the value; a holder of a share may not. Replacing `Excl(v)` by shares of `Ag(v)` is frame-preserving and is how content is published; recovering `Excl(v)` requires collecting every share.

**Definition 4 (Decision point).** The core's specification is a nondeterministic transition system `S`. A decision point is a state in which more than one successor satisfies the invariants. At a decision point the core lends the right to rearrange the resources involved to the plugin mounted there; the plugin returns a rearrangement, which is a frame-preserving update of the lent resources, and the core applies it. Every other step is determined by the core's state and input.

**Definition 5 (Loan).** Following the lifetime logic of RustBelt [RustBelt], lending a resource yields an inheritance: when the lifetime of the loan ends, the lender recovers the resource. A loan's term (`evoserve_core::ledger::Term`) is a plugin call (`Call`), a backend's completion event (`Completion`), a mount (`Mount`) or a cross-host operation (`CrossHost`). A loan ends in exactly two ways: the borrower returns its fragment (a call returns, a completion is reported), or the lender obtains evidence that the borrower has ended, which only the lender's side can construct.

### The three rules

- **Rule 1 (Conservation).** The fragments of every resource combine to at most one whole, and resources are created and destroyed only on the ledger, by drawing from and returning to a quota.
- **Rule 2 (Shares).** Writing, freeing and reusing require the whole; reading requires a share; shared content is never written, and its name is computed from what determines its content.
- **Rule 3 (Terms).** Every loan has a term, and a term ends only by return or by evidence of the borrower's end. A timeout signals that a borrower is faulty; it does not end the loan.

Rule 3 is forced by asynchrony: a timeout cannot distinguish a slow party from one that has ended [FLP, ChandraToueg]. A lender reclaims a resource only with perfect evidence of the borrower's end, which exists for local processes, or after fencing the borrower so that its late writes have no effect, as lock sequencers [Chubby] and leases [Leases] do.

### One operation: lend

Every interaction is an instance of one operation, `lend(what, to whom, until when)` (`evoserve_core::ledger::Input::Lend`).

- *What* is one of three accesses, because a holder can do only three things with a resource: read it (a share), write it (the whole), or decide who holds it next (the right to rearrange).
- *To whom* is a `Holder`: a plugin instance, a backend (the native code that performs an effect), a remote host, or an implementation mounted at a mount point.
- *Until when* is the loan's `Term`, ended as Definition 5 states.

The shape of every plugin interface follows from the three accesses: an interface is a combination of read loans, write loans and decision loans. A schedule reads requests' lengths and progress and decides which requests run on which group; a model's forward pass reads weights and shared prefixes and writes the private pages of its step's requests; a protocol handler reads a connection's received bytes and writes its response bytes; a controller reads time series and lifecycle events and decides the next configuration.

The ledger's own actions on what it holds whole are draw and free (Rule 1), commit (written content becomes readable), publish (the whole becomes shares of agreed content), reclaim (every share back to the whole), and mounting and unmounting an implementation, which needs the whole of its mount point. Two transitions follow from a borrower's end without return: a loan of the whole that ends this way leaves the content undefined, from which it can only be rewritten, recomputed or freed, never committed or published; and a decision whose term expires makes its mount point fall back to the implementation it covered once no decision holds a share of it (`core/src/ledger/mod.rs`).

## Decisions are loans

A decision is lent as candidates, and the answer is made of picks (`core/src/decision.rs`):

```rust
/// The candidates of one decision; only the core constructs them, and 's brands this decision.
pub struct Candidates<'s, T> { /* views and brand */ }

/// One candidate as a plugin chose it: not Copy, obtained only by splitting the candidates,
/// and valid only within this decision.
pub struct Pick<'s, T> { /* index and brand */ }

pub trait Schedule {
    fn pick<'s>(&mut self, requests: Candidates<'s, Request>, groups: Candidates<'s, Group>,
                budget: Budget) -> Vec<Batch<'s>>;
}
pub struct Batch<'s> { pub group: Pick<'s, Group>, pub work: Vec<Work<'s>> }
pub struct Work<'s> { pub request: Pick<'s, Request>, pub tokens: NonZeroU32 }
```

The brand `'s` is an invariant lifetime generated per decision, as in GhostCell [GhostCell]: the core opens a scope `for<'s> FnOnce(Brand<'s>) -> R`, so `'s` exists only inside one decision. Because `pick` is parametric in `'s`, it can neither observe nor construct a value branded with `'s`; it can only split (`Candidates::split`, `Candidates::partition`), choose among and return what it was lent. By parametricity [Reynolds, Wadler-Free], every answer a well-typed plugin returns is composed of the candidates of this decision; a pick from an earlier decision does not type-check in a later one, and a pick cannot be kept. The schedule interface is `evoserve::schedule::Schedule` (`sdk/evoserve/src/schedule.rs`).

Several checks of an arbitrary answer become unrepresentable: a group that does not exist or whose queue is full and a request that does not exist or has no tokens waiting are absent from the candidates, zero tokens is not a value of `NonZeroU32`, and a request cannot appear twice because a `Pick` is not `Copy`. What the types do not state, the core's scheduler checks (`core/src/scheduler/`, `Refusal`): a request computes on the group that holds its in-flight steps, a request is given no more tokens than it has pending, the step stays within its budget of tokens and requests, and a watchdog bounds how long a ready request may be passed over ([Schedule](configuration.md#schedule)).

Across the WebAssembly boundary an answer is a list of positions. The `#[interface]` macro (`sdk/evoserve/macros`) generates, for every decision interface, a host proxy that splits the candidates, encodes their views in order and decodes the returned positions into picks, refusing a position out of range or named twice (`Answer::decode`, `sdk/evoserve/src/wire/interface.rs`). The base never decides: `backends/clippy.toml` disallows `Candidates::split` and `Candidates::partition` in base code, so the proxy in the interface crate is the host code that turns candidates into picks.

Decisions whose answer is a number, such as an offset in an arena or the value of an option, are returned as plain values and checked by the verified tables that hold the resource: an extent lies in its arena, overlaps no live extent and is aligned; an option lies in its admissible range. Disjointness of ranges is established by a verified ledger, not by types.

Decisions are synchronous calls, because a brand lives only within one call. A decision's running time is therefore on the step's critical path; it is bounded by the plugin's instruction budget (`scheduler_config.schedule_fuel`), and because a request's progress is kept in device memory and the base runs ahead of the GPU, the decision for step `k+1` overlaps the device's computation of step `k`.

## Effects and completions

Every machine of the core is a `Machine` (`core/src/machine.rs`): time, a backend's completion and a package's checked value arrive as inputs (`take`), and everything the machine wants done leaves as an output (`next`). A backend never sees the machine whose outputs it performs:

```rust
pub trait Backend<M: Machine> {
    fn perform(&mut self, output: M::Output);
    fn wait(&mut self) -> Option<M::Input>;
}
```

`machine::run` is the one loop that joins a machine and its backend: it hands the backend every output the machine has, then feeds the machine the backend's next input. Everything a backend needs to perform an output is in the output, so a ledger a backend kept on its own could produce neither an effect nor a choice.

Every effect is a value only the core constructs. Its fields are private and it has no public constructor, so forging one does not compile (error E0451), and a backend that performs it consumes it, so performing or answering one twice does not compile (error E0382). The response to an output exists only as a method that consumes the output: a scheduler's `Launch` ends by being consumed when its batch ends; the ledger's `Loan` is answered by `Loan::returned` or `Loan::rearranged`, and its end without return is reported by consuming a `Reaper` (`Reaper::exited` from a local process's exit status, `Reaper::expired` for a plugin call that ended without an answer) or a `Revocation` (`Revocation::revoked`); the updater's effects end by `Relaunch::started`, `Stop::exited` or `Program::swapped` (`core/src/updater/`); the Storage Server ledger's `Kill`, `Allocate`, `Move` and `Close` end by `Kill::exited`, `Allocate::done`, `Move::done` and `Close::closed` (`core/src/device_storage/`). A backend therefore cannot report the end of an effect it was not given, nor report one end twice. The core still checks every response against the outputs it issued, because a replayed trace may present them out of order, and refuses and counts what answers nothing. `Reaper::suspected` is a report, not evidence: the ledger answers it with a `Revocation` and keeps the loan.

GPU launches and copies outlive the call that issues them. Their loans follow the pattern of completion-based I/O in Rust [withoutboats, tokio-uring]: the value moves into the operation and is returned with its completion.

## The core in front of the scheduler

Each scheduler of an engine drives the core's `Scheduler` and `Requests` machines on its own thread (`backends/engine/src/scheduler/core_driver.rs`). Every arrival, admission, launch, batch end, token commit, requeue and retirement is an input of those machines, and the progress a schedule and a model read (`computed` and `in_flight` of each request, through `Schedule::pick` and `View::next`) is the core's.

A step is formed call by call. The core judges each call of the schedule's answer against the step under formation (`Scheduler::accepts` over a `Proposal`), and a call it refuses is left out of the step and counted against the schedule as its fault. The step's batches are then expressed as picks among the candidates the core lends for the step and submitted to the core's step decision; the engine issues the step's batches only after the core has issued its `Launch`, and a refused launch fails the step without issuing anything (`backends/engine/src/scheduler/schedule/mod.rs`). Each native batch of a step is a part of the core's batch for its group, and the core's batch ends, by consuming its launch, when the last of its parts ends.

The engine's own request table and KV accounting (`backends/engine/src/scheduler/kv/`) still form the step from the schedule's answer and place its pages. The core's `Serving` machine (`core/src/serving/`), which makes a `Launch` only after its scheduler accepted the step and its pool placed it, publishes only through a `Publish` it makes when a launched step ends, releases a request's positions only once its launched steps ended, and maps only blocks a finished step wrote, and the context layer `Contexts` (`core/src/contexts/`) are verified in the core but are not driven by the engine. [Coverage](#coverage) lists which machines are on the serving path.

## The plugin boundary

**Handles.** A base object crosses the WebAssembly boundary as a handle, a `u32` whose low 20 bits number a slot and whose high 12 bits are the slot's generation (`core/src/handles.rs`). The slot's entry records the object, its byte range (`Extent`), its access (`Access::{Read, Write}`) and its term. Each module instance has its own table (`backends/registry/src/objects.rs`), so one module cannot name another's objects. Handle 0 names nothing, and any use of it is refused (`Fault::NoHandle`); freeing a slot advances its generation, so a handle that outlived its term is recognised and refused (`Fault::Stale`), as in Hubris [Hubris]. The guest's own objects (the objects a package registers and calls through `evoserve::interface`) still cross as addresses in the instance's linear memory; the workspace's layer rules list the interface crate as pending for that reason (below).

**Views and tensors.** A view is derived from its source (`Handles::derive`): its range lies within the source's, its access is no greater and its term is the same, the derivation rule of seL4 capabilities. `copy_from` into a declared tensor first allocates storage of the declared shape and element type and refuses a source of another shape (`backends/engine/src/package/host/launch.rs`). The rows' tables, lengths, offsets, query counts and the tokens' slots are lent read-only. The KV pages, scales and written flags of a step are lent as one writable tensor over the pool's blocks; shared blocks are protected on the device by the pool's read-only mapping of the value plane (`backends/engine/src/memory/pool/`).

**Modules.** The base builds every module from source (`backends/registry/src/build.rs`); a deployment's build writes its own target directory and the workspace's `Cargo.lock`, and a cache placed inside the target directory is refused. Compiled code is named by the SHA-256 of the module's bytes and wasmtime's compatibility hash; cached files are sealed under a key no toolchain child can read and verified before they are deserialized, and code that fails verification is compiled again (`backends/registry/src/instance.rs`). A replica that built a module hands its bytes to its siblings and peers, which install it by digest ([Effects](configuration.md#effects)).

**Bounds.** Every call into a plugin is bounded: a schedule call by its fuel (`scheduler_config.schedule_fuel`, 10,000,000 WebAssembly instructions by default for every 256 candidates it is lent, and an allocator call for every 512 demands or pages it names) and by a 5 s deadline enforced by epoch interruption (`Budget::SCHEDULE`, `backends/registry/src/instance.rs`), and a request that makes no progress for `scheduler_config.starvation_timeout` (30 s by default) while its scheduler had room to admit it marks the schedule faulty ([`scheduler_config`](configuration.md#scheduler_config)).

## Sharing, naming and partial writes

**Readers on the device.** A page read by a step may be read on the device for several steps after it is issued, since each group keeps up to `queue_depth` batches in flight (2 by default, [`device_config`](configuration.md#device_config)). The core records device readers by stamping each release with the last batch launched (`Executor` in `core/src/scheduler/executor.rs`), and the buffer pool holds a released block until every stamp it carries has completed (`BufferPool::retire`, `core/src/buffer_pool/`): the grace period of read-copy update [RCU]. Long-lived sharing, such as the prefix cache, is counted by references, and reclaiming a block needs its last reference.

**Names.** A shared block's key is computed from what determines its content (`core/src/key.rs`): the chain of its prefix tokens, rooted at the request's isolation key (its cache salt and adapter) and at a seed made of the model's weights identity and the page layout, and bound to the digest of the code that writes it (`keyed_by_writer`): the toolchain, target, device, each package's device slice and every kernel source file (`backends/engine/src/batch/numerics.rs`). During a trial, the trial's writes are keyed by a digest of their own, so nothing written during a trial is found after it commits or rolls back. Because the writing code is part of the name, blocks written by a version that was rolled back are never read by another version.

**Partial writes.** RedLeaf forbids mutable borrowing across domains, because a callee that crashes in the middle of a write returns a half-written object [RedLeaf]. EvoServe lends the whole only of private, uncommitted resources, and content counts only once the borrower has completed and the core has committed it. In the ledger, a whole loan that ends by the borrower's fault leaves the content undefined (above). In the KV path, a block is committed only after the batch that wrote it ended, only committed prefixes are published, a fault of a group drops every step in flight and returns its requests to their committed positions, and a rolled-back trial's unshared copies are swept (`core/src/contexts/`, `core/src/buffer_pool/`).

## Device storage

The Storage Server's only record of claims, epochs, retainers, writers and standbys, storages, quotas, reservations, fences, weight moves and the authority over the buffer pool's sessions is one verified machine, `evoserve_core::device_storage::DeviceStorage` ([The Storage Server](architecture.md#the-storage-server)). Every request that changes it is one of its inputs: heads connecting and claiming, processes launched, connected and lost, storage allocated, put, retained, promoted and released, weight moves, and sessions opened and closed. Its effects (`Kill`, `Allocate`, `Move`, `Open`, `Close`, `Release`, `Grant`) are values only the machine constructs and end by being consumed. The model proves that usage never exceeds a quota, that a claim's storage is reached only through its claim, with one live writer per exclusive tensor, that a restart in place hands over everything, that a task's completion is produced only after it stopped touching its blocks, and that an epoch's retirement releases its storage ([the device-storage model](../tools/verification/device-storage/README.md)).

Only a connected head stating the deployment's current claim, for an epoch the claim holds, opens a buffer-pool session, and only the connection that opened it grants, withdraws and closes it (`backends/storage-server/src/server/sessions/`); any process of the current claim may submit transfer tasks. Read-only mappings protect long-lived published content where a whole storage holds nothing else: the host copies of an epoch's weights are sealed read-only, and the Transfer Server maps the storages of read-only tensors read-only. Host parts that hold published blocks' copies beside private ones are mapped writable, and what keeps the published blocks unwritten there is the buffer pool's accounting.

## Mounting, composition and update

**Mounting.** The registry has the semantics of Linux mounts (`core/src/registry.rs`, `backends/registry/src/mount_table.rs`): a plugin is registered at a path; at one path a later registration covers an earlier one; a more specific path governs its subtree; unmounting reveals what was covered. Two schedules at the same path never answer at the same time: the upper one covers the other, which is how upgrades and trials are expressed. The mount table keeps its mount points on the ledger (`MountTable`): every decision in progress leases a share of its mount point, and replacing the implementation requires the whole, so a replacement waits until every decision in progress has returned (Theorem 4). That updates take effect only between decisions is a consequence, not an additional rule.

**Composition.** For two schedules to work at once, something must decide how the work is divided, and that is a decision, so a plugin makes it. A composing schedule at the parent path splits its candidates with `Candidates::partition` and its budget with `Budget::split_off`, calls the schedules mounted at child paths with their parts (`evoserve::interface::mounted`), and returns the union of their picks. The children cannot conflict, because the right to rearrange a candidate is in exactly one part (Theorem 3). The built-in `hierarchical` schedule (`packages/schedules/hierarchical`) divides by role and by tenant this way; a child mounted nowhere, or whose call fails, answers nothing.

**Updates.** An update lends the mount point again. The updater (`core/src/updater/`) carries every update form: a generation inside the serving engines, an epoch, a program (a replica's engine takes the new program at its next step) and a recovery. A kernel's generation update instantiates its copies beside the serving graphs, and the switch and a rollback choose between them at a batch boundary ([Updates](admin.md#updates)). Plugins hold no ledger, only soft state such as statistics and cached orderings; every decision's inputs are computed from the core's tables, so an implementation mounted at any moment can decide. This is the absence of state spill in the sense of Theseus [Theseus, StateSpill]: quiescence becomes "no loan outstanding in the instance's name", which the ledger decides directly.

## Failure and reclamation

**Plugins.** A plugin call that traps, exhausts its fuel or passes its deadline, and a schedule that starves a ready request, is the plugin's fault. The faulty implementation is unmounted, revealing the implementation it covered; outside a trial that is the built-in one, or a fresh instance of the serving implementation if it covered none, and during a trial the implementation the trial kept serves instead ([Schedule](configuration.md#schedule)). sched_ext [sched_ext] treats a faulty BPF scheduler the same way. A second fault before a decided step fails the scheduler. A faulted handler is disabled in every instance of its module.

**Local processes.** The end of a local child process is observed only by its supervisor, which reaps it through its pidfd (`backends/daemon/src/supervision/supervisor.rs`): perfect evidence of the end. The end reaches the updater by consuming the updater's own effect (`Stop::exited`).

**Remote nodes.** Every node other than the leader runs the deployment's processes under a lease (`admin_config.node_lease`, 30 s by default and at minimum, three times the supervisor's grace between SIGTERM and SIGKILL; [Nodes](configuration.md#nodes)). A node heartbeats every tenth of the lease and ends its own processes once a third of the lease has passed since its last renewed heartbeat; the leader takes a lost node's launches as ended only once the whole lease has passed since it last heard the node (`backends/daemon/src/supervision/lease.rs`). A lost replica's in-flight requests continue on the replicas that still serve, routed by the deployment's schedule ([Failure handling](architecture.md#failure-handling)).

**Cross-host copies.** A network transfer whose chunk is neither reported complete nor shown stopped ends its task as lost; its blocks stay held, and its transfers, mappings and holds stay with the Transfer Server process for that process's life, so a late write cannot reach memory that was reused (`backends/storage-server/src/transfer/`, `backends/storage-server/src/server/transfers.rs`). A borrow whose peer connection closed is revoked, and its pages return once the revocation completes. A timeout triggers a report and fencing, never reclamation.

## Enforcement

The same rules are enforced in three layers.

| Rule | Compile time: the Rust compiler | Across boundaries: verified tables | On the device: mappings |
| --- | --- | --- | --- |
| Conservation | resources and effects are values that are not `Clone` and that only the core constructs | one owner per resource; a handle names an entry (slot, generation) that records its range, access and term, one table per module instance | — |
| Shares | `&mut` is the whole, `&` is a share | reader stamps and reference counts; a view lies within its source with no more access | sealed weight copies, read-only tensors and the pool's value plane are mapped read-only |
| Terms | lifetimes; values moved into asynchronous operations and returned with their completion | a handle expires with its term and its generation makes it recognisable; evidence of an end is constructed only by the lender's side | — |
| Decisions are loans | `Candidates<'s>` and `Pick<'s>` | across the WebAssembly boundary an answer is a list of positions, checked for range and uniqueness by the generated proxy | — |

Mappings are not changed per launch: remapping device memory costs far more host time than a step's decisions, so only long-lived read-only content is protected by a read-only mapping.

The compile-time layer rests on the workspace's layer rules, which `just rules` checks (`tools/ownership/rules.py`, `[workspace.metadata.rules]` of the root `Cargo.toml`):

- **`unsafe`.** Every crate of the served system other than a backend forbids `unsafe` (the workspace lint `unsafe_code = "forbid"`). The backends are the crates whose job is performing outputs: `platform` (the device boundary), `registry` (the module runtime), `storage-server`, `storage`, `service`, `media`, `compile` and `download`. The core declares the same ban itself.
- **Wrappers.** Only backends depend on `platform` and on `wasmtime` directly, which cargo-deny's `wrappers` rule enforces (`deny.toml`).
- **Disallowed methods.** Every other crate has a `clippy.toml` of its own that disallows the clock, files, sockets, processes and threads, and `TypeId::of` and `type_name`, which would let generic code inspect its type parameters and break the parametricity argument of decisions. Every package's file is generated from the workspace's lists (`rules.py --write`); the core's adds `std::env::var`.

`[[workspace.metadata.rules.pending.<rule>]]` names each crate that does not yet hold a rule and why: the engine and the daemon perform outputs themselves (`unsafe`, `disallowed`) and the engine and `ops` reach devices directly (`wrappers`); the interface crate `evoserve` holds the guest half of the module boundary, whose own objects cross as addresses; `ops` and `tensor` allocate and launch through the raw device API and use SIMD intrinsics. A crate that comes to hold a rule leaves its list in the same change, and a crate that breaks a rule it is not listed for fails the check. `just layers` (`tools/ownership/layers.sh`) checks the crates' dependency layering.

The approach matches Rex's replacement of the eBPF verifier by the Rust compiler [Rex] and Asterinas's confinement of `unsafe` code to one privileged framework [Asterinas]. At the WebAssembly boundary, handles follow the own and borrow handles of the WebAssembly component model [WasmCM], with the distinction between shared and exclusive access added.

## Guarantees

### The five theorems

The ledger's five theorems are proved with Verus over its specification (`core/src/ledger/theorems.rs`):

- **Theorem 1 (Plugin independence)**, `theorem_plugin_independence`: for any specification `S` whose decision points admit every rearrangement built from the candidates they lend, every behaviour of the system in which a plugin resolves the decision points is a behaviour of `S`, so every invariant of `S` holds whatever the plugin. `theorem_ledger_plugin_independence` instantiates it for the ledger, whose decision answers are rearrangements built from the lent candidates (`Loan::rearrange`).
- **Theorem 2 (Isolation)**, `theorem_isolation`: every action of every party is authorised by a fragment the party holds when it acts.
- **Theorem 3 (Composition in space)**, `theorem_composition_in_space`: parties holding disjoint fragments that each preserve validity whatever the others hold preserve it together, the frame rule of separation logic [SepLogic].
- **Theorem 4 (Composition in time)**, `theorem_composition_in_time`: the implementation at a mount point is replaced only after every fragment lent at it has returned.
- **Theorem 5 (Reclamation)**, `theorem_reclamation`: fragments return exactly at the end of their loan's term, by return or by evidence of the borrower's end, and a loan that ended is never live again, so nothing its borrower sends late reaches a resource.

Every transition of the ledger is proved in place to keep the validity invariant and to perform exactly the step of its specification, and each single-fragment step is a frame-preserving update. The handle tables are proved to refine the ledger (`core/src/handles/refinement.rs`).

### What the claim rests on

| Part | Established by | Basis |
| --- | --- | --- |
| Every change of the core's tables keeps their invariants | Verus proofs of the core, in place, by `tools/verification/scripts/verus_core.sh` | the flat permission layout of Atmosphere [Atmosphere]; linear ghost types [Verus-OOPSLA23] |
| Code without `unsafe` cannot reach what it does not hold | the Rust compiler and the layer rules | RustBelt: code without `unsafe`, composed with verified libraries that use `unsafe` internally, is semantically well typed [RustBelt] |
| Every answer of a plugin is a behaviour of the specification | Theorem 1 | refinement, as in I/O automata [IOA] and TLA+ |
| Composition and replacement | Theorems 3 and 4 | separation logic and lifetime logic |
| The proxies and handle checks at the WebAssembly boundary | code generated by the interface macro, and tests | — |
| Backends perform each output and report each result faithfully | the assumptions each verification model states of its backends, each with a test | [Verification](../tools/verification/README.md) |
| The bodies of GPU kernels | trust | the addresses a kernel touches are visible neither to types nor to the tables |

The trusted computing base is therefore the core (verified), the generated proxies, the backend crates, the Rust and Verus toolchains, wasmtime, and the GPU kernels and driver. The verification README holds the one published Verus count of the core and states what each model proves ([Verification](../tools/verification/README.md)).

### Coverage

| Machine | On the serving path | Driven by |
| --- | --- | --- |
| `Registry`, `Handles`, the mount table's ledger | yes | the module runtime (`backends/registry`), the engine's schedule binding and router |
| `BufferPool` | yes | the Storage Server |
| `DeviceStorage` | yes | the Storage Server |
| `Scheduler`, `Requests` | yes: every call of a schedule's answer and every launch | each engine scheduler ([above](#the-core-in-front-of-the-scheduler)) |
| `Updater` | yes | the daemon's updates |
| `Connections` | yes | the daemon's client connections |
| `Contexts`, `Serving` | no: verified, not driven by the engine | — |

## Measured results

Each result below was measured by a fixed protocol, stated before its runs; figures are medians of the stated repetitions with their minimum and maximum in brackets. All serving measurements use Qwen3.6-35B-A3B in BF16 on GB200 GPUs, run serially under the measurement host's lock.

### Which defects the rules stop

Protocol: every defect of an audit of EvoServe's base (17 defects) and every KV-cache defect KVGuard collected from the patch histories of vLLM and SGLang (29 defects) [KVGuard] is written as the plugin or base code that commits it against EvoServe's interfaces, and its outcome on the serving path is counted as a compile error, a ledger refusal, an act inside the trusted base, or pending on a named interface (`tests/ownership/defects.toml`, run by `tools/ownership/defects.sh`). The compile-fail doctests run with their error codes checked, which rustdoc does only with `RUSTC_BOOTSTRAP=1`. All 46 ran on commit `2b3143c88`, none failed or unclassified.

| Outcome | All | EvoServe audit | KVGuard |
| --- | ---: | ---: | ---: |
| Compile error | 1 | 1 | 0 |
| Ledger refusal | 8 | 1 | 7 |
| Inside the trusted base | 21 | 9 | 12 |
| Pending on an interface | 16 | 6 | 10 |

On the baseline tree `caef3cf93`, 37 of the 46 took effect silently, 2 were refused after their effect and 7 before it. At `2b3143c88`, 9 (20 %) are stopped before their effect by the compile-time or ledger layer: a refused commit carried out does not compile (E0451, E0382), one defect is refused by the handle tables and seven by the buffer pool. The 21 acts inside the trusted base are in GPU kernel bodies and graph replay (7), the engine's copies, runner, stream order and table writer (5), the daemon (6), the transfer backends, the Storage Server and the toolchain (one each), which by design lie outside what types and the tables can see. For nine of the 16 pending defects the `Serving` machine builds the stop (six do not compile against it, three are refused), and they are pending because the engine does not drive it ([Coverage](#coverage)); with it on the path the count would be 18 (39 %). The other seven wait for interfaces that carry the end of a cross-host copy as a consumed token, a prefill/decode import or a host-tier load as inputs of the serving machine, device tables written only from the core's outputs, an isolation key in the core's block names, and launches that carry the fragments of the pages they read.

### What the checks cost

Protocol `tools/cases/cost/protocol.md`: one GB200, a closed loop of `c` streams, 1024 prompt and 1024 output tokens per request, greedy, prefix cache off, no speculative decoding, 256 running requests, 8192-token chunks, decode graphs to 256 rows; three repetitions per system in rotated order. Every point of all nine runs was valid. EvoServe was measured at commit `82d0fa862`.

| System | c=1 out tok/s · TPOT ms | c=16 | c=64 | c=256 |
| --- | --- | --- | --- | --- |
| EvoServe | 318.5 [318.5–318.5] · 3.11 | 2015 [2012–2020] · 7.77 | 6097 [6040–6116] · 10.08 | 8430 [7942–8623] · 29.6 |
| vLLM 0.34.0 | 354.0 [353.8–354.0] · 2.79 | 2988 [2977–3027] · 5.25 | 7048 [7043–7056] · 8.76 | 12275 [12057–12771] · 19.7 |
| SGLang `505120f0c3` | 445.9 [445.9–446.8] · 2.20 | 3289 [3283–3293] · 4.75 | 7143 [7137–7152] · 8.58 | 9651 [9422–9718] · 25.5 |

The checks per scheduler step are the core's operations on the scheduler's thread plus the boundary's check of `pick`'s answer:

| c | step ms | core operations per step | checks µs per step | share of step | device busy |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.11 [3.10–3.15] | 6.0 | 6.4 [6.3–6.9] | 0.21 % [0.20–0.22] | 99.2 % |
| 16 | 7.65 [7.64–7.71] | 50.1 | 35.9 [33.4–37.8] | 0.47 % [0.44–0.49] | 99.2 % [99.0–99.3] |
| 64 | 10.09 [10.03–10.18] | 187.5 | 194.5 [182.0–194.5] | 1.91 % [1.81–1.93] | 99.5 % [99.4–99.7] |
| 256 | 14.57 [14.27–15.87] | 484.9 | 578.3 [575.6–601.0] | 3.97 % [3.79–4.03] | 96.3 % [90.6–98.6] |

The per-call judgement dominates the checks and grows faster than linearly with concurrency (1.7 µs per judgement at c=1, 4.0 µs at c=256). The WebAssembly boundary costs 4.5–6.6 µs per `next` call and, per `pick` call, 39 µs at c=1 rising to 1.95 ms [1.27–3.57] at c=256; at c=256 the decision mechanism (views, `next`, `pick`, `reject`, about 3.5 ms a step) costs about six times the checks, and it is the plugin mechanism itself, not a check. "EvoServe with checks disabled" is derived rather than run (protocol §7): removing every check from the step's critical path would at most give 6216 tok/s at c=64 (+1.9 %) and 8778 at c=256 (+4.1 %); at c ≤ 64 the device was busy 99.2–99.7 % of the window, so the checks ran while the device computed. Kernels and batch formation are each system's defaults, so throughput differences between systems mix kernels, batch formation and host overhead; the check cost is measured within EvoServe.

A distinct run (protocol §11.5, commit `ab7d2b056`) bounds EvoServe's forward batch by the case's 256 running requests, as vLLM's and SGLang's decode batches are bounded: 319.1, 2031, 6101 and 11741 tok/s at c=1, 16, 64 and 256, with TPOT p50 20.6 ms at c=256. There the checks take 1.92 ms of a 20.45 ms step (9.3 %), and the derived upper bound without checks is 12938 tok/s.

### Hot updates under load

Protocol `tools/cases/updates/protocol.md`: 64 closed-loop streams of 512-token prompts and 256 generated tokens on one GB200, 20 cycles per point, every update applied by running `evoserve serve <package>` again; measured at commit `d0d773cfc`. The client gap is the longest time no stream received a token within the update's window.

| Update | Client gap at the switch, median (max) | Steady reference | Command, end to end |
| --- | --- | --- | --- |
| Replace the schedule (program update) | 8.1 ms (30.4 ms) | 8.6 ms | 75.6 ms |
| Roll the schedule back | 8.5 ms (44.2 ms) | 8.6 ms | 74.5 ms |
| Replace a kernel (generation update, 30 buckets captured again beside serving) | 16.1 ms (p90 37.3 ms, max 79.6 ms) | 8.5 ms | 4.9 s, preparation included |
| Roll the kernel back | 7.4 ms; completes within 0.7 ms of the operator's interrupt | 7.1 ms | — |

Nothing was lost: 10,174 and 11,776 requests completed with no token lost or duplicated, and every update ended as stated. Every request of the kernel point agrees with the no-update controls by the near-tie rule, and 9 of 10,174 of the schedule point do not. Replacing the schedule adds no measurable client time above a step's 8–12 ms between deliveries, the floor this load resolves, against which Theseus's median pause of 385 µs [Theseus] and Bento's 15 ms [Bento] lie below and near; a kernel's switch costs about one step in the median.

### Composed schedules

Protocol `tools/cases/composition/protocol.md`: two GB200 of one host, one replica each, two tenants under open-loop Poisson arrivals at 0.35 and 0.70 of the single schedule's measured capacity (14.0 and 28.0 requests per second), 2,400 requests per point, three repetitions in rotated order. `hierarchical` divides the replicas by role (prefill on one, decode on the other) or by tenant, each child an `arrival`, against one `arrival` deciding everything.

- **Conflict.** Over all 18 points the base refused no answer of a composed schedule (`evoserve_schedule_refusals_total` = 0) and no mount-point share, and the router never faulted. The division held in every run: by tenant, one replica admitted exactly the 1,768 interactive requests and the other exactly the 632 batch requests.
- **Budget.** In two of three role runs the composed schedule on the prefill replica exhausted its fuel at high load with about 800 requests waiting; the mount point fell back to the built-in schedule and serving continued with the division intact. A profile of `pick` measured about 11.6k instructions per waiting request for the composed schedule against 4.65k for `arrival` alone: each field read from a lent request is one call across the module boundary (about 780 instructions), and the composed schedule reads each request's fields twice. The cost is linear in the waiting set.
- **Quality by tenant.** Within 1 % of the single schedule's throughput at both rates (3,108 vs 3,126 and 5,964 vs 6,013 output tokens/s), every SLO met, Jain fairness 0.986 and 0.995.
- **Quality by role.** At this prefill-heavy mix the prefill replica becomes the bottleneck: interactive SLO attainment drops to 0.838 at the low rate, and at the high rate goodput falls to 0.34 requests/s against the single schedule's 26.2.

Composition is conflict-free by construction and in measurement; the quality of its decisions depends on whether the division fits the load.

### Faults

Protocol `tools/cases/faults/protocol.md`: a closed loop of 64 greedy streams; faults injected only through legitimate mechanisms, plugin packages served by program update that trap, exhaust their fuel, pass their 5 s deadline, stall, or panic in the chat endpoint, and SIGKILL of a second host's Transfer Server, engine or daemon. Each point runs from a fresh start against a fault-free control; `evoserve` was measured at commit `97c973eb8`.

| Plugin fault | What ends it | Longest gap in token arrivals, median / max | Steady reference |
| --- | --- | --- | --- |
| trap, fuel, handler panic | the trap or exhausted fuel ends the call | 22–24 ms / 36 ms | 24–25 ms |
| deadline | the 5 s call deadline | 5.02 s / 5.04 s | — |
| stall | the 30 s starvation bound | 30.2 s / 30.7 s | — |

All 43 plugin-fault cycles converged and their plugins faulted, and the base fell back to the implementation each faulty one covered. At rest after each load every reading returned to its value before the load (pages in use, GPU reservations, unallocated host storage, requests in flight, held and running, the deployment's processes), and no lease was outstanding. Every request completed with exactly 256 tokens; 4 of 13,081 servings departed from the control's first output beyond the near-tie rule, all at one flat position where the control itself serves both leading branches.

| Remote fault | Requests | In flight at the kill | Longest client gap after the kill | Reclamation |
| --- | ---: | --- | --- | --- |
| Transfer Server killed | 708 | 64: all completed | 0.32 s (reference 0.02 s) | returned on both hosts |
| engine killed | 501 | 64: all completed after the engine started again | 23.8 s (reference 0.9 s) | returned on both hosts |
| node's daemon killed | 2,184 | 63 failed, 1 completed | 2.6 s | no device memory or process left |

At the measured commit, losing a node's daemon failed that node's in-flight requests instead of continuing them, and the leader kept exporting the lost replica's last gauges. The daemon routes a lost replica's continuation over the replicas still serving and retires an ended engine's series ([Failure handling](architecture.md#failure-handling)); the remote-daemon point has not been measured on that code.

### Memory allocation by plugin

The allocator packages (`packages/allocators/slab`, `packages/allocators/bands`) are compared with SGLang's unified memory on the shifting workload: six phases of 300 requests alternating long-document-heavy and short-chat-heavy, with nothing cleared between phases. Replaying the workload on CPU over four seeds, under the same step rules SGLang's own allocator was replayed by, against the arena SGLang sizes for one GPU (8,523,776,000 bytes), `slab` matches SGLang's steps and concurrency within 0.5 % with 13–40 % fewer preemptions and 63–70 % fewer bytes copied to make room, and the core refuses no offset (`tests/crates/testkit/tests/arena`, which reproduces the published measures). The end-to-end comparison on a GB200 is fixed by `tools/cases/memory-shifting/protocol.md` and has not been reported.

### What verification costs

Measured with Verus's `line_count` tool and `tools/verification/scripts/verus_core.sh` at commit `fab48bda6`: the core has 32,919 lines of executable verified code and 73,823 lines of specification and proof (a ratio of 2.23 : 1, against 3.32 : 1 for Atmosphere and 5.1 : 1 for the Verus systems of SOSP 2024 [Atmosphere, Verus-SOSP24]), and the whole crate verifies in 238–278 s on a shared 144-core host. Of the system's 399,876 lines, 337,129 (84 %) are trusted: the core (27 % verified inside `verus!`, 1 % outside), the generated proxies (342 lines), the backend crates (46 %) and the GPU kernel sources (10 %); plugins, interfaces and other crates are the remaining 16 %. wasmtime adds 245,160 lines of trusted external code. The current count of the core's verified obligations is published in the [verification README](../tools/verification/README.md).

## Design choices and limits

**Why ownership.** Object capabilities [ObjCap, Miller] say who holds authority, but capabilities can be copied and are hard to revoke, so they cannot express that writing needs exclusivity or that memory may be reused only after every reader has left. Transactions and optimistic concurrency detect a conflict and abort, but data a GPU wrote and bytes sent on a network cannot be taken back. Locks are checked only at run time and invite deadlock. Ownership, which combines capabilities with linearity, fractional sharing and terms, prevents the conflict before it happens; that every effect of a serving system is irrevocable is what makes the pessimistic choice the right one.

**Where to enforce.** Types cost nothing at run time and report errors earliest, but they cover only code the base compiles. The verified tables cover any module and every boundary at the cost of one lookup per crossing. Hardware mappings cover arbitrary code but have a 2 MiB granularity and are expensive to change. EvoServe uses all three.

**The unit of isolation.** Language-only isolation has the cheapest calls but `unsafe` code inside a component defeats it; process isolation is the strongest and the most expensive. WebAssembly lies between and provides instruction budgets; Rust lifetimes do not cross it, so terms there are checked through generations. This is affordable because decisions are coarse: the boundary is crossed once per decision, and a step takes milliseconds.

**How resources cross a boundary.** EvoServe lends shared and exclusive access instead of transferring or copying, and restricts exclusive loans to private, uncommitted resources whose content counts only after commit. The cost is a two-phase write and commit; the gain is that KV data, which reaches gigabytes, is never copied to cross a boundary.

**How decisions are lent.** Lending candidates makes ill-formed answers unwritable and reduces the boundary check to valid, distinct positions. A plugin can only choose among the candidates it is given, so a new kind of action requires extending the interface; decisions are synchronous; and the candidate set, whose size is the number of running and waiting requests, is materialised and encoded at the boundary for every decision, which [What the checks cost](#what-the-checks-cost) and [Composed schedules](#composed-schedules) measure.

**Sharing across asynchronous time.** Stamping device readers by step costs one operation per step but holds a page until the whole step has ended, so freed memory waits for up to `queue_depth` steps; long-lived sharing is counted by references.

**Reclamation.** Reclaiming on timeout is fast and incorrect; waiting for evidence of the end is correct but may hold resources for long; fencing is correct and fast but needs a medium that supports revocation. By Rule 3 there is no option that is both correct and fast without one.

**Limits.** The bodies of GPU kernels are trusted. Rust is affine rather than linear, so a value can be dropped unused; resources return when dropped, and anything leaked returns when its plugin instance ends. Numerical correctness, a kernel writing wrong values into pages it may write, is outside the ownership model; content naming keeps such values from being shared with other versions, and an update's comparison of the previous and next versions while it prepares detects them ([The trial controller](configuration.md#the-trial-controller)). Compile-time guarantees apply to Rust plugins built against the interface crate; any WebAssembly module is accepted at run time with the boundary checks on. Perfect evidence of an end exists only for local processes.

## References

- [Asterinas] Asterinas: A Linux ABI-Compatible, Rust-Based Framekernel OS with a Small and Sound TCB. USENIX ATC 2025.
- [Atmosphere] X. Chen, Z. Li, J. Zhang, V. Narayanan, et al. Atmosphere: Practical Verified Kernels with Rust and Verus. SOSP 2025.
- [Bento] S. Miller, K. Zhang, M. Chen, R. Jennings, A. Chen, D. Zhuo, T. Anderson. High Velocity Kernel File Systems with Bento. FAST 2021.
- [Bornat] R. Bornat, C. Calcagno, P. O'Hearn, M. Parkinson. Permission Accounting in Separation Logic. POPL 2005.
- [Boyland] J. Boyland. Checking Interference with Fractional Permissions. SAS 2003.
- [ChandraToueg] T. D. Chandra, S. Toueg. Unreliable Failure Detectors for Reliable Distributed Systems. JACM 43(2), 1996.
- [Chubby] M. Burrows. The Chubby Lock Service for Loosely-Coupled Distributed Systems. OSDI 2006.
- [FLP] M. J. Fischer, N. A. Lynch, M. S. Paterson. Impossibility of Distributed Consensus with One Faulty Process. JACM 32(2), 1985.
- [GhostCell] J. Yanovski, H.-H. Dang, R. Jung, D. Dreyer. GhostCell: Separating Permissions from Data in Rust. ICFP 2021.
- [Hubris] Oxide Computer Company. Hubris Reference Manual. https://hubris.oxide.computer/reference/
- [IOA] N. A. Lynch, M. R. Tuttle. Hierarchical Correctness Proofs for Distributed Algorithms. PODC 1987.
- [Iris] R. Jung, R. Krebbers, J.-H. Jourdan, A. Bizjak, L. Birkedal, D. Dreyer. Iris from the Ground Up. JFP 28, 2018.
- [KVGuard] KVGuard. arXiv:2611.06138, 2026.
- [Leases] C. Gray, D. Cheriton. Leases: An Efficient Fault-Tolerant Mechanism for Distributed File Cache Consistency. SOSP 1989.
- [Miller] M. S. Miller. Robust Composition: Towards a Unified Approach to Access Control and Concurrency Control. PhD thesis, Johns Hopkins University, 2006.
- [ObjCap] J. B. Dennis, E. C. Van Horn. Programming Semantics for Multiprogrammed Computations. CACM 9(3), 1966.
- [RCU] P. E. McKenney, J. D. Slingwine. Read-Copy Update: Using Execution History to Solve Concurrency Problems. PDCS 1998.
- [RedLeaf] V. Narayanan, T. Huang, D. Detweiler, D. Appel, Z. Li, G. Zellweger, A. Burtsev. RedLeaf: Isolation and Communication in a Safe Operating System. OSDI 2020.
- [Rex] Rex: Closing the Language-Verifier Gap with Safe and Usable Kernel Extensions. USENIX ATC 2025.
- [Reynolds] J. C. Reynolds. Types, Abstraction and Parametric Polymorphism. IFIP Congress 1983.
- [RustBelt] R. Jung, J.-H. Jourdan, R. Krebbers, D. Dreyer. RustBelt: Securing the Foundations of the Rust Programming Language. POPL 2018.
- [sched_ext] Linux kernel documentation: Extensible Scheduler Class. https://docs.kernel.org/scheduler/sched-ext.html
- [SepLogic] J. C. Reynolds. Separation Logic: A Logic for Shared Mutable Data Structures. LICS 2002.
- [StateSpill] K. Boos, E. Del Vecchio, L. Zhong. A Characterization of State Spill in Modern Operating Systems. EuroSys 2017.
- [Theseus] K. Boos, N. Liyanage, R. Ijaz, L. Zhong. Theseus: an Experiment in Operating System Structure and State Management. OSDI 2020.
- [tokio-uring] tokio-uring: io-uring support for the Tokio runtime. https://docs.rs/tokio-uring
- [Verus-OOPSLA23] A. Lattuada, T. Hance, C. Cho, M. Brun, I. Subasinghe, Y. Zhou, J. Howell, B. Parno, C. Hawblitzel. Verus: Verifying Rust Programs using Linear Ghost Types. OOPSLA 2023.
- [Verus-SOSP24] A. Lattuada, et al. Verus: A Practical Foundation for Systems Verification. SOSP 2024.
- [Wadler-Free] P. Wadler. Theorems for Free! FPCA 1989.
- [WasmCM] WebAssembly Component View, design/mvp/Explainer.md. https://github.com/WebAssembly/component-model
- [withoutboats] without.boats. Notes on io-uring. 2020. https://without.boats/blog/io-uring/
