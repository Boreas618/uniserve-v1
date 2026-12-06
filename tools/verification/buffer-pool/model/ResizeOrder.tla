---------------------------- MODULE ResizeOrder ----------------------------
(* Authoritative ordering of arena growth completion (`Completion::Resized`) *)
(* vs. pending allocation retry upcalls (`Output::Allocate`) in              *)
(* `core/src/buffer_pool/pages.rs::resize` and `machine.rs::next`.           *)
(*                                                                           *)
(* When `Request::Resize` grows an arena (`grown > 0`), `BufferPool::resize` *)
(* appends `Completion::Resized { bytes }` BEFORE calling                    *)
(* `self.retry_unpublished(region)`, which enqueues `Output::Allocate`       *)
(* upcalls for every previously unpublished demand. `Machine::next()` and    *)
(* `Deployment::poll` drain completions strictly ahead of allocator upcalls, *)
(* so the client's allocator always observes the grown capacity before any   *)
(* retried `Output::Allocate` arrives (`ResizeBeforeUpcall`).                *)
(*                                                                           *)
(* Hazard switched on by name in `Hazards`:                                  *)
(*   - `UpcallBeforeResized`: `ResizeGrow` defers `Resized` until after all  *)
(*     retry `Upcall`s are emitted, delivering an upcall to a stale          *)
(*     allocator.                                                            *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    MaxSize,  \* maximum arena capacity (>= 2)
    Demands,  \* finite set of unpublished allocation demands
    Hazards   \* active hazard names ({} for the design)

On(hz) == hz \in Hazards

ResizedMsg(sz) == [t |-> "resized", size |-> sz, demand |-> "none"]
UpcallMsg(d, sz) == [t |-> "upcall", size |-> sz, demand |-> d]

AllMsgs ==
    [t : {"resized"}, size : 0..MaxSize, demand : {"none"}]
    \cup [t : {"upcall"}, size : 0..MaxSize, demand : Demands]

VARIABLES
    poolSize,               \* authoritative pool arena capacity
    allocatorSize,          \* capacity observed by the client's allocator
    pending,                \* unpublished demands awaiting arena growth
    toRetry,                \* demands being retried by `retry_unpublished`
    deferredResized,        \* hazard-only: `Resized` deferred behind retries
    outQ,                   \* FIFO output queue from BufferPool to Deployment
    sawUpcallBeforeResized, \* history flag: allocator got an upcall before Resized
    grew,                   \* witness: at least one growth occurred
    retried,                \* witness: at least one retry upcall was emitted
    delivered               \* witness: at least one retry upcall was delivered

vars == <<poolSize, allocatorSize, pending, toRetry, deferredResized, outQ,
          sawUpcallBeforeResized, grew, retried, delivered>>

Init ==
    /\ poolSize = 1
    /\ allocatorSize = 1
    /\ pending = {}
    /\ toRetry = {}
    /\ deferredResized = FALSE
    /\ outQ = <<>>
    /\ sawUpcallBeforeResized = FALSE
    /\ grew = FALSE
    /\ retried = FALSE
    /\ delivered = FALSE

\* An allocation demand arrives while the arena lacks room and parks in `pending`.
ParkDemand(d) ==
    /\ d \in Demands
    /\ d \notin pending
    /\ toRetry = {}
    /\ ~deferredResized
    /\ poolSize < MaxSize
    /\ pending' = pending \cup {d}
    /\ UNCHANGED <<poolSize, allocatorSize, toRetry, deferredResized, outQ,
                   sawUpcallBeforeResized, grew, retried, delivered>>

\* `BufferPool::resize` grows the arena to `newSize > poolSize` with pending demands.
\* Under design: `Completion::Resized` is queued immediately BEFORE `retry_unpublished`
\* emits any `Output::Allocate` upcall.
\* Under `UpcallBeforeResized`: `Resized` is deferred until after `toRetry` drains.
ResizeGrow(newSize) ==
    /\ toRetry = {}
    /\ ~deferredResized
    /\ pending # {}
    /\ newSize \in (poolSize + 1)..MaxSize
    /\ poolSize' = newSize
    /\ toRetry' = pending
    /\ pending' = {}
    /\ IF On("UpcallBeforeResized")
       THEN /\ deferredResized' = TRUE
            /\ UNCHANGED outQ
       ELSE /\ deferredResized' = FALSE
            /\ outQ' = Append(outQ, ResizedMsg(newSize))
    /\ grew' = TRUE
    /\ UNCHANGED <<allocatorSize, sawUpcallBeforeResized, retried, delivered>>

\* `retry_unpublished` enqueues one retried `Output::Allocate` upcall.
EmitRetry(d) ==
    /\ d \in toRetry
    /\ toRetry' = toRetry \ {d}
    /\ outQ' = Append(outQ, UpcallMsg(d, poolSize))
    /\ retried' = TRUE
    /\ UNCHANGED <<poolSize, allocatorSize, pending, deferredResized,
                   sawUpcallBeforeResized, grew, delivered>>

\* Hazard-only (`UpcallBeforeResized`): emit `Resized` after all retries.
FlushDeferredResized ==
    /\ deferredResized
    /\ toRetry = {}
    /\ deferredResized' = FALSE
    /\ outQ' = Append(outQ, ResizedMsg(poolSize))
    /\ UNCHANGED <<poolSize, allocatorSize, pending, toRetry,
                   sawUpcallBeforeResized, grew, retried, delivered>>

\* `BufferPool::resize` grows with no pending demands: only `Resized` is queued.
ResizeGrowQuiet(newSize) ==
    /\ toRetry = {}
    /\ ~deferredResized
    /\ pending = {}
    /\ newSize \in (poolSize + 1)..MaxSize
    /\ poolSize' = newSize
    /\ outQ' = Append(outQ, ResizedMsg(newSize))
    /\ grew' = TRUE
    /\ UNCHANGED <<allocatorSize, pending, toRetry, deferredResized,
                   sawUpcallBeforeResized, retried, delivered>>

\* `BufferPool::resize` shrinks once no demand is pending/retrying and `outQ` is drained.
ResizeShrink(newSize) ==
    /\ toRetry = {}
    /\ ~deferredResized
    /\ pending = {}
    /\ outQ = <<>>
    /\ newSize \in 0..(poolSize - 1)
    /\ poolSize' = newSize
    /\ outQ' = Append(outQ, ResizedMsg(newSize))
    /\ UNCHANGED <<allocatorSize, pending, toRetry, deferredResized,
                   sawUpcallBeforeResized, grew, retried, delivered>>

\* Client/Deployment drains the next item from `Machine::next()` in FIFO order.
Deliver ==
    /\ outQ # <<>>
    /\ LET m == Head(outQ)
       IN /\ outQ' = Tail(outQ)
          /\ IF m.t = "resized"
             THEN /\ allocatorSize' = m.size
                  /\ UNCHANGED <<sawUpcallBeforeResized, delivered>>
             ELSE /\ sawUpcallBeforeResized' =
                        (sawUpcallBeforeResized \/ allocatorSize < m.size)
                  /\ delivered' = TRUE
                  /\ UNCHANGED allocatorSize
    /\ UNCHANGED <<poolSize, pending, toRetry, deferredResized, grew, retried>>

Next ==
    \/ \E d \in Demands : ParkDemand(d)
    \/ \E n \in 1..MaxSize : ResizeGrow(n)
    \/ \E d \in Demands : EmitRetry(d)
    \/ FlushDeferredResized
    \/ \E n \in 1..MaxSize : ResizeGrowQuiet(n)
    \/ \E n \in 0..MaxSize : ResizeShrink(n)
    \/ Deliver

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ WF_vars(Deliver)
    /\ WF_vars(\E n \in 1..MaxSize : ResizeGrow(n))
    /\ \A d \in Demands : WF_vars(EmitRetry(d))
    /\ WF_vars(FlushDeferredResized)

=============================================================================
