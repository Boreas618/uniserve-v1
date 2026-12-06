------------------------- MODULE ResizeOrderProps --------------------------
EXTENDS ResizeOrder

TypeOK ==
    /\ poolSize \in 0..MaxSize
    /\ allocatorSize \in 0..MaxSize
    /\ pending \subseteq Demands
    /\ toRetry \subseteq Demands
    /\ deferredResized \in BOOLEAN
    /\ outQ \in Seq(AllMsgs)
    /\ sawUpcallBeforeResized \in BOOLEAN
    /\ grew \in BOOLEAN
    /\ retried \in BOOLEAN
    /\ delivered \in BOOLEAN

\* Non-recursive characterization of the allocator's effective size after
\* delivering prefix `q[1..k]` starting from `initSz`:
\*   - either no `resized` message appears in `1..k` and `s = initSz`,
\*   - or the last `resized` message in `1..k` carries size `s`.
SizeAfter(initSz, q, k, s) ==
    \/ ((\A j \in 1..k : q[j].t # "resized") /\ s = initSz)
    \/ (\E j \in 1..k :
          /\ q[j].t = "resized"
          /\ q[j].size = s
          /\ \A r \in (j + 1)..k : q[r].t # "resized")

\* Every queued upcall is strictly preceded by a `Resized` covering its size
\* (or the allocator already holds >= that size), and no upcall ever arrived
\* before its `Resized`.
ResizeBeforeUpcall ==
    /\ ~sawUpcallBeforeResized
    /\ \A i \in 1..Len(outQ) :
          outQ[i].t = "upcall" =>
             \E s \in 0..MaxSize :
                SizeAfter(allocatorSize, outQ, i - 1, s) /\ s >= outQ[i].size

\* Inductive invariant strengthened with `~deferredResized` and final effective
\* size tracking `poolSize`.
ResizeOrderInv ==
    /\ TypeOK
    /\ ~deferredResized
    /\ ResizeBeforeUpcall
    /\ SizeAfter(allocatorSize, outQ, Len(outQ), poolSize)

\* Liveness: every parked demand is eventually retried and its queue drained.
ResizeOrderFinality ==
    \A d \in Demands : (d \in pending) ~> (d \notin pending /\ d \notin toRetry /\ outQ = <<>>)

\* Reachability witnesses (each must be violated under the design).
NoGrowth == ~grew
NoRetryUpcall == ~retried
NoDelivered == ~delivered

=============================================================================
