--------------------------- MODULE MC_GateLive ---------------------------
(* Finite-depth (`MCMaxDepth = 1`) liveness configuration for Part 4 of
   `GraphLease.tla`: verifies `GateProgress` (unconditional serving / Tier 2
   Side A progress and full wait/scope progress under serving gaps
   `[]<>~DrShouldDeferB`) alongside all gate safety invariants across all five
   lock ranks, both `GroupHold` modes, and strict-priority deferral. *)
EXTENDS GraphLease, TLC

CONSTANTS t1, t2

MCEnableLease == FALSE
MCEnableLifecycle == FALSE
MCEnableCapture == FALSE
MCEnableGate == TRUE

MCRanges == {}
MCGraphs == {}
MCMaxReplays == 0
MCMaxMaps == 0

MCBuckets == {}
MCMaxGen == 2
MCRunners == {}
MCWorkerBuckets == {}
MCCaptureGens == {}
MCThreads == {t1, t2}
MCMaxDepth == 1
=============================================================================
