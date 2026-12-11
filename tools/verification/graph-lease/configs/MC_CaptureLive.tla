-------------------------- MODULE MC_CaptureLive --------------------------
(* Two-generation (`MCCaptureGens = {1, 2}`) symmetry-free liveness
   configuration for Part 3 (`CaptureCoordinator`) of `GraphLease.tla`:
   verifies `RenewEventually` and `DrainedEventually` under `FairSpec`
   alongside all capture safety invariants (`NoStaleInstallAfterCancel`,
   `NoStaleColdStash`, `NoUnmapWhileCaptureHoldsLease`, and
   `RenewPreemptsColdCapture`). Full three-generation safety, hazards, and
   non-vacuity witnesses are verified by `MC_Capture`. *)
EXTENDS GraphLease, TLC

CONSTANTS r0, b1

MCEnableLease == FALSE
MCEnableLifecycle == FALSE
MCEnableCapture == TRUE
MCEnableGate == FALSE

MCRanges == {}
MCGraphs == {}
MCMaxReplays == 0
MCMaxMaps == 0

MCBuckets == {}
MCMaxGen == 2
MCRunners == {r0}
MCWorkerBuckets == {b1}
MCCaptureGens == {1, 2}
MCThreads == {}
MCMaxDepth == 1
=============================================================================
