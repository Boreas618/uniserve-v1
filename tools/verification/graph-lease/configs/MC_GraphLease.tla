--------------------------- MODULE MC_GraphLease ---------------------------
EXTENDS GraphLease, TLC

CONSTANTS r1, r2, g1, g2

MCEnableLease == TRUE
MCEnableLifecycle == FALSE
MCEnableCapture == FALSE
MCEnableGate == FALSE

MCRanges == {r1, r2}
MCGraphs == {g1, g2}
MCMaxReplays == 2
MCMaxMaps == 1

MCBuckets == {}
MCMaxGen == 2
MCRunners == {}
MCWorkerBuckets == {}
MCCaptureGens == {}
MCThreads == {}
MCMaxDepth == 1
=============================================================================
