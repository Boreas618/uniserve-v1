--------------------------- MODULE MC_Capture ---------------------------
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
MCCaptureGens == {1, 2, 3}
MCThreads == {}
MCMaxDepth == 1
=============================================================================
