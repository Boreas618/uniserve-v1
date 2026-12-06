--------------------------- MODULE MC_Lifecycle ---------------------------
EXTENDS GraphLease, TLC

CONSTANTS b1, b2

MCEnableLease == FALSE
MCEnableLifecycle == TRUE
MCEnableCapture == FALSE
MCEnableGate == FALSE

MCRanges == {}
MCGraphs == {}
MCMaxReplays == 0
MCMaxMaps == 0

MCBuckets == {b1, b2}
MCMaxGen == 3
MCRunners == {}
MCWorkerBuckets == {}
MCCaptureGens == {}
MCThreads == {}
MCMaxDepth == 1
=============================================================================
