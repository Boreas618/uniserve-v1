--------------------------- MODULE MC_Gate ---------------------------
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
MCMaxDepth == 2
=============================================================================
