---------------------------- MODULE MC_Reclaim ----------------------------
EXTENDS DeviceReclaim, TLC

MC_Gpus == {"g1"}
MC_Epochs == {"e1", "e2"}
MC_EpochRank == ("e1" :> 1) @@ ("e2" :> 2)
MC_Owners == {"p1", "p2"}
MC_OwnerEpoch == ("p1" :> "e1") @@ ("p2" :> "e2")
MC_Reqs == {"r1"}
MC_Room == ("g1" :> 2)
MC_MaxAsk == 2
=============================================================================
