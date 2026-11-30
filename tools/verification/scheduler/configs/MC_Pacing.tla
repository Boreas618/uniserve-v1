------------------------------ MODULE MC_Pacing ------------------------------
(* Four device blocks offered to a host tier under a 3-block copy_budget,  *)
(* max wave size 2, and queue depth 1: exercises multi-wave pacing,        *)
(* partial async Copy + Finish, coalesced carriers, and deferred eviction  *)
(* behind in-flight stores.                                                *)
EXTENDS StorePacingProps

MCKeyOrder == <<"k1", "k2", "k3", "k4">>
=============================================================================
