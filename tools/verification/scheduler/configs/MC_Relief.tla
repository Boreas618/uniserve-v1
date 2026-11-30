------------------------------ MODULE MC_Relief ------------------------------
(* Three concurrent requests sharing a full device cache with three unheld *)
(* prefix blocks: concurrent shortages trigger multi-chunk eviction,       *)
(* credit surplus evictions across the wave without false preemption, and  *)
(* exercise yielding preemption and readmission when pressure exceeds      *)
(* unheld blocks.                                                          *)
EXTENDS ShortageReliefProps

MCOrder == <<"r1", "r2", "r3">>
MCBlockOrder == <<"b1", "b2", "b3">>
MCHeld == [r \in {"r1", "r2", "r3"} |-> 2]
MCLack == [r \in {"r1", "r2", "r3"} |-> IF r = "r3" THEN 1 ELSE 2]
=============================================================================
