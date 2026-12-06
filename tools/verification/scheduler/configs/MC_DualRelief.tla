---------------------------- MODULE MC_DualRelief ----------------------------
(* Two prefills (`p1` with 0 rw pages, `p2` with 2 rw pages) and one decode *)
(* continuation (`d1` with 1 rw page) sharing a dual-arena `[rw, ro]` group *)
(* with 2 unheld prefix blocks in `ro`. Checks safety, symmetry-free        *)
(* liveness `DecodeProgress`, witnesses, and all five 1A-4 hazards.         *)
EXTENDS DualArenaReliefProps

MCIsDecode == [r \in {"p1", "p2", "d1"} |-> r = "d1"]
MCInitHeldRw == [r \in {"p1", "p2", "d1"} |-> IF r = "p1" THEN 0 ELSE IF r = "p2" THEN 2 ELSE 1]
=============================================================================
