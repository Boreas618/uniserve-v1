------------------------- MODULE MC_DualPoolRelocate -------------------------
(* Exhaustive TLC configuration for the page relocation of `DualPool.tla`: the pool's own
   actions (`PoolSpec`, without the expansion policy, which changes no pool variable) with the
   pages steps place and the launches they issue (`Traffic = TRUE`), over `Cap = 3` handles so a
   side can map an owned handle above a borrowed one and relocate it into the hole. *)
EXTENDS DualPool, TLC
=============================================================================
