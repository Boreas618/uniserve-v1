------------------------- MODULE MC_ApalacheProbe --------------------------
(* The non-vacuity of MC_Apalache's IndInit: NoCopy states that no copy is *)
(* in flight, which Apalache must report violated by a state of IndInit.   *)
EXTENDS MC_Apalache

NoCopy == xfers = {}
=============================================================================
