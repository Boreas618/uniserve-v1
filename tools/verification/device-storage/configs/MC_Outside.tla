---------------------------- MODULE MC_Outside ------------------------------
(* Outside-quota sanitizer cap and disconnect cleanup: one process of one   *)
(* deployment states a limit, reserves an item inside its quota and the     *)
(* sanitizer item outside it at one or two bytes, sets/clears the outside   *)
(* cap, calibrates GPU room, disconnects, and hands over across a restart.  *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, w, g1
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == w :> "ro"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
