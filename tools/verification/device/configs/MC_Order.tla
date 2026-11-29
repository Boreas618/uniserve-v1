------------------------------ MODULE MC_Order ------------------------------
(* Two streams of one rank and one page: completion, order, waits, moves and sticky loss. *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, s2, r1, none, nounit, g1

MCStreams == {s1, s2}
MCRanks == {r1}
MCRanges == {g1}
MCDirect == {}
MCEntryStream == <<>>

Sym == Permutations(MCStreams)
=============================================================================
