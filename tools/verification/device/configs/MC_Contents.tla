------------------------------ MODULE MC_Contents ------------------------------
(* Two streams of one rank and one page placed twice: contents, reads after writes, stale bytes. *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, s2, r1, none, nounit, g1

MCStreams == {s1, s2}
MCRanks == {r1}
MCRanges == {g1}
MCDirect == {}
MCEntryStream == <<>>

Sym == Permutations(MCStreams)
=============================================================================
