------------------------------ MODULE MC_Lease ------------------------------
(* Two streams of one rank and one direct range: leases, unmaps, mapping again and in-place     *)
(* backing replacement with work in flight.                                                      *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, s2, r1, none, nounit, d1

MCStreams == {s1, s2}
MCRanks == {r1}
MCRanges == {d1}
MCDirect == {d1}
MCEntryStream == <<>>

Sym == Permutations(MCStreams)
=============================================================================
