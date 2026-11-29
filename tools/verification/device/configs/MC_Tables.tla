------------------------------ MODULE MC_Tables -----------------------------
(* One stream steps and writes a device table entry over one unit the pool *)
(* gives back and grows again: give-back, grow and the stamps that order   *)
(* them after the steps that read the entry.                               *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, r1, none, nounit, g1, u1, e1

MCStreams == {s1}
MCRanks == {r1}
MCRanges == {g1}
MCDirect == {}
MCUnits == {u1}
MCEntries == {e1}
MCEntryStream == [e \in MCEntries |-> s1]
=============================================================================
