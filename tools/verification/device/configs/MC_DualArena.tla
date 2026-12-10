---------------------------- MODULE MC_DualArena ----------------------------
(* Single stream, one direct read-only alias range (`ro1`), and one unmapped
   guard-page range (`g1`): exhaustive TLC check of `NoWriteToReadOnlyAlias`
   and `GuardPageIsolation`, their 2 hazards, and non-vacuity witness
   `NoReadOnlyRead`. *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, r1, none, nounit, ro1, g1

MCStreams == {s1}
MCRanks == {r1}
MCRanges == {ro1, g1}
MCDirect == {ro1, g1}
MCReadOnly == {ro1}
MCGuard == {g1}
MCEntryStream == <<>>
=============================================================================
