---------------------------- MODULE MC_DualArena ----------------------------
(* Single stream, one read-only alias range (`ro1`), one unmapped guard-page
   range (`g1`), and one hardware write-protected `TableRing` slot (`t1`):
   exhaustive TLC check of `NoWriteToReadOnlyAlias`, `GuardPageIsolation`,
   and `NoTableOverwriteWhileLeased`, their 3 hazards, and non-vacuity witness
   `NoTableRewriteAfterReturn`. *)
EXTENDS DeviceWitness, TLC

CONSTANTS s1, r1, none, nounit, ro1, g1, t1

MCStreams == {s1}
MCRanks == {r1}
MCRanges == {ro1, g1, t1}
MCDirect == {g1, t1}
MCReadOnly == {ro1}
MCGuard == {g1}
MCTableSlot == {t1}
MCEntryStream == <<>>
=============================================================================
