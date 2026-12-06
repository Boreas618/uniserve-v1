---------------------------- MODULE DeviceSafety ----------------------------
(***************************************************************************)
(* Safety properties of the device interface.                              *)
(*                                                                         *)
(* What the device does (the outcomes every rule exists for):              *)
(* - NoUnmappedUse: a use the device has not passed names a range that is  *)
(*   mapped, by the mapping it was issued under, and whose backing was not *)
(*   replaced in place since it was issued (no unmapped, reissued or       *)
(*   remapped address under work in flight).                               *)
(* - ReportCovers: every use of a batch a rank reported ended has been     *)
(*   passed by the device (a reported end is a device end).                *)
(* - NoRace: of two uses on two streams that touch one range, one writing, *)
(*   the later one passes only after the earlier one.                      *)
(* - NoUninitRead: a read the device passed read bytes a write that fills *)
(*   the range, of the same mapping or placement, wrote before it (its    *)
(*   source, passed).                                                      *)
(*                                                                         *)
(* - NoStaleEntry: the device never passed a step over a device-table    *)
(*   entry that named a unit given back, or mapped again since the entry   *)
(*   was written.                                                          *)
(*                                                                         *)
(* The rules as state properties (stronger; the machine keeps them):       *)
(* - Truth: the host knows ended only what the device passed.              *)
(* - CompletionRule: every use of a reported batch was observed.           *)
(* - LeaseRule: a use of a direct range that has not ended holds a live    *)
(*   lease of the mapping it was issued under, and a live lease's range    *)
(*   is mapped by that mapping.                                            *)
(***************************************************************************)
EXTENDS Device

TypeOK ==
    /\ items \in [Streams -> Seq(Item)]
    /\ passed \in [Streams -> Nat]
    /\ lost \subseteq Streams
    /\ uses \in Seq(Use)
    /\ points \in Seq(Point)
    /\ horizon \in [Streams -> [Streams -> Nat]]
    /\ observed \in [Streams -> Nat]
    /\ reported \in [Ranks -> 0..MaxBatch]
    /\ leases \in Seq(Lease)
    /\ mapping \in [Ranges -> {"free", "owned", "retiring"}]
    /\ epoch \in [Ranges -> 0..MaxEpoch]
    /\ written \in [Ranges -> Nat]
    /\ held \in [Units -> BOOLEAN]
    /\ grown \in [Units -> 0..MaxGrow]
    /\ tbl \in [Entries -> Slot]
    /\ dtbl \in [Entries -> Slot]
    /\ twrites \in Seq(TableWrite)
    /\ stamp \in [Units -> Nat]
    /\ fault \in BOOLEAN
    /\ remapped \in [Ranges -> Nat]
    /\ \A s \in Streams : passed[s] <= Len(items[s])

NoUnmappedUse ==
    \A u \in UseIds :
        (uses[u].range \in Direct /\ ~UsePassed(u))
            => /\ mapping[uses[u].range] # "free"
               /\ epoch[uses[u].range] = uses[u].epoch
               /\ u > remapped[uses[u].range]

ReportCovers ==
    \A u \in UseIds :
        (uses[u].rank # NoRank /\ uses[u].batch <= reported[uses[u].rank]) => UsePassed(u)

NoRace ==
    \A a, b \in UseIds :
        (a < b /\ Conflict(a, b) /\ UsePassed(b)) => UsePassed(a)

NoUninitRead ==
    \A u \in UseIds :
        (~uses[u].write /\ UsePassed(u))
            => LET w == uses[u].source
               IN /\ w \in UseIds
                  /\ uses[w].write /\ uses[w].fill
                  /\ uses[w].range = uses[u].range
                  /\ uses[w].epoch = uses[u].epoch
                  /\ UsePassed(w)

NoStaleEntry == ~fault

NoWriteToReadOnlyAlias ==
    \A u \in UseIds : uses[u].range \in ReadOnly => ~uses[u].write

GuardPageIsolation ==
    /\ \A x \in Guard : mapping[x] = "free"
    /\ \A u \in UseIds : uses[u].range \notin Guard

NoTableOverwriteWhileLeased ==
    \A r, u \in UseIds :
        (r < u /\ uses[u].range \in TableSlot /\ uses[u].range = uses[r].range
         /\ uses[u].write /\ uses[r].lease # uses[u].lease)
            => UsePassed(r)

Truth == \A t \in Streams : observed[t] <= passed[t]

CompletionRule ==
    \A u \in UseIds :
        (uses[u].rank # NoRank /\ uses[u].batch <= reported[uses[u].rank]) => Ended(u)

LeaseRule ==
    /\ \A u \in UseIds :
          uses[u].range \in Direct =>
             /\ uses[u].lease \in LeaseIds
             /\ leases[uses[u].lease].range = uses[u].range
             /\ leases[uses[u].lease].epoch = uses[u].epoch
             /\ Ended(u) \/ leases[uses[u].lease].live
    /\ \A l \in LeaseIds :
          leases[l].live => /\ mapping[leases[l].range] # "free"
                            /\ epoch[leases[l].range] = leases[l].epoch

Device ==
    /\ NoUnmappedUse
    /\ ReportCovers
    /\ NoRace
    /\ NoUninitRead
    /\ NoStaleEntry
    /\ NoWriteToReadOnlyAlias
    /\ GuardPageIsolation
    /\ NoTableOverwriteWhileLeased
Rules == Truth /\ CompletionRule /\ LeaseRule

=============================================================================
