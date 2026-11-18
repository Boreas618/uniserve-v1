------------------------- MODULE SchedulerObservation -------------------------
(***************************************************************************)
(* What one step of the scheduler states of itself, and the properties of  *)
(* the scheduler's model that a step alone decides. The model states its   *)
(* steps as these observations (`SchedulerSafety`), and the step trace the *)
(* scheduler writes (`engine::scheduler::steps`) is read into the same     *)
(* records and checked with the same operators (`SchedulerTrace`).         *)
(*                                                                         *)
(* An observation `o` is a record: `ready`, the running requests ready and *)
(* with room when the step began choosing its work; `answered`, 1 when the *)
(* policy decided the step (a policy that faulted decided nothing, and its *)
(* step is rolled back or fails); `formed`, the batches it formed; and     *)
(* `regions`, per region of the queue pair, `avail` (the units the step's  *)
(* allocations could take), `word` (the buffer pool's `available` word as  *)
(* read), `stale` (1 while the region's view is stale) and `fulls` (the    *)
(* `Full` answers read in the step since the last answer that gave blocks  *)
(* there).                                                                 *)
(***************************************************************************)
EXTENDS Naturals, Sequences

\* S2. A step that finds a request ready and with room, and whose policy decided it, forms a
\* batch.
ObsBatched(o) == o.ready > 0 /\ o.answered = 1 => o.formed > 0

\* S3. A `Full` leaves its region's view stale, and a stale view counts no unit beyond the
\* buffer pool's word.
ObsFullStale(o) == \A i \in 1..Len(o.regions) : o.regions[i].fulls > 0 => o.regions[i].stale = 1
ObsAgrees(o) == \A i \in 1..Len(o.regions) : o.regions[i].stale = 1 => o.regions[i].avail <= o.regions[i].word

ObsStep(o) == ObsBatched(o) /\ ObsFullStale(o) /\ ObsAgrees(o)
=============================================================================
