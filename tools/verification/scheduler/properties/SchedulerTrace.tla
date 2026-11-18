---------------------------- MODULE SchedulerTrace ----------------------------
(***************************************************************************)
(* Step traces of the scheduler checked against its model: every step a    *)
(* trace records satisfies the model's step properties                     *)
(* (`SchedulerObservation`). `Traces` is a sequence of traces, each the    *)
(* sequence of one scheduler's steps, which `scripts/steps.py` writes into *)
(* modules of their own; a step is a tuple `<<ready, answered, formed,     *)
(* regions>>` with a region `<<avail, word, stale, fulls>>`, which `Obs`   *)
(* reads as an observation. `Bad` names each step that breaks a property   *)
(* by its trace and its place there, and is printed.                       *)
(***************************************************************************)
EXTENDS SchedulerObservation, Naturals, Sequences, TLC

CONSTANT Traces

Obs(t) == [ready |-> t[1], answered |-> t[2], formed |-> t[3],
           regions |-> [i \in 1..Len(t[4]) |->
                           [avail |-> t[4][i][1], word |-> t[4][i][2],
                            stale |-> t[4][i][3], fulls |-> t[4][i][4]]]]

Bad == UNION {{<<n, j>> : j \in {k \in 1..Len(Traces[n]) : ~ObsStep(Obs(Traces[n][k]))}} :
              n \in 1..Len(Traces)}

ASSUME PrintT(<<"bad", Bad>>)
ASSUME Bad = {}

VARIABLE checked
Init == checked = TRUE
Next == UNCHANGED checked
=============================================================================
