--------------------------- MODULE StorageFinality ---------------------------
(***************************************************************************)
(* S7 Task finality, under `Fairness`: every task the server holds ends,    *)
(* whether its Transfer Server copies it whole, it is cancelled or its      *)
(* deadline falls due, or its Transfer Server is lost.                      *)
(***************************************************************************)
EXTENDS DeviceStorage

TaskFinality == \A t \in Tasks : task[t].st \in {"run", "lost", "orphan"} ~> task[t].st = "done"
=============================================================================
