---------------------------- MODULE MC_Leadership ----------------------------
(* Two nodes and three revisions: any change may name either node first,   *)
(* so the leadership passes to the member and the old leader ends; either  *)
(* daemon crashes and starts again at any step, the handover's included;   *)
(* the target may refuse the handed state; every end of the changes'       *)
(* updates and pruning, as `MC_Revisions`.                                  *)
EXTENDS LeadershipWitness
=============================================================================
