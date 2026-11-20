-------------------------- MODULE MC_FinalityCross --------------------------
(* MC_Cross with one device unit and no symmetry, under the fairness of    *)
(* KvFinality, for P4's CrossingFinality and ImportFinality: MC_Cross      *)
(* itself (48,448,667 distinct states, 581,384,004 graph nodes) is beyond  *)
(* TLC's strong-fairness check.                                            *)
EXTENDS MC_Cross, KvFinality
=============================================================================
