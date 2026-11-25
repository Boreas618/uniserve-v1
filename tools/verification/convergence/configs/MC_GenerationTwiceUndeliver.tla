--------------------- MODULE MC_GenerationTwiceUndeliver ---------------------
(* `MC_GenerationTwice` whose first world's engine may miss a command (one  *)
(* fault): an update may end without its last command reaching the engine, *)
(* which then holds that update's generation preparing, prepared or on     *)
(* trial when the next update's prepare comes. The engine takes the        *)
(* prepare (`PrepareTaken`), and the next update takes the loss of the     *)
(* earlier update's command as nothing of its own: the end names the       *)
(* update of the command it lost.                                          *)
EXTENDS MC_GenerationTwice
=============================================================================
