--------------------------- MODULE MC_PacingSmall ---------------------------
(* Two device blocks where one block exceeds `CopyBudget` (`BlockBytes = 3`, *)
(* `CopyBudget = 2`): verifies that `FlushStores` still admits one block     *)
(* when `inFlightBytes = 0` so progress never deadlocks while staying within *)
(* `BudgetCap = Max(BlockBytes, CopyBudget)`.                                *)
EXTENDS StorePacingProps

MCKeyOrder == <<"k1", "k2">>
=============================================================================
