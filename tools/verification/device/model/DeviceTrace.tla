---------------------------- MODULE DeviceTrace -----------------------------
(***************************************************************************)
(* A run of `DeviceModel` as one behaviour of `Device.tla`: the inputs the *)
(* memory trace check gave the Rust machine (`device-verify --steps`), one *)
(* step each. A step the Rust machine took is the model's action with its  *)
(* parameters; a step it refused is one the model cannot take, and leaves  *)
(* the state as it was. A step that is neither stops the behaviour short   *)
(* of its end, which TLC reports as a deadlock; reaching the end violates  *)
(* `Unfinished`, which is the check's success.                            *)
(***************************************************************************)
EXTENDS Device, TLC

CONSTANT Steps   \* the inputs, in order, each a record of the fields below

VARIABLE i       \* the next step

Act(st) ==
    CASE st.a = "issue"   -> Issue(st.s, st.r, st.b, st.x, st.w, st.f, st.m, st.l, st.E)
      [] st.a = "record"  -> Record(st.s)
      [] st.a = "wait"    -> Wait(st.s, st.p)
      [] st.a = "pass"    -> Pass(st.s)
      [] st.a = "lose"    -> Lose(st.s)
      [] st.a = "observe" -> Observe(st.p)
      [] st.a = "report"  -> Report(st.r, st.b)
      [] st.a = "grant"   -> Grant(st.x)
      [] st.a = "return"  -> Return(st.l)
      [] st.a = "map"     -> Map(st.x)
      [] st.a = "release" -> Release(st.x)
      [] st.a = "unmap"   -> Unmap(st.x)
      [] st.a = "place"   -> Place(st.x)
      [] st.a = "remap"   -> Remap(st.x)
      [] st.a = "entry"   -> SetEntry(st.e, st.u)
      [] st.a = "giveback" -> GiveBack(st.u)
      [] st.a = "grow"    -> Grow(st.u)

TraceInit == Init /\ i = 1

TraceNext ==
    /\ i <= Len(Steps)
    /\ IF Steps[i].refused
          THEN ~ENABLED Act(Steps[i]) /\ UNCHANGED vars
          ELSE Act(Steps[i])
    /\ i' = i + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, i>>

Unfinished == i <= Len(Steps)
=============================================================================
