----------------------------- MODULE DrainWave ------------------------------
(* Single-wave full-concurrency lending drain in `core/src/serving/{mod,     *)
(* ops,ops/drain,ops/end}.rs`.                                               *)
(*                                                                           *)
(* When `Input::Drain { deadline: Some(dl), lend: TRUE, fallback: Some(fb),  *)
(* wave_limit: Some(usize::MAX) }` arrives and `now >= dl` (before `fb`),    *)
(* `Serving::lend_due` lends every eligible running request concurrently in  *)
(* one wave (`WaveLimit == Cardinality(Reqs)`). Any request not yet lent     *)
(* continues decoding (`StepDecode`) with zero pause. Each                   *)
(* `Input::LendReturned { request }` frees its slot and increments           *)
(* `wave_done`. When `now >= fb`, `FallbackDrain` lends every remaining      *)
(* running request at once so drain completion is guaranteed even if a       *)
(* successor stalls (`DrainFinality`). Arena expansion                       *)
(* (`allows_arena_expansion()`) is strictly forbidden while `cordoned = TRUE`*)
(* (`NoExpandDuringDrain`), and `Input::Uncordon` clears all drain/wave      *)
(* state and restores every held request (`UncordonRestores`).               *)
(*                                                                           *)
(* Hazards switched on by name in `Hazards`:                                 *)
(*   - `DoubleLend`: `LendWave` omits the `st[r] = "run" /\ r \notin         *)
(*     waveActive` guard, permitting the same request to be lent twice.      *)
(*   - `FallbackEarly`: `FallbackDrain` omits `now >= fallback`, firing      *)
(*     hard fallback before its deadline (`DeadlineFallbackSafe`).           *)
(*   - `ExpandDuringDrain`: `TryExpand` omits `~cordoned`.                   *)
(*   - `NoDeadlineFallback`: `FallbackDrain` is disabled when `now >= fb`,   *)
(*     breaking `DrainFinality` if wave returns stop arriving.               *)
EXTENDS Integers, FiniteSets

CONSTANTS
    Reqs,       \* finite set of running request ids (e.g. 1..4)
    MaxTime,    \* maximum discrete clock tick (>= 3)
    Hazards     \* active hazard names ({} for the design)

On(hz) == hz \in Hazards
NONE == -1

VARIABLES
    cordoned,              \* whether drain is active (`Serving::cordoned`)
    lend,                  \* whether this drain lends (`Serving::lend`)
    deadline,              \* drain deadline (`NONE` or `0..MaxTime`)
    fallback,              \* hard fallback deadline (`NONE` or `0..MaxTime`)
    now,                   \* current clock (`0..MaxTime`)
    st,                    \* [Reqs -> {"run", "held", "lent", "ended"}]
    waveActive,            \* SUBSET Reqs: in-flight rolling-wave lends
    waveDone,              \* Nat: completed wave returns in this drain
    lentInDrain,           \* [Reqs -> Nat]: times lent in current drain episode
    expandedWhileCordoned, \* history flag: expansion occurred while cordoned
    fallbackTriggered,     \* history flag: hard fallback fired in current drain
    uncordoned,            \* witness: at least one Uncordon occurred
    fullWaveReached,       \* witness: single wave lent all requests with waveDone = 0
    peerDecoded            \* witness: a peer decoded while a wave lend stood

vars == <<cordoned, lend, deadline, fallback, now, st, waveActive, waveDone,
          lentInDrain, expandedWhileCordoned, fallbackTriggered,
          uncordoned, fullWaveReached, peerDecoded>>

WaveLimit == Cardinality(Reqs)

AllDrained == \A r \in Reqs : st[r] \in {"lent", "ended"}

Init ==
    /\ cordoned = FALSE
    /\ lend = FALSE
    /\ deadline = NONE
    /\ fallback = NONE
    /\ now = 0
    /\ st = [r \in Reqs |-> "run"]
    /\ waveActive = {}
    /\ waveDone = 0
    /\ lentInDrain = [r \in Reqs |-> 0]
    /\ expandedWhileCordoned = FALSE
    /\ fallbackTriggered = FALSE
    /\ uncordoned = FALSE
    /\ fullWaveReached = FALSE
    /\ peerDecoded = FALSE

\* `Input::Drain { deadline: Some(dl), lend: TRUE, fallback: Some(fb), wave_limit: Some(usize::MAX) }`
StartDrain(dl, fb) ==
    /\ ~cordoned
    /\ dl \in now..MaxTime
    /\ fb \in (dl + 1)..MaxTime
    /\ \E r \in Reqs : st[r] = "run"
    /\ cordoned' = TRUE
    /\ lend' = TRUE
    /\ deadline' = dl
    /\ fallback' = fb
    /\ waveActive' = {}
    /\ waveDone' = 0
    /\ lentInDrain' = [r \in Reqs |-> 0]
    /\ fallbackTriggered' = FALSE
    /\ UNCHANGED <<now, st, expandedWhileCordoned,
                   uncordoned, fullWaveReached, peerDecoded>>

\* A running peer continues decoding uninterrupted while other requests are
\* lent in-flight.
StepDecode(r) ==
    /\ r \in Reqs
    /\ st[r] = "run"
    /\ peerDecoded' = (peerDecoded \/ (waveActive # {}))
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, st, waveActive,
                   waveDone, lentInDrain, expandedWhileCordoned,
                   fallbackTriggered, uncordoned, fullWaveReached>>

\* `Serving::advance_wave` lends eligible running requests concurrently in a
\* single wave (`WaveLimit == Cardinality(Reqs)`).
LendWave(r) ==
    /\ cordoned
    /\ lend
    /\ deadline # NONE
    /\ now >= deadline
    /\ fallback # NONE
    /\ now < fallback
    /\ r \in Reqs
    /\ IF On("DoubleLend")
       THEN st[r] \in {"run", "held"}
       ELSE st[r] = "run" /\ r \notin waveActive
    /\ Cardinality(waveActive) < WaveLimit
    /\ st' = [st EXCEPT ![r] = "held"]
    /\ waveActive' = waveActive \cup {r}
    /\ lentInDrain' = [lentInDrain EXCEPT ![r] = @ + 1]
    /\ fullWaveReached' = (fullWaveReached \/ (waveDone = 0 /\ (waveActive \cup {r}) = Reqs))
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, waveDone,
                   expandedWhileCordoned, fallbackTriggered,
                   uncordoned, peerDecoded>>

\* `Input::LendReturned { request }`: successor finished importing `r`; free
\* its slot, remove from `waveActive`, and increment `waveDone`.
LendReturned(r) ==
    /\ cordoned
    /\ lend
    /\ r \in Reqs
    /\ st[r] = "held"
    /\ st' = [st EXCEPT ![r] = "lent"]
    /\ waveActive' = waveActive \ {r}
    /\ waveDone' = IF r \in waveActive THEN waveDone + 1 ELSE waveDone
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, lentInDrain,
                   expandedWhileCordoned, fallbackTriggered,
                   uncordoned, fullWaveReached, peerDecoded>>

\* A request finishes naturally or cancels (`Serving::end`), removing itself
\* from `waveActive` without incrementing `waveDone`.
EndRequest(r) ==
    /\ r \in Reqs
    /\ st[r] = "run"
    /\ st' = [st EXCEPT ![r] = "ended"]
    /\ waveActive' = waveActive \ {r}
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, waveDone,
                   lentInDrain, expandedWhileCordoned, fallbackTriggered,
                   uncordoned, fullWaveReached, peerDecoded>>

\* Hard fallback deadline (`now >= fallback`): lend every remaining running
\* request at once and clear `waveActive`.
FallbackDrain ==
    /\ ~On("NoDeadlineFallback")
    /\ cordoned
    /\ lend
    /\ deadline # NONE
    /\ now >= deadline
    /\ fallback # NONE
    /\ IF On("FallbackEarly") THEN TRUE ELSE now >= fallback
    /\ \E r \in Reqs : st[r] = "run"
    /\ st' = [r \in Reqs |-> IF st[r] = "run" THEN "held" ELSE st[r]]
    /\ lentInDrain' = [r \in Reqs |-> IF st[r] = "run" THEN lentInDrain[r] + 1 ELSE lentInDrain[r]]
    /\ fallbackTriggered' = TRUE
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, waveActive, waveDone,
                   expandedWhileCordoned, uncordoned, fullWaveReached, peerDecoded>>

\* Discrete clock advance.
Tick ==
    /\ now < MaxTime
    /\ now' = now + 1
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, st, waveActive, waveDone,
                   lentInDrain, expandedWhileCordoned, fallbackTriggered,
                   uncordoned, fullWaveReached, peerDecoded>>

\* Arena expansion attempt (`Serving::allows_arena_expansion()`).
TryExpand ==
    /\ IF On("ExpandDuringDrain") THEN TRUE ELSE ~cordoned
    /\ expandedWhileCordoned' = (expandedWhileCordoned \/ cordoned)
    /\ UNCHANGED <<cordoned, lend, deadline, fallback, now, st, waveActive,
                   waveDone, lentInDrain, fallbackTriggered,
                   uncordoned, fullWaveReached, peerDecoded>>

\* `Input::Uncordon`: rollback/abort drain, clearing wave state and restoring
\* held requests back to running.
Uncordon ==
    /\ cordoned
    /\ cordoned' = FALSE
    /\ lend' = FALSE
    /\ deadline' = NONE
    /\ fallback' = NONE
    /\ waveActive' = {}
    /\ waveDone' = 0
    /\ lentInDrain' = [r \in Reqs |-> 0]
    /\ fallbackTriggered' = FALSE
    /\ st' = [r \in Reqs |-> IF st[r] = "held" THEN "run" ELSE st[r]]
    /\ uncordoned' = TRUE
    /\ UNCHANGED <<now, expandedWhileCordoned, fullWaveReached, peerDecoded>>

Next ==
    \/ \E dl \in 0..MaxTime, fb \in 0..MaxTime : StartDrain(dl, fb)
    \/ \E r \in Reqs : StepDecode(r) \/ LendWave(r) \/ LendReturned(r) \/ EndRequest(r)
    \/ FallbackDrain
    \/ Tick
    \/ TryExpand
    \/ Uncordon

Spec == Init /\ [][Next]_vars

\* Symmetry-free fairness for liveness: clock advances to fallback, fallback
\* fires once reached, and every held lend eventually returns (no Uncordon
\* required for finality).
FairSpec ==
    /\ Spec
    /\ WF_vars(Tick)
    /\ WF_vars(FallbackDrain)
    /\ \A r \in Reqs : WF_vars(LendReturned(r))

=============================================================================
