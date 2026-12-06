--------------------------- MODULE DrainWaveProps ---------------------------
EXTENDS DrainWave

TypeOK ==
    /\ cordoned \in BOOLEAN
    /\ lend \in BOOLEAN
    /\ deadline \in (0..MaxTime) \cup {NONE}
    /\ fallback \in (0..MaxTime) \cup {NONE}
    /\ now \in 0..MaxTime
    /\ st \in [Reqs -> {"run", "held", "lent", "ended"}]
    /\ waveActive \subseteq Reqs
    /\ waveDone \in Nat
    /\ lentInDrain \in [Reqs -> Nat]
    /\ expandedWhileCordoned \in BOOLEAN
    /\ fallbackTriggered \in BOOLEAN
    /\ uncordoned \in BOOLEAN
    /\ wave2Reached \in BOOLEAN
    /\ peerDecoded \in BOOLEAN

\* No request is lent more than once in a drain episode.
LendAtMostOnce ==
    \A r \in Reqs : lentInDrain[r] <= 1

\* Before the hard fallback deadline, active rolling-wave concurrency never
\* exceeds `WaveLimit` (`W = 1` for Wave 1 seed, `W = 2` for Waves 2+).
WaveWidthBound ==
    (cordoned /\ lend /\ fallback # NONE /\ now < fallback) =>
        Cardinality(waveActive) <= WaveLimit

\* Arena expansion never runs while cordoned for drain.
NoExpandDuringDrain ==
    ~expandedWhileCordoned

\* Once hard fallback fires, `now >= fallback` and no running request remains.
DeadlineFallbackSafe ==
    fallbackTriggered =>
        (cordoned /\ fallback # NONE /\ now >= fallback /\ \A r \in Reqs : st[r] # "run")

\* When uncordoned, all wave state is empty and no request remains held.
UncordonRestores ==
    ~cordoned =>
        (waveActive = {} /\ waveDone = 0 /\ ~fallbackTriggered /\ \A r \in Reqs : st[r] # "held")

\* Strengthened inductive invariant for TLAPS unbounded safety proof.
DrainWaveIndInv ==
    /\ TypeOK
    /\ LendAtMostOnce
    /\ WaveWidthBound
    /\ NoExpandDuringDrain
    /\ DeadlineFallbackSafe
    /\ UncordonRestores
    /\ \A r \in Reqs : (st[r] = "run" => lentInDrain[r] = 0)
    /\ \A r \in waveActive : st[r] = "held"
    /\ cordoned => (deadline # NONE /\ fallback # NONE /\ deadline < fallback)

\* Symmetry-free liveness: every lending drain either completes draining all
\* requests or is uncordoned.
DrainFinality ==
    (cordoned /\ lend) ~> (AllDrained \/ ~cordoned)

Progress == DrainFinality

\* Reachability witnesses (each must be violated under the design).
NoWave2 == ~wave2Reached
NoPeerDecode == ~peerDecoded
NoFallback == ~fallbackTriggered
NoUncordon == ~uncordoned
NoAllDrained == ~AllDrained

=============================================================================
