---------------------------- MODULE PlaneWitness ----------------------------
(* Reachability: each formula states that a behaviour of the design never  *)
(* happens, and TLC must report it violated, which shows the safety        *)
(* properties are not met by a model that cannot reach the behaviour.      *)
EXTENDS PlaneSafety

Decoded(q, i, way) == phase[q] = "decode" /\ i \in ItemsOf(q) /\ via[q][i] = way

(* Each path delivers a full page, and read delivers an unkeyed item.       *)
NoEarlyTransfer == ~\E q \in Requests : \E i \in Full[q] : Decoded(q, i, "follow") /\ fill[q][i] = "ok"
NoAbandon == ~\E q \in Requests : noFollow[q]
NoRead == ~\E q \in Requests : \E i \in Items : Decoded(q, i, "read") /\ fill[q][i] = "ok"
NoPullHost == ~\E q \in Requests : \E i \in Items : Decoded(q, i, "pull_host") /\ fill[q][i] = "ok"
NoPullStore == ~\E q \in Requests : \E i \in Items : Decoded(q, i, "pull_store") /\ fill[q][i] = "ok"
NoUnkeyedRead == ~\E q \in Requests : \E i \in Unkeyed : Decoded(q, i, "read") /\ fill[q][i] = "ok"

(* A pull the directory's stale account chose misses and is computed.       *)
NoStaleMiss ==
    ~\E q \in Requests : \E i \in Items :
        (Decoded(q, i, "pull_host") \/ Decoded(q, i, "pull_store")) /\ fill[q][i] = "redone"

(* A read whose lease expired before its acknowledgement is computed.       *)
NoExpiredRead == ~\E q \in Requests : \E i \in Items : Decoded(q, i, "read") /\ fill[q][i] = "redone"

(* A handoff between replicas of two seeds decodes: the decode computed     *)
(* what the prefill's pages would have given.                               *)
NoSeedMix == ~\E q \in Requests : phase[q] = "decode" /\ ps[q] # ds[q]

(* A request decodes on a replica whose role no longer takes decodes.       *)
NoRoleDrain == ~\E q \in Requests : phase[q] = "decode" /\ ~Decodes(role[rd[q]])

(* A request reuses its prefill's cached page of an earlier request.        *)
NoReuse == ~\E q \in Requests : pstate[q] # "none" /\ \E i \in Full[q] : \E r \in Requests :
                r # q /\ pf[r][i] = pf[q][i] /\ pf[q][i] # NONE /\ pstate[r] # "none"
(* A follow or a read between replicas of two layouts delivers a page: the  *)
(* decode's ranks gathered their heads from the prefill's.                  *)
NoReshard ==
    ~\E q \in Requests : \E i \in Items :
        (Decoded(q, i, "follow") \/ Decoded(q, i, "read")) /\ fill[q][i] = "ok"
            /\ ReplicaLayout[rp[q]] # ReplicaLayout[rd[q]]

(* A hybrid model's live state reaches the decode by each of its paths: as  *)
(* a snapshot read with the handoff, or computed by the decode.             *)
NoStateRead == ~\E q \in Requests : Decoded(q, "state", "read") /\ fill[q]["state"] = "ok"
NoStateComputed == ~\E q \in Requests : Decoded(q, "state", "compute") /\ fill[q]["state"] = "redone"

(* A handoff chosen after the prefill's lease passed decodes: the decode     *)
(* computed the full pages a read would have carried, between replicas of    *)
(* one seed.                                                                 *)
NoLapsedHold ==
    ~\E q \in Requests : phase[q] = "decode" /\ ps[q] = ds[q] /\ \E i \in Full[q] : via[q][i] = "compute"
=============================================================================
