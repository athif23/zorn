---- MODULE ParallelWorkers ----
\* 6 concurrent workers doing local multi-stage work before entering a critical section.
\* Ideal benchmark for Partial-Order Reduction (POR): local work steps are invisible to MutexInv.
CONSTANTS W

VARIABLES stage, inCS, lockHeld

Init ==
    /\ stage = [w \in W |-> "idle"]
    /\ inCS = [w \in W |-> FALSE]
    /\ lockHeld = FALSE

StartWork(w) ==
    /\ stage[w] = "idle"
    /\ stage' = [stage EXCEPT ![w] = "prep"]
    /\ UNCHANGED <<inCS, lockHeld>>

FinishPrep(w) ==
    /\ stage[w] = "prep"
    /\ stage' = [stage EXCEPT ![w] = "ready"]
    /\ UNCHANGED <<inCS, lockHeld>>

EnterCS(w) ==
    /\ stage[w] = "ready"
    /\ ~lockHeld
    /\ lockHeld' = TRUE
    /\ inCS' = [inCS EXCEPT ![w] = TRUE]
    /\ stage' = [stage EXCEPT ![w] = "done"]

ExitCS(w) ==
    /\ inCS[w]
    /\ lockHeld' = FALSE
    /\ inCS' = [inCS EXCEPT ![w] = FALSE]
    /\ stage' = [stage EXCEPT ![w] = "idle"]

Next ==
    \E w \in W :
        \/ StartWork(w)
        \/ FinishPrep(w)
        \/ EnterCS(w)
        \/ ExitCS(w)

MutexInv ==
    \A w1 \in W : \A w2 \in W :
        (inCS[w1] /\ inCS[w2]) => (w1 = w2)

====
