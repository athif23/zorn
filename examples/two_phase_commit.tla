---- MODULE TwoPhaseCommit ----
\* Classic Two-Phase Commit protocol scaled to 16 Resource Managers in .cfg
CONSTANTS RM

VARIABLES rmState, tmState, tmPrepared, msgPrepared, msgCommit, msgAbort

Init ==
    /\ rmState = [r \in RM |-> "working"]
    /\ tmState = "init"
    /\ tmPrepared = [r \in RM |-> FALSE]
    /\ msgPrepared = [r \in RM |-> FALSE]
    /\ msgCommit = FALSE
    /\ msgAbort = FALSE

TMRcvPrepared(r) ==
    /\ tmState = "init"
    /\ msgPrepared[r]
    /\ tmPrepared' = [tmPrepared EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<rmState, tmState, msgPrepared, msgCommit, msgAbort>>

TMCommit ==
    /\ tmState = "init"
    /\ \A r \in RM : tmPrepared[r]
    /\ tmState' = "committed"
    /\ msgCommit' = TRUE
    /\ UNCHANGED <<rmState, tmPrepared, msgPrepared, msgAbort>>

TMAbort ==
    /\ tmState = "init"
    /\ tmState' = "aborted"
    /\ msgAbort' = TRUE
    /\ UNCHANGED <<rmState, tmPrepared, msgPrepared, msgCommit>>

RMPrepare(r) ==
    /\ rmState[r] = "working"
    /\ rmState' = [rmState EXCEPT ![r] = "prepared"]
    /\ msgPrepared' = [msgPrepared EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<tmState, tmPrepared, msgCommit, msgAbort>>

RMChooseToAbort(r) ==
    /\ rmState[r] = "working"
    /\ rmState' = [rmState EXCEPT ![r] = "aborted"]
    /\ UNCHANGED <<tmState, tmPrepared, msgPrepared, msgCommit, msgAbort>>

RMRcvCommitMsg(r) ==
    /\ msgCommit
    /\ rmState' = [rmState EXCEPT ![r] = "committed"]
    /\ UNCHANGED <<tmState, tmPrepared, msgPrepared, msgCommit, msgAbort>>

RMRcvAbortMsg(r) ==
    /\ msgAbort
    /\ rmState' = [rmState EXCEPT ![r] = "aborted"]
    /\ UNCHANGED <<tmState, tmPrepared, msgPrepared, msgCommit, msgAbort>>

Next ==
    \/ TMCommit
    \/ TMAbort
    \/ \E r \in RM :
        \/ TMRcvPrepared(r)
        \/ RMPrepare(r)
        \/ RMChooseToAbort(r)
        \/ RMRcvCommitMsg(r)
        \/ RMRcvAbortMsg(r)

TCConsistent ==
    \A r1 \in RM : \A r2 \in RM :
        ~(rmState[r1] = "aborted" /\ rmState[r2] = "committed")

====
