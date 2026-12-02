---- MODULE BankTransferBuggy ----
EXTENDS Naturals

VARIABLES alice, bob

Init ==
    /\ alice = 1000000000
    /\ bob = 1000000000

\* Bug: deducts 1 extra fee from alice without crediting bob, breaking conservation!
BuggyTransferAtoB ==
    \E amt \in 1..1000000000 :
        /\ alice >= amt
        /\ alice' = alice - amt
        /\ bob' = bob + amt - 1

TransferBtoA ==
    \E amt \in 1..1000000000 :
        /\ bob >= amt
        /\ bob' = bob - amt
        /\ alice' = alice + amt

Next ==
    \/ BuggyTransferAtoB
    \/ TransferBtoA

ConservationInv ==
    alice + bob = 2000000000

====
