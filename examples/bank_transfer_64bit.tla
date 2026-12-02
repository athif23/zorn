---- MODULE BankTransfer64 ----
EXTENDS Naturals

VARIABLES alice, bob

Init ==
    /\ alice = 1000000000
    /\ bob = 1000000000

TransferAtoB ==
    \E amt \in 1..1000000000 :
        /\ alice >= amt
        /\ alice' = alice - amt
        /\ bob' = bob + amt

TransferBtoA ==
    \E amt \in 1..1000000000 :
        /\ bob >= amt
        /\ bob' = bob - amt
        /\ alice' = alice + amt

Next ==
    \/ TransferAtoB
    \/ TransferBtoA

ConservationInv ==
    alice + bob = 2000000000

====
