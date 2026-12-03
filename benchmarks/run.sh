#!/usr/bin/env sh
set -eu

ZORN="./target/release/zorn"
SPECS="benchmarks/specs"

echo "=== DieHard (optimal 6-step trace) ==="
"$ZORN" check "$SPECS/DieHard.tla" "$SPECS/DieHard.cfg" --int-width 8 || true

echo "=== MissionariesAndCannibals (optimal 11-step trace) ==="
"$ZORN" check "$SPECS/MissionariesAndCannibals.tla" "$SPECS/MissionariesAndCannibals.cfg" --int-width 8 || true

echo "=== Peterson (42 states) ==="
"$ZORN" check "$SPECS/Peterson.tla" "$SPECS/Peterson_NoRef.cfg" --int-width 8 -workers auto

echo "=== TwoPhaseCommit 6-RM (50,816 states) ==="
"$ZORN" check examples/two_phase_commit.tla examples/two_phase_commit_6rm.cfg -workers auto --no-por

echo "=== TwoPhaseCommit 7-RM (296,448 states) ==="
"$ZORN" check examples/two_phase_commit.tla "$SPECS/two_phase_commit_7rm.cfg" -workers auto --no-por

echo "=== EWD840 N=7 (172,286 states + WF liveness) ==="
"$ZORN" check "$SPECS/EWD840.tla" "$SPECS/EWD840_N7.cfg" --int-width 8 -workers auto

echo "=== EWD840 N=8 (786,942 states + WF liveness) ==="
"$ZORN" check "$SPECS/EWD840.tla" "$SPECS/EWD840_N8.cfg" --int-width 8 -workers auto

echo "=== EWD840 N=8 (--low-mem safety) ==="
"$ZORN" check "$SPECS/EWD840.tla" "$SPECS/EWD840_N8.cfg" --int-width 8 -workers auto --low-mem --no-liveness

echo "=== DiningPhilosophers N=9 (1,332 states + 9 SF liveness) ==="
"$ZORN" check "$SPECS/DiningPhilosophers.tla" "$SPECS/DiningPhilosophers_N9.cfg" --int-width 8 -workers auto

echo "=== DiningPhilosophers N=11 (6,382 states + 11 SF liveness) ==="
"$ZORN" check "$SPECS/DiningPhilosophers.tla" "$SPECS/DiningPhilosophers_N11.cfg" --int-width 8 -workers auto
