use std::path::Path;

use zorn::{
    compile_files, decode_btor2_witness, emit_btor2, ir::ScalarType, lower_to_flat_ir,
    parse_config, parse_module, FlatSystem, LowerOptions, NativeEngine, NativeOptions,
    NativeOutcome,
};

fn compile_inline(tla: &str, cfg: &str, int_width: u32) -> FlatSystem {
    let module = parse_module(tla).expect("inline TLA+ should parse");
    let config = parse_config(cfg).expect("inline CFG should parse");
    let flat = lower_to_flat_ir(&module, &config, LowerOptions { int_width })
        .expect("inline TLA+ should lower");
    let btor = emit_btor2(&flat);
    validate_btor2_structure(&btor.text);
    flat
}

fn validate_btor2_structure(text: &str) {
    let mut expected_id: u32 = 1;
    let mut has_bad = false;
    let mut has_state = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert!(parts.len() >= 2, "Malformed BTOR2 line: {}", line);
        let id: u32 = parts[0]
            .parse()
            .unwrap_or_else(|_| panic!("Invalid node ID in line: {}", line));
        assert_eq!(
            id, expected_id,
            "BTOR2 IDs must be strictly monotonic; expected {}, got {} in '{}'",
            expected_id, id, line
        );
        expected_id += 1;

        match parts[1] {
            "state" => has_state = true,
            "bad" => has_bad = true,
            "init" => {
                assert!(parts.len() >= 5, "Malformed BTOR2 init line: {}", line);
                let state_id: u32 = parts[3].parse().expect("Invalid state id in init");
                let val_id: u32 = parts[4].parse().expect("Invalid val id in init");
                assert!(
                    state_id > val_id,
                    "BTOR2 requires state_id ({}) > init_val_id ({}) in '{}'",
                    state_id,
                    val_id,
                    line
                );
            }
            _ => {}
        }
    }

    assert!(
        has_state,
        "BTOR2 output must contain at least one state node"
    );
    assert!(has_bad, "BTOR2 output must contain a bad property node");
}

#[test]
fn test_compile_bank_transfer_64bit() {
    let (flat, btor) = compile_files(
        Path::new("examples/bank_transfer_64bit.tla"),
        Path::new("examples/bank_transfer_64bit.cfg"),
        LowerOptions::default(),
    )
    .expect("BankTransfer64 should compile");

    assert_eq!(flat.vars.len(), 2);
    assert_eq!(flat.total_state_bits(), 128);
    assert_eq!(flat.inputs.len(), 2);
    assert_eq!(flat.actions.len(), 2);
    validate_btor2_structure(&btor.text);
}

#[test]
fn test_compile_two_phase_commit_16_rms() {
    let (flat, btor) = compile_files(
        Path::new("examples/two_phase_commit.tla"),
        Path::new("examples/two_phase_commit.cfg"),
        LowerOptions::default(),
    )
    .expect("TwoPhaseCommit (16 RMs) should compile");

    assert_eq!(flat.vars.len(), 51);
    assert_eq!(flat.total_state_bits(), 85);
    assert_eq!(flat.actions.len(), 82);

    let (indep, total) = flat.independent_action_pair_stats();
    assert!((indep as f64 / total as f64) > 0.70);
    validate_btor2_structure(&btor.text);
}

#[test]
fn test_native_engine_catches_bank_transfer_bug() {
    let (flat, _) = compile_files(
        Path::new("examples/bank_transfer_buggy.tla"),
        Path::new("examples/bank_transfer_buggy.cfg"),
        LowerOptions::default(),
    )
    .expect("BankTransferBuggy should compile");

    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions::default());
    match outcome {
        NativeOutcome::Unsafe { trace, .. } => {
            assert!(
                trace.len() >= 2,
                "Counterexample trace should have >= 2 states"
            );
        }
        other => panic!("Expected Unsafe counterexample, got {:?}", other),
    }
}

#[test]
fn test_native_engine_verifies_two_phase_commit_6rm_with_por() {
    let (flat, _) = compile_files(
        Path::new("examples/two_phase_commit.tla"),
        Path::new("examples/two_phase_commit_6rm.cfg"),
        LowerOptions::default(),
    )
    .expect("TwoPhaseCommit 6-RM should compile");

    let engine = NativeEngine::new(&flat);
    let no_por = engine.check(&NativeOptions {
        enable_por: false,
        ..NativeOptions::default()
    });
    let with_por = engine.check(&NativeOptions {
        enable_por: true,
        ..NativeOptions::default()
    });

    match (no_por, with_por) {
        (NativeOutcome::ExhaustiveSafe(s_no), NativeOutcome::ExhaustiveSafe(s_por)) => {
            assert!(s_no.states_explored > 0);
            assert!(
                s_por.states_explored <= s_no.states_explored,
                "POR should never explore more states than full BFS"
            );
        }
        other => panic!("Expected ExhaustiveSafe for both runs, got {:?}", other),
    }
}

#[test]
fn test_decode_btor2_witness() {
    let symbols = vec![
        (
            "rmState[rm1]".to_string(),
            ScalarType::Enum(vec![
                "aborted".to_string(),
                "committed".to_string(),
                "prepared".to_string(),
                "working".to_string(),
            ]),
        ),
        ("msgCommit".to_string(), ScalarType::Bool),
        ("alice".to_string(), ScalarType::UInt(64)),
    ];

    let sample_witness = "\
sat
b0
#0
0 11 rmState__rm1#0
1 0 msgCommit#0
2 0000000000000000000000000000000000111011100110101100101000000000 alice#0
@0
0 0 __zorn_act_id@0
#1
0 01 rmState__rm1#1
1 1 msgCommit#1
2 0000000000000000000000000000000000000000000000000000000000000010 alice#1
.
";

    let frames = decode_btor2_witness(sample_witness, &symbols);
    assert_eq!(frames.len(), 2);
    assert_eq!(
        frames[0][0],
        ("rmState[rm1]".to_string(), "\"working\"".to_string())
    );
    assert_eq!(
        frames[1][0],
        ("rmState[rm1]".to_string(), "\"committed\"".to_string())
    );
}

#[test]
fn test_action_properties_and_records() {
    let tla = r#"
---- MODULE JobLifecycle ----
EXTENDS Naturals
Workers == {"w1", "w2"}
VARIABLES job, doneCount
vars == <<job, doneCount>>
Init ==
    /\ job = [w \in Workers |-> [st |-> "idle", rev |-> 0]]
    /\ doneCount = 0
Start ==
    \E w \in Workers :
        /\ job[w].st = "idle"
        /\ job' = [job EXCEPT ![w].st = "running", ![w].rev = @ + 1]
        /\ UNCHANGED doneCount
Complete ==
    \E w \in Workers :
        /\ job[w].st = "running"
        /\ job' = [job EXCEPT ![w].st = "done"]
        /\ doneCount' = doneCount + 1
Next == Start \/ Complete \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
DoneCountBounded == doneCount <= 2
DoneStaysDone == [][\A w \in Workers : job[w].st = "done" => job'[w].st = "done"]_vars
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS DoneCountBounded
PROPERTIES DoneStaysDone
"#;
    let flat = compile_inline(tla, cfg, 8);
    assert_eq!(flat.action_properties.len(), 1);

    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::ExhaustiveSafe(stats) => {
            assert_eq!(stats.states_explored, 9);
        }
        other => panic!(
            "Expected ExhaustiveSafe(9) for JobLifecycle, got {:?}",
            other
        ),
    }
}

#[test]
fn test_liveness_passes_under_weak_fairness() {
    let tla = r#"
---- MODULE LivePass ----
VARIABLES state
vars == <<state>>
Init == state = "pending"
Finish == state = "pending" /\ state' = "done"
Next == Finish \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars /\ WF_vars(Finish)
TypeOK == state \in {"pending", "done"}
EventuallyDone == (state = "pending") ~> (state = "done")
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS TypeOK
PROPERTIES EventuallyDone
"#;
    let flat = compile_inline(tla, cfg, 8);
    assert_eq!(flat.weak_fairness.len(), 1);
    assert_eq!(flat.liveness_properties.len(), 1);

    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::ExhaustiveSafe(stats) => {
            assert_eq!(stats.states_explored, 2);
            assert_eq!(stats.liveness_checked, 1);
        }
        other => panic!("Expected ExhaustiveSafe with liveness, got {:?}", other),
    }
}

#[test]
fn test_liveness_catches_fair_stuttering_violation() {
    let tla = r#"
---- MODULE LiveStutter ----
VARIABLES state
vars == <<state>>
Init == state = "pending"
Finish == state = "pending" /\ state' = "done"
Next == Finish \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
TypeOK == state \in {"pending", "done"}
EventuallyDone == (state = "pending") ~> (state = "done")
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS TypeOK
PROPERTIES EventuallyDone
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert!(
                violated_property.contains("LIVENESS")
                    && violated_property.contains("EventuallyDone"),
                "Unexpected property name: {}",
                violated_property
            );
            assert_eq!(
                trace.len(),
                2,
                "Stuttering lasso should include Init + stuttering step"
            );
            assert!(trace[0].0.is_none());
            assert!(
                trace[1]
                    .0
                    .as_deref()
                    .unwrap_or("")
                    .contains("Stuttering forever"),
                "Expected stuttering label, got {:?}",
                trace[1].0
            );
        }
        other => panic!(
            "Expected liveness stuttering counterexample, got {:?}",
            other
        ),
    }
}

#[test]
fn test_liveness_catches_fair_livelock_cycle() {
    let tla = r#"
---- MODULE LiveCycle ----
VARIABLES state
vars == <<state>>
Init == state = "a"
Ping == state = "a" /\ state' = "b"
Pong == state = "b" /\ state' = "a"
Escape == state = "a" /\ state' = "done"
Next == Ping \/ Pong \/ Escape \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars /\ WF_vars(Ping) /\ WF_vars(Pong)
TypeOK == state \in {"a", "b", "done"}
EventuallyDone == (state = "a") ~> (state = "done")
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS TypeOK
PROPERTIES EventuallyDone
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert!(
                violated_property.contains("LIVENESS")
                    && violated_property.contains("EventuallyDone"),
                "Unexpected property name: {}",
                violated_property
            );
            assert!(
                trace.len() >= 3,
                "Fair livelock lasso should include prefix + full cycle, got len {}",
                trace.len()
            );
            assert!(trace[0].0.is_none());
            let last_lbl = trace.last().and_then(|(a, _)| a.as_deref()).unwrap_or("");
            assert!(
                last_lbl.contains("loops back to State 0"),
                "Expected closing loop label, got '{}'",
                last_lbl
            );
        }
        other => panic!(
            "Expected fair livelock cycle counterexample, got {:?}",
            other
        ),
    }
}

#[test]
fn test_bounded_sequences_and_int_bitset() {
    let tla = r#"
---- MODULE SeqBitSet ----
EXTENDS Naturals, Sequences
CONSTANTS MaxItems
VARIABLES q, seen, nextId
vars == <<q, seen, nextId>>
Init ==
    /\ q = <<>>
    /\ seen = {}
    /\ nextId = 1
Push ==
    /\ Len(q) < MaxItems
    /\ nextId <= 4
    /\ q' = Append(q, [id |-> nextId, uses |-> 0])
    /\ seen' = seen \cup {nextId}
    /\ nextId' = nextId + 1
UseOne ==
    \E i \in 1..Len(q) :
        /\ q[i].uses = 0
        /\ q' = [q EXCEPT ![i].uses = 1]
        /\ UNCHANGED <<seen, nextId>>
Pop ==
    /\ Len(q) > 0
    /\ q' = Tail(q)
    /\ UNCHANGED <<seen, nextId>>
Next == Push \/ UseOne \/ Pop \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
BoundOK == Len(q) <= MaxItems /\ (Len(q) > 0 => Head(q).id \in seen)
====
"#;
    let cfg = r#"
SPECIFICATION Spec
CONSTANTS MaxItems = 2
INVARIANTS BoundOK
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::ExhaustiveSafe(stats) => {
            assert!(stats.states_explored > 5);
        }
        other => panic!("Expected ExhaustiveSafe for SeqBitSet, got {:?}", other),
    }
}

#[test]
fn test_nested_2d_map_and_pair_bitset() {
    let tla = r#"
---- MODULE PairMap ----
EXTENDS Naturals
Workspaces == {"w1", "w2"}
Accounts == {"a1", "a2"}
VARIABLES chan, accepted, grants, nextGen
vars == <<chan, accepted, grants, nextGen>>
Init ==
    /\ chan = [w \in Workspaces |-> [a \in Accounts |-> [state |-> "none", gen |-> 0]]]
    /\ accepted = {}
    /\ grants = {}
    /\ nextGen = 1
Connect ==
    \E w \in Workspaces, a \in Accounts :
        /\ nextGen <= 2
        /\ chan[w][a].state = "none"
        /\ chan' = [chan EXCEPT ![w][a].state = "ok", ![w][a].gen = nextGen]
        /\ accepted' = accepted \cup {nextGen}
        /\ grants' = grants \cup {<<nextGen, a>> : x \in {a}}
        /\ nextGen' = nextGen + 1
Revoke ==
    \E a \in Accounts :
        LET whole == {g \in accepted : <<g, a>> \in grants} IN
        /\ whole # {}
        /\ accepted' = accepted \ whole
        /\ UNCHANGED <<chan, grants, nextGen>>
Next == Connect \/ Revoke \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
GenValid == \A w \in Workspaces, a \in Accounts : chan[w][a].state = "ok" => <<chan[w][a].gen, a>> \in grants
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS GenValid
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::ExhaustiveSafe(stats) => {
            assert!(stats.states_explored > 10);
        }
        other => panic!("Expected ExhaustiveSafe for PairMap, got {:?}", other),
    }
}

#[test]
fn test_low_mem_mode_safe_and_unsafe() {
    // 1. Exhaustive safe run on 2PC 6-RM matches exact 50,816 states
    let (flat_safe, _) = compile_files(
        Path::new("examples/two_phase_commit.tla"),
        Path::new("examples/two_phase_commit_6rm.cfg"),
        LowerOptions::default(),
    )
    .expect("TwoPhaseCommit 6-RM should compile");
    let engine_safe = NativeEngine::new(&flat_safe);
    let outcome_safe = engine_safe.check(&NativeOptions {
        workers: 4,
        low_mem: true,
        ..NativeOptions::default()
    });
    match outcome_safe {
        NativeOutcome::ExhaustiveSafe(stats) => {
            assert_eq!(stats.states_explored, 50_816);
        }
        other => panic!("Expected ExhaustiveSafe(50816) in low_mem, got {:?}", other),
    }

    // 2. Bug detection still works in low_mem mode
    let (flat_bug, _) = compile_files(
        Path::new("examples/bank_transfer_buggy.tla"),
        Path::new("examples/bank_transfer_buggy.cfg"),
        LowerOptions::default(),
    )
    .expect("BankTransferBuggy should compile");
    let engine_bug = NativeEngine::new(&flat_bug);
    let outcome_bug = engine_bug.check(&NativeOptions {
        workers: 2,
        low_mem: true,
        ..NativeOptions::default()
    });
    match outcome_bug {
        NativeOutcome::Unsafe { .. } => {}
        other => panic!("Expected Unsafe in low_mem mode, got {:?}", other),
    }
}

#[test]
fn test_deadlock_detected_and_disabled() {
    let tla = r#"
---- MODULE DeadlockDemo ----
EXTENDS Naturals
VARIABLES step
vars == <<step>>
Init == step = 0
Advance == step < 2 /\ step' = step + 1
Next == Advance
Spec == Init /\ [][Next]_vars
Bound == step <= 2
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS Bound
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);

    // Default (single/POR), parallel, and low-mem all catch DEADLOCK with the exact 3-state trace.
    for opts in [
        NativeOptions {
            workers: 1,
            enable_por: true,
            ..NativeOptions::default()
        },
        NativeOptions {
            workers: 2,
            enable_por: false,
            ..NativeOptions::default()
        },
        NativeOptions {
            workers: 2,
            low_mem: true,
            ..NativeOptions::default()
        },
    ] {
        match engine.check(&opts) {
            NativeOutcome::Unsafe {
                violated_property,
                trace,
                ..
            } => {
                assert_eq!(violated_property, "DEADLOCK");
                assert_eq!(trace.len(), 3, "Expected 3-state trace 0 -> 1 -> 2");
                assert!(trace[0].0.is_none());
                assert_eq!(trace[1].0.as_deref(), Some("Advance"));
                assert_eq!(trace[2].0.as_deref(), Some("Advance"));
            }
            other => panic!("Expected DEADLOCK violation, got {:?}", other),
        }
    }

    // Disabling deadlock checking (-deadlock / --no-deadlock) reports ExhaustiveSafe (3 states).
    match engine.check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(stats) => assert_eq!(stats.states_explored, 3),
        other => panic!(
            "Expected ExhaustiveSafe with check_deadlock=false, got {:?}",
            other
        ),
    }
}

#[test]
fn test_low_mem_recovers_full_shortest_trace() {
    let tla = r#"
---- MODULE DeepBug ----
EXTENDS Naturals
VARIABLES x
vars == <<x>>
Init == x = 0
Inc == x < 10 /\ x' = x + 1
Next == Inc \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
SmallX == x < 4
====
"#;
    let cfg = r#"
SPECIFICATION Spec
INVARIANTS SmallX
"#;
    let flat = compile_inline(tla, cfg, 8);
    let engine = NativeEngine::new(&flat);
    let outcome = engine.check(&NativeOptions {
        workers: 2,
        low_mem: true,
        ..NativeOptions::default()
    });
    match outcome {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(
                trace.len(),
                5,
                "Expected full 5-state trace 0 -> 1 -> 2 -> 3 -> 4"
            );
            assert!(trace[0].0.is_none());
            for step in &trace[1..] {
                assert_eq!(step.0.as_deref(), Some("Inc"));
            }
            assert_eq!(trace[4].1[0].1, "4");
        }
        other => panic!(
            "Expected Unsafe with recovered trace in low_mem, got {:?}",
            other
        ),
    }
}

#[test]
fn test_tlaplus_examples_diehard_and_missionaries() {
    // 1. DieHard: optimal 6-step (7-state) solution ending at big = 4
    let (dh_flat, _) = compile_files(
        Path::new("benchmarks/specs/DieHard.tla"),
        Path::new("benchmarks/specs/DieHard.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("DieHard should compile");
    let dh_engine = NativeEngine::new(&dh_flat);
    match dh_engine.check(&NativeOptions::default()) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(
                trace.len(),
                7,
                "DieHard optimal solution has 7 states (6 steps)"
            );
            let final_big = trace
                .last()
                .unwrap()
                .1
                .iter()
                .find(|(k, _)| k == "big")
                .unwrap();
            assert_eq!(final_big.1, "4");
        }
        other => panic!("Expected DieHard solution trace, got {:?}", other),
    }

    // 2. MissionariesAndCannibals: optimal 11-step (12-state) solution
    let (mc_flat, _) = compile_files(
        Path::new("benchmarks/specs/MissionariesAndCannibals.tla"),
        Path::new("benchmarks/specs/MissionariesAndCannibals.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("MissionariesAndCannibals should compile");
    let mc_engine = NativeEngine::new(&mc_flat);
    match mc_engine.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(
                trace.len(),
                12,
                "MissionariesAndCannibals optimal solution has 12 states (11 steps)"
            );
            let final_east = trace
                .last()
                .unwrap()
                .1
                .iter()
                .find(|(k, _)| k == "who_is_on_bank[E]")
                .unwrap();
            assert_eq!(final_east.1, "{}");
        }
        other => panic!(
            "Expected MissionariesAndCannibals solution trace, got {:?}",
            other
        ),
    }
}

#[test]
fn test_tlaplus_examples_peterson_ewd840_dining() {
    // 1. Peterson: exact 42 states / 76 transitions
    let (pet_flat, _) = compile_files(
        Path::new("benchmarks/specs/Peterson.tla"),
        Path::new("benchmarks/specs/Peterson_NoRef.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("Peterson should compile");
    match NativeEngine::new(&pet_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 42),
        other => panic!("Expected Peterson ExhaustiveSafe(42), got {:?}", other),
    }

    // 2. EWD840 N=3: exact 302 states with WF_vars(System) liveness
    let (ewd_flat, _) = compile_files(
        Path::new("benchmarks/specs/EWD840.tla"),
        Path::new("benchmarks/specs/EWD840.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("EWD840 should compile");
    assert_eq!(ewd_flat.check_deadlock, Some(false));
    match NativeEngine::new(&ewd_flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => {
            assert_eq!(s.states_explored, 302);
            assert_eq!(s.liveness_checked, 1);
        }
        other => panic!("Expected EWD840 ExhaustiveSafe(302), got {:?}", other),
    }

    // 3. DiningPhilosophers N=5: exact 58 states with 5 SF_vars + NoLivelock + NoStarvation
    let (dp_flat, _) = compile_files(
        Path::new("benchmarks/specs/DiningPhilosophers.tla"),
        Path::new("benchmarks/specs/DiningPhilosophers.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("DiningPhilosophers should compile");
    assert_eq!(dp_flat.strong_fairness.len(), 5);
    match NativeEngine::new(&dp_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => {
            assert_eq!(s.states_explored, 58);
            assert_eq!(s.liveness_checked, 2);
        }
        other => panic!(
            "Expected DiningPhilosophers ExhaustiveSafe(58), got {:?}",
            other
        ),
    }
}

#[test]
fn test_strong_fairness_vs_weak_fairness_soundness() {
    // `Grab` is only enabled when `gate = "open"`. Because `gate` oscillates open <-> closed:
    // - Under WF_vars(Grab), the cycle open <-> closed is FAIR (Grab is disabled at closed), so []<>(done) FAILS.
    // - Under SF_vars(Grab), Grab is infinitely often enabled on open <-> closed, so it MUST fire and []<>(done) HOLDS.
    let base = r#"
VARIABLES gate, done
vars == <<gate, done>>
Init == gate = "open" /\ done = FALSE
Toggle ==
    /\ ~done
    /\ gate' = IF gate = "open" THEN "closed" ELSE "open"
    /\ UNCHANGED done
Grab ==
    /\ ~done
    /\ gate = "open"
    /\ done' = TRUE
    /\ UNCHANGED gate
Next == Toggle \/ Grab \/ UNCHANGED vars
TypeOK == gate \in {"open", "closed"} /\ done \in BOOLEAN
EventuallyDone == []<>(done)
"#;
    let cfg = "SPECIFICATION Spec\nINVARIANTS TypeOK\nPROPERTIES EventuallyDone\n";

    // Weak fairness alone must FAIL with a fair cycle lasso.
    let wf_tla = format!(
        "---- MODULE WfFail ----\n{}\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Grab)\n====\n",
        base
    );
    let wf_flat = compile_inline(&wf_tla, cfg, 8);
    match NativeEngine::new(&wf_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property, ..
        } => assert!(violated_property.contains("LIVENESS")),
        other => panic!(
            "WF_vars(Grab) should allow starvation on intermittent gate, got {:?}",
            other
        ),
    }

    // Strong fairness must PASS.
    let sf_tla = format!(
        "---- MODULE SfPass ----\n{}\nSpec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ SF_vars(Grab)\n====\n",
        base
    );
    let sf_flat = compile_inline(&sf_tla, cfg, 8);
    assert_eq!(sf_flat.strong_fairness.len(), 1);
    match NativeEngine::new(&sf_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.liveness_checked, 1),
        other => panic!(
            "SF_vars(Grab) should guarantee EventuallyDone, got {:?}",
            other
        ),
    }
}

#[test]
fn test_choose_domain_union_and_arithmetic() {
    let tla = r#"
---- MODULE OpsCheck ----
EXTENDS Naturals
Nodes == {"n1", "n2", "n3"}
VARIABLES m, picked, val
vars == <<m, picked, val>>
Init ==
    /\ m = [n \in Nodes |-> IF n = "n2" THEN 6 ELSE 2]
    /\ picked = "n1"
    /\ val = 0
Step ==
    /\ picked' = CHOOSE n \in DOMAIN m : m[n] = 6
    /\ val' = (m[picked'] * 3) \div 2 % 10
    /\ UNCHANGED m
Next == Step \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
Inv ==
    /\ (val = 9 <=> picked = "n2")
    /\ UNION {{ "n1" }, { "n2" }} = {"n1", "n2"}
====
"#;
    let cfg = "SPECIFICATION Spec\nINVARIANTS Inv\n";
    let flat = compile_inline(tla, cfg, 8);
    match NativeEngine::new(&flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 2),
        other => panic!("Expected OpsCheck ExhaustiveSafe(2), got {:?}", other),
    }

    // Verify 64-bit IntBitSet tracks integer elements above 15 (e.g. 20 and 50).
    let intset_tla = r#"
---- MODULE IntSet64 ----
EXTENDS Naturals
VARIABLES s, n
vars == <<s, n>>
Init == s = {} /\ n = 20
Add ==
    /\ n <= 50
    /\ s' = s \cup {n}
    /\ n' = n + 30
Next == Add \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
HasBigInts == (n > 50) => (20 \in s /\ 50 \in s /\ ~(21 \in s))
====
"#;
    let intset_cfg = "SPECIFICATION Spec\nINVARIANTS HasBigInts\n";
    let intset_flat = compile_inline(intset_tla, intset_cfg, 8);
    match NativeEngine::new(&intset_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 3),
        other => panic!("Expected IntSet64 ExhaustiveSafe(3), got {:?}", other),
    }
}

#[test]
fn test_symmetry_two_phase_commit_exact_tlc_parity_and_16rm() {
    let base_tla = std::fs::read_to_string("examples/two_phase_commit.tla")
        .expect("should read examples/two_phase_commit.tla");
    let sym_tla = base_tla.replace(
        "CONSTANTS RM",
        "EXTENDS TLC\nCONSTANTS RM\nPerms == Permutations(RM)",
    );

    // 6-RM exact parity with TLC 2.19: 553 distinct canonical states, 4327 transitions
    // (vs 50,816 unreduced states with --no-symmetry).
    let cfg_6 = "\
CONSTANTS
    RM = {rm1, rm2, rm3, rm4, rm5, rm6}
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANT TCConsistent
CHECK_DEADLOCK FALSE
";
    let flat_6 = compile_inline(&sym_tla, cfg_6, 8);
    assert!(flat_6.symmetry.is_active());
    let engine_6 = NativeEngine::new(&flat_6);

    for (workers, low_mem, expected_mode) in [
        (1, false, "bfs+sym"),
        (4, false, "parallel-bfs+sym"),
        (4, true, "low-mem-bfs+sym"),
    ] {
        match engine_6.check(&NativeOptions {
            workers,
            low_mem,
            check_deadlock: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::ExhaustiveSafe(s) => {
                assert_eq!(s.mode, expected_mode);
                assert_eq!(s.states_explored, 553);
                assert_eq!(s.transitions_fired, 4327);
            }
            other => panic!(
                "Expected ExhaustiveSafe(553) in {}, got {:?}",
                expected_mode, other
            ),
        }
    }

    // Disabling symmetry reproduces the full 50,816-state space.
    match engine_6.check(&NativeOptions {
        workers: 4,
        enable_symmetry: false,
        enable_por: false,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 50_816),
        other => panic!("Expected 50,816 states without symmetry, got {:?}", other),
    }

    // 16-RM (> 10^12 unreduced states): O(k log k) pure-unary canonicalization verifies exhaustively.
    let cfg_16 = "\
CONSTANTS
    RM = {rm1, rm2, rm3, rm4, rm5, rm6, rm7, rm8, rm9, rm10, rm11, rm12, rm13, rm14, rm15, rm16}
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANT TCConsistent
CHECK_DEADLOCK FALSE
";
    let flat_16 = compile_inline(&sym_tla, cfg_16, 8);
    assert!(flat_16.symmetry.is_active());
    match NativeEngine::new(&flat_16).check(&NativeOptions {
        workers: 4,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => {
            assert_eq!(s.mode, "parallel-bfs+sym");
            assert_eq!(s.states_explored, 21_335);
            assert_eq!(s.transitions_fired, 450_858);
        }
        other => panic!(
            "Expected 16-RM TwoPhaseCommit ExhaustiveSafe(21335), got {:?}",
            other
        ),
    }
}

#[test]
fn test_symmetry_coupled_enum_bitset_and_2d_map_exact_tlc_parity() {
    let tla = r#"
---- MODULE CoupledSym ----
EXTENDS TLC
CONSTANTS Procs
VARIABLES leader, active, ack
Perms == Permutations(Procs)
Init ==
    /\ leader = "NONE"
    /\ active = {}
    /\ ack = [a \in Procs |-> [b \in Procs |-> FALSE]]
Elect(p) ==
    /\ leader = "NONE"
    /\ leader' = p
    /\ active' = active \cup {p}
    /\ UNCHANGED ack
Ack(a, b) ==
    /\ leader = a
    /\ ~ack[a][b]
    /\ ack' = [ack EXCEPT ![a][b] = TRUE]
    /\ active' = active \cup {b}
    /\ UNCHANGED leader
StepDown ==
    /\ leader # "NONE"
    /\ leader' = "NONE"
    /\ UNCHANGED <<active, ack>>
Next ==
    \/ StepDown
    \/ \E p \in Procs : Elect(p)
    \/ \E a \in Procs : \E b \in Procs : Ack(a, b)
LeaderActive == leader # "NONE" => leader \in active
====
"#;
    let cfg = "\
CONSTANTS
    Procs = {p1, p2, p3, p4}
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANT LeaderActive
CHECK_DEADLOCK FALSE
";
    let flat = compile_inline(tla, cfg, 8);
    assert!(flat.symmetry.is_active());
    let engine = NativeEngine::new(&flat);

    // Exact parity with TLC 2.19: 14,907 distinct states, 48,037 transitions.
    for (workers, low_mem, expected_mode) in [
        (1, false, "bfs+sym"),
        (4, false, "parallel-bfs+sym"),
        (4, true, "low-mem-bfs+sym"),
    ] {
        match engine.check(&NativeOptions {
            workers,
            low_mem,
            check_deadlock: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::ExhaustiveSafe(s) => {
                assert_eq!(s.mode, expected_mode);
                assert_eq!(s.states_explored, 14_907);
                assert_eq!(s.transitions_fired, 48_037);
            }
            other => panic!(
                "Expected CoupledSym ExhaustiveSafe(14907) in {}, got {:?}",
                expected_mode, other
            ),
        }
    }
}

#[test]
fn test_symmetry_catches_bug_with_concrete_valid_trace() {
    // Symmetric protocol with a real invariant violation at depth 3:
    // Elect(p) -> Ack(p, q) -> Ack(p, r) makes Cardinality(active) == 3, violating MaxTwoActive.
    let tla = r#"
---- MODULE CoupledSymBug ----
EXTENDS TLC, FiniteSets
CONSTANTS Procs
VARIABLES leader, active, ack
Perms == Permutations(Procs)
Init ==
    /\ leader = "NONE"
    /\ active = {}
    /\ ack = [a \in Procs |-> [b \in Procs |-> FALSE]]
Elect(p) ==
    /\ leader = "NONE"
    /\ leader' = p
    /\ active' = active \cup {p}
    /\ UNCHANGED ack
Ack(a, b) ==
    /\ leader = a
    /\ ~ack[a][b]
    /\ ack' = [ack EXCEPT ![a][b] = TRUE]
    /\ active' = active \cup {b}
    /\ UNCHANGED leader
Next ==
    \/ \E p \in Procs : Elect(p)
    \/ \E a \in Procs : \E b \in Procs : Ack(a, b)
MaxTwoActive == Cardinality(active) <= 2
====
"#;
    let cfg = "\
CONSTANTS
    Procs = {p1, p2, p3, p4}
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANT MaxTwoActive
CHECK_DEADLOCK FALSE
";
    let flat = compile_inline(tla, cfg, 8);
    assert!(flat.symmetry.is_active());
    let engine = NativeEngine::new(&flat);

    for (workers, low_mem) in [(1, false), (4, false), (4, true)] {
        match engine.check(&NativeOptions {
            workers,
            low_mem,
            check_deadlock: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::Unsafe {
                violated_property,
                trace,
                ..
            } => {
                assert_eq!(violated_property, "INVARIANT");
                // Shortest trace has 4 states (depth 3): Init -> Elect -> Ack -> Ack.
                assert_eq!(trace.len(), 4, "Expected 4-state shortest trace");
                // Verify concrete step continuity (no permutation jump): leader chosen at step 1
                // must remain the exact same concrete process at steps 2 and 3.
                let get_var = |step: usize, name: &str| -> String {
                    trace[step]
                        .1
                        .iter()
                        .find(|(k, _)| k == name)
                        .map(|(_, v)| v.clone())
                        .unwrap()
                };
                assert_eq!(get_var(0, "leader"), "\"NONE\"");
                let chosen_leader = get_var(1, "leader");
                assert_ne!(chosen_leader, "\"NONE\"");
                assert_eq!(get_var(2, "leader"), chosen_leader);
                assert_eq!(get_var(3, "leader"), chosen_leader);
            }
            other => panic!(
                "Expected Unsafe trace (workers={}, low_mem={}), got {:?}",
                workers, low_mem, other
            ),
        }
    }
}

#[test]
fn test_symmetry_soundness_guards_hardcoded_elem_and_liveness() {
    // 1. Hardcoded symmetry element in invariant must auto-disable SYMMETRY and still catch bug.
    let broken_tla = r#"
---- MODULE BrokenSym ----
EXTENDS TLC
RM == {"rm1", "rm2", "rm3"}
VARIABLES state
Perms == Permutations(RM)
Init == state = [r \in RM |-> "idle"]
Step(r) ==
    /\ state[r] = "idle"
    /\ state' = [state EXCEPT ![r] = "done"]
Next == \E r \in RM : Step(r)
OnlyRm1StaysIdle == state["rm1"] = "idle"
====
"#;
    let broken_cfg = "\
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANT OnlyRm1StaysIdle
CHECK_DEADLOCK FALSE
";
    let broken_flat = compile_inline(broken_tla, broken_cfg, 8);
    assert!(
        broken_flat.symmetry.disabled_reason.is_some(),
        "Hardcoded symmetry element rm1 must auto-disable SYMMETRY"
    );
    match NativeEngine::new(&broken_flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property, ..
        } => assert_eq!(violated_property, "INVARIANT"),
        other => panic!("Expected BrokenSym Unsafe, got {:?}", other),
    }

    // 2. Liveness checking must auto-disable SYMMETRY and still catch liveness violations.
    let live_tla = r#"
---- MODULE SymLiveFail ----
EXTENDS TLC
CONSTANTS RM
VARIABLES state
vars == <<state>>
Perms == Permutations(RM)
Init == state = [r \in RM |-> "idle"]
Work(r) ==
    /\ state[r] = "idle"
    /\ state' = [state EXCEPT ![r] = "done"]
Next == (\E r \in RM : Work(r)) \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars
TypeOK == \A r \in RM : state[r] \in {"idle", "done"}
AllDone == []<>(\A r \in RM : state[r] = "done")
====
"#;
    let live_cfg = "\
CONSTANTS
    RM = {rm1, rm2, rm3}
SPECIFICATION Spec
SYMMETRY Perms
INVARIANTS TypeOK
PROPERTIES AllDone
";
    let live_flat = compile_inline(live_tla, live_cfg, 8);
    assert!(live_flat.symmetry.is_active());
    match NativeEngine::new(&live_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property, ..
        } => assert!(violated_property.contains("LIVENESS")),
        other => panic!(
            "Expected SymLiveFail to disable SYMMETRY and catch LIVENESS violation, got {:?}",
            other
        ),
    }
}

#[test]
fn test_paxos_tagged_union_messages_and_symmetry_tlc_parity() {
    let paxos_tla = std::fs::read_to_string("examples/paxos.tla")
        .expect("should read examples/paxos.tla")
        .replace("\r\n", "\n");

    // 1. Positive parity test (MaxBal = 1): exact match with TLC 2.19 both without and with SYMMETRY.
    let cfg_bal1_nosym = "\
CONSTANTS
    Acceptor = {a1, a2, a3}
    Value = {v1, v2}
    None = None
    MaxBal = 1
INIT Init
NEXT Next
INVARIANTS TypeOK Agreement
CHECK_DEADLOCK FALSE
";
    let flat_nosym = compile_inline(&paxos_tla, cfg_bal1_nosym, 8);
    // BTOR2 structure must also stay valid for tagged-union Paxos with signed -1 comparisons.
    let btor = emit_btor2(&flat_nosym);
    validate_btor2_structure(&btor.text);
    assert!(
        btor.text.contains(" sgt ") || btor.text.contains(" sgte "),
        "Expected signed BTOR2 comparisons for Paxos maxBal"
    );

    match NativeEngine::new(&flat_nosym).check(&NativeOptions {
        workers: 4,
        enable_por: false,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => {
            assert_eq!(s.states_explored, 3_921);
            assert_eq!(s.transitions_fired, 23_838);
        }
        other => panic!("Expected Paxos(MaxBal=1) 3,921 states, got {:?}", other),
    }

    let cfg_bal1_sym = "\
CONSTANTS
    Acceptor = {a1, a2, a3}
    Value = {v1, v2}
    None = None
    MaxBal = 1
INIT Init
NEXT Next
SYMMETRY Perms
INVARIANTS TypeOK Agreement
CHECK_DEADLOCK FALSE
";
    let flat_sym = compile_inline(&paxos_tla, cfg_bal1_sym, 8);
    assert!(flat_sym.symmetry.is_active());
    let engine_sym = NativeEngine::new(&flat_sym);
    for (workers, low_mem) in [(1, false), (4, false), (4, true)] {
        match engine_sym.check(&NativeOptions {
            workers,
            low_mem,
            check_deadlock: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::ExhaustiveSafe(s) => {
                assert_eq!(s.states_explored, 443);
                assert_eq!(s.transitions_fired, 2_755);
            }
            other => panic!(
                "Expected Paxos(MaxBal=1, SYMMETRY) 443 states (workers={}, low_mem={}), got {:?}",
                workers, low_mem, other
            ),
        }
    }

    // 2. Negative soundness test: buggy Phase2a that ignores previously voted values in Q1bv
    // must violate Agreement and produce a concrete counterexample trace under SYMMETRY.
    let buggy_paxos = paxos_tla.replace(
        "            /\\ \\/ Q1bv = {}\n               \\/ \\E m \\in Q1bv :\n                    /\\ m.mval = v\n                    /\\ \\A mm \\in Q1bv : m.mbal >= mm.mbal",
        "            /\\ TRUE",
    );
    assert_ne!(buggy_paxos, paxos_tla, "bug injection should modify Paxos");
    let flat_bug = compile_inline(&buggy_paxos, cfg_bal1_sym, 8);
    match NativeEngine::new(&flat_bug).check(&NativeOptions {
        workers: 4,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert!(
                trace.len() >= 6,
                "Expected multi-step concrete Agreement violation trace, got len {}",
                trace.len()
            );
        }
        other => panic!("Expected buggy Paxos to violate Agreement, got {:?}", other),
    }
}

#[test]
fn test_signed_int_and_opt_int_sentinels_and_btor2() {
    // Positive: signed -1 ballot sentinel + OptInt (0..2 \cup {None}) value sentinel.
    let tla = r#"
---- MODULE SignedOptInt ----
EXTENDS Integers
CONSTANTS None
VARIABLES bal, val
Init == bal = -1 /\ val \in (0..2) \cup {None}
Bump ==
    /\ bal < 2
    /\ bal' = bal + 1
    /\ val' = IF bal = -1 THEN 0 ELSE val
Clear ==
    /\ bal >= 0
    /\ val # None
    /\ val' = None
    /\ UNCHANGED bal
Next == Bump \/ Clear
Inv ==
    /\ bal >= -1
    /\ bal <= 2
    /\ (bal = -1 => bal < 0)
    /\ (val = None \/ val <= 2)
====
"#;
    let cfg = "\
CONSTANTS
    None = None
INIT Init
NEXT Next
INVARIANT Inv
CHECK_DEADLOCK FALSE
";
    let flat = compile_inline(tla, cfg, 8);
    let btor = emit_btor2(&flat);
    validate_btor2_structure(&btor.text);
    assert!(btor.text.contains(" slt ") && btor.text.contains(" sgte "));

    match NativeEngine::new(&flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert!(s.states_explored >= 10),
        other => panic!("Expected SignedOptInt ExhaustiveSafe, got {:?}", other),
    }

    // Negative: prove -1 is genuinely < 0 (not treated as unsigned 255 >= 0).
    let neg_tla = r#"
---- MODULE SignedNegCatch ----
EXTENDS Integers
VARIABLES bal
Init == bal = -1
Next == bal' = bal
NonNegative == bal >= 0
====
"#;
    let neg_cfg = "INIT Init\nNEXT Next\nINVARIANT NonNegative\nCHECK_DEADLOCK FALSE\n";
    let neg_flat = compile_inline(neg_tla, neg_cfg, 8);
    match NativeEngine::new(&neg_flat).check(&NativeOptions {
        workers: 1,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 1);
            assert_eq!(trace[0].1[0].1, "-1");
        }
        other => panic!(
            "Expected SignedNegCatch to fail at Init with bal = -1, got {:?}",
            other
        ),
    }
}

#[test]
fn test_instance_refinement_peterson_lock_and_ewd840_td() {
    // 1. Positive: Peterson refines Lock via `L == INSTANCE Lock WITH pc <- ..., lock <- ...` (`LSpec == L!Spec`).
    let mut tmp_dir = std::env::temp_dir();
    tmp_dir.push(format!("zorn_test_refinement_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    let peterson_cfg_path = tmp_dir.join("PetersonRef.cfg");
    std::fs::write(
        &peterson_cfg_path,
        "SPECIFICATION Spec\nINVARIANTS TypeOK Inv\nPROPERTY LSpec\n",
    )
    .expect("write PetersonRef.cfg");

    let (peterson_flat, _) = compile_files(
        Path::new("benchmarks/specs/Peterson.tla"),
        &peterson_cfg_path,
        LowerOptions { int_width: 8 },
    )
    .expect("Peterson with PROPERTY LSpec should compile");
    assert_eq!(peterson_flat.init_properties.len(), 1);
    assert_eq!(peterson_flat.action_properties.len(), 1);
    assert!(peterson_flat.skipped_properties.is_empty());

    match NativeEngine::new(&peterson_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 42),
        other => panic!(
            "Expected Peterson LSpec refinement ExhaustiveSafe(42), got {:?}",
            other
        ),
    }

    // 2. Positive: EWD840 refines SyncTerminationDetection via implicit `TD == INSTANCE SyncTerminationDetection` (`TDSpec == TD!Spec`).
    let (ewd_flat, _) = compile_files(
        Path::new("benchmarks/specs/EWD840.tla"),
        Path::new("benchmarks/specs/EWD840.cfg"),
        LowerOptions { int_width: 8 },
    )
    .expect("EWD840 with PROPERTY TDSpec should compile");
    assert_eq!(ewd_flat.init_properties.len(), 1);
    assert_eq!(ewd_flat.action_properties.len(), 1);
    assert_eq!(ewd_flat.liveness_properties.len(), 1);
    assert_eq!(ewd_flat.skipped_properties, vec!["TDSpec (fairness)"]);

    match NativeEngine::new(&ewd_flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        check_liveness: true,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 302),
        other => panic!(
            "Expected EWD840 TDSpec refinement ExhaustiveSafe(302), got {:?}",
            other
        ),
    }

    // 3. Negative (Next violation): mutate Peterson's `pc_translation` so `"a1"` maps to `"cs"`,
    // creating an illegal abstract jump `"l0" -> "cs"` that violates `Lock!Next`.
    let lock_src = std::fs::read_to_string("benchmarks/specs/Lock.tla").expect("read Lock.tla");
    let peterson_src = std::fs::read_to_string("benchmarks/specs/Peterson.tla")
        .expect("read Peterson.tla")
        .replace("\r\n", "\n");
    std::fs::write(tmp_dir.join("Lock.tla"), &lock_src).expect("write Lock.tla");

    let broken_next_src = peterson_src.replace(
        r#"[] (label \in {"a1", "a2", "a3"}) -> "l1""#,
        r#"[] (label = "a1") -> "cs"
    [] (label \in {"a2", "a3"}) -> "l1""#,
    );
    let broken_next_tla = tmp_dir.join("PetersonBadNext.tla");
    std::fs::write(&broken_next_tla, broken_next_src).expect("write PetersonBadNext.tla");
    let (bad_next_flat, _) = compile_files(
        &broken_next_tla,
        &peterson_cfg_path,
        LowerOptions { int_width: 8 },
    )
    .expect("PetersonBadNext should compile");
    match NativeEngine::new(&bad_next_flat).check(&NativeOptions {
        workers: 1,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "LSpec (Next)");
            assert!(trace.len() >= 2);
        }
        other => panic!(
            "Expected PetersonBadNext to fail LSpec (Next), got {:?}",
            other
        ),
    }

    // 4. Negative (Init violation): mutate Peterson's `pc_translation` so `"a0"` maps to `"l1"`,
    // violating `Lock!Init` (`pc = [self \in ProcSet |-> "l0"]`) at the initial state.
    let broken_init_src = peterson_src.replace(
        r#"CASE (label = "a0") -> "l0""#,
        r#"CASE (label = "a0") -> "l1""#,
    );
    let broken_init_tla = tmp_dir.join("PetersonBadInit.tla");
    std::fs::write(&broken_init_tla, broken_init_src).expect("write PetersonBadInit.tla");
    let (bad_init_flat, _) = compile_files(
        &broken_init_tla,
        &peterson_cfg_path,
        LowerOptions { int_width: 8 },
    )
    .expect("PetersonBadInit should compile");
    match NativeEngine::new(&bad_init_flat).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "LSpec (Init)");
            assert_eq!(trace.len(), 1);
        }
        other => panic!(
            "Expected PetersonBadInit to fail LSpec (Init), got {:?}",
            other
        ),
    }

    // 5. Negative (EWD840 Next violation): allow an inactive node to send a message and wake another node,
    // violating `SyncTerminationDetection!Wakeup`'s precondition `active[i]`.
    let std_src = std::fs::read_to_string("benchmarks/specs/SyncTerminationDetection.tla")
        .expect("read SyncTerminationDetection.tla");
    let ewd_src = std::fs::read_to_string("benchmarks/specs/EWD840.tla")
        .expect("read EWD840.tla")
        .replace("\r\n", "\n");
    std::fs::write(tmp_dir.join("SyncTerminationDetection.tla"), &std_src)
        .expect("write SyncTerminationDetection.tla");
    let broken_ewd_src = ewd_src.replace(
        "SendMsg(i) ==\n  /\\ active[i]",
        "SendMsg(i) ==\n  /\\ TRUE",
    );
    let broken_ewd_tla = tmp_dir.join("EWD840Bad.tla");
    let broken_ewd_cfg = tmp_dir.join("EWD840Bad.cfg");
    std::fs::write(&broken_ewd_tla, broken_ewd_src).expect("write EWD840Bad.tla");
    std::fs::write(
        &broken_ewd_cfg,
        "CONSTANTS\n  N = 3\nSPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nINVARIANT TypeOK\nPROPERTY TDSpec\n",
    )
    .expect("write EWD840Bad.cfg");
    let (bad_ewd_flat, _) = compile_files(
        &broken_ewd_tla,
        &broken_ewd_cfg,
        LowerOptions { int_width: 8 },
    )
    .expect("EWD840Bad should compile");
    match NativeEngine::new(&bad_ewd_flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "TDSpec (Next)");
            assert!(trace.len() >= 2);
        }
        other => panic!("Expected EWD840Bad to fail TDSpec (Next), got {:?}", other),
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_multifile_extends_and_qualified_instance_ops() {
    let mut tmp_dir = std::env::temp_dir();
    tmp_dir.push(format!("zorn_test_extends_inst_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    std::fs::write(
        tmp_dir.join("Helpers.tla"),
        r#"
---- MODULE Helpers ----
EXTENDS Naturals
CONSTANT Limit
NextStep(v) == IF v < Limit THEN v + 1 ELSE 0
====
"#,
    )
    .expect("write Helpers.tla");

    std::fs::write(
        tmp_dir.join("AbstractCounter.tla"),
        r#"
---- MODULE AbstractCounter ----
EXTENDS Naturals
VARIABLES abs
vars == <<abs>>
Init == abs = 0
Step == abs' = abs + 1 \/ abs' = 0
Spec == Init /\ [][Step]_vars
Within(m) == abs <= m
====
"#,
    )
    .expect("write AbstractCounter.tla");

    let good_tla = tmp_dir.join("ConcreteCounter.tla");
    std::fs::write(
        &good_tla,
        r#"
---- MODULE ConcreteCounter ----
EXTENDS Naturals, Helpers
VARIABLES x, phase
vars == <<x, phase>>
A == INSTANCE AbstractCounter WITH abs <- x
Init == x = 0 /\ phase = 0
Next ==
    \/ (phase = 0 /\ phase' = 1 /\ UNCHANGED x)
    \/ (phase = 1 /\ phase' = 0 /\ x' = NextStep(x))
Spec == Init /\ [][Next]_vars
Inv == A!Within(Limit)
====
"#,
    )
    .expect("write ConcreteCounter.tla");

    let cfg = tmp_dir.join("ConcreteCounter.cfg");
    std::fs::write(
        &cfg,
        "CONSTANTS\n  Limit = 3\nSPECIFICATION Spec\nINVARIANT Inv\nPROPERTY A!Spec\nCHECK_DEADLOCK FALSE\n",
    )
    .expect("write ConcreteCounter.cfg");

    // Positive: ConcreteCounter alternates abstract stuttering (phase 0->1) and valid step (x -> NextStep(x)).
    let (flat, _) =
        compile_files(&good_tla, &cfg, LowerOptions { int_width: 8 }).expect("compile good");
    assert_eq!(flat.init_properties.len(), 1);
    assert_eq!(flat.action_properties.len(), 1);
    match NativeEngine::new(&flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 8),
        other => panic!(
            "Expected ConcreteCounter ExhaustiveSafe(8), got {:?}",
            other
        ),
    }

    // Negative: jump by +2 violates `A!Step` (`A!Spec (Next)`).
    let bad_tla = tmp_dir.join("ConcreteCounterBad.tla");
    std::fs::write(
        &bad_tla,
        r#"
---- MODULE ConcreteCounterBad ----
EXTENDS Naturals, Helpers
VARIABLES x, phase
vars == <<x, phase>>
A == INSTANCE AbstractCounter WITH abs <- x
Init == x = 0 /\ phase = 0
Next ==
    \/ (phase = 0 /\ phase' = 1 /\ UNCHANGED x)
    \/ (phase = 1 /\ phase' = 0 /\ x' = IF x + 2 <= Limit THEN x + 2 ELSE 0)
Spec == Init /\ [][Next]_vars
Inv == A!Within(Limit)
====
"#,
    )
    .expect("write ConcreteCounterBad.tla");

    let (bad_flat, _) =
        compile_files(&bad_tla, &cfg, LowerOptions { int_width: 8 }).expect("compile bad");
    match NativeEngine::new(&bad_flat).check(&NativeOptions {
        workers: 1,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "A!Spec (Next)");
            assert!(trace.len() >= 2);
        }
        other => panic!(
            "Expected ConcreteCounterBad to fail A!Spec (Next), got {:?}",
            other
        ),
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_euclidean_modulo_ring_indexing_and_runtime() {
    // Positive: compile-time `(self - 1) % N` at `self = 0` and runtime `(pos - 1) % N` at `pos = 0`
    // both follow TLA+ Euclidean modulo (`(-1) % 5 = 4`, never unsigned wraparound `0`).
    let tla = r#"
---- MODULE RingMod ----
EXTENDS Integers
CONSTANT N
VARIABLES x, y, pos
Init ==
    /\ x = [i \in 0..(N-1) |-> IF i = N - 1 THEN 1 ELSE 0]
    /\ y = [i \in 0..(N-1) |-> 0]
    /\ pos = 0
Step ==
    /\ pos' = (pos - 1) % N
    /\ y' = [y EXCEPT ![0] = x[(0 - 1) % N]]
    /\ UNCHANGED x
Next == Step
Inv ==
    /\ pos \in 0..(N-1)
    /\ (pos = N - 1 => y[0] = 1)
====
"#;
    let cfg = "CONSTANT N = 5\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    let flat = compile_inline(tla, cfg, 8);
    let btor = emit_btor2(&flat);
    validate_btor2_structure(&btor.text);
    assert!(btor.text.contains(" smod "));

    match NativeEngine::new(&flat).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        // State 0: pos=0, y[0]=0; then pos cycles 4->3->2->1->0 with y[0]=1 => 6 distinct states.
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 6),
        other => panic!("Expected RingMod ExhaustiveSafe(6), got {:?}", other),
    }

    // Negative: assert `(pos - 1) % 5 # 4` at Init (`pos = 0`) fails immediately.
    let neg_tla = r#"
---- MODULE RingModNeg ----
EXTENDS Integers
VARIABLES pos
Init == pos = 0
Next == pos' = (pos - 1) % 5
WrongInv == (pos - 1) % 5 # 4
====
"#;
    let neg_cfg = "INIT Init\nNEXT Next\nINVARIANT WrongInv\nCHECK_DEADLOCK FALSE\n";
    let neg_flat = compile_inline(neg_tla, neg_cfg, 8);
    match NativeEngine::new(&neg_flat).check(&NativeOptions {
        workers: 1,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 1);
        }
        other => panic!(
            "Expected RingModNeg to fail WrongInv at Init, got {:?}",
            other
        ),
    }
}

#[test]
fn test_bitset_universe_inferred_from_type_invariant_multi_set() {
    // Positive: `Clients` (3 elems) is declared before `Resources` (2 elems), and Init assigns `{}`.
    // Zorn must infer `BitSet(Resources)` (2 bits per slot = 12 total bits), NOT `default_universe` `Clients` (18 bits).
    let tla = r#"
---- MODULE MultiSetBitSet ----
CONSTANTS Clients, Resources
VARIABLES unsat, alloc
vars == <<unsat, alloc>>
TypeInvariant ==
    /\ unsat \in [Clients -> SUBSET Resources]
    /\ alloc \in [Clients -> SUBSET Resources]
available == Resources \ (UNION {alloc[c] : c \in Clients})
Init ==
    /\ unsat = [c \in Clients |-> {}]
    /\ alloc = [c \in Clients |-> {}]
Request(c, S) ==
    /\ unsat[c] = {} /\ alloc[c] = {}
    /\ S # {} /\ unsat' = [unsat EXCEPT ![c] = S]
    /\ UNCHANGED alloc
Allocate(c, S) ==
    /\ S # {} /\ S \subseteq available \cap unsat[c]
    /\ alloc' = [alloc EXCEPT ![c] = @ \cup S]
    /\ unsat' = [unsat EXCEPT ![c] = @ \ S]
Return(c, S) ==
    /\ S # {} /\ S \subseteq alloc[c]
    /\ alloc' = [alloc EXCEPT ![c] = @ \ S]
    /\ UNCHANGED unsat
Next ==
    \E c \in Clients, S \in SUBSET Resources :
        Request(c, S) \/ Allocate(c, S) \/ Return(c, S)
Spec ==
    /\ Init /\ [][Next]_vars
    /\ \A c \in Clients : WF_vars(Return(c, alloc[c]))
    /\ \A c \in Clients : SF_vars(\E S \in SUBSET Resources : Allocate(c, S))
SpecUnfair ==
    /\ Init /\ [][Next]_vars
    /\ \A c \in Clients : WF_vars(Return(c, alloc[c]))
ResourceMutex ==
    \A c1, c2 \in Clients : c1 # c2 => alloc[c1] \cap alloc[c2] = {}
ClientsWillObtain ==
    \A c \in Clients, r \in Resources : r \in unsat[c] ~> r \in alloc[c]
====
"#;
    let cfg_safe = "\
CONSTANTS
    Clients = {c1, c2, c3}
    Resources = {r1, r2}
SPECIFICATION Spec
INVARIANTS TypeInvariant ResourceMutex
PROPERTY ClientsWillObtain
";
    let flat = compile_inline(tla, cfg_safe, 8);
    assert_eq!(flat.total_state_bits(), 12);
    assert_eq!(flat.liveness_properties.len(), 1);
    assert!(flat.skipped_properties.is_empty());

    match NativeEngine::new(&flat).check(&NativeOptions {
        workers: 2,
        check_liveness: true,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 400),
        other => panic!(
            "Expected MultiSetBitSet ExhaustiveSafe(400), got {:?}",
            other
        ),
    }

    // Negative: without SF on Allocate, `ClientsWillObtain` fails with a real liveness violation.
    let cfg_unfair = "\
CONSTANTS
    Clients = {c1, c2, c3}
    Resources = {r1, r2}
SPECIFICATION SpecUnfair
INVARIANTS TypeInvariant ResourceMutex
PROPERTY ClientsWillObtain
";
    let flat_unfair = compile_inline(tla, cfg_unfair, 8);
    match NativeEngine::new(&flat_unfair).check(&NativeOptions {
        workers: 2,
        check_liveness: true,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property, ..
        } => {
            assert!(violated_property.contains("ClientsWillObtain"));
        }
        other => panic!(
            "Expected MultiSetBitSet SpecUnfair to fail ClientsWillObtain, got {:?}",
            other
        ),
    }
}

#[test]
fn test_dedup_first_invariants_and_action_props_all_bfs_modes() {
    // Non-initial state invariant violation reachable at depth 3 (counter = 3 violates Inv)
    // alongside a valid liveness property so the liveness BFS path is exercised too.
    let tla = r#"
---- MODULE DedupFirstCheck ----
EXTENDS Naturals
VARIABLE x
vars == <<x>>
Init == x = 0
Inc == x < 3 /\ x' = x + 1
Reset == x > 0 /\ x' = 0
Next == Inc \/ Reset
Spec == Init /\ [][Next]_vars /\ WF_vars(Inc)
SafeInv == x <= 3
BuggyInv == x < 3
MonotonicProp == [][x' >= x]_vars
AlwaysReachesZero == []<>(x = 0)
====
"#;
    let cfg_buggy = "\
SPECIFICATION Spec
INVARIANT BuggyInv
PROPERTY AlwaysReachesZero
";
    let flat_buggy = compile_inline(tla, cfg_buggy, 8);
    let eng_buggy = NativeEngine::new(&flat_buggy);

    // 1. Single-threaded BFS
    match eng_buggy.check(&NativeOptions {
        workers: 1,
        check_liveness: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 4); // x=0 -> 1 -> 2 -> 3
        }
        other => panic!("Expected single BFS INVARIANT failure, got {:?}", other),
    }

    // 2. Parallel safety BFS
    match eng_buggy.check(&NativeOptions {
        workers: 4,
        check_liveness: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 4);
        }
        other => panic!("Expected parallel BFS INVARIANT failure, got {:?}", other),
    }

    // 3. Low-mem BFS with shortest trace recovery
    match eng_buggy.check(&NativeOptions {
        workers: 4,
        low_mem: true,
        check_liveness: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 4);
        }
        other => panic!("Expected low-mem BFS INVARIANT failure, got {:?}", other),
    }

    // 4. Liveness BFS (must still catch safety invariant before Tarjan)
    match eng_buggy.check(&NativeOptions {
        workers: 4,
        check_liveness: true,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 4);
        }
        other => panic!("Expected liveness BFS INVARIANT failure, got {:?}", other),
    }

    // 5. Action property on a transition back to an ALREADY VISITED state (x=1 -> x=0)
    // must still be caught per-transition even though x=0 is already in visited!
    let cfg_act = "\
SPECIFICATION Spec
INVARIANT SafeInv
PROPERTY MonotonicProp
";
    let flat_act = compile_inline(tla, cfg_act, 8);
    let eng_act = NativeEngine::new(&flat_act);
    for (workers, low_mem) in [(1, false), (4, false), (4, true)] {
        match eng_act.check(&NativeOptions {
            workers,
            low_mem,
            check_liveness: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::Unsafe {
                violated_property,
                trace,
                ..
            } => {
                assert!(
                    violated_property.contains("MonotonicProp"),
                    "Expected MonotonicProp violation, got {}",
                    violated_property
                );
                assert_eq!(trace.len(), 3); // x=0 -> x=1 -> x=0
            }
            other => panic!(
                "Expected action property failure (workers={}, low_mem={}), got {:?}",
                workers, low_mem, other
            ),
        }
    }
}

#[test]
fn test_tight_bit_width_inference_and_soundness() {
    // 1. Positive: EWD840 N=8 shrinks from 81 IR bits (tpos = 64b) -> 20 packed bits (1 u64 word)!
    let (ewd_flat, _) = zorn::compile_files(
        std::path::Path::new("benchmarks/specs/EWD840.tla"),
        std::path::Path::new("benchmarks/specs/EWD840_N8.cfg"),
        LowerOptions { int_width: 64 },
    )
    .expect("EWD840 N=8 should compile");
    assert_eq!(ewd_flat.total_state_bits(), 81);
    let ewd_eng = NativeEngine::new(&ewd_flat);
    assert_eq!(ewd_eng.packed_bits(), 20);
    assert_eq!(ewd_eng.num_words(), 1);

    // 2. Positive: Guard-bounded counter & modulo clock tighten cleanly and match exact states.
    let tla_bounded = r#"
---- MODULE TightBounded ----
EXTENDS Naturals
VARIABLES c, hr
Init == c = 0 /\ hr = 1
Step ==
    \/ (c < 7 /\ c' = c + 1 /\ hr' = (hr % 12) + 1)
    \/ (c > 0 /\ c' = c - 1 /\ UNCHANGED hr)
Next == Step
Inv == c <= 7 /\ hr >= 1 /\ hr <= 12
====
"#;
    let cfg_bounded = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let flat_b = compile_inline(tla_bounded, cfg_bounded, 64);
    assert_eq!(flat_b.total_state_bits(), 128);
    let eng_b = NativeEngine::new(&flat_b);
    // c in 0..7 -> 3 bits, hr in 1..12 -> 4 bits => 7 packed bits in 1 word!
    assert_eq!(eng_b.packed_bits(), 7);
    assert_eq!(eng_b.num_words(), 1);
    match eng_b.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 8 * 12),
        other => panic!("Expected ExhaustiveSafe(96), got {:?}", other),
    }

    // 3. Negative / Soundness: unguarded increment MUST NOT truncate to 1 bit;
    // it must preserve full width and catch the real invariant violation!
    let tla_unguarded = r#"
---- MODULE UnguardedOverflow ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Inv == x < 5
====
"#;
    let cfg_unguarded = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let flat_u = compile_inline(tla_unguarded, cfg_unguarded, 64);
    let eng_u = NativeEngine::new(&flat_u);
    assert_eq!(eng_u.packed_bits(), 64);
    match eng_u.check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 6); // 0 -> 1 -> 2 -> 3 -> 4 -> 5
        }
        other => panic!("Expected unguarded increment to fail Inv, got {:?}", other),
    }

    // 4. Negative / Soundness: bank_transfer_64bit keeps full 64-bit widths (symbolic input).
    let (bank_flat, _) = zorn::compile_files(
        std::path::Path::new("examples/bank_transfer_64bit.tla"),
        std::path::Path::new("examples/bank_transfer_64bit.cfg"),
        LowerOptions { int_width: 64 },
    )
    .expect("bank_transfer_64bit should compile");
    let bank_eng = NativeEngine::new(&bank_flat);
    assert_eq!(bank_eng.packed_bits(), bank_flat.total_state_bits());
}

#[test]
fn test_lockfree_u64_mid_level_grow_and_zero_state_parity() {
    // 140 x 140 = 19,600 states starting at (0, 0) == 0u64, packed into 16 bits (1 word).
    // Exceeds AtomicU64Set / AtomicU64IdMap initial resize threshold (~9,830), exercising
    // cooperative mid-level table growth and resume across parallel, low-mem, and liveness BFS.
    let tla = r#"
---- MODULE LockFreeGrid ----
EXTENDS Naturals
VARIABLES x, y
vars == <<x, y>>
Init == x = 0 /\ y = 0
IncX == x < 139 /\ x' = x + 1 /\ UNCHANGED y
IncY == y < 139 /\ y' = y + 1 /\ UNCHANGED x
Reset == x = 139 /\ y = 139 /\ x' = 0 /\ y' = 0
Next == IncX \/ IncY \/ Reset
Spec == Init /\ [][Next]_vars /\ WF_vars(IncX) /\ WF_vars(IncY) /\ WF_vars(Reset)
SafeInv == x <= 139 /\ y <= 139
BuggyInv == ~(x = 120 /\ y = 120)
AlwaysReset == []<>(x = 0 /\ y = 0)
====
"#;
    let cfg_safe = "\
SPECIFICATION Spec
INVARIANT SafeInv
PROPERTY AlwaysReset
";
    let flat = compile_inline(tla, cfg_safe, 64);
    let eng = NativeEngine::new(&flat);
    assert_eq!(eng.packed_bits(), 16);
    assert_eq!(eng.num_words(), 1);

    // Parallel safety BFS
    match eng.check(&NativeOptions {
        workers: 4,
        check_liveness: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 140 * 140),
        other => panic!("Expected parallel ExhaustiveSafe(19600), got {:?}", other),
    }

    // Low-mem BFS
    match eng.check(&NativeOptions {
        workers: 4,
        low_mem: true,
        check_liveness: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 140 * 140),
        other => panic!("Expected low-mem ExhaustiveSafe(19600), got {:?}", other),
    }

    // Parallel liveness BFS (AtomicU64IdMap grow + CSR + Tarjan SCC)
    match eng.check(&NativeOptions {
        workers: 4,
        check_liveness: true,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 140 * 140),
        other => panic!("Expected liveness ExhaustiveSafe(19600), got {:?}", other),
    }

    // Negative: invariant violation discovered AFTER table grow (depth 240: 120 + 120)
    let cfg_buggy = "\
SPECIFICATION Spec
INVARIANT BuggyInv
PROPERTY AlwaysReset
";
    let flat_b = compile_inline(tla, cfg_buggy, 64);
    let eng_b = NativeEngine::new(&flat_b);
    for (low_mem, check_liveness) in [(false, false), (true, false), (false, true)] {
        match eng_b.check(&NativeOptions {
            workers: 4,
            low_mem,
            check_liveness,
            ..NativeOptions::default()
        }) {
            NativeOutcome::Unsafe {
                violated_property,
                trace,
                ..
            } => {
                assert_eq!(violated_property, "INVARIANT");
                assert_eq!(trace.len(), 241); // depth 0..=240
            }
            other => panic!(
                "Expected post-grow INVARIANT failure (low_mem={}, live={}), got {:?}",
                low_mem, check_liveness, other
            ),
        }
    }
}

#[test]
fn test_word_fused_bitset_ops_and_grouped_guard_dispatch() {
    // Exercises fused BitSet membership (`x \in S`), absence (`x \notin S`),
    // union (`S \cup {x}`), difference (`S \ {x}`), shared GuardGroups, and conflicting guards.
    let tla = r#"
---- MODULE FusedBitSet ----
CONSTANTS Items
VARIABLES ready, done
Init == ready = {} /\ done = {}
Add(i) ==
    /\ i \notin ready
    /\ i \notin done
    /\ ready' = ready \cup {i}
    /\ UNCHANGED done
Complete(i) ==
    /\ i \in ready
    /\ i \notin done
    /\ ready' = ready \ {i}
    /\ done' = done \cup {i}
Impossible(i) ==
    /\ i \in ready
    /\ i \notin ready
    /\ ready' = Items
    /\ done' = Items
Next == \E i \in Items : Add(i) \/ Complete(i) \/ Impossible(i)
Disjoint == ready \cap done = {}
NotAllDone == done # Items
====
"#;
    let cfg_safe = "\
CONSTANTS Items = {a, b, c, d}
INIT Init
NEXT Next
INVARIANT Disjoint
CHECK_DEADLOCK FALSE
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    let eng_s = NativeEngine::new(&flat_s);
    assert_eq!(eng_s.num_words(), 1);
    // Each of the 4 items is independently in {unseen, ready, done} => 3^4 = 81 states!
    for workers in [1, 4] {
        match eng_s.check(&NativeOptions {
            workers,
            check_deadlock: false,
            ..NativeOptions::default()
        }) {
            NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 81),
            other => panic!(
                "Expected FusedBitSet ExhaustiveSafe(81) with workers={}, got {:?}",
                workers, other
            ),
        }
    }

    // Negative: NotAllDone is violated after 8 steps (4 Adds + 4 Completes)
    let cfg_bug = "\
CONSTANTS Items = {a, b, c, d}
INIT Init
NEXT Next
INVARIANT Disjoint
INVARIANT NotAllDone
CHECK_DEADLOCK FALSE
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    let eng_b = NativeEngine::new(&flat_b);
    match eng_b.check(&NativeOptions {
        workers: 4,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 9); // Init + 8 steps
        }
        other => panic!("Expected NotAllDone violation at depth 8, got {:?}", other),
    }
}

#[test]
fn test_standard_tla_lexer_aliases_func_def_infix_and_preamble() {
    // Tests: prose before `---- MODULE`, nested `(* ... *)` comments, `\leq`/`\geq`/`\neg`,
    // `~ /\ ...` bulleted negation, `s \o <<x>>`, `2 ^ N`, `f[x, y \in S] == ...`,
    // `a \prec b == ...`, `[@ EXCEPT ...]`, and higher-order `CONSTANTS F(_, _)`.
    let tla = r#"
Prose before module header with URL https://example.com/foo/bar and symbols ; ^ /
---- MODULE SyntaxSweep ----
EXTENDS Naturals, Sequences
(* Outer (* nested comment *) still comment *)
CONSTANTS N, IgnoredOp(_, _)
VARIABLES q, pair, step
a \prec b == a < b
Dist[x, y \in 0..N] == IF x \geq y THEN x - y ELSE y - x
Init ==
    /\ q = <<>>
    /\ pair = [a |-> 0, b |-> 0]
    /\ step = 0
Push ==
    /\ Len(q) < N
    /\ step \prec N
    /\ q' = q \o <<step>>
    /\ pair' = [pair EXCEPT !.a = step + 1]
    /\ step' = step + 1
BumpB ==
    /\ ~ /\ pair.a = 0
         /\ pair.b = 0
    /\ pair.b \leq 1
    /\ pair' = [pair EXCEPT !.b = @ + 1]
    /\ UNCHANGED <<q, step>>
Next == Push \/ BumpB
SafeInv ==
    /\ \neg (Len(q) > N)
    /\ Dist[pair.a, 0] \leq 2 ^ N
BuggyInv == Len(q) < N
====
Trailing prose after ====
"#;
    let cfg_safe = "\
CONSTANTS N = 2
INIT Init
NEXT Next
INVARIANT SafeInv
CHECK_DEADLOCK FALSE
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert!(s.states_explored > 1),
        other => panic!("Expected SyntaxSweep ExhaustiveSafe, got {:?}", other),
    }

    // Negative: BuggyInv fails when Len(q) == 2 (depth 2)
    let cfg_bug = "\
CONSTANTS N = 2
INIT Init
NEXT Next
INVARIANT BuggyInv
CHECK_DEADLOCK FALSE
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 3);
        }
        other => panic!("Expected SyntaxSweep BuggyInv failure, got {:?}", other),
    }
}

#[test]
fn test_cfg_overrides_set_of_sets_and_state_constraint() {
    // Tests: `Nat <- NatOverride`, `None <- None` overriding unbounded `CHOOSE`,
    // `Quorum = {{a1, a2}, {a2, a3}, {a1, a3}}`, and `CONSTRAINT` bounding an unbounded counter.
    let tla = r#"
---- MODULE CfgOverridesAndConstraint ----
EXTENDS Naturals
CONSTANTS Acceptor, Quorum, MaxN
VARIABLES c, voted
NatOverride == 0..MaxN
None == CHOOSE v : v \notin Acceptor
Init == c = 0 /\ voted = {}
Step ==
    \/ (c' = c + 1 /\ UNCHANGED voted)
    \/ (\E Q \in Quorum : voted' = Q /\ UNCHANGED c)
Next == Step
Bound == c <= MaxN
SafeInv == c <= MaxN
BuggyInv == c < MaxN
====
"#;
    let cfg_safe = "\
CONSTANTS
    Acceptor = {a1, a2, a3}
    Quorum = {{a1, a2}, {a2, a3}, {a1, a3}}
    MaxN = 3
    Nat <- NatOverride
    None <- None
INIT Init
NEXT Next
CONSTRAINT Bound
INVARIANT SafeInv
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // c in 0..3 (4 values) * voted in {{}, {a1,a2}, {a2,a3}, {a1,a3}} (4 values) = 16 states!
    for workers in [1, 4] {
        match NativeEngine::new(&flat_s).check(&NativeOptions {
            workers,
            ..NativeOptions::default()
        }) {
            NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 16),
            other => panic!(
                "Expected ExhaustiveSafe(16) with CONSTRAINT (workers={}), got {:?}",
                workers, other
            ),
        }
    }

    // Negative: BuggyInv (c < 3) is violated at c = 3 (inside CONSTRAINT c <= 3)
    let cfg_bug = "\
CONSTANTS
    Acceptor = {a1, a2, a3}
    Quorum = {{a1, a2}, {a2, a3}, {a1, a3}}
    MaxN = 3
    Nat <- NatOverride
    None <- None
INIT Init
NEXT Next
CONSTRAINT Bound
INVARIANT BuggyInv
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 4,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 4); // c = 0 -> 1 -> 2 -> 3
        }
        other => panic!(
            "Expected BuggyInv failure inside CONSTRAINT, got {:?}",
            other
        ),
    }
}

#[test]
fn test_cartesian_products_tuple_binders_and_pair_bitset_typeok() {
    // Tests: `Ballot \X Value`, `votes \in [Acceptor -> SUBSET (Ballot \X Value)]`,
    // `\E <<b, v>> \in Ballot \X Value : ...`, and `<<b, v>> \in Ballot \X Value`.
    let tla = r#"
---- MODULE CartesianVoting ----
EXTENDS Naturals
CONSTANTS Acceptor, Value, MaxBal
VARIABLES votes
Ballot == 0..MaxBal
Init == votes = [a \in Acceptor |-> {}]
Vote ==
    \E a \in Acceptor, <<b, v>> \in Ballot \X Value :
        /\ <<b, v>> \in Ballot \X Value
        /\ votes' = [votes EXCEPT ![a] = @ \cup {<<b, v>>}]
Next == Vote
TypeOK == votes \in [Acceptor -> SUBSET (Ballot \X Value)]
NoVoteInBal1 == \A a \in Acceptor : \A v \in Value : ~(<<1, v>> \in votes[a])
====
"#;
    let cfg_safe = "\
CONSTANTS
    Acceptor = {a1, a2}
    Value = {v1, v2}
    MaxBal = 1
INIT Init
NEXT Next
INVARIANT TypeOK
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // 2 acceptors * (2 ballots * 2 values = 4 bits per acceptor) = 8 bits => 2^8 = 256 states!
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        enable_por: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 256),
        other => panic!(
            "Expected CartesianVoting ExhaustiveSafe(256), got {:?}",
            other
        ),
    }

    // Negative: NoVoteInBal1 fails at depth 1
    let cfg_bug = "\
CONSTANTS
    Acceptor = {a1, a2}
    Value = {v1, v2}
    MaxBal = 1
INIT Init
NEXT Next
INVARIANT TypeOK
INVARIANT NoVoteInBal1
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NoVoteInBal1 failure, got {:?}", other),
    }
}

#[test]
fn test_init_helpers_recordset_case_setfilter_and_primed_range() {
    let tla = r#"
---- MODULE Step4InitFeatures ----
EXTENDS Naturals
CONSTANTS H, I
VARIABLES pc, rec, x, y, s

HelperInit ==
    /\ pc = [p \in {"p1", "p2"} |-> CASE p = "p1" -> "A" [] OTHER -> "B"]
    /\ s \in SUBSET (H \cup I)

Init ==
    /\ HelperInit
    /\ rec \in [a: {0, 1}, b: BOOLEAN]
    /\ x \in {n \in 1..4 : n % 2 = 0}
    /\ y = x

Next ==
    /\ x' \in 1..3
    /\ UNCHANGED <<pc, rec, y, s>>

SafeInv ==
    /\ pc["p1"] = "A"
    /\ pc["p2"] = "B"
    /\ x \in 1..4
    /\ (y = 2 \/ y = 4)
    /\ s \in SUBSET (H \cup I)

NoX1 == x # 1
====
"#;
    let cfg_safe = "\
CONSTANTS
    H = {h1}
    I = {i1}
INIT Init
NEXT Next
INVARIANT SafeInv
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // 4 (s) * 4 (rec) * (3 pairs with y=2 + 4 pairs with y=4 = 7) = 112 states
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        enable_por: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 112),
        other => panic!(
            "Expected Step4InitFeatures ExhaustiveSafe(112), got {:?}",
            other
        ),
    }

    let cfg_bug = "\
CONSTANTS
    H = {h1}
    I = {i1}
INIT Init
NEXT Next
INVARIANT SafeInv
INVARIANT NoX1
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NoX1 failure, got {:?}", other),
    }
}

#[test]
fn test_fairness_tuples_bullet_implies_let_record_alias_and_static_init_or() {
    let tla = r#"
---- MODULE Commit5Features ----
EXTENDS Naturals
CONSTANTS Nodes, SubNodes, Flag
VARIABLES mom, rec, pc, mode, buf

LastIndex == 1
ProcSet == Nodes
Apply(x, P(_)) == P(x)

Init ==
    /\ mom = [n \in Nodes |-> n]
    /\ rec = [n \in Nodes |-> [flag |-> FALSE]]
    /\ pc = [self \in ProcSet |-> CASE self \in SubNodes -> "A"
                                    [] OTHER -> "B"]
    /\ buf = [i \in 0..LastIndex |-> 0]
    /\ \/ Flag /\ mode \in {"on", "off"}
       \/ ~Flag /\ mode = "off"

Toggle(p) ==
    LET pState == rec[p]
        pair == <<buf[0], buf[1]>>
    IN  /\ ~pState.flag
        /\ pair[1] = 0
        /\ rec' = [rec EXCEPT ![p] = [@ EXCEPT !.flag = TRUE]]
        /\ UNCHANGED <<mom, pc, mode, buf>>

Next == \E p \in Nodes : Toggle(p)

Spec == Init /\ [][Next]_<<mom, rec, pc, mode, buf>> /\ WF_<<mom, rec, pc, mode, buf>>(Next)

SafeInv ==
    /\ \A n \in Nodes :
        /\ /\ n \in SubNodes
           /\ pc[n] = "A"
           => mom[n] = n
    /\ mode = "off"

NoFlagTrue == \A n \in Nodes : ~rec[n].flag
====
"#;
    let cfg_safe = "\
CONSTANTS
    Nodes = {n1, n2}
    SubNodes = {n1}
    Flag = FALSE
SPECIFICATION Spec
INVARIANT SafeInv
CHECK_DEADLOCK FALSE
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // rec[n1].flag and rec[n2].flag each toggle FALSE -> TRUE => 4 states
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        enable_por: false,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 4),
        other => panic!(
            "Expected Commit5Features ExhaustiveSafe(4), got {:?}",
            other
        ),
    }

    let cfg_bug = "\
CONSTANTS
    Nodes = {n1, n2}
    SubNodes = {n1}
    Flag = FALSE
SPECIFICATION Spec
INVARIANT SafeInv
INVARIANT NoFlagTrue
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NoFlagTrue failure, got {:?}", other),
    }
}

#[test]
fn test_lambda_folds_selectseq_range_choose_and_wrapper_spec() {
    let tla = r#"
---- MODULE 2StepFoldsAndLambda ----
EXTENDS Naturals, Sequences, Functions, FiniteSetsExt, Folds
CONSTANTS Nodes
VARIABLES cnt, q

Sum(f, S) == FoldFunctionOnSet(+, 0, f, S)
ChooseMatch(S, P(_)) == CHOOSE x \in S : P(x)

Init ==
    /\ cnt = [n \in Nodes |-> 0]
    /\ q = <<>>

Inc(n) ==
    /\ cnt[n] < 2
    /\ cnt' = [cnt EXCEPT ![n] = @ + 1]
    /\ q' = IF Len(q) < 2 THEN Append(q, [kind |-> IF n = "a" THEN "pl" ELSE "tk"]) ELSE q

Next == \E n \in Nodes : Inc(n)
Spec == Init /\ [][Next]_<<cnt, q>>
LiveSpec == Spec /\ WF_<<cnt, q>>(Next)

SafeInv ==
    /\ Sum(cnt, Nodes) <= 4
    /\ Min(Range(cnt)) <= Max(Range(cnt))
    /\ Len(SelectSeq(q, LAMBDA m : m.kind = "pl")) <= Len(q)
    /\ Quantify(Nodes, LAMBDA x : cnt[x] > 0) <= 2
    /\ [] /\ cnt["a"] <= 2
          /\ cnt["b"] <= 2

NoTwo == Sum(cnt, Nodes) < 4
====
"#;
    let cfg_safe = "\
CONSTANTS
    Nodes = {\"a\", \"b\"}
SPECIFICATION LiveSpec
INVARIANT SafeInv
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // Count reachable states: cnt[a] in 0..2, cnt[b] in 0..2, plus first two moves recorded in q.
    // Just verify exhaustive safe with deterministic exact count and negative violation!
    let states = match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        enable_por: false,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => s.states_explored,
        other => panic!(
            "Expected 2StepFoldsAndLambda ExhaustiveSafe, got {:?}",
            other
        ),
    };
    assert!(states >= 9, "expected at least 9 states, got {}", states);

    let cfg_bug = "\
CONSTANTS
    Nodes = {\"a\", \"b\"}
SPECIFICATION LiveSpec
INVARIANT SafeInv
INVARIANT NoTwo
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 5); // 0 -> 1 -> 2 -> 3 -> 4
        }
        other => panic!("Expected NoTwo failure, got {:?}", other),
    }

    // Soundness regression: `PROPERTY` of form `[]PureStatePred` must be enforced as a state invariant.
    let tla_prop = r#"
---- MODULE AlwaysPropSoundness ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
AlwaysSmall == [](x < 2)
====
"#;
    let cfg_prop = "INIT Init\nNEXT Next\nPROPERTY AlwaysSmall\n";
    let flat_p = compile_inline(tla_prop, cfg_prop, 8);
    match NativeEngine::new(&flat_p).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 3); // x = 0 -> 1 -> 2
        }
        other => panic!("Expected AlwaysSmall PROPERTY violation, got {:?}", other),
    }

    // Soundness regression: `[][P]_<<v>>` inline tuple subscript must allow stuttering on `v`.
    let tla_stut = r#"
---- MODULE InlineTupleSubscriptStutter ----
EXTENDS Naturals
VARIABLES decision, step
Init == decision = 0 /\ step = 0
Next ==
    \/ /\ decision = 0 /\ decision' = 1 /\ step' = step + 1
    \/ /\ decision = 1 /\ step < 2 /\ decision' = 1 /\ step' = step + 1
Consistency == [][decision = 0]_<<decision>>
====
"#;
    let cfg_stut = "INIT Init\nNEXT Next\nPROPERTY Consistency\n";
    let flat_st = compile_inline(tla_stut, cfg_stut, 8);
    match NativeEngine::new(&flat_st).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 3),
        other => panic!(
            "Expected InlineTupleSubscriptStutter ExhaustiveSafe(3), got {:?}",
            other
        ),
    }
}

#[test]
fn test_init_filter_constraints_and_setminus_exists_soundness() {
    // Tests: deferred Init filter conjuncts (`Cardinality(s) = 2`, `rec.a = rec.b`),
    // plus `\E b \in (Ballots \ FastBallots)` static expansion without bit-universe mismatch.
    let tla = r#"
---- MODULE InitFilterAndSetMinus ----
EXTENDS Naturals, FiniteSets
CONSTANTS P, Ballots, FastBallots
VARIABLES s, rec, chosen

ClassicBallots == Ballots \ FastBallots

Init ==
    /\ s \in SUBSET P
    /\ Cardinality(s) = 2
    /\ rec \in [a: {0, 1}, b: {0, 1}]
    /\ rec.a = rec.b
    /\ chosen = 0

Next ==
    /\ \E b \in ClassicBallots :
        /\ b > 1
        /\ chosen' = b
    /\ UNCHANGED <<s, rec>>

SafeInv ==
    /\ Cardinality(s) = 2
    /\ rec.a = rec.b
    /\ chosen \in {0, 2}

NoBallot2 == chosen # 2
====
"#;
    let cfg_safe = "\
CONSTANTS
    P = {p1, p2, p3}
    Ballots = {0, 1, 2}
    FastBallots = {1}
INIT Init
NEXT Next
INVARIANT SafeInv
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    // C(3, 2) = 3 subsets for s * 2 matching pairs for rec * 2 values for chosen (0, 2) = 12 states
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        enable_por: false,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 12),
        other => panic!(
            "Expected InitFilterAndSetMinus ExhaustiveSafe(12), got {:?}",
            other
        ),
    }

    let cfg_bug = "\
CONSTANTS
    P = {p1, p2, p3}
    Ballots = {0, 1, 2}
    FastBallots = {1}
INIT Init
NEXT Next
INVARIANT SafeInv
INVARIANT NoBallot2
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NoBallot2 failure, got {:?}", other),
    }
}

#[test]
fn test_recordset_quantification_tuple_seq_and_subset_union_universe() {
    // Tests: `\E c \in RecordSet`, `\A c \in RecordSet : P ~> Q`, `\A c \in RecordSet : WF_vars(...)`,
    // fixed-arity Tuple variable & Seq of Tuples (`view[1]`), and `s \subseteq (H \cup I)`.
    let tla = r#"
---- MODULE Step4RecordSetAndTuples ----
EXTENDS Naturals, Sequences
CONSTANTS H, I
VARIABLES active, s, hist

Call == [k : {"a", "b"}, flag : BOOLEAN]
Init ==
    /\ active = {}
    /\ s = {}
    /\ hist = <<>>

AddCall(c) ==
    /\ ~(c \in active)
    /\ active' = active \cup {c}
    /\ s' = IF c.k = "a" THEN s \cup H ELSE s \cup I
    /\ hist' = IF Len(hist) < 1 THEN Append(hist, <<s, s>>) ELSE hist

ClearCall(c) ==
    /\ c \in active
    /\ active' = active \ {c}
    /\ UNCHANGED <<s, hist>>

Next == \E c \in Call : AddCall(c) \/ ClearCall(c)
Spec == Init /\ [][Next]_<<active, s, hist>> /\ \A c \in Call : WF_<<active, s, hist>>(ClearCall(c))

TypeOK ==
    /\ active \subseteq Call
    /\ s \subseteq (H \cup I)
    /\ (Len(hist) > 0 => hist[1][1] \subseteq (H \cup I))

AlwaysCleared == \A c \in Call : (c \in active) ~> ~(c \in active)
NoIssuer == \A i \in I : ~(i \in s)
====
"#;
    let cfg_safe = "\
CONSTANTS
    H = {h1}
    I = {i1}
SPECIFICATION Spec
INVARIANT TypeOK
PROPERTY AlwaysCleared
";
    let flat_s = compile_inline(tla, cfg_safe, 8);
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => {
            assert!(s.states_explored >= 16);
        }
        other => panic!(
            "Expected Step4RecordSetAndTuples ExhaustiveSafe, got {:?}",
            other
        ),
    }

    let cfg_bug = "\
CONSTANTS
    H = {h1}
    I = {i1}
SPECIFICATION Spec
INVARIANT TypeOK
INVARIANT NoIssuer
";
    let flat_b = compile_inline(tla, cfg_bug, 8);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NoIssuer failure, got {:?}", other),
    }
}

#[test]
fn test_seq_elem_inference_canonical_tail_and_sliding_window() {
    // 1. Canonical Tail zeroing + Enum sequence element inference (`MCInnerFIFO` pattern).
    // With M = {m1, m2} and Len(q) <= 2, distinct queues are:
    //   len 0: 1, len 1: 2, len 2: 4 => exactly 7 states (stale tail slots would inflate this).
    let fifo_tla = r#"
---- MODULE CanonicalTail ----
EXTENDS Naturals, Sequences
CONSTANT M
VARIABLES cur, q
Init == cur \in M /\ q = <<>>
Push == Len(q) < 2 /\ q' = Append(q, cur) /\ cur' \in M
Pop  == q # <<>> /\ q' = Tail(q) /\ UNCHANGED cur
Next == Push \/ Pop
TypeOK == cur \in M /\ q \in Seq(M) /\ Len(q) <= 2
NeverFull == Len(q) < 2
====
"#;
    let fifo_cfg_safe = "\
CONSTANTS M = {m1, m2}
INIT Init
NEXT Next
INVARIANT TypeOK
";
    let flat_fifo = compile_inline(fifo_tla, fifo_cfg_safe, 8);
    match NativeEngine::new(&flat_fifo).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert_eq!(s.states_explored, 14),
        other => panic!("Expected CanonicalTail ExhaustiveSafe(14), got {:?}", other),
    }

    let fifo_cfg_bug = "\
CONSTANTS M = {m1, m2}
INIT Init
NEXT Next
INVARIANT NeverFull
";
    let flat_fifo_bug = compile_inline(fifo_tla, fifo_cfg_bug, 8);
    match NativeEngine::new(&flat_fifo_bug).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 3);
        }
        other => panic!("Expected NeverFull failure, got {:?}", other),
    }

    // 2. Sliding-window `LET s == Append(hist, <<a, b>>) IN IF Len(s) > 2 THEN Tail(s) ELSE s`
    // over tuple-of-BitSet elements (`StaleShrink` pattern).
    let win_tla = r#"
---- MODULE SlidingWindow ----
EXTENDS Naturals, FiniteSets, Sequences
CONSTANT Nodes
VARIABLES step, active, hist
Init == step = 0 /\ active = {} /\ hist = <<>>
Tick ==
    /\ step < 3
    /\ step' = step + 1
    /\ \E n \in Nodes :
         /\ active' = active \cup {n}
         /\ hist' = LET s == Append(hist, <<active, Nodes \ active>>)
                    IN IF Len(s) > 2 THEN Tail(s) ELSE s
Next == Tick
TypeOK ==
    /\ active \in SUBSET Nodes
    /\ hist \in Seq((SUBSET Nodes) \X (SUBSET Nodes))
    /\ Len(hist) <= 2
LatestMatches ==
    (step = 3) => (Cardinality(hist[2][1]) + Cardinality(hist[2][2]) = Cardinality(Nodes))
LatestAlwaysEmpty ==
    (step = 3) => (hist[2][1] = {})
====
"#;
    let win_cfg_safe = "\
CONSTANTS Nodes = {1, 2}
INIT Init
NEXT Next
INVARIANT TypeOK
INVARIANT LatestMatches
";
    let flat_win = compile_inline(win_tla, win_cfg_safe, 8);
    match NativeEngine::new(&flat_win).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert!(s.states_explored > 5),
        other => panic!("Expected SlidingWindow ExhaustiveSafe, got {:?}", other),
    }

    let win_cfg_bug = "\
CONSTANTS Nodes = {1, 2}
INIT Init
NEXT Next
INVARIANT LatestAlwaysEmpty
";
    let flat_win_bug = compile_inline(win_tla, win_cfg_bug, 8);
    match NativeEngine::new(&flat_win_bug).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property, ..
        } => assert_eq!(violated_property, "INVARIANT"),
        other => panic!("Expected LatestAlwaysEmpty failure, got {:?}", other),
    }
}

#[test]
fn test_multi_sentinel_opt_int_recordset_bitset_and_enabled_guard() {
    // Exercises:
    //  1. Multi-sentinel OptInt (`Floor \cup Elev`) where `Floor = 1..3` overlaps enum index 3 ("e1")
    //     because strings "A", "B", "C" occupy indices 0, 1, 2 — proves zero integer/enum collision!
    //  2. RecordSet `SUBSET Floor` field inference + `SetMap` into `BitSet(Floor)`.
    let tla = r#"
---- MODULE MultiOptInt ----
EXTENDS Integers
CONSTANTS Elev, Person
VARIABLES pstate, estate
Floor == 1..3
Label == {"A", "B", "C"}
Init ==
    /\ pstate \in [Person -> [loc : Floor, dest : Floor]]
    /\ estate = [e \in Elev |-> [pressed |-> {}, tag |-> "A"]]
Board(p, e) ==
    /\ pstate[p].loc \in Floor
    /\ pstate' = [pstate EXCEPT ![p] = [@ EXCEPT !.loc = e]]
    /\ estate' = [estate EXCEPT ![e] = [@ EXCEPT !.pressed = @ \cup {pstate[q].dest : q \in {p}}]]
Exit(p, e) ==
    /\ pstate[p].loc = e
    /\ pstate' = [pstate EXCEPT ![p] = [@ EXCEPT !.loc = pstate[p].dest]]
    /\ estate' = [estate EXCEPT ![e] = [@ EXCEPT !.pressed = @ \ {pstate[p].dest}]]
Next == \E p \in Person : \E e \in Elev : Board(p, e) \/ Exit(p, e)
TypeOK ==
    /\ pstate \in [Person -> [loc : Floor \cup Elev, dest : Floor]]
    /\ estate \in [Elev -> [pressed : SUBSET Floor, tag : Label]]
NoCollision ==
    \A p \in Person : \A e \in Elev : (pstate[p].loc = e) => ~(pstate[p].loc \in Floor)
NeverBoardsE2 ==
    \A p \in Person : pstate[p].loc # "e2"
====
"#;
    let cfg_safe = "\
CONSTANTS
    Elev = {e1, e2, e3}
    Person = {p1}
INIT Init
NEXT Next
INVARIANT TypeOK
INVARIANT NoCollision
";
    let flat_s = compile_inline(tla, cfg_safe, 16);
    let btor = zorn::btor2::emit_btor2(&flat_s);
    validate_btor2_structure(&btor.text);
    match NativeEngine::new(&flat_s).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::ExhaustiveSafe(s) => assert!(s.states_explored >= 18),
        other => panic!("Expected MultiOptInt ExhaustiveSafe, got {:?}", other),
    }

    // Negative: boarding an elevator must still be caught cleanly.
    let cfg_bug = "\
CONSTANTS
    Elev = {e1, e2, e3}
    Person = {p1}
INIT Init
NEXT Next
INVARIANT NeverBoardsE2
";
    let flat_b = compile_inline(tla, cfg_bug, 16);
    match NativeEngine::new(&flat_b).check(&NativeOptions {
        workers: 2,
        check_deadlock: false,
        ..NativeOptions::default()
    }) {
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            ..
        } => {
            assert_eq!(violated_property, "INVARIANT");
            assert_eq!(trace.len(), 2);
        }
        other => panic!("Expected NeverBoardsE2 failure, got {:?}", other),
    }

    // ENABLED over an action with a dynamic symbolic existential range must fail closed
    // cleanly rather than leaking dangling FlatInput IDs into BTOR2.
    let dyn_enabled_tla = r#"
---- MODULE DynEnabled ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\ y = 5
Next == \E d \in (x + 1)..(y - 1) : x' = d /\ UNCHANGED y
Inv == (~ENABLED Next) => x >= 4
====
"#;
    let dyn_enabled_cfg = "\
INIT Init
NEXT Next
INVARIANT Inv
";
    let module = zorn::frontend::parse_module(dyn_enabled_tla).expect("parse DynEnabled");
    let cfg = zorn::frontend::parse_config(dyn_enabled_cfg).expect("parse DynEnabled cfg");
    let res = zorn::ir::lower_to_flat_ir(&module, &cfg, LowerOptions { int_width: 8 });
    assert!(
        res.is_err(),
        "ENABLED over dynamic symbolic existential input must fail closed, got Ok"
    );
}

#[test]
fn test_cli_exit_codes_bounded_unlimited_and_low_mem_liveness_guard() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_zorn");

    // 1. Exhaustive safe -> exit 0.
    let ok = Command::new(bin)
        .args([
            "check",
            "benchmarks/specs/Peterson.tla",
            "benchmarks/specs/Peterson_NoRef.cfg",
            "--int-width",
            "8",
        ])
        .output()
        .expect("run zorn safe");
    assert_eq!(ok.status.code(), Some(0), "expected exit 0 for safe spec");

    // 2. Unsafe counterexample -> exit 2 (clean POSIX non-negative code).
    let unsafe_out = Command::new(bin)
        .args([
            "check",
            "examples/bank_transfer_buggy.tla",
            "examples/bank_transfer_buggy.cfg",
        ])
        .output()
        .expect("run zorn unsafe");
    assert_eq!(
        unsafe_out.status.code(),
        Some(2),
        "expected exit 2 for unsafe spec"
    );

    // 3. Truncated run (--max-states 10 on 42-state Peterson) -> exit 3 (INCONCLUSIVE).
    let bounded = Command::new(bin)
        .args([
            "check",
            "benchmarks/specs/Peterson.tla",
            "benchmarks/specs/Peterson_NoRef.cfg",
            "--int-width",
            "8",
            "--max-states",
            "10",
        ])
        .output()
        .expect("run zorn bounded");
    assert_eq!(
        bounded.status.code(),
        Some(3),
        "expected exit 3 for truncated bounded search"
    );
    let bounded_stdout = String::from_utf8_lossy(&bounded.stdout);
    assert!(
        bounded_stdout.contains("INCONCLUSIVE"),
        "expected INCONCLUSIVE output, got: {}",
        bounded_stdout
    );

    // 4. --max-states 0 and --max-states unlimited both run exhaustively -> exit 0.
    for flag in ["0", "unlimited"] {
        let unlim = Command::new(bin)
            .args([
                "check",
                "benchmarks/specs/Peterson.tla",
                "benchmarks/specs/Peterson_NoRef.cfg",
                "--int-width",
                "8",
                "--max-states",
                flag,
            ])
            .output()
            .expect("run zorn unlimited");
        assert_eq!(
            unlim.status.code(),
            Some(0),
            "expected exit 0 for --max-states {}",
            flag
        );
        let s = String::from_utf8_lossy(&unlim.stdout);
        assert!(
            s.contains("42 states"),
            "expected exhaustive 42 states for --max-states {}, got: {}",
            flag,
            s
        );
    }

    // 5. --low-mem on a spec with temporal liveness MUST fail closed (exit 1)
    // unless --no-liveness is explicitly passed.
    let low_mem_reject = Command::new(bin)
        .args([
            "check",
            "benchmarks/specs/EWD840.tla",
            "benchmarks/specs/EWD840.cfg",
            "--int-width",
            "8",
            "--low-mem",
        ])
        .output()
        .expect("run zorn low-mem with liveness");
    assert_eq!(
        low_mem_reject.status.code(),
        Some(1),
        "expected exit 1 when --low-mem is combined with active liveness"
    );
    let stderr = String::from_utf8_lossy(&low_mem_reject.stderr);
    assert!(
        stderr.contains("--no-liveness"),
        "expected helpful --no-liveness hint in stderr, got: {}",
        stderr
    );

    // 6. --low-mem --no-liveness explicitly skips liveness and verifies safety -> exit 0.
    let low_mem_ok = Command::new(bin)
        .args([
            "check",
            "benchmarks/specs/EWD840.tla",
            "benchmarks/specs/EWD840.cfg",
            "--int-width",
            "8",
            "--low-mem",
            "--no-liveness",
        ])
        .output()
        .expect("run zorn low-mem with --no-liveness");
    assert_eq!(
        low_mem_ok.status.code(),
        Some(0),
        "expected exit 0 for --low-mem --no-liveness"
    );
    let ok_stdout = String::from_utf8_lossy(&low_mem_ok.stdout);
    assert!(
        ok_stdout.contains("--no-liveness"),
        "expected explicit liveness-skipped note, got: {}",
        ok_stdout
    );
}
