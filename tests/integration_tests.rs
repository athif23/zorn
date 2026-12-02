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
