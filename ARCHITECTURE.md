# Zorn Architecture

## Design Principle

Standard TLA+ models state transitions in untyped ZF set theory, which forces general-purpose explicit-state checkers to allocate heap objects and hash maps at every step. Zorn keeps **100% standard TLA+ syntax** and statically recovers a **fixed-width, hardware-native transition IR (`FlatSystem`)** from `Init`, `CONSTANTS`, `TypeOK`, and AST usage.

The same compiled `FlatSystem` drives both verification backends:

1. **Native Engine (`src/engine/mod.rs` + `src/engine/lockfree.rs`):** Bit-packed explicit-state model checker with sound fixed-point `UInt` bit-width tightening, First-Fit Decreasing `[u64; W]` bin packing, a flat short-circuiting bytecode VM with word-fused bitmask ops and grouped `ActionDispatch`, lock-free `AtomicU64Set`/`AtomicU64IdMap` deduplication for 1-word states, persistent barrier-synced worker threads, polynomial `SYMMETRY` canonicalization, deadlock detection (`-deadlock`), auto-gated Stubborn-Set Partial-Order Reduction (POR), native Tarjan SCC / Emerson-Lei liveness checking (`P ~> Q`, `[]<>Q`, `WF_vars`, and `SF_vars`) with concrete lasso traces, a 128-bit dual-fingerprint `--low-mem` mode with shortest-trace replay, and stateless Swarm simulation.
2. **Symbolic IC3/PDR Backend (`src/btor2/mod.rs` + `src/driver/mod.rs`):** Emits valid BTOR2 models for hardware model checkers (`pono`, `btormc`, `rIC3`) to prove unbounded safety over $2^{64}+$ states in megabytes of RAM. In `--engine auto` portfolio mode, Zorn races the Native Engine and Symbolic IC3 backend in parallel when a solver is detected.

## 5-Stage Pipeline

```text
  spec.tla + spec.cfg
          │
          ▼
  1. frontend (src/frontend/{lexer,ast,parser,resolve,mod}.rs)
     Produces ModuleAst + ConfigAst (standard TLA+, multi-file EXTENDS,
     INSTANCE ... WITH, LAMBDA, built-in CommunityModules, TLC .cfg overrides)
          │
          ▼
  2. ir::lower (src/ir/{mod,lower}.rs)
     • Resolves SPECIFICATION, CONSTANTS (including <- overrides & SetOfSets),
       CONSTRAINT / ACTION_CONSTRAINT, SYMMETRY, and CHECK_DEADLOCK
     • Infers fixed-width scalar types and recursive VarLayout trees:
         - Scalar: Bool (1b), UInt(B), SInt(B), multi-sentinel OptInt(B),
           Enum (ceil(log2 N)), BitSet, IntBitSet (64b), PairBitSet
         - Aggregate: Record, tagged-union RecordSet, fixed-arity Tuple,
           Map (including nested 2D maps), bounded Seq (canonical Tail zeroing)
     • Two-pass Init lowering: allocates state layouts, then lowers deferred
       Init filter conjuncts into `init_constraint`
     • Lowers quantifiers & higher-order ops:
         - Finite sets, RecordSet, SUBSET, and dynamic bitsets -> unrolled FlatActions
         - Large integer ranges (lo..hi) -> symbolic input wire + range guard
         - LAMBDA / CommunityModules folds -> compile-time beta reduction
     • Performs compile-time constant folding and AST-based universe inference
     • Extracts per-action read/write footprints, pure-state `[]P` properties,
       two-state action properties, refinement obligations (`PROPERTY M!Spec`),
       weak/strong fairness groups (`WF_vars`, `SF_vars`), and liveness obligations
          │
          ├───────────────────────────────────────────┐
          ▼                                           ▼
  3a. engine (src/engine/{mod,lockfree}.rs)   3b. btor2::emit (src/btor2/mod.rs)
      • Tightens UInt bit widths via sound        • Encodes action selection as a
        fixed-point analysis and packs vars         primary `input` wire (`act_id`)
        into `[u64; W]` with FFD bin packing      • Emits init constants before state
      • Compiles expressions into a flat            nodes (`state_id > init_val_id`)
        short-circuiting bytecode VM with         • Multiplexes next-state updates
        word-fused bitmask guards/updates           and emits `bad` = NOT(Inv)
      • Groups actions by shared scalar/              │
        bitmask guards (`ActionDispatch`)             ▼
      • Execution modes:                      4. driver (src/driver/mod.rs)
          - Parallel BFS (lock-free 1-word       • Invokes `pono` / `btormc` / `rIC3`
            `AtomicU64Set` or 64 FxHash shards)  • Decodes BTOR2 bit-vector witness
          - Parallel BFS + Liveness (compact       frames back into TLA+ values
            4B/edge CSR + Tarjan/Emerson-Lei)    • Portfolio mode (`--engine auto`):
          - Low-RAM BFS (`--low-mem`: 128-bit      races Native BFS and IC3/PDR
            dual fingerprints + trace replay)
          - Polynomial `SYMMETRY` reduction
          - Auto-gated Stubborn-Set POR
          - Stateless Swarm (symbolic inputs)
```

## Key Engine Techniques

### Tight Bit-Width Inference & FFD Bin Packing
At `NativeEngine` construction time (leaving BTOR2 bitvector sorts untouched), Zorn runs a sound fixed-point range/width pass over every `UInt` state variable and packs all variables into `[u64; W]` words using First-Fit Decreasing bin packing. Many protocol specs that start at 70 to 120 IR bits shrink into a single `u64` word (for example, `EWD840 N=8` packs from 81 IR bits across 2 words down to **20 packed bits in 1 word**).

### Lock-Free 1-Word Deduplication & Persistent Worker Pool
When a packed state fits in `<= 63` bits (1 `u64` word), `src/engine/lockfree.rs` uses zero-dependency open-addressed `AtomicU64Set` and `AtomicU64IdMap` tables (tagging stored words with bit 63 so `0` remains the empty sentinel) driven by a persistent barrier-synced worker pool with cooperative mid-level table growth. Multi-word states fall back seamlessly to 64 lock-sharded `FxHash` tables, and pure state invariants are evaluated **dedup-first** (only once per distinct newly discovered state) while two-state action properties remain evaluated per transition.

### Flat Bytecode VM, Word-Fused Bitmask Ops & `ActionDispatch`
Instead of walking heap-allocated AST nodes during state exploration, `NativeEngine` compiles every `FlatExpr` into a flat `Vec<Inst>` with short-circuiting conditional jumps (`JumpIfFalse`, `JumpIfTrue`) and evaluates against a reusable thread-local scratch stack. Common guard and update patterns (`fast_eq`, `BitSet` membership/absence, constant writes, and self bitset union/difference) are fused into direct word-level bit operations, and actions sharing a scalar guard value or guard prefix are indexed into `ActionDispatch` buckets and `GuardGroup`s so disabled actions are skipped without entering the VM.

### Inline Bit-Packed States & `--low-mem` Mode
Every reachable state is stored inline in `[u64; W]` without per-state heap allocation:
- **Default mode** stores packed states with parent pointers for shortest counterexample trace reconstruction and deadlock detection.
- **`--low-mem` mode** stores only 128-bit dual fingerprints in visited sets and frees each completed BFS level immediately after expanding it, cutting peak RAM by ~3x to 8x on multi-million-state runs. If an invariant, action property, or deadlock violation is found at depth `d`, Zorn automatically runs a targeted depth-bounded replay up to depth `d` to recover and print the full shortest TLA+ counterexample trace.

### Polynomial `SYMMETRY` Canonicalization
When a `.cfg` specifies `SYMMETRY` (`Permutations(S)` or unions of symmetric sets), Zorn analyzes the variable layout at compile time, rejects unsound specs (such as hardcoded symmetric elements or liveness under symmetry), and canonicalizes each state via an $O(k \log k)$ unary fast path or equivariant bucket backtracking for coupled multi-set symmetries (such as `Paxos` over `Acceptor` and `Value`). Counterexample traces are un-permuted back into concrete valid TLA+ transitions.

### Native Liveness & Fairness (`~>`, `[]<>`, `WF_vars`, `SF_vars`)
When a specification includes temporal liveness properties (`P ~> Q`, `[]<>Q`, or `\A x \in S : P(x) ~> Q(x)`), Zorn records a compact 4-byte-per-edge Compressed Sparse Row (CSR) transition graph during parallel BFS, evaluates `P`, `Q`, and fairness enablement/action masks per state and edge, and runs iterative Tarjan SCC decomposition with Emerson-Lei strong-fairness pruning over the `~Q` subgraph reachable from `P /\ ~Q` (or from `Init` for `[]<>Q`):
- Any reachable `~Q` state where no `WF_vars` or `SF_vars` group is enabled is reported as a concrete fair stuttering counterexample trace.
- For each non-trivial SCC, any `SF_vars` group enabled at some state in the SCC without being taken along any non-stuttering edge inside the SCC is pruned by removing its enabled states and re-decomposing the remaining subgraph (exact Emerson-Lei fixed point).
- Any surviving non-trivial SCC where every `WF_vars` group is either disabled at some state in the SCC or taken along some non-stuttering edge inside the SCC is reported as a concrete loop-closing lasso counterexample trace (prefix from `Init` plus cycle back to the loop start).

### Static Read/Write Footprints & Auto-Gated POR
Every `FlatAction` tracks `reads: BTreeSet<usize>` and `writes: BTreeSet<usize>` over `FlatSystem::vars`. Two actions `A` and `B` are statically independent whenever:

`writes(A) ∩ (reads(B) ∪ writes(B)) == ∅` and `writes(B) ∩ (reads(A) ∪ writes(A)) == ∅`

Zorn computes the static independence ratio at compile time and automatically enables Stubborn-Set POR (with Necessary Enabling Sets) when independence is high (and no `CONSTRAINT` / `ACTION_CONSTRAINT` / liveness / symmetry is active), while automatically bypassing POR overhead on tightly coupled specs unless `--force-por` is passed.
