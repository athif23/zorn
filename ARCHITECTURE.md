# Zorn Architecture

## Design Principle

Standard TLA+ models state transitions in untyped ZF set theory, which forces general-purpose explicit-state checkers to allocate heap objects and hash maps at every step. Zorn keeps **100% standard TLA+ syntax** and statically recovers a **fixed-width, hardware-native transition IR (`FlatSystem`)** from `Init` and `CONSTANTS`.

The same compiled `FlatSystem` drives both verification backends:

1. **Native Engine (`src/engine/mod.rs`):** Bit-packed explicit-state model checker with a flat short-circuiting bytecode VM, multi-core parallel BFS, deadlock detection (`-deadlock`), Stubborn-Set Partial-Order Reduction (POR), native Tarjan SCC / Emerson-Lei liveness checking (`P ~> Q`, `[]<>Q`, `WF_vars`, and `SF_vars`) with concrete lasso traces, a 128-bit dual-fingerprint `--low-mem` mode with shortest-trace replay, and stateless Swarm simulation.
2. **Symbolic IC3/PDR Backend (`src/btor2/mod.rs` + `src/driver/mod.rs`):** Emits valid BTOR2 models for hardware model checkers (`pono`, `btormc`, `rIC3`) to prove unbounded safety over $2^{64}+$ states in megabytes of RAM. In `--engine auto` portfolio mode, Zorn races the Native Engine and Symbolic IC3 backend in parallel when a solver is detected.

## 5-Stage Pipeline

```text
  spec.tla + spec.cfg
          │
          ▼
  1. frontend (src/frontend/{lexer,ast,parser,mod}.rs)
     Produces ModuleAst + ConfigAst (standard TLA+ & TLC .cfg)
          │
          ▼
  2. ir::lower (src/ir/{mod,lower}.rs)
     • Resolves SPECIFICATION, CONSTANTS, CHECK_DEADLOCK, and finite universes
     • Infers fixed-width scalar types and recursive VarLayout trees:
         - Scalar: Bool (1b), UInt(B), Enum (ceil(log2 N)), BitSet, IntBitSet (64b), PairBitSet
         - Aggregate: Record, Map (including nested 2D maps), bounded Seq
     • Lowers quantifiers:
         - Finite sets, SUBSET, and dynamic bitsets -> unrolled FlatActions
         - Large integer ranges (lo..hi) -> symbolic input wire + range guard
     • Performs compile-time constant folding and AST-based integer-symbol inference
     • Extracts per-action read/write footprints, two-state action properties,
       weak/strong fairness groups (WF_vars, SF_vars), and liveness obligations (P ~> Q, []<>Q)
          │
          ├───────────────────────────────────────────┐
          ▼                                           ▼
  3a. engine (src/engine/mod.rs)              3b. btor2::emit (src/btor2/mod.rs)
      • Compiles guards, updates, invariants,     • Encodes action selection as a
        action props, and liveness predicates       primary `input` wire (`act_id`)
        into a flat short-circuiting bytecode VM  • Emits init constants before state
      • Packs states inline into `[u64; W]`         nodes (valid BTOR2 ordering)
        (no per-state heap allocation)            • Multiplexes next-state updates
      • Indexes actions by guard-variable           and emits `bad` = NOT(Inv)
        equality buckets for O(1) dispatch            │
      • Execution modes:                              ▼
          - Parallel BFS (64 FxHash shards)   4. driver (src/driver/mod.rs)
          - Parallel BFS + Liveness (compact     • Invokes `pono` / `btormc` / `rIC3`
            4B/edge CSR + Tarjan/Emerson-Lei)    • Decodes BTOR2 bit-vector witness
          - Low-RAM BFS (`--low-mem`: 128-bit      frames back into TLA+ values
            dual fingerprints + trace replay)    • Portfolio mode (`--engine auto`):
          - Auto-gated Stubborn-Set POR            races Native BFS and IC3/PDR
          - Stateless Swarm (symbolic inputs)
```

## Key Engine Techniques

### Flat Bytecode VM & Guard-Variable Dispatch
Instead of walking heap-allocated AST nodes during state exploration, `NativeEngine` compiles every `FlatExpr` into a flat `Vec<Inst>` with short-circuiting conditional jumps (`JumpIfFalse`, `JumpIfTrue`) and evaluates against a reusable thread-local scratch stack. Actions whose guards constrain a common scalar variable (such as a status or phase field) are grouped into value-indexed dispatch buckets so disabled actions are skipped without evaluating their bytecode.

### Inline Bit-Packed States & `--low-mem` Mode
Every reachable state is packed tightly into a fixed-size `[u64; W]` array (`W = ceil(total_bits / 64)`), eliminating per-state heap allocations and pointer chasing.
- **Default mode** stores packed states in 64 lock-sharded `FxHash` tables with parent pointers for shortest counterexample trace reconstruction and deadlock detection.
- **`--low-mem` mode** stores only 128-bit dual fingerprints in the 64 sharded visited sets and frees each completed BFS level immediately after expanding it, cutting peak RAM by ~3x to 4x on multi-million-state runs. If an invariant, action property, or deadlock violation is found at depth `d`, Zorn automatically runs a targeted depth-bounded replay up to depth `d` to recover and print the full shortest TLA+ counterexample trace.

### Native Liveness & Fairness (`~>`, `[]<>`, `WF_vars`, `SF_vars`)
When a specification includes temporal liveness properties (`P ~> Q`, `[]<>Q`, or `\A x \in S : P(x) ~> Q(x)`), Zorn records a compact 4-byte-per-edge Compressed Sparse Row (CSR) transition graph during parallel BFS, evaluates `P`, `Q`, and fairness enablement/action masks per state and edge, and runs iterative Tarjan SCC decomposition with Emerson-Lei strong-fairness pruning over the `~Q` subgraph reachable from `P /\ ~Q` (or from `Init` for `[]<>Q`):
- Any reachable `~Q` state where no `WF_vars` or `SF_vars` group is enabled is reported as a concrete fair stuttering counterexample trace.
- For each non-trivial SCC, any `SF_vars` group enabled at some state in the SCC without being taken along any non-stuttering edge inside the SCC is pruned by removing its enabled states and re-decomposing the remaining subgraph (exact Emerson-Lei fixed point).
- Any surviving non-trivial SCC where every `WF_vars` group is either disabled at some state in the SCC or taken along some non-stuttering edge inside the SCC is reported as a concrete loop-closing lasso counterexample trace (prefix from `Init` plus cycle back to the loop start).

### Static Read/Write Footprints & Auto-Gated POR
Every `FlatAction` tracks `reads: BTreeSet<usize>` and `writes: BTreeSet<usize>` over `FlatSystem::vars`. Two actions `A` and `B` are statically independent whenever:

`writes(A) ∩ (reads(B) ∪ writes(B)) == ∅` and `writes(B) ∩ (reads(A) ∪ writes(A)) == ∅`

Zorn computes the static independence ratio at compile time and automatically enables Stubborn-Set POR (with Necessary Enabling Sets) when independence is high (for example, disjoint workers or resource managers), while automatically bypassing POR overhead on tightly coupled specs unless `--force-por` is passed.
