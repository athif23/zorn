# Zorn

[![CI](https://github.com/athif23/zorn/actions/workflows/ci.yml/badge.svg)](https://github.com/athif23/zorn/actions/workflows/ci.yml)

**A fast, zero-dependency TLA+ compiler and model checker written in Rust.**

Zorn compiles statically-shaped standard TLA+ specifications into a bit-packed **Flat-IR** and verifies them standalone (no Java, TLC, or external build step required). It adds zero custom syntax so every spec stays 100% valid in TLC, and fails closed on dynamically-typed ZF set patterns (such as heterogeneous sets or arbitrary-depth recursive structures) by design.

## Highlights

- **Bit-Packed Native Engine (default):** Compiles specs in a few milliseconds into a flat short-circuiting bytecode VM with sound fixed-point bit-width tightening, First-Fit Decreasing `[u64; W]` state packing, word-fused bitmask guards/updates, grouped `ActionDispatch`, lock-free `AtomicU64Set`/`AtomicU64IdMap` deduplication for 1-word states, persistent barrier-synced worker threads (`-workers auto`), and auto-gated Stubborn-Set POR.
- **Exact Polynomial `SYMMETRY`:** Supports `Permutations(S)` and symmetry unions (including coupled multi-set symmetries like `Paxos`) via an $O(k \log k)$ unary fast path and equivariant bucket backtracking, with concrete trace recovery when a violation is found.
- **Safety, Deadlock, Refinement & Fairness Liveness:** Checks state invariants, deadlocks (on by default; disable with `-deadlock`), two-state action properties (`[][P]_vars`), safety refinement (`PROPERTY M!Spec`), and temporal liveness (`P ~> Q`, `[]<>Q`, `[]P`) under both weak fairness (`WF_vars`) and strong fairness (`SF_vars`) with concrete lasso traces.
- **Low-Memory Mode (`--low-mem`):** 128-bit dual-fingerprint BFS that cuts peak RAM ~3x to 8x on large state spaces while automatically recovering the shortest counterexample trace if a bug is found.
- **Symbolic IC3/PDR (`--engine ic3` / `--engine auto`):** Emits standard **BTOR2** for `pono`, `btormc`, or `rIC3` to prove unbounded safety over $2^{64}+$ states; `--engine auto` races Native and IC3 in parallel when a solver is available.
- **Broad Standard TLA+ Compatibility, Zero Dependencies:** Verified on **61 / 191** exhaustive-search models from [`tlaplus/Examples`](https://github.com/tlaplus/Examples) with **0 soundness mismatches** against TLC (including `EWD840`, `EWD998`, `Paxos`, `FastPaxos`, `TwoPhaseCommit`, `MultiCarElevator`, `DiningPhilosophers`, `StaleViewShrink`, `MCInnerFIFO`, and `CigaretteSmokers`), and compiles offline using only the Rust standard library.

## Benchmarks

All models below use unmodified standard `.tla` specifications (from [`tlaplus/Examples`](https://github.com/tlaplus/Examples) and `examples/`; see [benchmarks/README.md](benchmarks/README.md) to reproduce). Every run was verified for **exact distinct state and transition parity** across tools (8 workers):

| Benchmark (8 workers) | States / Transitions | **Zorn 0.3** (Wall / Peak RAM) | `everystate` 0.4.6 (Wall / Peak RAM) | TLC 2.19 (Wall / Peak RAM) |
|---|---:|---|---|---|
| `TwoPhaseCommit` (6 RMs) | 50,816 / 402,305 | **0.10 s** (24 ms search) / **7.9 MB** | 0.17 s / 87.2 MB | ~2.0 s |
| `TwoPhaseCommit` (7 RMs) | 296,448 / 2,744,705 | **0.14 s** (93 ms, 29.7M t/s) / **15.0 MB** | 0.80 s / 122.0 MB | 3.47 s / 1,178 MB |
| `EWD840` (`N=7`, `WF_vars` liveness) | 172,286 / 4,500,869 | **0.19 s** (live 12 ms) / **47.5 MB** | 0.97 s / 288.9 MB | 15.59 s / 1,454 MB |
| `EWD840` (`N=8`, `WF_vars` liveness) | 786,942 / 26,466,566 | **0.65 s** (live 47 ms, 44.6M t/s) / **234.8 MB** | 5.18 s / 1,151 MB | 53.23 s / 1,653 MB |
| `EWD840` (`N=8`, safety only) | 786,942 / 26,466,566 | **0.50 s** (`--low-mem`, 58.8M t/s) / **31.0 MB** | 3.58 s / 920.9 MB | - |
| `DiningPhilosophers` (`N=9`, 9 `SF_vars`) | 1,332 / 6,978 | **0.10 s** (32 ms search) / **7.2 MB** | 1.45 s / 83.7 MB | 7.11 s / 308.5 MB |
| `DiningPhilosophers` (`N=11`, 11 `SF_vars`) | 6,382 / 40,627 | **0.30 s** (248 ms search) / **9.1 MB** | 33.23 s / 108.2 MB | >150 s (timeout) |
| `Paxos` (`MaxBal=2`, dual `SYMMETRY`) | 17,153 / 129,478 | **0.55 s** (167 ms search) / **12.3 MB** | - | - |

Also verified on `DieHard` (6-step optimal trace in 0.07 ms), `MissionariesAndCannibals` (11-step optimal trace in 4.3 ms), `Peterson` (exact 42 states / 76 transitions in 0.08 ms), and `FastPaxos` (exact 25,617 states matching TLC).

## How Zorn Compares & When to Use It

Zorn sits in a specific sweet spot: **hardware-speed CPU verification + symbolic IC3 proofs on statically-shaped standard TLA+, with millisecond compile times and zero dependencies**. See [COMPARISON.md](COMPARISON.md) for a full, tool-by-tool breakdown against **TLC**, **Apalache**, **`tla2` / `everystate`**, **IronTLA**, and **Warpspec**.

| Tool | Execution Model | Startup / Compile | Best Fit |
|---|---|---|---|
| **Zorn** | Static bit-packed bytecode VM + BTOR2/IC3 | **2 to 10 ms** (zero deps) | Fast CPU iteration, `WF`/`SF` liveness, large `SYMMETRY`, low-RAM checks, $2^{64}+$ IC3 proofs on finite-shaped specs |
| **TLC** | JVM explicit-state interpreter | ~1 to 3 s | Full TLA+ language coverage, dynamic ZF sets, Java CommunityModules, reference oracle |
| **`tla2` / `everystate`** | Rust explicit-state interpreter | <50 ms | Faster drop-in alternative to TLC when your spec uses dynamic TLA+ constructs Zorn rejects |
| **Apalache** | Symbolic SMT / BMC (Z3) | Seconds | Symbolic proofs over rich/unbounded data structures and inductive invariants |
| **Warpspec** | AOT Rust / CUDA GPU codegen | ~10 to 50 s | Massive explicit safety searches ($10^8+$ states) when a CUDA GPU is available |

- **Choose Zorn** when your spec models a protocol, state machine, distributed algorithm, or bounded system and you want sub-second feedback, low RAM, native `WF`/`SF` liveness, polynomial `SYMMETRY`, or unbounded IC3 proofs in a single zero-dependency binary.
- **Choose TLC or `tla2`/`everystate`** when your spec relies on untyped/heterogeneous sets, unbounded sequences, recursive functions, or Java-backed modules (`IOUtils`, `SVG`, `TLCExt!Trace`).
- **Choose Apalache** for deep symbolic SMT reasoning beyond fixed-width bitvectors, or **Warpspec** for massive GPU-accelerated safety runs where a 10 to 50 s compile time pays off.

## Install

### Prebuilt Binaries (No Rust Required)

Download the archive for your platform (Linux x64, Windows x64, macOS arm64 / x64) from [GitHub Releases](https://github.com/athif23/zorn/releases), extract `zorn` (`zorn.exe` on Windows), and place it on your `PATH`.

### With Cargo

```bash
# From crates.io (compiles offline in seconds with zero external dependencies)
cargo install zorn

# Or fetch the prebuilt GitHub Release binary directly with cargo-binstall
cargo binstall zorn

# Or install the latest commit from GitHub
cargo install --git https://github.com/athif23/zorn
```

### Build From Source

```bash
git clone https://github.com/athif23/zorn.git
cd zorn
cargo test --release
cargo build --release
```

## Quickstart

### Standalone Checks (No External Tools)

```bash
# Two-Phase Commit (6 RMs, 50,816 states)
zorn check examples/two_phase_commit.tla examples/two_phase_commit_6rm.cfg -workers auto

# Lamport Paxos (tagged-union messages, -1 sentinels, dual SYMMETRY: 17,153 canonical states)
zorn check examples/paxos.tla examples/paxos.cfg --int-width 8 -workers auto --low-mem

# EWD840 termination detection with WF_vars liveness (786,942 states in ~0.65 s)
zorn check benchmarks/specs/EWD840.tla benchmarks/specs/EWD840_N8.cfg --int-width 8 -workers auto

# DiningPhilosophers with 11 SF_vars strong fairness constraints (~0.30 s)
zorn check benchmarks/specs/DiningPhilosophers.tla benchmarks/specs/DiningPhilosophers_N11.cfg --int-width 8 -workers auto

# Low-RAM fingerprint-only mode (31 MB RAM for 786,942 states / 26.5M transitions in ~0.50 s)
zorn check benchmarks/specs/EWD840.tla benchmarks/specs/EWD840_N8.cfg --int-width 8 -workers auto --low-mem

# Buggy spec (prints shortest TLA+ counterexample trace)
zorn check examples/bank_transfer_buggy.tla examples/bank_transfer_buggy.cfg
```

### Symbolic IC3/PDR & BTOR2 Export

Zorn auto-detects `rIC3`, `pono`, and `btormc` via `ZORN_SOLVER`, `PATH`, or `OSS_CAD_SUITE` (or `--solver <path>`). Prebuilt Windows binaries for `pono` and `btormc` are available in the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build/releases).

```bash
# Prove 64-bit BankTransfer unbounded safe (portfolio Native + IC3)
zorn check examples/bank_transfer_64bit.tla --engine auto

# Export standalone BTOR2
zorn compile examples/two_phase_commit.tla examples/two_phase_commit.cfg -o two_phase_commit.btor2
```

## CLI Usage

```text
zorn check   <spec.tla> [<spec.cfg>] [-config <file>] [--engine native|ic3|auto] [-workers N|auto] [--low-mem] [--no-liveness] [--no-deadlock|-deadlock] [--no-por|--force-por] [--no-symmetry] [--max-states N] [--int-width B] [--solver <bin>]
zorn compile <spec.tla> [<spec.cfg>] [-o <out.btor2>] [--int-width B]
```

## Supported Standard TLA+ Subset

- **Structure & config:** `SPECIFICATION`, `INIT` / `NEXT`, `CHECK_DEADLOCK`, `CONSTRAINT`, `ACTION_CONSTRAINT`, `SYMMETRY` (`Permutations(S)` and unions), `CONSTANTS` (including `X <- Op` and `X <- [Mod] Op` overrides and set-of-sets), `VARIABLES`, multi-file `EXTENDS`, `INSTANCE Mod [WITH ...]` and named `M == INSTANCE Mod [WITH ...]` with qualified `M!Op`, `LET ... IN` (including parametric local ops), `IF/THEN/ELSE`, `CASE ... [] OTHER -> ...`, `LAMBDA`, higher-order `Op(_)` parameters, and `Init` filter conjuncts
- **Standard & CommunityModules built-ins:** `Naturals`, `Integers`, `FiniteSets`, `Sequences`, `TLC` (`:>`, `@@`), plus built-in static implementations for common `CommunityModules` (`Functions`, `FiniteSetsExt`, `SequencesExt`, `Folds`, `TLCExt`, `Bitwise`, `Relation`, `Graphs`, `UndirectedGraphs`, `BagsExt`: `FoldSet`, `FoldFunction`, `FoldFunctionOnSet`, `ReduceSet`, `Quantify`, `Min`, `Max`, `Range`, `ToSet`, `IsFiniteSet`, `SelectSeq`) and TLAPS proof-only modules
- **Expressions:** `CHOOSE` (over static sets and dynamic bitsets), `DOMAIN`, `UNION`, `ENABLED`, `<=>`, `=<` / `\leq`, `>=` / `\geq`, `/=` / `#`, `+`, `-`, `*`, `\div`, `%` (TLA+ Euclidean modulo), unary `-`, sequential primed references, postfix prime (`op(x)'`), `\X` Cartesian products, tuple binders (`<<x, y>> \in ...`)
- **Data types:** booleans, fixed-width unsigned/signed integers (`--int-width B`, including `-1` and multi-sentinel `OptInt` unions such as `Floor \cup Elevator`), interned string/model-value enums, records and `RecordSet` expansion, compile-time tagged-union message record sets (e.g., `Paxos` / `FastPaxos` `msgs`), fixed-arity tuples, finite-domain maps (`[D |-> ...]` and `[D -> C]`), nested 2D maps, chained `EXCEPT`, bounded `Sequences` (`<<>>`, `Append`, `Len`, `Head`, `Tail`, canonical sliding windows `Tail(Append(s, x))`, `1..Len(s)`, `Seq(S)`), and bitsets (`BitSet`, `IntBitSet`, `PairBitSet`, `SUBSET`, `Cardinality`, `\subseteq`, `\cup` / `\union`, `\cap` / `\intersect`, `\`, set filters, set maps)
- **Properties:** state invariants (`INVARIANTS` and pure-state `[]P` under `PROPERTIES`), deadlocks, two-state action properties (`[][P]_vars`), safety refinement checking (`PROPERTY M!Spec` verifying `M!Init` and `[][M!Next]_M!vars` with abstract stuttering), and liveness (`P ~> Q`, `[]<>Q`, quantified obligations) under `WF_vars` and `SF_vars` (including tuple subscripts `WF_<<...>>`)

## Documentation & Contributing

- [COMPARISON.md](COMPARISON.md): detailed comparison against TLC, Apalache, `tla2` / `everystate`, IronTLA, and Warpspec
- [ARCHITECTURE.md](ARCHITECTURE.md): 5-stage compiler and engine architecture
- [benchmarks/README.md](benchmarks/README.md): benchmark specs and reproduction scripts
- [CONTRIBUTING.md](CONTRIBUTING.md): local checks and Conventional Commits guide
- [LICENSE](LICENSE): MIT

## Tested Environment

- Windows 11 (x64), AMD Ryzen 5 6000 series, 16 GB RAM, Rust `stable-x86_64-pc-windows-msvc`
- Symbolic IC3/PDR verified with OSS CAD Suite (`pono` / `btormc`)
