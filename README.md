# Zorn

**Zorn** is a zero-dependency, cross-platform Rust TLA+ compiler and verification engine designed for fast verification and low memory usage on standard developer laptops.

> Zorn verifies statically-shaped standard TLA+ specifications at hardware-native speed and memory, with zero custom syntax (every spec stays 100% valid in TLC), while intentionally leaving dynamically-typed ZF set tricks to TLC.

Zorn infers fixed-width types and layouts statically from `Init`, `CONSTANTS`, and AST usage, compiles the specification into a bit-packed **Flat-IR**, and drives two backends from the exact same IR:

1. **Built-in Native Engine (`--engine native`, default):** Runs standalone with zero external tools. Compiles expressions into a flat short-circuiting bytecode VM over inline bit-packed `[u64; W]` states, using guard-variable bucket dispatch, 64-shard multi-core level-synchronous parallel BFS (`-workers N|auto`), auto-gated Stubborn-Set Partial-Order Reduction (POR), deadlock detection (on by default like TLC, disable with `-deadlock`), native weak and strong fairness liveness checking (`P ~> Q`, `[]<>Q` under `WF_vars` and `SF_vars` via compact CSR + iterative Tarjan / Emerson-Lei SCC with full lasso traces), a 128-bit fingerprint-only `--low-mem` mode with shortest-trace recovery on failure, and stateless Swarm mode for large symbolic integer ranges.
2. **Symbolic IC3/PDR Backend (`--engine ic3` / `--engine auto` / `compile`):** Emits standard **BTOR2** for `pono`, `btormc`, or `rIC3` to prove unbounded safety across $2^{64}+$ states in megabytes of RAM (`--engine auto` races Native and IC3 in parallel when a BTOR2 solver is available).

## Benchmarks (`tlaplus/Examples` & Classic Protocols)

All models below use unmodified standard `.tla` files (see [benchmarks/README.md](benchmarks/README.md) to reproduce). Every run was verified for **exact distinct state and transition parity** across tools (8 workers on Windows 11, AMD Ryzen 5 6000 series, 16 GB RAM):

| Benchmark (8 workers) | States / Transitions | **Zorn** (Wall / Peak RAM) | `everystate` 0.4.6 (Wall / Peak RAM) | TLC 2.19 (Wall / Peak RAM) |
|---|---:|---|---|---|
| `TwoPhaseCommit` (6 RMs) | 50,816 / 402,305 | **0.14 s** / **7.8 MB** | 0.17 s / 87.2 MB | ~2.0 s |
| `TwoPhaseCommit` (7 RMs) | 296,448 / 2,744,705 | **0.78 s** (`--low-mem`) / **17.2 MB** | 0.80 s / 122.0 MB | 3.47 s / 1,178 MB |
| `EWD840` (`N=7`, `WF_vars` liveness) | 172,286 / 4,500,869 | **0.62 s** (live 12 ms) / **87.1 MB** | 0.97 s / 288.9 MB | 15.59 s / 1,454 MB |
| `EWD840` (`N=8`, `WF_vars` liveness) | 786,942 / 26,466,566 | **3.68 s** (live 52 ms) / **486.8 MB** | 5.18 s / 1,151 MB | 53.23 s / 1,653 MB |
| `EWD840` (`N=8`, safety only) | 786,942 / 26,466,566 | **2.78 s** (`--low-mem`, 9.6M t/s) / **33.7 MB** | 3.58 s / 920.9 MB | - |
| `DiningPhilosophers` (`N=9`, 9 `SF_vars`) | 1,332 / 6,978 | **0.10 s** / **6.6 MB** | 1.45 s / 83.7 MB | 7.11 s / 308.5 MB |
| `DiningPhilosophers` (`N=11`, 11 `SF_vars`) | 6,382 / 40,627 | **0.79 s** / **8.3 MB** | 33.23 s / 108.2 MB | >150 s (timeout) |

Also verified on `DieHard` (6-step optimal trace in 0.07 ms), `MissionariesAndCannibals` (11-step optimal trace in 4.3 ms), and `Peterson` (exact 42 states / 76 transitions in 0.08 ms engine time).

## Supported Standard TLA+ Features

- `SPECIFICATION Spec` (as well as explicit `INIT` / `NEXT`), `CHECK_DEADLOCK`, `CONSTANTS`, `VARIABLES`, `LET ... IN` (including parametric local operators), `IF/THEN/ELSE`, `CASE ... [] OTHER -> ...`, `CHOOSE`, `DOMAIN`, `UNION`, `ENABLED`, `<=>`, `=<`, `*`, `\div`, `%`, unary `-`
- Booleans, bounded integers (`--int-width B`), interned string enums, records, finite-domain functions (`[D |-> ...]` and `[D -> C]`), nested 2D maps, chained `EXCEPT` (`![w][a].field = ...`, `![i].uses = ...`), sequential primed references (`small' = small - (big' - big)`)
- Bounded `Sequences` (`<<>>`, `Append`, `Len`, `Head`, `Tail`, `1..Len(s)`)
- Finite bitsets (`BitSet`, `IntBitSet`, `PairBitSet` for `<<int, enum>>` sets), `SUBSET`, `Cardinality`, `\subseteq`, `\cup` / `\union`, `\cap` / `\intersect`, `\`, `{x \in S : P(x)}`, `{f(x) : x \in S}`
- State invariants (`INVARIANTS`), deadlock checking (`-deadlock` to disable), two-state action properties (`[][P]_vars`), and temporal liveness (`P ~> Q`, `[]<>Q`, `\A x \in S : ...`) under both weak fairness (`WF_vars`) and strong fairness (`SF_vars`)

## Quickstart (Windows, Linux, macOS)

```bash
cargo test --release
cargo build --release
```

### CLI Usage

```text
zorn check   <spec.tla> [<spec.cfg>] [-config <file>] [--engine native|ic3|auto] [-workers N|auto] [--low-mem] [--no-liveness] [--no-deadlock|-deadlock] [--no-por|--force-por] [--max-states N] [--int-width B] [--solver <bin>]
zorn compile <spec.tla> [<spec.cfg>] [-o <out.btor2>] [--int-width B]
```

### Run Standalone (Zero External Tools Required)

```bash
# Exhaustive bit-packed BFS + Stubborn-Set POR on ParallelWorkers (6 workers)
./target/release/zorn check examples/parallel_workers.tla examples/parallel_workers.cfg

# Exhaustive parallel BFS on Two-Phase Commit (6 RMs, 50,816 states)
./target/release/zorn check examples/two_phase_commit.tla examples/two_phase_commit_6rm.cfg -workers auto

# Official tlaplus/Examples: EWD840 with weak fairness liveness (786,942 states)
./target/release/zorn check benchmarks/specs/EWD840.tla benchmarks/specs/EWD840_N8.cfg --int-width 8 -workers auto

# Official tlaplus/Examples: DiningPhilosophers with 11 strong fairness constraints
./target/release/zorn check benchmarks/specs/DiningPhilosophers.tla benchmarks/specs/DiningPhilosophers_N11.cfg --int-width 8 -workers auto

# Low-RAM 128-bit fingerprint-only mode (33.7 MB RAM for 786,942 states / 26.5M transitions)
./target/release/zorn check benchmarks/specs/EWD840.tla benchmarks/specs/EWD840_N8.cfg --int-width 8 -workers auto --low-mem

# Intentionally buggy Bank Transfer (prints readable TLA+ counterexample trace)
./target/release/zorn check examples/bank_transfer_buggy.tla examples/bank_transfer_buggy.cfg
```

### Run Symbolic IC3/PDR via `pono`, `btormc`, or `rIC3` (Unbounded $2^{64}+$ Proofs)

Zorn auto-detects `rIC3`, `pono`, and `btormc` via `ZORN_SOLVER`, `PATH`, or `OSS_CAD_SUITE` (or accepts `--solver <path>`). On Windows, prebuilt `pono.exe` and `btormc.exe` are available via the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build/releases).

```bash
# Prove 64-bit BankTransfer unbounded safe via IC3/PDR (or --engine auto portfolio)
./target/release/zorn check examples/bank_transfer_64bit.tla --engine auto

# Emit standalone BTOR2 for external solvers
./target/release/zorn compile examples/two_phase_commit.tla examples/two_phase_commit.cfg -o two_phase_commit.btor2
```

## Tested Environment

- Windows 11 (x64), AMD Ryzen 5 6000 series, 16 GB RAM, Rust `stable-x86_64-pc-windows-msvc`
- Symbolic IC3/PDR backend verified with OSS CAD Suite (`pono` / `btormc`)
