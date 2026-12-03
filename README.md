# Zorn

[![CI](https://github.com/athif23/zorn/actions/workflows/ci.yml/badge.svg)](https://github.com/athif23/zorn/actions/workflows/ci.yml)

**A fast, zero-dependency TLA+ compiler and model checker written in Rust.**

Zorn compiles statically-shaped standard TLA+ specifications into a bit-packed **Flat-IR** and verifies them standalone (no Java or TLC required). It adds zero custom syntax so every spec stays 100% valid in TLC, and intentionally rejects dynamically-typed ZF set tricks (such as heterogeneous sets) by design.

## Highlights

- **Bit-packed Native Engine (default):** Flat short-circuiting bytecode VM over inline `[u64; W]` states, guard-variable bucket dispatch, 64-shard parallel BFS (`-workers auto`), and auto-gated Stubborn-Set POR.
- **Safety, Deadlock & Fairness Liveness:** Verifies state invariants, deadlocks (on by default; disable with `-deadlock`), two-state action properties (`[][P]_vars`), and temporal liveness (`P ~> Q`, `[]<>Q`) under both weak fairness (`WF_vars`) and strong fairness (`SF_vars`) with concrete lasso traces.
- **Low-Memory Mode (`--low-mem`):** 128-bit dual-fingerprint BFS that cuts peak RAM ~3x to 4x on large state spaces while automatically recovering the shortest counterexample trace if a bug is found.
- **Symbolic IC3/PDR (`--engine ic3` / `--engine auto`):** Emits standard **BTOR2** for `pono`, `btormc`, or `rIC3` to prove unbounded safety over $2^{64}+$ states; `--engine auto` races Native and IC3 in parallel when a solver is available.
- **Zero External Dependencies:** Compiles offline on Windows, Linux, and macOS using only the Rust standard library.

## Benchmarks

All models below use unmodified standard `.tla` specifications (from [`tlaplus/Examples`](https://github.com/tlaplus/Examples) and `examples/`; see [benchmarks/README.md](benchmarks/README.md) to reproduce). Every run was verified for **exact distinct state and transition parity** across tools (8 workers):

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

# Lamport Paxos (tagged-union messages, -1 sentinels, dual SYMMETRY: 17,153 canonical states in ~0.23 s)
zorn check examples/paxos.tla examples/paxos.cfg --int-width 8 -workers auto --low-mem

# EWD840 termination detection with WF_vars liveness (786,942 states)
zorn check benchmarks/specs/EWD840.tla benchmarks/specs/EWD840_N8.cfg --int-width 8 -workers auto

# DiningPhilosophers with 11 SF_vars strong fairness constraints
zorn check benchmarks/specs/DiningPhilosophers.tla benchmarks/specs/DiningPhilosophers_N11.cfg --int-width 8 -workers auto

# Low-RAM fingerprint-only mode (33.7 MB RAM for 786,942 states / 26.5M transitions)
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

- **Structure & config:** `SPECIFICATION`, `INIT` / `NEXT`, `CHECK_DEADLOCK`, `SYMMETRY` (`Permutations(S)` and unions), `CONSTANTS`, `VARIABLES`, multi-file `EXTENDS`, `INSTANCE Mod [WITH ...]` and named `M == INSTANCE Mod [WITH ...]` with qualified `M!Op`, `LET ... IN` (including parametric local ops), `IF/THEN/ELSE`, `CASE ... [] OTHER -> ...`
- **Expressions:** `CHOOSE`, `DOMAIN`, `UNION`, `ENABLED`, `<=>`, `=<`, `+`, `-`, `*`, `\div`, `%`, unary `-`, sequential primed references (`small' = small - (big' - big)`), primed zero-arg operators (`terminated'`)
- **Data types:** booleans, fixed-width unsigned/signed integers (`--int-width B`, including `-1` and `Option<Int>` sentinels), interned string/model-value enums, records, compile-time tagged-union message record sets (e.g., `Paxos` `msgs`), finite-domain maps (`[D |-> ...]` and `[D -> C]`), nested 2D maps, chained `EXCEPT`, bounded `Sequences` (`<<>>`, `Append`, `Len`, `Head`, `Tail`, `1..Len(s)`), and bitsets (`BitSet`, `IntBitSet`, `PairBitSet`, `SUBSET`, `Cardinality`, `\subseteq`, `\cup` / `\union`, `\cap` / `\intersect`, `\`, set filters, set maps)
- **Properties:** state invariants (`INVARIANTS`), deadlocks, two-state action properties (`[][P]_vars`), safety refinement checking (`PROPERTY M!Spec` verifying `M!Init` and `[][M!Next]_M!vars` with abstract stuttering), and liveness (`P ~> Q`, `[]<>Q`, quantified obligations) under `WF_vars` and `SF_vars`

## Documentation & Contributing

- [ARCHITECTURE.md](ARCHITECTURE.md): 5-stage compiler and engine architecture
- [benchmarks/README.md](benchmarks/README.md): benchmark specs and reproduction scripts
- [CONTRIBUTING.md](CONTRIBUTING.md): local checks and Conventional Commits guide
- [LICENSE](LICENSE): MIT

## Tested Environment

- Windows 11 (x64), AMD Ryzen 5 6000 series, 16 GB RAM, Rust `stable-x86_64-pc-windows-msvc`
- Symbolic IC3/PDR verified with OSS CAD Suite (`pono` / `btormc`)
