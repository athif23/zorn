# Zorn Benchmarks

This directory contains unmodified specifications from the official MIT-licensed [`tlaplus/Examples`](https://github.com/tlaplus/Examples) repository alongside scaled `.cfg` configurations and reproduction scripts so anyone can verify Zorn's state parity, speed, and memory usage locally.

![Zorn 0.3 Speed Benchmark](../docs/images/zorn-speed.png)

![Zorn 0.3 Bit-Packing and RAM](../docs/images/zorn-packing.png)

## Methodology & Test Environment

- **Hardware:** Windows 11 (x64), AMD Ryzen 5 6000 series, 16 GB RAM
- **Toolchain:** Rust `stable-x86_64-pc-windows-msvc`, `cargo build --release` (zero external `[dependencies]`)
- **Measurement:** Wall-clock time measures full process lifetime (parsing, lowering, model checking, and teardown); search time reports the native engine exploration duration printed by Zorn. Peak RAM is process peak working set (`PeakWorkingSet64`).
- **Soundness parity:** Every model below was checked for **exact distinct state count** (and exact transition count where applicable) against TLC 2.19.

## Core Suite (8 Workers, Exact TLC Parity)

| Benchmark | States / Transitions | **Zorn 0.3** (Wall / Search / Peak RAM) | `everystate` 0.4.6 (Wall / Peak RAM) | TLC 2.19 (Wall / Peak RAM) |
|---|---:|---|---|---|
| `TwoPhaseCommit` (6 RMs) | 50,816 / 402,305 | **0.10 s** (24 ms) / **7.9 MB** | 0.17 s / 87.2 MB | ~2.0 s |
| `TwoPhaseCommit` (7 RMs) | 296,448 / 2,744,705 | **0.14 s** (93 ms, 29.7M t/s) / **15.0 MB** | 0.80 s / 122.0 MB | 3.47 s / 1,178 MB |
| `TwoPhaseCommit` (7 RMs, `--low-mem`) | 296,448 / 2,744,705 | **0.15 s** (92 ms, 29.8M t/s) / **12.2 MB** | - | - |
| `EWD840` (`N=7`, `WF_vars` liveness) | 172,286 / 4,500,869 | **0.19 s** (130 ms, live 12 ms) / **47.5 MB** | 0.97 s / 288.9 MB | 15.59 s / 1,454 MB |
| `EWD840` (`N=8`, `WF_vars` liveness) | 786,942 / 26,466,566 | **0.65 s** (593 ms, live 47 ms, 44.6M t/s) / **234.8 MB** | 5.18 s / 1,151 MB | 53.23 s / 1,653 MB |
| `EWD840` (`N=8`, safety only `--low-mem`) | 786,942 / 26,466,566 | **0.50 s** (450 ms, **58.8M t/s**) / **31.0 MB** | 3.58 s / 920.9 MB | - |
| `DiningPhilosophers` (`N=9`, 9 `SF_vars`) | 1,332 / 6,978 | **0.10 s** (32 ms) / **7.2 MB** | 1.45 s / 83.7 MB | 7.11 s / 308.5 MB |
| `DiningPhilosophers` (`N=11`, 11 `SF_vars`) | 6,382 / 40,627 | **0.30 s** (248 ms) / **9.1 MB** | 33.23 s / 108.2 MB | >150 s (timeout) |

## CPU Comparison vs. Warpspec 0.1.0

Warpspec's primary target is **CUDA GPU** acceleration, which was not benchmarked here (the test machine is a CPU-only AMD Ryzen laptop with no NVIDIA GPU). On CPU on the same hardware, both tools verify exact TLC state parity:

| Benchmark | Distinct States | **Zorn 0.3** (Search / Wall) | Warpspec 0.1.0 CPU (Search / Warm Wall / Cold Wall) | Notes |
|---|---:|---|---|---|
| `EWD840` (`N=8`) | 786,942 | **0.45 s** / **0.50 s** (`--low-mem`) or **0.59 s** / **0.65 s** (`WF` live) | 2.56 s / 31.6 s / 52.3 s | Zorn compiles in ~4 ms (zero deps); Warpspec invokes `rustc` |
| `TwoPhaseCommit` (7 RMs) | 296,448 | **0.09 s** / **0.14 s** | 0.13 s / 0.32 s / 10.3 s | Both match exact 296,448 states |
| `Paxos` (`MaxBal=2`, dual `SYMMETRY`) | 17,153 | **0.17 s** / **0.55 s** | 0.44 s / 0.89 s / 31.3 s | Both match exact 17,153 canonical states |
| `TwoPhaseCommit` (16 RMs, `16!` `SYMMETRY`) | 21,335 | **0.15 s** | Fails (>40,320 symmetry cap) | Zorn uses polynomial canonicalization |

## Polynomial `SYMMETRY` & Protocol Models

| Benchmark | Canonical States | Zorn 0.3 Search Time | Notes |
|---|---:|---:|---|
| `TwoPhaseCommit` (8 RMs, `Permutations(RM)`, `8!`) | 1,461 | **7.3 ms** | Exact TLC symmetry parity |
| `TwoPhaseCommit` (16 RMs, `Permutations(RM)`, `16!`) | 21,335 | **153 ms** | Polynomial canonicalizer (no permutation enumeration) |
| `Paxos` (`MaxBal=2`, dual `Acceptor` + `Value` `SYMMETRY`) | 17,153 | **167 ms** (0.55 s wall / 12.3 MB) | Tagged-union `msgs`, `-1` sentinels, exact TLC parity |
| `FastPaxos` (`tlaplus/Examples`) | 25,617 | <1 s | Exact TLC state parity |
| `MCInnerFIFO` (`tlaplus/Examples`, `qLen=3`) | 3,864 | 12 ms | Canonical `Tail` sequence zeroing, exact TLC parity |
| `Peterson` (`tlaplus/Examples`, refinement `Lock!Spec`) | 42 | 0.08 ms | Exact 42 states / 76 transitions |
| `DieHard` / `MissionariesAndCannibals` | - | 0.07 ms / 4.3 ms | Shortest optimal counterexample traces (6 / 11 steps) |

## `tlaplus/Examples` Corpus Coverage (191 Exhaustive Models)

Across the 191 unique exhaustive-search models in [`tlaplus/Examples`](https://github.com/tlaplus/Examples) (tested with `--engine native --max-states 2000000` and an 8 s per-model timeout):

- **Compiled by Zorn 0.3:** **61 / 191** (8 bounded-safe at cap, 2 timeouts at 8 s)
- **Matched TLC oracle:** **59 / 59 completed models** (**0 soundness mismatches**, **0 panics**)
- **Verified model families include:** `EWD840`, `EWD998`, `Paxos`, `FastPaxos`, `TwoPhaseCommit`, `MultiCarElevator` (all 5 configs), `StaleViewShrink`, `MCInnerFIFO`, `DiningPhilosophers`, `CigaretteSmokers`, `DieHard` / `DieHardest`, `MissionariesAndCannibals`, `Peterson`, `ACP_NB`, and more.
- **Intentionally rejected (fail-closed):** Specs relying on untyped/heterogeneous sets, unbounded sequences, recursive functions, `ASSUME`-only `.cfg` scripts, or Java/SVG/IOUtils modules fail at compile time with an explicit error rather than approximating.

## Attribution

The following files in `benchmarks/specs/` come unmodified from `tlaplus/Examples` (MIT License):
- `DieHard.tla`, `DieHard.cfg`
- `MissionariesAndCannibals.tla`, `MissionariesAndCannibals.cfg`
- `Peterson.tla`, `Lock.tla`
- `EWD840.tla`, `EWD840.cfg`, `SyncTerminationDetection.tla`
- `DiningPhilosophers.tla`, `DiningPhilosophers.cfg`

Scaled configuration files (`EWD840_N7.cfg`, `EWD840_N8.cfg`, `DiningPhilosophers_N9.cfg`, `DiningPhilosophers_N11.cfg`, `Peterson_NoRef.cfg`, `two_phase_commit_7rm.cfg`) adjust only `CONSTANTS` / `PROPERTIES` for multi-hundred-thousand-state benchmarking.

## Reproducing

Build Zorn in release mode first:

```bash
cargo build --release
```

Then run the benchmark suite:

- **Linux / macOS:** `./benchmarks/run.sh`
- **Windows (PowerShell):** `powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/run.ps1`
