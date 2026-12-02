# Kestrel

**Kestrel** is a zero-dependency, cross-platform Rust TLA+ compiler and verification engine designed for fast verification and low memory usage on standard developer laptops.

Kestrel stays **100% standard TLA+ compatible**: it adds no proprietary syntax, so every `.tla` and `.cfg` model remains valid in TLC. It infers static fixed-width shapes from `Init` and `CONSTANTS`, compiles the specification into a bit-packed **Flat-IR**, and runs two backends from the exact same IR:

1. **Built-in Native Engine (`--engine native`, default):** Runs standalone with zero external tools. Compiles expressions into a flat short-circuiting bytecode VM over inline bit-packed `[u64; W]` states, using guard-variable bucket dispatch, 64-shard multi-core level-synchronous parallel BFS (`--workers N`), auto-gated Stubborn-Set Partial-Order Reduction (POR), native liveness and weak fairness checking (`P ~> Q` under `WF_vars` via compact CSR + iterative Tarjan SCC), a 128-bit fingerprint-only `--low-mem` mode (~3x to 4x lower peak RAM for 10M+ states), and stateless Swarm mode for large symbolic integer ranges.
2. **Symbolic IC3/PDR Backend (`--engine ic3` / `compile`):** Emits standard **BTOR2** for `pono`, `btormc`, or `rIC3` to prove unbounded safety across $2^{64}+$ states in megabytes of RAM.

## Supported Standard TLA+ Features

- `SPECIFICATION Spec` (as well as explicit `INIT` / `NEXT`), `CONSTANTS`, `VARIABLES`, `LET ... IN` (including parametric local operators), `IF/THEN/ELSE`, `CASE ... [] OTHER -> ...`
- Booleans, bounded unsigned integers (`--int-width B`), interned string enums, records, finite-domain functions (`[D |-> ...]` and `[D -> C]`), nested 2D maps, chained `EXCEPT` (`![w][a].field = ...`, `![i].uses = ...`)
- Bounded `Sequences` (`<<>>`, `Append`, `Len`, `Head`, `Tail`, `1..Len(s)`)
- Finite bitsets (`BitSet`, `IntBitSet`, `PairBitSet` for `<<int, enum>>` sets), `SUBSET`, `Cardinality`, `\subseteq`, `\cup`, `\cap`, `\`, `{x \in S : P(x)}`, `{f(x) : x \in S}`
- State invariants (`INVARIANTS`), two-state action properties (`[][P]_vars`), and temporal liveness (`P ~> Q`, `\A x \in S : P(x) ~> Q(x)`) under weak fairness (`WF_vars`)

## Quickstart (Windows, Linux, macOS)

```bash
cargo test --release
cargo build --release
```

### CLI Usage

```text
kestrel check   <spec.tla> [<spec.cfg>] [-config <file>] [--engine native|ic3] [-workers N|auto] [--low-mem] [--no-liveness] [--no-por|--force-por] [--max-states N] [--int-width B] [--solver <bin>] [-deadlock]
kestrel compile <spec.tla> [<spec.cfg>] [-o <out.btor2>] [--int-width B]
```

### Run Standalone (Zero External Tools Required)

```bash
# Exhaustive bit-packed BFS + Stubborn-Set POR on ParallelWorkers (6 workers)
./target/release/kestrel check examples/parallel_workers.tla examples/parallel_workers.cfg

# Compare with POR disabled
./target/release/kestrel check examples/parallel_workers.tla examples/parallel_workers.cfg --no-por

# Exhaustive parallel BFS on Two-Phase Commit (6 RMs, 50,816 states)
./target/release/kestrel check examples/two_phase_commit.tla examples/two_phase_commit_6rm.cfg --workers 8

# Low-RAM 128-bit fingerprint-only mode for multi-million-state runs
./target/release/kestrel check examples/two_phase_commit.tla examples/two_phase_commit_6rm.cfg --workers 8 --low-mem

# 64-bit Bank Transfer (stateless Swarm mode)
./target/release/kestrel check examples/bank_transfer_64bit.tla examples/bank_transfer_64bit.cfg

# Intentionally buggy Bank Transfer (prints readable TLA+ counterexample trace)
./target/release/kestrel check examples/bank_transfer_buggy.tla examples/bank_transfer_buggy.cfg
```

### Run Symbolic IC3/PDR via `pono`, `btormc`, or `rIC3` (Unbounded $2^{64}+$ Proofs)

Kestrel auto-detects `pono`, `btormc`, and `rIC3` on `PATH` (or accepts `--solver <path>`). On Windows, prebuilt `pono.exe` and `btormc.exe` are available via the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build/releases).

```bash
# Prove 64-bit BankTransfer unbounded safe via IC3/PDR
./target/release/kestrel check examples/bank_transfer_64bit.tla examples/bank_transfer_64bit.cfg --engine ic3

# Emit standalone BTOR2 for external solvers
./target/release/kestrel compile examples/two_phase_commit.tla examples/two_phase_commit.cfg -o two_phase_commit.btor2
```

## Tested Environment

- Windows 11 (x64), AMD Ryzen 5 6000 series, 16 GB RAM, Rust `stable-x86_64-pc-windows-msvc`
- Symbolic IC3/PDR backend verified with OSS CAD Suite (`pono` / `btormc`)

