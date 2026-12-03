# Comparing Zorn to Other TLA+ Tools

Every TLA+ model checker makes a different architectural bet between **language generality**, **compile latency**, **runtime throughput**, **memory footprint**, and **symbolic proof power**. This guide explains the design choices behind Zorn, where Zorn is the best tool for the job, and where another checker is a better fit.

## Design Philosophy: Why Zorn Exists

Standard TLA+ is defined over untyped Zermelo-Fraenkel (ZF) set theory. General-purpose explicit-state checkers must represent values as tagged heap objects, allocate sets/functions dynamically during every transition, and pay JVM or interpreter overhead on every step.

Zorn takes a different path:

1. **Zero custom syntax:** Every `.tla` and `.cfg` file accepted by Zorn remains 100% standard TLA+ that you can cross-check in TLC at any time.
2. **Automatic fixed-size state packing (`src/ir/lower.rs`):** Instead of asking for type annotations, Zorn infers fixed-width bit layouts (booleans, tightly packed integers, enums, bitmask sets, records, finite maps, and bounded sequences) directly from `Init`, `CONSTANTS`, `TypeOK`, and AST usage, packing each state into one or a few 64-bit integers.
3. **One compiled model, two verification engines:** The same compiled transition system runs directly on Zorn's parallel CPU engine (in 2 to 10 ms compile time, with zero external build tools) and can also export standard **BTOR2** files so hardware model checkers (`pono`, `btormc`, `rIC3`) can prove safety mathematically over $2^{64}+$ states.
4. **Fail closed, never silently approximate:** If a spec uses dynamically-typed ZF constructs that cannot be represented soundly as fixed-width bitfields (such as heterogeneous sets, unbounded sequences, or recursive functions), Zorn rejects the spec with a clear compile error rather than risking wrong state counts or missed bugs.

## Quick Feature Matrix

| Capability | **Zorn 0.3** | **TLC** | **`tla2` / `everystate`** | **Apalache** | **IronTLA** | **Warpspec** |
|---|---|---|---|---|---|---|
| Standard TLA+ syntax (no annotations) | Yes | Yes | Yes | Annotations (`@type`) | Yes | Yes |
| External runtime / toolchain deps | **None (single binary)** | JVM | None (Rust binary) | JVM + Z3 | Rust + `rustc` | Rust + `rustc` (+ CUDA for GPU) |
| Compile / startup time | **~2 to 10 ms** | ~1 to 3 s | <50 ms | Seconds | Seconds (AOT) | ~10 to 50 s (AOT) |
| `tlaplus/Examples` language breadth | Static subset (**61 / 191**, 0 mismatches) | Full reference oracle | Very high (dynamic interpreter) | Symbolic subset | Static subset (~56 / 191) | Static subset (~71 / 191) |
| Safety invariants & deadlocks | Yes | Yes | Yes | Yes | Yes | Yes (safety) |
| Temporal liveness (`~>`, `[]<>`, `WF`, `SF`) | **Yes (native Tarjan + Emerson-Lei)** | Yes | Yes | Limited | Limited | No |
| `SYMMETRY` reduction | **Polynomial (`16!` works)** | Explicit permutation | Explicit permutation | No | Limited | Explicit (capped) |
| Low-RAM mode (`--low-mem`) | **Yes (128-bit FP + trace replay)** | Disk-backed fingerprint | Yes | N/A (symbolic) | No | GPU VRAM / CPU RAM |
| Unbounded proofs ($2^{64}+$ states) | **Yes (BTOR2 -> IC3/PDR)** | No | No | **Yes (SMT / inductive)** | No | No |
| GPU acceleration | No (CPU only) | No | No | No | No | **Yes (CUDA)** |

## Tool-by-Tool Comparison

### Zorn vs. TLC

**TLC** is the reference TLA+ model checker and the gold standard for full language compatibility.

- **Where Zorn is better:**
  - **Raw CPU speed and RAM:** On finite-shaped models, Zorn is typically **15x to 100x+ faster** than TLC and uses **10x to 100x less RAM** (for example, `EWD840 N=8` with `WF_vars` liveness runs in **0.65 s / 235 MB** in Zorn vs. **53.2 s / 1,653 MB** in TLC; `DiningPhilosophers N=11` with 11 `SF_vars` constraints finishes in **0.30 s** vs. >150 s timeout in TLC).
  - **Large `SYMMETRY` sets:** Zorn's polynomial canonicalizer handles `Permutations(RM)` for 16 resource managers (`16!` permutations) in **~150 ms** without enumerating permutations.
  - **Unbounded safety proofs:** Zorn can hand a 64-bit spec to `pono` or `rIC3` via BTOR2 to prove safety over $2^{64}+$ states, where explicit-state BFS cannot finish.
  - **Zero JVM dependency:** Single standalone binary, instant startup in CI and editor loops.
- **Where TLC is better:**
  - **Complete TLA+ semantics:** TLC handles arbitrary dynamic sets, unbounded sequences, recursive functions, `TLCExt`, `IOUtils`, `RandomElement`, animation/SVG modules, and disk-backed multi-billion-state runs.
  - **Reference oracle:** When you want to sanity-check a brand-new spec or run complex `ASSUME`/constant-evaluation scripts, TLC remains indispensable.

### Zorn vs. `tla2` / `everystate`

Rust reimplementations of TLC's dynamic execution model (`everystate`, `tla2`) keep TLC's broad dynamic TLA+ interpreter architecture while replacing the JVM with native Rust.

- **Where Zorn is better:**
  - **Bit-packed throughput and memory density:** Because Zorn compiles states into fixed-width `[u64; W]` words (often fitting an entire state into a single `u64` with lock-free atomic deduplication), it avoids per-state heap allocations and runs **5x to 8x faster** on large safety/liveness models (`EWD840 N=8`: 0.65 s vs. 5.18 s; `TwoPhaseCommit 7-RM`: 0.14 s vs. 0.80 s) and **>100x faster** on strong-fairness heavy models (`DiningPhilosophers N=11`: 0.30 s vs. 33.2 s), with **3x to 30x lower peak RAM**.
  - **Symbolic IC3/PDR backend:** Zorn can prove unbounded 64-bit invariants via BTOR2.
- **Where `tla2` / `everystate` is better:**
  - **Dynamic TLA+ coverage:** Because they interpret general TLA+ values dynamically at runtime, they accept specs that Zorn intentionally rejects (heterogeneous sets, unbounded sequences, dynamic graph/map shapes) while still being much faster and lighter than TLC.

### Zorn vs. Warpspec (and IronTLA)

**Warpspec** and **IronTLA** share Zorn's core insight of compiling a statically-typed subset of TLA+ to native code, with Warpspec also targeting CUDA GPUs.

- **Where Zorn is better:**
  - **Zero-dependency millisecond compile loop:** Warpspec and IronTLA generate Rust (or CUDA) source code and invoke `rustc` / `nvcc`, adding **10 to 50 seconds** of compilation latency per spec edit. Zorn compiles directly to its internal bit-packed VM in **2 to 10 ms**, making interactive spec development and CI fast without needing `rustc` or a CUDA toolkit installed.
  - **CPU throughput without a GPU:** On CPU, Zorn's lock-free 1-word deduplication, tight bit-width packing, and word-fused bitmask dispatch match or beat AOT-compiled CPU search on `EWD840 N=8` (~0.50 to 0.60 s vs. ~2.56 s search / 31+ s warm wall), `TwoPhaseCommit 7-RM`, and `Paxos`.
  - **Liveness, fairness, refinement, and large `SYMMETRY`:** Zorn checks `WF_vars` / `SF_vars` temporal liveness, safety refinement (`PROPERTY M!Spec`), and polynomial `SYMMETRY` (`16!`), whereas GPU-oriented checkers focus primarily on explicit safety search and cap explicit symmetry enumeration.
  - **Symbolic IC3/PDR proofs:** Zorn exports BTOR2 for unbounded safety proofs.
- **Where Warpspec is better:**
  - **Massive GPU-scale safety exploration:** If you have a modern CUDA GPU and a statically-shaped safety model with $10^8+$ states where search time dominates a 30-second compile step, GPU breadth-first search can explore far more states per second than any CPU.

### Zorn vs. Apalache

**Apalache** translates Snowcat-typed TLA+ into SMT formulas (Z3) for bounded model checking and inductive invariant proofs.

- **Where Zorn is better:**
  - **No type annotations required:** Zorn accepts unmodified standard TLA+ and infers bit layouts automatically.
  - **Explicit-state speed and temporal liveness:** For finite-state models up to tens of millions of states, Zorn's parallel explicit BFS finds deep bugs and verifies `WF`/`SF` liveness in milliseconds to seconds, where SMT unrolling can slow down on deep traces.
  - **Hardware IC3/PDR on bitvector arithmetic:** For fixed-width bitvector invariants, BTOR2 + IC3 (`pono` / `rIC3`) can automatically synthesize inductive invariants without manual inductive-invariant authoring.
- **Where Apalache is better:**
  - **Rich symbolic reasoning:** Apalache handles symbolic sets, functions, records, and user-supplied inductive invariants (`--inv` / `--init=IndInv`) over domains that cannot be bit-blasted into a fixed-width hardware transition system.

## Rule of Thumb

A practical workflow for serious TLA+ engineering is to pair tools rather than treating them as mutually exclusive:

1. **Iterate fast in Zorn:** Run safety, deadlock, `SYMMETRY`, `WF`/`SF` liveness, and `--engine auto` IC3 checks in milliseconds on every edit.
2. **Keep specs 100% standard TLA+:** Because Zorn requires zero custom syntax, run **TLC** (or `tla2`) when you need dynamic ZF constructs or an independent second opinion.
3. **Escalate when the problem demands it:** Use **Apalache** for symbolic SMT proofs over rich data structures, or **Warpspec (GPU)** for massive explicit safety sweeps on CUDA hardware.
