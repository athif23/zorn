# AGENTS.md

Guidelines for coding agents working in Zorn.

## Pointers
- Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing the IR, lowering passes, bytecode VM, parallel BFS, liveness SCC checker, POR, or BTOR2 emitter.
- If a local `HANDOFF.md` exists (gitignored), read it at session start and update it in place when active milestones or open decisions change (keep it concise, under ~60 lines).
- If a local `RESEARCH.md` exists (gitignored), check it before starting competitor, performance, corpus coverage, or architectural investigations so past research is not repeated. Whenever a session completes a significant benchmark, corpus sweep, or architectural deep dive, append a concise dated entry to `RESEARCH.md` with exact numbers, tradeoffs, and the conversation session ID for deeper transcript lookups.

## Core Invariants
- **Standard TLA+ compatibility:** Every `.tla` and `.cfg` accepted by Zorn must remain valid standard TLA+ in TLC. Infer types and bounds statically from `Init`, `CONSTANTS`, and AST usage rather than inventing custom syntax or mandatory annotations.
- **Compile-time static shaping:** Resolve statically-typable TLA+ patterns (such as tagged-union message records and optional/sentinel values) at compile time in `src/ir/lower.rs`, keeping inline `[u64; W]` bit-packing and the runtime bytecode VM allocation-free with zero runtime overhead.
- **Zero external dependencies:** Keep `[dependencies]` in `Cargo.toml` empty so builds stay instant, offline, and cross-platform.
- **BTOR2 node ordering:** Emit `init` value expressions before their `state` declarations so `state_id > init_val_id` holds for `pono`, `btormc`, and `rIC3` (enforced by `validate_btor2_structure` in `tests/integration_tests.rs`).
- **Soundness verification:** Every new language construct, optimization, or verification pass needs both a positive test (exact state count matching TLC/oracle when feasible) and a negative test proving real violations are still caught.

## Verification Gate
Run all three commands and confirm zero warnings before finishing a change:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

## Commits
Use Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `perf:`, `chore:` (e.g., `feat: add strong fairness liveness support`). Stage named paths only.
