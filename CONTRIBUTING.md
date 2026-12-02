# Contributing to Kestrel

Thank you for your interest in contributing to Kestrel.

## Design Principles

1. **Standard TLA+ only:** Every `.tla` and `.cfg` specification supported by Kestrel must remain valid standard TLA+ in TLC. Avoid custom syntax or Kestrel-only annotations.
2. **Zero runtime/crate dependencies:** Kestrel compiles with only the Rust standard library (`std`) for fast, offline builds across Windows, Linux, and macOS.
3. **Verify soundness:** Whenever you add a language feature or engine optimization, include integration tests in `tests/integration_tests.rs` covering both passing models and failing models (bug detection).

## Local Checks

Before opening a pull request, run:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

## Commit Messages

This repository uses [Conventional Commits](https://www.conventionalcommits.org/):

- `feat: <summary>` for new user-facing features or TLA+ language support
- `fix: <summary>` for bug fixes
- `perf: <summary>` for performance or memory optimizations
- `refactor: <summary>` for internal code restructuring without behavior changes
- `test: <summary>` for adding or updating tests
- `docs: <summary>` for documentation updates
- `chore: <summary>` for CI, build, or repository maintenance
