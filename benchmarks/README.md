# Zorn Benchmarks

This directory contains unmodified specifications from the official MIT-licensed [`tlaplus/Examples`](https://github.com/tlaplus/Examples) repository alongside scaled `.cfg` configurations so anyone can reproduce Zorn's parity and performance numbers locally.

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
