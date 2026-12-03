use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use zorn::{
    compile_files, detect_default_solver, run_solver, CheckOutcome, LowerOptions, NativeEngine,
    NativeOptions, NativeOutcome,
};

fn print_usage() {
    eprintln!(
        "Zorn {} - Fast TLA+ Compiler & Verification Engine",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!();
    eprintln!("Usage:");
    eprintln!("  zorn check   <spec.tla> [<spec.cfg>] [options]");
    eprintln!("  zorn compile <spec.tla> [<spec.cfg>] [-o <out.btor2>] [--int-width B]");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  -config, --config <file>     Path to .cfg file (defaults to <spec>.cfg)");
    eprintln!("  --engine <native|ic3|auto>   Verification backend (default: native)");
    eprintln!("  -workers, --workers <N|auto> Worker threads for parallel BFS (default: 1)");
    eprintln!("  --low-mem                    128-bit fingerprint BFS for safety (requires --no-liveness on liveness specs)");
    eprintln!("  --no-liveness                Skip temporal liveness checks (-lncheck off)");
    eprintln!("  -deadlock, --no-deadlock     Disable deadlock checking");
    eprintln!("  --no-por | --force-por       Disable or force Stubborn-Set POR");
    eprintln!("  --no-symmetry                Disable SYMMETRY canonicalization");
    eprintln!("  --max-states <N|unlimited>   Max states in native BFS (default: 2000000; 0 or unlimited = no cap)");
    eprintln!("  --int-width <B>              Bit-width for integer variables (default: 64)");
    eprintln!("  --solver <bin>               External BTOR2 solver for ic3/auto (default: auto)");
    eprintln!("  -h, --help                   Show this help message");
    eprintln!("  -V, --version                Show version");
    eprintln!();
    eprintln!("Exit codes:");
    eprintln!("  0  Verified safe (exhaustive or IC3 proof)");
    eprintln!("  1  CLI, compile, or configuration error");
    eprintln!("  2  Unsafe (counterexample found)");
    eprintln!("  3  Inconclusive (stopped at --max-states limit or solver unknown)");
}

fn print_compile_error(err: &str, tla_path: &Path, cfg_path: &Path) {
    eprintln!("Compile error: {}", err);
    if let Some(idx) = err.rfind(" at ") {
        let loc = &err[idx + 4..];
        let mut parts = loc.split(':');
        if let (Some(l_str), Some(c_str)) = (parts.next(), parts.next()) {
            let col_digits: String = c_str.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let (Ok(line_no), Ok(col_no)) = (l_str.parse::<usize>(), col_digits.parse::<usize>())
            {
                let target_path = if err.contains(".cfg") {
                    cfg_path
                } else {
                    tla_path
                };
                if let Ok(src) = fs::read_to_string(target_path) {
                    if let Some(src_line) = src.lines().nth(line_no.saturating_sub(1)) {
                        let gutter = line_no.to_string();
                        let pad = " ".repeat(gutter.len());
                        eprintln!(
                            " {}--> {}:{}:{}",
                            pad,
                            target_path.display(),
                            line_no,
                            col_no
                        );
                        eprintln!(" {} |", pad);
                        eprintln!(" {} | {}", gutter, src_line);
                        let caret_offset = col_no.saturating_sub(1);
                        eprintln!(" {} | {}^", pad, " ".repeat(caret_offset));
                    }
                }
            }
        }
    }
}

fn parse_workers(raw: &str) -> usize {
    if raw.eq_ignore_ascii_case("auto") {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        raw.parse().unwrap_or_else(|_| {
            eprintln!("Error: invalid --workers '{}'", raw);
            process::exit(1);
        })
    }
}

fn report_native_outcome(outcome: NativeOutcome) -> i32 {
    match outcome {
        NativeOutcome::ExhaustiveSafe(stats) => {
            let rate = if stats.elapsed_ms > 0.0 {
                (stats.transitions_fired as f64 / (stats.elapsed_ms / 1000.0)) / 1_000_000.0
            } else {
                0.0
            };
            if stats.liveness_checked > 0 {
                println!(
                    "[zorn] SAFE (exhaustive {}) in {:.2} ms (liveness: {:.2} ms, {} props) | {} states | {} transitions ({:.2}M trans/s) | {} POR cuts",
                    stats.mode,
                    stats.elapsed_ms,
                    stats.liveness_ms,
                    stats.liveness_checked,
                    stats.states_explored,
                    stats.transitions_fired,
                    rate,
                    stats.por_reductions
                );
            } else {
                println!(
                    "[zorn] SAFE (exhaustive {}) in {:.2} ms | {} states | {} transitions ({:.2}M trans/s) | {} POR cuts",
                    stats.mode,
                    stats.elapsed_ms,
                    stats.states_explored,
                    stats.transitions_fired,
                    rate,
                    stats.por_reductions
                );
            }
            0
        }
        NativeOutcome::BoundedSafe(stats) => {
            let rate = if stats.elapsed_ms > 0.0 {
                (stats.transitions_fired as f64 / (stats.elapsed_ms / 1000.0)) / 1_000_000.0
            } else {
                0.0
            };
            println!(
                "[zorn] INCONCLUSIVE (bounded {} stopped at {} states) in {:.2} ms | {} transitions ({:.2}M trans/s) | tip: pass --max-states unlimited (or 0) for exhaustive search, or --engine ic3",
                stats.mode,
                stats.states_explored,
                stats.elapsed_ms,
                stats.transitions_fired,
                rate
            );
            3
        }
        NativeOutcome::Unsafe {
            violated_property,
            trace,
            stats,
        } => {
            println!(
                "[zorn] UNSAFE: violated {} (found via {} in {:.2} ms after {} transitions)",
                violated_property, stats.mode, stats.elapsed_ms, stats.transitions_fired
            );
            for (step, (act, vars)) in trace.iter().enumerate() {
                match act {
                    Some(name) => println!("--- State {} (via {}) ---", step, name),
                    None => println!("--- State {} (Init) ---", step),
                }
                for (k, v) in vars {
                    println!("  {} = {}", k, v);
                }
            }
            2
        }
    }
}

fn report_ic3_outcome(solver_bin: &str, elapsed_ms: f64, res: Result<CheckOutcome, String>) -> i32 {
    match res {
        Ok(CheckOutcome::Safe) => {
            println!(
                "[zorn] SAFE (proven by '{}' in {:.2} ms)",
                solver_bin, elapsed_ms
            );
            0
        }
        Ok(CheckOutcome::Unsafe { trace }) => {
            println!(
                "[zorn] UNSAFE (counterexample found by '{}' in {:.2} ms)",
                solver_bin, elapsed_ms
            );
            for (step, frame) in trace.iter().enumerate() {
                println!("--- State {} ---", step);
                for (k, v) in frame {
                    println!("  {} = {}", k, v);
                }
            }
            2
        }
        Ok(CheckOutcome::Unknown(msg)) => {
            eprintln!(
                "[zorn] Solver '{}' returned unknown output:\n{}",
                solver_bin, msg
            );
            3
        }
        Err(e) => {
            eprintln!("[zorn] {}", e);
            1
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            return;
        }
        "-V" | "--version" => {
            println!("zorn {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        _ => {}
    }

    if args.len() < 3 {
        print_usage();
        process::exit(1);
    }

    let cmd = args[1].as_str();
    let mut tla_path: Option<PathBuf> = None;
    let mut cfg_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut engine_mode = "native".to_string();
    let mut solver_bin = "auto".to_string();
    let mut int_width: u32 = 64;
    let mut native_opts = NativeOptions::default();
    let mut cli_deadlock_override = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "-config" | "--config" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing path after -config");
                    process::exit(1);
                }
                cfg_path = Some(PathBuf::from(&args[i]));
            }
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing path after -o");
                    process::exit(1);
                }
                out_path = Some(PathBuf::from(&args[i]));
            }
            "--engine" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing engine after --engine (native|ic3|auto)");
                    process::exit(1);
                }
                engine_mode = args[i].clone();
            }
            "--no-por" => {
                native_opts.enable_por = false;
            }
            "--force-por" => {
                native_opts.enable_por = true;
                native_opts.force_por = true;
            }
            "--no-symmetry" => {
                native_opts.enable_symmetry = false;
            }
            "--no-liveness" => {
                native_opts.check_liveness = false;
            }
            "-lncheck" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing mode after -lncheck (default|final|off)");
                    process::exit(1);
                }
                if args[i].eq_ignore_ascii_case("off") {
                    native_opts.check_liveness = false;
                }
            }
            "-deadlock" | "--no-deadlock" => {
                native_opts.check_deadlock = false;
                cli_deadlock_override = true;
            }
            "--low-mem" => {
                native_opts.low_mem = true;
            }
            "-workers" | "--workers" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing count after --workers");
                    process::exit(1);
                }
                native_opts.workers = parse_workers(&args[i]);
            }
            "--max-states" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing count after --max-states");
                    process::exit(1);
                }
                if args[i].eq_ignore_ascii_case("unlimited") {
                    native_opts.max_states = usize::MAX;
                } else {
                    let parsed: usize = args[i].parse().unwrap_or_else(|_| {
                        eprintln!("Error: invalid --max-states '{}'", args[i]);
                        process::exit(1);
                    });
                    native_opts.max_states = if parsed == 0 { usize::MAX } else { parsed };
                }
            }
            "--solver" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing solver binary after --solver");
                    process::exit(1);
                }
                solver_bin = args[i].clone();
            }
            "--int-width" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing bit-width after --int-width");
                    process::exit(1);
                }
                int_width = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --int-width '{}'", args[i]);
                    process::exit(1);
                });
            }
            other if other.starts_with('-') => {
                eprintln!("Unknown argument: {}", other);
                print_usage();
                process::exit(1);
            }
            positional => {
                if tla_path.is_none() {
                    tla_path = Some(PathBuf::from(positional));
                } else if cfg_path.is_none() {
                    cfg_path = Some(PathBuf::from(positional));
                } else {
                    eprintln!("Unexpected positional argument: {}", positional);
                    print_usage();
                    process::exit(1);
                }
            }
        }
        i += 1;
    }

    let tla_path = match tla_path {
        Some(p) => p,
        None => {
            eprintln!("Error: missing <spec.tla> path");
            print_usage();
            process::exit(1);
        }
    };
    let cfg_path = cfg_path.unwrap_or_else(|| {
        let mut p = tla_path.clone();
        p.set_extension("cfg");
        p
    });

    let t0 = Instant::now();
    let (flat, btor) = match compile_files(&tla_path, &cfg_path, LowerOptions { int_width }) {
        Ok(res) => res,
        Err(e) => {
            print_compile_error(&e, &tla_path, &cfg_path);
            process::exit(1);
        }
    };
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (indep, total_pairs) = flat.independent_action_pair_stats();
    let indep_pct = if total_pairs > 0 {
        (indep as f64 / total_pairs as f64) * 100.0
    } else {
        0.0
    };

    if !cli_deadlock_override {
        if let Some(cfg_dl) = flat.check_deadlock {
            native_opts.check_deadlock = cfg_dl;
        }
    }

    println!(
        "[zorn] Compiled '{}' in {:.2} ms | {} vars ({} bits) | {} actions | {} action props | {} liveness ({} WF, {} SF) | POR independence: {:.1}%",
        flat.module_name,
        compile_ms,
        flat.vars.len(),
        flat.total_state_bits(),
        flat.actions.len(),
        flat.action_properties.len(),
        flat.liveness_properties.len(),
        flat.weak_fairness.len(),
        flat.strong_fairness.len(),
        indep_pct
    );
    if let Some(ref reason) = flat.symmetry.disabled_reason {
        println!("[zorn] Note: {}", reason);
    } else if flat.symmetry.is_active() {
        let want_liveness = native_opts.check_liveness
            && !flat.liveness_properties.is_empty()
            && !native_opts.low_mem;
        if !native_opts.enable_symmetry {
            println!("[zorn] Note: SYMMETRY disabled via --no-symmetry");
        } else if want_liveness {
            println!(
                "[zorn] Note: SYMMETRY disabled during liveness checking (same soundness rule as TLC)"
            );
        } else {
            let desc: Vec<String> = flat
                .symmetry
                .groups
                .iter()
                .map(|g| format!("{}({})", g.name, g.elements.len()))
                .collect();
            println!("[zorn] Symmetry reduction active: {}", desc.join(", "));
        }
    }
    if !flat.init_properties.is_empty() {
        let names: Vec<&str> = flat
            .init_properties
            .iter()
            .map(|(n, _)| n.as_str())
            .collect();
        println!(
            "[zorn] Refinement init properties active: {}",
            names.join(", ")
        );
    }
    if !flat.skipped_properties.is_empty() {
        println!(
            "[zorn] Note: skipped {} liveness/temporal properties (not checked yet): {}",
            flat.skipped_properties.len(),
            flat.skipped_properties.join(", ")
        );
    }

    match cmd {
        "compile" => {
            let dest = out_path.unwrap_or_else(|| {
                let mut p = tla_path.clone();
                p.set_extension("btor2");
                p
            });
            if let Err(e) = fs::write(&dest, &btor.text) {
                eprintln!("Failed to write '{}': {}", dest.display(), e);
                process::exit(1);
            }
            println!(
                "[zorn] Wrote {} BTOR2 nodes to {}",
                btor.node_count,
                dest.display()
            );
        }
        "check" => {
            if engine_mode != "ic3"
                && native_opts.low_mem
                && native_opts.check_liveness
                && !flat.liveness_properties.is_empty()
            {
                eprintln!(
                    "Error: --low-mem cannot verify temporal liveness ({} liveness property(ies) active). Re-run without --low-mem to check liveness, or pass --no-liveness to explicitly check safety only.",
                    flat.liveness_properties.len()
                );
                process::exit(1);
            }
            if engine_mode != "ic3"
                && !native_opts.check_liveness
                && !flat.liveness_properties.is_empty()
            {
                println!(
                    "[zorn] Note: skipped {} liveness property(ies) via --no-liveness",
                    flat.liveness_properties.len()
                );
            }
            match engine_mode.as_str() {
                "native" => {
                    let engine = NativeEngine::new(&flat);
                    let code = report_native_outcome(engine.check(&native_opts));
                    if code != 0 {
                        process::exit(code);
                    }
                }
                "ic3" => {
                    let tmp_path = env::temp_dir().join(format!("{}.btor2", flat.module_name));
                    if let Err(e) = fs::write(&tmp_path, &btor.text) {
                        eprintln!("Failed to write temp BTOR2 '{}': {}", tmp_path.display(), e);
                        process::exit(1);
                    }
                    let t1 = Instant::now();
                    let res = run_solver(&solver_bin, &tmp_path, &btor.state_symbols);
                    let code =
                        report_ic3_outcome(&solver_bin, t1.elapsed().as_secs_f64() * 1000.0, res);
                    if code != 0 {
                        process::exit(code);
                    }
                }
                "auto" => {
                    // Use portfolio mode (Native + IC3 racing in parallel) only when a BTOR2 solver
                    // is installed and the spec is pure safety (BTOR2 checks state invariants).
                    let resolved_solver = if solver_bin == "auto" {
                        detect_default_solver()
                    } else {
                        Some(solver_bin.clone())
                    };
                    let can_use_ic3 = resolved_solver.is_some()
                        && flat.init_properties.is_empty()
                        && flat.action_properties.is_empty()
                        && flat.liveness_properties.is_empty()
                        && (!native_opts.check_deadlock || !flat.inputs.is_empty());

                    if !can_use_ic3 {
                        let engine = NativeEngine::new(&flat);
                        let code = report_native_outcome(engine.check(&native_opts));
                        if code != 0 {
                            process::exit(code);
                        }
                        return;
                    }

                    let solver_name = resolved_solver.unwrap();
                    let tmp_path = env::temp_dir().join(format!("{}.btor2", flat.module_name));
                    if let Err(e) = fs::write(&tmp_path, &btor.text) {
                        eprintln!("Failed to write temp BTOR2 '{}': {}", tmp_path.display(), e);
                        process::exit(1);
                    }

                    enum PortfolioMsg {
                        Native(NativeOutcome),
                        Ic3(f64, Result<CheckOutcome, String>),
                    }

                    let (tx, rx) = mpsc::channel::<PortfolioMsg>();
                    let tx_native = tx.clone();
                    let btor_symbols = btor.state_symbols.clone();
                    let solver_clone = solver_name.clone();
                    let tmp_clone = tmp_path.clone();

                    let ic3_handle = thread::spawn(move || {
                        let t1 = Instant::now();
                        let res = run_solver(&solver_clone, &tmp_clone, &btor_symbols);
                        let _ =
                            tx.send(PortfolioMsg::Ic3(t1.elapsed().as_secs_f64() * 1000.0, res));
                    });

                    thread::scope(|scope| {
                        let flat_ref = &flat;
                        let opts_copy = native_opts.clone();
                        scope.spawn(move || {
                            let engine = NativeEngine::new(flat_ref);
                            let outcome = engine.check(&opts_copy);
                            let _ = tx_native.send(PortfolioMsg::Native(outcome));
                        });

                        let mut bounded_native: Option<NativeOutcome> = None;
                        let mut received = 0;
                        while received < 2 {
                            let Ok(msg) = rx.recv() else { break };
                            received += 1;
                            match msg {
                                PortfolioMsg::Native(
                                    out @ (NativeOutcome::ExhaustiveSafe(_)
                                    | NativeOutcome::Unsafe { .. }),
                                ) => {
                                    let code = report_native_outcome(out);
                                    process::exit(code);
                                }
                                PortfolioMsg::Native(bounded @ NativeOutcome::BoundedSafe(_)) => {
                                    bounded_native = Some(bounded);
                                }
                                PortfolioMsg::Ic3(
                                    ms,
                                    Ok(out @ (CheckOutcome::Safe | CheckOutcome::Unsafe { .. })),
                                ) => {
                                    let code = report_ic3_outcome(&solver_name, ms, Ok(out));
                                    process::exit(code);
                                }
                                PortfolioMsg::Ic3(_, _) => {}
                            }
                        }
                        if let Some(bounded) = bounded_native {
                            let code = report_native_outcome(bounded);
                            process::exit(code);
                        }
                    });
                    let _ = ic3_handle.join();
                }
                other => {
                    eprintln!(
                        "Unknown engine '{}'. Use 'native', 'ic3', or 'auto'.",
                        other
                    );
                    process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("Unknown command '{}'", cmd);
            print_usage();
            process::exit(1);
        }
    }
}
