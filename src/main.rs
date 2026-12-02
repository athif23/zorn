use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use kestrel::{
    compile_files, run_solver, CheckOutcome, LowerOptions, NativeEngine, NativeOptions,
    NativeOutcome,
};

fn print_usage() {
    eprintln!(
        "Kestrel {} - Fast TLA+ Compiler & Verification Engine",
        env!("CARGO_PKG_VERSION")
    );
    eprintln!();
    eprintln!("Usage:");
    eprintln!("  kestrel check   <spec.tla> [<spec.cfg>] [options]");
    eprintln!("  kestrel compile <spec.tla> [<spec.cfg>] [-o <out.btor2>] [--int-width B]");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  -config, --config <file>    Path to .cfg file (defaults to <spec>.cfg)");
    eprintln!("  --engine <native|ic3>       Verification backend (default: native)");
    eprintln!("  -workers, --workers <N|auto> Worker threads for parallel BFS (default: 1)");
    eprintln!("  --low-mem                   128-bit fingerprint-only BFS (~3x-4x less RAM)");
    eprintln!("  --no-liveness               Skip temporal liveness checks (-lncheck off)");
    eprintln!("  --no-por | --force-por      Disable or force Stubborn-Set POR");
    eprintln!("  --max-states <N>            Maximum states to explore in native BFS");
    eprintln!("  --int-width <B>             Bit-width for integer variables (default: 64)");
    eprintln!(
        "  --solver <bin>              External BTOR2 solver for --engine ic3 (default: auto)"
    );
    eprintln!("  -deadlock                   Accepted for TLC compatibility");
    eprintln!("  -h, --help                  Show this help message");
    eprintln!("  -V, --version               Show version");
}

fn print_compile_error(err: &str, tla_path: &Path, cfg_path: &Path) {
    eprintln!("Compile error: {}", err);
    // Extract trailing "at <line>:<col>" if present and display source caret.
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
            println!("kestrel {}", env!("CARGO_PKG_VERSION"));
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
                    eprintln!("Error: missing engine after --engine (native|ic3)");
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
            "-deadlock" => {
                // Accepted for TLC CLI compatibility.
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
                native_opts.max_states = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --max-states '{}'", args[i]);
                    process::exit(1);
                });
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

    println!(
        "[kestrel] Compiled '{}' in {:.2} ms | {} vars ({} bits) | {} actions | {} action props | {} liveness ({} WF) | POR independence: {:.1}%",
        flat.module_name,
        compile_ms,
        flat.vars.len(),
        flat.total_state_bits(),
        flat.actions.len(),
        flat.action_properties.len(),
        flat.liveness_properties.len(),
        flat.weak_fairness.len(),
        indep_pct
    );
    if !flat.skipped_properties.is_empty() {
        println!(
            "[kestrel] Note: skipped {} liveness/temporal properties (not checked yet): {}",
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
                "[kestrel] Wrote {} BTOR2 nodes to {}",
                btor.node_count,
                dest.display()
            );
        }
        "check" => match engine_mode.as_str() {
            "native" => {
                let engine = NativeEngine::new(&flat);
                match engine.check(&native_opts) {
                    NativeOutcome::ExhaustiveSafe(stats) => {
                        let rate = if stats.elapsed_ms > 0.0 {
                            (stats.transitions_fired as f64 / (stats.elapsed_ms / 1000.0))
                                / 1_000_000.0
                        } else {
                            0.0
                        };
                        if stats.liveness_checked > 0 {
                            println!(
                                "[kestrel] SAFE (exhaustive {}) in {:.2} ms (liveness: {:.2} ms, {} props) | {} states | {} transitions ({:.2}M trans/s) | {} POR cuts",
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
                                "[kestrel] SAFE (exhaustive {}) in {:.2} ms | {} states | {} transitions ({:.2}M trans/s) | {} POR cuts",
                                stats.mode,
                                stats.elapsed_ms,
                                stats.states_explored,
                                stats.transitions_fired,
                                rate,
                                stats.por_reductions
                            );
                        }
                    }
                    NativeOutcome::BoundedSafe(stats) => {
                        let rate = if stats.elapsed_ms > 0.0 {
                            (stats.transitions_fired as f64 / (stats.elapsed_ms / 1000.0))
                                / 1_000_000.0
                        } else {
                            0.0
                        };
                        println!(
                            "[kestrel] NO BUG FOUND (bounded {}) in {:.2} ms | {} states | {} transitions ({:.2}M trans/s) | tip: use --engine ic3 for unbounded proof",
                            stats.mode,
                            stats.elapsed_ms,
                            stats.states_explored,
                            stats.transitions_fired,
                            rate
                        );
                    }
                    NativeOutcome::Unsafe {
                        violated_property,
                        trace,
                        stats,
                    } => {
                        println!(
                            "[kestrel] UNSAFE: violated {} (found via {} in {:.2} ms after {} transitions)",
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
                        process::exit(2);
                    }
                }
            }
            "ic3" => {
                let tmp_path = env::temp_dir().join(format!("{}.btor2", flat.module_name));
                if let Err(e) = fs::write(&tmp_path, &btor.text) {
                    eprintln!("Failed to write temp BTOR2 '{}': {}", tmp_path.display(), e);
                    process::exit(1);
                }
                let t1 = Instant::now();
                match run_solver(&solver_bin, &tmp_path, &btor.state_symbols) {
                    Ok(CheckOutcome::Safe) => {
                        println!(
                            "[kestrel] SAFE (proven by '{}' in {:.2} ms)",
                            solver_bin,
                            t1.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    Ok(CheckOutcome::Unsafe { trace }) => {
                        println!(
                            "[kestrel] UNSAFE (counterexample found by '{}' in {:.2} ms)",
                            solver_bin,
                            t1.elapsed().as_secs_f64() * 1000.0
                        );
                        for (step, frame) in trace.iter().enumerate() {
                            println!("--- State {} ---", step);
                            for (k, v) in frame {
                                println!("  {} = {}", k, v);
                            }
                        }
                        process::exit(2);
                    }
                    Ok(CheckOutcome::Unknown(msg)) => {
                        eprintln!(
                            "[kestrel] Solver '{}' returned unknown output:\n{}",
                            solver_bin, msg
                        );
                        process::exit(3);
                    }
                    Err(e) => {
                        eprintln!("[kestrel] {}", e);
                        process::exit(1);
                    }
                }
            }
            other => {
                eprintln!("Unknown engine '{}'. Use 'native' or 'ic3'.", other);
                process::exit(1);
            }
        },
        _ => {
            eprintln!("Unknown command '{}'", cmd);
            print_usage();
            process::exit(1);
        }
    }
}
