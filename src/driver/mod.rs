use std::path::Path;
use std::process::Command;

use crate::ir::ScalarType;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    Safe,
    Unsafe { trace: Vec<Vec<(String, String)>> },
    Unknown(String),
}

pub fn run_solver(
    solver_bin: &str,
    btor2_path: &Path,
    state_symbols: &[(String, ScalarType)],
) -> Result<CheckOutcome, String> {
    let resolved_bin = if solver_bin == "auto" {
        detect_default_solver().unwrap_or_else(|| "rIC3".to_string())
    } else {
        solver_bin.to_string()
    };
    let lower_name = Path::new(&resolved_bin)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&resolved_bin)
        .to_ascii_lowercase();

    let mut cmd = Command::new(&resolved_bin);
    if lower_name.starts_with("pono") {
        cmd.args(["-e", "ind", "--witness"]).arg(btor2_path);
    } else if lower_name.starts_with("btormc") {
        cmd.args(["-kmax", "50"]).arg(btor2_path);
    } else {
        cmd.arg(btor2_path);
    }

    let output = cmd.output().map_err(|e| {
        format!(
            "Failed to launch solver '{}': {}. Make sure rIC3, pono, or btormc is installed and on your PATH.",
            resolved_bin, e
        )
    })?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let combined = format!("{}\n{}", stdout, stderr);

    let first_line = stdout.lines().next().unwrap_or("").trim();
    if first_line.eq_ignore_ascii_case("error") {
        return Ok(CheckOutcome::Unknown(combined.trim().to_string()));
    }
    if combined.contains("unsat") || combined.contains("UNSAT") || combined.contains("SAFE") {
        return Ok(CheckOutcome::Safe);
    }
    if first_line.eq_ignore_ascii_case("sat")
        || combined.contains("\nsat")
        || combined.contains("SAT")
        || combined.contains("UNSAFE")
    {
        let trace = decode_btor2_witness(&stdout, state_symbols);
        return Ok(CheckOutcome::Unsafe { trace });
    }
    Ok(CheckOutcome::Unknown(combined.trim().to_string()))
}

pub fn detect_default_solver() -> Option<String> {
    if let Ok(env_solver) = std::env::var("ZORN_SOLVER") {
        let trimmed = env_solver.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    let mut candidates: Vec<String> =
        vec!["rIC3".to_string(), "pono".to_string(), "btormc".to_string()];
    if let Ok(oss_root) = std::env::var("OSS_CAD_SUITE") {
        let bin_dir = Path::new(oss_root.trim()).join("bin");
        for name in ["pono.exe", "pono", "btormc.exe", "btormc"] {
            let p = bin_dir.join(name);
            if p.exists() {
                candidates.push(p.to_string_lossy().into_owned());
            }
        }
    }

    for candidate in candidates {
        if Path::new(&candidate).exists() {
            return Some(candidate);
        }
        if Command::new(&candidate).arg("--help").output().is_ok() {
            return Some(candidate);
        }
    }
    None
}

pub fn decode_btor2_witness(
    witness_text: &str,
    state_symbols: &[(String, ScalarType)],
) -> Vec<Vec<(String, String)>> {
    let mut frames: Vec<Vec<(String, String)>> = Vec::new();
    let mut current_frame: Option<Vec<(String, String)>> = None;

    for raw_line in witness_text.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with(';')
            || line == "sat"
            || line == "."
            || line.starts_with('b')
        {
            continue;
        }
        if line.starts_with('#') {
            if let Some(f) = current_frame.take() {
                frames.push(f);
            }
            current_frame = Some(Vec::new());
            continue;
        }
        if line.starts_with('@') {
            if let Some(f) = current_frame.take() {
                frames.push(f);
            }
            continue;
        }

        if let Some(frame) = current_frame.as_mut() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                if let Ok(state_idx) = parts[0].parse::<usize>() {
                    if let Some((display_name, ty)) = state_symbols.get(state_idx) {
                        let bits = parts[1];
                        let formatted = decode_bits(bits, ty);
                        frame.push((display_name.clone(), formatted));
                    }
                }
            }
        }
    }

    if let Some(f) = current_frame.take() {
        if !f.is_empty() {
            frames.push(f);
        }
    }

    frames
}

fn decode_bits(bits: &str, ty: &ScalarType) -> String {
    let val = u64::from_str_radix(bits, 2).unwrap_or(0);
    match ty {
        ScalarType::Bool => {
            if val == 0 {
                "FALSE".to_string()
            } else {
                "TRUE".to_string()
            }
        }
        ScalarType::UInt(_) => val.to_string(),
        ScalarType::SInt(w) => {
            let signed = if *w == 0 || *w >= 64 {
                val as i64
            } else {
                let sh = 64 - *w;
                ((val << sh) as i64) >> sh
            };
            signed.to_string()
        }
        ScalarType::OptInt { width, sentinel } => {
            let sent_code = if *width >= 64 {
                u64::MAX
            } else {
                (1u64 << *width) - 1
            };
            if val == sent_code {
                format!("\"{}\"", sentinel)
            } else {
                val.to_string()
            }
        }
        ScalarType::Enum(variants) => variants
            .get(val as usize)
            .map(|s| format!("\"{}\"", s))
            .unwrap_or_else(|| format!("enum({})", val)),
        ScalarType::BitSet(universe) => {
            let members: Vec<&str> = universe
                .iter()
                .enumerate()
                .filter(|(i, _)| (val >> i) & 1 != 0)
                .map(|(_, s)| s.as_str())
                .collect();
            format!("{{{}}}", members.join(", "))
        }
        ScalarType::IntBitSet(w) => {
            let members: Vec<String> = (0..*w)
                .filter(|i| (val >> i) & 1 != 0)
                .map(|i| i.to_string())
                .collect();
            format!("{{{}}}", members.join(", "))
        }
        ScalarType::PairBitSet {
            int_width,
            universe,
        } => {
            let mut members = Vec::new();
            for (ei, elem) in universe.iter().enumerate() {
                for g in 0..*int_width {
                    let bit = (ei as u32) * (*int_width) + g;
                    if bit < 64 && ((val >> bit) & 1 != 0) {
                        members.push(format!("<<{}, {}>>", g, elem));
                    }
                }
            }
            format!("{{{}}}", members.join(", "))
        }
    }
}
