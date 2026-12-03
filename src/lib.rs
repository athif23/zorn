pub mod btor2;
pub mod driver;
pub mod engine;
pub mod frontend;
pub mod ir;

use std::fs;
use std::path::Path;

pub use btor2::{emit_btor2, Btor2Output};
pub use driver::{decode_btor2_witness, detect_default_solver, run_solver, CheckOutcome};
pub use engine::{NativeEngine, NativeOptions, NativeOutcome, NativeStats};
pub use frontend::{parse_config, parse_module, resolve_module_imports};
pub use ir::{lower_to_flat_ir, FlatSystem, LowerOptions};

pub fn compile_files(
    tla_path: &Path,
    cfg_path: &Path,
    opts: LowerOptions,
) -> Result<(FlatSystem, Btor2Output), String> {
    let tla_src = fs::read_to_string(tla_path)
        .map_err(|e| format!("Failed to read '{}': {}", tla_path.display(), e))?;
    let cfg_src = fs::read_to_string(cfg_path)
        .map_err(|e| format!("Failed to read '{}': {}", cfg_path.display(), e))?;

    let mut module = parse_module(&tla_src)?;
    let search_dir = tla_path.parent().unwrap_or_else(|| Path::new("."));
    resolve_module_imports(&mut module, search_dir)?;
    let config = parse_config(&cfg_src)?;
    let flat = lower_to_flat_ir(&module, &config, opts)?;
    let btor = emit_btor2(&flat);
    Ok((flat, btor))
}
