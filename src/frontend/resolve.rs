use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::frontend::ast::{ExceptStep, Expr, ModuleAst, OpDef};
use crate::frontend::parser::parse_module;

pub fn is_builtin_module(name: &str) -> bool {
    matches!(
        name,
        "Naturals"
            | "Integers"
            | "Reals"
            | "FiniteSets"
            | "Sequences"
            | "Bags"
            | "TLC"
            | "TLAPS"
            | "FiniteSetTheorems"
            | "SequenceTheorems"
            | "SequencesTheorems"
            | "FunctionTheorems"
            | "FunctionsTheorems"
            | "NaturalsInduction"
            | "WellFoundedInduction"
            | "Randomization"
            | "Json"
            | "IOUtils"
            | "Functions"
            | "FiniteSetsExt"
            | "SequencesExt"
            | "Folds"
            | "TLCExt"
            | "Bitwise"
            | "Relation"
            | "Graphs"
            | "UndirectedGraphs"
            | "BagsExt"
    )
}

/// Resolve all non-builtin `EXTENDS` and `INSTANCE` declarations by loading sibling `.tla`
/// modules from `search_dir` and instantiating their operators into `module.defs` at compile time.
pub fn resolve_module_imports(module: &mut ModuleAst, search_dir: &Path) -> Result<(), String> {
    let mut stack = BTreeSet::new();
    stack.insert(module.name.clone());
    resolve_recursive(module, search_dir, &mut stack)
}

fn resolve_recursive(
    module: &mut ModuleAst,
    search_dir: &Path,
    stack: &mut BTreeSet<String>,
) -> Result<(), String> {
    // 1. Resolve non-builtin EXTENDS modules and merge their constants, variables, and defs.
    let ext_names: Vec<String> = module.extends.clone();
    let mut extended_constants = Vec::new();
    let mut extended_variables = Vec::new();
    let mut extended_defs = Vec::new();

    for ext in ext_names {
        let local_exists = search_dir.join(format!("{}.tla", ext)).exists();
        if !local_exists && is_builtin_module(&ext) {
            continue;
        }
        if !stack.insert(ext.clone()) {
            return Err(format!(
                "Cyclic module EXTENDS/INSTANCE involving '{}'",
                ext
            ));
        }
        let mut sub = load_module(&ext, search_dir)?;
        resolve_recursive(&mut sub, search_dir, stack)?;
        stack.remove(&ext);

        for c in sub.constants {
            if !module.constants.contains(&c) && !extended_constants.contains(&c) {
                extended_constants.push(c);
            }
        }
        for v in sub.variables {
            if !module.variables.contains(&v) && !extended_variables.contains(&v) {
                extended_variables.push(v);
            }
        }
        for d in sub.defs {
            if !module.defs.iter().any(|existing| existing.name == d.name)
                && !extended_defs
                    .iter()
                    .any(|existing: &OpDef| existing.name == d.name)
            {
                extended_defs.push(d);
            }
        }
    }

    if !extended_constants.is_empty() {
        extended_constants.extend(std::mem::take(&mut module.constants));
        module.constants = extended_constants;
    }
    if !extended_variables.is_empty() {
        extended_variables.extend(std::mem::take(&mut module.variables));
        module.variables = extended_variables;
    }
    if !extended_defs.is_empty() {
        extended_defs.extend(std::mem::take(&mut module.defs));
        module.defs = extended_defs;
    }

    // 2. Resolve INSTANCE declarations (both standalone `INSTANCE Mod` and named `M == INSTANCE Mod`).
    let instances = std::mem::take(&mut module.instances);
    let outer_vars: BTreeSet<String> = module.variables.iter().cloned().collect();
    let outer_zero_arg_ops = state_dependent_zero_arg_ops(&module.defs, &outer_vars);

    for inst in instances {
        if is_builtin_module(&inst.module) {
            continue;
        }
        if !stack.insert(inst.module.clone()) {
            return Err(format!(
                "Cyclic module EXTENDS/INSTANCE involving '{}'",
                inst.module
            ));
        }
        let mut sub = load_module(&inst.module, search_dir)?;
        resolve_recursive(&mut sub, search_dir, stack)?;
        stack.remove(&inst.module);

        // Build substitution map: explicit `WITH` plus implicit identity substitution for
        // any CONSTANT/VARIABLE of `sub` not named in `WITH`.
        let mut subst: BTreeMap<String, Expr> = BTreeMap::new();
        for (k, expr) in &inst.substitutions {
            subst.insert(k.clone(), expr.clone());
        }
        for sym in sub.constants.iter().chain(sub.variables.iter()) {
            subst
                .entry(sym.clone())
                .or_insert_with(|| Expr::Ident(sym.clone()));
        }

        // Rename instantiated operators under `alias!Op` when named, or keep unqualified when standalone.
        let mut op_rename: BTreeMap<String, String> = BTreeMap::new();
        for d in &sub.defs {
            let new_name = match &inst.alias {
                Some(alias) => format!("{}!{}", alias, d.name),
                None => d.name.clone(),
            };
            op_rename.insert(d.name.clone(), new_name);
        }

        let mut new_defs = Vec::with_capacity(sub.defs.len());
        for d in sub.defs {
            let renamed = op_rename
                .get(&d.name)
                .cloned()
                .unwrap_or_else(|| d.name.clone());
            // For standalone `INSTANCE Mod`, don't overwrite an operator already defined in the outer module.
            if inst.alias.is_none() && module.defs.iter().any(|existing| existing.name == renamed) {
                continue;
            }
            let mut params = inst.params.clone();
            params.extend(d.params.clone());
            let mut bound: BTreeSet<String> = params.iter().cloned().collect();
            let body = instantiate_expr(
                &d.body,
                &subst,
                &op_rename,
                &outer_vars,
                &outer_zero_arg_ops,
                &mut bound,
            );
            new_defs.push(OpDef {
                name: renamed,
                params,
                body,
            });
        }

        module.defs.extend(new_defs);
    }

    Ok(())
}

fn load_module(mod_name: &str, search_dir: &Path) -> Result<ModuleAst, String> {
    let path = search_dir.join(format!("{}.tla", mod_name));
    let src = fs::read_to_string(&path).map_err(|e| {
        format!(
            "Failed to load module '{}' from '{}': {}",
            mod_name,
            path.display(),
            e
        )
    })?;
    parse_module(&src).map_err(|e| format!("In module '{}': {}", mod_name, e))
}

/// Compute the set of zero-arg operator names in `defs` whose bodies transitively
/// reference at least one state variable in `state_vars`. Constant-level operators
/// (like `ProcSet == 1..2` or `Node == 0..N-1`) are excluded so priming leaves them untouched.
pub fn state_dependent_zero_arg_ops(
    defs: &[OpDef],
    state_vars: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut dep = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for d in defs {
            if !d.params.is_empty() || dep.contains(&d.name) {
                continue;
            }
            if expr_mentions_any(&d.body, state_vars, &dep) {
                dep.insert(d.name.clone());
                changed = true;
            }
        }
    }
    dep
}

fn expr_mentions_any(
    expr: &Expr,
    state_vars: &BTreeSet<String>,
    dep_ops: &BTreeSet<String>,
) -> bool {
    match expr {
        Expr::Bool(_) | Expr::Int(_) | Expr::Str(_) | Expr::At => false,
        Expr::Ident(id) | Expr::Prime(id) => state_vars.contains(id) || dep_ops.contains(id),
        Expr::Tuple(xs) | Expr::Cartesian(xs) | Expr::SetEnum(xs) | Expr::Unchanged(xs) => {
            xs.iter().any(|x| expr_mentions_any(x, state_vars, dep_ops))
        }
        Expr::Subset(x)
        | Expr::Domain(x)
        | Expr::BigUnion(x)
        | Expr::Enabled(x)
        | Expr::Always(x)
        | Expr::AlwaysEventually(x)
        | Expr::Eventually(x) => expr_mentions_any(x, state_vars, dep_ops),
        Expr::Unary { expr: x, .. } => expr_mentions_any(x, state_vars, dep_ops),
        Expr::Binary { lhs, rhs, .. } => {
            expr_mentions_any(lhs, state_vars, dep_ops)
                || expr_mentions_any(rhs, state_vars, dep_ops)
        }
        Expr::Range { lo, hi } => {
            expr_mentions_any(lo, state_vars, dep_ops) || expr_mentions_any(hi, state_vars, dep_ops)
        }
        Expr::FuncSet { domain, codomain } => {
            expr_mentions_any(domain, state_vars, dep_ops)
                || expr_mentions_any(codomain, state_vars, dep_ops)
        }
        Expr::FuncApp { func, arg } => {
            expr_mentions_any(func, state_vars, dep_ops)
                || expr_mentions_any(arg, state_vars, dep_ops)
        }
        Expr::FieldAccess { base, .. } => expr_mentions_any(base, state_vars, dep_ops),
        Expr::Record(fs) | Expr::RecordSet(fs) => fs
            .iter()
            .any(|(_, v)| expr_mentions_any(v, state_vars, dep_ops)),
        Expr::Call { args, .. } => args
            .iter()
            .any(|a| expr_mentions_any(a, state_vars, dep_ops)),
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            expr_mentions_any(cond, state_vars, dep_ops)
                || expr_mentions_any(then_br, state_vars, dep_ops)
                || expr_mentions_any(else_br, state_vars, dep_ops)
        }
        Expr::Case { arms, other } => {
            arms.iter().any(|(c, v)| {
                expr_mentions_any(c, state_vars, dep_ops)
                    || expr_mentions_any(v, state_vars, dep_ops)
            }) || other
                .as_ref()
                .is_some_and(|o| expr_mentions_any(o, state_vars, dep_ops))
        }
        Expr::SetFilter { domain, pred, .. } => {
            expr_mentions_any(domain, state_vars, dep_ops)
                || expr_mentions_any(pred, state_vars, dep_ops)
        }
        Expr::Exists { domain, body, .. }
        | Expr::Forall { domain, body, .. }
        | Expr::Choose { domain, body, .. }
        | Expr::FuncConstruct { domain, body, .. } => {
            expr_mentions_any(domain, state_vars, dep_ops)
                || expr_mentions_any(body, state_vars, dep_ops)
        }
        Expr::SetMap { body, binders } => {
            expr_mentions_any(body, state_vars, dep_ops)
                || binders
                    .iter()
                    .any(|(_, d)| expr_mentions_any(d, state_vars, dep_ops))
        }
        Expr::Let { defs, body } => {
            defs.iter()
                .any(|d| expr_mentions_any(&d.body, state_vars, dep_ops))
                || expr_mentions_any(body, state_vars, dep_ops)
        }
        Expr::Lambda { body, .. } => expr_mentions_any(body, state_vars, dep_ops),
        Expr::FuncExcept { base, updates } => {
            expr_mentions_any(base, state_vars, dep_ops)
                || updates.iter().any(|(steps, v)| {
                    expr_mentions_any(v, state_vars, dep_ops)
                        || steps.iter().any(|s| match s {
                            ExceptStep::Index(ix) => expr_mentions_any(ix, state_vars, dep_ops),
                            ExceptStep::Field(_) => false,
                        })
                })
        }
        Expr::AlwaysAction { body, .. } => expr_mentions_any(body, state_vars, dep_ops),
        Expr::WeakFairness { action, .. } | Expr::StrongFairness { action, .. } => {
            expr_mentions_any(action, state_vars, dep_ops)
        }
    }
}

/// Syntactically distribute prime (`'`) onto state variables and zero-arg state operators inside `expr`.
pub fn prime_expr(
    expr: &Expr,
    state_vars: &BTreeSet<String>,
    zero_arg_ops: &BTreeSet<String>,
    bound: &mut BTreeSet<String>,
) -> Expr {
    match expr {
        Expr::Bool(_) | Expr::Int(_) | Expr::Str(_) | Expr::At | Expr::Prime(_) => expr.clone(),
        Expr::Ident(id) => {
            if !bound.contains(id) && (state_vars.contains(id) || zero_arg_ops.contains(id)) {
                Expr::Prime(id.clone())
            } else {
                expr.clone()
            }
        }
        Expr::Tuple(xs) => Expr::Tuple(
            xs.iter()
                .map(|x| prime_expr(x, state_vars, zero_arg_ops, bound))
                .collect(),
        ),
        Expr::Cartesian(xs) => Expr::Cartesian(
            xs.iter()
                .map(|x| prime_expr(x, state_vars, zero_arg_ops, bound))
                .collect(),
        ),
        Expr::SetEnum(xs) => Expr::SetEnum(
            xs.iter()
                .map(|x| prime_expr(x, state_vars, zero_arg_ops, bound))
                .collect(),
        ),
        Expr::Unchanged(xs) => Expr::Unchanged(
            xs.iter()
                .map(|x| prime_expr(x, state_vars, zero_arg_ops, bound))
                .collect(),
        ),
        Expr::Subset(x) => Expr::Subset(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound))),
        Expr::Domain(x) => Expr::Domain(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound))),
        Expr::BigUnion(x) => {
            Expr::BigUnion(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound)))
        }
        Expr::Enabled(x) => Expr::Enabled(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound))),
        Expr::Always(x) => Expr::Always(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound))),
        Expr::AlwaysEventually(x) => {
            Expr::AlwaysEventually(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound)))
        }
        Expr::Eventually(x) => {
            Expr::Eventually(Box::new(prime_expr(x, state_vars, zero_arg_ops, bound)))
        }
        Expr::Unary { op, expr: x } => Expr::Unary {
            op: op.clone(),
            expr: Box::new(prime_expr(x, state_vars, zero_arg_ops, bound)),
        },
        Expr::Binary { op, lhs, rhs } => Expr::Binary {
            op: op.clone(),
            lhs: Box::new(prime_expr(lhs, state_vars, zero_arg_ops, bound)),
            rhs: Box::new(prime_expr(rhs, state_vars, zero_arg_ops, bound)),
        },
        Expr::Range { lo, hi } => Expr::Range {
            lo: Box::new(prime_expr(lo, state_vars, zero_arg_ops, bound)),
            hi: Box::new(prime_expr(hi, state_vars, zero_arg_ops, bound)),
        },
        Expr::FuncSet { domain, codomain } => Expr::FuncSet {
            domain: Box::new(prime_expr(domain, state_vars, zero_arg_ops, bound)),
            codomain: Box::new(prime_expr(codomain, state_vars, zero_arg_ops, bound)),
        },
        Expr::FuncApp { func, arg } => Expr::FuncApp {
            func: Box::new(prime_expr(func, state_vars, zero_arg_ops, bound)),
            arg: Box::new(prime_expr(arg, state_vars, zero_arg_ops, bound)),
        },
        Expr::FieldAccess { base, field } => Expr::FieldAccess {
            base: Box::new(prime_expr(base, state_vars, zero_arg_ops, bound)),
            field: field.clone(),
        },
        Expr::Record(fs) => Expr::Record(
            fs.iter()
                .map(|(k, v)| (k.clone(), prime_expr(v, state_vars, zero_arg_ops, bound)))
                .collect(),
        ),
        Expr::RecordSet(fs) => Expr::RecordSet(
            fs.iter()
                .map(|(k, v)| (k.clone(), prime_expr(v, state_vars, zero_arg_ops, bound)))
                .collect(),
        ),
        Expr::Call { name, args } => Expr::Call {
            name: name.clone(),
            args: args
                .iter()
                .map(|a| prime_expr(a, state_vars, zero_arg_ops, bound))
                .collect(),
        },
        Expr::If {
            cond,
            then_br,
            else_br,
        } => Expr::If {
            cond: Box::new(prime_expr(cond, state_vars, zero_arg_ops, bound)),
            then_br: Box::new(prime_expr(then_br, state_vars, zero_arg_ops, bound)),
            else_br: Box::new(prime_expr(else_br, state_vars, zero_arg_ops, bound)),
        },
        Expr::Case { arms, other } => Expr::Case {
            arms: arms
                .iter()
                .map(|(c, v)| {
                    (
                        prime_expr(c, state_vars, zero_arg_ops, bound),
                        prime_expr(v, state_vars, zero_arg_ops, bound),
                    )
                })
                .collect(),
            other: other
                .as_ref()
                .map(|o| Box::new(prime_expr(o, state_vars, zero_arg_ops, bound))),
        },
        Expr::SetFilter { var, domain, pred } => {
            let d = prime_expr(domain, state_vars, zero_arg_ops, bound);
            let added = bound.insert(var.clone());
            let p = prime_expr(pred, state_vars, zero_arg_ops, bound);
            if added {
                bound.remove(var);
            }
            Expr::SetFilter {
                var: var.clone(),
                domain: Box::new(d),
                pred: Box::new(p),
            }
        }
        Expr::Exists { var, domain, body } => {
            let d = prime_expr(domain, state_vars, zero_arg_ops, bound);
            let added = bound.insert(var.clone());
            let b = prime_expr(body, state_vars, zero_arg_ops, bound);
            if added {
                bound.remove(var);
            }
            Expr::Exists {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::Forall { var, domain, body } => {
            let d = prime_expr(domain, state_vars, zero_arg_ops, bound);
            let added = bound.insert(var.clone());
            let b = prime_expr(body, state_vars, zero_arg_ops, bound);
            if added {
                bound.remove(var);
            }
            Expr::Forall {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::FuncConstruct { var, domain, body } => {
            let d = prime_expr(domain, state_vars, zero_arg_ops, bound);
            let added = bound.insert(var.clone());
            let b = prime_expr(body, state_vars, zero_arg_ops, bound);
            if added {
                bound.remove(var);
            }
            Expr::FuncConstruct {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::Choose { var, domain, body } => {
            let d = prime_expr(domain, state_vars, zero_arg_ops, bound);
            let added = bound.insert(var.clone());
            let b = prime_expr(body, state_vars, zero_arg_ops, bound);
            if added {
                bound.remove(var);
            }
            Expr::Choose {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::SetMap { body, binders } => {
            let mut new_binders = Vec::with_capacity(binders.len());
            let mut added = Vec::new();
            for (v, d) in binders {
                let nd = prime_expr(d, state_vars, zero_arg_ops, bound);
                new_binders.push((v.clone(), nd));
                if bound.insert(v.clone()) {
                    added.push(v.clone());
                }
            }
            let nb = prime_expr(body, state_vars, zero_arg_ops, bound);
            for v in added {
                bound.remove(&v);
            }
            Expr::SetMap {
                body: Box::new(nb),
                binders: new_binders,
            }
        }
        Expr::Let { defs, body } => {
            let mut added_names = Vec::new();
            for d in defs {
                if bound.insert(d.name.clone()) {
                    added_names.push(d.name.clone());
                }
            }
            let mut new_defs = Vec::with_capacity(defs.len());
            for d in defs {
                let mut added_p = Vec::new();
                for p in &d.params {
                    if bound.insert(p.clone()) {
                        added_p.push(p.clone());
                    }
                }
                let nb = prime_expr(&d.body, state_vars, zero_arg_ops, bound);
                for p in added_p {
                    bound.remove(&p);
                }
                new_defs.push(OpDef {
                    name: d.name.clone(),
                    params: d.params.clone(),
                    body: nb,
                });
            }
            let nb = prime_expr(body, state_vars, zero_arg_ops, bound);
            for n in added_names {
                bound.remove(&n);
            }
            Expr::Let {
                defs: new_defs,
                body: Box::new(nb),
            }
        }
        Expr::Lambda { params, body } => {
            let mut added = Vec::new();
            for p in params {
                if bound.insert(p.clone()) {
                    added.push(p.clone());
                }
            }
            let nb = prime_expr(body, state_vars, zero_arg_ops, bound);
            for p in added {
                bound.remove(&p);
            }
            Expr::Lambda {
                params: params.clone(),
                body: Box::new(nb),
            }
        }
        Expr::FuncExcept { base, updates } => Expr::FuncExcept {
            base: Box::new(prime_expr(base, state_vars, zero_arg_ops, bound)),
            updates: updates
                .iter()
                .map(|(steps, v)| {
                    let nsteps = steps
                        .iter()
                        .map(|s| match s {
                            ExceptStep::Index(ix) => {
                                ExceptStep::Index(prime_expr(ix, state_vars, zero_arg_ops, bound))
                            }
                            ExceptStep::Field(f) => ExceptStep::Field(f.clone()),
                        })
                        .collect();
                    (nsteps, prime_expr(v, state_vars, zero_arg_ops, bound))
                })
                .collect(),
        },
        Expr::AlwaysAction { body, subscript } => Expr::AlwaysAction {
            body: Box::new(prime_expr(body, state_vars, zero_arg_ops, bound)),
            subscript: subscript.clone(),
        },
        Expr::WeakFairness { subscript, action } => Expr::WeakFairness {
            subscript: subscript.clone(),
            action: Box::new(prime_expr(action, state_vars, zero_arg_ops, bound)),
        },
        Expr::StrongFairness { subscript, action } => Expr::StrongFairness {
            subscript: subscript.clone(),
            action: Box::new(prime_expr(action, state_vars, zero_arg_ops, bound)),
        },
    }
}

fn instantiate_expr(
    expr: &Expr,
    subst: &BTreeMap<String, Expr>,
    op_rename: &BTreeMap<String, String>,
    outer_vars: &BTreeSet<String>,
    outer_zero_arg_ops: &BTreeSet<String>,
    bound: &mut BTreeSet<String>,
) -> Expr {
    match expr {
        Expr::Bool(_) | Expr::Int(_) | Expr::Str(_) | Expr::At => expr.clone(),
        Expr::Ident(id) => {
            if bound.contains(id) {
                return expr.clone();
            }
            if let Some(rep) = subst.get(id) {
                return rep.clone();
            }
            if let Some(renamed) = op_rename.get(id) {
                return Expr::Ident(renamed.clone());
            }
            expr.clone()
        }
        Expr::Prime(id) => {
            if let Some(rep) = subst.get(id) {
                let mut empty_bound = BTreeSet::new();
                return prime_expr(rep, outer_vars, outer_zero_arg_ops, &mut empty_bound);
            }
            if let Some(renamed) = op_rename.get(id) {
                return Expr::Prime(renamed.clone());
            }
            expr.clone()
        }
        Expr::Tuple(xs) => Expr::Tuple(
            xs.iter()
                .map(|x| {
                    instantiate_expr(x, subst, op_rename, outer_vars, outer_zero_arg_ops, bound)
                })
                .collect(),
        ),
        Expr::Cartesian(xs) => Expr::Cartesian(
            xs.iter()
                .map(|x| {
                    instantiate_expr(x, subst, op_rename, outer_vars, outer_zero_arg_ops, bound)
                })
                .collect(),
        ),
        Expr::SetEnum(xs) => Expr::SetEnum(
            xs.iter()
                .map(|x| {
                    instantiate_expr(x, subst, op_rename, outer_vars, outer_zero_arg_ops, bound)
                })
                .collect(),
        ),
        Expr::Unchanged(xs) => Expr::Unchanged(
            xs.iter()
                .map(|x| {
                    instantiate_expr(x, subst, op_rename, outer_vars, outer_zero_arg_ops, bound)
                })
                .collect(),
        ),
        Expr::Subset(x) => Expr::Subset(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::Domain(x) => Expr::Domain(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::BigUnion(x) => Expr::BigUnion(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::Enabled(x) => Expr::Enabled(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::Always(x) => Expr::Always(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::AlwaysEventually(x) => Expr::AlwaysEventually(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::Eventually(x) => Expr::Eventually(Box::new(instantiate_expr(
            x,
            subst,
            op_rename,
            outer_vars,
            outer_zero_arg_ops,
            bound,
        ))),
        Expr::Unary { op, expr: x } => Expr::Unary {
            op: op.clone(),
            expr: Box::new(instantiate_expr(
                x,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::Binary { op, lhs, rhs } => Expr::Binary {
            op: op.clone(),
            lhs: Box::new(instantiate_expr(
                lhs,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            rhs: Box::new(instantiate_expr(
                rhs,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::Range { lo, hi } => Expr::Range {
            lo: Box::new(instantiate_expr(
                lo,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            hi: Box::new(instantiate_expr(
                hi,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::FuncSet { domain, codomain } => Expr::FuncSet {
            domain: Box::new(instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            codomain: Box::new(instantiate_expr(
                codomain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::FuncApp { func, arg } => Expr::FuncApp {
            func: Box::new(instantiate_expr(
                func,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            arg: Box::new(instantiate_expr(
                arg,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::FieldAccess { base, field } => Expr::FieldAccess {
            base: Box::new(instantiate_expr(
                base,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            field: field.clone(),
        },
        Expr::Record(fs) => Expr::Record(
            fs.iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        instantiate_expr(
                            v,
                            subst,
                            op_rename,
                            outer_vars,
                            outer_zero_arg_ops,
                            bound,
                        ),
                    )
                })
                .collect(),
        ),
        Expr::RecordSet(fs) => Expr::RecordSet(
            fs.iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        instantiate_expr(
                            v,
                            subst,
                            op_rename,
                            outer_vars,
                            outer_zero_arg_ops,
                            bound,
                        ),
                    )
                })
                .collect(),
        ),
        Expr::Call { name, args } => {
            let renamed = if bound.contains(name) {
                name.clone()
            } else {
                op_rename.get(name).cloned().unwrap_or_else(|| name.clone())
            };
            Expr::Call {
                name: renamed,
                args: args
                    .iter()
                    .map(|a| {
                        instantiate_expr(a, subst, op_rename, outer_vars, outer_zero_arg_ops, bound)
                    })
                    .collect(),
            }
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => Expr::If {
            cond: Box::new(instantiate_expr(
                cond,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            then_br: Box::new(instantiate_expr(
                then_br,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            else_br: Box::new(instantiate_expr(
                else_br,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::Case { arms, other } => Expr::Case {
            arms: arms
                .iter()
                .map(|(c, v)| {
                    (
                        instantiate_expr(
                            c,
                            subst,
                            op_rename,
                            outer_vars,
                            outer_zero_arg_ops,
                            bound,
                        ),
                        instantiate_expr(
                            v,
                            subst,
                            op_rename,
                            outer_vars,
                            outer_zero_arg_ops,
                            bound,
                        ),
                    )
                })
                .collect(),
            other: other.as_ref().map(|o| {
                Box::new(instantiate_expr(
                    o,
                    subst,
                    op_rename,
                    outer_vars,
                    outer_zero_arg_ops,
                    bound,
                ))
            }),
        },
        Expr::SetFilter { var, domain, pred } => {
            let d = instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            let added = bound.insert(var.clone());
            let p = instantiate_expr(
                pred,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            if added {
                bound.remove(var);
            }
            Expr::SetFilter {
                var: var.clone(),
                domain: Box::new(d),
                pred: Box::new(p),
            }
        }
        Expr::Exists { var, domain, body } => {
            let d = instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            let added = bound.insert(var.clone());
            let b = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            if added {
                bound.remove(var);
            }
            Expr::Exists {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::Forall { var, domain, body } => {
            let d = instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            let added = bound.insert(var.clone());
            let b = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            if added {
                bound.remove(var);
            }
            Expr::Forall {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::FuncConstruct { var, domain, body } => {
            let d = instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            let added = bound.insert(var.clone());
            let b = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            if added {
                bound.remove(var);
            }
            Expr::FuncConstruct {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::Choose { var, domain, body } => {
            let d = instantiate_expr(
                domain,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            let added = bound.insert(var.clone());
            let b = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            if added {
                bound.remove(var);
            }
            Expr::Choose {
                var: var.clone(),
                domain: Box::new(d),
                body: Box::new(b),
            }
        }
        Expr::SetMap { body, binders } => {
            let mut new_binders = Vec::with_capacity(binders.len());
            let mut added = Vec::new();
            for (v, d) in binders {
                let nd =
                    instantiate_expr(d, subst, op_rename, outer_vars, outer_zero_arg_ops, bound);
                new_binders.push((v.clone(), nd));
                if bound.insert(v.clone()) {
                    added.push(v.clone());
                }
            }
            let nb = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            for v in added {
                bound.remove(&v);
            }
            Expr::SetMap {
                body: Box::new(nb),
                binders: new_binders,
            }
        }
        Expr::Let { defs, body } => {
            let mut added_names = Vec::new();
            for d in defs {
                if bound.insert(d.name.clone()) {
                    added_names.push(d.name.clone());
                }
            }
            let mut new_defs = Vec::with_capacity(defs.len());
            for d in defs {
                let mut added_p = Vec::new();
                for p in &d.params {
                    if bound.insert(p.clone()) {
                        added_p.push(p.clone());
                    }
                }
                let nb = instantiate_expr(
                    &d.body,
                    subst,
                    op_rename,
                    outer_vars,
                    outer_zero_arg_ops,
                    bound,
                );
                for p in added_p {
                    bound.remove(&p);
                }
                new_defs.push(OpDef {
                    name: d.name.clone(),
                    params: d.params.clone(),
                    body: nb,
                });
            }
            let nb = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            for n in added_names {
                bound.remove(&n);
            }
            Expr::Let {
                defs: new_defs,
                body: Box::new(nb),
            }
        }
        Expr::Lambda { params, body } => {
            let mut added = Vec::new();
            for p in params {
                if bound.insert(p.clone()) {
                    added.push(p.clone());
                }
            }
            let nb = instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            );
            for p in added {
                bound.remove(&p);
            }
            Expr::Lambda {
                params: params.clone(),
                body: Box::new(nb),
            }
        }
        Expr::FuncExcept { base, updates } => Expr::FuncExcept {
            base: Box::new(instantiate_expr(
                base,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            updates: updates
                .iter()
                .map(|(steps, v)| {
                    let nsteps = steps
                        .iter()
                        .map(|s| match s {
                            ExceptStep::Index(ix) => ExceptStep::Index(instantiate_expr(
                                ix,
                                subst,
                                op_rename,
                                outer_vars,
                                outer_zero_arg_ops,
                                bound,
                            )),
                            ExceptStep::Field(f) => ExceptStep::Field(f.clone()),
                        })
                        .collect();
                    (
                        nsteps,
                        instantiate_expr(
                            v,
                            subst,
                            op_rename,
                            outer_vars,
                            outer_zero_arg_ops,
                            bound,
                        ),
                    )
                })
                .collect(),
        },
        Expr::AlwaysAction { body, subscript } => Expr::AlwaysAction {
            body: Box::new(instantiate_expr(
                body,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
            subscript: rename_subscript(subscript, subst, op_rename),
        },
        Expr::WeakFairness { subscript, action } => Expr::WeakFairness {
            subscript: rename_subscript(subscript, subst, op_rename),
            action: Box::new(instantiate_expr(
                action,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
        Expr::StrongFairness { subscript, action } => Expr::StrongFairness {
            subscript: rename_subscript(subscript, subst, op_rename),
            action: Box::new(instantiate_expr(
                action,
                subst,
                op_rename,
                outer_vars,
                outer_zero_arg_ops,
                bound,
            )),
        },
    }
}

fn rename_subscript(
    subscript: &str,
    subst: &BTreeMap<String, Expr>,
    op_rename: &BTreeMap<String, String>,
) -> String {
    if let Some(renamed) = op_rename.get(subscript) {
        return renamed.clone();
    }
    if let Some(Expr::Ident(id)) = subst.get(subscript) {
        return id.clone();
    }
    subscript.to_string()
}
