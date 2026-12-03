use std::collections::{BTreeMap, BTreeSet};

use crate::frontend::ast::{
    BinOp, ConfigAst, ConstValue, ExceptStep, Expr, ModuleAst, OpDef, UnOp,
};
use crate::frontend::{prime_expr, state_dependent_zero_arg_ops};
use crate::ir::{
    FairnessGroup, FlatAction, FlatBinOp, FlatExpr, FlatInput, FlatSystem, FlatVar,
    LivenessProperty, ScalarType, SymmetryGroup, SymmetrySpec, SymmetryValKind, SymmetryVarFamily,
};

#[derive(Debug, Clone)]
pub struct LowerOptions {
    pub int_width: u32,
}

impl Default for LowerOptions {
    fn default() -> Self {
        Self { int_width: 64 }
    }
}

/// Recursive compile-time layout of a TLA+ variable (flattened to scalar `FlatVar` leaf IDs).
#[derive(Debug, Clone)]
enum VarLayout {
    Scalar(usize),
    Record(BTreeMap<String, VarLayout>),
    Map {
        domain: Vec<String>,
        slots: BTreeMap<String, VarLayout>,
    },
    Seq {
        len_var: usize,
        max_len: usize,
        elems: Vec<VarLayout>,
    },
    TaggedRecordSet {
        variants: Vec<RecordVariantLayout>,
    },
}

impl VarLayout {
    fn collect_var_ids(&self, out: &mut Vec<usize>) {
        match self {
            VarLayout::Scalar(id) => out.push(*id),
            VarLayout::Record(fields) => {
                for v in fields.values() {
                    v.collect_var_ids(out);
                }
            }
            VarLayout::Map { slots, .. } => {
                for v in slots.values() {
                    v.collect_var_ids(out);
                }
            }
            VarLayout::Seq { len_var, elems, .. } => {
                out.push(*len_var);
                for e in elems {
                    e.collect_var_ids(out);
                }
            }
            VarLayout::TaggedRecordSet { variants } => {
                for v in variants {
                    out.extend(v.slot_vars.iter().copied());
                }
            }
        }
    }

    fn to_val(&self, primed: bool) -> LayoutVal {
        match self {
            VarLayout::Scalar(id) => LayoutVal::Scalar(if primed {
                FlatExpr::NextVar(*id)
            } else {
                FlatExpr::Var(*id)
            }),
            VarLayout::Record(fields) => LayoutVal::Record(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_val(primed)))
                    .collect(),
            ),
            VarLayout::Map { domain, slots } => LayoutVal::Map {
                domain: domain.clone(),
                slots: slots
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_val(primed)))
                    .collect(),
            },
            VarLayout::Seq { len_var, elems, .. } => LayoutVal::Seq {
                len: if primed {
                    FlatExpr::NextVar(*len_var)
                } else {
                    FlatExpr::Var(*len_var)
                },
                elems: elems.iter().map(|e| e.to_val(primed)).collect(),
            },
            VarLayout::TaggedRecordSet { variants } => LayoutVal::TaggedRecordSet {
                slot_vals: variants
                    .iter()
                    .map(|v| {
                        v.slot_vars
                            .iter()
                            .map(|&id| {
                                if primed {
                                    FlatExpr::NextVar(id)
                                } else {
                                    FlatExpr::Var(id)
                                }
                            })
                            .collect()
                    })
                    .collect(),
            },
        }
    }
}

/// Recursive lowered expression tree matching a `VarLayout`.
#[derive(Debug, Clone)]
enum LayoutVal {
    Scalar(FlatExpr),
    Record(BTreeMap<String, LayoutVal>),
    Map {
        domain: Vec<String>,
        slots: BTreeMap<String, LayoutVal>,
    },
    Seq {
        len: FlatExpr,
        elems: Vec<LayoutVal>,
    },
    TaggedRecordSet {
        slot_vals: Vec<Vec<FlatExpr>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldDomain {
    Ints { values: Vec<i64>, signed: bool },
    Elems(Vec<String>),
    Bools,
}

impl FieldDomain {
    fn len(&self) -> usize {
        match self {
            FieldDomain::Ints { values, .. } => values.len(),
            FieldDomain::Elems(v) => v.len(),
            FieldDomain::Bools => 2,
        }
    }

    fn elem_to_env(&self, idx: usize) -> EnvVal {
        match self {
            FieldDomain::Ints { values, signed } => {
                let v = values[idx];
                if *signed || v < 0 {
                    EnvVal::SignedIntVal(v)
                } else {
                    EnvVal::IntVal(v as u64)
                }
            }
            FieldDomain::Elems(v) => EnvVal::ModelElem(v[idx].clone()),
            FieldDomain::Bools => EnvVal::BoolVal(idx != 0),
        }
    }

    fn elem_label(&self, idx: usize) -> String {
        match self {
            FieldDomain::Ints { values, .. } => values[idx].to_string(),
            FieldDomain::Elems(v) => v[idx].clone(),
            FieldDomain::Bools => if idx != 0 { "TRUE" } else { "FALSE" }.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
struct RecordVariantLayout {
    tag_field: Option<String>,
    tag_value: String,
    fields: Vec<(String, FieldDomain)>,
    slot_vars: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RecordSetEntry {
    guard: FlatExpr,
    fields: BTreeMap<String, EnvVal>,
}

#[derive(Debug, Clone)]
enum EnvVal {
    ModelElem(String),
    StrVal(String),
    BoolVal(bool),
    IntVal(u64),
    SignedIntVal(i64),
    SymInput(usize),
    VarRef(String),
    PrimedVarRef(String),
    LocalOp(OpDef),
    Expr(Expr),
    ClosureExpr(Expr, BTreeMap<String, EnvVal>),
    StaticRecord(BTreeMap<String, EnvVal>),
    RecordSetView(Vec<RecordSetEntry>),
    BitSetMask {
        mask: u64,
        universe: Vec<String>,
    },
    FlatVal {
        expr: FlatExpr,
        set_ty: Option<ScalarType>,
    },
}

#[derive(Debug, Clone)]
struct PartialAction {
    label: String,
    guard: FlatExpr,
    updates: BTreeMap<usize, FlatExpr>,
}

struct Lowerer<'a> {
    module: &'a ModuleAst,
    config: &'a ConfigAst,
    constants: BTreeMap<String, ConstValue>,
    opts: LowerOptions,
    defs: BTreeMap<String, &'a OpDef>,
    vars: Vec<FlatVar>,
    layouts: BTreeMap<String, VarLayout>,
    inputs: Vec<FlatInput>,
    finite_sets: BTreeMap<String, Vec<String>>,
    default_universe: Vec<String>,
    enum_ty: ScalarType,
    /// Per-variable inferred bitset type (either `BitSet(universe)` or `IntBitSet(64)`).
    inferred_set_types: BTreeMap<String, ScalarType>,
}

impl<'a> Lowerer<'a> {
    fn new(module: &'a ModuleAst, config: &'a ConfigAst, opts: LowerOptions) -> Self {
        let mut constants = config.constants.clone();
        let mut defs = BTreeMap::new();
        let mut finite_sets = BTreeMap::new();
        let mut default_universe = Vec::new();

        for (k, v) in &constants {
            if let ConstValue::ModelSet(elems) = v {
                if default_universe.is_empty() {
                    default_universe = elems.clone();
                }
                finite_sets.insert(k.clone(), elems.clone());
            }
        }

        let mut all_strings = BTreeSet::new();
        for v in constants.values() {
            match v {
                ConstValue::ModelValue(s) => {
                    all_strings.insert(s.clone());
                }
                ConstValue::SetOfSets(sets) => {
                    for sub in sets {
                        for e in sub {
                            if e.parse::<i64>().is_err() && e != "TRUE" && e != "FALSE" {
                                all_strings.insert(e.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for d in &module.defs {
            defs.insert(d.name.clone(), d);
            collect_all_strings(&d.body, &mut all_strings);
            if d.params.is_empty() {
                match &d.body {
                    Expr::SetEnum(elems) => {
                        let mut names = Vec::new();
                        let mut ok = !elems.is_empty();
                        for e in elems {
                            match e {
                                Expr::Int(v) => names.push(v.to_string()),
                                Expr::Ident(s) => names.push(s.clone()),
                                Expr::Str(s) => names.push(s.clone()),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            if default_universe.is_empty() {
                                default_universe = names.clone();
                            }
                            finite_sets.insert(d.name.clone(), names);
                        }
                    }
                    Expr::Range { lo, hi } => {
                        if let (Some(l), Some(h)) = (
                            eval_const_u64(lo, &constants),
                            eval_const_u64(hi, &constants),
                        ) {
                            if h >= l && (h - l) <= 32 {
                                let names: Vec<String> = (l..=h).map(|x| x.to_string()).collect();
                                if default_universe.is_empty() {
                                    default_universe = names.clone();
                                }
                                finite_sets.insert(d.name.clone(), names);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Apply .cfg operator overrides (CONSTANT X <- Op) and constant shadowing.
        for (target, repl) in &config.op_overrides {
            if repl != target {
                if let Some(&op_def) = defs.get(repl) {
                    defs.insert(target.clone(), op_def);
                } else {
                    defs.remove(target);
                    constants.insert(target.clone(), ConstValue::ModelValue(repl.clone()));
                    all_strings.insert(repl.clone());
                }
                if let Some(elems) = finite_sets.get(repl).cloned() {
                    finite_sets.insert(target.clone(), elems);
                }
            } else {
                defs.remove(target);
                constants.insert(target.clone(), ConstValue::ModelValue(target.clone()));
                all_strings.insert(target.clone());
            }
        }
        // Any explicit .cfg constant assignment overrides module-level CHOOSE definitions of the same name.
        for k in constants.keys() {
            if let Some(def) = defs.get(k) {
                if def.params.is_empty() && matches!(def.body, Expr::Choose { .. }) {
                    defs.remove(k);
                }
            }
        }

        // Propagate finite_sets through zero-arg alias definitions (e.g. Ballot == Nat after Nat <- NatOverride).
        for _ in 0..4 {
            let mut added = Vec::new();
            for d in &module.defs {
                if d.params.is_empty() && !finite_sets.contains_key(&d.name) {
                    if let Expr::Ident(target) = &d.body {
                        if let Some(elems) = finite_sets.get(target) {
                            added.push((d.name.clone(), elems.clone()));
                        }
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            for (k, v) in added {
                finite_sets.insert(k, v);
            }
        }

        collect_value_used_model_sets(module, &finite_sets, &mut all_strings);
        let enum_ty = ScalarType::Enum(all_strings.into_iter().collect());
        let inferred_set_types = infer_empty_set_types(module, &finite_sets, &default_universe);

        Self {
            module,
            config,
            constants,
            opts,
            defs,
            vars: Vec::new(),
            layouts: BTreeMap::new(),
            inputs: Vec::new(),
            finite_sets,
            default_universe,
            enum_ty,
            inferred_set_types,
        }
    }

    fn resolve_spec(&self) -> Result<(String, String, Vec<Expr>, Vec<Expr>), String> {
        let mut wf_exprs = Vec::new();
        let mut sf_exprs = Vec::new();
        if !self.config.init.is_empty() && !self.config.next.is_empty() {
            return Ok((
                self.config.init.clone(),
                self.config.next.clone(),
                wf_exprs,
                sf_exprs,
            ));
        }
        let spec_name = self
            .config
            .specification
            .as_deref()
            .ok_or_else(|| "Config must specify SPECIFICATION or INIT/NEXT".to_string())?;
        let spec_def = self
            .defs
            .get(spec_name)
            .ok_or_else(|| format!("SPECIFICATION operator '{}' not found", spec_name))?;
        let mut parts = Vec::new();
        flatten_conjuncts(&spec_def.body, &mut parts);
        let mut init_name = self.config.init.clone();
        let mut next_name = self.config.next.clone();
        let mut expanded_spec_ops = BTreeSet::new();
        expanded_spec_ops.insert(spec_name.to_string());
        let mut idx = 0;
        while idx < parts.len() {
            let p = parts[idx];
            idx += 1;
            match p {
                Expr::Ident(name) => {
                    if let Some(def) = self.defs.get(name) {
                        if def.params.is_empty()
                            && (contains_always_action(&def.body)
                                || contains_weak_fairness(&def.body)
                                || contains_strong_fairness(&def.body))
                        {
                            if expanded_spec_ops.insert(name.clone()) {
                                flatten_conjuncts(&def.body, &mut parts);
                            }
                            continue;
                        }
                    }
                    if init_name.is_empty() {
                        init_name = name.clone();
                    }
                }
                Expr::AlwaysAction { body, .. } if next_name.is_empty() => {
                    if let Expr::Ident(name) = body.as_ref() {
                        next_name = name.clone();
                    }
                }
                Expr::WeakFairness { .. } => wf_exprs.push(p.clone()),
                Expr::StrongFairness { .. } => sf_exprs.push(p.clone()),
                Expr::Forall { body, .. } if contains_weak_fairness(body) => {
                    wf_exprs.push(p.clone());
                }
                Expr::Forall { body, .. } if contains_strong_fairness(body) => {
                    sf_exprs.push(p.clone());
                }
                _ => {}
            }
        }
        if init_name.is_empty() || next_name.is_empty() {
            return Err(format!(
                "Could not extract Init and Next from SPECIFICATION '{}'",
                spec_name
            ));
        }
        Ok((init_name, next_name, wf_exprs, sf_exprs))
    }

    fn run(mut self) -> Result<FlatSystem, String> {
        let (init_name, next_name, wf_exprs, sf_exprs) = self.resolve_spec()?;

        // 1. Lower Init to discover variable layouts, types, and initial values.
        let init_def = self
            .defs
            .get(&init_name)
            .ok_or_else(|| format!("INIT operator '{}' not found", init_name))?;
        let mut init_conjuncts = Vec::new();
        flatten_conjuncts(&init_def.body, &mut init_conjuncts);

        let mut deferred_init_filters: Vec<&Expr> = Vec::new();
        for c in init_conjuncts {
            self.process_init_conjunct(c, &mut deferred_init_filters)?;
        }

        for v in &self.module.variables {
            if !self.layouts.contains_key(v) {
                return Err(format!(
                    "Variable '{}' is not initialized in '{}'",
                    v, init_name
                ));
            }
        }

        let mut init_constraint: Option<FlatExpr> = None;
        for f in deferred_init_filters {
            let fexpr = self.lower_value_expr(f, &BTreeMap::new(), None, false)?;
            init_constraint = Some(match init_constraint {
                None => fexpr,
                Some(prev) => and_expr(prev, fexpr),
            });
        }

        // 2. Lower Next into flat guarded actions.
        let next_def = self
            .defs
            .get(&next_name)
            .ok_or_else(|| format!("NEXT operator '{}' not found", next_name))?;
        let seed = vec![PartialAction {
            label: next_name.clone(),
            guard: FlatExpr::BoolConst(true),
            updates: BTreeMap::new(),
        }];
        let partials = self.lower_action_expr(&next_def.body, &BTreeMap::new(), seed)?;
        let actions = finalize_partials(partials);

        if actions.is_empty() {
            return Err("NEXT produced zero feasible actions".to_string());
        }

        // 3. Lower all INVARIANTs.
        let mut inv_expr = FlatExpr::BoolConst(true);
        for inv_name in &self.config.invariants {
            let inv_def = self
                .defs
                .get(inv_name)
                .ok_or_else(|| format!("INVARIANT '{}' not found", inv_name))?;
            let lowered = self.lower_value_expr(&inv_def.body, &BTreeMap::new(), None, false)?;
            inv_expr = and_expr(inv_expr, lowered);
        }

        // 4. Lower all PROPERTIES: refinement `M!Spec`, two-state action properties `[][P]_vars`, and leads-to liveness `P ~> Q`.
        let mut init_properties = Vec::new();
        let mut action_properties = Vec::new();
        let mut liveness_properties = Vec::new();
        let mut skipped_properties = Vec::new();
        for prop_name in &self.config.properties {
            let Some(prop_def) = self.defs.get(prop_name) else {
                skipped_properties.push(prop_name.clone());
                continue;
            };
            let mut conjuncts = Vec::new();
            let mut visited = BTreeSet::new();
            visited.insert(prop_name.clone());
            self.flatten_property_conjuncts(&prop_def.body, &mut visited, &mut conjuncts);

            if conjuncts.len() == 1 {
                if let Expr::AlwaysAction { body, subscript } = &conjuncts[0] {
                    let step = self.lower_value_expr(body, &BTreeMap::new(), None, true)?;
                    let stutter = self.lower_subscript_stutter(subscript)?;
                    action_properties.push((prop_name.clone(), or_expr(step, stutter)));
                    continue;
                }
            }

            if conjuncts
                .iter()
                .any(|c| matches!(c, Expr::AlwaysAction { .. }))
            {
                // Refinement specification (e.g. `LSpec == L!Spec` -> `L!Init /\ [][L!Next]_L!vars`).
                let mut init_acc: Option<FlatExpr> = None;
                for c in &conjuncts {
                    if let Expr::AlwaysAction { body, subscript } = c {
                        let step = self.lower_value_expr(body, &BTreeMap::new(), None, true)?;
                        let stutter = self.lower_subscript_stutter(subscript)?;
                        action_properties
                            .push((format!("{} (Next)", prop_name), or_expr(step, stutter)));
                    } else if contains_leads_to(c) {
                        match self.lower_liveness_property(prop_name, c, &BTreeMap::new()) {
                            Ok(lp) if !lp.obligations.is_empty() => liveness_properties.push(lp),
                            _ => skipped_properties.push(format!("{} (liveness)", prop_name)),
                        }
                    } else if contains_weak_fairness(c) || contains_strong_fairness(c) {
                        skipped_properties.push(format!("{} (fairness)", prop_name));
                    } else {
                        let lowered = self.lower_value_expr(c, &BTreeMap::new(), None, false)?;
                        init_acc = Some(match init_acc {
                            Some(prev) => and_expr(prev, lowered),
                            None => lowered,
                        });
                    }
                }
                if let Some(init_expr) = init_acc {
                    init_properties.push((format!("{} (Init)", prop_name), init_expr));
                }
            } else if matches!(&prop_def.body, Expr::Always(inner) if !contains_temporal(inner)) {
                if let Expr::Always(inner) = &prop_def.body {
                    let lowered = self.lower_value_expr(inner, &BTreeMap::new(), None, false)?;
                    inv_expr = and_expr(inv_expr, lowered);
                }
            } else if contains_leads_to(&prop_def.body) {
                match self.lower_liveness_property(prop_name, &prop_def.body, &BTreeMap::new()) {
                    Ok(lp) if !lp.obligations.is_empty() => liveness_properties.push(lp),
                    _ => skipped_properties.push(prop_name.clone()),
                }
            } else {
                skipped_properties.push(prop_name.clone());
            }
        }

        // 5. Lower Weak & Strong Fairness constraints (`WF_vars`, `SF_vars`) when liveness properties exist.
        let mut weak_fairness = Vec::new();
        let mut strong_fairness = Vec::new();
        if !liveness_properties.is_empty() {
            for wf in &wf_exprs {
                self.lower_fairness_expr(
                    wf,
                    &BTreeMap::new(),
                    &mut weak_fairness,
                    &mut strong_fairness,
                )?;
            }
            for sf in &sf_exprs {
                self.lower_fairness_expr(
                    sf,
                    &BTreeMap::new(),
                    &mut weak_fairness,
                    &mut strong_fairness,
                )?;
            }
        }

        let mut state_constraint: Option<FlatExpr> = None;
        for cname in &self.config.constraints {
            let cdef = self
                .defs
                .get(cname)
                .ok_or_else(|| format!("CONSTRAINT operator '{}' not found", cname))?;
            let cexpr = self.lower_value_expr(&cdef.body, &BTreeMap::new(), None, false)?;
            state_constraint = Some(match state_constraint {
                None => cexpr,
                Some(prev) => and_expr(prev, cexpr),
            });
        }

        let mut action_constraint: Option<FlatExpr> = None;
        for acname in &self.config.action_constraints {
            let acdef = self
                .defs
                .get(acname)
                .ok_or_else(|| format!("ACTION_CONSTRAINT operator '{}' not found", acname))?;
            let acexpr = self.lower_value_expr(&acdef.body, &BTreeMap::new(), None, true)?;
            action_constraint = Some(match action_constraint {
                None => acexpr,
                Some(prev) => and_expr(prev, acexpr),
            });
        }

        let symmetry = self.build_symmetry_spec(&init_name, &next_name)?;

        Ok(FlatSystem {
            module_name: self.module.name.clone(),
            vars: self.vars,
            inputs: self.inputs,
            actions,
            invariant: inv_expr,
            init_properties,
            action_properties,
            init_constraint,
            state_constraint,
            action_constraint,
            weak_fairness,
            strong_fairness,
            liveness_properties,
            skipped_properties,
            check_deadlock: self.config.check_deadlock,
            symmetry,
        })
    }
    fn build_symmetry_spec(
        &self,
        init_name: &str,
        next_name: &str,
    ) -> Result<SymmetrySpec, String> {
        let Some(sym_name) = self.config.symmetry.as_deref() else {
            return Ok(SymmetrySpec::default());
        };
        let sym_def = self
            .defs
            .get(sym_name)
            .ok_or_else(|| format!("SYMMETRY operator '{}' not found", sym_name))?;

        let mut raw_groups: Vec<(String, Vec<String>)> = Vec::new();
        let mut visited_ops = BTreeSet::new();
        visited_ops.insert(sym_name.to_string());
        if let Err(reason) =
            self.extract_symmetry_groups(&sym_def.body, &mut raw_groups, &mut visited_ops)
        {
            return Ok(SymmetrySpec {
                disabled_reason: Some(reason),
                ..Default::default()
            });
        }

        // Keep only groups of size >= 2 (size 0/1 has trivial identity symmetry).
        let mut groups: Vec<SymmetryGroup> = Vec::new();
        let mut seen_elems: BTreeSet<String> = BTreeSet::new();
        for (gname, elems) in raw_groups {
            if elems.len() < 2 {
                continue;
            }
            for e in &elems {
                if e.parse::<i64>().is_ok() {
                    return Ok(SymmetrySpec {
                        disabled_reason: Some(format!(
                            "SYMMETRY group '{}' contains numeric element '{}' (ordered integers cannot be permuted safely)",
                            gname, e
                        )),
                        ..Default::default()
                    });
                }
                if !seen_elems.insert(e.clone()) {
                    return Ok(SymmetrySpec {
                        disabled_reason: Some(format!(
                            "SYMMETRY element '{}' appears in multiple symmetry groups",
                            e
                        )),
                        ..Default::default()
                    });
                }
            }
            groups.push(SymmetryGroup {
                name: gname,
                elements: elems,
            });
        }

        if groups.is_empty() {
            return Ok(SymmetrySpec::default());
        }

        // Compile-time soundness guard: reject SYMMETRY if Init, Next, INVARIANTS, or PROPERTIES
        // directly reference a concrete element of a symmetry group as a literal.
        let mut roots: Vec<&str> = Vec::new();
        if !init_name.is_empty() {
            roots.push(init_name);
        }
        if !next_name.is_empty() {
            roots.push(next_name);
        }
        for inv in &self.config.invariants {
            roots.push(inv.as_str());
        }
        for prop in &self.config.properties {
            roots.push(prop.as_str());
        }
        let mut checked_ops = BTreeSet::new();
        checked_ops.insert(sym_name.to_string());
        for root in roots {
            if let Some(bad_elem) =
                self.find_hardcoded_sym_elem(root, &seen_elems, &mut checked_ops)
            {
                return Ok(SymmetrySpec {
                    disabled_reason: Some(format!(
                        "SYMMETRY element '{}' is referenced directly in '{}'; disabling SYMMETRY for soundness",
                        bad_elem, root
                    )),
                    ..Default::default()
                });
            }
        }

        // Collect SymmetryVarFamily entries by walking every VarLayout tree.
        #[allow(clippy::type_complexity)]
        let mut family_map: BTreeMap<
            (Vec<String>, Vec<usize>),
            BTreeMap<Vec<usize>, usize>,
        > = BTreeMap::new();
        for (vname, layout) in &self.layouts {
            let mut non_sym_path = vec![vname.clone()];
            let mut group_axes = Vec::new();
            let mut coords = Vec::new();
            collect_layout_sym_families(
                layout,
                &groups,
                &mut non_sym_path,
                &mut group_axes,
                &mut coords,
                &mut family_map,
            );
        }

        let mut families = Vec::new();
        for ((_, group_axes), coord_map) in family_map {
            if group_axes.is_empty() {
                continue;
            }
            let total: usize = group_axes
                .iter()
                .map(|&g| groups[g].elements.len())
                .product();
            if coord_map.len() != total {
                continue;
            }
            let mut var_ids = vec![usize::MAX; total];
            for (coord, vid) in coord_map {
                let mut flat_idx = 0usize;
                for (a, &e_idx) in coord.iter().enumerate() {
                    flat_idx = flat_idx * groups[group_axes[a]].elements.len() + e_idx;
                }
                var_ids[flat_idx] = vid;
            }
            if var_ids.iter().all(|&id| id != usize::MAX) {
                families.push(SymmetryVarFamily {
                    group_axes,
                    var_ids,
                });
            }
        }

        // Compute per-FlatVar scalar value permutation metadata.
        let mut var_val_kind = Vec::with_capacity(self.vars.len());
        for v in &self.vars {
            let kind = match &v.ty {
                ScalarType::Enum(variants) => {
                    let mut variant_to_group_elem = vec![None; variants.len()];
                    let mut elem_to_variant = vec![Vec::new(); groups.len()];
                    let mut any_match = false;
                    for (g_idx, grp) in groups.iter().enumerate() {
                        let mut mapping = Vec::with_capacity(grp.elements.len());
                        let mut all_present = true;
                        for e in &grp.elements {
                            if let Some(pos) = variants.iter().position(|x| x == e) {
                                mapping.push(pos as u64);
                            } else {
                                all_present = false;
                                break;
                            }
                        }
                        if all_present {
                            any_match = true;
                            for (e_idx, &v_idx) in mapping.iter().enumerate() {
                                variant_to_group_elem[v_idx as usize] = Some((g_idx, e_idx));
                            }
                            elem_to_variant[g_idx] = mapping;
                        }
                    }
                    if any_match {
                        Some(SymmetryValKind::Enum {
                            variant_to_group_elem,
                            elem_to_variant,
                        })
                    } else {
                        None
                    }
                }
                ScalarType::BitSet(universe) => {
                    let mut found = None;
                    for (g_idx, grp) in groups.iter().enumerate() {
                        let mut elem_to_bit = Vec::with_capacity(grp.elements.len());
                        let mut all_present = true;
                        for e in &grp.elements {
                            if let Some(pos) = universe.iter().position(|x| x == e) {
                                elem_to_bit.push(pos as u32);
                            } else {
                                all_present = false;
                                break;
                            }
                        }
                        if all_present {
                            found = Some(SymmetryValKind::BitSet {
                                group: g_idx,
                                elem_to_bit,
                            });
                            break;
                        }
                    }
                    found
                }
                ScalarType::PairBitSet {
                    int_width,
                    universe,
                } => {
                    let mut found = None;
                    for (g_idx, grp) in groups.iter().enumerate() {
                        let mut elem_to_slot = Vec::with_capacity(grp.elements.len());
                        let mut all_present = true;
                        for e in &grp.elements {
                            if let Some(pos) = universe.iter().position(|x| x == e) {
                                elem_to_slot.push(pos);
                            } else {
                                all_present = false;
                                break;
                            }
                        }
                        if all_present {
                            found = Some(SymmetryValKind::PairBitSet {
                                group: g_idx,
                                int_width: *int_width,
                                elem_to_slot,
                            });
                            break;
                        }
                    }
                    found
                }
                ScalarType::Bool
                | ScalarType::UInt(_)
                | ScalarType::SInt(_)
                | ScalarType::OptInt { .. }
                | ScalarType::IntBitSet(_) => None,
            };
            var_val_kind.push(kind);
        }

        Ok(SymmetrySpec {
            groups,
            var_val_kind,
            families,
            disabled_reason: None,
        })
    }

    fn extract_symmetry_groups(
        &self,
        expr: &Expr,
        out: &mut Vec<(String, Vec<String>)>,
        visited: &mut BTreeSet<String>,
    ) -> Result<(), String> {
        match expr {
            Expr::Call { name, args } if name == "Permutations" && args.len() == 1 => {
                let gname = match &args[0] {
                    Expr::Ident(s) => s.clone(),
                    _ => "SYMMETRY".to_string(),
                };
                let elems = self.try_expand_static_set(&args[0]).ok_or_else(|| {
                    format!("Cannot expand finite set inside Permutations({})", gname)
                })?;
                out.push((gname, elems));
                Ok(())
            }
            Expr::Binary {
                op: BinOp::SetCup,
                lhs,
                rhs,
            } => {
                self.extract_symmetry_groups(lhs, out, visited)?;
                self.extract_symmetry_groups(rhs, out, visited)
            }
            Expr::BigUnion(inner) => match inner.as_ref() {
                Expr::SetEnum(items) => {
                    for item in items {
                        self.extract_symmetry_groups(item, out, visited)?;
                    }
                    Ok(())
                }
                other => Err(format!(
                    "Unsupported UNION expression inside SYMMETRY: {:?}",
                    other
                )),
            },
            Expr::Ident(op_name) => {
                if !visited.insert(op_name.clone()) {
                    return Ok(());
                }
                if let Some(def) = self.defs.get(op_name) {
                    if def.params.is_empty() {
                        return self.extract_symmetry_groups(&def.body, out, visited);
                    }
                }
                Err(format!(
                    "Unsupported SYMMETRY operator reference '{}'",
                    op_name
                ))
            }
            other => Err(format!(
                "Unsupported SYMMETRY expression (expected Permutations(S) or union of Permutations): {:?}",
                other
            )),
        }
    }

    fn find_hardcoded_sym_elem(
        &self,
        op_name: &str,
        sym_elems: &BTreeSet<String>,
        visited_ops: &mut BTreeSet<String>,
    ) -> Option<String> {
        if self.finite_sets.contains_key(op_name) || !visited_ops.insert(op_name.to_string()) {
            return None;
        }
        let def = self.defs.get(op_name)?;
        let mut bound: BTreeSet<String> = def.params.iter().cloned().collect();
        self.scan_expr_for_sym_elem(&def.body, sym_elems, &mut bound, visited_ops)
    }

    fn scan_expr_for_sym_elem(
        &self,
        expr: &Expr,
        sym_elems: &BTreeSet<String>,
        bound: &mut BTreeSet<String>,
        visited_ops: &mut BTreeSet<String>,
    ) -> Option<String> {
        match expr {
            Expr::Bool(_) | Expr::Int(_) | Expr::At | Expr::Prime(_) => None,
            Expr::Str(s) => {
                if sym_elems.contains(s) {
                    Some(s.clone())
                } else {
                    None
                }
            }
            Expr::Ident(id) => {
                if bound.contains(id) {
                    return None;
                }
                if sym_elems.contains(id) {
                    return Some(id.clone());
                }
                if !self.finite_sets.contains_key(id) && self.defs.contains_key(id) {
                    return self.find_hardcoded_sym_elem(id, sym_elems, visited_ops);
                }
                None
            }
            Expr::Tuple(xs) | Expr::Cartesian(xs) | Expr::SetEnum(xs) | Expr::Unchanged(xs) => {
                for x in xs {
                    if let Some(e) = self.scan_expr_for_sym_elem(x, sym_elems, bound, visited_ops) {
                        return Some(e);
                    }
                }
                None
            }
            Expr::Subset(x)
            | Expr::Domain(x)
            | Expr::BigUnion(x)
            | Expr::Enabled(x)
            | Expr::Always(x)
            | Expr::AlwaysEventually(x)
            | Expr::Eventually(x)
            | Expr::AlwaysAction { body: x, .. }
            | Expr::WeakFairness { action: x, .. }
            | Expr::StrongFairness { action: x, .. }
            | Expr::Unary { expr: x, .. }
            | Expr::FieldAccess { base: x, .. } => {
                self.scan_expr_for_sym_elem(x, sym_elems, bound, visited_ops)
            }
            Expr::Binary { lhs, rhs, .. }
            | Expr::Range { lo: lhs, hi: rhs }
            | Expr::FuncSet {
                domain: lhs,
                codomain: rhs,
            }
            | Expr::FuncApp {
                func: lhs,
                arg: rhs,
            } => self
                .scan_expr_for_sym_elem(lhs, sym_elems, bound, visited_ops)
                .or_else(|| self.scan_expr_for_sym_elem(rhs, sym_elems, bound, visited_ops)),
            Expr::If {
                cond,
                then_br,
                else_br,
            } => self
                .scan_expr_for_sym_elem(cond, sym_elems, bound, visited_ops)
                .or_else(|| self.scan_expr_for_sym_elem(then_br, sym_elems, bound, visited_ops))
                .or_else(|| self.scan_expr_for_sym_elem(else_br, sym_elems, bound, visited_ops)),
            Expr::Case { arms, other } => {
                for (c, v) in arms {
                    if let Some(e) = self
                        .scan_expr_for_sym_elem(c, sym_elems, bound, visited_ops)
                        .or_else(|| self.scan_expr_for_sym_elem(v, sym_elems, bound, visited_ops))
                    {
                        return Some(e);
                    }
                }
                other
                    .as_ref()
                    .and_then(|o| self.scan_expr_for_sym_elem(o, sym_elems, bound, visited_ops))
            }
            Expr::Record(fields) | Expr::RecordSet(fields) => {
                for (_, v) in fields {
                    if let Some(e) = self.scan_expr_for_sym_elem(v, sym_elems, bound, visited_ops) {
                        return Some(e);
                    }
                }
                None
            }
            Expr::Call { name, args } => {
                for a in args {
                    if let Some(e) = self.scan_expr_for_sym_elem(a, sym_elems, bound, visited_ops) {
                        return Some(e);
                    }
                }
                if !self.finite_sets.contains_key(name) && self.defs.contains_key(name) {
                    return self.find_hardcoded_sym_elem(name, sym_elems, visited_ops);
                }
                None
            }
            Expr::SetFilter { var, domain, pred } => {
                if let Some(e) = self.scan_expr_for_sym_elem(domain, sym_elems, bound, visited_ops)
                {
                    return Some(e);
                }
                let inserted = bound.insert(var.clone());
                let res = self.scan_expr_for_sym_elem(pred, sym_elems, bound, visited_ops);
                if inserted {
                    bound.remove(var);
                }
                res
            }
            Expr::Exists { var, domain, body }
            | Expr::Forall { var, domain, body }
            | Expr::FuncConstruct { var, domain, body }
            | Expr::Choose { var, domain, body } => {
                if let Some(e) = self.scan_expr_for_sym_elem(domain, sym_elems, bound, visited_ops)
                {
                    return Some(e);
                }
                let inserted = bound.insert(var.clone());
                let res = self.scan_expr_for_sym_elem(body, sym_elems, bound, visited_ops);
                if inserted {
                    bound.remove(var);
                }
                res
            }
            Expr::SetMap { body, binders } => {
                let mut inserted = Vec::new();
                for (v, dom) in binders {
                    if let Some(e) = self.scan_expr_for_sym_elem(dom, sym_elems, bound, visited_ops)
                    {
                        for iv in inserted {
                            bound.remove(&iv);
                        }
                        return Some(e);
                    }
                    if bound.insert(v.clone()) {
                        inserted.push(v.clone());
                    }
                }
                let res = self.scan_expr_for_sym_elem(body, sym_elems, bound, visited_ops);
                for iv in inserted {
                    bound.remove(&iv);
                }
                res
            }
            Expr::Let { defs, body } => {
                let mut added_names = Vec::new();
                for d in defs {
                    if bound.insert(d.name.clone()) {
                        added_names.push(d.name.clone());
                    }
                }
                for d in defs {
                    let mut p_added = Vec::new();
                    for p in &d.params {
                        if bound.insert(p.clone()) {
                            p_added.push(p.clone());
                        }
                    }
                    let res = self.scan_expr_for_sym_elem(&d.body, sym_elems, bound, visited_ops);
                    for p in p_added {
                        bound.remove(&p);
                    }
                    if res.is_some() {
                        for n in added_names {
                            bound.remove(&n);
                        }
                        return res;
                    }
                }
                let res = self.scan_expr_for_sym_elem(body, sym_elems, bound, visited_ops);
                for n in added_names {
                    bound.remove(&n);
                }
                res
            }
            Expr::FuncExcept { base, updates } => {
                if let Some(e) = self.scan_expr_for_sym_elem(base, sym_elems, bound, visited_ops) {
                    return Some(e);
                }
                for (steps, val) in updates {
                    for st in steps {
                        if let ExceptStep::Index(idx_e) = st {
                            if let Some(e) =
                                self.scan_expr_for_sym_elem(idx_e, sym_elems, bound, visited_ops)
                            {
                                return Some(e);
                            }
                        }
                    }
                    if let Some(e) = self.scan_expr_for_sym_elem(val, sym_elems, bound, visited_ops)
                    {
                        return Some(e);
                    }
                }
                None
            }
            Expr::Lambda { params, body } => {
                let mut added = Vec::new();
                for p in params {
                    if bound.insert(p.clone()) {
                        added.push(p.clone());
                    }
                }
                let res = self.scan_expr_for_sym_elem(body, sym_elems, bound, visited_ops);
                for p in added {
                    bound.remove(&p);
                }
                res
            }
        }
    }

    fn lower_liveness_property(
        &self,
        name: &str,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Result<LivenessProperty, String> {
        let mut obligations = Vec::new();
        self.collect_leads_to_obligations(expr, env, &mut obligations)?;
        Ok(LivenessProperty {
            name: name.to_string(),
            obligations,
        })
    }

    fn collect_leads_to_obligations(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        out: &mut Vec<(FlatExpr, FlatExpr)>,
    ) -> Result<(), String> {
        match expr {
            Expr::AlwaysEventually(q_expr) => {
                let q = self.lower_value_expr(q_expr, env, None, false)?;
                out.push((FlatExpr::BoolConst(true), q));
                Ok(())
            }
            Expr::Binary {
                op: BinOp::LeadsTo,
                lhs,
                rhs,
            } => {
                let p = self.lower_value_expr(lhs, env, None, false)?;
                let q = self.lower_value_expr(rhs, env, None, false)?;
                out.push((p, q));
                Ok(())
            }
            Expr::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                self.collect_leads_to_obligations(lhs, env, out)?;
                self.collect_leads_to_obligations(rhs, env, out)
            }
            Expr::Forall { var, domain, body } => {
                if let Some(elems) = self.try_expand_static_set_with_env(domain, env) {
                    for elem in elems {
                        let mut child_env = env.clone();
                        child_env.insert(var.clone(), EnvVal::ModelElem(elem));
                        self.collect_leads_to_obligations(body, &child_env, out)?;
                    }
                    return Ok(());
                }
                if let Ok(Some(entries)) =
                    self.try_resolve_record_set_view(domain, env, None, false)
                {
                    for entry in entries {
                        let mut child_env = env.clone();
                        child_env.insert(var.clone(), EnvVal::StaticRecord(entry.fields));
                        self.collect_leads_to_obligations(body, &child_env, out)?;
                    }
                    return Ok(());
                }
                Err(format!(
                    "Unsupported domain {:?} in quantified liveness property",
                    domain
                ))
            }
            other => Err(format!("Unsupported liveness formula: {:?}", other)),
        }
    }

    fn lower_fairness_expr(
        &mut self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        wf_out: &mut Vec<FairnessGroup>,
        sf_out: &mut Vec<FairnessGroup>,
    ) -> Result<(), String> {
        match expr {
            Expr::WeakFairness { action, .. } => {
                let label = format!("WF({})", short_expr_name(action));
                let seed = vec![PartialAction {
                    label: label.clone(),
                    guard: FlatExpr::BoolConst(true),
                    updates: BTreeMap::new(),
                }];
                let partials = self.lower_action_expr(action, env, seed)?;
                let actions = finalize_partials(partials);
                wf_out.push(FairnessGroup {
                    name: label,
                    actions,
                });
                Ok(())
            }
            Expr::StrongFairness { action, .. } => {
                let label = format!("SF({})", short_expr_name(action));
                let seed = vec![PartialAction {
                    label: label.clone(),
                    guard: FlatExpr::BoolConst(true),
                    updates: BTreeMap::new(),
                }];
                let partials = self.lower_action_expr(action, env, seed)?;
                let actions = finalize_partials(partials);
                sf_out.push(FairnessGroup {
                    name: label,
                    actions,
                });
                Ok(())
            }
            Expr::Forall { var, domain, body } => {
                if let Some(elems) = self.try_expand_static_set_with_env(domain, env) {
                    for elem in elems {
                        let mut child_env = env.clone();
                        child_env.insert(var.clone(), EnvVal::ModelElem(elem));
                        self.lower_fairness_expr(body, &child_env, wf_out, sf_out)?;
                    }
                    return Ok(());
                }
                if let Ok(Some(entries)) =
                    self.try_resolve_record_set_view(domain, env, None, false)
                {
                    for entry in entries {
                        let mut child_env = env.clone();
                        child_env.insert(var.clone(), EnvVal::StaticRecord(entry.fields));
                        self.lower_fairness_expr(body, &child_env, wf_out, sf_out)?;
                    }
                    return Ok(());
                }
                Err(format!(
                    "Unsupported domain {:?} in quantified fairness",
                    domain
                ))
            }
            _ => Ok(()),
        }
    }

    // ==================== INIT LOWERING (RECURSIVE LAYOUTS) ====================

    fn process_init_conjunct(
        &mut self,
        expr: &'a Expr,
        deferred_filters: &mut Vec<&'a Expr>,
    ) -> Result<(), String> {
        if let Expr::Binary {
            op: BinOp::And,
            lhs,
            rhs,
        } = expr
        {
            self.process_init_conjunct(lhs, deferred_filters)?;
            return self.process_init_conjunct(rhs, deferred_filters);
        }
        if matches!(expr, Expr::Binary { op: BinOp::Or, .. }) {
            let mut disjuncts = Vec::new();
            let mut stack = vec![expr];
            while let Some(cur) = stack.pop() {
                if let Expr::Binary {
                    op: BinOp::Or,
                    lhs,
                    rhs,
                } = cur
                {
                    stack.push(rhs);
                    stack.push(lhs);
                } else {
                    disjuncts.push(cur);
                }
            }
            let mut live_branches: Vec<Vec<&Expr>> = Vec::new();
            for d in disjuncts {
                let mut conjs = Vec::new();
                flatten_conjuncts(d, &mut conjs);
                let mut dead = false;
                let mut remaining = Vec::new();
                for c in conjs {
                    if let Ok(FlatExpr::BoolConst(b)) =
                        self.lower_value_expr(c, &BTreeMap::new(), None, false)
                    {
                        if !b {
                            dead = true;
                            break;
                        }
                        continue;
                    }
                    remaining.push(c);
                }
                if !dead {
                    live_branches.push(remaining);
                }
            }
            if live_branches.len() == 1 {
                for c in &live_branches[0] {
                    self.process_init_conjunct(c, deferred_filters)?;
                }
                return Ok(());
            }
        }
        if let Expr::Ident(op_name) = expr {
            if let Some(def) = self.defs.get(op_name).copied() {
                if def.params.is_empty() {
                    let mut parts = Vec::new();
                    flatten_conjuncts(&def.body, &mut parts);
                    for p in parts {
                        self.process_init_conjunct(p, deferred_filters)?;
                    }
                    return Ok(());
                }
            }
        }
        if let Expr::Binary {
            op: BinOp::In,
            lhs,
            rhs,
        } = expr
        {
            if let Expr::Ident(v) = lhs.as_ref() {
                if self.module.variables.contains(v) && !self.layouts.contains_key(v) {
                    return self.process_init_membership(v.clone(), rhs);
                }
            }
            deferred_filters.push(expr);
            return Ok(());
        }
        if let Expr::Binary {
            op: BinOp::Eq,
            lhs,
            rhs,
        } = expr
        {
            if let Expr::Ident(v) = lhs.as_ref() {
                if self.module.variables.contains(v) && !self.layouts.contains_key(v) {
                    let layout = self.allocate_layout(v, v, v, rhs, &BTreeMap::new())?;
                    self.layouts.insert(v.clone(), layout);
                    return Ok(());
                }
            }
            deferred_filters.push(expr);
            return Ok(());
        }

        // Extra boolean filter conjunct in Init (e.g. `Forall`, `Cardinality(Corr) = N - F`, `in.ack = in.rdy`).
        deferred_filters.push(expr);
        Ok(())
    }

    fn allocate_layout(
        &mut self,
        var_key: &str,
        display_prefix: &str,
        btor_prefix: &str,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Result<VarLayout, String> {
        let resolved = match expr {
            Expr::Ident(name) => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(expr),
            _ => expr,
        };

        match resolved {
            Expr::Case { arms, other } => {
                for (cond, val) in arms {
                    if let Ok(FlatExpr::BoolConst(true)) =
                        self.lower_value_expr(cond, env, None, false)
                    {
                        return self.allocate_layout(
                            var_key,
                            display_prefix,
                            btor_prefix,
                            val,
                            env,
                        );
                    }
                }
                if let Some(oth) = other {
                    return self.allocate_layout(var_key, display_prefix, btor_prefix, oth, env);
                }
                Err(format!(
                    "No matching CASE arm in Init for '{}'",
                    display_prefix
                ))
            }
            Expr::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = self.lower_value_expr(cond, env, None, false)?;
                let chosen = match c {
                    FlatExpr::BoolConst(true) => then_br.as_ref(),
                    FlatExpr::BoolConst(false) => else_br.as_ref(),
                    _ => {
                        return Err(format!(
                            "Non-constant IF condition in Init for '{}'",
                            display_prefix
                        ))
                    }
                };
                // Propagate universe from both branches when one branch is `{}` and the other is a finite set.
                let other_br = if std::ptr::eq(chosen, then_br.as_ref()) {
                    else_br.as_ref()
                } else {
                    then_br.as_ref()
                };
                if matches!(chosen, Expr::SetEnum(v) if v.is_empty()) {
                    if let Some(univ) = self.try_expand_static_set_with_env(other_br, env) {
                        let ty = ScalarType::BitSet(univ);
                        let width = ty.bit_width();
                        let id = self.vars.len();
                        self.vars.push(FlatVar {
                            id,
                            display_name: display_prefix.to_string(),
                            btor_symbol: btor_prefix.to_string(),
                            ty,
                            init: FlatExpr::BitVecConst { value: 0, width },
                            init_choices: Vec::new(),
                        });
                        return Ok(VarLayout::Scalar(id));
                    }
                }
                self.allocate_layout(var_key, display_prefix, btor_prefix, chosen, env)
            }
            Expr::FuncConstruct { var, domain, body } => {
                let elems = self
                    .try_expand_static_set_with_env(domain, env)
                    .ok_or_else(|| {
                        format!(
                            "Unsupported function domain {:?} in Init for '{}'",
                            domain, display_prefix
                        )
                    })?;
                let mut slots = BTreeMap::new();
                for elem in &elems {
                    let disp = format!("{}[{}]", display_prefix, elem);
                    let btor = format!("{}__{}", btor_prefix, sanitize_btor(elem));
                    let mut child_env = env.clone();
                    child_env.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
                    let sub = self.allocate_layout(var_key, &disp, &btor, body, &child_env)?;
                    slots.insert(elem.clone(), sub);
                }
                Ok(VarLayout::Map {
                    domain: elems,
                    slots,
                })
            }
            Expr::Record(fields) => {
                let mut field_slots = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let disp = format!("{}.{}", display_prefix, fname);
                    let btor = format!("{}__{}", btor_prefix, fname);
                    let sub = self.allocate_layout(fname, &disp, &btor, fexpr, env)?;
                    field_slots.insert(fname.clone(), sub);
                }
                Ok(VarLayout::Record(field_slots))
            }
            Expr::Tuple(elems) if !elems.is_empty() => {
                let mut field_slots = BTreeMap::new();
                for (idx, e) in elems.iter().enumerate() {
                    let fname = (idx + 1).to_string();
                    let disp = format!("{}[{}]", display_prefix, fname);
                    let btor = format!("{}__{}", btor_prefix, fname);
                    let sub = self.allocate_layout(&fname, &disp, &btor, e, env)?;
                    field_slots.insert(fname, sub);
                }
                Ok(VarLayout::Record(field_slots))
            }
            Expr::Tuple(elems) if elems.is_empty() => {
                // Bounded sequence initialized to `<<>>`: infer max_len and element shape from module.
                let max_len = self.infer_seq_max_len(var_key);
                let elem_template = self.find_seq_append_template(var_key);
                let len_id = self.vars.len();
                let zero = FlatExpr::BitVecConst {
                    value: 0,
                    width: self.opts.int_width,
                };
                self.vars.push(FlatVar {
                    id: len_id,
                    display_name: format!("Len({})", display_prefix),
                    btor_symbol: format!("{}__len", btor_prefix),
                    ty: ScalarType::UInt(self.opts.int_width),
                    init: zero.clone(),
                    init_choices: vec![zero],
                });
                let mut seq_elems = Vec::with_capacity(max_len);
                for idx in 1..=max_len {
                    let disp = format!("{}[{}]", display_prefix, idx);
                    let btor = format!("{}__{}", btor_prefix, idx);
                    let sub = if let Some(ref tmpl) = elem_template {
                        self.allocate_seq_elem_layout(&disp, &btor, tmpl)?
                    } else {
                        let id = self.vars.len();
                        let z = FlatExpr::BitVecConst {
                            value: 0,
                            width: self.opts.int_width,
                        };
                        self.vars.push(FlatVar {
                            id,
                            display_name: disp,
                            btor_symbol: btor,
                            ty: ScalarType::UInt(self.opts.int_width),
                            init: z.clone(),
                            init_choices: vec![z],
                        });
                        VarLayout::Scalar(id)
                    };
                    seq_elems.push(sub);
                }
                Ok(VarLayout::Seq {
                    len_var: len_id,
                    max_len,
                    elems: seq_elems,
                })
            }
            Expr::SetEnum(elems) if elems.is_empty() => {
                if let Some(schemas) = self.try_infer_tagged_record_set(var_key) {
                    return Ok(self.allocate_tagged_record_set(
                        display_prefix,
                        btor_prefix,
                        schemas,
                    ));
                }
                let (ty, init_val) = self.infer_scalar_init(var_key, resolved, env)?;
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty,
                    init: init_val.clone(),
                    init_choices: vec![init_val],
                });
                Ok(VarLayout::Scalar(id))
            }
            other => {
                let (ty, init_val) = self.infer_scalar_init(var_key, other, env)?;
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty,
                    init: init_val.clone(),
                    init_choices: vec![init_val],
                });
                Ok(VarLayout::Scalar(id))
            }
        }
    }

    fn allocate_seq_elem_layout(
        &mut self,
        display_prefix: &str,
        btor_prefix: &str,
        tmpl: &Expr,
    ) -> Result<VarLayout, String> {
        let resolved = match tmpl {
            Expr::Ident(name) => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(tmpl),
            _ => tmpl,
        };
        match resolved {
            Expr::Record(fields) => {
                let mut map = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let disp = format!("{}.{}", display_prefix, fname);
                    let btor = format!("{}__{}", btor_prefix, fname);
                    let sub = self.allocate_seq_elem_layout(&disp, &btor, fexpr)?;
                    map.insert(fname.clone(), sub);
                }
                Ok(VarLayout::Record(map))
            }
            Expr::Tuple(elems) if !elems.is_empty() => {
                let mut map = BTreeMap::new();
                for (idx, e) in elems.iter().enumerate() {
                    let fname = (idx + 1).to_string();
                    let disp = format!("{}[{}]", display_prefix, fname);
                    let btor = format!("{}__{}", btor_prefix, fname);
                    let sub = self.allocate_seq_elem_layout(&disp, &btor, e)?;
                    map.insert(fname, sub);
                }
                Ok(VarLayout::Record(map))
            }
            Expr::Bool(_) => {
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty: ScalarType::Bool,
                    init: FlatExpr::BoolConst(false),
                    init_choices: vec![FlatExpr::BoolConst(false)],
                });
                Ok(VarLayout::Scalar(id))
            }
            Expr::Str(_) => {
                let id = self.vars.len();
                let w = self.enum_ty.bit_width();
                let z = FlatExpr::BitVecConst { value: 0, width: w };
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty: self.enum_ty.clone(),
                    init: z.clone(),
                    init_choices: vec![z],
                });
                Ok(VarLayout::Scalar(id))
            }
            _ => {
                // Infer scalar element type from referenced state variable / set expression / inferred type
                // (e.g. `Append(q, in.val)` -> Enum, `Append(snapshots, <<holds, Announcers>>)` -> BitSet).
                let empty_env = BTreeMap::new();
                let ty = if let Some(VarLayout::Scalar(src_id)) =
                    self.resolve_static_layout(resolved, &empty_env)
                {
                    self.vars[src_id].ty.clone()
                } else if let Some(set_ty) = self.infer_set_expr_type(resolved, &empty_env) {
                    set_ty
                } else if let Some(inferred) = extract_set_var_name(resolved)
                    .and_then(|k| self.inferred_set_types.get(&k).cloned())
                {
                    inferred
                } else {
                    ScalarType::UInt(self.opts.int_width)
                };
                let z = match &ty {
                    ScalarType::Bool => FlatExpr::BoolConst(false),
                    _ => FlatExpr::BitVecConst {
                        value: 0,
                        width: ty.bit_width(),
                    },
                };
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty,
                    init: z.clone(),
                    init_choices: vec![z],
                });
                Ok(VarLayout::Scalar(id))
            }
        }
    }

    fn infer_seq_max_len(&self, seq_var: &str) -> usize {
        let mut found: Option<usize> = None;
        for d in &self.module.defs {
            scan_seq_bound(&d.body, seq_var, &self.constants, &mut found);
        }
        found.unwrap_or(4).max(1)
    }

    fn find_seq_append_template(&self, seq_var: &str) -> Option<Expr> {
        for d in &self.module.defs {
            if let Some(e) = find_append_elem(&d.body, seq_var) {
                return Some(e);
            }
        }
        None
    }

    fn process_init_membership(&mut self, var_name: String, rhs: &Expr) -> Result<(), String> {
        let layout = self.allocate_init_membership_layout(&var_name, &var_name, &var_name, rhs)?;
        self.layouts.insert(var_name, layout);
        Ok(())
    }

    fn allocate_init_membership_layout(
        &mut self,
        var_key: &str,
        display_prefix: &str,
        btor_prefix: &str,
        rhs: &Expr,
    ) -> Result<VarLayout, String> {
        let resolved = match rhs {
            Expr::Ident(name) if name != "BOOLEAN" => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(rhs),
            _ => rhs,
        };
        match resolved {
            Expr::Ident(name) if name == "BOOLEAN" => {
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty: ScalarType::Bool,
                    init: FlatExpr::BoolConst(false),
                    init_choices: vec![FlatExpr::BoolConst(false), FlatExpr::BoolConst(true)],
                });
                Ok(VarLayout::Scalar(id))
            }
            Expr::RecordSet(fields) => {
                let mut map = BTreeMap::new();
                for (fname, fset) in fields {
                    let disp = format!("{}.{}", display_prefix, fname);
                    let btor = format!("{}__{}", btor_prefix, sanitize_btor(fname));
                    let sub = self.allocate_init_membership_layout(fname, &disp, &btor, fset)?;
                    map.insert(fname.clone(), sub);
                }
                Ok(VarLayout::Record(map))
            }
            Expr::FuncSet { domain, codomain } => {
                let elems = if let Expr::Ident(c) = domain.as_ref() {
                    if let Ok(fs) = self.get_finite_set(c) {
                        fs.to_vec()
                    } else if let Some(v) = self.try_expand_static_set(domain) {
                        v
                    } else {
                        return Err(format!("Unsupported FuncSet domain {:?} in Init", domain));
                    }
                } else if let Some(v) = self.try_expand_static_set(domain) {
                    v
                } else {
                    return Err(format!("Unsupported FuncSet domain {:?} in Init", domain));
                };
                let mut slots = BTreeMap::new();
                for elem in &elems {
                    let disp = format!("{}[{}]", display_prefix, elem);
                    let btor = format!("{}__{}", btor_prefix, sanitize_btor(elem));
                    let sub =
                        self.allocate_init_membership_layout(var_key, &disp, &btor, codomain)?;
                    slots.insert(elem.clone(), sub);
                }
                Ok(VarLayout::Map {
                    domain: elems,
                    slots,
                })
            }
            Expr::Subset(inner) => {
                let univ = self
                    .try_expand_static_set(inner)
                    .ok_or_else(|| format!("Unsupported SUBSET domain {:?} in Init", inner))?;
                if univ.len() > 10 {
                    return Err(format!(
                        "Init SUBSET domain '{}' has {} elements (too many initial states)",
                        display_prefix,
                        univ.len()
                    ));
                }
                let ty = ScalarType::BitSet(univ.clone());
                let w = ty.bit_width();
                let count = 1u64 << univ.len();
                let choices: Vec<FlatExpr> = (0..count)
                    .map(|m| FlatExpr::BitVecConst { value: m, width: w })
                    .collect();
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty,
                    init: choices[0].clone(),
                    init_choices: choices,
                });
                Ok(VarLayout::Scalar(id))
            }
            other => {
                let (ty, choices) = self.resolve_init_value_set(var_key, other)?;
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: display_prefix.to_string(),
                    btor_symbol: btor_prefix.to_string(),
                    ty,
                    init: choices[0].clone(),
                    init_choices: choices,
                });
                Ok(VarLayout::Scalar(id))
            }
        }
    }

    fn resolve_init_value_set(
        &self,
        var_key: &str,
        expr: &Expr,
    ) -> Result<(ScalarType, Vec<FlatExpr>), String> {
        let resolved = match expr {
            Expr::Ident(name) if name != "BOOLEAN" => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(expr),
            _ => expr,
        };
        match resolved {
            Expr::Ident(name) if name == "BOOLEAN" => Ok((
                ScalarType::Bool,
                vec![FlatExpr::BoolConst(false), FlatExpr::BoolConst(true)],
            )),
            Expr::SetEnum(elems) if !elems.is_empty() => {
                let empty_env = BTreeMap::new();
                let (ty, _) = self.infer_scalar_init(var_key, &elems[0], &empty_env)?;
                let mut choices = Vec::with_capacity(elems.len());
                for e in elems {
                    let (_, val) = self.infer_scalar_init(var_key, e, &empty_env)?;
                    choices.push(val);
                }
                Ok((ty, choices))
            }
            Expr::Range { lo, hi } => {
                let l = eval_const_u64(lo, &self.constants)
                    .ok_or_else(|| format!("Unsupported Init range lo: {:?}", lo))?;
                let h = eval_const_u64(hi, &self.constants)
                    .ok_or_else(|| format!("Unsupported Init range hi: {:?}", hi))?;
                let w = self.opts.int_width;
                let choices: Vec<FlatExpr> = (l..=h)
                    .map(|v| FlatExpr::BitVecConst { value: v, width: w })
                    .collect();
                if let Some(ScalarType::OptInt { sentinels, .. }) =
                    self.inferred_set_types.get(var_key)
                {
                    return Ok((
                        ScalarType::OptInt {
                            width: w,
                            sentinels: sentinels.clone(),
                        },
                        choices,
                    ));
                }
                Ok((ScalarType::UInt(w), choices))
            }
            other => {
                if let Some(elems) = self.try_expand_static_set(other) {
                    if !elems.is_empty() {
                        if elems.iter().all(|e| e.parse::<i64>().is_ok()) {
                            let w = self.opts.int_width;
                            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                            let any_neg = elems.iter().any(|e| e.parse::<i64>().unwrap() < 0);
                            let choices: Vec<FlatExpr> = elems
                                .iter()
                                .map(|e| {
                                    let v = e.parse::<i64>().unwrap();
                                    FlatExpr::BitVecConst {
                                        value: (v as u64) & mask,
                                        width: w,
                                    }
                                })
                                .collect();
                            let ty = if any_neg {
                                ScalarType::SInt(w)
                            } else if let Some(ScalarType::OptInt { sentinels, .. }) =
                                self.inferred_set_types.get(var_key)
                            {
                                ScalarType::OptInt {
                                    width: w,
                                    sentinels: sentinels.clone(),
                                }
                            } else {
                                ScalarType::UInt(w)
                            };
                            return Ok((ty, choices));
                        }
                        // OptInt: non-negative integers plus 1+ non-numeric sentinels (e.g. (0..3) \cup {None} or Floor \cup Elevator).
                        let non_nums: Vec<String> = elems
                            .iter()
                            .filter(|e| e.parse::<u64>().is_err())
                            .cloned()
                            .collect();
                        let has_nums = elems.len() > non_nums.len();
                        if !non_nums.is_empty() && has_nums {
                            let w = self.opts.int_width;
                            let choices: Vec<FlatExpr> = elems
                                .iter()
                                .map(|e| {
                                    let v = if let Ok(n) = e.parse::<u64>() {
                                        n
                                    } else {
                                        let idx = non_nums.iter().position(|s| s == e).unwrap_or(0);
                                        ScalarType::opt_int_code(w, idx)
                                    };
                                    FlatExpr::BitVecConst { value: v, width: w }
                                })
                                .collect();
                            return Ok((
                                ScalarType::OptInt {
                                    width: w,
                                    sentinels: non_nums,
                                },
                                choices,
                            ));
                        }
                        let w = self.enum_ty.bit_width();
                        let mut choices = Vec::with_capacity(elems.len());
                        let mut all_ok = true;
                        for e in &elems {
                            if let Some(idx) = self.enum_ty.enum_index(e) {
                                choices.push(FlatExpr::BitVecConst {
                                    value: idx,
                                    width: w,
                                });
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok {
                            return Ok((self.enum_ty.clone(), choices));
                        }
                    }
                }
                Err(format!("Unsupported Init value set: {:?}", other))
            }
        }
    }

    fn infer_scalar_init(
        &self,
        var_key: &str,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Result<(ScalarType, FlatExpr), String> {
        if let Expr::Ident(name) = expr {
            if let Some(EnvVal::ModelElem(elem)) = env.get(name) {
                if let Ok(v) = elem.parse::<u64>() {
                    if self.enum_ty.enum_index(elem).is_none() {
                        return Ok((
                            ScalarType::UInt(self.opts.int_width),
                            FlatExpr::BitVecConst {
                                value: v,
                                width: self.opts.int_width,
                            },
                        ));
                    }
                }
                if let Some(idx) = self.enum_ty.enum_index(elem) {
                    let width = self.enum_ty.bit_width();
                    return Ok((
                        self.enum_ty.clone(),
                        FlatExpr::BitVecConst { value: idx, width },
                    ));
                }
                if let Ok(v) = elem.parse::<u64>() {
                    return Ok((
                        ScalarType::UInt(self.opts.int_width),
                        FlatExpr::BitVecConst {
                            value: v,
                            width: self.opts.int_width,
                        },
                    ));
                }
            }
        }
        match expr {
            Expr::Bool(b) => Ok((ScalarType::Bool, FlatExpr::BoolConst(*b))),
            Expr::Int(v) => {
                let ty = if let Some(ScalarType::OptInt { sentinels, .. }) =
                    self.inferred_set_types.get(var_key)
                {
                    ScalarType::OptInt {
                        width: self.opts.int_width,
                        sentinels: sentinels.clone(),
                    }
                } else {
                    ScalarType::UInt(self.opts.int_width)
                };
                Ok((
                    ty,
                    FlatExpr::BitVecConst {
                        value: *v,
                        width: self.opts.int_width,
                    },
                ))
            }
            Expr::Unary {
                op: UnOp::Neg,
                expr: inner,
            } => {
                let v = eval_const_u64(inner, &self.constants)
                    .ok_or_else(|| format!("Unsupported negative initial value: {:?}", expr))?;
                let w = self.opts.int_width;
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                Ok((
                    ScalarType::SInt(w),
                    FlatExpr::BitVecConst {
                        value: 0u64.wrapping_sub(v) & mask,
                        width: w,
                    },
                ))
            }
            Expr::Ident(name) if matches!(self.constants.get(name), Some(ConstValue::Int(_))) => {
                let ConstValue::Int(v) = self.constants.get(name).unwrap() else {
                    unreachable!()
                };
                let ty = if let Some(ScalarType::OptInt { sentinels, .. }) =
                    self.inferred_set_types.get(var_key)
                {
                    ScalarType::OptInt {
                        width: self.opts.int_width,
                        sentinels: sentinels.clone(),
                    }
                } else {
                    ScalarType::UInt(self.opts.int_width)
                };
                Ok((
                    ty,
                    FlatExpr::BitVecConst {
                        value: *v,
                        width: self.opts.int_width,
                    },
                ))
            }
            Expr::Ident(name)
                if matches!(self.constants.get(name), Some(ConstValue::SignedInt(_))) =>
            {
                let ConstValue::SignedInt(v) = self.constants.get(name).unwrap() else {
                    unreachable!()
                };
                let w = self.opts.int_width;
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                Ok((
                    ScalarType::SInt(w),
                    FlatExpr::BitVecConst {
                        value: (*v as u64) & mask,
                        width: w,
                    },
                ))
            }
            Expr::Ident(name) if matches!(self.constants.get(name), Some(ConstValue::Bool(_))) => {
                let ConstValue::Bool(b) = self.constants.get(name).unwrap() else {
                    unreachable!()
                };
                Ok((ScalarType::Bool, FlatExpr::BoolConst(*b)))
            }
            Expr::Ident(name)
                if matches!(self.constants.get(name), Some(ConstValue::ModelValue(_))) =>
            {
                let ConstValue::ModelValue(s) = self.constants.get(name).unwrap() else {
                    unreachable!()
                };
                if let Some(ScalarType::OptInt { sentinels, .. }) =
                    self.inferred_set_types.get(var_key)
                {
                    let w = self.opts.int_width;
                    let mut sents = sentinels.clone();
                    let idx = if let Some(i) = sents.iter().position(|x| x == s) {
                        i
                    } else {
                        sents.push(s.clone());
                        sents.len() - 1
                    };
                    let code = ScalarType::opt_int_code(w, idx);
                    return Ok((
                        ScalarType::OptInt {
                            width: w,
                            sentinels: sents,
                        },
                        FlatExpr::BitVecConst {
                            value: code,
                            width: w,
                        },
                    ));
                }
                let idx = self
                    .enum_ty
                    .enum_index(s)
                    .ok_or_else(|| format!("ModelValue '{}' not interned", s))?;
                let width = self.enum_ty.bit_width();
                Ok((
                    self.enum_ty.clone(),
                    FlatExpr::BitVecConst { value: idx, width },
                ))
            }
            Expr::Str(s) => {
                if let Some(ScalarType::OptInt { sentinels, .. }) =
                    self.inferred_set_types.get(var_key)
                {
                    let w = self.opts.int_width;
                    let mut sents = sentinels.clone();
                    let idx = if let Some(i) = sents.iter().position(|x| x == s) {
                        i
                    } else {
                        sents.push(s.clone());
                        sents.len() - 1
                    };
                    let code = ScalarType::opt_int_code(w, idx);
                    return Ok((
                        ScalarType::OptInt {
                            width: w,
                            sentinels: sents,
                        },
                        FlatExpr::BitVecConst {
                            value: code,
                            width: w,
                        },
                    ));
                }
                let idx = self
                    .enum_ty
                    .enum_index(s)
                    .ok_or_else(|| format!("String '{}' not interned", s))?;
                let width = self.enum_ty.bit_width();
                Ok((
                    self.enum_ty.clone(),
                    FlatExpr::BitVecConst { value: idx, width },
                ))
            }
            Expr::SetEnum(elems) if elems.is_empty() => {
                if let Some(ty) = self.inferred_set_types.get(var_key) {
                    let width = ty.bit_width();
                    return Ok((ty.clone(), FlatExpr::BitVecConst { value: 0, width }));
                }
                let univ = if self.default_universe.is_empty() {
                    vec!["1".to_string()]
                } else {
                    self.default_universe.clone()
                };
                let ty = ScalarType::BitSet(univ);
                let width = ty.bit_width();
                Ok((ty, FlatExpr::BitVecConst { value: 0, width }))
            }
            other => {
                if let Some(elems) = self.try_expand_static_set_with_env(other, env) {
                    if elems.len() <= 64 {
                        if let Some(ScalarType::BitSet(univ)) = self.inferred_set_types.get(var_key)
                        {
                            if elems.iter().all(|e| univ.contains(e)) {
                                let ty = ScalarType::BitSet(univ.clone());
                                let width = ty.bit_width();
                                let mut mask = 0u64;
                                for e in &elems {
                                    if let Some(idx) = univ.iter().position(|u| u == e) {
                                        mask |= 1u64 << idx;
                                    }
                                }
                                return Ok((ty, FlatExpr::BitVecConst { value: mask, width }));
                            }
                        }
                        if !elems.is_empty() {
                            let ty = ScalarType::BitSet(elems.clone());
                            let width = ty.bit_width();
                            let full_mask = if elems.len() >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << elems.len()) - 1
                            };
                            return Ok((
                                ty,
                                FlatExpr::BitVecConst {
                                    value: full_mask,
                                    width,
                                },
                            ));
                        }
                    }
                }
                if let Ok(fe) = self.lower_value_expr(other, env, None, false) {
                    let ty = match &fe {
                        FlatExpr::Var(other_id) => self.vars[*other_id].ty.clone(),
                        FlatExpr::BoolConst(_) | FlatExpr::Not(_) => ScalarType::Bool,
                        FlatExpr::Binary { op, width, .. }
                            if *width == 1
                                && matches!(
                                    op,
                                    FlatBinOp::And
                                        | FlatBinOp::Or
                                        | FlatBinOp::Implies
                                        | FlatBinOp::Eq
                                        | FlatBinOp::Neq
                                        | FlatBinOp::Ult
                                        | FlatBinOp::Ulte
                                        | FlatBinOp::Ugt
                                        | FlatBinOp::Ugte
                                        | FlatBinOp::Slt(_)
                                        | FlatBinOp::Slte(_)
                                        | FlatBinOp::Sgt(_)
                                        | FlatBinOp::Sgte(_)
                                ) =>
                        {
                            ScalarType::Bool
                        }
                        _ => ScalarType::UInt(fe.width(&self.vars, &self.inputs)),
                    };
                    return Ok((ty, fe));
                }
                Err(format!("Unsupported initial value: {:?}", other))
            }
        }
    }

    fn env_val_to_flat_expr(
        &self,
        val: &EnvVal,
        set_hint: Option<&ScalarType>,
    ) -> Result<FlatExpr, String> {
        match val {
            EnvVal::BoolVal(b) => Ok(FlatExpr::BoolConst(*b)),
            EnvVal::IntVal(n) => Ok(FlatExpr::BitVecConst {
                value: *n,
                width: self.opts.int_width,
            }),
            EnvVal::SignedIntVal(n) => {
                let w = self.opts.int_width;
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                Ok(FlatExpr::BitVecConst {
                    value: (*n as u64) & mask,
                    width: w,
                })
            }
            EnvVal::StrVal(s) | EnvVal::ModelElem(s) => {
                if let Some(code) = set_hint.and_then(|t| t.opt_int_sentinel_code(s)) {
                    return Ok(FlatExpr::BitVecConst {
                        value: code,
                        width: set_hint.unwrap().bit_width(),
                    });
                }
                if let Ok(n) = s.parse::<i64>() {
                    let w = self.opts.int_width;
                    let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                    Ok(FlatExpr::BitVecConst {
                        value: (n as u64) & mask,
                        width: w,
                    })
                } else if let Some(idx) = self.enum_ty.enum_index(s) {
                    Ok(FlatExpr::BitVecConst {
                        value: idx,
                        width: self.enum_ty.bit_width(),
                    })
                } else {
                    Err(format!(
                        "Element '{}' cannot be encoded as integer or enum",
                        s
                    ))
                }
            }
            EnvVal::BitSetMask { mask, universe } => Ok(FlatExpr::BitVecConst {
                value: *mask,
                width: (universe.len() as u32).max(1),
            }),
            EnvVal::FlatVal { expr, .. } => Ok(expr.clone()),
            other => Err(format!("Cannot convert EnvVal {:?} to scalar expr", other)),
        }
    }

    fn infer_opt_int_expr_type(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<ScalarType> {
        if let Some(VarLayout::Scalar(id)) = self.resolve_static_layout(expr, env) {
            if matches!(self.vars[id].ty, ScalarType::OptInt { .. }) {
                return Some(self.vars[id].ty.clone());
            }
        }
        None
    }

    fn expr_is_signed(&self, ast: &Expr, flat: &FlatExpr, env: &BTreeMap<String, EnvVal>) -> bool {
        if self.flat_expr_is_signed(flat) {
            return true;
        }
        match ast {
            Expr::Unary { op: UnOp::Neg, .. } => true,
            Expr::Ident(name) => match env.get(name) {
                Some(EnvVal::SignedIntVal(_)) => true,
                Some(EnvVal::ModelElem(e)) => e.starts_with('-'),
                Some(EnvVal::LocalOp(d)) if d.params.is_empty() => {
                    self.expr_is_signed(&d.body, flat, env)
                }
                Some(EnvVal::Expr(e)) => self.expr_is_signed(e, flat, env),
                Some(EnvVal::ClosureExpr(e, cenv)) => self.expr_is_signed(e, flat, cenv),
                _ => false,
            },
            Expr::FieldAccess { base, field } => {
                if let Expr::Ident(id) = base.as_ref() {
                    if let Some(EnvVal::StaticRecord(fields)) = env.get(id) {
                        return matches!(fields.get(field), Some(EnvVal::SignedIntVal(_)));
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn flat_expr_is_signed(&self, flat: &FlatExpr) -> bool {
        match flat {
            FlatExpr::Var(id) | FlatExpr::NextVar(id) => {
                matches!(self.vars[*id].ty, ScalarType::SInt(_))
            }
            FlatExpr::Ite {
                then_br, else_br, ..
            } => self.flat_expr_is_signed(then_br) || self.flat_expr_is_signed(else_br),
            FlatExpr::Binary { lhs, rhs, .. } => {
                self.flat_expr_is_signed(lhs) || self.flat_expr_is_signed(rhs)
            }
            _ => false,
        }
    }

    #[allow(clippy::type_complexity)]
    fn try_expand_static_bitset_family(
        &self,
        domain: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Result<Option<(Vec<String>, Vec<u64>)>, String> {
        if let Expr::Ident(name) = domain {
            if let Some(ConstValue::SetOfSets(sets)) = self.constants.get(name) {
                let mut all_elems = BTreeSet::new();
                for sub in sets {
                    for e in sub {
                        all_elems.insert(e.clone());
                    }
                }
                let univ = self
                    .finite_sets
                    .values()
                    .find(|u| all_elems.iter().all(|e| u.contains(e)))
                    .cloned()
                    .unwrap_or_else(|| all_elems.into_iter().collect());
                if univ.len() <= 64 {
                    let mut masks = Vec::with_capacity(sets.len());
                    for sub in sets {
                        let mut m = 0u64;
                        for e in sub {
                            if let Some(pos) = univ.iter().position(|u| u == e) {
                                m |= 1u64 << pos;
                            }
                        }
                        masks.push(m);
                    }
                    return Ok(Some((univ, masks)));
                }
            }
        }
        let resolved = match domain {
            Expr::Ident(name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(name) {
                    if d.params.is_empty() {
                        &d.body
                    } else {
                        domain
                    }
                } else if let Some(d) = self.defs.get(name) {
                    if d.params.is_empty() {
                        &d.body
                    } else {
                        domain
                    }
                } else {
                    domain
                }
            }
            _ => domain,
        };

        let Expr::SetFilter {
            var,
            domain: sub_dom,
            pred,
        } = resolved
        else {
            return Ok(None);
        };

        let (inner, non_empty_only) = match sub_dom.as_ref() {
            Expr::Subset(inner) => (inner.as_ref(), false),
            Expr::Binary {
                op: BinOp::SetMinus,
                lhs,
                rhs,
            } if matches!(lhs.as_ref(), Expr::Subset(_)) => {
                let excl_empty = matches!(
                    rhs.as_ref(),
                    Expr::SetEnum(v) if v.len() == 1 && matches!(&v[0], Expr::SetEnum(e) if e.is_empty())
                );
                if let Expr::Subset(inner) = lhs.as_ref() {
                    (inner.as_ref(), excl_empty)
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };

        let Some(univ) = self.try_expand_static_set_with_env(inner, env) else {
            return Ok(None);
        };
        if univ.len() > 10 {
            return Err(format!(
                "Static SetFilter over SUBSET of size {} is too large to expand",
                univ.len()
            ));
        }

        let start = if non_empty_only { 1u64 } else { 0u64 };
        let limit = 1u64 << univ.len();
        let mut masks = Vec::new();
        for mask in start..limit {
            let mut child_env = env.clone();
            child_env.insert(
                var.clone(),
                EnvVal::BitSetMask {
                    mask,
                    universe: univ.clone(),
                },
            );
            let p = self.lower_value_expr(pred, &child_env, None, false)?;
            match p {
                FlatExpr::BoolConst(true) => masks.push(mask),
                FlatExpr::BoolConst(false) => {}
                _ => {
                    return Ok(None);
                }
            }
        }
        Ok(Some((univ, masks)))
    }

    #[allow(clippy::type_complexity)]
    fn try_infer_tagged_record_set(
        &self,
        var_name: &str,
    ) -> Option<Vec<(Option<String>, String, Vec<(String, FieldDomain)>)>> {
        let mut msg_set_exprs: Vec<&Expr> = Vec::new();
        for d in &self.module.defs {
            collect_subset_rhs_for_var(&d.body, var_name, &mut msg_set_exprs);
        }

        let mut raw_record_sets: Vec<&[(String, Expr)]> = Vec::new();
        let mut visited_ops = BTreeSet::new();
        for rhs in msg_set_exprs {
            self.collect_record_set_arms(rhs, &mut raw_record_sets, &mut visited_ops);
        }

        if !raw_record_sets.is_empty() {
            let mut schemas = Vec::new();
            let mut total_slots = 0usize;
            for fields in raw_record_sets {
                let mut tag_field: Option<String> = None;
                let mut tag_value = String::new();
                for pref in ["type", "mtype"] {
                    if let Some((fname, dom)) = fields.iter().find(|(k, _)| k == pref) {
                        if let Some(elems) = self.try_expand_static_set(dom) {
                            if elems.len() == 1 && elems[0].parse::<i64>().is_err() {
                                tag_field = Some(fname.clone());
                                tag_value = elems[0].clone();
                                break;
                            }
                        }
                    }
                }
                if tag_field.is_none() {
                    for (fname, dom) in fields {
                        if let Some(elems) = self.try_expand_static_set(dom) {
                            if elems.len() == 1 && elems[0].parse::<i64>().is_err() {
                                tag_field = Some(fname.clone());
                                tag_value = elems[0].clone();
                                break;
                            }
                        }
                    }
                }

                let mut payload_fields = Vec::new();
                let mut variant_slots = 1usize;
                let mut ok = true;
                for (fname, dom) in fields {
                    if tag_field.as_deref() == Some(fname.as_str()) {
                        continue;
                    }
                    let Some(fdom) = self.expr_to_field_domain(dom) else {
                        ok = false;
                        break;
                    };
                    variant_slots = variant_slots.saturating_mul(fdom.len());
                    payload_fields.push((fname.clone(), fdom));
                }
                if !ok || variant_slots == 0 {
                    return None;
                }
                total_slots = total_slots.saturating_add(variant_slots);
                if total_slots > 4096 {
                    return None;
                }
                schemas.push((tag_field, tag_value, payload_fields));
            }
            if !schemas.is_empty() {
                return Some(schemas);
            }
        }

        None
    }

    fn collect_record_set_arms<'b>(
        &'b self,
        expr: &'b Expr,
        out: &mut Vec<&'b [(String, Expr)]>,
        visited: &mut BTreeSet<String>,
    ) {
        match expr {
            Expr::RecordSet(fields) => out.push(fields.as_slice()),
            Expr::Binary {
                op: BinOp::SetCup,
                lhs,
                rhs,
            } => {
                self.collect_record_set_arms(lhs, out, visited);
                self.collect_record_set_arms(rhs, out, visited);
            }
            Expr::BigUnion(inner) => {
                if let Expr::SetEnum(items) = inner.as_ref() {
                    for it in items {
                        self.collect_record_set_arms(it, out, visited);
                    }
                }
            }
            Expr::Ident(name) if visited.insert(name.clone()) => {
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        self.collect_record_set_arms(&def.body, out, visited);
                    }
                }
            }
            _ => {}
        }
    }

    fn expr_to_field_domain(&self, dom: &Expr) -> Option<FieldDomain> {
        let resolved = match dom {
            Expr::Ident(name) if name != "BOOLEAN" => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(dom),
            _ => dom,
        };
        if matches!(resolved, Expr::Ident(n) if n == "BOOLEAN") {
            return Some(FieldDomain::Bools);
        }
        let elems = self.try_expand_static_set(resolved)?;
        if elems.is_empty() {
            return None;
        }
        if elems.iter().all(|e| e.parse::<i64>().is_ok()) {
            let mut values: Vec<i64> = elems.iter().map(|e| e.parse::<i64>().unwrap()).collect();
            values.sort_unstable();
            values.dedup();
            let signed = values.iter().any(|&v| v < 0);
            return Some(FieldDomain::Ints { values, signed });
        }
        let mut uniq = Vec::with_capacity(elems.len());
        for e in elems {
            if !uniq.contains(&e) {
                uniq.push(e);
            }
        }
        Some(FieldDomain::Elems(uniq))
    }

    #[allow(clippy::type_complexity)]
    fn allocate_tagged_record_set(
        &mut self,
        display_prefix: &str,
        btor_prefix: &str,
        schemas: Vec<(Option<String>, String, Vec<(String, FieldDomain)>)>,
    ) -> VarLayout {
        let mut variants = Vec::with_capacity(schemas.len());
        for (tag_field, tag_value, fields) in schemas {
            let total: usize = fields
                .iter()
                .map(|(_, d)| d.len())
                .product::<usize>()
                .max(1);
            let mut slot_vars = Vec::with_capacity(total);
            for flat_i in 0..total {
                let mut rem = flat_i;
                let mut coords = vec![0usize; fields.len()];
                for a in (0..fields.len()).rev() {
                    let sz = fields[a].1.len();
                    coords[a] = rem % sz;
                    rem /= sz;
                }
                let mut parts = Vec::with_capacity(fields.len() + 1);
                if !tag_value.is_empty() {
                    parts.push(tag_value.clone());
                }
                for (a, (fname, fdom)) in fields.iter().enumerate() {
                    parts.push(format!("{}={}", fname, fdom.elem_label(coords[a])));
                }
                let disp = format!("{}[{}]", display_prefix, parts.join(","));
                let btor = format!("{}__{}", btor_prefix, sanitize_btor(&parts.join("_")));
                let id = self.vars.len();
                self.vars.push(FlatVar {
                    id,
                    display_name: disp,
                    btor_symbol: btor,
                    ty: ScalarType::Bool,
                    init: FlatExpr::BoolConst(false),
                    init_choices: vec![FlatExpr::BoolConst(false)],
                });
                slot_vars.push(id);
            }
            variants.push(RecordVariantLayout {
                tag_field,
                tag_value,
                fields,
                slot_vars,
            });
        }
        VarLayout::TaggedRecordSet { variants }
    }

    fn expand_tagged_variants_to_entries(
        &self,
        variants: &[RecordVariantLayout],
        primed: bool,
    ) -> Vec<RecordSetEntry> {
        let mut out = Vec::new();
        for v in variants {
            let nf = v.fields.len();
            for (flat_i, &vid) in v.slot_vars.iter().enumerate() {
                let mut rem = flat_i;
                let mut coords = vec![0usize; nf];
                for a in (0..nf).rev() {
                    let sz = v.fields[a].1.len();
                    coords[a] = rem % sz;
                    rem /= sz;
                }
                let mut fields = BTreeMap::new();
                if let Some(ref tf) = v.tag_field {
                    fields.insert(tf.clone(), EnvVal::StrVal(v.tag_value.clone()));
                }
                for (a, (fname, fdom)) in v.fields.iter().enumerate() {
                    fields.insert(fname.clone(), fdom.elem_to_env(coords[a]));
                }
                let guard = if primed {
                    FlatExpr::NextVar(vid)
                } else {
                    FlatExpr::Var(vid)
                };
                out.push(RecordSetEntry { guard, fields });
            }
        }
        out
    }

    fn try_resolve_record_set_view(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<Option<Vec<RecordSetEntry>>, String> {
        match expr {
            Expr::Ident(name) => {
                if let Some(bound) = env.get(name) {
                    return match bound {
                        EnvVal::RecordSetView(v) => Ok(Some(v.clone())),
                        EnvVal::LocalOp(d) if d.params.is_empty() => {
                            self.try_resolve_record_set_view(&d.body, env, at_val, allow_next)
                        }
                        EnvVal::Expr(e) => {
                            self.try_resolve_record_set_view(e, env, at_val, allow_next)
                        }
                        EnvVal::ClosureExpr(e, cenv) => {
                            self.try_resolve_record_set_view(e, cenv, at_val, allow_next)
                        }
                        EnvVal::VarRef(v) => {
                            if let Some(VarLayout::TaggedRecordSet { variants }) =
                                self.layouts.get(v)
                            {
                                Ok(Some(
                                    self.expand_tagged_variants_to_entries(variants, false),
                                ))
                            } else {
                                Ok(None)
                            }
                        }
                        _ => Ok(None),
                    };
                }
                if let Some(VarLayout::TaggedRecordSet { variants }) = self.layouts.get(name) {
                    return Ok(Some(
                        self.expand_tagged_variants_to_entries(variants, false),
                    ));
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self
                            .try_resolve_record_set_view(&def.body, env, at_val, allow_next);
                    }
                }
                Ok(None)
            }
            Expr::Prime(name) if allow_next => {
                if let Some(VarLayout::TaggedRecordSet { variants }) = self.layouts.get(name) {
                    return Ok(Some(self.expand_tagged_variants_to_entries(variants, true)));
                }
                Ok(None)
            }
            Expr::RecordSet(fields) => {
                let mut axis_vals: Vec<(String, Vec<EnvVal>)> = Vec::with_capacity(fields.len());
                let mut total = 1usize;
                for (fname, fset) in fields {
                    let vals: Vec<EnvVal> = if matches!(fset, Expr::Ident(n) if n == "BOOLEAN") {
                        vec![EnvVal::BoolVal(false), EnvVal::BoolVal(true)]
                    } else if let Some(elems) = self.try_expand_static_set_with_env(fset, env) {
                        elems
                            .into_iter()
                            .map(|s| {
                                if let Ok(n) = s.parse::<u64>() {
                                    EnvVal::IntVal(n)
                                } else if self.enum_ty.enum_index(&s).is_some() {
                                    EnvVal::StrVal(s)
                                } else {
                                    EnvVal::ModelElem(s)
                                }
                            })
                            .collect()
                    } else {
                        return Ok(None);
                    };
                    if vals.is_empty() {
                        return Ok(Some(Vec::new()));
                    }
                    total = total.saturating_mul(vals.len());
                    if total > 128 {
                        return Ok(None);
                    }
                    axis_vals.push((fname.clone(), vals));
                }
                let mut records: Vec<BTreeMap<String, EnvVal>> = vec![BTreeMap::new()];
                for (fname, vals) in axis_vals {
                    let mut next = Vec::with_capacity(records.len() * vals.len());
                    for rec in &records {
                        for v in &vals {
                            let mut r = rec.clone();
                            r.insert(fname.clone(), v.clone());
                            next.push(r);
                        }
                    }
                    records = next;
                }
                Ok(Some(
                    records
                        .into_iter()
                        .map(|fields| RecordSetEntry {
                            guard: FlatExpr::BoolConst(true),
                            fields,
                        })
                        .collect(),
                ))
            }
            Expr::SetFilter { var, domain, pred } => {
                let Some(entries) =
                    self.try_resolve_record_set_view(domain, env, at_val, allow_next)?
                else {
                    return Ok(None);
                };
                let mut filtered = Vec::new();
                for entry in entries {
                    let mut child_env = env.clone();
                    child_env.insert(var.clone(), EnvVal::StaticRecord(entry.fields.clone()));
                    let p = self.lower_value_expr(pred, &child_env, at_val, allow_next)?;
                    if matches!(p, FlatExpr::BoolConst(false)) {
                        continue;
                    }
                    filtered.push(RecordSetEntry {
                        guard: and_expr(entry.guard, p),
                        fields: entry.fields,
                    });
                }
                Ok(Some(filtered))
            }
            Expr::Binary {
                op: BinOp::SetCup,
                lhs,
                rhs,
            } => {
                let Some(mut l) = self.try_resolve_record_set_view(lhs, env, at_val, allow_next)?
                else {
                    return Ok(None);
                };
                let Some(r) = self.try_resolve_record_set_view(rhs, env, at_val, allow_next)?
                else {
                    return Ok(None);
                };
                l.extend(r);
                Ok(Some(l))
            }
            _ => Ok(None),
        }
    }

    #[allow(clippy::type_complexity)]
    fn resolve_record_expr_fields<'b>(
        &'b self,
        expr: &'b Expr,
        env: &'b BTreeMap<String, EnvVal>,
    ) -> Option<(Vec<(String, Expr)>, &'b BTreeMap<String, EnvVal>)> {
        match expr {
            Expr::Record(fields) => Some((fields.clone(), env)),
            Expr::Ident(name) => match env.get(name) {
                Some(EnvVal::ClosureExpr(inner, cenv)) => {
                    self.resolve_record_expr_fields(inner, cenv)
                }
                Some(EnvVal::Expr(inner)) => self.resolve_record_expr_fields(inner, env),
                Some(EnvVal::LocalOp(d)) if d.params.is_empty() => {
                    self.resolve_record_expr_fields(&d.body, env)
                }
                Some(EnvVal::StaticRecord(fields)) => {
                    let converted: Vec<(String, Expr)> = fields
                        .iter()
                        .map(|(k, v)| {
                            let e = match v {
                                EnvVal::StrVal(s) => Expr::Str(s.clone()),
                                EnvVal::ModelElem(s) => {
                                    if let Ok(n) = s.parse::<u64>() {
                                        Expr::Int(n)
                                    } else {
                                        Expr::Str(s.clone())
                                    }
                                }
                                EnvVal::BoolVal(b) => Expr::Bool(*b),
                                EnvVal::IntVal(n) => Expr::Int(*n),
                                EnvVal::SignedIntVal(n) => {
                                    if *n < 0 {
                                        Expr::Unary {
                                            op: UnOp::Neg,
                                            expr: Box::new(Expr::Int(n.unsigned_abs())),
                                        }
                                    } else {
                                        Expr::Int(*n as u64)
                                    }
                                }
                                _ => Expr::Str(String::new()),
                            };
                            (k.clone(), e)
                        })
                        .collect();
                    Some((converted, env))
                }
                _ => None,
            },
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_tagged_record_update(
        &self,
        variants: &[RecordVariantLayout],
        slot_vals: &mut [Vec<FlatExpr>],
        rec_expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
        is_insert: bool,
    ) -> Result<(), String> {
        let Some((rec_fields, rec_env)) = self.resolve_record_expr_fields(rec_expr, env) else {
            return Err(format!(
                "Expected record literal in tagged record set update, found {:?}",
                rec_expr
            ));
        };
        let rec_map: BTreeMap<&str, &Expr> =
            rec_fields.iter().map(|(k, v)| (k.as_str(), v)).collect();

        let mut matched_v_idx: Option<usize> = None;
        for (v_idx, v) in variants.iter().enumerate() {
            let tag_ok = match &v.tag_field {
                Some(tf) => rec_map
                    .get(tf.as_str())
                    .and_then(|e| self.try_resolve_static_elem(e, rec_env))
                    .is_some_and(|tv| tv == v.tag_value),
                None => true,
            };
            if tag_ok
                && v.fields
                    .iter()
                    .all(|(fname, _)| rec_map.contains_key(fname.as_str()))
            {
                matched_v_idx = Some(v_idx);
                break;
            }
        }
        let v_idx = matched_v_idx.ok_or_else(|| {
            format!(
                "No tagged record variant matched inserted record {:?}",
                rec_expr
            )
        })?;
        let variant = &variants[v_idx];

        let mut axis_matches: Vec<Vec<(usize, FlatExpr)>> =
            Vec::with_capacity(variant.fields.len());
        for (fname, fdom) in &variant.fields {
            let fexpr = rec_map[fname.as_str()];
            let mut matches_for_axis = Vec::new();
            if let Some(static_s) = self.try_resolve_static_elem(fexpr, rec_env) {
                for idx in 0..fdom.len() {
                    if fdom.elem_label(idx) == static_s {
                        matches_for_axis.push((idx, FlatExpr::BoolConst(true)));
                        break;
                    }
                }
            } else {
                let lowered = self.lower_value_expr(fexpr, rec_env, None, allow_next)?;
                let lw = lowered.width(&self.vars, &self.inputs);
                let lmask = if lw >= 64 { u64::MAX } else { (1u64 << lw) - 1 };
                for idx in 0..fdom.len() {
                    let target_const = match fdom {
                        FieldDomain::Bools => FlatExpr::BoolConst(idx != 0),
                        FieldDomain::Ints { values, .. } => FlatExpr::BitVecConst {
                            value: (values[idx] as u64) & lmask,
                            width: lw,
                        },
                        FieldDomain::Elems(elems) => {
                            let s = &elems[idx];
                            if let Ok(n) = s.parse::<i64>() {
                                FlatExpr::BitVecConst {
                                    value: (n as u64) & lmask,
                                    width: lw,
                                }
                            } else if let Some(eidx) = self.enum_ty.enum_index(s) {
                                FlatExpr::BitVecConst {
                                    value: eidx,
                                    width: self.enum_ty.bit_width(),
                                }
                            } else {
                                continue;
                            }
                        }
                    };
                    let eq = if let (
                        FlatExpr::BitVecConst { value: a, .. },
                        FlatExpr::BitVecConst { value: b, .. },
                    ) = (&lowered, &target_const)
                    {
                        FlatExpr::BoolConst(a == b)
                    } else if let (FlatExpr::BoolConst(a), FlatExpr::BoolConst(b)) =
                        (&lowered, &target_const)
                    {
                        FlatExpr::BoolConst(a == b)
                    } else {
                        FlatExpr::Binary {
                            op: FlatBinOp::Eq,
                            lhs: Box::new(lowered.clone()),
                            rhs: Box::new(target_const),
                            width: 1,
                        }
                    };
                    if !matches!(eq, FlatExpr::BoolConst(false)) {
                        matches_for_axis.push((idx, eq));
                    }
                }
            }
            axis_matches.push(matches_for_axis);
        }

        fn apply_matches(
            axis: usize,
            flat_idx: usize,
            guard: FlatExpr,
            variant: &RecordVariantLayout,
            axis_matches: &[Vec<(usize, FlatExpr)>],
            out_slots: &mut [FlatExpr],
            is_insert: bool,
        ) {
            if axis == variant.fields.len() {
                out_slots[flat_idx] = if is_insert {
                    or_expr(out_slots[flat_idx].clone(), guard)
                } else {
                    and_expr(out_slots[flat_idx].clone(), not_expr(guard))
                };
                return;
            }
            let dim = variant.fields[axis].1.len();
            for (coord, g) in &axis_matches[axis] {
                let next_g = and_expr(guard.clone(), g.clone());
                if !matches!(next_g, FlatExpr::BoolConst(false)) {
                    apply_matches(
                        axis + 1,
                        flat_idx * dim + *coord,
                        next_g,
                        variant,
                        axis_matches,
                        out_slots,
                        is_insert,
                    );
                }
            }
        }

        apply_matches(
            0,
            0,
            FlatExpr::BoolConst(true),
            variant,
            &axis_matches,
            &mut slot_vals[v_idx],
            is_insert,
        );
        Ok(())
    }

    fn lower_record_membership_in_view(
        &self,
        rec_expr: &Expr,
        entries: &[RecordSetEntry],
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let Some((rec_fields, rec_env)) = self.resolve_record_expr_fields(rec_expr, env) else {
            return Err(format!(
                "Expected record expression on LHS of tagged record set membership: {:?}",
                rec_expr
            ));
        };
        let rec_map: BTreeMap<&str, &Expr> =
            rec_fields.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut acc = FlatExpr::BoolConst(false);
        for entry in entries {
            if entry.fields.len() != rec_map.len() {
                continue;
            }
            let mut match_cond = entry.guard.clone();
            let mut possible = true;
            for (fname, eval) in &entry.fields {
                let Some(fexpr) = rec_map.get(fname.as_str()) else {
                    possible = false;
                    break;
                };
                let target = self.env_val_to_flat_expr(eval, None)?;
                let actual = self.lower_value_expr(fexpr, rec_env, None, allow_next)?;
                let eq = match (&actual, &target) {
                    (FlatExpr::BoolConst(a), FlatExpr::BoolConst(b)) => FlatExpr::BoolConst(a == b),
                    (
                        FlatExpr::BitVecConst { value: a, .. },
                        FlatExpr::BitVecConst { value: b, .. },
                    ) => FlatExpr::BoolConst(a == b),
                    _ => FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(actual),
                        rhs: Box::new(target),
                        width: 1,
                    },
                };
                if matches!(eq, FlatExpr::BoolConst(false)) {
                    possible = false;
                    break;
                }
                match_cond = and_expr(match_cond, eq);
            }
            if possible {
                acc = or_expr(acc, match_cond);
            }
        }
        Ok(acc)
    }

    fn get_finite_set(&self, name: &str) -> Result<&[String], String> {
        self.finite_sets
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| format!("Finite set '{}' is not defined in module or .cfg", name))
    }

    fn bitset_width(&self) -> u32 {
        (self.default_universe.len() as u32).max(1)
    }

    /// Infer the universe (or IntBitSet width) of a bitset expression.
    fn infer_set_expr_type(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<ScalarType> {
        match expr {
            Expr::Ident(name) => {
                if let Some(EnvVal::BitSetMask { universe, .. }) = env.get(name) {
                    return Some(ScalarType::BitSet(universe.clone()));
                }
                if let Some(EnvVal::FlatVal { set_ty, .. }) = env.get(name) {
                    return set_ty.clone();
                }
                if let Some(EnvVal::LocalOp(d)) = env.get(name) {
                    return self.infer_set_expr_type(&d.body, env);
                }
                if let Some(EnvVal::Expr(e)) = env.get(name) {
                    return self.infer_set_expr_type(e, env);
                }
                if let Some(VarLayout::Scalar(id)) = self.layouts.get(name) {
                    return Some(self.vars[*id].ty.clone());
                }
                if let Some(elems) = self.finite_sets.get(name) {
                    return Some(ScalarType::BitSet(elems.clone()));
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.infer_set_expr_type(&def.body, env);
                    }
                }
                None
            }
            Expr::Prime(name) => {
                if let Some(VarLayout::Scalar(id)) = self.layouts.get(name) {
                    return Some(self.vars[*id].ty.clone());
                }
                None
            }
            Expr::FieldAccess { base, field } => {
                if let Some(VarLayout::Scalar(id)) = self.resolve_static_layout(expr, env) {
                    return Some(self.vars[id].ty.clone());
                }
                let _ = base;
                self.inferred_set_types.get(field).cloned()
            }
            Expr::FuncApp { func, .. } => {
                if let Some(VarLayout::Scalar(id)) = self.resolve_static_layout(expr, env) {
                    return Some(self.vars[id].ty.clone());
                }
                if let Expr::Ident(fname) = func.as_ref() {
                    if let Some(def) = self.defs.get(fname) {
                        if def.params.is_empty() {
                            let mut cur = &def.body;
                            while let Expr::FuncConstruct { body, .. } = cur {
                                cur = body.as_ref();
                            }
                            if let Some(ty) = self.infer_set_expr_type(cur, env) {
                                return Some(ty);
                            }
                        }
                    }
                }
                None
            }
            Expr::Range { .. } => self
                .try_expand_static_set_with_env(expr, env)
                .map(ScalarType::BitSet),
            Expr::Binary {
                op: BinOp::SetCup | BinOp::SetCap | BinOp::SetMinus,
                lhs,
                rhs,
            } => {
                if let Some(elems) = self.try_expand_static_set_with_env(expr, env) {
                    if !elems.is_empty() && elems.len() <= 64 {
                        return Some(ScalarType::BitSet(elems));
                    }
                }
                self.infer_set_expr_type(lhs, env)
                    .or_else(|| self.infer_set_expr_type(rhs, env))
            }
            Expr::SetFilter { domain, .. } => self.infer_set_expr_type(domain, env),
            Expr::SetMap { body, .. } => {
                if matches!(body.as_ref(), Expr::Tuple(t) if t.len() == 2) {
                    None
                } else {
                    Some(ScalarType::IntBitSet(64))
                }
            }
            Expr::If {
                then_br, else_br, ..
            } => self
                .infer_set_expr_type(then_br, env)
                .or_else(|| self.infer_set_expr_type(else_br, env)),
            _ => None,
        }
    }

    fn resolve_static_layout(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<VarLayout> {
        match expr {
            Expr::Ident(name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(name) {
                    if d.params.is_empty() {
                        let mut next_env = env.clone();
                        next_env.remove(name);
                        return self.resolve_static_layout(&d.body, &next_env);
                    }
                }
                if let Some(EnvVal::Expr(e)) = env.get(name) {
                    let mut next_env = env.clone();
                    next_env.remove(name);
                    return self.resolve_static_layout(e, &next_env);
                }
                let v = match env.get(name) {
                    Some(EnvVal::VarRef(vr)) => vr.as_str(),
                    _ => name.as_str(),
                };
                if let Some(l) = self.layouts.get(v) {
                    return Some(l.clone());
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.resolve_static_layout(&def.body, env);
                    }
                }
                None
            }
            Expr::Prime(name) => self.layouts.get(name).cloned(),
            Expr::FieldAccess { base, field } => {
                if let Some(VarLayout::Record(fields)) = self.resolve_static_layout(base, env) {
                    fields.get(field).cloned()
                } else {
                    None
                }
            }
            Expr::FuncApp { func, arg } => {
                let parent = self.resolve_static_layout(func, env)?;
                match parent {
                    VarLayout::Map { slots, .. } => {
                        if let Some(elem) = self.try_resolve_static_elem(arg, env) {
                            slots.get(&elem).cloned()
                        } else {
                            slots.values().next().cloned()
                        }
                    }
                    VarLayout::Seq { elems, .. } => elems.first().cloned(),
                    _ => None,
                }
            }
            Expr::If {
                then_br, else_br, ..
            } => self
                .resolve_static_layout(then_br, env)
                .or_else(|| self.resolve_static_layout(else_br, env)),
            Expr::Call { name, args } if name == "Head" && args.len() == 1 => {
                if let Some(VarLayout::Seq { elems, .. }) =
                    self.resolve_static_layout(&args[0], env)
                {
                    elems.first().cloned()
                } else {
                    None
                }
            }
            Expr::Call { name, args } => {
                if let Some(def) = self.defs.get(name) {
                    if def.params.len() == args.len() {
                        let mut child_env = env.clone();
                        for (p, a) in def.params.iter().zip(args.iter()) {
                            child_env.insert(p.clone(), EnvVal::Expr(a.clone()));
                        }
                        return self.resolve_static_layout(&def.body, &child_env);
                    }
                }
                None
            }
            _ => None,
        }
    }

    // ==================== ACTION LOWERING (BRANCH-SPLITTING MONAD) ====================

    fn lower_action_expr(
        &mut self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        partials: Vec<PartialAction>,
    ) -> Result<Vec<PartialAction>, String> {
        if partials.is_empty() {
            return Ok(partials);
        }

        match expr {
            Expr::Unchanged(_) => Ok(partials),

            Expr::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                let mid = self.lower_action_expr(lhs, env, partials)?;
                self.lower_action_expr(rhs, env, mid)
            }

            Expr::Binary {
                op: BinOp::Or,
                lhs,
                rhs,
            } => {
                let mut left = self.lower_action_expr(lhs, env, partials.clone())?;
                let right = self.lower_action_expr(rhs, env, partials)?;
                left.extend(right);
                Ok(left)
            }

            Expr::Let { defs, body } => {
                let mut child_env = env.clone();
                for d in defs {
                    if d.params.is_empty() {
                        if let Ok(Some(view)) =
                            self.try_resolve_record_set_view(&d.body, &child_env, None, false)
                        {
                            child_env.insert(d.name.clone(), EnvVal::RecordSetView(view));
                            continue;
                        }
                    }
                    child_env.insert(d.name.clone(), EnvVal::LocalOp(d.clone()));
                }
                self.lower_action_expr(body, &child_env, partials)
            }

            Expr::If {
                cond,
                then_br,
                else_br,
            } => {
                let c_flat = self.lower_value_expr(cond, env, None, false)?;
                if let FlatExpr::BoolConst(b) = c_flat {
                    return if b {
                        self.lower_action_expr(then_br, env, partials)
                    } else {
                        self.lower_action_expr(else_br, env, partials)
                    };
                }
                let mut then_p = partials.clone();
                for p in &mut then_p {
                    p.guard = and_expr(p.guard.clone(), c_flat.clone());
                }
                let mut else_p = partials;
                let neg_c = not_expr(c_flat);
                for p in &mut else_p {
                    p.guard = and_expr(p.guard.clone(), neg_c.clone());
                }
                let mut out = self.lower_action_expr(then_br, env, then_p)?;
                out.extend(self.lower_action_expr(else_br, env, else_p)?);
                Ok(out)
            }

            Expr::Case { arms, other } => {
                let mut out = Vec::new();
                let mut prev_false = FlatExpr::BoolConst(true);
                for (cond, arm_body) in arms {
                    let c_flat = self.lower_value_expr(cond, env, None, false)?;
                    let arm_guard = and_expr(prev_false.clone(), c_flat.clone());
                    if !matches!(arm_guard, FlatExpr::BoolConst(false)) {
                        let mut arm_p = partials.clone();
                        for p in &mut arm_p {
                            p.guard = and_expr(p.guard.clone(), arm_guard.clone());
                        }
                        out.extend(self.lower_action_expr(arm_body, env, arm_p)?);
                    }
                    prev_false = and_expr(prev_false, not_expr(c_flat));
                }
                if let Some(other_body) = other {
                    if !matches!(prev_false, FlatExpr::BoolConst(false)) {
                        let mut other_p = partials;
                        for p in &mut other_p {
                            p.guard = and_expr(p.guard.clone(), prev_false.clone());
                        }
                        out.extend(self.lower_action_expr(other_body, env, other_p)?);
                    }
                }
                Ok(out)
            }

            Expr::Ident(name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(name).cloned() {
                    return self.lower_action_expr(&d.body, env, partials);
                }
                if let Some(EnvVal::Expr(e)) = env.get(name).cloned() {
                    return self.lower_action_expr(&e, env, partials);
                }
                if let Some(def) = self.defs.get(name).copied() {
                    if def.params.is_empty() {
                        let mut renamed = partials;
                        for p in &mut renamed {
                            if p.label == self.config.next
                                || p.label == "Next"
                                || p.label == "Person"
                                || p.label == "Worker"
                                || p.label == "Platform"
                                || p.label == "Zombie"
                                || p.label == "PostStep"
                                || p.label == "CardStep"
                            {
                                p.label = name.clone();
                            }
                        }
                        return self.lower_action_expr(&def.body, env, renamed);
                    }
                }
                let g = self.lower_value_expr(expr, env, None, false)?;
                let mut out = partials;
                for p in &mut out {
                    p.guard = and_expr(p.guard.clone(), g.clone());
                }
                Ok(out)
            }

            Expr::Call { name, args } => {
                let op_def = if let Some(EnvVal::LocalOp(d)) = env.get(name).cloned() {
                    d
                } else {
                    (*self
                        .defs
                        .get(name)
                        .ok_or_else(|| format!("Unknown operator '{}'", name))?)
                    .clone()
                };
                if op_def.params.len() != args.len() {
                    return Err(format!(
                        "Operator '{}' expects {} args, got {}",
                        name,
                        op_def.params.len(),
                        args.len()
                    ));
                }
                let mut child_env = env.clone();
                let mut arg_labels = Vec::new();
                for (param, arg) in op_def.params.iter().zip(args.iter()) {
                    match arg {
                        Expr::Lambda { params, body } => {
                            child_env.insert(
                                param.clone(),
                                EnvVal::LocalOp(OpDef {
                                    name: param.clone(),
                                    params: params.clone(),
                                    body: (**body).clone(),
                                }),
                            );
                        }
                        Expr::Ident(id)
                            if self.defs.get(id).is_some_and(|d| !d.params.is_empty()) =>
                        {
                            let d = (*self.defs.get(id).unwrap()).clone();
                            child_env.insert(param.clone(), EnvVal::LocalOp(d));
                        }
                        Expr::Prime(v) => {
                            child_env.insert(param.clone(), EnvVal::PrimedVarRef(v.clone()));
                        }
                        Expr::Ident(id) if self.layouts.contains_key(id) => {
                            child_env.insert(param.clone(), EnvVal::VarRef(id.clone()));
                        }
                        Expr::Ident(id) if env.contains_key(id) => {
                            let bound = env.get(id).unwrap().clone();
                            match bound {
                                EnvVal::LocalOp(ref d) if d.params.is_empty() => {
                                    if let Ok(fe) = self.lower_value_expr(&d.body, env, None, false)
                                    {
                                        let set_ty = self.infer_set_expr_type(&d.body, env);
                                        child_env.insert(
                                            param.clone(),
                                            EnvVal::FlatVal { expr: fe, set_ty },
                                        );
                                    } else {
                                        child_env.insert(param.clone(), bound);
                                    }
                                }
                                EnvVal::ModelElem(ref e) => {
                                    arg_labels.push(e.clone());
                                    child_env.insert(param.clone(), bound);
                                }
                                _ => {
                                    child_env.insert(param.clone(), bound);
                                }
                            }
                        }
                        Expr::Str(s) => {
                            child_env.insert(param.clone(), EnvVal::StrVal(s.clone()));
                        }
                        Expr::Bool(b) => {
                            child_env.insert(param.clone(), EnvVal::BoolVal(*b));
                        }
                        other => {
                            if env.is_empty() {
                                child_env.insert(param.clone(), EnvVal::Expr(other.clone()));
                            } else {
                                child_env.insert(
                                    param.clone(),
                                    EnvVal::ClosureExpr(other.clone(), env.clone()),
                                );
                            }
                        }
                    }
                }
                let mut renamed = partials;
                if !arg_labels.is_empty() {
                    let lbl = format!("{}({})", name, arg_labels.join(","));
                    for p in &mut renamed {
                        if p.label == self.config.next || p.label.starts_with(&self.config.next) {
                            p.label = lbl.clone();
                        }
                    }
                }
                self.lower_action_expr(&op_def.body, &child_env, renamed)
            }

            Expr::Exists { var, domain, body } => {
                self.lower_exists_action(var, domain, body, env, partials)
            }

            // Primed nondeterministic membership: `v' \in {"a", "b"}` or `v' \in BOOLEAN`.
            Expr::Binary {
                op: BinOp::In,
                lhs,
                rhs,
            } if self.resolve_primed_lhs(lhs, env).is_some() => {
                let target_var = self.resolve_primed_lhs(lhs, env).unwrap();
                let resolved_rhs = match rhs.as_ref() {
                    Expr::Ident(name) if name != "BOOLEAN" => self
                        .defs
                        .get(name)
                        .filter(|d| d.params.is_empty())
                        .map(|d| &d.body)
                        .unwrap_or(rhs.as_ref()),
                    _ => rhs.as_ref(),
                };
                let choices: Vec<Expr> = match resolved_rhs {
                    Expr::Ident(n) if n == "BOOLEAN" => vec![Expr::Bool(false), Expr::Bool(true)],
                    Expr::SetEnum(elems) => elems.clone(),
                    other => {
                        if let Some(elems) = self.try_expand_static_set_with_env(other, env) {
                            elems
                                .into_iter()
                                .map(|e| {
                                    if let Ok(v) = e.parse::<u64>() {
                                        Expr::Int(v)
                                    } else if e == "TRUE" {
                                        Expr::Bool(true)
                                    } else if e == "FALSE" {
                                        Expr::Bool(false)
                                    } else {
                                        Expr::Str(e)
                                    }
                                })
                                .collect()
                        } else {
                            return Err(format!("Unsupported primed membership set {:?}", other));
                        }
                    }
                };
                let mut out = Vec::new();
                for choice in choices {
                    let mut branch = partials.clone();
                    for p in &mut branch {
                        self.apply_primed_update(&target_var, &choice, env, &mut p.updates)?;
                    }
                    out.extend(branch);
                }
                Ok(out)
            }

            // Primed assignment: `v' = rhs` OR `r2 = rhs` (where r2 is PrimedVarRef).
            Expr::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            } if self.resolve_primed_lhs(lhs, env).is_some() => {
                let target_var = self.resolve_primed_lhs(lhs, env).unwrap();
                let mut out = partials;
                for p in &mut out {
                    self.apply_primed_update(&target_var, rhs, env, &mut p.updates)?;
                }
                Ok(out)
            }

            // Plain boolean guard expression.
            _ => {
                let g = self.lower_value_expr(expr, env, None, false)?;
                if matches!(g, FlatExpr::BoolConst(false)) {
                    return Ok(Vec::new());
                }
                let mut out = partials;
                for p in &mut out {
                    p.guard = and_expr(p.guard.clone(), g.clone());
                }
                Ok(out)
            }
        }
    }

    fn lower_exists_action(
        &mut self,
        var: &str,
        domain: &Expr,
        body: &Expr,
        env: &BTreeMap<String, EnvVal>,
        partials: Vec<PartialAction>,
    ) -> Result<Vec<PartialAction>, String> {
        match domain {
            // `BOOLEAN` -> {FALSE, TRUE}
            Expr::Ident(name) if name == "BOOLEAN" => {
                let mut out = Vec::new();
                for b in [false, true] {
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::BoolVal(b));
                    out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                }
                Ok(out)
            }

            // Bounded sequence index range: `\E i \in 1..Len(seq) : ...`
            Expr::Range { lo, hi } if is_len_call(hi).is_some() => {
                let seq_name = is_len_call(hi).unwrap();
                let (len_var, max_len) = match self.layouts.get(&seq_name) {
                    Some(VarLayout::Seq {
                        len_var, max_len, ..
                    }) => (*len_var, *max_len),
                    _ => return Err(format!("'{}' is not a sequence variable", seq_name)),
                };
                let lo_int = match lo.as_ref() {
                    Expr::Int(v) => *v as usize,
                    _ => 1,
                };
                let mut out = Vec::new();
                for idx in lo_int..=max_len {
                    let in_bounds = FlatExpr::Binary {
                        op: FlatBinOp::Ulte,
                        lhs: Box::new(FlatExpr::BitVecConst {
                            value: idx as u64,
                            width: self.opts.int_width,
                        }),
                        rhs: Box::new(FlatExpr::Var(len_var)),
                        width: 1,
                    };
                    let mut branch_p = partials.clone();
                    for p in &mut branch_p {
                        p.guard = and_expr(p.guard.clone(), in_bounds.clone());
                    }
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(idx.to_string()));
                    out.extend(self.lower_action_expr(body, &child_env, branch_p)?);
                }
                Ok(out)
            }

            // Small constant integer range (e.g. `1..2`, `0..N-1`) -> unroll; large range -> symbolic input wire.
            Expr::Range { lo, hi } => {
                if let (Some(l), Some(h)) = (
                    eval_const_u64(lo, &self.constants),
                    eval_const_u64(hi, &self.constants),
                ) {
                    if h >= l && (h - l) <= 32 {
                        let mut out = Vec::new();
                        for v in l..=h {
                            let mut child_env = env.clone();
                            child_env.insert(var.to_string(), EnvVal::ModelElem(v.to_string()));
                            out.extend(self.lower_action_expr(
                                body,
                                &child_env,
                                partials.clone(),
                            )?);
                        }
                        return Ok(out);
                    }
                }
                let lo_val = self.lower_value_expr(lo, env, None, false)?;
                let hi_val = self.lower_value_expr(hi, env, None, false)?;
                let input_id = self.inputs.len();
                let base_label = partials.first().map(|p| p.label.as_str()).unwrap_or("act");
                self.inputs.push(FlatInput {
                    id: input_id,
                    name: format!("sym_{}_{}", base_label, var),
                    width: self.opts.int_width,
                });
                let mut child_env = env.clone();
                child_env.insert(var.to_string(), EnvVal::SymInput(input_id));

                let range_guard = and_expr(
                    FlatExpr::Binary {
                        op: FlatBinOp::Ugte,
                        lhs: Box::new(FlatExpr::Input(input_id)),
                        rhs: Box::new(lo_val),
                        width: 1,
                    },
                    FlatExpr::Binary {
                        op: FlatBinOp::Ulte,
                        lhs: Box::new(FlatExpr::Input(input_id)),
                        rhs: Box::new(hi_val),
                        width: 1,
                    },
                );
                let mut guarded = partials;
                for p in &mut guarded {
                    p.guard = and_expr(p.guard.clone(), range_guard.clone());
                }
                self.lower_action_expr(body, &child_env, guarded)
            }

            // Finite string set literal: `\E result \in {"ready", "bad"} : ...`
            Expr::SetEnum(elems) if elems.iter().all(|e| matches!(e, Expr::Str(_))) => {
                let mut out = Vec::new();
                for e in elems {
                    if let Expr::Str(s) = e {
                        let mut child_env = env.clone();
                        child_env.insert(var.to_string(), EnvVal::StrVal(s.clone()));
                        out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                    }
                }
                Ok(out)
            }

            // Static finite set union or difference: `Accounts \cup {"-"}`, `Node \ {0}`, `Node \ {i}`
            Expr::Binary {
                op: BinOp::SetCup | BinOp::SetMinus,
                ..
            } if self.try_expand_static_set_with_env(domain, env).is_some() => {
                let elems = self.try_expand_static_set_with_env(domain, env).unwrap();
                let mut out = Vec::new();
                for elem in elems {
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(elem));
                    out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                }
                Ok(out)
            }

            // Conditional set of strings or booleans
            Expr::If {
                cond,
                then_br,
                else_br,
            } => {
                let c_flat = self.lower_value_expr(cond, env, None, false)?;
                if let FlatExpr::BoolConst(b) = c_flat {
                    return if b {
                        self.lower_exists_action(var, then_br, body, env, partials)
                    } else {
                        self.lower_exists_action(var, else_br, body, env, partials)
                    };
                }
                let mut then_p = partials.clone();
                for p in &mut then_p {
                    p.guard = and_expr(p.guard.clone(), c_flat.clone());
                }
                let mut else_p = partials;
                let neg_c = not_expr(c_flat);
                for p in &mut else_p {
                    p.guard = and_expr(p.guard.clone(), neg_c.clone());
                }
                let mut out = self.lower_exists_action(var, then_br, body, env, then_p)?;
                out.extend(self.lower_exists_action(var, else_br, body, env, else_p)?);
                Ok(out)
            }

            // Local LET-bound set
            Expr::Ident(name) if matches!(env.get(name), Some(EnvVal::LocalOp(_))) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(name).cloned() {
                    return self.lower_exists_action(var, &d.body, body, env, partials);
                }
                unreachable!()
            }

            // Tagged record set or filtered record-set view
            _ if self
                .try_resolve_record_set_view(domain, env, None, false)?
                .is_some() =>
            {
                let entries = self
                    .try_resolve_record_set_view(domain, env, None, false)?
                    .unwrap();
                let mut out = Vec::new();
                for entry in entries {
                    if matches!(entry.guard, FlatExpr::BoolConst(false)) {
                        continue;
                    }
                    let mut branch_p = partials.clone();
                    for p in &mut branch_p {
                        p.guard = and_expr(p.guard.clone(), entry.guard.clone());
                    }
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::StaticRecord(entry.fields));
                    out.extend(self.lower_action_expr(body, &child_env, branch_p)?);
                }
                Ok(out)
            }

            // Filtered static power set (e.g. `Quorum == {Q \in SUBSET Acceptor : 2 * Cardinality(Q) > Cardinality(Acceptor)}`)
            _ if self.try_expand_static_bitset_family(domain, env)?.is_some() => {
                let (univ, masks) = self.try_expand_static_bitset_family(domain, env)?.unwrap();
                let mut out = Vec::new();
                for mask in masks {
                    let mut child_env = env.clone();
                    child_env.insert(
                        var.to_string(),
                        EnvVal::BitSetMask {
                            mask,
                            universe: univ.clone(),
                        },
                    );
                    out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                }
                Ok(out)
            }

            // Power set: `\E s \in SUBSET S : ...`
            Expr::Subset(inner) => self.lower_exists_subset(var, inner, false, body, env, partials),

            // Non-empty power set: `\E s \in (SUBSET S \ {{}}) : ...`
            Expr::Binary {
                op: BinOp::SetMinus,
                lhs,
                rhs,
            } if matches!(lhs.as_ref(), Expr::Subset(_)) => {
                let non_empty = matches!(
                    rhs.as_ref(),
                    Expr::SetEnum(v) if v.len() == 1 && matches!(&v[0], Expr::SetEnum(e) if e.is_empty())
                );
                if let Expr::Subset(inner) = lhs.as_ref() {
                    self.lower_exists_subset(var, inner, non_empty, body, env, partials)
                } else {
                    unreachable!()
                }
            }

            // Static finite set (`RM`, `Targets`, `Workspaces`, `Accounts`, `Rows`):
            Expr::Ident(name) if self.finite_sets.contains_key(name) => {
                let elems = self.finite_sets.get(name).unwrap().clone();
                let mut out = Vec::new();
                for elem in elems {
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(elem));
                    out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                }
                Ok(out)
            }

            // Any statically expandable finite set (e.g. `ClassicBallots == Ballots \ FastBallots`)
            other_dom
                if self
                    .try_expand_static_set_with_env(other_dom, env)
                    .is_some() =>
            {
                let elems = self.try_expand_static_set_with_env(other_dom, env).unwrap();
                let mut out = Vec::new();
                for elem in elems {
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(elem));
                    out.extend(self.lower_action_expr(body, &child_env, partials.clone())?);
                }
                Ok(out)
            }

            // Dynamic bitmask subset (either `IntBitSet(w)` or `BitSet(univ)`):
            other_dom => {
                let set_ty = self
                    .infer_set_expr_type(other_dom, env)
                    .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
                let mask_expr =
                    self.lower_value_expr_with_hint(other_dom, env, None, false, Some(&set_ty))?;
                match set_ty {
                    ScalarType::IntBitSet(w) => {
                        let mut out = Vec::new();
                        for val in 0..w {
                            let bit_const = FlatExpr::BitVecConst {
                                value: 1u64 << val,
                                width: w,
                            };
                            let member_guard = FlatExpr::Binary {
                                op: FlatBinOp::Neq,
                                lhs: Box::new(FlatExpr::Binary {
                                    op: FlatBinOp::BitAnd,
                                    lhs: Box::new(mask_expr.clone()),
                                    rhs: Box::new(bit_const),
                                    width: w,
                                }),
                                rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                                width: 1,
                            };
                            let mut branch_p = partials.clone();
                            for p in &mut branch_p {
                                p.guard = and_expr(p.guard.clone(), member_guard.clone());
                            }
                            let mut child_env = env.clone();
                            child_env.insert(var.to_string(), EnvVal::IntVal(val as u64));
                            out.extend(self.lower_action_expr(body, &child_env, branch_p)?);
                        }
                        Ok(out)
                    }
                    ScalarType::BitSet(univ) => {
                        let width = (univ.len() as u32).max(1);
                        let mut out = Vec::new();
                        for (bit_idx, elem) in univ.iter().enumerate() {
                            let bit_const = FlatExpr::BitVecConst {
                                value: 1u64 << bit_idx,
                                width,
                            };
                            let member_guard = FlatExpr::Binary {
                                op: FlatBinOp::Neq,
                                lhs: Box::new(FlatExpr::Binary {
                                    op: FlatBinOp::BitAnd,
                                    lhs: Box::new(mask_expr.clone()),
                                    rhs: Box::new(bit_const),
                                    width,
                                }),
                                rhs: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                                width: 1,
                            };
                            let mut branch_p = partials.clone();
                            for p in &mut branch_p {
                                p.guard = and_expr(p.guard.clone(), member_guard.clone());
                            }
                            let mut child_env = env.clone();
                            child_env.insert(var.to_string(), EnvVal::ModelElem(elem.clone()));
                            out.extend(self.lower_action_expr(body, &child_env, branch_p)?);
                        }
                        Ok(out)
                    }
                    _ => Err(format!("Unsupported dynamic domain {:?}", other_dom)),
                }
            }
        }
    }

    fn try_expand_static_set(&self, expr: &Expr) -> Option<Vec<String>> {
        self.try_expand_static_set_with_env(expr, &BTreeMap::new())
    }

    fn try_expand_static_set_with_env(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<Vec<String>> {
        match expr {
            Expr::Ident(name) => {
                if let Some(EnvVal::BitSetMask { mask, universe }) = env.get(name) {
                    let elems: Vec<String> = universe
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| (*mask >> i) & 1 != 0)
                        .map(|(_, s)| s.clone())
                        .collect();
                    return Some(elems);
                }
                if let Some(EnvVal::Expr(e)) = env.get(name) {
                    let mut next_env = env.clone();
                    next_env.remove(name);
                    return self.try_expand_static_set_with_env(e, &next_env);
                }
                if let Some(EnvVal::LocalOp(d)) = env.get(name) {
                    if d.params.is_empty() {
                        let mut next_env = env.clone();
                        next_env.remove(name);
                        return self.try_expand_static_set_with_env(&d.body, &next_env);
                    }
                }
                if let Some(elems) = self.finite_sets.get(name) {
                    return Some(elems.clone());
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.try_expand_static_set_with_env(&def.body, env);
                    }
                }
                None
            }
            Expr::Domain(inner) => match self.resolve_static_layout(inner, env) {
                Some(VarLayout::Map { domain, .. }) => Some(domain),
                Some(VarLayout::Seq { max_len, .. }) => {
                    Some((1..=max_len).map(|i| i.to_string()).collect())
                }
                _ => None,
            },
            Expr::Range { lo, hi } => {
                let eval_bound = |e: &Expr| -> Option<u64> {
                    if let Some(v) = eval_const_u64(e, &self.constants) {
                        return Some(v);
                    }
                    if let Ok(FlatExpr::BitVecConst { value, .. }) =
                        self.lower_value_expr(e, env, None, false)
                    {
                        return Some(value);
                    }
                    None
                };
                let l = eval_bound(lo)?;
                let h = eval_bound(hi)?;
                if h >= l && (h - l) <= 64 {
                    Some((l..=h).map(|x| x.to_string()).collect())
                } else {
                    None
                }
            }
            Expr::SetFilter { var, domain, pred } => {
                let dom_elems = self.try_expand_static_set_with_env(domain, env)?;
                let mut out = Vec::new();
                for e in dom_elems {
                    let mut child_env = env.clone();
                    child_env.insert(var.clone(), EnvVal::ModelElem(e.clone()));
                    match self.lower_value_expr(pred, &child_env, None, false) {
                        Ok(FlatExpr::BoolConst(true)) => out.push(e),
                        Ok(FlatExpr::BoolConst(false)) => {}
                        _ => return None,
                    }
                }
                Some(out)
            }
            Expr::SetEnum(elems) => {
                let mut out = Vec::new();
                for e in elems {
                    if let Some(st) = self.try_resolve_static_elem(e, env) {
                        out.push(st);
                    } else {
                        match e {
                            Expr::Str(s) => out.push(s.clone()),
                            Expr::Int(v) => out.push(v.to_string()),
                            Expr::Ident(s) => out.push(s.clone()),
                            _ => return None,
                        }
                    }
                }
                Some(out)
            }
            Expr::Binary {
                op: BinOp::SetCup,
                lhs,
                rhs,
            } => {
                let mut l = self.try_expand_static_set_with_env(lhs, env)?;
                let r = self.try_expand_static_set_with_env(rhs, env)?;
                for x in r {
                    if !l.contains(&x) {
                        l.push(x);
                    }
                }
                Some(l)
            }
            Expr::Binary {
                op: BinOp::SetMinus,
                lhs,
                rhs,
            } => {
                let l = self.try_expand_static_set_with_env(lhs, env)?;
                let r = self.try_expand_static_set_with_env(rhs, env)?;
                Some(l.into_iter().filter(|x| !r.contains(x)).collect())
            }
            _ => None,
        }
    }

    fn lower_exists_subset(
        &mut self,
        var: &str,
        inner: &Expr,
        non_empty_only: bool,
        body: &Expr,
        env: &BTreeMap<String, EnvVal>,
        partials: Vec<PartialAction>,
    ) -> Result<Vec<PartialAction>, String> {
        let univ = match self.infer_set_expr_type(inner, env) {
            Some(ScalarType::BitSet(u)) => u,
            _ => self.default_universe.clone(),
        };
        let width = (univ.len() as u32).max(1);
        if univ.len() > 6 {
            return Err(format!(
                "SUBSET over universe of size {} is too large to unroll",
                univ.len()
            ));
        }
        let inner_mask_opt = match inner {
            Expr::Ident(name) if self.finite_sets.contains_key(name) => None,
            other => Some(self.lower_value_expr(other, env, None, false)?),
        };
        let start_mask: u64 = if non_empty_only { 1 } else { 0 };
        let limit: u64 = 1u64 << univ.len();
        let mut out = Vec::new();
        for mask in start_mask..limit {
            let mut branch_p = partials.clone();
            if let Some(ref im) = inner_mask_opt {
                let sub_guard = FlatExpr::Binary {
                    op: FlatBinOp::Eq,
                    lhs: Box::new(FlatExpr::Binary {
                        op: FlatBinOp::BitAnd,
                        lhs: Box::new(FlatExpr::BitVecConst { value: mask, width }),
                        rhs: Box::new(FlatExpr::BitNot {
                            expr: Box::new(im.clone()),
                            width,
                        }),
                        width,
                    }),
                    rhs: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                    width: 1,
                };
                for p in &mut branch_p {
                    p.guard = and_expr(p.guard.clone(), sub_guard.clone());
                }
            }
            let mut child_env = env.clone();
            child_env.insert(
                var.to_string(),
                EnvVal::BitSetMask {
                    mask,
                    universe: univ.clone(),
                },
            );
            out.extend(self.lower_action_expr(body, &child_env, branch_p)?);
        }
        Ok(out)
    }

    fn resolve_primed_lhs(&self, lhs: &Expr, env: &BTreeMap<String, EnvVal>) -> Option<String> {
        match lhs {
            Expr::Prime(v) => Some(v.clone()),
            Expr::Ident(name) => match env.get(name) {
                Some(EnvVal::PrimedVarRef(v)) => Some(v.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    fn apply_primed_update(
        &self,
        var_name: &str,
        rhs: &Expr,
        env: &BTreeMap<String, EnvVal>,
        updates: &mut BTreeMap<usize, FlatExpr>,
    ) -> Result<(), String> {
        let layout = self
            .layouts
            .get(var_name)
            .ok_or_else(|| format!("Unknown variable '{}' in primed update", var_name))?
            .clone();

        let val = self.lower_layout_expr(rhs, &layout, env, true)?;
        let resolved_val = substitute_layout_next_vars(&val, updates);
        self.write_layout_updates(&layout, &resolved_val, updates);
        Ok(())
    }

    fn write_layout_updates(
        &self,
        layout: &VarLayout,
        val: &LayoutVal,
        updates: &mut BTreeMap<usize, FlatExpr>,
    ) {
        match (layout, val) {
            (VarLayout::Scalar(id), LayoutVal::Scalar(fe)) => {
                if !matches!(fe, FlatExpr::Var(v) if *v == *id) {
                    updates.insert(*id, fe.clone());
                }
            }
            (VarLayout::Record(lfields), LayoutVal::Record(vfields)) => {
                for (k, sub_l) in lfields {
                    if let Some(sub_v) = vfields.get(k) {
                        self.write_layout_updates(sub_l, sub_v, updates);
                    }
                }
            }
            (VarLayout::Map { slots: lslots, .. }, LayoutVal::Map { slots: vslots, .. }) => {
                for (k, sub_l) in lslots {
                    if let Some(sub_v) = vslots.get(k) {
                        self.write_layout_updates(sub_l, sub_v, updates);
                    }
                }
            }
            (
                VarLayout::Seq {
                    len_var,
                    elems: lelems,
                    ..
                },
                LayoutVal::Seq { len, elems: velems },
            ) => {
                if !matches!(len, FlatExpr::Var(v) if *v == *len_var) {
                    updates.insert(*len_var, len.clone());
                }
                for (sub_l, sub_v) in lelems.iter().zip(velems.iter()) {
                    self.write_layout_updates(sub_l, sub_v, updates);
                }
            }
            (VarLayout::TaggedRecordSet { variants }, LayoutVal::TaggedRecordSet { slot_vals }) => {
                for (variant, vals) in variants.iter().zip(slot_vals.iter()) {
                    for (&vid, fe) in variant.slot_vars.iter().zip(vals.iter()) {
                        if !matches!(fe, FlatExpr::Var(v) if *v == vid) {
                            updates.insert(vid, fe.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // ==================== UNIFIED RECURSIVE AGGREGATE LOWERING ====================

    fn lower_layout_expr(
        &self,
        expr: &Expr,
        template: &VarLayout,
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<LayoutVal, String> {
        if let VarLayout::Scalar(slot_id) = template {
            let expected_ty = &self.vars[*slot_id].ty;
            let fe =
                self.lower_value_expr_with_hint(expr, env, None, allow_next, Some(expected_ty))?;
            return Ok(LayoutVal::Scalar(fe));
        }

        if let VarLayout::TaggedRecordSet { variants } = template {
            match expr {
                Expr::SetEnum(elems) if elems.is_empty() => {
                    return Ok(LayoutVal::TaggedRecordSet {
                        slot_vals: variants
                            .iter()
                            .map(|v| vec![FlatExpr::BoolConst(false); v.slot_vars.len()])
                            .collect(),
                    });
                }
                Expr::Binary {
                    op: op @ (BinOp::SetCup | BinOp::SetMinus),
                    lhs,
                    rhs,
                } => {
                    let is_insert = *op == BinOp::SetCup;
                    let base = self.lower_layout_expr(lhs, template, env, allow_next)?;
                    let LayoutVal::TaggedRecordSet { mut slot_vals } = base else {
                        return Err(format!(
                            "Expected tagged record set on LHS of {:?}: {:?}",
                            op, lhs
                        ));
                    };
                    match rhs.as_ref() {
                        Expr::SetEnum(items) => {
                            for item in items {
                                self.lower_tagged_record_update(
                                    variants,
                                    &mut slot_vals,
                                    item,
                                    env,
                                    allow_next,
                                    is_insert,
                                )?;
                            }
                        }
                        other => {
                            let r_val = self.lower_layout_expr(other, template, env, allow_next)?;
                            if let LayoutVal::TaggedRecordSet { slot_vals: r_slots } = r_val {
                                for (lv, rv) in slot_vals.iter_mut().zip(r_slots.iter()) {
                                    for (lslot, rslot) in lv.iter_mut().zip(rv.iter()) {
                                        *lslot = if is_insert {
                                            or_expr(lslot.clone(), rslot.clone())
                                        } else {
                                            and_expr(lslot.clone(), not_expr(rslot.clone()))
                                        };
                                    }
                                }
                            } else {
                                return Err(format!(
                                    "Unsupported RHS of tagged record set {:?}: {:?}",
                                    op, other
                                ));
                            }
                        }
                    }
                    return Ok(LayoutVal::TaggedRecordSet { slot_vals });
                }
                _ => {}
            }
        }

        match expr {
            Expr::Ident(name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(name) {
                    return self.lower_layout_expr(&d.body, template, env, allow_next);
                }
                if let Some(EnvVal::Expr(e)) = env.get(name) {
                    return self.lower_layout_expr(e, template, env, allow_next);
                }
                if let Some(EnvVal::FlatVal { expr, .. }) = env.get(name) {
                    return Ok(LayoutVal::Scalar(expr.clone()));
                }
                if let Some(EnvVal::VarRef(v)) = env.get(name) {
                    if let Some(l) = self.layouts.get(v) {
                        return Ok(l.to_val(false));
                    }
                }
                if let Some(l) = self.layouts.get(name) {
                    return Ok(l.to_val(false));
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.lower_layout_expr(&def.body, template, env, allow_next);
                    }
                }
                Err(format!("Unknown aggregate expression '{}'", name))
            }

            Expr::Prime(name) if allow_next => {
                if let Some(l) = self.layouts.get(name) {
                    return Ok(l.to_val(true));
                }
                Err(format!("Unknown primed aggregate '{}'", name))
            }

            Expr::Binary {
                op: BinOp::SeqConcat,
                lhs,
                rhs,
            } => {
                if matches!(template, VarLayout::Seq { .. }) {
                    if let Expr::Tuple(items) = rhs.as_ref() {
                        let mut cur_expr = (**lhs).clone();
                        for item in items {
                            cur_expr = Expr::Call {
                                name: "Append".to_string(),
                                args: vec![cur_expr, item.clone()],
                            };
                        }
                        return self.lower_layout_expr(&cur_expr, template, env, allow_next);
                    }
                }
                Err(format!(
                    "Unsupported sequence concatenation in aggregate expression: {:?}",
                    expr
                ))
            }

            Expr::Call { name, args } => {
                // Bounded Sequence built-ins: Append(s, elem), Tail(s)
                if name == "Append" && args.len() == 2 {
                    if let VarLayout::Seq { max_len, elems, .. } = template {
                        let base = self.lower_layout_expr(&args[0], template, env, allow_next)?;
                        let new_elem =
                            self.lower_layout_expr(&args[1], &elems[0], env, allow_next)?;
                        if let LayoutVal::Seq {
                            len: old_len,
                            elems: old_elems,
                        } = base
                        {
                            let iw = self.opts.int_width;
                            let next_len = FlatExpr::Binary {
                                op: FlatBinOp::Add,
                                lhs: Box::new(old_len.clone()),
                                rhs: Box::new(FlatExpr::BitVecConst {
                                    value: 1,
                                    width: iw,
                                }),
                                width: iw,
                            };
                            let mut next_elems = Vec::with_capacity(*max_len);
                            for (i, old_e) in old_elems.iter().enumerate() {
                                let cond = FlatExpr::Binary {
                                    op: FlatBinOp::Eq,
                                    lhs: Box::new(old_len.clone()),
                                    rhs: Box::new(FlatExpr::BitVecConst {
                                        value: i as u64,
                                        width: iw,
                                    }),
                                    width: 1,
                                };
                                next_elems.push(self.layout_val_ite(&cond, &new_elem, old_e));
                            }
                            return Ok(LayoutVal::Seq {
                                len: next_len,
                                elems: next_elems,
                            });
                        }
                    }
                }
                if name == "Tail" && args.len() == 1 {
                    if let VarLayout::Seq { max_len, elems, .. } = template {
                        let iw = self.opts.int_width;
                        // Unwrap local LET alias (e.g. `LET s == Append(seq, x) IN Tail(s)`) so
                        // `Tail(Append(seq, elem))` preserves `elem` at full `max_len` capacity.
                        let unwrapped_arg = match &args[0] {
                            Expr::Ident(n) => match env.get(n) {
                                Some(EnvVal::LocalOp(d)) if d.params.is_empty() => &d.body,
                                Some(EnvVal::Expr(e)) => e,
                                _ => &args[0],
                            },
                            other => other,
                        };
                        if let Expr::Call {
                            name: inner_name,
                            args: inner_args,
                        } = unwrapped_arg
                        {
                            if inner_name == "Append" && inner_args.len() == 2 {
                                let base = self.lower_layout_expr(
                                    &inner_args[0],
                                    template,
                                    env,
                                    allow_next,
                                )?;
                                let new_elem = self.lower_layout_expr(
                                    &inner_args[1],
                                    &elems[0],
                                    env,
                                    allow_next,
                                )?;
                                if let LayoutVal::Seq {
                                    len: old_len,
                                    elems: old_elems,
                                } = base
                                {
                                    let mut next_elems = Vec::with_capacity(*max_len);
                                    for (i, elem_layout) in elems.iter().enumerate().take(*max_len)
                                    {
                                        let zero_i = zero_layout_val(elem_layout, &self.vars);
                                        let is_appended = FlatExpr::Binary {
                                            op: FlatBinOp::Eq,
                                            lhs: Box::new(old_len.clone()),
                                            rhs: Box::new(FlatExpr::BitVecConst {
                                                value: (i + 1) as u64,
                                                width: iw,
                                            }),
                                            width: 1,
                                        };
                                        let shifted_or_zero = if let Some(next_old) =
                                            old_elems.get(i + 1)
                                        {
                                            let keep_shifted = FlatExpr::Binary {
                                                op: FlatBinOp::Ugt,
                                                lhs: Box::new(old_len.clone()),
                                                rhs: Box::new(FlatExpr::BitVecConst {
                                                    value: (i + 1) as u64,
                                                    width: iw,
                                                }),
                                                width: 1,
                                            };
                                            self.layout_val_ite(&keep_shifted, next_old, &zero_i)
                                        } else {
                                            zero_i
                                        };
                                        next_elems.push(self.layout_val_ite(
                                            &is_appended,
                                            &new_elem,
                                            &shifted_or_zero,
                                        ));
                                    }
                                    return Ok(LayoutVal::Seq {
                                        len: old_len,
                                        elems: next_elems,
                                    });
                                }
                            }
                        }
                        let base = self.lower_layout_expr(&args[0], template, env, allow_next)?;
                        if let LayoutVal::Seq {
                            len: old_len,
                            elems: old_elems,
                        } = base
                        {
                            let next_len = FlatExpr::Binary {
                                op: FlatBinOp::Sub,
                                lhs: Box::new(old_len),
                                rhs: Box::new(FlatExpr::BitVecConst {
                                    value: 1,
                                    width: iw,
                                }),
                                width: iw,
                            };
                            let mut next_elems = Vec::with_capacity(*max_len);
                            for (i, elem_layout) in elems.iter().enumerate().take(*max_len) {
                                let zero_i = zero_layout_val(elem_layout, &self.vars);
                                if let Some(next_old) = old_elems.get(i + 1) {
                                    let in_bounds = FlatExpr::Binary {
                                        op: FlatBinOp::Ult,
                                        lhs: Box::new(FlatExpr::BitVecConst {
                                            value: i as u64,
                                            width: iw,
                                        }),
                                        rhs: Box::new(next_len.clone()),
                                        width: 1,
                                    };
                                    next_elems
                                        .push(self.layout_val_ite(&in_bounds, next_old, &zero_i));
                                } else {
                                    next_elems.push(zero_i);
                                }
                            }
                            return Ok(LayoutVal::Seq {
                                len: next_len,
                                elems: next_elems,
                            });
                        }
                    }
                }
                if name == "Head" && args.len() == 1 {
                    if let Some(seq_layout) = self.resolve_static_layout(&args[0], env) {
                        let seq_val =
                            self.lower_layout_expr(&args[0], &seq_layout, env, allow_next)?;
                        if let LayoutVal::Seq { elems, .. } = seq_val {
                            if let Some(first) = elems.into_iter().next() {
                                return Ok(first);
                            }
                        }
                    }
                }
                // User-defined operator returning an aggregate (e.g. `Ended("used")`)
                let op_def = if let Some(EnvVal::LocalOp(d)) = env.get(name).cloned() {
                    d
                } else {
                    (*self
                        .defs
                        .get(name)
                        .ok_or_else(|| format!("Unknown operator '{}'", name))?)
                    .clone()
                };
                if op_def.params.len() != args.len() {
                    return Err(format!(
                        "Operator '{}' expects {} args, got {}",
                        name,
                        op_def.params.len(),
                        args.len()
                    ));
                }
                let mut child_env = env.clone();
                for (p, a) in op_def.params.iter().zip(args.iter()) {
                    if let Some(elem) = self.try_resolve_static_elem(a, env) {
                        child_env.insert(p.clone(), EnvVal::ModelElem(elem));
                    } else if let Expr::Str(s) = a {
                        child_env.insert(p.clone(), EnvVal::StrVal(s.clone()));
                    } else {
                        child_env.insert(p.clone(), EnvVal::Expr(a.clone()));
                    }
                }
                self.lower_layout_expr(&op_def.body, template, &child_env, allow_next)
            }

            Expr::Record(fields) => {
                let lfields = match template {
                    VarLayout::Record(f) => f,
                    _ => return Err("Record literal used for non-record layout".to_string()),
                };
                let mut out = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let sub_t = lfields
                        .get(fname)
                        .ok_or_else(|| format!("Unexpected record field '{}'", fname))?;
                    let sub_v = self.lower_layout_expr(fexpr, sub_t, env, allow_next)?;
                    out.insert(fname.clone(), sub_v);
                }
                Ok(LayoutVal::Record(out))
            }

            Expr::Tuple(elems) if elems.is_empty() => {
                if let VarLayout::Seq { elems: lelems, .. } = template {
                    let iw = self.opts.int_width;
                    let zero_elems: Vec<LayoutVal> = lelems
                        .iter()
                        .map(|l| zero_layout_val(l, &self.vars))
                        .collect();
                    return Ok(LayoutVal::Seq {
                        len: FlatExpr::BitVecConst {
                            value: 0,
                            width: iw,
                        },
                        elems: zero_elems,
                    });
                }
                Err("Empty tuple literal used for non-sequence layout".to_string())
            }

            Expr::Tuple(elems) if !elems.is_empty() => {
                let lfields = match template {
                    VarLayout::Record(f) => f,
                    _ => return Err("Tuple literal used for non-tuple/record layout".to_string()),
                };
                let mut out = BTreeMap::new();
                for (idx, e) in elems.iter().enumerate() {
                    let fname = (idx + 1).to_string();
                    let sub_t = lfields
                        .get(&fname)
                        .ok_or_else(|| format!("Unexpected tuple index '{}'", fname))?;
                    let sub_v = self.lower_layout_expr(e, sub_t, env, allow_next)?;
                    out.insert(fname, sub_v);
                }
                Ok(LayoutVal::Record(out))
            }

            Expr::FuncConstruct { var, body, .. } => {
                let (domain, lslots) = match template {
                    VarLayout::Map { domain, slots } => (domain, slots),
                    _ => return Err("Function construct used for non-map layout".to_string()),
                };
                let mut out = BTreeMap::new();
                for elem in domain {
                    let mut child_env = env.clone();
                    child_env.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
                    let sub_t = lslots.get(elem).unwrap();
                    let sub_v = self.lower_layout_expr(body, sub_t, &child_env, allow_next)?;
                    out.insert(elem.clone(), sub_v);
                }
                Ok(LayoutVal::Map {
                    domain: domain.clone(),
                    slots: out,
                })
            }

            Expr::FuncApp { func, arg } => {
                // Selecting a sub-aggregate from a Map or Seq (e.g. `chan[v][a]`, `rows[i]`, `nonces[i]`)
                if let Some(parent_layout) = self.resolve_static_layout(func, env) {
                    let parent_val =
                        self.lower_layout_expr(func, &parent_layout, env, allow_next)?;
                    return self.index_layout_val(&parent_val, arg, env, allow_next);
                }
                Err(format!("Unsupported aggregate index: {:?}", expr))
            }

            Expr::FieldAccess { base, field } => {
                if let Some(parent_layout) = self.resolve_static_layout(base, env) {
                    let parent_val =
                        self.lower_layout_expr(base, &parent_layout, env, allow_next)?;
                    if let LayoutVal::Record(mut fields) = parent_val {
                        return fields
                            .remove(field)
                            .ok_or_else(|| format!("Record has no field '{}'", field));
                    }
                }
                Err(format!("Unsupported aggregate field access: {:?}", expr))
            }

            Expr::FuncExcept { base, updates } => {
                let mut cur = self.lower_layout_expr(base, template, env, allow_next)?;
                for (steps, val_expr) in updates {
                    cur =
                        self.apply_except_steps(&cur, template, steps, val_expr, env, allow_next)?;
                }
                Ok(cur)
            }

            Expr::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = self.lower_value_expr(cond, env, None, allow_next)?;
                if let FlatExpr::BoolConst(b) = c {
                    return if b {
                        self.lower_layout_expr(then_br, template, env, allow_next)
                    } else {
                        self.lower_layout_expr(else_br, template, env, allow_next)
                    };
                }
                let t = self.lower_layout_expr(then_br, template, env, allow_next)?;
                let e = self.lower_layout_expr(else_br, template, env, allow_next)?;
                Ok(self.layout_val_ite(&c, &t, &e))
            }

            Expr::Let { defs, body } => {
                let mut child_env = env.clone();
                for d in defs {
                    child_env.insert(d.name.clone(), EnvVal::LocalOp(d.clone()));
                }
                self.lower_layout_expr(body, template, &child_env, allow_next)
            }

            other => Err(format!("Unsupported aggregate expression: {:?}", other)),
        }
    }

    fn index_layout_val(
        &self,
        parent: &LayoutVal,
        arg: &Expr,
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<LayoutVal, String> {
        match parent {
            LayoutVal::Record(fields) => {
                if let Some(elem) = self.try_resolve_static_elem(arg, env) {
                    if let Some(v) = fields.get(&elem) {
                        return Ok(v.clone());
                    }
                }
                if let Ok(FlatExpr::BitVecConst { value: idx, .. }) =
                    self.lower_value_expr(arg, env, None, allow_next)
                {
                    let key = idx.to_string();
                    if let Some(v) = fields.get(&key) {
                        return Ok(v.clone());
                    }
                }
                Err(format!("Tuple/record index {:?} not found", arg))
            }
            LayoutVal::Map { domain, slots } => {
                if let Some(elem) = self.try_resolve_static_elem(arg, env) {
                    return slots
                        .get(&elem)
                        .cloned()
                        .ok_or_else(|| format!("Element '{}' not in map domain", elem));
                }
                let idx_flat = self.lower_value_expr(arg, env, None, allow_next)?;
                let idx_w = idx_flat.width(&self.vars, &self.inputs);
                let mut acc = slots.get(domain.last().unwrap()).unwrap().clone();
                for elem in domain[..domain.len() - 1].iter().rev() {
                    let elem_val = self.elem_to_u64(elem)?;
                    let cond = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(idx_flat.clone()),
                        rhs: Box::new(FlatExpr::BitVecConst {
                            value: elem_val,
                            width: idx_w,
                        }),
                        width: 1,
                    };
                    acc = self.layout_val_ite(&cond, slots.get(elem).unwrap(), &acc);
                }
                Ok(acc)
            }
            LayoutVal::Seq { elems, .. } => {
                if let Some(elem_str) = self.try_resolve_static_elem(arg, env) {
                    if let Ok(idx) = elem_str.parse::<usize>() {
                        if idx >= 1 && idx <= elems.len() {
                            return Ok(elems[idx - 1].clone());
                        }
                    }
                }
                let idx_flat = self.lower_value_expr(arg, env, None, allow_next)?;
                let idx_w = idx_flat.width(&self.vars, &self.inputs);
                let mut acc = elems.last().unwrap().clone();
                for i in (0..elems.len().saturating_sub(1)).rev() {
                    let cond = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(idx_flat.clone()),
                        rhs: Box::new(FlatExpr::BitVecConst {
                            value: (i + 1) as u64,
                            width: idx_w,
                        }),
                        width: 1,
                    };
                    acc = self.layout_val_ite(&cond, &elems[i], &acc);
                }
                Ok(acc)
            }
            _ => Err("Attempted to index non-map/non-seq value".to_string()),
        }
    }

    fn apply_except_steps(
        &self,
        cur: &LayoutVal,
        template: &VarLayout,
        steps: &[ExceptStep],
        val_expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<LayoutVal, String> {
        if steps.is_empty() {
            return match (cur, template) {
                (LayoutVal::Scalar(old_fe), VarLayout::Scalar(slot_id)) => {
                    let expected_ty = &self.vars[*slot_id].ty;
                    let new_fe = self.lower_value_expr_with_hint(
                        val_expr,
                        env,
                        Some(old_fe),
                        allow_next,
                        Some(expected_ty),
                    )?;
                    Ok(LayoutVal::Scalar(new_fe))
                }
                _ => {
                    if matches!(val_expr, Expr::At) {
                        return Ok(cur.clone());
                    }
                    if let Expr::FuncExcept { base, updates } = val_expr {
                        if matches!(base.as_ref(), Expr::At) {
                            let mut next = cur.clone();
                            for (u_steps, u_val) in updates {
                                next = self.apply_except_steps(
                                    &next, template, u_steps, u_val, env, allow_next,
                                )?;
                            }
                            return Ok(next);
                        }
                    }
                    self.lower_layout_expr(val_expr, template, env, allow_next)
                }
            };
        }

        match (&steps[0], cur, template) {
            (ExceptStep::Field(fname), LayoutVal::Record(vfields), VarLayout::Record(lfields)) => {
                let mut next_fields = vfields.clone();
                let old_sub = vfields
                    .get(fname)
                    .ok_or_else(|| format!("Record EXCEPT: unknown field '{}'", fname))?;
                let sub_t = lfields.get(fname).unwrap();
                let new_sub = self.apply_except_steps(
                    old_sub,
                    sub_t,
                    &steps[1..],
                    val_expr,
                    env,
                    allow_next,
                )?;
                next_fields.insert(fname.clone(), new_sub);
                Ok(LayoutVal::Record(next_fields))
            }
            (
                ExceptStep::Index(key_expr),
                LayoutVal::Map { domain, slots },
                VarLayout::Map { slots: lslots, .. },
            ) => {
                let mut next_slots = slots.clone();
                if let Some(elem) = self.try_resolve_static_elem(key_expr, env) {
                    let old_sub = slots
                        .get(&elem)
                        .ok_or_else(|| format!("Map EXCEPT: key '{}' not in domain", elem))?;
                    let sub_t = lslots.get(&elem).unwrap();
                    let new_sub = self.apply_except_steps(
                        old_sub,
                        sub_t,
                        &steps[1..],
                        val_expr,
                        env,
                        allow_next,
                    )?;
                    next_slots.insert(elem, new_sub);
                } else {
                    let idx_flat = self.lower_value_expr(key_expr, env, None, allow_next)?;
                    let idx_w = idx_flat.width(&self.vars, &self.inputs);
                    for elem in domain {
                        let elem_val = self.elem_to_u64(elem)?;
                        let old_sub = slots.get(elem).unwrap();
                        let sub_t = lslots.get(elem).unwrap();
                        let updated_sub = self.apply_except_steps(
                            old_sub,
                            sub_t,
                            &steps[1..],
                            val_expr,
                            env,
                            allow_next,
                        )?;
                        let cond = FlatExpr::Binary {
                            op: FlatBinOp::Eq,
                            lhs: Box::new(idx_flat.clone()),
                            rhs: Box::new(FlatExpr::BitVecConst {
                                value: elem_val,
                                width: idx_w,
                            }),
                            width: 1,
                        };
                        next_slots.insert(
                            elem.clone(),
                            self.layout_val_ite(&cond, &updated_sub, old_sub),
                        );
                    }
                }
                Ok(LayoutVal::Map {
                    domain: domain.clone(),
                    slots: next_slots,
                })
            }
            (
                ExceptStep::Index(key_expr),
                LayoutVal::Seq { len, elems },
                VarLayout::Seq { elems: lelems, .. },
            ) => {
                let mut next_elems = elems.clone();
                if let Some(elem_str) = self.try_resolve_static_elem(key_expr, env) {
                    if let Ok(idx) = elem_str.parse::<usize>() {
                        if idx >= 1 && idx <= elems.len() {
                            next_elems[idx - 1] = self.apply_except_steps(
                                &elems[idx - 1],
                                &lelems[idx - 1],
                                &steps[1..],
                                val_expr,
                                env,
                                allow_next,
                            )?;
                            return Ok(LayoutVal::Seq {
                                len: len.clone(),
                                elems: next_elems,
                            });
                        }
                    }
                }
                let idx_flat = self.lower_value_expr(key_expr, env, None, allow_next)?;
                let idx_w = idx_flat.width(&self.vars, &self.inputs);
                for i in 0..elems.len() {
                    let updated_sub = self.apply_except_steps(
                        &elems[i],
                        &lelems[i],
                        &steps[1..],
                        val_expr,
                        env,
                        allow_next,
                    )?;
                    let cond = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(idx_flat.clone()),
                        rhs: Box::new(FlatExpr::BitVecConst {
                            value: (i + 1) as u64,
                            width: idx_w,
                        }),
                        width: 1,
                    };
                    next_elems[i] = self.layout_val_ite(&cond, &updated_sub, &elems[i]);
                }
                Ok(LayoutVal::Seq {
                    len: len.clone(),
                    elems: next_elems,
                })
            }
            (step, _, _) => Err(format!(
                "Mismatched EXCEPT step {:?} for target layout",
                step
            )),
        }
    }

    fn layout_val_ite(&self, cond: &FlatExpr, t: &LayoutVal, e: &LayoutVal) -> LayoutVal {
        match (t, e) {
            (LayoutVal::Scalar(tv), LayoutVal::Scalar(ev)) => {
                let w = tv.width(&self.vars, &self.inputs);
                LayoutVal::Scalar(FlatExpr::Ite {
                    cond: Box::new(cond.clone()),
                    then_br: Box::new(tv.clone()),
                    else_br: Box::new(ev.clone()),
                    width: w,
                })
            }
            (LayoutVal::Record(tf), LayoutVal::Record(ef)) => LayoutVal::Record(
                tf.iter()
                    .map(|(k, tv)| (k.clone(), self.layout_val_ite(cond, tv, ef.get(k).unwrap())))
                    .collect(),
            ),
            (LayoutVal::Map { domain, slots: ts }, LayoutVal::Map { slots: es, .. }) => {
                LayoutVal::Map {
                    domain: domain.clone(),
                    slots: ts
                        .iter()
                        .map(|(k, tv)| {
                            (k.clone(), self.layout_val_ite(cond, tv, es.get(k).unwrap()))
                        })
                        .collect(),
                }
            }
            (LayoutVal::Seq { len: tl, elems: te }, LayoutVal::Seq { len: el, elems: ee }) => {
                let lw = tl.width(&self.vars, &self.inputs);
                LayoutVal::Seq {
                    len: FlatExpr::Ite {
                        cond: Box::new(cond.clone()),
                        then_br: Box::new(tl.clone()),
                        else_br: Box::new(el.clone()),
                        width: lw,
                    },
                    elems: te
                        .iter()
                        .zip(ee.iter())
                        .map(|(a, b)| self.layout_val_ite(cond, a, b))
                        .collect(),
                }
            }
            (
                LayoutVal::TaggedRecordSet { slot_vals: ts },
                LayoutVal::TaggedRecordSet { slot_vals: es },
            ) => LayoutVal::TaggedRecordSet {
                slot_vals: ts
                    .iter()
                    .zip(es.iter())
                    .map(|(tv, ev)| {
                        tv.iter()
                            .zip(ev.iter())
                            .map(|(a, b)| FlatExpr::Ite {
                                cond: Box::new(cond.clone()),
                                then_br: Box::new(a.clone()),
                                else_br: Box::new(b.clone()),
                                width: 1,
                            })
                            .collect()
                    })
                    .collect(),
            },
            _ => t.clone(),
        }
    }

    fn layout_val_eq(&self, a: &LayoutVal, b: &LayoutVal) -> FlatExpr {
        match (a, b) {
            (LayoutVal::Scalar(av), LayoutVal::Scalar(bv)) => FlatExpr::Binary {
                op: FlatBinOp::Eq,
                lhs: Box::new(av.clone()),
                rhs: Box::new(bv.clone()),
                width: 1,
            },
            (LayoutVal::Record(af), LayoutVal::Record(bf)) => {
                let mut acc = FlatExpr::BoolConst(true);
                for (k, av) in af {
                    if let Some(bv) = bf.get(k) {
                        acc = and_expr(acc, self.layout_val_eq(av, bv));
                    }
                }
                acc
            }
            (LayoutVal::Map { slots: aslots, .. }, LayoutVal::Map { slots: bslots, .. }) => {
                let mut acc = FlatExpr::BoolConst(true);
                for (k, av) in aslots {
                    if let Some(bv) = bslots.get(k) {
                        acc = and_expr(acc, self.layout_val_eq(av, bv));
                    }
                }
                acc
            }
            (LayoutVal::Seq { len: al, elems: ae }, LayoutVal::Seq { len: bl, elems: be }) => {
                let mut acc = FlatExpr::Binary {
                    op: FlatBinOp::Eq,
                    lhs: Box::new(al.clone()),
                    rhs: Box::new(bl.clone()),
                    width: 1,
                };
                for (x, y) in ae.iter().zip(be.iter()) {
                    acc = and_expr(acc, self.layout_val_eq(x, y));
                }
                acc
            }
            (
                LayoutVal::TaggedRecordSet { slot_vals: a_s },
                LayoutVal::TaggedRecordSet { slot_vals: b_s },
            ) => {
                let mut acc = FlatExpr::BoolConst(true);
                for (av, bv) in a_s.iter().zip(b_s.iter()) {
                    for (x, y) in av.iter().zip(bv.iter()) {
                        let eq = FlatExpr::Binary {
                            op: FlatBinOp::Eq,
                            lhs: Box::new(x.clone()),
                            rhs: Box::new(y.clone()),
                            width: 1,
                        };
                        acc = and_expr(acc, eq);
                    }
                }
                acc
            }
            _ => FlatExpr::BoolConst(false),
        }
    }

    fn elem_to_u64(&self, elem: &str) -> Result<u64, String> {
        if let Ok(n) = elem.parse::<u64>() {
            Ok(n)
        } else if let Some(idx) = self.enum_ty.enum_index(elem) {
            Ok(idx)
        } else {
            Err(format!(
                "Element '{}' cannot be encoded as integer or enum",
                elem
            ))
        }
    }

    fn try_resolve_static_elem(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<String> {
        match expr {
            Expr::Int(v) => Some(v.to_string()),
            Expr::Unary {
                op: UnOp::Neg,
                expr: inner,
            } => self
                .try_resolve_static_elem(inner, env)
                .and_then(|s| s.parse::<i128>().ok())
                .map(|v| (-v).to_string()),
            Expr::Binary {
                op: BinOp::SeqConcat,
                lhs,
                rhs,
            } => {
                let a = self.try_resolve_static_elem(lhs, env)?;
                let b = self.try_resolve_static_elem(rhs, env)?;
                Some(format!("{}{}", a, b))
            }
            Expr::Binary {
                op:
                    op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow),
                lhs,
                rhs,
            } => {
                let a = self
                    .try_resolve_static_elem(lhs, env)?
                    .parse::<i128>()
                    .ok()?;
                let b = self
                    .try_resolve_static_elem(rhs, env)?
                    .parse::<i128>()
                    .ok()?;
                let res = match op {
                    BinOp::Add => a.checked_add(b)?,
                    BinOp::Sub => a.checked_sub(b)?,
                    BinOp::Mul => a.checked_mul(b)?,
                    BinOp::Pow => {
                        let exp = u32::try_from(b).ok()?;
                        a.checked_pow(exp)?
                    }
                    BinOp::Div => {
                        if b == 0 {
                            return None;
                        }
                        a.div_euclid(b)
                    }
                    BinOp::Mod => {
                        if b <= 0 {
                            return None;
                        }
                        a.rem_euclid(b)
                    }
                    _ => return None,
                };
                Some(res.to_string())
            }
            Expr::Str(s) => Some(s.clone()),
            Expr::FieldAccess { base, field } => {
                if let Expr::Ident(id) = base.as_ref() {
                    if let Some(EnvVal::StaticRecord(fields)) = env.get(id) {
                        return match fields.get(field) {
                            Some(EnvVal::ModelElem(e)) => Some(e.clone()),
                            Some(EnvVal::StrVal(s)) => Some(s.clone()),
                            Some(EnvVal::IntVal(n)) => Some(n.to_string()),
                            Some(EnvVal::SignedIntVal(n)) => Some(n.to_string()),
                            _ => None,
                        };
                    }
                }
                None
            }
            Expr::Choose { var, domain, body } => {
                let elems = self.try_expand_static_set_with_env(domain, env)?;
                for e in elems {
                    let mut child_env = env.clone();
                    child_env.insert(var.clone(), EnvVal::ModelElem(e.clone()));
                    if let Ok(FlatExpr::BoolConst(true)) =
                        self.lower_value_expr(body, &child_env, None, false)
                    {
                        return Some(e);
                    }
                }
                None
            }
            Expr::Ident(name) => match env.get(name) {
                Some(EnvVal::ModelElem(e)) => Some(e.clone()),
                Some(EnvVal::StrVal(s)) => Some(s.clone()),
                Some(EnvVal::IntVal(n)) => Some(n.to_string()),
                Some(EnvVal::SignedIntVal(n)) => Some(n.to_string()),
                Some(EnvVal::LocalOp(d)) if d.params.is_empty() => {
                    self.try_resolve_static_elem(&d.body, env)
                }
                Some(EnvVal::Expr(e)) => self.try_resolve_static_elem(e, env),
                Some(EnvVal::ClosureExpr(e, cenv)) => self.try_resolve_static_elem(e, cenv),
                None => {
                    if let Some(ConstValue::Int(v)) = self.constants.get(name) {
                        Some(v.to_string())
                    } else if let Some(ConstValue::SignedInt(v)) = self.constants.get(name) {
                        Some(v.to_string())
                    } else if let Some(ConstValue::ModelValue(s)) = self.constants.get(name) {
                        Some(s.clone())
                    } else if let Some(def) = self.defs.get(name) {
                        if def.params.is_empty() {
                            self.try_resolve_static_elem(&def.body, env)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    // ==================== SCALAR VALUE LOWERING ====================

    fn lower_value_expr(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        self.lower_value_expr_with_hint(expr, env, at_val, allow_next, None)
    }

    fn lower_value_expr_with_hint(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
        set_hint: Option<&ScalarType>,
    ) -> Result<FlatExpr, String> {
        match expr {
            Expr::Bool(b) => Ok(FlatExpr::BoolConst(*b)),
            Expr::Int(v) => Ok(FlatExpr::BitVecConst {
                value: *v,
                width: self.opts.int_width,
            }),
            Expr::Str(s) => {
                if let Some(code) = set_hint.and_then(|t| t.opt_int_sentinel_code(s)) {
                    return Ok(FlatExpr::BitVecConst {
                        value: code,
                        width: set_hint.unwrap().bit_width(),
                    });
                }
                let idx = self
                    .enum_ty
                    .enum_index(s)
                    .ok_or_else(|| format!("String literal '{}' not interned", s))?;
                Ok(FlatExpr::BitVecConst {
                    value: idx,
                    width: self.enum_ty.bit_width(),
                })
            }
            Expr::At => at_val
                .cloned()
                .ok_or_else(|| "'@' used outside of EXCEPT".to_string()),

            Expr::SetEnum(elems) => {
                let target_ty = set_hint
                    .cloned()
                    .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
                match target_ty {
                    ScalarType::IntBitSet(w) => {
                        let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
                        for e in elems {
                            let val = self.lower_value_expr(e, env, at_val, allow_next)?;
                            let bit = self.int_to_bitmask(val, w);
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(bit),
                                width: w,
                            };
                        }
                        Ok(acc)
                    }
                    ScalarType::BitSet(univ) => {
                        let width = (univ.len() as u32).max(1);
                        let mut acc = FlatExpr::BitVecConst { value: 0, width };
                        for e in elems {
                            let bit = self.elem_to_bitmask_in(e, &univ, env, allow_next)?;
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(bit),
                                width,
                            };
                        }
                        Ok(acc)
                    }
                    ScalarType::PairBitSet {
                        int_width,
                        universe,
                    } => {
                        let tw = (int_width * (universe.len() as u32).max(1)).clamp(1, 64);
                        let mut acc = FlatExpr::BitVecConst {
                            value: 0,
                            width: tw,
                        };
                        for e in elems {
                            if let Expr::Tuple(pair) = e {
                                if pair.len() == 2 {
                                    let bit = self.pair_to_bitmask(
                                        &pair[0], &pair[1], int_width, &universe, env, at_val,
                                        allow_next,
                                    )?;
                                    acc = FlatExpr::Binary {
                                        op: FlatBinOp::BitOr,
                                        lhs: Box::new(acc),
                                        rhs: Box::new(bit),
                                        width: tw,
                                    };
                                }
                            }
                        }
                        Ok(acc)
                    }
                    _ => {
                        let width = self.bitset_width();
                        let mut acc = FlatExpr::BitVecConst { value: 0, width };
                        for e in elems {
                            let bit = self.elem_to_bitmask_in(
                                e,
                                &self.default_universe,
                                env,
                                allow_next,
                            )?;
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(bit),
                                width,
                            };
                        }
                        Ok(acc)
                    }
                }
            }

            Expr::SetFilter { var, domain, pred } => {
                let dom_ty = self
                    .infer_set_expr_type(domain, env)
                    .or_else(|| set_hint.cloned())
                    .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
                match dom_ty {
                    ScalarType::IntBitSet(w) => {
                        let dm = self.lower_value_expr(domain, env, at_val, allow_next)?;
                        let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
                        for val in 0..w {
                            let mut child_env = env.clone();
                            child_env.insert(var.clone(), EnvVal::IntVal(val as u64));
                            let pred_f =
                                self.lower_value_expr(pred, &child_env, at_val, allow_next)?;
                            let in_dom = FlatExpr::Binary {
                                op: FlatBinOp::Neq,
                                lhs: Box::new(FlatExpr::Binary {
                                    op: FlatBinOp::BitAnd,
                                    lhs: Box::new(dm.clone()),
                                    rhs: Box::new(FlatExpr::BitVecConst {
                                        value: 1u64 << val,
                                        width: w,
                                    }),
                                    width: w,
                                }),
                                rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                                width: 1,
                            };
                            let cond = and_expr(in_dom, pred_f);
                            let bit = FlatExpr::Ite {
                                cond: Box::new(cond),
                                then_br: Box::new(FlatExpr::BitVecConst {
                                    value: 1u64 << val,
                                    width: w,
                                }),
                                else_br: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                                width: w,
                            };
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(bit),
                                width: w,
                            };
                        }
                        Ok(acc)
                    }
                    ScalarType::BitSet(univ) => {
                        let width = (univ.len() as u32).max(1);
                        let dom_mask = if let Expr::Ident(dname) = domain.as_ref() {
                            if self.finite_sets.contains_key(dname) {
                                None
                            } else {
                                Some(self.lower_value_expr(domain, env, at_val, allow_next)?)
                            }
                        } else {
                            Some(self.lower_value_expr(domain, env, at_val, allow_next)?)
                        };
                        let mut acc = FlatExpr::BitVecConst { value: 0, width };
                        for (i, elem) in univ.iter().enumerate() {
                            let mut child_env = env.clone();
                            child_env.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
                            let mut cond =
                                self.lower_value_expr(pred, &child_env, at_val, allow_next)?;
                            if let Some(ref dm) = dom_mask {
                                let in_dom = FlatExpr::Binary {
                                    op: FlatBinOp::Neq,
                                    lhs: Box::new(FlatExpr::Binary {
                                        op: FlatBinOp::BitAnd,
                                        lhs: Box::new(dm.clone()),
                                        rhs: Box::new(FlatExpr::BitVecConst {
                                            value: 1u64 << i,
                                            width,
                                        }),
                                        width,
                                    }),
                                    rhs: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                                    width: 1,
                                };
                                cond = and_expr(in_dom, cond);
                            }
                            let bit = FlatExpr::Ite {
                                cond: Box::new(cond),
                                then_br: Box::new(FlatExpr::BitVecConst {
                                    value: 1u64 << i,
                                    width,
                                }),
                                else_br: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                                width,
                            };
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(bit),
                                width,
                            };
                        }
                        Ok(acc)
                    }
                    _ => Err("Unsupported SetFilter domain".to_string()),
                }
            }

            Expr::SetMap { body, binders } => {
                let target_ty = match set_hint {
                    Some(ty @ ScalarType::PairBitSet { .. }) => ty.clone(),
                    Some(ty @ ScalarType::BitSet(_)) => ty.clone(),
                    Some(ScalarType::IntBitSet(bw)) => ScalarType::IntBitSet(*bw),
                    _ => ScalarType::IntBitSet(64),
                };
                self.lower_set_map(body, binders, env, at_val, allow_next, &target_ty)
            }

            Expr::Prime(name) => {
                if !allow_next {
                    return Err(format!(
                        "Unexpected primed variable '{}'' in value expr",
                        name
                    ));
                }
                if let Some(VarLayout::Scalar(id)) = self.layouts.get(name) {
                    return Ok(FlatExpr::NextVar(*id));
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        let primed_body = self.prime_ast_expr(&def.body);
                        return self.lower_value_expr_with_hint(
                            &primed_body,
                            env,
                            at_val,
                            true,
                            set_hint,
                        );
                    }
                }
                Err(format!("Unsupported primed scalar '{}'", name))
            }

            Expr::Ident(name) => {
                if let Some(bound) = env.get(name) {
                    return match bound {
                        EnvVal::SymInput(id) => Ok(FlatExpr::Input(*id)),
                        EnvVal::StrVal(s) => {
                            if let Some(code) = set_hint.and_then(|t| t.opt_int_sentinel_code(s)) {
                                return Ok(FlatExpr::BitVecConst {
                                    value: code,
                                    width: set_hint.unwrap().bit_width(),
                                });
                            }
                            let idx = self.enum_ty.enum_index(s).unwrap();
                            Ok(FlatExpr::BitVecConst {
                                value: idx,
                                width: self.enum_ty.bit_width(),
                            })
                        }
                        EnvVal::BoolVal(b) => Ok(FlatExpr::BoolConst(*b)),
                        EnvVal::IntVal(n) => Ok(FlatExpr::BitVecConst {
                            value: *n,
                            width: self.opts.int_width,
                        }),
                        EnvVal::SignedIntVal(n) => {
                            let w = self.opts.int_width;
                            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                            Ok(FlatExpr::BitVecConst {
                                value: (*n as u64) & mask,
                                width: w,
                            })
                        }
                        EnvVal::ModelElem(e) => {
                            if let Some(code) = set_hint.and_then(|t| t.opt_int_sentinel_code(e)) {
                                return Ok(FlatExpr::BitVecConst {
                                    value: code,
                                    width: set_hint.unwrap().bit_width(),
                                });
                            }
                            if let Ok(n) = e.parse::<u64>() {
                                Ok(FlatExpr::BitVecConst {
                                    value: n,
                                    width: self.opts.int_width,
                                })
                            } else if let Some(idx) = self.enum_ty.enum_index(e) {
                                Ok(FlatExpr::BitVecConst {
                                    value: idx,
                                    width: self.enum_ty.bit_width(),
                                })
                            } else {
                                Err(format!(
                                    "Model element '{}' cannot be used directly as a bitvec",
                                    e
                                ))
                            }
                        }
                        EnvVal::LocalOp(d) => self
                            .lower_value_expr_with_hint(&d.body, env, at_val, allow_next, set_hint),
                        EnvVal::Expr(e) => {
                            self.lower_value_expr_with_hint(e, env, at_val, allow_next, set_hint)
                        }
                        EnvVal::ClosureExpr(e, cenv) => {
                            self.lower_value_expr_with_hint(e, cenv, at_val, allow_next, set_hint)
                        }
                        EnvVal::StaticRecord(_) | EnvVal::RecordSetView(_) => Err(format!(
                            "Record/RecordSet '{}' cannot be used directly as a scalar bitvec",
                            name
                        )),
                        EnvVal::VarRef(v) => {
                            if let Some(VarLayout::Scalar(id)) = self.layouts.get(v) {
                                Ok(FlatExpr::Var(*id))
                            } else {
                                Err(format!("Variable '{}' is not scalar", v))
                            }
                        }
                        EnvVal::PrimedVarRef(_) => {
                            Err(format!("Primed ref '{}' used as value", name))
                        }
                        EnvVal::BitSetMask { mask, universe } => Ok(FlatExpr::BitVecConst {
                            value: *mask,
                            width: (universe.len() as u32).max(1),
                        }),
                        EnvVal::FlatVal { expr, .. } => Ok(expr.clone()),
                    };
                }
                if let Some(cval) = self.constants.get(name) {
                    return match cval {
                        ConstValue::Int(v) => Ok(FlatExpr::BitVecConst {
                            value: *v,
                            width: self.opts.int_width,
                        }),
                        ConstValue::SignedInt(v) => {
                            let w = self.opts.int_width;
                            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                            Ok(FlatExpr::BitVecConst {
                                value: (*v as u64) & mask,
                                width: w,
                            })
                        }
                        ConstValue::Bool(b) => Ok(FlatExpr::BoolConst(*b)),
                        ConstValue::ModelValue(s) => {
                            if let Some(code) = set_hint.and_then(|t| t.opt_int_sentinel_code(s)) {
                                return Ok(FlatExpr::BitVecConst {
                                    value: code,
                                    width: set_hint.unwrap().bit_width(),
                                });
                            }
                            let idx = self
                                .enum_ty
                                .enum_index(s)
                                .ok_or_else(|| format!("ModelValue '{}' not interned", s))?;
                            Ok(FlatExpr::BitVecConst {
                                value: idx,
                                width: self.enum_ty.bit_width(),
                            })
                        }
                        ConstValue::ModelSet(elems) => {
                            if let Some(ScalarType::BitSet(target_univ)) = set_hint {
                                let width = (target_univ.len() as u32).max(1);
                                let mut mask = 0u64;
                                for e in elems {
                                    if let Some(idx) = target_univ.iter().position(|u| u == e) {
                                        mask |= 1u64 << idx;
                                    }
                                }
                                return Ok(FlatExpr::BitVecConst { value: mask, width });
                            }
                            let width = (elems.len() as u32).max(1);
                            let full = (1u64 << elems.len()) - 1;
                            Ok(FlatExpr::BitVecConst { value: full, width })
                        }
                        ConstValue::SetOfSets(_) => Err(format!(
                            "Set-of-sets constant '{}' cannot be used as a scalar value directly",
                            name
                        )),
                    };
                }
                if let Some(elems) = self.finite_sets.get(name) {
                    if let Some(ScalarType::BitSet(target_univ)) = set_hint {
                        let width = (target_univ.len() as u32).max(1);
                        let mut mask = 0u64;
                        for e in elems {
                            if let Some(idx) = target_univ.iter().position(|u| u == e) {
                                mask |= 1u64 << idx;
                            }
                        }
                        return Ok(FlatExpr::BitVecConst { value: mask, width });
                    }
                    let width = (elems.len() as u32).max(1);
                    let full = (1u64 << elems.len()) - 1;
                    return Ok(FlatExpr::BitVecConst { value: full, width });
                }
                if let Some(VarLayout::Scalar(id)) = self.layouts.get(name) {
                    return Ok(FlatExpr::Var(*id));
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.lower_value_expr_with_hint(
                            &def.body, env, at_val, allow_next, set_hint,
                        );
                    }
                }
                Err(format!("Unknown identifier '{}'", name))
            }

            Expr::FieldAccess { base, field } => {
                if let Expr::Ident(id) = base.as_ref() {
                    if let Some(EnvVal::StaticRecord(fields)) = env.get(id) {
                        let fval = fields.get(field).ok_or_else(|| {
                            format!("Static record '{}' has no field '{}'", id, field)
                        })?;
                        return self.env_val_to_flat_expr(fval, set_hint);
                    }
                }
                if let Some(parent_layout) = self.resolve_static_layout(base, env) {
                    let parent_val =
                        self.lower_layout_expr(base, &parent_layout, env, allow_next)?;
                    if let LayoutVal::Record(mut fields) = parent_val {
                        if let Some(LayoutVal::Scalar(fe)) = fields.remove(field) {
                            return Ok(fe);
                        }
                    }
                }
                Err(format!(
                    "Unsupported record field access '{:?}.{}'",
                    base, field
                ))
            }

            Expr::FuncApp { func, arg } => {
                // Inline function constructor application: `([p \in D |-> body])[arg]`
                if let Expr::FuncConstruct { var, domain, body } = func.as_ref() {
                    return self
                        .lower_func_construct_app(var, domain, body, arg, env, at_val, allow_next);
                }

                // Inline function EXCEPT application: `([base EXCEPT ![k] = v])[arg]`
                if let Expr::FuncExcept { base, updates } = func.as_ref() {
                    return self.lower_func_except_app(base, updates, arg, env, at_val, allow_next);
                }

                // TLC single-entry function `(k :> v)[arg]` and merge `(f @@ g)[arg]`
                if let Expr::Binary { op, lhs, rhs } = func.as_ref() {
                    match op {
                        BinOp::ColonGt => {
                            return self.lower_value_expr(rhs, env, at_val, allow_next);
                        }
                        BinOp::AtAt => {
                            if let Expr::Binary {
                                op: BinOp::ColonGt,
                                lhs: k_expr,
                                rhs: v_expr,
                            } = lhs.as_ref()
                            {
                                let cond = self.lower_value_expr(
                                    &Expr::Binary {
                                        op: BinOp::Eq,
                                        lhs: Box::new((**arg).clone()),
                                        rhs: k_expr.clone(),
                                    },
                                    env,
                                    at_val,
                                    allow_next,
                                )?;
                                let then_v =
                                    self.lower_value_expr(v_expr, env, at_val, allow_next)?;
                                let else_v = self.lower_value_expr(
                                    &Expr::FuncApp {
                                        func: rhs.clone(),
                                        arg: arg.clone(),
                                    },
                                    env,
                                    at_val,
                                    allow_next,
                                )?;
                                let w = then_v.width(&self.vars, &self.inputs);
                                return Ok(FlatExpr::Ite {
                                    cond: Box::new(cond),
                                    then_br: Box::new(then_v),
                                    else_br: Box::new(else_v),
                                    width: w,
                                });
                            }
                        }
                        _ => {}
                    }
                }

                // Tuple indexing: `<<a, b>>[1]` -> `a`
                if let Expr::Tuple(elems) = func.as_ref() {
                    if let Ok(FlatExpr::BitVecConst { value: idx, .. }) =
                        self.lower_value_expr(arg, env, at_val, allow_next)
                    {
                        let i = idx as usize;
                        if i >= 1 && i <= elems.len() {
                            return self.lower_value_expr_with_hint(
                                &elems[i - 1],
                                env,
                                at_val,
                                allow_next,
                                set_hint,
                            );
                        }
                    }
                }

                // Local LET / param alias to a function, tuple, or expression
                if let Expr::Ident(fname) = func.as_ref() {
                    if let Some(EnvVal::LocalOp(d)) = env.get(fname) {
                        if d.params.is_empty() {
                            let mut next_env = env.clone();
                            next_env.remove(fname);
                            let rewritten = Expr::FuncApp {
                                func: Box::new(d.body.clone()),
                                arg: arg.clone(),
                            };
                            if let Ok(v) = self.lower_value_expr_with_hint(
                                &rewritten, &next_env, at_val, allow_next, set_hint,
                            ) {
                                return Ok(v);
                            }
                        }
                    }
                    if let Some(EnvVal::Expr(e)) = env.get(fname) {
                        let mut next_env = env.clone();
                        next_env.remove(fname);
                        let rewritten = Expr::FuncApp {
                            func: Box::new(e.clone()),
                            arg: arg.clone(),
                        };
                        if let Ok(v) = self.lower_value_expr_with_hint(
                            &rewritten, &next_env, at_val, allow_next, set_hint,
                        ) {
                            return Ok(v);
                        }
                    }
                    if !self.layouts.contains_key(fname) {
                        if let Some(def) = self.defs.get(fname) {
                            if def.params.is_empty() {
                                if let Expr::FuncConstruct { var, domain, body } = &def.body {
                                    return self.lower_func_construct_app(
                                        var, domain, body, arg, env, at_val, allow_next,
                                    );
                                }
                            }
                        }
                    }
                }

                if let Some(parent_layout) = self.resolve_static_layout(func, env) {
                    let parent_val =
                        self.lower_layout_expr(func, &parent_layout, env, allow_next)?;
                    if let Expr::Tuple(targs) = arg.as_ref() {
                        if targs.len() >= 2 {
                            let mut cur_val = parent_val.clone();
                            let mut ok = true;
                            for ta in targs {
                                match self.index_layout_val(&cur_val, ta, env, allow_next) {
                                    Ok(next_v) => cur_val = next_v,
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                if let LayoutVal::Scalar(fe) = cur_val {
                                    return Ok(fe);
                                }
                            }
                        }
                    }
                    let indexed = self.index_layout_val(&parent_val, arg, env, allow_next)?;
                    if let LayoutVal::Scalar(fe) = indexed {
                        return Ok(fe);
                    }
                }
                Err(format!(
                    "Unsupported function application '{:?}[{:?}]'",
                    func, arg
                ))
            }

            Expr::Call { name, args } => {
                if name == "Len" && args.len() == 1 {
                    if let Expr::Call {
                        name: inner_name,
                        args: inner_args,
                    } = &args[0]
                    {
                        if inner_name == "SelectSeq" && inner_args.len() == 2 {
                            if let Some(parent_layout) =
                                self.resolve_static_layout(&inner_args[0], env)
                            {
                                let parent_val = self.lower_layout_expr(
                                    &inner_args[0],
                                    &parent_layout,
                                    env,
                                    allow_next,
                                )?;
                                if let LayoutVal::Seq { len, elems } = parent_val {
                                    let iw = self.opts.int_width;
                                    let mut acc = FlatExpr::BitVecConst {
                                        value: 0,
                                        width: iw,
                                    };
                                    for (idx, elem_val) in elems.iter().enumerate() {
                                        let in_bounds = FlatExpr::Binary {
                                            op: FlatBinOp::Ult,
                                            lhs: Box::new(FlatExpr::BitVecConst {
                                                value: idx as u64,
                                                width: iw,
                                            }),
                                            rhs: Box::new(len.clone()),
                                            width: 1,
                                        };
                                        let bound_elem = layout_val_to_env_val(elem_val)?;
                                        let pred = self.lower_unary_pred_arg(
                                            &inner_args[1],
                                            bound_elem,
                                            env,
                                            at_val,
                                            allow_next,
                                        )?;
                                        let inc = FlatExpr::Ite {
                                            cond: Box::new(and_expr(in_bounds, pred)),
                                            then_br: Box::new(FlatExpr::BitVecConst {
                                                value: 1,
                                                width: iw,
                                            }),
                                            else_br: Box::new(FlatExpr::BitVecConst {
                                                value: 0,
                                                width: iw,
                                            }),
                                            width: iw,
                                        };
                                        acc = FlatExpr::Binary {
                                            op: FlatBinOp::Add,
                                            lhs: Box::new(acc),
                                            rhs: Box::new(inc),
                                            width: iw,
                                        };
                                    }
                                    return Ok(acc);
                                }
                            }
                        }
                    }
                    return self.lower_seq_len(&args[0], env, at_val, allow_next);
                }
                if name == "Head" && args.len() == 1 {
                    if let Some(parent_layout) = self.resolve_static_layout(&args[0], env) {
                        let parent_val =
                            self.lower_layout_expr(&args[0], &parent_layout, env, allow_next)?;
                        if let LayoutVal::Seq { elems, .. } = parent_val {
                            if let Some(LayoutVal::Scalar(fe)) = elems.first() {
                                return Ok(fe.clone());
                            }
                        }
                    }
                }
                if name == "Cardinality" && args.len() == 1 {
                    if let Ok(Some(entries)) =
                        self.try_resolve_record_set_view(&args[0], env, at_val, allow_next)
                    {
                        let iw = self.opts.int_width;
                        let mut acc = FlatExpr::BitVecConst {
                            value: 0,
                            width: iw,
                        };
                        for entry in entries {
                            let inc = FlatExpr::Ite {
                                cond: Box::new(entry.guard),
                                then_br: Box::new(FlatExpr::BitVecConst {
                                    value: 1,
                                    width: iw,
                                }),
                                else_br: Box::new(FlatExpr::BitVecConst {
                                    value: 0,
                                    width: iw,
                                }),
                                width: iw,
                            };
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::Add,
                                lhs: Box::new(acc),
                                rhs: Box::new(inc),
                                width: iw,
                            };
                        }
                        return Ok(acc);
                    }
                    let set_ty = self
                        .infer_set_expr_type(&args[0], env)
                        .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
                    let set_expr = self.lower_value_expr(&args[0], env, at_val, allow_next)?;
                    if let FlatExpr::BitVecConst { value, .. } = set_expr {
                        return Ok(FlatExpr::BitVecConst {
                            value: value.count_ones() as u64,
                            width: self.opts.int_width,
                        });
                    }
                    let sw = set_expr.width(&self.vars, &self.inputs);
                    let bit_count = match set_ty {
                        ScalarType::BitSet(u) => u.len(),
                        ScalarType::IntBitSet(w) => w as usize,
                        _ => sw as usize,
                    };
                    let iw = self.opts.int_width;
                    let mut acc = FlatExpr::BitVecConst {
                        value: 0,
                        width: iw,
                    };
                    for bit_i in 0..bit_count {
                        let bit_set = FlatExpr::Binary {
                            op: FlatBinOp::Neq,
                            lhs: Box::new(FlatExpr::Binary {
                                op: FlatBinOp::BitAnd,
                                lhs: Box::new(set_expr.clone()),
                                rhs: Box::new(FlatExpr::BitVecConst {
                                    value: 1u64 << bit_i,
                                    width: sw,
                                }),
                                width: sw,
                            }),
                            rhs: Box::new(FlatExpr::BitVecConst {
                                value: 0,
                                width: sw,
                            }),
                            width: 1,
                        };
                        let inc = FlatExpr::Ite {
                            cond: Box::new(bit_set),
                            then_br: Box::new(FlatExpr::BitVecConst {
                                value: 1,
                                width: iw,
                            }),
                            else_br: Box::new(FlatExpr::BitVecConst {
                                value: 0,
                                width: iw,
                            }),
                            width: iw,
                        };
                        acc = FlatExpr::Binary {
                            op: FlatBinOp::Add,
                            lhs: Box::new(acc),
                            rhs: Box::new(inc),
                            width: iw,
                        };
                    }
                    return Ok(acc);
                }

                if !self.defs.contains_key(name) && !env.contains_key(name) {
                    if name == "FoldFunctionOnSet" && args.len() == 4 {
                        return self.lower_fold_on_set(
                            &args[0],
                            &args[1],
                            Some(&args[2]),
                            &args[3],
                            env,
                            at_val,
                            allow_next,
                        );
                    }
                    if name == "FoldFunction" && args.len() == 3 {
                        let dom = Expr::Domain(Box::new(args[2].clone()));
                        return self.lower_fold_on_set(
                            &args[0],
                            &args[1],
                            Some(&args[2]),
                            &dom,
                            env,
                            at_val,
                            allow_next,
                        );
                    }
                    if name == "FoldSet" && args.len() == 3 {
                        return self.lower_fold_on_set(
                            &args[0], &args[1], None, &args[2], env, at_val, allow_next,
                        );
                    }
                    if name == "ReduceSet" && args.len() == 3 {
                        return self.lower_fold_on_set(
                            &args[0], &args[2], None, &args[1], env, at_val, allow_next,
                        );
                    }
                    if name == "Quantify" && args.len() == 2 {
                        return self.lower_quantify(&args[0], &args[1], env, at_val, allow_next);
                    }
                    if (name == "PrintT" && args.len() == 1)
                        || (name == "Assert" && args.len() == 2)
                        || (name == "IsFiniteSet" && args.len() == 1)
                    {
                        return Ok(FlatExpr::BoolConst(true));
                    }
                    if name == "Print" && args.len() == 2 {
                        return self.lower_value_expr_with_hint(
                            &args[1], env, at_val, allow_next, set_hint,
                        );
                    }
                    if name == "Min" && args.len() == 1 {
                        let choose_min = Expr::Choose {
                            var: "__m".to_string(),
                            domain: Box::new(args[0].clone()),
                            body: Box::new(Expr::Forall {
                                var: "__y".to_string(),
                                domain: Box::new(args[0].clone()),
                                body: Box::new(Expr::Binary {
                                    op: BinOp::Le,
                                    lhs: Box::new(Expr::Ident("__m".to_string())),
                                    rhs: Box::new(Expr::Ident("__y".to_string())),
                                }),
                            }),
                        };
                        return self.lower_value_expr_with_hint(
                            &choose_min,
                            env,
                            at_val,
                            allow_next,
                            set_hint,
                        );
                    }
                    if name == "Max" && args.len() == 1 {
                        let choose_max = Expr::Choose {
                            var: "__m".to_string(),
                            domain: Box::new(args[0].clone()),
                            body: Box::new(Expr::Forall {
                                var: "__y".to_string(),
                                domain: Box::new(args[0].clone()),
                                body: Box::new(Expr::Binary {
                                    op: BinOp::Ge,
                                    lhs: Box::new(Expr::Ident("__m".to_string())),
                                    rhs: Box::new(Expr::Ident("__y".to_string())),
                                }),
                            }),
                        };
                        return self.lower_value_expr_with_hint(
                            &choose_max,
                            env,
                            at_val,
                            allow_next,
                            set_hint,
                        );
                    }
                }

                let op_def = if let Some(EnvVal::LocalOp(d)) = env.get(name).cloned() {
                    d
                } else {
                    (*self
                        .defs
                        .get(name)
                        .ok_or_else(|| format!("Unknown operator '{}'", name))?)
                    .clone()
                };
                if op_def.params.len() != args.len() {
                    return Err(format!(
                        "Operator '{}' expects {} args, got {}",
                        name,
                        op_def.params.len(),
                        args.len()
                    ));
                }
                let mut child_env = env.clone();
                for (p, a) in op_def.params.iter().zip(args.iter()) {
                    match a {
                        Expr::Lambda { params, body } => {
                            child_env.insert(
                                p.clone(),
                                EnvVal::LocalOp(OpDef {
                                    name: p.clone(),
                                    params: params.clone(),
                                    body: (**body).clone(),
                                }),
                            );
                        }
                        Expr::Ident(id)
                            if self.defs.get(id).is_some_and(|d| !d.params.is_empty()) =>
                        {
                            let d = (*self.defs.get(id).unwrap()).clone();
                            child_env.insert(p.clone(), EnvVal::LocalOp(d));
                        }
                        Expr::Prime(v) if allow_next => {
                            child_env.insert(p.clone(), EnvVal::PrimedVarRef(v.clone()));
                        }
                        Expr::Ident(id) if env.contains_key(id) => {
                            let existing = env.get(id).unwrap().clone();
                            match existing {
                                EnvVal::LocalOp(ref d) if d.params.is_empty() => {
                                    if let Ok(fe) =
                                        self.lower_value_expr(&d.body, env, at_val, allow_next)
                                    {
                                        let set_ty = self.infer_set_expr_type(&d.body, env);
                                        child_env.insert(
                                            p.clone(),
                                            EnvVal::FlatVal { expr: fe, set_ty },
                                        );
                                    } else {
                                        child_env.insert(p.clone(), existing);
                                    }
                                }
                                _ => {
                                    child_env.insert(p.clone(), existing);
                                }
                            }
                        }
                        Expr::Ident(id) if self.layouts.contains_key(id) => {
                            child_env.insert(p.clone(), EnvVal::VarRef(id.clone()));
                        }
                        Expr::Bool(b) => {
                            child_env.insert(p.clone(), EnvVal::BoolVal(*b));
                        }
                        Expr::Str(s) => {
                            child_env.insert(p.clone(), EnvVal::StrVal(s.clone()));
                        }
                        _ => {
                            if let Some(elem) = self.try_resolve_static_elem(a, env) {
                                child_env.insert(p.clone(), EnvVal::ModelElem(elem));
                            } else {
                                child_env.insert(p.clone(), EnvVal::Expr(a.clone()));
                            }
                        }
                    }
                }
                self.lower_value_expr_with_hint(
                    &op_def.body,
                    &child_env,
                    at_val,
                    allow_next,
                    set_hint,
                )
            }

            Expr::Let { defs, body } => {
                let mut child_env = env.clone();
                for d in defs {
                    if d.params.is_empty() {
                        if let Ok(Some(view)) = self
                            .try_resolve_record_set_view(&d.body, &child_env, at_val, allow_next)
                        {
                            child_env.insert(d.name.clone(), EnvVal::RecordSetView(view));
                            continue;
                        }
                    }
                    child_env.insert(d.name.clone(), EnvVal::LocalOp(d.clone()));
                }
                self.lower_value_expr_with_hint(body, &child_env, at_val, allow_next, set_hint)
            }

            Expr::Case { arms, other } => {
                let mut acc = match other {
                    Some(o) => {
                        self.lower_value_expr_with_hint(o, env, at_val, allow_next, set_hint)?
                    }
                    None => {
                        let (_, last_val) = arms
                            .last()
                            .ok_or_else(|| "Empty CASE expression".to_string())?;
                        self.lower_value_expr_with_hint(
                            last_val, env, at_val, allow_next, set_hint,
                        )?
                    }
                };
                let w = acc.width(&self.vars, &self.inputs);
                for (cond, val) in arms.iter().rev() {
                    let c = self.lower_value_expr(cond, env, at_val, allow_next)?;
                    let v =
                        self.lower_value_expr_with_hint(val, env, at_val, allow_next, set_hint)?;
                    acc = match c {
                        FlatExpr::BoolConst(true) => v,
                        FlatExpr::BoolConst(false) => acc,
                        _ => FlatExpr::Ite {
                            cond: Box::new(c),
                            then_br: Box::new(v),
                            else_br: Box::new(acc),
                            width: w,
                        },
                    };
                }
                Ok(acc)
            }

            Expr::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = self.lower_value_expr(cond, env, at_val, allow_next)?;
                if let FlatExpr::BoolConst(b) = c {
                    return if b {
                        self.lower_value_expr_with_hint(then_br, env, at_val, allow_next, set_hint)
                    } else {
                        self.lower_value_expr_with_hint(else_br, env, at_val, allow_next, set_hint)
                    };
                }
                let t =
                    self.lower_value_expr_with_hint(then_br, env, at_val, allow_next, set_hint)?;
                let e =
                    self.lower_value_expr_with_hint(else_br, env, at_val, allow_next, set_hint)?;
                let w = t.width(&self.vars, &self.inputs);
                Ok(FlatExpr::Ite {
                    cond: Box::new(c),
                    then_br: Box::new(t),
                    else_br: Box::new(e),
                    width: w,
                })
            }

            Expr::Always(inner) => {
                if contains_temporal(inner) {
                    return Err("Nested temporal operator inside value expression".to_string());
                }
                self.lower_value_expr_with_hint(inner, env, at_val, allow_next, set_hint)
            }

            Expr::Unary {
                op: UnOp::Prime,
                expr,
            } => {
                let state_vars: BTreeSet<String> = self.module.variables.iter().cloned().collect();
                let zero_arg_ops: BTreeSet<String> = self
                    .defs
                    .iter()
                    .filter(|(_, d)| d.params.is_empty())
                    .map(|(k, _)| (*k).to_string())
                    .collect();
                let mut bound: BTreeSet<String> = env.keys().cloned().collect();
                if let Expr::Call { name, args } = expr.as_ref() {
                    if let Some(op_def) = self.defs.get(name).copied() {
                        if op_def.params.len() == args.len() {
                            let mut op_bound: BTreeSet<String> =
                                op_def.params.iter().cloned().collect();
                            let primed_body = crate::frontend::resolve::prime_expr(
                                &op_def.body,
                                &state_vars,
                                &zero_arg_ops,
                                &mut op_bound,
                            );
                            let mut child_env = env.clone();
                            for (p, a) in op_def.params.iter().zip(args.iter()) {
                                let pa = crate::frontend::resolve::prime_expr(
                                    a,
                                    &state_vars,
                                    &zero_arg_ops,
                                    &mut bound,
                                );
                                if let Some(elem) = self.try_resolve_static_elem(&pa, env) {
                                    child_env.insert(p.clone(), EnvVal::ModelElem(elem));
                                } else {
                                    child_env.insert(p.clone(), EnvVal::Expr(pa));
                                }
                            }
                            return self.lower_value_expr_with_hint(
                                &primed_body,
                                &child_env,
                                at_val,
                                true,
                                set_hint,
                            );
                        }
                    }
                }
                let primed = crate::frontend::resolve::prime_expr(
                    expr,
                    &state_vars,
                    &zero_arg_ops,
                    &mut bound,
                );
                self.lower_value_expr_with_hint(&primed, env, at_val, true, set_hint)
            }

            Expr::Unary {
                op: UnOp::Not,
                expr,
            } => {
                let inner = self.lower_value_expr(expr, env, at_val, allow_next)?;
                Ok(not_expr(inner))
            }

            Expr::Unary {
                op: UnOp::Neg,
                expr,
            } => {
                let inner = self.lower_value_expr(expr, env, at_val, allow_next)?;
                let w = inner.width(&self.vars, &self.inputs);
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                if let FlatExpr::BitVecConst { value, .. } = inner {
                    return Ok(FlatExpr::BitVecConst {
                        value: (0u64.wrapping_sub(value)) & mask,
                        width: w,
                    });
                }
                Ok(FlatExpr::Binary {
                    op: FlatBinOp::Sub,
                    lhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                    rhs: Box::new(inner),
                    width: w,
                })
            }

            Expr::Range { .. } => {
                let elems = self
                    .try_expand_static_set_with_env(expr, env)
                    .ok_or_else(|| {
                        format!("Cannot lower dynamic range {:?} as a set value", expr)
                    })?;
                if let Some(ScalarType::BitSet(target_univ)) = set_hint {
                    let width = (target_univ.len() as u32).max(1);
                    let mut mask = 0u64;
                    for e in &elems {
                        if let Some(idx) = target_univ.iter().position(|u| u == e) {
                            mask |= 1u64 << idx;
                        }
                    }
                    return Ok(FlatExpr::BitVecConst { value: mask, width });
                }
                let width = (elems.len() as u32).max(1);
                let full = if elems.len() >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elems.len()) - 1
                };
                Ok(FlatExpr::BitVecConst { value: full, width })
            }

            Expr::Domain(inner) => {
                let elems = self
                    .try_expand_static_set_with_env(expr, env)
                    .ok_or_else(|| format!("Unsupported DOMAIN operand {:?}", inner))?;
                let width = (elems.len() as u32).max(1);
                let full = if elems.len() >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elems.len()) - 1
                };
                Ok(FlatExpr::BitVecConst { value: full, width })
            }

            Expr::BigUnion(inner) => {
                let hint = set_hint
                    .cloned()
                    .or_else(|| self.infer_set_expr_type(inner, env));
                match inner.as_ref() {
                    Expr::SetEnum(elems) => {
                        let w = hint
                            .as_ref()
                            .map(|t| t.bit_width())
                            .unwrap_or_else(|| self.bitset_width());
                        let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
                        for e in elems {
                            let v = self.lower_value_expr_with_hint(
                                e,
                                env,
                                at_val,
                                allow_next,
                                hint.as_ref(),
                            )?;
                            let vw = v.width(&self.vars, &self.inputs);
                            acc = FlatExpr::Binary {
                                op: FlatBinOp::BitOr,
                                lhs: Box::new(acc),
                                rhs: Box::new(v),
                                width: vw,
                            };
                        }
                        Ok(acc)
                    }
                    Expr::SetMap { body, binders } => self.lower_big_union_set_map(
                        body,
                        binders,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    ),
                    other => Err(format!("Unsupported UNION operand {:?}", other)),
                }
            }

            Expr::Choose { var, domain, body } => {
                if let Expr::Call { name, args } = domain.as_ref() {
                    if (name == "Range" || name == "ToSet") && args.len() == 1 {
                        if let Some(f_layout) = self.resolve_static_layout(&args[0], env) {
                            let f_val =
                                self.lower_layout_expr(&args[0], &f_layout, env, allow_next)?;
                            let candidates: Vec<(Option<FlatExpr>, FlatExpr)> = match f_val {
                                LayoutVal::Map { slots, .. } => slots
                                    .into_values()
                                    .filter_map(|v| match v {
                                        LayoutVal::Scalar(fe) => Some((None, fe)),
                                        _ => None,
                                    })
                                    .collect(),
                                LayoutVal::Seq { len, elems } => {
                                    let iw = self.opts.int_width;
                                    elems
                                        .into_iter()
                                        .enumerate()
                                        .filter_map(|(i, v)| match v {
                                            LayoutVal::Scalar(fe) => {
                                                let g = FlatExpr::Binary {
                                                    op: FlatBinOp::Ult,
                                                    lhs: Box::new(FlatExpr::BitVecConst {
                                                        value: i as u64,
                                                        width: iw,
                                                    }),
                                                    rhs: Box::new(len.clone()),
                                                    width: 1,
                                                };
                                                Some((Some(g), fe))
                                            }
                                            _ => None,
                                        })
                                        .collect()
                                }
                                _ => Vec::new(),
                            };
                            if !candidates.is_empty() {
                                let mut acc = candidates.last().unwrap().1.clone();
                                let w = acc.width(&self.vars, &self.inputs);
                                for (opt_g, val_fe) in
                                    candidates[..candidates.len() - 1].iter().rev()
                                {
                                    let mut child_env = env.clone();
                                    child_env.insert(
                                        var.clone(),
                                        EnvVal::FlatVal {
                                            expr: val_fe.clone(),
                                            set_ty: None,
                                        },
                                    );
                                    let pred = self
                                        .lower_value_expr(body, &child_env, at_val, allow_next)?;
                                    let cond = match opt_g {
                                        Some(g) => and_expr(g.clone(), pred),
                                        None => pred,
                                    };
                                    acc = FlatExpr::Ite {
                                        cond: Box::new(cond),
                                        then_br: Box::new(val_fe.clone()),
                                        else_br: Box::new(acc),
                                        width: w,
                                    };
                                }
                                return Ok(acc);
                            }
                        }
                    }
                }
                let Some(elems) = self.try_expand_static_set_with_env(domain, env) else {
                    if let Some(set_ty) = self.infer_set_expr_type(domain, env) {
                        let dom_mask = self.lower_value_expr_with_hint(
                            domain,
                            env,
                            at_val,
                            allow_next,
                            Some(&set_ty),
                        )?;
                        let dw = dom_mask.width(&self.vars, &self.inputs);
                        match set_ty {
                            ScalarType::BitSet(univ) if !univ.is_empty() => {
                                let last_e = univ.last().unwrap();
                                let mut last_env = env.clone();
                                last_env.insert(var.clone(), EnvVal::ModelElem(last_e.clone()));
                                let mut acc = self.lower_value_expr(
                                    &Expr::Ident(var.clone()),
                                    &last_env,
                                    at_val,
                                    allow_next,
                                )?;
                                let vw = acc.width(&self.vars, &self.inputs);
                                for (i, elem) in univ[..univ.len() - 1].iter().enumerate().rev() {
                                    let in_dom = FlatExpr::Binary {
                                        op: FlatBinOp::Neq,
                                        lhs: Box::new(FlatExpr::Binary {
                                            op: FlatBinOp::BitAnd,
                                            lhs: Box::new(dom_mask.clone()),
                                            rhs: Box::new(FlatExpr::BitVecConst {
                                                value: 1u64 << i,
                                                width: dw,
                                            }),
                                            width: dw,
                                        }),
                                        rhs: Box::new(FlatExpr::BitVecConst {
                                            value: 0,
                                            width: dw,
                                        }),
                                        width: 1,
                                    };
                                    let mut child_env = env.clone();
                                    child_env.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
                                    let pred = self
                                        .lower_value_expr(body, &child_env, at_val, allow_next)?;
                                    let val_expr = self.lower_value_expr(
                                        &Expr::Ident(var.clone()),
                                        &child_env,
                                        at_val,
                                        allow_next,
                                    )?;
                                    acc = FlatExpr::Ite {
                                        cond: Box::new(and_expr(in_dom, pred)),
                                        then_br: Box::new(val_expr),
                                        else_br: Box::new(acc),
                                        width: vw,
                                    };
                                }
                                return Ok(acc);
                            }
                            ScalarType::IntBitSet(w) if w > 0 => {
                                let iw = self.opts.int_width;
                                let mut acc = FlatExpr::BitVecConst {
                                    value: (w - 1) as u64,
                                    width: iw,
                                };
                                for i in (0..w - 1).rev() {
                                    let in_dom = FlatExpr::Binary {
                                        op: FlatBinOp::Neq,
                                        lhs: Box::new(FlatExpr::Binary {
                                            op: FlatBinOp::BitAnd,
                                            lhs: Box::new(dom_mask.clone()),
                                            rhs: Box::new(FlatExpr::BitVecConst {
                                                value: 1u64 << i,
                                                width: dw,
                                            }),
                                            width: dw,
                                        }),
                                        rhs: Box::new(FlatExpr::BitVecConst {
                                            value: 0,
                                            width: dw,
                                        }),
                                        width: 1,
                                    };
                                    let mut child_env = env.clone();
                                    child_env.insert(var.clone(), EnvVal::IntVal(i as u64));
                                    let pred = self
                                        .lower_value_expr(body, &child_env, at_val, allow_next)?;
                                    acc = FlatExpr::Ite {
                                        cond: Box::new(and_expr(in_dom, pred)),
                                        then_br: Box::new(FlatExpr::BitVecConst {
                                            value: i as u64,
                                            width: iw,
                                        }),
                                        else_br: Box::new(acc),
                                        width: iw,
                                    };
                                }
                                return Ok(acc);
                            }
                            _ => {}
                        }
                    }
                    return Err(format!("Unsupported CHOOSE domain {:?}", domain));
                };
                if elems.is_empty() {
                    return Err("CHOOSE over empty domain".to_string());
                }
                // Build ITE chain picking the first element satisfying `body`.
                let last_elem = elems.last().unwrap();
                let mut last_env = env.clone();
                last_env.insert(var.clone(), EnvVal::ModelElem(last_elem.clone()));
                let mut acc = self.lower_value_expr(
                    &Expr::Ident(var.clone()),
                    &last_env,
                    at_val,
                    allow_next,
                )?;
                let vw = acc.width(&self.vars, &self.inputs);
                for elem in elems[..elems.len() - 1].iter().rev() {
                    let mut ce = env.clone();
                    ce.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
                    let cond = self.lower_value_expr(body, &ce, at_val, allow_next)?;
                    let val =
                        self.lower_value_expr(&Expr::Ident(var.clone()), &ce, at_val, allow_next)?;
                    acc = match cond {
                        FlatExpr::BoolConst(true) => val,
                        FlatExpr::BoolConst(false) => acc,
                        _ => FlatExpr::Ite {
                            cond: Box::new(cond),
                            then_br: Box::new(val),
                            else_br: Box::new(acc),
                            width: vw,
                        },
                    };
                }
                Ok(acc)
            }

            Expr::Enabled(act_expr) => {
                // ENABLED A is true iff at least one guarded action lowered from A is enabled.
                let mut clone_lowerer = Lowerer {
                    module: self.module,
                    config: self.config,
                    constants: self.constants.clone(),
                    opts: self.opts.clone(),
                    defs: self.defs.clone(),
                    vars: self.vars.clone(),
                    layouts: self.layouts.clone(),
                    inputs: self.inputs.clone(),
                    finite_sets: self.finite_sets.clone(),
                    default_universe: self.default_universe.clone(),
                    enum_ty: self.enum_ty.clone(),
                    inferred_set_types: self.inferred_set_types.clone(),
                };
                let seed = vec![PartialAction {
                    label: "enabled".to_string(),
                    guard: FlatExpr::BoolConst(true),
                    updates: BTreeMap::new(),
                }];
                let orig_inputs = self.inputs.len();
                let partials = clone_lowerer.lower_action_expr(act_expr, env, seed)?;
                let mut acc = FlatExpr::BoolConst(false);
                for p in partials {
                    if clone_lowerer.inputs.len() > orig_inputs
                        && flat_expr_has_input_ge(&p.guard, orig_inputs)
                    {
                        return Err(
                            "ENABLED over action with dynamic symbolic existential input is not supported"
                                .to_string(),
                        );
                    }
                    acc = or_expr(acc, p.guard);
                }
                Ok(acc)
            }

            Expr::Binary { op, lhs, rhs } => {
                // Static model-element equality (e.g. `w1 = w2`, `a = b`).
                if matches!(op, BinOp::Eq | BinOp::Neq) {
                    if let (Some(ea), Some(eb)) = (
                        self.try_resolve_static_elem(lhs, env),
                        self.try_resolve_static_elem(rhs, env),
                    ) {
                        let eq = ea == eb;
                        return Ok(FlatExpr::BoolConst(if *op == BinOp::Eq { eq } else { !eq }));
                    }
                }

                // Aggregate (Record / Map / Seq) equality or inequality (e.g. `pub # NoPublish`, `rows'[i] = rows[i]`, `dropped' # dropped`).
                if matches!(op, BinOp::Eq | BinOp::Neq) {
                    if let Some(eq_expr) = self.try_lower_aggregate_eq(lhs, rhs, env, allow_next)? {
                        return Ok(if *op == BinOp::Eq {
                            eq_expr
                        } else {
                            not_expr(eq_expr)
                        });
                    }
                    if let Some(eq_expr) =
                        self.try_lower_func_eq(lhs, rhs, env, at_val, allow_next)?
                    {
                        return Ok(if *op == BinOp::Eq {
                            eq_expr
                        } else {
                            not_expr(eq_expr)
                        });
                    }
                }

                // Finite enum-set intersection emptiness: `{a, b} \cap {c, d} # {}` (or `= {}`).
                if matches!(op, BinOp::Eq | BinOp::Neq) {
                    let cap_pair = match (lhs.as_ref(), rhs.as_ref()) {
                        (
                            Expr::Binary {
                                op: BinOp::SetCap,
                                lhs: s1,
                                rhs: s2,
                            },
                            Expr::SetEnum(empty),
                        )
                        | (
                            Expr::SetEnum(empty),
                            Expr::Binary {
                                op: BinOp::SetCap,
                                lhs: s1,
                                rhs: s2,
                            },
                        ) if empty.is_empty() => match (s1.as_ref(), s2.as_ref()) {
                            (Expr::SetEnum(a), Expr::SetEnum(b)) => Some((a, b)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((a_elems, b_elems)) = cap_pair {
                        let mut non_empty = FlatExpr::BoolConst(false);
                        for ae in a_elems {
                            let av = self.lower_value_expr(ae, env, at_val, allow_next)?;
                            for be in b_elems {
                                let bv = self.lower_value_expr(be, env, at_val, allow_next)?;
                                let eq = FlatExpr::Binary {
                                    op: FlatBinOp::Eq,
                                    lhs: Box::new(av.clone()),
                                    rhs: Box::new(bv),
                                    width: 1,
                                };
                                non_empty = or_expr(non_empty, eq);
                            }
                        }
                        return Ok(if *op == BinOp::Neq {
                            non_empty
                        } else {
                            not_expr(non_empty)
                        });
                    }
                }

                // Subset check: `A \subseteq B` <=> `(A & ~B) == 0`.
                if *op == BinOp::SubsetEq {
                    if self
                        .try_resolve_record_set_view(lhs, env, at_val, allow_next)?
                        .is_some()
                    {
                        let mut arms = Vec::new();
                        let mut vis = BTreeSet::new();
                        self.collect_record_set_arms(rhs, &mut arms, &mut vis);
                        if !arms.is_empty() {
                            return Ok(FlatExpr::BoolConst(true));
                        }
                    }
                    let hint = self
                        .infer_set_expr_type(lhs, env)
                        .or_else(|| self.infer_set_expr_type(rhs, env));
                    let l = self.lower_value_expr_with_hint(
                        lhs,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let r = self.lower_value_expr_with_hint(
                        rhs,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let w = l.width(&self.vars, &self.inputs);
                    return Ok(FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(l),
                            rhs: Box::new(FlatExpr::BitNot {
                                expr: Box::new(r),
                                width: w,
                            }),
                            width: w,
                        }),
                        rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                        width: 1,
                    });
                }

                // Membership `x \in S` and `x \notin S`.
                if matches!(op, BinOp::In | BinOp::NotIn) {
                    let is_in = self.lower_membership(lhs, rhs, env, at_val, allow_next)?;
                    return Ok(if *op == BinOp::In {
                        is_in
                    } else {
                        not_expr(is_in)
                    });
                }

                // Set operations on bitmasks: `\`, `\cap`, `\cup`.
                if matches!(op, BinOp::SetMinus | BinOp::SetCap | BinOp::SetCup) {
                    let hint = set_hint
                        .cloned()
                        .or_else(|| self.infer_set_expr_type(lhs, env))
                        .or_else(|| self.infer_set_expr_type(rhs, env));
                    let l = self.lower_value_expr_with_hint(
                        lhs,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let r = self.lower_value_expr_with_hint(
                        rhs,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let w = l.width(&self.vars, &self.inputs);
                    return match op {
                        BinOp::SetCap => Ok(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(l),
                            rhs: Box::new(r),
                            width: w,
                        }),
                        BinOp::SetCup => Ok(FlatExpr::Binary {
                            op: FlatBinOp::BitOr,
                            lhs: Box::new(l),
                            rhs: Box::new(r),
                            width: w,
                        }),
                        BinOp::SetMinus => Ok(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(l),
                            rhs: Box::new(FlatExpr::BitNot {
                                expr: Box::new(r),
                                width: w,
                            }),
                            width: w,
                        }),
                        _ => unreachable!(),
                    };
                }

                // Short-circuit boolean operators BEFORE lowering rhs so guards like
                // `m.type = "1b" /\ m.acc \in Q` never touch fields absent on other message variants.
                if matches!(op, BinOp::And | BinOp::Or | BinOp::Implies) {
                    let l_expr = self.lower_value_expr(lhs, env, at_val, allow_next)?;
                    match (op, &l_expr) {
                        (BinOp::And, FlatExpr::BoolConst(false)) => {
                            return Ok(FlatExpr::BoolConst(false));
                        }
                        (BinOp::Or, FlatExpr::BoolConst(true)) => {
                            return Ok(FlatExpr::BoolConst(true));
                        }
                        (BinOp::Implies, FlatExpr::BoolConst(false)) => {
                            return Ok(FlatExpr::BoolConst(true));
                        }
                        _ => {}
                    }
                    let r_expr = self.lower_value_expr(rhs, env, at_val, allow_next)?;
                    return Ok(match op {
                        BinOp::And => and_expr(l_expr, r_expr),
                        BinOp::Or => or_expr(l_expr, r_expr),
                        BinOp::Implies => implies_expr(l_expr, r_expr),
                        _ => unreachable!(),
                    });
                }

                // Tagged record set emptiness check: Q1bv = {}, {} = Q1bv, Q1bv # {}.
                if matches!(op, BinOp::Eq | BinOp::Neq) {
                    let is_empty_lhs = matches!(lhs.as_ref(), Expr::SetEnum(v) if v.is_empty());
                    let is_empty_rhs = matches!(rhs.as_ref(), Expr::SetEnum(v) if v.is_empty());
                    let rec_view = if is_empty_rhs {
                        self.try_resolve_record_set_view(lhs, env, at_val, allow_next)?
                    } else if is_empty_lhs {
                        self.try_resolve_record_set_view(rhs, env, at_val, allow_next)?
                    } else {
                        None
                    };
                    if let Some(entries) = rec_view {
                        let mut any_present = FlatExpr::BoolConst(false);
                        for e in entries {
                            any_present = or_expr(any_present, e.guard);
                        }
                        return Ok(if *op == BinOp::Eq {
                            not_expr(any_present)
                        } else {
                            any_present
                        });
                    }
                }

                // Propagate set / OptInt hint across `expr = {}` or `val = None`
                let eq_hint = if matches!(op, BinOp::Eq | BinOp::Neq) {
                    self.infer_set_expr_type(lhs, env)
                        .or_else(|| self.infer_set_expr_type(rhs, env))
                        .or_else(|| self.infer_opt_int_expr_type(lhs, env))
                        .or_else(|| self.infer_opt_int_expr_type(rhs, env))
                } else {
                    None
                };
                let l_expr = self.lower_value_expr_with_hint(
                    lhs,
                    env,
                    at_val,
                    allow_next,
                    eq_hint.as_ref(),
                )?;
                let r_expr = self.lower_value_expr_with_hint(
                    rhs,
                    env,
                    at_val,
                    allow_next,
                    eq_hint.as_ref(),
                )?;

                let is_signed = matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
                    && (self.expr_is_signed(lhs, &l_expr, env)
                        || self.expr_is_signed(rhs, &r_expr, env));

                // Constant folding for booleans and bitvectors (prunes dead branches like `YoutubeSteps == MaxRevokes > 0`).
                if let (
                    FlatExpr::BitVecConst {
                        value: a,
                        width: aw,
                    },
                    FlatExpr::BitVecConst { value: b, .. },
                ) = (&l_expr, &r_expr)
                {
                    let mask = if *aw >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << aw) - 1
                    };
                    let sa = sign_extend_i64(*a, *aw);
                    let sb = sign_extend_i64(*b, *aw);
                    match op {
                        BinOp::Eq => return Ok(FlatExpr::BoolConst(a == b)),
                        BinOp::Neq => return Ok(FlatExpr::BoolConst(a != b)),
                        BinOp::Lt => {
                            return Ok(FlatExpr::BoolConst(if is_signed { sa < sb } else { a < b }))
                        }
                        BinOp::Le => {
                            return Ok(FlatExpr::BoolConst(if is_signed {
                                sa <= sb
                            } else {
                                a <= b
                            }))
                        }
                        BinOp::Gt => {
                            return Ok(FlatExpr::BoolConst(if is_signed { sa > sb } else { a > b }))
                        }
                        BinOp::Ge => {
                            return Ok(FlatExpr::BoolConst(if is_signed {
                                sa >= sb
                            } else {
                                a >= b
                            }))
                        }
                        BinOp::Add => {
                            return Ok(FlatExpr::BitVecConst {
                                value: a.wrapping_add(*b) & mask,
                                width: *aw,
                            })
                        }
                        BinOp::Sub => {
                            return Ok(FlatExpr::BitVecConst {
                                value: a.wrapping_sub(*b) & mask,
                                width: *aw,
                            })
                        }
                        BinOp::Mul => {
                            return Ok(FlatExpr::BitVecConst {
                                value: a.wrapping_mul(*b) & mask,
                                width: *aw,
                            })
                        }
                        BinOp::Div => {
                            let val = if *b == 0 {
                                0
                            } else {
                                let ai = sign_extend_i128(*a, *aw);
                                (ai.div_euclid(*b as i128) as u64) & mask
                            };
                            return Ok(FlatExpr::BitVecConst {
                                value: val,
                                width: *aw,
                            });
                        }
                        BinOp::Mod => {
                            let val = if *b == 0 {
                                0
                            } else {
                                let ai = sign_extend_i128(*a, *aw);
                                (ai.rem_euclid(*b as i128) as u64) & mask
                            };
                            return Ok(FlatExpr::BitVecConst {
                                value: val,
                                width: *aw,
                            });
                        }
                        BinOp::Pow => {
                            let val = if let Ok(exp) = u32::try_from(*b) {
                                a.wrapping_pow(exp) & mask
                            } else {
                                0
                            };
                            return Ok(FlatExpr::BitVecConst {
                                value: val,
                                width: *aw,
                            });
                        }
                        _ => {}
                    }
                }
                if let (FlatExpr::BoolConst(a), FlatExpr::BoolConst(b)) = (&l_expr, &r_expr) {
                    if *op == BinOp::Iff {
                        return Ok(FlatExpr::BoolConst(a == b));
                    }
                }

                let (fop, width) = match op {
                    BinOp::And => return Ok(and_expr(l_expr, r_expr)),
                    BinOp::Or => return Ok(or_expr(l_expr, r_expr)),
                    BinOp::Implies => return Ok(implies_expr(l_expr, r_expr)),
                    BinOp::Iff => (FlatBinOp::Eq, 1),
                    BinOp::Eq => (FlatBinOp::Eq, 1),
                    BinOp::Neq => (FlatBinOp::Neq, 1),
                    BinOp::Lt => {
                        let w = l_expr.width(&self.vars, &self.inputs);
                        (
                            if is_signed {
                                FlatBinOp::Slt(w)
                            } else {
                                FlatBinOp::Ult
                            },
                            1,
                        )
                    }
                    BinOp::Le => {
                        let w = l_expr.width(&self.vars, &self.inputs);
                        (
                            if is_signed {
                                FlatBinOp::Slte(w)
                            } else {
                                FlatBinOp::Ulte
                            },
                            1,
                        )
                    }
                    BinOp::Gt => {
                        let w = l_expr.width(&self.vars, &self.inputs);
                        (
                            if is_signed {
                                FlatBinOp::Sgt(w)
                            } else {
                                FlatBinOp::Ugt
                            },
                            1,
                        )
                    }
                    BinOp::Ge => {
                        let w = l_expr.width(&self.vars, &self.inputs);
                        (
                            if is_signed {
                                FlatBinOp::Sgte(w)
                            } else {
                                FlatBinOp::Ugte
                            },
                            1,
                        )
                    }
                    BinOp::Add => (FlatBinOp::Add, l_expr.width(&self.vars, &self.inputs)),
                    BinOp::Sub => (FlatBinOp::Sub, l_expr.width(&self.vars, &self.inputs)),
                    BinOp::Mul => (FlatBinOp::Mul, l_expr.width(&self.vars, &self.inputs)),
                    BinOp::Div => (FlatBinOp::Udiv, l_expr.width(&self.vars, &self.inputs)),
                    BinOp::Mod => {
                        let w = l_expr.width(&self.vars, &self.inputs);
                        (FlatBinOp::Smod(w), w)
                    }
                    _ => return Err(format!("Unsupported binary op {:?}", op)),
                };
                Ok(FlatExpr::Binary {
                    op: fop,
                    lhs: Box::new(l_expr),
                    rhs: Box::new(r_expr),
                    width,
                })
            }

            Expr::Forall { var, domain, body } => {
                self.lower_quantifier_value(true, var, domain, body, env, at_val, allow_next)
            }

            Expr::Exists { var, domain, body } => {
                self.lower_quantifier_value(false, var, domain, body, env, at_val, allow_next)
            }

            Expr::Unchanged(items) if allow_next => {
                let mut acc = FlatExpr::BoolConst(true);
                for item in items {
                    let eq = self.lower_unchanged_predicate(item, env)?;
                    acc = and_expr(acc, eq);
                }
                Ok(acc)
            }

            other => Err(format!("Unsupported value expression: {:?}", other)),
        }
    }

    fn int_to_bitmask(&self, val: FlatExpr, width: u32) -> FlatExpr {
        if let FlatExpr::BitVecConst { value, .. } = val {
            let shifted = if value < 64 { 1u64 << value } else { 0 };
            let mask = if width >= 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            return FlatExpr::BitVecConst {
                value: shifted & mask,
                width,
            };
        }
        FlatExpr::Binary {
            op: FlatBinOp::Shl,
            lhs: Box::new(FlatExpr::BitVecConst { value: 1, width }),
            rhs: Box::new(val),
            width,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_to_bitmask(
        &self,
        int_expr: &Expr,
        elem_expr: &Expr,
        int_width: u32,
        universe: &[String],
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let tw = (int_width * (universe.len() as u32).max(1)).clamp(1, 64);
        let g_val = self.lower_value_expr(int_expr, env, at_val, allow_next)?;
        if let Some(elem) = self.try_resolve_static_elem(elem_expr, env) {
            let ei = universe.iter().position(|u| u == &elem).ok_or_else(|| {
                format!(
                    "Element '{}' not found in PairBitSet universe {:?}",
                    elem, universe
                )
            })? as u32;
            let base_shift = ei * int_width;
            if let FlatExpr::BitVecConst { value: g, .. } = g_val {
                let bit = base_shift as u64 + g;
                let v = if bit < 64 { 1u64 << bit } else { 0 };
                return Ok(FlatExpr::BitVecConst {
                    value: v,
                    width: tw,
                });
            }
            return Ok(FlatExpr::Binary {
                op: FlatBinOp::Shl,
                lhs: Box::new(FlatExpr::BitVecConst {
                    value: 1u64 << base_shift,
                    width: tw,
                }),
                rhs: Box::new(g_val),
                width: tw,
            });
        }
        // Dynamic second element (e.g. `rows[i].of`)
        let e_val = self.lower_value_expr(elem_expr, env, at_val, allow_next)?;
        let ew = e_val.width(&self.vars, &self.inputs);
        let mut base_mask = FlatExpr::BitVecConst {
            value: 0,
            width: tw,
        };
        for (ei, elem) in universe.iter().enumerate() {
            let ev = self.elem_to_u64(elem)?;
            let cond = FlatExpr::Binary {
                op: FlatBinOp::Eq,
                lhs: Box::new(e_val.clone()),
                rhs: Box::new(FlatExpr::BitVecConst {
                    value: ev,
                    width: ew,
                }),
                width: 1,
            };
            let lane_bit = FlatExpr::BitVecConst {
                value: 1u64 << ((ei as u32) * int_width),
                width: tw,
            };
            base_mask = FlatExpr::Ite {
                cond: Box::new(cond),
                then_br: Box::new(lane_bit),
                else_br: Box::new(base_mask),
                width: tw,
            };
        }
        Ok(FlatExpr::Binary {
            op: FlatBinOp::Shl,
            lhs: Box::new(base_mask),
            rhs: Box::new(g_val),
            width: tw,
        })
    }

    fn lower_set_map(
        &self,
        body: &Expr,
        binders: &[(String, Expr)],
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
        target_ty: &ScalarType,
    ) -> Result<FlatExpr, String> {
        let w = target_ty.bit_width();
        if binders.is_empty() {
            return match target_ty {
                ScalarType::PairBitSet {
                    int_width,
                    universe,
                } => {
                    if let Expr::Tuple(pair) = body {
                        if pair.len() == 2 {
                            return self.pair_to_bitmask(
                                &pair[0], &pair[1], *int_width, universe, env, at_val, allow_next,
                            );
                        }
                    }
                    Err(format!(
                        "Expected 2-tuple in PairBitSet SetMap, got {:?}",
                        body
                    ))
                }
                ScalarType::BitSet(univ) => self.elem_to_bitmask_in(body, univ, env, allow_next),
                _ => {
                    let v = self.lower_value_expr(body, env, at_val, allow_next)?;
                    Ok(self.int_to_bitmask(v, w))
                }
            };
        }
        let (var, dom) = &binders[0];
        let rest = &binders[1..];
        // Unwrap local binding for domain (e.g. `accts` bound to `{c}` or `L`).
        let resolved_dom = match dom {
            Expr::Ident(n) => match env.get(n) {
                Some(EnvVal::Expr(e)) => e,
                Some(EnvVal::LocalOp(d)) if d.params.is_empty() => &d.body,
                _ => dom,
            },
            _ => dom,
        };
        if let Expr::SetEnum(elems) = resolved_dom {
            let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
            for e in elems {
                let mut ce = env.clone();
                if let Some(st) = self.try_resolve_static_elem(e, env) {
                    ce.insert(var.clone(), EnvVal::ModelElem(st));
                } else {
                    ce.insert(var.clone(), EnvVal::Expr(e.clone()));
                }
                let sub = self.lower_set_map(body, rest, &ce, at_val, allow_next, target_ty)?;
                acc = FlatExpr::Binary {
                    op: FlatBinOp::BitOr,
                    lhs: Box::new(acc),
                    rhs: Box::new(sub),
                    width: w,
                };
            }
            return Ok(acc);
        }
        if let Expr::Ident(dname) = resolved_dom {
            if let Some(elems) = self.finite_sets.get(dname).cloned() {
                let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
                for elem in elems {
                    let mut ce = env.clone();
                    ce.insert(var.clone(), EnvVal::ModelElem(elem));
                    let sub = self.lower_set_map(body, rest, &ce, at_val, allow_next, target_ty)?;
                    acc = FlatExpr::Binary {
                        op: FlatBinOp::BitOr,
                        lhs: Box::new(acc),
                        rhs: Box::new(sub),
                        width: w,
                    };
                }
                return Ok(acc);
            }
        }
        // Dynamic BitSet domain (e.g., `{genOf(a) : a \in joiners}` or `{<<g, a>> : a \in L}`)
        let set_ty = self
            .infer_set_expr_type(dom, env)
            .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
        let dom_mask = self.lower_value_expr(dom, env, at_val, allow_next)?;
        let univ = match set_ty {
            ScalarType::BitSet(u) => u,
            _ => self.default_universe.clone(),
        };
        let dw = (univ.len() as u32).max(1);
        let mut acc = FlatExpr::BitVecConst { value: 0, width: w };
        for (i, elem) in univ.iter().enumerate() {
            let mut ce = env.clone();
            ce.insert(var.clone(), EnvVal::ModelElem(elem.clone()));
            let sub = self.lower_set_map(body, rest, &ce, at_val, allow_next, target_ty)?;
            let in_dom = FlatExpr::Binary {
                op: FlatBinOp::Neq,
                lhs: Box::new(FlatExpr::Binary {
                    op: FlatBinOp::BitAnd,
                    lhs: Box::new(dom_mask.clone()),
                    rhs: Box::new(FlatExpr::BitVecConst {
                        value: 1u64 << i,
                        width: dw,
                    }),
                    width: dw,
                }),
                rhs: Box::new(FlatExpr::BitVecConst {
                    value: 0,
                    width: dw,
                }),
                width: 1,
            };
            let guarded = FlatExpr::Ite {
                cond: Box::new(in_dom),
                then_br: Box::new(sub),
                else_br: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                width: w,
            };
            acc = FlatExpr::Binary {
                op: FlatBinOp::BitOr,
                lhs: Box::new(acc),
                rhs: Box::new(guarded),
                width: w,
            };
        }
        Ok(acc)
    }

    fn lower_big_union_set_map(
        &self,
        body: &Expr,
        binders: &[(String, Expr)],
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
        set_hint: Option<&ScalarType>,
    ) -> Result<FlatExpr, String> {
        if binders.is_empty() {
            return self.lower_value_expr_with_hint(body, env, at_val, allow_next, set_hint);
        }
        let (var, dom) = &binders[0];
        let rest = &binders[1..];
        let elems = self
            .try_expand_static_set_with_env(dom, env)
            .ok_or_else(|| format!("Unsupported UNION SetMap domain {:?}", dom))?;
        let mut acc: Option<FlatExpr> = None;
        for elem in elems {
            let mut ce = env.clone();
            ce.insert(var.clone(), EnvVal::ModelElem(elem));
            let sub =
                self.lower_big_union_set_map(body, rest, &ce, at_val, allow_next, set_hint)?;
            let w = sub.width(&self.vars, &self.inputs);
            acc = Some(match acc {
                None => sub,
                Some(prev) => FlatExpr::Binary {
                    op: FlatBinOp::BitOr,
                    lhs: Box::new(prev),
                    rhs: Box::new(sub),
                    width: w,
                },
            });
        }
        Ok(acc.unwrap_or(FlatExpr::BitVecConst {
            value: 0,
            width: set_hint
                .map(|t| t.bit_width())
                .unwrap_or_else(|| self.bitset_width()),
        }))
    }

    fn lower_unchanged_predicate(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Result<FlatExpr, String> {
        match expr {
            Expr::Tuple(elems) => {
                let mut acc = FlatExpr::BoolConst(true);
                for e in elems {
                    let eq = self.lower_unchanged_predicate(e, env)?;
                    acc = and_expr(acc, eq);
                }
                Ok(acc)
            }
            Expr::Ident(name) => {
                let resolved_name = match env.get(name) {
                    Some(EnvVal::VarRef(v)) => v.as_str(),
                    _ => name.as_str(),
                };
                if let Some(layout) = self.layouts.get(resolved_name) {
                    let mut ids = Vec::new();
                    layout.collect_var_ids(&mut ids);
                    let mut acc = FlatExpr::BoolConst(true);
                    for id in ids {
                        let eq = FlatExpr::Binary {
                            op: FlatBinOp::Eq,
                            lhs: Box::new(FlatExpr::NextVar(id)),
                            rhs: Box::new(FlatExpr::Var(id)),
                            width: 1,
                        };
                        acc = and_expr(acc, eq);
                    }
                    return Ok(acc);
                }
                if let Some(def) = self.defs.get(resolved_name) {
                    if def.params.is_empty() {
                        return self.lower_unchanged_predicate(&def.body, env);
                    }
                }
                Err(format!("Unknown identifier '{}' in UNCHANGED", name))
            }
            other => {
                let primed = self.prime_ast_expr(other);
                let eq_ast = Expr::Binary {
                    op: BinOp::Eq,
                    lhs: Box::new(primed),
                    rhs: Box::new(other.clone()),
                };
                self.lower_value_expr(&eq_ast, env, None, true)
            }
        }
    }

    fn prime_ast_expr(&self, expr: &Expr) -> Expr {
        let state_vars: BTreeSet<String> = self.layouts.keys().cloned().collect();
        let zero_arg_ops = state_dependent_zero_arg_ops(&self.module.defs, &state_vars);
        let mut bound = BTreeSet::new();
        prime_expr(expr, &state_vars, &zero_arg_ops, &mut bound)
    }

    fn flatten_property_conjuncts(
        &self,
        expr: &Expr,
        visited: &mut BTreeSet<String>,
        out: &mut Vec<Expr>,
    ) {
        match expr {
            Expr::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                self.flatten_property_conjuncts(lhs, visited, out);
                self.flatten_property_conjuncts(rhs, visited, out);
            }
            Expr::Ident(name) => {
                if !self.layouts.contains_key(name) && !visited.contains(name) {
                    if let Some(def) = self.defs.get(name) {
                        if def.params.is_empty() {
                            // Only unwrap when the target is itself a temporal/refinement spec,
                            // fairness formula, or conjunction of them, so ordinary state predicates
                            // stay concise unless needed.
                            if matches!(
                                def.body,
                                Expr::AlwaysAction { .. }
                                    | Expr::WeakFairness { .. }
                                    | Expr::StrongFairness { .. }
                                    | Expr::Ident(_)
                                    | Expr::Binary { op: BinOp::And, .. }
                            ) {
                                visited.insert(name.clone());
                                self.flatten_property_conjuncts(&def.body, visited, out);
                                visited.remove(name);
                                return;
                            }
                        }
                    }
                }
                out.push(expr.clone());
            }
            other => out.push(other.clone()),
        }
    }

    fn lower_subscript_stutter(&self, subscript: &str) -> Result<FlatExpr, String> {
        if let Some(rest) = subscript.strip_prefix("__tuple:") {
            let elems: Vec<Expr> = rest
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| Expr::Ident(s.to_string()))
                .collect();
            return self.lower_unchanged_predicate(&Expr::Tuple(elems), &BTreeMap::new());
        }
        if subscript == "__inline_vars" {
            return Ok(FlatExpr::BoolConst(false));
        }
        self.lower_unchanged_predicate(&Expr::Ident(subscript.to_string()), &BTreeMap::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_func_construct_app(
        &self,
        var: &str,
        domain: &Expr,
        body: &Expr,
        arg: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        // Handle multi-arg application `f[a, b]` (parsed as `Tuple([a, b])`) on nested FuncConstruct.
        let (head_arg, tail_arg): (&Expr, Option<Expr>) = match (arg, body) {
            (Expr::Tuple(targs), Expr::FuncConstruct { .. }) if targs.len() >= 2 => {
                let rest = if targs.len() == 2 {
                    targs[1].clone()
                } else {
                    Expr::Tuple(targs[1..].to_vec())
                };
                (&targs[0], Some(rest))
            }
            _ => (arg, None),
        };
        let eval_body = |child_env: &BTreeMap<String, EnvVal>| -> Result<FlatExpr, String> {
            if let (
                Some(ref rest),
                Expr::FuncConstruct {
                    var: v2,
                    domain: d2,
                    body: b2,
                },
            ) = (&tail_arg, body)
            {
                self.lower_func_construct_app(v2, d2, b2, rest, child_env, at_val, allow_next)
            } else {
                self.lower_value_expr(body, child_env, at_val, allow_next)
            }
        };

        if let Some(elem) = self.try_resolve_static_elem(head_arg, env) {
            let mut child_env = env.clone();
            child_env.insert(var.to_string(), EnvVal::ModelElem(elem));
            return eval_body(&child_env);
        }
        if let Some(elems) = self.try_expand_static_set_with_env(domain, env) {
            if !elems.is_empty() {
                let idx_flat = self.lower_value_expr(head_arg, env, at_val, allow_next)?;
                let idx_w = idx_flat.width(&self.vars, &self.inputs);
                let mut last_env = env.clone();
                last_env.insert(
                    var.to_string(),
                    EnvVal::ModelElem(elems.last().unwrap().clone()),
                );
                let mut acc = eval_body(&last_env)?;
                let vw = acc.width(&self.vars, &self.inputs);
                for elem in elems[..elems.len() - 1].iter().rev() {
                    let mut ce = env.clone();
                    ce.insert(var.to_string(), EnvVal::ModelElem(elem.clone()));
                    let v = eval_body(&ce)?;
                    let ev = self.elem_to_u64(elem)?;
                    let cond = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(idx_flat.clone()),
                        rhs: Box::new(FlatExpr::BitVecConst {
                            value: ev,
                            width: idx_w,
                        }),
                        width: 1,
                    };
                    acc = FlatExpr::Ite {
                        cond: Box::new(cond),
                        then_br: Box::new(v),
                        else_br: Box::new(acc),
                        width: vw,
                    };
                }
                return Ok(acc);
            }
        }
        // Direct substitution fallback for record/tuple/composite domains
        // (e.g. `CanServiceCall[e, call]` where `c \in ElevatorCall`).
        {
            if let Some((fields, fenv)) = self.resolve_record_expr_fields(head_arg, env) {
                let mut rec_map = BTreeMap::new();
                let mut all_ok = true;
                for (k, v) in fields {
                    if let Ok(fe) = self.lower_value_expr(&v, fenv, at_val, allow_next) {
                        let set_ty = self.infer_set_expr_type(&v, fenv);
                        rec_map.insert(k, EnvVal::FlatVal { expr: fe, set_ty });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::StaticRecord(rec_map));
                    if let Ok(res) = eval_body(&child_env) {
                        return Ok(res);
                    }
                }
            }
            let mut child_env = env.clone();
            child_env.insert(
                var.to_string(),
                EnvVal::ClosureExpr(head_arg.clone(), env.clone()),
            );
            if let Ok(res) = eval_body(&child_env) {
                return Ok(res);
            }
        }
        Err(format!(
            "Unsupported function constructor application '[{} \\in {:?} |-> ...][{:?}]'",
            var, domain, arg
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_func_except_app(
        &self,
        base: &Expr,
        updates: &[(Vec<ExceptStep>, Expr)],
        arg: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let base_app = Expr::FuncApp {
            func: Box::new(base.clone()),
            arg: Box::new(arg.clone()),
        };
        let mut acc = self.lower_value_expr(&base_app, env, at_val, allow_next)?;
        let static_arg = self.try_resolve_static_elem(arg, env);
        let mut arg_flat_cache: Option<FlatExpr> = None;

        for (steps, val_expr) in updates {
            if steps.len() != 1 {
                return Err(format!(
                    "Unsupported multi-step EXCEPT in inline function application: {:?}",
                    steps
                ));
            }
            let ExceptStep::Index(key_expr) = &steps[0] else {
                return Err(format!(
                    "Unsupported field EXCEPT in inline function application: {:?}",
                    steps
                ));
            };
            if let (Some(sa), Some(sk)) = (
                static_arg.as_ref(),
                self.try_resolve_static_elem(key_expr, env),
            ) {
                if sa == &sk {
                    acc = self.lower_value_expr(val_expr, env, Some(&acc), allow_next)?;
                }
                continue;
            }
            let af = match &arg_flat_cache {
                Some(v) => v.clone(),
                None => {
                    let v = self.lower_value_expr(arg, env, at_val, allow_next)?;
                    arg_flat_cache = Some(v.clone());
                    v
                }
            };
            let kf = self.lower_value_expr(key_expr, env, at_val, allow_next)?;
            let cond = FlatExpr::Binary {
                op: FlatBinOp::Eq,
                lhs: Box::new(af),
                rhs: Box::new(kf),
                width: 1,
            };
            let new_val = self.lower_value_expr(val_expr, env, Some(&acc), allow_next)?;
            let vw = new_val.width(&self.vars, &self.inputs);
            acc = FlatExpr::Ite {
                cond: Box::new(cond),
                then_br: Box::new(new_val),
                else_br: Box::new(acc),
                width: vw,
            };
        }
        Ok(acc)
    }

    fn infer_func_domain_elems(
        &self,
        expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
    ) -> Option<Vec<String>> {
        match expr {
            Expr::FuncConstruct { domain, .. } => self.try_expand_static_set_with_env(domain, env),
            Expr::FuncExcept { base, .. } => self.infer_func_domain_elems(base, env),
            Expr::Ident(name) | Expr::Prime(name) => {
                if let Some(VarLayout::Map { slots, .. }) = self.layouts.get(name) {
                    return Some(slots.keys().cloned().collect());
                }
                if let Some(def) = self.defs.get(name) {
                    if def.params.is_empty() {
                        return self.infer_func_domain_elems(&def.body, env);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn is_inline_func_expr(&self, expr: &Expr) -> bool {
        match expr {
            Expr::FuncConstruct { .. } | Expr::FuncExcept { .. } => true,
            Expr::Ident(name) if !self.layouts.contains_key(name) => self
                .defs
                .get(name)
                .is_some_and(|d| d.params.is_empty() && self.is_inline_func_expr(&d.body)),
            _ => false,
        }
    }

    fn try_lower_func_eq(
        &self,
        lhs: &Expr,
        rhs: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<Option<FlatExpr>, String> {
        if !self.is_inline_func_expr(lhs) && !self.is_inline_func_expr(rhs) {
            return Ok(None);
        }
        let Some(elems) = self
            .infer_func_domain_elems(lhs, env)
            .or_else(|| self.infer_func_domain_elems(rhs, env))
        else {
            return Ok(None);
        };
        let mut acc = FlatExpr::BoolConst(true);
        let synth_var = "__zorn_func_eq_dom".to_string();
        let arg_expr = Expr::Ident(synth_var.clone());
        let l_app = Expr::FuncApp {
            func: Box::new(lhs.clone()),
            arg: Box::new(arg_expr.clone()),
        };
        let r_app = Expr::FuncApp {
            func: Box::new(rhs.clone()),
            arg: Box::new(arg_expr),
        };
        let eq_ast = Expr::Binary {
            op: BinOp::Eq,
            lhs: Box::new(l_app),
            rhs: Box::new(r_app),
        };
        for elem in elems {
            let mut child_env = env.clone();
            child_env.insert(synth_var.clone(), EnvVal::ModelElem(elem));
            let term = self.lower_value_expr(&eq_ast, &child_env, at_val, allow_next)?;
            acc = and_expr(acc, term);
        }
        Ok(Some(acc))
    }

    fn try_lower_aggregate_eq(
        &self,
        lhs: &Expr,
        rhs: &Expr,
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<Option<FlatExpr>, String> {
        let lhs_layout = match self.resolve_static_layout(lhs, env) {
            Some(l) if !matches!(l, VarLayout::Scalar(_)) => l,
            _ => {
                // Also handle primed var ref (`r2 = rhs` where `r2` is `PrimedVarRef`)
                if let Some(vname) = self.resolve_primed_lhs(lhs, env) {
                    match self.layouts.get(&vname) {
                        Some(l) if !matches!(l, VarLayout::Scalar(_)) => l.clone(),
                        _ => return Ok(None),
                    }
                } else {
                    return Ok(None);
                }
            }
        };

        let lhs_val = if let Some(vname) = self.resolve_primed_lhs(lhs, env) {
            self.layouts.get(&vname).unwrap().to_val(true)
        } else {
            self.lower_layout_expr(lhs, &lhs_layout, env, allow_next)?
        };
        let rhs_val = self.lower_layout_expr(rhs, &lhs_layout, env, allow_next)?;
        Ok(Some(self.layout_val_eq(&lhs_val, &rhs_val)))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn lower_binary_op_arg(
        &self,
        op_arg: &Expr,
        a: FlatExpr,
        b: FlatExpr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let (params, body) = match op_arg {
            Expr::Lambda { params, body } if params.len() == 2 => {
                (params.clone(), (**body).clone())
            }
            Expr::Ident(op_name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(op_name) {
                    if d.params.len() == 2 {
                        (d.params.clone(), d.body.clone())
                    } else {
                        return Err(format!("Binary op '{}' must take 2 args", op_name));
                    }
                } else if let Some(d) = self.defs.get(op_name) {
                    if d.params.len() == 2 {
                        (d.params.clone(), d.body.clone())
                    } else {
                        return Err(format!("Binary op '{}' must take 2 args", op_name));
                    }
                } else {
                    return Err(format!("Unknown binary operator '{}'", op_name));
                }
            }
            other => {
                return Err(format!(
                    "Expected binary operator or LAMBDA(x, y), got {:?}",
                    other
                ))
            }
        };
        let mut child_env = env.clone();
        child_env.insert(
            params[0].clone(),
            EnvVal::FlatVal {
                expr: a,
                set_ty: None,
            },
        );
        child_env.insert(
            params[1].clone(),
            EnvVal::FlatVal {
                expr: b,
                set_ty: None,
            },
        );
        self.lower_value_expr(&body, &child_env, at_val, allow_next)
    }

    fn lower_unary_pred_arg(
        &self,
        pred_arg: &Expr,
        x: EnvVal,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let (param, body) = match pred_arg {
            Expr::Lambda { params, body } if params.len() == 1 => {
                (params[0].clone(), (**body).clone())
            }
            Expr::Ident(op_name) => {
                if let Some(EnvVal::LocalOp(d)) = env.get(op_name) {
                    if d.params.len() == 1 {
                        (d.params[0].clone(), d.body.clone())
                    } else {
                        return Err(format!("Predicate '{}' must take 1 arg", op_name));
                    }
                } else if let Some(d) = self.defs.get(op_name) {
                    if d.params.len() == 1 {
                        (d.params[0].clone(), d.body.clone())
                    } else {
                        return Err(format!("Predicate '{}' must take 1 arg", op_name));
                    }
                } else {
                    return Err(format!("Unknown predicate '{}'", op_name));
                }
            }
            other => {
                return Err(format!(
                    "Expected unary predicate or LAMBDA(x), got {:?}",
                    other
                ))
            }
        };
        let mut child_env = env.clone();
        child_env.insert(param, x);
        self.lower_value_expr(&body, &child_env, at_val, allow_next)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fold_on_set(
        &self,
        op_arg: &Expr,
        base_expr: &Expr,
        func_opt: Option<&Expr>,
        set_expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let mut acc = self.lower_value_expr(base_expr, env, at_val, allow_next)?;
        if let Some(elems) = self.try_expand_static_set_with_env(set_expr, env) {
            for e in elems {
                let mut child_env = env.clone();
                child_env.insert("__fold_x".to_string(), EnvVal::ModelElem(e));
                let item_ast = if let Some(f) = func_opt {
                    Expr::FuncApp {
                        func: Box::new(f.clone()),
                        arg: Box::new(Expr::Ident("__fold_x".to_string())),
                    }
                } else {
                    Expr::Ident("__fold_x".to_string())
                };
                let item_fe = self.lower_value_expr(&item_ast, &child_env, at_val, allow_next)?;
                acc = self.lower_binary_op_arg(op_arg, item_fe, acc, env, at_val, allow_next)?;
            }
            return Ok(acc);
        }
        // Dynamic subset of DOMAIN f (e.g. `FoldFunctionOnSet(+, 0, counter, Rng(token.pos+1, N-1))`)
        if let Some(f) = func_opt {
            let dom_expr = Expr::Domain(Box::new(f.clone()));
            if let Some(dom_elems) = self.try_expand_static_set_with_env(&dom_expr, env) {
                for e in dom_elems {
                    let mut child_env = env.clone();
                    child_env.insert("__fold_x".to_string(), EnvVal::ModelElem(e));
                    let elem_ast = Expr::Ident("__fold_x".to_string());
                    let in_s =
                        self.lower_membership(&elem_ast, set_expr, &child_env, at_val, allow_next)?;
                    let item_ast = Expr::FuncApp {
                        func: Box::new(f.clone()),
                        arg: Box::new(elem_ast),
                    };
                    let item_fe =
                        self.lower_value_expr(&item_ast, &child_env, at_val, allow_next)?;
                    let next_acc = self.lower_binary_op_arg(
                        op_arg,
                        item_fe,
                        acc.clone(),
                        env,
                        at_val,
                        allow_next,
                    )?;
                    let aw = next_acc.width(&self.vars, &self.inputs);
                    acc = FlatExpr::Ite {
                        cond: Box::new(in_s),
                        then_br: Box::new(next_acc),
                        else_br: Box::new(acc),
                        width: aw,
                    };
                }
                return Ok(acc);
            }
        }
        // Dynamic BitSet or IntBitSet
        let set_ty = self
            .infer_set_expr_type(set_expr, env)
            .ok_or_else(|| format!("Unsupported FoldSet domain {:?}", set_expr))?;
        let s_fe = self.lower_value_expr(set_expr, env, at_val, allow_next)?;
        let sw = s_fe.width(&self.vars, &self.inputs);
        let items: Vec<(u32, EnvVal)> = match set_ty {
            ScalarType::BitSet(univ) => univ
                .into_iter()
                .enumerate()
                .map(|(i, e)| (i as u32, EnvVal::ModelElem(e)))
                .collect(),
            ScalarType::IntBitSet(w) => (0..w).map(|i| (i, EnvVal::IntVal(i as u64))).collect(),
            _ => return Err(format!("Unsupported dynamic FoldSet domain {:?}", set_expr)),
        };
        for (bit_i, ev) in items {
            let bit_set = FlatExpr::Binary {
                op: FlatBinOp::Neq,
                lhs: Box::new(FlatExpr::Binary {
                    op: FlatBinOp::BitAnd,
                    lhs: Box::new(s_fe.clone()),
                    rhs: Box::new(FlatExpr::BitVecConst {
                        value: 1u64 << bit_i,
                        width: sw,
                    }),
                    width: sw,
                }),
                rhs: Box::new(FlatExpr::BitVecConst {
                    value: 0,
                    width: sw,
                }),
                width: 1,
            };
            let mut child_env = env.clone();
            child_env.insert("__fold_x".to_string(), ev);
            let item_ast = if let Some(f) = func_opt {
                Expr::FuncApp {
                    func: Box::new(f.clone()),
                    arg: Box::new(Expr::Ident("__fold_x".to_string())),
                }
            } else {
                Expr::Ident("__fold_x".to_string())
            };
            let item_fe = self.lower_value_expr(&item_ast, &child_env, at_val, allow_next)?;
            let next_acc =
                self.lower_binary_op_arg(op_arg, item_fe, acc.clone(), env, at_val, allow_next)?;
            let aw = next_acc.width(&self.vars, &self.inputs);
            acc = FlatExpr::Ite {
                cond: Box::new(bit_set),
                then_br: Box::new(next_acc),
                else_br: Box::new(acc),
                width: aw,
            };
        }
        Ok(acc)
    }

    fn lower_quantify(
        &self,
        set_expr: &Expr,
        pred_arg: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let iw = self.opts.int_width;
        let mut acc = FlatExpr::BitVecConst {
            value: 0,
            width: iw,
        };
        if let Some(elems) = self.try_expand_static_set_with_env(set_expr, env) {
            for e in elems {
                let pred = self.lower_unary_pred_arg(
                    pred_arg,
                    EnvVal::ModelElem(e),
                    env,
                    at_val,
                    allow_next,
                )?;
                let inc = FlatExpr::Ite {
                    cond: Box::new(pred),
                    then_br: Box::new(FlatExpr::BitVecConst {
                        value: 1,
                        width: iw,
                    }),
                    else_br: Box::new(FlatExpr::BitVecConst {
                        value: 0,
                        width: iw,
                    }),
                    width: iw,
                };
                acc = FlatExpr::Binary {
                    op: FlatBinOp::Add,
                    lhs: Box::new(acc),
                    rhs: Box::new(inc),
                    width: iw,
                };
            }
            return Ok(acc);
        }
        Err(format!("Unsupported Quantify domain {:?}", set_expr))
    }

    fn lower_seq_len(
        &self,
        seq_expr: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let iw = self.opts.int_width;
        if let Expr::Ident(id) = seq_expr {
            if let Some(EnvVal::LocalOp(d)) = env.get(id) {
                if d.params.is_empty() {
                    let mut next_env = env.clone();
                    next_env.remove(id);
                    return self.lower_seq_len(&d.body, &next_env, at_val, allow_next);
                }
            }
            if let Some(EnvVal::Expr(e)) = env.get(id) {
                let mut next_env = env.clone();
                next_env.remove(id);
                return self.lower_seq_len(e, &next_env, at_val, allow_next);
            }
        }
        if let Expr::Call { name, args } = seq_expr {
            if name == "Append" && args.len() == 2 {
                let base_len = self.lower_seq_len(&args[0], env, at_val, allow_next)?;
                return Ok(FlatExpr::Binary {
                    op: FlatBinOp::Add,
                    lhs: Box::new(base_len),
                    rhs: Box::new(FlatExpr::BitVecConst {
                        value: 1,
                        width: iw,
                    }),
                    width: iw,
                });
            }
            if name == "Tail" && args.len() == 1 {
                let base_len = self.lower_seq_len(&args[0], env, at_val, allow_next)?;
                return Ok(FlatExpr::Binary {
                    op: FlatBinOp::Sub,
                    lhs: Box::new(base_len),
                    rhs: Box::new(FlatExpr::BitVecConst {
                        value: 1,
                        width: iw,
                    }),
                    width: iw,
                });
            }
        }
        if let Expr::If {
            cond,
            then_br,
            else_br,
        } = seq_expr
        {
            let c = self.lower_value_expr(cond, env, at_val, allow_next)?;
            let t = self.lower_seq_len(then_br, env, at_val, allow_next)?;
            let e = self.lower_seq_len(else_br, env, at_val, allow_next)?;
            return Ok(FlatExpr::Ite {
                cond: Box::new(c),
                then_br: Box::new(t),
                else_br: Box::new(e),
                width: iw,
            });
        }
        if let Some(VarLayout::Seq { len_var, .. }) = self.resolve_static_layout(seq_expr, env) {
            let is_primed = matches!(seq_expr, Expr::Prime(_));
            return Ok(if is_primed && allow_next {
                FlatExpr::NextVar(len_var)
            } else {
                FlatExpr::Var(len_var)
            });
        }
        if let Expr::Tuple(elems) = seq_expr {
            return Ok(FlatExpr::BitVecConst {
                value: elems.len() as u64,
                width: iw,
            });
        }
        Err(format!("Len() argument {:?} is not a sequence", seq_expr))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_quantifier_value(
        &self,
        is_forall: bool,
        var: &str,
        domain: &Expr,
        body: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        // Function range or sequence element set: `\A v \in Range(f) : ...` / `ToSet(s)`
        if let Expr::Call { name, args } = domain {
            if (name == "Range" || name == "ToSet") && args.len() == 1 {
                if let Some(f_layout) = self.resolve_static_layout(&args[0], env) {
                    let f_val = self.lower_layout_expr(&args[0], &f_layout, env, allow_next)?;
                    let mut acc = FlatExpr::BoolConst(is_forall);
                    match f_val {
                        LayoutVal::Map { slots, .. } => {
                            for (_, v) in slots {
                                let bound = layout_val_to_env_val(&v)?;
                                let mut child_env = env.clone();
                                child_env.insert(var.to_string(), bound);
                                let term =
                                    self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                                acc = if is_forall {
                                    and_expr(acc, term)
                                } else {
                                    or_expr(acc, term)
                                };
                            }
                            return Ok(acc);
                        }
                        LayoutVal::Seq { len, elems } => {
                            let iw = self.opts.int_width;
                            for (i, v) in elems.iter().enumerate() {
                                let in_b = FlatExpr::Binary {
                                    op: FlatBinOp::Ult,
                                    lhs: Box::new(FlatExpr::BitVecConst {
                                        value: i as u64,
                                        width: iw,
                                    }),
                                    rhs: Box::new(len.clone()),
                                    width: 1,
                                };
                                let bound = layout_val_to_env_val(v)?;
                                let mut child_env = env.clone();
                                child_env.insert(var.to_string(), bound);
                                let term =
                                    self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                                acc = if is_forall {
                                    and_expr(acc, or_expr(not_expr(in_b), term))
                                } else {
                                    or_expr(acc, and_expr(in_b, term))
                                };
                            }
                            return Ok(acc);
                        }
                        _ => {}
                    }
                }
            }
        }

        // Bounded sequence index range: `\A i \in 1..Len(seq) : ...`
        if let Expr::Range { lo, hi } = domain {
            if let Some(seq_name) = is_len_call(hi) {
                if let Some(VarLayout::Seq {
                    len_var, max_len, ..
                }) = self.layouts.get(&seq_name)
                {
                    let lo_int = match lo.as_ref() {
                        Expr::Int(v) => *v as usize,
                        _ => 1,
                    };
                    let mut acc = FlatExpr::BoolConst(is_forall);
                    for idx in lo_int..=*max_len {
                        let in_bounds = FlatExpr::Binary {
                            op: FlatBinOp::Ulte,
                            lhs: Box::new(FlatExpr::BitVecConst {
                                value: idx as u64,
                                width: self.opts.int_width,
                            }),
                            rhs: Box::new(FlatExpr::Var(*len_var)),
                            width: 1,
                        };
                        let mut child_env = env.clone();
                        child_env.insert(var.to_string(), EnvVal::ModelElem(idx.to_string()));
                        let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                        if is_forall {
                            acc = and_expr(acc, implies_expr(in_bounds, term));
                        } else {
                            acc = or_expr(acc, and_expr(in_bounds, term));
                        }
                    }
                    return Ok(acc);
                }
            }
        }

        // Dynamic integer range (e.g. `\E j \in 0..tpos : color[j] = "black"` in EWD840)
        if let Expr::Range { lo, hi } = domain {
            if let (Some(l), Some(h)) = (
                eval_const_u64(lo, &self.constants),
                eval_const_u64(hi, &self.constants),
            ) {
                if h >= l && (h - l) <= 64 {
                    let mut acc = FlatExpr::BoolConst(is_forall);
                    for v in l..=h {
                        let mut child_env = env.clone();
                        child_env.insert(var.to_string(), EnvVal::ModelElem(v.to_string()));
                        let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                        acc = if is_forall {
                            and_expr(acc, term)
                        } else {
                            or_expr(acc, term)
                        };
                    }
                    return Ok(acc);
                }
            }
            if let Some(l) = eval_const_u64(lo, &self.constants) {
                // Bound dynamic upper limit using the largest numeric element in finite_sets.
                let max_hi = self
                    .finite_sets
                    .values()
                    .flat_map(|vs| vs.iter().filter_map(|s| s.parse::<u64>().ok()))
                    .max()
                    .unwrap_or(l + 8);
                let hi_flat = self.lower_value_expr(hi, env, at_val, allow_next)?;
                let hw = hi_flat.width(&self.vars, &self.inputs);
                let mut acc = FlatExpr::BoolConst(is_forall);
                for v in l..=max_hi {
                    let in_bounds = FlatExpr::Binary {
                        op: FlatBinOp::Ulte,
                        lhs: Box::new(FlatExpr::BitVecConst {
                            value: v,
                            width: hw,
                        }),
                        rhs: Box::new(hi_flat.clone()),
                        width: 1,
                    };
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(v.to_string()));
                    let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                    acc = if is_forall {
                        and_expr(acc, implies_expr(in_bounds, term))
                    } else {
                        or_expr(acc, and_expr(in_bounds, term))
                    };
                }
                return Ok(acc);
            }
        }

        // Tagged record set or filtered record-set view
        if let Some(entries) = self.try_resolve_record_set_view(domain, env, at_val, allow_next)? {
            let mut acc = FlatExpr::BoolConst(is_forall);
            for entry in entries {
                if matches!(entry.guard, FlatExpr::BoolConst(false)) {
                    continue;
                }
                let mut child_env = env.clone();
                child_env.insert(var.to_string(), EnvVal::StaticRecord(entry.fields));
                let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                acc = if is_forall {
                    and_expr(acc, implies_expr(entry.guard, term))
                } else {
                    or_expr(acc, and_expr(entry.guard, term))
                };
            }
            return Ok(acc);
        }

        // Static filtered power set (e.g. `Quorum == {Q \in SUBSET Acceptor : ...}`)
        if let Some((univ, masks)) = self.try_expand_static_bitset_family(domain, env)? {
            let mut acc = FlatExpr::BoolConst(is_forall);
            for mask in masks {
                let mut child_env = env.clone();
                child_env.insert(
                    var.to_string(),
                    EnvVal::BitSetMask {
                        mask,
                        universe: univ.clone(),
                    },
                );
                let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                acc = if is_forall {
                    and_expr(acc, term)
                } else {
                    or_expr(acc, term)
                };
            }
            return Ok(acc);
        }

        // Static finite set (`RM`, `Node`, `P`, `DOMAIN f`, `Node \ {i}`, etc.)
        if let Some(elems) = self.try_expand_static_set_with_env(domain, env) {
            let mut acc = FlatExpr::BoolConst(is_forall);
            for elem in elems {
                let mut child_env = env.clone();
                child_env.insert(var.to_string(), EnvVal::ModelElem(elem));
                let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                acc = if is_forall {
                    and_expr(acc, term)
                } else {
                    or_expr(acc, term)
                };
            }
            return Ok(acc);
        }

        // Dynamic bitmask (`Kept`, `Shown`, `r.todo`, `files`, `accepted`, etc.)
        let set_ty = self
            .infer_set_expr_type(domain, env)
            .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
        let mask = self.lower_value_expr(domain, env, at_val, allow_next)?;
        match set_ty {
            ScalarType::IntBitSet(w) => {
                let mut acc = FlatExpr::BoolConst(is_forall);
                for val in 0..w {
                    let in_dom = FlatExpr::Binary {
                        op: FlatBinOp::Neq,
                        lhs: Box::new(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(mask.clone()),
                            rhs: Box::new(FlatExpr::BitVecConst {
                                value: 1u64 << val,
                                width: w,
                            }),
                            width: w,
                        }),
                        rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                        width: 1,
                    };
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::IntVal(val as u64));
                    let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                    if is_forall {
                        acc = and_expr(acc, implies_expr(in_dom, term));
                    } else {
                        acc = or_expr(acc, and_expr(in_dom, term));
                    }
                }
                Ok(acc)
            }
            ScalarType::BitSet(univ) => {
                let width = (univ.len() as u32).max(1);
                let mut acc = FlatExpr::BoolConst(is_forall);
                for (i, elem) in univ.iter().enumerate() {
                    let in_dom = FlatExpr::Binary {
                        op: FlatBinOp::Neq,
                        lhs: Box::new(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(mask.clone()),
                            rhs: Box::new(FlatExpr::BitVecConst {
                                value: 1u64 << i,
                                width,
                            }),
                            width,
                        }),
                        rhs: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                        width: 1,
                    };
                    let mut child_env = env.clone();
                    child_env.insert(var.to_string(), EnvVal::ModelElem(elem.clone()));
                    let term = self.lower_value_expr(body, &child_env, at_val, allow_next)?;
                    if is_forall {
                        acc = and_expr(acc, implies_expr(in_dom, term));
                    } else {
                        acc = or_expr(acc, and_expr(in_dom, term));
                    }
                }
                Ok(acc)
            }
            _ => Err(format!("Unsupported quantifier domain {:?}", domain)),
        }
    }

    fn lower_membership(
        &self,
        lhs: &Expr,
        rhs: &Expr,
        env: &BTreeMap<String, EnvVal>,
        at_val: Option<&FlatExpr>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let resolved_rhs = match rhs {
            Expr::Ident(name) if name != "BOOLEAN" => self
                .defs
                .get(name)
                .filter(|d| d.params.is_empty())
                .map(|d| &d.body)
                .unwrap_or(rhs),
            _ => rhs,
        };

        // Conditional RHS set (e.g. `reStamp \in (IF cond THEN BOOLEAN ELSE {FALSE})`)
        if let Expr::If {
            cond,
            then_br,
            else_br,
        } = resolved_rhs
        {
            let c = self.lower_value_expr(cond, env, at_val, allow_next)?;
            let t = self.lower_membership(lhs, then_br, env, at_val, allow_next)?;
            let e = self.lower_membership(lhs, else_br, env, at_val, allow_next)?;
            return Ok(FlatExpr::Ite {
                cond: Box::new(c),
                then_br: Box::new(t),
                else_br: Box::new(e),
                width: 1,
            });
        }

        // `x \in BOOLEAN | Nat | Int` -> always true for typed scalar slots
        if matches!(resolved_rhs, Expr::Ident(n) if matches!(n.as_str(), "BOOLEAN" | "Nat" | "Int"))
        {
            return Ok(FlatExpr::BoolConst(true));
        }

        // `rec \in [f1 : S1, f2 : S2]` -> `rec.f1 \in S1 /\ rec.f2 \in S2`
        if let Expr::RecordSet(fields) = resolved_rhs {
            let mut acc = FlatExpr::BoolConst(true);
            for (fname, fset) in fields {
                let fa = Expr::FieldAccess {
                    base: Box::new(lhs.clone()),
                    field: fname.clone(),
                };
                let term = self.lower_membership(&fa, fset, env, at_val, allow_next)?;
                acc = and_expr(acc, term);
            }
            return Ok(acc);
        }

        // Tagged record set membership (rec in msgs / Q1b)
        if let Some(entries) = self.try_resolve_record_set_view(rhs, env, at_val, allow_next)? {
            return self.lower_record_membership_in_view(lhs, &entries, env, allow_next);
        }

        // Range / ToSet membership: x \in Range(f) <-> \E __r \in Range(f) : x = __r
        if let Expr::Call { name, args } = resolved_rhs {
            if (name == "Range" || name == "ToSet") && args.len() == 1 {
                let eq = Expr::Binary {
                    op: BinOp::Eq,
                    lhs: Box::new(lhs.clone()),
                    rhs: Box::new(Expr::Ident("__rng_v".to_string())),
                };
                return self.lower_quantifier_value(
                    false,
                    "__rng_v",
                    resolved_rhs,
                    &eq,
                    env,
                    at_val,
                    allow_next,
                );
            }
        }

        // Union membership: x in (A cup B) -> (x in A) or (x in B)
        if let Expr::Binary {
            op: BinOp::SetCup,
            lhs: rl,
            rhs: rr,
        } = resolved_rhs
        {
            let a = self.lower_membership(lhs, rl, env, at_val, allow_next)?;
            let b = self.lower_membership(lhs, rr, env, at_val, allow_next)?;
            return Ok(or_expr(a, b));
        }

        // `f \in [D -> C]` -> `\A d \in D : f[d] \in C`
        if let Expr::FuncSet { domain, codomain } = resolved_rhs {
            if let Some(elems) = self.try_expand_static_set_with_env(domain, env) {
                let mut acc = FlatExpr::BoolConst(true);
                for elem in elems {
                    let arg_expr = if let Ok(n) = elem.parse::<u64>() {
                        Expr::Int(n)
                    } else {
                        Expr::Str(elem.clone())
                    };
                    let app = Expr::FuncApp {
                        func: Box::new(lhs.clone()),
                        arg: Box::new(arg_expr),
                    };
                    let m = self.lower_membership(&app, codomain, env, at_val, allow_next)?;
                    acc = and_expr(acc, m);
                }
                return Ok(acc);
            }
        }

        // `s \in Seq(ElemSet)` -> `\A i \in 1..Len(s) : s[i] \in ElemSet`
        if let Expr::Call { name, args } = resolved_rhs {
            if name == "Seq" && args.len() == 1 {
                if let Some(VarLayout::Seq { max_len, .. }) = self.resolve_static_layout(lhs, env) {
                    let len_fe = self.lower_seq_len(lhs, env, at_val, allow_next)?;
                    let iw = len_fe.width(&self.vars, &self.inputs);
                    let mut acc = FlatExpr::BoolConst(true);
                    for idx in 1..=max_len {
                        let in_b = FlatExpr::Binary {
                            op: FlatBinOp::Ulte,
                            lhs: Box::new(FlatExpr::BitVecConst {
                                value: idx as u64,
                                width: iw,
                            }),
                            rhs: Box::new(len_fe.clone()),
                            width: 1,
                        };
                        let elem_app = Expr::FuncApp {
                            func: Box::new(lhs.clone()),
                            arg: Box::new(Expr::Int(idx as u64)),
                        };
                        let m =
                            self.lower_membership(&elem_app, &args[0], env, at_val, allow_next)?;
                        acc = and_expr(acc, implies_expr(in_b, m));
                    }
                    return Ok(acc);
                }
            }
        }

        // `<<a, b>> \in A \X B` or tuple-layout `x \in A \X B` -> `(x[1] \in A) /\ (x[2] \in B)`
        if let Expr::Cartesian(parts) = resolved_rhs {
            if let Expr::Tuple(elems) = lhs {
                if elems.len() == parts.len() {
                    let mut acc = FlatExpr::BoolConst(true);
                    for (e, p) in elems.iter().zip(parts.iter()) {
                        let m = self.lower_membership(e, p, env, at_val, allow_next)?;
                        acc = and_expr(acc, m);
                    }
                    return Ok(acc);
                }
            }
            if let Some(VarLayout::Record(fields)) = self.resolve_static_layout(lhs, env) {
                if (1..=parts.len()).all(|i| fields.contains_key(&i.to_string())) {
                    let mut acc = FlatExpr::BoolConst(true);
                    for (idx, p) in parts.iter().enumerate() {
                        let item = Expr::FuncApp {
                            func: Box::new(lhs.clone()),
                            arg: Box::new(Expr::Int((idx + 1) as u64)),
                        };
                        let m = self.lower_membership(&item, p, env, at_val, allow_next)?;
                        acc = and_expr(acc, m);
                    }
                    return Ok(acc);
                }
            }
        }

        // `x \in SUBSET S`, `x \in (SUBSET S \ {{}})`, `x \in lo..hi`
        match resolved_rhs {
            Expr::Subset(inner) => {
                let resolved_inner = match inner.as_ref() {
                    Expr::Ident(n) => self
                        .defs
                        .get(n)
                        .filter(|d| d.params.is_empty())
                        .map(|d| &d.body)
                        .unwrap_or(inner.as_ref()),
                    other => other,
                };
                if let Expr::Cartesian(parts) = resolved_inner {
                    if parts.len() == 2 {
                        if let Some(ScalarType::PairBitSet {
                            int_width,
                            universe,
                        }) = self.infer_set_expr_type(lhs, env)
                        {
                            let l = self.lower_value_expr_with_hint(
                                lhs,
                                env,
                                at_val,
                                allow_next,
                                Some(&ScalarType::PairBitSet {
                                    int_width,
                                    universe: universe.clone(),
                                }),
                            )?;
                            let w = l.width(&self.vars, &self.inputs);
                            let valid_a: Vec<u32> = self
                                .try_expand_static_set_with_env(&parts[0], env)
                                .map(|vs| {
                                    vs.into_iter()
                                        .filter_map(|s| s.parse::<u32>().ok())
                                        .filter(|&v| v < int_width)
                                        .collect()
                                })
                                .unwrap_or_else(|| (0..int_width).collect());
                            let valid_b: Vec<usize> = self
                                .try_expand_static_set_with_env(&parts[1], env)
                                .map(|vs| {
                                    vs.into_iter()
                                        .filter_map(|s| universe.iter().position(|u| u == &s))
                                        .collect()
                                })
                                .unwrap_or_else(|| (0..universe.len()).collect());
                            let mut valid_mask = 0u64;
                            for &ei in &valid_b {
                                for &bv in &valid_a {
                                    let bit = (ei as u32) * int_width + bv;
                                    if bit < 64 {
                                        valid_mask |= 1u64 << bit;
                                    }
                                }
                            }
                            let full = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                            let invalid_mask = full & !valid_mask;
                            if invalid_mask == 0 {
                                return Ok(FlatExpr::BoolConst(true));
                            }
                            return Ok(FlatExpr::Binary {
                                op: FlatBinOp::Eq,
                                lhs: Box::new(FlatExpr::Binary {
                                    op: FlatBinOp::BitAnd,
                                    lhs: Box::new(l),
                                    rhs: Box::new(FlatExpr::BitVecConst {
                                        value: invalid_mask,
                                        width: w,
                                    }),
                                    width: w,
                                }),
                                rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                                width: 1,
                            });
                        }
                    }
                }
                let hint = self
                    .infer_set_expr_type(lhs, env)
                    .or_else(|| self.infer_set_expr_type(inner, env));
                let l =
                    self.lower_value_expr_with_hint(lhs, env, at_val, allow_next, hint.as_ref())?;
                let r =
                    self.lower_value_expr_with_hint(inner, env, at_val, allow_next, hint.as_ref())?;
                let w = l.width(&self.vars, &self.inputs);
                return Ok(FlatExpr::Binary {
                    op: FlatBinOp::Eq,
                    lhs: Box::new(FlatExpr::Binary {
                        op: FlatBinOp::BitAnd,
                        lhs: Box::new(l),
                        rhs: Box::new(FlatExpr::BitNot {
                            expr: Box::new(r),
                            width: w,
                        }),
                        width: w,
                    }),
                    rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                    width: 1,
                });
            }
            Expr::Binary {
                op: BinOp::SetMinus,
                lhs: s_lhs,
                rhs: s_rhs,
            } if matches!(s_lhs.as_ref(), Expr::Subset(_)) => {
                if let Expr::Subset(inner) = s_lhs.as_ref() {
                    let hint = self
                        .infer_set_expr_type(lhs, env)
                        .or_else(|| self.infer_set_expr_type(inner, env));
                    let l = self.lower_value_expr_with_hint(
                        lhs,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let r = self.lower_value_expr_with_hint(
                        inner,
                        env,
                        at_val,
                        allow_next,
                        hint.as_ref(),
                    )?;
                    let w = l.width(&self.vars, &self.inputs);
                    let sub = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(FlatExpr::Binary {
                            op: FlatBinOp::BitAnd,
                            lhs: Box::new(l.clone()),
                            rhs: Box::new(FlatExpr::BitNot {
                                expr: Box::new(r),
                                width: w,
                            }),
                            width: w,
                        }),
                        rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                        width: 1,
                    };
                    let excl_empty = matches!(
                        s_rhs.as_ref(),
                        Expr::SetEnum(v) if v.len() == 1 && matches!(&v[0], Expr::SetEnum(e) if e.is_empty())
                    );
                    if excl_empty {
                        let non_empty = FlatExpr::Binary {
                            op: FlatBinOp::Neq,
                            lhs: Box::new(l),
                            rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                            width: 1,
                        };
                        return Ok(and_expr(sub, non_empty));
                    }
                    return Ok(sub);
                }
            }
            Expr::Range { lo, hi } => {
                let l = self.lower_value_expr(lhs, env, at_val, allow_next)?;
                let lo_v = self.lower_value_expr(lo, env, at_val, allow_next)?;
                let hi_v = self.lower_value_expr(hi, env, at_val, allow_next)?;
                let w = l.width(&self.vars, &self.inputs);
                let signed = self.expr_is_signed(lhs, &l, env)
                    || self.expr_is_signed(lo, &lo_v, env)
                    || self.expr_is_signed(hi, &hi_v, env);
                let ge = FlatExpr::Binary {
                    op: if signed {
                        FlatBinOp::Sgte(w)
                    } else {
                        FlatBinOp::Ugte
                    },
                    lhs: Box::new(l.clone()),
                    rhs: Box::new(lo_v),
                    width: 1,
                };
                let le = FlatExpr::Binary {
                    op: if signed {
                        FlatBinOp::Slte(w)
                    } else {
                        FlatBinOp::Ulte
                    },
                    lhs: Box::new(l),
                    rhs: Box::new(hi_v),
                    width: 1,
                };
                return Ok(and_expr(ge, le));
            }
            _ => {}
        }

        // Case 1: `x \in {"a", "b"}`, `x \in {FALSE}`, or `x \in {1, 2}`
        if let Expr::SetEnum(elems) = resolved_rhs {
            if !elems.is_empty() {
                let l = self.lower_value_expr(lhs, env, at_val, allow_next)?;
                let mut acc = FlatExpr::BoolConst(false);
                for e in elems {
                    let r = self.lower_value_expr(e, env, at_val, allow_next)?;
                    let eq = FlatExpr::Binary {
                        op: FlatBinOp::Eq,
                        lhs: Box::new(l.clone()),
                        rhs: Box::new(r),
                        width: 1,
                    };
                    acc = or_expr(acc, eq);
                }
                return Ok(acc);
            }
        }

        // Case 1a: static set membership in a SetOfSets constant (e.g. `{m, n} \in Edges`)
        if let Expr::Ident(name) = resolved_rhs {
            if let Some(ConstValue::SetOfSets(sets)) = self.constants.get(name) {
                if let Some(lhs_elems) = self.try_expand_static_set_with_env(lhs, env) {
                    let lhs_set: BTreeSet<&str> = lhs_elems.iter().map(|s| s.as_str()).collect();
                    let found = sets.iter().any(|s| {
                        let rhs_set: BTreeSet<&str> = s.iter().map(|e| e.as_str()).collect();
                        rhs_set == lhs_set
                    });
                    return Ok(FlatExpr::BoolConst(found));
                }
            }
        }

        // Case 1b: static element in static finite set (e.g. `self \in SlushQueryProcess`),
        // or scalar Enum / OptInt / SInt membership in a static finite set.
        if let Some(elems) = self.try_expand_static_set_with_env(resolved_rhs, env) {
            if let Some(lhs_elem) = self.try_resolve_static_elem(lhs, env) {
                return Ok(FlatExpr::BoolConst(elems.contains(&lhs_elem)));
            }
            if !elems.is_empty() {
                if let Some(VarLayout::Scalar(id)) = self.resolve_static_layout(lhs, env) {
                    if matches!(
                        self.vars[id].ty,
                        ScalarType::Enum(_)
                            | ScalarType::OptInt { .. }
                            | ScalarType::SInt(_)
                            | ScalarType::UInt(_)
                    ) {
                        let expected_ty = self.vars[id].ty.clone();
                        let l = self.lower_value_expr(lhs, env, at_val, allow_next)?;
                        let lw = l.width(&self.vars, &self.inputs);
                        let lmask = if lw >= 64 { u64::MAX } else { (1u64 << lw) - 1 };
                        let mut acc = FlatExpr::BoolConst(false);
                        for e in elems {
                            let target =
                                match &expected_ty {
                                    ScalarType::Enum(_) => self.enum_ty.enum_index(&e).map(|idx| {
                                        FlatExpr::BitVecConst {
                                            value: idx,
                                            width: self.enum_ty.bit_width(),
                                        }
                                    }),
                                    ScalarType::OptInt { width, .. } => {
                                        if let Some(code) = expected_ty.opt_int_sentinel_code(&e) {
                                            Some(FlatExpr::BitVecConst {
                                                value: code,
                                                width: *width,
                                            })
                                        } else {
                                            e.parse::<u64>().ok().map(|v| FlatExpr::BitVecConst {
                                                value: v & lmask,
                                                width: *width,
                                            })
                                        }
                                    }
                                    ScalarType::SInt(_) | ScalarType::UInt(_) => {
                                        e.parse::<i64>().ok().map(|v| FlatExpr::BitVecConst {
                                            value: (v as u64) & lmask,
                                            width: lw,
                                        })
                                    }
                                    _ => None,
                                };
                            if let Some(r) = target {
                                let eq = FlatExpr::Binary {
                                    op: FlatBinOp::Eq,
                                    lhs: Box::new(l.clone()),
                                    rhs: Box::new(r),
                                    width: 1,
                                };
                                acc = or_expr(acc, eq);
                            }
                        }
                        return Ok(acc);
                    }
                }
            }
        }

        // Case 2: Bitmask membership (`IntBitSet` or `BitSet(universe)`).
        let rhs_ty = self
            .infer_set_expr_type(rhs, env)
            .unwrap_or_else(|| ScalarType::BitSet(self.default_universe.clone()));
        let mask = self.lower_value_expr(rhs, env, at_val, allow_next)?;
        match rhs_ty {
            ScalarType::IntBitSet(w) => {
                let l_val = self.lower_value_expr(lhs, env, at_val, allow_next)?;
                let bit = self.int_to_bitmask(l_val, w);
                Ok(FlatExpr::Binary {
                    op: FlatBinOp::Neq,
                    lhs: Box::new(FlatExpr::Binary {
                        op: FlatBinOp::BitAnd,
                        lhs: Box::new(mask),
                        rhs: Box::new(bit),
                        width: w,
                    }),
                    rhs: Box::new(FlatExpr::BitVecConst { value: 0, width: w }),
                    width: 1,
                })
            }
            ScalarType::BitSet(univ) => {
                let bit = self.elem_to_bitmask_in(lhs, &univ, env, allow_next)?;
                let width = (univ.len() as u32).max(1);
                Ok(FlatExpr::Binary {
                    op: FlatBinOp::Neq,
                    lhs: Box::new(FlatExpr::Binary {
                        op: FlatBinOp::BitAnd,
                        lhs: Box::new(mask),
                        rhs: Box::new(bit),
                        width,
                    }),
                    rhs: Box::new(FlatExpr::BitVecConst { value: 0, width }),
                    width: 1,
                })
            }
            ScalarType::PairBitSet {
                int_width,
                universe,
            } => {
                if let Expr::Tuple(pair) = lhs {
                    if pair.len() == 2 {
                        let tw = (int_width * (universe.len() as u32).max(1)).clamp(1, 64);
                        let bit = self.pair_to_bitmask(
                            &pair[0], &pair[1], int_width, &universe, env, at_val, allow_next,
                        )?;
                        return Ok(FlatExpr::Binary {
                            op: FlatBinOp::Neq,
                            lhs: Box::new(FlatExpr::Binary {
                                op: FlatBinOp::BitAnd,
                                lhs: Box::new(mask),
                                rhs: Box::new(bit),
                                width: tw,
                            }),
                            rhs: Box::new(FlatExpr::BitVecConst {
                                value: 0,
                                width: tw,
                            }),
                            width: 1,
                        });
                    }
                }
                Err(format!(
                    "Expected 2-tuple on LHS of PairBitSet membership, got {:?}",
                    lhs
                ))
            }
            _ => Err(format!("Unsupported membership RHS {:?}", rhs)),
        }
    }

    fn elem_to_bitmask_in(
        &self,
        expr: &Expr,
        univ: &[String],
        env: &BTreeMap<String, EnvVal>,
        allow_next: bool,
    ) -> Result<FlatExpr, String> {
        let width = (univ.len() as u32).max(1);
        if let Some(elem) = self.try_resolve_static_elem(expr, env) {
            if let Some(idx) = univ.iter().position(|u| u == &elem) {
                return Ok(FlatExpr::BitVecConst {
                    value: 1u64 << idx,
                    width,
                });
            }
            return Err(format!("Element '{}' not in universe {:?}", elem, univ));
        }
        let val = self.lower_value_expr(expr, env, None, allow_next)?;
        let vw = val.width(&self.vars, &self.inputs);
        let mut acc = FlatExpr::BitVecConst { value: 0, width };
        for (i, elem) in univ.iter().enumerate().rev() {
            let elem_val = self.elem_to_u64(elem)?;
            let cond = FlatExpr::Binary {
                op: FlatBinOp::Eq,
                lhs: Box::new(val.clone()),
                rhs: Box::new(FlatExpr::BitVecConst {
                    value: elem_val,
                    width: vw,
                }),
                width: 1,
            };
            acc = FlatExpr::Ite {
                cond: Box::new(cond),
                then_br: Box::new(FlatExpr::BitVecConst {
                    value: 1u64 << i,
                    width,
                }),
                else_br: Box::new(acc),
                width,
            };
        }
        Ok(acc)
    }
}

fn finalize_partials(partials: Vec<PartialAction>) -> Vec<FlatAction> {
    let mut actions = Vec::with_capacity(partials.len());
    for p in partials {
        if matches!(p.guard, FlatExpr::BoolConst(false)) {
            continue;
        }
        let mut reads = BTreeSet::new();
        let mut writes = BTreeSet::new();
        p.guard.collect_reads(&mut reads);
        for (&var_id, rhs) in &p.updates {
            writes.insert(var_id);
            rhs.collect_reads(&mut reads);
        }
        actions.push(FlatAction {
            name: p.label,
            guard: p.guard,
            updates: p.updates,
            reads,
            writes,
        });
    }
    actions
}

fn flat_expr_has_input_ge(expr: &FlatExpr, min_id: usize) -> bool {
    match expr {
        FlatExpr::Input(id) => *id >= min_id,
        FlatExpr::BoolConst(_)
        | FlatExpr::BitVecConst { .. }
        | FlatExpr::Var(_)
        | FlatExpr::NextVar(_) => false,
        FlatExpr::Not(inner) | FlatExpr::BitNot { expr: inner, .. } => {
            flat_expr_has_input_ge(inner, min_id)
        }
        FlatExpr::Binary { lhs, rhs, .. } => {
            flat_expr_has_input_ge(lhs, min_id) || flat_expr_has_input_ge(rhs, min_id)
        }
        FlatExpr::Ite {
            cond,
            then_br,
            else_br,
            ..
        } => {
            flat_expr_has_input_ge(cond, min_id)
                || flat_expr_has_input_ge(then_br, min_id)
                || flat_expr_has_input_ge(else_br, min_id)
        }
    }
}

fn sanitize_btor(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn is_len_call(expr: &Expr) -> Option<String> {
    if let Expr::Call { name, args } = expr {
        if name == "Len" && args.len() == 1 {
            if let Expr::Ident(v) = &args[0] {
                return Some(v.clone());
            }
        }
    }
    None
}

fn scan_seq_bound(
    expr: &Expr,
    seq_var: &str,
    constants: &BTreeMap<String, ConstValue>,
    out: &mut Option<usize>,
) {
    match expr {
        Expr::Binary {
            op: BinOp::Lt | BinOp::Le,
            lhs,
            rhs,
        } => {
            if is_len_call(lhs).as_deref() == Some(seq_var) {
                let bound = match rhs.as_ref() {
                    Expr::Int(v) => Some(*v as usize),
                    Expr::Ident(c) => match constants.get(c) {
                        Some(ConstValue::Int(v)) => Some(*v as usize),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(b) = bound {
                    *out = Some(out.map_or(b, |prev| prev.max(b)));
                }
            }
            scan_seq_bound(lhs, seq_var, constants, out);
            scan_seq_bound(rhs, seq_var, constants, out);
        }
        Expr::Binary { lhs, rhs, .. } => {
            scan_seq_bound(lhs, seq_var, constants, out);
            scan_seq_bound(rhs, seq_var, constants, out);
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            scan_seq_bound(cond, seq_var, constants, out);
            scan_seq_bound(then_br, seq_var, constants, out);
            scan_seq_bound(else_br, seq_var, constants, out);
        }
        Expr::Let { defs, body } => {
            for d in defs {
                scan_seq_bound(&d.body, seq_var, constants, out);
            }
            scan_seq_bound(body, seq_var, constants, out);
        }
        Expr::Exists { body, .. } | Expr::Forall { body, .. } | Expr::Unary { expr: body, .. } => {
            scan_seq_bound(body, seq_var, constants, out);
        }
        _ => {}
    }
}

fn find_append_elem(expr: &Expr, seq_var: &str) -> Option<Expr> {
    match expr {
        Expr::Call { name, args } if name == "Append" && args.len() == 2 => {
            if matches!(&args[0], Expr::Ident(v) if v == seq_var) {
                return Some(args[1].clone());
            }
            None
        }
        Expr::Binary { lhs, rhs, .. } => {
            find_append_elem(lhs, seq_var).or_else(|| find_append_elem(rhs, seq_var))
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => find_append_elem(cond, seq_var)
            .or_else(|| find_append_elem(then_br, seq_var))
            .or_else(|| find_append_elem(else_br, seq_var)),
        Expr::Let { defs, body } => {
            for d in defs {
                if let Some(e) = find_append_elem(&d.body, seq_var) {
                    return Some(e);
                }
            }
            find_append_elem(body, seq_var)
        }
        Expr::Exists { body, .. } | Expr::Forall { body, .. } | Expr::Unary { expr: body, .. } => {
            find_append_elem(body, seq_var)
        }
        Expr::Case { arms, other } => {
            for (_, v) in arms {
                if let Some(e) = find_append_elem(v, seq_var) {
                    return Some(e);
                }
            }
            other.as_ref().and_then(|o| find_append_elem(o, seq_var))
        }
        _ => None,
    }
}

/// Infer whether `{}`-initialized set variables/fields hold integers (`IntBitSet(64)`) or elements
/// of a specific finite set (e.g. `Accounts` for `gone`/`listed`).
fn collect_int_symbols(expr: &Expr, out: &mut BTreeSet<String>) {
    match expr {
        Expr::Binary { op, lhs, rhs } => {
            if matches!(op, BinOp::Eq) && matches!(rhs.as_ref(), Expr::Int(_)) {
                if let Expr::Ident(n) = lhs.as_ref() {
                    out.insert(n.clone());
                }
            }
            if matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ) {
                for side in [lhs.as_ref(), rhs.as_ref()] {
                    match side {
                        Expr::Ident(n) => {
                            out.insert(n.clone());
                        }
                        Expr::FieldAccess { field, .. } => {
                            out.insert(field.clone());
                        }
                        _ => {}
                    }
                }
            }
            collect_int_symbols(lhs, out);
            collect_int_symbols(rhs, out);
        }
        Expr::Record(fields) => {
            for (fname, fexpr) in fields {
                if matches!(fexpr, Expr::Int(_)) {
                    out.insert(fname.clone());
                }
                collect_int_symbols(fexpr, out);
            }
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_int_symbols(cond, out);
            collect_int_symbols(then_br, out);
            collect_int_symbols(else_br, out);
        }
        Expr::Let { defs, body } => {
            for d in defs {
                collect_int_symbols(&d.body, out);
            }
            collect_int_symbols(body, out);
        }
        Expr::Exists { domain, body, .. } | Expr::Forall { domain, body, .. } => {
            collect_int_symbols(domain, out);
            collect_int_symbols(body, out);
        }
        Expr::FuncConstruct { domain, body, .. } => {
            collect_int_symbols(domain, out);
            collect_int_symbols(body, out);
        }
        Expr::FuncExcept { base, updates } => {
            collect_int_symbols(base, out);
            for (_, v) in updates {
                collect_int_symbols(v, out);
            }
        }
        Expr::SetFilter { domain, pred, .. } => {
            collect_int_symbols(domain, out);
            collect_int_symbols(pred, out);
        }
        Expr::Unary { expr, .. } | Expr::Subset(expr) => collect_int_symbols(expr, out),
        Expr::Case { arms, other } => {
            for (c, v) in arms {
                collect_int_symbols(c, out);
                collect_int_symbols(v, out);
            }
            if let Some(o) = other {
                collect_int_symbols(o, out);
            }
        }
        _ => {}
    }
}

fn infer_empty_set_types(
    module: &ModuleAst,
    finite_sets: &BTreeMap<String, Vec<String>>,
    default_universe: &[String],
) -> BTreeMap<String, ScalarType> {
    let mut int_syms = BTreeSet::new();
    for d in &module.defs {
        collect_int_symbols(&d.body, &mut int_syms);
    }
    let mut out = BTreeMap::new();
    let bound = BTreeMap::new();
    for d in &module.defs {
        scan_set_usage(
            &d.body,
            finite_sets,
            default_universe,
            &int_syms,
            &bound,
            &mut out,
        );
    }
    out
}

fn scan_set_usage(
    expr: &Expr,
    finite_sets: &BTreeMap<String, Vec<String>>,
    default_universe: &[String],
    int_syms: &BTreeSet<String>,
    bound_domains: &BTreeMap<String, Vec<String>>,
    out: &mut BTreeMap<String, ScalarType>,
) {
    match expr {
        // `<<int, elem>> \in var` -> PairBitSet { int_width: 16, universe }
        Expr::Binary {
            op: op @ (BinOp::In | BinOp::NotIn),
            lhs,
            rhs,
        } => {
            if let (Expr::Tuple(pair), Some(target)) = (lhs.as_ref(), extract_set_var_name(rhs)) {
                if pair.len() == 2 {
                    let univ = match &pair[1] {
                        Expr::Ident(v) => bound_domains
                            .get(v)
                            .cloned()
                            .unwrap_or_else(|| default_universe.to_vec()),
                        _ => default_universe.to_vec(),
                    };
                    out.insert(
                        target,
                        ScalarType::PairBitSet {
                            int_width: 16,
                            universe: univ,
                        },
                    );
                }
            }
            // `var \in SUBSET FiniteSet` or `var \in [D -> SUBSET FiniteSet]` (e.g. TypeInvariant)
            if *op == BinOp::In {
                if let Some(target) = extract_set_var_name(lhs) {
                    let mut cod = rhs.as_ref();
                    while let Expr::FuncSet { codomain, .. } = cod {
                        cod = codomain.as_ref();
                    }
                    if let Expr::Subset(inner) = cod {
                        if let Expr::Cartesian(parts) = inner.as_ref() {
                            if parts.len() == 2 {
                                if let Some(b_elems) =
                                    resolve_finite_set_in_expr(&parts[1], finite_sets)
                                {
                                    let a_elems =
                                        resolve_finite_set_in_expr(&parts[0], finite_sets);
                                    let max_int = a_elems
                                        .as_ref()
                                        .and_then(|vs| {
                                            vs.iter().filter_map(|s| s.parse::<u32>().ok()).max()
                                        })
                                        .map(|m| (m + 1).clamp(1, 16))
                                        .unwrap_or(16);
                                    let max_w = (64 / (b_elems.len() as u32).max(1)).max(1);
                                    let iw = max_int.min(max_w);
                                    out.entry(target).or_insert_with(|| ScalarType::PairBitSet {
                                        int_width: iw,
                                        universe: b_elems,
                                    });
                                }
                            }
                        } else if let Some(elems) = resolve_finite_set_in_expr(inner, finite_sets) {
                            out.entry(target)
                                .or_insert_with(|| ScalarType::BitSet(elems));
                        }
                    } else if let Expr::RecordSet(fields) = cod {
                        for (fname, fset) in fields {
                            if let Expr::Subset(inner) = fset {
                                if let Some(elems) = resolve_finite_set_in_expr(inner, finite_sets)
                                {
                                    out.entry(fname.clone())
                                        .or_insert_with(|| ScalarType::BitSet(elems));
                                }
                            } else if let Some(elems) =
                                resolve_finite_set_in_expr(fset, finite_sets)
                            {
                                let non_nums: Vec<String> = elems
                                    .iter()
                                    .filter(|e| e.parse::<u64>().is_err())
                                    .cloned()
                                    .collect();
                                if !non_nums.is_empty() && elems.len() > non_nums.len() {
                                    out.entry(fname.clone()).or_insert_with(|| {
                                        ScalarType::OptInt {
                                            width: 64,
                                            sentinels: non_nums,
                                        }
                                    });
                                }
                            }
                        }
                    } else if let Some(elems) = resolve_finite_set_in_expr(cod, finite_sets) {
                        let non_nums: Vec<String> = elems
                            .iter()
                            .filter(|e| e.parse::<u64>().is_err())
                            .cloned()
                            .collect();
                        if !non_nums.is_empty() && elems.len() > non_nums.len() {
                            out.entry(target).or_insert_with(|| ScalarType::OptInt {
                                width: 64,
                                sentinels: non_nums,
                            });
                        }
                    }
                }
            }
            // `elem_var \in var` or `elem_var \in var[c]` where `elem_var` is bound to a finite set
            if let (Expr::Ident(elem_var), Some(target)) = (lhs.as_ref(), extract_set_var_name(rhs))
            {
                if let Some(elems) = bound_domains.get(elem_var) {
                    out.entry(target)
                        .or_insert_with(|| ScalarType::BitSet(elems.clone()));
                }
            }
            scan_set_usage(
                lhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                rhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        // `var \cup {int_expr}` or `var \cup {f(x) : ...}` -> IntBitSet(64) or PairBitSet
        Expr::Binary {
            op: BinOp::SetCup,
            lhs,
            rhs,
        } => {
            if let Some(target) = extract_set_var_name(lhs) {
                match rhs.as_ref() {
                    Expr::SetEnum(elems) if elems.len() == 1 => {
                        let e = &elems[0];
                        if is_likely_int_expr(e, int_syms) {
                            out.entry(target).or_insert(ScalarType::IntBitSet(64));
                        }
                    }
                    Expr::SetMap { body, .. } => {
                        if matches!(body.as_ref(), Expr::Tuple(t) if t.len() == 2) {
                            out.entry(target).or_insert_with(|| ScalarType::PairBitSet {
                                int_width: 16,
                                universe: default_universe.to_vec(),
                            });
                        } else {
                            out.entry(target).or_insert(ScalarType::IntBitSet(64));
                        }
                    }
                    _ => {}
                }
            }
            scan_set_usage(
                lhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                rhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        // `FiniteSet \ var` (e.g. `Accounts \ gone`) -> var has BitSet(FiniteSet)
        Expr::Binary {
            op: BinOp::SetMinus,
            lhs,
            rhs,
        } => {
            if let (Expr::Ident(set_name), Some(target)) = (lhs.as_ref(), extract_set_var_name(rhs))
            {
                if let Some(elems) = finite_sets.get(set_name) {
                    out.entry(target)
                        .or_insert_with(|| ScalarType::BitSet(elems.clone()));
                }
            }
            if let (Some(target), Some(elems)) = (
                extract_set_var_name(lhs),
                resolve_finite_set_in_expr(rhs, finite_sets),
            ) {
                let replace = match out.get(&target) {
                    None => true,
                    Some(ScalarType::BitSet(prev)) => elems.len() > prev.len(),
                    _ => false,
                };
                if replace {
                    out.insert(target, ScalarType::BitSet(elems));
                }
            }
            scan_set_usage(
                lhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                rhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        // `S \subseteq rows[i].listed` where S is bound to `SUBSET Accounts` -> listed has BitSet(Accounts)
        Expr::Binary {
            op: BinOp::SubsetEq,
            lhs,
            rhs,
        } => {
            if let (Expr::Ident(set_name), Some(target)) = (lhs.as_ref(), extract_set_var_name(rhs))
            {
                if let Some(elems) = finite_sets.get(set_name) {
                    out.entry(target)
                        .or_insert_with(|| ScalarType::BitSet(elems.clone()));
                }
            }
            scan_set_usage(
                lhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                rhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::Exists { var, domain, body } => {
            if let Expr::Subset(inner) = domain.as_ref() {
                if let Some(elems) = resolve_finite_set_in_expr(inner, finite_sets) {
                    scan_subset_target(body, var, &elems, out);
                }
            }
            let mut child_bound = bound_domains.clone();
            if let Some(elems) = resolve_finite_set_in_expr(domain, finite_sets) {
                child_bound.insert(var.clone(), elems);
            }
            scan_set_usage(
                domain,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                body,
                finite_sets,
                default_universe,
                int_syms,
                &child_bound,
                out,
            );
        }
        Expr::Binary { lhs, rhs, .. } => {
            scan_set_usage(
                lhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                rhs,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            scan_set_usage(
                cond,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                then_br,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                else_br,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::Let { defs, body } => {
            for d in defs {
                scan_set_usage(
                    &d.body,
                    finite_sets,
                    default_universe,
                    int_syms,
                    bound_domains,
                    out,
                );
            }
            scan_set_usage(
                body,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::Forall { var, domain, body } => {
            let mut child_bound = bound_domains.clone();
            if let Some(elems) = resolve_finite_set_in_expr(domain, finite_sets) {
                child_bound.insert(var.clone(), elems);
            }
            scan_set_usage(
                domain,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                body,
                finite_sets,
                default_universe,
                int_syms,
                &child_bound,
                out,
            );
        }
        Expr::SetFilter { domain, pred, .. } => {
            scan_set_usage(
                domain,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            scan_set_usage(
                pred,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::Unary { expr, .. } | Expr::Subset(expr) => {
            scan_set_usage(
                expr,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
        }
        Expr::FuncExcept { base, updates } => {
            scan_set_usage(
                base,
                finite_sets,
                default_universe,
                int_syms,
                bound_domains,
                out,
            );
            for (_, v) in updates {
                scan_set_usage(
                    v,
                    finite_sets,
                    default_universe,
                    int_syms,
                    bound_domains,
                    out,
                );
            }
        }
        Expr::Case { arms, other } => {
            for (c, v) in arms {
                scan_set_usage(
                    c,
                    finite_sets,
                    default_universe,
                    int_syms,
                    bound_domains,
                    out,
                );
                scan_set_usage(
                    v,
                    finite_sets,
                    default_universe,
                    int_syms,
                    bound_domains,
                    out,
                );
            }
            if let Some(o) = other {
                scan_set_usage(
                    o,
                    finite_sets,
                    default_universe,
                    int_syms,
                    bound_domains,
                    out,
                );
            }
        }
        _ => {}
    }
}

fn resolve_finite_set_in_expr(
    expr: &Expr,
    finite_sets: &BTreeMap<String, Vec<String>>,
) -> Option<Vec<String>> {
    match expr {
        Expr::Ident(n) => finite_sets.get(n).cloned(),
        Expr::Binary {
            op: BinOp::SetMinus,
            lhs,
            ..
        } => resolve_finite_set_in_expr(lhs, finite_sets),
        Expr::SetEnum(elems) if !elems.is_empty() => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                match e {
                    Expr::Str(s) => out.push(s.clone()),
                    Expr::Int(v) => out.push(v.to_string()),
                    _ => return None,
                }
            }
            Some(out)
        }
        Expr::Binary {
            op: BinOp::SetCup,
            lhs,
            rhs,
        } => {
            let mut out = resolve_finite_set_in_expr(lhs, finite_sets)?;
            let r = resolve_finite_set_in_expr(rhs, finite_sets)?;
            for elem in r {
                if !out.contains(&elem) {
                    out.push(elem);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn scan_subset_target(
    expr: &Expr,
    bound_var: &str,
    elems: &[String],
    out: &mut BTreeMap<String, ScalarType>,
) {
    match expr {
        Expr::Binary {
            op: BinOp::SubsetEq,
            lhs,
            rhs,
        } => {
            if matches!(lhs.as_ref(), Expr::Ident(n) if n == bound_var) {
                if let Some(target) = extract_set_var_name(rhs) {
                    out.entry(target)
                        .or_insert_with(|| ScalarType::BitSet(elems.to_vec()));
                }
            }
        }
        Expr::FuncExcept { updates, .. } => {
            for (steps, v) in updates {
                if matches!(v, Expr::Ident(n) if n == bound_var) {
                    if let Some(ExceptStep::Field(f)) = steps.last() {
                        out.entry(f.clone())
                            .or_insert_with(|| ScalarType::BitSet(elems.to_vec()));
                    }
                }
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            scan_subset_target(lhs, bound_var, elems, out);
            scan_subset_target(rhs, bound_var, elems, out);
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            scan_subset_target(cond, bound_var, elems, out);
            scan_subset_target(then_br, bound_var, elems, out);
            scan_subset_target(else_br, bound_var, elems, out);
        }
        Expr::Let { body, .. } | Expr::Exists { body, .. } | Expr::Forall { body, .. } => {
            scan_subset_target(body, bound_var, elems, out);
        }
        _ => {}
    }
}

fn extract_set_var_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Ident(n) => Some(n.clone()),
        Expr::FieldAccess { field, .. } => Some(field.clone()),
        _ => None,
    }
}

fn is_likely_int_expr(expr: &Expr, int_syms: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Int(_) => true,
        Expr::Binary {
            op: BinOp::Add | BinOp::Sub,
            ..
        } => true,
        Expr::Ident(n) => int_syms.contains(n),
        Expr::FieldAccess { field, .. } => int_syms.contains(field),
        Expr::Call { name, .. } => matches!(name.as_str(), "Len" | "Cardinality"),
        _ => false,
    }
}

fn short_expr_name(expr: &Expr) -> String {
    match expr {
        Expr::Ident(n) => n.clone(),
        Expr::Call { name, args } => {
            let a: Vec<String> = args.iter().map(short_expr_name).collect();
            format!("{}({})", name, a.join(","))
        }
        _ => "action".to_string(),
    }
}

fn sign_extend_i128(val: u64, width: u32) -> i128 {
    if width == 0 {
        return 0;
    }
    if width >= 64 {
        return val as i64 as i128;
    }
    let mask = (1u64 << width) - 1;
    let v = val & mask;
    let sign_bit = 1u64 << (width - 1);
    if (v & sign_bit) != 0 {
        (v as i128) - (1i128 << width)
    } else {
        v as i128
    }
}

fn eval_const_i128(expr: &Expr, constants: &BTreeMap<String, ConstValue>) -> Option<i128> {
    match expr {
        Expr::Int(v) => Some(*v as i128),
        Expr::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => eval_const_i128(inner, constants).and_then(|v| v.checked_neg()),
        Expr::Ident(c) => match constants.get(c) {
            Some(ConstValue::Int(v)) => Some(*v as i128),
            Some(ConstValue::SignedInt(v)) => Some(*v as i128),
            _ => None,
        },
        Expr::Binary { op, lhs, rhs } => {
            let a = eval_const_i128(lhs, constants)?;
            let b = eval_const_i128(rhs, constants)?;
            match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                BinOp::Div => {
                    if b == 0 {
                        None
                    } else {
                        Some(a.div_euclid(b))
                    }
                }
                BinOp::Mod => {
                    if b <= 0 {
                        None
                    } else {
                        Some(a.rem_euclid(b))
                    }
                }
                BinOp::Pow => u32::try_from(b).ok().and_then(|exp| a.checked_pow(exp)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_const_u64(expr: &Expr, constants: &BTreeMap<String, ConstValue>) -> Option<u64> {
    let v = eval_const_i128(expr, constants)?;
    u64::try_from(v).ok()
}

fn substitute_next_vars(expr: &FlatExpr, updates: &BTreeMap<usize, FlatExpr>) -> FlatExpr {
    match expr {
        FlatExpr::NextVar(id) => updates.get(id).cloned().unwrap_or(FlatExpr::Var(*id)),
        FlatExpr::Not(e) => FlatExpr::Not(Box::new(substitute_next_vars(e, updates))),
        FlatExpr::BitNot { expr, width } => FlatExpr::BitNot {
            expr: Box::new(substitute_next_vars(expr, updates)),
            width: *width,
        },
        FlatExpr::Binary {
            op,
            lhs,
            rhs,
            width,
        } => FlatExpr::Binary {
            op: op.clone(),
            lhs: Box::new(substitute_next_vars(lhs, updates)),
            rhs: Box::new(substitute_next_vars(rhs, updates)),
            width: *width,
        },
        FlatExpr::Ite {
            cond,
            then_br,
            else_br,
            width,
        } => FlatExpr::Ite {
            cond: Box::new(substitute_next_vars(cond, updates)),
            then_br: Box::new(substitute_next_vars(then_br, updates)),
            else_br: Box::new(substitute_next_vars(else_br, updates)),
            width: *width,
        },
        other => other.clone(),
    }
}

fn substitute_layout_next_vars(val: &LayoutVal, updates: &BTreeMap<usize, FlatExpr>) -> LayoutVal {
    match val {
        LayoutVal::Scalar(fe) => LayoutVal::Scalar(substitute_next_vars(fe, updates)),
        LayoutVal::Record(fields) => LayoutVal::Record(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), substitute_layout_next_vars(v, updates)))
                .collect(),
        ),
        LayoutVal::Map { domain, slots } => LayoutVal::Map {
            domain: domain.clone(),
            slots: slots
                .iter()
                .map(|(k, v)| (k.clone(), substitute_layout_next_vars(v, updates)))
                .collect(),
        },
        LayoutVal::Seq { len, elems } => LayoutVal::Seq {
            len: substitute_next_vars(len, updates),
            elems: elems
                .iter()
                .map(|e| substitute_layout_next_vars(e, updates))
                .collect(),
        },
        LayoutVal::TaggedRecordSet { slot_vals } => LayoutVal::TaggedRecordSet {
            slot_vals: slot_vals
                .iter()
                .map(|v| {
                    v.iter()
                        .map(|fe| substitute_next_vars(fe, updates))
                        .collect()
                })
                .collect(),
        },
    }
}

fn contains_leads_to(expr: &Expr) -> bool {
    match expr {
        Expr::AlwaysEventually(_) => true,
        Expr::Binary {
            op: BinOp::LeadsTo, ..
        } => true,
        Expr::Binary { lhs, rhs, .. } => contains_leads_to(lhs) || contains_leads_to(rhs),
        Expr::Forall { body, .. } | Expr::Exists { body, .. } | Expr::Let { body, .. } => {
            contains_leads_to(body)
        }
        _ => false,
    }
}

fn contains_temporal(expr: &Expr) -> bool {
    match expr {
        Expr::Always(_)
        | Expr::AlwaysEventually(_)
        | Expr::Eventually(_)
        | Expr::AlwaysAction { .. }
        | Expr::WeakFairness { .. }
        | Expr::StrongFairness { .. } => true,
        Expr::Binary {
            op: BinOp::LeadsTo, ..
        } => true,
        Expr::Binary { lhs, rhs, .. } => contains_temporal(lhs) || contains_temporal(rhs),
        Expr::Unary { expr, .. } => contains_temporal(expr),
        Expr::Forall { body, .. } | Expr::Exists { body, .. } | Expr::Let { body, .. } => {
            contains_temporal(body)
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => contains_temporal(cond) || contains_temporal(then_br) || contains_temporal(else_br),
        _ => false,
    }
}

fn contains_always_action(expr: &Expr) -> bool {
    match expr {
        Expr::AlwaysAction { .. } => true,
        Expr::Binary { lhs, rhs, .. } => contains_always_action(lhs) || contains_always_action(rhs),
        Expr::Forall { body, .. } | Expr::Exists { body, .. } | Expr::Let { body, .. } => {
            contains_always_action(body)
        }
        _ => false,
    }
}

fn contains_weak_fairness(expr: &Expr) -> bool {
    match expr {
        Expr::WeakFairness { .. } => true,
        Expr::Binary { lhs, rhs, .. } => contains_weak_fairness(lhs) || contains_weak_fairness(rhs),
        Expr::Forall { body, .. } | Expr::Exists { body, .. } => contains_weak_fairness(body),
        _ => false,
    }
}

fn contains_strong_fairness(expr: &Expr) -> bool {
    match expr {
        Expr::StrongFairness { .. } => true,
        Expr::Binary { lhs, rhs, .. } => {
            contains_strong_fairness(lhs) || contains_strong_fairness(rhs)
        }
        Expr::Forall { body, .. } | Expr::Exists { body, .. } => contains_strong_fairness(body),
        _ => false,
    }
}

fn collect_all_strings(expr: &Expr, out: &mut BTreeSet<String>) {
    match expr {
        Expr::Str(s) => {
            out.insert(s.clone());
        }
        Expr::Tuple(v) | Expr::Cartesian(v) | Expr::SetEnum(v) | Expr::Unchanged(v) => {
            for e in v {
                collect_all_strings(e, out);
            }
        }
        Expr::Record(fields) | Expr::RecordSet(fields) => {
            for (_, e) in fields {
                collect_all_strings(e, out);
            }
        }
        Expr::FieldAccess { base, .. } | Expr::Unary { expr: base, .. } => {
            collect_all_strings(base, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_all_strings(a, out);
            }
        }
        Expr::Binary { lhs, rhs, .. } | Expr::Range { lo: lhs, hi: rhs } => {
            collect_all_strings(lhs, out);
            collect_all_strings(rhs, out);
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_all_strings(cond, out);
            collect_all_strings(then_br, out);
            collect_all_strings(else_br, out);
        }
        Expr::Case { arms, other } => {
            for (c, v) in arms {
                collect_all_strings(c, out);
                collect_all_strings(v, out);
            }
            if let Some(o) = other {
                collect_all_strings(o, out);
            }
        }
        Expr::Let { defs, body } => {
            for d in defs {
                collect_all_strings(&d.body, out);
            }
            collect_all_strings(body, out);
        }
        Expr::Exists { domain, body, .. }
        | Expr::Forall { domain, body, .. }
        | Expr::SetFilter {
            domain, pred: body, ..
        }
        | Expr::FuncConstruct { domain, body, .. }
        | Expr::FuncApp {
            func: domain,
            arg: body,
        } => {
            collect_all_strings(domain, out);
            collect_all_strings(body, out);
        }
        Expr::SetMap { body, binders } => {
            collect_all_strings(body, out);
            for (_, d) in binders {
                collect_all_strings(d, out);
            }
        }
        Expr::FuncExcept { base, updates } => {
            collect_all_strings(base, out);
            for (steps, v) in updates {
                for s in steps {
                    if let ExceptStep::Index(k) = s {
                        collect_all_strings(k, out);
                    }
                }
                collect_all_strings(v, out);
            }
        }
        Expr::AlwaysAction { body, .. }
        | Expr::WeakFairness { action: body, .. }
        | Expr::Subset(body) => {
            collect_all_strings(body, out);
        }
        Expr::FuncSet { domain, codomain } => {
            collect_all_strings(domain, out);
            collect_all_strings(codomain, out);
        }
        _ => {}
    }
}

fn flatten_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Binary {
            op: BinOp::And,
            lhs,
            rhs,
        } => {
            flatten_conjuncts(lhs, out);
            flatten_conjuncts(rhs, out);
        }
        other => out.push(other),
    }
}

fn not_expr(e: FlatExpr) -> FlatExpr {
    match e {
        FlatExpr::BoolConst(b) => FlatExpr::BoolConst(!b),
        other => FlatExpr::Not(Box::new(other)),
    }
}

fn and_expr(a: FlatExpr, b: FlatExpr) -> FlatExpr {
    match (&a, &b) {
        (FlatExpr::BoolConst(false), _) | (_, FlatExpr::BoolConst(false)) => {
            FlatExpr::BoolConst(false)
        }
        (FlatExpr::BoolConst(true), _) => b,
        (_, FlatExpr::BoolConst(true)) => a,
        _ => FlatExpr::Binary {
            op: FlatBinOp::And,
            lhs: Box::new(a),
            rhs: Box::new(b),
            width: 1,
        },
    }
}

fn or_expr(a: FlatExpr, b: FlatExpr) -> FlatExpr {
    match (&a, &b) {
        (FlatExpr::BoolConst(true), _) | (_, FlatExpr::BoolConst(true)) => {
            FlatExpr::BoolConst(true)
        }
        (FlatExpr::BoolConst(false), _) => b,
        (_, FlatExpr::BoolConst(false)) => a,
        _ => FlatExpr::Binary {
            op: FlatBinOp::Or,
            lhs: Box::new(a),
            rhs: Box::new(b),
            width: 1,
        },
    }
}

fn implies_expr(a: FlatExpr, b: FlatExpr) -> FlatExpr {
    match (&a, &b) {
        (FlatExpr::BoolConst(false), _) | (_, FlatExpr::BoolConst(true)) => {
            FlatExpr::BoolConst(true)
        }
        (FlatExpr::BoolConst(true), _) => b,
        _ => FlatExpr::Binary {
            op: FlatBinOp::Implies,
            lhs: Box::new(a),
            rhs: Box::new(b),
            width: 1,
        },
    }
}

#[allow(clippy::type_complexity)]
fn collect_layout_sym_families(
    layout: &VarLayout,
    groups: &[SymmetryGroup],
    non_sym_path: &mut Vec<String>,
    group_axes: &mut Vec<usize>,
    coords: &mut Vec<usize>,
    out: &mut BTreeMap<(Vec<String>, Vec<usize>), BTreeMap<Vec<usize>, usize>>,
) {
    match layout {
        VarLayout::Scalar(id) => {
            if !group_axes.is_empty() {
                out.entry((non_sym_path.clone(), group_axes.clone()))
                    .or_default()
                    .insert(coords.clone(), *id);
            }
        }
        VarLayout::Record(fields) => {
            for (fname, sub) in fields {
                non_sym_path.push(format!(".{}", fname));
                collect_layout_sym_families(sub, groups, non_sym_path, group_axes, coords, out);
                non_sym_path.pop();
            }
        }
        VarLayout::Seq { elems, .. } => {
            for (idx, sub) in elems.iter().enumerate() {
                non_sym_path.push(format!("#{}", idx));
                collect_layout_sym_families(sub, groups, non_sym_path, group_axes, coords, out);
                non_sym_path.pop();
            }
        }
        VarLayout::TaggedRecordSet { variants } => {
            for v in variants {
                let nf = v.fields.len();
                for (flat_i, &vid) in v.slot_vars.iter().enumerate() {
                    let mut rem = flat_i;
                    let mut fcoords = vec![0usize; nf];
                    for a in (0..nf).rev() {
                        let sz = v.fields[a].1.len();
                        fcoords[a] = rem % sz;
                        rem /= sz;
                    }
                    let saved_path_len = non_sym_path.len();
                    let saved_axes_len = group_axes.len();
                    let saved_coords_len = coords.len();
                    non_sym_path.push(format!(".tag={}", v.tag_value));
                    for (a, (fname, fdom)) in v.fields.iter().enumerate() {
                        let c = fcoords[a];
                        let mut matched_sym = None;
                        if let FieldDomain::Elems(elems) = fdom {
                            let val_s = &elems[c];
                            for (g_idx, grp) in groups.iter().enumerate() {
                                if grp.elements.iter().all(|ge| elems.contains(ge)) {
                                    if let Some(e_idx) =
                                        grp.elements.iter().position(|ge| ge == val_s)
                                    {
                                        matched_sym = Some((g_idx, e_idx));
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some((g_idx, e_idx)) = matched_sym {
                            non_sym_path.push(format!(".{}=<sym{}>", fname, g_idx));
                            group_axes.push(g_idx);
                            coords.push(e_idx);
                        } else {
                            non_sym_path.push(format!(".{}={}", fname, fdom.elem_label(c)));
                        }
                    }
                    if !group_axes.is_empty() {
                        out.entry((non_sym_path.clone(), group_axes.clone()))
                            .or_default()
                            .insert(coords.clone(), vid);
                    }
                    non_sym_path.truncate(saved_path_len);
                    group_axes.truncate(saved_axes_len);
                    coords.truncate(saved_coords_len);
                }
            }
        }
        VarLayout::Map { domain, slots } => {
            // Check if this map's domain matches any symmetry group exactly (as a set).
            let matched_group = groups.iter().position(|grp| {
                grp.elements.len() == domain.len()
                    && grp.elements.iter().all(|e| slots.contains_key(e))
            });
            if let Some(g_idx) = matched_group {
                group_axes.push(g_idx);
                for (e_idx, elem) in groups[g_idx].elements.iter().enumerate() {
                    if let Some(sub) = slots.get(elem) {
                        coords.push(e_idx);
                        collect_layout_sym_families(
                            sub,
                            groups,
                            non_sym_path,
                            group_axes,
                            coords,
                            out,
                        );
                        coords.pop();
                    }
                }
                group_axes.pop();
            } else {
                for (k, sub) in slots {
                    non_sym_path.push(format!("[{}]", k));
                    collect_layout_sym_families(sub, groups, non_sym_path, group_axes, coords, out);
                    non_sym_path.pop();
                }
            }
        }
    }
}

/// Include elements of a finite ModelSet in `all_strings` when that set is used as a scalar
/// value domain (e.g. `leader \in Procs`, `[Procs -> Procs \cup {"NONE"}]`, or `leader' = p`).
fn collect_value_used_model_sets(
    module: &ModuleAst,
    finite_sets: &BTreeMap<String, Vec<String>>,
    all_strings: &mut BTreeSet<String>,
) {
    let vars: BTreeSet<&str> = module.variables.iter().map(|s| s.as_str()).collect();
    let defs: BTreeMap<&str, &OpDef> = module.defs.iter().map(|d| (d.name.as_str(), d)).collect();
    let mut used_sets: BTreeSet<String> = BTreeSet::new();
    let mut bound_domains: BTreeMap<String, String> = BTreeMap::new();
    let mut active_calls: BTreeSet<String> = BTreeSet::new();
    for d in &module.defs {
        scan_value_model_set_uses(
            &d.body,
            &vars,
            &defs,
            finite_sets,
            &mut bound_domains,
            &mut active_calls,
            &mut used_sets,
        );
    }
    for sname in used_sets {
        if let Some(elems) = finite_sets.get(&sname) {
            for e in elems {
                if e.parse::<i64>().is_err() {
                    all_strings.insert(e.clone());
                }
            }
        }
    }
}

fn collect_set_refs(
    expr: &Expr,
    finite_sets: &BTreeMap<String, Vec<String>>,
    out: &mut BTreeSet<String>,
) {
    match expr {
        Expr::Ident(id) if finite_sets.contains_key(id) => {
            out.insert(id.clone());
        }
        Expr::Binary {
            op: BinOp::SetCup,
            lhs,
            rhs,
        } => {
            collect_set_refs(lhs, finite_sets, out);
            collect_set_refs(rhs, finite_sets, out);
        }
        _ => {}
    }
}

fn scan_value_model_set_uses(
    expr: &Expr,
    vars: &BTreeSet<&str>,
    defs: &BTreeMap<&str, &OpDef>,
    finite_sets: &BTreeMap<String, Vec<String>>,
    bound_domains: &mut BTreeMap<String, String>,
    active_calls: &mut BTreeSet<String>,
    used_sets: &mut BTreeSet<String>,
) {
    match expr {
        Expr::Binary {
            op: BinOp::In,
            lhs,
            rhs,
        } => {
            if let Expr::Ident(v) = lhs.as_ref() {
                if vars.contains(v.as_str()) {
                    collect_set_refs(rhs, finite_sets, used_sets);
                }
            }
            scan_value_model_set_uses(
                lhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                rhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::Binary {
            op: BinOp::Eq | BinOp::Neq,
            lhs,
            rhs,
        } => {
            if matches!(
                lhs.as_ref(),
                Expr::Prime(_) | Expr::FuncApp { .. } | Expr::FieldAccess { .. }
            ) || matches!(lhs.as_ref(), Expr::Ident(v) if vars.contains(v.as_str()))
            {
                if let Expr::Ident(id) = rhs.as_ref() {
                    if let Some(sname) = bound_domains.get(id) {
                        used_sets.insert(sname.clone());
                    }
                }
            }
            if matches!(
                rhs.as_ref(),
                Expr::Prime(_) | Expr::FuncApp { .. } | Expr::FieldAccess { .. }
            ) || matches!(rhs.as_ref(), Expr::Ident(v) if vars.contains(v.as_str()))
            {
                if let Expr::Ident(id) = lhs.as_ref() {
                    if let Some(sname) = bound_domains.get(id) {
                        used_sets.insert(sname.clone());
                    }
                }
            }
            scan_value_model_set_uses(
                lhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                rhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::FuncSet { domain, codomain } => {
            collect_set_refs(codomain, finite_sets, used_sets);
            scan_value_model_set_uses(
                domain,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                codomain,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::FuncExcept { base, updates } => {
            scan_value_model_set_uses(
                base,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            for (steps, val) in updates {
                if let Expr::Ident(id) = val {
                    if let Some(sname) = bound_domains.get(id) {
                        used_sets.insert(sname.clone());
                    }
                }
                for st in steps {
                    if let ExceptStep::Index(idx_e) = st {
                        scan_value_model_set_uses(
                            idx_e,
                            vars,
                            defs,
                            finite_sets,
                            bound_domains,
                            active_calls,
                            used_sets,
                        );
                    }
                }
                scan_value_model_set_uses(
                    val,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
        }
        Expr::Exists { var, domain, body }
        | Expr::Forall { var, domain, body }
        | Expr::FuncConstruct { var, domain, body }
        | Expr::Choose { var, domain, body } => {
            scan_value_model_set_uses(
                domain,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            let prev = if let Expr::Ident(dom_id) = domain.as_ref() {
                if finite_sets.contains_key(dom_id) {
                    bound_domains.insert(var.clone(), dom_id.clone())
                } else {
                    None
                }
            } else {
                None
            };
            if matches!(expr, Expr::FuncConstruct { .. }) {
                if let Expr::Ident(id) = body.as_ref() {
                    if let Some(sname) = bound_domains.get(id) {
                        used_sets.insert(sname.clone());
                    }
                }
            }
            scan_value_model_set_uses(
                body,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            if let Some(p) = prev {
                bound_domains.insert(var.clone(), p);
            } else if matches!(domain.as_ref(), Expr::Ident(dom_id) if finite_sets.contains_key(dom_id))
            {
                bound_domains.remove(var);
            }
        }
        Expr::Call { name, args } => {
            for a in args {
                scan_value_model_set_uses(
                    a,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
            if let Some(def) = defs.get(name.as_str()) {
                if def.params.len() == args.len() && active_calls.insert(name.clone()) {
                    let mut saved: Vec<(String, Option<String>)> = Vec::new();
                    for (param, arg) in def.params.iter().zip(args.iter()) {
                        if let Expr::Ident(arg_id) = arg {
                            if let Some(sname) = bound_domains.get(arg_id).cloned() {
                                let prev = bound_domains.insert(param.clone(), sname);
                                saved.push((param.clone(), prev));
                            }
                        }
                    }
                    scan_value_model_set_uses(
                        &def.body,
                        vars,
                        defs,
                        finite_sets,
                        bound_domains,
                        active_calls,
                        used_sets,
                    );
                    for (param, prev) in saved.into_iter().rev() {
                        if let Some(p) = prev {
                            bound_domains.insert(param, p);
                        } else {
                            bound_domains.remove(&param);
                        }
                    }
                    active_calls.remove(name.as_str());
                }
            }
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::Range { lo: lhs, hi: rhs }
        | Expr::FuncApp {
            func: lhs,
            arg: rhs,
        } => {
            scan_value_model_set_uses(
                lhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                rhs,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            scan_value_model_set_uses(
                cond,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                then_br,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                else_br,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::Case { arms, other } => {
            for (c, v) in arms {
                scan_value_model_set_uses(
                    c,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
                scan_value_model_set_uses(
                    v,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
            if let Some(o) = other {
                scan_value_model_set_uses(
                    o,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
        }
        Expr::Let {
            defs: local_defs,
            body,
        } => {
            for d in local_defs {
                scan_value_model_set_uses(
                    &d.body,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
            scan_value_model_set_uses(
                body,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::Tuple(xs) | Expr::Cartesian(xs) | Expr::SetEnum(xs) | Expr::Unchanged(xs) => {
            for x in xs {
                scan_value_model_set_uses(
                    x,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
        }
        Expr::Record(fields) => {
            for (_, v) in fields {
                scan_value_model_set_uses(
                    v,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
        }
        Expr::RecordSet(fields) => {
            for (_, v) in fields {
                collect_set_refs(v, finite_sets, used_sets);
                scan_value_model_set_uses(
                    v,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
        }
        Expr::SetFilter { domain, pred, .. } => {
            scan_value_model_set_uses(
                domain,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
            scan_value_model_set_uses(
                pred,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::SetMap { body, binders } => {
            for (_, dom) in binders {
                scan_value_model_set_uses(
                    dom,
                    vars,
                    defs,
                    finite_sets,
                    bound_domains,
                    active_calls,
                    used_sets,
                );
            }
            scan_value_model_set_uses(
                body,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::Subset(x)
        | Expr::Domain(x)
        | Expr::BigUnion(x)
        | Expr::Enabled(x)
        | Expr::Always(x)
        | Expr::AlwaysEventually(x)
        | Expr::Eventually(x)
        | Expr::AlwaysAction { body: x, .. }
        | Expr::WeakFairness { action: x, .. }
        | Expr::StrongFairness { action: x, .. }
        | Expr::Unary { expr: x, .. }
        | Expr::FieldAccess { base: x, .. }
        | Expr::Lambda { body: x, .. } => {
            scan_value_model_set_uses(
                x,
                vars,
                defs,
                finite_sets,
                bound_domains,
                active_calls,
                used_sets,
            );
        }
        Expr::Bool(_)
        | Expr::Int(_)
        | Expr::Str(_)
        | Expr::Ident(_)
        | Expr::Prime(_)
        | Expr::At => {}
    }
}

fn collect_subset_rhs_for_var<'a>(expr: &'a Expr, var_name: &str, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Binary {
            op: BinOp::SubsetEq,
            lhs,
            rhs,
        } => {
            if matches!(lhs.as_ref(), Expr::Ident(v) if v == var_name) {
                out.push(rhs.as_ref());
            }
            collect_subset_rhs_for_var(lhs, var_name, out);
            collect_subset_rhs_for_var(rhs, var_name, out);
        }
        Expr::Binary { lhs, rhs, .. }
        | Expr::Range { lo: lhs, hi: rhs }
        | Expr::FuncSet {
            domain: lhs,
            codomain: rhs,
        }
        | Expr::FuncApp {
            func: lhs,
            arg: rhs,
        } => {
            collect_subset_rhs_for_var(lhs, var_name, out);
            collect_subset_rhs_for_var(rhs, var_name, out);
        }
        Expr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_subset_rhs_for_var(cond, var_name, out);
            collect_subset_rhs_for_var(then_br, var_name, out);
            collect_subset_rhs_for_var(else_br, var_name, out);
        }
        Expr::Let { defs, body } => {
            for d in defs {
                collect_subset_rhs_for_var(&d.body, var_name, out);
            }
            collect_subset_rhs_for_var(body, var_name, out);
        }
        Expr::Exists { domain, body, .. }
        | Expr::Forall { domain, body, .. }
        | Expr::FuncConstruct { domain, body, .. }
        | Expr::Choose { domain, body, .. }
        | Expr::SetFilter {
            domain, pred: body, ..
        } => {
            collect_subset_rhs_for_var(domain, var_name, out);
            collect_subset_rhs_for_var(body, var_name, out);
        }
        Expr::Unary { expr: x, .. }
        | Expr::Subset(x)
        | Expr::Domain(x)
        | Expr::BigUnion(x)
        | Expr::Enabled(x)
        | Expr::Always(x)
        | Expr::AlwaysEventually(x)
        | Expr::Eventually(x)
        | Expr::AlwaysAction { body: x, .. }
        | Expr::WeakFairness { action: x, .. }
        | Expr::StrongFairness { action: x, .. }
        | Expr::FieldAccess { base: x, .. } => collect_subset_rhs_for_var(x, var_name, out),
        Expr::Tuple(xs)
        | Expr::Cartesian(xs)
        | Expr::SetEnum(xs)
        | Expr::Unchanged(xs)
        | Expr::Call { args: xs, .. } => {
            for x in xs {
                collect_subset_rhs_for_var(x, var_name, out);
            }
        }
        Expr::Record(fs) | Expr::RecordSet(fs) => {
            for (_, v) in fs {
                collect_subset_rhs_for_var(v, var_name, out);
            }
        }
        Expr::Case { arms, other } => {
            for (c, v) in arms {
                collect_subset_rhs_for_var(c, var_name, out);
                collect_subset_rhs_for_var(v, var_name, out);
            }
            if let Some(o) = other {
                collect_subset_rhs_for_var(o, var_name, out);
            }
        }
        Expr::SetMap { body, binders } => {
            for (_, d) in binders {
                collect_subset_rhs_for_var(d, var_name, out);
            }
            collect_subset_rhs_for_var(body, var_name, out);
        }
        Expr::FuncExcept { base, updates } => {
            collect_subset_rhs_for_var(base, var_name, out);
            for (steps, v) in updates {
                for st in steps {
                    if let ExceptStep::Index(ix) = st {
                        collect_subset_rhs_for_var(ix, var_name, out);
                    }
                }
                collect_subset_rhs_for_var(v, var_name, out);
            }
        }
        Expr::Lambda { body, .. } => collect_subset_rhs_for_var(body, var_name, out),
        Expr::Bool(_)
        | Expr::Int(_)
        | Expr::Str(_)
        | Expr::Ident(_)
        | Expr::Prime(_)
        | Expr::At => {}
    }
}

fn zero_layout_val(layout: &VarLayout, vars: &[FlatVar]) -> LayoutVal {
    match layout {
        VarLayout::Scalar(id) => {
            let w = vars[*id].ty.bit_width();
            if matches!(vars[*id].ty, ScalarType::Bool) {
                LayoutVal::Scalar(FlatExpr::BoolConst(false))
            } else {
                LayoutVal::Scalar(FlatExpr::BitVecConst { value: 0, width: w })
            }
        }
        VarLayout::Record(fields) => LayoutVal::Record(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), zero_layout_val(v, vars)))
                .collect(),
        ),
        VarLayout::Map { domain, slots } => LayoutVal::Map {
            domain: domain.clone(),
            slots: slots
                .iter()
                .map(|(k, v)| (k.clone(), zero_layout_val(v, vars)))
                .collect(),
        },
        VarLayout::Seq { len_var, elems, .. } => LayoutVal::Seq {
            len: FlatExpr::BitVecConst {
                value: 0,
                width: vars[*len_var].ty.bit_width(),
            },
            elems: elems.iter().map(|e| zero_layout_val(e, vars)).collect(),
        },
        VarLayout::TaggedRecordSet { variants } => LayoutVal::TaggedRecordSet {
            slot_vals: variants
                .iter()
                .map(|v| vec![FlatExpr::BoolConst(false); v.slot_vars.len()])
                .collect(),
        },
    }
}

fn layout_val_to_env_val(val: &LayoutVal) -> Result<EnvVal, String> {
    match val {
        LayoutVal::Scalar(fe) => Ok(EnvVal::FlatVal {
            expr: fe.clone(),
            set_ty: None,
        }),
        LayoutVal::Record(fields) => {
            let mut m = BTreeMap::new();
            for (k, v) in fields {
                m.insert(k.clone(), layout_val_to_env_val(v)?);
            }
            Ok(EnvVal::StaticRecord(m))
        }
        _ => Err("Unsupported non-scalar/non-record element in Range/SelectSeq".to_string()),
    }
}

#[inline]
fn sign_extend_i64(v: u64, w: u32) -> i64 {
    if w == 0 || w >= 64 {
        v as i64
    } else {
        let shift = 64 - w;
        ((v << shift) as i64) >> shift
    }
}

pub fn lower_to_flat_ir(
    module: &ModuleAst,
    config: &ConfigAst,
    opts: LowerOptions,
) -> Result<FlatSystem, String> {
    Lowerer::new(module, config, opts).run()
}
