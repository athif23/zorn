pub mod lower;

use std::collections::{BTreeMap, BTreeSet};

pub use lower::{lower_to_flat_ir, LowerOptions};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarType {
    Bool,
    UInt(u32),
    /// Two's-complement signed integer of `width` bits (supports `-1` sentinels natively).
    SInt(u32),
    /// Unsigned integer with reserved high-end sentinel values (`mask - idx`, e.g. `Int \cup {None}` or `Floor \cup Elevator`).
    OptInt {
        width: u32,
        sentinels: Vec<String>,
    },
    Enum(Vec<String>),
    /// Finite bitmask set over a fixed ordered universe (e.g. `Targets = {"1", "2"}`).
    BitSet(Vec<String>),
    /// Bitmask set over small non-negative integers `0..(width-1)` (bit `k` = integer `k` present).
    IntBitSet(u32),
    /// Bitmask set of `<<int, enum>>` pairs: bit `elem_idx * int_width + int_val` is set.
    PairBitSet {
        int_width: u32,
        universe: Vec<String>,
    },
}

impl ScalarType {
    pub fn bit_width(&self) -> u32 {
        match self {
            ScalarType::Bool => 1,
            ScalarType::UInt(w) | ScalarType::SInt(w) => *w,
            ScalarType::OptInt { width, .. } => *width,
            ScalarType::Enum(variants) => {
                let n = variants.len().max(2);
                let mut bits = 0u32;
                let mut cap = 1usize;
                while cap < n {
                    cap <<= 1;
                    bits += 1;
                }
                bits.max(1)
            }
            ScalarType::BitSet(universe) => (universe.len() as u32).max(1),
            ScalarType::IntBitSet(w) => (*w).max(1),
            ScalarType::PairBitSet {
                int_width,
                universe,
            } => ((*int_width) * (universe.len() as u32).max(1)).clamp(1, 64),
        }
    }

    pub fn enum_index(&self, s: &str) -> Option<u64> {
        match self {
            ScalarType::Enum(variants) => variants.iter().position(|v| v == s).map(|i| i as u64),
            _ => None,
        }
    }

    pub fn opt_int_code(width: u32, idx: usize) -> u64 {
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        mask - (idx as u64)
    }

    pub fn opt_int_sentinel_code(&self, s: &str) -> Option<u64> {
        match self {
            ScalarType::OptInt { width, sentinels } => sentinels
                .iter()
                .position(|v| v == s)
                .map(|i| Self::opt_int_code(*width, i)),
            _ => None,
        }
    }

    pub fn opt_int_decode_sentinel(&self, val: u64) -> Option<&str> {
        match self {
            ScalarType::OptInt { width, sentinels } => {
                let mask = if *width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << *width) - 1
                };
                if val <= mask && (mask - val) < (sentinels.len() as u64) {
                    sentinels.get((mask - val) as usize).map(|s| s.as_str())
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlatVar {
    pub id: usize,
    /// Human-readable TLA+ name, e.g. `rmState[rm1]`, `run.phase`, or `alice`.
    pub display_name: String,
    /// BTOR2-safe identifier, e.g. `rmState__rm1`, `run__phase`, or `alice`.
    pub btor_symbol: String,
    pub ty: ScalarType,
    pub init: FlatExpr,
    /// Optional list of initial values when Init has nondeterministic `\in` choices.
    pub init_choices: Vec<FlatExpr>,
}

#[derive(Debug, Clone)]
pub struct FlatInput {
    pub id: usize,
    pub name: String,
    pub width: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlatBinOp {
    And,
    Or,
    Implies,
    BitAnd,
    BitOr,
    Eq,
    Neq,
    Ult,
    Ulte,
    Ugt,
    Ugte,
    Slt(u32),
    Slte(u32),
    Sgt(u32),
    Sgte(u32),
    Add,
    Sub,
    Mul,
    Udiv,
    /// TLA+ Euclidean modulo `a % b` (signed dividend of given bit-width, positive divisor; maps to BTOR2 `smod`).
    Smod(u32),
    Shl,
}

#[derive(Debug, Clone)]
pub enum FlatExpr {
    BoolConst(bool),
    BitVecConst {
        value: u64,
        width: u32,
    },
    Var(usize),
    /// Next-state value of a variable (used in two-state action properties `[][P]_vars`).
    NextVar(usize),
    Input(usize),
    Not(Box<FlatExpr>),
    BitNot {
        expr: Box<FlatExpr>,
        width: u32,
    },
    Binary {
        op: FlatBinOp,
        lhs: Box<FlatExpr>,
        rhs: Box<FlatExpr>,
        width: u32,
    },
    Ite {
        cond: Box<FlatExpr>,
        then_br: Box<FlatExpr>,
        else_br: Box<FlatExpr>,
        width: u32,
    },
}

impl FlatExpr {
    pub fn width(&self, vars: &[FlatVar], inputs: &[FlatInput]) -> u32 {
        match self {
            FlatExpr::BoolConst(_) => 1,
            FlatExpr::BitVecConst { width, .. } => *width,
            FlatExpr::Var(id) | FlatExpr::NextVar(id) => vars[*id].ty.bit_width(),
            FlatExpr::Input(id) => inputs[*id].width,
            FlatExpr::Not(_) => 1,
            FlatExpr::BitNot { width, .. } => *width,
            FlatExpr::Binary { width, .. } => *width,
            FlatExpr::Ite { width, .. } => *width,
        }
    }

    pub fn collect_reads(&self, out: &mut BTreeSet<usize>) {
        match self {
            FlatExpr::BoolConst(_) | FlatExpr::BitVecConst { .. } | FlatExpr::Input(_) => {}
            FlatExpr::Var(id) | FlatExpr::NextVar(id) => {
                out.insert(*id);
            }
            FlatExpr::Not(e) | FlatExpr::BitNot { expr: e, .. } => e.collect_reads(out),
            FlatExpr::Binary { lhs, rhs, .. } => {
                lhs.collect_reads(out);
                rhs.collect_reads(out);
            }
            FlatExpr::Ite {
                cond,
                then_br,
                else_br,
                ..
            } => {
                cond.collect_reads(out);
                then_br.collect_reads(out);
                else_br.collect_reads(out);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlatAction {
    pub name: String,
    pub guard: FlatExpr,
    /// Map from FlatVar id -> next-state FlatExpr (omitted variables stay unchanged).
    pub updates: BTreeMap<usize, FlatExpr>,
    /// Static read/write footprints for Partial-Order Reduction (POR) analysis.
    pub reads: BTreeSet<usize>,
    pub writes: BTreeSet<usize>,
}

#[derive(Debug, Clone)]
pub struct FlatSystem {
    pub module_name: String,
    pub vars: Vec<FlatVar>,
    pub inputs: Vec<FlatInput>,
    pub actions: Vec<FlatAction>,
    pub invariant: FlatExpr,
    /// Initial-state predicates extracted from refinement `PROPERTY M!Spec` (`M!Init`).
    pub init_properties: Vec<(String, FlatExpr)>,
    /// Two-state safety properties `[][P(s, s')]_vars` (including refinement `[][M!Next]_M!vars`).
    pub action_properties: Vec<(String, FlatExpr)>,
    /// Optional initial-state filter predicate from extra boolean conjuncts in `Init`.
    pub init_constraint: Option<FlatExpr>,
    /// Optional state-space filter predicate from `.cfg` `CONSTRAINT` / `CONSTRAINTS`.
    pub state_constraint: Option<FlatExpr>,
    /// Optional transition filter predicate from `.cfg` `ACTION_CONSTRAINT` / `ACTION_CONSTRAINTS`.
    pub action_constraint: Option<FlatExpr>,
    /// Weak fairness constraints `WF_vars(A)` extracted from `Spec`.
    pub weak_fairness: Vec<FairnessGroup>,
    /// Strong fairness constraints `SF_vars(A)` extracted from `Spec`.
    pub strong_fairness: Vec<FairnessGroup>,
    /// Leads-to / always-eventually liveness properties (`P ~> Q`, `[]<>Q`).
    pub liveness_properties: Vec<LivenessProperty>,
    /// Temporal properties that could not yet be lowered.
    pub skipped_properties: Vec<String>,
    /// Optional `CHECK_DEADLOCK TRUE|FALSE` directive from `.cfg`.
    pub check_deadlock: Option<bool>,
    /// Optional `SYMMETRY` reduction specification inferred from `.cfg` (`Permutations(S)`).
    pub symmetry: SymmetrySpec,
}

#[derive(Debug, Clone)]
pub struct SymmetryGroup {
    pub name: String,
    pub elements: Vec<String>,
}

/// How a `FlatVar`'s scalar value transforms under a symmetry permutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymmetryValKind {
    /// `ScalarType::Enum`: variants belonging to any symmetry group permute; other variants stay fixed.
    Enum {
        /// For each variant index, `Some((group_idx, elem_idx))` if it belongs to a symmetry group.
        variant_to_group_elem: Vec<Option<(usize, usize)>>,
        /// Indexed by `[group_idx][elem_idx]` -> variant index (empty vec for groups not present).
        elem_to_variant: Vec<Vec<u64>>,
    },
    /// `ScalarType::BitSet`: bits corresponding to elements of `group` permute.
    BitSet { group: usize, elem_to_bit: Vec<u32> },
    /// `ScalarType::PairBitSet`: `int_width`-bit chunks for each element of `group` permute.
    PairBitSet {
        group: usize,
        int_width: u32,
        elem_to_slot: Vec<usize>,
    },
}

/// A group of `FlatVar`s differing only in symmetric map-key coordinates.
#[derive(Debug, Clone)]
pub struct SymmetryVarFamily {
    /// Which symmetry groups index this family (length 1 for 1D `[S -> T]`, 2 for 2D `[S1 -> [S2 -> T]]`).
    pub group_axes: Vec<usize>,
    /// Row-major `FlatVar` IDs indexed by `(e_0, e_1, ...)` where `e_a in 0..groups[group_axes[a]].elements.len()`.
    pub var_ids: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct SymmetrySpec {
    pub groups: Vec<SymmetryGroup>,
    pub var_val_kind: Vec<Option<SymmetryValKind>>,
    pub families: Vec<SymmetryVarFamily>,
    /// Non-empty when `SYMMETRY` was present in `.cfg` but auto-disabled for soundness.
    pub disabled_reason: Option<String>,
}

impl SymmetrySpec {
    pub fn is_active(&self) -> bool {
        !self.groups.is_empty() && self.disabled_reason.is_none()
    }
}

#[derive(Debug, Clone)]
pub struct FairnessGroup {
    pub name: String,
    pub actions: Vec<FlatAction>,
}

#[derive(Debug, Clone)]
pub struct LivenessProperty {
    pub name: String,
    pub obligations: Vec<(FlatExpr, FlatExpr)>,
}

impl FlatSystem {
    pub fn total_state_bits(&self) -> u32 {
        self.vars.iter().map(|v| v.ty.bit_width()).sum()
    }

    pub fn independent_action_pair_stats(&self) -> (usize, usize) {
        let n = self.actions.len();
        if n < 2 {
            return (0, 0);
        }
        let mut total = 0;
        let mut indep = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                total += 1;
                let a = &self.actions[i];
                let b = &self.actions[j];
                let a_conflicts_b = a
                    .writes
                    .iter()
                    .any(|w| b.reads.contains(w) || b.writes.contains(w));
                let b_conflicts_a = b
                    .writes
                    .iter()
                    .any(|w| a.reads.contains(w) || a.writes.contains(w));
                if !a_conflicts_b && !b_conflicts_a {
                    indep += 1;
                }
            }
        }
        (indep, total)
    }
}
