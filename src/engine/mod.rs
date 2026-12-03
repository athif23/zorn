mod lockfree;

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::ir::{
    FlatAction, FlatBinOp, FlatExpr, FlatSystem, ScalarType, SymmetrySpec, SymmetryValKind,
    SymmetryVarFamily,
};

/// Fast non-cryptographic FxHash for bit-packed state deduplication.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.hash;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            let w = u64::from_ne_bytes(chunk);
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for &b in rem {
                tail = (tail << 8) | (b as u64);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(K);
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;
type FxHashSet<T> = std::collections::HashSet<T, FxBuildHasher>;
type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

#[inline]
fn hash_words(words: &[u64]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = 0u64;
    for &w in words {
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    h
}

/// Independent 128-bit fingerprint for `--low-mem` mode (collision prob < 1e-22 at 10^8 states).
#[inline]
fn fp128_words(words: &[u64]) -> (u64, u64) {
    const K1: u64 = 0x517c_c1b7_2722_0a95;
    const K2: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h1 = 0x6a09_e667_f3bc_c908u64;
    let mut h2 = 0xbb67_ae85_84ca_a73bu64;
    for &w in words {
        h1 = (h1.rotate_left(5) ^ w).wrapping_mul(K1);
        let m = w.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h2 = (h2.rotate_left(13) ^ (m ^ (m >> 27))).wrapping_mul(K2);
    }
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h2 ^= h2 >> 29;
    h2 = h2.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (h1, h2)
}

#[derive(Debug, Clone, Copy)]
struct VarSlot {
    word_idx: u16,
    shift: u8,
    width: u8,
    mask: u64,
    clear_mask: u64,
}

#[derive(Debug, Clone, Copy)]
enum Inst {
    Const(u64),
    Var(u16),
    NextVar(u16),
    Input(u16),
    Not,
    BitNot(u64),
    ToBool,
    Jump(u32),
    JumpIfFalseKeep(u32),
    JumpIfTrueOne(u32),
    JumpIfFalseOne(u32),
    JumpIfFalsePop(u32),
    BitAnd(u64),
    BitOr(u64),
    Eq,
    Neq,
    Ult,
    Ulte,
    Ugt,
    Ugte,
    Slt(u8),
    Slte(u8),
    Sgt(u8),
    Sgte(u8),
    Add(u64),
    Sub(u64),
    Mul(u64),
    Udiv(u64),
    Smod(u8, u64),
    Shl(u64),
}

#[derive(Debug, Clone, Copy)]
struct ProgSlice {
    start: u32,
    len: u32,
}

impl ProgSlice {
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy)]
enum FastUpdate {
    Const(u64),
    CopyVar(u16),
    AddConst { var: u16, delta: u64, mask: u64 },
    SubConst { var: u16, delta: u64, mask: u64 },
    Prog(ProgSlice),
}

#[derive(Debug, Clone)]
struct CompiledAction {
    always_false: bool,
    /// Word-0 fused bitmask guard: `(state[0] & w0_guard_mask) == w0_guard_expected`.
    w0_guard_mask: u64,
    w0_guard_expected: u64,
    /// Fused bitmask guards on words >= 1: `(word_idx, mask, expected)`.
    extra_word_eq: Vec<(u16, u64, u64)>,
    /// Individual scalar equalities kept for bucket-var selection.
    fast_eq: Vec<(u16, u64)>,
    /// Individual atomic word bitmask conjuncts kept for shared GuardGroup partitioning.
    atomic_bit_guards: Vec<(u16, u64, u64)>,
    fast_neq: Vec<(u16, u64)>,
    guard_prog: ProgSlice,
    /// Word-0 fused constant/bitset update: `dst[0] = (src[0] & w0_clear_mask) | w0_set_bits`.
    w0_clear_mask: u64,
    w0_set_bits: u64,
    /// Fused constant/bitset updates on words >= 1: `(word_idx, clear_mask, set_bits)`.
    extra_word_updates: Vec<(u16, u64, u64)>,
    /// Remaining non-fused updates (CopyVar, AddConst, SubConst, Prog).
    updates: Vec<(u16, FastUpdate)>,
}

#[derive(Debug, Clone)]
struct CompiledLiveness {
    name: String,
    obligations: Vec<(ProgSlice, ProgSlice)>,
}

#[derive(Debug, Clone)]
struct GuardGroup {
    word_idx: u16,
    mask: u64,
    expected: u64,
    /// Actions whose entire guard is satisfied once `(state[word_idx] & mask) == expected`.
    always_enabled: Vec<usize>,
    /// Actions sharing this guard that still have additional guard conditions.
    checked: Vec<usize>,
}

#[derive(Debug, Clone)]
struct ActionDispatch {
    bucket_var: Option<u16>,
    buckets: Vec<Vec<usize>>,
    groups: Vec<GuardGroup>,
    ungrouped: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct NativeOptions {
    pub enable_por: bool,
    pub force_por: bool,
    pub enable_symmetry: bool,
    pub check_liveness: bool,
    pub check_deadlock: bool,
    pub low_mem: bool,
    pub max_states: usize,
    pub swarm_steps: usize,
    pub swarm_walks: usize,
    pub workers: usize,
}

impl Default for NativeOptions {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            enable_por: true,
            force_por: false,
            enable_symmetry: true,
            check_liveness: true,
            check_deadlock: true,
            low_mem: false,
            max_states: 2_000_000,
            swarm_steps: 200,
            swarm_walks: 20_000,
            workers: cpus.min(8),
        }
    }
}
#[derive(Debug, Clone)]
enum CompiledValKind {
    Enum {
        variant_to_group_elem: Vec<Option<(usize, usize)>>,
        elem_to_variant: Vec<Vec<u64>>,
    },
    BitSet {
        group: usize,
        elem_to_bit: Vec<u32>,
        group_mask: u64,
    },
    PairBitSet {
        group: usize,
        int_width: u32,
        chunk_mask: u64,
        group_mask: u64,
        elem_to_slot: Vec<usize>,
    },
}

struct CompiledSymmetry {
    group_sizes: Vec<usize>,
    families: Vec<SymmetryVarFamily>,
    var_val_kind: Vec<Option<CompiledValKind>>,
    /// Non-family FlatVar IDs whose scalar values permute under symmetry.
    non_family_val_vars: Vec<usize>,
    /// True iff every symmetry group is purely unary (1D non-coupled maps + non-family BitSet/PairBitSet),
    /// enabling O(k log k) zero-backtracking canonicalization.
    all_pure_unary: bool,
    /// Per-group 1D family indices where every member has `var_val_kind == None`.
    unary_families: Vec<Vec<usize>>,
    /// Per-group non-family BitSet variables: `(var_id, elem_to_bit)`.
    unary_bitsets: Vec<Vec<(usize, Vec<u32>)>>,
    /// Per-group non-family PairBitSet variables: `(var_id, int_width, chunk_mask, elem_to_slot)`.
    #[allow(clippy::type_complexity)]
    unary_pair_bitsets: Vec<Vec<(usize, u32, u64, Vec<usize>)>>,
    /// Per-group non-family Enum variables holding elements of that group: `(var_id, elem_to_variant)`.
    non_family_enums: Vec<Vec<(usize, Vec<u64>)>>,
    /// Per-group 1D families whose values are BitSets: `(fam_idx, val_group, elem_to_bit, group_mask)`.
    #[allow(clippy::type_complexity)]
    coupled_1d_bitsets: Vec<Vec<(usize, usize, Vec<u32>, u64)>>,
    /// Per-group 1D families whose values are Enums: `fam_idx`.
    coupled_1d_enums: Vec<Vec<usize>>,
    /// Per-group 2D `[g, g]` families with `val_kind == None`.
    coupled_2d_same: Vec<Vec<usize>>,
    /// Per-group 2D `[g, g2]` / `[g2, g]` families with `val_kind == None`: `(fam_idx, is_first_axis)`.
    coupled_2d_cross: Vec<Vec<(usize, bool)>>,
}

impl CompiledSymmetry {
    fn from_spec(spec: &SymmetrySpec) -> Option<Self> {
        if !spec.is_active() {
            return None;
        }
        let g_count = spec.groups.len();
        let group_sizes: Vec<usize> = spec.groups.iter().map(|g| g.elements.len()).collect();

        let var_val_kind: Vec<Option<CompiledValKind>> = spec
            .var_val_kind
            .iter()
            .map(|opt| {
                opt.as_ref().map(|k| match k {
                    SymmetryValKind::Enum {
                        variant_to_group_elem,
                        elem_to_variant,
                    } => CompiledValKind::Enum {
                        variant_to_group_elem: variant_to_group_elem.clone(),
                        elem_to_variant: elem_to_variant.clone(),
                    },
                    SymmetryValKind::BitSet { group, elem_to_bit } => {
                        let mut group_mask = 0u64;
                        for &b in elem_to_bit {
                            if b < 64 {
                                group_mask |= 1u64 << b;
                            }
                        }
                        CompiledValKind::BitSet {
                            group: *group,
                            elem_to_bit: elem_to_bit.clone(),
                            group_mask,
                        }
                    }
                    SymmetryValKind::PairBitSet {
                        group,
                        int_width,
                        elem_to_slot,
                    } => {
                        let chunk_mask = if *int_width >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << *int_width) - 1
                        };
                        let mut group_mask = 0u64;
                        for &slot in elem_to_slot {
                            let shift = slot as u32 * *int_width;
                            if shift < 64 {
                                group_mask |= chunk_mask << shift;
                            }
                        }
                        CompiledValKind::PairBitSet {
                            group: *group,
                            int_width: *int_width,
                            chunk_mask,
                            group_mask,
                            elem_to_slot: elem_to_slot.clone(),
                        }
                    }
                })
            })
            .collect();

        let mut in_family = vec![false; var_val_kind.len()];
        for fam in &spec.families {
            for &vid in &fam.var_ids {
                if vid < in_family.len() {
                    in_family[vid] = true;
                }
            }
        }

        let mut non_family_val_vars = Vec::new();
        for (vid, vk) in var_val_kind.iter().enumerate() {
            if !in_family[vid] && vk.is_some() {
                non_family_val_vars.push(vid);
            }
        }

        if spec.families.is_empty() && non_family_val_vars.is_empty() {
            return None;
        }

        let mut all_pure_unary = true;
        let mut unary_families = vec![Vec::new(); g_count];
        let mut unary_bitsets = vec![Vec::new(); g_count];
        let mut unary_pair_bitsets = vec![Vec::new(); g_count];
        let mut non_family_enums = vec![Vec::new(); g_count];
        let mut coupled_1d_bitsets = vec![Vec::new(); g_count];
        let mut coupled_1d_enums = vec![Vec::new(); g_count];
        let mut coupled_2d_same = vec![Vec::new(); g_count];
        let mut coupled_2d_cross = vec![Vec::new(); g_count];

        for &vid in &non_family_val_vars {
            match var_val_kind[vid].as_ref().unwrap() {
                CompiledValKind::BitSet {
                    group, elem_to_bit, ..
                } => {
                    unary_bitsets[*group].push((vid, elem_to_bit.clone()));
                }
                CompiledValKind::PairBitSet {
                    group,
                    int_width,
                    chunk_mask,
                    elem_to_slot,
                    ..
                } => {
                    unary_pair_bitsets[*group].push((
                        vid,
                        *int_width,
                        *chunk_mask,
                        elem_to_slot.clone(),
                    ));
                }
                CompiledValKind::Enum {
                    elem_to_variant, ..
                } => {
                    all_pure_unary = false;
                    for (g, map) in elem_to_variant.iter().enumerate() {
                        if !map.is_empty() {
                            non_family_enums[g].push((vid, map.clone()));
                        }
                    }
                }
            }
        }

        for (fam_idx, fam) in spec.families.iter().enumerate() {
            let all_val_none = fam.var_ids.iter().all(|&vid| var_val_kind[vid].is_none());
            if fam.group_axes.len() == 1 {
                let g = fam.group_axes[0];
                if all_val_none {
                    unary_families[g].push(fam_idx);
                } else {
                    all_pure_unary = false;
                    if let Some(&first_vid) = fam.var_ids.first() {
                        match var_val_kind[first_vid].as_ref() {
                            Some(CompiledValKind::BitSet {
                                group,
                                elem_to_bit,
                                group_mask,
                            }) => {
                                coupled_1d_bitsets[g].push((
                                    fam_idx,
                                    *group,
                                    elem_to_bit.clone(),
                                    *group_mask,
                                ));
                            }
                            Some(CompiledValKind::Enum { .. }) => {
                                coupled_1d_enums[g].push(fam_idx);
                            }
                            _ => {}
                        }
                    }
                }
            } else {
                all_pure_unary = false;
                if fam.group_axes.len() == 2 && all_val_none {
                    let (g0, g1) = (fam.group_axes[0], fam.group_axes[1]);
                    if g0 == g1 {
                        coupled_2d_same[g0].push(fam_idx);
                    } else {
                        coupled_2d_cross[g0].push((fam_idx, true));
                        coupled_2d_cross[g1].push((fam_idx, false));
                    }
                }
            }
        }

        Some(Self {
            group_sizes,
            families: spec.families.clone(),
            var_val_kind,
            non_family_val_vars,
            all_pure_unary,
            unary_families,
            unary_bitsets,
            unary_pair_bitsets,
            non_family_enums,
            coupled_1d_bitsets,
            coupled_1d_enums,
            coupled_2d_same,
            coupled_2d_cross,
        })
    }
}

#[inline]
fn permute_scalar_val(raw: u64, kind: &CompiledValKind, perms: &[&[usize]]) -> u64 {
    match kind {
        CompiledValKind::Enum {
            variant_to_group_elem,
            elem_to_variant,
        } => {
            if let Some((g, e)) = variant_to_group_elem.get(raw as usize).copied().flatten() {
                elem_to_variant[g][perms[g][e]]
            } else {
                raw
            }
        }
        CompiledValKind::BitSet {
            group,
            elem_to_bit,
            group_mask,
        } => {
            let mut out = raw & !*group_mask;
            let p = perms[*group];
            for (e_src, &bit_src) in elem_to_bit.iter().enumerate() {
                if ((raw >> bit_src) & 1) != 0 {
                    out |= 1u64 << elem_to_bit[p[e_src]];
                }
            }
            out
        }
        CompiledValKind::PairBitSet {
            group,
            int_width,
            chunk_mask,
            group_mask,
            elem_to_slot,
        } => {
            let mut out = raw & !*group_mask;
            let p = perms[*group];
            for (e_src, &slot_src) in elem_to_slot.iter().enumerate() {
                let chunk = (raw >> (slot_src as u32 * *int_width)) & *chunk_mask;
                let slot_dst = elem_to_slot[p[e_src]];
                out |= chunk << (slot_dst as u32 * *int_width);
            }
            out
        }
    }
}

#[derive(Debug, Clone)]
pub struct NativeStats {
    pub states_explored: usize,
    pub transitions_fired: usize,
    pub por_reductions: usize,
    pub liveness_checked: usize,
    pub liveness_ms: f64,
    pub elapsed_ms: f64,
    pub mode: &'static str,
}

pub type TraceStep = (Option<String>, Vec<(String, String)>);

#[derive(Debug, Clone)]
pub enum NativeOutcome {
    ExhaustiveSafe(NativeStats),
    BoundedSafe(NativeStats),
    Unsafe {
        violated_property: String,
        trace: Vec<TraceStep>,
        stats: NativeStats,
    },
}

trait StateWords: Clone + Eq + Hash + Send + Sync + 'static {
    fn zero(words: usize) -> Self;
    fn as_slice(&self) -> &[u64];
    fn as_mut_slice(&mut self) -> &mut [u64];
}

impl<const W: usize> StateWords for [u64; W] {
    #[inline]
    fn zero(_words: usize) -> Self {
        [0u64; W]
    }
    #[inline]
    fn as_slice(&self) -> &[u64] {
        self
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        self
    }
}

impl StateWords for Box<[u64]> {
    #[inline]
    fn zero(words: usize) -> Self {
        vec![0u64; words].into_boxed_slice()
    }
    #[inline]
    fn as_slice(&self) -> &[u64] {
        self
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        self
    }
}

struct LivenessFairnessCache {
    use_bitmask: bool,
    wf_en: Vec<u64>,
    sf_en: Vec<u64>,
    wf_edge: Vec<u64>,
    sf_edge: Vec<u64>,
    member_stamp: Vec<u32>,
    cur_member_stamp: u32,
    idx_stamp: Vec<u32>,
    on_st_stamp: Vec<u32>,
    idx_arr: Vec<u32>,
    low_arr: Vec<u32>,
    cur_tarjan_stamp: u32,
}

impl LivenessFairnessCache {
    fn new(n_states: usize, n_edges: usize, n_wf: usize, n_sf: usize) -> Self {
        const MAX_EDGE_CACHE: usize = 2_000_000;
        let use_bitmask = n_wf < 64 && n_sf < 64;
        Self {
            use_bitmask,
            wf_en: if use_bitmask && n_wf > 0 {
                vec![u64::MAX; n_states]
            } else {
                Vec::new()
            },
            sf_en: if use_bitmask && n_sf > 0 {
                vec![u64::MAX; n_states]
            } else {
                Vec::new()
            },
            wf_edge: if use_bitmask && n_wf > 0 && n_edges <= MAX_EDGE_CACHE {
                vec![u64::MAX; n_edges]
            } else {
                Vec::new()
            },
            sf_edge: if use_bitmask && n_sf > 0 && n_edges <= MAX_EDGE_CACHE {
                vec![u64::MAX; n_edges]
            } else {
                Vec::new()
            },
            member_stamp: vec![0; n_states],
            cur_member_stamp: 0,
            idx_stamp: vec![0; n_states],
            on_st_stamp: vec![0; n_states],
            idx_arr: vec![0; n_states],
            low_arr: vec![0; n_states],
            cur_tarjan_stamp: 0,
        }
    }

    #[inline]
    fn next_member_stamp(&mut self) -> u32 {
        if self.cur_member_stamp == u32::MAX {
            self.member_stamp.fill(0);
            self.cur_member_stamp = 0;
        }
        self.cur_member_stamp += 1;
        self.cur_member_stamp
    }

    #[inline]
    fn next_tarjan_stamp(&mut self) -> u32 {
        if self.cur_tarjan_stamp == u32::MAX {
            self.idx_stamp.fill(0);
            self.on_st_stamp.fill(0);
            self.cur_tarjan_stamp = 0;
        }
        self.cur_tarjan_stamp += 1;
        self.cur_tarjan_stamp
    }
}

pub struct NativeEngine<'a> {
    sys: &'a FlatSystem,
    slots: Vec<VarSlot>,
    num_words: usize,
    packed_bits: u32,
    code: Vec<Inst>,
    actions: Vec<CompiledAction>,
    dispatch: ActionDispatch,
    inv_prog: ProgSlice,
    init_prop_progs: Vec<(String, ProgSlice)>,
    action_prop_progs: Vec<(String, ProgSlice)>,
    init_constraint_prog: ProgSlice,
    constraint_prog: ProgSlice,
    action_constraint_prog: ProgSlice,
    wf_groups: Vec<Vec<CompiledAction>>,
    sf_groups: Vec<Vec<CompiledAction>>,
    liveness: Vec<CompiledLiveness>,
    conflicts: Vec<Vec<usize>>,
    guard_nes: Vec<Vec<(ProgSlice, Vec<usize>)>>,
    invisible: Vec<bool>,
    invisible_count: usize,
    por_has_prunable_cluster: bool,
    indep_ratio: f64,
    symmetry: Option<CompiledSymmetry>,
}

impl<'a> NativeEngine<'a> {
    pub fn new(sys: &'a FlatSystem) -> Self {
        let packed_widths = infer_packed_widths(sys);
        let (slots, num_words, packed_bits) = pack_var_slots(&packed_widths);

        let mut code = Vec::new();
        let inv_prog = compile_expr_to_slice(&sys.invariant, &mut code);
        let mut init_prop_progs = Vec::with_capacity(sys.init_properties.len());
        for (name, prop) in &sys.init_properties {
            let prog = compile_expr_to_slice(prop, &mut code);
            init_prop_progs.push((name.clone(), prog));
        }
        let mut action_prop_progs = Vec::with_capacity(sys.action_properties.len());
        for (name, prop) in &sys.action_properties {
            let prog = compile_expr_to_slice(prop, &mut code);
            action_prop_progs.push((name.clone(), prog));
        }
        let init_constraint_prog = match &sys.init_constraint {
            Some(c) => compile_expr_to_slice(c, &mut code),
            None => ProgSlice { start: 0, len: 0 },
        };
        let constraint_prog = match &sys.state_constraint {
            Some(c) => compile_expr_to_slice(c, &mut code),
            None => ProgSlice { start: 0, len: 0 },
        };
        let action_constraint_prog = match &sys.action_constraint {
            Some(ac) => compile_expr_to_slice(ac, &mut code),
            None => ProgSlice { start: 0, len: 0 },
        };

        let compiled_actions: Vec<CompiledAction> = sys
            .actions
            .iter()
            .map(|act| compile_action(act, &slots, &mut code))
            .collect();

        let wf_groups: Vec<Vec<CompiledAction>> = sys
            .weak_fairness
            .iter()
            .map(|g| {
                g.actions
                    .iter()
                    .map(|act| compile_action(act, &slots, &mut code))
                    .collect()
            })
            .collect();

        let sf_groups: Vec<Vec<CompiledAction>> = sys
            .strong_fairness
            .iter()
            .map(|g| {
                g.actions
                    .iter()
                    .map(|act| compile_action(act, &slots, &mut code))
                    .collect()
            })
            .collect();

        let liveness: Vec<CompiledLiveness> = sys
            .liveness_properties
            .iter()
            .map(|lp| CompiledLiveness {
                name: lp.name.clone(),
                obligations: lp
                    .obligations
                    .iter()
                    .map(|(p, q)| {
                        (
                            compile_expr_to_slice(p, &mut code),
                            compile_expr_to_slice(q, &mut code),
                        )
                    })
                    .collect(),
            })
            .collect();

        let dispatch = build_action_dispatch(&slots, &compiled_actions);

        let mut inv_vars = BTreeSet::new();
        sys.invariant.collect_reads(&mut inv_vars);
        for (_, prop) in &sys.init_properties {
            prop.collect_reads(&mut inv_vars);
        }
        for (_, prop) in &sys.action_properties {
            prop.collect_reads(&mut inv_vars);
        }

        let n = sys.actions.len();
        let mut conflicts = vec![Vec::new(); n];
        let mut guard_nes = vec![Vec::new(); n];
        let mut invisible = vec![false; n];

        for (i, a) in sys.actions.iter().enumerate() {
            invisible[i] = !a.writes.iter().any(|w| inv_vars.contains(w));

            for (j, b) in sys.actions.iter().enumerate() {
                if i == j {
                    continue;
                }
                let a_hits_b = a
                    .writes
                    .iter()
                    .any(|w| b.reads.contains(w) || b.writes.contains(w));
                let b_hits_a = b
                    .writes
                    .iter()
                    .any(|w| a.reads.contains(w) || a.writes.contains(w));
                if a_hits_b || b_hits_a {
                    conflicts[i].push(j);
                }
            }

            let mut conjuncts = Vec::new();
            flatten_flat_and(&a.guard, &mut conjuncts);
            for conj in conjuncts {
                let mut c_reads = BTreeSet::new();
                conj.collect_reads(&mut c_reads);
                let mut writers = Vec::new();
                for (j, b) in sys.actions.iter().enumerate() {
                    if i != j && b.writes.iter().any(|w| c_reads.contains(w)) {
                        writers.push(j);
                    }
                }
                let prog = compile_expr_to_slice(&conj, &mut code);
                guard_nes[i].push((prog, writers));
            }
        }

        let invisible_count = invisible.iter().filter(|&&v| v).count();
        let mut por_has_prunable_cluster = false;
        if invisible_count > 0 && n > 1 {
            let mut seen = vec![false; n];
            let mut stack = Vec::with_capacity(n);
            for seed in 0..n {
                if !invisible[seed] {
                    continue;
                }
                seen.fill(false);
                stack.clear();
                seen[seed] = true;
                stack.push(seed);
                let mut count = 0usize;
                while let Some(x) = stack.pop() {
                    count += 1;
                    for &y in &conflicts[x] {
                        if !seen[y] {
                            seen[y] = true;
                            stack.push(y);
                        }
                    }
                }
                if count < n {
                    por_has_prunable_cluster = true;
                    break;
                }
            }
        }

        let (indep, total_pairs) = sys.independent_action_pair_stats();
        let indep_ratio = if total_pairs > 0 {
            indep as f64 / total_pairs as f64
        } else {
            0.0
        };

        Self {
            sys,
            slots,
            num_words,
            packed_bits,
            code,
            actions: compiled_actions,
            dispatch,
            inv_prog,
            init_prop_progs,
            action_prop_progs,
            init_constraint_prog,
            constraint_prog,
            action_constraint_prog,
            wf_groups,
            sf_groups,
            liveness,
            conflicts,
            guard_nes,
            invisible,
            invisible_count,
            por_has_prunable_cluster,
            indep_ratio,
            symmetry: CompiledSymmetry::from_spec(&sys.symmetry),
        }
    }
    pub fn symmetry_active(&self) -> bool {
        self.symmetry.is_some()
    }

    pub fn packed_bits(&self) -> u32 {
        self.packed_bits
    }

    pub fn num_words(&self) -> usize {
        self.num_words
    }

    #[inline]
    fn apply_symmetry_perm<S: StateWords>(
        &self,
        sym: &CompiledSymmetry,
        src: &S,
        perms: &[&[usize]],
    ) -> S {
        let mut dst = src.clone();
        let src_slice = src.as_slice();
        let dst_slice = dst.as_mut_slice();

        for &vid in &sym.non_family_val_vars {
            let raw = self.get_var_slice(src_slice, vid);
            let kind = sym.var_val_kind[vid].as_ref().unwrap();
            let v2 = permute_scalar_val(raw, kind, perms);
            self.set_var_slice(dst_slice, vid, v2);
        }

        for fam in &sym.families {
            match fam.group_axes.as_slice() {
                [g] => {
                    let p = perms[*g];
                    for (e_src, &src_vid) in fam.var_ids.iter().enumerate() {
                        let dst_vid = fam.var_ids[p[e_src]];
                        let raw = self.get_var_slice(src_slice, src_vid);
                        let val = match sym.var_val_kind[src_vid].as_ref() {
                            Some(k) => permute_scalar_val(raw, k, perms),
                            None => raw,
                        };
                        self.set_var_slice(dst_slice, dst_vid, val);
                    }
                }
                [g0, g1] => {
                    let k1 = sym.group_sizes[*g1];
                    let p0 = perms[*g0];
                    let p1 = perms[*g1];
                    for (e0, &pe0) in p0.iter().enumerate() {
                        let d0 = pe0 * k1;
                        let s0 = e0 * k1;
                        for (e1, &pe1) in p1.iter().enumerate() {
                            let src_vid = fam.var_ids[s0 + e1];
                            let dst_vid = fam.var_ids[d0 + pe1];
                            let raw = self.get_var_slice(src_slice, src_vid);
                            let val = match sym.var_val_kind[src_vid].as_ref() {
                                Some(k) => permute_scalar_val(raw, k, perms),
                                None => raw,
                            };
                            self.set_var_slice(dst_slice, dst_vid, val);
                        }
                    }
                }
                axes => {
                    let nd = axes.len();
                    for (flat_src, &src_vid) in fam.var_ids.iter().enumerate() {
                        let mut rem = flat_src;
                        let mut coords = [0usize; 8];
                        for a in (0..nd).rev() {
                            let sz = sym.group_sizes[axes[a]];
                            coords[a] = rem % sz;
                            rem /= sz;
                        }
                        let mut flat_dst = 0usize;
                        for a in 0..nd {
                            let g = axes[a];
                            flat_dst = flat_dst * sym.group_sizes[g] + perms[g][coords[a]];
                        }
                        let dst_vid = fam.var_ids[flat_dst];
                        let raw = self.get_var_slice(src_slice, src_vid);
                        let val = match sym.var_val_kind[src_vid].as_ref() {
                            Some(k) => permute_scalar_val(raw, k, perms),
                            None => raw,
                        };
                        self.set_var_slice(dst_slice, dst_vid, val);
                    }
                }
            }
        }
        dst
    }

    #[inline]
    fn cmp_unary_elem(
        &self,
        sym: &CompiledSymmetry,
        g: usize,
        a: usize,
        b: usize,
        words: &[u64],
    ) -> std::cmp::Ordering {
        for &fam_idx in &sym.unary_families[g] {
            let fam = &sym.families[fam_idx];
            let va = self.get_var_slice(words, fam.var_ids[a]);
            let vb = self.get_var_slice(words, fam.var_ids[b]);
            if va != vb {
                return va.cmp(&vb);
            }
        }
        for (vid, elem_to_bit) in &sym.unary_bitsets[g] {
            let raw = self.get_var_slice(words, *vid);
            let ba = (raw >> elem_to_bit[a]) & 1;
            let bb = (raw >> elem_to_bit[b]) & 1;
            if ba != bb {
                return ba.cmp(&bb);
            }
        }
        for (vid, int_width, chunk_mask, elem_to_slot) in &sym.unary_pair_bitsets[g] {
            let raw = self.get_var_slice(words, *vid);
            let ca = (raw >> (elem_to_slot[a] as u32 * *int_width)) & *chunk_mask;
            let cb = (raw >> (elem_to_slot[b] as u32 * *int_width)) & *chunk_mask;
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        std::cmp::Ordering::Equal
    }

    fn canonicalize_state<S: StateWords>(&self, state: &S) -> S {
        let Some(ref sym) = self.symmetry else {
            return state.clone();
        };
        let words = state.as_slice();
        let g_count = sym.group_sizes.len();

        // Fast path: pure unary symmetry (e.g. TwoPhaseCommit) -> O(k log k), zero backtracking.
        if sym.all_pure_unary {
            if g_count == 1 && sym.group_sizes[0] <= 64 {
                let k = sym.group_sizes[0];
                let mut order = [0usize; 64];
                for (i, slot) in order.iter_mut().take(k).enumerate() {
                    *slot = i;
                }
                order[..k].sort_unstable_by(|&a, &b| self.cmp_unary_elem(sym, 0, a, b, words));
                let mut perm = [0usize; 64];
                for (new_pos, &old_e) in order[..k].iter().enumerate() {
                    perm[old_e] = new_pos;
                }
                let perm_refs: [&[usize]; 1] = [&perm[..k]];
                return self.apply_symmetry_perm(sym, state, &perm_refs);
            }
            let mut perms_owned: Vec<Vec<usize>> = Vec::with_capacity(g_count);
            for (g, &k) in sym.group_sizes.iter().enumerate() {
                let mut order: Vec<usize> = (0..k).collect();
                order.sort_unstable_by(|&a, &b| self.cmp_unary_elem(sym, g, a, b, words));
                let mut perm = vec![0usize; k];
                for (new_pos, &old_e) in order.iter().enumerate() {
                    perm[old_e] = new_pos;
                }
                perms_owned.push(perm);
            }
            let perm_refs: Vec<&[usize]> = perms_owned.iter().map(|v| v.as_slice()).collect();
            return self.apply_symmetry_perm(sym, state, &perm_refs);
        }

        // General exact path: equivariant signature partitioning + exact bucket backtracking.
        let mut orders: Vec<Vec<usize>> = Vec::with_capacity(g_count);
        let mut buckets: Vec<(usize, usize, usize)> = Vec::new(); // (group, start, end) where end - start > 1

        for (g, &k) in sym.group_sizes.iter().enumerate() {
            let mut sigs: Vec<Vec<u64>> = (0..k)
                .map(|e| self.equivariant_elem_sig(sym, g, e, words))
                .collect();
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_unstable_by(|&a, &b| sigs[a].cmp(&sigs[b]));

            let mut start = 0usize;
            while start < k {
                let mut end = start + 1;
                while end < k && sigs[order[end]] == sigs[order[start]] {
                    end += 1;
                }
                if end - start > 1 {
                    buckets.push((g, start, end));
                }
                start = end;
            }
            // Drop sigs early.
            sigs.clear();
            orders.push(order);
        }

        let mut perms_scratch: Vec<Vec<usize>> =
            sym.group_sizes.iter().map(|&k| vec![0usize; k]).collect();
        let mut best: Option<S> = None;

        self.search_symmetry_buckets(
            sym,
            state,
            &buckets,
            0,
            &mut orders,
            &mut perms_scratch,
            &mut best,
        );
        best.unwrap_or_else(|| state.clone())
    }

    fn equivariant_elem_sig(
        &self,
        sym: &CompiledSymmetry,
        g: usize,
        e: usize,
        words: &[u64],
    ) -> Vec<u64> {
        let mut sig = Vec::new();
        for &fam_idx in &sym.unary_families[g] {
            let fam = &sym.families[fam_idx];
            sig.push(self.get_var_slice(words, fam.var_ids[e]));
        }
        for (vid, elem_to_bit) in &sym.unary_bitsets[g] {
            let raw = self.get_var_slice(words, *vid);
            sig.push((raw >> elem_to_bit[e]) & 1);
        }
        for (vid, int_width, chunk_mask, elem_to_slot) in &sym.unary_pair_bitsets[g] {
            let raw = self.get_var_slice(words, *vid);
            sig.push((raw >> (elem_to_slot[e] as u32 * *int_width)) & *chunk_mask);
        }
        for (vid, elem_to_variant) in &sym.non_family_enums[g] {
            let raw = self.get_var_slice(words, *vid);
            sig.push(u64::from(raw == elem_to_variant[e]));
        }
        for (fam_idx, val_group, elem_to_bit, group_mask) in &sym.coupled_1d_bitsets[g] {
            let fam = &sym.families[*fam_idx];
            let raw = self.get_var_slice(words, fam.var_ids[e]);
            sig.push((raw & *group_mask).count_ones() as u64);
            sig.push(raw & !*group_mask);
            if *val_group == g {
                sig.push((raw >> elem_to_bit[e]) & 1);
            }
        }
        for &fam_idx in &sym.coupled_1d_enums[g] {
            let fam = &sym.families[fam_idx];
            let vid = fam.var_ids[e];
            let raw = self.get_var_slice(words, vid);
            let tag = match sym.var_val_kind[vid].as_ref() {
                Some(CompiledValKind::Enum {
                    variant_to_group_elem,
                    ..
                }) => match variant_to_group_elem.get(raw as usize).copied().flatten() {
                    Some((vg, ve)) => {
                        if vg == g && ve == e {
                            2
                        } else {
                            1
                        }
                    }
                    None => 3 + raw,
                },
                _ => raw,
            };
            sig.push(tag);
        }
        let k = sym.group_sizes[g];
        for &fam_idx in &sym.coupled_2d_same[g] {
            let fam = &sym.families[fam_idx];
            sig.push(self.get_var_slice(words, fam.var_ids[e * k + e]));
            let mut r_sum = 0u64;
            let mut r_xor = 0u64;
            let mut c_sum = 0u64;
            let mut c_xor = 0u64;
            for j in 0..k {
                let rv = self.get_var_slice(words, fam.var_ids[e * k + j]);
                r_sum = r_sum.wrapping_add(rv);
                r_xor ^= rv.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let cv = self.get_var_slice(words, fam.var_ids[j * k + e]);
                c_sum = c_sum.wrapping_add(cv);
                c_xor ^= cv.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
            sig.push(r_sum);
            sig.push(r_xor);
            sig.push(c_sum);
            sig.push(c_xor);
        }
        for &(fam_idx, is_first_axis) in &sym.coupled_2d_cross[g] {
            let fam = &sym.families[fam_idx];
            let k0 = sym.group_sizes[fam.group_axes[0]];
            let k1 = sym.group_sizes[fam.group_axes[1]];
            let mut sum = 0u64;
            let mut xor_acc = 0u64;
            if is_first_axis {
                for j in 0..k1 {
                    let v = self.get_var_slice(words, fam.var_ids[e * k1 + j]);
                    sum = sum.wrapping_add(v);
                    xor_acc ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                }
            } else {
                for i in 0..k0 {
                    let v = self.get_var_slice(words, fam.var_ids[i * k1 + e]);
                    sum = sum.wrapping_add(v);
                    xor_acc ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                }
            }
            sig.push(sum);
            sig.push(xor_acc);
        }
        sig
    }

    #[allow(clippy::too_many_arguments)]
    fn search_symmetry_buckets<S: StateWords>(
        &self,
        sym: &CompiledSymmetry,
        state: &S,
        buckets: &[(usize, usize, usize)],
        b_idx: usize,
        orders: &mut [Vec<usize>],
        perms_scratch: &mut [Vec<usize>],
        best: &mut Option<S>,
    ) {
        if b_idx == buckets.len() {
            for (g, order) in orders.iter().enumerate() {
                for (new_pos, &old_e) in order.iter().enumerate() {
                    perms_scratch[g][old_e] = new_pos;
                }
            }
            let perm_refs: Vec<&[usize]> = perms_scratch.iter().map(|v| v.as_slice()).collect();
            let cand = self.apply_symmetry_perm(sym, state, &perm_refs);
            match best {
                None => *best = Some(cand),
                Some(ref cur_best) => {
                    if cand.as_slice() < cur_best.as_slice() {
                        *best = Some(cand);
                    }
                }
            }
            return;
        }
        let (g, start, end) = buckets[b_idx];
        self.permute_bucket_slice(
            sym,
            state,
            buckets,
            b_idx,
            g,
            end,
            start,
            orders,
            perms_scratch,
            best,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn permute_bucket_slice<S: StateWords>(
        &self,
        sym: &CompiledSymmetry,
        state: &S,
        buckets: &[(usize, usize, usize)],
        b_idx: usize,
        g: usize,
        end: usize,
        pos: usize,
        orders: &mut [Vec<usize>],
        perms_scratch: &mut [Vec<usize>],
        best: &mut Option<S>,
    ) {
        if pos == end {
            self.search_symmetry_buckets(
                sym,
                state,
                buckets,
                b_idx + 1,
                orders,
                perms_scratch,
                best,
            );
            return;
        }
        for i in pos..end {
            orders[g].swap(pos, i);
            self.permute_bucket_slice(
                sym,
                state,
                buckets,
                b_idx,
                g,
                end,
                pos + 1,
                orders,
                perms_scratch,
                best,
            );
            orders[g].swap(pos, i);
        }
    }

    /// Reconstruct a 100% concrete, step-valid TLA+ counterexample trace from a chain of
    /// canonicalized states `[c_0, ..., c_d]` (zero permutation jumps between steps).
    fn concretize_symmetry_trace<S: StateWords>(
        &self,
        canon_chain: &[S],
        violated: &str,
        is_deadlock: bool,
    ) -> Vec<TraceStep> {
        let empty_inputs: [u64; 0] = [];
        let inits: Vec<S> = self.build_init_states();
        let Some(mut curr) = inits
            .into_iter()
            .find(|init| self.canonicalize_state(init) == canon_chain[0])
        else {
            return canon_chain
                .iter()
                .map(|st| (None, self.decode_state(st.as_slice())))
                .collect();
        };

        let mut trace: Vec<TraceStep> = vec![(None, self.decode_state(curr.as_slice()))];

        for target_canon in &canon_chain[1..] {
            let curr_slice = curr.as_slice();
            let mut matched = None;
            self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                let next = self.apply_action_into(&curr, a_idx, &empty_inputs);
                if self.canonicalize_state(&next) == *target_canon {
                    matched = Some((a_idx, next));
                    return false;
                }
                true
            });
            let Some((a_idx, next)) = matched else {
                // Fallback should never happen for a sound symmetric spec.
                trace.push((
                    Some("symmetry-step".to_string()),
                    self.decode_state(target_canon.as_slice()),
                ));
                curr = target_canon.clone();
                continue;
            };
            trace.push((
                Some(self.sys.actions[a_idx].name.clone()),
                self.decode_state(next.as_slice()),
            ));
            curr = next;
        }

        if !is_deadlock {
            let curr_slice = curr.as_slice();
            self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                let next = self.apply_action_into(&curr, a_idx, &empty_inputs);
                if self
                    .check_transition_properties(curr_slice, next.as_slice(), &empty_inputs)
                    .as_deref()
                    == Some(violated)
                {
                    trace.push((
                        Some(self.sys.actions[a_idx].name.clone()),
                        self.decode_state(next.as_slice()),
                    ));
                    return false;
                }
                true
            });
        }

        trace
    }

    #[inline(always)]
    fn get_var_slice(&self, words: &[u64], var_id: usize) -> u64 {
        let slot = self.slots[var_id];
        (words[slot.word_idx as usize] >> slot.shift) & slot.mask
    }

    #[inline(always)]
    fn set_var_slice(&self, words: &mut [u64], var_id: usize, val: u64) {
        let slot = self.slots[var_id];
        let v = val & slot.mask;
        let w = &mut words[slot.word_idx as usize];
        *w = (*w & slot.clear_mask) | (v << slot.shift);
    }

    #[inline]
    fn eval_prog(
        &self,
        prog: ProgSlice,
        state: &[u64],
        next_state: Option<&[u64]>,
        inputs: &[u64],
    ) -> u64 {
        if prog.len == 0 {
            return 1;
        }
        let mut stack = [0u64; 64];
        let mut sp: usize = 0;
        let code = &self.code[prog.start as usize..(prog.start + prog.len) as usize];
        let mut pc: usize = 0;

        while pc < code.len() {
            match code[pc] {
                Inst::Const(v) => {
                    stack[sp] = v;
                    sp += 1;
                }
                Inst::Var(id) => {
                    stack[sp] = self.get_var_slice(state, id as usize);
                    sp += 1;
                }
                Inst::NextVar(id) => {
                    let ns = next_state.unwrap();
                    stack[sp] = self.get_var_slice(ns, id as usize);
                    sp += 1;
                }
                Inst::Input(id) => {
                    stack[sp] = inputs[id as usize];
                    sp += 1;
                }
                Inst::Not => {
                    stack[sp - 1] = u64::from(stack[sp - 1] == 0);
                }
                Inst::BitNot(mask) => {
                    stack[sp - 1] = (!stack[sp - 1]) & mask;
                }
                Inst::ToBool => {
                    stack[sp - 1] = u64::from(stack[sp - 1] != 0);
                }
                Inst::Jump(target) => {
                    pc = target as usize;
                    continue;
                }
                Inst::JumpIfFalseKeep(target) => {
                    if stack[sp - 1] == 0 {
                        pc = target as usize;
                        continue;
                    } else {
                        sp -= 1;
                    }
                }
                Inst::JumpIfTrueOne(target) => {
                    if stack[sp - 1] != 0 {
                        stack[sp - 1] = 1;
                        pc = target as usize;
                        continue;
                    } else {
                        sp -= 1;
                    }
                }
                Inst::JumpIfFalseOne(target) => {
                    if stack[sp - 1] == 0 {
                        stack[sp - 1] = 1;
                        pc = target as usize;
                        continue;
                    } else {
                        sp -= 1;
                    }
                }
                Inst::JumpIfFalsePop(target) => {
                    sp -= 1;
                    if stack[sp] == 0 {
                        pc = target as usize;
                        continue;
                    }
                }
                Inst::BitAnd(mask) => {
                    sp -= 1;
                    stack[sp - 1] = (stack[sp - 1] & stack[sp]) & mask;
                }
                Inst::BitOr(mask) => {
                    sp -= 1;
                    stack[sp - 1] = (stack[sp - 1] | stack[sp]) & mask;
                }
                Inst::Eq => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] == stack[sp]);
                }
                Inst::Neq => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] != stack[sp]);
                }
                Inst::Ult => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] < stack[sp]);
                }
                Inst::Ulte => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] <= stack[sp]);
                }
                Inst::Ugt => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] > stack[sp]);
                }
                Inst::Ugte => {
                    sp -= 1;
                    stack[sp - 1] = u64::from(stack[sp - 1] >= stack[sp]);
                }
                Inst::Slt(w) => {
                    sp -= 1;
                    stack[sp - 1] =
                        u64::from(sign_extend(stack[sp - 1], w) < sign_extend(stack[sp], w));
                }
                Inst::Slte(w) => {
                    sp -= 1;
                    stack[sp - 1] =
                        u64::from(sign_extend(stack[sp - 1], w) <= sign_extend(stack[sp], w));
                }
                Inst::Sgt(w) => {
                    sp -= 1;
                    stack[sp - 1] =
                        u64::from(sign_extend(stack[sp - 1], w) > sign_extend(stack[sp], w));
                }
                Inst::Sgte(w) => {
                    sp -= 1;
                    stack[sp - 1] =
                        u64::from(sign_extend(stack[sp - 1], w) >= sign_extend(stack[sp], w));
                }
                Inst::Add(mask) => {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1].wrapping_add(stack[sp]) & mask;
                }
                Inst::Sub(mask) => {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1].wrapping_sub(stack[sp]) & mask;
                }
                Inst::Mul(mask) => {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1].wrapping_mul(stack[sp]) & mask;
                }
                Inst::Udiv(mask) => {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1].checked_div(stack[sp]).unwrap_or(0) & mask;
                }
                Inst::Smod(w, mask) => {
                    sp -= 1;
                    stack[sp - 1] = euclid_mod_bits(stack[sp - 1], stack[sp], w, mask);
                }
                Inst::Shl(mask) => {
                    sp -= 1;
                    let sh = stack[sp];
                    stack[sp - 1] = if sh < 64 {
                        (stack[sp - 1] << sh) & mask
                    } else {
                        0
                    };
                }
            }
            pc += 1;
        }
        stack[0]
    }

    #[inline]
    fn is_compiled_action_enabled(
        &self,
        act: &CompiledAction,
        state: &[u64],
        inputs: &[u64],
    ) -> bool {
        if act.always_false || (state[0] & act.w0_guard_mask) != act.w0_guard_expected {
            return false;
        }
        if !act.extra_word_eq.is_empty() {
            for &(word_idx, mask, expected) in &act.extra_word_eq {
                if (state[word_idx as usize] & mask) != expected {
                    return false;
                }
            }
        }
        if !act.fast_neq.is_empty() {
            for &(var_id, forbidden) in &act.fast_neq {
                if self.get_var_slice(state, var_id as usize) == forbidden {
                    return false;
                }
            }
        }
        if act.guard_prog.is_empty() {
            true
        } else {
            self.eval_prog(act.guard_prog, state, None, inputs) != 0
        }
    }

    #[inline]
    fn is_action_enabled(&self, act_idx: usize, state: &[u64], inputs: &[u64]) -> bool {
        self.is_compiled_action_enabled(&self.actions[act_idx], state, inputs)
    }

    #[inline(always)]
    fn is_action_enabled_u64(&self, act: &CompiledAction, w0: u64) -> bool {
        if act.always_false || (w0 & act.w0_guard_mask) != act.w0_guard_expected {
            return false;
        }
        if !act.fast_neq.is_empty() {
            for &(var_id, forbidden) in &act.fast_neq {
                let slot = self.slots[var_id as usize];
                if ((w0 >> slot.shift) & slot.mask) == forbidden {
                    return false;
                }
            }
        }
        if act.guard_prog.is_empty() {
            true
        } else {
            self.eval_prog(act.guard_prog, &[w0], None, &[]) != 0
        }
    }

    #[inline(always)]
    fn apply_action_u64(&self, act: &CompiledAction, w0: u64) -> u64 {
        let mut dst = (w0 & act.w0_clear_mask) | act.w0_set_bits;
        if !act.updates.is_empty() {
            let src = [w0];
            for &(var_id, update) in &act.updates {
                let val = match update {
                    FastUpdate::Const(c) => c,
                    FastUpdate::CopyVar(v) => {
                        let s = self.slots[v as usize];
                        (w0 >> s.shift) & s.mask
                    }
                    FastUpdate::AddConst { var, delta, mask } => {
                        let s = self.slots[var as usize];
                        ((w0 >> s.shift) & s.mask).wrapping_add(delta) & mask
                    }
                    FastUpdate::SubConst { var, delta, mask } => {
                        let s = self.slots[var as usize];
                        ((w0 >> s.shift) & s.mask).wrapping_sub(delta) & mask
                    }
                    FastUpdate::Prog(prog) => self.eval_prog(prog, &src, None, &[]),
                };
                let slot = self.slots[var_id as usize];
                dst = (dst & slot.clear_mask) | ((val & slot.mask) << slot.shift);
            }
        }
        dst
    }

    #[inline]
    fn apply_compiled_action<S: StateWords>(
        &self,
        state: &S,
        act: &CompiledAction,
        inputs: &[u64],
    ) -> S {
        let mut next = state.clone();
        let src = state.as_slice();
        let dst = next.as_mut_slice();
        dst[0] = (dst[0] & act.w0_clear_mask) | act.w0_set_bits;
        if !act.extra_word_updates.is_empty() {
            for &(word_idx, clear_mask, set_bits) in &act.extra_word_updates {
                let w = &mut dst[word_idx as usize];
                *w = (*w & clear_mask) | set_bits;
            }
        }
        if !act.updates.is_empty() {
            for &(var_id, update) in &act.updates {
                let val = match update {
                    FastUpdate::Const(c) => c,
                    FastUpdate::CopyVar(v) => self.get_var_slice(src, v as usize),
                    FastUpdate::AddConst { var, delta, mask } => {
                        self.get_var_slice(src, var as usize).wrapping_add(delta) & mask
                    }
                    FastUpdate::SubConst { var, delta, mask } => {
                        self.get_var_slice(src, var as usize).wrapping_sub(delta) & mask
                    }
                    FastUpdate::Prog(prog) => self.eval_prog(prog, src, None, inputs),
                };
                self.set_var_slice(dst, var_id as usize, val);
            }
        }
        next
    }

    #[inline]
    fn apply_action_into<S: StateWords>(&self, state: &S, act_idx: usize, inputs: &[u64]) -> S {
        self.apply_compiled_action(state, &self.actions[act_idx], inputs)
    }

    #[inline]
    fn check_init_safety(&self, init: &[u64], inputs: &[u64]) -> Option<String> {
        if self.eval_prog(self.inv_prog, init, None, inputs) == 0 {
            return Some("INVARIANT".to_string());
        }
        for (name, prog) in &self.init_prop_progs {
            if self.eval_prog(*prog, init, None, inputs) == 0 {
                return Some(name.clone());
            }
        }
        None
    }

    #[inline(always)]
    fn transition_satisfies_constraints(&self, curr: &[u64], next: &[u64], inputs: &[u64]) -> bool {
        if !self.constraint_prog.is_empty()
            && self.eval_prog(self.constraint_prog, next, None, inputs) == 0
        {
            return false;
        }
        if !self.action_constraint_prog.is_empty()
            && self.eval_prog(self.action_constraint_prog, curr, Some(next), inputs) == 0
        {
            return false;
        }
        true
    }

    #[inline]
    fn check_state_invariant(&self, state: &[u64], inputs: &[u64]) -> Option<String> {
        if self.eval_prog(self.inv_prog, state, None, inputs) == 0 {
            Some("INVARIANT".to_string())
        } else {
            None
        }
    }

    #[inline]
    fn check_action_properties(
        &self,
        curr: &[u64],
        next: &[u64],
        inputs: &[u64],
    ) -> Option<String> {
        if !self.action_prop_progs.is_empty() && curr != next {
            for (name, prog) in &self.action_prop_progs {
                if self.eval_prog(*prog, curr, Some(next), inputs) == 0 {
                    return Some(name.clone());
                }
            }
        }
        None
    }

    #[inline]
    fn check_transition_properties(
        &self,
        curr: &[u64],
        next: &[u64],
        inputs: &[u64],
    ) -> Option<String> {
        if let Some(v) = self.check_state_invariant(next, inputs) {
            return Some(v);
        }
        self.check_action_properties(curr, next, inputs)
    }

    fn build_init_states<S: StateWords>(&self) -> Vec<S> {
        let mut states = vec![S::zero(self.num_words)];
        let empty_inputs = vec![0u64; self.sys.inputs.len()];
        let mut temp_code = Vec::new();
        for v in &self.sys.vars {
            let choices: &[FlatExpr] = if v.init_choices.is_empty() {
                std::slice::from_ref(&v.init)
            } else {
                v.init_choices.as_slice()
            };
            if choices.len() == 1 {
                temp_code.clear();
                let prog = compile_expr_to_slice(&choices[0], &mut temp_code);
                for s in &mut states {
                    let val =
                        eval_temp_prog(&temp_code, prog, &self.slots, s.as_slice(), &empty_inputs);
                    self.set_var_slice(s.as_mut_slice(), v.id, val);
                }
            } else {
                let mut expanded = Vec::with_capacity(states.len() * choices.len());
                for choice in choices {
                    temp_code.clear();
                    let prog = compile_expr_to_slice(choice, &mut temp_code);
                    for s in &states {
                        let mut next_s = s.clone();
                        let val = eval_temp_prog(
                            &temp_code,
                            prog,
                            &self.slots,
                            s.as_slice(),
                            &empty_inputs,
                        );
                        self.set_var_slice(next_s.as_mut_slice(), v.id, val);
                        expanded.push(next_s);
                    }
                }
                states = expanded;
            }
        }
        if !self.init_constraint_prog.is_empty() {
            states.retain(|s| {
                self.eval_prog(self.init_constraint_prog, s.as_slice(), None, &empty_inputs) != 0
            });
        }
        if !self.constraint_prog.is_empty() {
            states.retain(|s| {
                self.eval_prog(self.constraint_prog, s.as_slice(), None, &empty_inputs) != 0
            });
        }
        states
    }

    fn decode_state(&self, state: &[u64]) -> Vec<(String, String)> {
        self.sys
            .vars
            .iter()
            .map(|v| {
                let raw = self.get_var_slice(state, v.id);
                let text = match &v.ty {
                    ScalarType::Bool => {
                        if raw == 0 {
                            "FALSE".to_string()
                        } else {
                            "TRUE".to_string()
                        }
                    }
                    ScalarType::UInt(_) => raw.to_string(),
                    ScalarType::SInt(w) => sign_extend(raw, *w as u8).to_string(),
                    ScalarType::OptInt { .. } => {
                        if let Some(s) = v.ty.opt_int_decode_sentinel(raw) {
                            format!("\"{}\"", s)
                        } else {
                            raw.to_string()
                        }
                    }
                    ScalarType::Enum(variants) => variants
                        .get(raw as usize)
                        .map(|s| format!("\"{}\"", s))
                        .unwrap_or_else(|| format!("enum({})", raw)),
                    ScalarType::BitSet(universe) => {
                        let members: Vec<&str> = universe
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| (raw >> i) & 1 != 0)
                            .map(|(_, s)| s.as_str())
                            .collect();
                        format!("{{{}}}", members.join(", "))
                    }
                    ScalarType::IntBitSet(w) => {
                        let members: Vec<String> = (0..*w)
                            .filter(|i| (raw >> i) & 1 != 0)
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
                                if bit < 64 && ((raw >> bit) & 1 != 0) {
                                    members.push(format!("<<{}, {}>>", g, elem));
                                }
                            }
                        }
                        format!("{{{}}}", members.join(", "))
                    }
                };
                (v.display_name.clone(), text)
            })
            .collect()
    }

    /// Calls `f(a_idx)` for every enabled action on `state`; stops early if `f` returns `false`.
    #[inline]
    fn for_each_enabled_action<F>(&self, state: &[u64], inputs: &[u64], mut f: F)
    where
        F: FnMut(usize) -> bool,
    {
        if let Some(var_id) = self.dispatch.bucket_var {
            let val = self.get_var_slice(state, var_id as usize) as usize;
            if let Some(bucket) = self.dispatch.buckets.get(val) {
                for &a_idx in bucket {
                    if self.is_compiled_action_enabled(&self.actions[a_idx], state, inputs)
                        && !f(a_idx)
                    {
                        return;
                    }
                }
            }
        }
        for group in &self.dispatch.groups {
            if (state[group.word_idx as usize] & group.mask) != group.expected {
                continue;
            }
            for &a_idx in &group.always_enabled {
                if !f(a_idx) {
                    return;
                }
            }
            for &a_idx in &group.checked {
                if self.is_compiled_action_enabled(&self.actions[a_idx], state, inputs) && !f(a_idx)
                {
                    return;
                }
            }
        }
        for &a_idx in &self.dispatch.ungrouped {
            if self.is_compiled_action_enabled(&self.actions[a_idx], state, inputs) && !f(a_idx) {
                return;
            }
        }
    }

    /// Ultra-fast 1-word (`<= 63`-bit) enabled-action visitor: skips disabled GuardGroups in
    /// 1 bitmask test and applies fused constant/bitset updates in 2 instructions.
    #[inline]
    fn for_each_enabled_u64<F>(&self, w0: u64, mut f: F)
    where
        F: FnMut(usize, u64) -> bool,
    {
        if let Some(var_id) = self.dispatch.bucket_var {
            let slot = self.slots[var_id as usize];
            let val = ((w0 >> slot.shift) & slot.mask) as usize;
            if let Some(bucket) = self.dispatch.buckets.get(val) {
                for &a_idx in bucket {
                    let act = &self.actions[a_idx];
                    if self.is_action_enabled_u64(act, w0) {
                        let next_w = self.apply_action_u64(act, w0);
                        if !f(a_idx, next_w) {
                            return;
                        }
                    }
                }
            }
        }
        for group in &self.dispatch.groups {
            if (w0 & group.mask) != group.expected {
                continue;
            }
            for &a_idx in &group.always_enabled {
                let next_w = self.apply_action_u64(&self.actions[a_idx], w0);
                if !f(a_idx, next_w) {
                    return;
                }
            }
            for &a_idx in &group.checked {
                let act = &self.actions[a_idx];
                if self.is_action_enabled_u64(act, w0) {
                    let next_w = self.apply_action_u64(act, w0);
                    if !f(a_idx, next_w) {
                        return;
                    }
                }
            }
        }
        for &a_idx in &self.dispatch.ungrouped {
            let act = &self.actions[a_idx];
            if self.is_action_enabled_u64(act, w0) {
                let next_w = self.apply_action_u64(act, w0);
                if !f(a_idx, next_w) {
                    return;
                }
            }
        }
    }

    fn should_use_por(
        &self,
        opts: &NativeOptions,
        want_liveness: bool,
        use_symmetry: bool,
    ) -> bool {
        if !opts.enable_por
            || want_liveness
            || opts.low_mem
            || use_symmetry
            || !self.constraint_prog.is_empty()
            || !self.action_constraint_prog.is_empty()
        {
            return false;
        }
        if opts.force_por {
            return true;
        }
        if self.invisible_count == 0 || !self.por_has_prunable_cluster {
            return false;
        }
        let n = self.sys.actions.len();
        if opts.workers > 1 && (self.invisible_count * 2 < n || self.indep_ratio < 0.50) {
            return false;
        }
        if n > 64 && self.indep_ratio < 0.50 {
            return false;
        }
        true
    }

    pub fn check(&self, opts: &NativeOptions) -> NativeOutcome {
        if self.num_words == 1 && self.packed_bits <= 63 && self.sys.inputs.is_empty() {
            let want_liveness = opts.check_liveness && !self.liveness.is_empty() && !opts.low_mem;
            let use_symmetry = opts.enable_symmetry && self.symmetry.is_some() && !want_liveness;
            if opts.low_mem {
                return self.run_bfs_low_mem_u64(opts, use_symmetry);
            }
            let use_por = self.should_use_por(opts, want_liveness, use_symmetry);
            if want_liveness {
                return self.run_bfs_with_liveness_u64(opts);
            } else if !use_por && opts.workers > 1 {
                return self.run_bfs_parallel_u64(opts, use_symmetry);
            }
        }
        match self.num_words {
            1 => self.dispatch_check::<[u64; 1]>(opts),
            2 => self.dispatch_check::<[u64; 2]>(opts),
            3 => self.dispatch_check::<[u64; 3]>(opts),
            4 => self.dispatch_check::<[u64; 4]>(opts),
            5 => self.dispatch_check::<[u64; 5]>(opts),
            6 => self.dispatch_check::<[u64; 6]>(opts),
            7..=8 => self.dispatch_check::<[u64; 8]>(opts),
            9..=12 => self.dispatch_check::<[u64; 12]>(opts),
            13..=16 => self.dispatch_check::<[u64; 16]>(opts),
            _ => self.dispatch_check::<Box<[u64]>>(opts),
        }
    }

    fn dispatch_check<S: StateWords>(&self, opts: &NativeOptions) -> NativeOutcome {
        if !self.sys.inputs.is_empty() {
            return self.run_swarm::<S>(opts);
        }
        let want_liveness = opts.check_liveness && !self.liveness.is_empty() && !opts.low_mem;
        let use_symmetry = opts.enable_symmetry && self.symmetry.is_some() && !want_liveness;
        if opts.low_mem {
            return self.run_bfs_low_mem::<S>(opts, use_symmetry);
        }
        let use_por = self.should_use_por(opts, want_liveness, use_symmetry);
        if want_liveness {
            self.run_bfs_with_liveness::<S>(opts)
        } else if !use_por && opts.workers > 1 {
            self.run_bfs_parallel::<S>(opts, use_symmetry)
        } else {
            self.run_bfs_single::<S>(opts, use_por, use_symmetry)
        }
    }

    // ==================== LOW-RAM 128-BIT FINGERPRINT PARALLEL BFS ====================

    fn run_bfs_low_mem<S: StateWords>(
        &self,
        opts: &NativeOptions,
        use_symmetry: bool,
    ) -> NativeOutcome {
        const NUM_SHARDS: usize = 64;
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = if use_symmetry {
            "low-mem-bfs+sym"
        } else {
            "low-mem-bfs"
        };

        let shards: Vec<Mutex<FxHashSet<(u64, u64)>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FxHashSet::with_hasher(FxBuildHasher::default())))
            .collect();
        let mut curr_level: Vec<S> = Vec::with_capacity(inits.len());
        for init in inits {
            if let Some(violated) = self.check_init_safety(init.as_slice(), &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(init.as_slice()))],
                    stats: NativeStats {
                        states_explored: curr_level.len() + 1,
                        transitions_fired: 0,
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }
            let key = if use_symmetry {
                self.canonicalize_state(&init)
            } else {
                init
            };
            let fp = fp128_words(key.as_slice());
            let s_idx = (fp.0 as usize) & (NUM_SHARDS - 1);
            if shards[s_idx].lock().unwrap().insert(fp) {
                curr_level.push(key);
            }
        }

        let total_states = AtomicUsize::new(curr_level.len());
        let total_transitions = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, S, Option<(usize, S)>)>> = Mutex::new(None);
        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;
        let mut depth: usize = 0;

        while !curr_level.is_empty() && !stop_flag.load(Ordering::Relaxed) {
            let level_len = curr_level.len();
            let active_workers = if level_len < 64 {
                1
            } else {
                workers.min(level_len)
            };
            let chunk_size = level_len.div_ceil(active_workers);

            let next_chunks: Vec<Vec<S>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(active_workers);
                for w in 0..active_workers {
                    let start = w * chunk_size;
                    if start >= level_len {
                        break;
                    }
                    let end = (start + chunk_size).min(level_len);
                    let slice = &curr_level[start..end];
                    let shards_ref = &shards;
                    let total_states_ref = &total_states;
                    let total_trans_ref = &total_transitions;
                    let stop_ref = &stop_flag;
                    let violation_ref = &violation;
                    let max_states = opts.max_states;

                    handles.push(scope.spawn(move || {
                        let mut local_next: Vec<S> = Vec::new();
                        let mut local_trans = 0usize;
                        let mut shard_batches: [Vec<LowMemBatchEntry<S>>; NUM_SHARDS] =
                            std::array::from_fn(|_| Vec::new());
                        let mut newly_added: Vec<(usize, u32, u16)> = Vec::new();

                        for (offset, curr) in slice.iter().enumerate() {
                            if stop_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let curr_slice = curr.as_slice();
                            let mut had_enabled = false;

                            self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                                had_enabled = true;
                                let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                if !self.transition_satisfies_constraints(
                                    curr_slice,
                                    next.as_slice(),
                                    &empty_inputs,
                                ) {
                                    return true;
                                }
                                local_trans += 1;

                                if let Some(violated) = self.check_action_properties(
                                    curr_slice,
                                    next.as_slice(),
                                    &empty_inputs,
                                ) {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard =
                                            Some((violated, curr.clone(), Some((a_idx, next))));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    return false;
                                }

                                let key = if use_symmetry {
                                    self.canonicalize_state(&next)
                                } else {
                                    next
                                };
                                let fp = fp128_words(key.as_slice());
                                let shard_id = (fp.0 as usize) & (NUM_SHARDS - 1);
                                shard_batches[shard_id].push((
                                    fp,
                                    key,
                                    offset as u32,
                                    a_idx as u16,
                                ));
                                true
                            });

                            if check_deadlock && !had_enabled && !stop_ref.load(Ordering::Relaxed) {
                                let mut guard = violation_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(("DEADLOCK".to_string(), curr.clone(), None));
                                }
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }

                            if (offset & 63) == 63 {
                                newly_added.clear();
                                flush_low_mem_batches(
                                    &mut shard_batches,
                                    shards_ref,
                                    &mut local_next,
                                    &mut newly_added,
                                    total_states_ref,
                                    max_states,
                                    stop_ref,
                                );
                                for &(next_pos, parent_off, act_id) in &newly_added {
                                    let st = &local_next[next_pos];
                                    if let Some(violated) =
                                        self.check_state_invariant(st.as_slice(), &empty_inputs)
                                    {
                                        let mut guard = violation_ref.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some((
                                                violated,
                                                slice[parent_off as usize].clone(),
                                                Some((act_id as usize, st.clone())),
                                            ));
                                        }
                                        stop_ref.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        }

                        if !stop_ref.load(Ordering::Relaxed) {
                            newly_added.clear();
                            flush_low_mem_batches(
                                &mut shard_batches,
                                shards_ref,
                                &mut local_next,
                                &mut newly_added,
                                total_states_ref,
                                max_states,
                                stop_ref,
                            );
                            for &(next_pos, parent_off, act_id) in &newly_added {
                                let st = &local_next[next_pos];
                                if let Some(violated) =
                                    self.check_state_invariant(st.as_slice(), &empty_inputs)
                                {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            slice[parent_off as usize].clone(),
                                            Some((act_id as usize, st.clone())),
                                        ));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        total_trans_ref.fetch_add(local_trans, Ordering::Relaxed);
                        local_next
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            if let Some((violated, curr, last_step)) = violation.lock().unwrap().take() {
                // Free the fingerprint shards before running trace recovery so peak RAM stays bounded.
                drop(curr_level);
                drop(next_chunks);
                drop(shards);
                let trace =
                    self.recover_shortest_trace(&curr, depth, last_step, use_symmetry, &violated);
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace,
                    stats: NativeStats {
                        states_explored: total_states.load(Ordering::Relaxed),
                        transitions_fired: total_transitions.load(Ordering::Relaxed),
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }

            // Drop `curr_level` immediately to keep peak RAM proportional only to frontier + 16B/state FP set.
            let total_next: usize = next_chunks.iter().map(|v| v.len()).sum();
            let mut next_level = Vec::with_capacity(total_next);
            for mut chunk in next_chunks {
                next_level.append(&mut chunk);
            }
            curr_level = next_level;
            depth += 1;
        }

        let explored = total_states.load(Ordering::Relaxed);
        let stats = NativeStats {
            states_explored: explored,
            transitions_fired: total_transitions.load(Ordering::Relaxed),
            por_reductions: 0,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        };
        if explored >= opts.max_states {
            NativeOutcome::BoundedSafe(stats)
        } else {
            NativeOutcome::ExhaustiveSafe(stats)
        }
    }

    // ==================== PARALLEL BFS + COMPACT CSR + TARJAN SCC LIVENESS ====================

    fn run_bfs_with_liveness<S: StateWords>(&self, opts: &NativeOptions) -> NativeOutcome {
        const NUM_SHARDS: usize = 64;
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = "parallel-bfs+liveness";

        // Sharded map: state -> dense u32 state ID (Phase 2 is single-threaded; no Mutex needed)
        let mut shards: Vec<FxHashMap<S, u32>> = (0..NUM_SHARDS)
            .map(|_| FxHashMap::with_hasher(FxBuildHasher::default()))
            .collect();

        let mut all_states: Vec<S> = Vec::new();
        let mut parents: Vec<(u32, u16)> = Vec::new();
        let mut curr_ids: Vec<u32> = Vec::new();

        for init in inits {
            if let Some(violated) = self.check_init_safety(init.as_slice(), &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(init.as_slice()))],
                    stats: NativeStats {
                        states_explored: all_states.len() + 1,
                        transitions_fired: 0,
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }
            let s_idx = (hash_words(init.as_slice()) as usize) & (NUM_SHARDS - 1);
            let map = &mut shards[s_idx];
            if !map.contains_key(&init) {
                let id = all_states.len() as u32;
                map.insert(init.clone(), id);
                all_states.push(init);
                parents.push((u32::MAX, u16::MAX));
                curr_ids.push(id);
            }
        }

        // Compact CSR adjacency list built level-by-level: only 4 bytes per edge.
        let mut adj_offsets: Vec<u32> = Vec::new();
        let mut adj_targets: Vec<u32> = Vec::new();
        let mut total_transitions = 0usize;
        let stop_flag = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, u32, Option<(usize, S)>)>> = Mutex::new(None);
        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;
        let mut hit_limit = false;

        while !curr_ids.is_empty() && !stop_flag.load(Ordering::Relaxed) {
            let level_len = curr_ids.len();
            let active_workers = if level_len < 64 {
                1
            } else {
                workers.min(level_len)
            };
            let chunk_size = level_len.div_ceil(active_workers);

            // Phase 1 (Parallel): expand every state in `curr_ids` into flat chunk buffers
            // (zero per-state Vec allocations), checking two-state action properties per edge.
            // Pure state invariants are checked once per distinct new state in Phase 2.
            #[allow(clippy::type_complexity)]
            let expanded_chunks: Vec<(Vec<u32>, Vec<u32>, Vec<(u16, S)>)> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(active_workers);
                    let states_ref = &all_states;
                    let stop_ref = &stop_flag;
                    let violation_ref = &violation;

                    for w in 0..active_workers {
                        let start = w * chunk_size;
                        if start >= level_len {
                            break;
                        }
                        let end = (start + chunk_size).min(level_len);
                        let id_slice = &curr_ids[start..end];

                        handles.push(scope.spawn(move || {
                            let mut u_ids = Vec::with_capacity(id_slice.len());
                            let mut offsets = Vec::with_capacity(id_slice.len() + 1);
                            let mut succs = Vec::with_capacity(id_slice.len().saturating_mul(4));
                            offsets.push(0u32);

                            for &u_id in id_slice {
                                if stop_ref.load(Ordering::Relaxed) {
                                    break;
                                }
                                let curr = &states_ref[u_id as usize];
                                let curr_slice = curr.as_slice();
                                let start_succ = succs.len();

                                self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                                    let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                    if !self.transition_satisfies_constraints(
                                        curr_slice,
                                        next.as_slice(),
                                        &empty_inputs,
                                    ) {
                                        return true;
                                    }
                                    if let Some(violated) = self.check_action_properties(
                                        curr_slice,
                                        next.as_slice(),
                                        &empty_inputs,
                                    ) {
                                        let mut guard = violation_ref.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some((violated, u_id, Some((a_idx, next))));
                                        }
                                        stop_ref.store(true, Ordering::Relaxed);
                                        return false;
                                    }
                                    succs.push((a_idx as u16, next));
                                    true
                                });
                                if check_deadlock
                                    && succs.len() == start_succ
                                    && !stop_ref.load(Ordering::Relaxed)
                                {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(("DEADLOCK".to_string(), u_id, None));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                                u_ids.push(u_id);
                                offsets.push(succs.len() as u32);
                            }
                            (u_ids, offsets, succs)
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

            if let Some((violated, u_id, step_opt)) = violation.lock().unwrap().take() {
                return self.build_single_unsafe(
                    violated,
                    u_id as usize,
                    step_opt,
                    &all_states,
                    &parents,
                    all_states.len(),
                    total_transitions,
                    0,
                    t0,
                    mode_label,
                    false,
                );
            }

            // Phase 2: assign dense state IDs, check pure invariants only on newly discovered
            // states, and append CSR edges cleanly in state-ID order.
            // Because `curr_ids` is strictly contiguous `[prev_len .. all_states.len())`,
            // `adj_offsets[u_id]` aligns 1-to-1 with `u_id`!
            let mut next_ids: Vec<u32> = Vec::new();
            for (u_ids, offsets, succs) in expanded_chunks {
                for (i, &u_id) in u_ids.iter().enumerate() {
                    debug_assert_eq!(adj_offsets.len(), u_id as usize);
                    adj_offsets.push(adj_targets.len() as u32);
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    for &(act_id, ref next) in &succs[lo..hi] {
                        total_transitions += 1;
                        let s_idx = (hash_words(next.as_slice()) as usize) & (NUM_SHARDS - 1);
                        let map = &mut shards[s_idx];
                        let v_id = if let Some(&existing) = map.get(next) {
                            existing
                        } else {
                            if let Some(violated) =
                                self.check_state_invariant(next.as_slice(), &empty_inputs)
                            {
                                return self.build_single_unsafe(
                                    violated,
                                    u_id as usize,
                                    Some((act_id as usize, next.clone())),
                                    &all_states,
                                    &parents,
                                    all_states.len(),
                                    total_transitions,
                                    0,
                                    t0,
                                    mode_label,
                                    false,
                                );
                            }
                            if all_states.len() >= opts.max_states {
                                hit_limit = true;
                                break;
                            }
                            let new_id = all_states.len() as u32;
                            map.insert(next.clone(), new_id);
                            all_states.push(next.clone());
                            parents.push((u_id, act_id));
                            next_ids.push(new_id);
                            new_id
                        };
                        adj_targets.push(v_id);
                    }
                    if hit_limit {
                        break;
                    }
                }
                if hit_limit {
                    break;
                }
            }

            if hit_limit {
                break;
            }
            curr_ids = next_ids;
        }
        adj_offsets.push(adj_targets.len() as u32);

        if hit_limit {
            return NativeOutcome::BoundedSafe(NativeStats {
                states_explored: all_states.len(),
                transitions_fired: total_transitions,
                por_reductions: 0,
                liveness_checked: 0,
                liveness_ms: 0.0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode_label,
            });
        }

        // Drop hash maps before Tarjan SCC to free RAM immediately.
        drop(shards);

        // Phase 3: Exact Tarjan SCC + Weak Fairness (`WF_vars`) liveness check!
        let t_live = Instant::now();
        if let Some((prop_name, lasso_states)) =
            self.verify_liveness_tarjan(&all_states, &adj_offsets, &adj_targets, &parents)
        {
            let trace = lasso_states
                .into_iter()
                .map(|(lbl, st)| (lbl, self.decode_state(st.as_slice())))
                .collect();
            return NativeOutcome::Unsafe {
                violated_property: format!("LIVENESS: {}", prop_name),
                trace,
                stats: NativeStats {
                    states_explored: all_states.len(),
                    transitions_fired: total_transitions,
                    por_reductions: 0,
                    liveness_checked: self.liveness.len(),
                    liveness_ms: t_live.elapsed().as_secs_f64() * 1000.0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    mode: mode_label,
                },
            };
        }

        NativeOutcome::ExhaustiveSafe(NativeStats {
            states_explored: all_states.len(),
            transitions_fired: total_transitions,
            por_reductions: 0,
            liveness_checked: self.liveness.len(),
            liveness_ms: t_live.elapsed().as_secs_f64() * 1000.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        })
    }

    fn group_enabled_at<S: StateWords>(&self, group: &[CompiledAction], state: &S) -> bool {
        let empty_inputs: [u64; 0] = [];
        let s_slice = state.as_slice();
        for act in group {
            if self.is_compiled_action_enabled(act, s_slice, &empty_inputs) {
                let next = self.apply_compiled_action(state, act, &empty_inputs);
                if next.as_slice() != s_slice {
                    return true;
                }
            }
        }
        false
    }

    fn group_taken_by_edge<S: StateWords>(&self, group: &[CompiledAction], u: &S, v: &S) -> bool {
        let u_slice = u.as_slice();
        let v_slice = v.as_slice();
        if u_slice == v_slice {
            return false;
        }
        let empty_inputs: [u64; 0] = [];
        for act in group {
            if self.is_compiled_action_enabled(act, u_slice, &empty_inputs) {
                let next = self.apply_compiled_action(u, act, &empty_inputs);
                if next.as_slice() == v_slice {
                    return true;
                }
            }
        }
        false
    }

    fn wf_enabled_at<S: StateWords>(&self, wf_idx: usize, state: &S) -> bool {
        self.group_enabled_at(&self.wf_groups[wf_idx], state)
    }

    fn wf_taken_by_edge<S: StateWords>(&self, wf_idx: usize, u: &S, v: &S) -> bool {
        self.group_taken_by_edge(&self.wf_groups[wf_idx], u, v)
    }

    fn sf_enabled_at<S: StateWords>(&self, sf_idx: usize, state: &S) -> bool {
        self.group_enabled_at(&self.sf_groups[sf_idx], state)
    }

    fn sf_taken_by_edge<S: StateWords>(&self, sf_idx: usize, u: &S, v: &S) -> bool {
        self.group_taken_by_edge(&self.sf_groups[sf_idx], u, v)
    }

    /// Exact Tarjan SCC + Weak Fairness (`WF_vars`) verification for every `P ~> Q` obligation.
    #[allow(clippy::type_complexity)]
    fn verify_liveness_tarjan<S: StateWords>(
        &self,
        all_states: &[S],
        adj_offsets: &[u32],
        adj_targets: &[u32],
        parents: &[(u32, u16)],
    ) -> Option<(String, Vec<(Option<String>, S)>)> {
        let n = all_states.len();
        let empty_inputs: [u64; 0] = [];
        let mut cache = LivenessFairnessCache::new(
            n,
            adj_targets.len(),
            self.wf_groups.len(),
            self.sf_groups.len(),
        );
        let mut is_not_q = vec![false; n];
        let mut reach_bad = vec![false; n];
        let mut index_of = vec![u32::MAX; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut queue = VecDeque::new();
        let mut bad_nodes: Vec<u32> = Vec::new();
        let mut tarjan_stack: Vec<u32> = Vec::new();
        let mut call_stack: Vec<(u32, usize)> = Vec::new();

        for lp in &self.liveness {
            for &(p_prog, q_prog) in &lp.obligations {
                // 1. Find all `~Q` states reachable from a `P /\ ~Q` state without passing through `Q`.
                is_not_q.fill(false);
                reach_bad.fill(false);
                queue.clear();
                bad_nodes.clear();

                for (i, st) in all_states.iter().enumerate() {
                    let s = st.as_slice();
                    if self.eval_prog(q_prog, s, None, &empty_inputs) == 0 {
                        is_not_q[i] = true;
                        if self.eval_prog(p_prog, s, None, &empty_inputs) != 0 {
                            reach_bad[i] = true;
                            queue.push_back(i as u32);
                        }
                    }
                }

                while let Some(u) = queue.pop_front() {
                    bad_nodes.push(u);
                    let start = adj_offsets[u as usize] as usize;
                    let end = adj_offsets[u as usize + 1] as usize;
                    for &v in &adj_targets[start..end] {
                        if is_not_q[v as usize] && !reach_bad[v as usize] {
                            reach_bad[v as usize] = true;
                            queue.push_back(v);
                        }
                    }
                }

                if bad_nodes.is_empty() {
                    continue;
                }

                // 2. Check for fair stuttering state `s` in `bad_nodes` (no `WF_k` or `SF_k` enabled at `s`).
                for &u in &bad_nodes {
                    let any_fair_enabled = if cache.use_bitmask {
                        (self.cached_wf_en(&mut cache, u as usize, &all_states[u as usize])
                            | self.cached_sf_en(&mut cache, u as usize, &all_states[u as usize]))
                            != 0
                    } else {
                        let st = &all_states[u as usize];
                        (0..self.wf_groups.len()).any(|k| self.wf_enabled_at(k, st))
                            || (0..self.sf_groups.len()).any(|k| self.sf_enabled_at(k, st))
                    };
                    if !any_fair_enabled {
                        let trace = self.reconstruct_liveness_stutter(u, all_states, parents);
                        return Some((lp.name.clone(), trace));
                    }
                }

                // 3. Iterative Tarjan SCC on subgraph induced by `reach_bad`.
                for &u in &bad_nodes {
                    index_of[u as usize] = u32::MAX;
                    on_stack[u as usize] = false;
                }
                tarjan_stack.clear();
                call_stack.clear();
                let mut next_index: u32 = 0;

                for &root in &bad_nodes {
                    if index_of[root as usize] != u32::MAX {
                        continue;
                    }
                    index_of[root as usize] = next_index;
                    lowlink[root as usize] = next_index;
                    next_index += 1;
                    tarjan_stack.push(root);
                    on_stack[root as usize] = true;
                    call_stack.push((root, adj_offsets[root as usize] as usize));

                    while let Some((v, cursor)) = call_stack.last_mut() {
                        let v_u = *v;
                        let edge_end = adj_offsets[v_u as usize + 1] as usize;
                        if *cursor < edge_end {
                            let w = adj_targets[*cursor];
                            *cursor += 1;
                            if !reach_bad[w as usize] {
                                continue;
                            }
                            if index_of[w as usize] == u32::MAX {
                                index_of[w as usize] = next_index;
                                lowlink[w as usize] = next_index;
                                next_index += 1;
                                tarjan_stack.push(w);
                                on_stack[w as usize] = true;
                                call_stack.push((w, adj_offsets[w as usize] as usize));
                            } else if on_stack[w as usize]
                                && index_of[w as usize] < lowlink[v_u as usize]
                            {
                                lowlink[v_u as usize] = index_of[w as usize];
                            }
                        } else {
                            let finished = v_u;
                            call_stack.pop();
                            if let Some((parent_v, _)) = call_stack.last() {
                                if lowlink[finished as usize] < lowlink[*parent_v as usize] {
                                    lowlink[*parent_v as usize] = lowlink[finished as usize];
                                }
                            }

                            if lowlink[finished as usize] == index_of[finished as usize] {
                                let mut scc = Vec::new();
                                loop {
                                    let w = tarjan_stack.pop().unwrap();
                                    on_stack[w as usize] = false;
                                    scc.push(w);
                                    if w == finished {
                                        break;
                                    }
                                }
                                // Only multi-state SCCs matter here (single-state stuttering was already checked above).
                                if scc.len() >= 2 {
                                    if let Some((fair_scc, fair_set)) = self.find_fair_scc_fixpoint(
                                        scc,
                                        all_states,
                                        adj_offsets,
                                        adj_targets,
                                        &mut cache,
                                    ) {
                                        let trace = self.reconstruct_liveness_lasso(
                                            &fair_scc,
                                            &fair_set,
                                            all_states,
                                            adj_offsets,
                                            adj_targets,
                                            parents,
                                        );
                                        return Some((lp.name.clone(), trace));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    // ==================== SINGLE-CORE & PARALLEL SAFETY BFS ====================

    fn compute_ample_set<S: StateWords>(
        &self,
        state: &S,
        enabled: &[usize],
        enabled_mask: &[bool],
        visited: &FxHashSet<S>,
        inputs: &[u64],
    ) -> Option<Vec<usize>> {
        if enabled.len() <= 1 {
            return None;
        }
        let n = self.sys.actions.len();
        let mut best: Option<Vec<usize>> = None;
        let state_slice = state.as_slice();
        let mut in_set = vec![false; n];
        let mut stack = Vec::with_capacity(n);

        for &seed in enabled {
            if !self.invisible[seed] {
                continue;
            }
            in_set.fill(false);
            stack.clear();
            stack.push(seed);
            in_set[seed] = true;

            while let Some(x) = stack.pop() {
                if enabled_mask[x] {
                    for &y in &self.conflicts[x] {
                        if !in_set[y] {
                            in_set[y] = true;
                            stack.push(y);
                        }
                    }
                } else {
                    let mut best_nes: Option<&[usize]> = None;
                    for (prog, writers) in &self.guard_nes[x] {
                        if self.eval_prog(*prog, state_slice, None, inputs) == 0
                            && best_nes.is_none_or(|b| writers.len() < b.len())
                        {
                            best_nes = Some(writers.as_slice());
                        }
                    }
                    if let Some(nes) = best_nes {
                        for &y in nes {
                            if !in_set[y] {
                                in_set[y] = true;
                                stack.push(y);
                            }
                        }
                    }
                }
            }

            let ample_enabled: Vec<usize> =
                enabled.iter().copied().filter(|&a| in_set[a]).collect();

            if ample_enabled.is_empty() || ample_enabled.len() >= enabled.len() {
                continue;
            }

            let escapes_cycle = ample_enabled.iter().any(|&a| {
                let next = self.apply_action_into(state, a, inputs);
                !visited.contains(&next)
            });
            if !escapes_cycle {
                continue;
            }

            if best.as_ref().is_none_or(|b| ample_enabled.len() < b.len()) {
                best = Some(ample_enabled);
                if best.as_ref().unwrap().len() == 1 {
                    break;
                }
            }
        }

        best
    }

    fn run_bfs_single<S: StateWords>(
        &self,
        opts: &NativeOptions,
        use_por: bool,
        use_symmetry: bool,
    ) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs = Vec::new();
        let mode_label = if use_por {
            "bfs+por"
        } else if use_symmetry {
            "bfs+sym"
        } else {
            "bfs"
        };

        let mut visited: FxHashSet<S> = FxHashSet::with_hasher(FxBuildHasher::default());
        let mut states: Vec<S> = Vec::new();
        let mut parents: Vec<(u32, u16)> = Vec::new();
        let mut head: usize = 0;

        for init in inits {
            if let Some(violated) = self.check_init_safety(init.as_slice(), &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(init.as_slice()))],
                    stats: NativeStats {
                        states_explored: visited.len() + 1,
                        transitions_fired: 0,
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }
            let key = if use_symmetry {
                self.canonicalize_state(&init)
            } else {
                init
            };
            if visited.insert(key.clone()) {
                states.push(key);
                parents.push((u32::MAX, u16::MAX));
            }
        }

        let n_actions = self.sys.actions.len();
        let mut enabled = Vec::with_capacity(n_actions);
        let mut enabled_mask = vec![false; n_actions];
        let mut transitions_fired = 0usize;
        let mut por_reductions = 0usize;
        let mut hit_limit = false;

        while head < states.len() {
            let curr_idx = head;
            head += 1;
            let curr = states[curr_idx].clone();
            let curr_slice = curr.as_slice();

            if use_por {
                enabled.clear();
                enabled_mask.fill(false);
                self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                    enabled.push(a_idx);
                    enabled_mask[a_idx] = true;
                    true
                });
                if opts.check_deadlock && enabled.is_empty() {
                    return self.build_single_unsafe(
                        "DEADLOCK".to_string(),
                        curr_idx,
                        None,
                        &states,
                        &parents,
                        visited.len(),
                        transitions_fired,
                        por_reductions,
                        t0,
                        mode_label,
                        use_symmetry,
                    );
                }
                let ample =
                    self.compute_ample_set(&curr, &enabled, &enabled_mask, &visited, &empty_inputs);
                let slice_to_fire: &[usize] = match ample.as_ref() {
                    Some(v) => {
                        por_reductions += 1;
                        v.as_slice()
                    }
                    None => enabled.as_slice(),
                };
                for &a_idx in slice_to_fire {
                    let next = self.apply_action_into(&curr, a_idx, &empty_inputs);
                    transitions_fired += 1;
                    if let Some(violated) =
                        self.check_action_properties(curr_slice, next.as_slice(), &empty_inputs)
                    {
                        return self.build_single_unsafe(
                            violated,
                            curr_idx,
                            Some((a_idx, next)),
                            &states,
                            &parents,
                            visited.len(),
                            transitions_fired,
                            por_reductions,
                            t0,
                            mode_label,
                            use_symmetry,
                        );
                    }
                    if visited.insert(next.clone()) {
                        if let Some(violated) =
                            self.check_state_invariant(next.as_slice(), &empty_inputs)
                        {
                            return self.build_single_unsafe(
                                violated,
                                curr_idx,
                                Some((a_idx, next)),
                                &states,
                                &parents,
                                visited.len(),
                                transitions_fired,
                                por_reductions,
                                t0,
                                mode_label,
                                use_symmetry,
                            );
                        }
                        if visited.len() >= opts.max_states {
                            hit_limit = true;
                            break;
                        }
                        states.push(next);
                        parents.push((curr_idx as u32, a_idx as u16));
                    }
                }
            } else {
                let mut had_enabled = false;
                let mut found_unsafe: Option<(String, usize, S)> = None;
                self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                    had_enabled = true;
                    let next = self.apply_action_into(&curr, a_idx, &empty_inputs);
                    if !self.transition_satisfies_constraints(
                        curr_slice,
                        next.as_slice(),
                        &empty_inputs,
                    ) {
                        return true;
                    }
                    transitions_fired += 1;
                    if let Some(violated) =
                        self.check_action_properties(curr_slice, next.as_slice(), &empty_inputs)
                    {
                        found_unsafe = Some((violated, a_idx, next));
                        return false;
                    }
                    let key = if use_symmetry {
                        self.canonicalize_state(&next)
                    } else {
                        next
                    };
                    if visited.insert(key.clone()) {
                        if let Some(violated) =
                            self.check_state_invariant(key.as_slice(), &empty_inputs)
                        {
                            found_unsafe = Some((violated, a_idx, key));
                            return false;
                        }
                        if visited.len() >= opts.max_states {
                            hit_limit = true;
                            return false;
                        }
                        states.push(key);
                        parents.push((curr_idx as u32, a_idx as u16));
                    }
                    true
                });
                if let Some((violated, a_idx, bad_st)) = found_unsafe {
                    return self.build_single_unsafe(
                        violated,
                        curr_idx,
                        Some((a_idx, bad_st)),
                        &states,
                        &parents,
                        visited.len(),
                        transitions_fired,
                        por_reductions,
                        t0,
                        mode_label,
                        use_symmetry,
                    );
                }
                if opts.check_deadlock && !had_enabled {
                    return self.build_single_unsafe(
                        "DEADLOCK".to_string(),
                        curr_idx,
                        None,
                        &states,
                        &parents,
                        visited.len(),
                        transitions_fired,
                        por_reductions,
                        t0,
                        mode_label,
                        use_symmetry,
                    );
                }
            }

            if hit_limit {
                break;
            }
        }

        let stats = NativeStats {
            states_explored: visited.len(),
            transitions_fired,
            por_reductions,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        };
        if hit_limit {
            NativeOutcome::BoundedSafe(stats)
        } else {
            NativeOutcome::ExhaustiveSafe(stats)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_single_unsafe<S: StateWords>(
        &self,
        violated: String,
        curr_idx: usize,
        last_step: Option<(usize, S)>,
        states: &[S],
        parents: &[(u32, u16)],
        states_explored: usize,
        transitions_fired: usize,
        por_reductions: usize,
        t0: Instant,
        mode: &'static str,
        use_symmetry: bool,
    ) -> NativeOutcome {
        let trace = if use_symmetry {
            let mut canon_chain: Vec<S> = Vec::new();
            let mut p = curr_idx as u32;
            while p != u32::MAX {
                canon_chain.push(states[p as usize].clone());
                p = parents[p as usize].0;
            }
            canon_chain.reverse();
            self.concretize_symmetry_trace(&canon_chain, &violated, last_step.is_none())
        } else {
            let mut chain: Vec<(Option<String>, S)> = match last_step {
                Some((a_idx, next)) => vec![(Some(self.sys.actions[a_idx].name.clone()), next)],
                None => Vec::new(),
            };
            let mut p = curr_idx as u32;
            while p != u32::MAX {
                let (prev_p, prev_act) = parents[p as usize];
                let act_name = if prev_act == u16::MAX {
                    None
                } else {
                    Some(self.sys.actions[prev_act as usize].name.clone())
                };
                chain.push((act_name, states[p as usize].clone()));
                p = prev_p;
            }
            chain.reverse();
            chain
                .into_iter()
                .map(|(act, st)| (act, self.decode_state(st.as_slice())))
                .collect()
        };
        NativeOutcome::Unsafe {
            violated_property: violated,
            trace,
            stats: NativeStats {
                states_explored,
                transitions_fired,
                por_reductions,
                liveness_checked: 0,
                liveness_ms: 0.0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode,
            },
        }
    }

    fn run_bfs_parallel<S: StateWords>(
        &self,
        opts: &NativeOptions,
        use_symmetry: bool,
    ) -> NativeOutcome {
        const NUM_SHARDS: usize = 64;
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = if use_symmetry {
            "parallel-bfs+sym"
        } else {
            "parallel-bfs"
        };

        let shards: Vec<Mutex<FxHashSet<S>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FxHashSet::with_hasher(FxBuildHasher::default())))
            .collect();
        let mut level0 = Vec::with_capacity(inits.len());
        for init in inits {
            if let Some(violated) = self.check_init_safety(init.as_slice(), &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(init.as_slice()))],
                    stats: NativeStats {
                        states_explored: level0.len() + 1,
                        transitions_fired: 0,
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }
            let key = if use_symmetry {
                self.canonicalize_state(&init)
            } else {
                init
            };
            let s_idx = (hash_words(key.as_slice()) as usize) & (NUM_SHARDS - 1);
            if shards[s_idx].lock().unwrap().insert(key.clone()) {
                level0.push((key, u32::MAX, u16::MAX));
            }
        }

        let init_count = level0.len();
        let mut levels: Vec<Vec<(S, u32, u16)>> = vec![level0];
        let total_states = AtomicUsize::new(init_count);
        let total_transitions = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, usize, Option<(usize, S)>)>> = Mutex::new(None);
        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;

        loop {
            let curr_level = levels.last().unwrap();
            if curr_level.is_empty() || stop_flag.load(Ordering::Relaxed) {
                break;
            }

            let level_len = curr_level.len();
            let active_workers = if level_len < 64 {
                1
            } else {
                workers.min(level_len)
            };
            let chunk_size = level_len.div_ceil(active_workers);

            let next_chunks: Vec<Vec<(S, u32, u16)>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(active_workers);
                for w in 0..active_workers {
                    let start = w * chunk_size;
                    if start >= level_len {
                        break;
                    }
                    let end = (start + chunk_size).min(level_len);
                    let slice = &curr_level[start..end];
                    let shards_ref = &shards;
                    let total_states_ref = &total_states;
                    let total_trans_ref = &total_transitions;
                    let stop_ref = &stop_flag;
                    let violation_ref = &violation;
                    let max_states = opts.max_states;

                    handles.push(scope.spawn(move || {
                        let mut local_next: Vec<(S, u32, u16)> = Vec::new();
                        let mut local_trans = 0usize;
                        let mut shard_batches: [Vec<(S, u32, u16)>; NUM_SHARDS] =
                            std::array::from_fn(|_| Vec::new());

                        for (offset, (curr, _, _)) in slice.iter().enumerate() {
                            if stop_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let curr_idx = (start + offset) as u32;
                            let curr_slice = curr.as_slice();
                            let mut had_enabled = false;

                            self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                                had_enabled = true;
                                let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                if !self.transition_satisfies_constraints(
                                    curr_slice,
                                    next.as_slice(),
                                    &empty_inputs,
                                ) {
                                    return true;
                                }
                                local_trans += 1;

                                if let Some(violated) = self.check_action_properties(
                                    curr_slice,
                                    next.as_slice(),
                                    &empty_inputs,
                                ) {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            curr_idx as usize,
                                            Some((a_idx, next)),
                                        ));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    return false;
                                }

                                let key = if use_symmetry {
                                    self.canonicalize_state(&next)
                                } else {
                                    next
                                };
                                let shard_id =
                                    (hash_words(key.as_slice()) as usize) & (NUM_SHARDS - 1);
                                shard_batches[shard_id].push((key, curr_idx, a_idx as u16));
                                true
                            });

                            if check_deadlock && !had_enabled && !stop_ref.load(Ordering::Relaxed) {
                                let mut guard = violation_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard =
                                        Some(("DEADLOCK".to_string(), curr_idx as usize, None));
                                }
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }

                            if (offset & 63) == 63 {
                                let prev_len = local_next.len();
                                flush_shard_batches(
                                    &mut shard_batches,
                                    shards_ref,
                                    &mut local_next,
                                    total_states_ref,
                                    max_states,
                                    stop_ref,
                                );
                                for (st, parent_idx, act_id) in &local_next[prev_len..] {
                                    if let Some(violated) =
                                        self.check_state_invariant(st.as_slice(), &empty_inputs)
                                    {
                                        let mut guard = violation_ref.lock().unwrap();
                                        if guard.is_none() {
                                            *guard = Some((
                                                violated,
                                                *parent_idx as usize,
                                                Some((*act_id as usize, st.clone())),
                                            ));
                                        }
                                        stop_ref.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                        }

                        if !stop_ref.load(Ordering::Relaxed) {
                            let prev_len = local_next.len();
                            flush_shard_batches(
                                &mut shard_batches,
                                shards_ref,
                                &mut local_next,
                                total_states_ref,
                                max_states,
                                stop_ref,
                            );
                            for (st, parent_idx, act_id) in &local_next[prev_len..] {
                                if let Some(violated) =
                                    self.check_state_invariant(st.as_slice(), &empty_inputs)
                                {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            *parent_idx as usize,
                                            Some((*act_id as usize, st.clone())),
                                        ));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        total_trans_ref.fetch_add(local_trans, Ordering::Relaxed);
                        local_next
                    }));
                }

                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            if let Some((violated, curr_idx, last_step)) = violation.lock().unwrap().take() {
                let trace = if use_symmetry {
                    let mut canon_chain: Vec<S> = Vec::new();
                    let mut d = levels.len();
                    let mut idx = curr_idx;
                    while d > 0 {
                        d -= 1;
                        let (ref st, parent_idx, _) = levels[d][idx];
                        canon_chain.push(st.clone());
                        idx = parent_idx as usize;
                    }
                    canon_chain.reverse();
                    self.concretize_symmetry_trace(&canon_chain, &violated, last_step.is_none())
                } else {
                    let mut chain: Vec<(Option<String>, S)> = match last_step {
                        Some((a_idx, next)) => {
                            vec![(Some(self.sys.actions[a_idx].name.clone()), next)]
                        }
                        None => Vec::new(),
                    };
                    let mut d = levels.len();
                    let mut idx = curr_idx;
                    while d > 0 {
                        d -= 1;
                        let (ref st, parent_idx, act_id) = levels[d][idx];
                        let act_name = if act_id == u16::MAX {
                            None
                        } else {
                            Some(self.sys.actions[act_id as usize].name.clone())
                        };
                        chain.push((act_name, st.clone()));
                        idx = parent_idx as usize;
                    }
                    chain.reverse();
                    chain
                        .into_iter()
                        .map(|(act, st)| (act, self.decode_state(st.as_slice())))
                        .collect()
                };

                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace,
                    stats: NativeStats {
                        states_explored: total_states.load(Ordering::Relaxed),
                        transitions_fired: total_transitions.load(Ordering::Relaxed),
                        por_reductions: 0,
                        liveness_checked: 0,
                        liveness_ms: 0.0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        mode: mode_label,
                    },
                };
            }

            let total_next: usize = next_chunks.iter().map(|v| v.len()).sum();
            let mut next_level = Vec::with_capacity(total_next);
            for mut chunk in next_chunks {
                next_level.append(&mut chunk);
            }
            if next_level.is_empty() || stop_flag.load(Ordering::Relaxed) {
                break;
            }
            levels.push(next_level);
        }

        let explored = total_states.load(Ordering::Relaxed);
        let stats = NativeStats {
            states_explored: explored,
            transitions_fired: total_transitions.load(Ordering::Relaxed),
            por_reductions: 0,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        };
        if explored >= opts.max_states {
            NativeOutcome::BoundedSafe(stats)
        } else {
            NativeOutcome::ExhaustiveSafe(stats)
        }
    }

    fn run_swarm<S: StateWords>(&self, opts: &NativeOptions) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let n_inputs = self.sys.inputs.len();
        let mut inputs = vec![0u64; n_inputs];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;

        let mut transitions_fired = 0usize;
        let mut unique_states = inits.len();

        for walk in 0..opts.swarm_walks {
            let mut curr = inits[walk % inits.len()].clone();
            let mut trace_raw: Vec<(Option<String>, S)> = vec![(None, curr.clone())];

            for _step in 0..opts.swarm_steps {
                let mut fired_any = false;
                let start_act = (next_u64(&mut rng) as usize) % self.sys.actions.len();
                for offset in 0..self.sys.actions.len() {
                    let a_idx = (start_act + offset) % self.sys.actions.len();
                    for attempt in 0..4 {
                        for inp in &mut inputs {
                            *inp = match attempt {
                                0 => 1,
                                1 => 2,
                                2 => (next_u64(&mut rng) % 1000) + 1,
                                _ => (next_u64(&mut rng) % 1_000_000_000) + 1,
                            };
                        }
                        if self.is_action_enabled(a_idx, curr.as_slice(), &inputs) {
                            let next = self.apply_action_into(&curr, a_idx, &inputs);
                            transitions_fired += 1;
                            unique_states += 1;
                            trace_raw
                                .push((Some(self.sys.actions[a_idx].name.clone()), next.clone()));

                            if let Some(violated) = self.check_transition_properties(
                                curr.as_slice(),
                                next.as_slice(),
                                &inputs,
                            ) {
                                let trace = trace_raw
                                    .into_iter()
                                    .map(|(act, st)| (act, self.decode_state(st.as_slice())))
                                    .collect();
                                return NativeOutcome::Unsafe {
                                    violated_property: violated,
                                    trace,
                                    stats: NativeStats {
                                        states_explored: unique_states,
                                        transitions_fired,
                                        por_reductions: 0,
                                        liveness_checked: 0,
                                        liveness_ms: 0.0,
                                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mode: "swarm",
                                    },
                                };
                            }
                            curr = next;
                            fired_any = true;
                            break;
                        }
                    }
                    if fired_any {
                        break;
                    }
                }
                if !fired_any {
                    break;
                }
            }
        }

        NativeOutcome::BoundedSafe(NativeStats {
            states_explored: unique_states,
            transitions_fired,
            por_reductions: 0,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: "swarm",
        })
    }
}

impl<'a> NativeEngine<'a> {
    /// Recover the shortest counterexample trace from `Init` to `target` (at BFS depth `max_depth`)
    /// after a `--low-mem` run discovers a safety or deadlock violation.
    fn recover_shortest_trace<S: StateWords>(
        &self,
        target: &S,
        max_depth: usize,
        last_step: Option<(usize, S)>,
        use_symmetry: bool,
        violated: &str,
    ) -> Vec<TraceStep> {
        const RECOVERY_CAP: usize = 2_000_000;
        let empty_inputs: [u64; 0] = [];
        let inits: Vec<S> = self.build_init_states();

        let mut visited: FxHashSet<S> = FxHashSet::with_hasher(FxBuildHasher::default());
        let mut levels: Vec<Vec<(S, u32, u16)>> = Vec::new();
        let mut init_level = Vec::new();
        for init in inits {
            let key = if use_symmetry {
                self.canonicalize_state(&init)
            } else {
                init
            };
            if &key == target {
                if use_symmetry {
                    return self.concretize_symmetry_trace(&[key], violated, last_step.is_none());
                }
                let mut trace = vec![(None, self.decode_state(key.as_slice()))];
                if let Some((a_idx, next)) = last_step {
                    trace.push((
                        Some(self.sys.actions[a_idx].name.clone()),
                        self.decode_state(next.as_slice()),
                    ));
                }
                return trace;
            }
            if visited.insert(key.clone()) {
                init_level.push((key, u32::MAX, u16::MAX));
            }
        }
        levels.push(init_level);

        for _d in 0..max_depth {
            let curr_level = levels.last().unwrap();
            let mut next_level = Vec::new();
            let mut found_at: Option<(usize, usize)> = None;

            for (curr_idx, (curr, _, _)) in curr_level.iter().enumerate() {
                let curr_slice = curr.as_slice();
                self.for_each_enabled_action(curr_slice, &empty_inputs, |a_idx| {
                    let raw_next = self.apply_action_into(curr, a_idx, &empty_inputs);
                    let key = if use_symmetry {
                        self.canonicalize_state(&raw_next)
                    } else {
                        raw_next
                    };
                    if &key == target {
                        next_level.push((key, curr_idx as u32, a_idx as u16));
                        found_at = Some((levels.len(), next_level.len() - 1));
                        return false;
                    }
                    if visited.len() < RECOVERY_CAP && visited.insert(key.clone()) {
                        next_level.push((key, curr_idx as u32, a_idx as u16));
                    }
                    true
                });
                if found_at.is_some() {
                    break;
                }
            }

            levels.push(next_level);
            if let Some((mut lv, mut idx)) = found_at {
                if use_symmetry {
                    let mut canon_chain: Vec<S> = Vec::new();
                    loop {
                        let (ref st, parent_idx, _) = levels[lv][idx];
                        canon_chain.push(st.clone());
                        if lv == 0 {
                            break;
                        }
                        lv -= 1;
                        idx = parent_idx as usize;
                    }
                    canon_chain.reverse();
                    return self.concretize_symmetry_trace(
                        &canon_chain,
                        violated,
                        last_step.is_none(),
                    );
                }
                let mut chain: Vec<(Option<String>, S)> = match last_step {
                    Some((a_idx, next)) => {
                        vec![(Some(self.sys.actions[a_idx].name.clone()), next)]
                    }
                    None => Vec::new(),
                };
                loop {
                    let (ref st, parent_idx, act_id) = levels[lv][idx];
                    let act_name = if act_id == u16::MAX {
                        None
                    } else {
                        Some(self.sys.actions[act_id as usize].name.clone())
                    };
                    chain.push((act_name, st.clone()));
                    if lv == 0 {
                        break;
                    }
                    lv -= 1;
                    idx = parent_idx as usize;
                }
                chain.reverse();
                return chain
                    .into_iter()
                    .map(|(act, st)| (act, self.decode_state(st.as_slice())))
                    .collect();
            }
            if visited.len() >= RECOVERY_CAP || levels.last().unwrap().is_empty() {
                break;
            }
        }

        // Fallback if the level width exceeded RECOVERY_CAP before reaching target.
        let mut fallback = vec![(
            Some("state (prefix omitted: recovery cap reached)".to_string()),
            self.decode_state(target.as_slice()),
        )];
        if let Some((a_idx, next)) = last_step {
            fallback.push((
                Some(self.sys.actions[a_idx].name.clone()),
                self.decode_state(next.as_slice()),
            ));
        }
        fallback
    }

    #[inline]
    fn cached_wf_en<S: StateWords>(
        &self,
        cache: &mut LivenessFairnessCache,
        u: usize,
        state: &S,
    ) -> u64 {
        if self.wf_groups.is_empty() {
            return 0;
        }
        let cached = cache.wf_en[u];
        if cached != u64::MAX {
            return cached;
        }
        let mut mask = 0u64;
        for k in 0..self.wf_groups.len() {
            if self.wf_enabled_at(k, state) {
                mask |= 1u64 << k;
            }
        }
        cache.wf_en[u] = mask;
        mask
    }

    #[inline]
    fn cached_sf_en<S: StateWords>(
        &self,
        cache: &mut LivenessFairnessCache,
        u: usize,
        state: &S,
    ) -> u64 {
        if self.sf_groups.is_empty() {
            return 0;
        }
        let cached = cache.sf_en[u];
        if cached != u64::MAX {
            return cached;
        }
        let mut mask = 0u64;
        for k in 0..self.sf_groups.len() {
            if self.sf_enabled_at(k, state) {
                mask |= 1u64 << k;
            }
        }
        cache.sf_en[u] = mask;
        mask
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn edge_wf_taken_mask<S: StateWords>(
        &self,
        cache: &mut LivenessFairnessCache,
        e_idx: usize,
        u: usize,
        v: usize,
        u_en: u64,
        needed: u64,
        all_states: &[S],
    ) -> u64 {
        if u == v || (u_en & needed) == 0 {
            return 0;
        }
        if !cache.wf_edge.is_empty() {
            let cached = cache.wf_edge[e_idx];
            if cached != u64::MAX {
                return cached;
            }
            let mut mask = 0u64;
            let mut m = u_en;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.wf_taken_by_edge(k, &all_states[u], &all_states[v]) {
                    mask |= 1u64 << k;
                }
            }
            cache.wf_edge[e_idx] = mask;
            return mask;
        }
        let mut mask = 0u64;
        let mut m = u_en & needed;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.wf_taken_by_edge(k, &all_states[u], &all_states[v]) {
                mask |= 1u64 << k;
            }
        }
        mask
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn edge_sf_taken_mask<S: StateWords>(
        &self,
        cache: &mut LivenessFairnessCache,
        e_idx: usize,
        u: usize,
        v: usize,
        u_en: u64,
        needed: u64,
        all_states: &[S],
    ) -> u64 {
        if u == v || (u_en & needed) == 0 {
            return 0;
        }
        if !cache.sf_edge.is_empty() {
            let cached = cache.sf_edge[e_idx];
            if cached != u64::MAX {
                return cached;
            }
            let mut mask = 0u64;
            let mut m = u_en;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.sf_taken_by_edge(k, &all_states[u], &all_states[v]) {
                    mask |= 1u64 << k;
                }
            }
            cache.sf_edge[e_idx] = mask;
            return mask;
        }
        let mut mask = 0u64;
        let mut m = u_en & needed;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.sf_taken_by_edge(k, &all_states[u], &all_states[v]) {
                mask |= 1u64 << k;
            }
        }
        mask
    }

    /// Emerson-Lei / Tarjan fixpoint for combined Weak Fairness (`WF_vars`) + Strong Fairness (`SF_vars`):
    /// returns `Some((scc, scc_set))` iff a non-trivial sub-SCC satisfies every WF and SF group.
    /// Prunes all unsatisfied SF groups simultaneously per pass using dense stamped arrays (zero hash maps).
    fn find_fair_scc_fixpoint<S: StateWords>(
        &self,
        initial_scc: Vec<u32>,
        all_states: &[S],
        adj_offsets: &[u32],
        adj_targets: &[u32],
        cache: &mut LivenessFairnessCache,
    ) -> Option<(Vec<u32>, FxHashSet<u32>)> {
        let mut worklist: Vec<Vec<u32>> = vec![initial_scc];
        let mut t_stack: Vec<u32> = Vec::new();
        let mut c_stack: Vec<(u32, usize)> = Vec::new();
        let wf_all_mask: u64 = if self.wf_groups.len() < 64 {
            (1u64 << self.wf_groups.len()) - 1
        } else {
            0
        };

        while let Some(scc) = worklist.pop() {
            if scc.len() < 2 {
                continue;
            }
            let scc_stamp = cache.next_member_stamp();
            for &u in &scc {
                cache.member_stamp[u as usize] = scc_stamp;
            }

            if cache.use_bitmask {
                // 1. Check all WF_k simultaneously: satisfied iff some state disables WF_k OR some internal edge takes WF_k.
                let mut always_wf = wf_all_mask;
                if always_wf != 0 {
                    for &u in &scc {
                        always_wf &= self.cached_wf_en(cache, u as usize, &all_states[u as usize]);
                        if always_wf == 0 {
                            break;
                        }
                    }
                    if always_wf != 0 {
                        'wf_edges: for &u in &scc {
                            let u_en =
                                self.cached_wf_en(cache, u as usize, &all_states[u as usize]);
                            if (u_en & always_wf) == 0 {
                                continue;
                            }
                            let s = adj_offsets[u as usize] as usize;
                            let e = adj_offsets[u as usize + 1] as usize;
                            for (offset, &v_nb) in adj_targets[s..e].iter().enumerate() {
                                if v_nb != u && cache.member_stamp[v_nb as usize] == scc_stamp {
                                    let taken = self.edge_wf_taken_mask(
                                        cache,
                                        s + offset,
                                        u as usize,
                                        v_nb as usize,
                                        u_en,
                                        always_wf,
                                        all_states,
                                    );
                                    always_wf &= !taken;
                                    if always_wf == 0 {
                                        break 'wf_edges;
                                    }
                                }
                            }
                        }
                    }
                    if always_wf != 0 {
                        continue;
                    }
                }

                // 2. Check all SF_k simultaneously: satisfied iff NO state enables SF_k OR some internal edge takes SF_k.
                let mut bad_sf = 0u64;
                if !self.sf_groups.is_empty() {
                    for &u in &scc {
                        bad_sf |= self.cached_sf_en(cache, u as usize, &all_states[u as usize]);
                    }
                    if bad_sf != 0 {
                        'sf_edges: for &u in &scc {
                            let u_en =
                                self.cached_sf_en(cache, u as usize, &all_states[u as usize]);
                            if (u_en & bad_sf) == 0 {
                                continue;
                            }
                            let s = adj_offsets[u as usize] as usize;
                            let e = adj_offsets[u as usize + 1] as usize;
                            for (offset, &v_nb) in adj_targets[s..e].iter().enumerate() {
                                if v_nb != u && cache.member_stamp[v_nb as usize] == scc_stamp {
                                    let taken = self.edge_sf_taken_mask(
                                        cache,
                                        s + offset,
                                        u as usize,
                                        v_nb as usize,
                                        u_en,
                                        bad_sf,
                                        all_states,
                                    );
                                    bad_sf &= !taken;
                                    if bad_sf == 0 {
                                        break 'sf_edges;
                                    }
                                }
                            }
                        }
                    }
                }

                if bad_sf == 0 {
                    let scc_set: FxHashSet<u32> = scc.iter().copied().collect();
                    return Some((scc, scc_set));
                }

                // 3. Simultaneous monotone pruning: remove every state enabling ANY failing SF_k.
                let rem_stamp = cache.next_member_stamp();
                let mut remaining: Vec<u32> = Vec::with_capacity(scc.len());
                for u in scc {
                    if (cache.sf_en[u as usize] & bad_sf) == 0 {
                        cache.member_stamp[u as usize] = rem_stamp;
                        remaining.push(u);
                    }
                }
                if remaining.len() < 2 {
                    continue;
                }
                Self::decompose_sub_sccs(
                    &remaining,
                    rem_stamp,
                    adj_offsets,
                    adj_targets,
                    cache,
                    &mut t_stack,
                    &mut c_stack,
                    &mut worklist,
                );
            } else {
                // General fallback for >= 64 WF or SF groups (still uses dense stamped Tarjan and simultaneous SF pruning).
                let mut all_wf_ok = true;
                for wf_idx in 0..self.wf_groups.len() {
                    let mut sat = scc
                        .iter()
                        .any(|&u| !self.wf_enabled_at(wf_idx, &all_states[u as usize]));
                    if !sat {
                        'wf_scan: for &u in &scc {
                            let s = adj_offsets[u as usize] as usize;
                            let e = adj_offsets[u as usize + 1] as usize;
                            for &v_nb in &adj_targets[s..e] {
                                if v_nb != u
                                    && cache.member_stamp[v_nb as usize] == scc_stamp
                                    && self.wf_taken_by_edge(
                                        wf_idx,
                                        &all_states[u as usize],
                                        &all_states[v_nb as usize],
                                    )
                                {
                                    sat = true;
                                    break 'wf_scan;
                                }
                            }
                        }
                    }
                    if !sat {
                        all_wf_ok = false;
                        break;
                    }
                }
                if !all_wf_ok {
                    continue;
                }

                let mut bad_sfs: Vec<usize> = Vec::new();
                for sf_idx in 0..self.sf_groups.len() {
                    let any_enabled = scc
                        .iter()
                        .any(|&u| self.sf_enabled_at(sf_idx, &all_states[u as usize]));
                    if !any_enabled {
                        continue;
                    }
                    let mut taken = false;
                    'sf_scan: for &u in &scc {
                        let s = adj_offsets[u as usize] as usize;
                        let e = adj_offsets[u as usize + 1] as usize;
                        for &v_nb in &adj_targets[s..e] {
                            if v_nb != u
                                && cache.member_stamp[v_nb as usize] == scc_stamp
                                && self.sf_taken_by_edge(
                                    sf_idx,
                                    &all_states[u as usize],
                                    &all_states[v_nb as usize],
                                )
                            {
                                taken = true;
                                break 'sf_scan;
                            }
                        }
                    }
                    if !taken {
                        bad_sfs.push(sf_idx);
                    }
                }

                if bad_sfs.is_empty() {
                    let scc_set: FxHashSet<u32> = scc.iter().copied().collect();
                    return Some((scc, scc_set));
                }

                let rem_stamp = cache.next_member_stamp();
                let mut remaining: Vec<u32> = Vec::with_capacity(scc.len());
                for u in scc {
                    let st = &all_states[u as usize];
                    if !bad_sfs.iter().any(|&k| self.sf_enabled_at(k, st)) {
                        cache.member_stamp[u as usize] = rem_stamp;
                        remaining.push(u);
                    }
                }
                if remaining.len() < 2 {
                    continue;
                }
                Self::decompose_sub_sccs(
                    &remaining,
                    rem_stamp,
                    adj_offsets,
                    adj_targets,
                    cache,
                    &mut t_stack,
                    &mut c_stack,
                    &mut worklist,
                );
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn decompose_sub_sccs(
        remaining: &[u32],
        rem_stamp: u32,
        adj_offsets: &[u32],
        adj_targets: &[u32],
        cache: &mut LivenessFairnessCache,
        t_stack: &mut Vec<u32>,
        c_stack: &mut Vec<(u32, usize)>,
        worklist: &mut Vec<Vec<u32>>,
    ) {
        let tarjan_stamp = cache.next_tarjan_stamp();
        t_stack.clear();
        c_stack.clear();
        let mut next_i: u32 = 0;

        for &root in remaining {
            let r_u = root as usize;
            if cache.idx_stamp[r_u] == tarjan_stamp {
                continue;
            }
            cache.idx_stamp[r_u] = tarjan_stamp;
            cache.idx_arr[r_u] = next_i;
            cache.low_arr[r_u] = next_i;
            next_i += 1;
            t_stack.push(root);
            cache.on_st_stamp[r_u] = tarjan_stamp;
            c_stack.push((root, adj_offsets[r_u] as usize));

            while let Some((v, cursor)) = c_stack.last_mut() {
                let v_u = *v as usize;
                let edge_end = adj_offsets[v_u + 1] as usize;
                if *cursor < edge_end {
                    let w = adj_targets[*cursor];
                    *cursor += 1;
                    let w_u = w as usize;
                    if cache.member_stamp[w_u] != rem_stamp {
                        continue;
                    }
                    if cache.idx_stamp[w_u] != tarjan_stamp {
                        cache.idx_stamp[w_u] = tarjan_stamp;
                        cache.idx_arr[w_u] = next_i;
                        cache.low_arr[w_u] = next_i;
                        next_i += 1;
                        t_stack.push(w);
                        cache.on_st_stamp[w_u] = tarjan_stamp;
                        c_stack.push((w, adj_offsets[w_u] as usize));
                    } else if cache.on_st_stamp[w_u] == tarjan_stamp {
                        let wi = cache.idx_arr[w_u];
                        if wi < cache.low_arr[v_u] {
                            cache.low_arr[v_u] = wi;
                        }
                    }
                } else {
                    let finished = *v;
                    let f_u = finished as usize;
                    c_stack.pop();
                    if let Some((parent_v, _)) = c_stack.last() {
                        let fl = cache.low_arr[f_u];
                        let p_u = *parent_v as usize;
                        if fl < cache.low_arr[p_u] {
                            cache.low_arr[p_u] = fl;
                        }
                    }
                    if cache.low_arr[f_u] == cache.idx_arr[f_u] {
                        let mut sub = Vec::new();
                        loop {
                            let w = t_stack.pop().unwrap();
                            cache.on_st_stamp[w as usize] = 0;
                            sub.push(w);
                            if w == finished {
                                break;
                            }
                        }
                        if sub.len() >= 2 {
                            worklist.push(sub);
                        }
                    }
                }
            }
        }
    }

    fn find_transition_action_name<S: StateWords>(&self, from: &S, to: &S) -> String {
        let empty_inputs: [u64; 0] = [];
        let from_slice = from.as_slice();
        let mut found: Option<String> = None;
        self.for_each_enabled_action(from_slice, &empty_inputs, |a_idx| {
            let next = self.apply_action_into(from, a_idx, &empty_inputs);
            if &next == to {
                found = Some(self.sys.actions[a_idx].name.clone());
                return false;
            }
            true
        });
        found.unwrap_or_else(|| "step".to_string())
    }

    fn reconstruct_prefix_with_actions<S: StateWords>(
        &self,
        target: u32,
        all_states: &[S],
        parents: &[(u32, u16)],
    ) -> Vec<(Option<String>, S)> {
        let mut chain: Vec<(Option<String>, S)> = Vec::new();
        let mut p = target;
        while p != u32::MAX {
            let (prev_p, prev_act) = parents[p as usize];
            let lbl = if prev_p == u32::MAX {
                None
            } else if prev_act != u16::MAX {
                Some(self.sys.actions[prev_act as usize].name.clone())
            } else {
                Some(self.find_transition_action_name(
                    &all_states[prev_p as usize],
                    &all_states[p as usize],
                ))
            };
            chain.push((lbl, all_states[p as usize].clone()));
            p = prev_p;
        }
        chain.reverse();
        chain
    }

    fn reconstruct_liveness_stutter<S: StateWords>(
        &self,
        u: u32,
        all_states: &[S],
        parents: &[(u32, u16)],
    ) -> Vec<(Option<String>, S)> {
        let mut chain = self.reconstruct_prefix_with_actions(u, all_states, parents);
        let loop_state = chain.len().saturating_sub(1);
        chain.push((
            Some(format!(
                "Stuttering forever (loops back to State {})",
                loop_state
            )),
            all_states[u as usize].clone(),
        ));
        chain
    }

    fn reconstruct_liveness_lasso<S: StateWords>(
        &self,
        scc: &[u32],
        scc_set: &FxHashSet<u32>,
        all_states: &[S],
        adj_offsets: &[u32],
        adj_targets: &[u32],
        parents: &[(u32, u16)],
    ) -> Vec<(Option<String>, S)> {
        // Pick the earliest-discovered node in the SCC as the lasso entry point (shortest prefix).
        let start_u = *scc.iter().min().unwrap_or(&scc[0]);
        let mut chain = self.reconstruct_prefix_with_actions(start_u, all_states, parents);
        let loop_start = chain.len().saturating_sub(1);

        // Shortest-path helper restricted strictly to vertices inside `scc_set`.
        let shortest_in_scc = |src: u32, dst: u32| -> Vec<u32> {
            if src == dst {
                return Vec::new();
            }
            let mut q = VecDeque::new();
            let mut prev: FxHashMap<u32, u32> = FxHashMap::with_hasher(FxBuildHasher::default());
            prev.insert(src, u32::MAX);
            q.push_back(src);
            while let Some(curr) = q.pop_front() {
                let s = adj_offsets[curr as usize] as usize;
                let e = adj_offsets[curr as usize + 1] as usize;
                for &nb in &adj_targets[s..e] {
                    if nb != curr && scc_set.contains(&nb) && !prev.contains_key(&nb) {
                        prev.insert(nb, curr);
                        if nb == dst {
                            let mut path = Vec::new();
                            let mut cur = dst;
                            while cur != src {
                                path.push(cur);
                                cur = prev[&cur];
                            }
                            path.reverse();
                            return path;
                        }
                        q.push_back(nb);
                    }
                }
            }
            Vec::new()
        };

        // Build a concrete closed walk inside the SCC that visits a witness for every WF_k group.
        let mut cycle_nodes: Vec<u32> = Vec::new();
        let mut cur = start_u;

        for wf_idx in 0..self.wf_groups.len() {
            if let Some(&dis_u) = scc
                .iter()
                .find(|&&u| !self.wf_enabled_at(wf_idx, &all_states[u as usize]))
            {
                let leg = shortest_in_scc(cur, dis_u);
                if let Some(&last) = leg.last() {
                    cycle_nodes.extend(leg);
                    cur = last;
                }
                continue;
            }
            'find_edge: for &u in scc {
                let s = adj_offsets[u as usize] as usize;
                let e = adj_offsets[u as usize + 1] as usize;
                for &v in &adj_targets[s..e] {
                    if v != u
                        && scc_set.contains(&v)
                        && self.wf_taken_by_edge(
                            wf_idx,
                            &all_states[u as usize],
                            &all_states[v as usize],
                        )
                    {
                        let leg = shortest_in_scc(cur, u);
                        cycle_nodes.extend(leg);
                        cycle_nodes.push(v);
                        cur = v;
                        break 'find_edge;
                    }
                }
            }
        }

        // Ensure the cycle has at least one non-trivial step even when there are no WF groups.
        if cycle_nodes.is_empty() {
            let s = adj_offsets[start_u as usize] as usize;
            let e = adj_offsets[start_u as usize + 1] as usize;
            if let Some(&nb) = adj_targets[s..e]
                .iter()
                .find(|&&v| v != start_u && scc_set.contains(&v))
            {
                cycle_nodes.push(nb);
                cur = nb;
            }
        }

        // Also visit a witness edge for every SF_k that is enabled somewhere in the SCC.
        for sf_idx in 0..self.sf_groups.len() {
            let any_enabled = scc
                .iter()
                .any(|&u| self.sf_enabled_at(sf_idx, &all_states[u as usize]));
            if !any_enabled {
                continue;
            }
            'find_sf_edge: for &u in scc {
                let s = adj_offsets[u as usize] as usize;
                let e = adj_offsets[u as usize + 1] as usize;
                for &v in &adj_targets[s..e] {
                    if v != u
                        && scc_set.contains(&v)
                        && self.sf_taken_by_edge(
                            sf_idx,
                            &all_states[u as usize],
                            &all_states[v as usize],
                        )
                    {
                        let leg = shortest_in_scc(cur, u);
                        cycle_nodes.extend(leg);
                        cycle_nodes.push(v);
                        cur = v;
                        break 'find_sf_edge;
                    }
                }
            }
        }

        // Close the loop back to `start_u`.
        if cur != start_u {
            cycle_nodes.extend(shortest_in_scc(cur, start_u));
        }

        let total_cycle_steps = cycle_nodes.len();
        let mut prev_node = start_u;
        for (i, &node) in cycle_nodes.iter().enumerate() {
            let act_name = self.find_transition_action_name(
                &all_states[prev_node as usize],
                &all_states[node as usize],
            );
            let label = if i + 1 == total_cycle_steps && node == start_u {
                format!("{} -> loops back to State {}", act_name, loop_start)
            } else {
                act_name
            };
            chain.push((Some(label), all_states[node as usize].clone()));
            prev_node = node;
        }
        chain
    }
}

fn compile_action(act: &FlatAction, slots: &[VarSlot], code: &mut Vec<Inst>) -> CompiledAction {
    let mut conjuncts = Vec::new();
    flatten_flat_and(&act.guard, &mut conjuncts);

    let mut always_false = false;
    let mut w0_guard_mask: u64 = 0;
    let mut w0_guard_expected: u64 = 0;
    let mut extra_word_eq: Vec<(u16, u64, u64)> = Vec::new();
    let mut fast_eq = Vec::new();
    let mut atomic_bit_guards: Vec<(u16, u64, u64)> = Vec::new();
    let mut fast_neq = Vec::new();
    let mut rest = Vec::new();

    let mut add_word_guard = |word_idx: u16, mask: u64, expected: u64| -> bool {
        if mask == 0 {
            return expected == 0;
        }
        atomic_bit_guards.push((word_idx, mask, expected));
        if word_idx == 0 {
            let overlap = w0_guard_mask & mask;
            if overlap != 0 && ((w0_guard_expected ^ expected) & overlap) != 0 {
                return false;
            }
            w0_guard_mask |= mask;
            w0_guard_expected |= expected;
        } else if let Some(entry) = extra_word_eq.iter_mut().find(|e| e.0 == word_idx) {
            let overlap = entry.1 & mask;
            if overlap != 0 && ((entry.2 ^ expected) & overlap) != 0 {
                return false;
            }
            entry.1 |= mask;
            entry.2 |= expected;
        } else {
            extra_word_eq.push((word_idx, mask, expected));
        }
        true
    };

    for conj in conjuncts {
        if let FlatExpr::BoolConst(b) = conj {
            if !b {
                always_false = true;
            }
        } else if let Some((var_id, val)) = match_fast_eq(&conj) {
            let slot = slots[var_id];
            if val > slot.mask
                || !add_word_guard(slot.word_idx, slot.mask << slot.shift, val << slot.shift)
            {
                always_false = true;
            } else {
                fast_eq.push((var_id as u16, val));
            }
        } else if let Some((var_id, v_mask, v_exp)) = match_fast_bit_guard(&conj) {
            let slot = slots[var_id];
            let m_in = v_mask & slot.mask;
            if (v_exp & !m_in) != 0
                || !add_word_guard(slot.word_idx, m_in << slot.shift, v_exp << slot.shift)
            {
                always_false = true;
            }
        } else if let Some((var_id, val)) = match_fast_neq(&conj) {
            let slot = slots[var_id];
            // If forbidden value cannot even fit in this variable's packed mask, neq is trivially true.
            if val <= slot.mask {
                fast_neq.push((var_id as u16, val));
            }
        } else {
            rest.push(conj);
        }
    }

    let guard_prog = if rest.is_empty() || always_false {
        ProgSlice { start: 0, len: 0 }
    } else {
        let mut combined = rest[0].clone();
        for c in &rest[1..] {
            combined = FlatExpr::Binary {
                op: FlatBinOp::And,
                lhs: Box::new(combined),
                rhs: Box::new(c.clone()),
                width: 1,
            };
        }
        compile_expr_to_slice(&combined, code)
    };

    let mut w0_clear_mask: u64 = u64::MAX;
    let mut w0_set_bits: u64 = 0;
    let mut extra_word_updates: Vec<(u16, u64, u64)> = Vec::new();
    let mut updates = Vec::new();

    let mut fuse_word_update = |word_idx: u16, clear_mask: u64, set_bits: u64| {
        if word_idx == 0 {
            w0_clear_mask &= clear_mask;
            w0_set_bits = (w0_set_bits & clear_mask) | set_bits;
        } else if let Some(entry) = extra_word_updates.iter_mut().find(|e| e.0 == word_idx) {
            entry.1 &= clear_mask;
            entry.2 = (entry.2 & clear_mask) | set_bits;
        } else {
            extra_word_updates.push((word_idx, clear_mask, set_bits));
        }
    };

    for (&var_id, rhs) in &act.updates {
        let slot = slots[var_id];
        if let Some(c) = match_const_expr(rhs) {
            let set_bits = (c & slot.mask) << slot.shift;
            fuse_word_update(slot.word_idx, slot.clear_mask, set_bits);
        } else if let Some((cm, sb)) = match_self_bitset_update(var_id, rhs, slot) {
            fuse_word_update(slot.word_idx, cm, sb);
        } else {
            let fast = compile_fast_update(rhs, code);
            updates.push((var_id as u16, fast));
        }
    }

    CompiledAction {
        always_false,
        w0_guard_mask,
        w0_guard_expected,
        extra_word_eq,
        fast_eq,
        atomic_bit_guards,
        fast_neq,
        guard_prog,
        w0_clear_mask,
        w0_set_bits,
        extra_word_updates,
        updates,
    }
}

type LowMemBatchEntry<S> = ((u64, u64), S, u32, u16);

fn flush_low_mem_batches<S: StateWords, const N: usize>(
    shard_batches: &mut [Vec<LowMemBatchEntry<S>>; N],
    shards: &[Mutex<FxHashSet<(u64, u64)>>],
    local_next: &mut Vec<S>,
    newly_added: &mut Vec<(usize, u32, u16)>,
    total_states: &AtomicUsize,
    max_states: usize,
    stop_flag: &AtomicBool,
) {
    for (shard_id, batch) in shard_batches.iter_mut().enumerate() {
        if batch.is_empty() {
            continue;
        }
        if stop_flag.load(Ordering::Relaxed) {
            batch.clear();
            continue;
        }
        let mut set = shards[shard_id].lock().unwrap();
        let mut added = 0usize;
        for (fp, st, parent_off, act_id) in batch.drain(..) {
            if set.insert(fp) {
                let pos = local_next.len();
                local_next.push(st);
                newly_added.push((pos, parent_off, act_id));
                added += 1;
            }
        }
        drop(set);
        if added > 0 {
            let prev = total_states.fetch_add(added, Ordering::Relaxed);
            if prev + added >= max_states {
                stop_flag.store(true, Ordering::Relaxed);
            }
        }
    }
}

fn flush_shard_batches<S: StateWords, const N: usize>(
    shard_batches: &mut [Vec<(S, u32, u16)>; N],
    shards: &[Mutex<FxHashSet<S>>],
    local_next: &mut Vec<(S, u32, u16)>,
    total_states: &AtomicUsize,
    max_states: usize,
    stop_flag: &AtomicBool,
) {
    for (shard_id, batch) in shard_batches.iter_mut().enumerate() {
        if batch.is_empty() {
            continue;
        }
        if stop_flag.load(Ordering::Relaxed) {
            batch.clear();
            continue;
        }
        let mut set = shards[shard_id].lock().unwrap();
        let mut added = 0usize;
        for (st, parent, act) in batch.drain(..) {
            if set.insert(st.clone()) {
                local_next.push((st, parent, act));
                added += 1;
            }
        }
        drop(set);
        if added > 0 {
            let prev = total_states.fetch_add(added, Ordering::Relaxed);
            if prev + added >= max_states {
                stop_flag.store(true, Ordering::Relaxed);
            }
        }
    }
}

fn infer_packed_widths(sys: &FlatSystem) -> Vec<u32> {
    let n = sys.vars.len();
    let mut widths: Vec<u32> = sys
        .vars
        .iter()
        .map(|v| v.ty.bit_width().clamp(1, 64))
        .collect();
    if n == 0 {
        return widths;
    }

    // Track provably sound non-negative upper bounds for every variable:
    // Some(m) means 0 <= val <= m inductively across Init and all Next actions;
    // None means unbounded (Top -> keeps original bit width).
    let mut bounds: Vec<Option<u64>> = sys
        .vars
        .iter()
        .map(|v| match &v.ty {
            ScalarType::Bool => Some(1),
            ScalarType::UInt(_) => Some(0),
            ScalarType::Enum(variants) => Some((variants.len().max(1) - 1) as u64),
            ScalarType::BitSet(u) => Some(width_mask((u.len() as u32).clamp(1, 64))),
            ScalarType::IntBitSet(w) => Some(width_mask((*w).clamp(1, 64))),
            ScalarType::PairBitSet { .. } => Some(width_mask(v.ty.bit_width().clamp(1, 64))),
            ScalarType::SInt(_) | ScalarType::OptInt { .. } => None,
        })
        .collect();

    let is_uint: Vec<bool> = sys
        .vars
        .iter()
        .map(|v| matches!(v.ty, ScalarType::UInt(w) if w > 1))
        .collect();

    // Pre-extract action guard bounds per (action, var_id) once.
    let mut conjuncts = Vec::new();
    let action_guard_bounds: Vec<Vec<(u64, Option<u64>)>> = sys
        .actions
        .iter()
        .map(|act| {
            conjuncts.clear();
            flatten_flat_and(&act.guard, &mut conjuncts);
            let mut g_bounds = vec![(0u64, None); n];
            extract_guard_bounds(&conjuncts, &mut g_bounds);
            g_bounds
        })
        .collect();

    // Fixed-point iteration with sound widening to Top (None) if any variable keeps growing.
    let mut widened_any = true;
    while widened_any {
        widened_any = false;
        let max_iters = 32usize;
        let mut last_changed: Vec<usize> = Vec::new();

        for iter in 0..max_iters {
            last_changed.clear();
            for v in &sys.vars {
                let vid = v.id;
                if !is_uint[vid] || bounds[vid].is_none() {
                    continue;
                }
                let orig_w = widths[vid];
                let orig_mask = width_mask(orig_w);
                let mut next_ub = bounds[vid];

                let choices: &[FlatExpr] = if v.init_choices.is_empty() {
                    std::slice::from_ref(&v.init)
                } else {
                    v.init_choices.as_slice()
                };
                for init_e in choices {
                    let ub = eval_expr_upper_bound(init_e, &bounds, None, orig_mask);
                    next_ub = join_ub(next_ub, ub, orig_mask);
                }

                for (a_idx, act) in sys.actions.iter().enumerate() {
                    if let Some(rhs) = act.updates.get(&vid) {
                        let ub = eval_expr_upper_bound(
                            rhs,
                            &bounds,
                            Some(&action_guard_bounds[a_idx]),
                            orig_mask,
                        );
                        next_ub = join_ub(next_ub, ub, orig_mask);
                        if next_ub.is_none() {
                            break;
                        }
                    }
                }

                if next_ub != bounds[vid] {
                    bounds[vid] = next_ub;
                    last_changed.push(vid);
                }
            }

            if last_changed.is_empty() {
                break;
            }
            if iter + 1 == max_iters {
                // Did not stabilize (e.g. unguarded x' = x + 1); widen still-growing vars to Top.
                for &vid in &last_changed {
                    bounds[vid] = None;
                }
                widened_any = true;
            }
        }
    }

    for v in &sys.vars {
        if is_uint[v.id] {
            if let Some(max_val) = bounds[v.id] {
                let tight = (64 - max_val.leading_zeros()).max(1);
                widths[v.id] = tight.min(widths[v.id]);
            }
        }
    }

    // Symmetry soundness: all variables in the same symmetry family must share one packed width.
    if sys.symmetry.is_active() {
        for fam in &sys.symmetry.families {
            let fam_max = fam.var_ids.iter().map(|&id| widths[id]).max().unwrap_or(1);
            for &id in &fam.var_ids {
                widths[id] = fam_max;
            }
        }
    }

    widths
}

fn join_ub(a: Option<u64>, b: Option<u64>, orig_mask: u64) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => {
            let m = x.max(y);
            if m <= orig_mask {
                Some(m)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_guard_bounds(conjuncts: &[FlatExpr], g_bounds: &mut [(u64, Option<u64>)]) {
    for c in conjuncts {
        if let FlatExpr::Binary { op, lhs, rhs, .. } = c {
            let (var_id, val, swapped) = match (lhs.as_ref(), rhs.as_ref()) {
                (FlatExpr::Var(id), FlatExpr::BitVecConst { value, .. }) => (*id, *value, false),
                (FlatExpr::BitVecConst { value, .. }, FlatExpr::Var(id)) => (*id, *value, true),
                _ => continue,
            };
            if var_id >= g_bounds.len() {
                continue;
            }
            let (lo, hi) = &mut g_bounds[var_id];
            match (op, swapped) {
                (FlatBinOp::Eq, _) => {
                    *lo = (*lo).max(val);
                    *hi = Some(hi.map_or(val, |cur| cur.min(val)));
                }
                (FlatBinOp::Neq, _) if val == 0 => {
                    *lo = (*lo).max(1);
                }
                (FlatBinOp::Ult, false) | (FlatBinOp::Ugt, true) => {
                    if val > 0 {
                        let u = val - 1;
                        *hi = Some(hi.map_or(u, |cur| cur.min(u)));
                    }
                }
                (FlatBinOp::Ulte, false) | (FlatBinOp::Ugte, true) => {
                    *hi = Some(hi.map_or(val, |cur| cur.min(val)));
                }
                (FlatBinOp::Ugt, false) | (FlatBinOp::Ult, true) => {
                    if val < u64::MAX {
                        *lo = (*lo).max(val + 1);
                    }
                }
                (FlatBinOp::Ugte, false) | (FlatBinOp::Ulte, true) => {
                    *lo = (*lo).max(val);
                }
                _ => {}
            }
        }
    }
}

fn eval_expr_upper_bound(
    expr: &FlatExpr,
    bounds: &[Option<u64>],
    guard_bounds: Option<&[(u64, Option<u64>)]>,
    orig_mask: u64,
) -> Option<u64> {
    match expr {
        FlatExpr::BoolConst(b) => Some(u64::from(*b)),
        FlatExpr::BitVecConst { value, .. } => Some(*value),
        FlatExpr::Var(id) => {
            let b = bounds.get(*id).copied().flatten();
            let g_hi = guard_bounds.and_then(|gb| gb.get(*id).and_then(|&(_, hi)| hi));
            match (b, g_hi) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) => Some(x),
                (None, Some(y)) => Some(y),
                (None, None) => None,
            }
        }
        FlatExpr::Ite {
            cond,
            then_br,
            else_br,
            ..
        } => {
            // Refine guard bounds inside then_br with cond conjuncts (e.g. IF x < 10 THEN x + 1 ELSE 0).
            let mut then_gb;
            let then_gb_ref = if let Some(base) = guard_bounds {
                let mut cond_conj = Vec::new();
                flatten_flat_and(cond, &mut cond_conj);
                then_gb = base.to_vec();
                extract_guard_bounds(&cond_conj, &mut then_gb);
                Some(then_gb.as_slice())
            } else {
                let mut cond_conj = Vec::new();
                flatten_flat_and(cond, &mut cond_conj);
                then_gb = vec![(0u64, None); bounds.len()];
                extract_guard_bounds(&cond_conj, &mut then_gb);
                Some(then_gb.as_slice())
            };
            let t_ub = eval_expr_upper_bound(then_br, bounds, then_gb_ref, orig_mask)?;
            let e_ub = eval_expr_upper_bound(else_br, bounds, guard_bounds, orig_mask)?;
            Some(t_ub.max(e_ub))
        }
        FlatExpr::Binary { op, lhs, rhs, .. } => match op {
            FlatBinOp::Smod(_) => match rhs.as_ref() {
                FlatExpr::BitVecConst { value: k, .. } if *k > 0 && *k <= orig_mask => Some(*k - 1),
                _ => None,
            },
            FlatBinOp::Add => {
                // Fast-jump guard-bounded increments (e.g. `x < 139 /\ x' = x + 1`) directly
                // to `guard_hi + c` in 1 iteration instead of climbing 1-by-1 past `max_iters`.
                let fast_guard_add = match (lhs.as_ref(), rhs.as_ref()) {
                    (FlatExpr::Var(id), FlatExpr::BitVecConst { value: c, .. })
                    | (FlatExpr::BitVecConst { value: c, .. }, FlatExpr::Var(id)) => guard_bounds
                        .and_then(|gb| gb.get(*id).and_then(|&(_, hi)| hi))
                        .and_then(|hi| hi.checked_add(*c))
                        .filter(|&sum| sum <= orig_mask),
                    _ => None,
                };
                if let Some(sum) = fast_guard_add {
                    Some(sum)
                } else {
                    let a = eval_expr_upper_bound(lhs, bounds, guard_bounds, orig_mask)?;
                    let b = eval_expr_upper_bound(rhs, bounds, guard_bounds, orig_mask)?;
                    let sum = a.checked_add(b)?;
                    if sum <= orig_mask {
                        Some(sum)
                    } else {
                        None
                    }
                }
            }
            FlatBinOp::Sub => match (lhs.as_ref(), rhs.as_ref()) {
                (FlatExpr::Var(id), FlatExpr::BitVecConst { value: c, .. }) => {
                    let lo = guard_bounds
                        .and_then(|gb| gb.get(*id).map(|&(l, _)| l))
                        .unwrap_or(0);
                    if lo >= *c {
                        let a = eval_expr_upper_bound(lhs, bounds, guard_bounds, orig_mask)?;
                        Some(a.saturating_sub(*c))
                    } else {
                        None
                    }
                }
                (FlatExpr::BitVecConst { value: k, .. }, rhs_e) => {
                    let r_ub = eval_expr_upper_bound(rhs_e, bounds, guard_bounds, orig_mask)?;
                    if r_ub <= *k && *k <= orig_mask {
                        Some(*k)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            FlatBinOp::BitAnd => match (lhs.as_ref(), rhs.as_ref()) {
                (_, FlatExpr::BitVecConst { value: m, .. })
                | (FlatExpr::BitVecConst { value: m, .. }, _) => Some(*m),
                _ => None,
            },
            FlatBinOp::BitOr => {
                let a = eval_expr_upper_bound(lhs, bounds, guard_bounds, orig_mask)?;
                let b = eval_expr_upper_bound(rhs, bounds, guard_bounds, orig_mask)?;
                let m = a | b;
                let bits = (64 - m.leading_zeros()).max(1);
                let ub = width_mask(bits);
                if ub <= orig_mask {
                    Some(ub)
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn pack_var_slots(widths: &[u32]) -> (Vec<VarSlot>, usize, u32) {
    let n = widths.len();
    if n == 0 {
        return (Vec::new(), 1, 0);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| widths[b].cmp(&widths[a]).then_with(|| a.cmp(&b)));

    let mut slots = vec![
        VarSlot {
            word_idx: 0,
            shift: 0,
            width: 1,
            mask: 1,
            clear_mask: !1u64,
        };
        n
    ];
    let mut word_used: Vec<u32> = Vec::new();
    let mut total_packed_bits: u32 = 0;

    for &var_id in &order {
        let width = widths[var_id].clamp(1, 64);
        total_packed_bits += width;
        let mut chosen_word = None;
        for (wi, used) in word_used.iter_mut().enumerate() {
            if *used + width <= 64 {
                chosen_word = Some((wi, *used));
                *used += width;
                break;
            }
        }
        let (word_idx, shift) = match chosen_word {
            Some(pos) => pos,
            None => {
                let wi = word_used.len();
                word_used.push(width);
                (wi, 0)
            }
        };
        let mask = width_mask(width);
        let clear_mask = !(mask.wrapping_shl(shift));
        slots[var_id] = VarSlot {
            word_idx: word_idx as u16,
            shift: shift as u8,
            width: width as u8,
            mask,
            clear_mask,
        };
    }

    (slots, word_used.len().max(1), total_packed_bits)
}

fn build_action_dispatch(slots: &[VarSlot], actions: &[CompiledAction]) -> ActionDispatch {
    let live_actions: Vec<usize> = actions
        .iter()
        .enumerate()
        .filter_map(|(idx, act)| (!act.always_false).then_some(idx))
        .collect();

    if live_actions.len() < 8 {
        return ActionDispatch {
            bucket_var: None,
            buckets: Vec::new(),
            groups: Vec::new(),
            ungrouped: live_actions,
        };
    }

    // Step 1: Pick the highest-leverage scalar bucket variable (e.g. `tpos` in EWD840 or
    // `phase` in protocol specs) whenever it partitions >= 4 actions across >= 3 distinct values
    // (or covers >= 25% of actions across >= 2 values).
    let mut best_var: Option<(usize, usize)> = None;
    for (v_id, slot) in slots.iter().enumerate() {
        if slot.width > 6 {
            continue;
        }
        let num_buckets = 1usize << slot.width;
        let mut val_seen = vec![false; num_buckets];
        let mut constrained = 0usize;
        for &a_idx in &live_actions {
            if let Some(&(_, val)) = actions[a_idx]
                .fast_eq
                .iter()
                .find(|&&(id, _)| id as usize == v_id)
            {
                if (val as usize) < num_buckets {
                    constrained += 1;
                    val_seen[val as usize] = true;
                }
            }
        }
        let distinct = val_seen.into_iter().filter(|&b| b).count();
        let qualifies = (constrained >= 4 && distinct >= 3)
            || (constrained * 4 >= live_actions.len() && distinct >= 2);
        if qualifies {
            // Score by expected skipped actions per state: constrained * (distinct - 1) / distinct
            let score = constrained * (distinct - 1) * 64 / distinct;
            if best_var.is_none_or(|(_, s)| score > s) {
                best_var = Some((v_id, score));
            }
        }
    }

    let mut bucket_var: Option<u16> = None;
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut remaining: Vec<usize> = Vec::new();

    if let Some((var_id, _)) = best_var {
        let num_buckets = 1usize << slots[var_id].width;
        buckets = vec![Vec::new(); num_buckets];
        bucket_var = Some(var_id as u16);
        for &a_idx in &live_actions {
            if let Some(&(_, val)) = actions[a_idx]
                .fast_eq
                .iter()
                .find(|&&(id, _)| id as usize == var_id)
            {
                if (val as usize) < num_buckets {
                    buckets[val as usize].push(a_idx);
                    continue;
                }
            }
            remaining.push(a_idx);
        }
    } else {
        remaining = live_actions;
    }

    // Step 2: Greedily partition remaining actions into shared bitmask GuardGroups (count >= 2).
    // Actions whose entire guard is just the group predicate go into `always_enabled` so they
    // execute with zero per-action guard checks once the group predicate passes!
    let mut groups: Vec<GuardGroup> = Vec::new();
    loop {
        let mut counts: HashMap<(u16, u64, u64), usize> = HashMap::new();
        for &a_idx in &remaining {
            for &g in &actions[a_idx].atomic_bit_guards {
                *counts.entry(g).or_insert(0) += 1;
            }
        }
        let best = counts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .max_by_key(|&((wi, m, e), c)| (c, std::cmp::Reverse((wi, m, e))));
        let Some(((word_idx, mask, expected), _)) = best else {
            break;
        };

        let mut always_enabled = Vec::new();
        let mut checked = Vec::new();
        let mut next_remaining = Vec::with_capacity(remaining.len());

        for a_idx in remaining {
            let act = &actions[a_idx];
            let matches_group = act.atomic_bit_guards.contains(&(word_idx, mask, expected));
            if matches_group {
                let no_extra = if word_idx == 0 {
                    act.w0_guard_mask == mask
                        && act.w0_guard_expected == expected
                        && act.extra_word_eq.is_empty()
                } else {
                    act.w0_guard_mask == 0
                        && act.extra_word_eq.len() == 1
                        && act.extra_word_eq[0] == (word_idx, mask, expected)
                };
                if no_extra && act.fast_neq.is_empty() && act.guard_prog.is_empty() {
                    always_enabled.push(a_idx);
                } else {
                    checked.push(a_idx);
                }
            } else {
                next_remaining.push(a_idx);
            }
        }

        groups.push(GuardGroup {
            word_idx,
            mask,
            expected,
            always_enabled,
            checked,
        });
        remaining = next_remaining;
    }

    ActionDispatch {
        bucket_var,
        buckets,
        groups,
        ungrouped: remaining,
    }
}

fn match_const_expr(expr: &FlatExpr) -> Option<u64> {
    match expr {
        FlatExpr::BoolConst(b) => Some(u64::from(*b)),
        FlatExpr::BitVecConst { value, .. } => Some(*value),
        _ => None,
    }
}

fn match_self_bitset_update(var_id: usize, expr: &FlatExpr, slot: VarSlot) -> Option<(u64, u64)> {
    match expr {
        FlatExpr::Binary {
            op: FlatBinOp::BitOr,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (FlatExpr::Var(id), FlatExpr::BitVecConst { value: m, .. })
            | (FlatExpr::BitVecConst { value: m, .. }, FlatExpr::Var(id))
                if *id == var_id =>
            {
                let sb = (*m & slot.mask) << slot.shift;
                Some((u64::MAX, sb))
            }
            _ => None,
        },
        FlatExpr::Binary {
            op: FlatBinOp::BitAnd,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (FlatExpr::Var(id), FlatExpr::BitVecConst { value: m, .. })
            | (FlatExpr::BitVecConst { value: m, .. }, FlatExpr::Var(id))
                if *id == var_id =>
            {
                let clr = ((!*m) & slot.mask) << slot.shift;
                Some((!clr, 0))
            }
            (FlatExpr::Var(id), FlatExpr::BitNot { expr: inner, .. })
            | (FlatExpr::BitNot { expr: inner, .. }, FlatExpr::Var(id))
                if *id == var_id =>
            {
                if let FlatExpr::BitVecConst { value: m, .. } = inner.as_ref() {
                    let clr = (*m & slot.mask) << slot.shift;
                    Some((!clr, 0))
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Matches BitSet membership/absence guards like `(Var(id) & bit) != 0` (when `bit` is a single bit)
/// or `(Var(id) & mask) == exp`, returning `(var_id, var_mask, var_expected)`.
fn match_fast_bit_guard(expr: &FlatExpr) -> Option<(usize, u64, u64)> {
    fn extract_var_bitand_const(e: &FlatExpr) -> Option<(usize, u64)> {
        match e {
            FlatExpr::Binary {
                op: FlatBinOp::BitAnd,
                lhs,
                rhs,
                ..
            } => match (lhs.as_ref(), rhs.as_ref()) {
                (FlatExpr::Var(id), FlatExpr::BitVecConst { value: m, .. })
                | (FlatExpr::BitVecConst { value: m, .. }, FlatExpr::Var(id)) => Some((*id, *m)),
                _ => None,
            },
            _ => None,
        }
    }

    match expr {
        FlatExpr::Binary {
            op: FlatBinOp::Neq,
            lhs,
            rhs,
            ..
        } => {
            let (id, bit) = match (lhs.as_ref(), rhs.as_ref()) {
                (and_e, FlatExpr::BitVecConst { value: 0, .. })
                | (FlatExpr::BitVecConst { value: 0, .. }, and_e) => {
                    extract_var_bitand_const(and_e)?
                }
                _ => return None,
            };
            if bit.is_power_of_two() {
                Some((id, bit, bit))
            } else {
                None
            }
        }
        FlatExpr::Binary {
            op: FlatBinOp::Eq,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (and_e, FlatExpr::BitVecConst { value: exp, .. })
            | (FlatExpr::BitVecConst { value: exp, .. }, and_e) => {
                let (id, m) = extract_var_bitand_const(and_e)?;
                Some((id, m, *exp))
            }
            _ => None,
        },
        FlatExpr::Not(inner) => {
            // `~((Var(id) & mask) != 0)` => `(Var(id) & mask) == 0`
            if let FlatExpr::Binary {
                op: FlatBinOp::Neq,
                lhs,
                rhs,
                ..
            } = inner.as_ref()
            {
                let (id, m) = match (lhs.as_ref(), rhs.as_ref()) {
                    (and_e, FlatExpr::BitVecConst { value: 0, .. })
                    | (FlatExpr::BitVecConst { value: 0, .. }, and_e) => {
                        extract_var_bitand_const(and_e)?
                    }
                    _ => return None,
                };
                Some((id, m, 0))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_fast_eq(expr: &FlatExpr) -> Option<(usize, u64)> {
    match expr {
        FlatExpr::Var(id) => Some((*id, 1)),
        FlatExpr::Not(inner) => match inner.as_ref() {
            FlatExpr::Var(id) => Some((*id, 0)),
            _ => None,
        },
        FlatExpr::Binary {
            op: FlatBinOp::Eq,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (FlatExpr::Var(id), FlatExpr::BitVecConst { value, .. })
            | (FlatExpr::BitVecConst { value, .. }, FlatExpr::Var(id)) => Some((*id, *value)),
            (FlatExpr::Var(id), FlatExpr::BoolConst(b))
            | (FlatExpr::BoolConst(b), FlatExpr::Var(id)) => Some((*id, u64::from(*b))),
            _ => None,
        },
        _ => None,
    }
}

fn match_fast_neq(expr: &FlatExpr) -> Option<(usize, u64)> {
    match expr {
        FlatExpr::Binary {
            op: FlatBinOp::Neq,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (FlatExpr::Var(id), FlatExpr::BitVecConst { value, .. })
            | (FlatExpr::BitVecConst { value, .. }, FlatExpr::Var(id)) => Some((*id, *value)),
            (FlatExpr::Var(id), FlatExpr::BoolConst(b))
            | (FlatExpr::BoolConst(b), FlatExpr::Var(id)) => Some((*id, u64::from(*b))),
            _ => None,
        },
        _ => None,
    }
}

fn compile_fast_update(expr: &FlatExpr, code: &mut Vec<Inst>) -> FastUpdate {
    match expr {
        FlatExpr::BoolConst(b) => FastUpdate::Const(u64::from(*b)),
        FlatExpr::BitVecConst { value, .. } => FastUpdate::Const(*value),
        FlatExpr::Var(id) => FastUpdate::CopyVar(*id as u16),
        FlatExpr::Binary {
            op: FlatBinOp::Add,
            lhs,
            rhs,
            width,
        } => {
            let mask = width_mask(*width);
            match (lhs.as_ref(), rhs.as_ref()) {
                (FlatExpr::Var(id), FlatExpr::BitVecConst { value, .. })
                | (FlatExpr::BitVecConst { value, .. }, FlatExpr::Var(id)) => {
                    FastUpdate::AddConst {
                        var: *id as u16,
                        delta: *value,
                        mask,
                    }
                }
                _ => FastUpdate::Prog(compile_expr_to_slice(expr, code)),
            }
        }
        FlatExpr::Binary {
            op: FlatBinOp::Sub,
            lhs,
            rhs,
            width,
        } => {
            let mask = width_mask(*width);
            if let (FlatExpr::Var(id), FlatExpr::BitVecConst { value, .. }) =
                (lhs.as_ref(), rhs.as_ref())
            {
                FastUpdate::SubConst {
                    var: *id as u16,
                    delta: *value,
                    mask,
                }
            } else {
                FastUpdate::Prog(compile_expr_to_slice(expr, code))
            }
        }
        _ => FastUpdate::Prog(compile_expr_to_slice(expr, code)),
    }
}

#[inline(always)]
fn euclid_mod_bits(a: u64, b: u64, w: u8, mask: u64) -> u64 {
    if b == 0 {
        return 0;
    }
    let ai = sign_extend(a, w) as i128;
    let bi = b as i128;
    (ai.rem_euclid(bi) as u64) & mask
}

#[inline(always)]
fn sign_extend(v: u64, w: u8) -> i64 {
    if w == 0 || w >= 64 {
        v as i64
    } else {
        let shift = 64 - w;
        ((v << shift) as i64) >> shift
    }
}

#[inline]
fn width_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn compile_expr_to_slice(expr: &FlatExpr, code: &mut Vec<Inst>) -> ProgSlice {
    let start = code.len();
    compile_expr_rel(expr, code, start);
    ProgSlice {
        start: start as u32,
        len: (code.len() - start) as u32,
    }
}

fn compile_expr_rel(expr: &FlatExpr, code: &mut Vec<Inst>, base: usize) {
    match expr {
        FlatExpr::BoolConst(b) => code.push(Inst::Const(u64::from(*b))),
        FlatExpr::BitVecConst { value, .. } => code.push(Inst::Const(*value)),
        FlatExpr::Var(id) => code.push(Inst::Var(*id as u16)),
        FlatExpr::NextVar(id) => code.push(Inst::NextVar(*id as u16)),
        FlatExpr::Input(id) => code.push(Inst::Input(*id as u16)),
        FlatExpr::Not(e) => {
            compile_expr_rel(e, code, base);
            code.push(Inst::Not);
        }
        FlatExpr::BitNot { expr, width } => {
            compile_expr_rel(expr, code, base);
            code.push(Inst::BitNot(width_mask(*width)));
        }
        FlatExpr::Binary {
            op,
            lhs,
            rhs,
            width,
        } => match op {
            FlatBinOp::And => {
                compile_expr_rel(lhs, code, base);
                let jmp_pos = code.len();
                code.push(Inst::JumpIfFalseKeep(0));
                compile_expr_rel(rhs, code, base);
                code.push(Inst::ToBool);
                let end = (code.len() - base) as u32;
                code[jmp_pos] = Inst::JumpIfFalseKeep(end);
            }
            FlatBinOp::Or => {
                compile_expr_rel(lhs, code, base);
                let jmp_pos = code.len();
                code.push(Inst::JumpIfTrueOne(0));
                compile_expr_rel(rhs, code, base);
                code.push(Inst::ToBool);
                let end = (code.len() - base) as u32;
                code[jmp_pos] = Inst::JumpIfTrueOne(end);
            }
            FlatBinOp::Implies => {
                compile_expr_rel(lhs, code, base);
                let jmp_pos = code.len();
                code.push(Inst::JumpIfFalseOne(0));
                compile_expr_rel(rhs, code, base);
                code.push(Inst::ToBool);
                let end = (code.len() - base) as u32;
                code[jmp_pos] = Inst::JumpIfFalseOne(end);
            }
            other => {
                compile_expr_rel(lhs, code, base);
                compile_expr_rel(rhs, code, base);
                let mask = width_mask(*width);
                let inst = match other {
                    FlatBinOp::BitAnd => Inst::BitAnd(mask),
                    FlatBinOp::BitOr => Inst::BitOr(mask),
                    FlatBinOp::Eq => Inst::Eq,
                    FlatBinOp::Neq => Inst::Neq,
                    FlatBinOp::Ult => Inst::Ult,
                    FlatBinOp::Ulte => Inst::Ulte,
                    FlatBinOp::Ugt => Inst::Ugt,
                    FlatBinOp::Ugte => Inst::Ugte,
                    FlatBinOp::Slt(w) => Inst::Slt(*w as u8),
                    FlatBinOp::Slte(w) => Inst::Slte(*w as u8),
                    FlatBinOp::Sgt(w) => Inst::Sgt(*w as u8),
                    FlatBinOp::Sgte(w) => Inst::Sgte(*w as u8),
                    FlatBinOp::Add => Inst::Add(mask),
                    FlatBinOp::Sub => Inst::Sub(mask),
                    FlatBinOp::Mul => Inst::Mul(mask),
                    FlatBinOp::Udiv => Inst::Udiv(mask),
                    FlatBinOp::Smod(w) => Inst::Smod((*w).min(64) as u8, mask),
                    FlatBinOp::Shl => Inst::Shl(mask),
                    FlatBinOp::And | FlatBinOp::Or | FlatBinOp::Implies => unreachable!(),
                };
                code.push(inst);
            }
        },
        FlatExpr::Ite {
            cond,
            then_br,
            else_br,
            ..
        } => {
            compile_expr_rel(cond, code, base);
            let jf_pos = code.len();
            code.push(Inst::JumpIfFalsePop(0));
            compile_expr_rel(then_br, code, base);
            let jmp_pos = code.len();
            code.push(Inst::Jump(0));
            let else_lbl = (code.len() - base) as u32;
            code[jf_pos] = Inst::JumpIfFalsePop(else_lbl);
            compile_expr_rel(else_br, code, base);
            let end_lbl = (code.len() - base) as u32;
            code[jmp_pos] = Inst::Jump(end_lbl);
        }
    }
}

fn eval_temp_prog(
    all_code: &[Inst],
    prog: ProgSlice,
    slots: &[VarSlot],
    state: &[u64],
    inputs: &[u64],
) -> u64 {
    let mut stack = [0u64; 64];
    let mut sp: usize = 0;
    let code = &all_code[prog.start as usize..(prog.start + prog.len) as usize];
    let mut pc: usize = 0;
    while pc < code.len() {
        match code[pc] {
            Inst::Const(v) => {
                stack[sp] = v;
                sp += 1;
            }
            Inst::Var(id) => {
                let slot = slots[id as usize];
                stack[sp] = (state[slot.word_idx as usize] >> slot.shift) & slot.mask;
                sp += 1;
            }
            Inst::NextVar(_) => panic!("NextVar in Init expression"),
            Inst::Input(id) => {
                stack[sp] = inputs[id as usize];
                sp += 1;
            }
            Inst::Not => stack[sp - 1] = u64::from(stack[sp - 1] == 0),
            Inst::BitNot(mask) => stack[sp - 1] = (!stack[sp - 1]) & mask,
            Inst::ToBool => stack[sp - 1] = u64::from(stack[sp - 1] != 0),
            Inst::Jump(t) => {
                pc = t as usize;
                continue;
            }
            Inst::JumpIfFalseKeep(t) => {
                if stack[sp - 1] == 0 {
                    pc = t as usize;
                    continue;
                }
                sp -= 1;
            }
            Inst::JumpIfTrueOne(t) => {
                if stack[sp - 1] != 0 {
                    stack[sp - 1] = 1;
                    pc = t as usize;
                    continue;
                }
                sp -= 1;
            }
            Inst::JumpIfFalseOne(t) => {
                if stack[sp - 1] == 0 {
                    stack[sp - 1] = 1;
                    pc = t as usize;
                    continue;
                }
                sp -= 1;
            }
            Inst::JumpIfFalsePop(t) => {
                sp -= 1;
                if stack[sp] == 0 {
                    pc = t as usize;
                    continue;
                }
            }
            Inst::BitAnd(m) => {
                sp -= 1;
                stack[sp - 1] = (stack[sp - 1] & stack[sp]) & m;
            }
            Inst::BitOr(m) => {
                sp -= 1;
                stack[sp - 1] = (stack[sp - 1] | stack[sp]) & m;
            }
            Inst::Eq => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] == stack[sp]);
            }
            Inst::Neq => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] != stack[sp]);
            }
            Inst::Ult => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] < stack[sp]);
            }
            Inst::Ulte => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] <= stack[sp]);
            }
            Inst::Ugt => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] > stack[sp]);
            }
            Inst::Ugte => {
                sp -= 1;
                stack[sp - 1] = u64::from(stack[sp - 1] >= stack[sp]);
            }
            Inst::Slt(w) => {
                sp -= 1;
                stack[sp - 1] =
                    u64::from(sign_extend(stack[sp - 1], w) < sign_extend(stack[sp], w));
            }
            Inst::Slte(w) => {
                sp -= 1;
                stack[sp - 1] =
                    u64::from(sign_extend(stack[sp - 1], w) <= sign_extend(stack[sp], w));
            }
            Inst::Sgt(w) => {
                sp -= 1;
                stack[sp - 1] =
                    u64::from(sign_extend(stack[sp - 1], w) > sign_extend(stack[sp], w));
            }
            Inst::Sgte(w) => {
                sp -= 1;
                stack[sp - 1] =
                    u64::from(sign_extend(stack[sp - 1], w) >= sign_extend(stack[sp], w));
            }
            Inst::Add(m) => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].wrapping_add(stack[sp]) & m;
            }
            Inst::Sub(m) => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].wrapping_sub(stack[sp]) & m;
            }
            Inst::Mul(m) => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].wrapping_mul(stack[sp]) & m;
            }
            Inst::Udiv(m) => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].checked_div(stack[sp]).unwrap_or(0) & m;
            }
            Inst::Smod(w, m) => {
                sp -= 1;
                stack[sp - 1] = euclid_mod_bits(stack[sp - 1], stack[sp], w, m);
            }
            Inst::Shl(m) => {
                sp -= 1;
                let sh = stack[sp];
                stack[sp - 1] = if sh < 64 {
                    (stack[sp - 1] << sh) & m
                } else {
                    0
                };
            }
        }
        pc += 1;
    }
    stack[0]
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn flatten_flat_and(expr: &FlatExpr, out: &mut Vec<FlatExpr>) {
    match expr {
        FlatExpr::Binary {
            op: FlatBinOp::And,
            lhs,
            rhs,
            ..
        } => {
            flatten_flat_and(lhs, out);
            flatten_flat_and(rhs, out);
        }
        other => out.push(other.clone()),
    }
}
