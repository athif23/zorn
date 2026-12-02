use std::collections::{BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::ir::{FlatAction, FlatBinOp, FlatExpr, FlatSystem, ScalarType};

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
    Add(u64),
    Sub(u64),
    Mul(u64),
    Udiv(u64),
    Urem(u64),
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
    fast_eq: Vec<(u16, u64)>,
    fast_neq: Vec<(u16, u64)>,
    guard_prog: ProgSlice,
    updates: Vec<(u16, FastUpdate)>,
}

#[derive(Debug, Clone)]
struct CompiledLiveness {
    name: String,
    obligations: Vec<(ProgSlice, ProgSlice)>,
}

#[derive(Debug, Clone)]
struct DispatchTable {
    var_id: u16,
    buckets: Vec<Vec<usize>>,
    fallback: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct NativeOptions {
    pub enable_por: bool,
    pub force_por: bool,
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

pub struct NativeEngine<'a> {
    sys: &'a FlatSystem,
    slots: Vec<VarSlot>,
    num_words: usize,
    code: Vec<Inst>,
    actions: Vec<CompiledAction>,
    all_actions: Vec<usize>,
    dispatch: Option<DispatchTable>,
    inv_prog: ProgSlice,
    action_prop_progs: Vec<(String, ProgSlice)>,
    wf_groups: Vec<Vec<CompiledAction>>,
    sf_groups: Vec<Vec<CompiledAction>>,
    liveness: Vec<CompiledLiveness>,
    conflicts: Vec<Vec<usize>>,
    guard_nes: Vec<Vec<(ProgSlice, Vec<usize>)>>,
    invisible: Vec<bool>,
    indep_ratio: f64,
}

impl<'a> NativeEngine<'a> {
    pub fn new(sys: &'a FlatSystem) -> Self {
        let mut slots = Vec::with_capacity(sys.vars.len());
        let mut word_idx: usize = 0;
        let mut bit_in_word: u32 = 0;
        for v in &sys.vars {
            let width = v.ty.bit_width().max(1);
            if bit_in_word + width > 64 {
                word_idx += 1;
                bit_in_word = 0;
            }
            let mask = if width >= 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let clear_mask = !(mask.wrapping_shl(bit_in_word));
            slots.push(VarSlot {
                word_idx: word_idx as u16,
                shift: bit_in_word as u8,
                width: width as u8,
                mask,
                clear_mask,
            });
            bit_in_word += width;
            if bit_in_word >= 64 {
                word_idx += 1;
                bit_in_word = 0;
            }
        }
        let num_words = if sys.vars.is_empty() {
            1
        } else if bit_in_word == 0 {
            word_idx
        } else {
            word_idx + 1
        };

        let mut code = Vec::new();
        let inv_prog = compile_expr_to_slice(&sys.invariant, &mut code);
        let mut action_prop_progs = Vec::with_capacity(sys.action_properties.len());
        for (name, prop) in &sys.action_properties {
            let prog = compile_expr_to_slice(prop, &mut code);
            action_prop_progs.push((name.clone(), prog));
        }

        let compiled_actions: Vec<CompiledAction> = sys
            .actions
            .iter()
            .map(|act| compile_action(act, &mut code))
            .collect();

        let wf_groups: Vec<Vec<CompiledAction>> = sys
            .weak_fairness
            .iter()
            .map(|g| {
                g.actions
                    .iter()
                    .map(|act| compile_action(act, &mut code))
                    .collect()
            })
            .collect();

        let sf_groups: Vec<Vec<CompiledAction>> = sys
            .strong_fairness
            .iter()
            .map(|g| {
                g.actions
                    .iter()
                    .map(|act| compile_action(act, &mut code))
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

        let dispatch = build_dispatch_table(sys, &slots, &compiled_actions);
        let all_actions: Vec<usize> = (0..sys.actions.len()).collect();

        let mut inv_vars = BTreeSet::new();
        sys.invariant.collect_reads(&mut inv_vars);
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
            code,
            actions: compiled_actions,
            all_actions,
            dispatch,
            inv_prog,
            action_prop_progs,
            wf_groups,
            sf_groups,
            liveness,
            conflicts,
            guard_nes,
            invisible,
            indep_ratio,
        }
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
                Inst::Urem(mask) => {
                    sp -= 1;
                    stack[sp - 1] = stack[sp - 1].checked_rem(stack[sp]).unwrap_or(0) & mask;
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
        for &(var_id, expected) in &act.fast_eq {
            if self.get_var_slice(state, var_id as usize) != expected {
                return false;
            }
        }
        for &(var_id, forbidden) in &act.fast_neq {
            if self.get_var_slice(state, var_id as usize) == forbidden {
                return false;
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
        next
    }

    #[inline]
    fn apply_action_into<S: StateWords>(&self, state: &S, act_idx: usize, inputs: &[u64]) -> S {
        self.apply_compiled_action(state, &self.actions[act_idx], inputs)
    }

    #[inline]
    fn check_transition_properties(
        &self,
        curr: &[u64],
        next: &[u64],
        inputs: &[u64],
    ) -> Option<String> {
        if self.eval_prog(self.inv_prog, next, None, inputs) == 0 {
            return Some("INVARIANT".to_string());
        }
        if !self.action_prop_progs.is_empty() && curr != next {
            for (name, prog) in &self.action_prop_progs {
                if self.eval_prog(*prog, curr, Some(next), inputs) == 0 {
                    return Some(name.clone());
                }
            }
        }
        None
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

    #[inline]
    fn candidate_actions(&self, state: &[u64]) -> (&[usize], &[usize]) {
        if let Some(ref d) = self.dispatch {
            let val = self.get_var_slice(state, d.var_id as usize) as usize;
            let bucket = d.buckets.get(val).map(|v| v.as_slice()).unwrap_or(&[]);
            (bucket, d.fallback.as_slice())
        } else {
            (self.all_actions.as_slice(), &[])
        }
    }

    fn should_use_por(&self, opts: &NativeOptions, want_liveness: bool) -> bool {
        if !opts.enable_por || want_liveness || opts.low_mem {
            return false;
        }
        if opts.force_por {
            return true;
        }
        if self.sys.actions.len() > 64 && self.indep_ratio < 0.50 {
            return false;
        }
        true
    }

    pub fn check(&self, opts: &NativeOptions) -> NativeOutcome {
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
        if opts.low_mem {
            return self.run_bfs_low_mem::<S>(opts);
        }
        let use_por = self.should_use_por(opts, want_liveness);
        if want_liveness {
            self.run_bfs_with_liveness::<S>(opts)
        } else if !use_por && opts.workers > 1 {
            self.run_bfs_parallel::<S>(opts)
        } else {
            self.run_bfs_single::<S>(opts, use_por)
        }
    }

    // ==================== LOW-RAM 128-BIT FINGERPRINT PARALLEL BFS ====================

    fn run_bfs_low_mem<S: StateWords>(&self, opts: &NativeOptions) -> NativeOutcome {
        const NUM_SHARDS: usize = 64;
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = "low-mem-bfs";

        let shards: Vec<Mutex<FxHashSet<(u64, u64)>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FxHashSet::with_hasher(FxBuildHasher::default())))
            .collect();
        let mut curr_level: Vec<S> = Vec::with_capacity(inits.len());
        for init in inits {
            if self.eval_prog(self.inv_prog, init.as_slice(), None, &empty_inputs) == 0 {
                return NativeOutcome::Unsafe {
                    violated_property: "INVARIANT".to_string(),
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
            let fp = fp128_words(init.as_slice());
            let s_idx = (fp.0 as usize) & (NUM_SHARDS - 1);
            if shards[s_idx].lock().unwrap().insert(fp) {
                curr_level.push(init);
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
                        let mut shard_batches: [Vec<((u64, u64), S)>; NUM_SHARDS] =
                            std::array::from_fn(|_| Vec::new());

                        for (offset, curr) in slice.iter().enumerate() {
                            if stop_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let curr_slice = curr.as_slice();
                            let (cand_a, cand_b) = self.candidate_actions(curr_slice);
                            let mut had_enabled = false;

                            for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                                if !self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                                    continue;
                                }
                                had_enabled = true;
                                let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                local_trans += 1;

                                if let Some(violated) = self.check_transition_properties(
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
                                    break;
                                }

                                let fp = fp128_words(next.as_slice());
                                let shard_id = (fp.0 as usize) & (NUM_SHARDS - 1);
                                shard_batches[shard_id].push((fp, next));
                            }

                            if check_deadlock && !had_enabled && !stop_ref.load(Ordering::Relaxed) {
                                let mut guard = violation_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(("DEADLOCK".to_string(), curr.clone(), None));
                                }
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }

                            if (offset & 63) == 63 {
                                flush_low_mem_batches(
                                    &mut shard_batches,
                                    shards_ref,
                                    &mut local_next,
                                    total_states_ref,
                                    max_states,
                                    stop_ref,
                                );
                            }
                        }

                        if !stop_ref.load(Ordering::Relaxed) {
                            flush_low_mem_batches(
                                &mut shard_batches,
                                shards_ref,
                                &mut local_next,
                                total_states_ref,
                                max_states,
                                stop_ref,
                            );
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
                let trace = self.recover_shortest_trace(&curr, depth, last_step);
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

        // Sharded map: state -> dense u32 state ID
        let shards: Vec<Mutex<FxHashMap<S, u32>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FxHashMap::with_hasher(FxBuildHasher::default())))
            .collect();

        let mut all_states: Vec<S> = Vec::new();
        let mut parents: Vec<(u32, u16)> = Vec::new();
        let mut curr_ids: Vec<u32> = Vec::new();

        for init in inits {
            if self.eval_prog(self.inv_prog, init.as_slice(), None, &empty_inputs) == 0 {
                return NativeOutcome::Unsafe {
                    violated_property: "INVARIANT".to_string(),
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
            let mut map = shards[s_idx].lock().unwrap();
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

            // Phase 1 (Parallel): expand every state in `curr_ids`, checking safety + action props.
            // Returns per-state successor lists `(u_id, Vec<(act_idx, next_state)>)`.
            #[allow(clippy::type_complexity)]
            let expanded_chunks: Vec<Vec<(u32, Vec<(u16, S)>)>> = std::thread::scope(|scope| {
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
                        let mut out = Vec::with_capacity(id_slice.len());
                        for &u_id in id_slice {
                            if stop_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            let curr = &states_ref[u_id as usize];
                            let curr_slice = curr.as_slice();
                            let (cand_a, cand_b) = self.candidate_actions(curr_slice);
                            let mut succs = Vec::new();

                            for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                                if !self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                                    continue;
                                }
                                let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                if let Some(violated) = self.check_transition_properties(
                                    curr_slice,
                                    next.as_slice(),
                                    &empty_inputs,
                                ) {
                                    let mut guard = violation_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((violated, u_id, Some((a_idx, next))));
                                    }
                                    stop_ref.store(true, Ordering::Relaxed);
                                    break;
                                }
                                succs.push((a_idx as u16, next));
                            }
                            if check_deadlock
                                && succs.is_empty()
                                && !stop_ref.load(Ordering::Relaxed)
                            {
                                let mut guard = violation_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(("DEADLOCK".to_string(), u_id, None));
                                }
                                stop_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                            out.push((u_id, succs));
                        }
                        out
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
                );
            }

            // Phase 2: assign dense state IDs and append CSR edges cleanly in state-ID order.
            // Because `curr_ids` is strictly contiguous `[prev_len .. all_states.len())`,
            // `adj_offsets[u_id]` aligns 1-to-1 with `u_id`!
            let mut next_ids: Vec<u32> = Vec::new();
            for chunk in expanded_chunks {
                for (u_id, succs) in chunk {
                    debug_assert_eq!(adj_offsets.len(), u_id as usize);
                    adj_offsets.push(adj_targets.len() as u32);
                    for (act_id, next) in succs {
                        total_transitions += 1;
                        let s_idx = (hash_words(next.as_slice()) as usize) & (NUM_SHARDS - 1);
                        let mut map = shards[s_idx].lock().unwrap();
                        let v_id = if let Some(&existing) = map.get(&next) {
                            existing
                        } else {
                            if all_states.len() >= opts.max_states {
                                hit_limit = true;
                                break;
                            }
                            let new_id = all_states.len() as u32;
                            map.insert(next.clone(), new_id);
                            all_states.push(next);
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

        for lp in &self.liveness {
            for &(p_prog, q_prog) in &lp.obligations {
                // 1. Find all `~Q` states reachable from a `P /\ ~Q` state without passing through `Q`.
                let mut is_not_q = vec![false; n];
                let mut reach_bad = vec![false; n];
                let mut queue = VecDeque::new();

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

                let mut bad_nodes: Vec<u32> = Vec::new();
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
                    let st = &all_states[u as usize];
                    let any_fair_enabled = (0..self.wf_groups.len())
                        .any(|k| self.wf_enabled_at(k, st))
                        || (0..self.sf_groups.len()).any(|k| self.sf_enabled_at(k, st));
                    if !any_fair_enabled {
                        let trace = self.reconstruct_liveness_stutter(u, all_states, parents);
                        return Some((lp.name.clone(), trace));
                    }
                }

                // 3. Iterative Tarjan SCC on subgraph induced by `reach_bad`.
                let mut index_of = vec![u32::MAX; n];
                let mut lowlink = vec![0u32; n];
                let mut on_stack = vec![false; n];
                let mut tarjan_stack: Vec<u32> = Vec::new();
                let mut next_index: u32 = 0;

                // Iterative DFS call stack: (node, edge_cursor)
                let mut call_stack: Vec<(u32, usize)> = Vec::new();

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

        for &seed in enabled {
            if !self.invisible[seed] {
                continue;
            }
            let mut in_set = vec![false; n];
            let mut stack = vec![seed];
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

    fn run_bfs_single<S: StateWords>(&self, opts: &NativeOptions, use_por: bool) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs = Vec::new();
        let mode_label = if use_por { "bfs+por" } else { "bfs" };

        let mut visited: FxHashSet<S> = FxHashSet::with_hasher(FxBuildHasher::default());
        let mut states: Vec<S> = Vec::new();
        let mut parents: Vec<(u32, u16)> = Vec::new();
        let mut head: usize = 0;

        for init in inits {
            if self.eval_prog(self.inv_prog, init.as_slice(), None, &empty_inputs) == 0 {
                return NativeOutcome::Unsafe {
                    violated_property: "INVARIANT".to_string(),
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
            if visited.insert(init.clone()) {
                states.push(init);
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
            let (cand_a, cand_b) = self.candidate_actions(curr_slice);

            if use_por {
                enabled.clear();
                enabled_mask.fill(false);
                for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                    if self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                        enabled.push(a_idx);
                        enabled_mask[a_idx] = true;
                    }
                }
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
                        self.check_transition_properties(curr_slice, next.as_slice(), &empty_inputs)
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
                        );
                    }
                    if visited.insert(next.clone()) {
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
                for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                    if !self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                        continue;
                    }
                    had_enabled = true;
                    let next = self.apply_action_into(&curr, a_idx, &empty_inputs);
                    transitions_fired += 1;
                    if let Some(violated) =
                        self.check_transition_properties(curr_slice, next.as_slice(), &empty_inputs)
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
                        );
                    }
                    if visited.insert(next.clone()) {
                        if visited.len() >= opts.max_states {
                            hit_limit = true;
                            break;
                        }
                        states.push(next);
                        parents.push((curr_idx as u32, a_idx as u16));
                    }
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
    ) -> NativeOutcome {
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
        let trace = chain
            .into_iter()
            .map(|(act, st)| (act, self.decode_state(st.as_slice())))
            .collect();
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

    fn run_bfs_parallel<S: StateWords>(&self, opts: &NativeOptions) -> NativeOutcome {
        const NUM_SHARDS: usize = 64;
        let t0 = Instant::now();
        let inits: Vec<S> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = "parallel-bfs";

        let shards: Vec<Mutex<FxHashSet<S>>> = (0..NUM_SHARDS)
            .map(|_| Mutex::new(FxHashSet::with_hasher(FxBuildHasher::default())))
            .collect();
        let mut level0 = Vec::with_capacity(inits.len());
        for init in inits {
            if self.eval_prog(self.inv_prog, init.as_slice(), None, &empty_inputs) == 0 {
                return NativeOutcome::Unsafe {
                    violated_property: "INVARIANT".to_string(),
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
            let s_idx = (hash_words(init.as_slice()) as usize) & (NUM_SHARDS - 1);
            if shards[s_idx].lock().unwrap().insert(init.clone()) {
                level0.push((init, u32::MAX, u16::MAX));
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
                            let (cand_a, cand_b) = self.candidate_actions(curr_slice);
                            let mut had_enabled = false;

                            for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                                if !self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                                    continue;
                                }
                                had_enabled = true;
                                let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                                local_trans += 1;

                                if let Some(violated) = self.check_transition_properties(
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
                                    break;
                                }

                                let shard_id =
                                    (hash_words(next.as_slice()) as usize) & (NUM_SHARDS - 1);
                                shard_batches[shard_id].push((next, curr_idx, a_idx as u16));
                            }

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
                                flush_shard_batches(
                                    &mut shard_batches,
                                    shards_ref,
                                    &mut local_next,
                                    total_states_ref,
                                    max_states,
                                    stop_ref,
                                );
                            }
                        }

                        if !stop_ref.load(Ordering::Relaxed) {
                            flush_shard_batches(
                                &mut shard_batches,
                                shards_ref,
                                &mut local_next,
                                total_states_ref,
                                max_states,
                                stop_ref,
                            );
                        }
                        total_trans_ref.fetch_add(local_trans, Ordering::Relaxed);
                        local_next
                    }));
                }

                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            if let Some((violated, curr_idx, last_step)) = violation.lock().unwrap().take() {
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
                let trace = chain
                    .into_iter()
                    .map(|(act, st)| (act, self.decode_state(st.as_slice())))
                    .collect();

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
    ) -> Vec<TraceStep> {
        const RECOVERY_CAP: usize = 2_000_000;
        let empty_inputs: [u64; 0] = [];
        let inits: Vec<S> = self.build_init_states();

        let mut visited: FxHashSet<S> = FxHashSet::with_hasher(FxBuildHasher::default());
        let mut levels: Vec<Vec<(S, u32, u16)>> = Vec::new();
        let mut init_level = Vec::new();
        for init in inits {
            if &init == target {
                let mut trace = vec![(None, self.decode_state(init.as_slice()))];
                if let Some((a_idx, next)) = last_step {
                    trace.push((
                        Some(self.sys.actions[a_idx].name.clone()),
                        self.decode_state(next.as_slice()),
                    ));
                }
                return trace;
            }
            if visited.insert(init.clone()) {
                init_level.push((init, u32::MAX, u16::MAX));
            }
        }
        levels.push(init_level);

        for _d in 0..max_depth {
            let curr_level = levels.last().unwrap();
            let mut next_level = Vec::new();
            let mut found_at: Option<(usize, usize)> = None;

            'outer: for (curr_idx, (curr, _, _)) in curr_level.iter().enumerate() {
                let curr_slice = curr.as_slice();
                let (cand_a, cand_b) = self.candidate_actions(curr_slice);
                for &a_idx in cand_a.iter().chain(cand_b.iter()) {
                    if !self.is_action_enabled(a_idx, curr_slice, &empty_inputs) {
                        continue;
                    }
                    let next = self.apply_action_into(curr, a_idx, &empty_inputs);
                    if &next == target {
                        next_level.push((next, curr_idx as u32, a_idx as u16));
                        found_at = Some((levels.len(), next_level.len() - 1));
                        break 'outer;
                    }
                    if visited.len() < RECOVERY_CAP && visited.insert(next.clone()) {
                        next_level.push((next, curr_idx as u32, a_idx as u16));
                    }
                }
            }

            levels.push(next_level);
            if let Some((mut lv, mut idx)) = found_at {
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

    /// Emerson-Lei / Tarjan fixpoint for combined Weak Fairness (`WF_vars`) + Strong Fairness (`SF_vars`):
    /// returns `Some((scc, scc_set))` iff a non-trivial sub-SCC satisfies every WF and SF group.
    fn find_fair_scc_fixpoint<S: StateWords>(
        &self,
        initial_scc: Vec<u32>,
        all_states: &[S],
        adj_offsets: &[u32],
        adj_targets: &[u32],
    ) -> Option<(Vec<u32>, FxHashSet<u32>)> {
        let mut worklist: Vec<Vec<u32>> = vec![initial_scc];
        while let Some(scc) = worklist.pop() {
            if scc.len() < 2 {
                continue;
            }
            let scc_set: FxHashSet<u32> = scc.iter().copied().collect();

            // 1. Check all WF_k: satisfied iff some state disables WF_k OR some internal edge takes WF_k.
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
                                && scc_set.contains(&v_nb)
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

            // 2. Check all SF_k: satisfied iff NO state enables SF_k OR some internal edge takes SF_k.
            // If an SF_k is enabled at some state in `scc` and never taken inside `scc`,
            // prune all states where SF_k is enabled and decompose the surviving subgraph into sub-SCCs.
            let mut bad_sf: Option<usize> = None;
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
                            && scc_set.contains(&v_nb)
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
                    bad_sf = Some(sf_idx);
                    break;
                }
            }

            let Some(sf_idx) = bad_sf else {
                return Some((scc, scc_set));
            };

            let remaining: Vec<u32> = scc
                .into_iter()
                .filter(|&u| !self.sf_enabled_at(sf_idx, &all_states[u as usize]))
                .collect();
            if remaining.len() < 2 {
                continue;
            }
            let rem_set: FxHashSet<u32> = remaining.iter().copied().collect();
            let mut idx_map: FxHashMap<u32, u32> = FxHashMap::with_hasher(FxBuildHasher::default());
            let mut low_map: FxHashMap<u32, u32> = FxHashMap::with_hasher(FxBuildHasher::default());
            let mut on_st: FxHashSet<u32> = FxHashSet::with_hasher(FxBuildHasher::default());
            let mut t_stack: Vec<u32> = Vec::new();
            let mut c_stack: Vec<(u32, usize)> = Vec::new();
            let mut next_i: u32 = 0;

            for &root in &remaining {
                if idx_map.contains_key(&root) {
                    continue;
                }
                idx_map.insert(root, next_i);
                low_map.insert(root, next_i);
                next_i += 1;
                t_stack.push(root);
                on_st.insert(root);
                c_stack.push((root, adj_offsets[root as usize] as usize));

                while let Some((v, cursor)) = c_stack.last_mut() {
                    let v_u = *v;
                    let edge_end = adj_offsets[v_u as usize + 1] as usize;
                    if *cursor < edge_end {
                        let w = adj_targets[*cursor];
                        *cursor += 1;
                        if !rem_set.contains(&w) {
                            continue;
                        }
                        if let std::collections::hash_map::Entry::Vacant(e) = idx_map.entry(w) {
                            e.insert(next_i);
                            low_map.insert(w, next_i);
                            next_i += 1;
                            t_stack.push(w);
                            on_st.insert(w);
                            c_stack.push((w, adj_offsets[w as usize] as usize));
                        } else if on_st.contains(&w) {
                            let wi = idx_map[&w];
                            let vl = low_map.get_mut(&v_u).unwrap();
                            if wi < *vl {
                                *vl = wi;
                            }
                        }
                    } else {
                        let finished = v_u;
                        c_stack.pop();
                        if let Some((parent_v, _)) = c_stack.last() {
                            let fl = low_map[&finished];
                            let pl = low_map.get_mut(parent_v).unwrap();
                            if fl < *pl {
                                *pl = fl;
                            }
                        }
                        if low_map[&finished] == idx_map[&finished] {
                            let mut sub = Vec::new();
                            loop {
                                let w = t_stack.pop().unwrap();
                                on_st.remove(&w);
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
        None
    }

    fn find_transition_action_name<S: StateWords>(&self, from: &S, to: &S) -> String {
        let empty_inputs: [u64; 0] = [];
        let from_slice = from.as_slice();
        let (cand_a, cand_b) = self.candidate_actions(from_slice);
        for &a_idx in cand_a.iter().chain(cand_b.iter()) {
            if self.is_action_enabled(a_idx, from_slice, &empty_inputs) {
                let next = self.apply_action_into(from, a_idx, &empty_inputs);
                if &next == to {
                    return self.sys.actions[a_idx].name.clone();
                }
            }
        }
        "step".to_string()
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

fn compile_action(act: &FlatAction, code: &mut Vec<Inst>) -> CompiledAction {
    let mut conjuncts = Vec::new();
    flatten_flat_and(&act.guard, &mut conjuncts);

    let mut fast_eq = Vec::new();
    let mut fast_neq = Vec::new();
    let mut rest = Vec::new();

    for conj in conjuncts {
        if let Some((var_id, val)) = match_fast_eq(&conj) {
            fast_eq.push((var_id as u16, val));
        } else if let Some((var_id, val)) = match_fast_neq(&conj) {
            fast_neq.push((var_id as u16, val));
        } else {
            rest.push(conj);
        }
    }

    let guard_prog = if rest.is_empty() {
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

    let mut updates = Vec::with_capacity(act.updates.len());
    for (&var_id, rhs) in &act.updates {
        let fast = compile_fast_update(rhs, code);
        updates.push((var_id as u16, fast));
    }

    CompiledAction {
        fast_eq,
        fast_neq,
        guard_prog,
        updates,
    }
}

fn flush_low_mem_batches<S: StateWords, const N: usize>(
    shard_batches: &mut [Vec<((u64, u64), S)>; N],
    shards: &[Mutex<FxHashSet<(u64, u64)>>],
    local_next: &mut Vec<S>,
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
        for (fp, st) in batch.drain(..) {
            if set.insert(fp) {
                local_next.push(st);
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

fn build_dispatch_table(
    sys: &FlatSystem,
    slots: &[VarSlot],
    actions: &[CompiledAction],
) -> Option<DispatchTable> {
    if actions.len() < 16 {
        return None;
    }
    let mut best_var: Option<(usize, usize)> = None;
    for (v_id, slot) in slots.iter().enumerate() {
        if slot.width > 6 {
            continue;
        }
        let constrained = actions
            .iter()
            .filter(|a| a.fast_eq.iter().any(|&(id, _)| id as usize == v_id))
            .count();
        if constrained * 4 >= actions.len() && best_var.is_none_or(|(_, c)| constrained > c) {
            best_var = Some((v_id, constrained));
        }
    }
    let (var_id, _) = best_var?;
    let num_buckets = 1usize << slots[var_id].width;
    let mut buckets = vec![Vec::new(); num_buckets];
    let mut fallback = Vec::new();

    for (a_idx, act) in actions.iter().enumerate() {
        if let Some(&(_, val)) = act.fast_eq.iter().find(|&&(id, _)| id as usize == var_id) {
            if (val as usize) < num_buckets {
                buckets[val as usize].push(a_idx);
            }
        } else {
            fallback.push(a_idx);
        }
    }

    let _ = sys;
    Some(DispatchTable {
        var_id: var_id as u16,
        buckets,
        fallback,
    })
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
                    FlatBinOp::Add => Inst::Add(mask),
                    FlatBinOp::Sub => Inst::Sub(mask),
                    FlatBinOp::Mul => Inst::Mul(mask),
                    FlatBinOp::Udiv => Inst::Udiv(mask),
                    FlatBinOp::Urem => Inst::Urem(mask),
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
            Inst::Urem(m) => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].checked_rem(stack[sp]).unwrap_or(0) & m;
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
