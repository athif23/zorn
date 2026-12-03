use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, RwLock};
use std::time::Instant;

use super::{NativeEngine, NativeOptions, NativeOutcome, NativeStats};

const TAG_BIT: u64 = 1u64 << 63;
const EMPTY: u64 = 0u64;
const PENDING_ID: u32 = u32::MAX;
const MAX_PROBE: usize = 128;

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TryInsert {
    Inserted,
    Present,
    NeedResize,
}

/// Lock-free open-addressing hash set for exact 63-bit bit-packed states (`word < 1 << 63`).
/// Stores `word | (1 << 63)` so `0` cleanly represents an empty slot (zero collisions,
/// exact state storage in 8 bytes/slot, single cache-line lookup on hit).
pub(crate) struct AtomicU64Set {
    slots: Vec<AtomicU64>,
    mask: usize,
    len: AtomicUsize,
    resize_threshold: usize,
}

impl AtomicU64Set {
    pub(crate) fn with_capacity(min_cap: usize) -> Self {
        let cap = min_cap.max(1024).next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || AtomicU64::new(EMPTY));
        Self {
            slots,
            mask: cap - 1,
            len: AtomicUsize::new(0),
            resize_threshold: (cap * 60) / 100,
        }
    }

    #[inline(always)]
    pub(crate) fn resize_threshold(&self) -> usize {
        self.resize_threshold
    }

    #[inline(always)]
    pub(crate) fn add_len(&self, delta: usize) -> usize {
        self.len.fetch_add(delta, Ordering::Relaxed) + delta
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn try_insert(&self, word: u64) -> TryInsert {
        debug_assert!((word & TAG_BIT) == 0);
        let tagged = word | TAG_BIT;
        let mut idx = (mix64(word) as usize) & self.mask;
        let max_steps = MAX_PROBE.min(self.mask + 1);
        for _ in 0..max_steps {
            let cur = self.slots[idx].load(Ordering::Relaxed);
            if cur == tagged {
                return TryInsert::Present;
            }
            if cur == EMPTY {
                match self.slots[idx].compare_exchange(
                    EMPTY,
                    tagged,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return TryInsert::Inserted,
                    Err(actual) => {
                        if actual == tagged {
                            return TryInsert::Present;
                        }
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
        TryInsert::NeedResize
    }

    pub(crate) fn insert_mut(&mut self, word: u64) -> bool {
        debug_assert!((word & TAG_BIT) == 0);
        if *self.len.get_mut() >= self.resize_threshold {
            self.grow();
        }
        let tagged = word | TAG_BIT;
        loop {
            let mut idx = (mix64(word) as usize) & self.mask;
            let max_steps = MAX_PROBE.min(self.mask + 1);
            for _ in 0..max_steps {
                let slot = self.slots[idx].get_mut();
                if *slot == tagged {
                    return false;
                }
                if *slot == EMPTY {
                    *slot = tagged;
                    *self.len.get_mut() += 1;
                    return true;
                }
                idx = (idx + 1) & self.mask;
            }
            self.grow();
        }
    }

    pub(crate) fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(1024);
        let new_mask = new_cap - 1;
        let mut new_slots = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || AtomicU64::new(EMPTY));

        let mut count = 0usize;
        for slot in &mut self.slots {
            let tagged = *slot.get_mut();
            if tagged == EMPTY {
                continue;
            }
            count += 1;
            let word = tagged & !TAG_BIT;
            let mut idx = (mix64(word) as usize) & new_mask;
            loop {
                let dst = new_slots[idx].get_mut();
                if *dst == EMPTY {
                    *dst = tagged;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }

        self.slots = new_slots;
        self.mask = new_mask;
        *self.len.get_mut() = count;
        self.resize_threshold = (new_cap * 60) / 100;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdInsertResult {
    Existing(u32),
    Inserted(u32),
    HitMaxStates,
    NeedResize,
}

/// Lock-free open-addressing map from exact 63-bit bit-packed state -> dense `u32` state ID.
/// Enables full multi-core parallel deduplication and CSR edge-target resolution in liveness BFS.
pub(crate) struct AtomicU64IdMap {
    keys: Vec<AtomicU64>,
    ids: Vec<AtomicU32>,
    mask: usize,
    resize_threshold: usize,
}

impl AtomicU64IdMap {
    pub(crate) fn with_capacity(min_cap: usize) -> Self {
        let cap = min_cap.max(1024).next_power_of_two();
        let mut keys = Vec::with_capacity(cap);
        keys.resize_with(cap, || AtomicU64::new(EMPTY));
        let mut ids = Vec::with_capacity(cap);
        ids.resize_with(cap, || AtomicU32::new(PENDING_ID));
        Self {
            keys,
            ids,
            mask: cap - 1,
            resize_threshold: (cap * 60) / 100,
        }
    }

    #[inline(always)]
    pub(crate) fn resize_threshold(&self) -> usize {
        self.resize_threshold
    }

    #[inline]
    pub(crate) fn try_get_or_insert(
        &self,
        word: u64,
        next_id: &AtomicU32,
        max_states: usize,
    ) -> IdInsertResult {
        debug_assert!((word & TAG_BIT) == 0);
        let tagged = word | TAG_BIT;
        let mut idx = (mix64(word) as usize) & self.mask;
        let max_steps = MAX_PROBE.min(self.mask + 1);
        for _ in 0..max_steps {
            let cur = self.keys[idx].load(Ordering::Acquire);
            if cur == tagged {
                loop {
                    let id = self.ids[idx].load(Ordering::Acquire);
                    if id != PENDING_ID {
                        return IdInsertResult::Existing(id);
                    }
                    std::hint::spin_loop();
                }
            }
            if cur == EMPTY {
                if next_id.load(Ordering::Relaxed) as usize >= max_states {
                    return IdInsertResult::HitMaxStates;
                }
                match self.keys[idx].compare_exchange(
                    EMPTY,
                    tagged,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        let id = next_id.fetch_add(1, Ordering::Relaxed);
                        self.ids[idx].store(id, Ordering::Release);
                        if (id as usize) >= max_states {
                            return IdInsertResult::HitMaxStates;
                        }
                        return IdInsertResult::Inserted(id);
                    }
                    Err(actual) => {
                        if actual == tagged {
                            loop {
                                let id = self.ids[idx].load(Ordering::Acquire);
                                if id != PENDING_ID {
                                    return IdInsertResult::Existing(id);
                                }
                                std::hint::spin_loop();
                            }
                        }
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
        IdInsertResult::NeedResize
    }

    pub(crate) fn get_or_insert_mut(&mut self, word: u64, next_id: &mut u32) -> (u32, bool) {
        debug_assert!((word & TAG_BIT) == 0);
        if (*next_id as usize) >= self.resize_threshold {
            self.grow();
        }
        let tagged = word | TAG_BIT;
        loop {
            let mut idx = (mix64(word) as usize) & self.mask;
            let max_steps = MAX_PROBE.min(self.mask + 1);
            for _ in 0..max_steps {
                let slot = self.keys[idx].get_mut();
                if *slot == tagged {
                    return (*self.ids[idx].get_mut(), false);
                }
                if *slot == EMPTY {
                    let id = *next_id;
                    *next_id += 1;
                    *slot = tagged;
                    *self.ids[idx].get_mut() = id;
                    return (id, true);
                }
                idx = (idx + 1) & self.mask;
            }
            self.grow();
        }
    }

    pub(crate) fn grow(&mut self) {
        let new_cap = (self.keys.len() * 2).max(1024);
        let new_mask = new_cap - 1;
        let mut new_keys = Vec::with_capacity(new_cap);
        new_keys.resize_with(new_cap, || AtomicU64::new(EMPTY));
        let mut new_ids = Vec::with_capacity(new_cap);
        new_ids.resize_with(new_cap, || AtomicU32::new(PENDING_ID));

        for i in 0..self.keys.len() {
            let tagged = *self.keys[i].get_mut();
            if tagged == EMPTY {
                continue;
            }
            let id = *self.ids[i].get_mut();
            let word = tagged & !TAG_BIT;
            let mut idx = (mix64(word) as usize) & new_mask;
            loop {
                let dst = new_keys[idx].get_mut();
                if *dst == EMPTY {
                    *dst = tagged;
                    *new_ids[idx].get_mut() = id;
                    break;
                }
                idx = (idx + 1) & new_mask;
            }
        }

        self.keys = new_keys;
        self.ids = new_ids;
        self.mask = new_mask;
        self.resize_threshold = (new_cap * 60) / 100;
    }
}

#[derive(Default)]
struct SafetyWorkerBuf {
    next: Vec<(u64, u32, u16)>,
    overflow: Vec<(u64, u32, u16)>,
    cursor: usize,
    end: usize,
}

#[derive(Default)]
struct LowMemWorkerBuf {
    next: Vec<u64>,
    overflow: Vec<(u64, u32, u16)>,
    cursor: usize,
    end: usize,
}

#[derive(Default)]
struct LivenessWorkerBuf {
    edge_counts: Vec<u32>,
    edge_targets: Vec<u32>,
    new_states: Vec<(u32, u64, u32, u16)>,
    overflow: Vec<(usize, u64, u32, u16)>,
    cursor: usize,
    end: usize,
}

#[derive(Clone, Copy)]
struct RoundInfo {
    level_len: usize,
    level_base: usize,
    is_resume: bool,
    shutdown: bool,
}

impl<'a> NativeEngine<'a> {
    /// Exact 1-word (`<= 63`-bit) parallel safety BFS using lock-free `AtomicU64Set`
    /// and a reusable barrier-synced persistent worker pool.
    pub(super) fn run_bfs_parallel_u64(
        &self,
        opts: &NativeOptions,
        use_symmetry: bool,
    ) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<[u64; 1]> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = if use_symmetry {
            "parallel-bfs+sym"
        } else {
            "parallel-bfs"
        };

        let mut table = AtomicU64Set::with_capacity(16_384);
        let mut level0: Vec<(u64, u32, u16)> = Vec::with_capacity(inits.len());
        for init in inits {
            if let Some(violated) = self.check_init_safety(&init, &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(&init))],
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
                self.canonicalize_state(&init)[0]
            } else {
                init[0]
            };
            if table.insert_mut(key) {
                level0.push((key, u32::MAX, u16::MAX));
            }
        }

        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;
        let max_states = opts.max_states;

        let table_lock = RwLock::new(table);
        let levels_lock: RwLock<Vec<Vec<(u64, u32, u16)>>> = RwLock::new(vec![level0]);
        let round_lock = RwLock::new(RoundInfo {
            level_len: 0,
            level_base: 0,
            is_resume: false,
            shutdown: false,
        });
        let worker_bufs: Vec<Mutex<SafetyWorkerBuf>> = (0..workers)
            .map(|_| Mutex::new(SafetyWorkerBuf::default()))
            .collect();

        let total_transitions = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        let need_resize = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, usize, Option<(usize, u64)>)>> = Mutex::new(None);
        let start_barrier = Barrier::new(workers);
        let done_barrier = Barrier::new(workers);

        let run_worker = |w: usize| {
            let round = *round_lock.read().unwrap();
            let levels_guard = levels_lock.read().unwrap();
            let curr_level = levels_guard.last().unwrap();
            let mut buf = worker_bufs[w].lock().unwrap();
            if !round.is_resume {
                let active = if round.level_len < 64 {
                    1
                } else {
                    workers.min(round.level_len)
                };
                if w < active {
                    let chunk = round.level_len.div_ceil(active);
                    let start = (w * chunk).min(round.level_len);
                    let end = (start + chunk).min(round.level_len);
                    buf.cursor = start;
                    buf.end = end;
                } else {
                    buf.cursor = 0;
                    buf.end = 0;
                }
                buf.next.clear();
                buf.overflow.clear();
            }

            if buf.cursor < buf.end && !stop_flag.load(Ordering::Relaxed) {
                let tbl = table_lock.read().unwrap();
                let resize_thresh = tbl.resize_threshold();
                let mut local_trans = 0usize;
                let mut pending_added = 0usize;

                while buf.cursor < buf.end {
                    if stop_flag.load(Ordering::Relaxed) || need_resize.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = buf.cursor;
                    let curr_word = curr_level[idx].0;
                    let mut had_enabled = false;
                    let mut hit_overflow = false;

                    self.for_each_enabled_u64(curr_word, |a_idx, next_word| {
                        had_enabled = true;
                        if !self.transition_satisfies_constraints(
                            &[curr_word],
                            &[next_word],
                            &empty_inputs,
                        ) {
                            return true;
                        }
                        local_trans += 1;

                        if !self.action_prop_progs.is_empty() && curr_word != next_word {
                            if let Some(violated) = self.check_action_properties(
                                &[curr_word],
                                &[next_word],
                                &empty_inputs,
                            ) {
                                let mut guard = violation.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some((violated, idx, Some((a_idx, next_word))));
                                }
                                stop_flag.store(true, Ordering::Relaxed);
                                return false;
                            }
                        }

                        let key_word = if use_symmetry {
                            self.canonicalize_state(&[next_word])[0]
                        } else {
                            next_word
                        };

                        if hit_overflow {
                            buf.overflow.push((key_word, idx as u32, a_idx as u16));
                            return true;
                        }

                        match tbl.try_insert(key_word) {
                            TryInsert::Present => {}
                            TryInsert::Inserted => {
                                if let Some(violated) =
                                    self.check_state_invariant(&[key_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((violated, idx, Some((a_idx, key_word))));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    return false;
                                }
                                buf.next.push((key_word, idx as u32, a_idx as u16));
                                pending_added += 1;
                                if pending_added >= 64 {
                                    let total = tbl.add_len(pending_added);
                                    pending_added = 0;
                                    if total >= max_states {
                                        stop_flag.store(true, Ordering::Relaxed);
                                    } else if total >= resize_thresh {
                                        need_resize.store(true, Ordering::Relaxed);
                                    }
                                }
                            }
                            TryInsert::NeedResize => {
                                hit_overflow = true;
                                need_resize.store(true, Ordering::Relaxed);
                                buf.overflow.push((key_word, idx as u32, a_idx as u16));
                            }
                        }
                        true
                    });

                    if check_deadlock && !had_enabled && !stop_flag.load(Ordering::Relaxed) {
                        let mut guard = violation.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(("DEADLOCK".to_string(), idx, None));
                        }
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }

                    buf.cursor = idx + 1;
                }

                if pending_added > 0 {
                    let total = tbl.add_len(pending_added);
                    if total >= max_states {
                        stop_flag.store(true, Ordering::Relaxed);
                    } else if total >= resize_thresh {
                        need_resize.store(true, Ordering::Relaxed);
                    }
                }
                total_transitions.fetch_add(local_trans, Ordering::Relaxed);
            }
        };

        std::thread::scope(|scope| {
            for w in 1..workers {
                let start_b = &start_barrier;
                let done_b = &done_barrier;
                let round_ref = &round_lock;
                let run_w = &run_worker;
                scope.spawn(move || loop {
                    start_b.wait();
                    if round_ref.read().unwrap().shutdown {
                        break;
                    }
                    run_w(w);
                    done_b.wait();
                });
            }

            let mut is_resume = false;
            loop {
                let level_len = levels_lock.read().unwrap().last().unwrap().len();
                if level_len == 0 || stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                {
                    let mut r = round_lock.write().unwrap();
                    r.level_len = level_len;
                    r.is_resume = is_resume;
                    r.shutdown = false;
                }
                start_barrier.wait();
                run_worker(0);
                done_barrier.wait();

                if violation.lock().unwrap().is_some() {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                if need_resize.load(Ordering::Relaxed) && !stop_flag.load(Ordering::Relaxed) {
                    let mut tbl = table_lock.write().unwrap();
                    tbl.grow();
                    for wb in &worker_bufs {
                        let mut buf = wb.lock().unwrap();
                        let mut drained = Vec::new();
                        std::mem::swap(&mut drained, &mut buf.overflow);
                        for (key_word, parent_idx, act_id) in drained {
                            if tbl.insert_mut(key_word) {
                                if let Some(violated) =
                                    self.check_state_invariant(&[key_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            parent_idx as usize,
                                            Some((act_id as usize, key_word)),
                                        ));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                                buf.next.push((key_word, parent_idx, act_id));
                                if tbl.len() >= max_states {
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    need_resize.store(false, Ordering::Relaxed);
                    is_resume = true;
                    continue;
                }

                if stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                let mut total_next = 0usize;
                for wb in &worker_bufs {
                    total_next += wb.lock().unwrap().next.len();
                }
                let mut next_level = Vec::with_capacity(total_next);
                for wb in &worker_bufs {
                    next_level.append(&mut wb.lock().unwrap().next);
                }
                levels_lock.write().unwrap().push(next_level);
                is_resume = false;
            }
        });

        let levels = levels_lock.into_inner().unwrap();
        let explored = table_lock.into_inner().unwrap().len();
        let transitions_fired = total_transitions.load(Ordering::Relaxed);

        if let Some((violated, curr_idx, last_step)) = violation.lock().unwrap().take() {
            let trace = if use_symmetry {
                let mut canon_chain: Vec<[u64; 1]> = Vec::new();
                let mut d = levels.len();
                let mut idx = curr_idx;
                while d > 0 {
                    d -= 1;
                    let (st, parent_idx, _) = levels[d][idx];
                    canon_chain.push([st]);
                    idx = parent_idx as usize;
                }
                canon_chain.reverse();
                self.concretize_symmetry_trace(&canon_chain, &violated, last_step.is_none())
            } else {
                let mut chain: Vec<(Option<String>, [u64; 1])> = match last_step {
                    Some((a_idx, next_w)) => {
                        vec![(Some(self.sys.actions[a_idx].name.clone()), [next_w])]
                    }
                    None => Vec::new(),
                };
                let mut d = levels.len();
                let mut idx = curr_idx;
                while d > 0 {
                    d -= 1;
                    let (st, parent_idx, act_id) = levels[d][idx];
                    let act_name = if act_id == u16::MAX {
                        None
                    } else {
                        Some(self.sys.actions[act_id as usize].name.clone())
                    };
                    chain.push((act_name, [st]));
                    idx = parent_idx as usize;
                }
                chain.reverse();
                chain
                    .into_iter()
                    .map(|(act, st)| (act, self.decode_state(&st)))
                    .collect()
            };

            return NativeOutcome::Unsafe {
                violated_property: violated,
                trace,
                stats: NativeStats {
                    states_explored: explored,
                    transitions_fired,
                    por_reductions: 0,
                    liveness_checked: 0,
                    liveness_ms: 0.0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    mode: mode_label,
                },
            };
        }

        let stats = NativeStats {
            states_explored: explored,
            transitions_fired,
            por_reductions: 0,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        };
        if explored >= max_states {
            NativeOutcome::BoundedSafe(stats)
        } else {
            NativeOutcome::ExhaustiveSafe(stats)
        }
    }

    /// Exact 1-word (`<= 63`-bit) `--low-mem` BFS using lock-free `AtomicU64Set`
    /// (8 bytes/slot exact state with zero collisions, half the RAM of 128-bit fingerprints).
    pub(super) fn run_bfs_low_mem_u64(
        &self,
        opts: &NativeOptions,
        use_symmetry: bool,
    ) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<[u64; 1]> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = if use_symmetry {
            "low-mem-bfs+sym"
        } else {
            "low-mem-bfs"
        };

        let mut table = AtomicU64Set::with_capacity(16_384);
        let mut curr_level: Vec<u64> = Vec::with_capacity(inits.len());
        for init in inits {
            if let Some(violated) = self.check_init_safety(&init, &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(&init))],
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
                self.canonicalize_state(&init)[0]
            } else {
                init[0]
            };
            if table.insert_mut(key) {
                curr_level.push(key);
            }
        }

        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;
        let max_states = opts.max_states;

        let table_lock = RwLock::new(table);
        let curr_lock = RwLock::new(curr_level);
        let round_lock = RwLock::new(RoundInfo {
            level_len: 0,
            level_base: 0,
            is_resume: false,
            shutdown: false,
        });
        let worker_bufs: Vec<Mutex<LowMemWorkerBuf>> = (0..workers)
            .map(|_| Mutex::new(LowMemWorkerBuf::default()))
            .collect();

        let total_transitions = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        let need_resize = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, u64, Option<(usize, u64)>)>> = Mutex::new(None);
        let start_barrier = Barrier::new(workers);
        let done_barrier = Barrier::new(workers);
        let mut depth: usize = 0;

        let run_worker = |w: usize| {
            let round = *round_lock.read().unwrap();
            let curr_guard = curr_lock.read().unwrap();
            let mut buf = worker_bufs[w].lock().unwrap();
            if !round.is_resume {
                let active = if round.level_len < 64 {
                    1
                } else {
                    workers.min(round.level_len)
                };
                if w < active {
                    let chunk = round.level_len.div_ceil(active);
                    let start = (w * chunk).min(round.level_len);
                    let end = (start + chunk).min(round.level_len);
                    buf.cursor = start;
                    buf.end = end;
                } else {
                    buf.cursor = 0;
                    buf.end = 0;
                }
                buf.next.clear();
                buf.overflow.clear();
            }

            if buf.cursor < buf.end && !stop_flag.load(Ordering::Relaxed) {
                let tbl = table_lock.read().unwrap();
                let resize_thresh = tbl.resize_threshold();
                let mut local_trans = 0usize;
                let mut pending_added = 0usize;

                while buf.cursor < buf.end {
                    if stop_flag.load(Ordering::Relaxed) || need_resize.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = buf.cursor;
                    let curr_word = curr_guard[idx];
                    let mut had_enabled = false;
                    let mut hit_overflow = false;

                    self.for_each_enabled_u64(curr_word, |a_idx, next_word| {
                        had_enabled = true;
                        if !self.transition_satisfies_constraints(
                            &[curr_word],
                            &[next_word],
                            &empty_inputs,
                        ) {
                            return true;
                        }
                        local_trans += 1;

                        if !self.action_prop_progs.is_empty() && curr_word != next_word {
                            if let Some(violated) = self.check_action_properties(
                                &[curr_word],
                                &[next_word],
                                &empty_inputs,
                            ) {
                                let mut guard = violation.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some((violated, curr_word, Some((a_idx, next_word))));
                                }
                                stop_flag.store(true, Ordering::Relaxed);
                                return false;
                            }
                        }

                        let key_word = if use_symmetry {
                            self.canonicalize_state(&[next_word])[0]
                        } else {
                            next_word
                        };

                        if hit_overflow {
                            buf.overflow.push((key_word, idx as u32, a_idx as u16));
                            return true;
                        }

                        match tbl.try_insert(key_word) {
                            TryInsert::Present => {}
                            TryInsert::Inserted => {
                                if let Some(violated) =
                                    self.check_state_invariant(&[key_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard =
                                            Some((violated, curr_word, Some((a_idx, key_word))));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    return false;
                                }
                                buf.next.push(key_word);
                                pending_added += 1;
                                if pending_added >= 64 {
                                    let total = tbl.add_len(pending_added);
                                    pending_added = 0;
                                    if total >= max_states {
                                        stop_flag.store(true, Ordering::Relaxed);
                                    } else if total >= resize_thresh {
                                        need_resize.store(true, Ordering::Relaxed);
                                    }
                                }
                            }
                            TryInsert::NeedResize => {
                                hit_overflow = true;
                                need_resize.store(true, Ordering::Relaxed);
                                buf.overflow.push((key_word, idx as u32, a_idx as u16));
                            }
                        }
                        true
                    });

                    if check_deadlock && !had_enabled && !stop_flag.load(Ordering::Relaxed) {
                        let mut guard = violation.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(("DEADLOCK".to_string(), curr_word, None));
                        }
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }

                    buf.cursor = idx + 1;
                }

                if pending_added > 0 {
                    let total = tbl.add_len(pending_added);
                    if total >= max_states {
                        stop_flag.store(true, Ordering::Relaxed);
                    } else if total >= resize_thresh {
                        need_resize.store(true, Ordering::Relaxed);
                    }
                }
                total_transitions.fetch_add(local_trans, Ordering::Relaxed);
            }
        };

        std::thread::scope(|scope| {
            for w in 1..workers {
                let start_b = &start_barrier;
                let done_b = &done_barrier;
                let round_ref = &round_lock;
                let run_w = &run_worker;
                scope.spawn(move || loop {
                    start_b.wait();
                    if round_ref.read().unwrap().shutdown {
                        break;
                    }
                    run_w(w);
                    done_b.wait();
                });
            }

            let mut is_resume = false;
            loop {
                let level_len = curr_lock.read().unwrap().len();
                if level_len == 0 || stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                {
                    let mut r = round_lock.write().unwrap();
                    r.level_len = level_len;
                    r.is_resume = is_resume;
                    r.shutdown = false;
                }
                start_barrier.wait();
                run_worker(0);
                done_barrier.wait();

                if violation.lock().unwrap().is_some() {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                if need_resize.load(Ordering::Relaxed) && !stop_flag.load(Ordering::Relaxed) {
                    let mut tbl = table_lock.write().unwrap();
                    let curr_guard = curr_lock.read().unwrap();
                    tbl.grow();
                    for wb in &worker_bufs {
                        let mut buf = wb.lock().unwrap();
                        let mut drained = Vec::new();
                        std::mem::swap(&mut drained, &mut buf.overflow);
                        for (key_word, parent_idx, act_id) in drained {
                            if tbl.insert_mut(key_word) {
                                if let Some(violated) =
                                    self.check_state_invariant(&[key_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            curr_guard[parent_idx as usize],
                                            Some((act_id as usize, key_word)),
                                        ));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                                buf.next.push(key_word);
                                if tbl.len() >= max_states {
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    need_resize.store(false, Ordering::Relaxed);
                    is_resume = true;
                    continue;
                }

                if stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                let mut total_next = 0usize;
                for wb in &worker_bufs {
                    total_next += wb.lock().unwrap().next.len();
                }
                let mut next_level = Vec::with_capacity(total_next);
                for wb in &worker_bufs {
                    next_level.append(&mut wb.lock().unwrap().next);
                }
                *curr_lock.write().unwrap() = next_level;
                depth += 1;
                is_resume = false;
            }
        });

        let explored = table_lock.into_inner().unwrap().len();
        let transitions_fired = total_transitions.load(Ordering::Relaxed);
        drop(curr_lock);

        if let Some((violated, curr_word, last_step)) = violation.lock().unwrap().take() {
            let last_step_arr = last_step.map(|(a, w)| (a, [w]));
            let trace = self.recover_shortest_trace(
                &[curr_word],
                depth,
                last_step_arr,
                use_symmetry,
                &violated,
            );
            return NativeOutcome::Unsafe {
                violated_property: violated,
                trace,
                stats: NativeStats {
                    states_explored: explored,
                    transitions_fired,
                    por_reductions: 0,
                    liveness_checked: 0,
                    liveness_ms: 0.0,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    mode: mode_label,
                },
            };
        }

        let stats = NativeStats {
            states_explored: explored,
            transitions_fired,
            por_reductions: 0,
            liveness_checked: 0,
            liveness_ms: 0.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        };
        if explored >= max_states {
            NativeOutcome::BoundedSafe(stats)
        } else {
            NativeOutcome::ExhaustiveSafe(stats)
        }
    }

    /// Exact 1-word (`<= 63`-bit) parallel BFS + CSR + Tarjan/Emerson-Lei liveness using
    /// lock-free `AtomicU64IdMap` and persistent workers so deduplication and CSR edge
    /// target resolution scale across all CPU cores.
    pub(super) fn run_bfs_with_liveness_u64(&self, opts: &NativeOptions) -> NativeOutcome {
        let t0 = Instant::now();
        let inits: Vec<[u64; 1]> = self.build_init_states();
        let empty_inputs: [u64; 0] = [];
        let mode_label = "parallel-bfs+liveness";

        let mut id_map = AtomicU64IdMap::with_capacity(16_384);
        let mut all_states: Vec<[u64; 1]> = Vec::new();
        let mut parents: Vec<(u32, u16)> = Vec::new();
        let mut next_id_init: u32 = 0;

        for init in inits {
            if let Some(violated) = self.check_init_safety(&init, &empty_inputs) {
                return NativeOutcome::Unsafe {
                    violated_property: violated,
                    trace: vec![(None, self.decode_state(&init))],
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
            let (_, is_new) = id_map.get_or_insert_mut(init[0], &mut next_id_init);
            if is_new {
                all_states.push(init);
                parents.push((u32::MAX, u16::MAX));
            }
        }

        let workers = opts.workers.max(1);
        let check_deadlock = opts.check_deadlock;
        let max_states = opts.max_states;

        let map_lock = RwLock::new(id_map);
        let states_lock = RwLock::new(all_states);
        let round_lock = RwLock::new(RoundInfo {
            level_len: 0,
            level_base: 0,
            is_resume: false,
            shutdown: false,
        });
        let worker_bufs: Vec<Mutex<LivenessWorkerBuf>> = (0..workers)
            .map(|_| Mutex::new(LivenessWorkerBuf::default()))
            .collect();

        let next_id = AtomicU32::new(next_id_init);
        let total_transitions = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        let hit_limit = AtomicBool::new(false);
        let need_resize = AtomicBool::new(false);
        #[allow(clippy::type_complexity)]
        let violation: Mutex<Option<(String, u32, Option<(usize, [u64; 1])>)>> = Mutex::new(None);
        let start_barrier = Barrier::new(workers);
        let done_barrier = Barrier::new(workers);

        let mut adj_offsets: Vec<u32> = Vec::new();
        let mut adj_targets: Vec<u32> = Vec::new();

        let run_worker = |w: usize| {
            let round = *round_lock.read().unwrap();
            let states_guard = states_lock.read().unwrap();
            let mut buf = worker_bufs[w].lock().unwrap();
            if !round.is_resume {
                let active = if round.level_len < 64 {
                    1
                } else {
                    workers.min(round.level_len)
                };
                if w < active {
                    let chunk = round.level_len.div_ceil(active);
                    let start = (w * chunk).min(round.level_len);
                    let end = (start + chunk).min(round.level_len);
                    buf.cursor = round.level_base + start;
                    buf.end = round.level_base + end;
                } else {
                    buf.cursor = 0;
                    buf.end = 0;
                }
                buf.edge_counts.clear();
                buf.edge_targets.clear();
                buf.new_states.clear();
                buf.overflow.clear();
            }

            if buf.cursor < buf.end && !stop_flag.load(Ordering::Relaxed) {
                let tbl = map_lock.read().unwrap();
                let resize_thresh = tbl.resize_threshold();
                let mut local_trans = 0usize;

                while buf.cursor < buf.end {
                    if stop_flag.load(Ordering::Relaxed) || need_resize.load(Ordering::Relaxed) {
                        break;
                    }
                    let u_id = buf.cursor as u32;
                    let curr_word = states_guard[buf.cursor][0];
                    let start_edges = buf.edge_targets.len();
                    let mut hit_overflow = false;

                    self.for_each_enabled_u64(curr_word, |a_idx, next_word| {
                        if !self.transition_satisfies_constraints(
                            &[curr_word],
                            &[next_word],
                            &empty_inputs,
                        ) {
                            return true;
                        }
                        local_trans += 1;

                        if !self.action_prop_progs.is_empty() && curr_word != next_word {
                            if let Some(violated) = self.check_action_properties(
                                &[curr_word],
                                &[next_word],
                                &empty_inputs,
                            ) {
                                let mut guard = violation.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some((violated, u_id, Some((a_idx, [next_word]))));
                                }
                                stop_flag.store(true, Ordering::Relaxed);
                                return false;
                            }
                        }

                        if hit_overflow {
                            let edge_pos = buf.edge_targets.len();
                            buf.edge_targets.push(0);
                            buf.overflow.push((edge_pos, next_word, u_id, a_idx as u16));
                            return true;
                        }

                        match tbl.try_get_or_insert(next_word, &next_id, max_states) {
                            IdInsertResult::Existing(v_id) => {
                                buf.edge_targets.push(v_id);
                            }
                            IdInsertResult::Inserted(new_id) => {
                                if let Some(violated) =
                                    self.check_state_invariant(&[next_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((violated, u_id, Some((a_idx, [next_word]))));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    return false;
                                }
                                buf.edge_targets.push(new_id);
                                buf.new_states.push((new_id, next_word, u_id, a_idx as u16));
                                if (new_id as usize) >= resize_thresh {
                                    need_resize.store(true, Ordering::Relaxed);
                                }
                            }
                            IdInsertResult::HitMaxStates => {
                                hit_limit.store(true, Ordering::Relaxed);
                                stop_flag.store(true, Ordering::Relaxed);
                                return false;
                            }
                            IdInsertResult::NeedResize => {
                                hit_overflow = true;
                                need_resize.store(true, Ordering::Relaxed);
                                let edge_pos = buf.edge_targets.len();
                                buf.edge_targets.push(0);
                                buf.overflow.push((edge_pos, next_word, u_id, a_idx as u16));
                            }
                        }
                        true
                    });

                    let edge_count = (buf.edge_targets.len() - start_edges) as u32;
                    if check_deadlock && edge_count == 0 && !stop_flag.load(Ordering::Relaxed) {
                        let mut guard = violation.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(("DEADLOCK".to_string(), u_id, None));
                        }
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }

                    buf.edge_counts.push(edge_count);
                    buf.cursor += 1;
                }

                total_transitions.fetch_add(local_trans, Ordering::Relaxed);
            }
        };

        let mut level_start = 0usize;
        let mut level_end = next_id_init as usize;

        std::thread::scope(|scope| {
            for w in 1..workers {
                let start_b = &start_barrier;
                let done_b = &done_barrier;
                let round_ref = &round_lock;
                let run_w = &run_worker;
                scope.spawn(move || loop {
                    start_b.wait();
                    if round_ref.read().unwrap().shutdown {
                        break;
                    }
                    run_w(w);
                    done_b.wait();
                });
            }

            let mut is_resume = false;
            loop {
                let level_len = level_end - level_start;
                if level_len == 0 || stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                {
                    let mut r = round_lock.write().unwrap();
                    r.level_len = level_len;
                    r.level_base = level_start;
                    r.is_resume = is_resume;
                    r.shutdown = false;
                }
                start_barrier.wait();
                run_worker(0);
                done_barrier.wait();

                if violation.lock().unwrap().is_some() || hit_limit.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                if need_resize.load(Ordering::Relaxed) && !stop_flag.load(Ordering::Relaxed) {
                    let mut tbl = map_lock.write().unwrap();
                    tbl.grow();
                    let mut nid = next_id.load(Ordering::Relaxed);
                    for wb in &worker_bufs {
                        let mut buf = wb.lock().unwrap();
                        let mut drained = Vec::new();
                        std::mem::swap(&mut drained, &mut buf.overflow);
                        for (edge_pos, next_word, u_id, act_id) in drained {
                            let (v_id, is_new) = tbl.get_or_insert_mut(next_word, &mut nid);
                            buf.edge_targets[edge_pos] = v_id;
                            if is_new {
                                if let Some(violated) =
                                    self.check_state_invariant(&[next_word], &empty_inputs)
                                {
                                    let mut guard = violation.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some((
                                            violated,
                                            u_id,
                                            Some((act_id as usize, [next_word])),
                                        ));
                                    }
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                                if (v_id as usize) >= max_states {
                                    hit_limit.store(true, Ordering::Relaxed);
                                    stop_flag.store(true, Ordering::Relaxed);
                                    break;
                                }
                                buf.new_states.push((v_id, next_word, u_id, act_id));
                            }
                        }
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    next_id.store(nid, Ordering::Relaxed);
                    need_resize.store(false, Ordering::Relaxed);
                    is_resume = true;
                    continue;
                }

                if stop_flag.load(Ordering::Relaxed) {
                    round_lock.write().unwrap().shutdown = true;
                    start_barrier.wait();
                    break;
                }

                // Scatter newly discovered states into dense ID slots and append CSR edges in u_id order.
                let new_total = next_id.load(Ordering::Relaxed) as usize;
                {
                    let mut states_guard = states_lock.write().unwrap();
                    states_guard.resize(new_total, [0u64; 1]);
                    parents.resize(new_total, (u32::MAX, u16::MAX));
                    for wb in &worker_bufs {
                        let buf = wb.lock().unwrap();
                        for &(nid, word, parent_u, act_id) in &buf.new_states {
                            states_guard[nid as usize] = [word];
                            parents[nid as usize] = (parent_u, act_id);
                        }
                    }
                }

                for wb in &worker_bufs {
                    let buf = wb.lock().unwrap();
                    if buf.edge_counts.is_empty() {
                        continue;
                    }
                    let mut base = adj_targets.len() as u32;
                    for &cnt in &buf.edge_counts {
                        adj_offsets.push(base);
                        base += cnt;
                    }
                    adj_targets.extend_from_slice(&buf.edge_targets);
                }

                level_start = level_end;
                level_end = new_total;
                if level_end > level_start {
                    let mut tbl = map_lock.write().unwrap();
                    if new_total >= tbl.resize_threshold() {
                        tbl.grow();
                    }
                }
                is_resume = false;
            }
        });

        let all_states = states_lock.into_inner().unwrap();
        let transitions_fired = total_transitions.load(Ordering::Relaxed);
        drop(map_lock);

        if let Some((violated, u_id, step_opt)) = violation.lock().unwrap().take() {
            return self.build_single_unsafe(
                violated,
                u_id as usize,
                step_opt,
                &all_states,
                &parents,
                all_states.len(),
                transitions_fired,
                0,
                t0,
                mode_label,
                false,
            );
        }

        if hit_limit.load(Ordering::Relaxed) {
            return NativeOutcome::BoundedSafe(NativeStats {
                states_explored: all_states.len(),
                transitions_fired,
                por_reductions: 0,
                liveness_checked: 0,
                liveness_ms: 0.0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode_label,
            });
        }

        adj_offsets.push(adj_targets.len() as u32);

        let t_live = Instant::now();
        if let Some((prop_name, lasso_states)) =
            self.verify_liveness_tarjan(&all_states, &adj_offsets, &adj_targets, &parents)
        {
            let trace = lasso_states
                .into_iter()
                .map(|(lbl, st)| (lbl, self.decode_state(&st)))
                .collect();
            return NativeOutcome::Unsafe {
                violated_property: format!("LIVENESS: {}", prop_name),
                trace,
                stats: NativeStats {
                    states_explored: all_states.len(),
                    transitions_fired,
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
            transitions_fired,
            por_reductions: 0,
            liveness_checked: self.liveness.len(),
            liveness_ms: t_live.elapsed().as_secs_f64() * 1000.0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            mode: mode_label,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_atomic_u64_set_zero_state_and_grow() {
        let mut set = AtomicU64Set::with_capacity(1024);
        assert!(set.insert_mut(0));
        assert!(!set.insert_mut(0));
        for v in 1u64..4000 {
            assert!(set.insert_mut(v));
        }
        assert_eq!(set.len(), 4000);
        for v in 0u64..4000 {
            assert_eq!(set.try_insert(v), TryInsert::Present);
        }
        let max63 = (1u64 << 63) - 1;
        assert!(set.insert_mut(max63));
        assert_eq!(set.try_insert(max63), TryInsert::Present);
    }

    #[test]
    fn test_atomic_u64_set_concurrent_dedup() {
        let set = AtomicU64Set::with_capacity(65536);
        let inserted_counts: Vec<usize> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                handles.push(s.spawn(|| {
                    let mut c = 0usize;
                    for v in 0u64..20_000 {
                        if set.try_insert(v) == TryInsert::Inserted {
                            c += 1;
                        }
                    }
                    c
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let total: usize = inserted_counts.into_iter().sum();
        assert_eq!(total, 20_000);
    }

    #[test]
    fn test_atomic_u64_id_map_concurrent_bijection() {
        let map = RwLock::new(AtomicU64IdMap::with_capacity(65536));
        let next_id = AtomicU32::new(0);
        let per_thread: Vec<Vec<(u64, u32)>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                handles.push(s.spawn(|| {
                    let guard = map.read().unwrap();
                    let mut got = Vec::with_capacity(15_000);
                    for v in 0u64..15_000 {
                        match guard.try_get_or_insert(v, &next_id, 100_000) {
                            IdInsertResult::Existing(id) | IdInsertResult::Inserted(id) => {
                                got.push((v, id));
                            }
                            other => panic!("unexpected {:?}", other),
                        }
                    }
                    got
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(next_id.load(Ordering::Relaxed), 15_000);
        let reference = &per_thread[0];
        let mut seen_id = vec![false; 15_000];
        for &(k, id) in reference {
            assert!(!seen_id[id as usize], "duplicate ID {} for key {}", id, k);
            seen_id[id as usize] = true;
        }
        for other in &per_thread[1..] {
            assert_eq!(other, reference);
        }
    }
}
