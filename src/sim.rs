use crate::connectome::{Connectome, CsrMatrix};

/// Homeostatic synaptic-gain regulator keeping large biological connectomes
/// (e.g. MaleCNS v1.0) inside a healthy responsive firing-rate band (`12–28 Hz`)
/// without going sub-threshold (`0% DN`) or entering recurrent Mushroom Body seizure (`>45 Hz`).
#[derive(Debug, Clone, Copy)]
pub struct HomeostaticGainController {
    pub target_hz: f64,
    pub min_gain: f64,
    pub max_gain: f64,
    pub seizure_hz: f64,
    rate_ema_hz: f64,
    initialized: bool,
}

impl Default for HomeostaticGainController {
    fn default() -> Self {
        Self {
            target_hz: 18.0,
            min_gain: 0.40,
            max_gain: 2.65,
            seizure_hz: 42.0,
            rate_ema_hz: 18.0,
            initialized: false,
        }
    }
}

impl HomeostaticGainController {
    pub fn reset(&mut self) {
        self.initialized = false;
        self.rate_ema_hz = self.target_hz;
    }

    /// Update synaptic gain from the latest instantaneous network firing rate (Hz).
    pub fn update(&mut self, current_gain: f64, inst_rate_hz: f64) -> f64 {
        if !inst_rate_hz.is_finite() || !current_gain.is_finite() {
            return current_gain.clamp(self.min_gain, self.max_gain);
        }
        if !self.initialized {
            self.rate_ema_hz = inst_rate_hz;
            self.initialized = true;
        } else {
            self.rate_ema_hz = 0.85 * self.rate_ema_hz + 0.15 * inst_rate_hz;
        }

        let mut gain = current_gain.clamp(self.min_gain, self.max_gain);
        if inst_rate_hz >= self.seizure_hz {
            // Immediate inhibitory brake against runaway MB/CX oscillation.
            gain *= 0.88;
        } else if self.rate_ema_hz < self.target_hz * 0.72 {
            gain += 0.020;
        } else if self.rate_ema_hz > self.target_hz * 1.35 {
            gain -= 0.030;
        }
        gain.clamp(self.min_gain, self.max_gain)
    }

    pub fn rate_ema_hz(&self) -> f64 {
        self.rate_ema_hz
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LIFParams {
    pub tau_mem: f64,
    pub v_rest: f64,
    pub v_threshold: f64,
    pub v_reset: f64,
    pub refractory_steps: i32,
    pub synaptic_gain: f64,
    pub input_gain: f64,
    pub substeps: usize,
}

impl Default for LIFParams {
    fn default() -> Self {
        Self {
            tau_mem: 0.02,
            v_rest: 0.0,
            v_threshold: 1.0,
            v_reset: 0.0,
            refractory_steps: 2,
            synaptic_gain: 1.0,
            input_gain: 100.0,
            substeps: 16,
        }
    }
}

pub struct LIFNetwork {
    n: usize,
    weights: CsrMatrix,
    sensory_idx: Vec<usize>,
    params: LIFParams,
    inv_tau_mem: Vec<f64>,

    v: Vec<f64>,
    refractory: Vec<i32>,
    active_spikes: Vec<usize>,
    next_spikes: Vec<usize>,
    frame_spikes: Vec<bool>,
    syn_input: Vec<f64>,
    last_spike_count: usize,

    motor_pools: Vec<Vec<usize>>,
    motor_activity: Vec<f64>,
    motor_ema_alpha: f64,
}

impl LIFNetwork {
    pub fn new(
        weights: CsrMatrix,
        sensory_idx: Vec<usize>,
        motor_idx: Vec<usize>,
        params: LIFParams,
    ) -> Self {
        let n = weights.n;
        let n_motor = motor_idx.len();
        let motor_pools = motor_idx.iter().map(|&idx| vec![idx]).collect();
        let inv_tau = 1.0 / params.tau_mem.max(1e-4);
        Self {
            n,
            weights,
            sensory_idx,
            params,
            inv_tau_mem: vec![inv_tau; n],
            v: vec![params.v_rest; n],
            refractory: vec![0; n],
            active_spikes: Vec::with_capacity(n / 8 + 1),
            next_spikes: Vec::with_capacity(n / 8 + 1),
            frame_spikes: vec![false; n],
            syn_input: vec![0.0; n],
            last_spike_count: 0,
            motor_pools,
            motor_activity: vec![0.0; n_motor],
            motor_ema_alpha: 0.3,
        }
    }

    /// Configure a subset of interneurons as slow-decay working-memory units
    /// (e.g. `tau_mem = 0.35..0.50 s`) so string-starter or threat cues persist across hits.
    pub fn set_working_memory_neurons(&mut self, indices: &[usize], slow_tau_mem: f64) {
        if !slow_tau_mem.is_finite() || slow_tau_mem <= 0.0 {
            return;
        }
        let inv_tau = 1.0 / slow_tau_mem;
        for &idx in indices {
            if idx < self.n {
                self.inv_tau_mem[idx] = inv_tau;
            }
        }
    }

    /// Replace single-neuron motor readouts with population spike-count pools
    /// (e.g. 8–20 descending neurons per action) for frame-tight execution.
    pub fn set_motor_pools(&mut self, pools: Vec<Vec<usize>>) {
        if pools.is_empty() {
            return;
        }
        self.motor_activity = vec![0.0; pools.len()];
        self.motor_pools = pools;
        self.motor_ema_alpha = 0.65;
    }

    /// Reset membrane voltages, refractory counters, and motor EMA while preserving synaptic weights.
    pub fn reset_state(&mut self) {
        self.v.fill(self.params.v_rest);
        self.refractory.fill(0);
        self.active_spikes.clear();
        self.next_spikes.clear();
        self.frame_spikes.fill(false);
        self.syn_input.fill(0.0);
        self.last_spike_count = 0;
        self.motor_activity.fill(0.0);
    }

    pub fn step(&mut self, dt: f64, external_input: Option<&[f64]>) -> &[bool] {
        let p = self.params;
        let substeps = p.substeps.max(1);
        let sub_dt = dt / substeps as f64;

        self.frame_spikes.fill(false);
        let mut total_spikes = 0usize;

        for _ in 0..substeps {
            let has_syn = !self.active_spikes.is_empty();
            if has_syn {
                self.syn_input.fill(0.0);
                for &pre in &self.active_spikes {
                    let (cols, vals) = self.weights.row(pre);
                    for (&post, &w) in cols.iter().zip(vals.iter()) {
                        self.syn_input[post] += w * p.synaptic_gain;
                    }
                }
            }

            self.next_spikes.clear();

            for i in 0..self.n {
                let not_refractory = self.refractory[i] <= 0;
                if self.refractory[i] > 0 {
                    self.refractory[i] -= 1;
                }
                if not_refractory {
                    let mut v = self.v[i];
                    if has_syn {
                        v += self.syn_input[i];
                    }
                    let drive = match external_input {
                        Some(ext) if i < ext.len() => ext[i] * p.input_gain,
                        _ => 0.0,
                    };
                    v += (-(v - p.v_rest) * self.inv_tau_mem[i] + drive) * sub_dt;

                    if v >= p.v_threshold {
                        self.v[i] = p.v_reset;
                        self.refractory[i] = p.refractory_steps;
                        self.frame_spikes[i] = true;
                        self.next_spikes.push(i);
                        total_spikes += 1;
                    } else {
                        self.v[i] = v;
                    }
                }
            }

            std::mem::swap(&mut self.active_spikes, &mut self.next_spikes);
        }

        self.last_spike_count = total_spikes;

        for (m, pool) in self.motor_pools.iter().enumerate() {
            let s = if pool.is_empty() {
                0.0
            } else {
                let hits = pool
                    .iter()
                    .filter(|&&idx| idx < self.n && self.frame_spikes[idx])
                    .count();
                hits as f64 / pool.len() as f64
            };
            self.motor_activity[m] =
                self.motor_ema_alpha * s + (1.0 - self.motor_ema_alpha) * self.motor_activity[m];
        }

        &self.frame_spikes
    }

    pub fn last_spike_count(&self) -> usize {
        self.last_spike_count
    }

    pub fn mean_firing_rate_hz(&self, dt: f64) -> f64 {
        if self.n == 0 || dt <= 0.0 {
            return 0.0;
        }
        self.last_spike_count as f64 / (self.n as f64 * dt)
    }

    pub fn inject_sensory(&self, values: &[f64]) -> Vec<f64> {
        let mut ext = vec![0.0; self.n];
        for (&idx, &val) in self.sensory_idx.iter().zip(values.iter()) {
            if idx < self.n {
                ext[idx] = val;
            }
        }
        ext
    }

    pub fn reward_pulse(&self, reward_idx: &[usize], magnitude: f64, ext: &mut [f64]) {
        for &idx in reward_idx {
            if idx < ext.len() {
                ext[idx] += magnitude;
            }
        }
    }

    pub fn read_motor(&self) -> &[f64] {
        &self.motor_activity
    }

    pub fn n_neurons(&self) -> usize {
        self.n
    }

    pub fn weights(&self) -> &CsrMatrix {
        &self.weights
    }

    pub fn weights_mut(&mut self) -> &mut CsrMatrix {
        &mut self.weights
    }

    pub fn params(&self) -> LIFParams {
        self.params
    }

    pub fn params_mut(&mut self) -> &mut LIFParams {
        &mut self.params
    }

    pub fn last_frame_spikes(&self) -> &[bool] {
        &self.frame_spikes
    }
}

#[derive(Debug, Clone)]
pub struct ImpulseTrialStats {
    pub mean_rate_hz: f64,
    pub decay_rate_hz: f64,
    pub dn_left_spikes: usize,
    pub dn_right_spikes: usize,
    pub asymmetry: f64,
    pub top_dn_types: Vec<(String, String, usize)>,
}

#[derive(Debug, Clone)]
pub struct ImpulseResponseReport {
    pub left_lc_count: usize,
    pub right_lc_count: usize,
    pub left_dn_count: usize,
    pub right_dn_count: usize,
    pub left_stim: ImpulseTrialStats,
    pub right_stim: ImpulseTrialStats,
    pub asymmetry_shift: f64,
    pub passed: bool,
}

fn run_impulse_trial(
    conn: &Connectome,
    params: LIFParams,
    stim_idx: &[usize],
    dn_left: &[usize],
    dn_right: &[usize],
    frames: usize,
    stimulus_strength: f64,
) -> ImpulseTrialStats {
    let dt = 1.0 / 60.0;
    let mut net = LIFNetwork::new(conn.weights.clone(), stim_idx.to_vec(), Vec::new(), params);
    let ext = net.inject_sensory(&vec![stimulus_strength; stim_idx.len()]);

    let mut rate_sum = 0.0;
    let mut dn_left_spikes = 0usize;
    let mut dn_right_spikes = 0usize;
    let mut per_dn_counts: Vec<(usize, usize)> = dn_left
        .iter()
        .chain(dn_right.iter())
        .map(|&idx| (idx, 0usize))
        .collect();

    for _ in 0..frames {
        let spiked = net.step(dt, Some(&ext));
        for &idx in dn_left {
            if spiked[idx] {
                dn_left_spikes += 1;
            }
        }
        for &idx in dn_right {
            if spiked[idx] {
                dn_right_spikes += 1;
            }
        }
        for (idx, count) in &mut per_dn_counts {
            if spiked[*idx] {
                *count += 1;
            }
        }
        rate_sum += net.mean_firing_rate_hz(dt);
    }

    let decay_frames = 15usize;
    let mut decay_tail_sum = 0.0;
    for f in 0..decay_frames {
        net.step(dt, None);
        if f >= decay_frames - 5 {
            decay_tail_sum += net.mean_firing_rate_hz(dt);
        }
    }

    let dn_l_rate = dn_left_spikes as f64 / dn_left.len().max(1) as f64;
    let dn_r_rate = dn_right_spikes as f64 / dn_right.len().max(1) as f64;
    let total_dn_rate = dn_l_rate + dn_r_rate;
    let asymmetry = if total_dn_rate > 0.0 {
        (dn_l_rate - dn_r_rate) / total_dn_rate
    } else {
        0.0
    };

    per_dn_counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    let top_dn_types = per_dn_counts
        .into_iter()
        .filter(|&(_, c)| c > 0)
        .take(5)
        .map(|(idx, c)| (conn.types[idx].clone(), conn.sides[idx].clone(), c))
        .collect();

    ImpulseTrialStats {
        mean_rate_hz: rate_sum / frames.max(1) as f64,
        decay_rate_hz: decay_tail_sum / 5.0,
        dn_left_spikes,
        dn_right_spikes,
        asymmetry,
        top_dn_types,
    }
}

/// Offline biological impulse-response check: stimulate left vs. right `LC*` visual
/// neurons independently and verify non-seizing firing rates plus measurable L/R `DN*` asymmetry.
pub fn validate_lc_dn_impulse(
    conn: &Connectome,
    params: LIFParams,
    frames: usize,
    stimulus_strength: f64,
) -> Result<ImpulseResponseReport, String> {
    let mut left_lc = conn.indices_for_types(&["LC4", "LC6", "LC10", "LC16", "LPLC"], Some("L"));
    let mut right_lc = conn.indices_for_types(&["LC4", "LC6", "LC10", "LC16", "LPLC"], Some("R"));
    if left_lc.is_empty() || right_lc.is_empty() {
        left_lc = conn.indices_for_types(&["LC"], Some("L"));
        right_lc = conn.indices_for_types(&["LC"], Some("R"));
    }
    if left_lc.is_empty() || right_lc.is_empty() {
        return Err(format!(
            "Need both left and right LC* neurons with 'side' column (found L={}, R={})",
            left_lc.len(),
            right_lc.len()
        ));
    }

    let left_dn = conn.indices_for_types(&["DN", "MDN"], Some("L"));
    let right_dn = conn.indices_for_types(&["DN", "MDN"], Some("R"));
    if left_dn.is_empty() || right_dn.is_empty() {
        return Err(format!(
            "Need both left and right DN*/MDN neurons with 'side' column (found L={}, R={})",
            left_dn.len(),
            right_dn.len()
        ));
    }

    let left_stim = run_impulse_trial(
        conn,
        params,
        &left_lc,
        &left_dn,
        &right_dn,
        frames,
        stimulus_strength,
    );
    let right_stim = run_impulse_trial(
        conn,
        params,
        &right_lc,
        &left_dn,
        &right_dn,
        frames,
        stimulus_strength,
    );

    let asymmetry_shift = left_stim.asymmetry - right_stim.asymmetry;
    let both_active = (left_stim.dn_left_spikes + left_stim.dn_right_spikes) > 0
        && (right_stim.dn_left_spikes + right_stim.dn_right_spikes) > 0;
    let healthy_rates = left_stim.mean_rate_hz > 0.0
        && left_stim.mean_rate_hz <= 80.0
        && right_stim.mean_rate_hz > 0.0
        && right_stim.mean_rate_hz <= 80.0;
    let clean_decay = left_stim.decay_rate_hz < 5.0 && right_stim.decay_rate_hz < 5.0;
    let ipsilateral = left_stim.asymmetry > 0.0 && right_stim.asymmetry < 0.0;
    let passed =
        both_active && healthy_rates && clean_decay && ipsilateral && asymmetry_shift >= 0.10;

    Ok(ImpulseResponseReport {
        left_lc_count: left_lc.len(),
        right_lc_count: right_lc.len(),
        left_dn_count: left_dn.len(),
        right_dn_count: right_dn.len(),
        left_stim,
        right_stim,
        asymmetry_shift,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connectome::build_synthetic_connectome;

    #[test]
    fn test_refractory_blocks_exact_number_of_substeps() {
        let w = CsrMatrix::empty(1);
        let params = LIFParams {
            refractory_steps: 2,
            substeps: 1,
            input_gain: 200.0,
            tau_mem: 0.02,
            ..Default::default()
        };
        let mut net = LIFNetwork::new(w, vec![0], vec![0], params);
        let ext = [2.0];
        let fired: Vec<bool> = (0..4)
            .map(|_| net.step(1.0 / 60.0, Some(&ext))[0])
            .collect();
        assert_eq!(fired, vec![true, false, false, true]);
    }

    #[test]
    fn test_substepping_propagates_multi_hop_within_frame() {
        let w = CsrMatrix::new(3, &[(0, 1, 1.5), (1, 2, 1.5)]);
        let params = LIFParams {
            substeps: 16,
            input_gain: 150.0,
            synaptic_gain: 1.0,
            tau_mem: 0.02,
            ..Default::default()
        };
        let mut net = LIFNetwork::new(w, vec![0], vec![2], params);
        let ext = net.inject_sensory(&[2.0]);
        let spiked = net.step(1.0 / 60.0, Some(&ext));
        assert!(spiked[0] && spiked[1] && spiked[2]);
        assert!(net.mean_firing_rate_hz(1.0 / 60.0) > 0.0);
    }

    #[test]
    fn test_default_params_and_zero_firing_rate() {
        let params = LIFParams::default();
        assert_eq!(params.substeps, 16);
        let mut net = LIFNetwork::new(CsrMatrix::empty(4), vec![0], vec![3], params);
        let spiked = net.step(1.0 / 60.0, None);
        assert!(spiked.iter().all(|&s| !s));
        assert_eq!(net.mean_firing_rate_hz(1.0 / 60.0), 0.0);
        assert_eq!(net.mean_firing_rate_hz(0.0), 0.0);
    }

    #[test]
    fn test_scattered_sensory_and_reward_indices() {
        let s_idx = vec![1, 7, 15];
        let r_idx = vec![2, 9];
        let m_idx = vec![4, 12, 18, 19, 20, 21, 22, 23];
        let net = LIFNetwork::new(
            CsrMatrix::empty(25),
            s_idx.clone(),
            m_idx,
            LIFParams::default(),
        );
        let mut ext = net.inject_sensory(&[1.0, 2.0, 3.0]);
        net.reward_pulse(&r_idx, -1.5, &mut ext);
        assert_eq!(ext[1], 1.0);
        assert_eq!(ext[7], 2.0);
        assert_eq!(ext[15], 3.0);
        assert_eq!(ext[2], -1.5);
        assert_eq!(ext[9], -1.5);
    }

    #[test]
    fn test_synthetic_connectome_stays_in_healthy_firing_band_and_decays() {
        let conn = build_synthetic_connectome(2000, 40_000, 100, 8, 10, 0.3, 0).unwrap();
        let s_idx = conn.indices_for_type_prefix("SENSORY");
        let m_idx = conn.indices_for_type_prefix("MOTOR");
        let n_s = s_idx.len();
        let mut net = LIFNetwork::new(conn.weights, s_idx, m_idx, LIFParams::default());

        let dt = 1.0 / 60.0;
        let ext = net.inject_sensory(&vec![1.5; n_s]);
        let mut rate_sum = 0.0;
        for _ in 0..30 {
            net.step(dt, Some(&ext));
            rate_sum += net.mean_firing_rate_hz(dt);
        }
        let mean_hz = rate_sum / 30.0;
        assert!(
            (3.0..=60.0).contains(&mean_hz),
            "Expected healthy firing rate, got {mean_hz:.2} Hz"
        );

        for _ in 0..15 {
            net.step(dt, None);
        }
        assert!(net.mean_firing_rate_hz(dt) < 5.0);
    }

    #[test]
    fn test_validate_lc_dn_impulse_detects_bilateral_asymmetry() {
        use std::fs;

        let dir =
            std::env::temp_dir().join(format!("flybrain_tekken_impulse_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");

        // Bilateral mini-connectome: LC4(L) -> DNa01(L) excitatory + GABA cross-inhibition to R,
        // and mirror-symmetric LC4(R) -> DNa01(R).
        let mut n_csv = String::from("id,type,nt_type,side\n");
        n_csv.push_str("1,LC4,ACH,L\n2,LC6,ACH,L\n3,LC4,ACH,R\n4,LC6,ACH,R\n");
        n_csv.push_str("5,PVLP01,GABA,L\n6,PVLP01,GABA,R\n");
        n_csv.push_str("10,DNa01,ACH,L\n11,DNa01,ACH,R\n12,DNp01,ACH,L\n13,DNp01,ACH,R\n");
        n_csv.push_str("14,DNa02,ACH,L\n15,DNa02,ACH,R\n16,DNp09,ACH,L\n17,MDN,ACH,R\n");
        fs::write(&neurons, n_csv).unwrap();

        let s_csv = "\
pre_id,post_id,weight
1,10,120
2,12,120
1,5,100
5,11,80
3,11,120
4,13,120
3,6,100
6,10,80
";
        fs::write(&synapses, s_csv).unwrap();

        let conn = crate::connectome::load_from_csv(
            &neurons,
            &synapses,
            None,
            crate::connectome::NormalizeMode::Log1pRow,
        )
        .unwrap();
        let pools = conn.resolve_pools().unwrap();
        assert_eq!(pools.sensory.len(), 4);
        assert_eq!(pools.motor.len(), 8);

        let params = LIFParams {
            synaptic_gain: 1.5,
            ..LIFParams::default()
        };
        let report = validate_lc_dn_impulse(&conn, params, 20, 2.0).unwrap();
        assert!(report.passed, "report: {report:?}");
        assert!(report.left_stim.asymmetry > 0.5);
        assert!(report.right_stim.asymmetry < -0.5);
        assert!(report.asymmetry_shift > 1.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_validate_lc_dn_impulse_fails_on_crossed_wiring_and_seizure() {
        use std::fs;

        let dir = std::env::temp_dir().join(format!(
            "flybrain_tekken_impulse_fail_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");

        // Crossed wiring: LC4(L) drives DNa01(R) and LC4(R) drives DNa01(L) -> must FAIL ipsilateral check.
        fs::write(
            &neurons,
            "id,type,nt_type,side\n1,LC4,ACH,L\n2,LC4,ACH,R\n3,DNa01,ACH,L\n4,DNa01,ACH,R\n",
        )
        .unwrap();
        fs::write(&synapses, "pre_id,post_id,weight\n1,4,150\n2,3,150\n").unwrap();

        let conn = crate::connectome::load_from_csv(
            &neurons,
            &synapses,
            None,
            crate::connectome::NormalizeMode::Log1pRow,
        )
        .unwrap();
        let params = LIFParams {
            synaptic_gain: 1.5,
            ..LIFParams::default()
        };
        let crossed = validate_lc_dn_impulse(&conn, params, 20, 2.0).unwrap();
        assert!(
            !crossed.passed,
            "crossed L->R / R->L wiring must fail ipsilateral validation: {crossed:?}"
        );

        // Self-sustaining excitatory seizure ring (5 -> 6 -> 7 -> 5, length > refractory_steps) must FAIL decay check.
        let mut n_csv = String::from("id,type,nt_type,side\n1,LC4,ACH,L\n2,LC4,ACH,R\n3,DNa01,ACH,L\n4,DNa01,ACH,R\n5,INTER,ACH,L\n6,INTER,ACH,L\n7,INTER,ACH,L\n");
        for i in 8..=40 {
            n_csv.push_str(&format!("{i},INTER,ACH,L\n"));
        }
        fs::write(&neurons, n_csv).unwrap();
        fs::write(
            &synapses,
            "pre_id,post_id,weight\n1,3,150\n2,4,150\n1,5,150\n5,6,150\n6,7,150\n7,5,150\n",
        )
        .unwrap();
        let seize_conn = crate::connectome::load_from_csv(
            &neurons,
            &synapses,
            None,
            crate::connectome::NormalizeMode::Log1pRow,
        )
        .unwrap();
        let seize_params = LIFParams {
            synaptic_gain: 2.5,
            ..LIFParams::default()
        };
        let seized = validate_lc_dn_impulse(&seize_conn, seize_params, 20, 2.0).unwrap();
        assert!(
            seized.left_stim.decay_rate_hz >= 5.0 && !seized.passed,
            "self-sustaining seizure after stimulus stops must fail validation: {seized:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_working_memory_interneurons_retain_depolarization_and_motor_pools_readout() {
        // 0: fast neuron (20 ms), 1: working-memory neuron (400 ms), 2 & 3: motor pool
        let w = CsrMatrix::empty(4);
        let mut net = LIFNetwork::new(w, vec![0, 1], vec![2], LIFParams::default());
        net.set_working_memory_neurons(&[1], 0.40);
        net.set_motor_pools(vec![vec![2, 3]]);

        // Sub-threshold drive to both 0 and 1, then silence for 6 frames (100 ms)
        let ext = [0.6, 0.6, 0.0, 0.0];
        net.step(1.0 / 60.0, Some(&ext));
        for _ in 0..6 {
            net.step(1.0 / 60.0, None);
        }
        assert!(
            net.v[1] > net.v[0] + 0.002,
            "Slow working-memory neuron should retain depolarization longer (v_wm={}, v_fast={})",
            net.v[1],
            net.v[0]
        );

        // Drive both neurons in the motor pool to spike -> population readout > 0.6
        let fire_pool = [0.0, 0.0, 5.0, 5.0];
        net.step(1.0 / 60.0, Some(&fire_pool));
        assert!(net.read_motor()[0] >= 0.6);
    }
}
