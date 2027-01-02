use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::connectome::{Connectome, CsrMatrix};

/// Hyperparameters for three-factor Reward-Modulated STDP (R-STDP) restricted to
/// Mushroom Body (`KC -> MBON`) synapses (or `INTER -> MOTOR` on synthetic scaffolds).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PlasticityConfig {
    /// Slow persistent learning rate scaling `reward_delta * eligibility`.
    pub learning_rate: f64,
    /// Fast match-local learning rate for within-set opponent adaptation (First-to-3/First-to-5).
    pub fast_learning_rate: f64,
    /// STDP spike-trace decay constant (seconds).
    pub tau_stdp: f64,
    /// Eligibility trace decay constant (seconds), bridging action to delayed HP reward.
    pub tau_eligibility: f64,
    /// Fast match-local weight offset decay constant (seconds) back toward 0.
    pub tau_fast: f64,
    /// Soft homeostatic weight-decay rate (1/s) pulling slow weights toward `w_prior`
    /// (`w += -lambda * dt * (w - w_prior)`, biological KL regularization).
    pub homeostatic_lambda: f64,
    /// Maximum magnitude of fast match-local offset as a fraction of the synapse's weight ceiling.
    pub max_fast_fraction: f64,
    /// LTP amplitude when post spikes shortly after pre.
    pub a_plus: f64,
    /// LTD amplitude when pre spikes shortly after post.
    pub a_minus: f64,
    /// Upper multiplier relative to each synapse's initial magnitude (prevents runaway weights).
    pub max_weight_scale: f64,
    /// Minimum magnitude ceiling floor for small initial weights.
    pub min_weight_ceiling: f64,
}

impl Default for PlasticityConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.05,
            fast_learning_rate: 0.15,
            tau_stdp: 0.04,
            tau_eligibility: 1.5,
            tau_fast: 12.0,
            homeostatic_lambda: 0.02,
            max_fast_fraction: 0.35,
            a_plus: 1.0,
            a_minus: 0.8,
            max_weight_scale: 2.5,
            min_weight_ceiling: 0.05,
        }
    }
}

/// Configuration for balanced, anti-stall dopamine reward shaping.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DopamineConfig {
    /// Positive dopamine pulse when opponent HP drops significantly.
    pub damage_dealt_reward: f64,
    /// Negative dopamine magnitude when bot HP drops significantly (slightly below dealt reward
    /// to avoid reinforcing passive turtling).
    pub damage_taken_penalty: f64,
    /// Minimum smoothed HP drop required to trigger a combat damage pulse.
    pub hp_delta_threshold: f64,
    /// Neutral time without HP change (seconds, typically 5–8 s) before stagnation drip begins.
    pub stagnation_window_secs: f64,
    /// Negative dopamine drip per second once stagnant.
    pub stagnation_penalty_per_sec: f64,
    /// Negative dopamine pulse when a round ends in timeout without a KO.
    pub timeout_penalty: f64,
}

impl Default for DopamineConfig {
    fn default() -> Self {
        Self {
            damage_dealt_reward: 1.6,
            damage_taken_penalty: 1.4,
            hp_delta_threshold: 0.02,
            stagnation_window_secs: 6.0,
            stagnation_penalty_per_sec: 0.12,
            timeout_penalty: 1.0,
        }
    }
}

/// Stateful dopamine reward shaper adding anti-stalling negative drip and timeout penalties
/// on top of balanced HP-delta combat signals.
#[derive(Debug, Clone)]
pub struct DopamineShaper {
    config: DopamineConfig,
    seconds_since_hp_change: f64,
    stagnation_active: bool,
    stagnation_frames: u64,
    timeout_events: u64,
}

impl DopamineShaper {
    pub fn new(config: DopamineConfig) -> Self {
        Self {
            config,
            seconds_since_hp_change: 0.0,
            stagnation_active: false,
            stagnation_frames: 0,
            timeout_events: 0,
        }
    }

    pub fn reset_round(&mut self) {
        self.seconds_since_hp_change = 0.0;
        self.stagnation_active = false;
    }

    pub fn stagnation_active(&self) -> bool {
        self.stagnation_active
    }

    pub fn seconds_since_hp_change(&self) -> f64 {
        self.seconds_since_hp_change
    }

    pub fn stagnation_frames(&self) -> u64 {
        self.stagnation_frames
    }

    pub fn timeout_events(&self) -> u64 {
        self.timeout_events
    }

    /// Compute the scalar dopamine signal for the current frame.
    pub fn step(
        &mut self,
        self_hp_delta: f64,
        opp_hp_delta: f64,
        dt: f64,
        round_timed_out: bool,
    ) -> f64 {
        let thresh = self.config.hp_delta_threshold.max(1e-4);
        let took_damage = self_hp_delta < -thresh;
        let dealt_damage = opp_hp_delta < -thresh;
        // Large upward HP jump indicates a round reset in live Tekken 8.
        let round_reset_jump = self_hp_delta > 0.25 || opp_hp_delta > 0.25;

        if took_damage || dealt_damage || round_reset_jump {
            self.seconds_since_hp_change = 0.0;
            self.stagnation_active = false;
        } else if dt > 0.0 && dt.is_finite() {
            self.seconds_since_hp_change += dt;
        }

        let mut reward = 0.0;
        if dealt_damage {
            reward += self.config.damage_dealt_reward;
        }
        if took_damage {
            reward -= self.config.damage_taken_penalty;
        }

        if self.config.stagnation_window_secs > 0.0
            && self.seconds_since_hp_change >= self.config.stagnation_window_secs
            && dt > 0.0
            && dt.is_finite()
        {
            self.stagnation_active = true;
            self.stagnation_frames += 1;
            reward -= self.config.stagnation_penalty_per_sec.max(0.0) * dt;
        }

        if round_timed_out {
            self.timeout_events += 1;
            reward -= self.config.timeout_penalty.max(0.0);
            self.reset_round();
        }

        reward
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlasticityStats {
    pub plastic_synapses: usize,
    pub total_reward_updates: u64,
    pub cumulative_reward: f64,
    pub mean_abs_delta: f64,
    pub mean_abs_fast_offset: f64,
    pub mean_abs_prior_delta: f64,
    pub mean_eligibility: f64,
    pub stagnation_active: bool,
    pub stagnation_frames: u64,
}

#[derive(Debug, Clone)]
pub struct PlasticSynapseRef {
    pub pre: usize,
    pub post: usize,
    pub csr_pos: usize,
    pub initial_weight: f64,
}

#[derive(Debug, Clone)]
struct PlasticSynapse {
    pre: usize,
    post: usize,
    csr_pos: usize,
    initial_weight: f64,
    prior_weight: f64,
    slow_weight: f64,
    fast_offset: f64,
    eligibility: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PlasticityCheckpoint {
    pub version: u32,
    pub n_neurons: usize,
    pub total_nnz: usize,
    pub label: String,
    pub cumulative_reward: f64,
    pub total_reward_updates: u64,
    pub entries: Vec<(usize, f64)>,
    #[serde(default)]
    pub prior_entries: Vec<(usize, f64)>,
}

#[inline]
fn clamp_dale(initial_weight: f64, candidate: f64, max_scale: f64, min_ceil: f64) -> f64 {
    if initial_weight >= 0.0 {
        let cap = (initial_weight * max_scale).max(min_ceil);
        candidate.clamp(0.0, cap)
    } else {
        let floor = (initial_weight * max_scale).min(-min_ceil);
        candidate.clamp(floor, 0.0)
    }
}

#[inline]
fn weight_ceiling(initial_weight: f64, max_scale: f64, min_ceil: f64) -> f64 {
    (initial_weight.abs() * max_scale).max(min_ceil)
}

/// Three-factor two-timescale R-STDP engine operating strictly on a designated plastic synapse
/// subset (`KC -> MBON` in MaleCNS/FlyWire, or `INTER -> MOTOR` on synthetic connectomes).
///
/// Combines:
/// - Slow persistent weights (`slow_weight`) with optional soft homeostatic pull toward an
///   imitation prior (`prior_weight`, biological KL regularization), and
/// - Fast match-local offsets (`fast_offset`) that adapt rapidly within a First-to-3/5 set
///   and decay gently back toward 0.
pub struct PlasticityEngine {
    config: PlasticityConfig,
    n_neurons: usize,
    total_nnz: usize,
    label: String,
    synapses: Vec<PlasticSynapse>,
    pre_trace: Vec<f64>,
    post_trace: Vec<f64>,
    total_reward_updates: u64,
    cumulative_reward: f64,
    mean_abs_delta: f64,
    mean_abs_fast_offset: f64,
    mean_abs_prior_delta: f64,
    mean_eligibility: f64,
}

impl PlasticityEngine {
    /// Discover plastic synapses from `conn` (`KC -> MBON` if present, otherwise `INTER -> MOTOR`).
    pub fn from_connectome(conn: &Connectome, config: PlasticityConfig) -> Self {
        let n = conn.n_neurons();
        let mut is_kc = vec![false; n];
        let mut is_mbon = vec![false; n];
        let mut has_kc = false;
        let mut has_mbon = false;

        for (i, t) in conn.types.iter().enumerate() {
            if t.starts_with("KC") {
                is_kc[i] = true;
                has_kc = true;
            } else if t.starts_with("MBON") {
                is_mbon[i] = true;
                has_mbon = true;
            }
        }

        let (label, synapses) = if has_kc && has_mbon {
            let mut list = Vec::new();
            for pre in 0..n {
                if !is_kc[pre] {
                    continue;
                }
                let start = conn.weights.indptr[pre];
                let end = conn.weights.indptr[pre + 1];
                for pos in start..end {
                    let post = conn.weights.indices[pos];
                    if is_mbon[post] {
                        let w0 = conn.weights.weights[pos];
                        list.push(PlasticSynapse {
                            pre,
                            post,
                            csr_pos: pos,
                            initial_weight: w0,
                            prior_weight: w0,
                            slow_weight: w0,
                            fast_offset: 0.0,
                            eligibility: 0.0,
                        });
                    }
                }
            }
            ("KC->MBON".to_string(), list)
        } else {
            let mut is_inter = vec![false; n];
            let mut is_motor = vec![false; n];
            for (i, t) in conn.types.iter().enumerate() {
                if t.starts_with("INTER") {
                    is_inter[i] = true;
                } else if t.starts_with("MOTOR") || t.starts_with("DN") || t.starts_with("MDN") {
                    is_motor[i] = true;
                }
            }
            let mut list = Vec::new();
            for pre in 0..n {
                if !is_inter[pre] {
                    continue;
                }
                let start = conn.weights.indptr[pre];
                let end = conn.weights.indptr[pre + 1];
                for pos in start..end {
                    let post = conn.weights.indices[pos];
                    if is_motor[post] {
                        let w0 = conn.weights.weights[pos];
                        list.push(PlasticSynapse {
                            pre,
                            post,
                            csr_pos: pos,
                            initial_weight: w0,
                            prior_weight: w0,
                            slow_weight: w0,
                            fast_offset: 0.0,
                            eligibility: 0.0,
                        });
                    }
                }
            }
            ("INTER->MOTOR".to_string(), list)
        };

        Self {
            config,
            n_neurons: n,
            total_nnz: conn.weights.nnz(),
            label,
            synapses,
            pre_trace: vec![0.0; n],
            post_trace: vec![0.0; n],
            total_reward_updates: 0,
            cumulative_reward: 0.0,
            mean_abs_delta: 0.0,
            mean_abs_fast_offset: 0.0,
            mean_abs_prior_delta: 0.0,
            mean_eligibility: 0.0,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn plastic_synapse_count(&self) -> usize {
        self.synapses.len()
    }

    pub fn config(&self) -> PlasticityConfig {
        self.config
    }

    pub fn set_learning_rate(&mut self, lr: f64) {
        if lr.is_finite() && lr >= 0.0 {
            self.config.learning_rate = lr;
        }
    }

    pub fn set_fast_learning_rate(&mut self, fast_lr: f64) {
        if fast_lr.is_finite() && fast_lr >= 0.0 {
            self.config.fast_learning_rate = fast_lr;
        }
    }

    pub fn set_homeostatic_lambda(&mut self, lambda: f64) {
        if lambda.is_finite() && lambda >= 0.0 {
            self.config.homeostatic_lambda = lambda;
        }
    }

    /// Snapshot the current plastic synapse CSR weights as both `prior_weight` (`w_prior`)
    /// and `slow_weight`, clearing match-local fast offsets. Used after offline `--imitate`.
    pub fn commit_current_weights_as_prior(&mut self, weights: &CsrMatrix) {
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);
        for syn in &mut self.synapses {
            if syn.csr_pos < weights.weights.len() {
                let clamped = clamp_dale(
                    syn.initial_weight,
                    weights.weights[syn.csr_pos],
                    max_scale,
                    min_ceil,
                );
                syn.prior_weight = clamped;
                syn.slow_weight = clamped;
                syn.fast_offset = 0.0;
            }
        }
        self.recompute_weight_stats(weights);
    }

    /// Reset fast match-local offsets (e.g. between sets or opponents) while preserving
    /// slow persistent weights and the imitation prior.
    pub fn reset_fast_weights(&mut self, weights: &mut CsrMatrix) {
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);
        for syn in &mut self.synapses {
            syn.fast_offset = 0.0;
            syn.eligibility = 0.0;
            if syn.csr_pos < weights.weights.len() {
                weights.weights[syn.csr_pos] =
                    clamp_dale(syn.initial_weight, syn.slow_weight, max_scale, min_ceil);
            }
        }
        self.recompute_weight_stats(weights);
    }

    /// Read-only list of plastic synapse endpoints and CSR positions (used by offline imitation).
    pub fn plastic_synapses(&self) -> Vec<PlasticSynapseRef> {
        self.synapses
            .iter()
            .map(|s| PlasticSynapseRef {
                pre: s.pre,
                post: s.post,
                csr_pos: s.csr_pos,
                initial_weight: s.initial_weight,
            })
            .collect()
    }

    /// Apply a bounded, Dale's-law-preserving supervised Hebbian step strictly to plastic
    /// synapses using per-post-neuron target drive (`post_teaching[post]`).
    pub fn apply_supervised_hebbian_step(
        &mut self,
        weights: &mut CsrMatrix,
        pre_spikes: &[bool],
        post_teaching: &[f64],
        learning_rate: f64,
    ) {
        if self.synapses.is_empty() || !learning_rate.is_finite() || learning_rate <= 0.0 {
            return;
        }
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);
        for syn in &mut self.synapses {
            let pre_active = syn.pre < pre_spikes.len() && pre_spikes[syn.pre];
            if !pre_active
                || syn.post >= post_teaching.len()
                || syn.csr_pos >= weights.weights.len()
            {
                continue;
            }
            let teach = post_teaching[syn.post];
            if !teach.is_finite() || teach.abs() <= 1e-6 {
                continue;
            }
            let delta = learning_rate * teach;
            let next_slow = if syn.initial_weight >= 0.0 {
                clamp_dale(
                    syn.initial_weight,
                    syn.slow_weight + delta,
                    max_scale,
                    min_ceil,
                )
            } else {
                // Strengthening inhibition pushes weight more negative when teach < 0,
                // weakening inhibition moves toward 0 when teach > 0.
                clamp_dale(
                    syn.initial_weight,
                    syn.slow_weight + delta,
                    max_scale,
                    min_ceil,
                )
            };
            syn.slow_weight = next_slow;
            syn.fast_offset = 0.0;
            weights.weights[syn.csr_pos] = next_slow;
        }
        self.recompute_weight_stats(weights);
    }

    pub fn stats(&self) -> PlasticityStats {
        PlasticityStats {
            plastic_synapses: self.synapses.len(),
            total_reward_updates: self.total_reward_updates,
            cumulative_reward: self.cumulative_reward,
            mean_abs_delta: self.mean_abs_delta,
            mean_abs_fast_offset: self.mean_abs_fast_offset,
            mean_abs_prior_delta: self.mean_abs_prior_delta,
            mean_eligibility: self.mean_eligibility,
            stagnation_active: false,
            stagnation_frames: 0,
        }
    }

    fn recompute_weight_stats(&mut self, weights: &CsrMatrix) {
        if self.synapses.is_empty() {
            self.mean_abs_delta = 0.0;
            self.mean_abs_fast_offset = 0.0;
            self.mean_abs_prior_delta = 0.0;
            return;
        }
        let mut delta_sum = 0.0;
        let mut fast_sum = 0.0;
        let mut prior_sum = 0.0;
        for syn in &self.synapses {
            if syn.csr_pos < weights.weights.len() {
                delta_sum += (weights.weights[syn.csr_pos] - syn.initial_weight).abs();
            }
            fast_sum += syn.fast_offset.abs();
            prior_sum += (syn.slow_weight - syn.prior_weight).abs();
        }
        let denom = self.synapses.len() as f64;
        self.mean_abs_delta = delta_sum / denom;
        self.mean_abs_fast_offset = fast_sum / denom;
        self.mean_abs_prior_delta = prior_sum / denom;
    }

    /// Update STDP spike traces, eligibility traces, soft homeostatic pull toward `w_prior`,
    /// and (when `reward_delta != 0`) apply bounded Dale's-law-preserving slow + fast
    /// two-timescale weight updates strictly to plastic synapses.
    pub fn update_frame(
        &mut self,
        weights: &mut CsrMatrix,
        frame_spikes: &[bool],
        reward_delta: f64,
        dt: f64,
    ) {
        if self.synapses.is_empty() || dt <= 0.0 {
            return;
        }

        let stdp_decay = (-dt / self.config.tau_stdp.max(1e-4)).exp();
        let elig_decay = (-dt / self.config.tau_eligibility.max(1e-4)).exp();
        let fast_decay = (-dt / self.config.tau_fast.max(1e-4)).exp();
        let homeo_pull = (self.config.homeostatic_lambda.max(0.0) * dt).min(1.0);
        let n = self.n_neurons.min(frame_spikes.len());

        // Decay traces first so coincidence within this frame uses recent pre-history
        for i in 0..n {
            self.pre_trace[i] *= stdp_decay;
            self.post_trace[i] *= stdp_decay;
        }

        let apply_reward = reward_delta.is_finite() && reward_delta.abs() > 1e-6;
        if apply_reward {
            self.cumulative_reward += reward_delta;
            self.total_reward_updates += 1;
        }

        let lr = self.config.learning_rate.max(0.0);
        let fast_lr = self.config.fast_learning_rate.max(0.0);
        let max_fast_frac = self.config.max_fast_fraction.clamp(0.0, 1.0);
        let a_plus = self.config.a_plus;
        let a_minus = self.config.a_minus;
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);

        let mut elig_sum = 0.0f64;
        let mut delta_sum = 0.0f64;
        let mut fast_sum = 0.0f64;
        let mut prior_sum = 0.0f64;

        for syn in &mut self.synapses {
            let pre_spiked = syn.pre < n && frame_spikes[syn.pre];
            let post_spiked = syn.post < n && frame_spikes[syn.post];

            let mut e = syn.eligibility * elig_decay;
            if post_spiked {
                // Pre recently fired (or fired in same frame) -> causal potentiation eligibility
                let pre_hist = self.pre_trace[syn.pre] + if pre_spiked { 0.5 } else { 0.0 };
                if pre_hist > 0.0 {
                    e += a_plus * pre_hist;
                }
            }
            if pre_spiked && !post_spiked && self.post_trace[syn.post] > 0.0 {
                // Post fired before pre -> anti-causal depression eligibility
                e -= a_minus * self.post_trace[syn.post];
            }
            syn.eligibility = e.clamp(-5.0, 5.0);
            elig_sum += syn.eligibility.abs();

            // Fast match-local offset decays gently back toward 0
            syn.fast_offset *= fast_decay;

            // Soft homeostatic pull toward imitation/initial prior (biological KL regularization)
            if homeo_pull > 0.0 {
                syn.slow_weight += -homeo_pull * (syn.slow_weight - syn.prior_weight);
            }

            if apply_reward {
                let slow_step = lr * reward_delta * syn.eligibility;
                let fast_step = fast_lr * reward_delta * syn.eligibility;
                let fast_cap =
                    weight_ceiling(syn.initial_weight, max_scale, min_ceil) * max_fast_frac;

                if syn.initial_weight >= 0.0 {
                    syn.slow_weight = clamp_dale(
                        syn.initial_weight,
                        syn.slow_weight + slow_step,
                        max_scale,
                        min_ceil,
                    );
                    syn.fast_offset = (syn.fast_offset + fast_step).clamp(-fast_cap, fast_cap);
                } else {
                    // Positive reward + positive eligibility strengthens inhibition magnitude (-step)
                    syn.slow_weight = clamp_dale(
                        syn.initial_weight,
                        syn.slow_weight - slow_step,
                        max_scale,
                        min_ceil,
                    );
                    syn.fast_offset = (syn.fast_offset - fast_step).clamp(-fast_cap, fast_cap);
                }
            }

            if syn.csr_pos < weights.weights.len() {
                let effective = clamp_dale(
                    syn.initial_weight,
                    syn.slow_weight + syn.fast_offset,
                    max_scale,
                    min_ceil,
                );
                weights.weights[syn.csr_pos] = effective;
                delta_sum += (effective - syn.initial_weight).abs();
            }
            fast_sum += syn.fast_offset.abs();
            prior_sum += (syn.slow_weight - syn.prior_weight).abs();
        }

        // Now record current frame's spikes into traces for subsequent frames
        for (i, &spiked) in frame_spikes.iter().take(n).enumerate() {
            if spiked {
                self.pre_trace[i] = (self.pre_trace[i] + 1.0).min(4.0);
                self.post_trace[i] = (self.post_trace[i] + 1.0).min(4.0);
            }
        }

        let denom = self.synapses.len() as f64;
        self.mean_eligibility = elig_sum / denom;
        self.mean_abs_delta = delta_sum / denom;
        self.mean_abs_fast_offset = fast_sum / denom;
        self.mean_abs_prior_delta = prior_sum / denom;
    }

    pub fn save_checkpoint(&self, weights: &CsrMatrix, path: &Path) -> Result<(), Box<dyn Error>> {
        let entries: Vec<(usize, f64)> = self
            .synapses
            .iter()
            .filter(|s| s.csr_pos < weights.weights.len())
            .map(|s| (s.csr_pos, s.slow_weight))
            .collect();

        let prior_entries: Vec<(usize, f64)> = self
            .synapses
            .iter()
            .filter(|s| (s.prior_weight - s.initial_weight).abs() > 1e-12)
            .map(|s| (s.csr_pos, s.prior_weight))
            .collect();

        let ckpt = PlasticityCheckpoint {
            version: 2,
            n_neurons: self.n_neurons,
            total_nnz: self.total_nnz,
            label: self.label.clone(),
            cumulative_reward: self.cumulative_reward,
            total_reward_updates: self.total_reward_updates,
            entries,
            prior_entries,
        };

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string(&ckpt)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load_checkpoint(
        &mut self,
        weights: &mut CsrMatrix,
        path: &Path,
    ) -> Result<usize, Box<dyn Error>> {
        self.load_checkpoint_inner(weights, path, false)
    }

    /// Load a checkpoint (typically produced by `--imitate`) as the soft homeostatic prior
    /// `w_prior`, initializing `slow_weight = prior_weight` and clearing fast offsets.
    pub fn load_prior_checkpoint(
        &mut self,
        weights: &mut CsrMatrix,
        path: &Path,
    ) -> Result<usize, Box<dyn Error>> {
        self.load_checkpoint_inner(weights, path, true)
    }

    fn load_checkpoint_inner(
        &mut self,
        weights: &mut CsrMatrix,
        path: &Path,
        force_entries_as_prior: bool,
    ) -> Result<usize, Box<dyn Error>> {
        let raw = fs::read_to_string(path)?;
        let ckpt: PlasticityCheckpoint = serde_json::from_str(&raw)?;
        if ckpt.version != 1 && ckpt.version != 2 {
            return Err(format!("Unsupported checkpoint version {}", ckpt.version).into());
        }
        if ckpt.n_neurons != self.n_neurons || ckpt.total_nnz != self.total_nnz {
            return Err(format!(
                "Checkpoint connectome mismatch: checkpoint has ({} neurons, {} nnz), current connectome has ({} neurons, {} nnz)",
                ckpt.n_neurons, ckpt.total_nnz, self.n_neurons, self.total_nnz
            )
            .into());
        }

        let pos_to_idx: HashMap<usize, usize> = self
            .synapses
            .iter()
            .enumerate()
            .map(|(i, s)| (s.csr_pos, i))
            .collect();
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);

        let mut applied = 0usize;
        for (pos, w) in ckpt.entries {
            if !w.is_finite() {
                return Err(format!("Checkpoint contains non-finite weight at pos {pos}").into());
            }
            if let Some(&idx) = pos_to_idx.get(&pos) {
                if pos < weights.weights.len() {
                    let syn = &mut self.synapses[idx];
                    let clamped = clamp_dale(syn.initial_weight, w, max_scale, min_ceil);
                    syn.slow_weight = clamped;
                    syn.fast_offset = 0.0;
                    if force_entries_as_prior {
                        syn.prior_weight = clamped;
                    }
                    weights.weights[pos] = clamped;
                    applied += 1;
                }
            }
        }

        for (pos, pw) in ckpt.prior_entries {
            if !pw.is_finite() {
                return Err(
                    format!("Checkpoint contains non-finite prior weight at pos {pos}").into(),
                );
            }
            if let Some(&idx) = pos_to_idx.get(&pos) {
                let syn = &mut self.synapses[idx];
                syn.prior_weight = clamp_dale(syn.initial_weight, pw, max_scale, min_ceil);
            }
        }

        self.cumulative_reward = ckpt.cumulative_reward;
        self.total_reward_updates = ckpt.total_reward_updates;
        self.recompute_weight_stats(weights);
        Ok(applied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connectome::{load_from_csv, NormalizeMode};

    fn make_mb_connectome(name: &str) -> Connectome {
        let dir = std::env::temp_dir().join(format!(
            "flybrain_tekken_rstdp_{}_{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");

        // 0: LC4(L) -> 3: DNp01(L) (core sensorimotor, MUST stay frozen)
        // 1: KCg-m (ACH, +) -> 2: MBON01 (plastic excitatory)
        // 4: KCab (GABA, -) -> 2: MBON01 (plastic inhibitory, Dale's law check)
        fs::write(
            &neurons,
            "\
id,type,nt_type,side
10,LC4,ACH,L
11,KCg-m,ACH,L
12,MBON01,ACH,L
13,DNp01,ACH,L
14,KCab,GABA,L
",
        )
        .unwrap();
        fs::write(
            &synapses,
            "pre_id,post_id,weight\n10,13,100\n11,12,80\n14,12,60\n",
        )
        .unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).unwrap();
        let _ = fs::remove_dir_all(&dir);
        conn
    }

    #[test]
    fn test_rstdp_updates_only_kc_mbon_and_preserves_dales_law() {
        let mut conn = make_mb_connectome("kc_mbon");
        let mut engine = PlasticityEngine::from_connectome(&conn, PlasticityConfig::default());
        assert_eq!(engine.label(), "KC->MBON");
        assert_eq!(engine.plastic_synapse_count(), 2);

        let core_before = conn.weights.get(0, 3);
        let exc_before = conn.weights.get(1, 2);
        let inh_before = conn.weights.get(4, 2);
        assert!(exc_before > 0.0 && inh_before < 0.0);

        let dt = 1.0 / 60.0;
        // Frame 1: KC (1 & 4) and LC (0) spike
        engine.update_frame(
            &mut conn.weights,
            &[true, true, false, false, true],
            0.0,
            dt,
        );
        // Frame 2: MBON (2) and DN (3) spike -> builds causal eligibility on KC->MBON
        engine.update_frame(
            &mut conn.weights,
            &[false, false, true, true, false],
            0.0,
            dt,
        );
        // Frame 3: Positive dopamine reward arrives
        engine.update_frame(&mut conn.weights, &[false; 5], 1.5, dt);

        assert_eq!(
            conn.weights.get(0, 3),
            core_before,
            "Core LC->DN synapse must remain strictly frozen"
        );
        assert!(
            conn.weights.get(1, 2) > exc_before,
            "Excitatory KC->MBON should potentiate under positive reward"
        );
        assert!(
            conn.weights.get(4, 2) < inh_before && conn.weights.get(4, 2) <= 0.0,
            "Inhibitory KC->MBON must preserve negative Dale's-law sign"
        );

        // Large negative reward must not flip excitatory weight below 0.0
        for _ in 0..20 {
            engine.update_frame(&mut conn.weights, &[false; 5], -5.0, dt);
        }
        assert!(conn.weights.get(1, 2) >= 0.0);
        assert!(conn.weights.get(4, 2) <= 0.0);
    }

    #[test]
    fn test_homeostatic_pull_toward_imitation_prior() {
        let mut conn = make_mb_connectome("homeo_prior");
        let cfg = PlasticityConfig {
            learning_rate: 0.1,
            fast_learning_rate: 0.0,
            homeostatic_lambda: 0.5,
            ..PlasticityConfig::default()
        };
        let mut engine = PlasticityEngine::from_connectome(&conn, cfg);

        // Simulate an offline imitation prior by raising the excitatory KC->MBON weight
        let target_prior = conn.weights.get(1, 2) * 1.4;
        let pos = engine
            .plastic_synapses()
            .into_iter()
            .find(|s| s.pre == 1 && s.post == 2)
            .unwrap()
            .csr_pos;
        conn.weights.weights[pos] = target_prior;
        engine.commit_current_weights_as_prior(&conn.weights);

        // Perturb away from prior with a negative reward burst
        let dt = 1.0 / 60.0;
        engine.update_frame(
            &mut conn.weights,
            &[false, true, false, false, false],
            0.0,
            dt,
        );
        engine.update_frame(
            &mut conn.weights,
            &[false, false, true, false, false],
            -2.0,
            dt,
        );
        let perturbed = conn.weights.get(1, 2);
        assert!(
            perturbed < target_prior,
            "Negative reward should push weight below prior"
        );

        // Run neutral frames: soft homeostatic pull should drift weight back toward w_prior
        for _ in 0..240 {
            engine.update_frame(&mut conn.weights, &[false; 5], 0.0, dt);
        }
        let recovered = conn.weights.get(1, 2);
        assert!(
            (recovered - target_prior).abs() < (perturbed - target_prior).abs(),
            "Homeostatic pull should draw slow_weight back toward prior (perturbed={perturbed}, recovered={recovered}, prior={target_prior})"
        );
    }

    #[test]
    fn test_two_timescale_fast_offset_adapts_and_decays() {
        let mut conn = make_mb_connectome("two_timescale");
        let cfg = PlasticityConfig {
            learning_rate: 0.02,
            fast_learning_rate: 0.25,
            tau_fast: 1.0,
            homeostatic_lambda: 0.0,
            ..PlasticityConfig::default()
        };
        let mut engine = PlasticityEngine::from_connectome(&conn, cfg);
        let dt = 1.0 / 60.0;

        engine.update_frame(
            &mut conn.weights,
            &[false, true, false, false, false],
            0.0,
            dt,
        );
        engine.update_frame(
            &mut conn.weights,
            &[false, false, true, false, false],
            1.5,
            dt,
        );
        let peak_effective = conn.weights.get(1, 2);
        let peak_fast = engine.stats().mean_abs_fast_offset;
        assert!(
            peak_fast > 1e-4,
            "Fast match-local offset should activate on reward"
        );

        // After several fast decay constants, fast offset decays toward 0 while slow change persists
        for _ in 0..300 {
            engine.update_frame(&mut conn.weights, &[false; 5], 0.0, dt);
        }
        let decayed_fast = engine.stats().mean_abs_fast_offset;
        let settled_effective = conn.weights.get(1, 2);
        assert!(decayed_fast < peak_fast * 0.1);
        assert!(
            settled_effective < peak_effective,
            "Effective weight should relax from fast peak toward slow weight"
        );

        // Explicit set reset zeros fast offset immediately
        engine.reset_fast_weights(&mut conn.weights);
        assert_eq!(engine.stats().mean_abs_fast_offset, 0.0);
    }

    #[test]
    fn test_dopamine_shaper_anti_stall_and_timeout() {
        let mut shaper = DopamineShaper::new(DopamineConfig {
            stagnation_window_secs: 6.0,
            stagnation_penalty_per_sec: 0.12,
            timeout_penalty: 1.0,
            ..DopamineConfig::default()
        });
        let dt = 1.0 / 60.0;

        // First 5.5s of no HP change: zero reward, not stagnant
        for _ in 0..330 {
            let r = shaper.step(0.0, 0.0, dt, false);
            assert_eq!(r, 0.0);
            assert!(!shaper.stagnation_active());
        }
        // Cross 6.0s threshold -> negative stagnation drip activates
        let mut stagnant_reward = 0.0;
        for _ in 0..60 {
            stagnant_reward += shaper.step(0.0, 0.0, dt, false);
        }
        assert!(shaper.stagnation_active());
        assert!(stagnant_reward < -0.05);

        // Landing a hit resets stagnation and yields positive balanced dopamine
        let hit_r = shaper.step(0.0, -0.1, dt, false);
        assert!(!shaper.stagnation_active());
        assert!((hit_r - 1.6).abs() < 1e-9);

        // Timeout emits negative dopamine penalty
        let timeout_r = shaper.step(0.0, 0.0, dt, true);
        assert!((timeout_r + 1.0).abs() < 1e-9);
        assert_eq!(shaper.timeout_events(), 1);
    }

    #[test]
    fn test_checkpoint_v2_roundtrip_prior_and_v1_compat() {
        let mut conn = make_mb_connectome("ckpt");
        let mut engine = PlasticityEngine::from_connectome(&conn, PlasticityConfig::default());
        let dt = 1.0 / 60.0;

        // Set a distinct prior first
        let pos = engine
            .plastic_synapses()
            .into_iter()
            .find(|s| s.pre == 1 && s.post == 2)
            .unwrap()
            .csr_pos;
        let prior_w = conn.weights.weights[pos] * 1.25;
        conn.weights.weights[pos] = prior_w;
        engine.commit_current_weights_as_prior(&conn.weights);

        engine.update_frame(
            &mut conn.weights,
            &[false, true, false, false, false],
            0.0,
            dt,
        );
        engine.update_frame(
            &mut conn.weights,
            &[false, false, true, false, false],
            1.0,
            dt,
        );
        engine.reset_fast_weights(&mut conn.weights);
        let learned_slow = conn.weights.get(1, 2);

        let ckpt_path =
            std::env::temp_dir().join(format!("flybrain_tekken_ckpt_{}.json", std::process::id()));
        engine.save_checkpoint(&conn.weights, &ckpt_path).unwrap();

        // Load into a fresh identical connectome
        let mut fresh_conn = make_mb_connectome("ckpt_fresh");
        let mut fresh_engine =
            PlasticityEngine::from_connectome(&fresh_conn, PlasticityConfig::default());
        let applied = fresh_engine
            .load_checkpoint(&mut fresh_conn.weights, &ckpt_path)
            .unwrap();
        assert_eq!(applied, 2);
        assert!((fresh_conn.weights.get(1, 2) - learned_slow).abs() < 1e-12);

        // Verify v1 checkpoint backward compatibility (no prior_entries field)
        let v1_path = std::env::temp_dir().join(format!(
            "flybrain_tekken_ckpt_v1_{}.json",
            std::process::id()
        ));
        let v1_json = format!(
            "{{\"version\":1,\"n_neurons\":{},\"total_nnz\":{},\"label\":\"KC->MBON\",\"cumulative_reward\":1.0,\"total_reward_updates\":1,\"entries\":[[{},{}]]}}",
            fresh_conn.n_neurons(),
            fresh_conn.weights.nnz(),
            pos,
            learned_slow
        );
        fs::write(&v1_path, v1_json).unwrap();
        let mut v1_conn = make_mb_connectome("ckpt_v1");
        let mut v1_engine =
            PlasticityEngine::from_connectome(&v1_conn, PlasticityConfig::default());
        assert_eq!(
            v1_engine
                .load_checkpoint(&mut v1_conn.weights, &v1_path)
                .unwrap(),
            1
        );

        // Loading onto a different-sized connectome must error
        let mut wrong_conn =
            crate::connectome::build_synthetic_connectome(100, 500, 10, 8, 5, 0.3, 1).unwrap();
        let mut wrong_engine =
            PlasticityEngine::from_connectome(&wrong_conn, PlasticityConfig::default());
        assert!(wrong_engine
            .load_checkpoint(&mut wrong_conn.weights, &ckpt_path)
            .is_err());

        let _ = fs::remove_file(&ckpt_path);
        let _ = fs::remove_file(&v1_path);
    }
}
