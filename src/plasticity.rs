use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::connectome::{Connectome, CsrMatrix};

/// Hyperparameters for three-factor Reward-Modulated STDP (R-STDP) restricted to
/// Mushroom Body (`KC -> MBON`) synapses (or `INTER -> MOTOR` on synthetic scaffolds).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PlasticityConfig {
    /// Learning rate scaling `reward_delta * eligibility`.
    pub learning_rate: f64,
    /// STDP spike-trace decay constant (seconds).
    pub tau_stdp: f64,
    /// Eligibility trace decay constant (seconds), bridging action to delayed HP reward.
    pub tau_eligibility: f64,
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
            tau_stdp: 0.04,
            tau_eligibility: 1.5,
            a_plus: 1.0,
            a_minus: 0.8,
            max_weight_scale: 2.5,
            min_weight_ceiling: 0.05,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlasticityStats {
    pub plastic_synapses: usize,
    pub total_reward_updates: u64,
    pub cumulative_reward: f64,
    pub mean_abs_delta: f64,
    pub mean_eligibility: f64,
}

#[derive(Debug, Clone)]
struct PlasticSynapse {
    pre: usize,
    post: usize,
    csr_pos: usize,
    initial_weight: f64,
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
}

/// Three-factor R-STDP engine operating strictly on a designated plastic synapse subset
/// (`KC -> MBON` in MaleCNS/FlyWire, or `INTER -> MOTOR` on synthetic connectomes).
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
                        list.push(PlasticSynapse {
                            pre,
                            post,
                            csr_pos: pos,
                            initial_weight: conn.weights.weights[pos],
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
                        list.push(PlasticSynapse {
                            pre,
                            post,
                            csr_pos: pos,
                            initial_weight: conn.weights.weights[pos],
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

    pub fn stats(&self) -> PlasticityStats {
        PlasticityStats {
            plastic_synapses: self.synapses.len(),
            total_reward_updates: self.total_reward_updates,
            cumulative_reward: self.cumulative_reward,
            mean_abs_delta: self.mean_abs_delta,
            mean_eligibility: self.mean_eligibility,
        }
    }

    /// Update STDP spike traces, eligibility traces, and (when `reward_delta != 0`)
    /// apply bounded Dale's-law-preserving weight updates strictly to plastic synapses.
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

        let lr = self.config.learning_rate;
        let a_plus = self.config.a_plus;
        let a_minus = self.config.a_minus;
        let max_scale = self.config.max_weight_scale.max(1.0);
        let min_ceil = self.config.min_weight_ceiling.max(1e-4);

        let mut elig_sum = 0.0f64;
        let mut delta_sum = 0.0f64;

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

            if apply_reward && syn.csr_pos < weights.weights.len() {
                let w = weights.weights[syn.csr_pos];
                let step = lr * reward_delta * syn.eligibility;
                // Preserve Dale's law sign: excitatory stays >= 0, inhibitory stays <= 0.
                let updated = if syn.initial_weight >= 0.0 {
                    let cap = (syn.initial_weight * max_scale).max(min_ceil);
                    (w + step).clamp(0.0, cap)
                } else {
                    let floor = (syn.initial_weight * max_scale).min(-min_ceil);
                    // Positive reward + positive eligibility strengthens inhibition magnitude (-step)
                    (w - step).clamp(floor, 0.0)
                };
                weights.weights[syn.csr_pos] = updated;
            }

            if syn.csr_pos < weights.weights.len() {
                delta_sum += (weights.weights[syn.csr_pos] - syn.initial_weight).abs();
            }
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
    }

    pub fn save_checkpoint(&self, weights: &CsrMatrix, path: &Path) -> Result<(), Box<dyn Error>> {
        let entries: Vec<(usize, f64)> = self
            .synapses
            .iter()
            .filter_map(|s| weights.weights.get(s.csr_pos).map(|&w| (s.csr_pos, w)))
            .collect();

        let ckpt = PlasticityCheckpoint {
            version: 1,
            n_neurons: self.n_neurons,
            total_nnz: self.total_nnz,
            label: self.label.clone(),
            cumulative_reward: self.cumulative_reward,
            total_reward_updates: self.total_reward_updates,
            entries,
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
        let raw = fs::read_to_string(path)?;
        let ckpt: PlasticityCheckpoint = serde_json::from_str(&raw)?;
        if ckpt.version != 1 {
            return Err(format!("Unsupported checkpoint version {}", ckpt.version).into());
        }
        if ckpt.n_neurons != self.n_neurons || ckpt.total_nnz != self.total_nnz {
            return Err(format!(
                "Checkpoint connectome mismatch: checkpoint has ({} neurons, {} nnz), current connectome has ({} neurons, {} nnz)",
                ckpt.n_neurons, ckpt.total_nnz, self.n_neurons, self.total_nnz
            )
            .into());
        }

        let valid_positions: std::collections::HashSet<usize> =
            self.synapses.iter().map(|s| s.csr_pos).collect();
        let mut applied = 0usize;
        for (pos, w) in ckpt.entries {
            if !w.is_finite() {
                return Err(format!("Checkpoint contains non-finite weight at pos {pos}").into());
            }
            if valid_positions.contains(&pos) && pos < weights.weights.len() {
                weights.weights[pos] = w;
                applied += 1;
            }
        }

        self.cumulative_reward = ckpt.cumulative_reward;
        self.total_reward_updates = ckpt.total_reward_updates;
        let delta_sum: f64 = self
            .synapses
            .iter()
            .filter_map(|s| {
                weights
                    .weights
                    .get(s.csr_pos)
                    .map(|&w| (w - s.initial_weight).abs())
            })
            .sum();
        if !self.synapses.is_empty() {
            self.mean_abs_delta = delta_sum / self.synapses.len() as f64;
        }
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
    fn test_checkpoint_roundtrip_and_mismatch_rejection() {
        let mut conn = make_mb_connectome("ckpt");
        let mut engine = PlasticityEngine::from_connectome(&conn, PlasticityConfig::default());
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
            1.0,
            dt,
        );
        let learned_w = conn.weights.get(1, 2);

        let ckpt_path =
            std::env::temp_dir().join(format!("flybrain_tekken_ckpt_{}.json", std::process::id()));
        engine.save_checkpoint(&conn.weights, &ckpt_path).unwrap();

        // Load into a fresh identical connectome
        let mut fresh_conn = make_mb_connectome("ckpt_fresh");
        let mut fresh_engine =
            PlasticityEngine::from_connectome(&fresh_conn, PlasticityConfig::default());
        assert_ne!(fresh_conn.weights.get(1, 2), learned_w);
        let applied = fresh_engine
            .load_checkpoint(&mut fresh_conn.weights, &ckpt_path)
            .unwrap();
        assert_eq!(applied, 2);
        assert!((fresh_conn.weights.get(1, 2) - learned_w).abs() < 1e-12);

        // Loading onto a different-sized connectome must error
        let mut wrong_conn =
            crate::connectome::build_synthetic_connectome(100, 500, 10, 8, 5, 0.3, 1).unwrap();
        let mut wrong_engine =
            PlasticityEngine::from_connectome(&wrong_conn, PlasticityConfig::default());
        assert!(wrong_engine
            .load_checkpoint(&mut wrong_conn.weights, &ckpt_path)
            .is_err());

        let _ = fs::remove_file(&ckpt_path);
    }
}
