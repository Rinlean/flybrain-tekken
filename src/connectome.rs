use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::Path;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::vision::{VisualFeatures, OPTIC_GRID_H, OPTIC_GRID_W};

pub const DROSOPHILA_INHIBITORY_NT: &[&str] = &["GABA", "GLUT", "GLUTAMATE", "GLU"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensoryModality {
    /// Looming / collision detectors (`LC4`, `LC6`, `LC16`, `LPLC2`).
    Looming,
    /// Visual object / directional motion detectors (`LC10*`, `LPLC1`, `LPLC4`, other `LC*`).
    Motion,
    /// Baseline arousal / HP-pressure channels (used in synthetic connectomes).
    Tonic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualHemifield {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensoryChannel {
    pub neuron_idx: usize,
    pub modality: SensoryModality,
    pub hemifield: VisualHemifield,
    /// Retinotopic grid column in `0..OPTIC_GRID_W` (egocentric visual space).
    pub grid_col: usize,
    /// Retinotopic grid row in `0..OPTIC_GRID_H`.
    pub grid_row: usize,
}

fn is_looming_lc_type(ntype: &str) -> bool {
    ntype.starts_with("LC4")
        || ntype.starts_with("LC6")
        || ntype.starts_with("LC16")
        || ntype.starts_with("LPLC2")
}

/// Map `VisualFeatures` + HP state onto per-sensory-neuron input currents aligned with
/// `pools.sensory_channels`. When `facing_right` is false (P2 side), the visual field is
/// mirrored horizontally so `Left`/`Right` LC* neurons remain egocentrically consistent.
pub fn encode_sensory_currents(
    channels: &[SensoryChannel],
    visual: &VisualFeatures,
    self_hp: f64,
    opp_hp: f64,
    facing_right: bool,
    out: &mut [f64],
) {
    let n = channels.len().min(out.len());
    let (ego_m_left, ego_m_right, ego_l_left, ego_l_right) = if facing_right {
        (
            visual.motion_left,
            visual.motion_right,
            visual.looming_left,
            visual.looming_right,
        )
    } else {
        (
            visual.motion_right,
            visual.motion_left,
            visual.looming_right,
            visual.looming_left,
        )
    };

    // With default LIFParams (tau_mem=0.02, input_gain=100), rheobase is drive = 0.50.
    // Keep looming detectors subthreshold at rest so they fire selectively on expansion,
    // while motion & tonic channels maintain gentle baseline activity (~5-20 Hz).
    let hp_pressure = (1.0 - self_hp.clamp(0.0, 1.0)) * 0.5 + opp_hp.clamp(0.0, 1.0) * 0.5;
    let motion_base = 0.38 + 0.28 * hp_pressure;
    let looming_base = 0.18 + 0.14 * hp_pressure;

    for i in 0..n {
        let ch = channels[i];
        let screen_col = if facing_right {
            ch.grid_col
        } else {
            OPTIC_GRID_W - 1 - ch.grid_col
        };
        let cell_idx = ch.grid_row * OPTIC_GRID_W + screen_col;

        let drive = match ch.modality {
            SensoryModality::Looming => {
                let hemi = match ch.hemifield {
                    VisualHemifield::Left => ego_l_left,
                    VisualHemifield::Center => visual.looming_center,
                    VisualHemifield::Right => ego_l_right,
                };
                let local = visual.looming_grid[cell_idx] as f64;
                let motion_hint = visual.motion_grid[cell_idx] as f64 * 0.2;
                looming_base + (0.65 * hemi + 0.35 * local + motion_hint) * 2.4
            }
            SensoryModality::Motion => {
                let hemi = match ch.hemifield {
                    VisualHemifield::Left => ego_m_left,
                    VisualHemifield::Center => visual.motion_center,
                    VisualHemifield::Right => ego_m_right,
                };
                let local = visual.motion_grid[cell_idx] as f64;
                motion_base + (0.60 * hemi + 0.40 * local) * 1.8
            }
            SensoryModality::Tonic => {
                let overall_motion =
                    (visual.motion_left + visual.motion_center + visual.motion_right) / 3.0;
                0.75 + hp_pressure * 0.8 + overall_motion * 0.8 + visual.looming_peak * 0.8
            }
        };

        out[i] = drive.clamp(0.0, 3.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizeMode {
    Log1pRow,
    None,
}

#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub n: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
}

impl CsrMatrix {
    /// Build a compressed sparse row (CSR) matrix of shape `(n, n)` from `(row, col, weight)` edges.
    /// Duplicate `(row, col)` entries are summed, and exact zeros are dropped.
    pub fn new(n: usize, edges: &[(usize, usize, f64)]) -> Self {
        let mut sorted: Vec<(usize, usize, f64)> = edges
            .iter()
            .copied()
            .filter(|&(r, c, _)| r < n && c < n)
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut indptr = vec![0usize; n + 1];
        let mut indices = Vec::with_capacity(sorted.len());
        let mut weights = Vec::with_capacity(sorted.len());

        let mut i = 0;
        while i < sorted.len() {
            let (r, c, mut sum) = sorted[i];
            i += 1;
            while i < sorted.len() && sorted[i].0 == r && sorted[i].1 == c {
                sum += sorted[i].2;
                i += 1;
            }
            if sum != 0.0 {
                indices.push(c);
                weights.push(sum);
                indptr[r + 1] += 1;
            }
        }

        for r in 0..n {
            indptr[r + 1] += indptr[r];
        }

        Self {
            n,
            indptr,
            indices,
            weights,
        }
    }

    pub fn empty(n: usize) -> Self {
        Self {
            n,
            indptr: vec![0; n + 1],
            indices: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub fn nnz(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let start = self.indptr[i];
        let end = self.indptr[i + 1];
        (&self.indices[start..end], &self.weights[start..end])
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        if row >= self.n || col >= self.n {
            return 0.0;
        }
        let (cols, vals) = self.row(row);
        match cols.binary_search(&col) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0,
        }
    }

    /// Normalize each postsynaptic column `j` so `sum_i |W[i, j]| == target_l1` (when non-zero).
    pub fn normalize_postsynaptic_l1(&mut self, target_l1: f64) {
        if self.nnz() == 0 {
            return;
        }
        let mut col_l1 = vec![0.0f64; self.n];
        for (&col, &w) in self.indices.iter().zip(self.weights.iter()) {
            col_l1[col] += w.abs();
        }
        for (&col, w) in self.indices.iter().zip(self.weights.iter_mut()) {
            let denom = col_l1[col];
            if denom > 0.0 {
                *w *= target_l1 / denom;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct NeuronPools {
    pub sensory: Vec<usize>,
    pub sensory_channels: Vec<SensoryChannel>,
    pub motor: Vec<usize>,
    pub reward: Vec<usize>,
    pub motor_labels: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Connectome {
    pub neuron_ids: Vec<String>,
    pub types: Vec<String>,
    pub sides: Vec<String>,
    pub weights: CsrMatrix,
    pub id_to_index: HashMap<String, usize>,
}

impl Connectome {
    pub fn n_neurons(&self) -> usize {
        self.neuron_ids.len()
    }

    pub fn indices_for_type_prefix(&self, prefix: &str) -> Vec<usize> {
        self.types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.starts_with(prefix).then_some(i))
            .collect()
    }

    fn side_matches(&self, idx: usize, side: Option<&str>) -> bool {
        match side {
            Some(s) => self
                .sides
                .get(idx)
                .is_some_and(|v| v.eq_ignore_ascii_case(s)),
            None => true,
        }
    }

    fn format_neuron_label(&self, idx: usize) -> String {
        let s = self.sides.get(idx).map(String::as_str).unwrap_or("");
        if s.is_empty() {
            self.types[idx].clone()
        } else {
            format!("{}({s})", self.types[idx])
        }
    }

    pub fn indices_for_types(&self, prefixes: &[&str], side: Option<&str>) -> Vec<usize> {
        self.types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                let type_ok = prefixes.iter().any(|p| t.starts_with(p));
                (type_ok && self.side_matches(i, side)).then_some(i)
            })
            .collect()
    }

    pub fn indices_for_exact_type(&self, exact_type: &str, side: Option<&str>) -> Vec<usize> {
        self.types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (t == exact_type && self.side_matches(i, side)).then_some(i))
            .collect()
    }

    fn build_sensory_channels(&self, sensory: &[usize], synthetic: bool) -> Vec<SensoryChannel> {
        let mut counters = [0usize; 6];
        let half_w = OPTIC_GRID_W / 2;
        let center_start = OPTIC_GRID_W / 4;

        sensory
            .iter()
            .enumerate()
            .map(|(i, &idx)| {
                let (modality, hemifield) = if synthetic {
                    match i % 5 {
                        0 => (SensoryModality::Looming, VisualHemifield::Left),
                        1 => (SensoryModality::Looming, VisualHemifield::Right),
                        2 => (SensoryModality::Motion, VisualHemifield::Left),
                        3 => (SensoryModality::Motion, VisualHemifield::Right),
                        _ => (SensoryModality::Tonic, VisualHemifield::Center),
                    }
                } else {
                    let modality = if is_looming_lc_type(&self.types[idx]) {
                        SensoryModality::Looming
                    } else {
                        SensoryModality::Motion
                    };
                    let hemifield = match self.sides.get(idx).map(String::as_str).unwrap_or("") {
                        s if s.eq_ignore_ascii_case("L") => VisualHemifield::Left,
                        s if s.eq_ignore_ascii_case("R") => VisualHemifield::Right,
                        _ => VisualHemifield::Center,
                    };
                    (modality, hemifield)
                };

                let bucket = match (modality, hemifield) {
                    (SensoryModality::Looming, VisualHemifield::Left) => 0,
                    (SensoryModality::Looming, VisualHemifield::Right) => 1,
                    (SensoryModality::Motion, VisualHemifield::Left) => 2,
                    (SensoryModality::Motion, VisualHemifield::Right) => 3,
                    (SensoryModality::Tonic, _) => 4,
                    _ => 5,
                };
                let ordinal = counters[bucket];
                counters[bucket] += 1;

                let col_offset = ordinal % half_w;
                let grid_col = match hemifield {
                    VisualHemifield::Left => col_offset,
                    VisualHemifield::Right => half_w + col_offset,
                    VisualHemifield::Center => center_start + col_offset,
                };
                let grid_row = (ordinal / half_w) % OPTIC_GRID_H;

                SensoryChannel {
                    neuron_idx: idx,
                    modality,
                    hemifield,
                    grid_col,
                    grid_row,
                }
            })
            .collect()
    }

    /// Resolve `(sensory, motor[8], reward)` pools for either the synthetic scaffold
    /// (`SENSORY`/`MOTOR`/`REWARD`) or a real Drosophila connectome (`LC*`/`DN*`/`PAM*`).
    pub fn resolve_pools(&self) -> Result<NeuronPools, String> {
        let syn_s = self.indices_for_type_prefix("SENSORY");
        let syn_m = self.indices_for_type_prefix("MOTOR");
        if !syn_s.is_empty() && syn_m.len() >= 8 {
            let syn_r = self.indices_for_type_prefix("REWARD");
            let sensory_channels = self.build_sensory_channels(&syn_s, true);
            let labels = (0..syn_m.len()).map(|i| format!("MOTOR[{i}]")).collect();
            return Ok(NeuronPools {
                sensory: syn_s,
                sensory_channels,
                motor: syn_m,
                reward: syn_r,
                motor_labels: labels,
            });
        }

        let mut sensory = self.indices_for_types(&["LC4", "LC6", "LC10", "LC16", "LPLC"], None);
        if sensory.is_empty() {
            sensory = self.indices_for_types(&["LC"], None);
        }
        if sensory.is_empty() {
            return Err("No sensory neurons found (expected SENSORY or LC* types)".to_string());
        }

        let reward = self.indices_for_types(&["PAM", "PPL"], None);

        // Preferred biological descending-neuron channel assignments for the 8 Tekken outputs:
        // 0: approach, 1: retreat, 2: up/steer-L, 3: down/steer-R, 4..7: atk1..atk4
        let preferred: &[(&str, Option<&str>)] = &[
            ("DNp09", None),
            ("MDN", None),
            ("DNa01", Some("L")),
            ("DNa01", Some("R")),
            ("DNp01", Some("L")),
            ("DNp01", Some("R")),
            ("DNa02", Some("L")),
            ("DNa02", Some("R")),
        ];

        let mut slots: [Option<usize>; 8] = [None; 8];
        let mut used = HashSet::new();

        for (slot_idx, &(exact, side)) in preferred.iter().enumerate() {
            if let Some(idx) = self
                .indices_for_exact_type(exact, side)
                .into_iter()
                .find(|idx| !used.contains(idx))
            {
                used.insert(idx);
                slots[slot_idx] = Some(idx);
            }
        }

        // Fill only missing slots without shifting assigned channels.
        let mut fallbacks = self
            .indices_for_types(&["DN", "MDN"], None)
            .into_iter()
            .filter(|idx| !used.contains(idx));
        let mut missing_slots = 0usize;
        for slot in &mut slots {
            if slot.is_none() {
                if let Some(idx) = fallbacks.next() {
                    *slot = Some(idx);
                    missing_slots += 1;
                }
            }
        }

        let motor: Vec<usize> = slots.into_iter().flatten().collect();
        if motor.len() < 8 {
            return Err(format!(
                "Expected at least 8 motor/DN neurons, found only {}",
                motor.len()
            ));
        }
        if missing_slots > 0 {
            eprintln!(
                "[connectome] warning: {missing_slots} preferred DN channel(s) missing; backfilled in place"
            );
        }
        let motor_labels = motor
            .iter()
            .map(|&idx| self.format_neuron_label(idx))
            .collect();

        let sensory_channels = self.build_sensory_channels(&sensory, false);
        Ok(NeuronPools {
            sensory,
            sensory_channels,
            motor,
            reward,
            motor_labels,
        })
    }
}

fn is_inhibitory_nt(nt: &str) -> bool {
    let upper = nt.trim().to_ascii_uppercase();
    DROSOPHILA_INHIBITORY_NT.contains(&upper.as_str())
}

pub fn load_from_csv(
    neurons_csv: &Path,
    synapses_csv: &Path,
    inhibitory_types: Option<&HashSet<String>>,
    normalize: NormalizeMode,
) -> Result<Connectome, Box<dyn Error>> {
    let mut n_rdr = csv::Reader::from_path(neurons_csv)?;
    let n_headers = n_rdr.headers()?.clone();
    let id_col = n_headers
        .iter()
        .position(|h| h.trim() == "id")
        .ok_or("neurons.csv missing required 'id' column")?;
    let type_col = n_headers
        .iter()
        .position(|h| h.trim() == "type")
        .ok_or("neurons.csv missing required 'type' column")?;
    let nt_col = n_headers.iter().position(|h| h.trim() == "nt_type");
    let side_col = n_headers.iter().position(|h| h.trim() == "side");

    let mut neuron_ids = Vec::new();
    let mut types = Vec::new();
    let mut sides = Vec::new();
    let mut id_to_index = HashMap::new();
    let mut is_inhibitory = Vec::new();

    for (row_idx, record) in n_rdr.records().enumerate() {
        let rec = record?;
        let row_num = row_idx + 2;
        let nid = rec.get(id_col).unwrap_or("").trim().to_string();
        if nid.is_empty() {
            return Err(format!("neurons.csv row {row_num}: empty neuron id").into());
        }
        if id_to_index.contains_key(&nid) {
            return Err(format!("neurons.csv row {row_num}: duplicate neuron id '{nid}'").into());
        }
        let ntype = rec.get(type_col).unwrap_or("").trim().to_string();
        let nt_str = nt_col.and_then(|c| rec.get(c)).unwrap_or("");
        let side_str = side_col
            .and_then(|c| rec.get(c))
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();

        let inh =
            inhibitory_types.is_some_and(|set| set.contains(&ntype)) || is_inhibitory_nt(nt_str);

        let idx = neuron_ids.len();
        id_to_index.insert(nid.clone(), idx);
        neuron_ids.push(nid);
        types.push(ntype);
        sides.push(side_str);
        is_inhibitory.push(inh);
    }

    let n = neuron_ids.len();

    let mut s_rdr = csv::Reader::from_path(synapses_csv)?;
    let s_headers = s_rdr.headers()?.clone();
    let pre_col = s_headers
        .iter()
        .position(|h| h.trim() == "pre_id")
        .ok_or("synapses.csv missing required 'pre_id' column")?;
    let post_col = s_headers
        .iter()
        .position(|h| h.trim() == "post_id")
        .ok_or("synapses.csv missing required 'post_id' column")?;
    let weight_col = s_headers
        .iter()
        .position(|h| h.trim() == "weight")
        .ok_or("synapses.csv missing required 'weight' column")?;

    let mut edges = Vec::new();
    let mut dropped = 0usize;

    for (row_idx, record) in s_rdr.records().enumerate() {
        let rec = record?;
        let row_num = row_idx + 2;
        let pre = rec.get(pre_col).unwrap_or("").trim();
        let post = rec.get(post_col).unwrap_or("").trim();
        let (Some(&i), Some(&j)) = (id_to_index.get(pre), id_to_index.get(post)) else {
            dropped += 1;
            continue;
        };
        let raw_str = rec.get(weight_col).unwrap_or("").trim();
        let raw_w: f64 = raw_str
            .parse()
            .map_err(|e| format!("synapses.csv row {row_num}: invalid weight '{raw_str}': {e}"))?;
        if !raw_w.is_finite() {
            return Err(
                format!("synapses.csv row {row_num}: non-finite weight '{raw_str}'").into(),
            );
        }
        let inh = is_inhibitory[i];
        let val = match normalize {
            NormalizeMode::Log1pRow => {
                let sign = if inh { -1.0 } else { 1.0 };
                sign * raw_w.abs().ln_1p()
            }
            NormalizeMode::None => {
                if inh {
                    -raw_w.abs()
                } else {
                    raw_w
                }
            }
        };
        edges.push((i, j, val));
    }

    if dropped > 0 {
        eprintln!("[connectome] dropped {dropped} synapses referencing unknown neuron ids");
    }

    let mut weights = CsrMatrix::new(n, &edges);
    if normalize == NormalizeMode::Log1pRow {
        // shortcut: normalizes over retained subgraph in-degree (inflates sparse DNs);
        // upgrade to pre-subsampling total in-degree normalization when calibrating live Phase 3 gameplay.
        weights.normalize_postsynaptic_l1(1.0);
    }

    Ok(Connectome {
        neuron_ids,
        types,
        sides,
        weights,
        id_to_index,
    })
}

pub fn build_synthetic_connectome(
    n_neurons: usize,
    n_synapses: usize,
    n_sensory: usize,
    n_motor: usize,
    n_reward: usize,
    inhibitory_fraction: f64,
    seed: u64,
) -> Result<Connectome, String> {
    let inter_start = n_sensory + n_reward;
    if n_neurons <= inter_start + n_motor {
        return Err("n_neurons must exceed n_sensory + n_reward + n_motor".to_string());
    }
    let inter_end = n_neurons - n_motor;

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut neuron_ids = Vec::with_capacity(n_neurons);
    let mut types = Vec::with_capacity(n_neurons);
    let mut id_to_index = HashMap::with_capacity(n_neurons);

    for i in 0..n_neurons {
        let id = i.to_string();
        id_to_index.insert(id.clone(), i);
        neuron_ids.push(id);
        let label = if i < n_sensory {
            "SENSORY"
        } else if i < inter_start {
            "REWARD"
        } else if i < inter_end {
            "INTER"
        } else {
            "MOTOR"
        };
        types.push(label.to_string());
    }

    let n_s_i = if n_sensory > 0 {
        (n_synapses as f64 * 0.20) as usize
    } else {
        0
    };
    let n_i_m = if n_motor > 0 {
        (n_synapses as f64 * 0.20) as usize
    } else {
        0
    };
    let n_r_i = if n_reward > 0 {
        (n_synapses as f64 * 0.05) as usize
    } else {
        0
    };
    let n_i_i = n_synapses.saturating_sub(n_s_i + n_i_m + n_r_i);

    let mut edges = Vec::with_capacity(n_synapses);
    let mut add_block =
        |count: usize, pre_range: std::ops::Range<usize>, post_range: std::ops::Range<usize>| {
            for _ in 0..count {
                let pre = rng.gen_range(pre_range.clone());
                let post = rng.gen_range(post_range.clone());
                if pre == post {
                    continue;
                }
                let mag: f64 = rng.gen_range(0.05..1.0);
                let sign = if rng.gen::<f64>() < inhibitory_fraction {
                    -1.0
                } else {
                    1.0
                };
                edges.push((pre, post, mag * sign));
            }
        };

    if n_s_i > 0 {
        add_block(n_s_i, 0..n_sensory, inter_start..inter_end);
    }
    if n_r_i > 0 {
        add_block(n_r_i, n_sensory..inter_start, inter_start..inter_end);
    }
    if n_i_i > 0 {
        add_block(n_i_i, inter_start..inter_end, inter_start..inter_end);
    }
    if n_i_m > 0 {
        add_block(n_i_m, inter_start..inter_end, inter_end..n_neurons);
    }

    let mut weights = CsrMatrix::new(n_neurons, &edges);
    weights.normalize_postsynaptic_l1(2.0);

    Ok(Connectome {
        neuron_ids,
        types,
        sides: vec![String::new(); n_neurons],
        weights,
        id_to_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("flybrain_tekken_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_load_from_csv_applies_drosophila_nt_polarity_and_normalization() {
        let dir = temp_dir("nt_polarity");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(
            &neurons,
            "id,type,nt_type\n1,LC10,ACH\n2,LN1,GABA\n3,LN2,GLUT\n4,DNp01,ACH\n",
        )
        .unwrap();
        fs::write(
            &synapses,
            "pre_id,post_id,weight\n1,4,500\n2,4,200\n3,4,100\n",
        )
        .unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).unwrap();
        let w0 = conn.weights.get(0, 3);
        let w1 = conn.weights.get(1, 3);
        let w2 = conn.weights.get(2, 3);
        assert!(w0 > 0.0, "ACh must be excitatory");
        assert!(w1 < 0.0, "GABA must be inhibitory");
        assert!(w2 < 0.0, "Glutamate must be inhibitory in Drosophila");
        assert!(w0.abs() + w1.abs() + w2.abs() <= 1.01);
        for nt in ["GABA", "GLUT", "GLUTAMATE", "GLU"] {
            assert!(DROSOPHILA_INHIBITORY_NT.contains(&nt));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_from_csv_none_normalization_preserves_negative_weights() {
        let dir = temp_dir("none_norm");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(&neurons, "id,type,nt_type\n1,A,DA\n2,B,ACH\n").unwrap();
        fs::write(&synapses, "pre_id,post_id,weight\n1,2,-50\n").unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::None).unwrap();
        assert_eq!(conn.weights.get(0, 1), -50.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_from_csv_sums_duplicate_edges_and_skips_unknown_ids() {
        let dir = temp_dir("dup_unknown");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(&neurons, "id,type,nt_type\n1,A,ACH\n2,B,ACH\n").unwrap();
        fs::write(
            &synapses,
            "pre_id,post_id,weight\n1,2,10\n1,2,15\n999,2,50\n1,888,50\n",
        )
        .unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::None).unwrap();
        assert_eq!(conn.weights.get(0, 1), 25.0);
        assert_eq!(conn.weights.nnz(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_synthetic_connectome_has_feedforward_bias_and_reward_pool() {
        let conn = build_synthetic_connectome(500, 10_000, 50, 8, 10, 0.3, 42).unwrap();
        let s_idx: HashSet<usize> = conn
            .indices_for_type_prefix("SENSORY")
            .into_iter()
            .collect();
        let r_idx: HashSet<usize> = conn.indices_for_type_prefix("REWARD").into_iter().collect();
        let m_idx: HashSet<usize> = conn.indices_for_type_prefix("MOTOR").into_iter().collect();

        assert_eq!(r_idx.len(), 10);
        assert!(s_idx.is_disjoint(&r_idx));
        assert!(s_idx.is_disjoint(&m_idx));
        assert!(r_idx.is_disjoint(&m_idx));

        let mut s_to_inter = 0usize;
        let mut m_to_s = 0usize;
        for row in 0..conn.n_neurons() {
            let (cols, _) = conn.weights.row(row);
            for &col in cols {
                if s_idx.contains(&row) && !s_idx.contains(&col) && !m_idx.contains(&col) {
                    s_to_inter += 1;
                }
                if m_idx.contains(&row) && s_idx.contains(&col) {
                    m_to_s += 1;
                }
            }
        }
        assert!(s_to_inter > 0);
        assert_eq!(m_to_s, 0);
    }

    #[test]
    fn test_resolve_pools_preserves_channel_slots_when_preferred_dn_missing() {
        let dir = temp_dir("slot_preserve");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        // Intentionally omit DNp09 (slot 0); MDN must stay in slot 1 (retreat), not shift to slot 0.
        fs::write(
            &neurons,
            "\
id,type,nt_type,side
1,LC4,ACH,L
10,MDN,ACH,R
11,DNa01,ACH,L
12,DNa01,ACH,R
13,DNp01,ACH,L
14,DNp01,ACH,R
15,DNa02,ACH,L
16,DNa02,ACH,R
17,DNp03,ACH,L
",
        )
        .unwrap();
        fs::write(&synapses, "pre_id,post_id,weight\n1,10,50\n").unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).unwrap();
        let pools = conn.resolve_pools().unwrap();
        assert_eq!(pools.motor.len(), 8);
        assert!(
            pools.motor_labels[1].starts_with("MDN"),
            "MDN must remain in slot 1 (retreat), got {:?}",
            pools.motor_labels
        );
        assert!(
            pools.motor_labels[0].starts_with("DNp03"),
            "missing slot 0 should be backfilled with fallback DN, got {:?}",
            pools.motor_labels
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_from_csv_rejects_duplicate_or_empty_ids() {
        let dir = temp_dir("dup_empty_id");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(&synapses, "pre_id,post_id,weight\n").unwrap();

        fs::write(&neurons, "id,type,nt_type\n1,LC4,ACH\n1,LC6,ACH\n").unwrap();
        assert!(
            load_from_csv(&neurons, &synapses, None, NormalizeMode::None).is_err(),
            "duplicate neuron ID must error"
        );

        fs::write(&neurons, "id,type,nt_type\n,LC4,ACH\n").unwrap();
        assert!(
            load_from_csv(&neurons, &synapses, None, NormalizeMode::None).is_err(),
            "empty neuron ID must error"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_from_csv_rejects_non_finite_weights() {
        let dir = temp_dir("nan_weight");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(&neurons, "id,type,nt_type\n1,LC4,ACH\n2,DNp01,ACH\n").unwrap();

        fs::write(&synapses, "pre_id,post_id,weight\n1,2,nan\n").unwrap();
        assert!(
            load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).is_err(),
            "NaN weight must error"
        );

        fs::write(&synapses, "pre_id,post_id,weight\n1,2,inf\n").unwrap();
        assert!(
            load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).is_err(),
            "infinite weight must error"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sensory_channels_classify_lc_types_and_mirror_on_p2() {
        let dir = temp_dir("sensory_channels");
        let neurons = dir.join("neurons.csv");
        let synapses = dir.join("synapses.csv");
        fs::write(
            &neurons,
            "\
id,type,nt_type,side
1,LC4,ACH,L
2,LPLC2,ACH,R
3,LC10a,ACH,L
4,LC10d,ACH,R
10,DNp09,ACH,L
11,MDN,ACH,R
12,DNa01,ACH,L
13,DNa01,ACH,R
14,DNp01,ACH,L
15,DNp01,ACH,R
16,DNa02,ACH,L
17,DNa02,ACH,R
",
        )
        .unwrap();
        fs::write(&synapses, "pre_id,post_id,weight\n1,10,10\n").unwrap();

        let conn = load_from_csv(&neurons, &synapses, None, NormalizeMode::Log1pRow).unwrap();
        let pools = conn.resolve_pools().unwrap();
        assert_eq!(pools.sensory_channels.len(), 4);
        assert_eq!(pools.sensory_channels[0].modality, SensoryModality::Looming);
        assert_eq!(pools.sensory_channels[0].hemifield, VisualHemifield::Left);
        assert_eq!(pools.sensory_channels[1].modality, SensoryModality::Looming);
        assert_eq!(pools.sensory_channels[1].hemifield, VisualHemifield::Right);
        assert_eq!(pools.sensory_channels[2].modality, SensoryModality::Motion);
        assert_eq!(pools.sensory_channels[2].hemifield, VisualHemifield::Left);
        assert_eq!(pools.sensory_channels[3].modality, SensoryModality::Motion);
        assert_eq!(pools.sensory_channels[3].hemifield, VisualHemifield::Right);

        // Screen-left looming drives LC4(L) > LPLC2(R) on P1, and mirrors to LPLC2(R) > LC4(L) on P2.
        let mut vis = VisualFeatures {
            looming_left: 0.9,
            looming_right: 0.0,
            motion_left: 0.8,
            motion_right: 0.0,
            ..Default::default()
        };
        vis.looming_grid[0] = 0.9;
        vis.motion_grid[0] = 0.8;

        let mut p1_curr = vec![0.0; 4];
        encode_sensory_currents(&pools.sensory_channels, &vis, 1.0, 1.0, true, &mut p1_curr);
        assert!(p1_curr[0] > p1_curr[1] + 0.5, "P1 looming L>R: {p1_curr:?}");
        assert!(p1_curr[2] > p1_curr[3] + 0.5, "P1 motion L>R: {p1_curr:?}");

        let mut p2_curr = vec![0.0; 4];
        encode_sensory_currents(&pools.sensory_channels, &vis, 1.0, 1.0, false, &mut p2_curr);
        assert!(p2_curr[1] > p2_curr[0] + 0.5, "P2 looming R>L: {p2_curr:?}");
        assert!(p2_curr[3] > p2_curr[2] + 0.5, "P2 motion R>L: {p2_curr:?}");

        let _ = fs::remove_dir_all(&dir);
    }
}
