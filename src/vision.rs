use std::collections::VecDeque;

pub const OPTIC_GRID_W: usize = 16;
pub const OPTIC_GRID_H: usize = 8;
pub const OPTIC_GRID_LEN: usize = OPTIC_GRID_W * OPTIC_GRID_H;

/// Structured visual features extracted from the `play_area` retinotopic optic-flow grid.
#[derive(Debug, Clone)]
pub struct VisualFeatures {
    /// Motion energy in `[0.0, 1.0]` for screen-left, center, and screen-right regions.
    pub motion_left: f64,
    pub motion_center: f64,
    pub motion_right: f64,
    /// Positive radial expansion (LPLC2-like looming) in `[0.0, 1.0]` per region.
    pub looming_left: f64,
    pub looming_center: f64,
    pub looming_right: f64,
    /// Peak combined looming threat in `[0.0, 1.0]` (used for defensive block bias).
    pub looming_peak: f64,
    /// Mean horizontal optical flow per hemifield in `[-1.0, 1.0]` (`+` = rightward).
    pub flow_x_left: f64,
    pub flow_x_right: f64,
    /// Mean vertical optical flow in `[-1.0, 1.0]` (`+` = downward).
    pub flow_y: f64,
    /// Per-cell motion energy (`OPTIC_GRID_W * OPTIC_GRID_H`, row-major) in `[0.0, 1.0]`.
    pub motion_grid: [f32; OPTIC_GRID_LEN],
    /// Per-cell optical flow `(vx, vy)` (`OPTIC_GRID_W * OPTIC_GRID_H`, row-major) in `[-1.0, 1.0]`.
    pub flow_grid: [(f32, f32); OPTIC_GRID_LEN],
    /// Per-cell positive looming response (`OPTIC_GRID_W * OPTIC_GRID_H`, row-major) in `[0.0, 1.0]`.
    pub looming_grid: [f32; OPTIC_GRID_LEN],
}

impl Default for VisualFeatures {
    fn default() -> Self {
        Self {
            motion_left: 0.0,
            motion_center: 0.0,
            motion_right: 0.0,
            looming_left: 0.0,
            looming_center: 0.0,
            looming_right: 0.0,
            looming_peak: 0.0,
            flow_x_left: 0.0,
            flow_x_right: 0.0,
            flow_y: 0.0,
            motion_grid: [0.0; OPTIC_GRID_LEN],
            flow_grid: [(0.0, 0.0); OPTIC_GRID_LEN],
            looming_grid: [0.0; OPTIC_GRID_LEN],
        }
    }
}

/// Fast pure-Rust retinotopic fly-vision front-end.
///
/// Downsamples `play_area` to a `16x8` ommatidia-like luminance grid, computes
/// regularized 3x3 Lucas-Kanade optical flow `(vx, vy)` and temporal motion energy,
/// and applies a 4-arm radial outward matched filter (inspired by *Drosophila* `LPLC2`)
/// to isolate true looming expansion from pure translation or recession.
#[derive(Debug, Clone)]
pub struct FlyVisionEncoder {
    prev_luma: Option<[f32; OPTIC_GRID_LEN]>,
    curr_luma: [f32; OPTIC_GRID_LEN],
    temporal_alpha: f64,
    features: VisualFeatures,
}

impl Default for FlyVisionEncoder {
    fn default() -> Self {
        Self::new(0.65)
    }
}

impl FlyVisionEncoder {
    pub fn new(temporal_alpha: f64) -> Self {
        Self {
            prev_luma: None,
            curr_luma: [0.0; OPTIC_GRID_LEN],
            temporal_alpha: temporal_alpha.clamp(0.05, 1.0),
            features: VisualFeatures::default(),
        }
    }

    pub fn reset(&mut self) {
        self.prev_luma = None;
        self.curr_luma.fill(0.0);
        self.features = VisualFeatures::default();
    }

    pub fn last_features(&self) -> &VisualFeatures {
        &self.features
    }

    /// Downsample BGRA frame into `OPTIC_GRID_W x OPTIC_GRID_H` normalized luminance `[0.0, 1.0]`.
    /// Samples up to 4x4 interior pixels per cell so runtime stays O(1) (~2k pixels) at any resolution.
    fn downsample_luma(frame: &Frame, out: &mut [f32; OPTIC_GRID_LEN]) -> bool {
        if !frame.is_valid() {
            return false;
        }
        let w = frame.width;
        let h = frame.height;

        for gy in 0..OPTIC_GRID_H {
            let y0 = (gy * h) / OPTIC_GRID_H;
            let y1 = (((gy + 1) * h) / OPTIC_GRID_H).max(y0 + 1).min(h);
            let y_span = y1 - y0;
            let y_step = (y_span / 4).max(1);

            for gx in 0..OPTIC_GRID_W {
                let x0 = (gx * w) / OPTIC_GRID_W;
                let x1 = (((gx + 1) * w) / OPTIC_GRID_W).max(x0 + 1).min(w);
                let x_span = x1 - x0;
                let x_step = (x_span / 4).max(1);

                let mut sum = 0.0f32;
                let mut count = 0u32;

                let mut y = y0;
                while y < y1 {
                    let row_off = y * w;
                    let mut x = x0;
                    while x < x1 {
                        let off = (row_off + x) * 4;
                        let b = frame.bgra[off] as f32;
                        let g = frame.bgra[off + 1] as f32;
                        let r = frame.bgra[off + 2] as f32;
                        sum += (0.114 * b + 0.587 * g + 0.299 * r) * (1.0 / 255.0);
                        count += 1;
                        x += x_step;
                    }
                    y += y_step;
                }

                out[gy * OPTIC_GRID_W + gx] = if count > 0 { sum / count as f32 } else { 0.0 };
            }
        }
        true
    }

    pub fn update(&mut self, play_area: &Frame) -> &VisualFeatures {
        if !Self::downsample_luma(play_area, &mut self.curr_luma) {
            return &self.features;
        }

        let Some(prev) = self.prev_luma else {
            self.prev_luma = Some(self.curr_luma);
            self.features = VisualFeatures::default();
            return &self.features;
        };

        let mut avg = [0.0f32; OPTIC_GRID_LEN];
        let mut it = [0.0f32; OPTIC_GRID_LEN];
        let mut ix = [0.0f32; OPTIC_GRID_LEN];
        let mut iy = [0.0f32; OPTIC_GRID_LEN];
        let mut motion_grid = [0.0f32; OPTIC_GRID_LEN];

        const NOISE_FLOOR: f32 = 0.02;
        for i in 0..OPTIC_GRID_LEN {
            avg[i] = 0.5 * (self.curr_luma[i] + prev[i]);
            let diff = self.curr_luma[i] - prev[i];
            it[i] = if diff.abs() > NOISE_FLOOR { diff } else { 0.0 };
            motion_grid[i] = ((diff.abs() - NOISE_FLOOR).max(0.0) * 3.0).clamp(0.0, 1.0);
        }

        // Spatial gradients on temporally averaged grid
        for y in 0..OPTIC_GRID_H {
            for x in 0..OPTIC_GRID_W {
                let idx = y * OPTIC_GRID_W + x;
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(OPTIC_GRID_W - 1);
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(OPTIC_GRID_H - 1);
                let dx_denom = (xp - xm).max(1) as f32;
                let dy_denom = (yp - ym).max(1) as f32;
                ix[idx] = (avg[y * OPTIC_GRID_W + xp] - avg[y * OPTIC_GRID_W + xm]) / dx_denom;
                iy[idx] = (avg[yp * OPTIC_GRID_W + x] - avg[ym * OPTIC_GRID_W + x]) / dy_denom;
            }
        }

        // Regularized 3x3 Lucas-Kanade optical flow
        let mut flow_grid = [(0.0f32, 0.0f32); OPTIC_GRID_LEN];
        const REG_LAMBDA: f32 = 0.02;
        const MIN_TEMPORAL_ENERGY: f32 = 1e-4;

        for y in 0..OPTIC_GRID_H {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(OPTIC_GRID_H - 1);
            for x in 0..OPTIC_GRID_W {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(OPTIC_GRID_W - 1);

                let mut sxx = REG_LAMBDA;
                let mut syy = REG_LAMBDA;
                let mut sxy = 0.0f32;
                let mut sxt = 0.0f32;
                let mut syt = 0.0f32;
                let mut stt = 0.0f32;

                for ny in y0..=y1 {
                    let row = ny * OPTIC_GRID_W;
                    for nx in x0..=x1 {
                        let k = row + nx;
                        let gx = ix[k];
                        let gy = iy[k];
                        let gt = it[k];
                        sxx += gx * gx;
                        syy += gy * gy;
                        sxy += gx * gy;
                        sxt += gx * gt;
                        syt += gy * gt;
                        stt += gt * gt;
                    }
                }

                if stt < MIN_TEMPORAL_ENERGY {
                    continue;
                }
                let det = sxx * syy - sxy * sxy;
                if det.abs() < 1e-6 {
                    continue;
                }
                let vx = ((-syy * sxt + sxy * syt) / det).clamp(-1.0, 1.0);
                let vy = ((sxy * sxt - sxx * syt) / det).clamp(-1.0, 1.0);
                flow_grid[y * OPTIC_GRID_W + x] = (vx, vy);
            }
        }

        // LPLC2-inspired 4-arm radial outward expansion detector across independent H/V radii 1..=3.
        // Requires BOTH opposing horizontal outward flow (left<0 & right>0) AND opposing vertical
        // outward flow (up<0 & down>0), cleanly rejecting pure translation and shrinking objects
        // while handling non-square looming silhouettes (like advancing fighters).
        let mut looming_grid = [0.0f32; OPTIC_GRID_LEN];
        for y in 0..OPTIC_GRID_H {
            for x in 0..OPTIC_GRID_W {
                let mut best_h = 0.0f32;
                let mut best_v = 0.0f32;
                for r in 1..=3usize {
                    if x >= r && x + r < OPTIC_GRID_W {
                        let out_l = (-flow_grid[y * OPTIC_GRID_W + (x - r)].0).max(0.0);
                        let out_r = flow_grid[y * OPTIC_GRID_W + (x + r)].0.max(0.0);
                        best_h = best_h.max((out_l * out_r).sqrt());
                    }
                    if y >= r && y + r < OPTIC_GRID_H {
                        let out_u = (-flow_grid[(y - r) * OPTIC_GRID_W + x].1).max(0.0);
                        let out_d = flow_grid[(y + r) * OPTIC_GRID_W + x].1.max(0.0);
                        best_v = best_v.max((out_u * out_d).sqrt());
                    }
                }
                looming_grid[y * OPTIC_GRID_W + x] = (best_h * best_v).sqrt().clamp(0.0, 1.0);
            }
        }

        // Aggregate regional features: left (0..8), center (4..12), right (8..16)
        let region_stats = |x_start: usize, x_end: usize| -> (f64, f64, f64) {
            let mut m_sum = 0.0f64;
            let mut l_max = 0.0f64;
            let mut l_sum = 0.0f64;
            let mut vx_sum = 0.0f64;
            let mut count = 0usize;
            for y in 0..OPTIC_GRID_H {
                for x in x_start..x_end {
                    let k = y * OPTIC_GRID_W + x;
                    m_sum += motion_grid[k] as f64;
                    let lv = looming_grid[k] as f64;
                    l_sum += lv;
                    if lv > l_max {
                        l_max = lv;
                    }
                    vx_sum += flow_grid[k].0 as f64;
                    count += 1;
                }
            }
            let denom = count.max(1) as f64;
            // Boost regional motion mean (typical active fighters occupy ~15-35% of play_area)
            let motion = ((m_sum / denom) * 3.0).clamp(0.0, 1.0);
            // Blend peak and mean looming so localized incoming limbs still register cleanly
            let looming = (0.7 * l_max + 0.3 * (l_sum / denom) * 4.0).clamp(0.0, 1.0);
            let mean_vx = (vx_sum / denom).clamp(-1.0, 1.0);
            (motion, looming, mean_vx)
        };

        let (raw_ml, raw_ll, raw_vxl) = region_stats(0, OPTIC_GRID_W / 2);
        let (raw_mc, raw_lc, _) = region_stats(OPTIC_GRID_W / 4, (OPTIC_GRID_W * 3) / 4);
        let (raw_mr, raw_lr, raw_vxr) = region_stats(OPTIC_GRID_W / 2, OPTIC_GRID_W);
        let raw_vy = (flow_grid.iter().map(|&(_, vy)| vy as f64).sum::<f64>()
            / OPTIC_GRID_LEN as f64)
            .clamp(-1.0, 1.0);

        let a = self.temporal_alpha;
        let b = 1.0 - a;
        let f = &mut self.features;
        f.motion_left = a * raw_ml + b * f.motion_left;
        f.motion_center = a * raw_mc + b * f.motion_center;
        f.motion_right = a * raw_mr + b * f.motion_right;
        f.looming_left = a * raw_ll + b * f.looming_left;
        f.looming_center = a * raw_lc + b * f.looming_center;
        f.looming_right = a * raw_lr + b * f.looming_right;
        f.looming_peak = f.looming_left.max(f.looming_center).max(f.looming_right);
        f.flow_x_left = a * raw_vxl + b * f.flow_x_left;
        f.flow_x_right = a * raw_vxr + b * f.flow_x_right;
        f.flow_y = a * raw_vy + b * f.flow_y;
        f.motion_grid = motion_grid;
        f.flow_grid = flow_grid;
        f.looming_grid = looming_grid;

        self.prev_luma = Some(self.curr_luma);
        &self.features
    }
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    /// Tightly packed BGRA pixels (`width * height * 4` bytes).
    pub bgra: Vec<u8>,
}

impl Frame {
    pub fn new(width: usize, height: usize, bgra: Vec<u8>) -> Self {
        Self {
            width,
            height,
            bgra,
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self
                .width
                .checked_mul(self.height)
                .and_then(|px| px.checked_mul(4))
                .is_some_and(|needed| self.bgra.len() >= needed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Left,
    Right,
}

/// Convert 8-bit BGR to OpenCV-scale HSV (`H in 0..=179`, `S in 0..=255`, `V in 0..=255`).
#[inline]
fn bgr_to_hsv_opencv(b: u8, g: u8, r: u8) -> (u8, u8, u8) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    let v = max;
    let s = if max == 0 {
        0
    } else {
        ((delta as f64 / max as f64) * 255.0).round() as u8
    };

    let h = if delta == 0 {
        0
    } else {
        let df = delta as f64;
        let mut h_deg = if max == r {
            60.0 * ((g as f64 - b as f64) / df)
        } else if max == g {
            120.0 + 60.0 * ((b as f64 - r as f64) / df)
        } else {
            240.0 + 60.0 * ((r as f64 - g as f64) / df)
        };
        if h_deg < 0.0 {
            h_deg += 360.0;
        }
        let half = (h_deg / 2.0).round() as u16;
        if half >= 180 {
            0
        } else {
            half as u8
        }
    };

    (h, s, v)
}

#[inline]
fn is_healthy_bar_pixel(b: u8, g: u8, r: u8) -> bool {
    let (h, s, v) = bgr_to_hsv_opencv(b, g, r);
    s >= 80 && v >= 80 && (h <= 85 || (165..=179).contains(&h))
}

#[inline]
fn is_heat_bar_pixel(b: u8, g: u8, r: u8) -> bool {
    let (h, s, v) = bgr_to_hsv_opencv(b, g, r);
    s >= 80 && v >= 80 && (90..=130).contains(&h)
}

/// Estimate the `[0.0, 1.0]` fraction of Tekken 8's cyan/blue Heat gauge bar,
/// scanning outward from `anchor` (`Left` for P1, `Right` for P2).
pub fn heat_gauge_fraction(
    frame: &Frame,
    anchor: Anchor,
    min_col_fill: f64,
    max_gap: usize,
) -> f64 {
    if !frame.is_valid() {
        return 0.0;
    }
    let w = frame.width;
    let h = frame.height;
    let min_hits = (min_col_fill * h as f64).ceil() as usize;

    let mut gap = 0usize;
    let mut last_filled: isize = -1;

    for step in 0..w {
        let col = match anchor {
            Anchor::Left => step,
            Anchor::Right => w - 1 - step,
        };
        let mut hits = 0usize;
        for row in 0..h {
            let off = (row * w + col) * 4;
            if is_heat_bar_pixel(frame.bgra[off], frame.bgra[off + 1], frame.bgra[off + 2]) {
                hits += 1;
            }
        }
        if hits >= min_hits {
            last_filled = step as isize;
            gap = 0;
        } else {
            gap += 1;
            if gap > max_gap {
                break;
            }
        }
    }

    if last_filled < 0 {
        0.0
    } else {
        (last_filled as usize + 1) as f64 / w as f64
    }
}

/// Return true when fighter HP is inside Tekken 8's Rage window (`0.0 < hp <= 0.25`).
pub fn is_rage_active(hp_fraction: f64) -> bool {
    hp_fraction.is_finite() && hp_fraction > 0.0 && hp_fraction <= 0.25
}

/// Estimate the `[0.0, 1.0]` fraction of a health bar that is still filled,
/// scanning outward from `anchor` (`Left` for P1, `Right` for P2) with a
/// column-gap tolerance so stray pixels on the far edge cannot inflate HP.
pub fn health_fraction(frame: &Frame, anchor: Anchor, min_col_fill: f64, max_gap: usize) -> f64 {
    if !frame.is_valid() {
        return 0.0;
    }

    let w = frame.width;
    let h = frame.height;

    // When the user draws a loose/tall ROI around Tekken 8's thin HP strip,
    // lock onto the densest horizontal band so dark HUD padding above/below doesn't
    // starve the column-fill threshold.
    let (row_start, row_end) = if h > 16 {
        let band_h = (h / 3).clamp(8, 16);
        let mut row_counts = vec![0usize; h];
        for (row, count_slot) in row_counts.iter_mut().enumerate().take(h) {
            let row_off = row * w;
            let mut c = 0usize;
            for col in 0..w {
                let off = (row_off + col) * 4;
                if is_healthy_bar_pixel(frame.bgra[off], frame.bgra[off + 1], frame.bgra[off + 2]) {
                    c += 1;
                }
            }
            *count_slot = c;
        }
        let mut best_start = 0usize;
        let mut window_sum: usize = row_counts[..band_h].iter().sum();
        let mut best_sum = window_sum;
        for s in 1..=(h - band_h) {
            window_sum = window_sum + row_counts[s + band_h - 1] - row_counts[s - 1];
            if window_sum > best_sum {
                best_sum = window_sum;
                best_start = s;
            }
        }
        (best_start, best_start + band_h)
    } else {
        (0, h)
    };

    let band_len = (row_end - row_start).max(1);
    let min_hits = (min_col_fill * band_len as f64).ceil() as usize;
    let max_leading_pad = (w / 16).min(16);

    let mut gap = 0usize;
    let mut first_filled: Option<usize> = None;
    let mut last_filled: isize = -1;

    for step in 0..w {
        let col = match anchor {
            Anchor::Left => step,
            Anchor::Right => w - 1 - step,
        };

        let mut hits = 0usize;
        for row in row_start..row_end {
            let off = (row * w + col) * 4;
            let b = frame.bgra[off];
            let g = frame.bgra[off + 1];
            let r = frame.bgra[off + 2];
            if is_healthy_bar_pixel(b, g, r) {
                hits += 1;
            }
        }

        let is_filled = if min_col_fill <= 0.0 {
            true
        } else {
            hits >= min_hits.max(1)
        };

        if is_filled {
            if first_filled.is_none() {
                first_filled = Some(step);
            }
            last_filled = step as isize;
            gap = 0;
        } else if first_filled.is_none() {
            if step >= max_leading_pad {
                break;
            }
        } else {
            gap += 1;
            if gap > max_gap {
                break;
            }
        }
    }

    if last_filled < 0 {
        0.0
    } else {
        let start = first_filled.unwrap_or(0);
        let span = (w.saturating_sub(start)).max(1);
        ((last_filled as usize + 1).saturating_sub(start)) as f64 / span as f64
    }
}

#[derive(Debug, Clone)]
pub struct HealthTracker {
    last_value: Option<f64>,
    smoothing: f64,
}

impl HealthTracker {
    pub fn new(smoothing: f64) -> Self {
        Self {
            last_value: None,
            smoothing,
        }
    }

    /// Returns `(smoothed_value, delta)`. `delta < 0.0` indicates damage taken.
    pub fn update(&mut self, raw_fraction: f64) -> (f64, f64) {
        match self.last_value {
            None => {
                self.last_value = Some(raw_fraction);
                (raw_fraction, 0.0)
            }
            Some(prev) => {
                let smoothed = self.smoothing * raw_fraction + (1.0 - self.smoothing) * prev;
                let delta = smoothed - prev;
                self.last_value = Some(smoothed);
                (smoothed, delta)
            }
        }
    }
}

/// Placeholder distance estimator: pure-Rust Otsu threshold + 4-connected
/// component labeling returning normalized horizontal distance `[0.0, 1.0]`
/// between the two largest foreground blobs (or `0.5` if fewer than 2 exist).
pub fn estimate_distance(play_area: &Frame) -> f64 {
    if !play_area.is_valid() {
        return 0.5;
    }

    let w = play_area.width;
    let h = play_area.height;
    let total_px = w * h;

    let mut gray = vec![0u8; total_px];
    let mut hist = [0u32; 256];

    for (i, slot) in gray.iter_mut().enumerate() {
        let off = i * 4;
        let b = play_area.bgra[off] as f64;
        let g = play_area.bgra[off + 1] as f64;
        let r = play_area.bgra[off + 2] as f64;
        let lum = (0.114 * b + 0.587 * g + 0.299 * r)
            .round()
            .clamp(0.0, 255.0) as u8;
        *slot = lum;
        hist[lum as usize] += 1;
    }

    // Otsu threshold
    let total_f = total_px as f64;
    let mut sum_all = 0.0f64;
    for (bin, &count) in hist.iter().enumerate() {
        sum_all += bin as f64 * count as f64;
    }

    let mut sum_bg = 0.0f64;
    let mut weight_bg = 0.0f64;
    let mut best_var = 0.0f64;
    let mut best_thresh = 0u8;

    for (t, &count) in hist.iter().enumerate().take(255) {
        weight_bg += count as f64;
        if weight_bg == 0.0 {
            continue;
        }
        let weight_fg = total_f - weight_bg;
        if weight_fg == 0.0 {
            break;
        }
        sum_bg += t as f64 * count as f64;
        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum_all - sum_bg) / weight_fg;
        let diff = mean_bg - mean_fg;
        let between_var = weight_bg * weight_fg * diff * diff;
        if between_var > best_var {
            best_var = between_var;
            best_thresh = t as u8;
        }
    }

    if best_var <= 0.0 {
        return 0.5;
    }

    // 4-connected BFS to find the two largest foreground components
    let mut visited = vec![false; total_px];
    let mut queue = VecDeque::new();
    let mut top1: (usize, f64) = (0, 0.0);
    let mut top2: (usize, f64) = (0, 0.0);

    for start_y in 0..h {
        for start_x in 0..w {
            let start_idx = start_y * w + start_x;
            if visited[start_idx] || gray[start_idx] <= best_thresh {
                continue;
            }
            visited[start_idx] = true;
            queue.push_back((start_x, start_y));

            let mut area = 0usize;
            let mut sum_x = 0.0f64;

            while let Some((x, y)) = queue.pop_front() {
                area += 1;
                sum_x += x as f64;

                let neighbors = [
                    (x.wrapping_sub(1), y, x > 0),
                    (x + 1, y, x + 1 < w),
                    (x, y.wrapping_sub(1), y > 0),
                    (x, y + 1, y + 1 < h),
                ];
                for (nx, ny, in_bounds) in neighbors {
                    if !in_bounds {
                        continue;
                    }
                    let nidx = ny * w + nx;
                    if !visited[nidx] && gray[nidx] > best_thresh {
                        visited[nidx] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }

            let cx = sum_x / area as f64;
            if area > top1.0 {
                top2 = top1;
                top1 = (area, cx);
            } else if area > top2.0 {
                top2 = (area, cx);
            }
        }
    }

    if top2.0 == 0 {
        return 0.5;
    }

    ((top1.1 - top2.1).abs() / w as f64).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(w: usize, h: usize) -> Frame {
        Frame::new(w, h, vec![0u8; w * h * 4])
    }

    fn set_px(frame: &mut Frame, x: usize, y: usize, b: u8, g: u8, r: u8) {
        let off = (y * frame.width + x) * 4;
        frame.bgra[off] = b;
        frame.bgra[off + 1] = g;
        frame.bgra[off + 2] = r;
        frame.bgra[off + 3] = 255;
    }

    #[test]
    fn test_health_fraction_ignores_stray_noise_pixel_on_far_edge() {
        let mut crop = blank_frame(100, 10);
        for y in 0..10 {
            for x in 0..50 {
                set_px(&mut crop, x, y, 0, 255, 0);
            }
        }
        set_px(&mut crop, 99, 0, 0, 255, 0);
        let frac = health_fraction(&crop, Anchor::Left, 0.3, 2);
        assert!((0.48..=0.52).contains(&frac), "got {frac}");
    }

    #[test]
    fn test_health_fraction_supports_right_anchored_p2_bar() {
        let mut crop = blank_frame(100, 10);
        for y in 0..10 {
            for x in 70..100 {
                set_px(&mut crop, x, y, 0, 255, 0);
            }
        }
        let frac = health_fraction(&crop, Anchor::Right, 0.3, 2);
        assert!((0.28..=0.32).contains(&frac), "got {frac}");
    }

    #[test]
    fn test_health_fraction_empty_bar_and_malformed_frames_return_zero() {
        let mut crop = blank_frame(100, 10);
        for y in 0..10 {
            set_px(&mut crop, 99, y, 0, 255, 0);
        }
        assert_eq!(health_fraction(&crop, Anchor::Left, 0.3, 2), 0.0);

        let empty = Frame::new(0, 0, Vec::new());
        assert_eq!(health_fraction(&empty, Anchor::Left, 0.3, 2), 0.0);

        let truncated = Frame::new(10, 10, vec![0u8; 12]);
        assert_eq!(health_fraction(&truncated, Anchor::Left, 0.3, 2), 0.0);
    }

    #[test]
    fn test_health_fraction_detects_yellow_and_red_rage_health_and_gap_boundary() {
        let mut crop = blank_frame(100, 10);
        for y in 0..10 {
            for x in 0..20 {
                set_px(&mut crop, x, y, 0, 0, 220);
            }
            for x in 10..12 {
                set_px(&mut crop, x, y, 0, 0, 0);
            }
            for x in 25..30 {
                set_px(&mut crop, x, y, 0, 0, 220);
            }
        }
        let frac = health_fraction(&crop, Anchor::Left, 0.3, 2);
        assert!((0.18..=0.22).contains(&frac), "got {frac}");

        let mut ycrop = blank_frame(100, 10);
        for y in 0..10 {
            for x in 60..100 {
                set_px(&mut ycrop, x, y, 0, 220, 220);
            }
        }
        let yfrac = health_fraction(&ycrop, Anchor::Right, 0.3, 2);
        assert!((0.38..=0.42).contains(&yfrac), "got {yfrac}");
    }

    #[test]
    fn test_health_tracker_reports_negative_delta_on_damage() {
        let mut tracker = HealthTracker::new(0.5);
        let (v0, d0) = tracker.update(1.0);
        assert_eq!(v0, 1.0);
        assert_eq!(d0, 0.0);
        let (v1, d1) = tracker.update(0.6);
        assert!(v1 < 1.0 && d1 < 0.0);
    }

    #[test]
    fn test_estimate_distance_two_blobs_and_uniform_fallback() {
        let mut play = blank_frame(128, 64);
        for y in 20..50 {
            for x in 20..32 {
                set_px(&mut play, x, y, 255, 255, 255);
            }
            for x in 88..100 {
                set_px(&mut play, x, y, 255, 255, 255);
            }
        }
        let dist = estimate_distance(&play);
        // Centroids at ~25.5 and ~93.5 -> delta 68 / 128 = 0.53125
        assert!((0.50..=0.56).contains(&dist), "got {dist}");

        let uniform = blank_frame(64, 32);
        assert_eq!(estimate_distance(&uniform), 0.5);

        let truncated = Frame::new(64, 32, vec![0u8; 8]);
        assert_eq!(estimate_distance(&truncated), 0.5);
    }

    #[test]
    fn test_heat_gauge_fraction_and_rage_detection() {
        let mut f_p1 = blank_frame(100, 10);
        for y in 0..10 {
            for x in 0..60 {
                // Cyan/blue Tekken 8 Heat pixel (BGR)
                set_px(&mut f_p1, x, y, 255, 180, 20);
            }
        }
        assert!((heat_gauge_fraction(&f_p1, Anchor::Left, 0.3, 2) - 0.6).abs() < 0.02);

        let mut f_p2 = blank_frame(100, 10);
        for y in 0..10 {
            for x in 70..100 {
                set_px(&mut f_p2, x, y, 255, 180, 20);
            }
        }
        assert!((heat_gauge_fraction(&f_p2, Anchor::Right, 0.3, 2) - 0.3).abs() < 0.02);

        assert!(is_rage_active(0.20));
        assert!(!is_rage_active(0.50));
        assert!(!is_rage_active(0.0));
    }

    fn draw_box(frame: &mut Frame, x0: usize, y0: usize, x1: usize, y1: usize, val: u8) {
        for y in y0.min(frame.height)..y1.min(frame.height) {
            for x in x0.min(frame.width)..x1.min(frame.width) {
                set_px(frame, x, y, val, val, val);
            }
        }
    }

    #[test]
    fn test_fly_vision_detects_directional_optical_flow_without_false_looming() {
        let mut enc = FlyVisionEncoder::new(1.0);
        let mut f0 = blank_frame(128, 64);
        draw_box(&mut f0, 16, 16, 48, 48, 255);
        let mut f1 = blank_frame(128, 64);
        // Translate purely rightward by 1 grid cell (8px on 128px width)
        draw_box(&mut f1, 24, 16, 56, 48, 255);

        let _ = enc.update(&f0);
        let feat = enc.update(&f1);

        assert!(
            feat.flow_x_left > 0.05,
            "expected positive rightward optical flow in left half, got {}",
            feat.flow_x_left
        );
        assert!(
            feat.motion_left > feat.motion_right,
            "expected motion concentrated on left: L={}, R={}",
            feat.motion_left,
            feat.motion_right
        );
        assert!(
            feat.looming_peak < 0.05,
            "pure translation must not trigger false looming, got {}",
            feat.looming_peak
        );
    }

    #[test]
    fn test_fly_vision_detects_localized_looming_and_ignores_receding() {
        // Expanding box on the RIGHT half of play_area
        let mut enc = FlyVisionEncoder::new(1.0);
        let mut f0 = blank_frame(128, 64);
        draw_box(&mut f0, 88, 24, 104, 40, 255); // cols 11..13, rows 3..5
        let mut f1 = blank_frame(128, 64);
        draw_box(&mut f1, 80, 16, 112, 48, 255); // cols 10..14, rows 2..6

        let _ = enc.update(&f0);
        let loom_feat = enc.update(&f1);
        assert!(
            loom_feat.looming_right > 0.35,
            "expected strong looming on right half, got {}",
            loom_feat.looming_right
        );
        assert!(
            loom_feat.looming_right > loom_feat.looming_left * 3.0,
            "looming should be localized to right half: L={}, R={}",
            loom_feat.looming_left,
            loom_feat.looming_right
        );

        // Now reverse (shrink/recede): f1 -> f0 must NOT trigger looming
        let mut shrink_enc = FlyVisionEncoder::new(1.0);
        let _ = shrink_enc.update(&f1);
        let shrink_feat = shrink_enc.update(&f0);
        assert!(
            shrink_feat.looming_peak < 0.05,
            "receding/shrinking object must not trigger looming, got {}",
            shrink_feat.looming_peak
        );
    }
}
