use std::collections::VecDeque;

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

/// Estimate the `[0.0, 1.0]` fraction of a health bar that is still filled,
/// scanning outward from `anchor` (`Left` for P1, `Right` for P2) with a
/// column-gap tolerance so stray pixels on the far edge cannot inflate HP.
pub fn health_fraction(frame: &Frame, anchor: Anchor, min_col_fill: f64, max_gap: usize) -> f64 {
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
            last_filled = step as isize;
            gap = 0;
        } else {
            gap += 1;
            if gap > max_gap {
                break;
            }
        }
    }

    (last_filled + 1) as f64 / w as f64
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
}
