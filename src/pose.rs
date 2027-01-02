use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::vision::Frame;

/// COCO 17-keypoint indices matching YOLOv8n-pose / MoveNet outputs.
pub mod kp {
    pub const NOSE: usize = 0;
    pub const L_SHOULDER: usize = 5;
    pub const R_SHOULDER: usize = 6;
    pub const L_ELBOW: usize = 7;
    pub const R_ELBOW: usize = 8;
    pub const L_WRIST: usize = 9;
    pub const R_WRIST: usize = 10;
    pub const L_HIP: usize = 11;
    pub const R_HIP: usize = 12;
    pub const L_KNEE: usize = 13;
    pub const R_KNEE: usize = 14;
    pub const L_ANKLE: usize = 15;
    pub const R_ANKLE: usize = 16;
    pub const COUNT: usize = 17;
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub conf: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseKeypoints {
    /// Normalized `[0.0, 1.0]` bounding box `[x0, y0, x1, y1]`.
    pub bbox: [f32; 4],
    pub score: f32,
    pub points: [Keypoint; kp::COUNT],
}

impl Default for PoseKeypoints {
    fn default() -> Self {
        Self {
            bbox: [0.0; 4],
            score: 0.0,
            points: [Keypoint::default(); kp::COUNT],
        }
    }
}

impl PoseKeypoints {
    pub fn center_x(&self) -> f32 {
        0.5 * (self.bbox[0] + self.bbox[2])
    }

    pub fn height(&self) -> f32 {
        (self.bbox[3] - self.bbox[1]).max(0.0)
    }

    pub fn width(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0)
    }

    /// True when the fighter is knocked down / grounded (horizontal aspect or low head/hip).
    pub fn is_grounded(&self) -> bool {
        let h = self.height();
        let w = self.width();
        let nose = self.points[kp::NOSE];
        let low_head = nose.conf >= 0.25 && nose.y >= 0.72;
        let flat_box = h > 0.0 && h < 0.24 && w > h * 1.35 && self.bbox[3] >= 0.72;
        low_head || flat_box
    }
}

/// Decode a raw YOLOv8n-pose ONNX output tensor of shape `[56, num_boxes]` (channels-first,
/// `4 bbox + 1 objectness + 17 * 3 keypoints`) into normalized `PoseKeypoints`, sorted by
/// descending confidence with greedy NMS.
pub fn decode_yolov8_pose_output(
    output: &[f32],
    num_boxes: usize,
    img_w: f32,
    img_h: f32,
    conf_thresh: f32,
) -> Vec<PoseKeypoints> {
    const CHANNELS: usize = 56;
    if num_boxes == 0 || output.len() < CHANNELS * num_boxes || img_w <= 0.0 || img_h <= 0.0 {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    for b in 0..num_boxes {
        let score = output[4 * num_boxes + b];
        if !score.is_finite() || score < conf_thresh {
            continue;
        }
        let cx = output[b] / img_w;
        let cy = output[num_boxes + b] / img_h;
        let bw = (output[2 * num_boxes + b] / img_w).max(0.0);
        let bh = (output[3 * num_boxes + b] / img_h).max(0.0);
        let bbox = [
            (cx - 0.5 * bw).clamp(0.0, 1.0),
            (cy - 0.5 * bh).clamp(0.0, 1.0),
            (cx + 0.5 * bw).clamp(0.0, 1.0),
            (cy + 0.5 * bh).clamp(0.0, 1.0),
        ];

        let mut points = [Keypoint::default(); kp::COUNT];
        for (k, pt) in points.iter_mut().enumerate() {
            let base = 5 + k * 3;
            pt.x = (output[base * num_boxes + b] / img_w).clamp(0.0, 1.0);
            pt.y = (output[(base + 1) * num_boxes + b] / img_h).clamp(0.0, 1.0);
            pt.conf = output[(base + 2) * num_boxes + b].clamp(0.0, 1.0);
        }
        candidates.push(PoseKeypoints {
            bbox,
            score,
            points,
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Greedy IoU NMS keeping up to 2 fighters
    let mut kept: Vec<PoseKeypoints> = Vec::with_capacity(2);
    for cand in candidates {
        let overlaps = kept.iter().any(|k| bbox_iou(k.bbox, cand.bbox) > 0.45);
        if !overlaps {
            kept.push(cand);
            if kept.len() >= 2 {
                break;
            }
        }
    }
    kept
}

fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-6 {
        0.0
    } else {
        inter / union
    }
}

/// Pure-Rust zero-dependency fallback pose estimator splitting `play_area` into left/right
/// foreground silhouettes so Phase 5 defense/okizeme/wall pipelines run even without ONNX weights.
pub fn extract_heuristic_poses(frame: &Frame) -> (Option<PoseKeypoints>, Option<PoseKeypoints>) {
    if !frame.is_valid() || frame.width < 8 || frame.height < 8 {
        return (None, None);
    }
    let w = frame.width;
    let h = frame.height;
    let mid = w / 2;

    let scan_half = |x_start: usize, x_end: usize| -> Option<PoseKeypoints> {
        let mut min_x = x_end;
        let mut max_x = x_start;
        let mut min_y = h;
        let mut max_y = 0usize;
        let mut count = 0usize;

        for y in 0..h {
            for x in x_start..x_end {
                let off = (y * w + x) * 4;
                let luma = (frame.bgra[off] as u16
                    + frame.bgra[off + 1] as u16
                    + frame.bgra[off + 2] as u16)
                    / 3;
                if luma >= 96 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    count += 1;
                }
            }
        }
        if count < 12 || max_x <= min_x || max_y <= min_y {
            return None;
        }
        let x0 = min_x as f32 / w as f32;
        let y0 = min_y as f32 / h as f32;
        let x1 = (max_x + 1) as f32 / w as f32;
        let y1 = (max_y + 1) as f32 / h as f32;
        let cx = 0.5 * (x0 + x1);
        let bh = y1 - y0;
        let bw = x1 - x0;

        let mut points = [Keypoint::default(); kp::COUNT];
        points[kp::NOSE] = Keypoint {
            x: cx,
            y: y0 + 0.12 * bh,
            conf: 0.6,
        };
        points[kp::L_SHOULDER] = Keypoint {
            x: cx - 0.18 * bw,
            y: y0 + 0.28 * bh,
            conf: 0.6,
        };
        points[kp::R_SHOULDER] = Keypoint {
            x: cx + 0.18 * bw,
            y: y0 + 0.28 * bh,
            conf: 0.6,
        };
        points[kp::L_WRIST] = Keypoint {
            x: x0 + 0.15 * bw,
            y: y0 + 0.42 * bh,
            conf: 0.5,
        };
        points[kp::R_WRIST] = Keypoint {
            x: x1 - 0.15 * bw,
            y: y0 + 0.42 * bh,
            conf: 0.5,
        };
        points[kp::L_HIP] = Keypoint {
            x: cx - 0.15 * bw,
            y: y0 + 0.55 * bh,
            conf: 0.6,
        };
        points[kp::R_HIP] = Keypoint {
            x: cx + 0.15 * bw,
            y: y0 + 0.55 * bh,
            conf: 0.6,
        };
        points[kp::L_ANKLE] = Keypoint {
            x: x0 + 0.2 * bw,
            y: y1 - 0.05 * bh,
            conf: 0.5,
        };
        points[kp::R_ANKLE] = Keypoint {
            x: x1 - 0.2 * bw,
            y: y1 - 0.05 * bh,
            conf: 0.5,
        };

        Some(PoseKeypoints {
            bbox: [x0, y0, x1, y1],
            score: 0.6,
            points,
        })
    };

    (scan_half(0, mid), scan_half(mid, w))
}

/// Detect bright block-spark flash intensity `[0.0, 1.0]` in the central clash zone of `play_area`.
pub fn detect_block_spark(frame: &Frame) -> f64 {
    if !frame.is_valid() || frame.width < 8 || frame.height < 8 {
        return 0.0;
    }
    let w = frame.width;
    let h = frame.height;
    let x0 = w / 4;
    let x1 = (w * 3) / 4;
    let y0 = h / 6;
    let y1 = (h * 5) / 6;
    let mut bright_blue_white = 0usize;
    let mut total = 0usize;

    for y in y0..y1 {
        for x in x0..x1 {
            let off = (y * w + x) * 4;
            let b = frame.bgra[off];
            let g = frame.bgra[off + 1];
            let r = frame.bgra[off + 2];
            // Tekken 8 guard sparks are intense cyan-white flashes
            if b >= 220 && g >= 200 && r >= 160 {
                bright_blue_white += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        ((bright_blue_white as f64 / total as f64) * 6.0).clamp(0.0, 1.0)
    }
}

/// Tekken punish-window buckets for frame-tight punishment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PunishBucket {
    #[default]
    None,
    Safe,
    Punish10to12,
    Punish13to14,
    Punish15Plus,
}

impl PunishBucket {
    pub fn from_frame_advantage(frame_advantage: i32) -> Self {
        if frame_advantage <= -15 {
            PunishBucket::Punish15Plus
        } else if frame_advantage <= -13 {
            PunishBucket::Punish13to14
        } else if frame_advantage <= -10 {
            PunishBucket::Punish10to12
        } else {
            PunishBucket::Safe
        }
    }
}

/// Throw-break input derived from opponent arm-extension symmetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThrowBreak {
    #[default]
    None,
    Break1,
    Break2,
    Break12,
}

/// High-level matchup, defense, and situational channels derived from 2D pose + temporal window.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MatchupSignals {
    pub low_threat: f64,
    pub high_threat: f64,
    pub mid_threat: f64,
    pub throw_break: ThrowBreak,
    pub string_starter_active: bool,
    pub punish_bucket: PunishBucket,
    pub block_spark: f64,
    pub opponent_grounded: bool,
    pub self_grounded: bool,
    /// Proximity of self fighter to nearest stage wall in `[0.0, 1.0]`.
    pub wall_proximity: f64,
}

#[derive(Debug, Clone, Copy)]
struct OppFrameSample {
    l_wrist: Keypoint,
    r_wrist: Keypoint,
    l_ankle: Keypoint,
    r_ankle: Keypoint,
    shoulder_y: f32,
    hip_y: f32,
    center_x: f32,
}

/// Sliding-window (8–20 frame) temporal pose move/string & defense classifier.
#[derive(Debug, Clone)]
pub struct TemporalMoveClassifier {
    window_len: usize,
    history: VecDeque<OppFrameSample>,
    recent_attack_energy: f64,
    string_timer: u8,
}

impl TemporalMoveClassifier {
    pub fn new(window_len: usize) -> Self {
        let len = window_len.clamp(8, 20);
        Self {
            window_len: len,
            history: VecDeque::with_capacity(len),
            recent_attack_energy: 0.0,
            string_timer: 0,
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.recent_attack_energy = 0.0;
        self.string_timer = 0;
    }

    pub fn update(
        &mut self,
        self_pose: Option<&PoseKeypoints>,
        opp_pose: Option<&PoseKeypoints>,
        facing_right: bool,
        block_spark: f64,
    ) -> MatchupSignals {
        let mut sig = MatchupSignals {
            block_spark: block_spark.clamp(0.0, 1.0),
            ..MatchupSignals::default()
        };

        if let Some(sp) = self_pose {
            sig.self_grounded = sp.is_grounded();
            let edge_dist = sp.center_x().min(1.0 - sp.center_x()).clamp(0.0, 0.5);
            sig.wall_proximity = ((0.22 - edge_dist) / 0.22).clamp(0.0, 1.0) as f64;
        }

        let Some(op) = opp_pose else {
            self.recent_attack_energy *= 0.85;
            return sig;
        };

        sig.opponent_grounded = op.is_grounded();

        let shoulder_y = 0.5 * (op.points[kp::L_SHOULDER].y + op.points[kp::R_SHOULDER].y);
        let hip_y = 0.5 * (op.points[kp::L_HIP].y + op.points[kp::R_HIP].y);
        let sample = OppFrameSample {
            l_wrist: op.points[kp::L_WRIST],
            r_wrist: op.points[kp::R_WRIST],
            l_ankle: op.points[kp::L_ANKLE],
            r_ankle: op.points[kp::R_ANKLE],
            shoulder_y,
            hip_y,
            center_x: op.center_x(),
        };

        if let Some(prev) = self.history.back().copied() {
            // Opponent attacks toward us: if we face right, opponent attacks leftward (-dx)
            let toward_sign = if facing_right { -1.0f32 } else { 1.0f32 };

            let l_arm_vel = ((sample.l_wrist.x - prev.l_wrist.x) * toward_sign).max(0.0);
            let r_arm_vel = ((sample.r_wrist.x - prev.r_wrist.x) * toward_sign).max(0.0);
            let l_leg_vel = ((sample.l_ankle.x - prev.l_ankle.x) * toward_sign).max(0.0);
            let r_leg_vel = ((sample.r_ankle.x - prev.r_ankle.x) * toward_sign).max(0.0);

            let max_arm_vel = l_arm_vel.max(r_arm_vel);
            let max_leg_vel = l_leg_vel.max(r_leg_vel);

            // Height classification
            let active_wrist_y = if l_arm_vel >= r_arm_vel {
                sample.l_wrist.y
            } else {
                sample.r_wrist.y
            };
            let active_ankle_y = if l_leg_vel >= r_leg_vel {
                sample.l_ankle.y
            } else {
                sample.r_ankle.y
            };

            if max_leg_vel >= 0.035 && active_ankle_y >= sample.hip_y + 0.12 {
                sig.low_threat = ((max_leg_vel * 12.0) as f64).clamp(0.0, 1.0);
            }
            if max_arm_vel >= 0.035 {
                if active_wrist_y <= sample.shoulder_y + 0.05 {
                    sig.high_threat = ((max_arm_vel * 12.0) as f64).clamp(0.0, 1.0);
                    self.string_timer = 12;
                } else if active_wrist_y <= sample.hip_y + 0.08 {
                    sig.mid_threat = ((max_arm_vel * 12.0) as f64).clamp(0.0, 1.0);
                } else {
                    sig.low_threat = sig
                        .low_threat
                        .max(((max_arm_vel * 10.0) as f64).clamp(0.0, 1.0));
                }
            }

            // Throw detection: sustained forward reach of wrists at shoulder/chest height
            let l_reach = ((sample.l_wrist.x - sample.center_x) * toward_sign).max(0.0);
            let r_reach = ((sample.r_wrist.x - sample.center_x) * toward_sign).max(0.0);
            let chest_band = (sample.l_wrist.y - sample.shoulder_y).abs() <= 0.10
                && (sample.r_wrist.y - sample.shoulder_y).abs() <= 0.10;
            if chest_band && (l_reach >= 0.12 || r_reach >= 0.12) && max_arm_vel >= 0.02 {
                sig.throw_break =
                    if l_reach >= 0.11 && r_reach >= 0.11 && (l_reach - r_reach).abs() < 0.04 {
                        ThrowBreak::Break12
                    } else if l_reach > r_reach {
                        ThrowBreak::Break1
                    } else {
                        ThrowBreak::Break2
                    };
            }

            let step_energy = (max_arm_vel.max(max_leg_vel) * 14.0) as f64;
            self.recent_attack_energy = (self.recent_attack_energy * 0.85).max(step_energy);
        }

        if self.string_timer > 0 {
            self.string_timer -= 1;
            sig.string_starter_active = true;
        }

        // Block-spark + recent attack heaviness -> punish bucket estimate
        if sig.block_spark >= 0.35 {
            sig.punish_bucket = if self.recent_attack_energy >= 1.25 {
                PunishBucket::Punish15Plus
            } else if self.recent_attack_energy >= 0.85 {
                PunishBucket::Punish13to14
            } else if self.recent_attack_energy >= 0.50 {
                PunishBucket::Punish10to12
            } else {
                PunishBucket::Safe
            };
        }

        if self.history.len() >= self.window_len {
            self.history.pop_front();
        }
        self.history.push_back(sample);

        sig
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_standing_pose(cx: f32) -> PoseKeypoints {
        let mut p = PoseKeypoints {
            bbox: [cx - 0.08, 0.25, cx + 0.08, 0.88],
            score: 0.95,
            points: [Keypoint::default(); kp::COUNT],
        };
        p.points[kp::NOSE] = Keypoint {
            x: cx,
            y: 0.30,
            conf: 0.9,
        };
        p.points[kp::L_SHOULDER] = Keypoint {
            x: cx - 0.03,
            y: 0.40,
            conf: 0.9,
        };
        p.points[kp::R_SHOULDER] = Keypoint {
            x: cx + 0.03,
            y: 0.40,
            conf: 0.9,
        };
        p.points[kp::L_WRIST] = Keypoint {
            x: cx - 0.04,
            y: 0.44,
            conf: 0.9,
        };
        p.points[kp::R_WRIST] = Keypoint {
            x: cx + 0.04,
            y: 0.44,
            conf: 0.9,
        };
        p.points[kp::L_HIP] = Keypoint {
            x: cx - 0.03,
            y: 0.60,
            conf: 0.9,
        };
        p.points[kp::R_HIP] = Keypoint {
            x: cx + 0.03,
            y: 0.60,
            conf: 0.9,
        };
        p.points[kp::L_ANKLE] = Keypoint {
            x: cx - 0.03,
            y: 0.85,
            conf: 0.9,
        };
        p.points[kp::R_ANKLE] = Keypoint {
            x: cx + 0.03,
            y: 0.85,
            conf: 0.9,
        };
        p
    }

    #[test]
    fn test_yolov8_pose_decoder_extracts_normalized_keypoints() {
        let num_boxes = 2usize;
        let mut tensor = vec![0.0f32; 56 * num_boxes];
        // Box 0: high score fighter at center (320, 180) on 640x360
        tensor[0] = 320.0;
        tensor[num_boxes] = 180.0;
        tensor[2 * num_boxes] = 128.0;
        tensor[3 * num_boxes] = 240.0;
        tensor[4 * num_boxes] = 0.92;
        // Nose keypoint (k=0 -> base=5)
        tensor[5 * num_boxes] = 320.0;
        tensor[6 * num_boxes] = 90.0;
        tensor[7 * num_boxes] = 0.98;

        let poses = decode_yolov8_pose_output(&tensor, num_boxes, 640.0, 360.0, 0.5);
        assert_eq!(poses.len(), 1);
        assert!((poses[0].center_x() - 0.5).abs() < 1e-4);
        assert!((poses[0].points[kp::NOSE].y - 0.25).abs() < 1e-4);
    }

    #[test]
    fn test_temporal_classifier_detects_low_high_throw_punish_oki_and_wall() {
        let mut clf = TemporalMoveClassifier::new(16);
        let self_near_wall = make_standing_pose(0.10);
        let opp_idle = make_standing_pose(0.65);

        let s0 = clf.update(Some(&self_near_wall), Some(&opp_idle), true, 0.0);
        assert!(
            s0.wall_proximity > 0.45,
            "Expected high wall proximity near left edge"
        );
        assert!(!s0.opponent_grounded);

        // Opponent throws a fast low kick leftward toward P1
        let mut opp_low = opp_idle.clone();
        opp_low.points[kp::L_ANKLE].x -= 0.08;
        let s_low = clf.update(Some(&self_near_wall), Some(&opp_low), true, 0.0);
        assert!(
            s_low.low_threat > 0.5,
            "Expected low_threat on fast low ankle extension"
        );

        // Opponent throws a 1+2 dual-arm throw at chest height
        let mut opp_throw = opp_idle.clone();
        opp_throw.points[kp::L_WRIST] = Keypoint {
            x: 0.50,
            y: 0.41,
            conf: 0.9,
        };
        opp_throw.points[kp::R_WRIST] = Keypoint {
            x: 0.51,
            y: 0.41,
            conf: 0.9,
        };
        let s_throw = clf.update(Some(&self_near_wall), Some(&opp_throw), true, 0.6);
        assert_eq!(s_throw.throw_break, ThrowBreak::Break12);
        assert!(s_throw.high_threat > 0.4);
        assert_ne!(s_throw.punish_bucket, PunishBucket::None);

        // Grounded opponent (okizeme)
        let mut opp_down = opp_idle;
        opp_down.bbox = [0.45, 0.76, 0.80, 0.92];
        opp_down.points[kp::NOSE].y = 0.82;
        let s_oki = clf.update(Some(&self_near_wall), Some(&opp_down), true, 0.0);
        assert!(s_oki.opponent_grounded);
    }
}
