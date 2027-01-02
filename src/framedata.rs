use serde::{Deserialize, Serialize};

use crate::imitation::RecordingFile;
use crate::pose::PunishBucket;
use crate::vision::Frame;

/// 5x7 bitmap templates for Tekken Practice Mode frame-advantage HUD digits (`0..=9`, `+`, `-`).
const GLYPHS: &[(char, [u8; 7])] = &[
    (
        '0',
        [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
    ),
    (
        '1',
        [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        '2',
        [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        '3',
        [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        '4',
        [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
    ),
    (
        '5',
        [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        '6',
        [
            0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '7',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
    ),
    (
        '8',
        [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '9',
        [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
    ),
    (
        '+',
        [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
    ),
    (
        '-',
        [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
    ),
];

fn is_hud_text_pixel(b: u8, g: u8, r: u8) -> bool {
    let max_c = r.max(g).max(b);
    let luma = (r as u16 + g as u16 + b as u16) / 3;
    luma >= 165 || max_c >= 210
}

fn match_glyph(
    mask: &[bool],
    w: usize,
    x0: usize,
    x1: usize,
    line_y0: usize,
    line_y1: usize,
) -> Option<char> {
    let cw = x1 - x0 + 1;
    let lh = line_y1 - line_y0 + 1;
    if cw == 0 || lh == 0 {
        return None;
    }

    // Check tight vertical span of this glyph for horizontal minus bar detection
    let mut gy0 = line_y1;
    let mut gy1 = line_y0;
    for y in line_y0..=line_y1 {
        for x in x0..=x1 {
            if mask[y * w + x] {
                gy0 = gy0.min(y);
                gy1 = gy1.max(y);
            }
        }
    }
    let ch = gy1.saturating_sub(gy0) + 1;
    if cw >= ch * 2 && ch * 3 <= lh {
        return Some('-');
    }

    // Resample character onto 5x7 grid using tight horizontal span and shared line height
    let mut grid = [0u8; 7];
    for (gy, row_bits) in grid.iter_mut().enumerate() {
        let sy = line_y0 + (gy * lh) / 7;
        let mut bits = 0u8;
        for gx in 0..5 {
            let sx = x0 + (gx * cw) / 5;
            if mask[sy * w + sx] {
                bits |= 1 << (4 - gx);
            }
        }
        *row_bits = bits;
    }

    let mut best_char = None;
    let mut best_score = 0.0f64;
    for &(ch_label, raw_tmpl) in GLYPHS {
        let mut tx0 = 5usize;
        let mut tx1 = 0usize;
        for &row in &raw_tmpl {
            for c in 0..5 {
                if (row & (1 << (4 - c))) != 0 {
                    tx0 = tx0.min(c);
                    tx1 = tx1.max(c);
                }
            }
        }
        let tw = tx1.saturating_sub(tx0) + 1;
        let mut tmpl = [0u8; 7];
        for r in 0..7 {
            let mut bits = 0u8;
            for gx in 0..5 {
                let sc = tx0 + (gx * tw) / 5;
                if (raw_tmpl[r] & (1 << (4 - sc))) != 0 {
                    bits |= 1 << (4 - gx);
                }
            }
            tmpl[r] = bits;
        }

        let mut inter = 0u32;
        let mut union = 0u32;
        let mut matches = 0u32;
        for r in 0..7 {
            let a = grid[r];
            let b = tmpl[r];
            inter += (a & b).count_ones();
            union += (a | b).count_ones();
            matches += (!(a ^ b) & 0b11111).count_ones();
        }
        let iou = if union > 0 {
            inter as f64 / union as f64
        } else {
            0.0
        };
        let acc = matches as f64 / 35.0;
        let score = 0.65 * iou + 0.35 * acc;
        if score > best_score {
            best_score = score;
            best_char = Some(ch_label);
        }
    }

    if best_score >= 0.62 {
        best_char
    } else {
        None
    }
}

/// Pure-Rust OCR for Tekken 8 Practice Mode frame-advantage HUD crops (e.g. `-10`, `-14`, `+3`).
pub fn ocr_frame_advantage(frame: &Frame) -> Option<i32> {
    if !frame.is_valid() || frame.width < 5 || frame.height < 5 {
        return None;
    }
    let w = frame.width;
    let h = frame.height;
    let mut mask = vec![false; w * h];
    let mut col_active = vec![false; w];
    let mut line_y0 = h;
    let mut line_y1 = 0usize;

    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            if is_hud_text_pixel(frame.bgra[off], frame.bgra[off + 1], frame.bgra[off + 2]) {
                mask[y * w + x] = true;
                col_active[x] = true;
                line_y0 = line_y0.min(y);
                line_y1 = line_y1.max(y);
            }
        }
    }
    if line_y1 < line_y0 {
        return None;
    }

    // Segment character column runs
    let mut text = String::new();
    let mut x = 0usize;
    while x < w {
        if !col_active[x] {
            x += 1;
            continue;
        }
        let x0 = x;
        while x < w && col_active[x] {
            x += 1;
        }
        let x1 = x - 1;
        if let Some(ch) = match_glyph(&mask, w, x0, x1, line_y0, line_y1) {
            text.push(ch);
        }
    }

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = trimmed.parse::<i32>().ok()?;
    if (-99..=99).contains(&parsed) {
        Some(parsed)
    } else {
        None
    }
}

/// Auto-labeled punishable-move clip extracted from a Practice Mode `--record` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabeledPunishClip {
    pub start_step: usize,
    pub end_step: usize,
    pub frame_advantage: i32,
    pub bucket: PunishBucket,
}

/// Scan a recording containing OCR'd Practice Mode `frame_advantage` values and extract
/// contiguous punishable-move training clips (`-10..-12`, `-13..-14`, `-15+`).
pub fn auto_label_punish_clips(
    recording: &RecordingFile,
    pre_window: usize,
) -> Vec<LabeledPunishClip> {
    let mut clips = Vec::new();
    let mut i = 0usize;
    while i < recording.frames.len() {
        let Some(adv) = recording.frames[i].frame_advantage else {
            i += 1;
            continue;
        };
        let bucket = PunishBucket::from_frame_advantage(adv);
        if matches!(bucket, PunishBucket::Safe | PunishBucket::None) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < recording.frames.len() && recording.frames[j].frame_advantage == Some(adv) {
            j += 1;
        }
        let start_step = recording.frames[i].step.saturating_sub(pre_window);
        let end_step = recording.frames[j - 1].step;
        clips.push(LabeledPunishClip {
            start_step,
            end_step,
            frame_advantage: adv,
            bucket,
        });
        i = j;
    }
    clips
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::MotorState;
    use crate::imitation::{RecordedFrame, RecordedVisual};

    fn render_hud_text(text: &str) -> Frame {
        let scale = 2usize;
        let char_w = 5 * scale;
        let gap = 2 * scale;
        let w = 4 + text.len() * (char_w + gap);
        let h = 4 + 7 * scale;
        let mut bgra = vec![0u8; w * h * 4];

        for (idx, ch) in text.chars().enumerate() {
            let tmpl = GLYPHS.iter().find(|&&(c, _)| c == ch).unwrap().1;
            let ox = 2 + idx * (char_w + gap);
            let oy = 2;
            for (r, &bits) in tmpl.iter().enumerate() {
                for c in 0..5 {
                    if (bits & (1 << (4 - c))) != 0 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let x = ox + c * scale + dx;
                                let y = oy + r * scale + dy;
                                let off = (y * w + x) * 4;
                                bgra[off] = 240;
                                bgra[off + 1] = 240;
                                bgra[off + 2] = 240;
                                bgra[off + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
        Frame::new(w, h, bgra)
    }

    #[test]
    fn test_ocr_frame_advantage_reads_negative_and_positive_hud_values() {
        for &(label, expected) in &[
            ("-10", -10),
            ("-14", -14),
            ("-15", -15),
            ("+3", 3),
            ("-12", -12),
        ] {
            let frame = render_hud_text(label);
            assert_eq!(
                ocr_frame_advantage(&frame),
                Some(expected),
                "Failed to OCR '{label}'"
            );
        }
    }

    #[test]
    fn test_auto_label_punish_clips_buckets_practice_recording() {
        let mut rec = RecordingFile::new("P1");
        for step in 0..30 {
            let fa = if (10..15).contains(&step) {
                Some(-14)
            } else if (20..25).contains(&step) {
                Some(-16)
            } else {
                Some(-4)
            };
            rec.frames.push(RecordedFrame {
                step,
                facing_right: true,
                self_hp: 1.0,
                opp_hp: 1.0,
                visual: RecordedVisual::default(),
                motor: MotorState::default(),
                frame_advantage: fa,
            });
        }

        let clips = auto_label_punish_clips(&rec, 8);
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].bucket, PunishBucket::Punish13to14);
        assert_eq!(clips[0].start_step, 2);
        assert_eq!(clips[1].bucket, PunishBucket::Punish15Plus);
    }
}
