use std::collections::VecDeque;
use std::io;
use std::net::UdpSocket;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::connectome::{SensoryChannel, SensoryModality, VisualHemifield};
use crate::pose::{MatchupSignals, ThrowBreak};
use crate::vision::{VisualFeatures, OPTIC_GRID_W};

pub const DEFAULT_BRIDGE_ADDR: &str = "127.0.0.1:17888";
pub const DEFAULT_REACTION_DELAY_FRAMES: usize = 16; // ~267ms human visual-motor reaction

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitLevel {
    #[default]
    None,
    High,
    Mid,
    Low,
    Throw,
    Unblockable,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FighterState {
    #[default]
    Neutral,
    Moving,
    Attacking,
    Blocking,
    Hitstun,
    Crouching,
    Airborne,
    Downed,
}

/// Compact 60 Hz Tekken 8 offline state packet streamed over local UDP (`127.0.0.1:17888`).
/// Keeps `flybrain-tekken` completely free of process-memory reading or DLL injection.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GameStatePacket {
    pub self_hp: f64,
    pub opp_hp: f64,
    /// Horizontal fighter separation in Tekken meters (`~0.8` point-blank to `~4.5` far).
    pub distance: f64,
    pub facing_right: bool,
    pub self_state: FighterState,
    pub opp_state: FighterState,
    pub opp_hit_level: HitLevel,
    pub opp_startup_frames: u8,
    pub opp_active_frames: u8,
    /// Signed frame advantage for self (`+14` = opponent is `-14` punishable; `-5` = self minus).
    pub frame_advantage: i16,
    pub opp_whiffed: bool,
    pub self_heat: f64,
    pub opp_heat: f64,
}

impl Default for GameStatePacket {
    fn default() -> Self {
        Self {
            self_hp: 1.0,
            opp_hp: 1.0,
            distance: 2.2,
            facing_right: true,
            self_state: FighterState::Neutral,
            opp_state: FighterState::Neutral,
            opp_hit_level: HitLevel::None,
            opp_startup_frames: 0,
            opp_active_frames: 0,
            frame_advantage: 0,
            opp_whiffed: false,
            self_heat: 0.0,
            opp_heat: 0.0,
        }
    }
}

/// Biological visual-motor reaction delay ring buffer (`12–24 frames`, ~200–400 ms).
/// Proprioception (self HP, facing, self state) is immediate; opponent attack/whiff/frame cues
/// are delayed so the flybrain behaves like a sharp human player instead of a 1-frame input-reading bot.
#[derive(Debug, Clone)]
pub struct BiologicalReactionBuffer {
    delay_frames: usize,
    queue: VecDeque<GameStatePacket>,
}

impl BiologicalReactionBuffer {
    pub fn new(delay_frames: usize) -> Self {
        let clamped = delay_frames.clamp(0, 45);
        Self {
            delay_frames: clamped,
            queue: VecDeque::with_capacity(clamped + 2),
        }
    }

    pub fn delay_frames(&self) -> usize {
        self.delay_frames
    }

    pub fn reset(&mut self) {
        self.queue.clear();
    }

    pub fn push_and_sample(&mut self, latest: GameStatePacket) -> GameStatePacket {
        if self.delay_frames == 0 {
            return latest;
        }
        self.queue.push_back(latest.clone());
        let delayed = if self.queue.len() > self.delay_frames {
            self.queue.pop_front().unwrap_or_else(|| latest.clone())
        } else {
            self.queue
                .front()
                .cloned()
                .unwrap_or_else(|| latest.clone())
        };

        // Proprioception (own HP, facing, own state) stays real-time;
        // opponent visual cues (attack, hit level, whiff, frame advantage) use the delayed sample.
        GameStatePacket {
            self_hp: latest.self_hp,
            opp_hp: latest.opp_hp,
            facing_right: latest.facing_right,
            self_state: latest.self_state,
            self_heat: latest.self_heat,
            ..delayed
        }
    }
}

/// Non-blocking local UDP telemetry receiver for the optional offline Tekken 8 state bridge.
pub struct UdpStateBridge {
    socket: UdpSocket,
    addr: String,
    last_packet: Option<GameStatePacket>,
    last_received_at: Option<Instant>,
    stale_after: Duration,
    packets_received: u64,
    buf: [u8; 4096],
}

impl UdpStateBridge {
    pub fn bind(addr: &str) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            addr: addr.to_string(),
            last_packet: None,
            last_received_at: None,
            stale_after: Duration::from_millis(600),
            packets_received: 0,
            buf: [0u8; 4096],
        })
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    pub fn packets_received(&self) -> u64 {
        self.packets_received
    }

    /// Drain all queued UDP packets and return the latest non-stale packet.
    pub fn poll_latest(&mut self) -> Option<GameStatePacket> {
        loop {
            match self.socket.recv(&mut self.buf) {
                Ok(n) if n > 0 => {
                    if let Ok(pkt) = serde_json::from_slice::<GameStatePacket>(&self.buf[..n]) {
                        self.last_packet = Some(pkt);
                        self.last_received_at = Some(Instant::now());
                        self.packets_received = self.packets_received.saturating_add(1);
                    }
                }
                Ok(_) => break,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }

        let fresh = self
            .last_received_at
            .is_some_and(|t| t.elapsed() <= self.stale_after);
        if fresh {
            self.last_packet.clone()
        } else {
            None
        }
    }
}

/// Convert a delayed `GameStatePacket` into `VisualFeatures` + `MatchupSignals`
/// so the live dashboard, sensory encoder, and defense reflexes work identically in Bridge mode.
pub fn packet_to_visual_and_matchup(pkt: &GameStatePacket) -> (VisualFeatures, MatchupSignals) {
    let mut vis = VisualFeatures::default();
    let dist_norm = ((pkt.distance - 0.8) / 3.2).clamp(0.0, 1.0);
    let closeness = 1.0 - dist_norm;

    let opp_attacking = matches!(pkt.opp_state, FighterState::Attacking);
    let loom = if opp_attacking {
        (0.35 + 0.65 * closeness).clamp(0.0, 1.0)
    } else {
        (0.15 * closeness).clamp(0.0, 0.35)
    };
    let punish_energy = if pkt.frame_advantage >= 10 || pkt.opp_whiffed {
        0.85
    } else if pkt.frame_advantage > 0 {
        0.45
    } else {
        0.20 + 0.35 * closeness
    };

    vis.looming_center = loom;
    vis.looming_left = if pkt.facing_right { loom * 0.3 } else { loom };
    vis.looming_right = if pkt.facing_right { loom } else { loom * 0.3 };
    vis.looming_peak = loom;

    vis.motion_center = punish_energy;
    vis.motion_left = if pkt.facing_right {
        0.2 * closeness
    } else {
        punish_energy
    };
    vis.motion_right = if pkt.facing_right {
        punish_energy
    } else {
        0.2 * closeness
    };

    // Populate 16x8 display grid so the dashboard heatmap reflects opponent range & threat
    let opp_col = if pkt.facing_right {
        ((0.5 + 0.42 * dist_norm) * (OPTIC_GRID_W as f64 - 1.0)).round() as usize
    } else {
        ((0.5 - 0.42 * dist_norm) * (OPTIC_GRID_W as f64 - 1.0)).round() as usize
    }
    .min(OPTIC_GRID_W - 1);
    for gy in 2..6 {
        let idx = gy * OPTIC_GRID_W + opp_col;
        vis.motion_grid[idx] = punish_energy as f32;
        vis.looming_grid[idx] = loom as f32;
    }

    let mut sig = MatchupSignals::default();
    if opp_attacking {
        match pkt.opp_hit_level {
            HitLevel::Low => {
                // Only reactable lows (>= 20f startup) generate strong low-defense threat
                sig.low_threat = if pkt.opp_startup_frames >= 20 {
                    0.85
                } else {
                    0.30
                };
            }
            HitLevel::High => {
                sig.high_threat = 0.80;
                sig.string_starter_active = true;
            }
            HitLevel::Mid | HitLevel::Unblockable => {
                sig.mid_threat = 0.80;
            }
            HitLevel::Throw => {
                sig.throw_break = ThrowBreak::Break12;
            }
            HitLevel::None => {}
        }
    }

    (vis, sig)
}

/// Encode a delayed `GameStatePacket` directly into sensory currents for the connectome.
pub fn encode_bridge_sensory_currents(
    channels: &[SensoryChannel],
    pkt: &GameStatePacket,
    out: &mut [f64],
) {
    let (vis, _) = packet_to_visual_and_matchup(pkt);
    let n = channels.len().min(out.len());
    let punish_boost = if pkt.frame_advantage >= 10 || pkt.opp_whiffed {
        0.95
    } else if pkt.frame_advantage > 0 {
        0.35
    } else {
        0.0
    };
    let defense_boost =
        if pkt.frame_advantage <= -6 || matches!(pkt.opp_state, FighterState::Attacking) {
            0.85
        } else {
            0.0
        };

    for i in 0..n {
        let ch = channels[i];
        let drive = match ch.modality {
            SensoryModality::Looming => {
                let hemi = match ch.hemifield {
                    VisualHemifield::Left => vis.looming_left,
                    VisualHemifield::Center => vis.looming_center,
                    VisualHemifield::Right => vis.looming_right,
                };
                0.20 + hemi * 1.9 + defense_boost * 0.7
            }
            SensoryModality::Motion => {
                let hemi = match ch.hemifield {
                    VisualHemifield::Left => vis.motion_left,
                    VisualHemifield::Center => vis.motion_center,
                    VisualHemifield::Right => vis.motion_right,
                };
                0.42 + hemi * 1.4 + punish_boost * 0.8
            }
            SensoryModality::Tonic => {
                let hp_pressure =
                    (1.0 - pkt.self_hp.clamp(0.0, 1.0)) * 0.5 + pkt.opp_hp.clamp(0.0, 1.0) * 0.5;
                0.70 + hp_pressure * 0.7 + pkt.self_heat.clamp(0.0, 1.0) * 0.35
            }
        };
        out[i] = drive.clamp(0.0, 3.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reaction_buffer_delays_opponent_cues_not_self_hp() {
        let mut buf = BiologicalReactionBuffer::new(3);
        let calm = GameStatePacket {
            self_hp: 1.0,
            opp_state: FighterState::Neutral,
            frame_advantage: 0,
            ..GameStatePacket::default()
        };
        for _ in 0..3 {
            let out = buf.push_and_sample(calm.clone());
            assert_eq!(out.opp_state, FighterState::Neutral);
        }

        let attack = GameStatePacket {
            self_hp: 0.75,
            opp_state: FighterState::Attacking,
            opp_hit_level: HitLevel::Low,
            opp_startup_frames: 24,
            frame_advantage: -14,
            ..GameStatePacket::default()
        };
        // Immediately after attack starts, self HP updates immediately but opponent attack is still delayed
        let immediate = buf.push_and_sample(attack.clone());
        assert!((immediate.self_hp - 0.75).abs() < 1e-9);
        assert_eq!(immediate.opp_state, FighterState::Neutral);

        // After delay_frames elapse, opponent attack cue arrives
        let mut arrived = immediate;
        for _ in 0..3 {
            arrived = buf.push_and_sample(attack.clone());
        }
        assert_eq!(arrived.opp_state, FighterState::Attacking);
        assert_eq!(arrived.opp_hit_level, HitLevel::Low);
    }

    #[test]
    fn test_udp_bridge_roundtrip() {
        let mut rx = UdpStateBridge::bind("127.0.0.1:0").unwrap();
        let port = rx.socket.local_addr().unwrap().port();
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        let pkt = GameStatePacket {
            self_hp: 0.82,
            opp_hp: 0.64,
            distance: 1.5,
            opp_state: FighterState::Attacking,
            opp_hit_level: HitLevel::Mid,
            frame_advantage: 14,
            ..GameStatePacket::default()
        };
        let bytes = serde_json::to_vec(&pkt).unwrap();
        tx.send_to(&bytes, format!("127.0.0.1:{port}")).unwrap();
        std::thread::sleep(Duration::from_millis(15));
        let got = rx.poll_latest().expect("should receive UDP packet");
        assert!((got.self_hp - 0.82).abs() < 1e-6);
        assert_eq!(got.frame_advantage, 14);
        assert_eq!(rx.packets_received(), 1);
    }
}
