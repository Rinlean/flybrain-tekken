use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cpg::{CpgBank, CpgMotif, CpgStep};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveRole {
    FastCheck,
    MidPoke,
    LowPoke,
    LauncherOrHeavy,
    HomingKeepout,
    WhileStanding,
    Throw,
}

impl MoveRole {
    pub fn label(self) -> &'static str {
        match self {
            MoveRole::FastCheck => "Fast Check (i10-12)",
            MoveRole::MidPoke => "Mid Poke (i13-16)",
            MoveRole::LowPoke => "Low Poke",
            MoveRole::LauncherOrHeavy => "Launcher / Heavy",
            MoveRole::HomingKeepout => "Homing / Keepout",
            MoveRole::WhileStanding => "While Standing",
            MoveRole::Throw => "Throw",
        }
    }

    /// Map tactical role onto descending neuron (`DN*`) attack channels (`4..=7`).
    pub fn trigger_channel(self) -> usize {
        match self {
            MoveRole::FastCheck => 4,
            MoveRole::MidPoke | MoveRole::WhileStanding => 5,
            MoveRole::LowPoke => 6,
            MoveRole::LauncherOrHeavy | MoveRole::HomingKeepout | MoveRole::Throw => 7,
        }
    }

    pub fn default_threshold(self) -> f64 {
        match self {
            MoveRole::FastCheck => 0.56,
            MoveRole::MidPoke => 0.58,
            MoveRole::LowPoke => 0.60,
            MoveRole::WhileStanding => 0.62,
            MoveRole::HomingKeepout => 0.64,
            MoveRole::LauncherOrHeavy => 0.68,
            MoveRole::Throw => 0.72,
        }
    }

    pub fn default_cooldown_frames(self) -> u16 {
        match self {
            MoveRole::FastCheck => 18,
            MoveRole::MidPoke => 22,
            MoveRole::LowPoke => 24,
            MoveRole::WhileStanding => 24,
            MoveRole::HomingKeepout => 26,
            MoveRole::LauncherOrHeavy => 30,
            MoveRole::Throw => 34,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveEntry {
    pub name: String,
    pub command: String,
    pub hit_level: String,
    pub startup: Option<u8>,
    pub on_block: Option<i16>,
    pub role: MoveRole,
    pub steps: Vec<CpgStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterMovelist {
    pub character: String,
    pub source: String,
    pub moves: Vec<MoveEntry>,
    pub skipped_count: usize,
}

impl CharacterMovelist {
    /// Built-in Tekken 8 Jun Kazama tournament core movelist preset.
    pub fn jun_kazama_preset() -> Self {
        let raw: &[(&str, &str, &str, u8, i16)] = &[
            ("Jab String (MIA)", "1,2,2", "h,h,h", 10, -4),
            ("Quick Punish", "1,1", "h,h", 10, -1),
            ("Mid Check", "d/f+1", "m", 13, -3),
            ("Mid-High Poke", "d/f+1,1", "m,h", 13, -2),
            ("Advancing Mid", "b+2,1", "m,m", 14, -7),
            ("Counter-Hit Mid", "b+4,2", "m,h", 13, -5),
            ("Fast Mid Punish", "1+2", "m", 13, -9),
            ("Evasive Low", "d/b+3", "l", 18, -12),
            ("Quick Low Check", "d+4", "l", 15, -12),
            ("High-Crush Low", "d/b+2", "l", 23, -12),
            ("Whiff Punish Launcher", "f+2", "m", 17, -18),
            ("Hopkick Launcher", "u/f+4", "m", 20, -13),
            ("Mid Launcher", "d/f+2", "m", 16, -12),
            ("Heat Engager Mid", "f,f+2", "m", 16, -9),
            ("Defensive Launcher", "b+3", "m", 16, -18),
            ("Homing Plus High", "f+4", "h", 19, 3),
            ("While Standing Check", "ws+4", "m", 11, -6),
            ("Left Throw", "1+3", "th", 12, 0),
            ("Right Throw", "2+4", "th", 12, 0),
        ];

        let mut moves = Vec::new();
        for &(name, cmd, hit_level, startup, on_block) in raw {
            if let Ok(steps) = parse_tekken_notation(cmd) {
                let role = classify_move_role(cmd, hit_level, Some(startup), Some(on_block), name);
                moves.push(MoveEntry {
                    name: name.to_string(),
                    command: cmd.to_string(),
                    hit_level: hit_level.to_string(),
                    startup: Some(startup),
                    on_block: Some(on_block),
                    role,
                    steps,
                });
            }
        }

        Self {
            character: "Jun Kazama".to_string(),
            source: "Built-in Preset (Tekken 8)".to_string(),
            moves,
            skipped_count: 0,
        }
    }

    /// Import a character movelist from a TekkenDocs / Wavu Wiki JSON or CSV file.
    pub fn load_from_file(path: &Path) -> Result<Self, Box<dyn Error>> {
        let text = fs::read_to_string(path)?;
        let fallback_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Custom Character")
            .to_string();
        let trimmed = text.trim_start();
        let mut parsed = if trimmed.starts_with('[') || trimmed.starts_with('{') {
            Self::from_json_str(&text, &fallback_name)?
        } else {
            Self::from_csv_str(&text, &fallback_name)?
        };
        parsed.source = path.display().to_string();
        Ok(parsed)
    }

    /// Parse TekkenDocs / Wavu Wiki JSON (`[{command, hitLevel, startup, block, ...}]`
    /// or `{character, moves: [...]}`).
    pub fn from_json_str(json_str: &str, fallback_character: &str) -> Result<Self, Box<dyn Error>> {
        let val: serde_json::Value = serde_json::from_str(json_str)?;
        let (character, arr) = if let Some(list) = val.as_array() {
            (fallback_character.to_string(), list.as_slice())
        } else if let Some(obj) = val.as_object() {
            let char_name = obj
                .get("character")
                .or_else(|| obj.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or(fallback_character)
                .to_string();
            let list = obj
                .get("moves")
                .or_else(|| obj.get("frames"))
                .or_else(|| obj.get("data"))
                .and_then(|v| v.as_array())
                .ok_or("JSON object must contain a 'moves' array")?;
            (char_name, list.as_slice())
        } else {
            return Err("Movelist JSON must be an array of moves or an object with 'moves'".into());
        };

        let mut moves = Vec::new();
        let mut skipped = 0usize;

        for item in arr {
            let Some(obj) = item.as_object() else {
                skipped += 1;
                continue;
            };
            let cmd = first_str(obj, &["command", "Command", "notation", "input", "move"]);
            let Some(cmd) = cmd else {
                skipped += 1;
                continue;
            };
            let hit_level = first_str(
                obj,
                &["hitLevel", "hit_level", "Hit level", "levels", "hit"],
            )
            .unwrap_or("m");
            let name = first_str(obj, &["name", "moveName", "move_name", "notes"])
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(cmd);
            let startup = first_str_or_num(obj, &["startup", "Startup", "startup_frames", "start"])
                .and_then(|s| parse_first_u8(&s));
            let on_block = first_str_or_num(obj, &["block", "Block", "on_block", "onBlock"])
                .and_then(|s| parse_first_i16(&s));

            match parse_tekken_notation(cmd) {
                Ok(steps) if !steps.is_empty() => {
                    let role = classify_move_role(cmd, hit_level, startup, on_block, name);
                    moves.push(MoveEntry {
                        name: name.to_string(),
                        command: cmd.to_string(),
                        hit_level: hit_level.to_string(),
                        startup,
                        on_block,
                        role,
                        steps,
                    });
                }
                _ => skipped += 1,
            }
        }

        if moves.is_empty() {
            return Err("No valid Tekken moves could be parsed from JSON".into());
        }

        Ok(Self {
            character,
            source: "JSON".to_string(),
            moves,
            skipped_count: skipped,
        })
    }

    /// Parse a CSV movelist (`command,hit_level,startup,on_block,name` — header auto-detected).
    pub fn from_csv_str(csv_str: &str, fallback_character: &str) -> Result<Self, Box<dyn Error>> {
        let mut rdr = csv::ReaderBuilder::new()
            .flexible(true)
            .trim(csv::Trim::All)
            .from_reader(csv_str.as_bytes());

        let headers: Vec<String> = rdr
            .headers()?
            .iter()
            .map(|h| h.trim().to_ascii_lowercase())
            .collect();

        let cmd_col = headers
            .iter()
            .position(|h| matches!(h.as_str(), "command" | "notation" | "input" | "move"))
            .unwrap_or(0);
        let hit_col = headers
            .iter()
            .position(|h| matches!(h.as_str(), "hit_level" | "hitlevel" | "hit level" | "level"));
        let start_col = headers
            .iter()
            .position(|h| matches!(h.as_str(), "startup" | "startup_frames" | "start"));
        let block_col = headers
            .iter()
            .position(|h| matches!(h.as_str(), "block" | "on_block" | "onblock"));
        let name_col = headers
            .iter()
            .position(|h| matches!(h.as_str(), "name" | "move_name" | "movename" | "notes"));

        let mut moves = Vec::new();
        let mut skipped = 0usize;

        for rec in rdr.records() {
            let Ok(row) = rec else {
                skipped += 1;
                continue;
            };
            let Some(cmd) = row.get(cmd_col).map(str::trim).filter(|s| !s.is_empty()) else {
                skipped += 1;
                continue;
            };
            let hit_level = hit_col
                .and_then(|i| row.get(i))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("m");
            let startup = start_col.and_then(|i| row.get(i)).and_then(parse_first_u8);
            let on_block = block_col.and_then(|i| row.get(i)).and_then(parse_first_i16);
            let name = name_col
                .and_then(|i| row.get(i))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(cmd);

            match parse_tekken_notation(cmd) {
                Ok(steps) if !steps.is_empty() => {
                    let role = classify_move_role(cmd, hit_level, startup, on_block, name);
                    moves.push(MoveEntry {
                        name: name.to_string(),
                        command: cmd.to_string(),
                        hit_level: hit_level.to_string(),
                        startup,
                        on_block,
                        role,
                        steps,
                    });
                }
                _ => skipped += 1,
            }
        }

        if moves.is_empty() {
            return Err("No valid Tekken moves could be parsed from CSV".into());
        }

        Ok(Self {
            character: fallback_character.to_string(),
            source: "CSV".to_string(),
            moves,
            skipped_count: skipped,
        })
    }

    /// Compile this character movelist into an additive `CpgBank` for the `LIFNetwork`
    /// descending motor channels, optionally bundled with Tekken movement CPGs (KBD/dash-block/SS).
    pub fn to_cpg_bank(&self, include_movement: bool) -> CpgBank {
        let mut motifs = Vec::new();
        if include_movement {
            motifs.extend(CpgBank::tekken_movement_bank().motifs);
        }

        // Cap per-channel motifs to a curated, balanced subset so every tactical role stays crisp.
        let mut per_channel_count = [0usize; 8];
        const MAX_PER_CHANNEL: usize = 6;

        for m in &self.moves {
            let ch = m.role.trigger_channel();
            if per_channel_count[ch] >= MAX_PER_CHANNEL {
                continue;
            }
            per_channel_count[ch] += 1;
            motifs.push(CpgMotif {
                name: format!("{} [{}]", m.command, m.name),
                trigger_channel: ch,
                trigger_threshold: m.role.default_threshold(),
                cooldown_frames: m.role.default_cooldown_frames(),
                steps: m.steps.clone(),
            });
        }

        CpgBank { version: 2, motifs }
    }
}

fn first_str<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = obj.get(k).and_then(|v| v.as_str()) {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn first_str_or_num(
    obj: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> Option<String> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            if let Some(s) = v.as_str() {
                return Some(s.trim().to_string());
            }
            if let Some(n) = v.as_i64() {
                return Some(n.to_string());
            }
        }
    }
    None
}

fn parse_first_u8(s: &str) -> Option<u8> {
    let mut digits = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            break;
        }
    }
    digits.parse::<u8>().ok()
}

fn parse_first_i16(s: &str) -> Option<i16> {
    let mut buf = String::new();
    for ch in s.chars() {
        if ((ch == '-' || ch == '+') && buf.is_empty()) || ch.is_ascii_digit() {
            buf.push(ch);
        } else if !buf.is_empty() && buf != "-" && buf != "+" {
            break;
        } else {
            buf.clear();
        }
    }
    buf.parse::<i16>().ok()
}

pub fn classify_move_role(
    command: &str,
    hit_level: &str,
    startup: Option<u8>,
    _on_block: Option<i16>,
    name: &str,
) -> MoveRole {
    let cmd_l = command.to_ascii_lowercase();
    let hit_l = hit_level.to_ascii_lowercase();
    let name_l = name.to_ascii_lowercase();

    if hit_l.contains("th")
        || name_l.contains("throw")
        || cmd_l == "1+3"
        || cmd_l == "2+4"
        || cmd_l.ends_with("1+3")
        || cmd_l.ends_with("2+4")
    {
        return MoveRole::Throw;
    }
    if cmd_l.starts_with("ws") || cmd_l.starts_with("fc") {
        return MoveRole::WhileStanding;
    }
    let first_hit = hit_l.split(',').next().unwrap_or("").trim();
    if first_hit.starts_with('l') {
        return MoveRole::LowPoke;
    }
    if name_l.contains("homing") || name_l.contains("keepout") {
        return MoveRole::HomingKeepout;
    }
    if name_l.contains("launch")
        || name_l.contains("hopkick")
        || name_l.contains("heat")
        || name_l.contains("whiff")
    {
        return MoveRole::LauncherOrHeavy;
    }
    if let Some(st) = startup {
        if st <= 12 {
            return MoveRole::FastCheck;
        }
        if st <= 15 && first_hit.starts_with('m') {
            return MoveRole::MidPoke;
        }
        if st >= 17 {
            return MoveRole::LauncherOrHeavy;
        }
    }
    if first_hit.starts_with('m') {
        MoveRole::MidPoke
    } else {
        MoveRole::FastCheck
    }
}

/// Parse standard Tekken notation (e.g. `1,2,2`, `d/f+1`, `f,f+2`, `d/b+4`, `u/f+4`, `ws+4`, `1+2`)
/// into a frame-timed `Vec<CpgStep>`.
pub fn parse_tekken_notation(raw: &str) -> Result<Vec<CpgStep>, String> {
    let cleaned = raw
        .replace('~', ",")
        .replace(['(', ')'], " ")
        .replace(['[', ']'], "");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err("Empty move notation".to_string());
    }

    // Reject stance-prefixed moves we cannot trigger reliably without stance tracking
    let lower = trimmed.to_ascii_lowercase();
    for stance in &[
        "mia ",
        "izumo",
        "gen ",
        "bt ",
        "ss ",
        "h.",
        "heat ",
        "rage ",
        "while running",
        "wr",
    ] {
        if lower.starts_with(stance) {
            return Err(format!("Unsupported stance prefix in '{raw}'"));
        }
    }

    let neutral = CpgStep {
        duration_frames: 2,
        approach: false,
        retreat: false,
        up: false,
        down: false,
        atk1: false,
        atk2: false,
        atk3: false,
        atk4: false,
    };

    let mut steps: Vec<CpgStep> = Vec::new();
    let mut work = lower.as_str();

    // While-standing prefix: crouch briefly then release to standing before attack
    if let Some(rest) = work
        .strip_prefix("ws+")
        .or_else(|| work.strip_prefix("ws "))
        .or_else(|| work.strip_prefix("ws"))
    {
        if !rest.is_empty() {
            steps.push(CpgStep {
                duration_frames: 5,
                down: true,
                ..neutral
            });
            steps.push(CpgStep {
                duration_frames: 2,
                ..neutral
            });
            work = rest.trim_start_matches(['+', ' ']);
        }
    }

    // Handle `ff+2` / `f,f+2` dash-in attacks cleanly
    let tokens: Vec<&str> = work
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if tokens.is_empty() {
        return Err(format!("No tokens in '{raw}'"));
    }

    let mut any_attack = false;
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            steps.push(neutral);
        }

        // Expand `ff+...` shorthand into two forward taps
        let tok_body = if let Some(rest) = tok.strip_prefix("ff+") {
            steps.push(CpgStep {
                duration_frames: 2,
                approach: true,
                ..neutral
            });
            steps.push(neutral);
            format!("f+{rest}")
        } else {
            (*tok).to_string()
        };

        let mut step = CpgStep {
            duration_frames: 3,
            ..neutral
        };

        let parts: Vec<&str> = tok_body
            .split(['+', ' '])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        for part in parts {
            match part {
                "f" => step.approach = true,
                "b" => step.retreat = true,
                "u" => step.up = true,
                "d" => step.down = true,
                "d/f" | "df" => {
                    step.down = true;
                    step.approach = true;
                }
                "d/b" | "db" => {
                    step.down = true;
                    step.retreat = true;
                }
                "u/f" | "uf" => {
                    step.up = true;
                    step.approach = true;
                }
                "u/b" | "ub" => {
                    step.up = true;
                    step.retreat = true;
                }
                "n" => {}
                "1" => step.atk1 = true,
                "2" => step.atk2 = true,
                "3" => step.atk3 = true,
                "4" => step.atk4 = true,
                _ => {
                    // Reject unknown alphabetic tokens (like stance names), ignore minor punctuation
                    if part.chars().any(|c| c.is_ascii_alphabetic()) {
                        return Err(format!("Unrecognized notation token '{part}' in '{raw}'"));
                    }
                }
            }
        }

        if step.has_attack() {
            any_attack = true;
            step.duration_frames = 4;
        } else if step.approach || step.retreat || step.up || step.down {
            step.duration_frames = 2;
        } else {
            continue;
        }
        steps.push(step);
    }

    if !any_attack {
        return Err(format!("Move '{raw}' contains no attack buttons"));
    }

    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_common_tekken_notations() {
        let df1 = parse_tekken_notation("d/f+1").unwrap();
        assert_eq!(df1.len(), 1);
        assert!(df1[0].down && df1[0].approach && df1[0].atk1);

        let ff2 = parse_tekken_notation("f,f+2").unwrap();
        assert!(ff2.len() >= 3);
        assert!(ff2[0].approach && !ff2[0].has_attack());
        assert!(ff2.last().unwrap().approach && ff2.last().unwrap().atk2);

        let ws4 = parse_tekken_notation("ws+4").unwrap();
        assert!(ws4[0].down && !ws4[0].has_attack());
        assert!(ws4.last().unwrap().atk4);

        let jab = parse_tekken_notation("1,2,2").unwrap();
        assert_eq!(jab.iter().filter(|s| s.has_attack()).count(), 3);
    }

    #[test]
    fn test_jun_preset_compiles_to_cpg_bank() {
        let jun = CharacterMovelist::jun_kazama_preset();
        assert_eq!(jun.character, "Jun Kazama");
        assert!(jun.moves.len() >= 15);
        let bank = jun.to_cpg_bank(true);
        assert!(bank.motifs.len() >= 15);
        assert!(bank.motifs.iter().any(|m| m.name.contains("d/f+1")));
        assert!(bank.motifs.iter().any(|m| m.name == "kbd_backdash"));
    }

    #[test]
    fn test_json_and_csv_importers() {
        let json = r#"[
            {"command": "d/f+1", "hitLevel": "m", "startup": "i13", "block": "-3", "name": "Mid Check"},
            {"command": "d/b+3", "hitLevel": "l", "startup": "18", "block": "-12"},
            {"command": "MIA 1+2", "hitLevel": "m", "startup": "16", "block": "-9"}
        ]"#;
        let parsed = CharacterMovelist::from_json_str(json, "Jun").unwrap();
        assert_eq!(parsed.moves.len(), 2);
        assert_eq!(parsed.skipped_count, 1);
        assert_eq!(parsed.moves[0].role, MoveRole::MidPoke);
        assert_eq!(parsed.moves[1].role, MoveRole::LowPoke);

        let csv_data =
            "command,hit_level,startup,on_block,name\n1,h,10,+1,Jab\nf+2,m,17,-18,Launcher\n";
        let parsed_csv = CharacterMovelist::from_csv_str(csv_data, "Jun").unwrap();
        assert_eq!(parsed_csv.moves.len(), 2);
        assert_eq!(parsed_csv.moves[0].role, MoveRole::FastCheck);
        assert_eq!(parsed_csv.moves[1].role, MoveRole::LauncherOrHeavy);
    }
}
