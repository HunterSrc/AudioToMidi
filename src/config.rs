use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{AudioToMidiError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentType {
    Drums,
    Bass,
    Guitar,
    Synth,
    Vocals,
    MixedGuitar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutOfRangePolicy {
    #[default]
    Discard,
    TransposeOctave,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidiRange {
    pub min_note: u8,
    pub max_note: u8,
    #[serde(default)]
    pub out_of_range_policy: OutOfRangePolicy,
}

impl Default for MidiRange {
    fn default() -> Self {
        Self {
            min_note: 21,
            max_note: 108,
            out_of_range_policy: OutOfRangePolicy::Discard,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleMode {
    Major,
    Minor,
    PentatonicMinor,
    Dorian,
    Chromatic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ScalePolicy {
    Filter,
    #[default]
    Penalize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleConfig {
    /// Root pitch class name, e.g. "C", "C#", "Db", "E", "F#".
    pub root: String,
    pub mode: ScaleMode,
    #[serde(default)]
    pub policy: ScalePolicy,
    #[serde(default = "default_scale_penalty")]
    pub penalty: f32,
}

fn default_scale_penalty() -> f32 {
    0.30
}

impl ScaleConfig {
    /// Parse root note name into pitch class `0..12` (C = 0, C#/Db = 1, ..., B = 11).
    pub fn root_pitch_class(&self) -> Result<u8> {
        match self.root.trim().to_uppercase().as_str() {
            "C" => Ok(0),
            "C#" | "DB" => Ok(1),
            "D" => Ok(2),
            "D#" | "EB" => Ok(3),
            "E" => Ok(4),
            "F" => Ok(5),
            "F#" | "GB" => Ok(6),
            "G" => Ok(7),
            "G#" | "AB" => Ok(8),
            "A" => Ok(9),
            "A#" | "BB" => Ok(10),
            "B" => Ok(11),
            other => Err(AudioToMidiError::Config(format!(
                "Unknown scale root note: '{other}'"
            ))),
        }
    }

    /// Semitone intervals belonging to the configured scale mode.
    pub fn intervals(&self) -> &'static [u8] {
        match self.mode {
            ScaleMode::Major => &[0, 2, 4, 5, 7, 9, 11],
            ScaleMode::Minor => &[0, 2, 3, 5, 7, 8, 10],
            ScaleMode::PentatonicMinor => &[0, 3, 5, 7, 10],
            ScaleMode::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            ScaleMode::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        }
    }

    /// Returns true if the given MIDI note belongs to this scale.
    pub fn contains_midi(&self, pitch_midi: u8) -> Result<bool> {
        let root = self.root_pitch_class()?;
        let interval = (pitch_midi % 12 + 12 - root) % 12;
        Ok(self.intervals().contains(&interval))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QuantizeGrid {
    Off,
    Quarter,
    Eighth,
    #[default]
    Sixteenth,
    ThirtySecond,
    SixtyFourth,
}

impl QuantizeGrid {
    /// Returns the grid step duration in seconds for a given BPM, or `None` if disabled.
    pub fn step_seconds(&self, bpm: f64) -> Option<f64> {
        if bpm <= 0.0 {
            return None;
        }
        let quarter = 60.0 / bpm;
        match self {
            QuantizeGrid::Off => None,
            QuantizeGrid::Quarter => Some(quarter),
            QuantizeGrid::Eighth => Some(quarter / 2.0),
            QuantizeGrid::Sixteenth => Some(quarter / 4.0),
            QuantizeGrid::ThirtySecond => Some(quarter / 8.0),
            QuantizeGrid::SixtyFourth => Some(quarter / 16.0),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BpmConfig {
    /// Manual BPM; if `None`, defaults to 120.0 until automatic estimation is added.
    pub bpm: Option<f64>,
    #[serde(default)]
    pub quantize_grid: QuantizeGrid,
}

impl Default for BpmConfig {
    fn default() -> Self {
        Self {
            bpm: Some(120.0),
            quantize_grid: QuantizeGrid::Sixteenth,
        }
    }
}

impl BpmConfig {
    pub fn effective_bpm(&self) -> f64 {
        self.bpm.unwrap_or(120.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostProcConfig {
    #[serde(default = "default_onset_threshold")]
    pub onset_threshold: f32,
    #[serde(default = "default_frame_threshold")]
    pub frame_threshold: f32,
    #[serde(default = "default_min_note_duration_sec")]
    pub min_note_duration_sec: f64,
    #[serde(default = "default_min_confidence")]
    pub min_confidence: f32,
    #[serde(default = "default_remove_ghost_notes")]
    pub remove_ghost_notes: bool,
}

fn default_onset_threshold() -> f32 {
    0.50
}
fn default_frame_threshold() -> f32 {
    0.30
}
fn default_min_note_duration_sec() -> f64 {
    0.05
}
fn default_min_confidence() -> f32 {
    0.35
}
fn default_remove_ghost_notes() -> bool {
    true
}

impl Default for PostProcConfig {
    fn default() -> Self {
        Self {
            onset_threshold: default_onset_threshold(),
            frame_threshold: default_frame_threshold(),
            min_note_duration_sec: default_min_note_duration_sec(),
            min_confidence: default_min_confidence(),
            remove_ghost_notes: default_remove_ghost_notes(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatorConfig {
    /// Non-destructive mode: never mutates or deletes MIDI notes.
    #[serde(default = "default_read_only")]
    pub read_only: bool,
    #[serde(default = "default_min_energy_match")]
    pub min_energy_match: f32,
    #[serde(default = "default_max_timing_offset_ms")]
    pub max_timing_offset_ms: f32,
}

fn default_read_only() -> bool {
    true
}
fn default_min_energy_match() -> f32 {
    0.25
}
fn default_max_timing_offset_ms() -> f32 {
    45.0
}

impl Default for ValidatorConfig {
    fn default() -> Self {
        Self {
            read_only: default_read_only(),
            min_energy_match: default_min_energy_match(),
            max_timing_offset_ms: default_max_timing_offset_ms(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackConfig {
    pub instrument: InstrumentType,
    #[serde(default)]
    pub midi_range: MidiRange,
    #[serde(default)]
    pub scale: Option<ScaleConfig>,
    #[serde(default)]
    pub bpm: BpmConfig,
    #[serde(default)]
    pub postproc: PostProcConfig,
    #[serde(default)]
    pub validator: ValidatorConfig,
}

impl TrackConfig {
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&content)
            .map_err(|e| AudioToMidiError::Config(format!("Failed to parse TOML config: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_toml_string(&self) -> Result<String> {
        toml::to_string_pretty(self)
            .map_err(|e| AudioToMidiError::Config(format!("Failed to serialize TOML config: {e}")))
    }

    pub fn validate(&self) -> Result<()> {
        if self.midi_range.min_note > self.midi_range.max_note {
            return Err(AudioToMidiError::Config(format!(
                "midi_range.min_note ({}) must be <= max_note ({})",
                self.midi_range.min_note, self.midi_range.max_note
            )));
        }
        if let Some(scale) = &self.scale {
            let _ = scale.root_pitch_class()?;
        }
        if let Some(bpm) = self.bpm.bpm {
            if bpm <= 0.0 || bpm > 400.0 {
                return Err(AudioToMidiError::Config(format!(
                    "bpm ({bpm}) must be in (0.0, 400.0]"
                )));
            }
        }
        Ok(())
    }

    /// Sensible preset configuration for a given instrument.
    pub fn preset_for(instrument: InstrumentType) -> Self {
        let (min_note, max_note, onset, frame, ghost) = match instrument {
            InstrumentType::Drums => (35, 81, 0.55, 0.35, true),
            InstrumentType::Bass => (28, 60, 0.45, 0.30, true),
            InstrumentType::Guitar => (40, 84, 0.50, 0.30, true),
            InstrumentType::MixedGuitar => (40, 76, 0.55, 0.35, true),
            InstrumentType::Synth => (24, 96, 0.45, 0.30, false),
            InstrumentType::Vocals => (45, 84, 0.45, 0.30, true),
        };
        Self {
            instrument,
            midi_range: MidiRange {
                min_note,
                max_note,
                out_of_range_policy: OutOfRangePolicy::TransposeOctave,
            },
            scale: None,
            bpm: BpmConfig::default(),
            postproc: PostProcConfig {
                onset_threshold: onset,
                frame_threshold: frame,
                remove_ghost_notes: ghost,
                ..PostProcConfig::default()
            },
            validator: ValidatorConfig::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config_toml() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.example.toml");
        let cfg = TrackConfig::from_toml_file(&path).expect("example config must be valid");
        assert_eq!(cfg.instrument, InstrumentType::MixedGuitar);
        assert_eq!(cfg.midi_range.min_note, 40);
        assert_eq!(cfg.midi_range.max_note, 76);
        assert_eq!(cfg.bpm.effective_bpm(), 120.0);
        assert!(cfg.validator.read_only);
        let scale = cfg.scale.expect("scale should be present");
        assert!(scale.contains_midi(64).unwrap()); // E4
        assert!(!scale.contains_midi(65).unwrap()); // F4 not in E minor
    }
}
