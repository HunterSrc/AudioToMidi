use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Sample rate expected by Basic Pitch ONNX models (22.05 kHz mono).
pub const BASIC_PITCH_SAMPLE_RATE: u32 = 22_050;

/// Number of MIDI pitch bins emitted by Basic Pitch (MIDI 21 = A0 .. MIDI 108 = C8).
pub const BASIC_PITCH_NUM_NOTES: usize = 88;

/// Lowest MIDI pitch bin index (A0 = 21).
pub const BASIC_PITCH_MIDI_OFFSET: u8 = 21;

/// Normalized mono audio buffer ready for model inference or diagnostic comparison.
#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioBuffer {
    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

/// Frame-level activations returned by Basic Pitch (or a mock model).
///
/// Shape convention:
/// - `notes`: `[num_frames, 88]` probabilities in `[0.0, 1.0]` for MIDI 21..=108
/// - `onsets`: `[num_frames, 88]` onset probabilities in `[0.0, 1.0]`
/// - `contours`: optional `[num_frames, 264]` pitch-bend contour probabilities
#[derive(Debug, Clone)]
pub struct ModelOutput {
    pub notes: Array2<f32>,
    pub onsets: Array2<f32>,
    pub contours: Option<Array2<f32>>,
    /// Number of activation frames per second (Basic Pitch default ~ 22050 / 256 ≈ 86.1328 Hz).
    pub frame_rate_hz: f32,
}

/// Discrete musical note event in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoteEvent {
    pub pitch_midi: u8,
    pub start_sec: f64,
    pub end_sec: f64,
    pub velocity: u8,
    pub confidence: f32,
}

impl NoteEvent {
    pub fn duration_sec(&self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

/// Reason why the diagnostic validator flagged a note as potentially misaligned or spurious.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueReason {
    LowEnergyMatch,
    TimingOffset,
    PossibleSpurious,
}

/// Metrics computed by comparing original audio vs. locally resynthesized MIDI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticMetrics {
    pub original_rms: f32,
    pub synth_rms: f32,
    pub energy_ratio: f32,
    pub spectral_match: f32,
    pub timing_offset_ms: f32,
}

/// A single diagnostic finding for a transcribed note (non-destructive).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticIssue {
    pub note_index: usize,
    pub timestamp_sec: f64,
    pub pitch_midi: u8,
    pub confidence: f32,
    pub reason: IssueReason,
    pub metrics: DiagnosticMetrics,
}

/// Full non-destructive validation report exported to `report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub read_only: bool,
    pub total_notes: usize,
    pub flagged_notes: usize,
    pub overall_alignment_score: f32,
    pub issues: Vec<DiagnosticIssue>,
}
