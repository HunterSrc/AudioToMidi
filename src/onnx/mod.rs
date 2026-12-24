use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ndarray::{s, Array2, Array3, ArrayViewD, Ix3};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;

use crate::error::{AudioToMidiError, Result};
use crate::types::{
    AudioBuffer, ModelOutput, NoteEvent, BASIC_PITCH_MIDI_OFFSET, BASIC_PITCH_NUM_NOTES,
    BASIC_PITCH_SAMPLE_RATE,
};

/// Number of audio samples per Basic Pitch inference window (~1.988 s at 22.05 kHz).
pub const BASIC_PITCH_WINDOW_SAMPLES: usize = 43_844;

/// STFT/CQT hop size used by Basic Pitch (256 samples ≈ 11.61 ms per frame at 22.05 kHz).
pub const BASIC_PITCH_HOP_SAMPLES: usize = 256;

/// Default overlap between consecutive windows (30 frames × 256 samples = 7,680 samples).
pub const BASIC_PITCH_DEFAULT_OVERLAP_FRAMES: usize = 30;
pub const BASIC_PITCH_DEFAULT_OVERLAP_SAMPLES: usize =
    BASIC_PITCH_DEFAULT_OVERLAP_FRAMES * BASIC_PITCH_HOP_SAMPLES;

/// Number of frame-level activations per second emitted by Basic Pitch (~86.1328 Hz).
pub const BASIC_PITCH_FRAME_RATE_HZ: f32 =
    BASIC_PITCH_SAMPLE_RATE as f32 / BASIC_PITCH_HOP_SAMPLES as f32;

/// Number of pitch-contour frequency bins emitted by Basic Pitch (3 bins per semitone × 88).
pub const BASIC_PITCH_NUM_CONTOURS: usize = BASIC_PITCH_NUM_NOTES * 3;

/// Default number of CPU intra-op threads for ONNX Runtime inference.
pub const DEFAULT_INTRA_OP_THREADS: usize = 2;

// TODO(onnx-schema): Verify exact input/output tensor names and shapes against the exported
// `basic_pitch.onnx` file using the inspection script in `docs/onnx_export.md`.
// Expected Spotify Basic Pitch ONNX signature:
// - input:    name = "serving_default_input_2:0" (or "input_2"), shape = [batch, 43844, 1], f32
// - output 0: name = "StatefulPartitionedCall:1" (notes),       shape = [batch, frames, 88], f32
// - output 1: name = "StatefulPartitionedCall:2" (onsets),      shape = [batch, frames, 88], f32
// - output 2: name = "StatefulPartitionedCall:0" (contours),    shape = [batch, frames, 264], f32
const TODO_INPUT_TENSOR_NAME: &str = "serving_default_input_2:0";
const TODO_OUTPUT_NOTES_NAME: &str = "StatefulPartitionedCall:1";
const TODO_OUTPUT_ONSETS_NAME: &str = "StatefulPartitionedCall:2";
const TODO_OUTPUT_CONTOURS_NAME: &str = "StatefulPartitionedCall:0";

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn get_ort_env() -> Result<&'static Environment> {
    let init = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("audio_to_midi")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))
    });
    init.as_ref()
        .map_err(|msg| AudioToMidiError::Onnx(msg.clone()))
}

/// Trait for frame-level pitch/onset inference (Basic Pitch ONNX or offline mock).
pub trait PitchModel {
    fn predict(&self, audio: &AudioBuffer) -> Result<ModelOutput>;
}

/// A single zero-padded audio window prepared for Basic Pitch inference.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioWindow {
    /// Starting sample offset in the original audio buffer.
    pub start_sample: usize,
    /// Number of real (non-padded) audio samples contained in this window.
    pub valid_samples: usize,
    /// Window samples, always of length `window_samples` (tail zero-padded if needed).
    pub samples: Vec<f32>,
}

/// Splits mono PCM audio into overlapping fixed-size windows, zero-padding the final window.
///
/// The stride between consecutive windows is `window_samples - overlap_samples`.
pub fn chunk_audio(
    samples: &[f32],
    window_samples: usize,
    overlap_samples: usize,
) -> Result<Vec<AudioWindow>> {
    if window_samples == 0 {
        return Err(AudioToMidiError::Onnx(
            "window_samples must be greater than 0".to_string(),
        ));
    }
    if overlap_samples >= window_samples {
        return Err(AudioToMidiError::Onnx(format!(
            "overlap_samples ({overlap_samples}) must be smaller than window_samples ({window_samples})"
        )));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }

    let hop = window_samples - overlap_samples;
    let mut windows = Vec::new();
    let mut start = 0usize;

    while start < samples.len() {
        let end = (start + window_samples).min(samples.len());
        let valid_samples = end - start;
        let mut buf = vec![0.0_f32; window_samples];
        buf[..valid_samples].copy_from_slice(&samples[start..end]);

        windows.push(AudioWindow {
            start_sample: start,
            valid_samples,
            samples: buf,
        });

        if end == samples.len() {
            break;
        }
        start += hop;
    }

    Ok(windows)
}

/// Stitches overlapping frame-level activation matrices `[frames, bins]` into a single timeline.
///
/// Uses Basic Pitch's half-overlap trim strategy at interior seams so overlapping frames are
/// neither duplicated nor attenuated. If `target_frames` is provided, the final output is
/// truncated to at most that many frames.
pub fn stitch_activations(
    windows: &[Array2<f32>],
    overlap_frames: usize,
    target_frames: Option<usize>,
) -> Result<Array2<f32>> {
    if windows.is_empty() {
        return Ok(Array2::zeros((0, 0)));
    }

    let num_bins = windows[0].ncols();
    for (idx, w) in windows.iter().enumerate() {
        if w.ncols() != num_bins {
            return Err(AudioToMidiError::Onnx(format!(
                "Window {idx} has {actual} feature bins, expected {num_bins}",
                actual = w.ncols()
            )));
        }
    }

    let half_left = overlap_frames / 2;
    let half_right = overlap_frames - half_left;

    let mut slices = Vec::with_capacity(windows.len());
    let mut total_frames = 0usize;

    for (idx, w) in windows.iter().enumerate() {
        let frames = w.nrows();
        let trim_start = if idx == 0 { 0 } else { half_left.min(frames) };
        let trim_end = if idx + 1 == windows.len() {
            0
        } else {
            half_right.min(frames.saturating_sub(trim_start))
        };
        let keep_end = frames - trim_end;
        total_frames += keep_end.saturating_sub(trim_start);
        slices.push((idx, trim_start, keep_end));
    }

    if let Some(limit) = target_frames {
        total_frames = total_frames.min(limit);
    }

    let mut stitched = Array2::zeros((total_frames, num_bins));
    let mut cursor = 0usize;

    for (idx, start, end) in slices {
        if cursor >= total_frames {
            break;
        }
        let avail = end.saturating_sub(start);
        let take = avail.min(total_frames - cursor);
        if take > 0 {
            let src = windows[idx].slice(s![start..start + take, ..]);
            stitched
                .slice_mut(s![cursor..cursor + take, ..])
                .assign(&src);
            cursor += take;
        }
    }

    Ok(stitched)
}

/// CPU-friendly ONNX Runtime wrapper for `basic_pitch.onnx`.
pub struct OnnxBasicPitch {
    model_path: PathBuf,
    session: Mutex<Session>,
    overlap_samples: usize,
    intra_op_threads: usize,
}

impl OnnxBasicPitch {
    /// Loads a Basic Pitch ONNX model from disk with conservative CPU thread settings.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_options(
            path,
            DEFAULT_INTRA_OP_THREADS,
            BASIC_PITCH_DEFAULT_OVERLAP_SAMPLES,
        )
    }

    /// Loads a Basic Pitch ONNX model with explicit intra-op thread count and window overlap.
    pub fn from_file_with_options(
        path: impl AsRef<Path>,
        intra_op_threads: usize,
        overlap_samples: usize,
    ) -> Result<Self> {
        let model_path = path.as_ref().to_path_buf();
        if !model_path.exists() {
            return Err(AudioToMidiError::Onnx(format!(
                "ONNX model file not found: {}",
                model_path.display()
            )));
        }
        if overlap_samples >= BASIC_PITCH_WINDOW_SAMPLES {
            return Err(AudioToMidiError::Onnx(format!(
                "overlap_samples ({overlap_samples}) must be smaller than BASIC_PITCH_WINDOW_SAMPLES ({BASIC_PITCH_WINDOW_SAMPLES})"
            )));
        }

        let threads = intra_op_threads.max(1);
        let env = get_ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| {
                AudioToMidiError::Onnx(format!("Failed to create ORT session builder: {e}"))
            })?
            .with_optimization_level(GraphOptimizationLevel::All)
            .unwrap_or_else(|e| e.recover())
            .with_intra_threads(threads)
            .map_err(|e| AudioToMidiError::Onnx(format!("Failed to set intra-op threads: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| AudioToMidiError::Onnx(format!("Failed to set inter-op threads: {e}")))?
            .commit_from_file(&model_path)
            .map_err(|e| {
                AudioToMidiError::Onnx(format!(
                    "Failed to load ONNX model '{}': {e}",
                    model_path.display()
                ))
            })?;

        Ok(Self {
            model_path,
            session: Mutex::new(session),
            overlap_samples,
            intra_op_threads: threads,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn overlap_samples(&self) -> usize {
        self.overlap_samples
    }

    pub fn intra_op_threads(&self) -> usize {
        self.intra_op_threads
    }

    fn extract_2d_output(
        view: ArrayViewD<'_, f32>,
        expected_bins: usize,
        label: &str,
    ) -> Result<Array2<f32>> {
        // TODO(onnx-schema): Confirm batch dimension is axis 0 and frames is axis 1
        // for the exported `basic_pitch.onnx` model (`[batch, frames, bins]`).
        let view3 = view.into_dimensionality::<Ix3>().map_err(|e| {
            AudioToMidiError::Onnx(format!(
                "Expected 3D tensor [batch, frames, {expected_bins}] for '{label}': {e}"
            ))
        })?;
        if view3.dim().0 != 1 {
            return Err(AudioToMidiError::Onnx(format!(
                "Expected batch size 1 for '{label}', got {}",
                view3.dim().0
            )));
        }
        if view3.dim().2 != expected_bins {
            return Err(AudioToMidiError::Onnx(format!(
                "Expected {expected_bins} feature bins for '{label}', got {}",
                view3.dim().2
            )));
        }
        Ok(view3.slice(s![0, .., ..]).to_owned())
    }
}

impl PitchModel for OnnxBasicPitch {
    fn predict(&self, audio: &AudioBuffer) -> Result<ModelOutput> {
        if audio.sample_rate != BASIC_PITCH_SAMPLE_RATE {
            return Err(AudioToMidiError::Onnx(format!(
                "Expected {} Hz audio for Basic Pitch, got {} Hz",
                BASIC_PITCH_SAMPLE_RATE, audio.sample_rate
            )));
        }

        if audio.samples.is_empty() {
            return Ok(ModelOutput {
                notes: Array2::zeros((0, BASIC_PITCH_NUM_NOTES)),
                onsets: Array2::zeros((0, BASIC_PITCH_NUM_NOTES)),
                contours: Some(Array2::zeros((0, BASIC_PITCH_NUM_CONTOURS))),
                frame_rate_hz: BASIC_PITCH_FRAME_RATE_HZ,
            });
        }

        let windows = chunk_audio(
            &audio.samples,
            BASIC_PITCH_WINDOW_SAMPLES,
            self.overlap_samples,
        )?;
        let overlap_frames = self.overlap_samples / BASIC_PITCH_HOP_SAMPLES;
        let target_frames =
            ((audio.samples.len() as f64 / BASIC_PITCH_HOP_SAMPLES as f64).ceil() as usize).max(1);

        let mut note_windows = Vec::with_capacity(windows.len());
        let mut onset_windows = Vec::with_capacity(windows.len());
        let mut contour_windows = Vec::with_capacity(windows.len());

        let mut session = self
            .session
            .lock()
            .map_err(|_| AudioToMidiError::Onnx("ONNX session mutex poisoned".to_string()))?;

        for window in &windows {
            // TODO(onnx-schema): Confirm input shape `[1, 43844, 1]` vs `[1, 43844]`
            // depending on how `basic_pitch.onnx` was exported.
            let input_array =
                Array3::from_shape_vec((1, BASIC_PITCH_WINDOW_SAMPLES, 1), window.samples.clone())
                    .map_err(|e| {
                        AudioToMidiError::Onnx(format!("Failed to build input tensor: {e}"))
                    })?;

            let input_tensor = TensorRef::from_array_view(input_array.view()).map_err(|e| {
                AudioToMidiError::Onnx(format!("Failed to wrap input tensor view: {e}"))
            })?;

            // TODO(onnx-schema): Replace placeholder tensor name with the verified input name.
            let input_name = session
                .inputs()
                .first()
                .map(|inp| inp.name().to_string())
                .unwrap_or_else(|| TODO_INPUT_TENSOR_NAME.to_string());

            let outputs = session
                .run(ort::inputs![input_name => input_tensor])
                .map_err(|e| AudioToMidiError::Onnx(format!("ONNX inference failed: {e}")))?;

            // TODO(onnx-schema): Look up outputs using the verified names from `docs/onnx_export.md`
            // (notes [batch, frames, 88], onsets [batch, frames, 88], contours [batch, frames, 264]).
            let notes_val = outputs.get(TODO_OUTPUT_NOTES_NAME).ok_or_else(|| {
                AudioToMidiError::Onnx(format!(
                    "Missing expected notes output tensor '{TODO_OUTPUT_NOTES_NAME}'"
                ))
            })?;
            let onsets_val = outputs.get(TODO_OUTPUT_ONSETS_NAME).ok_or_else(|| {
                AudioToMidiError::Onnx(format!(
                    "Missing expected onsets output tensor '{TODO_OUTPUT_ONSETS_NAME}'"
                ))
            })?;
            let contours_val = outputs.get(TODO_OUTPUT_CONTOURS_NAME);

            let notes_view = notes_val.try_extract_array::<f32>().map_err(|e| {
                AudioToMidiError::Onnx(format!("Failed to extract notes tensor: {e}"))
            })?;
            let onsets_view = onsets_val.try_extract_array::<f32>().map_err(|e| {
                AudioToMidiError::Onnx(format!("Failed to extract onsets tensor: {e}"))
            })?;

            note_windows.push(Self::extract_2d_output(
                notes_view,
                BASIC_PITCH_NUM_NOTES,
                "notes",
            )?);
            onset_windows.push(Self::extract_2d_output(
                onsets_view,
                BASIC_PITCH_NUM_NOTES,
                "onsets",
            )?);

            if let Some(c_val) = contours_val {
                let c_view = c_val.try_extract_array::<f32>().map_err(|e| {
                    AudioToMidiError::Onnx(format!("Failed to extract contours tensor: {e}"))
                })?;
                contour_windows.push(Self::extract_2d_output(
                    c_view,
                    BASIC_PITCH_NUM_CONTOURS,
                    "contours",
                )?);
            }
        }

        let notes = stitch_activations(&note_windows, overlap_frames, Some(target_frames))?;
        let onsets = stitch_activations(&onset_windows, overlap_frames, Some(target_frames))?;
        let contours = if contour_windows.len() == note_windows.len() && !contour_windows.is_empty()
        {
            Some(stitch_activations(
                &contour_windows,
                overlap_frames,
                Some(target_frames),
            )?)
        } else {
            None
        };

        Ok(ModelOutput {
            notes,
            onsets,
            contours,
            frame_rate_hz: BASIC_PITCH_FRAME_RATE_HZ,
        })
    }
}

/// Deterministic mock pitch model for offline end-to-end testing without a `.onnx` file.
#[derive(Debug, Clone)]
pub struct MockPitchModel {
    notes: Vec<NoteEvent>,
    frame_rate_hz: f32,
}

impl Default for MockPitchModel {
    fn default() -> Self {
        Self {
            notes: vec![
                NoteEvent {
                    pitch_midi: 64, // E4
                    start_sec: 0.10,
                    end_sec: 0.55,
                    velocity: 100,
                    confidence: 0.90,
                },
                NoteEvent {
                    pitch_midi: 67, // G4
                    start_sec: 0.65,
                    end_sec: 1.15,
                    velocity: 96,
                    confidence: 0.88,
                },
            ],
            frame_rate_hz: BASIC_PITCH_FRAME_RATE_HZ,
        }
    }
}

impl MockPitchModel {
    /// Creates a deterministic mock model emitting frame-level activations for the given notes.
    pub fn with_notes(notes: Vec<NoteEvent>) -> Self {
        Self {
            notes,
            frame_rate_hz: BASIC_PITCH_FRAME_RATE_HZ,
        }
    }

    /// Overrides the frame rate (in Hz) used to rasterize synthetic notes into activation frames.
    pub fn with_frame_rate_hz(mut self, frame_rate_hz: f32) -> Self {
        self.frame_rate_hz = frame_rate_hz.max(1.0);
        self
    }

    pub fn notes(&self) -> &[NoteEvent] {
        &self.notes
    }
}

impl PitchModel for MockPitchModel {
    fn predict(&self, audio: &AudioBuffer) -> Result<ModelOutput> {
        let max_note_end = self.notes.iter().map(|n| n.end_sec).fold(0.0_f64, f64::max);
        let duration_sec = audio.duration_sec().max(max_note_end);
        let num_frames = ((duration_sec * self.frame_rate_hz as f64).ceil() as usize).max(1);

        let mut notes = Array2::<f32>::zeros((num_frames, BASIC_PITCH_NUM_NOTES));
        let mut onsets = Array2::<f32>::zeros((num_frames, BASIC_PITCH_NUM_NOTES));
        let mut contours = Array2::<f32>::zeros((num_frames, BASIC_PITCH_NUM_CONTOURS));

        for ev in &self.notes {
            if ev.pitch_midi < BASIC_PITCH_MIDI_OFFSET {
                continue;
            }
            let bin = (ev.pitch_midi - BASIC_PITCH_MIDI_OFFSET) as usize;
            if bin >= BASIC_PITCH_NUM_NOTES {
                continue;
            }

            let start_frame = ((ev.start_sec.max(0.0) * self.frame_rate_hz as f64).floor()
                as usize)
                .min(num_frames.saturating_sub(1));
            let end_frame = ((ev.end_sec.max(ev.start_sec) * self.frame_rate_hz as f64).ceil()
                as usize)
                .clamp(start_frame + 1, num_frames);

            let note_prob = ev.confidence.clamp(0.0, 1.0);
            let onset_prob = note_prob.max((ev.velocity as f32 / 127.0).clamp(0.0, 1.0));
            let contour_bin = bin * 3 + 1;

            if onset_prob > onsets[[start_frame, bin]] {
                onsets[[start_frame, bin]] = onset_prob;
            }
            for frame in start_frame..end_frame {
                if note_prob > notes[[frame, bin]] {
                    notes[[frame, bin]] = note_prob;
                }
                if note_prob > contours[[frame, contour_bin]] {
                    contours[[frame, contour_bin]] = note_prob;
                }
            }
        }

        Ok(ModelOutput {
            notes,
            onsets,
            contours: Some(contours),
            frame_rate_hz: self.frame_rate_hz,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_model_default_emits_expected_shapes_and_notes() {
        let model = MockPitchModel::default();
        let audio = AudioBuffer {
            samples: vec![0.0; BASIC_PITCH_SAMPLE_RATE as usize * 2],
            sample_rate: BASIC_PITCH_SAMPLE_RATE,
        };

        let out = model.predict(&audio).expect("mock predict should succeed");
        let expected_frames = (2.0_f64 * BASIC_PITCH_FRAME_RATE_HZ as f64).ceil() as usize;

        assert_eq!(out.notes.dim(), (expected_frames, BASIC_PITCH_NUM_NOTES));
        assert_eq!(out.onsets.dim(), (expected_frames, BASIC_PITCH_NUM_NOTES));
        assert_eq!(
            out.contours.as_ref().expect("contours present").dim(),
            (expected_frames, BASIC_PITCH_NUM_CONTOURS)
        );
        assert!((out.frame_rate_hz - BASIC_PITCH_FRAME_RATE_HZ).abs() < 1e-4);

        // MIDI 64 (E4) and 67 (G4) must have active note/onset bins.
        let bin_e4 = (64 - BASIC_PITCH_MIDI_OFFSET) as usize;
        let bin_g4 = (67 - BASIC_PITCH_MIDI_OFFSET) as usize;
        let max_e4_note = out.notes.column(bin_e4).iter().copied().fold(0.0, f32::max);
        let max_g4_note = out.notes.column(bin_g4).iter().copied().fold(0.0, f32::max);
        let max_e4_onset = out
            .onsets
            .column(bin_e4)
            .iter()
            .copied()
            .fold(0.0, f32::max);
        let max_g4_onset = out
            .onsets
            .column(bin_g4)
            .iter()
            .copied()
            .fold(0.0, f32::max);

        assert!(max_e4_note >= 0.85);
        assert!(max_g4_note >= 0.85);
        assert!(max_e4_onset >= 0.85);
        assert!(max_g4_onset >= 0.85);

        // All probabilities stay in [0.0, 1.0].
        assert!(out.notes.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(out.onsets.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn mock_model_with_custom_notes_places_activations() {
        let custom = vec![NoteEvent {
            pitch_midi: 60, // C4
            start_sec: 0.5,
            end_sec: 1.0,
            velocity: 120,
            confidence: 0.75,
        }];
        let model = MockPitchModel::with_notes(custom).with_frame_rate_hz(100.0);
        let audio = AudioBuffer {
            samples: vec![0.0; BASIC_PITCH_SAMPLE_RATE as usize],
            sample_rate: BASIC_PITCH_SAMPLE_RATE,
        };

        let out = model.predict(&audio).expect("mock predict should succeed");
        let bin_c4 = (60 - BASIC_PITCH_MIDI_OFFSET) as usize;

        assert_eq!(out.notes.nrows(), 100);
        assert!((out.onsets[[50, bin_c4]] - (120.0 / 127.0)).abs() < 1e-4);
        assert!((out.notes[[50, bin_c4]] - 0.75).abs() < 1e-4);
        assert!((out.notes[[99, bin_c4]] - 0.75).abs() < 1e-4);
        assert_eq!(out.notes[[49, bin_c4]], 0.0);
        assert_eq!(out.onsets[[51, bin_c4]], 0.0);
    }

    #[test]
    fn chunk_audio_handles_overlap_and_zero_padding() {
        let empty = chunk_audio(&[], 10, 2).unwrap();
        assert!(empty.is_empty());

        assert!(chunk_audio(&[1.0; 10], 0, 0).is_err());
        assert!(chunk_audio(&[1.0; 10], 10, 10).is_err());

        let samples: Vec<f32> = (0..18).map(|i| i as f32).collect();
        let windows = chunk_audio(&samples, 10, 4).unwrap();
        // hop = 6: [0..10], [6..16], [12..18 + 4 zeros]
        assert_eq!(windows.len(), 3);
        assert_eq!(windows[0].start_sample, 0);
        assert_eq!(windows[0].valid_samples, 10);
        assert_eq!(windows[1].start_sample, 6);
        assert_eq!(windows[1].valid_samples, 10);
        assert_eq!(windows[2].start_sample, 12);
        assert_eq!(windows[2].valid_samples, 6);
        assert_eq!(windows[2].samples.len(), 10);
        assert_eq!(&windows[2].samples[6..], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn stitch_activations_trims_overlap_and_validates_dims() {
        let w0 = Array2::from_shape_fn((6, 2), |(r, c)| (r * 10 + c) as f32);
        let w1 = Array2::from_shape_fn((6, 2), |(r, c)| (100 + r * 10 + c) as f32);

        // overlap = 2 -> half_left = 1, half_right = 1
        // w0 keeps rows 0..5 (5 rows), w1 keeps rows 1..6 (5 rows) -> total 10 rows
        let stitched = stitch_activations(&[w0.clone(), w1.clone()], 2, None).unwrap();
        assert_eq!(stitched.dim(), (10, 2));
        assert_eq!(stitched[[0, 0]], w0[[0, 0]]);
        assert_eq!(stitched[[4, 0]], w0[[4, 0]]);
        assert_eq!(stitched[[5, 0]], w1[[1, 0]]);
        assert_eq!(stitched[[9, 0]], w1[[5, 0]]);

        let truncated = stitch_activations(&[w0, w1], 2, Some(7)).unwrap();
        assert_eq!(truncated.dim(), (7, 2));

        let bad_w = Array2::zeros((6, 3));
        assert!(stitch_activations(&[Array2::zeros((6, 2)), bad_w], 2, None).is_err());
    }

    #[test]
    fn onnx_from_file_errors_on_missing_model() {
        let missing = std::env::temp_dir().join("audio_to_midi_nonexistent_model.onnx");
        let err = match OnnxBasicPitch::from_file(&missing) {
            Ok(_) => panic!("expected error for missing model"),
            Err(e) => e,
        };
        assert!(matches!(err, AudioToMidiError::Onnx(_)));
        assert!(err.to_string().contains("not found"));
    }
}
