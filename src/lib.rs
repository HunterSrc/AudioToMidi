pub mod cli;
pub mod config;
pub mod error;
pub mod ingest;
pub mod midi;
pub mod onnx;
pub mod postproc;
pub mod types;
pub mod validator;
pub mod web;

use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::config::TrackConfig;
use crate::error::{AudioToMidiError, Result};
use crate::ingest::AudioIngestor;
use crate::midi::MidiWriter;
use crate::onnx::PitchModel;
use crate::postproc::PostProcessor;
use crate::types::{NoteEvent, ValidationReport};
use crate::validator::DiagnosticValidator;

/// Discrete stages of the local transcription pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    Upload,
    Ingest,
    Onnx,
    Postproc,
    Midi,
    Validator,
    Done,
    Error,
}

/// Real-time status event emitted during pipeline execution (used by the Web UI SSE stream).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineEvent {
    pub stage: PipelineStage,
    pub status: String,
    pub progress: u8,
    pub message: String,
    pub elapsed_ms: Option<u64>,
}

/// Result of running the full transcription + diagnostic pipeline.
#[derive(Debug, Clone)]
pub struct PipelineOutput {
    pub notes: Vec<NoteEvent>,
    pub report: ValidationReport,
}

/// Orchestrates the 4-stage transcription pipeline plus non-destructive validation:
/// 1. `ingest`: decode, mono downmix, normalize, resample to 22050 Hz, instrument conditioning
/// 2. `onnx`: frame-level pitch/onset inference
/// 3. `postproc`: note decoding, range/scale policy, ghost-note pruning, BPM quantization
/// 4. `midi`: standard `.mid` export
/// 5. `validator`: read-only resynthesis & RMS/FFT/timing report (`report.json`)
pub struct Pipeline<I, M, P, W, V> {
    ingestor: I,
    model: M,
    postproc: P,
    midi_writer: W,
    validator: V,
}

impl<I, M, P, W, V> Pipeline<I, M, P, W, V>
where
    I: AudioIngestor,
    M: PitchModel,
    P: PostProcessor,
    W: MidiWriter,
    V: DiagnosticValidator,
{
    pub fn new(ingestor: I, model: M, postproc: P, midi_writer: W, validator: V) -> Self {
        Self {
            ingestor,
            model,
            postproc,
            midi_writer,
            validator,
        }
    }

    /// Runs the full offline pipeline from an audio file to a `.mid` file and optional `report.json`.
    pub fn run(
        &self,
        input_audio: &Path,
        config: &TrackConfig,
        output_midi: &Path,
        report_path: Option<&Path>,
    ) -> Result<PipelineOutput> {
        self.run_with_progress(input_audio, config, output_midi, report_path, |_| {})
    }

    /// Runs the full offline pipeline while emitting structured stage progress events.
    pub fn run_with_progress<F>(
        &self,
        input_audio: &Path,
        config: &TrackConfig,
        output_midi: &Path,
        report_path: Option<&Path>,
        mut on_event: F,
    ) -> Result<PipelineOutput>
    where
        F: FnMut(PipelineEvent),
    {
        config.validate()?;

        // 1. Pre-processing
        on_event(PipelineEvent {
            stage: PipelineStage::Ingest,
            status: "running".to_string(),
            progress: 10,
            message: "Decoding audio, downmixing mono, resampling to 22050 Hz...".to_string(),
            elapsed_ms: None,
        });
        let t0 = Instant::now();
        let audio = self.ingestor.load_and_prepare(input_audio, config)?;
        on_event(PipelineEvent {
            stage: PipelineStage::Ingest,
            status: "done".to_string(),
            progress: 25,
            message: format!(
                "Prepared {:.2}s of mono audio ({} Hz)",
                audio.duration_sec(),
                audio.sample_rate
            ),
            elapsed_ms: Some(t0.elapsed().as_millis() as u64),
        });

        // 2. Pitch/onset inference
        on_event(PipelineEvent {
            stage: PipelineStage::Onnx,
            status: "running".to_string(),
            progress: 30,
            message: "Running Basic Pitch inference...".to_string(),
            elapsed_ms: None,
        });
        let t1 = Instant::now();
        let activations = self.model.predict(&audio)?;
        on_event(PipelineEvent {
            stage: PipelineStage::Onnx,
            status: "done".to_string(),
            progress: 60,
            message: format!(
                "Inference complete ({} frames @ {:.1} Hz)",
                activations.notes.dim().0,
                activations.frame_rate_hz
            ),
            elapsed_ms: Some(t1.elapsed().as_millis() as u64),
        });

        // 3. Musical post-processing
        on_event(PipelineEvent {
            stage: PipelineStage::Postproc,
            status: "running".to_string(),
            progress: 65,
            message: "Decoding notes, applying range/scale/BPM quantization...".to_string(),
            elapsed_ms: None,
        });
        let t2 = Instant::now();
        let notes = self.postproc.process(&activations, config)?;
        on_event(PipelineEvent {
            stage: PipelineStage::Postproc,
            status: "done".to_string(),
            progress: 78,
            message: format!("Decoded {} musical note events", notes.len()),
            elapsed_ms: Some(t2.elapsed().as_millis() as u64),
        });

        // 4. MIDI export
        on_event(PipelineEvent {
            stage: PipelineStage::Midi,
            status: "running".to_string(),
            progress: 82,
            message: "Exporting Standard MIDI File (.mid)...".to_string(),
            elapsed_ms: None,
        });
        let t3 = Instant::now();
        self.midi_writer.write_midi(&notes, config, output_midi)?;
        on_event(PipelineEvent {
            stage: PipelineStage::Midi,
            status: "done".to_string(),
            progress: 88,
            message: format!("MIDI exported to {}", output_midi.display()),
            elapsed_ms: Some(t3.elapsed().as_millis() as u64),
        });

        // 5. Non-destructive diagnostic validation (read-only on `notes`)
        on_event(PipelineEvent {
            stage: PipelineStage::Validator,
            status: "running".to_string(),
            progress: 92,
            message: "Resynthesizing and validating alignment (read-only)...".to_string(),
            elapsed_ms: None,
        });
        let t4 = Instant::now();
        let report = self.validator.validate(&audio, &notes, config)?;

        if let Some(path) = report_path {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let json = serde_json::to_string_pretty(&report).map_err(|e| {
                AudioToMidiError::Validation(format!("Failed to serialize validation report: {e}"))
            })?;
            fs::write(path, json)?;
        }

        on_event(PipelineEvent {
            stage: PipelineStage::Validator,
            status: "done".to_string(),
            progress: 98,
            message: format!(
                "Validation complete: score {:.2}, flagged {}/{}",
                report.overall_alignment_score, report.flagged_notes, report.total_notes
            ),
            elapsed_ms: Some(t4.elapsed().as_millis() as u64),
        });

        on_event(PipelineEvent {
            stage: PipelineStage::Done,
            status: "done".to_string(),
            progress: 100,
            message: "Transcription pipeline finished successfully.".to_string(),
            elapsed_ms: None,
        });

        Ok(PipelineOutput { notes, report })
    }
}
