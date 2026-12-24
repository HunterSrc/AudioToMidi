pub mod cli;
pub mod config;
pub mod error;
pub mod ingest;
pub mod midi;
pub mod onnx;
pub mod postproc;
pub mod types;
pub mod validator;

use std::fs;
use std::path::Path;

use crate::config::TrackConfig;
use crate::error::{AudioToMidiError, Result};
use crate::ingest::AudioIngestor;
use crate::midi::MidiWriter;
use crate::onnx::PitchModel;
use crate::postproc::PostProcessor;
use crate::types::{NoteEvent, ValidationReport};
use crate::validator::DiagnosticValidator;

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
        config.validate()?;

        // 1. Pre-processing
        let audio = self.ingestor.load_and_prepare(input_audio, config)?;

        // 2. Pitch/onset inference
        let activations = self.model.predict(&audio)?;

        // 3. Musical post-processing
        let notes = self.postproc.process(&activations, config)?;

        // 4. MIDI export
        self.midi_writer.write_midi(&notes, config, output_midi)?;

        // 5. Non-destructive diagnostic validation (read-only on `notes`)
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

        Ok(PipelineOutput { notes, report })
    }
}
