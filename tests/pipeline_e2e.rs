use std::f32::consts::PI;
use std::fs;

use hound::{SampleFormat, WavSpec, WavWriter};
use midly::Smf;
use tempfile::tempdir;

use audio_to_midi::config::{InstrumentType, TrackConfig};
use audio_to_midi::ingest::DefaultAudioIngestor;
use audio_to_midi::midi::StandardMidiWriter;
use audio_to_midi::onnx::MockPitchModel;
use audio_to_midi::postproc::DefaultPostProcessor;
use audio_to_midi::types::{NoteEvent, ValidationReport};
use audio_to_midi::validator::AdditiveDiagnosticValidator;
use audio_to_midi::Pipeline;

fn write_synthetic_wav(path: &std::path::Path, sample_rate: u32, duration_sec: f32, freq_hz: f32) {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec).expect("create synthetic wav");
    let num_samples = (sample_rate as f32 * duration_sec) as usize;
    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let sample = if t < 0.5 {
            0.5 * (2.0 * PI * freq_hz * t).sin()
        } else {
            0.0
        };
        writer.write_sample(sample).expect("write wav sample");
    }
    writer.finalize().expect("finalize wav");
}

#[test]
fn end_to_end_pipeline_with_mock_model_writes_midi_and_report() {
    let dir = tempdir().expect("create tempdir");
    let wav_path = dir.path().join("input.wav");
    let mid_path = dir.path().join("output.mid");
    let report_path = dir.path().join("report.json");

    // 1.0s mono WAV: 440 Hz (A4 / MIDI 69) for 0.0..0.5s, silence for 0.5..1.0s
    write_synthetic_wav(&wav_path, 44_100, 1.0, 440.0);

    let mut cfg = TrackConfig::preset_for(InstrumentType::MixedGuitar);
    cfg.midi_range.min_note = 40;
    cfg.midi_range.max_note = 76;

    // Mock model outputs one matching note (MIDI 69) and one spurious note in silence (MIDI 70)
    let mock = MockPitchModel::with_notes(vec![
        NoteEvent {
            pitch_midi: 69,
            start_sec: 0.0,
            end_sec: 0.5,
            velocity: 100,
            confidence: 0.92,
        },
        NoteEvent {
            pitch_midi: 70,
            start_sec: 0.625,
            end_sec: 0.875,
            velocity: 90,
            confidence: 0.85,
        },
    ]);

    let pipeline = Pipeline::new(
        DefaultAudioIngestor,
        mock,
        DefaultPostProcessor,
        StandardMidiWriter,
        AdditiveDiagnosticValidator,
    );

    let output = pipeline
        .run(&wav_path, &cfg, &mid_path, Some(&report_path))
        .expect("pipeline should succeed");

    // Pipeline must not drop notes in read-only validator mode
    assert_eq!(output.notes.len(), 2);
    assert!(output.report.read_only);
    assert_eq!(output.report.total_notes, 2);
    assert!(
        output.report.flagged_notes >= 1,
        "spurious note in silence should be flagged"
    );

    // Output MIDI must exist and parse cleanly
    let midi_bytes = fs::read(&mid_path).expect("read output midi");
    let smf = Smf::parse(&midi_bytes).expect("parse output midi");
    assert_eq!(smf.tracks.len(), 1);

    // Diagnostic report JSON must exist and deserialize cleanly
    let report_json = fs::read_to_string(&report_path).expect("read report.json");
    let parsed: ValidationReport = serde_json::from_str(&report_json).expect("parse report.json");
    assert_eq!(parsed.total_notes, 2);
    assert!(parsed.issues.iter().any(|i| i.pitch_midi == 70));
}
