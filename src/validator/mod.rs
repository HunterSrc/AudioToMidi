use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use crate::config::{InstrumentType, TrackConfig};
use crate::error::{AudioToMidiError, Result};
use crate::types::{
    AudioBuffer, DiagnosticIssue, DiagnosticMetrics, IssueReason, NoteEvent, ValidationReport,
};

const SPURIOUS_RMS_THRESHOLD: f32 = 1e-3;
const SPURIOUS_SPECTRAL_THRESHOLD: f32 = 0.10;
const MIN_FFT_LEN: usize = 256;
const MAX_FFT_LEN: usize = 16_384;

/// Non-destructive diagnostic validator: compares original audio against locally resynthesized MIDI.
/// Must never mutate or delete notes in `notes`.
pub trait DiagnosticValidator {
    fn validate(
        &self,
        original_audio: &AudioBuffer,
        notes: &[NoteEvent],
        config: &TrackConfig,
    ) -> Result<ValidationReport>;
}

/// Lightweight pure-Rust additive synthesizer + RMS/FFT comparator.
#[derive(Debug, Default)]
pub struct AdditiveDiagnosticValidator;

impl DiagnosticValidator for AdditiveDiagnosticValidator {
    fn validate(
        &self,
        original_audio: &AudioBuffer,
        notes: &[NoteEvent],
        config: &TrackConfig,
    ) -> Result<ValidationReport> {
        let sample_rate = original_audio.sample_rate;
        if sample_rate == 0 {
            return Err(AudioToMidiError::Validation(
                "Original audio sample_rate must be > 0".to_string(),
            ));
        }

        if notes.is_empty() {
            return Ok(ValidationReport {
                read_only: config.validator.read_only,
                total_notes: 0,
                flagged_notes: 0,
                overall_alignment_score: 1.0,
                issues: Vec::new(),
            });
        }

        let synth_samples = resynthesize_notes(
            notes,
            sample_rate,
            original_audio.samples.len(),
            config.instrument,
        );

        let mut planner = FftPlanner::<f32>::new();
        let mut issues = Vec::new();
        let mut score_sum = 0.0_f32;
        let total_len = original_audio.samples.len();

        for (note_index, note) in notes.iter().enumerate() {
            let start_idx = ((note.start_sec.max(0.0)) * sample_rate as f64).round() as usize;
            let end_idx = ((note.end_sec.max(0.0)) * sample_rate as f64).round() as usize;
            let start_idx = start_idx.min(total_len);
            let end_idx = end_idx.min(total_len);

            if end_idx <= start_idx {
                let metrics = DiagnosticMetrics {
                    original_rms: 0.0,
                    synth_rms: 0.0,
                    energy_ratio: 0.0,
                    spectral_match: 0.0,
                    timing_offset_ms: 0.0,
                };
                issues.push(DiagnosticIssue {
                    note_index,
                    timestamp_sec: note.start_sec,
                    pitch_midi: note.pitch_midi,
                    confidence: note.confidence,
                    reason: IssueReason::PossibleSpurious,
                    metrics,
                });
                continue;
            }

            let orig_slice = &original_audio.samples[start_idx..end_idx];
            let synth_slice = &synth_samples[start_idx..end_idx];

            let original_rms = compute_rms(orig_slice);
            let synth_rms = compute_rms(synth_slice);
            let energy_ratio = if synth_rms <= 1e-6 {
                if original_rms <= 1e-6 {
                    1.0
                } else {
                    0.0
                }
            } else {
                (original_rms / synth_rms).clamp(0.0, 1.0)
            };

            let spectral_match =
                compute_spectral_match(orig_slice, sample_rate, note.pitch_midi, &mut planner);

            let orig_onset_ms = estimate_first_envelope_peak_ms(orig_slice, sample_rate);
            let synth_onset_ms = estimate_first_envelope_peak_ms(synth_slice, sample_rate);
            let timing_offset_ms = orig_onset_ms - synth_onset_ms;

            let reason = if original_rms < SPURIOUS_RMS_THRESHOLD
                || spectral_match < SPURIOUS_SPECTRAL_THRESHOLD
            {
                Some(IssueReason::PossibleSpurious)
            } else if energy_ratio < config.validator.min_energy_match {
                Some(IssueReason::LowEnergyMatch)
            } else if timing_offset_ms.abs() > config.validator.max_timing_offset_ms {
                Some(IssueReason::TimingOffset)
            } else {
                None
            };

            let max_offset = config.validator.max_timing_offset_ms.max(1.0);
            let timing_score =
                (1.0 - (timing_offset_ms.abs() / (max_offset * 2.0))).clamp(0.0, 1.0);
            let note_score =
                (0.35 * energy_ratio + 0.45 * spectral_match + 0.20 * timing_score).clamp(0.0, 1.0);
            score_sum += note_score;

            if let Some(reason) = reason {
                issues.push(DiagnosticIssue {
                    note_index,
                    timestamp_sec: note.start_sec,
                    pitch_midi: note.pitch_midi,
                    confidence: note.confidence,
                    reason,
                    metrics: DiagnosticMetrics {
                        original_rms,
                        synth_rms,
                        energy_ratio,
                        spectral_match,
                        timing_offset_ms,
                    },
                });
            }
        }

        let overall_alignment_score = (score_sum / notes.len() as f32).clamp(0.0, 1.0);

        Ok(ValidationReport {
            read_only: config.validator.read_only,
            total_notes: notes.len(),
            flagged_notes: issues.len(),
            overall_alignment_score,
            issues,
        })
    }
}

/// Deterministic pure-Rust additive resynthesis of MIDI note events (no SoundFont needed).
pub fn resynthesize_notes(
    notes: &[NoteEvent],
    sample_rate: u32,
    duration_samples: usize,
    instrument: InstrumentType,
) -> Vec<f32> {
    if sample_rate == 0 || duration_samples == 0 {
        return Vec::new();
    }

    let mut buffer = vec![0.0_f32; duration_samples];
    if notes.is_empty() {
        return buffer;
    }

    let sr = sample_rate as f32;
    let nyquist = sr * 0.49;
    let harmonics = harmonics_for_instrument(instrument);
    let harmonic_norm: f32 = harmonics
        .iter()
        .map(|(_, weight)| *weight)
        .sum::<f32>()
        .max(1.0);

    for note in notes {
        let start_idx = ((note.start_sec.max(0.0)) * sample_rate as f64).round() as usize;
        let end_idx = ((note.end_sec.max(0.0)) * sample_rate as f64).round() as usize;
        if start_idx >= duration_samples || end_idx <= start_idx {
            continue;
        }
        let end_idx = end_idx.min(duration_samples);
        let note_len = end_idx - start_idx;

        let f0 = midi_to_freq(note.pitch_midi);
        let velocity_gain = (note.velocity as f32 / 127.0).clamp(0.05, 1.0);

        // Short ADSR envelope to prevent clicks while preserving attack alignment.
        let attack_samples = ((0.005 * sr) as usize).clamp(1, (note_len / 4).max(1));
        let release_samples = ((0.015 * sr) as usize).clamp(1, (note_len / 3).max(1));
        let decay_samples =
            ((0.020 * sr) as usize).min(note_len.saturating_sub(attack_samples + release_samples));
        let sustain_level = 0.75_f32;

        for (i, sample_slot) in buffer[start_idx..end_idx].iter_mut().enumerate() {
            let env = adsr_envelope(
                i,
                note_len,
                attack_samples,
                decay_samples,
                release_samples,
                sustain_level,
            );
            let t = i as f32 / sr;
            let mut value = 0.0_f32;

            for &(multiplier, weight) in harmonics {
                let freq = f0 * multiplier;
                if freq <= nyquist {
                    value += weight * (std::f32::consts::TAU * freq * t).sin();
                }
            }

            *sample_slot += (value / harmonic_norm) * velocity_gain * env;
        }
    }

    // Soft peak normalization to avoid clipping in polyphony without distorting harmonic ratios.
    let peak = buffer.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak > 0.95 {
        let scale = 0.95 / peak;
        for sample in &mut buffer {
            *sample *= scale;
        }
    }

    buffer
}

fn midi_to_freq(pitch_midi: u8) -> f32 {
    440.0 * 2.0_f32.powf((pitch_midi as f32 - 69.0) / 12.0)
}

fn harmonics_for_instrument(instrument: InstrumentType) -> &'static [(f32, f32)] {
    match instrument {
        InstrumentType::Drums => &[(1.0, 1.0), (1.5, 0.35), (2.0, 0.20)],
        InstrumentType::Bass => &[(1.0, 1.0), (2.0, 0.45), (3.0, 0.15)],
        InstrumentType::Guitar | InstrumentType::MixedGuitar => {
            &[(1.0, 1.0), (2.0, 0.50), (3.0, 0.25), (4.0, 0.12)]
        }
        InstrumentType::Synth => &[(1.0, 1.0), (2.0, 0.50), (3.0, 0.33), (4.0, 0.25)],
        InstrumentType::Vocals => &[(1.0, 1.0), (2.0, 0.35), (3.0, 0.20)],
    }
}

fn adsr_envelope(
    idx: usize,
    total: usize,
    attack: usize,
    decay: usize,
    release: usize,
    sustain: f32,
) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let release_start = total.saturating_sub(release);
    if idx < attack {
        return (idx + 1) as f32 / attack.max(1) as f32;
    }
    if idx >= release_start {
        let rel_pos = idx - release_start;
        let rel_frac = 1.0 - (rel_pos as f32 / release.max(1) as f32);
        return (sustain * rel_frac).max(0.0);
    }
    if idx < attack + decay && decay > 0 {
        let dec_frac = (idx - attack) as f32 / decay as f32;
        return 1.0 - (1.0 - sustain) * dec_frac;
    }
    sustain
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

fn compute_spectral_match(
    samples: &[f32],
    sample_rate: u32,
    pitch_midi: u8,
    planner: &mut FftPlanner<f32>,
) -> f32 {
    if samples.is_empty() || sample_rate == 0 {
        return 0.0;
    }

    let fft_len = samples
        .len()
        .next_power_of_two()
        .clamp(MIN_FFT_LEN, MAX_FFT_LEN);
    let active_len = samples.len().min(fft_len);

    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    if active_len == 1 {
        spectrum[0].re = samples[0];
    } else {
        let denom = (active_len - 1) as f32;
        for (i, &sample) in samples[..active_len].iter().enumerate() {
            let hann = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / denom).cos());
            spectrum[i].re = sample * hann;
        }
    }

    let fft = planner.plan_fft_forward(fft_len);
    fft.process(&mut spectrum);

    let half_bins = fft_len / 2;
    if half_bins == 0 {
        return 0.0;
    }

    let bin_hz = sample_rate as f32 / fft_len as f32;
    let semitone = 2.0_f32.powf(1.0 / 12.0);
    let f0 = midi_to_freq(pitch_midi);
    let f1 = f0 * 2.0;

    let f0_lo = f0 / semitone;
    let f0_hi = f0 * semitone;
    let f1_lo = f1 / semitone;
    let f1_hi = f1 * semitone;

    let nearest_f0_bin = (f0 / bin_hz).round() as usize;
    let nearest_f1_bin = (f1 / bin_hz).round() as usize;

    let mut total_energy = 0.0_f32;
    let mut target_energy = 0.0_f32;

    for (k, bin) in spectrum.iter().take(half_bins).enumerate().skip(1) {
        let power = bin.re * bin.re + bin.im * bin.im;
        total_energy += power;

        let freq = k as f32 * bin_hz;
        let in_fundamental = (freq >= f0_lo && freq <= f0_hi) || k == nearest_f0_bin;
        let in_first_harmonic = (freq >= f1_lo && freq <= f1_hi) || k == nearest_f1_bin;

        if in_fundamental || in_first_harmonic {
            target_energy += power;
        }
    }

    if total_energy <= 1e-12 {
        0.0
    } else {
        (target_energy / total_energy).clamp(0.0, 1.0)
    }
}

fn estimate_first_envelope_peak_ms(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.is_empty() || sample_rate == 0 {
        return 0.0;
    }

    let window = ((sample_rate as f32 * 0.005).round() as usize).max(1);
    let hop = (window / 2).max(1);

    let mut envelope = Vec::new();
    let mut start = 0;
    while start < samples.len() {
        let end = (start + window).min(samples.len());
        envelope.push((start, compute_rms(&samples[start..end])));
        if end == samples.len() {
            break;
        }
        start += hop;
    }

    if envelope.is_empty() {
        return 0.0;
    }

    let peak_env = envelope.iter().fold(0.0_f32, |acc, &(_, val)| acc.max(val));
    if peak_env <= 1e-6 {
        return 0.0;
    }

    let threshold = peak_env * 0.30;
    let first_peak_sample = envelope
        .iter()
        .enumerate()
        .find_map(|(i, &(sample_idx, val))| {
            if val < threshold {
                return None;
            }
            let prev = if i > 0 { envelope[i - 1].1 } else { 0.0 };
            let next = if i + 1 < envelope.len() {
                envelope[i + 1].1
            } else {
                0.0
            };
            if val >= prev && val >= next {
                Some(sample_idx)
            } else {
                None
            }
        })
        .unwrap_or_else(|| {
            envelope
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|&(idx, _)| idx)
                .unwrap_or(0)
        });

    (first_peak_sample as f32 / sample_rate as f32) * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BASIC_PITCH_SAMPLE_RATE;

    fn synthetic_a4_then_silence(sample_rate: u32) -> AudioBuffer {
        let total_samples = sample_rate as usize; // 1.0s
        let half_samples = total_samples / 2; // 0.5s
        let mut samples = vec![0.0_f32; total_samples];

        for (i, sample) in samples[..half_samples].iter_mut().enumerate() {
            let t = i as f32 / sample_rate as f32;
            *sample = 0.6 * (std::f32::consts::TAU * 440.0 * t).sin();
        }

        AudioBuffer {
            samples,
            sample_rate,
        }
    }

    #[test]
    fn flags_spurious_note_in_silence_and_keeps_notes_unchanged() {
        let audio = synthetic_a4_then_silence(BASIC_PITCH_SAMPLE_RATE);
        let config = TrackConfig::preset_for(InstrumentType::Synth);

        let notes = vec![
            NoteEvent {
                pitch_midi: 69, // A4 (440 Hz), matches 0.0..0.5s
                start_sec: 0.0,
                end_sec: 0.5,
                velocity: 100,
                confidence: 0.92,
            },
            NoteEvent {
                pitch_midi: 70, // A#4, spurious note inside silence 0.6..0.9s
                start_sec: 0.6,
                end_sec: 0.9,
                velocity: 90,
                confidence: 0.55,
            },
        ];
        let notes_snapshot = notes.clone();

        let validator = AdditiveDiagnosticValidator;
        let report = validator
            .validate(&audio, &notes, &config)
            .expect("validation should succeed");

        assert!(report.read_only);
        assert_eq!(report.total_notes, 2);
        assert_eq!(report.flagged_notes, 1);
        assert_eq!(notes, notes_snapshot);
        assert!((0.0..=1.0).contains(&report.overall_alignment_score));

        // MIDI 69 must not be flagged.
        assert!(report.issues.iter().all(|issue| issue.pitch_midi != 69));

        // MIDI 70 must be flagged as PossibleSpurious or LowEnergyMatch.
        let spurious = report
            .issues
            .iter()
            .find(|issue| issue.pitch_midi == 70)
            .expect("spurious MIDI 70 note should be flagged");
        assert!(matches!(
            spurious.reason,
            IssueReason::PossibleSpurious | IssueReason::LowEnergyMatch
        ));
    }

    #[test]
    fn serializes_validation_report_to_json() {
        let audio = synthetic_a4_then_silence(BASIC_PITCH_SAMPLE_RATE);
        let config = TrackConfig::preset_for(InstrumentType::Guitar);
        let notes = vec![
            NoteEvent {
                pitch_midi: 69,
                start_sec: 0.0,
                end_sec: 0.5,
                velocity: 100,
                confidence: 0.9,
            },
            NoteEvent {
                pitch_midi: 70,
                start_sec: 0.6,
                end_sec: 0.9,
                velocity: 80,
                confidence: 0.4,
            },
        ];

        let validator = AdditiveDiagnosticValidator;
        let report = validator
            .validate(&audio, &notes, &config)
            .expect("validation should succeed");

        let json = serde_json::to_string_pretty(&report).expect("report should serialize to JSON");
        let parsed: ValidationReport =
            serde_json::from_str(&json).expect("report JSON should deserialize cleanly");
        assert_eq!(parsed, report);
        assert!(json.contains("\"read_only\""));
        assert!(json.contains("\"overall_alignment_score\""));
        assert!(json.contains("\"possible_spurious\""));
    }

    #[test]
    fn resynthesize_notes_is_deterministic_and_bounded() {
        let notes = vec![
            NoteEvent {
                pitch_midi: 69,
                start_sec: 0.0,
                end_sec: 0.5,
                velocity: 127,
                confidence: 1.0,
            },
            NoteEvent {
                pitch_midi: 73,
                start_sec: 0.0,
                end_sec: 0.5,
                velocity: 127,
                confidence: 1.0,
            },
            NoteEvent {
                pitch_midi: 76,
                start_sec: 0.0,
                end_sec: 0.5,
                velocity: 127,
                confidence: 1.0,
            },
        ];

        let a = resynthesize_notes(
            &notes,
            BASIC_PITCH_SAMPLE_RATE,
            22_050,
            InstrumentType::Synth,
        );
        let b = resynthesize_notes(
            &notes,
            BASIC_PITCH_SAMPLE_RATE,
            22_050,
            InstrumentType::Synth,
        );
        assert_eq!(a, b);
        assert_eq!(a.len(), 22_050);
        assert!(a.iter().all(|s| s.abs() <= 0.9501));
    }
}
