use crate::config::{OutOfRangePolicy, ScaleConfig, ScalePolicy, TrackConfig};
use crate::error::{AudioToMidiError, Result};
use crate::types::{ModelOutput, NoteEvent, BASIC_PITCH_MIDI_OFFSET};

/// Trait for decoding frame-level model activations into cleaned, quantized MIDI note events.
pub trait PostProcessor {
    fn process(&self, output: &ModelOutput, config: &TrackConfig) -> Result<Vec<NoteEvent>>;
}

/// Default musical post-processor (hysteresis decoding, range, scale, ghost-note pruning, BPM quantization).
#[derive(Debug, Default)]
pub struct DefaultPostProcessor;

impl PostProcessor for DefaultPostProcessor {
    fn process(&self, output: &ModelOutput, config: &TrackConfig) -> Result<Vec<NoteEvent>> {
        config.validate()?;

        if !output.frame_rate_hz.is_finite() || output.frame_rate_hz <= 0.0 {
            return Err(AudioToMidiError::PostProc(format!(
                "Invalid frame_rate_hz: {}",
                output.frame_rate_hz
            )));
        }

        if output.notes.dim() != output.onsets.dim() {
            return Err(AudioToMidiError::PostProc(format!(
                "Shape mismatch between notes {:?} and onsets {:?}",
                output.notes.dim(),
                output.onsets.dim()
            )));
        }

        let (num_frames, num_pitches) = output.notes.dim();
        if num_frames == 0 || num_pitches == 0 {
            return Ok(Vec::new());
        }

        let mut notes = decode_frames(output, config);

        // Apply MIDI range policy (Discard or TransposeOctave).
        notes = apply_midi_range(notes, config);

        // Apply scale filter or penalty if configured.
        if let Some(scale) = &config.scale {
            notes = apply_scale(notes, scale, config.postproc.min_confidence)?;
        } else {
            notes.retain(|n| n.confidence >= config.postproc.min_confidence);
        }

        // Remove very short/weak micro-artifacts (e.g., distorted mixed_guitar bleed)
        // before quantization expands note durations to the grid.
        if config.postproc.remove_ghost_notes {
            notes = remove_ghost_notes(notes, config);
        }

        // Quantize note start/end times to the configured BPM grid.
        if let Some(step) = config
            .bpm
            .quantize_grid
            .step_seconds(config.bpm.effective_bpm())
        {
            quantize_notes(&mut notes, step, config.postproc.min_note_duration_sec);
        }

        notes.sort_by(|a, b| {
            a.start_sec
                .total_cmp(&b.start_sec)
                .then_with(|| a.pitch_midi.cmp(&b.pitch_midi))
        });

        Ok(notes)
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveNote {
    start_frame: usize,
    note_sum: f32,
    frame_count: usize,
    peak_onset: f32,
}

impl ActiveNote {
    fn new(start_frame: usize, note_val: f32, onset_val: f32) -> Self {
        Self {
            start_frame,
            note_sum: note_val,
            frame_count: 1,
            peak_onset: onset_val,
        }
    }

    fn push(&mut self, note_val: f32, onset_val: f32) {
        self.note_sum += note_val;
        self.frame_count += 1;
        if onset_val > self.peak_onset {
            self.peak_onset = onset_val;
        }
    }

    fn finalize(self, pitch_midi: u8, end_frame: usize, frame_rate_hz: f64) -> NoteEvent {
        let start_sec = self.start_frame as f64 / frame_rate_hz;
        let end_sec = end_frame as f64 / frame_rate_hz;
        let mean_note = self.note_sum / self.frame_count.max(1) as f32;
        let confidence = (0.7 * mean_note + 0.3 * self.peak_onset).clamp(0.0, 1.0);
        let velocity = confidence_to_velocity(confidence);

        NoteEvent {
            pitch_midi,
            start_sec,
            end_sec,
            velocity,
            confidence,
        }
    }
}

fn confidence_to_velocity(confidence: f32) -> u8 {
    (confidence * 127.0).round().clamp(1.0, 127.0) as u8
}

fn decode_frames(output: &ModelOutput, config: &TrackConfig) -> Vec<NoteEvent> {
    let (num_frames, num_pitches) = output.notes.dim();
    let frame_rate_hz = output.frame_rate_hz as f64;
    let onset_threshold = config.postproc.onset_threshold;
    let frame_threshold = config.postproc.frame_threshold;
    let min_duration = config.postproc.min_note_duration_sec;

    let mut events = Vec::new();

    for pitch_idx in 0..num_pitches {
        let Some(pitch_midi) = BASIC_PITCH_MIDI_OFFSET.checked_add(pitch_idx as u8) else {
            continue;
        };
        if pitch_midi > 127 {
            continue;
        }

        let mut active: Option<ActiveNote> = None;
        let mut prev_onset = 0.0_f32;

        for frame_idx in 0..num_frames {
            let note_val = output.notes[[frame_idx, pitch_idx]];
            let onset_val = output.onsets[[frame_idx, pitch_idx]];
            let is_onset_edge = onset_val >= onset_threshold && prev_onset < onset_threshold;

            match active.as_mut() {
                None => {
                    if onset_val >= onset_threshold {
                        active = Some(ActiveNote::new(frame_idx, note_val, onset_val));
                    }
                }
                Some(current) => {
                    if is_onset_edge && frame_idx > current.start_frame {
                        let finished = current.finalize(pitch_midi, frame_idx, frame_rate_hz);
                        if finished.duration_sec() >= min_duration {
                            events.push(finished);
                        }
                        active = Some(ActiveNote::new(frame_idx, note_val, onset_val));
                    } else if note_val >= frame_threshold {
                        current.push(note_val, onset_val);
                    } else if let Some(current) = active.take() {
                        let finished = current.finalize(pitch_midi, frame_idx, frame_rate_hz);
                        if finished.duration_sec() >= min_duration {
                            events.push(finished);
                        }
                    }
                }
            }

            prev_onset = onset_val;
        }

        // Flush any note still active at the last frame of the track.
        if let Some(current) = active.take() {
            let finished = current.finalize(pitch_midi, num_frames, frame_rate_hz);
            if finished.duration_sec() >= min_duration {
                events.push(finished);
            }
        }
    }

    events
}

fn apply_midi_range(notes: Vec<NoteEvent>, config: &TrackConfig) -> Vec<NoteEvent> {
    let min_note = config.midi_range.min_note;
    let max_note = config.midi_range.max_note;
    let policy = config.midi_range.out_of_range_policy;

    let mut out = Vec::with_capacity(notes.len());
    for mut note in notes {
        if note.pitch_midi >= min_note && note.pitch_midi <= max_note {
            out.push(note);
            continue;
        }

        match policy {
            OutOfRangePolicy::Discard => continue,
            OutOfRangePolicy::TransposeOctave => {
                if let Some(transposed) = transpose_into_range(note.pitch_midi, min_note, max_note)
                {
                    note.pitch_midi = transposed;
                    out.push(note);
                }
            }
        }
    }
    out
}

fn transpose_into_range(mut pitch: u8, min_note: u8, max_note: u8) -> Option<u8> {
    while pitch < min_note {
        pitch = pitch.checked_add(12)?;
    }
    while pitch > max_note {
        pitch = pitch.checked_sub(12)?;
    }
    if pitch >= min_note && pitch <= max_note {
        Some(pitch)
    } else {
        None
    }
}

fn apply_scale(
    notes: Vec<NoteEvent>,
    scale: &ScaleConfig,
    min_confidence: f32,
) -> Result<Vec<NoteEvent>> {
    let mut out = Vec::with_capacity(notes.len());
    for mut note in notes {
        let in_scale = scale.contains_midi(note.pitch_midi)?;
        if !in_scale {
            match scale.policy {
                ScalePolicy::Filter => continue,
                ScalePolicy::Penalize => {
                    note.confidence = (note.confidence - scale.penalty).max(0.0);
                    note.velocity = confidence_to_velocity(note.confidence);
                }
            }
        }

        if note.confidence >= min_confidence {
            out.push(note);
        }
    }
    Ok(out)
}

fn remove_ghost_notes(notes: Vec<NoteEvent>, config: &TrackConfig) -> Vec<NoteEvent> {
    let ghost_duration_sec = (config.postproc.min_note_duration_sec * 1.8).max(0.08);
    let ghost_confidence = (config.postproc.min_confidence + 0.20).min(0.60);

    notes
        .into_iter()
        .filter(|note| {
            !(note.duration_sec() < ghost_duration_sec && note.confidence < ghost_confidence)
        })
        .collect()
}

fn quantize_notes(notes: &mut [NoteEvent], step: f64, _min_note_duration_sec: f64) {
    // Keep at least 1 grid step so fine grids (1/32, 1/64) are not stretched upward.
    for note in notes {
        let snapped_start = ((note.start_sec / step).round() * step).max(0.0);
        let snapped_end = ((note.end_sec / step).round() * step).max(snapped_start + step);
        note.start_sec = snapped_start;
        note.end_sec = snapped_end;
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;
    use crate::config::{
        BpmConfig, InstrumentType, MidiRange, PostProcConfig, QuantizeGrid, ScaleMode,
    };
    use crate::types::BASIC_PITCH_NUM_NOTES;

    fn base_config() -> TrackConfig {
        TrackConfig {
            instrument: InstrumentType::Guitar,
            midi_range: MidiRange {
                min_note: 21,
                max_note: 108,
                out_of_range_policy: OutOfRangePolicy::Discard,
            },
            scale: None,
            bpm: BpmConfig {
                bpm: Some(120.0),
                quantize_grid: QuantizeGrid::Off,
            },
            postproc: PostProcConfig {
                onset_threshold: 0.50,
                frame_threshold: 0.30,
                min_note_duration_sec: 0.05,
                min_confidence: 0.35,
                remove_ghost_notes: false,
            },
            validator: Default::default(),
        }
    }

    fn make_output(num_frames: usize, frame_rate_hz: f32) -> ModelOutput {
        ModelOutput {
            notes: Array2::zeros((num_frames, BASIC_PITCH_NUM_NOTES)),
            onsets: Array2::zeros((num_frames, BASIC_PITCH_NUM_NOTES)),
            contours: None,
            frame_rate_hz,
        }
    }

    fn set_note(
        output: &mut ModelOutput,
        midi: u8,
        start_frame: usize,
        end_frame: usize,
        onset_val: f32,
        sustain_val: f32,
    ) {
        let bin = (midi - BASIC_PITCH_MIDI_OFFSET) as usize;
        output.onsets[[start_frame, bin]] = onset_val;
        for f in start_frame..end_frame {
            output.notes[[f, bin]] = sustain_val;
        }
    }

    #[test]
    fn decodes_onset_sustain_and_trailing_active_frame() {
        let processor = DefaultPostProcessor;
        let cfg = base_config();
        let mut out = make_output(10, 10.0); // 0.1s per frame

        // E4 (64): onset at frame 1, sustained through frame 4 (0.1s..0.4s)
        set_note(&mut out, 64, 1, 4, 0.85, 0.70);
        // A4 (69): onset at frame 7, sustained until the very last frame (0.7s..1.0s)
        set_note(&mut out, 69, 7, 10, 0.90, 0.80);

        let notes = processor.process(&out, &cfg).unwrap();
        assert_eq!(notes.len(), 2);

        assert_eq!(notes[0].pitch_midi, 64);
        assert!((notes[0].start_sec - 0.1).abs() < 1e-6);
        assert!((notes[0].end_sec - 0.4).abs() < 1e-6);
        assert!(notes[0].confidence >= 0.70);

        assert_eq!(notes[1].pitch_midi, 69);
        assert!((notes[1].start_sec - 0.7).abs() < 1e-6);
        assert!((notes[1].end_sec - 1.0).abs() < 1e-6);
    }

    #[test]
    fn applies_midi_range_discard_and_transpose() {
        let processor = DefaultPostProcessor;
        let mut out = make_output(6, 10.0);
        set_note(&mut out, 28, 0, 3, 0.8, 0.8); // E1 (below 40)
        set_note(&mut out, 64, 0, 3, 0.8, 0.8); // E4 (in 40..=76)
        set_note(&mut out, 88, 0, 3, 0.8, 0.8); // E6 (above 76)

        let mut discard_cfg = base_config();
        discard_cfg.midi_range = MidiRange {
            min_note: 40,
            max_note: 76,
            out_of_range_policy: OutOfRangePolicy::Discard,
        };
        let discarded = processor.process(&out, &discard_cfg).unwrap();
        assert_eq!(discarded.len(), 1);
        assert_eq!(discarded[0].pitch_midi, 64);

        let mut transpose_cfg = discard_cfg.clone();
        transpose_cfg.midi_range.out_of_range_policy = OutOfRangePolicy::TransposeOctave;
        let transposed = processor.process(&out, &transpose_cfg).unwrap();
        let pitches: Vec<u8> = transposed.iter().map(|n| n.pitch_midi).collect();
        // 28 + 12 = 40 (E2), 64 (E4), 88 - 12 = 76 (E5)
        assert_eq!(pitches, vec![40, 64, 76]);
    }

    #[test]
    fn applies_scale_filter_and_penalty_e_minor() {
        let processor = DefaultPostProcessor;
        let mut out = make_output(6, 10.0);
        // E4 (64) is in E minor; F4 (65) is outside E minor.
        set_note(&mut out, 64, 0, 3, 0.80, 0.80);
        set_note(&mut out, 65, 0, 3, 0.55, 0.55); // conf ~ 0.55; -0.30 = 0.25 < 0.35

        let mut filter_cfg = base_config();
        filter_cfg.scale = Some(ScaleConfig {
            root: "E".to_string(),
            mode: ScaleMode::Minor,
            policy: ScalePolicy::Filter,
            penalty: 0.30,
        });
        let filtered = processor.process(&out, &filter_cfg).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].pitch_midi, 64);

        // Penalize policy: F4 (0.55) drops below min_confidence (0.35) and is removed.
        let mut penalize_cfg = filter_cfg.clone();
        penalize_cfg.scale.as_mut().unwrap().policy = ScalePolicy::Penalize;
        let penalized = processor.process(&out, &penalize_cfg).unwrap();
        assert_eq!(penalized.len(), 1);
        assert_eq!(penalized[0].pitch_midi, 64);

        // Strong out-of-scale note survives penalty with reduced confidence.
        let mut strong_out = make_output(6, 10.0);
        set_note(&mut strong_out, 65, 0, 3, 0.90, 0.90);
        let penalized_strong = processor.process(&strong_out, &penalize_cfg).unwrap();
        assert_eq!(penalized_strong.len(), 1);
        assert!((penalized_strong[0].confidence - 0.60).abs() < 1e-5);
    }

    #[test]
    fn removes_ghost_notes_when_enabled() {
        let processor = DefaultPostProcessor;
        let mut out = make_output(40, 100.0); // 0.01s per frame
                                              // Ghost note: 0.06s duration (above min 0.05s), low confidence (~0.41, above min 0.35)
        set_note(&mut out, 64, 2, 8, 0.52, 0.36);
        // Real note: 0.25s duration, strong confidence (~0.83)
        set_note(&mut out, 67, 10, 35, 0.90, 0.80);

        let mut cfg_keep = base_config();
        cfg_keep.postproc.remove_ghost_notes = false;
        let kept = processor.process(&out, &cfg_keep).unwrap();
        assert_eq!(kept.len(), 2);

        let mut cfg_prune = base_config();
        cfg_prune.postproc.remove_ghost_notes = true;
        let pruned = processor.process(&out, &cfg_prune).unwrap();
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].pitch_midi, 67);
    }

    #[test]
    fn quantizes_to_bpm_sixteenth_grid_and_preserves_min_duration() {
        let processor = DefaultPostProcessor;
        let mut out = make_output(100, 100.0); // 0.01s per frame
                                               // Note from 0.11s to 0.17s -> snaps to 0.125s..0.250s (120 BPM 16th = 0.125s)
        set_note(&mut out, 64, 11, 17, 0.85, 0.80);
        // Note from 0.26s to 0.52s -> snaps to 0.250s..0.500s
        set_note(&mut out, 67, 26, 52, 0.85, 0.80);

        let mut cfg = base_config();
        cfg.bpm = BpmConfig {
            bpm: Some(120.0),
            quantize_grid: QuantizeGrid::Sixteenth,
        };

        let notes = processor.process(&out, &cfg).unwrap();
        assert_eq!(notes.len(), 2);

        assert!((notes[0].start_sec - 0.125).abs() < 1e-6);
        assert!((notes[0].end_sec - 0.250).abs() < 1e-6);
        assert!(notes[0].duration_sec() >= 0.125 - 1e-6);

        assert!((notes[1].start_sec - 0.250).abs() < 1e-6);
        assert!((notes[1].end_sec - 0.500).abs() < 1e-6);
    }

    #[test]
    fn quantizes_to_thirty_second_and_sixty_fourth_grids() {
        let bpm = 120.0;
        let step_32 = QuantizeGrid::ThirtySecond.step_seconds(bpm).unwrap();
        let step_64 = QuantizeGrid::SixtyFourth.step_seconds(bpm).unwrap();
        assert!((step_32 - 0.0625).abs() < 1e-9);
        assert!((step_64 - 0.03125).abs() < 1e-9);

        let mut notes = vec![NoteEvent {
            pitch_midi: 64,
            start_sec: 0.028,
            end_sec: 0.060,
            velocity: 100,
            confidence: 0.9,
        }];
        // Even if min_note_duration_sec is 0.06s, 1/64 grid must snap to 1/64 step (0.03125s)
        quantize_notes(&mut notes, step_64, 0.06);
        assert!((notes[0].start_sec - 0.03125).abs() < 1e-9);
        assert!((notes[0].end_sec - 0.0625).abs() < 1e-9);
    }

    #[test]
    fn sorts_notes_by_start_then_pitch() {
        let processor = DefaultPostProcessor;
        let mut out = make_output(10, 10.0);
        set_note(&mut out, 72, 2, 5, 0.8, 0.8);
        set_note(&mut out, 60, 2, 5, 0.8, 0.8);
        set_note(&mut out, 64, 0, 3, 0.8, 0.8);

        let notes = processor.process(&out, &base_config()).unwrap();
        let keys: Vec<(usize, u8)> = notes
            .iter()
            .map(|n| ((n.start_sec * 10.0).round() as usize, n.pitch_midi))
            .collect();
        assert_eq!(keys, vec![(0, 64), (2, 60), (2, 72)]);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let processor = DefaultPostProcessor;
        let cfg = base_config();

        let mut bad_rate = make_output(4, 0.0);
        assert!(processor.process(&bad_rate, &cfg).is_err());
        bad_rate.frame_rate_hz = -10.0;
        assert!(processor.process(&bad_rate, &cfg).is_err());

        let mismatch = ModelOutput {
            notes: Array2::zeros((4, BASIC_PITCH_NUM_NOTES)),
            onsets: Array2::zeros((3, BASIC_PITCH_NUM_NOTES)),
            contours: None,
            frame_rate_hz: 10.0,
        };
        assert!(processor.process(&mismatch, &cfg).is_err());
    }
}
