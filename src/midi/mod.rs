use std::fs;
use std::path::Path;

use midly::num::{u24, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

use crate::config::{InstrumentType, TrackConfig};
use crate::error::{AudioToMidiError, Result};
use crate::types::NoteEvent;

/// Pulses per quarter note (ticks per beat) for exported SMF files.
pub const DEFAULT_PPQN: u16 = 480;

/// Trait for exporting discrete note events to Standard MIDI File (`.mid`).
pub trait MidiWriter {
    fn write_midi(&self, notes: &[NoteEvent], config: &TrackConfig, path: &Path) -> Result<()>;
    fn encode_midi(&self, notes: &[NoteEvent], config: &TrackConfig) -> Result<Vec<u8>>;
}

/// Standard MIDI File writer powered by `midly`.
#[derive(Debug, Default)]
pub struct StandardMidiWriter;

/// Internal absolute-tick note event before delta-time encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AbsNoteEvent {
    tick: u64,
    is_note_on: bool,
    pitch: u8,
    velocity: u8,
}

fn instrument_metadata(instrument: InstrumentType) -> (&'static [u8], u8, u8) {
    // Returns (track_name, midi_channel_0_indexed, gm_program_0_indexed).
    match instrument {
        InstrumentType::Drums => (b"Drums", 9, 0),
        InstrumentType::Bass => (b"Bass", 0, 33),
        InstrumentType::Guitar => (b"Guitar", 0, 25),
        InstrumentType::MixedGuitar => (b"Mixed Guitar", 0, 29),
        InstrumentType::Synth => (b"Synth", 0, 81),
        InstrumentType::Vocals => (b"Vocals", 0, 52),
    }
}

fn bpm_to_us_per_quarter(bpm: f64) -> Result<u32> {
    if !bpm.is_finite() || bpm <= 0.0 {
        return Err(AudioToMidiError::Midi(format!(
            "Invalid BPM for MIDI export: {bpm}"
        )));
    }
    let us = (60_000_000.0 / bpm).round();
    if !us.is_finite() || us < 1.0 || us > 0xFF_FFFF as f64 {
        return Err(AudioToMidiError::Midi(format!(
            "BPM {bpm} produces out-of-range MIDI tempo ({us} us/quarter)"
        )));
    }
    Ok(us as u32)
}

fn sec_to_tick(sec: f64, ticks_per_sec: f64) -> u64 {
    if !sec.is_finite() || sec <= 0.0 {
        return 0;
    }
    (sec * ticks_per_sec).round().max(0.0) as u64
}

fn delta_to_u28(delta: u64) -> Result<u28> {
    let clamped = u32::try_from(delta).map_err(|_| {
        AudioToMidiError::Midi(format!("MIDI delta time exceeds 28-bit range: {delta}"))
    })?;
    if clamped > u28::max_value().as_int() {
        return Err(AudioToMidiError::Midi(format!(
            "MIDI delta time exceeds 28-bit range: {delta}"
        )));
    }
    Ok(u28::from(clamped))
}

impl MidiWriter for StandardMidiWriter {
    fn write_midi(&self, notes: &[NoteEvent], config: &TrackConfig, path: &Path) -> Result<()> {
        let bytes = self.encode_midi(notes, config)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, bytes)?;
        Ok(())
    }

    fn encode_midi(&self, notes: &[NoteEvent], config: &TrackConfig) -> Result<Vec<u8>> {
        let bpm = config.bpm.effective_bpm();
        let us_per_quarter = bpm_to_us_per_quarter(bpm)?;
        let ticks_per_sec = bpm * (DEFAULT_PPQN as f64) / 60.0;
        let (track_name, channel_idx, program_idx) = instrument_metadata(config.instrument);
        let channel = u4::from(channel_idx);
        let program = u7::from(program_idx);

        let mut track: Vec<TrackEvent<'_>> = Vec::with_capacity(notes.len() * 2 + 4);

        // Track name, tempo, and GM program change at tick 0.
        track.push(TrackEvent {
            delta: 0.into(),
            kind: TrackEventKind::Meta(MetaMessage::TrackName(track_name)),
        });
        track.push(TrackEvent {
            delta: 0.into(),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::from(us_per_quarter))),
        });
        track.push(TrackEvent {
            delta: 0.into(),
            kind: TrackEventKind::Midi {
                channel,
                message: MidiMessage::ProgramChange { program },
            },
        });

        // Build absolute NoteOn / NoteOff events.
        let mut abs_events: Vec<AbsNoteEvent> = Vec::with_capacity(notes.len() * 2);
        for note in notes {
            let start_tick = sec_to_tick(note.start_sec, ticks_per_sec);
            let mut end_tick = sec_to_tick(note.end_sec, ticks_per_sec);
            if end_tick <= start_tick {
                end_tick = start_tick + 1;
            }
            let pitch = note.pitch_midi.min(127);
            // Avoid MIDI velocity 0 on NoteOn (interpreted as NoteOff by many players).
            let vel = note.velocity.clamp(1, 127);

            abs_events.push(AbsNoteEvent {
                tick: start_tick,
                is_note_on: true,
                pitch,
                velocity: vel,
            });
            abs_events.push(AbsNoteEvent {
                tick: end_tick,
                is_note_on: false,
                pitch,
                velocity: 0,
            });
        }

        // Order by tick; at equal tick emit NoteOff (false) before NoteOn (true)
        // so repeated or back-to-back notes are not prematurely cut off.
        abs_events.sort_by_key(|e| (e.tick, e.is_note_on, e.pitch));

        let mut prev_tick: u64 = 0;
        for ev in abs_events {
            let delta = ev.tick.saturating_sub(prev_tick);
            prev_tick = ev.tick;
            let key = u7::from(ev.pitch);
            let vel = u7::from(ev.velocity);
            let message = if ev.is_note_on {
                MidiMessage::NoteOn { key, vel }
            } else {
                MidiMessage::NoteOff { key, vel }
            };
            track.push(TrackEvent {
                delta: delta_to_u28(delta)?,
                kind: TrackEventKind::Midi { channel, message },
            });
        }

        track.push(TrackEvent {
            delta: 0.into(),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });

        let smf = Smf {
            header: Header {
                format: Format::SingleTrack,
                timing: Timing::Metrical(DEFAULT_PPQN.into()),
            },
            tracks: vec![track],
        };

        let mut buf = Vec::new();
        smf.write(&mut buf)
            .map_err(|e| AudioToMidiError::Midi(format!("Failed to encode SMF: {e}")))?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BpmConfig, QuantizeGrid};
    use tempfile::NamedTempFile;

    fn note(pitch_midi: u8, start_sec: f64, end_sec: f64, velocity: u8) -> NoteEvent {
        NoteEvent {
            pitch_midi,
            start_sec,
            end_sec,
            velocity,
            confidence: 0.9,
        }
    }

    #[test]
    fn round_trip_polyphonic_chord_mixed_guitar() {
        let mut config = TrackConfig::preset_for(InstrumentType::MixedGuitar);
        config.bpm = BpmConfig {
            bpm: Some(120.0),
            quantize_grid: QuantizeGrid::Off,
        };

        // E2 + B2 + E3 power chord.
        let notes = vec![
            note(40, 0.0, 0.5, 100),
            note(47, 0.0, 0.5, 95),
            note(52, 0.0, 0.5, 90),
        ];

        let writer = StandardMidiWriter;
        let bytes = writer.encode_midi(&notes, &config).expect("encode_midi ok");
        let parsed = Smf::parse(&bytes).expect("valid SMF");

        assert_eq!(parsed.header.format, Format::SingleTrack);
        assert_eq!(parsed.header.timing, Timing::Metrical(DEFAULT_PPQN.into()));
        assert_eq!(parsed.tracks.len(), 1);

        let track = &parsed.tracks[0];
        let mut tempo_us = None;
        let mut track_name = None;
        let mut program_change = None;
        let mut note_ons = Vec::new();
        let mut note_offs = Vec::new();
        let mut saw_eot = false;

        let mut abs_tick: u64 = 0;
        for ev in track {
            abs_tick += ev.delta.as_int() as u64;
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(t)) => {
                    tempo_us = Some(t.as_int());
                }
                TrackEventKind::Meta(MetaMessage::TrackName(name)) => {
                    track_name = Some(name);
                }
                TrackEventKind::Meta(MetaMessage::EndOfTrack) => {
                    saw_eot = true;
                }
                TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::ProgramChange { program },
                } => {
                    program_change = Some((channel.as_int(), program.as_int()));
                }
                TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOn { key, vel },
                } => {
                    assert_eq!(channel.as_int(), 0);
                    assert!(vel.as_int() > 0);
                    note_ons.push((abs_tick, key.as_int()));
                }
                TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOff { key, .. },
                } => {
                    assert_eq!(channel.as_int(), 0);
                    note_offs.push((abs_tick, key.as_int()));
                }
                _ => {}
            }
        }

        assert_eq!(tempo_us, Some(500_000)); // 60_000_000 / 120
        assert_eq!(track_name, Some(b"Mixed Guitar".as_slice()));
        assert_eq!(program_change, Some((0, 29)));
        assert!(saw_eot);

        assert_eq!(note_ons.len(), 3);
        assert_eq!(note_offs.len(), 3);
        assert_eq!(note_ons, vec![(0, 40), (0, 47), (0, 52)]);
        // At 120 BPM and 480 PPQN, 0.5 s = 1 beat = 480 ticks.
        assert_eq!(note_offs, vec![(480, 40), (480, 47), (480, 52)]);
    }

    #[test]
    fn drums_use_channel_9() {
        let config = TrackConfig::preset_for(InstrumentType::Drums);
        let notes = vec![
            note(36, 0.0, 0.1, 110),   // Kick
            note(38, 0.25, 0.35, 105), // Snare
        ];

        let writer = StandardMidiWriter;
        let bytes = writer.encode_midi(&notes, &config).expect("encode_midi ok");
        let parsed = Smf::parse(&bytes).expect("valid SMF");

        let mut note_on_count = 0;
        let mut note_off_count = 0;
        for ev in &parsed.tracks[0] {
            if let TrackEventKind::Midi { channel, message } = ev.kind {
                assert_eq!(
                    channel.as_int(),
                    9,
                    "Drums must use MIDI channel 9 (GM Ch 10)"
                );
                match message {
                    MidiMessage::NoteOn { .. } => note_on_count += 1,
                    MidiMessage::NoteOff { .. } => note_off_count += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(note_on_count, 2);
        assert_eq!(note_off_count, 2);
    }

    #[test]
    fn note_off_precedes_note_on_at_same_tick() {
        let mut config = TrackConfig::preset_for(InstrumentType::Guitar);
        config.bpm = BpmConfig {
            bpm: Some(120.0),
            quantize_grid: QuantizeGrid::Off,
        };
        let notes = vec![note(64, 0.0, 0.5, 90), note(64, 0.5, 1.0, 95)];

        let writer = StandardMidiWriter;
        let bytes = writer.encode_midi(&notes, &config).expect("encode_midi ok");
        let parsed = Smf::parse(&bytes).expect("valid SMF");

        let mut events = Vec::new();
        let mut abs_tick: u64 = 0;
        for ev in &parsed.tracks[0] {
            abs_tick += ev.delta.as_int() as u64;
            if let TrackEventKind::Midi { message, .. } = ev.kind {
                match message {
                    MidiMessage::NoteOn { key, .. } => events.push((abs_tick, "on", key.as_int())),
                    MidiMessage::NoteOff { key, .. } => {
                        events.push((abs_tick, "off", key.as_int()))
                    }
                    _ => {}
                }
            }
        }

        assert_eq!(
            events,
            vec![
                (0, "on", 64),
                (480, "off", 64),
                (480, "on", 64),
                (960, "off", 64),
            ]
        );
    }

    #[test]
    fn write_midi_creates_valid_file() {
        let config = TrackConfig::preset_for(InstrumentType::Bass);
        let notes = vec![note(28, 0.0, 0.5, 100)];
        let tmp = NamedTempFile::new().expect("create tempfile");

        let writer = StandardMidiWriter;
        writer
            .write_midi(&notes, &config, tmp.path())
            .expect("write_midi ok");

        let data = fs::read(tmp.path()).expect("read written midi");
        let parsed = Smf::parse(&data).expect("parse written midi");
        assert_eq!(parsed.header.format, Format::SingleTrack);
        assert_eq!(parsed.header.timing, Timing::Metrical(DEFAULT_PPQN.into()));
    }
}
