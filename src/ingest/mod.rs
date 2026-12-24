use std::fs::File;
use std::io::ErrorKind;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::config::{InstrumentType, TrackConfig};
use crate::error::{AudioToMidiError, Result};
use crate::types::{AudioBuffer, BASIC_PITCH_SAMPLE_RATE};

/// Minimum peak magnitude below which a buffer is treated as silence and left unscaled.
const SILENCE_PEAK_EPSILON: f32 = 1e-6;

/// High-pass cutoff (Hz) used to remove low-frequency rumble on guitar/vocals tracks.
const RUMBLE_HIGHPASS_HZ: f32 = 70.0;

/// Low-pass cutoff (Hz) used to gently suppress high-frequency hiss/fret noise on bass tracks.
const BASS_LOWPASS_HZ: f32 = 1_200.0;

// TODO(onnx-input): This ingest pipeline outputs mono PCM f32 audio in [-1.0, 1.0] resampled to
// `BASIC_PITCH_SAMPLE_RATE` (22,050 Hz), assuming the Basic Pitch ONNX model embeds its own CQT /
// front-end feature extractor (matching the standard Spotify Basic Pitch TF/ONNX export signature
// `[batch, n_samples, 1]`). If a target ONNX export expects an external CQT spectrogram tensor
// instead of raw waveform samples, add a dedicated CQT extraction stage before inference.

/// Trait for loading, normalizing, resampling (to 22050 Hz), and instrument-conditioning audio.
pub trait AudioIngestor {
    fn load_and_prepare(&self, path: &Path, config: &TrackConfig) -> Result<AudioBuffer>;
}

/// Default offline audio ingestor using `symphonia` (supports WAV, FLAC, MP3, OGG).
#[derive(Debug, Default)]
pub struct DefaultAudioIngestor;

impl AudioIngestor for DefaultAudioIngestor {
    fn load_and_prepare(&self, path: &Path, config: &TrackConfig) -> Result<AudioBuffer> {
        let (mut samples, sample_rate) = decode_to_mono(path)?;
        if samples.is_empty() {
            return Err(AudioToMidiError::AudioDecode(format!(
                "No decodable audio samples found in '{}'",
                path.display()
            )));
        }

        normalize_peak(&mut samples);

        let mut resampled = resample_linear(&samples, sample_rate, BASIC_PITCH_SAMPLE_RATE);
        apply_instrument_conditioning(&mut resampled, BASIC_PITCH_SAMPLE_RATE, config.instrument);

        Ok(AudioBuffer {
            samples: resampled,
            sample_rate: BASIC_PITCH_SAMPLE_RATE,
        })
    }
}

/// Decodes a multi-format audio file (WAV, FLAC, MP3, OGG) via `symphonia` and downmixes to mono
/// `f32` samples clamped to `[-1.0, 1.0]`.
fn decode_to_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path).map_err(|e| {
        AudioToMidiError::AudioDecode(format!("Failed to open '{}': {e}", path.display()))
    })?;

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| {
            AudioToMidiError::AudioDecode(format!(
                "Unsupported or unreadable audio container '{}': {e}",
                path.display()
            ))
        })?;

    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| {
            AudioToMidiError::AudioDecode(format!(
                "No supported audio track found in '{}'",
                path.display()
            ))
        })?;

    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| {
            AudioToMidiError::AudioDecode(format!(
                "Failed to initialize decoder for '{}': {e}",
                path.display()
            ))
        })?;

    let mut mono_samples = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => {
                return Err(AudioToMidiError::AudioDecode(format!(
                    "Error reading packet from '{}': {err}",
                    path.display()
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(err) => {
                return Err(AudioToMidiError::AudioDecode(format!(
                    "Error decoding packet from '{}': {err}",
                    path.display()
                )));
            }
        };

        let spec = *decoded.spec();
        if sample_rate.is_none() {
            sample_rate = Some(spec.rate);
        }

        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();

        let buf = sample_buf
            .get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if buf.capacity() < frames * channels {
            *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }

        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();
        downmix_interleaved_to_mono(
            &interleaved[..frames * channels],
            channels,
            &mut mono_samples,
        );
    }

    let rate = sample_rate.ok_or_else(|| {
        AudioToMidiError::AudioDecode(format!(
            "Could not determine sample rate for '{}'",
            path.display()
        ))
    })?;

    Ok((mono_samples, rate))
}

/// Averages interleaved multi-channel PCM frames into mono samples in `[-1.0, 1.0]`,
/// sanitizing any non-finite (`NaN`/`Inf`) values to `0.0`.
fn downmix_interleaved_to_mono(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    let ch = channels.max(1);
    let inv_ch = 1.0 / ch as f32;
    out.reserve(interleaved.len() / ch);

    for frame in interleaved.chunks_exact(ch) {
        let sum: f32 = frame
            .iter()
            .copied()
            .map(|s| if s.is_finite() { s } else { 0.0 })
            .sum();
        out.push((sum * inv_ch).clamp(-1.0, 1.0));
    }
}

/// Peak-normalizes `samples` to `[-1.0, 1.0]`.
///
/// Non-finite samples are replaced with `0.0`. Silent buffers (peak <= `SILENCE_PEAK_EPSILON`)
/// are left zeroed/unscaled to avoid amplifying noise or dividing by zero.
fn normalize_peak(samples: &mut [f32]) {
    let mut peak = 0.0f32;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
            continue;
        }
        let abs = s.abs();
        if abs > peak {
            peak = abs;
        }
    }

    if peak <= SILENCE_PEAK_EPSILON {
        return;
    }

    let gain = 1.0 / peak;
    for s in samples.iter_mut() {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}

/// Deterministic linear resampler converting `samples` from `src_rate` to `dst_rate`.
fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }

    let out_len = ((samples.len() as f64) * (dst_rate as f64) / (src_rate as f64))
        .round()
        .max(1.0) as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let last_idx = samples.len() - 1;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx0 = (src_pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (src_pos - idx0 as f64) as f32;
        let s0 = samples[idx0];
        let s1 = samples[idx1];
        out.push((s0 + (s1 - s0) * frac).clamp(-1.0, 1.0));
    }

    out
}

/// Applies lightweight, instrument-aware conditioning prior to inference.
fn apply_instrument_conditioning(
    samples: &mut [f32],
    sample_rate: u32,
    instrument: InstrumentType,
) {
    if samples.is_empty() || sample_rate == 0 {
        return;
    }

    match instrument {
        InstrumentType::Guitar | InstrumentType::MixedGuitar | InstrumentType::Vocals => {
            apply_highpass_1st_order(samples, sample_rate, RUMBLE_HIGHPASS_HZ);
        }
        InstrumentType::Bass => {
            apply_lowpass_1st_order(samples, sample_rate, BASS_LOWPASS_HZ);
        }
        InstrumentType::Drums | InstrumentType::Synth => {}
    }
}

/// First-order RC high-pass IIR filter: `y[n] = alpha * (y[n-1] + x[n] - x[n-1])`.
fn apply_highpass_1st_order(samples: &mut [f32], sample_rate: u32, cutoff_hz: f32) {
    let dt = 1.0 / sample_rate as f32;
    let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
    let alpha = rc / (rc + dt);

    let mut prev_x = 0.0f32;
    let mut prev_y = 0.0f32;
    for s in samples.iter_mut() {
        let x = if s.is_finite() { *s } else { 0.0 };
        let y = alpha * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        *s = y.clamp(-1.0, 1.0);
    }
}

/// First-order RC low-pass IIR filter: `y[n] = y[n-1] + alpha * (x[n] - y[n-1])`.
fn apply_lowpass_1st_order(samples: &mut [f32], sample_rate: u32, cutoff_hz: f32) {
    let dt = 1.0 / sample_rate as f32;
    let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
    let alpha = dt / (rc + dt);

    let mut prev_y = 0.0f32;
    for s in samples.iter_mut() {
        let x = if s.is_finite() { *s } else { 0.0 };
        let y = prev_y + alpha * (x - prev_y);
        prev_y = y;
        *s = y.clamp(-1.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use tempfile::NamedTempFile;

    fn write_wav_f32(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(path, spec).expect("create temp wav");
        for &s in samples {
            writer.write_sample(s).expect("write wav sample");
        }
        writer.finalize().expect("finalize wav");
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
        (sum_sq / samples.len() as f32).sqrt()
    }

    fn sine_wave(freq_hz: f32, sample_rate: u32, duration_sec: f32, amp: f32) -> Vec<f32> {
        let n = (sample_rate as f32 * duration_sec).round() as usize;
        (0..n)
            .map(|i| amp * (2.0 * PI * freq_hz * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    #[test]
    fn downmixes_stereo_to_mono_and_normalizes_via_ingestor() {
        let tmp = NamedTempFile::with_suffix(".wav").expect("tempfile");
        // Left channel: +0.4, Right channel: -0.2 -> mono average +0.1; normalized -> +1.0
        // Second frame: Left -0.2, Right -0.2 -> mono average -0.2; wait so peak is 0.2 ->
        // frame 0 = +0.5, frame 1 = -1.0
        let interleaved = vec![0.4f32, -0.2, -0.2, -0.2, 0.0, 0.0];
        write_wav_f32(tmp.path(), BASIC_PITCH_SAMPLE_RATE, 2, &interleaved);

        let ingestor = DefaultAudioIngestor;
        let cfg = TrackConfig::preset_for(InstrumentType::Synth);
        let buf = ingestor
            .load_and_prepare(tmp.path(), &cfg)
            .expect("ingest stereo wav");

        assert_eq!(buf.sample_rate, BASIC_PITCH_SAMPLE_RATE);
        assert_eq!(buf.samples.len(), 3);
        assert!((buf.samples[0] - 0.5).abs() < 1e-4);
        assert!((buf.samples[1] + 1.0).abs() < 1e-4);
        assert!(buf.samples[2].abs() < 1e-4);
    }

    #[test]
    fn normalize_peak_safeguards_silence_and_nan() {
        let mut silent = vec![
            0.0f32,
            1e-8,
            -1e-8,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        normalize_peak(&mut silent);
        assert!(silent.iter().all(|s| s.is_finite()));
        assert!(silent.iter().all(|s| s.abs() < 1e-6));

        let mut mixed = vec![0.25f32, -0.5, f32::NAN, 0.1];
        normalize_peak(&mut mixed);
        assert!(mixed.iter().all(|s| s.is_finite()));
        assert!((mixed[0] - 0.5).abs() < 1e-6);
        assert!((mixed[1] + 1.0).abs() < 1e-6);
        assert_eq!(mixed[2], 0.0);
        assert!((mixed[3] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn resamples_44100_to_22050_deterministically() {
        let src_rate = 44_100u32;
        let duration = 0.5f32;
        let src = sine_wave(440.0, src_rate, duration, 0.5);
        assert_eq!(src.len(), 22_050);

        let tmp = NamedTempFile::with_suffix(".wav").expect("tempfile");
        write_wav_f32(tmp.path(), src_rate, 1, &src);

        let ingestor = DefaultAudioIngestor;
        let cfg = TrackConfig::preset_for(InstrumentType::Synth);
        let buf = ingestor
            .load_and_prepare(tmp.path(), &cfg)
            .expect("ingest 44.1kHz wav");

        assert_eq!(buf.sample_rate, BASIC_PITCH_SAMPLE_RATE);
        assert_eq!(buf.samples.len(), 11_025);
        assert!((buf.duration_sec() - 0.5).abs() < 1e-3);

        let peak = buf.samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!((peak - 1.0).abs() < 1e-3, "expected peak ~1.0, got {peak}");

        // Determinism check: running again produces bit-identical output.
        let buf2 = ingestor
            .load_and_prepare(tmp.path(), &cfg)
            .expect("re-ingest 44.1kHz wav");
        assert_eq!(buf.samples, buf2.samples);
    }

    #[test]
    fn conditioning_highpass_attenuates_rumble_for_guitar_and_vocals() {
        let sr = BASIC_PITCH_SAMPLE_RATE;
        for instrument in [
            InstrumentType::Guitar,
            InstrumentType::MixedGuitar,
            InstrumentType::Vocals,
        ] {
            let mut low = sine_wave(25.0, sr, 0.5, 0.8);
            let mut mid = sine_wave(440.0, sr, 0.5, 0.8);
            let low_rms_before = rms(&low);
            let mid_rms_before = rms(&mid);

            apply_instrument_conditioning(&mut low, sr, instrument);
            apply_instrument_conditioning(&mut mid, sr, instrument);

            let low_ratio = rms(&low) / low_rms_before;
            let mid_ratio = rms(&mid) / mid_rms_before;
            assert!(
                low_ratio < 0.5,
                "{instrument:?}: expected 25 Hz attenuation ratio < 0.5, got {low_ratio}"
            );
            assert!(
                mid_ratio > 0.95,
                "{instrument:?}: expected 440 Hz preservation ratio > 0.95, got {mid_ratio}"
            );
        }
    }

    #[test]
    fn conditioning_lowpass_attenuates_highs_for_bass() {
        let sr = BASIC_PITCH_SAMPLE_RATE;
        let mut bass_note = sine_wave(82.4, sr, 0.5, 0.8);
        let mut hiss = sine_wave(6_000.0, sr, 0.5, 0.8);
        let bass_before = rms(&bass_note);
        let hiss_before = rms(&hiss);

        apply_instrument_conditioning(&mut bass_note, sr, InstrumentType::Bass);
        apply_instrument_conditioning(&mut hiss, sr, InstrumentType::Bass);

        let bass_ratio = rms(&bass_note) / bass_before;
        let hiss_ratio = rms(&hiss) / hiss_before;
        assert!(
            bass_ratio > 0.95,
            "expected bass fundamental preservation ratio > 0.95, got {bass_ratio}"
        );
        assert!(
            hiss_ratio < 0.3,
            "expected 6 kHz attenuation ratio < 0.3, got {hiss_ratio}"
        );
    }

    #[test]
    fn returns_error_for_missing_file() {
        let ingestor = DefaultAudioIngestor;
        let cfg = TrackConfig::preset_for(InstrumentType::Guitar);
        let err = ingestor
            .load_and_prepare(Path::new("/nonexistent/path/audio.wav"), &cfg)
            .expect_err("missing file must error");
        assert!(matches!(err, AudioToMidiError::AudioDecode(_)));
    }
}
