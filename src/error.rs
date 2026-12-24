use thiserror::Error;

/// Unified error type for the `audio_to_midi` library.
#[derive(Debug, Error)]
pub enum AudioToMidiError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Audio decoding/ingest error: {0}")]
    AudioDecode(String),

    #[error("ONNX inference error: {0}")]
    Onnx(String),

    #[error("Post-processing error: {0}")]
    PostProc(String),

    #[error("MIDI export error: {0}")]
    Midi(String),

    #[error("Diagnostic validation error: {0}")]
    Validation(String),
}

pub type Result<T> = std::result::Result<T, AudioToMidiError>;
