use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use crate::config::InstrumentType;

#[derive(Debug, Parser)]
#[command(
    name = "audio_to_midi",
    version,
    about = "Local offline audio-to-MIDI transcription powered by Basic Pitch (ONNX) with non-destructive validation"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Transcribe an audio stem/track into a Standard MIDI File (.mid) and optional diagnostic report
    Transcribe {
        /// Path to the input audio file (WAV, FLAC, MP3, OGG)
        #[arg(short, long)]
        input: PathBuf,

        /// Path to the TOML track configuration file
        #[arg(short, long)]
        config: PathBuf,

        /// Path to the exported Basic Pitch ONNX model (optional if --mock is used)
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Path to the output Standard MIDI File (.mid)
        #[arg(short, long)]
        output: PathBuf,

        /// Optional path to write the non-destructive diagnostic report (report.json)
        #[arg(short, long)]
        report: Option<PathBuf>,

        /// Use the built-in deterministic MockPitchModel instead of an ONNX file (for offline testing)
        #[arg(long, default_value_t = false)]
        mock: bool,
    },

    /// Generate a starter TOML configuration file for a specific instrument
    InitConfig {
        /// Target instrument preset
        #[arg(short, long, value_enum)]
        instrument: InstrumentArg,

        /// Destination path for the generated TOML config file
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Start the local Web UI with streaming upload and real-time pipeline status (SSE)
    Serve {
        /// Bind host address (default: 127.0.0.1)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Listen port (default: 3000)
        #[arg(short, long, default_value_t = 3000)]
        port: u16,

        /// Path to the exported Basic Pitch ONNX model (optional if using mock mode in UI)
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Directory where generated MIDI and report files are saved (default: ~/Documents/OutputMidi)
        #[arg(short, long)]
        output_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum InstrumentArg {
    Drums,
    Bass,
    Guitar,
    Synth,
    Vocals,
    MixedGuitar,
}

impl From<InstrumentArg> for InstrumentType {
    fn from(value: InstrumentArg) -> Self {
        match value {
            InstrumentArg::Drums => InstrumentType::Drums,
            InstrumentArg::Bass => InstrumentType::Bass,
            InstrumentArg::Guitar => InstrumentType::Guitar,
            InstrumentArg::Synth => InstrumentType::Synth,
            InstrumentArg::Vocals => InstrumentType::Vocals,
            InstrumentArg::MixedGuitar => InstrumentType::MixedGuitar,
        }
    }
}
