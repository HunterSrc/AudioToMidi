use std::fs;

use anyhow::{bail, Result};
use clap::Parser;

use audio_to_midi::cli::{Cli, Commands};
use audio_to_midi::config::TrackConfig;
use audio_to_midi::ingest::DefaultAudioIngestor;
use audio_to_midi::midi::StandardMidiWriter;
use audio_to_midi::onnx::{MockPitchModel, OnnxBasicPitch};
use audio_to_midi::postproc::DefaultPostProcessor;
use audio_to_midi::validator::AdditiveDiagnosticValidator;
use audio_to_midi::Pipeline;

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::InitConfig { instrument, output } => {
            let cfg = TrackConfig::preset_for(instrument.into());
            let toml = cfg.to_toml_string()?;
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&output, toml)?;
            println!("Generated config template at {}", output.display());
        }
        Commands::Transcribe {
            input,
            config,
            model,
            output,
            report,
            mock,
        } => {
            let cfg = TrackConfig::from_toml_file(&config)?;

            let result = if mock {
                let pipeline = Pipeline::new(
                    DefaultAudioIngestor,
                    MockPitchModel::default(),
                    DefaultPostProcessor,
                    StandardMidiWriter,
                    AdditiveDiagnosticValidator,
                );
                pipeline.run(&input, &cfg, &output, report.as_deref())?
            } else {
                let Some(model_path) = model else {
                    bail!("--model <basic_pitch.onnx> is required unless --mock is specified");
                };
                let onnx_model = OnnxBasicPitch::from_file(model_path)?;
                let pipeline = Pipeline::new(
                    DefaultAudioIngestor,
                    onnx_model,
                    DefaultPostProcessor,
                    StandardMidiWriter,
                    AdditiveDiagnosticValidator,
                );
                pipeline.run(&input, &cfg, &output, report.as_deref())?
            };

            println!(
                "Transcribed {} notes -> {} (alignment score: {:.2}, flagged: {})",
                result.notes.len(),
                output.display(),
                result.report.overall_alignment_score,
                result.report.flagged_notes
            );
            if let Some(report_path) = report {
                println!("Diagnostic report saved -> {}", report_path.display());
            }
        }
        Commands::Serve {
            host,
            port,
            model,
            output_dir,
        } => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(audio_to_midi::web::serve(&host, port, model, output_dir))?;
        }
    }

    Ok(())
}
