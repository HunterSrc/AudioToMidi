use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tokio::sync::{broadcast, RwLock};
use uuid::Uuid;

use crate::config::{
    InstrumentType, OutOfRangePolicy, QuantizeGrid, ScaleConfig, ScaleMode, ScalePolicy,
    TrackConfig,
};
use crate::error::{AudioToMidiError, Result};
use crate::ingest::DefaultAudioIngestor;
use crate::midi::StandardMidiWriter;
use crate::onnx::{MockPitchModel, OnnxBasicPitch};
use crate::postproc::DefaultPostProcessor;
use crate::types::ValidationReport;
use crate::validator::AdditiveDiagnosticValidator;
use crate::{Pipeline, PipelineEvent, PipelineStage};

const INDEX_HTML: &str = include_str!("index.html");
const MAX_UPLOAD_BYTES: usize = 200 * 1024 * 1024; // 200 MB

#[derive(Clone)]
pub struct AppState {
    default_model_path: Option<PathBuf>,
    jobs: Arc<RwLock<HashMap<String, JobRecord>>>,
    work_dir: PathBuf,
    output_dir: PathBuf,
}

struct JobRecord {
    events: Vec<PipelineEvent>,
    tx: broadcast::Sender<PipelineEvent>,
    filename: String,
    instrument: InstrumentType,
    midi_path: PathBuf,
    report_path: PathBuf,
    output_stem: String,
    report: Option<ValidationReport>,
    finished: bool,
    created_seq: u64,
}

#[derive(Debug, Serialize)]
struct OutputEntry {
    job_id: String,
    filename: String,
    instrument: InstrumentType,
    midi_path: String,
    report_path: String,
    finished: bool,
    total_notes: Option<usize>,
    flagged_notes: Option<usize>,
    overall_alignment_score: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RevealRequest {
    target: Option<String>,
}

#[derive(Debug, Serialize)]
struct StartJobResponse {
    job_id: String,
    filename: String,
    bytes_received: u64,
}

#[derive(Debug, Serialize)]
struct JobStatusResponse {
    job_id: String,
    finished: bool,
    events: Vec<PipelineEvent>,
    report: Option<ValidationReport>,
}

/// Resolves the default output directory (`~/Documents/OutputMidi`).
pub fn default_output_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
    #[cfg(not(target_os = "windows"))]
    let home = std::env::var_os("HOME").map(PathBuf::from);

    home.map(|h| h.join("Documents").join("OutputMidi"))
        .unwrap_or_else(|| std::env::temp_dir().join("OutputMidi"))
}

/// Starts the local Web UI server on `host:port`.
pub async fn serve(
    host: &str,
    port: u16,
    model_path: Option<PathBuf>,
    output_dir: Option<PathBuf>,
) -> Result<()> {
    let work_dir = std::env::temp_dir().join("audio_to_midi_web");
    let output_dir = output_dir.unwrap_or_else(default_output_dir);
    tokio::fs::create_dir_all(&work_dir).await?;
    tokio::fs::create_dir_all(&output_dir).await?;

    let state = AppState {
        default_model_path: model_path,
        jobs: Arc::new(RwLock::new(HashMap::new())),
        work_dir,
        output_dir: output_dir.clone(),
    };

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/api/transcribe", post(transcribe_upload_handler))
        .route("/api/outputs", get(list_outputs_handler))
        .route("/api/jobs/{id}/events", get(job_events_sse_handler))
        .route("/api/jobs/{id}/status", get(job_status_handler))
        .route("/api/jobs/{id}/midi", get(download_midi_handler))
        .route("/api/jobs/{id}/report", get(download_report_handler))
        .route("/api/jobs/{id}/reveal", post(reveal_output_handler))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state);

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("AudioToMidi Web UI ready at http://{addr}");
    println!("Output directory: {}", output_dir.display());
    axum::serve(listener, app)
        .await
        .map_err(|e| AudioToMidiError::Io(std::io::Error::other(e)))?;
    Ok(())
}

async fn index_handler() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn push_event(state: &AppState, job_id: &str, event: PipelineEvent, mark_finished: bool) {
    let mut jobs = state.jobs.write().await;
    if let Some(job) = jobs.get_mut(job_id) {
        job.events.push(event.clone());
        if mark_finished {
            job.finished = true;
        }
        let _ = job.tx.send(event);
    }
}

fn parse_instrument(s: &str) -> InstrumentType {
    match s.trim().to_lowercase().as_str() {
        "drums" => InstrumentType::Drums,
        "bass" => InstrumentType::Bass,
        "guitar" => InstrumentType::Guitar,
        "synth" => InstrumentType::Synth,
        "vocals" => InstrumentType::Vocals,
        _ => InstrumentType::MixedGuitar,
    }
}

fn parse_quantize(s: &str) -> QuantizeGrid {
    match s.trim().to_lowercase().as_str() {
        "off" => QuantizeGrid::Off,
        "quarter" => QuantizeGrid::Quarter,
        "eighth" => QuantizeGrid::Eighth,
        "thirty_second" => QuantizeGrid::ThirtySecond,
        "sixty_fourth" => QuantizeGrid::SixtyFourth,
        _ => QuantizeGrid::Sixteenth,
    }
}

fn parse_scale_mode(s: &str) -> Option<ScaleMode> {
    match s.trim().to_lowercase().as_str() {
        "major" => Some(ScaleMode::Major),
        "minor" => Some(ScaleMode::Minor),
        "pentatonic_minor" => Some(ScaleMode::PentatonicMinor),
        "dorian" => Some(ScaleMode::Dorian),
        "chromatic" => Some(ScaleMode::Chromatic),
        _ => None,
    }
}

fn parse_scale_policy(s: &str) -> ScalePolicy {
    match s.trim().to_lowercase().as_str() {
        "filter" => ScalePolicy::Filter,
        _ => ScalePolicy::Penalize,
    }
}

fn sanitize_stem(filename: &str) -> String {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("track");
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "track".to_string()
    } else {
        cleaned
    }
}

fn bad_request(msg: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({ "error": msg.into() })),
    )
        .into_response()
}

async fn transcribe_upload_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let job_id = Uuid::new_v4().to_string();
    let job_dir = state.work_dir.join(&job_id);
    if let Err(e) = tokio::fs::create_dir_all(&job_dir).await {
        return bad_request(format!("Failed to create job directory: {e}"));
    }

    let mut fields: HashMap<String, String> = HashMap::new();
    let mut input_path: Option<PathBuf> = None;
    let mut original_filename = String::from("track.wav");
    let mut bytes_received: u64 = 0;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "audio" {
            if let Some(fname) = field.file_name() {
                original_filename = fname.to_string();
            }
            let ext = Path::new(&original_filename)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("wav");
            let dest = job_dir.join(format!("input.{ext}"));
            let mut file = match File::create(&dest).await {
                Ok(f) => f,
                Err(e) => return bad_request(format!("Failed to create upload file: {e}")),
            };
            while let Ok(Some(chunk)) = field.chunk().await {
                bytes_received += chunk.len() as u64;
                if let Err(e) = file.write_all(&chunk).await {
                    return bad_request(format!("Failed while streaming upload: {e}"));
                }
            }
            if let Err(e) = file.flush().await {
                return bad_request(format!("Failed to flush upload file: {e}"));
            }
            input_path = Some(dest);
        } else if let Ok(val) = field.text().await {
            fields.insert(name, val);
        }
    }

    let Some(input_path) = input_path else {
        return bad_request("Missing 'audio' file field in multipart request");
    };
    if bytes_received == 0 {
        return bad_request("Uploaded audio file is empty");
    }

    // Build TrackConfig from uploaded form fields
    let instrument = parse_instrument(fields.get("instrument").map(String::as_str).unwrap_or(""));
    let mut cfg = TrackConfig::preset_for(instrument);

    if let Some(min_note) = fields.get("min_note").and_then(|v| v.parse::<u8>().ok()) {
        cfg.midi_range.min_note = min_note.min(127);
    }
    if let Some(max_note) = fields.get("max_note").and_then(|v| v.parse::<u8>().ok()) {
        cfg.midi_range.max_note = max_note.min(127);
    }
    if cfg.midi_range.min_note > cfg.midi_range.max_note {
        std::mem::swap(&mut cfg.midi_range.min_note, &mut cfg.midi_range.max_note);
    }
    if let Some(pol) = fields.get("out_of_range_policy") {
        cfg.midi_range.out_of_range_policy = if pol == "discard" {
            OutOfRangePolicy::Discard
        } else {
            OutOfRangePolicy::TransposeOctave
        };
    }

    if let Some(bpm) = fields.get("bpm").and_then(|v| v.parse::<f64>().ok()) {
        if bpm > 0.0 && bpm <= 400.0 {
            cfg.bpm.bpm = Some(bpm);
        }
    }
    if let Some(grid) = fields.get("quantize_grid") {
        cfg.bpm.quantize_grid = parse_quantize(grid);
    }

    let scale_root = fields
        .get("scale_root")
        .map(|s| s.trim())
        .unwrap_or_default();
    let scale_mode = fields
        .get("scale_mode")
        .and_then(|s| parse_scale_mode(s.as_str()));
    if !scale_root.is_empty() && !scale_root.eq_ignore_ascii_case("none") {
        if let Some(mode) = scale_mode {
            let policy = fields
                .get("scale_policy")
                .map(|s| parse_scale_policy(s.as_str()))
                .unwrap_or(ScalePolicy::Penalize);
            let penalty = fields
                .get("scale_penalty")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.35);
            cfg.scale = Some(ScaleConfig {
                root: scale_root.to_string(),
                mode,
                policy,
                penalty,
            });
        }
    }

    if let Some(ghost) = fields.get("remove_ghost_notes") {
        cfg.postproc.remove_ghost_notes = ghost == "true" || ghost == "on" || ghost == "1";
    }
    let use_mock = fields
        .get("use_mock")
        .map(|v| v == "true" || v == "on" || v == "1")
        .unwrap_or(false);

    if let Err(e) = cfg.validate() {
        return bad_request(format!("Invalid configuration: {e}"));
    }

    let output_stem = sanitize_stem(&original_filename);
    let short_id = &job_id[..8.min(job_id.len())];
    let midi_path = state
        .output_dir
        .join(format!("{output_stem}_{short_id}.mid"));
    let report_path = state
        .output_dir
        .join(format!("{output_stem}_{short_id}_report.json"));

    let (tx, _rx) = broadcast::channel::<PipelineEvent>(64);
    let upload_event = PipelineEvent {
        stage: PipelineStage::Upload,
        status: "done".to_string(),
        progress: 5,
        message: format!(
            "Uploaded '{}' ({:.2} MB)",
            original_filename,
            bytes_received as f64 / (1024.0 * 1024.0)
        ),
        elapsed_ms: None,
    };
    let _ = tx.send(upload_event.clone());

    {
        let mut jobs = state.jobs.write().await;
        let created_seq = jobs.len() as u64 + 1;
        jobs.insert(
            job_id.clone(),
            JobRecord {
                events: vec![upload_event],
                tx,
                filename: original_filename.clone(),
                instrument,
                midi_path: midi_path.clone(),
                report_path: report_path.clone(),
                output_stem: output_stem.clone(),
                report: None,
                finished: false,
                created_seq,
            },
        );
    }

    let state_bg = state.clone();
    let job_id_bg = job_id.clone();
    let model_path = state.default_model_path.clone();

    tokio::spawn(async move {
        let state_emit = state_bg.clone();
        let job_id_emit = job_id_bg.clone();
        let handle = tokio::runtime::Handle::current();

        let res = tokio::task::spawn_blocking(move || {
            let emit = |ev: PipelineEvent| {
                let s = state_emit.clone();
                let id = job_id_emit.clone();
                handle.spawn(async move {
                    push_event(&s, &id, ev, false).await;
                });
            };

            if use_mock {
                let pipeline = Pipeline::new(
                    DefaultAudioIngestor,
                    MockPitchModel::default(),
                    DefaultPostProcessor,
                    StandardMidiWriter,
                    AdditiveDiagnosticValidator,
                );
                pipeline.run_with_progress(
                    &input_path,
                    &cfg,
                    &midi_path,
                    Some(&report_path),
                    emit,
                )
            } else {
                let Some(path) = model_path else {
                    return Err(AudioToMidiError::Onnx(
                        "No ONNX model configured on server. Start with `serve --model models/basic_pitch.onnx` or enable Mock mode.".to_string(),
                    ));
                };
                let onnx_model = OnnxBasicPitch::from_file(path)?;
                let pipeline = Pipeline::new(
                    DefaultAudioIngestor,
                    onnx_model,
                    DefaultPostProcessor,
                    StandardMidiWriter,
                    AdditiveDiagnosticValidator,
                );
                pipeline.run_with_progress(
                    &input_path,
                    &cfg,
                    &midi_path,
                    Some(&report_path),
                    emit,
                )
            }
        })
        .await;

        match res {
            Ok(Ok(output)) => {
                let mut jobs = state_bg.jobs.write().await;
                if let Some(job) = jobs.get_mut(&job_id_bg) {
                    job.report = Some(output.report);
                    job.finished = true;
                }
            }
            Ok(Err(e)) => {
                push_event(
                    &state_bg,
                    &job_id_bg,
                    PipelineEvent {
                        stage: PipelineStage::Error,
                        status: "error".to_string(),
                        progress: 100,
                        message: e.to_string(),
                        elapsed_ms: None,
                    },
                    true,
                )
                .await;
            }
            Err(join_err) => {
                push_event(
                    &state_bg,
                    &job_id_bg,
                    PipelineEvent {
                        stage: PipelineStage::Error,
                        status: "error".to_string(),
                        progress: 100,
                        message: format!("Worker task panicked: {join_err}"),
                        elapsed_ms: None,
                    },
                    true,
                )
                .await;
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(StartJobResponse {
            job_id,
            filename: original_filename,
            bytes_received,
        }),
    )
        .into_response()
}

async fn job_events_sse_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> std::result::Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>, StatusCode>
{
    let (history, rx, finished) = {
        let jobs = state.jobs.read().await;
        let job = jobs.get(&id).ok_or(StatusCode::NOT_FOUND)?;
        (job.events.clone(), job.tx.subscribe(), job.finished)
    };

    let history_stream = stream::iter(history.into_iter().map(|ev| {
        let json = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
        Ok(Event::default().data(json))
    }));

    let live_stream = if finished {
        stream::empty().boxed()
    } else {
        stream::unfold(Some(rx), |maybe_rx| async move {
            let mut rx = maybe_rx?;
            match rx.recv().await {
                Ok(ev) => {
                    let is_terminal =
                        matches!(ev.stage, PipelineStage::Done | PipelineStage::Error);
                    let json = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    let next = if is_terminal { None } else { Some(rx) };
                    Some((Ok(Event::default().data(json)), next))
                }
                Err(_) => None,
            }
        })
        .boxed()
    };

    use futures_util::StreamExt;
    let combined = history_stream.chain(live_stream);

    Ok(Sse::new(combined).keep_alive(KeepAlive::new().interval(Duration::from_secs(10))))
}

async fn job_status_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let jobs = state.jobs.read().await;
    let Some(job) = jobs.get(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    Json(JobStatusResponse {
        job_id: id,
        finished: job.finished,
        events: job.events.clone(),
        report: job.report.clone(),
    })
    .into_response()
}

async fn download_midi_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (path, stem) = {
        let jobs = state.jobs.read().await;
        let Some(job) = jobs.get(&id) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        (job.midi_path.clone(), job.output_stem.clone())
    };
    match tokio::fs::read(&path).await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "audio/midi".to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{stem}.mid\""),
                ),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn list_outputs_handler(State(state): State<AppState>) -> Json<Vec<OutputEntry>> {
    let jobs = state.jobs.read().await;
    let mut items: Vec<(u64, OutputEntry)> = jobs
        .iter()
        .map(|(id, job)| {
            let entry = OutputEntry {
                job_id: id.clone(),
                filename: job.filename.clone(),
                instrument: job.instrument,
                midi_path: job.midi_path.display().to_string(),
                report_path: job.report_path.display().to_string(),
                finished: job.finished,
                total_notes: job.report.as_ref().map(|r| r.total_notes),
                flagged_notes: job.report.as_ref().map(|r| r.flagged_notes),
                overall_alignment_score: job.report.as_ref().map(|r| r.overall_alignment_score),
            };
            (job.created_seq, entry)
        })
        .collect();
    items.sort_by_key(|a| std::cmp::Reverse(a.0));
    Json(items.into_iter().map(|(_, entry)| entry).collect())
}

fn reveal_in_file_manager(path: &Path, is_dir: bool) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        if !is_dir {
            cmd.arg("-R");
        }
        cmd.arg(path);
        cmd.spawn()?;
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = std::process::Command::new("explorer");
        if is_dir {
            cmd.arg(path);
        } else {
            cmd.arg(format!("/select,{}", path.display()));
        }
        cmd.spawn()?;
        Ok(())
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let target = if is_dir {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        std::process::Command::new("xdg-open").arg(target).spawn()?;
        Ok(())
    }
}

async fn reveal_output_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<RevealRequest>>,
) -> Response {
    let (midi_path, report_path) = {
        let jobs = state.jobs.read().await;
        let Some(job) = jobs.get(&id) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        (job.midi_path.clone(), job.report_path.clone())
    };

    let target = body
        .and_then(|Json(req)| req.target)
        .unwrap_or_else(|| "midi".to_string());

    let (path, is_dir) = match target.as_str() {
        "report" => (report_path, false),
        "folder" => (
            midi_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or(midi_path),
            true,
        ),
        _ => (midi_path, false),
    };

    if !path.exists() {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("Path not found: {}", path.display()) })),
        )
            .into_response();
    }

    match reveal_in_file_manager(&path, is_dir) {
        Ok(()) => Json(serde_json::json!({ "ok": true, "path": path.display().to_string() }))
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("Failed to open file manager: {e}") })),
        )
            .into_response(),
    }
}

async fn download_report_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (path, stem) = {
        let jobs = state.jobs.read().await;
        let Some(job) = jobs.get(&id) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        (job.report_path.clone(), job.output_stem.clone())
    };
    match tokio::fs::read(&path).await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, "application/json".to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{stem}_report.json\""),
                ),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}
