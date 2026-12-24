# AudioToMidi

Applicativo CLI e libreria in **Rust** per la trascrizione **audio -> MIDI** locale e offline, ottimizzata per stem o tracce dedicate (`drums`, `bass`, `guitar`, `synth`, `vocals`, `mixed_guitar`), basata su **Basic Pitch (ONNX)** con **validazione diagnostica non distruttiva**.

## Architettura (4 fasi + validazione)

1. **`ingest`** (`src/ingest/mod.rs`): decodifica multi-formato (`symphonia`), downmix mono, normalizzazione peak, resampling deterministico a `22050 Hz` e filtri leggeri per strumento.
2. **`onnx`** (`src/onnx/mod.rs`): wrapper CPU-friendly su `ort` (`basic_pitch.onnx`) con windowing/overlap + `MockPitchModel` per test E2E offline.
3. **`postproc`** (`src/postproc/mod.rs`): decodifica frame-level con isteresi, filtro/trasposizione range MIDI, policy scala (`filter`/`penalize`), rimozione ghost notes e quantizzazione BPM.
4. **`midi`** (`src/midi/mod.rs`): esportazione Standard MIDI File (`.mid`) con `midly` (canali/Program Change GM, gestione polifonia).
5. **`validator`** (`src/validator/mod.rs`): risintesi additiva pure-Rust (zero `.sf2` esterni), confronto RMS/FFT/timing e export `report.json` **strictly read-only**.

## Uso rapido

```bash
# Genera una configurazione di partenza per chitarra distorta
cargo run -- init-config --instrument mixed-guitar --output config.toml

# Esegue la pipeline in modalità offline mock (senza file .onnx)
cargo run -- transcribe \
  --input guitar.wav \
  --config config.example.toml \
  --output guitar.mid \
  --report report.json \
  --mock

# Esegue la pipeline con un modello Basic Pitch ONNX reale
cargo run -- transcribe \
  --input guitar.wav \
  --config config.example.toml \
  --model basic_pitch.onnx \
  --output guitar.mid \
  --report report.json
```

## Esportazione modello Basic Pitch ONNX

Vedi [docs/onnx_export.md](docs/onnx_export.md) per esportare `basic_pitch.onnx`, ispezionarne i tensori e verificare i `TODO(onnx-schema)` in `src/onnx/mod.rs` prima del collegamento finale.

## Test

```bash
cargo fmt --check
cargo clippy --all-targets
cargo test --all-targets
```
