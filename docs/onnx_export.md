# Esportazione e verifica di `basic_pitch.onnx`

Questa guida spiega come ottenere il modello ONNX di [Basic Pitch](https://github.com/spotify/basic-pitch) (Spotify), ispezionarne i nomi e le shape reali dei tensori di input/output e validarlo numericamente prima di collegarlo al wrapper Rust in `src/onnx/mod.rs`.

## 1. Ottenere o esportare `basic_pitch.onnx`

Basic Pitch distribuisce già un modello ONNX pre-esportato (`nmp.onnx`) nel pacchetto Python ufficiale `basic-pitch`. In alternativa, è possibile riesportare il modello SavedModel/Keras tramite `tf2onnx`.

### Opzione A: usare il file ONNX incluso in `basic-pitch` (consigliato)

```bash
python3 -m venv .venv-bp
source .venv-bp/bin/activate
pip install basic-pitch onnxruntime numpy
```

Per individuare e copiare il modello ONNX incluso nel pacchetto:

```bash
python -c "import shutil; from basic_pitch import ICASSP_2022_MODEL_PATH; src = str(ICASSP_2022_MODEL_PATH) + '.onnx'; shutil.copy(src, 'models/basic_pitch.onnx'); print('Copiato da:', src)"
```

> Nota: assicurati che la directory `models/` esista (`mkdir -p models`).

### Opzione B: esportare dal SavedModel con `tf2onnx`

Se hai una variante custom o un SavedModel TensorFlow:

```bash
pip install tf2onnx tensorflow
python -m tf2onnx.convert \
  --saved-model /path/to/basic_pitch_saved_model \
  --output models/basic_pitch.onnx \
  --opset 15
```

## 2. Ispezionare nomi, shape e dtype con `onnxruntime`

Prima di rimuovere i `TODO(onnx-schema)` in `src/onnx/mod.rs`, esegui questo script minimo per confermare i metadati esatti del modello:

```python
import numpy as np
import onnxruntime as ort

MODEL_PATH = "models/basic_pitch.onnx"

sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

print("=== INPUTS ===")
for inp in sess.get_inputs():
    print(f"name={inp.name!r} shape={inp.shape} type={inp.type}")

print("\n=== OUTPUTS ===")
for out in sess.get_outputs():
    print(f"name={out.name!r} shape={out.shape} type={out.type}")

# Test di inferenza con una finestra di silenzio (43844 campioni @ 22050 Hz)
input_name = sess.get_inputs()[0].name
dummy = np.zeros((1, 43844, 1), dtype=np.float32)
outputs = sess.run(None, {input_name: dummy})

print("\n=== DUMMY RUN OUTPUT SHAPES & RANGES ===")
for out, arr in zip(sess.get_outputs(), outputs):
    print(
        f"name={out.name!r} shape={arr.shape} dtype={arr.dtype} "
        f"min={arr.min():.4f} max={arr.max():.4f} finite={np.isfinite(arr).all()}"
    )
```

Controlla in particolare:
- **Input**: nome esatto (es. `serving_default_input_2:0`), dtype `tensor(float)` e shape `[batch, 43844, 1]`.
- **Output `notes`**: ultima dimensione `88` (MIDI 21..=108).
- **Output `onsets`**: ultima dimensione `88` (MIDI 21..=108).
- **Output `contours`**: ultima dimensione `264` (3 bin per semitono × 88).

Se i nomi differiscono dalle costanti `TODO_INPUT_TENSOR_NAME`, `TODO_OUTPUT_NOTES_NAME`, `TODO_OUTPUT_ONSETS_NAME` e `TODO_OUTPUT_CONTOURS_NAME` in `src/onnx/mod.rs`, aggiornale di conseguenza.

## 3. Checklist di validazione numerica

Prima di considerare il modello pronto per il wrapper Rust:

- [ ] **Sample rate e finestra**: confermato che l'input atteso è mono `f32` a `22050 Hz`, finestra da `43844` campioni (`BASIC_PITCH_WINDOW_SAMPLES`), normalizzato in `[-1.0, 1.0]`.
- [ ] **Shape e ordine degli output**: verificato quali indici/nomi corrispondono rispettivamente a `notes [1, frames, 88]`, `onsets [1, frames, 88]` e `contours [1, frames, 264]`.
- [ ] **Valori finiti e range**: nessun `NaN`/`Inf` in uscita; le probabilità di `notes`, `onsets` e `contours` rientrano in `[0.0, 1.0]`.
- [ ] **Test con tono puro (sanity check)**: una sinusoide a 440 Hz (A4, MIDI 69 → bin `69 - 21 = 48`) produce un picco chiaro in `notes[:, 48]` e un onset iniziale in `onsets[:, 48]`.
- [ ] **Coerenza del numero di frame**: per una finestra da `43844` campioni con hop `256`, il numero di frame in uscita corrisponde al valore atteso dallo stitching in `src/onnx/mod.rs` (tipicamente `172` frame).
- [ ] **Esecuzione CPU offline**: verificato che `onnxruntime` gira su `CPUExecutionProvider` senza errori e senza dipendenze di rete.
- [ ] **Parità Python vs Rust**: confrontate le matrici `notes`/`onsets` prodotte da Python e da `OnnxBasicPitch::predict` sullo stesso file WAV (tolleranza consigliata `max_abs_diff < 1e-4`).
