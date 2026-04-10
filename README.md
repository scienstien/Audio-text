# Audio Text MLP Baseline

This project is a fast baseline for 6-word spoken audio classification:

- `bird`
- `cat`
- `forward`
- `house`
- `marvin`
- `wow`

The model is a multi-layer perceptron (MLP) that takes fixed-size log-spectrogram features from `.wav` files and predicts one of the 6 labels.

## Why This Design

An MLP needs fixed-length numeric input. For short spoken-word audio, the quickest reliable baseline is:

1. Load 16 kHz mono waveform
2. Pad or crop to 1 second
3. Convert to log-spectrogram
4. Flatten features
5. Train an MLP classifier

This is a keyword classifier, not a general speech-to-text model.

## Dataset Layout

The expected structure is:

```text
dataset/
  bird/*.wav
  cat/*.wav
  forward/*.wav
  house/*.wav
  marvin/*.wav
  wow/*.wav
```

Speaker IDs are inferred from Speech Commands-style filenames such as:

```text
012c8314_nohash_0.wav
```

The speaker ID is the part before `_nohash_`. Splits are speaker-aware by default so the same speaker does not leak into train and validation/test sets.

## Current Class Counts

- `bird`: 2064
- `cat`: 2031
- `forward`: 1557
- `house`: 2113
- `marvin`: 2100
- `wow`: 2123

The dataset is only mildly imbalanced. The baseline handles this with class-weighted cross entropy and can optionally use weighted sampling.

## Project Layout

```text
src/
  audio_text_mlp/
    __init__.py
    config.py
    audio.py
    features.py
    dataset.py
    model.py
    metrics.py
  audit_dataset.py
  train.py
  evaluate.py
  predict.py
artifacts/
```

## Quick Start

Use the virtual environment that already exists in this folder.

Audit the dataset:

```powershell
.\venv\Scripts\python.exe src\audit_dataset.py
```

Train the baseline:

```powershell
.\venv\Scripts\python.exe src\train.py
```

Evaluate a saved checkpoint:

```powershell
.\venv\Scripts\python.exe src\evaluate.py --checkpoint artifacts\best_model.pt
```

Run prediction on one audio file:

```powershell
.\venv\Scripts\python.exe src\predict.py --checkpoint artifacts\best_model.pt --audio dataset\bird\00970ce1_nohash_0.wav
```

Run realtime microphone prediction:

```powershell
.\venv\Scripts\python.exe src\realtime_predict.py --checkpoint artifacts\best_model.pt
```

Optional threshold tuning:

```powershell
.\venv\Scripts\python.exe src\realtime_predict.py --checkpoint artifacts\best_model.pt --seconds 3 --unknown-threshold 0.65
```

## Baseline Defaults

- Sample rate: `16000`
- Clip length: `1.0s`
- FFT size: `400`
- Hop length: `160`
- Log-spectrogram bins used: `0:64`
- Split strategy: speaker-aware
- Validation ratio: `10%`
- Test ratio: `10%`
- Loss: weighted cross entropy
- Optimizer: Adam
- Early stopping metric: macro F1

## Generated Artifacts

Training writes:

- `artifacts/best_model.pt`
- `artifacts/training_summary.json`
- `artifacts/classification_report.json`
- `artifacts/confusion_matrix.png`
- `artifacts/label_map.json`

Evaluation writes:

- `artifacts/evaluation_classification_report.json`
- `artifacts/evaluation_confusion_matrix.png`

## Next Up After Baseline

Once this baseline is stable, the next upgrades should be:

1. Add a small `unknown` / background-noise class if deployment audio can include out-of-vocabulary speech.
2. Add augmentation for minority classes: gain, time shift, light noise.
3. Compare the MLP to a small CNN over spectrograms.
4. Export a lightweight inference script or GUI wrapper.
