from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pyaudio
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_text_mlp.audio import fix_length, normalize_peak, trim_silence
from src.audio_text_mlp.config import TrainingConfig
from src.audio_text_mlp.features import flatten_feature, log_spectrogram
from src.audio_text_mlp.model import AudioMLP


def record_audio(sample_rate: int, seconds: float, chunk_size: int) -> torch.Tensor:
    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk_size,
    )

    print(f"Recording for up to {seconds:.1f} seconds...")
    frames: list[bytes] = []
    total_chunks = int(sample_rate * seconds / chunk_size)
    start_time = time.time()

    try:
        for _ in range(total_chunks):
            frames.append(stream.read(chunk_size, exception_on_overflow=False))
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()

    elapsed = time.time() - start_time
    print(f"Recording finished in {elapsed:.2f}s")

    raw_bytes = b"".join(frames)
    waveform = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int16).to(torch.float32)
    return waveform / 32768.0


def build_model_from_checkpoint(checkpoint_path: Path) -> tuple[AudioMLP, list[str], TrainingConfig]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = TrainingConfig()
    labels = checkpoint["labels"]
    hidden_sizes = tuple(checkpoint.get("hidden_sizes", config.hidden_sizes))
    dropout = checkpoint.get("dropout", config.dropout)

    model = AudioMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=len(labels),
        hidden_sizes=hidden_sizes,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, labels, config


def make_windows(waveform: torch.Tensor, target_num_samples: int, hop_num_samples: int) -> list[torch.Tensor]:
    if waveform.numel() <= target_num_samples:
        return [fix_length(waveform, target_num_samples)]

    windows = []
    last_start = waveform.numel() - target_num_samples
    for start in range(0, last_start + 1, hop_num_samples):
        windows.append(waveform[start : start + target_num_samples])

    if last_start % hop_num_samples != 0:
        windows.append(waveform[-target_num_samples:])

    return windows


def predict_from_waveform(
    waveform: torch.Tensor,
    model: AudioMLP,
    labels: list[str],
    config: TrainingConfig,
    unknown_threshold: float,
) -> dict:
    waveform = trim_silence(waveform, threshold=0.01)
    waveform = normalize_peak(waveform)

    if waveform.numel() == 0 or waveform.abs().max().item() < 0.02:
        probabilities = {label: 0.0 for label in labels}
        probabilities["unknown"] = 1.0
        return {
            "predicted_label": "unknown",
            "confidence": 1.0,
            "probabilities": probabilities,
            "reason": "silence_or_too_quiet",
        }

    windows = make_windows(
        waveform=waveform,
        target_num_samples=config.num_samples,
        hop_num_samples=config.sample_rate // 4,
    )

    best_probabilities = None
    best_confidence = -1.0
    best_label_index = -1
    best_window_index = -1

    with torch.no_grad():
        for window_index, window in enumerate(windows):
            feature_map = log_spectrogram(
                window,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                win_length=config.win_length,
                feature_bins=config.feature_bins,
            )
            features = flatten_feature(feature_map).unsqueeze(0)
            logits = model(features)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)
            confidence, label_index = torch.max(probabilities, dim=0)

            conf_value = float(confidence.item())
            if conf_value > best_confidence:
                best_confidence = conf_value
                best_label_index = int(label_index.item())
                best_probabilities = probabilities
                best_window_index = window_index

    if best_probabilities is None:
        raise RuntimeError("No prediction windows were generated")

    predicted_label = labels[best_label_index]
    probability_dict = {
        label: float(best_probabilities[index].item()) for index, label in enumerate(labels)
    }

    if best_confidence < unknown_threshold:
        probability_dict["unknown"] = 1.0 - best_confidence
        predicted_label = "unknown"
        final_confidence = max(1.0 - best_confidence, best_confidence)
    else:
        probability_dict["unknown"] = max(0.0, 1.0 - best_confidence)
        final_confidence = best_confidence

    return {
        "predicted_label": predicted_label,
        "confidence": final_confidence,
        "probabilities": probability_dict,
        "best_window_index": best_window_index,
        "window_count": len(windows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--unknown-threshold", type=float, default=0.60)
    parser.add_argument("--chunk-size", type=int, default=1024)
    args = parser.parse_args()

    if args.seconds <= 0 or args.seconds > 3.0:
        raise ValueError("--seconds must be > 0 and <= 3.0")

    model, labels, config = build_model_from_checkpoint(args.checkpoint)

    print("Say one of: bird, cat, forward, house, marvin, wow")
    waveform = record_audio(
        sample_rate=config.sample_rate,
        seconds=args.seconds,
        chunk_size=args.chunk_size,
    )
    result = predict_from_waveform(
        waveform=waveform,
        model=model,
        labels=labels,
        config=config,
        unknown_threshold=args.unknown_threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
