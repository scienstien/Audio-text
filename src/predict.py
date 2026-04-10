from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_text_mlp.audio import prepare_waveform
from src.audio_text_mlp.config import TrainingConfig
from src.audio_text_mlp.features import flatten_feature, log_spectrogram
from src.audio_text_mlp.model import AudioMLP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = TrainingConfig()
    labels = checkpoint["labels"]
    hidden_sizes = tuple(checkpoint.get("hidden_sizes", config.hidden_sizes))
    dropout = checkpoint.get("dropout", config.dropout)

    waveform = prepare_waveform(
        path=args.audio,
        target_sr=config.sample_rate,
        target_num_samples=config.num_samples,
    )
    feature_map = log_spectrogram(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        feature_bins=config.feature_bins,
    )
    features = flatten_feature(feature_map).unsqueeze(0)

    model = AudioMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=len(labels),
        hidden_sizes=hidden_sizes,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits = model(features)
    probabilities = torch.softmax(logits, dim=1).squeeze(0)
    label_index = int(torch.argmax(probabilities).item())

    result = {
        "audio": str(args.audio),
        "predicted_label": labels[label_index],
        "confidence": float(probabilities[label_index].item()),
        "probabilities": {label: float(probabilities[i].item()) for i, label in enumerate(labels)},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
