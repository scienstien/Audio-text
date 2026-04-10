from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_text_mlp.config import TrainingConfig
from src.audio_text_mlp.dataset import SpokenWordDataset, collect_samples
from src.audio_text_mlp.metrics import compute_metrics
from src.audio_text_mlp.model import AudioMLP
from src.audio_text_mlp.reporting import (
    build_classification_report,
    build_confusion_matrix,
    save_confusion_matrix_plot,
    save_json_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = TrainingConfig()
    config.labels = tuple(checkpoint["labels"])
    hidden_sizes = tuple(checkpoint.get("hidden_sizes", config.hidden_sizes))
    dropout = checkpoint.get("dropout", config.dropout)

    records = collect_samples(config)
    test_dataset = SpokenWordDataset(config, "test", records)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    model = AudioMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=len(config.labels),
        hidden_sizes=hidden_sizes,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for features, targets in test_loader:
        logits = model(features)
        loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        all_predictions.append(logits.argmax(dim=1))
        all_targets.append(targets)

    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    metrics = compute_metrics(predictions, targets, num_classes=len(config.labels))
    predictions_np = predictions.cpu().numpy()
    targets_np = targets.cpu().numpy()
    sklearn_report = build_classification_report(targets_np, predictions_np, list(config.labels))
    sklearn_confusion = build_confusion_matrix(targets_np, predictions_np, len(config.labels))

    artifacts_dir = config.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifacts_dir / "evaluation_classification_report.json"
    matrix_plot_path = artifacts_dir / "evaluation_confusion_matrix.png"
    save_json_report(sklearn_report, report_path)
    save_confusion_matrix_plot(
        sklearn_confusion,
        list(config.labels),
        matrix_plot_path,
        title="Evaluation Confusion Matrix",
    )

    result = {
        "loss": total_loss / len(test_dataset),
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "per_class_precision": dict(zip(config.labels, metrics.per_class_precision)),
        "per_class_recall": dict(zip(config.labels, metrics.per_class_recall)),
        "per_class_f1": dict(zip(config.labels, metrics.per_class_f1)),
        "confusion_matrix": metrics.confusion_matrix,
        "classification_report": sklearn_report,
        "classification_report_path": str(report_path),
        "confusion_matrix_plot_path": str(matrix_plot_path),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
