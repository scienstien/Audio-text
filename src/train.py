from __future__ import annotations

from dataclasses import asdict
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_text_mlp.config import TrainingConfig
from src.audio_text_mlp.dataset import (
    SpokenWordDataset,
    collect_samples,
    compute_class_weights,
    save_label_map,
    summarize_records,
)
from src.audio_text_mlp.metrics import compute_metrics
from src.audio_text_mlp.model import AudioMLP
from src.audio_text_mlp.reporting import (
    build_classification_report,
    build_confusion_matrix,
    save_confusion_matrix_plot,
    save_json_report,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataloaders(config: TrainingConfig, records):
    train_dataset = SpokenWordDataset(config, "train", records)
    val_dataset = SpokenWordDataset(config, "val", records)
    test_dataset = SpokenWordDataset(config, "test", records)

    train_loader_kwargs = {"batch_size": config.batch_size}
    if config.weighted_sampling:
        train_labels = [record.label_index for record in records if record.split == "train"]
        label_counts = Counter(train_labels)
        weights = torch.tensor([1.0 / label_counts[label] for label in train_labels], dtype=torch.float32)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader_kwargs["sampler"] = sampler
    else:
        train_loader_kwargs["shuffle"] = True

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for features, targets in loader:
        if training:
            optimizer.zero_grad()

        logits = model(features)
        loss = criterion(logits, targets)

        if training:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * targets.size(0)
        predictions = logits.argmax(dim=1)
        all_predictions.append(predictions.detach())
        all_targets.append(targets.detach())

    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(predictions, targets, num_classes=model.network[-1].out_features)
    return avg_loss, metrics, predictions, targets


def main() -> None:
    config = TrainingConfig()
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.random_seed)
    records = collect_samples(config)
    save_label_map(config)

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = make_dataloaders(config, records)
    sample_features, _ = train_dataset[0]
    input_dim = sample_features.numel()

    model = AudioMLP(
        input_dim=input_dim,
        num_classes=len(config.labels),
        hidden_sizes=config.hidden_sizes,
        dropout=config.dropout,
    )
    class_weights = compute_class_weights(records, len(config.labels))
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_macro_f1 = -1.0
    best_state = None
    best_epoch = -1
    patience = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        train_loss, train_metrics, _, _ = run_epoch(model, train_loader, criterion, optimizer=optimizer)
        val_loss, val_metrics, _, _ = run_epoch(model, val_loader, criterion)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_metrics.accuracy,
                "train_macro_f1": train_metrics.macro_f1,
                "val_loss": val_loss,
                "val_accuracy": val_metrics.accuracy,
                "val_macro_f1": val_metrics.macro_f1,
            }
        )

        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_loss:.4f} train_macro_f1={train_metrics.macro_f1:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_metrics.macro_f1:.4f}"
        )

        if val_metrics.macro_f1 > best_macro_f1:
            best_macro_f1 = val_metrics.macro_f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                print(f"early_stopping_triggered=1 at_epoch={epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")

    model.load_state_dict(best_state)
    test_loss, test_metrics, test_predictions, test_targets = run_epoch(model, test_loader, criterion)
    test_predictions_np = test_predictions.cpu().numpy()
    test_targets_np = test_targets.cpu().numpy()
    sklearn_report = build_classification_report(test_targets_np, test_predictions_np, list(config.labels))
    sklearn_confusion = build_confusion_matrix(test_targets_np, test_predictions_np, len(config.labels))

    safe_config = asdict(config)
    safe_config["dataset_dir"] = str(config.dataset_dir)
    safe_config["artifacts_dir"] = str(config.artifacts_dir)
    safe_config["labels"] = list(config.labels)
    safe_config["hidden_sizes"] = list(config.hidden_sizes)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": safe_config,
        "input_dim": input_dim,
        "labels": list(config.labels),
        "hidden_sizes": list(config.hidden_sizes),
        "dropout": config.dropout,
        "best_epoch": best_epoch,
        "history": history,
        "test_metrics": {
            "loss": test_loss,
            "accuracy": test_metrics.accuracy,
            "macro_f1": test_metrics.macro_f1,
            "per_class_precision": test_metrics.per_class_precision,
            "per_class_recall": test_metrics.per_class_recall,
            "per_class_f1": test_metrics.per_class_f1,
            "confusion_matrix": test_metrics.confusion_matrix,
            "classification_report": sklearn_report,
        },
        "split_summary": summarize_records(records),
    }

    checkpoint_path = config.artifacts_dir / "best_model.pt"
    torch.save(checkpoint, checkpoint_path)

    metrics_path = config.artifacts_dir / "training_summary.json"
    metrics_path.write_text(json.dumps(checkpoint["test_metrics"], indent=2))
    save_json_report(sklearn_report, config.artifacts_dir / "classification_report.json")
    save_confusion_matrix_plot(
        sklearn_confusion,
        list(config.labels),
        config.artifacts_dir / "confusion_matrix.png",
        title="Test Confusion Matrix",
    )

    print(f"best_epoch={best_epoch}")
    print(f"checkpoint={checkpoint_path}")
    print(f"test_accuracy={test_metrics.accuracy:.4f}")
    print(f"test_macro_f1={test_metrics.macro_f1:.4f}")
    print(f"classification_report={config.artifacts_dir / 'classification_report.json'}")
    print(f"confusion_matrix_plot={config.artifacts_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
