from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class ClassificationMetrics:
    accuracy: float
    macro_f1: float
    per_class_precision: list[float]
    per_class_recall: list[float]
    per_class_f1: list[float]
    confusion_matrix: list[list[int]]


def compute_metrics(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> ClassificationMetrics:
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for target, prediction in zip(targets, predictions):
        confusion[int(target), int(prediction)] += 1

    per_class_precision: list[float] = []
    per_class_recall: list[float] = []
    per_class_f1: list[float] = []

    for class_index in range(num_classes):
        tp = confusion[class_index, class_index].item()
        fp = confusion[:, class_index].sum().item() - tp
        fn = confusion[class_index, :].sum().item() - tp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)

    accuracy = torch.eq(predictions, targets).float().mean().item()
    macro_f1 = sum(per_class_f1) / max(1, len(per_class_f1))

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        per_class_f1=per_class_f1,
        confusion_matrix=confusion.tolist(),
    )
