from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audio import infer_speaker_id, prepare_waveform
from .config import TrainingConfig
from .features import flatten_feature, log_spectrogram


@dataclass(slots=True)
class SampleRecord:
    path: Path
    label_name: str
    label_index: int
    speaker_id: str
    split: str


def stable_bucket(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{key}|{seed}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16)
    return bucket / 0xFFFFFFFF


def assign_split(speaker_id: str, val_ratio: float, test_ratio: float, seed: int) -> str:
    bucket = stable_bucket(speaker_id, seed)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def collect_samples(config: TrainingConfig) -> list[SampleRecord]:
    records: list[SampleRecord] = []

    for label_index, label_name in enumerate(config.labels):
        label_dir = config.dataset_dir / label_name
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")

        for path in sorted(label_dir.glob("*.wav")):
            speaker_id = infer_speaker_id(path)
            split = assign_split(speaker_id, config.val_ratio, config.test_ratio, config.random_seed)
            records.append(
                SampleRecord(
                    path=path,
                    label_name=label_name,
                    label_index=label_index,
                    speaker_id=speaker_id,
                    split=split,
                )
            )

    if not records:
        raise RuntimeError(f"No WAV files found under {config.dataset_dir}")

    return records


def summarize_records(records: list[SampleRecord]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(dict)
    by_split_and_label: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        by_split_and_label[record.split][record.label_name] += 1

    for split, counts in by_split_and_label.items():
        summary[split] = dict(sorted(counts.items()))
    return dict(summary)


def compute_class_weights(records: list[SampleRecord], num_labels: int) -> torch.Tensor:
    train_counts = Counter(record.label_index for record in records if record.split == "train")
    total = sum(train_counts.values())
    weights = []
    for label_index in range(num_labels):
        count = train_counts.get(label_index, 1)
        weights.append(total / (num_labels * count))
    return torch.tensor(weights, dtype=torch.float32)


def save_label_map(config: TrainingConfig) -> Path:
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = config.artifacts_dir / "label_map.json"
    path.write_text(json.dumps({i: label for i, label in enumerate(config.labels)}, indent=2))
    return path


class SpokenWordDataset(Dataset):
    def __init__(self, config: TrainingConfig, split: str, records: list[SampleRecord]):
        self.config = config
        self.split = split
        self.records = [record for record in records if record.split == split]
        if not self.records:
            raise RuntimeError(f"No samples found for split '{split}'")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        waveform = prepare_waveform(
            path=record.path,
            target_sr=self.config.sample_rate,
            target_num_samples=self.config.num_samples,
        )
        feature_map = log_spectrogram(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            feature_bins=self.config.feature_bins,
        )
        features = flatten_feature(feature_map)
        label = torch.tensor(record.label_index, dtype=torch.long)
        return features, label
