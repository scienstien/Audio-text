from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    dataset_dir: Path = Path("dataset")
    artifacts_dir: Path = Path("artifacts")
    sample_rate: int = 16_000
    clip_duration_sec: float = 1.0
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    feature_bins: int = 64
    batch_size: int = 64
    hidden_sizes: tuple[int, int] = (512, 128)
    dropout: float = 0.30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    early_stopping_patience: int = 6
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    random_seed: int = 42
    weighted_sampling: bool = False
    labels: tuple[str, ...] = field(
        default_factory=lambda: ("bird", "cat", "forward", "house", "marvin", "wow")
    )

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.clip_duration_sec)

