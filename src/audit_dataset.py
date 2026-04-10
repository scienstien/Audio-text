from __future__ import annotations

import json
import sys
import wave
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_text_mlp.audio import infer_speaker_id
from src.audio_text_mlp.config import TrainingConfig
from src.audio_text_mlp.dataset import collect_samples, summarize_records


def inspect_wav(path: Path) -> dict[str, float | int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()

    duration_sec = frame_count / float(sample_rate)
    return {
        "sample_rate": sample_rate,
        "channels": num_channels,
        "sample_width": sample_width,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
    }


def main() -> None:
    config = TrainingConfig()
    records = collect_samples(config)

    class_counts = Counter(record.label_name for record in records)
    speaker_counts = Counter(record.speaker_id for record in records)

    durations = []
    sample_rates = Counter()
    channels = Counter()
    sample_widths = Counter()

    for record in records:
        wav_info = inspect_wav(record.path)
        durations.append(wav_info["duration_sec"])
        sample_rates[wav_info["sample_rate"]] += 1
        channels[wav_info["channels"]] += 1
        sample_widths[wav_info["sample_width"]] += 1

    report = {
        "dataset_dir": str(config.dataset_dir.resolve()),
        "total_files": len(records),
        "labels": dict(sorted(class_counts.items())),
        "split_summary": summarize_records(records),
        "unique_speakers": len(speaker_counts),
        "sample_rates": dict(sample_rates),
        "channels": dict(channels),
        "sample_widths": dict(sample_widths),
        "duration_stats": {
            "min_sec": min(durations),
            "max_sec": max(durations),
            "mean_sec": sum(durations) / len(durations),
        },
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
