from __future__ import annotations

import wave
from pathlib import Path

import torch
import torch.nn.functional as F


def infer_speaker_id(path: Path) -> str:
    stem = path.stem
    return stem.split("_nohash_")[0]


def load_wav(path: Path) -> tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()
        raw_bytes = wav_file.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(f"Unsupported sample width {sample_width} for {path}")

    waveform = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int16).to(torch.float32)

    if num_channels > 1:
        waveform = waveform.view(-1, num_channels).mean(dim=1)

    waveform = waveform / 32768.0
    return waveform, sample_rate


def resample_waveform(waveform: torch.Tensor, original_sr: int, target_sr: int) -> torch.Tensor:
    if original_sr == target_sr:
        return waveform

    if waveform.numel() == 0:
        return waveform

    duration = waveform.numel() / float(original_sr)
    target_num_samples = max(1, int(round(duration * target_sr)))
    resampled = F.interpolate(
        waveform.view(1, 1, -1),
        size=target_num_samples,
        mode="linear",
        align_corners=False,
    )
    return resampled.view(-1)


def trim_silence(waveform: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    if waveform.numel() == 0:
        return waveform

    mask = waveform.abs() > threshold
    if not torch.any(mask):
        return waveform

    indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
    start = int(indices[0].item())
    end = int(indices[-1].item()) + 1
    return waveform[start:end]


def fix_length(waveform: torch.Tensor, target_num_samples: int) -> torch.Tensor:
    if waveform.numel() == target_num_samples:
        return waveform

    if waveform.numel() > target_num_samples:
        return waveform[:target_num_samples]

    pad_amount = target_num_samples - waveform.numel()
    return torch.nn.functional.pad(waveform, (0, pad_amount))


def normalize_peak(waveform: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    peak = waveform.abs().max().item() if waveform.numel() else 0.0
    if peak < eps:
        return waveform
    return waveform / peak


def prepare_waveform(
    path: Path,
    target_sr: int,
    target_num_samples: int,
    trim_threshold: float = 0.01,
) -> torch.Tensor:
    waveform, sample_rate = load_wav(path)
    waveform = resample_waveform(waveform, sample_rate, target_sr)
    waveform = trim_silence(waveform, threshold=trim_threshold)
    waveform = normalize_peak(waveform)
    waveform = fix_length(waveform, target_num_samples)
    return waveform
