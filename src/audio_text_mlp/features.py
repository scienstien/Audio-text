from __future__ import annotations

import torch


def log_spectrogram(
    waveform: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    feature_bins: int,
) -> torch.Tensor:
    window = torch.hann_window(win_length)
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    magnitude = stft.abs().pow(2.0)
    clipped = magnitude[:feature_bins, :]
    return torch.log1p(clipped)


def flatten_feature(feature_map: torch.Tensor) -> torch.Tensor:
    return feature_map.reshape(-1)
