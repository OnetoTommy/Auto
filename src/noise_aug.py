"""Waveform-level noise and reverberation augmentation."""
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import torch
import torchaudio


def _power(wav: torch.Tensor) -> float:
    wav = wav.float().flatten()
    return float(torch.mean(wav * wav).clamp_min(1e-12).item())


def mix_at_snr(speech: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Mix speech and noise at the requested whole-clip SNR in dB."""
    speech = speech.float().flatten()
    noise = noise.float().flatten()
    if speech.numel() == 0:
        return speech
    if noise.numel() == 0:
        return speech

    if noise.numel() < speech.numel():
        repeats = (speech.numel() + noise.numel() - 1) // noise.numel()
        noise = noise.repeat(repeats)
    start = 0
    if noise.numel() > speech.numel():
        start = torch.randint(0, noise.numel() - speech.numel() + 1, (1,), generator=None).item()
    noise = noise[start:start + speech.numel()]

    speech_power = _power(speech)
    noise_power = _power(noise)
    if noise_power <= 1e-12:
        return speech
    noise_scale = (speech_power / noise_power / (10 ** (float(snr_db) / 10))) ** 0.5
    mixed = speech + noise * noise_scale
    peak = float(mixed.abs().max().item())
    if peak > 1.0:
        mixed = mixed / peak
    return mixed


class NoiseAugment:
    def __init__(
        self,
        noise_files: Sequence[str],
        rir_files: Optional[Sequence[str]] = None,
        snr_db: Sequence[float] = (-5, 20),
        p_noise: float = 0.8,
        p_rir: float = 0.3,
        gain_db: Sequence[float] = (-12, 6),
        p_gain: float = 0.5,
        snr_schedule: str = "uniform",
        pem_epochs: int = 20,
        seed: Optional[int] = None,
    ):
        self.noise_files = [str(p) for p in noise_files]
        self.rir_files = [str(p) for p in (rir_files or [])]
        self.snr_db = tuple(snr_db)
        self.p_noise = p_noise
        self.p_rir = p_rir
        self.gain_db = tuple(gain_db)
        self.p_gain = p_gain
        if snr_schedule not in {"uniform", "pem", "gaussian_pem"}:
            raise ValueError(f"Unknown SNR schedule: {snr_schedule}")
        self.snr_schedule = snr_schedule
        self.pem_epochs = pem_epochs
        self.seed = seed
        self.epoch = 0
        self.rng = random.Random(seed)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _scheduled_snr(self) -> float:
        lo, hi = min(self.snr_db), max(self.snr_db)
        if self.snr_schedule == "uniform":
            return self.rng.uniform(lo, hi)
        progress = min(1.0, self.epoch / max(1, self.pem_epochs))
        if self.snr_schedule == "pem":
            return hi - (hi - lo) * progress
        mean = hi - (hi - lo) * progress
        sigma = max(1.0, (hi - lo) / 6)
        return max(lo, min(hi, self.rng.gauss(mean, sigma)))

    def _random_crop_noise(self, speech_length: int) -> Optional[torch.Tensor]:
        if not self.noise_files:
            return None
        path = self.rng.choice(self.noise_files)
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        if wav.numel() == 0:
            return None
        return wav

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        wav = wav.float().flatten()
        if self.rir_files and self.rng.random() < self.p_rir:
            path = self.rng.choice(self.rir_files)
            rir, sr = torchaudio.load(path)
            rir = rir.mean(dim=0)
            if sr != 16000:
                rir = torchaudio.functional.resample(rir, sr, 16000)
            rir = rir / (rir.abs().max().clamp_min(1e-12))
            peak = int(rir.abs().argmax().item())
            if peak:
                rir = rir[peak:] if peak < rir.numel() else rir
            if rir.numel():
                wav = torch.nn.functional.conv1d(
                    wav.view(1, 1, -1), rir.flip(0).view(1, 1, -1), padding=rir.numel() - 1
                ).view(-1)[rir.numel() - 1: rir.numel() - 1 + wav.numel()]

        if self.rng.random() < self.p_gain:
            gain_db = self.rng.uniform(*self.gain_db)
            wav = wav * (10 ** (gain_db / 20))

        if self.rng.random() >= self.p_noise:
            return wav
        noise = self._random_crop_noise(wav.numel())
        if noise is None:
            return wav
        return mix_at_snr(wav, noise, self._scheduled_snr())
