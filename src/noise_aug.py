"""Waveform-level noise, reverberation and gain augmentation (README section 6.3).

Noise is always added to the 16 kHz waveform, before feature extraction:

    wav -> [RIR, p_rir] -> [random gain, p_gain] -> [noise referenced to pre-gain speech, p_noise]

SNR schedules (``snr_schedule``), driven by ``set_epoch(epoch)`` from train.py:

- ``uniform``:      SNR ~ U(lo, hi) every epoch.
- ``pem``:          per-epoch curriculum. The range widens from easy to hard: at epoch 0 it is
                    [hi - pem_width, hi]; its lower edge moves linearly to ``lo`` at ``pem_epochs``,
                    after which SNR ~ U(lo, hi).
- ``gaussian_pem``: SNR ~ N(mean, sigma) clipped to [lo, hi]; the mean moves linearly from ``hi``
                    to ``lo`` over ``pem_epochs``; sigma = (hi - lo) / 4.

No global RNG state is used. Each DataLoader worker draws from its own ``random.Random`` seeded by
(seed, worker id, epoch), and the epoch is kept in shared memory so persistent workers see
``set_epoch`` calls made in the main process.
"""
import csv
import multiprocessing as mp
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16000
SCHEDULES = ("uniform", "pem", "gaussian_pem")
_SILENT = 1e-10


# ---------------------------------------------------------------------------------------------
# Mixing primitives
# ---------------------------------------------------------------------------------------------

def power(wav: torch.Tensor) -> float:
    wav = wav.float().flatten()
    return float(torch.mean(wav * wav).item()) if wav.numel() else 0.0


def fit_length(noise: torch.Tensor, length: int, offset: int = 0) -> torch.Tensor:
    """Loop ``noise`` if it is shorter than ``length``, then take ``length`` samples from ``offset``."""
    noise = noise.float().flatten()
    if noise.numel() == 0 or length <= 0:
        return noise.new_zeros(max(length, 0))
    needed = offset + length
    if noise.numel() < needed:
        noise = noise.repeat((needed + noise.numel() - 1) // noise.numel())
    return noise[offset:offset + length]


def mix_at_snr(speech: torch.Tensor, noise: torch.Tensor, snr_db: float,
               offset: Optional[int] = None, rng: Optional[random.Random] = None) -> torch.Tensor:
    """Mix so that 10*log10(P_speech / P_noise) == snr_db, with power over the whole clip.

    The noise is looped if shorter than the speech; a segment of the speech length is taken at
    ``offset`` (or a random offset drawn from ``rng`` when ``offset`` is None). Silent noise is
    skipped (speech returned unchanged); if the mix would clip, the whole mix is rescaled, which keeps
    the SNR exact.
    """
    speech = speech.float().flatten()
    noise = noise.float().flatten()
    if speech.numel() == 0 or noise.numel() == 0:
        return speech
    if offset is None:
        spare = max(0, noise.numel() - speech.numel())
        offset = (rng or random.Random()).randint(0, spare) if spare else 0
    noise = fit_length(noise, speech.numel(), offset)

    p_speech, p_noise = power(speech), power(noise)
    if p_noise <= _SILENT or p_speech <= _SILENT:
        return speech
    scale = (p_speech / (p_noise * 10 ** (float(snr_db) / 10))) ** 0.5
    mixed = speech + scale * noise
    return avoid_clipping(mixed)


def avoid_clipping(wav: torch.Tensor, limit: float = 0.999) -> torch.Tensor:
    peak = float(wav.abs().max().item()) if wav.numel() else 0.0
    return wav * (limit / peak) if peak > limit else wav


def measured_snr(speech: torch.Tensor, mixed: torch.Tensor) -> float:
    """SNR of an (unclipped) mix relative to ``speech``: noise = mixed - speech."""
    speech, mixed = speech.float().flatten(), mixed.float().flatten()
    return 10 * float(np.log10(power(speech) / max(power(mixed - speech), _SILENT)))


def apply_rir(speech: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    """Convolve with an RIR aligned to its direct-path peak and normalized to unit energy."""
    speech = speech.float().flatten()
    rir = rir.float().flatten()
    if rir.numel() == 0 or speech.numel() == 0:
        return speech
    rir = rir[int(rir.abs().argmax().item()):]
    energy = float(torch.sqrt(torch.sum(rir * rir)).item())
    if energy <= _SILENT:
        return speech
    rir = rir / energy
    out = torchaudio.functional.fftconvolve(speech, rir)[: speech.numel()]
    return out


def load_mono(path: str, start: int = 0, frames: int = -1, channel: Optional[int] = None) -> torch.Tensor:
    """Read (part of) an audio file as mono float32 at 16 kHz. ``channel`` picks one channel
    instead of averaging (used for RIRs)."""
    data, sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    data = data[:, channel] if channel is not None else data.mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(data))
    if sr != SAMPLE_RATE and wav.numel():
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, SAMPLE_RATE).squeeze(0)
    return wav


# ---------------------------------------------------------------------------------------------
# Noise file lists
# ---------------------------------------------------------------------------------------------

def read_noise_splits(split_file: str) -> List[Dict]:
    with open(split_file, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def noise_files_for_split(split: str, split_file: str, noise_root: str,
                          require_exists: bool = True) -> List[Dict]:
    """Rows of noise_splits.csv for one split, with ``abs_path`` added (relative to ``noise_root``)."""
    root = Path(noise_root)
    rows = []
    for row in read_noise_splits(split_file):
        if row.get("split") != split:
            continue
        path = Path(row["path"])
        abs_path = path if path.is_absolute() else root / path
        if require_exists and not abs_path.exists():
            continue
        rows.append({**row, "abs_path": str(abs_path)})
    return rows


def list_audio(root, suffixes=(".wav", ".flac")) -> List[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.rglob("*") if p.suffix.lower() in suffixes)


# ---------------------------------------------------------------------------------------------
# On-the-fly augmentation for training
# ---------------------------------------------------------------------------------------------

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
        pem_epochs: int = 10,
        pem_width: float = 5.0,
        seed: Optional[int] = None,
    ):
        if snr_schedule not in SCHEDULES:
            raise ValueError(f"Unknown SNR schedule '{snr_schedule}'; choose from {SCHEDULES}")
        self.noise_files = [str(p) for p in noise_files]
        self.rir_files = [str(p) for p in (rir_files or [])]
        self.lo, self.hi = float(min(snr_db)), float(max(snr_db))
        self.gain_lo, self.gain_hi = float(min(gain_db)), float(max(gain_db))
        self.p_noise, self.p_rir, self.p_gain = p_noise, p_rir, p_gain
        self.snr_schedule = snr_schedule
        self.pem_epochs = max(1, int(pem_epochs))
        self.pem_width = float(pem_width)
        self.seed = seed
        # Shared with DataLoader workers (inherited when they start) so set_epoch reaches them.
        self._epoch = mp.get_context("spawn").RawValue("i", 0)
        self._rng: Optional[random.Random] = None
        self._rng_key: Optional[Tuple[int, int]] = None
        self._frames: Dict[str, Tuple[int, int]] = {}

    @classmethod
    def from_config(cls, aug_cfg: dict, noise_files, rir_files, seed=None) -> "NoiseAugment":
        return cls(
            noise_files=noise_files,
            rir_files=rir_files,
            snr_db=tuple(aug_cfg.get("snr_db", (-5, 20))),
            p_noise=aug_cfg.get("p_noise", 0.8),
            p_rir=aug_cfg.get("p_rir", 0.3),
            gain_db=tuple(aug_cfg.get("gain_db", (-12, 6))),
            p_gain=aug_cfg.get("p_gain", 0.5),
            snr_schedule=aug_cfg.get("snr_schedule", "uniform"),
            pem_epochs=aug_cfg.get("pem_epochs", 10),
            pem_width=aug_cfg.get("pem_width", 5.0),
            seed=seed,
        )

    # -- epoch / RNG ---------------------------------------------------------------------------

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def _worker_id(self) -> int:
        info = torch.utils.data.get_worker_info()
        return info.id if info is not None else -1

    @property
    def rng(self) -> random.Random:
        key = (self._worker_id(), self.epoch)
        if self._rng is None or key != self._rng_key:
            if self.seed is None:
                self._rng = random.Random()
            else:
                self._rng = random.Random(f"{self.seed}:{key[0]}:{key[1]}")
            self._rng_key = key
        return self._rng

    # -- schedules -----------------------------------------------------------------------------

    def _progress(self, epoch: Optional[int] = None) -> float:
        epoch = self.epoch if epoch is None else epoch
        return min(1.0, max(0.0, epoch / self.pem_epochs))

    def snr_range(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """The SNR interval the schedule draws from at ``epoch`` (default: current epoch)."""
        if self.snr_schedule == "pem":
            start = max(self.lo, self.hi - self.pem_width)
            lower = start - (start - self.lo) * self._progress(epoch)
            return lower, self.hi
        return self.lo, self.hi

    def snr_mean(self, epoch: Optional[int] = None) -> float:
        if self.snr_schedule == "gaussian_pem":
            return self.hi - (self.hi - self.lo) * self._progress(epoch)
        lo, hi = self.snr_range(epoch)
        return (lo + hi) / 2

    def sample_snr(self) -> float:
        lo, hi = self.snr_range()
        if self.snr_schedule == "gaussian_pem":
            sigma = max(1e-3, (self.hi - self.lo) / 4)
            return min(hi, max(lo, self.rng.gauss(self.snr_mean(), sigma)))
        return self.rng.uniform(lo, hi)

    # -- noise / rir loading -------------------------------------------------------------------

    def _info(self, path: str) -> Tuple[int, int]:
        if path not in self._frames:
            info = sf.info(path)
            self._frames[path] = (int(info.frames), int(info.samplerate))
        return self._frames[path]

    def _noise_segment(self, length: int) -> Optional[torch.Tensor]:
        if not self.noise_files or length <= 0:
            return None
        path = self.rng.choice(self.noise_files)
        frames, sr = self._info(path)
        if frames == 0:
            return None
        if sr == SAMPLE_RATE and frames > length:
            start = self.rng.randint(0, frames - length)
            return load_mono(path, start=start, frames=length)  # read only what is needed
        noise = load_mono(path)
        spare = max(0, noise.numel() - length)
        return fit_length(noise, length, self.rng.randint(0, spare) if spare else 0)

    # -- call ------------------------------------------------------------------------------------

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        wav = wav.float().flatten()
        if wav.numel() == 0:
            return wav
        rng = self.rng
        if self.rir_files and rng.random() < self.p_rir:
            wav = apply_rir(wav, load_mono(rng.choice(self.rir_files), channel=0))
        gain_db = 0.0
        if rng.random() < self.p_gain:
            gain_db = rng.uniform(self.gain_lo, self.gain_hi)
            wav = wav * (10 ** (gain_db / 20))
        if rng.random() < self.p_noise:
            noise = self._noise_segment(wav.numel())
            if noise is not None:
                # Keep background level fixed as speech changes. Otherwise normalization
                # cancels the gain. Only training changes, fixed test mixes stay exact.
                return mix_at_snr(wav, noise, self.sample_snr() + gain_db, offset=0)
        return avoid_clipping(wav)
