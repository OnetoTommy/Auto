import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.noise_aug import NoiseAugment, apply_rir, measured_snr, mix_at_snr
from tests.conftest import noise, tone, write_audio


@pytest.mark.parametrize("snr", [-5.0, 0.0, 5.0, 10.0, 20.0])
def test_mix_at_snr_within_0p1_db(snr):
    speech = torch.from_numpy(tone(1.0)).float()
    mixed = mix_at_snr(speech, torch.from_numpy(noise(0.4)).float(), snr, offset=0)  # noise is looped
    assert mixed.numel() == speech.numel()
    assert abs(measured_snr(speech, mixed) - snr) < 0.1


def test_mix_never_clips_and_keeps_snr():
    speech = torch.from_numpy(tone(1.0, amp=0.95)).float()
    n = torch.from_numpy(noise(1.0, amp=0.5)).float()
    mixed = mix_at_snr(speech, n, -5.0, offset=0)
    assert float(mixed.abs().max()) <= 1.0
    # the anti-clipping step is one global gain, so the unclipped mix (quiet copy) has the target SNR
    quiet = mix_at_snr(speech * 0.01, n, -5.0, offset=0)
    assert abs(measured_snr(speech * 0.01, quiet) - (-5.0)) < 0.1
    ratio = mixed / quiet
    assert torch.allclose(ratio[quiet.abs() > 1e-4], ratio[quiet.abs() > 1e-4].mean(), rtol=1e-3)


def test_silent_noise_is_skipped():
    speech = torch.from_numpy(tone(0.2)).float()
    assert torch.equal(mix_at_snr(speech, torch.zeros(800), 0.0, offset=0), speech)


def test_mix_random_offset_uses_given_rng_only():
    speech, n = torch.from_numpy(tone(0.2)).float(), torch.from_numpy(noise(2.0)).float()
    torch.manual_seed(0)
    a = mix_at_snr(speech, n, 5.0, rng=random.Random(3))
    torch.manual_seed(99)
    b = mix_at_snr(speech, n, 5.0, rng=random.Random(3))
    assert torch.equal(a, b)


def test_rir_keeps_length():
    rir = torch.zeros(400)
    rir[10], rir[200] = 1.0, 0.3
    speech = torch.from_numpy(tone(0.3)).float()
    assert apply_rir(speech, rir).numel() == speech.numel()


def test_augment_deterministic_with_seed(tmp_path):
    files = [str(write_audio(tmp_path / f"n{i}.wav", noise(1.0, seed=i))) for i in range(3)]
    wav = torch.from_numpy(tone(0.5)).float()
    a = NoiseAugment(files, seed=7, p_noise=1.0)
    b = NoiseAugment(files, seed=7, p_noise=1.0)
    assert torch.equal(a(wav), b(wav))
    assert a(wav).numel() == wav.numel()
    c = NoiseAugment(files, seed=8, p_noise=1.0)
    assert not torch.equal(NoiseAugment(files, seed=7, p_noise=1.0)(wav), c(wav))


def test_gain_stays_within_range():
    aug = NoiseAugment([], p_noise=0.0, p_rir=0.0, p_gain=1.0, gain_db=(-12, 6), seed=1)
    wav = torch.full((160,), 0.1)
    for _ in range(200):
        gain_db = 20 * np.log10(float(aug(wav).abs().mean()) / 0.1)
        assert -12 - 1e-4 <= gain_db <= 6 + 1e-4


def test_pem_range_widens_per_epoch():
    aug = NoiseAugment([], snr_db=(-5, 20), snr_schedule="pem", pem_epochs=10, pem_width=5, seed=0)
    assert aug.snr_range(0) == (15.0, 20.0)
    assert aug.snr_range(5) == pytest.approx((5.0, 20.0))
    assert aug.snr_range(10) == (-5.0, 20.0)
    assert aug.snr_range(50) == (-5.0, 20.0)
    for epoch in (0, 5, 10):
        aug.set_epoch(epoch)
        lo, hi = aug.snr_range()
        assert all(lo <= aug.sample_snr() <= hi for _ in range(300))


def test_gaussian_pem_mean_decreases_and_is_clipped():
    aug = NoiseAugment([], snr_db=(-5, 20), snr_schedule="gaussian_pem", pem_epochs=10, seed=0)
    means = [aug.snr_mean(e) for e in range(0, 11)]
    assert means[0] == 20 and means[-1] == -5 and means == sorted(means, reverse=True)
    for epoch, expected in ((0, 20), (10, -5)):
        aug.set_epoch(epoch)
        samples = [aug.sample_snr() for _ in range(2000)]
        assert all(-5 <= s <= 20 for s in samples)
        assert abs(np.median(samples) - expected) < 3.5


def test_uniform_and_unknown_schedule():
    aug = NoiseAugment([], snr_db=(-5, 20), seed=0)
    assert aug.snr_range(0) == aug.snr_range(30) == (-5.0, 20.0)
    with pytest.raises(ValueError):
        NoiseAugment([], snr_schedule="bogus")


class _EpochProbe(Dataset):
    def __init__(self, aug):
        self.aug = aug

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return torch.tensor([self.aug.epoch, self.aug.snr_range()[0]])


def test_set_epoch_reaches_persistent_workers():
    aug = NoiseAugment([], snr_db=(-5, 20), snr_schedule="pem", pem_epochs=10, seed=0)
    loader = DataLoader(_EpochProbe(aug), batch_size=2, num_workers=1, persistent_workers=True)
    seen = []
    for epoch in (0, 10):
        aug.set_epoch(epoch)
        seen.append(next(iter(loader))[0].tolist())
    assert seen == [[0, 15.0], [10, -5.0]]


def test_workers_get_different_streams(monkeypatch):
    aug = NoiseAugment([], seed=5)
    draws = []
    for worker in (0, 1):
        monkeypatch.setattr(aug, "_worker_id", lambda w=worker: w)
        draws.append([aug.rng.random() for _ in range(3)])
    assert draws[0] != draws[1]


def test_gain_changes_speech_relative_to_fixed_noise(tmp_path):
    path = write_audio(tmp_path / "n.wav", noise(0.3, amp=0.01))
    speech = torch.from_numpy(tone(0.3, amp=0.01)).float()
    def mix(db):
        return NoiseAugment([path], p_gain=1, gain_db=(db, db), snr_db=(5, 5),
                            p_noise=1, seed=9)(speech)
    quiet = speech * 10 ** (-6 / 20)
    assert torch.allclose(mix(0) - speech, mix(-6) - quiet, atol=1e-7)
    assert measured_snr(quiet, mix(-6)) == pytest.approx(-1, abs=0.01)
