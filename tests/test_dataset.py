import csv

import pytest
import torch

from src.dataset import SpeechDataset, build_wave_augment, make_loader
from src.features import FeatureExtractor
from src.noise_aug import NoiseAugment
from tests.conftest import noise, tone, write_audio

FEAT = {"sample_rate": 16000, "n_mels": 80, "n_fft": 400, "win_length": 400, "hop_length": 160}


def _cfg(root, enabled):
    return {
        "data": {"root": str(root / "data"), "seed": 1, "max_duration": 10},
        "features": dict(FEAT, spec_augment=False),
        "training": {"batch_size": 2, "num_workers": 0},
        "augment": {"enabled": enabled, "snr_db": [0, 0], "p_noise": 1.0, "p_rir": 0.0, "p_gain": 0.0},
    }


def _data(root):
    write_audio(root / "data" / "LibriSpeech" / "a.flac", tone(0.3))
    write_audio(root / "data" / "LibriSpeech" / "b.flac", tone(0.3))
    manifest = root / "data" / "manifests" / "legacy.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("id,path,duration,text\n"
                        "a,LibriSpeech/a.flac,0.3,HELLO\n"
                        "b,LibriSpeech/b.flac,0.3,\n", encoding="utf-8")  # legacy: 4 columns, path rel. to data root
    write_audio(root / "noise" / "musan" / "x" / "n.wav", noise(1.0))
    with (root / "noise" / "noise_splits.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["path", "source", "category", "split"])
        w.writerow(["musan/x/n.wav", "musan", "x", "train"])
    return manifest


def test_legacy_manifest_and_empty_text(profile):
    manifest = _data(profile)
    ex = FeatureExtractor(**FEAT)
    ds = SpeechDataset(str(manifest), str(profile / "data"), ex)
    assert [r["id"] for r in ds.rows] == ["a"]  # clips without a transcript are dropped for training
    feats, labels, text, uid = ds[0]
    assert feats.shape[1] == 80 and text == "HELLO"
    assert len(SpeechDataset(str(manifest), str(profile / "data"), ex, allow_empty_text=True)) == 2


def test_augmentation_only_in_training(profile):
    _data(profile)
    cfg = _cfg(profile, enabled=True)
    train = make_loader(cfg, "legacy", train=True)
    valid = make_loader(cfg, "legacy", train=False)
    assert isinstance(train.dataset.wave_augment, NoiseAugment)
    assert valid.dataset.wave_augment is None
    assert make_loader(_cfg(profile, enabled=False), "legacy", train=True).dataset.wave_augment is None


def test_augment_changes_waveform_not_features_path(profile):
    _data(profile)
    aug = build_wave_augment(_cfg(profile, enabled=True))
    assert len(aug.noise_files) == 1
    wav = torch.from_numpy(tone(0.3)).float()
    assert not torch.equal(aug(wav), wav)


def test_enabled_augment_without_noise_fails_clearly(profile):
    cfg = _cfg(profile, enabled=True)
    with pytest.raises(FileNotFoundError, match="prepare_noise"):
        build_wave_augment(cfg)
