import csv

import numpy as np
import pytest
import soundfile as sf
import torch

from src.make_noisy_sets import make_neg_noise, make_noisy_sets
from src.noise_aug import measured_snr
from src.prepare_data import read_manifest
from tests.conftest import noise, tone, write_audio


def _setup(root):
    manifest = root / "manifests" / "test.csv"
    manifest.parent.mkdir(parents=True)
    rows = []
    for i in range(3):
        write_audio(root / "librispeech" / "test-clean" / f"u{i}.flac", tone(0.3, freq=200 + 50 * i))
        rows.append({"id": f"1089-1-000{i}", "path": f"librispeech/test-clean/u{i}.flac",
                     "duration": 0.3, "text": "HELLO"})
    with manifest.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["id", "path", "duration", "text"])
        w.writeheader()
        w.writerows(rows)
    noise_files = [{"abs_path": str(write_audio(root / "noise" / "musan" / "a" / f"n{i}.wav", noise(1.0, seed=i))),
                    "path": f"musan/a/n{i}.wav", "source": "musan", "category": "a"} for i in range(2)]
    return manifest, noise_files


def test_fixed_noisy_sets(profile):
    manifest, noise_files = _setup(profile)
    out = profile / "noisy_sets" / "test_libri_noisy"
    outputs = make_noisy_sets(str(manifest), str(out), noise_files, [-5, 0, 20], seed=1234)
    assert [s for s, _ in outputs] == [-5.0, 0.0, 20.0]

    rows = read_manifest(outputs[0][1])
    assert len(rows) == 3
    assert rows[0]["path"].startswith("noisy_sets/test_libri_noisy/snr_-5/")  # logical, works on Kaggle
    assert rows[0]["snr_db"] == "-5" and rows[0]["noise_type"] == "musan/a"
    assert rows[0]["text"] == "HELLO"

    # measured SNR of the written FLAC is the target (FLAC is 16-bit, so allow a little more)
    clean, _ = sf.read(str(profile / "librispeech" / "test-clean" / "u0.flac"), dtype="float32")
    for snr in (-5, 0, 20):
        mixed, _ = sf.read(str(out / f"snr_{snr}" / "1089-1-0000.flac"), dtype="float32")
        assert len(mixed) == len(clean)
        assert abs(measured_snr(torch.from_numpy(clean), torch.from_numpy(mixed)) - snr) < 0.2

    mixing = list(csv.DictReader((out / "mixing_list.csv").open()))
    assert len(mixing) == 3  # one noise choice per utterance, shared by all SNRs
    assert (out / "build_info.json").exists()


def test_rebuild_is_identical_and_write_once(profile):
    manifest, noise_files = _setup(profile)
    a = profile / "noisy_sets" / "a"
    b = profile / "noisy_sets" / "b"
    make_noisy_sets(str(manifest), str(a), noise_files, [5], seed=1234)
    make_noisy_sets(str(manifest), str(b), list(reversed(noise_files)), [5], seed=1234)
    for i in range(3):
        x, _ = sf.read(str(a / "snr_5" / f"1089-1-000{i}.flac"))
        y, _ = sf.read(str(b / "snr_5" / f"1089-1-000{i}.flac"))
        assert np.array_equal(x, y)
    with pytest.raises(FileExistsError):
        make_noisy_sets(str(manifest), str(a), noise_files, [5], seed=1234)
    make_noisy_sets(str(manifest), str(a), noise_files, [5], seed=1234, force=True)


def test_neg_noise(profile):
    _, noise_files = _setup(profile)
    manifest = make_neg_noise(str(profile / "noisy_sets" / "neg_noise"), noise_files, n=4, seed=1,
                              min_sec=0.2, max_sec=0.4)
    rows = read_manifest(manifest)
    assert len(rows) == 4
    assert all(r["text"] == "" and r["split"] == "neg_noise" for r in rows)
    assert all(0.2 <= r["duration"] <= 0.4 for r in rows)
    assert rows[0]["path"].startswith("noisy_sets/neg_noise/audio/")


def test_missing_audio_never_marks_build_complete(profile):
    manifest, files = _setup(profile)
    out = profile / "noisy_sets" / "broken"
    make_noisy_sets(str(manifest), str(out), files, [0])
    (profile / "librispeech" / "test-clean" / "u1.flac").unlink()
    with pytest.raises(FileNotFoundError, match="u1.flac"):
        make_noisy_sets(str(manifest), str(out), files, [0], force=True)
    assert not (out / "build_info.json").exists()
