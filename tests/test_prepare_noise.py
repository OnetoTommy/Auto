import csv

import numpy as np
import soundfile as sf

import src.prepare_noise as prepare_noise
from tests.conftest import noise, write_audio


def _rows(path):
    with open(path, newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def test_musan_only_noise_categories_and_layout(profile):
    musan = profile / "musan" / "noise"
    for category in ("free-sound", "sound-bible", "speech"):
        for i in range(5):
            write_audio(musan / category / f"{category}-{i}.wav", noise(0.2, seed=i), sr=8000)
    split_file = profile / "noise" / "noise_splits.csv"
    rows = prepare_noise.prepare_musan(profile / "noise", split_file, seed=1)
    assert len(rows) == 10
    assert {r["category"] for r in rows} == {"free-sound", "sound-bible"}
    assert all(r["path"].startswith(f"musan/{r['category']}/") for r in rows)
    data, sr = sf.read(str(profile / "noise" / rows[0]["path"]))
    assert sr == 16000 and data.ndim == 1


def test_splits_are_disjoint_deterministic_and_not_duplicated(profile):
    src = profile / "raw_mimii"
    for i in range(10):
        write_audio(src / "fan" / f"{i}.wav", noise(0.1, seed=i))
    split_file = profile / "noise" / "noise_splits.csv"
    first = prepare_noise.prepare_noise_dir(src, "mimii", profile / "noise", split_file, seed=3)
    again = prepare_noise.prepare_noise_dir(src, "mimii", profile / "noise", split_file, seed=3)
    assert first == again
    rows = _rows(split_file)
    assert len(rows) == 10  # re-running replaces the source's rows
    by_split = {s: {r["path"] for r in rows if r["split"] == s} for s in ("train", "dev", "test")}
    assert all(by_split.values())
    assert not (by_split["train"] & by_split["test"]) and not (by_split["train"] & by_split["dev"])
    assert len(by_split["test"]) == 2 and len(by_split["dev"]) == 1


def test_forced_split_keeps_other_sources(profile):
    split_file = profile / "noise" / "noise_splits.csv"
    for name in ("a", "b"):
        write_audio(profile / "src_mimii" / "fan" / f"{name}.wav", noise(0.1))
        write_audio(profile / "src_plant" / f"{name}.wav", noise(0.1))
    prepare_noise.prepare_noise_dir(profile / "src_mimii", "mimii", profile / "noise", split_file)
    prepare_noise.prepare_noise_dir(profile / "src_plant", "plant", profile / "noise", split_file, split="test")
    rows = _rows(split_file)
    assert {r["split"] for r in rows if r["source"] == "plant"} == {"test"}
    assert {r["source"] for r in rows} == {"mimii", "plant"}


def test_assign_splits_small_sets():
    assert set(prepare_noise.assign_splits(["x"], 1).values()) == {"train"}
    assert sorted(prepare_noise.assign_splits(["x", "y"], 1).values()) == ["test", "train"]
    assert sorted(prepare_noise.assign_splits(["x", "y", "z"], 1).values()) == ["dev", "test", "train"]


def test_rirs_first_channel(profile):
    raw = profile / "rirs_raw"
    stereo = np.stack([np.r_[np.zeros(5), 1.0, np.zeros(100)], np.zeros(106)], axis=1)
    (raw / "real_rirs_isotropic_noises").mkdir(parents=True)
    sf.write(str(raw / "real_rirs_isotropic_noises" / "RVB_rir_1.wav"), stereo, 16000)
    sf.write(str(raw / "real_rirs_isotropic_noises" / "RVB_noise_1.wav"), stereo, 16000)
    count = prepare_noise.prepare_rirs(profile / "rir", raw_root=raw)
    assert count == 1
    data, _ = sf.read(str(profile / "rir" / "real" / "RVB_rir_1.wav"))
    assert data.ndim == 1 and abs(data.max()) > 0.5


def test_download_extracts_into_write_root(monkeypatch, tmp_path):
    """Kaggle: rirs_raw exists only in write_roots; the download must land there, not in the cwd."""
    import zipfile

    raw = tmp_path / "work" / "raw" / "RIRS_NOISES"
    monkeypatch.setattr("src.env.load_profile", lambda env=None: {
        "name": "kaggle", "roots": {}, "write_roots": {"rirs_raw": str(raw)}, "work": str(tmp_path / "work")})
    monkeypatch.chdir(tmp_path)

    def fake_download(url, dest):
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("RIRS_NOISES/real_rirs_isotropic_noises/x_rir.wav", b"")

    monkeypatch.setattr("src.prepare_data._download", fake_download)
    monkeypatch.setattr(prepare_noise, "remote_size", lambda url: None)
    assert prepare_noise.download("rirs", assume_yes=True)
    assert (raw / "real_rirs_isotropic_noises" / "x_rir.wav").exists()
    assert not (tmp_path / "RIRS_NOISES").exists()
