import csv

import numpy as np
import soundfile as sf

import src.prepare_noise as prepare_noise


def test_prepare_musan_noise_only_free_sound_and_sound_bible(monkeypatch, tmp_path):
    musan_noise = tmp_path / "musan" / "noise"
    for category in ("free-sound", "sound-bible", "speech"):
        category_dir = musan_noise / category
        category_dir.mkdir(parents=True)
        sf.write(
            str(category_dir / f"{category}.wav"),
            np.zeros(1600, dtype=np.float32),
            16000,
        )

    monkeypatch.setattr(prepare_noise, "resolve_path", lambda logical, env=None: musan_noise)

    out_root = tmp_path / "prepared"
    split_file = tmp_path / "noise_splits.csv"
    count = prepare_noise.prepare_musan_noise(
        str(out_root), str(split_file), "train", env="kaggle"
    )

    assert count == 2
    with split_file.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["source"] for row in rows} == {"musan"}
    assert {row["category"] for row in rows} == {"free-sound", "sound-bible"}
