import csv

import numpy as np
import soundfile as sf

from src.make_noisy_sets import make_noisy_sets


def test_make_fixed_noisy_sets(tmp_path):
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    speech_path = tmp_path / "speech.flac"
    sf.write(str(speech_path), np.zeros(1600, dtype=np.float32), 16000, format="FLAC")
    noise_path = tmp_path / "noise.wav"
    sf.write(str(noise_path), np.random.default_rng(1).normal(0, 0.1, 1600).astype(np.float32), 16000)
    manifest = manifest_dir / "test.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "path", "duration", "text"])
        writer.writeheader()
        writer.writerow({"id": "1", "path": str(speech_path), "duration": 0.1, "text": "HELLO"})

    outputs = make_noisy_sets(str(manifest), str(tmp_path / "out"), [str(noise_path)], [5.0], 1234)
    assert len(outputs) == 1
    snr, output_manifest = outputs[0]
    assert snr == 5
    with open(output_manifest, "r", newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["snr_db"] == "5.0"
