import json

import pytest

from src.baselines.whisper_eval import SNRS, evaluate, normalize, paired
from src.prepare_data import write_manifest
from tests.conftest import tone, write_audio


def test_whisper_paired_scoring(profile):
    pytest.importorskip("num2words")
    assert normalize("2.05, 1,200!") == "TWO POINT ZERO FIVE ONE THOUSAND TWO HUNDRED"
    root = profile / "noisy_sets/test_libri_noisy"
    root.mkdir(parents=True)
    (root / "build_info.json").write_text(json.dumps(dict(utterances=2, missing_audio=0)))
    rows = []
    for i in (1, 2):
        path = f"librispeech/{i}.flac"
        write_audio(profile / path, tone())
        rows.append(dict(id=f"{i}-1-1", path=path, duration=0.5, text="TWO DENTS"))
    write_manifest(str(profile / "manifests/test-clean.csv"), rows)
    for label in SNRS[1:]:
        manifest = root / f"snr_{label}/manifest.csv"
        write_manifest(str(manifest), rows[::-1])
    sets = paired("local", 1)
    assert all([r["id"] for r in clips] == ["1-1-1"] for clips in sets.values())

    class FakeWhisper:
        def transcribe(self, audio, **kwargs):
            assert kwargs["language"] == "en" and not kwargs["fp16"]
            return {"text": "2 scratches."}

    out = profile / "qc"
    results = evaluate(FakeWhisper(), sets, "local", out, False)
    assert len(results) == 6 and all(m["wer"] == 0.5 for m in results.values())
    assert (out / "wer_vs_snr.png").exists()
    assert len(list(out.glob("predictions_*.csv"))) == 6
    rows[0]["text"] = "WRONG"
    write_manifest(str(manifest), rows)
    with pytest.raises(ValueError, match="Mismatched"):
        paired("local", 1)
