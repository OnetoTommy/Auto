import csv
import json

import pytest
import torch

from src.evaluate_qc import (bootstrap_wer_ci, evaluate_manifest, false_record_proxy, main, resolve_set, score,
                             speaker_of, wer_cer)
from src.models import build_model
from src.prepare_data import write_manifest
from src.registry import read_registry
from tests.conftest import noise, tone, write_audio


def test_wer_cer_known_values():
    m = wer_cer(["HELLO WORLD", "ONE TWO"], ["HELLO WORLD", "ONE THREE"])
    assert m["wer"] == pytest.approx(1 / 4)
    assert m["cer"] == pytest.approx(4 / 18)  # TWO->THREE: W->H, O->R, +E, +E over 18 reference chars
    assert false_record_proxy(["HELLO", "   ", "NOISE", ""]) == 0.5


def test_score_neg_set_reports_only_proxy():
    rows = [{"reference": "", "hypothesis": h, "speaker": "x"} for h in ("", "UH", "", "")]
    assert score(rows) == {"n": 4, "false_record_proxy": 0.25}


def test_speaker_bootstrap():
    assert speaker_of({"id": "1089-134686-0000"}) == "1089"
    assert speaker_of({"id": "a", "speaker": "S001"}) == "S001"
    assert speaker_of({"id": "a", "speaker": "unknown"}) == "utt:a"
    refs = ["A B C D"] * 4 + ["A B C D"] * 4
    hyps = ["A B C D"] * 4 + ["A X C D"] * 4
    spk = ["s1"] * 4 + ["s2"] * 4
    low, high = bootstrap_wer_ci(refs, hyps, spk, 1000, seed=1)
    assert low == 0.0 and high == 0.25  # resampling 2 speakers: all-s1, mixed, or all-s2
    assert bootstrap_wer_ci(refs, hyps, spk, 1000, seed=1) == (low, high)


def test_evaluate_manifest_with_existing_hypotheses(tmp_path):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["id", "path", "duration", "text", "hypothesis"])
        w.writeheader()
        w.writerow({"id": "1", "path": "a.wav", "duration": 1, "text": "HELLO WORLD", "hypothesis": "HELLO WORLD"})
    m = evaluate_manifest(str(path))
    assert m["wer"] == 0 and m["cer"] == 0 and m["false_record_proxy"] == 1


def _tiny_checkpoint(path):
    feat = {"sample_rate": 16000, "n_mels": 80, "n_fft": 400, "win_length": 400, "hop_length": 160}
    model_cfg = {"hidden_size": 8, "num_layers": 1, "dropout": 0.0, "conv_frontend": True}
    torch.manual_seed(0)
    model = build_model("bilstm", model_cfg, 80)
    torch.save({"model_name": "bilstm", "model_config": model_cfg, "model_state": model.state_dict(),
                "config": {"features": feat, "data": {"seed": 42}}, "epoch": 1}, path)


def test_end_to_end_tiny_model(profile):
    noisy = profile / "noisy_sets" / "test_libri_noisy"
    for snr in ("-5", "5"):
        rows = []
        for i in range(3):
            write_audio(noisy / f"snr_{snr}" / f"{i}.flac", tone(0.4) + noise(0.4, 0.02, i))
            rows.append({"id": f"{1089 + i}-1-{i}", "path": f"noisy_sets/test_libri_noisy/snr_{snr}/{i}.flac",
                         "duration": 0.4, "text": "HELLO WORLD", "snr_db": snr})
        write_manifest(str(noisy / f"snr_{snr}" / "manifest.csv"), rows)
    write_audio(profile / "noisy_sets" / "neg_noise" / "audio" / "n.flac", noise(0.4))
    write_manifest(str(profile / "noisy_sets" / "neg_noise" / "manifest.csv"),
                   [{"id": "n", "path": "noisy_sets/neg_noise/audio/n.flac", "duration": 0.4, "text": ""}])
    (profile / "checkpoints_in").mkdir()
    _tiny_checkpoint(profile / "checkpoints_in" / "bilstm_best.pt")

    assert [s for s, _ in resolve_set("test_libri_noisy")] == ["-5", "5"]
    assert resolve_set("test_mivia_crf") == []

    main(["--model", "bilstm", "--sets", "test_libri_noisy", "neg_noise", "test_mivia_crf",
          "--device", "cpu", "--bootstrap", "50"])

    run = profile / "results" / "qc" / "bilstm_greedy"
    metrics = json.loads((run / "metrics.json").read_text())["results"]
    assert set(metrics) == {"test_libri_noisy", "neg_noise"}
    assert set(metrics["test_libri_noisy"]) == {"-5", "5"}
    m = metrics["test_libri_noisy"]["5"]
    assert m["n"] == 3 and 0 <= m["wer"] and m["rtf"] > 0 and m["wer_ci_low"] <= m["wer"] <= m["wer_ci_high"]
    assert set(metrics["neg_noise"]["none"]) >= {"n", "false_record_proxy"}
    assert (run / "predictions_test_libri_noisy.csv").exists()
    assert (profile / "results" / "qc" / "wer_vs_snr.png").exists()

    rows = read_registry(profile / "results" / "registry.csv")
    assert len(rows) == 3
    assert {(r["test_set"], r["snr_db"]) for r in rows} == {("test_libri_noisy", "-5"), ("test_libri_noisy", "5"),
                                                            ("neg_noise", "")}
    assert all(r["model"] == "bilstm" and r["decoder"] == "greedy" and r["git_commit"] for r in rows)

    from src.compare import registry_tables
    summary = registry_tables(str(profile / "results" / "registry.csv"), str(profile / "results" / "qc"))
    assert summary and (profile / "results" / "qc" / "registry_wer_vs_snr.png").exists()


def test_domain_lm_is_rejected():
    with pytest.raises(SystemExit):
        main(["--model", "bilstm", "--sets", "x", "--decoder", "beam", "--lm", "domain"])


def test_unknown_speakers_do_not_create_fake_confidence_intervals():
    rows = [{"reference": "HI", "hypothesis": "HI", "speaker": "unknown", "id": str(i)} for i in range(3)]
    metrics = score(rows)
    assert metrics["speakers"] == 0 and metrics["unknown_speaker_clips"] == 3
    assert metrics["wer_ci_status"] == "missing_speaker_ids"
    assert "wer_ci_low" not in metrics
    assert score([dict(rows[0], speaker="S1")])["wer_ci_status"] == "single_speaker"


def test_transcription_errors_propagate(profile, monkeypatch):
    (profile / "checkpoints_in").mkdir()
    _tiny_checkpoint(profile / "checkpoints_in" / "bilstm_best.pt")
    manifest = profile / "test.csv"
    manifest.touch()
    def fail(*args):
        raise ValueError("decoder failed")
    monkeypatch.setattr("src.evaluate_qc.transcribe_manifest", fail)
    with pytest.raises(ValueError, match="decoder failed"):
        main(["--model", "bilstm", "--sets", str(manifest), "--device", "cpu"])
