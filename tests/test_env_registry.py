import csv
import json

import pytest

from src.config import load_config
from src.env import find_profile, output_root, resolve_dataset_slug, resolve_path, to_logical
from src.registry import FIELDS, append_registry, import_rows, read_registry


def test_default_config_resolves_from_anywhere(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_config()["data"]["train_subset"] == "train-clean-100"
    assert load_config("config.yaml")["data"]["train_subset"] == "train-clean-100"  # old EchoNet name
    assert load_config("config_wav2vec2.yaml")["features"]["type"] == "waveform"


def test_both_profiles_load():
    from src.env import load_profile
    for name in ("local", "kaggle"):
        cfg = load_profile(name)
        assert {"noise", "rir", "mivia", "noisy_sets", "checkpoints_in", "librispeech"} <= set(cfg["roots"])
        assert cfg["work"]


def test_profile_selection(monkeypatch):
    monkeypatch.delenv("ECHONET_ENV", raising=False)
    assert find_profile("kaggle") == "kaggle"
    monkeypatch.setenv("ECHONET_ENV", "kaggle")
    assert find_profile() == "kaggle"


def _kaggle(monkeypatch, tmp_path, roots, write_roots=None):
    monkeypatch.setattr("src.env.load_profile", lambda env=None: {
        "name": "kaggle", "roots": roots, "write_roots": write_roots or {}, "work": str(tmp_path / "work")})


def test_slug_resolves_verified_mount_layout(monkeypatch, tmp_path):
    mounted = tmp_path / "datasets" / "nhattruongdev" / "musan-noise" / "musan" / "noise"
    mounted.mkdir(parents=True)
    _kaggle(monkeypatch, tmp_path, {"musan": {"slug": "musan-noise", "subpath": "musan"}})
    assert resolve_dataset_slug("musan", input_root=tmp_path) == mounted.parent


def test_slug_errors_are_clear(monkeypatch, tmp_path):
    (tmp_path / "a" / "dup").mkdir(parents=True)
    (tmp_path / "b" / "dup").mkdir(parents=True)
    _kaggle(monkeypatch, tmp_path, {"x": {"slug": "missing"}, "y": {"slug": "dup"}})
    with pytest.raises(FileNotFoundError, match="Mounted top-level entries: a, b"):
        resolve_dataset_slug("x", input_root=tmp_path)
    with pytest.raises(RuntimeError, match="ambiguous"):
        resolve_dataset_slug("y", input_root=tmp_path)


def test_write_roots_and_logical_paths(monkeypatch, tmp_path):
    _kaggle(monkeypatch, tmp_path, {"noisy_sets": {"slug": "echonet-qc-noisy-sets"}},
            {"noisy_sets": str(tmp_path / "work" / "noisy")})
    assert output_root("noisy_sets") == tmp_path / "work" / "noisy"
    assert output_root("other") == tmp_path / "work" / "other"
    built = tmp_path / "work" / "noisy" / "s" / "a.flac"
    built.parent.mkdir(parents=True)
    built.touch()
    assert to_logical(built, "noisy_sets") == "noisy_sets/s/a.flac"
    assert resolve_path("noisy_sets/s/a.flac") == built  # read back before the dataset is published
    assert to_logical(tmp_path / "elsewhere.flac", "noisy_sets") == str((tmp_path / "elsewhere.flac").resolve())


def test_registry_append_migrate_import(tmp_path):
    path = tmp_path / "registry.csv"
    path.write_text("date,git_commit,config_hash,checkpoint,seed,test_set,snr_db,metrics\n"
                    "2026-01-01,abc,,c.pt,1,old_set,,{}\n", encoding="utf-8")  # V1.1 draft header
    append_registry({"test_set": "test_libri_noisy", "snr_db": "5", "seed": 1234, "model": "bilstm",
                     "metrics": {"wer": 0.2, "cer": 0.1, "n": 10}}, str(path))
    rows = read_registry(path)
    assert [r["test_set"] for r in rows] == ["old_set", "test_libri_noisy"]
    assert rows[1]["wer"] == "0.2" and json.loads(rows[1]["metrics"])["n"] == 10
    with path.open() as h:
        assert next(csv.reader(h))[:len(FIELDS)] == FIELDS

    run = tmp_path / "runs" / "x"
    run.mkdir(parents=True)
    other = run / "registry.csv"
    append_registry({"date": "2026-12-18", "git_commit": "def", "test_set": "neg_noise",
                     "metrics": {"false_record_proxy": 0.1}}, str(other))
    assert import_rows([str(tmp_path / "runs")], str(path)) == 1
    assert import_rows([str(tmp_path / "runs")], str(path)) == 0  # no duplicates
    assert read_registry(path)[-1]["false_record_proxy"] == "0.1"


def test_slug_search_runs_once(monkeypatch, tmp_path):
    (tmp_path / "datasets" / "o" / "librispeech-clean" / "LibriSpeech").mkdir(parents=True)
    _kaggle(monkeypatch, tmp_path, {"librispeech": {"slug": "librispeech-clean", "subpath": "LibriSpeech"}})
    calls = []
    real = type(tmp_path).rglob
    monkeypatch.setattr(type(tmp_path), "rglob", lambda self, pat: calls.append(pat) or real(self, pat))
    for _ in range(50):
        resolve_dataset_slug("librispeech", input_root=tmp_path)
    assert len(calls) == 1


def test_generated_paths_skip_input_search(monkeypatch, tmp_path):
    work = tmp_path / "work" / "noisy"
    _kaggle(monkeypatch, tmp_path, {"noisy_sets": {"slug": "unpublished"}}, {"noisy_sets": str(work)})
    monkeypatch.setattr("src.env.root_dir", lambda *args: pytest.fail("unexpected input search"))
    assert to_logical(work / "set" / "clip.flac", "noisy_sets") == "noisy_sets/set/clip.flac"
