import csv
import json

from src.env import find_profile, resolve_dataset_slug, resolve_path
from src.registry import append_registry
from src.config import load_config


def test_default_config_resolves_from_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg["data"]["train_subset"] == "train-clean-100"


def test_profile_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv("ECHONET_ENV", raising=False)
    assert find_profile("local") == "local"


def test_musan_slug_resolves_verified_mount_layout(monkeypatch, tmp_path):
    input_root = tmp_root = tmp_path
    mounted = tmp_root / "datasets" / "nhattruongdev" / "musan-noise" / "musan" / "noise"
    mounted.mkdir(parents=True)
    monkeypatch.setattr(
        "src.env.load_profile",
        lambda env=None: {
            "name": "kaggle",
            "roots": {
                "musan": {"owner": "nhattruongdev", "slug": "musan-noise", "subpath": "musan"},
                "librispeech": {"owner": "victorling", "slug": "librispeech-clean", "subpath": "LibriSpeech"},
            },
        },
    )
    resolved = resolve_dataset_slug("musan", "kaggle", input_root=input_root)
    assert resolved == tmp_root / "datasets" / "nhattruongdev" / "musan-noise" / "musan"


def test_librispeech_slug_resolves_subpath(monkeypatch, tmp_path):
    mounted = tmp_path / "datasets" / "victorling" / "librispeech-clean" / "LibriSpeech"
    mounted.mkdir(parents=True)
    monkeypatch.setattr(
        "src.env.load_profile",
        lambda env=None: {
            "name": "kaggle",
            "roots": {
                "librispeech": {
                    "owner": "victorling",
                    "slug": "librispeech-clean",
                    "subpath": "LibriSpeech",
                },
            },
        },
    )
    resolved = resolve_dataset_slug("librispeech", "kaggle", input_root=tmp_path)
    assert resolved == mounted


def test_registry_append(tmp_path):
    path = tmp_path / "registry.csv"
    append_registry({"test_set": "test_libri_noisy", "snr_db": "5",
                     "seed": 1234, "metrics": {"wer": 0.2}}, str(path))
    with path.open("r", newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["test_set"] == "test_libri_noisy"
    assert json.loads(row["metrics"])["wer"] == 0.2
