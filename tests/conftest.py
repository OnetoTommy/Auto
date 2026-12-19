"""Shared fixtures: a temporary local environment profile and tiny synthetic audio (no datasets needed)."""
import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def profile(tmp_path, monkeypatch):
    """Point every logical root at tmp_path/<root> and work at tmp_path/results."""
    roots = {name: str(tmp_path / name) for name in
             ("librispeech", "musan", "rirs_raw", "mivia_raw", "noise", "rir", "mivia", "noisy_sets",
              "checkpoints_in", "manifests")}
    cfg = {"name": "local", "roots": roots, "write_roots": {}, "work": str(tmp_path / "results")}
    monkeypatch.setattr("src.env.load_profile", lambda env=None: {**cfg, "roots": dict(roots)})
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_audio(path, samples, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(samples, dtype=np.float32), sr)
    return path


def tone(seconds=0.5, freq=220.0, amp=0.1, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def noise(seconds=1.0, amp=0.1, seed=0, sr=16000):
    return np.random.default_rng(seed).normal(0, amp, int(seconds * sr))
