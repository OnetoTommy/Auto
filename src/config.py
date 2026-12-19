"""Config loading, device selection and seeding."""
import platform
import random

import numpy as np
import torch
import yaml
from pathlib import Path

DEFAULT_CONFIG = "configs/config.yaml"


def find_config(path: str = DEFAULT_CONFIG) -> Path:
    """Resolve a config name: as given, relative to the repo root, or under configs/.

    The original EchoNet kept config.yaml at the repo root, so old commands such as
    ``--config config.yaml`` or ``--config config_wav2vec2.yaml`` resolve to configs/<name>.
    """
    config_path = Path(path)
    if config_path.is_absolute() or config_path.exists():
        return config_path
    repo = Path(__file__).resolve().parent.parent
    for candidate in (repo / config_path, repo / "configs" / config_path.name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Config not found: {path} (also looked in {repo} and {repo / 'configs'})")


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    with find_config(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(name: str = "auto") -> torch.device:
    """Pick a device. 'auto' prefers CUDA, then Apple Silicon MPS, then CPU."""
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    # MPS is only used automatically on Apple Silicon; on Intel Macs it is unreliable for LSTMs.
    if mps is not None and mps.is_available() and platform.machine() == "arm64":
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
