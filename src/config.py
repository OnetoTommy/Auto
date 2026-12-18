"""Config loading, device selection and seeding."""
import platform
import random

import numpy as np
import torch
import yaml

DEFAULT_CONFIG = "config.yaml"


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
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
