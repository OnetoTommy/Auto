"""Pick the language-model file and alpha / beta for beam-search decoding.

Order of precedence: command-line values > tuned values in results/<model>_lm_params.json
(written by python -m src.tune_lm) > the `decoding` section of config.yaml.
"""
import json
import os

from .decode import BeamSearchDecoder
from .prepare_lm import LM_FILES, lm_path

DEFAULTS = {"beam_width": 50, "lm": "medium", "alpha": 0.5, "beta": 1.0, "num_workers": 2}


def tuned_params_path(results_dir: str, model_name: str) -> str:
    return os.path.join(results_dir, f"{model_name}_lm_params.json")


def resolve_decoding(cfg, model_name, results_dir, lm=None, alpha=None, beta=None, beam_width=None, use_tuned=True):
    """Returns a dict: lm_path (or None), alpha, beta, beam_width, num_workers, source."""
    d = {**DEFAULTS, **cfg.get("decoding", {})}
    source = "config.yaml"
    tuned = tuned_params_path(results_dir, model_name)
    if use_tuned and os.path.exists(tuned):
        with open(tuned, encoding="utf-8") as f:
            t = json.load(f)
        d.update(alpha=t["alpha"], beta=t["beta"])
        source = tuned
    if alpha is not None or beta is not None:
        source = "command line"
    d["alpha"] = d["alpha"] if alpha is None else alpha
    d["beta"] = d["beta"] if beta is None else beta
    d["beam_width"] = d["beam_width"] if beam_width is None else beam_width

    lm = d["lm"] if lm is None else lm
    if lm in (None, "none"):
        path = None
    elif lm in LM_FILES:
        path = lm_path(cfg["data"]["root"], lm)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Language model not found at {path}. Download it with: python -m src.prepare_lm "
                                    f"--size {lm} --data-root {cfg['data']['root']}  (or pass --lm none)")
    else:
        path = lm  # an explicit .arpa / .bin path
    d["lm_path"], d["source"] = path, source
    return d


def build_beam_decoder(settings: dict) -> BeamSearchDecoder:
    return BeamSearchDecoder(settings["lm_path"], settings["alpha"], settings["beta"], settings["beam_width"])
