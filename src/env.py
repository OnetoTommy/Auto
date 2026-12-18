"""Environment-specific path resolution for local and Kaggle runs."""
import os
from pathlib import Path
from typing import Dict, Optional

import yaml


def find_profile(env: Optional[str] = None) -> str:
    if env:
        return env
    if os.environ.get("ECHONET_ENV"):
        return os.environ["ECHONET_ENV"]
    if os.path.isdir("/kaggle/working"):
        return "kaggle"
    return "local"


def load_profile(env: Optional[str] = None) -> Dict:
    name = find_profile(env)
    path = Path("configs/env") / f"{name}.yaml"
    if not path.exists():
        path = Path(__file__).resolve().parent.parent / path
    if not path.exists():
        raise FileNotFoundError(f"Environment profile not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    cfg["name"] = name
    return cfg


def resolve_dataset_slug(dataset_name: str, env: Optional[str] = None,
                        input_root: Optional[Path] = None) -> Path:
    """Resolve a root's configured Kaggle slug and append its subpath."""
    cfg = load_profile(env)
    roots = cfg.get("roots", {})
    if dataset_name not in roots:
        raise KeyError(f"Unknown environment root: {dataset_name}")

    spec = roots[dataset_name]
    if isinstance(spec, str):
        if spec.startswith("/"):
            return Path(spec)
        return Path.cwd() / spec

    slug = spec["slug"]
    subpath = spec.get("subpath", "")
    input_root = input_root or Path("/kaggle/input")
    if not input_root.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_name}' (slug {slug}) is not mounted; "
            f"{input_root} does not exist"
        )

    matches = sorted({p for p in input_root.rglob(slug) if p.is_dir()})
    if len(matches) == 0:
        top = ", ".join(p.name for p in sorted(input_root.iterdir())) or "(empty)"
        raise FileNotFoundError(
            f"Dataset slug '{slug}' not found under {input_root}. "
            f"Mounted top-level entries: {top}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Dataset slug '{slug}' is ambiguous; found {len(matches)} matches: "
            + ", ".join(str(p) for p in matches)
        )

    root = matches[0]
    if subpath:
        root = root / subpath
        if not root.exists():
            raise FileNotFoundError(f"Dataset subpath not found: {root}")
    return root


def resolve_path(logical_path: str, env: Optional[str] = None) -> Path:
    """Resolve <root_name>/<relative path>, including Kaggle dataset slugs."""
    path = Path(logical_path)
    if len(path.parts) == 0:
        raise ValueError("Empty path")
    if path.is_absolute():
        return path

    cfg = load_profile(env)
    root_name = path.parts[0]
    remaining = path.parts[1:]
    roots = cfg.get("roots", {})
    if root_name in roots:
        spec = roots[root_name]
        if isinstance(spec, str):
            return Path(spec).joinpath(*remaining)
        return resolve_dataset_slug(root_name, env).joinpath(*remaining)
    if root_name in cfg.get("dataset_slugs", {}):
        return resolve_dataset_slug(root_name, env).joinpath(*remaining)
    return Path.cwd() / path
