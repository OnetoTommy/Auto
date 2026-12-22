"""Environment profiles (configs/env/<name>.yaml) and logical path resolution.

A logical path is ``<root_name>/<relative path>``, e.g. ``librispeech/test-clean/...`` or
``noisy_sets/test_libri_noisy/snr_5/1089-134686-0000.flac``. Manifests store logical paths so the
same file works locally and on Kaggle. Roots come in two kinds:

- ``roots``: where data is read from. Locally a directory (relative to the repo / cwd);
  on Kaggle ``{slug, subpath}``, searched recursively under /kaggle/input (read-only).
- ``write_roots`` (optional): where a root is written when it is being built. On Kaggle inputs are
  read-only, so e.g. ``noisy_sets`` is written to /kaggle/working/noisy and later published as a
  dataset. Locally a root is read and written in the same place.

The profile is chosen by ``--env``, then ``$ECHONET_ENV``, then auto-detected (Kaggle if
/kaggle/working exists), else ``local``.
"""
import copy
import os
from pathlib import Path
from typing import Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_INPUT = Path("/kaggle/input")
_SLUG_CACHE: Dict[tuple, list] = {}
_PROFILE_CACHE: Dict[tuple, Dict] = {}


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
        path = REPO_ROOT / "configs" / "env" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Environment profile not found: {path}")
    key = (str(path.resolve()), path.stat().st_mtime)
    if key not in _PROFILE_CACHE:
        with path.open("r", encoding="utf-8") as handle:
            _PROFILE_CACHE[key] = yaml.safe_load(handle) or {}
    cfg = copy.deepcopy(_PROFILE_CACHE[key])
    cfg["name"] = name
    cfg.setdefault("roots", {})
    cfg.setdefault("write_roots", {})
    return cfg


def _local_dir(spec: str) -> Path:
    path = Path(spec)
    return path if path.is_absolute() else Path.cwd() / path


def resolve_dataset_slug(dataset_name: str, env: Optional[str] = None,
                         input_root: Optional[Path] = None) -> Path:
    """Resolve a root's directory; for ``{slug, subpath}`` roots search ``input_root`` recursively."""
    cfg = load_profile(env)
    roots = cfg.get("roots", {})
    if dataset_name not in roots:
        raise KeyError(f"Unknown environment root: {dataset_name}")

    spec = roots[dataset_name]
    if isinstance(spec, str):
        return _local_dir(spec)

    slug = spec["slug"]
    subpath = spec.get("subpath", "") or ""
    input_root = Path(input_root) if input_root else KAGGLE_INPUT
    if not input_root.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_name}' (slug {slug}) is not mounted; {input_root} does not exist"
        )

    key = (slug, str(input_root))
    if key not in _SLUG_CACHE:  # the recursive search walks every mounted file: do it once per process
        _SLUG_CACHE[key] = sorted({p for p in input_root.rglob(slug) if p.is_dir()})
    matches = _SLUG_CACHE[key]
    if not matches:
        top = ", ".join(p.name for p in sorted(input_root.iterdir())) or "(empty)"
        raise FileNotFoundError(
            f"Dataset slug '{slug}' not found under {input_root}. Mounted top-level entries: {top}. "
            f"Add the dataset as an input of the kernel (kernel-metadata.json dataset_sources)."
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


def root_dir(name: str, env: Optional[str] = None) -> Path:
    """Directory a root is read from."""
    return resolve_dataset_slug(name, env)


def output_root(name: str, env: Optional[str] = None) -> Path:
    """Directory a root is written to when it is built (``write_roots`` or the local read root)."""
    cfg = load_profile(env)
    if name in cfg["write_roots"]:
        return _local_dir(str(cfg["write_roots"][name]))
    spec = cfg["roots"].get(name)
    if isinstance(spec, str):
        return _local_dir(spec)
    work = cfg.get("work")
    if not work:
        raise KeyError(f"No writable location for root '{name}' in profile '{cfg['name']}'")
    return _local_dir(str(work)) / name


def work_dir(env: Optional[str] = None) -> Path:
    """Where results, registry rows and logs go (``work`` in the profile)."""
    return _local_dir(str(load_profile(env).get("work", "results")))


def resolve_path(logical_path: str, env: Optional[str] = None) -> Path:
    """Resolve ``<root_name>/<relative path>``. Absolute paths are returned unchanged.

    A root that is being built (``write_roots``) is preferred when the file exists there, so
    manifests written in the same Kaggle session can be read back before the dataset is published.
    Unknown first components resolve relative to the current directory.
    """
    path = Path(logical_path)
    if len(path.parts) == 0:
        raise ValueError("Empty path")
    if path.is_absolute():
        return path

    cfg = load_profile(env)
    root_name, remaining = path.parts[0], path.parts[1:]
    if root_name in cfg["write_roots"]:
        candidate = _local_dir(str(cfg["write_roots"][root_name])).joinpath(*remaining)
        if candidate.exists():
            return candidate
    if root_name in cfg["roots"]:
        return resolve_dataset_slug(root_name, env).joinpath(*remaining)
    return Path.cwd() / path


def to_logical(path, root_name: str, env: Optional[str] = None) -> str:
    """Express a file inside root ``root_name`` (its write or read location) as a logical path.

    Falls back to the absolute path when the file is outside the root.
    """
    path = Path(path).resolve()
    # Files just written under work need no search through mounted inputs.
    for resolve_root in (output_root, root_dir):
        try:
            base = resolve_root(root_name, env).resolve()
            rel = path.relative_to(base)
        except (KeyError, FileNotFoundError, RuntimeError, ValueError):
            continue
        return "/".join((root_name,) + rel.parts)
    return str(path)
