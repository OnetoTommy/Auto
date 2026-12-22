"""Prepare 16 kHz mono noise and RIR files and the fixed noise split file (README sections 5.1, 10).

Usage:
    python -m src.prepare_noise                          # MUSAN noise from the profile's musan root
    python -m src.prepare_noise --download musan rirs    # download first (shows sizes, asks before downloading)
    python -m src.prepare_noise --sources rirs           # RIRs only
    python -m src.prepare_noise --dir /path/plant_wavs --source-name plant --split test   # test-only noise
    python -m src.prepare_noise --max-per-category 50    # small subset for local development

Output (``noise`` and ``rir`` roots of the environment profile):
    <noise>/<source>/<category>/*.wav       16 kHz mono PCM-16
    <noise>/noise_splits.csv                path, source, category, split   (path relative to <noise>)
    <rir>/<subset>/*.wav                    16 kHz mono RIRs (training only, no split)

Split assignment is fixed and per file: within every (source, category) the files are sorted, shuffled
with --seed and cut 70 / 10 / 20 into train / dev / test, so no noise file is used both for training
and for testing. A directory passed with --split (e.g. plant recordings) goes entirely to that split.
Re-running a source replaces its rows instead of appending duplicates.

Sources without a direct download link (MIMII / MIMII DUE, recorded plant noise) are added with --dir
after downloading them manually; MIVIA industrial noise is added by src.prepare_external.
"""
import argparse
import csv
import random
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import soundfile as sf

from .env import output_root, resolve_path
from .noise_aug import SAMPLE_RATE, load_mono

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg"}
SPLIT_FIELDS = ["path", "source", "category", "split"]
DEFAULT_RATIOS = (0.7, 0.1, 0.2)

DOWNLOADS = {
    "musan": {
        "url": "https://www.openslr.org/resources/17/musan.tar.gz",
        "approx": "about 11 GB (only musan/noise, about 1 GB, is extracted)",
        "root": "musan",
    },
    "rirs": {
        "url": "https://www.openslr.org/resources/28/rirs_noises.zip",
        "approx": "about 1.3 GB",
        "root": "rirs_raw",
    },
}
MANUAL = {
    "mimii": "MIMII / MIMII DUE (Zenodo, Hitachi): download the machine-noise archives manually, check each "
             "version's license (MIMII DG is CC BY-NC-SA 4.0), extract, then run\n"
             "  python -m src.prepare_noise --dir <extracted dir> --source-name mimii",
    "plant": "Recorded plant noise (own data, plant permission required; machine noise only): run\n"
             "  python -m src.prepare_noise --dir <wav dir> --source-name plant --split test",
}


# ---------------------------------------------------------------------------------------------
# Split file
# ---------------------------------------------------------------------------------------------

def assign_splits(paths: Sequence[str], seed: int, ratios=DEFAULT_RATIOS) -> Dict[str, str]:
    """Deterministic per-file split. Every split gets at least one file once there are >= 3 files."""
    ordered = sorted(paths)
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    n_test = max(1, round(n * ratios[2])) if n >= 3 else (1 if n == 2 else 0)
    n_dev = max(1, round(n * ratios[1])) if n >= 3 else 0
    out = {}
    for i, path in enumerate(ordered):
        out[path] = "test" if i < n_test else ("dev" if i < n_test + n_dev else "train")
    return out


def read_split_file(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def update_split_file(path: Path, rows: List[Dict], replace_sources: Iterable[str]) -> List[Dict]:
    """Replace every row of ``replace_sources`` with ``rows``; keep other sources. Sorted output."""
    replace = set(replace_sources)
    kept = [r for r in read_split_file(path) if r.get("source") not in replace]
    merged = sorted(kept + rows, key=lambda r: r["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in SPLIT_FIELDS} for r in merged)
    tmp.replace(path)
    return merged


# ---------------------------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------------------------

def convert(input_path: Path, output_path: Path, channel: Optional[int] = None) -> bool:
    """Write a 16 kHz mono PCM-16 copy; skip empty/silent files. Existing outputs are kept."""
    if output_path.exists():
        return True
    wav = load_mono(str(input_path), channel=channel)
    if wav.numel() == 0 or float(wav.abs().max()) <= 1e-6:
        return False
    peak = float(wav.abs().max())
    if peak > 0.999:
        wav = wav * (0.999 / peak)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), wav.numpy(), SAMPLE_RATE, subtype="PCM_16")
    return True


def collect(source_dir: Path, max_per_category: Optional[int], seed: int,
            category_depth: int = 1) -> Dict[str, List[Path]]:
    """Audio files grouped by category (first ``category_depth`` sub-directories, else 'misc')."""
    groups: Dict[str, List[Path]] = {}
    for path in sorted(source_dir.rglob("*")):
        if path.suffix.lower() not in AUDIO_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        category = "/".join(rel.parts[:category_depth]) if len(rel.parts) > category_depth else "misc"
        groups.setdefault(category, []).append(path)
    if max_per_category:
        for category, files in groups.items():
            files = list(files)
            random.Random(f"{seed}:{category}").shuffle(files)
            groups[category] = sorted(files[:max_per_category])
    return groups


def prepare_noise_dir(source_dir, source_name: str, noise_root, split_file, seed: int = 1234,
                      split: Optional[str] = None, max_per_category: Optional[int] = None,
                      categories: Optional[Sequence[str]] = None) -> List[Dict]:
    """Convert one noise source to <noise_root>/<source_name>/<category>/ and update the split file."""
    source_dir, noise_root, split_file = Path(source_dir), Path(noise_root), Path(split_file)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Noise source not found: {source_dir}")
    groups = collect(source_dir, max_per_category, seed)
    if categories:
        groups = {c: f for c, f in groups.items() if c in set(categories)}
        missing = set(categories) - set(groups)
        if missing:
            raise FileNotFoundError(f"Categories not found under {source_dir}: {sorted(missing)}")

    rows = []
    for category, files in sorted(groups.items()):
        rel_of = {str(f): f.relative_to(source_dir / category) if category != "misc" else f.relative_to(source_dir)
                  for f in files}
        splits = {k: split for k in rel_of} if split else assign_splits(list(rel_of), f"{seed}:{source_name}:{category}")
        for key, rel in rel_of.items():
            out_rel = Path(source_name) / category / rel.with_suffix(".wav")
            if not convert(Path(key), noise_root / out_rel):
                continue
            rows.append({"path": out_rel.as_posix(), "source": source_name, "category": category,
                         "split": splits[key]})
    update_split_file(split_file, rows, [source_name])
    return rows


def prepare_musan(noise_root, split_file, seed=1234, max_per_category=None, env=None,
                  musan_root: Optional[Path] = None) -> List[Dict]:
    """MUSAN noise/free-sound and noise/sound-bible (MUSAN speech and music are not used)."""
    musan_noise = Path(musan_root) if musan_root else resolve_path("musan/noise", env)
    if not musan_noise.exists():
        raise FileNotFoundError(
            f"MUSAN noise not found at {musan_noise}. Run with --download musan, mount "
            f"nhattruongdev/musan-noise on Kaggle, or set roots.musan in configs/env/<env>.yaml."
        )
    return prepare_noise_dir(musan_noise, "musan", noise_root, split_file, seed,
                             max_per_category=max_per_category, categories=["free-sound", "sound-bible"])


def prepare_rirs(rir_root, raw_root: Optional[Path] = None, env=None, max_files: Optional[int] = None,
                 seed: int = 1234) -> int:
    """Real RIRs plus simulated large-room RIRs from OpenSLR 28 (first channel only)."""
    raw = Path(raw_root) if raw_root else resolve_path("rirs_raw", env)
    if not raw.exists():
        raise FileNotFoundError(f"RIRS_NOISES not found at {raw}. Run with --download rirs.")
    real = [p for p in sorted((raw / "real_rirs_isotropic_noises").glob("*.wav")) if "noise" not in p.name.lower()]
    large = sorted((raw / "simulated_rirs" / "largeroom").rglob("*.wav"))
    groups = {"real": real, "simulated_largeroom": large}
    count = 0
    for subset, files in groups.items():
        if max_files:
            files = list(files)
            random.Random(f"{seed}:{subset}").shuffle(files)
            files = sorted(files[:max_files])
        for path in files:
            if convert(path, Path(rir_root) / subset / path.name, channel=0):
                count += 1
    return count


# ---------------------------------------------------------------------------------------------
# Downloads (ask first: these are large)
# ---------------------------------------------------------------------------------------------

def remote_size(url: str) -> Optional[int]:
    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=20) as response:
            size = response.headers.get("Content-Length")
            return int(size) if size else None
    except Exception:
        return None


def confirm(message: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print(f"{message}\nNot an interactive terminal; re-run with --yes to download.")
        return False
    return input(f"{message} Download? [y/N] ").strip().lower() in {"y", "yes"}


def download(name: str, env=None, assume_yes: bool = False) -> bool:
    from .prepare_data import _download

    spec = DOWNLOADS[name]
    target = output_root(spec["root"], env)  # where it is written (Kaggle inputs are read-only)
    if target.exists() and any(target.iterdir()):
        print(f"[skip] {name} already present at {target}")
        return True
    size = remote_size(spec["url"])
    size_text = f"{size / 1e9:.1f} GB" if size else spec["approx"]
    if not confirm(f"{name}: {spec['url']} ({size_text}).", assume_yes):
        return False
    raw_dir = target.parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / Path(spec["url"]).name
    if not archive.exists():
        _download(spec["url"], str(archive))
    print(f"Extracting {archive.name} ...")
    if name == "musan":
        with tarfile.open(archive, "r:gz") as tar:
            members = [m for m in tar if m.name.startswith("musan/noise/")]
            try:
                tar.extractall(raw_dir, members=members, filter="data")
            except TypeError:
                tar.extractall(raw_dir, members=members)
    else:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)
    archive.unlink()
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="*", default=["musan", "rirs"], choices=["musan", "rirs"],
                   help="built-in sources to prepare (default: musan rirs; missing ones are reported)")
    p.add_argument("--download", nargs="*", choices=sorted(DOWNLOADS), default=[],
                   help="download these first (sizes are shown and you are asked before downloading)")
    p.add_argument("--yes", action="store_true", help="do not ask before large downloads")
    p.add_argument("--dir", help="an extra noise directory to add (MIMII, plant recordings, ...)")
    p.add_argument("--source-name", help="source name for --dir (e.g. mimii, plant)")
    p.add_argument("--split", choices=["train", "dev", "test"],
                   help="put all of --dir in one split (plant recordings: test)")
    p.add_argument("--max-per-category", type=int, help="small subset: at most N files per category")
    p.add_argument("--max-rirs", type=int, default=200, help="at most N RIRs per subset (default 200)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", help="noise output root (default: the profile's noise root)")
    p.add_argument("--rir-out", help="RIR output root (default: the profile's rir root)")
    p.add_argument("--split-file", help="default: <noise root>/noise_splits.csv")
    p.add_argument("--env", choices=["local", "kaggle"])
    p.add_argument("--manual", action="store_true", help="print manual-download instructions and exit")
    args = p.parse_args(argv)

    if args.manual:
        print("\n\n".join(MANUAL.values()))
        return
    noise_root = Path(args.out) if args.out else output_root("noise", args.env)
    rir_root = Path(args.rir_out) if args.rir_out else output_root("rir", args.env)
    split_file = Path(args.split_file) if args.split_file else noise_root / "noise_splits.csv"

    for name in args.download:
        if not download(name, args.env, args.yes):
            print(f"[skip] {name}: not downloaded")

    if args.dir:
        if not args.source_name:
            p.error("--dir needs --source-name")
        rows = prepare_noise_dir(args.dir, args.source_name, noise_root, split_file, args.seed,
                                 split=args.split, max_per_category=args.max_per_category)
        print(f"{args.source_name}: {len(rows)} files")
    else:
        if "musan" in args.sources:
            try:
                rows = prepare_musan(noise_root, split_file, args.seed, args.max_per_category, args.env)
                print(f"musan: {len(rows)} files")
            except FileNotFoundError as exc:
                print(f"[skip] musan: {exc}")
        if "rirs" in args.sources:
            try:
                print(f"rirs: {prepare_rirs(rir_root, env=args.env, max_files=args.max_rirs, seed=args.seed)} files")
            except FileNotFoundError as exc:
                print(f"[skip] rirs: {exc}")

    rows = read_split_file(split_file)
    if rows:
        summary: Dict[tuple, int] = {}
        for r in rows:
            summary[(r["source"], r["split"])] = summary.get((r["source"], r["split"]), 0) + 1
        print(f"\n{split_file}")
        for (source, split), n in sorted(summary.items()):
            print(f"  {source:<12} {split:<6} {n:>6} files")
    print("\nOther noise sources need a manual download: python -m src.prepare_noise --manual")


if __name__ == "__main__":
    main()
