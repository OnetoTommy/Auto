"""Write fixed noisy copies of a manifest (README section 6.4) and the noise-only ``neg_noise`` set.

Usage:
    # test_libri_noisy: test-clean mixed with unseen *test* noise at fixed SNRs, written once as FLAC
    python -m src.make_noisy_sets --manifest data/manifests/test-clean.csv \
        --noise-split test --snrs -5 0 5 10 20 --seed 1234 --name test_libri_noisy

    # neg_noise: noise-only clips from test noise, for the V1.1 false-record proxy
    python -m src.make_noisy_sets --neg-noise --n 200 --seed 1234 --name neg_noise

Output (under the ``noisy_sets`` root of the environment profile, or --out):
    <name>/snr_<v>/<id>.flac  and  <name>/snr_<v>/manifest.csv      (one manifest per SNR)
    <name>/mixing_list.csv     utterance id -> noise file, offset (to rebuild / release the set)
    <name>/build_info.json     seed, source manifest, SNRs, counts; its presence makes the set write-once

Every utterance gets one noise file and one offset, chosen from (seed, utterance id), and the same
noise segment is used at every SNR, so results at different SNRs are paired. Manifest paths are
logical (``noisy_sets/<name>/...``) so the same manifest works locally and on Kaggle.
"""
import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import soundfile as sf
from tqdm import tqdm

from .env import output_root, resolve_path, to_logical
from .noise_aug import SAMPLE_RATE, fit_length, load_mono, mix_at_snr, noise_files_for_split
from .prepare_data import read_manifest, write_manifest

NoiseSpec = Union[str, Dict]


def snr_dirname(snr: float) -> str:
    snr = float(snr)
    return f"snr_{int(snr)}" if snr.is_integer() else f"snr_{snr:g}"


def _noise_rows(noise_files: Sequence[NoiseSpec]) -> List[Dict]:
    rows = []
    for item in noise_files:
        if isinstance(item, dict):
            rows.append({"abs_path": item.get("abs_path") or item["path"], "path": item.get("path", ""),
                         "source": item.get("source", ""), "category": item.get("category", "")})
        else:
            rows.append({"abs_path": str(item), "path": str(item), "source": "", "category": ""})
    if not rows:
        raise ValueError("No noise files given")
    return sorted(rows, key=lambda r: r["abs_path"])  # order must not depend on the filesystem


def _noise_type(row: Dict, default: str) -> str:
    parts = [p for p in (row.get("source"), row.get("category")) if p]
    return "/".join(parts) or default


def _resolve_audio(row_path: str, manifest: Path, env: Optional[str]) -> Path:
    path = Path(row_path)
    if path.is_absolute():
        return path
    try:
        resolved = resolve_path(row_path, env)
        if resolved.exists():
            return resolved
    except (KeyError, FileNotFoundError, RuntimeError):
        pass
    return manifest.parent.parent / path  # legacy manifests: path relative to the data root


def _check_write_once(out: Path, force: bool) -> None:
    if force:
        (out / "build_info.json").unlink(missing_ok=True)
    elif (out / "build_info.json").exists():
        raise FileExistsError(
            f"{out} was already built (build_info.json exists). Noisy test sets are written once; "
            f"pass --force only if you really want to rebuild it."
        )


def _finish_build(out: Path, info: Dict) -> None:
    tmp = out / "build_info.json.tmp"
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp.replace(out / "build_info.json")


def _write_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in rows)


def make_noisy_sets(manifest: str, out_dir: str, noise_files: Sequence[NoiseSpec],
                    snrs: Iterable[float], seed: int = 1234, noise_type: str = "noise",
                    env: Optional[str] = None, force: bool = False,
                    max_utts: Optional[int] = None) -> List[tuple]:
    """Returns [(snr, manifest path)]."""
    manifest_path = Path(manifest)
    out = Path(out_dir)
    _check_write_once(out, force)
    out.mkdir(parents=True, exist_ok=True)
    noise = _noise_rows(noise_files)
    snrs = [float(s) for s in snrs]
    source_rows = read_manifest(str(manifest_path))
    if max_utts:
        source_rows = source_rows[:max_utts]

    per_snr: Dict[float, List[Dict]] = {s: [] for s in snrs}
    if not source_rows or not snrs:
        raise ValueError("A nonempty manifest and at least one SNR are required")
    ids = [str(row.get("id") or i) for i, row in enumerate(source_rows)]
    if len(set(ids)) != len(ids) or len(set(snrs)) != len(snrs):
        raise ValueError("Duplicate clip IDs or SNRs would overwrite output")
    mixing = []
    for index, row in enumerate(tqdm(source_rows, desc=f"mixing {manifest_path.name}", mininterval=10)):
        clip_id = str(row.get("id") or index)
        audio = _resolve_audio(row["path"], manifest_path, env)
        if not audio.exists():
            raise FileNotFoundError(f"Missing source audio for {clip_id}: {audio}")
        speech = load_mono(str(audio))
        rng = random.Random(f"{seed}:{clip_id}")
        noise_row = rng.choice(noise)
        noise_wav = load_mono(noise_row["abs_path"])
        spare = max(0, noise_wav.numel() - speech.numel())
        offset = rng.randint(0, spare) if spare else 0
        segment = fit_length(noise_wav, speech.numel(), offset)
        mixing.append({"id": clip_id, "noise_path": noise_row["path"] or noise_row["abs_path"],
                       "noise_type": _noise_type(noise_row, noise_type), "offset": offset, "seed": seed})
        for snr in snrs:
            mixed = mix_at_snr(speech, segment, snr, offset=0)
            out_path = out / snr_dirname(snr) / f"{clip_id}.flac"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), mixed.numpy(), SAMPLE_RATE, format="FLAC")
            per_snr[snr].append({
                **row,
                "id": clip_id,
                "path": to_logical(out_path, "noisy_sets", env),
                "duration": round(mixed.numel() / SAMPLE_RATE, 3),
                "noise_type": _noise_type(noise_row, noise_type),
                "snr_db": f"{snr:g}",
            })

    outputs = []
    for snr in snrs:
        path = out / snr_dirname(snr) / "manifest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(str(path), per_snr[snr])
        outputs.append((snr, str(path)))
    _write_csv(out / "mixing_list.csv", mixing, ["id", "noise_path", "noise_type", "offset", "seed"])
    _finish_build(out, {
        "kind": "noisy_copy",
        "source_manifest": str(manifest),
        "snrs": snrs,
        "seed": seed,
        "utterances": len(mixing),
        "missing_audio": 0,
        "noise_files": len(noise),
        "created": datetime.now(timezone.utc).isoformat(),
    })
    return outputs


def make_neg_noise(out_dir: str, noise_files: Sequence[NoiseSpec], n: int = 200, seed: int = 1234,
                   min_sec: float = 2.0, max_sec: float = 6.0, env: Optional[str] = None,
                   force: bool = False) -> str:
    """Noise-only clips (no speech) for the false-record proxy. Returns the manifest path."""
    out = Path(out_dir)
    _check_write_once(out, force)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    noise = _noise_rows(noise_files)
    rng = random.Random(seed)
    rows = []
    for index in tqdm(range(n), desc="neg_noise", mininterval=10):
        noise_row = noise[index % len(noise)] if index < len(noise) else rng.choice(noise)
        wav = load_mono(noise_row["abs_path"])
        length = int(rng.uniform(min_sec, max_sec) * SAMPLE_RATE)
        spare = max(0, wav.numel() - length)
        offset = rng.randint(0, spare) if spare else 0
        clip = fit_length(wav, length, offset)
        peak = float(clip.abs().max()) if clip.numel() else 0.0
        if peak > 0.999:
            clip = clip * (0.999 / peak)
        clip_id = f"neg_noise_{index:05d}"
        path = out / "audio" / f"{clip_id}.flac"
        sf.write(str(path), clip.numpy(), SAMPLE_RATE, format="FLAC")
        rows.append({
            "id": clip_id, "path": to_logical(path, "noisy_sets", env),
            "duration": round(clip.numel() / SAMPLE_RATE, 3), "text": "",
            "speaker": "none", "split": "neg_noise", "device": "unknown",
            "noise_type": _noise_type(noise_row, "noise"), "snr_db": "",
            "transcript_status": "script",
            "noise_path": noise_row["path"] or noise_row["abs_path"], "offset": offset,
        })
    manifest = out / "manifest.csv"
    write_manifest(str(manifest), rows)
    _finish_build(out, {
        "kind": "neg_noise", "n": n, "seed": seed, "min_sec": min_sec, "max_sec": max_sec,
        "noise_files": len(noise), "created": datetime.now(timezone.utc).isoformat(),
    })
    return str(manifest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", help="clean manifest to copy (file path or logical path)")
    p.add_argument("--neg-noise", action="store_true", help="build noise-only clips instead")
    p.add_argument("--n", type=int, default=200, help="--neg-noise: number of clips")
    p.add_argument("--noise-split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--noise-split-file", help="default: <noise root>/noise_splits.csv")
    p.add_argument("--noise-root", help="default: the profile's noise root")
    p.add_argument("--snrs", nargs="+", type=float, default=[-5, 0, 5, 10, 20])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--name", help="set name, e.g. test_libri_noisy / test_sim / neg_noise")
    p.add_argument("--out", help="output directory (default: <noisy_sets root>/<name>)")
    p.add_argument("--max-utts", type=int, help="only the first N clips (smoke tests)")
    p.add_argument("--force", action="store_true", help="overwrite a set that was already built")
    p.add_argument("--env", choices=["local", "kaggle"])
    args = p.parse_args(argv)

    if not args.neg_noise and not args.manifest:
        p.error("--manifest is required (or pass --neg-noise)")
    name = args.name or ("neg_noise" if args.neg_noise else Path(args.manifest).stem + "_noisy")
    out = Path(args.out) if args.out else output_root("noisy_sets", args.env) / name

    noise_root = Path(args.noise_root) if args.noise_root else resolve_path("noise", args.env)
    split_file = Path(args.noise_split_file) if args.noise_split_file else noise_root / "noise_splits.csv"
    if not split_file.exists():
        raise SystemExit(f"{split_file} not found. Build noise first: python -m src.prepare_noise")
    noise = noise_files_for_split(args.noise_split, str(split_file), str(noise_root))
    if not noise:
        raise SystemExit(f"No '{args.noise_split}' noise files listed in {split_file} exist under {noise_root}.")
    print(f"{len(noise)} {args.noise_split} noise files from {split_file}")

    try:
        if args.neg_noise:
            print(f"neg_noise: {make_neg_noise(str(out), noise, args.n, args.seed, env=args.env, force=args.force)}")
            return
        manifest = Path(args.manifest)
        if not manifest.exists():
            manifest = resolve_path(args.manifest, args.env)
        for snr, path in make_noisy_sets(str(manifest), str(out), noise, args.snrs, args.seed,
                                         env=args.env, force=args.force, max_utts=args.max_utts):
            print(f"SNR {snr:g} dB: {path}")
    except FileExistsError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
