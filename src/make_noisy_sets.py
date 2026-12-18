"""Generate fixed noisy evaluation sets from a manifest."""
import argparse
import csv
import random
from pathlib import Path
from typing import Iterable, Sequence

import soundfile as sf
import torch
import torchaudio

from .noise_aug import mix_at_snr
from .env import resolve_path


def find_noise_files(split: str, noise_split_file: str, noise_root: str) -> list:
    rows = []
    root = Path(noise_root)
    with open(noise_split_file, "r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == split:
                path = Path(row["path"])
                rows.append(path if path.is_absolute() else root / path)
    return [str(p) for p in rows if p.exists()]


def make_noisy_sets(manifest: str, out_dir: str, noise_files: Sequence[str],
                    snrs: Iterable[float], seed: int = 1234,
                    noise_type: str = "factory") -> list:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    with open(manifest, "r", newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))

    manifests = []
    manifest_path = Path(manifest)
    manifest_root = manifest_path.parent.parent
    for snr in snrs:
        snr_out = out / f"snr_{int(snr) if float(snr).is_integer() else snr}"
        snr_out.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, row in enumerate(source_rows):
            source = Path(row["path"])
            if not source.is_absolute():
                try:
                    source = resolve_path(row["path"])
                except (KeyError, FileNotFoundError):
                    source = manifest_root / source
            if not source.exists():
                continue
            wav, sr = torchaudio.load(str(source))
            wav = wav.mean(dim=0)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            noise_path = rng.choice(noise_files) if noise_files else None
            if noise_path:
                noise, noise_sr = torchaudio.load(noise_path)
                noise = noise.mean(dim=0)
                if noise_sr != 16000:
                    noise = torchaudio.functional.resample(noise, noise_sr, 16000)
                wav = mix_at_snr(wav, noise, float(snr))

            clip_id = str(row.get("id", index))
            output_name = f"{int(clip_id):03d}.flac" if clip_id.isdigit() else f"{clip_id}.flac"
            output_path = snr_out / output_name
            sf.write(str(output_path), wav.numpy(), 16000, format="FLAC")
            mixed = dict(row)
            mixed["path"] = str(output_path)
            mixed["duration"] = round(wav.numel() / 16000, 3)
            mixed["noise_type"] = noise_type
            mixed["snr_db"] = str(snr)
            rows.append(mixed)

        manifest_out = snr_out / "manifest.csv"
        fields = list(dict.fromkeys([k for r in rows for k in r]))
        with manifest_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        manifests.append((float(snr), str(manifest_out)))
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--noise-split", default="test")
    parser.add_argument("--noise-root", default="data/noise")
    parser.add_argument("--noise-split-file", default="data/noise/noise_splits.csv")
    parser.add_argument("--snrs", nargs="+", type=float, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    noise_files = find_noise_files(args.noise_split, args.noise_split_file, args.noise_root)
    if not noise_files:
        raise SystemExit(
            f"No {args.noise_split} noise files found. Prepare noise and write {args.noise_split_file}."
        )
    outputs = make_noisy_sets(args.manifest, args.out, noise_files, args.snrs, args.seed)
    for snr, path in outputs:
        print(f"SNR {snr:g} dB: {path}")


if __name__ == "__main__":
    main()
