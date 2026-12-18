"""Prepare noise and RIR files plus the fixed source split manifest."""
import argparse
import csv
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from .env import resolve_path


def resample_tree(source: str, out_root: str, split_file: str, split: str = "train",
                  source_name: str | None = None,
                  category_name: str | None = None) -> int:
    source_dir = Path(source)
    out_root_dir = Path(out_root)
    out_root_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    count = 0
    for input_path in sorted(source_dir.rglob("*")):
        if input_path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
            continue
        relative = input_path.relative_to(source_dir)
        output = out_root_dir / relative.with_suffix(".wav")
        output.parent.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
        if sr != 16000:
            wav = torch.from_numpy(data)
            if wav.ndim == 1:
                wav = wav.unsqueeze(0)
            wav = torchaudio.functional.resample(wav, sr, 16000)
            data = wav.mean(dim=0).numpy()
        sf.write(str(output), data, 16000, subtype="PCM_16")
        category = category_name or (relative.parts[0] if relative.parts else "unknown")
        rows.append({
            "path": str(output.relative_to(Path(out_root))),
            "source": source_name or source_dir.name,
            "category": category,
            "split": split,
        })
        count += 1

    split_path = Path(split_file)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if split_path.exists():
        with split_path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "source", "category", "split"])
        writer.writeheader()
        writer.writerows(existing + rows)
    return count


def prepare_musan_noise(out_root: str, split_file: str, split: str,
                        env: str | None = None) -> int:
    """Prepare only MUSAN noise/free-sound and noise/sound-bible."""
    musan_root = resolve_path("musan/noise", env)
    if not musan_root.exists():
        raise FileNotFoundError(
            f"MUSAN noise root not found: {musan_root}. "
            "Mount nhattruongdev/musan-noise or set the musan local profile root."
        )

    count = 0
    for category in ("free-sound", "sound-bible"):
        source = musan_root / category
        if not source.exists():
            raise FileNotFoundError(f"MUSAN category not found: {source}")
        count += resample_tree(
            str(source), out_root, split_file, split,
            source_name="musan", category_name=category,
        )
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="musan/noise",
                        help="MUSAN logical source; absolute paths remain supported")
    parser.add_argument("--out", default="data/noise")
    parser.add_argument("--split-file", default="data/noise/noise_splits.csv")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--env", choices=["local", "kaggle"])
    args = parser.parse_args(argv)

    source = args.source
    if source == "musan/noise":
        count = prepare_musan_noise(args.out, args.split_file, args.split, args.env)
    else:
        source_path = resolve_path(source, args.env)
        if not source_path.exists():
            raise FileNotFoundError(f"Noise source not found: {source_path}")
        count = resample_tree(str(source_path), args.out, args.split_file, args.split)
    print(f"Prepared {count} noise files")


if __name__ == "__main__":
    main()
