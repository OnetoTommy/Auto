"""Build the Kaggle echonet-qc-noise dataset from mounted public datasets."""
import argparse
import csv
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


def resample_one(input_path: Path, output_path: Path) -> bool:
    wav, sr = torchaudio.load(str(input_path))
    if wav.numel() == 0:
        return False
    wav = wav.mean(dim=0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), wav.numpy(), 16000, format="WAV", subtype="PCM_16")
    return True


def build(source: Path, source_name: str, split: str, work: Path) -> list:
    noise_root = work / "noise"
    split_rows = []
    for input_path in sorted(source.rglob("*")):
        if input_path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        try:
            relative = input_path.relative_to(source)
        except ValueError:
            continue
        category = relative.parts[0] if len(relative.parts) > 1 else source_name
        output_relative = Path(source_name) / relative.with_suffix(".wav")
        output_path = noise_root / output_relative
        if not resample_one(input_path, output_path):
            continue
        split_rows.append({
            "path": str(output_relative).replace("\\", "/"),
            "source": source_name,
            "category": category,
            "split": split,
        })
    return split_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="*", default=[], help="Mounted train noise roots")
    parser.add_argument("--dev", nargs="*", default=[], help="Mounted dev noise roots")
    parser.add_argument("--test", nargs="*", default=[], help="Mounted test-only noise roots")
    parser.add_argument("--work", default="/kaggle/working")
    args = parser.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, roots in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        for index, root_text in enumerate(roots):
            root = Path(root_text)
            if not root.exists():
                print(f"[skip] missing {root}")
                continue
            source_name = root.name or f"noise_{index}"
            split_rows = build(root, source_name, split, work)
            rows.extend(split_rows)
            print(f"{split}: {source_name}: {len(split_rows)} files")

    split_file = work / "noise" / "noise_splits.csv"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with split_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "source", "category", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {split_file}")


if __name__ == "__main__":
    main()
