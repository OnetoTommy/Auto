"""Prepare MIVIA external audio and manifests (V1.1: MIVIA only)."""
import argparse
import csv
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def resample_audio(source: str, out_root: str) -> list:
    source_dir = Path(source)
    out_dir = Path(out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(sorted(source_dir.rglob("*.wav"))):
        wav, sr = torchaudio.load(str(path))
        wav = wav.mean(dim=0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        rel = path.relative_to(source_dir)
        out = out_dir / rel.with_suffix(".flac")
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), wav.numpy(), 16000, format="FLAC")
        rows.append({"id": f"mivia_{index:05d}", "path": str(out), "duration": round(wav.numel() / 16000, 3), "text": ""})
    return rows


def write_manifest(path: str, rows: list) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "path", "duration", "text", "speaker", "split", "device", "noise_type", "snr_db", "condition", "mode", "item_id", "ref_records", "transcript_status"]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in rows)


def prepare_mivia(source: str, out_root: str) -> dict:
    root = Path(out_root)
    rows = resample_audio(source, str(root / "mivia"))
    crf = root / "manifests" / "test_mivia_crf.csv"
    neg_chat = root / "manifests" / "neg_chitchat.csv"
    neg_noise = root / "manifests" / "neg_noise.csv"
    split = max(1, len(rows) // 5)
    chat_rows = rows[:split]
    noise_rows = rows[split:2 * split]
    crf_rows = rows[2 * split:]
    for row in chat_rows:
        row.update(split="neg_chitchat", transcript_status="script")
    for row in noise_rows:
        row.update(split="neg_noise", transcript_status="script")
    for row in crf_rows:
        row.update(split="test_mivia_crf", transcript_status="script")
    write_manifest(str(neg_chat), chat_rows)
    write_manifest(str(neg_noise), noise_rows)
    write_manifest(str(crf), crf_rows)
    return {"test_mivia_crf": str(crf), "neg_chitchat": str(neg_chat), "neg_noise": str(neg_noise)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mivia", action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--out", default="data/mivia")
    args = parser.parse_args(argv)
    if not args.mivia:
        parser.print_help()
        return
    if not args.source:
        print("MIVIA source not provided. Download the archive, then run:")
        print("python -m src.prepare_external --mivia --source /path/to/mivia --out data/mivia")
        return
    outputs = prepare_mivia(args.source, args.out)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
