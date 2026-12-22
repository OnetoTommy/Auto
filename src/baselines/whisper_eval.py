"""Zero-shot Whisper Small on paired LibriSpeech clean and fixed noisy sets.

Run from the repository root with python -m src.baselines.whisper_eval.
The default is a five-utterance smoke test. Use --full for the benchmark.
"""
import argparse
import csv
import json
import re
import time

from tqdm import tqdm

from src.env import resolve_path, work_dir
from src.evaluate_qc import score, speaker_of, plot_snr
from src.metrics import utterance_wer, utterance_cer
from src.text import normalize_text

SNRS = ("clean", "20", "10", "5", "0", "-5")


def normalize(text):
    # Spell out digits before the project's vocabulary filter removes them.
    from num2words import num2words

    def spoken(match):
        whole, _, digits = match.group().replace(",", "").partition(".")
        words = num2words(int(whole), lang="en")
        if digits:
            words += " point " + " ".join(num2words(int(d)) for d in digits)
        return words

    return normalize_text(re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?",
                                 spoken, text.replace("’", "'")))


def paired(env, limit):
    clean = resolve_path("manifests/test-clean.csv", env)
    root = resolve_path("noisy_sets/test_libri_noisy", env)
    info = json.loads((root / "build_info.json").read_text())
    if info.get("missing_audio") != 0:
        raise ValueError("Incomplete noisy set")
    sets = {}
    for label in SNRS:
        path = clean if label == "clean" else root / f"snr_{label}" / "manifest.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        index = {r["id"]: r for r in rows}
        if not rows or len(index) != len(rows) or len(rows) != info["utterances"]:
            raise ValueError(f"Missing or duplicate clips in {path}")
        if label == "clean":
            ids = list(index)[:limit]
            refs = {uid: r["text"] for uid, r in index.items()}
        elif refs != {uid: r["text"] for uid, r in index.items()}:
            raise ValueError(f"Mismatched references in {path}")
        sets[label] = [index[uid] for uid in ids]
    return sets


def evaluate(model, sets, env, out, fp16):
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, clips in sets.items():
        rows, seconds, duration = [], 0.0, 0.0
        for clip in tqdm(clips, desc=label):
            path = clip["path"]
            if path.startswith("LibriSpeech/"):
                path = "librispeech/" + path.split("/", 1)[1]
            audio, sr = sf.read(resolve_path(path, env), dtype="float32")
            if sr != 16000 or audio.ndim != 1 or not len(audio):
                raise ValueError(f"Expected nonempty mono 16 kHz audio: {clip['path']}")
            duration += len(audio) / sr
            start = time.perf_counter()
            raw = model.transcribe(audio, language="en", task="transcribe", temperature=0.0,
                                   condition_on_previous_text=False, fp16=fp16, verbose=None)["text"]
            seconds += time.perf_counter() - start
            ref, hyp = normalize(clip["text"]), normalize(raw)
            rows.append(dict(id=clip["id"], speaker=speaker_of(clip), reference=ref,
                             hypothesis=hyp, raw=raw, wer=utterance_wer(ref, hyp),
                             cer=utterance_cer(ref, hyp)))
        with (out / f"predictions_{label}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metrics = score(rows)
        metrics.update(rtf=seconds / duration, sec_per_clip=seconds / len(rows))
        results[label] = metrics
        print(f"{label:>5}  n={len(rows)}  WER={metrics['wer']:.2%}  CER={metrics['cer']:.2%}", flush=True)
        summary = dict(model="whisper-small", language="en", device="cuda" if fp16 else "cpu",
                       results={"test_libri_noisy": results})
        (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    plot_snr(results, str(out), title="Whisper Small | LibriSpeech WER vs SNR")
    return results


def main(argv=None):
    import torch
    import whisper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["local", "kaggle"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--max-utts", type=int, default=5)
    group.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    if args.max_utts <= 0:
        parser.error("--max-utts must be positive")
    sets = paired(args.env, None if args.full else args.max_utts)
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    tag = "full" if args.full else f"preview_{args.max_utts}"
    out = work_dir(args.env) / "qc" / f"whisper_small_{tag}"
    print(f"Whisper Small | {device} | {tag} | {out}", flush=True)
    model = whisper.load_model("small", device=device)
    evaluate(model, sets, args.env, out, gpu)


if __name__ == "__main__":
    main()
