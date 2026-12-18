"""V1.1 quality-control evaluation: WER, CER, RTF and false-record proxy."""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _normalize(text: str) -> str:
    return " ".join(str(text or "").upper().replace(".", " ").split())


def wer_cer(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    try:
        import jiwer
        refs = [_normalize(r) for r in references]
        hyps = [_normalize(h) for h in hypotheses]
        if not refs:
            return {"wer": 0.0, "cer": 0.0}
        return {"wer": float(jiwer.wer(refs, hyps)), "cer": float(jiwer.cer(refs, hyps))}
    except Exception:
        refs = [_normalize(r).split() for r in references]
        hyps = [_normalize(h).split() for h in hypotheses]
        if not refs:
            return {"wer": 0.0, "cer": 0.0}
        wer = sum(_levenshtein(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs))
        ref_chars = [list(" ".join(r)) for r in refs]
        hyp_chars = [list(" ".join(h)) for h in hyps]
        cer = sum(_levenshtein(r, h) for r, h in zip(ref_chars, hyp_chars)) / max(1, sum(len(r) for r in ref_chars))
        return {"wer": float(wer), "cer": float(cer)}


def _levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, value in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (value != other)))
        previous = current
    return previous[-1]


def false_record_proxy(hypotheses: Iterable[str]) -> float:
    hyps = list(hypotheses)
    return sum(bool(_normalize(h)) for h in hyps) / len(hyps) if hyps else 0.0


def evaluate_manifest(manifest: str, hypothesis_field: str = "hypothesis") -> dict:
    with open(manifest, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    refs = [r.get("text", "") for r in rows]
    hyps = [r.get(hypothesis_field, r.get("prediction", "")) for r in rows]
    metrics = wer_cer(refs, hyps)
    metrics["false_record_proxy"] = false_record_proxy(hyps)
    metrics["utterances"] = len(rows)
    return metrics


def measure_rtf(call, wav_duration: float) -> float:
    start = time.perf_counter()
    call()
    elapsed = time.perf_counter() - start
    return elapsed / wav_duration if wav_duration > 0 else 0.0


def plot_snr(results: dict, out_dir: str, title: str = "WER vs SNR") -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snrs = sorted(results)
    wers = [results[s]["wer"] for s in snrs]
    plt.figure(figsize=(8, 5))
    plt.plot(snrs, wers, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel("WER")
    plt.title(title)
    plt.grid(alpha=0.25)
    path = out / "wer_vs_snr.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="")
    parser.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--lm", default="none")
    parser.add_argument("--hotwords", action="store_true")
    parser.add_argument("--sets", nargs="+", required=True)
    parser.add_argument("--manifest-root", default=".")
    parser.add_argument("--hypothesis-field", default="hypothesis")
    parser.add_argument("--out", default="results/qc")
    parser.add_argument("--env", default=None)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for test_set in args.sets:
        manifest = Path(test_set)
        if not manifest.is_absolute():
            manifest = Path(args.manifest_root) / manifest
        if not manifest.exists():
            print(f"[skip] manifest not found: {manifest}")
            continue
        metrics = evaluate_manifest(str(manifest), args.hypothesis_field)
        all_results[test_set] = metrics
        snr = "unknown"
        with manifest.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
            if rows and rows[0].get("snr_db"):
                snr = rows[0]["snr_db"]
        (out / f"{Path(test_set).stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_snr({float(k): v for k, v in all_results.items() if k.replace(".", "").isdigit()}, out)
    (out / "metrics.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
