"""V1.1 evaluation: WER, CER and RTF per test set and SNR, plus the false-record proxy (README 6.9, 9).

Usage:
    python -m src.evaluate_qc --model bilstm --sets test_libri_noisy test_mivia_crf neg_chitchat neg_noise
    python -m src.evaluate_qc --model wav2vec2 --decoder beam --lm medium --sets test_libri_noisy --with-clean
    python -m src.evaluate_qc --sets my_predictions.csv --hypothesis-field hypothesis   # score existing output

Test sets (resolved through the environment profile, configs/env/*.yaml):
    test_libri_noisy   noisy_sets/test_libri_noisy/snr_*/manifest.csv   (src.make_noisy_sets)
    test_sim           noisy_sets/test_sim/snr_*/manifest.csv           (V1.2; evaluated if present)
    neg_noise          noisy_sets/neg_noise/manifest.csv                 (src.make_noisy_sets --neg-noise)
    test_mivia_crf     mivia/manifests/test_mivia_crf.csv                (src.prepare_external)
    neg_chitchat       mivia/manifests/neg_chitchat.csv
    anything else      a manifest .csv, or a directory with snr_*/manifest.csv or manifest.csv
--with-clean adds manifests/<data.test_subset>.csv as SNR "clean" to test_libri_noisy.

Metrics, per set and SNR:
    wer, cer              corpus level, as src/metrics.py; 95% CI by speaker-level bootstrap
                          (1,000 resamples of speakers; CI omitted for missing IDs or fewer than two speakers)
    rtf, sec_per_clip     model + decoding time / audio duration (excludes file loading)
    false_record_proxy    sets without transcripts (neg_*): share of clips with a NON-EMPTY transcript.
                          V1.1 proxy; replaced by the record-based definition in V1.2.
Domain-term error rate, slot F1, record exact match and calibration need the schema and parser (V1.2).

Outputs (default <work>/qc, i.e. results/qc locally):
    <run>/metrics.json, <run>/predictions_<set>.csv, <run>/wer_vs_snr.png   with <run> = <model>_<decoder>[_<lm>]
    wer_vs_snr.png, cer_vs_snr.png      all runs in the output directory, one line per run and set
    <work>/registry.csv                 one row per set and SNR (src.registry)
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rapidfuzz.distance import Levenshtein

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .env import load_profile, resolve_path, work_dir  # noqa: E402
from .metrics import cer as corpus_cer, utterance_cer, utterance_wer, wer as corpus_wer  # noqa: E402
from .text import normalize_text  # noqa: E402

NOISY_SETS = {"test_libri_noisy": ("test_libri_noisy", "test_libri"), "test_sim": ("test_sim",),
              "neg_noise": ("neg_noise",)}
MIVIA_SETS = ("test_mivia_crf", "neg_chitchat")
V12_LMS = {"domain"}


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------

def wer_cer(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    refs = [normalize_text(r or "") for r in references]
    hyps = [normalize_text(h or "") for h in hypotheses]
    return {"wer": float(corpus_wer(refs, hyps)), "cer": float(corpus_cer(refs, hyps))}


def false_record_proxy(hypotheses: Sequence[str]) -> float:
    """V1.1 proxy: share of clips with a non-empty transcript."""
    hyps = list(hypotheses)
    return sum(bool(normalize_text(h or "")) for h in hyps) / len(hyps) if hyps else 0.0


_LIBRI_ID = re.compile(r"^(\d+)-\d+-\d+$")


def speaker_of(row: Dict) -> str:
    speaker = str(row.get("speaker") or "").strip()
    if speaker and speaker.lower() not in {"unknown", "none"}:
        return speaker
    match = _LIBRI_ID.match(str(row.get("id", "")))
    return match.group(1) if match else f"utt:{row.get('id', '')}"


def bootstrap_wer_ci(refs: Sequence[str], hyps: Sequence[str], speakers: Sequence[str],
                     n_resamples: int = 1000, seed: int = 1234) -> Tuple[float, float]:
    """95% CI of corpus WER, resampling speakers (all of a speaker's utterances move together)."""
    if not refs or n_resamples <= 0:
        return float("nan"), float("nan")
    per_spk: Dict[str, List[int]] = {}
    for ref, hyp, spk in zip(refs, hyps, speakers):
        r, h = normalize_text(ref).split(), normalize_text(hyp).split()
        edits, total = per_spk.setdefault(spk, [0, 0])
        per_spk[spk] = [edits + Levenshtein.distance(r, h), total + len(r)]
    stats = np.array(list(per_spk.values()), dtype=float)  # (speakers, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats), size=(n_resamples, len(stats)))
    sums = stats[idx].sum(axis=1)
    rates = sums[:, 0] / np.maximum(sums[:, 1], 1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def score(rows: List[Dict], n_boot: int = 1000, seed: int = 1234) -> Dict:
    """rows: dicts with reference, hypothesis, speaker (+ optional duration). Sets whose references
    are all empty (neg_*) get only the false-record proxy."""
    refs = [r["reference"] for r in rows]
    hyps = [r["hypothesis"] for r in rows]
    out: Dict = {"n": len(rows)}
    if any(normalize_text(x) for x in refs):
        out.update({k: round(v, 4) for k, v in wer_cer(refs, hyps).items()})
        speakers = [speaker_of(r) for r in rows]
        unknown = sum(s.startswith("utt:") for s in speakers)
        out["unknown_speaker_clips"] = unknown
        out["speakers"] = len({s for s in speakers if not s.startswith("utt:")})
        if n_boot <= 0:
            out["wer_ci_status"] = "disabled"
        elif unknown or out["speakers"] < 2:
            out["wer_ci_status"] = "missing_speaker_ids" if unknown else "single_speaker"
        else:
            low, high = bootstrap_wer_ci(refs, hyps, speakers, n_boot, seed)
            out["wer_ci_low"], out["wer_ci_high"] = round(low, 4), round(high, 4)
            out["wer_ci_status"] = "speaker_bootstrap"
        out["empty_output_rate"] = round(sum(not normalize_text(h) for h in hyps) / max(len(hyps), 1), 4)
    else:
        out["false_record_proxy"] = round(false_record_proxy(hyps), 4)
    return out


def evaluate_manifest(manifest: str, hypothesis_field: str = "hypothesis", n_boot: int = 0) -> Dict:
    """Score a manifest that already has a hypothesis column (external systems)."""
    with open(manifest, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    scored = [{"reference": r.get("text", ""), "hypothesis": r.get(hypothesis_field, r.get("prediction", "")),
               "speaker": speaker_of(r)} for r in rows]
    metrics = score(scored, n_boot)
    if "false_record_proxy" not in metrics:
        metrics["false_record_proxy"] = round(false_record_proxy(r["hypothesis"] for r in scored), 4)
    metrics["utterances"] = len(rows)
    return metrics


# ---------------------------------------------------------------------------------------------
# Test-set resolution
# ---------------------------------------------------------------------------------------------

def _snr_key(label: str) -> float:
    try:
        return float(label)
    except ValueError:
        return float("inf")  # "clean" last


def _from_dir(directory: Path) -> List[Tuple[str, Path]]:
    found = []
    for manifest in directory.glob("snr_*/manifest.csv"):
        found.append((manifest.parent.name[len("snr_"):], manifest))
    if not found and (directory / "manifest.csv").exists():
        found.append(("", directory / "manifest.csv"))
    return sorted(found, key=lambda x: _snr_key(x[0]))


def resolve_set(name: str, env: Optional[str] = None) -> List[Tuple[str, Path]]:
    """[(snr label, manifest path)] for a set name, manifest path or directory. [] if not built."""
    path = Path(name)
    if path.suffix == ".csv" and path.exists():
        return [("", path)]
    if path.is_dir():
        return _from_dir(path)
    candidates: List[Path] = []
    try:
        if name in NOISY_SETS:
            candidates = [resolve_path(f"noisy_sets/{d}", env) for d in NOISY_SETS[name]]
        elif name in MIVIA_SETS:
            candidates = [resolve_path(f"mivia/manifests/{name}.csv", env)]
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[skip] {name}: {exc}")
        return []
    for candidate in candidates:
        if candidate.suffix == ".csv" and candidate.exists():
            return [("", candidate)]
        if candidate.is_dir():
            found = _from_dir(candidate)
            if found:
                return found
    return []


# ---------------------------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------------------------

def transcribe_manifest(manifest: Path, model, feat_cfg: dict, device, decoder=None, batch_size: int = 8,
                        num_workers: int = 0, max_utts: Optional[int] = None, data_root: str = "data",
                        env: Optional[str] = None, decode_workers: int = 0) -> Tuple[List[Dict], float]:
    """Returns (rows with id, reference, hypothesis, speaker, duration; model + decoding seconds)."""
    import torch
    from torch.utils.data import DataLoader

    from .dataset import BucketBatchSampler, SpeechDataset, collate_fn
    from .decode import batch_greedy_decode
    from .features import FeatureExtractor

    dataset = SpeechDataset(str(manifest), data_root, FeatureExtractor.from_config(feat_cfg),
                            max_items=max_utts, allow_empty_text=True, env=env)
    by_id = {r["id"]: r for r in dataset.rows}
    loader = DataLoader(dataset, batch_sampler=BucketBatchSampler(dataset.durations, batch_size, shuffle=False),
                        collate_fn=collate_fn, num_workers=num_workers)
    rows, compute, pending = [], 0.0, []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            start = time.perf_counter()
            log_probs, out_lengths = model(batch["feats"].to(device), batch["feat_lengths"])
            if decoder is None:
                hyps = batch_greedy_decode(log_probs, out_lengths)
            else:
                lp = log_probs.float().cpu().numpy()
                pending.extend(lp[i, :int(n)] for i, n in enumerate(out_lengths))
                hyps = [None] * len(batch["ids"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            compute += time.perf_counter() - start
            for uid, ref, hyp in zip(batch["ids"], batch["texts"], hyps):
                rows.append({"id": uid, "reference": ref, "hypothesis": hyp, "speaker": speaker_of(by_id[uid]),
                             "duration": float(by_id[uid]["duration"])})
    if decoder is not None:
        start = time.perf_counter()
        texts = decoder.decode_batch(pending, decode_workers)
        compute += time.perf_counter() - start
        for row, text in zip(rows, texts):
            row["hypothesis"] = text
    return rows, compute


# ---------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------

def plot_runs(out_dir: Path, metric: str = "wer") -> Optional[Path]:
    """One line per (run, set) with numeric SNRs, from every <run>/metrics.json in out_dir."""
    series = []
    for metrics_file in sorted(out_dir.glob("*/metrics.json")):
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        for test_set, by_snr in data.get("results", {}).items():
            points = sorted((float(s), m[metric]) for s, m in by_snr.items()
                            if _snr_key(s) != float("inf") and metric in m)
            clean = by_snr.get("clean", {}).get(metric)
            if len(points) >= 2:
                series.append((f"{metrics_file.parent.name} | {test_set}", points, clean))
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, points, clean in series:
        line, = ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", linewidth=2, label=label)
        if clean is not None:
            ax.axhline(clean, color=line.get_color(), linestyle=":", linewidth=1)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} vs SNR (dotted: clean)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / f"{metric}_vs_snr.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_snr(results: Dict, out_dir: str, title: str = "WER vs SNR") -> Optional[str]:
    """results: {snr: {"wer": ...}} for a single run and set."""
    points = sorted((float(s), m["wer"]) for s, m in results.items() if _snr_key(str(s)) != float("inf"))
    if not points:
        return None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", linewidth=2)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("WER")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "wer_vs_snr.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _write_predictions(path: Path, rows: List[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "snr_db", "speaker", "reference", "hypothesis", "wer", "cer"])
        for r in rows:
            has_ref = bool(normalize_text(r["reference"]))
            writer.writerow([r["id"], r["snr_db"], r["speaker"], r["reference"], r["hypothesis"],
                             round(utterance_wer(r["reference"], r["hypothesis"]), 4) if has_ref else "",
                             round(utterance_cer(r["reference"], r["hypothesis"]), 4) if has_ref else ""])


def score_hypothesis_files(args, out: Path) -> Dict:
    results = {}
    for name in args.sets:
        for snr, manifest in resolve_set(name, args.env) or []:
            metrics = evaluate_manifest(str(manifest), args.hypothesis_field, args.bootstrap)
            results.setdefault(name, {})[snr or "none"] = metrics
    (out / "metrics.json").write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["rnn", "bilstm", "wav2vec2"], help="B1 = bilstm, B2 = wav2vec2")
    p.add_argument("--checkpoint", help="default: checkpoints_in/<model>_best.pt from the environment profile")
    p.add_argument("--config", help="default: configs/config_wav2vec2.yaml for wav2vec2, else configs/config.yaml")
    p.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    p.add_argument("--lm", default=None, help="beam: medium / small / none / path to .arpa (domain LM is V1.2)")
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--beam-width", type=int)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--with-clean", action="store_true", help="add the clean test manifest to test_libri_noisy")
    p.add_argument("--hypothesis-field", help="score this existing column instead of running a model")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0, help="data loading workers")
    p.add_argument("--decode-workers", type=int, default=0, help="beam search processes (Linux)")
    p.add_argument("--max-utts", type=int, help="first N clips per manifest (smoke tests)")
    p.add_argument("--device", default="auto")
    p.add_argument("--bootstrap", type=int, default=1000, help="speaker-bootstrap resamples (0 = off)")
    p.add_argument("--seed", type=int, default=1234, help="bootstrap seed")
    p.add_argument("--out", help="default: <work>/qc")
    p.add_argument("--registry", help="default: <work>/registry.csv; 'none' to skip")
    p.add_argument("--tag", help="run name (default: <model>_<decoder>[_<lm>])")
    p.add_argument("--env", choices=["local", "kaggle"])
    args = p.parse_args(argv)

    out = Path(args.out) if args.out else work_dir(args.env) / "qc"
    out.mkdir(parents=True, exist_ok=True)

    if args.hypothesis_field:
        print(json.dumps(score_hypothesis_files(args, out), indent=2))
        return
    if not args.model:
        p.error("--model is required unless --hypothesis-field is given")
    if args.lm in V12_LMS:
        p.error("the domain LM is V1.2 scope; use --lm medium / small / none")

    import torch  # noqa: F401  (heavy imports only when a model runs)

    from .config import get_device, load_config
    from .inference import load_checkpoint_model
    from .registry import append_registry, config_hash

    cfg = load_config(args.config or ("configs/config_wav2vec2.yaml" if args.model == "wav2vec2"
                                      else "configs/config.yaml"))
    device = get_device(args.device)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else resolve_path(f"checkpoints_in/{args.model}_best.pt",
                                                                            args.env)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    model, _, ckpt = load_checkpoint_model(str(ckpt_path), device)
    feat_cfg = ckpt["config"]["features"]  # exactly the features the model was trained on

    decoder, decoding = None, {"decoder": args.decoder}
    if args.decoder == "beam":
        from .lm import build_beam_decoder, resolve_decoding

        settings = resolve_decoding(cfg, args.model, str(work_dir(args.env)), args.lm, args.alpha, args.beta,
                                    args.beam_width)
        decoder = build_beam_decoder(settings)
        decoding.update(lm=settings["lm_path"] or "none", alpha=settings["alpha"], beta=settings["beta"],
                        beam_width=settings["beam_width"])
        print(f"Beam search: LM {decoding['lm']} | alpha {decoding['alpha']} | beta {decoding['beta']} "
              f"| width {decoding['beam_width']} (from {settings['source']})")
    lm_name = Path(decoding["lm"]).stem if decoding.get("lm") not in (None, "none") else "nolm"
    run = args.tag or (f"{args.model}_{args.decoder}" + (f"_{lm_name}" if args.decoder == "beam" else ""))
    run_dir = out / run
    run_dir.mkdir(parents=True, exist_ok=True)
    registry = None if args.registry == "none" else Path(args.registry or work_dir(args.env) / "registry.csv")
    profile = load_profile(args.env)
    chash = config_hash({"features": feat_cfg, "model": ckpt.get("model_config"), "decoding": decoding})

    results: Dict[str, Dict[str, Dict]] = {}
    for name in args.sets:
        manifests = resolve_set(name, args.env)
        if args.with_clean and name == "test_libri_noisy":
            clean = resolve_path(f"manifests/{cfg['data']['test_subset']}.csv", args.env)
            if clean.exists():
                manifests.append(("clean", clean))
        if not manifests:
            print(f"[skip] {name}: not built (see python -m src.evaluate_qc --help)")
            continue
        all_rows = []
        for snr, manifest in manifests:
            rows, seconds = transcribe_manifest(
                manifest, model, feat_cfg, device, decoder, args.batch_size, args.num_workers,
                args.max_utts, cfg["data"]["root"], args.env, args.decode_workers)
            audio = sum(r["duration"] for r in rows)
            metrics = score(rows, args.bootstrap, args.seed)
            metrics.update(audio_sec=round(audio, 1), rtf=round(seconds / max(audio, 1e-9), 4),
                           sec_per_clip=round(seconds / max(len(rows), 1), 4), device=str(device))
            label = snr or "none"
            results.setdefault(name, {})[label] = metrics
            all_rows.extend({**r, "snr_db": snr} for r in rows)
            print(f"{name:<18} SNR {label:>5}: " + " ".join(f"{k}={v}" for k, v in metrics.items()
                                                          if k in ("n", "wer", "cer", "rtf", "false_record_proxy")))
            if registry is not None:
                append_registry({
                    "config_hash": chash, "checkpoint": str(ckpt_path), "model": ckpt.get("model_name", args.model),
                    "decoder": args.decoder, "lm": decoding.get("lm", ""), "env": profile["name"],
                    "seed": ckpt.get("config", {}).get("data", {}).get("seed", ""), "test_set": name,
                    "snr_db": snr, "metrics": metrics,
                }, str(registry))
        if all_rows:
            _write_predictions(run_dir / f"predictions_{name}.csv", all_rows)

    summary = {"run": run, "model": args.model, "checkpoint": str(ckpt_path), "decoding": decoding,
               "config_hash": chash, "env": profile["name"], "results": results}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for test_set, by_snr in results.items():
        if len(by_snr) > 1:
            plot_snr(by_snr, str(run_dir / test_set), title=f"{run}: WER vs SNR ({test_set})")
    for metric in ("wer", "cer"):
        path = plot_runs(out, metric)
        if path:
            print(f"Plot: {path}")
    print(f"Results: {run_dir / 'metrics.json'}" + (f" | registry: {registry}" if registry else ""))


if __name__ == "__main__":
    main()
