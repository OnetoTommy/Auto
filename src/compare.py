"""Compare the Basic RNN and BiLSTM: metrics table and training curves.

Usage:
    python -m src.compare
    python -m src.compare --registry            # tables and figures from results/registry.csv only

Reads  results/<model>_history.csv, results/<model>_test_metrics.json
       and (if present) results/<model>_test_metrics_beam_lm.json
Writes results/comparison.csv, results/loss_curves.png, results/wer_curves.png
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import load_config  # noqa: E402

MODELS = [("rnn", "Basic RNN"), ("bilstm", "BiLSTM"), ("wav2vec2", "wav2vec 2.0")]
COLORS = {"rnn": "#5B6B7A", "bilstm": "#0E9AA7", "wav2vec2": "#F29E1F"}


def read_history(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_curves(histories, keys, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, label in MODELS:
        h = histories.get(name)
        if not h:
            continue
        epochs = [r["epoch"] for r in h]
        for key, style in keys:
            ax.plot(epochs, [r[key] for r in h], style, color=COLORS[name], linewidth=2,
                    label=f"{label} ({key.replace('_', ' ')})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def registry_tables(registry_path, out_dir):
    """Latest registry row per (model, decoder, lm, test set, SNR) -> summary CSV + WER/CER vs SNR plots."""
    from .registry import read_registry

    rows = read_registry(registry_path)
    if not rows:
        print(f"No rows in {registry_path}. Run python -m src.evaluate_qc first.")
        return None
    latest = {}
    for r in sorted(rows, key=lambda r: r.get("date", "")):
        lm = os.path.basename(r.get("lm", "") or "") if r.get("decoder") == "beam" else ""
        system = " ".join(x for x in (r.get("model", ""), r.get("decoder", ""), lm) if x)
        latest[(system, r.get("test_set", ""), r.get("snr_db", ""))] = r
    os.makedirs(out_dir, exist_ok=True)
    fields = ["system", "test_set", "snr_db", "n", "wer", "wer_ci_low", "wer_ci_high", "cer", "rtf",
              "false_record_proxy", "git_commit", "date"]
    table = [{"system": k[0], **{f: r.get(f, "") for f in fields if f != "system"}}
             for k, r in sorted(latest.items(), key=lambda kv: (kv[0][1], kv[0][0], _snr_sort(kv[0][2])))]
    out_csv = os.path.join(out_dir, "registry_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    for metric in ("wer", "cer"):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        drawn = 0
        for system, test_set in sorted({(k[0], k[1]) for k in latest}):
            pts = sorted((float(k[2]), float(r[metric])) for k, r in latest.items()
                         if k[0] == system and k[1] == test_set and _is_number(k[2]) and r.get(metric))
            if len(pts) < 2:
                continue
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", linewidth=2, label=f"{system} | {test_set}")
            if metric == "wer" and all(latest[(system, test_set, _fmt(x))].get("wer_ci_low")
                                       and latest[(system, test_set, _fmt(x))].get("wer_ci_high") for x, _ in pts):
                lo = [float(latest[(system, test_set, _fmt(x))].get("wer_ci_low") or y) for x, y in pts]
                hi = [float(latest[(system, test_set, _fmt(x))].get("wer_ci_high") or y) for x, y in pts]
                ax.fill_between([x for x, _ in pts], lo, hi, alpha=0.15)
            drawn += 1
        if drawn:
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(metric.upper())
            ax.set_title(f"{metric.upper()} vs SNR (registry; bands where available: 95% speaker-bootstrap CI)" if metric == "wer"
                         else f"{metric.upper()} vs SNR (registry)")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"registry_{metric}_vs_snr.png"), dpi=150)
        plt.close(fig)

    for row in table:
        print("  ".join(str(row[c]) for c in ("system", "test_set", "snr_db", "wer", "cer", "false_record_proxy")))
    print(f"\nWrote {out_csv} and registry_*_vs_snr.png in {out_dir}")
    return out_csv


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _snr_sort(value):
    return float(value) if _is_number(value) else float("inf")


def _fmt(x: float) -> str:
    return f"{x:g}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--results-dir")
    p.add_argument("--registry", nargs="?", const="results/registry.csv",
                   help="build tables/figures from the registry (default path results/registry.csv)")
    p.add_argument("--out", default="results/qc", help="--registry output directory")
    args = p.parse_args(argv)
    if args.registry:
        registry_tables(args.registry, args.out)
        return
    results_dir = args.results_dir or load_config(args.config)["paths"]["results_dir"]

    histories, rows = {}, []
    for name, label in MODELS:
        h = read_history(os.path.join(results_dir, f"{name}_history.csv"))
        m = read_json(os.path.join(results_dir, f"{name}_test_metrics.json"))
        lm = read_json(os.path.join(results_dir, f"{name}_test_metrics_beam_lm.json"))
        if h:
            histories[name] = h
        if not h and not m:
            if name != "wav2vec2":  # optional model
                print(f"[skip] no results for {label}")
            continue
        rows.append({
            "model": label,
            "params": m["num_params"] if m else "",
            "test_wer": m["wer"] if m else "",
            "test_cer": m["cer"] if m else "",
            "test_wer_lm": lm["wer"] if lm else "",
            "test_cer_lm": lm["cer"] if lm else "",
            "best_valid_wer": min(r["valid_wer"] for r in h) if h else "",
            "epochs_trained": len(h) if h else "",
            "time_per_epoch_sec": round(sum(r["epoch_time_sec"] for r in h) / len(h), 1) if h else "",
            "real_time_factor": m["real_time_factor"] if m else "",
        })

    if not rows:
        print(f"No results found in {results_dir}. Train and evaluate the models first.")
        return

    out_csv = os.path.join(results_dir, "comparison.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if histories:
        plot_curves(histories, [("train_loss", "-"), ("valid_loss", "--")], "CTC loss",
                    "Training and validation loss", os.path.join(results_dir, "loss_curves.png"))
        plot_curves(histories, [("valid_wer", "-")], "WER", "Validation WER per epoch",
                    os.path.join(results_dir, "wer_curves.png"))

    cols = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(wd) for c, wd in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(wd) for c, wd in zip(cols, widths)))
    print(f"\nWrote {out_csv}" + (", loss_curves.png, wer_curves.png" if histories else ""))


if __name__ == "__main__":
    main()
