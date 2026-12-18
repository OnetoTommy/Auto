"""Compare the Basic RNN and BiLSTM: metrics table and training curves.

Usage:
    python -m src.compare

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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--results-dir")
    args = p.parse_args(argv)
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
