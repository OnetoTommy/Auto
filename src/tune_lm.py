"""Find the best language-model weight (alpha) and word bonus (beta) on the validation set.

Usage:
    python -m src.tune_lm --model bilstm
    python -m src.tune_lm --model bilstm --max-utts 300 --alphas 0.3 0.5 0.8 --betas 0 1 2

Runs the model once on the first N dev-clean clips, then beam-decodes them with every (alpha, beta) pair.
Tuning on dev-clean (not test-clean) keeps the test result honest.

Writes:
    results/<model>_lm_tuning.csv    WER / CER of every pair
    results/<model>_lm_params.json   the best pair; src.evaluate and the app use it automatically
"""
import argparse
import copy
import csv
import json
import os
import time

from .config import get_device, load_config
from .dataset import make_loader
from .engine import evaluate
from .inference import load_checkpoint_model
from .lm import build_beam_decoder, resolve_decoding, tuned_params_path
from .metrics import cer, wer


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["rnn", "bilstm", "wav2vec2"], required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-root")
    p.add_argument("--checkpoint-dir")
    p.add_argument("--results-dir")
    p.add_argument("--device")
    p.add_argument("--lm", help="small / medium / path to .arpa (default: decoding.lm in config)")
    p.add_argument("--max-utts", type=int, default=500, help="dev-clean clips used for tuning")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 1.0, 1.5])
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0])
    p.add_argument("--beam-width", type=int)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    ckpt_dir = args.checkpoint_dir or cfg["paths"]["checkpoint_dir"]
    results_dir = args.results_dir or cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    device = get_device(args.device or cfg["training"].get("device", "auto"))
    ckpt_path = args.checkpoint or os.path.join(ckpt_dir, f"{args.model}_best.pt")

    model, _, ckpt = load_checkpoint_model(ckpt_path, device)
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["features"] = ckpt["config"]["features"]
    split = cfg["data"]["valid_subset"]
    loader = make_loader(eval_cfg, split, train=False, max_items=args.max_utts)
    res = evaluate(model, loader, ctc=None, device=device, desc=f"model on {split}", keep_log_probs=True)
    refs, lps = res["refs"], res["log_probs"]
    print(f"{len(refs)} clips from {split} | greedy WER {res['wer']:.4f} | CER {res['cer']:.4f}")

    settings = resolve_decoding(cfg, args.model, results_dir, lm=args.lm, beam_width=args.beam_width,
                                use_tuned=False)
    if settings["lm_path"] is None:
        raise SystemExit("Tuning alpha / beta needs a language model (--lm small / medium).")
    print(f"Loading LM {settings['lm_path']} ...")
    beam = build_beam_decoder(settings)

    rows = []
    for alpha in args.alphas:
        for beta in args.betas:
            t0 = time.time()
            beam.set_params(alpha, beta)
            hyps = beam.decode_batch(lps, settings["num_workers"])
            row = {"alpha": alpha, "beta": beta, "wer": round(wer(refs, hyps), 4),
                   "cer": round(cer(refs, hyps), 4), "sec": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"alpha {alpha:<4} beta {beta:<4} | WER {row['wer']:.4f} | CER {row['cer']:.4f} | {row['sec']}s")

    with open(os.path.join(results_dir, f"{args.model}_lm_tuning.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    best = min(rows, key=lambda r: (r["wer"], r["cer"]))
    out = tuned_params_path(results_dir, args.model)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"alpha": best["alpha"], "beta": best["beta"], "valid_wer": best["wer"], "valid_cer": best["cer"],
                   "greedy_valid_wer": round(res["wer"], 4), "num_utterances": len(refs),
                   "lm": settings["lm_path"], "beam_width": settings["beam_width"]}, f, indent=2)
    print(f"\nBest: alpha {best['alpha']} beta {best['beta']} | WER {best['wer']:.4f} "
          f"(greedy {res['wer']:.4f}) -> saved {out}")


if __name__ == "__main__":
    main()
