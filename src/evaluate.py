"""Evaluate a trained checkpoint on a test split (WER / CER).

Usage:
    python -m src.evaluate --model bilstm
    python -m src.evaluate --model rnn --split test-clean
    python -m src.evaluate --model bilstm --checkpoint path/to/bilstm_best.pt
    python -m src.evaluate --model bilstm --decoder beam              # beam search + 3-gram LM
    python -m src.evaluate --model bilstm --decoder beam --lm none    # beam search without LM

Writes (in paths.results_dir), with a suffix "" (greedy), "_beam" (no LM) or "_beam_lm":
    <model>_test_metrics<suffix>.json       overall WER, CER, params, speed
    <model>_test_predictions<suffix>.csv    per-utterance reference, prediction, WER, CER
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
from .lm import build_beam_decoder, resolve_decoding
from .metrics import cer, utterance_cer, utterance_wer, wer
from .models import count_parameters


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["rnn", "bilstm", "wav2vec2"], required=True)
    p.add_argument("--checkpoint", help="default: <checkpoint_dir>/<model>_best.pt")
    p.add_argument("--split", help="manifest name, default: data.test_subset")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-root")
    p.add_argument("--checkpoint-dir")
    p.add_argument("--results-dir")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--device")
    p.add_argument("--max-utts", type=int, help="evaluate only the first N clips (debugging)")
    p.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    p.add_argument("--lm", help="small / medium / none / path to .arpa (default: decoding.lm in config)")
    p.add_argument("--alpha", type=float, help="LM weight (default: tuned value or config)")
    p.add_argument("--beta", type=float, help="word bonus (default: tuned value or config)")
    p.add_argument("--beam-width", type=int)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    ckpt_dir = args.checkpoint_dir or cfg["paths"]["checkpoint_dir"]
    results_dir = args.results_dir or cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    split = args.split or cfg["data"]["test_subset"]
    ckpt_path = args.checkpoint or os.path.join(ckpt_dir, f"{args.model}_best.pt")
    device = get_device(args.device or cfg["training"].get("device", "auto"))

    model, _, ckpt = load_checkpoint_model(ckpt_path, device)
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["features"] = ckpt["config"]["features"]  # use exactly the features the model was trained on
    loader = make_loader(eval_cfg, split, train=False, max_items=args.max_utts, batch_size=args.batch_size)

    beam = None
    if args.decoder == "beam":
        settings = resolve_decoding(cfg, args.model, results_dir, args.lm, args.alpha, args.beta, args.beam_width)
        print(f"Beam search: width {settings['beam_width']} | LM {settings['lm_path'] or 'none'} | "
              f"alpha {settings['alpha']} | beta {settings['beta']} (from {settings['source']})")
        beam = build_beam_decoder(settings)
        suffix = "_beam_lm" if settings["lm_path"] else "_beam"
    else:
        suffix = ""

    t0 = time.time()
    res = evaluate(model, loader, ctc=None, device=device, desc=f"eval {split}", keep_log_probs=beam is not None)
    if beam is not None:
        print(f"Greedy WER {res['wer']:.4f} | CER {res['cer']:.4f}. Beam decoding {len(res['log_probs'])} clips ...")
        res["hyps"] = beam.decode_batch(res["log_probs"], settings["num_workers"])
        res["wer"], res["cer"] = wer(res["refs"], res["hyps"]), cer(res["refs"], res["hyps"])
    elapsed = time.time() - t0
    audio_sec = sum(loader.dataset.durations)

    metrics = {
        "model": args.model,
        "checkpoint": ckpt_path,
        "split": split,
        "num_utterances": len(res["refs"]),
        "audio_hours": round(audio_sec / 3600, 3),
        "wer": round(res["wer"], 4),
        "cer": round(res["cer"], 4),
        "num_params": count_parameters(model),
        "best_epoch": ckpt.get("epoch"),
        "valid_wer": ckpt.get("valid_wer"),
        "eval_time_sec": round(elapsed, 1),
        "real_time_factor": round(elapsed / max(audio_sec, 1e-9), 4),
        "device": str(device),
        "decoder": args.decoder,
    }
    if beam is not None:
        metrics.update(lm=settings["lm_path"], alpha=beam.alpha, beta=beam.beta, beam_width=beam.beam_width)
    with open(os.path.join(results_dir, f"{args.model}_test_metrics{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pred_path = os.path.join(results_dir, f"{args.model}_test_predictions{suffix}.csv")
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "reference", "prediction", "wer", "cer"])
        for uid, ref, hyp in zip(res["ids"], res["refs"], res["hyps"]):
            w.writerow([uid, ref, hyp, round(utterance_wer(ref, hyp), 4), round(utterance_cer(ref, hyp), 4)])

    print(json.dumps(metrics, indent=2))
    print(f"Predictions written to {pred_path}")


if __name__ == "__main__":
    main()
