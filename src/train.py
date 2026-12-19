"""Train the Basic RNN or BiLSTM model with CTC loss.

Usage:
    python -m src.train --model bilstm
    python -m src.train --model rnn
    python -m src.train --model wav2vec2 --config config_wav2vec2.yaml   # fine-tune wav2vec 2.0
    python -m src.train --model bilstm --resume                  # continue after a disconnect
    python -m src.train --model bilstm --max-train-utts 64 --max-valid-utts 32 --epochs 1   # quick smoke test

Saves (in paths.checkpoint_dir):
    <model>_best.pt   lowest validation WER so far (used by evaluation and the app)
    <model>_last.pt   latest epoch, with optimizer state, for --resume
Logs (in paths.results_dir):
    <model>_history.csv   per-epoch train loss, valid loss, valid WER / CER, lr, time
"""
import argparse
import csv
import math
import os
import time

import torch
import torch.nn as nn

from .config import get_device, load_config, set_seed
from .dataset import make_loader
from .engine import evaluate, make_scaler, train_one_epoch
from .models import build_model, count_parameters, resolve_model_config
from .prepare_data import train_manifest_name
from .text import BLANK_IDX

HISTORY_FIELDS = ["epoch", "train_loss", "valid_loss", "valid_wer", "valid_cer", "lr", "epoch_time_sec"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["rnn", "bilstm", "wav2vec2"], required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-root", help="override data.root")
    p.add_argument("--checkpoint-dir", help="override paths.checkpoint_dir")
    p.add_argument("--results-dir", help="override paths.results_dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--device", help="auto / cuda / mps / cpu")
    p.add_argument("--resume", action="store_true", help="continue from <model>_last.pt if it exists")
    p.add_argument("--max-train-utts", type=int, help="use only the first N training clips (debugging)")
    p.add_argument("--max-valid-utts", type=int, help="use only the first N validation clips (debugging)")
    return p.parse_args(argv)


def apply_overrides(cfg, args):
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.checkpoint_dir:
        cfg["paths"]["checkpoint_dir"] = args.checkpoint_dir
    if args.results_dir:
        cfg["paths"]["results_dir"] = args.results_dir
    for key in ("epochs", "batch_size", "lr", "num_workers", "device"):
        value = getattr(args, key)
        if value is not None:
            cfg["training"][key] = value
    return cfg


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # never leaves a half-written checkpoint if the session dies


def write_history(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        w.writerows(history)


def main(argv=None):
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args)
    tcfg = cfg["training"]
    set_seed(cfg["data"]["seed"])
    device = get_device(tcfg.get("device", "auto"))
    use_amp = bool(tcfg.get("amp")) and device.type == "cuda"
    if args.model == "wav2vec2" and device.type == "cpu" and tcfg.get("device") != "cpu":
        raise SystemExit(
            "No GPU found. Fine-tuning wav2vec 2.0 on a CPU takes about 10 hours per epoch.\n"
            "On Colab: Runtime -> Change runtime type -> T4 GPU, reconnect, and rerun the setup cells.\n"
            "(Pass --device cpu to force CPU training anyway.)")

    ckpt_dir, results_dir = cfg["paths"]["checkpoint_dir"], cfg["paths"]["results_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, f"{args.model}_best.pt")
    last_path = os.path.join(ckpt_dir, f"{args.model}_last.pt")
    history_path = os.path.join(results_dir, f"{args.model}_history.csv")

    train_loader = make_loader(cfg, train_manifest_name(cfg), train=True, max_items=args.max_train_utts)
    valid_loader = make_loader(cfg, cfg["data"]["valid_subset"], train=False, max_items=args.max_valid_utts)

    model_cfg = resolve_model_config(cfg, args.model)
    model = build_model(args.model, model_cfg, cfg["features"].get("n_mels")).to(device)
    model_cfg = getattr(model, "model_config", model_cfg)  # wav2vec2 adds its full architecture config
    num_params = count_parameters(model)

    epochs = tcfg["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=tcfg["lr"], total_steps=epochs * len(train_loader), pct_start=0.15)
    scaler = make_scaler(use_amp)
    ctc = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)

    start_epoch, best_wer, best_loss, bad_epochs, history = 1, math.inf, math.inf, 0, []
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        start_epoch = state["epoch"] + 1
        best_wer, bad_epochs, history = state["best_wer"], state["bad_epochs"], state["history"]
        best_loss = state.get("best_loss", math.inf)
        print(f"Resumed from {last_path} (epoch {state['epoch']}, best valid WER {best_wer:.4f})")
    elif args.resume:
        print(f"No checkpoint at {last_path}; starting from scratch.")

    print(f"Model: {args.model} | params: {num_params:,} | device: {device} | amp: {use_amp}")
    print(f"Train clips: {len(train_loader.dataset)} | valid clips: {len(valid_loader.dataset)} "
          f"| batches/epoch: {len(train_loader)}")

    patience = tcfg["early_stopping_patience"]
    min_epochs = tcfg.get("min_epochs", 0)
    if bad_epochs >= patience and start_epoch > min_epochs:
        print("Early stopping was already reached for this run. Nothing to do.")
        return
    if start_epoch > epochs:
        print(f"Already trained for {epochs} epochs. Increase --epochs to continue.")
        return

    for epoch in range(start_epoch, epochs + 1):
        train_loader.batch_sampler.set_epoch(epoch)
        if train_loader.dataset.wave_augment is not None:  # curriculum SNR schedules (pem / gaussian_pem)
            train_loader.dataset.wave_augment.set_epoch(epoch)
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, ctc, device,
                                     tcfg["grad_clip"], use_amp, desc=f"epoch {epoch}/{epochs}")
        val = evaluate(model, valid_loader, ctc, device, use_amp)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "valid_loss": round(val["loss"], 4),
            "valid_wer": round(val["wer"], 4),
            "valid_cer": round(val["cer"], 4),
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            "epoch_time_sec": round(elapsed, 1),
        })
        write_history(history_path, history)

        print(f"epoch {epoch:>3} | train loss {train_loss:.3f} | valid loss {val['loss']:.3f} "
              f"| WER {val['wer']:.3f} | CER {val['cer']:.3f} | {elapsed:.0f}s")
        for ref, hyp in list(zip(val["refs"], val["hyps"]))[: tcfg.get("log_examples", 3)]:
            print(f"    REF: {ref}\n    HYP: {hyp or '(empty)'}")

        if val["wer"] < best_wer:
            best_wer, bad_epochs = val["wer"], 0
            save_atomic({
                "model_name": args.model,
                "model_config": model_cfg,
                "config": cfg,
                "model_state": model.state_dict(),
                "epoch": epoch,
                "valid_wer": val["wer"],
                "valid_cer": val["cer"],
                "num_params": num_params,
            }, best_path)
            print(f"  new best valid WER -> saved {best_path}")
        elif val["loss"] < best_loss:
            bad_epochs = 0  # WER can sit at 1.0 for a while (all-blank output) while the loss still improves
        else:
            bad_epochs += 1
        best_loss = min(best_loss, val["loss"])

        save_atomic({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "best_wer": best_wer,
            "bad_epochs": bad_epochs,
            "best_loss": best_loss,
            "history": history,
        }, last_path)

        if bad_epochs >= patience and epoch >= min_epochs:
            print(f"Early stopping: no improvement in valid WER or loss for {patience} epochs.")
            break

    print(f"Done. Best valid WER: {best_wer:.4f} | checkpoint: {best_path}")


if __name__ == "__main__":
    main()
