"""Shared training / evaluation loops."""
import contextlib

import torch
from tqdm import tqdm

from .decode import batch_greedy_decode
from .metrics import cer, wer


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def ctc_loss(ctc, log_probs, out_lengths, labels, label_lengths, device):
    lp = log_probs.transpose(0, 1)  # CTC expects (T, B, C)
    if device.type == "mps":        # CTC loss is not implemented on MPS
        lp, labels = lp.cpu(), labels.cpu()
    return ctc(lp, labels, out_lengths, label_lengths)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, ctc, device, grad_clip, use_amp, desc="train"):
    model.train()
    total, count, skipped = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, leave=False)
    for batch in bar:
        feats = batch["feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, use_amp):
            log_probs, out_lengths = model(feats, batch["feat_lengths"])
        loss = ctc_loss(ctc, log_probs, out_lengths, labels, batch["label_lengths"], device)
        if not torch.isfinite(loss):
            skipped += 1
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None and scheduler.last_epoch < scheduler.total_steps:
            scheduler.step()
        total += loss.item()
        count += 1
        bar.set_postfix(loss=f"{total / count:.3f}")
    if skipped:
        print(f"  warning: skipped {skipped} batches with non-finite loss")
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader, ctc, device, use_amp=False, desc="valid", keep_log_probs=False):
    """Returns loss, WER, CER (greedy decoding) and the per-utterance references / predictions.

    keep_log_probs=True also returns each utterance's (T, C) log-probabilities as numpy arrays,
    so they can be decoded again with beam search without rerunning the model.
    """
    model.eval()
    total, count = 0.0, 0
    ids, refs, hyps, all_lp = [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        feats = batch["feats"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with autocast(device, use_amp):
            log_probs, out_lengths = model(feats, batch["feat_lengths"])
        if ctc is not None:
            loss = ctc_loss(ctc, log_probs, out_lengths, labels, batch["label_lengths"], device)
            if torch.isfinite(loss):
                total += loss.item()
                count += 1
        hyps.extend(batch_greedy_decode(log_probs, out_lengths))
        if keep_log_probs:
            lp = log_probs.float().cpu().numpy()
            all_lp.extend(lp[i, :int(n)] for i, n in enumerate(out_lengths))
        refs.extend(batch["texts"])
        ids.extend(batch["ids"])
    return {
        "loss": total / max(count, 1),
        "wer": wer(refs, hyps),
        "cer": cer(refs, hyps),
        "ids": ids,
        "refs": refs,
        "hyps": hyps,
        "log_probs": all_lp,
    }
