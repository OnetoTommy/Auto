"""CTC decoding.

greedy:      best class per frame, merge repeats, remove blanks (fast, no dictionary)
beam search: keep the best `beam_width` partial transcripts, optionally rescored by a word language model
"""
import os

import torch

from .text import BLANK_IDX, IDX2CHAR


def _collapse(indices) -> str:
    out, prev = [], None
    for i in indices:
        if i != prev and i != BLANK_IDX:
            out.append(IDX2CHAR[i])
        prev = i
    return " ".join("".join(out).split())


def greedy_decode(log_probs: torch.Tensor, length: int = None) -> str:
    """log_probs: (T, C) for one utterance."""
    if length is not None:
        log_probs = log_probs[:length]
    return _collapse(log_probs.argmax(-1).tolist())


def batch_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list:
    """log_probs: (B, T, C), lengths: (B,) -> list of strings."""
    best = log_probs.argmax(-1).cpu().tolist()
    return [_collapse(seq[:int(n)]) for seq, n in zip(best, lengths)]


class BeamSearchDecoder:
    """CTC prefix beam search, optionally scored with a KenLM n-gram language model (via pyctcdecode).

    score = log P_acoustic(text) + alpha * log P_LM(text) + beta * number_of_words
    alpha: how much to trust the language model; beta: bonus per word (stops the LM from preferring short outputs).
    """

    def __init__(self, lm_path=None, alpha=0.5, beta=1.0, beam_width=50):
        from pyctcdecode import build_ctcdecoder  # optional dependency, imported only when used

        labels = [IDX2CHAR[i] for i in range(len(IDX2CHAR))]  # "" = blank, " " = word separator
        self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm_path, alpha=alpha, beta=beta)
        self.lm_path, self.alpha, self.beta, self.beam_width = lm_path, alpha, beta, beam_width

    def set_params(self, alpha: float, beta: float):
        self.decoder.reset_params(alpha=alpha, beta=beta)
        self.alpha, self.beta = alpha, beta

    def decode(self, log_probs) -> str:
        """log_probs: (T, C) tensor or numpy array for one utterance (already cut to its length)."""
        if isinstance(log_probs, torch.Tensor):
            log_probs = log_probs.float().cpu().numpy()
        return " ".join(self.decoder.decode(log_probs, beam_width=self.beam_width).split())

    def decode_batch(self, log_probs_list, num_workers: int = 0) -> list:
        """Decode many utterances; uses a process pool on Linux (e.g. Colab) when num_workers > 1."""
        if num_workers > 1 and hasattr(os, "fork"):
            import multiprocessing as mp

            with mp.get_context("fork").Pool(num_workers) as pool:
                texts = self.decoder.decode_batch(pool, log_probs_list, beam_width=self.beam_width)
        else:
            texts = [self.decoder.decode(lp, beam_width=self.beam_width) for lp in log_probs_list]
        return [" ".join(t.split()) for t in texts]
