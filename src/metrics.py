"""Word Error Rate and Character Error Rate.

WER = (substitutions + deletions + insertions) / number of reference words
CER = the same, counted per character (spaces included)

Corpus-level: total edits over all utterances / total reference length (same as jiwer).
"""
from rapidfuzz.distance import Levenshtein


def _rate(refs, hyps, tokenize) -> float:
    edits, total = 0, 0
    for ref, hyp in zip(refs, hyps):
        r, h = tokenize(ref), tokenize(hyp)
        edits += Levenshtein.distance(r, h)
        total += len(r)
    return edits / max(total, 1)


def wer(refs, hyps) -> float:
    return _rate(refs, hyps, str.split)


def cer(refs, hyps) -> float:
    return _rate(refs, hyps, lambda s: s)


def utterance_wer(ref: str, hyp: str) -> float:
    return wer([ref], [hyp])


def utterance_cer(ref: str, hyp: str) -> float:
    return cer([ref], [hyp])
