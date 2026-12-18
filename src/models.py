"""Models trained with CTC: Basic RNN baseline, BiLSTM, and fine-tuned wav2vec 2.0.

The RNN and BiLSTM share the same input (Log-Mel features), the same optional conv front-end,
and the same output (log-probabilities over 29 classes), so only the recurrent layer differs.
wav2vec 2.0 takes the raw waveform and produces the same 29-class output, so training,
decoding (greedy / beam search + LM), evaluation and the app work unchanged.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .text import BLANK_IDX, NUM_CLASSES


class ConvFrontend(nn.Module):
    """Stride-2 Conv1d: halves the number of time steps and extracts local patterns."""

    def __init__(self, n_mels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, n_mels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(n_mels),
            nn.GELU(),
        )

    def forward(self, x, lengths):
        x = self.net(x.transpose(1, 2)).transpose(1, 2)
        lengths = (lengths - 1) // 2 + 1  # ceil(L / 2)
        return x, lengths


class _RecurrentCTC(nn.Module):
    bidirectional = False

    def __init__(self, n_mels=80, hidden_size=256, num_layers=3, dropout=0.3,
                 conv_frontend=True, n_classes=NUM_CLASSES):
        super().__init__()
        self.frontend = ConvFrontend(n_mels) if conv_frontend else None
        self.rnn = self.make_rnn(n_mels, hidden_size, num_layers, dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size * (2 if self.bidirectional else 1), n_classes)

    def make_rnn(self, input_size, hidden_size, num_layers, dropout):
        raise NotImplementedError

    def forward(self, x, lengths):
        """x: (B, T, n_mels), lengths: (B,) on CPU -> log_probs (B, T', C), out_lengths (B,)."""
        if self.frontend is not None:
            x, lengths = self.frontend(x, lengths)
        # Packing keeps padding out of the recurrence (important for the backward direction).
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.fc(out).float().log_softmax(-1), lengths


class RNNModel(_RecurrentCTC):
    """Baseline: stacked vanilla RNN (tanh), reads left to right only."""

    bidirectional = False

    def make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True,
                      dropout=dropout, nonlinearity="tanh")


class BiLSTMModel(_RecurrentCTC):
    """Main model: stacked bidirectional LSTM, uses past and future context."""

    bidirectional = True

    def make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True,
                       dropout=dropout, bidirectional=True)


class Wav2Vec2CTC(nn.Module):
    """wav2vec 2.0 encoder, self-supervised pretrained on 960 h of *unlabeled* LibriSpeech,
    with a new linear CTC head over our 29 characters. Fine-tuned on the same 10 h as the other models.

    raw waveform -> CNN feature encoder (frozen, 20 ms frames) -> 12 Transformer layers -> 29 classes
    """

    HF_KEYS = ("mask_time_prob", "mask_time_length", "layerdrop", "hidden_dropout", "attention_dropout",
               "activation_dropout", "feat_proj_dropout", "final_dropout")

    def __init__(self, pretrained="facebook/wav2vec2-base", freeze_feature_encoder=True, hf_config=None, **overrides):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2ForCTC  # optional dependency

        if hf_config is not None:  # rebuilding a fine-tuned checkpoint: architecture only, no download
            self.w2v = Wav2Vec2ForCTC(Wav2Vec2Config.from_dict(hf_config))
        else:
            kw = {k: v for k, v in overrides.items() if k in self.HF_KEYS}
            self.w2v = Wav2Vec2ForCTC.from_pretrained(
                pretrained, vocab_size=NUM_CLASSES, pad_token_id=BLANK_IDX,
                ctc_loss_reduction="mean", ctc_zero_infinity=True,
                ignore_mismatched_sizes=True, **kw)  # always a fresh 29-class CTC head
        if freeze_feature_encoder:
            self.w2v.freeze_feature_encoder()
        # Saved in the checkpoint so the model can be rebuilt offline.
        self.model_config = {"pretrained": pretrained, "freeze_feature_encoder": freeze_feature_encoder,
                             "hf_config": self.w2v.config.to_dict()}

    def forward(self, x, lengths):
        """x: (B, samples) normalized waveform, zero-padded; lengths: (B,) samples -> log_probs (B, T', C)."""
        logits = self.w2v(x).logits
        out_lengths = self.w2v._get_feat_extract_output_lengths(lengths.cpu()).long()
        return logits.float().log_softmax(-1), out_lengths


MODELS = {"rnn": RNNModel, "bilstm": BiLSTMModel, "wav2vec2": Wav2Vec2CTC}
MODEL_KEYS = ("hidden_size", "num_layers", "dropout", "conv_frontend")
SELF_CONTAINED = {"wav2vec2"}  # does not use the shared RNN settings or n_mels


def resolve_model_config(cfg: dict, name: str) -> dict:
    """Shared model settings, plus any per-model overrides under model.<name>."""
    if name in SELF_CONTAINED:
        return dict(cfg["model"].get(name) or {})
    shared = {k: cfg["model"][k] for k in MODEL_KEYS if k in cfg["model"]}
    shared.update(cfg["model"].get(name) or {})
    return shared


def build_model(name: str, model_cfg: dict, n_mels: int) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODELS)}")
    if name in SELF_CONTAINED:
        return MODELS[name](**model_cfg)
    return MODELS[name](n_mels=n_mels, **model_cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
