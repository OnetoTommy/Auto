"""Load a trained checkpoint and transcribe audio (used by the CLI and the web app)."""
import torch

from .decode import greedy_decode
from .features import FeatureExtractor
from .models import build_model


def load_checkpoint_model(path: str, device="cpu"):
    """Returns (model, feature extractor, checkpoint dict)."""
    device = torch.device(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    feat_cfg = ckpt["config"]["features"]
    model = build_model(ckpt["model_name"], ckpt["model_config"], feat_cfg.get("n_mels"))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, FeatureExtractor.from_config(feat_cfg), ckpt


@torch.no_grad()
def transcribe(source, model, extractor, device="cpu", decoder=None) -> str:
    """source: file path or file-like object (WAV / FLAC bytes).
    decoder: a BeamSearchDecoder for beam search (+ LM); None means greedy decoding."""
    wav = extractor.load_audio(source)
    if wav.numel() < extractor.sample_rate * 0.1:  # shorter than 0.1 s: nothing to recognize
        return ""
    feats = extractor.features_from_waveform(wav).unsqueeze(0).to(device)
    lengths = torch.tensor([feats.shape[1]])
    log_probs, out_lengths = model(feats, lengths)
    n = int(out_lengths[0])
    if decoder is not None:
        return decoder.decode(log_probs[0, :n])
    return greedy_decode(log_probs[0], n)
