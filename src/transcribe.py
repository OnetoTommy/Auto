"""Transcribe WAV / FLAC files from the command line.

Usage:
    python -m src.transcribe --audio path/to/audio.wav
    python -m src.transcribe --checkpoint checkpoints/rnn_best.pt --audio a.wav b.wav
    python -m src.transcribe --audio a.wav --decoder beam          # beam search + language model
"""
import argparse

from .config import get_device, load_config
from .inference import load_checkpoint_model, transcribe
from .lm import build_beam_decoder, resolve_decoding


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/bilstm_best.pt")
    p.add_argument("--audio", nargs="+", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    p.add_argument("--lm", help="small / medium / none / path to .arpa")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args(argv)

    device = get_device(args.device)
    model, extractor, ckpt = load_checkpoint_model(args.checkpoint, device)
    decoder = None
    if args.decoder == "beam":
        cfg = load_config(args.config)
        decoder = build_beam_decoder(resolve_decoding(cfg, ckpt["model_name"], cfg["paths"]["results_dir"], args.lm))
    for path in args.audio:
        text = transcribe(path, model, extractor, device, decoder)
        print(f"{path}: {text or '(no speech recognized)'}")


if __name__ == "__main__":
    main()
