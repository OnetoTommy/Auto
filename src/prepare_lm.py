"""Download the official LibriSpeech 3-gram language model (OpenSLR resource 11).

Usage:
    python -m src.prepare_lm                       # -> data/lm/3-gram.pruned.1e-7.arpa
    python -m src.prepare_lm --mirror cn --data-root /content/data

The LM is trained on ~800k public-domain books (the LibriSpeech dev / test books are excluded),
so using it for evaluation on test-clean is the standard setup. Words are upper case, like our vocabulary.
"""
import argparse
import gzip
import os
import shutil

from .config import load_config
from .prepare_data import MIRRORS, _download

LM_FILES = {
    "small": "3-gram.pruned.3e-7.arpa",   # 13 MB download, fastest to load
    "medium": "3-gram.pruned.1e-7.arpa",  # 34 MB download (default)
}


def lm_path(data_root: str, size: str = "medium") -> str:
    return os.path.join(data_root, "lm", LM_FILES[size])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-root")
    p.add_argument("--mirror", choices=list(MIRRORS), default="openslr")
    p.add_argument("--size", choices=list(LM_FILES), default="medium")
    args = p.parse_args(argv)

    root = args.data_root or load_config(args.config)["data"]["root"]
    out = lm_path(root, args.size)
    if os.path.exists(out):
        print(f"[skip] {out} already exists")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gz = out + ".gz"
    url = MIRRORS[args.mirror].rsplit("/", 1)[0] + f"/11/{os.path.basename(gz)}"  # resource 11 = LMs
    print(f"Downloading {url}")
    _download(url, gz)
    print("Decompressing ...")
    with gzip.open(gz, "rb") as src, open(out + ".tmp", "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    os.replace(out + ".tmp", out)
    os.remove(gz)
    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
