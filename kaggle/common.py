"""Shared bootstrap for Kaggle kernels; scripts/kaggle_run.sh inlines it into each run.py.

Placeholders __REPO_URL__ and __COMMIT__ are filled in by scripts/kaggle_run.sh, so every kernel
version runs one fixed commit, which is also written into every registry row ($ECHONET_COMMIT).
The repository is public, so the kernel clones it without credentials (internet must be on).
"""
import os
import shutil
import subprocess
import sys

REPO_URL = "__REPO_URL__"
COMMIT = "__COMMIT__"
WORK = "/kaggle/working"
CLONE = os.path.join(WORK, "echonet-qc")


def sh(*cmd, check=True, cwd=CLONE):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(list(cmd), cwd=cwd, check=check).returncode


def checkout():
    if "__" in REPO_URL or "__" in COMMIT:
        sys.exit("Launch this kernel with scripts/kaggle_run.sh, which fills in the repository and commit.")
    if os.path.isdir(CLONE):
        shutil.rmtree(CLONE)
    subprocess.run(["git", "clone", "--quiet", REPO_URL, CLONE], check=True)
    sh("git", "checkout", "--quiet", COMMIT)
    sh(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt")
    os.environ["ECHONET_ENV"] = "kaggle"
    os.environ["ECHONET_COMMIT"] = COMMIT


def cleanup():
    """Keep only results in /kaggle/working (the clone would count against the 20 GB output)."""
    shutil.rmtree(CLONE, ignore_errors=True)
