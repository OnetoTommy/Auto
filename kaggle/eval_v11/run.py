"""EchoNet-QC V1.1 evaluation kernel: B1 (BiLSTM) and B2 (wav2vec 2.0), greedy and LibriSpeech-LM beam search.

Inputs (kernel-metadata.json): echonet-qc-noisy-sets, echonet-qc-mivia, echonet-qc-checkpoints.
Outputs in /kaggle/working: qc/ (metrics, predictions, plots) and registry.csv.
Launch from the laptop: scripts/kaggle_run.sh eval_v11 <tag>
"""
# __COMMON__  (scripts/kaggle_run.sh replaces this line with kaggle/common.py)

SETS = ["test_libri_noisy", "test_mivia_crf", "neg_chitchat", "neg_noise"]
SYSTEMS = [  # (model, decoder, lm)
    ("bilstm", "greedy", None),
    ("wav2vec2", "greedy", None),
    ("bilstm", "beam", "medium"),
    ("wav2vec2", "beam", "medium"),
]


def main():
    checkout()
    if any(d == "beam" for _, d, _ in SYSTEMS):
        sh(sys.executable, "-m", "src.prepare_lm", "--size", "medium")
    failed = []
    for model, decoder, lm in SYSTEMS:
        cmd = [sys.executable, "-m", "src.evaluate_qc", "--env", "kaggle", "--model", model,
               "--decoder", decoder, "--sets", *SETS, "--num-workers", "4", "--decode-workers", "4",
               "--out", f"{WORK}/qc", "--registry", f"{WORK}/registry.csv"]
        if lm:
            cmd += ["--lm", lm]
        if sh(*cmd, check=False) != 0:
            failed.append(f"{model}/{decoder}")
    sh(sys.executable, "-m", "src.compare", "--registry", f"{WORK}/registry.csv", "--out", f"{WORK}/qc", check=False)
    cleanup()
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
