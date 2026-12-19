"""EchoNet-QC data kernel (CPU): noise + RIRs, LibriSpeech manifests, test_libri_noisy, neg_noise and MIVIA.

Inputs: nhattruongdev/musan-noise, victorling/librispeech-clean (internet on for RIRs and MIVIA).
Outputs in /kaggle/working, each published as a private dataset version:
    noise/   -> echonet-qc-noise        (noise_splits.csv, musan/..., rir/...)
    noisy/   -> echonet-qc-noisy-sets   (test_libri_noisy/snr_*/..., neg_noise/...)
    mivia/   -> echonet-qc-mivia        (audio/..., manifests/test_mivia_crf.csv, neg_chitchat.csv)
Launch from the laptop: scripts/kaggle_run.sh build_noise <tag>
"""
# __COMMON__  (scripts/kaggle_run.sh replaces this line with kaggle/common.py)

SNRS = ["-5", "0", "5", "10", "20"]


def main():
    checkout()
    py = sys.executable
    sh(py, "-m", "src.prepare_noise", "--env", "kaggle", "--sources", "musan", "rirs", "--download", "rirs", "--yes")
    sh(py, "-m", "src.prepare_data", "--env", "kaggle")
    sh(py, "-m", "src.make_noisy_sets", "--env", "kaggle", "--manifest", f"{WORK}/manifests/test-clean.csv",
       "--noise-split", "test", "--snrs", *SNRS, "--seed", "1234", "--name", "test_libri_noisy")
    sh(py, "-m", "src.make_noisy_sets", "--env", "kaggle", "--neg-noise", "--n", "200", "--seed", "1234",
       "--name", "neg_noise")
    # MIVIA: the archive layout is undocumented, so print it; check the log before publishing echonet-qc-mivia.
    if sh(py, "-m", "src.prepare_external", "--env", "kaggle", "--mivia", "--download", "testset", "--yes",
          "--inspect", check=False) == 0:
        sh(py, "-m", "src.prepare_external", "--env", "kaggle", "--mivia", check=False)
    shutil.rmtree(f"{WORK}/mivia_raw", ignore_errors=True)
    shutil.rmtree(f"{WORK}/raw", ignore_errors=True)
    cleanup()


if __name__ == "__main__":
    main()
