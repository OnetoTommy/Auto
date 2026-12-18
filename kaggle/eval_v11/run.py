"""Kaggle entry point for V1.1 evaluation."""
import argparse

from src.evaluate_qc import main as evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", required=True)
    parser.add_argument("--out", default="/kaggle/working/results/qc")
    parser.add_argument("--hypothesis-field", default="hypothesis")
    args = parser.parse_args()
    evaluate([
        "--sets", *args.sets,
        "--out", args.out,
        "--hypothesis-field", args.hypothesis_field,
        "--env", "kaggle",
    ])


if __name__ == "__main__":
    main()
