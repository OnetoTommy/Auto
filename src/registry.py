"""Append reproducible V1.1 evaluations to results/registry.csv."""
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict


FIELDS = ["date", "git_commit", "config_hash", "checkpoint", "seed", "test_set", "snr_db", "metrics"]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def append_registry(row: Dict, path: str = "results/registry.csv") -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = dict(row)
    record.setdefault("date", datetime.now(timezone.utc).isoformat())
    record.setdefault("git_commit", git_commit())
    record.setdefault("config_hash", "")
    record.setdefault("checkpoint", "")
    record.setdefault("seed", "")
    record.setdefault("test_set", "")
    record.setdefault("snr_db", "")
    record["metrics"] = json.dumps(record.get("metrics", {}), sort_keys=True)
    exists = output.exists()
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: record.get(k, "") for k in FIELDS})


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="results/registry.csv")
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metrics-json", required=True)
    args = parser.parse_args(argv)
    with open(args.metrics_json, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    append_registry({"test_set": args.test_set, "checkpoint": args.checkpoint,
                     "seed": args.seed, "metrics": metrics}, args.registry)
    print(args.registry)


if __name__ == "__main__":
    main()
