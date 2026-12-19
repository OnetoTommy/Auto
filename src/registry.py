"""Results registry: one row per evaluation in results/registry.csv (README sections 8.1, 15.4).

Paper tables and figures are generated only from this file (python -m src.compare --registry).

Usage:
    python -m src.registry --import runs/2026-12-18_b2/      # merge rows downloaded from a Kaggle kernel
    python -m src.registry --test-set test_mivia_crf --metrics-json m.json --checkpoint ckpt.pt
    python -m src.registry --show
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

FIELDS = [
    "date", "git_commit", "config_hash", "checkpoint", "model", "decoder", "lm", "env", "seed",
    "test_set", "snr_db", "n", "wer", "cer", "wer_ci_low", "wer_ci_high", "rtf",
    "false_record_proxy", "metrics",
]
KEY_FIELDS = ("date", "git_commit", "checkpoint", "decoder", "lm", "test_set", "snr_db")
FLAT_METRICS = ("n", "wer", "cer", "wer_ci_low", "wer_ci_high", "rtf", "false_record_proxy")


def git_commit() -> str:
    """$ECHONET_COMMIT (set by Kaggle kernels), else ``git rev-parse HEAD``; '-dirty' if uncommitted."""
    if os.environ.get("ECHONET_COMMIT"):
        return os.environ["ECHONET_COMMIT"]
    repo = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                      stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src", "configs"], cwd=repo,
                                stderr=subprocess.DEVNULL)
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def read_registry(path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_all(path: Path, rows: List[Dict]) -> None:
    fields = FIELDS + [k for k in dict.fromkeys(k for r in rows for k in r) if k not in FIELDS]
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in fields} for r in rows)
    tmp.replace(path)


def make_row(row: Dict) -> Dict:
    record = dict(row)
    metrics = record.get("metrics", {})
    if isinstance(metrics, str):
        metrics = json.loads(metrics or "{}")
    record.setdefault("date", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    record.setdefault("git_commit", git_commit())
    for key in FLAT_METRICS:
        if record.get(key) in (None, "") and key in metrics:
            record[key] = metrics[key]
    record["metrics"] = json.dumps(metrics, sort_keys=True)
    return {k: ("" if v is None else v) for k, v in record.items()}


def append_registry(row: Dict, path: str = "results/registry.csv") -> Dict:
    """Append one evaluation; migrates a registry written with an older header."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = make_row(row)
    existing_header = []
    if output.exists():
        with output.open("r", newline="", encoding="utf-8") as handle:
            existing_header = next(csv.reader(handle), [])
    if existing_header and existing_header[:len(FIELDS)] == FIELDS and set(record) <= set(existing_header):
        with output.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=existing_header).writerow(
                {k: record.get(k, "") for k in existing_header})
    else:
        _write_all(output, read_registry(output) + [record])
    return record


def _key(row: Dict) -> tuple:
    return tuple(str(row.get(k, "")) for k in KEY_FIELDS)


def import_rows(sources: Iterable[str], path: str = "results/registry.csv") -> int:
    """Merge registry.csv files found under each source (file or directory). Returns rows added."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_registry(output)
    seen = {_key(r) for r in rows}
    added = 0
    for source in sources:
        source = Path(source)
        files = [source] if source.is_file() else sorted(source.rglob("registry.csv"))
        for file in files:
            if file.resolve() == output.resolve():
                continue
            for row in read_registry(file):
                if _key(row) in seen:
                    continue
                seen.add(_key(row))
                rows.append(row)
                added += 1
    _write_all(output, rows)
    return added


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default="results/registry.csv")
    p.add_argument("--import", dest="import_dirs", nargs="+", help="kernel output dirs / registry files to merge")
    p.add_argument("--show", action="store_true")
    p.add_argument("--test-set")
    p.add_argument("--snr-db", default="")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--model", default="")
    p.add_argument("--seed", default="")
    p.add_argument("--metrics-json")
    args = p.parse_args(argv)

    if args.import_dirs:
        print(f"Imported {import_rows(args.import_dirs, args.registry)} new rows into {args.registry}")
        return
    if args.show:
        for row in read_registry(args.registry):
            print(" | ".join(str(row.get(k, "")) for k in
                             ("date", "model", "decoder", "test_set", "snr_db", "wer", "cer", "false_record_proxy")))
        return
    if not (args.test_set and args.metrics_json):
        p.error("give --import, --show, or --test-set with --metrics-json")
    with open(args.metrics_json, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    append_registry({"test_set": args.test_set, "snr_db": args.snr_db, "checkpoint": args.checkpoint,
                     "model": args.model, "seed": args.seed, "metrics": metrics}, args.registry)
    print(args.registry)


if __name__ == "__main__":
    main()
