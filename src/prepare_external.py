"""Prepare the MIVIA Speech Command dataset (FELICE project, Zenodo doi:10.5281/zenodo.14771083, CC BY 4.0).

V1.1 builds three things from it (README sections 5.1, 5.3):
    test_mivia_crf   real test set recorded at CRF; transcripts = command text     -> WER on real factory audio
    neg_chitchat     negative samples (workers' normal speech)                      -> false-record proxy
    mivia noise      industrial noise recordings, split per recording file          -> added to noise_splits.csv

Usage:
    python -m src.prepare_external --mivia --download testset     # 364 MB; asks before downloading
    python -m src.prepare_external --mivia --inspect              # show the extracted layout first
    python -m src.prepare_external --mivia                        # build manifests from <mivia_raw>/testset
    python -m src.prepare_external --mivia --labels labels.csv --text-column command \
        --negative-pattern negative --noise-dir <dir with industrial noise wavs>

The Zenodo page does not document the layout inside the archives, so this script does not assume one:
- Transcripts come from --labels, else from a CSV/TSV found in the test directory that has a file
  column (file/filename/path/audio/wav) and a text column (text/command/transcript/sentence/label),
  else from the parent folder name. When a table exists, unmatched commands are excluded. Use --commands to map class ids to command sentences.
- Clips whose path contains a --negative-pattern (default: negative, unknown, other, chitchat,
  background, speech_neg) go to neg_chitchat.
- Run --inspect first and check the printed summary; pass explicit options when the guess is wrong.
Text is normalized to the 29-class vocabulary; digits are spelled out first. Clips whose transcript is
empty after normalization are dropped from test_mivia_crf (they cannot be scored) and counted.
The CLI selects English when a language column exists. Use --language to require a language column.

The Murgia et al. test set (--murgia) is V2.0 and not built here.
"""
import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import soundfile as sf

from .env import output_root, resolve_path, root_dir, to_logical
from .noise_aug import SAMPLE_RATE, load_mono
from .prepare_data import write_manifest
from .prepare_noise import confirm, prepare_noise_dir, remote_size
from .text import normalize_text, number_to_words

ZENODO = "https://zenodo.org/records/14771083/files/{name}?download=1"
ARCHIVES = {
    "testset": ("testset.zip", "364 MB"),
    "train_with_synth": ("speech_command_dataset_with_synth.zip", "7.0 GB"),
    "train_without_synth": ("speech_command_dataset_without_synth.zip", "7.8 GB"),
}
AUDIO = {".wav", ".flac", ".ogg", ".mp3"}
FILE_COLUMNS = ("file", "filename", "file_name", "path", "audio", "wav", "audio_path", "name")
TEXT_COLUMNS = ("text", "command", "transcript", "transcription", "sentence", "utterance", "label", "class")
LANG_COLUMNS = ("language", "lang", "locale")
NEGATIVE_PATTERNS = ("negative", "unknown", "other", "chitchat", "background", "speech_neg")


# ---------------------------------------------------------------------------------------------
# Text and labels
# ---------------------------------------------------------------------------------------------

def spell_numbers(text: str) -> str:
    """'2 mm' -> 'TWO mm', '0.5' -> 'ZERO POINT FIVE' (numbers < 1000)."""
    def repl(match):
        value = float(match.group(0))
        return f" {number_to_words(value)} " if value < 1000 else match.group(0)
    return re.sub(r"\d+(?:\.\d+)?", repl, text)


def normalize_transcript(text: str) -> str:
    return normalize_text(spell_numbers(str(text or "").replace("_", " ")))


def _pick(columns: Sequence[str], wanted: Sequence[str]) -> Optional[str]:
    lower = {c.lower().strip(): c for c in columns}
    for name in wanted:
        if name in lower:
            return lower[name]
    return None


def _table_header(path: Path):
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        header = handle.readline()
    delimiter = "\t" if "\t" in header else ","
    return next(csv.reader([header], delimiter=delimiter)), delimiter


def read_label_table(path: Path, text_column: Optional[str] = None, file_column: Optional[str] = None,
                     language: Optional[str] = None) -> Dict[str, str]:
    """{audio file stem: text} from a CSV/TSV with a file and a text column."""
    cols, delimiter = _table_header(path)
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fcol = file_column or _pick(cols, FILE_COLUMNS)
        tcol = text_column or _pick(cols, TEXT_COLUMNS)
        lcol = _pick(cols, LANG_COLUMNS)
        if fcol not in cols or tcol not in cols:
            raise ValueError(f"{path}: no file/text columns among {cols}")
        if language and not lcol:
            raise ValueError(f"{path}: cannot filter language without a language column")
        labels = {}
        seen = set()
        for row in reader:
            key = Path(str(row.get(fcol, "")).replace("\\", "/")).stem
            if key in seen:
                raise ValueError(f"{path}: ambiguous audio stem {key}")
            seen.add(key)
            if language and lcol and str(row.get(lcol, "")).lower()[:2] != language.lower()[:2]:
                continue
            if key:
                labels[key] = row.get(tcol, "")
    return labels


def find_label_table(root: Path, **kwargs) -> Optional[Path]:
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in {".csv", ".tsv"}:
            try:
                # Detect the table before applying language filters, even if no rows match.
                cols, _ = _table_header(path)
                if ((kwargs.get("file_column") or _pick(cols, FILE_COLUMNS)) in cols and
                        (kwargs.get("text_column") or _pick(cols, TEXT_COLUMNS)) in cols):
                    return path
            except (ValueError, UnicodeError, csv.Error):
                continue
    return None


def read_commands(path: Optional[str]) -> Dict[str, str]:
    """Optional class-id -> command sentence mapping (CSV with two columns, or JSON object)."""
    if not path:
        return {}
    p = Path(path)
    if p.suffix.lower() == ".json":
        return {str(k): str(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
    with p.open("r", newline="", encoding="utf-8") as handle:
        return {row[0].strip(): row[1].strip() for row in csv.reader(handle) if len(row) >= 2}


def is_negative(rel_path: Path, patterns: Sequence[str]) -> bool:
    text = rel_path.as_posix().lower()
    return any(p.lower() in text for p in patterns)


# ---------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------

def inspect(root: Path, max_dirs: int = 40) -> None:
    """Print audio counts per directory and the tabular files found, to check the layout."""
    counts: Dict[str, int] = {}
    tables = []
    for path in root.rglob("*"):
        if path.suffix.lower() in AUDIO:
            key = path.parent.relative_to(root).as_posix() or "."
            counts[key] = counts.get(key, 0) + 1
        elif path.suffix.lower() in {".csv", ".tsv", ".json", ".txt"}:
            tables.append(path)
    print(f"{root}: {sum(counts.values())} audio files in {len(counts)} directories")
    for key, n in sorted(counts.items())[:max_dirs]:
        print(f"  {n:>6}  {key}")
    if len(counts) > max_dirs:
        print(f"  ... {len(counts) - max_dirs} more directories")
    for table in tables[:10]:
        head = table.read_text(encoding="utf-8", errors="replace").splitlines()[:3]
        print(f"\n{table.relative_to(root)}:\n  " + "\n  ".join(head))


def build_mivia(test_dir, out_root, env=None, labels: Optional[Dict[str, str]] = None,
                commands: Optional[Dict[str, str]] = None,
                negative_patterns: Sequence[str] = NEGATIVE_PATTERNS) -> Dict[str, object]:
    """Convert the test directory to 16 kHz FLAC under <out_root>/audio and write the manifests."""
    test_dir, out_root = Path(test_dir), Path(out_root)
    commands = commands or {}
    crf, neg, dropped, dropped_unlabeled = [], [], 0, 0
    for path in sorted(p for p in test_dir.rglob("*") if p.suffix.lower() in AUDIO and p.is_file()):
        rel = path.relative_to(test_dir)
        negative = is_negative(rel, negative_patterns)
        if not negative and labels is not None and path.stem not in labels:
            dropped_unlabeled += 1
            continue
        wav = load_mono(str(path))
        if wav.numel() == 0:
            continue
        out = out_root / "audio" / rel.with_suffix(".flac")
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            sf.write(str(out), wav.numpy(), SAMPLE_RATE, format="FLAC")
        clip_id = "mivia_" + re.sub(r"[^A-Za-z0-9]+", "_", rel.with_suffix("").as_posix()).strip("_")
        row = {"id": clip_id, "path": to_logical(out, "mivia", env),
               "duration": round(wav.numel() / SAMPLE_RATE, 3), "speaker": "unknown",
               "device": "unknown", "condition": "", "transcript_status": "script",
               "source_file": rel.as_posix()}
        if negative:
            neg.append({**row, "text": "", "split": "neg_chitchat", "item_id": "negative"})
            continue
        raw = labels[path.stem] if labels is not None else path.parent.name
        text = normalize_transcript(commands.get(str(raw).strip(), raw))
        if not text:
            dropped += 1
            continue
        crf.append({**row, "text": text, "split": "test_mivia_crf", "item_id": str(raw).strip()})

    manifests = out_root / "manifests"
    write_manifest(str(manifests / "test_mivia_crf.csv"), crf)
    write_manifest(str(manifests / "neg_chitchat.csv"), neg)
    return {"test_mivia_crf": str(manifests / "test_mivia_crf.csv"), "test_mivia_crf_n": len(crf),
            "neg_chitchat": str(manifests / "neg_chitchat.csv"), "neg_chitchat_n": len(neg),
            "dropped_empty_text": dropped, "dropped_unlabeled": dropped_unlabeled}


def download(which: str, env=None, assume_yes=False) -> Path:
    from .prepare_data import _download

    name, approx = ARCHIVES[which]
    raw = output_root("mivia_raw", env)
    target = raw / Path(name).stem
    if target.exists() and any(target.iterdir()):
        print(f"[skip] {target} already extracted")
        return target
    url = ZENODO.format(name=name)
    size = remote_size(url)
    if not confirm(f"MIVIA {which}: {url} ({f'{size / 1e9:.2f} GB' if size else approx}).", assume_yes):
        raise SystemExit("Not downloaded.")
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / name
    if not archive.exists():
        _download(url, str(archive))
    print(f"Extracting {name} ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    archive.unlink()
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mivia", action="store_true", help="prepare MIVIA (the only V1.1 source)")
    p.add_argument("--murgia", action="store_true", help="V2.0: not built in V1.1")
    p.add_argument("--download", choices=sorted(ARCHIVES), help="download and extract one archive (asks first)")
    p.add_argument("--yes", action="store_true", help="do not ask before downloading")
    p.add_argument("--inspect", action="store_true", help="print the extracted layout and exit")
    p.add_argument("--test-dir", help="extracted test set (default: <mivia_raw>/testset)")
    p.add_argument("--labels", help="CSV/TSV with file and text columns (default: auto-detect)")
    p.add_argument("--text-column")
    p.add_argument("--file-column")
    p.add_argument("--commands", help="class id -> command sentence (CSV or JSON)")
    p.add_argument("--language", help="keep only rows of this language when the labels have one, e.g. en")
    p.add_argument("--negative-pattern", nargs="+", default=list(NEGATIVE_PATTERNS))
    noise = p.add_mutually_exclusive_group()
    noise.add_argument("--include-mounted-noise", action="store_true", help="use optional mivia_noise profile root")
    noise.add_argument("--noise-dir", help="MIVIA industrial noise recordings to add to noise_splits.csv")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", help="output root (default: the profile's mivia root)")
    p.add_argument("--env", choices=["local", "kaggle"])
    args = p.parse_args(argv)

    if args.murgia:
        print("The Murgia et al. test set is V2.0 scope and is not prepared in V1.1.")
    if not args.mivia:
        if not args.murgia:
            p.print_help()
        return

    test_dir = Path(args.test_dir) if args.test_dir else None
    if args.download:
        extracted = download(args.download, args.env, args.yes)
        if args.download == "testset" and test_dir is None:
            test_dir = extracted
    if test_dir is None:
        test_dir = resolve_path("mivia_raw/testset", args.env)
    if not test_dir.exists():
        raise SystemExit(f"{test_dir} not found. Run: python -m src.prepare_external --mivia --download testset")

    if args.inspect:
        inspect(test_dir)
        return

    label_kwargs = {"text_column": args.text_column, "file_column": args.file_column, "language": args.language}
    table = Path(args.labels) if args.labels else find_label_table(test_dir, **label_kwargs)
    if args.language and table is None:
        p.error("--language requires a label table with a language column")
    if table and not args.language and _pick(_table_header(table)[0], LANG_COLUMNS):
        label_kwargs["language"] = "en"
    if not label_kwargs["language"]:
        print("warning: language metadata unavailable. Verify English command labels before scoring.")
    labels = read_label_table(table, **label_kwargs) if table else None
    print(f"Transcripts from {table}" if table else "No label table found: using folder names as labels")

    out_root = Path(args.out) if args.out else output_root("mivia", args.env)
    result = build_mivia(test_dir, out_root, args.env, labels, read_commands(args.commands), args.negative_pattern)
    print(json.dumps(result, indent=2))
    if result["test_mivia_crf_n"] == 0:
        print("warning: test_mivia_crf is empty; check the layout with --inspect and pass --labels / --commands")
    if result["neg_chitchat_n"] == 0:
        print("warning: no negative samples found; pass --negative-pattern matching their folder names")

    if args.include_mounted_noise:
        try:
            args.noise_dir = root_dir("mivia_noise", args.env)
        except (FileNotFoundError, KeyError):
            print("MIVIA noise unavailable. Using existing noise sources only.", flush=True)
    if args.noise_dir:
        noise_root = output_root("noise", args.env)
        rows = prepare_noise_dir(args.noise_dir, "mivia", noise_root, noise_root / "noise_splits.csv", args.seed)
        if not rows:
            raise ValueError(f"No usable MIVIA noise under {args.noise_dir}")
        print(f"mivia noise: {len(rows)} files added to {noise_root / 'noise_splits.csv'} (split per file)")


if __name__ == "__main__":
    main()
