import csv

from src.text import NUM_CLASSES, normalize_text, number_to_words
from src.prepare_data import read_manifest, write_manifest


def test_ctc_vocabulary_is_29_classes():
    assert NUM_CLASSES == 29
    assert normalize_text("Hello, world! 123") == "HELLO WORLD"


def test_number_to_words_round_trip_values():
    assert number_to_words(2) == "TWO"
    assert number_to_words(0.5) == "ZERO POINT FIVE"


def test_legacy_manifest_load(tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_text("id,path,duration,text\n1,a.wav,1.25,HELLO\n", encoding="utf-8")
    rows = read_manifest(str(path))
    assert rows[0]["duration"] == 1.25


def test_extended_manifest_write(tmp_path):
    path = tmp_path / "extended.csv"
    write_manifest(str(path), [{"id": "1", "path": "a.wav", "duration": 1.0,
                               "text": "HELLO", "speaker": "S001", "split": "train"}])
    with path.open("r", newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["speaker"] == "S001"
    assert row["split"] == "train"


def test_scan_rejects_missing_audio(tmp_path):
    import pytest
    from src.prepare_data import scan_subset
    folder = tmp_path / "LibriSpeech" / "test-clean"
    folder.mkdir(parents=True)
    (folder / "a.trans.txt").write_text("a FIRST\nb SECOND\n")
    (folder / "a.flac").touch()
    with pytest.raises(FileNotFoundError, match="b.flac"):
        scan_subset(str(tmp_path), "test-clean")
