import csv

from src.evaluate_qc import evaluate_manifest, false_record_proxy, wer_cer


def test_wer_cer_and_false_record_proxy():
    metrics = wer_cer(["HELLO WORLD", "ONE TWO"], ["HELLO WORLD", "ONE THREE"])
    assert 0 <= metrics["wer"] <= 1
    assert 0 <= metrics["cer"] <= 1
    assert false_record_proxy(["HELLO", "   ", "NOISE"]) == 2 / 3


def test_evaluate_manifest(tmp_path):
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "path", "duration", "text", "hypothesis"])
        writer.writeheader()
        writer.writerow({"id": "1", "path": "a.wav", "duration": 1,
                        "text": "HELLO WORLD", "hypothesis": "HELLO WORLD"})
    metrics = evaluate_manifest(str(path))
    assert metrics["wer"] == 0
    assert metrics["cer"] == 0
    assert metrics["false_record_proxy"] == 1
