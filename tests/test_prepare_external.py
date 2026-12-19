import csv

from src.prepare_data import read_manifest
from src.prepare_external import build_mivia, find_label_table, normalize_transcript, read_label_table
from tests.conftest import noise, tone, write_audio


def test_normalize_transcript_spells_numbers():
    assert normalize_transcript("Move to station 2!") == "MOVE TO STATION TWO"
    assert normalize_transcript("0.5 mm") == "ZERO POINT FIVE MM"
    assert normalize_transcript("pick_up") == "PICK UP"


def test_build_from_label_table_and_negatives(profile):
    test_dir = profile / "mivia_raw" / "testset"
    write_audio(test_dir / "commands" / "a1.wav", tone(0.3), sr=48000)
    write_audio(test_dir / "commands" / "a2.wav", tone(0.3))
    write_audio(test_dir / "commands" / "a3.wav", tone(0.3))
    write_audio(test_dir / "negative" / "chat1.wav", noise(0.3))
    with (test_dir / "labels.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["filename", "command", "language"])
        w.writerow(["commands/a1.wav", "Start the robot", "en"])
        w.writerow(["commands/a2.wav", "Avvia il robot", "it"])
        w.writerow(["commands/a3.wav", "Go to position 3", "en"])

    table = find_label_table(test_dir)
    labels = read_label_table(table, language="en")
    assert labels == {"a1": "Start the robot", "a3": "Go to position 3"}

    result = build_mivia(test_dir, profile / "mivia", labels=labels)
    crf = read_manifest(result["test_mivia_crf"])
    neg = read_manifest(result["neg_chitchat"])
    texts = {r["source_file"]: r["text"] for r in crf}
    assert texts["commands/a1.wav"] == "START THE ROBOT"
    assert texts["commands/a3.wav"] == "GO TO POSITION THREE"
    assert texts["commands/a2.wav"] == "COMMANDS"  # unlabeled (Italian row filtered) -> folder fallback
    assert crf[0]["path"].startswith("mivia/audio/commands/")
    assert [r["source_file"] for r in neg] == ["negative/chat1.wav"]
    assert neg[0]["text"] == "" and neg[0]["split"] == "neg_chitchat"


def test_folder_labels_with_command_map(profile):
    test_dir = profile / "mivia_raw" / "testset"
    write_audio(test_dir / "cmd_07" / "x.wav", tone(0.2))
    result = build_mivia(test_dir, profile / "mivia", labels=None, commands={"cmd_07": "stop the line"})
    assert read_manifest(result["test_mivia_crf"])[0]["text"] == "STOP THE LINE"
