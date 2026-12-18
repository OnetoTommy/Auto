"""LibriSpeech dataset, length-bucketed batching and padding."""
import math
import os
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

from .features import FeatureExtractor, SpecAugment
from .prepare_data import manifest_path, read_manifest
from .text import encode, normalize_text
from .env import resolve_path
from .noise_aug import NoiseAugment


class SpeechDataset(Dataset):
    def __init__(self, manifest, data_root, extractor, augment=None, wave_augment=None,
                 max_duration=None, max_items=None):
        rows = read_manifest(manifest)
        if max_duration:
            rows = [r for r in rows if r["duration"] <= max_duration]
        rows = [r for r in rows if encode(r["text"])]
        if max_items:
            rows = rows[:max_items]
        if not rows:
            raise ValueError(f"No utterances left in {manifest}")
        self.rows = rows
        self.data_root = data_root
        self.extractor = extractor
        self.augment = augment
        self.wave_augment = wave_augment

    def __len__(self):
        return len(self.rows)

    @property
    def durations(self):
        return [r["duration"] for r in self.rows]

    def __getitem__(self, i):
        r = self.rows[i]
        logical_path = r["path"]
        if os.path.isabs(logical_path):
            audio_path = logical_path
        else:
            try:
                resolved = resolve_path(logical_path)
            except (KeyError, FileNotFoundError):
                resolved = os.path.join(self.data_root, logical_path)
            audio_path = str(resolved)
        wav = self.extractor.load_audio(audio_path)
        if self.wave_augment is not None:
            wav = self.wave_augment(wav)
        feats = self.extractor.features_from_waveform(wav)
        if self.augment is not None:
            feats = self.augment(feats)
        labels = torch.tensor(encode(r["text"]), dtype=torch.long)
        return feats, labels, normalize_text(r["text"]), r["id"]


def collate_fn(batch):
    """Pad features and labels; keep the true lengths for CTC loss."""
    feats, labels, texts, ids = zip(*batch)
    return {
        "feats": pad_sequence(feats, batch_first=True),                 # (B, T, n_mels)
        "feat_lengths": torch.tensor([f.shape[0] for f in feats]),      # stays on CPU
        "labels": pad_sequence(labels, batch_first=True),               # (B, S)
        "label_lengths": torch.tensor([len(l) for l in labels]),
        "texts": list(texts),
        "ids": list(ids),
    }


class BucketBatchSampler(Sampler):
    """Groups clips of similar length into the same batch to reduce padding.

    Durations get a small random jitter each epoch so batches are not identical every time.
    """

    def __init__(self, durations, batch_size, shuffle=True, seed=0):
        self.durations = list(durations)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            keys = [d + rng.uniform(-0.5, 0.5) for d in self.durations]
        else:
            keys = self.durations
        order = sorted(range(len(keys)), key=keys.__getitem__)
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.durations) / self.batch_size)


def make_loader(cfg: dict, manifest_name: str, train: bool, max_items=None, batch_size=None) -> DataLoader:
    feat_cfg = cfg["features"]
    data_root = cfg["data"]["root"]
    augment = SpecAugment.from_config(feat_cfg) if (train and feat_cfg.get("spec_augment")) else None
    wave_augment = None
    if train and cfg.get("augment"):
        aug_cfg = cfg["augment"]
        noise_root = aug_cfg.get("noise_dir", "data/noise")
        split_file = os.path.join(noise_root, "noise_splits.csv")
        noise_files = []
        if os.path.exists(split_file):
            import csv
            with open(split_file, "r", newline="", encoding="utf-8") as handle:
                noise_files = [os.path.join(noise_root, r["path"])
                               for r in csv.DictReader(handle) if r.get("split") == "train"]
        rir_dir = aug_cfg.get("rir_dir", "data/rir")
        rir_files = [os.path.join(rir_dir, name) for name in os.listdir(rir_dir)
                     if name.lower().endswith((".wav", ".flac"))] if os.path.isdir(rir_dir) else []
        wave_augment = NoiseAugment(
            noise_files=noise_files,
            rir_files=rir_files,
            snr_db=tuple(aug_cfg.get("snr_db", (-5, 20))),
            p_noise=aug_cfg.get("p_noise", 0.8),
            p_rir=aug_cfg.get("p_rir", 0.3),
            gain_db=tuple(aug_cfg.get("gain_db", (-12, 6))),
            p_gain=aug_cfg.get("p_gain", 0.5),
            snr_schedule=aug_cfg.get("snr_schedule", "uniform"),
            seed=cfg["data"].get("seed"),
        )
    dataset = SpeechDataset(
        manifest_path(data_root, manifest_name),
        data_root,
        FeatureExtractor.from_config(feat_cfg),
        augment=augment,
        wave_augment=wave_augment,
        max_duration=cfg["data"].get("max_duration") if train else None,
        max_items=max_items,
    )
    sampler = BucketBatchSampler(
        dataset.durations,
        batch_size or cfg["training"]["batch_size"],
        shuffle=train,
        seed=cfg["data"]["seed"],
    )
    workers = cfg["training"].get("num_workers", 0)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
