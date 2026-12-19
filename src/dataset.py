"""Speech datasets (manifest -> waveform -> [noise augmentation] -> features), bucketed batching, padding."""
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
from .noise_aug import NoiseAugment, list_audio, noise_files_for_split


class SpeechDataset(Dataset):
    """Clips from a manifest (legacy 4-column or extended).

    __getitem__: load_audio -> wave_augment (NoiseAugment, training only) -> features -> augment
    (SpecAugment, optional). ``allow_empty_text`` keeps clips without a transcript (neg_* sets).
    """

    def __init__(self, manifest, data_root, extractor, augment=None, wave_augment=None,
                 max_duration=None, max_items=None, allow_empty_text=False, env=None):
        rows = read_manifest(manifest)
        if max_duration:
            rows = [r for r in rows if r["duration"] <= max_duration]
        if not allow_empty_text:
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
        self.env = env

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
            audio_path = resolve_audio_path(logical_path, self.data_root, self.env)
        wav = self.extractor.load_audio(audio_path)
        if self.wave_augment is not None:
            wav = self.wave_augment(wav)
        feats = self.extractor.features_from_waveform(wav)
        if self.augment is not None:
            feats = self.augment(feats)
        labels = torch.tensor(encode(r["text"]), dtype=torch.long)
        return feats, labels, normalize_text(r["text"]), r["id"]


def resolve_audio_path(logical_path: str, data_root: str, env=None) -> str:
    """Logical ``<root>/<rel>`` path via the environment profile; legacy paths relative to data_root."""
    if os.path.isabs(logical_path):
        return logical_path
    legacy = os.path.join(data_root, logical_path)
    try:
        resolved = resolve_path(logical_path, env)
        if resolved.exists() or not os.path.exists(legacy):
            return str(resolved)
    except (KeyError, FileNotFoundError, RuntimeError):
        pass
    return legacy


def build_wave_augment(cfg: dict, env=None):
    """NoiseAugment from the ``augment`` config section, or None when it is absent or disabled.

    Training noise is the ``train`` split of noise_splits.csv only; RIRs come from the rir root.
    """
    aug_cfg = cfg.get("augment") or {}
    if not aug_cfg.get("enabled", False):
        return None
    noise_root = aug_cfg.get("noise_dir") or str(resolve_path("noise", env))
    split_file = aug_cfg.get("noise_split_file") or os.path.join(noise_root, "noise_splits.csv")
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"augment.enabled is true but {split_file} does not exist "
                                f"(build it with python -m src.prepare_noise)")
    noise_files = [r["abs_path"] for r in noise_files_for_split("train", split_file, noise_root)]
    if not noise_files:
        raise FileNotFoundError(f"No train noise files from {split_file} exist under {noise_root}")
    rir_dir = aug_cfg.get("rir_dir") or str(resolve_path("rir", env))
    return NoiseAugment.from_config(aug_cfg, noise_files, list_audio(rir_dir), seed=cfg["data"].get("seed"))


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


def make_loader(cfg: dict, manifest_name: str, train: bool, max_items=None, batch_size=None,
                env=None) -> DataLoader:
    feat_cfg = cfg["features"]
    data_root = cfg["data"]["root"]
    augment = SpecAugment.from_config(feat_cfg) if (train and feat_cfg.get("spec_augment")) else None
    wave_augment = build_wave_augment(cfg, env) if train else None
    dataset = SpeechDataset(
        manifest_path(data_root, manifest_name),
        data_root,
        FeatureExtractor.from_config(feat_cfg),
        augment=augment,
        wave_augment=wave_augment,
        max_duration=cfg["data"].get("max_duration") if train else None,
        max_items=max_items,
        env=env,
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
