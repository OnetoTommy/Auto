"""Audio loading and Log-Mel feature extraction.

The same steps are used for training data, uploaded files and microphone recordings:
load -> mono -> resample to 16 kHz -> 80-bin Log-Mel -> per-utterance normalization.

wav2vec 2.0 learns its own features, so for it (features.type: waveform) the "features"
are the normalized 16 kHz waveform itself (WaveformExtractor).
"""
import soundfile as sf
import torch
import torchaudio


class FeatureExtractor:
    is_waveform = False

    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, win_length=400, hop_length=160):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
        )

    @classmethod
    def from_config(cls, feat_cfg: dict) -> "FeatureExtractor":
        if feat_cfg.get("type") == "waveform":
            return WaveformExtractor(feat_cfg.get("sample_rate", 16000))
        keys = ("sample_rate", "n_mels", "n_fft", "win_length", "hop_length")
        return cls(**{k: feat_cfg[k] for k in keys if k in feat_cfg})

    def load_audio(self, source) -> torch.Tensor:
        """Load a file path or file-like object (upload / mic bytes) as a mono 1-D tensor at 16 kHz."""
        if hasattr(source, "seek"):
            source.seek(0)
        data, sr = sf.read(source, dtype="float32", always_2d=True)  # (samples, channels)
        wav = torch.from_numpy(data.mean(axis=1))                    # mono
        if sr != self.sample_rate and wav.numel() > 0:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, self.sample_rate).squeeze(0)
        return wav

    @torch.no_grad()
    def features_from_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        """(samples,) -> (time, n_mels), normalized to zero mean and unit variance."""
        mel = self.mel(wav)                       # (n_mels, time)
        feats = torch.log(mel + 1e-6)
        feats = (feats - feats.mean()) / (feats.std() + 1e-5)
        return feats.transpose(0, 1).contiguous()

    def __call__(self, source) -> torch.Tensor:
        return self.features_from_waveform(self.load_audio(source))


class WaveformExtractor(FeatureExtractor):
    """Input for wav2vec 2.0: the raw 16 kHz waveform, normalized to zero mean and unit variance."""

    is_waveform = True

    def __init__(self, sample_rate=16000):  # no Mel filterbank needed
        self.sample_rate = sample_rate
        self.n_mels = None

    @torch.no_grad()
    def features_from_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        """(samples,) -> (samples,)"""
        return ((wav - wav.mean()) / (wav.std() + 1e-7)).contiguous()


class SpecAugment:
    """Random frequency and time masking, applied to training features only."""

    def __init__(self, freq_mask=15, time_mask=35, n_freq_masks=2, n_time_masks=2):
        self.freq = torchaudio.transforms.FrequencyMasking(freq_mask)
        self.time = torchaudio.transforms.TimeMasking(time_mask)
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    @classmethod
    def from_config(cls, feat_cfg: dict) -> "SpecAugment":
        keys = ("freq_mask", "time_mask", "n_freq_masks", "n_time_masks")
        return cls(**{k: feat_cfg[k] for k in keys if k in feat_cfg})

    def __call__(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.transpose(0, 1).unsqueeze(0)    # (1, n_mels, time)
        for _ in range(self.n_freq_masks):
            x = self.freq(x)
        for _ in range(self.n_time_masks):
            x = self.time(x)
        return x.squeeze(0).transpose(0, 1).contiguous()


def extract_features(source, **kwargs) -> torch.Tensor:
    """Convenience wrapper: file path or file-like object -> (time, n_mels)."""
    return FeatureExtractor(**kwargs)(source)
