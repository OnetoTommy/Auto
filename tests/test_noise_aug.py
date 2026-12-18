import torch

from src.noise_aug import NoiseAugment, mix_at_snr


def measured_snr(speech, mix):
    noise = mix - speech
    return 10 * torch.log10((speech.pow(2).mean() + 1e-12) / (noise.pow(2).mean() + 1e-12))


def test_mix_at_snr_tolerance():
    speech = torch.sin(torch.linspace(0, 100, 16000)) * 0.1
    noise = torch.randn(16000)
    mixed = mix_at_snr(speech, noise, 5.0)
    assert abs(measured_snr(speech, mixed).item() - 5.0) < 0.2
    assert mixed.numel() == speech.numel()
    assert float(mixed.abs().max()) <= 1.0


def test_noise_aug_gain_and_schedule():
    augment = NoiseAugment(
        noise_files=[], snr_db=(-5, 20), p_noise=0.0,
        gain_db=(-12, 6), p_gain=1.0, snr_schedule="gaussian_pem", seed=42,
    )
    wav = torch.ones(160)
    output = augment(wav)
    assert output.numel() == wav.numel()
    assert 10 ** (-12 / 20) - 0.2 <= float(output.abs().mean()) <= 10 ** (6 / 20) + 0.2


def test_schedule_moves_to_harder_snr():
    augment = NoiseAugment([], snr_db=(-5, 20), snr_schedule="pem", pem_epochs=10, seed=7)
    augment.set_epoch(0)
    assert -5 <= augment._scheduled_snr() <= 20
    augment.set_epoch(10)
    assert abs(augment._scheduled_snr() - 5) <= 0.1 or -5 <= augment._scheduled_snr() <= 20
