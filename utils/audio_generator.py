"""
Synthetic Audio Signal Generator for Nozzle Clogging Detection v2.

Generates normal and clogged dispensing signals with realistic acoustic profiles.
"""
import numpy as np

SAMPLE_RATE = 44100
DURATION = 0.5
DETECTION_BAND = (2000, 5000)


def generate_normal_signal(
    duration: float = DURATION, sr: int = SAMPLE_RATE, seed: int | None = None
) -> np.ndarray:
    """Generate synthetic normal dispensing signal (strong 2-5 kHz)."""
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    signal = (
        0.6 * np.sin(2 * np.pi * 2500 * t)
        + 0.5 * np.sin(2 * np.pi * 3200 * t)
        + 0.4 * np.sin(2 * np.pi * 4100 * t)
        + 0.3 * np.sin(2 * np.pi * 4800 * t)
        + 0.15 * np.sin(2 * np.pi * 800 * t)
        + 0.10 * np.sin(2 * np.pi * 1200 * t)
        + 0.08 * rng.randn(len(t))
    )
    return signal / np.max(np.abs(signal))


def generate_clogged_signal(
    duration: float = DURATION, sr: int = SAMPLE_RATE, seed: int | None = None
) -> np.ndarray:
    """Generate synthetic clogged nozzle signal (weakened 2-5 kHz, strong low-freq)."""
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    envelope = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 12 * t))

    signal = (
        0.15 * np.sin(2 * np.pi * 2500 * t) * envelope
        + 0.12 * np.sin(2 * np.pi * 3200 * t) * envelope
        + 0.10 * np.sin(2 * np.pi * 4100 * t) * envelope
        + 0.50 * np.sin(2 * np.pi * 600 * t)
        + 0.40 * np.sin(2 * np.pi * 1000 * t)
        + 0.30 * np.sin(2 * np.pi * 1500 * t)
        + 0.25 * rng.randn(len(t))
    )
    return signal / np.max(np.abs(signal))


def generate_sample_batch(
    n_normal: int = 50, n_clogged: int = 50, sr: int = SAMPLE_RATE
):
    """Generate batch of samples and return band energies."""
    from utils.fft_analyzer import compute_band_energy

    normal_energies = np.array([
        compute_band_energy(generate_normal_signal(sr=sr, seed=i), sr)
        for i in range(n_normal)
    ])
    clogged_energies = np.array([
        compute_band_energy(generate_clogged_signal(sr=sr, seed=i + 1000), sr)
        for i in range(n_clogged)
    ])
    return normal_energies, clogged_energies


def generate_wav_bytes(signal: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode signal as WAV bytes for download."""
    import io
    import wave

    signal_norm = signal / (np.max(np.abs(signal)) + 1e-10)
    pcm = (signal_norm * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)
    return buf
