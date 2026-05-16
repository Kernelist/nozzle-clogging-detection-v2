"""
FFT Analysis Utilities for Nozzle Clogging Detection v2.
"""
import numpy as np
from scipy.fft import fft

SAMPLE_RATE = 44100


def compute_fft(signal: np.ndarray, sr: int = SAMPLE_RATE):
    """Compute FFT and return (frequencies, magnitude_dB) for positive frequencies."""
    n = len(signal)
    yf = fft(signal)
    xf = np.fft.fftfreq(n, 1 / sr)

    pos_mask = xf >= 0
    freqs = xf[pos_mask]
    magnitude = np.abs(yf[pos_mask]) * 2 / n
    magnitude_db = 20 * np.log10(magnitude + 1e-10)

    return freqs, magnitude_db


def compute_band_energy(
    signal: np.ndarray, sr: int = SAMPLE_RATE, band: tuple = (2000, 5000)
) -> float:
    """Compute RMS energy in a specific frequency band."""
    freqs, mag_db = compute_fft(signal, sr)
    mag_linear = 10 ** (mag_db / 20)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if mask.sum() == 0:
        return 0.0
    return float(np.sqrt(np.mean(mag_linear[mask] ** 2)))


def smooth_spectrum(magnitude_db: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply moving average smoothing to spectrum."""
    kernel = np.ones(window) / window
    return np.convolve(magnitude_db, kernel, mode="same")


def get_peak_frequencies(
    freqs: np.ndarray, magnitude_db: np.ndarray, n_peaks: int = 5, min_freq: float = 200
) -> list:
    """Return top N peak frequencies above min_freq."""
    mask = freqs >= min_freq
    f = freqs[mask]
    m = magnitude_db[mask]
    indices = np.argsort(m)[::-1][:n_peaks]
    return [(float(f[i]), float(m[i])) for i in indices]
