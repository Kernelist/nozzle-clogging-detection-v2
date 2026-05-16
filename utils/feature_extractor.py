"""
Feature Extraction for Nozzle Clogging Detection v2.

Extracts 16-dimensional feature vector from audio signal.
"""
import numpy as np
from utils.fft_analyzer import compute_fft, compute_band_energy, SAMPLE_RATE

SUB_BANDS = [
    (0, 500), (500, 1000), (1000, 2000), (2000, 3000),
    (3000, 4000), (4000, 5000), (5000, 8000),
]

FEATURE_NAMES = [
    "band_0_500", "band_500_1k", "band_1k_2k", "band_2k_3k",
    "band_3k_4k", "band_4k_5k", "band_5k_8k",
    "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
    "spectral_flatness", "detection_band_energy", "energy_ratio",
    "peak_freq", "zcr", "crest_factor",
]

FEATURE_DESCRIPTIONS_KR = {
    "band_0_500": "0-500Hz 대역 에너지",
    "band_500_1k": "500-1kHz 대역 에너지",
    "band_1k_2k": "1k-2kHz 대역 에너지",
    "band_2k_3k": "2k-3kHz 대역 에너지",
    "band_3k_4k": "3k-4kHz 대역 에너지",
    "band_4k_5k": "4k-5kHz 대역 에너지",
    "band_5k_8k": "5k-8kHz 대역 에너지",
    "spectral_centroid": "스펙트럼 무게중심 주파수",
    "spectral_bandwidth": "스펙트럼 대역폭",
    "spectral_rolloff": "85% 누적 에너지 주파수",
    "spectral_flatness": "스펙트럼 평탄도",
    "detection_band_energy": "탐지 대역(2-5kHz) RMS 에너지",
    "energy_ratio": "탐지 대역/전체 에너지 비율",
    "peak_freq": "최대 진폭 주파수",
    "zcr": "영점 교차율",
    "crest_factor": "크레스트 팩터 (피크/RMS)",
}


def extract_features(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract 16-dimensional feature vector from audio signal."""
    freqs, mag_db = compute_fft(signal, sr)
    mag_linear = 10 ** (mag_db / 20)
    pos_mask = freqs > 0
    f = freqs[pos_mask]
    m = mag_linear[pos_mask]

    features = []

    # 1-7: Sub-band RMS energies
    for low, high in SUB_BANDS:
        band_mask = (f >= low) & (f <= high)
        if band_mask.sum() > 0:
            features.append(np.sqrt(np.mean(m[band_mask] ** 2)))
        else:
            features.append(0.0)

    # 8: Spectral centroid
    total_mag = m.sum() + 1e-10
    centroid = np.sum(f * m) / total_mag
    features.append(centroid)

    # 9: Spectral bandwidth
    bandwidth = np.sqrt(np.sum(((f - centroid) ** 2) * m) / total_mag)
    features.append(bandwidth)

    # 10: Spectral rolloff (85%)
    cumsum = np.cumsum(m)
    rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
    rolloff_idx = min(rolloff_idx, len(f) - 1)
    features.append(f[rolloff_idx])

    # 11: Spectral flatness
    log_mean = np.mean(np.log(m + 1e-10))
    geo_mean = np.exp(log_mean)
    arith_mean = np.mean(m) + 1e-10
    features.append(geo_mean / arith_mean)

    # 12: Detection band energy
    det_energy = compute_band_energy(signal, sr, band=(2000, 5000))
    features.append(det_energy)

    # 13: Energy ratio
    total_energy = compute_band_energy(signal, sr, band=(0, sr // 2))
    features.append(det_energy / (total_energy + 1e-10))

    # 14: Peak frequency
    high_mask = f >= 200
    if high_mask.sum() > 0:
        peak_idx = np.argmax(m[high_mask])
        features.append(f[high_mask][peak_idx])
    else:
        features.append(0.0)

    # 15: Zero crossing rate
    zcr = np.sum(np.abs(np.diff(np.sign(signal)))) / (2 * len(signal))
    features.append(zcr)

    # 16: Crest factor
    rms = np.sqrt(np.mean(signal ** 2)) + 1e-10
    features.append(np.max(np.abs(signal)) / rms)

    return np.array(features)
