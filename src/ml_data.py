
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

NORMAL_DIR = Path("data/normal")
TEST_DIR = Path("data/test")
OUT_FILE = Path("data/ml/features.npz")

NPERSEG = 1024      # window size (same as spectrogram.py)
MAX_FREQ = 5000     # use 0-5000 Hz only


def spectrogram_columns(path):
    """Return an array with shape (time_steps, frequency_bins) in dB."""
    audio, fs = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    freqs, times, Z = stft(audio, fs=fs, nperseg=NPERSEG)
    db = 20 * np.log10(np.abs(Z) + 1e-10)
    return db[freqs <= MAX_FREQ, :].T.astype(np.float32)


def main():
    normal_files = sorted(NORMAL_DIR.glob("*.wav"))
    test_files = sorted(TEST_DIR.glob("*.wav"))
    if not normal_files:
        raise SystemExit("No normal WAV files found in data/normal")

    print("AETHERHOUND - ML DATA PREPARATION")
    print("---------------------------------")

    # 1) normal data (training set)
    normal_parts = []
    for path in normal_files:
        part = spectrogram_columns(path)
        normal_parts.append(part)
        print(f"Normal: {path.name:<18} {part.shape[0]} columns x {part.shape[1]} bins")
    if len({p.shape[1] for p in normal_parts}) != 1:
        raise SystemExit("Files have different sample rates, bins do not match")
    x_normal = np.concatenate(normal_parts)

    # 2) normalise with the NORMAL data only (the model must not see test data)
    mean = x_normal.mean(axis=0)
    std = x_normal.std(axis=0) + 1e-6
    x_normal = (x_normal - mean) / std

    data = {"x_normal": x_normal, "mean": mean, "std": std}

    # 3) test data, same normalisation
    for path in test_files:
        part = (spectrogram_columns(path) - mean) / std
        data["test_" + path.stem] = part
        print(f"Test:   {path.name:<18} {part.shape[0]} columns x {part.shape[1]} bins")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_FILE, **data)

    print("---------------------------------")
    print(f"Training samples (normal columns): {len(x_normal)}")
    print(f"Inputs per sample (frequency bins): {x_normal.shape[1]}")
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    main()