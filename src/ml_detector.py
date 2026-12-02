
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfilt

from autoencoder import FEATURES, MODEL_FILE, AutoEncoder, reconstruction_error
from ml_data import NORMAL_DIR, TEST_DIR, spectrogram_columns

MIN_RUN = 5            # ALERT needs 5 high-error columns in a row (about 60 ms)
LOW_FREQ, HIGH_FREQ = 2400, 2600
RULE_MARGIN = 1.5      # rule-based threshold = 1.5 x highest normal band RMS


# ---------------------------------------------------------------- ML detector
def load_model():
    if not MODEL_FILE.exists() or not FEATURES.exists():
        raise SystemExit("Run  python src/ml_data.py  and  python src/autoencoder.py  first")
    checkpoint = torch.load(MODEL_FILE, map_location="cpu")
    model = AutoEncoder(checkpoint["n_inputs"], checkpoint["latent"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    stats = np.load(FEATURES)
    return model, checkpoint["threshold"], stats["mean"], stats["std"]


def longest_run(flags):
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def ml_detect(path, model, threshold, mean, std):
    columns = (spectrogram_columns(path) - mean) / std
    errors = reconstruction_error(model, columns)
    above = errors > threshold
    run = longest_run(above)
    return dict(verdict="ALERT" if run >= MIN_RUN else "NORMAL",
                above_pct=100.0 * float(above.mean()), run=run,
                mean_error=float(errors.mean()))


# ------------------------------------------------------- rule-based detector
def band_rms(path):
    audio, fs = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    nyq = fs / 2
    sos = butter(4, [LOW_FREQ / nyq, HIGH_FREQ / nyq], btype="bandpass", output="sos")
    return float(np.sqrt(np.mean(sosfilt(sos, audio) ** 2)))


def main():
    model, threshold, mean, std = load_model()
    normal_files = sorted(NORMAL_DIR.glob("*.wav"))
    # filtered_*.wav is an output of the bandpass filter, not an independent test sample
    test_files = [p for p in sorted(TEST_DIR.glob("*.wav"))
                  if not p.name.startswith("filtered")]
    rule_threshold = max(band_rms(p) for p in normal_files) * RULE_MARGIN

    print("AETHERHOUND - ML vs RULE-BASED DETECTION")
    print("----------------------------------------")
    print(f"Autoencoder threshold: {threshold:.4f}  (ALERT = {MIN_RUN}+ columns in a row above it)")
    print(f"Rule-based threshold:  {rule_threshold:.6f} band RMS")
    print()
    width = max(len(p.name) for p in normal_files + test_files) + 2
    print(f"{'File':<{width}}{'Expected':<10}{'Rule':<9}{'ML':<9}{'Above %':>8}{'Longest run':>13}")

    correct = {"rule": 0, "ml": 0}
    total = 0
    false_columns = []
    for expected, files in (("NORMAL", normal_files), ("ALERT", test_files)):
        for path in files:
            rule = "ALERT" if band_rms(path) > rule_threshold else "NORMAL"
            ml = ml_detect(path, model, threshold, mean, std)
            total += 1
            correct["rule"] += rule == expected
            correct["ml"] += ml["verdict"] == expected
            if expected == "NORMAL":
                false_columns.append(ml["above_pct"])
            print(f"{path.name:<{width}}{expected:<10}{rule:<9}{ml['verdict']:<9}"
                  f"{ml['above_pct']:>7.1f}%{ml['run']:>13}")

    print("----------------------------------------")
    print(f"Correct results - rule-based: {correct['rule']}/{total}   ML autoencoder: {correct['ml']}/{total}")
    if false_columns:
        print(f"Normal columns above the ML threshold (false alarms): {np.mean(false_columns):.1f} % on average")
    print("Note: only a few files, so this is a small test, not a full evaluation.")


if __name__ == "__main__":
    main()