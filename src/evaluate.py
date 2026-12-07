
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, stft

from alert_monitor import dominant_frequency
from autoencoder import reconstruction_error
from ml_data import MAX_FREQ, NORMAL_DIR, NPERSEG
from ml_detector import HIGH_FREQ, LOW_FREQ, MIN_RUN, RULE_MARGIN, load_model, longest_run

RESULT_FILE = Path("docs/evaluation_results.md")

BURST_STARTS = (2.0, 5.0, 8.0)     # seconds
BURST_SECONDS = 0.3
FREQUENCIES = (1000, 1500, 2500, 3500, 4500)    # Hz
LEVELS = (0.05, 0.2, 1.0)                       # burst amplitude as a share of the audio RMS
EVENT_GAP_SECONDS = 0.3


# ---------------------------------------------------------------- helpers
def load_audio(path):
    audio, fs = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(float), fs


def spectrogram(audio, fs):
    freqs, _, Z = stft(audio, fs=fs, nperseg=NPERSEG)
    db = 20 * np.log10(np.abs(Z) + 1e-10)
    return db[freqs <= MAX_FREQ, :].T.astype(np.float32)


def band_rms(audio, fs):
    nyq = fs / 2
    sos = butter(4, [LOW_FREQ / nyq, HIGH_FREQ / nyq], btype="bandpass", output="sos")
    return float(np.sqrt(np.mean(sosfilt(sos, audio) ** 2)))


def add_bursts(audio, fs, frequency, level):
    """Add short tone bursts. level = burst amplitude / RMS of the audio."""
    out = audio.copy()
    n = int(BURST_SECONDS * fs)
    t = np.arange(n) / fs
    fade = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.005 * fs))
    tone = level * np.sqrt(np.mean(audio ** 2)) * np.sin(2 * np.pi * frequency * t) * fade
    for start in BURST_STARTS:
        i = int(start * fs)
        if i + n <= len(out):
            out[i:i + n] += tone
    return out


def find_events(above, hop):
    """Index of the first column of every alert event (MIN_RUN columns in a row)."""
    events, run, last, in_event = [], 0, -1e9, False
    for i, flag in enumerate(above):
        t = i * hop
        run = run + 1 if flag else 0
        if run >= MIN_RUN:
            last = t
            if not in_event:
                in_event = True
                events.append(i)
        elif t - last > EVENT_GAP_SECONDS:
            in_event = False
    return events


class Detectors:
    def __init__(self, normal_clips):
        self.model, self.threshold, self.mean, self.std = load_model()
        self.rule_threshold = max(band_rms(a, fs) for a, fs in normal_clips) * RULE_MARGIN

    def rule(self, audio, fs):
        return band_rms(audio, fs) > self.rule_threshold

    def ml(self, audio, fs):
        """Returns (alert, number of events, estimated frequency in Hz or None)."""
        z = (spectrogram(audio, fs) - self.mean) / self.std
        above = reconstruction_error(self.model, z) > self.threshold
        alert = longest_run(above) >= MIN_RUN
        events = find_events(above, (NPERSEG // 2) / fs)
        freqs = [dominant_frequency(z, i, MIN_RUN, fs) for i in events]
        return alert, len(events), (float(np.median(freqs)) if freqs else None)


# ---------------------------------------------------------------- evaluation
def evaluate():
    files = sorted(NORMAL_DIR.glob("*.wav"))
    if not files:
        raise SystemExit("No normal WAV files found in data/normal")
    clips = [load_audio(p) for p in files]
    det = Detectors(clips)
    rng = np.random.default_rng(0)
    n = len(clips)
    lines = []

    # 1) false alarms on changed normal sound
    variants = [
        ("original files (the model was trained on these)", lambda a: a),
        ("quieter (x 0.7)", lambda a: a * 0.7),
        ("louder (x 1.3)", lambda a: a * 1.3),
        ("extra noise (10 % of the RMS)", lambda a: a + rng.normal(0, 0.1 * np.sqrt(np.mean(a ** 2)), len(a))),
    ]
    lines += ["## False alarms on normal sound", "",
              f"Number of false alarms out of {n} normal files.", "",
              "| Normal audio | Rule-based | Autoencoder |", "|---|---|---|"]
    fa_rule = fa_ml = fa_total = 0
    for name, change in variants[1:] + variants[:1]:
        r = m = 0
        for audio, fs in clips:
            changed = change(audio)
            r += det.rule(changed, fs)
            m += det.ml(changed, fs)[0]
        lines.append(f"| {name} | {r} / {n} | {m} / {n} |")
        if not name.startswith("original"):
            fa_rule, fa_ml, fa_total = fa_rule + r, fa_ml + m, fa_total + n

    # 2) detection of covert bursts at different frequencies and levels
    lines += ["", "## Detection of covert bursts", "",
              f"Each file gets {len(BURST_STARTS)} bursts of {BURST_SECONDS} s. "
              f"Number of files where the alert was raised, out of {n}.", "",
              "| Burst frequency | Burst level | Rule-based | Autoencoder | Autoencoder: bursts found per file | Autoencoder: frequency found |",
              "|---|---|---|---|---|---|"]
    hit_rule = hit_ml = hit_total = 0
    for freq in FREQUENCIES:
        for level in LEVELS:
            r = m = 0
            counts, estimates = [], []
            for audio, fs in clips:
                signal = add_bursts(audio, fs, freq, level)
                r += det.rule(signal, fs)
                alert, count, est = det.ml(signal, fs)
                m += alert
                counts.append(count)
                if est is not None:
                    estimates.append(est)
            found = f"{np.median(estimates):.0f} Hz" if estimates else "-"
            lines.append(f"| {freq} Hz | {level * 100:.0f} % of RMS | {r} / {n} | {m} / {n} | "
                         f"{np.median(counts):.0f} of {len(BURST_STARTS)} | {found} |")
            hit_rule, hit_ml, hit_total = hit_rule + r, hit_ml + m, hit_total + n

    lines += ["", "## Summary", "",
              f"- Detection rate: rule-based {100 * hit_rule / hit_total:.0f} %, "
              f"autoencoder {100 * hit_ml / hit_total:.0f} %",
              f"- False alarm rate on changed normal sound: rule-based {100 * fa_rule / fa_total:.0f} %, "
              f"autoencoder {100 * fa_ml / fa_total:.0f} %",
              f"- Rule-based threshold: {det.rule_threshold:.6f} band RMS; "
              f"autoencoder threshold: {det.threshold:.4f}",
              "- The base audio is the same 3 normal files the model was trained on, so this is a "
              "robustness test, not a test on new recordings."]
    return "\n".join(lines) + "\n"


def main():
    print("AETHERHOUND - EVALUATION")
    print("------------------------")
    text = evaluate()
    print(text)
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text("# AetherHound - Evaluation Results\n\n" + text)
    print(f"Saved: {RESULT_FILE}")


if __name__ == "__main__":
    main()