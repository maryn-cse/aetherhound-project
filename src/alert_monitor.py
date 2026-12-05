
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from autoencoder import reconstruction_error
from ml_data import NPERSEG, spectrogram_columns
from ml_detector import MIN_RUN, load_model

LOG_FILE = Path("logs/ml_alerts.log")
DEFAULT_FILE = Path("data/test/test_02.wav")
BEEP_HZ, BEEP_MS = 1000, 250
BEEP_COOLDOWN = 1.5      # seconds between beeps
HOLD_SECONDS = 1.0       # keep the ALERT on screen for 1 s after the last high error
EVENT_GAP_SECONDS = 0.3  # a pause longer than this ends an event, the next burst is a new event

RESET = "\033[0m"
GREEN = "\033[42;30m"
FLASH_A = "\033[41;97;1m"   # white text on red
FLASH_B = "\033[40;91;1m"   # red text on black


def beep():
    """Local buzzer: a short beep on Windows, the terminal bell elsewhere."""
    try:
        import winsound
        winsound.Beep(BEEP_HZ, BEEP_MS)
    except ImportError:
        sys.stdout.write("\a")
        sys.stdout.flush()


def dominant_frequency(columns, index, min_run, sample_rate):
    """Frequency (Hz) that stands out most from normal sound during an alert event.

    `columns` are the normalised spectrogram columns (normal sound = values near 0), so the
    strongest deviation is the covert signal, not the steady fan hum.
    """
    first = max(0, index - min_run + 1)
    deviation = columns[first:index + 1].mean(axis=0)
    return float(np.argmax(deviation) * sample_rate / NPERSEG)


def write_log(filename, audio_time, error, frequency=None):
    LOG_FILE.parent.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    freq_text = f" | frequency {frequency:.0f} Hz" if frequency is not None else ""
    with open(LOG_FILE, "a") as f:
        f.write(f"{stamp} | ML ALERT | {filename} | audio time {audio_time:.2f}s"
                f"{freq_text} | error {error:.3f}\n")


def draw(alert, now, audio_time, error, threshold, run):
    if alert:
        colour = FLASH_A if int(now * 5) % 2 == 0 else FLASH_B     # flashes 5 times a second
        label = " ALERT: covert signal detected "
    else:
        colour, label = GREEN, " NORMAL "
    sys.stdout.write(f"\r\033[2K{colour}{label}{RESET}  t={audio_time:6.2f}s  "
                     f"error={error:7.3f}  threshold={threshold:.3f}  run={run:3d}")
    sys.stdout.flush()


def monitor(errors, threshold, hop_seconds, filename, realtime=True, beeper=beep, locate=None):
    """Go through the errors column by column.
    Returns a list of (time, error, frequency) alert events.
    locate(column_index) -> frequency in Hz (optional)."""
    events = []
    run = 0
    alert_until = -1.0         # audio time until which ALERT stays on screen
    last_beep = -1e9           # audio time of the last beep
    last_high = -1e9           # audio time of the last column that was part of an alert
    in_event = False
    start = time.perf_counter()

    for i, error in enumerate(errors):
        audio_time = i * hop_seconds
        if realtime:                                   # play at the speed of the real signal
            wait = start + audio_time - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        now = time.perf_counter()

        run = run + 1 if error > threshold else 0
        if run >= MIN_RUN:
            alert_until = audio_time + HOLD_SECONDS
            last_high = audio_time
            if not in_event:
                in_event = True
                frequency = locate(i) if locate else None
                events.append((audio_time, float(error), frequency))
                write_log(filename, audio_time, float(error), frequency)
            if audio_time - last_beep > BEEP_COOLDOWN:
                last_beep = audio_time
                threading.Thread(target=beeper, daemon=True).start()
        elif audio_time - last_high > EVENT_GAP_SECONDS:
            in_event = False                           # the burst has ended

        if realtime or i % 50 == 0:
            draw(audio_time <= alert_until, now, audio_time, float(error), threshold, run)
    return events


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fast = "--fast" in sys.argv
    path = Path(args[0]) if args else DEFAULT_FILE
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    os.system("")                       # turns on colours in the Windows terminal
    model, threshold, mean, std = load_model()
    columns = (spectrogram_columns(path) - mean) / std
    errors = reconstruction_error(model, columns)
    sample_rate = sf.info(str(path)).samplerate
    hop_seconds = (NPERSEG // 2) / sample_rate

    def locate(index):
        return dominant_frequency(columns, index, MIN_RUN, sample_rate)

    print("AETHERHOUND - ML ALERT MONITOR")
    print("------------------------------")
    print(f"File: {path.name}   |   threshold: {threshold:.4f}   |   "
          f"ALERT = {MIN_RUN}+ columns in a row above it")
    print("Press Ctrl+C to stop.\n")
    try:
        events = monitor(errors, threshold, hop_seconds, path.name, realtime=not fast, locate=locate)
    except KeyboardInterrupt:
        print(f"{RESET}\nStopped.")
        return

    print(f"{RESET}\n\n------------------------------")
    print(f"Alert events: {len(events)}")
    for t, e, freq in events:
        print(f"  ALERT at {t:6.2f} s   frequency {freq:6.0f} Hz   (error {e:.3f})")
    if events:
        print(f"Saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()
