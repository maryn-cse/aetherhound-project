
import io
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from flask import Flask, jsonify, render_template, request
from scipy.signal import butter, sosfilt

PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "data").exists():          # app.py placed inside src/
    PROJECT_ROOT = PROJECT_ROOT.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
NORMAL_DIR = DATA_DIR / "normal"
TEST_DIR = DATA_DIR / "test"
LOG_FILE = PROJECT_ROOT / "logs" / "detections.log"

LOW_FREQ, HIGH_FREQ = 2400, 2600
MULTIPLIER = 1.5

# Only these scripts can be started from the web page. Scripts that overwrite
# data, need the microphone, open windows, or never stop are NOT listed.
ALLOWED_MODULES = [
    "mock_fan_malware.py", "analyze_data.py", "spectrogram.py",
    "bandpass_filter.py", "verify_filter.py", "frequency_detector.py",
    "anomaly_detector.py", "performance_test.py",
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024   # 25 MB upload limit


# ---------------------------------------------------------------- detection
def band_rms(source):
    """Band RMS and duration of a WAV (path or file object)."""
    audio, fs = sf.read(source)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < fs // 10:
        raise ValueError("Audio is too short (less than 0.1 s)")
    nyq = fs / 2
    sos = butter(4, [LOW_FREQ / nyq, HIGH_FREQ / nyq], btype="bandpass", output="sos")
    filtered = sosfilt(sos, audio)
    return float(np.sqrt(np.mean(filtered ** 2))), len(audio) / fs


def baseline():
    """Highest band RMS among the normal samples in data/normal.

    The maximum is used (not the average), so every normal sample stays
    below the threshold even when the normal files differ from each other.
    """
    values = [band_rms(str(p))[0] for p in sorted(NORMAL_DIR.glob("*.wav"))]
    if not values:
        raise FileNotFoundError("No normal WAV files found in data/normal")
    return float(np.max(values)), len(values)


def make_result(filename, rms, duration):
    base, n_normal = baseline()
    threshold = base * MULTIPLIER
    verdict = "ALERT" if rms > threshold else "NORMAL"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    LOG_FILE.parent.mkdir(exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(f"{stamp} | {verdict} | {filename} | "
                f"band_rms={rms:.6f} | threshold={threshold:.6f}\n")
    return dict(
        timestamp=stamp, filename=filename, verdict=verdict, result=verdict,
        band_rms=rms, threshold=threshold, baseline=base,
        ratio=round(rms / threshold, 2), duration=round(duration, 1),
        normal_samples=n_normal, band=f"{LOW_FREQ}-{HIGH_FREQ} Hz",
    )


def read_history(limit=15):
    """Detection entries (newest first) from logs/detections.log."""
    if not LOG_FILE.exists():
        return []
    rows = []
    for line in LOG_FILE.read_text().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 5 and parts[3].startswith("band_rms=") and parts[4].startswith("threshold="):
            rows.append(dict(timestamp=parts[0], verdict=parts[1], filename=parts[2],
                             band_rms=parts[3].split("=")[1], threshold=parts[4].split("=")[1]))
    return rows[-limit:][::-1]


def project_wav(relative):
    """Resolve a WAV inside the data folder (no access outside it)."""
    path = (PROJECT_ROOT / relative).resolve()
    if DATA_DIR.resolve() not in path.parents or path.suffix.lower() != ".wav" or not path.exists():
        raise ValueError("Choose a WAV file from the data folder")
    return path


def find_by_name(filename):
    name = Path(filename).name
    if name != filename or not name.lower().endswith(".wav"):
        raise ValueError("Invalid file name")
    for folder in (NORMAL_DIR, TEST_DIR):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{name} not found in data/normal or data/test")


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/tabs")
def tabs():
    return render_template("index_tabs.html")


# ---------------------------------------------------------------- API
@app.route("/api/files")
def api_files():
    return jsonify(sorted(str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
                          for p in DATA_DIR.rglob("*.wav")))


@app.route("/api/history")
def api_history():
    return jsonify(read_history())


@app.route("/api/logs")
def api_logs():
    if not LOG_FILE.exists():
        return jsonify([])
    return jsonify(LOG_FILE.read_text().splitlines()[-30:][::-1])


@app.route("/api/analyze", methods=["POST"])      # Threat Monitor page
def api_analyze():
    try:
        if "file" in request.files and request.files["file"].filename:
            upload = request.files["file"]
            name = Path(upload.filename).name
            rms, duration = band_rms(io.BytesIO(upload.read()))
        else:
            path = project_wav((request.get_json(silent=True) or {}).get("path", ""))
            name = path.name
            rms, duration = band_rms(str(path))
        return jsonify(make_result(name, rms, duration))
    except Exception as error:
        return jsonify(error=str(error), message=str(error)), 400


@app.route("/api/classify", methods=["POST"])     # tabs page
def api_classify():
    try:
        path = find_by_name((request.get_json(silent=True) or {}).get("filename", ""))
        rms, duration = band_rms(str(path))
        return jsonify(make_result(path.name, rms, duration))
    except Exception as error:
        return jsonify(status="error", error=str(error), message=str(error)), 400


@app.route("/api/modules")
def api_modules():
    return jsonify([m for m in ALLOWED_MODULES if (SRC_DIR / m).exists()])


@app.route("/api/run/<filename>", methods=["POST"])
def api_run(filename):
    if filename not in ALLOWED_MODULES or not (SRC_DIR / filename).exists():
        return jsonify(status="error", message="This module is not allowed"), 400
    env = dict(os.environ, MPLBACKEND="Agg")      # graphs are saved, no window opens
    try:
        r = subprocess.run([sys.executable, str(SRC_DIR / filename)], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, timeout=60, env=env,
                           stdin=subprocess.DEVNULL)
        return jsonify(status="success" if r.returncode == 0 else "error",
                       output=r.stdout, errors=r.stderr)
    except subprocess.TimeoutExpired:
        return jsonify(status="error", message="Timed out after 60 seconds"), 400
    except Exception as error:
        return jsonify(status="error", message=str(error)), 400


# ---------------------------------------------------------------- ML alert (autoencoder)
ML_LOG_FILE = PROJECT_ROOT / "logs" / "ml_alerts.log"
ML_HOLD_SECONDS = 1.0      # one alert event covers 1 s after the last high error
ML_POINTS = 300            # the chart gets at most 300 points
_ml_cache = {}


def _ml_errors(path):
    """Autoencoder reconstruction error for every spectrogram column of a WAV file.
    Needs PyTorch and data/ml/autoencoder.pt (python src/ml_data.py, python src/autoencoder.py)."""
    os.chdir(PROJECT_ROOT)                      # the ML scripts use paths like data/ml/...
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from autoencoder import reconstruction_error
    from ml_data import NPERSEG, spectrogram_columns
    from ml_detector import MIN_RUN, load_model
    if "model" not in _ml_cache:
        _ml_cache["model"] = load_model()
    model, threshold, mean, std = _ml_cache["model"]
    columns = (spectrogram_columns(path) - mean) / std
    errors = reconstruction_error(model, columns)
    hop = (NPERSEG // 2) / sf.info(str(path)).samplerate
    return errors, float(threshold), hop, MIN_RUN


def find_ml_events(errors, threshold, hop, min_run, hold=ML_HOLD_SECONDS):
    """ALERT event = min_run columns in a row above the threshold."""
    events, run, alert_until, in_event = [], 0, -1.0, False
    for i, error in enumerate(errors):
        t = i * hop
        run = run + 1 if error > threshold else 0
        if run >= min_run:
            alert_until = t + hold
            if not in_event:
                in_event = True
                events.append(dict(index=i, time=round(t, 2), error=round(float(error), 3)))
        elif t > alert_until:
            in_event = False
    return events


def pool_max(values, points=ML_POINTS):
    """Shrink a long array for the chart, keeping the peaks."""
    step = max(1, -(-len(values) // points))
    return [float(np.max(values[i:i + step])) for i in range(0, len(values), step)], step


@app.route("/api/ml_analyze", methods=["POST"])
def api_ml_analyze():
    try:
        path = project_wav((request.get_json(silent=True) or {}).get("path", ""))
        errors, threshold, hop, min_run = _ml_errors(path)
        events = find_ml_events(errors, threshold, hop, min_run)
        pooled, step = pool_max(errors)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ML_LOG_FILE.parent.mkdir(exist_ok=True)
        with open(ML_LOG_FILE, "a") as f:
            for ev in events:
                f.write(f"{stamp} | ML ALERT | {path.name} | audio time {ev['time']:.2f}s | "
                        f"error {ev['error']:.3f}\n")
        for ev in events:
            ev["point"] = ev["index"] // step
        return jsonify(filename=path.name, verdict="ALERT" if events else "NORMAL",
                       timestamp=stamp, threshold=threshold, min_run=min_run, hop=hop,
                       duration=round(len(errors) * hop, 1), errors=pooled, events=events,
                       above_pct=round(100.0 * float(np.mean(errors > threshold)), 1))
    except (Exception, SystemExit) as error:      # SystemExit: model file missing
        message = str(error) or "ML model is not ready"
        return jsonify(error=message, message=message), 400


if __name__ == "__main__":
    app.run(debug=False)