# AetherHound - Air-Gapped Signal Anomaly Detection

Cybersecurity Internship Project | Infotact Solutions | Project 

AetherHound detects **covert channels** in air-gapped servers. Malware on an air-gapped
machine can make the CPU fan pulse in a pattern (like Morse code). A microphone or radio
nearby can hear this pattern and steal data. AetherHound learns what normal sound looks
like and raises an alert when it finds a hidden signal.

This is a **software-only prototype**. I did not have the hardware from the project brief
(Raspberry Pi, HackRF SDR, ultrasonic microphones), so the signals are simulated or recorded
with a normal microphone.

## Features

| Area | What it does |
|---|---|
| Signal simulation | Normal and suspicious audio files, a mock fan malware pulse pattern (`fan_pulse.csv`) |
| Signal processing | Waveforms, STFT spectrograms, 2400-2600 Hz bandpass filter |
| Rule-based detector | Band RMS compared with a threshold from the normal samples |
| ML detector | Autoencoder (PyTorch) trained only on normal audio |
| Alerts | Terminal alert with red flash and buzzer, alert log with the time and frequency of every covert burst |
| Interfaces | Terminal waterfall, Tkinter dashboard, Flask web page |

## How detection works

**Rule-based:** the covert burst in my simulation is at 2500 Hz, so the detector measures the
RMS of the 2400-2600 Hz band. Threshold = 1.5 x the highest band RMS of the normal files.
If the band RMS is above the threshold, the result is ALERT, otherwise NORMAL.

**Autoencoder:** each spectrogram column (one moment of sound, 117 frequency values) is one
input. The network compresses it to 12 values and rebuilds it. It is trained only on normal
audio, so a covert signal is rebuilt badly and the reconstruction error is high. An ALERT needs
5 high-error columns in a row, so single noisy columns are ignored.

**Why band RMS and not overall RMS?** Overall RMS missed the covert signal, because the test
audio had a lower overall RMS (0.23) than the normal audio (0.50). The burst only stands out
inside the selected band.

## Results

Test on 3 normal and 3 test files:

| File | Expected | Rule-based | Autoencoder | Columns above threshold |
|---|---|---|---|---|
| normal_01.wav | NORMAL | NORMAL | NORMAL | 0.0 % |
| normal_02.wav | NORMAL | NORMAL | NORMAL | 0.0 % |
| normal_03.wav | NORMAL | NORMAL | NORMAL | 0.0 % |
| test_01.wav | ALERT | ALERT | ALERT | 100.0 % |
| test_02.wav | ALERT | ALERT | ALERT | 17.3 % |
| test_03.wav | ALERT | ALERT | ALERT | 17.4 % |

Both detectors got 6 of 6 files right. For `test_02` and `test_03` only the burst moments
are flagged. `test_01` is flagged in every column, because the whole file is different from
the normal audio, not only the burst. This is a small test: the autoencoder is trained on only
3 normal files, so the 0 % false alarm is measured on its own training data.

The alert monitor finds each covert burst as a separate event. For `test_02.wav` it found
9 bursts, one every second, each at about 2498 Hz (the simulated burst is at 2500 Hz; the
accuracy is about 43 Hz because of the spectrogram window size). Every event is saved in
`logs/ml_alerts.log` with the time and the frequency.

![Spectrogram of normal and test audio](data/test/spectrogram.png)

![Autoencoder training loss](data/ml/training_loss.png)

## Evaluation on changed and new signals

`src/evaluate.py` changes the 3 normal files (quieter, louder, extra noise) and adds covert
bursts at 5 frequencies and 3 levels. The full tables are in `docs/evaluation_results.md`.

| | Rule-based | Autoencoder |
|---|---|---|
| False alarms on changed normal sound (9 files) | 0 | 1 |
| Loud bursts (100 % of RMS), 5 frequencies (15 files) | 3 (only 2500 Hz) | 10 (all frequencies) |
| Medium bursts (20 % of RMS) (15 files) | 3 (only 2500 Hz) | 0 |
| Weak bursts (5 % of RMS) (15 files) | 0 | 0 |

- The autoencoder finds loud bursts at all 5 frequencies and estimates the frequency well
  (991, 1507, 2498, 3488 and 4479 Hz). The rule-based detector only looks at 2400-2600 Hz.
- The rule-based detector is better for medium bursts at 2500 Hz and had no false alarms.
  The autoencoder error is an average over all 117 frequency bins, so a narrow burst is
  diluted. It also raised a false alarm on one quieter normal file, so it is sensitive to the
  sound level.
- Both detectors missed weak bursts.
- The base audio is the 3 files the model was trained on, so this is a robustness test, not a
  test on new recordings. Each row has only 3 files.

## Project structure

```
AetherHound/
├── app.py                      Flask backend for the web page
├── templates/
│   ├── index.html              Web page: NORMAL / ALERT, history, ML alert
│   └── index_tabs.html         Web page with tabs (overview, detection, modules, logs)
├── src/
│   ├── generate_data.py        normal and test audio
│   ├── generate_test_samples.py  extra normal and test samples
│   ├── record_audio.py         microphone recording
│   ├── mock_fan_malware.py     fan pulse simulation -> fan_pulse.csv
│   ├── analyze_data.py         sample rate, duration, RMS, amplitude
│   ├── visualize_data.py       waveform graphs
│   ├── spectrogram.py          STFT spectrograms
│   ├── bandpass_filter.py      2400-2600 Hz filter
│   ├── verify_filter.py        checks the filter result
│   ├── frequency_detector.py   rule-based band RMS detector
│   ├── anomaly_detector.py     RMS detector (overall RMS)
│   ├── ml_data.py              audio -> training data for the autoencoder
│   ├── autoencoder.py          trains the autoencoder
│   ├── ml_detector.py          autoencoder vs rule-based comparison
│   ├── alert_monitor.py        ML alert with red flash and buzzer
│   ├── cli_waterfall.py        terminal spectrum waterfall
│   ├── evaluate.py             evaluation on changed normal sound and bursts at other frequencies
│   ├── dashboard.py            Tkinter dashboard (waveform, live microphone, detection result)
│   └── performance_test.py     speed check
├── tests/
│   └── test_detection.py       18 unit tests for the detection and alert logic
├── docs/
│   ├── architecture.md         system architecture
│   └── evaluation_results.md   tables from src/evaluate.py
├── data/                       audio files, fan_pulse.csv, spectrogram images
├── logs/                       detection and alert logs
└── requirements.txt
```

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 on Windows. `requirements.txt`: numpy, scipy, matplotlib, sounddevice, soundfile,
flask, torch.

## How to run

Run everything from the project root, with the virtual environment active.

**1. Signals and analysis**
```
python src/generate_test_samples.py
python src/mock_fan_malware.py
python src/analyze_data.py
python src/spectrogram.py
python src/bandpass_filter.py
python src/frequency_detector.py
```
Do not run `generate_data.py` again unless you want new audio: it overwrites `normal_01.wav`
and `test_01.wav`.

**2. Autoencoder**
```
python src/ml_data.py
python src/autoencoder.py
python src/ml_detector.py
```

**3. Alert with red flash and buzzer**
```
python src/alert_monitor.py data/test/test_02.wav
```
Example line in `logs/ml_alerts.log`:
```
2026-12-05 11:19:18 | ML ALERT | test_02.wav | audio time 1.06s | frequency 2498 Hz | error 1.804
```

**4. Terminal waterfall**
```
python src/cli_waterfall.py
```

**5. Tkinter dashboard** (test audio waveform, live microphone waveform, run detection)
```
python src/dashboard.py
```

**6. Web page** (open http://127.0.0.1:5000)
```
python app.py
```
Choose a file and press ANALYZE for a NORMAL / ALERT result. The ML alert panel replays the
signal and flashes red with a beep when the autoencoder finds a covert signal. Results are
saved in `logs/`.

**7. Evaluation** (writes `docs/evaluation_results.md`)
```
python src/evaluate.py
```

**8. Tests**
```
python -m unittest discover -s tests -v
```
18 unit tests check the detection and alert logic.

## Weekly progress

| Week | Work |
|---|---|
| 1 | Repository, signal generation, microphone recording, analysis, waveforms, mock fan malware |
| 2 | STFT spectrograms, bandpass filter, rule-based detector, terminal waterfall |
| 3 | Autoencoder (PyTorch), ML vs rule-based comparison, alert with red flash and buzzer, web page and dashboard |
| 4 | Log of every covert burst with time and frequency, evaluation on changed signals, 18 unit tests, documentation |

## Limitations

- Software-only prototype: no real RF monitoring and no physical source localisation.
- The autoencoder is trained on 3 normal files, so it needs more varied normal audio for a
  proper accuracy and false-alarm test.
- The autoencoder alert works on audio files, not on the live microphone.
- The autoencoder is sensitive to the sound level and can miss medium-strength bursts.
- Both detectors miss weak bursts.
- The terminal waterfall uses ANSI colour codes, not the `curses` library.
- This shows the result of the Python detectors only. It is not a real-world threat confirmation.

## Future work

- Train on more varied normal audio and measure accuracy and false positives on a larger dataset.
- Test signals at other frequencies, which the autoencoder may catch but the 2400-2600 Hz rule cannot.
- Make the autoencoder less sensitive to the sound level (normalise the level, train on louder and quieter audio).
- Move the heavy DSP math to C++ for speed.
- SDR hardware and ultrasonic microphones.