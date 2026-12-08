
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import alert_monitor            # noqa: E402  (src/alert_monitor.py)
import app as web_app           # noqa: E402  (app.py, the Flask backend)
import evaluate                 # noqa: E402  (src/evaluate.py)
from ml_detector import MIN_RUN, longest_run   # noqa: E402

FS = 44100
HOP = 512 / FS          # seconds between two spectrogram columns (nperseg 1024, 50 % overlap)


def flat_errors(length=863):
    return np.full(length, 0.1)


class LongestRunTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(longest_run([]), 0)

    def test_no_true_values(self):
        self.assertEqual(longest_run([False, False, False]), 0)

    def test_finds_the_longest_run(self):
        self.assertEqual(longest_run([0, 1, 1, 0, 1, 1, 1, 0]), 3)

    def test_all_true(self):
        self.assertEqual(longest_run([True] * 7), 7)


class AlertMonitorTests(unittest.TestCase):
    """The monitor must find one event per covert burst and ignore short blips."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_log = alert_monitor.LOG_FILE
        alert_monitor.LOG_FILE = Path(self.tmp.name) / "ml_alerts.log"     # do not touch the real log

    def tearDown(self):
        alert_monitor.LOG_FILE = self.old_log
        self.tmp.cleanup()

    def run_monitor(self, errors, locate=None):
        beeps = []
        with contextlib.redirect_stdout(io.StringIO()):
            events = alert_monitor.monitor(errors, 0.8, HOP, "test.wav", realtime=False,
                                           beeper=lambda: beeps.append(1), locate=locate)
        return events, beeps

    def test_normal_audio_gives_no_event(self):
        events, beeps = self.run_monitor(flat_errors())
        self.assertEqual((len(events), len(beeps)), (0, 0))

    def test_short_blip_is_ignored(self):
        errors = flat_errors()
        errors[300:300 + MIN_RUN - 1] = 2.0
        self.assertEqual(len(self.run_monitor(errors)[0]), 0)

    def test_one_burst_is_one_event(self):
        errors = flat_errors()
        errors[100:117] = 2.0
        events, _ = self.run_monitor(errors)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0][0], (100 + MIN_RUN - 1) * HOP, places=2)

    def test_two_bursts_far_apart_are_two_events(self):
        errors = flat_errors()
        errors[100:117] = 2.0
        errors[300:317] = 2.0
        self.assertEqual(len(self.run_monitor(errors)[0]), 2)

    def test_bursts_half_a_second_apart_are_two_events_with_one_beep(self):
        errors = flat_errors()
        errors[100:117] = 2.0
        errors[143:160] = 2.0                     # 0.5 s later
        events, beeps = self.run_monitor(errors)
        self.assertEqual(len(events), 2)
        self.assertEqual(len(beeps), 1)           # the buzzer waits 1.5 s between beeps

    def test_small_dip_inside_a_burst_is_still_one_event(self):
        errors = flat_errors()
        errors[100:140] = 2.0
        errors[120:122] = 0.1
        self.assertEqual(len(self.run_monitor(errors)[0]), 1)

    def test_every_event_is_written_to_the_log_with_its_frequency(self):
        errors = flat_errors()
        errors[100:117] = 2.0
        errors[300:317] = 2.0
        self.run_monitor(errors, locate=lambda index: 2498.0)
        lines = alert_monitor.LOG_FILE.read_text().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("frequency 2498 Hz" in line for line in lines))


class DominantFrequencyTests(unittest.TestCase):
    def test_finds_the_bin_that_stands_out(self):
        columns = np.zeros((30, 117))
        columns[10:15, 58] = 5.0                  # bin 58 = 58 x 44100 / 1024 = 2498 Hz
        frequency = alert_monitor.dominant_frequency(columns, index=14, min_run=5, sample_rate=FS)
        self.assertAlmostEqual(frequency, 2498.0, delta=1.0)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.random.default_rng(0).normal(0, 0.1, FS * 10)

    def test_add_bursts_changes_only_the_burst_moments(self):
        out = evaluate.add_bursts(self.audio, FS, 2500, 1.0)
        self.assertEqual(len(out), len(self.audio))
        self.assertTrue(np.array_equal(out[:FS], self.audio[:FS]))                   # before the first burst
        self.assertFalse(np.array_equal(out[2 * FS:int(2.3 * FS)],
                                        self.audio[2 * FS:int(2.3 * FS)]))           # inside the first burst

    def test_band_rms_is_larger_for_a_tone_inside_the_band(self):
        t = np.arange(FS * 2) / FS
        inside = np.sin(2 * np.pi * 2500 * t)
        outside = np.sin(2 * np.pi * 500 * t)
        self.assertGreater(evaluate.band_rms(inside, FS), 10 * evaluate.band_rms(outside, FS))

    def test_find_events_counts_bursts(self):
        above = np.zeros(863, dtype=bool)
        above[100:117] = True
        above[300:317] = True
        above[500:503] = True                     # too short
        self.assertEqual(len(evaluate.find_events(above, HOP)), 2)


class WebBackendTests(unittest.TestCase):
    def test_find_ml_events(self):
        errors = flat_errors()
        errors[100:117] = 2.0
        errors[500:520] = 2.0
        events = web_app.find_ml_events(errors, 0.8, HOP, MIN_RUN)
        self.assertEqual(len(events), 2)
        self.assertLess(events[0]["time"], events[1]["time"])

    def test_pool_max_keeps_the_peak_and_limits_the_points(self):
        values = np.zeros(1000)
        values[777] = 9.0
        pooled, step = web_app.pool_max(values, points=300)
        self.assertLessEqual(len(pooled), 300)
        self.assertEqual(max(pooled), 9.0)
        self.assertGreaterEqual(step, 1)

    def test_files_outside_the_data_folder_are_refused(self):
        with self.assertRaises(ValueError):
            web_app.project_wav("../outside.wav")
        with self.assertRaises(ValueError):
            web_app.project_wav("app.py")


if __name__ == "__main__":
    unittest.main()