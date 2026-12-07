# AetherHound - Evaluation Results

## False alarms on normal sound

Number of false alarms out of 3 normal files.

| Normal audio | Rule-based | Autoencoder |
|---|---|---|
| quieter (x 0.7) | 0 / 3 | 1 / 3 |
| louder (x 1.3) | 0 / 3 | 0 / 3 |
| extra noise (10 % of the RMS) | 0 / 3 | 0 / 3 |
| original files (the model was trained on these) | 0 / 3 | 0 / 3 |

## Detection of covert bursts

Each file gets 3 bursts of 0.3 s. Number of files where the alert was raised, out of 3.

| Burst frequency | Burst level | Rule-based | Autoencoder | Autoencoder: bursts found per file | Autoencoder: frequency found |
|---|---|---|---|---|---|
| 1000 Hz | 5 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 1000 Hz | 20 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 1000 Hz | 100 % of RMS | 0 / 3 | 2 / 3 | 3 of 3 | 991 Hz |
| 1500 Hz | 5 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 1500 Hz | 20 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 1500 Hz | 100 % of RMS | 0 / 3 | 2 / 3 | 3 of 3 | 1507 Hz |
| 2500 Hz | 5 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 2500 Hz | 20 % of RMS | 3 / 3 | 0 / 3 | 0 of 3 | - |
| 2500 Hz | 100 % of RMS | 3 / 3 | 2 / 3 | 3 of 3 | 2498 Hz |
| 3500 Hz | 5 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 3500 Hz | 20 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 3500 Hz | 100 % of RMS | 0 / 3 | 2 / 3 | 3 of 3 | 3488 Hz |
| 4500 Hz | 5 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 4500 Hz | 20 % of RMS | 0 / 3 | 0 / 3 | 0 of 3 | - |
| 4500 Hz | 100 % of RMS | 0 / 3 | 2 / 3 | 3 of 3 | 4479 Hz |

## Summary

- Detection rate: rule-based 13 %, autoencoder 22 %
- False alarm rate on changed normal sound: rule-based 0 %, autoencoder 11 %
- Rule-based threshold: 0.010228 band RMS; autoencoder threshold: 0.7994
- The base audio is the same 3 normal files the model was trained on, so this is a robustness test, not a test on new recordings.
