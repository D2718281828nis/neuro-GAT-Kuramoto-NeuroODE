# STEW: Simultaneous Task EEG Workload

This folder holds the STEW recordings used by `examples/stew_real_experiment.py`. They are committed on purpose, so the real-data runs work right after cloning.

| | |
|---|---|
| Files | 96 = 48 subjects × 2 conditions: `subNN_lo.txt` (rest) and `subNN_hi.txt` (SIMKAP multitasking workload) |
| Format | plain text, one row per sample, 14 columns: Emotiv EPOC channels (the loader checks the channel count) |
| Length | 19 200 samples per file: 150 s at 128 Hz |
| Ratings | subjective workload ratings — `ratings.txt` in the repository root (subject, rest rating, task rating) |
| Source | W. L. Lim, O. Sourina, L. P. Wang, “STEW: Simultaneous Task EEG Workload Data Set”, *IEEE Trans. Neural Syst. Rehabil. Eng.* 26 (11), 2106–2114, 2018; data on IEEE DataPort, DOI [10.21227/44r8-ya50](https://doi.org/10.21227/44r8-ya50) |

**Licence.** Redistribution follows the terms of the IEEE DataPort record above; check them there before reusing these files elsewhere, and cite the paper above when using the data.
