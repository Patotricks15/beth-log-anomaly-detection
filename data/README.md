# Data provenance

- **Dataset:** `katehighnam/beth-dataset` on Kaggle (BETH: Linux honeypot system events collected from real sensors, with labelled malicious and benign events).
- **URL:** https://www.kaggle.com/datasets/katehighnam/beth-dataset
- **Date read:** 2026-11-26
- **Download command:** `kaggle datasets download -d katehighnam/beth-dataset -p data/raw --unzip`
- **License:** the Kaggle CLI printed `License(s): CC0-1.0` during download. Verify on the Kaggle dataset page before reuse.
- **Raw files** (in `data/raw/`, not committed):
  - `labelled_training_data.csv` (763,144 rows)
  - `labelled_validation_data.csv` (188,967 rows)
  - `labelled_testing_data.csv` (188,967 rows)
  - Auxiliary files from the same archive (`labelled_2021may-*.csv`, `*-dns.csv`) are not used by this project.

## Cleaning and loading

- Only the columns the project needs are read: the numeric kernel fields, `eventName`, the labels `sus` and `evil`, and `processName` and `hostName` (audit only). `args` and `stackAddresses` are not loaded.
- Columns are renamed to snake_case in `src/beth_anomaly/data.py`.
- No nulls were found in any split, so no rows are dropped.
- Benign events are defined as `sus == 0 and evil == 0`. This removes 1,269 suspicious training events.
- Raw CSVs are git-ignored and must be downloaded again to rerun the notebook.
