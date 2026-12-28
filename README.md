# DLC Assignment 2: Operation Night Shift

A character CNN for phishing URLs and an LSTM/GRU for HDFS log anomalies. Labels: 1 = phishing / anomaly.

## Setup

Python 3.10 or newer:

    python -m venv .venv
    .venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (Linux, macOS)
    pip install -r requirements.txt notebook

## Datasets (not included)

| Download | Put it here |
|---|---|
| [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) | `data/PhiUSIIL_Phishing_URL_Dataset.csv` |
| [Loghub HDFS_v1.zip](https://zenodo.org/records/8196385) | the extracted `preprocessed` folder, as `data/preprocessed/` |

The notebooks look for the files by name, so any subfolder of `data/` works.

## Run order

1. `part1_phishing.ipynb`: split, baseline, CNN, red team
2. `part2_logs.ipynb`: sample, split, count baseline, LSTM, order test, explained blocks
3. `part3_handover.ipynb`: prediction tool, forecast; writes the pinned `requirements.txt` and `manifests/manifest.json`

Score new data with the saved models:

    python predict.py --input redteam_urls.csv --output outputs/redteam_scored.csv
    python predict.py --input outputs/blocks20.csv --output outputs/blocks20_scored.csv

The input needs a column `url` or `events` (for example `E5 E22 E5 E11`). URLs are never opened.

## Files

- `models/`: both networks (`.pt`), both baselines (`.joblib`) and `thresholds.json`, all chosen on validation
- `manifests/`: split membership of every row, dataset SHA-256 hashes and package versions
- `results/`, `figures/`, `outputs/`: test results, plots and scored files

Every random seed is 42. Small differences between machines are possible because of different library versions.
