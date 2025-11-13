H-1B Approval Predictor

Purpose

This repository contains scripts used to explore whether H-1B visa application data can be used to predict approval (CERTIFIED) vs denial (DENIED). The conclusion of the analysis: with the features in this dataset we cannot reliably predict approval — the data is highly imbalanced and models mainly learn the dominant class.

Files

- `main.py` — Full pipeline that loads the complete CSV, preprocesses, trains three models (Logistic Regression, Random Forest, XGBoost) on the full dataset and prints three report outputs:
  - `OUTPUT FOR REPORT: TABLE 1` — Class imbalance counts (%).
  - `OUTPUT FOR REPORT: TABLE 2` — Model performance table (accuracy, precision/recall/F1 for the DENIED class).
  - `OUTPUT FOR REPORT: FIGURE 1` — Feature importance plot saved as `figure1.png`.

- `main2.py` — Faster variant that samples 10% of the filtered dataset before training; otherwise produces the same outputs. Use this when you need a quicker run for development or CI.

Dataset

The data used in these scripts is the H-1B Applications dataset (Kaggle). Original source/example: https://www.kaggle.com/code/gpreda/h-1b-visa-applications/data

By default the scripts look for the CSV file at the path specified in the `H1B_CSV_PATH` environment variable. If that variable is not set, they fall back to `./h1b_kaggle.csv` in the repository root.

If the CSV is not present, the scripts will attempt to download it automatically using the `kaggle` CLI only if the environment is configured (either `~/.kaggle/kaggle.json` exists or `KAGGLE_USERNAME`/`KAGGLE_KEY` are set). If credentials are not available the scripts will print clear instructions instead of attempting a download.

How to prepare your environment

1. Create and activate a Python virtual environment. Example using venv:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install required Python packages:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

(If `requirements.txt` is not present, install: pandas scikit-learn matplotlib seaborn xgboost imbalanced-learn tabulate)

3. (Optional) To enable automatic dataset download, install and configure the Kaggle CLI and add your credentials:

```bash
pip install kaggle
# create ~/.kaggle/kaggle.json with your kaggle username/key or set env vars
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
```

How to run

- Quick dev run (sampled):

```bash
H1B_CSV_PATH=/path/to/h1b_kaggle.csv .venv/bin/python main2.py
```

- Full run:

```bash
H1B_CSV_PATH=/path/to/h1b_kaggle.csv .venv/bin/python main.py
```

Outputs

- The scripts print the REPORT blocks to stdout (TABLE 1, TABLE 2, and FIGURE 1). `figure1.png` is saved to the working directory.

Notes & Verdict

The verdict from experiments included in this repository: we cannot reliably predict H-1B approval using this dataset alone — models are biased toward the overwhelmingly dominant "CERTIFIED" class and fail to generalize for the minority "DENIED" class. This is documented here to save others time.

License

Add your preferred license when publishing this repo.
