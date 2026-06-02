# Auto Update Stock Predictor

This repository automates iterative training for a next-day direction classifier on Indian stock data (Reliance Industries), tracks experiment metrics, and updates model/feature code through LLM-assisted loops.

## What this project contains

- `data.py` – downloads raw market data from Yahoo Finance and prepares labeled datasets.
- `features.py` – feature engineering pipeline used for training.
- `new.py` – current training script (sequence model + evaluation output).
- `loop.py` – orchestration loop that:
  - runs training,
  - parses logs/metrics,
  - stores run history in SQLite,
  - asks LLMs for improved training/feature code.
- `metrics.py` – classification metrics including MCC and class-specific precision.
- `results/metrics.db` – experiment history database.

## Data flow

1. Download OHLCV data (`raw_data.csv`).
2. Build features and target (`processed_data.csv`).
3. Train sequence model (`new.py`).
4. Evaluate and print metrics.
5. Persist run metrics in `results/metrics.db`.
6. Use recent history to generate updated training/features in iterative cycles.

## Setup

Create a Python environment and install required libraries:

- `pandas`
- `numpy`
- `scikit-learn`
- `tensorflow` / `keras`
- `yfinance`
- `google-genai`
- `groq`

## Typical usage

### 1) Download raw data

Run:

```bash
python /tmp/workspace/mrbhansali/auto-update-stock-predictor/data.py
```

### 2) Build processed dataset

Use `extract_features()` and `generate_target()` from `data.py` or the orchestration flow in `loop.py` to create `processed_data.csv`.

### 3) Train and evaluate

Run:

```bash
python /tmp/workspace/mrbhansali/auto-update-stock-predictor/new.py
```

### 4) Run auto-improvement loop

Run:

```bash
python /tmp/workspace/mrbhansali/auto-update-stock-predictor/loop.py
```

## Notes

- The project optimizes for **MCC (Matthews Correlation Coefficient)**.
- Keep train/validation/test splits chronological for time-series safety.
- Ensure required API keys are configured before running LLM-driven loop operations.