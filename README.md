# Microloan Fraud Detection

This project finds small business loans that are likely to go unpaid. It reads all 11.4 million loans from the US Paycheck Protection Program (PPP), studies the ones between $10,000 and $20,000, and ranks them so a reviewer can start with the riskiest.

## Results

Run on every loan the US government published. The full output is in [results/results.json](results/results.json).

| | |
|---|---|
| Loans read | 11,468,190 |
| Loans between $10,000 and $20,000 | 2,413,216 |
| Time to read everything, train and test twice | 43 seconds on a 14-core Mac |

| Test | Loans held back at random | Later loans only (from 15 April 2021) |
|---|---|---|
| ROC AUC (0.5 is guessing, 1 is perfect) | **0.855** | 0.674 |
| Unpaid loans found in the riskiest 5% | 29.8% | 14.5% |
| Share of loans to check to find 80% of the unpaid ones | 28.5% | 64.1% |

Checking loans at random, you would need to look at 80% of them to find 80% of the unpaid ones. The model needs 28.5%, which is **64% less manual review**.

**Where it struggles:** it is much weaker on later loans. Lenders and rules changed in spring 2021, so patterns from earlier months no longer fit as well. A real system would need regular retraining.

## What the model learns

"Unpaid" means the lender later charged the loan off. That is a real outcome in the public data. It is a warning sign, but **it is not proof of fraud**, and no public list says which of these loans were fraud.

An earlier version of this project reported a ROC AUC of 0.96. That score was not a fair test: loans were labeled "fraud" by a set of rules, and the model was then given the result of those same rules. That code is kept in [legacy](legacy) for reference.

Some fields are left out on purpose:

- **Loan term and forgiveness.** They were changed after a loan went unpaid. With the term included, the score jumps to 0.999, because the field gives away the answer.
- **Race, ethnicity, gender and veteran status.** They must not affect a decision about a loan.
- **Later activity.** Counts, such as loans at the same address, only look at the same day or earlier.

## Run it

1. Download the 13 CSV files (about 5 GB) from [data.sba.gov](https://data.sba.gov/dataset/ppp-foia) into `data/raw`.
2. Run:

```bash
pip install -r requirements.txt
python -m src.pipeline "data/raw/*.csv" --out output
```

With Docker:

```bash
docker build -f docker/Dockerfile -t microloan .
docker run --rm -v "$PWD/data:/app/data:ro" microloan "data/raw/*.csv"
```

With Airflow, set `MICROLOAN_HOME` to this folder and copy or link `airflow_dags` into your DAGs folder. The `microloan_risk` job checks the files, builds features, trains, and stops if the new model is worse than expected. It was tested with Airflow 3.

## How it works

| File | What it does |
|---|---|
| `src/features.py` | Reads the CSV files with DuckDB and builds 28 features per loan |
| `src/model.py` | Trains an XGBoost model and tests it in two ways |
| `src/pipeline.py` | Runs both steps from the command line |
| `src/fraud_detector.py` | The original rule-based risk score, which explains single loans |
| `airflow_dags/` | The scheduled job |
| `tests/` | Tests that use made-up loans, so they need no download |

```bash
python -m pytest
```

## Background

This grew out of a six-person course project and research paper at the University of Windsor on using data warehousing to find risky microloans.
