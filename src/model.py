"""Train and test a model that finds loans likely to go unpaid.

"Unpaid" means the lender later charged the loan off. That is a real outcome from the
public data. It is a sign of trouble, but it is not proof of fraud.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import TEXT_COLUMNS

NOT_FEATURES = ["loan_id", "approved", "status"]
LATER = "2021-04-15"
MOST_COMMON = 900


def prepare(loans: pd.DataFrame) -> tuple:
    """Return (features, outcome, approval date). Loans that are still open are left out."""
    loans = loans[loans.status.isin(["Paid in Full", "Charged Off"])].reset_index(drop=True)
    features = loans.drop(columns=NOT_FEATURES)
    for column in TEXT_COLUMNS:
        text = features[column].astype(str)
        common = text.value_counts().index[:MOST_COMMON]
        features[column] = text.where(text.isin(common), "other").astype("category")
    return features, (loans.status == "Charged Off").astype(int).to_numpy(), pd.to_datetime(loans.approved)


def new_model() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=20,
        enable_categorical=True,
        max_cat_to_onehot=8,
        tree_method="hist",
        random_state=0,
    )


def measure(outcome: np.ndarray, risk: np.ndarray) -> dict:
    order = np.argsort(-risk, kind="stable")
    caught = np.cumsum(outcome[order]) / outcome.sum()
    top = len(outcome) // 20
    share_to_check = {f"{goal:.0%}": round(float(np.searchsorted(caught, goal) + 1) / len(outcome) * 100, 1) for goal in (0.5, 0.8)}
    return {
        "loans": len(outcome),
        "unpaid_percent": round(float(outcome.mean()) * 100, 1),
        "roc_auc": round(float(roc_auc_score(outcome, risk)), 3),
        "average_precision": round(float(average_precision_score(outcome, risk)), 3),
        "unpaid_loans_in_riskiest_5_percent": round(float(caught[top - 1]) * 100, 1),
        "percent_of_loans_to_check_to_find": share_to_check,
    }


def evaluate(loans: pd.DataFrame) -> tuple:
    """Test in two ways: on loans held back at random, and on later loans only."""
    features, outcome, approved = prepare(loans)
    held_back = np.random.default_rng(0).random(len(outcome)) < 0.2
    later = (approved >= LATER).to_numpy()
    results = {}
    for name, test in (("held_back_at_random", held_back), (f"loans_from_{LATER}_onward", later)):
        model = new_model().fit(features[~test], outcome[~test])
        results[name] = measure(outcome[test], model.predict_proba(features[test])[:, 1])
        if test is held_back:
            kept = model
    ranked = pd.Series(kept.feature_importances_, features.columns).sort_values(ascending=False)
    results["most_useful_features"] = ranked.head(8).round(3).astype(float).to_dict()
    return kept, results


def save(model: xgb.XGBClassifier, results: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(folder / "model.json")
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n")
