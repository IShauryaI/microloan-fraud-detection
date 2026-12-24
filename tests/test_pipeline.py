"""Run with: python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from src import features, model, pipeline


def fake_loans(count: int = 6000) -> pd.DataFrame:
    """Made-up loans in the same layout as the public files. Home addresses go unpaid more often."""
    random = np.random.default_rng(1)
    days = pd.Timestamp("2021-01-15") + pd.to_timedelta(random.integers(0, 130, count), unit="D")
    home = random.random(count) < 0.3
    unpaid = random.random(count) < np.where(home, 0.5, 0.03)
    return pd.DataFrame(
        {
            "LoanNumber": np.arange(count) + 1_000_000,
            "DateApproved": days.strftime("%m/%d/%Y"),
            "LoanStatus": np.where(unpaid, "Charged Off", "Paid in Full"),
            "InitialApprovalAmount": random.integers(8_000, 22_000, count),
            "JobsReported": random.integers(1, 4, count),
            "ProcessingMethod": "PPP",
            "BorrowerState": random.choice(["TX", "NY"], count),
            "BorrowerZip": "10001-0000",
            "BorrowerAddress": np.where(home, "1 Main St Apt 2", "1 Main St"),
            "BorrowerName": [f"José Shop {i} LLC" for i in range(count)],
            "OriginatingLender": random.choice(["A", "B"], count),
            "SBAOfficeCode": "0101",
            "NAICSCode": "812112",
            "BusinessType": "Corporation",
            "BusinessAgeDescription": "New",
            "RuralUrbanIndicator": "U",
            "HubzoneIndicator": "N",
            "LMIIndicator": "N",
            "FranchiseName": None,
            "PAYROLL_PROCEED": 9000,
            "Term": np.where(unpaid, 36, 60),
            "Race": "Unanswered",
            "Gender": "Unanswered",
        }
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    fake_loans().to_csv(folder / "loans.csv", index=False, encoding="latin-1")
    return str(folder / "*.csv")


@pytest.fixture(scope="module")
def table(source, tmp_path_factory):
    path = tmp_path_factory.mktemp("out") / "small.parquet"
    return features.build(source, path), pd.read_parquet(path)


def test_keeps_every_loan_even_with_accented_names(table):
    assert table[0]["loans_read"] == 6000


def test_keeps_only_small_loans(table):
    assert table[1].amount.between(features.LOW, features.HIGH).all()


def test_fields_that_give_away_the_answer_or_are_unfair_are_left_out(table):
    columns = " ".join(model.prepare(table[1])[0].columns).lower()
    for word in ("term", "status", "forgive", "race", "gender", "ethnic", "veteran"):
        assert word not in columns


def test_counts_do_not_look_into_the_future(table):
    loans = table[1]
    first_day = loans.approved == loans.approved.min()
    assert loans[first_day].zip_so_far.max() < loans.zip_so_far.max()


def test_finds_the_pattern_in_made_up_data(source, tmp_path):
    results = pipeline.run(source, tmp_path)
    assert results["held_back_at_random"]["roc_auc"] > 0.75
    assert (tmp_path / "model.json").exists()


def test_measure():
    outcome = np.array([1, 0, 0, 0] * 25)
    result = model.measure(outcome, outcome.astype(float))
    assert result["roc_auc"] == 1
    assert result["percent_of_loans_to_check_to_find"]["80%"] == 20
