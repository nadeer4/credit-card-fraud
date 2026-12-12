"""Tests run on small synthetic data, so they need neither the 150 MB dataset nor a network connection."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import costs, data  # noqa: E402
from fraud.cli import main, score  # noqa: E402
from fraud.models import MODEL_FEATURES, gradient_boosting, make_models  # noqa: E402


def synthetic(n=4000, fraud_rate=0.02, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=data.PCA)
    df["V14"] -= 4 * y           # fraud shifts a few components, as in the real data
    df["V17"] -= 3 * y
    df.insert(0, "Time", np.sort(rng.uniform(0, 2 * 86400, n)).round())
    df["Amount"] = np.round(rng.lognormal(3, 1.2, n), 2)
    df["Class"] = y
    return df


@pytest.fixture(scope="module")
def df():
    return data.add_time_features(synthetic())


def test_parse_arff_keeps_time_and_class():
    header = "@relation creditcard\n@attribute Time numeric\n" + "".join(
        f"@attribute V{i} numeric\n" for i in range(1, 29)) + "@attribute Amount numeric\n@attribute Class {'0','1'}\n@data\n"
    rows = ["0," + ",".join(["0.5"] * 28) + ",149.62,'0'", "406," + ",".join(["-1"] * 28) + ",1.0,'1'"]
    out = data.parse_arff(header + "\n".join(rows) + "\n")
    assert list(out.columns) == data.FEATURES + ["Class"]
    assert out["Time"].tolist() == [0, 406]
    assert out["Class"].tolist() == [0, 1]


def test_time_features():
    out = data.add_time_features(pd.DataFrame({"Time": [0, 3599, 3600, 86399, 86400, 90000]}))
    assert out["hour"].tolist() == [0, 0, 1, 23, 0, 1]
    assert out["day"].tolist() == [1, 1, 1, 1, 2, 2]


def test_temporal_split_is_ordered_and_complete(df):
    tr, va, te = data.temporal_split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr["Time"].max() <= va["Time"].min() and va["Time"].max() <= te["Time"].min()
    assert abs(len(tr) / len(df) - 0.6) < 0.01


def test_expanding_window_never_tests_on_the_past():
    folds = list(data.expanding_window_folds(1000, n_folds=5))
    assert len(folds) == 5
    for train_idx, test_idx in folds:
        assert train_idx.max() < test_idx.min()
    assert folds[-1][1].max() == 999


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns="V3"), "Missing columns: V3"),
    (lambda d: d.assign(Amount=-d["Amount"]), "non-negative"),
    (lambda d: d.iloc[::-1], "sorted by Time"),
    (lambda d: d.assign(V5=np.nan), "Missing values in: V5"),
])
def test_validation(change, message):
    with pytest.raises(ValueError, match=message):
        data.validate(change(synthetic(200)))


def test_capture_at_budget_counts_cases_and_dollars():
    y = [1, 0, 1, 0, 1]
    amount = [100, 5, 1, 50, 10]
    score = [0.9, 0.8, 0.7, 0.1, 0.05]
    out = costs.capture_at_budget(y, amount, score, k=3)
    assert out["frauds_caught"] == 2
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["dollars_caught"] == 101
    assert out["dollar_recall"] == pytest.approx(101 / 111)
    assert out["precision"] == pytest.approx(2 / 3)


def test_savings_and_best_threshold():
    y = np.array([1, 0, 1, 0, 0])
    amount = np.array([100, 5, 3, 50, 10])
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    # reviewing top 1: 100 - 10 = 90; top 2: 100 - 20 = 80; top 3: 103 - 30 = 73
    counts, savings = costs.savings_curve(y, amount, score, review_cost=10)
    assert savings[:4].tolist() == [0, 90, 80, 73]
    assert costs.best_threshold(y, amount, score, review_cost=10) == 0.9
    assert costs.best_threshold(y, amount, score, review_cost=1000) == float("inf")
    assert costs.net_savings(y, amount, score >= 0.7, review_cost=10) == 73


def test_expected_loss_ranks_large_amounts_first():
    el = costs.expected_loss([0.5, 0.1], [10, 1000])
    assert el.tolist() == [5, 100]


def test_every_model_trains_on_synthetic_data(df):
    tr, _, te = data.temporal_split(df)
    for name, model in make_models().items():
        if name == "Random forest":
            model.set_params(n_estimators=20)
        p = model.fit(tr[MODEL_FEATURES], tr["Class"]).predict_proba(te[MODEL_FEATURES])[:, 1]
        assert p.shape == (len(te),) and ((p >= 0) & (p <= 1)).all(), name


def test_score_flags_only_transactions_worth_reviewing(df):
    model = gradient_boosting(max_iter=50).fit(df[MODEL_FEATURES], df["Class"])
    new = synthetic(500, seed=1).drop(columns="Class")
    alerts = score(new, model, review_cost=5)
    assert (alerts["expected_loss"] > 5).all()
    assert alerts["expected_loss"].is_monotonic_decreasing
    assert len(alerts) < len(new)


def test_cli_scores_a_csv(df, tmp_path):
    import joblib
    model_path = tmp_path / "model.joblib"
    joblib.dump(gradient_boosting(max_iter=50).fit(df[MODEL_FEATURES], df["Class"]), model_path)
    csv = tmp_path / "new.csv"
    synthetic(300, seed=2).drop(columns="Class").to_csv(csv, index=False)
    out = main(["score", str(csv), "--model", str(model_path), "--review-cost", "5"])
    assert "transaction(s) to review" in out
