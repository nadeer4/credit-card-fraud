"""Command-line training and scoring.

    python -m fraud.cli train --out models/fraud_model.joblib
    python -m fraud.cli score new_transactions.csv --model models/fraud_model.joblib --review-cost 10

`score` reads transactions with the columns Time, V1-V28 and Amount, and prints the ones worth reviewing:
those whose expected fraud loss (probability x amount) exceeds the cost of a review, largest first.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from . import costs
from .data import add_time_features, load, validate
from .models import MODEL_FEATURES, gradient_boosting


def train(data_path: str, out: str) -> Path:
    df = load(data_path)
    model = gradient_boosting().fit(df[MODEL_FEATURES], df["Class"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    return out


def score(transactions: pd.DataFrame, model, review_cost: float) -> pd.DataFrame:
    """Score transactions and return those to review, sorted by expected loss."""
    validate(transactions, require_target=False)
    df = add_time_features(transactions)
    out = df[["Time", "Amount"]].copy()
    out["fraud_probability"] = model.predict_proba(df[MODEL_FEATURES])[:, 1]
    out["expected_loss"] = costs.expected_loss(out["fraud_probability"], out["Amount"])
    alerts = out[out["expected_loss"] > review_cost]
    return alerts.sort_values("expected_loss", ascending=False)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="Train or apply the fraud model.")
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train on the full dataset and save the model")
    t.add_argument("--data", default="data/creditcard.parquet")
    t.add_argument("--out", default="models/fraud_model.joblib")
    s = sub.add_parser("score", help="flag transactions worth reviewing")
    s.add_argument("csv")
    s.add_argument("--model", default="models/fraud_model.joblib")
    s.add_argument("--review-cost", type=float, default=10.0, help="cost of one analyst review, in dollars")
    args = ap.parse_args(argv)

    if args.command == "train":
        msg = f"Saved model to {train(args.data, args.out)}"
    else:
        alerts = score(pd.read_csv(args.csv), joblib.load(args.model), args.review_cost)
        msg = (f"{len(alerts)} transaction(s) to review (expected loss above ${args.review_cost:g}):\n"
               + alerts.round({"fraud_probability": 4, "expected_loss": 2}).to_string(index=True))
    print(msg)
    return msg


if __name__ == "__main__":
    main()
