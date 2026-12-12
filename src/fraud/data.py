"""Download, load and split the credit card transactions data.

The data is the European card-holder dataset (September 2013, two days, 284,807 transactions) published by
the ULB Machine Learning Group, fetched here from OpenML (dataset 1597) so no Kaggle account is needed.
OpenML stores the `Time` column as a row-id attribute, which most loaders silently drop, so this module
parses the raw ARFF file directly to keep it.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ARFF_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
ARFF_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"
PCA = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *PCA, "Amount"]
TARGET = "Class"
SECONDS_PER_DAY = 24 * 3600


def parse_arff(text: str) -> pd.DataFrame:
    """Parse the creditcard ARFF text into a DataFrame with Time, V1-V28, Amount and Class."""
    header, _, body = text.partition("@DATA") if "@DATA" in text else text.partition("@data")
    names = [line.split()[1].strip("'\"") for line in header.splitlines()
             if line.lower().startswith("@attribute")]
    df = pd.read_csv(io.StringIO(body), header=None, names=names, quotechar="'")
    df[TARGET] = df[TARGET].astype(str).str.strip("'\"").astype(int)
    return df[FEATURES + [TARGET]]


def download(path: str | Path = "data/creditcard.parquet") -> Path:
    """Download the dataset from OpenML once, check its checksum and cache it as Parquet."""
    path = Path(path)
    if path.exists():
        return path
    raw = urllib.request.urlopen(ARFF_URL, timeout=300).read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if hashlib.md5(raw).hexdigest() != ARFF_MD5:
        raise ValueError("Downloaded file does not match the published OpenML checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    parse_arff(raw.decode("utf-8")).to_parquet(path, index=False)
    return path


def load(path: str | Path = "data/creditcard.parquet") -> pd.DataFrame:
    """Load the cached data, downloading it first if needed, with derived time features."""
    df = pd.read_parquet(download(path))
    validate(df)
    return add_time_features(df)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour of day (the data starts at midnight on day 1, per the dataset description) and day number."""
    df = df.copy()
    df["hour"] = (df["Time"] // 3600 % 24).astype(int)
    df["day"] = (df["Time"] // SECONDS_PER_DAY).astype(int) + 1
    return df


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df[needed].isna().any().any():
        raise ValueError("Missing values in: " + ", ".join(c for c in needed if df[c].isna().any()))
    if (df["Amount"] < 0).any():
        raise ValueError("Amount must be non-negative")
    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Transactions must be sorted by Time")
    if require_target and not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Class must be 0 or 1")


def temporal_split(df: pd.DataFrame, fractions=(0.6, 0.2, 0.2)) -> tuple[pd.DataFrame, ...]:
    """Split into consecutive time periods (train, validation, test) by transaction order.

    Fraud models score future transactions, so every evaluation set lies strictly after the data the model
    was trained on.
    """
    if not np.isclose(sum(fractions), 1):
        raise ValueError("fractions must sum to 1")
    cuts = np.cumsum([0, *fractions])
    n = len(df)
    bounds = [int(round(c * n)) for c in cuts]
    return tuple(df.iloc[a:b] for a, b in zip(bounds[:-1], bounds[1:]))


def expanding_window_folds(n: int, n_folds: int = 5, min_train_fraction: float = 0.4):
    """Yield (train_idx, test_idx) for expanding-window cross-validation over n time-ordered rows."""
    start = int(n * min_train_fraction)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        yield np.arange(0, a), np.arange(a, b)
