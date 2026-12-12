"""Turn fraud scores into decisions: alert budgets, dollar recovery and cost-based thresholds.

Assumptions (all adjustable):
- every alert is reviewed by an analyst at a fixed cost per review;
- a fraud that is alerted is stopped, so its amount is saved;
- a fraud that is not alerted is lost in full.
"""
from __future__ import annotations

import numpy as np


def _arrays(*xs):
    return [np.asarray(x, dtype=float) for x in xs]


def top_k(score, k: int) -> np.ndarray:
    """Boolean mask of the k highest-scoring transactions (ties broken by order)."""
    score, = _arrays(score)
    k = int(np.clip(k, 0, len(score)))
    mask = np.zeros(len(score), dtype=bool)
    if k:
        mask[np.argsort(-score, kind="stable")[:k]] = True
    return mask


def capture_at_budget(y, amount, score, k: int) -> dict:
    """Share of fraud cases and of fraud dollars caught when the top k transactions are reviewed."""
    y, amount = _arrays(y, amount)
    flagged = top_k(score, k)
    caught = flagged & (y == 1)
    return {
        "alerts": int(flagged.sum()),
        "frauds_caught": int(caught.sum()),
        "recall": caught.sum() / max(y.sum(), 1),
        "dollars_caught": float(amount[caught].sum()),
        "dollar_recall": amount[caught].sum() / max(amount[y == 1].sum(), 1e-9),
        "precision": caught.sum() / max(flagged.sum(), 1),
    }


def net_savings(y, amount, flagged, review_cost: float) -> float:
    """Fraud dollars stopped minus the cost of reviewing every alert."""
    y, amount, flagged = _arrays(y, amount, flagged)
    flagged = flagged.astype(bool)
    return float(amount[flagged & (y == 1)].sum() - review_cost * flagged.sum())


def savings_curve(y, amount, score, review_cost: float):
    """Net savings for every possible alert count, reviewing transactions in score order.

    Returns (alert_counts, savings) where savings[i] is the result of reviewing the top alert_counts[i].
    """
    y, amount, score = _arrays(y, amount, score)
    order = np.argsort(-score, kind="stable")
    gained = np.cumsum(np.where(y[order] == 1, amount[order], 0.0))
    counts = np.arange(1, len(score) + 1)
    return np.concatenate([[0], counts]), np.concatenate([[0.0], gained - review_cost * counts])


def best_threshold(y, amount, score, review_cost: float) -> float:
    """Score threshold that maximises net savings on the given (validation) data.

    Transactions scoring at or above the threshold are alerted. Returns +inf if no alert pays for itself.
    """
    y, amount, score = _arrays(y, amount, score)
    counts, savings = savings_curve(y, amount, score, review_cost)
    best = int(np.argmax(savings))
    if best == 0:
        return float("inf")
    return float(np.sort(score)[::-1][best - 1])


def expected_loss(prob, amount):
    """Expected fraud loss of each transaction: calibrated fraud probability times amount."""
    prob, amount = _arrays(prob, amount)
    return prob * amount
