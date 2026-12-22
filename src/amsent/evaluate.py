"""Metrics, confidence intervals and the paired significance test."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, recall_score,
                             roc_auc_score)


def scores(y, p) -> dict[str, float]:
    """y: 0 negative, 1 positive. p: predicted probability of positive."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= 0.5).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "f1_negative": f1_score(y, pred, pos_label=0, zero_division=0),
        "f1_positive": f1_score(y, pred, pos_label=1, zero_division=0),
        "recall_negative": recall_score(y, pred, pos_label=0, zero_division=0),
        "recall_positive": recall_score(y, pred, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred) if both else np.nan,
        "auc": roc_auc_score(y, p) if both else np.nan,
    }


def bootstrap_ci(y, p, rounds=2000, seed=42) -> tuple[float, float]:
    """95% percentile interval for macro-F1, resampling reviews within each class.

    With class sizes fixed, a resample only changes how many reviews of each class
    are correct, and that count follows a binomial distribution.
    """
    y, correct = np.asarray(y), (np.asarray(p) >= 0.5) == np.asarray(y)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    rng = np.random.default_rng(seed)
    right0 = rng.binomial(n0, correct[y == 0].mean(), rounds)
    right1 = rng.binomial(n1, correct[y == 1].mean(), rounds)
    f1_negative = 2 * right0 / (n0 + right0 + n1 - right1)
    f1_positive = 2 * right1 / (n1 + right1 + n0 - right0)
    return tuple(np.percentile((f1_negative + f1_positive) / 2, [2.5, 97.5]))


def compare(y, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = {}
    for name, p in predictions.items():
        low, high = bootstrap_ci(y, p)
        rows[name] = scores(y, p) | {"ci_low": low, "ci_high": high}
    return pd.DataFrame(rows).T


def mcnemar(y, p_a, p_b) -> dict[str, float]:
    """Exact McNemar test on the reviews that only one of two models gets right."""
    y = np.asarray(y)
    a, b = (np.asarray(p_a) >= 0.5) == y, (np.asarray(p_b) >= 0.5) == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_a": only_a, "only_b": only_b,
            "p_value": binomtest(only_a, n).pvalue if n else 1.0}
