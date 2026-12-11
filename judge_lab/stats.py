"""Reliability statistics: agreement, kappa, flip rates, bootstrap CIs."""
import numpy as np


def agreement_rate(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(a == b))


def cohens_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    labels = np.union1d(a, b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def fleiss_kappa(ratings):
    """ratings: (n_items, n_raters) categorical array."""
    ratings = np.asarray(ratings)
    n, r = ratings.shape
    labels = np.unique(ratings)
    counts = np.stack([(ratings == l).sum(axis=1) for l in labels], axis=1)
    p_j = counts.sum(axis=0) / (n * r)
    P_i = ((counts ** 2).sum(axis=1) - r) / (r * (r - 1))
    pe = float((p_j ** 2).sum())
    return float((P_i.mean() - pe) / (1 - pe)) if pe < 1 else 1.0


def flip_rate(repeats):
    """repeats: (n_items, n_repeats) binary pass/fail. Fraction of judgments
    disagreeing with the item's modal verdict — i.e. how often re-running the
    same judge at temperature 0 flips the outcome."""
    repeats = np.asarray(repeats, dtype=bool)
    modal = repeats.mean(axis=1) >= 0.5
    return float(np.mean(repeats != modal[:, None]))


def bootstrap_ci(values_fn, n_items, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap over items. values_fn(idx) -> statistic."""
    rng = np.random.default_rng(seed)
    stats = [values_fn(rng.integers(0, n_items, n_items)) for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
