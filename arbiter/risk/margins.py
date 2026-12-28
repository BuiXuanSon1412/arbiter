"""Interchangeable two-sided margins for the frequency of an event over N episodes.

Each function takes success counts `k` out of `n` and a failure probability `delta` for one
event, and returns `(lower, upper)`. The union bound is the caller's: delta = zeta / events.
The bootstrap calibration is asymptotic, so what uses it is `*_calibrated`, not certified.
"""

from __future__ import annotations

from math import log, sqrt

import numpy as np
from scipy.stats import beta

Interval = tuple[np.ndarray, np.ndarray]


def _clip(lower: np.ndarray, upper: np.ndarray) -> Interval:
    return np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)


def hoeffding(k: np.ndarray, n: int, delta: float) -> Interval:
    p = np.asarray(k) / n
    radius = sqrt(log(2 / delta) / (2 * n))
    return _clip(p - radius, p + radius)


def clopper_pearson(k: np.ndarray, n: int, delta: float) -> Interval:
    k = np.asarray(k)
    lower = np.where(k > 0, beta.ppf(delta / 2, np.maximum(k, 1), n - k + 1), 0.0)
    upper = np.where(k < n, beta.isf(delta / 2, k + 1, np.maximum(n - k, 1)), 1.0)
    return _clip(lower, upper)


def empirical_bernstein(k: np.ndarray, n: int, delta: float) -> Interval:
    """Maurer and Pontil (2009), theorem 4, applied to both sides."""
    p = np.asarray(k) / n
    variance = p * (1 - p) * n / (n - 1)
    L = log(4 / delta)
    radius = np.sqrt(2 * variance * L / n) + 7 * L / (3 * (n - 1))
    return _clip(p - radius, p + radius)


BOUNDS = {
    "hoeffding": hoeffding,
    "clopper_pearson": clopper_pearson,
    "empirical_bernstein": empirical_bernstein,
}


def smoothed_sd(k: np.ndarray, n: int) -> np.ndarray:
    """Standard error with one success and one failure added, so it is never zero."""
    p = (np.asarray(k) + 1) / (n + 2)
    return np.sqrt(p * (1 - p) / n)


def bootstrap_maxima(
    counts: np.ndarray,
    patterns: np.ndarray,
    tables: np.ndarray,
    *,
    reps: int,
    rng: np.random.Generator,
    chunk: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian multiplier bootstrap of the largest estimation error over a class.

    The episodes of one policy are given as distinct outcomes: `counts` (A,) and
    `patterns` (T, A), the failure pattern of outcome a at threshold vector t. `tables`
    (F, patterns) holds the rules. Returns, per replicate, the maximum over all (F, t) of
    the absolute error and of the error divided by `smoothed_sd`.
    """
    n = int(counts.sum())
    T, width = len(patterns), tables.shape[1]
    index = (patterns + width * np.arange(T)[:, None]).ravel()  # (pattern, t) cells

    def by_pattern(values: np.ndarray) -> np.ndarray:
        tiled = np.broadcast_to(values, patterns.shape).ravel()
        return np.bincount(index, weights=tiled, minlength=width * T).reshape(T, width).T

    tables = np.asarray(tables, dtype=np.float64)
    hits = tables @ by_pattern(counts.astype(float))  # (F, T)
    p, sd = hits / n, smoothed_sd(hits, n)
    plain, studentized = np.empty(reps), np.empty(reps)
    for start in range(0, reps, chunk):
        size = min(chunk, reps - start)
        # Summing independent N(0, 1) multipliers over the episodes of one outcome.
        g = rng.standard_normal((size, len(counts))) * np.sqrt(counts)
        sums = np.stack([by_pattern(row) for row in g])  # (size, patterns, T)
        totals = g.sum(axis=1)
        error = np.abs(np.matmul(tables, sums) - p[None] * totals[:, None, None]) / n
        plain[start : start + size] = error.max(axis=(1, 2))
        studentized[start : start + size] = (error / sd[None]).max(axis=(1, 2))
    return plain, studentized
