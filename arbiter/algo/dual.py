"""Multipliers and the training-time handling of the interval LP."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np

from arbiter.logic.formula import Formula
from arbiter.risk.features import Subset
from arbiter.risk.interval_lp import IntervalResult, interval

log = logging.getLogger(__name__)


def softplus_multiplier_step(
    theta: float, *, risk: float, delta: float, rate: float
) -> tuple[float, float]:
    """One ascent step on theta toward risk <= delta; returns (theta, lambda)."""
    theta += rate * (risk - delta)
    return theta, float(np.logaddexp(0.0, theta))


def feasible_interval(
    F: Formula,
    basis: list[Subset],
    m_hat: Mapping[Subset, float],
    d: int,
    *,
    floor: float = 1e-4,
) -> tuple[IntervalResult, float]:
    """Interval at eta = 0, doubling eta from `floor` while the moments are inconsistent.

    Training only. Certification must refuse instead.
    """
    eta = 0.0
    result = interval(F, basis, m_hat, eta, d)
    while result.status == "infeasible":
        eta = max(2 * eta, floor)
        log.warning("interval LP infeasible; retrying with eta=%g", eta)
        result = interval(F, basis, m_hat, eta, d)
    return result, eta
