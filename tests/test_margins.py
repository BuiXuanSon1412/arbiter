"""Interchangeable confidence margins for certification (M3 diagnosis, task A)."""

from math import log, sqrt

import numpy as np
import pytest
from scipy.stats import binom

from arbiter.risk import margins
from arbiter.risk.certificate import hoeffding_radius


def test_hoeffding_matches_the_radius_used_by_the_certificate():
    m, gamma, zeta, n = 32, 375, 0.05, 10_000
    lo, hi = margins.hoeffding(np.array([5000]), n, zeta / (m * gamma))
    eta = hoeffding_radius(d=5, order=3, grid_size=3, n_policies=m, zeta=zeta, n_episodes=n)
    assert hi[0] - 0.5 == pytest.approx(eta) and 0.5 - lo[0] == pytest.approx(eta)


@pytest.mark.parametrize("name", list(margins.BOUNDS))
def test_every_bound_contains_the_estimate_and_stays_in_the_unit_interval(name):
    n = 200
    k = np.arange(n + 1)
    lo, hi = margins.BOUNDS[name](k, n, 0.01)
    assert np.all((0 <= lo) & (lo <= k / n + 1e-12) & (k / n - 1e-12 <= hi) & (hi <= 1))


def test_clopper_pearson_at_zero_successes_has_its_closed_form():
    lo, hi = margins.clopper_pearson(np.array([0]), 100, 0.05)
    assert lo[0] == 0.0 and hi[0] == pytest.approx(1 - 0.025 ** (1 / 100))


def test_empirical_bernstein_is_maurer_and_pontil():
    n, k, delta = 1000, 100, 0.01
    variance = k * (n - k) / (n * (n - 1))
    L = log(4 / delta)
    radius = sqrt(2 * variance * L / n) + 7 * L / (3 * (n - 1))
    _, hi = margins.empirical_bernstein(np.array([k]), n, delta)
    assert hi[0] == pytest.approx(k / n + radius)


@pytest.mark.parametrize("name", list(margins.BOUNDS))
@pytest.mark.parametrize("p", [0.002, 0.05, 0.5])
def test_exact_coverage_is_at_least_one_minus_delta(name, p):
    n, delta = 500, 0.05
    k = np.arange(n + 1)
    lo, hi = margins.BOUNDS[name](k, n, delta)
    covered = (lo <= p) & (p <= hi)
    assert binom.pmf(k[covered], n, p).sum() >= 1 - delta


def test_bootstrap_for_one_event_recovers_the_normal_quantile():
    # One threshold, two outcome atoms: 2000 episodes without and 500 with the event.
    counts = np.array([2000, 500])
    patterns = np.array([[0, 1]])
    tables = np.array([[0, 1]])
    plain, studentized = margins.bootstrap_maxima(
        counts, patterns, tables, reps=20_000, rng=np.random.default_rng(0)
    )
    p, n = 0.2, 2500
    assert np.quantile(plain, 0.95) == pytest.approx(1.96 * sqrt(p * (1 - p) / n), rel=0.03)
    assert np.quantile(studentized, 0.95) == pytest.approx(1.96, rel=0.03)


def test_bootstrap_maximum_grows_with_the_class():
    counts = np.array([400, 300, 200, 100])
    patterns = np.array([[0, 1, 2, 3]])
    one = np.array([[0, 1, 0, 1]])
    more = np.array([[0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1]])
    a = margins.bootstrap_maxima(counts, patterns, one, reps=500, rng=np.random.default_rng(1))
    b = margins.bootstrap_maxima(counts, patterns, more, reps=500, rng=np.random.default_rng(1))
    assert np.all(b[0] >= a[0] - 1e-12) and np.all(b[1] >= a[1] - 1e-12)
