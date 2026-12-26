"""Training preferences: half gain-only, half Dirichlet(1) (a departure from README 5.1)."""

import numpy as np

from arbiter.algo.preferences import draw_preferences


def test_half_are_gain_only_and_the_rest_cover_the_simplex():
    gain = np.array([0.0, 0.0, 0.0, 1.0])
    omega = draw_preferences(np.random.default_rng(0), 20_000, gain, 0.5)
    np.testing.assert_allclose(omega.sum(axis=1), 1.0)
    pure = np.all(omega == gain, axis=1)
    assert abs(pure.mean() - 0.5) < 0.015
    np.testing.assert_allclose(omega[~pure].mean(axis=0), 0.25, atol=0.01)


def test_zero_fraction_is_plain_dirichlet():
    omega = draw_preferences(np.random.default_rng(0), 100, np.array([0.0, 1.0]), 0.0)
    expected = np.random.default_rng(0).dirichlet(np.ones(2), size=100)
    np.testing.assert_allclose(omega, expected)
