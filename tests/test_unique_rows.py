"""The fast row merge used by exact evaluation must equal np.unique(axis=0) exactly."""

import numpy as np
import pytest

from arbiter.eval.rollout import unique_rows


@pytest.mark.parametrize(("n", "columns", "levels"), [(1, 3, 2), (5000, 6, 4), (3000, 11, 40)])
def test_unique_rows_matches_numpy(n, columns, levels):
    rng = np.random.default_rng(n)
    values = np.round(rng.normal(size=levels), 9)
    x = values[rng.integers(levels, size=(n, columns))]
    expected, expected_inverse = np.unique(x, axis=0, return_inverse=True)
    merged, inverse = unique_rows(x)
    np.testing.assert_array_equal(merged, expected)
    np.testing.assert_array_equal(inverse, expected_inverse.ravel())
