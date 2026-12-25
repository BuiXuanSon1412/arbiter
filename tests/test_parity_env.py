"""ParityBandit-v0 and its exact constrained optimum (README sections 6 and 8.3)."""

import gymnasium as gym
import pytest

from arbiter.envs.finite_mdp import occupancy_lp
from arbiter.envs.parity import ACTIONS, parity_bandit
from arbiter.logic.formula import And, Atom, Query

QUERY = And(Atom(0), Atom(1), Atom(2))
GAIN = (0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(("delta", "value"), [(0.05, 0.6), (0.10, 0.7), (0.25, 1.0)])
def test_occupancy_lp_gives_the_true_optimum(delta, value):
    query = Query(QUERY, (0.5,) * 4, delta)
    assert occupancy_lp(parity_bandit(), [query], GAIN) == pytest.approx(value, abs=1e-9)


def test_registered_gymnasium_environment():
    env = gym.make("arbiter.envs:ParityBandit-v0")
    env.reset(seed=0)
    seen = set()
    for _ in range(200):
        env.reset()
        _, reward, terminated, truncated, _ = env.step(ACTIONS.index("odd"))
        assert terminated and not truncated and reward[3] == 1.0
        seen.add(tuple((1 - reward[:3]).astype(int)))
    assert seen == {(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)}
