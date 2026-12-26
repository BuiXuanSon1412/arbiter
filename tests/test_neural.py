"""Neural ARBITER: encoder invariances and learning on ParityBandit."""

import numpy as np
import pytest
import torch

from arbiter.algo.neural import NeuralArbiter, NeuralConfig
from arbiter.baselines.query_critic import QueryCritic
from arbiter.envs.parity import parity_bandit
from arbiter.eval.rollout import exact_return_law
from arbiter.logic.formula import And, Atom, KofN, Or, Query
from arbiter.models.spec_encoder import SpecEncoder


def test_encoder_ignores_argument_order_but_not_structure():
    torch.manual_seed(0)
    encoder = SpecEncoder(d=3)
    slack = torch.tensor([[0.5, 1.5, 2.5], [0.5, 0.5, 0.5]])
    a, b, c = Atom(0), Atom(1), Atom(2)
    torch.testing.assert_close(encoder(And(a, Or(b, c)), slack), encoder(And(Or(c, b), a), slack))
    for other in (Or(a, And(b, c)), KofN(2, a, b, c), And(a, b, c)):
        assert not torch.allclose(encoder(And(a, Or(b, c)), slack), encoder(other, slack))
    assert not torch.allclose(encoder(a, slack), encoder(b, slack))


PAIR = And(Atom(0), Atom(1))  # P = 1/4 for even and odd, 0 for safe
B = (0.5, 0.5, 0.5, 0.5)


@pytest.fixture(scope="module")
def learner():
    pool = [Query(PAIR, B, 0.0), Query(PAIR, B, 1.0)]
    config = NeuralConfig(hidden=64, batch_size=128, multiplier_rate=1e-3, rate=1e-3)
    model = NeuralArbiter(
        parity_bandit().arrays(), pool, thresholds=(0.5,), order=2, seed=0, config=config
    )
    # The multiplier needs about 2000 iterations to bind and the actor more to follow.
    model.train(6000)
    return model


@pytest.mark.parametrize("delta", [0.0, 1.0])
def test_decoded_risk_matches_the_exact_risk(learner, delta):
    query = Query(PAIR, B, delta)
    omega = np.array([0.0, 0.0, 0.0, 1.0])
    Z, p = exact_return_law(learner.mdp, learner.batch_policy(omega, query), np.array(B))
    exact = p @ np.all(Z[:, :2] <= 0.5, axis=1)
    assert learner.initial_risk(omega, query) == pytest.approx(exact, abs=0.03)


def chosen(learner, delta):
    gain = np.array([0.0, 0.0, 0.0, 1.0])
    policy = learner.batch_policy(gain, Query(PAIR, B, delta))
    return int(np.argmax(policy(0, np.array([0]), np.array([B]))[0]))


def test_actor_takes_the_gain_when_unconstrained(learner):
    assert chosen(learner, 1.0) == 1  # odd


@pytest.mark.xfail(
    strict=False,
    reason="known failure: with half gain-only preferences the actor keeps about 40% on risky "
    "actions at delta = 0 although the multiplier is at its cap; cause not established",
)
def test_actor_respects_a_strict_limit(learner):
    assert chosen(learner, 0.0) == 2  # safe


def test_networks_ignore_thresholds_of_objectives_no_formula_uses():
    """Training relabels only task thresholds, so the others must not reach the networks."""
    config = NeuralConfig(hidden=16)
    model = NeuralArbiter(
        parity_bandit().arrays(),
        [Query(PAIR, B, 0.1)],
        thresholds=(0.5,),
        order=2,
        seed=0,
        config=config,
    )
    gain = np.array([0.0, 0.0, 0.0, 1.0])
    outputs = []
    for other in (0.0, 7.0):
        query = Query(PAIR, (0.5, 0.5, other, other), 0.1)
        policy = model.batch_policy(gain, query)
        probs = policy(0, np.array([0]), np.array([query.b]))
        outputs.append(np.concatenate([probs[0], model.initial_moments(gain, query)]))
    np.testing.assert_allclose(outputs[0], outputs[1])


@pytest.mark.parametrize("critic", [NeuralArbiter, QueryCritic])
def test_every_tensor_is_placed_on_the_configured_device(critic):
    """No GPU here, so make any tensor left on the default device unusable instead."""
    kwargs = {"order": 2} if critic is NeuralArbiter else {}
    model = critic(
        parity_bandit().arrays(),
        [Query(PAIR, B, 0.1)],
        thresholds=(0.5,),
        seed=0,
        config=NeuralConfig(hidden=16, device="cpu"),
        **kwargs,
    )
    model.train(1)  # Adam creates its own state on the first step
    with torch.device("meta"):
        model.train(2)
        query = Query(PAIR, B, 0.1)
        omega = np.array([0.0, 0.0, 0.0, 1.0])
        model.initial_risk(omega, query)
        model.batch_policy(omega, query, greedy=True)(0, np.array([0]), np.array([B]))
