"""Baselines 2 (joint return critic, MMD) and 3 (marginal IQN), README section 7.2."""

from pathlib import Path

import numpy as np
import pytest
import torch

from arbiter.algo.neural import NeuralConfig
from arbiter.baselines.joint_mmd import JointMMD, mmd
from arbiter.baselines.marginal_iqn import MarginalIQN, quantile_loss
from arbiter.envs.parity import parity_bandit
from arbiter.eval.rollout import exact_return_law
from arbiter.eval.runs import build_model, load_config
from arbiter.logic.formula import And, Atom, KofN, Or, Query

A, B_, C = Atom(0), Atom(1), Atom(2)
PAIR, TRIPLE = And(A, B_), And(A, B_, C)
B = (0.5, 0.5, 0.5, 0.5)
ROOT = Path(__file__).parents[1]


def make(kind, queries, **kwargs):
    config = NeuralConfig(hidden=64, batch_size=128, rate=1e-3)
    mdp = parity_bandit().arrays()
    return kind(mdp, queries, thresholds=(0.5,), seed=0, config=config, **kwargs)


def test_mmd_is_zero_for_equal_sets_and_grows_with_distance():
    x = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    assert mmd(x, x.flip(1)).item() == pytest.approx(0.0, abs=1e-6)
    near, far = mmd(x, x + 0.1).item(), mmd(x, x + 1.0).item()
    assert 0 < near < far
    # Same marginals, other coupling: the joint kernel must see the difference.
    coupled = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
    assert mmd(x, coupled).item() > 0.01


def test_leaving_out_the_constant_term_does_not_change_the_gradient():
    torch.manual_seed(0)
    x, y = torch.randn(3, 8, 2, requires_grad=True), torch.randn(3, 16, 2)
    (full,) = torch.autograd.grad(mmd(x, y), x)
    (short,) = torch.autograd.grad(mmd(x, y, constant=False), x)
    torch.testing.assert_close(short, full)


def test_joint_critic_counts_outcomes_with_ties_failing():
    model = make(JointMMD, [Query(TRIPLE, B, 0.1)])
    # Outcomes (z0, z1, z2) against slacks of 0.5: a task fails when z <= 0.5.
    particles = torch.tensor([[0.0, 0.0, 1.0], [0.5, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    slack = np.array([[0.5, 0.5, 0.5, 0.0]])
    outputs = model._patterns(particles[None, None], slack, np.zeros(1))
    assert model._risk(PAIR, outputs).item() == pytest.approx(0.25)  # only the first outcome
    assert model._risk(Or(A, B_), outputs).item() == pytest.approx(0.75)
    assert model._risk(TRIPLE, outputs).item() == pytest.approx(0.0)


def test_marginals_are_combined_by_independence_or_by_the_frechet_upper_bound():
    pool = [Query(TRIPLE, B, 0.1)]
    independent = make(MarginalIQN, pool, bounds="independent")
    frechet = make(MarginalIQN, pool, bounds="frechet")
    p = torch.tensor([[0.3, 0.4, 0.5]])
    majority = KofN(2, A, B_, C)
    expected = {
        PAIR: (0.12, 0.3),
        Or(A, B_): (0.58, 0.7),
        majority: (0.3 * 0.4 + 0.3 * 0.5 + 0.4 * 0.5 - 2 * 0.06, 0.6),
    }
    for F, (product, upper) in expected.items():
        assert independent._risk(F, p).item() == pytest.approx(product, abs=1e-6)
        assert frechet._risk(F, p).item() == pytest.approx(upper, abs=1e-6)


def test_quantile_loss_is_smallest_at_the_quantiles_of_the_target():
    taus = torch.tensor([[0.25, 0.75]])
    target = torch.tensor([[[0.0], [1.0], [2.0], [3.0]]]).transpose(1, 2)  # (1, 1, 4)
    right = quantile_loss(torch.tensor([[[0.5, 2.5]]]), target, taus)
    for wrong in ([[[1.5, 1.5]]], [[[2.5, 0.5]]], [[[-2.0, 6.0]]]):
        assert right < quantile_loss(torch.tensor(wrong), target, taus)


@pytest.mark.parametrize(
    "kind, kwargs",
    [(JointMMD, {}), (MarginalIQN, {"bounds": "independent"})],
    ids=["joint", "marginal"],
)
def test_critic_learns_the_risk_of_a_single_event(kind, kwargs):
    model = make(kind, [Query(A, B, 0.0), Query(A, B, 1.0), Query(PAIR, B, 1.0)], **kwargs)
    model.train(1500)
    omega = np.array([0.0, 0.0, 0.0, 1.0])
    for delta in (0.0, 1.0):
        query = Query(A, B, delta)
        Z, p = exact_return_law(model.mdp, model.batch_policy(omega, query), np.array(B))
        exact = p @ (Z[:, 0] <= 0.5)
        assert model.initial_risk(omega, query) == pytest.approx(exact, abs=0.08)


@pytest.mark.parametrize("method", ["joint_mmd", "marginal_independent", "marginal_frechet"])
def test_methods_build_from_their_configs_and_accept_unseen_rules(method):
    cfg = load_config(
        ROOT / "configs", ["env=corr_mdp", f"method={method}", "seed=0", "config.hidden=16"]
    )
    model = build_model(cfg, ROOT / "splits")
    model.train(2)
    query = Query(KofN(3, *map(Atom, range(5))), (1.5,) * model.d, 0.1)
    assert 0 <= model.initial_risk(model.gain, query) <= 1
