"""Optional critic loss on the decoded risk of the rule in the batch (M3 critic fix 1)."""

from pathlib import Path

import pytest
import torch

from arbiter.algo.neural import NeuralConfig, rule_loss
from arbiter.eval import runs

ROOT = Path(__file__).parents[1]


def test_rule_loss_is_the_squared_error_of_the_decoded_risk():
    alpha = torch.tensor([[1.0, 1.0, -1.0]])  # P(a or b) = m_a + m_b - m_ab
    predicted = torch.tensor([[[0.5, 0.4, 0.2]], [[0.3, 0.3, 0.1]]])  # two heads
    target = torch.tensor([[0.4, 0.4, 0.2]])  # decoded: 0.6
    assert rule_loss(predicted, target, alpha).item() == pytest.approx((0.1**2 + 0.1**2) / 2)


def _model(**config):
    settings = ["env=parity", "method=arbiter_anchored", "config.hidden=16"]
    cfg = runs.load_config(ROOT / "configs", settings)
    cfg["config"] |= {"batch_size": 32} | config
    return runs.build_model(cfg, ROOT / "splits")


def test_the_rule_loss_is_off_by_default():
    assert NeuralConfig().rule_loss == 0.0
    model = _model()
    model.train(2)
    assert "rule_loss" not in model.stats


def test_the_rule_loss_changes_the_critic_and_is_recorded():
    plain, extra = _model(), _model(rule_loss=1.0)
    plain.train(1)
    extra.train(1)
    assert extra.stats["rule_loss"] > 0
    # Same data and starting weights, so only the added loss can separate the critics.
    pairs = zip(plain.moments.parameters(), extra.moments.parameters(), strict=True)
    assert any(not torch.equal(a, b) for a, b in pairs)
