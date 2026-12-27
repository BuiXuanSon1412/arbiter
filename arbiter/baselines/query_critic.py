"""Baseline 5: a critic that predicts P(F | x, a) from the formula embedding.

Everything else (networks, actor, multiplier, sampling) is that of neural ARBITER. The
closure property holds, but nothing is guaranteed for a formula unseen in training.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from arbiter.algo.neural import NeuralArbiter, NeuralConfig
from arbiter.envs.finite_mdp import MDPArrays
from arbiter.envs.wrappers import failed
from arbiter.logic.formula import Formula, Query


class QueryCritic(NeuralArbiter):
    def __init__(
        self,
        mdp: MDPArrays,
        queries: Sequence[Query],
        *,
        thresholds: Sequence[float],
        seed: int,
        config: NeuralConfig | None = None,
    ) -> None:
        super().__init__(mdp, queries, thresholds=thresholds, order=0, seed=seed, config=config)

    def _n_outputs(self) -> int:
        return 1

    def _terminal(self, F: Formula, slack: np.ndarray) -> np.ndarray:
        return F.evaluate(failed(slack).astype(int))[:, None]

    def _decodes(self, F: Formula) -> bool:
        return True  # the single output is P(F) itself

    def _coefficients(self, F: Formula) -> torch.Tensor:
        return torch.ones(1, 1, device=self.config.device)
