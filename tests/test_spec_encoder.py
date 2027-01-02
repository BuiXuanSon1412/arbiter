"""Rule encoder: "sum" (as trained so far) and "mean", which stays in range for wide rules."""

import pytest
import torch

from arbiter.logic.formula import And, Atom, KofN, Or
from arbiter.models.spec_encoder import SpecEncoder


def node_inputs(encoder, F, slack):
    seen = []
    hook = encoder.node.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
    encoder(F, slack)
    hook.remove()
    return seen[-1]  # what the outermost node receives


@pytest.fixture
def slack():
    return torch.full((3, 8), 0.5)


def test_sum_is_the_default_and_passes_the_raw_counts(slack):
    torch.manual_seed(0)
    encoder = SpecEncoder(8, 16)
    F = KofN(2, Atom(0), Atom(1), Atom(2))
    x = node_inputs(encoder, F, slack)
    children = sum(encoder(Atom(i), slack) for i in range(3))
    torch.testing.assert_close(x[:, :16], children)
    torch.testing.assert_close(x[0, 16:], torch.tensor([2 / 3, 2.0, 3.0]))


def test_mean_averages_the_parts_and_keeps_shape_numbers_within_one(slack):
    torch.manual_seed(0)
    encoder = SpecEncoder(8, 16, pool="mean")
    for F in (Or(*[Atom(i) for i in range(8)]), And(*[Atom(i) for i in range(6)])):
        x = node_inputs(encoder, F, slack)
        parts = torch.stack([encoder(a, slack) for a in F.args])
        torch.testing.assert_close(x[:, :16], parts.mean(0))
        n = len(F.args)
        torch.testing.assert_close(x[0, 16:], torch.tensor([F.k / n, 1 / F.k, 1 / n]))


def test_both_have_the_same_weights_so_only_the_arithmetic_differs():
    shapes = [
        {k: v.shape for k, v in SpecEncoder(8, 16, pool=p).state_dict().items()}
        for p in ("sum", "mean")
    ]
    assert shapes[0] == shapes[1]


def test_mean_still_tells_and_from_or(slack):
    torch.manual_seed(0)
    encoder = SpecEncoder(8, 16, pool="mean")
    assert not torch.allclose(
        encoder(And(Atom(0), Atom(1)), slack), encoder(Or(Atom(0), Atom(1)), slack)
    )


def test_unknown_pooling_is_refused():
    with pytest.raises(ValueError):
        SpecEncoder(8, 16, pool="max")


def test_normalized_summaries_have_one_size_however_wide_the_rule(slack):
    torch.manual_seed(0)
    encoder = SpecEncoder(8, 16, pool="mean", norm=True)
    for F in (Atom(0), And(Atom(0), Atom(1)), Or(*[Atom(i) for i in range(8)])):
        out = encoder(F, slack).detach()
        torch.testing.assert_close(out.norm(dim=1), torch.full((3,), 4.0), atol=1e-2, rtol=0)


def test_normalization_is_off_by_default_and_adds_no_weights_then():
    assert not any("norm" in name for name in SpecEncoder(8, 16).state_dict())
