"""Other ways of writing the same rule.

Training rules join two parts at a time, so a network that reads the tree never sees a wide
node. An OR keeps its meaning when a part is repeated, or when "part AND other part" is added
(absorption); an AND likewise with "part OR other part". This shows wide nodes to the network
without training on any new rule.
"""

from __future__ import annotations

import numpy as np

from arbiter.logic.formula import And, Atom, Formula, KofN, Or


def widen(F: Formula, rng: np.random.Generator, most: int) -> Formula:
    """An equivalent formula with 0 to `most` redundant parts added to every AND and OR."""
    if isinstance(F, Atom):
        return F
    args = [widen(a, rng, most) for a in F.args]
    n, disjunction = len(args), F.k == 1
    if n < 2 or not (disjunction or F.k == n):
        return KofN(F.k, *args)
    absorbed = And if disjunction else Or
    added = []
    for _ in range(int(rng.integers(most + 1))):
        i, j = rng.choice(n, 2, replace=False)
        added.append(absorbed(F.args[i], F.args[j]) if rng.random() < 0.5 else F.args[i])
    return (Or if disjunction else And)(*args, *added)
