import random
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from exact_tv import q  # noqa: E402
from shelf_machine import exact_distribution, random_shelf_shuffle  # noqa: E402
from valleys import count_valleys  # noqa: E402


@pytest.mark.parametrize("n,m", [(3, 2), (4, 2), (4, 3), (5, 2), (6, 2)])
def test_machine_matches_formula_2_3(n, m):
    """Every permutation's probability under the machine equals q_{n,m}(k),
    where k is its number of valleys."""
    dist = exact_distribution(n, m)
    for perm in permutations(range(n)):
        assert dist.get(perm, 0) == q(n, m, count_valleys(perm))


def test_random_shuffle_is_a_permutation():
    rng = random.Random(0)
    deck = tuple(range(20))
    out = random_shelf_shuffle(deck, 5, rng)
    assert sorted(out) == list(deck)


def test_monte_carlo_close_to_exact():
    n, m, trials = 4, 2, 200_000
    rng = random.Random(1)
    deck = tuple(range(n))
    counts = Counter(random_shelf_shuffle(deck, m, rng) for _ in range(trials))
    exact = exact_distribution(n, m)
    for perm, p in exact.items():
        assert abs(counts[perm] / trials - float(p)) < 0.01
