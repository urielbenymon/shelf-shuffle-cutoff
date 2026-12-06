import sys
from fractions import Fraction
from math import factorial
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from exact_tv import exact_tv, q, theorem_tv  # noqa: E402
from valleys import valley_counts, valley_counts_brute_force  # noqa: E402


@pytest.mark.parametrize("n", range(1, 10))
def test_valley_recurrence_matches_brute_force(n):
    assert valley_counts(n) == valley_counts_brute_force(n)


@pytest.mark.parametrize("n", [1, 5, 10, 52])
def test_valley_counts_sum_to_n_factorial(n):
    assert sum(valley_counts(n).values()) == factorial(n)


@pytest.mark.parametrize("n", [3, 5, 8, 12])
@pytest.mark.parametrize("m", [1, 2, 5, 20])
def test_shelf_measure_is_a_probability_distribution(n, m):
    counts = valley_counts(n)
    assert sum(c * q(n, m, k) for k, c in counts.items()) == 1


@pytest.mark.parametrize("n", [5, 8, 52])
def test_tv_is_in_unit_interval(n):
    for m in (1, 3, 10, 100):
        tv = exact_tv(n, m)
        assert Fraction(0) <= tv <= Fraction(1)


def test_tv_decreases_in_m():
    n = 52
    counts = valley_counts(n)
    values = [exact_tv(n, m, counts) for m in range(10, 60)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_theorem_curve_is_a_valid_distance():
    for m in (1, 10, 20, 50, 300):
        assert 0 <= theorem_tv(52, m) <= 1
