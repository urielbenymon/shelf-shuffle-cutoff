import sys
from math import factorial
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from exact_tv import exact_tv  # noqa: E402
from riffle import eulerian_numbers, riffle_tv  # noqa: E402
from scaling import ShelfTV, valley_pmf  # noqa: E402
from valleys import valley_counts  # noqa: E402


def test_float_valley_pmf_matches_exact_counts():
    n = 40
    counts = valley_counts(n)
    p = valley_pmf(n)
    for k, c in counts.items():
        assert p[k] == pytest.approx(c / factorial(n), rel=1e-10)


@pytest.mark.parametrize("m", [5, 15, 20, 30, 100, 300])
def test_log_space_tv_matches_exact(m):
    assert ShelfTV(52).tv(m) == pytest.approx(float(exact_tv(52, m)), abs=1e-9)


# Table 1 of Diaconis, Fulman & Holmes (2013): total variation after one
# m-shelf shuffle of 52 cards, to three decimals.
DFH_TABLE_1 = {10: 1.0, 15: 0.943, 20: 0.720, 25: 0.544, 30: 0.391, 35: 0.299,
               50: 0.159, 100: 0.041, 150: 0.018, 200: 0.010, 250: 0.007, 300: 0.005}


@pytest.mark.parametrize("m,expected", sorted(DFH_TABLE_1.items()))
def test_matches_diaconis_fulman_holmes_table_1(m, expected):
    assert round(float(exact_tv(52, m)), 3) == expected


def test_eulerian_numbers_small():
    assert eulerian_numbers(4) == [1, 11, 11, 1]
    assert sum(eulerian_numbers(10)) == factorial(10)


# Table 1 of Bayer & Diaconis (1992): total variation after t riffle shuffles of 52 cards.
BD_TABLE_1 = {1: 1.000, 2: 1.000, 3: 1.000, 4: 1.000, 5: 0.924, 6: 0.614,
              7: 0.334, 8: 0.167, 9: 0.085, 10: 0.043}


@pytest.mark.parametrize("t,expected", sorted(BD_TABLE_1.items()))
def test_matches_bayer_diaconis_table_1(t, expected):
    assert round(float(riffle_tv(52, t)), 3) == expected
