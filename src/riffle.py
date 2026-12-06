"""Exact total variation after t Gilbert-Shannon-Reeds riffle shuffles (Bayer & Diaconis 1992).

A permutation with r rising sequences has probability C(2^t + n - r, n) / 2^(n t)
after t riffle shuffles, and the number of permutations of n cards with r rising
sequences is the Eulerian number A(n, r - 1). See Levin & Peres, Remark 8.14.

Run from the repository root:
    python src/riffle.py
"""

import csv
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def eulerian_numbers(n):
    """Return [A(n, 0), ..., A(n, n-1)]: permutations of n with j descents."""
    row = [1]
    for size in range(2, n + 1):
        new = [0] * size
        for j, c in enumerate(row):
            new[j] += (j + 1) * c
            new[j + 1] += (size - j - 1) * c
        row = new
    return row


def riffle_tv(n, t):
    """Exact d_TV after t GSR shuffles of n cards, as a Fraction."""
    a = 2**t
    nf = factorial(n)
    total = Fraction(0)
    for r, count in enumerate(eulerian_numbers(n), start=1):
        p = Fraction(comb(a + n - r, n), a**n) if a + n - r >= n else Fraction(0)
        total += count * abs(p - Fraction(1, nf))
    return total / 2


def main(n=52, t_max=12):
    rows = [(t, float(riffle_tv(n, t))) for t in range(1, t_max + 1)]
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"riffle_tv_n{n}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shuffles", "tv"])
        writer.writerows(rows)
    for t, tv in rows:
        print(f"t = {t:2d}   tv = {tv:.4f}")


if __name__ == "__main__":
    main()
