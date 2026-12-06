"""Exact total variation distance for one m-shelf shuffle (Figure 1 of Chen & Ottolini).

Since the number of valleys is a sufficient statistic (Diaconis, Fulman &
Holmes 2013), the total variation distance between the m-shelf shuffle
measure and the uniform measure reduces to a sum over valley counts,
equation (2.1) of Chen & Ottolini:

    d_TV = 1/2 * sum_k |P(V_{n,m} = k) - P(V_n = k)|,

with P(V_{n,m} = k) = n! * q_{n,m}(k) * P(V_n = k), and q_{n,m}(k) given by
equation (2.3). Everything is computed with exact rational arithmetic.

Run from the repository root:
    python src/exact_tv.py
"""

import csv
import math
import sys
from fractions import Fraction
from math import comb, erf, factorial, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from valleys import valley_counts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def q(n, m, k):
    """Probability that an m-shelf shuffle of n cards gives one particular
    permutation with k valleys (equation (2.3))."""
    total = Fraction(0)
    nk = n - 1 - 2 * k
    for r in range(k + 1, n - k + 1):
        total += Fraction(comb(m + n - r, n), m**n) * Fraction(
            comb(nk, r - 1 - k), 2**nk
        )
    return total


def exact_tv(n, m, counts=None):
    """Exact d_TV(nu_{n,m}, nu_n) as a Fraction."""
    if counts is None:
        counts = valley_counts(n)
    nf = factorial(n)
    return sum(
        abs(c * q(n, m, k) - Fraction(c, nf)) for k, c in counts.items()
    ) / 2


def normal_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def theorem_tv(n, m):
    """Leading-order prediction from Theorem 1.1 with m = c * n^(5/4).

    The theorem is printed as 1 - 2*Phi(1 / (12 c^2 sqrt(10))), which is
    negative. The proof (end of Section 3) gives 1 - 2*Phi(-x) with
    x = 1 / (12 c^2 sqrt(10)), and that is what is used here.
    """
    c = m / n**1.25
    x = 1 / (12 * c * c * sqrt(10))
    return 1 - 2 * normal_cdf(-x)


def main(n=52, m_max=300):
    counts = valley_counts(n)
    rows = []
    for m in range(1, m_max + 1):
        rows.append((m, float(exact_tv(n, m, counts)), theorem_tv(n, m)))

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"figure1_n{n}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["m", "exact_tv", "theorem_tv"])
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(ms, [r[1] for r in rows], ".", markersize=3, color="black", label="Exact")
    ax.plot(ms, [r[2] for r in rows], "-", color="gray", label="Theorem 1.1")
    ax.set_xscale("log")
    ax.set_xlabel("m (number of shelves)")
    ax.set_ylabel("Total variation")
    ax.grid(True, which="major", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    figures_dir = ROOT / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / f"figure1_n{n}.pdf")
    fig.savefig(figures_dir / f"figure1_n{n}.png", dpi=200)

    for m in (10, 15, 20, 30, 50, 100, 300):
        if m <= m_max:
            _, e, t = rows[m - 1]
            print(f"m = {m:3d}   exact = {e:.4f}   theorem = {t:.4f}")


if __name__ == "__main__":
    main()
