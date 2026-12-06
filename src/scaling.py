"""Total variation for larger decks, to see how Figure 1 approaches Theorem 1.1.

exact_tv.py uses exact fractions, which becomes slow for large n. Here the same
formulas, (2.1) and (2.3), are evaluated in log space with floating point:

    P(V_{n,m} = k) = P(V_n = k) * n! * q_{n,m}(k),

where P(V_n = k) comes from the valley recurrence (in probabilities) and the
sum in q_{n,m}(k) is done with logsumexp. tests/test_scaling.py checks this
against the exact computation for n = 52.

Run from the repository root:
    python src/scaling.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_tv import theorem_tv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def valley_pmf(n):
    """P(V_n = k) for k = 0..floor((n-1)/2), via the valley recurrence."""
    p = np.array([1.0])
    for size in range(2, n + 1):
        k = np.arange(len(p))
        new = np.zeros(len(p) + 1)
        new[: len(p)] += (2 * k + 2) * p
        new[1:] += (size - 2 * k - 2) * p
        new /= size
        if new[-1] == 0:
            new = new[:-1]
        p = new
    return p


def log_comb(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


class ShelfTV:
    """Precomputes the parts that do not depend on m, for one deck size n."""

    def __init__(self, n):
        self.n = n
        self.p = valley_pmf(n)
        u = len(self.p) - 1
        k = np.arange(u + 1)[:, None]
        r = np.arange(1, n + 1)[None, :]
        nk = n - 1 - 2 * k
        self.valid = (r >= k + 1) & (r <= n - k)
        j = np.where(self.valid, r - 1 - k, 0)
        self.log_binom = np.where(
            self.valid, log_comb(nk, j) - nk * np.log(2), -np.inf
        )
        self.r = r

    def tv(self, m):
        n = self.n
        log_c = np.where(self.valid, log_comb(m + n - self.r, n), -np.inf)
        log_q = logsumexp(log_c + self.log_binom, axis=1) - n * np.log(m)
        # P(V_{n,m} = k) = P(V_n = k) * n! * q_{n,m}(k), combined in log space
        # so that a huge ratio times a tiny probability does not overflow.
        with np.errstate(divide="ignore"):
            log_p = np.log(self.p)
        shuffled = np.exp(log_p + gammaln(n + 1) + log_q)
        return 0.5 * float(np.sum(np.abs(shuffled - self.p)))


def main(sizes=(52, 208, 832, 3328), c_grid=None):
    if c_grid is None:
        c_grid = np.geomspace(0.05, 3.0, 160)

    rows = []
    summary = []
    for n in sizes:
        model = ShelfTV(n)
        ms = sorted({max(1, int(round(c * n**1.25))) for c in c_grid})
        worst = 0.0
        for m in ms:
            exact = model.tv(m)
            theory = theorem_tv(n, m)
            rows.append((n, m, m / n**1.25, exact, theory))
            worst = max(worst, abs(exact - theory))
        summary.append((n, worst, worst * np.sqrt(n)))
        print(f"n = {n:5d}   max |exact - theorem| = {worst:.4f}   times sqrt(n) = {worst * np.sqrt(n):.3f}")

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "scaling_tv.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "m", "c", "exact_tv", "theorem_tv"])
        writer.writerows(rows)
    with open(results_dir / "scaling_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "max_abs_error", "max_abs_error_times_sqrt_n"])
        writer.writerows(summary)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scipy.stats import norm

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2]})
    styles = ["o", "s", "^", "D"]
    for n, marker in zip(sizes, styles):
        pts = [(c, e, t) for (nn, _, c, e, t) in rows if nn == n]
        cs_n = [c for c, _, _ in pts]
        ax.plot(cs_n, [e for _, e, _ in pts], marker, markersize=2.5,
                linestyle="none", label=f"n = {n}")
        ax2.plot(cs_n, [np.sqrt(n) * (e - t) for _, e, t in pts], marker,
                 markersize=2.5, linestyle="none", label=f"n = {n}")
    cs = np.geomspace(c_grid[0], c_grid[-1], 400)
    x = 1 / (12 * cs**2 * np.sqrt(10))
    ax.plot(cs, 1 - 2 * norm.cdf(-x), "-", color="black", linewidth=1,
            label="Theorem 1.1 limit")
    ax.set_xscale("log")
    ax.set_ylabel("Total variation")
    ax.grid(True, which="major", alpha=0.4)
    ax.legend(fontsize=8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel(r"$c = m / n^{5/4}$")
    ax2.set_ylabel(r"$\sqrt{n}\,$(exact $-$ theorem)")
    ax2.grid(True, which="major", alpha=0.4)
    fig.tight_layout()
    figures_dir = ROOT / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig.savefig(figures_dir / "scaling_tv.pdf")
    fig.savefig(figures_dir / "scaling_tv.png", dpi=200)


if __name__ == "__main__":
    main()
