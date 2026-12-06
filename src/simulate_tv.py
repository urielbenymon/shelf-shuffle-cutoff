"""Monte Carlo estimate of the total variation for a full 52-card deck.

Because the number of valleys is a sufficient statistic, the total variation
over all n! orderings equals the total variation between the distributions of
the valley count (equation (2.1) of Chen & Ottolini). So we can run the machine
many times, record the valley count of each shuffled deck, and compare the
empirical histogram with the uniform valley distribution P(V_n = k).

Run from the repository root:
    python src/simulate_tv.py
"""

import csv
import sys
from fractions import Fraction
from math import factorial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_tv import exact_tv  # noqa: E402
from valleys import valley_counts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def shelf_shuffle_batch(n, m, trials, rng):
    """Run the machine `trials` times on the deck 0, 1, ..., n-1.

    Card i is dealt at time t = n - 1 - i (the bottom card goes first). On each
    shelf, cards placed on top end up in reverse order of dealing, followed by
    the cards placed underneath in order of dealing. Sorting by that key gives
    the final deck. Returns an array of shape (trials, n).
    """
    shelf = rng.integers(0, m, size=(trials, n))
    on_top = rng.random((trials, n)) < 0.5
    t = n - 1 - np.arange(n)
    within = np.where(on_top, n - t, n + 1 + t)
    key = shelf * (2 * n + 2) + within
    order = np.argsort(key, axis=1, kind="stable")
    return order  # order[j] = card at position j


def count_valleys_batch(decks):
    left, mid, right = decks[:, :-2], decks[:, 1:-1], decks[:, 2:]
    return np.sum((left > mid) & (mid < right), axis=1)


def estimate_tv(n, m, trials, rng):
    counts = valley_counts(n)
    nf = factorial(n)
    uniform = np.array([counts.get(k, 0) / nf for k in range((n - 1) // 2 + 1)])
    v = count_valleys_batch(shelf_shuffle_batch(n, m, trials, rng))
    empirical = np.bincount(v, minlength=len(uniform)) / trials
    return 0.5 * float(np.sum(np.abs(empirical - uniform)))


def main(n=52, shelves=(10, 15, 20, 30, 50, 100), trials=200_000, seed=2026):
    rng = np.random.default_rng(seed)
    counts = valley_counts(n)
    rows = []
    for m in shelves:
        est = estimate_tv(n, m, trials, rng)
        exact = float(exact_tv(n, m, counts))
        rows.append((m, trials, est, exact))
        print(f"m = {m:3d}   simulated = {est:.4f}   exact = {exact:.4f}")

    # Size of the estimate for a perfectly random deck, to show the noise floor.
    nf = factorial(n)
    uniform = np.array([counts.get(k, 0) / nf for k in range((n - 1) // 2 + 1)])
    sample = rng.choice(len(uniform), size=trials, p=uniform / uniform.sum())
    floor = 0.5 * float(np.sum(np.abs(np.bincount(sample, minlength=len(uniform)) / trials - uniform)))
    print(f"noise floor (uniform deck, same number of trials) = {floor:.4f}")

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"simulated_tv_n{n}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["m", "trials", "simulated_tv", "exact_tv"])
        writer.writerows(rows)
        writer.writerow(["uniform", trials, floor, 0.0])


if __name__ == "__main__":
    main()
