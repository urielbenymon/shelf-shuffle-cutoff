"""Counting permutations by their number of valleys.

A valley of a permutation pi is a position j with pi[j-1] > pi[j] < pi[j+1].
For a uniformly random permutation of n cards, V_n = v(pi) takes values
0, 1, ..., floor((n - 1) / 2).
"""

from itertools import permutations


def count_valleys(perm):
    """Number of valleys in a sequence of distinct numbers."""
    return sum(
        1
        for j in range(1, len(perm) - 1)
        if perm[j - 1] > perm[j] < perm[j + 1]
    )


def valley_counts(n):
    """Return {k: number of permutations of n elements with k valleys}.

    Uses the recurrence obtained by inserting the largest element into a
    permutation of n - 1 elements with k valleys: 2k + 2 of the n slots keep
    the number of valleys at k, and the other n - 2 - 2k slots raise it to
    k + 1. tests/test_valleys.py checks this against brute force.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    counts = {0: 1}
    for size in range(2, n + 1):
        new = {}
        for k, c in counts.items():
            new[k] = new.get(k, 0) + (2 * k + 2) * c
            extra = size - 2 - 2 * k
            if extra > 0:
                new[k + 1] = new.get(k + 1, 0) + extra * c
        counts = new
    return counts


def valley_counts_brute_force(n):
    """Same as valley_counts, by listing all n! permutations (small n only)."""
    counts = {}
    for perm in permutations(range(n)):
        k = count_valleys(perm)
        counts[k] = counts.get(k, 0) + 1
    return counts
