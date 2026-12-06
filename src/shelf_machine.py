"""The shelf shuffling machine, as described in the introduction of Chen & Ottolini.

Cards are dealt one at a time from the bottom of the deck onto one of m
shelves, chosen uniformly at random. Each card is placed either above or
below the cards already on its shelf, with equal probability. The shuffled
deck is formed by stacking the shelves in order.
"""

import random
from collections import Counter
from fractions import Fraction
from itertools import product


def shelf_shuffle(deck, m, choices):
    """Apply one m-shelf shuffle to `deck` using the given choices.

    `choices` is a sequence of (shelf, on_top) pairs, one per card, in the
    order the cards are dealt (bottom card first).
    """
    shelves = [[] for _ in range(m)]
    for card, (shelf, on_top) in zip(reversed(deck), choices):
        if on_top:
            shelves[shelf].insert(0, card)
        else:
            shelves[shelf].append(card)
    return tuple(card for shelf in shelves for card in shelf)


def random_shelf_shuffle(deck, m, rng=random):
    choices = [(rng.randrange(m), rng.random() < 0.5) for _ in deck]
    return shelf_shuffle(deck, m, choices)


def exact_distribution(n, m):
    """Exact distribution of one m-shelf shuffle of the identity deck, found by
    enumerating all (2m)^n equally likely choice sequences (small n only)."""
    options = [(s, t) for s in range(m) for t in (False, True)]
    total = len(options) ** n
    deck = tuple(range(n))
    counts = Counter(
        shelf_shuffle(deck, m, choices) for choices in product(options, repeat=n)
    )
    return {perm: Fraction(c, total) for perm, c in counts.items()}
