# Cutoff for the Shelf Shuffle

Reproduction and exposition of

> Ray Chen and Andrea Ottolini, *Cutoff in total variation for the shelf shuffle*, arXiv:2410.17345 (2024).

The paper shows that a single m-shelf shuffle of an n-card deck mixes in total variation once m is of order n^(5/4), and gives the exact cutoff profile. This repository recomputes their Figure 1 (exact total variation for a 52-card deck vs. Theorem 1.1) and simulates the shelf shuffling machine directly.

## Layout

```
src/
  valleys.py        counting permutations by number of valleys
  exact_tv.py       formula (2.3) and exact total variation; produces Figure 1
  shelf_machine.py  the machine itself: exact enumeration and random shuffles
  scaling.py        log-space version for larger decks (n up to 3328)
  riffle.py         exact total variation for GSR riffle shuffles, for comparison
  simulate_tv.py    Monte Carlo estimate of total variation for a 52-card deck
tests/              checks against brute force on small decks
figures/            generated plots
results/            generated tables (CSV)
```

## Usage

```
pip install -r requirements.txt
python src/exact_tv.py     # writes figures/figure1_n52.{pdf,png} and results/figure1_n52.csv
python src/scaling.py      # writes figures/scaling_tv.{pdf,png} and results/scaling_*.csv
python src/riffle.py       # writes results/riffle_tv_n52.csv
python src/simulate_tv.py  # writes results/simulated_tv_n52.csv
python -m pytest           # runs the checks
```

## Notes

- The exact values agree with Table 1 of Diaconis, Fulman & Holmes (2013) for the shelf shuffle and Table 1 of Bayer & Diaconis (1992) for riffle shuffles; both are checked in `tests/`.

- All probabilities are computed with exact rational arithmetic, so the only floating-point step is the final conversion for plotting.
- Theorem 1.1 is printed as `1 - 2*Phi(1/(12 c^2 sqrt(10)))`, which is negative. The proof in Section 3 gives `1 - 2*Phi(-1/(12 c^2 sqrt(10)))`, which is what `exact_tv.py` uses and what matches the paper's figure.
