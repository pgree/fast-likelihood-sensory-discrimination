# Fast likelihood evaluation for multivariate sensory discrimination models

Code and data that implement the algorithms and reproduce the figures in

> P. Greengard, F. Hong, D. H. Brainard, A. Williams. Fast likelihood
> evaluation for multivariate sensory discrimination models. arXiv:2611.28865, 2026.

To use the algorithms, start from `example.py`, a script that evaluates `p_tri`
with the neural network and `p_duo` with the Chebyshev expansion for several
randomly chosen arguments. The script also prints differences with Monte Carlo
or quadrature evaluation. The two calls are

```python
import triangle as T, duotrio as D

net = T.load_network(2)                          # d = 2 or 3
p = T.p_tri(Sigma_x, Sigma_y, mu_x, mu_y, net)   # (n, d, d), (n, d, d), (n, d), (n, d) -> (n,)

p = D.pduo(r, 3)                                 # d = 2 or 3; r = (mu_y - mu_x)^T Sigma^{-1} (mu_y - mu_x), (n,) -> (n,)
```

The code uses numpy, scipy, jax, optax and
matplotlib (the paper's numbers were produced with Python 3.13, jax 0.10.0,
numpy 2.4, scipy 1.17, optax 0.2.6).

| file | description |
|---|---|
| `example.py` | evaluating `p_tri` and `p_duo` for a few random trials, beside Monte Carlo and quadrature |
| `triangle.py` | `p_tri` for the triangle test: the exact reduction to 2d arguments (Section 3.1) and the 2d-16-16-1 network for the reduced function (Section 3.2); a Monte Carlo simulator of the trial for the checks |
| `duotrio.py` | `p_duo` for the duo-trio test with equal covariances: the one-dimensional integral (Claim 3), its Chebyshev expansion (Section 4.1), and the checks the paper quotes |
| `wishart.py` | the covariance-field model of hong2026 and the two log posteriors of the MAP comparison, with `p_tri` from the network and by Monte Carlo (Figure 4) |
| `reproduce.py` | prints every number in the paper beside the value computed here, and draws the three figures into `figures/` |
| `weights/` | the two networks the paper reports: 369 parameters for d = 2, 401 for d = 3 |
| `data/` | the frozen test and selection sets (4992 points each, labels at n = 1e7), the training sets (300000 points each at n = 1e5), the trials and the cached fits of the MAP comparison |
| `supertests/` | supertests of the d = 2 network beyond the training region; `network.py` is the network in plain Python, written by `make_network.py` |

The MAP comparison in `reproduce.py` uses the trials of participant CH (sub1) of
hong2026, from the dataset of Hong (2025), <https://osf.io/k27js>, licensed
CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). `data/hong2026_CH_trials.npz`
holds the n = 6000 trials of the cached runs, a bootstrap resample of CH's 6000
AEPsych trials: 900 drawn with replacement from the first 900 (Sobol-sampled) and
5100 from the remaining 5100 (adaptively selected), by `bootstrap_AEPsych_data` in
`ellipsoids/analysis/utils_load.py` of <https://github.com/fh862/ellipsoids_public>
with seed 0, in the order of the cached runs. Trial i is row `csv_row[i]` (0-based,
header excluded) of `Organized data and model predictions/sub1/trial_data_pooled_by_type_sub1.csv`:
`y` (n,), the response in {0, 1}; `xref` (n, 2), the stimulus shown twice; and
`xprobe` (n, 2), the stimulus shown once (`x1` in the CSV). The CSV gives the stimuli
to 8 decimals; the cached runs used the unrounded values, which differ by at most
5e-9 and move the log posterior at theta* by 1.2e-5. To use other trials, set `TRIALS`
in `reproduce.py` to an npz with the same `y`, `xref` and `xprobe`.

`supertests/tail.py` is an example of supertests for Schematic's Super, which
either proves that a property holds for every input or returns a counterexample.
Together its two supertests show that the d = 2 network stays within 2.2e-5 of
1 for every `||eta|| >= 12`. They need
`pip install schematic-supertest` and a Schematic account:

```bash
super login
super link
super check supertests/tail.py
```
