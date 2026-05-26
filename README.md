# PubMix

PUBMIX is a domain-aware privacy mechanism for differentially private histogram sampling, with applications in private synthetic data generation. Instead of adding domain-agnostic noise, PUBMIX uses a public dataset from the same domain as the private data to construct a tailored domain-aware noise distribution. This allows the mechanism to generate differentially private synthetic samples that better preserve the structure of the private data, improving utility while maintaining formal privacy guarantees.

For a private histogram `P_priv`, a public histogram `P_pub`, and a target
number of synthetic samples `m`, PubMix produces a synthetic distribution `P_syn`, from which the `m` samples are drawn.

```
P_syn = (1 - beta) * P_priv + beta * P_noise
```

where `P_noise` is built from `P_pub`, and a proximity paramter `gamma`. The mixing coefficient `beta` is the smallest constant
such that drawing `m` i.i.d. samples from `P_syn` is `(eps, delta)`-DP.

## Files

| File | What it does |
|------|--------------|
| [`pubmix.py`](pubmix.py) | Core algorithm. Implements `beta_hybrid`, `compute_noise_and_tstar`, and helpers (Phi_1, Phi_2, water-fill, MIFR, etc.). |
| [`acs_data_prep.py`](acs_data_prep.py) | One-time script: downloads ACS PUMS person-record CSVs for one or more states, builds a joint histogram per state, saves `.npz` + `_meta.json`. |
| [`generate_synthetic.py`](generate_synthetic.py) | Loads a `P_priv` + `P_pub` pair, picks `gamma`, runs PubMix, and writes a synthetic CSV of `m` records. |
| [`downstream_experiment.py`](downstream_experiment.py) | Reproduces the regression experiment: PubMix vs LinMix vs Gaussian, accuracy vs `m`. |

## Install

```bash
pip install numpy pandas matplotlib scikit-learn requests
```

## Quick start (ACS PUMS)

### 1. Download and prepare state histograms

```bash
python acs_data_prep.py \
    --states ca tx ny ma wa \
    --year 2023 \
    --cols SEX RAC1P MAR SCHL COW ENG DIS \
    --row-cap 100000 \
    --out-dir data/
```

This produces, for each state, a `hist_<state>_2023_1-Year_7cols.npz` plus a
matching `_meta.json`. All states share the same attribute level sets, so the
histograms are directly comparable (same shape).

### 2. Generate synthetic data

Treat TX as private, CA as public, and estimate gamma from the average pairwise
TV between several states:

```bash
python generate_synthetic.py \
    --priv-hist data/hist_tx_2023_1-Year_7cols.npz \
    --pub-hist  data/hist_ca_2023_1-Year_7cols.npz \
    --extra-hists data/hist_ny_2023_1-Year_7cols.npz \
                  data/hist_ma_2023_1-Year_7cols.npz \
                  data/hist_wa_2023_1-Year_7cols.npz \
    --eps 5 --m 5000 \
    --gamma-method cross_state \
    --out synthetic_tx.csv
```

Alternative gamma method — partition the public dataset into folds and use the
average pairwise TV between folds (captures finite-sample noise only):

```bash
python generate_synthetic.py \
    --priv-hist data/hist_tx_2023_1-Year_7cols.npz \
    --pub-hist  data/hist_ca_2023_1-Year_7cols.npz \
    --pub-raw-csv data/2023_1-Year_ca/psam_pca.csv \
    --eps 5 --m 5000 \
    --gamma-method fold --num-folds 10 \
    --out synthetic_tx.csv
```

You can also pass `--gamma 0.4` directly to skip estimation.

### 3. Run the downstream experiment

```bash
python downstream_experiment.py \
    --priv-csv data/2023_1-Year_tx/psam_ptx.csv \
    --pub-hist data/hist_ca_2023_1-Year_7cols.npz \
    --target ENG \
    --eps 5 --gamma 0.4 \
    --n-trials 25
```

Produces an accuracy-vs-m plot comparing PubMix, LinMix, Gaussian, and a
clean (no-DP) baseline, plus an `.npz` of the raw numbers for re-plotting.

## Choosing proximity parameter `gamma`

- `cross_state`: use multiple state histograms, set gamma to the mean pairwise
  TV. Reasonable proxy for "P_priv looks like a typical state, P_pub looks
  like another typical state."
- `fold`: split `P_pub` into K random folds, set gamma to the mean pairwise
  TV between fold histograms. Lower (captures only sampling noise), useful
  when private and public are drawn from the same population.

## Using PubMix on your own data

Three things you provide:

1. **A private histogram** `ppriv`: a 1-D `np.ndarray` of length `d` summing to 1.
2. **A public histogram** `ppub`: same shape, also summing to 1.
3. **Decoder**: a function that maps a flat bin index in `0..d-1` back to a
   tuple of attribute values, so the sampled bins can be turned into records.

Then:

```python
from pubmix import compute_noise_and_tstar, beta_hybrid
import numpy as np

# privacy + size parameters
eps, delta, m, n, gamma = 5.0, 1.0 / n_priv, 5000, n_priv, 0.4

res = compute_noise_and_tstar(ppub=ppub, gamma=gamma, eps=eps, m=m, n=n, delta=delta)
beta = beta_hybrid(res["t_star"], m=m, n=n, eps=eps, delta=delta)
P_syn = (1.0 - beta) * ppriv + beta * res["noise_orig"]
P_syn = np.maximum(P_syn, 0); P_syn /= P_syn.sum()

# sample m bin indices and decode
rng = np.random.default_rng(0)
indices = rng.choice(len(P_syn), size=m, p=P_syn)
```
