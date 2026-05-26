"""
Generate synthetic samples with PubMix.

Pipeline:
  1. Load public + private histograms (from acs_data_prep.py output).
  2. Choose gamma via one of two methods:
       --gamma-method=cross_state : average pairwise TV between several state
                                    histograms (represents 'typical' shift
                                    between states).
       --gamma-method=fold        : split the public dataset into K folds,
                                    average pairwise TV between fold
                                    histograms (represents finite-sample noise).
  3. Run pubmix to obtain (beta, P_noise), build P_syn = (1-beta)*P_priv + beta*P_noise.
  4. Sample m points i.i.d. from P_syn and write them as a CSV of decoded
     attribute values.

Usage example:

    # cross-state gamma
    python generate_synthetic.py \
        --priv-hist data/hist_tx_2023_1-Year_7cols.npz \
        --pub-hist  data/hist_ca_2023_1-Year_7cols.npz \
        --extra-hists data/hist_ny_2023_1-Year_7cols.npz \
                      data/hist_ma_2023_1-Year_7cols.npz \
                      data/hist_wa_2023_1-Year_7cols.npz \
        --eps 5 --m 5000 \
        --gamma-method cross_state \
        --out synthetic.csv

    # fold-based gamma
    python generate_synthetic.py \
        --priv-hist data/hist_tx_2023_1-Year_7cols.npz \
        --pub-hist  data/hist_ca_2023_1-Year_7cols.npz \
        --pub-raw-csv data/2023_1-Year_ca/psam_pca.csv \
        --eps 5 --m 5000 \
        --gamma-method fold --num-folds 10 \
        --out synthetic.csv
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from pubmix import compute_noise_and_tstar, beta_hybrid


# ============================================================
#  Histogram I/O
# ============================================================

def load_hist(npz_path):
    """Load (P, meta) for a histogram .npz file."""
    npz_path = Path(npz_path)
    meta_path = npz_path.with_name(npz_path.stem + "_meta.json")
    P = np.load(npz_path)["P"]
    with open(meta_path) as f:
        meta = json.load(f)
    return P, meta


def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


# ============================================================
#  Gamma selection
# ============================================================

def gamma_from_states(hist_paths, verbose=True):
    """Average pairwise TV between multiple state histograms.

    All histograms must share the same `levels` (use acs_data_prep.py on
    all states together to ensure this).
    """
    hists = []
    labels = []
    for p in hist_paths:
        P, meta = load_hist(p)
        hists.append(P)
        labels.append(meta.get("state", Path(p).stem))

    if len(hists) < 2:
        raise ValueError("Need at least 2 histograms for cross-state gamma.")
    # Sanity: same shape
    shapes = {h.shape for h in hists}
    if len(shapes) != 1:
        raise ValueError(f"Histograms have inconsistent shapes: {shapes}. "
                         "Re-run acs_data_prep.py on all states together.")

    tvs = []
    if verbose:
        print(f"Pairwise TV across {len(hists)} states:")
    for (i, j) in combinations(range(len(hists)), 2):
        t = tv(hists[i], hists[j])
        tvs.append(t)
        if verbose:
            print(f"  TV({labels[i]}, {labels[j]}) = {t:.4f}")
    return float(np.mean(tvs)), tvs


def gamma_from_folds(pub_raw_csv, columns, levels, num_folds=10, row_cap=None, seed=42, verbose=True):
    """Average pairwise TV between K random folds of the public dataset."""
    df = pd.read_csv(pub_raw_csv, usecols=columns, low_memory=False)
    df[columns] = df[columns].replace(r"^\s*$", pd.NA, regex=True)
    df = df[df[columns].notna().all(axis=1)].copy()
    if row_cap and len(df) > row_cap:
        df = df.sample(n=row_cap, random_state=seed).reset_index(drop=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n_i = [len(levels[c]) for c in columns]
    d = int(np.prod(n_i))
    maps = {c: {str(v): i for i, v in enumerate(levels[c])} for c in columns}

    def hist(sub):
        codes = [sub[c].astype(str).map(maps[c]).to_numpy(dtype=np.int64) for c in columns]
        idx = codes[0].copy()
        for i in range(1, len(columns)):
            idx = idx * n_i[i] + codes[i]
        counts = np.bincount(idx, minlength=d).astype(float)
        return counts / counts.sum()

    fold_size = len(df) // num_folds
    folds = [df.iloc[i * fold_size : (i + 1) * fold_size] for i in range(num_folds)]
    hists = [hist(f) for f in folds]

    tvs = []
    if verbose:
        print(f"Pairwise TV across {num_folds} folds of public data:")
    for (i, j) in combinations(range(num_folds), 2):
        t = tv(hists[i], hists[j])
        tvs.append(t)
    if verbose:
        print(f"  min/mean/max = {min(tvs):.4f} / {np.mean(tvs):.4f} / {max(tvs):.4f}")
    return float(np.mean(tvs)), tvs


# ============================================================
#  PubMix wrapper + sampling
# ============================================================

def build_pubmix_distribution(ppub, ppriv, m, n, eps, delta, gamma, verbose=True):
    """Returns (P_syn, beta, t_star) from PubMix."""
    res = compute_noise_and_tstar(ppub=ppub, gamma=gamma, eps=eps, m=m, n=n, delta=delta)
    beta = beta_hybrid(res["t_star"], m=m, n=n, eps=eps, delta=delta)
    noise = res["noise_orig"]
    P_syn = (1.0 - beta) * ppriv + beta * noise
    P_syn = np.maximum(P_syn, 0.0)
    P_syn /= P_syn.sum()
    if verbose:
        print(f"PubMix: t* = {res['t_star']:.3e}, beta = {beta:.4f}")
    return P_syn, beta, float(res["t_star"])


def sample_indices(P, m, seed=42):
    rng = np.random.default_rng(seed)
    return rng.choice(len(P), size=m, p=P)


def decode_indices_to_df(indices, meta):
    """Decode flat bin indices into a DataFrame of attribute values."""
    cols = meta["columns"]
    levels = meta["levels"]
    n_i = [meta["n_i"][c] for c in cols]
    codes = np.zeros((len(indices), len(cols)), dtype=int)
    temp = indices.copy()
    for i in range(len(cols) - 1, -1, -1):
        codes[:, i] = temp % n_i[i]
        temp //= n_i[i]
    out = pd.DataFrame(index=range(len(indices)))
    for i, c in enumerate(cols):
        lv = np.asarray(levels[c])
        out[c] = lv[codes[:, i]]
    return out


# ============================================================
#  Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priv-hist", required=True, help="path to private histogram .npz")
    ap.add_argument("--pub-hist", required=True, help="path to public histogram .npz")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--delta", type=float, default=None, help="defaults to 1/n_priv")
    ap.add_argument("--m", type=int, required=True, help="number of synthetic samples to generate")
    ap.add_argument("--out", default="synthetic.csv", help="output CSV path")
    ap.add_argument("--seed", type=int, default=42)

    # gamma options
    ap.add_argument("--gamma", type=float, default=None,
                    help="override; if set, gamma-method is ignored")
    ap.add_argument("--gamma-method", choices=["cross_state", "fold"], default="cross_state")
    ap.add_argument("--extra-hists", nargs="*", default=[],
                    help="extra state histograms for cross-state gamma "
                         "(priv-hist and pub-hist are included automatically)")
    ap.add_argument("--pub-raw-csv", default=None, help="raw public CSV for fold method")
    ap.add_argument("--num-folds", type=int, default=10)
    ap.add_argument("--fold-row-cap", type=int, default=100_000)

    args = ap.parse_args()

    # Load histograms
    ppriv, priv_meta = load_hist(args.priv_hist)
    ppub, pub_meta = load_hist(args.pub_hist)
    n = priv_meta["n"]
    delta = args.delta if args.delta is not None else 1.0 / n

    print(f"Private: {args.priv_hist}  (n={n}, d={priv_meta['d']})")
    print(f"Public : {args.pub_hist}   (n={pub_meta['n']})")
    print(f"eps={args.eps}, delta={delta:.2e}, m={args.m}")

    # Choose gamma
    if args.gamma is not None:
        gamma = args.gamma
        print(f"\nUsing user-supplied gamma = {gamma}")
    elif args.gamma_method == "cross_state":
        paths = [args.priv_hist, args.pub_hist] + list(args.extra_hists)
        print(f"\nEstimating gamma from {len(paths)} state histograms...")
        gamma, _ = gamma_from_states(paths)
        print(f"=> gamma = mean pairwise TV = {gamma:.4f}")
    else:  # fold
        if args.pub_raw_csv is None:
            raise SystemExit("--pub-raw-csv is required for --gamma-method=fold")
        print(f"\nEstimating gamma from {args.num_folds} folds of {args.pub_raw_csv}...")
        gamma, _ = gamma_from_folds(
            args.pub_raw_csv,
            columns=pub_meta["columns"],
            levels=pub_meta["levels"],
            num_folds=args.num_folds,
            row_cap=args.fold_row_cap,
            seed=args.seed,
        )
        print(f"=> gamma = mean fold-pair TV = {gamma:.4f}")

    # Build P_syn and sample
    print()
    P_syn, beta, t_star = build_pubmix_distribution(ppub, ppriv, args.m, n, args.eps, delta, gamma)
    indices = sample_indices(P_syn, args.m, seed=args.seed)
    df_syn = decode_indices_to_df(indices, priv_meta)

    out_path = Path(args.out)
    df_syn.to_csv(out_path, index=False)
    print(f"\nSaved {len(df_syn)} synthetic records to {out_path}")
    print(f"  TV(P_priv, P_syn) = {tv(ppriv, P_syn):.4f}")


if __name__ == "__main__":
    main()
