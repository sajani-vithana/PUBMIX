"""
Downstream classification experiment comparing PubMix, LinMix, and Gaussian.

Setup:
  - Load a public histogram and a raw private CSV.
  - 80/20 split on the private rows: 80% builds ppriv, 20% is held-out test.
  - For each m in m_list:
      * Build P_pubmix = (1-beta_pubmix)*ppriv + beta_pubmix * P_noise   (uses public data)
      * Build P_linmix = (1-beta_uni)   *ppriv + beta_uni    * Uniform   (no public data)
      * Build P_gauss  = ppriv + N(0, sigma^2)                           (Gaussian mech.)
      * Sample m points from each, train a RandomForestRegressor, evaluate.
  - Plot accuracy vs m, with error bars over N_TRIALS trials.

Usage:
    python downstream_experiment.py \
        --priv-csv data/2023_1-Year_tx/psam_ptx.csv \
        --pub-hist data/hist_ca_2023_1-Year_7cols.npz \
        --target ENG --eps 5 --gamma 0.4
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score

from pubmix import compute_noise_and_tstar, beta_hybrid


# ============================================================
#  Helpers
# ============================================================

def load_hist(npz_path):
    npz_path = Path(npz_path)
    meta_path = npz_path.with_name(npz_path.stem + "_meta.json")
    return np.load(npz_path)["P"], json.load(open(meta_path))


def load_priv_csv(csv_path, cols, row_cap=None, seed=42):
    df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    df[cols] = df[cols].replace(r"^\s*$", pd.NA, regex=True)
    df = df[df[cols].notna().all(axis=1)].copy()
    if row_cap and len(df) > row_cap:
        df = df.sample(n=row_cap, random_state=seed).reset_index(drop=True)
    return df


def encode_df(df, meta):
    out = pd.DataFrame()
    for c in meta["columns"]:
        mapping = {str(v): i for i, v in enumerate(meta["levels"][c])}
        out[c] = df[c].astype(str).map(mapping)
    return out.dropna()


def build_histogram(df, meta):
    cols = meta["columns"]
    n_i = [meta["n_i"][c] for c in cols]
    d = int(np.prod(n_i))
    codes = [df[c].astype(str).map({str(v): i for i, v in enumerate(meta["levels"][c])}).to_numpy(dtype=np.int64) for c in cols]
    idx = codes[0].copy()
    for i in range(1, len(cols)):
        idx = idx * n_i[i] + codes[i]
    counts = np.bincount(idx, minlength=d).astype(float)
    return counts / counts.sum()


def decode_indices_to_codes(indices, meta):
    cols = meta["columns"]
    n_i = [meta["n_i"][c] for c in cols]
    codes = np.zeros((len(indices), len(cols)), dtype=int)
    temp = indices.copy()
    for i in range(len(cols) - 1, -1, -1):
        codes[:, i] = temp % n_i[i]
        temp //= n_i[i]
    return pd.DataFrame(codes, columns=cols)


def train_and_eval(X_train, y_train, X_test, y_test, seed=42):
    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=seed)
    model.fit(X_train, y_train)
    preds = np.rint(model.predict(X_test)).astype(int)
    return accuracy_score(y_test, preds)


def sample_and_eval(p_dist, m, meta, features, target, X_test, y_test, rng, seed):
    indices = rng.choice(len(p_dist), size=m, p=p_dist)
    df_syn = decode_indices_to_codes(indices, meta)
    return train_and_eval(df_syn[features], df_syn[target], X_test, y_test, seed=seed)


def gaussian_noisy_distribution(ppriv, n, eps, delta, seed=42):
    """Standard Gaussian mechanism: add N(0, sigma^2) noise, clip, renormalize."""
    rng = np.random.default_rng(seed)
    sensitivity = 1.0 / n
    sigma = (sensitivity * np.sqrt(2 * np.log(1.25 / delta))) / eps
    p = ppriv + rng.normal(0, sigma, size=ppriv.shape)
    p = np.maximum(p, 1e-12)
    p /= p.sum()
    return p


# ============================================================
#  Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priv-csv", required=True, help="raw private CSV (e.g. ACS person file)")
    ap.add_argument("--pub-hist", required=True, help="public histogram .npz")
    ap.add_argument("--target", required=True, help="column to predict")
    ap.add_argument("--eps", type=float, default=5.0)
    ap.add_argument("--gamma", type=float, default=0.4)
    ap.add_argument("--row-cap", type=int, default=100_000)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--n-trials", type=int, default=25)
    ap.add_argument("--m-divisors", type=int, nargs="+",
                    default=[100, 50, 10, 5, 2],
                    help="m = n_train // divisor for each divisor in this list")
    ap.add_argument("--out-plot", default="downstream_results.png")
    ap.add_argument("--out-npz", default="downstream_results.npz")
    args = ap.parse_args()

    # Load metadata + public histogram
    ppub, meta = load_hist(args.pub_hist)
    d = int(meta["d"])
    cols = meta["columns"]
    features = [c for c in cols if c != args.target]
    if args.target not in cols:
        raise SystemExit(f"target '{args.target}' not in columns {cols}")

    # Load + split private rows
    print(f"Loading private CSV: {args.priv_csv}")
    df_priv = load_priv_csv(args.priv_csv, cols, args.row_cap, args.split_seed)
    df_priv = df_priv.sample(frac=1, random_state=args.split_seed).reset_index(drop=True)

    n_test = int(len(df_priv) * args.test_frac)
    df_test_raw = df_priv.iloc[:n_test]
    df_train_raw = df_priv.iloc[n_test:]
    n = len(df_train_raw)
    delta = 1.0 / n

    ppriv = build_histogram(df_train_raw, meta)
    df_train_num = encode_df(df_train_raw, meta)
    df_test_num = encode_df(df_test_raw, meta)
    X_test = df_test_num[features]
    y_test = df_test_num[args.target]

    m_list = sorted(set(max(50, n // div) for div in args.m_divisors))
    print(f"  train rows: {n}, test rows: {len(df_test_raw)}, d: {d}")
    print(f"  eps={args.eps}, delta={delta:.2e}, gamma={args.gamma}")
    print(f"  m_list: {m_list}")

    # Gaussian P is independent of m
    P_gauss = gaussian_noisy_distribution(ppriv, n, args.eps, delta)

    methods = ["clean", "pubmix", "linmix", "gauss"]
    results = {k: {"mean": [], "std": []} for k in methods}

    print(f"\n{'m':>8} | {'Clean':>9} | {'PubMix':>9} | {'LinMix':>9} | {'Gauss':>9} | {'beta_pm':>8} | {'beta_lm':>8}")
    print("-" * 75)

    for m in m_list:
        # PubMix
        res = compute_noise_and_tstar(ppub=ppub, gamma=args.gamma, eps=args.eps, m=m, n=n, delta=delta)
        beta_pm = beta_hybrid(res["t_star"], m=m, n=n, eps=args.eps, delta=delta)
        P_pubmix = (1.0 - beta_pm) * ppriv + beta_pm * res["noise_orig"]
        P_pubmix = np.maximum(P_pubmix, 0.0)
        P_pubmix /= P_pubmix.sum()

        # LinMix
        beta_lm = beta_hybrid(1.0 / d, m=m, n=n, eps=args.eps, delta=delta)
        P_linmix = (1.0 - beta_lm) * ppriv + beta_lm * np.full(d, 1.0 / d)
        P_linmix = np.maximum(P_linmix, 0.0)
        P_linmix /= P_linmix.sum()

        trial = {k: [] for k in methods}
        for s in range(args.n_trials):
            rng = np.random.default_rng(s)

            # Clean: m real rows
            current_m = min(m, len(df_train_num))
            df_sampled = df_train_num.sample(n=current_m, random_state=s)
            trial["clean"].append(
                train_and_eval(df_sampled[features], df_sampled[args.target], X_test, y_test, seed=s)
            )
            trial["pubmix"].append(sample_and_eval(P_pubmix, m, meta, features, args.target, X_test, y_test, rng, s))
            trial["linmix"].append(sample_and_eval(P_linmix, m, meta, features, args.target, X_test, y_test, rng, s))
            trial["gauss"].append(sample_and_eval(P_gauss, m, meta, features, args.target, X_test, y_test, rng, s))

        for k in methods:
            results[k]["mean"].append(float(np.mean(trial[k])))
            results[k]["std"].append(float(np.std(trial[k])))

        print(f"{m:8d} | {results['clean']['mean'][-1]:8.2%} | {results['pubmix']['mean'][-1]:8.2%} | "
              f"{results['linmix']['mean'][-1]:8.2%} | {results['gauss']['mean'][-1]:8.2%} | "
              f"{beta_pm:8.4f} | {beta_lm:8.4f}")

    # Save raw results
    save = {"m_list": np.array(m_list), "eps": args.eps, "gamma": args.gamma}
    for k in methods:
        save[f"{k}_mean"] = np.array(results[k]["mean"])
        save[f"{k}_std"] = np.array(results[k]["std"])
    np.savez(args.out_npz, **save)
    print(f"\nRaw results saved to {args.out_npz}")

    # Plot
    styles = {
        "clean":  ("-s", "black",   "Private data (no DP)"),
        "pubmix": ("-o", "red",     "PubMix"),
        "linmix": ("-X", "green",   "LinMix"),
        "gauss":  ("-^", "blue",    "Gaussian"),
    }
    plt.figure(figsize=(10, 6))
    for k, (fmt, color, label) in styles.items():
        plt.errorbar(m_list, results[k]["mean"], yerr=results[k]["std"],
                     fmt=fmt, color=color, label=label, linewidth=2)
    plt.xscale("log")
    plt.xlabel("Number of synthetic samples (m)")
    plt.ylabel("Prediction Accuracy")
    plt.title(f"Target: {args.target} | eps={args.eps}, delta=1/n, gamma={args.gamma}")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out_plot, dpi=150)
    print(f"Plot saved to {args.out_plot}")


if __name__ == "__main__":
    main()
