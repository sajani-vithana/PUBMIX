"""
ACS PUMS data preparation.

Downloads ACS PUMS person-record CSVs for one or more US states,
filters to a chosen set of categorical columns, and saves each as
a normalized joint-histogram .npz file (along with a metadata JSON).

Each .npz contains:
    P : 1-D numpy array of length d (= prod(n_i)), the joint PMF.

Each meta.json contains:
    columns : list of column names
    n_i     : dict {col: cardinality}
    d       : product of n_i
    n       : number of rows used
    levels  : dict {col: list of level values, in the canonical order}
    state   : state abbreviation
    year    : ACS survey year

Usage:
    python acs_data_prep.py --states ca tx ny ma wa --year 2023 \
        --cols SEX RAC1P MAR SCHL COW ENG DIS --row-cap 100000
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests


CHUNKSIZE = 10_000


def download(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=2**20):
                if chunk:
                    f.write(chunk)


def find_person_csv(extract_dir):
    csvs = list(extract_dir.rglob("*.csv"))
    if not csvs:
        raise RuntimeError(f"No CSV found in {extract_dir}")
    person = [p for p in csvs if p.name.lower().startswith("psam_p")]
    return person[0] if person else csvs[0]


def load_filtered(csv_file, cols):
    chunks = list(pd.read_csv(csv_file, usecols=cols, chunksize=CHUNKSIZE, low_memory=False))
    df = pd.concat(chunks, ignore_index=True)
    df[cols] = df[cols].replace(r"^\s*$", pd.NA, regex=True)
    return df[df[cols].notna().all(axis=1)].copy()


def build_levels(df, cols):
    levels = {}
    for c in cols:
        vals = df[c].dropna().unique()
        try:
            levels[c] = sorted(vals.tolist())
        except TypeError:
            levels[c] = sorted([str(x) for x in vals.tolist()])
    return levels


def build_histogram(df, cols, levels):
    n_i = [len(levels[c]) for c in cols]
    d = int(np.prod(n_i))
    maps = {c: {str(v): i for i, v in enumerate(levels[c])} for c in cols}
    codes = [df[c].astype(str).map(maps[c]).to_numpy(dtype=np.int64) for c in cols]
    idx = codes[0].copy()
    for i in range(1, len(cols)):
        idx = idx * n_i[i] + codes[i]
    counts = np.bincount(idx, minlength=d).astype(float)
    return counts / counts.sum(), n_i, d


def process_state(state, year, horizon, cols, out_dir, row_cap, shared_levels, seed=42):
    state_abbr = state.lower()
    fname = f"csv_p{state_abbr}.zip"
    url = f"https://www2.census.gov/programs-surveys/acs/data/pums/{year}/{horizon}/{fname}"

    zip_path = out_dir / f"{year}_{horizon}_{fname}"
    extract_dir = out_dir / f"{year}_{horizon}_{state_abbr}"

    if not extract_dir.exists():
        print(f"  downloading {url}")
        download(url, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

    csv_file = find_person_csv(extract_dir)
    df = load_filtered(csv_file, cols)
    if row_cap and len(df) > row_cap:
        df = df.sample(n=row_cap, random_state=seed).reset_index(drop=True)

    P, n_i, d = build_histogram(df, cols, shared_levels)
    n = len(df)

    stem = f"hist_{state_abbr}_{year}_{horizon}_{len(cols)}cols"
    np.savez(out_dir / f"{stem}.npz", P=P)
    meta = {
        "columns": cols,
        "n_i": {c: len(shared_levels[c]) for c in cols},
        "d": d,
        "n": n,
        "levels": shared_levels,
        "state": state_abbr,
        "year": year,
        "horizon": horizon,
    }
    with open(out_dir / f"{stem}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  {state_abbr}: n={n}, d={d}, file={stem}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True, help="state abbreviations, e.g. ca tx ny")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--horizon", default="1-Year", choices=["1-Year", "5-Year"])
    ap.add_argument("--cols", nargs="+", default=["SEX", "RAC1P", "MAR", "SCHL", "COW", "ENG", "DIS"])
    ap.add_argument("--row-cap", type=int, default=100_000, help="max rows per state (0 = no cap)")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # First pass: build shared level set across all states (union of observed values)
    print("Pass 1: building shared levels across all states...")
    dfs = {}
    for state in args.states:
        state_abbr = state.lower()
        fname = f"csv_p{state_abbr}.zip"
        url = f"https://www2.census.gov/programs-surveys/acs/data/pums/{args.year}/{args.horizon}/{fname}"
        zip_path = out_dir / f"{args.year}_{args.horizon}_{fname}"
        extract_dir = out_dir / f"{args.year}_{args.horizon}_{state_abbr}"
        if not extract_dir.exists():
            print(f"  downloading {url}")
            download(url, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(extract_dir)
        csv_file = find_person_csv(extract_dir)
        dfs[state] = load_filtered(csv_file, args.cols)

    shared_levels = {}
    for c in args.cols:
        vals = pd.concat([df[c] for df in dfs.values()], ignore_index=True).dropna().unique()
        try:
            shared_levels[c] = sorted(vals.tolist())
        except TypeError:
            shared_levels[c] = sorted([str(x) for x in vals.tolist()])

    print(f"  shared d = {int(np.prod([len(shared_levels[c]) for c in args.cols]))}")

    # Pass 2: build histograms with shared levels
    print("\nPass 2: building histograms...")
    for state in args.states:
        df = dfs[state]
        if args.row_cap and len(df) > args.row_cap:
            df = df.sample(n=args.row_cap, random_state=42).reset_index(drop=True)
        P, n_i, d = build_histogram(df, args.cols, shared_levels)

        state_abbr = state.lower()
        stem = f"hist_{state_abbr}_{args.year}_{args.horizon}_{len(args.cols)}cols"
        np.savez(out_dir / f"{stem}.npz", P=P)
        meta = {
            "columns": args.cols,
            "n_i": {c: len(shared_levels[c]) for c in args.cols},
            "d": d,
            "n": len(df),
            "levels": shared_levels,
            "state": state_abbr,
            "year": args.year,
            "horizon": args.horizon,
        }
        with open(out_dir / f"{stem}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  {state_abbr}: n={len(df)}, d={d}, file={stem}.npz")

    print("\nDone.")


if __name__ == "__main__":
    main()
