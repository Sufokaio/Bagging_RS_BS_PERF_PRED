# Parses all raw JSON results into a long-format parquet cache, N in {5, 10} only.

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.loaders import load_all

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results_original")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "tables", "_cache")


def main():
    t0 = time.time()
    print(f"Parsing {RESULTS_DIR} (N filter = {{5, 10}}, n_jobs=8)...")
    df_ens, df_single, df_baseline = load_all(RESULTS_DIR, n_filter=(5, 10), n_jobs=8)
    elapsed = time.time() - t0

    os.makedirs(CACHE_DIR, exist_ok=True)
    df_ens.to_parquet(os.path.join(CACHE_DIR, "ensembles.parquet"), index=False)
    df_single.to_parquet(os.path.join(CACHE_DIR, "singles.parquet"), index=False)
    df_baseline.to_parquet(os.path.join(CACHE_DIR, "baseline.parquet"), index=False)

    print(f"Parsed in {elapsed:.1f}s")
    print(f"  ensembles: {len(df_ens):,} rows | scenarios={df_ens.groupby(['dataset','sample_size']).ngroups} "
          f"| variants/scenario={df_ens.groupby(['base_learner','strategy','N','feature_frac','combiner']).ngroups}")
    print(f"  singles:   {len(df_single):,} rows")
    print(f"  baseline:  {len(df_baseline):,} rows")

    assert df_ens["N"].isin([5, 10]).all(), "N filter leaked values outside {5,10}"
    assert set(df_ens["strategy"].unique()) == {"bagging", "rs", "rp"}
    assert set(df_ens["metric"].unique()) == {"MRE", "MAE", "MBRE", "MIBRE"}
    assert df_ens.groupby(
        ["dataset", "sample_size", "base_learner", "strategy", "N", "feature_frac", "combiner", "metric"]
    ).size().eq(30).all(), "expected exactly 30 runs per variant x metric"
    print("Sanity checks passed.")


if __name__ == "__main__":
    main()
