# Diversity measures of the ensemble members.
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ensembles.common import SCENARIOS, scenario_dir, load_json, rank1_entry, log_line
from ensembles.members import FRACTIONS, fraction_label
from ensembles.metrics import compute_metrics, combine
from ensembles.run_ensembles import npz_path
from ensembles import paper_analysis as pa

SETTINGS = [(st, f) for st, fracs in FRACTIONS.items() for f in fracs]
SETTING_LABEL = {(st, f): st if f is None else st + fraction_label(f) for st, f in SETTINGS}
MEASURES = [("err_corr", "Error corr."), ("member_vs_single", "Member/single MRE"),
            ("member_mre_spread", "Member MRE SD"), ("reduction_mean", "Reduction (mean)"),
            ("reduction_median", "Reduction (median)"), ("ens_vs_single_mean", "Ens./single MRE (mean)"),
            ("ens_vs_single_median", "Ens./single MRE (median)"), ("member_mre", "Member MRE")]
LOG = "paper_analysis.log"


def run_measures(p, y, single_mre):
    err = p - y
    member_mse = float((err ** 2).mean())
    ens_mean = combine(p, "mean")
    ens_median = combine(p, "median")
    ens_mse_mean = float(((ens_mean - y) ** 2).mean())
    ens_mse_median = float(((ens_median - y) ** 2).mean())
    ambiguity = float(((p - ens_mean) ** 2).mean())
    sd = err.std(axis=1)
    zero_var = int((sd == 0).sum())
    corr = np.corrcoef(err)[np.triu_indices(p.shape[0], 1)] if zero_var == 0 else np.array([np.nan])
    mre_members = np.array([compute_metrics(y, p[m])["MRE"] for m in range(p.shape[0])])
    mre_mean = compute_metrics(y, ens_mean)["MRE"]
    mre_median = compute_metrics(y, ens_median)["MRE"]
    return {
        "err_corr": float(corr.mean()), "zero_var_members": zero_var,
        "member_mse": member_mse, "ens_mse_mean": ens_mse_mean, "ens_mse_median": ens_mse_median,
        "ambiguity": ambiguity,
        "reduction_mean": (member_mse - ens_mse_mean) / member_mse,
        "reduction_median": (member_mse - ens_mse_median) / member_mse,
        "kv_residual": abs((member_mse - ens_mse_mean) / member_mse - ambiguity / member_mse),
        "member_mre": float(mre_members.mean()), "member_mre_spread": float(mre_members.std(ddof=1)),
        "member_vs_single": float(mre_members.mean() / single_mre),
        "ens_mre_mean": mre_mean, "ens_mre_median": mre_median,
        "ens_vs_single_mean": mre_mean / single_mre, "ens_vs_single_median": mre_median / single_mre,
    }


def scenario_task(task):
    ds, s = task
    t0 = time.time()
    sdir = scenario_dir(ds, s)
    runs = []
    for L in pa.LEARNER_ORDER:
        path = os.path.join(sdir, pa.single_file(L))
        single = rank1_entry(load_json(path), path)["Metrics"]["MRE"]
        for st, f in SETTINGS:
            z = np.load(npz_path(ds, s, L, st, f))
            P, Y = z["member_test_pred"], z["y_test"]
            for r in range(P.shape[0]):
                runs.append({"learner": L, "dataset": ds, "size": s, "setting": SETTING_LABEL[(st, f)],
                             "strategy": st, "run": r, **run_measures(P[r], Y[r], single[r])})
    return pd.DataFrame(runs), time.time() - t0


def build_rq6(runs):
    cols = [c for c, _ in MEASURES]
    scen = runs.groupby(["learner", "strategy", "setting", "dataset", "size"])[cols].median().reset_index()
    table = scen.groupby(["learner", "strategy", "setting"])[cols].median().reset_index()
    order = {lab: i for i, lab in enumerate(SETTING_LABEL.values())}
    table["_l"] = table["learner"].map({L: i for i, L in enumerate(pa.LEARNER_ORDER)})
    table["_s"] = table["setting"].map(order)
    table = table.sort_values(["_l", "_s"]).drop(columns=["_l", "_s"]).reset_index(drop=True)
    pa._atomic_csv(table, os.path.join(pa.TABLES, "tab_rq6_diversity_values.csv"))
    return scen, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runs_path = os.path.join(pa.TABLES, "rq6_diversity_runs.parquet")
    t0 = time.time()
    os.makedirs(pa.TABLES, exist_ok=True)
    if args.force or not pa.done(runs_path):
        parts = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for k, (df, sec) in enumerate(ex.map(scenario_task, SCENARIOS), 1):
                parts.append(df)
                log_line(LOG, f"diversity scenario {k}/{len(SCENARIOS)} {sec:.0f} s")
        pd.concat(parts, ignore_index=True).to_parquet(runs_path + ".tmp", index=False)
        os.replace(runs_path + ".tmp", runs_path)
    runs = pd.read_parquet(runs_path)
    scen, table = build_rq6(runs)
    log_line(LOG, f"diversity done {time.time() - t0:.0f} s")
    print(f"RQ6: {len(runs)} runs, {len(scen)} scenario rows, {len(table)} table rows; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
