# Selects the ensemble settings on validation data.
import argparse
import os

import pandas as pd

from ensembles.common import ANALYSIS_DIR, SCENARIOS, load_json
from ensembles.members import FRACTIONS, fraction_label
from ensembles.metrics import METRICS, N_LIST, RULES
from ensembles.run_ensembles import LEARNERS, metrics_path

STRATEGY_ORDER = {"BG": 0, "RS": 1, "BS": 2}
FRACTION_ORDER = {"all": 0, "25": 1, "50": 2, "75": 3}
RULE_ORDER = {r: i for i, r in enumerate(RULES)}
POOLS = {
    "P-strategy": ["learner", "dataset", "size", "strategy"],
    "P-N": ["learner", "dataset", "size", "strategy", "N"],
    "P-rule": ["learner", "dataset", "size", "strategy", "rule"],
    "P-fraction": ["learner", "dataset", "size", "strategy", "fraction"],
}
CANDIDATE = ["strategy", "fraction", "N", "rule"]
FULL_RUN_LEARNERS = "SVR,RT,KRR,KNN,RF,HINNPerf"


def build_long_table(scenarios, learners=LEARNERS):
    rows = []
    for ds, s in scenarios:
        for L in learners:
            for st, fracs in FRACTIONS.items():
                for f in fracs:
                    path = metrics_path(ds, s, L, st, f)
                    if not os.path.exists(path):
                        continue
                    cands = load_json(path)["candidates"]
                    for n in N_LIST:
                        for rule in RULES:
                            c = cands[f"N{n}_{rule}"]
                            for stage in ("val", "test"):
                                for m in METRICS:
                                    for run, v in enumerate(c[stage][m]):
                                        rows.append((L, ds, s, st, fraction_label(f), n, rule, stage, m, run, v))
    return pd.DataFrame(rows, columns=["learner", "dataset", "size", "strategy", "fraction", "N", "rule",
                                       "stage", "metric", "run", "value"])


def candidate_summary(long):
    med = long.groupby(["learner", "dataset", "size"] + CANDIDATE + ["stage", "metric"])["value"].median()
    wide = med.unstack(["stage", "metric"])
    wide.columns = [f"{st}_{m}" for st, m in wide.columns]
    return wide.reset_index()


def select(summary, pool, stage="val"):
    keys = POOLS[pool]
    df = summary
    if pool == "P-fraction":
        df = df[df["strategy"].isin(["RS", "BS"])]
    df = df.assign(_s=df["strategy"].map(STRATEGY_ORDER), _f=df["fraction"].map(FRACTION_ORDER),
                   _r=df["rule"].map(RULE_ORDER))
    df = df.sort_values(keys + [f"{stage}_MRE", f"{stage}_MAE", "_s", "_f", "N", "_r"], kind="mergesort")
    first = df.groupby(keys, sort=True).head(1)
    top = df.groupby(keys)[[f"{stage}_MRE", f"{stage}_MAE"]].transform("first")
    tied = (df[f"{stage}_MRE"] == top[f"{stage}_MRE"]) & (df[f"{stage}_MAE"] == top[f"{stage}_MAE"])
    n_tied = tied.groupby([df[k] for k in keys]).sum().rename("n_tied_after_MAE").reset_index()
    out = first.drop(columns=["_s", "_f", "_r"]).merge(n_tied, on=keys)
    return out.reset_index(drop=True)


def write_tables(long, out_dir, stage="val"):
    os.makedirs(out_dir, exist_ok=True)
    summary = candidate_summary(long)
    tables = {}
    for pool in POOLS:
        t = select(summary, pool, stage)
        tmp = os.path.join(out_dir, f"{pool}.csv.tmp")
        t.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(out_dir, f"{pool}.csv"))
        tables[pool] = t
    return tables


def parse_scenarios(text):
    if text == "all":
        return SCENARIOS
    return [(x.split("/")[0], int(x.split("/")[1])) for x in text.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="all")
    parser.add_argument("--learners", default=FULL_RUN_LEARNERS)
    args = parser.parse_args()
    long = build_long_table(parse_scenarios(args.scenarios), args.learners.split(","))
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    tmp = os.path.join(ANALYSIS_DIR, "long_table.parquet.tmp")
    long.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(ANALYSIS_DIR, "long_table.parquet"))
    write_tables(long, os.path.join(ANALYSIS_DIR, "selection"), "val")
    print(f"{len(long)} rows; selection tables in analysis_ensembles/selection")


if __name__ == "__main__":
    main()
