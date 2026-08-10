# Parses results_original/**/*.json into long-format DataFrames.

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

ENSEMBLE_RE = re.compile(r"^([A-Za-z]+)_(bagging|rp|rs)_N(\d+)_F(\w+)_(mean|median)\.json$")
METRICS = ("MRE", "MAE", "MBRE", "MIBRE")


def _scan_scenarios(results_dir):
    for ds_entry in sorted(os.scandir(results_dir), key=lambda e: e.name):
        if not ds_entry.is_dir():
            continue
        for sz_entry in sorted(os.scandir(ds_entry.path), key=lambda e: e.name):
            if not sz_entry.is_dir():
                continue
            try:
                sample_size = int(sz_entry.name)
            except ValueError:
                continue
            yield ds_entry.name, sample_size, sz_entry.path


def _parse_scenario_dir(args):
    dataset, sample_size, dir_path, n_filter = args
    ens_rows, single_rows = [], []
    baseline_row = None

    for fname in os.listdir(dir_path):
        fpath = os.path.join(dir_path, fname)

        if fname == "baseline_single_metrics.json":
            with open(fpath) as f:
                d = json.load(f)
            baseline_row = {
                "dataset": dataset, "sample_size": sample_size,
                "MAEp0": float(d["MAEp0"]), "Sp0": float(d["Sp0"]),
                "Q5p0": float(d["Q5p0"]), "SA_5": float(d["SA_5"]),
            }
            continue

        if fname.endswith("_single_metrics.json"):
            learner = fname[: -len("_single_metrics.json")]
            with open(fpath) as f:
                entries = json.load(f)
            for entry in entries:
                for metric in METRICS:
                    vals = entry["Metrics"].get(metric)
                    if not vals:
                        continue
                    for run_idx, v in enumerate(vals):
                        single_rows.append({
                            "dataset": dataset, "sample_size": sample_size,
                            "base_learner": learner, "run": run_idx,
                            "metric": metric, "value": float(v),
                        })
            continue

        m = ENSEMBLE_RE.match(fname)
        if not m:
            continue
        learner, strategy, n, frac, combiner = m.groups()
        n = int(n)
        if n_filter is not None and n not in n_filter:
            continue
        with open(fpath) as f:
            d = json.load(f)
        for metric in METRICS:
            vals = d["Metrics"].get(metric)
            if not vals:
                continue
            for run_idx, v in enumerate(vals):
                ens_rows.append({
                    "dataset": dataset, "sample_size": sample_size,
                    "base_learner": learner, "strategy": strategy, "N": n,
                    "feature_frac": frac, "combiner": combiner,
                    "run": run_idx, "metric": metric, "value": float(v),
                })

    return ens_rows, single_rows, baseline_row


def load_all(results_dir, n_filter=(5, 10), n_jobs=1):
    n_filter = set(n_filter) if n_filter is not None else None
    tasks = [(ds, sz, path, n_filter) for ds, sz, path in _scan_scenarios(results_dir)]

    ens_rows, single_rows, baseline_rows = [], [], []

    if n_jobs and n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(_parse_scenario_dir, t) for t in tasks]
            for fut in as_completed(futures):
                e, s, b = fut.result()
                ens_rows.extend(e)
                single_rows.extend(s)
                if b is not None:
                    baseline_rows.append(b)
    else:
        for t in tasks:
            e, s, b = _parse_scenario_dir(t)
            ens_rows.extend(e)
            single_rows.extend(s)
            if b is not None:
                baseline_rows.append(b)

    df_ens = pd.DataFrame(ens_rows)
    df_single = pd.DataFrame(single_rows)
    df_baseline = pd.DataFrame(baseline_rows)
    return df_ens, df_single, df_baseline
