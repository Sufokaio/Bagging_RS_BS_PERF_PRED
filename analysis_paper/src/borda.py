# Scott-Knott + Borda count over long-format result DataFrames.

import pandas as pd

from .stats import scott_knott

METRICS_EVAL = ["MRE", "MAE", "MBRE", "MIBRE"]

SK_KWARGS = {"a12_threshold": 0.60, "conf": 0.01, "seed": 42}


def run_sk_on_df(df, group_col, metrics=None, sk_kwargs=None,
                  extra_group_cols=("dataset", "sample_size")):
    if metrics is None:
        metrics = METRICS_EVAL
    if sk_kwargs is None:
        sk_kwargs = SK_KWARGS

    rows = []
    for metric in metrics:
        sub_m = df[df["metric"] == metric]
        for key, grp in sub_m.groupby(list(extra_group_cols)):
            if not isinstance(key, tuple):
                key = (key,)
            results_dict = {
                name: group["value"].tolist()
                for name, group in grp.groupby(group_col)
            }
            if not results_dict:
                continue
            base_row = dict(zip(extra_group_cols, key))
            if len(results_dict) == 1:
                for name in results_dict:
                    rows.append({**base_row, "metric": metric, group_col: name, "sk_rank": 1})
                continue
            try:
                sk_result = scott_knott([(n, v) for n, v in results_dict.items()], **sk_kwargs)
                for rank, name, *_ in sk_result:
                    rows.append({**base_row, "metric": metric, group_col: name, "sk_rank": int(rank)})
            except Exception:
                for name in results_dict:
                    rows.append({**base_row, "metric": metric, group_col: name, "sk_rank": 1})
    return pd.DataFrame(rows)


def compute_borda_global(sk_df, group_col, metrics=None):
    if metrics is None:
        metrics = METRICS_EVAL
    sub = sk_df[sk_df["metric"].isin(metrics)]

    borda_per_metric = (
        sub.groupby(["metric", group_col])["sk_rank"]
        .sum().reset_index().rename(columns={"sk_rank": "borda_total"})
    )
    borda_global = (
        sub.groupby(group_col)["sk_rank"]
        .sum().reset_index().rename(columns={"sk_rank": "borda_total_all"})
        .sort_values("borda_total_all").reset_index(drop=True)
    )
    borda_global["borda_rank"] = range(1, len(borda_global) + 1)
    return borda_per_metric, borda_global


def run_sk_faceted(df, group_col, facet_col, metrics=None, sk_kwargs=None,
                    extra_group_cols=("dataset", "sample_size")):
    frames = []
    for facet_val, grp in df.groupby(facet_col):
        sk = run_sk_on_df(grp, group_col=group_col, metrics=metrics,
                           sk_kwargs=sk_kwargs, extra_group_cols=extra_group_cols)
        sk[facet_col] = facet_val
        frames.append(sk)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_borda_per_dataset(sk_df, group_col, metrics=None):
    if metrics is None:
        metrics = METRICS_EVAL
    sub = sk_df[sk_df["metric"].isin(metrics)]
    borda = (
        sub.groupby(["dataset", group_col])["sk_rank"]
        .sum().reset_index().rename(columns={"sk_rank": "borda_total"})
    )
    borda["borda_rank"] = borda.groupby("dataset")["borda_total"].rank(method="min").astype(int)
    return borda
