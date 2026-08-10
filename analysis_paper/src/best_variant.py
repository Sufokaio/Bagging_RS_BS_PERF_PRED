# Picks the best-performing ensemble variant per (base_learner, dataset, sample_size) scenario.

VARIANT_COLS = ["strategy", "N", "feature_frac", "combiner"]


def _agg_fn(sel_agg):
    if sel_agg not in ("mean", "median"):
        raise ValueError(f"sel_agg must be 'mean' or 'median', got {sel_agg!r}")
    return sel_agg


def select_best_ensembles(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_combiner(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "combiner"] + [
        c for c in VARIANT_COLS if c != "combiner"
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "combiner"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_baselearner_N(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "N"] + [
        c for c in VARIANT_COLS if c != "N"
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "N"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_strategy_N(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "strategy", "N"] + [
        c for c in VARIANT_COLS if c not in ("strategy", "N")
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "strategy", "N"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_strategy_combiner(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "strategy", "combiner"] + [
        c for c in VARIANT_COLS if c not in ("strategy", "combiner")
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "strategy", "combiner"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_strategy_feature_frac(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "strategy", "feature_frac"] + [
        c for c in VARIANT_COLS if c not in ("strategy", "feature_frac")
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "strategy", "feature_frac"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)


def select_best_per_strategy(df_ens, sel_metric="MRE", sel_agg="mean"):
    mdf = df_ens[df_ens["metric"] == sel_metric].copy()
    group_cols = ["base_learner", "dataset", "sample_size", "strategy"] + [
        c for c in VARIANT_COLS if c != "strategy"
    ]
    agg = (
        mdf.groupby(group_cols)["value"]
        .agg(_agg_fn(sel_agg))
        .reset_index()
        .rename(columns={"value": "_agg"})
    )
    idx = agg.groupby(["base_learner", "dataset", "sample_size", "strategy"])["_agg"].idxmin()
    best = agg.loc[idx, ["base_learner", "dataset", "sample_size"] + VARIANT_COLS]

    merged = df_ens.merge(
        best, on=["base_learner", "dataset", "sample_size"] + VARIANT_COLS
    )
    return merged.reset_index(drop=True)
