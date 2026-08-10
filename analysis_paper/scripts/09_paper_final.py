# Builds the manuscript-ready tables/figures actually used in the paper, into paper_final/.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.best_variant import (select_best_per_strategy, select_best_per_strategy_N,
                               select_best_per_strategy_combiner, select_best_per_strategy_feature_frac)
from src.borda import run_sk_on_df, METRICS_EVAL
from src.plot_utils import fmt_cell, BASE_LEARNER_COLORS, SEQUENTIAL_CMAP, INK_PRIMARY, INK_SECONDARY

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "tables", "_cache")
OUT_TABLES = os.path.join(os.path.dirname(__file__), "..", "paper_final", "tables")
OUT_FIGURES = os.path.join(os.path.dirname(__file__), "..", "paper_final", "figures")

BASE_LEARNER_ORDER_TAB_C01 = ["HINNPerf", "RT", "KRR", "SVR"]
BASE_LEARNER_ORDER_LEGEND = ["HINNPerf", "KRR", "RT", "SVR"]

STRATEGY_ORDER = ["bagging", "rs", "rp"]
STRATEGY_ABBR = {"bagging": "BG", "rs": "RS", "rp": "BS"}
STRATEGY_FILE = {"bagging": "bagging", "rs": "rs", "rp": "bs"}
FRAC_LABEL = {"50pct": "50%", "sqrt": "√d"}

DATASET_ORDER = ["apache", "bdbc", "kanzi", "x264", "hipacc", "hsmgp", "dune", "lrzip"]
DS_UPPER = {d: d.upper() for d in DATASET_ORDER}

FS_AXIS = 12
FS_TICK = 11
FS_ANNOT_WIDE = 9.5
FS_ANNOT = 10.5
FS_LEGEND = 10.5
FS_CBAR = 11

FS_PANEL_AXIS = 11
FS_PANEL_TICK = 10
FS_PANEL_LEGEND = 9.5


def _mkdirs():
    os.makedirs(OUT_TABLES, exist_ok=True)
    os.makedirs(OUT_FIGURES, exist_ok=True)


def _save_pdf_png(fig, stem, tight=True):
    kwargs = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(os.path.join(OUT_FIGURES, f"{stem}.pdf"), **kwargs)
    fig.savefig(os.path.join(OUT_FIGURES, f"{stem}.png"), dpi=200, **kwargs)
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


def build_tab_c01(df_single, df_ens, sel_agg="median"):
    s = df_single.copy()
    s["competitor"] = s["base_learner"] + "_single"
    best = select_best_per_strategy(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    e = best.copy()
    e["competitor"] = e["base_learner"] + "_" + e["strategy"]
    cols = ["dataset", "sample_size", "metric", "competitor", "value", "run"]
    combined = pd.concat([s[cols], e[cols]], ignore_index=True)

    sk = run_sk_on_df(combined, group_col="competitor", metrics=METRICS_EVAL)
    rank_by_metric = sk.groupby(["competitor", "metric"])["sk_rank"].mean().unstack()

    def _iqr(v):
        return v.quantile(0.75) - v.quantile(0.25)
    stats_by_metric = combined.groupby(["competitor", "metric"])["value"].agg(["median", _iqr])
    stats_by_metric.columns = ["center", "spread"]

    strat_label = {"single": "Single", "bagging": "BG", "rs": "RS", "rp": "BS"}
    row_order = [(f"{bl}_{strat}", bl, strat)
                 for bl in BASE_LEARNER_ORDER_TAB_C01
                 for strat in ["single", "bagging", "rs", "rp"]]

    rows = []
    for comp, bl, strat in row_order:
        row = {"Model": f"{bl} ({strat_label[strat]})"}
        for metric in METRICS_EVAL:
            center_v = stats_by_metric.loc[(comp, metric), "center"]
            spread_v = stats_by_metric.loc[(comp, metric), "spread"]
            rank_v = rank_by_metric.loc[comp, metric]
            row[metric] = fmt_cell(center_v, spread_v, rank_v, latex=False)
            row[f"{metric}_tex"] = fmt_cell(center_v, spread_v, rank_v, latex=True)
        rows.append(row)
    out = pd.DataFrame(rows)

    display_cols = ["Model"] + METRICS_EVAL
    out[display_cols].to_csv(os.path.join(OUT_TABLES, "tab_c01.csv"), index=False)

    caption = (
        "Overall comparison of the four base learners and their BG, RS, and BS "
        "variants (16 models). Cells report the median (IQR) across all "
        "evaluation scenarios, with the mean SK rank in subscript. One SK test "
        "was performed per dataset, training sample size, and evaluation metric."
    )
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        r"\label{tab:c01}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        "Model & " + " & ".join(METRICS_EVAL) + r" \\",
        r"\midrule",
    ]
    for _, r in out.iterrows():
        cells = [r["Model"]] + [r[f"{m}_tex"] for m in METRICS_EVAL]
        tex_lines.append(" & ".join(cells) + r" \\")
    tex_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_TABLES, "tab_c01.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    print("  wrote tab_c01.csv / .tex")
    print(out[display_cols].to_string(index=False))
    return out


def build_fig_c28(df_single, df_ens, sel_agg="median"):
    best_per_strategy = select_best_per_strategy(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    sizes = df_single[["dataset", "sample_size"]].drop_duplicates().sort_values(["dataset", "sample_size"])
    sizes["s_idx"] = sizes.groupby("dataset").cumcount() + 1
    size_map = sizes.set_index(["dataset", "sample_size"])["s_idx"]
    single = df_single[df_single["metric"] == "MRE"]

    for strategy in STRATEGY_ORDER:
        strat = best_per_strategy[(best_per_strategy["strategy"] == strategy) & (best_per_strategy["metric"] == "MRE")]
        rows = []
        for bl in BASE_LEARNER_ORDER_LEGEND:
            s_bl = single[single["base_learner"] == bl]
            e_bl = strat[strat["base_learner"] == bl]
            s_c = s_bl.groupby(["dataset", "sample_size"])["value"].median().rename("s").reset_index()
            e_c = e_bl.groupby(["dataset", "sample_size"])["value"].median().rename("e").reset_index()
            m = s_c.merge(e_c, on=["dataset", "sample_size"])
            m["s_idx"] = m.set_index(["dataset", "sample_size"]).index.map(size_map)
            m["ens_win"] = (m["e"] < m["s"]).astype(int)
            for idx, grp in m.groupby("s_idx"):
                rows.append({"base_learner": bl, "s_idx": idx, "win_rate": grp["ens_win"].mean()})
        winrate_df = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(3.0, 3.4))
        for bl in BASE_LEARNER_ORDER_LEGEND:
            sub = winrate_df[winrate_df["base_learner"] == bl].sort_values("s_idx")
            ax.plot(sub["s_idx"], sub["win_rate"], marker="o", lw=1.8, ms=5,
                    color=BASE_LEARNER_COLORS[bl], label=bl)
        ax.axhline(0.5, color=INK_SECONDARY, lw=1, ls="--")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xticklabels(["S1", "S2", "S3", "S4", "S5"], fontsize=FS_PANEL_TICK)
        ax.set_xlabel("Training sample size", fontsize=FS_PANEL_AXIS)
        ax.tick_params(axis="y", labelsize=FS_PANEL_TICK)
        ax.set_ylim(-0.05, 1.05)
        if strategy == "bagging":
            ax.set_ylabel("Win rate over single learner", fontsize=FS_PANEL_AXIS)
        if strategy == "rp":
            ax.legend(fontsize=FS_PANEL_LEGEND, loc="upper left", title="Base learner", title_fontsize=FS_PANEL_LEGEND)
        fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.17)
        _save_pdf_png(fig, f"C28_{STRATEGY_FILE[strategy]}", tight=False)


def build_fig_c26(df_single, df_ens, sel_agg="median"):
    best = select_best_per_strategy(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    s_mre = df_single[df_single["metric"] == "MRE"].groupby(["dataset", "base_learner"])["value"].agg("median").rename("single_mre")
    e_mre = best[best["metric"] == "MRE"].groupby(["dataset", "base_learner", "strategy"])["value"].agg("median").rename("strategy_mre")
    m = e_mre.reset_index().merge(s_mre.reset_index(), on=["dataset", "base_learner"])
    m["ratio"] = m["strategy_mre"] / m["single_mre"]

    x_all, y_all = np.log10(m["single_mre"].values), np.log10(m["ratio"].values)
    x_pad = 0.06 * (x_all.max() - x_all.min())
    y_pad = 0.06 * (y_all.max() - y_all.min())
    xlim = (10 ** (x_all.min() - x_pad), 10 ** (x_all.max() + x_pad))
    ylim = (10 ** (y_all.min() - y_pad), 10 ** (y_all.max() + y_pad))

    for strategy in STRATEGY_ORDER:
        sub = m[m["strategy"] == strategy]
        fig, ax = plt.subplots(figsize=(3.0, 3.6))
        for bl in BASE_LEARNER_ORDER_LEGEND:
            bsub = sub[sub["base_learner"] == bl]
            ax.scatter(bsub["single_mre"], bsub["ratio"], s=32, alpha=0.85,
                       color=BASE_LEARNER_COLORS[bl], label=bl, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.axhline(1, color="#c3c2b7", lw=1)
        ax.set_xlabel("Single learner MRE", fontsize=FS_PANEL_AXIS)
        ax.tick_params(labelsize=FS_PANEL_TICK)
        if strategy == "bagging":
            ax.set_ylabel("Ensemble / Single MRE ratio", fontsize=FS_PANEL_AXIS)
        if strategy == "rp":
            ax.legend(fontsize=FS_PANEL_LEGEND, title="Base learner", title_fontsize=FS_PANEL_LEGEND, loc="best")
        fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.15)
        _save_pdf_png(fig, f"C26_{STRATEGY_FILE[strategy]}", tight=False)


def build_fig_c02c03mega(df_single, df_ens, sel_agg="median"):
    best_per_strategy = select_best_per_strategy(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    s = df_single[df_single["metric"] == "MRE"].copy()
    s["competitor"] = s["base_learner"] + "_single"
    e = best_per_strategy[best_per_strategy["metric"] == "MRE"].copy()
    e["competitor"] = e["base_learner"] + "_" + e["strategy"]
    cols = ["dataset", "sample_size", "metric", "competitor", "value", "run"]
    combined = pd.concat([s[cols], e[cols]], ignore_index=True)

    sk = run_sk_on_df(combined, group_col="competitor", metrics=["MRE"])
    val_per_scenario = combined.groupby(["dataset", "sample_size", "competitor"])["value"].agg("median").reset_index()
    merged = sk.merge(val_per_scenario, on=["dataset", "sample_size", "competitor"])

    per_ds = merged.groupby(["dataset", "competitor"]).agg(v=("value", "median"), r=("sk_rank", "mean")).reset_index()

    order = [f"{bl}_{strat}" for bl in BASE_LEARNER_ORDER_TAB_C01 for strat in ["single", "bagging", "rs", "rp"]]
    order = [c for c in order if c in per_ds["competitor"].unique()]

    pv_v = per_ds.pivot(index="competitor", columns="dataset", values="v").reindex(index=order, columns=DATASET_ORDER)
    pv_r = per_ds.pivot(index="competitor", columns="dataset", values="r").reindex(index=order, columns=DATASET_ORDER)

    label_map = {}
    for comp in order:
        bl, strat = comp.split("_", 1)
        abbr = "Single" if strat == "single" else STRATEGY_ABBR[strat]
        label_map[comp] = f"{bl} ({abbr})"

    n_ranks = int(np.nanmax(pv_r.values))
    fig, ax = plt.subplots(figsize=(9.5, max(6.5, 0.42 * len(order) + 1.8)))
    im = ax.imshow(pv_r.values.astype(float), cmap=SEQUENTIAL_CMAP, vmin=0.5, vmax=n_ranks + 0.5, aspect="auto")
    ax.set_xticks(range(len(DATASET_ORDER)))
    ax.set_xticklabels([DS_UPPER[d] for d in DATASET_ORDER], rotation=38, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label_map[c] for c in order], fontsize=FS_ANNOT)
    for i in range(pv_r.shape[0]):
        for j in range(pv_r.shape[1]):
            v, r = pv_v.values[i, j], pv_r.values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.1f}\n({r:.1f})", ha="center", va="center", fontsize=FS_ANNOT_WIDE, color=INK_PRIMARY)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Mean SK rank", fontsize=FS_CBAR)
    cbar.ax.tick_params(labelsize=FS_TICK - 1)
    _save_pdf_png(fig, "C02C03_mega")


def _mega_heatmap(labeled_df, label_fn, stem, order):
    sk = run_sk_on_df(labeled_df, group_col="competitor", metrics=["MRE"])
    val_per_scenario = labeled_df[labeled_df["metric"] == "MRE"].groupby(
        ["dataset", "sample_size", "competitor"])["value"].agg("median").reset_index()
    merged = sk.merge(val_per_scenario, on=["dataset", "sample_size", "competitor"])
    per_ds = merged.groupby(["dataset", "competitor"]).agg(v=("value", "median"), r=("sk_rank", "mean")).reset_index()
    order = [c for c in order if c in per_ds["competitor"].unique()]

    pv_v = per_ds.pivot(index="competitor", columns="dataset", values="v").reindex(index=order, columns=DATASET_ORDER)
    pv_r = per_ds.pivot(index="competitor", columns="dataset", values="r").reindex(index=order, columns=DATASET_ORDER)

    n_ranks = int(np.nanmax(pv_r.values))
    fig, ax = plt.subplots(figsize=(9.5, max(6.5, 0.38 * len(order) + 1.8)))
    im = ax.imshow(pv_r.values.astype(float), cmap=SEQUENTIAL_CMAP, vmin=0.5, vmax=n_ranks + 0.5, aspect="auto")
    ax.set_xticks(range(len(DATASET_ORDER)))
    ax.set_xticklabels([DS_UPPER[d] for d in DATASET_ORDER], rotation=38, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label_fn(c) for c in order], fontsize=FS_ANNOT - 0.5)
    for i in range(pv_r.shape[0]):
        for j in range(pv_r.shape[1]):
            v, r = pv_v.values[i, j], pv_r.values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.1f}\n({r:.1f})", ha="center", va="center", fontsize=FS_ANNOT_WIDE - 1, color=INK_PRIMARY)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Mean SK rank", fontsize=FS_CBAR)
    cbar.ax.tick_params(labelsize=FS_TICK - 1)
    _save_pdf_png(fig, stem)


def build_fig_c12(df_ens, sel_agg="median"):
    best = select_best_per_strategy_N(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    e = best.copy()
    e["competitor"] = e["base_learner"] + "_" + e["strategy"] + "_N" + e["N"].astype(str)

    def label_fn(comp):
        bl, strat, n = comp.split("_")
        return f"{bl} ({STRATEGY_ABBR[strat]}, N={n[1:]})"

    order = [f"{bl}_{strat}_N{n}" for bl in BASE_LEARNER_ORDER_TAB_C01
             for strat in STRATEGY_ORDER for n in (5, 10)]
    _mega_heatmap(e, label_fn, "C12_by_strategy_N_mega", order)


def build_fig_c07(df_ens, sel_agg="median"):
    best = select_best_per_strategy_combiner(df_ens, sel_metric="MRE", sel_agg=sel_agg)
    e = best.copy()
    e["competitor"] = e["base_learner"] + "_" + e["strategy"] + "_" + e["combiner"]

    def label_fn(comp):
        bl, strat, comb = comp.split("_")
        return f"{bl} ({STRATEGY_ABBR[strat]}, {comb.capitalize()})"

    order = [f"{bl}_{strat}_{comb}" for bl in BASE_LEARNER_ORDER_TAB_C01
             for strat in STRATEGY_ORDER for comb in ("mean", "median")]
    _mega_heatmap(e, label_fn, "C07_by_strategy_combiner_mega", order)


def build_fig_c13(df_ens, sel_agg="median"):
    df_rsrp = df_ens[df_ens["strategy"].isin(["rs", "rp"])]
    best = select_best_per_strategy_feature_frac(df_rsrp, sel_metric="MRE", sel_agg=sel_agg)
    e = best.copy()
    e["competitor"] = e["base_learner"] + "_" + e["strategy"] + "_" + e["feature_frac"]

    def label_fn(comp):
        bl, strat, frac = comp.split("_")
        return f"{bl} ({STRATEGY_ABBR[strat]}, {FRAC_LABEL[frac]})"

    order = [f"{bl}_{strat}_{frac}" for bl in BASE_LEARNER_ORDER_TAB_C01
             for strat in ("rs", "rp") for frac in ("50pct", "sqrt")]
    _mega_heatmap(e, label_fn, "C13_by_strategy_frac_mega", order)


def main():
    _mkdirs()
    df_ens = pd.read_parquet(os.path.join(CACHE_DIR, "ensembles.parquet"))
    df_single = pd.read_parquet(os.path.join(CACHE_DIR, "singles.parquet"))
    print(f"Loaded ensembles={len(df_ens):,} singles={len(df_single):,}")

    print("\n[tab:c01] Global leaderboard, manuscript-ready ...")
    build_tab_c01(df_single, df_ens)

    print("\n[fig:c28] Win-rate by strategy, 3 panels (bagging/rs/bs) ...")
    build_fig_c28(df_single, df_ens)

    print("\n[fig:c26] Dominant-feature-loss, best-selected, 3 panels ...")
    build_fig_c26(df_single, df_ens)

    print("\n[fig:c02c03mega] Global heatmap by dataset ...")
    build_fig_c02c03mega(df_single, df_ens)

    print("\n[fig:c12strategyN] N mega heatmap ...")
    build_fig_c12(df_ens)

    print("\n[fig:c07strategycombiner] combiner mega heatmap ...")
    build_fig_c07(df_ens)

    print("\n[fig:c13strategyfrac] feature_frac mega heatmap ...")
    build_fig_c13(df_ens)

    print(f"\nWrote tables to {OUT_TABLES}, figures to {OUT_FIGURES}")


if __name__ == "__main__":
    main()
