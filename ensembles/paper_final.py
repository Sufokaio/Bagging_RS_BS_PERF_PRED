# Writes the paper tables.
import argparse
import os
import time

import pandas as pd

from ensembles.common import ANALYSIS_DIR, log_line
from ensembles import paper_analysis as pa

SRC = os.path.join(ANALYSIS_DIR, "tables")
OUT = os.path.join(ANALYSIS_DIR, "paper_tables")
TABLES = os.path.join(OUT, "tables")
LOG = "paper_final.log"
RANK_FMT = "{:.2f}"
STEMS = ["tab01_rq1_learner", "tab02_rq1_counts", "tab03_rq1_learner_system", "tab04_rq1_counts_system",
         "tab05_rq3_N", "tab06_rq4_rule", "tab07_rq5_fraction", "tab08_rq6_diversity"]

RQ6_SETTINGS = ["BG", "RS75", "BS75"]
HEAT_SETTINGS = ["BG", "RS25", "RS50", "RS75", "BS25", "BS50", "BS75"]
AMBIGUITY = "Ambiguity (normalized)"
RQ6_MEASURES = [("err_corr", "Error corr."), ("member_vs_single", "Member/single MRE"),
                ("member_mre_spread", "Member MRE SD"), ("reduction_mean", AMBIGUITY)]


def src(name):
    return pd.read_csv(os.path.join(SRC, name), dtype={"level": str})


def times(text):
    return text.replace(" x ", r" $\times$ ")


def block_rows(v, blocks, block_key, first_col, block_label):
    rows, tex = [], []
    for b, block in enumerate(blocks):
        for i, L in enumerate(pa.LEARNER_ORDER):
            head = block_label(block) if i == 0 else ""
            row, trow = {first_col: head, "Learner": L}, [("\\midrule " if i == 0 and b else "") + head, L]
            for st in pa.COMPETITORS:
                r = v.loc[block_key(block, L, st)]
                row[st] = pa.pu.fmt_cell(r["mean"], r["std"], r["mean_sk_rank"], rank_fmt=RANK_FMT, latex=False)
                trow.append(pa.pu.fmt_cell(r["mean"], r["std"], r["mean_sk_rank"], rank_fmt=RANK_FMT, latex=True))
            rows.append(row)
            tex.append(trow)
    return pd.DataFrame(rows), tex


def build_rq1_learner():
    vals = src("rq1_learner_values.csv")
    lv = vals[vals["view"] == "learner"].set_index(["metric", "learner", "strategy"])
    display, tex = block_rows(lv, pa.METRICS, lambda m, L, st: (m, L, st), "Metric", lambda m: m)
    pa.write_table(display, tex, "tab01_rq1_learner",
                   "Each base learner against its BG, RS and BS ensembles, with the ensemble settings chosen on "
                   "validation data. Cells report the mean (standard deviation) of the test values over all runs of "
                   "the 40 scenarios (30 runs each), with the mean SK rank within the learner in subscript (1 = best "
                   "cluster). One SK test per learner, dataset, training sample size and evaluation metric over the "
                   "four models.", "rq1_learner", "llcccc")
    sv = vals[(vals["view"] == "system") & (vals["metric"] == "MRE")].set_index(["dataset", "learner", "strategy"])
    display, tex = block_rows(sv, pa.DATASET_ORDER, lambda d, L, st: (d, L, st), "System", lambda d: d.upper())
    pa.write_table(display, tex, "tab03_rq1_learner_system",
                   "Each base learner against its BG, RS and BS ensembles per system (MRE), with the ensemble settings "
                   "chosen on validation data. Cells report the mean (standard deviation) of the test MRE over the 150 "
                   "runs per system (5 training sample sizes, 30 runs each), with the mean SK rank over the 5 sizes in "
                   r"subscript. Same SK tests as Table~\ref{tab:rq1_learner}.", "rq1_learner_system", "llcccc")


COUNT_COLS = [("Single best", "single"), ("Single only", "single_only"), ("Any ensemble best", "ens"),
              ("Any ensemble only", "ens_only"), ("BG", "bg"), ("RS", "rs"), ("BS", "bs")]
COUNT_NOTE = ("Single: Best, the single learner is in the best cluster; Only, it is and no ensemble is. Any ensemble: "
              "Best, at least one of the three strategies is in the best cluster; Only, at least one is and the "
              "single learner is not. Ties count for both sides. In the best cluster: the strategy (BG, RS or BS) is "
              "in the best cluster.")


def build_rq1_counts():
    joint = src("rq1_counts_values.csv")
    jm = joint[joint["metric"] == "MRE"].set_index("group")
    groups = [("Single", 2), ("Any ensemble", 2), (pa.stacked("In the best", "cluster"), 3)]
    sub = ["Best", "Only", "Best", "Only"] + pa.STRATEGIES
    for first, keys, stem, label, caption in (
            ("Learner", pa.LEARNER_ORDER, "tab02_rq1_counts", "rq1_counts",
             "Number of scenarios in which the single learner and its ensembles reach the SK best cluster, per learner "
             "(of 40 scenarios each). One SK test (MRE) per learner and scenario over the single learner and its "
             f"three validation-chosen ensembles. {COUNT_NOTE}"),
            ("System", pa.DATASET_ORDER, "tab04_rq1_counts_system", "rq1_counts_system",
             r"Same columns and SK tests as Table~\ref{tab:rq1_counts}, per system (of 30 scenarios each: 6 learners "
             "x 5 sizes). One SK test (MRE) per learner and scenario over the single learner and its three "
             f"validation-chosen ensembles. {COUNT_NOTE}")):
        label_of = (lambda g: g.upper()) if first == "System" else (lambda g: g)
        rows = [{first: label_of(g), **{name: int(jm.loc[g, c]) for name, c in COUNT_COLS}} for g in keys]
        pa.write_grouped_table(pd.DataFrame(rows), groups, sub, stem, times(caption), label)


FACETED = [("P-N", "tab05_rq3_N", "rq3_N", "tab_rq3_N_mean_values.csv", "number of members N"),
           ("P-rule", "tab06_rq4_rule", "rq4_rule", "tab_rq4_rule_mean_values.csv", "combination rule"),
           ("P-fraction", "tab07_rq5_fraction", "rq5_fraction", "tab_rq5_fraction_mean_values.csv", "feature fraction")]


def build_faceted():
    for pool, stem, label, csv, what in FACETED:
        v = src(csv).set_index(["learner", "strategy", "level"])
        levels = pa.LEVELS[pool][1]
        strategies = ["RS", "BS"] if pool == "P-fraction" else pa.STRATEGIES
        rows, tex = [], []
        for L in pa.LEARNER_ORDER:
            for st in strategies:
                ranks = {lev: v.loc[(L, st, lev), "mean_sk_rank"] for lev in levels}
                low = min(ranks.values())
                row, trow = {"Model": f"{L} ({st})"}, [f"{L} ({st})"]
                for lev in levels:
                    val, rank = f"{v.loc[(L, st, lev), 'mean_mre']:.2f}", RANK_FMT.format(ranks[lev])
                    if abs(ranks[lev] - low) <= 1e-9:
                        row[pa.LEVEL_LABEL[lev]] = f"**{val} [{rank}]**"
                        trow.append(f"\\textbf{{{val}}}$_{{\\mathbf{{{rank}}}}}$")
                    else:
                        row[pa.LEVEL_LABEL[lev]] = f"{val} [{rank}]"
                        trow.append(f"{val}$_{{{rank}}}$")
                rows.append(row)
                tex.append(trow)
        pa.write_table(pd.DataFrame(rows), tex, stem,
                       f"Effect of the {what} within each base learner and strategy, with the settings chosen on "
                       "validation data. Cells report the mean test MRE across the 40 scenarios (mean of the 30 runs "
                       "per scenario), with the mean SK rank in subscript. One SK test per learner, strategy, dataset "
                       "and training sample size, comparing only the levels. Bold: the lowest mean SK rank in the row "
                       "(all tied cells are bold).", label)


def rq6_all():
    t = src("tab_rq6_diversity_values.csv")
    t["_l"] = t["learner"].map(pa.LEARNER_ORDER.index)
    t["_s"] = t["setting"].map(HEAT_SETTINGS.index)
    return t.sort_values(["_l", "_s"]).drop(columns=["_l", "_s"]).reset_index(drop=True)


def rq6_values():
    t = rq6_all()
    return t[t["setting"].isin(RQ6_SETTINGS)].reset_index(drop=True)


def build_rq6_table(t):
    display = pd.DataFrame([{"Model": f"{r['learner']} ({r['setting']})",
                             **{lab: f"{r[c]:.3f}" for c, lab in RQ6_MEASURES}} for _, r in t.iterrows()])
    tex = [[pa.tex_escape(x) for x in row] for row in display.values.tolist()]
    caption = ("Diversity and member accuracy of the N=10 ensembles on the test set, per base learner: BG, and RS and "
               "BS with the 75\\% feature fraction (RS75, BS75). RS and BS use the 75\\% fraction, which ranks "
               r"best in RQ5 (Table~\ref{tab:rq5_fraction}). The measures use all 10 members and do not depend on the combination "
               "rule. Each measure is computed per run, then the median is taken over the 30 runs per scenario and "
               "over the 40 scenarios. Error corr.: mean pairwise correlation of the member errors. Member/single "
               "MRE: mean member MRE over the single learner's MRE in the same run. Member MRE SD: standard deviation "
               "of the MRE across the 10 members. Ambiguity (normalized): the share of the members' average squared "
               "error removed by averaging them (Krogh--Vedelsby).")
    pa.write_table(display, tex, "tab08_rq6_diversity", caption, "rq6_diversity", "lcccc")


def outputs():
    return [os.path.join(TABLES, f"{stem}{x}") for stem in STEMS for x in (".tex", ".csv")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.force and pa.done(*outputs()):
        print("paper_final: all outputs exist (use --force to rebuild)")
        return
    pa.TABLES = TABLES
    os.makedirs(TABLES, exist_ok=True)
    t = rq6_values()
    for name, task in (("RQ1-2 tables", lambda: (build_rq1_learner(), build_rq1_counts())),
                       ("RQ3-5 tables", build_faceted),
                       ("RQ6 table", lambda: build_rq6_table(t))):
        t0 = time.time()
        task()
        log_line(LOG, f"paper_final {name} {time.time() - t0:.1f} s")
    print(f"paper_final: {len(outputs())} files in {OUT}")


if __name__ == "__main__":
    main()
