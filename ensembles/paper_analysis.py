# Scott-Knott tests and values of the paper tables.
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ensembles.common import REPO_ROOT, ANALYSIS_DIR, SCENARIOS, scenario_dir, load_json, rank1_entry, log_line
from ensembles.run_ensembles import SINGLE_FILES

sys.path.insert(0, os.path.join(REPO_ROOT, "analysis_paper"))
import src.borda as borda
import src.plot_utils as pu


TABLES = os.path.join(ANALYSIS_DIR, "tables")
SK_DIR = os.path.join(TABLES, "_sk")
SELECTION = os.path.join(ANALYSIS_DIR, "selection")
LOG = "paper_analysis.log"

METRICS = list(borda.METRICS_EVAL)
LEARNER_ORDER = ["HINNPerf", "RT", "KRR", "SVR", "KNN", "RF"]
STRATEGIES = ["BG", "RS", "BS"]
DATASET_ORDER = ["apache", "bdbc", "kanzi", "x264", "hipacc", "hsmgp", "dune", "lrzip"]
CANDIDATE_KEYS = ["learner", "dataset", "size", "strategy", "fraction", "N", "rule"]
LEVELS = {"P-N": ("N", ["5", "10"]), "P-rule": ("rule", ["mean", "median", "trimmed"]),
          "P-fraction": ("fraction", ["25", "50", "75"])}
LEVEL_LABEL = {"5": "N=5", "10": "N=10", "mean": "Mean", "median": "Median", "trimmed": "Trimmed",
               "25": "25%", "50": "50%", "75": "75%"}


_SCOTT_KNOTT = borda.scott_knott
_SK_LOG = {"calls": 0, "kwargs_differ": 0, "errors": []}


def _counted_scott_knott(groups, **kwargs):
    _SK_LOG["calls"] += 1
    if kwargs != borda.SK_KWARGS:
        _SK_LOG["kwargs_differ"] += 1
    try:
        return _SCOTT_KNOTT(groups, **kwargs)
    except Exception as exc:
        _SK_LOG["errors"].append(repr(exc))
        raise


borda.scott_knott = _counted_scott_knott


def single_file(L):
    return SINGLE_FILES[L]


def load_singles():
    rows = []
    for ds, s in SCENARIOS:
        for L in LEARNER_ORDER:
            path = os.path.join(scenario_dir(ds, s), single_file(L))
            entry = rank1_entry(load_json(path), path)
            for m in METRICS:
                vals = entry["Metrics"][m]
                if len(vals) != 30:
                    raise ValueError(f"{path}: {m} has {len(vals)} runs")
                rows += [(L, ds, s, m, r, float(v)) for r, v in enumerate(vals)]
    return pd.DataFrame(rows, columns=["learner", "dataset", "size", "metric", "run", "value"])


def load_selection(pool):
    return pd.read_csv(os.path.join(SELECTION, f"{pool}.csv"), dtype={"fraction": str})


def chosen_rows(long_test, pool):
    sel = load_selection(pool)[CANDIDATE_KEYS]
    return long_test.merge(sel, on=CANDIDATE_KEYS, how="inner")


def build_inputs(long_test, singles):
    inputs = {}
    e = chosen_rows(long_test, "P-strategy")
    e = e.assign(competitor=e["learner"] + "_" + e["strategy"])
    s = singles.assign(strategy="Single", fraction="", N=0, rule="", competitor=singles["learner"] + "_Single")
    inputs["P-strategy"] = pd.concat([e, s], ignore_index=True)
    for pool, (col, _) in LEVELS.items():
        e = chosen_rows(long_test, pool)
        level = e[col].astype(str)
        prefix = {"P-N": "N", "P-rule": "", "P-fraction": "F"}[pool]
        e = e.assign(facet=e["learner"] + "_" + e["strategy"], level=level,
                     competitor=e["learner"] + "_" + e["strategy"] + "_" + prefix + level)
        inputs[pool] = e
    return inputs


def _sk_task(task):
    job, ds, s, df, group_col, metrics, facet_col = task
    _SK_LOG.update(calls=0, kwargs_differ=0, errors=[])
    t0 = time.time()
    single_groups = 0
    frames = []
    if job == "RQ1-counts":
        for L, sub in df.groupby("learner"):
            sub = sub.rename(columns={"size": "sample_size"})
            for m in metrics:
                if sub[sub["metric"] == m]["competitor"].nunique() < 2:
                    single_groups += 1
            frames.append(borda.run_sk_on_df(sub, group_col="competitor", metrics=metrics).assign(learner=L))
        df_sk = pd.concat(frames, ignore_index=True)
    else:
        sub = df.rename(columns={"size": "sample_size"})
        for m in metrics:
            sub_m = sub[sub["metric"] == m]
            groups = [g for _, g in sub_m.groupby(facet_col)] if facet_col else [sub_m]
            single_groups += sum(g[group_col].nunique() < 2 for g in groups)
        if facet_col:
            df_sk = borda.run_sk_faceted(sub, group_col=group_col, facet_col=facet_col, metrics=metrics)
        else:
            df_sk = borda.run_sk_on_df(sub, group_col=group_col, metrics=metrics)
    info = {"job": job, "dataset": ds, "size": s, "calls": _SK_LOG["calls"],
            "kwargs_differ": _SK_LOG["kwargs_differ"], "errors": len(_SK_LOG["errors"]),
            "error_text": " | ".join(_SK_LOG["errors"])[:500], "single_groups": single_groups,
            "seconds": round(time.time() - t0, 2)}
    return job, df_sk, info


def sk_jobs(inputs):
    jobs = {"RQ1-counts": (inputs["P-strategy"], "competitor", METRICS, None)}
    for pool in LEVELS:
        jobs[f"{pool}-faceted"] = (inputs[pool], "level", ["MRE"], "facet")
    return jobs


def run_sk(inputs, workers, force=False):
    os.makedirs(SK_DIR, exist_ok=True)
    jobs = sk_jobs(inputs)
    todo = [j for j in jobs if force or not os.path.exists(os.path.join(SK_DIR, f"{j}.parquet"))]
    tasks = []
    for j in todo:
        df, group_col, metrics, facet = jobs[j]
        cols = ["learner", "strategy", "dataset", "size", "metric", "run", "value", "competitor"]
        if facet:
            cols += ["facet", "level"]
        for ds, s in SCENARIOS:
            sub = df[(df["dataset"] == ds) & (df["size"] == s)][cols]
            tasks.append((j, ds, s, sub, group_col, metrics, facet))
    if not tasks:
        return
    t0 = time.time()
    results = {j: [] for j in todo}
    infos = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (job, df_sk, info) in enumerate(ex.map(_sk_task, tasks, chunksize=2), 1):
            results[job].append(df_sk)
            infos.append(info)
            if k % 40 == 0:
                log_line(LOG, f"SK {k}/{len(tasks)} tasks, {time.time() - t0:.0f} s")
    for j in todo:
        out = pd.concat(results[j], ignore_index=True)
        tmp = os.path.join(SK_DIR, f"{j}.parquet.tmp")
        out.to_parquet(tmp, index=False)
        os.replace(tmp, os.path.join(SK_DIR, f"{j}.parquet"))
    info_path = os.path.join(SK_DIR, "sk_calls.csv")
    old = pd.read_csv(info_path) if os.path.exists(info_path) else pd.DataFrame()
    if len(old):
        old = old[~old["job"].isin(todo)]
    new = pd.concat([old, pd.DataFrame(infos)], ignore_index=True)
    new.to_csv(info_path + ".tmp", index=False)
    os.replace(info_path + ".tmp", info_path)
    log_line(LOG, f"SK done: {len(tasks)} tasks, {new['calls'].sum()} calls, {time.time() - t0:.0f} s")


def load_sk(job):
    return pd.read_parquet(os.path.join(SK_DIR, f"{job}.parquet"))


def fallback_summary():
    info = pd.read_csv(os.path.join(SK_DIR, "sk_calls.csv"))
    return info, int(info["errors"].sum()), int(info["single_groups"].sum())


def _atomic_csv(df, path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path + ".tmp", index=False, **kw)
    os.replace(path + ".tmp", path)


def tex_escape(text):
    return str(text).replace("%", r"\%").replace("_", r"\_").replace("<=", r"$\leq$")


def write_table(display, tex_cells, path_stem, caption, label, colfmt=None):
    _atomic_csv(display, os.path.join(TABLES, f"{path_stem}.csv"))
    cols = list(display.columns)
    colfmt = colfmt or ("l" * 1 + "c" * (len(cols) - 1))
    lines = [r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}",
             r"\resizebox{\columnwidth}{!}{%", f"\\begin{{tabular}}{{{colfmt}}}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for row in tex_cells:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    path = os.path.join(TABLES, f"{path_stem}.tex")
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(path + ".tmp", path)


def done(*paths):
    return all(os.path.exists(p) for p in paths)


def stacked(*words):
    return r"\begin{tabular}[t]{@{}c@{}}" + r"\\".join(words) + r"\end{tabular}"


def write_grouped_table(display, groups, sublabels, path_stem, caption, label):
    _atomic_csv(display, os.path.join(TABLES, f"{path_stem}.csv"))
    top = [tex_escape(display.columns[0])] + [f"\\multicolumn{{{k}}}{{c}}{{{g}}}" for g, k in groups]
    rules, c = [], 2
    for _, k in groups:
        rules.append(f"\\cmidrule(lr){{{c}-{c + k - 1}}}")
        c += k
    lines = [r"\begin{table}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}",
             r"\resizebox{\columnwidth}{!}{%", f"\\begin{{tabular}}{{l{'c' * (len(display.columns) - 1)}}}",
             r"\toprule", " & ".join(top) + r" \\", "".join(rules), " & " + " & ".join(sublabels) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(x) for x in row) + r" \\" for row in display.astype(str).values.tolist()]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    path = os.path.join(TABLES, f"{path_stem}.tex")
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(path + ".tmp", path)


def rq1_top_flags():
    sk = load_sk("RQ1-counts")
    sk["strategy"] = sk["competitor"].str.split("_", n=1).str[1]
    f = sk.assign(top=sk["sk_rank"] == 1).pivot(index=["learner", "dataset", "sample_size", "metric"],
                                                 columns="strategy", values="top").reset_index()
    f[["Single"] + STRATEGIES] = f[["Single"] + STRATEGIES].astype(bool)
    f["ens"] = f[STRATEGIES].any(axis=1)
    f["single_only"] = f["Single"] & ~f["ens"]
    f["ens_only"] = f["ens"] & ~f["Single"]
    for st in STRATEGIES:
        f[f"{st}_only"] = f[st] & ~f[[c for c in ["Single"] + STRATEGIES if c != st]].any(axis=1)
    return f


def _count(f, by, cols):
    g = f.groupby(by)
    out = g[cols].sum().astype(int)
    out.insert(0, "n", g.size())
    return out.reset_index()


def rq1_counts():
    cols = ["Single", "single_only", "ens", "ens_only"]
    f = rq1_top_flags()
    joint = []
    for view, by in (("learner", "learner"), ("system", "dataset"), ("all", None)):
        jf = f.assign(group="All") if by is None else f.assign(group=f[by])
        joint.append(_count(jf, ["group", "metric"], cols + STRATEGIES + [f"{st}_only" for st in STRATEGIES])
                     .assign(view=view))
    joint = pd.concat(joint, ignore_index=True)
    joint.columns = [c.lower() for c in joint.columns]
    assert ((joint["single_only"] + joint["ens"]) == joint["n"]).all()
    assert ((joint["ens_only"] + joint["single"]) == joint["n"]).all()
    return joint


def build_rq1_counts(inputs, force):
    csv = os.path.join(TABLES, "rq1_counts_values.csv")
    if not force and done(csv):
        return
    joint = rq1_counts()
    order = ["learner", "system", "all"]
    joint = joint.sort_values(["view", "group", "metric"], key=lambda s: s.map(order.index) if s.name == "view" else s)
    _atomic_csv(joint, csv)


COMPETITORS = ["Single"] + STRATEGIES


def summarize(df, by):
    g = df.groupby(by)["value"]
    out = g.agg(median="median", mean="mean", std="std")
    out["iqr"] = g.quantile(0.75) - g.quantile(0.25)
    return out.reset_index()


def rq1_learner_values(inputs):
    df, sk = inputs["P-strategy"], load_sk("RQ1-counts")
    sk = sk.assign(strategy=sk["competitor"].str.split("_", n=1).str[1])
    frames = []
    for view, extra in (("learner", []), ("system", ["dataset"])):
        keys = ["learner", "strategy", "metric"] + extra
        r = sk.groupby(keys)["sk_rank"].mean().rename("mean_sk_rank").reset_index()
        m = summarize(df, keys).merge(r, on=keys, validate="1:1")
        frames.append(m.assign(view=view) if extra else m.assign(view=view, dataset="all"))
    cols = ["view", "learner", "dataset", "strategy", "metric", "median", "iqr", "mean", "std", "mean_sk_rank"]
    return pd.concat(frames, ignore_index=True)[cols]


def build_rq1_learner(inputs, force):
    csv = os.path.join(TABLES, "rq1_learner_values.csv")
    if not force and done(csv):
        return
    _atomic_csv(rq1_learner_values(inputs), csv)


FACETED = {"P-N": "tab_rq3_N_mean_values", "P-rule": "tab_rq4_rule_mean_values",
           "P-fraction": "tab_rq5_fraction_mean_values"}


def build_faceted(inputs, force):
    for pool, (col, levels) in LEVELS.items():
        csv = os.path.join(TABLES, f"{FACETED[pool]}.csv")
        if not force and done(csv):
            continue
        sk = load_sk(f"{pool}-faceted")
        df = inputs[pool]
        scen = df[df["metric"] == "MRE"].groupby(["facet", "level", "dataset", "size"])["value"].agg("mean")
        v = scen.groupby(["facet", "level"]).agg("mean")
        r = sk.groupby(["facet", "level"])["sk_rank"].mean()
        strategies = ["RS", "BS"] if pool == "P-fraction" else STRATEGIES
        vals = []
        for L in LEARNER_ORDER:
            for st in strategies:
                fct = f"{L}_{st}"
                for lev in levels:
                    vals.append({"learner": L, "strategy": st, "level": lev, "mean_mre": v[(fct, lev)],
                                 "mean_sk_rank": r[(fct, lev)]})
        _atomic_csv(pd.DataFrame(vals), csv)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    log_line(LOG, "start")
    long = pd.read_parquet(os.path.join(ANALYSIS_DIR, "long_table.parquet"))
    long_test = long[long["stage"] == "test"].drop(columns="stage")
    singles = load_singles()
    inputs = build_inputs(long_test, singles)
    os.makedirs(SK_DIR, exist_ok=True)
    for name, df in inputs.items():
        df.to_parquet(os.path.join(SK_DIR, f"input_{name}.parquet"), index=False)
    run_sk(inputs, args.workers, args.force)
    info, n_err, n_single = fallback_summary()
    print(f"Scott-Knott: {info['calls'].sum()} calls, {n_err} fallbacks, {n_single} single-competitor groups")
    if n_err or n_single:
        bad = info[(info["errors"] > 0) | (info["single_groups"] > 0)]
        print(bad.to_string(index=False))
        log_line(LOG, "stopped: Scott-Knott fallbacks found")
        sys.exit(1)
    os.makedirs(TABLES, exist_ok=True)
    for build in (build_rq1_counts, build_rq1_learner, build_faceted):
        t1 = time.time()
        build(inputs, args.force)
        log_line(LOG, f"{build.__name__} {time.time() - t1:.1f} s")
    log_line(LOG, f"done {time.time() - t0:.0f} s")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
