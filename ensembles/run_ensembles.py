# Trains the BG, RS and BS members and evaluates every candidate ensemble.
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

from ensembles.common import (REPO_ROOT, SIZES, SCENARIOS, NUM_RUNS, scenario_dir, load_xy, load_json, rank1_entry,
                         atomic_write_json, git_commit, log_line)
from ensembles.members import (MAX_N, FRACTIONS, STRATEGIES, STRATEGY_ID, SKLEARN_LEARNERS, fraction_label,
                          fold_labels, run_members)
from ensembles.metrics import METRICS, RULES, N_LIST, compute_metrics, combine, candidate_name

LEARNERS = ["SVR", "RT", "KRR", "KNN", "RF", "HINNPerf", "DeepPerf"]
SINGLE_FILES = {L: f"{L}_single_metrics.json" for L in ("SVR", "RT", "KRR", "KNN", "RF", "HINNPerf")}
CODE_FILES = ["ensembles/members.py", "ensembles/run_ensembles.py", "ensembles/metrics.py", "ensembles/common.py"]
LOG = "run_ensembles.log"


def task_name(learner, strategy, fraction):
    return f"{learner}_{strategy}_F{fraction_label(fraction)}"


def npz_path(ds, s, learner, strategy, fraction):
    return os.path.join(scenario_dir(ds, s), task_name(learner, strategy, fraction) + "_members.npz")


def metrics_path(ds, s, learner, strategy, fraction):
    return os.path.join(scenario_dir(ds, s), task_name(learner, strategy, fraction) + "_metrics.json")


def ckpt_dir(ds, s, learner, strategy, fraction):
    return os.path.join(scenario_dir(ds, s), "_ckpt", task_name(learner, strategy, fraction))


def params_path(ds, s):
    return os.path.join(scenario_dir(ds, s), "rank1_params.json")


def write_params(ds, s):
    path = params_path(ds, s)
    if os.path.exists(path):
        return
    sdir = scenario_dir(ds, s)
    params = {}
    for L, name in SINGLE_FILES.items():
        entries = load_json(os.path.join(sdir, name))
        params[L] = rank1_entry(entries, f"{ds}/{s}/{name}")["Params"]
    atomic_write_json(path, params)


def code_version():
    h = hashlib.sha256()
    for rel in CODE_FILES:
        with open(os.path.join(REPO_ROOT, rel), "rb") as f:
            h.update(f.read())
    return {"git_commit": git_commit(REPO_ROOT), "code_sha256": h.hexdigest()[:16]}


def library_versions():
    import sklearn
    versions = {"numpy": np.__version__, "sklearn": sklearn.__version__, "python": sys.version.split()[0]}
    if "tensorflow" in sys.modules:
        versions["tensorflow"] = sys.modules["tensorflow"].__version__
    return versions


def load_data(learner, ds):
    X, y = load_xy(ds)
    whole = None
    if learner == "HINNPerf":
        whole = np.genfromtxt(os.path.join(REPO_ROOT, "data", f"{ds}.csv"), delimiter=",", skip_header=1)
    return X, y, whole


def candidate_metrics(member_pred, y, rows):
    out = {}
    for n in N_LIST:
        for rule in RULES:
            pred = combine(member_pred[:n][:, rows], rule)
            out[candidate_name(n, rule)] = (compute_metrics(y[rows], pred), int(np.sum(pred <= 0)))
    return out


def merge_runs(ds, s, learner, strategy, fraction, params, meta_extra):
    cdir = ckpt_dir(ds, s, learner, strategy, fraction)
    runs = [dict(np.load(os.path.join(cdir, f"run_{r:02d}.npz"))) for r in range(NUM_RUNS)]
    keys = ["train_idx", "test_idx", "y_train", "y_test", "boot_full", "feat_idx", "boot_val", "val_seeds",
            "member_val_pred", "member_test_pred", "time_full", "time_val"]
    stacked = {k: np.stack([r[k] for r in runs]) for k in keys}

    cands = {candidate_name(n, rule): {"val": {m: [] for m in METRICS}, "test": {m: [] for m in METRICS},
                                       "val_nonpositive": [], "test_nonpositive": []}
             for n in N_LIST for rule in RULES}
    for r in range(NUM_RUNS):
        val_rows = ~np.isnan(stacked["member_val_pred"][r, 0])
        for stage, preds, y, rows in (
                ("val", stacked["member_val_pred"][r], stacked["y_train"][r], np.where(val_rows)[0]),
                ("test", stacked["member_test_pred"][r], stacked["y_test"][r], np.arange(stacked["y_test"].shape[1]))):
            for name, (vals, nonpos) in candidate_metrics(preds, y, rows).items():
                for m in METRICS:
                    cands[name][stage][m].append(vals[m])
                cands[name][f"{stage}_nonpositive"].append(nonpos)

    val_known = ~np.isnan(stacked["member_val_pred"])
    meta = {
        "learner": learner, "dataset": ds, "size": int(s), "strategy": strategy,
        "old_strategy_name": STRATEGIES[strategy], "fraction": fraction,
        "n_features": int(stacked["feat_idx"].shape[2]), "params": params, "num_runs": NUM_RUNS, "max_n": MAX_N,
        "seeds": {"split": "np.random.seed(25 + run), permutation",
                  "full_stage": "RandomState(25 + run): bootstrap then feature subset, member by member",
                  "validation": f"default_rng(SeedSequence([25 + run, member, fold, {STRATEGY_ID[strategy]}, 1]))",
                  "rt_rf_full_stage": "random_state=None (global generator after the split, as the old code)",
                  "rt_rf_validation": "random_state = val_seeds[run, member, fold]"},
        "validation": ("KFold(5) without shuffle" if learner in SKLEARN_LEARNERS
                       else "holdout: first ceil(2n/3) rows train, rest validate"),
    }
    meta.update(meta_extra)

    out = npz_path(ds, s, learner, strategy, fraction)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp,
        train_idx=stacked["train_idx"], test_idx=stacked["test_idx"],
        y_train=stacked["y_train"], y_test=stacked["y_test"],
        boot_full=stacked["boot_full"], feat_idx=stacked["feat_idx"],
        val_fold=fold_labels(learner, int(s)), boot_val=stacked["boot_val"], val_seeds=stacked["val_seeds"],
        member_val_pred=stacked["member_val_pred"], member_test_pred=stacked["member_test_pred"],
        time_full=stacked["time_full"], time_val=stacked["time_val"],
        meta=np.array(json.dumps(meta)),
    )
    os.replace(tmp, out)

    summary = {
        "learner": learner, "dataset": ds, "size": int(s), "strategy": strategy, "fraction": fraction,
        "candidates": cands,
        "members_nonpositive": {"val": int(np.sum(stacked["member_val_pred"][val_known] <= 0)),
                                "test": int(np.sum(stacked["member_test_pred"] <= 0))},
        "time_per_member": {"full": float(np.mean(stacked["time_full"])), "val": float(np.mean(stacked["time_val"]))},
    }
    atomic_write_json(metrics_path(ds, s, learner, strategy, fraction), summary)
    shutil.rmtree(cdir, ignore_errors=True)
    return summary["time_per_member"]


def run_task(task):
    learner, ds, s, strategy, fraction = task
    if os.path.exists(npz_path(ds, s, learner, strategy, fraction)) and \
            os.path.exists(metrics_path(ds, s, learner, strategy, fraction)):
        return task, "skipped", 0.0
    t0 = time.time()
    if learner not in SKLEARN_LEARNERS:
        _limit_tf_threads()
    name = task_name(learner, strategy, fraction)
    params = load_json(params_path(ds, s))[learner]
    data = load_data(learner, ds)
    cdir = ckpt_dir(ds, s, learner, strategy, fraction)
    os.makedirs(cdir, exist_ok=True)
    log_line(LOG, f"START\t{ds}\t{s}\t{name}\tpid={os.getpid()}")
    for run in range(NUM_RUNS):
        path = os.path.join(cdir, f"run_{run:02d}.npz")
        if os.path.exists(path):
            continue
        t_run = time.time()
        res = run_members(learner, data, int(s), params, strategy, fraction, run)
        tmp = path[:-4] + ".tmp.npz"
        np.savez(tmp, **res)
        os.replace(tmp, path)
        log_line(LOG, f"run\t{ds}\t{s}\t{name}\t{run}\t{time.time() - t_run:.1f}s\t"
                      f"full {np.mean(res['time_full']):.3f}s/member\tval {np.mean(res['time_val']):.3f}s/member")
    meta_extra = {"code_version": code_version(), "library_versions": library_versions()}
    per_member = merge_runs(ds, s, learner, strategy, fraction, params, meta_extra)
    elapsed = time.time() - t0
    log_line(LOG, f"DONE\t{ds}\t{s}\t{name}\t{elapsed:.1f}s\tfull {per_member['full']:.3f}s/member\t"
                  f"val {per_member['val']:.3f}s/member")
    return task, "done", elapsed


def worker_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


_TF_LIMITED = False


def _limit_tf_threads():
    global _TF_LIMITED
    if _TF_LIMITED:
        return
    _TF_LIMITED = True
    import tensorflow.compat.v1 as tf
    import HINNPERF.HINNPerf_models as hm
    import DEEPPERF.mlp_sparse_model_tf2 as dm
    cfg = lambda: tf.ConfigProto(intra_op_parallelism_threads=1, inter_op_parallelism_threads=1)

    def hinn_session(self):
        self.sess = tf.Session(config=cfg())
        self.sess.run(tf.global_variables_initializer())

    def deep_session(self):
        self.sess = tf.Session(config=cfg())
        self.sess.run(tf.global_variables_initializer())
        self.saver = tf.compat.v1.train.Saver()

    hm.MLPHierarchicalModel.init_session = hinn_session
    dm.MLPSparseModel.init_session = deep_session


def build_tasks(learners, scenarios, strategies):
    tasks = [(L, ds, s, st, f) for ds, s in scenarios for L in learners for st in strategies for f in FRACTIONS[st]]
    cost = {"DeepPerf": 3, "HINNPerf": 2}
    return sorted(tasks, key=lambda t: (-cost.get(t[0], 0), -t[2]))


def parse_scenarios(text):
    if text == "all":
        return SCENARIOS
    out = []
    for item in text.split(","):
        ds, s = item.split("/")
        if int(s) not in SIZES[ds]:
            raise ValueError(f"unknown scenario {item}")
        out.append((ds, int(s)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="apache/9", help="e.g. apache/9,apache/18 or all")
    parser.add_argument("--learners", default=",".join(LEARNERS))
    parser.add_argument("--strategies", default="BG,RS,BS")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    scenarios = parse_scenarios(args.scenarios)
    learners = args.learners.split(",")
    for ds, s in scenarios:
        write_params(ds, s)
    tasks = build_tasks(learners, scenarios, args.strategies.split(","))
    log_line(LOG, f"BEGIN {len(tasks)} tasks, workers={args.workers}, scenarios={args.scenarios}, "
                  f"learners={args.learners}")
    print(f"{len(tasks)} tasks, {args.workers} workers", flush=True)

    t0 = time.time()
    failed = []
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as ex:
            futures = {ex.submit(run_task, t): t for t in tasks}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    _, status, secs = fut.result()
                    print(f"{status}\t{t[1]}/{t[2]}\t{task_name(t[0], t[3], t[4])}\t{secs:.1f}s", flush=True)
                except BrokenProcessPool:
                    raise
                except Exception:
                    failed.append(t)
                    log_line(LOG, f"FAILED\t{t}\n{traceback.format_exc()}")
                    print(f"FAILED {t}", flush=True)
    except BrokenProcessPool:
        log_line(LOG, "ABORT: a worker process died (out of memory or killed); rerun to resume")
        print("A worker process died; rerun the same command to resume.", flush=True)
        sys.exit(2)
    log_line(LOG, f"END {len(tasks)} tasks in {time.time() - t0:.1f}s, failed={len(failed)}")
    print(f"finished in {time.time() - t0:.1f}s, failed {len(failed)}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
