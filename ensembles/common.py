# Shared paths, scenarios, splits and file helpers.
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results_ensembles")
ANALYSIS_DIR = os.path.join(REPO_ROOT, "analysis_ensembles")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")

INIT_SEED = 25
NUM_RUNS = 30

SIZES = {
    "apache": [9, 18, 27, 36, 45],
    "bdbc": [18, 36, 54, 72, 90],
    "kanzi": [31, 62, 93, 124, 155],
    "x264": [16, 32, 48, 64, 80],
    "lrzip": [127, 295, 386, 485, 907],
    "dune": [224, 692, 1000, 1365, 1612],
    "hipacc": [261, 528, 736, 1281, 2631],
    "hsmgp": [77, 173, 384, 480, 864],
}

SCENARIOS = [(ds, s) for ds, sizes in SIZES.items() for s in sizes]


def load_xy(dataset):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{dataset}.csv"))
    return df.iloc[:, :-1].values, df.iloc[:, -1].values


def split_indices(n_total, num_train, run):
    np.random.seed(INIT_SEED + run)
    indices = np.random.permutation(n_total)
    return indices[:num_train], indices[num_train:]


def scenario_dir(dataset, size):
    return os.path.join(RESULTS_DIR, dataset, str(size))


def git_commit(repo_dir):
    try:
        out = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def atomic_write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2))


def log_line(name, message):
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(LOG_DIR, name), "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {message}\n")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rank1_entry(entries, path=""):
    hits = [e for e in entries if e.get("Rank") == 1]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one Rank == 1 entry, found {len(hits)} in {path}")
    return hits[0]
