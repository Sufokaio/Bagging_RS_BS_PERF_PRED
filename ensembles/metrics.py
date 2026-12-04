# Evaluation metrics and combination rules.
import numpy as np

METRICS = ("MRE", "MAE", "MBRE", "MIBRE")
RULES = ("mean", "median", "trimmed")
N_LIST = (5, 10)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = np.abs(y_true - y_pred)
    return {
        "MRE": float(np.mean(err / y_true) * 100),
        "MAE": float(np.mean(err)),
        "MBRE": float(np.mean(err / np.minimum(y_true, y_pred))),
        "MIBRE": float(np.mean(err / np.maximum(y_true, y_pred))),
    }


def combine(member_preds, rule):
    p = np.asarray(member_preds, dtype=float)
    if rule == "mean":
        return np.mean(p, axis=0)
    if rule == "median":
        return np.median(p, axis=0)
    if rule == "trimmed":
        if p.shape[0] < 3:
            raise ValueError("trimmed mean needs at least 3 members")
        return np.mean(np.sort(p, axis=0)[1:-1], axis=0)
    raise ValueError(rule)


def candidate_name(n, rule):
    return f"N{n}_{rule}"
