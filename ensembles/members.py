# Ensemble members of one run, for the test stage and the validation stage.
import time

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

import base as base_module
from ensembles.common import INIT_SEED, split_indices

MAX_N = 10
N_FOLDS = 5
SKLEARN_LEARNERS = ("SVR", "RT", "KRR", "KNN", "RF")
SEEDED_IN_VALIDATION = ("RT", "RF")

STRATEGIES = {"BG": "bagging", "RS": "rs", "BS": "rp"}
STRATEGY_ID = {"BG": 0, "RS": 1, "BS": 2}
FRACTIONS = {"BG": [None], "RS": [0.25, 0.5, 0.75], "BS": [0.25, 0.5, 0.75]}


def fraction_label(fraction):
    return "all" if fraction is None else str(int(round(fraction * 100)))


def n_selected_features(d, fraction):
    return d if fraction is None else max(1, int(d * fraction))


def validation_rng(run, member, fold, strategy):
    return np.random.default_rng(np.random.SeedSequence([INIT_SEED + run, member, fold, STRATEGY_ID[strategy], 1]))


def draw_full_stage(n_train, d, strategy, fraction, run):
    rng = np.random.RandomState(INIT_SEED + run)
    k = n_selected_features(d, fraction)
    boot = np.empty((MAX_N, n_train), dtype=np.int64)
    feats = np.empty((MAX_N, k), dtype=np.int64)
    for m in range(MAX_N):
        if strategy in ("BG", "BS"):
            boot[m] = rng.choice(n_train, n_train, replace=True)
        else:
            boot[m] = np.arange(n_train)
        if strategy in ("RS", "BS"):
            feats[m] = rng.choice(d, k, replace=False)
        else:
            feats[m] = np.arange(d)
    return boot, feats


def validation_folds(learner, n_train):
    if learner in SKLEARN_LEARNERS:
        return [(inner, hold) for inner, hold in KFold(n_splits=N_FOLDS).split(np.arange(n_train))]
    cut = int(np.ceil(n_train * 2 / 3))
    return [(np.arange(cut), np.arange(cut, n_train))]


def fold_labels(learner, n_train):
    labels = np.full(n_train, -1, dtype=np.int8)
    for f, (_, hold) in enumerate(validation_folds(learner, n_train)):
        labels[hold] = f
    return labels


def draw_validation(learner, strategy, run, member, n_train):
    out = []
    for f, (inner, hold) in enumerate(validation_folds(learner, n_train)):
        g = validation_rng(run, member, f, strategy)
        if strategy in ("BG", "BS"):
            pos = g.choice(inner, size=len(inner), replace=True)
        else:
            pos = inner.copy()
        seed = int(g.integers(0, 2 ** 31 - 1))
        out.append((pos, hold, seed))
    return out


def build_sklearn(params):
    params_copy = dict(params)
    model = eval(params_copy.pop("model"), vars(base_module))()
    scaler = eval(params_copy.pop("scaler", "StandardScaler()"), vars(base_module))()
    for key, value in params_copy.items():
        model.set_params(**{key.split("__")[1]: None if value == "None" else value})
    return model, scaler


def fit_predict_sklearn(model, scaler, X_fit, y_fit, X_eval, seed=None):
    m = clone(model)
    if seed is not None:
        m.set_params(random_state=seed)
    pipe = Pipeline([("scaler", clone(scaler)), ("model", m)])
    pipe.fit(X_fit, y_fit)
    return pipe.predict(X_eval)


def hinnperf_fit_predict(whole_data, feats, fit_rows, eval_rows, params):
    from HINNPERF.HINNPerf_data_preproc import DataPreproc
    from HINNPERF.HINNPerf_model_runner import ModelRunner
    from HINNPERF.HINNPerf_models import MLPHierarchicalModel
    config = dict(params)
    config["input_dim"] = len(feats)
    data = whole_data[:, list(feats) + [-1]]
    runner = ModelRunner(DataPreproc(data, fit_rows, eval_rows), MLPHierarchicalModel)
    y_pred, _, _, _, _ = runner.test(config)
    return np.asarray(y_pred, dtype=np.float64).ravel()


def deepperf_fit_predict(X, y, feats, fit_rows, eval_rows, params):
    from DEEPPERF.mlp_sparse_model_tf2 import MLPSparseModel
    X_fit = X[fit_rows][:, feats]
    Y_fit = y[fit_rows][:, np.newaxis]
    max_X = np.amax(X_fit, axis=0)
    max_X[max_X == 0] = 1
    max_Y = np.max(Y_fit) / 100
    if max_Y == 0:
        max_Y = 1
    config = dict(params)
    config["num_input"] = len(feats)
    config["decay"] = "NA"
    config["verbose"] = 0
    model = MLPSparseModel(config)
    model.build_train()
    model.train(np.divide(X_fit, max_X), np.divide(Y_fit, max_Y), config.get("lr", 0.001))
    y_pred = max_Y * model.predict(np.divide(X[eval_rows][:, feats], max_X))
    model.sess.close()
    return np.asarray(y_pred, dtype=np.float64).ravel()


def run_members(learner, data, num_train, params, strategy, fraction, run):
    X, y, whole_data = data
    y_used = whole_data[:, -1] if learner == "HINNPerf" else y
    n_total, d = X.shape

    train_idx, test_idx = split_indices(n_total, num_train, run)
    boot, feats = draw_full_stage(num_train, d, strategy, fraction, run)
    n_test = len(test_idx)
    test_set = set(test_idx.tolist())

    test_pred = np.empty((MAX_N, n_test))
    val_pred = np.full((MAX_N, num_train), np.nan)
    time_full = np.empty(MAX_N)
    time_val = np.empty(MAX_N)
    folds = validation_folds(learner, num_train)
    inner_max = max(len(inner) for inner, _ in folds)
    boot_val = np.full((MAX_N, len(folds), inner_max), -1, dtype=np.int64)
    val_seeds = np.empty((MAX_N, len(folds)), dtype=np.int64)

    if learner in SKLEARN_LEARNERS:
        model, scaler = build_sklearn(params)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test = X[test_idx]
        use_feats = strategy in ("RS", "BS")
        for m in range(MAX_N):
            t0 = time.perf_counter()
            X_fit = X_train[boot[m]] if strategy in ("BG", "BS") else X_train
            y_fit = y_train[boot[m]] if strategy in ("BG", "BS") else y_train
            if use_feats:
                X_fit = X_fit[:, feats[m]]
            X_eval = X_test[:, feats[m]] if use_feats else X_test
            test_pred[m] = fit_predict_sklearn(model, scaler, X_fit, y_fit, X_eval)
            time_full[m] = time.perf_counter() - t0
        for m in range(MAX_N):
            t0 = time.perf_counter()
            for f, (pos, hold, seed) in enumerate(draw_validation(learner, strategy, run, m, num_train)):
                assert not (set(train_idx[pos].tolist()) | set(train_idx[hold].tolist())) & test_set
                boot_val[m, f, :len(pos)] = pos
                val_seeds[m, f] = seed
                X_fit, y_fit = X_train[pos], y_train[pos]
                X_eval = X_train[hold]
                if use_feats:
                    X_fit, X_eval = X_fit[:, feats[m]], X_eval[:, feats[m]]
                s = seed if learner in SEEDED_IN_VALIDATION else None
                val_pred[m, hold] = fit_predict_sklearn(model, scaler, X_fit, y_fit, X_eval, seed=s)
            time_val[m] = time.perf_counter() - t0
    else:
        for m in range(MAX_N):
            fit_rows = train_idx[boot[m]]
            t0 = time.perf_counter()
            if learner == "HINNPerf":
                test_pred[m] = hinnperf_fit_predict(whole_data, feats[m], fit_rows, test_idx, params)
            else:
                test_pred[m] = deepperf_fit_predict(X, y, feats[m], fit_rows, test_idx, params)
            time_full[m] = time.perf_counter() - t0

            t0 = time.perf_counter()
            for f, (pos, hold, seed) in enumerate(draw_validation(learner, strategy, run, m, num_train)):
                assert not (set(train_idx[pos].tolist()) | set(train_idx[hold].tolist())) & test_set
                boot_val[m, f, :len(pos)] = pos
                val_seeds[m, f] = seed
                if learner == "HINNPerf":
                    val_pred[m, hold] = hinnperf_fit_predict(whole_data, feats[m], train_idx[pos], train_idx[hold], params)
                else:
                    val_pred[m, hold] = deepperf_fit_predict(X, y, feats[m], train_idx[pos], train_idx[hold], params)
            time_val[m] = time.perf_counter() - t0

    return {
        "train_idx": train_idx.astype(np.int32),
        "test_idx": test_idx.astype(np.int32),
        "y_train": y_used[train_idx].astype(np.float64),
        "y_test": y_used[test_idx].astype(np.float64),
        "boot_full": boot.astype(np.int32),
        "feat_idx": feats.astype(np.int16),
        "boot_val": boot_val.astype(np.int32),
        "val_seeds": val_seeds,
        "member_val_pred": val_pred,
        "member_test_pred": test_pred,
        "time_full": time_full,
        "time_val": time_val,
    }
