"""Extended Pareto benchmark for vector vs scalar leaves in HistGradientBoosting.

Extends benchmarks/bench_hist_gradient_boosting_vector_leaf.py from PR #35514
to measure:
- predict time (batch on X_test and single-sample on X_test[:1])
- model size (pickle bytes, zlib-compressed pickle bytes, tree array bytes,
  total tree nodes, total leaves, total trees)
- held-out test losses and secondary metrics (error rate, Brier score,
  macro-F1, Hamming loss, macro ROC-AUC, median MAE, quantile crossing rate
  and severity)

Uses exact prefix slicing of max_iter=300 models (with early_stopping=False)
to evaluate max_iter in [10, 30, 100, 300] with bit-for-bit identical models,
predictions, and pickle byte sizes as independent fits.
"""

import argparse
import copy
import csv
import gc
import itertools
import os
import pickle
import sys
import zlib
from time import perf_counter

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import (
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_pinball_loss,
    roc_auc_score,
)

sys.path.insert(0, "/tmp/pr35514/benchmarks")
import bench_hist_gradient_boosting_vector_leaf as orig_bench

MAX_ITERS = [10, 30, 100, 300]
FIT_GRID = {
    "max_leaf_nodes": [7, 31, 127],
    "learning_rate": [0.03, 0.1, 0.3],
    "l2_regularization": [0.0, 1.0, 10.0],
}
KEY_FIELDS = [
    "dataset",
    "task",
    "n_outputs",
    "vector_leaf",
    "max_iter",
    "max_leaf_nodes",
    "learning_rate",
    "l2_regularization",
]
FIELDS = [
    *KEY_FIELDS,
    "n_test",
    "fit_time_300",
    "predict_time",
    "predict_time_min",
    "predict_repeats",
    "predict_time_1",
    "pickle_bytes",
    "pickle_zlib_bytes",
    "tree_array_bytes",
    "n_trees",
    "n_nodes",
    "n_leaves",
    "train_loss",
    "test_loss",
    "test_metric1_name",
    "test_metric1",
    "test_metric2_name",
    "test_metric2",
    "test_metric3_name",
    "test_metric3",
]


def time_predict(pred_fn, X, min_repeats=3, max_repeats=25, min_total_s=0.15):
    # Warm-up call (also returns predictions for scoring).
    pred = pred_fn(X)
    times = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        elapsed = 0.0
        for _ in range(max_repeats):
            t0 = perf_counter()
            pred_fn(X)
            dt = perf_counter() - t0
            times.append(dt)
            elapsed += dt
            if len(times) >= min_repeats and elapsed >= min_total_s:
                break
    finally:
        if gc_was_enabled:
            gc.enable()
    return pred, float(np.median(times)), float(np.min(times)), len(times)


def measure_size(est):
    pb = pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL)
    zb = zlib.compress(pb, level=1)
    n_trees = 0
    n_nodes = 0
    n_leaves = 0
    tree_array_bytes = 0
    for preds_at_iter in est._predictors:
        for p in preds_at_iter:
            n_trees += 1
            n_nodes += int(p.nodes.shape[0])
            n_leaves += int(p.get_n_leaf_nodes())
            tree_array_bytes += (
                int(p.nodes.nbytes)
                + (int(p.node_values.nbytes) if p.node_values is not None else 0)
                + int(p.binned_left_cat_bitsets.nbytes)
                + int(p.raw_left_cat_bitsets.nbytes)
            )
    return {
        "pickle_bytes": len(pb),
        "pickle_zlib_bytes": len(zb),
        "tree_array_bytes": tree_array_bytes,
        "n_trees": n_trees,
        "n_nodes": n_nodes,
        "n_leaves": n_leaves,
    }


def compute_loss_from_pred(task, pred, y, classes, params):
    if task == "multiclass":
        return float(log_loss(y, pred, labels=classes))
    if task == "multilabel":
        p = np.clip(pred, 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))
    return float(
        np.mean(
            [
                mean_pinball_loss(y, pred[:, j], alpha=q)
                for j, q in enumerate(params["quantile"])
            ]
        )
    )


def compute_secondary_metrics(task, pred, y, classes, params):
    """Return three (name, value) pairs where LOWER IS BETTER for all metrics."""
    if task == "multiclass":
        pred_cls = classes[np.argmax(pred, axis=1)]
        err = float(np.mean(pred_cls != y))
        # Multiclass Brier score: mean_i sum_k (I[y_i == k] - p_{i,k})^2
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.fromiter((cls_to_idx[v] for v in y), dtype=np.intp, count=len(y))
        onehot = np.zeros_like(pred)
        onehot[np.arange(len(y)), y_idx] = 1.0
        brier = float(np.mean(np.sum((onehot - pred) ** 2, axis=1)))
        one_minus_f1 = float(1.0 - f1_score(y, pred_cls, average="macro", zero_division=0))
        return [
            ("error_rate", err),
            ("brier_score", brier),
            ("1-macro_f1", one_minus_f1),
        ]
    if task == "multilabel":
        pred_bin = (pred >= 0.5).astype(int)
        hamming = float(np.mean(pred_bin != y))
        one_minus_auc = float(1.0 - roc_auc_score(y, pred, average="macro"))
        one_minus_f1 = float(1.0 - f1_score(y, pred_bin, average="macro", zero_division=0))
        return [
            ("hamming_loss", hamming),
            ("1-macro_roc_auc", one_minus_auc),
            ("1-macro_f1", one_minus_f1),
        ]
    # quantile
    qs = params["quantile"]
    med_idx = qs.index(0.5)
    med_mae = float(mean_absolute_error(y, pred[:, med_idx]))
    diffs = pred[:, :-1] - pred[:, 1:]
    crossing_rate = float(np.mean(diffs > 0.0))
    crossing_sev = float(np.mean(np.maximum(0.0, diffs)))
    return [
        ("median_mae", med_mae),
        ("quantile_crossing_rate", crossing_rate),
        ("quantile_crossing_severity", crossing_sev),
    ]


def run(datasets, output, max_configs=None):
    done = set()
    if os.path.exists(output):
        with open(output) as f:
            for row in csv.DictReader(f):
                done.add(tuple(row[k] for k in KEY_FIELDS))
    write_header = not os.path.exists(output)

    all_combos = list(itertools.product(*FIT_GRID.values()))
    if max_configs is not None:
        all_combos = all_combos[:max_configs]
    total_fits = len(datasets) * len(all_combos) * 2
    fit_idx = 0
    run_t0 = perf_counter()

    with open(output, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()

        for name in datasets:
            task, X_train, X_test, y_train, y_test, params = orig_bench.DATASETS[name]()
            X_test_1 = np.ascontiguousarray(X_test[:1])
            if task == "quantile":
                Estimator = HistGradientBoostingRegressor
                n_outputs = len(params["quantile"])
            else:
                Estimator = HistGradientBoostingClassifier
                n_outputs = (
                    len(np.unique(y_train)) if task == "multiclass" else y_train.shape[1]
                )

            for values in all_combos:
                grid_params = dict(zip(FIT_GRID, values))
                for vector_leaf in [False, True]:
                    fit_idx += 1
                    missing_iters = []
                    for m in MAX_ITERS:
                        key = tuple(
                            str(x)
                            for x in [
                                name,
                                task,
                                n_outputs,
                                vector_leaf,
                                m,
                                grid_params["max_leaf_nodes"],
                                grid_params["learning_rate"],
                                grid_params["l2_regularization"],
                            ]
                        )
                        if key not in done:
                            missing_iters.append(m)
                    if not missing_iters:
                        continue

                    gc.collect()
                    est = Estimator(
                        vector_leaf=vector_leaf,
                        max_iter=max(MAX_ITERS),
                        early_stopping=False,
                        random_state=0,
                        **grid_params,
                        **params,
                    )
                    t0 = perf_counter()
                    est.fit(X_train, y_train)
                    fit_time_300 = perf_counter() - t0
                    classes = getattr(est, "classes_", None)

                    for m in missing_iters:
                        sub_est = copy.copy(est)
                        sub_est.max_iter = m
                        sub_est._predictors = est._predictors[:m]

                        pred_fn = (
                            sub_est.predict
                            if task == "quantile"
                            else sub_est.predict_proba
                        )
                        pred_te, pred_med, pred_min, n_rep = time_predict(
                            pred_fn, X_test, min_repeats=3, max_repeats=25, min_total_s=0.15
                        )
                        _, pred1_med, _, _ = time_predict(
                            pred_fn, X_test_1, min_repeats=5, max_repeats=30, min_total_s=0.03
                        )
                        size_info = measure_size(sub_est)
                        test_loss = compute_loss_from_pred(
                            task, pred_te, y_test, classes, params
                        )
                        pred_tr = pred_fn(X_train)
                        train_loss = compute_loss_from_pred(
                            task, pred_tr, y_train, classes, params
                        )
                        sec = compute_secondary_metrics(
                            task, pred_te, y_test, classes, params
                        )

                        row = {
                            "dataset": name,
                            "task": task,
                            "n_outputs": n_outputs,
                            "vector_leaf": vector_leaf,
                            "max_iter": m,
                            **grid_params,
                            "n_test": int(X_test.shape[0]),
                            "fit_time_300": fit_time_300,
                            "predict_time": pred_med,
                            "predict_time_min": pred_min,
                            "predict_repeats": n_rep,
                            "predict_time_1": pred1_med,
                            **size_info,
                            "train_loss": train_loss,
                            "test_loss": test_loss,
                            "test_metric1_name": sec[0][0],
                            "test_metric1": sec[0][1],
                            "test_metric2_name": sec[1][0],
                            "test_metric2": sec[1][1],
                            "test_metric3_name": sec[2][0],
                            "test_metric3": sec[2][1],
                        }
                        writer.writerow(row)
                    f.flush()
                    elapsed_min = (perf_counter() - run_t0) / 60.0
                    print(
                        f"[{fit_idx:3d}/{total_fits}] {name:20s} vl={str(vector_leaf):5s} "
                        f"leaf={grid_params['max_leaf_nodes']:3d} lr={grid_params['learning_rate']:<4} "
                        f"l2={grid_params['l2_regularization']:<4} | fit300={fit_time_300:5.2f}s | "
                        f"pred300={pred_med*1e3:6.2f}ms | pkl300={size_info['pickle_bytes']/1e6:5.2f}MB | "
                        f"loss300={test_loss:.4f} | elapsed={elapsed_min:.1f}m",
                        flush=True,
                    )
                    del est


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(orig_bench.DATASETS))
    parser.add_argument("--output", default="/tmp/hgb_vector_leaf_extended.csv")
    parser.add_argument("--max-configs", type=int, default=None)
    args = parser.parse_args()
    run(args.datasets, args.output, max_configs=args.max_configs)
