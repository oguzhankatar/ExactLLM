# -*- coding: utf-8 -*-
"""Score every estimator of estimators.ESTIMATORS against exact values on the measured value tables.

For each game, budget and seed the estimate is compared with the exact values of its index:
  rel_mse    ||est - exact||^2 / ||exact||^2 over the scored keys (players for SV, pairs for SII/FSII)
  rel_mse_all for SII/FSII over singletons and pairs together
  prec@k     overlap of the k largest |values| (k = n/4 players for SV, k = 10 pairs for SII/FSII), divided by k
  spearman   rank correlation over the scored keys
  queries    number of distinct coalitions the estimator evaluated (shapiq may re-evaluate coalitions)
  constant   the estimate is the same for every scored key (for example all zero); prec@k and spearman are then
             undefined (NaN), and the analysis counts the run as failed
Failures (for example SPEX below its minimum budget) are recorded with status "error" and NaN scores.

The estimators run in three process groups (estimators.GROUPS): in one Windows worker process LightGBM and the
numba/galois code of SPEX together end in an access violation (OpenMP runtimes), so --group selects one of them.

usage: python run_estimators.py ../values/qwen3_1p7b_n12.npz --group rest|tree|proxy [--seeds 3] [--jobs 28] [--limit 4]
writes ../results/est_<key>_<group>.csv.gz and (group rest) ../results/exact_<key>.npz
"""
import argparse
import pickle
import subprocess
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from memstat import commit_free_gb
from joblib import Parallel, delayed
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGETS = {12: [64, 128, 256, 512, 1024, 2048], 16: [256, 512, 1024, 2048, 4096, 8192, 16384]}


def scores(est, ex, n, order):
    if order == 1:
        sel = np.arange(n)
        k = max(1, n // 4)
    else:
        sel = np.arange(n, len(ex))
        k = 10
    e, x = est[sel], ex[sel]
    out = {"rel_mse": float(np.sum((e - x) ** 2) / np.sum(x ** 2))}
    if order == 2:
        out["rel_mse_all"] = float(np.sum((est - ex) ** 2) / np.sum(ex ** 2))
    top_e = set(np.argsort(-np.abs(e), kind="stable")[:k])
    top_x = set(np.argsort(-np.abs(x), kind="stable")[:k])
    const = bool(np.ptp(e) == 0)
    out["constant"] = const
    out["prec_at_k"] = float("nan") if const else len(top_e & top_x) / k
    out["spearman"] = float("nan") if const else float(spearmanr(e, x).statistic)
    return out


def run_game(gid, task, v, seeds, group, parts=None):
    warnings.filterwarnings("ignore")
    if group != "rest":            # LightGBM and XGBoost print to the C-level stdout; keep the logs readable
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1), os.dup2(null, 2)
    from estimators import ESTIMATORS, SHAPIQ_VERSION, TableGame, as_array, exact_values
    from exact_fast import exact_fast
    n = int(round(np.log2(len(v))))
    ex = exact_values(v) if n <= 12 else exact_fast(v)     # shapiq's exact computer needs 32 GiB at n = 16
    rows = []
    for name, index, order, grp, make in ESTIMATORS:
        if grp != group:
            continue
        for budget in BUDGETS[n]:
            for seed in range(seeds):
                g = TableGame(v)
                calls = []
                orig = g.value_function

                def counting(c, _orig=orig, _calls=calls):
                    _calls.append(np.asarray(c, dtype=bool))
                    return _orig(c)
                g.value_function = counting
                t = time.perf_counter()
                row = {"game": gid, "task": task, "n": n, "estimator": name, "index": index, "budget": budget,
                       "seed": seed, "shapiq": SHAPIQ_VERSION}
                try:
                    iv = make(n, seed).approximate(budget=budget, game=g)
                    est = as_array(iv, n, order)
                    if not np.all(np.isfinite(est)):
                        raise FloatingPointError("non-finite estimate")
                    row.update(scores(est, ex[index], n, order))
                    allc = np.concatenate(calls) if calls else np.zeros((0, n), bool)
                    row["queries"] = int(len(np.unique(np.packbits(allc, axis=1), axis=0))) if len(allc) else 0
                    row["evals"] = int(len(allc))
                    row["status"] = "ok"
                except Exception as e:  # recorded, not hidden
                    row.update({"rel_mse": np.nan, "prec_at_k": np.nan, "spearman": np.nan, "queries": np.nan,
                                "evals": np.nan, "status": f"error: {type(e).__name__}: {str(e)[:120]}"})
                row["seconds"] = time.perf_counter() - t
                rows.append(row)
    # A native LightGBM crash inside a worker (Windows access violation) leaves that process unable to fit any further
    # model ("All the ... fits failed"); such a game is not saved, so that a rerun repeats it in a fresh process.
    broken = any(("access violation" in r["status"]) or ("fits failed" in r["status"]) for r in rows)
    if parts and not broken:
        tmp = os.path.join(parts, f"{gid}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((rows, ex), fh)
        os.replace(tmp, os.path.join(parts, f"{gid}.pkl"))
    return rows, ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("values")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default="loky")
    ap.add_argument("--group", choices=["rest", "tree", "proxy"], required=True,
                    help="process group of estimators.GROUPS: LightGBM and SPEX crash in one worker process")
    a = ap.parse_args()
    z = np.load(a.values)
    ids, V = list(z["ids"]), z["V"]
    key = os.path.splitext(os.path.basename(a.values))[0]
    if a.limit:
        ids, V = ids[:a.limit], V[:a.limit]
        key += "_test"
    tasks = [str(i).split("-")[0] for i in ids]
    n = int(round(np.log2(V.shape[1])))
    jobs = a.jobs
    if a.group != "rest" and n > 12:      # LightGBM at n = 16 needs more memory per worker: fewer workers if commit is short
        free = commit_free_gb()
        jobs = min(a.jobs, 16 if free > 30 else 8 if free > 20 else 4)
    # one file per game, so that a crashed worker costs one game and a rerun resumes
    parts = os.path.join(HERE, "..", "results", "parts", f"{key}_{a.group}")
    os.makedirs(parts, exist_ok=True)
    todo = [j for j, g in enumerate(ids) if not os.path.exists(os.path.join(parts, f"{g}.pkl"))]
    print(f"{key} {a.group}: {len(ids) - len(todo)} games done, {len(todo)} to run, {jobs} jobs", flush=True)
    t0 = time.time()
    Parallel(n_jobs=jobs, verbose=5, backend=a.backend)(
        delayed(run_game)(str(ids[j]), tasks[j], V[j], a.seeds, a.group, parts) for j in todo)
    res = []
    for g in ids:
        with open(os.path.join(parts, f"{g}.pkl"), "rb") as fh:
            res.append(pickle.load(fh))
    rows = [r for rr, _ in res for r in rr]
    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "..", "results")
    df.to_csv(os.path.join(out, f"est_{key}_{a.group}.csv.gz"), index=False)
    if a.group == "rest":
        np.savez_compressed(os.path.join(out, f"exact_{key}.npz"), ids=np.array(ids),
                            **{k: np.array([e[k] for _, e in res]) for k in ("SV", "SII", "FSII")})
    print(key, len(df), "rows", f"{time.time() - t0:.0f} s", "errors:", int((df.status != "ok").sum()))
    print(df.groupby(["index", "estimator"])["seconds"].sum().sort_values().tail(8))


if __name__ == "__main__":
    main()
