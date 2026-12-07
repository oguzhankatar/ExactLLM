# -*- coding: utf-8 -*-
"""Per-model, per-task statistics of the measured value tables (Table of models in the paper).

  acc       binary tasks (sst2, cola): share of labelled instances with sign(v(N)) equal to the gold answer, where
            v(N) > 0 means the target answer ("positive" / "yes") wins. sst2 instances from the unlabelled test split
            are left out.
            multi-class tasks (trec, snli): share of instances with v(N) > 0, i.e. the gold answer holds more than half
            of the probability mass over the answer tokens (a sufficient condition for the gold answer to be the
            arg max, so this is a lower bound on accuracy).
  v_full    median |v(N)|; std_v median standard deviation of v over the 2^n coalitions;
  noise     median and max of noise_share = mean(noise^2) / var(v).

usage: python model_stats.py   -> ../results/tables/model_stats.csv
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VAL = os.path.join(HERE, "..", "values")
DATA = os.path.join(HERE, "..", "data")
POSITIVE_LABEL = {"sst2": 1, "cola": 1}       # dataset label of the target answer of the binary tasks


def main():
    inst = {}
    for n in (12, 16):
        for x in json.load(open(os.path.join(DATA, f"instances_n{n}.json"), encoding="utf-8"))["instances"]:
            inst[x["id"]] = x
    rows = []
    for f in sorted(glob.glob(os.path.join(VAL, "*_n1[26].npz"))):
        key = os.path.basename(f)[:-4]
        fam, n = key.rsplit("_n", 1)
        if fam in ("soum", "shapiqdb", "shapiqdb141") or key.startswith("validity_"):
            continue
        with np.load(f) as z:
            ids, V, N = [str(i) for i in z["ids"]], z["V"], z["noise"]
        share = (N ** 2).mean(1) / V.var(1)
        df = pd.DataFrame({"id": ids, "task": [inst[i]["task"] for i in ids], "label": [inst[i]["label"] for i in ids],
                           "v_full": V[:, -1], "std_v": V.std(1), "noise_share": share})
        for task, d in df.groupby("task"):
            if task in POSITIVE_LABEL:
                lab = d[d.label >= 0]
                acc = float(((lab.v_full > 0) == (lab.label == POSITIVE_LABEL[task])).mean()) if len(lab) else np.nan
                pos = lab.label == POSITIVE_LABEL[task]
                bal = (float(np.mean([(lab.v_full[pos] > 0).mean(), (lab.v_full[~pos] <= 0).mean()]))
                       if pos.any() and (~pos).any() else np.nan)
                n_acc = len(lab)
            else:
                acc, n_acc, bal = float((d.v_full > 0).mean()), len(d), np.nan
            rows.append({"model": fam, "n": int(n), "task": task, "games": len(d), "acc_n": n_acc, "acc": acc,
                         "balanced_acc": bal,
                         "v_full_abs_med": float(d.v_full.abs().median()), "std_v_med": float(d.std_v.median()),
                         "noise_share_med": float(d.noise_share.median()),
                         "noise_share_max": float(d.noise_share.max())})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "..", "results", "tables"), exist_ok=True)
    out.to_csv(os.path.join(HERE, "..", "results", "tables", "model_stats.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index=["model", "n"], columns="task", values="acc").round(2))
    print(out.groupby(["model", "n"])[["noise_share_med", "noise_share_max"]].max())


if __name__ == "__main__":
    main()
