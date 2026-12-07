# -*- coding: utf-8 -*-
"""Audit of the estimator runs: every expected value file and group, row counts against the expected design,
shapiq version, budgets, seeds, configurations, failures and constant estimates, exact files and structure files.

usage: python audit_runs.py      (prints a table; exit code 1 if anything is off)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from estimators import ESTIMATORS, GROUPS, SHAPIQ_VERSION   # noqa: E402
from run_estimators import BUDGETS                          # noqa: E402

RES = os.path.join(HERE, "..", "results")
VAL = os.path.join(HERE, "..", "values")
FILES = ([f"{m}_n12" for m in ("qwen3_1p7b", "qwen3_4b", "qwen3_8b", "olmo2_1b", "olmo2_7b", "mistral_7b",
                               "granite33_2b", "smollm3_3b", "phi4_mini")]
         + ["qwen3_1p7b_n16", "olmo2_1b_n16"]
         + [f"{r}_n{n}" for r in ("distilbert", "shapiqdb", "shapiqdb141", "soum") for n in (12, 16)])
SEEDS = 3


def main():
    bad = []
    rows = []
    for key in FILES:
        z = np.load(os.path.join(VAL, key + ".npz"))
        ids = [str(i) for i in z["ids"]]
        n = int(round(np.log2(z["V"].shape[1])))
        for g in GROUPS:
            cfg = [(e[0], e[1]) for e in ESTIMATORS if e[3] == g]
            exp = len(ids) * len(cfg) * len(BUDGETS[n]) * SEEDS
            f = os.path.join(RES, f"est_{key}_{g}.csv.gz")
            r = {"file": key, "group": g, "expected": exp}
            if not os.path.exists(f):
                done = len(glob.glob(os.path.join(RES, "parts", f"{key}_{g}", "*.pkl")))
                r.update({"rows": None, "status": f"pending ({done}/{len(ids)} games)"})
                rows.append(r)
                continue
            d = pd.read_csv(f)
            got_cfg = set(zip(d.estimator, d["index"]))
            checks = {
                "rows": len(d) == exp,
                "games": sorted(d.game.unique()) == sorted(ids),
                "configs": got_cfg == set(cfg),
                "budgets": sorted(d.budget.unique()) == BUDGETS[n],
                "seeds": sorted(d.seed.unique()) == list(range(SEEDS)),
                "shapiq": set(d.shapiq.astype(str)) == {SHAPIQ_VERSION},
                "complete": d.groupby(["game", "estimator", "index", "budget"]).size().eq(SEEDS).all(),
            }
            err = d[d.status != "ok"]
            r.update({"rows": len(d), "errors": len(err), "constant": int(d.constant.fillna(False).sum()),
                      "error_configs": ";".join(sorted({f"{a}|{b}" for a, b in zip(err.estimator, err["index"])})),
                      "status": "ok" if all(checks.values()) else "FAIL " + ",".join(k for k, v in checks.items()
                                                                                         if not v)})
            other = err[~err.estimator.isin(["SPEX"])]
            if len(other):
                r["status"] += f" | non-SPEX errors: {other.status.str[:60].value_counts().to_dict()}"
            if not r["status"].startswith("ok") or len(other):
                bad.append(r)
            if g == "rest":
                ex = os.path.join(RES, f"exact_{key}.npz")
                st = os.path.join(RES, f"structure_{key}.csv")
                e_ok = os.path.exists(ex) and [str(i) for i in np.load(ex)["ids"]] == ids
                s_ok = os.path.exists(st) and {"kres_1", "kres_2"} <= set(pd.read_csv(st, nrows=1).columns)
                r["exact"], r["structure_kres"] = e_ok, s_ok
                if not e_ok:
                    bad.append({"file": key, "status": "exact file missing or misaligned"})
            rows.append(r)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nproblems:", len(bad))
    for b in bad:
        print(" ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
