# -*- coding: utf-8 -*-
"""Aggregate the estimator runs and structural descriptors into the numbers reported in the paper.

Conventions
  A configuration is (estimator, index). For each game, budget and configuration the score is the mean over seeds
  of the relative squared error (RSE); a configuration that failed on any seed counts as failed for that game, and a
  run whose estimate is the same for every scored key (for example all zero) counts as failed.
  Pooled statistics over games use the median. Ranks are computed per game among the configurations of one index
  (failed = worst rank, ties averaged) and then averaged over games.
  Tests treat an input as the unit: the games of one input on different models are not independent, so the paired
  tests use, per input, the mean over models of log10 RSE (200 inputs at n = 12, 80 at n = 16), and the bootstrap
  resamples inputs.
  Equivalent configurations: paired KernelSHAP gives the same Shapley values as second-order PolySHAP (Fumagalli
  et al., 2026), and kADD-SHAP with k = 2 fits the same second-order regression; on the benchmark the estimates of
  KernelSHAP-paired, PolySHAP-paired and kADD-SHAP-paired, and of PolySHAP and kADD-SHAP, agree to numerical precision
  at every budget except the underdetermined n = 12, B = 64. They are listed in the leaderboard but ranked, tested
  and used for transfer as one configuration (the first name), so that copies do not count twice.
  Transfer: for a source S and an LLM target M, the configurations of one index that run at a budget everywhere are
  ordered by their median RSE on S and on M; agreement is Kendall's tau, and the regret of choosing on S is
  RSE_M(best on S) / RSE_M(best on M), both medians over the games of M. Sources are the reference families (soum;
  distilbert and shapiqdb, which hold sentiment sentences only) and the other LLMs. In the setting "all" the games
  of every task are used; in the setting "sst2" sources and targets are restricted to sentiment games, so that the
  LLM sources and the DistilBERT games cover the same task.

usage: python analyze.py   -> ../results/tables/*.csv
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
VAL = os.path.join(HERE, "..", "values")
MODELS = ["qwen3_1p7b", "qwen3_4b", "qwen3_8b", "olmo2_1b", "olmo2_7b", "mistral_7b", "granite33_2b",
          "smollm3_3b", "phi4_mini"]
REFS = ["soum", "distilbert", "shapiqdb", "shapiqdb141"]
LABEL = {"qwen3_1p7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B", "olmo2_1b": "OLMo-2-1B",
         "olmo2_7b": "OLMo-2-7B", "mistral_7b": "Mistral-7B", "granite33_2b": "Granite-3.3-2B",
         "smollm3_3b": "SmolLM3-3B", "phi4_mini": "Phi-4-mini", "soum": "SOUM", "distilbert": "DistilBERT (log-odds)",
         "shapiqdb": "DistilBERT (shapiq 1.9)", "shapiqdb141": "DistilBERT (shapiq 1.4)"}
DESCR = ["share_1", "share_2", "share_3", "share_4p", "kres_1", "kres_2", "s90", "rank_mid", "noise_share",
         "sv_top_share", "pair_share"]
GROUPS = ("rest", "tree", "proxy")
EQUIV = {"PolySHAP-paired | SV": "KernelSHAP-paired | SV", "kADD-SHAP-paired | SV": "KernelSHAP-paired | SV",
         "kADD-SHAP | SV": "PolySHAP | SV"}          # copy -> configuration it is ranked as


def distinct(pg):
    return pg[~pg.config.isin(list(EQUIV))]


def load_est(key):
    parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, f"est_{key}_*.csv.gz")))
             if not f.endswith("_test.csv.gz")]
    if len(parts) < len(GROUPS):
        return None
    df = pd.concat(parts, ignore_index=True)
    df["family"] = key.rsplit("_n", 1)[0]
    df["config"] = df["estimator"] + " | " + df["index"]
    return df


def per_game(df):
    """Mean over seeds; failed if any seed failed."""
    df = df.copy()
    df["good"] = (df.status == "ok") & ~df.constant.fillna(False).astype(bool)
    g = df.groupby(["family", "n", "game", "task", "index", "estimator", "config", "budget"])
    out = g.agg(rse=("rel_mse", "mean"), prec=("prec_at_k", "mean"), rho=("spearman", "mean"),
                ok=("good", "all"), queries=("queries", "mean"), evals=("evals", "mean"),
                seconds=("seconds", "mean")).reset_index()
    out.loc[~out.ok, ["rse", "prec", "rho"]] = np.nan
    return out


def leaderboard(pg):
    rows = []
    for (fam, n, index, budget), d in pg.groupby(["family", "n", "index", "budget"]):
        piv = d.pivot_table(index="game", columns="config", values="rse", dropna=False)
        rk = piv[[c for c in piv.columns if c not in EQUIV]].rank(axis=1, method="average", na_option="bottom")
        for c in piv.columns:
            x = piv[c]
            dd = d[d.config == c]
            rc = rk[EQUIV.get(c, c)]
            rows.append({"family": fam, "n": n, "index": index, "budget": budget, "config": c,
                         "same_as": EQUIV.get(c, ""),
                         "estimator": c.split(" | ")[0], "rse_med": float(x.median()) if x.notna().any() else np.nan,
                         "rse_q1": float(x.quantile(.25)) if x.notna().any() else np.nan,
                         "rse_q3": float(x.quantile(.75)) if x.notna().any() else np.nan,
                         "fail_rate": float(x.isna().mean()), "mean_rank": float(rc.mean()),
                         "win_rate": float((rc == rk.min(axis=1)).mean()),
                         "prec_med": float(dd.prec.median()), "rho_med": float(dd.rho.median()),
                         "queries_med": float(dd.queries.median()), "sec_med": float(dd.seconds.median())})
    return pd.DataFrame(rows)


def transfer(pg, n, budgets):
    rows = []
    for setting in ("all", "sst2"):
        d = distinct(pg)
        d = d[(d.n == n) & (d.budget.isin(budgets))]
        if setting == "sst2":
            d = d[(d.task == "sst2") | (d.family == "soum")]
        med = d.groupby(["family", "index", "budget", "config"]).rse.median().unstack("family")
        llm = [m for m in MODELS if m in med]
        for (index, b), tab in med.groupby(level=["index", "budget"]):
            tab = tab.droplevel(["index", "budget"])
            tab = tab[[c for c in tab if c in llm or c in REFS]].dropna(how="any")
            if len(tab) < 3:
                continue
            for src in REFS + llm:
                if src not in tab:
                    continue
                for dst in llm:
                    if dst == src:
                        continue
                    pick = tab[src].idxmin()
                    rows.append({"n": n, "setting": setting, "index": index, "budget": b, "source": src,
                                 "grp": src if src in REFS else "llm", "target": dst,
                                 "tau": float(kendalltau(tab[src], tab[dst]).statistic), "pick": pick,
                                 "best": tab[dst].idxmin(), "regret": float(tab.loc[pick, dst] / tab[dst].min()),
                                 "n_configs": len(tab)})
    return pd.DataFrame(rows)


def difficulty(pg, st, budget=512):
    rows = []
    d = pg[(pg.budget == budget) & (pg.n == 12) & pg.family.isin(MODELS)].merge(
        st, on=["family", "game"], how="inner")
    for c, x in d.groupby("config"):
        x = x[np.isfinite(x.rse) & (x.rse > 0)]
        if len(x) < 30:
            continue
        r = {"config": c}
        for k in DESCR:
            if k in x and x[k].notna().sum() > 30:
                r[k] = float(spearmanr(np.log10(x.rse), x[k], nan_policy="omit").statistic)
        for k in DESCR:                                   # the same correlation within each model
            if k in x:
                w = [spearmanr(np.log10(y.rse), y[k], nan_policy="omit").statistic
                     for _, y in x.groupby("family") if y[k].notna().sum() > 30]
                if w:
                    r[k + "_within_min"], r[k + "_within_max"] = float(np.min(w)), float(np.max(w))
        rows.append(r)
    return pd.DataFrame(rows)


def holm(ps):
    """Holm step-down over the testable p values; untestable (NaN) comparisons keep NaN and do not count in m."""
    ok = sorted([(c, p) for c, p in ps if np.isfinite(p)], key=lambda t: t[1])
    m, run, adj = len(ok), 0.0, {}
    for i, (c, p) in enumerate(ok):
        run = max(run, min(1.0, (m - i) * p))
        adj[c] = run
    return [(c, p, adj.get(c, np.nan)) for c, p in ps]


def pooled(pg, n=12, reps=1000, seed=0):
    """All LLM games of size n pooled. Per index and budget: median RSE over games with a bootstrap 95% CI over
    inputs, mean rank, the Friedman test and one-sided Wilcoxon signed-rank tests of the configuration with the
    smallest median RSE among the configurations that never failed against each other one (Holm-corrected), on the
    per-input mean over models of log10 RSE. A configuration that failed on some games is compared on the inputs
    where both ran on every model; the Friedman test uses the configurations that never failed."""
    from scipy.stats import friedmanchisquare, wilcoxon
    rng = np.random.default_rng(seed)
    rows, tests = [], []
    d0 = distinct(pg)
    d0 = d0[(d0.n == n) & d0.family.isin(MODELS)].copy()
    d0["block"] = d0.family + "/" + d0.game
    for (index, budget), d in d0.groupby(["index", "budget"]):
        piv = d.pivot_table(index="block", columns="config", values="rse", dropna=False)
        rk = piv.rank(axis=1, method="average", na_option="bottom")
        inp = piv.index.str.split("/").str[1].to_numpy()
        ui = np.unique(inp)
        rows_of = [np.flatnonzero(inp == u) for u in ui]
        boot = rng.integers(0, len(ui), size=(reps, len(ui)))
        sels = [np.concatenate([rows_of[i] for i in boot[t]]) for t in range(reps)]
        for c in piv.columns:
            x = piv[c].to_numpy()
            r = rk[c].to_numpy()
            ok = np.isfinite(x)
            med = np.nanmedian(x) if ok.any() else np.nan
            bm = np.array([np.median(x[sel]) for sel in sels]) if ok.all() else np.full(reps, np.nan)
            br = np.array([r[sel].mean() for sel in sels])
            rows.append({"n": n, "index": index, "budget": budget, "config": c, "games": len(piv),
                         "inputs": len(ui), "fail_rate": float(1 - ok.mean()), "rse_med": float(med),
                         "rse_lo": float(np.nanpercentile(bm, 2.5)) if ok.all() else np.nan,
                         "rse_hi": float(np.nanpercentile(bm, 97.5)) if ok.all() else np.nan,
                         "mean_rank": float(r.mean()), "rank_lo": float(np.percentile(br, 2.5)),
                         "rank_hi": float(np.percentile(br, 97.5)),
                         "win_rate": float((rk[c] == rk.min(axis=1)).mean())})
        full = piv.dropna(axis=1, how="any")
        if full.shape[1] >= 3:
            best = full.median().idxmin()
            lg = np.log10(full.clip(lower=1e-300)).groupby(inp).mean()      # per input, mean over models
            fr = friedmanchisquare(*[lg[c].to_numpy() for c in lg.columns])
            ps, used = [], {}
            for c in piv.columns:     # every other configuration, on the inputs where both ran on every model
                if c == best:
                    continue
                pair = piv[[best, c]]
                good = pair.notna().all(axis=1).groupby(inp).all()
                keep = np.isin(inp, good[good].index.to_numpy())
                lp = np.log10(pair[keep].clip(lower=1e-300)).groupby(inp[keep]).mean()
                dd = lp[best] - lp[c]
                p = float(wilcoxon(lp[best], lp[c], alternative="less").pvalue) \
                    if len(lp) >= 10 and np.any(dd != 0) else np.nan
                ps.append((c, p))
                used[c] = len(lp)
            for c, p, pa in holm(ps):
                tests.append({"n": n, "index": index, "budget": budget, "best": best, "other": c,
                              "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue),
                              "wilcoxon_p": p, "holm_p": pa, "inputs": used[c], "games": len(full),
                              "testable": bool(np.isfinite(p))})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def main():
    os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
    keys = sorted({os.path.basename(f)[4:].rsplit("_", 1)[0] for f in glob.glob(os.path.join(RES, "est_*.csv.gz"))
                   if "_test" not in f})
    dfs = [d for d in (load_est(k) for k in keys) if d is not None]
    pg = per_game(pd.concat(dfs, ignore_index=True))
    sts = []
    for k in keys:
        f = os.path.join(RES, f"structure_{k}.csv")
        if os.path.exists(f):
            s = pd.read_csv(f)
            s["family"] = k.rsplit("_n", 1)[0]
            sts.append(s)
    st = pd.concat(sts, ignore_index=True)
    lb = leaderboard(pg)
    tr = pd.concat([transfer(pg, 12, [64, 128, 256, 512, 1024, 2048]),
                    transfer(pg, 16, [256, 512, 1024, 2048, 4096, 8192, 16384])], ignore_index=True)
    dif = difficulty(pg, st.drop(columns=["task", "n"]))
    lb.to_csv(os.path.join(RES, "tables", "leaderboard.csv"), index=False)
    tr.to_csv(os.path.join(RES, "tables", "transfer.csv"), index=False)
    dif.to_csv(os.path.join(RES, "tables", "difficulty.csv"), index=False)
    st.to_csv(os.path.join(RES, "tables", "structure_all.csv"), index=False)
    pg.to_csv(os.path.join(RES, "tables", "per_game.csv.gz"), index=False)
    for n in (12, 16):
        pl, te = pooled(pg, n=n)
        if len(pl):
            pl.to_csv(os.path.join(RES, "tables", f"pooled_llm_n{n}.csv"), index=False)
            te.to_csv(os.path.join(RES, "tables", f"tests_llm_n{n}.csv"), index=False)
    # console summary
    pd.set_option("display.width", 200)
    for index in ("SV", "SII", "FSII"):
        x = lb[(lb["index"] == index) & (lb.n == 12)]
        print(f"\n=== {index}: median RSE (rows: config, cols: family) at B=512")
        print(x[x.budget == 512].pivot_table(index="config", columns="family", values="rse_med").round(4))
    print("\n=== structure medians")
    print(st.groupby(["family", "n"])[["share_1", "share_2", "share_3", "share_4p", "s90", "rank_mid",
                                         "noise_share"]].median().round(3))
    if not tr.empty:
        print("\n=== transfer: mean tau by source")
        print(tr[tr.n == 12].groupby(["setting", "index", "budget", "grp"]).tau.median().unstack().round(2))
        print(tr[tr.n == 12].groupby(["setting", "index", "grp"]).regret.agg(["median", "max"]).round(2))


if __name__ == "__main__":
    main()
