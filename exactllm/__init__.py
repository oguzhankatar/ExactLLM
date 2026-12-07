# -*- coding: utf-8 -*-
"""ExactLLM: exhaustively evaluated language-model games as shapiq games, and the scoring protocol of the paper.

    import exactllm
    game, exact = exactllm.load("qwen3_8b", "sst2", 12, 7)       # shapiq.Game and its exact SV, SII, FSII
    exactllm.games()                                              # every available (family, n, game id)

    from shapiq.approximator import LeverageSHAP
    res = exactllm.score(lambda n, seed: LeverageSHAP(n=n, random_state=seed), "SV",
                         families=["qwen3_8b"], n=12, limit=20)
    res.summary                                                   # median RSE per budget, failure rate

The value tables (values/<family>_n<n>.npz) hold V[game, coalition] with player 1 the most significant bit of the
coalition index; the exact indices (results/exact_<family>_n<n>.npz) are aligned with the same game order.
Exact indices are scored on the players (SV) or on the pairs of players (SII, FSII), as in the paper.
"""
import itertools
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.environ.get("EXACTLLM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUDGETS = {12: [64, 128, 256, 512, 1024, 2048], 16: [256, 512, 1024, 2048, 4096, 8192, 16384]}
SEEDS = 3
ORDER = {"SV": 1, "SII": 2, "FSII": 2}
LLMS = ["qwen3_1p7b", "qwen3_4b", "qwen3_8b", "olmo2_1b", "olmo2_7b", "mistral_7b", "granite33_2b",
        "smollm3_3b", "phi4_mini"]
REFERENCES = ["distilbert", "shapiqdb", "shapiqdb141", "soum"]

__all__ = ["load", "games", "score", "TableGame", "BUDGETS", "LLMS", "REFERENCES"]
__version__ = "1.0.0"


def _game_class():
    import shapiq

    class TableGame(shapiq.Game):
        """A game read from a value table (normalized to v(empty) = 0, as in the paper)."""

        def __init__(self, v):
            self.v = np.asarray(v, dtype=np.float64)
            self.n = int(round(np.log2(len(self.v))))
            if 2 ** self.n != len(self.v):
                raise ValueError("a value table has length 2^n")
            self.w = 2 ** np.arange(self.n - 1, -1, -1, dtype=np.int64)
            super().__init__(n_players=self.n, normalize=True, normalization_value=float(self.v[0]), verbose=False)

        def value_function(self, coalitions):
            return self.v[np.asarray(coalitions, dtype=np.int64) @ self.w]

    return TableGame


def __getattr__(name):            # TableGame is built lazily so that importing exactllm does not import shapiq
    if name == "TableGame":
        return _game_class()
    raise AttributeError(name)


_CACHE = {}


def _values_dir():
    d = os.path.join(ROOT, "values")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no value tables in {d}: install exactllm from a clone of the repository "
                                "(pip install -e .) or set EXACTLLM_ROOT to the clone")
    return d


def _tables(family, n):
    key = (family, n)
    if key not in _CACHE:
        f = os.path.join(_values_dir(), f"{family}_n{n}.npz")
        if not os.path.exists(f):
            raise FileNotFoundError(f"no value table {f}")
        z = np.load(f)
        e = os.path.join(ROOT, "results", f"exact_{family}_n{n}.npz")
        ex = np.load(e) if os.path.exists(e) else None
        ids = [str(i) for i in z["ids"]]
        if ex is not None and [str(i) for i in ex["ids"]] != ids:
            raise RuntimeError(f"game order of {e} differs from its value table")
        _CACHE[key] = (ids, z["V"], ex)
    return _CACHE[key]


def games(families=None, n=None):
    """DataFrame of the available games: family, n, game id, task."""
    rows = []
    for f in sorted(os.listdir(_values_dir())):
        if not (f.endswith(".npz") and "_n1" in f) or f.startswith("validity_"):
            continue
        fam, nn = f[:-4].rsplit("_n", 1)
        if (families and fam not in families) or (n and int(nn) != n):
            continue
        for g in _tables(fam, int(nn))[0]:
            rows.append({"family": fam, "n": int(nn), "game": g, "task": g.split("-")[0]})
    return pd.DataFrame(rows)


def load(family, task, n, i):
    """The i-th game of a task (for example load("qwen3_8b", "sst2", 12, 7) is game sst2-n12-007) as a shapiq game,
    and a dict of its exact indices {"SV": array over players, "SII"/"FSII": array over players then pairs}."""
    ids, V, ex = _tables(family, n)
    cand = [j for j, g in enumerate(ids) if g.split("-")[0] == task]
    if not 0 <= i < len(cand):
        raise IndexError(f"{family} n={n} has {len(cand)} {task} games")
    j = cand[i]
    exact = {k: ex[k][j] for k in ("SV", "SII", "FSII")} if ex is not None else None
    return _game_class()(V[j]), exact


def _keys(n, order):
    k1 = [(i,) for i in range(n)]
    return k1 if order == 1 else k1 + list(itertools.combinations(range(n), 2))


def _scores(est, ex, n, order):
    from scipy.stats import spearmanr
    sel = np.arange(n) if order == 1 else np.arange(n, len(ex))
    k = max(1, n // 4) if order == 1 else 10
    e, x = est[sel], ex[sel]
    const = bool(np.ptp(e) == 0)
    top = len(set(np.argsort(-np.abs(e), kind="stable")[:k]) & set(np.argsort(-np.abs(x), kind="stable")[:k])) / k
    return {"rse": float(np.sum((e - x) ** 2) / np.sum(x ** 2)), "constant": const,
            "prec_at_k": np.nan if const else top,
            "spearman": np.nan if const else float(spearmanr(e, x).statistic)}


@dataclass
class Result:
    runs: pd.DataFrame          # one row per game, budget and seed
    per_game: pd.DataFrame      # mean over seeds; failed if any seed failed
    summary: pd.DataFrame       # per family and budget: median RSE over games, failure rate


def score(make_estimator, index, families=None, n=12, budgets=None, seeds=SEEDS, limit=0):
    """Score an estimator on the benchmark protocol.

    make_estimator(n, seed) returns a shapiq approximator for `index` ("SV", "SII" or "FSII"); it is run at every
    budget (default: the budgets of the paper) with seeds 0..seeds-1 on the games of `families` (default: the nine
    LLMs) with n players. A run fails if it raises or returns the same value for every scored entry; a game counts
    as failed for a budget if any seed failed. Compare `summary` with results/tables/leaderboard.csv."""
    import warnings
    order = ORDER[index]
    budgets = budgets or BUDGETS[n]
    rows = []
    TableGame = _game_class()
    for fam in families or LLMS:
        ids, V, ex = _tables(fam, n)
        if ex is None:
            raise RuntimeError(f"no exact indices for {fam} n={n}")
        for j, g in enumerate(ids[:limit] if limit else ids):
            for b in budgets:
                for s in range(seeds):
                    r = {"family": fam, "game": g, "budget": b, "seed": s}
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            iv = make_estimator(n, s).approximate(budget=b, game=TableGame(V[j]))
                        est = np.array([iv[k] for k in _keys(n, order)])
                        if not np.all(np.isfinite(est)):
                            raise FloatingPointError("non-finite estimate")
                        r.update(_scores(est, ex[index][j], n, order))
                        r["ok"] = not r["constant"]
                    except Exception as e:      # recorded, not hidden
                        r.update({"rse": np.nan, "ok": False, "error": f"{type(e).__name__}: {e}"[:160]})
                    rows.append(r)
    runs = pd.DataFrame(rows)
    pg = runs.groupby(["family", "game", "budget"]).agg(rse=("rse", "mean"), ok=("ok", "all")).reset_index()
    pg.loc[~pg.ok, "rse"] = np.nan
    summ = pg.groupby(["family", "budget"]).agg(rse_med=("rse", "median"),
                                                fail_rate=("ok", lambda o: 1 - o.mean())).reset_index()
    return Result(runs, pg, summ)
