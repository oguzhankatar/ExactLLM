# -*- coding: utf-8 -*-
"""Lookup-table games, exact reference values and the estimator line-up (shapiq 1.9.0).

A value table V of length 2^n uses the coalition index convention of measure.py (player 1 = most significant bit).
Every configuration uses the shapiq defaults; "-paired" variants switch on the pairing trick (paired sampling of a
coalition and its complement), the only option changed. Each entry names the process group it runs in:
  rest   sampling, regression and SPEX (numba/galois)
  tree   estimators with a tree surrogate (OddSHAP, RegressionMSR, ProxySHAP; LightGBM/XGBoost)
  proxy  ProxySPEX (LightGBM with hyperparameter search, the slowest)
On Windows, LightGBM and the numba code of SPEX in one worker process end in an access violation (OpenMP runtimes).
"""
import numpy as np
import shapiq
from shapiq.approximator import (SHAPIQ, SPEX, SVARM, SVARMIQ, InconsistentKernelSHAPIQ, KernelSHAP, KernelSHAPIQ,
                                 LeverageSHAP, OddSHAP, OwenSamplingSV, PermutationSamplingSII, PermutationSamplingSV,
                                 PolySHAP, ProxySHAP, ProxySPEX, RegressionFSII, RegressionMSR, StratifiedSamplingSV,
                                 UnbiasedKernelSHAP, kADDSHAP)

SHAPIQ_VERSION = "1.9.0"
assert shapiq.__version__ == SHAPIQ_VERSION, shapiq.__version__



def proxyspex(n, index, order, seed):
    """ProxySPEX with the default proxy of shapiq 1.9.0 (LightGBM in a 5-fold grid search over the default grid,
    seeded with the run seed), built here only to set n_jobs=1: LightGBM otherwise starts one thread per core in
    each of the parallel workers, which gives identical estimates about 40 times slower."""
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import GridSearchCV
    from shapiq.approximator.proxy._models import _LIGHTGBM_DECODER_GRID
    pm = GridSearchCV(estimator=LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1),
                      param_grid=_LIGHTGBM_DECODER_GRID, scoring="r2", cv=5, verbose=0, n_jobs=1)
    return ProxySPEX(n=n, index=index, max_order=order, random_state=seed, proxy_model=pm)


# (name, index, order, group, constructor(n, seed)); index is the target index, order the largest interaction order
ESTIMATORS = [
    # Shapley values
    ("PermutationSampling", "SV", 1, "rest", lambda n, s: PermutationSamplingSV(n=n, random_state=s)),
    ("StratifiedSampling", "SV", 1, "rest", lambda n, s: StratifiedSamplingSV(n=n, random_state=s)),
    ("OwenSampling", "SV", 1, "rest", lambda n, s: OwenSamplingSV(n=n, random_state=s)),
    ("SVARM", "SV", 1, "rest", lambda n, s: SVARM(n=n, random_state=s)),
    ("KernelSHAP", "SV", 1, "rest", lambda n, s: KernelSHAP(n=n, random_state=s)),
    ("KernelSHAP-paired", "SV", 1, "rest", lambda n, s: KernelSHAP(n=n, pairing_trick=True, random_state=s)),
    ("UnbiasedKernelSHAP", "SV", 1, "rest", lambda n, s: UnbiasedKernelSHAP(n=n, random_state=s)),
    ("LeverageSHAP", "SV", 1, "rest", lambda n, s: LeverageSHAP(n=n, random_state=s)),   # paired by default
    ("kADD-SHAP", "SV", 1, "rest", lambda n, s: kADDSHAP(n=n, max_order=2, random_state=s)),
    ("kADD-SHAP-paired", "SV", 1, "rest",
     lambda n, s: kADDSHAP(n=n, max_order=2, pairing_trick=True, random_state=s)),
    ("PolySHAP", "SV", 1, "rest", lambda n, s: PolySHAP(n=n, random_state=s)),            # order 2 by default
    ("PolySHAP-paired", "SV", 1, "rest", lambda n, s: PolySHAP(n=n, pairing_trick=True, random_state=s)),
    ("SPEX", "SV", 1, "rest", lambda n, s: SPEX(n=n, index="SV", max_order=1, random_state=s)),
    ("OddSHAP", "SV", 1, "tree", lambda n, s: OddSHAP(n=n, random_state=s)),
    ("RegressionMSR", "SV", 1, "tree", lambda n, s: RegressionMSR(n=n, index="SV", random_state=s)),
    ("ProxySHAP", "SV", 1, "tree", lambda n, s: ProxySHAP(n=n, max_order=1, index="SV", random_state=s)),
    ("ProxySPEX", "SV", 1, "proxy", lambda n, s: proxyspex(n, "SV", 1, s)),
    # Shapley interaction index, order 2
    ("PermutationSampling", "SII", 2, "rest",
     lambda n, s: PermutationSamplingSII(n=n, max_order=2, index="SII", random_state=s)),
    ("SHAP-IQ", "SII", 2, "rest", lambda n, s: SHAPIQ(n=n, max_order=2, index="SII", random_state=s)),
    ("SVARM-IQ", "SII", 2, "rest", lambda n, s: SVARMIQ(n=n, max_order=2, index="SII", random_state=s)),
    ("KernelSHAP-IQ", "SII", 2, "rest", lambda n, s: KernelSHAPIQ(n=n, max_order=2, index="SII", random_state=s)),
    ("KernelSHAP-IQ-paired", "SII", 2, "rest",
     lambda n, s: KernelSHAPIQ(n=n, max_order=2, index="SII", pairing_trick=True, random_state=s)),
    ("Inc.KernelSHAP-IQ", "SII", 2, "rest",
     lambda n, s: InconsistentKernelSHAPIQ(n=n, max_order=2, index="SII", random_state=s)),
    ("Inc.KernelSHAP-IQ-paired", "SII", 2, "rest",
     lambda n, s: InconsistentKernelSHAPIQ(n=n, max_order=2, index="SII", pairing_trick=True, random_state=s)),
    ("SPEX", "SII", 2, "rest", lambda n, s: SPEX(n=n, index="SII", max_order=2, random_state=s)),
    ("ProxySHAP", "SII", 2, "tree", lambda n, s: ProxySHAP(n=n, max_order=2, index="SII", random_state=s)),
    ("ProxySPEX", "SII", 2, "proxy", lambda n, s: proxyspex(n, "SII", 2, s)),
    # Faithful Shapley interaction index, order 2
    ("RegressionFSII", "FSII", 2, "rest", lambda n, s: RegressionFSII(n=n, max_order=2, random_state=s)),
    ("RegressionFSII-paired", "FSII", 2, "rest",
     lambda n, s: RegressionFSII(n=n, max_order=2, pairing_trick=True, random_state=s)),
    ("SHAP-IQ", "FSII", 2, "rest", lambda n, s: SHAPIQ(n=n, max_order=2, index="FSII", random_state=s)),
    ("SVARM-IQ", "FSII", 2, "rest", lambda n, s: SVARMIQ(n=n, max_order=2, index="FSII", random_state=s)),
    ("SPEX", "FSII", 2, "rest", lambda n, s: SPEX(n=n, index="FSII", max_order=2, random_state=s)),
    ("ProxySHAP", "FSII", 2, "tree", lambda n, s: ProxySHAP(n=n, max_order=2, index="FSII", random_state=s)),
    ("ProxySPEX", "FSII", 2, "proxy", lambda n, s: proxyspex(n, "FSII", 2, s)),
]
GROUPS = ("rest", "tree", "proxy")
# estimator family of every estimator name (Table 2 of the paper; the figures colour by it)
FAMILY = {
    "PermutationSampling": "sampling", "StratifiedSampling": "sampling", "OwenSampling": "sampling",
    "SVARM": "sampling", "SVARM-IQ": "sampling", "SHAP-IQ": "sampling", "UnbiasedKernelSHAP": "sampling",
    "KernelSHAP": "regression", "KernelSHAP-paired": "regression", "LeverageSHAP": "regression",
    "kADD-SHAP": "regression", "kADD-SHAP-paired": "regression", "PolySHAP": "regression",
    "PolySHAP-paired": "regression", "OddSHAP": "regression", "KernelSHAP-IQ": "regression",
    "KernelSHAP-IQ-paired": "regression", "Inc.KernelSHAP-IQ": "regression", "Inc.KernelSHAP-IQ-paired": "regression",
    "RegressionFSII": "regression", "RegressionFSII-paired": "regression",
    "RegressionMSR": "tree proxy", "ProxySHAP": "tree proxy", "ProxySPEX": "tree proxy",
    "SPEX": "sparse transform",
}
assert {e[0] for e in ESTIMATORS} == set(FAMILY)
INDICES = [("SV", 1), ("SII", 2), ("FSII", 2)]


class TableGame(shapiq.Game):
    """A game read from a value table; counts the distinct coalitions it is asked for."""

    def __init__(self, v):
        self.v = np.asarray(v, dtype=np.float64)
        self.n = int(round(np.log2(len(self.v))))
        assert 2 ** self.n == len(self.v)
        self.w = 2 ** np.arange(self.n - 1, -1, -1, dtype=np.int64)
        super().__init__(n_players=self.n, normalize=True, normalization_value=float(self.v[0]), verbose=False)

    def value_function(self, coalitions):
        return self.v[np.asarray(coalitions, dtype=np.int64) @ self.w]


def keys_of(n, order):
    """Interaction keys used for scoring: all players for order 1, all pairs and singletons for order 2."""
    import itertools
    k1 = [(i,) for i in range(n)]
    if order == 1:
        return k1
    return k1 + list(itertools.combinations(range(n), 2))


def exact_values(v):
    """Exact SV, SII (orders 1-2) and FSII (orders 1-2) as arrays over keys_of(n, order)."""
    g = TableGame(v)
    ex = shapiq.ExactComputer(game=g, n_players=g.n)
    out = {}
    for idx, order in INDICES:
        iv = ex(idx, order)
        out[idx] = np.array([iv[k] for k in keys_of(g.n, order)])
    return out


def as_array(iv, n, order):
    return np.array([iv[k] for k in keys_of(n, order)])
