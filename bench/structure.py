# -*- coding: utf-8 -*-
"""Structural descriptors of exact value tables (numpy only).

For a table v on n players (index convention of measure.py):
  share_k      share of Var(v) carried by Walsh-Hadamard (Fourier) coefficients of order k (k = 1, 2, 3, >=4);
               the Fourier coefficients are an orthogonal decomposition of v under the uniform distribution, so
               1 - sum_{k<=d} share_k is the error of the best approximation of degree d (in squared L2, relative).
  s90, s99     number of nonzero-order Fourier coefficients needed for 90 / 99 % of Var(v) (spectral sparsity)
  rank_mid     epsilon-rank (tail energy <= 1e-2 of the total) of the mean-zeroed unfolding at the middle cut
               {1..n/2} | {n/2+1..n} of the word order
  kres_d       relative residual of the best fit of degree d (d = 1, 2; subset basis: constant, players, pairs) in the
               norm weighted by the Shapley kernel mu(S) ~ (n-1) / (C(n,|S|) |S| (n-|S|)) over 0 < |S| < n, the
               weighting of the regression estimators: sum mu (v - fit)^2 / sum mu (v - mean_mu v)^2
  noise_share  (noise rms)^2 / Var(v), with noise rms the root-mean-square difference of two evaluations, which
               estimates twice the noise variance of a single evaluation
  sv_top_share share of sum |SV| on the n/4 largest players
  pair_share   ||SII_pairs||^2 / (||SV||^2 + ||SII_pairs||^2)
  range_v      max v - min v
usage: python structure.py ../values/qwen3_1p7b_n12.npz   -> ../results/structure_<key>.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def fwht(v):
    """Orthonormal-free Walsh-Hadamard transform: f_T = 2^-n sum_x (-1)^{|x ∩ T|} v(x), same index convention."""
    a = np.array(v, dtype=np.float64).copy()
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(-1)
        h *= 2
    return a / len(a)


def popcount(n):
    return np.array([bin(i).count("1") for i in range(2 ** n)])


def eps_rank(M, eps=1e-2):
    s = np.linalg.svd(M, compute_uv=False) ** 2
    tail = np.cumsum(s[::-1])[::-1]          # tail[r] = sum_{j>=r} s_j
    tot = s.sum()
    if tot == 0:
        return 0
    return int(np.argmax(np.append(tail, 0)[1:] <= eps * tot) + 1) if tail[0] > eps * tot else 0


_KERNEL = {}


def kernel_basis(n):
    """Shapley-kernel weights over 0 < |S| < n and orthonormal bases of the weighted degree-1 and degree-2 fits."""
    if n not in _KERNEL:
        from math import comb
        X = ((np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)
        size = X.sum(1)
        mid = (size > 0) & (size < n)
        s = size[mid]
        mu = (n - 1) / (np.array([comb(n, int(k)) for k in s]) * s * (n - s))
        mu /= mu.sum()
        Xm = X[mid].astype(np.float64)
        cols1 = np.column_stack([np.ones(len(Xm)), Xm])
        i, j = np.triu_indices(n, 1)
        cols2 = np.column_stack([cols1, Xm[:, i] * Xm[:, j]])
        w = np.sqrt(mu)[:, None]
        _KERNEL[n] = (mid, mu, {1: np.linalg.qr(cols1 * w)[0], 2: np.linalg.qr(cols2 * w)[0]})
    return _KERNEL[n]


def kernel_residuals(v):
    n = int(round(np.log2(len(v))))
    mid, mu, Q = kernel_basis(n)
    x = v[mid]
    y = x * np.sqrt(mu)
    den = np.sum(mu * (x - np.sum(mu * x)) ** 2)
    return {f"kres_{d}": float((y @ y - np.sum((y @ Q[d]) ** 2)) / den) for d in (1, 2)}


def describe(v, noise_rms=np.nan, sv=None, sii=None):
    n = int(round(np.log2(len(v))))
    f = fwht(v)
    pc = popcount(n)
    e = f ** 2
    var = e[pc > 0].sum()
    out = {"n": n, "var": float(var), "range_v": float(v.max() - v.min())}
    for k in (1, 2, 3):
        out[f"share_{k}"] = float(e[pc == k].sum() / var)
    out["share_4p"] = float(e[pc >= 4].sum() / var)
    srt = np.sort(e[pc > 0])[::-1]
    c = np.cumsum(srt) / var
    out["s90"] = int(np.searchsorted(c, 0.90) + 1)
    out["s99"] = int(np.searchsorted(c, 0.99) + 1)
    h = n // 2
    M = (v - v.mean()).reshape(2 ** h, 2 ** (n - h))
    out["rank_mid"] = eps_rank(M, 1e-2)
    out["rank_mid_3"] = eps_rank(M, 1e-3)
    out.update(kernel_residuals(v))
    out["noise_share"] = float(noise_rms ** 2 / v.var()) if np.isfinite(noise_rms) else np.nan
    if sv is not None:
        a = np.sort(np.abs(sv))[::-1]
        out["sv_top_share"] = float(a[:max(1, n // 4)].sum() / a.sum())
    if sv is not None and sii is not None:
        p = np.sum(sii[n:] ** 2)
        out["pair_share"] = float(p / (p + np.sum(sv ** 2)))
    return out


def selftest():
    rng = np.random.default_rng(0)
    n = 6
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    w = rng.normal(size=n)
    add = X @ w                                    # additive game: all variance at order 1, rank_mid <= 2
    d = describe(add)
    assert abs(d["share_1"] - 1) < 1e-12 and d["rank_mid"] <= 2 and d["kres_1"] < 1e-12, d
    pair = add + 3 * X[:, 0] * X[:, 5]             # one cross-cut pair
    d = describe(pair)
    assert d["share_2"] > 0 and d["share_3"] < 1e-12 and d["kres_1"] > 0 and d["kres_2"] < 1e-12, d
    # Parseval: sum of squared Fourier coefficients times 2^n equals the mean of v^2
    v = rng.normal(size=2 ** n)
    assert abs((fwht(v) ** 2).sum() - np.mean(v ** 2)) < 1e-12
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        return selftest()
    path = sys.argv[1]
    key = os.path.splitext(os.path.basename(path))[0]
    z = np.load(path)
    ex_path = os.path.join(HERE, "..", "results", f"exact_{key}.npz")
    ex = np.load(ex_path) if os.path.exists(ex_path) else None
    rows = []
    for j, gid in enumerate(z["ids"]):
        nr = float(np.sqrt(np.mean(z["noise"][j] ** 2))) if "noise" in z else np.nan
        sv = sii = None
        if ex is not None:
            assert str(ex["ids"][j]) == str(gid)
            sv, sii = ex["SV"][j], ex["SII"][j]
        rows.append({"game": str(gid), "task": str(gid).split("-")[0], **describe(z["V"][j], nr, sv, sii)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "..", "results", f"structure_{key}.csv"), index=False)
    print(key, len(df))
    print(df.groupby("task")[["share_1", "share_2", "share_3", "share_4p", "s90", "rank_mid", "noise_share"]].median())


if __name__ == "__main__":
    main()
