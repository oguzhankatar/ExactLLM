# -*- coding: utf-8 -*-
"""Exact SV, SII (orders 1-2) and FSII (order 2) from the Moebius (Harsanyi) dividends in O(n 2^n) memory.

shapiq's ExactComputer builds dense 2^n x 2^n matrices for some indices (32 GiB at n = 16), so for n > 12 the
indices are computed from the dividends m(T) instead:
  SV_i        = sum_{T contains i} m(T) / |T|
  SII(S)      = sum_{T contains S} m(T) / (|T| - |S| + 1)                         (Grabisch and Roubens 1999)
  FSII_k(S)   = m(S) + (-1)^{k-|S|} |S|/(k+|S|) C(k,|S|) sum_{T > S, |T| > k} C(|T|-1,k)/C(|T|+k-1,k+|S|) m(T)
                for 1 <= |S| <= k                                                 (Tsai, Yeh and Ravikumar 2023)
selftest() checks all three against shapiq's ExactComputer on random games and returns the largest deviation.
Index convention as in measure.py (player 1 = most significant bit).
"""
import itertools
from math import comb

import numpy as np


def moebius(v):
    m = np.array(v, dtype=np.float64).copy()
    n = int(round(np.log2(len(m))))
    for b in range(n):                       # subtract along each bit: m(S) = sum_{T<=S} (-1)^{|S-T|} v(T)
        step = 1 << b
        m = m.reshape(-1, 2, step)
        m[:, 1, :] -= m[:, 0, :]
        m = m.reshape(-1)
    return m


def exact_fast(v, k=2):
    n = int(round(np.log2(len(v))))
    m = moebius(v)
    idx = np.arange(2 ** n)
    size = np.array([bin(i).count("1") for i in idx])
    bit = [(idx >> (n - 1 - i)) & 1 for i in range(n)]          # player i in coalition
    pairs = list(itertools.combinations(range(n), 2))
    sv = np.array([np.sum(m[bit[i] == 1] / size[bit[i] == 1]) for i in range(n)])
    sii2 = []
    for i, j in pairs:
        sel = (bit[i] == 1) & (bit[j] == 1)
        sii2.append(np.sum(m[sel] / (size[sel] - 1)))
    sii = np.concatenate([sv, sii2])

    def fsii(S):
        s = len(S)
        sel = np.ones(2 ** n, bool)
        for i in S:
            sel &= bit[i] == 1
        code = sum(1 << (n - 1 - i) for i in S)
        big = sel & (size > k)
        w = np.array([comb(int(t) - 1, k) / comb(int(t) + k - 1, k + s) for t in size[big]])
        return m[code] + (-1) ** (k - s) * s / (k + s) * comb(k, s) * np.sum(w * m[big])
    fs = np.array([fsii((i,)) for i in range(n)] + [fsii(p) for p in pairs])
    return {"SV": sv, "SII": sii, "FSII": fs}


def selftest(ns=(4, 7, 10, 12), reps=3):
    import shapiq
    from estimators import TableGame, exact_values
    rng = np.random.default_rng(0)
    worst = 0.0
    for n in ns:
        for _ in range(reps):
            v = rng.normal(size=2 ** n) * rng.uniform(0.1, 10)
            a, b = exact_values(v), exact_fast(v)
            for key in ("SV", "SII", "FSII"):
                d = np.max(np.abs(a[key] - b[key])) / max(1e-12, np.max(np.abs(a[key])))
                worst = max(worst, d)
    return worst


if __name__ == "__main__":
    print("largest relative deviation from shapiq:", selftest())
