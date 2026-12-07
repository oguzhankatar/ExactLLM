# -*- coding: utf-8 -*-
"""Error floor of the exact indices implied by the measured evaluation noise.

The indices are linear in v, I(v) = A v, so if a table holds v + e with independent errors e(S) of variance s^2, the
exact indices computed from it are off by A e, with expected squared norm s^2 ||A||_F^2. With s^2 = noise_rms^2 / 2
(the noise rms is the rms difference of two evaluations), the expected RSE of the table's own indices is
s^2 ||A||_F^2 / ||I(v)||^2. Scored entries as in the benchmark: players for SV, pairs for SII and FSII.

||A||_F^2 does not depend on the game. All three indices are symmetric, so ||A e_U||^2, summed over the scored entries,
depends only on |U|, and ||A||_F^2 = sum_u C(N, u) ||A e_U||^2 with one coalition U of each size u (N + 1 evaluations
of exact_fast). For SV and SII this reproduces the closed forms
    SV : (2 / N) sum_{k=0}^{N-1} 1 / C(N-1, k)
    SII: C(N, 2) * 4 / (N-1)^2 * sum_{k=0}^{N-2} 1 / C(N-2, k),
which the script checks.
The batch dependence measured in the paper need not be independent across coalitions; this is the floor under the
assumption that it is.

usage: python noise_floor.py   -> ../results/tables/noise_floor.csv
"""
import os
import sys
from math import comb

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exact_fast import exact_fast  # noqa: E402

VAL = os.path.join(HERE, "..", "values")
RES = os.path.join(HERE, "..", "results")
MODELS = ["qwen3_1p7b", "qwen3_4b", "qwen3_8b", "olmo2_1b", "olmo2_7b", "mistral_7b", "granite33_2b",
          "smollm3_3b", "phi4_mini"]


def scored(ix, n):
    return {"SV": np.asarray(ix["SV"]), "SII": np.asarray(ix["SII"])[n:], "FSII": np.asarray(ix["FSII"])[n:]}


def frob2(n):
    """||A||_F^2 of the scored entries of each index, exactly, from one basis coalition per size."""
    out = {"SV": 0.0, "SII": 0.0, "FSII": 0.0}
    for u in range(n + 1):
        e = np.zeros(2 ** n)
        e[(2 ** u - 1) << (n - u)] = 1.0            # players 1..u (player 1 = most significant bit)
        ie = scored(exact_fast(e, k=2), n)
        for k in out:
            out[k] += comb(n, u) * float(np.sum(ie[k] ** 2))
    sv = 2.0 / n * sum(1.0 / comb(n - 1, k) for k in range(n))
    sii = comb(n, 2) * 4.0 / (n - 1) ** 2 * sum(1.0 / comb(n - 2, k) for k in range(n - 1))
    assert abs(out["SV"] / sv - 1) < 1e-9 and abs(out["SII"] / sii - 1) < 1e-9, (out, sv, sii)
    return out


def main():
    rows = []
    c = {n: frob2(n) for n in (12, 16)}
    print({n: {k: round(x, 4) for k, x in v.items()} for n, v in c.items()})
    for key in [f"{m}_n12" for m in MODELS] + ["qwen3_1p7b_n16", "olmo2_1b_n16"]:
        z = np.load(os.path.join(VAL, key + ".npz"))
        ex = np.load(os.path.join(RES, f"exact_{key}.npz"))
        n = int(round(np.log2(z["V"].shape[1])))
        assert (z["ids"] == ex["ids"]).all(), key
        for j, g in enumerate(z["ids"]):
            s2 = np.mean(z["noise"][j] ** 2) / 2
            den = {k: float(np.sum(ex[k][j][(0 if k == "SV" else n):] ** 2)) for k in ("SV", "SII", "FSII")}
            rows.append({"key": key, "n": n, "game": str(g)} | {f"floor_{k}": s2 * c[n][k] / den[k] for k in den})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "tables", "noise_floor.csv"), index=False)
    print(d.groupby("n")[["floor_SV", "floor_SII", "floor_FSII"]].median())
    print(d.groupby("n")[["floor_SV", "floor_SII", "floor_FSII"]].quantile(0.95))


if __name__ == "__main__":
    main()
