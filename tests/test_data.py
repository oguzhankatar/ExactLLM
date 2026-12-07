"""Consistency of the released value tables, exact indices and instances."""
import glob
import json
import os
import sys
from math import comb

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from exact_fast import exact_fast  # noqa: E402
from textops import is_word, render  # noqa: E402

LLMS = ["qwen3_1p7b", "qwen3_4b", "qwen3_8b", "olmo2_1b", "olmo2_7b", "mistral_7b", "granite33_2b", "smollm3_3b",
        "phi4_mini"]
FILES = ([f"{m}_n12" for m in LLMS] + ["qwen3_1p7b_n16", "olmo2_1b_n16"]
         + [f"{r}_n{n}" for r in ("distilbert", "shapiqdb", "shapiqdb141", "soum") for n in (12, 16)])
COUNTS = {"n12": 200, "n16": 80, "distilbert_n12": 50, "distilbert_n16": 20, "shapiqdb_n12": 50,
          "shapiqdb_n16": 20, "shapiqdb141_n12": 50, "shapiqdb141_n16": 20, "soum_n12": 50, "soum_n16": 50}


def values(key):
    return np.load(os.path.join(ROOT, "values", key + ".npz"))


def exact(key):
    return np.load(os.path.join(ROOT, "results", f"exact_{key}.npz"))


def test_game_counts():
    llm = sum(len(values(f)["ids"]) for f in FILES if f.rsplit("_n", 1)[0] in LLMS)
    ref = sum(len(values(f)["ids"]) for f in FILES if f.rsplit("_n", 1)[0] not in LLMS)
    assert (llm, ref) == (1960, 310)
    for f in FILES:
        fam, n = f.rsplit("_n", 1)
        assert len(values(f)["ids"]) == COUNTS.get(f, COUNTS[f"n{n}"]), f


@pytest.mark.parametrize("key", FILES)
def test_table_shapes_and_alignment(key):
    z, e = values(key), exact(key)
    n = int(key.rsplit("_n", 1)[1])
    g = len(z["ids"])
    assert z["V"].shape == (g, 2 ** n) and np.isfinite(z["V"]).all()
    assert z["noise"].shape == z["idx_noise"].shape == (g, 256)
    assert list(e["ids"]) == list(z["ids"])
    assert e["SV"].shape == (g, n)
    assert e["SII"].shape == e["FSII"].shape == (g, n + comb(n, 2))


@pytest.mark.parametrize("key", FILES)
def test_efficiency(key):
    """Shapley values sum to v(N) - v(empty) on every game."""
    z, e = values(key), exact(key)
    gap = e["SV"].sum(1) - (z["V"][:, -1] - z["V"][:, 0])
    assert np.max(np.abs(gap)) < 1e-8 * max(1.0, np.max(np.abs(z["V"])))


@pytest.mark.parametrize("key", ["qwen3_8b_n12", "granite33_2b_n12", "distilbert_n12", "soum_n12", "olmo2_1b_n16"])
def test_exact_indices_recomputed(key):
    """The stored exact indices equal those recomputed from the Moebius transform of the table (FSII to the
    precision of the least-squares solution of shapiq's exact computer, used for N = 12)."""
    z, e = values(key), exact(key)
    for j in (0, len(z["ids"]) // 2, len(z["ids"]) - 1):
        r = exact_fast(z["V"][j], k=2)
        for k in ("SV", "SII", "FSII"):
            scale = np.max(np.abs(e[k][j]))
            tol = 1e-7 if k == "FSII" else 1e-10
            assert np.max(np.abs(r[k] - e[k][j])) <= tol * scale, (key, j, k)


@pytest.mark.parametrize("n", [12, 16])
def test_instances_and_full_text(n):
    inst = json.load(open(os.path.join(ROOT, "data", f"instances_n{n}.json"), encoding="utf-8"))["instances"]
    meta = json.load(open(os.path.join(ROOT, "values", f"qwen3_1p7b_n{n}.json"), encoding="utf-8"))["instances"]
    full = {m["id"]: m["full_text"] for m in meta}
    assert [x["id"] for x in inst] == [m["id"] for m in meta]
    for x in inst:
        segs = x["segments"]
        assert len(x["players"]) == x["n"] == n
        assert all(is_word(segs[s]["tokens"][i]) for s, i in x["players"])
        assert sum(is_word(t) for s in segs for t in s["tokens"]) == n
        text = [render(s["tokens"], s["space_before"], [True] * len(s["tokens"]), s["sst"]) for s in segs]
        assert text == full[x["id"]]


def test_metadata_records_revisions():
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    from revisions import MODELS
    for f in glob.glob(os.path.join(ROOT, "values", "*_n1[26].json")):
        meta = json.load(open(f, encoding="utf-8"))
        if "model" in meta:
            assert meta["revision"] == MODELS[meta["model"]], f
