"""The loader and the scoring protocol of the exactllm package."""
import os

import numpy as np
import pandas as pd
import pytest

import exactllm

shapiq = pytest.importorskip("shapiq")


def test_games_index():
    g = exactllm.games()
    assert len(g) == 1960 + 310
    assert set(g.family) == set(exactllm.LLMS + exactllm.REFERENCES)
    assert len(exactllm.games(["qwen3_8b"], 12)) == 200


def test_load_values_and_normalization():
    game, ex = exactllm.load("qwen3_8b", "sst2", 12, 7)
    assert game.n_players == 12
    z = np.load(os.path.join(exactllm.ROOT, "values", "qwen3_8b_n12.npz"))
    j = list(z["ids"]).index("sst2-n12-007")
    full = np.ones((1, 12), dtype=bool)
    empty = np.zeros((1, 12), dtype=bool)
    assert np.isclose(game(full)[0], z["V"][j, -1] - z["V"][j, 0])
    assert np.isclose(game(empty)[0], 0.0)
    one = np.zeros((1, 12), dtype=bool)
    one[0, 0] = True                                   # player 1 is the most significant bit
    assert np.isclose(game(one)[0], z["V"][j, 2 ** 11] - z["V"][j, 0])
    assert np.isclose(ex["SV"].sum(), z["V"][j, -1] - z["V"][j, 0])
    with pytest.raises(IndexError):
        exactllm.load("qwen3_8b", "sst2", 12, 50)


def test_exact_computer_agrees():
    from shapiq import ExactComputer
    game, ex = exactllm.load("olmo2_1b", "trec", 12, 3)
    sv = ExactComputer(game)(index="SV", order=1)
    assert np.allclose([sv[(i,)] for i in range(12)], ex["SV"], atol=1e-9)


def test_score_reproduces_stored_runs():
    from shapiq.approximator import KernelSHAP
    res = exactllm.score(lambda n, s: KernelSHAP(n=n, random_state=s), "SV", families=["qwen3_8b"], n=12,
                         budgets=[128], limit=3)
    runs = pd.read_csv(os.path.join(exactllm.ROOT, "results", "est_qwen3_8b_n12_rest.csv.gz"))
    runs = runs[(runs.estimator == "KernelSHAP") & (runs["index"] == "SV") & (runs.budget == 128)]
    for r in res.runs.itertuples():
        ref = runs[(runs.game == r.game) & (runs.seed == r.seed)].rel_mse.iloc[0]
        assert np.isclose(r.rse, ref, rtol=1e-6), (r.game, r.seed)
    assert res.summary.fail_rate.iloc[0] == 0


def test_score_reproduces_tree_proxy_runs():
    """Estimators with a tree surrogate (here RegressionMSR, XGBoost by default) reproduce the released runs."""
    from shapiq.approximator import RegressionMSR
    res = exactllm.score(lambda n, s: RegressionMSR(n=n, index="SV", random_state=s), "SV", families=["qwen3_8b"],
                         n=12, budgets=[256], seeds=2, limit=2)
    runs = pd.read_csv(os.path.join(exactllm.ROOT, "results", "est_qwen3_8b_n12_tree.csv.gz"))
    runs = runs[(runs.estimator == "RegressionMSR") & (runs["index"] == "SV") & (runs.budget == 256)]
    for r in res.runs.itertuples():
        ref = runs[(runs.game == r.game) & (runs.seed == r.seed)].rel_mse.iloc[0]
        assert np.isclose(r.rse, ref, rtol=1e-6), (r.game, r.seed)
