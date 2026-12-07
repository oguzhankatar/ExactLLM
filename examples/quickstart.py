"""Load an exhaustively evaluated LLM game, check it against its exact indices and score an estimator.

usage: python examples/quickstart.py
"""
import json
import os

import numpy as np
from shapiq.approximator import KernelSHAP, RegressionMSR

import exactllm

# one game: Qwen3-8B on the eighth SST-2 sentence with 12 word players
game, exact = exactllm.load("qwen3_8b", "sst2", 12, 7)
inst = {x["id"]: x for x in json.load(open(os.path.join(exactllm.ROOT, "data", "instances_n12.json"),
                                           encoding="utf-8"))["instances"]}["sst2-n12-007"]
print("players:", [inst["segments"][s]["tokens"][t] for s, t in inst["players"]])
print("exact SV:", np.round(exact["SV"], 3))
print("efficiency: sum SV = %.4f, v(N) - v(empty) = %.4f" % (exact["SV"].sum(), game.v[-1] - game.v[0]))

# one estimate at 256 queries against the exact values
est = RegressionMSR(n=12, index="SV", random_state=0).approximate(budget=256, game=game)
sv = np.array([est[(i,)] for i in range(12)])
print("RegressionMSR, 256 queries: RSE = %.4f" % (np.sum((sv - exact["SV"]) ** 2) / np.sum(exact["SV"] ** 2)))

# the benchmark protocol on the first 10 games of one model: median RSE per budget and failure rate
res = exactllm.score(lambda n, seed: KernelSHAP(n=n, random_state=seed), "SV", families=["qwen3_8b"], n=12,
                     budgets=[128, 512, 2048], limit=10)
print(res.summary.to_string(index=False))
