# -*- coding: utf-8 -*-
"""Measure every model of the benchmark in sequence, skipping finished value files; waits for an idle GPU first.

usage: python run_all.py            (log appended to ../values/run_log.txt)
"""
import datetime
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VAL = os.path.join(HERE, "..", "values")
LOG = os.path.join(VAL, "run_log.txt")

MODELS = [  # (hf id, key, batch)
    ("Qwen/Qwen3-1.7B", "qwen3_1p7b", 64),
    ("allenai/OLMo-2-0425-1B-Instruct", "olmo2_1b", 64),
    ("Qwen/Qwen3-4B", "qwen3_4b", 64),
    ("mistralai/Mistral-7B-Instruct-v0.3", "mistral_7b", 32),
    ("allenai/OLMo-2-1124-7B-Instruct", "olmo2_7b", 32),
    ("Qwen/Qwen3-8B", "qwen3_8b", 32),
    ("ibm-granite/granite-3.3-2b-instruct", "granite33_2b", 64),
    ("HuggingFaceTB/SmolLM3-3B", "smollm3_3b", 64),
    ("microsoft/Phi-4-mini-instruct", "phi4_mini", 64),
]
JOBS = [(m, k, b, 12) for m, k, b in MODELS] + [
    ("Qwen/Qwen3-1.7B", "qwen3_1p7b", 64, 16),
    ("allenai/OLMo-2-0425-1B-Instruct", "olmo2_1b", 64, 16),
]


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def gpu_busy():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60).stdout.strip().split(",")
        return int(q[0]) > 4000 or int(q[1]) > 20
    except (subprocess.TimeoutExpired, ValueError, IndexError):   # nvidia-smi occasionally hangs under load
        return True


def main():
    for attempt in range(1, 4):                 # failed jobs (crash, model not yet downloaded) are retried
        pending = [j for j in JOBS if not os.path.exists(os.path.join(VAL, f"{j[1]}_n{j[3]}.npz"))]
        if not pending:
            break
        if attempt > 1:
            log(f"pass {attempt}: {len(pending)} pending, waiting 10 min")
            time.sleep(600)
        for model, key, batch, n in pending:
            while gpu_busy():
                log("GPU busy, waiting 5 min")
                time.sleep(300)
            log(f"start {model} n={n}")
            with open(os.path.join(VAL, f"{key}_n{n}.log"), "a", encoding="utf-8") as fh:
                r = subprocess.run([sys.executable, os.path.join(HERE, "measure.py"), "--model", model, "--key", key,
                                    "--n", str(n), "--batch", str(batch)], stdout=fh, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1"))
            log(f"{model} n={n} exit {r.returncode}")


if __name__ == "__main__":
    main()
