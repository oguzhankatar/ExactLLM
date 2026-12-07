# -*- coding: utf-8 -*-
"""Run validity.py for every measured model in sequence (float32 reference up to 4B parameters, bfloat16 above).

usage: python run_validity.py      (log appended to ../values/validity_log.txt)
"""
import datetime
import os
import subprocess
import sys

from run_all import JOBS

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "..", "values", "validity_log.txt")
LARGE = {"mistral_7b", "olmo2_7b", "qwen3_8b"}       # 7-8B parameters: float32 does not fit in 24 GB


def main():
    for model, key, batch, n in JOBS:
        if os.path.exists(os.path.join(HERE, "..", "values", f"validity_{key}_n{n}.json")):
            continue
        ref = "bfloat16" if key in LARGE else "float32"
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} start {key} n={n} ref={ref}\n")
            fh.flush()
            r = subprocess.run([sys.executable, os.path.join(HERE, "validity.py"), "--model", model, "--key", key,
                                "--n", str(n), "--batch", str(batch // 2), "--ref", ref],
                               stdout=fh, stderr=subprocess.STDOUT)
            fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {key} n={n} exit {r.returncode}\n")


if __name__ == "__main__":
    main()
