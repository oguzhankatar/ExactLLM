# -*- coding: utf-8 -*-
"""Run run_estimators.py (all three groups) and structure.py on every finished value file that has no results yet.
The fast groups (rest, tree) of every file come before the slow ProxySPEX group. Keeps polling for new value files
until every expected file is done, so it can run next to the GPU queue.

usage: python run_bench_all.py [--jobs 16]
"""
import argparse
import datetime
import glob
import os
import subprocess
import sys
import time

from memstat import commit_free_gb

HERE = os.path.dirname(os.path.abspath(__file__))
VAL = os.path.join(HERE, "..", "values")
RES = os.path.join(HERE, "..", "results")
LOG = os.path.join(RES, "bench_log.txt")
EXPECTED = 9 + 2 + 8      # 9 models n=12, 2 models n=16; soum, distilbert, shapiqdb, shapiqdb141 at n=12, 16


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    while True:
        files = sorted(f for f in glob.glob(os.path.join(VAL, "*_n1[26].npz"))
                       if "_test" not in f and not os.path.basename(f).startswith("validity_"))
        if len(files) > EXPECTED:
            log(f"unexpected value files: {len(files)} > {EXPECTED}, stopping")
            sys.exit(2)
        todo = []
        for group in ("rest", "tree", "proxy"):
            for f in files:
                key = os.path.splitext(os.path.basename(f))[0]
                if not os.path.exists(os.path.join(RES, f"est_{key}_{group}.csv.gz")):
                    todo.append((f, key, group))
        if not todo:
            if len(files) >= EXPECTED:
                log("all done")
                return
            time.sleep(600)
            continue
        f, key, group = todo[0]
        while commit_free_gb() < 12:
            log(f"only {commit_free_gb():.1f} GB commit free, waiting")
            time.sleep(120)
        log(f"start {key} {group}")
        with open(os.path.join(RES, f"est_{key}_{group}.log"), "a", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, os.path.join(HERE, "run_estimators.py"), f, "--group", group,
                                "--jobs", str(a.jobs)], stdout=fh, stderr=subprocess.STDOUT)
        log(f"{key} {group} exit {r.returncode}")
        if r.returncode != 0:
            time.sleep(300)
            continue
        if group == "rest":
            rs = subprocess.run([sys.executable, os.path.join(HERE, "structure.py"), f], capture_output=True, text=True)
            log(f"{key} structure exit {rs.returncode}" + (f" FAIL {rs.stderr[-300:]}" if rs.returncode else ""))


if __name__ == "__main__":
    main()
