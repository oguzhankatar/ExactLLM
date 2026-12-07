# -*- coding: utf-8 -*-
"""Deterministic choice of the benchmark instances.

For each task and each number of players n, the first qualifying examples in dataset order are taken:
  sst2  stanfordnlp/sst2 validation (by idx), then test; sentences with exactly n word tokens, no -lrb-/-rrb-.
  cola  nyu-mll/glue cola validation, then train; exactly n words; alternately balanced by label (half acceptable).
  trec  SetFit/TREC-QC test, then train; exactly n words; at most ceil(count/4) per coarse class.
  snli  stanfordnlp/snli test, then validation; gold label 0/1/2; premise + hypothesis have n words in total with at
        least 4 in the premise and 3 in the hypothesis; each premise used once; at most ceil(count/3) per label.
Players are the word tokens in reading order (premise before hypothesis for snli).

usage: python select_instances.py            -> ../data/instances_n12.json and ../data/instances_n16.json
"""
import json
import math
import os

import pandas as pd
from huggingface_hub import hf_hub_download

from revisions import DATASETS
from tasks import SNLI_LABEL, TREC_COARSE
from textops import is_word, tokenize, tokenize_sst

HERE = os.path.dirname(os.path.abspath(__file__))
COUNTS = {12: 50, 16: 20}


def ds(repo, f):
    return hf_hub_download(repo, f, repo_type="dataset", revision=DATASETS[repo])


def seg(tokens, space, sst=False):
    return {"tokens": tokens, "space_before": space, "sst": sst}


def n_words(tokens):
    return sum(is_word(t) for t in tokens)


def sst2(n, count):
    out = []
    for split in ("validation", "test"):
        d = pd.read_parquet(ds("stanfordnlp/sst2", f"data/{split}-00000-of-00001.parquet")).sort_values("idx")
        for r in d.itertuples():
            toks, sp = tokenize_sst(r.sentence)
            if any(t.startswith("-") and t.endswith("-") for t in toks) or n_words(toks) != n:
                continue
            out.append({"source": f"sst2/{split}/{int(r.idx)}", "label": int(r.label), "target": 0,
                        "segments": [seg(toks, sp, True)]})
            if len(out) == count:
                return out
    raise RuntimeError("sst2: not enough sentences")


def cola(n, count):
    per = {0: [], 1: []}
    for split in ("validation", "train"):
        d = pd.read_parquet(ds("nyu-mll/glue", f"cola/{split}-00000-of-00001.parquet"))
        for r in d.itertuples():
            toks, sp = tokenize(r.sentence)
            if n_words(toks) != n or len(per[int(r.label)]) >= count // 2:
                continue
            per[int(r.label)].append({"source": f"cola/{split}/{int(r.idx)}", "label": int(r.label), "target": 0,
                                      "segments": [seg(toks, sp)]})
    out = [x for pair in zip(per[1], per[0]) for x in pair]
    if len(out) != count:
        raise RuntimeError(f"cola n={n}: {len(per[0])} unacceptable, {len(per[1])} acceptable")
    return out


def trec(n, count):
    rows = []
    for split in ("test", "train"):
        with open(ds("SetFit/TREC-QC", f"{split}.jsonl"), encoding="utf-8") as fh:
            rows += [(split, i, json.loads(l)) for i, l in enumerate(fh)]
    cap = math.ceil(count / 4)
    per, out, seen = {}, [], set()
    for split, i, r in rows:
        toks, sp = tokenize(r["text"])
        c = TREC_COARSE[r["label_coarse_original"]]
        if n_words(toks) != n or per.get(c, 0) >= cap or r["text"] in seen:
            continue
        seen.add(r["text"])
        per[c] = per.get(c, 0) + 1
        out.append({"source": f"trec/{split}/{i}", "label": c, "target": c, "segments": [seg(toks, sp)]})
        if len(out) == count:
            return out
    raise RuntimeError("trec: not enough questions")


def snli(n, count):
    cap = math.ceil(count / 3)
    per, out, premises = {}, [], set()
    for split in ("test", "validation"):
        d = pd.read_parquet(ds("stanfordnlp/snli", f"plain_text/{split}-00000-of-00001.parquet"))
        for i, r in enumerate(d.itertuples()):
            if int(r.label) not in SNLI_LABEL or r.premise in premises:
                continue
            tp, sp_ = tokenize(r.premise)
            th, sh = tokenize(r.hypothesis)
            a, b = n_words(tp), n_words(th)
            lab = SNLI_LABEL[int(r.label)]
            if a + b != n or a < 4 or b < 3 or per.get(lab, 0) >= cap:
                continue
            premises.add(r.premise)
            per[lab] = per.get(lab, 0) + 1
            out.append({"source": f"snli/{split}/{i}", "label": lab, "target": lab,
                        "segments": [seg(tp, sp_), seg(th, sh)]})
            if len(out) == count:
                return out
    raise RuntimeError("snli: not enough pairs")


def main():
    for n, count in COUNTS.items():
        inst = []
        for task, fn in (("sst2", sst2), ("cola", cola), ("trec", trec), ("snli", snli)):
            for k, x in enumerate(fn(n, count)):
                players = [[s, i] for s, sg in enumerate(x["segments"]) for i, t in enumerate(sg["tokens"])
                           if is_word(t)]
                assert len(players) == n
                inst.append({"id": f"{task}-n{n}-{k:03d}", "task": task, "n": n, "players": players, **x})
        path = os.path.join(HERE, "..", "data", f"instances_n{n}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"n": n, "instances": inst}, fh, ensure_ascii=False, indent=1)
        print(path, len(inst))


if __name__ == "__main__":
    main()
