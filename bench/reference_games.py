# -*- coding: utf-8 -*-
"""Reference game families that estimator papers commonly evaluate on, in the format of measure.py.

distilbert  lvwerra/distilbert-imdb, the classifier behind shapiq's language benchmark game, on the same SST-2
            instances as the LLMs (same word players, same deletion rule); v(S) = logit(positive) - logit(negative),
            i.e. the log-odds of the two-class softmax. Runs in float32 on the CPU, so noise is reported as zero
            after checking that a second evaluation in a different batch order agrees to 1e-4.
shapiqdb    the sentiment game of shapiq itself (shapiq_games.language.SentimentAnalysis, shapiq 1.9.0 defaults):
            the same classifier, players = its subword tokens (no special tokens), absent tokens replaced by the
            mask token, v(S) = 2 P(positive) - 1. Inputs: the first SST-2 sentences (validation by idx, then test;
            no -lrb- style tokens, as for the LLM games) with exactly n tokens. Evaluated in batches on the GPU in
            float32; 256 coalitions per game are evaluated again one text per forward pass through a
            transformers pipeline, as SentimentAnalysis does, and the difference is stored as the noise.
            P(positive) is stored as well, so that the value of shapiq 1.4.1 (the probability of the predicted
            class, signed by the class) can be derived.
shapiqdb141 the value of shapiq 1.4.1 SentimentAnalysis on the same games, P(predicted class) signed by the class,
            derived from the stored P(positive) of shapiqdb (run shapiqdb first); since |dv| = |dP| wherever the
            predicted class does not change, the stored noise is half that of shapiqdb.
soum        shapiq_games.synthetic.SOUM (shapiq 1.4.1) sums of unanimity games with n players and 50 basis games,
            interaction sizes drawn uniformly from 0..n (shapiq default), random_state = instance number.

usage: python reference_games.py distilbert 12 | python reference_games.py shapiqdb 12 |
       python reference_games.py shapiqdb141 12 | python reference_games.py soum 12
writes ../values/<family>_n<n>.npz (+ .json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from revisions import DATASETS, MODELS  # noqa: E402


def distilbert(n):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from measure import coalition_texts
    import transformers
    torch.set_num_threads(24)
    name = "lvwerra/distilbert-imdb"
    tok = AutoTokenizer.from_pretrained(name, revision=MODELS[name])
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=MODELS[name]).eval()
    lab = {v.lower(): k for k, v in model.config.id2label.items()}
    pos, neg = lab.get("positive", 1), lab.get("negative", 0)
    inst = [x for x in json.load(open(os.path.join(HERE, "..", "data", f"instances_n{n}.json"),
                                      encoding="utf-8"))["instances"] if x["task"] == "sst2"]

    @torch.inference_mode()
    def ev(texts, bs):
        out = np.empty(len(texts))
        for a in range(0, len(texts), bs):
            enc = tok(texts[a:a + bs], return_tensors="pt", padding=True, truncation=True)
            lg = model(**enc).logits.double()
            out[a:a + bs] = (lg[:, pos] - lg[:, neg]).numpy()
        return out

    V, ids, noise, idx_noise = [], [], [], []
    rng = np.random.default_rng(1)
    t0 = time.time()
    for x in inst:
        texts = [t[0] for t in coalition_texts(x)]
        v = ev(texts, 256)
        sub = np.sort(rng.choice(len(texts), 256, replace=False))
        perm = rng.permutation(sub)
        v2 = ev([texts[i] for i in perm], 37)
        d = np.empty(256)
        d[np.searchsorted(sub, perm)] = v2 - v[perm]
        assert np.abs(d).max() < 1e-4, np.abs(d).max()
        V.append(v), ids.append(x["id"]), noise.append(d), idx_noise.append(sub)
        print(x["id"], f"v(full)={v[-1]:+.3f} std={v.std():.3f} ({time.time() - t0:.0f} s)", flush=True)
    meta = {"model": name, "value": "logit(positive) - logit(negative)", "id2label": model.config.id2label,
            "device": "cpu", "dtype": "float32", "revision": MODELS[name], "transformers": transformers.__version__}
    return ids, V, noise, idx_noise, meta


def shapiqdb(n):
    import torch                      # before pandas: the other order fails to load c10.dll on Windows
    import pandas as pd
    from huggingface_hub import hf_hub_download
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    from textops import tokenize_sst
    count = {12: 50, 16: 20}[n]
    name = "lvwerra/distilbert-imdb"
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(name, revision=MODELS[name])
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=MODELS[name]).to(dev).eval()
    pos = {v: k for k, v in model.config.id2label.items()}["POSITIVE"]
    pipe = pipeline("sentiment-analysis", model=model, tokenizer=tok, device=dev)
    inst = []
    for split in ("validation", "test"):
        d = pd.read_parquet(hf_hub_download("stanfordnlp/sst2", f"data/{split}-00000-of-00001.parquet",
                                            repo_type="dataset", revision=DATASETS["stanfordnlp/sst2"])
                            ).sort_values("idx")
        for r in d.itertuples():
            toks, _ = tokenize_sst(r.sentence)
            if any(t.startswith("-") and t.endswith("-") for t in toks):
                continue
            ids_ = tok(r.sentence, add_special_tokens=False)["input_ids"]
            if len(ids_) == n:
                inst.append((f"sst2/{split}/{int(r.idx)}", np.array(ids_)))
            if len(inst) == count:
                break
        if len(inst) == count:
            break
    assert len(inst) == count
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)   # player 1 = MSB

    def texts_of(tokens, rows):
        out = []
        for c in X[rows]:
            t = tokens.copy()
            t[~c] = tok.mask_token_id
            out.append(str(tok.decode(t)))
        return out

    @torch.inference_mode()
    def p_pos(texts, bs=512):
        out = np.empty(len(texts))
        for a in range(0, len(texts), bs):
            enc = tok(texts[a:a + bs], return_tensors="pt", padding=True, truncation=True).to(dev)
            out[a:a + bs] = torch.softmax(model(**enc).logits.double(), -1)[:, pos].cpu().numpy()
        return out

    V, P, ids, noise, idx_noise, src = [], [], [], [], [], []
    rng = np.random.default_rng(1)
    t0 = time.time()
    for j, (source, tokens) in enumerate(inst):
        texts = texts_of(tokens, np.arange(2 ** n))
        p = p_pos(texts)
        sub = np.sort(rng.choice(2 ** n, 256, replace=False))
        ref = pipe([texts[i] for i in sub], truncation=True, top_k=None, batch_size=1)
        p_ref = np.array([{o["label"]: o["score"] for o in r}["POSITIVE"] for r in ref])
        d = 2 * p_ref - 2 * p[sub]
        assert np.abs(d).max() < 1e-4, np.abs(d).max()
        gid = f"sst2-n{n}-t{j:03d}"
        V.append(2 * p - 1), P.append(p), ids.append(gid), noise.append(d), idx_noise.append(sub), src.append(source)
        print(gid, source, f"v(full)={2 * p[-1] - 1:+.3f} std={(2 * p).std():.3f} max|d|={np.abs(d).max():.1e} "
              f"({time.time() - t0:.0f} s)", flush=True)
    meta = {"model": name, "value": "2 P(positive) - 1 (shapiq 1.9.0 SentimentAnalysis)", "players": "subword tokens",
            "absent": "mask token", "device": dev, "dtype": "float32", "sources": dict(zip(ids, src)),
            "inputs": {g: str(tok.decode(t)) for g, (_, t) in zip(ids, inst)},
            "noise": "batched minus one-text-per-pass pipeline values on 256 coalitions",
            "revision": MODELS[name], "transformers": transformers.__version__}
    return ids, V, noise, idx_noise, meta, {"P": np.array(P)}


def shapiqdb141(n):
    src = os.path.join(HERE, "..", "values", f"shapiqdb_n{n}")
    z = np.load(src + ".npz")
    meta = json.load(open(src + ".json", encoding="utf-8"))
    P = z["P"]
    V = np.where(P >= 0.5, P, P - 1.0)
    ids = [str(g).replace(f"-n{n}-t", f"-n{n}-s") for g in z["ids"]]
    meta = {k: v for k, v in meta.items() if k in ("model", "players", "absent", "device", "dtype",
                                                  "sources", "inputs", "revision", "transformers")}
    meta["value"] = ("P(predicted class) signed by the class (+ for POSITIVE, - for NEGATIVE): the value of "
                     "shapiq 1.4.1 SentimentAnalysis")
    meta["noise"] = "half the noise of shapiqdb (the value changes by |dP| where the predicted class does not change)"
    meta["derived_from"] = f"shapiqdb_n{n}.npz (same P(positive)); game ids use -s instead of -t"
    return ids, list(V), list(z["noise"] / 2), list(z["idx_noise"]), meta, {"P": P}


def soum(n, count=50):
    from shapiq_games.synthetic import SOUM
    W = 2 ** np.arange(n - 1, -1, -1)
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)
    assert (X.astype(np.int64) @ W == np.arange(2 ** n)).all()
    ids, V = [], []
    for s in range(count):
        g = SOUM(n=n, n_basis_games=50, random_state=s, normalize=False)
        V.append(g.value_function(X))
        ids.append(f"soum-n{n}-{s:03d}")
    noise = [np.zeros(256)] * count
    meta = {"generator": "shapiq_games.synthetic.SOUM", "n_basis_games": 50, "random_state": "instance number"}
    return ids, V, noise, [np.arange(256)] * count, meta


def main():
    fam, n = sys.argv[1], int(sys.argv[2])
    res = {"distilbert": distilbert, "shapiqdb": shapiqdb, "shapiqdb141": shapiqdb141, "soum": soum}[fam](n)
    ids, V, noise, idx_noise, meta = res[:5]
    extra = res[5] if len(res) > 5 else {}
    out = os.path.join(HERE, "..", "values", f"{fam}_n{n}")
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, ids=np.array(ids), V=np.array(V), noise=np.array(noise), idx_noise=np.array(idx_noise),
                        **extra)
    with open(out + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, out + ".npz")      # the estimator queue picks the file up only when it is complete
    print("done", out, len(ids))


if __name__ == "__main__":
    main()
