# -*- coding: utf-8 -*-
"""Exact value tables of an instruction-tuned LLM on the benchmark instances.

For an instance with n word players, every one of the 2^n coalitions is turned into a prompt (tasks.TASKS,
textops.render) and its value is the log-odds defined in tasks.py, read at the first answer token. Coalition index
convention: x = (x_1, ..., x_n) in binary with player 1 as the most significant bit, so index 0 is the empty
coalition and index 2^n - 1 the full input.

Floating-point noise is estimated per instance by evaluating NOISE_K random coalitions again in a shuffled order and
with a different batch size. Chat templates that insert the current date (Granite, SmolLM3) are rendered with the
fixed date FIXED_DATE so that the prompts do not depend on the day of the run. Thinking modes are disabled.

usage: python measure.py --model Qwen/Qwen3-1.7B --key qwen3_1p7b --n 12 [--batch 64] [--limit 2] [--revision R]
writes ../values/<key>_n<n>.npz (V: instances x 2^n float64, noise: instances x NOISE_K, idx_noise) and .json
"""
import argparse
import datetime
import itertools
import json
import os
import re
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from memstat import commit_free_gb
from revisions import MODELS as REVISIONS
from tasks import TASKS
from textops import render

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE_K = 256
FIXED_DATE = datetime.date(2026, 12, 1)


def fix_template(tok):
    t = tok.chat_template
    if t and "strftime_now" in t:
        t = re.sub(r"strftime_now\((['\"])(.*?)\1\)", lambda m: repr(FIXED_DATE.strftime(m.group(2))), t)
        tok.chat_template = t
    return tok


def answer_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, w.capitalize(), " " + w, " " + w.capitalize()):
            e = tok.encode(v, add_special_tokens=False)
            if e:
                ids.add(e[0])
    return sorted(ids)


def coalition_texts(inst):
    n = inst["n"]
    segs = inst["segments"]
    texts = []
    for x in itertools.product([0, 1], repeat=n):
        keep = [[True] * len(s["tokens"]) for s in segs]
        for b, (s, i) in zip(x, inst["players"]):
            keep[s][i] = bool(b)
        texts.append([render(s["tokens"], s["space_before"], keep[k], s["sst"]) for k, s in enumerate(segs)])
    return texts


def build_prompts(tok, task, texts, thinking_kw):
    tpl = TASKS[task]["prompt"]
    out = []
    for parts in texts:
        content = tpl.format(a=parts[0], b=parts[1] if len(parts) > 1 else "")
        out.append(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, **thinking_kw))
    return out


@torch.inference_mode()
def evaluate(model, tok, prompts, groups, target, batch, device):
    """groups: list of id lists (one per answer class). Returns log P(target) - log sum_{c != target} P(c)."""
    enc_all = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = np.argsort([len(e) for e in enc_all], kind="stable")
    out = np.empty(len(prompts), dtype=np.float64)
    tgt = torch.tensor(groups[target], device=device)
    oth = torch.tensor(sorted(set(i for c, g in enumerate(groups) if c != target for i in g)), device=device)
    for a in range(0, len(order), batch):
        idx = order[a:a + batch]
        L = max(len(enc_all[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            e = enc_all[i]
            ids[r, L - len(e):] = torch.tensor(e)
            att[r, L - len(e):] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device), logits_to_keep=1).logits[:, -1, :]
        lp = torch.log_softmax(logits.float(), dim=-1)
        v = torch.logsumexp(lp[:, tgt], dim=-1) - torch.logsumexp(lp[:, oth], dim=-1)
        out[idx] = v.double().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--revision", default=None, help="model revision (default: the one in revisions.py)")
    a = ap.parse_args()
    rev = a.revision or REVISIONS.get(a.model)
    inst = json.load(open(os.path.join(HERE, "..", "data", f"instances_n{a.n}.json"), encoding="utf-8"))["instances"]
    if a.limit:
        inst = [x for t in TASKS for x in [i for i in inst if i["task"] == t][:a.limit]]
    out = os.path.join(HERE, "..", "values", f"{a.key}_n{a.n}" + ("_test" if a.limit else ""))
    tok = fix_template(AutoTokenizer.from_pretrained(a.model, revision=rev))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Windows ends a process with an access violation when the commit limit is reached while weights load, so wait
    # until enough commit is free (the CPU estimator runs share the machine).
    need = 30 if "7b" in a.key or "8b" in a.key else 20
    while True:
        free = commit_free_gb()
        if free >= need:
            break
        print(f"waiting: {free:.1f} GB commit free, need {need}", flush=True)
        time.sleep(120)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=getattr(torch, a.dtype),
                                                 device_map=a.device).eval()   # no full CPU copy
    thinking_kw = {"enable_thinking": False} if any(k in a.model.lower() for k in ("qwen3", "smollm3")) else {}
    groups = {t: [answer_ids(tok, [w]) for w in c["answers"]] for t, c in TASKS.items()}
    for t, g in groups.items():
        flat = [i for x in g for i in x]
        assert all(g) and len(flat) == len(set(flat)), (t, g)
    # resume
    done = {}
    if os.path.exists(out + ".partial.npz"):
        with np.load(out + ".partial.npz", allow_pickle=True) as z:
            done = {k: (z["V"][j], z["noise"][j], z["idx_noise"][j]) for j, k in enumerate(z["ids"])}
        print("resuming with", len(done), "instances", flush=True)
    meta = {"model": a.model, "key": a.key, "n": a.n, "dtype": a.dtype, "batch": a.batch,
            "torch": torch.__version__, "device": torch.cuda.get_device_name() if a.device == "cuda" else a.device,
            "fixed_date": str(FIXED_DATE), "thinking_kw": thinking_kw,
            "answer_ids": {t: g for t, g in groups.items()},
            "answer_tokens": {t: [tok.convert_ids_to_tokens(x) for x in g] for t, g in groups.items()},
            "example_prompt": None, "instances": []}
    rng = np.random.default_rng(20261201)
    t0 = time.time()
    for k, x in enumerate(inst):
        texts = coalition_texts(x)
        prompts = build_prompts(tok, x["task"], texts, thinking_kw)
        if meta["example_prompt"] is None:
            meta["example_prompt"] = prompts[-1]
        sub = np.sort(rng.choice(len(prompts), size=NOISE_K, replace=False))
        if x["id"] in done:
            v, noise, sub = done[x["id"]]
        else:
            v = evaluate(model, tok, prompts, groups[x["task"]], x["target"], a.batch, a.device)
            perm = rng.permutation(sub)
            v2 = evaluate(model, tok, [prompts[i] for i in perm], groups[x["task"]], x["target"],
                          max(1, a.batch // 2 - 1), a.device)
            noise = np.empty(NOISE_K)
            noise[np.searchsorted(sub, perm)] = v2 - v[perm]
            if not (np.isfinite(v).all() and np.isfinite(v2).all()):
                raise RuntimeError(f"non-finite values on {x['id']} (dtype overflow?)")
            done[x["id"]] = (v, noise, sub)
        meta["instances"].append({"id": x["id"], "task": x["task"], "full_text": texts[-1], "v_full": float(v[-1]),
                                  "v_empty": float(v[0]), "std_v": float(np.std(v)),
                                  "noise_rms": float(np.sqrt(np.mean(noise ** 2)))})
        print(f"[{k + 1}/{len(inst)}] {x['id']} v(full)={v[-1]:+.3f} std={np.std(v):.3f} "
              f"noise={np.sqrt(np.mean(noise ** 2)):.1e} ({time.time() - t0:.0f} s)", flush=True)
        if (k + 1) % 10 == 0 and (k + 1) < len(inst):
            ids = list(done)
            np.savez(out + ".partial.npz", ids=np.array(ids), V=np.array([done[i][0] for i in ids]),
                     noise=np.array([done[i][1] for i in ids]), idx_noise=np.array([done[i][2] for i in ids]))
    ids = [x["id"] for x in inst]
    np.savez_compressed(out + ".npz", ids=np.array(ids), V=np.array([done[i][0] for i in ids]),
                        noise=np.array([done[i][1] for i in ids]), idx_noise=np.array([done[i][2] for i in ids]))
    meta["seconds"] = time.time() - t0
    meta["revision"] = rev
    meta["tokenizer_revision"] = rev
    meta["transformers"] = transformers.__version__
    with open(out + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    if os.path.exists(out + ".partial.npz"):
        os.remove(out + ".partial.npz")
    print("done", out, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
