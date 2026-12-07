# -*- coding: utf-8 -*-
"""Validity checks of the measured value tables on the noise subset of every game (256 coalitions).

For each game the coalitions of idx_noise are evaluated twice more, with the prompts and answer tokens of measure.py:
  fp16  in float16, as in the table; records the probability mass of all answer tokens of the task at the first answer
        position (mass) and the value (v16)
  ref   in float32 for models that fit on the card (up to 4B parameters) and bfloat16 above; records the value (vref)
The stored table values V[idx_noise] are kept next to them, so that the deviation of the half-precision table from a
higher-precision computation (vref - V) and its batch dependence (v16 - V) can both be read.

usage: python validity.py --model Qwen/Qwen3-1.7B --key qwen3_1p7b --n 12 [--batch 32] [--ref float32]
writes ../values/validity_<key>_n<n>.npz and .json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from measure import answer_ids, build_prompts, coalition_texts, fix_template
from memstat import commit_free_gb
from revisions import MODELS as REVISIONS
from tasks import TASKS

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.inference_mode()
def run(model, tok, prompts, groups, target, batch, device):
    enc_all = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    order = np.argsort([len(e) for e in enc_all], kind="stable")
    v = np.empty(len(prompts))
    mass = np.empty(len(prompts))
    tgt = torch.tensor(groups[target], device=device)
    oth = torch.tensor(sorted(set(i for c, g in enumerate(groups) if c != target for i in g)), device=device)
    allid = torch.tensor(sorted(set(i for g in groups for i in g)), device=device)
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
        v[idx] = (torch.logsumexp(lp[:, tgt], -1) - torch.logsumexp(lp[:, oth], -1)).double().cpu().numpy()
        mass[idx] = torch.logsumexp(lp[:, allid], -1).exp().double().cpu().numpy()
    return v, mass


def load(name, dtype, need, revision=None):
    while commit_free_gb() < need:
        print(f"waiting: {commit_free_gb():.1f} GB commit free, need {need}", flush=True)
        time.sleep(120)
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, device_map="cuda").eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ref", default="float32")
    ap.add_argument("--revision", default=None, help="model revision (default: the one in revisions.py)")
    a = ap.parse_args()
    revision = a.revision or REVISIONS.get(a.model)
    inst = {x["id"]: x for x in json.load(open(os.path.join(HERE, "..", "data", f"instances_n{a.n}.json"),
                                                encoding="utf-8"))["instances"]}
    z = np.load(os.path.join(HERE, "..", "values", f"{a.key}_n{a.n}.npz"))
    ids, V, sub = [str(i) for i in z["ids"]], z["V"], z["idx_noise"]
    tok = fix_template(AutoTokenizer.from_pretrained(a.model, revision=revision))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    thinking_kw = {"enable_thinking": False} if any(k in a.model.lower() for k in ("qwen3", "smollm3")) else {}
    groups = {t: [answer_ids(tok, [w]) for w in c["answers"]] for t, c in TASKS.items()}
    prompts = []
    for j, g in enumerate(ids):
        x = inst[g]
        texts = coalition_texts(x)
        prompts.append(build_prompts(tok, x["task"], [texts[i] for i in sub[j]], thinking_kw))
    need = 30 if a.key in ("mistral_7b", "olmo2_7b", "qwen3_8b") else 20
    out = {"v16": np.empty(sub.shape), "mass": np.empty(sub.shape), "vref": np.empty(sub.shape)}
    t0 = time.time()
    for dt, keys in (("float16", ("v16", "mass")), (a.ref, ("vref",))):
        model = load(a.model, getattr(torch, dt), need, revision)
        bs = a.batch if dt != "float32" else max(1, a.batch // 2)
        for j, g in enumerate(ids):
            x = inst[g]
            v, m = run(model, tok, prompts[j], groups[x["task"]], x["target"], bs, "cuda")
            out[keys[0]][j] = v
            if len(keys) > 1:
                out["mass"][j] = m
        del model
        torch.cuda.empty_cache()
        print(a.key, dt, f"{time.time() - t0:.0f} s", flush=True)
    dst = os.path.join(HERE, "..", "values", f"validity_{a.key}_n{a.n}")
    Vs = np.take_along_axis(V, sub, axis=1)
    np.savez_compressed(dst + ".npz", ids=np.array(ids), idx=sub, V=Vs, **out)
    summ = {"model": a.model, "revision": revision, "tokenizer_revision": revision, "key": a.key, "n": a.n,
            "ref_dtype": a.ref,
            "mass_median": float(np.median(out["mass"])), "mass_below_0.5": float(np.mean(out["mass"] < 0.5)),
            "ref_dev_rms_median": float(np.median(np.sqrt(np.mean((out["vref"] - Vs) ** 2, 1)))),
            "batch_dev_rms_median": float(np.median(np.sqrt(np.mean((out["v16"] - Vs) ** 2, 1)))),
            "sign_flips_vs_ref": float(np.mean(np.sign(out["vref"]) != np.sign(Vs))),
            "torch": torch.__version__, "seconds": time.time() - t0}
    import transformers
    summ["transformers"] = transformers.__version__
    with open(dst + ".json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
