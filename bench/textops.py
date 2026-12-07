# -*- coding: utf-8 -*-
"""Tokenisation into players and reconstruction of the text of a coalition.

A segment is stored as a list of tokens with a flag telling whether whitespace preceded the token in the source.
Word tokens (tokens with a letter or digit) are players; punctuation tokens are never players and are always kept.
Removing a player deletes its token. The text of a coalition is rebuilt from the kept tokens:
- a token keeps its source spacing if the token before it in the source was kept;
- after a deleted token, a word token is separated by one space and a punctuation token attaches to the previous
  kept token, so that deleting a word never glues two words together or leaves a space before a comma.
SST-2 is distributed pre-tokenised and lower-cased (e.g. "it 's", "does n't"); for it, clitics attach to their host
only if the host is kept.
"""
import re

TOKEN_RE = re.compile(r"(?:[A-Za-z]\.){2,}|[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*(?:[-.][A-Za-z0-9]+)*|[^\sA-Za-z0-9]")
SST_CLITICS = {"'s", "n't", "'re", "'ve", "'ll", "'d", "'m"}
SST_NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", "''", ")", "..."}


def is_word(tok):
    return re.search(r"[A-Za-z0-9]", tok) is not None


def tokenize(text):
    """Return (tokens, space_before) for raw text."""
    toks, sp = [], []
    for m in TOKEN_RE.finditer(text):
        toks.append(m.group(0))
        sp.append(m.start() > 0 and text[m.start() - 1].isspace())
    return toks, sp


def tokenize_sst(sentence):
    toks = sentence.strip().split()
    return toks, [i > 0 for i in range(len(toks))]


def render(tokens, space_before, keep, sst=False):
    if sst:
        return render_sst(tokens, keep)
    out = ""
    prev_kept = True
    for t, s, k in zip(tokens, space_before, keep):
        if not k:
            prev_kept = False
            continue
        if not out:
            out = t
        elif prev_kept:
            out += (" " + t) if s else t
        else:
            out += (" " + t) if is_word(t) else t
        prev_kept = True
    return out


def render_sst(tokens, keep):
    out = []
    prev_kept = False
    for t, k in zip(tokens, keep):
        if not k:
            prev_kept = False
            continue
        if out and ((t in SST_CLITICS and prev_kept) or t in SST_NO_SPACE_BEFORE):
            out[-1] = out[-1] + t
        elif out and out[-1] in ("``", "("):
            out[-1] = out[-1] + t
        else:
            out.append(t)
        prev_kept = True
    return " ".join(out).replace("``", '"').replace("''", '"')


if __name__ == "__main__":
    t, s = tokenize("John didn't see the U.S. report, did he?")
    print(t, s)
    P = [i for i, x in enumerate(t) if is_word(x)]
    print(P)
    import itertools
    for drop in ([], [P[0]], [P[2]], [P[-1]], [P[5]]):
        keep = [i not in drop for i in range(len(t))]
        print(repr(render(t, s, keep)))
    t2, s2 = tokenize_sst("it 's a charming and often affecting journey . ")
    print(repr(render(t2, s2, [True] * len(t2), sst=True)), repr(render(t2, s2, [False] + [True] * (len(t2) - 1), sst=True)))
