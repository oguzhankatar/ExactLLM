"""Deletion rule for word players."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from textops import render, tokenize  # noqa: E402


def text(s, drop=(), sst=False):
    toks, sp = (s.split(), [i > 0 for i in range(len(s.split()))]) if sst else tokenize(s)
    keep = [i not in drop for i in range(len(toks))]
    return toks, render(toks, sp, keep, sst)


def test_tokenize_words_and_punctuation():
    toks, _ = text("The U.S. didn't win, sadly.")
    assert toks == ["The", "U.S.", "didn't", "win", ",", "sadly", "."]


def test_full_coalition_is_the_source_text():
    for s in ["The U.S. didn't win, sadly.", "What is the capital of Peru ?", "A man (left) waves."]:
        assert text(s)[1] == s


def test_deleting_words_keeps_spacing_and_punctuation():
    assert text("The cat sat, then left.", drop={1})[1] == "The sat, then left."
    assert text("The cat sat, then left.", drop={2})[1] == "The cat, then left."
    assert text("The cat sat, then left.", drop={0, 1, 2, 4, 5})[1] == ",."


def test_sst_clitics_follow_their_host():
    s = "it 's not funny"
    assert text(s, sst=True)[1] == "it's not funny"
    assert text(s, drop={0}, sst=True)[1] == "'s not funny"
    assert text(s, drop={2}, sst=True)[1] == "it's funny"
