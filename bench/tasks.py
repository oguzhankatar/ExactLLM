# -*- coding: utf-8 -*-
"""Task definitions: prompt templates, answer words and the value of a coalition.

Every task is a zero-shot classification prompt. For a coalition S the input text keeps only the word players in S
(textops.render) and the value is a log-odds at the first answer token:
    binary tasks (sst2, cola):   v(S) = log P(A_target | S) - log P(A_other | S)
    multi-class (trec, snli):    v(S) = log P(A_gold | S)   - log sum_{c != gold} P(A_c | S)
where P(A_c | S) is the total probability of the first tokens of answer word c in four spellings (lower case,
capitalised, with and without a leading space). For sst2 the target is "positive" for every sentence (labels of the
test split are not public); for cola it is "yes" (acceptable). For trec and snli the target is the gold label.
"""

TASKS = {
    "sst2": {
        "prompt": ("Is the sentiment of the following movie review positive or negative? "
                   "Answer with a single word.\n\nReview: {a}"),
        "answers": ["positive", "negative"],
        "segments": 1,
    },
    "cola": {
        "prompt": ("Is the following sentence grammatically acceptable in English? "
                   "Answer with yes or no.\n\nSentence: {a}"),
        "answers": ["yes", "no"],
        "segments": 1,
    },
    "trec": {
        "prompt": ("What kind of answer does the following question ask for? Answer with one word: "
                   "abbreviation, entity, description, person, location, or number.\n\nQuestion: {a}"),
        "answers": ["abbreviation", "entity", "description", "person", "location", "number"],
        "segments": 1,
    },
    "snli": {
        "prompt": ("Premise: {a}\nHypothesis: {b}\n\nDoes the premise entail the hypothesis? "
                   "Answer with one word: yes, maybe, or no."),
        "answers": ["yes", "maybe", "no"],
        "segments": 2,
    },
}

# dataset label -> index into TASKS[task]["answers"] of the target answer
# TREC coarse labels (SetFit/TREC-QC label_coarse_original): ABBR, ENTY, DESC, HUM, LOC, NUM
TREC_COARSE = {"ABBR": 0, "ENTY": 1, "DESC": 2, "HUM": 3, "LOC": 4, "NUM": 5}
SNLI_LABEL = {0: 0, 1: 1, 2: 2}          # entailment -> yes, neutral -> maybe, contradiction -> no
