<div align="center">

# ExactLLM

**Exhaustively evaluated language-model games for benchmarking Shapley value and interaction estimators**

[![Code: MIT](https://img.shields.io/badge/code-MIT-1D3557.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-1D3557.svg)](LICENSE-DATA)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-1D3557.svg)](https://www.python.org/)
[![shapiq 1.9](https://img.shields.io/badge/shapiq-1.9.0-2A6F6F.svg)](https://github.com/mmschlk/shapiq)
[![Tests](https://github.com/oguzhankatar/ExactLLM/actions/workflows/tests.yml/badge.svg)](https://github.com/oguzhankatar/ExactLLM/actions/workflows/tests.yml)

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Quick start](#quick-start) ·
[Data](#data) · [Protocol](#benchmark-protocol) · [Reproducing](#reproducing-the-benchmark) · [Citation](#citation)

</div>

---

Shapley values (SV) and Shapley interactions of large language model (LLM) inputs are computed by estimators that
query the model on a few hundred coalitions of input words. These estimators are usually evaluated on games whose
exact values are cheap to compute: synthetic sums of unanimity games (SOUM) and a small DistilBERT sentiment
classifier. ExactLLM provides the ground truth at LLM scale instead:

- **1,960 exact LLM games.** The complete value tables, all 2<sup>N</sup> coalitions, of nine open instruction-tuned
  LLMs with 1 to 8 billion parameters on four classification tasks (SST-2, CoLA, TREC, SNLI), with N = 12 or 16
  word players, 17.9 million forward passes in total.
- **Exact indices.** Shapley values, Shapley interaction indices (SII) and Faithful Shapley interaction indices
  (FSII) of order two for every game, together with 310 reference games (DistilBERT with a log-odds value, the
  sentiment games of shapiq 1.9 and 1.4, and SOUM).
- **Estimator results.** 1,416,780 runs of 34 configurations of 19 estimators from shapiq 1.9.0 at six or seven
  budgets with three seeds, the result tables of the paper and the scripts that produce them.
- **A loader and a scorer.** `exactllm.load` returns any game as a shapiq game with its exact indices, and
  `exactllm.score` scores a new estimator by the benchmark protocol. Neither needs a graphics card.

## Overview

<p align="center"><img src="assets/overview.png" width="100%" alt="Overview of ExactLLM"></p>

*Top: an exact LLM game. The N = 12 words of an SST-2 sentence are the players; a coalition S keeps its words and
deletes the others, and its value v(S) is the log-odds of the answer "positive" at the first answer token of the
chat prompt. Evaluating all 4,096 coalitions gives the exact table v, from which the Möbius transform yields the
exact SV, SII and FSII. Bottom: 34 estimator configurations from shapiq 1.9.0 are run at every budget with three
seeds on the LLM games and on the reference games, and each estimate is scored against the exact index.*

## Results

**Most accurate estimator per budget** on the 1,800 LLM games with N = 12 (median relative squared error over games,
each game the mean over three seeds; `results/tables/pooled_llm_n12.csv`).

| Budget | SV | SII | FSII |
|:--:|:--|:--|:--|
| 64 | RegressionMSR, 0.17 | ProxySHAP, 0.78 | ProxySHAP, 0.86 |
| 128 | RegressionMSR, 0.053 | ProxySHAP, 0.45 | ProxySHAP, 0.51 |
| 256 | RegressionMSR, 0.018 | ProxySHAP, 0.22 | ProxySHAP, 0.25 |
| 512 | RegressionMSR, 5.2·10<sup>-3</sup> | ProxySHAP, 0.10 | ProxySHAP, 0.096 |
| 1,024 | RegressionMSR, 1.0·10<sup>-3</sup> | ProxySHAP, 0.054 | ProxySHAP, 0.032 |
| 2,048 | RegressionMSR, 1.4·10<sup>-4</sup> | SVARM-IQ, 0.018 | RegressionFSII (paired), 0.014 |

With N = 16 the same estimators lead, with SVARM-IQ for SII from 4,096 queries and paired RegressionFSII for FSII
from 8,192 queries on (`pooled_llm_n16.csv`). Results per model, per reference family and per configuration are in
`results/tables/leaderboard.csv`.

<p align="center"><img src="assets/accuracy.png" width="100%" alt="Estimator accuracy against budget"></p>

*Median RSE against the budget on the LLM games with N = 12 for (a) SV, (b) SII and (c) FSII; the grey line is the
error of the all-zero estimate. The lower panels mark the most accurate estimator at each budget on the LLM games
and on each reference family.*

**LLM games are far less additive than the reference games.** With 12 players, 11 to 23% of the variance of an LLM
game lies in Fourier coefficients of order four and above, against 3 to 4% for the DistilBERT games with a log-odds
or 2p − 1 value, and 101 to 308 coefficients (median per model) are needed to carry 90% of the variance, against 21.
The value of shapiq 1.4, which jumps where the prediction of DistilBERT changes sign, lies within the range of the
LLMs. On log-odds DistilBERT the SV regression estimators and ProxySHAP appear four to six times more accurate than
on LLM games. Rankings of estimators transfer better than error levels (`transfer.csv`).

<p align="center"><img src="assets/structure.png" width="100%" alt="Structure of the games"></p>

*Structure of the games with N = 12: (a) mean share of variance by Fourier order, (b) number of coefficients that
carry 90% of the variance, (c) residual of the best second-order fit under the Shapley kernel and (d) rank of the
value table unfolded at the middle cut of the word order.*

## Installation

The value tables live in the repository, so install the package from a clone:

```bash
git clone https://github.com/oguzhankatar/ExactLLM.git
cd ExactLLM
pip install -e .            # loader and scorer: numpy, pandas, scipy, shapiq, xgboost, lightgbm
pip install -e ".[dev]"     # with pytest
```

The repository takes about 200 MB. To load the data from another location, set `EXACTLLM_ROOT` to the clone. The
pinned environments of the paper are in `requirements/`: `bench.txt` (estimator runs and analysis, Python 3.12),
`measure.txt` (value tables, Python 3.11 with CUDA) and `soum.txt` (SOUM games, shapiq 1.4.1).

## Quick start

```python
import exactllm
from shapiq.approximator import KernelSHAP, RegressionMSR

# Qwen3-8B on the eighth SST-2 sentence, 12 word players, as a shapiq game with its exact indices
game, exact = exactllm.load("qwen3_8b", "sst2", 12, 7)
exact["SV"]                    # shape (12,)
exact["SII"], exact["FSII"]    # shape (78,): 12 singletons, then the 66 pairs (i, j), i < j, in lexicographic order

# any shapiq approximator runs on it
est = RegressionMSR(n=12, index="SV", random_state=0).approximate(budget=256, game=game)

# the benchmark protocol: every budget, seeds 0, 1, 2, median RSE and failure rate per model and budget
res = exactllm.score(lambda n, seed: KernelSHAP(n=n, random_state=seed), "SV",
                     families=["qwen3_8b"], n=12, budgets=[128, 512, 2048], limit=10)
res.summary

exactllm.games()               # family, n, game id and task of every available game
```

`python examples/quickstart.py` runs this example:

```text
players: ['unfortunately', 'it', "'s", 'not', 'silly', 'fun', 'unless', 'you', 'enjoy', 'really', 'bad', 'movies']
exact SV: [-7.759 -0.19   0.257 -5.348  0.996  6.615 -3.136 -1.4    3.517 -0.518
 -3.569  1.469]
efficiency: sum SV = -9.0646, v(N) - v(empty) = -9.0646
RegressionMSR, 256 queries: RSE = 0.0135
  family  budget  rse_med  fail_rate
qwen3_8b     128 0.072010        0.0
qwen3_8b     512 0.012112        0.0
qwen3_8b    2048 0.001333        0.0
```

`exactllm.score` reproduces the released runs exactly for the same seeds (the numbers above are those of
`results/est_qwen3_8b_n12_rest.csv.gz`). Families are the nine LLMs (`exactllm.LLMS`) and the reference games
(`exactllm.REFERENCES`); without `families`, `score` uses the nine LLMs, and without `budgets` the budgets of the
paper.

## Data

### Games

| Family | Value | Tasks | Games (N = 12 / 16) |
|:--|:--|:--|:--:|
| Nine LLMs | log-odds of the target answer at the first answer token | SST-2, CoLA, TREC, SNLI | 1,800 / 160 |
| `distilbert` | logit(positive) − logit(negative) of lvwerra/distilbert-imdb, same sentences and players as the LLMs | SST-2 | 50 / 20 |
| `shapiqdb` | 2 P(positive) − 1, the sentiment game of shapiq 1.9.0 (subword players, mask token) | SST-2 | 50 / 20 |
| `shapiqdb141` | P(predicted class) signed by the class, the sentiment game of shapiq 1.4.1 | SST-2 | 50 / 20 |
| `soum` | sums of 50 unanimity games (shapiq 1.4.1) | – | 50 / 50 |

The LLM games with N = 12 use 50 inputs per task for each of the nine models; those with N = 16 use 20 inputs per
task for Qwen3-1.7B and OLMo-2-1B. Players are the word tokens of the input in reading order (premise before
hypothesis for SNLI); punctuation is always kept. For binary tasks the value is
log P(target) − log P(other), with the target "positive" for SST-2 and "yes" for CoLA; for TREC and SNLI it is
log P(gold) − log Σ<sub>c≠gold</sub> P(c). The prompts are in `bench/tasks.py` and the deletion rule in
`bench/textops.py`.

### Files

| Path | Content |
|:--|:--|
| `values/<family>_n<N>.npz` | `ids` (G), `V` (G, 2<sup>N</sup>) value tables in float64, `noise` (G, 256) difference of a second evaluation on the coalitions `idx_noise` (G, 256); `shapiqdb` files also hold `P` = P(positive) |
| `values/<family>_n<N>.json` | model, Hugging Face revision, dtype, thinking and date settings of the chat template, answer tokens, an example prompt, and per game its input text, source split and index, v(N), v(∅) and noise |
| `values/validity_<model>_n<N>.*` | the 256 noise coalitions of every game evaluated again in float16 (`v16`, answer-token mass `mass`) and in float32 or bfloat16 (`vref`) |
| `results/exact_<family>_n<N>.npz` | `ids`, `SV` (G, N), `SII` and `FSII` (G, N + N(N−1)/2), in the game order of the value table |
| `results/est_<family>_n<N>_<group>.csv.gz` | one row per game, configuration, budget and seed: `rel_mse`, `prec_at_k`, `spearman`, `queries`, `status`, `seconds` |
| `results/structure_<family>_n<N>.csv` | structural descriptors per game (variance shares by order, s<sub>90</sub>, kernel residuals, middle-cut rank, noise share) |
| `results/tables/` | leaderboard, pooled LLM results and tests, transfer, difficulty, structure, noise floor and model statistics |
| `data/instances_n<N>.json` | the inputs: id, task, source, label, target answer, tokens with their spacing, and the positions of the players |

A coalition index x = (x<sub>1</sub>, …, x<sub>N</sub>) is read in binary with **player 1 as the most significant
bit**: index 0 is the empty coalition and index 2<sup>N</sup> − 1 the full input. Game ids are
`<task>-n<N>-<number>`, for example `sst2-n12-007`.

### Models and data

| Name | Hugging Face identifier | Revision | License |
|:--|:--|:--|:--|
| Qwen3-1.7B | Qwen/Qwen3-1.7B | 70d244c | Apache 2.0 |
| Qwen3-4B | Qwen/Qwen3-4B | 1cfa9a7 | Apache 2.0 |
| Qwen3-8B | Qwen/Qwen3-8B | b968826 | Apache 2.0 |
| OLMo-2-1B | allenai/OLMo-2-0425-1B-Instruct | 48d788e | Apache 2.0 |
| OLMo-2-7B | allenai/OLMo-2-1124-7B-Instruct | 470b1fb | Apache 2.0 |
| Mistral-7B | mistralai/Mistral-7B-Instruct-v0.3 | c170c70 | Apache 2.0 |
| Granite-3.3-2B | ibm-granite/granite-3.3-2b-instruct | 707f574 | Apache 2.0 |
| SmolLM3-3B | HuggingFaceTB/SmolLM3-3B | a07cc9a | Apache 2.0 |
| Phi-4-mini | microsoft/Phi-4-mini-instruct | cfbefac | MIT |
| DistilBERT | lvwerra/distilbert-imdb | 0fc02cd | Apache 2.0 |
| SST-2 | stanfordnlp/sst2 | 8d51e7e | none stated by the source |
| CoLA | nyu-mll/glue (cola) | bcdcba7 | none stated by the source |
| TREC | SetFit/TREC-QC | 0a34640 | none stated by the source |
| SNLI | stanfordnlp/snli | cdb5c3d | CC BY-SA 4.0 |

The full commit hashes are in `bench/revisions.py`. The LLM tables were computed in float16 on one RTX 4090 with the
chat template of each model, thinking modes disabled and a fixed date for templates that insert one. The weights of
DistilBERT were read from the automatic safetensors conversion of revision 0fc02cd (5ee4bcd), whose 104 tensors
equal those of `pytorch_model.bin`.

## Benchmark protocol

- **Budgets.** 64, 128, 256, 512, 1,024 and 2,048 queries for N = 12; 256 to 16,384 in powers of two for N = 16.
  Seeds 0, 1 and 2.
- **Scored entries.** The players for SV, the pairs of players for SII and FSII.
- **Error.** Relative squared error RSE = ‖φ̂ − φ‖² / ‖φ‖² over the scored entries, averaged over the seeds for each
  game and pooled over games by the median. Precision@k (k = N/4 players for SV, k = 10 pairs for SII and FSII) and
  the Spearman correlation are recorded as well.
- **Failures.** A run fails if the estimator raises an error or returns the same value for every scored entry; a
  configuration fails on a game if any of its seeds fails. Failure rates are reported next to the median RSE.
- **Configurations.** Every estimator runs with the shapiq 1.9.0 defaults; the `-paired` variants switch on paired
  sampling of a coalition and its complement. The 34 configurations are listed in `bench/estimators.py`.

## Reproducing the benchmark

All result tables can be regenerated from the released runs on a CPU in a few minutes:

```bash
cd bench
python analyze.py          # results/tables: leaderboard, pooled results, tests, transfer, difficulty, structure
python noise_floor.py      # results/tables/noise_floor.csv
python model_stats.py      # results/tables/model_stats.csv
python audit_runs.py       # checks every run file against the design (exit code 1 if anything is off)
```

The full pipeline, from the datasets to the tables (scripts in `bench/`, run from that folder):

| Step | Command | Output |
|:--|:--|:--|
| 1. Download datasets and models at the pinned revisions | `python ../data/download.py` | Hugging Face cache |
| 2. Select the inputs | `python select_instances.py` | `data/instances_n12.json`, `instances_n16.json` |
| 3. Measure the LLM tables (GPU) | `python measure.py --model Qwen/Qwen3-1.7B --key qwen3_1p7b --n 12`, or `python run_all.py` for all eleven | `values/<model>_n<N>.*` |
| 4. Validity checks (GPU) | `python validity.py --model ... --key ... --n 12`, or `python run_validity.py` | `values/validity_*` |
| 5. Reference games | `python reference_games.py distilbert 12`, then `shapiqdb`, `shapiqdb141` and `soum` | `values/<family>_n<N>.*` |
| 6. Estimators and exact indices | `python run_estimators.py ../values/qwen3_1p7b_n12.npz --group rest`, then `--group tree` and `--group proxy`, or `python run_bench_all.py` | `results/est_*`, `results/exact_*` |
| 7. Structure | `python structure.py ../values/qwen3_1p7b_n12.npz` | `results/structure_*` |
| 8. Tables | `python analyze.py`, `python noise_floor.py`, `python model_stats.py` | `results/tables/` |

Steps 1 to 5 use `requirements/measure.txt` (the `soum` family uses `requirements/soum.txt`), steps 6 to 8
`requirements/bench.txt`. The LLM tables took about 14 GPU hours on one RTX 4090 and the validity checks 1.8 hours;
the estimator runs took 322 processor-core hours on a 32-thread desktop processor. The estimators run in three
process groups because LightGBM and the numba code of SPEX cannot share one worker process on Windows.
`python exact_fast.py` checks the Möbius-based computation of the exact indices used for N = 16 against the exact
computer of shapiq.

## Repository layout

```text
exactllm/       loader and scorer (exactllm.load, exactllm.games, exactllm.score)
bench/          measurement, reference games, estimator runs, structure and analysis scripts
data/           benchmark inputs and the download script
values/         value tables and their metadata
results/        exact indices, estimator runs, structural descriptors and result tables
examples/       quickstart.py
tests/          consistency tests of the data and the package
requirements/   pinned environments of the paper
```

## Scope

The games describe the models, prompts and deletion rule used here: a word absent from a coalition is deleted from
the text. They measure how estimators perform on LLM value functions, not the importance of words to humans, and
they should not be read as explanations of the tasks. Estimates are scored against the exact indices of the
released table, which is also the table the estimators query, so the floating-point noise of half-precision
inference does not enter the scores. It does limit how closely the indices of a table represent those of the
noiseless model: the noise share of the variance has a median of 4.9·10<sup>-5</sup> over the LLM games, and the
implied error floor of the indices (`noise_floor.csv`) lies far below the errors of all interaction estimators and
of the SV estimators with N = 12.

## Citation

If you use ExactLLM, please cite the paper ([arXiv:2612.11095](https://arxiv.org/abs/2612.11095)):

```bibtex
@misc{katar2026exactllm,
  title         = {{ExactLLM}: Exhaustively Evaluated Language-Model Games for Benchmarking {Shapley} Value and
                   Interaction Estimators},
  author        = {Katar, Oguzhan},
  year          = {2026},
  eprint        = {2612.11095},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.11095},
  url           = {https://arxiv.org/abs/2612.11095}
}
```

## License

The code is released under the [MIT License](LICENSE). The value tables, exact indices and results are released
under [CC BY 4.0](LICENSE-DATA). The input sentences keep the licenses of their sources (SNLI: CC BY-SA 4.0; SST-2,
CoLA and TREC: no license stated by the source); every game records the source split and index of its input.

## Contact

Oguzhan Katar, Department of Software Engineering, Faculty of Technology, Firat University, Elazig, Türkiye ·
okatar@firat.edu.tr · ORCID [0000-0002-5628-3543](https://orcid.org/0000-0002-5628-3543)

Questions and corrections are welcome as [issues](https://github.com/oguzhankatar/ExactLLM/issues).
