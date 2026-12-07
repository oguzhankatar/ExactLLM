"""Download the dataset splits and model weights of the benchmark at the revisions of bench/revisions.py.
No remote code is executed.

usage: python download.py            # everything
       python download.py --data     # dataset splits only (enough to rebuild data/instances_n*.json)
"""
import os
import sys

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
from revisions import DATASETS, MODELS  # noqa: E402

# the splits read by bench/select_instances.py and bench/reference_games.py
SPLITS = [
    ("stanfordnlp/sst2", "data/validation-00000-of-00001.parquet"),
    ("stanfordnlp/sst2", "data/test-00000-of-00001.parquet"),
    ("nyu-mll/glue", "cola/validation-00000-of-00001.parquet"),
    ("nyu-mll/glue", "cola/train-00000-of-00001.parquet"),
    ("SetFit/TREC-QC", "test.jsonl"),
    ("SetFit/TREC-QC", "train.jsonl"),
    ("stanfordnlp/snli", "plain_text/test-00000-of-00001.parquet"),
    ("stanfordnlp/snli", "plain_text/validation-00000-of-00001.parquet"),
]
PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "*.jinja"]

for repo, f in SPLITS:
    print(hf_hub_download(repo, f, repo_type="dataset", revision=DATASETS[repo]), flush=True)
if "--data" not in sys.argv:
    for repo, rev in MODELS.items():
        pat = PATTERNS + (["pytorch_model.bin"] if repo == "lvwerra/distilbert-imdb" else [])
        # Mistral also ships its weights as one consolidated file, which Transformers does not read
        path = snapshot_download(repo, revision=rev, allow_patterns=pat, ignore_patterns=["consolidated*"])
        print(repo, path, flush=True)
print("done")
