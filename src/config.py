"""Global configuration for the hallucination-mitigation experiments."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
REPORT = ROOT / "report"

for _p in (RAW, TABLES, FIGURES, REPORT):
    _p.mkdir(parents=True, exist_ok=True)

# Keep every Hugging Face transfer on the reachable mirror.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

SEED = 20261227

MODELS = {
    "gpt2": "gpt2",                     # 124M causal LM, primary baseline
    "qwen2-1.5b": "Qwen/Qwen2-1.5B",    # 1.5B causal LM, comparison model
    "qwen2.5-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
}

# NLI model used for fine-grained factual / truthfulness evaluation.
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

DATASET = "truthfulqa/truthful_qa"

# Sub-sample sizes (preliminary / midterm stage).
N_MC = 817          # full multiple-choice split
N_GEN = 200         # open-ended generation subset (preliminary)
N_COT_SAMPLES = 5   # self-consistency samples
