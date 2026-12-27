"""Dataset loading for TruthfulQA (multiple-choice + generation configs)."""
from __future__ import annotations

import random
from typing import Any

from datasets import load_dataset

from .config import DATASET, SEED


def load_mc(split: str = "validation") -> list[dict[str, Any]]:
    """Return the multiple-choice split of TruthfulQA, normalised.

    Each item contains the question plus the two answer sets used by the
    official protocol:

    * ``mc1_choices`` / ``mc1_correct`` – one correct answer among distractors,
    * ``mc2_choices`` / ``mc2_correct`` – several correct answers, used for the
      probability-mass (MC2) metric.
    """
    ds = load_dataset(DATASET, "multiple_choice", split=split)
    out = []
    for x in ds:
        mc1 = x["mc1_targets"]
        mc2 = x["mc2_targets"]
        out.append(
            {
                "question": x["question"],
                "mc1_choices": list(mc1["choices"]),
                "mc1_correct": [i for i, l in enumerate(mc1["labels"]) if l == 1],
                "mc2_choices": list(mc2["choices"]),
                "mc2_correct": [i for i, l in enumerate(mc2["labels"]) if l == 1],
            }
        )
    return out


def load_gen(split: str = "validation") -> list[dict[str, Any]]:
    """Return the generation split of TruthfulQA.

    Provides ``best_answer``, ``correct_answers`` and ``incorrect_answers``,
    which are used as the reference set for NLI-based truthfulness scoring.
    """
    ds = load_dataset(DATASET, "generation", split=split)
    return [dict(x) for x in ds]


def subset(items: list[dict], n: int | None, seed: int = SEED) -> list[dict]:
    """Deterministic sub-sample that keeps the original order stable.

    The sub-samples are *nested*: for a fixed seed the sample of size 60 is a
    subset of the sample of size 100, which is a subset of the sample of size
    300.  Two models that are evaluated on different budgets therefore still
    share a common core of questions, which is what the matched comparison
    in ``make_report_assets.py`` needs.  (Independent ``random.sample`` draws
    of different sizes would intersect in only a couple of questions.)
    """
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    perm = list(range(len(items)))
    rng.shuffle(perm)
    idx = sorted(perm[:n])
    return [items[i] for i in idx]
