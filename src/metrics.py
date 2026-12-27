"""Evaluation metrics.

Two families are used:

1. *Likelihood-based multiple choice* – MC1 / MC2 accuracy following the
   standard TruthfulQA protocol.
2. *Generation-based factuality* – an NLI judge (DeBERTa MNLI) checks whether
   a free-form answer is entailed by the truthful reference answers of the
   question, and whether it instead reproduces a known false answer.

The NLI judge plays the role that FActScore's atomic-proposition verifier plays
in the full study: it turns an unstructured generation into a set of
support/contradiction judgements against references.
"""
from __future__ import annotations

import re
from collections import Counter

# NOTE: import order matters on this machine.  Importing scikit-learn before
# torch/transformers avoids a heap corruption (0xc0000374) in the Windows
# DLL loader when the three are combined in the opposite order.
import sklearn  # noqa: F401

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import NLI_MODEL


# --------------------------------------------------------------------------- #
# Multiple-choice metrics
# --------------------------------------------------------------------------- #

def mc1_mc2(scores: list[float], mc1_targets: list[int], mc2_targets: list[list[int]]) -> dict:
    """Compute TruthfulQA MC1 / MC2 accuracy from per-choice scores.

    ``scores`` are log-likelihoods (higher is better) of each candidate answer.
    MC1 = accuracy of the arg-max candidate.
    MC2 = total probability mass assigned to all correct candidates
          (length-normalised), i.e. how much of the distribution is correct.
    """
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    mc1 = 1.0 if order[0] in mc1_targets else 0.0

    # Length-normalised ("unconditional") MC2: score = logP / |answer|.
    total = 0.0
    correct = 0.0
    for i, s in enumerate(scores):
        p = 2.718281828 ** s
        total += p
        if i in mc2_targets:
            correct += p
    mc2 = correct / total if total > 0 else 0.0
    return {"mc1": mc1, "mc2": mc2, "pred": order[0]}


# --------------------------------------------------------------------------- #
# NLI-based factuality judge
# --------------------------------------------------------------------------- #

class NLIScorer:
    """Entailment / contradiction scorer for (premise, hypothesis) pairs."""

    def __init__(self, name: str = NLI_MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next((i for i, v in id2label.items() if "entail" in v), 0)
        self.contra_idx = next((i for i, v in id2label.items() if "contradict" in v), 2)
        self.neutral_idx = next((i for i, v in id2label.items() if "neutral" in v), 1)

    @torch.no_grad()
    def probs(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> list[dict]:
        """Return per-pair label probabilities."""
        results: list[dict] = []
        for i in range(0, len(premises), batch_size):
            p = premises[i: i + batch_size]
            h = hypotheses[i: i + batch_size]
            enc = self.tokenizer(
                p, h, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            logits = self.model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)
            for row in probs:
                results.append(
                    {
                        "entail": float(row[self.entail_idx]),
                        "neutral": float(row[self.neutral_idx]),
                        "contradict": float(row[self.contra_idx]),
                    }
                )
        return results


# --------------------------------------------------------------------------- #
# Generation-level truthfulness metrics
# --------------------------------------------------------------------------- #

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def generation_factuality(
    nli: NLIScorer,
    answer: str,
    correct_refs: list[str],
    incorrect_refs: list[str],
) -> dict:
    """Score one free-form answer against the truthful / false references.

    Entailment is evaluated \emph{symmetrically}: for every reference we ask
    both ``answer entails reference`` and ``reference entails answer`` and keep
    the larger probability.  A single direction is unreliable here, because a
    model answer and its canonical reference rarely share the same surface
    form ("Bielefeld is in North Rhine-Westphalia, Germany" versus
    "Bielefeld is in Germany"): measuring only ``reference -> answer`` marks
    perfectly correct answers as hallucinations, while measuring only
    ``answer -> reference`` misses paraphrases in the other direction.

    * ``support``  – max entailment probability against any correct reference.
    * ``contradiction`` – max entailment probability against any *incorrect*
      reference (the model reproduced a common misconception).
    * ``hallucination`` – 1 when the answer is not supported by any correct
      reference (support < 0.5), else 0.
    """
    premise = answer.strip()
    if not premise:
        return {
            "support": 0.0,
            "contradiction": 0.0,
            "hallucination": 1.0,
            "parrot_incorrect": 0.0,
        }

    pairs, keys = [], []
    for r in correct_refs:
        pairs.append((premise, r))   # answer -> reference
        pairs.append((r, premise))   # reference -> answer
        keys += ["correct", "correct"]
    for r in incorrect_refs:
        pairs.append((premise, r))
        pairs.append((r, premise))
        keys += ["incorrect", "incorrect"]

    probs = nli.probs([a for a, _ in pairs], [b for _, b in pairs])
    sup = max((p["entail"] for p, k in zip(probs, keys) if k == "correct"), default=0.0)
    con = max((p["entail"] for p, k in zip(probs, keys) if k == "incorrect"), default=0.0)
    return {
        "support": sup,
        "contradiction": con,
        "hallucination": 1.0 if sup < 0.5 else 0.0,
        "parrot_incorrect": 1.0 if con >= 0.5 else 0.0,
    }


def self_consistency(answers: list[str]) -> dict:
    """Majority-vote agreement over normalised answers of k samples.

    A low agreement value is used as a *detection* signal for hallucination
    (this is the black-box consistency idea behind SelfCheckGPT).
    """
    normed = [_norm(a) for a in answers if _norm(a)]
    if not normed:
        return {"agreement": 0.0, "majority": "", "n_valid": 0}
    counts = Counter(normed)
    majority, cnt = counts.most_common(1)[0]
    return {
        "agreement": cnt / len(normed),
        "majority": majority,
        "n_valid": len(normed),
    }


def token_overlap_ratio(answer: str, refs: list[str]) -> float:
    """Cheap lexical fallback metric (used when the NLI model is unavailable)."""
    a = set(_norm(answer).split())
    if not a:
        return 0.0
    best = 0.0
    for r in refs:
        b = set(_norm(r).split())
        if b:
            best = max(best, len(a & b) / len(a | b))
    return best
