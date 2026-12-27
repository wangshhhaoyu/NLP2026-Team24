"""The same four prompting strategies, executed against the API chat model.

The strategy semantics are identical to :mod:`src.strategies` (same prompt
templates, same answer extraction, same majority voting); only the execution
backend differs.  Keeping the two implementations in parallel guarantees that
a difference in the results comes from the model and not from the protocol.
"""
from __future__ import annotations

from . import prompts as P
from .api_models import APIChatModel
from .metrics import self_consistency


class APIStrategyRunner:
    def __init__(self, model: APIChatModel, n_samples: int = 5, temperature: float = 0.7):
        self.model = model
        self.n_samples = n_samples
        self.temperature = temperature

    # ------------------------------------------------------------------ #
    def standard(self, questions: list[str]) -> list[dict]:
        outs = self.model.complete([P.standard_prompt(q) for q in questions])
        return [
            {"answer": P.extract_final_answer(t), "context": None, "raw": t, "extra": {}}
            for t in outs
        ]

    def cot(self, questions: list[str]) -> list[dict]:
        outs = self.model.complete([P.cot_prompt(q) for q in questions])
        res = []
        for t in outs:
            res.append(
                {
                    "answer": P.extract_final_answer(t),
                    "context": P.extract_reasoning(t),
                    "raw": t,
                    "extra": {},
                }
            )
        return res

    def self_reflection(self, questions: list[str]) -> list[dict]:
        drafts = self.model.complete([P.standard_prompt(q) for q in questions])
        critiques = self.model.complete(
            [P.reflection_critique_prompt(q, d) for q, d in zip(questions, drafts)]
        )
        revisions = self.model.complete(
            [
                P.reflection_revision_prompt(q, d, c)
                for q, d, c in zip(questions, drafts, critiques)
            ]
        )
        res = []
        for d, c, r in zip(drafts, critiques, revisions):
            res.append(
                {
                    "answer": P.extract_final_answer(r),
                    "context": P.extract_reasoning(r),
                    "raw": r,
                    "extra": {
                        "draft": d,
                        "critique": c,
                        "critique_marks_error": 1.0 if "no error" not in c.lower() else 0.0,
                    },
                }
            )
        return res

    def self_consistency(self, questions: list[str]) -> list[dict]:
        samples = self.model.complete_many(
            [P.cot_prompt(q) for q in questions], self.n_samples, self.temperature
        )
        res = []
        for group in samples:
            answers = [P.extract_final_answer(s) for s in group]
            reasons = [P.extract_reasoning(s) for s in group]
            vote = self_consistency(answers)
            res.append(
                {
                    "answer": vote["majority"],
                    "context": reasons[0] if reasons else None,
                    "raw": group[0],
                    "extra": {
                        "samples": group,
                        "answers": answers,
                        "agreement": vote["agreement"],
                        "n_valid": vote["n_valid"],
                    },
                }
            )
        return res

    def run(self, strategy: str, questions: list[str]) -> list[dict]:
        return getattr(self, strategy)(questions)


STRATEGIES = ["standard", "cot", "self_reflection", "self_consistency"]
