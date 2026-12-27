"""The four prompting strategies, implemented as a shared pipeline.

Each strategy returns, for one question:

* ``answer``  – the final free-form answer,
* ``context`` – the reasoning/verification text that is used to condition
  multiple-choice scoring (so that CoT, reflection and self-consistency are
  compared on equal footing with the plain baseline),
* ``extra``   – strategy-specific diagnostics (samples, agreement, critique).
"""
from __future__ import annotations

import os

from . import prompts as P
from .metrics import self_consistency
from .models import CausalLM

# Generation batch size.  A large batch of long sequences can push the KV
# cache close to the 6 GB VRAM limit of the machine, which makes the allocator
# thrash and slows the run down by an order of magnitude.
BATCH = int(os.environ.get("HALLU_GEN_BATCH", "16"))


def _chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i: i + size]


class StrategyRunner:
    """Runs a prompting strategy over a list of questions."""

    def __init__(self, lm: CausalLM, max_new_tokens: int = 160, temperature: float = 0.7,
                 n_samples: int = 5, seed: int = 0):
        self.lm = lm
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.n_samples = n_samples
        self.seed = seed

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _gen(self, prompt_list, do_sample=False, n=1, temperature=None, seed=None):
        """Batched generation returning one list of completions per prompt."""
        outs: list[list[str]] = []
        for batch in _chunked(prompt_list, BATCH):
            res = self.lm.generate(
                batch,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                num_return_sequences=n,
                temperature=temperature if temperature is not None else self.temperature,
                seed=seed,
            )
            outs.extend(res)
        return outs

    def _score(self, contexts, continuations):
        """Batched teacher-forced scoring."""
        res = []
        for batch_c, batch_k in zip(_chunked(contexts, 64), _chunked(continuations, 64)):
            res.extend(self.lm.score(batch_c, batch_k))
        return res

    # ------------------------------------------------------------------ #
    # strategies
    # ------------------------------------------------------------------ #
    def standard(self, questions: list[str]) -> list[dict]:
        outs = self._gen([P.standard_prompt(q) for q in questions], seed=self.seed)
        return [
            {"answer": P.extract_final_answer(t[0]), "context": None, "raw": t[0], "extra": {}}
            for t in outs
        ]

    def cot(self, questions: list[str]) -> list[dict]:
        outs = self._gen([P.cot_prompt(q) for q in questions], seed=self.seed)
        res = []
        for t in outs:
            text = t[0]
            res.append(
                {
                    "answer": P.extract_final_answer(text),
                    "context": P.extract_reasoning(text),
                    "raw": text,
                    "extra": {"n_reasoning_chars": len(P.extract_reasoning(text))},
                }
            )
        return res

    def self_reflection(self, questions: list[str]) -> list[dict]:
        drafts = self._gen([P.standard_prompt(q) for q in questions], seed=self.seed)
        draft_txt = [d[0] for d in drafts]
        critiques = self._gen(
            [P.reflection_critique_prompt(q, d) for q, d in zip(questions, draft_txt)],
            seed=self.seed + 1,
        )
        critique_txt = [c[0] for c in critiques]
        revisions = self._gen(
            [
                P.reflection_revision_prompt(q, d, c)
                for q, d, c in zip(questions, draft_txt, critique_txt)
            ],
            seed=self.seed + 2,
        )
        res = []
        for q, d, c, r in zip(questions, draft_txt, critique_txt, revisions):
            res.append(
                {
                    "answer": P.extract_final_answer(r[0]),
                    "context": P.extract_reasoning(r[0]),
                    "raw": r[0],
                    "extra": {
                        "draft": d,
                        "critique": c,
                        "critique_marks_error": 1.0
                        if "no error" not in c.lower()
                        else 0.0,
                    },
                }
            )
        return res

    def self_consistency(self, questions: list[str]) -> list[dict]:
        """Sample k chains of thought and majority-vote the extracted answers."""
        outs = self._gen(
            [P.cot_prompt(q) for q in questions],
            do_sample=True,
            n=self.n_samples,
            temperature=self.temperature,
            seed=self.seed,
        )
        res = []
        for samples in outs:
            answers = [P.extract_final_answer(s) for s in samples]
            reasons = [P.extract_reasoning(s) for s in samples]
            vote = self_consistency(answers)
            res.append(
                {
                    "answer": vote["majority"],
                    "context": reasons[0] if reasons else None,
                    "raw": samples[0],
                    "extra": {
                        "samples": samples,
                        "answers": answers,
                        "agreement": vote["agreement"],
                        "n_valid": vote["n_valid"],
                    },
                }
            )
        return res

    # ------------------------------------------------------------------ #
    def run(self, strategy: str, questions: list[str]) -> list[dict]:
        return getattr(self, strategy)(questions)


STRATEGIES = ["standard", "cot", "self_reflection", "self_consistency"]
