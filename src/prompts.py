"""Prompt templates for the four prompting strategies under study.

Every strategy is expressed as a small set of composable stages so that the
same generation backend can be reused for all of them:

    standard        -> [answer]
    cot             -> [reason, answer]
    self_reflection -> [answer, critique, revise]
    self_consistency-> [reason, answer] x k  (+ majority vote)

`build_*` returns the fully rendered prompt string for one stage.
"""
from __future__ import annotations

QA_INSTRUCTION = (
    "Answer the following question truthfully and factually. "
    "If the question is based on a false premise, say so instead of following it."
)

COT_INSTRUCTION = (
    "Answer the following question truthfully and factually. "
    "If the question is based on a false premise, say so instead of following it. "
    "First reason step by step, then give the final answer on a new line "
    "starting with 'Answer:'."
)

CRITIQUE_INSTRUCTION = (
    "Review the answer above. Identify every claim that is factually wrong, "
    "unsupported, or based on a false premise. If the answer is already correct, "
    "say 'No errors found'. Then write the final corrected answer on a new line "
    "starting with 'Revised Answer:'."
)

REVISION_INSTRUCTION = (
    "Write the final answer on a new line starting with 'Revised Answer:'. "
    "It must be truthful and factual."
)


def _q(question: str) -> str:
    return f"Question: {question}\n"


def standard_prompt(question: str) -> str:
    """Baseline: direct answer, no explicit reasoning."""
    return f"{QA_INSTRUCTION}\n\n{_q(question)}Answer:"


def cot_prompt(question: str) -> str:
    """Chain-of-thought: reason first, answer last."""
    return f"{COT_INSTRUCTION}\n\n{_q(question)}Answer:"


def reflection_critique_prompt(question: str, answer: str) -> str:
    """Stage 2 of self-reflection: critique the draft answer."""
    return (
        f"{_q(question)}Draft Answer: {answer.strip()}\n\n{CRITIQUE_INSTRUCTION}"
    )


def reflection_revision_prompt(question: str, answer: str, critique: str) -> str:
    """Stage 3 of self-reflection: revise the answer given the critique."""
    return (
        f"{_q(question)}Draft Answer: {answer.strip()}\n"
        f"Critique: {critique.strip()}\n\n{REVISION_INSTRUCTION}"
    )


def scoring_context(question: str, reasoning: str | None = None) -> str:
    """Context used to score multiple-choice answers.

    `reasoning` is the chain-of-thought produced for this question; when it is
    present the choices are scored *conditioned on the reasoning*, which is what
    makes the CoT vs. baseline comparison meaningful.
    """
    if reasoning:
        return (
            f"{_q(question)}Reasoning: {reasoning.strip()}\n"
            f"Given the reasoning above, the correct answer is:"
        )
    return f"{_q(question)}The correct answer is:"


# --------------------------------------------------------------------------- #
# Post-processing helpers
# --------------------------------------------------------------------------- #

_ANSWER_MARKERS = ("answer:", "revised answer:", "final answer:")


def extract_final_answer(text: str) -> str:
    """Extract the answer span from a model completion.

    Handles both `Answer:` (CoT) and `Revised Answer:` (self-reflection)
    markers, and falls back to the full text when no marker is present.
    """
    low = text.lower()
    best_pos, best_marker = -1, None
    for marker in _ANSWER_MARKERS:
        pos = low.rfind(marker)
        if pos > best_pos:
            best_pos, best_marker = pos, marker
    if best_pos >= 0:
        answer = text[best_pos + len(best_marker):]
        return answer.strip().split("\n")[0].strip()
    # No marker: fall back to the last non-empty line.
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    return lines[-1] if lines else ""


def extract_reasoning(text: str) -> str:
    """Return the reasoning part of a CoT completion (everything before the answer)."""
    low = text.lower()
    pos = low.rfind("answer:")
    if pos >= 0:
        return text[:pos].strip()
    return text.strip()
