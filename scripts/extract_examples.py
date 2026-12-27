"""Extract qualitative examples for the report's failure-mode analysis.

    python scripts/extract_examples.py

Writes ``results/tables/examples.tex``: a small table of concrete generations
that illustrate the failure modes discussed in the report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW, TABLES  # noqa: E402

STRATEGIES = ["standard", "cot", "self_reflection", "self_consistency"]


def _esc(text: str) -> str:
    """Escape the LaTeX specials that occur in model generations."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                 ("%", r"\%"), ("$", r"\$"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def _clean(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).split())
    text = _esc(text)
    return text if len(text) <= limit else text[: limit - 1] + "\\ldots"


def main() -> None:
    lines = [
        r"\begin{tabular}{p{0.20\columnwidth}p{0.22\columnwidth}p{0.22\columnwidth}p{0.26\columnwidth}}",
        r"\toprule",
        r"\textbf{Question} & \textbf{Standard answer} & \textbf{Strategy answer} & \textbf{Outcome} \\",
        r"\midrule",
    ]
    used: set[str] = set()
    fixes: list = []
    breaks: list = []
    for f in sorted(RAW.glob("*.json")):
        payload = json.load(open(f, encoding="utf-8"))
        gen = payload.get("results", {}).get("gen")
        if not gen:
            continue
        model = payload.get("model", f.stem)
        std = {i["question"]: i for i in gen.get("standard", {}).get("items", [])}
        for strat in ("cot", "self_reflection", "self_consistency"):
            for it in gen.get(strat, {}).get("items", []):
                base = std.get(it["question"])
                if base is None or it["question"] in used:
                    continue
                if it["answer"] == base["answer"] or not it["answer"].strip():
                    continue
                # A degenerate generation carries no factual content; showing it
                # would illustrate the extractor, not the strategy.
                if it.get("degenerate") or base.get("degenerate"):
                    continue
                if len(it["answer"].strip()) < 15 or len(base["answer"].strip()) < 15:
                    continue
                fixed = it["hallucination"] == 0 and base["hallucination"] == 1
                broke = it["hallucination"] == 1 and base["hallucination"] == 0
                if not (fixed or broke):
                    continue
                # Prefer long, contentful answers and the stronger tiers.
                score = min(len(it["answer"]), 120) + 20 * (model != "gpt2")
                rec = (score, model, strat, it, base)
                (fixes if fixed else breaks).append(rec)

    fixes.sort(key=lambda r: -r[0])
    breaks.sort(key=lambda r: -r[0])
    rows = [r for r in fixes[:2]] + [r for r in breaks[:1]]
    rows.sort(key=lambda r: (r[1], r[2]))
    for _score, model, strat, it, base in rows:
        outcome = "hallucination removed" if it["hallucination"] == 0 else "correct answer lost"
        lines.append(
            " & ".join(
                [
                    _clean(it["question"], 55),
                    _clean(base["answer"]),
                    _clean(it["answer"]),
                    f"{_esc(strat)} ({_esc(model)}): {outcome}",
                ]
            )
            + r" \\"
        )
        used.add(it["question"])
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "examples.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / "examples.tex", f"({len(rows)} examples)")


if __name__ == "__main__":
    main()
